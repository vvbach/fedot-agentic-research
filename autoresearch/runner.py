"""Research iterations, checkpoint recovery, and terminal holdout reporting."""
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from .agent import Agent, parse_hypothesis
from . import benchmark as benchmarks, config as configuration, workspace as workspace_tools
from .evaluator import evaluate
from .memory import context, read, save


def check(c, *, calibration=True):
    """Read-only checks. Never calls Codex, imports FEDOT, or launches AMLB."""
    errors = []
    for key in ('python', 'amlb_python', 'fedot_python'):
        if not os.access(c[key], os.X_OK):
            errors.append(f'{key} is not executable: {c[key]}')
    if not shutil.which(c['codex']['executable']):
        errors.append('Codex executable not found')
    for p in ('runbenchmark.py', 'frameworks/FEDOT/exec.py'):
        if not (Path(c['amlb_repo']) / p).is_file():
            errors.append(f'AMLB file missing: {p}')
    try:
        workspace_tools.git(c['fedot_repo'], 'cat-file', '-e', c['base_commit'] + '^{commit}')
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        errors.append(f'FEDOT base commit unavailable: {error}')
    try:
        if calibration:
            benchmarks.require_calibrations(c)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
        errors.append(str(error))
    return {'status': 'failed' if errors else 'ok', 'errors': errors,
            'note': 'Read-only file/Git checks only; runtime dependencies and CLI compatibility untested.'}


def screen_candidate(c, state, workspace, parent, artifact, hypothesis, patch):
    """Shared post-development pipeline. Never writes or changes the saved patch."""
    save(artifact / 'evaluation-source.json', {'untracked_before': sorted(workspace_tools.untracked_files(workspace))})
    validation = workspace_tools.validate(c, state, workspace, artifact)
    save(artifact / 'validation.json', validation)
    if validation['status'] != 'ok':
        decision = evaluate({}, {}, c['acceptance'], validation['status'])
        decision['reason'] = validation.get('reason', decision['reason'])
        return decision
    if workspace_tools.evaluated_patch(c, workspace, parent, artifact, hypothesis, 'validation') != patch:
        return {'outcome': 'INCONCLUSIVE', 'reason': 'Source changed during validation.'}
    baseline_workspace = artifact / 'baseline-workspace'
    try:
        workspace_tools.create_worktree(c['fedot_repo'], baseline_workspace, parent)
        baseline, candidate = benchmarks.paired_benchmark(c, state, [baseline_workspace, workspace],
                                               artifact, ['baseline', 'candidate'], 'screening')
    finally:
        if baseline_workspace.exists():
            workspace_tools.remove_worktree(c['fedot_repo'], baseline_workspace)
    if workspace_tools.evaluated_patch(c, workspace, parent, artifact, hypothesis, 'screening') != patch:
        return {'outcome': 'INCONCLUSIVE', 'reason': 'Source changed during benchmark.'}
    return benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')


def confirmation(c, state, artifact, final_commit, final_workspace=None):
    """Terminal holdout report; it never changes the screening selection."""
    artifact.mkdir(exist_ok=True)
    # A retained workspace represents an accepted, still-uncommitted resume patch.
    if final_workspace is None and final_commit == c['base_commit']:
        report = {'status': 'skipped', 'reason': 'NO_ACCEPTED_CANDIDATE'}
        save(artifact / 'report.json', report)
        return report
    reports = {}
    try:
        baseline_workspace = artifact / 'baseline-workspace'
        workspace = final_workspace if final_workspace is not None else artifact / 'final-workspace'
        try:
            workspace_tools.create_worktree(c['fedot_repo'], baseline_workspace, c['base_commit'])
            if final_workspace is None:
                workspace_tools.create_worktree(c['fedot_repo'], workspace, final_commit)
            reports['baseline'], reports['final'] = benchmarks.paired_benchmark(
                c, state, [baseline_workspace, workspace], artifact, ['baseline', 'final'], 'confirmation')
            reports['comparison'] = benchmarks.evaluate_benchmarks(c, reports['baseline'], reports['final'], 'confirmation')
        finally:
            for temporary in (baseline_workspace, workspace if final_workspace is None else None):
                if temporary is not None and temporary.exists():
                    workspace_tools.remove_worktree(c['fedot_repo'], temporary)
    except Exception as error:
        reports['comparison'] = {'outcome': 'INCONCLUSIVE', 'reason': str(error)}
    save(artifact / 'report.json', reports)
    return reports


def resume_candidate(candidate_dir, current_config):
    """Re-evaluate the saved patch, with no agent calls or changes to original records."""
    candidate_dir = Path(candidate_dir).resolve()
    run_dir = candidate_dir.parent
    try:
        checkpoint = read(run_dir / 'checkpoint.json')
        original_config = checkpoint['config']
        digest = hashlib.sha256(json.dumps(original_config, sort_keys=True).encode()).hexdigest()
        if digest != checkpoint['config_sha256']:
            raise ValueError('Original checkpoint configuration hash does not match')
        record = read(candidate_dir / 'record.json')
        hypothesis_bytes = (candidate_dir / 'hypothesis.json').read_bytes()
        hypothesis = parse_hypothesis(hypothesis_bytes)
        patch_bytes = (candidate_dir / 'candidate.patch').read_bytes()
        patch = patch_bytes.decode('utf-8')
        parent = record['parent']
        if record['candidate'] != candidate_dir.name or record.get('hypothesis') != hypothesis:
            raise ValueError('Candidate record and hypothesis do not match')
        if not re.fullmatch(r'[0-9a-f]{40}', parent) or not patch.startswith('diff --git '):
            raise ValueError('Missing parent commit or invalid/empty Git patch')
        previous = {'decision': record['decision']}
        if (candidate_dir / 'validation.json').is_file():
            previous['validation'] = read(candidate_dir / 'validation.json')
        previous['diagnostics'] = {p.name: p.read_text(errors='replace')
                                   for p in sorted(candidate_dir.glob('test-*.log'))}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f'Invalid candidate artifacts at {candidate_dir}: {error}') from error
    if Path(current_config['fedot_repo']).resolve() != Path(original_config['fedot_repo']).resolve():
        raise ValueError('Candidate source identity is incompatible: fedot_repo changed')
    if current_config['base_commit'].lower() != original_config['base_commit'].lower():
        raise ValueError('Candidate source identity is incompatible: base_commit changed')
    if {p.rstrip('/') for p in current_config['permitted_paths']} != {p.rstrip('/') for p in original_config['permitted_paths']}:
        raise ValueError('Candidate patch scope is incompatible: permitted_paths changed')
    c = copy.deepcopy(original_config)
    for key in ('amlb_repo', 'python', 'amlb_python', 'fedot_python',
                'validation_commands', 'benchmark', 'acceptance'):
        c[key] = copy.deepcopy(current_config[key])
    for key in ('test_timeout', 'benchmark_timeout', 'deadline_seconds'):
        c['limits'][key] = current_config['limits'][key]
    config_overrides = {key: {'original': original_config.get(key), 'resume': value}
                        for key, value in c.items() if value != original_config.get(key)}
    overrides = {key: {'original': original_config[key], 'resume': c[key]}
                 for key in ('python', 'amlb_python', 'fedot_python')}
    configuration.validate_config(c)
    benchmarks.require_calibrations(c)
    # A re-evaluation gets the current configured duration, not the expired deadline.
    started = time.time()
    state = {'started': started, 'deadline': started + c['limits']['deadline_seconds']}
    artifact = candidate_dir / 'resumes' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    artifact.mkdir(parents=True)
    metadata = {'original_experiment_id': run_dir.name, 'candidate_id': candidate_dir.name,
                'resume_timestamp': datetime.now(timezone.utc).isoformat(),
                'hypothesis_reference': str(candidate_dir / 'hypothesis.json'),
                'hypothesis_sha256': hashlib.sha256(hypothesis_bytes).hexdigest(),
                'patch_reference': str(candidate_dir / 'candidate.patch'),
                'patch_sha256': hashlib.sha256(patch_bytes).hexdigest(),
                'base_commit': c['base_commit'], 'parent_commit': parent,
                'previous_failure': previous, 'python_overrides': overrides,
                'original_config': original_config, 'original_config_sha256': digest,
                'original_validation_commands': original_config['validation_commands'],
                'effective_validation_commands': c['validation_commands'],
                'validation_config_source': 'current_config',
                'config_overrides': config_overrides,
                'effective_config': c,
                'effective_config_sha256': hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(),
                'config': c, 'original_deadline': checkpoint['deadline'], **state,
                'codex_calls': 0}
    save(artifact / 'resume.json', metadata)
    decision = {'outcome': 'INCONCLUSIVE', 'reason': 'Resume interrupted before completion.'}
    save(artifact / 'decision.json', decision)
    workspace = artifact / 'workspace'
    try:
        workspace_tools.create_worktree(c['fedot_repo'], workspace, parent)
        # Apply the immutable saved artifact directly, with no developer or generated patch.
        try:
            workspace_tools.git(workspace, 'apply', '--index', '--binary', str(candidate_dir / 'candidate.patch'))
            actual = workspace_tools.capture_patch(workspace, parent, c['permitted_paths'], hypothesis['target_files'])
        except ValueError as error:
            decision = {'outcome': 'REJECT', 'reason': str(error)}
            save(artifact / 'validation.json', {'status': 'invalid', 'stage': 'patch_scope',
                                               'reason': str(error)})
        else:
            if actual != patch:
                raise ValueError('Reconstructed candidate differs from the original saved patch')
            metadata['candidate_tree'] = workspace_tools.git(workspace, 'write-tree')
            save(artifact / 'resume.json', metadata)
            decision = screen_candidate(c, state, workspace, parent, artifact, hypothesis, patch)
            save(artifact / 'decision.json', decision)
            if read(artifact / 'validation.json')['status'] == 'ok':
                confirmation(c, state, artifact / 'confirmation', parent,
                             final_workspace=workspace if decision['outcome'] == 'KEEP' else None)
                if workspace_tools.evaluated_patch(c, workspace, parent, artifact, hypothesis, 'confirmation') != patch:
                    raise ValueError('Source changed during confirmation')
    except (Exception, KeyboardInterrupt) as error:
        decision = {'outcome': 'INCONCLUSIVE', 'reason': f'{type(error).__name__}: {error}'}
    finally:
        # Never alter the original record, patch, decision, checkpoint or call count.
        if (candidate_dir / 'candidate.patch').read_bytes() != patch_bytes:
            decision = {'outcome': 'INCONCLUSIVE', 'reason': 'Original patch changed during resume'}
        save(artifact / 'decision.json', decision)
        metadata['decision'] = decision
        reports = {label: read(artifact / f'{label}.json') for label in ('baseline', 'candidate')
                   if (artifact / f'{label}.json').exists()}
        if (artifact / 'confirmation/report.json').exists():
            reports.update({f'confirmation_{label}': value for label, value in
                            read(artifact / 'confirmation/report.json').items() if label in ('baseline', 'final')})
        metadata['benchmark_conditions'] = {
            label: {'conditions': report.get('conditions'), 'executions': report.get('executions', [])}
            for label, report in reports.items()}
        save(artifact / 'resume.json', metadata)
        if workspace.exists():
            workspace_tools.remove_worktree(c['fedot_repo'], workspace)
    return artifact


def research_iteration(c, state, run_dir, checkpoint):
    """Research, develop, screen, decide, and record one budgeted candidate."""
    benchmarks.require_calibrations(c)
    slot = state['slot']
    iteration, candidate = divmod(slot, c['limits']['candidates_per_iteration'])
    name = f'iteration-{iteration + 1:03d}-candidate-{candidate + 1:02d}'
    artifact = run_dir / name
    artifact.mkdir()
    state['slot'] += 1
    state['active'] = name
    checkpoint()
    workspace = artifact / 'workspace'
    parent = state['current_commit']
    record = {'candidate': name, 'parent': parent}
    decision = {'outcome': 'INCONCLUSIVE', 'reason': 'Attempt did not finish.'}
    try:
        workspace_tools.create_worktree(c['fedot_repo'], workspace, parent)
        state['calls'] += 1
        checkpoint()
        agent = Agent(c['codex'], workspace, artifact, workspace_tools.remaining(state, c['codex']['timeout']))
        # Independent sees current source only; Recursive also receives bounded history.
        history = state['history'] if c['strategy'] == 'recursive' else []
        hypothesis = agent.research(context(c, c['strategy'], history))
        record['hypothesis'] = hypothesis
        save(artifact / 'hypothesis.json', hypothesis)
        permitted = [prefix.rstrip('/') for prefix in c['permitted_paths']]
        for target in hypothesis['target_files']:
            if not any(target == prefix or target.startswith(prefix + '/') for prefix in permitted):
                raise ValueError('Hypothesis outside permitted scope')
        state['calls'] += 1
        checkpoint()
        agent.timeout = workspace_tools.remaining(state, c['codex']['timeout'])
        save(artifact / 'development.json', agent.develop(hypothesis, workspace))
        try:
            modules = []
            patch = workspace_tools.capture_patch(workspace, parent, c['permitted_paths'], hypothesis['target_files'],
                                  modified_modules=modules)
        except ValueError as error:
            decision = {'outcome': 'REJECT', 'reason': str(error)}
            raise
        (artifact / 'candidate.patch').write_text(patch)
        record['modified_modules'] = modules
        decision = screen_candidate(c, state, workspace, parent, artifact, hypothesis, patch)
        if decision['outcome'] == 'KEEP':
            # Commit exactly the staged patch that was validated, ignoring agent hooks.
            workspace_tools.git(workspace, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Autoresearch',
                '-c', 'user.email=autoresearch@localhost', '-c', 'commit.gpgsign=false',
                'commit', '-m', 'Autoresearch: ' + hypothesis['title'])
            accepted_commit = workspace_tools.git(workspace, 'rev-parse', 'HEAD')
            # Retain accepted commits across worktree removal and Git garbage collection.
            workspace_tools.git(c['fedot_repo'], 'update-ref', f'refs/autoresearch/{run_dir.name}/accepted', accepted_commit)
            state['current_commit'] = accepted_commit
    except (Exception, KeyboardInterrupt) as error:
        record['error'] = f'{type(error).__name__}: {error}'
        if decision['outcome'] == 'KEEP':
            decision = {'outcome': 'INCONCLUSIVE', 'reason': 'Could not preserve accepted candidate: ' + str(error)}
        if isinstance(error, KeyboardInterrupt):
            checkpoint()
            raise
    finally:
        if workspace.exists() and not (artifact / 'candidate.patch').exists():
            try:
                workspace_tools.git(workspace, 'add', '-A')
                (artifact / 'candidate.patch').write_text(
                    workspace_tools.git(workspace, 'diff', '--cached', '--binary', '--no-ext-diff', parent) + '\n')
            except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                save(artifact / 'patch-error.json', {'error': str(error)})
        for temporary in (workspace, artifact / 'baseline-workspace'):
            if temporary.exists():
                workspace_tools.remove_worktree(c['fedot_repo'], temporary)
    record['decision'] = decision
    if (artifact / 'validation.json').is_file():
        record['validation_outcome'] = read(artifact / 'validation.json')['status']
    save(artifact / 'decision.json', decision)
    save(artifact / 'record.json', record)
    state['history'].append(record)
    state['active'] = None
    checkpoint()
    print(f'{name}: {decision["outcome"]} — {decision["reason"]}', flush=True)


def experiment(c=None, strategy=None, run_dir=None):
    if run_dir is None:
        c = copy.deepcopy(c)
        c['strategy'] = strategy or c['strategy']
        configuration.validate_config(c)
        benchmarks.require_calibrations(c)  # Fail before creating a run or spending any agent calls.
        run_dir = Path(c['experiments_dir']) / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
        run_dir.mkdir(parents=True)
        state = {'config': c, 'started': time.time(), 'deadline': time.time() + c['limits']['deadline_seconds'],
                 'slot': 0, 'calls': 0, 'current_commit': c['base_commit'], 'history': [],
                 'active': None, 'phase': 'screening'}
        state['config_sha256'] = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
        save(run_dir / 'checkpoint.json', state)
    run_dir = Path(run_dir).resolve()
    with (run_dir / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(run_dir / 'checkpoint.json')
        c = state['config']
        configuration.validate_config(c)
        digest = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
        if digest != state['config_sha256']:
            raise ValueError('Checkpoint config changed; start a new experiment')
        def checkpoint():
            save(run_dir / 'checkpoint.json', state)
        if state['phase'] == 'complete':
            return run_dir
        benchmarks.require_calibrations(c)
        if state['active']:
            # The slot and calls were reserved before execution. Never replay ambiguous work.
            interrupted = run_dir / state['active']
            if not (interrupted / 'decision.json').exists():
                save(interrupted / 'decision.json', {'outcome': 'INCONCLUSIVE', 'reason': 'Interrupted attempt; budget retained.'})
            for workspace in (interrupted / 'workspace', interrupted / 'baseline-workspace'):
                if workspace.exists():
                    workspace_tools.remove_worktree(c['fedot_repo'], workspace)
            state['history'].append({'candidate': state['active'],
                                     'decision': read(interrupted / 'decision.json')})
            state['active'] = None
            checkpoint()
        total = c['limits']['iterations'] * c['limits']['candidates_per_iteration']
        while (state['phase'] == 'screening' and state['slot'] < total
               and state['calls'] + 2 <= c['limits']['codex_calls']
               and time.time() < state['deadline']):
            research_iteration(c, state, run_dir, checkpoint)
        if state['phase'] == 'screening':
            state['phase'] = 'confirmation'
            checkpoint()
        if state['phase'] == 'confirmation' and not state.get('confirmation_reserved'):
            # Terminal holdout: no subsequent hypotheses, even after resume.
            state['confirmation_reserved'] = True
            checkpoint()
            confirmation(c, state, run_dir / 'confirmation', state['current_commit'])
        if not (run_dir / 'confirmation/report.json').exists():
            for label in ('baseline', 'final'):
                workspace = run_dir / 'confirmation' / (label + '-workspace')
                if workspace.exists():
                    workspace_tools.remove_worktree(c['fedot_repo'], workspace)
            save(run_dir / 'confirmation/report.json', {'comparison': {
                'outcome': 'INCONCLUSIVE', 'reason': 'Confirmation interrupted; not replayed.'}})
        state['phase'] = 'complete'
        checkpoint()
        save(run_dir / 'summary.json', {'initial_commit': c['base_commit'], 'final_commit': state['current_commit'],
                                       'calls': state['calls'], 'attempts': state['slot'],
                                       'confirmation': 'confirmation/report.json'})
    return run_dir


def prepare(c):
    """Generate missing calibration phases once, never overwrite existing evidence."""
    configuration.validate_config(c)
    paths = c['acceptance'].get('calibration')
    if not c['acceptance'].get('require_calibration') or not isinstance(paths, dict) or set(paths) != {'screening', 'confirmation'}:
        raise ValueError('prepare requires explicit screening and confirmation calibration destinations')
    destinations = {phase: Path(path) for phase, path in paths.items()}
    root = Path(c['experiments_dir']).resolve()
    if len(set(destinations.values())) != 2 or any(not p.resolve().is_relative_to(root) for p in destinations.values()):
        raise ValueError('Calibration destinations must be distinct files inside experiments_dir')
    report = check(c, calibration=False)
    if report['status'] != 'ok':
        raise ValueError('Environment preflight failed: ' + '; '.join(report['errors']))
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Reject incompatible existing files before launching any new work.
        for phase, path in destinations.items():
            if path.exists():
                benchmarks.phase_calibration(c, phase)
        for phase, path in destinations.items():
            if path.exists():
                print(f'Reusing verified {phase} calibration: {path}', flush=True)
                continue
            print(f'Preparing {phase} calibration (no Codex calls)', flush=True)
            artifact = benchmarks.reproducibility(c, phase=phase)
            source = artifact / 'calibration.json'
            if not source.is_file():
                raise ValueError(f'{phase} calibration incomplete; inspect {artifact / "report.json"}. No campaign started.')
            candidate = copy.deepcopy(c)
            candidate['acceptance']['calibration'][phase] = str(source)
            evidence = benchmarks.phase_calibration(candidate, phase)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic publication; do not replace an existing calibration.
            temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            try:
                save(temporary, evidence)
                os.link(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        benchmarks.require_calibrations(c)
    return destinations['screening'].parent
