"""Research iterations, checkpoint recovery, and terminal holdout reporting."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from .agent import Agent
from . import benchmark as benchmarks, config as configuration, workspace as workspace_tools
from .evaluator import evaluate
from .memory import context, read, save


def check(c, *, calibration=True):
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
        baseline, candidate = benchmarks.paired_benchmark(
            c, state, [baseline_workspace, workspace],
            artifact, ['baseline', 'candidate'], 'screening')
    finally:
        if baseline_workspace.exists():
            workspace_tools.remove_worktree(c['fedot_repo'], baseline_workspace)

    if workspace_tools.evaluated_patch(c, workspace, parent, artifact, hypothesis, 'screening') != patch:
        return {'outcome': 'INCONCLUSIVE', 'reason': 'Source changed during benchmark.'}

    return benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')


def confirmation(c, state, artifact, final_commit):
    """Terminal holdout report; it never changes the screening selection."""

    artifact.mkdir(exist_ok=True)

    if final_commit == c['base_commit']:
        report = {'status': 'skipped', 'reason': 'NO_ACCEPTED_CANDIDATE'}
        save(artifact / 'report.json', report)
        return report

    reports = {}

    try:
        baseline_workspace = artifact / 'baseline-workspace'
        workspace = artifact / 'final-workspace'

        try:
            workspace_tools.create_worktree(c['fedot_repo'], baseline_workspace, c['base_commit'])
            workspace_tools.create_worktree(c['fedot_repo'], workspace, final_commit)

            reports['baseline'], reports['final'] = benchmarks.paired_benchmark(
                c, state, [baseline_workspace, workspace], artifact, ['baseline', 'final'], 'confirmation')

            reports['comparison'] = benchmarks.evaluate_benchmarks(c, reports['baseline'], reports['final'], 'confirmation')
        finally:
            for temporary in (baseline_workspace, workspace):
                if temporary.exists():
                    workspace_tools.remove_worktree(c['fedot_repo'], temporary)
    except Exception as error:
        reports['comparison'] = {'outcome': 'INCONCLUSIVE', 'reason': str(error)}

    save(artifact / 'report.json', reports)
    return reports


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
            patch = workspace_tools.capture_patch(
                workspace, parent, c['permitted_paths'], hypothesis['target_files'],
                modified_modules=modules)
        except ValueError as error:
            decision = {'outcome': 'REJECT', 'reason': str(error)}
            raise

        (artifact / 'candidate.patch').write_text(patch)
        record['modified_modules'] = modules

        decision = screen_candidate(c, state, workspace, parent, artifact, hypothesis, patch)

        if decision['outcome'] == 'KEEP':
            # Commit exactly the staged patch that was validated, ignoring agent hooks.
            workspace_tools.git(
                workspace, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Autoresearch',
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

        state = {
            'config': c,
            'started': time.time(),
            'deadline': time.time() + c['limits']['deadline_seconds'],
            'slot': 0,
            'calls': 0,
            'current_commit': c['base_commit'],
            'history': [],
            'active': None,
            'phase': 'screening',
        }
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
