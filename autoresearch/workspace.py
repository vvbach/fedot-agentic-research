"""Isolated Git worktrees, immutable candidate patches, and differential validation."""
import copy
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from .agent import process, safe_path
from .memory import read, save


def git(repo, *args):
    command = ['git', '-C', str(repo), *args]
    result = subprocess.run(command, capture_output=True, timeout=30)
    if result.returncode:
        diagnostic = result.stderr.decode('utf-8', errors='replace').strip()
        raise RuntimeError(f'Git failed ({result.returncode}): {shlex.join(command)}\n{diagnostic}')
    # Keep diff context markers (a trailing space can be a required blank line).
    return result.stdout.decode('utf-8', errors='surrogateescape').rstrip('\n')


def create_worktree(repo, workspace, commit):
    workspace = Path(workspace).resolve()
    if workspace == Path(repo).resolve() or workspace.exists():
        raise ValueError('Worktree destination must be new')
    git(repo, 'worktree', 'add', '--detach', str(workspace), commit)
    return workspace


def remove_worktree(repo, workspace):
    if Path(workspace).resolve() == Path(repo).resolve():
        raise ValueError('Refusing to remove original checkout')
    git(repo, 'worktree', 'remove', '--force', str(workspace))


def untracked_files(workspace):
    return {p for p in git(workspace, 'ls-files', '--others', '--exclude-standard', '-z').split('\0') if p}


def capture_patch(workspace, parent, permitted, targets, *, stage=True, generated=(), modified_modules=None):
    # Include untracked files, renames, modes, and deletions; agents must not commit.
    if git(workspace, 'rev-parse', 'HEAD') != parent:
        raise ValueError('Developer changed HEAD')
    if stage:
        git(workspace, 'add', '-A')
    else:
        unknown = untracked_files(workspace) - set(generated)
        if unknown:
            raise ValueError('Forbidden untracked change: ' + ', '.join(sorted(unknown)))
        unstaged = git(workspace, 'diff', '--name-only', '--no-ext-diff')
        if unstaged:
            raise ValueError('Source changed during evaluation: ' + unstaged)
    paths = git(workspace, 'diff', '--cached', '--name-only', '--no-renames', '-z', parent).split('\0')
    paths = [p for p in paths if p]
    if not paths:
        raise ValueError('Empty candidate patch')
    for p in paths:
        if not safe_path(p) or p not in targets or not any(
                p == prefix.rstrip('/') or p.startswith(prefix.rstrip('/') + '/') for prefix in permitted):
            raise ValueError(f'Forbidden change: {p}')
        entries = git(workspace, 'ls-files', '-s', '--', p)
        if entries and entries.split()[0] not in ('100644', '100755'):
            raise ValueError(f'Symlink/submodule forbidden: {p}')
        if (Path(workspace) / p).is_symlink():
            raise ValueError(f'Symlink forbidden: {p}')
    if modified_modules is not None:
        modified_modules.extend(paths)
    return git(workspace, 'diff', '--cached', '--binary', '--no-ext-diff', parent) + '\n'


def evaluated_patch(c, workspace, parent, artifact, hypothesis, phase):
    """Archive verified runtime output; never stage it or delete worktree files."""
    before = set(read(artifact / 'evaluation-source.json')['untracked_before'])
    generated = []
    for name in sorted(untracked_files(workspace) - before):
        path = Path(name)
        source = workspace / path
        if (path.parts[0] == 'catboost_info' and len(path.parts) > 1 and source.is_file()
                and not any((workspace / Path(*path.parts[:i])).is_symlink()
                            for i in range(1, len(path.parts) + 1))):
            generated.append(name)
            target = artifact / 'generated' / phase / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    save(artifact / f'generated-{phase}.json', {'files': generated})
    return capture_patch(workspace, parent, c['permitted_paths'], hypothesis['target_files'],
                         stage=False, generated=generated)


def remaining(state, limit):
    seconds = min(limit, state['deadline'] - time.time())
    if seconds <= 0:
        raise TimeoutError('Overall experiment deadline reached')
    return seconds


def source_guard(workspace):
    return ('from pathlib import Path\nimport fedot\n'
            f'if not Path(fedot.__file__).resolve().is_relative_to(Path({str(workspace)!r}).resolve()):\n'
            '    raise SystemExit("FEDOT import escaped assigned worktree: " + str(fedot.__file__))\n')


def infrastructure_error(diagnostic):
    return any(marker in diagnostic for marker in (
        'No module named', 'ModuleNotFoundError', 'ImportError:',
        'FEDOT import escaped assigned worktree'))


def pytest_bootstrap(workspace, report, selected=None):
    # An inline plugin preserves configured pytest arguments and records exact node IDs.
    return source_guard(workspace) + f'''
import json, sys, pytest
from pathlib import Path
class Evidence:
    def __init__(self):
        self.reports = []
    def pytest_runtest_logreport(self, report):
        self.reports.append(dict(nodeid=report.nodeid, when=report.when,
            outcome=report.outcome, diagnostic=str(report.longrepr) if report.failed else ""))
    def pytest_collectreport(self, report):
        if report.failed:
            self.reports.append(dict(nodeid=report.nodeid, when="collect",
                outcome="failed", diagnostic=str(report.longrepr)))
    def pytest_collection_modifyitems(self, config, items):
        selected = {selected!r}
        if selected is not None:
            removed = [item for item in items if item.nodeid not in selected]
            items[:] = [item for item in items if item.nodeid in selected]
            config.hook.pytest_deselected(items=removed)
evidence = Evidence()
try:
    code = pytest.main(sys.argv[1:], plugins=[evidence])
finally:
    Path({str(report)!r}).write_text(json.dumps(evidence.reports))
raise SystemExit(code)
'''


def validate(c, state, workspace, artifact, selected=None, compare_baseline=True):
    results = []
    for i, template in enumerate(c['validation_commands']):
        command = [token.format(python=c['python'], workspace=str(workspace)) for token in template]
        # Pin the FEDOT package in the same interpreter that runs pytest/unittest.
        configured = command[:]
        guard = source_guard(workspace)
        report_path = artifact / f'test-{i}.json'
        if command[:3] == [c['python'], '-m', 'pytest']:
            command = [c['python'], '-c', pytest_bootstrap(workspace, report_path, selected),
                       *command[3:]]
        elif command[:2] == [c['python'], '-m'] and len(command) >= 3:
            command = [c['python'], '-c', guard + '\nimport runpy\n'
                       f'runpy.run_module({command[2]!r}, run_name="__main__", alter_sys=True)\n', *command[3:]]
        else:
            preflight = process([c['python'], '-c', guard], workspace,
                                remaining(state, c['limits']['test_timeout']),
                                artifact / f'import-{i}.log', env=dict(
                                    os.environ, PYTHONPATH=str(workspace), PYTHONNOUSERSITE='1'))
            if preflight['status'] != 'ok':
                return {'status': 'infrastructure_error', 'commands': results + [preflight]}
        env = dict(os.environ, PYTHONPATH=str(workspace), PYTHONNOUSERSITE='1')
        result = process(command, workspace, remaining(state, c['limits']['test_timeout']),
                         artifact / f'test-{i}.log', env=env)
        results.append(result)
        result['configured_command'] = configured
        reports = read(report_path) if report_path.is_file() else []
        result['test_reports'] = reports
        if result['status'] != 'ok':
            log = artifact / f'test-{i}.log'
            diagnostic = log.read_text(errors='replace') if log.is_file() else ''
            infrastructure = infrastructure_error(diagnostic)
            failed = {}
            for report in reports:
                if report['outcome'] == 'failed' and report['when'] != 'collect':
                    node = report['nodeid']
                    previous = failed.get(node, {}).get('diagnostic', '')
                    failed[node] = dict(report, diagnostic=previous + '\n' + report['diagnostic'])
            evidence = {'status': 'infrastructure_error', 'commands': results,
                        'failed_tests': sorted(failed),
                        'reason': 'Required validation is incomplete or affected by infrastructure.'}
            if not compare_baseline:
                evidence['status'] = ('invalid' if result.get('returncode') == 1 and not infrastructure
                                      else 'infrastructure_error')
                return evidence
            if not failed or result.get('returncode') != 1:
                return evidence
            return compare_failed_tests(c, state, artifact, i, template, failed, evidence)
    return {'status': 'ok', 'commands': results}


def compare_failed_tests(c, state, artifact, i, template, failed, evidence):
    """Reject only candidate-only regressions established on the pinned baseline."""
    baseline_dir = artifact / f'baseline-validation-{i}'
    baseline_dir.mkdir()
    baseline_workspace = baseline_dir / 'workspace'
    baseline_config = copy.deepcopy(c)
    baseline_config['validation_commands'] = [template]
    comparison = {'base_commit': c['base_commit'], 'selected_tests': sorted(failed)}
    evidence['baseline_comparison'] = comparison
    try:
        create_worktree(c['fedot_repo'], baseline_workspace, c['base_commit'])
        baseline = validate(baseline_config, state, baseline_workspace, baseline_dir,
                            selected=sorted(failed), compare_baseline=False)
        save(baseline_dir / 'validation.json', baseline)
        baseline_reports = [r for cmd in baseline['commands'] for r in cmd.get('test_reports', [])]
        baseline_failed = {r['nodeid'] for r in baseline_reports if r['outcome'] == 'failed'}
        baseline_passed = {r['nodeid'] for r in baseline_reports if r['when'] == 'call' and r['outcome'] == 'passed'} - baseline_failed
        # A timeout/collection error cannot establish successful baseline validation.
        if any(cmd['status'] not in ('ok', 'failed') or cmd.get('returncode') not in (0, 1)
               for cmd in baseline['commands']):
            baseline_passed = set()
        missing_deps = {node for node, r in failed.items() if infrastructure_error(r['diagnostic'])}
        regressions = (set(failed) - missing_deps) & baseline_passed
        comparison.update(pre_existing_failures=sorted(set(failed) & baseline_failed),
                          regressions=sorted(regressions), infrastructure_failures=sorted(missing_deps),
                          unresolved=sorted(set(failed) - baseline_failed - baseline_passed),
                          evidence=str(baseline_dir / 'validation.json'))
        if regressions:
            evidence.update(status='invalid', reason='Candidate-only test regressions: ' + ', '.join(sorted(regressions)))
        else:
            evidence['reason'] = 'Required validation unresolved: shared failures, missing dependencies, or incomplete baseline evidence.'
    except Exception as error:
        comparison['error'] = str(error)
    finally:
        if baseline_workspace.exists():
            remove_worktree(c['fedot_repo'], baseline_workspace)
    return evidence
