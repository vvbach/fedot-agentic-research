"""Campaign recovery, validation, worktree and adapter regression tests."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

import main
from autoresearch import runner, config as configuration, workspace as workspace_tools, benchmark as benchmarks
from autoresearch.evaluator import evaluate
from autoresearch.memory import read, save

PATCH = ('diff --git a/fedot/change.py b/fedot/change.py\n'
         '--- a/fedot/change.py\n+++ b/fedot/change.py\n'
         '@@ -1 +1 @@\n-old\n+new\n')


@pytest.fixture
def candidate(tmp_path):
    current = configuration.load_config(configuration.ROOT / 'tests/fixtures/legacy.yaml')
    current['validation_commands'] = [['{python}', '-m', 'pytest', '-q', 'test/unit']]
    original = copy.deepcopy(current)
    original.update(base_commit='a' * 40, fedot_repo=str(tmp_path / 'FEDOT'))
    current.update(base_commit=original['base_commit'], fedot_repo=original['fedot_repo'])
    for key in ('python', 'amlb_python', 'fedot_python'):
        original[key] = '/old/env/bin/python'
    original['validation_commands'] = [['{python}', '-m', 'pytest', '-q', 'test/unit']]
    directory = tmp_path / 'original-run' / 'iteration-001-candidate-01'
    directory.mkdir(parents=True)
    return directory, current, original


@pytest.fixture
def external(monkeypatch):
    def create(repo, workspace, commit):
        workspace.mkdir()
        return workspace

    def fake_git(repo, *args):
        if args[:2] == ('ls-files', '--others'):
            return ''
        raise AssertionError(f'Unexpected Git command: {args}')

    def fake_benchmark(c, state, workspace, artifact, phase):
        assert workspace.exists()
        higher = any(p.name in ('candidate', 'final') for p in (artifact, artifact.parent))
        return {'status': 'ok', 'conditions': dict(c['benchmark'][phase], **{k: c['benchmark'][k] for k in ('max_runtime_seconds', 'cores', 'max_mem_size_mb')}), 'rows': [
            {'task': d['name'], 'seed': seed, 'fold': fold, 'metric': d['metric'],
             'score': 1.02 if higher else 1.0} for d in c['benchmark'][phase]['datasets']
             for seed in c['benchmark'][phase]['seeds'] for fold in c['benchmark'][phase]['folds']]}

    mocks = SimpleNamespace(
        create=Mock(side_effect=create), git=Mock(side_effect=fake_git),
        capture=Mock(return_value=PATCH),
        process=Mock(return_value={'status': 'ok', 'returncode': 0}),
        benchmark=Mock(side_effect=fake_benchmark),
        agent=Mock(side_effect=AssertionError('Codex must never be called')))
    monkeypatch.setattr(workspace_tools, 'create_worktree', mocks.create)
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, path: shutil.rmtree(path))
    monkeypatch.setattr(workspace_tools, 'git', mocks.git)
    monkeypatch.setattr(workspace_tools, 'capture_patch', mocks.capture)
    monkeypatch.setattr(workspace_tools, 'process', mocks.process)
    monkeypatch.setattr(benchmarks, 'process', mocks.process)
    monkeypatch.setattr(benchmarks, 'benchmark', mocks.benchmark)
    monkeypatch.setattr(runner, 'Agent', mocks.agent)
    monkeypatch.setattr(benchmarks, 'require_calibrations', lambda c: None)
    return mocks


@pytest.mark.parametrize('diagnostic,returncode,status,outcome', [
    ('No module named pytest', 1, 'failed', 'INCONCLUSIVE'),
    ('ModuleNotFoundError: No module named numpy', 1, 'failed', 'INCONCLUSIVE'),
    ('FEDOT import escaped assigned worktree: /other/fedot', 1, 'failed', 'INCONCLUSIVE'),
    ('ERROR collecting tests', 2, 'failed', 'INCONCLUSIVE'),
    ('1 failed, 5 passed', 1, 'failed', 'INCONCLUSIVE'),
    ('', None, 'timeout', 'INCONCLUSIVE'),
    ('', None, 'infrastructure_error', 'INCONCLUSIVE'),
])
def test_validation_failure_classification(candidate, external, diagnostic, returncode, status, outcome):
    directory, current, _ = candidate
    def fail(command, cwd, timeout, log, **kwargs):
        Path(log).write_text(diagnostic)
        return {'status': status, 'returncode': returncode}
    external.process.side_effect = fail
    validation = workspace_tools.validate(current, {'deadline': time.time() + 300}, directory, directory)
    assert evaluate({}, {}, current['acceptance'], validation['status'])['outcome'] == outcome
    external.benchmark.assert_not_called()
    external.agent.assert_not_called()


def test_wrong_checkout_guard(monkeypatch, tmp_path):
    workspace = tmp_path / 'candidate'
    monkeypatch.setitem(sys.modules, 'fedot', SimpleNamespace(__file__=str(tmp_path / 'other/fedot/__init__.py')))
    with pytest.raises(SystemExit, match='FEDOT import escaped assigned worktree'):
        exec(workspace_tools.source_guard(workspace), {})
    monkeypatch.setitem(sys.modules, 'fedot', SimpleNamespace(__file__=str(workspace / 'fedot/__init__.py')))
    exec(workspace_tools.source_guard(workspace), {})


def test_python_paths_preserve_venv_and_are_project_relative(tmp_path):
    config = yaml.safe_load((configuration.ROOT / 'tests/fixtures/legacy.yaml').read_text())
    elsewhere = tmp_path / 'config.yaml'
    elsewhere.write_text(yaml.safe_dump(config))
    loaded = configuration.load_config(elsewhere)
    assert loaded['python'] == str(configuration.ROOT.parent / 'automlbenchmark/frameworks/FEDOT/venv/bin/python')
    assert loaded['amlb_python'] == str(configuration.ROOT.parent / 'automlbenchmark/.venv/bin/python')
    assert '/venv/bin/python' in loaded['fedot_python']


def test_cli_authorization_and_existing_resume(candidate, monkeypatch):
    directory, current, _ = candidate
    experiment = Mock(return_value=directory.parent)
    monkeypatch.setattr(main, 'experiment', experiment)
    monkeypatch.setattr(main, 'load_config', Mock(side_effect=AssertionError('Use frozen checkpoint')))
    monkeypatch.setattr(sys, 'argv', ['main.py', 'resume', '--run-dir', str(directory.parent)])
    with pytest.raises(SystemExit):
        main.main()
    experiment.assert_not_called()
    monkeypatch.setattr(sys, 'argv', ['main.py', 'resume', '--run-dir', str(directory.parent), '--authorize'])
    assert main.main() == 0
    experiment.assert_called_once_with(run_dir=str(directory.parent))


def test_decision_rules_unchanged(candidate):
    _, _, original = candidate
    rules = original['acceptance']
    b = {'status': 'ok', 'conditions': {'repetitions': 3}, 'rows': [
        {'task': 't', 'seed': 42, 'fold': i, 'metric': 'auc', 'score': 1.0, 'repetition': rep}
        for i in range(rules['min_pairs']) for rep in range(3)]}
    c = copy.deepcopy(b)
    assert evaluate(b, c, rules)['outcome'] == 'INCONCLUSIVE'
    for row in c['rows']:
        row['score'] = 0.5
    assert evaluate(b, c, rules)['outcome'] == 'REJECT'


def test_amlb_adapter_uses_configured_venv_and_guards_checkout(candidate, monkeypatch, tmp_path):
    _, current, _ = candidate
    workspace = tmp_path / 'candidate-source'
    workspace.mkdir()
    artifact = tmp_path / 'benchmark'
    def fake_process(command, cwd, timeout, log, **kwargs):
        assert command[0] == current['amlb_python']
        if command[1] == '-c':
            assert ('TaskConstraint(name=name, **values)' in command[2] or 'adapter.run(data, Namespace())' in command[2])
            return {'status': 'ok'}
        assert command[2] == 'FEDOT'
        output = Path(command[command.index('-o') + 1]) / 'evaluation/scores'
        output.mkdir(parents=True)
        rows = ['task,fold,seed,metric,result,duration']
        settings = current['benchmark']['screening']
        seed = int(command[command.index('-X') + 1].split('=')[1])
        for dataset in settings['datasets']:
            for fold in settings['folds']:
                    rows.append(f'{dataset["name"]},{fold},{seed},{dataset["metric"]},0.8,10.5')
        (output / 'results.csv').write_text('\n'.join(rows) + '\n')
        with (artifact / 'fedot-imports.jsonl').open('a') as stream:
            stream.write(json.dumps({
                'preflight': False, 'workspace': str(workspace),
                'fedot_file': str(workspace / 'fedot/__init__.py'),
                'api_file': str(workspace / 'fedot/api/main.py')}) + '\n')
        return {'status': 'ok'}
    monkeypatch.setattr(workspace_tools, 'process', fake_process)
    monkeypatch.setattr(benchmarks, 'process', fake_process)
    result = benchmarks.benchmark(current, {'deadline': time.time() + 30}, workspace, artifact, 'screening')
    assert result['status'] == 'ok'
    assert all(row['duration_seconds'] == 10.5 for row in result['rows'])
    adapter = (artifact / 'amlb-launcher.py').read_text()
    assert current['fedot_python'] in adapter
    assert 'PYTHONPATH' in adapter
    assert not (artifact / 'user/frameworks.yaml').exists()
    assert 'frameworks' not in yaml.safe_load((artifact / 'user/config.yaml').read_text())
    script = (artifact / 'fedot-exec.py').read_text()
    assert str(workspace) in script
    monkeypatch.setitem(sys.modules, 'fedot', SimpleNamespace(__file__='/wrong/fedot/__init__.py'))
    with pytest.raises(SystemExit, match='FEDOT import escaped assigned worktree'):
        exec(script, {})


def test_run_and_check_cli_preserved(candidate, monkeypatch):
    directory, current, _ = candidate
    experiment = Mock(return_value=directory.parent)
    check = Mock(return_value={'status': 'ok', 'errors': []})
    monkeypatch.setattr(main, 'experiment', experiment)
    monkeypatch.setattr(main, 'check', check)
    monkeypatch.setattr(main, 'load_config', lambda path: current)
    monkeypatch.setattr(sys, 'argv', ['main.py', 'check'])
    assert main.main() == 0
    check.assert_called_once_with(current)
    experiment.assert_not_called()
    monkeypatch.setattr(sys, 'argv', ['main.py', 'run', '--strategy', 'recursive', '--authorize'])
    assert main.main() == 0
    experiment.assert_called_once_with(current, 'recursive')


@pytest.mark.parametrize('candidate_error,baseline_outcome,baseline_error,expected', [
    ('AssertionError: wrong value', 'failed', 'AssertionError: wrong value', 'INCONCLUSIVE'),
    ('AssertionError: wrong value', 'passed', '', 'REJECT'),
    ("ModuleNotFoundError: Install topological dependencies with 'pip install fedot[extra]'",
     'failed', 'ModuleNotFoundError: Install topological dependencies', 'INCONCLUSIVE'),
    ('ModuleNotFoundError: optional dependency', 'passed', '', 'INCONCLUSIVE'),
    ('AssertionError: wrong value', 'timeout', '', 'INCONCLUSIVE'),
    ('AssertionError: wrong value', 'skipped', '', 'INCONCLUSIVE'),
])
def test_failed_tests_compared_with_original_base(candidate, external, candidate_error,
                                                baseline_outcome, baseline_error, expected):
    directory, current, original = candidate
    node = 'test/unit/test_example.py::test_example[one]'
    def fake_validation(command, cwd, timeout, log, **kwargs):
        baseline = 'baseline-validation-0' in Path(cwd).parts
        assert command[-2:] == ['-q', 'test/unit']
        assert kwargs['env']['PYTHONPATH'] == str(cwd)
        assert str(cwd) in command[2]  # The same-process import guard names this worktree.
        if baseline:
            assert f'selected = {[node]!r}' in command[2]
            if baseline_outcome == 'timeout':
                return {'status': 'timeout', 'returncode': None}
        outcome = baseline_outcome if baseline else 'failed'
        error = baseline_error if baseline else candidate_error
        Path(log).write_text(error)
        Path(log).with_suffix('.json').write_text(json.dumps([
            {'nodeid': node, 'when': 'call', 'outcome': outcome, 'diagnostic': error}]))
        return {'status': 'failed' if outcome == 'failed' else 'ok',
                'returncode': 1 if outcome == 'failed' else 0}
    external.process.side_effect = fake_validation
    result = directory
    validation = workspace_tools.validate(current, {'deadline': time.time() + 300}, directory, result)
    save(result / 'validation.json', validation)
    assert evaluate({}, {}, current['acceptance'], validation['status'])['outcome'] == expected
    evidence = read(result / 'validation.json')['baseline_comparison']
    assert evidence['selected_tests'] == [node]
    assert evidence['base_commit'] == original['base_commit']
    assert external.create.call_args_list[0].args[-1] == original['base_commit']
    assert external.process.call_count == 2
    assert (result / 'test-0.log').read_text() == candidate_error
    if baseline_outcome == 'failed':
        assert evidence['pre_existing_failures'] == [node]
    if expected == 'REJECT':
        assert evidence['regressions'] == [node]
    external.benchmark.assert_not_called()
    external.agent.assert_not_called()


def test_mixed_dependencies_and_confirmed_regression(candidate, external):
    directory, current, _ = candidate
    def fake(command, cwd, timeout, log, **kwargs):
        baseline = 'baseline-validation-0' in Path(cwd).parts
        reports = [
            {'nodeid': 'test/unit/t.py::optional', 'when': 'call', 'outcome': 'failed',
             'diagnostic': 'ModuleNotFoundError: Install topological dependencies'},
            {'nodeid': 'test/unit/t.py::regression', 'when': 'call',
             'outcome': 'passed' if baseline else 'failed', 'diagnostic': 'AssertionError'},
        ]
        Path(log).write_text('ModuleNotFoundError: Install topological dependencies')
        Path(log).with_suffix('.json').write_text(json.dumps(reports))
        return {'status': 'failed', 'returncode': 1}
    external.process.side_effect = fake
    result = directory
    validation = workspace_tools.validate(current, {'deadline': time.time() + 300}, directory, result)
    save(result / 'validation.json', validation)
    assert validation['status'] == 'invalid'
    comparison = read(result / 'validation.json')['baseline_comparison']
    assert comparison['regressions'] == ['test/unit/t.py::regression']
    assert comparison['pre_existing_failures'] == ['test/unit/t.py::optional']


def installed_constraint_class():
    # Inspect this checkout's actual dataclass without importing AMLB or its dependencies.
    import ast
    from dataclasses import dataclass
    source = configuration.ROOT.parent / 'automlbenchmark/amlb/frameworks/definitions.py'
    if not source.is_file():
        pytest.skip('Local AMLB checkout not available')
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'TaskConstraint')
    namespace = {'dataclass': dataclass}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['TaskConstraint']


@pytest.mark.parametrize('invalid', [False, True])
def test_constraint_compatibility_and_preflight(candidate, monkeypatch, tmp_path, invalid):
    _, current, _ = candidate
    constraint = installed_constraint_class()
    monkeypatch.setitem(sys.modules, 'amlb.frameworks.definitions', SimpleNamespace(TaskConstraint=constraint))
    monkeypatch.setitem(sys.modules, 'amlb.__version__', SimpleNamespace(__version__='dev-test'))
    calls = []
    def fake_process(command, cwd, timeout, log, **kwargs):
        calls.append(command)
        if command[1] != '-c':
            return {'status': 'timeout'}  # No real benchmark job.
        if 'TaskConstraint(name=name, **values)' not in command[2]:
            return {'status': 'ok'}  # Source/adapter preflight is mocked here.
        constraints_path = Path(log).parent / 'user/constraints.yaml'
        constraints = yaml.safe_load(constraints_path.read_text())
        if invalid:
            constraints['minimal']['unsupported'] = 1
            constraints_path.write_text(yaml.safe_dump(constraints))
        try:
            exec(command[2], {})  # Only the lightweight dataclass/YAML checks.
        except TypeError as error:
            Path(log).write_text(str(error))
            return {'status': 'failed', 'returncode': 1}
        return {'status': 'ok', 'returncode': 0}
    monkeypatch.setattr(workspace_tools, 'process', fake_process)
    monkeypatch.setattr(benchmarks, 'process', fake_process)
    artifact = tmp_path / 'benchmark'
    result = benchmarks.benchmark(current, {'deadline': time.time() + 30}, tmp_path, artifact, 'screening')
    constraints = yaml.safe_load((artifact / 'user/constraints.yaml').read_text())
    assert 'max_mem_size_mb' not in constraints['minimal']
    tasks = yaml.safe_load((artifact / 'tasks.yaml').read_text())
    assert all(t['max_mem_size_mb'] == 4096 for t in tasks)
    assert result['status'] == 'infrastructure_error'
    if invalid:
        assert len(calls) == 1 and not result['executions']
        assert 'preflight failed' in result['error']
        assert 'unsupported' in (artifact / 'preflight.log').read_text()
    else:
        constraint(name='minimal', **constraints['minimal'])
        assert len(calls) == 3
        assert read(artifact / 'preflight.json')['status'] == 'ok'


def test_real_temporary_git_worktree_patch_and_stderr(tmp_path):
    # Git is inexpensive; this verifies actual apply/cleanup without touching FEDOT.
    repo = tmp_path / 'repo'
    repo.mkdir()
    workspace_tools.git(repo, 'init', '-q')
    (repo / 'fedot').mkdir()
    (repo / 'fedot/change.py').write_text('old\n\n')
    workspace_tools.git(repo, 'add', '.')
    workspace_tools.git(repo, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Test',
               '-c', 'user.email=test@localhost', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'base')
    base = workspace_tools.git(repo, 'rev-parse', 'HEAD')
    work = workspace_tools.create_worktree(repo, tmp_path / 'first', base)
    try:
        (work / 'fedot/change.py').write_text('new\n\n')
        expected = workspace_tools.capture_patch(work, base, ['fedot/'], ['fedot/change.py'])
        patch = tmp_path / 'original.patch'
        patch.write_text(expected)
    finally:
        workspace_tools.remove_worktree(repo, work)
    work = workspace_tools.create_worktree(repo, tmp_path / 'second', base)
    try:
        workspace_tools.git(work, 'apply', '--index', '--binary', str(patch))
        assert workspace_tools.capture_patch(work, base, ['fedot/'], ['fedot/change.py']) == expected
        assert (repo / 'fedot/change.py').read_text() == 'old\n\n'
        with pytest.raises(RuntimeError, match='patch does not apply') as error:
            workspace_tools.git(work, 'apply', '--index', '--binary', str(patch))
        assert 'Git failed' in str(error.value) and 'change.py' in str(error.value)
    finally:
        workspace_tools.remove_worktree(repo, work)
    assert not work.exists()


def test_pytest_evidence_plugin_selects_only_failed_tests(tmp_path):
    # Tiny synthetic tests exercise the inline plugin; no FEDOT suite is imported.
    from autoresearch.agent import process
    import os
    (tmp_path / 'fedot').mkdir()
    (tmp_path / 'fedot/__init__.py').write_text('')
    tests = tmp_path / 'test_tiny.py'
    tests.write_text('def test_pass():\n    assert True\n\ndef test_fail():\n    assert False\n')
    report = tmp_path / 'evidence.json'
    node = 'test_tiny.py::test_fail'
    command = [sys.executable, '-c', workspace_tools.pytest_bootstrap(tmp_path, report, [node]),
               '-q', str(tests)]
    log = tmp_path / 'test.log'
    result = process(command, tmp_path, 15, log, env=dict(os.environ, PYTHONPATH=str(tmp_path),
                     PYTHONNOUSERSITE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'))
    assert result['returncode'] == 1
    reports = read(report)
    assert {r['nodeid'] for r in reports} == {node}
    assert any(r['outcome'] == 'failed' and 'assert False' in r['diagnostic'] for r in reports)
    assert '1 deselected' in log.read_text()


@pytest.fixture
def staged_workspace(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    workspace_tools.git(repo, 'init', '-q')
    (repo / 'fedot').mkdir()
    (repo / 'fedot/change.py').write_text('old\n')
    (repo / 'catboost_info').mkdir()
    (repo / 'catboost_info/tracked.txt').write_text('tracked user data\n')
    workspace_tools.git(repo, 'add', '.')
    workspace_tools.git(repo, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Test',
               '-c', 'user.email=test@localhost', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'base')
    base = workspace_tools.git(repo, 'rev-parse', 'HEAD')
    workspace = workspace_tools.create_worktree(repo, tmp_path / 'workspace', base)
    (workspace / 'fedot/change.py').write_text('new\n')
    hypothesis = {'title': 'Change', 'description': 'Change FEDOT', 'target_files': ['fedot/change.py'],
                  'expected_improvement': 'Less work', 'validation_plan': 'Configured tests'}
    config = configuration.load_config(configuration.ROOT / 'tests/fixtures/legacy.yaml')
    config.update(fedot_repo=str(repo), base_commit=base, experiments_dir=str(tmp_path / 'experiments'))
    artifact = tmp_path / 'original-run' / 'iteration-001-candidate-01'
    artifact.mkdir(parents=True)
    patch = workspace_tools.capture_patch(workspace, base, config['permitted_paths'], hypothesis['target_files'])
    (artifact / 'candidate.patch').write_text(patch)
    save(artifact / 'evaluation-source.json', {'untracked_before': sorted(workspace_tools.untracked_files(workspace))})
    yield SimpleNamespace(repo=repo, workspace=workspace, base=base, config=config,
                          hypothesis=hypothesis, artifact=artifact, patch=patch)
    if workspace.exists():
        workspace_tools.remove_worktree(repo, workspace)


def test_runtime_catboost_output_is_archived_without_staging(staged_workspace):
    s = staged_workspace
    output = s.workspace / 'catboost_info/catboost_training.json'
    output.write_text('{"generated": true}\n')
    actual = workspace_tools.evaluated_patch(s.config, s.workspace, s.base, s.artifact, s.hypothesis, 'validation')
    assert actual == s.patch == (s.artifact / 'candidate.patch').read_text()
    assert output.exists()  # Artifact handling does not delete anything in the source tree.
    assert not workspace_tools.git(s.workspace, 'ls-files', '--', 'catboost_info/catboost_training.json')
    assert (s.artifact / 'generated/validation/catboost_info/catboost_training.json').read_bytes() == output.read_bytes()
    # Existing outputs can be updated during later benchmark phases and remain untracked.
    output.write_text('{"generated": "benchmark"}\n')
    assert workspace_tools.evaluated_patch(s.config, s.workspace, s.base, s.artifact, s.hypothesis, 'screening') == s.patch
    assert workspace_tools.git(s.workspace, 'diff', '--cached', '--name-only') == 'fedot/change.py'


@pytest.mark.parametrize('kind', ['source', 'unknown', 'tracked_artifact', 'preexisting_artifact', 'symlink'])
def test_post_evaluation_scope_and_user_files_remain_protected(staged_workspace, kind):
    s = staged_workspace
    if kind == 'source':
        path = s.workspace / 'fedot/change.py'
        path.write_text('unauthorized second change\n')
    elif kind == 'unknown':
        path = s.workspace / 'unknown-user.txt'
        path.write_text('user data\n')
    elif kind == 'tracked_artifact':
        path = s.workspace / 'catboost_info/tracked.txt'
        path.write_text('overwritten\n')
    elif kind == 'preexisting_artifact':
        path = s.workspace / 'catboost_info/preexisting.json'
        path.write_text('user data\n')
        save(s.artifact / 'evaluation-source.json', {'untracked_before': ['catboost_info/preexisting.json']})
    else:
        path = s.workspace / 'catboost_info/link.json'
        path.symlink_to(s.repo / 'catboost_info/tracked.txt')
    with pytest.raises(ValueError):
        workspace_tools.evaluated_patch(s.config, s.workspace, s.base, s.artifact, s.hypothesis, 'validation')
    assert path.exists()
    assert (s.repo / 'catboost_info/tracked.txt').read_text() == 'tracked user data\n'
    assert (s.artifact / 'candidate.patch').read_text() == s.patch


def test_developer_catboost_output_is_still_forbidden(staged_workspace):
    s = staged_workspace
    (s.workspace / 'catboost_info/catboost_training.json').write_text('{}')
    with pytest.raises(ValueError, match='Forbidden change: catboost_info'):
        workspace_tools.capture_patch(s.workspace, s.base, s.config['permitted_paths'], s.hypothesis['target_files'])


def mocked_benchmark(c, state, workspace, artifact, phase):
    (workspace / 'catboost_info/benchmark.json').write_text('{}')
    score = 1.02 if any(p.name in ('candidate', 'final') for p in (artifact, artifact.parent)) else 1.0
    return {'status': 'ok', 'conditions': dict(c['benchmark'][phase], **{k: c['benchmark'][k] for k in ('max_runtime_seconds', 'cores', 'max_mem_size_mb')}), 'rows': [
        {'task': d['name'], 'seed': seed, 'fold': fold, 'metric': d['metric'], 'score': score}
        for d in c['benchmark'][phase]['datasets'] for seed in c['benchmark'][phase]['seeds']
        for fold in c['benchmark'][phase]['folds']]}


@pytest.mark.parametrize('strategy', ['independent', 'recursive'])
def test_normal_run_executes_configured_filter_and_commits_no_generated_output(staged_workspace, monkeypatch, strategy):
    s = staged_workspace
    expression = 'not test_positive_window_size_in_fast_topo and not test_topological_node'
    s.config['validation_commands'] = [['{python}', '-m', 'pytest', '-q', 'test/unit', '-k', expression]]
    s.config['limits'].update(iterations=1, candidates_per_iteration=1, codex_calls=2)
    def fake_validation(command, cwd, timeout, log, **kwargs):
        assert command[-2:] == ['-k', expression]
        (Path(cwd) / 'catboost_info/catboost_training.json').write_text('{}')
        return {'status': 'ok', 'returncode': 0}
    def fake_develop(hypothesis, workspace):
        (workspace / 'fedot/change.py').write_text('new\n')
        return {'summary': 'One source change'}
    agent = Mock()
    agent.research.return_value = s.hypothesis
    agent.develop.side_effect = fake_develop
    monkeypatch.setattr(runner, 'Agent', Mock(return_value=agent))
    process = Mock(side_effect=fake_validation)
    monkeypatch.setattr(workspace_tools, 'process', process)
    monkeypatch.setattr(benchmarks, 'process', process)
    monkeypatch.setattr(benchmarks, 'benchmark', Mock(side_effect=mocked_benchmark))
    monkeypatch.setattr(benchmarks, 'require_calibrations', lambda c: None)
    monkeypatch.setattr(benchmarks, 'phase_calibration', lambda c, phase: {
        'conditions': benchmarks.benchmark_conditions(c, phase),
        'units': [dict(task=d['name'], seed=seed, fold=fold, metric=d['metric'], noise=0)
                  for d in c['benchmark'][phase]['datasets']
                  for seed in c['benchmark'][phase]['seeds'] for fold in c['benchmark'][phase]['folds']]})
    run = runner.experiment(s.config, strategy)
    assert process.call_count == 1
    state = read(run / 'checkpoint.json')
    assert state['config']['validation_commands'] == s.config['validation_commands']
    assert state['config']['benchmark'] == s.config['benchmark']
    assert state['config']['acceptance'] == s.config['acceptance']
    assert state['config_sha256'] == hashlib.sha256(json.dumps(state['config'], sort_keys=True).encode()).hexdigest()
    # Later caller/config changes cannot mutate the checkpoint snapshot.
    s.config['benchmark']['screening']['seeds'].append(999)
    assert read(run / 'checkpoint.json')['config'] == state['config']
    assert state['current_commit'] != s.base
    files = workspace_tools.git(s.repo, 'ls-tree', '-r', '--name-only', state['current_commit']).splitlines()
    assert files == ['catboost_info/tracked.txt', 'fedot/change.py']
    assert read(run / 'iteration-001-candidate-01/decision.json')['outcome'] == 'KEEP'
    assert (s.repo / 'fedot/change.py').read_text() == 'old\n'


@pytest.mark.parametrize('label', ['baseline', 'candidate'])
def test_official_adapter_dispatch_uses_assigned_worktree(candidate, monkeypatch, tmp_path, label):
    import ast
    import runpy
    from types import ModuleType
    _, c, _ = candidate
    workspace = tmp_path / label
    workspace.mkdir()
    artifact = tmp_path / (label + '-artifacts')
    artifact.mkdir()
    # Exercise the actual official adapter's functions, with its transport mocked.
    official = Path(c['amlb_repo']) / 'frameworks/FEDOT/__init__.py'
    if not official.is_file():
        pytest.skip("Official AMLB adapter not installed")
    source = ast.parse(official.read_text())
    functions = [n for n in source.body if isinstance(n, ast.FunctionDef)]
    ns = {'__file__': str(official), 'TaskConfig': object, 'Dataset': object,
          'DatasetType': SimpleNamespace(timeseries='timeseries'), 'deepcopy': copy.deepcopy}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(official), 'exec'), ns)
    package = ModuleType('frameworks')
    shared = ModuleType('frameworks.shared')
    caller = ModuleType('frameworks.shared.caller')
    original = Mock(return_value='official transport result')
    caller.run_in_venv = original
    package.shared = shared
    shared.caller = caller
    for name, module in [('frameworks', package), ('frameworks.shared', shared),
                         ('frameworks.shared.caller', caller)]:
        monkeypatch.setitem(sys.modules, name, module)
    launcher = benchmarks.prepare_fedot_adapter(c, workspace, artifact)
    runpy.run_path(str(launcher), run_name='unit_probe')
    data = SimpleNamespace(type='classification', train=SimpleNamespace(X='train', y='target'),
                           test=SimpleNamespace(X='test', y='truth'))
    assert ns['run'](data, SimpleNamespace()) == 'official transport result'
    call = original.call_args
    assert call.args[0] == str(official)  # Existing setup/venv identity is preserved.
    assert call.args[1] == str(artifact / 'fedot-exec.py')
    assert call.kwargs['input_data']['train'] == {'X': 'train', 'y': 'target'}
    assert call.kwargs['python_exec'] == c['fedot_python']
    assert set(call.kwargs['options']['env']).isdisjoint({'PATH', 'PYTHONPATH', 'AMLB_PATH', 'AMLB_LOG_TRACE'})
    bootstrap = Path(call.args[1]).read_text()
    assert f'sys.path.insert(0, {str(workspace)!r})' in bootstrap
    # Evaluate the installed helper's actual env constructor. The former launcher
    # would raise the duplicate-PYTHONPATH TypeError at this exact expression.
    import os
    import logging
    helper = Path(c['amlb_repo']) / 'frameworks/shared/caller.py'
    env_call = next(n.value for n in ast.walk(ast.parse(helper.read_text()))
                    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'env' for t in n.targets)
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == 'dict')
    merged = eval(compile(ast.Expression(body=env_call), str(helper), 'eval'), dict(
        os=os, logging=logging, here=str(official.parent), venv_bin=lambda path: path + '/venv/bin',
        rconfig=lambda: SimpleNamespace(root_dir=c['amlb_repo']), env=call.kwargs['options']['env'].items()))
    assert merged['PYTHONPATH'] == c['amlb_repo']
    assert merged['PYTHONNOUSERSITE'] == '1'
    with pytest.raises(RuntimeError, match='AMLB-managed environment keys.*PYTHONPATH'):
        caller.run_in_venv(str(official), 'exec.py', options={'env': {'PYTHONPATH': '/wrong'}})


@pytest.mark.parametrize('evidence_kind', ['missing', 'wrong_source'])
def test_benchmark_requires_actual_child_import_evidence(candidate, monkeypatch, tmp_path, evidence_kind):
    _, c, _ = candidate
    artifact = tmp_path / 'benchmark'
    workspace = tmp_path / 'source'
    workspace.mkdir()
    monkeypatch.setattr(benchmarks, 'constraint_preflight', Mock(return_value={'status': 'ok'}))
    monkeypatch.setattr(benchmarks, 'fedot_adapter_preflight', Mock(return_value={'status': 'ok'}))
    def fake_job(command, cwd, timeout, log, **kwargs):
        if evidence_kind == 'wrong_source':
            (artifact / 'fedot-imports.jsonl').write_text(json.dumps({
                'preflight': False, 'workspace': str(workspace),
                'fedot_file': '/other/fedot/__init__.py', 'api_file': '/other/fedot/api/main.py'}) + '\n')
        return {'status': 'ok'}
    monkeypatch.setattr(workspace_tools, 'process', fake_job)
    monkeypatch.setattr(benchmarks, 'process', fake_job)
    result = benchmarks.benchmark(c, {'deadline': time.time() + 30}, workspace, artifact, 'screening')
    assert result['status'] == 'infrastructure_error'
    assert 'error' in result and not result['rows']


def test_adapter_preflight_failure_never_launches_training(candidate, monkeypatch, tmp_path):
    _, c, _ = candidate
    monkeypatch.setattr(benchmarks, 'constraint_preflight', Mock(return_value={'status': 'ok'}))
    monkeypatch.setattr(benchmarks, 'fedot_adapter_preflight', Mock(return_value={'status': 'failed'}))
    process = Mock(side_effect=AssertionError('Training must not run'))
    monkeypatch.setattr(workspace_tools, 'process', process)
    monkeypatch.setattr(benchmarks, 'process', process)
    result = benchmarks.benchmark(c, {'deadline': time.time() + 30}, tmp_path, tmp_path / 'benchmark', 'screening')
    assert result['status'] == 'infrastructure_error'
    assert result['framework'] == 'FEDOT'
    assert 'source preflight failed' in result['error']
    process.assert_not_called()


@pytest.mark.parametrize('label', ['baseline', 'candidate', 'missing-source'])
def test_child_bootstrap_selects_source_despite_conflicting_parent_pythonpath(candidate, tmp_path, label):
    import os
    from autoresearch.agent import process
    _, c, _ = candidate
    sources = {}
    for name in ('baseline', 'candidate'):
        root = tmp_path / name
        (root / 'fedot/api').mkdir(parents=True)
        for file in ('fedot/__init__.py', 'fedot/api/__init__.py', 'fedot/api/main.py'):
            (root / file).write_text('')
        sources[name] = root
    selected = sources.get(label, tmp_path / 'missing-source')
    other = sources['candidate' if label == 'baseline' else 'baseline']
    artifact = tmp_path / 'probe'
    artifact.mkdir()
    benchmarks.prepare_fedot_adapter(c, selected, artifact)
    result_file = artifact / 'dummy-result.json'
    probe = process([sys.executable, str(artifact / 'fedot-exec.py'), '--preflight'], tmp_path,
                    10, artifact / 'child.log', stdin=json.dumps({'config': {'result_file': str(result_file)}}),
                    env=dict(os.environ, PYTHONPATH=str(other), PYTHONNOUSERSITE='1'))
    if label == 'missing-source':
        assert probe['status'] == 'failed'
        assert 'FEDOT import escaped assigned worktree' in (artifact / 'child.log').read_text()
        assert not result_file.exists()
    else:
        assert probe['status'] == 'ok'
        evidence = json.loads((artifact / 'fedot-imports.jsonl').read_text())
        assert Path(evidence['fedot_file']).is_relative_to(selected)
        assert Path(evidence['api_file']).is_relative_to(selected)
        assert read(result_file)['models_count'] == 0


def test_interrupted_run_uses_only_checkpoint_configuration(candidate, external, monkeypatch):
    directory, current, original = candidate
    original['limits'].update(iterations=1, candidates_per_iteration=1)
    fingerprint = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    save(directory.parent / 'checkpoint.json', {
        'config': original, 'config_sha256': fingerprint, 'deadline': time.time() + 300,
        'started': time.time(), 'calls': 0, 'slot': 0, 'history': [], 'active': None,
        'phase': 'screening', 'current_commit': original['base_commit']})
    # The existing fixture candidate occupies slot 1; remove its files only in this
    # synthetic temporary test run before exercising the interrupted-run path.
    shutil.rmtree(directory)
    current['benchmark']['screening']['seeds'] = [999]
    current['acceptance']['min_mean_gain'] = 999
    loader = Mock(side_effect=AssertionError('Interrupted run must not load current config'))
    monkeypatch.setattr(configuration, 'load_config', loader)
    external.agent.side_effect = None
    external.agent.return_value.research.return_value = {
        'title': 'Temporary test', 'description': 'A FEDOT change',
        'target_files': ['fedot/change.py'], 'expected_improvement': 'Less work',
        'validation_plan': 'Configured tests'}
    external.agent.return_value.develop.return_value = {'summary': 'Fake change'}
    # Inconclusive benchmarks avoid committing anything in this mocked Git repository.
    external.benchmark.side_effect = lambda c, state, work, artifact, phase: {
        'status': 'infrastructure_error', 'conditions': c['benchmark'][phase], 'rows': []}
    runner.experiment(run_dir=directory.parent)
    saved = read(directory.parent / 'checkpoint.json')
    assert saved['config'] == original
    assert saved['config_sha256'] == fingerprint
    assert len(external.benchmark.call_args_list) == 6
    assert read(directory.parent / 'confirmation/report.json') == {
        'status': 'skipped', 'reason': 'NO_ACCEPTED_CANDIDATE'}
    for call in external.benchmark.call_args_list:
        assert call.args[0]['benchmark'] == original['benchmark']
        assert call.args[0]['acceptance'] == original['acceptance']
    loader.assert_not_called()




@pytest.mark.parametrize('problem', ['legacy', 'hard', 'optional_calibration', 'scalar_calibration',
                                     'missing_repetitions', 'tampered_hash'])
def test_unsupported_or_tampered_checkpoint_fails_before_execution(tmp_path, monkeypatch, problem):
    c = configuration.load_config(configuration.ROOT / 'configs/research.yaml')
    if problem == 'legacy':
        c['acceptance']['mode'] = 'legacy'
    elif problem == 'hard':
        c['acceptance']['regression_safety'] = 'hard'
    elif problem == 'optional_calibration':
        c['acceptance']['require_calibration'] = False
    elif problem == 'scalar_calibration':
        c['acceptance']['calibration'] = '/old/calibration.json'
    elif problem == 'missing_repetitions':
        c['benchmark'].pop('repetitions')
    state = {'config': c, 'config_sha256': hashlib.sha256(
        json.dumps(c, sort_keys=True).encode()).hexdigest(), 'phase': 'screening'}
    if problem == 'tampered_hash':
        state['config_sha256'] = '0' * 64
    save(tmp_path / 'checkpoint.json', state)
    before = (tmp_path / 'checkpoint.json').read_bytes()
    forbidden = Mock(side_effect=AssertionError('No execution before checkpoint validation'))
    monkeypatch.setattr(runner, 'Agent', forbidden)
    monkeypatch.setattr(benchmarks, 'paired_benchmark', forbidden)
    monkeypatch.setattr(workspace_tools, 'create_worktree', forbidden)
    with pytest.raises(ValueError, match='Unsupported|calibration paths|repetitions|Checkpoint config changed'):
        runner.experiment(run_dir=tmp_path)
    assert (tmp_path / 'checkpoint.json').read_bytes() == before
    forbidden.assert_not_called()


@pytest.mark.parametrize('reserved', [False, True])
def test_campaign_recovery_preserves_budget_and_terminal_confirmation(tmp_path, monkeypatch, reserved):
    c = configuration.load_config(configuration.ROOT / 'configs/research.yaml')
    state = {'config': c, 'config_sha256': hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(),
             'phase': 'confirmation' if reserved else 'screening', 'confirmation_reserved': reserved,
             'calls': 10, 'slot': 5, 'deadline': time.time() - 1, 'started': 0,
             'history': [], 'active': None if reserved else 'iteration-005-candidate-01',
             'current_commit': 'b' * 40}
    if state['active']:
        (tmp_path / state['active']).mkdir()
    save(tmp_path / 'checkpoint.json', state)
    monkeypatch.setattr(benchmarks, 'require_calibrations', lambda c: None)
    forbidden = Mock(side_effect=AssertionError('Do not replay research or run real benchmarks'))
    monkeypatch.setattr(runner, 'Agent', forbidden)
    monkeypatch.setattr(benchmarks, 'paired_benchmark', forbidden)
    confirmation = Mock(side_effect=lambda c, state, path, commit:
                        save(path / 'report.json', {'comparison': {'outcome': 'INCONCLUSIVE'}}))
    monkeypatch.setattr(runner, 'confirmation', confirmation)
    runner.experiment(run_dir=tmp_path)
    recovered = read(tmp_path / 'checkpoint.json')
    assert recovered['config'] == c and recovered['config_sha256'] == state['config_sha256']
    assert (recovered['calls'], recovered['slot'], recovered['deadline']) == (10, 5, state['deadline'])
    assert recovered['phase'] == 'complete' and recovered['active'] is None
    assert read(tmp_path / 'summary.json')['final_commit'] == 'b' * 40
    assert confirmation.call_count == (0 if reserved else 1)
    if reserved:
        assert read(tmp_path / 'confirmation/report.json')['comparison']['reason'] == 'Confirmation interrupted; not replayed.'
    else:
        assert recovered['history'][-1]['decision']['outcome'] == 'INCONCLUSIVE'
        assert confirmation.call_args.args[-1] == 'b' * 40
    # Completing recovery a second time cannot repeat terminal confirmation.
    runner.experiment(run_dir=tmp_path)
    assert confirmation.call_count == (0 if reserved else 1)
    forbidden.assert_not_called()


@pytest.mark.parametrize('phase', ['validation', 'screening'])
def test_screening_source_change_never_accepts(staged_workspace, monkeypatch, phase):
    s = staged_workspace
    monkeypatch.setattr(workspace_tools, 'validate', Mock(return_value={'status': 'ok'}))
    checks = Mock(side_effect=['changed'] if phase == 'validation' else [s.patch, 'changed'])
    monkeypatch.setattr(workspace_tools, 'evaluated_patch', checks)
    paired = Mock(return_value=({}, {}))
    monkeypatch.setattr(benchmarks, 'paired_benchmark', paired)
    decision = runner.screen_candidate(s.config, {'deadline': time.time() + 300}, s.workspace,
                                       s.base, s.artifact, s.hypothesis, s.patch)
    assert decision['outcome'] == 'INCONCLUSIVE'
    assert 'Source changed' in decision['reason']
    assert paired.call_count == (0 if phase == 'validation' else 1)
    assert (s.artifact / 'candidate.patch').read_text() == s.patch
    assert not (s.artifact / 'baseline-workspace').exists()
