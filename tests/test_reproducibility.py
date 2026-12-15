"""Diagnostic repeats and confirmation tests; no real AMLB jobs."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import Mock

import pytest
import main
from autoresearch import runner, config as configuration, workspace as workspace_tools, benchmark as benchmarks
from autoresearch.evaluator import evaluate, reproducibility_report
from autoresearch.memory import read


def results(scores=(0.8, 0.9), metric='auc'):
    return {'status': 'ok', 'conditions': {'datasets': [{'name': 'data', 'metric': metric}],
        'seeds': [42], 'folds': [0, 1]}, 'rows': [
        {'task': 'data', 'seed': 42, 'fold': i, 'metric': metric, 'score': score,
         'duration_seconds': 10 + i} for i, score in enumerate(scores)],
        'executions': [{'status': 'ok', 'seconds': 25}]}


def test_repeat_calculations_and_runtime():
    a, b = results(), results((0.81, 0.88))
    b['rows'][0]['duration_seconds'] = 12
    b['executions'][0]['seconds'] = 29
    r = reproducibility_report(a, b)
    assert r['status'] == 'ok'
    assert r['summary']['mean_absolute_difference'] == pytest.approx(0.015)
    assert r['summary']['max_absolute_difference'] == pytest.approx(0.02)
    assert r['pairs'][0]['relative_difference'] == pytest.approx(0.01 / 0.8)
    assert r['pairs'][0]['runtime_difference_seconds'] == 2
    assert r['runtime']['difference_seconds'] == 4
    assert r['pairs'][0]['dataset'] == 'data'
    assert r['pairs'][0]['seed'] == 42 and r['pairs'][0]['fold'] == 0


@pytest.mark.parametrize('kind', ['missing', 'failed', 'duplicates', 'conditions'])
def test_incomplete_repeat_is_inconclusive(kind):
    a, b = results(), results()
    if kind == 'missing':
        b['rows'].pop()
    elif kind == 'failed':
        b['status'] = 'infrastructure_error'
    elif kind == 'duplicates':
        b['rows'].append(b['rows'][0])
    else:
        b['conditions']['seeds'] = [43]
    assert reproducibility_report(a, b)['status'] == 'inconclusive'


@pytest.mark.parametrize('a,b,metric,outcome', [
    (0.8, 0.801, 'auc', 'KEEP'), (-0.1, -0.09, 'neg_logloss', 'KEEP'),
    (-0.001, -0.002, 'neg_logloss', 'REJECT'), (0.0, 1e-6, 'auc', 'KEEP'),
    (0.8, 0.80001, 'auc', 'INCONCLUSIVE'), (0.8, 0.799999, 'auc', 'REJECT')])
def test_existing_acceptance_semantics(a, b, metric, outcome):
    baseline, candidate = results((a, a), metric), results((b, b), metric)
    rules = {'min_pairs': 2, 'min_mean_gain': 0.001, 'max_pair_regression': 0.01}
    assert evaluate(baseline, candidate, rules)['outcome'] == outcome
    r = reproducibility_report(baseline, candidate)
    assert r['status'] == 'ok'
    assert r['pairs'][0]['relative_difference'] == pytest.approx(abs(b - a) / max(abs(a), 1e-12))


def test_independent_baseline_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_tools, "git", Mock(return_value="b"*40))
    c = configuration.load_config(configuration.ROOT / 'tests/fixtures/legacy.yaml')
    c['benchmark'].pop('repetitions', None)  # Historical configuration default.
    c['experiments_dir'] = str(tmp_path / 'experiments')
    before = copy.deepcopy(c)
    created, calls = [], []
    def create(repo, workspace, commit):
        workspace.mkdir()
        created.append((workspace, commit))
    def benchmark(config, state, workspace, artifact, phase):
        assert phase == 'screening' and workspace.exists()
        artifact.mkdir()
        (artifact / 'raw.csv').write_text('Preserved raw artifact')
        settings = config['benchmark']
        conditions = dict(settings[phase], **{k: settings[k] for k in
            ('max_runtime_seconds', 'cores', 'max_mem_size_mb')})
        calls.append((copy.deepcopy(conditions), workspace, artifact))
        run_b = len(calls) % 2 == 0
        return {'status': 'ok', 'conditions': conditions, 'rows': [
            {'task': d['name'], 'seed': seed, 'fold': fold, 'metric': d['metric'],
             'score': 0.81 if run_b else 0.8, 'duration_seconds': 11 if run_b else 10}
            for d in settings[phase]['datasets'] for seed in settings[phase]['seeds']
            for fold in settings[phase]['folds']],
            'executions': [{'status': 'ok', 'seconds': 22 if run_b else 20}],
            'imports': [{'fedot_file': str(workspace / 'fedot/__init__.py')} ]}
    agent = Mock(side_effect=AssertionError('Codex must not run'))
    monkeypatch.setattr(runner, 'Agent', agent)
    monkeypatch.setattr(workspace_tools, 'create_worktree', create)
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, work: shutil.rmtree(work))
    monkeypatch.setattr(benchmarks, 'benchmark', benchmark)
    artifact = benchmarks.reproducibility(c)
    assert len(calls) == 2 and calls[0][0] == calls[1][0]
    assert created[0][0] != created[1][0] and calls[0][2] != calls[1][2]
    assert all(commit == c['base_commit'] and not work.exists() for work, commit in created)
    for label, (_, workspace, output) in zip(('run-a', 'run-b'), calls):
        assert (output / 'raw.csv').is_file()
        assert Path(read(artifact / (label + '.json'))['imports'][0]['fedot_file']).is_relative_to(workspace)
    report = read(artifact / 'report.json')
    assert report['source_commit'] == c['base_commit']
    assert report['config_sha256'] == hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
    assert report['status'] == 'ok' and report['codex_calls'] == 0
    assert report['summary']['mean_absolute_difference'] == pytest.approx(0.01)
    assert read(artifact / 'config.json')['config'] == c == before
    raw = (artifact / 'report.json').read_bytes()
    assert benchmarks.reproducibility(c) != artifact
    assert (artifact / 'report.json').read_bytes() == raw
    agent.assert_not_called()


def test_repeat_infrastructure_failure_preserved(tmp_path, monkeypatch):
    c = configuration.load_config(configuration.ROOT / 'tests/fixtures/legacy.yaml')
    c['benchmark'].pop('repetitions', None)  # Historical configuration default.
    c['experiments_dir'] = str(tmp_path)
    monkeypatch.setattr(workspace_tools, 'create_worktree', lambda repo, work, commit: work.mkdir())
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, work: shutil.rmtree(work))
    monkeypatch.setattr(benchmarks, 'benchmark', Mock(side_effect=RuntimeError('Unavailable environment')))
    artifact = benchmarks.reproducibility(c)
    assert read(artifact / 'report.json')['status'] == 'inconclusive'
    assert 'Unavailable environment' in read(artifact / 'run-a.json')['error']
    assert 'Unavailable environment' in read(artifact / 'run-b.json')['error']


@pytest.mark.parametrize('selection', ['unchanged', 'accepted_commit', 'accepted_workspace'])
def test_confirmation_selection(tmp_path, monkeypatch, selection):
    c = configuration.load_config(configuration.ROOT / 'tests/fixtures/legacy.yaml')
    c['benchmark'].pop('repetitions', None)  # Historical configuration default.
    artifact = tmp_path / 'confirmation'
    work = tmp_path / 'accepted-source'
    work.mkdir()
    benchmark = Mock(return_value=results())
    create = Mock(side_effect=lambda repo, path, commit: path.mkdir())
    monkeypatch.setattr(benchmarks, 'benchmark', benchmark)
    monkeypatch.setattr(workspace_tools, 'create_worktree', create)
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, path: shutil.rmtree(path))
    final = 'b' * 40 if selection == 'accepted_commit' else c['base_commit']
    report = runner.confirmation(c, {}, artifact, final,
                                work if selection == 'accepted_workspace' else None)
    if selection == 'unchanged':
        assert report == {'status': 'skipped', 'reason': 'NO_ACCEPTED_CANDIDATE'}
        benchmark.assert_not_called()
        create.assert_not_called()
    else:
        assert benchmark.call_count == 2 and 'comparison' in report
        if selection == 'accepted_workspace':
            assert benchmark.call_args_list[1].args[2] == work
        else:
            assert [call.args[2] for call in create.call_args_list] == [c['base_commit'], final]
    assert read(artifact / 'report.json') == report


def test_cli_reproducibility_requires_authorization(monkeypatch, tmp_path):
    c = {'current': 'config'}
    run = Mock(return_value=tmp_path)
    monkeypatch.setattr(main, 'load_config', lambda path: c)
    monkeypatch.setattr(main, 'reproducibility', run)
    monkeypatch.setattr(sys, 'argv', ['main.py', 'reproducibility'])
    with pytest.raises(SystemExit):
        main.main()
    run.assert_not_called()
    monkeypatch.setattr(sys, 'argv', ['main.py', 'reproducibility', '--authorize'])
    assert main.main() == 0
    run.assert_called_once_with(c)
