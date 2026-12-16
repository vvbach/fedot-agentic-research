"""Stabilization coverage: all benchmark/agent executions are mocked."""
import copy
import json
import shutil
from unittest.mock import Mock

import pytest

from autoresearch import runner, config as configuration, workspace as workspace_tools, benchmark as benchmarks
from autoresearch.evaluator import aggregate, evaluate
from autoresearch.memory import read, save, context


def sample(values, metric='auc', repetitions=None):
    count = len(values) if repetitions is None else repetitions
    return {'status': 'ok', 'conditions': {'datasets': [{'name': 'data', 'metric': metric}],
            'seeds': [42], 'folds': [0], 'repetitions': count}, 'rows': [
        dict(task='data', seed=42, fold=0, metric=metric, repetition=i, score=v)
        for i, v in enumerate(values)]}


def policy(metric='auc'):
    # Explicit study policy, not defaults inferred from KC2.
    return dict(min_pairs=1, min_mean_gain=0.001,
                noise_multiplier=2,
                metrics={metric: {'scale': 1, 'max_regression': 0.1}})


@pytest.mark.parametrize('metric,base,change,outcome', [
    ('auc', .8, .04, 'KEEP'), ('auc', .8, -.04, 'INCONCLUSIVE'),
    ('auc', .8, .001, 'INCONCLUSIVE'), ('auc', .8, -.001, 'INCONCLUSIVE'),
    ('auc', 0., .0001, 'INCONCLUSIVE'), ('auc', 0., .04, 'KEEP'),
    ('neg_logloss', -.5, .04, 'KEEP'), ('neg_logloss', -.5, -.04, 'INCONCLUSIVE'),
    ('neg_logloss', -1e-20, -.001, 'INCONCLUSIVE')])
def test_noise_decisions(metric, base, change, outcome):
    b = sample([base-.005, base, base+.005], metric)
    c = sample([base+change-.005, base+change, base+change+.005], metric)
    result = evaluate(b, c, policy(metric))
    assert result['outcome'] == outcome
    assert result['noise_margin'] == pytest.approx(2 * 2**.5 * .005)
    assert len(result['units']) == 1


def test_uncertain_safety_remains_inconclusive():
    b = sample([.1, .8, 1.5])
    c = sample([-.1, .6, 1.3])
    assert evaluate(b, c, policy())['outcome'] == 'INCONCLUSIVE'


def test_repetitions_aggregate_without_increasing_pair_count():
    result = aggregate(sample([.7, .8, .9]))
    row = result['rows'][0]
    assert row['mean'] == row['score'] == pytest.approx(.8)
    assert row['stddev'] == pytest.approx(.1)
    assert row['observations'] == [.7, .8, .9]
    rules = policy()
    rules['min_pairs'] = 2
    assert evaluate(sample([.7, .8, .9]), sample([.9, 1., 1.1]), rules)['outcome'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'nonfinite', 'failed', 'wrong_rep', 'wrong_fold', 'wrong_metric'])
def test_incomplete_observations_never_select(kind):
    a, b = sample([.8, .8, .8]), sample([.9, .9, .9])
    if kind == 'missing':
        b['rows'].pop()
    elif kind == 'duplicate':
        b['rows'].append(dict(b['rows'][0]))
    elif kind == 'nonfinite':
        b['rows'][0]['score'] = float('nan')
    elif kind == 'failed':
        b['status'] = 'failed'
    elif kind == 'wrong_rep':
        b['rows'][0]['repetition'] = 4
    elif kind == 'wrong_fold':
        b['rows'][0]['fold'] = 9
    else:
        b['rows'][0]['metric'] = 'neg_logloss'
    assert evaluate(a, b, policy())['outcome'] == 'INCONCLUSIVE'


def test_single_repetition_is_inconclusive():
    assert evaluate(sample([.8]), sample([.81]), policy())['outcome'] == 'INCONCLUSIVE'


def config():
    return configuration.load_config(configuration.ROOT / 'tests/fixtures/legacy.yaml')


def mocked_result(c, phase, value):
    conditions = dict(c['benchmark'][phase], **{k: c['benchmark'][k] for k in
                       ('max_runtime_seconds', 'cores', 'max_mem_size_mb')})
    return {'status': 'ok', 'conditions': conditions, 'rows': [
        dict(task=d['name'], seed=seed, fold=fold, metric=d['metric'], score=value)
        for d in conditions['datasets'] for seed in conditions['seeds'] for fold in conditions['folds']]}


@pytest.mark.parametrize('phase', ['screening', 'confirmation'])
@pytest.mark.parametrize('count', [2, 3])
def test_pair_order_directories_and_matching(tmp_path, monkeypatch, phase, count):
    c = config()
    c['benchmark']['repetitions'] = count
    calls = []
    def run(c, state, workspace, artifact, phase):
        calls.append((workspace, artifact))
        return mocked_result(c, phase, .8 if workspace == 'base' else .9)
    monkeypatch.setattr(benchmarks, 'benchmark', run)
    a, b = benchmarks.paired_benchmark(c, {}, ['base', 'candidate'], tmp_path, ['baseline', 'candidate'], phase)
    assert [w for w, _ in calls] == ['base', 'candidate', 'candidate', 'base', 'base', 'candidate'][:2 * count]
    assert len({p for _, p in calls}) == 2 * count
    assert all((p / 'observation.json').exists() for _, p in calls)
    for result in (a, b):
        assert result['status'] == 'ok'
        assert {r['repetition'] for r in result['rows']} == set(range(count))
        assert len(result['aggregates']) == 6
        assert all(len(r['observations']) == count for r in result['aggregates'])
    assert a['conditions'] == b['conditions']
    assert evaluate(a, b, c['acceptance'])['outcome'] == 'KEEP'


def test_pair_failures_preserve_remaining_attempts(tmp_path, monkeypatch):
    c = config()
    calls = []
    def run(c, state, workspace, artifact, phase):
        calls.append(artifact)
        if len(calls) == 2:
            raise RuntimeError('failed repetition')
        return mocked_result(c, phase, .8)
    monkeypatch.setattr(benchmarks, 'benchmark', run)
    a, b = benchmarks.paired_benchmark(c, {}, ['a', 'b'], tmp_path, ['baseline', 'candidate'], 'screening')
    assert len(calls) == 6
    assert b['status'] == 'incomplete'
    assert 'failed repetition' in b['repetitions'][0]['error']
    assert len(b['repetitions']) == 3
    assert evaluate(a, b, c['acceptance'])['outcome'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('change', ['none', 'repetitions', 'budget', 'metric', 'seed', 'phase', 'commit', 'python', 'amlb'])
def test_calibration_compatibility(tmp_path, monkeypatch, change):
    c = config()
    c['acceptance'] = policy()
    c['acceptance']['metrics']['logloss'] = {'scale': 1., 'max_regression': .1}
    monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='a' * 40))
    a, b = sample([.8, .8, .8]), sample([.81, .81, .81])
    calibration = dict(signature=copy.deepcopy(benchmarks.calibration_signature(c, 'screening')),
                       conditions=a['conditions'], units=[dict(task='data', seed=42, fold=0, metric='auc', noise=.02)])
    path = tmp_path / 'calibration.json'
    save(path, calibration)
    c['acceptance']['calibration'] = {'screening': str(path), 'confirmation': str(path)}
    if change == 'repetitions': c['benchmark']['repetitions'] = 4
    if change == 'budget': c['benchmark']['cores'] = 3
    if change == 'metric': c['benchmark']['screening']['datasets'][0]['metric'] = 'logloss'
    if change == 'seed': c['benchmark']['screening']['seeds'] = [99]
    if change == 'commit': c['base_commit'] = 'b' * 40
    if change == 'python': c['fedot_python'] = '/different/python'
    if change == 'amlb': monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='b' * 40))
    result = benchmarks.evaluate_benchmarks(c, a, b, 'confirmation' if change == 'phase' else 'screening')
    assert result['outcome'] == 'INCONCLUSIVE'
    assert ('incompatible' in result['reason']) == (change != 'none')


def test_reproducibility_repetitions_and_calibration(tmp_path, monkeypatch):
    c = config()
    c['experiments_dir'] = str(tmp_path)
    monkeypatch.setattr(workspace_tools, 'create_worktree', lambda repo, path, commit: path.mkdir())
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, path: shutil.rmtree(path))
    monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='a' * 40))
    agent = Mock(side_effect=AssertionError('No Codex'))
    monkeypatch.setattr(runner, 'Agent', agent)
    benchmark = Mock(side_effect=lambda c, state, work, artifact, phase: mocked_result(c, phase, .8))
    monkeypatch.setattr(benchmarks, 'benchmark', benchmark)
    artifact = benchmarks.reproducibility(c, phase='confirmation')
    assert benchmark.call_count == 6
    assert all(call.args[-1] == 'confirmation' for call in benchmark.call_args_list)
    assert read(artifact / 'report.json')['summary']['matched_pairs'] == 6
    assert read(artifact / 'calibration.json')['signature']['phase'] == 'confirmation'
    agent.assert_not_called()


@pytest.mark.parametrize('value', [0, 1, -1, 1.5, True])
def test_invalid_repetition_config(value):
    c = config()
    c['benchmark']['repetitions'] = value
    with pytest.raises(ValueError, match='repetitions'):
        configuration.validate_config(c)


def test_research_context_strategy_separation():
    c = config()
    history = [{'hypothesis': {'title': 'Previous hypothesis'}, 'decision': {'outcome': 'REJECT'}}]
    assert 'Previous hypothesis' not in json.dumps(context(c, 'independent', history))
    assert 'Previous hypothesis' in json.dumps(context(c, 'recursive', history))
    assert c['objective'] == 'Improve FEDOT tabular AutoML predictive performance while preserving correctness and reliability.'


@pytest.mark.parametrize('kind', ['missing', 'negative', 'duplicate', 'wrong_metric', 'wrong_conditions'])
def test_invalid_calibration_is_inconclusive(tmp_path, monkeypatch, kind):
    c = config()
    c['acceptance'] = policy()
    monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='a' * 40))
    a, b = sample([.8, .8, .8]), sample([.9, .9, .9])
    unit = dict(task='data', seed=42, fold=0, metric='auc', noise=.01)
    calibration = dict(signature=benchmarks.calibration_signature(c, 'screening'),
                       conditions=copy.deepcopy(a['conditions']), units=[unit])
    path = tmp_path / 'calibration.json'
    if kind == 'negative': unit['noise'] = -.1
    if kind == 'duplicate': calibration['units'].append(dict(unit))
    if kind == 'wrong_metric': unit['metric'] = 'neg_logloss'
    if kind == 'wrong_conditions': calibration['conditions']['folds'] = [1]
    if kind != 'missing': save(path, calibration)
    c['acceptance']['calibration'] = {'screening': str(path), 'confirmation': str(path)}
    assert benchmarks.evaluate_benchmarks(c, a, b, 'screening')['outcome'] == 'INCONCLUSIVE'


def test_fixed_metric_scale_and_shuffled_repetitions():
    a = sample([.78, .8, .82])
    b = sample([.88, .9, .92])
    b['rows'].reverse()
    rules = policy()
    rules['metrics']['auc']['scale'] = 2
    result = evaluate(a, b, rules)
    assert result['outcome'] == 'KEEP'
    assert result['mean_gain'] == pytest.approx(.05)
    assert result['units'][0]['candidate']['observations'] == [.88, .9, .92]


def test_partial_evidence_survives_benchmark_exception(tmp_path, monkeypatch):
    c = config()
    def run(c, state, work, artifact, phase):
        artifact.mkdir(parents=True)
        result = mocked_result(c, phase, .8)
        result['rows'] = result['rows'][:1]
        save(artifact / 'results.json', result)
        raise TimeoutError('interrupted after partial scores')
    monkeypatch.setattr(benchmarks, 'benchmark', run)
    a, b = benchmarks.paired_benchmark(c, {}, ['a', 'b'], tmp_path, ['baseline', 'candidate'], 'screening')
    assert len(a['rows']) == len(b['rows']) == 3
    assert a['status'] == b['status'] == 'incomplete'
    assert len(read(tmp_path / 'baseline/repetition-000/observation.json')['rows']) == 1
    assert evaluate(a, b, c['acceptance'])['outcome'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('configured,reported', [('logloss', 'neg_logloss'), ('neg_logloss', 'logloss')])
def test_amlb_metric_aliases(configured, reported):
    a, b = sample([-.5, -.5, -.5], reported), sample([-.4, -.4, -.4], reported)
    assert evaluate(a, b, policy(configured))['outcome'] == 'KEEP'


@pytest.mark.parametrize('offset,spread_a,spread_b', [(.01, .02, .03), (.2, .001, .002)])
def test_preparation_calibration_noise_formula(tmp_path, monkeypatch, offset, spread_a, spread_b):
    c = config()
    c['experiments_dir'] = str(tmp_path)
    monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='a' * 40))
    monkeypatch.setattr(workspace_tools, 'create_worktree', lambda repo, path, commit: path.mkdir())
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, path: shutil.rmtree(path))
    monkeypatch.setattr(runner, 'Agent', Mock(side_effect=AssertionError('No model calls')))
    def run(c, state, workspace, artifact, phase):
        rep = int(artifact.name.removeprefix('repetition-'))
        arm_b = workspace.name == 'run-b-workspace'
        value = .5 + (offset if arm_b else 0) + (rep - 1) * (spread_b if arm_b else spread_a)
        return mocked_result(c, phase, value)
    monkeypatch.setattr(benchmarks, 'benchmark', run)
    artifact = benchmarks.reproducibility(c, phase='screening')
    calibration = read(artifact / 'calibration.json')
    assert len(calibration['units']) == 6
    assert all(unit['noise'] == pytest.approx(max(abs(offset), (spread_a**2 + spread_b**2)**.5))
               for unit in calibration['units'])
    runner.Agent.assert_not_called()
