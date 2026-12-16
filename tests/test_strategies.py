"""Methodology checks: no real Codex, FEDOT validation, or AMLB execution."""
import copy
import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest

from autoresearch import runner, config as configuration, workspace as workspace_tools, benchmark as benchmarks
from autoresearch.agent import Agent, SCHEMA, parse_hypothesis
from autoresearch.evaluator import evaluate
from autoresearch.memory import compact_record, context, read, save


def config():
    return configuration.load_config(configuration.ROOT / 'tests/fixtures/noise_aware.yaml')


def result(gains, spread=0):
    return {'status': 'ok', 'conditions': {'datasets': [{'name': 'data', 'metric': 'auc'}],
            'seeds': [42], 'folds': list(range(len(gains))), 'repetitions': 3}, 'rows': [
        dict(task='data', seed=42, fold=fold, metric='auc', repetition=rep, score=.5+gain+offset)
        for fold, gain in enumerate(gains) for rep, offset in enumerate((-spread, 0, spread))]}


def rules():
    return dict(min_pairs=1,
                min_mean_gain=.001, noise_multiplier=2,
                metrics={'auc': dict(scale=1., max_regression=.01)})


@pytest.mark.parametrize('gain,spread,outcome,safety', [
    (-.04, .001, 'REJECT', 'regression'),
    (-.015, .01, 'INCONCLUSIVE', 'uncertain'),
    (.04, .001, 'KEEP', 'satisfied'),
    (.002, .002, 'INCONCLUSIVE', 'satisfied'),
])
def test_noise_aware_safety_and_improvement(gain, spread, outcome, safety):
    decision = evaluate(result([0]), result([gain], spread), rules())
    assert decision['outcome'] == outcome
    unit = decision['units'][0]
    assert unit['safety'] == safety
    assert unit['lower'] == pytest.approx(unit['gain']-unit['margin'])
    assert unit['upper'] == pytest.approx(unit['gain']+unit['margin'])
    assert decision['lower'] == pytest.approx(decision['mean_gain']-decision['noise_margin'])


def test_uncertain_unit_blocks_aggregate_improvement():
    baseline, candidate = result([0, 0]), result([-.005, .3])
    # First unit's observed gain is inside the limit but its envelope crosses it.
    for row in candidate['rows']:
        if row['fold'] == 0:
            row['score'] += (-.005, 0, .005)[row['repetition']]
    decision = evaluate(baseline, candidate, rules())
    assert decision['lower'] > rules()['min_mean_gain']
    assert decision['units'][0]['gain'] > -.01
    assert decision['units'][0]['safety'] == 'uncertain'
    assert decision['outcome'] == 'INCONCLUSIVE'


def test_confirmed_regression_precedes_uncertain_safety():
    baseline, candidate = result([0, 0]), result([-.005, -.1])
    for row in candidate['rows']:
        if row['fold'] == 0:
            row['score'] += (-.005, 0, .005)[row['repetition']]
    assert evaluate(baseline, candidate, rules())['outcome'] == 'REJECT'


@pytest.mark.parametrize('kind', ['upper_at_threshold', 'lower_at_threshold', 'minimum_gain'])
def test_noise_policy_boundaries_are_conservative(kind):
    policy = rules()
    baseline = result([0])
    candidate = result([-.04 if kind != 'minimum_gain' else .04], .005)
    # Derive boundaries from the actual envelope to test floating-point equality exactly.
    evidence = evaluate(baseline, candidate, policy)
    if kind == 'minimum_gain':
        policy['min_mean_gain'] = evidence['lower']
    else:
        bound = 'upper' if kind == 'upper_at_threshold' else 'lower'
        policy['metrics']['auc']['max_regression'] = -evidence['units'][0][bound]
    decision = evaluate(baseline, candidate, policy)
    assert decision['outcome'] == 'INCONCLUSIVE'
    if kind != 'minimum_gain':
        assert decision['units'][0]['safety'] == 'uncertain'


@pytest.mark.parametrize('validation,expected', [('invalid', 'REJECT'), ('interrupted', 'INCONCLUSIVE')])
def test_validation_precedes_new_safety(validation, expected):
    assert evaluate({}, {}, rules(), validation)['outcome'] == expected


def test_incomplete_benchmark_never_keeps():
    incomplete = result([.2])
    incomplete['rows'].pop()
    assert evaluate(result([0]), incomplete, rules())['outcome'] == 'INCONCLUSIVE'


def hypothesis():
    return dict(title='Budgeted initial diversity', description='A small algorithmic experiment',
                target_files=['fedot/api/api_utils/assumptions/task_assumptions.py'],
                expected_improvement='More distinct useful pipelines within 120 seconds',
                validation_plan='Measure distinct initial graphs at a fixed population size; no increase falsifies diversity claim',
                algorithmic_limitation='Initial candidates may repeat equivalent structures',
                proposed_mechanism='Deduplicate structures before filling the initial population',
                fixed_budget_rationale='Spend evaluations on distinct alternatives without increasing runtime',
                possible_regressions='Reduced diversity of hyperparameters despite structural diversity')


def record(title='Previous mechanism'):
    return dict(hypothesis=dict(hypothesis(), title=title), validation_outcome='ok',
                modified_modules=['fedot/api/api_utils/assumptions/task_assumptions.py'],
                decision=dict(outcome='INCONCLUSIVE', reason='Safety uncertain at /private/env/calibration.json',
                              mean_gain=.003, noise_margin=.02,
                              units=[dict(gain=-.01, baseline={'observations': ['RAW_OBSERVATION']})],
                              calibration={'signature': 'SECRET_SIGNATURE', 'environment': '/private/environment'}))


def test_compact_memory_whitelists_evidence_and_does_not_mutate_records():
    history = [record()]
    original = copy.deepcopy(history)
    summary = context(config(), 'recursive', history)['research_memory'][0]
    assert set(summary) == {'title', 'target_mechanism', 'modified_modules', 'expected_effect',
                           'validation_outcome', 'mean_gain', 'worst_unit_gain', 'noise_margin',
                           'decision', 'reason', 'lessons', 'unresolved_questions'}
    assert summary['worst_unit_gain'] == -.01
    assert summary['validation_outcome'] == 'ok'
    assert summary['target_mechanism'] == history[0]['hypothesis']['proposed_mechanism']
    assert all(s not in json.dumps(summary) for s in
               ('RAW_OBSERVATION', 'SECRET_SIGNATURE', '/private/', 'calibration', 'observations'))
    assert history == original


def test_memory_budget_selects_complete_recent_records_and_skips_oversized():
    c = config()
    history = [record('Old'), record('X'*10000), record('New')]
    c['limits']['memory_chars'] = len(json.dumps([compact_record(history[-1])], ensure_ascii=False))
    summary = context(c, 'recursive', history)['research_memory']
    assert [r['title'] for r in summary] == ['New']
    assert len(json.dumps(summary, ensure_ascii=False)) <= c['limits']['memory_chars']
    c['limits']['memory_chars'] = 2
    assert context(c, 'recursive', history)['research_memory'] == []
    c['limits']['memory_chars'] = 8000
    summary = context(c, 'recursive', history)['research_memory']
    assert [r['title'] for r in summary] == ['Old', 'New']
    assert all(set(r) == set(compact_record(history[0])) for r in summary)


def test_independent_never_receives_prior_records():
    c = config()
    prompt = context(c, 'independent', [record('UNIQUE_PRIOR_HYPOTHESIS')])
    assert 'research_memory' not in prompt
    assert 'UNIQUE_PRIOR_HYPOTHESIS' not in json.dumps(prompt)
    assert prompt['constraints']['computational_budget']['max_runtime_seconds'] == 120
    assert prompt['research_paths'] == c['research_paths']


@pytest.mark.parametrize('field', ['algorithmic_limitation', 'proposed_mechanism',
                                  'fixed_budget_rationale', 'possible_regressions'])
def test_agent_requires_full_quality_schema(field):
    value = hypothesis()
    assert parse_hypothesis(json.dumps(value)) == value
    value.pop(field)
    with pytest.raises(ValueError):
        parse_hypothesis(json.dumps(value))
    legacy = {k: v for k, v in hypothesis().items() if k not in {
        'algorithmic_limitation', 'proposed_mechanism', 'fixed_budget_rationale', 'possible_regressions'}}
    with pytest.raises(ValueError):
        parse_hypothesis(json.dumps(legacy))


def test_agent_prompt_schema_and_quality_using_fake_response(tmp_path, monkeypatch):
    agent = Agent(config()['codex'], tmp_path, tmp_path/'artifacts', 1)
    invoke = Mock(return_value=json.dumps(hypothesis()))
    monkeypatch.setattr(agent, 'invoke', invoke)
    assert agent.research(context(config(), 'recursive', [record('Méthode')])) == hypothesis()
    prompt, schema, _, sandbox = invoke.call_args.args
    assert schema == json.loads(SCHEMA.read_text())
    assert set(schema['required']) == set(hypothesis())
    assert 'falsifiable algorithmic' in prompt
    assert 'possible regressions' in prompt
    assert 'Méthode' in prompt  # Same Unicode serialization used by the character budget.
    assert sandbox == 'read-only'


def attach_calibrations(c, tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='b'*40))
    c['acceptance']['calibration'] = {}
    for phase in ('screening', 'confirmation'):
        conditions = dict(c['benchmark'][phase], **{k: c['benchmark'][k] for k in
            ('repetitions', 'max_runtime_seconds', 'cores', 'max_mem_size_mb')})
        path = tmp_path/(phase+'.json')
        save(path, dict(signature=benchmarks.calibration_signature(c, phase), conditions=conditions,
                        units=[dict(task=d['name'], seed=seed, fold=fold, metric=d['metric'], noise=.001)
                               for d in conditions['datasets'] for seed in conditions['seeds']
                               for fold in conditions['folds']]))
        c['acceptance']['calibration'][phase] = str(path)


@pytest.mark.parametrize('strategy', ['independent', 'recursive'])
@pytest.mark.parametrize('problem', ['missing', 'missing_confirmation', 'old_budget', 'incomplete', 'duplicate'])
def test_fresh_calibration_gate_precedes_agents_and_run_creation(tmp_path, monkeypatch, strategy, problem):
    c = config()
    c['experiments_dir'] = str(tmp_path/'runs')
    attach_calibrations(c, tmp_path, monkeypatch)
    if problem == 'missing':
        c['acceptance'].pop('calibration')
    elif problem == 'missing_confirmation':
        c['acceptance']['calibration'].pop('confirmation')
    else:
        path = Path(c['acceptance']['calibration']['screening'])
        calibration = read(path)
        if problem == 'old_budget':
            calibration['signature']['benchmark']['max_runtime_seconds'] = 60
        elif problem == 'incomplete':
            calibration['units'].pop()
        else:
            calibration['units'].append(calibration['units'][0])
        save(path, calibration)
    agent = Mock(side_effect=AssertionError('No real agents'))
    monkeypatch.setattr(runner, 'Agent', agent)
    with pytest.raises(ValueError, match='calibration|Calibration'):
        runner.experiment(c, strategy)
    agent.assert_not_called()
    assert not Path(c['experiments_dir']).exists()


def test_compatible_calibration_covers_both_phases_and_keeps_evidence(tmp_path, monkeypatch):
    c = config()
    attach_calibrations(c, tmp_path, monkeypatch)
    benchmarks.require_calibrations(c)
    baseline, candidate = result([0]), result([.2])
    # Full configured screening lattice, so calibration matching is checked too.
    for value, score in ((baseline, .5), (candidate, .7)):
        value['conditions'] = read(c['acceptance']['calibration']['screening'])['conditions']
        value['rows'] = [dict(task=d['name'], seed=seed, fold=fold, metric=d['metric'], repetition=r, score=score)
                        for d in value['conditions']['datasets'] for seed in value['conditions']['seeds']
                        for fold in value['conditions']['folds'] for r in range(3)]
    decision = benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')
    assert decision['outcome'] == 'KEEP'
    assert 'calibration' in decision  # Remains raw in artifacts, excluded by compact_record.
    assert 'calibration' not in compact_record(dict(hypothesis=hypothesis(), decision=decision))


@pytest.mark.parametrize('strategy', ['independent', 'recursive'])
def test_source_inheritance_and_history_survive_mocked_three_iteration_run(tmp_path, monkeypatch, strategy):
    c = config()
    c['experiments_dir'] = str(tmp_path/'runs')
    attach_calibrations(c, tmp_path, monkeypatch)
    parents, prompts = [], []
    def create(repo, path, commit):
        parents.append(commit)
        path.mkdir()
    monkeypatch.setattr(workspace_tools, 'create_worktree', create)
    monkeypatch.setattr(workspace_tools, 'remove_worktree', lambda repo, path: shutil.rmtree(path))
    def capture(*args, modified_modules):
        modified_modules.append('fedot/x.py')
        return 'diff --git a/fedot/x.py b/fedot/x.py\n'
    monkeypatch.setattr(workspace_tools, 'capture_patch', capture)
    agent = Mock()
    def research(prompt):
        prompts.append(copy.deepcopy(prompt))
        return dict(hypothesis(), target_files=['fedot/x.py'])
    agent.research.side_effect = research
    agent.develop.return_value = {'summary': 'Fake algorithmic change'}
    factory = Mock(return_value=agent)
    monkeypatch.setattr(runner, 'Agent', factory)
    decisions = iter(['KEEP', 'REJECT', 'INCONCLUSIVE'])
    def screen(c, state, workspace, parent, artifact, hypothesis, patch):
        save(artifact/'validation.json', {'status': 'ok'})
        return {'outcome': next(decisions), 'reason': 'Mocked screening evidence'}
    monkeypatch.setattr(runner, 'screen_candidate', screen)
    monkeypatch.setattr(runner, 'confirmation', lambda c, state, artifact, commit:
                        save(artifact/'report.json', {'status': 'mocked'}))
    external = Mock(side_effect=AssertionError('No external benchmark or subprocess'))
    monkeypatch.setattr(benchmarks, 'benchmark', external)
    monkeypatch.setattr(workspace_tools, 'process', external)
    monkeypatch.setattr(benchmarks, 'process', external)
    run = runner.experiment(c, strategy)
    assert parents == [c['base_commit'], 'b'*40, 'b'*40]
    assert read(run/'summary.json')['calls'] == 6
    assert read(run/'summary.json')['attempts'] == 3
    assert agent.research.call_count == agent.develop.call_count == 3
    assert read(run/'iteration-001-candidate-01/record.json')['modified_modules'] == ['fedot/x.py']
    if strategy == 'independent':
        assert all('research_memory' not in p for p in prompts)
    else:
        assert [len(p['research_memory']) for p in prompts] == [0, 1, 2]
        assert prompts[1]['research_memory'][0]['validation_outcome'] == 'ok'
    external.assert_not_called()


def test_default_configuration_uses_fixed_budget():
    c = configuration.load_config(configuration.ROOT / 'configs/research.yaml')
    assert not {'mode', 'regression_safety', 'require_calibration', 'max_pair_regression'} & c['acceptance'].keys()
    assert set(c['acceptance']['calibration']) == {'screening', 'confirmation'}
    assert c['limits']['iterations'] == 5 and c['limits']['candidates_per_iteration'] == 1
    assert c['limits']['codex_calls'] == 10
    for phase in ('screening', 'confirmation'):
        assert c['benchmark'][phase]['seeds'] == [42, 43, 44]
        assert c['benchmark'][phase]['folds'] == [0, 1]
    assert c['benchmark']['repetitions'] == 3
    assert c['benchmark']['max_runtime_seconds'] == 120
    assert c['benchmark']['cores'] == 2 and c['benchmark']['max_mem_size_mb'] == 4096
    screening, confirmation = (len(c['benchmark'][phase]['datasets'])*3*2*3*2
                               for phase in ('screening', 'confirmation'))
    assert screening == 108 and confirmation == 72


@pytest.mark.parametrize('option,value', [
    ('mode', 'legacy'), ('mode', 'noise_aware'), ('regression_safety', 'hard'),
    ('regression_safety', 'noise_aware'), ('require_calibration', False),
    ('require_calibration', True), ('max_pair_regression', .01)])
def test_removed_acceptance_options_are_explicit_errors(option, value):
    c = config()
    c['acceptance'][option] = value
    with pytest.raises(ValueError, match='Unsupported legacy acceptance options'):
        configuration.validate_config(c)
    with pytest.raises(ValueError, match='Unsupported legacy acceptance options'):
        evaluate(result([0]), result([.1]), dict(rules(), **{option: value}))


@pytest.mark.parametrize('paths', [None, '/old/calibration.json', {'screening': '/only.json'}])
def test_legacy_calibration_configuration_rejected(paths):
    c = config()
    c['acceptance']['calibration'] = paths
    with pytest.raises(ValueError, match='calibration paths'):
        configuration.validate_config(c)
