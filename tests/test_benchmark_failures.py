"""CSV and scheduling regressions; external execution is always fake."""
import copy
import csv
import json
from pathlib import Path
import time
from unittest.mock import Mock

import pytest

from autoresearch import runner, config as configuration, workspace as workspace_tools, benchmark as benchmarks
from autoresearch.memory import compact_record, context, read

def config():
    c = configuration.load_config(configuration.ROOT/'tests/fixtures/legacy.yaml')
    c['benchmark']['screening']['datasets'] = [
        dict(name='kc2', openml_task_id=3913, metric='auc'),
        dict(name='vehicle', openml_task_id=53, metric='logloss'),
        dict(name='cholesterol', openml_task_id=2295, metric='rmse')]
    return c


def observations(c, seed, candidate=False):
    return [dict(task=d['name'], fold=fold, seed=seed, metric=d['metric'], result=.7 if candidate else .6,
                 duration=10, info='') for d in c['benchmark']['screening']['datasets']
            for fold in c['benchmark']['screening']['folds']]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['task', 'fold', 'seed', 'metric', 'result', 'duration', 'info'])
        writer.writeheader()
        writer.writerows(rows)


def runtime(monkeypatch, c, plan=None):
    """Exercise the actual runner/parser, replacing only external process boundaries."""
    calls, workspaces = [], {}
    def prepare(c, workspace, artifact):
        workspaces[artifact] = Path(workspace)
        return artifact/'launcher.py'
    monkeypatch.setattr(benchmarks, 'prepare_fedot_adapter', prepare)
    monkeypatch.setattr(benchmarks, 'constraint_preflight', Mock(return_value={'status': 'ok'}))
    monkeypatch.setattr(benchmarks, 'fedot_adapter_preflight', Mock(return_value={'status': 'ok'}))
    monkeypatch.setattr(runner, 'Agent', Mock(side_effect=AssertionError('No model calls')))
    conditions = benchmarks.benchmark_conditions(c, 'screening')
    monkeypatch.setattr(benchmarks, 'phase_calibration', lambda c, phase: {
        'conditions': conditions, 'units': [dict(task=d['name'], seed=seed, fold=fold, metric=d['metric'], noise=0)
        for d in conditions['datasets'] for seed in conditions['seeds'] for fold in conditions['folds']]})
    def process(command, cwd, timeout, log, **kwargs):
        artifact = Path(log).parent
        seed = int(command[command.index('-X')+1].split('=')[1])
        calls.append((artifact, seed, timeout))
        action = plan(artifact, seed) if plan else {}
        if action.get('raise'):
            raise action['raise']
        assert 0 < timeout <= c['limits']['benchmark_timeout']
        assert kwargs['env']['OMP_NUM_THREADS'] == str(c['benchmark']['cores'])
        assert command[command.index('-p')+1] == '1'
        rows = action.get('rows', observations(c, seed, 'candidate' in artifact.parts))
        output = Path(command[command.index('-o')+1])/'evaluation/scores/results.csv'
        if rows is not None:
            write_csv(output, rows)
        if action.get('source', 'correct') != 'missing':
            workspace = workspaces[artifact]
            with (artifact/'fedot-imports.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(preflight=False, workspace=str(workspace),
                    fedot_file=str(workspace/'fedot/__init__.py') if action.get('source') != 'wrong' else '/wrong/fedot/__init__.py',
                    api_file=str(workspace/'fedot/api/main.py'))) + '\n')
        Path(log).write_text('Fake AMLB execution; no training\n')
        if action.get('after'):
            action['after']()
        return dict(status=action.get('status', 'ok'), returncode=action.get('returncode', 0), seconds=.01)
    monkeypatch.setattr(workspace_tools, 'process', process)
    monkeypatch.setattr(benchmarks, 'process', process)
    return calls


def test_empty_job_result_preserves_all_other_rows(tmp_path):
    c = config()
    raw = observations(c, 42)
    raw[0].update(result='', info='NoResultError: invalid prediction dtype')
    expected_scores = [.8, -.4, -.5, -40., -50.]
    for row, score in zip(raw[1:], expected_scores):
        row['result'] = score
        if row['metric'] != 'auc':
            row['metric'] = 'neg_' + row['metric']
    path = tmp_path/'scores.csv'
    write_csv(path, raw)
    saved = list(csv.DictReader(path.open()))
    with pytest.raises(ValueError, match="could not convert string to float: ''"):
        float(saved[0]['result'])
    execution = dict(status='ok', returncode=0, seconds=1, log='execution.log')
    rows, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42,
                                                arm='candidate', repetition=0, execution=execution)
    assert len(rows) == 5 and len(failures) == 1
    failure = failures[0]
    assert failure['kind'] == 'model_evaluation_failure' and failure['score_issue'] == 'empty_result'
    assert (failure['task'], failure['seed'], failure['fold'], failure['repetition'], failure['arm']) == ('kc2', 42, 0, 0, 'candidate')
    assert failure['raw_row'] == saved[0]
    assert failure['execution'] == execution and failure['attribution'] == 'unestablished'
    assert [row['score'] for row in rows] == expected_scores


@pytest.mark.parametrize('value,code', [('', 'empty_result'), ('abc', 'malformed_result'),
    ('nan', 'nonfinite_result'), ('inf', 'nonfinite_result'), ('-inf', 'nonfinite_result'),
    ('1e999', 'nonfinite_result')])
def test_invalid_scores_are_explicit_and_do_not_discard_later_rows(tmp_path, value, code):
    c = config()
    raw = observations(c, 42)
    raw[1]['result'] = value
    path = tmp_path/'scores.csv'
    write_csv(path, raw)
    rows, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42)
    assert len(rows) == 5 and failures[0]['code'] == code
    assert failures[0]['raw_row']['result'] == value
    assert rows[-1]['task'] == 'cholesterol'


def test_genuine_zero_is_preserved_but_explicit_job_error_is_not_a_score(tmp_path):
    c = config()
    raw = observations(c, 42)
    raw[0]['result'] = '0'
    raw[1].update(result='0', info='NoResultError: model failed despite a populated score')
    path = tmp_path/'scores.csv'
    write_csv(path, raw)
    rows, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42)
    assert rows[0]['score'] == 0
    assert len(rows) == 5 and failures[0]['kind'] == 'model_evaluation_failure'


@pytest.mark.parametrize('problem,code', [('duplicate', 'duplicate_unit'), ('missing', 'missing_unit'),
    ('seed', 'unexpected_unit'), ('fold', 'unit_identity'), ('metric', 'metric'), ('task', 'unexpected_unit')])
def test_missing_duplicate_and_malformed_units_are_detected(tmp_path, problem, code):
    c = config()
    raw = observations(c, 42)
    if problem == 'duplicate': raw.append(copy.deepcopy(raw[0]))
    if problem == 'missing': raw.pop(0)
    if problem == 'seed': raw[0]['seed'] = 99
    if problem == 'fold': raw[0]['fold'] = 'not-a-fold'
    if problem == 'metric': raw[0]['metric'] = 'wrong'
    if problem == 'task': raw[0]['task'] = 'unexpected'
    path = tmp_path/'scores.csv'
    write_csv(path, raw)
    rows, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42)
    assert code in {f['code'] for f in failures}
    assert len(rows) >= 5 and rows[-1]['task'] == 'cholesterol'
    if problem in ('seed', 'fold', 'task'):
        assert 'missing_unit' in {f['code'] for f in failures}


def test_csv_syntax_and_missing_columns_preserve_partial_evidence(tmp_path):
    c = config()
    path = tmp_path/'scores.csv'
    path.write_text('task,seed,fold,metric,result\nkc2,42,0,auc,.7\n"unterminated')
    rows, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42)
    assert len(rows) == 1 and rows[0]['score'] == .7
    assert 'csv_syntax' in {f['code'] for f in failures}
    path.write_text('wrong,columns\n1,2\n')
    rows, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42)
    assert not rows and failures[0]['code'] == 'csv_columns'


def test_successful_launcher_with_failed_job_continues_all_seeds(tmp_path, monkeypatch):
    c = config()
    def plan(artifact, seed):
        rows = observations(c, seed)
        if seed == 42: rows[0].update(result='', info='NoResultError: observed model error')
        return {'rows': rows}
    calls = runtime(monkeypatch, c, plan)
    artifact = tmp_path/'candidate'
    result = benchmarks.benchmark(c, dict(deadline=time.time()+30, benchmark_context={'arm': 'candidate', 'repetition': 1}),
                              tmp_path/'source', artifact, 'screening')
    assert [seed for _, seed, _ in calls] == [42, 43, 44]
    assert result['status'] == 'incomplete' and len(result['rows']) == 17
    assert len(result['failures']) == 1 and result['failures'][0]['arm'] == 'candidate'
    assert result['failures'][0]['repetition'] == 1
    assert all(e['returncode'] == 0 and e['status'] == 'ok' for e in result['executions'])
    assert read(artifact/'results.json') == result


@pytest.mark.parametrize('failed_arm', ['baseline', 'candidate'])
def test_paired_schedule_attribution_incomplete_decision_and_recursive_feedback(tmp_path, monkeypatch, failed_arm):
    c = config()
    def plan(artifact, seed):
        rows = observations(c, seed, 'candidate' in artifact.parts)
        if failed_arm in artifact.parts and seed == 42:
            rows[0].update(result='', info='NoResultError: observed model error at /private/env/model')
        return {'rows': rows}
    calls = runtime(monkeypatch, c, plan)
    baseline, candidate = benchmarks.paired_benchmark(c, {'deadline': time.time()+60},
        [tmp_path/'base-source', tmp_path/'candidate-source'], tmp_path/'paired', ['baseline', 'candidate'], 'screening')
    assert len(calls) == 18  # 2 arms x 3 repetitions x 3 seeds, no retries.
    assert len({(str(path), seed) for path, seed, _ in calls}) == 18
    failed, healthy = (baseline, candidate) if failed_arm == 'baseline' else (candidate, baseline)
    assert len(failed['rows']) == 51 and len(healthy['rows']) == 54
    assert failed['status'] == 'incomplete' and healthy['status'] == 'ok'
    model_failures = [f for f in failed['failures'] if f['kind'] == 'model_evaluation_failure']
    assert len(model_failures) == 3
    assert {f['arm'] for f in model_failures} == {failed_arm}
    assert {f['repetition'] for f in model_failures} == {0, 1, 2}
    assert all(f['execution']['returncode'] == 0 for f in model_failures)
    decision = benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')
    assert decision['outcome'] == 'INCONCLUSIVE'
    assert decision['diagnostics']['classification'] == 'incomplete_benchmark_evidence'
    record = dict(hypothesis={'title': 'History'}, validation_outcome='ok', decision=decision)
    summary = compact_record(record)
    group = next(g for g in summary['failure_summary']['groups'] if g['kind'] == 'model_evaluation_failure')
    assert group['arm'] == failed_arm and group['count'] == 3 and group['tasks'] == ['kc2']
    assert 'causality is not established' in summary['failure_summary']['attribution']
    assert 'infrastructure_failure' not in {g['kind'] for g in summary['failure_summary']['groups']}
    assert '/private/' not in json.dumps(summary) and 'raw_row' not in json.dumps(summary)
    assert 'failure_summary' not in json.dumps(context(c, 'independent', [record]))


@pytest.mark.parametrize('problem', ['missing_csv', 'duplicate', 'malformed'])
def test_output_failures_continue_next_seed_and_never_keep(tmp_path, monkeypatch, problem):
    c = config()
    def plan(artifact, seed):
        rows = observations(c, seed)
        if seed == 42:
            if problem == 'missing_csv': rows = None
            elif problem == 'duplicate': rows.append(copy.deepcopy(rows[0]))
            else: rows[0]['result'] = 'bad-number'
        return {'rows': rows}
    calls = runtime(monkeypatch, c, plan)
    result = benchmarks.benchmark(c, {'deadline': time.time()+30}, tmp_path/'source', tmp_path/'result', 'screening')
    assert len(calls) == 3 and result['status'] == 'incomplete'
    assert len([r for r in result['rows'] if r['seed'] != 42]) == 12
    # Defensive handling also prevents KEEP if a caller incorrectly labels failed jobs 'ok'.
    result['status'] = 'ok'
    assert benchmarks.evaluate_benchmarks(c, result, result, 'screening')['outcome'] == 'INCONCLUSIVE'


def test_timeout_retains_source_verified_partial_results_and_stops_seed_loop(tmp_path, monkeypatch):
    c = config()
    calls = runtime(monkeypatch, c, lambda artifact, seed: {'status': 'timeout', 'returncode': None})
    result = benchmarks.benchmark(c, {'deadline': time.time()+30}, tmp_path/'source', tmp_path/'result', 'screening')
    assert len(calls) == 1 and len(result['rows']) == 6
    assert result['status'] == 'infrastructure_error'
    assert 'execution_timeout' in {f['kind'] for f in result['failures']}
    missing = [f for f in result['failures'] if f['code'] == 'not_collected']
    assert len(missing) == 12 and {f['seed'] for f in missing} == {43, 44}


def test_deadline_does_not_launch_more_units(tmp_path, monkeypatch):
    c = config()
    clock = [0.]
    monkeypatch.setattr(runner.time, 'time', lambda: clock[0])
    calls = runtime(monkeypatch, c, lambda artifact, seed: {'after': lambda: clock.__setitem__(0, 3.)})
    result = benchmarks.benchmark(c, {'deadline': 2.}, tmp_path/'source', tmp_path/'result', 'screening')
    assert len(calls) == 1 and len(result['rows']) == 6
    assert any(f['code'] == 'deadline_exceeded' for f in result['failures'])
    calls.clear()
    baseline, candidate = benchmarks.paired_benchmark(c, {'deadline': 2.}, ['a', 'b'], tmp_path/'expired',
                                                ['baseline', 'candidate'], 'screening')
    assert not calls
    assert benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')['outcome'] == 'INCONCLUSIVE'


@pytest.mark.parametrize('source', ['wrong', 'missing'])
def test_source_integrity_stops_remaining_paired_schedule(tmp_path, monkeypatch, source):
    c = config()
    calls = runtime(monkeypatch, c, lambda artifact, seed: {'source': source})
    baseline, candidate = benchmarks.paired_benchmark(c, {'deadline': time.time()+30}, ['a', 'b'], tmp_path/'result',
                                                ['baseline', 'candidate'], 'screening')
    assert len(calls) == 1 and not baseline['rows'] and not candidate['rows']
    decision = benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')
    assert decision['outcome'] == 'INCONCLUSIVE'
    assert 'source_integrity' in {f['code'] for f in decision['diagnostics']['failures']}


def test_interruption_preserves_command_evidence_and_does_not_launch_remaining_schedule(tmp_path, monkeypatch):
    c = config()
    calls = runtime(monkeypatch, c, lambda artifact, seed: {'raise': KeyboardInterrupt()})
    baseline, candidate = benchmarks.paired_benchmark(c, {'deadline': time.time()+30}, ['a', 'b'], tmp_path/'result',
                                                ['baseline', 'candidate'], 'screening')
    assert len(calls) == 1
    interrupted = next(f for f in baseline['failures'] if f['kind'] == 'interrupted_execution')
    assert interrupted['execution']['command'][0] == c['amlb_python']
    assert interrupted['execution']['status'] == 'interrupted_execution'
    assert not any(f['kind'] == 'interrupted_execution' for f in candidate['failures'])
    unrun = next(f for f in candidate['failures'] if f['code'] == 'not_run_after_stop')
    assert unrun['stopped_by']['arm'] == 'baseline' and unrun['arm'] == 'candidate'
    assert benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')['outcome'] == 'INCONCLUSIVE'


def test_clean_performance_uncertainty_is_not_an_infrastructure_error(tmp_path, monkeypatch):
    c = config()
    runtime(monkeypatch, c, lambda artifact, seed: {'rows': observations(c, seed)})
    baseline, candidate = benchmarks.paired_benchmark(c, {'deadline': time.time()+30}, ['a', 'b'], tmp_path/'result',
                                                ['baseline', 'candidate'], 'screening')
    decision = benchmarks.evaluate_benchmarks(c, baseline, candidate, 'screening')
    assert decision['outcome'] == 'INCONCLUSIVE'
    assert decision['diagnostics']['classification'] == 'performance_uncertainty'
    assert not decision['diagnostics']['failures']
    summary = compact_record({'decision': decision})
    assert summary['failure_summary'] == {'classification': 'performance_uncertainty', 'groups': []}


def test_confirmed_preflight_failure_is_distinct_from_reported_job_errors(tmp_path, monkeypatch):
    c = config()
    calls = runtime(monkeypatch, c)
    monkeypatch.setattr(benchmarks, 'constraint_preflight', Mock(return_value={'status': 'failed', 'returncode': 1}))
    result = benchmarks.benchmark(c, {'deadline': time.time()+30}, tmp_path/'source', tmp_path/'result', 'screening')
    assert not calls
    assert result['failures'][0]['kind'] == 'infrastructure_failure'
    decision = benchmarks.evaluate_benchmarks(c, result, result, 'screening')
    summary = compact_record({'decision': decision})
    kinds = {g['kind'] for g in summary['failure_summary']['groups']}
    assert 'infrastructure_failure' in kinds and 'model_evaluation_failure' not in kinds
    # A free-form message inside a job is weaker evidence than a failed controller preflight.
    raw = observations(c, 42)
    raw[0].update(result='', info='NoResultError: ModuleNotFoundError: dependency missing')
    path = tmp_path/'job.csv'
    write_csv(path, raw)
    _, failures = benchmarks.parse_scoreboard(path, c['benchmark']['screening'], 42)
    assert failures[0]['kind'] == 'model_evaluation_failure'
    assert failures[0]['attribution'] == 'unestablished'


def test_deadline_rechecked_after_persisting_command_before_launch(tmp_path, monkeypatch):
    c = config()
    clock = [0.]
    monkeypatch.setattr(runner.time, 'time', lambda: clock[0])
    calls = runtime(monkeypatch, c)
    original_save = benchmarks.save
    def save(path, value):
        original_save(path, value)
        if Path(path).name == 'results.json' and value.get('executions'):
            clock[0] = 3.
    monkeypatch.setattr(benchmarks, 'save', save)
    result = benchmarks.benchmark(c, {'deadline': 2.}, tmp_path/'source', tmp_path/'result', 'screening')
    assert not calls and result['executions'][0]['status'] == 'not_run'
    assert any(f['code'] == 'deadline_exceeded' for f in result['failures'])
