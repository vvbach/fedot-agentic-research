"""Official AMLB execution, paired observations, and calibrated evaluation."""
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import time
import uuid

import yaml

from .agent import process
from . import config as configuration, workspace as workspace_tools
from .evaluator import aggregate, evaluate, reproducibility_report
from .memory import read, save


def benchmark_conditions(c, phase, *, repetitions=True):
    settings = c['benchmark']
    conditions = {**settings[phase], **{k: settings[k] for k in
                  ('max_runtime_seconds', 'cores', 'max_mem_size_mb')}}
    if repetitions:
        conditions['repetitions'] = settings.get('repetitions', 1)
    return conditions


def constraint_preflight(c, state, user, taskfile, artifact):
    """Instantiate installed AMLB constraints without creating or running jobs."""
    code = f'''
import json, yaml
from dataclasses import fields
from amlb.frameworks.definitions import TaskConstraint
from amlb.__version__ import __version__
with open({str(user / 'constraints.yaml')!r}) as stream:
    constraints = yaml.safe_load(stream)
for name, values in constraints.items():
    TaskConstraint(name=name, **values)
with open({str(taskfile)!r}) as stream:
    tasks = yaml.safe_load(stream)
for task in tasks:
    if task.get('max_mem_size_mb') != {c['benchmark']['max_mem_size_mb']!r}:
        raise ValueError('AMLB task memory budget differs from the configured budget')
print(json.dumps(dict(version=__version__, constraint_fields=[f.name for f in fields(TaskConstraint)],
    memory_mechanism='task.max_mem_size_mb', memory_mb={c['benchmark']['max_mem_size_mb']!r})))
'''
    result = process([c['amlb_python'], '-c', code], c['amlb_repo'],
                     workspace_tools.remaining(state, c['limits']['benchmark_timeout']), artifact / 'preflight.log',
                     env=dict(os.environ, PYTHONPATH=c['amlb_repo'], PYTHONNOUSERSITE='1'))
    save(artifact / 'preflight.json', result)
    return result


def prepare_fedot_adapter(c, workspace, artifact):
    """Keep the official registration/setup; adapt only its subprocess transport."""
    amlb = Path(c['amlb_repo'])
    official = amlb / 'frameworks/FEDOT'
    bootstraps = {}
    for script in ('exec.py', 'exec_ts.py'):
        bootstrap = artifact / ('fedot-' + script)
        bootstrap.write_text(f'import sys\nsys.path.insert(0, {str(workspace)!r})\n' + workspace_tools.source_guard(workspace) + f'''
import json, os, runpy, sys
from fedot.api import main as api
if not Path(api.__file__).resolve().is_relative_to(Path({str(workspace)!r}).resolve()):
    raise SystemExit("FEDOT API import escaped assigned worktree")
evidence = dict(pid=os.getpid(), workspace={str(workspace)!r}, fedot_file=fedot.__file__,
                api_file=api.__file__, adapter_script={str(official / script)!r},
                python=sys.executable, python_prefix=sys.prefix,
                preflight=sys.argv[1:] == ['--preflight'])
with open({str(artifact / 'fedot-imports.jsonl')!r}, 'a') as stream:
    stream.write(json.dumps(evidence) + '\\n')
if evidence['preflight']:
    payload = json.load(sys.stdin)
    Path(payload['config']['result_file']).write_text(json.dumps(dict(
        error_message=None, predictions=None, truth=None, probabilities=None,
        optional_columns=None, output_file=None, others={{}}, models_count=0,
        training_duration=0, predict_duration=0)))
    print(json.dumps(evidence))
else:
    runpy.run_path({str(official / script)!r}, run_name='__main__')
''')
        bootstraps[script] = str(bootstrap)
    launcher = artifact / 'amlb-launcher.py'
    launcher.write_text(f'''
from pathlib import Path
import runpy, sys
import frameworks.shared.caller as caller
original_run_in_venv = caller.run_in_venv
def isolated_run(caller_file, script_file, *args, **kwargs):
    if Path(caller_file).resolve() == Path({str(official / '__init__.py')!r}).resolve():
        script_file = {bootstraps!r}[script_file]
        kwargs['python_exec'] = {shlex.quote(c['fedot_python'])!r}
        options = dict(kwargs.get('options') or {{}})
        env = dict(options.get('env') or {{}})
        conflicts = set(env) & {{'PATH', 'PYTHONPATH', 'AMLB_PATH', 'AMLB_LOG_TRACE'}}
        if conflicts:
            raise RuntimeError('AMLB-managed environment keys in options.env: ' + ', '.join(sorted(conflicts)))
        env['PYTHONNOUSERSITE'] = '1'
        options['env'] = env
        kwargs['options'] = options
        if globals().get('IMPORT_PREFLIGHT', False):
            args = (*args, '--preflight')
    return original_run_in_venv(caller_file, script_file, *args, **kwargs)
caller.run_in_venv = isolated_run
if __name__ == '__main__':
    sys.argv[0] = {str(amlb / 'runbenchmark.py')!r}
    runpy.run_path(sys.argv[0], run_name='__main__')
''')
    return launcher


def fedot_adapter_preflight(c, state, workspace, artifact, launcher):
    """Exercise official adapter dispatch and a real child import, without training."""
    code = f'''
import runpy
from pathlib import Path
from types import SimpleNamespace as NS
import yaml
from amlb.benchmark import Benchmark
from amlb.defaults import default_dirs
from amlb.resources import from_configs
from amlb.utils import Namespace, config_load
import frameworks.FEDOT as adapter
import frameworks.shared.caller as caller
definition = yaml.safe_load(Path({str(Path(c['amlb_repo']) / 'resources/frameworks.yaml')!r}).read_text())['FEDOT']
if definition.get('module', 'frameworks.FEDOT') != 'frameworks.FEDOT':
    raise RuntimeError('FEDOT registration does not use the official adapter')
benchmark = object.__new__(Benchmark)
benchmark.framework_def = NS(version=definition['version'])
benchmark.framework_module = adapter
if not benchmark._is_setup_done():
    raise RuntimeError('Official FEDOT registration is not installed: ' + str(benchmark._installed_file()))
print('FEDOT registration:', definition['version'], 'adapter:', adapter.__file__)
from_configs(config_load({str(Path(c['amlb_repo']) / 'resources/config.yaml')!r}), default_dirs)
runpy.run_path({str(launcher)!r}, run_name='import_preflight', init_globals={{'IMPORT_PREFLIGHT': True}})
data = NS(type='classification', train=NS(X=None, y=None), test=NS(X=None, y=None), release=lambda: None)
result = adapter.run(data, Namespace())
if result['models_count'] != 0:
    raise RuntimeError('Unexpected result from no-training transport probe')
print('Official FEDOT adapter, real run_in_venv environment and child import preflight passed')
'''
    result = process([c['amlb_python'], '-c', code], c['amlb_repo'],
                     workspace_tools.remaining(state, c['limits']['benchmark_timeout']), artifact / 'fedot-preflight.log',
                     env=dict(os.environ, PYTHONPATH=c['amlb_repo'], PYTHONNOUSERSITE='1'))
    save(artifact / 'fedot-preflight.json', result)
    return result


def benchmark_failure(kind, code, error, **details):
    """Observation/arm attribution is recorded; causal patch attribution is not inferred."""
    return {'kind': kind, 'code': code, 'error': str(error), 'task': None, 'seed': None,
            'fold': None, 'metric': None, 'arm': None, 'repetition': None,
            'attribution': 'unestablished', **details}


def parse_scoreboard(path, conditions, seed, *, arm=None, repetition=None, execution=None):
    """Collect every readable CSV row; job failures are data, never synthetic scores."""
    rows, failures, seen = [], [], set()
    metrics = {d['name']: d['metric'] for d in conditions['datasets']}
    expected = {(d['name'], seed, fold) for d in conditions['datasets'] for fold in conditions['folds']}

    def problem(kind, code, error, row=None, line=None, **details):
        identity = {k: row.get(k) for k in ('task', 'seed', 'fold', 'metric')} if row else {'seed': seed}
        for key in ('seed', 'fold'):
            try:
                identity[key] = int(identity[key])
            except (KeyError, ValueError, TypeError):
                pass
        failures.append(benchmark_failure(kind, code, error, **{
            **identity, 'arm': arm, 'repetition': repetition, 'csv': str(path), 'line': line,
            'raw_row': row, 'execution': execution, 'attribution': 'unestablished', **details}))

    try:
        with Path(path).open(newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            required = {'task', 'fold', 'seed', 'metric', 'result'}
            if not required.issubset(reader.fieldnames or []) or len(set(reader.fieldnames)) != len(reader.fieldnames):
                problem('malformed_benchmark_output', 'csv_columns', 'Missing or duplicate required CSV columns')
            else:
                for row in reader:
                    if None in row or any(row.get(k) is None for k in required):
                        problem('malformed_benchmark_output', 'csv_row', 'CSV row has missing or extra cells', row, reader.line_num)
                        continue
                    try:
                        task, actual_seed, fold = row['task'], int(row['seed']), int(row['fold'])
                    except (ValueError, TypeError):
                        problem('malformed_benchmark_output', 'unit_identity', 'Invalid task/seed/fold', row, reader.line_num)
                        continue
                    key = (task, actual_seed, fold)
                    if key not in expected:
                        problem('malformed_benchmark_output', 'unexpected_unit', 'Unexpected task/seed/fold', row, reader.line_num)
                        continue
                    if key in seen:
                        problem('malformed_benchmark_output', 'duplicate_unit', 'Duplicate evaluation unit', row, reader.line_num)
                        continue
                    seen.add(key)
                    if row['metric'] not in (metrics[task], 'neg_' + metrics[task]):
                        problem('malformed_benchmark_output', 'metric', 'Unexpected metric', row, reader.line_num)
                        continue
                    info = (row.get('info') or '').strip()
                    score_issue = None
                    try:
                        score = float(row['result'])
                        if not math.isfinite(score):
                            score_issue = 'nonfinite_result'
                    except (ValueError, TypeError):
                        score_issue = 'empty_result' if not row['result'].strip() else 'malformed_result'
                    if info or score_issue:
                        problem('model_evaluation_failure' if info else 'malformed_benchmark_output',
                                'reported_job_error' if info else score_issue,
                                info or f'Invalid AMLB result: {score_issue}', row, reader.line_num,
                                score_issue=score_issue)
                        continue
                    try:
                        duration = float(row.get('duration', 'nan'))
                    except (ValueError, TypeError):
                        duration = math.nan
                    # AMLB result is already oriented: never negate loss scores again.
                    rows.append(dict(task=task, seed=actual_seed, fold=fold, metric=row['metric'], score=score,
                                     duration_seconds=duration if math.isfinite(duration) and duration >= 0 else None))
    except FileNotFoundError:
        problem('missing_evaluation_units', 'missing_scoreboard', 'Missing AMLB scoreboard')
    except OSError as error:
        problem('infrastructure_failure', 'scoreboard_io', error)
    except (csv.Error, UnicodeError) as error:
        problem('malformed_benchmark_output', 'csv_syntax', error)
    for task, actual_seed, fold in sorted(expected - seen):
        problem('missing_evaluation_units', 'missing_unit', 'No CSV row for scheduled evaluation unit',
                task=task, seed=actual_seed, fold=fold, metric=metrics[task])
    return rows, failures


def benchmark(c, state, workspace, artifact, phase):
    workspace = Path(workspace).resolve()
    artifact = Path(artifact).resolve()
    artifact.mkdir(parents=True, exist_ok=True)
    settings = c['benchmark']
    conditions = benchmark_conditions(c, phase, repetitions=False)
    result = {'status': 'infrastructure_error', 'framework': 'FEDOT',
              'conditions': conditions, 'rows': [], 'executions': [], 'failures': []}
    scope = state.get('benchmark_context', {})
    uncollected = set(conditions['seeds'])

    def fail(kind, code, error, **details):
        result['failures'].append(benchmark_failure(kind, code, error, **{**scope, **details}))
        result.setdefault('error', str(error))

    def finish():
        for seed in sorted(uncollected):
            for dataset in conditions['datasets']:
                for fold in conditions['folds']:
                    fail('missing_evaluation_units', 'not_collected', 'Scheduled unit not collected after execution stopped',
                         task=dataset['name'], seed=seed, fold=fold, metric=dataset['metric'])
        save(artifact / 'results.json', result)
        return result

    if time.time() >= state['deadline']:
        fail('execution_timeout', 'deadline_exceeded', 'Overall experiment deadline reached before benchmark')
        return finish()
    amlb = Path(c['amlb_repo'])
    launcher = prepare_fedot_adapter(c, workspace, artifact)
    user = artifact / 'user'
    user.mkdir()
    constraints = dict(folds=max(conditions['folds']) + 1,
                       max_runtime_seconds=settings['max_runtime_seconds'], cores=settings['cores'])
    (user / 'constraints.yaml').write_text(yaml.safe_dump({'minimal': constraints}))
    (user / 'config.yaml').write_text(yaml.safe_dump({
        'benchmarks': {'constraints_file': str(user / 'constraints.yaml')}}))
    tasks = [{**dataset, **constraints, 'max_mem_size_mb': settings['max_mem_size_mb']}
             for dataset in conditions['datasets']]
    taskfile = artifact / 'tasks.yaml'
    taskfile.write_text(yaml.safe_dump(tasks))
    try:
        preflight = constraint_preflight(c, state, user, taskfile, artifact)
    except TimeoutError as error:
        fail('execution_timeout', 'deadline_exceeded', error)
        return finish()
    result['preflight'] = preflight
    if preflight['status'] != 'ok':
        result['error'] = 'AMLB configuration preflight failed; no benchmark jobs launched.'
        fail('execution_timeout' if preflight['status'] == 'timeout' else 'infrastructure_failure',
             'configuration_preflight', result['error'], execution=preflight)
        return finish()
    try:
        source_check = fedot_adapter_preflight(c, state, workspace, artifact, launcher)
    except TimeoutError as error:
        fail('execution_timeout', 'deadline_exceeded', error)
        return finish()
    result['source_preflight'] = source_check
    if source_check['status'] != 'ok':
        result['error'] = 'Official FEDOT adapter/source preflight failed; no training launched.'
        fail('execution_timeout' if source_check['status'] == 'timeout' else 'infrastructure_failure',
             'adapter_preflight', result['error'], execution=source_check)
        return finish()
    result['status'] = 'ok'
    for seed in conditions['seeds']:
        if time.time() >= state['deadline']:
            result['status'] = 'incomplete'
            fail('execution_timeout', 'deadline_exceeded', 'Overall experiment deadline reached', seed=seed)
            break
        output = artifact / f'seed-{seed}'
        command = [c['amlb_python'], str(launcher), 'FEDOT',
                   str(taskfile), 'minimal', '-m', 'local', '-s', 'skip', '-p', '1',
                   '-u', str(user), '-o', str(output), '--session', 'evaluation', '-X', f'seed={seed}',
                   '-f', *map(str, conditions['folds'])]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(artifact), str(amlb)]),
                   PYTHONNOUSERSITE='1', OMP_NUM_THREADS=str(settings['cores']),
                   OPENBLAS_NUM_THREADS=str(settings['cores']), MKL_NUM_THREADS=str(settings['cores']))
        import_log = artifact / 'fedot-imports.jsonl'
        prior_imports = len(import_log.read_text().splitlines()) if import_log.exists() else 0
        try:
            timeout = workspace_tools.remaining(state, c['limits']['benchmark_timeout'])
        except TimeoutError as error:
            result['status'] = 'incomplete'
            fail('execution_timeout', 'deadline_exceeded', error, seed=seed)
            break
        execution = dict(status='running', command=command, cwd=str(amlb),
                         log=str(artifact / f'amlb-{seed}.log'), seed=seed, **scope)
        result['executions'].append(execution)
        save(artifact / 'results.json', result)
        # Persisting command evidence can consume the last part of the deadline.
        timeout = min(timeout, state['deadline'] - time.time())
        if timeout <= 0:
            execution['status'] = 'not_run'
            result['status'] = 'incomplete'
            fail('execution_timeout', 'deadline_exceeded', 'Deadline reached before subprocess launch',
                 seed=seed, execution=execution)
            break
        execution.update(process(command, amlb, timeout, artifact / f'amlb-{seed}.log', env=env))
        save(artifact / 'results.json', result)
        if execution['status'] != 'ok':
            result['status'] = 'infrastructure_error'
            fail('execution_timeout' if execution['status'] == 'timeout' else 'infrastructure_failure',
                 'subprocess_' + execution['status'], execution.get('error', 'AMLB subprocess did not complete'),
                 seed=seed, execution=execution)
            # A cleaned-up timeout may have partial scores. Never trust them without source evidence.
            if not import_log.exists():
                break
        try:
            evidence = [json.loads(line) for line in import_log.read_text().splitlines()[prior_imports:]]
            if not evidence or any(r['preflight'] or r['workspace'] != str(workspace)
                    or not Path(r['fedot_file']).resolve().is_relative_to(workspace.resolve())
                    or not Path(r['api_file']).resolve().is_relative_to(workspace.resolve()) for r in evidence):
                raise ValueError('Missing or mismatched FEDOT child-process source evidence')
            result.setdefault('imports', []).extend(evidence)
        except (OSError, KeyError, ValueError, TypeError) as error:
            result['status'] = 'infrastructure_error'
            fail('infrastructure_failure', 'source_integrity', error, seed=seed, execution=execution)
            result['stop_schedule'] = True
            return finish()
        scoreboard = output / 'evaluation/scores/results.csv'
        rows, failures = parse_scoreboard(scoreboard, conditions, seed, execution=execution, **scope)
        uncollected.discard(seed)
        result['rows'].extend(rows)
        result['failures'].extend(failures)
        if failures and result['status'] == 'ok':
            result['status'] = 'incomplete'
        if failures:
            result.setdefault('error', failures[0]['error'])
        save(artifact / 'results.json', result)
        if execution['status'] != 'ok':
            break
    return finish()


def paired_benchmark(c, state, workspaces, artifact, labels, phase):
    """Interleave arms, preserve all raw observations, and checkpoint every attempt."""
    count = c['benchmark'].get('repetitions', 1)
    conditions = benchmark_conditions(c, phase)
    results = [dict(status='ok', conditions=conditions, rows=[], executions=[], repetitions=[])
               for _ in labels]
    stopped = None
    for rep in range(count):
        for arm in ((0, 1) if rep % 2 == 0 else (1, 0)):
            label = labels[arm]
            output = artifact / label if count == 1 else artifact / label / f'repetition-{rep:03d}'
            try:
                if stopped:
                    raw = dict(status='incomplete', conditions=conditions, rows=[],
                               error='Not run after interruption or source-integrity failure', failures=[
                                   benchmark_failure('missing_evaluation_units', 'not_run_after_stop',
                                       'Scheduled observation not run after safety stop',
                                       stopped_by={k: stopped[k] for k in ('kind', 'code', 'arm', 'repetition')})])
                elif state.get('deadline', math.inf) <= time.time():
                    raw = dict(status='incomplete', conditions=conditions, rows=[], error='Overall experiment deadline reached',
                               failures=[benchmark_failure('execution_timeout', 'deadline_exceeded',
                                                           'Scheduled observation not run after deadline')])
                else:
                    scoped_state = dict(state, benchmark_context={'arm': label, 'repetition': rep})
                    raw = benchmark(c, scoped_state, workspaces[arm], output, phase)
            except (Exception, KeyboardInterrupt) as error:
                saved = output / 'results.json'
                raw = read(saved) if saved.is_file() else {'rows': []}
                raw.update(status='infrastructure_error', error=f'{type(error).__name__}: {error}')
                kind = ('interrupted_execution' if isinstance(error, KeyboardInterrupt) else
                        'execution_timeout' if isinstance(error, TimeoutError) else 'infrastructure_failure')
                pending = [e for e in raw.get('executions', []) if e.get('status') == 'running']
                for execution in pending:
                    execution['status'] = kind
                failure = benchmark_failure(kind, 'controller_exception', raw['error'],
                                            execution=pending[-1] if pending else None)
                raw.setdefault('failures', []).append(failure)
                if isinstance(error, KeyboardInterrupt):
                    stopped = dict(failure, arm=label, repetition=rep)
            if raw.get('stop_schedule'):
                stopped = benchmark_failure('infrastructure_failure', 'source_integrity_stop',
                                            'Remaining schedule stopped after source-integrity failure',
                                            arm=label, repetition=rep)
            if raw.get('failures'):
                raw['failures'] = [dict(f, arm=label, repetition=rep) for f in raw['failures']]
                if raw.get('status') == 'ok':
                    raw['status'] = 'incomplete'
            output.mkdir(parents=True, exist_ok=True)
            if (output / 'results.json').exists():
                save(output / 'results.json', raw)
            save(output / 'observation.json', raw)
            result = results[arm]
            result.setdefault('failures', []).extend(raw.get('failures', []))
            repetition = dict(repetition=rep, artifact=str(output),
                              status=raw.get('status'), error=raw.get('error'))
            result['repetitions'].append(repetition)
            if raw.get('status') != 'ok':
                result['status'] = 'incomplete'
                result.setdefault('error', raw.get('error', 'Benchmark execution failed'))
            # Require the adapter to report the actual configured conditions.
            reported = dict(raw.get('conditions', {}))
            reported.setdefault('repetitions', count)
            if reported != conditions:
                result['status'] = 'incomplete'
                if not repetition['error']:
                    repetition['error'] = 'Benchmark conditions differ from configuration'
                result['failures'].append(benchmark_failure('malformed_benchmark_output', 'conditions',
                    'Benchmark conditions differ from configuration', arm=label, repetition=rep))
            result['rows'].extend(dict(row, repetition=rep) for row in raw.get('rows', []))
            result['executions'].extend(dict(e, repetition=rep) for e in raw.get('executions', []))
            result.setdefault('imports', []).extend(raw.get('imports', []))
            save(artifact / (label + '.json'), result)
    for label, result in zip(labels, results):
        try:
            result['aggregates'] = aggregate(result)['rows']
        except (KeyError, ValueError, TypeError) as error:
            result['status'] = 'incomplete'
            result.setdefault('error', str(error))
            result.setdefault('failures', []).append(benchmark_failure(
                'missing_evaluation_units' if str(error).startswith('Missing') else 'malformed_benchmark_output',
                'incomplete_observations', error, arm=label))
        save(artifact / (label + '.json'), result)
    return results


def calibration_signature(c, phase):
    """Bind calibration to effective settings, pinned baseline, AMLB revision and paths."""
    return {'benchmark': c['benchmark'], 'phase': phase, 'base_commit': c['base_commit'],
            'environment': {k: c[k] for k in ('amlb_repo', 'fedot_repo', 'python', 'amlb_python', 'fedot_python')},
            'amlb_commit': workspace_tools.git(c['amlb_repo'], 'rev-parse', 'HEAD')}


def evaluate_benchmarks(c, baseline, candidate, phase):
    rules = copy.deepcopy(c['acceptance'])
    if rules.get('mode') == 'noise_aware' and (rules.get('calibration') or rules.get('require_calibration')):
        try:
            rules['_calibration'] = phase_calibration(c, phase)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
            return {'outcome': 'INCONCLUSIVE', 'reason': str(error), 'diagnostics': {
                'classification': 'infrastructure_failure', 'failure_kinds': ['infrastructure_failure'],
                'failures': [benchmark_failure('infrastructure_failure', 'calibration_unavailable', error)]}}
    # A successful launcher is not evidence that its scheduled jobs succeeded.
    baseline = dict(baseline, status='incomplete') if baseline.get('failures') else baseline
    candidate = dict(candidate, status='incomplete') if candidate.get('failures') else candidate
    decision = evaluate(baseline, candidate, rules)
    failures = [dict(f, arm=f.get('arm') or label) for label, result in
                (('baseline', baseline), ('candidate', candidate)) for f in result.get('failures', [])]
    complete = baseline.get('status') == candidate.get('status') == 'ok'
    if complete:
        try:
            b, candidate_units = aggregate(baseline), aggregate(candidate)
            keys = lambda result: {tuple(r[k] for k in ('task', 'seed', 'fold', 'metric')) for r in result['rows']}
            if (baseline.get('conditions') != candidate.get('conditions') or keys(b) != keys(candidate_units)
                    or len(b['rows']) < rules['min_pairs']):
                raise ValueError('Incomplete or unmatched benchmark units/conditions')
        except (KeyError, ValueError, TypeError) as error:
            complete = False
            failures.append(benchmark_failure('malformed_benchmark_output', 'invalid_observations', error))
    decision['diagnostics'] = {
        'classification': ('incomplete_benchmark_evidence' if not complete else
                           'performance_uncertainty' if decision['outcome'] == 'INCONCLUSIVE' else 'complete'),
        'failure_kinds': sorted({f['kind'] for f in failures}), 'failures': failures,
        'arms': {label: {'status': result.get('status'), 'valid_observations': len(result.get('rows', []))}
                 for label, result in (('baseline', baseline), ('candidate', candidate))},
        'attribution': 'Observed arm is recorded; candidate causality is not established.',
    }
    if rules.get('_calibration') is not None:
        decision['calibration'] = rules['_calibration']
        decision['calibration_sha256'] = hashlib.sha256(
            json.dumps(rules['_calibration'], sort_keys=True).encode()).hexdigest()
    return decision


def phase_calibration(c, phase):
    """Read compatible, complete baseline-only evidence; never runs a benchmark."""
    paths = c['acceptance'].get('calibration')
    if not paths or isinstance(paths, dict) and not paths.get(phase):
        raise ValueError(f'Fresh {phase} calibration required; run reproducibility and attach its calibration.json')
    path = Path(paths[phase] if isinstance(paths, dict) else paths)
    if not path.is_file():
        raise ValueError(f"Missing {phase} calibration: {path}. Run prepare --authorize before starting a campaign.")
    calibration = read(path)
    if calibration['signature'] != calibration_signature(c, phase):
        raise ValueError('Calibration incompatible with effective benchmark configuration')
    conditions = benchmark_conditions(c, phase)
    if calibration['conditions'] != conditions:
        raise ValueError('Calibration conditions differ')
    units = calibration['units']
    keys = [(u['task'], u['seed'], u['fold'], u['metric'].removeprefix('neg_')) for u in units]
    expected = {(d['name'], seed, fold, d['metric'].removeprefix('neg_'))
                for d in conditions['datasets'] for seed in conditions['seeds'] for fold in conditions['folds']}
    if set(keys) != expected or len(keys) != len(expected) or any(
            not math.isfinite(u['noise']) or u['noise'] < 0 for u in units):
        raise ValueError('Invalid, incomplete or duplicate calibration units')
    return calibration


def require_calibrations(c):
    if c['acceptance'].get('require_calibration'):
        for phase in ('screening', 'confirmation'):
            phase_calibration(c, phase)


def reproducibility(c, phase="screening"):
    """Two repeated baseline arms in the selected phase, without agents or selection."""
    if phase not in ('screening', 'confirmation'):
        raise ValueError('Invalid reproducibility phase')
    c = copy.deepcopy(c)
    configuration.validate_config(c)
    artifact = Path(c['experiments_dir']) / ('reproducibility-' +
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    artifact.mkdir(parents=True)
    started = time.time()
    state = {'started': started, 'deadline': started + c['limits']['deadline_seconds']}
    digest = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
    save(artifact / 'config.json', {'config': c, 'config_sha256': digest,
         'source_commit': c['base_commit'], 'phase': phase, 'codex_calls': 0, **state})
    workspaces = [artifact / (label + '-workspace') for label in ('run-a', 'run-b')]
    try:
        for workspace in workspaces:
            workspace_tools.create_worktree(c['fedot_repo'], workspace, c['base_commit'])
        a, b = paired_benchmark(c, state, workspaces, artifact, ['run-a', 'run-b'], phase)
        results = {'run-a': a, 'run-b': b}
    except (Exception, KeyboardInterrupt) as error:
        results = {label: {'status': 'infrastructure_error', 'error': str(error)}
                   for label in ('run-a', 'run-b')}
        for label, result in results.items():
            save(artifact / (label + '.json'), result)
    finally:
        for workspace in workspaces:
            if workspace.exists():
                workspace_tools.remove_worktree(c['fedot_repo'], workspace)
    report = reproducibility_report(results['run-a'], results['run-b'])
    report.update(source_commit=c['base_commit'], config_sha256=digest, phase=phase,
                  artifacts={'run_a': 'run-a.json', 'run_b': 'run-b.json'}, codex_calls=0)
    save(artifact / 'report.json', report)
    if report['status'] == 'ok':
        a, b = aggregate(results['run-a']), aggregate(results['run-b'])
        units = []
        keys = ('task', 'seed', 'fold', 'metric')
        indexed = {tuple(row[k] for k in keys): row for row in b['rows']}
        for ra in a['rows']:
            rb = indexed[tuple(ra[k] for k in keys)]
            units.append({**{k: ra[k] for k in ('task', 'seed', 'fold', 'metric')},
                          'noise': max(abs(rb['mean']-ra['mean']), math.hypot(ra['stddev'], rb['stddev']))})
        save(artifact / 'calibration.json', {'signature': calibration_signature(c, phase),
             'conditions': a['conditions'], 'units': units, 'source_report': str(artifact / 'report.json')})
    return artifact
