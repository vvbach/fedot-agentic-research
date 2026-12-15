"""Paired deterministic screening decisions; no statistical significance claims."""
import math
import statistics


def evaluate(baseline, candidate, rules, validation='ok'):
    def decision(outcome, reason):
        return {'outcome': outcome, 'reason': reason}
    if validation == 'invalid':
        return decision('REJECT', 'Patch scope or configured tests failed.')
    if validation != 'ok':
        return decision('INCONCLUSIVE', 'Validation interrupted or infrastructure unavailable.')
    if baseline.get('conditions') != candidate.get('conditions'):
        return decision('INCONCLUSIVE', 'Experimental conditions differ.')
    if baseline.get('status') != 'ok' or candidate.get('status') != 'ok':
        return decision('INCONCLUSIVE', 'AMLB execution failed, timed out, or is incomplete.')
    try:
        baseline, candidate = aggregate(baseline), aggregate(candidate)
    except (KeyError, ValueError, TypeError):
        return decision('INCONCLUSIVE', 'Invalid or incomplete repetitions.')
    if rules.get('mode', 'legacy') == 'noise_aware':
        return noise_evaluate(baseline, candidate, rules)
    def indexed(result):
        rows = result['rows']
        index = {(r['task'], r['seed'], r['fold'], r['metric']): r['score'] for r in rows}
        if len(index) != len(rows) or any(not math.isfinite(v) for v in index.values()):
            raise ValueError('Duplicate/nonfinite scores')
        return index
    try:
        b, c = indexed(baseline), indexed(candidate)
    except (KeyError, ValueError, TypeError):
        return decision('INCONCLUSIVE', 'Invalid benchmark records.')
    if b.keys() != c.keys() or len(b) < rules['min_pairs']:
        return decision('INCONCLUSIVE', 'Insufficient matched pairs.')
    gains = [(c[k] - b[k]) / max(abs(b[k]), 1e-12) for k in b]
    mean = sum(gains) / len(gains)
    if min(gains) < -rules['max_pair_regression'] or mean < 0:
        return decision('REJECT', f'Observed regression; mean relative gain {mean:.6g}.')
    if mean >= rules['min_mean_gain']:
        return decision('KEEP', f'Mean relative gain {mean:.6g}; {len(gains)} pairs.')
    return decision('INCONCLUSIVE', f'Gain {mean:.6g} below configured threshold.')


def reproducibility_report(run_a, run_b):
    """Descriptive paired repeat differences; never changes acceptance policy."""
    def runtime(value):
        return value if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 else None

    def difference(a, b):
        return b - a if a is not None and b is not None else None

    def total(result):
        executions = result.get('executions', [])
        times = [runtime(e.get('seconds')) for e in executions]
        return sum(times) if times and all(t is not None for t in times) else None

    a_time, b_time = total(run_a), total(run_b)
    raw_a, raw_b = run_a, run_b
    try:
        run_a, run_b = aggregate(run_a), aggregate(run_b)
    except (KeyError, ValueError, TypeError):
        run_a, run_b = dict(raw_a, status='incomplete', rows=[]), dict(raw_b, status='incomplete', rows=[])
    report = {'status': 'inconclusive', 'pairs': [],
              'summary': {'matched_pairs': 0, 'mean_absolute_difference': None,
                          'max_absolute_difference': None},
              'runtime': {'run_a_seconds': a_time, 'run_b_seconds': b_time,
                          'difference_seconds': difference(a_time, b_time)},
              'relative_difference_formula': 'abs(score_b - score_a) / max(abs(score_a), 1e-12)'}
    if run_a.get('conditions') != run_b.get('conditions'):
        report['reason'] = 'Benchmark conditions differ.'
        return report
    try:
        def index(result):
            rows = result['rows']
            indexed = {(r['task'], r['seed'], r['fold'], r['metric']): r for r in rows}
            if len(indexed) != len(rows) or any(not math.isfinite(r['score']) for r in rows):
                raise ValueError('Duplicate or nonfinite benchmark records')
            return indexed
        a, b = index(run_a), index(run_b)
        conditions = run_a['conditions']
        expected = {(d['name'], seed, fold) for d in conditions['datasets']
                    for seed in conditions['seeds'] for fold in conditions['folds']}
        complete = (bool(expected) and a.keys() == b.keys() and len(a) == len(expected)
                    and {key[:3] for key in a} == expected)
        for key in sorted(a.keys() & b.keys()):
            ra, rb = a[key], b[key]
            absolute = abs(rb['score'] - ra['score'])
            ta, tb = runtime(ra.get('duration_seconds')), runtime(rb.get('duration_seconds'))
            report['pairs'].append({'dataset': key[0], 'seed': key[1], 'fold': key[2], 'metric': key[3],
                'score_a': ra['score'], 'score_b': rb['score'], 'absolute_difference': absolute,
                'relative_difference': absolute / max(abs(ra['score']), 1e-12),
                'runtime_a_seconds': ta, 'runtime_b_seconds': tb,
                'runtime_difference_seconds': difference(ta, tb)})
    except (KeyError, ValueError, TypeError) as error:
        report['reason'] = f'Invalid or missing benchmark records: {error}'
        return report
    differences = [pair['absolute_difference'] for pair in report['pairs']]
    if differences:
        report['summary'] = {'matched_pairs': len(differences),
            'mean_absolute_difference': sum(differences) / len(differences),
            'max_absolute_difference': max(differences)}
    if complete and run_a.get('status') == run_b.get('status') == 'ok':
        report['status'] = 'ok'
    else:
        report['reason'] = 'Incomplete, failed, or unmatched benchmark executions; partial evidence only.'
    return report


def aggregate(result):
    """One unit per task/seed/fold/metric; repetitions never increase pair count."""
    count = result.get('conditions', {}).get('repetitions', 1)
    if type(count) is not int or count < 1:
        raise ValueError('Invalid repetition count')
    groups = {}
    for row in result['rows']:
        key = tuple(row[k] for k in ('task', 'seed', 'fold', 'metric'))
        rep = row.get('repetition', 0)
        if type(rep) is not int or not 0 <= rep < count or not math.isfinite(row['score']):
            raise ValueError('Invalid observation')
        group = groups.setdefault(key, {})
        if rep in group:
            raise ValueError('Duplicate repetition')
        group[rep] = row
    conditions = result.get('conditions', {})
    if conditions.get('datasets'):
        expected = {(d['name'], seed, fold) for d in conditions['datasets']
                    for seed in conditions['seeds'] for fold in conditions['folds']}
        if {k[:3] for k in groups} != expected or len(groups) != len(expected):
            raise ValueError('Missing or unexpected benchmark units')
        metrics = {d['name']: d['metric'] for d in conditions['datasets']}
        if any(k[3] not in (metrics[k[0]], 'neg_' + metrics[k[0]]) for k in groups):
            raise ValueError('Unexpected metric')
    rows = []
    for key, group in groups.items():
        if set(group) != set(range(count)):
            raise ValueError('Missing repetitions')
        observations = [group[i]['score'] for i in range(count)]
        row = dict(group[0], score=statistics.mean(observations),
                   mean=statistics.mean(observations),
                   stddev=statistics.stdev(observations) if count > 1 else 0.0,
                   observations=observations, repetitions=count)
        row.pop('repetition', None)
        durations = [group[i].get('duration_seconds') for i in range(count)]
        row['duration_seconds'] = (sum(durations) / count if all(
            isinstance(t, (int, float)) and math.isfinite(t) for t in durations) else None)
        rows.append(row)
    return dict(result, rows=rows)


def noise_evaluate(baseline, candidate, rules):
    """Descriptive engineering envelope, not a confidence interval or hypothesis test."""
    def decision(outcome, reason, **evidence):
        return dict(outcome=outcome, reason=reason, **evidence)
    try:
        safety_policy = rules.get('regression_safety', 'hard')
        if safety_policy not in ('hard', 'noise_aware'):
            raise ValueError('Unknown regression safety policy')
        index = lambda result: {tuple(r[k] for k in ('task', 'seed', 'fold', 'metric')): r
                                for r in result['rows']}
        b, c = index(baseline), index(candidate)
        if b.keys() != c.keys() or len(b) < rules['min_pairs']:
            raise ValueError('Insufficient matched units')
        calibration = rules.get('_calibration')
        if calibration is not None and calibration['conditions'] != baseline['conditions']:
            raise ValueError('Calibration conditions differ')
        calibrated = {tuple(r[k] for k in ('task', 'seed', 'fold', 'metric')): r['noise']
                      for r in calibration['units']} if calibration else {}
        if calibration and (len(calibrated) != len(calibration['units']) or any(
                not math.isfinite(v) or v < 0 for v in calibrated.values())):
            raise ValueError('Invalid or duplicate calibration units')
        if calibration and calibrated.keys() != b.keys():
            raise ValueError('Calibration units differ')
        units = []
        for key, rb in b.items():
            rc = c[key]
            if min(rb['repetitions'], rc['repetitions']) < 2:
                raise ValueError('Noise-aware evaluation requires at least two repetitions')
            alias = key[3][4:] if key[3].startswith('neg_') else 'neg_' + key[3]
            policy = rules['metrics'].get(key[3]) or rules['metrics'][alias]
            scale = policy['scale']
            # AMLB result is already oriented: negative logloss and raw logloss labels
            # both denote the sign-adjusted result column, never negate it again.
            gain = (rc['mean'] - rb['mean']) / scale
            noise = math.hypot(rb['stddev'], rc['stddev']) / scale
            if calibration:
                noise = max(noise, calibrated[key] / scale)
            margin = rules['noise_multiplier'] * noise
            units.append(dict(task=key[0], seed=key[1], fold=key[2], metric=key[3],
                              gain=gain, margin=margin, baseline=rb, candidate=rc,
                              lower=gain-margin, upper=gain+margin,
                              max_regression=policy['max_regression']))
        mean = statistics.mean(u['gain'] for u in units)
        # No division by sqrt(n): folds and repeated time-limited runs may correlate.
        margin = statistics.mean(u['margin'] for u in units)
        evidence = dict(units=units, mean_gain=mean, noise_margin=margin,
                        lower=mean-margin, upper=mean+margin,
                        regression_safety=safety_policy)
        if safety_policy == 'noise_aware':
            for unit in units:
                threshold = -unit['max_regression']
                unit['safety'] = ('regression' if unit['upper'] < threshold else
                                  'uncertain' if unit['lower'] <= threshold else 'satisfied')
            if any(u['safety'] == 'regression' for u in units):
                return decision('REJECT', 'Per-unit upper bound below regression safety limit.', **evidence)
            if any(u['safety'] == 'uncertain' for u in units):
                return decision('INCONCLUSIVE', 'Per-unit regression safety is uncertain.', **evidence)
            if mean - margin > rules['min_mean_gain'] and mean - margin > 0:
                return decision('KEEP', 'Improvement exceeds noise envelope and minimum gain; all units safe.', **evidence)
            return decision('INCONCLUSIVE', 'Improvement not established after accounting for noise.', **evidence)
        # Historical hard policy, including its aggregate regression veto and >= boundary.
        if any(u['gain'] < -u['max_regression'] for u in units):
            return decision('REJECT', 'Explicit per-unit regression safety limit exceeded.', **evidence)
        if mean + margin < 0:
            return decision('REJECT', 'Mean regression exceeds measured noise envelope.', **evidence)
        if mean - margin >= rules['min_mean_gain'] and mean - margin > 0:
            return decision('KEEP', 'Improvement exceeds noise envelope and minimum gain.', **evidence)
        return decision('INCONCLUSIVE', 'Difference is uncertain within the configured noise policy.', **evidence)
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as error:
        return decision('INCONCLUSIVE', str(error))
