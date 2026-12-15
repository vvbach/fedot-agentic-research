"""Atomic JSON artifacts and bounded, strategy-specific research context."""
import json
import os
from pathlib import Path, PurePosixPath
import re


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def compact_record(record):
    """Prompt-only whitelist. Raw decisions/observations remain in artifacts."""
    def text(value):
        if not isinstance(value, str):
            return None
        return re.sub(r'(?<![\w])(?:/[^\s,;]+|[A-Za-z]:[\\/][^\s,;]+)', '<path>', value)

    hypothesis, decision = record.get('hypothesis', {}), record.get('decision', {})
    units = decision.get('units', [])
    gains = [u['gain'] for u in units if isinstance(u.get('gain'), (int, float))]
    validation = record.get('validation_outcome', 'not_recorded')
    outcome = decision.get('outcome', 'INCONCLUSIVE')
    modules = record.get('modified_modules', hypothesis.get('target_files', []))
    lessons = {'KEEP': 'Screening supports this implementation; mechanism causality remains unproven.',
               'REJECT': 'This implementation failed the configured policy; other mechanism variants remain untested.',
               'INCONCLUSIVE': 'Screening does not establish improvement or safety; do not treat the mechanism as validated.'}
    summary = {
        'title': text(hypothesis.get('title')),
        'target_mechanism': text(hypothesis.get('proposed_mechanism', hypothesis.get('description'))),
        'modified_modules': [p for p in modules if isinstance(p, str) and
                             not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts
                             and not re.match(r'[A-Za-z]:', p)],
        'expected_effect': text(hypothesis.get('expected_improvement')),
        'validation_outcome': validation,
        'mean_gain': decision.get('mean_gain'),
        'worst_unit_gain': min(gains) if gains else None,
        'noise_margin': decision.get('noise_margin'),
        'decision': outcome,
        'reason': text(decision.get('reason')),
        'lessons': lessons.get(outcome, lessons['INCONCLUSIVE']) + ' ' +
                   ('Scoped validation passed; it does not establish predictive improvement.'
                    if validation == 'ok' else 'Validation did not establish scoped correctness.'),
        'unresolved_questions': (text(hypothesis.get('possible_regressions')) or
                                 'Which task mechanisms explain the observed outcome?') +
                                (' Is fixed-budget improvement reproducible?' if outcome != 'KEEP' else
                                 ' Does this generalize to the terminal holdout?'),
    }
    diagnostics = decision.get('diagnostics', {})
    if diagnostics.get('classification') in ('incomplete_benchmark_evidence', 'infrastructure_failure'):
        groups = {}
        for failure in diagnostics.get('failures', []):
            key = (failure.get('arm'), failure['kind'])
            group = groups.setdefault(key, {'arm': key[0], 'kind': key[1], 'count': 0, 'tasks': [], 'errors': []})
            group['count'] += 1
            task, error = failure.get('task'), text(failure.get('error'))
            if task and task not in group['tasks']:
                group['tasks'].append(task)
            if error and error not in group['errors'] and len(group['errors']) < 2:
                group['errors'].append(error)
        summary['failure_summary'] = {
            'classification': diagnostics['classification'], 'groups': list(groups.values()),
            'attribution': 'Errors observed in these arms; candidate causality is not established.',
        }
        summary['lessons'] = ('Incomplete benchmark evidence is not a performance verdict. '
                              'Reported model job errors and verified controller/infrastructure failures are distinct. '
                              'Candidate causality is not established.')
    elif diagnostics.get('classification') == 'performance_uncertainty':
        summary['failure_summary'] = {'classification': 'performance_uncertainty', 'groups': []}
    return summary


def context(config, strategy, records):
    result = {
        'objective': config['objective'],
        'constraints': {
            'permitted_paths': config['permitted_paths'],
            'scope': 'One small, technically testable FEDOT change. Inspect actual source.',
            'validation': 'Controller owns tests, budgets and acceptance. Do not change them.',
        },
    }
    if config.get('research_paths'):
        result['research_paths'] = config['research_paths']
    if config.get('benchmark'):
        result['constraints']['computational_budget'] = {k: config['benchmark'][k] for k in
            ('max_runtime_seconds', 'cores', 'max_mem_size_mb')}
    if strategy == 'recursive':
        # Prioritize newest complete records, retain chronological order, never splice JSON.
        selected = []
        for record in reversed(records):
            summary = compact_record(record)
            proposed = [summary, *selected]
            if len(json.dumps(proposed, ensure_ascii=False)) <= config['limits']['memory_chars']:
                selected = proposed
        result['research_memory'] = selected
    elif strategy != 'independent':
        raise ValueError('Unknown strategy')
    return result
