"""Configuration loading and scientific validation; no external execution."""
import math
import os
from pathlib import Path
import re

import yaml

from .agent import safe_path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    for key in ('fedot_repo', 'amlb_repo', 'experiments_dir', 'python', 'amlb_python', 'fedot_python'):
        config[key] = os.path.abspath(ROOT / config[key])
    executable = config['codex']['executable']
    if '/' in executable:
        config['codex']['executable'] = os.path.abspath(ROOT / executable)
    if config['acceptance'].get('calibration'):
        value = config['acceptance']['calibration']
        config['acceptance']['calibration'] = ({phase: str((ROOT / path).resolve()) for phase, path in value.items()}
            if isinstance(value, dict) else str((ROOT / value).resolve()))
    validate_config(config)
    return config


def validate_config(c):
    if not re.fullmatch(r'[0-9a-fA-F]{40}', c['base_commit']):
        raise ValueError('Pin base_commit to a full Git SHA')
    if c['strategy'] not in ('independent', 'recursive'):
        raise ValueError('Invalid strategy')
    for section, keys in [('limits', ['iterations', 'candidates_per_iteration', 'codex_calls',
                                      'deadline_seconds', 'test_timeout', 'benchmark_timeout', 'memory_chars']),
                          ('codex', ['timeout']),
                          ('benchmark', ['max_runtime_seconds', 'cores', 'max_mem_size_mb'])]:
        if any(not isinstance(c[section][k], (int, float)) or c[section][k] <= 0 for k in keys):
            raise ValueError(f'Positive numbers required in {section}')
    for k in ('iterations', 'candidates_per_iteration', 'codex_calls', 'memory_chars'):
        if type(c['limits'][k]) is not int:
            raise ValueError(f'{k} must be an integer')
    if not c['validation_commands'] or any(not isinstance(v, list) or not v or
            any(not isinstance(t, str) for t in v) for v in c['validation_commands']):
        raise ValueError('Validation commands must be nonempty argument lists')
    if not c['permitted_paths'] or any(not safe_path(p) for p in c['permitted_paths']):
        raise ValueError('Invalid permitted paths')
    if c['limits']['memory_chars'] < 2:
        raise ValueError('memory_chars must accommodate an empty JSON array')
    if any(not isinstance(p, str) or not safe_path(p) or not any(
            p == prefix.rstrip('/') or p.startswith(prefix.rstrip('/') + '/')
            for prefix in c['permitted_paths']) for p in c.get('research_paths', [])):
        raise ValueError('Research paths must be within permitted source paths')
    for phase in ('screening', 'confirmation'):
        p = c['benchmark'][phase]
        if not p['datasets'] or not p['seeds'] or not p['folds']:
            raise ValueError('Both phases need datasets, seeds and folds')
        if len(set(p['seeds'])) != len(p['seeds']) or len(set(p['folds'])) != len(p['folds']):
            raise ValueError('Duplicate seeds/folds')
        if any(type(s) is not int or s < 0 for s in p['seeds'] + p['folds']):
            raise ValueError('Seeds/folds must be nonnegative integers')
        names = [d['name'] for d in p['datasets']]
        if len(set(names)) != len(names) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', n) for n in names):
            raise ValueError('Unique simple dataset names required')
        for d in p['datasets']:
            if type(d['openml_task_id']) is not int or d['openml_task_id'] <= 0:
                raise ValueError('Use positive OpenML task IDs')
            if not isinstance(d['metric'], str) or not d['metric']:
                raise ValueError('Configure an explicit AMLB metric')
    s, f = c['benchmark']['screening'], c['benchmark']['confirmation']
    if {d['openml_task_id'] for d in s['datasets']} & {d['openml_task_id'] for d in f['datasets']} and set(s['seeds']) & set(f['seeds']):
        raise ValueError('Confirmation requires separate task IDs or separate seeds')
    repetitions = c['benchmark'].get('repetitions', 1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('benchmark.repetitions must be a positive integer')
    a = c['acceptance']
    if a.get('mode', 'legacy') not in ('legacy', 'noise_aware'):
        raise ValueError('Unknown acceptance mode')
    if a.get('regression_safety', 'hard') not in ('hard', 'noise_aware'):
        raise ValueError('Unknown regression safety policy')
    if type(a.get('require_calibration', False)) is not bool:
        raise ValueError('require_calibration must be boolean')
    if a.get('mode', 'legacy') != 'noise_aware' and (
            a.get('regression_safety') == 'noise_aware' or a.get('require_calibration')):
        raise ValueError('Noise-aware safety/calibration requires noise_aware acceptance mode')
    if a.get('mode') == 'noise_aware':
        if not isinstance(a.get('noise_multiplier'), (int, float)) or not math.isfinite(a['noise_multiplier']) or a['noise_multiplier'] <= 0:
            raise ValueError('Positive explicit noise_multiplier required')
        for phase in ('screening', 'confirmation'):
            for d in c['benchmark'][phase]['datasets']:
                policy = a.get('metrics', {}).get(d['metric']) or a.get('metrics', {}).get('neg_' + d['metric'])
                if not policy or any(not isinstance(policy.get(k), (int, float)) or not math.isfinite(policy[k]) or policy[k] < 0 for k in ('scale', 'max_regression')) or policy['scale'] == 0:
                    raise ValueError('Explicit metric scale > 0 and max_regression >= 0 required')
    if type(a['min_pairs']) is not int or a['min_pairs'] < 1 or any(
            not math.isfinite(a[k]) or a[k] < 0 for k in ('min_mean_gain', 'max_pair_regression')):
        raise ValueError('Invalid acceptance thresholds')
