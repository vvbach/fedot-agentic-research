#!/usr/bin/env python3
"""Operator entry point. External research execution always requires --authorize."""
import argparse
import json
from pathlib import Path

from autoresearch.config import load_config
from autoresearch.benchmark import reproducibility
from autoresearch.runner import check, experiment, resume_candidate, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'configs/research.yaml'))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check')
    setup = commands.add_parser('prepare', help='Generate missing calibration phases without Codex')
    setup.add_argument('--authorize', action='store_true')
    run = commands.add_parser('run')
    run.add_argument('--strategy', choices=['independent', 'recursive'])
    run.add_argument('--authorize', action='store_true', help='Authorize real Codex, tests, and AMLB processes')
    resume = commands.add_parser('resume')
    destination = resume.add_mutually_exclusive_group(required=True)
    destination.add_argument('--run-dir')
    destination.add_argument('--candidate', help='Revalidate an existing candidate without Codex')
    resume.add_argument('--authorize', action='store_true')
    repeat = commands.add_parser('reproducibility', help='Run two repeated pinned baseline arms without Codex')
    repeat.add_argument('--phase', choices=['screening', 'confirmation'], default='screening')
    repeat.add_argument('--authorize', action='store_true')
    args = parser.parse_args()
    if args.command == 'check':
        report = check(load_config(args.config))
        print(json.dumps(report, indent=2))
        return 0 if report['status'] == 'ok' else 1
    if not args.authorize:
        parser.error('Real Codex/tests/AMLB require explicit --authorize; no interactive prompts are used.')
    if args.command == 'resume':
        try:
            if args.candidate:
                result = resume_candidate(args.candidate, load_config(args.config))
            else:
                result = experiment(run_dir=args.run_dir)
        except ValueError as error:
            parser.error(str(error))
    elif args.command == 'prepare':
        try:
            result = prepare(load_config(args.config))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            parser.error(str(error))
    elif args.command == 'reproducibility':
        result = (reproducibility(load_config(args.config)) if args.phase == 'screening' else
                  reproducibility(load_config(args.config), phase=args.phase))
    else:
        try:
            result = experiment(load_config(args.config), args.strategy)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            parser.error(str(error))
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
