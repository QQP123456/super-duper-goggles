"""Summarize saved pipeline timings without starting a solver.

Usage: python run_summary.py runs/baseline [runs/current] [--json]
"""
import argparse
import json
from pathlib import Path


def summarize(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'auto_result.json'
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    stages = {}
    for stage in record.get('stages', []):
        if 'seconds' in stage:
            stages[stage['stage']] = {
                'seconds': stage['seconds'],
                'exit_code': stage.get('code'),
                'timed_out': stage.get('timed_out', False),
            }
    return {'path': str(path.resolve()), 'status': record.get('status', 'unknown'),
            'stages': stages,
            'timed_stage_seconds': sum(s['seconds'] for s in stages.values()),
            'thread_configuration': record.get('thread_configuration', record.get('threads', 'not recorded'))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='One or two run directories or result JSON files')
    parser.add_argument('--json', action='store_true', help='Print machine-readable output')
    args = parser.parse_args(argv)
    if len(args.runs) > 2:
        parser.error('provide one run, or a baseline and a current run')
    try:
        runs = [summarize(p) for p in args.runs]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Cannot read saved run: {exc}\n')
    comparison = {}
    if len(runs) == 2:
        for name in runs[0]['stages'].keys() & runs[1]['stages'].keys():
            old, new = (r['stages'][name] for r in runs)
            if (old['exit_code'] == new['exit_code'] == 0
                    and not old['timed_out'] and not new['timed_out'] and new['seconds'] > 0):
                comparison[name] = {'baseline_seconds': old['seconds'],
                                    'current_seconds': new['seconds'],
                                    'ratio': old['seconds'] / new['seconds']}
    result = {'runs': runs, 'successful_stage_time_ratios': comparison,
              'note': 'Ratios compare saved times only; matching workload and numerical settings must be checked separately.'}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        for run in runs:
            print(f"{run['path']}\n  status: {run['status']}")
            for name, stage in run['stages'].items():
                print(f"  {name}: {stage['seconds']:.3f}s, exit={stage['exit_code']}, timeout={stage['timed_out']}")
            print(f"  timed stages total: {run['timed_stage_seconds']:.3f}s (not full wall time)")
            print(f"  threads: {run['thread_configuration']}")
        for name, value in comparison.items():
            print(f"{name}: baseline/current time ratio = {value['ratio']:.2f}")
        print(result['note'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
