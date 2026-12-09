"""Summarize matched Mininet runs without hiding unfinished coflows."""

import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(paths, baseline='flow', candidate='group'):
    pairs = {}
    if baseline == candidate:
        raise ValueError('Policies must differ')
    delta_key = ('worst_cct_group_minus_flow_s' if (baseline, candidate) == ('flow', 'group')
                 else 'worst_cct_candidate_minus_baseline_s')
    def schedule(run):
        return tuple((e['scheduled_s'], e['path'], e['up']) for e in run['events'])

    for path in paths:
        run = json.loads(path.read_text(encoding='utf-8'))
        key = (run['seed'], run['telemetry_delay_s'], run['budget'], run['deadline_s'],
               schedule(run), run.get('decision_interval_s', run.get('interval_s', .25)), run.get('repeat', 0))
        cell = pairs.setdefault(key, {})
        if run['policy'] not in (baseline, candidate) or run['policy'] in cell:
            raise ValueError(f'Unexpected or duplicate policy for {key}')
        cell[run['policy']] = run

    def workload(run):
        return (sorted((f['fid'], f['group'], f['scheduled_s'], f['bytes']) for f in run['flows']),
                [(e['scheduled_s'], e['path'], e['up']) for e in run['events']])

    def route_signature(run):
        return [(a['fid'], a['old'], a['new'], a['reason']) for a in run['actions']]

    rows = []
    for key, pair in sorted(pairs.items()):
        if set(pair) != {baseline, candidate} or workload(pair[baseline]) != workload(pair[candidate]):
            raise ValueError(f'Unmatched run or offered workload: {key}')
        record = dict(zip(('seed', 'telemetry_delay_s', 'budget', 'deadline_s', 'fault_schedule',
                           'decision_interval_s', 'repeat'), key))
        for name, run in pair.items():
            ccts = {g: x['cct_s'] for g, x in run['coflows'].items()}
            unfinished = sum(x is None for x in ccts.values())
            if unfinished != run['unfinished_coflows']:
                raise ValueError(f'Inconsistent completion count in {key}/{name}')
            record[name] = {'coflow_cct_s': ccts, 'worst_cct_s': max(ccts.values()) if not unfinished else None,
                            'unfinished': unfinished,
                            'voluntary_moves': sum(a['reason'] == 'voluntary' for a in run['actions']),
                            'forced_moves': sum(a['reason'] == 'failure' for a in run['actions'])}
            if record[name]['voluntary_moves'] > run['budget']:
                raise ValueError(f'Exceeded move budget in {key}/{name}')
        a, b = (record[p]['worst_cct_s'] for p in (baseline, candidate))
        record[delta_key] = b - a if a is not None and b is not None else None
        record['same_voluntary_moves'] = record[baseline]['voluntary_moves'] == record[candidate]['voluntary_moves']
        record['same_forced_moves'] = record[baseline]['forced_moves'] == record[candidate]['forced_moves']
        record['same_route_actions'] = route_signature(pair[baseline]) == route_signature(pair[candidate])
        rows.append(record)
    deltas = [r[delta_key] for r in rows if r[delta_key] is not None]
    def aggregate(selected):
        values = [r[delta_key] for r in selected]
        complete = [v for v in values if v is not None]
        return {'pairs': len(values), 'complete_pairs': len(complete),
                'candidate_faster': sum(v < 0 for v in complete),
                'candidate_slower': sum(v > 0 for v in complete),
                'mean_candidate_minus_baseline_s': mean(complete) if complete and len(complete) == len(values) else None}

    cells = {}
    for row in rows:
        cell = (row['telemetry_delay_s'], row['budget'], row['fault_schedule'], row['decision_interval_s'])
        cells.setdefault(cell, []).append(row)
    return {'baseline': baseline, 'candidate': candidate, 'pairs': rows, 'complete_pairs': len(deltas),
            'mean_paired_worst_cct_delta_s': mean(deltas) if len(deltas) == len(rows) and rows else None,
            'same_voluntary_moves': aggregate([r for r in rows if r['same_voluntary_moves']]),
            'same_voluntary_and_forced_moves': aggregate([r for r in rows if r['same_voluntary_moves'] and r['same_forced_moves']]),
            'same_route_actions': aggregate([r for r in rows if r['same_route_actions']]),
            'by_condition': [dict(zip(('telemetry_delay_s', 'budget', 'fault_schedule', 'decision_interval_s'), key),
                                  **aggregate(group)) for key, group in sorted(cells.items())]}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs', type=Path, nargs='+')
    p.add_argument('--output', type=Path)
    p.add_argument('--baseline', default='flow')
    p.add_argument('--candidate', default='group')
    args = p.parse_args()
    rendered = json.dumps(summarize(args.logs, args.baseline, args.candidate), indent=2) + '\n'
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
