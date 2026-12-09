"""Describe scoring and reserve effects on matching Mininet traces."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def analyze(files):
    cells = defaultdict(dict)
    for file in files:
        run = json.loads(file.read_text(encoding='utf-8'))
        schedule = tuple((e['scheduled_s'], e['path'], e['up']) for e in run['events'])
        if not schedule:
            raise ValueError(f'No observed fault events: {file}')
        key = (run['seed'], run['telemetry_delay_s'], run['budget'], schedule,
               run.get('decision_interval_s', .25), run['deadline_s'], run.get('repeat', 0))
        if run['policy'] in cells[key]:
            raise ValueError(f'Duplicate policy in {key}: {file}')
        cells[key][run['policy']] = run

    rows = []
    for key, policies in sorted(cells.items()):
        offered = {tuple(sorted((f['fid'], f['group'], f['scheduled_s'], f['bytes']) for f in r['flows']))
                   for r in policies.values()}
        if len(offered) != 1:
            raise ValueError(f'Mismatched offered workload in {key}')
        result = {}
        for name, run in policies.items():
            ccts = [g['cct_s'] for g in run['coflows'].values()]
            unfinished = sum(cct is None for cct in ccts)
            if unfinished != run['unfinished_coflows']:
                raise ValueError(f'Inconsistent coflow count in {key}/{name}')
            result[name] = {'worst_cct_s': None if unfinished else max(ccts),
                            'unfinished': unfinished,
                            'voluntary': sum(a['reason'] == 'voluntary' for a in run['actions']),
                            'forced': sum(a['reason'] == 'failure' for a in run['actions'])}
            if result[name]['voluntary'] > key[2]:
                raise ValueError(f'Exceeded budget in {key}/{name}')

        def diff(candidate, baseline):
            vals = [result.get(p, {}).get('worst_cct_s') for p in (candidate, baseline)]
            return vals[0] - vals[1] if None not in vals else None

        group_on = diff('group_reserve', 'flow_reserve')
        group_off = diff('group', 'flow')
        rows.append({'seed': key[0], 'delay_s': key[1], 'budget': key[2], 'fault_schedule': key[3],
                     'repeat': key[-1], 'policies': result, 'group_effect_with_reserve_s': group_on,
                     'group_effect_without_reserve_s': group_off,
                     'reserve_effect_flow_s': diff('flow_reserve', 'flow'),
                     'reserve_effect_group_s': diff('group_reserve', 'group'),
                     'interaction_s': group_on - group_off if None not in (group_on, group_off) else None})
    return {'note': 'Descriptive per trace contrasts, candidate minus baseline. Not a causal estimate across run batches.',
            'cells': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs', nargs='+', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    text = json.dumps(analyze(a.logs), indent=2) + '\n'
    if a.output:
        a.output.write_text(text, encoding='utf-8')
    print(text, end='')
