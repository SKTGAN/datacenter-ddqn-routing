"""Assemble a CF dataset from whatever branch episodes have finished (same seeded plan as cf_rollouts.py)."""
import argparse
import json
from pathlib import Path
import random

from cf_rollouts import choose_branches
from v2lib import TRAIN_CASES, load_decisions, menu_decisions, read_json, write_json

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True, help='e.g. .../cf/rule')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--points', type=int, default=8)
p.add_argument('--policy', default='rich_rule')
a = p.parse_args()
dataset, n_branch, complete_traces = [], 0, 0
for tdir in sorted(a.root.iterdir()):
    if not (tdir / 'base/result.json').exists():
        continue
    seed = int(tdir.name.rsplit('_s', 1)[1])
    cond = TRAIN_CASES[(seed - 9000) % 8]
    base = read_json(tdir / 'base/result.json')
    menus = menu_decisions(load_decisions(tdir / 'base', a.policy))
    plan = choose_branches(menus, a.points, random.Random(seed * 7919))
    all_done = True
    for item in plan:
        r = menus[item['k']]
        labels = {json.dumps(item['base']): 0.}
        for alt in item['alternatives']:
            tag = 'keep' if alt is None else f'{alt[0]}_{alt[1]}'
            f = tdir / f'k{item["k"]:03d}_{tag}' / 'result.json'
            if f.exists():
                br = read_json(f)
                assert br['forced'] and br['forced'][0]['index'] == item['k']
                labels[json.dumps(alt)] = base['capped_mean_cct_ms'] - br['capped_mean_cct_ms']
                n_branch += 1
            else:
                all_done = False
        if len(labels) > 1:
            dataset.append(dict(seed=seed, condition=cond['name'], k=item['k'], time_ns=r['time_ns'],
                                base_action=item['base'], base_cct=base['capped_mean_cct_ms'],
                                candidates=[dict(action=c['action'], features=c['features'],
                                                 advantage_ms=labels.get(json.dumps(c['action'])))
                                            for c in r['candidates']]))
    complete_traces += all_done
write_json(a.out, dict(base_policy=str(a.root), points=a.points, branch_episodes=n_branch,
                       complete_traces=complete_traces, records=dataset))
print(f'records {len(dataset)}, branch episodes {n_branch}, fully complete traces {complete_traces}')
