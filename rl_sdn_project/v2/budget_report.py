"""Sample-efficiency table: CF-Q trained on the first N CF traces, evaluated on val, vs the simulation spent.

Simulation episodes for N traces = N base (rule) runs + the branch runs of those traces (cfq_train uses the
first N trace seeds in sorted order). DDQN reference: 120 teacher episodes (BC data) + 240 RL episodes.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--cf', type=Path, required=True)
p.add_argument('--base', type=Path, required=True, help='eval/results_val.jsonl (rule, ddqn_bc_*, cfq_s*)')
p.add_argument('--budget', type=Path, required=True, help='eval_budget/results_val.jsonl (cfqbud{N}_s*)')
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
recs = json.loads(a.cf.read_text())['records']
labels = defaultdict(int)
for r in recs:
    labels[r['seed']] += sum(1 for c in r['candidates'] if c['advantage_ms'] is not None and c['action'] != r['base_action'])
traces = sorted(labels)
rows = defaultdict(dict)
for f in (a.base, a.budget):
    for l in f.read_text().splitlines():
        r = json.loads(l)
        rows[r['method']][r['seed']] = r['capped_mean_cct_ms']
rule = rows['rule']
rng = np.random.default_rng(3)


def fam_gain(prefix):
    ms = [m for m in rows if m.rsplit('_s', 1)[0] == prefix and m.rsplit('_s', 1)[-1].isdigit()]
    seeds = sorted(set.intersection(*(set(rows[m]) for m in ms)) & set(rule))
    d = np.mean([[rule[s] - rows[m][s] for s in seeds] for m in ms], axis=0)
    b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    return dict(gain_ms=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                n_traces=len(seeds), n_models=len(ms))


out_rows = []
for n in (10, 30, 60, 120, len(traces)):
    fam = f'cfqbud{n}' if n != len(traces) else 'cfq'
    if not any(m.startswith(fam + '_s') for m in rows):
        continue
    g = fam_gain(fam)
    eps = n + sum(labels[s] for s in traces[:n])
    out_rows.append(dict(traces=n, episodes=eps, **g))
ddqn = fam_gain('ddqn_bc')
res = dict(rows=out_rows, ddqn_episodes=360, ddqn_gain_ms=ddqn['gain_ms'], ddqn_ci=[ddqn['lo'], ddqn['hi']],
           reference={'DDQN（BC 初始化）': (360, ddqn['gain_ms'])})
a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for r in out_rows:
    print(r)
print('ddqn', ddqn)
