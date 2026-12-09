"""Re-run a few policies on one evaluation trace with full telemetry kept, for demo_viz.py replays.

Example:
  python demo_runs.py --out demo --split test --index 5 --policies ecmp,rule --extra cfq=models/cfq_s7.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate import BASELINES, SPLITS
from v2lib import run_episode

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--split', default='test', choices=list(SPLITS))
p.add_argument('--index', type=int, required=True, help='trace index within the split')
p.add_argument('--policies', default='ecmp,rule')
p.add_argument('--extra', action='append', default=[], help='name=model.json (rich_ddqn policy)')
a = p.parse_args()
seeds, cases = SPLITS[a.split]
seed, cond = list(seeds)[a.index], cases[a.index % len(cases)]
specs = {k: BASELINES[k] for k in a.policies.split(',') if k}
for e in a.extra:
    k, v = e.split('=', 1)
    specs[k] = dict(policy='rich_ddqn', model=Path(v))
with ThreadPoolExecutor(len(specs)) as pool:
    futs = {k: pool.submit(run_episode, a.out / f'{k}_{cond["name"]}_s{seed}', cond, seed, s['policy'],
                           model=s.get('model'), rule=s.get('rule'), keep='all') for k, s in specs.items()}
    for k, f in futs.items():
        r = f.result()
        print(k, cond['name'], seed, f"{r['capped_mean_cct_ms']:.3f} ms", r.get('applied'))
