"""Why did DDQN fail? Measure the Monte-Carlo return noise a TD learner sees.

For fixed physical traces, run the BC policy with the v1 training exploration rate
under several exploration seeds. The spread of capped mean CCT across seeds on the
SAME trace is pure behaviour noise in the episodic return that DDQN regresses on
(gamma = 1). Compare with |A(s,a)| of single decisions from cf_rollouts.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from v2lib import TRAIN_CASES, V1, run_episode, write_json

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--traces', type=int, default=16)
p.add_argument('--repeats', type=int, default=6)
p.add_argument('--epsilon', type=float, default=.2)
p.add_argument('--workers', type=int, default=8)
a = p.parse_args()
model = V1 / 'results/ns3_rich_run/bc_only_seed7/final_model.json'
jobs = []
for i in range(a.traces):
    seed = 9600 + i
    cond = TRAIN_CASES[i % 8]
    for r in range(a.repeats):
        jobs.append((seed, cond, r))
with ThreadPoolExecutor(a.workers) as pool:
    res = list(pool.map(lambda j: (j, run_episode(a.out / f'{j[1]["name"]}_s{j[0]}_e{j[2]}', j[1], j[0], 'rich_ddqn',
                                                   model=model, epsilon=a.epsilon, exploration_seed=1000 + j[2])), jobs))
per = {}
for (seed, cond, r), out in res:
    per.setdefault(seed, dict(condition=cond['name'], cct=[]))['cct'].append(out['capped_mean_cct_ms'])
stds = [float(np.std(v['cct'], ddof=1)) for v in per.values()]
write_json(a.out / 'noise_probe.json', dict(epsilon=a.epsilon, repeats=a.repeats, per_trace=per,
           mean_within_trace_std_ms=float(np.mean(stds)), median_within_trace_std_ms=float(np.median(stds))))
print('within-trace std of episode CCT (ms): mean %.3f median %.3f' % (np.mean(stds), np.median(stds)))
