"""Paper-style held-out evaluation on paired traffic traces.

Splits (disjoint trace-seed ranges, never used for training or selection):
  val   10000-10031  in-distribution, 8 training conditions x 4  (selection only)
  test  11000-11063  in-distribution, 8 training conditions x 8
  ood   12000-12047  out-of-distribution, 8 OOD conditions x 6
Every policy runs on exactly the same physical traces (paired design).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

from v2lib import TRAIN_CASES, OOD_CASES, TEACHER, V1, run_episode, write_json

SPLITS = dict(val=(range(10000, 10032), TRAIN_CASES), test=(range(11000, 11064), TRAIN_CASES),
              ood=(range(12000, 12048), OOD_CASES))
V1RUN = V1 / 'results/ns3_rich_run'
RULE_T0P5 = {**TEACHER, 'rule_threshold_ms': .5}
BASELINES = {
    'ecmp': dict(policy='fecmp'),
    'prolet': dict(policy='prolet'),
    'rule': dict(policy='rich_rule', rule=TEACHER),                         # teacher, cap32, threshold 0
    'rule_t0p5': dict(policy='rich_rule', rule=RULE_T0P5),                  # v1 validation-selected cap32
    'rule_full': dict(policy='rich_rule', rule={**RULE_T0P5, 'candidate_limit': 4096}),
    'legacy_rule': dict(policy='legacy_rule', rule=dict(policy='legacy_rule', budget=24, cooldown_us=3000,
                                                        rule_threshold_ms=0., legacy_gain_fraction=.18)),
}
for seed in (7, 13, 29):
    BASELINES[f'bc_only_s{seed}'] = dict(policy='rich_ddqn', model=V1RUN / f'bc_only_seed{seed}/final_model.json')
    BASELINES[f'ddqn_scratch_s{seed}'] = dict(policy='rich_ddqn', model=V1RUN / f'scratch_ddqn_seed{seed}/final_model.json')
    BASELINES[f'ddqn_bc_s{seed}'] = dict(policy='rich_ddqn', model=V1RUN / f'bc_ddqn_seed{seed}/final_model.json')


def jobs_for(split, policies, out):
    seeds, cases = SPLITS[split]
    for name, spec in policies.items():
        for i, seed in enumerate(seeds):
            cond = cases[i % len(cases)]
            yield name, spec, cond, seed, out / split / name / f'{cond["name"]}_s{seed}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=list(SPLITS), required=True)
    p.add_argument('--policies', default='all', help='comma list of builtin names, "all", or @file.json {name:spec}')
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()
    if a.policies == 'all':
        policies = BASELINES
    elif a.policies.startswith('@'):
        policies = {k: {**v, **({'model': Path(v['model'])} if 'model' in v else {})}
                    for k, v in json.loads(Path(a.policies[1:]).read_text()).items()}
    else:
        policies = {k: BASELINES[k] for k in a.policies.split(',')}
    jobs = list(jobs_for(a.split, policies, a.out))
    rows, started = [], time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(run_episode, folder, cond, seed, spec['policy'], model=spec.get('model'),
                            rule=spec.get('rule'), keep='none'): (name, spec) for name, spec, cond, seed, folder in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            name, spec = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:  # keep going; failures are recorded, never silently dropped
                print('FAILED', name, exc, flush=True)
                continue
            row['method'] = name
            rows.append(row)
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - started
                print(f'{a.split} {n}/{len(jobs)} {el/60:.1f} min, eta {el/n*(len(jobs)-n)/60:.1f} min', flush=True)
    out = a.out / f'results_{a.split}.jsonl'
    old = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            old[(r['method'], r['seed'])] = r
    for r in rows:
        old[(r['method'], r['seed'])] = r
    out.write_text(''.join(json.dumps(r) + '\n' for r in sorted(old.values(), key=lambda r: (r['method'], r['seed']))))
    print('wrote', out, len(old), 'rows; failures', len(jobs) - len(rows))


if __name__ == '__main__':
    main()
