"""Counterfactual one-step branch rollouts (policy evaluation of a base policy).

For each training trace:
  1. run the base policy (predictive rule, or a learned continuation model) and keep
     its decision log;
  2. pick up to P branch points: every decision where the base policy moved a flow,
     topped up with uniformly sampled KEEP decisions whose menu contains moves;
  3. at each point re-run the identical trace forcing one alternative action, then
     let the base policy continue. Alternatives: KEEP (if the base moved), the
     best-ranked other move by projected gain, and one uniformly random move.

Label: A(s,a) = CCT_base - CCT_branch in ms of capped mean CCT (positive = better
than the base action). Because the simulator is deterministic (check_determinism.py)
this is the exact one-step advantage of `a` over the base action under base
continuation, for that trace, i.e. Q^pi(s,a) - Q^pi(s,pi(s)).

Training traces are the v1 RL training seeds 9000-9239 (cases i%8): no overlap with
val/test/OOD seeds.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import time

from v2lib import TRAIN_CASES, TEACHER, run_episode, load_decisions, menu_decisions, write_json

RULE_FEATURE = 52


def choose_branches(menus, points, rng):
    moved = [k for k, r in enumerate(menus) if r['choice'] is not None]
    keeps = [k for k, r in enumerate(menus) if r['choice'] is None and len(r['candidates']) > 1]
    rng.shuffle(keeps)
    chosen = sorted((moved[:points] + keeps)[:points]) if len(moved) < points else sorted(rng.sample(moved, points))
    plan = []
    for k in chosen:
        r = menus[k]
        base = r['choice']
        cands = [c for c in r['candidates']]
        moves = [c for c in cands if c['action'] is not None and c['action'] != base]
        alts = []
        if base is not None:
            alts.append(None)
        if moves:
            best = max(moves, key=lambda c: c['features'][RULE_FEATURE])
            alts.append(best['action'])
            rest = [c['action'] for c in moves if c['action'] != best['action']]
            if rest:
                alts.append(rng.choice(rest))
        # de-duplicate, keep order
        seen, uniq = set(), []
        for a in alts:
            key = json.dumps(a)
            if key not in seen:
                seen.add(key)
                uniq.append(a)
        plan.append(dict(k=k, base=base, alternatives=uniq))
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', default='9000:9240')
    p.add_argument('--points', type=int, default=8)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--continuation-model', type=Path, help='base policy model (default: predictive rule)')
    p.add_argument('--tag', default='rule')
    a = p.parse_args()
    lo, hi = map(int, a.seeds.split(':'))
    seeds = list(range(lo, hi))
    root = a.out / a.tag
    cm = a.continuation_model

    def base_job(i, seed):
        cond = TRAIN_CASES[(seed - 9000) % 8]
        folder = root / f'{cond["name"]}_s{seed}' / 'base'
        res = run_episode(folder, cond, seed, 'rich_rule', rule=TEACHER, keep='decisions',
                          branch={} if cm else None, continuation_model=cm)
        return seed, cond, folder, res

    def branch_job(seed, cond, k, action):
        tag = 'keep' if action is None else f'{action[0]}_{action[1]}'
        folder = root / f'{cond["name"]}_s{seed}' / f'k{k:03d}_{tag}'
        return run_episode(folder, cond, seed, 'rich_rule', rule=TEACHER, branch={str(k): action},
                           continuation_model=cm, keep='none')

    started = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        bases = [f.result() for f in as_completed([pool.submit(base_job, i, s) for i, s in enumerate(seeds)])]
        print(f'bases done {len(bases)} in {(time.time()-started)/60:.1f} min', flush=True)
        futs = {}
        plans = {}
        for seed, cond, folder, res in bases:
            menus = menu_decisions(load_decisions(folder, 'rich_rule'))
            plan = choose_branches(menus, a.points, random.Random(seed * 7919))
            plans[seed] = (cond, folder, res, menus, plan)
            for item in plan:
                for alt in item['alternatives']:
                    futs[pool.submit(branch_job, seed, cond, item['k'], alt)] = (seed, item['k'], alt)
        total = len(futs)
        results = {}
        for n, fut in enumerate(as_completed(futs), 1):
            seed, k, alt = futs[fut]
            try:
                results[(seed, k, json.dumps(alt))] = fut.result()
            except Exception as exc:
                print('FAILED', seed, k, alt, exc, flush=True)
            if n % 100 == 0 or n == total:
                el = time.time() - started
                print(f'branches {n}/{total} {el/60:.1f} min', flush=True)
    dataset = []
    for seed, (cond, folder, res, menus, plan) in sorted(plans.items()):
        for item in plan:
            r = menus[item['k']]
            labels = {json.dumps(item['base']): 0.}
            for alt in item['alternatives']:
                br = results.get((seed, item['k'], json.dumps(alt)))
                if br is None:
                    continue
                assert br['forced'] and br['forced'][0]['index'] == item['k'], 'branch not applied at intended point'
                labels[json.dumps(alt)] = res['capped_mean_cct_ms'] - br['capped_mean_cct_ms']
            dataset.append(dict(seed=seed, condition=cond['name'], k=item['k'], time_ns=r['time_ns'],
                                base_action=item['base'], base_cct=res['capped_mean_cct_ms'],
                                candidates=[dict(action=c['action'], features=c['features'],
                                                 advantage_ms=labels.get(json.dumps(c['action'])))
                                            for c in r['candidates']]))
    write_json(a.out / f'cf_dataset_{a.tag}.json', dict(
        base_policy=str(cm) if cm else 'predictive rule (threshold 0, cap32)', seeds=[lo, hi], points=a.points,
        branch_episodes=len(results), base_episodes=len(bases), records=dataset))
    print('dataset records', len(dataset), 'labeled actions',
          sum(c['advantage_ms'] is not None for d in dataset for c in d['candidates']))


if __name__ == '__main__':
    main()
