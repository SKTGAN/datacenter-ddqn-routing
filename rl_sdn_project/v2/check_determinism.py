"""Gate for the counterfactual method: the scripted controller must reproduce the rule.

1. rich_rule (frozen controller)            -> FCT hash A
2. ScriptController, empty branch           -> must equal A
3. branch at decision k forcing the rule's own choice -> must equal A
4. same, run twice in parallel              -> must be identical (run-to-run determinism)
5. branch at k with a different action      -> reported (expected to differ)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from v2lib import TRAIN_CASES, TEACHER, run_episode, load_decisions, menu_decisions, write_json

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seeds', default='7793,7794')
a = p.parse_args()
report = []
for i, seed in enumerate(map(int, a.seeds.split(','))):
    cond = TRAIN_CASES[(i * 5) % 8]
    base_dir = a.out / f'base_{cond["name"]}_{seed}'
    base = run_episode(base_dir, cond, seed, 'rich_rule', rule=TEACHER, keep='decisions')
    menus = menu_decisions(load_decisions(base_dir, 'rich_rule'))
    moves = [k for k, r in enumerate(menus) if r['choice'] is not None]
    k = moves[len(moves) // 2] if moves else len(menus) // 2
    own = menus[k]['choice']
    alt = next(c['action'] for c in menus[k]['candidates'] if c['action'] != own)
    jobs = dict(empty=dict(branch={}), own=dict(branch={str(k): own}), own_again=dict(branch={str(k): own}),
                alt=dict(branch={str(k): alt}))
    with ThreadPoolExecutor(4) as pool:
        futs = {n: pool.submit(run_episode, a.out / f'{n}_{cond["name"]}_{seed}', cond, seed, 'rich_rule',
                               rule=TEACHER, **kw) for n, kw in jobs.items()}
        res = {n: f.result() for n, f in futs.items()}
    row = dict(seed=seed, condition=cond['name'], menus=len(menus), rule_moves=len(moves), branch_k=k,
               base_cct=base['capped_mean_cct_ms'], base_fct=base['fct_sha256'],
               **{f'{n}_cct': r['capped_mean_cct_ms'] for n, r in res.items()},
               **{f'{n}_equal_base': r['fct_sha256'] == base['fct_sha256'] for n, r in res.items()},
               forced=[r.get('forced') for r in res.values()])
    report.append(row)
    print(json.dumps(row), flush=True)
ok = all(r['empty_equal_base'] and r['own_equal_base'] and r['own_again_equal_base'] for r in report)
write_json(a.out / 'determinism_report.json', dict(passed=ok, rows=report))
print('PASSED' if ok else 'FAILED')
