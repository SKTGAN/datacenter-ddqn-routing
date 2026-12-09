"""Rank CF-Q configurations on the validation split (paired with the rule baseline run on the same traces).

python select_report.py --base eval/results_val.jsonl --sel eval_sel/results_val.jsonl --prefix cfqsel_ --out sel.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

LOSS = dict(huber='Huber 回归', cs='代价敏感分类')
INIT = dict(rand='随机', bc='BC 网络')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--sel', type=Path, required=True)
    p.add_argument('--prefix', default='cfqsel_')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rule = {}
    for l in a.base.read_text().splitlines():
        r = json.loads(l)
        if r['method'] == 'rule':
            rule[r['seed']] = r
    fam = defaultdict(lambda: defaultdict(dict))
    for l in a.sel.read_text().splitlines():
        r = json.loads(l)
        if not r['method'].startswith(a.prefix):
            continue
        cfg, s = r['method'][len(a.prefix):].rsplit('_s', 1)
        fam[cfg][int(s)][r['seed']] = r
    rng = np.random.default_rng(1)
    res = []
    for cfg, seeds in fam.items():
        traces = sorted(set.intersection(*(set(v) for v in seeds.values())) & set(rule))
        per_seed = {s: np.array([rule[t]['capped_mean_cct_ms'] - v[t]['capped_mean_cct_ms'] for t in traces]) for s, v in seeds.items()}
        d = np.mean(list(per_seed.values()), axis=0)
        boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
        res.append(dict(config=cfg, n_traces=len(traces), n_seeds=len(seeds), gain_ms=float(d.mean()),
                        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                        seed_gains=[float(v.mean()) for v in per_seed.values()],
                        seed_std=float(np.std([v.mean() for v in per_seed.values()], ddof=1)) if len(seeds) > 1 else 0.,
                        moves=float(np.mean([v[t]['applied'] for v in seeds.values() for t in traces]))))
    res.sort(key=lambda r: -r['gain_ms'])
    rows = []
    for r in res:
        loss, init, tau = r['config'].split('_')
        rows.append([r['config'], LOSS.get(loss, loss), INIT.get(init, init), tau[1:], f'{r["gain_ms"]:+.3f}',
                     f'{r["seed_std"]:.3f}', f'{r["moves"]:.1f}'])
    out = dict(results=res, rows=rows, best=res[0]['config'] if res else None)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for r in res:
        print(f'{r["config"]:18s} n={r["n_traces"]} seeds={r["n_seeds"]} gain {r["gain_ms"]:+.3f} '
              f'CI [{r["ci95"][0]:+.3f},{r["ci95"][1]:+.3f}] seeds {[round(x, 3) for x in r["seed_gains"]]} moves {r["moves"]:.1f}')


if __name__ == '__main__':
    main()
