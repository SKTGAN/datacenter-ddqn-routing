"""Paired statistical analysis of v2 evaluation results (test / ood / val).

Unit of analysis = physical traffic trace (paired across methods). Learned families
(3 training seeds) are first averaged per trace; seed-to-seed spread is reported
separately as the std of the 3 per-seed split means.
  * mean capped CCT (ms), paired difference vs ECMP and vs the predictive rule
  * 95% CI by 10,000-sample paired bootstrap over traces; Wilcoxon signed-rank p
  * win / tie / loss counts vs the rule (tie = |diff| < 1 us)
  * unfinished coflows, short-flow p99 FCT, route changes applied
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ORDER = ['ecmp', 'prolet', 'legacy_rule', 'rule', 'rule_t0p5', 'rule_full', 'bc_only', 'ddqn_scratch',
         'ddqn_bc', 'cfq', 'cfq_pi2']
LABEL = dict(ecmp='ECMP', prolet='ProLet (4 us)', legacy_rule='Legacy rule', rule='Predictive rule (teacher)',
             rule_t0p5='Predictive rule, tuned', rule_full='Predictive rule, full menu', bc_only='BC-only',
             ddqn_scratch='DDQN (scratch)', ddqn_bc='DDQN (BC init)', cfq='CF-Q (ours)', cfq_pi2='CF-Q, 2nd PI round')


def family(method):
    return method.rsplit('_s', 1)[0] if method.rsplit('_s', 1)[-1].isdigit() else method


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    by = defaultdict(dict)
    for r in rows:
        by[r['method']][r['seed']] = r
    return by


def boot_ci(d, rng, n=10000):
    d = np.asarray(d)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyze(path, rng):
    by = load(path)
    fams = defaultdict(list)
    for m in by:
        fams[family(m)].append(m)
    common = set.intersection(*(set(v) for v in by.values()))
    seeds = sorted(common)
    out = dict(n_traces=len(seeds), methods={})
    def per_trace(f, key='capped_mean_cct_ms'):
        vals = [[by[m][s][key] for s in seeds] for m in fams[f]]
        return np.mean(np.asarray(vals, dtype=float), axis=0)
    base = dict(ecmp=per_trace('ecmp'), rule=per_trace('rule')) if 'rule' in fams else dict(ecmp=per_trace('ecmp'))
    if 'legacy_rule' in fams:
        base['legacy_rule'] = per_trace('legacy_rule')
    cond = [by['ecmp'][s]['condition'] for s in seeds]
    for f in [f for f in ORDER if f in fams] + sorted(set(fams) - set(ORDER)):
        x = per_trace(f)
        rec = dict(label=LABEL.get(f, f), members=sorted(fams[f]), mean_cct_ms=float(x.mean()))
        if len(fams[f]) > 1:
            seed_means = [np.mean([by[m][s]['capped_mean_cct_ms'] for s in seeds]) for m in sorted(fams[f])]
            rec['seed_means'] = [float(v) for v in seed_means]
            rec['seed_std'] = float(np.std(seed_means, ddof=1))
        for bname, b in base.items():
            d = b - x  # positive = method better (lower CCT)
            rec[f'gain_vs_{bname}_ms'] = float(d.mean())
            rec[f'gain_vs_{bname}_pct'] = float((d / b).mean() * 100)
            rec[f'gain_vs_{bname}_ci95'] = boot_ci(d, rng)
            nz = d[np.abs(d) > 1e-3]
            rec[f'wilcoxon_p_vs_{bname}'] = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
            rec[f'win_tie_loss_vs_{bname}'] = [int((d > 1e-3).sum()), int((np.abs(d) <= 1e-3).sum()), int((d < -1e-3).sum())]
        for key in ['unfinished_coflows', 'applied', 'short_p99_fct_us', 'p99_fct_us', 'pfc_event_records']:
            vals = [by[m][s].get(key) for m in fams[f] for s in seeds]
            vals = [v for v in vals if v is not None]
            rec[key] = float(np.mean(vals)) if vals else None
        u = sum(by[m][s]['unfinished_coflows'] for m in fams[f] for s in seeds) / len(fams[f])
        rec['unfinished_coflows_total'] = int(u) if u == int(u) else round(u, 1)
        per_cond = defaultdict(list)
        for c, v, e in zip(cond, x, base['ecmp']):
            per_cond[c].append((v, e))
        rec['per_condition'] = {c: dict(mean_cct_ms=float(np.mean([v for v, _ in vs])),
                                         gain_vs_ecmp_pct=float(np.mean([(e - v) / e for v, e in vs]) * 100))
                                for c, vs in per_cond.items()}
        out['methods'][f] = rec
    return out


def table(res, split):
    lines = [f'### {split}: {res["n_traces"]} paired traces', '',
             '| Method | Mean CCT (ms) | vs ECMP | vs rule (ms, 95% CI) | Wilcoxon p | W/T/L vs rule | Moves | Short-flow p99 FCT (us) | Unfinished |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for f, r in res['methods'].items():
        sd = f' ± {r["seed_std"]:.3f}' if 'seed_std' in r else ''
        vr = (f'{r["gain_vs_rule_ms"]:+.3f} [{r["gain_vs_rule_ci95"][0]:+.3f}, {r["gain_vs_rule_ci95"][1]:+.3f}]'
              if 'gain_vs_rule_ms' in r else '-')
        p = r.get('wilcoxon_p_vs_rule')
        wtl = '/'.join(map(str, r['win_tie_loss_vs_rule'])) if 'win_tie_loss_vs_rule' in r else '-'
        lines.append(f'| {r["label"]} | {r["mean_cct_ms"]:.3f}{sd} | {r["gain_vs_ecmp_pct"]:+.2f}% | {vr} | '
                     f'{"-" if p is None else f"{p:.2g}"} | {wtl} | {r["applied"]:.1f} | '
                     f'{r["short_p99_fct_us"]:.0f} | {r["unfinished_coflows_total"]} |')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261209)
    allres, md = {}, []
    for split in ['val', 'test', 'ood']:
        f = a.eval / f'results_{split}.jsonl'
        if f.exists():
            allres[split] = analyze(f, rng)
            md.append(table(allres[split], split))
    (a.out / 'summary.json').write_text(json.dumps(allres, indent=1))
    (a.out / 'tables.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
