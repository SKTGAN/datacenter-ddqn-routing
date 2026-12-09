"""Collect every number the report and slides quote into one digest.json (single source of truth).

python digest.py --root ~/Desktop/paper2/netlab_ddqn --cf cf/cf_dataset_rule.json --sel analysis_sel/summary.json \
                 --budget analysis_budget/budget.json --chosen cs_bc_t0.0 --out digest.json
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

NAMES = dict(ecmp='ECMP', prolet='ProLet（4 μs）', legacy_rule='旧版规则', rule='预测规则（教师）', rule_t0p5='预测规则（调参）',
             rule_full='预测规则（全菜单）', bc_only='BC 模仿', ddqn_scratch='DDQN（从零训练）', ddqn_bc='DDQN（BC 初始化）',
             cfq='CF-Q（本文）')


def cf_stats(cf):
    recs = cf['records']
    adv, rule_vs_keep, best_alt = [], [], []
    labels = 0
    for r in recs:
        lab = {json.dumps(c['action']): c['advantage_ms'] for c in r['candidates'] if c['advantage_ms'] is not None}
        base = json.dumps(r['base_action'])
        labels += sum(1 for k in lab if k != base)
        adv += [abs(v) for k, v in lab.items() if k != base]
        if r['base_action'] is not None and 'null' in lab:
            rule_vs_keep.append(-lab['null'])
        others = [v for k, v in lab.items() if k != base]
        if others:
            best_alt.append(max(others))
    adv, rvk, ba = map(np.asarray, (adv, rule_vs_keep, best_alt))
    return dict(cf_records=len(recs), cf_labels=int(labels), cf_traces=len({r['seed'] for r in recs}),
                adv_median=float(np.median(adv)), adv_mean=float(adv.mean()), adv_p90=float(np.percentile(adv, 90)),
                adv_zero_frac=float((adv < 1e-3).mean()), adv_median_nonzero=float(np.median(adv[adv >= 1e-3])),
                rule_moves_audited=int(len(rvk)), rule_move_harmful_frac=float((rvk < -1e-3).mean()),
                rule_move_helpful_frac=float((rvk > 1e-3).mean()), rule_move_mean_gain_ms=float(rvk.mean()),
                better_alt_frac=float((ba > 1e-3).mean()), better_alt_mean_ms=float(ba[ba > 1e-3].mean()))


def count_episodes(root):
    n = 0
    for sub in ('eval', 'eval_sel', 'eval_budget', 'eval_final', 'cf', 'noise', 'runs', 'demo'):
        d = root / sub
        if d.exists():
            n += sum(1 for _ in d.rglob('summary.json'))   # one summary.json per simulated episode
    return n


def latency(model_path, n=2000):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ns3_rich_policy import RichPolicy
    pol = RichPolicy(json.loads(Path(model_path).read_text()))
    rng = np.random.default_rng(0)
    menu = {i: rng.normal(size=56).tolist() for i in range(33)}   # KEEP + 32 candidates, the largest menu
    pol.scores(menu)
    t = time.perf_counter()
    for _ in range(n):
        pol.scores(menu)
    return (time.perf_counter() - t) / n * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--cf', type=Path, required=True)
    p.add_argument('--sel', type=Path, help='val summary of the selection grid')
    p.add_argument('--budget', type=Path)
    p.add_argument('--chosen', required=True)
    p.add_argument('--model', type=Path, help='one final CF-Q model for the latency probe')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    root = a.root
    S = json.loads((root / 'analysis/summary.json').read_text())
    noise = json.loads((root / 'noise/noise_probe.json').read_text())
    stds = [np.std(v['cct'], ddof=1) for v in noise['per_trace'].values()]
    D = dict(names=NAMES, n_test=S['test']['n_traces'], n_ood=S['ood']['n_traces'],
             test=S['test']['methods'], ood=S['ood']['methods'], val=S.get('val', {}).get('methods'),
             noise_std=float(np.mean(stds)), noise_traces=len(stds),
             noise_runs=int(sum(len(v['cct']) for v in noise['per_trace'].values())),
             total_episodes=count_episodes(root), chosen=a.chosen)
    D.update(cf_stats(json.loads((root / a.cf).read_text())))
    D['cf_branches'] = D['cf_labels']
    if a.sel:
        D['selection'] = json.loads(a.sel.read_text())
    if a.budget:
        D['budget'] = json.loads(a.budget.read_text())
    if a.model:
        try:
            D['latency_ms'] = latency(a.model)
        except Exception as exc:  # report, never invent
            D['latency_error'] = repr(exc)
    a.out.write_text(json.dumps(D, indent=1, ensure_ascii=False))
    print({k: v for k, v in D.items() if not isinstance(v, dict)})


if __name__ == '__main__':
    main()
