"""Decision explanation for the slides: on held-out (dev) CF records, compare the rule's pick, CF-Q's pick
and the exact counterfactual outcome; pick one illustrative record and report how representative it is.

python explain.py --data cf/cf_dataset_rule.json --model models/cfq_..._s7.json --out explain.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ns3_rich_policy import RichPolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    payload = json.loads(a.model.read_text())
    dev = set(payload['metadata']['dev_traces'])
    pol = RichPolicy(payload)
    recs = [r for r in json.loads(a.data.read_text())['records'] if r['seed'] in dev]
    tally = dict(better=0, same=0, worse=0)
    gains, examples = [], []
    for r in recs:
        cands = [c for c in r['candidates'] if c['advantage_ms'] is not None]
        if len(cands) < 2:
            continue
        keep = next((c for c in cands if c['action'] is None), None)
        if keep is None:
            continue
        s = pol.scores({i: c['features'] for i, c in enumerate(cands)})
        q = {i: s[i] - s[cands.index(keep)] for i in range(len(cands))}
        rule = {i: c['features'][52] for i, c in enumerate(cands)}
        pick_q = max(q, key=lambda i: (q[i], cands[i]['action'] is None))
        pick_r = max(rule, key=lambda i: (rule[i], cands[i]['action'] is None))
        adv = {i: c['advantage_ms'] - keep['advantage_ms'] for i, c in enumerate(cands)}   # vs KEEP, ms
        g = adv[pick_q] - adv[pick_r]
        gains.append(g)
        tally['better' if g > 1e-3 else 'worse' if g < -1e-3 else 'same'] += 1
        if g > .15 and r['base_action'] is not None:
            examples.append((g, r, cands, q, rule, adv, pick_q, pick_r))
    out = dict(dev_records=len(gains), tally=tally, mean_gain_ms=float(np.mean(gains)))
    if examples:
        examples.sort(key=lambda e: -e[0])
        g, r, cands, q, rule, adv, pick_q, pick_r = examples[len(examples) // 2]   # a median example, not the best
        rows = []
        for i, c in enumerate(cands):
            name = '保持（KEEP）' if c['action'] is None else f'流 {c["action"][0]} 改走上行端口 {c["action"][1]}'
            tag = ('  ← 规则' if i == pick_r else '') + ('  ← CF-Q' if i == pick_q else '')
            rows.append([name + tag, f'{rule[i]:+.2f}', f'{q[i]:+.2f}', f'{adv[i]:+.2f}'])
        out['example'] = dict(seed=r['seed'], condition=r['condition'], time_ms=r['time_ns'] / 1e6 - 2000.,  # traffic starts at t = 2 s simulated
                               gain_ms=g, rows=rows)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
