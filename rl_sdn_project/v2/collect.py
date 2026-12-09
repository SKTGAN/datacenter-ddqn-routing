"""Collect finished episode results (eval/<split>/<method>/<case>_s<seed>/result.json) into results_<split>.jsonl."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--eval', type=Path, required=True)
p.add_argument('--require-complete', action='store_true', help='keep only methods with every trace of the split')
a = p.parse_args()
for split_dir in sorted(d for d in a.eval.iterdir() if d.is_dir()):
    rows = []
    for f in split_dir.glob('*/*/result.json'):
        r = json.loads(f.read_text())
        r['method'] = f.parent.parent.name
        rows.append(r)
    by = {}
    for r in rows:
        by.setdefault(r['method'], []).append(r)
    n = max((len(v) for v in by.values()), default=0)
    keep = [r for m, v in by.items() if not a.require_complete or len(v) == n for r in v]
    out = a.eval / f'results_{split_dir.name}.jsonl'
    out.write_text(''.join(json.dumps(r) + '\n' for r in sorted(keep, key=lambda r: (r['method'], r['seed']))))
    print(split_dir.name, {m: len(v) for m, v in sorted(by.items())})
