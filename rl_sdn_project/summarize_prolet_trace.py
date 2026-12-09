"""Join ProLet FCT output to a coflow trace manifest without hiding unfinished flows."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from math import ceil
from pathlib import Path


def summarize(manifest, output):
    expected = defaultdict(list)
    groups = defaultdict(list)
    starts = {}
    for f in manifest['flows']:
        start = int(Decimal(f['start_s']) * 1_000_000_000)
        starts[f['fid']] = start
        expected[f['src'], f['dst'], f['bytes']].append((start, f['fid']))
        if f['coflow'] is not None:
            groups[f['coflow']].append(f['fid'])
    complete = {}
    fct = []
    for line in output.splitlines():
        if not line.strip():
            continue
        src, dst, _, _, size, start, duration, _ = map(int, line.split())
        matches = [(when, fid) for when, fid in expected[src, dst, size]
                   if abs(when - start) <= 2 and fid not in complete]
        if len(matches) != 1 or duration < 0:
            raise ValueError(f'Unmatched or ambiguous FCT row: {line}')
        _, fid = matches[0]
        complete[fid] = start + duration
        fct.append(duration / 1e6)
    cct = [(max(complete[fid] for fid in group) - min(starts[fid] for fid in group)) / 1e6
           for group in groups.values() if all(fid in complete for fid in group)]

    def p95(values):
        return sorted(values)[ceil(.95 * len(values)) - 1] if values else None

    return {'trace_sha256': manifest['trace_sha256'], 'completed_p95_fct_ms': p95(fct),
            'completed_p95_cct_ms': p95(cct), 'completed_flows': len(fct),
            'unfinished_flows': len(starts) - len(fct), 'completed_coflows': len(cct),
            'unfinished_coflows': len(groups) - len(cct)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('fct', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.manifest.read_text(encoding='utf-8')),
                               args.fct.read_text(encoding='utf-8')), indent=2))
