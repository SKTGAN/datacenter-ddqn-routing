"""Map a coflow benchmark workload to the ProLet author simulator's flow format."""

import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from coflow_benchmark import LEAVES, STEP_MS, workload


def leaf_hosts(path):
    with path.open(encoding='utf-8') as handle:
        nodes, switches, edges = map(int, handle.readline().split())
        switch_ids = set(map(int, handle.readline().split()))
        hosts = defaultdict(list)
        seen = set()
        if len(switch_ids) != switches or not switch_ids <= set(range(nodes)):
            raise ValueError('Invalid switch IDs')
        for _ in range(edges):
            a, b = map(int, handle.readline().split()[:2])
            if not (0 <= a < nodes and 0 <= b < nodes and a != b):
                raise ValueError('Invalid topology link')
            if (a in switch_ids) == (b in switch_ids):
                continue
            switch, host = (a, b) if a in switch_ids else (b, a)
            if host in seen:
                raise ValueError('Expected singly-homed hosts')
            seen.add(host)
            hosts[switch].append(host)
    if len(hosts) != LEAVES or len(seen) != nodes - switches:
        raise ValueError(f'Expected {LEAVES} populated leaves and all hosts attached')
    return [(switch, sorted(attached)) for switch, attached in sorted(hosts.items())]


def export(topology, seed, scale, size_scale=Decimal('1')):
    mapping = leaf_hosts(topology)
    flows, _ = workload(seed)
    rows = []
    for flow in sorted(flows, key=lambda f: (f.arrival, f.fid)):
        def endpoint(leaf):
            ids = mapping[leaf][1]
            key = f'{seed}:{leaf}:{"group" if flow.group is not None else "flow"}:{flow.group if flow.group is not None else flow.fid}'
            index = int.from_bytes(hashlib.blake2s(key.encode(), digest_size=4).digest(), 'big')
            return ids[index % len(ids)]

        seconds = Decimal('2') + Decimal(flow.arrival * STEP_MS) / 1000 * scale
        size = max(1, round(Decimal(str(flow.size)) * 1_000_000 * size_scale))
        rows.append({'fid': flow.fid, 'coflow': flow.group, 'src': endpoint(flow.source),
                     'dst': endpoint(flow.dest), 'priority': 3, 'bytes': size,
                     'start_s': f'{seconds:.9f}'})
    text = str(len(rows)) + '\n' + ''.join('{src} {dst} {priority} {bytes} {start_s}\n'.format(**r) for r in rows)
    meta = {'seed': seed, 'time_scale': str(scale), 'size_scale': str(size_scale), 'topology': topology.name,
            'trace_sha256': hashlib.sha256(text.encode()).hexdigest(), 'flows': rows,
            'note': 'Collective-like synthetic traffic; this exports arrivals, not failures, rates or routing decisions.'}
    return text, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topology', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--time-scale', type=Decimal, default=Decimal('0.1'),
                        help='multiply interarrival times, default 0.1 for nominal 10G -> 100G')
    parser.add_argument('--size-scale', type=Decimal, default=Decimal('1'),
                        help='multiply payload sizes; change time scale proportionally for small smoke tests')
    args = parser.parse_args()
    if any(not x.is_finite() or x <= 0 for x in (args.time_scale, args.size_scale)):
        parser.error('scales must be positive and finite')
    trace, meta = export(args.topology, args.seed, args.time_scale, args.size_scale)
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    args.trace.write_bytes(trace.encode('ascii'))
    manifest = args.trace.with_suffix(args.trace.suffix + '.json')
    manifest.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {len(meta["flows"])} flows, manifest {manifest}')


if __name__ == '__main__':
    main()
