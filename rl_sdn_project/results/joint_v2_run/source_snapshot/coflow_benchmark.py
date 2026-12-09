"""Seeded 8-leaf, 8-spine fluid benchmark. No third-party dependencies."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

LEAVES = SPINES = 8
STEP_MS = 10
CAPACITY = 12.5  # MB per step; nominal 10 Gb/s directional link
MAX_TICKS = 500


@dataclass(frozen=True)
class Flow:
    fid: int
    arrival: int
    source: int
    dest: int
    size: float
    group: int | None


def workload(seed):
    rng = random.Random(seed)
    flows = []

    def add(tick, source, dest, size, group=None):
        flows.append(Flow(len(flows), tick, source, dest, size, group))

    for group in range(16):
        # Multiple jobs may reach their synchronization points together.
        tick = (group // 4) * 20 + rng.randrange(3)
        workers = rng.sample(range(LEAVES), 4)
        for source in workers:
            for dest in workers:
                if source != dest:
                    add(tick, source, dest, rng.uniform(40, 130), group)
    for _ in range(250):
        source, dest = rng.sample(range(LEAVES), 2)
        add(rng.randrange(100), source, dest, rng.uniform(0.5, 8))
    for _ in range(20):
        source, dest = rng.sample(range(LEAVES), 2)
        add(rng.randrange(80), source, dest, rng.uniform(80, 180))
    leaf, spine = rng.randrange(LEAVES), rng.randrange(SPINES)
    return flows, (leaf, spine)


def capacities(tick, fault, scenario):
    cap = {(direction, leaf, spine): CAPACITY for direction in range(2)
           for leaf in range(LEAVES) for spine in range(SPINES)}
    leaf, spine = fault
    if scenario == 'fault' and 24 <= tick < 54:
        for direction in range(2):
            cap[direction, leaf, spine] = 0
    if scenario == 'fault' and 32 <= tick < 70:
        for direction in range(2):
            cap[direction, (leaf + 1) % LEAVES, (spine + 1) % SPINES] *= 0.25
    return cap


def links(flow, spine):
    return (0, flow.source, spine), (1, flow.dest, spine)


def path_features(flow, remaining, spine, cap, backlog):
    a, b = links(flow, spine)
    if min(cap[a], cap[b]) <= 0:
        return None
    # Remaining MB competing on both directed links, in units of service time.
    return ((backlog[a] + remaining) / cap[a], (backlog[b] + remaining) / cap[b])


def choose(flow, remaining, cap, backlog, policy, callback=None):
    features = {p: f for p in range(SPINES)
                if (f := path_features(flow, remaining, p, cap, backlog)) is not None}
    if not features:
        return None
    if callback:
        path = callback(flow, remaining, features)
        if path not in features:
            raise ValueError('selector picked unavailable path')
        return path
    if policy == 'ecmp':
        key = f'{flow.source}:{flow.dest}:{flow.fid}'.encode()
        return sorted(features)[int.from_bytes(hashlib.blake2s(key, digest_size=4).digest())
                                % len(features)]
    return min(features, key=lambda p: (max(features[p]), sum(features[p]), p))


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1] if values else None


def simulate(flows, fault, scenario, policy, callback=None):
    arrivals, groups = defaultdict(list), defaultdict(list)
    for flow in flows:
        arrivals[flow.arrival].append(flow)
        if flow.group is not None:
            groups[flow.group].append(flow)
    active, complete = {}, {}
    repairs = 0
    for tick in range(MAX_TICKS):
        cap = capacities(tick, fault, scenario)
        backlog = defaultdict(float)
        pending = [(flow, flow.size, False) for flow in arrivals[tick]]
        for fid, (flow, left, path) in list(active.items()):
            if path is None or not all(cap[l] > 0 for l in links(flow, path)):
                pending.append((flow, left, path is not None))
                del active[fid]
            else:
                for link in links(flow, path):
                    backlog[link] += left
        for flow, left, repair in sorted(pending, key=lambda item: (-item[1], item[0].fid)):
            path = choose(flow, left, cap, backlog, policy, callback)
            active[flow.fid] = (flow, left, path)
            if path is not None:
                repairs += repair
                for link in links(flow, path):
                    backlog[link] += left
        count = defaultdict(int)
        for flow, _, path in active.values():
            if path is not None:
                for link in links(flow, path):
                    count[link] += 1
        for fid, (flow, left, path) in list(active.items()):
            if path is None:
                continue
            amount = min(left, *(cap[l] / count[l] for l in links(flow, path)))
            if left - amount < 1e-9:
                complete[fid] = tick + 1
                del active[fid]
            else:
                active[fid] = (flow, left - amount, path)
        if not active and tick >= max(flow.arrival for flow in flows):
            break
    fct = [(complete[f.fid] - f.arrival) * STEP_MS for f in flows if f.fid in complete]
    cct = [(max(complete[f.fid] for f in group) - min(f.arrival for f in group)) * STEP_MS
           for group in groups.values() if all(f.fid in complete for f in group)]
    return {'p95_fct_ms': percentile(fct, .95), 'p95_cct_ms': percentile(cct, .95),
            'mean_cct_ms': statistics.mean(cct) if cct else None,
            'unfinished_flows': len(flows) - len(fct),
            'unfinished_coflows': len(groups) - len(cct), 'fault_repairs': repairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'coflow_benchmark.json')
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error('--seeds must be positive')
    rows = []
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        flows, fault = workload(seed)
        for scenario in ('normal', 'fault'):
            for policy in ('ecmp', 'greedy'):
                rows.append(dict(seed=seed, scenario=scenario, policy=policy,
                                 **simulate(flows, fault, scenario, policy)))
    summary = {}
    for scenario in ('normal', 'fault'):
        summary[scenario] = {}
        for policy in ('ecmp', 'greedy'):
            subset = [r for r in rows if r['scenario'] == scenario and r['policy'] == policy]
            summary[scenario][policy] = {
                key: round(statistics.mean(values), 3) if values else None
                for key in ('p95_fct_ms', 'p95_cct_ms', 'mean_cct_ms', 'unfinished_flows',
                            'unfinished_coflows', 'fault_repairs')
                if (values := [row[key] for row in subset if row[key] is not None]) or subset}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'runs': rows, 'mean_across_seeds': summary}, indent=2) + '\n',
                           encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
