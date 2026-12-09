"""Active rerouting on the 8x8 fluid fabric with delayed observations."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean

from coflow_benchmark import CAPACITY, MAX_TICKS, SPINES, STEP_MS, capacities, links, percentile, workload


def scenario_capacity(tick, fault, scenario):
    cap = capacities(tick, fault, 'fault' if scenario == 'mixed' else 'normal')
    leaf, spine = fault
    # Repeated short dips are visible later than the physical disturbance.
    if scenario in ('transient', 'mixed') and tick in (9, 10, 19, 20, 43, 44, 63, 64):
        for direction in range(2):
            cap[direction, (leaf + 2) % 8, (spine + 2) % SPINES] *= .30
    # Persistent soft hotspots on overlapping rack-facing bottlenecks.
    if scenario in ('persistent', 'mixed') and 18 <= tick < 64:
        for direction in range(2):
            for offset in (0, 1):
                key = direction, (leaf + offset + 3) % 8, (spine + offset + 3) % SPINES
                cap[key] *= .35
    return cap


def extended_workload(seed):
    # Three independent workload blocks with disjoint IDs and synchronized arrivals.
    result = []
    for block in range(3):
        rows, fault = workload(seed * 3 + block)
        result.extend(replace(f, fid=f.fid + 1000 * block, arrival=f.arrival + 100 * block,
                              group=None if f.group is None else f.group + 16 * block) for f in rows)
    return result, fault


def physical_cap(tick, fault, scenario):
    return scenario_capacity(tick % 100, fault, scenario) if tick < 300 else capacities(tick, fault, 'normal')


def simulate(seed, scenario, policy, selector=None, delay=2, budget=24, cooldown=3,
             active_agent=None, epsilon=None):
    flows, fault = extended_workload(seed)
    arrivals, groups = defaultdict(list), defaultdict(list)
    for f in flows:
        arrivals[f.arrival].append(f)
        if f.group is not None:
            groups[f.group].append(f)
    active, complete, last_move = {}, {}, {}
    group_admitted = defaultdict(int)
    admitted_ids = set()
    history, cap_history = [], []
    voluntary = repairs = 0
    records = []
    for tick in range(MAX_TICKS + 300):
        cap = physical_cap(tick, fault, scenario)
        backlog = defaultdict(float)
        for f, left, p in active.values():
            if p is not None:
                for edge in links(f, p):
                    backlog[edge] += left
        history.append(backlog)
        cap_history.append(cap)
        index = max(0, tick - delay)
        observed, prior = history[index], history[max(0, index - 1)]
        observed_cap = cap_history[index]
        est = {e: max(0, observed.get(e, 0) + .5 * (observed.get(e, 0) - prior.get(e, 0))) for e in cap}

        def features(f, left, previous):
            options = {}
            for p in range(SPINES):
                edges = links(f, p)
                # Link-up/down is out-of-band safety information available to everyone.
                if all(cap[e] > 0 for e in edges):
                    options[p] = tuple((max(0, est[e] - (left if p == previous else 0)) + left)
                                       / max(CAPACITY * .05, observed_cap[e]) for e in edges)
            return options

        def apply(f, left, old, new):
            active[f.fid] = f, left, new
            if f.group is not None and new is not None and f.fid not in admitted_ids:
                admitted_ids.add(f.fid)
                group_admitted[f.group] += 1
            if new != old:
                if old is not None:
                    for e in links(f, old):
                        est[e] = max(0, est[e] - left)
                if new is not None:
                    for e in links(f, new):
                        est[e] += left

        def pick(f, left, options, repeated):
            if selector is not None:
                progress = group_admitted[f.group] / len(groups[f.group]) if f.group is not None else 0
                result = selector(f, left, options, progress, repeated)
                if result not in options:
                    raise ValueError('Selector picked a masked path')
                return result
            return min(options, key=lambda p: (max(options[p]), sum(options[p]), p))

        pending = [(f, f.size, None) for f in arrivals[tick]]
        for f, left, p in active.values():
            if p is None or any(cap[e] <= 0 for e in links(f, p)):
                pending.append((f, left, p))
        pending_ids = {f.fid for f, _, _ in pending}
        for f, left, p in sorted(pending, key=lambda row: (-row[1], row[0].fid)):
            options = features(f, left, p)
            new = pick(f, left, options, p is not None) if options else None
            apply(f, left, p, new)
            if p is not None and new is not None:
                repairs += 1
                last_move[f.fid] = tick

        # Common cap of one voluntary move per tick and a fixed trace-wide budget.
        moved = None
        if policy != 'admission_only' and voluntary < budget:
            proposals = []
            for f, left, old in active.values():
                if (f.fid in pending_ids or left < 20 or old is None
                        or tick - last_move.get(f.fid, -cooldown) < cooldown):
                    continue
                options = features(f, left, old)
                new = pick(f, left, options, True)
                gain = max(options[old]) - max(options[new])
                if new != old and gain > max(1.0, .18 * max(options[old])):
                    proposals.append((gain, -f.fid, f, left, old, new))
            if proposals:
                _, _, f, left, old, new = max(proposals)
                if active_agent is not None:
                    from coflow_ddqn import encode
                    options = features(f, left, old)
                    current = max(options[old])
                    valid = {p: v for p, v in options.items() if p == old
                             or current - max(v) > max(1.0, .18 * current)}
                    progress = group_admitted[f.group] / len(groups[f.group]) if f.group is not None else 0
                    context = {p: (*x, float(p == old), (budget-voluntary)/max(1,budget))
                               for p, x in encode(f, left, valid, progress, True).items()}
                    new = active_agent.action(context, epsilon or 0.)
                    records.append([context, new, -.02 * (new != old)])
                if new != old:
                    apply(f, left, old, new)
                    moved = f.fid
                    last_move[f.fid] = tick
                    voluntary += 1

        count = defaultdict(int)
        for f, _, p in active.values():
            if p is not None:
                for edge in links(f, p):
                    count[edge] += 1
        if records:
            active_groups = {f.group for f, _, _ in active.values() if f.group is not None}
            records[-1][2] -= .003 * len(active_groups) + .0001 * len(active)
        for fid, (f, left, p) in list(active.items()):
            if p is None:
                continue
            service = min(left, min(cap[e] / count[e] for e in links(f, p)) * (.5 if fid == moved else 1))
            left -= service
            if left <= 1e-9:
                complete[fid] = tick + 1
                del active[fid]
            else:
                active[fid] = f, left, p
        if tick >= 300 and not active:
            break

    fct = [(complete[f.fid] - f.arrival) * STEP_MS for f in flows if f.fid in complete]
    short = [(complete[f.fid] - f.arrival) * STEP_MS for f in flows if f.size <= 8 and f.fid in complete]
    cct = [(max(complete[f.fid] for f in group) - group[0].arrival) * STEP_MS
           for group in groups.values() if all(f.fid in complete for f in group)]
    if epsilon is not None and records:
        records[-1][2] -= .20 * math.log1p((percentile(cct, .95) or 5000) / 100)
        records[-1][2] -= .10 * (len(groups) - len(cct))
        for i, (context, path, reward) in enumerate(records):
            following = records[i + 1][0] if i + 1 < len(records) else None
            active_agent.replay.append((context[path], reward, following))
            if i % 3 == 0:
                active_agent.learn()
    return dict(p95_fct_ms=percentile(fct, .95), p95_cct_ms=percentile(cct, .95),
                p95_short_fct_ms=percentile(short, .95), unfinished_flows=len(flows)-len(fct),
                unfinished_coflows=len(groups)-len(cct), voluntary_moves=voluntary,
                fault_repairs=repairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=1000)
    parser.add_argument('--delay', type=int, default=2)
    parser.add_argument('--budget', type=int, default=24)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--training-seed', type=int)
    parser.add_argument('--active-train', type=int, default=0, help='train an active KEEP/reroute policy on disjoint traces')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'coflow_active.json')
    args = parser.parse_args()
    if args.seeds < 1 or min(args.delay, args.budget, args.active_train) < 0:
        parser.error('seeds >= 1; delay and budget >= 0')
    policies = {'admission_only': None, 'forecast_hysteresis': None}
    if args.checkpoint:
        from coflow_ddqn import encode, load_scorer
        scorer = load_scorer(args.checkpoint, args.training_seed)
        policies['ddqn_gated'] = lambda f, left, options, progress, repeated: scorer.action(
            encode(f, left, options, progress, repeated), 0.)
    active_agent = None
    active_seed = 7 if args.training_seed is None else args.training_seed
    if args.active_train:
        if args.start_seed < args.active_train and args.start_seed + args.seeds > 0:
            parser.error('active training and test seeds must be disjoint')
        from coflow_ddqn import Agent, Scorer
        active_agent = Agent(active_seed)
        active_agent.online = Scorer(active_agent.rng, inputs=12)
        active_agent.target = Scorer(active_agent.rng, inputs=12)
        active_agent.target.copy_from(active_agent.online)
        for i in range(args.active_train):
            simulate(i, ('transient', 'persistent', 'mixed')[i % 3], 'active_ddqn',
                     delay=args.delay, budget=args.budget, active_agent=active_agent,
                     epsilon=max(.10, 1 - i / args.active_train))
        policies['active_ddqn'] = None
    rows = [dict(seed=seed, scenario=scenario, policy=policy,
                 **simulate(seed, scenario, policy, selector, args.delay, args.budget,
                            active_agent=active_agent if policy == 'active_ddqn' else None))
            for seed in range(args.start_seed, args.start_seed + args.seeds)
            for scenario in ('transient', 'persistent', 'mixed') for policy, selector in policies.items()]
    summary = {}
    for scenario in ('transient', 'persistent', 'mixed'):
        summary[scenario] = {}
        for policy in policies:
            selected = [r for r in rows if r['scenario'] == scenario and r['policy'] == policy]
            summary[scenario][policy] = {key: mean(v) if v else None
                                         for key in selected[0] if key not in ('seed', 'scenario', 'policy')
                                         for v in [[r[key] for r in selected if r[key] is not None]]}
    result = {'telemetry_delay_steps': args.delay, 'voluntary_budget': args.budget,
              'runs': rows, 'mean_across_seeds': summary}
    if active_agent is not None:
        result['active_training'] = {'episodes': args.active_train, 'training_seed': active_seed,
                                     'updates': active_agent.updates, 'hidden': active_agent.online.w,
                                     'output': active_agent.online.v}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
