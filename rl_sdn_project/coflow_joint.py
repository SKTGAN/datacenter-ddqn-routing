"""Joint flow/path/hold Double DQN on the 8x8 coflow experiment."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from coflow_active import extended_workload, physical_cap
from coflow_benchmark import CAPACITY, MAX_TICKS, SPINES, STEP_MS, links, percentile
from coflow_ddqn import Agent, Scorer


SCENARIOS = ('transient', 'persistent', 'mixed')


class Residual(Scorer):
    def __init__(self, rng):
        super().__init__(rng, inputs=12)
        self.v = [0.] * len(self.v)

    def forward(self, x):
        value, hidden, inputs = super().forward(x)
        return value + .12 * x[-1], hidden, inputs


def agent_for(seed):
    agent = Agent(seed)
    agent.online, agent.target = Residual(agent.rng), Residual(agent.rng)
    agent.target.copy_from(agent.online)
    return agent


def simulate(seed, scenario, delay, budget, policy, agent=None, epsilon=None, pace_ticks=0,
             reserve=0, release_after=0):
    flows, fault = extended_workload(seed)
    arrivals, groups = defaultdict(list), defaultdict(list)
    for flow in flows:
        arrivals[flow.arrival].append(flow)
        if flow.group is not None:
            groups[flow.group].append(flow)
    totals = {g: sum(f.size for f in members) for g, members in groups.items()}
    active, complete, last_move = {}, {}, {}
    history, records = [], []
    opportunities = moves = repairs = 0
    eligible_actions = 0
    move_ticks = []
    previous_down = set()
    recovered = False
    for tick in range(MAX_TICKS + 300):
        cap = physical_cap(tick, fault, scenario)
        down = {edge for edge, capacity in cap.items() if capacity == 0}
        recovered = recovered or bool(previous_down - down)
        previous_down = down
        snapshot = {fid: (left, p) for fid, (_, left, p) in active.items() if p is not None}
        backlog = defaultdict(float)
        for f, left, p in active.values():
            if p is not None:
                for edge in links(f, p):
                    backlog[edge] += left
        history.append((backlog, cap, snapshot))
        index = max(0, tick-delay)
        observed, observed_cap, contributions = history[index]
        prior, _, prior_contributions = history[max(0, index-1)]
        # Only known changes to assignments are reflected immediately. Byte counts
        # on stable assignments come from the delayed observation.
        local_delta = defaultdict(float)
        ledger = dict(contributions)
        old_ledger = dict(prior_contributions)
        for f, left, p in active.values():
            contribution, old_p = ledger.get(f.fid, (0., None))
            if p != old_p:
                if old_p is not None:
                    for edge in links(f, old_p):
                        local_delta[edge] -= contribution
                if p is not None:
                    for edge in links(f, p):
                        local_delta[edge] += left
                    ledger[f.fid] = left, p
                else:
                    ledger.pop(f.fid, None)

        def options(f, left):
            old_left, old_path = ledger.get(f.fid, (0., None))
            prior_left, prior_path = old_ledger.get(f.fid, (0., None))
            result = {}
            for p in range(SPINES):
                edges = links(f, p)
                if not all(cap[e] > 0 for e in edges):
                    continue
                values = []
                for e in edges:
                    # Subtract this flow from each snapshot before extrapolating.
                    orig_left, orig_path = contributions.get(f.fid, (0., None))
                    curr = observed[e] - (orig_left if p == orig_path else 0)
                    past = prior[e] - (prior_left if p == prior_path else 0)
                    adjustment = local_delta[e] - (old_left if p == old_path else 0) + (orig_left if p == orig_path else 0)
                    est = max(0., curr + .5 * (curr-past) + adjustment)
                    values.append((est+left) / max(CAPACITY*.05, observed_cap[e]))
                result[p] = tuple(values)
            return result

        def install(f, left, p):
            prev_left, prev = ledger.pop(f.fid, (0., None))
            if prev is not None:
                for e in links(f, prev):
                    local_delta[e] -= prev_left
            if p is not None:
                for e in links(f, p):
                    local_delta[e] += left
                ledger[f.fid] = left, p
            active[f.fid] = f, left, p

        pending = [(f, f.size, None) for f in arrivals[tick]]
        pending.extend((f, left, p) for f, left, p in active.values()
                       if p is None or any(cap[e] == 0 for e in links(f, p)))
        pending_ids = {f.fid for f, _, _ in pending}
        for f, left, p in sorted(pending, key=lambda row: (-row[1], row[0].fid)):
            candidates = options(f, left)
            new = min(candidates, key=lambda i: (max(candidates[i]), sum(candidates[i]), i)) if candidates else None
            install(f, left, new)
            if p is not None and new is not None:
                repairs += 1
                last_move[f.fid] = tick

        moved = None
        unlocked = min(budget, budget * (tick // pace_ticks + 1) // 3) if pace_ticks else budget
        if reserve and not recovered and not (release_after and tick >= release_after and not down):
            unlocked = min(unlocked, max(0, budget-reserve))
        if moves < unlocked and policy != 'admission_only':
            option_cache = {f.fid: options(f, left) for f, left, p in active.values() if p is not None}
            group_left, group_etas = defaultdict(float), defaultdict(list)
            for f, left, p in active.values():
                if f.group is not None:
                    group_left[f.group] += left
                    group_etas[f.group].append((max(option_cache[f.fid][p]) if p is not None else 1e4, f.fid))
            for etas in group_etas.values():
                etas.sort(reverse=True)
            proposals = []
            for f, left, old in active.values():
                if old is None or f.fid in pending_ids or left < 20 or tick-last_move.get(f.fid, -3) < 3:
                    continue
                opts = option_cache[f.fid]
                old_eta = max(opts[old])
                etas = group_etas[f.group]
                other = next((eta for eta, fid in etas if fid != f.fid), 0.)
                # Group progress uses observed bytes actually delivered, not admissions.
                progress = 1-group_left[f.group]/totals[f.group] if f.group is not None else 0.
                for path, cost in opts.items():
                    eta = max(cost)
                    gain = old_eta-eta
                    if path == old or gain <= max(1., .18*old_eta):
                        continue
                    group_gain = max(other, old_eta)-max(other, eta) if f.group is not None else 0.
                    # Co-flow aware rule accounts for both direct and group-tail savings.
                    priority = (gain if policy == 'flow_rule' else .35*gain + group_gain) / (1.+.04*left/CAPACITY)
                    def norm(v):
                        return math.log1p(max(0., v))/4
                    features = (norm(old_eta), norm(eta), norm(other), norm(gain), norm(group_gain),
                                norm(left), norm(group_left[f.group]), progress, float(f.group is not None),
                                (budget-moves)/max(1,budget), 0., norm(priority))
                    proposals.append((priority, f.fid, path, features))
            if proposals:
                opportunities += 1
                # Same bounded joint action menu for all strategies, sorted by prior.
                shortlist = sorted(proposals, key=lambda x: (-x[0], x[1], x[2]))[:12]
                eligible_actions += len(shortlist)
                context = {(fid, p): feat for _, fid, p, feat in shortlist}
                context[None] = (*shortlist[0][3][:9], (budget-moves)/max(1,budget), 1., 0.)
                choice = agent.action(context, epsilon or 0.) if agent else (shortlist[0][1], shortlist[0][2])
                if epsilon is not None:
                    records.append([context, choice, -.012 * (choice is not None)])
                if choice is not None:
                    fid, p = choice
                    f, left, _ = active[fid]
                    install(f, left, p)
                    moved = fid
                    moves += 1
                    move_ticks.append(tick)
                    last_move[fid] = tick

        count = defaultdict(int)
        if records:
            records[-1][2] -= .002*len({f.group for f, _, _ in active.values() if f.group is not None})
        for f, _, p in active.values():
            if p is not None:
                for edge in links(f, p):
                    count[edge] += 1
        for fid, (f, left, p) in list(active.items()):
            if p is None:
                continue
            left -= min(left, min(cap[e]/count[e] for e in links(f, p))*(.5 if moved == fid else 1))
            if left <= 1e-9:
                complete[fid] = tick+1
                del active[fid]
            else:
                active[fid] = f, left, p
        if tick >= 300 and not active:
            break

    fct = [(complete[f.fid]-f.arrival)*STEP_MS for f in flows if f.fid in complete]
    short = [(complete[f.fid]-f.arrival)*STEP_MS for f in flows if f.size <= 8 and f.fid in complete]
    cct = [(max(complete[f.fid] for f in group)-group[0].arrival)*STEP_MS
           for group in groups.values() if all(f.fid in complete for f in group)]
    if records:
        records[-1][2] -= .3*math.log1p((percentile(cct, .95) or 5000)/100) + .15*(len(groups)-len(cct))
        for i, (context, choice, reward) in enumerate(records):
            following = records[i+1][0] if i+1 < len(records) else None
            agent.replay.append((context[choice], reward, following))
            if i % 3 == 0:
                agent.learn()
    return dict(p95_fct_ms=percentile(fct,.95), p95_cct_ms=percentile(cct,.95),
                p95_short_fct_ms=percentile(short,.95), unfinished_flows=len(flows)-len(fct),
                unfinished_coflows=len(groups)-len(cct), voluntary_moves=moves, fault_repairs=repairs,
                opportunities=opportunities, candidates_per_opportunity=eligible_actions/max(1,opportunities),
                move_ticks=move_ticks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=int, default=18)
    parser.add_argument('--test', type=int, default=10)
    parser.add_argument('--budget', type=int, default=24)
    parser.add_argument('--pace-ticks', type=int, default=0,
                        help='unlock budget in three equal time-based tranches, 0 disables')
    parser.add_argument('--train-seeds', type=int, nargs='+', default=[7,13,29])
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results'/'coflow_joint.json')
    args = parser.parse_args()
    if not 0 < args.train < 3000 or args.test < 1 or args.budget < 1 or args.pace_ticks < 0 or len(set(args.train_seeds)) != len(args.train_seeds):
        parser.error('1 <= train < 3000, positive test/budget and distinct training seeds required')
    models = {}
    for seed in args.train_seeds:
        agent = agent_for(seed)
        for e in range(args.train):
            simulate(e, SCENARIOS[e%3], (2,6)[(e//3)%2], args.budget, 'joint_ddqn', agent,
                     epsilon=max(.10, .65*(1-e/args.train)), pace_ticks=args.pace_ticks)
        if agent.updates == 0:
            raise RuntimeError('No joint DDQN updates')
        models[seed] = agent
        print(f'train seed {seed}: {agent.updates} updates', flush=True)
    rows = []
    for delay in (2,6):
        for scenario in SCENARIOS:
            for seed in range(3000,3000+args.test):
                for policy, key, agent in [('admission_only', None, None), ('coflow_rule', None, None),
                                           *(('joint_ddqn', k, a) for k,a in models.items())]:
                    rows.append(dict(seed=seed, training_seed=key, scenario=f'{scenario}_{delay*STEP_MS}ms',
                                     policy=policy, **simulate(seed,scenario,delay,args.budget,policy,agent,
                                                               pace_ticks=args.pace_ticks)))
    weights = {k: {'hidden': v.online.w,'output':v.online.v,'updates':v.updates} for k,v in models.items()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(voluntary_budget=args.budget, pace_ticks=args.pace_ticks,
                                          training_episodes=args.train,
                                          models=weights,runs=rows),indent=2)+'\n',encoding='utf8')
    for scenario in sorted({r['scenario'] for r in rows}):
        print(scenario, {policy: mean(r['p95_cct_ms'] for r in rows if r['policy']==policy and r['scenario']==scenario)
                         for policy in ('admission_only','coflow_rule','joint_ddqn')})


if __name__ == '__main__':
    main()
