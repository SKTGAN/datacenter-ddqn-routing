"""More open joint action space, isolated from the frozen capacity ablation.

Only link feasibility, remaining>=20MB and a 3-tick per-flow cooldown prune
moves. The menu samples up to 12 alternatives by a deterministic rotating hash;
it neither requires a positive ETA gain nor ranks actions by rule priority.
KEEP uses the hash-first candidate as context. The trained scorer zeroes the
rule-priority input and has no additive rule prior. Negative gain is recoverable
from old/target ETA, while the two explicit log-gain features remain clipped.
"""
from collections import defaultdict
from pathlib import Path
import math
import json
import time
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import numpy as np

from coflow_joint_v2 import (Learner, Rule, GAMMA_TICK, SCENARIOS,
    objective, json_hash, protocol as capacity_protocol)
from coflow_active import extended_workload, physical_cap
from coflow_benchmark import CAPACITY, MAX_TICKS, SPINES, STEP_MS, links, percentile
from joint_policy import encode_candidate, JointPolicy

def simulate(seed, scenario, delay, *, learner=None, rule=None, training=False,
             epsilon=0.0, budget=24, candidate_order="hash"):
    """Common simulator/menu; rule variants may reject a common candidate."""
    flows, fault = extended_workload(seed)
    arrivals, groups = defaultdict(list), defaultdict(list)
    for flow in flows:
        arrivals[flow.arrival].append(flow)
        if flow.group is not None:
            groups[flow.group].append(flow)
    totals = {group: sum(flow.size for flow in members) for group, members in groups.items()}
    active, complete, last_move = {}, {}, {}
    history, records = [], []
    previous_etas, previous_progress = {}, {}
    moves = repairs = holds = opportunities = 0
    move_ticks = []
    for tick in range(MAX_TICKS + 300):
        capacity = physical_cap(tick, fault, scenario)
        snapshot = {fid: (left, route) for fid, (_, left, route) in active.items() if route is not None}
        backlog = defaultdict(float)
        for flow, left, route in active.values():
            if route is not None:
                for edge in links(flow, route):
                    backlog[edge] += left
        history.append((backlog, capacity, snapshot))
        index = max(0, tick - delay)
        observed, observed_capacity, contributions = history[index]
        prior, _, prior_contributions = history[max(0, index - 1)]
        local_delta = defaultdict(float)
        ledger = dict(contributions)
        for flow, left, route in active.values():
            contribution, old_route = ledger.get(flow.fid, (0.0, None))
            if route != old_route:
                if old_route is not None:
                    for edge in links(flow, old_route):
                        local_delta[edge] -= contribution
                if route is not None:
                    for edge in links(flow, route):
                        local_delta[edge] += left
                    ledger[flow.fid] = left, route
                else:
                    ledger.pop(flow.fid, None)

        def options(flow, left):
            old_left, old_route = ledger.get(flow.fid, (0.0, None))
            prior_left, prior_route = prior_contributions.get(flow.fid, (0.0, None))
            original_left, original_route = contributions.get(flow.fid, (0.0, None))
            result = {}
            for route in range(SPINES):
                edges = links(flow, route)
                if not all(capacity[edge] > 0 for edge in edges):
                    continue
                values = []
                for edge in edges:
                    current = observed[edge] - (original_left if route == original_route else 0.0)
                    previous = prior[edge] - (prior_left if route == prior_route else 0.0)
                    adjustment = local_delta[edge] - (old_left if route == old_route else 0.0) + (
                        original_left if route == original_route else 0.0
                    )
                    estimate = max(0.0, current + 0.5 * (current - previous) + adjustment)
                    values.append((estimate + left) / max(CAPACITY * 0.05, observed_capacity[edge]))
                result[route] = tuple(values)
            return result

        def install(flow, left, route):
            previous_left, previous_route = ledger.pop(flow.fid, (0.0, None))
            if previous_route is not None:
                for edge in links(flow, previous_route):
                    local_delta[edge] -= previous_left
            if route is not None:
                for edge in links(flow, route):
                    local_delta[edge] += left
                ledger[flow.fid] = left, route
            active[flow.fid] = flow, left, route

        pending = [(flow, flow.size, None) for flow in arrivals[tick]]
        pending.extend((flow, left, route) for flow, left, route in active.values()
                       if route is None or any(capacity[edge] == 0 for edge in links(flow, route)))
        pending_ids = {flow.fid for flow, _, _ in pending}
        for flow, left, route in sorted(pending, key=lambda item: (-item[1], item[0].fid)):
            candidates = options(flow, left)
            new = min(candidates, key=lambda item: (max(candidates[item]), sum(candidates[item]), item)) if candidates else None
            install(flow, left, new)
            if route is not None and new is not None:
                repairs += 1
                last_move[flow.fid] = tick

        moved = None
        action_budget = rule.budget if rule else budget
        if moves < action_budget:
            option_cache = {flow.fid: options(flow, left) for flow, left, route in active.values() if route is not None}
            group_left, group_etas, group_active = defaultdict(float), defaultdict(list), defaultdict(int)
            for flow, left, route in active.values():
                if flow.group is not None:
                    group_left[flow.group] += left
                    group_active[flow.group] += 1
                    eta = max(option_cache[flow.fid][route]) if route is not None else 1e4
                    group_etas[flow.group].append((eta, flow.fid))
            for etas in group_etas.values():
                etas.sort(reverse=True)
            active_groups = len(group_active)
            proposals = []
            for flow, left, old in active.values():
                since_move = tick - last_move.get(flow.fid, -30)
                if old is None or flow.fid in pending_ids or left < 20 or since_move < 3:
                    continue
                candidate_costs = option_cache[flow.fid]
                old_eta = max(candidate_costs[old])
                etas = group_etas[flow.group]
                other_eta = next((eta for eta, fid in etas if fid != flow.fid), 0.0)
                is_group = flow.group is not None
                total = totals[flow.group] if is_group else 0.0
                progress = 1.0 - group_left[flow.group] / total if is_group else 0.0
                member_count = len(groups[flow.group]) if is_group else 1
                done_members = sum(member.fid in complete for member in groups[flow.group]) if is_group else 0
                for route, cost in candidate_costs.items():
                    target_eta = max(cost)
                    gain = old_eta - target_eta
                    if route == old:
                        continue
                    group_gain = max(other_eta, old_eta) - max(other_eta, target_eta) if is_group else 0.0
                    priority = (0.35 * gain + group_gain) / (1.0 + 0.04 * left / CAPACITY)
                    temporal = {
                        "previous_old_eta": previous_etas.get((flow.fid, old), old_eta),
                        "previous_target_eta": previous_etas.get((flow.fid, route), target_eta),
                        "group_completed_member_fraction": done_members / member_count,
                        "group_unfinished_member_fraction": group_active[flow.group] / member_count if is_group else 0.0,
                        "previous_group_progress": previous_progress.get(flow.group, progress),
                        "group_age_quanta": tick - flow.arrival,
                        "since_move_quanta": since_move,
                        "is_group_tail": is_group and old_eta >= other_eta,
                        "telemetry_age_quanta": min(tick, delay),
                        "active_group_count": active_groups,
                    }
                    features = encode_candidate(
                        old_eta, target_eta, other_eta, left, group_left[flow.group], total,
                        budget - moves, budget, is_group, priority=priority, history=temporal,
                    )
                    proposals.append((priority, flow.fid, route, features, gain, old_eta, since_move))
            previous_etas = {(fid, route): max(cost) for fid, costs in option_cache.items() for route, cost in costs.items()}
            previous_progress = {
                group: 1.0 - left / totals[group] for group, left in group_left.items()
                if group is not None
            }
            if proposals:
                opportunities += 1
                if candidate_order == "priority":
                    shortlist = sorted(proposals, key=lambda item: (-item[0], item[1], item[2]))[:12]
                else:
                    shortlist = sorted(proposals, key=lambda item: (
                        (item[1] * 2654435761 + item[2] * 2246822519 + tick * 3266489917) & 0xFFFFFFFF, item[1], item[2]
                    ))[:12]
                context = {(fid, route): features for _, fid, route, features, *_ in shortlist}
                anchor = shortlist[0][3]
                keep = list(anchor)
                keep[10], keep[11] = 1.0, 0.0
                context[None] = tuple(keep)
                if learner:
                    choice = learner.action(context, epsilon, collect_features=training)
                else:
                    valid = [item for item in shortlist if item[6] >= rule.cooldown
                             and item[4] > max(1.0, rule.threshold * item[5])]
                    best = max(valid, key=lambda item: (item[0], -item[1], -item[2])) if valid else None
                    choice = (best[1], best[2]) if best else None
                if training:
                    records.append([context, choice, -0.012 * (choice is not None), tick])
                if choice is None:
                    holds += 1
                else:
                    fid, route = choice
                    flow, left, _ = active[fid]
                    install(flow, left, route)
                    moved = fid
                    moves += 1
                    move_ticks.append(tick)
                    last_move[fid] = tick

        if training and records:
            active_group_count = len({flow.group for flow, _, _ in active.values() if flow.group is not None})
            records[-1][2] -= (
                GAMMA_TICK ** (tick - records[-1][3]) * 0.002 * active_group_count
            )
        counts = defaultdict(int)
        for flow, _, route in active.values():
            if route is not None:
                for edge in links(flow, route):
                    counts[edge] += 1
        for fid, (flow, left, route) in list(active.items()):
            if route is None:
                continue
            amount = min(left, min(capacity[edge] / counts[edge] for edge in links(flow, route)) * (0.5 if moved == fid else 1.0))
            left -= amount
            if left <= 1e-9:
                complete[fid] = tick + 1
                del active[fid]
            else:
                active[fid] = flow, left, route
        if tick >= 300 and not active:
            break
    fct = [(complete[flow.fid] - flow.arrival) * STEP_MS for flow in flows if flow.fid in complete]
    short = [(complete[flow.fid] - flow.arrival) * STEP_MS for flow in flows if flow.size <= 8 and flow.fid in complete]
    cct = [(max(complete[flow.fid] for flow in members) - members[0].arrival) * STEP_MS
           for members in groups.values() if all(flow.fid in complete for flow in members)]
    if training and records:
        terminal_cost = 0.3 * math.log1p((percentile(cct, 0.95) or 5000) / 100) + 0.15 * (len(groups) - len(cct))
        records[-1][2] -= GAMMA_TICK ** (tick + 1 - records[-1][3]) * terminal_cost
        for index, (context, action, reward, decision_tick) in enumerate(records):
            following = list(records[index + 1][0].values()) if index + 1 < len(records) else []
            next_tick = records[index + 1][3] if following else tick + 1
            learner.replay.append((context[action], reward, following, GAMMA_TICK ** (next_tick - decision_tick)))
    return {
        "p95_cct_ms": percentile(cct, 0.95), "p95_fct_ms": percentile(fct, 0.95),
        "p95_short_fct_ms": percentile(short, 0.95), "unfinished_coflows": len(groups) - len(cct),
        "unfinished_flows": len(flows) - len(fct), "voluntary_moves": moves,
        "fault_repairs": repairs, "opportunities": opportunities, "holds": holds,
        "hold_fraction": holds / max(1, opportunities), "move_ticks": move_ticks,
    }


def evaluate(learner, seeds, rule=None):
    return [dict(seed=seed, scenario=f'{scenario}_{delay*STEP_MS}ms',
                 **simulate(seed, scenario, delay, learner=learner, rule=rule))
            for delay in (2,6) for scenario in SCENARIOS for seed in seeds]


def train_model(output, seed, protocol):
    started=time.perf_counter()
    variant='history_no_rule_feature'
    model=Learner(seed,variant)
    curve=[]
    for episode in range(protocol['training_episodes']):
        metrics=simulate(episode,SCENARIOS[episode%3],(2,6)[(episode//3)%2],
                         learner=model,training=True,
                         epsilon=max(.10,.65*(1-episode/protocol['training_episodes'])))
        loss=model.learn(8,32)
        curve.append(dict(episode=episode+1,loss=loss,gradient_updates=model.updates,
                          **model.online.last_statistics,**metrics))
    payload=model.payload({'protocol_sha256':json_hash(protocol),'training_episodes':protocol['training_episodes'],
                           'source_sha256':protocol['source_sha256'],'candidate_menu':'rotating_hash_without_gain_filter'})
    path=output/'models'/f'{variant}_seed{seed}.json'
    path.write_text(json.dumps(payload)+'\n',encoding='utf8')
    sample=[item[0] for item in list(model.replay)[:16]]
    portable=JointPolicy(payload)
    error=float(np.max(np.abs(np.asarray([portable.score(x) for x in sample])-model.online.forward(sample))))
    if error>1e-9:
        raise AssertionError('Portable inference diverged')
    validation=evaluate(model,protocol['validation_seeds'])
    entry=dict(variant=variant,training_seed=seed,checkpoint=str(path.relative_to(output)),
               updates=model.updates,parameter_count=sum(x.size for x in model.online.parameters()),
               initial_parameter_sha256=model.initial_hash,final_parameter_sha256=payload['metadata']['final_parameter_sha256'],
               validation_objective=objective(validation),elapsed_seconds=time.perf_counter()-started,
               pure_python_numpy_max_error=error)
    (output/'models'/f'{variant}_seed{seed}_training.json').write_text(json.dumps(dict(**entry,curve=curve))+'\n',encoding='utf8')
    return entry,[dict(policy=variant,training_seed=seed,**row) for row in validation]


def test_policy(output, entry, seeds):
    if 'checkpoint' in entry:
        model=Learner(entry['training_seed'],entry['variant'])
        payload=json.loads((output/entry['checkpoint']).read_text(encoding='utf8'))
        model.online.weights=[np.asarray(x['weights']) for x in payload['layers']]
        model.online.biases=[np.asarray(x['bias']) for x in payload['layers']]
        rows=evaluate(model,seeds)
        assert model.updates==0
        return [dict(policy=entry['variant'],training_seed=entry['training_seed'],**row) for row in rows]
    rule=Rule(**entry)
    return [dict(policy=rule.name,training_seed=None,**row) for row in evaluate(None,seeds,rule)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--train',type=int,default=180)
    parser.add_argument('--test-count',type=int,default=20)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=False)
    (output/'models').mkdir()
    protocol=capacity_protocol(args.train,args.test_count,args.workers)
    protocol['variants']={key:value for key,value in protocol['variants'].items() if key=='history_no_rule_feature'}
    protocol['validation_seeds']=list(range(5600,5606))
    protocol['test_seeds']=list(range(6200,6200+args.test_count))
    protocol['candidate_menu']='Available path, remaining>=20MB, cooldown>=3tick; no gain filter; top12 by rotating hash(fid,path,tick), KEEP context hash-first candidate; no priority ordering'
    protocol['checkpoint_selection']='Final episode for all five seeds; no held-out model selection'
    protocol['source_sha256']['coflow_joint_open_actions.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.smoke:
        protocol['training_seeds']=[7]
        protocol['validation_seeds']=[7600]
        protocol['test_seeds']=[7601]
        protocol['rule_grid']=[Rule('admission_only',0).__dict__,Rule('budget_24').__dict__]
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    archive=output/'source_snapshot'
    archive.mkdir()
    for filename in protocol['source_sha256']:
        (archive/filename).write_bytes(Path(__file__).with_name(filename).read_bytes())
    started=time.perf_counter()
    checkpoints=[]; validation=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(train_model,output,seed,protocol) for seed in protocol['training_seeds']]
        for future in as_completed(futures):
            entry,rows=future.result();checkpoints.append(entry);validation.extend(rows)
            print('trained open-actions',entry['training_seed'],entry['updates'],round(entry['elapsed_seconds'],2),flush=True)
    rule_validation=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(test_policy,output,rule,protocol['validation_seeds']):rule for rule in protocol['rule_grid']}
        for future in as_completed(futures):
            rows=future.result()
            rule_validation.append(dict(rule=futures[future],objective=objective(rows),runs=rows))
    rule_validation.sort(key=lambda row:next(i for i,r in enumerate(protocol['rule_grid']) if r==row['rule']))
    best=min(rule_validation,key=lambda row:row['objective'])['rule']
    selection=dict(rule=best,selection_data='validation only',frozen_before_test=True,
                   deployment_variant='history_no_rule_feature',deployment_training_seed=7)
    (output/'selection.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    (output/'validation.json').write_text(json.dumps(dict(model_runs=validation,rules=rule_validation,selection=selection))+'\n',encoding='utf8')
    runs=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(test_policy,output,entry,protocol['test_seeds']) for entry in [*checkpoints,*protocol['rule_grid']]]
        for future in as_completed(futures):
            runs.extend(future.result())
    data=dict(protocol=protocol,protocol_sha256=json_hash(protocol),checkpoints=checkpoints,selection=selection,
              elapsed_seconds=time.perf_counter()-started,runs=runs)
    (output/'results.json').write_text(json.dumps(data)+'\n',encoding='utf8')
    print('Completed',len(runs),'held-out runs in',round(data['elapsed_seconds'],2),'s',flush=True)


if __name__=='__main__':
    main()
