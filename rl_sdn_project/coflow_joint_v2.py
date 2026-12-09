"""Capacity/history/prior ablations with fixed DDQN gradient budgets on CPU."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from coflow_active import extended_workload, physical_cap
from coflow_benchmark import CAPACITY, MAX_TICKS, SPINES, STEP_MS, links, percentile
from joint_policy import BASE_FEATURES, FEATURES, SCHEMA, encode_candidate, JointPolicy

SCENARIOS = ("transient", "persistent", "mixed")
GAMMA_TICK = 0.995
VARIANTS = {
    "small_prior": {"sizes": [12, 12, 1], "prior": 0.12, "zero_rule": False},
    "large_prior": {"sizes": [12, 128, 64, 1], "prior": 0.12, "zero_rule": False},
    "history_prior": {"sizes": [24, 128, 64, 1], "prior": 0.12, "zero_rule": False},
    "history_no_prior": {"sizes": [24, 128, 64, 1], "prior": 0.0, "zero_rule": False},
    "history_no_rule_feature": {"sizes": [24, 128, 64, 1], "prior": 0.0, "zero_rule": True},
}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class DenseScorer:
    def __init__(self, sizes, rng, prior, zero_rule):
        self.input_dim = sizes[0]
        self.prior = prior
        self.zero_rule = zero_rule
        self.weights = [
            rng.normal(0.0, math.sqrt(2.0 / inputs), (outputs, inputs))
            for inputs, outputs in zip(sizes, sizes[1:])
        ]
        self.biases = [np.zeros(outputs) for outputs in sizes[1:]]
        self.weights[-1].fill(0.0)
        self.moments = [np.zeros_like(array) for array in self.parameters()]
        self.variances = [np.zeros_like(array) for array in self.parameters()]
        self.steps = 0

    def parameters(self):
        return [array for pair in zip(self.weights, self.biases) for array in pair]

    def inputs(self, values):
        array = np.asarray(values, dtype=np.float64)[:, :self.input_dim].copy()
        if self.zero_rule:
            array[:, 11] = 0.0
        return array

    def forward(self, values, cache=False):
        inputs = self.inputs(values)
        activations = [inputs]
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            inputs = inputs @ weight.T + bias
            if index < len(self.weights) - 1:
                inputs = np.maximum(inputs, 0.0)
            activations.append(inputs)
        values = inputs[:, 0] + self.prior * activations[0][:, 11]
        return (values, activations) if cache else values

    def update(self, values, targets, learning_rate=0.0003):
        predictions, activations = self.forward(values, cache=True)
        errors = predictions - targets
        absolute = np.abs(errors)
        loss = np.where(absolute <= 1.0, 0.5 * errors * errors, absolute - 0.5).mean()
        self.last_statistics = {
            "mean_q": float(predictions.mean()), "mean_td_target": float(targets.mean()),
            "mean_absolute_td": float(absolute.mean()),
        }
        gradient = np.clip(errors, -1.0, 1.0)[:, None] / len(values)
        gradients = []
        for index in range(len(self.weights) - 1, -1, -1):
            gradients[0:0] = [gradient.T @ activations[index], gradient.sum(axis=0)]
            if index:
                gradient = (gradient @ self.weights[index]) * (activations[index] > 0)
        norm = math.sqrt(sum(float(np.sum(item * item)) for item in gradients))
        clip = min(1.0, 10.0 / max(norm, 1e-12))
        self.steps += 1
        for parameter, grad, first, second in zip(self.parameters(), gradients, self.moments, self.variances):
            grad *= clip
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad * grad
            parameter -= learning_rate * (first / (1.0 - 0.9 ** self.steps)) / (
                np.sqrt(second / (1.0 - 0.999 ** self.steps)) + 1e-8
            )
        if not math.isfinite(float(loss)) or not all(np.isfinite(p).all() for p in self.parameters()):
            raise FloatingPointError("Nonfinite learning state")
        return float(loss)

    def copy_from(self, source):
        self.weights = [array.copy() for array in source.weights]
        self.biases = [array.copy() for array in source.biases]

    def payload(self, metadata):
        return {
            "schema": SCHEMA,
            "input_dim": self.input_dim,
            "feature_names": list(FEATURES[:self.input_dim]),
            "prior_weight": self.prior,
            "zero_rule_feature": self.zero_rule,
            "layers": [
                {"weights": weight.tolist(), "bias": bias.tolist()}
                for weight, bias in zip(self.weights, self.biases)
            ],
            "metadata": metadata,
        }


class Learner:
    def __init__(self, seed, variant):
        self.seed = seed
        self.variant = variant
        self.rng = np.random.default_rng(seed)
        config = VARIANTS[variant]
        self.online = DenseScorer(config["sizes"], self.rng, config["prior"], config["zero_rule"])
        self.target = DenseScorer(config["sizes"], self.rng, config["prior"], config["zero_rule"])
        self.target.copy_from(self.online)
        self.replay = deque(maxlen=4000)
        self.updates = 0
        self.initial_hash = json_hash(self.online.payload({}))
        self.feature_min = np.full(24, np.inf)
        self.feature_max = np.full(24, -np.inf)
        self.feature_sum = np.zeros(24)
        self.feature_count = 0

    def action(self, context, epsilon=0.0, collect_features=False):
        keys = list(context)
        features = np.asarray(list(context.values()))
        if collect_features:
            self.feature_min = np.minimum(self.feature_min, features.min(axis=0))
            self.feature_max = np.maximum(self.feature_max, features.max(axis=0))
            self.feature_sum += features.sum(axis=0)
            self.feature_count += len(features)
        if epsilon and self.rng.random() < epsilon:
            return keys[int(self.rng.integers(len(keys)))]
        return keys[int(np.argmax(self.online.forward(features)))]

    def learn(self, updates, batch_size=32):
        if not self.replay:
            raise RuntimeError("No experiences for the fixed update budget")
        replay = list(self.replay)
        losses = []
        for _ in range(updates):
            indices = self.rng.integers(len(replay), size=batch_size)
            batch = [replay[index] for index in indices]
            current = np.asarray([row[0] for row in batch])
            targets = np.asarray([row[1] for row in batch])
            future = []
            spans = []
            for _, _, following, _ in batch:
                start = len(future)
                future.extend(following)
                spans.append((start, len(future)))
            if future:
                online = self.online.forward(future)
                target = self.target.forward(future)
                for index, (start, end) in enumerate(spans):
                    if end > start:
                        selected = start + int(np.argmax(online[start:end]))
                        targets[index] += batch[index][3] * target[selected]
            losses.append(self.online.update(current, targets))
            self.updates += 1
            if self.updates % 40 == 0:
                self.target.copy_from(self.online)
        return float(np.mean(losses))

    def payload(self, metadata):
        metadata = {
            **metadata, "training_seed": self.seed, "variant": self.variant,
            "gradient_updates": self.updates, "initial_parameter_sha256": self.initial_hash,
            "feature_statistics": {
                "names": list(FEATURES), "count": self.feature_count,
                "min": self.feature_min.tolist(), "max": self.feature_max.tolist(),
                "mean": (self.feature_sum / max(1, self.feature_count)).tolist(),
            },
        }
        payload = self.online.payload(metadata)
        payload["metadata"]["final_parameter_sha256"] = json_hash(self.online.payload({}))
        return payload


@dataclass(frozen=True)
class Rule:
    name: str
    budget: int = 24
    cooldown: int = 3
    threshold: float = 0.18


def simulate(seed, scenario, delay, *, learner=None, rule=None, training=False,
             epsilon=0.0, budget=24, candidate_order="priority"):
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
                    if route == old or gain <= max(1.0, 0.18 * old_eta):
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
                        (item[1] * 2654435761 + item[2] * 2246822519) & 0xFFFFFFFF, item[1], item[2]
                    ))[:12]
                context = {(fid, route): features for _, fid, route, features, *_ in shortlist}
                anchor = max(shortlist, key=lambda item: item[0])[3]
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


def evaluate(learner, seeds, rule=None, candidate_order="priority"):
    return [
        {"seed": seed, "scenario": f"{scenario}_{delay * STEP_MS}ms",
         **simulate(seed, scenario, delay, learner=learner, rule=rule, candidate_order=candidate_order)}
        for delay in (2, 6) for scenario in SCENARIOS for seed in seeds
    ]


def objective(rows):
    return (
        sum(row["unfinished_coflows"] for row in rows),
        sum(row["unfinished_flows"] for row in rows),
        float(np.mean([row["p95_cct_ms"] or 5000 for row in rows])),
        float(np.mean([row["p95_short_fct_ms"] or 5000 for row in rows])),
    )


def source_hashes():
    root = Path(__file__).resolve().parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("coflow_joint_v2.py", "joint_policy.py", "coflow_active.py", "coflow_benchmark.py")
    }


def protocol(episodes, test_count, workers=3):
    rule_grid = [Rule("admission_only", budget=0)]
    rule_grid.extend(Rule(f"budget_{budget}", budget=budget) for budget in (2, 6, 12, 24))
    rule_grid.extend(Rule(f"cooldown_{cooldown}", cooldown=cooldown) for cooldown in (6, 12))
    rule_grid.extend(Rule(f"threshold_{threshold}", threshold=threshold) for threshold in (0.35, 0.6))
    rule_grid.extend([
        Rule("conservative_6", budget=6, cooldown=6, threshold=0.35),
        Rule("conservative_12", budget=12, cooldown=12, threshold=0.6),
    ])
    return {
        "schema": "joint-v2-protocol-1", "training_seeds": [7, 13, 29, 43, 61],
        "process_workers": workers, "blas_threads_per_worker": 1,
        "training_trace_seeds": list(range(episodes)), "validation_seeds": list(range(5500, 5506)),
        "test_seeds": list(range(6000, 6000 + test_count)), "training_episodes": episodes,
        "variants": VARIANTS, "gradient_updates_per_episode": 8, "batch_size": 32,
        "optimizer": "Adam", "learning_rate": 0.0003, "gamma_per_tick": GAMMA_TICK,
        "target_sync_updates": 40, "replay_capacity": 4000, "gradient_clip_norm": 10.0,
        "initialization": "He-normal hidden weights, zero biases and zero output weights, same trainer for all variants",
        "reward": "Each decision: -0.012*move; intervening tick cost -0.002*active_group_count discounted by gamma_tick^(tick-decision_tick); terminal cost -0.3*ln(1+P95_CCT_ms/100)-0.15*unfinished_groups discounted to decision time. SMDP bootstrap gamma_tick^(next_decision_tick-decision_tick).",
        "candidate_menu": "Common feasible routes, remaining>=20MB, cooldown>=3quanta, gain>max(1,.18*old_eta), top12 by same group-aware priority plus KEEP",
        "history": "Past causal decision observations; live application remaining bytes/completion metadata, delayed link workload/capacity; immediate link availability",
        "rule_grid": [item.__dict__ for item in rule_grid],
        "rule_selection": "One global lexicographic validation objective: unfinished groups, unfinished flows, mean P95CCT, mean P95shortFCT",
        "checkpoint_selection": "Final episode for every model; deployment architecture=history_no_prior and training_seed=7 fixed before test. Validation-best architecture is reported separately.",
        "interval_scope": "Paired bootstrap over test traffic traces after averaging all five trained models; separately report per-model means",
        "source_sha256": source_hashes(),
    }


def train_checkpoint(output, variant, seed, frozen, protocol_hash):
    model_started = time.perf_counter()
    learner = Learner(seed, variant)
    episodes = frozen["training_episodes"]
    curve = []
    for episode in range(episodes):
        metrics = simulate(
            episode, SCENARIOS[episode % 3], (2, 6)[(episode // 3) % 2],
            learner=learner, training=True, epsilon=max(0.10, 0.65 * (1 - episode / episodes)),
        )
        loss = learner.learn(frozen["gradient_updates_per_episode"], frozen["batch_size"])
        curve.append({
            "episode": episode + 1, "loss": loss, "gradient_updates": learner.updates,
            "replay_size": len(learner.replay), **learner.online.last_statistics, **metrics,
        })
    assert learner.updates == episodes * frozen["gradient_updates_per_episode"]
    metadata = {"protocol_sha256": protocol_hash, "training_episodes": episodes, "source_sha256": frozen["source_sha256"]}
    payload = learner.payload(metadata)
    checkpoint = output / "models" / f"{variant}_seed{seed}.json"
    checkpoint.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    portable = JointPolicy(payload)
    probe = [row[0] for row in list(learner.replay)[:16]]
    exact = np.asarray([portable.score(item) for item in probe])
    np.testing.assert_allclose(exact, learner.online.forward(probe), rtol=1e-10, atol=1e-10)
    validation = evaluate(learner, frozen["validation_seeds"])
    validation_rows = [{"policy": variant, "training_seed": seed, **row} for row in validation]
    entry = {
        "variant": variant, "training_seed": seed, "checkpoint": str(checkpoint.relative_to(output)),
        "validation_objective": objective(validation), "updates": learner.updates,
        "parameter_count": sum(array.size for array in learner.online.parameters()),
        "elapsed_seconds": time.perf_counter() - model_started,
        "initial_parameter_sha256": learner.initial_hash,
        "final_parameter_sha256": payload["metadata"]["final_parameter_sha256"],
        "pure_python_numpy_max_error": float(np.max(np.abs(exact - learner.online.forward(probe)))),
    }
    record = {**entry, "curve": curve}
    (output / "models" / f"{variant}_seed{seed}_training.json").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )
    return entry, validation_rows, record


def test_checkpoint(output, entry, seeds):
    learner = Learner(entry["training_seed"], entry["variant"])
    payload = json.loads((output / entry["checkpoint"]).read_text(encoding="utf-8"))
    learner.online.weights = [np.asarray(layer["weights"]) for layer in payload["layers"]]
    learner.online.biases = [np.asarray(layer["bias"]) for layer in payload["layers"]]
    rows = evaluate(learner, seeds)
    assert learner.updates == 0
    return [{"policy": entry["variant"], "training_seed": entry["training_seed"], **row} for row in rows]


def run(output, episodes, test_count, smoke=False, workers=3):
    output.mkdir(parents=True, exist_ok=True)
    frozen = protocol(episodes, test_count, workers)
    if smoke:
        frozen["training_seeds"] = [7]
        frozen["variants"] = {name: VARIANTS[name] for name in ("small_prior", "history_no_prior")}
        frozen["validation_seeds"] = [7500]
        frozen["test_seeds"] = [7000]
        frozen["rule_grid"] = [Rule("admission_only", 0).__dict__, Rule("budget_24").__dict__]
        frozen["scope"] = "Smoke only; its trace seeds are excluded from the full final split."
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Use a fresh output directory")
    protocol_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    protocol_hash = json_hash(frozen)
    model_dir = output / "models"
    model_dir.mkdir()
    started = time.perf_counter()
    validation_rows, checkpoints, training_log = [], [], []
    ordered_variants = sorted(frozen["variants"], key=lambda name: name != "history_no_prior")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [
            pool.submit(train_checkpoint, output, variant, seed, frozen, protocol_hash)
            for variant in ordered_variants for seed in frozen["training_seeds"]
        ]
        for task in as_completed(tasks):
            entry, validation, record = task.result()
            validation_rows.extend(validation)
            checkpoints.append(entry)
            training_log.append(record)
            (output / "training_log.json").write_text(json.dumps(training_log) + "\n", encoding="utf-8")
            print(f"Trained {entry['variant']} seed {entry['training_seed']}: {entry['parameter_count']} params, {entry['updates']} updates, {entry['elapsed_seconds']:.2f}s", flush=True)
    checkpoints.sort(key=lambda item: (item["variant"], item["training_seed"]))
    rule_validation = []
    for config in frozen["rule_grid"]:
        rule = Rule(**config)
        rows = evaluate(None, frozen["validation_seeds"], rule=rule)
        rule_validation.append({"rule": config, "objective": objective(rows), "runs": rows})
    selected_rule = min(rule_validation, key=lambda item: item["objective"])["rule"]
    selected_variant = min(
        frozen["variants"],
        key=lambda variant: objective([row for row in validation_rows if row["policy"] == variant]),
    )
    selection = {
        "rule": selected_rule, "deployment_variant": "history_no_prior", "deployment_training_seed": 7,
        "deployment_checkpoint": "models/history_no_prior_seed7.json",
        "validation_best_variant": selected_variant,
        "selection_data": "validation only", "frozen_before_test": True,
    }
    (output / "validation.json").write_text(json.dumps({"model_runs": validation_rows, "rules": rule_validation, "selection": selection}, indent=2) + "\n", encoding="utf-8")
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    test_rows = []
    for config in frozen["rule_grid"]:
        rule = Rule(**config)
        rows = evaluate(None, frozen["test_seeds"], rule=rule)
        test_rows.extend({"policy": rule.name, "training_seed": None, **row} for row in rows)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(test_checkpoint, output, entry, frozen["test_seeds"]) for entry in checkpoints]
        for task in as_completed(tasks):
            test_rows.extend(task.result())
    test_rows.sort(key=lambda row: (row["policy"], row["training_seed"] or -1, row["scenario"], row["seed"]))
    result = {
        "protocol": frozen, "protocol_sha256": protocol_hash, "checkpoints": checkpoints,
        "selection": selection, "elapsed_seconds": time.perf_counter() - started, "runs": test_rows,
    }
    (output / "results.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    print(f"Completed {len(test_rows)} held-out runs in {result['elapsed_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=int, default=180)
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.train < 1 or args.test_count < 1 or args.workers < 1:
        parser.error("Training/test counts must be positive")
    run(args.output_dir, args.train, args.test_count, args.smoke, args.workers)


if __name__ == "__main__":
    main()
