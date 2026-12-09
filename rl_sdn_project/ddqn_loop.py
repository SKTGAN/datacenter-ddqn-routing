"""CPU-only, discrete-time two-path routing experiment (standard library)."""

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path
from statistics import mean

KEEP, A, B = range(3)
DEMAND, SWITCH_COST, STEPS = 8.0, 0.20, 60


def trace(seed, faults):
    rng = random.Random(seed)
    heavy = rng.randrange(2)
    down = rng.randrange(2)
    start = rng.randrange(14, 46)
    duration = rng.randrange(3, 8)
    dual = rng.random() < 0.25
    rows = []
    for t in range(STEPS):
        if rng.random() < 0.11:
            heavy ^= 1
        loads = [rng.uniform(4, 8) if i == heavy else rng.uniform(0.3, 3.5)
                 for i in range(2)]
        if rng.random() < 0.22:
            loads[1 - heavy] += rng.uniform(2, 5)
        caps = [10.0, 10.0]
        if faults and start <= t < start + duration:
            caps[down] = 0.0
        if faults and dual and start + 1 <= t < start + 3:
            caps[1 - down] = 0.0
        rows.append((loads, caps))
    return rows


def legal(route, caps):
    return [a for a in (KEEP, A, B)
            if (route is not None if a == KEEP else a - 1 != route)
            and caps[route if a == KEEP else a - 1] > 0]


def state(rows, t, route):
    loads, caps = rows[t]
    previous = rows[max(0, t - 1)][0]
    return [v / 10 for v in (*loads, *caps)] + [
        (v - p) / 10 for v, p in zip(loads, previous)
    ] + [float(route == i) for i in range(2)]


def step(loads, caps, route, action):
    target = route if action == KEEP else action - 1
    invalid = action not in legal(route, caps) and bool(any(caps))
    if target is None or caps[target] == 0:
        # Failed requests do not install a route or silently select another one.
        return route, (0.0, 1.0, 0, int(invalid))
    if invalid:
        return route, (0.0, 1.0, 0, 1)
    switched = int(route is not None and target != route)
    # Fluid approximation: competing traffic shares bottleneck capacity proportionally.
    delivered = DEMAND * min(1.0, caps[target] / (DEMAND + loads[target]))
    return target, (delivered, 1 - delivered / DEMAND, switched, 0)


def rule(loads, caps, route):
    available = [i for i in range(2) if caps[i] > 0]
    if not available:
        return KEEP
    target = min(available, key=lambda i: (loads[i] / caps[i], i != route))
    return KEEP if target == route else target + 1


class Network:
    def __init__(self, rng):
        self.hidden = [[rng.uniform(-0.4, 0.4) for _ in range(9)] for _ in range(16)]
        self.output = [[rng.uniform(-0.2, 0.2) for _ in range(17)] for _ in range(3)]

    def forward(self, state_):
        x = [*state_, 1.0]
        h = [max(0.0, sum(w * v for w, v in zip(row, x))) for row in self.hidden]
        h.append(1.0)
        return x, h, [sum(w * v for w, v in zip(row, h)) for row in self.output]

    def update(self, s, action, target, scale):
        x, h, q = self.forward(s)
        # Huber-loss derivative; update only the chosen action head.
        g = scale * max(-1.0, min(1.0, q[action] - target))
        head = self.output[action]
        for i, row in enumerate(self.hidden):
            if h[i] > 0:
                d = g * head[i]
                for j, v in enumerate(x):
                    row[j] -= d * v
        for i, v in enumerate(h):
            head[i] -= g * v


class Agent:
    def __init__(self, seed, masked):
        self.rng = random.Random(seed)
        self.masked = masked
        self.online = Network(self.rng)
        self.target = Network(self.rng)
        self.sync()
        self.memory = deque(maxlen=4000)
        self.updates = 0

    def sync(self):
        self.target.hidden = [row[:] for row in self.online.hidden]
        self.target.output = [row[:] for row in self.online.output]

    def choices(self, route, caps):
        if not any(caps):
            return [KEEP]  # Explicit outage fallback; no path is installed.
        if self.masked:
            return legal(route, caps)
        return [A, B] if route is None else [KEEP, B if route == 0 else A]

    def pick(self, s, choices, epsilon):
        if epsilon and self.rng.random() < epsilon:
            return self.rng.choice(choices)
        q = self.online.forward(s)[2]
        return max(choices, key=q.__getitem__)

    def learn(self):
        if len(self.memory) < 64:
            return
        batch = self.rng.sample(list(self.memory), 16)
        targets = []
        for s, a, reward, ns, allowed in batch:
            if allowed:  # Empty only at episode termination.
                best = self.pick(ns, allowed, 0)
                reward += 0.95 * self.target.forward(ns)[2][best]
            targets.append(reward)
        for (s, a, *_), target in zip(batch, targets):
            self.online.update(s, a, target, 0.025 / len(batch))
        self.updates += 1
        if self.updates % 60 == 0:
            self.sync()


def episode(rows, agent=None, training=False, epsilon=0, penalty=SWITCH_COST):
    route = None
    samples = []
    for t, (loads, caps) in enumerate(rows):
        s = state(rows, t, route)
        action = (agent.pick(s, agent.choices(route, caps), epsilon) if agent
                  else rule(loads, caps, route))
        route, metrics = step(loads, caps, route, action)
        samples.append(metrics)
        delivered, loss, switched, invalid = metrics
        if training:
            reward = delivered / DEMAND - loss - penalty * switched
            done = t == len(rows) - 1
            ns = None if done else state(rows, t + 1, route)
            allowed = [] if done else agent.choices(route, rows[t + 1][1])
            agent.memory.append((s, action, reward, ns, allowed))
            if t % 3 == 0:
                agent.learn()
    return {
        'goodput_mbit_s': mean(x[0] for x in samples),
        'loss_pct': 100 * mean(x[1] for x in samples),
        'switches': sum(x[2] for x in samples),
        'invalid_actions': sum(x[3] for x in samples),
        'utility_per_step': mean(x[0] / DEMAND - x[1] - SWITCH_COST * x[2] for x in samples),
    }


def checks():
    assert legal(None, [10, 10]) == [A, B]
    assert legal(0, [0, 10]) == [B]
    assert step([8, 0], [10, 10], None, A)[1][0] == 5
    assert step([8, 0], [10, 10], 0, B)[1] == (8, 0, 1, 0)
    assert step([0, 0], [0, 0], 0, KEEP)[1] == (0, 1, 0, 0)
    assert step([0, 0], [0, 10], 0, KEEP)[1] == (0, 1, 0, 1)
    assert trace(42, True) == trace(42, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=180)
    parser.add_argument('--eval-episodes', type=int, default=40, help='per scenario')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'ddqn_loop.json')
    args = parser.parse_args()
    if args.episodes < 2 or args.eval_episodes < 1 or args.seed < 0:
        parser.error('need episodes >= 2, eval-episodes >= 1, seed >= 0')
    checks()
    variants = {'DDQN': (False, 0), 'Masked-DDQN': (True, 0),
                'Masked-DDQN+Switch': (True, SWITCH_COST)}
    agents = {}
    for name, (mask, penalty) in variants.items():
        agent = Agent(args.seed, mask)
        before = agent.online.output[0][:]
        for e in range(args.episodes):
            epsilon = max(0.06, 1 - e / (args.episodes * 0.8))
            episode(trace(args.seed * 1_000_000 + 2 * e, e % 3 != 0),
                    agent, True, epsilon, penalty)
        assert agent.updates and agent.online.output[0] != before
        agents[name] = agent
        print(f'{name}: {agent.updates} training updates', flush=True)
    result = {'seed': args.seed, 'training_episodes': args.episodes,
              'steps_per_episode': STEPS, 'eval_episodes_per_scenario': args.eval_episodes,
              'scenario_results': {}, 'models': {}}
    for name, agent in agents.items():
        result['models'][name] = {'masked': agent.masked, 'hidden': agent.online.hidden,
                                  'output': agent.online.output, 'updates': agent.updates}
    for label, faults in [('bursts', False), ('bursts_and_faults', True)]:
        group = result['scenario_results'][label] = {}
        seeds = [args.seed * 1_000_000 + 2 * e + 1 for e in range(args.eval_episodes)]
        for name, agent in {'Least-utilization': None, **agents}.items():
            runs = [{'trace_seed': seed, **episode(trace(seed, faults), agent)} for seed in seeds]
            summary = {k: round(mean(r[k] for r in runs), 4) for k in runs[0] if k != 'trace_seed'}
            assert all(math.isfinite(v) for v in summary.values())
            assert not agent or not agent.masked or summary['invalid_actions'] == 0
            group[name] = {'mean': summary, 'episodes': runs}
            print(label, name, summary, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
