"""Train a shared candidate scorer using Double DQN on the 8x8 benchmark."""

import argparse
import json
import math
import random
import statistics
from collections import Counter, deque
from pathlib import Path

from coflow_benchmark import simulate, workload


def encode(flow, remaining, raw, group_progress=0., repeated=False):
    costs = [max(p) for p in raw.values()]
    best, avg = min(costs), statistics.mean(costs)
    return {p: (math.log1p(a)/4, math.log1p(b)/4, math.log1p(max(a, b))/4,
                math.log1p(min(a, b))/4, math.log1p(best)/4, math.log1p(avg)/4,
                math.log1p(remaining)/5, float(flow.group is not None),
                group_progress, float(repeated)) for p, (a, b) in raw.items()}


def load_scorer(checkpoint, training_seed=None):
    models = json.loads(Path(checkpoint).read_text(encoding='utf-8'))['models']
    model = models[0] if training_seed is None else next(
        m for m in models if m['training_seed'] == training_seed)
    agent = Agent(model['training_seed'])
    agent.online.w = model['weights']['hidden']
    agent.online.v = model['weights']['output']
    agent.target.copy_from(agent.online)
    return agent


class Scorer:
    def __init__(self, rng, inputs=10, width=12):
        self.w = [[rng.uniform(-.25, .25) for _ in range(inputs + 1)] for _ in range(width)]
        self.v = [rng.uniform(-.15, .15) for _ in range(width + 1)]

    def forward(self, features):
        x = (*features, 1.)
        h = [max(0., sum(a*b for a, b in zip(row, x))) for row in self.w] + [1.]
        return sum(a*b for a, b in zip(self.v, h)), h, x

    def update(self, features, target, lr):
        value, h, x = self.forward(features)
        grad = max(-1., min(1., value - target)) * lr
        for j, row in enumerate(self.w):
            if h[j] > 0:
                g = grad * self.v[j]
                for i in range(len(row)):
                    row[i] -= g * x[i]
        for j in range(len(h)):
            self.v[j] -= grad * h[j]

    def copy_from(self, source):
        self.w = [r[:] for r in source.w]
        self.v = source.v[:]


class Agent:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.online = Scorer(self.rng)
        self.target = Scorer(self.rng)
        self.target.copy_from(self.online)
        self.replay = deque(maxlen=3000)
        self.updates = 0

    def action(self, state, epsilon):
        if epsilon and self.rng.random() < epsilon:
            return self.rng.choice(list(state))
        return max(state, key=lambda a: self.online.forward(state[a])[0])

    def learn(self):
        for x, reward, following in self.rng.sample(list(self.replay), min(12, len(self.replay))):
            if following:
                action = self.action(following, 0.)
                reward += .90 * self.target.forward(following[action])[0]
            self.online.update(x, reward, .002)
        self.updates += 1
        if self.updates % 40 == 0:
            self.target.copy_from(self.online)

    def episode(self, flows, fault, scenario, epsilon=None, guard=None):
        decisions, seen = [], set()
        groups = Counter()

        def choose(flow, remaining, raw):
            group_progress = groups[flow.group] / 12 if flow.group is not None else 0.
            state = encode(flow, remaining, raw, group_progress, flow.fid in seen)
            path = self.action(state, epsilon or 0.)
            if guard is not None:
                greedy = min(raw, key=lambda p: (max(raw[p]), sum(raw[p]), p))
                if guard == 0 or max(raw[path]) > (1 + guard) * max(raw[greedy]):
                    path = greedy
            if epsilon is not None:
                # Dense routing cost plus an episode-level coflow completion signal.
                reward = -.12 * math.log1p(max(raw[path]))
                decisions.append((state, path, reward))
            if flow.fid not in seen and flow.group is not None:
                groups[flow.group] += 1
            seen.add(flow.fid)
            return path

        metrics = simulate(flows, fault, scenario, 'greedy', callback=choose)
        if epsilon is not None:
            final = -.35 * math.log1p((metrics['p95_cct_ms'] or 5000) / 100)
            final -= .1 * metrics['unfinished_coflows']
            for i, (state, action, reward) in enumerate(decisions):
                following = decisions[i+1][0] if i+1 < len(decisions) else None
                self.replay.append((state[action], reward if following else reward + final, following))
                if i % 8 == 0:
                    self.learn()
        return metrics


def validate_guard(checkpoint, output, test_count):
    models = json.loads(checkpoint.read_text(encoding='utf-8'))['models']
    cases = [(s, *workload(s), scenario) for s in range(20000, 20004)
             for scenario in ('normal', 'fault')]
    tests = [(s, *workload(s), scenario) for s in range(test_count)
             for scenario in ('normal', 'fault')]
    rows, tuning = [], []
    for model in models:
        training_seed = model['training_seed']
        agent = load_scorer(checkpoint, training_seed)
        scores = []
        for ratio in (0., .025, .05, .10, .20, None):
            metrics = [agent.episode(f, k, sc, guard=ratio) for _, f, k, sc in cases]
            objective = (sum(x['unfinished_coflows'] for x in metrics),
                         sum(x['unfinished_flows'] for x in metrics),
                         statistics.mean(x['p95_cct_ms'] or 5000 for x in metrics),
                         statistics.mean(x['p95_fct_ms'] or 5000 for x in metrics))
            scores.append({'guard': ratio, 'objective': objective})
        selected = min(scores, key=lambda row: row['objective'])['guard']
        tuning.append({'training_seed': training_seed, 'selected_guard': selected, 'validation': scores})
        for seed, flows, fault, scenario in tests:
            rows.append(dict(seed=seed, scenario=scenario, policy='guarded-ddqn',
                             training_seed=training_seed,
                             **agent.episode(flows, fault, scenario, guard=selected)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'checkpoint': checkpoint.name, 'validation_seeds': list(range(20000, 20004)),
                                  'tuning': tuning, 'runs': rows}, indent=2) + '\n', encoding='utf-8')
    print('Guard choices:', [(r['training_seed'], r['selected_guard']) for r in tuning], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=int, default=24)
    parser.add_argument('--test', type=int, default=10)
    parser.add_argument('--train-seeds', type=int, nargs='+', default=[7, 13, 29])
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'coflow_ddqn.json')
    parser.add_argument('--guard-existing', type=Path, help='tune guard using an existing checkpoint; set --output separately')
    args = parser.parse_args()
    if args.train < 1 or args.test < 1 or args.test > 10000 or min(args.train_seeds) < 0:
        parser.error('positive episode counts, nonnegative training seeds, and at most 10000 tests required')
    if args.guard_existing:
        if args.output.resolve() == args.guard_existing.resolve():
            parser.error('--output must be different from --guard-existing')
        validate_guard(args.guard_existing, args.output, args.test)
        return
    rows, checkpoints = [], []
    for training_seed in args.train_seeds:
        agent = Agent(training_seed)
        for episode in range(args.train):
            flows, fault = workload(10000 + training_seed + episode * 100)
            agent.episode(flows, fault, ('normal', 'fault')[episode % 2],
                          max(.05, .85 * (1 - episode / max(1, args.train - 1))))
        checkpoints.append({'training_seed': training_seed, 'updates': agent.updates,
                            'weights': {'hidden': agent.online.w, 'output': agent.online.v}})
        for seed in range(args.test):
            flows, fault = workload(seed)
            for scenario in ('normal', 'fault'):
                if training_seed == args.train_seeds[0]:
                    for policy in ('ecmp', 'greedy'):
                        rows.append(dict(seed=seed, scenario=scenario, policy=policy,
                                         **simulate(flows, fault, scenario, policy)))
                rows.append(dict(seed=seed, scenario=scenario, policy='ddqn', training_seed=training_seed,
                                 **agent.episode(flows, fault, scenario)))
    result = {'training_episodes': args.train, 'models': checkpoints, 'runs': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for scenario in ('normal', 'fault'):
        for policy in ('ecmp', 'greedy', 'ddqn'):
            group = [r for r in rows if r['scenario'] == scenario and r['policy'] == policy]
            print(scenario, policy, {k: round(statistics.mean(v), 3) if v else None
                  for k in ('p95_fct_ms', 'p95_cct_ms', 'unfinished_flows', 'unfinished_coflows')
                  if (v := [r[k] for r in group if r[k] is not None]) or group}, flush=True)


if __name__ == '__main__':
    main()
