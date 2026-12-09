"""Controlled two-path ablations, using unchanged project environment and DDQN."""
import argparse
import hashlib
import json
import time
import sys
from pathlib import Path
from statistics import mean

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import ddqn_loop as experiment


class DQNAgent(experiment.Agent):
    """Same learner as project DDQN except target max replaces Double Q target."""
    def learn(self):
        if len(self.memory) < 64:
            return
        batch = self.rng.sample(list(self.memory), 16)
        targets = []
        for state, action, reward, next_state, allowed in batch:
            if allowed:
                target_values = self.target.forward(next_state)[2]
                reward += 0.95 * max(target_values[action] for action in allowed)
            targets.append(reward)
        for (state, action, *_), target in zip(batch, targets):
            self.online.update(state, action, target, 0.025 / len(batch))
        self.updates += 1
        if self.updates % 60 == 0:
            self.sync()


def evaluate(agent, seeds):
    scenarios = {}
    for label, faults in [('bursts', False), ('bursts_and_faults', True)]:
        runs = [{'trace_seed': seed, **experiment.episode(experiment.trace(seed, faults), agent)}
                for seed in seeds]
        summary = {key: mean(run[key] for run in runs) for key in runs[0] if key != 'trace_seed'}
        scenarios[label] = {'mean': summary, 'episodes': runs}
    return scenarios


def weights(agent):
    return {'hidden': agent.online.hidden, 'output': agent.online.output, 'updates': agent.updates}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    validation_seeds = list(range(80_000_001, 80_000_021, 2))
    test_seeds = list(range(90_000_001, 90_000_081, 2))
    variant_config = {
        'DDQN': (experiment.Agent, False, 0),
        'Masked-DDQN': (experiment.Agent, True, 0),
        'Masked-DDQN+Switch': (experiment.Agent, True, experiment.SWITCH_COST),
        'Masked-DQN+Switch': (DQNAgent, True, experiment.SWITCH_COST),
    }
    result = {'training_seed': args.seed, 'training_episodes': 180, 'steps_per_episode': 60,
              'validation_seeds': validation_seeds, 'test_seeds': test_seeds,
              'environment_source_sha256': hashlib.sha256((PROJECT / 'ddqn_loop.py').read_bytes()).hexdigest(),
              'scenarios': {}, 'models': {}, 'learning_curve': []}
    started = time.perf_counter()
    for name, (agent_type, masked, penalty) in variant_config.items():
        agent = agent_type(args.seed, masked)
        initial = json.loads(json.dumps(weights(agent)))
        if name == 'Masked-DDQN+Switch':
            result['learning_curve'].append({'episode': 0, 'validation': evaluate(agent, validation_seeds)})
        for episode_index in range(180):
            epsilon = max(0.06, 1 - episode_index / (180 * 0.8))
            trace_seed = args.seed * 1_000_000 + 2 * episode_index
            experiment.episode(experiment.trace(trace_seed, episode_index % 3 != 0),
                               agent, True, epsilon, penalty)
            if name == 'Masked-DDQN+Switch' and (episode_index + 1) % 30 == 0:
                result['learning_curve'].append({'episode': episode_index + 1,
                                                'validation': evaluate(agent, validation_seeds)})
        final = weights(agent)
        flat_initial = [value for layer in ('hidden', 'output') for row in initial[layer] for value in row]
        flat_final = [value for layer in ('hidden', 'output') for row in final[layer] for value in row]
        final['parameter_count'] = len(flat_final)
        final['changed_parameters'] = sum(a != b for a, b in zip(flat_initial, flat_final))
        final['l2_weight_change'] = sum((a-b)**2 for a, b in zip(flat_initial, flat_final))**0.5
        final['masked'] = masked
        final['switch_penalty'] = penalty
        result['models'][name] = final
        result['scenarios'][name] = evaluate(agent, test_seeds)
        print(args.seed, name, 'updates', agent.updates, 'elapsed', round(time.perf_counter()-started, 2), flush=True)
    result['scenarios']['Least-utilization'] = evaluate(None, test_seeds)
    result['elapsed_s'] = time.perf_counter()-started
    output = Path(__file__).parent / f'seed_{args.seed}.json'
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
