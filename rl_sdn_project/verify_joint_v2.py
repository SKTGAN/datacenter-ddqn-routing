"""Independent numerical and saved-evidence checks for the joint DDQN revision.

Checks correctness and trace pairing, never whether the learned policy wins.
Run with the same NumPy-capable interpreter as coflow_joint_v2.py.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from coflow_joint_v2 import DenseScorer, Learner, VARIANTS, json_hash
from joint_policy import FEATURES, JointPolicy, load_model


def require(value, message):
    if not value:
        raise AssertionError(message)


def numerical_checks():
    rng = np.random.default_rng(817)
    network = DenseScorer([24, 7, 5, 1], rng, .12, False)
    # Nonzero output weights exercise every hidden-layer gradient.
    for parameter in network.parameters():
        parameter[:] = rng.uniform(-.15, .15, size=parameter.shape)
    for bias in network.biases[:-1]:
        bias[:] += .35
    inputs = rng.uniform(-.3, .8, size=(6, 24))
    targets = np.asarray([-.2, .4, -.6, .8, -1.8, 1.7])

    def loss():
        predictions = np.asarray([JointPolicy(network.payload({})).score(x) for x in inputs])
        error = predictions - targets
        return np.where(np.abs(error) < 1, error ** 2 / 2, np.abs(error) - .5).mean()

    chosen, estimates = [], []
    for pi, parameter in enumerate(network.parameters()):
        for offset in rng.choice(parameter.size, min(8, parameter.size), replace=False):
            original = parameter.flat[offset]
            parameter.flat[offset] = original + 1e-6
            upper = loss()
            parameter.flat[offset] = original - 1e-6
            lower = loss()
            parameter.flat[offset] = original
            chosen.append((pi, offset))
            estimates.append((upper - lower) / 2e-6)
    network.update(inputs, targets, learning_rate=0)
    # First Adam moment is (1-beta1)*gradient; clipping is inactive here.
    gradients = [network.moments[pi].flat[offset] / .1 for pi, offset in chosen]
    np.testing.assert_allclose(gradients, estimates, rtol=2e-5, atol=2e-8)

    maximum_error = 0.0
    for variant, config in VARIANTS.items():
        net = DenseScorer(config['sizes'], rng, config['prior'], config['zero_rule'])
        net.weights[-1][:] = rng.normal(0, .1, size=net.weights[-1].shape)
        batch = rng.normal(.2, .7, size=(17, 24))
        portable = JointPolicy(net.payload({}))
        values = np.asarray([portable.score(row) for row in batch])
        np.testing.assert_allclose(values, net.forward(batch), rtol=1e-10, atol=1e-10)
        maximum_error = max(maximum_error, float(np.max(abs(values - net.forward(batch)))))
        if config['zero_rule']:
            changed = batch.copy()
            changed[:, 11] += 100
            np.testing.assert_array_equal(net.forward(batch), net.forward(changed))
            require(portable.score(batch[0]) == portable.score(changed[0]),
                    'Removed rule feature still influences portable inference')
    # Online ranks action 0 first; target ranks action 1 first. A DQN-style
    # max over target values would return 9.8 rather than the required 1.3.
    learner = Learner(7, 'small_prior')
    first = (0.,) * 24
    second = (1.,) + (0.,) * 23
    learner.replay.append((first, .3, [first, second], .5))
    learner.online.forward = lambda values: np.asarray([2.-row[0] for row in values])
    learner.target.forward = lambda values: np.asarray([2.+17.*row[0] for row in values])
    captured = []
    def capture(values, targets):
        captured.extend(targets.tolist())
        return 0.
    learner.online.update = capture
    learner.learn(1, 4)
    np.testing.assert_allclose(captured, [1.3]*4, rtol=0, atol=1e-12)
    learner.replay.clear()
    learner.replay.append((first, -.7, [], 0.))
    captured.clear()
    learner.learn(1, 4)
    np.testing.assert_allclose(captured, [-.7]*4, rtol=0, atol=1e-12)
    return {'finite_difference_parameters': len(chosen),
            'finite_difference_max_absolute_error': float(np.max(abs(np.asarray(gradients)-estimates))),
            'numpy_portable_max_absolute_error': maximum_error,
            'double_q_target_and_terminal_check':'passed'}


def saved_checks(folder):
    data = json.loads((folder / 'results.json').read_text(encoding='utf8'))
    protocol = json.loads((folder / 'protocol.json').read_text(encoding='utf8'))
    require(data['protocol'] == protocol, 'Protocol changed between registration and results')
    require(json_hash(protocol) == data['protocol_sha256'], 'Protocol hash mismatch')
    split = [set(protocol[key]) for key in ('training_trace_seeds','validation_seeds','test_seeds')]
    require(not any(a & b for i,a in enumerate(split) for b in split[i+1:]), 'Overlapping data splits')
    expected_updates = protocol['training_episodes'] * protocol['gradient_updates_per_episode']
    checked = []
    for entry in data['checkpoints']:
        path = folder / entry['checkpoint']
        payload = json.loads(path.read_text(encoding='utf8'))
        portable = load_model(path)
        dimensions = [payload['input_dim']] + [len(layer['bias']) for layer in payload['layers']]
        count = sum(len(layer['bias']) + sum(map(len, layer['weights'])) for layer in payload['layers'])
        require(dimensions == protocol['variants'][entry['variant']]['sizes'], 'Unexpected network dimensions')
        require(count == entry['parameter_count'], 'Incorrect parameter count')
        require(payload['feature_names'] == list(FEATURES[:payload['input_dim']]), 'Feature schema mismatch')
        require(entry['updates'] == expected_updates == payload['metadata']['gradient_updates'], 'Unmatched training budget')
        require(entry['initial_parameter_sha256'] != entry['final_parameter_sha256'], 'Weights never changed')
        without_metadata = {**payload, 'metadata': {}}
        require(json_hash(without_metadata) == entry['final_parameter_sha256'], 'Saved parameters differ from training record')
        config = VARIANTS[entry['variant']]
        net = DenseScorer(config['sizes'], np.random.default_rng(0), config['prior'], config['zero_rule'])
        net.weights = [np.asarray(layer['weights']) for layer in payload['layers']]
        net.biases = [np.asarray(layer['bias']) for layer in payload['layers']]
        statistics = payload['metadata']['feature_statistics']
        samples = np.asarray([statistics['min'], statistics['mean'], statistics['max']])
        np.testing.assert_allclose([portable.score(x) for x in samples], net.forward(samples), atol=1e-9, rtol=1e-9)
        checked.append({'variant': entry['variant'], 'seed':entry['training_seed'], 'parameters':count,
                        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    cases = defaultdict(set)
    for row in data['runs']:
        label = row['policy'], row.get('training_seed')
        case = row['scenario'], row['seed']
        require(case not in cases[label], f'Duplicate case: {label}/{case}')
        cases[label].add(case)
        require(row['seed'] in split[2], 'Non-held-out seed found in test results')
        require(0 <= row['voluntary_moves'] <= 24, 'Move budget violated')
        require(row['holds'] + row['voluntary_moves'] == row['opportunities'], 'Decision totals inconsistent')
        require(len(row['move_ticks']) == row['voluntary_moves'], 'Missing move record')
    common = next(iter(cases.values()))
    require(all(cases[key] == common for key in cases), 'Unpaired scenarios/traffic across policies')
    require(len(common) == 6 * len(protocol['test_seeds']), 'Missing scenario/seed cases')
    return {'checkpoints': checked, 'gradient_updates_per_checkpoint':expected_updates,
            'policy_models':len(cases), 'paired_cases_per_policy_model':len(common),
            'heldout_runs':len(data['runs']),
            'total_unfinished_flows':sum(row['unfinished_flows'] for row in data['runs'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = {'numerical': numerical_checks()}
    if args.results:
        report['saved_evidence'] = saved_checks(args.results)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
