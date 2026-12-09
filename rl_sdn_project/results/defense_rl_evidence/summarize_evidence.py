"""Summarize independent training seeds on the common held-out traces."""
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
SEEDS = [7, 13, 29]
METRICS = ['goodput_mbit_s', 'loss_pct', 'switches', 'invalid_actions', 'utility_per_step']


def bootstrap(values, seed=2701, draws=10000):
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return {'mean': mean(values), 'bootstrap_95_low': samples[int(draws*.025)],
            'bootstrap_95_high': samples[int(draws*.975)]}


def main():
    data = [json.loads((ROOT / f'seed_{seed}.json').read_text(encoding='utf-8')) for seed in SEEDS]
    assert all(row['test_seeds'] == data[0]['test_seeds'] for row in data)
    assert not set(data[0]['test_seeds']) & set(data[0]['validation_seeds'])
    for seed in SEEDS:
        train = {seed*1_000_000 + 2*episode for episode in range(180)}
        assert not train & (set(data[0]['test_seeds']) | set(data[0]['validation_seeds']))
    result = {'training_seeds': SEEDS, 'training_episodes_per_model': 180,
              'test_traces_per_scenario': 40, 'validation_traces_per_scenario': 10,
              'steps_per_episode': 60,
              'parameter_count_per_model': 195, 'training_updates_per_model': 3579,
              'hyperparameters': {'gamma': .95, 'batch_size': 16, 'replay_capacity': 4000,
                                  'warmup_transitions': 64, 'target_sync_updates': 60,
                                  'update_every_env_steps': 3, 'effective_batch_learning_rate': .025,
                                  'exploration_floor': .06, 'switch_penalty': .20},
              'source_files': {}, 'scenarios': {}, 'paired_differences': {}, 'learning_curve': []}
    for seed in SEEDS:
        f = ROOT / f'seed_{seed}.json'
        result['source_files'][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    for scenario in ('bursts', 'bursts_and_faults'):
        result['scenarios'][scenario] = {}
        for policy in data[0]['scenarios']:
            summaries = [row['scenarios'][policy][scenario]['mean'] for row in data]
            result['scenarios'][scenario][policy] = {
                key: {'mean': mean(row[key] for row in summaries),
                      'seed_means': [row[key] for row in summaries],
                      'min_training_seed_mean': min(row[key] for row in summaries),
                      'max_training_seed_mean': max(row[key] for row in summaries)} for key in METRICS}
        result['paired_differences'][scenario] = {}
        comparisons = [('DDQN', 'Masked-DDQN'), ('Masked-DDQN', 'Masked-DDQN+Switch'),
                       ('Masked-DQN+Switch', 'Masked-DDQN+Switch'),
                       ('Least-utilization', 'Masked-DDQN+Switch')]
        for baseline, candidate in comparisons:
            paired = {}
            for metric in METRICS:
                deltas = []
                for index in range(40):
                    values = [row['scenarios'][candidate][scenario]['episodes'][index][metric]
                              - row['scenarios'][baseline][scenario]['episodes'][index][metric] for row in data]
                    deltas.append(mean(values))
                paired[metric] = bootstrap(deltas)
            result['paired_differences'][scenario][f'{candidate} minus {baseline}'] = paired
    for index, entry in enumerate(data[0]['learning_curve']):
        result['learning_curve'].append({'episode': entry['episode'], 'scenarios': {
            scenario: {metric: {'mean': mean(row['learning_curve'][index]['validation'][scenario]['mean'][metric]
                                            for row in data),
                                'seed_means': [row['learning_curve'][index]['validation'][scenario]['mean'][metric]
                                               for row in data]}
                       for metric in METRICS}
            for scenario in ('bursts', 'bursts_and_faults')}})
    result['limitations'] = [
        'Fluid two-path approximation; no packet queues, TCP congestion control, or reordering.',
        'Three training seeds and 40 common held-out traces per scenario; seed means reported separately.',
        'Bootstrap resamples held-out traces after averaging the three trained models within each trace; it does not cover all retraining uncertainty.',
        'No validation checkpoint selection: every model is tested at episode 180.',
        'Ordinary DQN baseline differs only in its bootstrap target; it is a generic algorithm control, not a reproduction of a 2025/2026 paper.',
        'Learning-curve utility includes the same fixed 0.20 switching charge for every snapshot.',
        'Least-utilization rule still has the best tested goodput and utility in this simple environment.',
    ]
    (ROOT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for scenario, group in result['scenarios'].items():
        print(scenario)
        for name, metrics in group.items():
            print(name, {key: round(value['mean'], 4) for key, value in metrics.items()})
    print('learning curve (fault scenario)', [(row['episode'], round(row['scenarios']['bursts_and_faults']['utility_per_step']['mean'], 4))
                                           for row in result['learning_curve']])


if __name__ == '__main__':
    main()
