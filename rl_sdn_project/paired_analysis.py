"""Compare two routing policies on paired traces with bootstrap intervals."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, quantiles


def compare(rows, baseline, candidate, metrics, replicates=5000):
    scenarios = defaultdict(dict)
    for row in rows:
        if row['policy'] not in (baseline, candidate):
            continue
        trace = row.get('seed', row.get('trace_seed'))
        training = row.get('train_seed', row.get('training_seed'))
        if trace is None:
            raise ValueError('Trace seed missing')
        policies = scenarios[row['scenario']].setdefault(trace, defaultdict(dict))
        versions = policies[row['policy']]
        if training in versions:
            raise ValueError(f'Duplicate policy observation for {row["scenario"]} {(trace, training)}')
        versions[training] = row
    if not scenarios:
        raise ValueError('No rows for requested policies')
    output = {}
    for scenario, traces in sorted(scenarios.items()):
        # Average over train seeds within each trace, then resample independent traces.
        grouped = defaultdict(list)
        for trace, policies in traces.items():
            if len(policies) != 2:
                raise ValueError(f'Unmatched trace in {scenario}: {trace}')
            a, b = policies[baseline], policies[candidate]
            if a.keys() != b.keys() and a.keys() != {None} and b.keys() != {None}:
                raise ValueError(f'Unmatched training seeds in {scenario}: {trace}')
            keys = b.keys() if a.keys() == {None} else a.keys()
            grouped[trace] = [(a[k] if k in a else a[None], b[k] if k in b else b[None]) for k in keys]
        result = output[scenario] = {'trace_pairs': len(grouped), 'metrics': {}}
        for metric in metrics:
            values = []
            for cluster in grouped.values():
                data = [(a.get(metric), b.get(metric)) for a, b in cluster]
                if any(x is None or y is None or not (math.isfinite(x) and math.isfinite(y)) for x, y in data):
                    raise ValueError(f'Missing/non-finite {metric!r}; define censoring before comparing {scenario}')
                values.append((mean(x for x, _ in data), mean(y for _, y in data)))
            deltas = [y - x for x, y in values]
            bounds = None
            if len(deltas) > 1:
                rng = Random(418)
                samples = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(replicates)]
                cuts = quantiles(samples, n=40, method='inclusive')
                bounds = [cuts[0], cuts[-1]]
            result['metrics'][metric] = {'baseline': mean(x for x, _ in values),
                                         'candidate': mean(y for _, y in values),
                                         'candidate_minus_baseline': mean(deltas),
                                         'trace_counts': {'lower': sum(d < -1e-9 for d in deltas),
                                                          'tied': sum(abs(d) <= 1e-9 for d in deltas),
                                                          'higher': sum(d > 1e-9 for d in deltas)},
                                         'trace_bootstrap_95pct': bounds}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    parser.add_argument('metrics', nargs='+')
    parser.add_argument('--extra-input', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    merged = {}
    contexts = set()
    for path in [args.input, *args.extra_input]:
        data = json.loads(path.read_text(encoding='utf-8'))
        rows = data if isinstance(data, list) else data.get('runs', data.get('rows'))
        if not isinstance(rows, list):
            parser.error('expected a row list, or a JSON object with runs/rows')
        metadata = data if isinstance(data, dict) else {}
        contexts.add((metadata.get('telemetry_delay_steps'), metadata.get('voluntary_budget')))
        for row in rows:
            if row['policy'] not in (args.baseline, args.candidate):
                continue
            if row['policy'] == 'active_ddqn' and 'active_training' in metadata:
                row = {**row, 'training_seed': metadata['active_training']['training_seed']}
            key = (row['scenario'], row.get('seed', row.get('trace_seed')), row['policy'],
                   row.get('train_seed', row.get('training_seed')))
            if key in merged and row != merged[key]:
                parser.error(f'conflicting duplicate observation: {key}')
            merged[key] = row
    if len(contexts) != 1:
        parser.error('inputs have different delays or budgets')
    result = compare(merged.values(), args.baseline, args.candidate, args.metrics)
    rendered = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')


if __name__ == '__main__':
    main()
