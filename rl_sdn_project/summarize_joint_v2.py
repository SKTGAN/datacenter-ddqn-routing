"""Paired held-out results with both training-seed and trace uncertainty."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def interval(delta, seed=90183, repetitions=5000):
    """Rows are independent trained models; columns are paired traffic seeds."""
    rng = np.random.default_rng(seed)
    models, traces = delta.shape
    two_way, trace_only = [], []
    for _ in range(repetitions):
        chosen_traces = rng.integers(traces, size=traces)
        chosen_models = rng.integers(models, size=models)
        trace_only.append(float(delta[:, chosen_traces].mean()))
        two_way.append(float(delta[np.ix_(chosen_models, chosen_traces)].mean()))
    return {'candidate_minus_baseline': float(delta.mean()),
            'trace_bootstrap_95pct':np.quantile(trace_only,[.025,.975]).tolist(),
            'training_and_trace_bootstrap_95pct':np.quantile(two_way,[.025,.975]).tolist()}


def summarize(folder):
    data = json.loads((folder/'results.json').read_text(encoding='utf8'))
    protocol = data['protocol']
    grouped = defaultdict(list)
    for row in data['runs']:
        grouped[row['policy'],row['scenario']].append(row)
    scenarios = sorted({row['scenario'] for row in data['runs']})
    seeds, traces = protocol['training_seeds'], protocol['test_seeds']
    chosen_rule = data['selection']['rule']['name']
    output = {'protocol_sha256':data['protocol_sha256'], 'selected_rule_on_validation':chosen_rule,
              'statistical_scope':'Paired traffic traces; joint interval resamples both trained-model seeds and traffic seeds, each shared across compared policies. 5000 resamples, fixed RNG90183. No multiple-comparison correction.',
              'scenarios':{}, 'paired':[], 'macro_paired':[], 'training':data['checkpoints']}
    metrics = ('p95_cct_ms','p95_fct_ms','p95_short_fct_ms','voluntary_moves','fault_repairs','hold_fraction',
               'unfinished_flows','unfinished_coflows')
    for scenario in scenarios:
        policies = {}
        for policy in sorted({key[0] for key in grouped}):
            rows = grouped[policy,scenario]
            policies[policy] = {metric:float(np.mean([row[metric] for row in rows])) for metric in metrics}
            policies[policy]['by_training_seed'] = {
                str(seed):{metric:float(np.mean([row[metric] for row in rows if row['training_seed']==seed]))
                           for metric in metrics} for seed in seeds
            } if policy in protocol['variants'] else {}
        output['scenarios'][scenario]=policies
    baseline_names = list(dict.fromkeys(['budget_24',chosen_rule,'admission_only']))
    for variant in protocol['variants']:
        for baseline in baseline_names:
            matrices = []
            for scenario in scenarios:
                model_map = {(row['training_seed'],row['seed']):row for row in grouped[variant,scenario]}
                base_map = {row['seed']:row for row in grouped[baseline,scenario]}
                cct = np.asarray([[model_map[seed,trace]['p95_cct_ms'] for trace in traces] for seed in seeds])
                base = np.asarray([base_map[trace]['p95_cct_ms'] for trace in traces])
                matrices.append(cct-base)
                output['paired'].append({'scenario':scenario, 'variant':variant, 'baseline':baseline,
                                         'candidate_mean_cct_ms':float(cct.mean()), 'baseline_mean_cct_ms':float(base.mean()),
                                         'per_training_seed_difference_ms':{str(seed):float((cct-base)[i].mean()) for i,seed in enumerate(seeds)},
                                         **interval(cct-base)})
            macro = np.mean(matrices,axis=0)
            output['macro_paired'].append({'variant':variant,'baseline':baseline,
                                          'per_training_seed_difference_ms':{str(seed):float(macro[i].mean()) for i,seed in enumerate(seeds)},
                                          **interval(macro)})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    output=summarize(args.folder)
    (args.folder/'summary.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
    print('Validation-selected rule:',output['selected_rule_on_validation'])
    for row in output['macro_paired']:
        if row['baseline']==output['selected_rule_on_validation']:
            print(row['variant'], 'CCT difference(ms)=',round(row['candidate_minus_baseline'],4),
                  'joint95%=',[round(x,4) for x in row['training_and_trace_bootstrap_95pct']],
                  'seed_differences=',row['per_training_seed_difference_ms'])


if __name__=='__main__':
    main()
