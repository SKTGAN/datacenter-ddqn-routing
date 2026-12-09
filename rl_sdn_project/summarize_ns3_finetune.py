"""Summarize the preregistered packet experiment without selecting a model seed."""
import argparse
import json
from pathlib import Path
import numpy as np


def intervals(delta):
    """Paired resampling: same traffic draw for every model/baseline."""
    rng = np.random.default_rng(39015)
    count, traffic = delta.shape
    hierarchical = []
    traffic_only = []
    for _ in range(5000):
        traces = rng.integers(traffic, size=traffic)
        models = rng.integers(count, size=count)
        hierarchical.append(float(delta[models][:, traces].mean()))
        traffic_only.append(float(delta[:, traces].mean()))
    return dict(mean_delta_ms=float(delta.mean()),
                training_and_traffic_95ci_ms=np.quantile(hierarchical,[.025,.975]).tolist(),
                traffic_only_95ci_ms=np.quantile(traffic_only,[.025,.975]).tolist(),
                per_training_seed_delta_ms=delta.mean(axis=1).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    frozen=json.loads((args.directory/'protocol.json').read_text())
    rows=json.loads((args.directory/'test_results.json').read_text())
    training=json.loads((args.directory/'training_summaries.json').read_text())
    seeds=frozen['training_seeds']; traces=frozen['test_trace_seeds']
    lookup={(row['policy'],row['trace_seed']):row for row in rows}
    assert len(lookup)==len(rows)
    for seed in traces:
        assert len({row['trace_sha256'] for row in rows if row['trace_seed']==seed})==1
    fields=['mean_cct_ms','p95_cct_ms','mean_fct_us','p99_fct_us','unfinished','unfinished_coflows',
            'route_changes_applied','proposals_submitted','source_tor_selected_path_changes',
            'inference_mean_wall_ms','inference_p95_wall_ms','pfc_event_records','cnp_total']
    policies={}
    for policy in sorted({row['policy'] for row in rows}):
        values=[lookup[(policy,trace)] for trace in traces]
        policies[policy]={field:float(np.mean([row[field] for row in values]))
                          for field in fields if all(row.get(field) is not None for row in values)}
        if all('keep_decisions' in row for row in values):
            policies[policy]['aggregate_hold_fraction']=sum(row['keep_decisions'] for row in values)/max(1,sum(row['opportunities'] for row in values))
    fine=np.asarray([[lookup[(f'finetuned_seed{seed}',trace)]['mean_cct_ms'] for trace in traces] for seed in seeds])
    source=np.asarray([[lookup[(f'source_seed{seed}',trace)]['mean_cct_ms'] for trace in traces] for seed in seeds])
    comparisons={'fine_minus_own_source':intervals(fine-source)}
    for label in ['fecmp','prolet','joint_hold','joint_rule_b24','joint_rule_validation_selected']:
        baseline=np.asarray([lookup[(label,trace)]['mean_cct_ms'] for trace in traces])
        comparisons['fine_minus_'+label]=intervals(fine-baseline[None,:])
    result=dict(protocol_sha256=json.loads((args.directory/'environment.json').read_text())['frozen_protocol_sha256'],
        primary_metric='mean CCT ms, lower is better; deltas are learner minus reference',
        statistical_scope='5000 paired bootstrap draws, RNG39015; shared traffic draws and model-seed draws; three trained model seeds only; no multiple-comparison correction',
        training=training, training_seeds=seeds, traffic_seeds=traces, policies=policies,
        fine_all_seed_mean_cct_ms=float(fine.mean()), source_all_seed_mean_cct_ms=float(source.mean()),
        fine_by_model_seed_ms=fine.mean(axis=1).tolist(), source_by_model_seed_ms=source.mean(axis=1).tolist(),
        comparisons=comparisons, all_runs_complete=all(row['unfinished']==row['unfinished_coflows']==0 for row in rows))
    result['logical_test_policy_rows']=len(rows)
    result['unique_test_simulations']=len({row['directory'] for row in rows})
    result['measurement_notes']=['Each trace has four coflows; its nearest-rank P95 equals the maximum.',
        'inference_wall_ms includes observation parsing, state/features and Q scoring, not just model forward.',
        'All groups share input, topology, DCQCN/PFC and 9000 B payload. The 6 ms simulated actuation delay applies to joint_ddqn/joint_rule controller actions; ECMP and ProLet retain their native author mechanisms.',
        'Mean CCT includes completed groups only; any unfinished run must be ranked by unfinished counts first.']
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ['fine_all_seed_mean_cct_ms','source_all_seed_mean_cct_ms','fine_by_model_seed_ms','all_runs_complete']}))


if __name__=='__main__':main()
