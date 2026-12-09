"""All-seed paired summaries for the frozen reward-alignment ablation."""
import argparse
import json
from pathlib import Path
import numpy as np

from summarize_ns3_finetune import intervals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    frozen=json.loads((args.directory/'protocol.json').read_text(encoding='utf-8'))
    rows=json.loads((args.directory/'test_results.json').read_text(encoding='utf-8'))
    training=json.loads((args.directory/'training_summaries.json').read_text(encoding='utf-8'))
    seeds=frozen['training_seeds'];traces=frozen['test_trace_seeds']
    lookup={(row['policy'],row['trace_seed']):row for row in rows}
    assert len(lookup)==len(rows)
    for trace in traces:
        assert len({row['trace_sha256'] for row in rows if row['trace_seed']==trace})==1
    for seed in seeds:
        pair=[row for row in training if row['training_seed']==seed]
        assert len(pair)==2 and len({row['initial_file_sha256'] for row in pair})==1
        assert all(row['episodes']==60 and row['updates']==480 for row in pair)
    fields=['mean_cct_ms','p95_cct_ms','mean_fct_us','p99_fct_us','unfinished','unfinished_coflows',
        'route_changes_applied','proposals_submitted','source_tor_selected_path_changes',
        'inference_mean_wall_ms','inference_p95_wall_ms','pfc_event_records','cnp_total']
    policies={}
    for name in sorted({row['policy'] for row in rows}):
        values=[lookup[(name,trace)] for trace in traces]
        item={field:float(np.mean([row[field] for row in values])) for field in fields
              if all(row.get(field) is not None for row in values)}
        if all('keep_decisions' in row for row in values):
            item['aggregate_hold_fraction']=sum(row['keep_decisions'] for row in values)/max(1,sum(row['opportunities'] for row in values))
        policies[name]=item
    arrays={variant:np.asarray([[lookup[(f'{variant}_seed{seed}',trace)]['mean_cct_ms'] for trace in traces]
             for seed in seeds]) for variant in ['old_reward','aligned_reward','source']}
    comparisons={}
    for reference in ['old_reward','source']:
        comparisons['aligned_minus_'+reference]=intervals(arrays['aligned_reward']-arrays[reference])
    baselines=['fecmp','prolet','joint_hold','joint_rule_b24','joint_rule_validation_selected']
    for variant in ['old_reward','aligned_reward']:
        for baseline in baselines:
            values=np.asarray([lookup[(baseline,trace)]['mean_cct_ms'] for trace in traces])
            comparisons[variant+'_minus_'+baseline]=intervals(arrays[variant]-values[None,:])
    identity_errors=[]
    for seed in seeds:
        curve=json.loads((args.directory/f'aligned_reward_seed{seed}/learning_curve.json').read_text(encoding='utf-8'))
        identity_errors += [row['objective_identity_abs_error'] for row in curve]
    result=dict(protocol_sha256=json.loads((args.directory/'environment.json').read_text(encoding='utf-8'))['frozen_protocol_sha256'],
        statistical_scope='5000 paired bootstrap draws RNG39015, resampling trained model seeds and paired traffic seeds. No model selection; three seeds only; no multiplicity correction.',
        primary_metric='mean CCT ms, lower better; delta=learner minus reference; unfinished counts precede completed-only CCT',
        training_seeds=seeds,test_trace_seeds=traces,training=training,policies=policies,comparisons=comparisons,
        all_seed_mean_cct_ms={name:float(values.mean()) for name,values in arrays.items()},
        by_model_seed_mean_cct_ms={name:values.mean(axis=1).tolist() for name,values in arrays.items()},
        aligned_training_max_objective_identity_error=max(identity_errors),
        aligned_training_identity_checks=len(identity_errors),
        all_runs_complete=all(row['unfinished']==row['unfinished_coflows']==0 for row in rows),
        logical_test_policy_rows=len(rows),unique_test_simulations=len({row['directory'] for row in rows}),
        measurement_notes=[
            'All groups share trace/topology/DCQCN/PFC/9000 B payload. 6 ms applies to joint controller actions; ECMP/ProLet retain native mechanisms.',
            'Four coflows per trace: nearest-rank P95 is their maximum.',
            'Inference wall time includes state/features/scoring and concurrent CPU scheduling; it is not a measured guaranteed control deadline.',
            'This A/B changes the reward definition and discount together; it does not isolate each coefficient independently.'])
    result['stage_training_episodes']=sum(row['episodes'] for row in training)
    result['stage_gradient_updates']=sum(row['updates'] for row in training)
    result['stage_actual_collected_transitions']=sum(row['collected_transitions'] for row in training)
    result['wall_seconds_from_file_timestamps']=(args.directory/'test_results.json').stat().st_mtime-(args.directory/'protocol.json').stat().st_ctime
    result['training_by_reward']={variant:dict(
        episodes=sum(row['episodes'] for row in training if row['reward_variant']==variant),
        updates=sum(row['updates'] for row in training if row['reward_variant']==variant),
        collected_transitions=sum(row['collected_transitions'] for row in training if row['reward_variant']==variant))
        for variant in ['old_reward','aligned_reward']}
    result['test_actions_by_reward']={}
    for variant in ['old_reward','aligned_reward']:
        group=[row for row in rows if row['policy'].startswith(variant+'_seed')]
        result['test_actions_by_reward'][variant]=dict(
            opportunities=sum(row['opportunities'] for row in group),
            keeps=sum(row['keep_decisions'] for row in group),
            requests=sum(row['proposals_submitted'] for row in group),
            applied=sum(row['route_changes_applied'] for row in group),
            hold_fraction=sum(row['keep_decisions'] for row in group)/sum(row['opportunities'] for row in group))
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:result[key] for key in ['all_seed_mean_cct_ms','by_model_seed_mean_cct_ms','all_runs_complete','aligned_training_max_objective_identity_error']}))


if __name__=='__main__':main()
