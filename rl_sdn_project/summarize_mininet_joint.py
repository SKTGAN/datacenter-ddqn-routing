"""Recompute joint-policy features/Q/actions and summarize TCP paired runs."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from joint_policy import encode_candidate, load_model


def replay(result, checkpoint):
    model = load_model(checkpoint)
    expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if expected != result['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    counts, physical_checks, max_feature_error, max_q_error = 0, 0, 0.0, 0.0
    previous_etas, previous_progress = {}, {}
    config = result['configuration']
    scale = result.get('input_normalization',{}).get('equivalent_byte_and_eta_scale',1.0)
    conversion = config['link_mbit']/8/12.5*scale
    specifications = result['specifications']
    final_flows = result['flows']
    for decision in result['decisions']:
        observed = {flow['fid']:flow for flow in decision['observation']}
        independent = decision.get('observation_timing') == 'after admission/fault repair, before voluntary action'
        etas, progress = {}, {}
        if independent:
            for fid,flow in observed.items():
                for target,available in enumerate(decision['available_paths']):
                    if not available:
                        continue
                    path_bytes = flow['remaining_bytes']+sum(other['remaining_bytes'] for other in observed.values()
                                                             if other['fid']!=fid and other['path']==target)
                    host_bytes = flow['remaining_bytes']+sum(other['remaining_bytes'] for other in observed.values()
                                                             if other['fid']!=fid and other['host']==flow['host'])
                    etas[fid,target] = max(path_bytes*8/(config['link_mbit']*1e6),
                                          host_bytes*8/(config['access_mbit']*1e6))*conversion
            for group in {flow['group'] for flow in observed.values() if flow['group'] is not None}:
                remaining = sum(flow['remaining_bytes'] for flow in observed.values() if flow['group']==group)
                total = sum(flow['size_bytes'] for flow in specifications if flow['group']==group)
                progress[group] = 1-remaining/total
        if not decision['scores']:
            previous_etas,previous_progress = etas,progress
            continue
        reconstructed = {}
        for candidate in decision['scores']:
            features = encode_candidate(**candidate['encoder_inputs'])
            if independent:
                fid,target = candidate['action'] or decision['scores'][0]['action']
                flow = observed[fid]
                group = flow['group']
                members = [item for item in specifications if item['group']==group]
                active_members = [item for item in observed.values() if item['group']==group]
                old_eta,target_eta = etas[fid,flow['path']],etas[fid,target]
                other_eta = max((etas[item['fid'],item['path']] for item in active_members if item['fid']!=fid),default=0)
                inputs = dict(old_eta=old_eta,target_eta=target_eta,other_eta=other_eta,
                              remaining_mb=flow['remaining_bytes']/1e6*scale,
                              group_remaining_mb=sum(item['remaining_bytes'] for item in active_members)/1e6*scale,
                              group_total_mb=sum(item['size_bytes'] for item in members)/1e6*scale,
                              budget_remaining=decision['remaining_budget']+int(decision['action'] is not None),
                              budget_total=config['budget'],is_group=True,keep=candidate['action'] is None,
                              history=dict(previous_old_eta=previous_etas.get((fid,flow['path']),old_eta),
                                           previous_target_eta=previous_etas.get((fid,target),target_eta),
                                           group_completed_member_fraction=1-len(active_members)/len(members),
                                           group_unfinished_member_fraction=len(active_members)/len(members),
                                           previous_group_progress=previous_progress.get(group,progress[group]),
                                           group_age_quanta=(decision['elapsed_s']-min(item['start_s'] for item in final_flows if item['group']==group))*conversion,
                                           since_move_quanta=(decision['elapsed_s']-flow['last_move_s'])*conversion,
                                           is_group_tail=old_eta>=other_eta,
                                           telemetry_age_quanta=(decision['elapsed_s']-flow['report_elapsed_s'])*conversion,
                                           active_group_count=len(progress)))
                physical_features = encode_candidate(**inputs)
                physical_error = max(abs(a-b) for a,b in zip(features,physical_features))
                if physical_error > 1e-12:
                    raise ValueError(f'Feature mismatch versus observed receiver/path state: {physical_error}')
                physical_checks += 1
            max_feature_error = max(max_feature_error, max(abs(a-b) for a,b in zip(features,candidate['features'])))
            q_value = model.score(features)
            max_q_error = max(max_q_error, abs(q_value-candidate['q']))
            action = tuple(candidate['action']) if candidate['action'] else None
            if action is not None and not decision['available_paths'][action[1]]:
                raise ValueError('Candidate contains a down path')
            reconstructed[action] = features
            counts += 1
        expected_action = model.action(reconstructed)
        actual_action = tuple(decision['action']) if decision['action'] else None
        if expected_action != actual_action:
            raise ValueError('Recorded action does not match frozen model')
        previous_etas,previous_progress = etas,progress
    if max_feature_error > 1e-12 or max_q_error > 1e-10:
        raise ValueError('Replay divergence')
    if counts == 0:
        raise ValueError('No learned decisions were recorded in this run')
    return dict(candidate_scores_checked=counts,independent_receiver_state_checks=physical_checks,
                max_feature_error=max_feature_error, max_q_error=max_q_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    rows, by_seed, replay_checks, source_hashes = [], defaultdict(dict), {}, set()
    for path in sorted(args.directory.glob('seed*_*.json')):
        result = json.loads(path.read_text(encoding='utf-8'))
        source_hashes.add(json.dumps(result.get('implementation_sha256'),sort_keys=True))
        if result['policy'].startswith('ddqn'):
            replay_checks[path.name] = replay(result,args.checkpoint)
        if result['voluntary_moves'] > result['configuration']['budget']:
            raise ValueError('Budget exceeded')
        for flow in result['flows']:
            if (flow['done_s'] is not None) != (flow['received'] == flow['size_bytes']):
                raise ValueError('Completion differs from receiver byte counts')
        row = {key:result[key] for key in ('policy','seed','workload_sha256','mean_cct_s','max_cct_s',
                                          'unfinished_flows','unfinished_coflows','voluntary_moves','fault_repairs')}
        row.update(result['control'])
        scored = [decision for decision in result['decisions'] if decision['scores']]
        ages = [decision['elapsed_s']-flow['report_elapsed_s'] for decision in result['decisions']
                for flow in decision['observation'] if flow['report_elapsed_s'] is not None]
        foreground_fct = [flow['done_s']-flow['start_s'] for flow in result['flows']
                          if flow['group'] is not None and flow['done_s'] is not None]
        row.update(decisions_with_candidates=len(scored),
                   mean_foreground_fct_s=mean(foreground_fct) if not result['unfinished_coflows'] else None,
                   max_foreground_fct_s=max(foreground_fct) if not result['unfinished_coflows'] else None,
                   keep_decisions=sum(decision['action'] is None for decision in scored),
                   candidate_scores=sum(len(decision['scores']) for decision in scored),
                   actual_mean_telemetry_age_s=mean(ages) if ages else None,
                   actual_max_telemetry_age_s=max(ages) if ages else None,
                   moves_after_receiver_completed=sum(action.get('receiver_already_completed',False)
                                                      for action in result['actions'] if action['reason']=='voluntary'))
        row['file'] = str(path)
        rows.append(row)
        by_seed[result['seed']][result['policy']] = result
    if len(source_hashes) != 1:
        raise ValueError('Controller/inference source changed across formal runs')
    pairs = []
    for seed, policies in by_seed.items():
        if set(policies) != {'group_rule','group_reserve','admission_only','ddqn','ddqn_service_normalized'}:
            raise ValueError(f'Missing policy for seed {seed}')
        if len({r['workload_sha256'] for r in policies.values()}) != 1:
            raise ValueError('Paired input mismatch')
        for key in ('spines','hosts_per_leaf','groups','link_mbit','access_mbit','interval','delay','budget',
                    'cooldown','min_remaining_bytes','gain_threshold','fault_at','restore_at','timeout'):
            if len({r['configuration'][key] for r in policies.values()}) != 1:
                raise ValueError(f'Paired configuration mismatch: {key}')
        complete = all(result['unfinished_coflows']==0 for result in policies.values())
        pairs.append(dict(seed=seed,all_completed=complete,
                          ddqn_minus_rule_max_cct_s=policies['ddqn']['max_cct_s']-policies['group_rule']['max_cct_s'] if complete else None,
                          ddqn_minus_reserve_max_cct_s=policies['ddqn']['max_cct_s']-policies['group_reserve']['max_cct_s'] if complete else None,
                          ddqn_minus_admission_max_cct_s=policies['ddqn']['max_cct_s']-policies['admission_only']['max_cct_s'] if complete else None,
                          normalized_minus_raw_max_cct_s=policies['ddqn_service_normalized']['max_cct_s']-policies['ddqn']['max_cct_s'] if complete else None,
                          normalized_minus_rule_max_cct_s=policies['ddqn_service_normalized']['max_cct_s']-policies['group_rule']['max_cct_s'] if complete else None))
    summaries = {}
    for policy in ('group_rule','group_reserve','admission_only','ddqn','ddqn_service_normalized'):
        selected = [row for row in rows if row['policy']==policy]
        summaries[policy] = {key:mean(row[key] for row in selected) if all(row[key] is not None for row in selected) else None for key in
                             ('mean_cct_s','max_cct_s','mean_foreground_fct_s','max_foreground_fct_s',
                              'unfinished_flows','unfinished_coflows','voluntary_moves',
                              'fault_repairs','online_openflow_calls','online_openflow_writes',
                              'mean_controller_cpu_ms','p95_controller_wall_ms','max_controller_wall_ms',
                              'inference_p95_ms','decisions_with_candidates','keep_decisions','candidate_scores',
                              'actual_mean_telemetry_age_s','actual_max_telemetry_age_s','moves_after_receiver_completed')}
    report = dict(rows=rows,policy_means=summaries,pairs=pairs,replay_checks=replay_checks,
                  interpretation='Frozen fluid-trained policy on TCP. Paired workload and event schedules, not identical realized TCP trajectories. Four coflows per run: report mean and max CCT, not P95.')
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summaries,indent=2))


if __name__ == '__main__':
    main()
