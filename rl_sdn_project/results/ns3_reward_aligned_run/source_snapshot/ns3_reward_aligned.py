"""Paired real-packet reward ablation with an exact mean-CCT objective.

All frozen earlier experiments and adapters are imported read-only. Future flow
completion records are used only as training reward labels after each episode,
never as decision features. Both reward variants have the same training budget.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

import ns3_finetune as old
from coflow_joint_v2 import json_hash
from joint_policy import JointPolicy

HERE=Path(__file__).resolve().parent
VARIANTS=('old_reward','aligned_reward')
SOURCES=[*old.SOURCE_FILES,'ns3_reward_aligned.py']


def exact_group_intervals(folder,measured):
    """Actual application intervals, reconstructed after the episode is over."""
    rows=old.read_json(folder/'manifest.json')['flows']
    sport=defaultdict(lambda:10000)
    dport=defaultdict(lambda:100)
    mapping={}
    groups=defaultdict(list)
    for row in rows:
        mapping[(row['src'],row['dst'],sport[row['src']],dport[row['dst']])]=row['fid']
        sport[row['src']]+=1
        dport[row['dst']]+=1
        if row['coflow'] is not None:groups[row['coflow']].append(row['fid'])
    starts={}; complete={}
    policy=folder/'joint_ddqn'
    for line in (policy/'trace_out_fct.txt').read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        values=list(map(int,line.split()))
        fid=mapping[tuple(values[:4])]
        starts[fid]=values[5]
        complete[fid]=values[5]+values[6]
    for line in (policy/'run.log').read_text(encoding='utf-8').splitlines():
        if not line.startswith('JOINT_OBS '):continue
        obs=json.loads(line[len('JOINT_OBS '):])
        for flow in obs['flows']:
            fid=flow['fid']; started=flow['start_ns']
            if fid in starts:assert starts[fid]==started
            starts[fid]=started
    cutoff=2_000_000_000+measured['simulation_horizon_ms']*1_000_000
    intervals=[]
    for gid,members in sorted(groups.items()):
        missing=[fid for fid in members if fid not in starts]
        if missing:raise RuntimeError(f'Missing actual start timestamp for group {gid}, flows {missing}')
        done=all(fid in complete for fid in members)
        start=min(starts[fid] for fid in members)
        end=max(complete[fid] for fid in members) if done else cutoff
        assert start<=end<=cutoff
        intervals.append(dict(group=gid,members=members,start_ns=start,end_ns=end,
                              completed=done,capped_duration_ms=(end-start)/1e6))
    metrics=measured['policies']['joint_ddqn']
    assert len(intervals)==metrics['coflows']==4
    completed=[row['capped_duration_ms'] for row in intervals if row['completed']]
    assert len(intervals)-len(completed)==metrics['unfinished_coflows']
    if completed:
        assert abs(sum(completed)/len(completed)-metrics['mean_cct_ms'])<1e-10
    terminal_ns=cutoff if metrics['unfinished'] else metrics['last_completion_ns']
    assert terminal_ns is not None
    return intervals,terminal_ns


def integrated_group_ns(intervals,low,high):
    return sum(max(0,min(high,row['end_ns'])-max(low,row['start_ns'])) for row in intervals)


def build_aligned_transitions(decisions,intervals,terminal_ns,unfinished_groups):
    """Exact integral partition; no feature construction or simulator calls."""
    denominator=len(intervals)*10*1_000_000
    transitions=[]
    for index,decision in enumerate(decisions):
        following=decisions[index+1] if index+1<len(decisions) else None
        end=following['time_ns'] if following else terminal_ns
        duration=integrated_group_ns(intervals,decision['time_ns'],end)
        penalty=.15*unfinished_groups if following is None else 0.
        reward=-duration/denominator-penalty
        chosen=next(row for row in decision['candidates'] if row['action']==decision['choice'])
        transitions.append(dict(time_ns=decision['time_ns'],next_time_ns=end,
            choice=decision['choice'],features=chosen['features'],reward=reward,
            next_candidates=[row['features'] for row in following['candidates']] if following else [],
            bootstrap_discount=1. if following else 0.,elapsed_ms=(end-decision['time_ns'])/1e6,
            exact_active_group_duration_ns=duration,unfinished_penalty=penalty,
            terminal=following is None))
    start=min(row['start_ns'] for row in intervals)
    first=decisions[0]['time_ns'] if decisions else terminal_ns
    prefix_ns=integrated_group_ns(intervals,start,first)
    prefix_reward=-prefix_ns/denominator
    total_duration=sum(row['end_ns']-row['start_ns'] for row in intervals)
    objective=-total_duration/denominator-.15*unfinished_groups
    # Empty-decision episodes have no experience; the entire objective is prefix.
    no_decision_terminal_penalty=-.15*unfinished_groups if not decisions else 0.
    reconstructed=prefix_reward+sum(row['reward'] for row in transitions)+no_decision_terminal_penalty
    error=abs(reconstructed-objective)
    assert error<1e-12,(reconstructed,objective,error)
    return transitions,dict(prefix_duration_ns=prefix_ns,prefix_reward=prefix_reward,
        total_active_group_duration_ns=total_duration,capped_mean_cct_ms=total_duration/len(intervals)/1e6,
        exact_full_objective=objective,reconstructed_full_objective=reconstructed,
        objective_identity_abs_error=error,no_decision_terminal_penalty=no_decision_terminal_penalty)


def collect_episode(folder,measured,learner,variant):
    intervals,terminal_ns=exact_group_intervals(folder,measured)
    if variant=='old_reward':
        evidence=old.collect_episode(folder,measured,learner)
        full=old.read_json(folder/'replay_transitions.json')
        full['reward_variant']=variant
        full['actual_group_intervals']=intervals
        old.write_json(folder/'replay_transitions.json',full)
        return evidence
    metrics=measured['policies']['joint_ddqn']
    observations=[json.loads(line) for line in (folder/'joint_ddqn/decisions.jsonl').read_text(encoding='utf-8').splitlines() if line]
    decisions=[row for row in observations if row['candidates'] and row['time_ns']<=terminal_ns]
    transitions,identity=build_aligned_transitions(decisions,intervals,terminal_ns,metrics['unfinished_coflows'])
    for row,decision in zip(transitions,decisions):
        learner.replay.append((row['features'],row['reward'],row['next_candidates'],row['bootstrap_discount']))
        values=np.asarray([item['features'] for item in decision['candidates']])
        learner.feature_min=np.minimum(learner.feature_min,values.min(axis=0))
        learner.feature_max=np.maximum(learner.feature_max,values.max(axis=0))
        learner.feature_sum+=values.sum(axis=0)
        learner.feature_count+=len(values)
    holds=sum(row['choice'] is None for row in decisions)
    evidence=dict(reward_variant=variant,terminal_ns=terminal_ns,decision_count=len(decisions),
        unique_new_transitions=len(transitions),holds=holds,requests=len(decisions)-holds,
        applied=metrics['route_changes_applied'],proposals=metrics['proposals_submitted'],
        hold_fraction=holds/max(1,len(decisions)),empty_episode=not decisions,**identity)
    old.write_json(folder/'replay_transitions.json',dict(**evidence,actual_group_intervals=intervals,transitions=transitions))
    return evidence


def create_protocol(output,args):
    frozen=old.read_json(HERE/'results/ns3_finetune_final/protocol.json')
    frozen.update(experiment='Real-packet reward alignment, paired old-vs-exact objective',
        scope='smoke' if args.smoke else 'frozen reward-ablation protocol',
        training_seeds=[7] if args.smoke else [7,13,29],
        training_trace_seeds=list(range(7700,7702) if args.smoke else range(8300,8360)),
        validation_trace_seeds=[] if args.smoke else list(range(8400,8406)),
        test_trace_seeds=[] if args.smoke else list(range(8500,8510)),
        training_episodes=2 if args.smoke else 60,reward_variants=list(VARIANTS),
        reward=dict(
            old_reward='Original .995/ms SMDP; -.012/request; -.002 observed active-group-ms; terminal -.3ln(1+meanCCT/10)-.15unfinished',
            aligned_reward='gamma=1; exact active-group interval integral divided by (4 groups * 10 ms); no request penalty and no duplicate terminal CCT penalty; terminal -.15 per unfinished group',
            identity='sum transition rewards + decision-before-prefix = -capped_mean_CCT_ms/10 - .15*unfinished_groups',
            unfinished='Each unfinished coflow ends at common 100 ms cutoff; actual start from FCT or JOINT_OBS; no invented actual timestamps',
            causality='Final completions are retrospective reward labels only; online features and menu stay frozen'),
        gamma_per_ms={'old_reward':.995,'aligned_reward':1.},
        prior_experiment='ns3_finetune_final retained; test-diagnosed reward misalignment motivated a fresh independent split, no reuse of old test for tuning',
        final_checkpoint='Both variants, all three seeds after 60 episodes/480 updates; no seed/checkpoint selection',
        test_policies=['fecmp','prolet','joint_hold','joint_rule_b24','joint_rule_validation_selected']+
            [f'{variant}_seed{seed}' for variant in VARIANTS for seed in [7,13,29]]+
            [f'source_seed{seed}' for seed in [7,13,29]],
        source_sha256={name:old.sha(HERE/name) for name in SOURCES},
        ns3_root=args.ns3_root,distro=args.distro,simulator=old.fingerprint(args.ns3_root,args.distro))
    output.mkdir(parents=True,exist_ok=False)
    (output/'source_snapshot').mkdir()
    for name in SOURCES:(output/'source_snapshot'/name).write_bytes((HERE/name).read_bytes())
    old.write_json(output/'protocol.json',frozen)
    old.write_json(output/'environment.json',dict(python=sys.version,numpy=np.__version__,command=sys.argv,
        frozen_protocol_sha256=json_hash(frozen),adapter_file_sha256=old.sha(HERE/'ns3_joint_adapter.py')))
    return frozen


def train_seed(output,frozen,variant,seed):
    initial=Path(frozen['initial_models'][str(seed)])
    assert old.sha(initial)==frozen['initial_model_file_sha256'][str(seed)]
    learner=old.load_initial(seed,initial)
    folder=output/f'{variant}_seed{seed}'
    folder.mkdir();(folder/'checkpoints').mkdir()
    (folder/'initial_fluid_checkpoint.json').write_bytes(initial.read_bytes())
    curve=[];total_transitions=0
    started=time.perf_counter()
    for episode,trace_seed in enumerate(frozen['training_trace_seeds']):
        epsilon=.35-.30*episode/max(1,frozen['training_episodes']-1)
        metadata=dict(protocol_sha256=json_hash(frozen),completed_training_episodes=episode,
            initial_fluid_file_sha256=old.sha(initial),fresh_optimizer=True,reward_variant=variant)
        checkpoint=folder/'checkpoints'/f'before_episode{episode+1:03d}.json'
        payload=learner.payload(metadata) if learner.feature_count else learner.online.payload(metadata)
        old.write_json(checkpoint,payload)
        run_dir=folder/f'episode{episode+1:03d}_trace{trace_seed}'
        measured=old.simulator_episode(run_dir,checkpoint,trace_seed,frozen,
            epsilon=epsilon,exploration_seed=seed*100000+episode)
        evidence=collect_episode(run_dir,measured,learner,variant)
        total_transitions+=evidence['unique_new_transitions']
        if not learner.replay:
            old.write_json(folder/'blocked_empty_replay.json',evidence)
            raise RuntimeError('No authentic transitions; cannot fabricate fixed gradient updates')
        loss=learner.learn(frozen['gradient_updates_per_episode'],frozen['batch_size'])
        curve.append(dict(episode=episode+1,trace_seed=trace_seed,epsilon=epsilon,loss=loss,
            gradient_updates=learner.updates,replay_size=len(learner.replay),
            total_collected_transitions=total_transitions,**learner.online.last_statistics,**evidence,
            metrics=measured['policies']['joint_ddqn'],trace_sha256=measured['trace_sha256'],
            deployed_model_sha256=measured['model_sha256'],wall_seconds=measured['runner_wall_seconds']))
        old.write_json(folder/'learning_curve.json',curve)
        print(f'{variant} seed{seed} ep{episode+1}/{frozen["training_episodes"]} '
              f'CCT{measured["policies"]["joint_ddqn"]["mean_cct_ms"]:.4f} '
              f'updates{learner.updates} transitions{total_transitions} loss{loss:.6f}',flush=True)
    assert learner.updates==frozen['training_episodes']*frozen['gradient_updates_per_episode']
    final=folder/'final_model.json'
    old.write_json(final,learner.payload(dict(protocol_sha256=json_hash(frozen),reward_variant=variant,
        training_episodes=len(curve),initial_fluid_file_sha256=old.sha(initial),fresh_optimizer=True,
        total_collected_transitions=total_transitions,domain='Real author ns-3, 9000 B payload, 6 ms control actuation')))
    portable=JointPolicy(old.read_json(final));probes=[row[0] for row in list(learner.replay)[:32]]
    np.testing.assert_allclose([portable.score(item) for item in probes],learner.online.forward(probes),atol=1e-10,rtol=1e-10)
    summary=dict(reward_variant=variant,training_seed=seed,checkpoint=str(final.relative_to(output)),
        episodes=len(curve),updates=learner.updates,collected_transitions=total_transitions,
        initial_parameter_sha256=learner.initial_hash,final_parameter_sha256=json_hash(learner.online.payload({})),
        initial_file_sha256=old.sha(initial),final_file_sha256=old.sha(final),elapsed_seconds=time.perf_counter()-started)
    old.write_json(folder/'training_summary.json',summary)
    return summary


def evaluate_test(output,frozen,workers):
    selected=old.read_json(output/'rule_selection.json')['budget']
    initial=Path(frozen['initial_models']['7'])
    jobs=[]
    baselines=[('fecmp','fecmp',24),('prolet','prolet',24),('joint_hold','joint_hold',0),('joint_rule_b24','joint_rule',24)]
    if selected!=24:baselines.append(('joint_rule_validation_selected','joint_rule',selected))
    for label,policy,budget in baselines:
        for seed in frozen['test_trace_seeds']:jobs.append((label,policy,budget,initial,seed))
    for variant in [*VARIANTS,'source']:
        for seed in frozen['training_seeds']:
            model=Path(frozen['initial_models'][str(seed)]) if variant=='source' else output/f'{variant}_seed{seed}/final_model.json'
            for trace in frozen['test_trace_seeds']:jobs.append((f'{variant}_seed{seed}','joint_ddqn',24,model,trace))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(old.evaluation_job,output,frozen,'test',*job) for job in jobs]
        for future in as_completed(futures):
            row=future.result()
            if '_seed' in row['policy']:row['training_seed']=int(row['policy'].split('_seed')[-1])
            rows.append(row);old.write_json(output/'test_partial.json',rows)
            print(f'reward-ablation test {len(rows)}/{len(jobs)}',flush=True)
    if selected==24:
        rows += [{**row,'policy':'joint_rule_validation_selected','same_run_as':'joint_rule_b24'}
                 for row in rows if row['policy']=='joint_rule_b24']
    old.write_json(output/'test_results.json',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--phase',choices=['freeze','train','validation','test','all'],default='all')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--ns3-root',default='/home/sktgan/coflow-prolet-repro/ns-3.19-joint')
    parser.add_argument('--distro',default='Ubuntu')
    args=parser.parse_args();output=args.output.resolve()
    frozen=old.read_json(output/'protocol.json') if (output/'protocol.json').exists() else create_protocol(output,args)
    if args.phase in ['train','all']:
        summaries=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(train_seed,output,frozen,variant,seed)
                     for variant in VARIANTS for seed in frozen['training_seeds']]
            for future in as_completed(futures):
                summaries.append(future.result());old.write_json(output/'training_summaries.json',summaries)
    if frozen['scope']!='smoke':
        if args.phase in ['validation','all']:old.evaluate(output,frozen,'validation',args.workers)
        if args.phase in ['test','all']:evaluate_test(output,frozen,args.workers)


if __name__=='__main__':main()
