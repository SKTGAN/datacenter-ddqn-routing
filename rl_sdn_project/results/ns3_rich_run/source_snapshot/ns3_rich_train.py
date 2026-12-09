"""Frozen multi-scenario real ns-3 BC / DDQN study. Earlier studies stay read-only."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

import ns3_finetune as io
from coflow_joint_v2 import json_hash
from ns3_reward_aligned import build_aligned_transitions
from ns3_rich_learning import RichLearner,RichScorer,bc_metrics,calibrate_bc_bias
from ns3_rich_policy import FEATURES,RichPolicy

HERE=Path(__file__).resolve().parent
SOURCES=['ns3_rich_train.py','ns3_rich_learning.py','ns3_rich_policy.py','ns3_rich_controller.py',
    'ns3_rich_episode.py','ns3_rich_patch.py','ns3_rich_observer.inc','coflow_joint_v2.py',
    'ns3_finetune.py','ns3_reward_aligned.py','joint_policy.py','ns3_joint_adapter.py','prolet_smoke.py']
RL_VARIANTS=('scratch_ddqn','bc_ddqn')


def write_json(path,value):
    """Commit complete JSON records, including curves, across interrupted runs."""
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def case(name,scenario,delay=6,lag=1,bandwidth=100,groups=8,width=4):
    return dict(name=name,scenario=scenario,delay_us=int(delay*1000),observation_delay_us=int(lag*1000),
        bandwidth_gbps=bandwidth,groups=groups,flows_per_group=width,short_flows=64,phase_us=8000,
        period_us=1000,horizon_ms=200,payload_size_bytes=9000,long_min_mb=40,long_max_mb=130)


TRAIN_CASES=[case('stationary_d3_l0','stationary',3,0),case('stationary_d6_l1','stationary',6,1),
    case('migrating_d3_l1','migrating_hotspot',3,1),case('migrating_d6_l2','migrating_hotspot',6,2),
    case('mixed_d3_l0','mixed_bursts',3,0),case('mixed_d6_l2','mixed_bursts',6,2),
    case('incast_d6_l0','incast',6,0),case('incast_d6_l1','incast',6,1)]
OOD_CASES=[case('migrating_50G','migrating_hotspot',6,1,50),
    case('mixed_200G','mixed_bursts',6,1,200),case('long_background','long_background',6,1),
    case('migrating_width8','migrating_hotspot',6,1,100,8,8),
    case('mixed_groups12','mixed_bursts',6,1,100,12,4),
    case('mixed_control12ms','mixed_bursts',12,1),case('migrating_telemetry4ms','migrating_hotspot',6,4),
    case('incast_50G_lag2ms','incast',6,2,50)]
TEACHER=dict(policy='rich_rule',budget=24,cooldown_us=3000,rule_threshold_ms=0.,legacy_gain_fraction=.18)
RULE_GRID=[dict(name='rich_b24_c3_t0',**TEACHER),
    dict(name='rich_b2_c3_t0',**{**TEACHER,'budget':2}),
    dict(name='rich_b6_c3_t0',**{**TEACHER,'budget':6}),
    dict(name='rich_b24_c6_t0',**{**TEACHER,'cooldown_us':6000}),
    dict(name='rich_b24_c3_t0p5',**{**TEACHER,'rule_threshold_ms':.5}),
    dict(name='rich_b6_c6_t0p5',**{**TEACHER,'budget':6,'cooldown_us':6000,'rule_threshold_ms':.5}),
    *[dict(name=name,policy='legacy_rule',budget=budget,cooldown_us=cool,rule_threshold_ms=0.,legacy_gain_fraction=gain)
      for name,budget,cool,gain in [('legacy_b24_c3_g018',24,3000,.18),('legacy_b2_c3_g018',2,3000,.18),
        ('legacy_b6_c3_g018',6,3000,.18),('legacy_b24_c3_g06',24,3000,.6),('legacy_b6_c6_g035',6,6000,.35)]]]


def write_gzip(path,value):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as handle:json.dump(value,handle,allow_nan=False)


def read_gzip(path):
    with gzip.open(path,'rt',encoding='utf-8') as handle:return json.load(handle)


def fingerprint(root,python,distro):
    code="""import pathlib,hashlib,json,sys
r=pathlib.Path(sys.argv[1]); names=['scratch/network-load-balance.cc','src/point-to-point/model/switch-node.h','src/point-to-point/model/switch-node.cc','src/point-to-point/model/switch-mmu.h','src/point-to-point/model/switch-mmu.cc']
print(json.dumps({'binary_sha256':hashlib.sha256((r/'build/scratch/network-load-balance').read_bytes()).hexdigest(),'patched_source_sha256':{n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in names}}))
"""
    result=subprocess.run(io.wsl_command(distro,[python,'-c',code,root]),capture_output=True,text=True,encoding='utf-8',check=True)
    return json.loads(result.stdout)


def create_protocol(output,args):
    smoke=args.smoke
    train_cases=TRAIN_CASES[:2] if smoke else TRAIN_CASES
    seeds=[7] if smoke else [7,13,29]
    legacy={str(seed):str((HERE/f'results/ns3_reward_aligned_run/aligned_reward_seed{seed}/final_model.json').resolve()) for seed in seeds}
    frozen=dict(version='rich-bc-ddqn-study-v1',scope='smoke' if smoke else 'frozen final protocol',
        ns3_root=args.ns3_root,python_wsl=args.python_wsl,distro=args.distro,
        train_cases=train_cases,ood_cases=OOD_CASES,training_seeds=seeds,
        teacher_trace_seeds=list(range(7600,7604) if smoke else range(9300,9420)),
        training_trace_seeds=list(range(7610,7616) if smoke else range(9000,9240)),
        validation_trace_seeds=[] if smoke else list(range(10000,10008)),
        test_trace_seeds=[] if smoke else list(range(11000,11024)),
        ood_trace_seeds=[] if smoke else list(range(12000,12024)),
        case_assignment='train and teacher episode i -> train_cases[i%8]; val i->case i; test/OOD i->case floor(i/3)',
        teacher=TEACHER,rule_grid=RULE_GRID,teacher_episodes=4 if smoke else 120,
        training_episodes=6 if smoke else 240,rl_variants=list(RL_VARIANTS),
        rollout_batch=3,rollout_semantics='Three independent episodes use the same pre-batch checkpoint and their predefined individual epsilons; after all finish, append and update in episode-index order, eight updates each. Identical for scratch and BC warmstart.',
        gradient_updates_per_episode=8,batch_size=32,replay_capacity=8192,target_sync_updates=40,
        learning_rate=.0003,optimizer='Adam fresh at every RL initialization; Huber; global norm clip10',
        epsilon=dict(start=.35,end=.05,schedule='linear over fixed training episodes'),
        gamma=1.,reward='Exact actual coflow-alive interval / (actual group count * 10ms), no request penalty; -.15/unfinished group at common case cutoff',
        reward_identity='prefix+sum rewards=-capped_mean_CCT_ms/10-.15*unfinished_groups',
        reward_causality='FCT and actual start timestamps are post-episode labels only; frozen Controller features read delayed online telemetry only',
        bc_updates=32 if smoke else 2000,bc_batch_menus=16,
        bc_sampling='8 teacher KEEP + 8 teacher MOVE menus with replacement when both exist; otherwise uniform real examples',
        bc_loss='Variable-menu softmax cross entropy, teacher action label; no fabricated labels',
        bc_calibration='One global output-bias shift to mean teacher exact return; must preserve every demonstration argmax',
        bc_cost='Shared120 extra true teacher episodes; BC-only and BC+DDQN use bit-identical calibrated BC checkpoint. Scratch has no teacher training.',
        validation_checkpoints=[] if smoke else [0,60,120,180,240],
        model_selection='No checkpoint or training-seed selection; final240 always used, curves are observational only',
        model=dict(dimensions=[56,128,64,1],parameters=15617,features=list(FEATURES),prior_weight=0.),
        candidate_menu='Shared open hash-capped32 migrations + KEEP, no positive-gain mask, no rule sorting; KEEP wins exact ties',
        control=dict(budget=24,cooldown_us=3000,min_remaining_bytes=2000000,candidate_limit=32),
        legacy_reference_models=legacy,legacy_reference_sha256={key:io.sha(path) for key,path in legacy.items()},
        legacy_reference_scope='Prior24-dimensional60-episode checkpoints through rich common menu and feature prefix; external transfer reference, not a matched capacity ablation or original-controller replay',
        baseline_policies=['fecmp','hold','teacher_fixed','rich_rule_validation_selected','rich_rule_full_menu','legacy_rule_validation_selected','prolet_4us'],
        full_menu_rule='candidate_limit4096; reuse cap32 validation-selected rich-rule parameters; compare on validation to choose primary reference, no extra parameter search',
        prolet_gap_us=4,prolet_parameter_source='Independent earlier validation calibration; no new test-driven tuning',
        rule_selection='Per rule family, validation lexicographic unfinished groups, unfinished flows, capped meanCCT, fewer requests, fixed config order',
        statistical_unit='Paired physical traffic traces, with condition/trace clustering and separate trained-model seed variance',
        primary_metric='Mean CCT with unfinished counts ranked first; capped mean CCT also reported',
        source_sha256={name:io.sha(HERE/name) for name in SOURCES},
        simulator=fingerprint(args.ns3_root,args.python_wsl,args.distro),
        process_workers=args.workers,max_parallel_model_pipelines=min(6,args.workers),
        threads=dict(OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,OMP_NUM_THREADS=1))
    output.mkdir(parents=True,exist_ok=False);(output/'source_snapshot').mkdir()
    for name in SOURCES:(output/'source_snapshot'/name).write_bytes((HERE/name).read_bytes())
    write_json(output/'protocol.json',frozen)
    write_json(output/'environment.json',dict(python=sys.version,numpy=np.__version__,command=sys.argv,protocol_sha256=json_hash(frozen)))
    return frozen


def episode(output,model,seed,condition,frozen,policy='rich_ddqn',rule=None,epsilon=0.,exploration_seed=0):
    for name,digest in frozen['source_sha256'].items():
        if io.sha(HERE/name)!=digest:raise RuntimeError('Frozen source changed: '+name)
    output.parent.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():
        cached=io.read_json(output/'summary.json')
        assert cached['seed']==seed and cached['scenario']==condition['scenario']
        assert cached['binary_sha256']==frozen['simulator']['binary_sha256']
        assert cached['patched_source_sha256']==frozen['simulator']['patched_source_sha256']
        assert cached['model_sha256']==(io.sha(model) if model is not None else None)
        assert cached['policies'][policy]['returncode']==0
        assert cached['policies'][policy]['status']!='failed'
        cached['runner_wall_seconds']=cached['policies'][policy]['simulation_wall_s']
        cached['reused_completed_episode']=True
        return cached
    if output.exists():
        index=1
        while output.with_name(output.name+f'_incomplete_attempt{index}').exists():index+=1
        backup=output.with_name(output.name+f'_incomplete_attempt{index}')
        assert output.resolve().parent==backup.resolve().parent
        output.rename(backup)
    args=[frozen['python_wsl'],io.linux_path(HERE/'ns3_rich_episode.py'),frozen['ns3_root'],
          '--output',io.linux_path(output),'--seed',str(seed),'--policy',policy,
          '--epsilon',str(epsilon),'--exploration-seed',str(exploration_seed)]
    if model is not None:args+=['--model',io.linux_path(model)]
    for name,value in condition.items():
        if name!='name':args+=['--'+name.replace('_','-'),str(value)]
    config={**frozen['control'],**(rule or {})}
    for name in ['budget','cooldown_us','min_remaining_bytes','rule_threshold_ms','legacy_gain_fraction','candidate_limit']:
        if name in config:args+=['--'+name.replace('_','-'),str(config[name])]
    if policy=='prolet':args+=['--prolet-gap-us',str(frozen['prolet_gap_us'])]
    started=time.perf_counter()
    with output.with_name(output.name+'_runner.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(io.wsl_command(frozen['distro'],['env','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','OMP_NUM_THREADS=1',*args]),
            stdout=log,stderr=subprocess.STDOUT,timeout=900)
    if result.returncode:raise RuntimeError(f'Rich episode failed: {output}')
    measured=io.read_json(output/'summary.json')
    for key in ['binary_sha256','patched_source_sha256']:
        assert measured[key]==frozen['simulator'][key],f'Simulator changed: {key}'
    assert measured['payload_size_bytes']==condition['payload_size_bytes']
    assert measured['nominal_bandwidth_bps']==condition['bandwidth_gbps']*10**9
    assert measured['observation_delay_us']==condition['observation_delay_us']
    assert measured['simulated_actuation_delay_us']==condition['delay_us']
    if model is not None:assert measured['model_sha256']==io.sha(model)
    metrics=measured['policies'][policy]
    if metrics['status']=='failed' or metrics['returncode']:raise RuntimeError(f'Invalid simulator result: {output}')
    assert 0<metrics['max_serialized_packet_bytes']<=metrics['device_mtu_bytes']
    measured['runner_wall_seconds']=time.perf_counter()-started
    return measured


def actual_intervals(folder,measured,policy):
    rows=io.read_json(folder/'manifest.json')['flows']
    port_s=defaultdict(lambda:10000);port_d=defaultdict(lambda:100);mapping={};groups=defaultdict(list)
    for row in rows:
        mapping[(row['src'],row['dst'],port_s[row['src']],port_d[row['dst']])]=row['fid']
        port_s[row['src']]+=1;port_d[row['dst']]+=1
        if row['coflow'] is not None:groups[row['coflow']].append(row['fid'])
    base=folder/policy
    starts={};complete={}
    for line in (base/'flow_starts.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);starts[row['fid']]=row['time_ns']
    for line in (base/'trace_out_fct.txt').read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        row=list(map(int,line.split()));fid=mapping[tuple(row[:4])]
        assert starts.get(fid,row[5])==row[5]
        starts[fid]=row[5];complete[fid]=row[5]+row[6]
    cutoff=2_000_000_000+measured['simulation_horizon_ms']*1_000_000
    intervals=[]
    for gid,members in sorted(groups.items()):
        assert all(fid in starts for fid in members),'Missing actual coflow start'
        done=all(fid in complete for fid in members)
        start=min(starts[fid] for fid in members)
        end=max(complete[fid] for fid in members) if done else cutoff
        assert start<=end<=cutoff
        intervals.append(dict(group=gid,members=members,start_ns=start,end_ns=end,completed=done))
    metrics=measured['policies'][policy]
    assert len(intervals)==metrics['coflows'] and len(intervals)>0
    assert sum(not row['completed'] for row in intervals)==metrics['unfinished_coflows']
    capped=sum((row['end_ns']-row['start_ns'])/1e6 for row in intervals)/len(intervals)
    assert abs(capped-metrics['capped_mean_cct_ms'])<1e-9
    terminal=cutoff if metrics['unfinished'] else metrics['last_completion_ns']
    return intervals,terminal


def experiences(folder,measured,policy,learner=None):
    intervals,terminal=actual_intervals(folder,measured,policy)
    rows=[json.loads(line) for line in (folder/policy/'decisions.jsonl').read_text(encoding='utf-8').splitlines() if line]
    decisions=[row for row in rows if row['candidates'] and row['time_ns']<=terminal]
    transitions,identity=build_aligned_transitions(decisions,intervals,terminal,measured['policies'][policy]['unfinished_coflows'])
    if learner is not None:
        for row,decision in zip(transitions,decisions):
            learner.replay.append((row['features'],row['reward'],row['next_candidates'],row['bootstrap_discount']))
            learner.collect_features([item['features'] for item in decision['candidates']])
    record=dict(actual_group_intervals=intervals,terminal_ns=terminal,unique_new_transitions=len(transitions),
        requests=sum(row['choice'] is not None for row in decisions),holds=sum(row['choice'] is None for row in decisions),
        decisions=len(decisions),**identity,transitions=transitions)
    write_gzip(folder/'training_transitions.json.gz',record)
    return decisions,transitions,{key:value for key,value in record.items() if key not in ['actual_group_intervals','transitions']}


def teacher_job(output,frozen,index):
    seed=frozen['teacher_trace_seeds'][index];condition=frozen['train_cases'][index%len(frozen['train_cases'])]
    folder=output/'teacher'/f'episode{index:03d}_{condition["name"]}_seed{seed}'
    measured=episode(folder,None,seed,condition,frozen,'rich_rule',frozen['teacher'])
    decisions,transitions,identity=experiences(folder,measured,'rich_rule')
    examples=[];future_return=0.
    for decision,transition in reversed(list(zip(decisions,transitions))):
        future_return+=transition['reward']
        assert decision['choice']==decision['teacher_action'],'Fixed threshold-zero teacher must use its causal argmax'
        target=next(i for i,item in enumerate(decision['candidates']) if item['action']==decision['choice'])
        examples.append(dict(features=[item['features'] for item in decision['candidates']],target_index=target,
            teacher_action=decision['choice'],exact_return=future_return,trace_seed=seed,
            condition=condition['name'],time_ns=decision['time_ns']))
    examples.reverse()
    return examples,dict(episode=index,trace_seed=seed,condition=condition['name'],directory=str(folder.relative_to(output)),
        metrics=measured['policies']['rich_rule'],trace_sha256=measured['trace_sha256'],**identity)


def collect_teacher(output,frozen,workers):
    manifest=output/'bc_dataset_manifest.json'
    if manifest.exists():
        record=io.read_json(manifest)
        assert record['sha256']==io.sha(output/'bc_dataset.json.gz')
        assert record['episodes']==frozen['teacher_episodes']
        return
    jobs=[];examples=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(teacher_job,output,frozen,index) for index in range(len(frozen['teacher_trace_seeds']))]
        for future in as_completed(futures):
            data,record=future.result();examples+=data;jobs.append(record)
            write_json(output/'teacher_log.json',jobs)
            print(f'teacher {len(jobs)}/{frozen["teacher_episodes"]}, menus {len(examples)}',flush=True)
    examples.sort(key=lambda row:(row['trace_seed'],row['time_ns']))
    assert examples
    path=output/'bc_dataset.json.gz';write_gzip(path,examples)
    write_json(output/'bc_dataset_manifest.json',dict(sha256=io.sha(path),episodes=len(jobs),examples=len(examples),
        keep=sum(row['teacher_action'] is None for row in examples),move=sum(row['teacher_action'] is not None for row in examples),
        source_split='training only',trace_seeds=frozen['teacher_trace_seeds']))


def train_bc(output,frozen,seed):
    data=read_gzip(output/'bc_dataset.json.gz');dataset_hash=io.sha(output/'bc_dataset.json.gz')
    rng=np.random.default_rng(seed);model=RichScorer(rng)
    initial=json_hash(model.payload({}));folder=output/f'bc_only_seed{seed}'
    if (folder/'bc_training.json').exists():
        result=io.read_json(folder/'bc_training.json')['summary']
        assert result['file_sha256']==io.sha(folder/'final_model.json')
        assert result['dataset_sha256']==dataset_hash and result['bc_updates']==frozen['bc_updates']
        return result
    folder.mkdir(exist_ok=True)
    keep=[i for i,row in enumerate(data) if row['teacher_action'] is None]
    move=[i for i,row in enumerate(data) if row['teacher_action'] is not None]
    curve=[]
    for update in range(frozen['bc_updates']):
        if keep and move:
            indices=[keep[int(rng.integers(len(keep)))] for _ in range(8)]+[move[int(rng.integers(len(move)))] for _ in range(8)]
        else:indices=rng.integers(len(data),size=frozen['bc_batch_menus']).tolist()
        stats=model.bc_update([data[i] for i in indices])
        if (update+1)%400==0 or update+1==frozen['bc_updates']:
            metrics,_=bc_metrics(model,data);curve.append(dict(update=update+1,**stats,metrics=metrics))
            print(f'BC seed{seed} {update+1}/{frozen["bc_updates"]} accuracy{metrics["top1_accuracy"]:.4f}',flush=True)
    calibration=calibrate_bc_bias(model,data)
    metadata=dict(protocol_sha256=json_hash(frozen),variant='bc_only',training_seed=seed,
        bc_updates=frozen['bc_updates'],rl_updates=0,dataset_sha256=dataset_hash,
        initial_parameter_sha256=initial,final_parameter_sha256=json_hash(model.payload({})),
        calibration=calibration,bc_metrics=calibration['after'],sampling=frozen['bc_sampling'])
    final=folder/'final_model.json';write_json(final,model.payload(metadata))
    portable=RichPolicy(io.read_json(final));probe=data[0]['features']
    np.testing.assert_allclose(list(portable.scores({i:v for i,v in enumerate(probe)}).values()),model.forward(probe),atol=1e-10,rtol=1e-10)
    result=dict(checkpoint=str(final.relative_to(output)),file_sha256=io.sha(final),**metadata)
    write_json(folder/'bc_training.json',dict(summary=result,curve=curve))
    return result


def evaluation_job(output,frozen,phase,label,model,seed,condition,policy='rich_ddqn',rule=None):
    folder=output/phase/f'{label}_{condition["name"]}_seed{seed}'
    measured=episode(folder,model,seed,condition,frozen,policy,rule)
    return dict(policy=label,adapter_policy=policy,trace_seed=seed,condition=condition['name'],
        model_sha256=measured['model_sha256'],trace_sha256=measured['trace_sha256'],
        topology_sha256=measured['topology_sha256'],directory=str(folder.relative_to(output)),
        physical_condition=condition,**measured['policies'][policy])


def checkpoint_validation(output,frozen,folder,label,model,episode_number):
    rows=[]
    with ThreadPoolExecutor(max_workers=frozen['rollout_batch']) as pool:
        futures=[pool.submit(evaluation_job,output,frozen,str(folder.relative_to(output)/f'validation_ep{episode_number:03d}'),
            label,model,seed,frozen['train_cases'][index]) for index,seed in enumerate(frozen['validation_trace_seeds'])]
        for future in as_completed(futures):rows.append(future.result())
    rows.sort(key=lambda row:row['trace_seed'])
    return dict(episode=episode_number,checkpoint_sha256=io.sha(model),rows=rows)


def save_resume_state(folder,learner,completed,initial_file_hash,protocol_hash):
    arrays=lambda values:[value.tolist() for value in values]
    state=dict(completed=completed,initial_file_hash=initial_file_hash,protocol_sha256=protocol_hash,
        online_weights=arrays(learner.online.weights),online_biases=arrays(learner.online.biases),
        target_weights=arrays(learner.target.weights),target_biases=arrays(learner.target.biases),
        adam_moments=arrays(learner.online.moments),adam_variances=arrays(learner.online.variances),
        adam_steps=learner.online.steps,updates=learner.updates,rng_state=learner.rng.bit_generator.state,
        feature_min=learner.feature_min.tolist(),feature_max=learner.feature_max.tolist(),
        feature_sum=learner.feature_sum.tolist(),feature_count=learner.feature_count,
        initial_parameter_sha256=learner.initial_hash)
    temporary=folder/'resume_state.tmp.json.gz'
    write_gzip(temporary,state)
    temporary.replace(folder/'resume_state.json.gz')


def load_resume_state(folder,learner,frozen):
    state=read_gzip(folder/'resume_state.json.gz')
    assert state['protocol_sha256']==json_hash(frozen)
    for key,target in [('online_weights','weights'),('online_biases','biases')]:
        setattr(learner.online,target,[np.asarray(row) for row in state[key]])
    for key,target in [('target_weights','weights'),('target_biases','biases')]:
        setattr(learner.target,target,[np.asarray(row) for row in state[key]])
    learner.online.moments=[np.asarray(row) for row in state['adam_moments']]
    learner.online.variances=[np.asarray(row) for row in state['adam_variances']]
    learner.online.steps=state['adam_steps'];learner.updates=state['updates']
    learner.rng.bit_generator.state=state['rng_state']
    for key in ['feature_min','feature_max','feature_sum']:setattr(learner,key,np.asarray(state[key]))
    learner.feature_count=state['feature_count'];learner.initial_hash=state['initial_parameter_sha256']
    curve=io.read_json(folder/'learning_curve.json')[:state['completed']]
    for index,row in enumerate(curve):
        run=folder/f'episode{index+1:03d}_{row["condition"]}_seed{row["trace_seed"]}'
        transitions=read_gzip(run/'training_transitions.json.gz')['transitions']
        for item in transitions:learner.replay.append((item['features'],item['reward'],item['next_candidates'],item['bootstrap_discount']))
    assert learner.updates==state['completed']*frozen['gradient_updates_per_episode']
    return state,curve


def train_rl(output,frozen,variant,seed):
    learner=RichLearner(seed,variant,frozen['replay_capacity'])
    folder=output/f'{variant}_seed{seed}'
    if (folder/'training_summary.json').exists():
        result=io.read_json(folder/'training_summary.json')
        assert result['final_file_sha256']==io.sha(folder/'final_model.json')
        assert result['episodes']==frozen['training_episodes']
        assert result['updates']==frozen['training_episodes']*frozen['gradient_updates_per_episode']
        return result
    folder.mkdir(exist_ok=True);(folder/'checkpoints').mkdir(exist_ok=True)
    initial=folder/'checkpoints/episode000.json'
    if variant=='bc_ddqn':
        source=output/f'bc_only_seed{seed}/final_model.json'
        initial.write_bytes(source.read_bytes());learner.load_initial_payload(io.read_json(initial))
        assert io.sha(initial)==io.sha(source)
    else:write_json(initial,learner.payload(dict(protocol_sha256=json_hash(frozen),training_episodes=0)))
    initial_file_hash=io.sha(initial);curve=[];validations=[];total=0;started=time.perf_counter();completed=0
    if (folder/'resume_state.json.gz').exists():
        state,curve=load_resume_state(folder,learner,frozen)
        assert state['initial_file_hash']==initial_file_hash
        completed=state['completed'];total=curve[-1]['total_collected_transitions']
        if (folder/'validation_curve.json').exists():validations=io.read_json(folder/'validation_curve.json')
    if 0 in frozen['validation_checkpoints'] and not any(row['episode']==0 for row in validations):
        validations.append(checkpoint_validation(output,frozen,folder,f'{variant}_seed{seed}',initial,0))
        write_json(folder/'validation_curve.json',validations)
    if completed in frozen['validation_checkpoints'] and completed>0 and not any(row['episode']==completed for row in validations):
        checkpoint=folder/'checkpoints'/f'episode{completed:03d}.json'
        write_json(checkpoint,learner.payload(dict(protocol_sha256=json_hash(frozen),training_episodes=completed)))
        validations.append(checkpoint_validation(output,frozen,folder,f'{variant}_seed{seed}',checkpoint,completed))
        write_json(folder/'validation_curve.json',validations)
    batch_size=frozen['rollout_batch']
    for batch_start in range((completed//batch_size)*batch_size,frozen['training_episodes'],batch_size):
        indices=list(range(max(completed,batch_start),min(batch_start+batch_size,frozen['training_episodes'])))
        if not indices:continue
        behaviour=folder/'checkpoints'/f'behaviour_batch{batch_start:03d}.json'
        if not behaviour.exists():
            assert completed<=batch_start,'A partially resumed batch must retain its behaviour snapshot'
            if batch_start==0:behaviour.write_bytes(initial.read_bytes())
            else:write_json(behaviour,learner.payload(dict(protocol_sha256=json_hash(frozen),training_episodes=batch_start,
                initial_checkpoint_sha256=initial_file_hash,fresh_rl_optimizer=True)))
        behaviour_hash=io.sha(behaviour)
        collected={}
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            jobs={}
            for index in indices:
                trace_seed=frozen['training_trace_seeds'][index]
                condition=frozen['train_cases'][index%len(frozen['train_cases'])]
                epsilon=.35-.30*index/max(1,frozen['training_episodes']-1)
                run=folder/f'episode{index+1:03d}_{condition["name"]}_seed{trace_seed}'
                jobs[index]=(pool.submit(episode,run,behaviour,trace_seed,condition,frozen,
                    epsilon=epsilon,exploration_seed=seed*100000+index),run,condition,trace_seed,epsilon)
            for index in indices:
                future,run,condition,trace_seed,epsilon=jobs[index]
                collected[index]=(future.result(),run,condition,trace_seed,epsilon)
        for index in indices:
            measured,run,condition,trace_seed,epsilon=collected[index]
            assert measured['model_sha256']==behaviour_hash
            _,_,evidence=experiences(run,measured,'rich_ddqn',learner)
            total+=evidence['unique_new_transitions']
            if not learner.replay:raise RuntimeError('No authentic replay for fixed RL update budget')
            loss=learner.learn(frozen['gradient_updates_per_episode'],frozen['batch_size'])
            curve.append(dict(episode=index+1,condition=condition['name'],trace_seed=trace_seed,
                behaviour_batch_start=batch_start,behaviour_checkpoint_sha256=behaviour_hash,
                epsilon=epsilon,loss=loss,gradient_updates=learner.updates,replay_size=len(learner.replay),
                total_collected_transitions=total,**learner.online.last_statistics,**evidence,
                metrics=measured['policies']['rich_ddqn'],trace_sha256=measured['trace_sha256']))
            write_json(folder/'learning_curve.json',curve)
            save_resume_state(folder,learner,index+1,initial_file_hash,json_hash(frozen))
            print(f'{variant} seed{seed} ep{index+1}/{frozen["training_episodes"]} '
                  f'cappedCCT{measured["policies"]["rich_ddqn"]["capped_mean_cct_ms"]:.3f} '
                  f'updates{learner.updates} transitions{total}',flush=True)
            if index+1 in frozen['validation_checkpoints']:
                checkpoint=folder/'checkpoints'/f'episode{index+1:03d}.json'
                write_json(checkpoint,learner.payload(dict(protocol_sha256=json_hash(frozen),training_episodes=index+1)))
                before=learner.updates
                validations.append(checkpoint_validation(output,frozen,folder,f'{variant}_seed{seed}',checkpoint,index+1))
                assert learner.updates==before
                write_json(folder/'validation_curve.json',validations)
    assert learner.updates==frozen['training_episodes']*frozen['gradient_updates_per_episode']
    final=folder/'final_model.json';write_json(final,learner.payload(dict(protocol_sha256=json_hash(frozen),
        training_episodes=len(curve),total_collected_transitions=total,initial_checkpoint_sha256=initial_file_hash,
        fresh_rl_optimizer=True)))
    result=dict(variant=variant,training_seed=seed,episodes=len(curve),updates=learner.updates,
        collected_transitions=total,checkpoint=str(final.relative_to(output)),initial_checkpoint_sha256=initial_file_hash,
        initial_parameter_sha256=learner.initial_hash,final_parameter_sha256=json_hash(learner.online.payload({})),
        final_file_sha256=io.sha(final),elapsed_seconds=time.perf_counter()-started)
    write_json(folder/'training_summary.json',result)
    return result


def validate_rules(output,frozen,workers):
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(evaluation_job,output,frozen,'rule_validation',rule['name'],None,seed,
            frozen['train_cases'][index],rule['policy'],rule)
            for rule in frozen['rule_grid'] for index,seed in enumerate(frozen['validation_trace_seeds'])]
        for future in as_completed(futures):
            rows.append(future.result());write_json(output/'rule_validation_partial.json',rows)
            print(f'rule validation {len(rows)}/{len(futures)}',flush=True)
    choices={};scores=[]
    for order,rule in enumerate(frozen['rule_grid']):
        values=[row for row in rows if row['policy']==rule['name']]
        objective=[sum(row['unfinished_coflows'] for row in values),sum(row['unfinished'] for row in values),
            sum(row['capped_mean_cct_ms'] for row in values)/len(values),
            sum(row['proposals_submitted'] for row in values)/len(values),order]
        scores.append(dict(rule=rule,objective=objective))
    for family in ['rich_rule','legacy_rule']:
        choices[family]=min((row for row in scores if row['rule']['policy']==family),key=lambda row:row['objective'])
    full_rule={**choices['rich_rule']['rule'],'candidate_limit':4096}
    extra=[('rich_rule_full_menu','rich_rule',full_rule),('fecmp','fecmp',None),
           ('hold','hold',dict(budget=0)),('prolet_4us','prolet',None)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(evaluation_job,output,frozen,'rule_validation',name,None,seed,
            frozen['train_cases'][index],policy,rule)
            for name,policy,rule in extra for index,seed in enumerate(frozen['validation_trace_seeds'])]
        for future in as_completed(futures):rows.append(future.result())
    references={
        'rich_rule_validation_selected':choices['rich_rule']['rule']['name'],
        'legacy_rule_validation_selected':choices['legacy_rule']['rule']['name'],
        'teacher_fixed':frozen['rule_grid'][0]['name'],
        **{name:name for name,_,_ in extra}}
    reference_scores=[]
    for name,label in references.items():
        values=[row for row in rows if row['policy']==label]
        objective=[sum(row['unfinished_coflows'] for row in values),sum(row['unfinished'] for row in values),
            sum(row['capped_mean_cct_ms'] for row in values)/len(values)]
        reference_scores.append(dict(policy=name,objective=objective))
    write_json(output/'rule_selection.json',dict(choices=choices,scores=scores,
        reference_scores=reference_scores,primary_reference=min(reference_scores,key=lambda row:row['objective'])['policy'],
        selection_split='validation only',frozen_before_test=True))
    write_json(output/'rule_validation_results.json',rows)


def test_jobs(output,frozen,phase):
    choices=io.read_json(output/'rule_selection.json')['choices']
    settings=frozen['train_cases'] if phase=='test' else frozen['ood_cases']
    trace_seeds=frozen['test_trace_seeds'] if phase=='test' else frozen['ood_trace_seeds']
    rich=choices['rich_rule']['rule'];legacy=choices['legacy_rule']['rule']
    policies=[('fecmp',None,'fecmp',None),('hold',None,'hold',dict(budget=0)),
        ('teacher_fixed',None,'rich_rule',frozen['teacher']),
        ('rich_rule_full_menu',None,'rich_rule',{**rich,'candidate_limit':4096}),
        ('legacy_rule_validation_selected',None,'legacy_rule',legacy),
        ('prolet_4us',None,'prolet',None)]
    same_teacher={k:v for k,v in rich.items() if k!='name'}==frozen['teacher']
    if not same_teacher:policies.append(('rich_rule_validation_selected',None,'rich_rule',rich))
    for variant in ['scratch_ddqn','bc_only','bc_ddqn','legacy24_reference']:
        for seed in frozen['training_seeds']:
            model=Path(frozen['legacy_reference_models'][str(seed)]) if variant=='legacy24_reference' else output/f'{variant}_seed{seed}/final_model.json'
            policies.append((f'{variant}_seed{seed}',model,'rich_ddqn',None))
    jobs=[]
    for label,model,policy,rule in policies:
        for index,trace_seed in enumerate(trace_seeds):
            condition=settings[index//3]
            jobs.append((output,frozen,phase,label,model,trace_seed,condition,policy,rule))
    return jobs,same_teacher


def evaluate_split(output,frozen,phase,workers):
    jobs,same_teacher=test_jobs(output,frozen,phase)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(evaluation_job,*job) for job in jobs]
        for future in as_completed(futures):
            row=future.result()
            if '_seed' in row['policy']:row['training_seed']=int(row['policy'].split('_seed')[-1])
            rows.append(row);write_json(output/f'{phase}_partial.json',rows)
            print(f'rich {phase} {len(rows)}/{len(jobs)}',flush=True)
    if same_teacher:
        rows += [{**row,'policy':'rich_rule_validation_selected','same_run_as':'teacher_fixed'}
                 for row in rows if row['policy']=='teacher_fixed']
    write_json(output/f'{phase}_results.json',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ns3-root',default='/home/sktgan/coflow-prolet-repro/ns-3.19-rich')
    parser.add_argument('--python-wsl',default='/home/sktgan/coflow-prolet-repro/rich-venv/bin/python')
    parser.add_argument('--distro',default='Ubuntu')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--phase',choices=['freeze','teacher','bc','train','rules','test','ood','all'],default='all')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();output=args.output.resolve()
    frozen=io.read_json(output/'protocol.json') if (output/'protocol.json').exists() else create_protocol(output,args)
    if args.phase in ['teacher','all']:collect_teacher(output,frozen,args.workers)
    if args.phase in ['bc','all']:
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(train_bc,output,frozen,seed) for seed in frozen['training_seeds']]
            for future in as_completed(futures):
                rows.append(future.result());write_json(output/'bc_summaries.json',rows)
    if args.phase in ['train','all']:
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(train_rl,output,frozen,variant,seed) for variant in RL_VARIANTS for seed in frozen['training_seeds']]
            for future in as_completed(futures):
                rows.append(future.result());write_json(output/'training_summaries.json',rows)
    if frozen['scope']!='smoke':
        if args.phase in ['rules','all']:validate_rules(output,frozen,args.workers)
        if args.phase in ['test','all']:evaluate_split(output,frozen,'test',args.workers)
        if args.phase in ['ood','all']:evaluate_split(output,frozen,'ood',args.workers)


if __name__=='__main__':main()
