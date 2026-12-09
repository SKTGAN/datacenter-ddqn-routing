"""One reproducible measured-state ns-3 episode, isolated from frozen earlier runs.

The root Controller owns features/action scoring. This runner owns traffic,
physical topology, IPC, raw observations, actual actuation logs and outcomes.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time

from prolet_smoke import upstream_template, TOPO
from ns3_joint_adapter import generate_trace as legacy_trace, load_trace, summarize
from ns3_rich_controller import Controller


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_trace(args,output):
    if args.trace:
        path,rows=load_trace(args.trace.resolve(),output)
        for row in rows: row.setdefault('tenant',row['coflow']%3 if row.get('coflow') is not None else 3)
        return path,dict(flows=rows,scenario='provided_trace',declared_job_membership=True)
    if args.scenario=='legacy':
        path,rows=legacy_trace(output,args.seed,args.groups*args.flows_per_group)
        for row in rows: row['tenant']=row['coflow']%3 if row.get('coflow') is not None else 3
        return path,dict(flows=rows,scenario='legacy',declared_job_membership=True)
    rng=random.Random(args.seed); rows=[]
    phases=min(4,args.groups); initial_leaf=args.seed%8
    for group in range(args.groups):
        phase=group%phases
        hot=(initial_leaf+3*phase)%8
        if args.scenario in ('stationary','long_background'):
            hot=initial_leaf
        start=2.+(phase*args.phase_us + (group//phases)*200)/1e6
        if args.scenario=='stationary': start=2.+(group%2)*.0002
        tenant=group%3
        if args.scenario=='mixed_bursts' and tenant==2: start+=.001
        for member in range(args.flows_per_group):
            source_leaf=hot
            target_leaf=(hot+3+group%3)%8
            if args.scenario=='mixed_bursts':
                source_leaf=hot if member%3 else (hot+member+1)%8
                target_leaf=(initial_leaf+4+phase)%8
                if source_leaf==target_leaf: source_leaf=(source_leaf+1)%8
            elif args.scenario=='incast':
                source_leaf=(group+member)%7; target_leaf=7
            src=source_leaf*16+(group*args.flows_per_group+member)%16
            dst=target_leaf*16+((member%2) if args.scenario=='incast' else (group*7+member*3)%16)
            low,high=args.long_min_mb,args.long_max_mb
            if args.scenario=='long_background': low,high=max(low,80),max(high,160)
            if args.scenario=='mixed_bursts':
                mid=(low+high)/2
                if tenant==0: high=mid
                elif tenant==1: low=mid
            size=int(rng.uniform(low,high)*1e6)
            rows.append(dict(src=src,dst=dst,priority=3,bytes=size,start_s=start,
                             coflow=group,tenant=tenant,phase=phase,traffic_class='grouped_elephant'))
    duration=max(args.phase_us*phases,15000)/1e6
    for _ in range(args.short_flows):
        src=rng.randrange(128); dst=rng.randrange(128)
        while dst//16==src//16: dst=rng.randrange(128)
        size=rng.choice([16000,64000,256000,1000000])
        rows.append(dict(src=src,dst=dst,priority=3,bytes=size,start_s=2.+rng.random()*duration,
                         coflow=None,tenant=3,phase=None,traffic_class='independent_short'))
    if args.scenario=='long_background':
        for i in range(8):
            src=(initial_leaf*16+i)%128; dst=((initial_leaf+4)%8)*16+i
            rows.append(dict(src=src,dst=dst,priority=3,bytes=int(rng.uniform(80,160)*1e6),
                             start_s=2.+rng.random()*.001,coflow=None,tenant=3,phase=0,traffic_class='independent_long'))
    rows.sort(key=lambda row:row['start_s'])
    for fid,row in enumerate(rows): row['fid']=fid
    trace=output/'matched_trace.txt'
    trace.write_text(str(len(rows))+'\n'+''.join(
        f"{r['src']} {r['dst']} {r['priority']} {r['bytes']} {r['start_s']:.9f}\n" for r in rows),encoding='ascii')
    # Parse the actual written decimal times back into the manifest; actual
    # simulator starts are separately logged and may differ by one ns.
    for row in rows: row['start_s']=float(f"{row['start_s']:.9f}")
    manifest=dict(flows=rows,scenario=args.scenario,declared_job_membership=True,
                  groups=args.groups,flows_per_group=args.flows_per_group,phase_us=args.phase_us,
                  physical_byte_scaling=1,time_scaling_with_bandwidth=False,
                  tenant_semantics='logical tenants sharing priority 3; no isolation or QoS guarantee')
    if args.scenario=='mixed_bursts':
        midpoint=(args.long_min_mb+args.long_max_mb)/2
        manifest['tenant_profiles']={'0':dict(size_mb=[args.long_min_mb,midpoint],arrival_offset_ms=0),
            '1':dict(size_mb=[midpoint,args.long_max_mb],arrival_offset_ms=0),
            '2':dict(size_mb=[args.long_min_mb,args.long_max_mb],arrival_offset_ms=1),
            '3':dict(traffic='independent short background')}
    return trace,manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ns3_root',type=Path); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model','--checkpoint',type=Path); p.add_argument('--trace',type=Path)
    p.add_argument('--policy',choices=['fecmp','prolet','rich_ddqn','rich_rule','legacy_rule','hold'],default='rich_rule')
    p.add_argument('--scenario',choices=['stationary','migrating_hotspot','mixed_bursts','incast','long_background','legacy'],default='mixed_bursts')
    p.add_argument('--seed',type=int,default=7793); p.add_argument('--exploration-seed',type=int,default=0)
    p.add_argument('--groups',type=int,default=8); p.add_argument('--flows-per-group',type=int,default=4)
    p.add_argument('--short-flows',type=int,default=96); p.add_argument('--phase-us',type=int,default=8000)
    p.add_argument('--long-min-mb',type=float,default=40); p.add_argument('--long-max-mb',type=float,default=130)
    p.add_argument('--bandwidth-gbps',type=int,choices=[50,100,200],default=100)
    p.add_argument('--payload-size-bytes',type=int,default=9000); p.add_argument('--period-us',type=int,default=1000)
    p.add_argument('--observation-delay-us',type=int,default=1000); p.add_argument('--delay-us',type=int,default=6000)
    p.add_argument('--horizon-ms',type=int,default=150); p.add_argument('--budget',type=int,default=24)
    p.add_argument('--min-remaining-bytes',type=int,default=2000000); p.add_argument('--cooldown-us',type=int,default=3000)
    p.add_argument('--epsilon',type=float,default=0); p.add_argument('--timeout',type=int,default=240)
    p.add_argument('--rule-threshold-ms',type=float,default=0); p.add_argument('--legacy-gain-fraction',type=float,default=.18)
    p.add_argument('--candidate-limit',type=int,default=32)
    p.add_argument('--prolet-gap-us','--prolet-lower-bound-us',type=float,default=1)
    args=p.parse_args()
    if not 0<=args.epsilon<=1: p.error('epsilon outside [0,1]')
    if args.groups<1 or args.flows_per_group<1 or args.short_flows<0 or args.phase_us<0: p.error('invalid scenario counts/timing')
    if args.period_us<=0 or args.observation_delay_us<0 or args.delay_us<0: p.error('invalid telemetry/control delay')
    if not 0<args.long_min_mb<=args.long_max_mb or not 1<=args.payload_size_bytes<=65000: p.error('invalid physical sizes')
    if args.policy=='rich_ddqn' and not args.model: p.error('rich_ddqn requires --model')
    root=args.ns3_root.resolve(); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    trace,manifest=make_trace(args,output); rows=manifest['flows']
    if max(r['start_s'] for r in rows)>=2+args.horizon_ms/1000: raise ValueError('Flow arrival exceeds common horizon')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    Path(str(trace)+'.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    model=None
    if args.model:
        model=output/'deployed_checkpoint.json'; model.write_bytes(args.model.read_bytes())
    topology=output/f'leaf_spine_128_100G_OS2_physical{args.bandwidth_gbps}G.txt'
    topology.write_text((root/'config'/f'{TOPO}.txt').read_text().replace('100Gbps',f'{args.bandwidth_gbps}Gbps'))
    topology_lines=topology.read_text().splitlines(); expected_links=int(topology_lines[0].split()[2])
    # The author's topology has explanatory text after its declared edge rows;
    # ns-3 reads exactly link_num edges and so does this physical-rate audit.
    physical_edges=[line.split() for line in topology_lines[2:2+expected_links]]
    if any(len(edge)!=5 for edge in physical_edges): raise ValueError('Malformed physical link row')
    physical_rates=[int(edge[2][:-4])*10**9 for edge in physical_edges if edge[2].endswith('Gbps')]
    if len(physical_edges)!=expected_links or len(physical_rates)!=expected_links or set(physical_rates)!={args.bandwidth_gbps*10**9}:
        raise ValueError('Physical topology does not match requested homogeneous rate or link count')
    binary=root/'build/scratch/network-load-balance'
    source_names=['scratch/network-load-balance.cc','src/point-to-point/model/switch-node.h',
                  'src/point-to-point/model/switch-node.cc','src/point-to-point/model/switch-mmu.h',
                  'src/point-to-point/model/switch-mmu.cc']
    python_names=['ns3_rich_episode.py','ns3_rich_patch.py','ns3_rich_observer.inc','ns3_rich_controller.py',
                  'ns3_rich_policy.py','joint_policy.py','ns3_joint_adapter.py','prolet_smoke.py']
    for name in python_names: (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    result=dict(schema='ns3-rich-episode-v1',policy=args.policy,scenario=args.scenario,seed=args.seed,
        manifest_sha256=digest(output/'manifest.json'),trace_sha256=digest(trace),flow_count=len(rows),
        nominal_bandwidth_bps=args.bandwidth_gbps*10**9,payload_size_bytes=args.payload_size_bytes,
        physical_link_count=expected_links,physical_link_rates_bps=sorted(set(physical_rates)),
        physical_link_rate_counts=dict(Counter(physical_rates)),
        physical_access_link_count=sum(int(e[0])<128 or int(e[1])<128 for e in physical_edges),
        prolet_dynamic_lower_bound_us=args.prolet_gap_us,
        observation_period_us=args.period_us,observation_delay_us=args.observation_delay_us,
        simulated_actuation_delay_us=args.delay_us,simulation_horizon_ms=args.horizon_ms,
        topology_sha256=digest(topology),binary_sha256=digest(binary),model_sha256=digest(model) if model else None,
        patched_source_sha256={name:digest(root/name) for name in source_names},
        python_source_sha256={name:digest(output/name) for name in python_names},policies={},
        telemetry_semantics=dict(queue_bytes='device egress queue total across priorities',
          tx_dequeued_bytes='cumulative serialized bytes dequeued by switch, all forwarded queues',
          tx_wire_bytes='actual source-NIC data PhyTxBegin bytes including headers and retransmissions',
          next_seq='QP next sequence, may rewind; not cumulative transmission',
          payload_generated_bytes='QP payload bytes generated, including retransmission generation',
          qp_rate_bps='current DCQCN sender rate limit, not measured throughput',
          host_cnp='cumulative host receiver notifications, ECN/OoO reasons may overlap',
          pfc_rx='device received pause/resume events across priorities',
          time_ns='observation delivery/decision time',sample_time_ns='actual telemetry capture time',
          pending='current command state at delivery, not stale sampled queue state'))
    (output/'author_adapter.patch').write_text(subprocess.check_output(['git','diff','--',*source_names],cwd=root,text=True),encoding='utf-8')
    template=upstream_template(root); rates=(20,50,100,200,250,400)
    maps={name:'6 '+' '.join(f'{r*10**9} {v}' for r in rates) for name,v in [('kmax_map',400),('kmin_map',100),('pmax_map',.2)]}
    mode={'fecmp':0,'prolet':10}.get(args.policy,11)
    folder=output/args.policy; folder.mkdir()
    finish=2+args.horizon_ms/1000
    config=template.format(id='RICH',topo=TOPO,flow='RICH',qlen_mon_start=2,qlen_mon_end=finish,
      sw_monitoring_interval=100000,flowgen_start_time=2,flowgen_stop_time=finish,load=80,buffer_size=9,
      lb_mode=mode,cwh_tx_expiry_time=1000,cwh_extra_reply_deadline=4,cwh_default_voq_waiting_time=400,
      cwh_path_pause_time=16,cwh_extra_voq_flush_time=64,enabled_pfc=1,enabled_irn=0,enabled_reroute=1,
      threshold=500000,cc_mode=1,ai=40,hai=100,dctcp_ai=1000,has_win=0,var_win=0,fast_react=0,mi=0,
      int_multi=1,ewma_gain=.00390625,**maps)
    config=config.replace('config/RICH.txt',str(trace)).replace(f'config/{TOPO}.txt',str(topology))
    config=re.sub(r'mix/output/RICH/RICH',str(folder/'trace'),config)
    config=re.sub(r'(?m)^PACKET_PAYLOAD_SIZE[^\n]*',f'PACKET_PAYLOAD_SIZE {args.payload_size_bytes}',config)
    config=re.sub(r'(?m)^RANDOM_SEED[^\n]*',f'RANDOM_SEED {args.seed}',config)
    if not re.search(r'(?m)^RANDOM_SEED\s',config): config+=f'\nRANDOM_SEED {args.seed}\n'
    conf=folder/'config.txt'; conf.write_text(config)
    controller_config=dict(policy='hold' if args.policy in ('fecmp','prolet') else args.policy,native_policy=args.policy,
        epsilon=args.epsilon,seed=args.exploration_seed,exploration_seed=args.exploration_seed,budget=args.budget,
        control_delay_ns=args.delay_us*1000,telemetry_delay_ns=args.observation_delay_us*1000,
        nominal_bps=args.bandwidth_gbps*10**9,min_remaining_bytes=args.min_remaining_bytes,cooldown_ns=args.cooldown_us*1000)
    controller_config.update(rule_threshold_ms=args.rule_threshold_ms,legacy_gain_fraction=args.legacy_gain_fraction,
                             candidate_limit=args.candidate_limit)
    (folder/'controller_config.json').write_text(json.dumps(controller_config,indent=2)+'\n')
    env=dict(os.environ,LD_LIBRARY_PATH=str(root/'build')+':'+os.environ.get('LD_LIBRARY_PATH',''),
        RICH_PERIOD_NS=str(args.period_us*1000),RICH_CONTROL_DELAY_NS=str(args.delay_us*1000),
        RICH_TELEMETRY_DELAY_NS=str(args.observation_delay_us*1000),RICH_HORIZON_NS=str(int(finish*1e9)),
        PROLET_TIMEOUT_LB_NS=str(int(args.prolet_gap_us*1000)))
    ctrl=Controller(model,manifest,controller_config,folder)
    started=time.monotonic(); observations=0; requested=0; applied=0; rejections=Counter(); starts={}; error=None
    with (folder/'run.log').open('w',encoding='utf-8') as log, \
         gzip.open(folder/'raw_observations.jsonl.gz','wt',encoding='utf-8',compresslevel=1) as raw, \
         (folder/'actuations.jsonl').open('w') as actions,(folder/'dispatch.jsonl').open('w') as dispatch, \
         (folder/'flow_starts.jsonl').open('w') as startlog:
        process=subprocess.Popen([str(binary),str(conf)],cwd=root,env=env,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        watchdog=threading.Timer(args.timeout,process.kill); watchdog.start()
        try:
            for line in process.stdout:
                if line.startswith('JOINT_OBS '):
                    text=line[len('JOINT_OBS '):]; raw.write(text)
                    obs=json.loads(text); observations+=1
                    choice=ctrl.observe(obs)
                    if choice is None: reply='-1 -1 -1\n'
                    else:
                        if len(choice)!=3: raise ValueError('Controller must return (fid,old_port,new_port)')
                        reply=' '.join(str(int(x)) for x in choice)+'\n'; requested+=1
                    dispatch.write(json.dumps(dict(time_ns=obs['time_ns'],sample_time_ns=obs['sample_time_ns'],
                        pending=obs['pending'],command=choice))+'\n')
                    process.stdin.write(reply); process.stdin.flush()
                else:
                    log.write(line)
                    if line.startswith('JOINT_APPLY '):
                        event=json.loads(line[len('JOINT_APPLY '):]); ctrl.on_apply(event)
                        actions.write(json.dumps(event)+'\n'); applied+=int(event['applied'])
                        if not event['applied']: rejections[event['reason']]+=1
                    elif line.startswith('RICH_FLOW_START '):
                        event=json.loads(line[len('RICH_FLOW_START '):]); starts[event['fid']]=event['time_ns']
                        startlog.write(json.dumps(event)+'\n')
            code=process.wait(timeout=10)
            if code: raise RuntimeError(f'simulator returned {code}')
        except Exception as exc:
            error=repr(exc)
        finally:
            watchdog.cancel()
            if process.poll() is None: process.kill(); process.wait()
            ctrl.close()
    measured=summarize(folder,rows)
    measured.update(simulation_wall_s=time.monotonic()-started,returncode=process.returncode,
        status='failed' if error else 'incomplete' if measured['unfinished'] else 'completed',
        observation_count=observations,proposals_submitted=requested,route_changes_applied=applied,rejections=dict(rejections),
        opportunities=ctrl.opportunities,keep_decisions=ctrl.keeps,
        decision_wall_mean_ms=statistics.mean(ctrl.decision_wall) if ctrl.decision_wall else None,
        decision_wall_p95_ms=sorted(ctrl.decision_wall)[math.ceil(.95*len(ctrl.decision_wall))-1] if ctrl.decision_wall else None,
        feature_ranges={name:[lo,hi] for name,lo,hi in zip(__import__('ns3_rich_policy').FEATURES,ctrl.feature_min,ctrl.feature_max) if math.isfinite(lo)},
        mask_reasons=dict(ctrl.mask_reasons))
    if error: measured['error']=error
    # Capped outcome is a retrospective reward/evaluation label only. It is
    # never fed into the controller's observation or feature construction.
    groups=json.loads((folder/'coflow_completion.json').read_text()); capped=[]
    for group in groups:
        members=group['members']
        if all(fid in starts for fid in members):
            value=group['cct_ms'] if group['completed'] else (int(finish*1e9)-min(starts[fid] for fid in members))/1e6
            capped.append(value)
    measured['capped_mean_cct_ms']=statistics.mean(capped) if capped else None
    measured['groups_with_actual_start']=len(capped)
    result['policies'][args.policy]=measured
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(measured,indent=2),flush=True)
    if error: raise SystemExit(2)


if __name__=='__main__': main()
