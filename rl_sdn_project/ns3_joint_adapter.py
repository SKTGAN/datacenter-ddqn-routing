"""Matched ProLet/ECMP/joint-DDQN author ns-3 runs with auditable IPC control.

The trained policy transfers without changing byte units. This adapter estimates
ETA from ACK-visible remaining bytes sharing directed fabric links. It does not
peek at completion times. End-host bottlenecks, DCQCN and packet reordering are
realized by the author simulator, not idealized away by the controller.
"""
import argparse
from collections import defaultdict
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

from joint_policy import load_model, encode_candidate, FEATURES
from prolet_smoke import upstream_template, TOPO


def quantile(values, q):
    return sorted(values)[max(0, math.ceil(q*len(values))-1)] if values else None


def generate_trace(output, seed, elephants):
    rng = random.Random(seed)
    rows = []
    # Simultaneous group bursts contend on leaf uplinks, with mixed short flows.
    # Destinations are spread over remote ToRs; no artificial one-receiver limit.
    for fid in range(elephants):
        group = fid // 4
        src = fid % 16
        dst = 32 + (fid*7) % 64
        rows.append(dict(src=src, dst=dst, priority=3,
                         bytes=rng.choice([40, 60, 80])*10**6,
                         start_s=2.0 + (group % 2)*.0002, coflow=group))
    for fid in range(64):
        src = rng.randrange(32)
        dst = rng.randrange(32, 128)
        rows.append(dict(src=src,dst=dst,priority=3,
                         bytes=rng.choice([16000,64000,256000]),
                         start_s=2.0+rng.random()*.015,coflow=None))
    rows.sort(key=lambda x:x['start_s'])
    for index,row in enumerate(rows):
        row['fid']=index
    trace = output/'matched_trace.txt'
    trace.write_text(str(len(rows))+'\n'+''.join(
        f"{f['src']} {f['dst']} {f['priority']} {f['bytes']} {f['start_s']:.9f}\n" for f in rows))
    return trace, rows


def load_trace(source, output):
    text=source.read_text()
    lines=text.splitlines()
    rows=[]
    manifest_path=Path(str(source)+'.json')
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    known=manifest.get('flows',[])
    for fid,line in enumerate(lines[1:]):
        src,dst,pg,size,start=line.split()
        rows.append(dict(fid=fid,src=int(src),dst=int(dst),priority=int(pg),bytes=int(size),
                         start_s=float(start),coflow=known[fid].get('coflow') if known else None))
    assert len(rows)==int(lines[0])
    trace=output/'matched_trace.txt'; trace.write_text(text)
    return trace,rows


class Controller:
    def __init__(self, model, rows, budget, log, model_sha, policy, epsilon=0., exploration_seed=0):
        self.model=model; self.rows={r['fid']:r for r in rows}; self.budget=budget
        self.submitted=0; self.applied=0; self.last_move={}; self.previous={}
        self.previous_etas={}; self.previous_progress={}; self.log=log
        self.wall=[]; self.opportunities=0; self.keeps=0
        self.model_sha=model_sha
        self.policy=policy; self.decision_wall=[]
        self.epsilon=epsilon; self.rng=random.Random(exploration_seed)
        self.feature_min=[float('inf')]*24; self.feature_max=[float('-inf')]*24

    @staticmethod
    def edges(flow,path):
        return ((flow['src_leaf'],path['spine']), (path['spine'],flow['dst_leaf']))

    def observe(self, obs):
        begin=time.perf_counter()
        now=obs['time_ns']/1e9
        active={f['fid']:f for f in obs['flows']}
        backlog=defaultdict(float); prior_backlog=defaultdict(float)
        for flows,sums in ((active,backlog),(self.previous,prior_backlog)):
            for f in flows.values():
                current=next((p for p in f['paths'] if p['port']==f['port']),None)
                if current:
                    for edge in self.edges(f,current): sums[edge]+=max(0,f['size']-f['acked'])
        etas={}
        for fid,f in active.items():
            remaining=max(0,f['size']-f['acked'])
            old=self.previous.get(fid)
            prior_path=next((p for p in old['paths'] if p['port']==old['port']),None) if old else None
            prior_edges=self.edges(old,prior_path) if prior_path else ()
            for p in f['paths']:
                estimates=[]
                for edge in self.edges(f,p):
                    curr=max(0,backlog[edge]-(remaining if p['port']==f['port'] else 0))
                    prev=max(0,prior_backlog[edge]-(old['size']-old['acked'] if old and edge in prior_edges else 0)) if self.previous else curr
                    estimate=max(0,curr+.5*(curr-prev))
                    # Seconds -> 12.5 MB nominal-service quanta, 100 Gb/s fabric.
                    estimates.append((estimate+remaining)/(p['bps']/8)*12500/12.5)
                etas[(fid,p['port'])]=max(estimates)
        groups=defaultdict(list)
        for fid,r in self.rows.items():
            if r['coflow'] is not None: groups[r['coflow']].append(fid)
        group_left={}; group_total={}; group_active={}; progress={}
        for gid,members in groups.items():
            group_total[gid]=sum(self.rows[fid]['bytes'] for fid in members)
            # Declared job membership is known, but no future network outcome is read.
            group_left[gid]=sum(max(0,active[fid]['size']-active[fid]['acked']) if fid in active
                                else self.rows[fid]['bytes'] if self.rows[fid]['start_s']>now else 0
                                for fid in members)
            group_active[gid]=[fid for fid in members if fid in active]
            progress[gid]=1-group_left[gid]/group_total[gid]
        active_groups=sum(bool(ids) for ids in group_active.values())
        proposals=[]
        if self.submitted<self.budget and not obs['pending']:
            for fid,f in sorted(active.items()):
                remaining=(f['size']-f['acked'])/1e6
                if remaining<20 or now-self.last_move.get(fid,-1)<.003: continue
                old_eta=etas.get((fid,f['port']))
                if old_eta is None: continue
                gid=self.rows[fid]['coflow']; grouped=gid is not None
                members=group_active.get(gid,[])
                other=max((etas.get((peer,active[peer]['port']),0) for peer in members if peer!=fid),default=0)
                for p in f['paths']:
                    eta=etas[(fid,p['port'])]; gain=old_eta-eta
                    if p['port']==f['port'] or gain<=max(1.,.18*old_eta): continue
                    group_gain=max(old_eta,other)-max(eta,other) if grouped else 0
                    priority=(.35*gain+group_gain)/(1+.04*remaining/12.5)
                    all_members=groups.get(gid,[])
                    completed=sum(self.rows[m]['start_s']<=now and m not in active for m in all_members)
                    history=dict(previous_old_eta=self.previous_etas.get((fid,f['port']),old_eta),
                                 previous_target_eta=self.previous_etas.get((fid,p['port']),eta),
                                 group_completed_member_fraction=completed/max(1,len(all_members)),
                                 group_unfinished_member_fraction=(len(all_members)-completed)/max(1,len(all_members)),
                                 previous_group_progress=self.previous_progress.get(gid,progress.get(gid,0)),
                                 group_age_quanta=(now-min((self.rows[m]['start_s'] for m in all_members),default=now))*1000,
                                 since_move_quanta=(now-self.last_move.get(fid,now-.03))*1000,
                                 is_group_tail=grouped and old_eta>=other,telemetry_age_quanta=0,
                                 active_group_count=active_groups)
                    features=encode_candidate(old_eta,eta,other,remaining,group_left.get(gid,0)/1e6,
                                group_total.get(gid,0)/1e6,self.budget-self.submitted,self.budget,grouped,
                                priority=priority,history=history)
                    proposals.append((priority,fid,p['port'],features))
        proposals.sort(key=lambda x:(-x[0],x[1],x[2])); proposals=proposals[:12]
        context={(fid,port):feat for _,fid,port,feat in proposals}
        chosen=None; scores={}
        if context:
            keep=list(proposals[0][3]); keep[10]=1.; keep[11]=0.; context[None]=tuple(keep)
            scores=self.model.scores(context) if self.policy=='joint_ddqn' else {k:None for k in context}
            chosen=max(scores,key=scores.__getitem__) if self.policy=='joint_ddqn' else next(iter(context))
            if self.policy=='joint_ddqn' and self.rng.random()<self.epsilon:
                chosen=self.rng.choice(list(context))
            self.opportunities+=1
            if chosen is None: self.keeps+=1
            for features in context.values():
                for i,v in enumerate(features):
                    self.feature_min[i]=min(self.feature_min[i],v); self.feature_max[i]=max(self.feature_max[i],v)
        elapsed=(time.perf_counter()-begin)*1000; self.wall.append(elapsed)
        if context: self.decision_wall.append(elapsed)
        unavailable=[]
        for fid,f in active.items():
            old=self.previous.get(fid)
            if old:
                removed=sorted({p['port'] for p in old['paths']}-{p['port'] for p in f['paths']})
                if removed:
                    unavailable.append(dict(fid=fid,removed_ports=removed,old_port=old['port'],current_port=f['port'],
                                            forced_repair=old['port'] in removed and f['port']!=old['port']))
        record=dict(time_ns=obs['time_ns'],pending=obs['pending'],active_flows=len(active),active_groups=active_groups,
                    choice=chosen,inference_wall_ms=elapsed,model_sha256=self.model_sha,policy=self.policy,
                    epsilon=self.epsilon,
                    unavailable_paths=unavailable,
                    candidates=[dict(action=k,q=scores.get(k),features=v) for k,v in context.items()])
        self.log.write(json.dumps(record)+'\n'); self.log.flush()
        self.previous=active; self.previous_etas=etas; self.previous_progress=progress
        if chosen is None: return '-1 -1 -1\n'
        # Submission consumes a command budget slot even if it becomes stale;
        # only an applied data-plane event updates cooldown/move-age history.
        fid,port=chosen; self.submitted+=1
        return f"{fid} {active[fid]['port']} {port}\n"


def summarize(folder,rows):
    path=folder/'trace_out_fct.txt'
    records=[list(map(int,line.split())) for line in (path.read_text() if path.exists() else '').splitlines() if line.strip()]
    sport=defaultdict(lambda:10000); dport=defaultdict(lambda:100); mapping={}
    for r in rows:
        mapping[(r['src'],r['dst'],sport[r['src']],dport[r['dst']])]=r
        sport[r['src']]+=1; dport[r['dst']]+=1
    complete={}; actual_start={}
    for row in records:
        r=mapping[tuple(row[:4])]; complete[r['fid']]=row[5]+row[6]; actual_start[r['fid']]=row[5]
    groups=defaultdict(list)
    for r in rows:
        if r['coflow'] is not None: groups[r['coflow']].append(r)
    ccts=[]; group_rows=[]
    for gid,members in sorted(groups.items()):
        done=all(r['fid'] in complete for r in members)
        cct=(max(complete[r['fid']] for r in members)-min(actual_start[r['fid']] for r in members))/1e6 if done else None
        group_rows.append(dict(group=gid,completed=done,cct_ms=cct,members=[r['fid'] for r in members]))
        if done: ccts.append(cct)
    (folder/'coflow_completion.json').write_text(json.dumps(group_rows,indent=2)+'\n')
    fcts=[r[6]/1000 for r in records]
    result=dict(completed=len(records),unfinished=len(rows)-len(records),mean_fct_us=statistics.mean(fcts) if fcts else None,
                p95_fct_us=quantile(fcts,.95),p99_fct_us=quantile(fcts,.99),coflows=len(groups),
                completed_coflows=len(ccts),unfinished_coflows=len(groups)-len(ccts),
                mean_cct_ms=statistics.mean(ccts) if ccts else None,p95_cct_ms=quantile(ccts,.95))
    result['last_completion_ns']=max(complete.values(),default=None)
    log=(folder/'run.log').read_text()
    telemetry=[json.loads(line[len('JOINT_METRICS '):]) for line in log.splitlines() if line.startswith('JOINT_METRICS ')]
    if telemetry:
        counters=telemetry[-1]; result.update(counters)
        cnp=[list(map(int,line.split())) for line in (folder/'trace_out_cnp.txt').read_text().splitlines() if line.strip()]
        for label,index in [('ecn',2),('ooo',3),('total',4)]:
            result['cnp_'+label]=sum(row[index] for row in cnp)+counters['remaining_cnp_'+label]
    pfc=folder/'trace_out_pfc.txt'
    result['pfc_event_records']=sum(bool(line.strip()) for line in pfc.read_text().splitlines()) if pfc.exists() else 0
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ns3_root',type=Path); p.add_argument('--model','--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--trace',type=Path)
    p.add_argument('--seed',type=int,default=7); p.add_argument('--elephants',type=int,default=16)
    p.add_argument('--period-us',type=int,default=1000); p.add_argument('--delay-us',type=int,default=0)
    p.add_argument('--payload-size-bytes',type=int,default=1000)
    p.add_argument('--horizon-ms',type=int,default=100,help='Common simulation horizon after t=2s (patched author copy)')
    p.add_argument('--budget',type=int,default=24); p.add_argument('--timeout',type=int,default=900)
    p.add_argument('--epsilon',type=float,default=0.); p.add_argument('--exploration-seed',type=int,default=0)
    p.add_argument('--link-down-us',type=int,default=0,help='Author LINK_DOWN time after t=2s; 0 disables')
    p.add_argument('--link-down-a',type=int,default=128); p.add_argument('--link-down-b',type=int,default=136)
    p.add_argument('--policies',default='fecmp,prolet,joint_ddqn')
    args=p.parse_args(); root=args.ns3_root.resolve(); output=args.output.resolve()
    if not 0<=args.epsilon<=1: p.error('epsilon must be in [0,1]')
    if args.period_us<=0 or args.delay_us<0 or args.horizon_ms<=0: p.error('period/horizon must be positive and delay nonnegative')
    if not 1<=args.payload_size_bytes<=65000: p.error('payload-size-bytes must fit the 16-bit device MTU')
    output.mkdir(parents=True,exist_ok=False)
    trace,rows=load_trace(args.trace.resolve(),output) if args.trace else generate_trace(output,args.seed,args.elephants)
    (output/'manifest.json').write_text(json.dumps(dict(flows=rows),indent=2)+'\n')
    # Also retain conventional sidecar so the same trace can be replayed verbatim.
    Path(str(trace)+'.json').write_text(json.dumps(dict(flows=rows),indent=2)+'\n')
    checkpoint=output/'deployed_checkpoint.json'; checkpoint.write_bytes(args.model.read_bytes())
    model=load_model(checkpoint); model_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    template=upstream_template(root)
    binary=next(x for x in sorted((root/'build/scratch').glob('*network-load-balance*')) if x.is_file() and os.access(x,os.X_OK))
    finish=max(r['start_s'] for r in rows)+.1
    rates=(20,50,100,200,250,400)
    maps={name:'6 '+' '.join(f'{rate*10**9} {value}' for rate in rates) for name,value in [('kmax_map',400),('kmin_map',100),('pmax_map',.2)]}
    result=dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                topology=TOPO,transport='author DCQCN/PFC',seed=args.seed,flow_count=len(rows),
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),model_sha256=model_sha,
                observation_period_us=args.period_us,simulated_actuation_delay_us=args.delay_us,
                nominal_link_gbps=100,physical_byte_scaling=1,policies={})
    result['payload_size_bytes']=args.payload_size_bytes
    result['author_default_payload_size_bytes']=1000
    result.update(epsilon=args.epsilon,exploration_seed=args.exploration_seed)
    result['simulation_horizon_ms']=args.horizon_ms
    result['horizon_supported_by_source']='JOINT_HORIZON_NS' in (root/'scratch/network-load-balance.cc').read_text()
    result['link_down']=[args.link_down_us,args.link_down_a,args.link_down_b]
    result['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
    sources=['src/point-to-point/model/switch-node.h','src/point-to-point/model/switch-node.cc','scratch/network-load-balance.cc',
             'src/point-to-point/model/switch-mmu.h','src/point-to-point/model/switch-mmu.cc']
    result['patched_source_sha256']={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in sources}
    (output/'author_adapter.patch').write_text(subprocess.check_output(['git','diff','--',*sources],cwd=root,text=True))
    for source in ['ns3_joint_adapter.py','ns3_joint_patch.py','ns3_joint_observer.inc','joint_policy.py']:
        (output/source).write_bytes(Path(__file__).with_name(source).read_bytes())
    result['adapter_source_sha256']={source:hashlib.sha256((output/source).read_bytes()).hexdigest()
                                    for source in ['ns3_joint_adapter.py','ns3_joint_patch.py','ns3_joint_observer.inc','joint_policy.py']}
    env=dict(os.environ,LD_LIBRARY_PATH=str(root/'build')+':'+os.environ.get('LD_LIBRARY_PATH',''),
             JOINT_PERIOD_NS=str(args.period_us*1000),JOINT_DELAY_NS=str(args.delay_us*1000),
             JOINT_HORIZON_NS=str(2*10**9+args.horizon_ms*10**6))
    for name in args.policies.split(','):
        mode={'fecmp':0,'prolet':10,'joint_ddqn':11,'joint_rule':11,'joint_hold':11}[name]
        folder=output/name; folder.mkdir()
        config=template.format(id='JOINT',topo=TOPO,flow='JOINT',qlen_mon_start=2,qlen_mon_end=finish,
          sw_monitoring_interval=100000,flowgen_start_time=2,flowgen_stop_time=finish,load=80,buffer_size=9,
          lb_mode=mode,cwh_tx_expiry_time=1000,cwh_extra_reply_deadline=4,cwh_default_voq_waiting_time=400,
          cwh_path_pause_time=16,cwh_extra_voq_flush_time=64,enabled_pfc=1,enabled_irn=0,enabled_reroute=1,
          threshold=500000,cc_mode=1,ai=40,hai=100,dctcp_ai=1000,has_win=0,var_win=0,fast_react=0,mi=0,
          int_multi=1,ewma_gain=.00390625,**maps)
        config=config.replace('config/JOINT.txt',str(trace))
        config=re.sub(r'mix/output/JOINT/JOINT',str(folder/'trace'),config)
        config=re.sub(r'(?m)^RANDOM_SEED\s+\d+',f'RANDOM_SEED {args.seed}',config)
        if not re.search(r'(?m)^RANDOM_SEED\s',config): config+=f'\nRANDOM_SEED {args.seed}\n'
        config=re.sub(r'(?m)^LINK_DOWN[^\n]*',f'LINK_DOWN {args.link_down_us} {args.link_down_a} {args.link_down_b}',config)
        config=re.sub(r'(?m)^PACKET_PAYLOAD_SIZE[^\n]*',f'PACKET_PAYLOAD_SIZE {args.payload_size_bytes}',config)
        conf=folder/'config.txt'; conf.write_text(config)
        start=time.monotonic()
        with (folder/'run.log').open('w') as log,(folder/'decisions.jsonl').open('w') as decisions, (folder/'actuations.jsonl').open('w') as actuations:
            ctrl=Controller(model,rows,0 if name=='joint_hold' else args.budget,decisions,model_sha,name,
                            args.epsilon,args.exploration_seed)
            process=subprocess.Popen([str(binary),str(conf)],cwd=root,env=env,stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            watchdog=threading.Timer(args.timeout,process.kill); watchdog.start()
            run_error=None
            try:
                for line in process.stdout:
                    if time.monotonic()-start>args.timeout: raise TimeoutError('simulation timeout')
                    log.write(line)
                    if line.startswith('JOINT_OBS '):
                        reply=ctrl.observe(json.loads(line[len('JOINT_OBS '):]))
                        process.stdin.write(reply); process.stdin.flush()
                    elif line.startswith('JOINT_APPLY '):
                        event=json.loads(line[len('JOINT_APPLY '):]); ctrl.applied+=int(event['applied'])
                        if event['applied']:
                            # Cooldown and move-age describe the data-plane change,
                            # not the earlier command submission under delayed control.
                            ctrl.last_move[event['fid']]=event['time_ns']/1e9
                        actuations.write(json.dumps(event)+'\n'); actuations.flush()
                code=process.wait(timeout=10)
                if code: raise RuntimeError(f'{name} returned {code}, inspect {folder}/run.log')
            except Exception as error:
                run_error=repr(error)
            finally:
                watchdog.cancel()
                if process.poll() is None: process.kill(); process.wait()
        measured=summarize(folder,rows); measured['simulation_wall_s']=time.monotonic()-start
        measured['returncode']=process.returncode
        measured['status']='failed' if run_error else 'incomplete' if measured['unfinished'] else 'completed'
        if run_error: measured['error']=run_error
        if mode==11:
            measured.update(proposals_submitted=ctrl.submitted,route_changes_applied=ctrl.applied,
                            opportunities=ctrl.opportunities,keep_decisions=ctrl.keeps,
                            observation_count=len(ctrl.wall),inference_mean_wall_ms=statistics.mean(ctrl.wall) if ctrl.wall else 0,
                            inference_p95_wall_ms=quantile(ctrl.wall,.95),
                            decision_inference_mean_wall_ms=statistics.mean(ctrl.decision_wall) if ctrl.decision_wall else None,
                            decision_inference_p95_wall_ms=quantile(ctrl.decision_wall,.95),
                            feature_ranges={k:[lo,hi] for k,lo,hi in zip(FEATURES,ctrl.feature_min,ctrl.feature_max) if math.isfinite(lo)})
        result['policies'][name]=measured
        (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(name,json.dumps(measured),flush=True)
    print('Saved',output,flush=True)


if __name__=='__main__': main()
