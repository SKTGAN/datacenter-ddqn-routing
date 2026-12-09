"""Independent preflight and acceptance checks for the rich telemetry stage.

This verifier never runs Mininet or a network simulator and never changes trained
checkpoints. Synthetic gradient checks mutate only newly constructed in-memory
models. Real episode replay will use separately frozen runtime snapshots.
"""
import argparse
import copy
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

HERE = Path(__file__).resolve().parent


def require(value,message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a,b,limit=1e-10):
    require(abs(a-b)<=limit,f'Expected {b}, got {a}')


def independently_score(payload,features):
    array = np.asarray(features,dtype=np.float64)[:,:payload['input_dim']].copy()
    if payload.get('zero_rule_feature'):
        array[:,11] = 0
    prior = payload.get('prior_weight',0)*array[:,11]
    for index,layer in enumerate(payload['layers']):
        array = array@np.asarray(layer['weights'],dtype=np.float64).T+np.asarray(layer['bias'],dtype=np.float64)
        if index+1<len(payload['layers']):
            array = np.maximum(0,array)
    return array[:,0]+prior


def numerical_fixtures(controller):
    fixture_path = HERE/'results/ns3_rich_audit/hand_cases.json'
    fixture = read(fixture_path)
    checks = []
    for case in fixture['measured_rate']:
        got = controller.measured_rate({case['key']:case['current']},{case['key']:case['previous']},case['key'],case['dt_ns'])
        close(got,case['expected_bps'],1e-6)
        checks.append(dict(name=case['name'],value=got))
    for case in fixture['project_remaining']:
        got = controller.project_remaining(**{k:v for k,v in case.items() if k not in ('name','expected_bytes')})
        close(got,case['expected_bytes'],1e-6)
        checks.append(dict(name=case['name'],value=got))
    for previous,dt in ((None,1000),({'acked':5},0),({'acked':5},-1),({'acked':15},1000)):
        require(controller.measured_rate({'acked':10},previous,'acked',dt) is None,'Unavailable/reset counter silently became a measured rate')
    bad = [dict(sample_time_ns=13,decision_time_ns=12,control_delay_ns=6,ack_rate_bps=1),
           dict(sample_time_ns=10,decision_time_ns=12,control_delay_ns=-1,ack_rate_bps=1),
           dict(sample_time_ns=10,decision_time_ns=12,control_delay_ns=6,ack_rate_bps=-1)]
    for args in bad:
        try:
            controller.project_remaining(100,**args)
        except ValueError:
            pass
        else:
            raise ValueError('Noncausal or negative prediction input accepted')
    return dict(fixture_sha256=sha(fixture_path),arithmetic_cases=checks,
                missing_zero_dt_and_reset_return_none=4,invalid_prediction_inputs_rejected=3)


def externality_case(controller):
    fixture = read(HERE/'results/ns3_rich_audit/hand_cases.json')['group_externality']
    port_ids = {name:index+1 for index,name in enumerate(fixture['capacity_MB_per_ms'])}
    active,remaining,assignments,paths = {},{},{},{}
    for flow in fixture['flows']:
        fid = flow['fid']; port = port_ids[flow['path']]
        active[fid] = dict(fid=fid,src_leaf=128,dst_leaf=129,coflow=flow['group'])
        remaining[fid] = flow['remaining_MB']*1e6
        assignments[fid] = port
        paths[fid,port] = dict(port=port,spine=port,bps=fixture['capacity_MB_per_ms'][flow['path']]*8e9)
    target_port = port_ids[fixture['move']['target_path']]
    paths[0,target_port] = dict(port=target_port,spine=target_port,bps=fixture['capacity_MB_per_ms']['p2']*8e9)
    before = controller.projected_metrics(active,remaining,assignments,paths,{})
    after = controller.projected_metrics(active,remaining,{**assignments,0:target_port},paths,{})
    for prefix,result in (('before',before),('after',after)):
        for fid,expected in enumerate(fixture[f'{prefix}_flow_eta_ms']):
            close(result['etas'][fid]*1000,expected)
        for gid,expected in enumerate(fixture[f'{prefix}_group_eta_ms']):
            close(result['groups'][gid]*1000,expected)
    own_gain = (before['etas'][0]-after['etas'][0])*1000
    group_gain = (before['total_group_eta']-after['total_group_eta'])*1000
    close(own_gain,2); close(group_gain,-2)
    # ACK-outstanding includes queued bytes: independent max-service check.
    one = {0:dict(fid=0,src_leaf=128,dst_leaf=129,coflow=0)}
    one_path = {(0,1):dict(port=1,spine=1,bps=80e9)}
    low_q = controller.projected_metrics(one,{0:20e6},{0:1},one_path,{(128,1):5e6,(1,129):5e6})
    high_q = controller.projected_metrics(one,{0:20e6},{0:1},one_path,{(128,1):30e6,(1,129):30e6})
    close(low_q['etas'][0]*1000,2); close(high_q['etas'][0]*1000,3)
    incast = {fid:dict(fid=fid,src=fid,dst=9,src_leaf=128,dst_leaf=129,coflow=fid) for fid in (0,1)}
    incast_paths = {(fid,port):dict(port=port,spine=port,bps=80e9) for fid in (0,1) for port in (1,2)}
    before_incast = controller.projected_metrics(incast,{0:50e6,1:50e6},{0:1,1:2},incast_paths,{})
    after_incast = controller.projected_metrics(incast,{0:50e6,1:50e6},{0:2,1:2},incast_paths,{})
    for result in (before_incast,after_incast):
        close(result['etas'][0]*1000,10); close(result['etas'][1]*1000,10)
    unavailable = controller.projected_metrics(one,{0:20e6},{0:1},{},{})
    require(unavailable['unavailable_fids']==[0],'Missing route not explicitly recorded')
    close(unavailable['etas'][0],.2)
    complete = controller.projected_metrics(one,{0:0},{0:1},{},{})
    require(complete['unavailable_fids']==[] and complete['etas'][0]==0,'Completed flow mistaken for unavailable flow')
    return dict(actor_gain_ms=own_gain,total_group_gain_ms=group_gain,
                queue_not_added_twice_eta_ms=[low_q['etas'][0]*1000,high_q['etas'][0]*1000],
                incast_eta_ms_before_after=[before_incast['etas'][0]*1000,after_incast['etas'][0]*1000],
                unavailable_surrogate_ms=unavailable['etas'][0]*1000)


def incremental_counterfactual_case(controller):
    rng=random.Random(198401)
    cases=zero_remaining_cases=shared_host_cases=missing_route_cases=0
    maximum=0.
    for topology in range(120):
        count=rng.randrange(2,17);ports=list(range(1,rng.randrange(3,7)))
        active,remaining,assignments,paths={},{},{},{}
        for fid in range(count):
            active[fid]=dict(fid=fid,src_leaf=rng.randrange(3),dst_leaf=10+rng.randrange(3),
                             coflow=None if rng.random()<.2 else rng.randrange(4),
                             qp_rate_bps=rng.choice([1e9,20e9,50e9,100e9]))
            if topology%2:
                active[fid].update(src=rng.randrange(3),dst=20+rng.randrange(2))
                shared_host_cases+=1
            remaining[fid]=0. if rng.random()<.15 else rng.uniform(.1e6,180e6)
            assignments[fid]=rng.choice(ports)
            for port in ports:
                paths[fid,port]=dict(port=port,spine=100+port,bps=rng.choice([40e9,80e9,100e9]))
        if topology%10==0:
            paths.pop((0,assignments[0]));missing_route_cases+=1
        all_edges={edge for fid,flow in active.items() for port in ports if (fid,port) in paths
                   for edge in controller.service_edges(flow,paths[fid,port])}
        queues={edge:rng.uniform(0,120e6) for edge in all_edges}
        base=controller.projected_metrics(active,remaining,assignments,paths,queues)
        pristine=copy.deepcopy(base)
        for fid in active:
            target=rng.choice(ports)
            full=controller.projected_metrics(active,remaining,{**assignments,fid:target},paths,queues)
            fast=controller.counterfactual_metrics(base,active,remaining,assignments,paths,queues,fid,target)
            for name in ('etas','groups'):
                require(set(full[name])==set(fast[name]),'Incremental metric key mismatch')
                for key in full[name]:
                    error=abs(full[name][key]-fast[name][key]);maximum=max(maximum,error)
                    require(error<=1e-12,'Incremental counterfactual differs from full rebuild')
            error=abs(full['total_group_eta']-fast['total_group_eta']);maximum=max(maximum,error)
            require(error<=1e-12,'Incremental total group objective differs')
            require(base==pristine,'Counterfactual mutated cached baseline')
            zero_remaining_cases+=int(remaining[fid]==0)
            cases+=1
    return dict(random_networks=120,moves_checked=cases,zero_remaining_moves=zero_remaining_cases,
                shared_host_flow_cases=shared_host_cases,missing_route_networks=missing_route_cases,
                maximum_eta_difference_seconds=maximum,cached_baseline_unchanged=True)


def synthetic_observation(sample_ns,decision_ns,index):
    paths = []
    for port,spine in ((10,136),(11,137)):
        queue = (1e6+index*1e6) if port==10 else (3e6-index*2e6)
        counter = 100000000+index*25000000 if port==10 else 90000000+index*20000000
        upstream = dict(node=128,port=port,peer=spine,bandwidth_bps=100000000000,up=True,
                        queue_bytes=int(queue),tx_dequeued_bytes=counter,pfc_rx_pause=2+index,pfc_rx_resume=1)
        downstream = dict(upstream,node=spine,port=20,peer=129)
        paths.append(dict(port=port,spine=spine,bps=100000000000,upstream=upstream,downstream=downstream))
    flows = [dict(fid=fid,src=fid*2,dst=fid*2+1,src_leaf=128,dst_leaf=129,size=39000000,
                  acked=5000000+4000000*index,tx_wire_bytes=6000000+4000000*index,
                  next_seq=12000000,sent=12000000,port=10,paths=paths,start_ns=0,
                  qp_rate_bps=100000000000,dcqcn_alpha=.2) for fid in (0,1)]
    return dict(schema='ns3-rich-observation-v1',sample_time_ns=sample_ns,time_ns=decision_ns,
                pending=False,pending_scope='delivery_time_command_state',flows=flows,
                host_cnp=[dict(host=host,scope='host_receiver',ecn_cumulative=1+index,
                               ooo_cumulative=0,total_cumulative=1+index) for host in range(4)])


def keep_and_prediction_case(controller):
    manifest = dict(flows=[dict(fid=fid,src=2*fid,dst=2*fid+1,bytes=39000000,coflow=fid,start_s=0.) for fid in (0,1)])
    with tempfile.TemporaryDirectory(prefix='rich-preflight-') as temp:
        control = controller.Controller(None,manifest,dict(policy='hold',control_delay_ns=6000000),temp)
        try:
            control.observe(synthetic_observation(8000000,10000000,0))
            control.observe(synthetic_observation(10000000,12000000,1))
        finally:
            control.close()
        records = [json.loads(line) for line in (Path(temp)/'decisions.jsonl').read_text(encoding='utf8').splitlines()]
    row = records[-1]
    candidates = row['candidates']
    require(len(candidates)>=2,'No synthetic feasible moves: positive-gain filtering may have been introduced')
    anchor = candidates[0]['features']; keep = next(item['features'] for item in candidates if item['action'] is None)
    expected = list(anchor)
    expected[10]=1.; expected[11]=0.
    for index in (3,4,44,52,53):expected[index]=0.
    for target,source in ((1,0),(13,12),(15,14),(25,24),(27,26),(29,28),(38,37),(43,42),(46,45),(48,47),(50,49)):
        expected[target]=expected[source]
    require(keep==expected,'KEEP state/counterfactual feature mapping differs')
    checked=0
    for item in candidates:
        if item['action'] is None:continue
        close(item['ack_rate_bps'],16e9,1e-6)
        close(item['predicted_remaining_bytes'],14e6,1e-6)
        require(item['rate_source']=='measured_ack_delta','Prediction did not use measured ACK rate')
        close(item['features'][39],.2)
        close(item['features'][40],.6)
        close(item['features'][41],14/30)
        require(item['old_queue_bytes']==2e6 and item['target_queue_bytes']==1e6,'Queue field was replaced by outstanding application bytes')
        checked+=1
    return dict(keep_features_checked=56,predicted_flow_candidates=checked,
                prediction_bytes=14e6,observed_queue_bytes=2e6,application_remaining_bytes=30e6)


def prediction_coverage_case(controller):
    manifest=dict(flows=[dict(fid=fid,src=2*fid,dst=2*fid+1,bytes=39000000,coflow=fid,start_s=0.) for fid in (0,1)])
    with tempfile.TemporaryDirectory(prefix='rich-coverage-') as temp:
        control=controller.Controller(None,manifest,dict(policy='predictive_rule',control_delay_ns=6000000),temp)
        try:
            command=control.observe(synthetic_observation(8000000,10000000,0))
            require(command is not None,'Coverage toy did not issue a forecasted move')
            due=control.pending_predictions[0]['apply_due_ns']
        finally:
            control.close()
        rows=[json.loads(line) for line in (Path(temp)/'prediction_checks.jsonl').read_text(encoding='utf8').splitlines()]
    require(len(rows)==1,'Trailing prediction silently disappeared')
    require(rows[0]['evaluated_sample_ns'] is None and rows[0].get('missing_reason'),'Trailing prediction not marked unavailable')
    return dict(trailing_predictions_reported=len(rows),apply_due_ns=due,missing_reason=rows[0]['missing_reason'])


def forward_and_bc_gradient_case():
    from ns3_rich_learning import RichScorer
    from ns3_rich_policy import RichPolicy,FEATURES
    rng = np.random.default_rng(19307)
    scorer = RichScorer(rng)
    zero_payload = scorer.payload({})
    features = rng.uniform(.05,.6,size=(5,56))
    features[:,10]=0.;features[2,10]=1.;features[4,10]=1.
    context = {(0,10):features[0],None:features[2]}
    require(RichPolicy(zero_payload).action(context) is None,'Public policy tie-break does not prefer KEEP')
    for weights in scorer.weights:weights[:]=rng.normal(0,.03,size=weights.shape)
    for bias in scorer.biases:bias[:]=.15
    payload = scorer.payload({})
    policy = RichPolicy(payload)
    context = {(i,10):row for i,row in enumerate(features)}
    expected = independently_score(payload,features)
    fast = np.asarray(list(policy.scores(context).values()))
    policy.np=None
    slow = np.asarray(list(policy.scores(context).values()))
    forward_error = float(max(np.max(np.abs(fast-expected)),np.max(np.abs(slow-expected))))
    require(forward_error<=1e-10,'Pure Python / NumPy forward divergence')
    examples = [dict(features=features[:3].tolist(),target_index=1),dict(features=features[3:].tolist(),target_index=0)]
    loss,gradients,_ = scorer.bc_loss_and_gradients(examples)
    def independent_ce():
        total=0.
        for item in examples:
            scores=independently_score(scorer.payload({}),item['features'])
            maximum=float(scores.max())
            total+=maximum+math.log(float(np.exp(scores-maximum).sum()))-float(scores[item['target_index']])
        return total/len(examples)
    close(loss,independent_ce(),1e-12)
    checked,max_error=0,0.
    for parameter,gradient in zip(scorer.parameters(),gradients):
        flat=parameter.reshape(-1);expected_grad=gradient.reshape(-1)
        indices=np.unique(rng.integers(0,len(flat),size=min(8,len(flat))))
        for index in indices:
            original=float(flat[index]);h=1e-6
            flat[index]=original+h;positive=independent_ce()
            flat[index]=original-h;negative=independent_ce()
            flat[index]=original
            numerical=(positive-negative)/(2*h)
            error=abs(numerical-float(expected_grad[index]))
            max_error=max(max_error,error);checked+=1
            require(error<=1e-6,'BC cross-entropy gradient differs from independent finite difference')
    return dict(feature_dimension=len(FEATURES),parameter_count=sum(p.size for p in scorer.parameters()),
                max_forward_error=forward_error,bc_parameter_coordinates_checked=checked,
                max_bc_gradient_abs_error=max_error,keep_tie_preferred=True)


def preflight():
    import ns3_rich_controller as controller
    return dict(stage='preflight only; no real episode verification claimed',
                hand_arithmetic=numerical_fixtures(controller),group_externality=externality_case(controller),
                incremental_counterfactual=incremental_counterfactual_case(controller),
                keep_and_prediction=keep_and_prediction_case(controller),prediction_coverage=prediction_coverage_case(controller),
                network_and_bc=forward_and_bc_gradient_case(),
                source_sha256={name:sha(HERE/name) for name in ('ns3_rich_controller.py','ns3_rich_policy.py','ns3_rich_learning.py')})


@contextmanager
def archived_runtime(folder,summary):
    names=('joint_policy','ns3_rich_policy','ns3_rich_controller')
    prior={name:sys.modules.get(name) for name in names}
    loaded={}
    try:
        for name in names:
            path=folder/(name+'.py')
            require(sha(path)==summary['python_source_sha256'][name+'.py'],'Archived Python source hash differs')
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module;spec.loader.exec_module(module);loaded[name]=module
        yield loaded
    finally:
        for name in reversed(names):
            if prior[name] is None:sys.modules.pop(name,None)
            else:sys.modules[name]=prior[name]


def jsonlines(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def telemetry_check(observations,summary):
    previous_time=None;flow_counters={};device_counters={};host_counters={}
    counts=Counter();maxima=Counter();lags=set()
    for obs in observations:
        sample=obs['sample_time_ns'];now=obs['time_ns']
        require(sample<=now,'Future sample reached controller')
        require(previous_time is None or sample>previous_time,'Nonmonotonic sampling')
        previous_time=sample;lags.add(now-sample)
        require(obs['pending_scope']=='delivery_time_command_state','Pending command state scope missing')
        devices={}
        for flow in obs['flows']:
            require(0<=flow['acked']<flow['size'],'Invalid ACK-visible outstanding bytes')
            require(flow['tx_wire_bytes']>=flow['acked'],'Source wire counter smaller than already acknowledged unique payload')
            require(flow['sent']==flow['next_seq'],'Legacy sent alias does not equal next sequence')
            require(0<=flow['dcqcn_alpha']<=1,'DCQCN alpha outside [0,1]')
            old=flow_counters.get(flow['fid'])
            if old:
                for key in ('acked','tx_wire_bytes','tx_wire_packets'):
                    require(flow[key]>=old[key],'Monotonic flow measurement went backwards: '+key)
                counts['next_seq_rewinds']+=int(flow['next_seq']<old['next_seq'])
            flow_counters[flow['fid']]=flow
            counts['flow_samples']+=1
            counts['wire_differs_from_next_seq']+=int(flow['tx_wire_bytes']!=flow['next_seq'])
            maxima['tx_wire_bytes']=max(maxima['tx_wire_bytes'],flow['tx_wire_bytes'])
            maxima['dcqcn_alpha']=max(maxima['dcqcn_alpha'],flow['dcqcn_alpha'])
            for path in flow['paths']:
                require(path['bps']==min(path['upstream']['bandwidth_bps'],path['downstream']['bandwidth_bps']),'Path capacity differs from physical links')
                for name,node,peer in (('upstream',flow['src_leaf'],path['spine']),('downstream',path['spine'],flow['dst_leaf'])):
                    device=path[name];key=(device['node'],device['port'])
                    require(device['node']==node and device['peer']==peer,'Physical path direction mismatch')
                    require(device['bandwidth_bps']==summary['nominal_bandwidth_bps'],'Live link telemetry does not match configured physical bandwidth')
                    require(device['up'],'Unavailable path incorrectly exposed in snapshot')
                    require(isinstance(device['queue_bytes'],int) and device['queue_bytes']>=0,'Queue is not a nonnegative byte counter')
                    if key in devices:require(devices[key]==device,'Duplicate same-sample port telemetry disagrees')
                    devices[key]=device
        for key,device in devices.items():
            old=device_counters.get(key)
            if old:
                for field in ('tx_dequeued_bytes','pfc_rx_pause','pfc_rx_resume'):
                    require(device[field]>=old[field],'Monotonic port measurement went backwards: '+field)
            device_counters[key]=device
            counts['unique_port_samples']+=1;counts['nonzero_queue_port_samples']+=int(device['queue_bytes']>0)
            counts['nonzero_pfc_port_samples']+=int(device['pfc_rx_pause']>0)
            for field in ('queue_bytes','tx_dequeued_bytes','pfc_rx_pause'):
                maxima[field]=max(maxima[field],device[field])
        for host in obs['host_cnp']:
            require(host['scope']=='host_receiver','Host congestion falsely labelled per-flow')
            old=host_counters.get(host['host'])
            if old:
                for key in ('ecn_cumulative','ooo_cumulative','total_cumulative'):
                    require(host[key]>=old[key],'CNP monitor reset lost cumulative history')
            host_counters[host['host']]=host
            maxima['host_ecn_cumulative']=max(maxima['host_ecn_cumulative'],host['ecn_cumulative'])
    require(lags=={summary['observation_delay_us']*1000},'Actual observation lag differs from configuration')
    return dict(observations=len(observations),actual_observation_lag_ns=sorted(lags),counts=dict(counts),maxima=dict(maxima),
                scope='Port samples are deduplicated per (node,port,sample); wire bytes include headers/retransmits; CNP is host receiver scope.')


class IndependentModel:
    def __init__(self,payload):self.payload=payload
    def scores(self,context):return dict(zip(context,map(float,independently_score(self.payload,list(context.values())))))


def verify_episode(folder):
    folder=Path(folder).resolve();summary=read(folder/'summary.json');policy=summary['policy'];run=folder/policy
    require(summary['schema']=='ns3-rich-episode-v1','Unexpected rich episode schema')
    require(sha(folder/'manifest.json')==summary['manifest_sha256'],'Manifest hash mismatch')
    require(sha(folder/'matched_trace.txt')==summary['trace_sha256'],'Physical traffic hash mismatch')
    topology=next(folder.glob('*_physical*G.txt'))
    require(sha(topology)==summary['topology_sha256'],'Topology hash mismatch')
    topology_lines=topology.read_text(encoding='utf8').splitlines()
    nodes,switch_count,link_count=map(int,topology_lines[0].split())
    switches=set(map(int,topology_lines[1].split()))
    require(len(switches)==switch_count,'Physical switch count mismatch')
    edges=[line.split() for line in topology_lines[2:2+link_count]]
    require(len(edges)==link_count==summary['physical_link_count'],'Physical link count mismatch')
    rates=[int(edge[2][:-4])*1000000000 for edge in edges if edge[2].endswith('Gbps')]
    require(len(rates)==link_count and set(rates)=={summary['nominal_bandwidth_bps']},'Physical topology rate differs from episode label')
    structure=dict(nodes=nodes,switches=sorted(switches),edges=sorted([int(edge[0]),int(edge[1])] for edge in edges))
    structure_hash=hashlib.sha256(json.dumps(structure,sort_keys=True).encode()).hexdigest()
    config=read(run/'controller_config.json');manifest=read(folder/'manifest.json')
    observations=jsonlines(run/'raw_observations.jsonl.gz');decisions=jsonlines(run/'decisions.jsonl')
    applications=jsonlines(run/'actuations.jsonl');dispatches=jsonlines(run/'dispatch.jsonl')
    require(len(observations)==len(decisions)==len(dispatches),'OBS/decision/dispatch counts differ')
    telemetry=telemetry_check(observations,summary)
    checkpoint=folder/'deployed_checkpoint.json' if summary['model_sha256'] else None
    payload=None
    if checkpoint:
        require(sha(checkpoint)==summary['model_sha256'],'Deployed checkpoint hash mismatch')
        payload=read(checkpoint)
    candidate_count=0;max_feature_error=max_q_error=0.;request_count=0;application_index=0
    post_apply_candidates=0;pending_request=None;actuation_classes=Counter();apply_delays=set()
    with archived_runtime(folder,summary) as runtime,tempfile.TemporaryDirectory(prefix='rich-replay-') as temp:
        controller=runtime['ns3_rich_controller'].Controller(checkpoint,manifest,config,temp)
        if payload:controller.model=IndependentModel(payload)
        def apply(event):
            nonlocal pending_request
            require(pending_request is not None,'Application without a dispatched request')
            require(event['submit_time_ns']==pending_request['time_ns'],'Application submission time differs')
            require([event['fid'],event['expected_port'],event['port']]==pending_request['command'],'Application command identity differs')
            delta=event['time_ns']-event['submit_time_ns']
            if event['reason']=='simulation_stopped':
                require(not event['applied'] and 0<=delta<config['control_delay_ns'],'Invalid terminal cancellation')
            else:
                require(delta==config['control_delay_ns'],'Actuation delay differs')
                apply_delays.add(delta)
            actuation_classes[event['reason']]+=1;controller.on_apply(event);pending_request=None
        try:
            for observation,record,dispatch in zip(observations,decisions,dispatches):
                now=observation['time_ns']
                # Preserve actual same-time causality using live pending state.
                # submit==now belongs to this observation (zero-delay setting).
                while application_index<len(applications):
                    event=applications[application_index]
                    due_before=event['time_ns']<now
                    tied_before=(event['time_ns']==now and event['submit_time_ns']<now and not observation['pending'])
                    if not (due_before or tied_before):break
                    apply(event);application_index+=1
                require(bool(pending_request)==bool(observation['pending']),'Live pending state does not match event order')
                choice=controller.observe(observation)
                normalized=list(choice) if choice is not None else None
                require(normalized==dispatch['command'],'Raw OBS replay command differs')
                require(dispatch['time_ns']==now and dispatch['sample_time_ns']==observation['sample_time_ns'],'Dispatch time mismatch')
                if choice is not None:
                    require(pending_request is None,'Command submitted while another is pending')
                    pending_request=dispatch;request_count+=1
                # The archived Controller flushes each decision; read its last line.
                rebuilt=json.loads((Path(temp)/'decisions.jsonl').read_text(encoding='utf8').splitlines()[-1])
                for field in ('time_ns','sample_time_ns','apply_due_ns','pending','active_flows','active_groups',
                              'policy','choice','teacher_action','epsilon','model_sha256','budget_remaining','exclusions'):
                    require(rebuilt[field]==record[field],'Raw state replay differs: '+field)
                require(len(rebuilt['candidates'])==len(record['candidates']),'Candidate menu size differs')
                for got,original in zip(rebuilt['candidates'],record['candidates']):
                    require(got['action']==original['action'],'Candidate ordering/action differs')
                    error=max(abs(a-b) for a,b in zip(got['features'],original['features']))
                    max_feature_error=max(max_feature_error,error);require(error<=1e-12,'56-feature raw reconstruction differs')
                    if got['q'] is None or original['q'] is None:
                        require(got['q']==original['q'],'Unexpected Q availability')
                    else:
                        qerror=abs(got['q']-original['q']);max_q_error=max(max_q_error,qerror)
                        require(qerror<=1e-9,'Independent/rebuilt Q differs')
                    for key,value in original.items():
                        if key in ('q','features','action'):continue
                        other=got[key]
                        if isinstance(value,(int,float)) and not isinstance(value,bool):
                            require(abs(value-other)<=1e-9*max(1,abs(value)),'Candidate causal detail differs: '+key)
                        else:require(value==other,'Candidate causal detail differs: '+key)
                    if got['action'] is not None:
                        fid,port=got['action'];flow=next(f for f in observation['flows'] if f['fid']==fid)
                        require(port in {p['port'] for p in flow['paths']},'Action not feasible in its sampled observation')
                        if fid in controller.last_move:
                            require(now-controller.last_move[fid]>=config['cooldown_ns'],'Candidate violates actual-apply cooldown')
                            post_apply_candidates+=1
                    candidate_count+=1
                if payload and record['candidates'] and config['epsilon']==0:
                    chosen=max(record['candidates'],key=lambda item:(item['q'],item['action'] is None))['action']
                    require(chosen==record['choice'],'Evaluation action differs from KEEP-tie argmax')
            while application_index<len(applications):
                apply(applications[application_index]);application_index+=1
            require(pending_request is None,'Terminal pending request has no application/cancellation record')
        finally:
            controller.close()
        expected_predictions=jsonlines(run/'prediction_checks.jsonl')
        rebuilt_predictions=jsonlines(Path(temp)/'prediction_checks.jsonl')
        require(expected_predictions==rebuilt_predictions,'Forecast-to-future-observation records differ')
    metrics=summary['policies'][policy]
    require(request_count==metrics['proposals_submitted'],'Submitted request count differs')
    require(sum(event['applied'] for event in applications)==metrics['route_changes_applied'],'Applied request count differs')
    predictions=expected_predictions
    available=[item for item in predictions if item.get('flow_measurement_available')]
    queues=[item for item in predictions if 'target_queue_error_bytes' in item]
    prediction_report=dict(selected_move_forecasts=len(predictions),received_future_flow_measurements=len(available),
                           received_future_queue_measurements=len(queues),
                           missing_reasons=dict(Counter(item.get('missing_reason','measured') for item in predictions)),
                           remaining_mae_bytes=sum(abs(item['remaining_error_bytes']) for item in available)/len(available) if available else None,
                           target_queue_mae_bytes=sum(abs(item['target_queue_error_bytes']) for item in queues)/len(queues) if queues else None,
                           scope='Conditioned on selected MOVE requests; missing QP and end-of-run forecasts are not silently given zero error.')
    return dict(directory=str(folder),policy=policy,scenario=summary['scenario'],seed=summary['seed'],
                passed=True,telemetry=telemetry,observations_replayed=len(observations),candidates_rebuilt=candidate_count,
                max_feature_error=max_feature_error,max_q_error=max_q_error,independent_numpy_model=payload is not None,
                epsilon=config['epsilon'],post_apply_candidates=post_apply_candidates,requests=request_count,
                actuation_reason_counts=dict(actuation_classes),actual_apply_delays_ns=sorted(apply_delays),
                prediction_verification=prediction_report,topology_sha256=summary['topology_sha256'],
                topology_structure_sha256=structure_hash,physical_bandwidth_bps=summary['nominal_bandwidth_bps'],
                trace_sha256=summary['trace_sha256'],model_sha256=summary['model_sha256'],
                python_source_sha256=summary['python_source_sha256'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--episode',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    require(not args.output.exists(),'Audit output already exists')
    require(bool(args.preflight)!=bool(args.episode),'Select exactly one of preflight or episode')
    report=preflight() if args.preflight else verify_episode(args.episode)
    report['passed']=True;report['verifier_sha256']=sha(__file__)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
