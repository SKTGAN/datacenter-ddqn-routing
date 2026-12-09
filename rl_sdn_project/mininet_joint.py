"""Frozen joint DDQN controlling finite TCP coflows through OpenFlow.

Run in WSL as root. Uses a dedicated bridge namespace and never calls mn -c.
All policies share admission, fault repair, receiver observations and candidates.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from joint_policy import FEATURES, encode_candidate, load_model
from mininet_coflow import worker


def command(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


class OpenFlow:
    def __init__(self):
        self.calls = 0
        self.writes = 0
        self.wall_ms = 0.0

    def run(self, *args):
        started = time.perf_counter()
        result = command('ovs-ofctl', '-O', 'OpenFlow13', *args)
        self.wall_ms += (time.perf_counter() - started) * 1000
        self.calls += 1
        self.writes += int('add-flow' in args or 'mod-flows' in args)
        return result


def make_network(spine_count, host_count, link_mbit, access_mbit):
    from mininet.link import TCLink
    from mininet.net import Mininet
    from mininet.node import OVSSwitch
    existing = command('ovs-vsctl', 'list-br').split()
    if existing:
        raise RuntimeError(f'Existing OVS bridges detected; refusing to disturb them: {existing}')
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink,
                  build=False, autoSetMacs=True)
    try:
        leaves = [net.addSwitch(f'jl{i+1}', failMode='secure', protocols='OpenFlow13') for i in range(2)]
        spines = [net.addSwitch(f'js{i}', failMode='secure', protocols='OpenFlow13') for i in range(spine_count)]
        hosts = []
        for rack, leaf in enumerate(leaves):
            for index in range(host_count):
                number = rack * host_count + index + 1
                host = net.addHost(f'jh{number}', ip=f'10.10.0.{number}/24')
                net.addLink(host, leaf, bw=access_mbit, delay='1ms', max_queue_size=100, use_htb=True)
                hosts.append(host)
        for leaf in leaves:
            for spine in spines:
                net.addLink(leaf, spine, bw=link_mbit, delay='5ms', max_queue_size=100, use_htb=True)
        net.build()
        net.start()
        return net, hosts, leaves, spines
    except BaseException:
        net.stop()
        raise


def workload(seed, groups, hosts_per_leaf):
    rng = random.Random(seed)
    flows = []
    for group in range(groups):
        for member in range(hosts_per_leaf):
            flows.append(dict(fid=len(flows), group=f'g{group}', scheduled_s=group * .85,
                              host=member, size_bytes=round((1.1 + .65 * ((member+group) % 4)) *
                                                          rng.uniform(.94, 1.06) * 1e6)))
    for host in (0, hosts_per_leaf-1):
        flows.append(dict(fid=len(flows), group=None, scheduled_s=0.0, host=host,
                          size_bytes=round(8e6 * rng.uniform(.94, 1.06))))
    return flows


def percentile(values, probability):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(len(values)*probability)-1)]


def run(args):
    from mininet.log import setLogLevel
    setLogLevel('warning')
    model = load_model(args.checkpoint) if args.policy.startswith('ddqn') else None
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if model else None
    source_hashes = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ('mininet_joint.py','joint_policy.py','mininet_coflow.py')}
    specifications = workload(args.seed, args.groups, args.hosts_per_leaf)
    workload_hash = hashlib.sha256(json.dumps(specifications, sort_keys=True).encode()).hexdigest()
    of = OpenFlow()
    net, hosts, leaves, spines = make_network(args.spines, args.hosts_per_leaf, args.link_mbit, args.access_mbit)
    processes, flows, actions, events, decisions = [], [], [], [], []
    available = [True] * args.spines
    moves, repairs, recovered = 0, 0, False
    previous_etas, previous_progress = {}, {}
    feature_low = [math.inf] * len(FEATURES)
    feature_high = [-math.inf] * len(FEATURES)
    quantum_per_second = (args.link_mbit / 8) / 12.5
    equivalent_scale = 12.5 / ((args.link_mbit/8)*args.interval) if args.policy == 'ddqn_service_normalized' else 1.0
    with tempfile.TemporaryDirectory(prefix='joint-mininet-') as directory:
        def spawn(mode, flow):
            host = flow['source'] if mode == 'send' else flow['destination']
            process = host.popen([sys.executable, str(Path(__file__).resolve()), '_worker', mode,
                                  flow['destination'].IP(), str(flow['port']), str(flow['size_bytes']),
                                  str(flow['report'])], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            processes.append(process)
            return process

        def install(flow, target, reason, now):
            old = flow['path']
            if old == target:
                return
            call_start, write_start, wall_start = of.calls, of.writes, time.perf_counter()
            output_port = args.hosts_per_leaf + target + 1
            for leaf, match in zip(leaves, flow['matches']):
                entry = f'{match},actions=output:{output_port}'
                if old is None:
                    of.run('add-flow', leaf.name, entry)
                else:
                    of.run('--strict', 'mod-flows', leaf.name, entry)
                if not any(f'cookie=0x{flow["port"]:x},' in line and
                           line.endswith(f'actions=output:{output_port}')
                           for line in of.run('dump-flows', leaf.name).splitlines()):
                    raise RuntimeError(f'Route verification failed for flow {flow["fid"]} on {leaf.name}')
            flow['path'] = target
            flow['last_move_s'] = now
            actions.append(dict(elapsed_s=time.monotonic()-origin, fid=flow['fid'], group=flow['group'],
                                old=old, new=target, reason=reason, verified=True,
                                observed_remaining_bytes=flow['remaining'],
                                receiver_already_completed=flow['done_s'] is not None,
                                openflow_calls=of.calls-call_start, openflow_writes=of.writes-write_start,
                                apply_wall_ms=(time.perf_counter()-wall_start)*1000))

        def update_reports():
            for flow in flows:
                if flow['report'].exists():
                    count, stamp = json.loads(flow['report'].read_text(encoding='ascii'))
                    if count != flow['received']:
                        flow['history'].append((stamp-origin, count))
                        flow['received'] = count
                    if count == flow['size_bytes']:
                        flow['done_s'] = stamp-origin

        def eta_seconds(flow, target, active):
            # Remaining-byte backlog comes exclusively from delayed receiver reports.
            same_path = [other for other in active if other is not flow and other['path'] == target]
            path_backlog = flow['remaining'] + sum(other['remaining'] for other in same_path)
            same_host = [other for other in active if other is not flow and other['host'] == flow['host']]
            access_backlog = flow['remaining'] + sum(other['remaining'] for other in same_host)
            return max(path_backlog*8/(args.link_mbit*1e6), access_backlog*8/(args.access_mbit*1e6))

        try:
            for spec in specifications:
                src, dst = hosts[spec['host']], hosts[args.hosts_per_leaf+spec['host']]
                src.setARP(dst.IP(), dst.MAC())
                dst.setARP(src.IP(), src.MAC())
                port = 7400 + spec['fid']
                prefix = f'cookie=0x{port:x},priority=100,tcp'
                matches = [f'{prefix},nw_src={a.IP()},nw_dst={b.IP()},tp_{side}={port}'
                           for a, b, side in ((src, dst, 'dst'), (dst, src, 'src'))]
                flow = dict(**spec, source=src, destination=dst, port=port, matches=matches,
                            report=Path(directory)/f'{spec["fid"]}.json', history=[], received=0,
                            path=None, start_s=None, done_s=None, last_move_s=-999.0,
                            remaining=spec['size_bytes'], observed_stamp=None, observed_bytes=0)
                flows.append(flow)
                for direction, match in enumerate(matches):
                    of.run('add-flow', leaves[1-direction].name, f'{match},actions=output:{spec["host"]+1}')
                    for spine in spines:
                        of.run('add-flow', spine.name, f'{match},actions=output:{2-direction}')
                flow['receiver'] = spawn('recv', flow)
            ready_deadline = time.monotonic()+8
            while not all(flow['report'].with_suffix('.ready').exists() for flow in flows):
                if time.monotonic() > ready_deadline:
                    raise RuntimeError('TCP receiver startup timed out')
                time.sleep(.02)
            setup_calls, setup_writes = of.calls, of.writes
            origin = time.monotonic()
            timeline = iter([(args.fault_at, 1, False), (args.restore_at, 1, True)])
            event = next(timeline, None)
            while (now := time.monotonic()-origin) < args.timeout:
                tick_wall, tick_cpu = time.perf_counter(), time.process_time()
                calls_before, writes_before = of.calls, of.writes
                while event and now >= event[0]:
                    scheduled, path, up = event
                    net.configLinkStatus(leaves[0].name, spines[path].name, 'up' if up else 'down')
                    interfaces = leaves[0].connectionsTo(spines[path])[0]
                    if any(interface.isUp() != up for interface in interfaces):
                        raise RuntimeError('Injected link state verification failed')
                    available[path] = up
                    recovered = recovered or up
                    events.append(dict(scheduled_s=scheduled, elapsed_s=time.monotonic()-origin, path=path, up=up))
                    event = next(timeline, None)
                update_reports()
                for flow in flows:
                    report = next(((stamp,count) for stamp,count in reversed(flow['history'])
                                   if stamp <= now-args.delay), None)
                    flow['observed_stamp'] = report[0] if report else None
                    flow['observed_bytes'] = report[1] if report else 0
                    flow['remaining'] = max(0, flow['size_bytes']-flow['observed_bytes'])
                if all(flow['done_s'] is not None for flow in flows):
                    break
                active = [flow for flow in flows if flow['start_s'] is not None and flow['remaining'] > 0]
                for flow in active:
                    if not available[flow['path']]:
                        target = min((p for p in range(args.spines) if available[p]),
                                     key=lambda p: (eta_seconds(flow, p, active), p))
                        install(flow, target, 'failure', now)
                        repairs += 1
                for flow in flows:
                    if flow['start_s'] is None and now >= flow['scheduled_s']:
                        target = min((p for p in range(args.spines) if available[p]),
                                     key=lambda p: (eta_seconds(flow, p, active), p))
                        install(flow, target, 'admission', now)
                        flow['start_s'] = time.monotonic()-origin
                        flow['sender'] = spawn('send', flow)
                        active.append(flow)
                etas = {flow['fid']: {p: eta_seconds(flow, p, active)*quantum_per_second
                                     for p in range(args.spines) if available[p]} for flow in active}
                group_names = sorted({flow['group'] for flow in active if flow['group'] is not None})
                group_info = {}
                for group in group_names:
                    members = [flow for flow in flows if flow['group'] == group]
                    remaining = sum(flow['remaining'] for flow in members)
                    total = sum(flow['size_bytes'] for flow in members)
                    group_info[group] = dict(remaining=remaining, total=total, progress=1-remaining/total,
                                            completed=sum(flow['remaining']==0 for flow in members)/len(members),
                                            first=min(flow['start_s'] for flow in members if flow['start_s'] is not None))
                candidates = []
                limit = max(0,args.budget-1) if args.policy == 'group_reserve' and not recovered else args.budget
                if args.policy == 'admission_only':
                    limit = 0
                for flow in active:
                    if (flow['group'] is None or flow['observed_stamp'] is None or
                            now-flow['last_move_s'] < args.cooldown or flow['remaining'] < args.min_remaining_bytes):
                        continue
                    old_eta = etas[flow['fid']][flow['path']]
                    other_eta = max((etas[other['fid']][other['path']] for other in active
                                     if other['group'] == flow['group'] and other is not flow), default=0.0)
                    info = group_info[flow['group']]
                    for target, target_eta in etas[flow['fid']].items():
                        gain = old_eta-target_eta
                        if target == flow['path'] or gain <= max(args.gain_threshold*quantum_per_second, .18*old_eta):
                            continue
                        priority = (.35*gain + max(other_eta,old_eta)-max(other_eta,target_eta))/(1+.04*flow['remaining']/1e6/12.5)
                        historical = dict(previous_old_eta=previous_etas.get((flow['fid'],flow['path']),old_eta)*equivalent_scale,
                                          previous_target_eta=previous_etas.get((flow['fid'],target),target_eta)*equivalent_scale,
                                          group_completed_member_fraction=info['completed'],
                                          group_unfinished_member_fraction=1-info['completed'],
                                          previous_group_progress=previous_progress.get(flow['group'],info['progress']),
                                          group_age_quanta=(now-info['first'])*quantum_per_second*equivalent_scale,
                                          since_move_quanta=(now-flow['last_move_s'])*quantum_per_second*equivalent_scale,
                                          is_group_tail=old_eta>=other_eta,
                                          telemetry_age_quanta=(now-flow['observed_stamp'])*quantum_per_second*equivalent_scale,
                                          active_group_count=len(group_names))
                        encoded_priority = ((.35*gain+max(other_eta,old_eta)-max(other_eta,target_eta))*equivalent_scale /
                                            (1+.04*flow['remaining']/1e6*equivalent_scale/12.5))
                        inputs = dict(old_eta=old_eta*equivalent_scale,target_eta=target_eta*equivalent_scale,
                                      other_eta=other_eta*equivalent_scale,
                                      remaining_mb=flow['remaining']/1e6*equivalent_scale,
                                      group_remaining_mb=info['remaining']/1e6*equivalent_scale,
                                      group_total_mb=info['total']/1e6*equivalent_scale,
                                      budget_remaining=max(0,args.budget-moves),budget_total=args.budget,
                                      is_group=True,priority=encoded_priority,history=historical)
                        features = encode_candidate(**inputs)
                        candidates.append(dict(fid=flow['fid'],path=target,priority=priority,features=features,inputs=inputs))
                shortlist = sorted(candidates,key=lambda item:(-item['priority'],item['fid'],item['path']))[:12]
                observations_before_action = [dict(fid=f['fid'],group=f['group'],host=f['host'],
                                                   size_bytes=f['size_bytes'],path=f['path'],
                                                   start_s=f['start_s'],last_move_s=f['last_move_s'],
                                                   remaining_bytes=f['remaining'],
                                                   received_bytes_observed=f['observed_bytes'],
                                                   report_elapsed_s=f['observed_stamp'],
                                                   missing_report=f['observed_stamp'] is None)
                                              for f in active]
                selection, score_rows, inference_ms = None, [], 0.0
                reason = 'no_eligible_candidate' if not shortlist else 'budget_exhausted' if moves >= limit else 'decision'
                if reason == 'decision':
                    context = {(item['fid'],item['path']):item['features'] for item in shortlist}
                    context[None] = encode_candidate(**shortlist[0]['inputs'],keep=True)
                    infer_start = time.perf_counter()
                    if model:
                        scores = model.scores(context)
                        selection = max(scores,key=scores.__getitem__)
                    else:
                        scores = {key:None for key in context}
                        selection = next(iter(context))
                    inference_ms = (time.perf_counter()-infer_start)*1000
                    raw_inputs = {(item['fid'],item['path']):item['inputs'] for item in shortlist}
                    raw_inputs[None] = dict(shortlist[0]['inputs'],keep=True)
                    score_rows = [dict(action=list(key) if key else None,features=list(features),
                                       q=scores[key],encoder_inputs=raw_inputs[key])
                                  for key,features in context.items()]
                    for features in context.values():
                        for index,value in enumerate(features):
                            feature_low[index] = min(feature_low[index],value)
                            feature_high[index] = max(feature_high[index],value)
                    if selection is not None:
                        fid,target = selection
                        install(flows[fid],target,'voluntary',now)
                        moves += 1
                previous_etas = {(fid,p):value for fid,paths in etas.items() for p,value in paths.items()}
                previous_progress = {group:info['progress'] for group,info in group_info.items()}
                decisions.append(dict(elapsed_s=now,available_paths=list(available),reason=reason,
                                      candidate_count=len(candidates),shortlist_count=len(shortlist),
                                      action=list(selection) if selection else None,remaining_budget=args.budget-moves,
                                      scores=score_rows,inference_wall_ms=inference_ms,
                                      controller_wall_ms=(time.perf_counter()-tick_wall)*1000,
                                      controller_cpu_ms=(time.process_time()-tick_cpu)*1000,
                                      openflow_calls=of.calls-calls_before,openflow_writes=of.writes-writes_before,
                                      observation_timing='after admission/fault repair, before voluntary action',
                                      observation=observations_before_action))
                time.sleep(max(0,args.interval-(time.perf_counter()-tick_wall)))
            end = time.monotonic()-origin
            update_reports()
            public = [{key:flow[key] for key in ('fid','group','scheduled_s','host','size_bytes','received','start_s','done_s')}
                      for flow in flows]
            groups = {}
            for group in sorted({flow['group'] for flow in flows if flow['group'] is not None}):
                members = [flow for flow in public if flow['group']==group]
                starts = [flow['start_s'] for flow in members if flow['start_s'] is not None]
                start = min(starts) if starts else None
                done = max(flow['done_s'] for flow in members) if all(flow['done_s'] is not None for flow in members) else None
                groups[group] = dict(arrival_s=start,completion_s=done,cct_s=done-start if done is not None else None)
            ccts = [group['cct_s'] for group in groups.values() if group['cct_s'] is not None]
            result = dict(policy=args.policy,seed=args.seed,repeat=args.repeat,workload_sha256=workload_hash,
                          specifications=specifications,checkpoint=str(args.checkpoint) if model else None,
                          checkpoint_sha256=checkpoint_hash,model_metadata=model.metadata if model else None,
                          implementation_sha256=source_hashes,
                          feature_schema='joint-ddqn-v2',feature_names=FEATURES,
                          feature_ranges={name:[lo,hi] if math.isfinite(lo) else None
                                          for name,lo,hi in zip(FEATURES,feature_low,feature_high)},
                          eta_conversion=('ETA_quanta = ETA_seconds / control_interval_seconds'
                                          if args.policy=='ddqn_service_normalized' else
                                          'ETA_quanta = ETA_seconds * nominal_link_MBps / 12.5'),
                          input_normalization=dict(mode='service_time' if args.policy=='ddqn_service_normalized' else 'physical_bytes',
                                                   equivalent_byte_and_eta_scale=equivalent_scale,
                                                   actual_megabytes_per_control_tick=(args.link_mbit/8)*args.interval,
                                                   candidate_ranking='Shared physical ETA/remaining-byte score for all policies'),
                          transfer_scope=('Frozen model with explicit service-time input normalization on TCP'
                                          if args.policy=='ddqn_service_normalized' else
                                          'Frozen fluid-trained model deployed on TCP without adaptation'),
                          active_control_enabled=args.policy!='admission_only',
                          configuration=vars(args),runtime_s=end,coflows=groups,flows=public,
                          mean_cct_s=statistics.mean(ccts) if len(ccts)==len(groups) else None,
                          max_cct_s=max(ccts) if len(ccts)==len(groups) else None,
                          unfinished_flows=sum(flow['done_s'] is None for flow in public),
                          unfinished_coflows=sum(group['cct_s'] is None for group in groups.values()),
                          voluntary_moves=moves,fault_repairs=repairs,actions=actions,events=events,decisions=decisions,
                          control=dict(cpu_scope='Python controller process; excludes ovs-ofctl and TCP workers',
                                       setup_openflow_calls=setup_calls,setup_openflow_writes=setup_writes,
                                       online_openflow_calls=of.calls-setup_calls,online_openflow_writes=of.writes-setup_writes,
                                       admission_openflow_writes=sum(a['openflow_writes'] for a in actions if a['reason']=='admission'),
                                       voluntary_openflow_writes=sum(a['openflow_writes'] for a in actions if a['reason']=='voluntary'),
                                       failure_openflow_writes=sum(a['openflow_writes'] for a in actions if a['reason']=='failure'),
                                       openflow_total_wall_ms=of.wall_ms,
                                       mean_controller_cpu_ms=statistics.mean(d['controller_cpu_ms'] for d in decisions),
                                       p95_controller_wall_ms=percentile([d['controller_wall_ms'] for d in decisions],.95),
                                       max_controller_wall_ms=max(d['controller_wall_ms'] for d in decisions),
                                       inference_p95_ms=percentile([d['inference_wall_ms'] for d in decisions if d['scores']],.95)))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.communicate()
            net.stop()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',choices=['group_rule','group_reserve','admission_only','ddqn','ddqn_service_normalized'],required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=41)
    parser.add_argument('--repeat',type=int,default=0)
    parser.add_argument('--spines',type=int,choices=[2,4],default=4)
    parser.add_argument('--hosts-per-leaf',type=int,default=4)
    parser.add_argument('--groups',type=int,default=4)
    parser.add_argument('--link-mbit',type=float,default=10.0)
    parser.add_argument('--access-mbit',type=float,default=50.0)
    parser.add_argument('--timeout',type=float,default=32.0)
    parser.add_argument('--interval',type=float,default=.25)
    parser.add_argument('--delay',type=float,default=.25)
    parser.add_argument('--budget',type=int,default=8)
    parser.add_argument('--cooldown',type=float,default=.75)
    parser.add_argument('--min-remaining-bytes',type=int,default=500000)
    parser.add_argument('--gain-threshold',type=float,default=.3)
    parser.add_argument('--fault-at',type=float,default=3.0)
    parser.add_argument('--restore-at',type=float,default=6.0)
    args = parser.parse_args()
    if args.policy.startswith('ddqn') and args.checkpoint is None:
        parser.error('ddqn requires --checkpoint')
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    if (args.hosts_per_leaf<2 or args.groups<2 or min(args.link_mbit,args.access_mbit,args.interval)<=0 or
            min(args.delay,args.budget,args.cooldown,args.gain_threshold)<0 or
            not 0<args.fault_at<args.restore_at<args.timeout):
        parser.error('invalid topology, delay, budget, or timing')
    # Advisory lock only for this family of scripts. Existing bridges are checked separately.
    import fcntl
    with open('/tmp/rl-sdn-mininet-joint.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result = run(args)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,default=str)+'\n',encoding='utf8')
    print(json.dumps({key:result[key] for key in ('policy','mean_cct_s','max_cct_s','unfinished_flows','voluntary_moves','fault_repairs')}))


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        worker(sys.argv[2:])
    else:
        main()
