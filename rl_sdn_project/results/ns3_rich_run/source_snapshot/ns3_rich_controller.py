"""Causal measured telemetry, delayed-actuation prediction, and group interactions.

Projected ETA is a fluid heuristic, not an oracle for DCQCN. ACK outstanding
bytes already include queued bytes: queue service and backlog service are
combined with max(), never added as if they were disjoint work.
"""
from collections import defaultdict, Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time
from joint_policy import encode_candidate, log_feature as lf, signed_log_feature as slf
from ns3_rich_policy import FEATURES, load_model


def measured_rate(current, previous, key, dt_ns):
    """Monotonic byte counter delta -> bits/s; unavailable/reset -> None."""
    if previous is None or dt_ns <= 0 or key not in current or key not in previous:
        return None
    delta = current[key] - previous[key]
    return delta * 8e9 / dt_ns if delta >= 0 else None


def project_remaining(remaining, ack_rate_bps, sample_time_ns, decision_time_ns, control_delay_ns):
    if sample_time_ns > decision_time_ns or control_delay_ns < 0 or ack_rate_bps < 0:
        raise ValueError('Noncausal time or negative rate')
    horizon = decision_time_ns - sample_time_ns + control_delay_ns
    return max(0., remaining - ack_rate_bps / 8 * horizon / 1e9)


def path_edges(flow, path):
    return ((flow['src_leaf'], path['spine']), (path['spine'], flow['dst_leaf']))


def service_edges(flow, path):
    """Fabric plus unchanged host access bottlenecks; all links share run rate."""
    edges = path_edges(flow,path)
    if 'src' in flow: edges += (('host_up',flow['src']),)
    if 'dst' in flow: edges += (('host_down',flow['dst']),)
    return edges


def projected_metrics(active, remaining_by_fid, assignments, paths, queues=None):
    """Return per-flow seconds and group-max seconds using shared-link work.

active is fid -> observed flow with optional coflow. paths[(fid,port)] supplies
the two directed links and bps. queues maps directed edge -> measured/projected
bytes. No realized completion or future trace is accepted by this function.
"""
    queues = queues or {}
    loads = defaultdict(float); memberships = defaultdict(set)
    for fid, flow in active.items():
        p = paths.get((fid, assignments.get(fid)))
        if not p: continue
        for edge in service_edges(flow, p):
            loads[edge] += remaining_by_fid.get(fid, 0.)
            if remaining_by_fid.get(fid, 0.) > 0: memberships[edge].add(fid)
    etas = {}; unavailable = []
    for fid, flow in active.items():
        p = paths.get((fid, assignments.get(fid)))
        left = remaining_by_fid.get(fid, 0.)
        if left <= 0:
            etas[fid] = 0.; continue
        if not p:
            # Explicitly unresolved, not completed. A finite 200ms horizon
            # surrogate avoids turning missing connectivity into zero ETA.
            unavailable.append(fid)
            etas[fid] = flow.get('unavailable_eta_s',.2); continue
        cap = p['bps'] / 8
        # Rate limit is known controller state, not a measured data rate.
        limiter = max(1., min(cap, flow.get('qp_rate_bps', p['bps']) / 8))
        etas[fid] = max(left/limiter, *(max(loads[e],queues.get(e,0.))/cap for e in service_edges(flow,p)))
    groups = {}; group_members = defaultdict(set)
    for fid, f in active.items():
        gid = f.get('coflow')
        if gid is not None:
            groups[gid] = max(groups.get(gid, 0.), etas[fid])
            group_members[gid].add(fid)
    return dict(etas=etas, groups=groups, loads=dict(loads), memberships=dict(memberships),
                total_group_eta=sum(groups.values()), unavailable_fids=unavailable,
                group_members=dict(group_members))


def counterfactual_metrics(base, active, remaining, assignments, paths, queues, fid, new_port):
    """Exactly the same heuristic as a full rebuild, updating affected flows."""
    flow = active[fid]
    old_path = paths.get((fid,assignments[fid])); new_path = paths.get((fid,new_port))
    if old_path is None or new_path is None:
        changed = dict(assignments); changed[fid] = new_port
        return projected_metrics(active,remaining,changed,paths,queues)
    old_edges = set(service_edges(flow,old_path)); new_edges = set(service_edges(flow,new_path))
    removed = old_edges-new_edges; added = new_edges-old_edges
    changed_edges = removed|added; work = remaining[fid]
    loads = dict(base['loads'])
    for edge in removed: loads[edge] = max(0.,loads.get(edge,0.)-work)
    for edge in added: loads[edge] = loads.get(edge,0.)+work
    affected = {fid}
    for edge in changed_edges: affected.update(base['memberships'].get(edge,()))
    etas = dict(base['etas']); groups = dict(base['groups']); affected_groups = set()
    for member in affected:
        f = active[member]; p = new_path if member==fid else paths.get((member,assignments[member]))
        left = remaining.get(member,0.)
        if left <= 0: etas[member] = 0.
        elif p is None: etas[member] = f.get('unavailable_eta_s',.2)
        else:
            cap = p['bps']/8; limiter = max(1.,min(cap,f.get('qp_rate_bps',p['bps'])/8))
            etas[member] = max(left/limiter,*(max(loads[e],queues.get(e,0.))/cap for e in service_edges(f,p)))
        if f.get('coflow') is not None: affected_groups.add(f['coflow'])
    for gid in affected_groups: groups[gid] = max(etas[v] for v in base['group_members'][gid])
    return dict(etas=etas,groups=groups,total_group_eta=sum(groups.values()))


class Controller:
    def __init__(self, model_path, manifest, config, output):
        self.config = config; self.policy = config.get('policy','rich_ddqn')
        rows = manifest['flows'] if isinstance(manifest, dict) else manifest
        self.rows = {r['fid']:r for r in rows}
        self.groups = defaultdict(list)
        for r in rows:
            if r.get('coflow') is not None: self.groups[r['coflow']].append(r['fid'])
        self.model = load_model(model_path) if model_path else None
        self.model_sha = hashlib.sha256(Path(model_path).read_bytes()).hexdigest() if model_path else None
        self.output = Path(output); self.output.mkdir(parents=True,exist_ok=True)
        self.log = (self.output/'decisions.jsonl').open('w',encoding='utf-8')
        self.prediction_log = (self.output/'prediction_checks.jsonl').open('w',encoding='utf-8')
        self.budget = int(config.get('budget',24)); self.submitted = self.applied = self.opportunities = self.keeps = 0
        self.last_move = {}; self.previous = None; self.previous_rates = {}; self.previous_etas = {}; self.previous_progress = {}
        self.wall = []; self.decision_wall = []; self.rejections = Counter(); self.mask_reasons = Counter()
        self.feature_min = [float('inf')]*56; self.feature_max = [float('-inf')]*56
        self.rng = random.Random(config.get('seed',config.get('exploration_seed',0)))
        self.epsilon = config.get('epsilon',0.); self.pending_predictions = []
        self.nominal_bps = config.get('nominal_bps',100e9)
        # Fixed 1ms unit, independent of fabric capacity. Bytes remain physical.
        self.eta_scale = 1000.

    @staticmethod
    def _devices(flows):
        devices = {}
        for f in flows.values():
            for p in f['paths']:
                for edge,name in zip(path_edges(f,p),('upstream','downstream')):
                    if name in p: devices[edge] = p[name]
        return devices

    def on_apply(self,event):
        if event.get('applied'):
            self.applied += 1
            self.last_move[event['fid']] = event['time_ns']
        else: self.rejections[event.get('reason','unknown')] += 1

    def close(self):
        if not self.log.closed: self.log.close()
        if not self.prediction_log.closed:
            for prediction in self.pending_predictions:
                self.prediction_log.write(json.dumps(dict(prediction,evaluated_sample_ns=None,
                    flow_measurement_available=False,missing_reason='no_sample_at_or_after_apply_due'))+'\n')
            self.pending_predictions=[]
            self.prediction_log.close()

    def _score_predictions(self, sample, active, devices):
        retained = []
        for p in self.pending_predictions:
            if sample < p['apply_due_ns']:
                retained.append(p); continue
            fid = p['fid']; f = active.get(fid)
            # Missing QP is not silently labelled completed: separate coverage.
            record = dict(p, evaluated_sample_ns=sample, sample_offset_ns=sample-p['apply_due_ns'],
                          flow_measurement_available=f is not None)
            if f is not None:
                actual = max(0,f['size']-f['acked'])
                record.update(actual_remaining_bytes=actual,remaining_error_bytes=p['predicted_remaining_bytes']-actual)
            else:
                record['missing_reason']='qp_absent_in_future_sample'
            actual_q = [devices[e]['queue_bytes'] for e in p['target_edges'] if e in devices]
            if len(actual_q)==len(p['target_edges']):
                record.update(actual_target_queue_bytes=max(actual_q,default=0),
                              target_queue_error_bytes=p['predicted_target_queue_bytes']-max(actual_q,default=0))
            self.prediction_log.write(json.dumps(record)+'\n')
        self.pending_predictions = retained

    def observe(self, obs):
        begin = time.perf_counter()
        now = int(obs['time_ns']); sample = int(obs.get('sample_time_ns',now))
        delay = int(self.config.get('control_delay_ns',6000000)); horizon = now-sample+delay
        if horizon < 0 or sample > now: raise ValueError('Noncausal observation')
        active = {f['fid']:dict(f,coflow=self.rows[f['fid']].get('coflow')) for f in obs['flows']}
        previous = {f['fid']:f for f in self.previous['flows']} if self.previous else {}
        dt = sample-self.previous.get('sample_time_ns',self.previous['time_ns']) if self.previous else 0
        if self.previous and dt <= 0: raise ValueError('Samples must be strictly increasing')
        devices = self._devices(active); old_devices = self._devices(previous)
        self._score_predictions(sample,active,devices)
        paths = {(fid,p['port']):p for fid,f in active.items() for p in f['paths']}
        assignments = {fid:f['port'] for fid,f in active.items()}
        remaining = {fid:max(0,f['size']-f['acked']) for fid,f in active.items()}
        queues = {e:d.get('queue_bytes',0) for e,d in devices.items()}
        projected_q = {}; utilization = {}; queue_slope = {}; pfc_rate = {}
        for e,d in devices.items():
            old = old_devices.get(e); bps = d.get('bandwidth_bps',self.nominal_bps)
            rate = measured_rate(d,old,'tx_dequeued_bytes',dt)
            utilization[e] = min(2., max(0.,(rate or 0)/max(1,bps)))
            slope = (d['queue_bytes']-old['queue_bytes'])/dt if old and dt>0 else 0.
            queue_slope[e] = slope*1000000/1e6  # MB per ms
            projected_q[e] = max(0., min(9e6, d.get('queue_bytes',0)+slope*horizon))
            pfc_rate[e] = max(0,d.get('pfc_rx_pause',0)-old.get('pfc_rx_pause',0))/(dt/1e6) if old and dt>0 else 0.
        current = projected_metrics(active,remaining,assignments,paths,queues)
        ack_rates = {}; wire_rates = {}; measured = {}; projected = {}; projected_sources = {}
        for fid,f in active.items():
            ack = measured_rate(f,previous.get(fid),'acked',dt)
            wire = measured_rate(f,previous.get(fid),'tx_wire_bytes',dt)
            measured[fid] = ack is not None and wire is not None
            ack_rates[fid] = ack or 0.; wire_rates[fid] = wire or 0.
            # Before two samples, conservative extrapolation uses zero progress.
            projected[fid] = project_remaining(remaining[fid],ack or 0.,sample,now,delay)
            projected_sources[fid] = 'measured_ack_delta' if ack is not None else 'no_rate_zero_progress'
        projected_base = projected_metrics(active,projected,assignments,paths,projected_q)
        host_now = {x['host']:x for x in obs.get('host_cnp',[])}
        host_old = {x['host']:x for x in (self.previous or {}).get('host_cnp',[])}
        def host_ecn(host):
            a,b = host_now.get(host,{}),host_old.get(host,{})
            key = 'cnp_ecn' if 'cnp_ecn' in a else 'ecn_cumulative'
            return max(0,a.get(key,0)-b.get(key,0))/(dt/1e6) if b and dt>0 else 0.
        group_total = {g:sum(self.rows[f]['bytes'] for f in members) for g,members in self.groups.items()}
        group_left = {g:sum(remaining.get(f,self.rows[f]['bytes'] if self.rows[f]['start_s']*1e9>sample else 0) for f in members)
                      for g,members in self.groups.items()}
        progress = {g:1-group_left[g]/max(1,group_total[g]) for g in self.groups}
        proposals = []; exclusions = Counter()
        allowed = self.submitted<self.budget and not obs.get('pending',False)
        if not allowed: exclusions['pending' if obs.get('pending') else 'budget_exhausted'] += 1
        for fid,f in sorted(active.items()):
            if not allowed: continue
            if remaining[fid] < self.config.get('min_remaining_bytes',2e6):
                exclusions['below_min_remaining'] += 1; continue
            if now-self.last_move.get(fid,-10**18) < self.config.get('cooldown_ns',3000000):
                exclusions['cooldown'] += 1; continue
            oldpath = paths.get((fid,f['port']))
            if oldpath is None:
                exclusions['current_path_unavailable_in_sample'] += 1; continue
            for p in f['paths']:
                if p['port'] == f['port']: continue
                # No positive-gain/predicted-completion filtering: the model can
                # learn KEEP vs harmful or stale but physically feasible moves.
                token = f"{fid}:{p['port']}:{sample//1000000}".encode()
                order = int.from_bytes(hashlib.sha256(token).digest()[:8],'big')
                proposals.append((order,fid,p))
        proposals.sort(key=lambda x:(x[0],x[1],x[2]['port']))
        exclusions['candidate_cap'] = max(0,len(proposals)-self.config.get('candidate_limit',32))
        proposals = proposals[:self.config.get('candidate_limit',32)]
        context = {}; details = {}; current_candidate_etas = {}
        for _,fid,p in proposals:
            f = active[fid]; gid = f.get('coflow'); grouped = gid is not None
            members = self.groups.get(gid,[]); peers = [v for v in members if v in active and v!=fid]
            target = counterfactual_metrics(current,active,remaining,assignments,paths,queues,fid,p['port'])
            projected_target = counterfactual_metrics(projected_base,active,projected,assignments,paths,projected_q,fid,p['port'])
            old_eta = current['etas'][fid]*self.eta_scale; target_eta = target['etas'][fid]*self.eta_scale
            other = max((current['etas'][v] for v in peers),default=0)*self.eta_scale
            gain = projected_base['total_group_eta']-projected_target['total_group_eta']
            if abs(gain)<1e-12: gain=0.  # Ignore sub-nanosecond roundoff, not physical gain.
            penalty = max((projected_target['groups'].get(g,0)-value for g,value in projected_base['groups'].items() if g!=gid),default=0)
            projected_gain = (projected_base['etas'][fid]-projected_target['etas'][fid])*self.eta_scale
            priority = (.35*max(0,old_eta-target_eta)+max(old_eta,other)-max(target_eta,other))/(1+.04*remaining[fid]/1e6/12.5)
            completed = sum(self.rows[v]['start_s']*1e9<=sample and v not in active for v in members)
            history = dict(previous_old_eta=self.previous_etas.get((fid,f['port']),old_eta),
                previous_target_eta=self.previous_etas.get((fid,p['port']),target_eta),
                group_completed_member_fraction=completed/max(1,len(members)),
                group_unfinished_member_fraction=(len(members)-completed)/max(1,len(members)),
                previous_group_progress=self.previous_progress.get(gid,progress.get(gid,0)),
                group_age_quanta=max(0,sample-min((self.rows[v]['start_s']*1e9 for v in members),default=sample))/1e6,
                since_move_quanta=(now-self.last_move.get(fid,now-30000000))/1e6,
                is_group_tail=grouped and old_eta>=other,telemetry_age_quanta=(now-sample)/1e6,
                active_group_count=len(current['groups']))
            base = encode_candidate(old_eta,target_eta,other,remaining[fid]/1e6,group_left.get(gid,0)/1e6,
                group_total.get(gid,0)/1e6,self.budget-self.submitted,self.budget,grouped,priority=priority,history=history)
            old_edges = path_edges(f,paths[(fid,f['port'])]); new_edges = path_edges(f,p)
            def maxedge(values,edges): return max((values.get(e,0) for e in edges),default=0)
            def contenders(edges):
                return set().union(*(current['memberships'].get(e,set()) for e in edges))-{fid}
            old_comp = contenders(old_edges); target_comp = contenders(new_edges)
            shared = len(set(peers)&old_comp)/max(1,len(peers))
            extra = [lf(maxedge(queues,old_edges)/1e6),lf(maxedge(queues,new_edges)/1e6),
                maxedge(utilization,old_edges),maxedge(utilization,new_edges),
                slf(maxedge(queue_slope,old_edges)),slf(maxedge(queue_slope,new_edges)),
                min(2,ack_rates[fid]/self.nominal_bps),min(2,wire_rates[fid]/self.nominal_bps),
                max(-2,min(2,(ack_rates[fid]-self.previous_rates.get(fid,ack_rates[fid]))/self.nominal_bps)),
                f.get('dcqcn_alpha',0),min(2,f.get('qp_rate_bps',0)/self.nominal_bps),
                lf(host_ecn(f['src'])),lf(host_ecn(f['dst'])),
                lf(maxedge(pfc_rate,old_edges)),lf(maxedge(pfc_rate,new_edges)),
                (now-sample)/1e7,delay/1e7,projected[fid]/max(1,remaining[fid]),
                lf(projected_base['etas'][fid]*self.eta_scale),lf(projected_target['etas'][fid]*self.eta_scale),
                slf(projected_gain),lf(maxedge(projected_q,old_edges)/1e6),lf(maxedge(projected_q,new_edges)/1e6),
                len(old_comp)/32,len(target_comp)/32,
                len({active[v]['coflow'] for v in old_comp if active[v]['coflow'] is not None})/16,
                len({active[v]['coflow'] for v in target_comp if active[v]['coflow'] is not None})/16,
                shared,slf(gain*self.eta_scale),lf(max(0,penalty)*self.eta_scale),slf(old_eta-other),float(measured[fid])]
            features = tuple(base)+tuple(extra)
            if len(features)!=56 or not all(map(math.isfinite,features)): raise ValueError('Invalid rich candidate')
            action = (fid,p['port']); context[action] = features
            details[action] = dict(teacher_score=gain*self.eta_scale,legacy_score=priority,
                predicted_remaining_bytes=projected[fid],remaining_bytes=remaining[fid],
                ack_rate_bps=ack_rates[fid],tx_wire_rate_bps=wire_rates[fid],rate_source=projected_sources[fid],
                old_queue_bytes=maxedge(queues,old_edges),target_queue_bytes=maxedge(queues,new_edges),
                predicted_target_queue_bytes=maxedge(projected_q,new_edges),target_edges=new_edges,
                projected_group_eta_gain_ms=gain*1000,other_group_eta_penalty_ms=max(0,penalty)*1000,
                projected_flow_gain_ms=projected_gain,old_eta_ms=old_eta,target_eta_ms=target_eta)
            current_candidate_etas[(fid,f['port'])] = old_eta; current_candidate_etas[action] = target_eta
        choice = teacher = None; scores = {}
        if context:
            anchor = next(iter(context)); keep = list(context[anchor]); keep[10] = 1.; keep[11] = 0.
            # KEEP preserves state but describes no counterfactual movement.
            for index in (3,4,44,52,53): keep[index] = 0.
            keep[1]=keep[0]; keep[13]=keep[12]; keep[15]=keep[14]
            for target_i,old_i in ((25,24),(27,26),(29,28),(38,37),(43,42),(46,45),(48,47),(50,49)):
                keep[target_i]=keep[old_i]
            context[None] = tuple(keep); details[None] = dict(teacher_score=0.,legacy_score=0.)
            # Deterministic KEEP on ties. Teacher is wholly causal.
            teacher = max(context,key=lambda k:(details[k]['teacher_score'],k is None))
            if self.policy in ('rich_ddqn','joint_ddqn'):
                if self.model is None: raise ValueError('DDQN needs a checkpoint')
                scores = self.model.scores(context)
                choice = max(scores,key=lambda k:(scores[k],k is None))
                if self.rng.random()<self.epsilon: choice = self.rng.choice(list(context))
            elif self.policy in ('rich_rule','predictive_rule'):
                scores = {k:details[k]['teacher_score'] for k in context}
                choice = teacher
                threshold = self.config.get('rule_threshold_ms',0.)
                if choice is not None and scores[choice]<=threshold: choice = None
            elif self.policy in ('legacy_rule','joint_rule'):
                scores = {k:details[k]['legacy_score'] for k in context}
                choice = max(scores,key=lambda k:(scores[k],k is None))
                if choice is not None:
                    d=details[choice]
                    if d['old_eta_ms']-d['target_eta_ms']<=max(1.,self.config.get('legacy_gain_fraction',.18)*d['old_eta_ms']): choice=None
            elif self.policy not in ('hold','joint_hold','fecmp','prolet'):
                raise ValueError('Unknown controller policy '+self.policy)
            self.opportunities += 1; self.keeps += choice is None
            for features in context.values():
                for i,v in enumerate(features):
                    self.feature_min[i]=min(self.feature_min[i],v); self.feature_max[i]=max(self.feature_max[i],v)
        elapsed = (time.perf_counter()-begin)*1000
        self.wall.append(elapsed)
        if context: self.decision_wall.append(elapsed)
        self.mask_reasons.update(exclusions)
        record = dict(time_ns=now,sample_time_ns=sample,apply_due_ns=now+delay,pending=obs.get('pending',False),
            active_flows=len(active),active_groups=len(current['groups']),policy=self.policy,choice=choice,
            teacher_action=teacher,epsilon=self.epsilon,model_sha256=self.model_sha,inference_wall_ms=elapsed,
            budget_remaining=self.budget-self.submitted,exclusions=dict(exclusions),
            candidates=[dict(action=k,q=scores.get(k),features=v,**details[k]) for k,v in context.items()])
        self.log.write(json.dumps(record)+'\n'); self.log.flush()
        self.previous=obs; self.previous_rates=ack_rates; self.previous_etas=current_candidate_etas; self.previous_progress=progress
        if choice is None: return None
        fid,port=choice; self.submitted+=1
        pred=details[choice]
        self.pending_predictions.append(dict(fid=fid,target_port=port,sample_time_ns=sample,decision_time_ns=now,
            apply_due_ns=now+delay,predicted_remaining_bytes=pred['predicted_remaining_bytes'],
            predicted_target_queue_bytes=pred['predicted_target_queue_bytes'],target_edges=pred['target_edges']))
        return fid,active[fid]['port'],port
