"""Read-only independent Q, raw-observation replay, and actuation acceptance checks.

Never starts a simulator or trains a model. The dense forward pass is implemented
here with NumPy; state is rebuilt from raw JOINT_OBS through the frozen Controller.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class NumpyScorer:
    """Independent dense implementation, without joint_policy.score/forward."""
    def __init__(self, payload):
        require(payload['schema']=='joint-ddqn-v2','Unexpected model schema')
        self.dim = int(payload['input_dim'])
        self.zero_rule = bool(payload['zero_rule_feature'])
        self.prior = float(payload['prior_weight'])
        self.layers = [(np.asarray(layer['weights'],dtype=np.float64),
                        np.asarray(layer['bias'],dtype=np.float64)) for layer in payload['layers']]
        dimension = self.dim
        for weight,bias in self.layers:
            require(weight.shape==(len(bias),dimension),'Invalid dense shape')
            require(np.isfinite(weight).all() and np.isfinite(bias).all(),'Nonfinite weights')
            dimension = len(bias)
        require(dimension==1,'Expected one Q score per candidate')

    def values(self, candidates):
        values = np.asarray(candidates,dtype=np.float64)[:,:self.dim].copy()
        require(np.isfinite(values).all(),'Nonfinite features')
        if self.zero_rule:
            values[:,11] = 0
        residual = self.prior*values[:,11]
        for index,(weight,bias) in enumerate(self.layers):
            values = values@weight.T+bias
            if index+1<len(self.layers):
                values = np.maximum(0,values)
        return values[:,0]+residual

    def scores(self, context):
        return dict(zip(context,(float(value) for value in self.values(list(context.values())))))


def frozen_controller(directory, protocol):
    frozen = directory/'source_snapshot'
    for name in ('joint_policy.py','ns3_joint_adapter.py'):
        require(sha(frozen/name)==protocol['source_sha256'][name],f'Frozen {name} hash mismatch')
    def load(name,path):
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    # The adapter captures this archived encoder; no mutable current source is used.
    prior = sys.modules.get('joint_policy')
    try:
        sys.modules['joint_policy'] = load('_acceptance_joint_policy',frozen/'joint_policy.py')
        return load('_acceptance_ns3_adapter',frozen/'ns3_joint_adapter.py').Controller
    finally:
        if prior is None:
            sys.modules.pop('joint_policy',None)
        else:
            sys.modules['joint_policy'] = prior


def recorded_forward(decisions,model,model_hash):
    total,opportunities,keeps,max_error = 0,0,0,0.0
    margins = []
    for row in decisions:
        require(row['epsilon']==0,'Nonzero evaluation epsilon')
        require(row['model_sha256']==model_hash,'Decision model hash differs')
        require(row['policy']=='joint_ddqn','Wrong learned policy')
        if not row['candidates']:
            require(row['choice'] is None,'Action without any candidate')
            continue
        candidates = row['candidates']
        actions = [item['action'] for item in candidates]
        require(actions.count(None)==1,'KEEP missing or duplicated')
        values = model.values([item['features'] for item in candidates])
        errors = [abs(float(value)-item['q']) for value,item in zip(values,candidates)]
        max_error = max(max_error,max(errors))
        require(max(errors)<=1e-9,'Independent NumPy Q differs by more than 1e-9')
        choice = actions[int(np.argmax(values))]
        require(choice==row['choice'],'Independent NumPy argmax differs')
        ranked = sorted(map(float,values),reverse=True)
        margins.append(ranked[0]-ranked[1] if len(ranked)>1 else None)
        opportunities += 1
        keeps += int(choice is None)
        total += len(candidates)
    return dict(candidate_scores=total,scored_decisions=opportunities,keep_decisions=keeps,
                max_numpy_q_error=max_error,strict_argmax_verified=True,
                minimum_q_margin=min((v for v in margins if v is not None),default=None))


def raw_replay(folder, measured, decisions, model, Controller, budget):
    stream = io.StringIO()
    controller = Controller(model,read(folder/'manifest.json')['flows'],budget,stream,
                            measured['model_sha256'],'joint_ddqn',epsilon=0.,exploration_seed=0)
    applications,observations = [],0
    feature_count,feature_error,q_error,post_apply = 0,0.0,0.0,0
    minimum_cooldown = None
    for line in (folder/'joint_ddqn/run.log').read_text(encoding='utf8').splitlines():
        if line.startswith('JOINT_APPLY '):
            event = json.loads(line[len('JOINT_APPLY '):])
            applications.append(event)
            controller.applied += int(event['applied'])
            if event['applied']:
                controller.last_move[event['fid']] = event['time_ns']/1e9
        elif line.startswith('JOINT_OBS '):
            obs = json.loads(line[len('JOINT_OBS '):])
            require(observations<len(decisions),'Raw observation count exceeds decisions')
            recorded = decisions[observations]
            stream.seek(0); stream.truncate(0)
            reply = controller.observe(obs)
            rebuilt = json.loads(stream.getvalue())
            for key in ('time_ns','pending','active_flows','active_groups','choice','policy','epsilon','unavailable_paths'):
                require(rebuilt[key]==recorded[key],f'Raw observation replay mismatch: {key}')
            require(len(rebuilt['candidates'])==len(recorded['candidates']),'Raw candidate count mismatch')
            active = {flow['fid']:flow for flow in obs['flows']}
            for got,wanted in zip(rebuilt['candidates'],recorded['candidates']):
                require(got['action']==wanted['action'],'Raw candidate order/action mismatch')
                diff = max(abs(x-y) for x,y in zip(got['features'],wanted['features']))
                feature_error = max(feature_error,diff)
                q_error = max(q_error,abs(got['q']-wanted['q']))
                require(diff<=1e-12,'Raw ACK/path reconstruction feature mismatch')
                require(abs(got['q']-wanted['q'])<=1e-9,'Raw ACK/path reconstruction Q mismatch')
                if got['action'] is not None:
                    fid,port = got['action']
                    require(port in {p['port'] for p in active[fid]['paths']},'Action chooses unavailable path')
                    if fid in controller.last_move:
                        age = obs['time_ns']/1e9-controller.last_move[fid]
                        require(age>=.003-1e-12,'Candidate before actual 3 ms cooldown')
                        expected_fraction = min(1,max(0,age/.03))
                        require(abs(got['features'][20]-expected_fraction)<=1e-12,'Applied-clock feature differs')
                        post_apply += 1
                        minimum_cooldown = age*1000 if minimum_cooldown is None else min(minimum_cooldown,age*1000)
                feature_count += 1
            if recorded['choice'] is None:
                require(reply.strip()=='-1 -1 -1','Unexpected KEEP response')
            else:
                fid,port = recorded['choice']
                require(reply.strip()==f'{fid} {active[fid]["port"]} {port}','Command differs from chosen flow/path')
            observations += 1
    require(observations==len(decisions),'Missing raw observation')
    require(applications==read_lines(folder/'joint_ddqn/actuations.jsonl'),'Application sidecar differs from raw log')
    metrics = measured['policies']['joint_ddqn']
    require(controller.submitted==metrics['proposals_submitted'],'Replay request count differs')
    require(controller.applied==metrics['route_changes_applied'],'Replay applied count differs')
    return dict(observations=observations,candidates=feature_count,max_feature_error=feature_error,
                max_numpy_q_error=q_error,post_apply_candidates=post_apply,
                minimum_post_apply_candidate_age_ms=minimum_cooldown),applications


def lifecycle(decisions,applications,measured):
    delay_ns = measured['simulated_actuation_delay_us']*1000
    require(delay_ns==6000000,'Unexpected fixed control delay')
    requests = [row for row in decisions if row['choice'] is not None]
    remaining = list(requests)
    accepted,rejected,deltas = [],[],[]
    for event in applications:
        require(bool(remaining),'Application without a request')
        request = remaining.pop(0)
        require(request['choice']==[event['fid'],event['port']],'Request/application identity mismatch')
        delta = event['time_ns']-request['time_ns']
        require(delta==delay_ns,'Request/application delay is not exactly 6 ms')
        deltas.append(delta)
        (accepted if event['applied'] else rejected).append(dict(request_ns=request['time_ns'],**event))
    metrics = measured['policies']['joint_ddqn']
    terminal = 2000000000+measured['simulation_horizon_ms']*1000000 if metrics['unfinished'] else metrics['last_completion_ns']
    unexecuted = []
    for request in remaining:
        due = request['time_ns']+delay_ns
        require(due>terminal,'Missing application before simulation terminal')
        unexecuted.append(dict(time_ns=request['time_ns'],choice=request['choice'],due_ns=due,
                               reason='scheduled application is later than simulation terminal'))
    require(len(requests)==metrics['proposals_submitted'],'Request metric mismatch')
    require(len(accepted)==metrics['route_changes_applied'],'Application metric mismatch')
    return dict(requested=len(requests),applied=len(accepted),rejected=len(rejected),unexecuted=len(unexecuted),
                application_delay_ms=sorted(set(delta/1e6 for delta in deltas)),
                rejected_events=rejected,unexecuted_requests=unexecuted,
                rejection_reason='The instrumented applied=false event does not distinguish completed flow, stale old port, or unavailable path.')


def trained_model_map(root):
    result = {}
    for entry in read(root/'training_summaries.json'):
        label = f'{entry["reward_variant"]}_seed{entry["training_seed"]}' if 'reward_variant' in entry else f'finetuned_seed{entry["training_seed"]}'
        require(label not in result,'Duplicate trained model')
        result[label] = (root/entry['checkpoint'],entry)
    return result


def actual_group_intervals(folder,measured):
    """Reconstruct independent reward labels from FCT and raw ACK observation logs."""
    flows = read(folder/'manifest.json')['flows']
    sport,dport = defaultdict(lambda:10000),defaultdict(lambda:100)
    mapping,groups,starts,ends = {},defaultdict(list),{},{}
    for flow in flows:
        mapping[flow['src'],flow['dst'],sport[flow['src']],dport[flow['dst']]] = flow['fid']
        sport[flow['src']] += 1; dport[flow['dst']] += 1
        if flow['coflow'] is not None:
            groups[flow['coflow']].append(flow['fid'])
    for line in (folder/'joint_ddqn/trace_out_fct.txt').read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        values = list(map(int,line.split()))
        fid = mapping[tuple(values[:4])]
        starts[fid],ends[fid] = values[5],values[5]+values[6]
    for line in (folder/'joint_ddqn/run.log').read_text(encoding='utf8').splitlines():
        if not line.startswith('JOINT_OBS '):
            continue
        for flow in json.loads(line[len('JOINT_OBS '):])['flows']:
            if flow['fid'] in starts:
                require(starts[flow['fid']]==flow['start_ns'],'Actual start timestamp disagreement')
            starts[flow['fid']] = flow['start_ns']
    cutoff = 2000000000+measured['simulation_horizon_ms']*1000000
    intervals = []
    for group,members in sorted(groups.items()):
        require(all(fid in starts for fid in members),'Missing actual group start')
        complete = all(fid in ends for fid in members)
        start = min(starts[fid] for fid in members)
        end = max(ends[fid] for fid in members) if complete else cutoff
        require(start<=end<=cutoff,'Invalid group lifecycle interval')
        intervals.append(dict(group=group,start_ns=start,end_ns=end,completed=complete))
    return intervals


def aligned_episode_check(folder,measured):
    intervals = actual_group_intervals(folder,measured)
    metrics = measured['policies']['joint_ddqn']
    unfinished = sum(not group['completed'] for group in intervals)
    require(unfinished==metrics['unfinished_coflows'],'Independent unfinished group count differs')
    terminal = 2000000000+measured['simulation_horizon_ms']*1000000 if metrics['unfinished'] else metrics['last_completion_ns']
    records = read(folder/'replay_transitions.json')
    decisions = [row for row in read_lines(folder/'joint_ddqn/decisions.jsonl') if row['candidates'] and row['time_ns']<=terminal]
    transitions = records['transitions']
    require(len(decisions)==len(transitions),'Aligned transition count differs from real decisions')
    require(len(intervals)==4,'Expected four groups in reward ablation')
    denominator = len(intervals)*10000000
    def duration(low,high):
        return sum(max(0,min(high,g['end_ns'])-max(low,g['start_ns'])) for g in intervals)
    max_transition_error = 0.
    for index,(decision,transition) in enumerate(zip(decisions,transitions)):
        following = decisions[index+1] if index+1<len(decisions) else None
        end = following['time_ns'] if following else terminal
        selected = next(item for item in decision['candidates'] if item['action']==decision['choice'])
        require(transition['time_ns']==decision['time_ns'] and transition['next_time_ns']==end,'Reward interval boundary mismatch')
        require(transition['choice']==decision['choice'] and transition['features']==selected['features'],'Reward transition action/features mismatch')
        require(transition['next_candidates']==([item['features'] for item in following['candidates']] if following else []),'Reward next-state candidates mismatch')
        require(transition['bootstrap_discount']==(1. if following else 0.),'Aligned bootstrap is not gamma=1 / terminal=0')
        active_ns = duration(decision['time_ns'],end)
        reward = -active_ns/denominator-(.15*unfinished if following is None else 0.)
        error = abs(reward-transition['reward'])
        require(error<=1e-12,'Exact lifecycle transition reward mismatch')
        require(active_ns==transition['exact_active_group_duration_ns'],'Recorded lifecycle integral differs')
        max_transition_error = max(max_transition_error,error)
    first = decisions[0]['time_ns'] if decisions else terminal
    prefix = -duration(min(g['start_ns'] for g in intervals),first)/denominator
    total_ns = sum(g['end_ns']-g['start_ns'] for g in intervals)
    capped_mean = total_ns/len(intervals)/1000000
    objective = -capped_mean/10-.15*unfinished
    reconstructed = prefix+sum(row['reward'] for row in transitions)-(.15*unfinished if not decisions else 0.)
    error = abs(reconstructed-objective)
    require(error<=1e-12,'Independent prefix + returns does not equal exact capped mean-CCT objective')
    require(abs(prefix-records['prefix_reward'])<=1e-12,'Prefix reward differs')
    require(abs(objective-records['exact_full_objective'])<=1e-12,'Reported objective differs')
    require(abs(reconstructed-records['reconstructed_full_objective'])<=1e-12,'Reported return differs')
    require(abs(records['objective_identity_abs_error']-error)<=1e-12,'Reported identity error differs')
    return dict(transitions=len(transitions),unfinished_groups=unfinished,capped_mean_cct_ms=capped_mean,
                independent_objective=objective,prefix_plus_return=reconstructed,
                independent_identity_abs_error=error,reported_identity_abs_error=records['objective_identity_abs_error'],
                max_transition_reward_error=max_transition_error)


def reward_training_check(root,protocol,models):
    if 'reward_variants' not in protocol:
        return None
    split_sets = [set(protocol[name]) for name in ('training_trace_seeds','validation_trace_seeds','test_trace_seeds')]
    require(not any(split_sets[i]&split_sets[j] for i in range(3) for j in range(i)),'Data splits overlap')
    expected_models = {f'{variant}_seed{seed}' for variant in protocol['reward_variants'] for seed in protocol['training_seeds']}
    require(set(models)==expected_models,'A/B model set is incomplete')
    traces,initial_weights,rows,identities = defaultdict(set),defaultdict(set),[],[]
    for label,(model_path,summary) in sorted(models.items()):
        seed = summary['training_seed']
        folder = model_path.parent
        expected_hash = protocol['initial_model_file_sha256'][str(seed)]
        require(sha(folder/'initial_fluid_checkpoint.json')==expected_hash==summary['initial_file_sha256'],'A/B initial file differs')
        initial = read(folder/'initial_fluid_checkpoint.json')
        before = read(folder/'checkpoints/before_episode001.json')
        require(before['layers']==initial['layers'],'First episode did not deploy matching initial weights')
        initial_weights[seed].add(json.dumps(before['layers'],sort_keys=True))
        epochs,updates = protocol['training_episodes'],protocol['training_episodes']*protocol['gradient_updates_per_episode']
        require(summary['episodes']==epochs and summary['updates']==updates,'Training budget differs from protocol')
        require(sha(model_path)==summary['final_file_sha256'],'Final trained file hash mismatch')
        final = read(model_path)
        require(final['metadata']['training_episodes']==epochs and final['metadata']['gradient_updates']==updates,'Final metadata budget differs')
        require(final['layers']!=initial['layers'],'Trained network weights never changed')
        curve = read(folder/'learning_curve.json')
        require(len(curve)==epochs,'Incomplete learning curve')
        for index,(entry,trace_seed) in enumerate(zip(curve,protocol['training_trace_seeds'])):
            require(entry['episode']==index+1 and entry['trace_seed']==trace_seed,'Training trace schedule differs')
            require(entry['gradient_updates']==(index+1)*protocol['gradient_updates_per_episode'],'Per-episode gradient budget differs')
            episode = folder/f'episode{index+1:03d}_trace{trace_seed}'
            trace_hash = sha(episode/'matched_trace.txt')
            require(trace_hash==entry['trace_sha256'],'Training trace content differs from learning curve')
            traces[trace_seed].add(trace_hash)
            measured = read(episode/'summary.json')
            require(measured['trace_sha256']==trace_hash,'Training summary trace differs')
            expected_epsilon = .35-.30*index/max(1,epochs-1)
            require(abs(measured['epsilon']-expected_epsilon)<=1e-12,'A/B exploration schedule differs')
            require(measured['exploration_seed']==seed*100000+index,'A/B exploration seed differs')
            if summary['reward_variant']=='aligned_reward':
                identities.append(dict(model=label,episode=index+1,trace_seed=trace_seed,
                                       **aligned_episode_check(episode,measured)))
        rows.append(dict(model=label,training_seed=seed,episodes=epochs,updates=updates,
                         initial_file_sha256=expected_hash,final_file_sha256=summary['final_file_sha256']))
    require(all(len(hashes)==1 for hashes in traces.values()),'A/B training traffic differs')
    require(all(len(weights)==1 for weights in initial_weights.values()),'Paired A/B initialization differs')
    require(len(identities)==len(protocol['training_seeds'])*protocol['training_episodes'],'Wrong aligned episode count')
    return dict(models=rows,total_training_episodes=sum(row['episodes'] for row in rows),
                aligned_training_episodes_checked=len(identities),matched_training_trace_seeds=len(traces),
                all_splits_disjoint=True,paired_initialization_matched=True,paired_gradient_budgets_matched=True,
                objective_identity='prefix + undiscounted transition rewards + empty-episode penalty = -capped_mean_CCT_ms/10 - 0.15*unfinished_groups',
                max_independent_identity_abs_error=max(row['independent_identity_abs_error'] for row in identities),
                max_reported_identity_abs_error=max(row['reported_identity_abs_error'] for row in identities),
                max_transition_reward_error=max(row['max_transition_reward_error'] for row in identities),
                episodes=identities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    output = args.output or root/'independent_inference_checks.json'
    require(not output.exists(),'Choose a new output file; existing audit will not be overwritten')
    require((root/'test_results.json').exists(),'Final test_results.json is required; evaluation is not complete')
    protocol = read(root/'protocol.json')
    trained_models = trained_model_map(root)
    reward_checks = reward_training_check(root,protocol,trained_models)
    evaluations = read(root/'test_results.json')
    expected_cells = {(policy,seed) for policy in protocol['test_policies'] for seed in protocol['test_trace_seeds']}
    cells = [(row['policy'],row['trace_seed']) for row in evaluations]
    require(len(cells)==len(set(cells)) and set(cells)==expected_cells,'Incomplete/duplicated test policy × trace grid')
    Controller = frozen_controller(root,protocol)
    traces,model_hashes = defaultdict(set),defaultdict(set)
    runs,all_directories,all_model_copies = [],set(),0
    for row in sorted(evaluations,key=lambda item:(item['policy'],item['trace_seed'])):
        folder = root/row['directory']
        measured = read(folder/'summary.json')
        deployed = folder/'deployed_checkpoint.json'
        digest = sha(deployed)
        require(digest==measured['model_sha256']==row['model_sha256'],'Deployed model file hash mismatch')
        trace = sha(folder/'matched_trace.txt')
        require(trace==measured['trace_sha256']==row['trace_sha256'],'Input trace hash mismatch')
        traces[row['trace_seed']].add(trace)
        all_directories.add(row['directory'])
        all_model_copies += 1
        for name in ('ns3_joint_adapter.py','joint_policy.py','ns3_joint_observer.inc','ns3_joint_patch.py'):
            require(sha(folder/name)==protocol['source_sha256'][name],f'Episode source differs: {name}')
        require(measured['binary_sha256']==protocol['simulator']['binary_sha256'],'Simulator binary differs')
        require(measured['patched_source_sha256']==protocol['simulator']['patched_source_sha256'],'Simulator source differs')
        if row['adapter_policy']!='joint_ddqn':
            continue
        seed = row['training_seed']
        expected = protocol['initial_model_file_sha256'][str(seed)] if row['policy'].startswith('source_') else sha(trained_models[row['policy']][0])
        require(digest==expected,'Wrong source/final model for training seed')
        require(measured['epsilon']==0,'Evaluation uses exploration')
        require(row['adapter_policy']=='joint_ddqn','Unexpected learned adapter policy')
        model_hashes[row['policy']].add(digest)
        decisions = read_lines(folder/'joint_ddqn/decisions.jsonl')
        model = NumpyScorer(read(deployed))
        q_check = recorded_forward(decisions,model,digest)
        state_check,applications = raw_replay(folder,measured,decisions,model,Controller,row['budget'])
        action_check = lifecycle(decisions,applications,measured)
        runs.append(dict(policy=row['policy'],trace_seed=row['trace_seed'],directory=row['directory'],
                         model_sha256=digest,trace_sha256=trace,forward=q_check,
                         raw_observation_replay=state_check,actuation=action_check))
    require(all(len(values)==1 for values in traces.values()),'Policies did not receive matched input traces')
    require(all(len(values)==1 for values in model_hashes.values()),'Checkpoint changed between evaluation traces')
    expected_learned = (len(trained_models)+len(protocol['training_seeds']))*len(protocol['test_trace_seeds'])
    require(len(runs)==expected_learned,'Not all source/trained runs checked')
    totals = dict(learned_runs=len(runs),input_trace_seeds=len(traces),
                  evaluated_policy_rows=len(evaluations),unique_simulation_directories=len(all_directories),
                  deployed_model_copies_checked=all_model_copies,
                  candidate_scores=sum(run['forward']['candidate_scores'] for run in runs),
                  raw_observation_runs=len(runs),
                  raw_observations=sum(run['raw_observation_replay']['observations'] for run in runs),
                  raw_rebuilt_candidates=sum(run['raw_observation_replay']['candidates'] for run in runs),
                  post_apply_candidates=sum(run['raw_observation_replay']['post_apply_candidates'] for run in runs),
                  max_numpy_q_error=max(run['forward']['max_numpy_q_error'] for run in runs),
                  max_raw_feature_error=max(run['raw_observation_replay']['max_feature_error'] for run in runs),
                  max_raw_numpy_q_error=max(run['raw_observation_replay']['max_numpy_q_error'] for run in runs),
                  requested=sum(run['actuation']['requested'] for run in runs),
                  applied=sum(run['actuation']['applied'] for run in runs),
                  rejected=sum(run['actuation']['rejected'] for run in runs),
                  unexecuted=sum(run['actuation']['unexecuted'] for run in runs))
    report = dict(passed=True,method='Independent NumPy dense Q computation; raw ACK/path logs replayed through frozen Controller with actual JOINT_APPLY clocks, no simulation or training.',
                  scope='All source/final learned-policy test runs; input/model/source hashes checked across every evaluated policy row.',
                  epsilon=0,q_absolute_tolerance=1e-9,feature_absolute_tolerance=1e-12,
                  all_argmax_actions_exact=True,matching_trace_sha256={str(k):next(iter(v)) for k,v in traces.items()},
                  model_sha256={k:next(iter(v)) for k,v in model_hashes.items()},
                  protocol_sha256=sha(root/'protocol.json'),verifier_sha256=sha(__file__),totals=totals,runs=runs,
                  reward_alignment_training_checks=reward_checks,
                  limitations='Raw feature reconstruction reuses the archived Controller/encoder, not an independently reimplemented state formula. NumPy Q is independent of portable scorer. Rejected apply reasons are not separately instrumented; no cause is invented. This audit establishes logging/inference/execution consistency, not performance superiority.')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(totals,indent=2))


if __name__=='__main__':
    main()
