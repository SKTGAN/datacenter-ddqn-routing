"""Read-only whole-study evidence audit, independently reconstructing rewards.

This verifies saved experiment evidence. It never launches an environment,
selects a checkpoint, or modifies a model. Neural forward and causal telemetry
replay are separately provided by verify_ns3_rich.verify_episode.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def lines(path):return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line]
def gz(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
def near(a,b,tolerance=1e-9):require(abs(a-b)<=tolerance,f'{a} != {b}')


def audit_physical(folder,protocol,condition,seed,policy,model_hash=None):
    summary=read(folder/'summary.json');metrics=summary['policies'][policy]
    require(summary['seed']==seed,'Traffic seed mismatch')
    require(summary['scenario']==condition['scenario'],'Scenario mismatch')
    require(summary['binary_sha256']==protocol['simulator']['binary_sha256'],'Binary changed')
    require(summary['patched_source_sha256']==protocol['simulator']['patched_source_sha256'],'C++ changed')
    for source,digest in summary['python_source_sha256'].items():
        require(protocol['source_sha256'][source]==digest,'Episode Python differs from protocol: '+source)
        require(sha(folder/source)==digest,'Episode source snapshot changed: '+source)
    require(summary['trace_sha256']==sha(folder/'matched_trace.txt'),'Actual input hash mismatch')
    require(summary['manifest_sha256']==sha(folder/'manifest.json'),'Manifest hash mismatch')
    expected={'nominal_bandwidth_bps':condition['bandwidth_gbps']*10**9,
              'payload_size_bytes':condition['payload_size_bytes'],
              'observation_period_us':condition['period_us'],
              'observation_delay_us':condition['observation_delay_us'],
              'simulated_actuation_delay_us':condition['delay_us'],
              'simulation_horizon_ms':condition['horizon_ms']}
    for key,value in expected.items():require(summary[key]==value,'Physical condition mismatch: '+key)
    require(summary['physical_link_rates_bps']==[expected['nominal_bandwidth_bps']],'Actual link rates differ')
    require(metrics['returncode']==0 and metrics['status']!='failed','Failed simulation included')
    require(summary['model_sha256']==model_hash,'Wrong behavioral model')
    if model_hash is not None:require(sha(folder/'deployed_checkpoint.json')==model_hash,'Deployed model changed')
    return summary


def independent_intervals(folder,summary,policy):
    manifest=read(folder/'manifest.json');rows=manifest['flows']
    starts={r['fid']:r['time_ns'] for r in lines(folder/policy/'flow_starts.jsonl')}
    sport=defaultdict(lambda:10000);dport=defaultdict(lambda:100);mapping={};groups=defaultdict(list)
    for row in rows:
        key=row['src'],row['dst'],sport[row['src']],dport[row['dst']]
        require(key not in mapping,'Repeated flow tuple')
        mapping[key]=row['fid'];sport[row['src']]+=1;dport[row['dst']]+=1
        if row['coflow'] is not None:groups[row['coflow']].append(row['fid'])
    complete={}
    for line in (folder/policy/'trace_out_fct.txt').read_text().splitlines():
        if not line:continue
        row=list(map(int,line.split()));fid=mapping[tuple(row[:4])]
        require(fid not in complete,'Repeated FCT row')
        require(starts[fid]==row[5],'Flow start mismatch')
        complete[fid]=row[5]+row[6]
    metrics=summary['policies'][policy];cutoff=2_000_000_000+summary['simulation_horizon_ms']*1_000_000
    require(len(rows)-len(complete)==metrics['unfinished'],'Unfinished count mismatch')
    result=[]
    for gid,members in sorted(groups.items()):
        require(all(fid in starts for fid in members),'Missing actual group start')
        done=all(fid in complete for fid in members)
        result.append((min(starts[fid] for fid in members),max(complete[fid] for fid in members) if done else cutoff,done))
    require(len(result)==metrics['coflows'],'Group count mismatch')
    require(sum(not row[2] for row in result)==metrics['unfinished_coflows'],'Unfinished group mismatch')
    capped=sum(end-start for start,end,_ in result)/len(result)/1e6
    near(capped,metrics['capped_mean_cct_ms'])
    terminal=cutoff if metrics['unfinished'] else max(complete.values())
    return result,terminal


def endpoint_capacity_bound(folder,summary):
    """Payload-only necessary bound; ignores headers and congestion, not an ETA."""
    rows=read(folder/'manifest.json')['flows'];cap=summary['nominal_bandwidth_bps']/8
    results={}
    for scope,selected in [('all_flows',rows),('grouped_flows',[r for r in rows if r['coflow'] is not None])]:
        bound=0.;critical=None
        for direction in ('src','dst'):
            buckets=defaultdict(list)
            for row in selected:buckets[row[direction]].append(row)
            for host,flows in buckets.items():
                # Every suffix of release times supplies a necessary deadline
                # condition: work not yet released cannot be served earlier.
                ordered=sorted(flows,key=lambda r:r['start_s']);suffix=sum(r['bytes'] for r in ordered)
                for row in ordered:
                    lower_ms=(row['start_s']-2.+suffix/cap)*1000
                    if lower_ms>bound:bound=lower_ms;critical=dict(direction=direction,host=host)
                    suffix-=row['bytes']
        results[scope]=dict(required_horizon_lower_bound_ms=bound,critical_endpoint=critical,
            deadline_physically_infeasible=bound>summary['simulation_horizon_ms']+1e-6)
    return results


def audit_reward(folder,summary,policy):
    intervals,terminal=independent_intervals(folder,summary,policy)
    decisions=[row for row in lines(folder/policy/'decisions.jsonl') if row['candidates'] and row['time_ns']<=terminal]
    stored=gz(folder/'training_transitions.json.gz');transitions=stored['transitions']
    require(len(transitions)==len(decisions),'Transition count mismatch')
    denominator=len(intervals)*10_000_000
    def integral(low,high):return sum(max(0,min(high,end)-max(low,start)) for start,end,_ in intervals)
    unfinished=sum(not done for _,_,done in intervals);max_error=0
    suffix=0.;returns=[]
    for index,(decision,row) in enumerate(zip(decisions,transitions)):
        following=decisions[index+1] if index+1<len(decisions) else None
        end=following['time_ns'] if following else terminal
        penalty=.15*unfinished if following is None else 0.
        expected=-integral(decision['time_ns'],end)/denominator-penalty
        max_error=max(max_error,abs(expected-row['reward']));near(row['reward'],expected,1e-12)
        chosen=next(item for item in decision['candidates'] if item['action']==decision['choice'])
        require(row['features']==chosen['features'],'Chosen feature vector mismatch')
        require(row['choice']==decision['choice'],'Transition action mismatch')
        require(row['next_candidates']==([r['features'] for r in following['candidates']] if following else []),'Next action menu mismatch')
        require(row['bootstrap_discount']==(1. if following else 0.),'Discount mismatch')
        require(row['exact_active_group_duration_ns']==integral(decision['time_ns'],end),'Interval integral mismatch')
    for row in reversed(transitions):suffix+=row['reward'];returns.append(suffix)
    returns.reverse()
    prefix=-integral(min(start for start,_,_ in intervals),decisions[0]['time_ns'] if decisions else terminal)/denominator
    objective=-sum(end-start for start,end,_ in intervals)/denominator-.15*unfinished
    reconstructed=prefix+sum(row['reward'] for row in transitions)-(.15*unfinished if not transitions else 0.)
    near(reconstructed,objective,1e-12);near(stored['exact_full_objective'],objective,1e-12)
    return dict(transitions=len(transitions),groups=len(intervals),unfinished_groups=unfinished,
                max_reward_error=max_error,objective_identity_error=abs(reconstructed-objective)),decisions,returns


def verify(run,partial=False):
    protocol=read(run/'protocol.json')
    seed_keys=['teacher_trace_seeds','training_trace_seeds','validation_trace_seeds','test_trace_seeds','ood_trace_seeds']
    for i,left in enumerate(seed_keys):
        require(len(set(protocol[left]))==len(protocol[left]),'Duplicate split seeds')
        for right in seed_keys[i+1:]:require(not set(protocol[left])&set(protocol[right]),'Split overlap')
    for name,digest in protocol['source_sha256'].items():require(sha(run/'source_snapshot'/name)==digest,'Frozen source snapshot changed')
    require(protocol['rollout_batch']==3,'Unexpected rollout protocol')
    expected_eps=protocol['training_episodes'];expected_updates=expected_eps*protocol['gradient_updates_per_episode']
    report=dict(scope=protocol['scope'],partial=partial,split_sizes={key:len(protocol[key]) for key in seed_keys},
                frozen_source_count=len(protocol['source_sha256']),training=[],teacher=None,evaluation={})
    teacher_log=run/'teacher_log.json'
    if teacher_log.exists():
        teachers=read(teacher_log);all_examples={};rewards=[]
        for record in teachers:
            index=record['episode'];condition=protocol['train_cases'][index%len(protocol['train_cases'])]
            seed=protocol['teacher_trace_seeds'][index];folder=run/record['directory']
            summary=audit_physical(folder,protocol,condition,seed,'rich_rule')
            reward,decisions,returns=audit_reward(folder,summary,'rich_rule');rewards.append(reward)
            for decision,ret in zip(decisions,returns):
                require(decision['choice']==decision['teacher_action'],'Teacher differs from its own causal choice')
                all_examples[(seed,decision['time_ns'])]=(decision,ret)
        if not partial:require(len(teachers)==protocol['teacher_episodes'],'Missing teacher episodes')
        checked=0
        if (run/'bc_dataset_manifest.json').exists():
            manifest=read(run/'bc_dataset_manifest.json');require(sha(run/'bc_dataset.json.gz')==manifest['sha256'],'BC dataset hash mismatch')
            examples=gz(run/'bc_dataset.json.gz');require(len(examples)==len(all_examples),'BC dataset omits or duplicates decision examples')
            seen=set()
            for example in examples:
                key=(example['trace_seed'],example['time_ns']);require(key not in seen,'Duplicate BC example');seen.add(key)
                decision,ret=all_examples[key]
                require(example['features']==[item['features'] for item in decision['candidates']],'BC feature fabrication')
                require(decision['candidates'][example['target_index']]['action']==decision['choice'],'BC target mismatch')
                near(example['exact_return'],ret,1e-12);checked+=1
        report['teacher']=dict(episodes=len(teachers),demonstration_menus_checked=checked,
                               transitions=sum(r['transitions'] for r in rewards),max_reward_error=max((r['max_reward_error'] for r in rewards),default=0))
    elif not partial:raise ValueError('Teacher log missing')
    for variant in protocol['rl_variants']:
        for seed in protocol['training_seeds']:
            folder=run/f'{variant}_seed{seed}';curve_path=folder/'learning_curve.json'
            if not curve_path.exists():
                require(partial,'Missing learner '+str(folder));continue
            curve=read(curve_path);stats=[];initial=folder/'checkpoints/episode000.json'
            if variant=='bc_ddqn':require(sha(initial)==sha(run/f'bc_only_seed{seed}/final_model.json'),'BC warmstart not bit identical')
            traces=[];behaviors=defaultdict(set)
            for index,record in enumerate(curve):
                condition=protocol['train_cases'][index%len(protocol['train_cases'])];trace=protocol['training_trace_seeds'][index]
                require(record['episode']==index+1 and record['trace_seed']==trace,'Episode ordering mismatch')
                require(record['gradient_updates']==(index+1)*protocol['gradient_updates_per_episode'],'Training update budget mismatch')
                batch=(index//3)*3;require(record['behaviour_batch_start']==batch,'Incorrect behavior batch')
                checkpoint=folder/'checkpoints'/f'behaviour_batch{batch:03d}.json';digest=sha(checkpoint)
                require(record['behaviour_checkpoint_sha256']==digest,'Behavior checkpoint hash mismatch');behaviors[batch].add(digest)
                episode=folder/f'episode{index+1:03d}_{condition["name"]}_seed{trace}'
                summary=audit_physical(episode,protocol,condition,trace,'rich_ddqn',digest)
                config=read(episode/'rich_ddqn/controller_config.json')
                near(config['epsilon'],.35-.30*index/max(1,expected_eps-1),1e-12)
                require(config['seed']==seed*100000+index,'Exploration RNG seed mismatch')
                reward,_,_=audit_reward(episode,summary,'rich_ddqn');stats.append(reward);traces.append(summary['trace_sha256'])
            require(all(len(values)==1 for values in behaviors.values()),'Batch policy changed within group')
            if not partial:require(len(curve)==expected_eps,'Incomplete learner budget')
            training_summary=folder/'training_summary.json'
            if training_summary.exists():
                final=read(training_summary)
                require(final['episodes']==expected_eps and final['updates']==expected_updates,'Final training budget mismatch')
                require(sha(folder/'final_model.json')==final['final_file_sha256'],'Final checkpoint changed')
                require(final['collected_transitions']==sum(s['transitions'] for s in stats),'Transition counter mismatch')
            report['training'].append(dict(variant=variant,seed=seed,episodes=len(curve),
                updates=curve[-1]['gradient_updates'],transitions=sum(s['transitions'] for s in stats),
                batches=len(behaviors),max_reward_error=max((s['max_reward_error'] for s in stats),default=0),
                trace_hashes=traces))
    # All learners receive exactly the same physical trace for each episode.
    learners=report['training']
    for i in range(max((r['episodes'] for r in learners),default=0)):
        require(len({r['trace_hashes'][i] for r in learners if i<r['episodes']})<=1,'Training traces differ between model seeds/families')
    for row in learners:row.pop('trace_hashes')
    for seed in protocol['training_seeds']:
        path=run/f'bc_only_seed{seed}/bc_training.json'
        if not path.exists():
            require(partial,'Missing BC training evidence');continue
        bc=read(path)['summary'];model=run/f'bc_only_seed{seed}/final_model.json'
        require(bc['bc_updates']==protocol['bc_updates'] and bc['rl_updates']==0,'BC-only received wrong training budget')
        require(bc['file_sha256']==sha(model),'BC-only checkpoint changed')
        require(bc['dataset_sha256']==sha(run/'bc_dataset.json.gz'),'BC dataset changed')
        require(bc['calibration']['argmax_changes']==0,'BC calibration changed ranking')
    if (run/'rule_selection.json').exists():
        selection=read(run/'rule_selection.json');validation=read(run/'rule_validation_results.json')
        require(all(r['trace_seed'] in protocol['validation_trace_seeds'] for r in validation),'Rule tuning used nonvalidation traces')
        by_label=defaultdict(list)
        for row in validation:by_label[row['policy']].append(row)
        for entry in selection['scores']:
            values=by_label[entry['rule']['name']];objective=entry['objective']
            require(len(values)==len(protocol['validation_trace_seeds']),'Incomplete rule validation')
            require(objective[0]==sum(r['unfinished_coflows'] for r in values),'Selection unfinished-group mismatch')
            require(objective[1]==sum(r['unfinished'] for r in values),'Selection unfinished-flow mismatch')
            near(objective[2],sum(r['capped_mean_cct_ms'] for r in values)/len(values))
            near(objective[3],sum(r['proposals_submitted'] for r in values)/len(values))
        for family in ('rich_rule','legacy_rule'):
            best=min((r for r in selection['scores'] if r['rule']['policy']==family),key=lambda r:r['objective'])
            require(selection['choices'][family]==best,'Validation rule choice is not the preregistered optimum')
        reference_labels={'rich_rule_validation_selected':selection['choices']['rich_rule']['rule']['name'],
            'legacy_rule_validation_selected':selection['choices']['legacy_rule']['rule']['name'],
            'teacher_fixed':protocol['rule_grid'][0]['name']}
        for entry in selection['reference_scores']:
            values=by_label[reference_labels.get(entry['policy'],entry['policy'])]
            require(len(values)==len(protocol['validation_trace_seeds']),'Reference validation cases missing')
            expected=[sum(r['unfinished_coflows'] for r in values),sum(r['unfinished'] for r in values),
                      sum(r['capped_mean_cct_ms'] for r in values)/len(values)]
            for a,b in zip(entry['objective'],expected):near(a,b)
        expected_ref=min(selection['reference_scores'],key=lambda r:r['objective'])['policy']
        require(selection['primary_reference']==expected_ref,'Primary reference not validation selected')
        report['primary_reference']=expected_ref
    for split in ['test','ood']:
        path=run/f'{split}_results.json'
        if not path.exists():
            require(partial or protocol['scope']=='smoke','Missing final '+split);continue
        rows=read(path);paired=defaultdict(list);unique=set();seen=set();capacity_bounds={}
        for row in rows:
            key=(row['condition'],row['trace_seed']);paired[key].append(row)
            require((row['policy'],*key) not in seen,'Duplicate policy/case result');seen.add((row['policy'],*key))
            folder=run/row['directory'];summary=audit_physical(folder,protocol,row['physical_condition'],row['trace_seed'],row['adapter_policy'],row['model_sha256'])
            if key not in capacity_bounds:capacity_bounds[key]=endpoint_capacity_bound(folder,summary)
            if '_seed' in row['policy']:
                label,model_seed=row['policy'].rsplit('_seed',1)
                expected_hash=protocol['legacy_reference_sha256'][model_seed] if label=='legacy24_reference' else sha(run/f'{label}_seed{model_seed}/final_model.json')
                require(row['model_sha256']==expected_hash,'Evaluation did not use the fixed final checkpoint')
            independent_intervals(folder,summary,row['adapter_policy']);unique.add(row['directory'])
        for values in paired.values():
            require(len({r['trace_sha256'] for r in values})==1,'Policy trace mismatch')
            require(len({r['topology_sha256'] for r in values})==1,'Policy topology mismatch')
        labels={row['policy'] for row in rows}
        expected_labels=set(protocol['baseline_policies'])|{f'{family}_seed{seed}' for family in ('scratch_ddqn','bc_only','bc_ddqn','legacy24_reference') for seed in protocol['training_seeds']}
        require(labels==expected_labels,'Missing or additional final policies')
        require(len(paired)==len(protocol['test_trace_seeds' if split=='test' else 'ood_trace_seeds']),'Missing evaluation cases')
        for values in paired.values():require({r['policy'] for r in values}==labels,'Missing matched policies')
        report['evaluation'][split]=dict(logical_rows=len(rows),unique_runs=len(unique),paired_cases=len(paired),policies=sorted(labels),
            unfinished_flow_occurrences=sum(r['unfinished'] for r in rows),unfinished_group_occurrences=sum(r['unfinished_coflows'] for r in rows),
            endpoint_capacity_bounds=[dict(condition=key[0],trace_seed=key[1],**value) for key,value in capacity_bounds.items()])
    report['passed']=True
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--partial',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();require(not args.output.exists(),'Audit output already exists')
    result=verify(args.run,args.partial);result['verifier_sha256']=sha(__file__)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
