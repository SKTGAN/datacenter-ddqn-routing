"""Read-only closeout of existing evidence after the user stops further runs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
from verify_ns3_rich_study import audit_physical, independent_intervals


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('archive',type=Path)
    args=parser.parse_args();p=args.run;archive=args.archive;archive.mkdir(parents=True,exist_ok=True)
    protocol=read(p/'protocol.json');summaries=read(p/'training_summaries.json')
    assert len(summaries)==6
    for entry in summaries:
        assert entry['episodes']==240 and entry['updates']==1920
        assert sha(p/entry['checkpoint'])==entry['final_file_sha256']
    rows=[]
    for family in protocol['rl_variants']:
        for seed in protocol['training_seeds']:
            folder=p/f'{family}_seed{seed}';curve=read(folder/'validation_curve.json')
            assert [r['episode'] for r in curve]==[0,60,120,180,240]
            for record in curve:
                assert len(record['rows'])==8
                rows.append(dict(family=family,seed=seed,episode=record['episode'],
                    mean_capped_cct_ms=statistics.mean(r['capped_mean_cct_ms'] for r in record['rows']),
                    unfinished_groups=sum(r['unfinished_coflows'] for r in record['rows']),
                    requests=sum(r['proposals_submitted'] for r in record['rows'])))
    groups=[]
    for family in protocol['rl_variants']:
        for ep in [0,60,120,180,240]:
            values=[r for r in rows if r['family']==family and r['episode']==ep]
            groups.append(dict(family=family,episode=ep,mean_capped_cct_ms=statistics.mean(r['mean_capped_cct_ms'] for r in values),
                seed_values_ms=[r['mean_capped_cct_ms'] for r in values],unfinished_groups=sum(r['unfinished_groups'] for r in values),
                requests=sum(r['requests'] for r in values)))
    plan_path=p/'validation_checkpoint_selection_plan.json';selection=[]
    if plan_path.exists():
        plan=read(plan_path);assert plan['test_directory_absent'] and plan['ood_directory_absent']
        assert len(plan['choices'])==6
        for choice in plan['choices']:
            family=choice['family'];seed=choice['training_seed'];curve=read(p/f'{family}_seed{seed}/validation_curve.json')
            scores=[]
            for record in curve:
                values=record['rows'];scores.append(([sum(r['unfinished_coflows'] for r in values),sum(r['unfinished'] for r in values),
                    statistics.mean(r['capped_mean_cct_ms'] for r in values),sum(r['proposals_submitted'] for r in values),record['episode']],record['episode']))
            score,epoch=min(scores)
            assert epoch==choice['episode']
            assert max(abs(a-b) for a,b in zip(score,choice['score']))<1e-10
            assert sha(p/choice['checkpoint'])==choice['sha256']
            selection.append(dict(family=family,seed=seed,selected_epoch=epoch,only_bc_no_rl=(family=='bc_ddqn' and epoch==0)))
    statuses={n:(len(read(p/n)) if (p/n).exists() else None) for n in ['rule_validation_partial.json','rule_validation_results.json','test_partial.json','test_results.json','ood_partial.json','ood_results.json']}
    rule_results=[];rule_groups={}
    for summary_path in (p/'rule_validation').glob('*/summary.json'):
        summary=read(summary_path);seed=summary['seed'];condition=protocol['train_cases'][protocol['validation_trace_seeds'].index(seed)]
        folder=summary_path.parent;policy=summary['policy'];audit_physical(folder,protocol,condition,seed,policy)
        independent_intervals(folder,summary,policy)
        suffix=f'_{condition["name"]}_seed{seed}';assert folder.name.endswith(suffix)
        label=folder.name[:-len(suffix)];metric=summary['policies'][policy]
        item=dict(label=label,seed=seed,trace_sha256=summary['trace_sha256'],topology_sha256=summary['topology_sha256'],**metric)
        rule_results.append(item);rule_groups.setdefault(label,[]).append(item)
    for seed in protocol['validation_trace_seeds']:
        physical=[r for r in rule_results if r['seed']==seed]
        assert len({r['trace_sha256'] for r in physical})<=1 and len({r['topology_sha256'] for r in physical})<=1
    rule_panels=[dict(label=label,completed_cases=len(values),mean_capped_cct_ms=statistics.mean(r['capped_mean_cct_ms'] for r in values),
                     unfinished_groups=sum(r['unfinished_coflows'] for r in values)) for label,values in sorted(rule_groups.items())]
    state=dict(scope='User-requested closeout; no new simulations or additional evaluation performed',
        completed_training=dict(rl_models=6,episodes=1440,updates=11520,real_transitions=sum(s['collected_transitions'] for s in summaries),
            teacher_episodes=120,teacher_menus=read(p/'bc_dataset_manifest.json')['examples'],bc_models=3,bc_updates_total=6000),
        completed_validation=dict(runs=240,distinct_fixed_cases=8,model_seed_count=6,checkpoints_per_model=5),
        validation_only_aggregates=groups,validation_only_per_seed=rows,
        secondary_selection=dict(plan_exists=plan_path.exists(),mechanically_reproduced=bool(selection),choices=selection,
            independently_observed_test_directory_absent=not (p/'test').exists(),independently_observed_ood_directory_absent=not (p/'ood').exists(),
            warning='Validation-only supplementary selection; no held-out confirmation. Epoch0 BC choices contain no RL optimization.'),
        incomplete_evaluation_files=statuses,
        completed_rule_validation=dict(actual_completed_runs=len(rule_results),expected_runs=120,panels=rule_panels,
            incomplete_directories=sum(not (f/'summary.json').exists() for f in (p/'rule_validation').iterdir() if f.is_dir()),
            note='Partial index has88 main-grid rows; actual directories contain completed additional baselines too. All completed physical inputs and FCT outcomes checked.'),
        formal_rl_full_update_replay_report_exists=(p/'audit/formal_rl_update_replay.json').exists(),
        claim_limits=['No completed held-out ID/OOD comparison','No claim of outperforming strong rules or ProLet/SOTA',
            'Validation curves are not held-out generalization evidence','Formal final RL weights were not fully recomputed after the interrupted audit',
            'KEEP uses a candidate anchor; no GNN/global pooling','Only telemetry scopes actually measured are claimed'])
    dest=p/'audit/closeout_existing_evidence.json';dest.write_text(json.dumps(state,indent=2)+'\n',encoding='utf8')
    for name in ['formal_bc_update_replay.json','trainer_smoke_updates.json','trainer_smoke_v2.json','trainer_smoke_scratch_ddqn_q.json','trainer_smoke_bc_ddqn_q.json']:
        source=archive/name
        if source.exists():shutil.copy2(source,p/'audit'/name)
    for source in (p/'audit').glob('*.json'):shutil.copy2(source,archive/source.name)
    index=dict(scope=state['scope'],files={f.name:sha(f) for f in (p/'audit').glob('*.json') if f.name!='closeout_audit_index.json'})
    (archive/'closeout_audit_index.json').write_text(json.dumps(index,indent=2)+'\n',encoding='utf8')
    shutil.copy2(archive/'closeout_audit_index.json',p/'audit/closeout_audit_index.json')
    print(json.dumps({k:v for k,v in state.items() if k!='validation_only_per_seed'},indent=2))


if __name__=='__main__':main()
