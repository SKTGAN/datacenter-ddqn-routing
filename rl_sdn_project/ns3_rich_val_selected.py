"""Explicit secondary, pre-test validation checkpoint selection; primary intact."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import time
import ns3_rich_train as train


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(run):
    path=run/'validation_checkpoint_selection_plan.json'
    assert not path.exists(),'Selection must never be recalculated after tests'
    assert not (run/'test').exists() and not (run/'ood').exists(),'Must select before any held-out evaluation'
    protocol=read(run/'protocol.json');choices=[]
    for family in protocol['rl_variants']:
        for seed in protocol['training_seeds']:
            model=f'{family}_seed{seed}';scores=[]
            for point in read(run/model/'validation_curve.json'):
                rows=point['rows'];epoch=point['episode']
                score=[sum(r['unfinished_coflows'] for r in rows),sum(r['unfinished'] for r in rows),
                    sum(r['capped_mean_cct_ms'] for r in rows)/len(rows),sum(r['proposals_submitted'] for r in rows),epoch]
                checkpoint=run/model/'checkpoints'/f'episode{epoch:03d}.json'
                assert sha(checkpoint)==point['checkpoint_sha256']
                scores.append(dict(episode=epoch,score=score,checkpoint=str(checkpoint.relative_to(run)),sha256=sha(checkpoint)))
            chosen=min(scores,key=lambda row:row['score'])
            choices.append(dict(family=family,training_seed=seed,**chosen,all_validation_scores=scores))
    plan=dict(scope='Secondary pre-test validation selection, added after observing validation curves; original primary protocol and final240 remain unchanged.',
        selection_unix=time.time(),test_directory_absent=True,ood_directory_absent=True,
        criterion=['unfinished coflows','unfinished flows','mean capped CCT','requests','earlier epoch'],
        candidates=[0,60,120,180,240],selection_uses='Validation only, no test or OOD outcomes',
        all_training_seeds_retained=True,choices=choices,primary_protocol_sha256=sha(run/'protocol.json'))
    train.write_json(path,plan);print(json.dumps(plan,indent=2),flush=True)


def evaluate(run,workers):
    plan=read(run/'validation_checkpoint_selection_plan.json');frozen=read(run/'protocol.json')
    assert sha(run/'protocol.json')==plan['primary_protocol_sha256']
    for phase in ['test','ood']:
        primary=read(run/f'{phase}_results.json');results=[];jobs=[]
        for selected in plan['choices']:
            model=run/selected['checkpoint'];assert sha(model)==selected['sha256']
            label=f"{selected['family']}_val_selected_seed{selected['training_seed']}"
            match=None
            if selected['family']=='bc_ddqn' and selected['episode']==0:
                source=run/f"bc_only_seed{selected['training_seed']}/final_model.json"
                assert sha(source)==sha(model);match=f"bc_only_seed{selected['training_seed']}"
            elif selected['episode']==240:
                source=run/f"{selected['family']}_seed{selected['training_seed']}/final_model.json"
                a,b=read(source),read(model)
                for key in ['layers','input_dim','feature_names','prior_weight','zero_rule_feature']:assert a[key]==b[key]
                match=f"{selected['family']}_seed{selected['training_seed']}"
            if match:
                results.extend(dict(row,policy=label,same_run_as=match,selected_epoch=selected['episode'],
                    selection_checkpoint_sha256=selected['sha256'],reuse_reason='identical inference parameters')
                    for row in primary if row['policy']==match)
                continue
            conditions=frozen['train_cases'] if phase=='test' else frozen['ood_cases']
            seeds=frozen['test_trace_seeds'] if phase=='test' else frozen['ood_trace_seeds']
            for index,trace in enumerate(seeds):
                jobs.append((selected,run,frozen,'val_selected_'+phase,label,model,trace,conditions[index//3]))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(train.evaluation_job,*job[1:]):job[0] for job in jobs}
            for future in as_completed(futures):
                selected=futures[future];row=future.result()
                row.update(selected_epoch=selected['episode'],selection_checkpoint_sha256=selected['sha256'],training_seed=selected['training_seed'])
                results.append(row);train.write_json(run/f'val_selected_{phase}_partial.json',results)
                print(f'validation-selected {phase} {len(results)}/{len(plan["choices"])*len(frozen["test_trace_seeds"])}',flush=True)
        train.write_json(run/f'val_selected_{phase}_results.json',results)


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--phase',choices=['select','evaluate'],required=True)
    p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    select(a.run) if a.phase=='select' else evaluate(a.run,a.workers)


if __name__=='__main__':main()
