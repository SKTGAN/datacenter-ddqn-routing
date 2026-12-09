"""Training-only BC label/tie/regret diagnosis from real teacher menus.

This script changes no weights and reads no held-out test episodes. Equal
teacher heuristic scores are not asserted to have equal packet-level outcomes.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np

TOLERANCE_MS=1e-9


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(values):
    if not values:return dict(count=0)
    arr=sorted(values)
    def quantile(q):return arr[max(0,math.ceil(q*len(arr))-1)]
    return dict(count=len(arr),mean=statistics.mean(arr),median=quantile(.5),p90=quantile(.9),
        p95=quantile(.95),p99=quantile(.99),max=arr[-1],sum=sum(arr),
        above_1e_minus9_ms=sum(v>TOLERANCE_MS for v in arr))


def scores(model,values):
    x=np.asarray(values,dtype=np.float64)
    if model.get('zero_rule_feature'):
        x=x.copy();x[:,11]=0
    prior=model.get('prior_weight',0)*x[:,11]
    for i,layer in enumerate(model['layers']):
        x=x@np.asarray(layer['weights'],dtype=np.float64).T+np.asarray(layer['bias'],dtype=np.float64)
        if i<len(model['layers'])-1:x=np.maximum(x,0)
    return x[:,0]+prior


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();root=args.run.resolve();manifest=read(root/'bc_dataset_manifest.json')
    assert manifest['source_split']=='training only'
    assert sha(root/'bc_dataset.json.gz')==manifest['sha256']
    with gzip.open(root/'bc_dataset.json.gz','rt',encoding='utf-8') as handle:data=json.load(handle)
    examples={(e['trace_seed'],e['time_ns']):e for e in data}
    assert len(examples)==len(data)==manifest['examples']
    menus={};source_hashes={}
    for episode in read(root/'teacher_log.json'):
        path=root/episode['directory']/'rich_rule/decisions.jsonl'
        source_hashes[episode['directory']]=sha(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            event=json.loads(line);key=(episode['trace_seed'],event['time_ns'])
            if key not in examples:continue
            assert key not in menus
            ex=examples[key];cs=event['candidates']
            assert [c['features'] for c in cs]==ex['features']
            assert event['choice']==event['teacher_action']==ex['teacher_action']
            assert cs[ex['target_index']]['action']==ex['teacher_action']
            best=max(c['teacher_score'] for c in cs)
            assert cs[ex['target_index']]['teacher_score']==best
            menus[key]=dict(condition=episode['condition'],candidates=cs,teacher_index=ex['target_index'],
                teacher_action=ex['teacher_action'],best_score=best,
                exact_indices=[i for i,c in enumerate(cs) if c['teacher_score']==best],
                tolerant_indices=[i for i,c in enumerate(cs) if abs(c['teacher_score']-best)<=TOLERANCE_MS])
    assert len(menus)==len(data)
    moves=[m for m in menus.values() if m['teacher_action'] is not None]
    keeps=[m for m in menus.values() if m['teacher_action'] is None]
    assert len(moves)==manifest['move'] and len(keeps)==manifest['keep']
    exact_hist=Counter(len(m['exact_indices']) for m in moves)
    tolerant_hist=Counter(len(m['tolerant_indices']) for m in moves)
    teacher_summary=dict(menus=len(menus),keep_menus=len(keeps),move_menus=len(moves),
        move_exact_optimal_set_size_histogram=dict(sorted(exact_hist.items())),
        move_tolerant_optimal_set_size_histogram=dict(sorted(tolerant_hist.items())),
        move_multi_exact_optimum_count=sum(v for k,v in exact_hist.items() if k>1),
        move_multi_tolerant_optimum_count=sum(v for k,v in tolerant_hist.items() if k>1),
        move_multi_exact_optimum_fraction=sum(v for k,v in exact_hist.items() if k>1)/len(moves),
        move_multi_tolerant_optimum_fraction=sum(v for k,v in tolerant_hist.items() if k>1)/len(moves),
        move_best_teacher_score_ms=distribution([m['best_score'] for m in moves]))
    models=[];details=[]
    for seed in read(root/'protocol.json')['training_seeds']:
        path=root/f'bc_only_seed{seed}/final_model.json';model=read(path);initial_sha=sha(path)
        counts=Counter();regrets=defaultdict(list);by_condition=defaultdict(Counter)
        for key,menu in sorted(menus.items()):
            cs=menu['candidates'];q=scores(model,[c['features'] for c in cs])
            chosen=max(range(len(cs)),key=lambda i:(float(q[i]),cs[i]['action'] is None))
            teacher_move=menu['teacher_action'] is not None
            strict=chosen==menu['teacher_index']
            exact=(chosen in menu['exact_indices']) if teacher_move else cs[chosen]['action'] is None
            tolerant=(chosen in menu['tolerant_indices']) if teacher_move else cs[chosen]['action'] is None
            regret=max(0.,menu['best_score']-cs[chosen]['teacher_score'])
            group='move' if teacher_move else 'keep'
            counts['menus']+=1;counts[group+'_menus']+=1;counts['strict']+=strict
            counts[group+'_strict']+=strict;counts['exact_hit']+=exact;counts['tolerant_hit']+=tolerant
            counts[group+'_exact_hit']+=exact;counts[group+'_tolerant_hit']+=tolerant
            regrets['all'].append(regret);regrets[group].append(regret)
            if not strict:regrets[group+'_strict_error'].append(regret)
            if not tolerant:regrets[group+'_non_equivalent_error'].append(regret)
            subtype=None
            if teacher_move and not strict:
                action=cs[chosen]['action']
                if action is None:subtype='chosen_keep'
                elif tolerant:
                    subtype='same_flow_other_equal_score_path' if action[0]==menu['teacher_action'][0] else 'different_equal_score_flow'
                else:subtype='lower_teacher_score_move'
                counts['move_error_'+subtype]+=1
            bucket=by_condition[menu['condition']]
            bucket['menus']+=1;bucket['strict']+=strict;bucket['tolerant_hit']+=tolerant
            bucket[group+'_menus']+=1;bucket[group+'_strict']+=strict;bucket[group+'_tolerant_hit']+=tolerant
            details.append(dict(training_seed=seed,trace_seed=key[0],time_ns=key[1],condition=menu['condition'],
                teacher_action=menu['teacher_action'],selected_action=cs[chosen]['action'],strict_match=strict,
                exact_optimal_hit=exact,tolerant_optimal_hit=tolerant,strict_error_type=subtype,
                teacher_best_score_ms=menu['best_score'],selected_teacher_score_ms=cs[chosen]['teacher_score'],
                teacher_score_regret_ms=regret,exact_optimal_size=len(menu['exact_indices']),
                tolerant_optimal_size=len(menu['tolerant_indices'])))
        recorded=model['metadata']['bc_metrics']
        measured=counts['strict']/counts['menus']
        assert abs(measured-recorded['top1_accuracy'])<1e-12,(seed,measured,recorded)
        assert abs(counts['move_strict']/counts['move_menus']-recorded['nonkeep_accuracy'])<1e-12
        assert sha(path)==initial_sha,'Diagnostic must not mutate the checkpoint'
        models.append(dict(seed=seed,checkpoint=str(path.relative_to(root)),checkpoint_sha256=initial_sha,counts=dict(counts),
            strict_action_accuracy=measured,
            strict_keep_accuracy=counts['keep_strict']/counts['keep_menus'],
            strict_move_accuracy=counts['move_strict']/counts['move_menus'],
            exact_optimal_set_accuracy=counts['exact_hit']/counts['menus'],
            tolerant_optimal_set_accuracy=counts['tolerant_hit']/counts['menus'],
            move_exact_optimal_set_accuracy=counts['move_exact_hit']/counts['move_menus'],
            move_tolerant_optimal_set_accuracy=counts['move_tolerant_hit']/counts['move_menus'],
            regret_distribution_ms={k:distribution(v) for k,v in regrets.items()},
            condition_counts={k:dict(v) for k,v in by_condition.items()}))
    output=args.output or root/'bc_tie_diagnostic.json'
    result=dict(schema='bc-training-only-tie-diagnostic-v1',dataset_sha256=manifest['sha256'],
        teacher_log_sha256=sha(root/'teacher_log.json'),teacher_decision_sha256=source_hashes,
        tolerance_ms=TOLERANCE_MS,score_units='Heuristic reduction in summed group ETA, milliseconds; not measured CCT gain.',
        scope='Training teacher/BC only. No test data read, no model changes, no model selection.',
        rule='Teacher MOVE may match any maximum-score candidate. Teacher KEEP still requires KEEP, including zero-score moves.',
        caveat='Equal teacher estimates do not establish equal packet-level network outcomes. This does not replace strict accuracy.',
        teacher=teacher_summary,models=models)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    detail_path=output.with_name(output.stem+'_menus.jsonl.gz')
    with gzip.open(detail_path,'wt',encoding='utf-8') as handle:
        for row in details:handle.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(output),details=str(detail_path),teacher=teacher_summary,
        models=[{k:m[k] for k in ('seed','strict_action_accuracy','strict_move_accuracy','move_exact_optimal_set_accuracy','move_tolerant_optimal_set_accuracy','counts','regret_distribution_ms')} for m in models]),indent=2))


if __name__=='__main__':main()
