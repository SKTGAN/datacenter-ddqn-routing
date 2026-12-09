"""Post-test feature exposure and network diagnostics; never trains/selects models.

An input outside empirical training min/max is a descriptive flag, not a proof
of causation or a calibrated distribution distance. Candidate rows are correlated
within decisions/episodes; counts below do not claim independent sample size.
"""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def teacher_bounds(root):
    with gzip.open(root/'bc_dataset.json.gz','rt',encoding='utf-8') as handle:
        examples=json.load(handle)
    low=[math.inf]*56; high=[-math.inf]*56; total=ungrouped=0
    for example in examples:
        for values in example['features']:
            assert len(values)==56 and all(map(math.isfinite,values))
            for i,value in enumerate(values):
                low[i]=min(low[i],value);high[i]=max(high[i],value)
            if not values[10]:
                total+=1;ungrouped+=int(values[8]==0)
    return dict(min=low,max=high,migration_candidates=total,ungrouped_migration_candidates=ungrouped)


def bounds_for(root,label,teacher):
    model=read(root/label/'final_model.json')
    if model['input_dim']!=56:return None
    meta=model['metadata']; stats=meta.get('feature_statistics')
    if label.startswith('bc_only_'):
        low=teacher['min'];high=teacher['max'];source='120 real teacher episodes, observed menus'
    else:
        if not stats:raise ValueError('No RL feature-exposure statistics: '+label)
        low=list(stats['min']);high=list(stats['max']);source='actual collected RL candidates'
        if label.startswith('bc_ddqn_'):
            low=[min(a,b) for a,b in zip(low,teacher['min'])]
            high=[max(a,b) for a,b in zip(high,teacher['max'])]
            source='union of BC teacher and actual collected RL candidates'
    assert len(low)==len(high)==56 and all(math.isfinite(v) for v in low+high)
    return dict(names=model['feature_names'],min=low,max=high,source=source)


def analyze_decisions(path,bounds):
    count=outside_any=migrations=ungrouped=0; out=[0]*56
    actual_low=[math.inf]*56;actual_high=[-math.inf]*56
    choices=keeps=0
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():continue
            event=json.loads(line)
            if event['candidates']:
                choices+=1;keeps+=event['choice'] is None
            for candidate in event['candidates']:
                values=candidate['features'];assert len(values)==56
                count+=1;flags=[]
                for i,value in enumerate(values):
                    tolerance=1e-9*max(1.,abs(bounds['min'][i]),abs(bounds['max'][i]))
                    flagged=value<bounds['min'][i]-tolerance or value>bounds['max'][i]+tolerance
                    out[i]+=flagged;flags.append(flagged)
                    actual_low[i]=min(actual_low[i],value);actual_high[i]=max(actual_high[i],value)
                outside_any+=any(flags)
                if candidate['action'] is not None:
                    migrations+=1;ungrouped+=int(values[8]==0)
    return dict(candidate_rows=count,candidates_outside_any_training_range=outside_any,
        outside_any_fraction=outside_any/count if count else None,
        feature_outside_counts=out,feature_outside_fraction=[x/count if count else None for x in out],
        migration_candidate_rows=migrations,ungrouped_migration_candidate_rows=ungrouped,
        ungrouped_migration_fraction=ungrouped/migrations if migrations else None,
        observed_min=actual_low if count else None,observed_max=actual_high if count else None,
        decision_menus=choices,keep_decisions=keeps)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();root=args.run.resolve()
    teacher=teacher_bounds(root);bounds={};records=[];network=[]
    for split in ('test','ood'):
        rows=read(root/f'{split}_results.json')
        for row in rows:
            folder=root/row['directory'];manifest=read(folder/'manifest.json')
            declared_mb=sum(f['bytes'] for f in manifest['flows'])/1e6
            network.append(dict(split=split,policy=row['policy'],condition=row['condition'],
                trace_seed=row['trace_seed'],declared_mb=declared_mb,
                **{key:row.get(key) for key in ('unfinished','unfinished_coflows','capped_mean_cct_ms',
                    'mean_cct_ms','p95_cct_ms','cnp_ecn','cnp_ooo','cnp_total','pfc_event_records',
                    'proposals_submitted','route_changes_applied','source_tor_selected_path_changes','rejections')},
                cnp_per_declared_mb=row.get('cnp_total',0)/declared_mb,
                pfc_per_declared_mb=row.get('pfc_event_records',0)/declared_mb))
            label=row['policy']
            if not label.startswith(('scratch_ddqn_seed','bc_only_seed','bc_ddqn_seed')):continue
            if label not in bounds:bounds[label]=bounds_for(root,label,teacher)
            result=analyze_decisions(folder/row['adapter_policy']/'decisions.jsonl',bounds[label])
            records.append(dict(split=split,model=label,condition=row['condition'],trace_seed=row['trace_seed'],
                directory=row['directory'],**result))
    buckets=defaultdict(list)
    for row in records:buckets[(row['split'],row['model'],row['condition'])].append(row)
    aggregated=[]
    for (split,model,condition),rows in sorted(buckets.items()):
        total=sum(r['candidate_rows'] for r in rows);migration=sum(r['migration_candidate_rows'] for r in rows)
        outside=[sum(r['feature_outside_counts'][i] for r in rows) for i in range(56)]
        aggregated.append(dict(split=split,model=model,condition=condition,episodes=len(rows),candidate_rows=total,
            outside_any_fraction=sum(r['candidates_outside_any_training_range'] for r in rows)/total if total else None,
            ungrouped_migration_fraction=sum(r['ungrouped_migration_candidate_rows'] for r in rows)/migration if migration else None,
            feature_outside_fraction=[v/total if total else None for v in outside],
            mean_episode_outside_fraction=statistics.mean(r['outside_any_fraction'] for r in rows if r['candidate_rows']) if total else None))
    output=args.output or root/'domain_diagnostics.json'
    output.write_text(json.dumps(dict(schema='rich-posthoc-domain-diagnostics-v1',
        scope='Descriptive held-out analysis only; no model updates, seed selection, or new rule tuning.',
        caveats=['Candidate rows are correlated, not independent trials.',
                 'Per-feature min/max does not test multivariate novelty or prove a performance cause.',
                 'CNP OoO notifications are not a complete packet-reordering count.',
                 'Normalize CNP/PFC by declared workload bytes; incomplete transfers need separate interpretation.',
                 'Only bandwidth/load/scale/delay change; topology nodes/edges remain fixed.'],
        teacher_exposure=teacher,training_bounds=bounds,episode_features=records,
        condition_features=aggregated,network_diagnostics=network),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(output),model_condition_groups=len(aggregated),network_rows=len(network))))


if __name__=='__main__':main()
