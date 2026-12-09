"""Audit and summarize the preserved matched ns-3 runs (never changes raw runs)."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    args=p.parse_args(); root=args.results
    entries=[]; audits=[]; shift={}
    for folder in sorted(root.glob('ns3_joint_e*_seed*')):
        path=folder/'summary.json'
        if not path.exists(): continue
        s=json.loads(path.read_text()); entries.append(dict(case=folder.name,**s))
        for policy,data in s['policies'].items():
            if policy not in ('joint_ddqn','joint_rule','joint_hold'): continue
            ds=folder/policy/'decisions.jsonl'
            if not ds.exists(): continue
            model=json.loads((folder/'deployed_checkpoint.json').read_text())
            fs=model.get('metadata',{}).get('feature_statistics',{})
            counts=[0]*24; sample_count=0; q_choices=0; q_mismatches=0
            for line in ds.read_text().splitlines():
                rec=json.loads(line); candidates=rec['candidates']
                if not candidates: continue
                if policy=='joint_ddqn' and rec.get('epsilon',0)==0:
                    choice=max(candidates,key=lambda x:x['q'])['action']
                    q_choices+=1; q_mismatches+=choice!=rec['choice']
                for candidate in candidates:
                    sample_count+=1
                    if fs:
                        for i,v in enumerate(candidate['features']):
                            counts[i]+=int(v<fs['min'][i]-1e-9 or v>fs['max'][i]+1e-9)
            audits.append(dict(case=folder.name,policy=policy,greedy_q_decisions=q_choices,
                               q_argmax_mismatches=q_mismatches,contexts=sample_count))
            if sample_count and fs:
                shift[f'{folder.name}/{policy}']={name:dict(outside_train_minmax=count,
                             fraction=count/sample_count,training_range=[fs['min'][i],fs['max'][i]])
                             for i,(name,count) in enumerate(zip(fs['names'],counts)) if count}
        if 'fecmp' in s['policies'] and 'joint_hold' in s['policies']:
            a=folder/'fecmp/trace_out_fct.txt'; b=folder/'joint_hold/trace_out_fct.txt'
            audits.append(dict(case=folder.name,hold_fct_byte_equal_ecmp=a.read_bytes()==b.read_bytes(),
                               ecmp_fct_sha256=hashlib.sha256(a.read_bytes()).hexdigest(),
                               hold_fct_sha256=hashlib.sha256(b.read_bytes()).hexdigest()))
    groups={}
    for count in (16,32):
        runs=[s for s in entries if s['case'] in [f'ns3_joint_e{count}_seed{seed}' for seed in (7,11,19)]]
        if not runs: continue
        groups[str(count)]={}
        for policy in ('fecmp','prolet','joint_ddqn','joint_rule','joint_hold'):
            selected=[s['policies'][policy] for s in runs if policy in s['policies']]
            if not selected: continue
            groups[str(count)][policy]=dict(runs=len(selected),unfinished=sum(x['unfinished'] for x in selected),
                mean_of_run_mean_cct_ms=statistics.mean(x['mean_cct_ms'] for x in selected),
                mean_of_run_p95_cct_ms=statistics.mean(x['p95_cct_ms'] for x in selected),
                mean_of_run_mean_fct_us=statistics.mean(x['mean_fct_us'] for x in selected),
                mean_path_changes=statistics.mean(x['source_tor_selected_path_changes'] for x in selected))
    result=dict(runs=entries,normal_seed_aggregates=groups,audits=audits,feature_shift=shift,
                caution='Descriptive paired runs only; 3 seeds and 4/8 coflows per trace do not establish SOTA superiority. P95 per trace with 4/8 coflows is its maximum.')
    out=root/'ns3_joint_comparison.json'; out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(groups,indent=2))
    print('Saved',out)


if __name__=='__main__': main()
