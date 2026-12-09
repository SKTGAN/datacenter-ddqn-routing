"""Predeclared stratified actual-observation replay for held-out rich episodes.

Select the smallest traffic seed per (policy, condition), for every ID and OOD
condition. Selection never reads outcomes. Alias policies sharing the same run
are deduplicated. Physical input pairing is audited separately for all runs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from verify_ns3_rich import verify_episode


def read(path):return json.loads(path.read_text(encoding='utf8'))


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--workers',type=int,default=2);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run=args.run
    if args.output.exists():raise ValueError('Audit output exists')
    samples={};strata=[]
    for split in ('test','ood'):
        candidates={}
        for row in read(run/f'{split}_results.json'):
            key=row['policy'],row['condition']
            if key not in candidates or row['trace_seed']<candidates[key]['trace_seed']:candidates[key]=row
        for (policy,condition),row in sorted(candidates.items()):
            strata.append(dict(split=split,policy=policy,condition=condition,trace_seed=row['trace_seed'],directory=row['directory']))
            samples[row['directory']]=run/row['directory']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    selection=args.output.with_name(args.output.stem+'_selection.json')
    selection.write_text(json.dumps(dict(rule=__doc__,strata=strata),indent=2)+'\n',encoding='utf8')
    reports=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(verify_episode,folder):directory for directory,folder in samples.items()}
        for future in as_completed(futures):
            result=future.result();result['relative_directory']=futures[future];reports.append(result)
            if len(reports)%16==0:print(f'Actual observation replay {len(reports)}/{len(samples)}',flush=True)
    reports.sort(key=lambda row:row['relative_directory'])
    summary=dict(passed=True,logical_strata=len(strata),independent_runs=len(reports),
        observations=sum(r['observations_replayed'] for r in reports),candidates=sum(r['candidates_rebuilt'] for r in reports),
        max_feature_error=max(r['max_feature_error'] for r in reports),max_q_error=max(r['max_q_error'] for r in reports),
        neural_runs=sum(r['independent_numpy_model'] for r in reports),
        post_apply_candidates=sum(r['post_apply_candidates'] for r in reports),
        selection='Smallest trace seed per policy/condition for both ID and OOD, chosen without reading outcomes; aliases deduplicated',
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),episode_reports=reports)
    args.output.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k!='episode_reports'},indent=2))


if __name__=='__main__':main()
