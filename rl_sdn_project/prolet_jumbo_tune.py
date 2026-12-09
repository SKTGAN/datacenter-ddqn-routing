"""Validation-only tuning of one ProLet lower-bound parameter in an isolated copy.

Does not alter the frozen joint-controller source/binary or tune on test traces.
All episodes still run the frozen ns3_joint_adapter.py and author DCQCN/PFC.
"""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


GRID_US=(1,2,4,8)
VALIDATION=tuple(range(8100,8106))
TEST=tuple(range(8200,8210))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patch(original, isolated, output):
    if isolated.name!='ns-3.19-prolet-jumbo-tune': raise ValueError('Expected isolated tuning copy')
    source=original/'scratch/network-load-balance.cc'
    before=source.read_text()
    anchor='    IntHop::multi = int_multi;'
    if before.count(anchor)!=1: raise ValueError('Patch anchor not unique')
    after=before.replace(anchor, '''    // Optional experiment-only ProLet dynamic lower bound. The author's
    // initial per-destination timeout (500 ns) and all other logic stay intact.
    const char* proletTune=std::getenv("PROLET_TIMEOUT_LB_NS");
    if (proletTune) {
        uint64_t lowerNs=std::strtoull(proletTune,0,10);
        NS_ASSERT_MSG(lowerNs>0,"ProLet lower bound must be positive");
        prolet_flowletTimeoutLB=NanoSeconds(lowerNs);
        std::cout << "PROLET_TUNED_LOWER_BOUND_NS " << lowerNs << std::endl;
    }
''' + anchor)
    (isolated/'scratch/network-load-balance.cc').write_text(after)
    output.mkdir(parents=True,exist_ok=True)
    (output/'timeout_only.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
        fromfile='frozen-joint/scratch/network-load-balance.cc',tofile='isolated-prolet-tune/scratch/network-load-balance.cc')))
    print('Patched',isolated)


def run_case(adapter, ns3root, model, output, seed, lower_us, reference=False):
    env=dict(os.environ,PROLET_TIMEOUT_LB_NS=str(lower_us*1000))
    args=[sys.executable,str(adapter),str(ns3root),'--model',str(model),'--output',str(output),
          '--seed',str(seed),'--elephants','16','--policies','prolet','--payload-size-bytes','9000',
          '--period-us','1000','--delay-us','6000','--timeout','120']
    with output.with_suffix('.console.log').open('w') as log:
        subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    summary=json.loads((output/'summary.json').read_text())
    value=summary['policies']['prolet']
    if value.get('returncode')!=0 or value.get('status')!='completed' or value['unfinished']:
        raise RuntimeError(f'Failed or incomplete tuning episode: {output}')
    return dict(seed=seed,lower_bound_us=lower_us,**value,
                fct_sha256=digest(output/'prolet/trace_out_fct.txt'),
                trace_sha256=summary['trace_sha256'],binary_sha256=summary['binary_sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-root',type=Path,required=True)
    p.add_argument('--isolated-root',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--patch-only',action='store_true')
    args=p.parse_args()
    original=args.original_root.resolve(); isolated=args.isolated_root.resolve(); output=args.output.resolve()
    if args.patch_only:
        patch(original,isolated,output); return
    output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists(): raise ValueError('Existing tuning protocol; choose a fresh output directory')
    adapter=Path(__file__).with_name('ns3_joint_adapter.py').resolve()
    original_binary=original/'build/scratch/network-load-balance'
    binary=isolated/'build/scratch/network-load-balance'
    original_hash=digest(original_binary); adapter_hash=digest(adapter)
    protocol=dict(name='ProLet validation-tuned lower bound',grid_us=GRID_US,validation_seeds=VALIDATION,
        test_seeds=TEST,selection='All runs must complete; minimum mean validation CCT; ties choose smaller gap',
        unchanged_initial_per_destination_timeout_ns=500,payload_size_bytes=9000,elephant_flows=16,
        original_binary_sha256=original_hash,tuned_binary_sha256=digest(binary),adapter_sha256=adapter_hash,
        parameter_scope='Only dynamic lower bound; not a full ProLet parameter or paper replication',
        timeout_patch_sha256=digest(output/'timeout_only.patch'))
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    # Independent wiring diagnostic; it is excluded from validation and test.
    reference=run_case(adapter,original,args.model,output/'regression_original_seed7792',7792,1,True)
    patched=run_case(adapter,isolated,args.model,output/'regression_tuned_seed7792',7792,1)
    equal=reference['fct_sha256']==patched['fct_sha256']
    (output/'regression.json').write_text(json.dumps(dict(original=reference,patched=patched,fct_byte_equal=equal),indent=2)+'\n')
    if not equal: raise AssertionError('1us lower-bound regression differs from frozen original ProLet')
    results=[]
    for lower in GRID_US:
        for seed in VALIDATION:
            record=run_case(adapter,isolated,args.model,output/f'val_lb{lower}_seed{seed}',seed,lower)
            results.append(record)
            (output/'validation.json').write_text(json.dumps(results,indent=2)+'\n')
            print(f'val gap={lower}us seed={seed} CCT={record["mean_cct_ms"]:.3f}ms',flush=True)
    means={lower:statistics.mean(r['mean_cct_ms'] for r in results if r['lower_bound_us']==lower) for lower in GRID_US}
    selected=min(GRID_US,key=lambda lower:(means[lower],lower))
    selection=dict(selected_lower_bound_us=selected,validation_mean_cct_ms=means,selection_uses_test=False)
    (output/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Selected',selected,'us from validation only',flush=True)
    test=[]
    for seed in TEST:
        record=run_case(adapter,isolated,args.model,output/f'test_lb{selected}_seed{seed}',seed,selected)
        test.append(record)
        (output/'test.json').write_text(json.dumps(test,indent=2)+'\n')
        print(f'test seed={seed} CCT={record["mean_cct_ms"]:.3f}ms',flush=True)
    assert digest(original_binary)==original_hash and digest(adapter)==adapter_hash, 'Frozen original changed'
    report=dict(protocol=protocol,regression_byte_equal=equal,selection=selection,
        test_mean_cct_ms=statistics.mean(r['mean_cct_ms'] for r in test),
        test_mean_p95_cct_ms=statistics.mean(r['p95_cct_ms'] for r in test),
        test_mean_path_changes=statistics.mean(r['source_tor_selected_path_changes'] for r in test),
        test_unfinished=sum(r['unfinished'] for r in test),validation=results,test=test)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('validation','test','protocol')},indent=2),flush=True)


if __name__=='__main__': main()
