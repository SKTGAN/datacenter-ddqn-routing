"""Replay an already validation-selected ProLet setting on a new frozen test split."""
import argparse
import json
import statistics
from pathlib import Path

from prolet_jumbo_tune import digest, run_case


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selected-experiment',type=Path,required=True)
    p.add_argument('--comparison-protocol',type=Path,required=True)
    p.add_argument('--isolated-root',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    selection_path=args.selected_experiment/'selection.json'
    selection=json.loads(selection_path.read_text())
    selected_protocol=json.loads((args.selected_experiment/'protocol.json').read_text())
    comparison=json.loads(args.comparison_protocol.read_text())
    assert comparison['elephants']==16 and comparison['payload_bytes']==9000
    assert comparison['period_us']==1000 and comparison['delay_us']==6000 and comparison['horizon_ms']==100
    assert comparison['test_trace_seeds']==list(range(8500,8510))
    adapter=Path(__file__).with_name('ns3_joint_adapter.py').resolve()
    lower=selection['selected_lower_bound_us']
    assert lower==4 and selection['selection_uses_test'] is False
    binary=args.isolated_root/'build/scratch/network-load-balance'
    protocol=dict(name='ProLet (validation-selected lower bound), additional reward-alignment test baseline',
        comparison_protocol_sha256=digest(args.comparison_protocol),test_seeds=comparison['test_trace_seeds'],
        lower_bound_us=lower,selection_source=str(selection_path.resolve()),selection_source_sha256=digest(selection_path),
        selection_validation_seeds=selected_protocol['validation_seeds'],new_validation_or_retuning=False,
        isolated_binary_sha256=digest(binary),adapter_sha256=digest(adapter),payload_size_bytes=9000,
        elephants=16,short_flows=64,observation_period_us=1000,joint_controller_delay_us=6000,
        native_prolet_timing='Native per-packet/flowlet logic; controller delay is not imposed on ProLet',
        initial_per_destination_timeout_ns=500,
        scope='Only the previously selected dynamic lower bound; not a full paper replication')
    target=output/'protocol.json'
    if target.exists():
        assert json.loads(target.read_text())==protocol, 'Prepared baseline protocol changed'
    else:
        target.write_text(json.dumps(protocol,indent=2)+'\n')
    if args.prepare_only:
        print('Prepared independent protocol; no test simulation performed.'); return
    if (output/'test.json').exists(): raise ValueError('New test split already started; preserve it')
    tests=[]
    for seed in protocol['test_seeds']:
        row=run_case(adapter,args.isolated_root,args.model,output/f'test_lb{lower}_seed{seed}',seed,lower)
        tests.append(row)
        (output/'test.json').write_text(json.dumps(tests,indent=2)+'\n')
        print(f'test seed={seed} fixed LB={lower}us CCT={row["mean_cct_ms"]:.3f}ms',flush=True)
    assert digest(adapter)==protocol['adapter_sha256'] and digest(binary)==protocol['isolated_binary_sha256']
    summary=dict(protocol=protocol,test_mean_cct_ms=statistics.mean(r['mean_cct_ms'] for r in tests),
        test_mean_p95_cct_ms=statistics.mean(r['p95_cct_ms'] for r in tests),
        test_mean_fct_us=statistics.mean(r['mean_fct_us'] for r in tests),
        test_mean_path_changes=statistics.mean(r['source_tor_selected_path_changes'] for r in tests),
        unfinished=sum(r['unfinished'] for r in tests),test=tests)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('protocol','test')},indent=2),flush=True)


if __name__=='__main__': main()
