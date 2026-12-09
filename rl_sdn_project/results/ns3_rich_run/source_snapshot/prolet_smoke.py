"""Run the upstream ProLet and flow-ECMP engines on one packet-level trace.

This bypasses legacy run.py orchestration, but uses its config template and
DCQCN/PFC parameters. Run from Linux/WSL after building the upstream executable.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path


TOPO = 'leaf_spine_128_100G_OS2'
STOCK = 'L_40.00_CDF_AliStorage2019_N_128_T_100ms_B_100_flow.txt'


def upstream_template(root):
    tree = ast.parse((root / 'run.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(x, ast.Name) and x.id == 'config_template' for x in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError('Cannot find author configuration template')


def summarize(path, expected):
    rows = [list(map(int, line.split())) for line in path.read_text().splitlines() if line.strip()]
    if not rows or any(len(row) != 8 for row in rows):
        raise RuntimeError(f'No valid completion data in {path}')
    if len(rows) > expected:
        raise RuntimeError('Completion count exceeds the input flow count')
    values = sorted(row[6] / 1000 for row in rows)
    return {'completed': len(rows), 'unfinished': expected - len(rows),
            'mean_fct_us': statistics.mean(values),
            'p99_fct_us': values[math.ceil(.99 * len(values)) - 1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ns3_root', type=Path)
    p.add_argument('--trace', type=Path, help='Run a custom ns-3 flow file; default takes 3000 stock rows')
    p.add_argument('--stock-rows', type=int, default=3000)
    p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.stock_rows < 1 or args.timeout < 1:
        p.error('stock-rows and timeout must be positive')
    root = args.ns3_root.resolve()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    binary = next((x for x in sorted((root / 'build/scratch').glob('*network-load-balance*'))
                   if x.is_file() and os.access(x, os.X_OK)), None)
    if binary is None:
        raise RuntimeError('Upstream network-load-balance executable has not been built')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = args.trace.resolve() if args.trace else root / 'config' / STOCK
    with source.open() as stream:
        expected = int(stream.readline())
        if args.trace:
            rows = stream.readlines()
        else:
            from itertools import islice
            rows = list(islice(stream, args.stock_rows))
            expected = min(expected, args.stock_rows)
    if len(rows) != expected or not rows:
        raise ValueError('Input header and nonempty trace rows disagree')
    finish = max(2.006, float(rows[-1].split()[-1]) + .005)
    trace = output / 'matched_trace.txt'
    trace.write_text(str(expected) + '\n' + ''.join(rows), encoding='ascii')
    template = upstream_template(root)
    rates = (20, 50, 100, 200, 250, 400)
    maps = {name: '6 ' + ' '.join(f'{rate * 10**9} {value}' for rate in rates)
            for name, value in [('kmax_map', 400), ('kmin_map', 100), ('pmax_map', .2)]}
    env = dict(os.environ, LD_LIBRARY_PATH=str(root / 'build') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    result = {'revision': revision, 'topology': TOPO, 'transport': 'DCQCN/PFC',
              'trace_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(),
              'flow_count': expected, 'policies': {}}
    for name, mode in [('fecmp', 0), ('prolet', 10)]:
        folder = output / name
        folder.mkdir()
        config = template.format(id='SMOKE', topo=TOPO, flow='SMOKE', qlen_mon_start=2,
                                 qlen_mon_end=finish, sw_monitoring_interval=10000,
                                 flowgen_start_time=2, flowgen_stop_time=finish,
                                 load=80, buffer_size=9, lb_mode=mode, cwh_tx_expiry_time=1000,
                                 cwh_extra_reply_deadline=4, cwh_default_voq_waiting_time=400,
                                 cwh_path_pause_time=16, cwh_extra_voq_flush_time=64,
                                 enabled_pfc=1, enabled_irn=0, enabled_reroute=1, threshold=500000,
                                 cc_mode=1, ai=40, hai=100, dctcp_ai=1000, has_win=0, var_win=0,
                                 fast_react=0, mi=0, int_multi=1, ewma_gain=.00390625, **maps)
        config = config.replace('config/SMOKE.txt', str(trace))
        config = re.sub(r'mix/output/SMOKE/SMOKE', str(folder / 'trace'), config)
        conf = folder / 'config.txt'
        conf.write_text(config)
        with (folder / 'run.log').open('w') as log:
            subprocess.run([str(binary), str(conf)], cwd=root, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
        result['policies'][name] = summarize(folder / 'trace_out_fct.txt', expected)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
