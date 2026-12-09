"""Check saved experiment integrity; does not test whether an algorithm wins."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys


DEFAULT_RESULTS = Path(__file__).resolve().parent / 'results'
CPU = ('coflow_benchmark.json', 'coflow_ddqn.json', 'coflow_active.json',
       'coflow_joint_budget6_paced.json', 'coflow_reserve_factorial.json')
NS3 = ('prolet_smoke_run', 'prolet_coflow_ns3_smoke')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value):
    return type(value) is int and value >= 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def model_check(model):
    require(count(model.get('updates')) and model['updates'] > 0, 'model has no optimizer updates')
    weights = model.get('weights', model)
    hidden, output = weights['hidden'], weights['output']
    require(bool(hidden) and len(output) == len(hidden) + 1, 'invalid layer shape')
    width = len(hidden[0])
    require(width >= 2 and all(len(row) == width for row in hidden), 'invalid hidden layer width')
    require(all(number(x) for row in hidden for x in row) and all(number(x) for x in output),
            'non-finite weights')


def check_cpu(path):
    data = read(path)
    rows = data['runs']
    require(bool(rows), 'no run rows')
    traces = defaultdict(dict)
    budget = data.get('voluntary_budget')
    if budget is not None:
        require(count(budget), 'invalid budget')
    for row in rows:
        label = row['policy'], row.get('training_seed')
        case = row['scenario'], row['seed']
        require(case not in traces[label], f'duplicate trace {label}/{case}')
        traces[label][case] = row
        require(count(row['unfinished_flows']) and count(row['unfinished_coflows']),
                f'invalid unfinished count {label}/{case}')
        for key, value in row.items():
            if key.endswith('_ms'):
                require(number(value) and value >= 0, f'invalid metric {key} {label}/{case}')
        require(all(metric in row for metric in ('p95_fct_ms', 'p95_cct_ms')), 'missing core metrics')
        if budget is not None:
            moves = row['voluntary_moves']
            require(count(moves) and moves <= budget, f'budget exceeded {label}/{case}')
            if 'move_ticks' in row:
                ticks = row['move_ticks']
                require(len(ticks) == moves and all(count(t) for t in ticks) and ticks == sorted(set(ticks)),
                        f'invalid move log {label}/{case}')
        if 'fault_repairs' in row:
            require(count(row['fault_repairs']), f'invalid fault repair count {label}/{case}')
    trace_set = set(next(iter(traces.values())))
    require(len(traces) >= 2, 'no comparator')
    for label, found in traces.items():
        require(set(found) == trace_set, f'unmatched trace set: {label}')
    models = data.get('models', [])
    if isinstance(models, dict):
        models = [dict(m, training_seed=int(seed)) for seed, m in models.items()]
    declared_seeds = [m.get('training_seed') for m in models]
    compared_seeds = {seed for policy, seed in traces if policy in ('ddqn', 'joint_ddqn')}
    if compared_seeds:
        require(len(declared_seeds) == len(set(declared_seeds)) and set(declared_seeds) == compared_seeds,
                'model seeds do not match tested DDQN variants')
    for model in models:
        model_check(model)
        if 'training_seed' in model:
            require(any(seed == model['training_seed'] for _, seed in traces), 'unpaired checkpoint')
    if 'active_training' in data:
        model_check(data['active_training'])
        require(any(policy == 'active_ddqn' for policy, _ in traces), 'active model has no test runs')
    print(f'PASS {path.name}: {len(trace_set)} matched trace/scenario pairs x {len(traces)} policy/model variants, '
          f'{sum(r["unfinished_flows"] for r in rows)} unfinished flows across rows')


def check_ns3(folder):
    from prolet_smoke import summarize

    data = read(folder / 'summary.json')
    trace = folder / 'matched_trace.txt'
    content = trace.read_bytes()
    require(hashlib.sha256(content).hexdigest() == data['trace_sha256'], 'trace hash mismatch')
    lines = [line for line in content.splitlines() if line.strip()]
    total = data['flow_count']
    require(count(total) and total > 0 and int(lines[0]) == total == len(lines) - 1, 'trace flow count mismatch')
    require({'fecmp', 'prolet'} <= data['policies'].keys(), 'missing ProLet/fECMP comparator')
    trace_paths = set()
    for policy, metrics in data['policies'].items():
        run = folder / policy
        config = dict(line.split(maxsplit=1) for line in (run / 'config.txt').read_text(encoding='utf-8').splitlines()
                      if len(line.split(maxsplit=1)) == 2)
        trace_paths.add(config['FLOW_FILE'])
        require(PurePosixPath(config['FLOW_FILE']).name == trace.name, f'{policy} references another trace')
        require(PurePosixPath(config['TOPOLOGY_FILE']).stem == data['topology'], f'{policy} topology mismatch')
        completed, unfinished = metrics['completed'], metrics['unfinished']
        require(count(completed) and count(unfinished) and completed + unfinished == total,
                f'{policy} completion counts do not sum to inputs')
        raw = summarize(run / 'trace_out_fct.txt', total)
        require(raw['completed'] == completed, f'{policy} FCT log count mismatch')
        require(all(number(metrics[k]) and metrics[k] >= 0 and math.isclose(metrics[k], raw[k])
                    for k in ('mean_fct_us', 'p99_fct_us')), f'{policy} FCT summary mismatch')
    require(len(trace_paths) == 1, 'ns-3 policy configurations do not reference the same trace')
    print(f'PASS {folder.name}: {total} flows, matched trace SHA-256 and policy completion logs')


def check_mininet(folder):
    from mininet_factorial import analyze

    paths = sorted(folder.glob('*.json'))
    require(bool(paths), 'no raw Mininet runs')
    for path in paths:
        row = read(path)
        require(count(row['unfinished_flows']) and row['unfinished_flows'] == sum(
            flow['done_s'] is None for flow in row['flows']), f'inconsistent flow completion in {path.name}')
        require(len({flow['fid'] for flow in row['flows']}) == len(row['flows']),
                f'duplicate flow IDs in {path.name}')
        for group in row['coflows'].values():
            metric = group['cct_s']
            require(metric is None or number(metric) and metric >= 0, f'invalid CCT in {path.name}')
    cells = analyze(paths)['cells']
    require(all(set(cell['policies']) == {'flow', 'group', 'flow_reserve', 'group_reserve'} for cell in cells),
            'incomplete factorial cell')
    print(f'PASS {folder.name}: {len(cells)} matched factorial cells, {len(paths)} raw policy runs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--cpu', nargs='*', default=CPU, metavar='FILE')
    parser.add_argument('--ns3', nargs='*', default=NS3, metavar='FOLDER')
    parser.add_argument('--mininet', nargs='*', default=('mininet_factorial_live',), metavar='FOLDER')
    args = parser.parse_args()
    failed = False
    for check, names in ((check_cpu, args.cpu), (check_ns3, args.ns3), (check_mininet, args.mininet)):
        for name in names:
            try:
                check(args.results / name)
            except (ValueError, TypeError, OSError, KeyError, IndexError, RuntimeError) as exc:
                failed = True
                print(f'FAIL {name}: {exc}', file=sys.stderr)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
