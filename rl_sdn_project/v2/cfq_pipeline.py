"""Train CF-Q variants and write an evaluate.py policy file.

stage select : 8 configs (loss x init x tau) x 3 seeds, full data       -> policies_select.json (val only)
stage budget : selected config, first N traces (10/30/60/120/240) x 3 seeds -> policies_budget.json (val only)
stage final  : selected config, 3 seeds, named cfq_s{seed}                -> policies_final.json (test + ood)
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SEEDS = (7, 13, 29)
BC = {s: HERE.parent / f'results/ns3_rich_run/bc_only_seed{s}/final_model.json' for s in (7, 13, 29)}
# loss: huber regression of the advantage, or cost-sensitive classification (CS); init: random or the
# matching-seed BC network (which ranks like the teacher); tau: decision margin in ms.
CONFIGS = {f'{l}_{i}_t{t}': dict(loss=l, init=i, tau=t) for l in ('huber', 'cs') for i in ('rand', 'bc')
           for t in (0., .1)}


def train(data, out, seed, c, max_traces=0):
    if out.exists():
        return
    cmd = [sys.executable, str(HERE / 'cfq_train.py'), '--data', *map(str, data), '--out', str(out), '--seed', str(seed),
           '--tau', str(c['tau']), '--loss', c['loss'], '--select', 'regret', '--epochs', '60']
    if c['init'] == 'bc':
        cmd += ['--init', str(BC[seed])]
    if max_traces:
        cmd += ['--max-traces', str(max_traces)]
    subprocess.run(['nice', '-n', '19', *cmd], check=True, stdout=subprocess.DEVNULL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['select', 'budget', 'final'], required=True)
    p.add_argument('--data', nargs='+', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--config', help='selected config name (budget/final)')
    p.add_argument('--prefix', default='cfq')
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    a.models.mkdir(parents=True, exist_ok=True)
    pol = {}
    if a.stage == 'select':
        from concurrent.futures import ThreadPoolExecutor
        jobs = [(name, c, s) for name, c in CONFIGS.items() for s in SEEDS]
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda j: train(a.data, a.models / f'select_{j[0]}_s{j[2]}.json', j[2], j[1]), jobs))
        for name, c, s in jobs:
            pol[f'cfqsel_{name}_s{s}'] = dict(policy='rich_ddqn', model=str(a.models / f'select_{name}_s{s}.json'))
    elif a.stage == 'budget':
        c = CONFIGS[a.config]
        for n in (10, 30, 60, 120):
            for s in SEEDS:
                out = a.models / f'budget{n}_{a.config}_s{s}.json'
                train(a.data, out, s, c, n)
                pol[f'cfqbud{n}_s{s}'] = dict(policy='rich_ddqn', model=str(out))
    else:
        c = CONFIGS[a.config]
        for s in SEEDS:
            out = a.models / f'{a.prefix}_{a.config}_s{s}.json'
            train(a.data, out, s, c)
            pol[f'{a.prefix}_s{s}'] = dict(policy='rich_ddqn', model=str(out))
    path = a.models / f'policies_{a.stage}_{a.prefix}.json'
    path.write_text(json.dumps(pol, indent=1))
    print(path)


if __name__ == '__main__':
    main()
