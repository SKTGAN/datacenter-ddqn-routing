"""Run serial paired Mininet coflow tests; launch from root inside WSL."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--budget', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--resume', action='store_true', help='skip already written logs')
    parser.add_argument('--zero-anchor', action='store_true', help='also compare both rules with no voluntary moves')
    parser.add_argument('--reserved', action='store_true', help='compare group vs group_reserve (250 ms seed 13; 750 ms seed 29)')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = [(2., .25, args.budget), (2., .75, args.budget), (5., .25, args.budget), (5., .75, args.budget)]
    if args.zero_anchor and args.budget:
        cases.append((2., .25, 0))
    for i, (fault, delay, budget) in enumerate(cases):
        policies = ('group', 'group_reserve') if args.reserved else ('flow', 'group')
        for policy in (policies if i % 2 == 0 else policies[::-1]):
            tag = ('early' if fault == 2 else 'late') + str(round(delay * 1000))
            seed = (13 if delay == .25 else 29) if args.reserved else args.seed
            extra = '' if budget == 2 and seed == 7 else f'_b{budget}_s{seed}'
            if args.reserved and budget == 2:
                extra = f'_s{seed}'
            family = 'reserved' if args.reserved else 'sweep'
            log = output / f'mininet_{family}_{tag}{extra}_{policy}.json'
            if log.exists():
                if args.resume:
                    continue
                raise FileExistsError(log)
            command = [sys.executable, str(Path(__file__).with_name('mininet_coflow.py')), '--policy', policy,
                       '--seed', str(seed), '--delay', str(delay), '--budget', str(budget),
                       '--fault-at', str(fault), '--restore-at', str(fault + 2.5), '--output', str(log)]
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
