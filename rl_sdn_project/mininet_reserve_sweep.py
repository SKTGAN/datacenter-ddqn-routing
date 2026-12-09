"""Serial, counterbalanced reserve-policy experiments. Run in WSL as root."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[13, 29])
    parser.add_argument('--delays', type=float, nargs='+', default=[.25, .75])
    parser.add_argument('--fault-times', type=float, nargs='+', default=[2., 5.])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--comparison', choices=('reserve', 'scoring', 'factorial'), default='reserve',
                        help='choose group reserve effect, scoring with common reserve, or all four policies')
    args = parser.parse_args()
    if args.repeats < 1 or any(x < 0 for x in args.delays) or any(not 0 < t < 19.5 for t in args.fault_times):
        parser.error('invalid delay, fault time, or repeat count')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name('mininet_coflow.py')
    cases = [(seed, delay, fault, r) for seed in args.seeds for delay in args.delays
             for fault in args.fault_times for r in range(args.repeats)]
    for i, (seed, delay, fault, repeat) in enumerate(cases):
        policies = {'reserve': ('group', 'group_reserve'), 'scoring': ('flow_reserve', 'group_reserve'),
                    'factorial': ('flow', 'group', 'flow_reserve', 'group_reserve')}[args.comparison]
        order = (policies if i % 2 == 0 else tuple(reversed(policies))) if len(policies) == 2 else (
            policies[i % 4:] + policies[:i % 4])
        for policy in order:
            output = args.output_dir / f's{seed}_d{delay:g}_f{fault:g}_r{repeat}_{policy}.json'
            if output.exists():
                if args.resume:
                    continue
                raise FileExistsError(output)
            subprocess.run([sys.executable, str(script), '--seed', str(seed), '--delay', str(delay),
                            '--fault-at', str(fault), '--restore-at', str(fault + 2.5),
                            '--budget', '2', '--policy', policy, '--repeat', str(repeat),
                            '--output', str(output)], check=True)


if __name__ == '__main__':
    main()
