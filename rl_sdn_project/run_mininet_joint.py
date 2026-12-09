"""Serial, counterbalanced frozen-policy Mininet measurements (WSL root)."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[41, 53, 67])
    parser.add_argument('--spines', type=int, choices=[2, 4], default=4)
    parser.add_argument('--groups', type=int, default=4)
    parser.add_argument('--budget', type=int, default=8)
    parser.add_argument('--timeout', type=float, default=32)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('choose a new output directory')
    if not args.checkpoint.is_file():
        parser.error('checkpoint does not exist')
    args.output_dir.mkdir(parents=True)
    policies = ['group_rule', 'group_reserve', 'admission_only', 'ddqn', 'ddqn_service_normalized']
    for index, seed in enumerate(args.seeds):
        ordered = policies[index % len(policies):] + policies[:index % len(policies)]
        for policy in ordered:
            target = args.output_dir / f'seed{seed}_{policy}.json'
            call = [sys.executable, str(Path(__file__).with_name('mininet_joint.py')),
                    '--policy', policy, '--seed', str(seed), '--spines', str(args.spines),
                    '--groups', str(args.groups), '--budget', str(args.budget),
                    '--timeout', str(args.timeout), '--output', str(target)]
            if policy.startswith('ddqn'):
                call += ['--checkpoint', str(args.checkpoint)]
            print('Starting', seed, policy, flush=True)
            subprocess.run(call, check=True)


if __name__ == '__main__':
    main()
