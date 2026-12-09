"""Reproduce the CPU experiment chain and record exact commands and output hashes."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True, help='new directory; existing results are never replaced')
    p.add_argument('--quick', action='store_true', help='one seed and short training; pipeline check, not final metrics')
    a = p.parse_args()
    project = Path(__file__).resolve().parent
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_path = out / 'manifest.json'
    manifest = {'status': 'running', 'quick': a.quick, 'python': sys.version, 'platform': platform.platform(),
                'source_sha256': {x.name: digest(x) for x in sorted(project.glob('*.py'))}, 'stages': []}

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')

    def stage(script, output, *arguments):
        path = out / output
        command = [sys.executable, str(project / script), *map(str, arguments), '--output', str(path)]
        item = {'script': script, 'command': command, 'output': output, 'status': 'running'}
        manifest['stages'].append(item)
        save()
        print(f'Running {script}', flush=True)
        with (out / f'{path.stem}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        item['returncode'] = result.returncode
        item['status'] = 'complete' if result.returncode == 0 and path.is_file() else 'failed'
        if item['status'] != 'complete':
            raise RuntimeError(f'{script} failed; inspect {path.stem}.log')
        item['sha256'] = digest(path)
        save()
        return path

    try:
        size = 1 if a.quick else 10
        seed_args = ('--train-seeds', 7) if a.quick else ()
        stage('coflow_benchmark.py', 'benchmark.json', '--seeds', size)
        admission = stage('coflow_ddqn.py', 'admission.json', '--test', size,
                          '--train', 4 if a.quick else 24, *seed_args)
        joint = stage('coflow_joint.py', 'joint.json', '--test', size,
                      '--train', 4 if a.quick else 18, *seed_args)
        stage('paired_analysis.py', 'admission_paired.json', admission, 'greedy', 'ddqn', 'p95_cct_ms', 'p95_fct_ms')
        stage('paired_analysis.py', 'joint_paired.json', joint, 'coflow_rule', 'joint_ddqn',
              'p95_cct_ms', 'p95_short_fct_ms', 'voluntary_moves')
        reserve = stage('coflow_reserve_sweep.py', 'reserve_factorial.json', '--factorial', '--seed', 4300, '--count', size)
        stage('paired_analysis.py', 'reserve_scoring_paired.json', reserve, 'flow_reserve', 'group_reserve',
              'p95_cct_ms', 'p95_short_fct_ms', 'voluntary_moves')
    except (OSError, RuntimeError, KeyboardInterrupt):
        manifest['status'] = 'failed'
        save()
        raise
    manifest['status'] = 'complete'
    save()
    print(f'Completed: {manifest_path}')


if __name__ == '__main__':
    main()
