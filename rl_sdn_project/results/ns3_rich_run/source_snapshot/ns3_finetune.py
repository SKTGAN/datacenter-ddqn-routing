"""Offline-per-episode DDQN fine-tuning with real author ns-3 transitions.

The simulator and portable policy run in WSL. Only gradient updates run in
Windows NumPy. All traces, checkpoint copies, decisions and executions remain
on disk. No test result is used for fitting or checkpoint selection.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

from coflow_joint_v2 import Learner, json_hash
from joint_policy import FEATURES, JointPolicy

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ['ns3_finetune.py', 'coflow_joint_v2.py', 'joint_policy.py',
                'ns3_joint_adapter.py', 'ns3_joint_patch.py', 'ns3_joint_observer.inc']
GAMMA = .995


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def linux_path(path):
    path = Path(path).resolve()
    if os.name != 'nt':
        return str(path)
    return '/mnt/' + path.drive[0].lower() + '/' + path.as_posix()[3:]


def wsl_command(distro, args):
    return ['wsl.exe', '-d', distro, '--', *args] if os.name == 'nt' else args


def fingerprint(ns3_root, distro):
    code = """import hashlib,json,os,pathlib,sys
r=pathlib.Path(sys.argv[1]); b=next(p for p in sorted((r/'build/scratch').glob('*network-load-balance*')) if p.is_file() and os.access(p,os.X_OK))
sources=['src/point-to-point/model/switch-node.h','src/point-to-point/model/switch-node.cc','scratch/network-load-balance.cc','src/point-to-point/model/switch-mmu.h','src/point-to-point/model/switch-mmu.cc']
print(json.dumps({'binary_sha256':hashlib.sha256(b.read_bytes()).hexdigest(),'patched_source_sha256':{f:hashlib.sha256((r/f).read_bytes()).hexdigest() for f in sources}}))
"""
    result = subprocess.run(wsl_command(distro, ['python3', '-c', code, ns3_root]),
                            capture_output=True, text=True, encoding='utf-8', check=True)
    return json.loads(result.stdout)


def create_protocol(output, args):
    smoke = args.smoke
    seeds = [7] if smoke else [7, 13, 29]
    initial = {str(seed): str((HERE / 'results/joint_v2_run/models' /
               f'history_no_prior_seed{seed}.json').resolve()) for seed in seeds}
    value = dict(
        experiment='real ns-3 DDQN fine-tuning', scope='smoke' if smoke else 'frozen final protocol',
        preflight_diagnostics=dict(
            old_smoke='results/ns3_finetune_smoke, traces 7800-7801, before actual-actuation clock correction',
            aborted='results/ns3_finetune_run/ABORTED.json; partial training only; no validation/test accessed',
            restart='all three seeds reload original fluid checkpoints, fresh optimizer/replay, corrected actual-actuation clock'),
        training_seeds=seeds, training_trace_seeds=list(range(7800, 7802) if smoke else range(8000, 8030)),
        validation_trace_seeds=[] if smoke else list(range(8100, 8106)),
        test_trace_seeds=[] if smoke else list(range(8200, 8210)),
        training_episodes=2 if smoke else 30, gradient_updates_per_episode=8, batch_size=32,
        replay_capacity=4000, replay_sampling='with replacement', target_update_every=40,
        optimizer='Adam, fresh first/second moments; lr 0.0003; Huber; global gradient clip 10',
        variant='history_no_prior', initial_models=initial,
        initial_model_file_sha256={seed: sha(path) for seed, path in initial.items()},
        initial_optimizer='fresh Adam moments, no old replay', gamma_per_ms=GAMMA,
        reward=dict(request=-.012, active_group_ms=-.002,
                    terminal='-0.3*ln(1+mean_CCT_ms/10)-0.15*unfinished_coflows',
                    integration='left observed active groups over elapsed ms, discounted at interval start; clip to real terminal',
                    terminal_time='last actual completion if all complete; common hard horizon if unfinished',
                    no_decision='no fabricated transition; sample earlier replay; abort if replay is empty'),
        epsilon=dict(start=.35, end=.05, schedule='linear over all training episodes; fixed 0 for evaluation'),
        ns3_root=args.ns3_root, distro=args.distro, elephants=16, period_us=1000, delay_us=6000,
        horizon_ms=100, joint_budget=24, payload_bytes=9000,
        comparison_scope='all new fine-tuning, validation and test policies use 9000 B payload; separate from previous 1000 B runs',
        candidate_menu='same adapter top12+KEEP, gain/cooldown/availability rules',
        validation_rule_budgets=[1, 2, 6, 24],
        primary_metric='mean coflow completion time (ms); unfinished counts lexicographically first',
        secondary_metrics=['p95/max coflow completion time with only four coflows', 'p99 flow completion time',
                           'unfinished flows/groups', 'requested/applied route changes', 'inference wall time'],
        rule_selection='global validation mean CCT; lexicographic unfinished coflows/flows first; smaller budget breaks ties',
        test_policies=['fecmp', 'prolet', 'joint_hold', 'joint_rule_b24', 'joint_rule_validation_selected',
                       'finetuned_seed7', 'finetuned_seed13', 'finetuned_seed29',
                       'source_seed7', 'source_seed13', 'source_seed29'],
        final_checkpoint='all seeds after exactly 30 episodes, no checkpoint/model-seed selection',
        encoder='joint_policy FEATURES; physical MB; time in 1 ms at 100 Gb/s=12.5 MB; no byte rescaling',
        source_sha256={name: sha(HERE / name) for name in SOURCE_FILES},
        simulator=fingerprint(args.ns3_root, args.distro),
        threads=dict(OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, OMP_NUM_THREADS=1),
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source_snapshot').mkdir()
    for name in SOURCE_FILES:
        (output / 'source_snapshot' / name).write_bytes((HERE / name).read_bytes())
    write_json(output / 'protocol.json', value)
    write_json(output / 'environment.json', dict(python=sys.version, numpy=np.__version__,
               platform=platform.platform(), command=sys.argv, frozen_protocol_sha256=json_hash(value)))
    return value


def simulator_episode(output, model, trace_seed, frozen, policies='joint_ddqn', budget=24, epsilon=0., exploration_seed=0):
    # Refuse to mix changed adapter code or a changed author binary in one run.
    for source, expected in frozen['source_sha256'].items():
        if sha(HERE / source) != expected:
            raise RuntimeError('Source changed after protocol freeze: ' + source)
    output.parent.mkdir(parents=True, exist_ok=True)
    args = ['python3', linux_path(HERE / 'ns3_joint_adapter.py'), frozen['ns3_root'],
            '--model', linux_path(model), '--output', linux_path(output), '--seed', str(trace_seed),
            '--elephants', str(frozen['elephants']), '--period-us', str(frozen['period_us']),
            '--delay-us', str(frozen['delay_us']), '--horizon-ms', str(frozen['horizon_ms']),
            '--payload-size-bytes', str(frozen['payload_bytes']),
            '--budget', str(budget), '--policies', policies, '--epsilon', str(epsilon),
            '--exploration-seed', str(exploration_seed)]
    started = time.perf_counter()
    log_path = output.with_name(output.name + '_runner.log')
    with log_path.open('w', encoding='utf-8') as log:
        result = subprocess.run(wsl_command(frozen['distro'], args), stdout=log,
                                stderr=subprocess.STDOUT, timeout=1800)
    if result.returncode:
        raise RuntimeError(f'ns-3 adapter failed {result.returncode}; inspect {log_path}')
    measured = read_json(output / 'summary.json')
    assert measured['payload_size_bytes'] == frozen['payload_bytes']
    assert measured['physical_byte_scaling'] == 1
    assert measured['observation_period_us'] == frozen['period_us']
    assert measured['simulated_actuation_delay_us'] == frozen['delay_us']
    for key in ('binary_sha256', 'patched_source_sha256'):
        if measured[key] != frozen['simulator'][key]:
            raise RuntimeError('Author simulator changed after freeze: ' + key)
    if measured['model_sha256'] != sha(model):
        raise RuntimeError('Deployed checkpoint differs from episode checkpoint')
    for name, metrics in measured['policies'].items():
        if metrics['status'] == 'failed' or metrics['returncode']:
            raise RuntimeError(f'ns-3 {name} failed in {output}')
        assert metrics['payload_size_bytes'] == frozen['payload_bytes']
        assert 0 < metrics['max_serialized_packet_bytes'] <= metrics['device_mtu_bytes']
    measured['runner_wall_seconds'] = time.perf_counter() - started
    return measured


def load_initial(seed, path):
    payload = read_json(path)
    JointPolicy(payload)
    learner = Learner(seed, 'history_no_prior')
    assert payload['input_dim'] == 24 and payload['prior_weight'] == 0
    assert not payload['zero_rule_feature']
    for index, layer in enumerate(payload['layers']):
        weight, bias = np.asarray(layer['weights']), np.asarray(layer['bias'])
        assert weight.shape == learner.online.weights[index].shape
        assert bias.shape == learner.online.biases[index].shape
        learner.online.weights[index] = weight.copy()
        learner.online.biases[index] = bias.copy()
    learner.target.copy_from(learner.online)
    learner.initial_hash = json_hash(learner.online.payload({}))
    return learner


def collect_episode(folder, measured, learner):
    metrics = measured['policies']['joint_ddqn']
    rows = [json.loads(line) for line in (folder / 'joint_ddqn/decisions.jsonl').read_text().splitlines() if line]
    terminal_ns = (2_000_000_000 + measured['simulation_horizon_ms'] * 1_000_000
                   if metrics['unfinished'] else metrics['last_completion_ns'])
    assert terminal_ns is not None
    rows = [row for row in rows if row['time_ns'] <= terminal_ns]
    decisions = [row for row in rows if row['candidates']]
    mean_cct = metrics['mean_cct_ms']
    terminal_reward = -.3 * math.log1p((mean_cct if mean_cct is not None else measured['simulation_horizon_ms']) / 10.)
    terminal_reward -= .15 * metrics['unfinished_coflows']
    transitions = []
    for index, decision in enumerate(decisions):
        start = decision['time_ns']
        next_decision = decisions[index + 1] if index + 1 < len(decisions) else None
        end = next_decision['time_ns'] if next_decision else terminal_ns
        reward = -.012 if decision['choice'] is not None else 0.
        undiscounted_group_ms = 0.
        for row_index, observation in enumerate(rows):
            low = max(start, observation['time_ns'])
            high = min(end, rows[row_index + 1]['time_ns'] if row_index + 1 < len(rows) else terminal_ns)
            if high <= low:
                continue
            group_ms = observation['active_groups'] * (high - low) / 1e6
            undiscounted_group_ms += group_ms
            reward -= .002 * group_ms * GAMMA ** ((low - start) / 1e6)
        if next_decision is None:
            reward += GAMMA ** ((terminal_ns - start) / 1e6) * terminal_reward
        selected = next(item for item in decision['candidates'] if item['action'] == decision['choice'])
        future = [item['features'] for item in next_decision['candidates']] if next_decision else []
        discount = GAMMA ** ((end - start) / 1e6) if next_decision else 0.
        learner.replay.append((selected['features'], reward, future, discount))
        transitions.append(dict(time_ns=start, next_time_ns=end, choice=decision['choice'],
            features=selected['features'], reward=reward, next_candidates=future,
            bootstrap_discount=discount, elapsed_ms=(end-start)/1e6,
            active_group_ms=undiscounted_group_ms, terminal=next_decision is None))
        values = np.asarray([item['features'] for item in decision['candidates']])
        learner.feature_min = np.minimum(learner.feature_min, values.min(axis=0))
        learner.feature_max = np.maximum(learner.feature_max, values.max(axis=0))
        learner.feature_sum += values.sum(axis=0)
        learner.feature_count += len(values)
    evidence = dict(terminal_ns=terminal_ns, last_completion_ns=metrics['last_completion_ns'],
        terminal_reward=terminal_reward, decision_count=len(decisions), unique_new_transitions=len(transitions),
        holds=sum(row['choice'] is None for row in decisions),
        requests=sum(row['choice'] is not None for row in decisions),
        applied=metrics['route_changes_applied'], proposals=metrics['proposals_submitted'],
        hold_fraction=sum(row['choice'] is None for row in decisions)/max(1,len(decisions)),
        empty_episode=not decisions, transitions=transitions)
    write_json(folder / 'replay_transitions.json', evidence)
    return {key: value for key, value in evidence.items() if key != 'transitions'}


def train_seed(output, frozen, seed):
    initial = frozen['initial_models'][str(seed)]
    if sha(initial) != frozen['initial_model_file_sha256'][str(seed)]:
        raise RuntimeError('Initial fluid checkpoint changed')
    learner = load_initial(seed, initial)
    folder = output / f'training_seed{seed}'
    folder.mkdir()
    (folder / 'checkpoints').mkdir()
    (folder / 'initial_fluid_checkpoint.json').write_bytes(Path(initial).read_bytes())
    curve = []
    total_transitions = 0
    started = time.perf_counter()
    for episode, trace_seed in enumerate(frozen['training_trace_seeds']):
        epsilon = .35 - .30 * episode / max(1, frozen['training_episodes'] - 1)
        metadata = dict(protocol_sha256=json_hash(frozen), completed_training_episodes=episode,
                        initial_fluid_file_sha256=sha(initial), fresh_optimizer=True)
        checkpoint = folder / 'checkpoints' / f'before_episode{episode+1:03d}.json'
        # Pre-episode metadata has no observed feature distribution in episode 1.
        payload = learner.online.payload(metadata) if not learner.feature_count else learner.payload(metadata)
        write_json(checkpoint, payload)
        run_dir = folder / f'episode{episode+1:03d}_trace{trace_seed}'
        measured = simulator_episode(run_dir, checkpoint, trace_seed, frozen,
            epsilon=epsilon, exploration_seed=seed * 100000 + episode)
        evidence = collect_episode(run_dir, measured, learner)
        total_transitions += evidence['unique_new_transitions']
        if not learner.replay:
            write_json(folder / 'blocked_empty_replay.json', dict(episode=episode+1, **evidence))
            raise RuntimeError('No authentic transition yet; fixed update budget cannot be fabricated')
        loss = learner.learn(frozen['gradient_updates_per_episode'], frozen['batch_size'])
        row = dict(episode=episode+1, trace_seed=trace_seed, epsilon=epsilon, loss=loss,
            gradient_updates=learner.updates, replay_size=len(learner.replay),
            total_collected_transitions=total_transitions, **learner.online.last_statistics,
            **evidence, metrics=measured['policies']['joint_ddqn'],
            trace_sha256=measured['trace_sha256'], deployed_model_sha256=measured['model_sha256'],
            wall_seconds=measured['runner_wall_seconds'])
        curve.append(row)
        write_json(folder / 'learning_curve.json', curve)
        print(f'ns3 seed {seed} episode {episode+1}/{frozen["training_episodes"]} '
              f'CCT {row["metrics"]["mean_cct_ms"]:.3f} ms updates {learner.updates} '
              f'new transitions {evidence["unique_new_transitions"]} loss {loss:.5f}', flush=True)
    assert learner.updates == frozen['training_episodes'] * frozen['gradient_updates_per_episode']
    final = folder / 'final_model.json'
    write_json(final, learner.payload(dict(protocol_sha256=json_hash(frozen),
        training_episodes=len(curve), initial_fluid_file_sha256=sha(initial), fresh_optimizer=True,
        total_collected_transitions=total_transitions, domain='real author ns-3, 100 Gb/s, 6 ms execution delay')))
    probes = [row[0] for row in list(learner.replay)[:32]]
    pure = JointPolicy(read_json(final))
    np.testing.assert_allclose([pure.score(item) for item in probes], learner.online.forward(probes), atol=1e-10, rtol=1e-10)
    summary = dict(training_seed=seed, checkpoint=str(final.relative_to(output)),
        episodes=len(curve), updates=learner.updates, collected_transitions=total_transitions,
        initial_parameter_sha256=learner.initial_hash, final_parameter_sha256=json_hash(learner.online.payload({})),
        initial_file_sha256=sha(initial), final_file_sha256=sha(final), elapsed_seconds=time.perf_counter()-started)
    write_json(folder / 'training_summary.json', summary)
    return summary


def evaluation_job(output, frozen, phase, label, policy, budget, model, trace_seed):
    folder = output / phase / f'{label}_trace{trace_seed}'
    measured = simulator_episode(folder, model, trace_seed, frozen, policies=policy, budget=budget)
    return dict(policy=label, adapter_policy=policy, budget=budget, trace_seed=trace_seed,
                training_seed=int(label.split('seed')[-1]) if label.startswith(('finetuned_seed','source_seed')) else None,
                model_sha256=measured['model_sha256'], trace_sha256=measured['trace_sha256'],
                directory=str(folder.relative_to(output)), **measured['policies'][policy])


def evaluate(output, frozen, phase, workers):
    initial = Path(frozen['initial_models'][str(frozen['training_seeds'][0])])
    jobs = []
    if phase == 'validation':
        for budget in frozen['validation_rule_budgets']:
            for seed in frozen['validation_trace_seeds']:
                jobs.append((f'joint_rule_b{budget}', 'joint_rule', budget, initial, seed))
    else:
        selected = read_json(output / 'rule_selection.json')['budget']
        rules = [('fecmp', 'fecmp', 24), ('prolet', 'prolet', 24), ('joint_hold', 'joint_hold', 0),
                 ('joint_rule_b24', 'joint_rule', 24)]
        if selected != 24:
            rules.append(('joint_rule_validation_selected', 'joint_rule', selected))
        for label, policy, budget in rules:
            for seed in frozen['test_trace_seeds']:
                jobs.append((label, policy, budget, initial, seed))
        for training_seed in frozen['training_seeds']:
            model = output / f'training_seed{training_seed}/final_model.json'
            for seed in frozen['test_trace_seeds']:
                jobs.append((f'finetuned_seed{training_seed}', 'joint_ddqn', 24, model, seed))
                jobs.append((f'source_seed{training_seed}', 'joint_ddqn', 24,
                             Path(frozen['initial_models'][str(training_seed)]), seed))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluation_job, output, frozen, phase, *job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            write_json(output / f'{phase}_partial.json', rows)
            print(f'ns3 {phase} {len(rows)}/{len(jobs)}', flush=True)
    if phase == 'validation':
        scores = []
        for budget in frozen['validation_rule_budgets']:
            values = [row for row in rows if row['budget'] == budget]
            objective = (sum(row['unfinished_coflows'] for row in values),
                         sum(row['unfinished'] for row in values),
                         sum(row['mean_cct_ms'] or frozen['horizon_ms'] for row in values)/len(values), budget)
            scores.append(dict(budget=budget, objective=objective))
        choice = min(scores, key=lambda row: row['objective'])
        write_json(output / 'rule_selection.json', dict(**choice, candidates=scores,
                   selection_split='validation only', frozen_before_test=True))
    elif selected == 24:
        rows += [{**row, 'policy':'joint_rule_validation_selected', 'same_run_as':'joint_rule_b24'}
                 for row in rows if row['policy'] == 'joint_rule_b24']
    write_json(output / f'{phase}_results.json', rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ns3-root', default='/home/sktgan/coflow-prolet-repro/ns-3.19-joint')
    parser.add_argument('--distro', default='Ubuntu')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--phase', choices=['train','validation','test','all'], default='all')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / 'protocol.json').exists():
        frozen = read_json(output / 'protocol.json')
    else:
        frozen = create_protocol(output, args)
    if args.phase in ('train', 'all'):
        summaries = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(train_seed, output, frozen, seed) for seed in frozen['training_seeds']]
            for future in as_completed(futures):
                summaries.append(future.result())
                write_json(output / 'training_summaries.json', summaries)
    if frozen['scope'] != 'smoke':
        if args.phase in ('validation','all'):
            evaluate(output, frozen, 'validation', args.workers)
        if args.phase in ('test','all'):
            evaluate(output, frozen, 'test', args.workers)


if __name__ == '__main__':
    main()
