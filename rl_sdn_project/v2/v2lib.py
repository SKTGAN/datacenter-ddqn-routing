"""Shared helpers for the v2 study: scenario cases, one-episode execution, metrics.

Runs are executed as `nice -n 19` subprocesses with single-threaded BLAS so that the
study never competes with other users of a shared server. Every episode directory
keeps summary.json, the FCT file and the coflow table; the heavy raw telemetry is
deleted unless keep='decisions' or keep='all'.
"""
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
V1 = HERE.parent
sys.path.insert(0, str(V1))
from ns3_rich_train import TRAIN_CASES, OOD_CASES, TEACHER, case  # noqa: E402,F401

CONTROL = dict(budget=24, cooldown_us=3000, min_remaining_bytes=2000000, candidate_limit=32)
NS3_ROOT = Path(os.environ.get('V2_NS3_ROOT', Path.home() / 'Desktop/paper2/netlab_ddqn/ns-3.19-rich'))
PYTHON = os.environ.get('V2_PYTHON', sys.executable)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def flow_metrics(folder, policy):
    """Per-class FCT statistics from the simulator's own FCT file."""
    rows = read_json(folder / 'manifest.json')['flows']
    sport = defaultdict(lambda: 10000)
    dport = defaultdict(lambda: 100)
    mapping = {}
    for r in rows:
        mapping[(r['src'], r['dst'], sport[r['src']], dport[r['dst']])] = r
        sport[r['src']] += 1
        dport[r['dst']] += 1
    short, long_ = [], []
    path = folder / policy / 'trace_out_fct.txt'
    for line in (path.read_text().splitlines() if path.exists() else []):
        if not line.strip():
            continue
        v = list(map(int, line.split()))
        r = mapping[tuple(v[:4])]
        (short if r['traffic_class'] == 'independent_short' else long_).append(v[6] / 1000)  # us
    groups = read_json(folder / policy / 'coflow_completion.json')
    ccts = [g['cct_ms'] for g in groups if g['completed']]
    return dict(short_flows_completed=len(short), short_mean_fct_us=sum(short) / len(short) if short else None,
                short_p99_fct_us=quantile(short, .99), long_mean_fct_us=sum(long_) / len(long_) if long_ else None,
                cct_ms=ccts, p95_cct_ms_completed=quantile(ccts, .95), max_cct_ms=max(ccts) if ccts else None)


MAX_LOAD = float(os.environ.get('V2_MAX_LOAD', 48))
import threading
_THROTTLE_LOCK = threading.Lock()
MIN_SIMS = int(os.environ.get('V2_MIN_SIMS', 0))   # niced floor: weight 15 vs 1024, ~1.5% of a busy core each


def _our_sims():
    try:
        out = subprocess.run(['pgrep', '-u', str(os.getuid()), '-fc', str(NS3_ROOT / 'build/scratch/network-load-balance')],
                             capture_output=True, text=True).stdout.strip()
        return int(out or 0)
    except Exception:
        return 1 << 30


def throttle():
    """Shared-server courtesy: start a new simulation only while the 1-min load is below MAX_LOAD
    (or while fewer than MIN_SIMS of our nice-19 simulations are running)."""
    import random
    with _THROTTLE_LOCK:   # one starter at a time, so the floor is not overshot by concurrent threads
        while os.getloadavg()[0] > MAX_LOAD and _our_sims() >= MIN_SIMS:
            time.sleep(15 + 15 * random.random())
        if os.getloadavg()[0] > MAX_LOAD:
            time.sleep(20)  # let the simulation we are about to start show up before the next check


def run_episode(folder, condition, seed, policy, model=None, rule=None, branch=None,
                continuation_model=None, epsilon=0., exploration_seed=0, keep='none', timeout=2400):
    """Run (or reuse) one episode; return a compact result dict (also saved as result.json)."""
    folder = Path(folder)
    done = folder / 'result.json'
    if done.exists():
        return read_json(done)
    throttle()
    if folder.exists():
        shutil.rmtree(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    args = [PYTHON, str(HERE / 'episode_v2.py'), str(NS3_ROOT), '--output', str(folder), '--seed', str(seed),
            '--policy', policy, '--epsilon', str(epsilon), '--exploration-seed', str(exploration_seed),
            '--timeout', str(timeout - 60)]
    if model is not None:
        args += ['--model', str(model)]
    for name, value in condition.items():
        if name != 'name':
            args += ['--' + name.replace('_', '-'), str(value)]
    config = {**CONTROL, **(rule or {})}
    for name in ['budget', 'cooldown_us', 'min_remaining_bytes', 'rule_threshold_ms', 'legacy_gain_fraction', 'candidate_limit']:
        if name in config:
            args += ['--' + name.replace('_', '-'), str(config[name])]
    if policy == 'prolet':
        args += ['--prolet-gap-us', '4']
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    env.pop('V2_SCRIPT', None)
    script_path = None
    if branch is not None or continuation_model is not None:
        script_path = folder.with_name(folder.name + '.script.json')
        script_path.write_text(json.dumps(dict(branch=branch or {},
                                               continuation_model=str(continuation_model) if continuation_model else None)))
        env['V2_SCRIPT'] = str(script_path)
    started = time.perf_counter()
    log = folder.with_name(folder.name + '.log')
    with log.open('w') as handle:
        proc = subprocess.run(['nice', '-n', '19', *args], stdout=handle, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return _finalize(folder, condition, seed, policy, keep, started, script_path, proc.returncode, log)


def salvage(folder, condition, seed, policy, keep='none'):
    """Build result.json for an existing episode folder whose run was killed after completion."""
    folder = Path(folder)
    return _finalize(folder, condition, seed, policy, keep, time.perf_counter(), None, -9,
                     folder.with_name(folder.name + '.log'))


def _finalize(folder, condition, seed, policy, keep, started, script_path, returncode, log):
    done = folder / 'result.json'
    summary = read_json(folder / 'summary.json') if (folder / 'summary.json').exists() else None
    metrics = summary['policies'].get(policy) if summary else None
    # ProLet's 4 us flowlet machinery makes the packet simulation slow; under the shared-server
    # throttle a few ProLet runs hit the watchdog *after every flow had finished* (the simulator was
    # only idling toward its horizon). Those measurements are complete, so they are kept and flagged.
    late_kill = bool(metrics and metrics.get('status') == 'failed' and '-9' in str(metrics.get('error'))
                     and metrics.get('unfinished') == 0 and metrics.get('completed', 0) > 0)
    if (returncode or (metrics and metrics['status'] == 'failed')) and not late_kill:
        raise RuntimeError(f'episode failed ({returncode}): {folder} -- see {log}')
    result = dict(condition=condition['name'], scenario=condition['scenario'], seed=seed, policy=policy,
                  model_sha256=summary['model_sha256'], trace_sha256=summary['trace_sha256'],
                  binary_sha256=summary['binary_sha256'], wall_s=time.perf_counter() - started,
                  capped_mean_cct_ms=metrics['capped_mean_cct_ms'], mean_cct_ms=metrics['mean_cct_ms'],
                  unfinished_coflows=metrics['unfinished_coflows'], unfinished_flows=metrics['unfinished'],
                  mean_fct_us=metrics['mean_fct_us'], p99_fct_us=metrics['p99_fct_us'],
                  proposals=metrics.get('proposals_submitted'), applied=metrics.get('route_changes_applied', 0),
                  rejections=metrics.get('rejections'), opportunities=metrics.get('opportunities'),
                  pfc_event_records=metrics.get('pfc_event_records'), cnp_total=metrics.get('cnp_total'),
                  decision_wall_mean_ms=metrics.get('decision_wall_mean_ms'),
                  fct_sha256=sha(folder / policy / 'trace_out_fct.txt'), watchdog_after_completion=late_kill,
                  **flow_metrics(folder, policy))
    if script_path is not None:
        forced = folder / policy / 'script_forced.json'
        result['forced'] = read_json(forced) if forced.exists() else []
    # Disk hygiene: keep only what later analysis needs.
    pol = folder / policy
    if keep in ('none', 'decisions'):
        keep_names = {'trace_out_fct.txt', 'coflow_completion.json', 'decisions.jsonl', 'actuations.jsonl',
                      'flow_starts.jsonl', 'controller_config.json', 'script_forced.json'}
        for f in pol.iterdir():
            if f.is_file() and f.name not in keep_names:
                f.unlink()
        (folder / 'matched_trace.txt.json').unlink(missing_ok=True)
        for p in folder.glob('*.py'):
            p.unlink()
        for p in folder.glob('*.inc'):
            p.unlink()
        for p in folder.glob('leaf_spine_*'):
            p.unlink()
        (folder / 'author_adapter.patch').unlink(missing_ok=True)
    dec = pol / 'decisions.jsonl'
    if keep == 'none':
        dec.unlink(missing_ok=True)
    elif dec.exists():
        with dec.open('rb') as src, gzip.open(str(dec) + '.gz', 'wb', compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        dec.unlink()
    write_json(done, result)
    return result


def load_decisions(folder, policy):
    path = Path(folder) / policy / 'decisions.jsonl.gz'
    with gzip.open(path, 'rt') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def menu_decisions(rows):
    """Records with a non-empty menu, i.e. the Controller's `opportunities`, in order."""
    return [r for r in rows if r['candidates']]
