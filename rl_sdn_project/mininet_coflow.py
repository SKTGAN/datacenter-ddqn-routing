"""Measure finite TCP coflows under receiver-progress-driven OpenFlow routing."""

import argparse
import json
import random
import socket
import sys
import tempfile
import time
from pathlib import Path


def worker(argv):
    mode, address, port, total, path = argv
    port, total, path = int(port), int(total), Path(path)
    if mode == 'send':
        with socket.create_connection((address, port), timeout=20) as conn:
            block = bytes(65536)
            for offset in range(0, total, len(block)):
                conn.sendall(block[:min(total-offset, len(block))])
        return
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((address, port))
        listener.listen(1)
        path.with_suffix('.ready').touch()
        conn, _ = listener.accept()
        with conn:
            size, next_report = 0, 0.
            while size < total:
                data = conn.recv(min(65536, total-size))
                if not data:
                    break
                size += len(data)
                now = time.monotonic()
                if now >= next_report or size == total:
                    tmp = path.with_suffix('.tmp')
                    tmp.write_text(json.dumps([size, now]), encoding='ascii')
                    tmp.replace(path)
                    next_report = now + .05
            if size != total:
                raise RuntimeError(f'Truncated stream: {size}/{total}')


def main():
    from baseline_clos import RESULT_DIR, build_network
    from dynamic_mininet import ofctl
    from mininet.log import setLogLevel

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', choices=['flow', 'group', 'group_reserve', 'flow_reserve'], required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--repeat', type=int, default=0, help='replication label; does not alter the offered workload')
    p.add_argument('--timeout', type=float, default=22)
    p.add_argument('--interval', type=float, default=.25)
    p.add_argument('--delay', type=float, default=.25)
    p.add_argument('--budget', type=int, default=8)
    p.add_argument('--fault-at', type=float, default=2.)
    p.add_argument('--restore-at', type=float, default=4.5)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    reserve = args.policy.endswith('_reserve')
    if args.timeout <= 5 or args.interval <= 0 or args.delay < 0 or args.budget < 0:
        p.error('timeout > 5; interval > 0; delay and budget >= 0')
    if not 0 < args.fault_at < args.restore_at < args.timeout:
        p.error('require 0 < fault-at < restore-at < timeout')
    rng = random.Random(args.seed)
    # Two foreground coflows across the same rack pair, plus a long background transfer.
    specifications = [('g0', 0., 0, 4), ('g0', 0., 1, 2), ('g0', 0., 0, 3),
                      ('g1', .85, 1, 5), ('g1', .85, 0, 3), ('g1', .85, 1, 2),
                      (None, 0., 1, 8)]
    setLogLevel('warning')
    net = build_network()
    processes, flows, actions, events = [], [], [], []
    available = [True, True]
    observed_failure = observed_recovery = False
    with tempfile.TemporaryDirectory(prefix='coflow-mininet-') as directory:
        def spawn(host, mode, flow):
            proc = host.popen([sys.executable, str(Path(__file__).resolve()), '_worker', mode,
                               flow['destination'].IP(), str(flow['port']), str(flow['bytes']), str(flow['report'])])
            processes.append(proc)
            return proc

        def route(flow, target):
            for bridge, match in zip(('s1', 's2'), flow['matches']):
                entry = f'{match},actions=output:{target+3}'
                if flow['path'] is None:
                    ofctl('add-flow', bridge, entry)
                else:
                    ofctl('--strict', 'mod-flows', bridge, entry)
                if not any(f'cookie=0x{flow["port"]:x},' in line and line.endswith(f'actions=output:{target+3}')
                           for line in ofctl('dump-flows', bridge).splitlines()):
                    raise RuntimeError(f'Could not verify route on {bridge}')
            flow['path'] = target

        try:
            for fid, (group, at, host, mb) in enumerate(specifications):
                src, dst = net.get(f'h{host+1}', f'h{host+3}')
                src.setARP(dst.IP(), dst.MAC())
                dst.setARP(src.IP(), src.MAC())
                port = 7000 + fid
                stem = f'cookie=0x{port:x},priority=100,tcp'
                matches = [f'{stem},nw_src={a.IP()},nw_dst={b.IP()},tp_{side}={port}'
                           for a, b, side in ((src, dst, 'dst'), (dst, src, 'src'))]
                f = dict(fid=fid, group=group, scheduled_s=at, source=src, destination=dst, host=host,
                         bytes=round(mb*rng.uniform(.94, 1.06)*1e6), port=port,
                         report=Path(directory)/f'{fid}.json', matches=matches, path=None,
                         start_s=None, done_s=None, received=0, history=[], last_move=-999.)
                flows.append(f)
                for i, match in enumerate(matches):
                    ofctl('add-flow', ('s2','s1')[i], f'{match},actions=output:{host+1}')
                    for spine in ('s3','s4'):
                        ofctl('add-flow', spine, f'{match},actions=output:{2-i}')
                f['receiver'] = spawn(dst, 'recv', f)
            deadline = time.monotonic()+5
            while not all(f['report'].with_suffix('.ready').exists() for f in flows):
                if time.monotonic() > deadline:
                    raise RuntimeError('Receiver startup timed out')
                time.sleep(.03)
            origin = time.monotonic()
            timeline = iter([(args.fault_at, 1, False), (args.restore_at, 1, True)])
            event = next(timeline, None)
            moves = 0
            while (now := time.monotonic()-origin) < args.timeout:
                while event and now >= event[0]:
                    scheduled, path, up = event
                    spine = ('s3','s4')[path]
                    net.configLinkStatus('s1', spine, 'up' if up else 'down')
                    if any(i.isUp() != up for i in net.get('s1').connectionsTo(net.get(spine))[0]):
                        raise RuntimeError(f'Unexpected link state on {spine}')
                    available[path] = up
                    if not up:
                        observed_failure = True
                    elif observed_failure and all(available):
                        observed_recovery = True
                    events.append(dict(scheduled_s=scheduled, elapsed_s=time.monotonic()-origin, path=path, up=up))
                    event = next(timeline, None)
                for f in flows:
                    if f['report'].exists():
                        count, timestamp = json.loads(f['report'].read_text(encoding='ascii'))
                        if count != f['received']:
                            f['received'] = count
                            f['history'].append((timestamp-origin, count))
                        if count == f['bytes']:
                            f['done_s'] = timestamp-origin
                if all(f['done_s'] is not None for f in flows):
                    break
                active = [f for f in flows if f['start_s'] is not None and f['done_s'] is None]
                def remaining(f):
                    seen = next((n for t,n in reversed(f['history']) if t <= now-args.delay), 0)
                    return max(0, f['bytes']-seen)
                def counts(path, exclude=None):
                    return sum(f['path']==path and f is not exclude for f in active)
                def choose(f):
                    return min((j for j in range(2) if available[j]), key=lambda j: counts(j,f))
                def set_route(f, path, reason):
                    old = f['path']
                    route(f, path)
                    f['last_move'] = now
                    actions.append(dict(elapsed_s=time.monotonic()-origin, fid=f['fid'], group=f['group'],
                                        old=old, new=path, reason=reason, remaining_bytes=remaining(f)))
                for f in active:
                    if not available[f['path']]:
                        set_route(f, choose(f), 'failure')
                for f in flows:
                    if f['start_s'] is None and now >= f['scheduled_s']:
                        set_route(f, choose(f), 'admission')
                        f['start_s'] = time.monotonic()-origin
                        f['sender'] = spawn(f['source'], 'send', f)
                        active.append(f)
                move_limit = (max(0, args.budget-1)
                              if reserve and not observed_recovery else args.budget)
                if moves < move_limit and all(available):
                    def etas(move=None, path=None):
                        allocated = {f['fid']: path if f is move else f['path'] for f in active}
                        links = [list(allocated.values()).count(j) for j in range(2)]
                        return {f['fid']: remaining(f)*8/1e7*max(links[allocated[f['fid']]],
                                sum(o['host']==f['host'] for o in active)) for f in active}
                    before = etas()
                    def group_sum(eta):
                        return sum(max((eta[f['fid']] for f in active if f['group']==group), default=0.)
                                   for group in ('g0','g1'))
                    choices = []
                    for f in active:
                        if f['group'] is None or now-f['last_move'] < .7 or remaining(f) < 500_000:
                            continue
                        target = 1-f['path']
                        after = etas(f, target)
                        gain = before[f['fid']]-after[f['fid']]
                        if args.policy in ('group', 'group_reserve'):
                            gain = group_sum(before)-group_sum(after)+.15*gain
                        if gain > .3:
                            choices.append((gain, -f['fid'], f, target))
                    if choices:
                        gain, _, f, target = max(choices)
                        set_route(f, target, 'voluntary')
                        actions[-1]['predicted_gain_s'] = gain
                        moves += 1
                time.sleep(max(0., args.interval-(time.monotonic()-origin-now)))
            end = time.monotonic()-origin
            # Completion is authoritative at receiver, not the delayed controller view.
            for f in flows:
                if f['report'].exists():
                    f['received'], timestamp = json.loads(f['report'].read_text(encoding='ascii'))
                    if f['received'] == f['bytes']:
                        f['done_s'] = timestamp-origin
            public = [{k:f[k] for k in ('fid','group','scheduled_s','bytes','received','start_s','done_s')} for f in flows]
            groups = {}
            for name in ('g0','g1'):
                members = [f for f in public if f['group']==name]
                start = min((f['start_s'] for f in members if f['start_s'] is not None), default=None)
                done = max(f['done_s'] for f in members) if all(f['done_s'] is not None for f in members) else None
                groups[name] = dict(arrival_s=start, completion_s=done, cct_s=done-start if done is not None else None)
            result = dict(policy=args.policy, seed=args.seed, repeat=args.repeat,
                          telemetry_delay_s=args.delay, budget=args.budget,
                          reserved_moves_until_recovery=int(reserve and args.budget > 0),
                          fault_at_s=args.fault_at, restore_at_s=args.restore_at, decision_interval_s=args.interval,
                          runtime_s=end, deadline_s=args.timeout, unfinished_flows=sum(f['done_s'] is None for f in public),
                          unfinished_coflows=sum(g['cct_s'] is None for g in groups.values()),
                          coflows=groups, flows=public, actions=actions, events=events)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            net.stop()
    out = args.output or RESULT_DIR / f'mininet_coflow_{args.policy}_{args.seed}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(f'{out}: {groups}; voluntary={moves}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        worker(sys.argv[2:])
    else:
        main()
