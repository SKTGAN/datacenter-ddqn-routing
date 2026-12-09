"""Compare online path selection during load shifts and outages in Mininet."""

import argparse
import json
import re
import time
from pathlib import Path
from subprocess import PIPE, run

from mininet.log import setLogLevel
from baseline_clos import LINK_BW_MBIT, RESULT_DIR, build_network, parse_iperf
from ddqn_loop import KEEP, legal, state
from least_utilization_demo import load_policy


def ofctl(*args):
    return run(['ovs-ofctl', '-O', 'OpenFlow13', *args], check=True,
               text=True, capture_output=True).stdout


class Route:
    def __init__(self, net, source, destination, edge_port):
        src, dst = net.get(source), net.get(destination)
        src.setARP(dst.IP(), dst.MAC())
        dst.setARP(src.IP(), src.MAC())
        self.matches = [f'priority=100,ip,nw_src={a.IP()},nw_dst={b.IP()}'
                        for a, b in ((src, dst), (dst, src))]
        # Both alternatives are ready before either ingress starts forwarding.
        for i, match in enumerate(self.matches):
            ofctl('add-flow', ('s2', 's1')[i], f'{match},actions=output:{edge_port}')
            for spine in ('s3', 's4'):
                ofctl('add-flow', spine, f'{match},actions=output:{2 - i}')
        self.path = None

    def select(self, path):
        if path == self.path:
            return 0
        for bridge, match in zip(('s1', 's2'), self.matches):
            flow = f'{match},actions=output:{3 + path}'
            if self.path is None:
                ofctl('add-flow', bridge, flow)
            else:
                ofctl('--strict', 'mod-flows', bridge, flow)
            table = ofctl('dump-flows', bridge)
            endpoints = match.split(',')[2:]
            if not any(all(token in line for token in endpoints)
                       and line.endswith(f'actions=output:{3 + path}') for line in table.splitlines()):
                raise RuntimeError(f'Ingress rule not verified on {bridge}: {flow}')
        self.path = path
        return 2


def background_bytes():
    # Only h1 sends background traffic into this ingress port; h2 has its own port.
    result = re.search(r'rx pkts=\d+, bytes=(\d+)', ofctl('dump-ports', 's1', '1'))
    if not result:
        raise RuntimeError('Cannot read the background ingress counter')
    return int(result[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=('rule', 'hysteresis', 'ddqn'), default='ddqn')
    parser.add_argument('--checkpoint', type=Path, default=RESULT_DIR / 'ddqn_loop.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model = load_policy(args.checkpoint) if args.policy == 'ddqn' else None
    net = build_network()
    processes = []

    def launch(host, command):
        proc = net.get(host).popen(command, stdout=PIPE, stderr=PIPE, text=True)
        processes.append(proc)
        return proc

    def client(source, dest, port, seconds):
        return launch(source, ['iperf3', '-c', net.get(dest).IP(), '-p', str(port),
                               '-u', '-b', '8M', '-t', str(seconds), '-J'])

    def collect(proc, name):
        output, error = proc.communicate(timeout=15)
        if proc.returncode:
            raise RuntimeError(f'{name} failed: {error or output}')
        return output

    events, decisions = [], []
    try:
        background = Route(net, 'h1', 'h3', 1)
        controlled = Route(net, 'h2', 'h4', 2)
        background.select(0)
        bg_server = launch('h3', ['iperf3', '-s', '-1', '-p', '5201', '-J'])
        new_server = launch('h4', ['iperf3', '-s', '-1', '-p', '5202', '-J'])
        time.sleep(0.4)
        bg_client = client('h1', 'h3', 5201, 29)
        caps = [LINK_BW_MBIT, LINK_BW_MBIT]
        prev = [0.0, 0.0]
        start = time.monotonic()
        schedule = {6: ('down', 1), 10: ('up', 1), 12: ('background', 1),
                    16: ('down', 0), 20: ('up', 0), 21: ('background', 0)}
        for tick in range(24):
            if tick in schedule:
                kind, path = schedule[tick]
                if kind == 'background':
                    background.select(path)
                else:
                    spine = ('s3', 's4')[path]
                    net.configLinkStatus('s1', spine, kind)
                    interfaces = net.get('s1').connectionsTo(net.get(spine))[0]
                    if any(intf.isUp() != (kind == 'up') for intf in interfaces):
                        raise RuntimeError(f'Link did not change state: {spine} {kind}')
                    caps[path] = LINK_BW_MBIT if kind == 'up' else 0
                events.append({'tick': tick, 'elapsed_s': time.monotonic() - start,
                               'event': kind, 'path': 'AB'[path],
                               'controlled_path_before': controlled.path})
            b0 = background_bytes()
            t0 = time.monotonic()
            time.sleep(max(0.05, start + tick + 1 - t0))
            b1 = background_bytes()
            if b1 < b0:
                raise RuntimeError('Background ingress counter reset')
            load = [0.0, 0.0]
            load[background.path] = (b1 - b0) * 8 / (time.monotonic() - t0) / 1e6
            old = controlled.path
            allowed = legal(old, caps)
            if not allowed:
                raise RuntimeError('No live route in the scripted scenario')
            features = state([(prev, caps), (load, caps)], 1, old)
            q = model.forward(features)[2] if model else None
            if q is not None:
                action = max(allowed, key=q.__getitem__)
                target = old if action == KEEP else action - 1
            else:
                target = min((p for p in range(2) if caps[p]), key=lambda p: (load[p] / caps[p], p != old))
                if args.policy == 'hysteresis' and old is not None and caps[old] and load[old] - load[target] < 2.0:
                    target = old
            writes = controlled.select(target)
            decisions.append({'tick': tick, 'elapsed_s': time.monotonic() - start,
                              'load_mbit_s': load, 'capacity_mbit_s': caps[:],
                              'allowed_actions': allowed, 'q_values': q, 'path': 'AB'[target],
                              'switch': old is not None and old != target, 'ingress_writes': writes})
            prev = load
            if tick == 0:
                client_started = time.monotonic() - start
                new_client = client('h2', 'h4', 5202, 24)
        new_result = collect(new_client, 'controlled client')
        server_report = json.loads(collect(new_server, 'controlled server'))
        bg_result = collect(bg_client, 'background client')
        collect(bg_server, 'background server')
        recoveries = []
        for event in events:
            if event['event'] == 'down' and event['controlled_path_before'] == 'AB'.index(event['path']):
                switched = next(d for d in decisions if d['tick'] >= event['tick'] and d['path'] != event['path'])
                recoveries.append({'path': event['path'], 'fault_tick': event['tick'],
                                   'fault_to_rule_verified_s': switched['elapsed_s'] - event['elapsed_s']})
        result = {'policy': args.policy, 'events': events, 'decisions': decisions,
                  'switches': sum(d['switch'] for d in decisions), 'fault_switches': recoveries,
                  'new_flow': parse_iperf(new_result), 'background_flow': parse_iperf(bg_result),
                  'client_start_elapsed_s': client_started,
                  'receiver_intervals': [row['sum'] for row in server_report.get('intervals', [])]}
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()
        net.stop()
    output = args.output or RESULT_DIR / f'mininet_dynamic_{args.policy}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print({k: result[k] for k in ('policy', 'switches', 'fault_switches', 'new_flow')})
    print(f'Saved {output}')


if __name__ == '__main__':
    setLogLevel('warning')
    main()
