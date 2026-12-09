#!/usr/bin/env python3
"""Mininet new-flow routing with a rule or trained masked DDQN, without Ryu.

The script keeps an 8 Mbit/s elephant flow on path A, samples OVS port
statistics on the two outgoing spine ports of s1, then assigns a newly arrived
elephant flow using the chosen policy and installs its OpenFlow rules.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from subprocess import PIPE

from baseline_clos import (
    FLOW_BW_MBIT,
    FLOW_SECONDS,
    LINK_BW_MBIT,
    PATH_A_H1_H3,
    PATH_A_H2_H4,
    PATH_B_H2_H4,
    RESULT_DIR,
    build_network,
    install_ip_path,
    parse_iperf,
)
from mininet.log import setLogLevel
from ddqn_loop import A, B, Network, legal, state
from random import Random


def tx_bytes(switch, port: int) -> int:
    """Read transmit bytes for one OVS switch port."""
    text = switch.cmd(f"ovs-ofctl -O OpenFlow13 dump-ports {switch.name} {port}")
    match = re.search(r"tx pkts=\d+, bytes=(\d+)", text)
    if not match:
        raise RuntimeError(f"Unable to parse port statistics for {switch.name}:{port}: {text}")
    return int(match.group(1))


def measure_rates(switch, ports, interval_s: float = 1.0):
    start = [tx_bytes(switch, port) for port in ports]
    start_time = time.monotonic()
    time.sleep(interval_s)
    end = [tx_bytes(switch, port) for port in ports]
    elapsed = time.monotonic() - start_time
    if any(b < a for a, b in zip(start, end)):
        raise RuntimeError('OVS port counters reset while sampling')
    return [(b - a) * 8 / elapsed / 1_000_000 for a, b in zip(start, end)]


def load_policy(checkpoint):
    model = json.loads(checkpoint.read_text(encoding='utf-8'))['models']['Masked-DDQN+Switch']
    network = Network(Random(0))
    for key, height, width in [('hidden', 16, 9), ('output', 3, 17)]:
        matrix = model[key]
        if len(matrix) != height or any(len(row) != width or not all(map(math.isfinite, row)) for row in matrix):
            raise ValueError(f'Invalid DDQN checkpoint matrix: {key}')
        setattr(network, key, matrix)
    return network


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=['rule', 'ddqn'], default='rule')
    parser.add_argument('--checkpoint', type=Path, default=RESULT_DIR / 'ddqn_loop.json')
    parser.add_argument('--fail-idle-path', action='store_true', help='disable the s1–s4 link (path B) before admission')
    args = parser.parse_args()
    policy = load_policy(args.checkpoint) if args.policy == 'ddqn' else None
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    net = build_network()
    try:
        for name in ("s1", "s2", "s3", "s4"):
            net.get(name).cmd(f"ovs-ofctl -O OpenFlow13 del-flows {name}")

        # Background elephant flow: h1 -> h3 is pinned to spine path A.
        install_ip_path(net, "h1", "h3", *PATH_A_H1_H3)
        h1, h2, h3, h4, s1 = (net.get(name) for name in ("h1", "h2", "h3", "h4", "s1"))
        background_server = h3.popen(["iperf3", "-s", "-1", "-p", "5201", "-J"], stdout=PIPE, stderr=PIPE, text=True)
        time.sleep(0.5)
        if args.fail_idle_path:
            net.configLinkStatus('s1', 's4', 'down')
        background_client = h1.popen(
            ["iperf3", "-c", h3.IP(), "-u", "-b", f"{FLOW_BW_MBIT}M", "-t", "15", "-p", "5201", "-J"],
            stdout=PIPE,
            stderr=PIPE,
            text=True,
        )

        # Sample before starting the controlled flow, so its traffic is not counted twice.
        time.sleep(1.0)
        ports, caps = [], []
        for spine in ('s3', 's4'):
            upstream, peer = s1.connectionsTo(net.get(spine))[0]
            downstream, edge = net.get(spine).connectionsTo(net.get('s2'))[0]
            ports.append(s1.ports[upstream])
            caps.append(LINK_BW_MBIT if all(i.isUp() for i in (upstream, peer, downstream, edge)) else 0)
        previous = measure_rates(s1, ports)
        current = measure_rates(s1, ports)
        path_a_rate, path_b_rate = current
        valid = legal(None, caps)
        if not valid:
            raise RuntimeError('No live path for admission')
        features = state([(previous, caps), (current, caps)], 1, None)
        q_values = policy.forward(features)[2] if policy else None
        action = max(valid, key=q_values.__getitem__) if policy else min(valid, key=lambda a: current[a - 1] / caps[a - 1])
        selected_path = 'A' if action == A else 'B'

        if selected_path == "A":
            install_ip_path(net, "h2", "h4", *PATH_A_H2_H4)
        else:
            install_ip_path(net, "h2", "h4", *PATH_B_H2_H4)

        new_server = h4.popen(["iperf3", "-s", "-1", "-p", "5202", "-J"], stdout=PIPE, stderr=PIPE, text=True)
        time.sleep(0.5)
        new_client = h2.popen(
            ["iperf3", "-c", h4.IP(), "-u", "-b", f"{FLOW_BW_MBIT}M", "-t", str(FLOW_SECONDS), "-p", "5202", "-J"],
            stdout=PIPE,
            stderr=PIPE,
            text=True,
        )
        new_output, new_error = new_client.communicate(timeout=FLOW_SECONDS + 12)
        background_output, background_error = background_client.communicate(timeout=12)
        new_server.communicate(timeout=5)
        background_server.communicate(timeout=5)
        if new_error.strip() or background_error.strip():
            raise RuntimeError(f"iperf3 stderr: new={new_error}; background={background_error}")

        result = {
            "controller": "masked_ddqn" if policy else "least_utilization_rule",
            "background_flow": "h1_to_h3_path_A",
            "new_flow": "h2_to_h4",
            "observed_path_rate_mbit_s": {"A": path_a_rate, "B": path_b_rate},
            "selected_path": selected_path,
            "decision": {
                "previous_path_rate_mbit_s": dict(zip(('A', 'B'), previous)),
                "capacity_mbit_s": dict(zip(('A', 'B'), caps)),
                "valid_paths": [name for a, name in ((A, 'A'), (B, 'B')) if a in valid],
                "features": features,
                "q_values": dict(zip(('keep', 'A', 'B'), q_values)) if policy else None,
                "checkpoint": args.checkpoint.name if policy else None,
            },
            "background_result": parse_iperf(background_output),
            "new_flow_result": parse_iperf(new_output),
            "note": "One admission decision before traffic starts; no active-flow rerouting or online training.",
        }
    finally:
        net.stop()

    stem = 'mininet_ddqn' if policy else 'mininet_rule'
    output = RESULT_DIR / f"{stem}{'_path_b_down' if args.fail_idle_path else ''}.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    setLogLevel("warning")
    main()
