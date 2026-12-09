#!/usr/bin/env python3
"""Run two reproducible Mininet baseline scenarios for the RL-SDN project.

This script deliberately does not use Ryu or reinforcement learning. It creates
a two-spine Clos topology and measures the difference between putting two UDP
elephant flows on the same spine path and splitting them across two paths.
Run from WSL as root:
    python3 /mnt/e/计算机网络/rl_sdn_project/baseline_clos.py
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from subprocess import PIPE

from mininet.link import TCLink
from mininet.net import Mininet
from mininet.node import OVSSwitch
from mininet.log import setLogLevel


RESULT_DIR = Path(__file__).resolve().parent / "results"
LINK_BW_MBIT = 10
FLOW_BW_MBIT = 8
FLOW_SECONDS = 8


def build_network() -> Mininet:
    """Build h1/h2--s1--(s3,s4)--s2--h3/h4 with static OpenFlow forwarding."""
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink, build=False, autoSetMacs=True)
    h1 = net.addHost("h1", ip="10.0.0.1/24")
    h2 = net.addHost("h2", ip="10.0.0.2/24")
    h3 = net.addHost("h3", ip="10.0.0.3/24")
    h4 = net.addHost("h4", ip="10.0.0.4/24")

    switches = {
        name: net.addSwitch(name, failMode="secure", protocols="OpenFlow13")
        for name in ("s1", "s2", "s3", "s4")
    }
    link_args = {"bw": LINK_BW_MBIT, "delay": "5ms", "max_queue_size": 100, "use_htb": True}
    net.addLink(h1, switches["s1"], **link_args)  # s1 port 1
    net.addLink(h2, switches["s1"], **link_args)  # s1 port 2
    net.addLink(h3, switches["s2"], **link_args)  # s2 port 1
    net.addLink(h4, switches["s2"], **link_args)  # s2 port 2
    net.addLink(switches["s1"], switches["s3"], **link_args)  # s1/s3 port 3/1
    net.addLink(switches["s1"], switches["s4"], **link_args)  # s1/s4 port 4/1
    net.addLink(switches["s2"], switches["s3"], **link_args)  # s2/s3 port 3/2
    net.addLink(switches["s2"], switches["s4"], **link_args)  # s2/s4 port 4/2
    net.build()
    net.start()
    return net


def add_flow(switch, flow: str) -> None:
    switch.cmd(f"ovs-ofctl -O OpenFlow13 add-flow {switch.name} '{flow}'")


def install_ip_path(net: Mininet, source: str, destination: str, forward, reverse) -> None:
    """Install a unidirectional IP route plus its reverse route from port maps."""
    src = net.get(source)
    dst = net.get(destination)
    src.setARP(dst.IP(), dst.MAC())
    dst.setARP(src.IP(), src.MAC())
    for switch_name, output_port in forward:
        add_flow(
            net.get(switch_name),
            f"priority=100,ip,nw_src={src.IP()},nw_dst={dst.IP()},actions=output:{output_port}",
        )
    for switch_name, output_port in reverse:
        add_flow(
            net.get(switch_name),
            f"priority=100,ip,nw_src={dst.IP()},nw_dst={src.IP()},actions=output:{output_port}",
        )


PATH_A_H1_H3 = ([('s1', 3), ('s3', 2), ('s2', 1)], [('s2', 3), ('s3', 1), ('s1', 1)])
PATH_A_H2_H4 = ([('s1', 3), ('s3', 2), ('s2', 2)], [('s2', 3), ('s3', 1), ('s1', 2)])
PATH_B_H2_H4 = ([('s1', 4), ('s4', 2), ('s2', 2)], [('s2', 4), ('s4', 1), ('s1', 2)])


def configure_scenario(net: Mininet, scenario: str) -> None:
    for switch in (net.get("s1"), net.get("s2"), net.get("s3"), net.get("s4")):
        switch.cmd(f"ovs-ofctl -O OpenFlow13 del-flows {switch.name}")

    install_ip_path(net, "h1", "h3", *PATH_A_H1_H3)
    if scenario == "shared_path":
        install_ip_path(net, "h2", "h4", *PATH_A_H2_H4)
    elif scenario == "split_path":
        install_ip_path(net, "h2", "h4", *PATH_B_H2_H4)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def parse_iperf(payload: str) -> dict:
    report = json.loads(payload)
    received = report["end"].get("sum_received", report["end"].get("sum", {}))
    return {
        "goodput_mbit_s": round(received.get("bits_per_second", 0.0) / 1_000_000, 3),
        "loss_percent": round(received.get("lost_percent", 0.0), 3),
        "jitter_ms": round(received.get("jitter_ms", 0.0), 3),
        "bytes_received": int(received.get("bytes", 0)),
    }


def parse_ping(payload: str) -> float | None:
    match = re.search(r"= [0-9.]+/([0-9.]+)/[0-9.]+/[0-9.]+ ms", payload)
    return round(float(match.group(1)), 3) if match else None


def run_measurement(net: Mininet, scenario: str) -> dict:
    configure_scenario(net, scenario)
    h1, h2, h3, h4 = (net.get(name) for name in ("h1", "h2", "h3", "h4"))
    connectivity = {
        "h1_h3": "0% packet loss" in h1.cmd(f"ping -c 2 -W 1 {h3.IP()}"),
        "h2_h4": "0% packet loss" in h2.cmd(f"ping -c 2 -W 1 {h4.IP()}"),
    }
    if not all(connectivity.values()):
        raise RuntimeError(f"Static-flow connectivity failed: {connectivity}")

    servers = [
        h3.popen(["iperf3", "-s", "-1", "-p", "5201", "-J"], stdout=PIPE, stderr=PIPE, text=True),
        h4.popen(["iperf3", "-s", "-1", "-p", "5202", "-J"], stdout=PIPE, stderr=PIPE, text=True),
    ]
    time.sleep(0.5)
    clients = [
        h1.popen(
            ["iperf3", "-c", h3.IP(), "-u", "-b", f"{FLOW_BW_MBIT}M", "-t", str(FLOW_SECONDS), "-p", "5201", "-J"],
            stdout=PIPE,
            stderr=PIPE,
            text=True,
        ),
        h2.popen(
            ["iperf3", "-c", h4.IP(), "-u", "-b", f"{FLOW_BW_MBIT}M", "-t", str(FLOW_SECONDS), "-p", "5202", "-J"],
            stdout=PIPE,
            stderr=PIPE,
            text=True,
        ),
    ]
    pings = [
        h1.popen(["ping", "-i", "0.25", "-c", "28", h3.IP()], stdout=PIPE, stderr=PIPE, text=True),
        h2.popen(["ping", "-i", "0.25", "-c", "28", h4.IP()], stdout=PIPE, stderr=PIPE, text=True),
    ]

    client_outputs = [client.communicate(timeout=FLOW_SECONDS + 12)[0] for client in clients]
    for server in servers:
        server.communicate(timeout=5)
    ping_outputs = [ping.communicate(timeout=5)[0] for ping in pings]

    flow_1 = parse_iperf(client_outputs[0])
    flow_2 = parse_iperf(client_outputs[1])
    flow_1["ping_avg_ms"] = parse_ping(ping_outputs[0])
    flow_2["ping_avg_ms"] = parse_ping(ping_outputs[1])
    return {
        "scenario": scenario,
        "link_bw_mbit_s": LINK_BW_MBIT,
        "requested_flow_bw_mbit_s": FLOW_BW_MBIT,
        "flow_seconds": FLOW_SECONDS,
        "connectivity": connectivity,
        "h1_to_h3": flow_1,
        "h2_to_h4": flow_2,
        "aggregate_goodput_mbit_s": round(flow_1["goodput_mbit_s"] + flow_2["goodput_mbit_s"], 3),
    }


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    net = build_network()
    try:
        results = [run_measurement(net, scenario) for scenario in ("shared_path", "split_path")]
    finally:
        net.stop()

    json_path = RESULT_DIR / "baseline_summary.json"
    csv_path = RESULT_DIR / "baseline_summary.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "flow",
                "goodput_mbit_s",
                "loss_percent",
                "jitter_ms",
                "ping_avg_ms",
                "bytes_received",
            ],
        )
        writer.writeheader()
        for result in results:
            for flow_name in ("h1_to_h3", "h2_to_h4"):
                writer.writerow({"scenario": result["scenario"], "flow": flow_name, **result[flow_name]})
    print(json.dumps(results, indent=2))
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    setLogLevel("warning")
    main()
