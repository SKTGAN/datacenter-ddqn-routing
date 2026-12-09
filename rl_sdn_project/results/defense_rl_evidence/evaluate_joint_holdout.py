"""Evaluate frozen 180-episode joint agents on a prespecified fresh trace set."""

import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import mean

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from coflow_joint import SCENARIOS, agent_for, simulate
from paired_analysis import compare


def main():
    output_dir = Path(__file__).resolve().parent
    checkpoint = output_dir / "joint_train180.json"
    output = output_dir / "joint_train180_holdout.json"
    summary_output = output_dir / "joint_train180_holdout_summary.json"
    if output.exists() or summary_output.exists():
        raise FileExistsError("Holdout output exists; this evaluation runs once.")

    test_seeds = set(range(5000, 5020))
    for previous_path in (PROJECT / "results").rglob("*.json"):
        try:
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        rows = previous.get("runs", []) if isinstance(previous, dict) else []
        overlap = test_seeds & {
            row.get("seed") for row in rows if isinstance(row, dict)
        }
        if overlap:
            raise ValueError(f"Requested test seeds already occur in {previous_path}: {overlap}")

    checksum_before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    stored = json.loads(checkpoint.read_text(encoding="utf-8"))
    agents = {}
    for seed in (7, 13, 29):
        agent = agent_for(seed)
        weights = stored["models"][str(seed)]
        agent.online.w = [row[:] for row in weights["hidden"]]
        agent.online.v = weights["output"][:]
        agent.target.copy_from(agent.online)
        agents[seed] = agent

    start = time.perf_counter()
    rows = []
    policies = [
        ("admission_only", None, None),
        ("coflow_rule", None, None),
        *(("joint_ddqn", seed, agent) for seed, agent in agents.items()),
    ]
    for delay in (2, 6):
        for scenario in SCENARIOS:
            for seed in sorted(test_seeds):
                for policy, model_seed, agent in policies:
                    metrics = simulate(
                        seed, scenario, delay, 24, policy, agent, epsilon=None
                    )
                    if metrics["voluntary_moves"] > 24:
                        raise AssertionError("Action budget exceeded")
                    rows.append({
                        "seed": seed,
                        "training_seed": model_seed,
                        "scenario": f"{scenario}_{delay * 10}ms",
                        "policy": policy,
                        **metrics,
                    })
            print(f"Completed {scenario}_{delay * 10}ms", flush=True)

    assert all(agent.updates == 0 and not agent.replay for agent in agents.values())
    assert checksum_before == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    result = {
        "scope": "Single evaluation of frozen 180-episode checkpoints on fresh seeds 5000-5019. No tuning or model selection after this evaluation.",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checksum_before,
        "training_episodes": 180,
        "training_seeds": [7, 13, 29],
        "test_seeds": sorted(test_seeds),
        "voluntary_budget": 24,
        "elapsed_seconds": time.perf_counter() - start,
        "online_learning_updates_during_evaluation": 0,
        "runs": rows,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    metric_names = [
        "p95_cct_ms", "p95_short_fct_ms", "voluntary_moves",
        "unfinished_coflows", "unfinished_flows", "fault_repairs",
    ]
    summaries = []
    for scenario in sorted({row["scenario"] for row in rows}):
        item = {"scenario": scenario, "policies": {}}
        for policy in ("admission_only", "coflow_rule", "joint_ddqn"):
            selected = [row for row in rows if row["scenario"] == scenario and row["policy"] == policy]
            item["policies"][policy] = {
                metric: mean(row[metric] for row in selected) for metric in metric_names
            }
        item["ddqn_by_training_seed"] = {}
        for model_seed in agents:
            selected = [row for row in rows if row["scenario"] == scenario
                        and row["policy"] == "joint_ddqn"
                        and row["training_seed"] == model_seed]
            item["ddqn_by_training_seed"][str(model_seed)] = {
                metric: mean(row[metric] for row in selected) for metric in metric_names
            }
        summaries.append(item)
    summary = {
        "scope": result["scope"],
        "checkpoint_sha256": checksum_before,
        "elapsed_seconds": result["elapsed_seconds"],
        "summary": summaries,
        "paired_vs_rule": compare(rows, "coflow_rule", "joint_ddqn", metric_names),
        "paired_vs_admission": compare(rows, "admission_only", "joint_ddqn", metric_names),
        "interval_scope": "Bootstrap over 20 paired traffic traces after averaging the three frozen training seeds. Does not estimate independent retraining variability.",
    }
    summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} runs in {result['elapsed_seconds']:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
