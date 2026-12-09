"""Small deterministic check for real elapsed-time credit assignment."""
import json
import math
from pathlib import Path
import tempfile

from coflow_joint_v2 import Learner
from ns3_finetune import collect_episode


def main():
    learner = Learner(7, 'history_no_prior')
    features = [float(i)/24 for i in range(24)]
    keep = features.copy()
    keep[10] = 1.
    menu = [dict(action=[1,2], features=features, q=0.), dict(action=None, features=keep, q=0.)]
    rows = [dict(time_ns=2_001_000_000, active_groups=2, candidates=menu, choice=[1,2]),
            dict(time_ns=2_002_000_000, active_groups=2, candidates=[], choice=None),
            dict(time_ns=2_003_000_000, active_groups=1, candidates=menu, choice=None),
            dict(time_ns=2_004_000_000, active_groups=1, candidates=[], choice=None),
            dict(time_ns=2_099_000_000, active_groups=0, candidates=[], choice=None)]
    measured = dict(simulation_horizon_ms=100, policies=dict(joint_ddqn=dict(
        unfinished=0, last_completion_ns=2_004_500_000, p95_cct_ms=4.5, mean_cct_ms=4.5,
        unfinished_coflows=0, route_changes_applied=1, proposals_submitted=1)))
    with tempfile.TemporaryDirectory(prefix='ns3-transition-check-') as root:
        folder = Path(root)
        (folder/'joint_ddqn').mkdir()
        (folder/'joint_ddqn/decisions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        evidence = collect_episode(folder, measured, learner)
    first, last = learner.replay
    expected_first = -.012-.004-.004*.995
    terminal = -.3*math.log1p(.45)
    expected_last = -.002-.001*.995 + terminal*.995**1.5
    assert abs(first[1]-expected_first) < 1e-12
    assert abs(first[3]-.995**2) < 1e-12
    assert abs(last[1]-expected_last) < 1e-12
    assert last[2] == [] and last[3] == 0.
    assert first[0] == features and last[0] == keep
    assert first[2] == [features, keep]
    assert evidence['terminal_ns'] == 2_004_500_000
    assert evidence['unique_new_transitions'] == 2
    assert evidence['holds'] == evidence['requests'] == 1
    print(json.dumps(dict(passed=True, first_reward=first[1], terminal_reward=last[1],
        bootstrap_discount=first[3], idle_time_excluded_ms=94.5,
        checks=['pending costs assigned to preceding decision','actual completion clips terminal',
                'fractional final interval','DDQN next menu','terminal bootstrap zero'])))


if __name__ == '__main__':
    main()
