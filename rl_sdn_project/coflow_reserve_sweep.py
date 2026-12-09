"""Paired simulator check of a one-move recovery reserve and idle fallback."""
import argparse
import json
from pathlib import Path

from coflow_joint import SCENARIOS, simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=4100)
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--factorial', action='store_true', help='compare group vs flow scoring with and without reserve')
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'coflow_reserve_sweep.json')
    a = p.parse_args()
    if a.count < 1:
        p.error('count must be positive')
    rows = []
    for delay in (2, 6):
        for scene in SCENARIOS:
            for seed in range(a.seed, a.seed + a.count):
                cases = ([('group', 'coflow_rule', 0, 0), ('group_reserve', 'coflow_rule', 1, 0),
                          ('flow', 'flow_rule', 0, 0), ('flow_reserve', 'flow_rule', 1, 0)] if a.factorial else
                         [('unreserved', 'coflow_rule', 0, 0), ('recovery', 'coflow_rule', 1, 0),
                          ('recovery_or_1s', 'coflow_rule', 1, 100)])
                for name, scoring, reserve, timeout in cases:
                    stats = simulate(seed, scene, delay, 2, scoring, reserve=reserve, release_after=timeout)
                    ticks = stats['move_ticks']
                    assert len(ticks) <= 2
                    if len(ticks) == 2 and reserve:
                        # The mixed workload's first recovery is tick 54; other cases have no hard failure.
                        allowed = min(54 if scene == 'mixed' else float('inf'), timeout or float('inf'))
                        assert ticks[1] >= allowed
                    rows.append(dict(seed=seed, scenario=f'{scene}_{delay*10}ms', policy=name, **stats))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({'voluntary_budget': 2, 'runs': rows}, indent=2)+'\n', encoding='utf-8')
    print(f'Wrote {len(rows)} runs: {a.output}')


if __name__ == '__main__':
    main()
