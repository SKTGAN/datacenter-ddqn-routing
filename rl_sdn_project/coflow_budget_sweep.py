"""Measure how much room for improvement is left by the existing rule."""

import argparse
import json
from pathlib import Path
from statistics import mean

from coflow_active import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=6)
    p.add_argument('--start-seed', type=int, default=2000)
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'coflow_budget_sweep.json')
    args = p.parse_args()
    if args.seeds < 1:
        p.error('--seeds must be positive')
    rows = []
    for scenario in ('transient', 'persistent', 'mixed'):
        for delay in (0, 2, 6):
            for budget in (0, 6, 12, 24):
                for seed in range(args.start_seed, args.start_seed + args.seeds):
                    stats = simulate(seed, scenario, 'forecast_hysteresis', delay=delay, budget=budget)
                    assert stats['voluntary_moves'] <= budget
                    rows.append(dict(seed=seed, scenario=scenario, delay=delay, budget=budget, **stats))
    summary = []
    for scenario, delay, budget in dict.fromkeys((r['scenario'], r['delay'], r['budget']) for r in rows):
        subset = [r for r in rows if (r['scenario'], r['delay'], r['budget']) == (scenario, delay, budget)]
        summary.append({'scenario': scenario, 'delay': delay, 'budget': budget, **{
            key: mean(values) if values else None
            for key in ('p95_cct_ms', 'p95_short_fct_ms', 'voluntary_moves', 'unfinished_coflows')
            for values in [[r[key] for r in subset if r[key] is not None]]}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'runs': rows, 'summary': summary}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
