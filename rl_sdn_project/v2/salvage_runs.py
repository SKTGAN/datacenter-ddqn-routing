"""Salvage episodes killed by the watchdog after every flow had completed (see v2lib._finalize)."""
import sys
from pathlib import Path

from evaluate import SPLITS
from v2lib import salvage

for f in map(Path, sys.argv[1:]):
    split, policy = f.parts[-3], f.parts[-2]
    seed = int(f.name.rsplit('_s', 1)[1])
    seeds, cases = SPLITS[split]
    cond = cases[list(seeds).index(seed) % len(cases)]
    assert cond['name'] == f.name.rsplit('_s', 1)[0], (cond['name'], f.name)
    pol = {'ecmp': 'fecmp', 'prolet': 'prolet'}.get(policy, policy)
    r = salvage(f, cond, seed, pol)
    print(f, f"{r['capped_mean_cct_ms']:.3f}", 'late_kill' if r['watchdog_after_completion'] else '')
