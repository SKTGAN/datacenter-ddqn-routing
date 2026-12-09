"""Per-group completion time on the demo trace: one row per coflow, one dot per policy.

python demo_cct.py --run ECMP=demo/ecmp_x:fecmp --run 规则=demo/rule_x:rich_rule --run CF-Q=demo/cfq_x:rich_ddqn --out f.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'xtick.color': '#666666', 'ytick.color': '#666666'})
COLORS = ['#9c9c9c', '#191919', '#257de0', '#f47230']

p = argparse.ArgumentParser()
p.add_argument('--run', action='append', required=True, help='label=folder:policy')
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
runs = []
for spec in a.run:
    label, rest = spec.split('=', 1)
    folder, policy = rest.rsplit(':', 1)
    g = json.loads((Path(folder) / policy / 'coflow_completion.json').read_text())
    groups = g['groups'] if isinstance(g, dict) and 'groups' in g else g
    runs.append((label, {int(x['group']): float(x['cct_ms']) for x in groups}))
ids = sorted(runs[0][1], key=lambda k: -runs[0][1][k])
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for row, gid in enumerate(ids):
    xs = [r[1][gid] for r in runs]
    ax.plot([min(xs), max(xs)], [row, row], color='#d9d9d9', lw=2, zorder=1)
for k, (label, cct) in enumerate(runs):
    ax.scatter([cct[g] for g in ids], range(len(ids)), s=54, color=COLORS[k], zorder=3, edgecolor='white', lw=1,
               label=f'{label}（平均 {sum(cct.values()) / len(cct):.1f} ms）')
ax.set_yticks(range(len(ids)))
ax.set_yticklabels([f'组{g}' for g in ids])
ax.invert_yaxis()
ax.set_xlabel('任务组完成时间 CCT（ms）')
ax.set_title('同一条流量上，各任务组的完成时间', loc='left', fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='lower right')
fig.tight_layout()
fig.savefig(a.out, dpi=200)
print('saved', a.out)
