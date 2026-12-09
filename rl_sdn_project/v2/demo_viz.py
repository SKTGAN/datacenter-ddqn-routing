"""Side-by-side replay of real ns-3 episodes (same trace, different controllers).

Inputs are episode folders run with keep='all' (raw_observations.jsonl.gz present).
Draws, every 1 ms telemetry sample: the 8-leaf/8-spine fabric with link utilisation,
every active grouped elephant flow on its current path (colour = task group), route
changes as they are applied, and per-group progress bars with completion times.
Outputs an animated GIF plus key-frame PNGs.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
from matplotlib.animation import FuncAnimation, PillowWriter

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
GROUP_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647',
                '#1757ac', '#e24d8b', '#0aac23', '#9887ef']
LEAF_Y, SPINE_Y = 0., 1.


def load_episode(folder, policy):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())['flows']
    coflow = {r['fid']: r['coflow'] for r in manifest}
    size = {r['fid']: r['bytes'] for r in manifest}
    frames = []
    prev = {}
    with gzip.open(folder / policy / 'raw_observations.jsonl.gz', 'rt') as f:
        for line in f:
            o = json.loads(line)
            util = {}
            cur = {}
            for fl in o['flows']:
                for p in fl['paths']:
                    for side in ('upstream', 'downstream'):
                        d = p.get(side)
                        if d:
                            cur[(d['node'], d['port'])] = (d['tx_dequeued_bytes'], d['node'], d['peer'], d['queue_bytes'])
            for k, (b, node, peer, q) in cur.items():
                if k in prev:
                    util[(node, peer)] = max(util.get((node, peer), 0), min(1.2, (b - prev[k]) * 8 / 1e-3 / 100e9))
            prev.update({k: v[0] for k, v in cur.items()})  # scalar cumulative bytes per (node, port)
            flows = [dict(fid=fl['fid'], g=coflow.get(fl['fid']), src=fl['src_leaf'] - 128, dst=fl['dst_leaf'] - 128,
                          spine=next((p['spine'] - 136 for p in fl['paths'] if p['port'] == fl['port']), None),
                          left=max(0, fl['size'] - fl['acked'])) for fl in o['flows']]
            frames.append(dict(t=(o['sample_time_ns'] - 2_000_000_000) / 1e6, util=util, flows=flows))
    moves = [json.loads(l) for l in (folder / policy / 'actuations.jsonl').read_text().splitlines() if l.strip()]
    moves = [dict(t=(m['time_ns'] - 2_000_000_000) / 1e6, fid=m['fid']) for m in moves if m['applied']]
    groups = json.loads((folder / policy / 'coflow_completion.json').read_text())
    gsize = defaultdict(int)
    for fid, g in coflow.items():
        if g is not None:
            gsize[g] += size[fid]
    starts = {}
    for l in (folder / policy / 'flow_starts.jsonl').read_text().splitlines():
        r = json.loads(l)
        starts[r['fid']] = (r['time_ns'] - 2_000_000_000) / 1e6
    done = {}
    for g in groups:
        if g['completed']:
            done[g['group']] = min(starts[m] for m in g['members']) + g['cct_ms']
    cct = [g['cct_ms'] for g in groups if g['completed']]
    return dict(frames=frames, moves=moves, gsize=gsize, done=done, members={g['group']: g['members'] for g in groups},
                mean_cct=sum(cct) / len(cct), size=size, coflow=coflow, starts=starts)


def pos(kind, i):
    return (i, LEAF_Y if kind == 'leaf' else SPINE_Y)


def draw(ax, bar, ep, t, title):
    ax.clear()
    bar.clear()
    fr = min(ep['frames'], key=lambda f: abs(f['t'] - t))
    # Fabric links by the number of active large flows sharing them (max of the up/down direction):
    # 1 flow gray, 2 flows orange, >=3 flows red -> hash collisions are visible at a glance.
    up, down = defaultdict(int), defaultdict(int)
    live = [f for f in fr['flows'] if f['spine'] is not None and f['left'] > 2e6]
    for f in live:
        up[(f['src'], f['spine'])] += 1
        down[(f['dst'], f['spine'])] += 1
    for leaf in range(8):
        for spine in range(8):
            ax.plot([leaf, spine], [LEAF_Y, SPINE_Y], color='#ececec', lw=.6, zorder=1)
    for leaf in range(8):
        for spine in range(8):
            n = max(up.get((leaf, spine), 0), down.get((leaf, spine), 0))
            if n:
                c = '#9c9c9c' if n == 1 else ('#f47230' if n == 2 else '#ec4647')
                ax.plot([leaf, spine], [LEAF_Y, SPINE_Y], color=c, lw=1.2 + 1.4 * (min(n, 4) - 1), zorder=2 + min(n, 4),
                        solid_capstyle='round')
    recent = [f for f in live if any(m['fid'] == f['fid'] and t - 3 <= m['t'] <= t for m in ep['moves'])]
    for f in recent:
        ax.plot([f['src'], f['spine'], f['dst']], [LEAF_Y, SPINE_Y, LEAF_Y], color='#257de0', lw=2.6, zorder=8,
                ls=(0, (3, 2)))
        ax.scatter([f['spine']], [SPINE_Y], s=520, facecolor='none', edgecolor='#257de0', lw=2.2, zorder=9)
    hot = sum(1 for k in set(up) | set(down) if max(up.get(k, 0), down.get(k, 0)) >= 2)
    worst = max(list(up.values()) + list(down.values()) + [0])
    ndone = sum(1 for g, tt in ep['done'].items() if tt <= t)
    ax.text(3.5, -.23, f'活跃大流 {len(live)} · 拥挤链路 {hot} 条 · 最挤 {worst} 条/链路 · 完成组 {ndone}/{len(ep["gsize"])}',
            fontsize=8, color='#191919', ha='center')
    for i in range(8):
        ax.scatter(*pos('spine', i), s=260, marker='s', color='#191919', zorder=5)
        ax.scatter(*pos('leaf', i), s=260, marker='o', color='#191919', zorder=5)
        ax.text(i, SPINE_Y + .09, f'S{i}', ha='center', fontsize=8, color='#666666')
        ax.text(i, LEAF_Y - .13, f'L{i}', ha='center', fontsize=8, color='#666666')
    nmoves = sum(m['t'] <= t for m in ep['moves'])
    ax.set_title(f'{title}\nt = {t:5.1f} ms   已执行改路 {nmoves} 次', fontsize=10, loc='left')
    ax.set_xlim(-.6, 7.6)
    ax.set_ylim(-.25, 1.22)
    ax.axis('off')
    # group progress
    left = defaultdict(int)
    for f in fr['flows']:
        if f['g'] is not None:
            left[f['g']] += f['left']
    gs = sorted(ep['gsize'])
    for row, g in enumerate(gs):
        started = any(ep['starts'].get(m, 1e9) <= t for m in ep['members'][g])
        finished = g in ep['done'] and ep['done'][g] <= t
        prog = 1. if finished else (0. if not started else 1 - left.get(g, ep['gsize'][g]) / ep['gsize'][g])
        prog = max(0., min(1., prog))
        c = GROUP_COLORS[g % len(GROUP_COLORS)]
        bar.barh(row, 1, color='#efefef', height=.62)
        bar.barh(row, prog, color=c, height=.62)
        if finished:
            bar.text(1.02, row, f'{ep["done"][g]:.1f} ms', va='center', fontsize=7, color='#191919')
    bar.set_yticks(range(len(gs)))
    bar.set_yticklabels([f'组{g}' for g in gs], fontsize=7)
    bar.set_xlim(0, 1.32)
    bar.invert_yaxis()
    bar.set_xticks([])
    for s in bar.spines.values():
        s.set_visible(False)
    bar.set_title('任务组进度（完成时刻）', fontsize=8, loc='left')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--left', required=True)
    p.add_argument('--left-policy', required=True)
    p.add_argument('--left-title', required=True)
    p.add_argument('--right', required=True)
    p.add_argument('--right-policy', required=True)
    p.add_argument('--right-title', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fps', type=int, default=8)
    p.add_argument('--keyframes', default='5,15,30,45')
    a = p.parse_args()
    L = load_episode(a.left, a.left_policy)
    R = load_episode(a.right, a.right_policy)
    tmax = max(max(L['done'].values()), max(R['done'].values())) + 2
    fig = plt.figure(figsize=(12, 5.2), dpi=72)
    gsp = fig.add_gridspec(1, 4, width_ratios=[3, 1.1, 3, 1.1], wspace=.12)
    axes = [fig.add_subplot(gsp[i]) for i in range(4)]
    lt = f'{a.left_title}（平均 CCT {L["mean_cct"]:.2f} ms）'
    rt = f'{a.right_title}（平均 CCT {R["mean_cct"]:.2f} ms）'
    times = [float(i) for i in range(int(tmax) + 1)]

    def update(t):
        draw(axes[0], axes[1], L, t, lt)
        draw(axes[2], axes[3], R, t, rt)
    a.out.mkdir(parents=True, exist_ok=True)
    for kt in map(float, a.keyframes.split(',')):
        update(kt)
        fig.savefig(a.out / f'frame_{int(kt):03d}ms.png', bbox_inches='tight', dpi=150)
    anim = FuncAnimation(fig, update, frames=times, interval=1000 / a.fps)
    anim.save(a.out / 'replay.gif', writer=PillowWriter(fps=a.fps))
    print('saved', a.out / 'replay.gif', len(times), 'frames')


if __name__ == '__main__':
    main()
