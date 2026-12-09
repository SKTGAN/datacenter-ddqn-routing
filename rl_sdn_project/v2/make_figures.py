"""Figures for the v2 report / slides (Chinese labels, Noto Sans CJK).

fig_main_gain.png     mean CCT gain vs ECMP with paired 95% CI, test and OOD
fig_condition_heat.png per-condition gain vs ECMP (diverging), test + OOD
fig_noise_vs_adv.png  |A(s,a)| of single decisions vs within-trace return noise (why DDQN fails)
fig_cf_headroom.png   counterfactual audit of the rule's own decisions
fig_budget.png        CF-Q gain vs simulation budget, DDQN reference
"""
import argparse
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
import numpy as np

plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.grid': False})
BLUE, ORANGE, AQUA, GRAY, LIGHT, INK, RED = '#257de0', '#f47230', '#00b894', '#9c9c9c', '#d9d9d9', '#191919', '#ec4647'
NAMES = dict(ecmp='ECMP', prolet='ProLet', legacy_rule='旧版规则', rule='预测规则（教师）', rule_t0p5='预测规则（调参）',
             rule_full='预测规则（全菜单）', bc_only='BC 模仿', ddqn_scratch='DDQN（从零）', ddqn_bc='DDQN（BC 初始化）',
             cfq='CF-Q（本文）', cfq_pi2='CF-Q 第二轮')


def color_of(f):
    if f.startswith('cfq'):
        return BLUE
    if f.startswith('ddqn'):
        return ORANGE
    if f.startswith('rule') or f == 'bc_only':
        return '#666666'
    return GRAY


def fig_main(summary, out):
    splits = [s for s in ('test', 'ood') if s in summary]
    fig, axes = plt.subplots(1, len(splits), figsize=(5.6 * len(splits), 4.2), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, split in zip(axes, splits):
        ms = [(f, r) for f, r in summary[split]['methods'].items() if f != 'ecmp']
        ms.sort(key=lambda x: x[1]['gain_vs_ecmp_ms'])
        y = np.arange(len(ms))
        for i, (f, r) in enumerate(ms):
            g = r['gain_vs_ecmp_ms']
            lo, hi = r['gain_vs_ecmp_ci95']
            c = color_of(f)
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='round')
            ax.scatter([g], [i], s=46, color=c, zorder=3, edgecolor='white', linewidth=1.2)
            ax.text(hi + .15, i, f'{g:+.2f}', va='center', fontsize=8, color=INK)
        ax.axvline(0, color=LIGHT, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([NAMES.get(f, f) for f, _ in ms], fontsize=9)
        ax.set_xlabel('相对 ECMP 的平均 CCT 降低（ms，配对 95% CI）')
        n = summary[split]['n_traces']
        ax.set_title(('同分布测试' if split == 'test' else '分布外测试') + f'（{n} 条配对流量）', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'fig_main_gain.png', dpi=200)
    plt.close(fig)


def fig_heat(summary, out, methods):
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('div', ['#ec4647', '#efefef', '#257de0'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw=dict(wspace=.6))
    for ax, split in zip(axes, ('test', 'ood')):
        if split not in summary:
            ax.axis('off')
            continue
        ms = [m for m in methods if m in summary[split]['methods']]
        conds = list(summary[split]['methods']['ecmp']['per_condition'])
        M = np.array([[summary[split]['methods'][m]['per_condition'][c]['gain_vs_ecmp_pct'] for c in conds] for m in ms])
        lim = 10.  # colour saturates at +-10 %; the printed numbers are exact
        im = ax.imshow(np.clip(M, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
        for i in range(len(ms)):
            for j in range(len(conds)):
                ax.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=7, color=INK)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=35, ha='right', fontsize=7)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels([NAMES.get(m, m) for m in ms], fontsize=8)
        ax.set_title(('同分布测试' if split == 'test' else '分布外测试') + '：各场景相对 ECMP 的 CCT 降低（%）', loc='left', fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=.8, label='%（蓝 = 更快，红 = 更慢；±10% 处饱和）')
    fig.savefig(out / 'fig_condition_heat.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def advantages(cf):
    rule_move_vs_keep, best_alt, all_adv = [], [], []
    for r in cf['records']:
        lab = {json.dumps(c['action']): c['advantage_ms'] for c in r['candidates'] if c['advantage_ms'] is not None}
        keep = lab.get('null')
        if keep is None:
            continue
        others = [v for k, v in lab.items() if k != json.dumps(r['base_action'])]
        all_adv += [abs(v) for k, v in lab.items() if k != json.dumps(r['base_action'])]
        if r['base_action'] is not None:
            rule_move_vs_keep.append(-keep)   # >0: rule's move better than KEEP
        if others:
            best_alt.append(max(others))
    return np.array(rule_move_vs_keep), np.array(best_alt), np.array(all_adv)


def fig_noise(cf, noise, out):
    _, _, adv = advantages(cf)
    stds = [np.std(v['cct'], ddof=1) for v in noise['per_trace'].values()]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bins = np.logspace(-3, np.log10(max(3., adv.max())), 36)
    ax.hist(np.clip(adv, 1e-3, None), bins=bins, color=BLUE, alpha=.85, rwidth=.9)
    ax.set_xscale('log')
    nz = adv[adv >= 1e-3]
    ax.axvline(np.median(nz), color=BLUE, lw=1.5, ls='--')
    ax.axvline(np.mean(stds), color=ORANGE, lw=2.2)
    ymax = ax.get_ylim()[1]
    ax.text(1.15e-3, ymax * .97, f'  {(adv < 1e-3).mean() * 100:.0f}% 的动作完全不改变 CCT', color=INK, fontsize=8.5, va='top')
    ax.text(np.median(nz), ymax * .92, f'  其余动作中位数 {np.median(nz):.2f} ms', color=INK, fontsize=9)
    ax.text(np.mean(stds), ymax * .78, f'  同一流量下回报噪声\n  σ = {np.mean(stds):.2f} ms', color=INK, fontsize=9)
    ax.set_xlabel('ms（平均 CCT，对数横轴）')
    ax.set_ylabel('替代动作数')
    ax.set_title('单次决策的真实影响 |A(s,a)|（蓝，<0.001 ms 计入最左格）vs 探索带来的回报波动（橙）', loc='left', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / 'fig_noise_vs_adv.png', dpi=200)
    plt.close(fig)


def fig_headroom(cf, out):
    mv, best, _ = advantages(cf)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    bins = np.linspace(-2, 2, 41)
    ax.hist(np.clip(mv, -2, 2), bins=bins, color=GRAY, rwidth=.9)
    ax.hist(np.clip(mv[mv < -1e-3], -2, 2), bins=bins, color=RED, rwidth=.9)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_title(f'规则执行的迁移 vs 保持不动：{(mv < -1e-3).mean() * 100:.0f}% 的迁移反而更慢', loc='left', fontsize=10)
    ax.set_xlabel('迁移带来的 CCT 收益（ms，>0 表示迁移更好）')
    ax.set_ylabel('决策数')
    ax = axes[1]
    ax.hist(np.clip(best, -2, 2), bins=bins, color=GRAY, rwidth=.9)
    ax.hist(np.clip(best[best > 1e-3], -2, 2), bins=bins, color=BLUE, rwidth=.9)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_title(f'{(best > 1e-3).mean() * 100:.0f}% 的决策点存在比规则更优的已测动作', loc='left', fontsize=10)
    ax.set_xlabel('最佳替代动作相对规则动作的收益（ms）')
    fig.tight_layout()
    fig.savefig(out / 'fig_cf_headroom.png', dpi=200)
    plt.close(fig)


def fig_budget(rows, out, ddqn_point=None, ddqn_ci=None):
    """rows: list of dict(traces, episodes, gain_ms, lo, hi)."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    x = [r['episodes'] for r in rows]
    ax.fill_between(x, [r['lo'] for r in rows], [r['hi'] for r in rows], color=BLUE, alpha=.15, lw=0)
    ax.plot(x, [r['gain_ms'] for r in rows], color=BLUE, lw=2, marker='o', ms=6)
    for i, r in enumerate(rows):
        below = i == len(rows) - 1
        ax.text(r['episodes'], r['gain_ms'] + (-.16 if below else .09), f"{r.get('traces', '')} 条流量", fontsize=7.5,
                ha='center', color=INK)
    ax.text(x[-1] * 1.08, rows[-1]['gain_ms'], 'CF-Q', fontsize=9, va='center', color=BLUE)
    if ddqn_point:
        for label, (ep, g) in ddqn_point.items():
            if ddqn_ci:
                ax.plot([ep, ep], ddqn_ci, color=ORANGE, lw=2)
            ax.scatter([ep], [g], color=ORANGE, s=50, zorder=3, edgecolor='white')
            ax.text(ep * 1.1, g, f'{label}\n{ep} 回合', fontsize=8, va='center', color=INK)
    ax.axhline(0, color=LIGHT, lw=1)
    ax.set_xscale('log')
    ticks = [200, 500, 1000, 2000, 3000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:,}' for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(150, 5000)
    ax.set_xlabel('训练用仿真回合数（对数轴）；阴影/竖线 = 配对 95% CI')
    ax.set_ylabel('相对预测规则的 CCT 降低（ms）')
    ax.set_title('样本效率：验证集（32 条流量）上相对教师规则的收益', loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / 'fig_budget.png', dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--summary', type=Path)
    p.add_argument('--cf', type=Path)
    p.add_argument('--noise', type=Path)
    p.add_argument('--budget', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.summary:
        s = json.loads(a.summary.read_text())
        fig_main(s, a.out)
        fig_heat(s, a.out, ['prolet', 'legacy_rule', 'rule', 'rule_full', 'bc_only', 'ddqn_scratch', 'ddqn_bc', 'cfq'])
    if a.cf:
        cf = json.loads(a.cf.read_text())
        fig_headroom(cf, a.out)
        if a.noise:
            fig_noise(cf, json.loads(a.noise.read_text()), a.out)
    if a.budget:
        b = json.loads(a.budget.read_text())
        fig_budget(b['rows'], a.out, b.get('reference'), b.get('ddqn_ci'))
    print('figures ->', a.out)


if __name__ == '__main__':
    main()
