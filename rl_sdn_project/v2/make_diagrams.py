"""Method diagrams for the report: technical route (fig_route.png) and counterfactual branching (fig_branch.png)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
for _f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False})
BLUE, ORANGE, GRAY, INK, PANEL, NAVY = '#257de0', '#f47230', '#9c9c9c', '#191919', '#f1f4f9', '#0f2440'


def box(ax, x, y, w, h, title, body, edge=GRAY, fill=PANEL, tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h - .17, title, ha='center', va='top', fontsize=10.5, color=tcolor, weight='bold')
    ax.text(x + w / 2, y + h - .52, body, ha='center', va='top', fontsize=8.2, color='#444444', linespacing=1.5)


def arrow(ax, x0, y0, x1, y1, color=GRAY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=12, color=color, lw=1.4))


def route(out):
    fig, ax = plt.subplots(figsize=(10, 3.3))
    steps = [('① 平台重建', '作者 ns-3 + 冻结补丁\nSHA-256 逐字节复现\n分叉确定性验证', GRAY),
             ('② 基线与诊断', '9 种基线 × 3 种子\n同流量重复实验\n测回报噪声', GRAY),
             ('③ 反事实数据', '240 条训练流量\n规则轨迹上分叉\n精确优势标签', BLUE),
             ('④ CF-Q 训练', '与 DDQN 同一网络\n代价敏感分类 / 回归\n只在验证集选参数', BLUE),
             ('⑤ 冻结评测', '64 条同分布测试\n48 条分布外测试\n配对 CI + Wilcoxon', GRAY)]
    w, h, gap = 1.72, 1.2, .32
    for i, (t, b, c) in enumerate(steps):
        x = .1 + i * (w + gap)
        box(ax, x, 1.05, w, h, t, b, edge=c, tcolor=BLUE if c == BLUE else INK)
        if i < len(steps) - 1:
            arrow(ax, x + w + .02, 1.65, x + w + gap - .02, 1.65)
    ax.annotate('', xy=(.1 + 3 * (w + gap) + w / 2, 1.0), xytext=(.1 + 1 * (w + gap) + w / 2, 1.0),
                arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.2, connectionstyle='arc3,rad=0.3'))
    ax.text(.1 + 2 * (w + gap) + w / 2, .45, '诊断结论决定学习目标：用低方差的反事实标签替代 TD 目标', ha='center', fontsize=8.5,
            color=ORANGE)
    ax.set_xlim(0, .1 + 5 * (w + gap))
    ax.set_ylim(.35, 2.35)
    ax.axis('off')
    fig.savefig(out / 'fig_route.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def branch(out):
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    xs = [0, 1.4, 2.8, 4.2, 5.6]
    ax.plot([xs[0], 8.6], [2.2, 2.2], color=INK, lw=2)
    for i, x in enumerate(xs):
        ax.scatter([x], [2.2], s=90, color=INK if i != 3 else NAVY, zorder=3)
        ax.text(x, 2.45, ['$s_1$', '$s_2$', '$\\cdots$', '$s_k$', '$s_{k+1}$'][i], ha='center', fontsize=11)
    ax.text(8.7, 2.2, '规则 π：C(π)', va='center', fontsize=10)
    for dy, lab, c, tail in ((1.15, 'KEEP', GRAY, 'C(KEEP)'), (.25, '迁移 a', BLUE, 'C(a)')):
        ax.annotate('', xy=(5.0, dy), xytext=(4.2, 2.15), arrowprops=dict(arrowstyle='-', color=c, lw=2,
                                                                         connectionstyle='arc3,rad=0.15'))
        ax.plot([5.0, 8.6], [dy, dy], color=c, lw=2, ls=(0, (4, 2)))
        ax.text(5.05, dy + .12, f'在 $s_k$ 强制 {lab}，之后仍按 π', fontsize=9, color=c)
        ax.text(8.7, dy, tail, va='center', fontsize=10, color=c)
    ax.text(0, -.45, '标签  y(a) = C(KEEP) − C(a)   （同一流量、同一随机种子；两次仿真只差 $s_k$ 处的一个动作）', fontsize=10,
            color=INK)
    ax.set_xlim(-.3, 10)
    ax.set_ylim(-.7, 2.8)
    ax.axis('off')
    fig.savefig(out / 'fig_branch.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    route(a.out)
    branch(a.out)
    print('diagrams ->', a.out)
