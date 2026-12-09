"""Plot actual frozen-study validation curves and held-out outcomes, no smoothing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
if (HERE/'.plot_libs').exists():sys.path.insert(0,str(HERE/'.plot_libs'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    parser.add_argument('--curves-only',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();run=args.run;out=args.output or run/'figures';out.mkdir(parents=True,exist_ok=True)
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        fontManager.addfont(str(font));plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':180})
    seeds=read(run/'protocol.json')['training_seeds']
    colors=['#2467a6','#e18332','#3f9268']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.2),sharey=True,layout='constrained')
    for ax,family,title in zip(axes,['scratch_ddqn','bc_ddqn'],['从零训练 DDQN','模仿规则后继续 DDQN']):
        for seed,color in zip(seeds,colors):
            values=read(run/f'{family}_seed{seed}/validation_curve.json')
            xs=[v['episode'] for v in values]
            ys=[statistics.mean(r['capped_mean_cct_ms'] for r in v['rows']) for v in values]
            ax.plot(xs,ys,'o-',label=f'训练种子 {seed}',color=color,linewidth=1.8,markersize=4)
        ax.set(title=title,xlabel='实际训练回合数',xticks=[0,60,120,180,240]);ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False,fontsize=9)
    axes[0].set_ylabel('验证集截断平均任务组完成时间（ms，越低越好）')
    fig.suptitle(('训练中：' if args.curves_only else '')+'独立验证曲线（全部种子，未作平滑）',fontsize=13)
    fig.savefig(out/'validation_curves.png');fig.savefig(out/'validation_curves.pdf');plt.close(fig)
    if args.curves_only:
        print(out);return
    labels={'scratch_ddqn':'从零 DDQN','bc_only':'仅模仿规则','bc_ddqn':'模仿 + DDQN',
            'legacy24_reference':'原 24 维模型迁移','fecmp':'ECMP','hold':'固定路径（HOLD）',
            'teacher_fixed':'固定教师规则','rich_rule_full_menu':'完整候选集规则',
            'rich_rule_validation_selected':'验证集选出的预测规则',
            'legacy_rule_validation_selected':'验证集选出的原规则','prolet_4us':'ProLet（固定 4 μs）'}
    for phase in ['test','ood']:
        rows=read(run/f'{phase}_results.json');buckets=defaultdict(lambda:defaultdict(list));completion=defaultdict(lambda:[0,0])
        for r in rows:
            label=r['policy'].split('_seed')[0]
            buckets[label][(r['condition'],r['trace_seed'])].append(r['capped_mean_cct_ms'])
            completion[label][0]+=r['unfinished_coflows'];completion[label][1]+=r['coflows']
        values={label:[statistics.mean(v) for v in cases.values()] for label,cases in buckets.items()}
        ordered=sorted(values,key=lambda k:statistics.mean(values[k]))
        fig,ax=plt.subplots(figsize=(10.5,max(4, .42*len(ordered)+1.2)),layout='constrained')
        means=[statistics.mean(values[label]) for label in ordered]
        ax.barh(range(len(ordered)),means,color=['#2467a6' if label in ('scratch_ddqn','bc_only','bc_ddqn','legacy24_reference') else '#9caab5' for label in ordered],height=.65)
        ax.set_yticks(range(len(ordered)),[labels.get(label,label) for label in ordered]);ax.invert_yaxis()
        for i,(label,value) in enumerate(zip(ordered,means)):
            missed,total=completion[label]
            suffix=f' · 未完成 {missed/total:.1%}' if missed else ''
            ax.text(value+.15,i,f'{value:.2f}'+suffix,va='center',fontsize=9)
        ax.set_xlim(0,max(means)*1.4);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.set_xlabel('截断平均任务组完成时间（ms，越低越好）')
        ax.set_title(('同分布测试' if phase=='test' else '分布外测试')+'：先平均模型种子，再等权平均测试轨迹')
        fig.savefig(out/f'{phase}_cct.png');fig.savefig(out/f'{phase}_cct.pdf');plt.close(fig)
    print(out)


if __name__=='__main__':main()
