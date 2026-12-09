"""Evidence-only closeout after user stops a frozen study before held-out tests."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run
    protocol=read(run/'protocol.json');training=read(run/'training_summaries.json');bc=read(run/'bc_summaries.json')
    inventory=[];interrupted=[];phase_counts=Counter();rule_rows=[]
    episode_dirs=[]
    for parent in [run/'teacher',run/'rule_validation',run/'test',run/'ood',run/'val_selected_test',run/'val_selected_ood']:
        if parent.exists():episode_dirs.extend(x for x in parent.iterdir() if x.is_dir())
    for model in training:
        folder=run/f"{model['variant']}_seed{model['training_seed']}"
        episode_dirs.extend(x for x in folder.glob('episode*') if x.is_dir())
        for val in folder.glob('validation_ep*'):
            episode_dirs.extend(x for x in val.iterdir() if x.is_dir())
    for directory in episode_dirs:
        relative=str(directory.relative_to(run));summary=directory/'summary.json'
        if not summary.exists():
            interrupted.append(dict(directory=relative,status='interrupted_no_completed_summary'));continue
        data=read(summary);policy=data['policy'];metrics=data['policies'][policy]
        if metrics['returncode']!=0 or metrics['status']=='failed':
            interrupted.append(dict(directory=relative,status='failed_or_interrupted',metrics=metrics));continue
        phase=('rl_training' if directory.parent.name.startswith(('scratch_ddqn_seed','bc_ddqn_seed')) else
               'model_validation' if directory.parent.name.startswith('validation_ep') else directory.parent.name)
        phase_counts[phase]+=1
        record=dict(directory=relative,phase=phase,policy=policy,trace_seed=data['seed'],
            status=metrics['status'],flow_count=data['flow_count'],completed=metrics['completed'],unfinished=metrics['unfinished'],
            completed_coflows=metrics['completed_coflows'],unfinished_coflows=metrics['unfinished_coflows'],
            capped_mean_cct_ms=metrics['capped_mean_cct_ms'],trace_sha256=data['trace_sha256'])
        inventory.append(record)
        if phase=='rule_validation':
            label=directory.name.rsplit('_seed',1)[0]
            for condition in protocol['train_cases']:
                suffix='_'+condition['name']
                if label.endswith(suffix):label=label[:-len(suffix)];break
            rule_rows.append(dict(label=label,**record))
    curves=[];numeric={}
    for model in training:
        label=f"{model['variant']}_seed{model['training_seed']}";folder=run/label
        row=dict(model=label,family=model['variant'],training_seed=model['training_seed'])
        for point in read(folder/'validation_curve.json'):
            rows=point['rows'];row[f"epoch{point['episode']}_cct_ms"]=statistics.mean(r['capped_mean_cct_ms'] for r in rows)
        curves.append(row)
        learning=read(folder/'learning_curve.json');numeric[label]={}
        for field in ['loss','mean_q','mean_td_target','mean_absolute_td']:
            values=[r[field] for r in learning]
            numeric[label][field]=dict(min=min(values),max=max(values),first30_mean=statistics.mean(values[:30]),
                last30_mean=statistics.mean(values[-30:]),all_finite=all(map(math.isfinite,values)))
    rule_summary=[]
    for label in sorted({r['label'] for r in rule_rows}):
        rows=[r for r in rule_rows if r['label']==label]
        rule_summary.append(dict(label=label,completed_cases=len(rows),expected_cases=8,
            full_validation_panel=len(rows)==8,mean_capped_cct_ms=statistics.mean(r['capped_mean_cct_ms'] for r in rows),
            unfinished_coflows=sum(r['unfinished_coflows'] for r in rows),unfinished_flows=sum(r['unfinished'] for r in rows)))
    heldout={phase:dict(completed_valid_runs=phase_counts.get(phase,0),directory_exists=(run/phase).exists(),
        result_file_exists=(run/f'{phase}_results.json').exists()) for phase in ['test','ood','val_selected_test','val_selected_ood']}
    summary=dict(schema='ns3-rich-user-closeout-v1',stage_incomplete=True,closed_at_unix=time.time(),
        stop_reason='User requested to stop further experiments and update code/results/PPT with current evidence.',
        primary_protocol_unchanged=True,training_complete=True,
        model_dimensions=[56,128,64,1],model_parameters=15617,
        actual_rl_episodes=sum(r['episodes'] for r in training),unique_paired_rl_traffic_seeds=len(protocol['training_trace_seeds']),
        rl_updates=sum(r['updates'] for r in training),actual_rl_transitions=sum(r['collected_transitions'] for r in training),
        teacher_dataset=read(run/'bc_dataset_manifest.json'),bc_models=bc,training_models=training,
        completed_simulations_by_phase=dict(phase_counts),completed_simulation_total=len(inventory),
        interrupted_cases=interrupted,heldout=heldout,primary_reference_selected=(run/'rule_selection.json').exists(),
        validation_curves=curves,rule_validation=rule_summary,training_numerics=numeric,
        numeric_scope='Per-episode mean of eight update losses; other numeric statistics describe last minibatch only. Gradient norm was not recorded.',
        validation_selection_plan=read(run/'validation_checkpoint_selection_plan.json'),
        conclusions_allowed=['New real telemetry and delayed-control integration passed independent checks.',
            'All six requested 240-episode RL trainings and fixed validation points completed.',
            'Validation curves can describe observed learning stability; they do not establish held-out superiority.'],
        conclusions_not_supported=['Improvement on the planned held-out ID or OOD tests.',
            'Superiority over ProLet or tuned rules on this new study.',
            'Generalization across new bandwidth/load/delay conditions.'],
        native_full_tree=str(run))
    write(run/'summary.json',summary);write(run/'closeout_status.json',summary)
    write(run/'completed_episode_inventory.json',inventory)
    write(run/'rule_validation_closeout_rows.json',rule_rows)
    with (run/'validation_curves_table.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    with (run/'rule_validation_table.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rule_summary[0]));writer.writeheader();writer.writerows(rule_summary)
    lines=['# 本轮截止结果（按用户要求停止后续实验）','',
        f"已完成：{summary['actual_rl_episodes']}次真实RL仿真、{summary['rl_updates']}次梯度更新、{summary['actual_rl_transitions']}条实际决策转换；另有120个教师回合、6480个示范菜单。",'',
        '模型为56→128→64→1（15,617参数）。从零DDQN与BC后DDQN各3个训练种子，每个完整训练240回合；同轮各模型共享240组训练流量，不能说有1440个独立流量种子。','',
        '已完成训练和固定验证，但计划中的独立同分布测试、分布外测试及验证选检查点补评没有完成。不能据验证结果宣称超过强规则或ProLet，也不能宣称跨场景泛化成功。','',
        f"阶段计数：{json.dumps(dict(phase_counts),ensure_ascii=False)}。未完整回合：{len(interrupted)}，全部单列，不充作已完成样本。",'',
        '| 模型 | 验证0回合 | 60 | 120 | 180 | 240 |','|---|---:|---:|---:|---:|---:|']
    for row in curves:
        lines.append('| '+row['model']+' | '+' | '.join(f"{row[f'epoch{e}_cct_ms']:.4f}" for e in [0,60,120,180,240])+' |')
    lines+=['','表中为固定8个验证条件的平均任务组完成时间（ms，越低越好）；它用于训练诊断，不是独立测试结论。',
        '', '验证选择检查点是主训练完成后、独立测试开始前添加的补充方案，保存了选择时间、全部候选得分和SHA。补评未执行，选择到0回合意味着保留BC-only，不是强化学习收益。']
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    resume='''# 可恢复说明

当前按用户要求收尾，不会自动继续计算。完整原树仍在本机WSL，模型与每回合优化器、target网络、RNG状态已保存。原冻结协议不变。

如以后明确继续，使用原Python环境与原源文件，在原native目录依次运行：

```text
ns3_rich_train.py --output /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --workers 8 --phase rules
ns3_rich_train.py --output /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --workers 8 --phase test
ns3_rich_train.py --output /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --workers 8 --phase ood
ns3_rich_val_selected.py /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --phase evaluate --workers 8
```

解释器为 `/home/sktgan/coflow-prolet-repro/rich-venv/bin/python`。项目脚本原路径为 `/mnt/e/计算机网络/rl_sdn_project/`。已完成episode会核对seed、源码、binary和模型SHA后复用；没有完成summary的目录会保留为incomplete_attempt，然后重新运行。训练已完整完成，无需重新训练。严格不要修改原protocol或冻结源码来“绕过”复用校验。

迁移到新机器时，可从rebuild_sources按固定作者commit与完整patch重建平台；路径适配应另建清楚标记的新运行配置，不把新环境结果冒充原回合。所有原始episode证据在all_episode_evidence.tar.gz，逐文件hash见full_evidence_manifest.json。归档目录内摘要、模型、曲线可以直接查看，无需先解压全部证据。
'''
    (run/'RESUME.md').write_text(resume,encoding='utf-8')
    print(json.dumps(dict(completed_by_phase=dict(phase_counts),interrupted=len(interrupted),heldout=heldout,
                         actual_rl_transitions=summary['actual_rl_transitions']),indent=2))


if __name__=='__main__':main()
