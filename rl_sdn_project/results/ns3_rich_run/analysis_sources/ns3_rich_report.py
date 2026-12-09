"""Matched-trace summaries of the frozen rich-state packet study."""
import argparse
from collections import defaultdict, Counter
import csv
import json
import math
from pathlib import Path
import statistics
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def mean(values):return statistics.mean(values) if values else None
def family(label):return label.split('_seed')[0]
def casekey(row):return row['condition'],row['trace_seed']


def metric_map(rows,metric):
    result=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if row[metric] is not None:result[family(row['policy'])][casekey(row)].append(row[metric])
    return {label:{key:mean(values) for key,values in cases.items()} for label,cases in result.items()}


def paired_interval(differences,seed=4819,replicates=5000):
    """Resample conditions, then the three independent traces per condition.

Training seeds have already been averaged within a physical test trace; they
are never counted as additional independent workload draws.
"""
    groups=defaultdict(list)
    for (condition,trace),delta in sorted(differences.items()):groups[condition].append(delta)
    names=sorted(groups);rng=np.random.default_rng(seed)
    sizes={len(groups[name]) for name in names}
    assert len(sizes)==1,'This frozen study uses equally many test traces per condition'
    values=np.asarray([groups[name] for name in names]);width=values.shape[1]
    selected_conditions=rng.integers(len(names),size=(replicates,len(names),1))
    selected_traces=rng.integers(width,size=(replicates,len(names),width))
    means=values[selected_conditions,selected_traces].mean(axis=(1,2))
    return dict(mean_difference_ms=mean(list(differences.values())),
        condition_trace_cluster_bootstrap_ci95_ms=np.quantile(means,[.025,.975]).tolist(),
        independent_conditions=len(groups),independent_traces=len(differences),
        faster_traces=sum(v<0 for v in differences.values()),slower_traces=sum(v>0 for v in differences.values()),
        tied_traces=sum(v==0 for v in differences.values()),replicates=replicates,
        sign='negative means lower capped mean CCT than the validation-selected reference')


def outcome_summary(rows,reference):
    metrics=['capped_mean_cct_ms','mean_cct_ms','p95_cct_ms','mean_fct_us','p95_fct_us','p99_fct_us',
        'unfinished','unfinished_coflows','proposals_submitted','route_changes_applied','source_tor_selected_path_changes',
        'decision_wall_mean_ms','decision_wall_p95_ms']
    maps={metric:metric_map(rows,metric) for metric in metrics}
    labels=sorted(maps['capped_mean_cct_ms']);cases=sorted(maps['capped_mean_cct_ms'][reference])
    result={}
    for label in labels:
        selected=[r for r in rows if family(r['policy'])==label]
        entry={metric:mean(list(maps[metric].get(label,{}).values())) for metric in metrics}
        entry.update(run_rows=len(selected),independent_traces=len(maps['capped_mean_cct_ms'][label]),
            completed_flow_fraction=sum(r['completed'] for r in selected)/sum(r['completed']+r['unfinished'] for r in selected),
            completed_coflow_fraction=sum(r['completed_coflows'] for r in selected)/sum(r['coflows'] for r in selected),
            runs_with_unfinished=sum(r['unfinished']>0 for r in selected),
            runs_with_unfinished_coflows=sum(r['unfinished_coflows']>0 for r in selected),
            total_requested=sum(r['proposals_submitted'] for r in selected),
            total_applied=sum(r['route_changes_applied'] for r in selected),
            keep_fraction=sum(r['keep_decisions'] for r in selected)/max(1,sum(r['opportunities'] for r in selected)),
            rejection_counts=dict(sum((Counter(r['rejections']) for r in selected),Counter())))
        own=maps['capped_mean_cct_ms'][label]
        assert set(own)==set(cases),(label,'Unpaired physical traces')
        differences={key:own[key]-maps['capped_mean_cct_ms'][reference][key] for key in cases}
        entry['comparison_to_reference']=paired_interval(differences)
        entry['comparison_to_reference']['relative_mean_difference_percent']=100*mean(list(differences.values()))/mean(list(maps['capped_mean_cct_ms'][reference].values()))
        entry['per_condition']={condition:dict(capped_mean_cct_ms=mean([value for key,value in own.items() if key[0]==condition]),
            mean_difference_ms=mean([value for key,value in differences.items() if key[0]==condition])) for condition in sorted({key[0] for key in cases})}
        entry['individual_models']={}
        for exact in sorted({r['policy'] for r in selected}):
            values={casekey(r):r['capped_mean_cct_ms'] for r in selected if r['policy']==exact}
            delta={key:value-maps['capped_mean_cct_ms'][reference][key] for key,value in values.items()}
            entry['individual_models'][exact]=dict(capped_mean_cct_ms=mean(list(values.values())),**paired_interval(delta))
        model_deltas=[v['mean_difference_ms'] for v in entry['individual_models'].values()]
        entry['training_seed_stability']=dict(model_count=len(model_deltas),
            models_with_lower_capped_mean_cct_than_reference=sum(v<0 for v in model_deltas),
            minimum_model_mean_difference_ms=min(model_deltas),maximum_model_mean_difference_ms=max(model_deltas),
            sample_std_of_model_mean_differences_ms=statistics.stdev(model_deltas) if len(model_deltas)>1 else None,
            scope='Descriptive seed variability; no best-seed selection.')
        result[label]=entry
    return result


def prediction_summary(run,rows):
    out={}
    for label in sorted({family(r['policy']) for r in rows}):
        seen=set();records=[]
        for row in rows:
            if family(row['policy'])!=label or row['directory'] in seen:continue
            seen.add(row['directory'])
            path=run/row['directory']/row['adapter_policy']/'prediction_checks.jsonl'
            records.extend(json.loads(line) for line in path.read_text().splitlines() if line)
        errors=[abs(r['remaining_error_bytes'])/1e6 for r in records if 'remaining_error_bytes' in r]
        qerrors=[abs(r['target_queue_error_bytes'])/1e6 for r in records if 'target_queue_error_bytes' in r]
        out[label]=dict(selected_move_predictions=len(records),visible_remaining_labels=len(errors),
            visible_target_queue_labels=len(qerrors),remaining_mae_mb=mean(errors),target_queue_mae_mb=mean(qerrors),
            missing_reasons=dict(Counter(r.get('missing_reason') for r in records if r.get('missing_reason'))),
            evaluation_scope='Only selected MOVE actions. Different policies induce different sample sets; not an unbiased all-candidate forecast comparison.')
    return out


def capacity_bounds(run,rows):
    result=[];seen=set()
    for row in rows:
        if row['condition']!='incast_50G_lag2ms' or casekey(row) in seen:continue
        seen.add(casekey(row));manifest=read(run/row['directory']/'manifest.json')
        demand=defaultdict(int)
        for f in manifest['flows']:
            if f['coflow'] is not None:demand[f['dst']]+=f['bytes']
        bound=max(demand.values())/(row['physical_condition']['bandwidth_gbps']*1e9/8)*1000
        result.append(dict(trace_seed=row['trace_seed'],grouped_bytes_by_receiver=dict(demand),
            optimistic_receiver_service_lower_bound_ms=bound,horizon_ms=row['physical_condition']['horizon_ms'],
            bound_exceeds_horizon=bound>row['physical_condition']['horizon_ms']))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run
    protocol=read(run/'protocol.json');selection=read(run/'rule_selection.json');reference=selection['primary_reference']
    summary=dict(protocol='rich-bc-ddqn-study-v1',reference=reference,reference_selection='Validation only, before held-out tests',
        model_dimensions=protocol['model']['dimensions'],model_parameters=protocol['model']['parameters'],
        formal_training_episodes=protocol['training_episodes']*len(protocol['training_seeds'])*len(protocol['rl_variants']),
        teacher_episodes=protocol['teacher_episodes'],bc_dataset=read(run/'bc_dataset_manifest.json'),
        training=read(run/'training_summaries.json'),bc=read(run/'bc_summaries.json'),splits={})
    for phase in ['test','ood']:
        rows=read(run/f'{phase}_results.json')
        summary['splits'][phase]=dict(physical_trace_count=len({casekey(r) for r in rows}),
            logged_policy_rows=len(rows),unique_simulator_runs=len({r['directory'] for r in rows}),
            families=outcome_summary(rows,reference),prediction_diagnostics=prediction_summary(run,rows))
        ccts=metric_map(rows,'capped_mean_cct_ms')
        summary['splits'][phase]['additional_rl_after_bc']=paired_interval(
            {key:ccts['bc_ddqn'][key]-value for key,value in ccts['bc_only'].items()})
        summary['splits'][phase]['additional_rl_after_bc']['sign']='negative means BC+DDQN improves over identical BC-only initialization'
        with (run/f'{phase}_per_run.csv').open('w',newline='',encoding='utf-8-sig') as f:
            fields=['policy','condition','trace_seed','capped_mean_cct_ms','mean_cct_ms','unfinished_coflows','unfinished',
                    'proposals_submitted','route_changes_applied','decision_wall_p95_ms','directory']
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        if phase=='ood':
            summary['receiver_capacity_lower_bounds']=capacity_bounds(run,rows)
            included=[r for r in rows if r['condition']!='incast_50G_lag2ms']
            summary['auxiliary_ood_excluding_predeclared_deadline_stress']=dict(
                reason='Excluded condition predeclared before held-out evaluation: receiver physical capacity can exceed 200ms cutoff. Main results above retain every condition.',
                families=outcome_summary(included,reference))
    summary['total_actual_rl_transitions']=sum(row['collected_transitions'] for row in summary['training'])
    summary['total_rl_gradient_updates']=sum(row['updates'] for row in summary['training'])
    summary['validation_curves']={}
    summary['training_numerics']={}
    summary['control_metric_scope']='route_changes_applied counts external controller commands only; native ProLet may change forwarding paths without these commands. source_tor_selected_path_changes counts actual selected data-port changes across all policies.'
    if (run/'bc_tie_diagnostic.json').exists():summary['bc_teacher_tie_diagnostic']=read(run/'bc_tie_diagnostic.json')
    for family_name in protocol['rl_variants']:
        for seed in protocol['training_seeds']:
            model=f'{family_name}_seed{seed}'
            summary['validation_curves'][model]=[dict(episode=row['episode'],
                capped_mean_cct_ms=mean([r['capped_mean_cct_ms'] for r in row['rows']]),
                unfinished_coflows=sum(r['unfinished_coflows'] for r in row['rows']))
                for row in read(run/model/'validation_curve.json')]
            curve=read(run/model/'learning_curve.json');diagnostics={}
            for metric in ['loss','mean_q','mean_td_target','mean_absolute_td']:
                values=[row[metric] for row in curve]
                diagnostics[metric]=dict(min=min(values),max=max(values),first30_mean=mean(values[:30]),
                    last30_mean=mean(values[-30:]),all_finite=all(math.isfinite(v) for v in values))
            diagnostics['scope']='loss is the mean of eight updates per episode; Q/target/absolute-TD are the last sampled minibatch statistics per episode, not every action or update.'
            diagnostics['gradient_norm']='Not recorded by frozen learner. Global norm clipping at 10 is implemented, but clipping frequency/norm range cannot be inferred from this log.'
            diagnostics['interpretation']='Finite values and declining TD loss do not establish better network performance; use independent validation and held-out CCT/completion counts.'
            summary['training_numerics'][model]=diagnostics
    write(run/'summary.json',summary)
    lines=['# 新状态与延迟预测的包级实验结果','',f"模型：56→128→64→1，共15,617参数。真实RL训练{summary['formal_training_episodes']}回合；另有{summary['teacher_episodes']}个共享教师回合。",'',
        f"主对照为验证集预先选出的 `{reference}`，测试集没有用于挑对照、模型种子或检查点。",'',
        '| 测试范围 | 方法 | 截断平均CCT(ms) | 相对主对照 | 完成任务组比例 |',
        '|---|---|---:|---:|---:|']
    for phase in ['test','ood']:
        for label,values in summary['splits'][phase]['families'].items():
            delta=values['comparison_to_reference']['relative_mean_difference_percent']
            lines.append(f"| {phase} | {label} | {values['capped_mean_cct_ms']:.4f} | {delta:+.2f}% | {values['completed_coflow_fraction']:.2%} |")
    lines+=['','负的相对差表示CCT更低，但存在未完成任务时必须同时看完成比例。200 ms是共同实验截止，不是所有工作负载都能达到的完成保证。',
        '', 'incast 50 Gbit/s条件可能因接收端容量不足而无法在截止前传完。主结果保留该条件，另有预先指定的辅助分析；不能只挑辅助结果。',
        '', '同一物理轨迹的训练种子先平均，置信区间按条件及轨迹分层重采样；每个训练种子的结果单独保存在summary.json。不同策略的预测误差仅来自各自实际选择的MOVE，不能当作全候选预测能力的公平排名。',
        '', '详细数据：summary.json、test_per_run.csv、ood_per_run.csv、各模型validation_curve.json及全部原始包级日志。']
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(reference=reference,formal_training_episodes=summary['formal_training_episodes'],
        output=str(run/'summary.json')),indent=2))


if __name__=='__main__':main()
