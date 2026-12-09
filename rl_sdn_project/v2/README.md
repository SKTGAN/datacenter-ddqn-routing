# v2：按论文标准的评测、DDQN 失效诊断与 CF-Q

本目录是项目第二阶段的代码。它在作者 ns-3 平台上补齐独立的测试集和分布外评测，定量解释 DDQN 为什么不如它模仿的预测规则，并提出反事实回放 Q 学习（Counterfactual Q-learning，CF-Q）。CF-Q 与 DDQN 使用同一个 56 → 128 → 64 → 1 评分网络（15,617 个参数），只更换学习目标。

## 主要结果

测试集上的平均 CCT，单位为毫秒，越低越好。学习方法取 3 个训练种子的平均值。括号内为配对 bootstrap 95% 置信区间。

| 方法 | 同分布测试（64 条） | 相对教师规则 | 分布外测试（48 条） | 相对教师规则 |
| --- | ---: | ---: | ---: | ---: |
| ECMP | 49.52 | −2.15 | 51.47 | −2.04 |
| ProLet（默认参数） | 57.54 | −10.17 | 58.83 | −9.39 |
| 旧版规则 | 47.11 | +0.27 | 49.48 | −0.05 |
| 预测规则（教师） | 47.37 | — | 49.44 | — |
| BC 模仿 | 47.32 | +0.05 | 49.58 | −0.14 |
| DDQN（BC 初始化） | 48.83 | −1.46 [−2.01, −0.94] | 51.26 | −1.82 |
| **CF-Q** | **46.96** | **+0.41 [+0.17, +0.69]** | **49.18** | +0.25 [−0.05, +0.58] |

- DDQN 失效的原因：41% 的候选动作完全不改变 CCT，其余动作影响的中位数为 0.21 ms；同一条流量下，只改变探索随机种子，回报的标准差就有 0.74 ms。
- CF-Q 在同分布测试集上显著优于教师规则（Wilcoxon p = 0.0065，胜/平/负 40/0/24）。相对测试集上最强的旧版规则：同分布 +0.15 ms（Wilcoxon 不显著），分布外 +0.30 ms（p = 0.02）。
- 样本效率：只用 10 条训练流量（218 次仿真），CF-Q 在验证集上就比规则快 0.43 ms；DDQN 用了 360 个仿真回合，结果是 −1.23 ms。
- 背景短流 P99 完成时间和未完成任务组数都没有变差。单次决策推理 0.27 ms（Python，CPU）。

完整统计见 [`results/tables.md`](results/tables.md) 和 [`results/summary.json`](results/summary.json)。CF-Q 配置选择、样本效率和单步决策解释分别见 `results/sel.json`、`results/budget.json` 和 `results/explain.json`。

## 方法要点

1. **反事实分叉**。在预测规则的轨迹上选 8 个决策点。每个决策点处，分别强制执行"保持"（KEEP）和最多 3 个替代动作，之后都按规则继续运行。仿真器是确定的，所以两次运行的 CCT 之差就是该动作的精确优势：y(a) = C(KEEP) − C(a)。
2. **代价敏感分类**。训练网络判断"迁移是否优于保持 + τ"，按 |y − τ| 加权。这相当于对规则做一步近似策略迭代（Bertsekas rollout；Lagoudakis & Parr 的分类式策略迭代）。
3. **选择与评测分离**。8 组配置（损失 × 初始化 × τ）× 3 个训练种子，只在 32 条验证流量上比较；选中"代价敏感分类 + 随机初始化 + τ = 0"后冻结，再跑测试集和分布外。

## 数据划分

| 集合 | 流量种子 | 条数 | 用途 |
| --- | --- | ---: | --- |
| CF 训练 | 9000– | 156 | 反事实分叉数据（原计划 240 条，为共享服务器让路在 156 条时停止） |
| 验证 | 10000–10031 | 32 | 选择超参数与配置 |
| 同分布测试 | 11000–11063 | 64 | 主结果 |
| 分布外测试 | 12000–12047 | 48 | 8 类未见场景：带宽 50/200 Gbit/s、Spine 宽度、任务组数、控制时延 12 ms、遥测滞后 4 ms、长背景流、50G incast |

## 环境

- ns-3：ProLet 作者代码（`MUN-DML/prolet`，提交 `a365820`）。在它上面打补丁 `../results/ns3_rich_run/rebuild_sources/author_to_rich_full.patch`，然后用 Python 2（例如 PyPy 2.7）运行 `./waf configure --build-profile=optimized --disable-examples --disable-tests` 和 `./waf build`。
- Python 3 依赖：numpy、scipy、matplotlib。
- 环境变量：

| 变量 | 含义 | 默认值 |
| --- | --- | --- |
| `V2_NS3_ROOT` | ns-3 源码与构建目录 | `~/Desktop/paper2/netlab_ddqn/ns-3.19-rich` |
| `V2_PYTHON` | 运行控制器的 Python | 当前解释器 |
| `V2_MAX_LOAD` | 1 分钟负载超过该值时暂停新仿真 | 48 |
| `V2_MIN_SIMS` | 负载高时仍保留的最低并发仿真数 | 0 |

所有仿真都以 `nice 19` 启动。在共享服务器上运行时，请保留负载节流。

## 复现流程

以下命令在 `rl_sdn_project/v2` 下运行，`$W` 是工作目录。每条包级仿真大约需要 12–15 秒单核时间；本阶段共运行约 7,200 次仿真。

```sh
python check_determinism.py                                  # 0. 确认分叉控制器逐字节复现规则
python evaluate.py --out $W/eval --split val  --workers 8    # 1. 基线：ECMP、ProLet、各规则、BC、DDQN
python evaluate.py --out $W/eval --split test --workers 8
python evaluate.py --out $W/eval --split ood  --workers 8
python noise_probe.py --out $W/noise                         # 2. 探索噪声测量
python cf_rollouts.py --out $W/cf --seeds 9000:9240 --points 8 --workers 8   # 3. 反事实分叉
python build_cf_dataset.py --root $W/cf/rule --out $W/cf/final.json   #    汇总分叉结果
python cf_probe.py $W/cf/final.json                          #    可学习性检查（可选）
python cfq_pipeline.py --stage select --data $W/cf/final.json --models $W/models   # 4. 8 组配置 × 3 个种子
python evaluate.py --out $W/eval_sel --split val --policies @$W/models/policies_select_cfq.json
python select_report.py --base $W/eval/results_val.jsonl --sel $W/eval_sel/results_val.jsonl --prefix cfqsel_ --out sel.json
python cfq_pipeline.py --stage final --config cs_rand_t0.0 --data $W/cf/final.json --models $W/models   # 5. 冻结后评测
python evaluate.py --out $W/eval --split test --policies @$W/models/policies_final_cfq.json
python evaluate.py --out $W/eval --split ood  --policies @$W/models/policies_final_cfq.json
python cfq_pipeline.py --stage budget --config cs_rand_t0.0 --data $W/cf/final.json --models $W/models  # 6. 样本效率
python evaluate.py --out $W/eval_budget --split val --policies @$W/models/policies_budget_cfq.json
python collect.py --eval $W/eval && python analyze.py --eval $W/eval --out $W/analysis   # 7. 统计
python budget_report.py --cf $W/cf/final.json --base $W/eval/results_val.jsonl --budget $W/eval_budget/results_val.jsonl --out budget.json
python make_figures.py --summary $W/analysis/summary.json --cf $W/cf/final.json --noise $W/noise/noise_probe.json --budget budget.json --out figs
```

每个脚本的完整参数见 `--help`。

## 演示

```sh
python demo_runs.py --out $W/demo --split test --index 56 --extra cfq=$W/models/cfq_cs_rand_t0.0_s7.json
python demo_viz.py --left $W/demo/ecmp_stationary_d3_l0_s11056 --left-policy fecmp --left-title ECMP \
    --right $W/demo/cfq_stationary_d3_l0_s11056 --right-policy rich_ddqn --right-title CF-Q --out demo_out
python demo_cct.py --run ECMP=$W/demo/ecmp_stationary_d3_l0_s11056:fecmp \
    --run CF-Q=$W/demo/cfq_stationary_d3_l0_s11056:rich_ddqn --out demo_out/group_cct.png
python explain.py --data $W/cf/final.json --model $W/models/cfq_cs_rand_t0.0_s7.json --out explain.json
```

演示流量 11056 是在评测 CF-Q 之前，按"规则相对 ECMP 增益最大"事先选定的。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `v2lib.py` | 运行单条包级仿真、负载节流、结果解析 |
| `episode_v2.py` | 单回合控制器入口（规则、BC/DDQN/CF-Q 模型、脚本化分叉） |
| `evaluate.py` | 按数据划分批量评测各方法 |
| `collect.py`、`salvage_runs.py` | 汇总结果；收回仿真已完成但被看门狗终止的运行 |
| `analyze.py` | 配对 bootstrap、Wilcoxon、胜/平/负、分场景统计 |
| `noise_probe.py` | 探索噪声测量 |
| `cf_rollouts.py`、`build_cf_dataset.py`、`cf_probe.py` | 反事实分叉、数据集构建与可学习性检查 |
| `cfq_train.py`、`cfq_pipeline.py` | CF-Q 训练（Huber 回归 / 代价敏感分类），以及选择、样本效率、最终模型三个阶段 |
| `select_report.py`、`budget_report.py`、`digest.py`、`explain.py` | 报告用的汇总 |
| `make_figures.py`、`make_diagrams.py`、`demo_*.py` | 图表、示意图与回放动画 |

## 局限

- 只在一种拓扑（128 主机 Leaf–Spine）和一个仿真平台上验证过。
- 反事实数据只覆盖规则轨迹附近。
- 每个标签都要完整重放一回合。
- ProLet 只用了默认参数，没有针对同步大流场景调参。
