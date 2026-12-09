# 多流联合 DDQN 的真实 TCP 接入与复现记录

本轮已经把冻结的联合评分网络接入 Mininet：模型读取真实接收进度构成的状态，选择主动迁移的 `(flow, path)` 或 `KEEP`，再通过 OpenFlow 修改实际 OVS 流表。15 次正式运行的 270 条有限字节 TCP 流、60 个 coflow 全部完成。结果证明接入与执行成立，但没有证明 DDQN 全面优于强规则。

## 文件与冻结约束

- 控制器：`mininet_joint.py`；串行运行器：`run_mininet_joint.py`；独立审计：`summarize_mininet_joint.py`。
- 预注册：`results/mininet_joint_preregistered.json`，在正式运行前写入。
- 原始记录：`results/mininet_joint_run/seed{41,53,67}_{policy}.json`，共 15 个文件。
- 完整汇总：`results/mininet_joint_run/summary_complete.json`。较早的 `summary.json` 数值相同；完整版本另补充逐流 FCT。
- 冻结模型：`results/joint_v2_run/models/history_no_prior_seed7.json`。
- 模型 SHA256：`ae2ac7d22eab05850f566f2028e4a5933f473d07b158d0deee926fe33c9b7351`。
- 模型结构为 `24 → 128 → 64 → 1`，11,521 个参数；原流级环境训练 180 episodes、1,440 次梯度更新。`history_no_prior` 没有额外的规则分数加法项，但输入仍含规则优先级特征；不能称为完全去除规则信息。
- 在看到正式 Mininet 结果前固定该模型。测试期间不训练、不挑 checkpoint，也不修改阈值。各运行保存控制器、推理模块、TCP worker 源码 SHA，汇总验证其一致。

## 实际环境与控制范围

拓扑为 2 Leaf、4 Spine、8 台主机。接入链路 50 Mbit/s、1 ms；两段 Spine 链路各 10 Mbit/s、5 ms。每次运行有 4 个 coflow，每个 4 条 TCP 流，另外有 2 条后台 TCP 流。coflow 相隔 0.85 秒到达；种子只改变每流字节量的 ±6% 抖动。第 3 秒切断路径 1 的一段链路，第 6 秒恢复，统一超时 32 秒。

每 250 ms 控制一次，接收端进度至少延迟 250 ms 后才可见。实际平均观测年龄约 306–313 ms。接收端累计字节数和最终完成时间来自真实 Linux TCP 接收进程，不使用模拟完成时间代替。

所有策略共享基于配置链路速率和已观察剩余字节的 ETA 估计、新流入网、故障避让、资格过滤和 top-12 候选列表。候选只含可用路径；迁移冷却 750 ms、剩余数据至少 0.5 MB、最多主动迁移 8 次。模型只决定这些候选中的主动迁移或 KEEP。容量来自配置值，当前没有用实际端口吞吐测量反推带宽。

执行器是 **Python 控制循环 + ovs-ofctl / OpenFlow 1.3**，不是 Ryu 应用。每次迁移同时更新两端 Leaf 的正反向规则，并读回流表检查 cookie 与输出端口。强制故障避让不计入主动预算，单独记录。使用独立网络名称、进程锁和 `try/finally net.stop()`；检测到已有 OVS bridge 时拒绝启动，不执行 `mn -c`。

五个策略的区别：

| 策略 | 主动选择 |
|---|---|
| group_rule | 选择共同候选列表中 ETA/组收益优先级最高的候选 |
| group_reserve | 同一规则，链路恢复前保留最后 1 次主动预算 |
| admission_only | 只做共同入网与故障避让，不主动迁移 |
| ddqn | 冻结网络评分，按原物理字节量编码 |
| ddqn_service_normalized | 同一冻结网络，显式转换服务时间/等效字节输入 |

## 15 个正式运行

时间均为秒。CCT 从同一 coflow 最早实际启动的流到最后完成接收的流计算。每个运行只有 4 个 coflow，报告均值与最大值，不把最大值包装成稳定 P95。CPU 是每个控制 tick 的 Python 控制进程 CPU 均值；Wall P95 是该运行控制 tick 的耗时分位数，包含 OpenFlow 子进程调用和读回验证。OF 写入包括在线入网、主动迁移、故障避让，不含预安装规则。

| Seed | 策略 | 平均 CCT | 最大 CCT | 主动迁移 | 强制避让 | 在线 OF 写入 | CPU 均值 ms | Wall P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 41 | admission_only | 9.172 | 13.474 | 0 | 2 | 40 | 1.102 | 80.804 |
| 41 | ddqn | 8.608 | 10.778 | 7 | 3 | 56 | 2.848 | 86.319 |
| 41 | ddqn_service_normalized | 10.337 | 11.918 | 5 | 3 | 52 | 3.087 | 92.053 |
| 41 | group_reserve | 7.889 | 9.446 | 8 | 3 | 58 | 1.342 | 87.549 |
| 41 | group_rule | 8.192 | 9.713 | 8 | 3 | 58 | 1.467 | 93.287 |
| 53 | admission_only | 8.772 | 12.065 | 0 | 2 | 40 | 1.169 | 84.739 |
| 53 | ddqn | 7.236 | 9.652 | 7 | 3 | 56 | 1.638 | 82.044 |
| 53 | ddqn_service_normalized | 7.857 | 10.754 | 5 | 2 | 50 | 2.427 | 76.134 |
| 53 | group_reserve | 8.376 | 9.651 | 8 | 4 | 60 | 1.689 | 106.608 |
| 53 | group_rule | 8.040 | 9.710 | 8 | 4 | 60 | 1.744 | 92.344 |
| 67 | admission_only | 8.646 | 12.501 | 0 | 2 | 40 | 0.984 | 71.720 |
| 67 | ddqn | 8.623 | 10.873 | 7 | 2 | 54 | 2.678 | 84.417 |
| 67 | ddqn_service_normalized | 9.209 | 11.790 | 2 | 2 | 44 | 2.580 | 77.664 |
| 67 | group_reserve | 8.467 | 10.444 | 8 | 3 | 58 | 1.571 | 93.784 |
| 67 | group_rule | 8.380 | 10.107 | 8 | 3 | 58 | 1.666 | 95.160 |

下表是上面三个运行各指标的算术平均。“最大 CCT”这一列是三个运行各自最大 CCT 的均值，不是将所有 coflow 混合后再取最大值。

| 策略 | 平均 CCT s | 每次最大 CCT 的均值 s | 主动迁移均值 | 在线 OF 写入均值 | CPU 均值 ms | 各次推理 P95 的均值 ms |
|---|---:|---:|---:|---:|---:|---:|
| group_rule | 8.204 | 9.843 | 8 | 58.667 | 1.626 | 不适用 |
| group_reserve | 8.244 | 9.847 | 8 | 58.667 | 1.534 | 不适用 |
| admission_only | 8.863 | 12.680 | 0 | 40.000 | 1.085 | 不适用 |
| ddqn | 8.156 | 10.434 | 7 | 55.333 | 2.388 | 3.709 |
| ddqn_service_normalized | 9.134 | 11.487 | 4 | 48.667 | 2.698 | 3.603 |

原始编码 DDQN 相比规则的平均 CCT 只低约 48 ms（0.586%），本实验没有重复运行或足够样本支持把这个差值称为显著收益。每次最大 CCT 的均值反而高 6.007%。它相对 admission_only 的最大 CCT 均值低 17.708%，但这只能说明本组工作负载中主动调度有价值，不能把对较弱对照的收益归因于优于强规则的学习能力。

## 接入真实性与独立重放

六个 Agent 正式运行保存 919 个候选（包括 KEEP）的特征和 Q 值。审计不只把记录的特征重新送入网络：它先从**主动动作之前**的观察快照重新构造共享链路/主机剩余字节、路径、ETA、组进度、历史变化、冷却年龄和预算，再重建 24 维输入，核验 Q 和最大 Q 动作。

- 919 / 919 个候选的物理状态 → 特征 → Q 重建通过；每次最终选择一致，且没有选择不可用路径。
- 编码重放最大误差 `2.220446049250313e-16`；Q 最大误差 `5.551115123125783e-17`。
- 所有完成记录均核对接收字节等于计划字节；全部 270 流完成。
- 原始 DDQN 共 21 次主动迁移，归一化 DDQN 共 12 次，不能解释为未调用 Agent 或全部 KEEP。各运行 OpenFlow 更新都读回验证成功，没有发现接收完成后的额外主动迁移。
- 每个配对种子的流量 manifest SHA、拓扑、容量、时间、故障、候选阈值一致。真实 TCP 轨迹会因不同动作产生差异，并非逐包轨迹相同。

`audit_mininet_joint_checkpoint.py` 另用 NumPy 矩阵运算核对纯 Python 前向传播，最大误差 `5.55e-17`。该文件的 `results/mininet_joint_checkpoint_diagnostics.json` 仅用归档 smoke 观察做数值/输入域诊断，不是正式性能结果。

## 显式输入归一化

原训练环境一个服务量子为 12.5 MB；本实验 10 Mbit/s 链路每 250 ms 仅供应 0.3125 MB，比例为 40。raw 模式保留真实 MB 和对应名义服务量子；normalized 模式把送入网络的字节和 ETA/时间历史乘 40，使 ETA 等于实际秒数除以控制间隔。真实传输字节、链路容量和共同候选列表均不变。它是明确的输入域适配，不应称为完全未经适配的泛化。

在预先保存的 29 个 smoke 候选中，raw 的 old ETA、剩余字节、组年龄、迁移年龄四项全部低于训练范围；归一化后这四项都落入训练 min/max。这个诊断没有用于调整模型或测试阈值。正式 TCP 中 normalized 的最大 CCT 在三个种子上都比 raw 更高，因此**缩小输入范围偏移并未带来本次性能改善**。特征落在训练范围内不足以说明排队、重传、执行延迟等动态已匹配。

## 复现命令

需 WSL Ubuntu 已安装 Mininet、Open vSwitch，OVS 服务运行，且没有用户正在使用的 OVS bridge。正式命令需新的输出目录；现有正式数据不会被覆盖。下面从 Windows PowerShell 调用：

```powershell
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/run_mininet_joint.py --checkpoint /mnt/e/计算机网络/rl_sdn_project/results/joint_v2_run/models/history_no_prior_seed7.json --output-dir /mnt/e/计算机网络/rl_sdn_project/results/mininet_joint_replay
```

独立审计无需 Mininet、root 或 NumPy，在项目目录执行。输出同样要求新的文件名：

```powershell
python summarize_mininet_joint.py results/mininet_joint_run --checkpoint results/joint_v2_run/models/history_no_prior_seed7.json --output results/mininet_joint_run/rechecked_summary.json
```

可选 NumPy 数值诊断：

```powershell
python audit_mininet_joint_checkpoint.py
```

## 解释边界

本实验只有 3 个流量大小抖动种子，每个策略/种子只运行一次；没有覆盖不同到达模式、容量比例、故障位置或队列设置，也没有估计同一输入下系统调度噪声。五策略运行顺序做了部分轮换，未构成完整拉丁方。模型只部署预定的训练种子 7，不能据此评估训练种子方差。

控制 CPU 指标只计算 Python 控制进程，排除了 ovs-ofctl、TCP worker 和内核 CPU；wall 指标包含控制应用与读回验证，并非纯神经网络时延。故障时使用共同规则兜底，而非让网络独立承担可靠性；规则 shortlist、入网和故障避让均属于算法的一部分。此结果支持真实 TCP 闭环、冻结权重和可审计动作已经实现，当前性能仍需另在训练集改进；不能称为论文原实验的完整复现或超过 SOTA。
