# 包级真实遥测与延迟控制：隔离实验接口

本轮代码与此前冻结实验分离。新二进制位于 WSL `/home/sktgan/coflow-prolet-repro/ns-3.19-rich`，来源是 `ns-3.19-joint` 的独立副本；旧作者目录、旧二进制和旧结果保持原样。代码为 `ns3_rich_patch.py`、`ns3_rich_observer.inc` 和 `ns3_rich_episode.py`，策略和训练分别由 `ns3_rich_controller.py`、`ns3_rich_policy.py`、`ns3_rich_train.py` 实现。

## 真实测量的边界

- 候选路径两段交换机出口的 `queue_bytes` 直接读取 QBB 设备所有优先级队列的总字节数；记录 `node/port/peer`，不是将流剩余数据当作队列。
- `tx_dequeued_bytes` 是交换机端口实际出队字节累计值，包含报头；利用率由相邻样本之差计算。
- `tx_wire_bytes` 是原发送主机 NIC 的 `PhyTxBegin` 事件按 flow tag 累加，包含报头和重传。`next_seq` 单列记录 QP 下一序列号，不能当成累计发送量。
- `acked`、QP 当前速率、DCQCN alpha 和目标速率直接来自发送端 QP。速率上限不等于实测速率；ACK 吞吐量由累计 ACK 差分获得。
- CNP 保持接收主机级别；PFC 保持设备级别，记录收到的 pause/resume 次数。没有冒充逐流 ECN/PFC。
- `sample_time_ns` 是采样时刻，`time_ns` 是观测交付给控制器的时刻。快照内容在采样后不可变；仅 `pending` 表示交付时已知的命令状态。
- 动作再次按真实执行时刻核验，拒绝原因区分 `flow_done`、`old_route_changed`、`path_down`、`no_route` 与 `simulation_stopped`。拒绝不算实际改路。
- 没有将未来完成时刻喂给智能体。`flow_starts.jsonl` 和原始 FCT 用于事后奖励、CCT 和审计。

控制时延是显式仿真参数，Python 计算阻塞不会自动推进仿真时间。每次决策另记真实计算耗时。以 6 ms 仿真时延运行并不能证明 Python 控制器在所有场景都可于 6 ms 内完成计算。

## 工作负载和协议

保留作者 128 主机、8 Leaf、8 Spine 的拓扑及 DCQCN/PFC。默认9000 B为**数据载荷**，实际最大串行报文9048 B，QBB设备与MMU已采用匹配配置。不能把该数字称为9000 B MTU。

场景支持 stationary、migrating_hotspot、mixed_bursts、incast、long_background。相位热点通过不同到达阶段的源 ToR 迁移产生，不使用不可审计的物理故障恢复。每条物理链路可统一选择50/100/200 Gbit/s；runner解析拓扑中的192条实际边，确认128条主机接入边和64条fabric边均满足所选速率，元数据保存计数。

mixed_bursts 中三类逻辑租户确实采用不同大小分布：tenant0为全局区间下半段，tenant1为上半段，tenant2为整个区间并增加1 ms到达偏移；短流背景为tenant3。所有租户仍共享priority3，没有隔离或QoS保证。其他场景的tenant字段用于归属，不自动代表额外的异质性。

ECMP和ProLet沿用原生转发，新增遥测不执行重路由。rich_rule、legacy_rule、hold、rich_ddqn共享相同遥测和执行接口。ProLet可显式固定之前独立验证集选出的4 us动态下界；原始默认下界1 us可回归，原始初始500 ns目的地超时不变。

## 单回合接口

使用 WSL `/home/sktgan/coflow-prolet-repro/rich-venv/bin/python` 运行：

```text
ns3_rich_episode.py /home/sktgan/coflow-prolet-repro/ns-3.19-rich
  --output <唯一目录> --policy rich_ddqn --model <模型.json>
  --scenario mixed_bursts --seed <trace seed> --exploration-seed <rng seed>
  --groups 8 --flows-per-group 4 --short-flows 64 --phase-us 8000
  --bandwidth-gbps 100 --payload-size-bytes 9000 --period-us 1000
  --observation-delay-us 1000 --delay-us 6000 --horizon-ms 200
  --budget 24 --min-remaining-bytes 2000000 --cooldown-us 3000
  --epsilon 0 --candidate-limit 32
```

策略：`fecmp|prolet|rich_ddqn|rich_rule|legacy_rule|hold`。规则额外参数 `--rule-threshold-ms` 和 `--legacy-gain-fraction`；ProLet参数 `--prolet-gap-us`。`--candidate-limit 4096` 可评估完整候选菜单规则基线，训练与teacher固定32，避免仅因菜单截断宣称RL优胜。

输出包含manifest/trace、binary和源码SHA、拓扑SHA、完整控制器配置、原始FCT/CCT、实际flow start、raw_observations.jsonl.gz、dispatch、actuations、decisions、prediction_checks。run.log不重复保存原始OBS，避免双份遥测。失败码、未完成数量、截断CCT与完成样本均值分开保留。

## 接入回归和实际成本

正式训练以前的诊断种子7793/7794不进入训练或测试。32条40–130 MB大流加64短流的7793混合场景，旧ECMP、旧HOLD、新ECMP与ext4输出的新ECMP的原始FCT逐字节相等，SHA256为 `08b161799739fcba1919921da1879c31385ceca1ca179ec4c6584e5a8e075957`。这支持新增采样未改变该场景的网络行为，并不等同于所有场景的形式证明。

该trace真实产生约243万次设备发包事件。旧二进制CPU17.454 s，新二进制CPU18.464 s；Windows盘输出wall21.76 s、ext4输出wall21.30 s。主要成本是包级模拟，不能通过省略真实数据量来掩饰。

相同物理trace的原生并发基准使用单线程BLAS：

| 并发数 | 一批wall | 吞吐折合秒/回合 | 回合/小时 | 每进程峰值RSS |
|---|---:|---:|---:|---:|
|4|30.344 s|7.586|475|约135 MB|
|8|31.406 s|3.926|917|约135 MB|

12份并发运行的FCT均与上述基准逐字节相等。其他场景、更多大流、训练更新和评估会改变总耗时，不能把该短测吞吐当作完成时间保证。

100 G/1 ms遥测延迟、50 G/4 ms遥测延迟的规则smoke均96/96完成。独立审计全部128个OBS及2422条候选的56维特征，最大重放误差2.22e-16；9次实际动作均按6 ms执行。队列、wire/ACK计数、端口重复字段、scope和预测后验一致。

debug56模型仅用于真实Q推理和IPC连通性，非训练后结果。epsilon0.3的7793诊断完成96/96，共7次提交、3次实际改路、4次因flow_done拒绝，覆盖了观测可行但执行时已完成的动作情况。正式效果必须由冻结后的独立训练/验证/测试给出。

归档：`results/ns3_rich_instrumentation_checks`；其中 `instrumentation_freeze.json` 保存最后接入SHA和ProLet默认/固定4 us回归。8worker吞吐和原生诊断完整目录也在此归档。

## 执行时预测与流之间的影响

预测跨度为 `观测到达时刻 - 原始采样时刻 + 控制延迟`。例如，10 ms采样的状态在12 ms收到，控制延迟6 ms，就要预测8 ms以后的状态；如果当前剩余30 MB、近期ACK速率为2 MB/ms，执行时估计剩余14 MB。首次采样没有速率时，不猜测已经发送了多少数据，而是采用零进展并显式标记缺测。

队列预测只用当前值与历史斜率，截断到0至9 MB。这是启发式预测，不是未来真实队列。`prediction_checks.jsonl`只评价实际选择的MOVE，并分别记录未来QP缺失、仿真结束前没有后续采样以及可测样本误差；不能将缺失的预测误差补零，不能声称这些样本代表所有候选动作。

`projected_metrics`根据共享链路上的剩余工作量、QP限速、源端和接收端共享接入瓶颈估计服务时间。ACK尚未确认的工作量已经包括队列中的部分字节，因此队列服务时间与剩余工作量服务时间取最大值，不重复相加。所有物理链路同速是本阶段假设；以后若使用异构链路，需要独立提供接入链路容量。没有路径且仍有剩余字节的流显式标记为不可达，并采用200 ms有限估计值，不能记成已完成。

每个迁移动作重新估计所有受影响任务组的最慢成员，计算组完成时间总和的预计变化。这样可以识别“当前流变快，但另一组最后一条流变慢”的动作。背景流不直接进入任务组目标，但仍占用共享链路。增量计算只是加速相同的数学估计；独立测试1054个随机迁移与全量重建一致，最大误差2.22e-16秒。

## 模型和学习口径

共享网络为 `56 → 128 → 64 → 1`，15,617个参数。原24维基础与历史信息之后，新增32维真实队列、端口利用率、ACK/发送速率、DCQCN alpha、观测年龄、执行时剩余量和跨组影响。没有额外固定规则加分，但输入中包含人工计算的领域特征，因此不能称为完全不依赖规则知识。该网络不是GNN。

三组对照为从零DDQN、只模仿规则的BC、相同BC初始化后继续DDQN。BC-only与BC+DDQN的初始模型文件逐字节相同。BC的真实教师回合和分类更新成本另列；BC+DDQN与从零DDQN的强化学习预算相同，不表示它们的总训练数据成本相同。BC分类后只平移输出层偏置，使示范选中动作的平均分数与训练示范回报均值对齐，所有动作排序保持不变。

正式奖励是实际任务组存活时间积分，按实际组数和10 ms归一化，折扣为1，无固定请求次数惩罚。未来完成事件只用于回报标签。验证要求：首次决策前常数项加全部回报，必须等于负的截断平均任务组完成时间除以10 ms，再减未完成惩罚。

为利用本机CPU，每个模型按三回合同步收集：三条独立真实轨迹共用同一行为模型快照，各自采用预先固定的探索率；收集结束后按回合索引依次进入回放池，每回合固定8次更新。两个DDQN组采用相同流程。每模型仍为240个真实回合、1,920次更新，三个训练种子全部保留。验证曲线使用预先确定的回合位置，最终统一使用240回合模型，不根据测试集选择种子或检查点。

训练配置、独立验证、同分布测试和分布外测试分别冻结。分布外实验改变带宽、流规模、负载组成或延迟；本阶段保持拓扑节点和连边结构，不宣称完成了跨拓扑泛化。全部模型种子在同一测试轨迹上的结果不能当作完全独立的流量样本。
