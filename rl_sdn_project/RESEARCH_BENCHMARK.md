# 智算中心选路：论文对照与实验计划

> **2026-11-04 最新实验入口：** [联合 DDQN 扩容与跨平台实测记录](E:/计算机网络/rl_sdn_project/JOINT_V2_EXPERIMENTS.md)。新增模型容量/历史/规则消融、真正的 ProLet 同平台比较、多流 DDQN Mininet 接入，以及共 450 个真实 ns-3 训练回合。最新目标对齐 DDQN 平均 CCT 为 18.140 ms，验证选出的强规则为 17.654 ms，尚无学习优于强规则的证据。下文保留前期各批次历史；此前约 6%–7% 的局部改善不能当作已超过强基线或 SOTA。新增 NumPy 训练与复现入口见最新记录，原标准库复跑脚本仍只覆盖旧阶段。

## 交付入口

本项目验证的不是「DDQN 必然优于规则」，而是在共享瓶颈、遥测延迟和换路预算下，哪些机制确实改善 coflow 完成时间。当前实现含 CPU 流级训练及独立评估、Mininet TCP/OpenFlow 在线验证，以及 ProLet 作者 ns-3 的同轨迹短跑。三类证据分开报告：不将 Mininet 秒级结果、流级毫秒结果和 RDMA 包级微秒结果混排，也不将规则的收益算给 DDQN。

```powershell
# 项目根目录，纯 Python 标准库；输出目录须为新目录
python rl_sdn_project/reproduce.py --quick --output-dir rl_sdn_project/results/check_quick
python rl_sdn_project/reproduce.py --output-dir rl_sdn_project/results/check_full
```

每个阶段保留命令、日志和 SHA-256；快速模式只检查链路是否可执行，默认模式才重跑多种子 CPU 实验。Mininet 使用 WSL、OVS、Python 3，复跑见本文对应章节；作者 ns-3 依赖和固定版本见 `PROLET_REPRO.md`。

交付验收采用以下边界：CPU 训练/评估可从源代码复现且训练与测试隔离；Mininet 使用接收端实收字节确认完成、按相同工作量和故障脚本比较规则；近期论文作者实现可在固定版本跑通短跑；结论明确区分同平台比较、初步趋势和未验证问题。DDQN 与 ProLet 的统一包级实现及优于近期论文的性能主张不在当前证据范围内。若某个策略未达到稳定优于强基线的条件，保留它的结果和复现方式即可，不将输赢作为实验是否完成的判定。

本地验收中的快速版和完整版清单分别在 `results/release_cpu_quick/manifest.json` 与 `results/release_cpu_full/manifest.json`。默认完整版的基线、新流 DDQN、联合换路 DDQN、预留规则四份逐轨迹数据均与归档逐条相同。

### 最终验收结果

| 检查 | 结果 | 归档 |
|---|---|---|
| 从零重跑 CPU 实验 | 7 个阶段通过，4 份核心逐轨迹数据与归档一致 | `results/release_cpu_full/manifest.json` |
| 原始结果一致性 | CPU 策略配对、训练更新、换路预算、Mininet 完成统计、ProLet 输入哈希与日志计数通过检查 | `python rl_sdn_project/check_results.py` |
| Mininet 预留条件下的评分复测 | 三个原条件按交替次序复跑，并加入留出的种子 41、400 ms 反馈、4 s 断链 | `results/mininet_release_paired.json` |
| 近期论文原实现 | 128 主机 ns-3 上，作者 ProLet 与 Flow-ECMP 复用相同输入，两批短跑均完成 | `PROLET_REPRO.md` |

最终 Mininet 复测：两边都预留 1 次额度，实际主动换路均为 2 次。逐流 → 组感知的较慢组 CCT 分别为 `13.79 → 12.25 s`（13）、`14.33 → 13.49 s`（29）、`13.61 → 12.48 s`（37）和 `13.94 → 11.92 s`（41），平均缩短 1.38 秒，全部流完成。只有种子 29 同时对齐了强制绕行次数；其余三组不能作为等总换路次数证据。固定双 Spine、小规模 TCP 场景的结果不代表生产环境普适收益。

交付结论：课程项目层面可演示并复现「基线拥塞 → 两路径 DDQN 推理下发 → 多流 DDQN 与强规则对照 → 真实 TCP 组感知与额度预留」。组感知＋预留适合作为本项目 Mininet 演示策略，逐流＋预留为直接对照；不能称其普遍最优。8×8 流级结果没有证实 DDQN 稳定胜过强规则。若扩展到论文级结论，尚需真实应用遥测或同一 ns-3 包级环境里的新模型、故障与重排语义对齐，以及更大规模工作负载；不应把这部分写成已完成。

## 论文与复现边界

| 工作 | 可借鉴的设置 | 本项目中的角色 |
|---|---|---|
| [Reunion, Computer Networks 2025](https://doi.org/10.1016/j.comnet.2025.111088)，[作者全文](https://ryanhuang1014.github.io/publications/reunion/reunion-cn25.pdf) | §4：8×8 leaf-spine，1:1 超售比，100 Gbit/s、1 μs 链路；跨机架 Ring AllReduce 通信模式、同步 2 GB 大流、尾部 FCT；对照 ECMP、CONGA、LetFlow、ConWeave | 同步大流、跨机架冲突及尾部指标的设计依据；流级模拟不能复现其 RoCEv2/flowlet 行为 |
| [SGLB, SIGCOMM 2025](https://doi.org/10.1145/3718958.3750527) | 真实智算集群中的全局拥塞感知和链路故障，依赖交换机 GLB 与 SyncMesh | 故障和反馈场景参考；不能把中央最小负载规则叫作 SGLB |
| [HRL-AR, JNCA 2026](https://doi.org/10.1016/j.jnca.2026.104493) | ns-3、对称与非对称拓扑、Data Mining/Hadoop 风格 coflow、截止期违约率；分层 GNN-PPO + DQN | 最接近的强化学习论文，作为方法与指标对照；未验证可运行的作者实现，不把简化 DQN 当作复现 |
| [ProLet, APNet 2026](https://conferences.sigcomm.org/events/apnet2026/accept.php)，[作者 ns-3 代码](https://github.com/MUN-DML/prolet) | 仓库提供 128 主机、100G、2:1 超售 Leaf–Spine 及 k=8 Fat-tree 配置，以及图 3 的部分复现脚本；代码基于 [ConWeave](https://github.com/conweave-project/conweave-ns3) | 优先验证的公开前沿基线；先复跑作者配置，然后在同一个 ns-3 实现接入自己的选路，不能与 Python/Mininet 数字直接排名 |

## 主问题与公平协议

问题：多个同步通信任务争用共享链路、遥测滞后且链路退化时，能否在固定重路由预算下，比强规则更快完成整组通信？Coflow 完成时间（CCT）从组到达到最后一条成员流完成，不能用平均 FCT 替代。

1. **拓扑与负载。** 8 Leaf × 8 Spine 为起点。运行重叠的跨机架同步大流组和背景短流；分别测试均衡、热点、容量降级、完全断链。后续加入间歇微突发和持续热点、报告延迟、强度和持续时间的独立扫描。合成 trace 只称为 collective-like，不称真实训练或完整 AllReduce。
2. **动作。** 相同的可用路径集、遥测延迟和选路时机；同一调度粒度下比较 ECMP、共享瓶颈感知的贪心、带滞回和换路预算的贪心，以及 DDQN。强规则也应能看见可用的 coflow 元数据。规则和 Agent 使用同一安全掩码（单独做有无掩码消融时除外）。
3. **模型。** 旧 8→16→3 模型只懂两路的保持/A/B，不能直接用于八条候选路径。改成共享的路径打分网络 `Q(流状态, coflow状态, 候选路径状态)`；加入剩余字节、coflow 进度、链路负载趋势、剩余带宽和故障状态。用共享打分避免把路径 A/B 的标签学成偏好。训练时不允许读取未来到达或故障；有截止期时应对各策略公开相同截止期。
4. **评价。** 主指标 P95 CCT，同时报告 P95 短流 FCT、吞吐、超时/未完成率、换路次数、决策成本。明确未完成流处理，禁止只统计成功完成而隐藏超时。使用同一测试轨迹配对对比、训练/调参/测试分离，多种子给置信区间；阈值只能在验证集选。以相同换路预算比较，或报告 CCT–切换开销曲线。只在有足够证据的场景声称改善。
5. **分层验证。** Python 流级模型先筛场景与算法；Mininet 留作流表下发与在线重路由验证；要声称优于 ProLet 等细粒度 RDMA 方案，必须在可比较的 ns-3 包级/RDMA 仿真中同台测量，交代 flow/flowlet 粒度、反馈和重排序成本。不能将不同论文的提升百分比横向相减。

可预注册的成功条件：在独立测试中，相同换路预算下 P95 CCT 的配对改善可信，同时短流尾部和未完成率没有明显恶化。若共享瓶颈感知规则已经足够强，则报告 DDQN 不占优，并分析原因，而不是调整测试集直到 Agent 赢。

## 已跑通的多流基准

`python rl_sdn_project/coflow_benchmark.py` 运行 10 个配对种子。每条轨迹有 16 组四端同步 All-to-All 型 coflow（192 条成员流）、250 条短流与 20 条长背景流，共 462 条有限大小的流。故障场景加入断链和容量降级。路由策略使用同一传输模型，在到达和故障修复时决策。结果写入 `results/coflow_benchmark.json`。

| 场景 | ECMP：P95 FCT / P95 CCT | 共享瓶颈贪心：P95 FCT / P95 CCT |
|---|---:|---:|
| 正常 | 274 / 448 ms | 123 / 156 ms |
| 故障与降级 | 280 / 472 ms | 126 / 162 ms |

表中为每种子的分位数再取均值；单次 16 个 coflow 的 nearest-rank P95 实际等于该次的最大值。此次未完成数均为 0。这是流级模型，时间步内近似等分瓶颈，可能低估可利用带宽；没有包级队列、RoCE、重排序，也不做健康路径的主动改路。该表只比较原始两种基线，后续结果见下文。

配对结果可以用 `python rl_sdn_project/paired_analysis.py rl_sdn_project/results/coflow_benchmark.json ecmp greedy p95_cct_ms p95_fct_ms unfinished_coflows` 汇总。脚本按场景、测试轨迹和训练种子匹配策略，先在同一轨迹内合并训练种子，再对测试轨迹重采样；区间衡量所选模型与测试分布下的轨迹波动，不包含独立训练的额外不确定性。CCT、FCT 等时间指标的差值为候选减基线，负值代表缩短。仍有未完成组时，单独报告未完成数；不能把完成组的尾部值当成全组尾部值。

## 已完成：DDQN 接入和主动换路

```powershell
python rl_sdn_project/coflow_ddqn.py
python rl_sdn_project/coflow_ddqn.py --guard-existing rl_sdn_project/results/coflow_ddqn.json --output rl_sdn_project/results/coflow_ddqn_guard.json
python rl_sdn_project/coflow_active.py --active-train 18 --checkpoint rl_sdn_project/results/coflow_ddqn.json --training-seed 7
```

第一条命令使用 3 个训练种子，每个 24 回合，以共享网络为各候选路径打分；同一套策略执行新流分配和故障绕行。评估 10 条独立配对轨迹。正常场景 DDQN 尾部 CCT 为 171.3 ms，对比强贪心 156 ms；故障场景 181.7 ms 对 162 ms（配对差值 +19.7 ms，按轨迹 bootstrap 95% 区间 +10 至 +31 ms）。验证集选择贪心回退阈值后，故障场景仍为 164.3 ms，没有超过贪心。模型权重与逐轨迹结果保存在 `results/coflow_ddqn*.json`。

主动换路用 48 个 coflow、1386 条流组成一条轨迹，分别跑短扰动、持续热点、混合故障；负载遥测滞后 20 ms，断链通过即时安全掩码获知，主动换路上限 24 次，强制绕行另计。预测滞回规则提名可能值得移动的流，主动 DDQN 对被提名的流决定保持或改路，并独立训练 3 个种子（7/13/29，每个 18 回合）。主动候选有相同的冷却、阈值、可行路径限制和仿真迁移代价；这是规则提名加学习决策。当前特征中的组进度是已入网成员比例，不能当作已交付字节比例。按训练种子平均后，短扰动 275 对 274 ms、持续热点 273.7 对 275 ms、混合故障均为 286 ms。两种主动策略均用完 24 次换路，无未完成组；各场景配对区间均触及或包含 0，未证实稳定优势。使用 `--training-seed 13 --output rl_sdn_project/results/coflow_active_seed13.json` 等选项可复跑其他种子。

复现配对表：`python rl_sdn_project/paired_analysis.py rl_sdn_project/results/coflow_active.json forecast_hysteresis active_ddqn p95_cct_ms p95_short_fct_ms voluntary_moves unfinished_coflows --extra-input rl_sdn_project/results/coflow_active_seed13.json --extra-input rl_sdn_project/results/coflow_active_seed29.json`。

## ns-3 流量与指标对接

`export_prolet_trace.py <作者的 128 主机拓扑文件> <输出 trace>` 将跨机架合成流映射到作者拓扑中的主机，输出 ns-3 流量文件和包含组 ID 的清单。缩小载荷和时间的 smoke 可加 `--size-scale 0.01 --time-scale 0.001`，只用于验证流程。`summarize_prolet_trace.py <manifest> <作者 FCT 日志>` 重建成组完成时间，并单独统计未完成流/组。这个桥只对齐输入工作负载及指标，不移植 DDQN，也不把流级结果等同于 ns-3 的 RDMA 数据。

已在 WSL 编译并运行作者 C++ 实现（提交 `a365820d0857b55db44b2443852e4192cdbe7fe1`），两策略分别复用同一份带 SHA-256 的输入、同样的 128 主机/100G 拓扑和 DCQCN/PFC。作者 AliStorage 轨迹的 1,000 条前缀中，FECMP / ProLet P99 FCT 为 **180.769 / 154.341 μs**，均全部完成。462 条缩放版合成 coflow 中，两者 P95 CCT 为 **1.071 / 1.099 ms**，均完成全部 16 组。两项是短规模单轨迹验证，不是完整论文图复现，也不能从这两项判定谁普遍更好。

复跑命令（输出目录须为新目录）：

```sh
python3 rl_sdn_project/prolet_smoke.py <已构建的作者仓库目录> --stock-rows 1000 --output <新输出目录>
python3 rl_sdn_project/prolet_smoke.py <已构建的作者仓库目录> --trace rl_sdn_project/results/prolet_coflow_seed0_smoke.txt --output <另一个新输出目录>
```

原始运行日志见 `results/prolet_smoke_run/` 和 `results/prolet_coflow_ns3_smoke/`。下一阶段若要做 DDQN 与 ProLet 同台对比，需要在作者 ns-3 模型增加与训练状态对齐的遥测、流级选路钩子、换路与重排序代价；本次没有把 DDQN 的 Python 流级成绩跨平台排进去。

## 优化前诊断：预算和观测滞后

`python rl_sdn_project/coflow_budget_sweep.py` 使用六条专用诊断轨迹（种子 2000–2005），在三种场景下扫描旧预测滞回规则的遥测滞后（0/20/60 ms）和主动换路预算（0/6/12/24）。固定轨迹比较，不用于选择新版模型的最终测试结果。以下为旧规则在 0 和 24 次预算下的每轨迹 P95 CCT 均值：

| 观测滞后 | 短扰动（0 → 24） | 持续热点（0 → 24） | 混合故障（0 → 24） |
|---|---:|---:|---:|
| 20 ms | 283.3 → 280.0 ms | 278.3 → 276.7 ms | 291.7 → 288.3 ms |
| 60 ms | 320.0 → 326.7 ms | 390.0 → 343.3 ms | 408.3 → 355.0 ms |

这组诊断支持把遥测滞后作为压力轴：延迟 20 ms 时多挪流的收益有限；60 ms 时热点和混合场景可受益，短扰动却可能受损。不能将诊断轨迹上的变化归功于新版 Agent。

## 联合选择：哪条流、换到哪条路

运行 `python rl_sdn_project/coflow_joint.py`。每步允许从至多 12 个通过同样筛选的 `(流, 路径)` 候选中选择；DDQN 还可保持不动。强规则根据预计整组尾部改善、单流收益和迁移代价排序，无候选达到阈值时保持。两者共享入网/故障绕行规则、24 次主动换路预算和三步冷却。修正旧遥测外推中的流量账：从各自的延迟快照扣除该流当时的贡献，并反映控制器已知的路由更新。两种策略都假设可获得实时的应用流剩余字节；链路负载及容量观测依然延迟，链路断开通过即时安全信号获知。这里只在流级仿真中验证这些条件。

3 个模型种子各训练 18 回合，20/60 ms 两档分别测试相同的 10 条留出轨迹（3000–3009）。两种主动策略均用满 24 次换路，未完成组均为 0。60 ms 混合故障 P95 CCT：旧预测滞回 388 ms，新版不主动换路 232 ms，组感知规则 202 ms，联合 DDQN 205.3 ms（相对新规则差 +3.3 ms，配对区间约 −0.7 至 +9.7 ms）。旧版同轨迹日志见 `results/coflow_joint_legacy_6.json`；旧到新的变化混合了状态账本修正和策略改动，不是强化学习的净收益。六个场景的 DDQN 对新规则区间均触及或包含 0。

结果 `results/coflow_joint.json` 记录逐轨迹数据、模型和换路时间；`results/coflow_joint_paired.json` 记录配对统计。另验证预算 0 时与仅入网模式一致，预算 2 时不会越限。联合 DDQN 尚未移植到 Mininet 或 ProLet ns-3；组感知规则的 Mininet 验证见下文。

### 低预算压力测试

把总预算降至 6 次后，旧的集中预算在所有评估轨迹中都于第一个 100 步用完。新增 `--pace-ticks 100`：每 100 步释放一份额度，未用额度可结转；保持相同总预算和强制故障绕行规则。两种预算下 DDQN 分别独立训练，仍用原来的 10 条留出轨迹及 3 个模型种子。复跑：

```powershell
python rl_sdn_project/coflow_joint.py --budget 6 --output rl_sdn_project/results/coflow_joint_budget6.json
python rl_sdn_project/coflow_joint.py --budget 6 --pace-ticks 100 --output rl_sdn_project/results/coflow_joint_budget6_paced.json
```

60 ms 混合故障：组感知规则由 239 降到 233 ms，DDQN 由 235.7 降到 226.7 ms，仅入网基线为 232 ms。分段预算下 DDQN 相对规则差值 −6.3 ms（配对区间 −14 至 +1 ms），尚未证实稳定优势。持续热点中分段 DDQN 为 217.7 ms、规则 224 ms，配对区间约 −12.7 至 0 ms，且短流尾部略慢。这是与固定阶段长度对齐的探索性压力测试，不能假定实际业务也有同样的阶段长度。

## Mininet：真实 TCP 进度驱动组感知规则

在 4 主机双 Spine 拓扑运行两组重叠 coflow（共 6 条有限字节 TCP 流），外加一条背景流。接收进程每约 50 ms 报告实际收到的字节，控制端每 250 ms 决策并使用至少 250 ms 前的进度报告；到达、2 s 断开 B、4.5 s 恢复 B 的脚本相同。按地址与 TCP 端口隔离各流，切换时更新并读回验证入口流表。逐流规则按单流的预计收益排序，组感知规则则计入组内最慢成员的预计完成时间。两者每轮最多主动换路 8 次；故障强制绕行另计。

```powershell
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/mininet_coflow.py --policy flow --seed 7
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/mininet_coflow.py --policy group --seed 7
python rl_sdn_project/summarize_mininet_coflow.py rl_sdn_project/results/mininet_coflow_flow_7.json rl_sdn_project/results/mininet_coflow_group_7.json
```

接收满预定字节才记完成。CCT 为该组最早发送启动到最晚接收完成；每轮只有两组，所以报告较慢一组的 CCT，不用 P95 标签。Mininet 用 TCP 和真实流表，规模、反馈时间和传输层都与 8×8 流级实验不同，不能横向比较绝对耗时。

WSL 实跑 3 个配对种子（7/13/29）；逐流 → 组感知的较慢组 CCT 为 14.10 → 11.79、14.19 → 11.74、14.92 → 11.88 秒，平均缩短 2.60 秒（约 18%）。均无未完成流，但组感知每轮多 1–2 次主动换路、1 次强制换路；种子 29 的 g0 反而慢约 0.45 秒。这是固定故障场景的初步组尾部改善，不能归因于学习或推广到等实际换路次数的条件。配对结果见 `results/mininet_coflow_paired.json`。

### Mininet：反馈延迟、断链时机与低预算

种子 7，反馈进度延迟 250/750 ms，B 路径在 2/5 s 断开、2.5 s 后恢复，四个条件均使用主动预算 2 次；额外在早断链、250 ms 下跑预算 0 的锚点。延迟施加于接收进度，不施加于断链状态通知。每条件两种策略共用相同的流量和事件时间表，按条件交替执行顺序。主动换路与故障绕行分别计数；相同主动次数不保证相同总次数。按观测到的实际次数分组仅是描述性分析，不能控制策略对断链前路径分布的影响。

```powershell
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/mininet_coflow_sweep.py --zero-anchor --output-dir /mnt/e/计算机网络/rl_sdn_project/results/mininet_sweep_repeat
$logs = Get-ChildItem rl_sdn_project/results/mininet_sweep_repeat -File -Filter 'mininet_sweep_*.json'
python rl_sdn_project/summarize_mininet_coflow.py @($logs.FullName)
```

四个低预算条件均完成，逐流 → 组感知的较慢组 CCT 为：早断 250 ms `11.115 → 13.185 s`，早断 750 ms `12.671 → 14.571 s`，晚断 250 ms `12.087 → 16.313 s`，晚断 750 ms `12.559 → 11.890 s`。实际主动换路均为 2 次，组感知在四个条件中有一个更快，平均慢 1.882 s。晚断 250 ms 是唯一主动/强制换路都同数的条件（各 2/3 次），组感知慢 4.227 s。零主动换路锚点为 17.515 / 17.307 s；两侧无主动决策差别，此差值可视为该次运行波动的示例，不是方差估计。五个配对都无未完成组。日志显示两个早断条件下组感知先主动把一条流挪到 B，B 断开后又被强制挪回，损耗一次主动额度；这提示改进预算分配，但不能由单种子推出普遍因果结论。见 `results/mininet_paired_sweep.json`。

### 保留一笔换路额度

预算为 2 时，保留第 2 次主动换路，直到实际观测到某条故障链路恢复。策略不读取故障日程；强制绕行另计。流级模拟另测“满 1 秒且没有断链也可释放”以免无故障时一直冻结额度。`python rl_sdn_project/coflow_reserve_sweep.py` 用 10 个新种子、三场景、两档遥测延迟，共 180 次运行：严格保留版六个场景的平均 P95 CCT 均与不保留相同，无断链场景平均少一次主动换路；带超时版只在 60 ms 持续热点场景观察到均值缩短 5 ms，其余均值不变。详见 `results/coflow_reserve_sweep.json` 与 `results/coflow_reserve_timeout_paired.json`。

Mininet 可通过 `mininet_coflow.py --policy group_reserve --budget 2 --fault-at 5 --restore-at 7.5 --delay .25 --seed 13` 复跑，对照使用 `--policy group`。两组晚断链对照中，预留确实改变了换路序列，较慢组 CCT 分别缩短 3.81 和 4.78 秒；两个早断链对照执行相同的流/路径动作序列，差值却为 +2.78 和 −0.14 秒，提示单次运行噪声不可忽略。结果见 `results/mininet_reserve_paired.json`。250 ms 固定于种子 13、750 ms 固定于种子 29，本批不能单独估计延迟效应。

种子 13 的早断链 250 ms 条件额外跑了两次同策略 A/A，对照动作签名相同，较慢组 CCT 仍相差约 0.76 秒（13.961 对 13.200）。应保留原始重复数据，不能用单轮结果解释小差异。批跑工具 `mininet_reserve_sweep.py` 支持独立设置种子、延迟、断链时刻和重复次数；保持串行以免 Mininet 拓扑互相干扰。例如：

交叉复测增加了种子 13/750 ms 和种子 29/250 ms 的 5 s 断链，以及种子 37/500 ms 的 3.5 s 断链，分别缩短 3.05、6.06、5.88 秒。七个配对全部完成，两边主动次数都为 2。五个 3.5/5 s 断链配对全部更快（平均缩短 4.71 秒）；这是共享固定拓扑和应用模式的压力测试，不代表任意故障时序均有优势，也未直接对比逐流规则。原始日志 `results/mininet_reserved_*.json`，合并结果 `results/mininet_reserve_paired.json`。

```powershell
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/mininet_reserve_sweep.py --seeds 13 29 --delays .25 .75 --fault-times 5 --repeats 2 --output-dir /mnt/e/计算机网络/rl_sdn_project/results/reserve_replication
$logs = Get-ChildItem rl_sdn_project/results/reserve_replication -File -Filter '*.json'
python rl_sdn_project/summarize_mininet_coflow.py @($logs.FullName) --baseline group --candidate group_reserve
```

### 拆分组感知与预算预留

新增 `flow_reserve`，使用与 `group_reserve` 完全相同的恢复后释放条件，候选仍按单流预计收益排序。四策略批跑用 `mininet_reserve_sweep.py --comparison factorial`，使用 `mininet_factorial.py` 验证同一单元的流量和故障脚本，并报告每个策略的最慢组 CCT 和实际换路数。Mininet 单次耗时仍受 TCP 和主机调度波动影响。

流级压力测试 `python rl_sdn_project/coflow_reserve_sweep.py --factorial --seed 4300 --output rl_sdn_project/results/coflow_reserve_factorial.json` 共 240 次运行。两边都预留时，组感知相对逐流在五个场景的平均 P95 CCT 差为 0，在 60 ms 混合故障慢 1 ms（配对区间 0 至 3 ms）；没有观察到组感知优势。它是另一套流级仿真，不能替代 Mininet 对照。

Mininet 四策略从头复跑 12 次。种子 13、29、37 下，逐流 / 逐流预留 / 组感知 / 组感知预留的较慢组 CCT 分别为 `13.58/13.27/11.45/11.77 s`、`13.10/12.17/10.77/11.09 s`、`12.47/13.18/16.92/12.66 s`。全完成且实际主动换路均为 2 次；预留条件下组感知每轮多一次强制绕行。组感知＋预留相对逐流＋预留均更快，但对照最简单的逐流，第三组略慢；预留对组感知的边际收益也随条件改变。此批各条件只跑一次，种子、延迟和故障时机未全交叉。见 `results/mininet_factorial_summary.json`。

## 本次答辩补充实验

本节补充 2026-11-04 扩充答辩材料时实际执行的强化学习实验。前文“最终验收结果”对应补充实验之前的归档，联合 DDQN 当时只训练 18 回合。以下保留旧结果，增加训练预算诊断及冻结模型的新留出集评估。新数据支持在两种高遥测延迟场景中观察到平均改善，同时暴露出明显的训练种子差异。

### 两路径消融与验证曲线

使用原有两路径环境，独立训练种子 7、13、29，每个变体训练 180 回合、每回合 60 步。新增普通 DQN 对照，只将 Double Q 的目标计算替换成目标网络取最大值。模型仍为 8→16→3，共 195 个参数，每个模型执行 3579 次学习更新。验证轨迹为奇数种子 80000001–80000019，共 10 条。测试轨迹为奇数种子 90000001–90000079，共 40 条，各模型共用同一测试集。验证曲线每 30 回合记录一次，不据此选择 checkpoint，统一测试第 180 回合的模型。

故障场景的三训练种子均值中，普通 DDQN 每回合有 1.15 次无效动作，带掩码版本均为 0。加入换路惩罚后，Masked-DDQN 的换路次数由 16.7417 降到 7.8667，但有效吞吐由 7.1440 降至 7.0205 Mbit/s，最小利用率规则为 7.2781 Mbit/s。该结果展示了换路代价与吞吐之间的取舍。

本次执行入口如下。逐种子结果和模型在 `results/defense_rl_evidence/seed_7.json`、`seed_13.json`、`seed_29.json`，汇总、验证曲线及配对统计在同目录 `summary.json`。

```powershell
foreach ($trainingSeed in 7, 13, 29) {
    python rl_sdn_project/results/defense_rl_evidence/run_evidence.py --seed $trainingSeed
}
python rl_sdn_project/results/defense_rl_evidence/summarize_evidence.py
```

另以原两路径 checkpoint 重建动态 Mininet 的全部 24 次观测输入，重新计算的 Q 值与日志最大误差为 0，24 次路径选择均一致。核验记录见 `results/defense_rl_evidence/online_q_verification.json`，包含 checkpoint 和动态日志的 SHA-256、逐次特征、可行动作与输出。

### 联合 DDQN 的训练预算诊断

事先固定将训练预算由 18 增至 180 回合，保持网络结构、奖励、候选规则、24 次主动换路预算和三个训练种子 7、13、29。执行命令如下。

```powershell
python rl_sdn_project/coflow_joint.py --train 180 --test 10 --train-seeds 7 13 29 --output rl_sdn_project/results/defense_rl_evidence/joint_train180.json
```

训练和原测试集诊断共用时 113.91 秒。三模型分别执行 1613、1615、4535 次学习更新。原测试集仍为 3000–3009，全部规则与仅入网基线逐行等于旧归档，因这些测试轨迹此前已检查，归类为训练预算诊断。60 ms 持续热点的 DDQN 均值由 195.67 降至 187.00 ms，60 ms 混合故障由 205.33 降至 198.67 ms。完整权重与运行在 `joint_train180.json`，对照统计在 `joint_train180_summary.json`，命令和耗时在 `joint_train180_run.json`，标准输出在 `joint_train180.log`，均位于 `results/defense_rl_evidence/`。

### 冻结模型的一次新留出集评估

固定上述全部三个模型后，使用此前未出现过的测试种子 5000–5019，一次运行三场景、两档遥测延迟，对比仅入网、组感知规则以及三个 DDQN 模型，共 600 条运行。评估时不更新权重，不进行模型选择，前后校验 checkpoint 哈希相同。执行耗时 51.34 秒。下表为各轨迹 P95 CCT 的均值，DDQN 列再对三个训练种子平均，单位均为 ms。

| 场景 | 仅入网 | 组感知规则 | 联合 DDQN | DDQN 减规则的 95% 配对区间 |
|---|---:|---:|---:|---:|
| 短扰动，20 ms 遥测延迟 | 155.50 | 153.50 | 153.17 | −1.83 至 +1.17 |
| 短扰动，60 ms 遥测延迟 | 155.00 | 153.50 | 153.83 | −0.67 至 +1.50 |
| 持续热点，20 ms 遥测延迟 | 156.50 | 156.00 | 155.17 | −1.83 至 0 |
| 持续热点，60 ms 遥测延迟 | 234.00 | 203.00 | 190.83 | −19.00 至 −5.83 |
| 混合故障，20 ms 遥测延迟 | 163.50 | 162.50 | 161.50 | −4.33 至 +1.33 |
| 混合故障，60 ms 遥测延迟 | 237.00 | 216.50 | 201.50 | −22.50 至 −7.50 |

60 ms 持续热点和混合故障中，三模型平均 CCT 相对规则分别缩短约 5.99% 和 6.93%，实际主动换路次数从 24 降至 18.95 和 19.57，短流 P95 FCT 均为 20 ms。全部策略、全部条件的未完成流与未完成组均为 0。其他四个条件的区间触及或包含 0。

训练种子差异较大。60 ms 持续热点中，种子 7、13、29 分别为 204.5、204.0、164.0 ms，混合故障分别为 217.0、216.5、171.0 ms。种子 29 的平均主动换路次数分别为 8.85 和 10.70，其余两个模型仍用满 24 次。该批收益主要来自其中一个模型学会保持原路，尚不足以确认独立训练能稳定获得相同收益。所有模型均保留并纳入平均值。

配对区间先在同一测试轨迹内平均三个冻结模型，再对 20 条配对轨迹进行 5000 次 bootstrap，重采样随机种子固定为 418。它衡量这三个模型在当前流量分布下的轨迹不确定性，不包含独立重训的不确定性，也未对六个条件做多重比较校正。新增结果支持这两个流级场景中的条件性平均改善，未提供优于 ProLet、Reunion、SGLB 或 HRL-AR 的同平台证据。

原始数据与统计分别为 `results/defense_rl_evidence/joint_train180_holdout.json` 和 `joint_train180_holdout_summary.json`。执行入口如下。

```powershell
python rl_sdn_project/results/defense_rl_evidence/evaluate_joint_holdout.py
```

该脚本会检查测试种子未被已有运行使用，并拒绝覆盖留出结果。以上为本次实际运行命令。再次复现应在独立项目副本保留相同源码、脚本和 `joint_train180.json`，维持目录层级，保留当前归档作为对照，不把重复测试重新称为新留出集。
