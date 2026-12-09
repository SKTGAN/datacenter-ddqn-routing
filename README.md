# 智算中心突发大流的任务组感知路径选择

基于动作掩码 Double DQN 的计算机网络课程项目。控制器观察流的传输进度、路径拥塞和任务组关系，决定保持当前分配，或者迁移一条流到另一条路径，目标是缩短整组通信的完成时间。

本仓库公开代码、训练模型、冻结配置、分阶段结果和答辩材料。实验批次截至 **2026-11-04**，公开整理日期为 **2026-12-09**。

## 当前结果

最新模型采用 `56 → 128 → 64 → 1` 共享动作评分网络，单网络有 **15,617** 个参数。两个隐藏层使用 ReLU。训练比较从零 DDQN、仅教师模仿的 BC，以及 BC 后继续 DDQN。

- 6 个 RL 模型，每个 240 回合、1,920 次参数更新，共 1,440 回合、11,520 次更新和 31,844 条实际决策转移。
- 120 个教师回合，形成 6,480 个决策菜单。3 个 BC 模型各训练 2,000 次更新。
- 完成 240 次固定模型验证和 104 次基线验证。6 个 RL 模型来自两条训练路线各 3 个随机种子，分别独立运行。

下表为相同 8 个固定验证案例的平均任务组完成时间 CCT，学习方法汇总 3 个训练种子。CCT 越低越好。

| 方法 | 平均 CCT / ms |
| --- | ---: |
| ECMP | 50.985 |
| 32 候选预测规则 | 47.623 |
| 完整候选预测规则 | 47.234 |
| BC-only | 47.486 |
| 从零 DDQN，240 回合 | 50.039 |
| BC + DDQN，240 回合 | 48.707 |

BC 初始化优于 ECMP，继续 RL 后出现退化。最新 56 维版本的独立测试（64 条）、分布外测试（48 条）和 ProLet 对照已在第二阶段完成：DDQN 在测试集上比教师规则慢 1.46 ms，原因是学习信号被探索噪声淹没；改用反事实回放 Q 学习（CF-Q）后，同一网络比教师规则快 0.41 ms（95% CI [+0.17, +0.69]）。详见 [v2 说明](rl_sdn_project/v2/README.md)。旧 24 维版本已有独立包级对照，需结合其单独的负载和实验协议解读。

![训练与验证曲线](rl_sdn_project/results/ns3_rich_run/figures/validation_curves.png)

详细结果见[阶段结果](rl_sdn_project/阶段结果_20261104.md)、[机器可读汇总](rl_sdn_project/results/ns3_rich_run/summary.json)和[验证曲线原始表](rl_sdn_project/results/ns3_rich_run/validation_curves_table.csv)。

## 从原型到包级实验

| 阶段 | 实验范围 | 验证内容 |
| --- | --- | --- |
| 两路径原型 | 4 主机、2 条路径，8 维 / 195 参数 | 状态读取、模型推理与转发执行 |
| 多流联合决策 | 48 组、1,386 流，流级仿真 | 组内等待、组间竞争、模型容量与强规则 |
| Mininet TCP | 8 主机、4 Spine、18 流 | 24 维冻结模型控制真实 Linux TCP / OVS |
| 旧版 ns-3 对照 | 128 主机、80 流，24 维 | 与 ECMP、规则及 ProLet 同平台比较 |
| 丰富状态训练 | 128 主机、96 流，56 维 | 队列、ACK、控制延迟、教师初始化与稳定性 |

## 目录与阅读入口

| 路径 | 内容 |
| --- | --- |
| [rl_sdn_project/](rl_sdn_project/) | Python 实现、C++ 遥测接口、检查脚本及复现文档 |
| [ns3_rich_controller.py](rl_sdn_project/ns3_rich_controller.py) | 状态特征、候选动作、执行时预测和教师规则 |
| [ns3_rich_learning.py](rl_sdn_project/ns3_rich_learning.py) | BC、经验回放、DDQN / Adam 和目标网络同步 |
| [ns3_rich_train.py](rl_sdn_project/ns3_rich_train.py) | 冻结协议、训练、验证和恢复 |
| [最新模型与结果](rl_sdn_project/results/ns3_rich_run/) | 6 个 RL 最终模型、3 个 BC、正式检查点和曲线 |
| [冻结源码](rl_sdn_project/results/ns3_rich_run/source_snapshot/) | 对应实验批次的原始实现快照 |
| [历史结果](rl_sdn_project/results/) | 两路径、流级、Mininet、旧包级与新版本分别保存 |
| [52 页答辩 PPT](outputs/智算中心DDQN_完整叙事与图解融合版.pptx) | 研究问题、方法原理、实验扩展与结果分析 |

## 环境与复现

项目的网络仿真运行于 Linux / WSL。Mininet 需要 Mininet、Open vSwitch 和系统权限。包级训练需要 ProLet 作者扩展的 ns-3 平台。原训练环境记录为 Python 3.12 与 NumPy 2.5.4，固定版本见[依赖文件](rl_sdn_project/requirements.txt)。

```bash
git clone https://github.com/SKTGAN/datacenter-ddqn-routing.git
cd datacenter-ddqn-routing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r rl_sdn_project/requirements.txt

# 只使用合成经历检查保存/恢复后的下一次 DDQN 更新
python rl_sdn_project/verify_ns3_rich_resume.py
```

早期 CPU 流级流程可单独检查，输出保存到新的目录。

```bash
python rl_sdn_project/reproduce.py --quick --output-dir runs/cpu-smoke
```

该快速流程用于检查早期代码入口。正式 56 维包级结果应按[平台重建](rl_sdn_project/NS3_RICH_REBUILD.md)、[实现与运行说明](rl_sdn_project/NS3_RICH_REPRO.md)以及[冻结协议](rl_sdn_project/results/ns3_rich_run/protocol.json)复现。

协议和历史文档保留了实验当时的绝对路径与来源哈希。换机器时在新的运行目录建立适配配置，并保留原批次，便于追踪环境变化。

## 公开文件范围

仓库保留 6 个 RL 最终模型、3 个 BC 模型、每个 RL 模型的第 0 / 60 / 120 / 180 / 240 回合检查点、恢复状态、训练和验证曲线、结果摘要、源码快照及平台补丁。

完整逐回合原始证据另存本地归档 `all_episode_evidence.tar.gz`，大小 **2,498,183,231 字节**。其 SHA-256 为 `5217d2370209ad7178f03144c173a35495db24405ad67f39b2a3d40c7a4ea8d1`。归档校验、63,141 个文件的原始清单和版本说明保留在结果目录，完整回合日志、80 批次行为快照、预编译运行包及 PyPy 分发包未纳入本次 Git 上传。部分深度重放脚本需要本地原始证据归档。

[PUBLIC_MANIFEST.json](PUBLIC_MANIFEST.json)记录这次公开文件的大小与 SHA-256。原实验清单可能描述外置证据，两个清单的范围不同。

## 相关工作与来源

- van Hasselt et al. *Deep Reinforcement Learning with Double Q-Learning*, AAAI 2016。[论文](https://doi.org/10.1609/aaai.v30i1.10295)
- Chowdhury and Stoica. *Coflow: A Networking Abstraction for Cluster Applications*, HotNets 2012。[论文](https://doi.org/10.1145/2390231.2390237)
- ProLet 作者公开平台用于包级对照，冻结提交为 `a365820d0857b55db44b2443852e4192cdbe7fe1`，其实现基于 ConWeave。[作者仓库](https://github.com/MUN-DML/prolet)

第三方组件及派生补丁遵循各自上游许可，来源和许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
