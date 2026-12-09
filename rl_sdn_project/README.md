> 公开仓库入口及最新版52页PPT见[仓库首页](../README.md)。下文保留2026-11-04阶段记录。

# 智算中心突发大流路径选择：代码与阶段结果

更新日期：2026-11-04。本轮按当前成果收尾，没有继续启动实验。

先读 [阶段结果](阶段结果_20261104.md) 和 [更新说明](更新说明_20261104.md)。答辩稿已在原37页基础上更新为49页，位于上一级 `outputs` 目录。

## 当前做到哪里

- 联合Agent已接入Mininet和作者ns-3平台；Mininet联合实验使用前期24维模型，本轮56维模型完成的是包级训练与验证。
- 6个RL模型各完成240回合，共1,440回合、11,520次更新、31,844条真实决策转移。另有120回合教师示范和3个BC模型。
- 完成240次模型验证和104次基线验证（其中规则96次、ECMP8次）；新模型独立测试与分布外测试未运行。
- 当前验证中，继续RL没有优于纯BC或强规则。不能宣称新模型超过ProLet或其他论文算法。

## 代码入口

| 功能 | 文件 |
|---|---|
| 状态、候选动作、执行时预测 | [ns3_rich_controller.py](ns3_rich_controller.py) |
| 56→128→64→1共享评分网络 | [ns3_rich_policy.py](ns3_rich_policy.py) |
| BC与Double DQN更新 | [ns3_rich_learning.py](ns3_rich_learning.py) |
| 训练与固定验证调度 | [ns3_rich_train.py](ns3_rich_train.py) |
| 单回合运行与指标 | [ns3_rich_episode.py](ns3_rich_episode.py) |
| ns-3真实采样与执行 | [ns3_rich_observer.inc](ns3_rich_observer.inc) |
| 平台重建 | [NS3_RICH_REBUILD.md](NS3_RICH_REBUILD.md) |
| 运行与复查说明 | [NS3_RICH_REPRO.md](NS3_RICH_REPRO.md) |

## 已保存结果

[结果目录](results/ns3_rich_run)包含模型、检查点、训练曲线、验证CSV、配置和冻结源码。先看 [RESULTS.md](results/ns3_rich_run/RESULTS.md)，详细状态以 [summary.json](results/ns3_rich_run/summary.json) 为准。

轻量交付ZIP包含代码和模型；约2.50GB的完整原始证据另存为 `results/ns3_rich_run/all_episode_evidence.tar.gz`，文件清单和校验结果见 [ARCHIVE.json](results/ns3_rich_run/ARCHIVE.json)。历史实验单独保留，不与当前56维验证混合排名。

本目录入口用于查阅与复现；不会自动开始训练。若之后恢复实验，先阅读结果目录的 [RESUME.md](results/ns3_rich_run/RESUME.md)，继续使用冻结配置和数据划分。
