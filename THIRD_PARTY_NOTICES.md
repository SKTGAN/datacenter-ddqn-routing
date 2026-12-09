# 第三方来源与许可

本项目的包级实验基于 MUN-DML / ProLet，并使用其扩展的 ns-3.19 网络模拟器。ProLet 作者仓库说明其实现基于 ConWeave。

- 上游仓库 https://github.com/MUN-DML/prolet
- 本轮冻结提交 `a365820d0857b55db44b2443852e4192cdbe7fe1`
- 上游许可 GPL-2.0，原文保存在 `third_party/ProLet-LICENSE`。
- 本仓库的 `rl_sdn_project/results/ns3_rich_run/rebuild_sources/author_to_rich_full.patch` 为相对此提交的完整平台修改差异。适用上游许可的代码及其修改继续遵守该许可。

平台、传输协议和第三方算法归其原作者。项目增加了学习控制接口、遥测、候选特征、训练调度和实验分析。源码头部、固定版本与原作者版权声明保留在相应文件中。

本次公开未为其余原创代码另行指定统一许可证。第三方依赖应从其官方发行渠道安装，分别遵循对应许可。
