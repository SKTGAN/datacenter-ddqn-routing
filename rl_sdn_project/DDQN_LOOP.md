# 两路径 DDQN 最小闭环

## Mininet 接入

### 运行中故障与负载转移

在 PowerShell 里运行：

```powershell
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/dynamic_mininet.py --policy ddqn
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/dynamic_mininet.py --policy rule
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/dynamic_mininet.py --policy hysteresis
```

每次使用同一张双 Spine 拓扑、两条 8 Mbit/s UDP 流和约 24 秒的决策时段。脚本按固定时刻断开并恢复 B、把背景流移到 B、断开并恢复 A，再把背景流移回 A。受控流在同一次 iperf3 会话里持续发送，每秒根据新采样重新选路。背景负载从其专用入口端口单独采集，不把受控流重复计入。带阈值的规则只有预计背景负载差达到 2 Mbit/s 才主动换路，原路径故障时不等待阈值。

两条路径的中间规则预先安装，换路时只更新并验证两个方向的入口流表。`results/mininet_dynamic_<policy>.json` 记录事件时间、观测状态、选路、换路次数、iperf3 接收端分时数据及全程吞吐和丢包。`fault_to_rule_verified_s` 是故障注入后到备用路径流表读回验证的时间，包含采样等待，不等同于应用数据恢复时间。这组运行中切换仍是离线训练、在线推理，不依赖 Ryu。

### 单次新流入网

从 Windows PowerShell 执行以下命令（Ubuntu WSL 内需要 Mininet、OVS 和 iperf3，OVS 服务需要运行）：

```powershell
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/least_utilization_demo.py --policy ddqn
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/least_utilization_demo.py --policy rule
wsl -d Ubuntu -u root -- python3 /mnt/e/计算机网络/rl_sdn_project/least_utilization_demo.py --policy ddqn --fail-idle-path
```

脚本在新流启动前取两轮 OVS 端口计数，以训练时相同的特征顺序构造输入；用训练好的 `Masked-DDQN+Switch` 权重推理，屏蔽不可达路径，然后通过 `ovs-ofctl` 安装正反向规则。结果分别存入 `results/mininet_ddqn.json`、`results/mininet_rule.json` 和 `results/mininet_ddqn_path_b_down.json`，包含端口速率、可用路径、Q 值、实际选路和 iperf3 指标。`--checkpoint` 可指定另一份兼容的训练结果文件（使用 WSL 路径）。

接入范围是单次新流入网决策。当前没有在线训练、运行中重选路径或 Ryu 控制器；换路惩罚的效果仍以离散仿真实验为准。Mininet 的背景负载由 OVS 端口字节计数估算，包含链路开销，与离散仿真的速率不完全相同。

## 离散仿真与训练

在项目根目录运行 `python rl_sdn_project/ddqn_loop.py`。仅依赖 Python 标准库；不需要 GPU、Mininet 或 Ryu。默认将每组评估的逐回合数据、汇总值和训练后的网络权重写入 `rl_sdn_project/results/ddqn_loop.json`。另跑随机种子时可使用 `--seed 8 --output rl_sdn_project/results/ddqn_loop_seed8.json`，保留原结果。

环境按时间步模拟两个 10 Mbit/s 瓶颈、8 Mbit/s 的受控流、波动背景流量与链路故障。输入是当前背景负载、容量、最近一次负载变化和当前路径。动作是保持、走 A、走 B；尚未分配时不能保持。两条路径全断时保留路由状态，并记该时间步无交付。普通 DDQN 如果请求使用故障链路，该步记无交付及一次无效动作，不安装无效路由。

DDQN 使用 8→16→3 小网络、经验回放和目标网络：在线网络选下一动作，目标网络评估该动作。启用动作掩码时，故障路径在执行和训练目标中都被排除。带切换惩罚版本的奖励为 `有效吞吐 / 需求速率 - 丢包比例 - 0.20 × 是否换路`；首次选路不计切换。

三种 DDQN 分别训练。四种策略使用相同的测试轨迹，评估种子与训练种子分开；突发场景和突发加故障场景各测试 40 回合。结果中的切换数和无效动作数是每回合均值。吞吐和丢包来自比例分配模型，未模拟队列或包级时延，不能替代之前的 Mininet 实测，也不应作为 Ryu 部署结果。

默认种子的故障场景里，加切换惩罚后，带掩码 DDQN 的平均切换数从 26.50 降到 14.45；两个带掩码版本的无效动作均为 0。但规则基线仍然丢包更少（9.28% 对 10.45%）、切换更少（13.00 对 14.45）。这轮验证了训练和评估闭环，未证实 DDQN 优于规则。进一步实验应使用多训练种子，并加入带切换阈值的规则基线。
