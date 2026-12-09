# ProLet 作者 ns-3 实现复现记录

已在 Ubuntu WSL 原生编译 [APNet 2026 ProLet 作者仓库](https://github.com/MUN-DML/prolet) 的 `a365820d0857b55db44b2443852e4192cdbe7fe1`。作者的旧版 waf 不能用 Python 3 启动，使用隔离目录中的[便携 PyPy 2.7](https://downloads.python.org/pypy/pypy2.7-v7.3.17-linux64.tar.bz2) 启动 waf；没有修改 ns-3 路由实现或安装系统级依赖。克隆目录为 `~/coflow-prolet-repro/ns-3.19`（可换任意 Linux 目录）。

在仓库根目录，若便携 PyPy 位于相邻目录，可这样构建：

```sh
../pypy2.7-v7.3.17-linux64/bin/pypy ./waf configure --build-profile=optimized --enable-modules=applications,point-to-point,internet --disable-python --disable-examples --disable-tests
../pypy2.7-v7.3.17-linux64/bin/pypy ./waf build -j 10
```

不要用 `--targets=network-load-balance`，该老版本 waf 会漏掉必要的头文件生成任务。项目的 `prolet_smoke.py` 从作者的 `run.py` 读取配置模板，生成同拓扑同流量的两份配置，调用作者原始 C++ 可执行文件，绕开老 Python runner 的运行依赖。以下示例在 WSL 中执行，输出目录必须不存在：

```sh
python3 /mnt/e/计算机网络/rl_sdn_project/prolet_smoke.py ~/coflow-prolet-repro/ns-3.19 --stock-rows 1000 --output /tmp/prolet-stock-repeat
python3 /mnt/e/计算机网络/rl_sdn_project/prolet_smoke.py ~/coflow-prolet-repro/ns-3.19 --trace /mnt/e/计算机网络/rl_sdn_project/results/prolet_coflow_seed0_smoke.txt --output /tmp/prolet-coflow-repeat
```

| 共享输入 | Flow-ECMP 平均 / P99 FCT | ProLet 平均 / P99 FCT | 完成 |
|---|---:|---:|---:|
| 作者所带 AliStorage 负载的前 1000 条流 | 17.037 / 180.769 μs | 14.941 / 154.341 μs | 各 1000/1000 |
| 项目 462 流的时间和大小缩放版 | 223.372 / 979.894 μs | 234.460 / 1052.741 μs | 各 462/462 |

均使用作者 `leaf_spine_128_100G_OS2` 拓扑、DCQCN、PFC 及同一个输入文件和仿真种子。原始配置、流量、运行日志和 `summary.json` 在 `results/prolet_smoke_run/` 和 `results/prolet_coflow_ns3_smoke/`。这是两组配对短跑，不是论文图 3 全量复现。缩放负载不含流级仿真中的链路故障和降速；不得将流级 DDQN 数值与这里的 RDMA 包级数字横比。跨场景结论仍需多种子和全规模复现。

如果后续要比较 DDQN 与 ProLet，须为作者仿真器实现新的交换机控制模式（`src/point-to-point/model/switch-node.cc` 的 `SendToDev` 与 `GetOutDev`）；把流和候选路径映射到 ns-3 的四元组、下一跳和链路状态，并明确观测周期、反馈和重排序。仅凭输入同一份流量不能视为完成 DDQN 的包级复现。
