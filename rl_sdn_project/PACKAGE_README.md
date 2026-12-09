# 智算中心 DDQN：代码与阶段结果包

请先阅读根目录的 `阶段结果_20261104.md` 和 `更新说明_20261104.md`。本包用于查看代码、模型和本轮截止结果；解压不会自动启动训练、仿真或网络服务。需要时应解压到新的空目录。

## 当前结果的范围

- 新模型为56维输入、15,617参数；六个RL模型都完成240回合，共1,440次真实包级仿真、11,520次梯度更新、31,844条实际决策转换。另有120个教师回合、6,480个示范菜单、3个BC模型。
- 新56维模型完成了固定验证集评测，但独立同分布测试、分布外测试和验证选检查点的补评都没有运行。不能把验证成绩写成独立测试结果，不能宣称新模型超过强规则或ProLet。
- `rule_validation` 是原冻结目录和字段名，本次完成104次**基线验证**，其中96次是规则策略、8次是ECMP。它不表示104次全是规则实验。
- 此前24维模型有单独的旧实验记录；旧模型、旧测试与新56维模型并非同一轮证据。三份旧24维参考模型单独放在 `legacy24_reference_seed*/final_model.json`，不能冒充新模型的测试。
- 本轮共1,904次完整仿真，另8个回合中断且未计入完成数。`summary.json`/`ARCHIVE.json`明确标记 `stage_incomplete=true`。

## 目录

- 根目录：项目Python代码、C++补丁/观察接口、验证与汇总脚本、复现说明和阶段报告。
- `results/ns3_rich_run/`：本轮摘要、CSV、图表、全部模型及检查点、训练/验证曲线、审计记录。
- `results/ns3_rich_run/source_snapshot/`：本轮冻结的核心源文件。
- `results/ns3_rich_run/rebuild_sources/`：作者仓库固定commit、完整源差异、旧接入依赖、编译记录、平台运行包和重建说明。`python_runtime_dependencies`补齐本地Python导入依赖。
- `PACKAGE_MANIFEST.json`：本ZIP内部各文件的路径、大小和SHA256；清单自身不包含自身哈希，避免自引用。

旧版实验说明和脚本也保留作历史背景，但本ZIP只附带本轮 `ns3_rich_run` 阶段结果。旧报告所引用的其他历史run需从原工作目录另取，不能用本轮验证数据替代。

答辩PPT单独交付在 `E:/计算机网络/outputs/智算中心动作掩码DDQN_阶段成果更新_49页_20261104.pptx`，不重复放进本ZIP。阶段报告中的 `../outputs` 链接对应原工作目录结构。

## 外置完整原始证据

为保持代码包体积可控，本ZIP**不包含**全部原始回合日志。完整证据包仍在本机：

`E:/计算机网络/rl_sdn_project/results/ns3_rich_run/all_episode_evidence.tar.gz`

大小2,498,183,231字节，SHA256：

`5217d2370209ad7178f03144c173a35495db24405ad67f39b2a3d40c7a4ea8d1`

它包含63,141个文件，已经逐个读回核验SHA。对应清单是 `results/ns3_rich_run/full_evidence_manifest.json`。该清单描述外置完整证据树，并不表示每个原始日志都已放进本轻量ZIP。原始WSL目录仍保留在 `/home/sktgan/coflow-prolet-repro/ns3-rich-training-final`。

归档中的旧审计索引有一条已知的自身SHA自引用记录；这不影响核心报告或实验文件。核验完整证据时以外层 `full_evidence_manifest.json` 与 `archive_sha256.txt` 为准，详见阶段报告中的说明。

## 环境和恢复

新训练使用Python 3.12与NumPy 2.5.4，见 `requirements.txt`。可选绘图依赖见 `requirements-plotting.txt`；中文字体依操作系统而异，图表成品已包含。Mininet/OVS需要Linux系统软件，ns-3需要作者平台及C++构建环境，不能仅靠安装Python依赖就运行所有实验。

具体恢复步骤见 `results/ns3_rich_run/RESUME.md`；平台重建见 `results/ns3_rich_run/rebuild_sources/README.md`。原协议含运行当时的绝对路径。换电脑或目录时应建立另行标记的适配配置，不能修改旧结果再冒充原实验。用户本次要求收尾，本包不会自动恢复任何计算。
