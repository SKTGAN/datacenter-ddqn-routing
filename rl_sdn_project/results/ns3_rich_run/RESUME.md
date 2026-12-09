# 可恢复说明

当前按用户要求收尾，不会自动继续计算。完整原树仍在本机WSL，模型与每回合优化器、target网络、RNG状态已保存。原冻结协议不变。

如以后明确继续，使用原Python环境与原源文件，在原native目录依次运行：

```text
ns3_rich_train.py --output /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --workers 8 --phase rules
ns3_rich_train.py --output /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --workers 8 --phase test
ns3_rich_train.py --output /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --workers 8 --phase ood
ns3_rich_val_selected.py /home/sktgan/coflow-prolet-repro/ns3-rich-training-final --phase evaluate --workers 8
```

解释器为 `/home/sktgan/coflow-prolet-repro/rich-venv/bin/python`。项目脚本原路径为 `/mnt/e/计算机网络/rl_sdn_project/`。已完成episode会核对seed、源码、binary和模型SHA后复用；没有完成summary的目录会保留为incomplete_attempt，然后重新运行。训练已完整完成，无需重新训练。严格不要修改原protocol或冻结源码来“绕过”复用校验。

迁移到新机器时，可从rebuild_sources按固定作者commit与完整patch重建平台；路径适配应另建清楚标记的新运行配置，不把新环境结果冒充原回合。所有原始episode证据在all_episode_evidence.tar.gz，逐文件hash见full_evidence_manifest.json。归档目录内摘要、模型、曲线可以直接查看，无需先解压全部证据。
