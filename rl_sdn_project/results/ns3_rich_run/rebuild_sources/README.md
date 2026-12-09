# 从固定作者提交重建本轮包级平台

本说明对应 `rebuild_sources/archive_manifest.json`。归档保存完整的 `git diff HEAD --`，不是按文件白名单截取；检查时实际只有5个已修改文件、0个未跟踪文件。ProLet动态下界环境变量设置位于 `scratch/network-load-balance.cc`，已包含在完整补丁中。

已验证完整补丁可作用于固定HEAD导出的原始文件，应用后的5个文件SHA与运行中的冻结平台完全一致。归档过程没有重新编译，也没有修改运行中的源文件或二进制。新的构建位置、编译器或CPU不同可能改变二进制SHA，因此源码/实验复现与逐字节二进制复现要区分。

## 源码构建

已使用环境为Ubuntu 24.04 WSL、GCC/G++ 13.3.0。作者旧waf由便携PyPy 2.7 v7.3.17驱动，不能直接使用Python 3。PyPy原始压缩包已随归档保存，也可使用原来源：`https://downloads.python.org/pypy/pypy2.7-v7.3.17-linux64.tar.bz2`。

以下在新的Linux工作目录执行，`ARCHIVE`指解压后的本归档目录；不要对正在运行的原目录执行这些命令：

```sh
git clone https://github.com/MUN-DML/prolet.git ns-3.19-rich
cd ns-3.19-rich
git checkout a365820d0857b55db44b2443852e4192cdbe7fe1
git apply --check "$ARCHIVE/author_to_rich_full.patch"
git apply "$ARCHIVE/author_to_rich_full.patch"
tar -xjf "$ARCHIVE/pypy2.7-v7.3.17-linux64.tar.bz2" -C ..
../pypy2.7-v7.3.17-linux64/bin/pypy ./waf configure --build-profile=optimized --enable-modules=applications,point-to-point,internet --disable-python --disable-examples --disable-tests
../pypy2.7-v7.3.17-linux64/bin/pypy ./waf build -j 4
```

完整补丁已经包含旧joint接入、jumbo设备/MMU匹配、丰富遥测和执行接口。不要再对这个已打补丁目录重复运行 `ns3_joint_patch.py` 或 `ns3_rich_patch.py`。两代patch脚本、observer include和Python控制器依赖另存于 `implementation_dependencies`，用于检查实现来历。

构建只启用applications、point-to-point、internet及其依赖。原构建未启用Python bindings、examples、tests，也未启用可选MPI/NSC/GUI/系统OpenFlow模块；这不妨碍作者自带的交换机路由和DCQCN/PFC模型。不要使用老waf的 `--targets=network-load-balance` 单目标构建，因为它可能漏掉头文件生成任务。完整实际configure日志、build日志和waf缓存均随归档保存。

实际CXXFLAGS为：

```text
-O3 -g -std=gnu++11 -march=native -Wno-error=deprecated-declarations -fstrict-aliasing -Wstrict-aliasing
```

其中C++11由作者waf配置提供。`-march=native`会依赖构建主机的CPU指令集；换CPU时应重新编译，不应假设已编译包在任何Linux机器上都可直接运行。

## 已编译运行包

`compiled_runtime.tar.gz`包含冻结的 `build/scratch/network-load-balance`、10个 `libns3.19-*-optimized.so`、原拓扑和作者配置模板 `run.py`。可以覆盖到上述相同提交及补丁的新副本，省去重新编译；仍需兼容的Linux x86-64、C++运行库、glibc和CPU指令集。全部文件的SHA、编译器版本和实际 `ldd` 输出已保存。系统libc/libstdc++没有混装进包中。

```sh
tar -xzf "$ARCHIVE/compiled_runtime.tar.gz" -C /path/to/ns-3.19-rich
export LD_LIBRARY_PATH=/path/to/ns-3.19-rich/build
```

冻结二进制SHA256为 `290d39a65db8cc7e35613bbb2c9d9a6efcbc997bffd164ad2eb7329f380cccf2`。原运行环境中，便携PyPy位于 `/home/sktgan/coflow-prolet-repro/pypy2.7-v7.3.17-linux64/bin/pypy`；Python 3仿真驱动使用 `/home/sktgan/coflow-prolet-repro/rich-venv/bin/python`，NumPy版本2.5.4。PyPy只驱动构建，在线控制器和训练器用Python 3。

## 配对回归输入

归档的 `reference_trace.txt` 及同名 `.json` 附件保留7793的96条原始流和任务组归属；`reference_fecmp_fct.txt` 保留旧平台与新平台逐字节一致的ECMP结果。可以在新建虚拟环境安装NumPy后运行归档依赖中的驱动：

```sh
python3 -m venv rich-python
rich-python/bin/pip install numpy==2.5.4
rich-python/bin/python "$ARCHIVE/implementation_dependencies/ns3_rich_episode.py" /path/to/ns-3.19-rich --output /path/to/new-reference-output --trace "$ARCHIVE/reference_trace.txt" --policy fecmp --seed 7793 --bandwidth-gbps 100 --payload-size-bytes 9000 --period-us 1000 --observation-delay-us 1000 --delay-us 6000 --horizon-ms 200
sha256sum /path/to/new-reference-output/fecmp/trace_out_fct.txt
```

对应原始FCT SHA256为 `08b161799739fcba1919921da1879c31385ceca1ca179ec4c6584e5a8e075957`，96/96流完成。不同编译器或平台若出现差异，应保存差异并重新评估，不能自动宣布已复现。正式训练协议与模型快照在父目录，这里的构建归档只负责平台和诊断回归，不额外声称完整论文实验复现。
