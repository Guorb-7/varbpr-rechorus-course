# VarBPR 在 ReChorus 中的复现

机器学习课程期末作业。成员：郭容冰（24334037）、陈思伊（24334022）。

本项目把 VarBPR 的多正负采样、先验、变分权重推断、Exact 和 Plug-in 损失移植进 ReChorus，使用框架自己的 Reader、Runner、优化器、模型保存和评估接口。没有使用作者独立训练程序替代框架实现。

## 提交内容与主要文件

| 路径 | 用途 |
|---|---|
| `src/models/general/VarBPRMF.py` | 核心算法移植、训练采样及顺序对齐 |
| `src/models/general/BPRMF.py` | 框架原有 MF 基线 |
| `src/models/general/LightGCN.py` | 框架原有图协同过滤基线，图张量随设备迁移 |
| `src/main.py` | 框架入口，新增验证集专用评估与全精度 JSON 输出 |
| `scripts/run_experiments.py` | 两数据集、三模型、三种子的主实验 |
| `scripts/tune_varbpr.py` | 消融、仅验证集选参、冻结配置与最终测试 |
| `tests/test_varbpr.py` | 与作者函数比较损失/梯度等四项正确性检查 |
| `tests/test_tuning.py` | 仅验证集选参、固定候选与缓存防混用检查 |
| `scripts/prepare_submission_data.py` | 下载或读取本机已有划分，并核对六个文件哈希 |
| `scripts/summarize_submission.py` | 从实验记录重算报告表格和图 |
| `experiment_records/` | 已完成的 GPU 实验日志、配置和指标，不含大型模型 |
| `analysis/` | 报告表格原始数值、完整指标表及结果图 |
| `upstream_versions.json` | ReChorus 与 VarBPR 官方源码提交号 |

保留了完整 ReChorus 源码，使新模型仍通过原框架模块加载。原框架说明见 `README.upstream.md`，开发过程说明见 `docs/REPRODUCTION_GUIDE.md`。

## 环境与安装

实测环境为 Linux x86_64、Python 3.11.15、PyTorch 2.7.0+cu128、RTX 5060 Laptop GPU。CUDA 构建版本为12.8。依赖版本固定在 `requirements-reproduction.txt`，`requirements.txt` 与它一致。上游旧依赖表单独保存在 `requirements.upstream.txt`，不要用它覆盖本项目环境。

新机器使用项目独立虚拟环境，安装只写入 `.venv`：

```bash
# 先进入解压后的 VarBPR_ReChorus_submission 目录
PYTHON_BIN=python3.11 bash scripts/setup_portable_env.sh
source .venv/bin/activate
python scripts/check_gpu.py
```

安装默认使用 CUDA12.8 的 PyTorch2.7 构建，首次下载可能较大。只用CPU时可在安装前指定 `TORCH_INDEX=https://download.pytorch.org/whl/cpu`，训练命令改为 `--device cpu`。纯CPU环境无需运行GPU检查。

在原实验电脑上，可以明确复用已有 lab 中的 PyTorch，避免重复下载；其他依赖仍装入新项目 `.venv`，不会卸载或修改 lab 内的包：

```bash
TORCH_PYTHON=/home/grb/miniconda3/envs/lab/bin/python bash scripts/setup_portable_env.sh
source .venv/bin/activate
```

`TORCH_PYTHON` 是可选的本机路径；其他电脑不依赖这个路径。退出虚拟环境使用 `deactivate`。不要使用 `sudo pip` 或 `pip --user` 安装本项目依赖。

## 数据准备

数据集为框架支持的 Grocery_and_Gourmet_Food 与 MovieLens_1M。Grocery使用上游固定提交的预处理划分，MovieLens按框架 notebook 的Top-K流程生成。MovieLens许可限制再分发，因此提交包不附原始或处理后的交互数据；从提供者获取并在本地处理：

```bash
python scripts/prepare_submission_data.py
```

原实验电脑也可以读取自己的已有数据，避免下载：

```bash
python scripts/prepare_submission_data.py --local-source /home/grb/Documents/Codex/2026-11-27/new-chat/outputs/varbpr-rechorus/data
```

出现 `PASS: all six ... match the report SHA256 values.` 表示六份划分与报告一致。配置不同时不要跳过哈希检查。数据说明见 `data/README.md`，确切哈希在 `data/submission_data_manifest.json`，MovieLens处理记录在 `data/MovieLens_1M/preprocessing.json`。

实际规模：

| 数据集 | 训练 | 验证 | 测试 | 用户 | 物品 |
|---|---:|---:|---:|---:|---:|
| Grocery | 121892 | 14681 | 14681 | 14681 | 8713 |
| MovieLens 1M | 568761 | 2562 | 2874 | 6032 | 3125 |

MovieLens仅保留评分>=4、正例5-core；按Asia/Shanghai日历时间全局约80/10/10划分，剔除验证/测试冷启动，ID从1开始。候选为每条正例加99个固定负例。这个评估协议与论文原始实验不同。

## 检查与复现实验

```bash
python tests/test_varbpr.py
python tests/test_tuning.py
python scripts/run_experiments.py --profile smoke --device cuda
python scripts/run_experiments.py --profile full --device cuda
```

主实验为三模型×两数据集×三种子=18组；至多100轮、验证NDCG@20选模、早停耐心值10。统一64维、Adam、lr0.001、batch1024、初始weight decay1e-6；LightGCN一层。新运行结果写入 `results/`，与归档证据 `experiment_records/` 分开，避免缺少权重时错误复用历史运行。

消融与选参按顺序执行：

```bash
python scripts/tune_varbpr.py --stage ablation --device cuda
python scripts/tune_varbpr.py --stage search --device cuda
python scripts/tune_varbpr.py --stage confirm --device cuda
```

ablation：两种先验×两种损失×两数据集，共8组，seed0。search：每数据集6种单因素候选，共12组。前两阶段设置 `validation_only=1`，不创建test Dataset、不计算测试指标，以完整精度验证NDCG@20选择。confirm先冻结参数，再进行三种子最终评估，共6次，其中seed0复用验证集所选模型，其余4次重新训练。

新运行保存在 `results/tuning/<device>/dev_v1/`。源码、数据或预算改变时使用新的 `--tag`，不要覆盖冻结实验。默认使用GPU；显式要求GPU但不可访问时会报错。原电脑需在系统终端运行，受隔离限制的执行环境可能不能访问显卡。

## 从归档记录重建报告数值

无需模型权重或重跑训练，即可读取已完成的实验记录：

```bash
python scripts/summarize_submission.py --records experiment_records --out analysis --plot
```

如果希望汇总自己新跑的结果：

```bash
python scripts/summarize_submission.py --records results --out analysis_new --plot
```

脚本输出完整六项HR/NDCG指标、均值和样本标准差，以及消融和搜索表的JSON。原主实验从四位小数日志提取，最终确认来自全精度JSON。记录中的命令保留原机器绝对路径作为证据；复跑时使用上述脚本自动生成当前目录路径。

## 结果摘要与适用范围

| 数据集 | 模型 | 测试HR@20 | 测试NDCG@20 |
|---|---|---:|---:|
| Grocery | BPRMF | 0.5590±0.0060 | 0.2999±0.0020 |
| Grocery | LightGCN | 0.5987±0.0003 | 0.3225±0.0010 |
| Grocery | VarBPR原配置 | 0.5392±0.0029 | 0.2858±0.0017 |
| Grocery | VarBPR选参后 | 0.6229±0.0009 | 0.3326±0.0008 |
| MovieLens | BPRMF | 0.7416±0.0029 | 0.3599±0.0007 |
| MovieLens | LightGCN | 0.7375±0.0023 | 0.3586±0.0030 |
| MovieLens | VarBPR原配置 | 0.7350±0.0105 | 0.3549±0.0058 |
| MovieLens | VarBPR选参后 | 0.7440±0.0020 | 0.3597±0.0031 |

最终均为均匀先验与Exact损失，温度均为4、M均为2；Grocery为N4、weight decay1e-5，MovieLens为N16、weight decay1e-6。Grocery的NDCG@20比当前BPRMF和LightGCN分别高约10.89%与3.11%；MovieLens与BPRMF接近，不能声称稳定优势。均匀先验不等于后验等权。

额外调参仅针对VarBPR，不能据此声称优于经过同等预算优化的基线；初始主实验已经观察过同一测试集，后续严格采用验证集选参，但不称为全新盲测。本项目不声称完整复现论文全部数值，也不将工程适配包装为原创算法。

## 溯源与提交

源码与结果文件哈希在 `MANIFEST.sha256`。模型权重、虚拟环境、缓存、交互数据未打包；原实验电脑的权重仍保存在原项目 `results/`，归档中提供权重哈希，可按命令重新训练。

实际分工尚待两位成员填写。当前没有填写个人仓库链接，也没有执行账号上传；最终按课程要求发布代码后，须把真实仓库地址补进报告。

来源与许可：ReChorus采用MIT，见 `LICENSE`；VarBPR采用Apache-2.0，见 `LICENSE.VarBPR` 与 `VARBPR_NOTICE.txt`。上游代码和作者标注保留，提交号见 `upstream_versions.json`。MovieLens使用请遵守提供者条款并引用Harper与Konstan（2015，DOI:10.1145/2827872）。论文为Liu等（2026），DOI:10.1109/TPAMI.2026.3672705；方法阅读版本 https://arxiv.org/abs/2503.11067v2 。
