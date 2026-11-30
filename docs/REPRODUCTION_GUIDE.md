# VarBPR 在 ReChorus 中的复现

本项目将 Variational Bayesian Personalized Ranking 的多正负采样、先验、闭式权重推断及两种损失移植到 ReChorus。所有模型通过 ReChorus 自己的 src/main.py、BaseReader、BaseRunner 训练和评估。

## 当前状态

- 新模型：src/models/general/VarBPRMF.py；基线：框架自带 BPRMF、LightGCN。
- 两个数据集已准备：Grocery_and_Gourmet_Food、MovieLens_1M。
- 已通过4项检查：作者公式与梯度一致、单配对退化BPR、多正负采样和候选顺序对齐、实际框架优化器更新。
- CPU短训练验证流程，不代表收敛性能，也不替代正式GPU实验。
- 官方源码提交号记录在 upstream_versions.json。

## 安全的项目虚拟环境

不修改 conda 的 base/lab，不执行系统驱动、CUDA或conda升级。

setup_env.sh 以现有 /home/grb/miniconda3/envs/lab/bin/python 创建项目 .venv，只读复用其 PyTorch 2.7.0+cu128。--system-site-packages 使已有包可见；新增包安装到 .venv。pip 无法通过此虚拟环境卸载环境外的包。不要使用 sudo pip、pip --user，也不要在未激活环境时安装。

在电脑系统终端逐步执行：

```bash
cd /home/grb/Documents/Codex/2026-11-27/new-chat/outputs/varbpr-rechorus
bash scripts/setup_env.sh
source .venv/bin/activate
python -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
python scripts/check_gpu.py
python tests/test_varbpr.py
```

GPU检查实际运行矩阵乘法和反向传播，成功标志为 PASS。nvidia-smi 中 CUDA13.0 是驱动支持能力，不要求把项目cu128改成13.0。PyTorch2.7正式引入Blackwell和CUDA12.8支持：https://pytorch.org/blog/pytorch-2-7/ 。

依赖使用项目内缓存，默认官方PyPI，失败时回退清华镜像。可用REPRO_PIP_INDEX和REPRO_PIP_FALLBACK分别指定首选与备用源；不会修改全局pip配置。不要安装原始 requirements.txt（旧版本和非pip依赖）；本项目使用 requirements-reproduction.txt。

## 逐级运行

先检查VarBPR，两轮训练仅验证流程：

```bash
python scripts/run_experiments.py --profile smoke --device cuda --datasets Grocery_and_Gourmet_Food --models VarBPRMF
```

再检查全部三模型、两个数据集：

```bash
python scripts/run_experiments.py --profile smoke --device cuda
```

初步实验（每组10轮、种子0）：

```bash
python scripts/run_experiments.py --profile pilot --device cuda
```

正式实验（每组至多100轮、按验证集早停、3种子，共18组）：

```bash
python scripts/run_experiments.py --profile full --device cuda
```

退出环境：deactivate。--device cpu可跑CPU；指定cuda但不可用会报错，不会静默回退。CPU/GPU结果分目录保存。

结果在 results/<profile>/<device>/。每组保存精确命令、控制台和框架日志、checkpoint、最佳验证轮次和测试指标；另有 results.csv、summary.csv、environment.json。中断后相同命令跳过已完成组，未完成组重新训练。更改超参数请另存结果目录，不混用旧结果。

## 移植与协议

训练每行：[原始正例,M-1个补充正例,N个负例]。补充正例有放回地从训练交互采样；负例无放回且排除训练交互。所有先验统计仅用训练集。ID0保留作占位符。

BaseRunner打乱item_id并恢复prediction。原始顺序通过var_item_ids保存，loss在分数恢复后计算先验和权重，避免错位。推断权重在no_grad中计算。

实现Exact（M×N配对）和Plug-in（加权分数压缩），默认Plug-in。默认M=2,N=4,cpos=cneg=4；使用作者隐式反馈先验族：正侧rarity^0.2×hardness^0.8，负侧hardness。数据不保留评分，质量先验关闭；无训练评分时开启质量指数会报错。

统一64维、Adam、lr0.001、weight decay1e-6、batch1024、按验证NDCG@20选模。LightGCN为1层。基线保持单负例；VarBPR的多正负采样预算需在报告说明。框架BPRMF多负例模式使用softmax加权损失，不是简单平均BPR。

评估用固定正例+99负例候选，报告HR/NDCG@5,10,20，各模型候选一致。此处HR不等于原论文多正例全物品Recall，不能直接对照论文表格。

Grocery使用框架已提供划分。MovieLens改写框架所附Top-K notebook：评分>=4、正例5-core、按日时间全局80/10/10划分、去除dev/test冷启动、ID从1重映射、99个不重复负例。notebook有路径和拼写问题；本实现显式使用Asia/Shanghai日期，采用等价均匀负采样但不保证与notebook随机序列逐项一致。处理记录在 data/MovieLens_1M/preprocessing.json。老师若提供固定文件或版本，应替换后重新实验。

LightGCN唯一兼容改动：固定.cuda()改为注册稀疏图buffer，随模型迁移设备，不改变传播公式。

## 验证集消融、选参和最终确认

原18组实验保留在 results/full/cuda。新增脚本不会改动那些日志、指标或模型。

```bash
source .venv/bin/activate
python tests/test_tuning.py
python scripts/tune_varbpr.py --stage ablation --device cuda
python scripts/tune_varbpr.py --stage search --device cuda
python scripts/tune_varbpr.py --stage confirm --device cuda
```

三步依次执行，每步成功后再运行下一步：

1. ablation：4种组合（设计/均匀先验×Plug-in/Exact）×2数据集×seed0，共8组；统一M2/N4/c4和100轮预算，只按验证NDCG@20选择组合。
2. search：固定上一步的先验和损失，在每个数据集比较anchor、c1、c8、N16、M1、l2=1e-5六种配置；一次只改一个因素，共12组。属于小范围搜索，不是完整笛卡尔网格。
3. confirm：先冻结选中的配置，再对seed0/1/2分别测试。seed0复用选参阶段保存的最佳验证模型，seed1/2重新训练并按验证集选模型。共6次最终评估，其中4次需要重新训练。测试结果不参与配置选择。

前两阶段使用新增 --validation_only 模式，不创建test Dataset，不计算训练前、训练中或训练后的测试指标。Reader仍按原框架读取数据以建立ID范围，训练先验与采样只用train。--result_json保存完整精度指标，避免从四舍五入的日志选参。

结果目录为 results/tuning/cuda/dev_v1：ablation.csv、search.csv只含验证指标；ablation_selected_*.json和search_selected_*.json保存自动选择依据；frozen_selection_*.json在测试前冻结配置；confirm.csv、confirm_summary.csv保存三种子的最终测试结果。

修改代码、数据、环境或轮数后，使用新 --tag（例如dev_v2），防止误复用旧实验；仅--dry-run查看计划不运行。所有变体的命令、日志、模型及数据/源码SHA256均保存。软件测试用的一轮CPU结果在独立的verification_1epoch目录，不能作为作业性能结果。

这轮是仅针对VarBPR的诊断和调参，应与原始固定配置结果一起报告。若要声称优于经过充分优化的基线，还需给基线相当的验证集调参预算。初始测试集结果已经观察过，后续应保持验证集选参，并如实说明实验过程，不把复用的测试集称为新盲测。

## 作业报告

3000–5000字、图片不建议超过10张。建议组织为背景、BPR与VarBPR原理、框架移植、实验设置、结果分析、局限和分工。主表比较三算法×两数据集的均值±标准差。BPRMF和VarBPRMF共享骨干，适合分析训练目标的贡献。

建议消融：均匀与设计先验、Exact与Plug-in、M/N和c参数。代码移植不自动构成算法创新；自己的扩展需明确标注并实验验证。

代码由用户发布到自己的GitHub/Gitee后，把真实链接附在报告中。本项目未上传任何账号，没有编造实验结果、分工或仓库地址。

## 来源及许可证

- ReChorus：https://github.com/THUwangcy/ReChorus ，MIT，原文档见 README.upstream.md。
- VarBPR：https://github.com/liubin06/VariationalBPR ，Apache-2.0，见 LICENSE.VarBPR、VARBPR_NOTICE.txt。
- Paper：https://arxiv.org/pdf/2503.11067v2 ，DOI:10.1109/TPAMI.2026.3672705。
- reference/official_main.py保存作者文件，仅用于公式核对，正式实验由ReChorus执行。
