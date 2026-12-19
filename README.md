# CIFAR-10 训练实验

## Airbench 94 / 95 / 96 原版网络对照

[训练入口](./train_airbench.py)使用 Keller Jordan 的 [CIFAR-10 Airbench](https://github.com/KellerJordan/cifar10-airbench/tree/4c1b6d1e3889b037efadcfd5c0ea65b246592362)（MIT，[论文](https://arxiv.org/abs/2404.00498)）网络、GPU 增强和训练循环。这里的 94 / 95 / 96 是**配方名**，不是本项目成绩。用论文版 Nesterov SGD 而非后来的 Muon；96 显式采用原论文脚本的 10% warmup、末端学习率为 0。只用课程数据从头训练，按 seed 42 分层切分 45,000 / 2,500 / 2,500，均值、标准差及白化只用训练划分。训练种子 2026，batch 1,024，按上游做法丢弃不足一个 batch 的尾部，固定最终步权重，不按留出集选模。

| 配方 | 宽度 | 轮数 | 平移 / Cutout | 课程要求 |
| --- | --- | ---: | --- | --- |
| 94 | 64 / 256 / 256 | 9.9 | 2 / 无 | 无残差跳连，仅对照 |
| 95 | 128 / 384 / 384 | 15 | 2 / 无 | 无残差跳连，仅对照 |
| 96 | 128 / 384 / 512 | 37 | 4 / 12 | 超过 500 万参数，仅对照 |
| 96-small | 128 / 256 / 352 | 37 | 4 / 12 | 保留 96 的跳连，仅缩窄通道，满足参数上限 |

需要 CUDA 版 PyTorch 和 torchvision。首次在新检出目录运行时，先取固定版本的上游源码，不需要下载其他数据或权重：

```powershell
git clone https://github.com/KellerJordan/cifar10-airbench.git outputs/airbench_reference
git -C outputs/airbench_reference checkout 4c1b6d1e3889b037efadcfd5c0ea65b246592362
python train_airbench.py
$run = "runs/airbench_series/<替换为训练打印的运行编号>"
python score_airbench.py --run $run
```

两个命令都可用 `--variants 94 95 96` 只运行指定型号。复核历史固定子集时，给[评估入口](./score_airbench.py)追加 `--target-like-config outputs/private_research/20261219T033624Z_cee8c3af/config.json`。每个型号独立保存最终权重、配置、逐轮记录、六视图预测 CSV 和元数据，汇总为运行目录下的 `scores.json`。不会覆盖根目录提交或上传 Kaggle。

**无标签估算方法**：[Average Thresholded Confidence](https://arxiv.org/abs/2201.04234)（Garg 等，ICLR 2022）。分别用最大类别概率和负熵衡量置信度，在验证集上找出使高置信样本占比等于实测准确率的阈值，再统计全部 2,000 张竞赛图超过阈值的比例。另用 1,875 张验证图校准、在其余 625 张竞赛相似图上检查偏差。分布变化会使估算失准；两个估计值不是置信区间，更不是私榜分数。

### 本次结果（单个种子，六视图）

[运行记录](./runs/airbench_series/20261219T152947Z_1687471c/scores.json)中的三项本地准确率均有标签。最后两列仅估算全部竞赛图，**没有 Kaggle 私榜实测**。所有提交均为单模型，未集成。

| 配方 | 总参数 | 验证 2,500 | 竞赛相似 625 | 本地留出 2,500 | ATC 最大概率 | ATC 负熵 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 94 | 1,972,792 | 93.68% | 87.68% | 94.48% | 84.90% | 83.25% |
| 95 | 4,606,520 | 94.44% | 89.60% | 95.40% | 86.00% | 84.55% |
| 96 | 9,918,776 | 95.84% | 92.00% | 95.84% | 85.85% | 86.75% |
| 96-small | 4,846,648 | 95.88% | 92.32% | 96.40% | 88.60% | 87.85% |

课程候选是 [96-small 提交](./runs/airbench_series/20261219T152947Z_1687471c/96-small/submission_airbench96-small.csv)。在相似子集的独立校准检查中，96-small 的 ATC 为 88.96% / 88.80%，低于实测 92.32%；不能假定竞赛图上会有相同偏差。[历史对照复核](./runs/airbench_series/20261219T152947Z_1687471c/previous_controls.json)中，交替翻转 1409 的竞赛图估计为 88.35% / 87.10%，相似子集实测为 93.76%。现有证据不足以断言新提交私榜更好。

## Airbench 单因素实验

沿用 4,846,648 参数的 [FastCifarResNet](./fast_cifar.py)、训练集白化、分组 Nesterov SGD、Lookahead 和六视图验证。第一条训练命令是原方案，后面三条分别只改一个因素。相同种子不保证 CUDA 逐位复现。

```powershell
$common = @("--epochs", "65", "--batch-size", "512", "--lr", "6.8", "--cutout", "10", "--widths", "128", "256", "352", "--split-seed", "42", "--seed", "2026")
python train_accuracy.py train @common
python train_accuracy.py train @common --pooling ceil
python train_accuracy.py train @common --animal-loss 0.25
python train_accuracy.py train @common --alternate-flip
```

- `--pooling ceil`：保留首层 31×31 特征图右侧和下方不足 2×2 的池化窗口，后续空间尺寸是 16→8→4，而原版是 15→7→3。两种网络的参数形状相同，推理须按运行配置还原池化方式。旧运行默认 `floor`。
- `--animal-loss 0.25`：保留十分类监督，额外在鸟、猫、鹿、狗、蛙、马六个 logits 上用平滑系数 0.1 做组内交叉熵。非动物行贡献零，按整个 batch 平均后乘 0.25；不增加分类头或推理开销，默认权重为零。
- `--alternate-flip`：参照 [Airbench 的交替翻转](https://arxiv.org/abs/2404.00498)，为每个样本独立抽取初始方向，以后每轮切换方向。保留原本的随机数消耗，避免连带改变同种子的洗牌、平移和 Cutout。

将路径换成训练完成时打印的运行目录。对照脚本只给开发验证集打分；用**同一个**参考模型提取未增强的训练和验证特征，减去训练特征中心后归一化，按与训练图的最大余弦相似度从低到高固定后续比较的 250 张图。该组按参考模型定义，可能偏向其他模型，不能单独用作替换依据。可选的 `--target-like-config` 读取先前冻结的 625 个验证 ID，缺少旧实验时可省略。

```powershell
$ref = "runs/accuracy/<baseline_run>"
$ceil = "runs/accuracy/<ceil_run>"
$animal = "runs/accuracy/<animal_run>"
$flip = "runs/accuracy/<flip_run>"
python compare_accuracy.py --reference $ref --runs $ceil $animal $flip --output outputs/airbench_comparison.json --target-like-config outputs/private_research/20261219T033624Z_cee8c3af/config.json
python predict.py --run-dir $ref
```

预测命令默认在所选 Airbench 运行目录中写出 `submission.csv` 和元数据。它不提交 Kaggle，也不覆盖项目根目录的同名文件。

### 单因素结果（训练种子 2026）

下面均为同一划分、各自用验证成绩选出的权重。除单视图列之外都使用原六视图推理。最后一列表示相对第一行，从错到对 / 从对到错的验证图片数。

| 方案 | 单视图 | 六视图（2,500） | 竞赛相似（625） | 低相似度（250） | 猫狗鸟（750） | 改对 / 改错 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原最佳 Airbench | 95.36% | 96.16% | 93.28% | 74.40% | 93.07% | — |
| 首层保留边缘窗口 | 95.04% | 95.64% | 92.16% | 71.20% | 92.40% | 22 / 35 |
| 动物组内损失 | 95.16% | 95.92% | 93.44% | 73.60% | 91.87% | 25 / 31 |
| 交替翻转 | 95.04% | 95.96% | 92.64% | 72.00% | 92.80% | 24 / 29 |

三个候选都没有超过原最佳验证成绩。动物组内损失在 625 张中仅净增 1 张（改对 16、改错 15），且猫狗互相混淆由 32 次增至 37 次。各分组有重叠，不能把它们的收益相加。比较报告中的双侧精确 McNemar 检验只描述配对样本差异，不校正验证选模或多次尝试，也不能替代私榜评估。

### 交替翻转复测

复测第一轮整体验证最高的候选。下表对照是此前 CutMix 实验中未使用 CutMix 的两次原配方重训，均已重新加载权重并逐张复核预测；它们不是上表选出的历史最佳权重。两边使用同一划分和 65 轮预算。复现另一种子时，把 `$common` 中的训练种子改为 `1409`，切分种子保持 42。

| 训练种子 | 六视图验证：对照 → 交替翻转 | 竞赛相似：对照 → 交替翻转 | 低相似度：对照 → 交替翻转 |
| --- | ---: | ---: | ---: |
| 2026 | 95.72% → 95.96% | 93.12% → 92.64% | 70.40% → 72.00% |
| 1409 | 95.76% → 96.20% | 92.00% → 93.76% | 70.80% → 75.60% |

种子 1409 的第 64 轮相对历史最佳在完整验证集改对 29 张、改错 28 张。只对这个锁定候选运行了 `python train_accuracy.py evaluate-test --run <run_dir>`：六视图训练 99.99%、验证 96.20%、最终本地留出 96.08%（原最佳 96.32%）。交替翻转在两次同种子对照上都有小幅验证收益，但没有证明能稳定提升困难集或最终留出；原方案仍为默认。这些结果均不是 Kaggle 私榜成绩。

## Benchmark 方案：多尺度 CNN + 一致性训练

主实验使用课程提供的 PNG 和标签、从头训练，模型上限为 500 万参数。新的入口复用原来 seed 42 的分层切分（45,000 训练 / 2,500 验证 / 2,500 最终留出），所以可以与已有 Airbench 路线直接对照。

| 公开参考 | 证据和本项目取舍 |
| --- | --- |
| [CIFAR-10 Airbench](https://arxiv.org/abs/2404.00498) | 在官方 CIFAR-10 上展示了 94–96% 档的高效训练。关键不只是 SGD，还有 2×2 patch 白化、GPU 增强、Nesterov 和权重平滑。仓库旧的强基线已移植其中多项；新模型保留白化、Nesterov、GPU 裁剪和翻转，改用线性 warmup + 余弦退火以及只用于验证和导出的独立 EMA。 |
| [Wide ResNet](https://arxiv.org/abs/1605.07146) + [Cutout](https://arxiv.org/abs/1708.04552) | Cutout 论文的 WRN-28-10 在标准 CIFAR-10 上报告 3.08% 测试错误率，但该 WRN 约 3,650 万参数，不能直接用于课程提交。我们保留较轻的遮挡增强。 |
| [Res2Net](https://arxiv.org/abs/1904.01169) | 通道分组后逐级级联卷积，在同一个残差块中产生多种感受野。新模型把它改成适合 32×32 的三阶段设计，并融合三个分辨率的平均池化和最大池化描述，不是把原 ResNet 单纯加深。论文的 ImageNet 分数不是本比赛的分数。 |
| [AugMix](https://openreview.net/forum?id=S1gmrxHFvB) | 一致性训练针对扰动下的泛化，论文用 CIFAR-10-C 等腐蚀基准评估。这里采用更轻的 GPU 张量版：分别混合小幅旋转/缩放与颜色扰动，为每个 batch 的四分之一样本生成两个独立视图，用三视图 Jensen–Shannon 散度（JSD）约束预测。不是逐项复现原论文的增强策略。 |
| [MixUp](https://arxiv.org/abs/1710.09412) / [CutMix](https://openaccess.thecvf.com/content_ICCV_2019/html/Yun_CutMix_Regularization_Strategy_to_Train_Strong_Classifiers_With_Localizable_Features_ICCV_2019_paper.html) | 它们混合跨样本标签，和同一图像三视图的一致性约束不同。仓库此前两组 CutMix 对照的干净验证提高 0.12–0.20 个百分点，但 625 张比赛相似图上分别为 −0.16 和 +0.48 个百分点，未稳定胜出，本次不把它和 JSD 默认叠加。 |

[新模型](./benchmark_model.py)共有 **1,473,250** 个参数。均值、方差和白化滤波器只从训练划分估计。每张基础视图继续使用轻量标签平滑交叉熵，非交叉熵项是两张额外增强视图与基础视图的 JSD；默认总损失为 **CE + 8 × JSD**。Focal Loss 和类别加权不作为默认，因为原始十类各有 5,000 张，当前证据指向的是来源分布差异而非类别失衡。

```powershell
python train_accuracy.py benchmark
# 同一网络和划分，关闭额外强视图与 JSD，比较整组一致性训练的效果：
python train_accuracy.py benchmark --consistency-weight 0
# 用 benchmark 本轮选出的自包含 checkpoint 生成独立提交文件：
$run = "runs/benchmark/<run_id>"
python predict.py --checkpoint "$run/best.pt" --output outputs/submission_benchmark.csv
```

将 `$run` 换成终端打印的本轮运行目录。训练只按验证集选择 EMA 权重，保存同一权重的单视图和六视图准确率；`metrics.csv` 还分开记录 CE、JSD、学习率和耗时。旧的 `train_accuracy.py train`、`train.py` 和已有 checkpoint 路径保持兼容。

官方 CIFAR-10、CIFAR-10-C、本地留出和课程 Kaggle 私榜是不同评估口径。已有 Airbench 风格对照的本地验证为 **95.36% 单视图 / 96.16% 六视图**，最终留出为 **95.84% / 96.32%**；这些数字不能外推为 Kaggle 私榜成绩。

### 本地实测

两个模型都训练了 65 轮，在相同的 2,500 张验证图和此前固定的 625 张比赛相似验证图上用同口径复核。625 张图是开发验证集的子集，不是额外测试集。

| 方案 | 参数量 | 单视图验证 | 六视图验证 | 固定 625 张（六视图） | 训练轮耗时合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 Airbench 风格对照 | 4,846,648 | 95.36% | 96.16% | 93.28% | 313 秒 |
| 多尺度 + JSD（选中第 64 轮） | 1,473,250 | 92.52% | 93.28% | 88.00% | 747 秒 |

在同一验证集的六种合成缩放上，新模型把最大放大档（38→32 中心裁剪）从 **88.56%** 提到了 **91.08%**，但缩小档退步，六档均值从 **92.42%** 降到了 **91.25%**。这只是尺度压力测试，不是 CIFAR-10-C 或 Kaggle 成绩。

这次新配方参数更少，但两个主要六视图指标都下降，训练也更慢，因此保留为可复现实验而不替换原对照。由于网络容量、增强和损失同时改变，不能把差距单独归因于 JSD。本轮未达到打开最终留出的验证门槛，也没有向 Kaggle 提交。

## 运行

先安装 [requirements.txt](./requirements.txt) 中的依赖。训练使用 [train_images/](./train_images/) 的图片和原始 [train_labels.csv](./train_labels.csv)，不会下载数据或修改标签文件。原始 CSV 的 `id,filename,label` 按行绑定，图片路径直接使用 `filename`；也兼容旧的 `id,label` 格式。

```powershell
python train.py --smoke-test
python train.py --epochs 10 --batch-size 256 --lr 0.001
```

默认使用 Adam 优化器，学习率为 `0.001`，权重衰减为 `0.0005`，保留余弦退火学习率调度。可以用 `--seed`、`--weight-decay`、`--workers` 等参数调整实验。完整参数见 `python train.py --help`。

模型保留残差结构，每个阶段各含 2 个残差块，通道数为 `(48, 96, 192, 320)`，共有 **4,947,770** 个可训练参数，符合项目不超过 5,000,000 个参数的要求。

## 每次实验的记录

每次正式训练都会创建一个独立的 `runs/<UTC时间>_<随机编号>/` 目录，里面有：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 命令、超参数、模型与数据配置、设备和软件版本 |
| `metrics.csv` | 每轮训练与验证的 loss、accuracy、学习率、耗时和最佳轮标记 |
| `train.log` | 终端上看到的训练进度与错误信息 |
| `summary.json` | 是否完成、最佳验证准确率、最佳轮数和权重路径 |
| `best_resnet.pt` | 验证准确率最高时的模型权重，以及该次实验的配置 |
| `split.json` | 实际训练/验证 ID、划分种子、原始 CSV 及样本映射 SHA-256 |

`metrics.csv` 可以直接用 Excel 打开，用 `epoch` 作横轴绘制 loss 和 accuracy 曲线。准确率以 0 到 1 的小数记录，例如 `0.85` 代表 85%。

默认权重保存在本次实验目录中，因此多次运行不会相互覆盖。需要指定位置时使用 `--output`；需要更换实验目录时使用 `--runs-dir`。`runs/` 已被 Git 忽略，请自行备份需要长期保存的实验结果。

代码按职责分为 `train.py`（入口和训练循环）、`model.py`（网络结构）、`data.py`（变换与数据切分）、`experiment.py`（实验记录）。

## 预测与提交

必须明确指定本次要使用的模型路径。将下面路径替换为训练完成后打印的最佳权重路径：

```powershell
python predict.py --checkpoint runs/<run_id>/best_resnet.pt --sample-submission sample_submission.csv --output submission.csv
```

预测从权重配置恢复归一化参数，按 [sample_submission.csv](./sample_submission.csv) 的 ID 和行序输出，遇到重复、缺失或额外 ID 会报错。终端显示模型路径、epoch 和保存的验证准确率；提交文件旁的 `submission.csv.metadata.json` 记录模型、模板和提交文件的 SHA-256，便于核对实际提交用了哪次训练。新脚本不再固定使用某个历史运行的模型。

## 数据核查

```powershell
python audit_data.py
python -m unittest discover -s tests -v
```

[audit_data.py](./audit_data.py) 使用已有的 [data/cifar-10-batches-py/](./data/cifar-10-batches-py/) 做本地像素和训练标签核对，并写入 [outputs/data_audit.json](./outputs/data_audit.json)。它不下载数据、不使用官方测试标签，也不修改任何输入。

本次检查的结论和限制见 [AUDIT_REPORT.md](./AUDIT_REPORT.md)。随机划分的 validation 只衡量训练来源下的泛化能力；独立来源测试集的 Kaggle 分数可能明显更低。

## 训练、验证和最终测试三项准确率

[train_accuracy.py](./train_accuracy.py) 从现有的 50,000 张有标签图片按类别固定留出
2,500 张验证图和 2,500 张最终测试图；其余 45,000 张用于从头训练。
默认切分种子为 42，训练种子独立。不要用原先在不同划分上训练的权重评估这个最终测试集。

```powershell
python train_accuracy.py train --epochs 65 --batch-size 512 --lr 6.8 --cutout 10 --widths 128 256 352
$run = "runs/accuracy/替换为训练输出的运行目录名"
python train_accuracy.py evaluate-test --run $run
```

训练只按验证分数选权重，最终测试不参与训练或选模型。训练、验证均严格超过 95% 后，
第二条命令才会用已锁定的同一权重评估最终测试。三项主分数都在完整子集上用同一套
六视角推理（原图、平移与翻转）计算；另存不使用多视角的分数。训练期间日志中的增强训练准确率
是另一个指标，不能当成最终训练分数。三个本地分数不代表 Kaggle 私榜分数。

输出的 `split.json` 保存样本 ID 和数据哈希，`metrics.csv` 保存训练曲线，
`selection.json` 保存冻结权重的训练/验证分数和权重哈希，`holdout_result.json` 保存最终三项分数。
模型使用不到 500 万参数的残差结构，训练方案参考
[Airbench96](https://github.com/KellerJordan/cifar10-airbench/blob/master/legacy/airbench96.py)，
不下载数据，也不使用预训练权重。

## 四阶段研究模型：权重与提交

四阶段平均池化 ResNet（4,055,674 个参数）的结构在 [deep_avg_model.py](./deep_avg_model.py)，
训练入口在 [train_deep_avg.py](./train_deep_avg.py)。上一轮的
[最佳权重](./outputs/private_research/20261219T033624Z_cee8c3af/best_deep_avg.pt)
和运行记录仍在本地实验目录；`outputs/` 被 Git 忽略，所以它们不会出现在 `git status`。

从项目根目录运行，使用第 53 轮的最佳权重和该次实验的预处理配置写出独立提交文件：

```powershell
python predict.py --run-dir outputs/private_research/20261219T033624Z_cee8c3af --output submission_deep_avg.csv
```

如需重跑研究训练，先安装额外依赖 `scikit-learn`，并保留用来固定相似验证样本的原模型运行目录
[`runs/accuracy/20261219T024519Z_bec509ad`](./runs/accuracy/20261219T024519Z_bec509ad)，
再运行 `python train_deep_avg.py --epochs 60 --batch-size 512`。

这个实验模型的本地验证准确率为 **95.16%**，在预先固定的 625 张竞赛相似验证图上为
**91.20%**，两项均低于原模型（96.16%、93.28%）。这些是本地开发指标，不是 Kaggle 私榜分数。
