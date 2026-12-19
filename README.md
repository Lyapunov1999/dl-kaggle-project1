# CIFAR-10 训练实验

## 固定难例复测：推理视图与 SAM

**推理视图。** [hard_views.py](./hard_views.py) 使用 B 的锁定权重。在 2,500 张整簇验证图里，用同一划分的随机对照、相似度重采样和折外加权模型定义 120 张至少两者判错的开发难例。七个候选中先排除降低整体验证正确数的，再按开发难例正确数、总体正确数、推理成本排序。选择记录先落盘，再加载官方评估数据；不按独立集或竞赛图挑视图。

| 推理方案 | 正确 / 2,500 | 开发难例正确 / 120 |
| --- | ---: | ---: |
| 原六视图 | 2,375 | 33 |
| 增加平移 | 2,374 | 32 |
| 增加缩放 | 2,358 | 29 |
| 增加颜色与曝光扰动 | 2,372 | 33 |
| 增加旋转 | 2,366 | 30 |
| 平移、缩放、旋转 | 2,371 | 29 |
| 全部增强 | 2,372 | 30 |

[选中的原六视图](./runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab/views/20261219T224522Z_7fcae0ec/selection.json)复现 B 的训练总体和 3,137 张难例满分、独立集 103/386 与原提交文件。独立难例中 185 张正确答案排第二，98 张不在前两名。即使事后逐图从六视图融合结果和 28 个额外单视图的首选项中挑正确答案，也只有 274/386，离 367 张还差 93 张。这只是该候选集合的[诊断上界](./runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab/views/20261219T224522Z_7fcae0ec/summary.json)，并不约束其他模型或其他融合规则。

**SAM 对照。** 在 [refine_hard.py](./refine_hard.py) 上沿用 B 的全部设定，仅开启 [Sharpness-Aware Minimization](https://arxiv.org/abs/2010.01412)。每步先计算梯度，沿梯度方向临时扰动参数（L2 半径 0.05），对同一批增强图重新求梯度，精确恢复原权重及首次前向的 BN 统计后再更新。仍然是 2,112 次更新，但每步两次前向和反向，训练成本高于 B。单独的验证选择与训练难例门槛没有改变。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$b = "runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab"
python hard_views.py --trial $b
python refine_hard.py --run $r --invariance --epochs 24 --peak 0.06 --sam 0.05
$d = "$r/sam/<本轮输出编号>"
python frozen_hard.py --trial $d --output "$d/independent"
```

**D 的结果。** [第 19 轮权重](./runs/recent_hard/20261219T222200Z_1319a2ef/sam/20261219T224712Z_48f78dd4/training_scores.json)在训练集答对 44,999/45,000，固定训练难例 3,137/3,137，扰动视图 18,784/18,822。相对 B，整簇验证从 95.00% 到 95.16%，随机留出从 95.80% 到 95.92%；[独立评估](./runs/recent_hard/20261219T222200Z_1319a2ef/sam/20261219T224712Z_48f78dd4/independent/summary.json)中，官方去重总体 9,391/9,846（95.38%），固定难例 95/386（24.61%），对比 B 改对 31 张、改错 39 张。D 只救回 11 个历史模型共同错判的 129 张中的 3 张。仍有 126 张所有 12 个模型都错。D 的[独立提交](./runs/recent_hard/20261219T222200Z_1319a2ef/sam/20261219T224712Z_48f78dd4/independent/submission.csv)与 B 有 108 个不同预测；两份都保留，不能由本次结果确定哪份私榜更好。

## 95% 目标复核：训练难例与独立难例分开统计

[逐图对照图册](./runs/recent_hard/20261219T222200Z_1319a2ef/review.html)包含 386 张去重官方难例、85 张留出难例和 103 张训练错题。前两组仍由五个固定模型至少三个判错来定义，核对了 ID 集合摘要，不按新模型的结果删图或换组。官方 ID 是去重后的行号，留出与训练 ID 对应课程图片。八个历史模型只做对照；训练阶段只使用完全相同训练划分下的三个模型和训练集折外记录。

**训练诊断。** [逐图记录](./runs/recent_hard/20261219T222200Z_1319a2ef/fit_diagnosis.csv)中，整簇随机对照、相似度重采样、折外加权分别在固定 3,137 张训练难例上答对 3,074、3,096、3,089 张，早已超过 95%。但在最难的 225 张上只有 198、203、189 张答对。全部 45,000 张中，103 张至少有一个模型答错，38 张至少两个错，14 张三个全错。用六视图预测判断错题，另用每模型六次相同随机平移/翻转测稳定性。权重初值普通图 1、固定难例 2.5；18 次扰动中错至少 5 次再加 1.5，每个六视图错判再加 2，最后逐类归一化。103 张错题及不稳定图片交替用原图和镜像，不再遮挡。所有训练与选模均不读独立测试标签。

**保持 4,846,648 参数的 96-small 不变**，从本项目课程数据从头训练过的同一随机对照继续训练。A 续训 12 轮，选择第 9 轮；B 续训 24 轮，选择第 24 轮。B 另外在半批样本上加入逐渐减弱的几何、颜色变化，并对折外三次预测中至少两次错到同一类别的 2,906 张图增加真实类相对该类别的分差损失。B 的训练时长、峰值学习率也不同，不能把差异只归功于某个增强。优先选训练各困难组均达到 95% 的候选，再按整簇验证集正确数选择。

| 指标 | [A 加权续训](./runs/recent_hard/20261219T222200Z_1319a2ef/independent/summary.json) | [B 加强变化与易混类别监督](./runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab/independent/summary.json) |
| --- | ---: | ---: |
| 训练 45,000 / 训练难例 3,137 / 极难 225 | 全对 | 全对 |
| 训练难例 18,822 个扰动视图 | 99.64% | 99.65% |
| 整簇验证 2,500 | 94.88% | 95.00% |
| 随机留出 2,500 / 其中困难 85 | 96.40% / 17 张对 | 95.80% / 14 张对 |
| 官方去重 9,846 / 其中困难 386 | 95.55% / 92 张对 | 95.56% / 103 张对 |

**[C 从头重训](./runs/recent_hard/20261219T222200Z_1319a2ef/fresh/20261219T223403Z_c00bbdfa/independent/summary.json)**：不继承模型权重，保留同一训练图清单和权重依据，前 10 轮逐渐提高权重。额外用灰度、对比度、部分反色、色阶与饱和度扰动，最后 6 轮停用这组变换。65 轮中按同一规则锁定第 61 轮，训练 44,990/45,000，训练难例 3,137/3,137，整簇验证 93.60%，随机留出 95.04%（其中难例 23/85），官方去重测试 94.22%（其中难例 92/386）。网络、训练来源和独立难例名单不变。

独立 386 张要答对至少 367 张才达标。B 相比上一轮 OOF 改对 62、改错 45（双侧配对 p≈0.12），总体未见稳定收益。八个旧模型在 156 张上全错，A、B、C 分别救回 9、11、16 张，三者合计救回 27 张不同图片。图册选“历史模型全部答错”与“新模型全错”可查看剩余 129 张。若只能逐张选择这些模型的首选类别，即使知道答案也最多 257/386；这不是新模型的理论上限。训练图上的满分不是独立准确率，更不是私榜。多轮观察同一独立集会产生选模偏差，因此把结果视作诊断，不按官方难例挑训练轮次。

```powershell
python mine_recent.py
$r = "runs/recent_hard/<挖掘输出编号>"
python refine_hard.py --run $r
python refine_hard.py --run $r --invariance --epochs 24 --peak 0.06
$b = "$r/invariance/<第二轮输出编号>"
python frozen_hard.py --trial $r --output "$r/independent"
python frozen_hard.py --trial $b --output "$b/independent"
python refine_hard.py --run $r --fresh --epochs 65 --peak 0.34 --seed 4081
$c = "$r/fresh/<第三轮输出编号>"
python frozen_hard.py --trial $c --output "$c/independent"
python recent_gallery.py --primary $r --other $b --fresh $c
python compare_recent.py --primary $r --other $b --fresh $c
```

[11 个模型的 2,000 张竞赛预测](./runs/recent_hard/20261219T222200Z_1319a2ef/competition_11.csv)按投票熵排序。439 张存在分歧，98 张最高票不超过 6 票；此前 8 个模型全票一致的图里有 58 张出现新分歧。以上均不是已知错误。三个模型与上一轮 OOF 分别改变 160、167、226 张，提交与权重哈希保存在各自运行目录中。

## 反复错判排查：逐图记录与折外加权

**先区分已知错题和需要复核的图。** 七个旧模型为原版 96、96-small、RegMixup、交替翻转 1409、历史最佳对照、整簇随机对照和低相似度重采样。只在它们都没训练过的 2,500 张随机留出图上按真实标签统计；新模型不参与划组。竞赛图没有真实标签。即使多次私榜都是 80%，也无法由分数反推出固定的错题 ID。

- [困难样本图册](./runs/hard_examples/20261219T220520Z_18b94160/hard_examples.html)：下载后离线打开，按 ID、真实或预测类别筛选，点击图片可看每个模型或轮次。训练和留出图来自课程标签；竞赛集中的“预测分歧”和“一致但犹豫”均不等于错误。
- [留出错题](./runs/hard_examples/20261219T220520Z_18b94160/audit/heldout_review.csv)：85 张至少四个模型错，44 张全错，29 张连错误答案都一致。85 张中猫、狗、鸟合计 51 张；真实标签和最高票在猫狗之间互换的有 26 张。例如 28308（猫）得到飞机 4 票、鸟 2 票和船 1 票；13504（船）全判成卡车。
- [竞赛复核表](./runs/hard_examples/20261219T220520Z_18b94160/audit/competition_review.csv)：七模型在 2,000 张中有 370 张分歧；复核表优先列最高票 ≤4 的 133 张，另补充 50 张全票一致但前两类平均概率差最小的图。数量是复核预算，不是私榜错误率估计。[全量表](./runs/hard_examples/20261219T220520Z_18b94160/audit/competition.csv)保留所有预测。平票时 CSV 的第一候选按类别编号打破平局，图册同时展示并列结果。
- [外观检查](./runs/hard_examples/20261219T220520Z_18b94160/appearance.json)：逐类按亮度、对比度、边缘强度、中心边缘占比、色彩范围分四档。中心 16×16 的边缘能量占比最低与最高两档，折外反复错判率 8.26% / 6.89%，留出反复错判率 4.44% / 2.42%。两组错判定义不同，只比较各自内部方向。中心边缘少可能涉及主体偏离中心、背景复杂或局部细节少，不是物体位置标注或因果结论。亮度和对比度没有稳定的单调关系。

**训练只用折外预测。** 保持上一轮 96-small 网络、整簇划分、训练种子、51,200 张次的抽样清单和 37 轮、1,850 次更新不变。45,000 张训练图按类分三折，每轮用两折 30,000 张拟合一套同结构模型；均值、标准差、白化也仅用这两折。在第 12、15、18 轮对没见过的 15,000 张做六视图预测。三次是同一折模型的不同阶段，并非三次独立训练。思路参考[样本遗忘研究](https://openreview.net/forum?id=BJlxm30cKm)与[训练动态数据地图](https://arxiv.org/abs/2009.10795)，具体倍率是本地实验设定。

用真实类 logit 减去最强竞争类 logit 得到分差。反复错至少两次的有 3,137 张，其中 2,912 张用 1.70 倍，三次分差均小于 −2 的 225 张不额外放大；错一次或末轮分差小于 1 的其余样本用 1.30 倍，其他用 1 倍。按真实抽样次数在每类内部归一化，使每类每轮总权重保持约 5,120。[每图权重与预测](./runs/hard_examples/20261219T220520Z_18b94160/training_difficulty.csv)中 raw_multiplier 是归一化前倍率，weight 是训练实际系数。最后从零训练一个模型，不使用留出、外部或竞赛图片定权。

### 加权后的实测

| 数据 | 上一轮随机对照 | 折外加权 | 改对 / 改错 |
| --- | ---: | ---: | ---: |
| 整簇验证 2,500 | 94.96% | 94.80% | 39 / 43 |
| 随机留出 2,500 | 96.24% | 95.68% | 20 / 34 |
| 去重官方测试 9,846 | 95.50% | 95.57% | 124 / 117 |

七个旧模型全错的 44 张留出图里，新模型纠正了 4268（猫）和 29558（狗）。[七模型错题集](./runs/hard_examples/20261219T220520Z_18b94160/audit/summary.json)包含对照模型的投票，按它筛选会让新模型占便宜。另用五个不含整簇对照和重采样的旧模型划组，至少三个错才算困难。在[这次单独复核](./runs/hard_examples/20261219T220520Z_18b94160/appearance.json)的 386 张官方困难图上，随机对照对了 82 张，加权对了 86 张（改对 40、改错 36），没有可靠的大幅提升。两种筛法得到的样本不同。新[提交文件](./submission_airbench96_small_oof.csv)比整簇对照改变 145 个竞赛预测；未上传，私榜方向未知。

复现需要下文的上游 Airbench 源码、历史模型和对应提交文件。换用新的输出目录与 CSV 名：

```powershell
python train_hard.py
$run = "runs/hard_examples/<训练打印的编号>"
python hard_audit.py --output "$run/audit" --trial $run --official --submission "$run/submission.csv"
python hard_gallery.py --input "$run/audit" --output "$run/hard_examples.html"
python hard_profile.py --run $run --audit "$run/audit"
```

## 固定 96-small：整簇验证与样本重采样

本次不改网络。两次都用 [Airbench 96-small](./train_airbench.py)（128 / 256 / 352，4,846,648 个参数），从头训练 37 轮、种子 2026、batch 1,024、1,850 次更新，固定最终权重和六视图推理。只在课程图片上训练。与旧实验的随机验证集不同，**采样效果要在新对照和新重采样组之间比较**。

1. [重新分组](./train_distribution.py)：保留 seed 42 的 2,500 张随机测试图不动，其余 47,500 张按类别分别用低分辨率颜色、标准化明暗布局和边缘强度做 K-means（每类 64 簇，25 轮，种子 20261219）。在每类内随机排列整簇，用子集和选足 250 张；共 36 个簇、2,500 张验证图。训练与验证不共享簇，45,000 张训练图每类 4,500 张。这里按外观分组，不保证每个簇都是独立的语义子类。
2. **控制样本量**：两组每轮均保留全部训练图，并为每类 620 张图片各增加一个独立增强副本，每轮共 51,200 张次。对照固定随机选择；重采样组用新对照模型的训练集特征，计算每张图与同类最近 20 张其他训练图的平均余弦相似度，跳过最低的 2%，再取其后相似度最低的 620 张。此举避免特别异常的样本被放大。只用对照模型产生抽样清单，不继承其权重；两组归一化与白化用相同的原始训练图片。
3. [评估与提交](./score_distribution.py)：核验划分、参数、训练预算和采样清单，在新验证集及保留的随机测试集上比较改对/改错。两份提交各用一个模型，按模板逐行核验。原版或历史模型曾训练过新验证集的部分图片，不能用它们在这个新划分上做基线。
4. [额外评估](./external_shift.py)：在外部原图与课程图（含竞赛图）、其他外部图之间排除精确重复、水平镜像与去通道均值后余弦相似度 ≥0.95 的近重复，再比较模型。官方 CIFAR-10 测试图属于同一来源；Flickr8k 取 5 条描述中至少 4 条提及同一类且没有竞争类别的照片，是弱标签压力测试，不是标准十类基准。低相似度组用原版 96 的历史训练库和历史验证集第 10 百分位统一划定。没有用竞赛标签、外部图片或外部标签训练模型。

### 本轮结果

[两组权重及提交](./runs/distribution/20261219T214647Z_c58999c2/) 使用相同网络与切分。新验证集仅 140 张与旧验证集重合。下表改对/改错都是重采样相对随机对照；困难组属于对应大组，不能重复计数。

| 数据 | 随机对照 | 低相似度重采样 | 改对 / 改错 |
| --- | ---: | ---: | ---: |
| [整簇验证 2,500](./runs/distribution/20261219T214647Z_c58999c2/scores.json) | 94.96% | 94.76% | 40 / 45 |
| 保留随机测试 2,500 | 96.24% | 95.64% | 19 / 34 |
| [官方测试去重后 9,846](./runs/distribution/20261219T214647Z_c58999c2/official.json) | 95.50% | 95.49% | 125 / 126 |
| 其中低相似度 1,046 | 73.90% | 72.37% | 74 / 90 |
| 其余 8,800 | 98.07% | 98.24% | 51 / 36 |

[官方测试集](https://www.cs.toronto.edu/~kriz/cifar.html)排除与竞赛图相同或镜像的 18 张，以及 136 张近重复。两组总体只差 1 张，低相似度组少对 16 张，其他图多对 15 张。新模型 444 个错误里有 113 个是猫狗互相混淆。没有证据证明这种增加重复曝光的方法改善了泛化。两份 CSV 在 2,000 张竞赛图上有 166 个预测不同，没有私榜标签判定方向。

[Flickr8k](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) 来自已有本地缓存。[评估](./runs/distribution/20261219T214647Z_c58999c2/flickr.json)中 2,039 张里 1,840 张是描述提及狗的照片。以同一张照片的两种输入比较，重采样模型从整图拉伸的 31.00% 提高到中心取短边 80% 正方形再缩放的 36.68%（改对 253、改错 137）；随机对照从 31.54% 到 34.97%。说明取景和缩放处理会明显影响这个场景的弱标签一致率，不能据此推断课程私榜会同幅度受益。[CIFAR-10.2](https://github.com/modestyachts/cifar-10.2) 本次未下载，未报告该集成绩。

复现命令（先按下方 Airbench 原版网络对照小节配置上游源码和 CUDA；额外评估需指定本地已有数据和原版运行目录）：

```powershell
python train_distribution.py
$run = "runs/distribution/<训练打印的编号>"
python score_distribution.py --run $run
$both = @("--series", "runs/airbench_series/20261219T152947Z_1687471c", "--control", "$run/control", "--trial", "$run/rebalanced")
python external_shift.py @both --official --output "$run/official.json"
python external_shift.py @both --flickr "$HOME/.cache/kagglehub/datasets/adityajn105/flickr8k/versions/1" --output "$run/flickr.json"
# 可选：仅在已取得 CIFAR-10.2 的独立训练分区时，用作评估（不训练）：
python external_shift.py @both --npz outputs/shift_eval/cifar102_train.npz --output "$run/cifar102.json"
```

## 泛化复查：原版 96 具体错在哪里？

根目录 [submission_airbench96.csv](./submission_airbench96.csv) 和原版 96 的运行输出 SHA-256 相同（`c1e00205…82c7`）。重放原版和窄版权重均逐行复现对应的 2,000 个预测。原版 96 的参数量不符合课程限制，下面把它作为诊断参照，用 96-small 做可提交架构的对照。这里**没有竞赛标签**，也没有用本地最终留出做迭代筛选。

### 两种不同的验证问题

- **哪些样本难？** 用原版 96 的分类前特征，减去 45,000 张训练图的特征均值、归一化，再取与任一训练图最大的余弦相似度。用验证集第 10 百分位划线，原版 96 在低相似度组是 183/250（73.20%），其余是 2,213/2,250（98.36%）。仅占一成的图片贡献了 67/104 个错误。由于划组依赖模型，这不是独立的泛化成绩；但另一个历史模型定义的固定 250 张上，原版 96 也只对了 182 张。
- **竞赛图是否更集中在这里？** 同一个原版 96 阈值下，460/2,000（23%）落在低相似度组。原版 96、96-small、历史最佳对照和交替翻转 1409 在这组上有 199/460（43.26%）预测不一致，其余仅 65/1,540（4.22%）。264 张分歧图里只有 41 张的候选恰好是猫和狗，针对单个类别对不够。分歧不是错误，不能据此反推私榜。
- **加宽能修正什么？** 从 96-small 换到原版 96，在验证集上改对 21 张，同时改错 22 张；在固定 625 张竞赛相似验证图上改对 9 张、改错 11 张。四个模型在 2,500 张图上共同错了 52 张，其中 41 张连错误答案都相同。即使事后逐张挑四者中正确的标签，也只能到 97.92%；这只是四组硬预测的上界，不是可实现的集成成绩。

### 从论文到本地对照

[Recht 等](https://arxiv.org/abs/1806.00451)发现自然重采样会降低 CIFAR 分类准确率；[Miller 等，§3.2](https://proceedings.mlr.press/v139/miller21b/miller21b.pdf)在 CIFAR-10 → 10.2 上发现，调超参和改变训练时长后，源域与新分布准确率仍大体沿同一条趋势线变化。不能把这里的竞赛数据认定为 10.1 或 10.2，也不能把合成缩放上的提升当作自然分布改善。[本地缩放对照](./outputs/private_ablation_20261219/result.json)在固定 625 张上改对 9 张、改错 11 张。[ATC 论文](https://arxiv.org/abs/2201.04234)解释了无标签估算依赖偏移假设；新损失还会改变置信度，所以不用 ATC 排名。

**先检查分类头。** [Liu 等，AAAI 2021，表 1](https://raoyongming.github.io/files/WassClf.pdf)用多原型 Wasserstein 匹配替代平均池化分类，在 220 万参数的 WRN-40-2 上，普通 CIFAR-10 95.09% → 95.13%，10.1 则从 87.60% → 89.20%；但 DenseNet-100 的 10.1 反而低了 0.30 个百分点。为区分“换读出层”和“重新学特征”，这里先冻结同一 96-small，缓存 45,000 张图的 3×3×352 特征，各自从头训练三个分类头，AdamW、10 轮、六视图评估。多原型用每类四个向量、8 次归一化迭代，**不是**论文的 8×8 WRN 端到端复现。

| 重训分类头（3 个头部种子的均值） | 验证 2,500 | 历史固定低相似度 250 | 竞赛相似 625 |
| --- | ---: | ---: | ---: |
| 最大池化 | 95.83% | 72.40% | 92.11% |
| 平均池化 | 95.93% | 73.73% | 92.75% |
| 多原型匹配 | 95.83% | 72.13% | 92.11% |

[逐种子记录](./runs/airbench_series/20261219T213111Z_ffae7dc4/pooling.json)：平均池化在 625 张上分别净增 4、3、5 张，方向一致但幅度很小。三次共享同一主干和样本，不相当于三次独立训练；这个实验也不能排除端到端训练新特征的收益。

**再检查训练目标。** [Pinto 等，NeurIPS 2022，表 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/5ddcfaad1cb72ce6f1a365e8f1ecf791-Paper-Conference.pdf)的 WRN-28-10 在 10.1 / 10.2 上从 90.73% / 84.79% 提高至 92.79% / 88.05%。与此前短期普通 MixUp 微调不同，RegMixup 每步保留原图监督，同时加入同一批图随机配对后的混合图，两部分损失各半。本实验采用[作者配置](https://github.com/FrancescoPinto/RegMixup/blob/main/commands.sh)的 Beta(20,20)，但不照搬 350 轮训练；保留 96-small 的 37 轮、1,591 次更新、种子 2026、Cutout、0.2 标签平滑和最终步权重。每步实际前向从 1,024 增至 2,048 张，因此不是等算力比较。

[本地 RegMixup 配对结果](./runs/airbench_series/20261219T213111Z_ffae7dc4/generalization.json)（单次从头训练，比较同一种子 96-small）：

| 评估组 | 96-small | + RegMixup | 改对 / 改错 |
| --- | ---: | ---: | ---: |
| 验证 2,500 | 95.88% | 95.80% | 31 / 33 |
| 历史固定低相似度 250 | 72.00% | 72.40% | 22 / 21 |
| 原版 96 定义的低相似度 250 | 72.80% | 72.00% | 21 / 23 |
| 竞赛相似 625 | 92.32% | 93.12% | 19 / 14 |
| 四个旧模型分歧 111 | 49/111 | 60/111 | 29 / 18 |
| 四个旧模型一致 2,389 | 2,348/2,389 | 2,335/2,389 | 2 / 15 |

分歧组和一致组互补，其他组互有重叠。分歧组净增 11 张，但一致组净减 13 张。四个旧模型共同错的 52 张中，新方法只救回 4 张。竞赛相似组净增 5 张（双侧精确 McNemar p≈0.49），未超过此前交替翻转 1409 的 586/625。新模型改变了 187 个竞赛预测，方向未知。**不以这次实验替换原提交**；这不否定不同训练预算、正则强度或架构下的 RegMixup。

### 下一轮优先级

1. **先改验证方法。** 在 45,000 张训练图内部，按类别对图像特征聚类，每类整簇留出，并与等量随机留出配对。特征提取器只用课程训练数据，固定分组后所有候选从零训练，不继承分组模型权重。用多组划分验证对未见外观的泛化，保留已有 625 张作辅助，避免反复追逐同一小组的分数。整簇留出是人为压力测试，并非真实私榜。
2. **改变主干，避免只换最后一层。** 优先做相同预算下的最大池化、平均池化、保留 7×7 空间信息并加平均池化辅助监督三组对照。先在第二阶段接训练用的十分类辅助头，主干和最终分类头都从头学；辅助头用无偏置线性层只加 2,560 个参数。这里的假设是更早监督能减少对末层局部最强响应的依赖，尚未证实。若没有稳定的整簇验证提升，不继续堆分类头。
3. **判断是否值得替换。** 用匹配的独立训练种子，报告逐张改对/改错和种子间离散程度。要求新方案同时改善困难组、不过度损失常规图，不能只看最好的单次结果。配方锁定后才考虑用全量 50,000 张训练最终模型，旧留出分不能再作为全量模型测试分。

复核命令（依赖下节的上游源码、已有四份提交和历史分组记录，输出指定新路径）：

```powershell
$series = "runs/airbench_series/20261219T152947Z_1687471c"
python train_airbench.py --variants 96-small --regmixup
$trial = "runs/airbench_series/<新运行编号>"
python audit_generalization.py --series $series --candidate $trial --output "$trial/generalization.json"
python probe_pooling.py --series $series --output "$trial/pooling.json"
```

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
