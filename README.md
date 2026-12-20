# CIFAR-10 训练实验

## 十类残差修正：冻结基座与端到端训练，三个配对种子

[可切换种子、子集和混淆矩阵的报告](./runs/residual/20261220T020657Z_0edb4aeb/report.html) · [运行目录及权重](./runs/residual/20261220T020657Z_0edb4aeb/) · [配置](./runs/residual/20261220T020657Z_0edb4aeb/config.json) · [开发锁](./runs/residual/20261220T020657Z_0edb4aeb/lock.json) · [完整统计与区间](./runs/residual/20261220T020657Z_0edb4aeb/results.json) · [官方逐图 CSV](./runs/residual/20261220T020657Z_0edb4aeb/official.csv)

**结论：两种方法都没有稳定提高历史困难集 Top-1。** 联合训练 B 在官方全体相对起点净增 17 张，全部来自其余 9,460 张。B 在推理时去掉残差后整体同样净增 17 张；普通微调不加残差，平均净增 19.33 张。对本轮的主要目标，不建议替换原模型。所有小数张数均为单模型跨种子均值，非投票或按图片选择模型。

### 训练和选择

- [共同起点](./runs/mistake_replay/20261220T010640Z_76d5e20f/replay/96-small/final.pt) SHA-256 为 `0389806ad2292ff9ea0aef6b3e52346168263a01e7ea7105b30a7310a474f0af`。每个分支独立重载。种子 1729、2843、3911，5 轮，每批 500，450 步，每轮完整遍历同一 45,000 张训练图。每个种子内批次顺序相同，FT 和 B 的随机翻转、平移与 Cutout 也相同。固定 2,500 张开发图，其中历史面板定义难例 108 张。另 2,500 张随机留出只在锁定后评分。
- [统一架构](./residual_train.py)：按类别 ID 固定十个位置，每个位置输入该类分数、概率、与最高分的差值、类投影空间统计、正贡献占比、中末层类别原型相似度，以及完整中心化 logits 和类别 embedding。48 维自注意力比较所有类别。线性输出层权重与偏置全零，验证过初始修正为零。对十维修正量去均值后计算 `s' = s + λΔ(x,s)`，只取一个 argmax，不截断、不屏蔽候选。训练 λ=1；推理均使用相同的六视图流程。
- **A**：冻结所有原网络参数与 BN 缓冲区，仅优化残差头。沿用下文三折 [OOF 证据](./runs/candidates/20261220T015049Z_58b9755c/features.json)，每张图由未拟合该图的折模型预测；真类原排名 1、2–5、6–10 分别赋权 1、2、1.25，全部有十分类监督。**FT**：普通微调，仅原分类交叉熵。**B**：独立零初始化同结构头，解冻全部原参数，联合反传。目标为 0.5 ×（加权最终 CE + 原分类 CE + 冻结起点到最终输出的温度平方缩放 KL + 与 A 相同的 OOF 辅助 CE），温度 2。OOF 分支只更新残差头，在线分支使用增强训练图并保留穿过视觉证据的梯度。**B₀**：同一 B 权重推理时 λ=0，不是新训练或额外选模。
- 所有分支始终固定 BN 运行均值、方差和计数；FT、B 的仿射参数仍可训练。训练前后逐张量验证 A 和教师不变，验证 FT、B 的 BN 缓冲不变、原分类头和末层卷积确已更新。基座 Nesterov SGD（动量 0.85，峰值 0.001），头 AdamW（峰值 0.002），余弦降至 5%。FT、B 在线 CE 平滑 0.12。每次训练取末步。
- [开发集选择](./residual_eval.py)：每个实验在 0.25、0.5、1、1.5 中选一个三种子共用的正系数，先要求其余 2,392 张累计正确数不减，再按难例正确数、总正确数、较小系数排序。A=0.5、B=1.5。相对原模型，开发普通图三种子合计分别 +2、+20，开发难例合计 −3、−2。因此选中的是用于比较的非零修正，并非已证明优于关闭修正。所有种子都报告，不按历史 386 图选择。386 张来自过去按五个模型错误筛选的集合，反复研究过，不是新的独立测试或竞赛私榜。

### 准确率和配对纠错

| 方法 | 开发集 | 随机留出 | 官方 9,846 | 普通 9,460 | 困难 386（依种子顺序） | 官方改对 / 误伤 | 困难改对 / 误伤 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 基线 | 94.64% | 95.96% | 95.47% | 98.37% | 94 | — | — |
| FT | 94.67% | 96.08% | 95.67% | 98.57% | 94 / 92 / 98 | 35 / 15.67 | 5.67 / 5.00 |
| A | 94.63% | 96.17% | 95.51% | 98.44% | 93 / 92 / 92 | 29 / 24.67 | 5.67 / 7.33 |
| B | 94.88% | 96.13% | 95.64% | 98.55% | 94 / 92 / 96 | 42 / 25 | 7.67 / 7.67 |
| B₀ | 94.77% | 96.07% | 95.64% | 98.54% | 95 / 94 / 95 | 29.67 / 12.67 | 4.33 / 3.67 |

以下为 Top-1 变化的百分点及 95% 配对区间。[双向 bootstrap](./residual_metrics.py)每次分别重采样训练种子和图片，两侧使用相同种子、相同图片，重复 10,000 次。只有 3 个独立训练种子，区间为描述性估计，未校正多重比较；开发集参与选参。

| 对比 | 官方全体 | 普通图 | 历史困难图 |
| --- | ---: | ---: | ---: |
| A − 基线 | +0.044 [−0.098, +0.190] | +0.063 [−0.063, +0.190] | −0.432 [−2.245, +1.382] |
| B − 基线 | +0.173 [+0.024, +0.322] | +0.180 [+0.042, +0.317] | 0.000 [−1.986, +1.814] |
| B − A | +0.129 [−0.007, +0.264] | +0.116 [−0.007, +0.239] | +0.432 [−1.295, +2.332] |
| B − FT | −0.024 [−0.132, +0.088] | −0.018 [−0.116, +0.085] | −0.173 [−1.554, +1.295] |
| B − B₀ | 0.000 [−0.098, +0.112] | +0.007 [−0.085, +0.049] | −0.173 [−1.641, +1.209] |

### 候选、召回和代价

每格为**最终 Top-K 覆盖率 / 实际纠错率**，单位 %。纠错分母固定为基线原排名 2 至 K 的样本（官方 330、389、433；困难 192、241、280），分子为其中最终首选答对数。各列有重叠，原排名超过 K 的样本仍允许输出。基线只列覆盖率。

| 方法 | 官方 K2 | 官方 K3 | 官方 K5 | 难例 K2 | 难例 K3 | 难例 K5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 98.82 | 99.42 | 99.87 | 74.09 | 86.79 | 96.89 |
| FT | 98.85 / 10.61 | 99.43 / 9.00 | 99.87 / 8.08 | 73.58 / 2.95 | 86.61 / 2.35 | 96.98 / 2.02 |
| A | 98.88 / 8.79 | 99.49 / 7.46 | 99.89 / 6.70 | 74.70 / 2.95 | 88.26 / 2.35 | 97.50 / 2.02 |
| B | 98.87 / 12.32 | 99.44 / 10.71 | 99.86 / 9.70 | 74.27 / 3.65 | 86.79 / 3.18 | 96.72 / 2.74 |
| B₀ | 98.83 / 8.99 | 99.45 / 7.63 | 99.85 / 6.85 | 73.66 / 2.26 | 87.05 / 1.80 | 96.55 / 1.55 |

官方全体十类召回（%）；每个种子、开发、留出与困难组的所有类别和混淆矩阵见交互报告。

| 方法 | 飞机 | 汽车 | 鸟 | 猫 | 鹿 | 狗 | 蛙 | 马 | 船 | 卡车 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 96.02 | 98.16 | 92.32 | 89.84 | 97.24 | 92.21 | 97.72 | 96.67 | 97.27 | 97.38 |
| FT | 96.26 | 98.20 | 92.69 | 90.38 | 97.07 | 93.02 | 97.68 | 96.90 | 97.60 | 96.98 |
| A | 96.33 | 98.16 | 92.75 | 90.95 | 96.94 | 91.64 | 97.61 | 96.40 | 97.40 | 97.08 |
| B | 96.39 | 98.13 | 93.02 | 90.74 | 97.11 | 92.59 | 97.58 | 96.67 | 97.40 | 96.91 |
| B₀ | 96.12 | 98.16 | 92.75 | 90.24 | 97.14 | 92.85 | 97.61 | 97.00 | 97.57 | 97.08 |

**成本。** 基线和 FT 为 4,846,648 参数，A、B 各增加 15,633，共 4,862,281；教师只参与训练，原型为固定统计量。FT、A、B 平均训练循环分别 11.06、1.55、15.35 秒，不含已有 OOF 预计算、加载和评估。RTX 5080 Laptop GPU 常驻输入、批量 512、六视图，预热 5 次后交错测 20 次，按种子内批耗时中位数折算后跨种子取均值。基线、FT、A、B 分别 75.61、75.30、78.66、78.22 μs/图，A/B 增量约 4.03% / 3.44%，[原始计时](./runs/residual/20261220T020657Z_0edb4aeb/timing.json)。

**机制诊断。** B 在历史难例三次共改对 23 张次、破坏 23 张次；改对中 21 次来自原第二名、2 次来自第三名。B 相对 B₀ 在官方全体新增 53 次正确也新增 53 次错误，在难例为 14 / 16。B 在难例的鸟召回 15.00% → 19.44%，猫、狗仍为 17.07%、25.76%。说明误伤抵消与后排候选难以提升是直接证据；不能仅凭本实验把原因定为图像证据不足或蒸馏太强。B 与 A 同时改变了表示学习和损失，B₀ 也不能消除训练期的残差梯度影响。下一次若继续，应先固定 FT 的网络和增强，分别开关蒸馏、残差和保真约束，避免再按历史难例选择。

### 复现

使用下方候选实验的训练/开发缓存、原始权重、固定划分和本地官方数据。运行以新目录保存；先锁定再评估。[开发](./runs/residual/20261220T020657Z_0edb4aeb/development.csv)、[留出](./runs/residual/20261220T020657Z_0edb4aeb/heldout.csv)、[官方](./runs/residual/20261220T020657Z_0edb4aeb/official.csv)按图片保存每个模型的唯一预测。运行目录内各分支有 model.pt、config.json、training.csv；A 只存新头，B/FT 存各自更新后的网络。部署时同时保留原始基座、锁文件和 [bank.pt](./runs/candidates/20261220T015049Z_58b9755c/bank.pt)。

```powershell
python residual_train.py
$r = "runs/residual/<新编号>"
python residual_eval.py --run $r --lock
python residual_eval.py --run $r
python residual_report.py --run $r
python -m unittest discover -s tests -p "test_residual*.py"
```

## Candidate Reranking：冻结 94/386 模型，比较 Top-2、Top-3、Top-5

**结论：保留原分类器。** 三个独立头都没有在开发集上超过基线。Top-5 的候选覆盖率最高，但没有学会可靠地从后几名提取正确答案。开发集允许关掉门控时，三个 K 都选了关闭。这是负结果，不把诊断集上的局部优势当作选模依据。

[交互报告：召回率、混淆矩阵、分排名纠错与开销](./runs/candidates/20261220T015049Z_58b9755c/report.html) · [实验目录](./runs/candidates/20261220T015049Z_58b9755c/) · [训练配置](./runs/candidates/20261220T015049Z_58b9755c/training_config.json) · [开发集结果](./runs/candidates/20261220T015049Z_58b9755c/development.json) · [锁定后评估](./runs/candidates/20261220T015049Z_58b9755c/evaluation.json)

### 模型与数据隔离

- 不再训练回炉模型。[冻结基座](./runs/mistake_replay/20261220T010640Z_76d5e20f/replay/96-small/final.pt) SHA-256 为 `0389806ad2292ff9ea0aef6b3e52346168263a01e7ea7105b30a7310a474f0af`。包括折模型在内全部用 eval、关闭参数梯度、推理前后逐张量检查参数与缓冲（含 BN）。重排训练进程只读取缓存证据，不加载原网络进优化器。六视图及 FP16 运算顺序保持不变，逐张复现开发集 2,366 个正确答案和历史难例的全部 386 个原首选。
- [特征提取](./candidate_features.py)使用上一轮重建但**尚未回炉**的三套 [外折权重](./runs/iterative_replay/20261220T013043Z_c2c96ef6/initial/)，每套只从零拟合 30,000 张，为另外 15,000 张生成候选。按固定整簇划分核对 ID、折号、各折归一化、文件哈希和原有折外首选；每张只出现一次。类原型也只取该折拟合部分，部署基座的原型只取 45,000 张训练图。重排头见过这些 OOF 样本的标签，故 oof_fit 是拟合结果，不是重排器的泛化成绩。
- **跨折兼容性**：在相同的 2,500 张开发图上，三折与基座在最后 352 通道原始池化向量上的逐图平均相关仅为 0.373、0.023、0.006。改为各自用原分类层权重将 3×3 特征图投影到十类，空间最大值的相关为 0.957–0.958；中层及末层与本模型各类原型的余弦分数相关为 0.960–0.964。各折首选与基座一致率 94.20%–94.76%。不直接使用原始通道，不使用低相关的镜像差、平移差。相关性不等于分布完全一致，见[兼容性与漂移记录](./runs/candidates/20261220T015049Z_58b9755c/features.json)。
- [交互式分类头](./candidate_heads.py)输入完整的十维中心化 logits、每个候选的分数、概率、分差、跨视角稳定性、视觉证据，以及类别和排名 embedding。48 维 token 经过自注意力比较，MLP 根据自身、上下文和两者之差产生原 logit 的残差。每个头独立初始化、独立优化，不共享训练参数，均为 **16,037 参数**；单个头加基座共 4,862,685 个参数。分类只允许选原候选中的一个，不引入评审投票、真实排名或难例身份。
- 每个 K 分别训练 CE、带 0.5 分差的成对 softplus、两者各半三种目标，共 9 次。每次种子 4043、20 轮、batch 512、AdamW、学习率 0.002 余弦降至 0.0001。Rank-1 正确权重 1，Rank-2 至 K 权重 1.6，真类未覆盖的行保留统计但不参与监督。三个 K 依次有 42,164 张 Rank-1 正确，1,945 / 2,456 / 2,748 张可纠正，891 / 380 / 88 张未覆盖。

### 开发集锁定

每个目标只按开发集直接重排正确数选择轮次，同分依次比较固定 108 张开发难例正确数及误伤数。为公平比较 K，用三个 K 的开发正确数之和选统一目标。下表为各自选中轮次的开发正确数（每列分母 2,500），列间不是独立样本。

| 目标 | K=2 | K=3 | K=5 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 候选 CE | 2,363 | 2,360 | 2,363 | 7,086 |
| 成对排序 | 2,363 | 2,360 | 2,364 | 7,087 |
| 联合损失 | 2,363 | 2,361 | 2,364 | 7,088 |

联合损失胜出幅度只有 1–2 张次。门控条件为原第一名与第二名的 logit 分差不超过阈值。开发集基线 2,366/2,500、难例 18/108。允许关闭时各头均选保留基线（[锁定记录](./runs/candidates/20261220T015049Z_58b9755c/lock.json)中的 -1；K=2 只是关闭时平局的处理）。为实际比较启用门控的效果，另从相同开发网格去除关闭和全开两端，按相同规则锁定 [0.35、0.75、0.35](./runs/candidates/20261220T015049Z_58b9755c/active_gates.json)。下文“门控”和预测 CSV 的 gated 均指这些实际开启的阈值。两份锁定记录都在读取本轮留出、官方集及其历史难例成绩前写出。

| 头与权重 | 最佳轮 | 开发直接 / 门控 | 随机留出直接 / 门控 | 其中 85 张历史难例直接 / 门控 |
| --- | ---: | ---: | ---: | ---: |
| 原模型 | — | 94.64% | 95.96% | 15 / 15 |
| [Top-2](./runs/candidates/20261220T015049Z_58b9755c/top2/joint/best.pt) | 4 | 94.52% / 94.56% | 95.84% / 95.84% | 18 / 17 |
| [Top-3](./runs/candidates/20261220T015049Z_58b9755c/top3/joint/best.pt) | 2 | 94.44% / 94.48% | 95.96% / 95.96% | 16 / 16 |
| [Top-5](./runs/candidates/20261220T015049Z_58b9755c/top5/joint/best.pt) | 4 | 94.56% / 94.56% | 95.96% / 96.04% | 17 / 16 |

### 去重官方集与历史诊断

以下上限是原始候选召回率，即始终能在候选中挑对时的 Top-1；条件准确率只在真类入围时计算。差距为上限减实际 Top-1，单位百分点。改对、改错和净增都是相对冻结基线的张数。386 张是多次研究过的、按旧模型失误定义的子集，**不是独立测试或 Kaggle 私榜**；不据此选择 K、训练目标或门控。

| 9,846 张，基线 9,400（95.47%） | Top-1 | 上限 | 差距 | 条件准确率 | 改对 / 改错 / 净增 | 其余 9,460 张净增 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-2 直接 | 95.49% | 98.82% | 3.33 | 96.63% | 73 / 71 / +2 | +1 |
| Top-2 门控 | 95.54% | 98.82% | 3.28 | 96.68% | 61 / 54 / +7 | +8 |
| Top-3 直接 | 95.46% | 99.42% | 3.96 | 96.02% | 60 / 61 / −1 | +3 |
| Top-3 门控 | 95.46% | 99.42% | 3.96 | 96.02% | 60 / 61 / −1 | +3 |
| Top-5 直接 | 95.44% | 99.87% | 4.43 | 95.57% | 60 / 63 / −3 | −3 |
| Top-5 门控 | 95.49% | 99.87% | 4.38 | 95.62% | 50 / 48 / +2 | +3 |

| 386 张，基线 94（24.35%） | Top-1 | 上限 | 差距 | 条件准确率 | 改对 / 改错 / 净增 | Rank-2 / 3 / 4 / 5 提升数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-2 直接 | 95（24.61%） | 286（74.09%） | 49.48 | 33.22% | 22 / 21 / +1 | 22 / — / — / — |
| Top-2 门控 | 93（24.09%） | 286（74.09%） | 50.00 | 32.52% | 16 / 17 / −1 | 16 / — / — / — |
| Top-3 直接 | 90（23.32%） | 335（86.79%） | 63.47 | 26.87% | 13 / 17 / −4 | 12 / 1 / — / — |
| Top-3 门控 | 90（23.32%） | 335（86.79%） | 63.47 | 26.87% | 13 / 17 / −4 | 12 / 1 / — / — |
| Top-5 直接 | 94（24.35%） | 374（96.89%） | 72.54 | 25.13% | 17 / 17 / 0 | 17 / 0 / 0 / 0 |
| Top-5 门控 | 93（24.09%） | 374（96.89%） | 72.80 | 24.87% | 13 / 14 / −1 | 13 / 0 / 0 / 0 |

原 Rank-2 至 5 的分母依次是 192、49、29、10。Top-2 直接提升 11.46% 的第二名，却破坏 21/94 个原本正确的答案；Top-3 只提升 1/49 个第三名。Top-5 新增的后排候选没有转成收益。全体的猫召回从 89.84% 提到 Top-2 直接的 91.05%，但狗从 92.21% 降到 91.20%。所有方法在每个评估组的十类召回、混淆矩阵（行真类、列预测）、分排名提升率及双侧精确配对 p 值均保存在[评估 JSON](./runs/candidates/20261220T015049Z_58b9755c/evaluation.json)和[离线报告](./runs/candidates/20261220T015049Z_58b9755c/report.html)。Top-2 门控在全体净增 7 张，p=0.576，且随机留出反而少对 3 张，不支持稳定提升。

**推理耗时。** RTX 5080 Laptop GPU，512 张一批，输入在 GPU，5 次预热后各 30 次交错测量，中位批耗时除以 512，不代表单张请求延迟。基线 74.87 μs/图。直接 / 门控相对增量分别为 Top-2 +2.55 / +3.00、Top-3 +2.88 / +2.44、Top-5 +2.78 / +2.71 μs/图。计入六视图、投影、原型相似度与候选交互，原型离线构建。门控只决定采纳与否，不跳过前向；小幅耗时波动不能当成加速。[逐次计时](./runs/candidates/20261220T015049Z_58b9755c/latency.json)

**下一步判断。** 若只看直接重排的开发整体，Top-5 少错于另两个头，但仍比基线少对 2 张；Top-2 最值得保留作低成本研究对照，不能据历史诊断上线。暂不建议直接全面解冻联合训练。较大的 K 已能覆盖多数真类，当前缺少的是在不损害 Rank-1 的情况下鉴别错排的证据。优先用新的独立来源评估或多种子复验是否能稳定净纠错，再考虑只解冻最后一个残差块做配对实验。

### 复现与产物

需要原始数据、已有固定划分与历史审计、三份外折权重、冻结基座和上文的 Airbench 参考代码。以下命令不重新训练原分类器：

```powershell
python candidate_features.py
$r = "runs/candidates/<新编号>"
python candidate_heads.py --run $r
python score_candidates.py --run $r
python candidate_report.py --run $r
python -m unittest discover -s tests -p "test_candidate*.py"
```

每个 `topK/{ce,pair,joint}` 各有配置、20 轮日志、最佳权重与开发阈值记录；主比较的 joint 子目录另有 oof_fit、dev、heldout、official 逐图 CSV（原始 ID、真类、原排名、候选与分数、基线/直接/门控输出等）。[推理代码](./score_candidates.py)的 load_locked 同时读取原基座、原型库和独立头；classify 接受 uint8 NCHW 输入，传入一个头及其阈值即可。记录目录受 Git 忽略，复用时需保留 [bank.pt](./runs/candidates/20261220T015049Z_58b9755c/bank.pt)、权重、配置和锁文件。

## X：训练时约束中间特征，复核 39 份预测

[100 张原共同错题的对照图册](./runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/20261220T012554Z_fa3f80f3/cases_39.html)把近期首次纠正的 3 张放在前面；[全部 386 张、39 份预测与错误交集](./runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/20261220T012554Z_fa3f80f3/cross_split_39.json)。32 份原系列记录加上另一训练划分的 4 份外观对照和 3 份回放实验，都是已有固定 386 张的首选预测。没有拿异划分数据训练或投票。原先 33 份全错的 100 张中，#7999（猫）只有 V 答对，#3149（狗）只有 X 答对，#5326（猫）只有另一划分的均衡续训答对。**97 张在 39 份预测中仍全错，其中 57 张错成同一类**。这 97 张中有鸟 20、猫 18、狗 15 张。这里只能说明这些运行尚未解决它们，不能证明永远解不了；也不能把不同模型各答对一张算成某个模型的成绩。

**原来训练里的错题不同。** [训练图 #18310](./train_images/train_18310.png)在课程标签中是卡车，原来的三份同划分预测都选狗，18 次裁剪也全部错。U、V、W 都仍选狗。X 在训练时给它的归一化权重是 9.43，保留完整取景，最终预测为卡车。该图很难辨认；没有据此修改课程标签。X 最终对 [45,000 张训练图、3,137 张训练难例和原先三份都错的 14 张](./runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/20261220T012554Z_fa3f80f3/training_scores.json)全部答对。拟合训练图不等于学会没看过的图片。

**检验第二组卷积以后的相似度偏移。** X 在 B 的训练配方上只加[两层近邻损失](./refine_hard.py)：第二组的通道均值与 0.25 倍最大值拼接、分类前的池化特征各算一次。按批居中、归一化、点积除以 0.07 后计算同类概率质量的负对数。排除自身，只拿折外错不超过一次的训练图作参考（合计 41,863 张，可在批内出现），参考端不回传梯度；无可靠同类则跳过该项。两层平均后系数 0.15。没有新增模型参数，测试时不做检索。仍以训练各组过线、整簇开发优先选权重。

第 22 轮锁定，开发 2,375/2,500、随机留出 2,400/2,500、[官方去重 9,415/9,846、固定难例 95/386](./runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/20261220T012554Z_fa3f80f3/independent/summary.json)。相对 B 改对 29 张、改错 37 张，相对 M 改对 23 张、改错 34 张。[逐层诊断](./runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/20261220T012554Z_fa3f80f3/layer_audit/summary.json)在原 100 张中，第二组前 20 名没同类的图 B → X 为 52 → 62，分类前为 95 → 91。#3149 分类前由 20 鹿变成 20 狗，但未观察到预期的普遍改善。保留 [X 提交](./runs/recent_hard/20261219T222200Z_1319a2ef/neighborhood/20261220T012554Z_fa3f80f3/independent/submission.csv)用于复核，不替换 [M 提交](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/independent/submission.csv)。两者去重整体相同，M 在固定难例上多对 11 张。95% 需要 367 张，M 为 106 张。官方数据经多次复核，不是全新盲测；无私榜标签。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$u = "runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf"
$w = "runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --neighborhood 0.15
$x = "$r/neighborhood/<训练打印的编号>"
python frozen_hard.py --trial $x --output "$x/independent"
$runs = (Get-Content "$w/competition_31.json" -Raw | ConvertFrom-Json).runs
$extra = @($runs.PSObject.Properties | Select-Object -Skip 3 -ExpandProperty Value) + @($x)
python compare_recent.py --primary $runs.A --other $runs.B --fresh $runs.C --extra @extra --output $x --include-hard
python trace_neighbors.py --archive $u --checkpoints $x $runs.B --output "$x/layer_audit"
python cross_split_misses.py --combined "$x/official_hard_32.csv" --context "$r/support_swap" --replay "runs/mistake_replay/20261220T010640Z_76d5e20f" --album
```

## V/W：是因为相似的训练图片练得不够吗？

用[同类配对](./paired_replay.py)做了一组对照，**没有把 386 张官方测试图或其标签用于配对**。在原 45,000 张训练图里，每类按三次折外错判数降序，再按末轮真类分差升序取 620 张主图，覆盖全部 3,137 张训练难例。每轮额外给每张主图混入一张同类图（像素占比 15%–40%），再做几何变换。所有原图保留，难例原始倍率 1.35，归一化后每类原图权重和 4,500，另有 620 张次视图。两组都从零训练 37 轮 1,850 步，用最后一轮，结构均为原 4,846,648 参数的 96-small。

V 的配图从原训练对照第二组卷积特征最相似的 16 张可靠同类中抽取，可靠指三次折外均对、且不属于主图。W 将 V 每轮的配图在类内打乱。两边主图顺序、配图集合及重复次数相同，每张固定训练难例额外作为主图 37 次，配图共 27,848 张不同训练图；229,400 对中有 228,870 对换了伙伴。主图与配图的平均余弦相似度 V 为 0.440，W 为 0.166。抽取计划见 [V](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_near/20261220T010511Z_125187be/schedule.json) 与 [W](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331/schedule.json)。

**[逐图对照图册](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331/transfer_35/cases.html) · [配对审计](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331/transfer_35/summary.json) · [原系列 31 份逐图预测](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331/official_hard_31.csv)**

| 固定权重 | 训练 | 训练难例 | 整簇开发 | 随机留出 | 官方去重 | 固定 386 张 |
|---|---:|---:|---:|---:|---:|---:|
| M 合并对照 | 45,000 | 3,137 | 95.12% | 96.16% | 95.62% | 106 |
| [V 相似配对](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_near/20261220T010511Z_125187be/independent/summary.json) | 44,995 | 3,134 | 94.52% | 95.88% | 95.26% | 89 |
| [W 同类打乱](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331/independent/summary.json) | 44,997 | 3,136 | 94.40% | 96.00% | 95.24% | 99 |

固定难例中只有 V 答对的 35 张、只有 W 答对的 45 张。与 M 相比，V 改对 42 张、改错 59 张，W 改对 46 张、改错 53 张。这一次并未观察到相似配对的净收益，不替换 M。原先 33 份都错的 100 张中，V 纠正 1 张，W 没有纠正；另有 99 张在这 35 份中都未被认对。在这 100 张对应的 176 张不同同类近邻中，两组分别额外回放主图 5,809 次；其中 143 张加权难例 V 认对了 142 张，W 全对。这是事后回查，并未通过测试样本选配图。两份 2,000 行的 [V 提交](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_near/20261220T010511Z_125187be/independent/submission.csv)和 [W 提交](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_shuffled/20261220T011257Z_323f9331/independent/submission.csv)都只保存在本地。

### 错误从哪一层开始？

**只在训练完成后**，[逐层检查](./trace_neighbors.py)分类前最后三个卷积组与实际池化后的向量。同一训练库，单原图、逐层按训练均值居中后检索 20 个最近邻，卷积组用通道均值与 0.25 倍通道最大值拼接。五个旧评审中最常见的错误答案作为固定对手，平票取较小类别编号。这个统计只解释相似性，不是新的分类规则。

在原先 33 份预测全部答错的 100 张里，[M 各层的前 20 名中没有同类](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_near/20261220T010511Z_125187be/layer_audit/summary.json)的图片数依次为 25、43、94、96；V 为 23、42、94、92。M 第二组还能检索到同类的 57 张中，56 张到分类前已无同类。这个子集特意挑了 M 也错的图，不能推断所有图片都这样，也不能认定只改某一层就能解决。

- [#379 鸟](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_near/20261220T010511Z_125187be/layer_audit/examples.json)：M 逐层的鸟 : 狗计数是 6:1 → 1:19 → 0:20 → 0:20。V 的第二组有 5 鸟、14 狗，但到分类前仍为 0:20，仍错。
- #7999 猫：之前 33 份预测均选蛙。三张最接近的同类训练样本 #5106、#39100、#36431 都在训练难例中，V 各自额外回放了 37 次。分类前 20 近邻由 M 的 0 猫、20 蛙变为 V 的 20 猫、0 蛙，V 选对。单个样本的前后变化不能证明由这三张训练图导致。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$u = "runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf"
$m = "runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8"
python train_dynamic.py --run $r --pair near
python train_dynamic.py --run $r --pair shuffled
$v = "$r/paired_near/<首次命令打印的编号>"
$w = "$r/paired_shuffled/<第二次命令打印的编号>"
python frozen_hard.py --trial $v --output "$v/independent"
python frozen_hard.py --trial $w --output "$w/independent"
python trace_neighbors.py --archive $u --checkpoints $m $v --output "$v/layer_audit"
python replay_transfer.py --archive $u --pairs $v $w --trace "$v/layer_audit" --output "$w/transfer_35"
```

## 哪些图反复错？相关的训练图练过吗？

固定 386 张的来源是官方 CIFAR-10 测试集（不是私榜），详见下方“共同错题的来源、训练近邻与回放”。原来的 29 份预测加上另一训练划分的四份对照，仍有 [100 张都错](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/transfer_33/cases.html)，其中 63 张连错误类别也一致。不同模型共享训练数据或父权重，不能当成 33 次独立试验。**这 100 张只用于解释原错误，不替换 386 张的考核口径。**

按原对照模型的分类前特征度量相似性，在 45,000 张训练图中检索。100 张里有 93 张的前 20 名没有同类，其余 286 张为 128 张；首个同类的排名中位数分别是 3,472 和 11。63 张预测一致且错的图里，有 60 张的 20 个最相似训练样本全部属于那个错误类。这是原对照网络中可观察的相似度，不等于人眼判断，更不是确认了标签错误。

只在训练完成后，用真类限制检索以核对训练记录。100 张各取最接近的三张同类，去重为 176 张训练图，其中 143 张本来就被判为训练难例；U 额外回放了这 176 张共 2,073 次，认对其中 138/143 张训练难例。[逐图数据](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/transfer_33/diagnosis.json)和[汇总](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/transfer_33/summary.json)。例如官方去重行 #379 是鸟，前 20 名全是狗，最近同类排第 68。训练鸟 #7068 与 #32047 额外回放 15 和 10 次，U 都答对，#379 仍判狗。**训练图按训练集内部的折外错误赋权，未按这些测试近邻、标签或 ID 采样。**

## 训练集分数校正与是否改猜第二名

[离线试验](./calibrate_airbench.py)用 45,000 张训练图，在三个折外快照分别测试 9 个前两名分差阈值。27 种规则中 26 种净损失，唯一净增的一种仅增加 1 张。[第 18 轮分差 ≤ 0.2 的 847 次换答](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/calibration/20261220T010106Z_f79d701c/switch_check.json)在前两次都错的子集净多对 14 张，但训练折外总体净少对 30 张。不能根据已知对错决定何时换答。

另用最后一次折外分数学习线性校正，把矩阵左乘到原来的 10×352 分类权重，不改变推理结构。前两次均错的训练图分别按 1、2、4、8 倍处理，逐类归一。[整簇验证](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/calibration/20261220T010106Z_f79d701c/curve.json)分别为 2,379、2,378、2,380、2,378 / 2,500；固定 **开发** 难例分别 35、36、35、36 / 120，均低于 M 的 37 / 120。保留 M，逐个张量核对权重完全相同，没有把它当新模型再次测试或计票。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$u = "runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf"
python replay_transfer.py --archive $u --output "$u/transfer_33_new"
python calibrate_airbench.py --base "runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8" --panel "$r/dual_selection/20261219T234609Z_95aad4cf/panel.json"
```

## U：固定训练难例的动态回放与跨划分复核

[跨划分诊断](./runs/recent_hard/20261219T222200Z_1319a2ef/support_swap/summary.json)核对了两套训练划分、去重官方数据和 386 张固定难例。两套训练集均为 45,000 张，共用 42,568 张。另一划分的四个模型分别答对 83、88、75、95 张，共救回前 28 份权重均错的 106 张中的 4 张（#1472、#8663、#9241、#9666）。它们没有被当作原划分的教师或合并成员。

在 42,568 张公共图上计算特征中心，在相同的公共库中做 20 近邻检索。四张被救回的图在原对照特征下都没有同类近邻，换成另一对照的特征后有三张出现同类近邻。反之，只换训练图检索库、不换原对照特征，这四张仍然全部没有同类近邻。[逐图检查](./runs/recent_hard/20261219T222200Z_1319a2ef/support_swap/support.csv)是相关性证据，不能据此断定加入了某几张训练图就能消除错误。

[U 训练](./train_dynamic.py)只使用原划分，训练难例、验证和留出 ID 不变。每类按折外错判数降序、末轮分差升序确定最难 20%，从最难 20% 和其余 80% 各随机取 310 张，每轮重抽、重新生成变体。每张原图保留，每类基础权重归一至 4,500，固定 3,137 张难例的归一化前倍率为 1.35；额外视图统一权重 1。复核 37 轮共 229,400 次额外抽取，每轮无重复，未混入验证或留出 ID。[难例平均多看 12.75 次，其他图 4.52 次](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/exposure.csv)。

[最终权重](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/training_scores.json)训练 44,992/45,000，训练难例 3,129/3,137（99.74%），整簇验证 94.24%，随机留出 96.04%。[官方去重测试](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/independent/summary.json)9,403/9,846（95.50%），独立难例 89/386（23.06%）。相对原随机对照改对 52、改错 45；相对 M 改对 44、改错 61。首次救回 #5117（鹿）与 #7226（马），但没有超过 M。原系列 [29 份对照](./runs/recent_hard/20261219T222200Z_1319a2ef/dynamic/20261220T005024Z_1aa632cf/official_hard_29.csv)中仍有 104 张共同错题。另算不同划分的四份结果后为 100 张；不把跨划分数据混入原训练评价。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python split_support.py --archive "runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261220T004034Z_ce51c36f" --context "runs/context/20261219T231745Z_004a7abe" --output "$r/support_swap_new"
python train_dynamic.py --run $r
$u = "$r/dynamic/<训练打印的运行编号>"
python frozen_hard.py --trial $u --output "$u/independent"
```

## S/T：训练时抵消折外偏差与扩大参数合并

S 在 B 的 24 轮同种子配方中做一项改变：将一半分类交叉熵换成“学生 logits 加 0.8 倍折外先验”后的交叉熵。先验为训练图三次折外 logits 均值，逐图减去最大值并截断至 [−4, 0]。旧模型越偏向某个错误类别，学生就越需要克服它；推理时完全移除先验。思路借鉴 [Clark 等的偏差专家](https://arxiv.org/abs/1909.03683)，本项目的折外预测也包含有效的类别信息，不能假定全是偏差。

[S 在第 21 轮锁定](./runs/recent_hard/20261219T222200Z_1319a2ef/debias/20261220T003629Z_73472712/training_scores.json)。[开发诊断](./runs/recent_hard/20261219T222200Z_1319a2ef/debias/20261220T003629Z_73472712/rival_probe.json)显示在 116 张至少两位验证参照模型错到同一类的图片上，B → S 选中该错误类别 79 → 71 张，但答对数只从 31 增至 34。其余错误换成了不同的类别。固定独立难例里，S 纠正了 M 的 31 个错误，同时新增 31 个，#8584（狗）与 #6649（鹿）首次被纠正。

T 在 M 的合并流程下，使用 15 个来自同一父权重的候选（A、B、D–K、N、P–S），排除重复轨迹、重新初始化的模型和已合并的 M。[四选一](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261220T004034Z_ce51c36f/selection.json)只用训练门槛和整簇验证，在 15 份权重的平均增量上乘以 1.3984 后重估 BN。下表均在训练 45,000 张与训练难例 3,137 张上全对。

| 方案 | 整簇验证 | 随机留出 | 官方去重总体 | 386 张独立难例 |
| --- | ---: | ---: | ---: | ---: |
| M | 95.12% | 96.16% | 95.62% | 106 |
| [S](./runs/recent_hard/20261219T222200Z_1319a2ef/debias/20261220T003629Z_73472712/independent/summary.json) | 94.80% | 95.72% | 95.20% | 106 |
| [T](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261220T004034Z_ce51c36f/independent/summary.json) | 95.08% | 96.16% | 95.62% | 102 |

[28 份预测](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261220T004034Z_ce51c36f/official_hard_28.csv)仍共同错 106 张，其中 69 张一致错判。保留 M 为主要候选；模型间差异不能视为私榜收益。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --debias 0.8
$s = "$r/debias/<训练输出编号>"
python frozen_hard.py --trial $s --output "$s/independent"
$paths = (Get-Content "runs/recent_hard/20261219T222200Z_1319a2ef/rotation/20261220T003002Z_35178f8d/competition_26.json" -Raw | ConvertFrom-Json).runs
$members = foreach ($key in 'ABDEFGHIJKNPQR'.ToCharArray()) { $paths.PSObject.Properties[[string]$key].Value }
$members += $s
python merge_airbench.py --run $r --panel "$r/dual_selection/20261219T234609Z_95aad4cf/panel.json" --members @members
$t = "$r/merge/<合并输出编号>"
python frozen_hard.py --trial $t --output "$t/independent"
```

## R：训练时识别方向

参照 [Sun 等的联合旋转任务](https://proceedings.mlr.press/v119/sun20b/sun20b.pdf)的思路，只在训练阶段加入旋转监督，不增加投影层或推理参数，也不在测试时更新模型。B 的每个 batch 取打乱后的前 1/16 原图，生成 0/90/180/270 度四种无插值视图，用第二阶段的 256 个通道分成四组计算方向分数，旋转交叉熵系数 0.08。辅助前向单独使用批统计，不更新推理用的 BN 缓冲区。

[训练记录](./runs/recent_hard/20261219T222200Z_1319a2ef/rotation/20261220T003002Z_35178f8d/training_scores.json)中第 22 轮锁定，训练 45,000 张和固定训练难例 3,137 张均全对。整簇验证 94.84%、随机留出 96.04%、[官方去重](./runs/recent_hard/20261219T222200Z_1319a2ef/rotation/20261220T003002Z_35178f8d/independent/summary.json)总体 95.45%、固定独立难例 99/386。比 M 改对 26 张、改错 33 张。#1074 与 #6688（猫）首次被正确识别，但[26 份候选](./runs/recent_hard/20261219T222200Z_1319a2ef/rotation/20261220T003002Z_35178f8d/official_hard_26.csv)仍有 108 张共同错题，不替换 M。

[方向诊断](./runs/recent_hard/20261219T222200Z_1319a2ef/rotation/20261220T003002Z_35178f8d/orientation_probe.json)在锁定后进行。2,500 张整簇验证图的四个方向共 10,000 个视图，方向答对 74.32%；其中原 120 张验证难例的方向答对 58.96%，其余图 75.09%。这是方向任务，不是分类提高的证据。辅助信号已学到，但未转化为固定独立难例的整体增益。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --rotation 0.08
$trial = "$r/rotation/<运行编号>"
python frozen_hard.py --trial $trial --output "$trial/independent"
python orientation.py --trial $trial --panel "$r/dual_selection/20261219T234609Z_95aad4cf/panel.json"
```

## Q：容易被像素扰动改变判断的训练图片

只用训练图与训练折外结果找竞争类。对每类挑 300 张，优先选多次混淆到同一类的图片，再按真实类与竞争类分差排序。固定父模型，对每张图做两次单级 RGB 调整，逐通道最多改 2/255，保留原标签。3,000 张中，2,297 张有反复出现的竞争类别；父模型原来答对 2,907 张，其中 2,778 张在扰动后转错。B 的训练流程额外每轮回放这 3,000 张变体。

[第 17 轮锁定](./runs/recent_hard/20261219T222200Z_1319a2ef/boundary/20261220T002342Z_28f2f8d6/training_scores.json)：训练 44,999/45,000，固定训练难例 3,137/3,137，整簇验证 94.48%。[独立评估](./runs/recent_hard/20261219T222200Z_1319a2ef/boundary/20261220T002342Z_28f2f8d6/independent/summary.json)随机留出 95.84%，官方总体 95.40%，固定难例 99/386。相对 M 改对 34、改错 41，仅 #5287（鹿）和 #6966（狗）是此前 24 份候选共同错题中首次改对的图片。仍有 110 张 [25 份候选全错](./runs/recent_hard/20261219T222200Z_1319a2ef/boundary/20261220T002342Z_28f2f8d6/official_hard_25.csv)。

[锁定后的单视图扰动检查](./runs/recent_hard/20261219T222200Z_1319a2ef/boundary/20261220T002342Z_28f2f8d6/boundary_probe.json)只使用整簇验证集，未参与训练或选模。对于同一个父模型生成的扰动，B → Q 从 56.44% 提升至 78.88%；改由各模型自己产生扰动，则从 48.68% 降至 45.24%。这说明对固定来源扰动的适应不能代表一般鲁棒性。不替换 M。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$b = "runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --boundary
$q = "$r/boundary/<训练打印的运行编号>"
python frozen_hard.py --trial $q --output "$q/independent"
python boundary_views.py --trial $q --reference $b
```

## 旧模型分数融合的可验证上限

[复核程序](./fusion_bound.py)在冻结的 386 张独立图上逐一重放前 24 份权重，核对数据、模型哈希与全部 9,264 个首选预测，再分析各自十类分数。此前 112 张全错只约束从首选项中挑选，不足以约束完整分数融合。

- 102 张图存在同一个竞争类别，在全部 24 个模型中都严格高于真实类别。即使允许每张图单独选择模型权重，只要权重非负、和为正、每个模型对各类别使用同一个系数，这些图仍无法判对。
- 更一般地，若存在一个竞争类别分数的凸组合，在每个模型中都严格高于真实类别，那么对任意上述模型加权，组合分仍高于真实类，至少一个竞争类必胜。程序为每张图验证这个条件，不把数值求解失败当作证明，也不将测试标签用于训练或选择可部署权重。
- [逐图证据](./runs/recent_hard/20261219T222200Z_1319a2ef/bounds24/bounds.json)：对原始 logits 有 107 张不可纠正，故最多 **279/386（72.28%）**；对原始 softmax 概率有 108 张不可纠正，故最多 **278/386（72.02%）**。这些是上界，不是可达到的精度。最小核验分差分别为 0.015625 和 0.00413。结论限于固定的 24 份六视图预测，不是其他权重、参数合并、分类别非线性方法或新训练模型的一般上限。

```powershell
python fusion_bound.py --archive "runs/recent_hard/20261219T222200Z_1319a2ef/paired_teacher/20261220T001410Z_32ac6b93" --output "outputs/fusion_check_new"
```

## P：同一增强视图上的双教师蒸馏

[预检](./runs/recent_hard/20261219T222200Z_1319a2ef/mentor_pair.json)只看整簇验证集。M 与 O 的六视图 logits 直接平均后，对 2,500 张中的 2,390 张答对，比单独 M 多 12 张；但 120 张验证难例从 37 张减少到 34 张。这是互补性诊断，不是提交方案。

学生沿用 B 的训练设置，仍是单个 96-small。M、O 只看学生训练时相同的课程训练图与增强。保留真实标签监督和难例加权，另加权重 0.4 的温度 2 蒸馏损失：只平均对当前视图判断正确的教师概率分布，无教师答对时该项为零。24 轮 1,080,000 张次中，两个教师都答对 1,064,911 次，只有一个答对 13,727 次，均错 1,362 次。推理不需要教师。

[第 22 轮锁定](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_teacher/20261220T001410Z_32ac6b93/training_scores.json)：训练 45,000 张和固定训练难例 3,137 张全对，整簇验证 95.04%，随机留出 95.92%，[官方去重](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_teacher/20261220T001410Z_32ac6b93/independent/summary.json)总体 95.25%，独立难例 92/386。相对 M 改对 16 张、改错 30 张。两教师共同错判的 235 张中 P 纠正了 8 张，但均已有其他模型判对。[24 份预测](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_teacher/20261220T001410Z_32ac6b93/official_hard_24.csv)仍有 112 张全错、71 张一致错误。没有理由用 [P 提交](./runs/recent_hard/20261219T222200Z_1319a2ef/paired_teacher/20261220T001410Z_32ac6b93/independent/submission.csv)替换 M。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$m = "runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8"
$o = "runs/recent_hard/20261219T222200Z_1319a2ef/muon/20261220T000627Z_e18db99b"
$k = "runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf"
python paired_teacher.py --teachers $m $o --panel "$k/panel.json" --output "$r/mentor_pair_new.json"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --mentors $m $o
$p = "$r/paired_teacher/<本次运行编号>"
python frozen_hard.py --trial $p --output "$p/independent"
```

## O：保持 96-small 结构，从零训练 Muon 卷积权重

[训练脚本](./train_muon.py)参考上游 [Airbench 94 Muon](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py) 的更新方式，但没有换成 94 网络。仅对九个可训练卷积核按输出通道展开，使用三步 Newton–Schulz 更新；白化偏置、BN 偏置和分类头仍用 Nesterov SGD。保留 96-small 的 4,846,648 个参数、原训练划分、原额外抽样和逐图权重；按抽样次数归一化权重，前十轮逐渐加权。卷积峰值学习率 0.12，线性衰减，BF16 混合精度，45 轮。分类头的步长按上游 /256 与本网络 /9 的输出比例换算，不保证在新宽度下最优。训练时长、初始化及其他训练细节与 M 不同，不是仅替换优化器的因果对照。

[第 44 轮](./runs/recent_hard/20261219T222200Z_1319a2ef/muon/20261220T000627Z_e18db99b/training_scores.json)训练 45,000/45,000、固定训练难例 3,137/3,137；整簇验证 94.48%，随机留出 95.44%，[官方总体](./runs/recent_hard/20261219T222200Z_1319a2ef/muon/20261220T000627Z_e18db99b/independent/summary.json) 9,358/9,846（95.04%），固定难例 93/386。对比 M 改对 45、改错 58，不替换 M。O 首次纠正 #144（鸟）、#5620（鸟）、#5740（狗）。[23 份逐图对照](./runs/recent_hard/20261219T222200Z_1319a2ef/muon/20261220T000627Z_e18db99b/official_hard_23.csv)显示仍有 112 张全部判错，其中 71 张错误答案完全一致。只从已有首选项里挑答案最多可对 274/386 张，这不代表新模型的上限。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python train_muon.py --run $r
$o = "$r/muon/<运行编号>"
python frozen_hard.py --trial $o --output "$o/independent"
```

## N：只从训练图中挖掘导致错判的取景变化

[挖掘脚本](./geometry_mining.py)冻结同一整簇随机对照，逐张比较原图与八个视图（上下左右各平移 3 像素、旋转 ±10°、中心采样尺度 0.85 和 1.15）。训练单视图本来正确的 44,898 张中，有 3,955 张至少在一个视图出错，其中 1,133 张属于原有 3,137 张训练难例。最坏分差出现在 0.85 中心采样尺度（放大并裁边）的有 2,651 张；这一变化也涉及插值，不是主体大小的独立因果证据。

每类优先选从对变错的图，不足则用最坏分差最小的正确样本补足 300 个，总计 [3,000 个训练样本](./runs/recent_hard/20261219T222200Z_1319a2ef/geometry/20261219T235905Z_fa3bd28c/geometry.csv)，其中 2,843 个真实翻转。保留 B 的训练和原有权重，在每轮各增加一张最困难视图，隔轮水平镜像，不二次放大难例权重。每类每轮总权重约 4,800；更新次数与 B 相同，实际前向图数更多。

[第 23 轮](./runs/recent_hard/20261219T222200Z_1319a2ef/geometry/20261219T235905Z_fa3bd28c/training_scores.json)训练 45,000 张与固定训练难例 3,137 张均全对。**[未参与挖掘的复合变换](./runs/recent_hard/20261219T222200Z_1319a2ef/geometry/20261219T235905Z_fa3bd28c/geo_probe.json)** 要求原图和四个新视图全部正确：B → N 在 3,955 张易受扰动训练图上为 3,551 → 3,883，在 2,500 张未训练的整簇验证图上仅 2,136 → 2,138。说明对训练图片的其他位置和视角更稳定，未体现为陌生图片的同等收益。

正常六视图整簇验证 94.68%，随机留出 96.08%，[官方去重总体](./runs/recent_hard/20261219T222200Z_1319a2ef/geometry/20261219T235905Z_fa3bd28c/independent/summary.json) 95.45%，386 张独立难例 102/386（相对 B 改对 40、改错 41），未超过 M 的 106/386。[22 份候选](./runs/recent_hard/20261219T222200Z_1319a2ef/geometry/20261219T235905Z_fa3bd28c/official_hard_22.csv)仍共同错 115 张。原 386 张和 3,137 张定义不变。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$b = "runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --geometry
$n = "$r/geometry/<训练打印的运行编号>"
python frozen_hard.py --trial $n --output "$n/independent"
python geo_probe.py --reference $b --trial $n
```

## M：同源权重合并

[合并脚本](./merge_airbench.py)借鉴 [Model Soups（ICML 2022）](https://proceedings.mlr.press/v162/wortsman22a.html)，只合并从同一对照权重继续训练的 96-small。排除不同初始化的 C，K/L 只保留 K，防止同一条训练轨迹重复计权。比较十份权重与按整簇验证排序的前五份，各自尝试直接平均、把平均参数增量缩放到各成员距父模型的均方根距离（倍率上限 2）。仅在 FP32 合并模型参数，BN 统计全部用相同顺序的 45,000 张训练图重估。部署时仍为一个 4,846,648 参数的模型。

[四种候选](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/selection.json)先检查训练困难组门槛，再比较整簇验证与固定开发难例正确数。锁定 D、E、B、K、A 五份增量均值乘 1.372635 的版本。记录的 epoch 是候选序号，并非实际训练轮次。[训练集 45,000/45,000、训练难例 3,137/3,137](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/training_scores.json)均通过 95% 门槛。

| 模型 | 整簇验证 | 随机留出 | 官方去重总体 | 独立难例 |
| --- | ---: | ---: | ---: | ---: |
| B | 95.00% | 95.80% | 95.56% | 103/386 |
| [B 仅重估 BN](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235508Z_90012587/independent/summary.json) | 94.48% | 95.96% | 95.31% | 101/386 |
| [M 合并并重估 BN](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/independent/summary.json) | 95.12% | 96.16% | 95.62% | 106/386 |

M 在固定难例上相对 B 改对 29、改错 26，净增 3 张，仍未达到 367/386。#5076（卡车）首次改对，仍有 115 张在[21 份候选预测](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/official_hard_21.csv)中全部判错。这个计数不含单独重估 BN 的诊断对照。[M 提交](./runs/recent_hard/20261219T222200Z_1319a2ef/merge/20261219T235258Z_3dc264a8/independent/submission.csv)与 B 相差 96 张，无法判定私榜净收益。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$k = "runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf"
$runs = (Get-Content "$k/competition_20.json" -Raw | ConvertFrom-Json).runs
$members = foreach ($key in 'ABDEFGHIJK'.ToCharArray()) { $runs.PSObject.Properties[[string]$key].Value }
python merge_airbench.py --run $r --panel "$k/panel.json" --members @members
# 仅校准 B 的 BN 时，将 @members 改为 $runs.B
$m = "$r/merge/<新输出编号>"
python frozen_hard.py --trial $m --output "$m/independent"
```

## K/L：同一次训练按整体或难例成绩选模

继续使用 B 的 96-small 架构、难例加权及增强，训练种子改为 5032。训练前由同一整簇划分的三个旧模型（随机对照、低相似度重采样、折外加权）选定至少两个模型判错的 [120 张验证图](./runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf/panel.json)。**它们不是 386 张独立难例**。两种选模都优先满足原来的训练困难组门槛。K 先看验证总正确数；L 先看这 120 张的正确数，再看总体。两份权重来自同一次 24 轮训练，[同时锁定](./runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf/lock.json)后才评估独立集。两组固定 3,137 张训练难例均全对。

| 选模 | 轮次 | 训练总体 | 整簇验证 | 验证难例 | 官方去重总体 | 固定独立难例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [K 整体优先](./runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf/independent/summary.json) | 23 | 45,000/45,000 | 95.00% | 27/120 | 95.43% | 99/386 |
| [L 难例优先](./runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf/hard_first/independent/summary.json) | 15 | 44,998/45,000 | 94.56% | 37/120 | 95.19% | 100/386 |

验证难例净增 10 张，但独立难例仅改对 19、改错 18，官方总体反而减少 24 张。另对 A–J 十个已锁定模型作[回顾性检验](./runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf/transfer.json)：与独立难例正确数的 Spearman 相关系数，验证总体约 0.35、验证难例约 0.18。移除任意一个模型后后者范围约 −0.03 到 0.36，样本量小且训练方法相关；不能把这个验证子集当作可靠的外部成绩预测器。K 和 L 是两个权重，不是两次独立复现。[20 份逐图结果](./runs/recent_hard/20261219T222200Z_1319a2ef/dual_selection/20261219T234609Z_95aad4cf/official_hard_20.csv)中仍有 116 张全错。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --seed 5032 --dual-selection
$k = "$r/dual_selection/<运行编号>"
python frozen_hard.py --trial $k --output "$k/independent"
python frozen_hard.py --trial "$k/hard_first" --output "$k/hard_first/independent"
python selector_transfer.py --run $k --archive "runs/recent_hard/20261219T222200Z_1319a2ef/evidence_mix/20261219T233929Z_36fe4a53/competition_18.json"
```

## J：共同错题盲读与低响应区域混合

[盲读图册](./runs/recent_hard/20261219T222200Z_1319a2ef/blind_read/review.html)收录 17 个模型全错的 120 张图。将固定 386 张独立难例和另外 126 张按近似类别比例抽取的非难例混排，两次用不同的随机顺序、仅提供放大的原图和十类选项，让两个隔离的 AI 会话逐张盲读。它们是同类模型的两次读图，不是人类标注、独立训练的分类器或对数据集真值的裁决。盲读结果仅用于诊断，未用于训练、阈值选择、提交或改标签。

| 分组 | 第一次答对 | 第二次答对 | 两次都对 | 两次给同一错误答案 |
| --- | ---: | ---: | ---: | ---: |
| 对照 126 张 | 112 | 115 | 107 | 5 |
| 独立难例 386 张 | 202 | 197 | 156 | 104 |
| 其中 17 个模型全错的 120 张 | 49 | 51 | 39 | 45 |

[原始统计](./runs/recent_hard/20261219T222200Z_1319a2ef/blind_read/results.json)与[逐行记录](./runs/recent_hard/20261219T222200Z_1319a2ef/blind_read/inspection.csv)。在 39 张两次盲读都对的共同错题中，28 张旧模型连错答都一致，34 张在对照模型最近 20 个训练特征中没有同类。说明部分共同错误在其他视觉判断方式下可以纠正，但不能把盲读成绩当作 Airbench 的准确率。

[J 训练](./evidence_mix.py)保持 B 的网络、数据划分和难例权重。用训练集对照模型的末层特征，在训练图的 3×3 位置中保护对真实类贡献最大的五处及并列位置。半批样本在低贡献处最多混入 65% 随机训练图的模糊版本，最后六轮衰减。此前特别不稳定的图片仍保留干净视图。该掩码不是分割标签，不能保证只改变背景。

第 24 轮锁定：[训练集](./runs/recent_hard/20261219T222200Z_1319a2ef/evidence_mix/20261219T233929Z_36fe4a53/training_scores.json) 45,000/45,000、训练难例 3,137/3,137，整簇验证 94.76%。[独立评估](./runs/recent_hard/20261219T222200Z_1319a2ef/evidence_mix/20261219T233929Z_36fe4a53/independent/summary.json)随机留出 96.08%，官方去重总体 95.48%，固定难例 93/386。相对 B 改对 32、改错 42。原始 120 张共同错题只救回 #3980（马），[18 个模型](./runs/recent_hard/20261219T222200Z_1319a2ef/evidence_mix/20261219T233929Z_36fe4a53/official_hard_18.csv)还共同错 119 张。保留 B，不将 J 的训练满分解释为泛化达标。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$i = "runs/recent_hard/20261219T222200Z_1319a2ef/spectrum/20261219T232718Z_8fe93dbe"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --evidence-mix 0.65
$j = "$r/evidence_mix/<本次运行编号>"
python frozen_hard.py --trial $j --output "$j/independent"
# 以下复核原有两次盲读，读取已保存的答案，不生成新答案。
python blind_check.py evaluate --directory "$r/blind_read" --previous "$i/official_hard_17.csv" --trial $j
```

## I：频谱线索与跨图幅度混合

先在 45,000 张训练图上做[折外诊断](./spectrum_study.py)：移除每通道均值、标准化对比度，仅用傅里叶幅度训练三折岭分类器，不使用相位。按每类真实类别得分从低到高分五组，每组 9,000 张，CNN 反复错判数依次为 1,127、762、542、409、297。[1,503 张稳定错题](./runs/recent_hard/20261219T222200Z_1319a2ef/spectrum_study.json)中，幅度分类器排除真值后的首选类别与 CNN 的错误答案相同 519 次；在相同真实类和折内打乱配对，2,000 次置换平均约 294 次。此关联不证明纹理是错判原因。

I 保留 B 的网络、父权重、抽样、种子和损失。参考 [FACT](https://arxiv.org/abs/2105.11120) 和 [APR](https://arxiv.org/abs/2108.08487)，在原几何和颜色增强之外的另一半批次上，先混入随机训练图 0–40% 的非直流幅度，保持原图相位、均值和标签；极易错的样本沿用原无遮挡视图。独立随机数流；最后 6 轮逐渐降低混合强度。

[单视图压力测试](./runs/recent_hard/20261219T222200Z_1319a2ef/spectrum/20261219T232718Z_8fe93dbe/spectrum_probe.json)用 2,500 张整簇验证图和四组相同的训练供体抽样，不是 10,000 张独立图片。40% 异类混合下，B 到 I 从 87.61% 升到 90.94%；相同类与不同类供体引起的差距从 2.26 降至 0.92 个百分点。然而[第 18 轮锁定权重](./runs/recent_hard/20261219T222200Z_1319a2ef/spectrum/20261219T232718Z_8fe93dbe/training_scores.json)虽在训练总体、3,137 张训练难例全对，六视图整簇验证为 94.64%，[官方去重总体](./runs/recent_hard/20261219T222200Z_1319a2ef/spectrum/20261219T232718Z_8fe93dbe/independent/summary.json)为 95.12%，固定难例 96/386。与 B 相比改对 34 张、改错 41 张；[前 16 个模型的 120 张共同错题](./runs/recent_hard/20261219T222200Z_1319a2ef/spectrum/20261219T232718Z_8fe93dbe/official_hard_17.csv)没有一张被 I 修正。合成扰动改善没有转化为独立难例收益，不替换 B。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$b = "runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab"
python spectrum_study.py --output "$r/new_spectrum_study.json"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --spectrum 0.4
$i = "$r/spectrum/<本次运行编号>"
python frozen_hard.py --trial $i --output "$i/independent"
python spectrum_probe.py --base $b --trial $i
```

## H：训练时遮挡最有影响的特征位置

借鉴[表征自挑战](https://publications.ri.cmu.edu/storage/publications/2020/07/RSC_ECCV2020.pdf)，在 B 配方上仅增加训练损失，不改网络和推理。对于已正确分类的样本，固定原本最强的竞争类别，计算从末层 3×3 特征图中移除每个位置会使分类分差减少多少。若最大降幅为正，用 40% 遮挡后的交叉熵和 60% 原始交叉熵，最后六轮逐步撤去遮挡。已判错的图片仍按原有难例加权训练。遮挡的是特征位置，并不等价于删除某一块原图。

[训练记录](./runs/recent_hard/20261219T222200Z_1319a2ef/challenge/20261219T231530Z_0ed513b3/training_scores.json)：同种子、同初始化、同 24 轮预算，按训练门槛与整簇验证选中第 17 轮。45,000 张训练图、3,137 张训练难例均全对。整簇验证 94.68%，随机留出 95.88%，[去重官方测试](./runs/recent_hard/20261219T222200Z_1319a2ef/challenge/20261219T231530Z_0ed513b3/independent/summary.json) 95.46%。386 张独立难例中答对 99 张（25.65%），相对 B 改对 34 张、改错 38 张，未超过 B 的 103 张，更未达到目标 367 张。

[单视图机制检验](./runs/recent_hard/20261219T222200Z_1319a2ef/challenge/20261219T231530Z_0ed513b3/spatial_probe.json)：将九个位置分别遮挡，整簇验证中至少一次改变答案的图片从 B 的 40 张降至 H 的 22 张，但原图及九次遮挡都正确的仅从 2,333 增至 2,335。稳定不等于正确。原 15 个模型全错的 121 张中，只有 #9641（鸟）被 H 首次纠正。[16 模型复查](./runs/recent_hard/20261219T222200Z_1319a2ef/challenge/20261219T231530Z_0ed513b3/official_hard_16.csv)仍有 120 张全错，其中 78 张答案一致。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
$b = "runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --challenge 0.4
$h = "$r/challenge/<训练输出编号>"
python frozen_hard.py --trial $h --output "$h/independent"
python spatial_probe.py --base $b --trial $h
```

## 折外非目标蒸馏：G

维持 B 的网络、初始化、采样、难例权重、随机种子和 24 轮训练，另加系数 0.5 的[非目标类别蒸馏](./oof_distill.py)。借鉴 [Zhao 等的 DKD](https://arxiv.org/abs/2203.08679)，这里只蒸馏非目标部分，不把教师的错误首选当真值。每张训练图取未见过它的同一折教师在第 12、15、18 轮的预测，删除真实类后在其余九类按温度 2 求概率，平均三次分布。用温度平方缩放逐图 KL 损失，保留真实标签交叉熵和易混类别分差约束。核对折号、索引、预测、划分与权重文件哈希；不使用外部、验证或留出标签生成教师。三次快照不是三份独立模型。

[G 锁定第 21 轮](./runs/recent_hard/20261219T222200Z_1319a2ef/distill/20261219T230828Z_74bfd58b/training_scores.json)：训练 45,000/45,000，固定训练困难 3,137/3,137，整簇验证 94.52%。[独立评估](./runs/recent_hard/20261219T222200Z_1319a2ef/distill/20261219T230828Z_74bfd58b/independent/summary.json)为留出 96.04%、去重官方总体 95.41%、固定独立困难 93/386。相对 B（103/386）改对 29、改错 39；不替换 B。此前 14 个模型全错的 #1913（蛙）、#9117（狗）此次首次改对。去重行号不是竞赛 ID。

[15 模型独立逐图对照](./runs/recent_hard/20261219T222200Z_1319a2ef/distill/20261219T230828Z_74bfd58b/official_hard_15.csv)中 121 张全错，82 张连错误类别都一致。即使事后挑选每张图最好的首选答案，也只有 265/386，离目标 367/386 还差 102 张。这个上限仅针对现有首选项，不是其它模型的理论极限。[竞赛逐图对照](./runs/recent_hard/20261219T222200Z_1319a2ef/distill/20261219T230828Z_74bfd58b/competition_15.csv)有 462 张分歧；没有竞赛真值，不将分歧视为错误。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python refine_hard.py --run $r --epochs 24 --peak 0.06 --invariance --distill 0.5
$g = "$r/distill/<训练输出编号>"
python frozen_hard.py --trial $g --output "$g/independent"
# $b 到 $f 指以下各实验的对应运行目录，按字母顺序传入。
python compare_recent.py --primary $r --other $b --fresh $c --extra $d $e $f $g --include-hard --output $g
```

## 共同错题的来源、训练近邻与回放

386 张是**官方 CIFAR-10 测试集的困难子集，不是课程 Kaggle 私榜**。本机的 `data/cifar-10-batches-py/test_batch` 原有 10,000 张。剔除与竞赛图相同或镜像的 18 张、另 136 张近重复后保留 9,846 张。此前固定的五个模型（96、96-small、RegMixup、翻转 1409、历史最佳对照）至少三个答错的共 386 张。[固定名单](./frozen_hard.py)用 ID 摘要核验。八个旧模型加 A–D 均错的 126 张是其中子集，不重新定义目标。

[近邻图册](./runs/recent_hard/20261219T222200Z_1319a2ef/neighbors_ef/neighbors.html)和[逐图记录](./runs/recent_hard/20261219T222200Z_1319a2ef/neighbors_ef/neighbors.csv)展示查询图、训练集中最相似的三张、以及已知标签后筛出的最相似三张同类图。ID 是去重后行号。检索用整簇随机对照的分类前特征，减去 45,000 张训练图的中心后计算余弦相似度。前 20 个训练近邻里没有任何同类的比例为：共同错题 115/126，其他难例 106/260，剩余图片 80/9,460。这是**模型表征**中的错位，并不等于数据中根本没有同类图。对照模型本身参与了共同错题筛选；用未参与该筛选的新 E、F [重新提取特征](./runs/recent_hard/20261219T222200Z_1319a2ef/neighbor_audit/comparison/feature_comparison.json)，同一批 126 张中分别仍有 115、114 张前 20 名没有同类。

**诊断和训练严格分开**：不把官方图片、上述查询结果或其标签输入训练。两组均沿用 B 的架构、父权重、种子、24 轮与选模准则，分别在 B 上改一个方向：

- E 在现有 352 维特征上加单视图[监督对比损失](https://arxiv.org/abs/2004.11362)（温度和系数均 0.1），不加投影头。[结果](./runs/recent_hard/20261219T222200Z_1319a2ef/supcon/20261219T225604Z_27f35961/independent/summary.json)：验证 95.04%，官方总体 95.55%，固定难例 103/386，与 B 相比改对 37、改错 37。原 126 张中救回 #9828（鸟，12 个模型均预测蛙）。
- F 从三次折外预测都错到同一个类别的 1,503 张**训练图**出发，利用训练对照网络第二阶段特征，各找两张同类图与一张被混淆类别的相似图，近邻须在三次折外预测中至少对两次。共涉及 3,699 张不同近邻。[每组清单](./runs/recent_hard/20261219T222200Z_1319a2ef/related/20261219T225916Z_e030e623/training_groups.csv)全部来自 45,000 张训练图。每轮在原样本上额外回放 6,012 张次，不遮挡额外视图；限制重复近邻总权重并维持各类总权重一致。附加组内距离约束，不增加模型参数。[结果](./runs/recent_hard/20261219T222200Z_1319a2ef/related/20261219T225916Z_e030e623/independent/summary.json)：验证 94.88%，官方总体 95.14%，固定难例 81/386，比 B 改对 28、改错 50。原 126 张中救回 #3652（狗）与 #4526（卡车），但总体未改善。

E、F 的训练集与训练难例均全对。两者合计在 126 张中纠正 3 张不同的图片，不代表有单个模型纠正了全部 3 张。现有方法没有达到独立困难集 95% 的目标。

```powershell
$r = "runs/recent_hard/20261219T222200Z_1319a2ef"
python refine_hard.py --run $r --invariance --epochs 24 --peak 0.06 --supcon 0.1
python refine_hard.py --run $r --invariance --epochs 24 --peak 0.06 --related
$e = "$r/supcon/<E 编号>"
$f = "$r/related/<F 编号>"
python frozen_hard.py --trial $e --output "$e/independent"
python frozen_hard.py --trial $f --output "$f/independent"
python inspect_neighbors.py --output "$r/neighbors_ef" --outcomes $e $f
python inspect_neighbors.py --output "$r/neighbor_audit/comparison" --compare "runs/recent_hard/20261219T222200Z_1319a2ef/invariance/20261219T222751Z_9e11a7ab" $e $f
```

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

## 类内外观偏差：样本加权与颜色回放对照

[离线错题图册](./runs/context/20261219T231745Z_004a7abe/review.html) · [历史诊断](./runs/context/20261219T231745Z_004a7abe/diagnosis.json) · [新划分](./runs/context/20261219T231745Z_004a7abe/split.json) · [每张图的实际权重](./runs/context/20261219T231745Z_004a7abe/weights.csv) · [配对分数](./runs/context/20261219T231745Z_004a7abe/scores.json)

**诊断。** 课程标签每类 5,000 张。旧整簇训练集每类 4,500 张，折外第 12、15、18 轮至少两次错共 3,137 张；三次都错成同一类共 1,503 张。其中狗→猫 177、猫→狗 175、鸟→飞机 62、狗→马 59、飞机→船 53。它们是每折同一模型的不同轮次，不是三次独立实验。图册可展开查看全部 1,503 张和新验证集上加权改对、改错及仍错的图片。

把 32×32 图片中央 24×24 区域排除，只取上下左右四条边的颜色、标准差、色差与相邻像素变化。按旧折号，用 [ExtraTrees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html) 只在另外两折拟合，猜对 19,200/45,000。用它给真类的分数在同类内部排序，最低十分位反复错 732/4,500，最高十分位 103/4,500。十类各自最低两成的错率都高于最高两成。边缘可能包含主体，不能当成纯背景。这是提出假设的旧数据，和新验证集有重合，不用旧模型、旧错题 ID 或旧分数赋权。

**重训。** 保留原 seed 42 的 2,500 张随机留出。用 seed 7319 对其余图片在每类内重新聚成 64 个外观簇，整簇抽出每类 250 张，共 37 簇，和上次整簇验证集仅重合 68 张。三组用相同的 45,000 张训练图、每类 620 个随机重复视图、96-small 网络、种子 2026、37 轮及 1,850 步；从零训练，取末轮六视图。加权组仅用新训练集重新分三折（种子 2309）估计边缘典型度。每类最低 10% 原倍率 1.65，接下来的 20% 为 1.30，其他为 1；按实际重复次数归一，使每类每轮总权重仍为 5,120。没有改标签。

另做一组探索性实验，不加权，保留全部原图，仅把额外 6,200 张回放图和训练集内随机供图一一配对（固定种子 913）。参考 [AdaIN](https://arxiv.org/abs/1703.06868) 的统计量匹配思路，但直接在像素上做：每通道标准差比限制在 0.5–2，匹配供图均值与受限标准差后，以 70% 的比例混回原图。标签和空间结构来自回放图，不混合供图的标签。供图 ID 见配置。此组是在看到前两组结果之后追加的，不是预注册的独立验证。

评估用新训练集拟合边缘分类器，在各评估集内按真类分别划档。另用五折分类器只根据边缘区分随机留出和未标注竞赛图，取留出中最像竞赛来源的 500 张做描述性比较；两种分组都不参与训练或选模。固定难例沿用五个旧模型至少三个答错的名单。官方测试图按原审计排除精确、镜像和近重复。所有分组均非 Kaggle 私榜。

[加权配对记录](./runs/context/20261219T231745Z_004a7abe/scores.json)和[颜色回放配对记录](./runs/context/20261219T231745Z_004a7abe/style/scores.json)如下，三份模型和提交文件在各自运行目录。

| 评估对象 | 等权对照 | 类内加权 | 颜色回放 |
| --- | ---: | ---: | ---: |
| 整簇验证 2,500 | 94.60% | 94.20% | 94.32% |
| 随机留出 2,500 | 96.00% | 95.96% | 96.40% |
| 其中固定难例 85 | 17 | 13 | 19 |
| 去重官方测试 9,846 | 95.64% | 95.42% | 95.46% |
| 其中边缘最不典型 1,971 | 91.32% | 92.14% | 91.98% |
| 其中固定难例 386 | 83 | 88 | 75 |

固定官方难例中，155 张在边缘最不典型的两成，只有 28 张在最典型的两成。加权对官方不典型组改对 39、改错 23，但在其余图片净少答对 38 张。随机留出难例中 52 张三组皆错，其中猫狗鸟 30 张。仅看边缘区分竞赛来源和留出来源的折外 AUC 为 0.594，最像竞赛的 500 张依次答对 481、480、481 张。加权和回放各改变了对照的 135、144 个竞赛预测。单种子下没有整体改善证据，不替换旧模型，未上传。

复现需上文的 Airbench 参考代码、CUDA 和 scikit-learn。第一条训练命令会依次训练对照和加权组。历史诊断和图册需要旧折外记录，评估省去 `--audit` 时无需已有外部数据和旧困难集。

```powershell
python train_context.py
$r = "runs/context/<训练输出编号>"
python train_context.py --run $r --style
python context_audit.py --output $r
python score_context.py --run $r --audit
python score_context.py --run $r --audit --style
python context_gallery.py --run $r
```

### 每轮更新稀缺场景视图

在上述相同划分和 37 轮预算下，[动态回放](./rare_context.py)保留 45,000 张基础训练图，另在每类边缘典型度最低两成和其余八成各无放回抽 310 张，每轮重新抽样。6,200 个额外视图采用随机取景、缩放、镜像、±8° 旋转及训练图之间的部分色彩统计量迁移，替代额外副本原有的平移和遮挡。原标签不变，不另外放大损失。使用上面的加权实验生成的训练折外分档，不读取竞赛标签。复现时用新运行目录和未占用的输出名：

```powershell
python train_context.py --run $r --rare
python score_context.py --run $r --rare --audit --submission submission_rare_context.csv
```

[本次对照](./runs/context/20261219T231745Z_004a7abe/rare/scores.json)：整簇验证 94.60% → 95.04%，随机留出 96.00% → 96.28%，去重官方总体 95.64% → 95.67%，其中固定难例 83 → 95/386（改对 49、改错 37）。按边缘筛出的竞赛相似留出图则从 481 降至 480/500。单种子结果不能保证私榜提高。[新提交文件](./submission_rare_context.csv)来自单个末轮 96-small 权重，与本次等权对照有 141 行不同。

### 固定 386 张：候选重排与条件复核

[逐图图册](./runs/hard_routing/20261220T010132Z_d4329cb7/review.html) · [逐图 CSV](./runs/hard_routing/20261220T010132Z_d4329cb7/official.csv) · [分流结果](./runs/hard_routing/20261220T010132Z_d4329cb7/results.json)

本次只研究去重官方集的固定 386 张。五个旧评审至少三个判错才入选，评审都错的有 185 张。这使大多数相似模型的第一名系统性吃亏：M 的正确答案排第 1/2/3 名分别为 106/187/59 张。八模型直接平均虽然在 9,846 张上多对 46 张，在这组反而由 106 降至 81。多次研究用过同一份困难集，以下是探索性复核，不是全新盲测或私榜预测。

- [单模型重排](./hard_specialist.py)用 M 的多视图分数、名次、第一二名分差和跨视图波动等 19 个特征。只用旧开发面板的 120 张难例拟合共享分类别打分函数，按外观簇做五折选择，再在 120 张上重拟合。[锁定记录](./runs/hard_specialist/20261220T005311Z_3644b673/lock.json)。
- [跨面板训练](./cross_panel.py)使用未参与原始五模型筛题的 control、rarity、OOF、M、C、O、N、S。在同一整簇开发集上穷举 56 种分法，每次五个模型选出至少三者错的图片，另外三个提供特征，拟合共享的 12 参数打分函数。6,852 次出现只涉及 156 张不同开发图，模型也并非相互独立。[锁定记录](./runs/cross_panel/20261220T005628Z_70e7c51c/lock.json)。多模型仅做研究，不作为课程单模型提交。
- [盲分流](./hard_routing.py)先在全量图片上用分数决定是否重排，不读取原始评审、真值或入组标记。20% 是按批次内前两名分差从小到大取两成，不是取已知错题。看到全量重排的副作用后另做 5%/10%/20% 三档比较，非预先锁定的最优阈值。
- **单独的条件任务**：若已被告知每张图都在这个错题队列中，则五评审中获三票及以上的类必错，354 张存在这样的类别，M 首选在 241 张上与之相同。排除后按 M 或八模型平均分选择，分别答对 279、281 张。八模型复核相对 M 改对 182、改错 7；仍错 105 张，其中 71 张是五评审全错的图。前三候选覆盖 371 张，不是首选正确率。此条件依赖真实标签参与的筛题规则，不能用于未知图片。未更改提交。

| 不提供入组信息 | 386 张答对 | 另一组 85 张答对 | 全量 9,846 张答对 |
| --- | ---: | ---: | ---: |
| M | 106 | 18 | 9,415 |
| 单模型重排 20% | 165 | 32 | 8,312 |
| 八模型重排 10% | 163 | 34 | 9,015 |
| 八模型重排 20% | 201 | 41 | 8,132 |
| 八模型全部重排 | 216 | 44 | 288 |
| 直接取八模型平均分第二名 | 211 | 45 | 286 |

全部重排与直接选第二名在 386 张中只相差 29 个预测，效果主要来自改变对第一名的信任，不能解释为普遍识别能力提升。以下命令需本地历史面板、权重、官方数据和旧图册；用各步打印的运行路径替换占位符。

```powershell
python hard_specialist.py
python cross_panel.py
python hard_routing.py --single runs/hard_specialist/<编号> --panel runs/cross_panel/<编号>
python specialist_gallery.py --run runs/hard_routing/<编号>
```

### 固定划分上的三折错题回炉（只改训练采样）

[本次运行](./runs/mistake_replay/20261220T010640Z_76d5e20f/)沿用 seed 7319 的整簇划分（45,000 训练、2,500 验证，每类验证 250 张）。[从零训练](./mistake_pool.py) 37 轮 96-small baseline，再在训练池内按类分三折，分别用另外 30,000 张从零训练 18 轮，归一化和白化只取拟合部分。只取第 18 轮的六视图首选判断，45,000 个 ID 各一次，得到 [2,865 张错图](./runs/mistake_replay/20261220T010640Z_76d5e20f/oof.csv)。中间快照不投票，不用验证或官方图片挖错题。

[两组微调](./finetune_mistakes.py)分别重载同一 baseline 末轮权重，重置优化器，解冻含白化层、BN 和分类头的全部 4,846,648 个参数。均为 Nesterov SGD，动量 0.85，均值交叉熵、平滑 0.12，余弦学习率 0.02 → 0.0004，使用相同随机种子、增强、批内类别顺序和 90 步预算，末步导出。两组各 36,000 张次，保存后 30 个参数张量均有变化。

每批每类 40 张。均衡组在各类全池无放回抽取，自然含 2,323 张错图。回炉组每类 30 张折外正确图、10 张折外错图，用打乱的循环队列；同批不重复、全程每张错图最多 8 次，最少错图数不足时同时缩短两组。实际 [9,000 错图张次](./runs/mistake_replay/20261220T010640Z_76d5e20f/sampling.json)覆盖全部错图，每类 900 张次。

| [固定验证集](./runs/mistake_replay/20261220T010640Z_76d5e20f/validation.json) | baseline | 普通均衡 | 75/25 回炉 |
| --- | ---: | ---: | ---: |
| 整体准确率 | 94.60% | 94.56% | 94.64% |
| 飞机 | 97.2% | 96.8% | 97.2% |
| 汽车 | 98.8% | 98.0% | 98.8% |
| 鸟 | 88.4% | 88.8% | 88.8% |
| 猫 | 88.8% | 90.0% | 88.8% |
| 鹿 | 98.8% | 98.4% | 98.4% |
| 狗（最低召回率） | 84.8% | 86.0% | 84.8% |
| 蛙 | 97.6% | 97.6% | 97.2% |
| 马 | 96.0% | 94.4% | 96.8% |
| 船 | 98.4% | 98.4% | 98.0% |
| 卡车 | 97.2% | 97.2% | 97.6% |

最后[复核固定难例](./runs/mistake_replay/20261220T010640Z_76d5e20f/hard386.json)，三组依次为 80、84、94/386。相对普通均衡，回炉在验证集改对 22、改错 20，在难例上改对 27、改错 17。双侧精确 McNemar p 分别约 0.878、0.174；单次结果未证明稳定收益。三组都只用同一六视图推理，不重排，不利用入组条件排除类别。

复现需保留上次的固定划分、参考 Airbench 源码和原始难例审计。按顺序执行，将第二行换为第一步新建的目录：

```powershell
python mistake_pool.py
$r = "runs/mistake_replay/<本轮编号>"
python finetune_mistakes.py --run $r
python score_mistakes.py --run $r
```

### 五轮更新错题池：固定开发集选模，最后一次 Top-1 验收

**结论：未达标，不替换 94/386 起点。** [历史重放](./runs/iterative_replay/audit94/history.csv)核对所有原首选，真类排第一、二、三分别 94、192、49 张。相对当时的均衡微调改对 27、改错 17，猫狗互判占新增错误 7 张。训练折外错图中猫→狗 324、狗→猫 286、鸟→飞机 121，后续只按训练折外竞争类计算损失。

**划分和刷新。** 保留 45,000 训练、2,500 验证。固定四份同划分的旧模型预测（control/weighted/style/rare）至少三份错的 [108 张开发难例](./runs/iterative_replay/20261220T013043Z_c2c96ef6/panel.json)，其中猫狗鸟 78 张。它们是验证集子集，不是验收图。原折文件没有模型参数，故用相同折号重新训练三套外折模型（各 30,000 张、18 轮），另训练三个内折模型（各 15,000 张、12 轮）。外折留出 A 时，用只见过 B 的模型给 C 找错题、反之亦然，固定这份内部清单供该外折后续更新。第一轮主模型用旧 2,865 错题；重建本身改对 708、改错 679，得到 2,836 张，单独记录，不算入回炉收益。每轮外折模型各自微调后只预测自己没见过的 15,000 张，拼回 45,000 张作为下一轮主池。训练拟合记录 fit.csv 不用于重挖；oof.csv 以相同外折模型更新前后对比，首轮另有 from_original.csv 相对旧清单。

**配对。** 每轮主模型从上一轮回炉权重继续，同时从同一父权重跑当轮普通均衡对照。另从最初 94 张的起点贯穿整条均衡路径。每臂每轮 90 步、每批十类各 40 张，每图每轮最多抽 8 次，同批不重复。双视角时每次抽取应用两种增强，两组相同。全网络 Nesterov SGD，学习率 0.02 → 0.0004。推理沿用原六视图，单模型只取一个最高分类别，不使用候选重排或入组信息。

| 轮次 | 回炉改动 | 折外改对 / 新错 | 更新后错题 | 开发难例：均衡 → 回炉 | 回炉整体验证 | 最低召回（狗） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 起点 | 上轮 25% 模型 | — | 2,836（重建） | 18/108 | 94.64% | 84.8% |
| 1 | 错题 15% | 286 / 253 | 2,803 | 16 → 17 | 94.52% | 84.8% |
| 2 | 15% + 折外竞争类分差损失 0.35 | 295 / 257 | 2,765 | 14 → 19 | 94.40% | 83.2% |
| 3 | 保留分差项，加第二个未遮挡视角 | 237 / 220 | 2,748 | 15 → 17 | 94.52% | 84.0% |
| 4 | 双视角，去分差项；每批鸟 10、猫狗各 11、其他各 4 张错图 | 246 / 207 | 2,709 | 13 → 13 | 94.48% | 84.0% |
| 5 | 单视角，恢复分差项，20% 错图 | 276 / 312 | 2,745 | 15 → 16 | 94.52% | 83.6% |

[第二轮](./runs/iterative_replay/20261220T013043Z_c2c96ef6/round2/validation.csv)与相同抽样、无分差项相比，开发难例 17 → 19，多对的是蛙 #21979、鸟 #31171。第三轮双视角对单视角为 17 → 17；第四轮重点配额对均分为 17 → 13；第五轮 20% 对 15% 为 13 → 16，但最低召回 85.2% → 83.6%。训练图从仅错 25 张到最后仅错 1 张，不等于折外泛化。每个 round 目录保留逐图验证、拟合、折外变化和按类统计。

[选择记录](./runs/iterative_replay/20261220T013043Z_c2c96ef6/selection.json)只比较五个主回炉分支，依开发难例正确数、最低召回、整体验证排序，锁定第二轮及其两个对照。最后一次[验收](./runs/iterative_replay/20261220T013043Z_c2c96ef6/acceptance.json)使用原名单哈希、单模型 Top-1。第二轮 **87/386**，距 367 差 280。对旧 94 张改对 12、新错 19；同父均衡 83/386，全程均衡 84/386。对同父对照在难例改对 20、新错 16（双侧精确 p=0.618），其余 9,460 张改对 34、新错 56。验收图此前已做过诊断，不是全新测试集。详见[逐图结果](./runs/iterative_replay/20261220T013043Z_c2c96ef6/acceptance.csv)。

复现需上一轮权重和折文件、四份固定验证预测及本机原审计。使用新运行目录：

```powershell
python refresh_folds.py
$r = "runs/iterative_replay/<新编号>"
python iterative_replay.py --run $r --round 1 --quota 6
python iterative_replay.py --run $r --round 2 --quota 6 --penalty 0.35
python iterative_replay.py --run $r --round 3 --quota 6 --penalty 0.35 --views 2
python iterative_replay.py --run $r --round 4 --quota 6 --focus --views 2
python iterative_replay.py --run $r --round 5 --quota 8 --penalty 0.35
python iterative_replay.py --run $r --select
python replay_acceptance.py --run $r
```
