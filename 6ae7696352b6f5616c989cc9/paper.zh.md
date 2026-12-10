# T\*：重新思考长视频理解中的时序搜索

叶金辉 $^{1*†}$ ，王梓涵 $^{2*}$ ，孙浩森 $^{2}$ ，Keshigeyan Chandrasegaran $^{1}$ ，Zane Durante $^{1}$ ，Cristobal Eyzaguirre $^{1}$ ，Yonatan Bisk $^{3}$ ，Juan Carlos Niebles $^{1}$ ，Ehsan Adeli $^{1}$ ，李飞飞 $^{1}$ ，吴佳骏 $^{1}$ ，李曼琳 $^{1,2}$ $^{1}$ 斯坦福大学 $^{2}$ 西北大学 $^{3}$ 卡内基梅隆大学 https://longvideohaystack.github.io 数据 代码 在线演示 视频 结果

## 摘要

高效理解长视频仍然是计算机视觉领域的一项重大挑战。在本工作中，我们重新审视了用于长视频理解的时序搜索范式，并针对所有最先进（SOTA）长上下文视觉-语言模型（VLMs）所面临的一个根本性问题提出了解决方案。我们的贡献主要体现在两个方面：首先，我们将时序搜索框定为“长视频干草堆”问题——即从数万个帧中基于特定查询找到一组最小数量的相关帧（例如一至五帧）。基于这一形式化定义，我们引入了 LV-HAYSTACK，这是首个包含 480 小时视频、15,092 个人工标注实例的数据集，旨在提升时序搜索的质量与效率。LV-HAYSTACK 上的结果凸显了当前在时序搜索能力方面存在显著的研究空白，目前最先进的搜索方法在 LONGVIDEOBENCH 子集上仅能达到 2.1% 的时序 $F_{1}$ 分数。其次，受图像视觉搜索的启发，我们提出了一种轻量级的时序搜索框架 $T^{*}$，将高成本的时序搜索重构为空间搜索。$T^{*}$ 利用了图像中常用的强大视觉定位技术，并引入了一种跨时间和空间维度运行的自适应聚焦机制。大量实验表明，将 $T^{*}$ 与现有方法结合能显著提升 SOTA 长视频理解的性能。在 32 帧的推理预算下，$T^{*}$ 使 GPT-4o 在 LONGVIDEOBENCH XL 子集上的性能从 50.5% 提升至 53.1%，并使 LLaVA-OneVision-OV-72B 的性能从 56.5% 提升至 62.4%。我们的代码、基准测试和模型均在补充材料中提供。

![](images/1.jpg)  
Figure 1. Long-form video understanding performance comparison on LongVideoBench [72] XL subset (900-3600s). Open-sourced model size is indicated by marker size. Our lightweight temporal search algorithm $T^{*}$ ( $\S 3$ ) improve SOTA models significantly: GPT-4o ( $50.5\% \rightarrow 53.1\%$ and LLaVA-OneVision-OV-72B ( $56.5\% \rightarrow 62.4\%$ ), both with 32 frames.

## 1. 引言

随着视频理解研究从秒级视频扩展到小时级长视频 $[6, 18, 72]$ ，视频理解任务在快速且准确地定位长视频中相关帧方面面临着根本性挑战 $[12, 26, 36]$ 。当前的大规模视觉-语言模型（VLMs）通常需要大量词元来处理帧，例如 LLaVA $[41]$ 和 Tarsier $[64]$ 每张图片需要 576 个词元。这使得对所有最先进的 VLMs 而言，对包含数千帧的长视频进行逐帧分析在计算上极具挑战性。为了克服这一挑战，时序搜索 $[71, 76]$ 作为一种基本范式应运而生，其被构建为“长视频 haystack 中的 needle”问题 $[34, 35]$ ：即在来自长视频（haystack）的数千帧中，定位出回答该问题所必需的最少帧集合（needles）。与识别连续时间段的传统时序定位 $[1, 17, 27, 55, 61, 78, 80, 82, 87, 91]$ 不同，时序搜索侧重于在整个视频范围内选择相关的帧。

为此，我们引入了专门针对真实世界长视频时序搜索的基准测试 LV-HAYSTACK。与使用随机插入的合成帧作为“针”的传统 haystack 类基准测试 $[4, 25, 45, 46, 63, 66, 89]$ 不同，LV-HAYSTACK 基于人类通过识别少数关键帧来回答问题的真实场景构建。我们从 Ego4D（自我中心视角视频，Grauman 等 $[18]$）和 LongVideoBench（他者中心视角视频，Wu 等 $[72]$）中收集视频和问题以编译 LV-HAYSTACK，确保每个问题都有答案及一组关键帧。对于 LongVideoBench，我们直接使用原始数据集中的关键帧和答案；对于 Ego4D，我们对涵盖 423 小时、共计 4570 万帧的 988 个视频中的 15,092 个问答实例进行了标注，其中每个视频时长约为 25 分钟，包含约 15 个问题。此外，以往的长视频评估研究 $[32, 53, 65, 72, 93]$ 主要关注任务性能，而忽视了对时序搜索能力的评价。我们提出了以帧为中心的时序和视觉度量指标，并推导出如时序和视觉 $F_{1}$ 等帧集相似度指标，用于比较模型选定的帧与参考关键帧，从而评估搜索能力。基于提出的基准测试，我们考察了视觉语言模型（VLMs）中时序搜索的本质特性。现有的基于聚类 $[22, 49, 56, 70, 86]$ 或基于智能体 $[14, 31, 68, 75, 83]$ 的方法依赖高昂的逐帧 VLM 处理来识别关键帧。受 $V^{*}$ [73] 等视觉搜索技术的启发——该技术能够以由粗到细的方式在 Vision Transformers [44] 中有效执行空间搜索——我们推测时序搜索也可采用类似方法。为了统一视频的时序和空间维度，我们利用图像-语言模型优于视频-语言模型的性能表现 [20]，将时序搜索有效地重构为空间搜索任务。具体而言，我们提出了 $T^{*}$，这是一种通过将帧序列转换为单个大图像而重构为空间搜索任务的时序搜索框架，通过丢弃无关帧并在关键时间区域周围插入帧来逐步细化时序分辨率。$T^{*}$ 像智能体一样动态平衡时空权衡，确定牺牲哪些空间细节，提高有前景时间区域的时序采样概率，并通过放大图像以获得更高的空间分辨率并恢复细节。这种通过多步放大细化降低搜索成本的方法，实现了更高效且有效的时序搜索。借助这一统一方法，$T^{*}$ 在单个图像空间中无缝整合了时序和空间维度，从而实现高效的长视频理解。

<table><tr><td>Subset</td><td>HAYSTACK-EGO4D</td><td>HAYSTACK-LVBENCH</td></tr><tr><td>Video Type</td><td>Egocentric</td><td>Allocentric</td></tr><tr><td># video</td><td>988</td><td>114</td></tr><tr><td rowspan="2"># length</td><td>423 h</td><td>26.7 h</td></tr><tr><td>- 25.7 min per video</td><td>- 14.1 min per video</td></tr><tr><td rowspan="2"># frame</td><td>45,700,000</td><td>2,200,000</td></tr><tr><td>- 46,300 per video</td><td>- 19,100 per video</td></tr><tr><td rowspan="2"># QA pair</td><td>15,092</td><td>342</td></tr><tr><td>- 15.3 per video</td><td>- 3.0 per video</td></tr><tr><td rowspan="2"># keyframe</td><td>28,300</td><td>496</td></tr><tr><td>- 1.9 per question</td><td>- 1.5 per question</td></tr></table>

Table 1. Data Statistics of LV-HAYSTACK.

经验上，$T^{*}$ 的迭代采样-评分-重加权范式在 FLOPs 方面比逐帧搜索的计算效率提高了 3 倍。在长视频理解任务中，结合 GPT-4o [47] 和 LLaVA-Onevision-OV-72B [28] 的 $T^{*}$ 在使用少 4 倍的帧数的情况下实现了相当的性能，并优于以往的搜索与非搜索方法。此外，我们提出的细粒度评估框架为视频理解的不同组件提供了可解释的指标，我们的研究结果表明，时序搜索能力与下游性能高度相关。

## 2. 视频理解中的时序搜索

为了探索具有长上下文视觉语言模型（VLMs）的高效时序搜索，我们将时序搜索（TS）形式化为类似“大海捞针”$[63]$任务的问题，即从视频中选取少量关键帧以回答问题，这对于 VLMs 处理长视频至关重要 $[37, 49, 59, 67, 70, 84]$。

## 2.1. 任务形式化

给定一个包含 $N$ 帧的视频 $V = \{f_{1}, f_{2}, ..., f_{N}\}$ 和一个问题 $Q$，时序搜索旨在寻找一个最小的关键帧子集 $V^{K} = \{f_{1}^{K}, f_{2}^{K}, ..., f_{k}^{K}\} \subseteq V$，该子集包含回答 $Q$ 所需的所有关键信息。具体而言，识别出的关键帧集合需具备两个特征：\- 完备性：$V^K$ 应构成一个能够回答问题 $Q$ 的完整帧集合。如果基于 $V$ 得到的 $Q$ 的答案为 $A$，那么基于 $V^K$ 推导出的答案也应同为 $A$。\- 最小性：在保持完备性的前提下，$V^K$ 仅包含必要的帧，不包含任何冗余或不相关的帧。

## 2.2. LV-HAYSTACK基准

基于该任务设定，我们构建了一个专为时序搜索设计的基准数据集。数据集中的每个搜索实例表示为一个包含四个元素的元组 $\langle V,Q,V^{K},A\rangle$，其中 $V=\{f_{i}\}_{i=0}^{N}$ 为视频，$Q$ 为问题，$V^{K}=\{f_{j}^{K}\}_{j=0}^{k}$ 为标注的关键帧，$A$ 为答案。我们的基准数据集同时包含第一人称视角（egocentric）和第三人称视角（allocentric）的视频，分别来源于 Ego4D $[18]$ 和 LongVideoBench $[72]$。对于 HAYSTACK-EGO4D，我们从 Ego4D NLQ 验证集中选取视频片段，每个片段的平均时长为 8.3 分钟。这些片段涵盖了寻找物体和购物活动等多样化场景。我们雇佣众包人员识别回答特定任务问题所需的最小关键帧集合，并提供相应的答案。对于 HAYSTACK-LVBENCH，我们将 LongVideoBench 数据集重新用于时序搜索任务，标注者验证并优化原始参考时间戳，以确保所选帧包含回答问题所需的最少充分信息。数据集的统计信息见表 1，更详细的数据标注说明见附录 E。

![](images/2.jpg)  
Figure 2. The $T^{*}$ framework that employs efficient temporal search for long-form video understanding. $T^{*}$ employs an iterative temporal search approach to search keyframes essential to answer questions. Left: Question Grounding, where a visual language model identifies visual cues (target and cue object) from the textual question. Center: Iterative Temporal Search, formulated as Spatial Search where a spatial search model iteratively detects visual cues and upsamples relevant temporal/visual regions. Right: Downstream Task, where the visual language model answer questions using K keyframes sampled from the final temporal search distribution as visual input.

## 2.3. 搜索效用评估指标

我们的评估框架同时关注搜索效用与效率。针对搜索效用，我们在帧级和集合级两个层面开发指标，将模型预测的关键帧与人工标注进行对比，以应对同一问题可能存在多个有效关键帧集合的挑战。 **帧对帧指标（Frame-to-Frame Metrics）**
为评估模型预测帧 $f_{pt}$ 与人工标注帧 $f_{gt}$ 之间的一致性，我们考虑两个维度：1) **时间相似度（Temporal Similarity）**衡量 $f_{pt}$ 与 $f_{gt}$ 之间的时间戳差异，采用二元阈值以减轻异常值的影响。若两帧的时间差在此阈值范围内，则视为相似。2) **视觉相似度（Visual Similarity）**采用结构相似性指数度量（SSIM）[5]，基于结构细节、亮度和对比度来识别帧 $f_{\mathrm{pt}}$ 与 $f_{\mathrm{gt}}$ 之间的视觉相似度。 **集合对集合指标（Set-to-Set Metrics）**
将从帧对帧指标扩展到帧集合评估的主要挑战在于如何定义两个集合的相似性。我们引入精确率（Precision）和召回率（Recall）作为两个互补的指标。精确率衡量每个模型选定的帧是否与至少一个参考帧对齐，而召回率评估模型的选择中是否包含了参考帧的代表性。令 $F_{\mathrm{gt}} = \{f_{\mathrm{gt}}^{j}\}_{j=1}^{N}$ 表示参考帧集合，$F_{\mathrm{pt}} = \{f_{\mathrm{pt}}^{i}\}_{i=1}^{M}$ 表示模型预测的帧集合。我们定义精确率和召回率如下：

$$
\text { Precision } (F _ {\mathrm{pt}}, F _ {\mathrm{gt}}) = \frac {1}{| F _ {\mathrm{pt}} |} \sum_ {f _ {\mathrm{pt}} ^ {i} \in F _ {\mathrm{pt}}} \text { sim } (f _ {\mathrm{pt}} ^ {i}, F _ {\mathrm{gt}}),\tag{1}
$$

$$
\operatorname{Recall} \left(F _ {\mathrm{pt}}, F _ {\mathrm{gt}}\right) = \frac {1}{\left| F _ {\mathrm{gt}} \right|} \sum_ {f _ {\mathrm{gt}} ^ {j} \in F _ {\mathrm{gt}}} \operatorname{sim} \left(f _ {\mathrm{gt}} ^ {j}, F _ {\mathrm{pt}}\right),\tag{2}
$$

其中 $\text{sim}(f^{i}, F') = \max_{f^{j} \in F'} \text{sim}(f^{i}, f^{j})$ 定义了任意帧与集合之间的帧到集合相似度。该相似度函数可衡量时间或视觉相似度。为平衡搜索相关性（精确率）和覆盖率（召回率），我们计算其调和平均数作为 $F_{1}$ 分数。

```txt
Algorithm 1: Efficient Temporal Search with Dynamic Sampling

Input : Video V, target/cue objects {T, C}, keyframe count K, search budget B, threshold θ
Output : Keyframes F with timestamps τ

1 Initialize: S, N ← 0^L, 1^L, P ← 1/L 1^L, R ← T, F, τ ← ∅; // L = |V|

2 while R ≠ ∅ and B > 0 do

3    I ← Sample(P ⊙ N, g²), G ← Grid(V[I]), B ← B - g²; // Sample and grid

4    (C, O) ← Detect(G); // Get confidence maps and objects

5    for i ∈ [1..|I|] where O_i ∩ R ≠ ∅ do

6    S[I_i], N[I_i] ← C_i, 0; // Update scores and mark visited

7    if Verify(V[I_i]) > θ then

8    F, τ ← F ∪ {V[I_i]}, τ ∪ {I_i/fps}, R ← R \ (O_i ∩ R)

9    P ← Normalize(Spline(S, N)); // Update distribution

10 return Sample(V, S, K)
```

## 2.4. 搜索效率的评估指标

先前的研究 $[14, 49, 67, 70, 73]$ 主要关注下游任务的性能，而忽视了时间搜索的计算效率。我们使用三个关键指标来评估搜索效率：1）帧开销（Frame Cost），用于衡量处理的总帧数；2）FLOPs，用于量化计算复杂度；3）延迟（Latency），用于捕捉总的搜索时间。

## 3. $T^{*}$：高效时间搜索

$T^{*}$ 通过时间搜索促进长视频理解，并将其重构为使用空间搜索模型的空间搜索。该框架（图2）包含三个阶段：问题定位（$\S 3.1$）、迭代时间搜索（$\S 3.2$）以及下游任务完成（$\S 3.3$）。前两个阶段执行时间搜索以识别关键帧，最后一个阶段将这些帧输入视觉语言模型以回答问题。时间搜索过程如算法1所示，并详述如下。

## 3.1. 问题定位

问题定位阶段旨在获取时空搜索模型所需的目标对象 T 和提示对象 C。我们从视频 V 中以固定间隔采样 N 帧，记为 $\overline{V_{N}}$，供视觉语言模型（VLM）扫描。VLM 结合问题 Q 处理这些帧，以识别两类元素：(1) 目标对象 T，即与回答问题直接相关的视觉元素；(2) 提示对象 C，即指示潜在兴趣区域的上下文元素。这些对象的形式化表示如下：

$$
\{T, C \} = \operatorname{VLM} (\overline {{V _ {N}}}, Q).\tag{3}
$$

该查询定位阶段识别出主要目标以及有助于回答问题的上下文线索，随后利用这些信息引导搜索过程（$§3.2$）。如图 2 所示，针对问题“我往黑色垃圾桶里放了什么？”，视觉语言模型（VLM）同时识别出了目标对象（垃圾桶）和线索对象（房间角落、家具布局）。

## 3.2. 迭代时间搜索

初始化 时序搜索通过初始化帧上的均匀概率分布 $P$ 以及目标检测的置信度阈值 $\theta$ 开始。初始得分分布 $S$ 和非访问指示器 $N_{v}$ 分别被初始化为长度为总帧数 $L$ 的全零向量和全一向量（算法 1，第 1 行）。每个对象 $o \in O$ 对于目标的权重设为 1.0，对于线索的权重设为 0.5，以反映搜索的重要性。剩余目标集 $R$ 初始包含所有目标 $T$，同时创建两个空集合 $F$ 和 $\tau$ 分别用于存储关键帧和时间戳。帧采样与网格构建 在每次迭代中，算法根据当前概率分布 $P$ 对帧进行采样。我们将采样的帧排列成大小为 $g \times g$ 的网格布局 $G$，其中索引 $I$ 首先被采样，然后用于构建网格（算法 1，第 3 行）。采样过程定义如下：

$$
I = \operatorname{Sample} (P \odot N _ {v}, g ^ {2})\tag{4}
$$

其中，$g^{2}$ 表示采样的帧数，$\odot$ 表示逐元素相乘。网格构建完成后，搜索预算 $B$ 随即减少 $g^{2}$。目标检测与评分：对于每个网格图像，我们使用预训练模型进行目标检测，以识别目标对象和线索对象（第4行）。每个网格单元 $(i,j)$ 的检测置信度计算如下：

$$
C _ {i, j} = \max _ {o \in \mathcal {D} _ {i, j}} (c _ {o} \cdot w _ {o})\tag{5}
$$

其中，$D_{i,j}$ 表示单元格 $(i,j)$ 中检测到的目标，$c_{o}$ 为检测置信度，$w_{o}$ 为目标权重。当以足够高的置信度检测到目标对象时，将其加入关键帧集并从剩余目标中移除（第 5-8 行）。分布更新：通过基于样条的插值方法更新得分分布（第 9 行）。对于每个采样帧 $f \in F_{s}$ ，更新其得分并标记为已访问：

$$
S _ {f} = C _ {f}, \quad N _ {v, f} = 0\tag{6}
$$

<table><tr><td rowspan="3">Method</td><td rowspan="3">Frames↓</td><td colspan="6">HAYSTACK-EGO4D</td><td colspan="6">HAYSTACK-LVBENCH</td></tr><tr><td colspan="3">Temporal</td><td colspan="3">Visual</td><td colspan="3">Temporal</td><td colspan="3">Visual</td></tr><tr><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td></tr><tr><td colspan="14">Baselines: Static Frame Sampling</td></tr><tr><td>Uniform [72]</td><td>8</td><td>1.0</td><td>3.4</td><td>1.6</td><td>58.0</td><td>63.0</td><td>60.2</td><td>1.4</td><td>6.3</td><td>2.2</td><td>56.0</td><td>72.0</td><td>62.7</td></tr><tr><td>Uniform [72]</td><td>32</td><td>1.1</td><td>14.8</td><td>2.0</td><td>58.5</td><td>65.6</td><td>61.5</td><td>1.4</td><td>24.9</td><td>2.7</td><td>58.7</td><td>81.6</td><td>67.3</td></tr><tr><td colspan="14">Baselines: Adaptive Temporal Search</td></tr><tr><td>VideoAgent [68]</td><td>10.1</td><td>1.7</td><td>5.8</td><td>2.7</td><td>58.0</td><td>62.4</td><td>59.9</td><td>1.2</td><td>8.5</td><td>2.1</td><td>58.8</td><td>73.2</td><td>64.7</td></tr><tr><td>Retrieval-based</td><td>8</td><td>1.2</td><td>4.2</td><td>1.9</td><td>58.5</td><td>61.7</td><td>59.9</td><td>1.5</td><td>6.3</td><td>2.3</td><td>63.1</td><td>65.5</td><td>64.1</td></tr><tr><td>Retrieval-based</td><td>32</td><td>1.0</td><td>13.8</td><td>1.9</td><td>58.5</td><td>65.4</td><td>61.4</td><td>1.3</td><td>21.8</td><td>2.4</td><td>59.9</td><td>80.8</td><td>67.8</td></tr><tr><td colspan="14">Ours:  $T^*$  for Zooming In Temporal Search</td></tr><tr><td>Attention-based</td><td>8</td><td>2.2</td><td>7.5</td><td>3.3</td><td>58.4</td><td>62.5</td><td>60.2</td><td>1.5</td><td>6.6</td><td>2.4</td><td>63.6</td><td>68.6</td><td>65.7</td></tr><tr><td>Training-based</td><td>8</td><td>1.4</td><td>4.9</td><td>2.1</td><td>58.0</td><td>61.5</td><td>59.6</td><td>1.5</td><td>6.6</td><td>2.3</td><td>59.8</td><td>71.1</td><td>64.5</td></tr><tr><td>Detector-based</td><td>8</td><td>1.7</td><td>5.8</td><td>2.7</td><td>63.8</td><td>70.1</td><td>66.8</td><td>1.6</td><td>7.1</td><td>2.5</td><td>58.4</td><td>72.7</td><td>64.3</td></tr><tr><td>Detector-based</td><td>32</td><td>1.8</td><td>26.3</td><td>3.4</td><td>62.9</td><td>76.2</td><td>68.9</td><td>1.7</td><td>28.2</td><td>3.1</td><td>58.3</td><td>83.2</td><td>67.8</td></tr></table>

Table 2. Search utility results on LV-HAYSTACK. 8-frame setting bests are underlined, 32-frame setting bests are in bold. We show that more searched frames consistently improves recall but reduces precision in retrieval methods. Detector-based $T^{*}$ achieves best performance in 32-frame setting across metrics, demonstrating the effectiveness of visual grounding and iterative temporal search. Attention-based $T^{*}$ performs well in 8-frame setting but requires larger foundation models, thereby reducing efficiency.

<table><tr><td rowspan="2">Method</td><td colspan="4">Search Efficiency</td><td colspan="3">Overall Task Efficiency</td></tr><tr><td>Grounding</td><td>Matching</td><td>TFLOPs ↓</td><td>Latency (sec) ↓</td><td>TFLOPs ↓</td><td>Latency (sec) ↓</td><td>Acc ↑</td></tr><tr><td colspan="8">Baselines: Static Frame Sampling</td></tr><tr><td>Uniform-8 [72]</td><td>N/A</td><td>N/A</td><td>N/A</td><td>0.2</td><td>139.3</td><td>3.8</td><td>45.9</td></tr><tr><td colspan="8">Baselines: Adaptive Temporal Search</td></tr><tr><td>VideoAgent [68]</td><td>GPT4×4</td><td>CLIP-1B×840</td><td> $536.5^†$ </td><td>30.2</td><td> $690.7^†$ </td><td>34.9</td><td>49.2</td></tr><tr><td>Retrieval-based</td><td>N/A</td><td>YOLO-world-110M×840</td><td>216.1</td><td>28.6</td><td>355.4</td><td>32.2</td><td>50.3</td></tr><tr><td colspan="8">Ours: T* for Efficient Temporal Search</td></tr><tr><td>Attention-based</td><td>LLaVA-72B×3</td><td>N/A</td><td>88.9</td><td>13.7</td><td>228.2</td><td>17.3</td><td>49.6</td></tr><tr><td>Detector-based</td><td>LLaVA-7B×1</td><td>YOLO-world-110M×49</td><td>33.3</td><td>7.5</td><td>172.6</td><td>11.1</td><td>50.8</td></tr><tr><td>Training-based</td><td>LLaVA-7B×1</td><td>YOLO-world-110M×38</td><td>30.3</td><td>6.8</td><td>169.6</td><td>10.4</td><td>51.0</td></tr></table>

Table 3. Efficiency results on the full LV-HAYSTACK, including search efficiency and overall (search+downstream) efficiency. We report the search models used and their avg. call frequency (e.g., VideoAgent calls GPT-4 four times for grounding). $T^{*}$ achieves high performance with significantly less computation and lower latency. VideoAgent's FLOPs $(\dagger)$ exclude GPT-4 costs due to its closed-source nature. All training and inference operations are carried out on a cluster of $8^{*}\mathrm{H}800$ Nvidia GPUs.

为了捕捉时间局部性，我们对高置信度帧采用基于窗口的更新机制：

$$
S _ {f \pm \delta} = \max (S _ {f \pm \delta}, \frac {S _ {f}}{| \delta | + 1}), \quad \delta \in [ - w, w ]\tag{7}
$$

其中 w 为窗口大小。随后，使用样条插值更新概率分布 P 并进行归一化。搜索过程迭代进行，直到找到所有目标对象或耗尽搜索预算 B。最后，算法根据其最终得分返回前 K 帧（第 10 行）。

## 3.3. 下游任务完成

最终关键帧是通过对得分分布执行 TopK 操作（算法 1，第 10 行）选出的，该操作返回带有时间戳的 K 个帧以供下游任务使用，从而同时确保相关性和时间覆盖度。

## 4. 实验设置

## 4.1. 搜索效用与效率评估

数据集与模型。我们在 LV-HAYSTACK（第 2.2 节）上进行评估。为了评估下游任务效率，所有方法均将搜索得到的 8 个帧输入至 LLaVA-OneVision-72B。我们采用三种互补方式实现空间搜索模型 H：(1) 基于注意力机制的方法，利用视觉语言模型（VLM）的注意力矩阵；(2) 基于检测器的方法，使用如 YOLO-world [8] 等目标检测器；(3) 基于训练的方法，使用自定义训练的模型。更多细节请参阅代码库。评估指标。我们报告第 2.3 节和第 2.4 节中的搜索性能指标，时间阈值为 5 秒。基线方法。我们包含三种具有代表性的采样或搜索策略：1) 均匀采样，遵循文献 [28, 72]；2) 时序搜索方法，如 VideoAgent [68]，该方法利用基于大语言模型的视频关键帧选择机制；3)

<table><tr><td colspan="6">LongVideoBench</td><td colspan="6">Video-MME</td></tr><tr><td rowspan="2">Model and Size</td><td rowspan="2">#Frame</td><td colspan="4">Video Length</td><td rowspan="2">Model and Size</td><td rowspan="2">#Frame</td><td colspan="4">Video Length</td></tr><tr><td>XLong15-60min</td><td>Long2-10min</td><td>Medium15-60s</td><td>Short8-15s</td><td>Long41min</td><td>Medium9min</td><td>Short1.3min</td><td>Total17min</td></tr><tr><td>GPT4o</td><td>8</td><td>47.1</td><td>49.4</td><td>67.3</td><td>69.7</td><td>GPT4o</td><td>8</td><td>51.4</td><td>54.3</td><td>55.7</td><td>53.8</td></tr><tr><td>GPT4o + T*</td><td>8</td><td>51.9</td><td>52.4</td><td>72.7</td><td>70.0</td><td>GPT4o + T*</td><td>8</td><td>55.9</td><td>57.3</td><td>56.4</td><td>56.5</td></tr><tr><td>LLaVA-OneVision-72B</td><td>8</td><td>53.7</td><td>57.4</td><td>74.1</td><td>73.0</td><td>LLaVA-OneVision-72B</td><td>8</td><td>52.6</td><td>55.5</td><td>59.6</td><td>55.9</td></tr><tr><td>LLaVA-OneVision-72B + T*</td><td>8</td><td>55.5</td><td>63.7</td><td>76.3</td><td>73.5</td><td>LLaVA-OneVision-72B + T*</td><td>8</td><td>57.7</td><td>57.5</td><td>61.7</td><td>59.0</td></tr><tr><td>GPT4o</td><td>32</td><td>50.5</td><td>57.3</td><td>73.5</td><td>71.4</td><td>GPT4o</td><td>32</td><td>56.3</td><td>60.7</td><td>68.3</td><td>61.8</td></tr><tr><td>GPT4o + T*</td><td>32</td><td>53.1</td><td>59.4</td><td>74.3</td><td>71.4</td><td>GPT4o + T*</td><td>32</td><td>59.3</td><td>63.5</td><td>69.5</td><td>64.1</td></tr><tr><td>LLaVA-OneVision-72B</td><td>32</td><td>56.5</td><td>61.6</td><td>77.4</td><td>74.3</td><td>LLaVA-OneVision-72B</td><td>32</td><td>60.0</td><td>62.2</td><td>76.7</td><td>66.3</td></tr><tr><td>LLaVA-OneVision-72B + T*</td><td>32</td><td>62.4</td><td>64.1</td><td>79.3</td><td>74.6</td><td>LLaVA-OneVision-72B + T*</td><td>32</td><td>61.0</td><td>66.6</td><td>77.5</td><td>68.3</td></tr><tr><td>GPT-4o (0513)</td><td>256</td><td>61.6</td><td>66.7</td><td>76.8</td><td>71.6</td><td>Gemini-1.5-Pro (0615)</td><td> $1/0.5 \text{fps}^{1*}$ </td><td>67.4</td><td>74.3</td><td>81.7</td><td>75.0</td></tr><tr><td>Aria-8x3.5B</td><td>256</td><td>60.1</td><td>64.6</td><td>76.6</td><td>69.4</td><td>Qwen2-VL-72B</td><td> $768^{3*}$ </td><td>62.2</td><td>71.3</td><td>80.1</td><td>71.2</td></tr><tr><td>LLaVA-Video-72B-Qwen2</td><td>128</td><td>59.3</td><td>63.9</td><td>77.4</td><td>72.4</td><td>GPT-4o (0615)</td><td> $384^{2*}$ </td><td>65.3</td><td>70.3</td><td>80.0</td><td>71.9</td></tr><tr><td>Gemini-1.5-Pro (0514)</td><td>256</td><td>59.1</td><td>65.0</td><td>75.3</td><td>70.2</td><td>LLaVA-Video-72B</td><td>64</td><td>61.5</td><td>68.9</td><td>81.4</td><td>70.6</td></tr><tr><td>Qwen2-VL-7B</td><td>256</td><td>52.5</td><td>56.7</td><td>67.6</td><td>60.1</td><td>Aria-8x3.5B</td><td>256</td><td>58.8</td><td>67.0</td><td>76.9</td><td>67.6</td></tr></table>

Table 4. Downstream task evaluation results show T\* effectiveness as a temporal search module for VLMs on LongVideoBench and Video-MME (without subtitles for fair comparison). Using QA accuracy (%) as the metric, we compare with top leaderboard models (shown in gray), noting these typically use substantially more frames, making direct comparisons challenging. Models are ranked by XLong video performance on LongVideoBench and total score on Video-MME, with frame counts indicated. All baseline figures are directly cited from their original publications. Standard deviations and more detailed analysis are available in Appendix C.

基于检索的方法，通过对所有帧进行评分和排序，而不是采用具有迭代帧采样的 $T^{*}$ 搜索方法。

## 4.2. 下游任务评估：视频问答

数据集。我们在多样化的视频理解任务上评估问答（QA）性能，包括 LongVideoBench $[72]$、VideoMME $[15]$、EgoSchema $[43]$、NExT-QA $[77]$ 以及 Ego4D 长视频 QA（我们从 Ego4D NLQ 任务 $[19]$ 扩展而来）。视频时长从简短片段（15 秒）到长篇叙事（长达 60 分钟）不等，涵盖时间动作推理、因果推断和第一人称视角理解等任务。评估指标。我们采用下游 QA 任务的准确率作为评估指标，遵循文献 $[32, 53, 65, 72, 93]$ 。基线模型。我们测试了多种开源/闭源视觉语言模型（VLMs），比较 $T^{*}$ 方法与均匀帧采样方法在选取 8 帧或 32 帧时的表现。实现细节见附录 D。

## 5. 实验结果

## 5.1. LV-HAYSTACK搜索性能结果

对于搜索效用结果（表2），基于注意力的 $T^{*}$ 在使用8帧时取得了最佳的时间指标，具有更高的精确率、召回率和F1分数。而对于32帧的情况，基于检测器的 $T^{*}$ 在时间和视觉指标上均表现最优。结果表明，更多的帧数能够提高召回率但会降低检索方法的精确率，这证明了视觉定位和迭代时间搜索相较于基于检索的方法或均匀采样的有效性。

<table><tr><td>Model</td><td>Frames</td><td>NExT-QA0.7min</td><td>EgoSchema3min</td></tr><tr><td colspan="4">Baselines using Static Uniform Sampling</td></tr><tr><td>InternVideo [69]</td><td>90</td><td>49.1</td><td>32.1</td></tr><tr><td>MVU [52]</td><td>16</td><td>55.2</td><td>60.3</td></tr><tr><td>LLoVi [86]</td><td>90</td><td>67.7</td><td>57.6</td></tr><tr><td>LangRepo [23]</td><td>180</td><td>60.9</td><td>66.2</td></tr><tr><td>LLaVA-OneVision-7B [28]</td><td>32</td><td>79.4</td><td>65.4</td></tr><tr><td colspan="4">Baselines using Adaptive Frame Selecting</td></tr><tr><td>SeViLA [83]</td><td>32</td><td>63.6</td><td>25.7</td></tr><tr><td>VideoAgent [67]</td><td>8.4</td><td>71.3</td><td>60.2</td></tr><tr><td>LVNet [49]</td><td>12</td><td>72.9</td><td>66.0</td></tr><tr><td>VideoTree [70]</td><td>63.2</td><td>73.5</td><td>66.2</td></tr><tr><td>VidF4 [37]</td><td>8</td><td>74.1</td><td>-</td></tr><tr><td colspan="4">Ours: Plug in  $T^{*}$  for Efficient Temporal Search</td></tr><tr><td>LLaVA-OneVision-7B [28]</td><td>8</td><td>76.4</td><td>63.6</td></tr><tr><td>+  $T^{*}$ </td><td>8</td><td>80.4</td><td>66.6</td></tr></table>

Table 5. Downstream task evaluation results by plugging in $T^{*}$ as an additional temporal search method for VLMs on NExT-QA and EgoSchema. The video length is shorter than Table 4. Baseline results are directly cited from respective publications.

在搜索效率方面，如表3所示，$T^{*}$ 以显著更少的 TFLOPs 和更低的延迟实现了与基线方法相当的高精度。相较于 VideoAgent（690.7 TFLOPs，34.9秒延迟，49.2% 准确率），基于训练的 $T^{*}$ 表现出更高的效率（169.6 TFLOPs，10.4秒延迟，60.3% 准确率）。尽管均匀采样无需搜索开销，但其需要更多的帧才能达到相似的性能水平，从而导致更高的计算成本。

<table><tr><td rowspan="2">Model</td><td rowspan="2">Frames</td><td colspan="2">Tiny</td><td colspan="2">Test</td></tr><tr><td>Clip</td><td>Video</td><td>Clip</td><td>Video</td></tr><tr><td colspan="6">Baselines using Static Uniform Sampling</td></tr><tr><td>GPT4o</td><td>8</td><td>45.5</td><td>41.5</td><td>45.9</td><td>45.3</td></tr><tr><td>GPT4o + T*</td><td>8</td><td>49.5</td><td>45.0</td><td>49.4</td><td>46.7</td></tr><tr><td>GPT4o</td><td>32</td><td>49.0</td><td>45.5</td><td>52.3</td><td>51.0</td></tr><tr><td>GPT4o + T*</td><td>32</td><td>51.0</td><td>46.5</td><td>54.9</td><td>52.5</td></tr><tr><td>QWen2.5VL 7B</td><td>8</td><td>37.0</td><td>32.0</td><td>40.0</td><td>38.8</td></tr><tr><td>QWen2.5VL 7B + T*</td><td>8</td><td>38.5</td><td>37.0</td><td>42.7</td><td>40.3</td></tr><tr><td>QWen2.5VL 7B</td><td>16</td><td>37.5</td><td>35.0</td><td>40.9</td><td>38.8</td></tr><tr><td>QWen2.5VL 7B + T*</td><td>16</td><td>39.5</td><td>38.5</td><td>43.8</td><td>42.8</td></tr><tr><td>QWen2.5VL 72B</td><td>8</td><td>45.0</td><td>45.0</td><td>51.0</td><td>50.1</td></tr><tr><td>QWen2.5VL 72B + T*</td><td>8</td><td>45.5</td><td>46.0</td><td>53.5</td><td>52.8</td></tr><tr><td>QWen2.5VL 72B</td><td>16</td><td>49.0</td><td>49.5</td><td>53.6</td><td>50.6</td></tr><tr><td>QWen2.5VL 72B + T*</td><td>16</td><td>50.0</td><td>50.0</td><td>55.1</td><td>52.8</td></tr></table>

Table 6. Downstream evaluation results on the Ego4D Longvideo QA dataset. We extend the Ego4D NLQ task by including answer options and responses, and report performance for both clip-level and full video inputs using vision-language models.

## 5.2. 下游任务结果：长视频问答

我们在四个问答数据集上评估了 $T^{*}$ 的效果，将其作为轻量级插件集成到专有（GPT-4o）和开源（LLaVA-OneVision-72B）视觉语言模型中。对于长视频，如表4所示，$T^{*}$ 在多种帧预算、视频长度和视觉语言模型下，一致地提升了 LongVideoBench 和 VideoMME 上的性能。对于短视频，表5表明，在 NExT-QA 和 EgoSchema 数据集上，$T^{*}$ 在使用最少帧数的情况下优于其他帧选择方法。值得注意的是，$T^{*}$ 在较长视频和较小帧预算的场景下尤为有效。在具有8帧约束的 LongVideoBench XLong 子集上，$T^{*}$ 显著提升了最先进模型的性能：使 GPT-4o 在8帧下的性能从 47.1% 提升至 51.9%，并使 LLaVA-OneVision-OV-72B 在32帧下的性能从 56.5% 提升至 62.4%。

## 5.3. Ego4D长视频问答结果

在原始 Ego4D $[19]$ NLQ 任务中，每个样本由文本查询、长达数小时的视频以及一个约为 10 分钟的视频片段组成，该片段为查询提供上下文背景。在 LVHaystack 中，我们招募了七名标注员来回答来自 Ego4D NLQ 测试集的查询，并生成相应的答案选项，从而构建了一个基于第一人称视角的新颖长视频问答数据集。该数据集划分为三个子集：tiny（极小）、dev（验证）和 test（测试）。我们报告了两个主流开源模型 QWen2.5-VL $[2]$ 和 GPT-4o 的性能。为促进未来研究，我们同时提供了使用全长视频（数小时视频）和较短视频片段（分钟级视频）的结果。结果如表 6 所示。

## 6. 分析

## 6.1. $T^{*}$ 的时间与成本复杂度

$T^{*}$ 可被视为一种由基于对象检测器的启发式信息引导的四叉搜索。在最坏情况下，当启发式信息未提供有用线索时，$T^{*}$ 随机将帧上采样至图像网格，其时间复杂度为 $\mathcal{O}(\log L)$ 。在最优情况下，启发式信息总能准确定位网格中最相关的顶层单元格。此时，$T^{*}$ 作为四叉搜索运行，时间复杂度同样为 $\mathcal{O}(\log L)$ 。因此，与执行线性处理并遍历所有帧的其他方法相比，$T^{*}$ 具有更高的效率。在此场景下，处理图像的时间复杂度介于 $\mathcal{O}(L)$ 与 $\mathcal{O}\left(\frac{\log L}{P}\right)$ 之间，其中 $P$ 表示基于对象检测器的启发式算法从图像单元格中选中目标帧的概率。$T^{*}$ 的计算开销 $C$ 为：

$$
C = \underbrace {N _ {\mathrm{VLM}} \cdot C _ {\mathrm{VLM}}} _ {\text { Grounding   Overhead }} + \underbrace {N _ {\mathrm{YOLO-world}} \cdot C _ {\mathrm{YOLO-world}}} _ {\text { Matching   Overhead }},\tag{8}
$$

其中，开销包括视觉语言模型（VLM）进行推理和处理的频率，以及每个图像网格中 YOLO-world 处理相关的成本。$C_{VLM}$ 和 $C_{YOLO-world}$ 的经验测量结果在第 4.1 节中提供。

## 6.2. 采样迭代动态

图3展示了在三次示例视频上，经过多轮时序搜索迭代后，时间焦点的动态变化。可以观察到，我们的方法在各次迭代中逐步使采样权重与真实标注帧对齐，从而增强模型对关键帧的关注能力。值得注意的是，即使对于相距较远的帧（例如顶部视频中约50秒和100秒处的帧），模型也能同时提升其采样权重，这表明其具备捕捉视频中多个关键帧的能力。这种迭代式优化使模型能够准确识别并突出重要帧，进而提升长视频整体理解性能。

## 6.3. 搜索帧数对准确性的影响

本节探讨了搜索帧数对视觉语言模型（VLMs）在 LongVideoBench 上性能的影响。图 4 展示了不同搜索帧数对 VLMs 在 LongVideoBench 上性能的影响。结果表明，$T^{*}$ 在不同帧数下均优于基线模型，并且随着帧数的增加，其表现逐渐接近人类选择（oracle）的准确率。值得注意的是，当使用 64 帧时，$T^{*}$ 的性能与人类选择的帧相当，表明我们的方法能够以更少的帧有效捕捉关键信息。

Video ID: q3FAxTSENEw  
![](images/3.jpg)

Video ID: CdTijM0\_es4  
![](images/4.jpg)

Video ID: 6d-EVupvWzU  
![](images/5.jpg)  
Figure 3. Sampling weight dynamics over iterations for example videos. Ground truth frames are marked in red. Sampling weights progressively focus on ground truth frames across iterations (1, 11, and 21), indicating improved model alignment with keyframes over time. Notably, due to the efficient sampling in temporal search, our model can simultaneously zoom in and focus on distantly located key frames (e.g., around 50s and 100s in the top plot).

![](images/6.jpg)  
Figure 4. Performance improvement with increasing search frames. $T^{*}$ consistently enhances accuracy and reaches near-human oracle performance at 64 frames.

## 7. 相关工作

长视频理解。近期的注意力机制 $[3, 10, 11, 29, 40, 42, 58, 62, 85, 90, 92]$ 和视频 Transformer $[38, 88]$ 改进了时序处理 $[21, 39, 48, 50]$，但在处理长距离依赖关系 $[60]$ 方面仍面临挑战。当前的解决方案采用压缩 $[22, 57]$ 或帧选择 $[16, 33, 54, 56, 79, 83]$ 技术；尽管现有的基准测试 $[65, 93]$ 侧重于长视频，但它们大多在下游问答任务上进行评估，而本文关注的是时序搜索评估。 时序定位与时序搜索。虽然时序定位 [1, 17, 27, 55, 61, 78, 80, 81, 87] 在边界检测方面存在困难，但近期的关键帧选择研究已从“瞥视标注” [9] 发展到基于字幕的方法 [24] 和细粒度方法 [7, 27]。我们的工作聚焦于一个更具挑战性的问题，即针对更长视频的处理。 大海捞针。“大海捞针”类方法涵盖文本领域 $[25, 45]$ 和多模态领域 $[4, 13, 63, 74, 89]$，但依赖于合成数据；而我们的长视频“大海捞针”研究则专注于现实世界中的自然视频上下文。

## 8. 结论

在本研究中，我们重新审视了面向长视频理解的时间搜索范式，探讨了一个涉及所有当前最先进（SOTA）长上下文视觉-语言模型（VLMs）的根本性问题。首先，我们将时间搜索构建为长视频“干草堆”（Long Video Haystack）问题，即在给定特定查询的情况下，从真实世界的长视频的数万帧图像中找出最小规模的关联帧集合。为验证我们的建模方式，我们构建了 LV-HAYSTACK 基准数据集，这是首个包含 15,092 个经过人工标注样本的基准，并配备了一套细粒度的评估指标，用于衡量时间搜索的质量与计算效率。在 SOTA 时间搜索方法下于 LV-HAYSTACK 上的实证结果表明，现有方法在时间搜索能力方面存在显著差距。接下来，我们重新思考长视频中的时间搜索机制，并提出了一种轻量级的时间搜索框架 $T^{*}$ ，该框架将高成本的时间搜索转化为空间搜索问题。大量实验表明，当与视频理解模型集成时，$T^{*}$ 显著提升了当前的 SOTA 性能。我们希望 LV-HAYSTACK 和 $T^{*}$ 框架能够推动高效长视频理解系统开发领域的实质性进展。

## 局限性

我们工作的一个潜在局限在于，假设大多数问题只需少量关键帧即可解决，这一假设可能无法完全适用于需要更广泛上下文或密集推理的复杂任务。此外，我们的方法主要侧重于视觉线索，未利用音频或字幕等其他模态，未来可通过引入这些模态来增强多模态理解能力。

## References

[1] Humam Alwassel, Silvio Giancola, and Bernard Ghanem. Tsp: Temporally-sensitive pretraining of video encoders for localization tasks. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 3173–3183, 2021. 2, 8

[2] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.7

[3] Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer. arXiv preprint arXiv:2004.05150, 2020. 8

[4] Eleftheria Briakou, Colin Cherry, and George Foster. Searching for needles in a haystack: On the role of incidental bilingualism in palm's translation capability. arXiv preprint arXiv:2305.10266, 2023. 2, 8

[5] Dominique Brunet, Edward R Vrscay, and Zhou Wang. On the mathematical properties of the structural similarity index. IEEE Transactions on Image Processing, 21(4):1488–1499, 2011. 3

[6] Keshigeyan Chandrasegaran, Agrim Gupta, Lea M. Hadzic, Taran Kota, Jimming He, Cristóbal Eyzaguirre, Zane Durante, Manling Li, Jiajun Wu, and Li Fei-Fei. Hourvideo: 1-hour video-language understanding, 2024. 1

[7] Houlun Chen, Xin Wang, Hong Chen, Zeyang Zhang, Wei Feng, Bin Huang, Jia Jia, and Wenwu Zhu. Verified: A video corpus moment retrieval benchmark for fine-grained video understanding. arXiv preprint arXiv:2410.08593, 2024. 8

[8] Tianheng Cheng, Lin Song, Yixiao Ge, Wenyu Liu, Xinggang Wang, and Ying Shan. Yolo-world: Real-time open-vocabulary object detection. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 16901–16911, 2024. 5, 18, 19

[9] Ran Cui, Tianwen Qian, Pai Peng, Elena Daskalaki, Jingjing Chen, Xiaowei Guo, Huyang Sun, and Yu-Gang Jiang. Video moment retrieval from text queries via single frame annotation. In Proceedings of the 45th International ACM SIGIR

Conference on Research and Development in Information Retrieval, pages 1033-1043, 2022. 8

[10] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. In The Twelfth International Conference on Learning Representations, 2024. 8

[11] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. Advances in Neural Information Processing Systems, 35:16344–16359, 2022. 8

[12] Shangzhe Di and Yahong Han. Grounded question-answering in long egocentric videos. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(11):14898–14912, 2023. 1

[13] Nigel Joseph Bandeira Dias, Gustavo Teodoro Laureano, and Ronaldo Martins Da Costa. Keyframe selection for visual localization and mapping tasks: A systematic literature review. Robotics, 12(3):88, 2023. 8

[14] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In European Conference on Computer Vision, pages 75–92. Springer, 2025. 2, 4

[15] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Rongrong Ji, and Xing Sun. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis, 2024. 6

[16] Difei Gao, Luowei Zhou, Lei Ji, Linchao Zhu, Yi Yang, and Mike Zheng Shou. Mist: Multi-modal iterative spatial-temporal transformer for long-form video question answering. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 14773–14783, 2023. 8

[17] Junyu Gao and Changsheng Xu. Fast video moment retrieval. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 1523-1532, 2021. 2, 8

[18] Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, Miguel Martin, Tushar Nagarajan, Ilija Radosavovic, Santhosh Kumar Ramakrishnan, Fiona Ryan, Jayant Sharma, Michael Wray, Mengmeng Xu, Eric Zhongcong Xu, Chen Zhao, Siddhant Bansal, Dhruv Batra, Vincent Cartillier, Sean Crane, Tien Do, Morrie Doulaty, Akshay Erapalli, Christoph Feichtenhofer, Adriano Fragomeni, Qichen Fu, Abraham Gebreselasie, Cristina González, James Hillis, Xuhua Huang, Yifei Huang, Wenqi Jia, Weslie Khoo, Jáchym Kolář, Satwik Kottur, Anurag Kumar, Federico Landini, Chao Li, Yanghao Li, Zhenqiang Li, Karttikeya Mangalam, Raghava Modhugu, Jonathan Munro, Tullie Murrell, Takumi Nishiyasu, Will Price, Paola Ruiz, Merey Ramazanova, Leda Sari, Kiran Somasundaram, Audrey Southerland, Yusuke Sugano, Ruijie Tao, Minh Vo, Yuchen Wang, Xindi Wu, Takuma Yagi, Ziwei Zhao, Yunyi Zhu, Pablo Arbeláez, David Crandall, Dima Damen, Giovanni Maria Farinella, Christian Fuegen, Bernard Ghanem, Vamsi Krishna Ithapu, C. V. Jawahar, Hanbyul Joo, Kris Kitani, Haizhou Li, Richard Newcombe, Aude Oliva, Hyun Soo

Park, James M. Rehg, Yoichi Sato, Jianbo Shi, Mike Zheng Shou, Antonio Torralba, Lorenzo Torresani, Mingfei Yan, and Jitendra Malik. Ego4d: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18995–19012, 2022. 1, 2, 3, 19

[19] Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, et al. Ego4d: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 18995–19012, 2022. 6, 7

[20] Wenyi Hong, Weihan Wang, Ming Ding, Wenmeng Yu, Qingsong Lv, Yan Wang, Yean Cheng, Shiyu Huang, Junhui Ji, Zhao Xue, Lei Zhao, Zhuoyi Yang, Xiaotao Gu, Xiaohan Zhang, Guanyu Feng, Da Yin, Zihan Wang, Ji Qi, Xixuan Song, Peng Zhang, Debing Liu, Bin Xu, Juanzi Li, Yuxiao Dong, and Jie Tang. Cogvlm2: Visual language models for image and video understanding, 2024. 2

[21] Minyoung Hwang, Joey Hejna, Dorsa Sadigh, and Yonatan Bisk. Motif: Motion instruction fine-tuning, 2024. 8

[22] Peng Jin, Ryuichi Takanobu, Wancai Zhang, Xiaochun Cao, and Li Yuan. Chat-univi: Unified visual representation empowers large language models with image and video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13700-13710, 2024. 2, 8

[23] Kumara Kahatapitiya, Kanchana Ranasinghe, Jongwoo Park, and Michael S Ryoo. Language repository for long video understanding. arXiv preprint arXiv:2403.14622, 2024. 6

[24] Keito Kudo, Haruki Nagasawa, Jun Suzuki, and Nobuyuki Shimizu. A challenging multimodal video summary: Simultaneously extracting and generating keyframe-caption pairs from video. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 7380-7402, 2023. 8

[25] Yuri Kuratov, Aydar Bulatov, Petr Anokhin, Dmitry Sorokin, Artyom Sorokin, and Mikhail Burtsev. In search of needles in a 11m haystack: Recurrent memory finds what llms miss, 2024. 2, 8

[26] Jie Lei, Licheng Yu, Mohit Bansal, and Tamara Berg. Tvqa: Localized, compositional video question answering. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, 2018. 1

[27] Jie Lei, Tamara L Berg, and Mohit Bansal. Detecting moments and highlights in videos via natural language queries. Advances in Neural Information Processing Systems, 34:11846–11858, 2021. 2, 8

[28] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024. 2, 5, 6, 19

[29] Dacheng Li, Rulin Shao, Anze Xie, Eric P Xing, Xuezhe Ma, Ion Stoica, Joseph E Gonzalez, and Hao Zhang. Distflashattn: Distributed memory-efficient attention for long-context llms training. In First Conference on Language Modeling, 2024. 8

[30] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen

image encoders and large language models. In International conference on machine learning, pages 19730–19742. PMLR, 2023. 18

[31] KunChang Li, Yinan He, Yi Wang, Yizhuo Li, Wenhai Wang, Ping Luo, Yali Wang, Limin Wang, and Yu Qiao. Videochat: Chat-centric video understanding. arXiv preprint arXiv:2305.06355, 2023. 2

[32] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 22195-22206, 2024. 2, 6

[33] Yunxin Li, Xinyu Chen, Baotain Hu, and Min Zhang. Llms meet long video: Advancing long video question answering with an interactive visual adapter in llms. arXiv preprint arXiv:2402.13546, 2024. 8

[34] Yang Li, Yuxin Wen, Michael S. Ryoo, et al. End-to-end video question answering with frame scoring mechanisms and adaptive sampling. arXiv preprint arXiv:2407.15047, 2024. 2

[35] Yang Li, Yuxin Wen, Michael S. Ryoo, et al. Needle in a video haystack: A scalable synthetic evaluator for video mllms. arXiv preprint arXiv:2406.09367, 2024. 2

[36] Jianxin Liang, Xiaojun Meng, Yueqian Wang, Chang Liu, Qun Liu, and Dongyan Zhao. End-to-end video question answering with frame scoring mechanisms and adaptive sampling. In arXiv preprint arXiv:2407.15047, 2024. 1

[37] Jianxin Liang, Xiaojun Meng, Yueqian Wang, Chang Liu, Qun Liu, and Dongyan Zhao. End-to-end video question answering with frame scoring mechanisms and adaptive sampling. arXiv preprint arXiv:2407.15047, 2024. 2, 6

[38] Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection. arXiv preprint arXiv:2311.10122, 2023. 8

[39] Aixin Liu, Bei Feng, Bin Wang, Bingxuan Wang, Bo Liu, Chenggang Zhao, Chengqi Dengr, Chong Ruan, Damai Dai, Daya Guo, et al. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. arXiv preprint arXiv:2405.04434, 2024. 8

[40] Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. arXiv preprint arXiv:2310.01889, 2023. 8

[41] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36, 2024. 1

[42] Hao Liu, Matei Zaharia, and Pieter Abbeel. Ringattention with blockwise transformers for near-infinite context. In The Twelfth International Conference on Learning Representations, 2024. 8

[43] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very long-form video language understanding. In Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2023. 6

[44] Matthias Minderer, Alexey Gritsenko, Austin Stone, Maxim Neumann, Dirk Weissenborn, Alexey Dosovitskiy, Aravindh

Mahendran, Anurag Arnab, Mostafa Dehghani, Zhuoran Shen, et al. Simple open-vocabulary object detection. In European Conference on Computer Vision, pages 728–755. Springer, 2022. 2

[45] Elliot Nelson, Georgios Kollias, Payel Das, Subhajit Chaudhury, and Soham Dan. Needle in the haystack for memory based large language models, 2024. 2, 8

[46] Elliot Nelson, Georgios Kollias, Payel Das, Subhajit Chaudhury, and Soham Dan. Needle in the haystack for memory based large language models. arXiv preprint arXiv:2407.01437, 2024. 2

[47] OpenAI, Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, Red Avila, Igor Babuschkin, Suchir Balaji, Valerie Balcom, Paul Baltescu, Haiming Bao, Mohammad Bavarian, Jeff Belgium, Irwan Bello, Jake Berdine, Gabriel Bernadett-Shapiro, Christopher Berner, Lenny Bogdonoff, Oleg Boiko, Madelaine Boyd, Anna-Luisa Brakman, Greg Brockman, Tim Brooks, Miles Brundage, Kevin Button, Trevor Cai, Rosie Campbell, Andrew Cann, Brittany Carey, Chelsea Carlson, Rory Carmichael, Brooke Chan, Che Chang, Fotis Chantzis, Derek Chen, Sully Chen, Ruby Chen, Jason Chen, Mark Chen, Ben Chess, Chester Cho, Casey Chu, Hyung Won Chung, Dave Cummings, Jeremiah Currier, Yunxing Dai, Cory Decareaux, Thomas Degry, Noah Deutsch, Damien Deville, Arka Dhar, David Dohan, Steve Dowling, Sheila Dunning, Adrien Ecoffet, Atty Eleti, Tyna Eloundou, David Farhi, Liam Fedus, Niko Felix, Simón Posada Fishman, Juston Forte, Isabella Fulford, Leo Gao, Elie Georges, Christian Gibson, Vik Goel, Tarun Gogineni, Gabriel Goh, Rapha Gontijo-Lopes, Jonathan Gordon, Morgan Grafstein, Scott Gray, Ryan Greene, Joshua Gross, Shixiang Shane Gu, Yufei Guo, Chris Hallacy, Jesse Han, Jeff Harris, Yuchen He, Mike Heaton, Johannes Heidecke, Chris Hesse, Alan Hickey, Wade Hickey, Peter Hoeschele, Brandon Houghton, Kenny Hsu, Shengli Hu, Xin Hu, Joost Huizinga, Shantanu Jain, Shawn Jain, Joanne Jang, Angela Jiang, Roger Jiang, Haozhun Jin, Denny Jin, Shino Jomoto, Billie Jonn, Heewoo Jun, Tomer Kaftan, Łukasz Kaiser, Ali Kamali, Ingmar Kanitscheider, Nitish Shirish Keskar, Tabarak Khan, Logan Kilpatrick, Jong Wook Kim, Christina Kim, Yongjik Kim, Jan Hendrik Kirchner, Jamie Kiros, Matt Knight, Daniel Kokotajlo, Łukasz Kondraciuk, Andrew Kondrich, Aris Konstantinidis, Kyle Kosic, Gretchen Krueger, Vishal Kuo, Michael Lampe, Ikai Lan, Teddy Lee, Jan Leike, Jade Leung, Daniel Levy, Chak Ming Li, Rachel Lim, Molly Lin, Stephanie Lin, Mateusz Litwin, Theresa Lopez, Ryan Lowe, Patricia Lue, Anna Makanju, Kim Malfacini, Sam Manning, Todor Markov, Yaniv Markovski, Bianca Martin, Katie Mayer, Andrew Mayne, Bob McGrew, Scott Mayer McKinney, Christine McLeavey, Paul McMillan, Jake McNeil, David Medina, Aalok Mehta, Jacob Menick, Luke Metz, Andrey Mishchenko, Pamela Mishkin, Vinnie Monaco, Evan Morikawa, Daniel Mossing, Tong Mu, Mira Murati, Oleg Murk, David Mély, Ashvin Nair, Reiichiro Nakano, Rajeev Nayak, Arvind Neelakantan, Richard Ngo, Hyeonwoo Noh, Long Ouyang, Cullen O’Keefe, Jakub Pachocki, Alex Paino

Joe Palermo, Ashley Pantuliano, Giambattista Parascandolo, Joel Parish, Emy Parparita, Alex Passos, Mikhail Pavlov, Andrew Peng, Adam Perelman, Filipe de Avila Belbute Peres, Michael Petrov, Henrique Ponde de Oliveira Pinto, Michael, Pokorny, Michelle Pokrass, Vitchyr H. Pong, Tolly Powell, Alethea Power, Boris Power, Elizabeth Proehl, Raul Puri, Alec Radford, Jack Rae, Aditya Ramesh, Cameron Raymond, Francis Real, Kendra Rimbach, Carl Ross, Bob Rotsted, Henri Roussez, Nick Ryder, Mario Saltarelli, Ted Sanders, Shibani Santurkar, Girish Sastry, Heather Schmidt, David Schnurr, John Schulman, Daniel Selsam, Kyla Sheppard, Toki Sherbakov, Jessica Shieh, Sarah Shoker, Pranav Shyam, Szymon Sidor, Eric Sigler, Maddie Simens, Jordan Sitkin, Katarina Slama, Ian Sohl, Benjamin Sokolowsky, Yang Song, Natalie Staudacher, Felipe Petroski Such, Natalie Summers, Ilya Sutskever, Jie Tang, Nikolas Tezak, Madeleine B. Thompson, Phil Tillet, Amin Tootoonchian, Elizabeth Tseng, Preston Tuggle, Nick Turley, Jerry Tworek, Juan Felipe Cerón Uribe, Andrea Vallone, Arun Vijayvergiya, Chelsea Voss, Carroll Wainwright, Justin Jay Wang, Alvin Wang, Ben Wang, Jonathan Ward, Jason Wei, CJ Weinmann, Akila Welihinda, Peter Welinder, Jiayi Weng, Lilian Weng, Matt Wiethoff, Dave Willner, Clemens Winter, Samuel Wolrich, Hannah Wong, Lauren Workman, Sherwin Wu, Jeff Wu, Michael Wu, Kai Xiao, Tao Xu, Sarah Yoo, Kevin Yu, Qiming Yuan, Wojciech Zaremba, Rowan Zellers, Chong Zhang, Marvin Zhang, Shengjia Zhao, Tianhao Zheng, Juntang Zhuang, William Zhuk, and Barret Zoph. Gpt-4 technical report, 2023. 2

[48] Richard Yuanzhe Pang, Alicia Parrish, Nitish Joshi, Nikita Nangia, Jason Phang, Angelica Chen, Vishakh Padmakumar, Johnny Ma, Jana Thompson, He He, et al. Quality: Question answering with long input texts, yes! arXiv preprint arXiv:2112.08608, 2021. 8

[49] Jongwoo Park, Kanchana Ranasinghe, Kumara Kahatapitiya, Wonjeong Ryoo, Donghyun Kim, and Michael S Ryoo. Too many frames, not all useful: Efficient strategies for long-form video qa. arXiv preprint arXiv:2406.09396, 2024. 2, 4, 6

[50] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. Yarn: Efficient context window extension of large language models. arXiv preprint arXiv:2309.00071, 2023. 8

[51] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision, 2021. 18

[52] Kanchana Ranasinghe, Xiang Li, Kumara Kahatapitiya, and Michael S Ryoo. Understanding long videos in one multimodal language model pass. arXiv preprint arXiv:2403.16998, 2024. 6

[53] Ruchit Rawal, Khalid Saifullah, Miquel Farré, Ronen Basri, David Jacobs, Gowthami Somepalli, and Tom Goldstein. Cinepile: A long video question answering dataset and benchmark. arXiv preprint arXiv:2405.08813, 2024. 2, 6

[54] Shuhuai Ren, Linli Yao, Shicheng Li, Xu Sun, and Lu Hou. Timechat: A time-sensitive multimodal large language model for long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14313–14323, 2024. 8

[55] Cristian Rodriguez, Edison Marrese-Taylor, Fatemeh Sadat Saleh, Hongdong Li, and Stephen Gould. Proposal-free temporal moment localization of a natural-language query in video using guided attention. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2464–2473, 2020. 2, 8

[56] David Romero and Thamar Solorio. Question-instructed visual descriptions for zero-shot video question answering. arXiv preprint arXiv:2402.10698, 2024. 2, 8

[57] Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu, Haozhe Chi, Xun Guo, Tian Ye, Yanting Zhang, et al. Moviechat: From dense token to sparse memory for long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 18221–18232, 2024. 8

[58] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding, 2021. 8

[59] Reuben Tan, Ximeng Sun, Ping Hu, Jui-hsien Wang, Hanieh Deilamsalehy, Bryan A Plummer, Bryan Russell, and Kate Saenko. Koala: Key frame-conditioned long video-llm. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13581–13591, 2024. 2

[60] Yi Tay, Mostafa Dehghani, Samira Abnar, Yikang Shen, Dara Bahri, Philip Pham, Jinfeng Rao, Liu Yang, Sebastian Ruder, and Donald Metzler. Long range arena: A benchmark for efficient transformers. arXiv preprint arXiv:2011.04006, 2020.8

[61] Yapeng Tian, Jing Shi, Bochen Li, Zhiyao Duan, and Chenliang Xu. Audio-visual event localization in unconstrained videos. In Proceedings of the European conference on computer vision (ECCV), pages 247–263, 2018. 2, 8

[62] Szymon Tworkowski, Konrad Staniszewski, Mikołaj Pacek, Yuhuai Wu, Henryk Michalewski, and Piotr Miłoś. Focused transformer: Contrastive training for context scaling, 2023. 8

[63] Hengyi Wang, Haizhou Shi, Shiwei Tan, Weiyi Qin, Wenyuan Wang, Tunyu Zhang, Akshay Nambi, Tanuja Ganu, and Hao Wang. Multimodal needle in a haystack: Benchmarking long-context capability of multimodal large language models. arXiv preprint arXiv:2406.11230, 2024. 2, 8

[64] Jiawei Wang, Liping Yuan, Yuchen Zhang, and Haomiao Sun. Tarsier: Recipes for training and evaluating large video description models. arXiv preprint arXiv:2407.00634, 2024.1

[65] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, et al. Lvbench: An extreme long video understanding benchmark. arXiv preprint arXiv:2406.08035, 2024. 2, 6, 8

[66] Weiyun Wang, Shuibo Zhang, Yiming Ren, Yuchen Duan, Tiantong Li, Shuo Liu, Mengkang Hu, Zhe Chen, Kaipeng Zhang, Lewei Lu, et al. Needle in a multimodal haystack. arXiv preprint arXiv:2406.07230, 2024. 2

[67] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large language model as agent. European Conference on Computer Vision (ECCV), 2024. 2, 4, 6

[68] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large

language model as agent. arXiv preprint arXiv:2403.10517, 2024. 2, 5, 16, 18

[69] Yi Wang, Kunchang Li, Yizhuo Li, Yinan He, Bingkun Huang, Zhiyu Zhao, Hongjie Zhang, Jilan Xu, Yi Liu, Zun Wang, et al. Internvideo: General video foundation models via generative and discriminative learning. arXiv preprint arXiv:2212.03191, 2022. 6

[70] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for llm reasoning on long videos. arXiv preprint arXiv:2405.19209, 2024. 2, 4, 6

[71] Yuxin Wen et al. Too many frames, not all useful: Efficient strategies for long-form video qa. arXiv preprint arXiv:2406.09396, 2024. 1

[72] Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: A benchmark for long-context interleaved video-language understanding, 2024. 1, 2, 3, 5, 6, 14, 15, 16, 19

[73] Penghao Wu and Saining Xie. V?: Guided visual search as a core mechanism in multimodal llms. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13084–13094, 2024. 2, 4

[74] Tsung-Han Wu, Giscard Biamby, Jerome Quenum, Ritwik Gupta, Joseph E. Gonzalez, Trevor Darrell, and David M. Chan. Visual haystacks: A vision-centric needle-in-a-haystack benchmark, 2024. 8

[75] Zuxuan Wu, Caiming Xiong, Chih-Yao Ma, Richard Socher, and Larry S Davis. Adaframe: Adaptive frame selection for fast video recognition. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1278–1287, 2019. 2

[76] Zhenyu Wu et al. Discovering spatio-temporal rationales for video question answering. arXiv preprint arXiv:2307.12058, 2023. 1

[77] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In IEEE Conference on Computer Vision and Pattern Recognition, CVPR 2021, virtual, June 19-25, 2021, pages 9777–9786. Computer Vision Foundation / IEEE, 2021. 6

[78] Shaoning Xiao, Long Chen, Songyang Zhang, Wei Ji, Jian Shao, Lu Ye, and Jun Xiao. Boundary proposal network for two-stage natural language video localization. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 2986-2994, 2021. 2, 8

[79] Jiaqi Xu, Cuiling Lan, Wenxuan Xie, Xuejin Chen, and Yan Lu. Retrieval-based video language model for efficient long video question answering. arXiv preprint arXiv:2312.04931, 2023. 8

[80] Shen Yan, Xuehan Xiong, Arsha Nagrani, Anurag Arnab, Zhonghao Wang, Weina Ge, David Ross, and Cordelia Schmid. Unloc: A unified framework for video localization tasks. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 13623-13633, 2023. 2, 8

[81] Jinhui Ye, Wenxiang Jiao, Xing Wang, Zhaopeng Tu, and Hui Xiong. Cross-modality data augmentation for end-to-end sign

language translation. arXiv preprint arXiv:2305.11096, 2023.
8

[82] Jinhui Ye, Xing Wang, Wenxiang Jiao, Junwei Liang, and Hui Xiong. Improving gloss-free sign language translation by reducing representation density. arXiv preprint arXiv:2405.14312, 2024. 2

[83] Shoubin Yu, Jaemin Cho, Prateek Yadav, and Mohit Bansal. Self-chained image-language model for video localization and question answering. Advances in Neural Information Processing Systems, 36, 2024. 2, 6, 8

[84] Sicheng Yu, Chengkai Jin, Huanyu Wang, Zhenghao Chen, Sheng Jin, Zhongrong Zuo, Xioalei Xu, Zhenbang Sun, Bingni Zhang, Jiawei Wu, et al. Frame-voyager: Learning to query frames for video large language models. arXiv preprint arXiv:2410.03226, 2024. 2

[85] Manzil Zaheer, Guru Guruganesh, Kumar Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, et al. Big bird: Transformers for longer sequences. Advances in neural information processing systems, 33:17283–17297, 2020. 8

[86] Ce Zhang, Taixi Lu, Md Mohaiminul Islam, Ziyang Wang, Shoubin Yu, Mohit Bansal, and Gedas Bertasius. A simple llm framework for long-range video question-answering. arXiv preprint arXiv:2312.17235, 2023. 2, 6

[87] Hao Zhang, Aixin Sun, Wei Jing, and Joey Tianyi Zhou. Span-based localizing network for natural language video localization. arXiv preprint arXiv:2004.13931, 2020. 2, 8

[88] Hang Zhang, Xin Li, and Lidong Bing. Video-llama: An instruction-tuned audio-visual language model for video understanding. arXiv preprint arXiv:2306.02858, 2023. 8

[89] Zijia Zhao, Haoyu Lu, Yuqi Huo, Yifan Du, Tongtian Yue, Longteng Guo, Bingning Wang, Weipeng Chen, and Jing Liu. Needle in a video haystack: A scalable synthetic framework for benchmarking video mllms. arXiv preprint arXiv:2406.09367, 2024. 2, 8

[90] Jiaming Zhou, Kun-Yu Lin, Haoxin Li, and Wei-Shi Zheng. Graph-based high-order relation modeling for long-term action recognition. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 8984-8993, 2021. 8

[91] Jiaming Zhou, Hanjun Li, Kun-Yu Lin, and Junwei Liang. Adafocus: Towards end-to-end weakly supervised learning for long-video action understanding. arXiv preprint arXiv:2311.17118, 2023. 2

[92] Jiaming Zhou, Kun-Yu Lin, Yu-Kun Qiu, and Wei-Shi Zheng. Twinformer: Fine-to-coarse temporal modeling for long-term action recognition. IEEE Transactions on Multimedia, 2024. 8

[93] Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Shitao Xiao, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. Mlvu: A comprehensive benchmark for multi-task long video understanding. arXiv preprint arXiv:2406.04264, 2024. 2, 6, 8

## Appendix

## Table of Contents

A Ablation Study 14  
A.1. Ablation on Question Grounding . . . 14  
A.2. Ablation on Searching Algorithm . . . 14  
A.3. Ablation on Searching Utility Metrics 15  
A.4. Correlation between Search Utility and Video Understanding . . . . . . . . 15  
B Complexity Analysis on T\* 15  
C Detail Analysis on LongVideoBench 17  
D Implementation Details 17  
D.1. Implementation of Training-free T\* . 17  
D.2. Implementation of Trainable T\* . . . 17  
D.3. Implementation of the baseline VideoAgent . . . . . . . . . . . 18  
D.4. Video QA Implementation . . . . . . 19  
D.5. Implementation of Different Search Strategies . . . . . . . . . . . 19  
E Data Annotation Details 19  
E.1. HAYSTACK-LVBENCH . . . . . . . 19  
E.2. HAYSTACK-EGO4D . . . . . . . 19  
F. Data Annotation Interface 20  
G Qualitative Analysis 21  
H Prompt Design 21  
H.1. Prompt for Question Grounding . . . 21  
H.2. Prompt for Question Answering . . . 21  
H.3. Prompt for Distractor Generation . . . 21

## A. Ablation Study

This section investigates the sensitivity of different parameters in our proposed $T^{*}$ framework.

## A.1. Ablation on Question Grounding

Question Grounding transforms the original question into spatially queryable targets, as detailed in Section 4. In this study, we examine how increasing computational resources for Question grounding affects the efficiency and quality of the search process. Specifically, we analyze the impact of scaling Vision-Language Models (VLMs) from 7B (LLaVA) to 72B (LLaVA) parameters, as well as varying the number of initial frames, from 8 to 32.

The results, summarized in Table 7, indicate that increasing the VLM size and the number of initial frames marginally enhances both the effectiveness of the search process and downstream task performance. These results suggest that Question Grounding can be effectively achieved with modest resource allocations, offering a favorable balance between performance and resource usage.

<table><tr><td>Grounding VLM</td><td>Frames</td><td>TFLOPs</td><td>Visual F1</td><td>QA Acc</td></tr><tr><td>LLaVA-OneVision-7B</td><td>8</td><td>26.9</td><td>59.9</td><td>59.8</td></tr><tr><td>LLaVA-OneVision-72B</td><td>8</td><td>148.5</td><td>60.6</td><td>59.9</td></tr><tr><td>LLaVA-OneVision-7B</td><td>32</td><td>108.2</td><td>60.7</td><td>60.3</td></tr></table>

Table 7. Impact of VLM size and initial frame count on question grounding and search effectiveness on LV-HAYSTACK. Experimental settings are aligned with the baseline setup reported in Section 4 (main paper). Our results indicate that increasing the resources for question grounding results in marginal improvements in search effectiveness (< 1% gain in QA Acc.).

## A.2. Ablation on Searching Algorithm

$T^{*}$ aims to reduce computational overhead by partially representing the video as an $n \times n$ image grid. This approach leverages well-trained image models to systematically replace irrelevant grid cells until the target is found, based on a specified threshold $\theta$ .

Impact of Grid Size $(n)$ : We investigate how the configuration of the concatenated image grid affects both the search cost and the efficacy of the search process. Figure 5 displays the impact of varying grid sizes n (represented on the X-axis) on the average number of search steps and the corresponding average accuracy on LongVideoBench [72] XL subset.

Impact of Return Threshold $\theta$ : We examine how varying the return threshold $\theta$ impacts the efficiency and efficacy of the search process. As demonstrated in Figure 6, increasing the threshold tends to improve the accuracy of the search results but at the cost of increased computational effort. This trade-off is critical; thus, we have selected a default threshold of $\theta = 0.6$ for a balanced approach.

![](images/7.jpg)  
Figure 5. Grid Size Impact on Search Performance. The red line represents the average number of search iterations for different image grid configurations, while the blue line shows the performance on the LongVideoBench [72] XL subset using 8 frames and the LLaVA-72B as the downstream QA model.

![](images/8.jpg)  
Figure 6. Impact of Return Threshold $\theta$ . The graph clearly illustrates the trade-off between threshold settings and search performance: lower thresholds result in quicker searches but may reduce accuracy, while higher thresholds enhance accuracy at the expense of increased search steps and computational cost.

## A.3. Ablation on Searching Utility Metrics

In our primary evaluation framework, we adopt Temporal Similarity and Visual Similarity as core metrics for measuring search utility. To further investigate the robustness of our framework, we include semantic distance as an additional metric for ablation studies. Semantic distance measures the alignment of high-level features between predicted and annotated frames, as encoded in pretrained models such as openai/clip-vit-large-patch14.

The results on HAYSTACK-EGO4D are shown Appendix Table 8. While this metric provides insights into the semantic relevance of frames, our results reveal that its scores are closely clustered across methods, ranging from 87.9 to 89.2.

Therefore, semantic distance, while informative, does not significantly discriminate between methods due to the high-level feature similarities shared across retrieved keyframes. We exclude it as an evaluation metric to maintain focus on the more distinctive temporal and visual search utility.

## A.4. Correlation between Search Utility and Video Understanding

As discussed in Section 2.3, we propose multiple temporal and visual metrics to evaluate search utility. To identify the metrics most correlated with long-form video understanding, we analyzed the Pearson and Spearman correlation coefficients between utility scores and downstream task accuracy. Table 9 shows that Temporal F1 has the highest Pearson correlation, while Temporal Precision has the highest Spearman correlation with downstream performance, highlighting these metrics as strong predictors of effective video understanding.

## B. Complexity Analysis on $T^{*}$

In this section, we analyze the time and cost complexity of the $T^{*}$ search algorithm. $T^{*}$ leverages adaptive temporal and spatial upsampling to efficiently collect partial information from the video and progressively determine the keyframe distribution. Based on previous observations, $T^{*}$ prioritizes high-probability regions for efficient keyframe localization, similar to an A\* search algorithm. By retaining only a portion of the video grid cells in each iteration (up to 1/b of total cells), $T^{*}$ effectively performs a multi-branch search guided by a heuristic scoring function, forming a b-way search tree.

As illustrated in Figure 7, $T^{*}$ is a quaternary search algorithm operating on a $b$ -ary search tree. At each step, video frames are sampled on a grid with $b = n \times n$ cells. The top $25\%$ of regions based on their scores are retained, and the algorithm prioritizes sampling frames around these high-scoring regions. Similar to the A\* algorithm, $T^{*}$ uses a heuristic scoring function to select branches, thereby shortening the search path. Ultimately, it performs a quaternary search with a heuristic function on a $b$ -ary tree.

To simplify the discussion, assume a video of length L, containing only one frame that satisfies the target condition $f_{t}$ . The grid size is $b = 2 \times 2$ , and the probability that the scoring function selects the correct branch is P. The complexity analysis is conducted for the worst-case, best-case, and average-case scenarios.

Worst Case $(P \leq \frac{1}{b})$ : In the worst case, when $P \leq \frac{1}{b}$ , the scoring function provides no effective guidance, effectively selecting branches at random. The algorithm degrades to a linear search, sequentially checking each frame until the target frame $f_{t}$ is found. The time complexity can be expressed as:

$$
T _ {\text { worst }} = \mathcal {O} (L),\tag{9}
$$

<table><tr><td rowspan="3">Method</td><td rowspan="3">Frames↓</td><td colspan="6">HAYSTACK-EGO4D</td><td colspan="3"></td></tr><tr><td colspan="3">Temporal</td><td colspan="3">Visual</td><td colspan="3">Semantic</td></tr><tr><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td><td>Precision ↑</td><td>Recall ↑</td><td> $F_1$ ↑</td></tr><tr><td colspan="11">Baselines: Static Frame Sampling</td></tr><tr><td>Uniform [72]</td><td>8</td><td>1.0</td><td>3.4</td><td>1.6</td><td>58.0</td><td>63.0</td><td>60.2</td><td>87.2</td><td>89.3</td><td>88.2</td></tr><tr><td>Uniform [72]</td><td>32</td><td>1.1</td><td>14.8</td><td>2.0</td><td>58.5</td><td>65.6</td><td>61.5</td><td>87.3</td><td>90.4</td><td>88.8</td></tr><tr><td colspan="11">Baselines: Adaptive Frame Selection</td></tr><tr><td>VideoAgent [68]</td><td>10.1</td><td>1.7</td><td>5.8</td><td>2.7</td><td>58.0</td><td>62.4</td><td>59.9</td><td>87.0</td><td>88.9</td><td>87.9</td></tr><tr><td>Retrieval-based</td><td>8</td><td>1.2</td><td>4.2</td><td>1.9</td><td>58.5</td><td>61.7</td><td>59.9</td><td>87.3</td><td>88.7</td><td>88.0</td></tr><tr><td>Retrieval-based</td><td>32</td><td>1.0</td><td>13.8</td><td>1.9</td><td>58.5</td><td>65.4</td><td>61.4</td><td>87.3</td><td>90.5</td><td>88.9</td></tr><tr><td colspan="11">Ours:  $T^*$  for Zooming In Temporal Search</td></tr><tr><td>Attention-based</td><td>8</td><td>2.2</td><td>7.5</td><td>3.3</td><td>58.4</td><td>62.5</td><td>60.2</td><td>87.3</td><td>89.1</td><td>88.1</td></tr><tr><td>Training-based</td><td>8</td><td>1.4</td><td>4.9</td><td>2.1</td><td>58.0</td><td>61.5</td><td>59.6</td><td>87.2</td><td>89.0</td><td>88.0</td></tr><tr><td>Detector-based</td><td>8</td><td>1.7</td><td>5.8</td><td>2.7</td><td>63.8</td><td>70.1</td><td>66.8</td><td>87.2</td><td>88.9</td><td>87.9</td></tr><tr><td>Detector-based</td><td>32</td><td>1.8</td><td>26.3</td><td>3.4</td><td>62.9</td><td>76.2</td><td>68.9</td><td>87.2</td><td>91.4</td><td>89.2</td></tr></table>

Table 8. Results of searching utility on LV-HAYSTACK. Best results for the 8-frame setting are underlined, and best results for the 32-frame setting are in bold. We include semantic metric (detailed in Appendix A.3) for ablation. Scores range closely from 87.9 to 89.2, showing limited differentiation across methods compared to temporal and visual metrics.

<table><tr><td>Metric</td><td>Pearson Correlation</td><td>Pearson p-value</td><td>Spearman Correlation</td><td>Spearman p-value</td></tr><tr><td>Temporal  $F_1$ </td><td>0.901</td><td>0.037</td><td>0.700</td><td>0.188</td></tr><tr><td>Temporal Precision</td><td>0.828</td><td>0.084</td><td>0.975</td><td>0.005</td></tr><tr><td>Visual  $F_1$ </td><td>0.829</td><td>0.083</td><td>0.600</td><td>0.285</td></tr><tr><td>Temporal Recall</td><td>0.655</td><td>0.231</td><td>0.700</td><td>0.188</td></tr><tr><td>Visual Recall</td><td>0.568</td><td>0.317</td><td>0.500</td><td>0.391</td></tr><tr><td>Visual Precision</td><td>0.327</td><td>0.591</td><td>0.100</td><td>0.873</td></tr></table>

Table 9. Pearson and Spearman correlations (with p-values) between search utility metrics and downstream task accuracy. The highest correlations are highlighted in bold for Temporal $F_{1}$ and Temporal Precision, suggesting they are strong predictors of effective video understanding performance.  
![](images/9.jpg)  
Figure 7. Illustration of the $T^{*}$ search process on a b-ary tree. The video duration is 3.6k seconds, and the target white trash appears between 1532 and 1539 seconds. Numbers in the figure indicate the visited intervals of nodes, while the lines indicate the visited nodes and the search trajectory.

where L is the total number of video frames.

Best Case $(P = 1)$ : In the best case, when P = 1, the scoring function always selects the correct branch leading towards the target frame. The algorithm approaches the target frame directly at each step, similar to a b-ary search. The time complexity is given by:

$$
T _ {\mathrm{best}} = \mathcal {O} (\log_ {b} L),\tag{10}
$$

where $b = n \times n$ is the branching factor determined by the grid size.

General Case ( $\frac{1}{b} < P < 1$ ): In the general case, the scoring function improves branch selection accuracy based on scene correlations (e.g., a kitchen scene is more likely to contain a refrigerator than a bed). The search process can be modeled as a tree with depth:

$$
m = \log_ {b} L,\tag{11}
$$

where $m$ represents the depth of the tree. At each level, the expected number of attempts to correctly select the branch is $\frac{1}{P}$ . Therefore, the total expected number of nodes visited is:

$$
E [ N ] = m \times \frac {1}{P},\tag{12}
$$

where $E[N]$ represents the expected number of nodes visited.

The average time complexity is then given by:

$$
T _ {\text { avg }} = \mathcal {O} \left(\frac {\log_ {b} L}{P}\right),\tag{13}
$$

where the efficiency of the algorithm is inversely proportional to the scoring function's accuracy $P$ . A higher $P$ value reduces the exploration of incorrect branches, significantly improving efficiency.

![](images/10.jpg)  
Figure 8. Empirical results on search complexity of $T^{*}$ . We show the number of iterations of $T^{*}$ on the LongVideoBench dataset, dividing videos with lengths between 0 and 4000 seconds into four groups. The figure shows the generally required intensity of iterative search as the length of videos vary.

Figure 8 shows the behavior of $T^{*}$ across various video lengths, presenting empirical statistics of search steps from our LV-HAYSTACK dataset. The statistical results demonstrate that for videos ranging from 100 to 3600 seconds, the average number of search steps is categorized into four equidistant groups. The average number of steps required by $T^{*}$ increases gradually with video length. Notably, for videos longer than 3000 seconds, the maximum number of search steps recorded is 161, the minimum is 5 steps, and the average is 41.5 steps to complete the search. These variations are attributable to the differing intrinsic correlations within the content of each video, which informs the heuristic-based object detection process.

## C. Detail Analysis on LongVideoBench

Table 10 highlights the impact of incorporating $T^{*}$ as a frame selection module on QA accuracy across different video lengths in the LongVideoBench dataset.

Overall Effectiveness of $T^{*}$ : Incorporating $T^{*}$ consistently improves QA accuracy for both GPT4o and LLaVA-OneVision-72B across all video lengths, demonstrating the effectiveness of the keyframe selection module in enhancing video understanding. For instance, in XLong videos (15-60 minutes), GPT4o's accuracy improves from 47.1 to 51.55 ± 0.35, while LLaVA-OneVision-72B's accuracy increases from 53.7 to 55.25 ± 0.25.

Impact of Video Length: The improvements are more pronounced for longer videos (XLong and Long), where information density is higher, suggesting that $T^{*}$ is particularly effective in identifying and prioritizing relevant frames in complex scenarios. For shorter videos (Medium and Short), while the improvements are relatively smaller, $T^{*}$ still contributes to stabilizing performance across multiple runs.

Effect of Model Size: Larger models, such as LLaVA-OneVision-72B, benefit slightly more from $T^{*}$ compared to smaller models like GPT4o, especially for longer videos. This indicates that larger models can better utilize the high-quality keyframes selected by $T^{*}$ .

In conclusion, $T^{*}$ consistently enhances QA accuracy across various video lengths, with greater impact on longer videos and larger models. These results demonstrate the potential of $T^{*}$ in improving video-language understanding and reasoning in long-form videos.

## D. Implementation Details

## D.1. Implementation of Training-free $T^{*}$

Question Grounding: For Question Grounding, we primarily use the LLaVA-OneVision 7B model, applying it to 8 uniformly sampled frames. The prompt adheres to the official release guidelines, and the specific template used is listed in Table 12.

Iterative Temporal Search: The default configuration for the image grid size is $b = 8 \times 8$ . We set the return threshold $\theta$ at 0.6 for object-based and training-based scoring functions as trade-off in Figure 6. For the attention-based method, we typically use the sum of the attention scores from the target object in the last layer of each frame. This approach was chosen because using smaller models or shallower layers resulted in performance below the baseline. Additionally, the process terminates after three iterations to manage the high computational costs associated with using the 72B model.

Downstream Question Answering: For downstream task evaluations, we experiment with the most prominent state-of-the-art (SOTA) models, both open- and closed-source, namely GPT4o and LLaVA-OneVision 72B. For GPT4o, we use the official API. For LLaVA, we employ the official code. The prompt template for this testing is listed in Table 13.

## D.2. Implementation of Trainable $T^{*}$

In our framework, both object-based and attention-based $T^{*}$ methods score each cell within the image grid and guide zooming based on straightforward rules. The training-based $T^{*}$ approach, however, renders this iterative search process learnable.

To learn the search policy, we employ a reinforcement learning approach. Its action space, reward function, and loss function are described as follows:

Action Space To implement trainable scoring, we replace YOLO's detection header with a single-layer Multilayer Perceptron (MLP). This MLP maps high-level detection features into a score, indicating the likelihood that a specific area within a frame contains the visual context necessary to answer the question. For an image grid with $b = n \times n$ cells, each cell is assigned a predicted score, represented as

<table><tr><td colspan="6">LongVideoBench</td></tr><tr><td rowspan="2">Model and Size</td><td rowspan="2">#Frame</td><td colspan="4">Video Length</td></tr><tr><td>XLong15-60min</td><td>Long2-10min</td><td>Medium15-60s</td><td>Short8-15s</td></tr><tr><td>GPT4o</td><td>8</td><td>47.1</td><td>49.4</td><td>67.3</td><td>69.7</td></tr><tr><td>GPT4o + T*</td><td>8</td><td> $51.6 \pm 1.4$ </td><td> $51.7 \pm 1.7$ </td><td> $72.9 \pm 1.2$ </td><td> $70.2 \pm 0.2$ </td></tr><tr><td>LLaVA-OneVision-72B</td><td>8</td><td>53.7</td><td>57.4</td><td>74.1</td><td>73.0</td></tr><tr><td>LLaVA-OneVision-72B + T*</td><td>8</td><td> $55.3 \pm 1.3$ </td><td> $63.5 \pm 1.2$ </td><td> $76.6 \pm 1.3$ </td><td> $73.7 \pm 0.2$ </td></tr><tr><td>GPT4o</td><td>32</td><td>50.5</td><td>57.3</td><td>73.5</td><td>71.4</td></tr><tr><td>GPT4o + T*</td><td>32</td><td> $53.3 \pm 1.2$ </td><td> $59.2 \pm 1.2$ </td><td> $74.3 \pm 0.0$ </td><td> $71.4 \pm 0.0$ </td></tr><tr><td>LLaVA-OneVision-72B</td><td>32</td><td>56.5</td><td>61.6</td><td>77.4</td><td>74.3</td></tr><tr><td>LLaVA-OneVision-72B + T*</td><td>32</td><td> $62.6 \pm 1.2$ </td><td> $63.9 \pm 1.2$ </td><td> $79.3 \pm 0.0$ </td><td> $74.6 \pm 0.0$ </td></tr></table>

Table 10. Detailed downstream task evaluation results for $T^{*}$ as an additional frame selection module for VLMs on LongVideoBench. The metric is QA accuracy (\%). We run $T^{*}$ two times and report the average accuracy and standard deviation ( $\pm$ ).

$C \in R^{n \times n}$ , which serves as the action space:

$$
\mathcal {C}, \mathcal {B} \leftarrow \operatorname{ScoreFunction} (G, \mathcal {T}) = \operatorname{MLP} (\operatorname{YOLO} (G, \mathcal {T})).\tag{14}
$$

Reward Function To evaluate the quality of selected frames, we define a reward function based on their effectiveness in answering the question. Using the predicted scores $C \in R^{n \times n}$ , we select K frames and pass them to a VLM for question answering. The reward is calculated as the difference in accuracy between selected frames and a uniform baseline:

$$
\text { reward } = \operatorname{VLM} (K _ {\text { selected }}, Q) - \operatorname{VLM} (K _ {\text { uniform }}, Q),\tag{15}
$$

where $VLM(K_{\text{uniform}}, Q)$ represents the baseline accuracy using uniform sampled frames, and $VLM(K_{\text{selected}}, Q)$ represents the accuracy using frames sampled based on the predicted relevance scores C.

Loss Function To optimize the trainable scoring mechanism, we employ a reinforcement learning-inspired approach using Monte Carlo estimation. We sample K frames M times based on the predicted scores C. These sampled frames are passed into a Visual Language Model (e.g., llava-OneVision-7B) to answer the question. The average accuracy across these attempts is used as the reward signal. The loss function for training is defined as:

$$
\text { loss } = \sum_ {i = 1} ^ {M} \left(\operatorname{reward} _ {i} \times \operatorname{CrossEntropy} \left(\mathcal {C}, \mathcal {C} _ {\mathrm{i}}\right)\right),\tag{16}
$$

where $C_{i}$ represents binary labels for the i-th Monte Carlo sample, with selected cells for K as 1 and others as 0, and reward $_{i}$ is the reward for the i-th sample, according to Eqn. 15.

This formulation ensures that the model is reinforced to predict scores C aligning with the sampling labels $C_{i}$ when the reward is positive. Conversely, when the reward is negative, the model adjusts its predictions to reduce the similarity between C and $C_{i}$ , penalizing incorrect sampling patterns.

Training and Inference The search policy is trained on existing short videos and tested on unseen long videos. During the inference phase, $T^{*}$ uses the output of the trained YOLO model as a heuristic score. All training and inference operations are carried out on a cluster of 8\*H800 Nvidia GPUs.

We observed that models trained on the NExT-QA dataset can also effectively identify better frames for long video tasks, such as those in LongVideoBench. This suggests that unifying video representation as an $n \times n$ grid—whether for short or long videos—enables a consistent approach. Furthermore, identifying better frames should be considered a foundational task, facilitating cross-dataset generalization.

## D.3. Implementation of the baseline VideoAgent

VideoAgent [68], the state-of-the-art temporal search baseline, leverages LLM-based video keyframe selection to optimize VLM input. It generates captions to describe video content and incrementally aggregates relevant information for question answering. We adapt the original public code to make it runnable for long video haystack setting and benchmark. While the original VideoAgent implementation uses BLIP-Large [30] for caption generation, which is significantly larger than our YOLO-based approach [8] (110M parameters), we adapted the implementation to use CLIP-1B [51] for fair comparison. Specifically, we employed clip-vit-large-patch14 and blip-image-captioning-large\* for our experiments.

## D.4. Video QA Implementation

For downstream video question answering experiments, we uniformly use LLaVA-OneVision 72B [28] as our QA model. This open-source VLM excels in processing multimodal inputs, integrating text, image, and video analysis. We selected this model for its ability to handle arbitrary video frames and its demonstrated superior performance across diverse VQA benchmarks.

## D.5. Implementation of Different Search Strategies

The core of $T^{*}$ leverages a well-trained open-world YOLO model for rapid object verification based on question questions. We evaluate $T^{*}$ 's effectiveness through three distinct search strategies:

\- Retrieval-based Search: Utilizes the YOLO model [8] to exhaustively scan and rank video frames based on target object detection confidence. The top 8 frames (by default) are selected as final outputs.

\- Zooming In Search: Implements a hierarchical approach starting with an $N \times N$ image grid matrix at low fps and resolution. The search progressively refines both fps and resolution in promising segments identified through object detection and visual cues, ultimately returning 8 frames.

\- Trainable Search: Adapts frame processing dynamically through YOLO model fine-tuning. Beginning with uniform sampling on an $N \times N$ image grid, it predicts correlation coefficients to guide subsequent grid sampling distributions. This process iterates three times by default, maintaining an 8-frame output. The model is trained on NExT-QA dataset and evaluated across multiple datasets.

## E. Data Annotation Details

To curate data for our benchmark, we repurpose established long-video understanding datasets that focused on question answering. To represent different visual scenes, we cover both egocentric and allocentric views $[18, 72]$ , resulting in two diverse subsets HAYSTACK-EGO4D and HAYSTACK-LVBENCH. This approach not only allows direct comparison with past results but also saves time and resources for extensive data curation. We ask crowd-source annotators to identify keyframes and answers for HAYSTACK-EGO4D, while directly borrowing the keyframes and answers annotated from LONGVIDEOBENCH.

## E.1. HAYSTACK-LVBENCH

To curate data for HAYSTACK-LVBENCH, we utilize the frame positions from LONGVIDEOBENCH [72] as ground-truth human-recommended frame indices. This decision is based on LONGVIDEOBENCH's annotation process, where annotators were required to propose questions based on given frame positions. Since LONGVIDEOBENCH only retained frame position records in the validation set, we exclusively constructed HAYSTACK-LVBENCH using data from the validation set. Furthermore, considering our focus on long-video understanding, we only included cases from the 3600-second duration group. To ensure broader applicability, we also excluded cases that referenced subtitles in their questions. As a result, we obtained a final set of 114 videos and 342 question pairs, none of our selected cases relied on text subtitles. You can use our script 'Longvideobench2LVHaystackFormat.py' to obtain HAYSTACK-LVBENCH and check more detailed statistics.

## E.2. HAYSTACK-EGO4D

To create HAYSTACK-EGO4D, we conducted data annotation on a dataset comprising 1,324 video clips, which were extracted from the original 988 videos containing a total of 15,092 questions. The video clips were pre-segmented by the Ego4D dataset to ensure that each clip contained sufficient context for answering the associated questions. This segmentation also simplified the annotation process, as shorter videos allowed annotators to better comprehend the content and efficiently identify keyframes.

The detailed instructions and interface (see Figure 9) provided to the annotators are described in the next section, Data Annotation Interface. Annotators were instructed to watch each video clip and answer a predefined set of questions. For every question, they were required to identify and mark several keyframes within the video that were relevant to their answers. Subsequently, they answered the questions based on these selected frames.

To assist annotators, we provided a recommended time interval to help them quickly identify relevant frames. However, we also instructed them to watch the entire video before answering the questions, as the recommended intervals identified by the Ego4D dataset may not always be accurate. Watching the full video is crucial for ensuring logical correctness in keyframe identification. For example, some questions involve events such as "What is the second time that somebody does something?", requiring the annotator to identify both the first occurrence and the second occurrence to answer accurately.

In cases where a video did not provide sufficient clues to answer certain questions (potentially due to mistakes in the original dataset), annotators were instructed to respond with "Not able to answer the question" and provide corresponding reasons (e.g., "The object does not occur in this video").

Since the annotators were not native English speakers, we utilized the googletrans package to translate the original questions and the interface into their native language (Chinese). Similarly, their answers were translated back into English for consistency.

To ensure the quality of the annotations, we randomly sampled 100 question-answer pairs from the annotated dataset. Only 2 obvious mistakes were identified in the

Current video is the 7th one, of 328 videos  
Current question is the 3rd one, of 16 questions

Question: A woman in a pink fur coat over a white slip dress, hair in a bun, opens a kitchen cabinet—what's the first item she takes out?

Jump to the specified video and question:

## Annotation interface

![](images/11.jpg)  
Figure 9. Annotation Interface for Videos. This interface allows annotators to answer questions based on video clips by keyframe annotations. Annotators can navigate to specific videos and questions using the provided controls (Video / Question ID). The current question is displayed with the recommended time range identified by the Ego4D dataset. Annotators can select key video frames and delete or modify annotations. A text box is available for entering answers based on observed video content.

![](images/12.jpg)  
Figure 10. The visualization of frame selection results demonstrates the effectiveness of our approach compared to baseline methods. Our method consistently identifies more relevant and temporally diverse keyframes, capturing important frames that directly address the question. In contrast to baseline approaches which may select redundant or less informative frames, our strategy achieves better coverage of key events while maintaining temporal coherence across the video sequence.

sample, indicating a decent overall annotation quality. Consequently, we retained this annotation set for further analysis.

## F. Data Annotation Interface

Our data annotation interface facilitates annotators to provide precise answers to questions based on video clips. Key features include:

\- Video Navigation: Annotators can jump to a specific video and question using the provided controls (e.g., Video ID and Question Number).

\- Question Display: The current question is displayed prominently, along with the recommended time range for viewing relevant keyframes in the video.

• Frame Selection: Annotators can select specific video frames for reference and delete or adjust their selection as needed to support their answer.

\- Answer Input: A dedicated text box allows annotators to provide their responses based on the observed content in the selected video frames.

\- Navigation Controls: Quick navigation buttons enable moving between videos or questions efficiently.

This tool ensures accurate, contextual, and streamlined annotations for video content analysis tasks.

## G. Qualitative Analysis

Figure 11 compares uniform sampling with T\* sampling for long-format video understanding. The task involves identifying a "metal cylinder" in an hour-long video. Uniform sampling, which selects 8 frames randomly, misses key frames containing the metal cylinder.

In contrast, T\* sampling focuses on semantically relevant frames, successfully capturing those featuring the metal cylinder. This highlights T\* sampling's ability to prioritize critical visual information

## H. Prompt Design

In this section, we include the prompts designed for environment representation, focusing on question grounding and question answering tasks.

## H.1. Prompt for Question Grounding

The following is the prompt used by our system for question grounding:

```txt
Prompt Template for Question Grounding
<system prompt>
Here is a video:
<image>
<image>
<image>
...
Here is a question about the video:
Question: <Question>
Options: <Options>
When answering this question about the video:
1. What key objects to locate the answer?
- List potential key objects (short sentences, separated by commas).
2. What cue objects might be near the key objects and might appear in the scenes?
- List potential cue objects (short sentences, separated by commas).
Please provide your answer in two lines, directly listing the key and cue objects, separated by commas.
```

Figure 12. The template of a question grounding prompt $T^{*}$ . <system prompt> is the default system instruction from LLaVA and the <image> are PIL.Image objects for each frame and other text elements are strings.

This prompt is designed to generate a representation of the environment that facilitates the grounding of queries in a structured, object-centric manner.

## H.2. Prompt for Question Answering

The following prompt is used to answer questions based on the embodied environment representation. This design is adapted from LLaVA:

![](images/13.jpg)  
Figure 13. The template of a question answering prompt.

## H.3. Prompt for Distractor Generation

```txt
Prompt Template for Distractor Options

<system prompt>
You are an expert in creating challenging multiple-choice questions.
For the question: <question> with the correct answer
    <answer> generate 4 plausible but incorrect
    distractors that are closely related to the
    correct answer in context, category, or
    characteristics, making the question more
    challenging.
Ensure that the distractors could reasonably seem
    correct to someone who is unsure of the answer.
The output format should be:
"1. " "<Distractor 1>", 
"2. " "<Distractor 2>", 
"3. " "<Distractor 3>", 
"4. " "<Distractor 4>".
```

## Broad Impact

The $T^{*}$ framework provides an efficient keyframe extraction solution compatible with any model or task, with applications in video summarization, healthcare training, entertainment indexing, and real-time surveillance. Its computational efficiency reduces energy consumption, aligning with sustainability goals. Additionally, the LV-HAYSTACK bench-

Question: Where was the metal cylinder before I picked it up?
A. On the rubber mat to my right.
B. On the floor to my left.
C. On the metal table in front of me.
D. On the wooden shelf above me.
E. Next to the rubber mat behind me.

Uniform Sampling  
![](images/14.jpg)  
Figure 11. Comparison of uniform sampling and T\* sampling for long-format video understanding. In this example, the task involves identifying a “metal cylinder” in an hour-long video. Uniform sampling fails to include relevant frames, as it randomly selects 8 frames across the video. In contrast, T\* sampling dynamically selects frames containing the metal cylinder, providing the necessary visual context for effective understanding.

mark advances standardized evaluation practices, encouraging innovation in long-form video understanding.

Our proposed dataset is also applicable to foundation models that process entire videos. With our LV-HAYSTACK dataset which consists of both training and test sets, we aim to show that keyframe supervision can act as a guiding mechanism, enabling models to first identify the most relevant keyframes from video, then use them to produce a contextually grounded answer. This approach can be more structured, efficient, and effective than directly predicting an answer from a long-form video.