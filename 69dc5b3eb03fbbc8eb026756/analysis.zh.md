# 1. 论文基本信息

## 1.1. 标题
**VideoScore2: Think before You Score in Generative Video Evaluation**

## 1.2. 作者
Xuan He, Dongfu Jiang, Ping Nie, Minghao Liu, 等。
作者来自多个机构，包括伊利滑伊大学香槟分校 (University of Illinois Urbana-Champaign)、滑铁卢大学 (University of Waterloo)、多伦多大学 (University of Toronto)、浙江大学 等。

## 1.3. 发表期刊/会议
arXiv 预印本。截至当前时间（2026年），该论文尚未显示正式发表于特定会议或期刊，通常此类工作会投递给计算机视觉或人工智能领域的顶级会议（如 CVPR, ICCV, Neurugs, ICLR 等）。

## 1.4. 发表年份
2025年 (发布于 arXiv: 2509.22799)

## 1.5. 摘要
随着文本生成视频 (Text-to-Video, T2V) 技术的进步，生成的内容越来越逼真和多样化，但评估这些视频仍然是一个根本性的挑战。现有的评估器和奖励模型通常只输出单一的不透明分数，缺乏可解释性或仅提供粗粒度的分析，无法捕捉视频质量评估的多面性（如视觉质量、语义对齐和物理一致性）。本文提出了 **VideoScore2**，这是一个多维度、可解释且与人类对齐的框架。VideoScore2 明确评估视觉质量、文本对齐度以及物理/常识一致性，并生成详细的思维链 推理过程。该模型在一个名为 **VideoFeedback2** 的大规模数据集上训练，包含 27,168 个人类标注的视频，涵盖三个维度的分数和推理轨迹。训练采用了两阶段流水线：监督微调 (Supervised Fine-Tuning, SFT) 后接使用群组相对策略优化 (Group Relative Policy Optimization, GRPO) 的强化学习，以增强分析的鲁棒性。广泛的实验表明，VideoScore2 在域内基准测试 VideoScore-Bench-v2 上实现了 44.35 的准确率，在四个域外基准测试上平均达到 50.37 的性能，同时提供了可解释的评估，有效地弥合了评估与可控生成之间的差距。

## 1.6. 原文链接
https://arxiv.org/abs/2509.22799 (PDF: https://arxiv.org/pdf/2509.22799v1)

# 2. 整体概括

## 2.1. 研究背景与动机
**核心问题：**
文本生成视频 (T2V) 模型发展迅速，能够生成高质量的视频，但如何全面、准确地评估这些视频的质量成为一个瓶颈。视频评估涉及多个维度，包括视觉保真度、对文本提示词的语义遵循程度以及物理常识的合理性。现有的评估方法（如 VideoScore, VideoReward 等）主要存在以下局限性：
1.  **不透明性：** 往往只输出一个单一的标量分数，无法解释为什么给出这个分数。
2.  **缺乏细粒度分析：** 虽然有些模型支持多维度打分，但缺乏对每个维度的详细分析。
3.  **泛化能力差：** 大多数现有模型仅通过监督微调 (SFT) 训练，在域外 (Out-of-Distribution, OOD) 数据上的表现不佳。

**切入点与创新思路：**
本文提出 "Think before You Score"（评分前先思考）的理念，即模型在给出分数之前，先生成一段类似人类思考过程的详细推理文本。这不仅提高了评估的可解释性，还通过引入强化学习 (RL) 进一步提升了模型在复杂场景下的鲁棒性和泛化能力。

## 2.2. 核心贡献/主要发现
1.  **VideoScore2 框架：** 提出了一个多维度、可解释的生成视频评估框架，能够输出视觉质量、文本对齐度、物理/常识一致性三个维度的分数以及对应的详细推理文本。
2.  **VideoFeedback2 数据集：** 构建并发布了一个包含 27,168 个视频的大规模数据集，涵盖了从早期模型到最先进 (SOTA) 模型生成的视频，并包含人类标注的分数和通过 LLM 扩展的推理轨迹。
3.  **两阶段训练策略：** 采用了 SFT（冷启动）+ GRPO（强化学习）的训练范式。实验证明，这种组合优于单纯的 SFT 或单纯的 RL，特别是在泛化能力上表现优异。
4.  **卓越的评估性能：** 在多个基准测试（包括域内和域外）上，VideoScore2 的性能超越了现有的强基线模型（如 GPT-5, Claude-4, VideoReward 等），并且能够作为奖励模型用于 Best-of-N (BoN) 采样以提升生成质量。

# 3. 预备知识与相关工作

## 3.1. 基础概念
为了理解本文，读者需要熟悉以下核心概念：

*   <strong>文本生成视频 (Text-to-Video, T2V)：</strong> 指根据文本描述生成对应视频内容的技术。主流模型包括 Sora, Kling, CogVideoX 等。
*   <strong>奖励模型 (Reward Model)：</strong> 在强化学习或模型优化中，用于评估生成输出质量的模型。它通常输出一个分数，分数越高表示质量越好。
*   <strong>监督微调 (Supervised Fine-Tuning, SFT)：</strong> 在特定标注数据集上进一步训练预训练模型的过程，使其适应特定任务。
*   <strong>强化学习 (Reinforcement Learning, RL)：</strong> 一种机器学习范式，智能体 通过与环境交互，根据奖励信号 学习最优策略。
*   <strong>思维链 (Chain-of-Thought, CoT)：</strong> 一种提示技术，要求模型在给出最终答案之前，先生成一系列中间推理步骤，这有助于提高复杂任务的准确性和可解释性。
*   <strong>群组相对策略优化 (Group Relative Policy Optimization, GRPO)：</strong> 一种强化学习算法，它是 PPO (Proximal Policy Optimization) 的变体，通过比较一组生成样本来计算优势函数，无需显式的价值模型，常用于大语言模型的数学推理等任务。
*   <strong>Best-of-N (BoN) 采样：</strong> 一种生成策略，模型生成 N 个候选结果，然后选择其中奖励分数最高的一个作为最终输出。

## 3.2. 前人工作
*   **文本生成视频生成：** 早期工作如 ModelScope, VideoCrafter2 奠定了基础，近期工作如 Sora, CogVideoX, Kling-1.6 等在长视频生成和物理模拟上取得了突破。
*   **视觉奖励建模：**
    *   早期方法如 Dover, ImageReward 提供单一标量分数。
    *   近期方法如 VideoReward, UnifiedReward 引入了多维度评分，但通常缺乏解释性文本。
    *   VideoScore (本文的前作) 提出了多维度评估，但缺乏推理过程且泛化能力有限。
*   **视频理解与推理：** Video-LLaMA, Video-LLaVA 等工作将大语言模型与视频对齐，用于问答和推理，为本文的评估模型提供了主干网络 基础。

## 3.3. 技术演进
视频评估技术正从单一的、黑盒式的评分向多维度、可解释、可泛化的方向发展。本文的工作处于这一演进的前沿，结合了多维度评估、CoT 推理和强化学习对齐技术。

## 3.4. 差异化分析
与现有工作相比，VideoScore2 的核心区别在于：
1.  **可解释性：** 不同于 VideoReward 等仅输出数字，VideoScore2 输出详细的 CoT 分析。
2.  **训练范式：** 不同于仅使用 SFT 的模型，VideoScore2 引入了 GRPO 强化学习，显著提升了 OOD 性能。
3.  **数据规模与质量：** VideoFeedback2 数据集涵盖了更广泛的模型质量和更精细的标注（包含推理文本）。

# 4. 方法论

## 4.1. 方法原理
VideoScore2 的核心思想是模拟人类评估视频的过程：先观察视频内容，结合文本提示词进行多方面的分析（视觉质量、文本对齐、物理常识），然后基于分析结果给出具体的分数。为了实现这一过程，作者构建了一个包含推理文本的高质量数据集，并采用 SFT 教会模型基本的格式和推理能力，再利用 RL 进一步优化其评分的准确性和鲁棒性。

## 4.2. 核心方法详解

### 4.2.1. 数据集构建 (VideoFeedback2)
数据集的构建分为三个主要步骤：
1.  **提示词收集：** 来源包括现有数据集（VidProM, Koala-36M）和手动收集（针对多动作、OCR 文本、相机运动等难点场景）。通过规则过滤和 LLM 语义过滤确保提示词质量。
2.  **视频生成：** 使用 20 多个 T2V 模型（从早期的 ModelScope 到最新的 Kling-1.6）生成视频。模型被分为 4 个质量层级，每个提示词随机采样 10 个模型生成视频，确保质量梯度的平衡。
3.  **标注与处理：**
    *   **人类标注：** 15 名标注员对视频在三个维度（视觉质量、文本对齐、物理一致性）进行 1-5 分打分，并给出简短评论。
    *   **推理扩展：** 使用 Claude-4-Sonnet (启用 thinking 模式) 将简短评论扩展为详细的 CoT 推理。
    *   **分数对齐：** 如果 LLM 推导出的分数与人类标注分数差异过大，则进行重新评分或平均处理，确保推理与分数的一致性。

        下图展示了 VideoScore2 的整体框架，包括数据集策划、视频生成与评分的步骤：

        ![Figure 1: Overview of VIDEOScoRE2. We curate data from five different prompt sources and 22 T2V models with human annotated scores and rationale, which is further used for 2-stage training](images/1.jpg)
        *该图像是示意图，展示了VideoScore2框架的数据集策划过程、视频生成与评分的步骤，以及案例研究的结果。该框架通过人类注释的分数和推理来评估视频质量，并使用强化学习增强分析能力。*

### 4.2.2. 模型训练
VideoScore2 基于 Qwen2.5-VL-7B-Instruct 模型，采用两阶段训练策略。

<strong>阶段一：监督微调 (SFT)</strong>
这是冷启动阶段。目的是让模型学会遵循特定的输出格式（即先输出推理，再输出 JSON 格式的分数），并掌握基本的评估任务。训练数据采用 QA 格式，Query 包含任务指令和视频帧，Answer 包含推理和分数。

<strong>阶段二：强化学习 (RL)</strong>
在 SFT 的基础上，使用 GRPO (Group Relative Policy Optimization) 进行进一步训练，以增强分析的鲁棒性和与人类偏好的对齐。

在此阶段，模型生成多个候选答案，并根据奖励函数 计算奖励。奖励函数的设计是关键，包含两部分：

1.  <strong>准确度奖励 ($R_{acc}$)：</strong>
    该奖励衡量模型预测的分数与真实标注数据 的匹配程度。设计原则是：只有当所有维度的预测都在真实值的 $\pm 1$ 范围内时，才给予非零奖励。在 5 分制下，偏差 1 分是可以接受的边际误差，而偏差 2 分及以上则意味着严重误判。

    原文中的准确度奖励公式如下：

    $$
    R _ { \mathrm { a c c } } = \left\{ \begin{array} { l l } { 1 . 0 } & { \mathrm { i f ~ a l l ~ t h r e e ~ d i m e n s i o n s ~ m a t c h ~ e x a c t l } } \\ { 0 . 7 } & { \mathrm { i f ~ t w o ~ m a t c h ~ a n d ~ o n e ~ d i f f e r s ~ b y ~ 1 } , } \\ { 0 . 4 } & { \mathrm { i f ~ o n e ~ m a t c h e s ~ a n d ~ t w o ~ d i f f e r ~ b y ~ 1 } , } \\ { 0 . 1 } & { \mathrm { i f ~ a l l ~ t h r e e ~ d i f f e r ~ b y ~ 1 } , } \\ { 0 } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
    $$

    *   **符号解释：**
        *   $R_{acc}$：准确度奖励值。
        *   "all three dimensions match exactly"：如果三个维度（视觉质量、文本对齐、物理一致性）的预测分数与真实分数完全相等，奖励为 1.0。
        *   "two match and one differs by 1"：如果有两个维度完全匹配，剩下一个维度的预测与真实值相差 1 分，奖励为 0.7。
        *   "one matches and two differ by 1"：如果有一个维度完全匹配，剩下两个维度的预测与真实值相差 1 分，奖励为 0.4。
        *   "all three differ by 1"：如果三个维度的预测与真实值都相差 1 分，奖励为 0.1。
        *   "otherwise"：其他情况（即存在任意维度偏差大于等于 2 分），奖励为 0。

2.  <strong>格式奖励 ($R_{fmt}$)：</strong>
    为了确保模型输出包含推理标签（如 $<think>$）和分数，设置格式奖励。如果响应包含 $<think>$ 标签和推理内容，则 $R_{fmt} = 1$，否则为 0。

3.  <strong>最终奖励 ($R$)：</strong>
    最终奖励是准确度奖励和格式奖励的加权和：
    $R = R_{acc} + \lambda R_{fmt}$
    其中 $\lambda$ 是权重系数。在从 SFT checkpoint 开始 RL 时，由于模型已学会格式，通常设 $\lambda = 0$；若从基础模型直接开始 RL，则设 $\lambda = 0.3$ 以鼓励格式正确。

### 4.2.3. 推理与分数生成
在推理阶段，模型输出自由文本形式的推理和最终分数。为了获得更平滑且保留可解释性的分数，模型将离散的预测分数 $\{1, 2, 3, 4, 5\}$ 转换为软浮点分数。

原文中的转换公式如下：

$$
\tilde { y } = \arg \operatorname* { m a x } _ { s } p ( s ) \times \frac { p ( s ) } { \sum _ { j = 1 } ^ { 5 } p ( j ) } .
$$

*   **符号解释：**
    *   $\tilde{y}$：最终输出的软浮点分数。
    *   $s$：离散分数的候选值（1 到 5）。
    *   `p(s)`：模型预测当前分数为 $s$ 的概率。
    *   $\arg \max_{s} p(s)$：众数分数，即模型认为最可能的那个离散分数。
    *   `\frac{p(s)}{\sum_{j=1}^{5} p(j)}`：归一化的概率值。
    *   该公式的含义是：取最可能的离散分数作为基准，乘以其归一化概率。这样可以在 `[1, 5]` 范围内产生更平滑的分数，同时保留了分数的主要指向性。

# 5. 实验设置

## 5.1. 数据集
*   **VideoFeedback2：** 训练集包含 27,168 个视频样本。这些视频由 20 多个 T2V 模型生成，涵盖 4 个质量层级。提示词来源分布如下图所示：

    ![Figure 2: Prompt source proportion.](images/2.jpg)
    *该图像是一个饼图，展示了不同提示源的比例。各部分分别为 VidProM（54.77%）、Koala（21.19%）、多动作（10.07%）、相机运动（9.65%）、OCR（4.33%）。*

*   **VideoScore-Bench-v2：** 从 VideoFeedback2 中划分出的 500 个视频样本，作为域内测试集。
*   **域外基准测试：**
    *   **VideoGenReward-Bench：** 包含 4,691 个视频，25,234 对视频对，用于成对偏好评估。
    *   **T2VQA-DB：** 包含 2,000 个视频，用于偏好评估。
    *   **MJ-Bench-Video：** 包含 2,170 个视频，用于点分评估。
    *   **VideoPhy2-test：** 包含 3,396 个视频，专注于语义遵循和物理一致性。

## 5.2. 评估指标
论文中使用了以下主要指标：

1.  **准确度：**
    *   **概念定义：** 模型预测的分数（四舍五入为整数）与人类标注分数完全匹配的比例。
    *   **数学公式：**
        $$ \text{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\text{round}(\hat{y}_i) = y_i) $$
    *   **符号解释：** $N$ 是样本总数，$\hat{y}_i$ 是模型预测分数，$y_i$ 是真实分数，$\mathbb{I}$ 是指示函数，条件为真时为 1 否则为 0。

2.  **宽松准确度：**
    *   **概念定义：** 模型预测分数与真实分数相差不超过 1 分的比例。这允许一定的边际误差，更符合人类评估的主观性。
    *   **数学公式：**
        $$ \text{Relaxed Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(|\text{round}(\hat{y}_i) - y_i| \leq 1) $$
    *   **符号解释：** 符号含义同上，$| \cdot |$ 表示绝对值。

3.  <strong>皮尔逊线性相关系数 (Pearson Linear Correlation Coefficient, PLCC)：</strong>
    *   **概念定义：** 衡量模型预测分数与人类真实分数之间的线性相关程度，取值范围 [-1, 1]，越接近 1 表示正相关越强。
    *   **数学公式：**
        $$ \text{PLCC} = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{N} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{N} (y_i - \bar{y})^2}} $$
    *   **符号解释：** $x_i$ 和 $y_i$ 分别为预测分数和真实分数，$\bar{x}$ 和 $\bar{y}$ 分别为它们的均值。

## 5.3. 对比基线
论文将 VideoScore2 与以下基线模型进行了比较：
*   **提示式多模态大语言模型：** 包括 GPT-5, Claude-4-Sonnet, Gemini-2.5-Pro, Qwen2.5-VL-72B 等。这些是通用的强模型，通过 Prompt 直接进行评分。
*   **图像奖励/评分模型：** ImageReward, DeQA-Score, Q-Insight。这些模型主要针对图像，通过采样视频帧进行评估。
*   **视频奖励/评分模型：** VideoScore, VideoReward, UnifiedReward, VisionReward, VideoPhy2 等。这些是专门针对视频的评估模型。

# 6. 实验结果与分析

## 6.1. 核心结果分析
实验结果表明，VideoScore2 在绝大多数基准测试中均取得了优异的性能。

**域内性能：**
在 VideoScore-Bench-v2 上，VideoScore2 在准确度、宽松准确度和 PLCC 指标上均显著优于之前的 SOTA 模型。特别是在 PLCC 上，平均达到了 60.37，显示出其预测分数与人类评分具有高度的一致性。

**域外性能：**
在四个域外基准测试（VideoGenReward-Bench, T2VQA-DB, MJ-Bench-Video, VideoPhy2-test）上，VideoScore2 的平均性能达到了 50.37，优于所有对比基线。这证明了其强大的泛化能力，主要归功于强化学习训练阶段。

**可解释性与应用：**
VideoScore2 不仅分数准确，其生成的 CoT 推理也为评估提供了透明度。此外，作为奖励模型用于 Best-of-N 采样时，它能有效引导生成模型选择质量更高的视频，在 VBench 测试中提升了各项指标。

## 6.2. 数据呈现 (表格)

以下是原文 Table 5 的结果，展示了在 VideoScore-Bench-v2 上的详细表现：

<table>
<thead>
<tr>
<th rowspan="2">VideoScore-Bench-v2</th>
<th colspan="4">Accuracy</th>
<th colspan="4">Relaxed Accuracy</th>
<th colspan="4">PLCC</th>
</tr>
<tr>
<th>Visual</th>
<th>Align</th>
<th>Phy</th>
<th>Avg</th>
<th>Visual</th>
<th>Align</th>
<th>Phy</th>
<th>Avg</th>
<th>Visual</th>
<th>Align</th>
<th>Phy</th>
<th>Avg</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="12"><strong>Prompting MLLM</strong></td>
</tr>
<tr>
<td>Claude-Sonnet-4</td>
<td>33.07</td>
<td>29.86</td>
<td>23.85</td>
<td>28.93</td>
<td>76.35</td>
<td>76.95</td>
<td>61.92</td>
<td>71.74</td>
<td>20.17</td>
<td>30.64</td>
<td>18.01</td>
<td>22.94</td>
</tr>
<tr>
<td>Gemini-2.5-Pro</td>
<td>29.92</td>
<td>29.72</td>
<td>24.07</td>
<td>27.90</td>
<td>71.49</td>
<td>70.88</td>
<td>61.45</td>
<td>67.94</td>
<td>26.71</td>
<td>32.96</td>
<td>19.75</td>
<td>26.47</td>
</tr>
<tr>
<td>GPT-5</td>
<td>30.72</td>
<td>27.91</td>
<td>20.08</td>
<td>26.24</td>
<td>73.90</td>
<td>72.29</td>
<td>60.84</td>
<td>69.01</td>
<td>13.38</td>
<td>23.34</td>
<td>17.24</td>
<td>17.99</td>
</tr>
<tr>
<td>GLM-4.1v-9B</td>
<td>33.27</td>
<td>31.46</td>
<td>21.42</td>
<td>28.72</td>
<td>80.76</td>
<td>77.15</td>
<td>61.22</td>
<td>73.04</td>
<td>28.03</td>
<td>16.80</td>
<td>10.18</td>
<td>18.34</td>
</tr>
<tr>
<td colspan="12"><strong>Reward/Scoring Models for Image</strong></td>
</tr>
<tr>
<td>ImageReward</td>
<td>29.06</td>
<td>28.06</td>
<td>27.26</td>
<td>28.13</td>
<td>65.13</td>
<td>68.94</td>
<td>61.72</td>
<td>65.26</td>
<td>28.23</td>
<td>40.76</td>
<td>23.26</td>
<td>30.75</td>
</tr>
<tr>
<td>DeQA-Score</td>
<td>36.87</td>
<td>28.66</td>
<td>32.06</td>
<td>32.53</td>
<td>85.37</td>
<td>77.15</td>
<td>80.96</td>
<td>81.16</td>
<td>44.87</td>
<td>23.96</td>
<td>29.73</td>
<td>32.85</td>
</tr>
<tr>
<td>Q-Insight</td>
<td>33.60</td>
<td>30.60</td>
<td>31.00</td>
<td>31.73</td>
<td>81.40</td>
<td>77.40</td>
<td>75.60</td>
<td>78.13</td>
<td>41.05</td>
<td>25.44</td>
<td>27.54</td>
<td>31.34</td>
</tr>
<tr>
<td colspan="12"><strong>Reward/Scoring Models for Video</strong></td>
</tr>
<tr>
<td>VideoScore1.1</td>
<td>41.48</td>
<td>34.87</td>
<td>38.88</td>
<td>38.41</td>
<td>90.98</td>
<td>82.37</td>
<td>86.97</td>
<td>86.77</td>
<td>49.00</td>
<td>30.90</td>
<td>47.00</td>
<td>42.30</td>
</tr>
<tr>
<td>VideoReward</td>
<td>23.45</td>
<td>28.86</td>
<td>-</td>
<td>26.16</td>
<td>60.32</td>
<td>67.74</td>
<td>-</td>
<td>64.03</td>
<td>46.36</td>
<td>48.31</td>
<td>-</td>
<td>47.34</td>
</tr>
<tr>
<td>UnifiedReward</td>
<td>25.20</td>
<td>27.20</td>
<td>22.80</td>
<td>25.07</td>
<td>71.00</td>
<td>64.80</td>
<td>68.00</td>
<td>67.93</td>
<td>58.61</td>
<td>43.91</td>
<td>53.64</td>
<td>52.05</td>
</tr>
<tr>
<td>VisionReward</td>
<td>41.28</td>
<td>33.47</td>
<td>35.07</td>
<td>36.61</td>
<td>87.17</td>
<td>84.37</td>
<td>82.16</td>
<td>84.57</td>
<td>46.85</td>
<td>45.32</td>
<td>38.25</td>
<td>43.47</td>
</tr>
<tr>
<td>Q-Align</td>
<td>28.66</td>
<td>28.06</td>
<td>27.86</td>
<td>28.19</td>
<td>75.55</td>
<td>69.74</td>
<td>68.94</td>
<td>71.41</td>
<td>54.71</td>
<td>34.01</td>
<td>37.78</td>
<td>42.17</td>
</tr>
<tr>
<td>AIGVE-MACS</td>
<td>20.12</td>
<td>12.48</td>
<td>14.09</td>
<td>15.56</td>
<td>62.37</td>
<td>46.48</td>
<td>45.27</td>
<td>51.37</td>
<td>27.30</td>
<td>6.90</td>
<td>13.03</td>
<td>15.74</td>
</tr>
<tr>
<td>VideoPhy2-AutoEval</td>
<td>-</td>
<td>28.46</td>
<td>16.23</td>
<td>22.35</td>
<td>-</td>
<td>73.75</td>
<td>52.31</td>
<td>63.03</td>
<td>-</td>
<td>35.42</td>
<td>25.41</td>
<td>30.42</td>
</tr>
<tr>
<td>Dover</td>
<td>39.08</td>
<td>31.06</td>
<td>31.86</td>
<td>34.00</td>
<td>84.77</td>
<td>74.75</td>
<td>75.92</td>
<td>78.48</td>
<td>50.24</td>
<td>32.83</td>
<td>33.00</td>
<td>38.69</td>
</tr>
<tr>
<td colspan="12"><strong>VIDEOSCORE2</strong></td>
</tr>
<tr>
<td>Ours</td>
<td>50.10</td>
<td>43.88</td>
<td>39.08</td>
<td>44.35</td>
<td>92.99</td>
<td>91.38</td>
<td>87.98</td>
<td>90.78</td>
<td>60.13</td>
<td>62.60</td>
<td>52.73</td>
<td>60.37</td>
</tr>
<tr>
<td>Δ over Best Baseline</td>
<td>+8.62</td>
<td>+9.01</td>
<td>+0.20</td>
<td>+5.94</td>
<td>+2.80</td>
<td>+7.01</td>
<td>+1.01</td>
<td>+4.01</td>
<td>+1.52</td>
<td>+14.29</td>
<td>-0.91</td>
<td>+8.32</td>
</tr>
</tbody>
</table>

以下是原文 Table 6 的结果，展示了在域外基准测试上的表现：

<table>
<thead>
<tr>
<th rowspan="2">OOD Bench</th>
<th rowspan="2">Average</th>
<th colspan="2">OOD Preference Benchmark</th>
<th colspan="2">OOD Point Score Benchmark</th>
</tr>
<tr>
<th>VideoGen-Reward Bench</th>
<th>T2VQA-DB (Preference)</th>
<th>MJ-Bench -Video</th>
<th>VideoPhy2 -test</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="6"><strong>Reward/Scoring Models for Image</strong></td>
</tr>
<tr>
<td>ImageReward</td>
<td>37.40</td>
<td>47.14</td>
<td>43.46</td>
<td>37.51</td>
<td>21.48</td>
</tr>
<tr>
<td>DeQA-Score</td>
<td>40.54</td>
<td>53.88</td>
<td>35.22</td>
<td>44.19</td>
<td>28.85</td>
</tr>
<tr>
<td>Q-Insight</td>
<td>46.05</td>
<td>54.05</td>
<td>46.65</td>
<td>52.58</td>
<td>30.90</td>
</tr>
<tr>
<td colspan="6"><strong>Reward/Scoring Models for Video</strong></td>
</tr>
<tr>
<td>VideoScore-v1.1</td>
<td>38.87</td>
<td>16.79</td>
<td>39.18</td>
<td>71.57</td>
<td>27.95</td>
</tr>
<tr>
<td>VideoReward</td>
<td>44.73</td>
<td>59.69</td>
<td>36.15</td>
<td>51.75</td>
<td>31.33</td>
</tr>
<tr>
<td>UnifiedReward</td>
<td>37.22</td>
<td>53.31</td>
<td>50.39</td>
<td>23.18</td>
<td>22.02</td>
</tr>
<tr>
<td>VisionReward</td>
<td>42.86</td>
<td>54.31</td>
<td>37.64</td>
<td>56.91</td>
<td>22.58</td>
</tr>
<tr>
<td>Q-Align</td>
<td>32.62</td>
<td>42.05</td>
<td>43.24</td>
<td>21.97</td>
<td>23.22</td>
</tr>
<tr>
<td>AIGVE-MACS</td>
<td>30.48</td>
<td>37.09</td>
<td>36.91</td>
<td>31.00</td>
<td>16.93</td>
</tr>
<tr>
<td>VideoPhy2</td>
<td>29.13</td>
<td>30.75</td>
<td>24.12</td>
<td>24.00</td>
<td>37.64</td>
</tr>
<tr>
<td>Dover</td>
<td>42.70</td>
<td>54.27</td>
<td>44.62</td>
<td>43.69</td>
<td>28.21</td>
</tr>
<tr>
<td colspan="6"><strong>VIDEOSCORE2</strong></td>
</tr>
<tr>
<td>Ours</td>

      < <td>50.37</td>
      <td>51.53</td>
      <td>50.60</td>
      <td>65.77</td>
      <td>33.58</td>
    </tr>
  </tbody>
</table>

## 6.3. 消融实验/参数分析
论文进行了详细的消融实验，结果总结在 Table 7 中：

<table>
<thead>
<tr>
<th rowspan="2">Ablations</th>
<th>In-Domain</th>
<th colspan="2">OOD Preference Benchmark</th>
<th colspan="2">OOD Point Score Benchmark</th>
</tr>
<tr>
<th>VideoScore-Bench-v2</th>
<th>VideoGen-Reward-Bench</th>
<th>T2VQA-DB (Preference)</th>
<th>MJ-Bench -Video</th>
<th>VideoPhy2 -test</th>
</tr>
</thead>
<tbody>
<tr>
<td>RL w/o SFT</td>
<td>36.70</td>
<td>54.53</td>
<td>54.54</td>
<td>56.43</td>
<td>27.69</td>
</tr>
<tr>
<td>RL w/ SFT w/ CoT (default)</td>
<td>44.53</td>
<td>51.53</td>
<td>50.60</td>
<td>65.77</td>
<td>33.58</td>
</tr>
<tr>
<td>w/o CoT</td>
<td>39.81</td>
<td>50.79</td>
<td>52.36</td>
<td>66.88</td>
<td>30.02</td>
</tr>
<tr>
<td>Normalized (default)</td>
<td>32.17</td>
<td>54.74</td>
<td>58.63</td>
<td>59.06</td>
<td>21.83</td>
</tr>
<tr>
<td>Raw Int Score</td>
<td>44.53</td>
<td>51.53</td>
<td>50.60</td>
<td>65.77</td>
<td>33.58</td>
</tr>
</tbody>
</table>

*注：Table 7 在原文中的表头和部分数据似乎存在排版或转录上的混淆，例如 "Normalized" 和 "Raw Int Score" 的行数据与标题不完全对应。根据正文分析，主要结论如下：*

1.  **冷启动 SFT 的重要性：** "RL w/o SFT"（直接从基础模型开始 RL）在域内测试集上表现较差（36.70 vs 44.53），说明 SFT 提供了必要的任务格式和知识基础。
2.  **CoT 推理的重要性：** 移除 CoT 推理 ("w/o CoT") 会导致性能下降，特别是在点分基准测试上，这表明推理过程有助于模型做出更准确的判断。
3.  **分数格式的影响：** 使用归一化的浮点分数比原始整数分数在偏好任务上表现更好，因为它能捕捉更细微的质量差异。

# 7. 总结与思考

## 7.1. 结论总结
VideoScore2 成功地提出了一种可解释、多维度且与人类对齐的生成视频评估框架。通过构建高质量的 VideoFeedback2 数据集并采用 SFT+GRPO 的训练策略，该模型在多个基准测试中取得了 SOTA 性能。其 "Think before You Score" 的设计不仅提高了评估的准确度，更重要的是为黑盒般的视频生成质量提供了透明、可理解的评估依据。

## 7.2. 局限性与未来工作
作者指出了以下局限性：
1.  **物理常识评估的难度：** 尽管模型在物理一致性维度上表现尚可，但这仍然是评估中最具挑战性的部分。模型有时难以理解复杂的物理规律或反直觉的场景。
2.  **对世界模型 的需求：** 作者认为，为了更好地评估物理常识，未来的视频评估器可能需要集成更强大的世界模型，以深入理解视频背后的物理规律。

    未来工作可能包括：
*   引入更强的物理推理模块或世界模型。
*   扩展评估维度，例如加入音频质量评估或多模态交互评估。
*   进一步优化长视频的评估效率。

## 7.3. 个人启发与批判
**启发：**
1.  **可解释性是关键：** 在 AI 生成内容泛滥的时代，单纯的一个分数很难让人信服。VideoScore2 证明了让模型 "说出" 评分理由不仅能提升信任度，还能通过 RL 反向提升模型的判断能力。
2.  **数据质量决定上限：** VideoFeedback2 数据集的构建非常精细，从提示词过滤、模型分层到 LLM 辅助推理扩展，每一步都体现了数据工程的重要性。这提示我们，在评估任务中，高质量、细粒度的标注数据是模型性能的基石。
3.  **RL 的泛化价值：** 论文清晰地展示了 RL 在提升模型 OOD 泛化能力方面的巨大潜力，这是仅靠 SFT 难以达到的。

**批判与思考：**
1.  **计算成本：** 生成 CoT 推理文本以及使用 GRPO 进行 RL 训练都需要大量的计算资源。在实际工业部署中，可能需要权衡推理成本和评估深度。
2.  **主观性偏差：** 虽然使用了多人标注和一致性检查，但 "物理/常识一致性" 本身具有主观性。模型学习的是标注员群体的共识，这是否完全等同于客观的物理规律值得探讨。
3.  **维度定义的完备性：** 目前的三个维度（视觉、对齐、物理）虽然覆盖了主要方面，但对于艺术性、创意性或情感共鸣等更高级的视频属性尚未涉及。未来可能需要引入更多维度的评估体系。