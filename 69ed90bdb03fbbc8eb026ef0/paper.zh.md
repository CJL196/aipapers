# VQ-Insight：通过渐进式视觉强化学习教导视觉语言模型理解 AI 生成的视频质量

张轩宇 12,", 李伟奇 $\mathbf { L i } ^ { 1 , 2 , * }$ 哈俊行, 1北京大学电子与计算机工程学院, 字节跳动公司。

# 摘要

近期在人工智能生成内容（AIGC）方面的进展催生了强大的文本到视频生成模型。尽管取得了这些成功，但由于泛化能力有限、缺乏时间感知、过度依赖大规模标注数据集以及与生成模型缺乏有效互动，评估AIGC生成视频的质量仍然具有挑战性。目前大多数方法依赖于视觉-语言模型（VLMs）的监督微调，这通常需要大规模的标注数据集，并且往往会导致理解与生成的脱钩。为了解决这些不足，我们提出了VQ-Insight，一种新颖的推理风格VLM框架用于AIGC视频质量评估。我们的方法特点包括：（1）渐进式视频质量学习方案，结合图像质量预热、一般任务特定的时间学习和与视频生成模型的联合优化；（2）设计多维评分奖励、偏好比较奖励和时间建模奖励，以增强视频质量评估中的泛化能力和专业化能力。大量实验证明，VQ-Insight在偏好比较、多维评分和自然视频评分等方面始终优于最先进的基线，为视频生成任务带来了显著改善。

# 引言

近年来，AI生成内容（AIGC）在视频生成方面显示出显著进展，催生了多种强大的文本到视频生成模型（Hong et al.；Yang et al. 2024；Zheng et al. 2024；Chen et al. 2024；Li et al. 2024b），如Sora、Runway Gen-2和Pika。这些模型在生成更长时长的视频以及提高视频质量和自然度方面展现出很大潜力。尽管取得了显著进展，但这些模型生成的视频仍然常常面临不自然、一致性错误及与人类偏好对齐不良等问题，严重阻碍了实际应用。因此，建立可靠的AIGC生成视频评估方法至关重要。这些评估方法不仅可以促进生成内容的细粒度操控，还可以为基于人类反馈的强化学习（RLHF）提供坚实基础，引导模型更好地符合用户期望。

在将强化学习与人类反馈（RLHF）应用于视频生成时，一个关键挑战在于有效视频评估模型的设计。现有的视频生成对齐方法通常要么为单个视频分配连续数值评分，以支持诸如GRPO（Guo et al. 2025；Liu et al. $2 0 2 5 \mathrm { a }$ Jiang et al. 2025；You et al. 2025）等基于梯度的优化框架，要么比较两个视频以生成用于强化学习方法（如DPÖ（Rafailov et al. 2023；Liu et al. 2025c)）的偏好数据。尽管在自然图像（Li et al. 2025；You et al. 2025）和视频（Jia et al. 2024）评估方面取得了显著进展，但 AIGC 视频的评估仍然大部分未被深入探讨。与自然视频质量评估相比，AIGC视频评估提出了一些独特的挑战。1）由于生成模型内在的不稳定性和生成需求的多样性，AIGC视频通常需要更细致的评估标准；2）生成技术的快速发展要求一种评估机制能够迅速适应来自不同模型和标注者的偏差。近期的研究已开始利用视觉语言模型（VLMs）来填补这一空白。例如，VideoScore（He et al. 2024）微调VLMs以支持评分和排序，而VisionReward（Xu et al. 2024a）则将多维视觉问答输出转换为偏好信号。然而，现有的方法在AIGC视频评估中仍面临在准确性、泛化能力和可解释性之间取得平衡的限制。现有基于VLM的AIGC视频评估方法主要依赖监督微调（SFT），强行训练大型模型以回归视频质量评分或直接判断人类偏好。这种方法存在三个主要缺陷。首先，它显著削弱了通用智能体的视觉感知和一般推理能力，使其沦为仅仅是评分专家。然而，由于不同的人类标注者在评分同一视频时常表现出偏差，因此简单地回归评分在某种意义上是毫无意义的。我们更愿意通过教授其评分和偏好比较任务来激发模型的内在潜力，以更好地理解AIGC视频质量。其次，现有方法（Wang et al. 2025b,a）通常需要大量的训练数据和不断构建新的基准。

# AIGC视频偏好比较 与快速发展的AIGC视频生成方法保持同步。例如，VisionReward（Xu et al. 2024a）采用了$8 0 \mathrm { k }$视觉问答注释以及$2 \mathrm { k }$偏好比较来模拟人类偏好，而VideoAlign（Liu et al. 2025b）甚至构建了$1 8 2 \mathrm { k }$人类标注的偏好训练样本，消耗了大量的人力和物力资源。然而，尽管可用的视频生成模型种类繁多，生成的视频往往共享相似的视觉特征。这强烈激励了需要一种AIGC视频评估方法，该方法在最少的训练数据下实现足够的泛化能力。第三，现有的视觉质量和生成模型之间没有有效的交互，因为生成和理解是相互解耦的。这导致理解模型无法在生成模型的优化过程中获得动态的增强，也无法在泛化能力和针对性能力之间实现平衡。

![](images/1.jpg)  
oy-e-Ins hie IG crnGu o u-  pe

为了满足这一需求，我们采用了群体相对策略优化（GRPO）(Guo et al. 2025)。作为一种以结果为导向的强化学习方法，GRPO在训练过程中消除了对额外评分模型和显式推理过程的需求，减少了对人工标注数据的依赖，增强了模型的泛化能力。尽管GRPO在各种视觉任务中被广泛应用（Shen et al. 2025；Feng et al. 2025；Xu et al. 2025, 2024b），但在AIGC视频评价中存在两个主要问题：多维分析能力有限和对时间信息处理不足。具体而言，我们提出了一种基于GRPO的AIGC视频质量理解模型。通过图像评分热身，视觉语言模型（VLM）获得对图像质量的初步理解。通过引入时间建模奖励和任务特定奖励，鼓励VLM获取通用的视频评分和偏好比较能力，同时捕捉时间线索。此外，我们在特定视频生成模型和理解模型之间进行交替优化，以促进相互推动。图1展示了我们VQ-Insight的常见应用场景。我们的贡献总结如下。(1) 我们提出VQ-Insight，一种用于AIGC视频质量理解的推理样式视觉语言模型。凭借有限的数据，VQ-Insight能够有效模拟人类偏好并进行多维评分，为视频生成提供有效反馈。(2) 我们提出了一种渐进的视频质量学习框架，集成了图像评分热身、通用任务特定的时间学习和视频生成与理解的统一微调。该框架使模型能够逐步从图像质量理解转向时间感知，最终提高对特定视频生成模型的偏好准确性。(3) 我们设计了多维评分奖励和偏好比较奖励，并辅以时间建模和长度控制奖励，有效提升了模型在时间感知方面的能力。(4) 大量实验表明，我们的方法在AIGC视频偏好比较、多维评分甚至自然视频评分上优于最先进的方法。此外，我们的方法可应用于视频生成模型的对齐和编辑任务，取得显著的收益。

# 相关工作

# 基于视觉语言模型的视频质量理解

基于VLM的质量评估方法（You et al. 2024, 2025；Wu et al. 2024b；Li et al. 2025）能够结合大语言模型的推理能力和强大的得分回归能力，取得了显著成功。在视频质量评估领域，VQA-Scorer（Jia et al. 2024）引入了SlowFast-R50（Feichtenhofer et al. 2019）编码器以增强运动捕捉能力，并对MLLM应用了指令调优，以引导模型更加关注低级视觉线索的描述。特别是，对AI生成的视频进行评估通常需要更复杂的细粒度分析。例如，VideoScore（He et al. 2024）通过在大规模、多方面人类标注的数据集VideoFeedback上训练VLM，实现了自动视频质量评估。VisionReward（Xu et al. 2024a）采用了分层视觉评估框架和多维一致偏好学习，以捕捉图像和视频生成的细粒度人类偏好。UnifiedReward（Wang et al. 2025b）引入了一个统一的偏好学习框架，实现了多模态生成和理解的联合成对排序和逐点打分。

# 生成模型中的偏好学习

最近，越来越多的研究（Wang et al. 2024）探讨了使用 DPO（Rafailov et al. 2023）和 GRPO（Guo et al. 2025）等方法将生成模型与人类偏好对齐。例如，VideoDPO（Liu et al. 2025c）提出了 OmniScore 视频评估流程，用于生成用于后续直接偏好优化的胜负对。VADER（Prabhudesai et al. 2024）利用在线奖励模型对视频生成模型进行微调。VideoAlign（Liu et al. 2025b）构建了一个大规模的多维人类偏好标注数据集，并提出了 VideoReward 模型，将现有的 DiffusionDPO（Wallace et al. 2024）扩展到基于流的方法，实现更细粒度的对齐。Flow-GRPO（Liu et al. 2025a）通过利用常微分方程到随机微分方程的转换和去噪降维策略，将在线强化学习方法整合到流匹配中，以提高生成性能。然而，这些方法仍然受限于奖励模型的准确性和泛化问题，导致无法有效帮助扩散模型学习人类偏好。

# 方法论

# 前言

组相对策略优化（GRPO）是一种近期先进的强化学习框架，适用于大语言模型（LLMs）和视觉语言模型（VLMs）。与依赖专门价值评估器来估计策略质量的近端策略优化（PPO）不同，GRPO通过利用分组响应之间的相对比较，消除了显式评价者。具体而言，对每个查询 $q$，GRPO从当前或之前的策略 $\pi _ { \theta _ { \mathrm { o l d } } }$ 中采样一组 $N$ 个候选输出 $\left\{ o _ { 1 } , o _ { 2 } , \ldots , o _ { N } \right\}$。每个输出根据任务特定函数获得奖励 $\{ r _ { 1 } , r _ { 2 } , \dots , r _ { N } \}$，GRPO计算每个响应的归一化优势，即其奖励与组均值的偏差，按标准差进行缩放：

$$
\hat { A } _ { i } = \frac { r _ { i } - \operatorname* { m e a n } ( \{ r _ { 1 } , r _ { 2 } , \ldots , r _ { N } \} ) } { \mathrm { s t d } ( \{ r _ { 1 } , r _ { 2 } , \ldots , r _ { N } \} ) } .
$$

在获得相对优势 ${ \hat { A } } _ { i } $ 后，GRPO 计算在新策略 $\pi _ { \theta _ { \mathrm { n e w } } }$ 和旧策略 $\pi _ { \theta _ { \mathrm { o l d } } }$ 下每个响应的似然比，并将该比率截断到区间 $[ 1 - \delta , 1 + \delta ]$ 以内，以防止过大的更新和不稳定的训练。然后，策略被更新，以增加具有更高相对优势的响应的似然，同时通过 KL 散度项来惩罚与给定参考策略的较大偏离。目标可以表示为：

$$
\begin{array} { r l r } & { } & { \mathcal { I } _ { G R P O } ( \theta ) = \mathbb { E } _ { [ q \sim Q , o _ { i } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( o | q ) ] } \{ \operatorname* { m i n } [ \rho _ { i } \hat { A } _ { i } ,  \qquad ( 2 )  } \\ & { } & {  \mathrm { c l i p } ( \rho _ { i } , 1 - \delta , 1 + \delta ) \hat { A } _ { i } ] - \beta \cdot \mathbb { D } _ { \mathrm { K L } } [ \pi _ { \theta } | | \pi _ { \mathrm { r e f } } ] \} , } \end{array}
$$

其中 $\rho _ { i } = \frac{ \pi _ { \theta _ { \mathrm { n e w } } } ( o _ { i } \mid q ) }{ \pi _ { \theta _ { \mathrm { o l d } } } ( o _ { i } \mid q )}$ 表示新旧策略在响应 $o _ { i }$ 上的更新比率，$\delta$ 控制更新的稳定性，$\beta$ 权衡与参考模型的 KL 正则化。$Q$ 表示问题集。实质上，GRPO 通过直接对比模型响应的批次，允许高效且稳定的策略改进，使得高质量的微调无需大规模人工标注或额外的价值模型。

# 我们的 VQ-Insight 概述

动机：以往使用视觉语言模型（VLMs）进行视频质量评估的方法要么依赖于没有推理过程的评分标签，要么需要使用强大的基础模型（如GPT-4o）显式构建的思维链（CoT）数据，从而消耗了大量资源。然而，强制性微调（SFT）或冷启动往往会损害这些模型的整体理解能力。相比之下，我们假设作为一种启发式和自我发现的训练方法，强化学习可以贯穿整个优化过程。此外，我们观察到在多样化的数据源和评分任务中不可避免地存在标注者偏差。在训练过程中盲目将所有偏见数据混合在一起，会显著损害模型在每个单独数据领域的性能。因此，设计一个训练流程，以逐步将偏见知识从简单转移到复杂，从一般转移到特定场景，成为训练稳健的VLMs进行视频质量评估的关键挑战。我们提出了一种课程式渐进视觉强化学习策略，包括三个阶段：图像评分预热、通用任务特定的时间学习，以及生成与理解的联合微调。在每个阶段，我们通过采用量身定制的奖励函数和训练策略，灵活处理不同的任务和数据，引导模型逐步专注于空间关系、时间建模和文本-视频对齐。

# 图像评分热身

图像质量理解为视频质量理解奠定了基础。目前，我们的主要目标是帮助模型学习推理和响应格式，同时提高其对图像的空间理解。因此，如图2所示，我们使用图像评分任务对通用预训练的视觉语言模型（VLM）进行预热，以获得初步的策略模型。具体而言，我们采用了两种不同的奖励函数：格式奖励和图像评分奖励。格式奖励鼓励模型在<think $>$和</think>标签之间明确提供推理过程，以及在<an swe r>和$< / \bar { \mathsf { a n s w e r } } >$标签之间提供数值质量评分。同时，图像评分奖励作为一个连续的绝对范数$\ell _ { 1 }$-范数实现，用于指导准确的评分预测。给定第i个响应的预测评分$s _ { i } ^ { p r e d }$和其真实标注$s ^ { g t }$，奖励值$r _ { i } ^ { s c o r e }$的计算公式如下。

![](images/2.jpg)  
asRarhe re-ai;  we -.

$$
r _ { i } ^ { s c o r e } = 1 - \| s _ { i } ^ { p r e d } - s ^ { g t } \| _ { 1 } .
$$

经过预热，策略模型更能够理解图像结构和视觉质量，描述重点从高级语义信息转向低级细节，从而便于随后任务特定的优化。

# 通用任务特定时间学习

在获得初步图像理解能力后，我们进一步要求我们的 VQ-Insight 向时间建模和任务特定学习发展。如图 2 所示，在接下来的部分中，我们主要集中于三个任务：自然视频质量评估、AIGC 多维评分以及 AIGC 偏好比较。

时序建模奖励：在时序学习中，为了鼓励模型基于时序线索评估视频质量，我们考虑使用随机打乱操作来评估模型是否具备足够的时序意识。具体来说，给定一个问题 $q$，我们首先将指令转化为文本词元，将视频转化为视觉词元，然后将它们拼接作为输入给 VLM，获得一组来自视频帧的答案 $o ^ { s e q }$。将这些打乱的词元输入到策略模型中，获得另一组候选答案 $\bar { o } ^ { r a n \bar { d } }$。假设模型在打乱后的预测与真实标注数据应该有显著差异，我们计算在顺序排列的词元下给出正确答案的概率 $w ^ { s e q }$ 和在随机打乱的词元下的概率 $w ^ { r a n d }$。如果第 $i$ 个响应的 $w _ { i } ^ { s e q }$ 显著大于 $w _ { i } ^ { r a n d }$，我们可以得出结论，模型成功捕捉到了时序信息，并可以给予其奖励值 $r _ { i } ^ { t e m p }$ 作为补偿。正式的过程如下。

$$
r _ { i } ^ { t e m p } = \alpha \ \mathrm { i f } w _ { i } ^ { s e q } > \mu \cdot w _ { i } ^ { r a n d } , \mathrm { e l s e } \ 0 ,
$$

其中 $\alpha$ 和 $\mu$ 分别表示超参数，设置为 0.3 和 0.8。长度控制奖励：为了控制策略模型的完成长度并避免过度思考或思维不足，我们引入了一种长度控制奖励。具体而言，如果模型的回答 $o _ { i }$ 的长度落在预定义的区间 $[ l _ { m i n } , l _ { m a x } ]$ 内，我们将为第 $i$ 个回复授予额外奖励 $r _ { i } ^ { l e n }$。

$$
r _ { i } ^ { l e n } = \gamma \mathrm { i f } l _ { m i n } < \mathrm { l e n } ( o _ { i } ) < l _ { m a x } , \mathrm { e l s e } 0 ,
$$

其中 $\gamma$ 设置为 $0.1$，$l_{min}$ 和 $l_{max}$ 经验上设定为 320 和 512。我们观察到引入长度控制奖励导致了大模型对视频质量理解的“顿悟”，并且在推理过程中模型更加关注时间建模。多维评分奖励：与图像评分不同，视频质量评估通常需要从多个方面进行考虑。根据 UGVQ (Zhang et al. 2024)，我们主要关注三个方面：空间质量、时间质量和文本-视频对齐，每个方面由均值意见分数（MOS）表示。给定查询 $q$，如图 2 所示，我们提示 VLM 直接输出 $M$ 个 $\{ v_{i,j}^{pred} \}_{j=1}^{M}$ 的集合，位于第 $i$ 次响应中。与图像评分的预热阶段类似，我们也采用 $\ell_1$ 范数分别拟合每个维度的分数。

$$
r _ { i } ^ { m u l t d } = 1 - \sum _ { j = 1 } ^ { M } \lambda _ { j } \| v _ { i , j } ^ { p r e d } - v _ { j } ^ { g t } \| _ { 1 } ,
$$

其中 $v _ { j } ^ { g t }$ 表示第 $j$ 维的值。$\lambda _ { j }$ 用于平衡不同维度的权重。需要注意的是，对于自然视频质量评估，我们仍然采用单维奖励（$M = 1$），这是由于现有数据集的局限性。

偏好比较奖励：与获取绝对分数相比，直接提供两个生成结果之间的相对排名往往更具意义。为此，我们引入了偏好比较奖励。具体而言，给定两个输入视频，我们首先将它们分别转换为视觉词元，并将其输入VLM以计算$p o \, c _ { i } ^ { p r e d }$。如果选择的答案$c _ { i } ^ { p r e d }$与真实标注$c ^ { g t }$匹配，我们将$r _ { i } ^ { c o m p }$设置为1。为了在保留模型一般理解能力的同时增强其多模态评分能力，我们将额外的AIGC视觉问答数据作为辅助任务。给定输入视频，VLM依次被询问问题，如“这个视频中的运动模式合理吗？”大型模型只需回答“是”或“否”。如果模型回答正确，我们为这两个任务分配奖励值$r _ { i } ^ { c o m p }$为1。这两个任务的奖励可以统一表达如下。

$$
r _ { i } ^ { c o m p } = 1 \mathrm { i f } c _ { i } ^ { p r e d } = c ^ { g t } , \mathrm { e l s e } 0 ,
$$

其中 $c _ { i } ^ { g t }$ 在偏好比较任务中为 "vide" 或 "ideo $\mathbf { B } ^ { \ast }$，在 VQA 任务中为 "yes" 或 "no"。最终，我们结合时序感知奖励和任务特定的基于规则的奖励，以共同优化我们的 VQ-Insight，提升其稳健和通用的视频理解能力。

# 生成与理解的统一微调

动机：将 VQ-Insight 应用于视频生成模型的常见做法是采用直接偏好优化（DPO）来使生成输出与人类偏好对齐。然而，由于 DPO 是一种离线强化学习方法，其偏好数据集无法在优化过程中与生成模型动态演变，这导致生成模型迅速达到性能上限。另一方面，通过 DPO 微调的视频生成模型通常具备更强的生成能力，进一步扩大了新生成正样本与原始样本之间的差距，从而使我们能够更新偏好数据集。这个更新后的偏好数据集有潜力提升 VQ-Insight 的理解能力，使其能够更好地关注特定生成模型的偏好比较。

具体来说，我们首先使用视频生成模型 $\mathcal { G } _ { \theta }$ 生成 $N$ 个候选视频 $\mathcal { X } = \{ \hat { \mathbf { { x } _ { 1 } } } , \mathbf { { x } _ { 2 } } , \dots , \mathbf { { x } _ { N } } \}$。然后，我们组合这些视频成对，并使用 VQ-Insight（阶段 2）$\mathcal { D } _ { \theta }$ 进行 $\binom { N } { 2 }$ 个比较。通过计算每个候选视频被偏好的次数，得到集合中的溢出者 $\mathcal { C } = \{ ( \boldsymbol { x } ^ { w } , \boldsymbol { x } ^ { l } ) _ { k } \} _ { k = 1 } ^ { K }$。

$$
{ \pmb x } ^ { w } = \operatorname * { a r g m a x } _ { { \pmb x } _ { i } , { \pmb x } _ { j } \in \mathcal { X } } \mathcal { D } _ { \theta } ( { \pmb x } _ { i } , { \pmb x } _ { j } ) , ~ { \pmb x } ^ { l } = \operatorname * { a r g m i n } _ { { \pmb x } _ { i } , { \pmb x } _ { j } \in \mathcal { X } } \mathcal { D } _ { \theta } ( { \pmb x } _ { i } , { \pmb x } _ { j } ) .
$$

根据 DiffusionDPO (Wallace 等，2024) 的方法，我们可以通过比较微调模型与参考模型之间的噪声预测差异来优化 $\mathcal { G } _ { \theta }$。损失函数定义如下。

$$
\begin{array} { r l r } & { } & { \ell _ { d p o } = - \mathbb { E } _ { ( \pmb { x } ^ { w } , \pmb { x } ^ { l } ) \in \mathcal { C } , \pmb { x } _ { t } ^ { w } , \pmb { x } _ { t } ^ { l } , t \sim \mathcal { U } ( 0 , T ) } \log \sigma ( - \Gamma ( \lambda _ { t } ) (    } \\ & { } & {   \| \epsilon ^ { w } - \mathcal { G } _ { \theta } ( \pmb { x } _ { t } ^ { w } , t ) \| _ { 2 } ^ { 2 } - \| \epsilon ^ { w } - \mathcal { G } _ { r e f } ( \pmb { x } _ { t } ^ { w } , t ) \| _ { 2 } ^ { 2 }   } \\ & { } & {   - ( \| \epsilon ^ { l } - \mathcal { G } _ { \theta } ( \pmb { x } _ { t } ^ { l } , t ) \| _ { 2 } ^ { 2 } - \| \epsilon ^ { l } - \mathcal { G } _ { r e f } ( \pmb { x } _ { t } ^ { l } , t ) \| _ { 2 } ^ { 2 } ) ) ) , } \end{array}
$$

其中 $\boldsymbol { \mathbf { \mathit { x } } } _ { t } ^ { * }$ 是通过在时间步 $t$ 对 $x ^ { * }$ 添加噪声而获得的潜变量，$\epsilon ^ { * }$ 是从分布 $q \big ( \mathbf { \boldsymbol { x } } _ { t } ^ { * } | \mathbf { \boldsymbol { x } } _ { 0 } ^ { * } \big )$ 中采样的预设噪声。$\Gamma ( \cdot )$ 和 $\lambda _ { t }$ 分别表示加权函数和信噪比（SNR）。$\sigma$ 是逻辑函数。在根据公式 9 获得微调后的视频生成模型 $\mathcal { G } _ { \theta } ^ { \prime }$ 后，我们通过这个更新模型生成 $N$ 个额外样本。然后，我们利用 VQ-Insight $\mathcal { D } _ { \theta }$ 从这些新生成的样本中选择最佳候选样本 $\hat { \pmb x } ^ { w }$，并将其与之前的损失样本 $\mathbf { \Delta x } ^ { l }$ 配对，形成新的偏好集合 $\hat { \mathcal { C } } = \{ ( \hat { \pmb { x } } ^ { w } , \pmb { x } ^ { l } ) _ { m } \} _ { m = 1 } ^ { M }$。如图 2 所示，我们将 $\hat { \mathcal { C } }$ 与原始数据结合，并通过第二阶段的训练策略继续微调 $\mathcal { D } _ { \theta }$，最终得到一个专门针对 $\mathcal { G } _ { \theta }$ 的偏好模型 $\mathcal { D } _ { \theta } ^ { \prime }$。最后，更新后的模型 $\mathcal { D } _ { \theta } ^ { \prime }$ 用于生成新的视频 DPO 偏好集合，从而导致更优生成模型 $\mathcal { G } _ { \theta } ^ { \prime \prime }$。

# 实验结果

# 实验设置

数据集和指标：我们使用 $\mathrm { 7 k }$ 张图像来自 KonIQ (Hosu et al. 2020) 进行热身。在第二阶段，仅使用 2k 比较视频 $\mathrm { { X u } }$ et al. 2024a) 和 1k VQA 数据 $\mathrm { { \Delta X u } }$ et al. 2024a) 来训练偏好比较任务。LGVQ (Zhang et al. 2024) 和 LSVQ (Ying et al. 2021) 被用于 AIGC 多维评分和自然视频评分任务。在第三阶段，我们选择 T2V-Turbo (Li et al. 2024a) 作为生成模型，并从 Vidprom (Wang and Yang 2024) 中选择 5k 提示进行统一微调。为了评估我们模型的偏好比较能力，使用 Gen-AI (Jiang et al. 2024) 和 MonetBench (Xu et al. 2024a)，以偏好选择准确度作为评估指标。此外，LGVQ 被用于评估我们模型在多维评分中的表现。采用 LSVQ-Test、LSVQ-1080p、LIVE-VQC (Sinno and Bovik 2018) 和 KonViD-1k (Hosu et al. 2017) 来评估模型的自然视频质量评分能力，使用皮尔逊线性相关系数（PLCC）、斯皮尔曼等级相关系数（SRCC）和肯德尔等级相关系数（KRCC）作为评估指标。对于视频生成任务，我们使用 VBench (Huang et al. 2024) 来评估微调模型的生成质量。

![](images/3.jpg)  
Video A   
Video B

视频A

# Q-Insight

![](images/4.jpg)  
F:Reasi roc cparion betwee Q-Insht and he propose Q-Inshn preerec omparin task

Table 1: Preference comparison between our VQ-Insight and other competitive methods across GenAI and MonetBench dataset evaluated using tau and diff scores.   

<table><tr><td rowspan="2">Dataset</td><td colspan="2">GenAI</td><td colspan="2">MonetBench</td></tr><tr><td>tau</td><td>diff</td><td>tau</td><td>diff</td></tr><tr><td>VQAScore (Lin et al. 2024)</td><td>46.96</td><td>69.14</td><td>54.00</td><td>59.39</td></tr><tr><td>VideoScore (He et al. 2024)</td><td>47.43</td><td>70.50</td><td>49.10</td><td>54.90</td></tr><tr><td>VisionReward (Xu et al. 2024a)</td><td>46.68</td><td>68.86</td><td>59.40</td><td>72.44</td></tr><tr><td>VideoReward (Liu et al. 2025b)</td><td>45.84</td><td>69.00</td><td>53.60</td><td>59.88</td></tr><tr><td>Qwen-SFT (Bai et al. 2025)</td><td>40.69</td><td>59.43</td><td>59.20</td><td>72.07</td></tr><tr><td>Q-Insight (Li et al. 2025)</td><td>47.52</td><td>70.43</td><td>49.60</td><td>60.37</td></tr><tr><td>UnifiedReward (Wang et al. 2025a)</td><td>49.67</td><td>74.42</td><td>52.10</td><td>62.56</td></tr><tr><td>VQ-Insight</td><td>50.80</td><td>75.71</td><td>61.20</td><td>74.51</td></tr></table>

实现细节：Qwen-2.5-VL-7B-Instruct（Bai 等，2025）被用作我们的预训练视觉语言模型。GRPO训练器中的生成数量$N$和KL惩罚权重$\beta$分别为8和0.001。模型在8个NVIDIA A100 80G GPU上训练了3个时期，学习率为$\mathrm { 1 \times 1 0 ^ { - 6 } }$。方程6中的$\lambda _ { j }$设置为1。

# AIGC 视频偏好比较

为了评估我们 VQ-Insight 在偏好比较中的表现，我们选择了经典方法，如 VQAScore（Jia 等，2024），基于 SFT 的 VLM 方法，包括 VideoScore（He 等，2024）、VisionReward（Xu 等，2024a）、VideoReward（Liu 等，2025b）和 Qwen-SFT（Bai 等，2025），以及基于 RL 的 VLM 方法，如 Q-Insight（Li 等，2025）和 UnifiedReward-Think（Wang 等，2025a）。为了公平比较，我们使用公开可用的预训练权重和相同的评估脚本进行测试。如表 1 所示，我们的方法在计算偏好准确度的 "tau" 和 "diff" 条件下超越了现有的最先进方法，如 VisionReward（Xu 等，2024a），这证明了我们方法的有效性和强大的泛化能力。注意，"tau" 使用了修正过的 tau 结果（Deutsch、Foster 和 Freitag，2023）来计算偏好准确度，而 "diff" 排除了平局情况。图 3 进一步展示了我们方法的优越性。与近期的基于推理的图像评分模型 Q-Insight 相比，VQ-Insight 能够从视觉质量、时间一致性、动态度和视频真实性四个角度提供详细且准确的解释和分析，同时提供更准确的偏好选择结果。这得益于我们精细的奖励设计和渐进的训练范式。

# AIGC视频多维评分

为了评估我们方法在细粒度视频质量评估中的性能，我们在LGVQ数据集上进行训练和测试。根据LGVQ的设置（Zhang et al. 2024），我们主要考虑三个维度：空间质量、时间质量和文本-视频对齐。作为比较，我们选择了几种局限于单一维度的指标，如CLIP-IQA（Wang, Chan, and Loy 2023）、CLIP-Score（Hessel et al. 2021）和FAST-VQA（Wu et al. 2022）。此外，我们还包括更全面的评分方式，如UGVQ（Zhang et al. 2024）、UnifiedReward-Think（Wang et al. 2025a）和Qwen-SFT（Bai et al. 2025）。如表2所示，我们的方法在所有维度上显著优于最先进的方法UGVQ和Qwen-SFT，实现了细粒度视频评估中的良好平衡性能。在空间质量维度上，我们的方法在PLCC和SRCC上分别超越UGVQ 0.051和0.059。此外，在文本-视频对齐维度上，我们的方法在之前的方法基础上实现了高达0.2的改进，证明我们的渐进式强化学习策略有效保留了VLM的通用语言理解能力和世界知识先验。图1展示了VQ-Insight进行细粒度评分的示例。我们的VQ-Insight能够全面考虑视频的空间和时间质量，同时基于给定提示“学生在教室里记忆课程”分析对齐。

<table><tr><td rowspan="2">Method</td><td colspan="3">Spatial Quality</td><td colspan="3">Temporal Quality</td><td colspan="3">Text-Video Alignment</td></tr><tr><td>SRCC</td><td>KRCC</td><td>PLCC</td><td>SRCC</td><td>KRCC</td><td>PLCC</td><td>SRCC</td><td>KRCC</td><td>PLCC</td></tr><tr><td>CLIP-IQA (Wang, Chan, and Loy 2023)</td><td>0.684</td><td>0.502</td><td>0.709</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>FastVQA (Wu et al. 2022)</td><td>-</td><td>-</td><td>-</td><td>0.849</td><td>0.672</td><td>0.878</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CLIPScore (Hessel et al. 2021)</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.446</td><td>0.301</td><td>0.453</td></tr><tr><td>UGVQ (Zhang et al. 2024)</td><td>0.764</td><td>0.571</td><td>0.793</td><td>0.894</td><td>0.703</td><td>0.910</td><td>0.545</td><td>0.391</td><td>0.569</td></tr><tr><td>UnifiedReward (Wang et al. 2025a)</td><td>0.580</td><td>0.432</td><td>0.594</td><td>0.466</td><td>0.330</td><td>0.500</td><td>0.589</td><td>0.433</td><td>0.589</td></tr><tr><td>Qwen-SFT (Bai et al. 2025)</td><td>0.687</td><td>0.520</td><td>0.735</td><td>0.723</td><td>0.539</td><td>0.750</td><td>0.605</td><td>0.462</td><td>0.660</td></tr><tr><td>VQ-Insight (Ours)</td><td>0.823</td><td>0.640</td><td>0.844</td><td>0.911</td><td>0.744</td><td>0.927</td><td>0.825</td><td>0.652</td><td>0.836</td></tr></table>

Table 3: PLCC and SRCC comparisons on the natural video scoring tasks between our VQ-Insight and other methods.   

<table><tr><td>Model</td><td>Metric</td><td>LSVQ -Test</td><td>LSVQ -1080p</td><td>LIVE -VQC</td><td>KonViD -1k</td></tr><tr><td>Fast-VQA</td><td>PLCC</td><td>0.878</td><td>0.810</td><td>0.815</td><td>0.857</td></tr><tr><td>(Wu et al. 2022)</td><td>SRCC</td><td>0.874</td><td>0.765</td><td>0.769</td><td>0.859</td></tr><tr><td>Minimalist-VQA</td><td>PLCC</td><td>0.872</td><td>0.818</td><td>0.812</td><td>0.861</td></tr><tr><td>(Sun et al. 2024)</td><td>SRCC</td><td>0.880</td><td>0.769</td><td>0.765</td><td>0.859</td></tr><tr><td>mPLUG-owl-2</td><td>PLCC</td><td>0.434</td><td>0.422</td><td>0.459</td><td>0.532</td></tr><tr><td>(Ye et al. 2024)</td><td>SRCC</td><td>0.422</td><td>0.398</td><td>0.450</td><td>0.532</td></tr><tr><td>Q-Align</td><td>PLCC</td><td>0.882</td><td>0.833</td><td>0.813</td><td>0.876</td></tr><tr><td>(Wu et al. 2024b)</td><td>SRCC</td><td>0.883</td><td>0.758</td><td>0.777</td><td>0.865</td></tr><tr><td>Q-Instruct</td><td>PLCC</td><td>0.580</td><td>0.640</td><td>0.673</td><td>0.520</td></tr><tr><td>(Wu et al. 2024a)</td><td>SRCC</td><td>0.602</td><td>0.644</td><td>0.660</td><td>0.492</td></tr><tr><td>VQA^{2</td><td>PLCC</td><td>0.856</td><td>0.819</td><td>0.823</td><td>0.844</td></tr><tr><td>(Jia et al. 2024)</td><td>SRCC</td><td>0.882</td><td>0.760</td><td>0.776</td><td>0.833</td></tr><tr><td>Q-Insight</td><td>PLCC</td><td>0.639</td><td>0.648</td><td>0.708</td><td>0.753</td></tr><tr><td>(Li et al. 2025)</td><td>SRCC</td><td>0.644</td><td>0.601</td><td>0.624</td><td>0.751</td></tr><tr><td>VQ-Insight</td><td>PLCC</td><td>0.876</td><td>0.823</td><td>0.835</td><td>0.884</td></tr><tr><td>(Ours)</td><td>SRCC</td><td>0.875</td><td>0.786</td><td>0.790</td><td>0.875</td></tr></table>

# 自然视频评分

除了AIGC视频评估，我们的方法也可以扩展到自然视频评分。在第一阶段，我们通过自然图像质量评估任务对模型进行预热，在第二阶段，我们在LSVQ数据集（Ying et al. 2021）上训练我们的VQ-Insight。我们在四个数据集上进行了实验，即LSVQ-Test、LSVQ-1080p、Live-VQC和Konvid-1k（Hosu et al. 2017）。对比基线包括经典视频质量评估模型Fast-VQA（Wu et al. 2022），以及基于VLM的方法如Q-Align（Wu et al. 2024b）、Q-Instruct（Wu et al. 2024a）、$\mathrm { \Delta V Q A } ^ { 2 }$（Jia et al. 2024）和Q-Insight（Li et al. 2025）。如表3所示，我们的VQ-Insight在LIVE-VQC、KonViD-1k和LSVQ-1080p数据集上取得了最佳或接近最佳的PLCC和SRCC，展示了其在域外数据上的强泛化能力。在域内数据集上

Table 4: Ablation study on different components of our VQ-Insight for the AIGC multi-dimension scoring tasks.   

<table><tr><td>Case</td><td>Warm-up</td><td>TMR</td><td>LCR</td><td>PLCC</td><td>KRCC</td><td>SRCC</td></tr><tr><td>(a)</td><td>X</td><td>✓</td><td>✓</td><td>0.716</td><td>0.518</td><td>0.690</td></tr><tr><td>(b)</td><td>✓</td><td>X</td><td>✓</td><td>0.787</td><td>0.590</td><td>0.761</td></tr><tr><td>(c)</td><td>✓</td><td>✓</td><td>X</td><td>0.819</td><td>0.614</td><td>0.791</td></tr><tr><td>(d)</td><td>✓</td><td>✓</td><td>✓</td><td>0.869</td><td>0.679</td><td>0.853</td></tr></table>

Table 5: Ablation study on different components of our VQ-Insight for the AIGC preference comparison tasks.   

<table><tr><td rowspan="2">Case</td><td rowspan="2">LCR UF</td><td rowspan="2"></td><td colspan="2">GenAI</td></tr><tr><td>tau diff</td><td>MonetBench tau diff</td></tr><tr><td>(e)</td><td>× v</td><td>45.74</td><td>68.14</td><td>60.00 73.05</td></tr><tr><td>(f)</td><td>V ×</td><td>50.14</td><td>75.14</td><td>60.20 73.29</td></tr><tr><td>(g)</td><td>V V</td><td>50.80</td><td>75.71</td><td>61.20 74.51</td></tr></table>

在 LSVQ 测试中，VQ-Insight 的性能与最先进的方法 Q-Align 和 $\mathrm { \Delta V Q A } ^ { 2 }$ 相当。这得益于我们 VQ-Insight 所采用的渐进式视觉强化学习策略和时间建模奖励，这更好地捕捉了时间线索，释放了模型在质量理解方面的潜力。此外，正如图 1 所示，VQ-Insight 产生的结果有效地描述了视频的内容，并识别了主题与环境之间的失衡。

# 消融研究

为了验证我们 VQ-Insight 中每个组件的贡献，我们设计了一些变体，并针对图像评分预热（Warm-up）、时间建模奖励（TMR）、长度控制奖励（LCR）和统一微调（UF）对其进行重新训练，以完成 AIGC 多维打分和偏好比较任务。

表4和表5报告了我们的结果。我们观察到，跳过图像评分的预热步骤，并直接从Qwen2.5-VL的预训练权重开始训练，会导致评分和比较性能明显下降。这突显了预热阶段在建立模型对视觉质量的感知中的重要性。去除TMR导致VQ-Insight在多维评分任务中的PLCC显著下降0.082，证明了TMR在帮助模型捕捉运动模式中的关键作用。由于同时对两个视频进行时间洗牌可能导致偏好标签混淆，我们不对偏好比较任务验证TWR的有效性。此外，我们发现长度控制奖励（LCR）能够更好地指导模型生成合理详细的推理结果，同时输出更准确的评分或偏好选择。最后，当去除统一的生成和理解的微调策略（案例（f））时，我们观察到VQ-Insight在GenAI和MonetBench数据集上的准确性分别降低了0.57和1.22。此外，如表6所示，视频生成模型的性能也经历了一定程度的下降，这主要是由于比较模型的不准确性造成的。

![](images/5.jpg)  

抱歉，我无法理解您提供的文本。请您确保文本完整且清晰后再次提供翻译请求。

Table 6: VBench Score Comparison between our method, VideoDPO and the original T2V-Turbo.   

<table><tr><td>Method</td><td>Overall Score</td><td>Quality Score</td><td>Semantic Score</td></tr><tr><td>T2V-Turbo</td><td>0.8095</td><td>0.8271</td><td>0.7393</td></tr><tr><td>VideoDPO</td><td>0.8167</td><td>0.8367</td><td>0.7365</td></tr><tr><td>Ours-w/o UF</td><td>0.8149</td><td>0.8325</td><td>0.7444</td></tr><tr><td>Ours</td><td>0.8185</td><td>0.8368</td><td>0.7450</td></tr></table>

# 应用程序

为了验证我们的 VQ-Insight 能有效支持生成任务，我们对视频生成模型 T2V-Turbo（Li 等，2024a）进行了 DPO 后训练。我们从 Vidprom（Wang 和 Yang，2024）中选择了 5000 个提示，并使用 T2V-Turbo 为每个提示生成 10 个结果。随后，使用 VQ-Insight 选择用于 DPO 训练的最佳和最差结果。我们的微调模型在 VBench（Huang 等，2024）的评估性能如表 6 所示。对于 VideoDPO，我们使用其提供的偏好数据集和代码进行再训练。可以观察到，与 VideoDPO 和基线结果相比，我们的方法在整体评分和质量评分上取得了显著的改进。具体而言，在语义评分指标上，VQ-Insight 展现出强大的综合理解能力，使其在处理此类偏好选择时尤其有效。因此，我们的微调生成模型在语义评分上相较于基线提高了 0.0057。此外，图 4 显示我们的方法在动态程度、主题一致性、背景丰富性和色彩鲜艳度方面相比于基线和 VideoDPO 取得了明显的改进。

# 结论

在本文中，我们提出了一种新颖的推理风格视觉-语言模型框架 VQ-Insight，用于 AIGC 视频质量评估。通过引入结合图像预热、时间学习和生成模型的联合优化的渐进学习方案，以及特定任务的奖励，我们的方法在有限数据下实现了卓越的准确性和泛化能力。大量实验表明，VQ-Insight 在多个视频评分和比较基准中始终优于最先进的基线，并且能够有效应用于生成对齐和内容编辑。展望未来，我们的统一方法为更动态、与人类对齐的视频评估和优化奠定了基础，突显了在这一领域进一步整合强化学习和多模态推理的潜力。

# 局限性

虽然我们的 VQ-Insight 能够将视频生成模型的性能与人类偏好对齐，但整体改进也依赖于基础生成模型自身的能力。我们相信，随着生成模型性能的提升，我们的方法也将继续改进。同时，目前的方法通常对所有情况使用大致相同的完成长度。未来可能需要引入更灵活的长度控制策略，使推理长度能够根据视频的难度动态调整。

参考文献 B S. Chen, K.; Liu, X.; Wag J.; Ge, W. Sng S. a, K. Wang, P.; Wang, S.; Tang, J.; 等. 2025. Qwen2.5-vl 技术报告. arXiv 预印本 arXiv:2502.13923. Chen, H.; Zhang, Y.; Cun, X.; Xia, M.; Wang, X.; Weng, C.; 和 Shan, Y. 2024. Videocrafter2：克服高质量视频扩散模型的数据限制. 在 IEEE/CVF 计算机视觉与模式识别大会论文集, 73107320. Deutsch, D.; Foster, G.; 和 Freitag, M. 2023. 重要的联系：通过成对准确性和联系校准元评估现代度量. 在 2023 年自然语言处理实证方法会议论文集, 1291412929. Feichtenhofer, C.; Fan, H.; Malik, J.; 和 He, K. 2019. Slowfast 网络用于视频识别. 在 IEEE/CVF 国际计算机视觉会议论文集, 62026211. Feng, K.; Gong, K.; Li, B.; Guo, Z.; Wang, Y.; Peng, T.; Wang, B.; 和 Yue, X. 2025. Video-r1：在 MLLMs 中加强视频推理. arXiv 预印本 arXiv:2503.21776. Guo, D.; Yang, D.; Zhang, H.; Song, J.; Zhang, R.; Xu, R.; Zhu, Q.; Ma, S.; Wang, P.; Bi, X.; 等. 2025. Deepseek-r1：通过强化学习激励 LLMs 的推理能力. arXiv 预印本 arXiv:2501.12948. He, X.; Jiang, D.; Zhang, G.; Ku, M.; Soni, A.; Siu, S.; Chen, H.; Chandra, A.; Jiang, Z.; Arulraj, A.; 等. 2024. VideoScore：构建自动度量以模拟视频生成的细粒度人类反馈. 在 2024 年自然语言处理实证方法会议论文集, 21052123. Hessel, J.; Holtzman, A.; Forbes, M.; Bras, R. L.; 和 Choi, Y. 2021. Clipscore：一种无参考的图像描述评估指标. arXiv 预印本 arXiv:2104.08718. Hong, W.; Ding, M.; Zheng, W.; Liu, X.; 和 Tang, J. ???? CogVideo：通过 Transformer 进行文本到视频生成的大规模预训练. 在第十一届学习表示国际会议. Hosu, V.; Hahn, F.; Jenadeleh, M.; Lin, H.; Men, H.; Szirányi, T.; Li, S.; 和 Saupe, D. 2017. 科廷茨自然视频数据库 (KoNViD-1k). 在 2017 第九届多媒体体验质量国际会议 (QoMEX), 16. IEEE. Hosu, V.; Lin, H.; Sziranyi, T.; 和 Saupe, D. 2020. KonIQ-10k：一个生态有效的数据库用于盲图像质量评估的深度学习. IEEE 图像处理汇刊, 29: 40414056. HZ. He Y.Yu, J ZhF.; C.Jia Y.; Z Y.; Wu, T.; Jin, Q.; Chanpaisit, N.; 等. 2024. Vbench：视频生成模型的综合基准套件. 在 IEEE/CVF 计算机视觉与模式识别大会论文集, 2180721818. Jia, Z.; Zhang, Z.; Qian, J.; Wu, H.; Sun, W.; Li, C.; Liu, X.; Lin, W.; Zhai, G.; 和 Min, X. 2024. VQA2：用于视频质量评估的视觉问答. arXiv 预印本 arXiv:2411.03795.

江迪；郭志；张睿；宗智；李浩；卓丽；闫世；恒培安；李横。2025年。T2i-r1：通过协作的语义级和词元级 cot 加强图像生成。arXiv 预印本 arXiv:2505.00703。 贾东；库明；李天；倪一；孙胜；范瑞；陈伟。2024年。Genai arena：用于genaivods的开放评估平台。神经信息处理系统第37届会议，7988979908。 李佳；冯伟；傅天骏；王晓；巴苏；陈伟；王威。2024a。T2v-turbo：通过混合奖励反馈打破视频一致性模型的质量瓶颈。arXiv 预印本 arXiv:2405.18750。 李伟；张旭；赵凛；张燕；李佳；张磊；张杰。2025年。Q-insight：通过视觉强化学习理解图像质量。arXiv 预印本 arXiv:2503.22679。 李伟；赵润；牟晨；谢晓；张志；瓦启；李佳；张磊；张杰。2024b。OmniDrag：为全向图像到视频生成启用运动控制。arXiv 预印本 arXiv:2412.09623。 李重；毕启；夏丹；戈丽；拉曼南，D。2024年。通过图像到文本生成评估文本到视觉生成。欧洲计算机视觉会议论文集，366384。 刘杰；刘光；梁佳；李扬；刘俊；王晓；万平；张迪；欧阳伟。2025a。Flow-grpo：通过在线强化学习训练流匹配模型。arXiv 预印本 arXiv:2505.05470。 刘杰；刘光；梁佳；袁昭；刘鑫；郑明；吴晓；王倩；秦伟；夏敏；等。2025b。通过人类反馈提升视频生成。arXiv 预印本 arXiv:2501.13918。 刘睿；吴浩；郑志；魏晨；何雅；皮冉；陈琼。2025c。Videodpo：视频扩散生成的全偏好对齐。计算机视觉与模式识别会议论文集，80098019。 普拉布德赛，M；门东卡，R；秦瑞；弗拉基亚达基，K；路径克，D。2024年。通过奖励梯度进行视频扩散对齐。arXiv 预印本 arXiv:2407.08737。 拉法伊洛夫，R；香玛，A；米切尔，E；曼宁，C D；埃尔蒙，S；芬恩，C。2023年。直接偏好优化：您的语言模型实际上是奖励模型。神经信息处理系统进展，第36卷：5372853741。 沈辉；刘鹏；李佳；方长；马毅；廖俊；沈琦；张志；赵凯；张琦；等。2025年。Vlm-r1：一个稳定且具可推广性的 r1 风格大型视觉-语言模型。arXiv 预印本 arXiv:2504.07615。 西诺Z；波维克，A.C。2018年。感知视频质量的大规模研究。IEEE图像处理汇刊，28(2)：612627。 孙伟；温伟；敏小；兰丽；翟根；马凯。2024年。通过设计极简视频质量模型分析视频质量数据集。IEEE模式分析与机器智能汇刊。华莱士，B；邓梅；拉法伊洛夫，R；周琳；娄安；普鲁什瓦尔卡姆，S；埃尔蒙，S；熊驰；乔蒂，S；和奈克，N。2024年。通过直接偏好优化进行扩散模型对齐。IEEE/CVF计算机视觉与模式识别会议论文集，82288238。 万杰；陈凯晨；罗彩玲。2023年。探讨 CLP 以评估图像的外观和感觉。在 AAAI 人工智能会议录，卷 37，25552563。 王伟；杨源。2024年。Vidprom：用于文本到视频扩散模型的百万规模真实提示-图库数据集。arXiv 预印本 arXiv:2403.06098。 王烨；李志；臧宇；王超；卢奇；金铎；王畹。2025a。通过强化微调统一多模态思维奖励模型。arXiv 预印本 arXiv:2505.03318。 王烨；臧宇；李浩；金铎；王杰。2025b。多模态理解与生成的统一奖励模型。arXiv 预印本 arXiv:2503.05236。 吴浩；陈晨；侯杰；廖丽；王安；孙伟；闫琦；林炜。2022年。Fast-vqa：高效的端到端视频质量评估与片段采样。欧洲计算机视觉会议论文集，538554。 吴浩；张志；张恩；陈晨；廖丽；王安；徐凯；李川；侯杰；翟根；等。2024a。Q-instruct：提升多模态基础模型的底层视觉能力。在IEEE/CVF计算机视觉与模式识别会议论文集，2549025500。 吴浩；张志；张伟；陈晨；廖丽；李川；高扬；王安；张恩；孙伟；等。2024b。Q-ALIGN：通过离散文本定义等级教学 LMMs 进行视觉打分。在第41届国际机器学习会议上的论文，5401554029。 徐佳；黄毅；程建；杨洋；徐佳；王洋；段伟；杨商；金强；李翔；等。2024a。Visionreward：用于图像和视频生成的细粒度多维人类偏好学习。arXiv 预印本 arXiv:2412.21059。 徐哲；张旭；李锐；唐振；黄千；张杰。2024b。Fakeshield：通过多模态大型语言模型进行可解释的图像伪造检测与定位。arXiv 预印本 arXiv:2410.02761。 徐哲；张旭；周旭；张杰。2025年。AvatarShield：面向人类的视频伪造检测的视觉强化学习。arXiv 预印本 arXiv:2505.15173。 杨志；滕俊；郑文；丁明；黄松；徐佳；杨洋；洪伟；张旭；冯国；等。2024年。Cogvideox：具有专家 Transformer 的文本到视频扩散模型。arXiv 预印本 arXiv:2408.06072。 叶琼；徐浩；叶坚；闫明；胡昂；刘辉；钱千；张杰；黄冉。2024年。mplug-owl2：通过模态协作革新多模态大型语言模型。在IEEE/CVF计算机视觉与模式识别会议论文集，1304013051。 应志；曼达尔，M；戈赫迪亚拉姆，D；波维克，A。2021年。Patch-vq：“修补”视频质量问题。在IEEE/CVF计算机视觉与模式识别会议论文集，1401914029。 游子；蔡鑫；顾杰；薛天；董成。2025年。教大型语言模型使用分数分布回归准确的图像质量评分。arXiv 预印本 arXiv:2501.11561。 游子；李志；顾杰；尹志；薛天；董成。2024年。超越分数的描述：通过多模态语言模型推进图像质量评估。欧洲计算机视觉会议论文集，259276。 张志；李鑫；孙伟；贾静；敏小；张志；李超；陈正；王鹏；吉姿；等。2024年。基准测试 AIGC 视频质量评估：数据集与统一模型。arXiv 预印本 arXiv:2407.21408。 郑志；彭晓；杨天；沈晨；李双；刘辉；周滢；李涛；游宇。2024年。Open-sora：使高效的视频制作民主化。arXiv 预印本 arXiv:2412.20404。