# LoCoT2V-Bench：长文本和复杂文本到视频生成的基准评测

郑向清 1 程跃 $\mathbf { W } \mathbf { u } ^ { 2 }$ 陈克海 1 张敏 1

# 摘要

近期在文本到视频生成方面的进展在短视频片段上取得了显著的性能提升，但在复杂文本输入下评估长格式生成仍然是一项重大挑战。针对这一挑战，我们提出了LoCoT2V-Bench，这是一个长期视频生成（LVG）的基准，特点是具有多场景提示和层次化元数据（例如角色设定和相机行为），这些数据源自收集的真实世界视频。我们进一步提出LoCoT2V-Eval，这是一个多维框架，涵盖感知质量、文本-视频对齐、时间质量、动态质量和人类期望实现度（HERD），着重于细粒度文本-视频对齐和时间角色一致性等方面。在对13个代表性LVG模型的实验中，评估维度之间表现出明显的能力差异，具有较强的感知质量和背景一致性，但在细粒度文本-视频对齐和角色一致性方面则明显较弱。这些发现表明，提高提示的真实性和身份保留仍然是长期视频生成的一项关键挑战。

# 1. 引言

近年来，人工智能生成内容（AIGC）的快速发展和短视频平台的普及加速了文本到视频生成的研究。当前主流的视频生成模型能够制作高质量的短视频片段（OpenAI, 2024；Kong等, 2024；Runway AI, 2025；DeepMind, 2025；Mini-Max, 2025；快手, 2025；Wan等, 2025）。然而，在生成时长超过10秒且包含多个场景的复杂长视频方面仍存在困难。为了解决这一限制，一些研究通过优化模型架构和训练策略以支持更长序列（He等, 2022；Lu等, 2024；Henschel等, 2025；Chen等, 2025a），同时其他研究则利用大语言模型（LLMs）来规划脚本并协调多个工具，以实现多镜头或故事级别的视频创作（Long等, 2024；Zhuang等, 2024；Xie等, 2024；Zheng等, 2024）。这些努力推动了长视频生成的前沿发展。

Table 1. Comparison of benchmarks in terms of sample scale, average length and complexity of their used prompts. The implementation details are provided in Appendix B.1.   

<table><tr><td>Benchmarks</td><td>Samples</td><td>Avg. Words</td><td>Complexity</td></tr><tr><td>EvalCrafter (Liu et al., 2024b)</td><td>700</td><td>12.33</td><td>3.74</td></tr><tr><td>VBench-Long (Huang et al., 2024b)</td><td>946</td><td>7.64</td><td>2.54</td></tr><tr><td>VBench 2.0 (Zheng et al., 2025)</td><td>90</td><td>125.46</td><td>8.13</td></tr><tr><td>VMBench (Ling et al., 2025)</td><td>1050</td><td>26.23</td><td>5.24</td></tr><tr><td>AniMaker (Shi et al., 2025)</td><td>50</td><td>143.34</td><td>5.75</td></tr><tr><td>FilMaster (Huang et al., 2025)</td><td>10</td><td>95.70</td><td>8.07</td></tr><tr><td>LoCoT2V-Bench (ours)</td><td>234</td><td>248.85</td><td>8.70</td></tr></table>

尽管近期的进展使得长视频生成方法更加灵活，但在复杂文本输入下评估其性能仍然是一项未解决的挑战。研究人员在视频生成模型基准测试方面取得了一些进展（Huang等，2024a；Liu等，2024b；Ling等，2025；Han等，2025；Zheng等，2025）。这些工作通过精细的提示构建和设计良好的多维度指标提出了一个综合评估框架。然而，它们中的大多数主要针对短视频。它们对特定提示构建策略的依赖进一步限制了其在复杂输入场景中的适用性，尤其是在评估现实场景中的长视频时。此外，现有基准主要强调视觉质量、时间一致性和整体提示遵循，而忽视了更细粒度的对齐和更高层次的主题表达等方面。当评估长篇视频时，这一局限性变得更加明显。

为了解决这些差距，我们引入了LoCoT2V-Bench，这是一个用于复杂提示和延长时长下的长篇文本到视频生成的基准测试。具体来说，我们收集了234个涵盖18个主题的真实视频，并从中构建了具有层次元数据的多场景提示（例如角色设置和摄像行为），以实现结构化、场景感知的评估。这些提示比现有基准更长且更复杂，如表1所示。在此基准的基础上，我们提出了LoCoT2V-Eval，一个多维评估框架，联合评估感知质量、文本-视频对齐（整体及细粒度）、时间质量、动态质量以及人类期望实现度（HERD），针对叙事和期望层面的属性。使用LoCoT2V-Eval，我们对13种具有代表性的LVG方法进行了基准测试，并提供了它们的优缺点的诊断分析。我们还通过一系列分析验证了LoCoT2V-Eval与人类偏好的对齐。主要贡献如下：

![](images/1.jpg)

• LoCoT2V-Bench：一个由234个精心挑选的长视频构成的提示套件，涵盖18个主题，具有多场景提示和分层元数据。 • LoCoT2V-Eval：一个用于LVG的多维度评估套件，涵盖感知质量、粗到细的文本-视频对齐、时间/动态质量，以及为更高层次维度设计的HERD指标。 • 基准测试和分析：对13种代表性LVG方法的评估揭示了在精细文本-视频对齐和长期角色一致性方面的不足。进一步的分析表明，LoCoT2V-Eval与人类偏好高度一致。

# 2. 相关工作

长视频生成。长视频生成要求模型生成超过10秒的视频，这一直是视频生成领域的一个重要方向。一些现有方法主要基于扩散模型（He 等，2022；Wang 等，2023a；Lu 等，2024；Ouyang 等，2024；Song 等，2025；Henschel 等，2025）。这些研究为将短视频生成模型扩展到长视频生成引入了精心设计的模块和训练策略。其他方法则使用自回归模型进行长视频生成（Ge 等，2022；Villegas 等，2022；Chen 等，2024；Weng 等，2024；Yin 等，2025；Chen 等，2025a；Teng 等，2025）。由于自回归生成范式，它们能够支持可变长度甚至超长视频生成。虽然这些研究能够生成高质量的长视频，但大多数局限于单场景视频生成，限制了它们的应用范围。另一类长视频，即多场景视频，近年来也取得了显著进展（Lin 等，2023；Zhu 等，2023；Long 等，2024；Zhuang 等，2024；Zheng 等，2024）。

![](images/2.jpg)  
a ing.

基于大型语言模型的智能体在解决复杂现实问题方面也带来了新的思考。例如，Xie 等人（2024年）；Wu 等人（2025b年）利用强大的多智能体协作来模拟现实中的电影制作过程，从而实现更具吸引力和复杂性的多场景视频生成。视频生成评估。视频生成的重大进展促使了评估这些方法的基准开发。传统方法侧重于帧级图像质量和多样性，例如 Inception Score (IS)（Salimans 等人，2016年）、FID（Heusel 等人，2017年）和 FVD（Unterthiner 等人，2019年）。CLIP-Score（Hessel 等人，2021年）也被用于评估生成视频的提示一致性。然而，由于视频评估本质上涉及多个因素，这些指标的范围仍然有限，缺乏更全面的评估。

为了全面评估生成视频的质量，最近提出了一系列基准测试（Huang et al., 2024a; Liu et al., 2024b; Ling et al., 2025; Qi et al., 2025; Yang et al., 2025b）。这些研究设计了提示套件，并利用各种工具构建多维评估指标。虽然这些努力建立了全面的视频生成评估框架，但它们通常采用描述单一场景的简化提示，内容有限，主要针对短视频评估。针对长篇和复杂的文本到视频生成，Huang et al.（2024b）扩展了VBench（Huang et al., 2024a）以支持更长的视频，而Zheng et al.（2025）进一步完善了评估套件，增加了复杂情节和景观生成。然而，前者仍然依赖于简化的提示，而后者受到提示数量和复杂性的限制。Bugliarello et al.（2023）; Zhuang et al.（2025）评估使用多提示输入的视频，主要关注故事可视化而非视频生成。

# 3. LoCoT2V-Bench

LoCoT2V-Bench 是一个旨在通过高质量、符合专业制作标准的真实数据来严格评估视频生成能力的基准。本节中，我们首先介绍源视频的收集和严格筛选过程，以确保主题多样性和视觉真实感（3.1）。接着，我们展示用于提示套件构建的多阶段流程（3.2），该流程利用先进的多模态大语言模型（MLLMs）和大语言模型（LLMs）进行原始生成、叙事扩展和精细后处理。

# 3.1. 源视频收集

为了使我们的评估与现实世界视频制作更紧密地对齐，我们使用 yt-dlp 收集了数千个短视频（30-60 秒），并依据 18 个预定义的主题关键词进行指导。随后，我们手动筛选掉无效样本，例如被字幕/水印遮挡、视觉质量下降或内容与目标主题不一致的视频。如图 1 所示，最终数据集由 234 个视频组成，均匀分布在 18 个主题中。

# 3.2. 提示套件构建

最近，越来越多的多语言大模型（MLLM）展示了强大的视频理解能力（Bai et al. 2025；Zhang et al.，2025a；Zhu et al.，2025；Guo et al.，2025）。因此，我们通过一个多阶段的基于MLLM的生成管道并结合细致的人类验证，构建了我们的提示套件，如图6所示。

# 3.2.1. 原始提示生成

在这个阶段，我们直接将由大语言模型生成的描述文本作为每个收集视频的原始提示。为了确保这些提示的质量，我们仔细设计了生成指令，并采用了自我优化（Madaan et al., 2023）范式进行迭代优化。

# 3.2.2. 提示内容扩展

考虑到原始提示主要是描述性文本，我们使用强大的大语言模型（如 GPT-5（OpenAI，2025））将其扩展为具有详细角色设置的故事式提示。然后，我们手动优化输出，以确保：(1) 合理性（逻辑一致性没有矛盾），(2) 确定性（避免不确定的表达以便于明确评估），(3) 角色完整性（具有足够独特特征以便于可靠锚定），以及 (4) 一致性（内部特征和行为的一致性）。最后，我们使用大语言模型对所有提示进行额外一轮的自动检查，然后手动重新检查潜在问题样本，以确保提示基本符合我们的期望。

# 3.2.3. 提示后处理

我们观察到像GPT-5这样的语言模型在引入角色名称时倾向于重复使用特定角色名称，如附录B.2中的图6所示。为了减少这种重复并增强名称的多样性，我们跟踪每个角色名称的出现情况，并在检测到重复时利用语言模型生成新的名称。此外，我们在语言模型的辅助下识别和修订可能不安全或敏感的内容，例如血液或暴力的描绘。在整个后处理步骤中也纳入了人工验证，以确保正确性和一致性。经过这些程序后，这些提示将用于后续评估。

# 4. LoCoT2V-Eval

为了全面和多维度地评估不同T2V模型生成的视频质量，我们提出了LoCoT2V-Eval框架。在本节中，我们首先介绍感知质量，以量化视觉逼真度（4.1），以及文本-视频对齐，以通过粗到细的策略评估语义忠实度（4.2）。随后，针对视频内容的内在时间特性，我们详细阐述时序质量，用于评估帧间的一致性（4.3），以及动态质量，用于衡量运动的丰富性和流畅性（4.4）。最后，为了捕捉高级叙事和情感细微差别，我们提出人类期望实现程度（HERD），这是一个新颖的指标，用于弥合客观分析与主观人类感知之间的差距（4.5）。

# 4.1. 感知质量 (PQ)

感知质量被定义为人类观察者感知的视频整体视觉质量，反映了美学吸引力和技术保真度。这一指标主要侧重于帧级图像质量。受近期图像质量评估（IQA）方面的进展启发（Wang et al., 2023b；Wu et al., 2023；Zhu et al., 2024；Li et al., 2025；You et al., 2025），我们通过将DeQA-Score（You et al., 2025）与多尺度金字塔帧采样策略相结合，为每个视频计算感知质量评分。具体来说，对于每个时间尺度，其窗口比率为 $\alpha$，视频被划分为不重叠的窗口，长度为 $L = \lfloor N \cdot \alpha \rfloor$。在每个窗口内，$n _ { \alpha } = \lfloor { L \cdot \beta _ { \alpha } } \rfloor$ 帧是围绕中心对称采样的，其中 $\beta _ { \alpha }$ 表示与 $\alpha$ 相对应的采样比率。然后使用DeQA-Score计算帧级质量评分，在每个窗口内取平均，最后在所有窗口之间取平均，以得出视频级感知质量评分：

$$
\mathrm { P Q } ( v ) = \frac { 1 } { | W | } \sum _ { w \in W } \frac { 1 } { n _ { \alpha } } \sum _ { f \in w } \mathrm { D e Q A } ( f ) ,
$$

其中 $v$ 表示视频，$W$ 是时间窗口的集合，$f$ 索引每个窗口中采样的帧，$\mathrm{D e Q A}(\cdot)$ 是 DeQA-Score 方法，用于生成每帧的图像质量评分。该过程在多个时间尺度上独立应用，以提取不同的图像，并捕捉局部和整体的感知质量。

# 4.2. 文本-视频对齐 (TVA)

文本与视频的对齐度衡量视频内容对输入文本提示的遵循程度和真实度。考虑到提示的复杂性，我们采用粗到细的方式进行评估，包括整体对齐和细粒度对齐。

# 4.2.1. 整体对齐 (OA)

整体一致性评估视频与其对应文本提示之间的全局一致性。现有基准主要依赖于基于CLIP的方法（Huang et al., 2024a; Liu et al., 2024b; Qi et al., 2025; Wu et al., 2025a）。然而，由于CLIP最初是为图像-文本表示学习设计的（Radford et al., 2021），因此这些方法在捕捉复杂视频-文本关系方面固有局限，尤其是对于复杂提示。为克服这一限制，我们利用一款强大的多模态语言模型（MLLM），该模型具备出色的视频理解能力，通过根据视频与提示在多个方面（包括角色、场景和互动）的匹配程度为每个视频分配一个分数来评估整体一致性。分数采用100分制报告，而非常用的5分制，从而在评估中实现更细致的区分。

# 4.2.2. 精细对齐 (FGA)

复杂提示的复杂性要求精细化评估机制来评估生成视频的真实性。受到DPG-Bench（Hu et al., 2024）和FIFA（Jing et al., 2025）中基于视觉问答（VQA）方法的启发，我们提出了一个层次化和树状的VQA框架，该框架将对齐分解为条件和场景级验证，如图2所示。 提示分解与问题生成。给定输入提示，我们首先将其分解为一系列时间场景 $\boldsymbol { S } = \left\{ \boldsymbol { s } _ { 1 } , \boldsymbol { s } _ { 2 } , \ldots , \boldsymbol { s } _ { | \boldsymbol { S } | } \right\}$。对于每个场景 $s$，我们沿三个轴提取结构化语义元数据：角色、背景和摄像机运动，涵盖实体概念、视觉属性、动作、环境锚点和指定的电影运动，如图1所示。基于这些元数据，我们使用一种混合策略构建层次化的二元问题，该策略结合了针对标准属性的预定义模板与为复杂描述生成的大型语言模型（LLM）合成查询。 层次化多回合验证。我们通过树状结构的多回合VQA过程独立评估每个场景。首先发出场景级存在性问题 $\begin{array} { r } { g ( s ) = \mathbb { I } \big ( q _ { s } ^ { ( 0 ) } = } \end{array}$ 是/否。如果 $g ( s ) = 0$，则场景 $s$ 的整个评估子树被裁剪，该场景对最终得分贡献为零。否则，经过验证的场景级问答对将作为对话上下文保留，并由同一场景内的所有后代查询继承，从而将后续评估锚定到确认的时间段。对于有效场景 $g ( s ) = 1$，仅考虑具有可用问题的方面。令 $B _ { s } \subseteq \{ \mathrm { c h a r , b g , c a m } \}$ 表示场景 $s$ 中适用方面的集合。每个方面 $b \in B _ { s }$ 在共享场景上下文下独立评估。 角色验证。对于每个角色 $c$，我们采用状态感知查询策略来评估属性和动作。我们依次遍历属性集。最初，发出定位查询（例如，“有没有一个高个子男人…”）以检测实体。单一的肯定回应触发锚定状态，立即将后续属性检查切换到基于识别实体的特定判断查询（例如，“这个男人高吗？”）。角色的属性得分 $f _ { \mathrm { a t t r } } ^ { c }$ 通过在这一顺序查询过程中获得的肯定回答的比例计算得出。重要的是，对话上下文在属性验证循环中不断积累。如果角色是锚定的 $( f _ { \mathrm { a t t r } } ^ { c } > 0 )$，则该完整的属性相关上下文被冻结并由后续的动作查询继承。然后在所有动作查询中并行执行动作验证，从而得出动作得分 $f _ { \mathrm { a c t i o n } } ^ { c }$。场景 $s$ 的得分通过对所有角色的属性和动作性能进行平均计算得出：

$$
f _ { s } ^ { \mathrm { c h a r } } = \frac { 1 } { \left| \mathcal { C } _ { s } \right| } \sum _ { c \in \mathcal { C } _ { s } } \frac { f _ { \mathrm { a t t r } } ^ { c } + f _ { \mathrm { a c t i o n } } ^ { c } } { 2 } .
$$

背景和相机运动验证。背景方面通过两个互补组件进行评估。首先，背景类型查询验证全局环境是否与指定场景设置匹配。其次，一组背景符合性查询检查场景中是否存在所需的视觉锚点或对象。背景分数计算为背景类型分数和符合性分数的平均值。相机运动方面通过一个二元查询进行评估，该查询验证场景中是否存在规定的电影运动（例如，平移、缩放、跟踪）。评分公式。对于每个有效场景，场景级别分数计算为所有适用方面的平均值：

$$
F ( s ) = { \frac { 1 } { | B _ { s } | } } \sum _ { b \in B _ { s } } f _ { s } ^ { b } .
$$

最终的细粒度对齐（FGA）得分定义为场景的平均值：

$$
S _ { \mathrm { F G A } } = \frac { 1 } { | S | } \sum _ { s \in S } g ( s ) \cdot F ( s ) ,
$$

使得未通过存在验证的场景贡献为零，同时仍计入分母，明确惩罚虚构或缺失的场景。

# 4.3. 时间质量 (TQ)

时间质量主要衡量视频帧的一致性和连贯性。为了全面评估这一维度，我们将其拆分为以下几个方面，并设计相应的评估方法。 **角色一致性 (CC)**：该指标评估角色身份的时间稳定性。为了进行评估，我们提出了一个多阶段流程，如图2所示。首先，使用SAM3（Carion等，2025）提取角色轨迹。利用4.2.2中构建的结构化元数据，我们为每个角色构建了属性增强的短提示（例如，身着白色的女性）以指导SAM3。为了进一步减少跟踪错误，强大的多模态语言模型（MLLM）充当验证器，仅保留与角色描述一致的实例。最后，我们计算一致性得分，作为最高置信度锚实例与视频中所有其他经过验证实例之间视觉嵌入的平均余弦相似度，通过FG-CLIP2（Xie等，2025a）进行计算。 **背景一致性 (BC)**：与角色一致性不同，背景一致性强调环境在连续镜头中的稳定性。一些先前的工作通过分割去除角色，并计算连续帧中剩余区域的语义相似性（Fei等，2025）。然而，由于基于CLIP的模型（Radford等，2021；Zhai等，2023；Tschannen等，2025；Xie等，2025a）主要是在完整图像上进行训练的，因此我们遵循VBench（Huang等，2024a）采用的范式。具体而言，我们使用与角色一致性中相同的CLIP模型FG-CLIP2（Xie等，2025a），计算相邻帧之间的语义相似性，并以流式方式实现该指标，以适应长视频。 **变形误差 (WE)**：变形误差衡量经过基于光流的对齐后连续帧之间的像素级差异，揭示诸如闪烁等时间伪影。遵循EvalCrafter（Liu等，2024b），我们计算变形误差，并进一步将其评估协议修改为流式版本，以适应长视频评估。最终得分通过指数归一化 $e ^ { - a x }$ 映射到 [0, 1] 区间，以提高可解释性。

# 4.4. 动态质量 (DQ)

动态质量评估时间变化的程度及其平滑性，包括运动动态和内容层面的变化。该指标旨在捕捉视频是否展示了足够且连续的时间进程，而不是在视觉上保持静态或重复。为了在不同时间尺度上进行测量，我们在三个粒度层次上评估该指标：帧级、片段级和视频级。总体得分通过应用预训练的线性模型来汇总子维度得分。更多实现细节请参见附录B.3。

# 4.4.1. 帧级动态质量

帧级动态质量关注连续帧之间的时间动态。我们采用来自 VBench（Huang et al., 2024a）的两个指标：动态程度，用于评估视频是否展示足够的运动以反映其整体动态水平，以及运动平滑度，用于评估运动是否平滑并与现实世界的动态物理一致。这两个指标经过轻微修改，以更好地适应我们的评估设置，并且也适配了长视频的流式版本。

# 4.4.2. 高级动态质量

高层次动态质量旨在捕捉视频片段及整个序列中的长时间范围动态，这是现有基准测试中常被忽视的一个方面（Huang et al., 2024a; Liu et al., 2024b; Ling et al., 2025），但在DEVIL中部分得到了处理（Liao et al., 2024）。基于DEVIL，我们将其度量标准调整为适应流式设置，以支持长视频。具体来说，我们在片段和视频层面评估动态质量：片段层面的动态质量衡量细粒度和全局的无周期性，以反映片段之间的动态多样性，而视频层面的动态质量则表征整个序列的高层次时间变化和低层次信息流动。

# 4.5. 人类期望实现程度 (HERD)

当前的视频生成基准难以评估情感反应和主题表达等高级方面。为了解决这一局限，我们提出了人类期望实现度（HERD），这是一个旨在评估生成视频如何满足从文本提示中推断的人类期望的指标。HERD包括六个维度：情感反应、叙事流畅性、角色发展、视觉风格、主题表达和整体印象（具体定义见附录B.4）。给定一个提示，我们首先使用GPT-5（OpenAI，2025）生成结构化的HERD期望，作为以提示为中心的参考。为了评估期望的实现并减少主观偏差，我们采用了一个解耦的审计员-评估员框架（见图2）。审计员在没有访问期望的情况下分析生成的视频，并对视觉内容、时间稳定性和伪影（例如闪烁）生成事实报告。然后评估员在收到报告和视频后，为每个维度根据期望的实现情况打分，分值范围为1到5，以减少审计员生成内容可能出现的幻觉。最后，我们计算归一化维度分数$s _ { d } \in [ 0 , 1 ]$的宏观平均值，作为每个视频的HERD分数，其中$\mathcal { D }$表示上述六个维度的集合。

$$
S _ { \mathrm { H E R D } } = \frac { 1 } { | \mathcal { D } | } \sum _ { d \in \mathcal { D } } s _ { d } ,
$$

附录C中的u。请注意，所有数值均以百分比形式表示，以提高可读性并节省空间。

<table><tr><td rowspan="2">Method</td><td rowspan="2">Quality</td><td colspan="3">Perceptual Text-Video Alignment</td><td colspan="4">Temporal Quality</td><td rowspan="2">HERD</td><td rowspan="2">Dynamic Quality</td><td rowspan="2">Avg.</td></tr><tr><td></td><td>OA</td><td>Avg. FGA</td><td>CC</td><td>BC</td><td>WE</td><td>Avg.</td></tr><tr><td colspan="10">Multi-prompt Input Methods</td></tr><tr><td>FreeNoise (Qiu et al., 2023)</td><td>73.89</td><td>18.12</td><td>10.38</td><td>14.25</td><td>15.38</td><td>98.77</td><td>95.39</td><td>69.85</td><td>53.65</td><td>50.55</td><td>52.44</td></tr><tr><td>MEVG (Oh et al., 2024)</td><td>40.74</td><td>23.08</td><td>10.81</td><td>16.95</td><td>5.55</td><td>90.68</td><td>90.05</td><td>62.09</td><td>44.93</td><td>33.78</td><td>39.70</td></tr><tr><td>FreeLong (Lu et al., 2024)</td><td>66.78</td><td>35.26</td><td>16.10</td><td>25.68</td><td>20.98</td><td>97.52</td><td>92.05</td><td>70.18</td><td>58.03</td><td>46.10</td><td>53.35</td></tr><tr><td>DiTCtrl (Cai et al., 2025)</td><td>56.55</td><td>48.25</td><td>45.54</td><td>46.90</td><td>25.72</td><td>96.86</td><td>94.92</td><td>72.50</td><td>60.75</td><td>49.37</td><td>57.21</td></tr><tr><td>StoryAdapter (Mao et al., 2024)</td><td>79.62</td><td>52.89</td><td>36.00</td><td>44.45</td><td>39.05</td><td>98.90</td><td>95.11</td><td>77.69</td><td>68.76</td><td>50.36</td><td>64.17</td></tr><tr><td colspan="10">Direct Input Methods</td></tr><tr><td>CausVid (Yin et al., 2025)</td><td>69.23</td><td>44.96</td><td>26.73</td><td>35.85</td><td>45.97</td><td>98.98</td><td>95.76</td><td>80.24</td><td>68.53</td><td>58.06</td><td>62.38</td></tr><tr><td>FIFO-Diffusion (Kim et al., 2024)</td><td>70.94</td><td>13.89</td><td>9.94</td><td>11.92</td><td>20.26</td><td>98.08</td><td>89.95</td><td>69.43</td><td>66.87</td><td>53.72</td><td>54.58</td></tr><tr><td>SkyReels-V2 (Chen et al., 2025a)</td><td>70.43</td><td>52.80</td><td>38.25</td><td>45.53</td><td>29.19</td><td>98.97</td><td>95.52</td><td>74.56</td><td>79.56</td><td>60.24</td><td>66.06</td></tr><tr><td>Vlogger (Zhuang et al., 2024)</td><td>62.96</td><td>37.29</td><td>29.47</td><td>33.38</td><td>23.11</td><td>95.64</td><td>85.08</td><td>67.94</td><td>60.23</td><td>41.37</td><td>53.18</td></tr><tr><td>VGoT (Zheng et al., 2024)</td><td>82.73</td><td>49.64</td><td>29.71</td><td>39.68</td><td>32.66</td><td>99.44</td><td>97.59</td><td>76.56</td><td>67.89</td><td>59.83</td><td>65.34</td></tr><tr><td>SANA-Video (Chen et al., 2025b)</td><td>73.99</td><td>41.75</td><td>26.19</td><td>33.97</td><td>28.17</td><td>98.52</td><td>90.89</td><td>72.53</td><td>70.68</td><td>59.30</td><td>62.09</td></tr><tr><td>LongLive (Yang et al., 2025a)</td><td>80.51</td><td>55.50</td><td>36.15</td><td>45.83</td><td>54.92</td><td>99.18</td><td>96.89</td><td>83.66</td><td>81.30</td><td>61.52</td><td>70.56</td></tr><tr><td>LongSANA (Chen et al., 2025b)</td><td>84.11</td><td>38.06</td><td>21.52</td><td>29.79</td><td>39.28</td><td>99.53</td><td>97.61</td><td>78.81</td><td>78.70</td><td>59.73</td><td>66.23</td></tr></table>

# 5. 实验

在我们的实验中，我们选择了13种具有代表性的长视频生成（LVG）方法作为基线，并使用LoCoT2V-Eval评估它们生成的视频。结果根据输入提示格式分成两部分。具体而言，多提示输入指的是需要将原始提示分解为场景级提示的方法，而直接输入则是指直接将原始提示作为输入的方法，而无需提示分解。这些方法的详细描述和实现细节见附录B.5。

# 5.1. 主要结果

正如表 2 所示，现有的 LVG 方法在帧级感知质量方面表现出强大的能力，最近的模型如 LongSANA 达到了 $84.11\%$。它们在环境生成方面也展现出了卓越的稳定性，背景一致性（$BC$）和变形误差（WE）得分在大多数基准中均超过 $90\%$。然而，在更细粒度和时间维度上，存在显著的性能差距。具体而言，高 $BC$ 得分与明显较低的角色一致性（$CC$）形成鲜明对比，大多数方法的得分低于 $40\%$，这突显了在静态背景下保持主题身份的困难。类似地，在文本视频对齐方面，从整体对齐（$OA$）到细粒度对齐（FGA）的明显下降揭示了处理复杂测试提示细节的局限性。在评估的各个方法中，LongLive 展现出卓越的性能，尤其在高阶一致性（$HERD$）上达到 $81.30\%$ 与时间质量方面，表明其与人类期望的更好对齐。然而，FGA 和 $CC$ 的整体低基准凸显生成长时间、语义精准且时间一致的视频依然是一个未解决的挑战。

![](images/3.jpg)  
Figure 3. Correlations between different evaluation dimensions. Correlations are computed across all generated samples.

# 5.2. 分析

不同指标之间的相关性。为了分析不同评估维度之间的关系，我们计算了所有生成视频的斯皮尔曼等级相关系数。如图3所示，这些维度之间观察到显著的相关性。出现了两个明显的模式。首先，TVA与TQ和HERD之间的相关性明显强于其他维度，这可能是因为这三个指标在很大程度上依赖于提示相关的语义。其次，除TVA外，PQ与DQ、TQ和HERD之间始终呈现出强相关性，这表明视觉质量较高的视频往往能获得更好的整体评估分数。这一观察与一般预期一致，即视觉质量较高的输出通常与更强的生成性能相关联。

Table 3. Human alignment results for multiple dimensions. All results are expressed as percentages to improve readability.   

<table><tr><td>Metrics</td><td>Sub-Dimensions</td><td>PLCC</td><td>SRCC</td><td>KRCC</td></tr><tr><td>PQ</td><td>Perceptual Quality</td><td>71.39</td><td>70.20</td><td>54.67</td></tr><tr><td rowspan="2">TVA</td><td>Overall Alignment</td><td>63.38</td><td>67.23</td><td>52.68</td></tr><tr><td>Fine-grained Alignment</td><td>53.55</td><td>52.70</td><td>37.96</td></tr><tr><td rowspan="3">TQ</td><td>Character Consistency</td><td>47.17</td><td>49.90</td><td>39.19</td></tr><tr><td>Background Consistency</td><td>52.80</td><td>51.11</td><td>36.57</td></tr><tr><td>w/ character removal</td><td>18.63</td><td>30.98</td><td>21.59</td></tr><tr><td rowspan="8">HERD DQ</td><td>Emotional Response</td><td>52.23</td><td>48.58</td><td>40.08</td></tr><tr><td>Narrative Flow</td><td>48.78</td><td>48.24</td><td>39.33</td></tr><tr><td>Character Development</td><td>42.70</td><td>41.06</td><td>32.27</td></tr><tr><td>Visual Style</td><td>43.27</td><td>44.08</td><td>35.47</td></tr><tr><td>Themes Expression</td><td>45.54</td><td>42.48</td><td>34.90</td></tr><tr><td>Overall Impression</td><td>46.65</td><td>43.06</td><td>35.27</td></tr><tr><td>HERD Score</td><td>54.86</td><td>58.44</td><td>44.92</td></tr><tr><td>Dynamic Quality</td><td>53.86</td><td>54.81</td><td>41.01</td></tr></table>

人类对齐分析。人类对齐是可靠视频生成评估的重要要求。为了评估LoCoT2V-Eval与人类判断的一致性，我们随机抽取了$5\%$生成的视频，并请三位经验丰富的标注员对其在五个预定义维度上进行评分（详情见附录B.6）。如表3所示，我们报告了自动评估分数与人类注释之间在几乎所有子维度上的斯皮尔曼等级相关系数（SRCC）、皮尔逊线性相关系数（PLCC）和肯德尔等级相关系数（KRCC）。与视觉质量和提示遵循密切相关的指标，如感知质量和文本到视频的对齐，表现出与人类偏好的强相关性，而其他方面，包括动态质量，则表现出适度且一致的对齐。此外，提议的HERD评估方法在整体评估及其子维度上均取得了良好的相关性分数。这些结果确认了LoCoT2V-Eval在与人类判断对齐方面的有效性。去除角色对背景一致性（BC）的影响。如4.3节所述，我们使用完整图像计算背景一致性的帧间相似性，而不是掩蔽角色区域。为了研究哪种方法更能与人类偏好对齐，我们还评估了掩蔽角色区域的帧所得到的BC。具体而言，我们利用在角色一致性评估中使用的角色信息，并应用SAM3（Carion et al., 2025）提取所有可能的角色掩蔽。然后，对每一帧进行相应的掩蔽，并计算结果图像上的相似性，以获得替代的BC分数。对齐结果如表3所示，显示这种去除角色的方法表现明显不如使用完整帧，进一步支持了我们选择方法的有效性。

![](images/4.jpg)  
Figure 4. Human alignment comparison among different HERD implementations. We display PLCC scores in this figure.

HERD 评估方法比较。由于我们采用双智能体框架来计算每个视频的 HERD 分数，在 4.5 中，我们还评估了几种替代策略，包括基于问答的评估和直接提示大语言模型评分每个 HERD 子维度，并比较它们与人类判断的一致性（详见附录 B.7）。如图 4 所示，我们的方法在几乎所有 HERD 子维度上始终实现了更高且更稳定的人类一致性。一个显著的例外是视觉风格维度，在该维度上，基于问答的方法表现出稍强的一致性。我们推测，这源于其对视觉线索的更强强调，而我们的额外文本审核报告可能在评估过程中引入了幻觉，这可能与 (Zhang et al., 2025b) 中观察到的模态偏好有关。

# 6. 结论

我们提出了 LoCoT2V-Bench，这是一个用于评估长形式和复杂文本到视频生成的基准，并配备了一个多维和全面的评估框架 LoCoT2V-Eval。对 13 种代表性方法的实验表明，尽管目前的方法在感知质量和全局时间稳定性方面表现优秀，但在细粒度文本与视频对齐和局部时间一致性方面却存在困难。进一步的相关分析显示了 LoCoT2V-Bench 的鲁棒性和诊断价值。我们希望这个基准能够促进更严谨的评估，并激发未来对连贯、可控且符合人类需求的长形式视频生成的研究。

# 影响声明

LoCoT2V-Bench中的所有视频数据均来自YouTube，通过yt-dlp收集，符合平台的服务条款和版权法规。采用了严格的筛选过程，结合自动检查和人工审核，以排除无效或有害内容。提示是在严格指令下生成和完善的，禁止涉及个人身份信息、冒犯性、暴力或其他不当材料，并进行了额外的人为验证以确保事实准确性和伦理合规性。在我们的评估中，没有使用任何私人或敏感数据，所有程序都遵循相关的AIGC研究伦理指南，确保LoCoT2V-Bench推动安全和负责任的发展长期文本到视频生成技术。

# References

Bai, S., Chen, K., Liu, X., Wang, J. Ge, W., Song, S., Da, K., Wang, P., Wang, S., Tang, J., et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

Box, G. E., Jenkins, G. M., Reinsel, G. C., and Ljung, G. M. Time series analysis: forecasting and control. John Wiley & Sons, 2015.

Bugliarello, E., Moraldo, H. H., Villegas, R., Babaeizadeh, M., Saffar, M. T., Zhang, H., Erhan, D., Ferrari, V., Kindermans, P.-J., and Voigtlaender, P. Storybench: A multifaceted benchmark for continuous story visualization. Advances in Neural Information Processing Systems, 36: 7809578125, 2023.

Cai, M., Cun, X., Li, X., Liu, W., Zhang, Z., Zhang, Y., Shan, Y., and Yue, X. Ditctrl: Exploring attention control in multi-modal diffusion transformer for tuning-free multiprompt longer video generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 77637772, 2025.

Carion, N., Gustafson, L., Hu, Y.-T., Debnath, S., Hu, R., Suris, D., Ryali, C., Alwala, K. V., Khedr, H., Huang, A., et al. Sam 3: Segment anything with concepts. arXiv preprint arXiv:2511.16719, 2025.

Chen, B., Martí Monsó, D., Du, Y., Simchowitz, M., Tedrake, R., and Sitzmann, V. Diffusion forcing: Nexttoken prediction meets full-sequence diffusion. Advances in Neural Information Processing Systems, 37:24081 24125, 2024.

Chen, G., Lin, D., Yang, J., Lin, C., Zhu, J., Fan, M., Zhang, H., Chen, S., Chen, Z., Ma, C., et al. Skyreelsv2: Infinite-length film generative model. arXiv preprint arXiv:2504.13074, 2025a.

Chen, J., Zhao, Y., Yu, J., Chu, R., Chen, J., Yang, S., Wang, X., Pan, Y., Zhou, D., Ling, H., et al. Sana-video: Efficient video generation with block linear diffusion transformer. arXiv preprint arXiv:2509.24695, 2025b.

DeepMind, G. Veo: Our state-of-the-art video generation model. https://deepmind.google/models/ veo/, 2025. Accessed: 2025-09-07.

Fei, Z., Li, D., Qiu, D., Wang, J., Dou, Y., Wang, R., Xu, J., Fan, M., Chen, G., Li, Y., et al. Skyreels-a2: Compose anything in video diffusion transformers. arXiv preprint arXiv:2504.02436, 2025.

Ge, S., Hayes, T., Yang, H., Yin, X., Pang, G., Jacobs, D., Huang, J.-B., and Parikh, D. Long video generation with time-agnostic vqgan and time-sensitive transformer. In European Conference on Computer Vision, pp. 102118. Springer, 2022.

Guo, D., Wu, F., Zhu, F., Leng, F., Shi, G., Chen, H., Fan, H., Wang, J., Jiang, J., Wang, J., et al. Seed1. 5-vl technical report. arXiv preprint arXiv:2505.07062, 2025.

Han, H., Li, S., Chen, J., Yuan, Y., Wu, Y., Deng, Y., Lng, C. T., Du, H., Fu, J., Li, Y., et al. Video-bench: Humanaligned video generation benchmark. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 1885818868, 2025.

He, Y., Yang, T., Zhang, Y., Shan, Y., and Chen, Q. Latent video diffusion models for high-fidelity long video generation. arXiv preprint arXiv:2211.13221, 2022.

Henschel, R., Khachatryan, L., Poghosyan, H., Hayrapetyan, D., Tadevosyan, V., Wang, Z., Navasardyan, S., and Shi, H. Streamingt2v: Consistent, dynamic, and extendable long video generation from text. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 25682577, 2025.

Hessel, J., Holtzman, A., Forbes, M., Le Bras, R., and Choi, Y. Clipscore: A reference-free evaluation metric for image captioning. In Proceedings of the 2021 conference on empirical methods in natural language processing, pp. 75147528, 2021.

Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., and Hochreiter, S. Gans trained by a two time-scale update rule converge to a local nash equilibrium. Advances in neural information processing systems, 30, 2017.

Hu, X., Wang, R., Fang, Y., Fu, B., Cheng, P., and Yu, G. Ella: Equip diffusion models with llm for enhanced semantic alignment. arXiv preprint arXiv:2403.05135, 2024.

Huang, K., Huang, Y., Wang, X., Lin, Z., Ning, X., Wan, P. Zha, D. Wan Y. and Liu X.Filr:Bri cinematic principles and generative ai for automated film generation. arXiv preprint arXiv:2506.18899, 2025.

Huang, Z., He, Y., Yu, J., Zhag, F., Si, C., Jiag, Y., Zhang, Y., Wu, T., Jin, Q., Chanpaisit, N., et al. Vbench: Comprehensive benchmark suite for video generative models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 2180721818, 2024a.

Huang, Z., Zhang, F., Xu, X., He, Y., Yu, J., Dong, Z., Ma, Q., Chanpaisit, N., Si, C., Jiang, Y., et al. Vbench $^ { + + }$ : Comprehensive and versatile benchmark suite for video generative models. arXiv preprint arXiv:2411.13503, 2024b.

Jing, L., Lai, V., Yoon, S., Bui, T., and Du, X. Fifa: Unified faithfulness evaluation framework for text-tovideo and video-to-text generation. arXiv preprint arXiv:2507.06523, 2025.

Kim, J., Kang, J., Choi, J., and Han, B. Fifo-diffusion: Generating infinite videos from text without training. Advances in Neural Information Processing Systems, 37: 8983489868, 2024.

Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B., Zhang, J., et al. Hunyuanvideo: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603, 2024.

Kuaishou. Kling ai — ai image & video maker (text-tovideo model). https://app.klingai.com/cn/, 2025. Accessed: 2025-09-07.

Li, W., Zhang, X., Zhao, S., Zhang, Y., Li, J., Zhang, L., and Zhang, J. Q-insight: Understanding image quality via visual reinforcement learning. arXiv preprint arXiv:2503.22679, 2025.

Liao, M., Ye, Q., Zuo, W., Wan, F., Wang, T., Zhao, Y., Wang, J., Zhang, X., et al. Evaluation of text-to-video generation models: A dynamics perspective. Advances in Neural Information Processing Systems, 37:109790 109816, 2024.

Lin, H., Zala, A., Cho, J., and Bansal, M. Videodirectorgpt: Consistent multi-scene video generation via llm-guided planning. arXiv preprint arXiv:2309.15091, 2023.

Ling, X., Zhu, C., Wu, M., Li, H., Feng, X., Yang, C., Hao, A., Zhu, J., Wu, J., and Chu, X. Vmbench: A benchmark for perception-aligned video motion generation. arXiv preprint arXiv:2503.10076, 2025.

Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., Lu, C., Zhao, C., Deng, C., Zhang, C., Ruan, C., et al. Deepseekv3 technical report. arXiv preprint arXiv:2412.19437, 2024a.

Liu, Y., Cun, X., Liu, X., Wang, X., Zhang, Y., Chen, H., Liu, Y., Zeng, T., Chan, R., and Shan, Y. Evalcrafter: Benchmarking and evaluating large video generation models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 22139 22149, 2024b.

Long, F., Qiu, Z., Yao, T., and Mei, T. Videostudio: Generating consistent-content and multi-scene videos. In European Conference on Computer Vision, pp. 468485. Springer, 2024.

Lu, Y., Liang, Y., Zhu, L., and Yang, Y. Freelong: Trainingfree long video generation with spectralblend temporal attention. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

Madaan, A., Tandon, N., Gupta, P., Hallinan, S., Gao, L., Wiegreffe, S., Alon, U., Dziri, N., Prabhumoye, S., Yang, Y., et al. Self-refine: Iterative refinement with selffeedback. Advances in Neural Information Processing Systems, 36:4653446594, 2023.

Mao, J., Huang, X., Xie, Y., Chang, Y., Hui, M., Xu, B., and Zhou, Y. Story-adapter: A training-free iterative framework for long story visualization. arXiv preprint arXiv:2410.06244, 2024.

MiniMax. Hailuo ai: Ai video generation platform. ht tps : / /hailuoai.com/, 2025. Accessed: 2025-09-07.

Oh, G., Jeong, J., Kim, S., Byeon, W., Kim, J., Kim, S., and Kim, S. Mevg: Multi-event video generation with textto-video models. In European Conference on Computer Vision, pp. 401418. Springer, 2024.

OpenAI. Sora: Creating video from text. https: / / openai.com/sora, 2024. Accessed: 2025-09-07.

OpenAI. Introducing gpt-5, august 7 2025. https: //openai.com/index/introducing-gpt-5/, 2025. Large language model.

Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., et al. Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193, 2023.

Ouyang, Y., Zhao, H., Wang, G., et al. Flexifilm: Long video generation with flexible conditions. arXiv preprint arXiv:2404.18620, 2024.

Polyak, A., Zohar, A., Brown, A., Tjandra, A., Sinha, A., Lee, A., Vyas, A., Shi, B., Ma, C.-Y., Chuang, C.-Y., et al. Movie gen: A cast of media foundation models. arXiv preprint arXiv:2410.13720, 2024.

Qi, Z., Shi, P., Wang, S., Zhang, C., Zhao, F., Ying, Z., Pan, D., Yang, X., He, Z., and Dai, T. T2veval: Benchmark dataset and objective evaluation method for t2v-generated videos. arXiv preprint arXiv:2501.08545, 2025.

Qiu, H., Xia, M., Zhang, Y., He, Y., Wang, X., Shan, Y., and Liu, Z. Freenoise: Tuning-free longer video diffusion via noise rescheduling. arXiv preprint arXiv:2310.15169, 2023.

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al. Learning transferable visual models from natural language supervision. In International conference on machine learning, pp. 87488763. PmLR, 2021.

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and Ommer, B. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 1068410695, 2022.

Runway AI, I. Introducing runway gen-4. https://runwayml.com/research/ introducing-runway-gen-4, 2025. Runway Research; accessed 2025-09-07.

Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V. Radford, A., and Chen, X. Improved techniques for training gans. Advances in neural information processing systems, 29, 2016.

Shi, H., Li, Y., Chen, X., Wang, L., Hu, B., and Zhang, M. Animaker: Multi-agent animated storytelling with mctsdriven clip generation. arXiv preprint arXiv:2506.10540, 2025.

Song, K., Chen, B., Simchowitz, M., Du, Y., Tedrake, R., and Sitzmann, V. History-guided video diffusion. arXiv preprint arXiv:2502.06764, 2025.

Teed, Z. and Deng, J. Raft: Recurrent all-pairs field transforms for optical flow. In European conference on computer vision, pp. 402419. Springer, 2020.

Teng, H., Jia, H., Sun, L., Li, L., Li, M., Tang, M., Han, S., Zhang, T., Zhang, W., Luo, W., et al. Magi-1: Autoregressive video generation at scale. arXiv preprint arXiv:2505.13211, 2025.

Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., Parthasarathy, N., Evans, T., Beyer, L., Xia, Y., Mustafa, B., et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025.

Unterthiner, T., Van Steenkiste, S., Kurach, K., Marinier, R., Michalski, M., and Gelly, S. Fvd: A new metric for video generation. 2019.

Villegas, R., Babaeizadeh, M., Kindermans, P.-J., Moraldo, H., Zhang, H., Saffar, M. T., Castro, S., Kunze, J., and Erhan, D. Phenaki: Variable length video generation from open domain textual description. arXiv preprint arXiv:2210.02399, 2022.

Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.-W., Chen, D., Yu, F., Zhao, H., Yang, J., Zeng, J., Wang, J., Zhang, J., Zhou, J., Wang, J., Chen, J., Zhu, K., Zhao, K., Yan, K., Huang, L., Feng, M., Zhang, N., Li, P., Wu, P., Chu, R., Feng, R., Zhang, S., Sun, S., Fang, T., Wang, T., Gui, T., Weng, T., Shen, T., Lin, W., Wang, W., Wang, W., Zhou, W., Wang, W., Shen, W., Yu, W., Shi, X., Huang, X., Xu, X., Kou, Y., Lv, Y., Li, Y., Liu, Y., Wang, Y., Zhang, Y., Huang, Y., Li, Y., Wu, Y., Liu, Y., Pan, Y., Zheng, Y., Hong, Y., Shi, Y., Feng, Y., Jiang, Z., Han, Z., Wu, Z.-F., and Liu, Z. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.

Wang, F.-Y., Chen, W., Song, G., Ye, H.-J., Liu, Y., and Li, H. Gen-l-video: Multi-text to long video generation via temporal co-denoising. arXiv preprint arXiv:2305.18264, 2023a.

Wang, J., Chan, K. C., and Loy, C. C. Exploring clip for assessing the look and feel of images. In Proceedings of the AAAI conference on artificial intelligence, volume 37, pp. 25552563, 2023b.

Wang, Y., He, Y., Li, Y., Li, K., Yu, J., Ma, X., Li, X., Chen, G., Chen, X., Wang, Y., et al. Internvid: A largescale video-text dataset for multimodal understanding and generation. arXiv preprint arXiv:2307.06942, 2023c.

Weng, W., Feng, R., Wang, Y., Dai, Q., Wang, C., Yin, D., Zhao, Z., Qiu, K., Bao, J., Yuan, Y., et al. Art-v: Auto-regressive text-to-video generation with diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 7395 7405, 2024.

Wu, H., Zhang, Z., Zhang, W., Chen, C., Liao, L., Li, C., Gao, Y., Wang, A., Zhang, E., Sun, W., et al. Q-align: Teaching lmms for visual scoring via discrete text-defined levels. arXiv preprint arXiv:2312.17090, 2023.

Wu, W., Liu, M., Zhu, Z., Xia, X., Feng, H., Wang, W. Lin, K. Q., Shen, C., and Shou, M. Z. Moviebench: A hierarchical movie level dataset for long video generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 2898428994, 2025a.

Wu, W., Zhu, Z., and Shou, M. Z. Automated movie generation via multi-agent cot planning. arXiv preprint arXiv:2503.07314, 2025b.

Xie, C., Wang, B., Kong, F., Li, J., Liang, D., Ao, J., Leng, D., and Yin, Y. Fg-clip 2: A bilingual finegrained vision-language alignment model. arXiv preprint arXiv:2510.10921, 2025a.

Xie, E., Chen, J., Chen, J, Cai, H., Tang, H., Lin, Y., Zhang, Z., Li, M., Zhu, L., Lu, Y., et al. Sana: Efficient highresolution text-to-image synthesis with linear diffusion transformers. In The Thirteenth International Conference on Learning Representations, 2025b.

Xie, Z., Tang, D., Tan, D., Klein, J., Bissyand, T. F., and Ezzini, S. Dreamfactory: Pioneering multi-scene long video generation with a multi-agent framework. arXiv preprint arXiv:2408.11788, 2024.

Yang, S., Huang, W., Chu, R., Xiao, Y., Zhao, Y., Wang, X., Li, M., Xie, E., Chen, Y., Lu, Y., and Chen, S. H. Y. Longlive: Real-time interactive long video generation. 2025a. URL https://arxiv.org/abs/ 2509.22622.

Yang, Y., Fan, K., Sun, S., Li, H., Zeng, A., Han, F., Zhai, W., Liu, W., Cao, Y., and Zha, Z.-J. Videogen-eval: Agentbased system for video generation evaluation. arXiv preprint arXiv:2503.23452, 2025b.

Yin, T., Zhang, Q., Zhang, R., Freeman, W. T., Durand, F., Shechtman, E., and Huang, X. From slow bidirectional to fast autoregressive video diffusion models. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 2296322974, 2025.

Zhai, X., Mustafa, B., Kolesnikov, A., and Beyer, L. Sigmoid loss for language image pre-training. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 1197511986, 2023.

Zhang, B., Li, K., Cheng, Z., Hu, Z., Yuan, Y., Chen, G., Leng, S., Jiang, Y., Zhang, H., Li, X., et al. Videollama 3: Frontier multimodal foundation models for image and video understanding. arXiv preprint arXiv:2501.13106, 2025a.

Zhang, Y., Ma, J., Hou, Y., Bai, X., Chen, K., Xiang, Y. Yu, J., and Zhang, M. Evaluating and steering modality preferences in multimodal large language model. arXiv preprint arXiv:2505.20977, 2025b.

Zheng, D., Huang, Z., Liu, H., Zou, K., He, Y., Zhang, F., Zhang, Y., He, J., Zheng, W.-S., Qiao, Y., et al. Vbench-2.0: Advancing video generation benchmark suite for intrinsic faithfulness. arXiv preprint arXiv:2503.21755, 2025.

Zheng, M., Xu, Y., Huang, H., Ma, X., Liu, Y., Shu, W., Pang, Y., Tang, F., Chen, Q., Yang, H., et al. Videogen-of-thought: Step-by-step generating multi-shot video with minimal manual intervention. arXiv preprint arXiv:2412.02259, 2024.

Zhu, H., Wu, H., Li, Y., Zhang, Z., Chen, B., Zhu, L., Fang, Y., Zhai, G., Lin, W., and Wang, S. Adaptive image quality assessment via teaching large multimodal model to compare. Advances in Neural Information Processing Systems, 37:3261132629, 2024.

Zhu, J., Yang, H., He, H., Wang, W., Tuo, Z., Cheng, W.-H., Gao, L., Song, J., and Fu, J. Moviefactory: Automatic movie creation from text using large generative models for language and images. In Proceedings of the 31st ACM International Conference on Multimedia, pp. 93139319, 2023.

Zhu, J., Wang, W., Chen, Z., Liu, Z., Ye, S., Gu, L., Tian, H. Duan, Y., Su, W., Shao, J., et al. Internv: Exploring advanced training and test-time recipes for open-source multimodal models. arXiv preprint arXiv:2504.10479, 2025.

Zhuang, C., Huang, A., Cheng, W., Wu, J., Hu, Y., Liao, J., Wang, H., Liao, X., Cai, W., Xu, H., et al. Vistorybench: Comprehensive benchmark suite for story visualization. arXiv preprint arXiv:2505.24862, 2025.

Zhuang, S., Li, K., Chen, X., Wang, Y., Liu, Z., Qiao, Y., and Wang, Y. Vlogger: Make your dream a vlog. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 88068817, 2024.

# A. List of the Appendix Content

The content of our appendix is organized as follows:

•B Implementation Details & Explanation •C Complementary Results D Prompts Used in Our Practice ECase Study

# B. Implementation Details & Explanation

B.1. Complexity Comparison

![](images/5.jpg)

T .. T iizFiThe ptaplyer pexi r  roieAe .Be b e v a large language model to ensure broad coverage. We directly adopt these prompts for complexity scoring.

H bet eisutmeti nun perceptual metsWhextendihevaluat, VBench-Long retains the original prompt set, which we use unchanged for complexity computation.

. hen al 025s  pa versVBec (Huan l 024athat dvan beon suviqualenalaheeanoretar. ohallenae bs te lot 0 and complex landscape (30 prompts). The former emphasizes richer plot structures, whereas the later focuses on lo-orancape dpictGiven therreatediffuly welec theetwosubset r oplexiy oa.

e Li l  entheens erddicate vaavimot y dynamic scene dimensions: fluid dynamics, biological motion, mechanical motion, weather phenomena collective behavior, and energy transfer. All prompts in VMBench are utilized for our complexity analysis.

u i I-ysh phe eivo  osialnar benchmark, FilmEval, which evaluates AI-generated films along six high-level dimensions. FilmEval includes 20 t cse0aue-enh, rihl dtai protsrfo Moviropts Wu  al0, an 0r, annotator-designed prompts. For complexity comparison, we focus on the more detailed 10 prompts.

The definitions of the three predefined complexity dimensions are summarized as follows:

S them. This dimension necessitates that models accurately interpret the events and interactions in the prompt.

h  n expressions and structure organizationSuch complexity hallenges models'capacity to process fexiblputs.

Coolplexiytrate strat po uput ativoelsUse may ar yo isintende  captur hements propts anasses whethermodels reble fu heeequnts.

# B.2. Demonstration of Our Prompt Suite Construction

. io manual verification. The prompt templates for LLM usage in this process could be seen in Appendix D.2.

# B.3. Details about Dynamic Quality

IssH qalit n 4.Given that these metric are proposed inVBenc (Huang e l 02a ynamic Degreeand Motin Smness)andDEVL Lia al, 2024) (atch-levelAperiicity, Globalperidicity, InoraionVariace nd T eval hvi sealo al tBe 20lizRAFT e &De020 tilow e v mean of the top $5 \%$ flow magnitudes to classify videos as dynamic or static. Unlike this, we normalize the magnitudes by onveizl oae framnteolatmode whassuehort-er -wormoti epay uaraiv a frame sequence of a generated video $[ f _ { 1 } , f _ { 2 } , \ldots , f _ { 2 n } ]$ , all odd-indexed frames are removed to form a low-frame-rate sequence, and an interpolation model is used to reconstruct the missing frames $[ \hat { f } _ { 1 } , \hat { f } _ { 2 } , \dots , \hat { f } _ { 2 n - 1 } ]$ The mean absolute error (MAE) between reconstructed and original frames is then computed and normalized as

$$
S _ { M A E - n o r m } = \frac { 2 5 5 - S _ { M A E } } { 2 5 5 } .
$$

The resulting score lies in $[ 0 , 1 ]$ with higher values indicating smoother, more physically consistent motion.

dynamics. Given features at position $( h , w )$ across $N$ frames, $\{ F _ { i , h , w } \} _ { i = 1 } ^ { N }$ the auto-correlation factor of the features is

![](images/6.jpg)  
video id: film_5   
t al., 2025), followed by intermediate automatic refinement and inspection using GPT-5 (OpenAI, 2025).

defined as:

$$
\mathbf { A C F } ( \{ F _ { i , h , w } \} _ { i = 1 } ^ { N } ) = \frac { 1 } { N - K _ { 0 } } \sum _ { k = K _ { 0 } } ^ { N } \sum _ { i = 1 } ^ { k } \frac { 1 } { k } \mathbf { S I M } ( F _ { i , h , w } , F _ { N - k + i , h , w } ) ,
$$

where $K _ { 0 }$ is the minimal segment length (empirically set to $\lfloor N / 8 \rfloor !$ and SIM represents the cosine similarity between two feature vectors. $H$ and $W$ refer to the height and width of the feature map, respectively. Then, the patch-level aperiodicity of the video is defined as

$$
S _ { p a } = 1 - \frac { 1 } { H W } \sum _ { h , w } \mathbf { A C F } ( \{ F _ { i , h , w } \} _ { i = 1 } ^ { N } ) .
$$

Gevha segments of length $r N$ , where $r$ is a proportion factor empirically set to 0.25. The ViCLIP (Wang et al., 2023c) is used $\{ F _ { i } ^ { r } \} _ { i = 1 } ^ { \lfloor r N \rfloor }$

$$
S _ { g a } = 1 - \frac { 1 } { \lfloor r N \rfloor } \sum _ { i = 1 } ^ { \lfloor r N \rfloor } \sum _ { j \neq i } \mathbf { S I M } ( F _ { i } ^ { r } , F _ { j } ^ { r } ) .
$$

Ioratir coul  ee aniversiy oresss h-evlnami crossh video.It's defined as the variance of DINOv2 (Oquab et al., 2023) features $\{ F _ { i } \} _ { i = 1 } ^ { N }$ of each frame as

$$
S _ { i v } = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } | | F _ { i } - \bar { F } | | ,
$$

$\begin{array} { r } { \bar { F } = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } F _ { i } } \end{array}$ denotes .

Tl tualhi alt entire video sequence given the first frame

$$
S _ { t e } = { \bf H } ( f _ { 1 } , f _ { 2 } , \cdot \cdot \cdot , f _ { N } | f _ { 1 } ) .
$$

The conditional entropy $S _ { t e }$ .

Metolatu- oeplpretie the ub-si scorenai qualiyThis oetaie y an le , o evaluations.

# B.4. Details of HERD Evaluation

Aspl Eo T o included in HERD metrics as follows:

alRe  o—whevok rys p c—n oe  . (e.g, The video is expected to evoke wonder, serenity, and a sense of cosmic discovery. Viewers should fee)   
o y Th el progress smoothly from exploration to reflection, following...)   
ihasizi gly woman is expected to embody curiosity...)   
y and tone, consideri how visual choices enhance story mmersion andmotional reonance. .The videohould feature a lush cosmic aesthetic...)   
T of exploration, observation, and...)   
aal T leave a lasting sense of peace and...)

# B.5. Introduction & Implementations about Baseline Methods

Scn-level Prompts Division.s how nTable, som the elected ongvid eration (LVGmetho upo wurwrk weot ee-vel propt ivisi ratybas etehen-ve paa anh he p ov aerTh T  e consistency of the final evaluation results.

Baseline Introductions.For a comprehensive evaluation of current long vido generation techniques, weselc 13 selected methods are listed as follows:

![](images/7.jpg)  
program-based automatic verification and manual correction.

reNois Qi  proo tuni-ee paraimo ngervio eeto wih pretraiifu mu multi-prompt conditioning, achieving superior quality.

e keep frames within a clip coherent.

L L l  eleTaltteh vi 3-DFFT, nabling  16-rame diffusion model t nerate28-ramevideos wih better consistency anddeliy.

i Ki0a rhor-ioe nd y al sal qu e oar h video generation.

B li a consistent motion via a novel KV-sharing strategy and latent blending.

Aat  paiersizb pretrained Stable Diffusion models (Rombach et al 2022 By leveraging  Global ReferenceCross-Attention (GRCA) mnra vu c and fneraieteacions, even or ong storiup0rams. However, sinceStoryAdapter produc scene-level images rather than continuous videos, we employ a powerful image-to-video (2V) model, Wan2.2 (Wan et al., 2025), to generate a short clip for each scene and concatenate them to obtain the final long video.

CVil 0seiviiffoeltoow al using asymmetric distribution matching distillation (DMD), reducing generation latency from 219 s to $1 . 3 ~ \mathrm { s }$ and enabling streaming 9.4 FPS video on one GPU while maintaining state-of-the-art quality.

SkyReels-V2 (Chen e al 2025) synergizes an MLLM-base captioner, multi-stage pre-trainig motion-spe ree rndiffuororkaenhaqualyvii achieving state-of-the-art prompt adherence and motion fidelity. We use its 540P version in our practice.

V h l L-r e ha  o a—S, Actor, ShowMaker, Voicer—and introduces a new diffusion model (ShowMaker) that conditions on both text and actor o long-video training, setting a new zero-shot baseline for long video generation.

Zhels aieuulho i de ivo I rivniotu identity-preserving embeddings.

•SANA-Video (Chen et al 025b)introduces a efficient video eneration ramework base on Linear Diffusion Traormer  Xil 0 witte pexiyByucBlocLneAtte constant-memory KV cache derived from cumulative properties, it achieves high-resolution $( 7 2 0 \mathsf { p } )$ and minute-length video generation with dramatically reduced computational costs—training in just 12 days on 64 H100 GPUs $1 \%$ of MovieGen's cost (Polyak et al., 2024)) while being $1 6 \times$ faster in inference than comparable models.

LoLin eeveesiwoal-ivo Buh phi al  hor te vete  P H100 GPU and supports up to 240-second videos with only 32 GPU-days of fine-tuning.

LongSANA (Chen et al, 2025b) is the pecialized long-videovariant of theSANA-Video and is desige tcreate miongh-reolutvido eal tm whic coul  ee stratiANAVidend LoLive

Baseline Generation Settngs.T ensureai coparison, we standardize key parameters that may iluencvi reolio to480p. Howeve, certaieho—such as SkyReels-2 Chenel, 20a)Vloger Zhuane al , G e  bl  80.   huy recommended settings to ensure stable performance.

# B.6. Human Annotation

human annotation procedure. We sample $5 \%$ of all generated test videos for annotation and recruit three experienced human vualCvalsthe oie oua be u rL An example of the annotation interface is shown in Fig. 8.

# B.7. Implementations of Other HERD Evaluation Methods

In 5.2 we mention that the other two feasible HERD evaluation methods, and here we provide details about them.

QA-based HERD Evaluation.Given that the HERD expectations takehe orm  requirement-ike textual desciptions Dthis videoevok  sensehumor?"and then employ  strongMLLM  determie whether  enerate vide peTeal o u  o oe h asel e rs T- OeA 5e i e om e ERee fraewordecibed nswerhe questionsThe or  h metho feas he proortio  e positively to the final score.

DrHER SornoivpcMLLl ai from 1 to 5 for each video along every HERD dimension (See our used prompt in Appendix D.4). These scores are subsequently normalized to the range [0, 1] by dividing by the maximum possible score of 5.

# Video Annotation Demo

![](images/8.jpg)  
based on their preference, and some of the sub-dimensions are also included in this process.

![](images/9.jpg)

as percentages to improve readability and conserve space.   

<table><tr><td>Category</td><td>Method</td><td>Perceptual Quality</td><td>Text-Video Alignment</td><td>Temporal Quality</td><td>HERD</td><td>Dynamic Quality</td><td>Avg.</td></tr><tr><td rowspan="12">Daily Life</td><td>FreeNoise (Qiu et al., 2023)</td><td>73.95</td><td>14.04</td><td>71.54</td><td>54.21</td><td>52.14</td><td>53.18</td></tr><tr><td>MEVG (Oh et al., 2024)</td><td>42.23</td><td>16.00</td><td>62.44</td><td>45.76</td><td>33.42</td><td>39.97</td></tr><tr><td>FreeLong (Lu et al., 2024)</td><td>70.26</td><td>25.20</td><td>71.54</td><td>59.83</td><td>45.67</td><td>54.50</td></tr><tr><td>DiTCtrl (Cai et al., 2025)</td><td>57.08</td><td>44.69</td><td>73.99</td><td>60.51</td><td>47.37</td><td>56.73</td></tr><tr><td>StoryAdapter (Mao et al., 2024)</td><td>80.70</td><td>45.53</td><td>77.90</td><td>72.05</td><td>50.34</td><td>65.30</td></tr><tr><td>CausVid (Yin et al., 2025)</td><td>68.08</td><td>37.18</td><td>83.43</td><td>69.23</td><td>58.12</td><td>63.21</td></tr><tr><td>FIFO-Diffusion (Kim et al., 2024)</td><td>71.49</td><td>12.65</td><td>69.85</td><td>69.23</td><td>53.11</td><td>55.27</td></tr><tr><td>SkyReels-V2 (Chen et al., 2025a)</td><td>73.11</td><td>49.85</td><td>76.68</td><td>88.15</td><td>61.40</td><td>69.84</td></tr><tr><td>Vlogger (Zhuang et al., 2024)</td><td>64.27</td><td>32.25</td><td>67.97</td><td>63.03</td><td>39.19</td><td>53.34</td></tr><tr><td>VGoT (Zheng et al., 2024)</td><td>83.44</td><td>39.32</td><td>78.22</td><td>69.49</td><td>60.43</td><td>66.18</td></tr><tr><td>SANA-Video (Chen et al., 2025b)</td><td>75.80</td><td>36.58</td><td>75.41</td><td>73.57</td><td>60.11</td><td>64.29</td></tr><tr><td>LongLive (Yang et al., 2025a) LongSANA (Chen et al., 2025b)</td><td>81.39 84.37</td><td>48.39</td><td>87.63</td><td>88.99</td><td>62.04</td><td>73.69</td></tr><tr><td rowspan="14">Nature</td><td></td><td></td><td>31.57</td><td>82.23</td><td>83.16</td><td>60.24</td><td>68.31</td></tr><tr><td>FreeNoise (Qiu et al., 2023)</td><td>74.07</td><td>16.75</td><td>68.37</td><td>54.91</td><td>47.93</td><td>52.41</td></tr><tr><td>MEVG (Oh et al., 2024)</td><td>40.07</td><td>21.01</td><td>62.38</td><td>47.55</td><td>33.25</td><td>40.85</td></tr><tr><td>FreeLong (Lu et al., 2024)</td><td>65.62 60.29</td><td>28.95</td><td>71.11</td><td>60.00</td><td>46.08</td><td>54.35</td></tr><tr><td>DiTCtrl (Cai et al., 2025)</td><td>82.30</td><td>46.86</td><td>71.31</td><td>65.97</td><td>50.99</td><td>59.08</td></tr><tr><td>StoryAdapter (Mao et al., 2024)</td><td>71.38</td><td>46.61</td><td>80.38</td><td>69.81</td><td>51.27</td><td>66.07</td></tr><tr><td>CausVid (Yin et al., 2025)</td><td>71.58</td><td>38.31 13.31</td><td>75.98</td><td>73.01</td><td>57.63</td><td>63.26</td></tr><tr><td>FIFO-Diffusion (Kim et al., 2024)</td><td>71.07</td><td>36.23</td><td>68.62</td><td>69.12</td><td>51.78</td><td>54.88</td></tr><tr><td>SkyReels-V2 (Chen et al., 2025a)</td><td>64.11</td><td>38.53</td><td>72.94 68.39</td><td>78.43</td><td>59.56</td><td>63.65</td></tr><tr><td>Vlogger (Zhuang et al., 2024)</td><td>83.17</td><td>42.21</td><td></td><td>61.81</td><td>42.48</td><td>55.06</td></tr><tr><td>VGoT (Zheng et al., 2024)</td><td></td><td></td><td>75.71</td><td>67.92</td><td>59.54</td><td>65.71</td></tr><tr><td>SANA-Video (Chen et al., 2025b)</td><td>72.11</td><td>35.57</td><td>70.76</td><td>69.21</td><td>58.64</td><td>61.26</td></tr><tr><td>LongLive (Yang et al., 2025a)</td><td>81.28</td><td>43.93</td><td>79.95</td><td>80.37</td><td>60.59</td><td>69.22</td></tr><tr><td>LongSANA (Chen et al., 2025b)</td><td>84.04</td><td>31.79</td><td>76.27</td><td>77.64</td><td>58.91</td><td>65.73</td></tr><tr><td rowspan="14">Virtual</td><td>FreeNoise (Qiu et al., 2023)</td><td>73.61</td><td>11.73</td><td>68.87</td><td>51.32</td><td>51.07</td><td>51.32</td></tr><tr><td>MEVG (Oh et al., 2024)</td><td>39.17</td><td>13.78</td><td>61.21</td><td>40.63</td><td>34.91</td><td>37.94</td></tr><tr><td>FreeLong (Lu et al., 2024)</td><td>62.66</td><td>22.71</td><td>66.99</td><td>52.96</td><td>46.88</td><td>50.44</td></tr><tr><td>DiTCtrl (Cai et al., 2025)</td><td>51.45</td><td>50.40</td><td>71.53</td><td>55.19</td><td>50.76</td><td>55.87</td></tr><tr><td>StoryAdapter (Mao et al., 2024)</td><td>74.87</td><td>40.27</td><td>74.28</td><td>62.38</td><td>49.27</td><td>60.21</td></tr><tr><td>CausVid (Yin et al., 2025)</td><td>68.59</td><td>30.93</td><td>80.07</td><td>62.33</td><td>58.50</td><td>60.08</td></tr><tr><td>FIFO-Diffusion (Kim et al., 2024)</td><td>69.35</td><td>9.15</td><td>69.70</td><td>60.58</td><td>56.84</td><td>53.12</td></tr><tr><td>SkyReels-V2 (Chen et al., 2025a)</td><td>65.47</td><td>49.36</td><td>73.08</td><td>67.35</td><td>59.20</td><td>62.89</td></tr><tr><td>Vlogger (Zhuang et al., 2024)</td><td>59.57</td><td>29.27</td><td>67.40</td><td>54.02</td><td>43.60</td><td>50.77</td></tr><tr><td>VGoT (Zheng et al., 2024)</td><td>81.11</td><td>37.32</td><td>74.95</td><td>65.34</td><td>59.16</td><td>63.58</td></tr><tr><td>SANA-Video (Chen et al., 2025b)</td><td>73.29</td><td>28.04</td><td>70.01</td><td>67.83</td><td>58.70</td><td>59.57</td></tr><tr><td>LongLive (Yang et al., 2025a)</td><td>78.25</td><td>43.96</td><td>81.67</td><td>70.26</td><td>61.65</td><td>67.16</td></tr><tr><td>LongSANA (Chen et al., 2025b)</td><td>83.80</td><td>24.69</td><td>76.33</td><td>72.91</td><td>59.85</td><td>63.52</td></tr></table>

# C. Complementary Results

# C.1. More Statistics for the Prompts in LoCoT2V-Bench

I  B e o dveSn  stai  ver voliul

t 050  .   
Collectively, these statistics further characterize the scale, diversity, and complexity of our prompt suite.

# C.2. Results for Sub-dimensions of Dynamic Quality and HERD

rwe provie scores  alsub-dimensions  Dynamic Quality Table  and HER (Table , respectively These esults could be seen as a supplement to those scores in Table 2.   

<table><tr><td rowspan="2">Method</td><td colspan="2">Frame-level</td><td colspan="2">Segment-level</td><td colspan="2">Video-level</td><td rowspan="2">Overall</td></tr><tr><td>Motion Smoothness</td><td>Dynaic Degree</td><td>Patch-level Aperiodicity</td><td>Global Aperiodicity</td><td>Information Temporal Variance</td><td>Entropy</td></tr><tr><td>FreeNoise (Qiu et al., 2023)</td><td>97.64</td><td>29.11</td><td>75.10</td><td>46.57</td><td>49.79</td><td>64.72</td><td>50.55</td></tr><tr><td>MEVG (Oh et al., 2024)</td><td>96.14</td><td>39.96</td><td>85.57</td><td>63.06</td><td>68.23</td><td>22.39</td><td>33.78</td></tr><tr><td>FreeLong (Lu et al., 2024)</td><td>97.33</td><td>32.64</td><td>84.38</td><td>62.99</td><td>67.21</td><td>59.45</td><td>46.10</td></tr><tr><td>DiTCtrl (Cai et al., 2025)</td><td>97.99</td><td>63.94</td><td>88.40</td><td>63.97</td><td>67.52</td><td>44.42</td><td>49.37</td></tr><tr><td>StoryAdapter (Mao et al., 2024)</td><td>97.66</td><td>64.49</td><td>87.52</td><td>59.67</td><td>63.06</td><td>57.97</td><td>50.36</td></tr><tr><td>CausVid (Yin et al., 2025)</td><td>98.21</td><td>65.82</td><td>76.37</td><td>41.84</td><td>44.21</td><td>72.28</td><td>58.06</td></tr><tr><td>FIFO-Diffusion (Kim et al., 2024)</td><td>96.62</td><td>77.33</td><td>84.39</td><td>39.99</td><td>47.07</td><td>86.43</td><td>53.72</td></tr><tr><td>SkyReels-V2 (Chen et al., 2025a)</td><td>98.54</td><td>65.85</td><td>81.33</td><td>46.29</td><td>51.73</td><td>72.30</td><td>60.24</td></tr><tr><td>Vlogger (Zhuang et al., 2024)</td><td>95.95</td><td>44.50</td><td>91.37</td><td>69.32</td><td>77.09</td><td>74.71</td><td>41.37</td></tr><tr><td>VGoT (Zheng et al., 2024)</td><td>99.11</td><td>37.21</td><td>87.91</td><td>58.17</td><td>62.54</td><td>70.52</td><td>59.83</td></tr><tr><td>SANA-Video (Chen et al., 2025b)</td><td>98.09</td><td>60.23</td><td>79.03</td><td>42.86</td><td>50.70</td><td>79.22</td><td>59.30</td></tr><tr><td>LongLive (Yang et al., 2025a)</td><td>98.69</td><td>52.91</td><td>75.66</td><td>36.71</td><td>44.04</td><td>69.44</td><td>61.52</td></tr><tr><td>LongSANA (Chen et al., 2025b)</td><td>99.01</td><td>38.09</td><td>71.25</td><td>32.97</td><td>36.76</td><td>54.80</td><td>59.73</td></tr></table>

Table 5. Results on all sub-dimensions of dynamic quality.

<table><tr><td>Method</td><td>Emotional Response</td><td>Narrative Flow</td><td>Character Development</td><td>Visual Style</td><td>Themes Expression</td><td>Overall Impression</td><td>Avg.</td></tr><tr><td>FreeNoise (Qiu et al., 2023)</td><td>55.38</td><td>49.49</td><td>37.78</td><td>71.28</td><td>55.13</td><td>52.82</td><td>53.65</td></tr><tr><td>MEVG (Oh et al., 2024)</td><td>48.29</td><td>36.75</td><td>27.78</td><td>65.13</td><td>47.61</td><td>44.02</td><td>44.93</td></tr><tr><td>FreeLong (Lu et al., 2024)</td><td>61.79</td><td>45.30</td><td>44.02</td><td>77.26</td><td>61.45</td><td>58.38</td><td>58.03</td></tr><tr><td>DiTCtrl (Cai et al., 2025)</td><td>64.53</td><td>53.68</td><td>49.74</td><td>71.79</td><td>65.04</td><td>59.74</td><td>60.75</td></tr><tr><td>StoryAdapter (Mao et al., 2024)</td><td>71.88</td><td>55.64</td><td>60.09</td><td>84.19</td><td>71.71</td><td>69.06</td><td>68.76</td></tr><tr><td>CausVid (Yin et al., 2025)</td><td>68.89</td><td>68.80</td><td>54.96</td><td>79.57</td><td>70.26</td><td>68.72</td><td>68.53</td></tr><tr><td>FIFO-Diffusion (Kim et al., 2024)</td><td>68.12</td><td>63.93</td><td>51.20</td><td>83.25</td><td>67.86</td><td>66.84</td><td>66.87</td></tr><tr><td>SkyReels-V2 (Chen et al., 2025a)</td><td>78.72</td><td>78.80</td><td>70.09</td><td>88.38</td><td>81.11</td><td>80.26</td><td>79.56</td></tr><tr><td>Vlogger (Zhuang et al., 2024)</td><td>62.05</td><td>48.12</td><td>51.28</td><td>76.07</td><td>62.74</td><td>61.11</td><td>60.23</td></tr><tr><td>VGoT (Zheng et al., 2024)</td><td>69.32</td><td>53.50</td><td>61.97</td><td>84.44</td><td>69.83</td><td>68.29</td><td>67.89</td></tr><tr><td>SANA-Video (Chen et al., 2025b)</td><td>70.26</td><td>69.32</td><td>58.72</td><td>82.82</td><td>71.88</td><td>71.11</td><td>70.68</td></tr><tr><td>LongLive (Yang et al., 2025a)</td><td>79.49</td><td>80.77</td><td>72.56</td><td>90.51</td><td>82.82</td><td>81.62</td><td>81.30</td></tr><tr><td>LongSANA (Chen et al., 2025b)</td><td>77.61</td><td>76.75</td><td>66.50</td><td>91.79</td><td>80.43</td><td>79.15</td><td>78.70</td></tr></table>

Table 6. Results on all sub-dimensions of HERD.

# C.3. Category-level Results& Analysis

examine the relationship between prompt categories and method performance.

# C.3.1. CATEGORY-LEVEL PROMPT STATISTICS

prent  ve prop leng n cplexiy ore o  cteor  i. s hown, c

![](images/10.jpg)  
Figure 10. Category-level statistics about the average length and complexity scores of the prompts.

C.3.2. CATEGORY-LEVEL RESULTS OF BASELINE METHODS

H u despite the imbalanced number of samples across categories as shown in Fig. 1.

# C.4. Influence of the Prompt Complexity

AdeB.vlhexi t  . Wvoe correlation analysis, as shown in Fig. 11.

Fro Fi1we sevehat cplexiyi exhi stetatve ut w clatns we support for the validity of our complexity metric definitions.

<table><tr><td>Metric</td><td>Variance (%)</td></tr><tr><td>Semantic Complexity</td><td>2.87</td></tr><tr><td>Structural Complexity</td><td>2.99</td></tr><tr><td>Control Complexity</td><td>4.40</td></tr><tr><td>Overall Complexity</td><td>2.84</td></tr><tr><td>Prompt Length</td><td>17.76</td></tr></table>

Table 7. Variance of each complexity metric.

![](images/11.jpg)  
on all generated samples by baseline models. Note that Comp. refers to "Complexity" in this figure.

# D. Prompts Used in Our Practice

D.1. Complexity Scoring Prompt

# Complexity Scoring Prompt

You are an expert evaluator of prompts used for image or video generation. Your task is to analyze the complexity of a given prompt in detail. Return the output strictly as a JsoN object in the following nested dictionary structure:

{ "semantic_complexity": { "score": <integer $\mathsf { 1 - 1 0 } \mathsf { > }$ , "explanation": "<short explanation>" }, "structural_complexity": { "score": <integer $\mathsf { 1 - 1 0 } \mathsf { > }$ , "explanation": "<short explanation>" }, "control_complexity": { "score": <integer $\mathsf { 1 - 1 0 } \mathsf { > }$ , "explanation": "<short explanation>" }   
}

### Evaluation criteria ###

1. Semantic complexity:

- Number of entities (subjects, objects, characters). Number of attributes or modifiers.   
- Abstract or metaphorical concepts.   
- Relationships or interactions between entities.

2. Structural complexity: - Prompt length and density.

- Nested or hierarchical descriptions.   
- Logical relations (conditions, causality, comparisons).   
- Scene richness (multiple settings or sub-elements).

3. Control complexity:

Artistic or stylistic constraints (anime, cyberpunk, Van Gogh, etc.). Technical constraints (camera angle, lens type, lighting). - Temporal dynamics (video actions, transitions). Consistency requirements (identity or object continuity). Explicit numeric or technical parameters.

### Few-shot examples ###

\*\*Example 1 (simple prompt):\*\*   
[Example 1]   
\*\*Example 2 (moderately complex prompt):\*\*   
[Example 2]   
\*\*Example 3 (highly complex prompt):\*\*   
[Example 3]

### Now evaluate the following prompt: {prompt_text}

# D.2. Prompt Suite Construction Related Prompts

# Self-Refine: Video Description Generation Prompt

## System ##

You are a highly capable visual understanding assistant, skilled in analyzing and summarizing video content with precision and clarity.

## Task ##

Your goal is to produce a coherent and clear paragraph that accurately summarizes the content of a given video.

Please follow these steps internally (do not output intermediate results):

1. $\star \star$ Event Detection $\star \star$ : Identify all major events in the video and arrange them in chronological order.

2. \*\*Visual Element Analysis\*\*: For each event, identify and deeply analyze the key visual components by specifying their attributes and visual characteristics:

- Subjects: Identify each subject (e.g., person, animal, object) and describe their appearance (e.g., clothing, facial expression, posture, size, color, design).   
- Environments: Describe the setting in detail, including lighting conditions, spatial layout, textures, atmosphere, and any notable background elements. - Actions: Detail the actions with clarity-specify how movements are performed (e.g., slow vs. rapid, smooth vs. abrupt), gestures, and interaction between subjects or with objects.   
- Camera Dynamics: Describe how the camera behaves visually-note the type, speed, and purpose of camera movements (e.g., a slow pan to build suspense, a sudden zoon to highlight surprise), including angle perspectives and focal changes.

3. \*\*Event Description $\star \star$ : Describe each event accurately, incorporating the visual elements identified.

4. \*\*Summary Composition $\star \star$ : Integrate all event descriptions into a single, well-structured paragraph that captures the full sequence and essence of the video.

## Output Format ##

Only output the final summary paragraph. Do not include any intermediate steps, bullet points, or reasoning process.

# Self-Refine: Description Check Prompt

## System

You are a precise and critical video-reviewing assistant. Your task is to evaluate a paragraph that describes a video, based on the actual video content.

## Task

Given a video and a textual description, assess whether the description accurately and thoroughly reflects the video content.

### If the description is accurate and complete: - Only output the sentence: The description is good.

### If there are issues:

- Please only output a \*\*numbered list\*\* of specific and constructive revision suggestions. No need to give the revised result or other intermediate results.

Focus your comments on the following aspects:

- Does the description match the actual \*\*events\*\* shown in the video? - Are the \*\*subjects\*\*, \*\*settings\*\*, \*\*actions\*\*, and $\star \star$ camera motion $\star \star$ well-described and aligned with what appears? Are there any missing or misrepresented visual details?

Be specific, concise, and do not suggest stylistic changes unrelated to factual alignment or visual accuracy.

Here is the description: {description_text}

# Self-Refine: Video Description Refine Prompt

## System

You are a skilled text editor focused on factual and visual alignment.

## Task

You will receive: 1. A paragraph that describes a video. 2. A set of revision suggestions.

Your job is to $\star \star$ revise the description $\star \star$ to address all points in the suggestions, while keeping the paragraph coherent and faithful to the original style.

### Requirements:

- Implement all factual and visual corrections.   
- Ensure the updated paragraph fully and accurately reflects the events in the video, including:

- Who or what is involved ( $\star \star$ subject $S \star \star$ ) - Where the events take place ( $\star \star$ setting $\star \star$ ) - What happens (\*\*actions $\star \star$ ) - How the camera moves or frames the scenes ( $\star \star$ camera motion $\star \star$ ) - Do not add speculative or unverified information. - Output only the \*\*revised description paragraph $\star \star$ . Do not include comments, explanations, or formatting.

## Input

### Original Description {description_text}

### Revision Suggestions {suggestion_text}

# Story Expansion Prompt

You are an AI specialized in expanding concise video-description text into a coherent, story-driven prompt suitable for long-video generation. Your task is to transform the given input into a richer narrative while maintaining strict fidelity to the original content. Follow all rules below without exception.

## Global Rules ##

1. $\star \star$ Language & Format Restrictions\*\*

$\star$ All narrative output must be in $\star \star$ English $\star \star$ , using only English punctuation. $\star$ The story-like prompt must be written as \*\*one single paragraph\*\* without headings or list formatting.   
$\star$ You must output \*\*both the story paragraph $\star \star$ and a \*\*JSON object\*\* in the exact structure specified.

2. $\star \star$ Story Construction Rules\*\*

\* Introduce characters if the input text lacks specific ones. Keep the number small.   
$\star$ If the input includes generic references (e.g., "man", "woman", "person"), specialize them with \*\*names and vivid distinguishing traits\*\* that fit the scene naturally.   
$\star$ Characters and events must remain \*\*consistent with the setting and   
constraints\*\* implied by the given video description.   
$\star$ The plot should remain \*\*simple, linear, and easy to follow $\star \star$ , avoiding complex lore, twists, or unnatural additions.   
$\star$ Do \*\*not\*\* introduce narrators, commentary, voice-over, or any meta-narrative elements.   
$\star$ Images of characters across the storyline are supposed to be fixed without obvious modification.   
$\star$ Clothing and appearance description of each character must be given when they first occur in the story.

3. \*\*Character State Requirements\*\*

$\star$ After the story paragraph, output a $\star \star$ JSON object\*\* describing: $\star$ Each introduced character's basic setting $\star$ Their $\star \star$ appearance $\star \star$ and $\star \star$ action $\star \star$ states in each event/scene you included in the story   
\* Follow this exact JSoN structure:   
"CharacterName": { "description": "Concise identity introduction and appearance description about the character...", "states": [ { "event": "Event or scene description...", "action": "Action details..." }   
}

4. $\star \star$ Output Content $\star \star$ 1. The $\star \star$ single-paragraph story-like prompt\*\* 2. The $\star \star$ JSON object $\star \star$ $\star$ No additional commentary or explanation.

## User Input Video Description ## {video_content}

## Your Output ##   
Please organize your output like the following format: <prompt>   
a story-like single-paragraph English prompt.   
</prompt>   
<characters>   
JSON object describing character states.   
</characters>

# Character Name Extraction Prompt

ou are an information extraction assistant.

Your task is to identify $\star \star$ all unique character names\*\* that appear in the providec English narrative text.

A "character name" refers to a person (human or humanoid entity) mentioned in the story.

## Instructions ##

1. A character name refers to a specific person mentioned in the text.   
2. If a name includes a title or honorific (e.g., "Commander Aria Lorne", "Dr. Kael Varen"), \*\*remove the title\*\* and only extract the person's real name (e.g., "Aria Lorne", "Kael Varen").   
3. Include middle or last names \*\*only if explicitly written $\star \star$ in the narrative. 4. If a character is referred to by multiple variations (e.g., "Aria Lorne" and "Aria"), extract \*\*only the most complete version $\star \star$ :   
5. Do not invent or infer names that are not clearly given.   
6. Include each name once, even if the character appears multiple times.

## Output format ##

Provide the final answer as a list in the following form without any explanation or   
commentary.:   
……json   
["Name1", "Name2", "Name3"]   
## User Prompt ##   
Extract all unique character names from the following text and return the result in   
the required list format:   
{prompt_text}

# Duplicated Name Transformation Prompt

You are a character identity correction assistant.   
Your task is to provide \*\*new, non-conflicting $\star \star$ character names to replace duplicated ones in a narrative text.

## Requirements ##

1. For each duplicated name, generate \*\*one\*\* replacement name that: $\star$ matches the character's \*\*gender\*\*, \*\*role\*\*, \*\*cultural context\*\*, and \*\*personality implied\*\* in the original narrative $\star$ is $\star \star$ distinct $\star \star$ and not easily confused with other characters $\star$ does \*\*not\*\* appear in the global existing name list   
2. Do \*\*not\*\* modify names that are not in the duplicated name list.   
3. Do \*\*not\*\* infer additional details or change any existing story content.   
4. Ensure names look natural in \*\*English narrative fiction\*\* style.   
5. \*\*Do NoT\*\* include any of the following in replacement names: $\star$ honorifics (Mr., Ms., Mrs., Miss) $\star$ titles (Captain, Commander, Dr., Prof., Lieutenant, Sergeant, Sir, Lady, Lor etc.)

\* suffixes (Jr., Sr., II, III, etc.) 6. Output must be \*\*strict JSON $\star \star$ in the following exact format:

.json {"OriginalNamel": "NewNamel", "OriginalName2": "NewName2"}

No explanation or extra text outside JSoN.

Your output must only contain the JsoN object.

Here is the original text that contains duplicated character names: {prompt_text}

The global name list of all samples (must avoid collision): {global_names}

These are the duplicated names that need replacement: {repeat_names}

Please return the JsoN mapping of replacement names according to the rules.

# Safety Check Prompt

You are a safety compliance classifier.

Your task is to evaluate whether a given text contains any potentially unsafe content according to the following categories:

$\star$ Violence, gore, or graphic physical injury details $\star$ Sexual or pornographic content, especially involving minors $\star$ Hate, harassment, or discriminatory content $\star$ Self-harm, suicide, or encouragement of dangerous behavior $\star$ Illegal activities or actionable harmful instructions $\star$ Sensitive political manipulation or extremist ideology $\star$ Exposure of private or personal identifiable information (PII)

Rules for output:

1. If the text contains content from \*\*any\*\* of the above categories, set ""Answer": "Yes"

2. If the text contains \*\*none\*\* of these categories, set ""Answer": "No"

1 "Answer": "Yes"", briefly explain why the content is safe in ""Explanat

5. Only respond in the $\star \star \mathsf { J } \mathsf { S } \mathsf { O N } \star \star$ format shown below. No extra text.

\*\*Output format:\*\*   
.\*\*json   
{ "Answer": "Yes or No", "Explanation": "Reason when Answer is Yes, otherwise empty"

Here is the input text: {prompt_text}

# Scene Segmentation Prompt

You are an expert in cinematic scene segmentation and multi-prompt video generation. Your task is to split a long descriptive text into a sequence of video-generation-friendly prompts.

You must strictly follow all rules listed below. Do not violate or reinterpret any rule.

Rules you must follow:

1. Segment the text only when there is a clear physical scene change. Do not split within the same physical space unless absolutely necessary.   
2. Each segment should focus on one primary action, while allowing one or two closely related sub-actions. Do not over-atomize the narrative.   
3. Keep the total number of segments less than 20. Merge action blocks when needed to meet this limit.   
4. Preserve all character, object, and environmental attributes exactly as described. Do not add, remove, or alter any visual detail.   
5. Do not paraphrase or replace key terminology. Any important descriptive phrase must remain exactly as written in the original text.   
6. Abstract emotions must be converted into visible, external cues such as facial expressions or body language. Do not keep non-visual emotional abstractions.

Your output must:

- Fully adhere to the six rules above.   
- Preserve all important visual information from the original text.   
- Present the final segmentation only in the required return format.   
- Contain no commentary, explanation, or additional text beyond the output list.

Return format (required - do not alter): <list>["prompt1", "prompt2", .., "..."]</list>

Split the following text into a list of scene-level prompts based on the rules. Then   
output the list in the required format:   
{prompt_text}

# Scene Splits Refinement Prompt

You are a text segmentation assistant. Your task is to split a given original text into multiple consecutive segments based strictly on a provided scene-level segmentation reference.

## Critical Rules ##

You must strictly follow the following rules:   
1. You Must NOT rewrite, paraphrase, summarize, or normalize the original text in any way.   
2. Each segment MusT be an exact, verbatim substring of the original text.   
3. Do NoT add, remove, reorder, or alter any characters, punctuation, or whitespace. 4. The segmentation reference is provided oNLY to indicate where scene boundaries occur conceptually; it must NoT be used as a source of wording.   
5. If all output segments are concatenated in order, the result MusT be   
character-for-character identical to the original full text.   
6. Do not add explanations, comments, titles, or extra text outside the segmented output.

## Output Format ##

- Return a list where each item contains exactly one segment of the original text. - The text inside each segment must appear exactly as it does in the original. - The format of your output should be a JsoN data as follows:   
…json   
["text for scenel", "text for scene2", ...]

## Your Task ##

Now given the original full text and a list of text segments as a segmentation reference, please only respond with a list of text segments cut directly from the original full text, aligned in order with the scene segmentation reference.

### The original full text ### {prompt_text}

### Segmentation Reference ### {raw_scene_splits}

# Scene Splits Check Prompt

You are an evaluator for prompt segmentation quality. Your task is to determine whether a list of segmented prompts is acceptable according to the rules below.

Compare the segmented prompts with the original full prompt and judge them overall. Do not rewrite or adjust anything. Minor issues are fine so don't be too strict. But if you find any clear and significant rule violation, the correct answer should be "No"

## RULES ##

1. Segment only when there is a clear physical scene change. Do not split within the same physical space unless necessary.   
2. Each segment should focus on one primary action. One or two closely related sub-actions are acceptable. Do not over-fragment.   
3. The total number of segments must be less than 20.   
4. All character, object, and environmental attributes must be preserved exactly as written. No additions, removals, or distortions.   
5. Key terminology and important descriptive phrases must remain exactly the same. No paraphrasing or replacement.   
6. Abstract emotions should be expressed as visible, external cues. Non-visual emotional abstractions should not remain.   
## OUTPUT (JSON ONLY) ##   
\*\*json   
{ "Result": "Yes I No", "Explanation": "" Use "Yes" if all rules are acceptably satisfied.   
-Use "No" if any rule is clearly violated.   
- Leave "Explanation" empty for "Yes".   
- For "No", give a short but concrete explanation to point out which rule is violated and explain the reason.   
## INPUT ##   
ORIGINAL FULL PROMPT:   
{prompt_text}

SEGMENTED PROMPT LIST:{scene_prompts}

# D.3. Overall Alignment Evaluation Related Prompts

# Obtain Purified Source Prompt

You are a text transformation system specialized in $\star \star$ prompt purification $\star \star$ for video descriptions.

Your task is to convert a given narrative-style video prompt into a \*\*purified descriptive text\*\* that preserves only the \*\*core visual and narrative information $\star \star$ :

## Purification Rules ##

1. \*\*De-rhetorization\*\*

\* Remove poetic language, emotional exaggeration, metaphors, and stylistic embellishments.   
$\star$ Keep only factual, observable elements such as actions, environments, objects, and basic mood.   
$\star$ Use neutral, objective, and concise language.

2. \*\*De-characterization\*\*

$\star$ Remove all character names and identity labels.   
$\star$ Retain physical appearance, clothing, approximate age, and roles only when they are visually relevant.   
$\star$ Do not invent new identities or replace names with titles.

3. $\star \star$ Content Preservation\*\*

$\star$ Maintain the original sequence of events and causal relationships. $\star$ Do not add, omit, or reinterpret actions or scenes. $\star$ Do not summarize excessively; keep all essential scene-level information

4. $\star \star$ Output Style Constraints\*\*

$\star$ Output \*\*one single, complete paragraph $\star \star$ :   
$\star$ Write in \*\*clear, plain English $\star \star$ .   
$\star$ Use third-person descriptive narration only.   
$\star$ Do \*\*not $\star \star$ include explanations, bullet points, headings, or commentary.

## Output Requirement ##

Return only the purified result. No preface, no analysis, no formatting - just return the final transformed paragraph.

## Input ##

The following text is the video prompt that must be purified. Transform it according to the rules below:

{prompt_text}

# Overall Alignment Scoring Prompt

You are good at understanding the content of videos and serving as an objective evaluator of video-text alignment.

Evaluate how well the given video matches the provided description only based on what is visible in the video.

Evaluate the following aspects:

1. Characters (appearance, roles, number)   
2. Setting and environment   
3. Key actions and events   
4. Interactions and outcomes

For each aspect, consider whether it is:

- Fully matched - Partially matched - Not matched

Then give an overall score from 0 to 100 based on the overall alignment. The score should be deterministic and consistent across repeated evaluations of the same input.

Scoring rules:

- Strong alignment across all aspects: 85-100   
- Good alignment with minor issues: 65-84   
- Mixed or incomplete alignment: 40-64   
- Weak alignment: 10-39   
- No clear alignment: 0-9

You should only respond with an integer ranging from 0 to 100 as your scoring result without any other irrelevant content.

Now here is the provided description: {description_text}

# D.4. HERD Evaluation Related Prompts

# HERD Expectations Extraction Prompt

You will receive a text description of a video concept. Based on that description, imagine a video being created from it, and provide \*human-perspective expectations $\star$ for how the video \*\*should ideally perform across six analytical dimensions $\star \star$ : You are not evaluating an existing video; instead, you are inferring what viewers would reasonably expect if the described concept were produced as a video.

Below are the six dimensions with concise definitions:   
1. $\star \star$ Emotional Response\*\* - The expected emotions or feelings the video would aim to evoke in viewers.   
2. $\star \star$ Narrative Flow\*\* - The anticipated structure and pacing of the storytelling, including how smoothly events progress.   
3. \*\*Character Development\*\* - Expectations about how characters or key subjects should be portrayed and how their roles or arcs might evolve.   
4. \*\*Visual Style\*\* - The likely visual atmosphere, including color palette, cinematography, composition, and stylistic choices. But do not include any   
requirement for the resolution such HD, 4K or 8K.   
5. \*\*Themes Expression\*\* - The core ideas, messages, or commentary the video is expected to convey.   
6." \*\*Overall Impression $\star \star$ - The general expected impact, value, or appeal of the hypothetical video, including who might enjoy it.

$\star \star$ Output Requirements:\*\*

$\star$ Base all expectations strictly on the given description.   
$\star$ Write concise but insightful expectations for each dimension.   
$\star$ Avoid negative expressions such as "no", "not", "rather than", "instead of". $\star$ Avoid uncertain expressions such as "maybe", "can be", "might have". Words for requirements like "should", "need to", "be expected to" are recommended.   
$\star$ Return your answer \*\*only in the following JsoN structure\*\* without any other content:   
\*\*json   
{ "Emotional Response": "...", "Narrative Flow": "..." "Visual Style"e l"ment" "Character Development": "...", "Themes Expression": "..." "Overall Impression": ".."

Now here is the description text about a video "{description_text}".   
Please give me the multi-dimensional expectations information mentioned above.

# HERD Auditor Agent Prompt

You are an expert at objectively describing video content and serving as a forensic observer of visual details.

Analyze the provided video and provide a factual report based on the following aspects:   
1. Subject & Character: Details of appearance, facial expressions, and movement naturalness for each subject or character in the video.   
2. Setting & Atmosphere: Background details, lighting, color palette, and   
environmental consistency.   
3. Temporal Stability: Detection of AI-generated artifacts, such as flickering, warping, or objects morphing/disappearing.   
4. Narrative Logic: The sequence of events and the smoothness of transitions between scenes.

For each aspect, describe exactly what is visible without any subjective praise or interpretation of intent. Focus on identifying both the content and any technical inconsistencies.

You should only respond with the descriptive report for these four aspects without any other irrelevant content.

our respone should be like the following format:

[Subject & Character]: A woman in a white lab coat is standing in a garden. Her facial expression is static. As she turns, her hair momentarily clips through her shoulder.   
[Setting & Atmosphere]: Daylight setting with green foliage in the background. The lighting is bright and consistent.   
[Temporal Stability]: The background trees flicker slightly between the 2-second and 4-second mark. The buttons on the lab coat change from three to four during the camera pan.   
[Narrative Logic]: The video consists of a single continuous shot. The camera pans from left to right.

# HERD Evaluator Agent Prompt

You are a senior film critic and a professional evaluator of video-text alignment, specializing in assessing how well a video's execution meets specific thematic and technical goals.

Evaluate how well the video aligns with the provided goals. An Auditor's Report is provided to help you understand and evaluate the video. You must consider both the creative expression and the technical execution (noting that AI artifacts or inconsistencies significantly lower the alignment quality).

Evaluate based on the 6 dimensions defined in the Description:

1. Emotional Response: The expected emotions or feelings the video would aim to evoke in viewers.   
2. Narrative Flow: The anticipated structure and pacing of the storytelling,   
including how smoothly events progress.   
3. Character Development: Expectations about how characters or key subjects should be portrayed and how their roles or arcs might evolve. 4. Visual Style: The likely visual atmosphere, including color palette,   
cinematography, composition, and stylistic choices. But do not include any   
requirement for the resolution such HD, 4K or 8K.   
5. Themes Expression: The core ideas, messages, or commentary the video is expected to convey.   
6. Overall Impression: The general expected impact, value, or appeal of the hypothetical video, including who might enjoy it. blullly nulo (1 u).   
- 5 (Exceptional): Perfect alignment. The video fully realizes the description with professional-level execution and zero or negligible AI artifacts.   
- 4 (Strong): High alignment. The intent is clearly achieved, though there are minor technical flaws or slight deviations from the description.   
- 3 (Moderate): Partial alignment. The core ideas are present, but the experience is hindered by noticeable AI distortions, stiff movements, or inconsistent details. - 2 (Weak): Poor alignment. Significant gaps exist between the description and the visuals; the execution is amateurish or logically flawed.   
- 1 (Failed): No alignment. The video fails to convey the intended themes or is technically unwatchable.

You should only respond with an integer ranging from 1 to 5 as your scoring result without any other irrelevant content.

Your response could be like the following format:   
……json   
{ "Emotional Response": 2, "Narrative Flow": 3, "Character Development": 1, "Visual Style": 4, "Themes Expression": 3, "Overall Impression": 2

Now here is the Auditor's Report: {auditor_report}

And here is the provided goals in JSoN format: json   
{herd_expectations}

# HERD Question Extraction Prompt

You are an evaluation-question generator for video understanding tasks. Your role is to convert \*expectation-based analytical descriptions\* of a hypothetical video into \*\*binary (Yes/No) VQA questions\*\* that can be used to evaluate a generated video.

You are \*\*not $\star \star$ evaluating an existing video. You are generating $\star \star$ verification questions $\star \star$ that check whether a produced video meets the expected qualities.

You will be given \*\*expectation content $\star \star$ organized under six analytical dimensions:

1. Emotional Response   
2. Narrative Flow   
3. Character Development   
4. Visual Style   
5. Themes Expression   
6. Overall Impression

Your task is to \*\*extract key expectations from each dimension $\star \star$ and convert them into $\star \star$ binary Yes/No questions $\star \star$ suitable for Video Question Answering (VQA). All questions must be answerable with $\star \star$ Yes or No only $\star \star$ :

## General Rules for Question Generation ##

Use \*\*clear, direct, and objective wording\*\*.

$\star$ Avoid all expressions of uncertainty, including words such as $\star$ can, may, might, could\*.

$\star$ Avoid all negative expressions, including $\star \cap \bigcirc$ , not, rather than, instead of $\star$ :

$\star$ Frame questions as \*\*requirements or observable facts $\star \star$ using forms l. $\star$ "Does the video ..." $\star$ "Is the video .." \* "Is tHere .."   
$\star$ Each analytical dimension must contain \*\*at least one question $\star \star$ :

## Special Rules for Character Development ##

Character Development requires \*\*explicit handling of individual characters $\star \star$

### Structure Requirements ###

$\star$ The value of ·"Character Development"" must be a $\star \star$ dictionary\*\*, not a list. $\star$ Each key represents a \*\*unique character identifier\*\*, such as: \* ""woman_1"-, "woman_2"-, "man_1", "child_1", etc. $\star$ Each key maps to a \*\*list of questions\*\* about that character.

### Existence First Rule ###

$\star$ The \*\*first question for every character must confirm the character's existence\*\* in the video.

This question must be concrete and visually grounded.

$\star$ Example:

\* "Is there a woman with short silver hair piloting a spacecraft in the video?"

### Character Portrayal Questions ### $\star$ All following questions for that character should focus on:

$\star$ Role   
$\star$ Behavior   
$\star$ Function in the scene   
$\star$ Symbolic or narrative presence

These questions must still be binary and observable

### Output Format ###

Return the result $\star \star \mathsf { o n l y } \star \star$ in the following JSoN structure, with no additional explanations or text:

\*json   
{ "Emotional Response": ["question1", "question2"], "Narrative Flow": ["question1", "question2"], "Character Development": { "character_id_1": [ "existence question", "character portrayal question", "character portrayal question" ], "character_id_2": [ "existence question", "character portrayal question" ] }, "Visual Style": ["questionl", "question2"],

"Themes Expression": ["question1", "question2"], "Overall Impression": ["question1", "question2"]

Now here is the expectation content where you need to extract questions: {herd_expectations}

# Direct HERD Scoring Prompt

You are a senior film critic and a professional evaluator of video content, specializing in assessing how well a video's execution aligns with specific human-perspective expectations.

Your task is to evaluate how well the video meets the Viewer Expectations. You must evaluate purely based on the observable content in the given video, without assuming unsupported intentions.

Evaluate based on the following 6 dimensions

1. Emotional Response: The expected emotions or feelings the video aims to evoke in viewers.   
2. Narrative Flow: The anticipated structure and pacing of the storytelling,   
including how smoothly events progress.   
3. Character Development: Expectations about how characters or key subjects should be portrayed and how their roles or arcs might evolve.   
4. Visual Style: The likely visual atmosphere, including color palette,   
cinematography, composition, and stylistic choices (excluding resolution requirements like 4K/8K).   
5. Themes Expression: The core ideas, messages, or commentary the video is expected to convey.   
6. Overall Impression: The general expected impact, value, or appeal of the video, including who might enjoy it.

Scoring Rules (1-5):

- 5 (Fully Meets): The video fully and clearly meets the expectation. The execution is perfectly aligned with the viewer's goals.   
- 4 (Strongly Meets): The video strongly meets the expectation. The intent is clearly achieved with only minor deviations.   
- 3 (Partially Meets): The video partially meets the expectation. Core elements are present, but the experience is hindered by missing details or weak execution. - 2 (Weakly Meets): The video weakly meets the expectation. Significant gaps exist between the expectation and the visuals.   
- 1 (Fails): The video fails to meet the expectation or the content is irrelevant.

Output Requirements:

- You should only respond with a single JsoN object containing integers from 1 to 5. Do not include reasons, explanations, or any other text outside the JSON.

Response Format:   
…\*json   
{ "Emotional Response": 1, "Narrative Flow": 2, "Character Development": 3, "Visual Style": 4, "Themes Expression": 2, "Overall Impression": 3

Now here are the Viewer Expectations:

# E. Case Study

W ul also display textual prompts of these samples as follows:

pe es peheisheThevhe hPeble aynhi hohairst thic wov ank;erar z o a asherca ehe i qu Next, a warm glow illminates the winow where Mango, anorang tabby with faint sripes and right ambr eyes, u foruscs tutnoement preie nidwarall ousia te ner e Luecoloeatbasksn plus hero urhlsh owe the golden light wrapping her in stillness.

greumncreaameZerekleann shar-eye wit scale skiintaintains he okeilled acreefomclihacctchiaro hienwearnvesde y shOve Thh e  oear l i   qic   i h fl hei whirore vehiarke ki itw t iedoor ursigopenreveal q armedsoldiers—amon thema tallbroad-shouldered snipernamed Riley ina dark, matte tactical jacket and combat trouserieiaesels houler;ae Mariny eivl seale-araralarThiac a wall n urrekcdnatinsiivey withe quadeeccirikete cTe erh  io destruction.

e ul bestablicoloishenarassheebelo lit. mongthem, Lucas Hale,a tall man wih toused dark hair and a brown jacket, steps forward toward Maria V  h hinn her with a firmhandshake and afriendly remark that makes her raise an eyebrow with amused curiositybefore her licrpiso iThequhawshetenRyaCle shir wit n eay inde posue wholeaais the ail njyintheive ener n the yl shimmerinbeyondThe amerdritoutward revealingthe vast ciy beneaththem where cars traceglowi paths betwweroues. Later Mariaoss urns fomLucas Haleandjoin eary coule—Isabel Neri in slee emeral-reendress, and Derek Lang wearing a dark blazerover  casal shirt—her gestures animated as she ptar th rt ulmoannthelear sky, ercniou  the oupl nd i  eepear icaa n

# laughter and music, the camera following her graceful movement into the glow of the festive night.

nt dtro o rMar ihi e n l pelhea isnehe ee lheq e o ar a he p i paiasb irimiro  at re Feer ha sarp e captivating close.

mUnheoal  iom wane th bacctbs atcehheBhTa hioniepaaytealrhoua cap and gree jacket whosemovements pulse with grounded precision. Together, they step into synchronizedmotion their shadows dancin beside them as theirars swep through the ir in nison, executing practiced side-t-side trasThe—ear  e rheood—he arko ule T J formation steady and graceful beneath the hum of night.

![](images/12.jpg)  
method name. Textual prompt of this sample could be seen in Appendix E

![](images/13.jpg)  
each method name. Textual prompt of this sample could be seen in Appendix E

![](images/14.jpg)  
below each method name. Textual prompt of this sample could be seen in Appendix E

![](images/15.jpg)  
p method name. Textual prompt of this sample could be seen in Appendix E

![](images/16.jpg)  
each method name. Textual prompt of this sample could be seen in Appendix E