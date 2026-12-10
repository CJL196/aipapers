# RISE：具有组合世界模型的自我提升机器人策略

杨家志1,2*† 林昆阳2* 李金伟2,6* 张文从2* 林天伟5 吴龙燕 $\mathrm { { W u ^ { 4 } } }$ 苏志忠 $\mathrm { S u ^ { \mathrm { 5 } } }$ 赵浩6 张亚琴6 陈丽3 罗平3 岳向宇1 李弘扬 $\mathrm { L i ^ { 3 \sharp } }$ 1中国大学 2香港 3上海创新研究院 4上海 *等贡献 †项目负责人 等级指导 https://opendrivelab.com/kai0-rl

![](images/1.jpg)  
Io o lto hu ua

摘要——尽管在模型能力和数据获取方面持续扩展，视觉语言行动（VLA）模型在接触丰富和动态操作任务中依然脆弱，其中细微的执行偏差可能导致失败。虽然强化学习（RL）提供了一条获得鲁棒性的原则性路径，但在物理世界中的在线强化学习受到安全风险、硬件成本和环境重置的限制。为了弥补这一空白，我们提出了RISE，一个通过想象进行可扩展的机器人强化学习框架。其核心是一个组合世界模型，该模型（i）通过可控的动力学模型预测多视角的未来，并且（ii）利用进度价值模型评估想象的结果，从而为策略改进提供信息丰富的优势。这种组合设计允许状态和值通过最合适但又截然不同的架构和目标进行定制。这些组件被集成到一个闭环自我改进管道中，持续生成想象的推演，估计优势，并在想象空间中更新策略，避免了高成本的物理交互。在三个具有挑战性的真实世界任务中，RISE相比于以往的方法取得了显著的改进，在动态砖块分类中绝对性能提高超过$+ 3 5 \%$，背包打包中提高$+ 4 5 \%$，以及箱子关闭中提高$+ 3 5 \%$。

# I. 引言

具身智能的轨迹已被基础模型的扩展重塑。特别是，VLA模型已经成为通用机器人控制的主导范式，利用大规模网络数据的海量预训练，获取广泛的语义理解和跟随指令的能力。尽管在高层语义能力方面取得了进展，这些VLA在复杂物理动态下的稳健操控仍显不足，例如对移动物体的精准抓取或有效的双手协调。这一差距突显了模仿学习（IL）的固有限制，IL作为使VLA能够生成可执行动作的核心机制，其本质上受限于专家演示的质量和覆盖面，同时还面临曝光偏差问题：一旦机器人稍微偏离专家的流形，就缺乏纠正其路径的能力，导致错误的积累。强化学习（RL）通过自身的成功与失败来改善智能体，提供了潜在的补救方案。在像LIBERO这样的虚拟模拟器中，智能体可以并行进行大量交互，其中状态和奖励更新都是可控和可访问的。这些高度精心设计的模拟器的特性启发了近期VLA的成功RL改编。然而，这种可控性和并行化在现实世界中并不存在，机器人执行是串行的、耗时的且劳动密集的，需要手动监控和重置，如图1(a)所示。这些物理挑战在很大程度上将之前的现实世界RL方法限制在与当前策略重度分布偏移的离线数据上。最终，没有足够的在线数据流，策略改善可能会受到瓶颈。模拟器与物理世界之间的差距激励了世界模型的开发，该模型首先从被动经验中学习，再根据不同的动作模拟未来结果。然而，构建适用于现实世界机器人技术的世界模型面临着根本性挑战。对于控制而言，世界模型必须忠实地跟随动作，以表示准确的结果。尽管通过整合高容量生成模型提高了视觉现实感，但如何改善对各种动作的可控性仍然是一个未解决的问题。此外，从想象中学习需要对中间动作提供信息丰富的学习信号，而不是仅仅依赖于二元指示符。否则，确定最终成功将要求世界模型模拟整个任务的执行，这超出了大多数生成世界模型的可靠范围。为了解决这些问题，我们提出了RISE，一个全面学习框架，通过想象增强机器人基础模型，使其能够自我改进。其核心是通过一个学习的世界模型实现的在线学习环境。受到先前工作的启发，这些工作将世界建模分解为可处理的子问题，从而灵活利用异构架构和先验知识，我们构建了一个组合世界模型，将模拟问题分解为两个目标：动态预测和价值估计，使每个目标都能用最适合其角色的架构和训练目标进行实例化。基于高效的视频扩散模型，我们在大规模机器人数据集上使用以任务为中心的批处理策略预训练动态模型，以提高行动可控性，从而对目标任务进行有效的微调。价值模型从预训练的VLA主干网络初始化，并结合进度估计和时间差分学习目标进行调整，提供对想象状态的稠密和对失败敏感的评估。这些组件结合起来计算候选动作的优势，从而通过优势条件训练实现稳定的策略改进。因此，RISE在想象中有效地进行在线强化学习。正如图2所示，我们对RISE在一套现实世界任务上进行了严格评估，以测试其动态适应和精准度。结果表明，RISE的表现超过了先前的RL方法，且差距显著，同时避免了代价高昂的现实世界试错。我们的贡献有三点：（1）我们提出了RISE，这是一个有原则的机器人强化学习框架，使得在可扩展和在线的方式下实现自主自我改进。RISE通过将机器人交互从物理环境转移到想象空间，克服了先前艺术所带来的物理限制。（2）该系统的核心是通过组合世界模型实现的在线学习环境，该模型为现实世界任务构建了可靠的动态和价值估计。我们揭示了关键的设计选择，以衍生稳定的学习信号用于策略改进。（3）通过对灵巧任务的广泛实验，我们证明了RISE相较于现有RL方法表现显著更高。我们将此项工作视为首次研究将世界模型作为应对具有挑战性的现实世界操控的有效学习环境，在需要高度动态、灵巧和精准的任务上提升表现。代码和模型将公开发布。

# II. 初步研究

# A. 世界模型形式化

我们旨在构建一个世界模型，包括用于预测未来状态的动力学模型和用于预测不同行动方案的奖励的价值模型。关键是，这些预测的奖励被转换为优势，以指导强化学习训练。形式上，设 $\begin{array} { c c l } { \omega _ { t } } & { = } & { \left[ m _ { t } ^ { 1 } , \dots , m _ { t } ^ { n } \right] } \end{array}$ 为时间 $t$ 的多视角观测，其中有 $n$ 个相机视角。我们应用长度为 $N$ 的历史窗口 $\mathbf { O } _ { t } \ =$ $\left\{ o _ { t - N } , \dots , o _ { t - 1 } , o _ { t } \right\}$ 来捕捉时间依赖性。条件动作 $\mathbf { a } _ { t }$ 是从运行策略 $\pi$ 中抽取的，形式为 $\mathbf { a } _ { t } \ = \ \left[ a _ { t } , a _ { t + 1 } , \ldots , a _ { t + H - 1 } \right] \ \sim \ \pi ( \cdot | o _ { t } , \ell )$，其中 $\mathbf { a } _ { t }$ 通常作为一个长度为 $H$ 的动作序列应用，即动作块，$\ell$ 是描述任务的语言指令。动力学模型 $\mathcal { D }$ 预测条件于历史上下文和提议动作序列的未来观测 $\{ \hat { o } _ { t + 1 } , \dotsc , \hat { o } _ { t + H } \}$：

$$
\hat { o } _ { t + 1 } , \ldots , \hat { o } _ { t + H } = \mathcal { D } ( \mathbf { O } _ { t } , \mathbf { a } _ { t } ) .
$$

为了评估想象轨迹的效用，我们进一步引入一个价值模型 $\nu$，该模型根据观察和任务指令将成功完成的进展信号分配为 $\mathcal { V } ( \hat { o } _ { t } , \ell )$。我们将优势定义为整个时间段内的平均累积改善。具体而言，我们计算每个预测的未来观察值 $\hat { o } _ { t + k }$ 和初始观察值 $o _ { t }$ 之间的差异作为动作 $a _ { t + k }$ 的奖励，然后在动作时间段的范围内取期望作为优势：

![](images/2.jpg)  
vs ITabRs BiSro c o necessitates subtle controls to fold the flap and tuck the tab into the box precisely.

$$
A ( o _ { t } , \mathbf { a } _ { t } , \ell ) = \left( \frac { 1 } { H } \sum _ { k = 1 } ^ { H } \mathcal { V } ( \hat { o } _ { t + k } , \ell ) \right) - \mathcal { V } ( o _ { t } , \ell ) ,
$$

其中 $A$ 与策略 $\pi$ 提出的动作片段相关，形成策略优化的学习信号。$\mathcal{D}$ 和 $\nu$ 之间的交互发生在想象空间中，且两个模块都兼容多视角图像。

# B. 强化学习

我们将问题表述为标准的强化学习设置，决策过程被视为受马尔可夫决策过程（MDP）特征化的元组 $( \mathcal { O } , \ell , \mathcal { A } , H , r )$。在每个时间步 $t$ ，给定观测 $o _ { t } \in \mathcal { O }$ 和任务指令 $\ell$ ，策略 $\pi$ 生成一个时域为 $H$ 的动作序列 $\mathbf { a } _ { t } \in \mathcal { A } ^ { H }$，并为每一步获得奖励 $r$。策略与环境之间的互动引导出轨迹分布 $\rho _ { \pi } ( \tau )$，其中 $\tau = \left( o _ { 0 } , \mathbf { a } _ { 0 } , \ldots , o _ { T } \right) \in \mathcal { O } \times \mathcal { A } \cdots \mathcal { O }$。我们的目标是最大化期望回报 $\begin{array} { r } { \mathcal { I } ( \pi ) = \mathbb { E } _ { \tau \sim \rho _ { \pi } } [ \sum _ { t = 0 } ^ { T } r ( o _ { t } , \mathbf { a } _ { t } ) ] } \end{array}$。为了量化特定动作序列相对于平均策略表现的质量，我们利用优势函数 $A ^ { \pi } ( o _ { t } , \mathbf { a } _ { t } , \ell )$，该函数通过方程（2）进行估计。为了确保相对于参考策略 $\pi _ { \mathrm { r e f } }$ 的稳定改进，我们采用来自 $\pi _ { 0 . 6 } ^ { * }$ [2] 的概率推断框架。我们并不直接最大化一个正则化目标，而是通过加权参考策略 $\pi _ { \mathrm { r e f } }$ 与改进概率 $I$ 构建一个目标分布 $\hat { \pi }$：

$$
\hat { \pi } ( \mathbf { a } _ { t } | o _ { t } , \ell ) \propto \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } | o _ { t } , \ell ) \cdot p ( I \mid A ^ { \pi _ { \mathrm { r e f } } } ( o _ { t } , \mathbf { a } _ { t } , \ell ) ) ^ { \beta } .
$$

由于改进完全由优势值决定，我们有 $p ( I | A ^ { \pi _ { \mathrm { r e f } } } ) \equiv p ( I | \mathbf { a } _ { t } , o _ { t } , \ell )$ 。应用贝叶斯法则，我们可以将改进的可能性表示为密度比：

$$
p ( I \mid \mathbf { a } _ { t } , o _ { t } , \ell ) \propto \frac { \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } \mid I , o _ { t } , \ell ) p ( I \mid o _ { t } , \ell ) } { \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } \mid o _ { t } , \ell ) } .
$$

将公式（4）代入目标分布并设置 $\beta = 1$，便取消了无条件先验 $\pi_{ \mathrm{r e f} }$，得到了简化的目标 $\hat { \pi } ( \mathbf { a } _ { t } | o _ { t } , \ell ) = \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } \ | \ I , o _ { t } , \ell )$。在实际操作中，我们通过将策略条件化于离散化的优势上，从而引导生成高回报的轨迹。

# III. 方法论

我们的方法结构如下：在第 III-A 节中，我们提出了一种组合世界模型，该模型将动态预测与价值评估相结合，提供一个具有信息学习信号的交互环境。在第 III-B 节中，我们建立了一个基于真实世界经验的策略热身阶段，以将策略锚定到实际行为分布，并赋予其基于优势的能力。在第 III-C 节中，我们提出了一个自我改善循环，该循环迭代生成虚拟推演并在世界模型内优化策略。实现细节和计算资源分配在第 III-D 节中进行了说明。

# A. 组合世界模型

可扩展强化学习要求精确的环境建模，以将当前状态和策略动作映射到未来的动态和奖励。为此，我们引入了一种组合世界模型，将动态预测与价值估计分离，从而使每个组件能够独立优化架构。从上下文观察开始，动态模型在候选动作块下模拟出一个真实的未来，而该未来将通过价值模型进行评估，以推导出用于策略改进的优势。图3中展示了来自想象的样本。从本质上讲，该模型仅在训练期间使用，因此在推理时不会增加计算开销。我们的世界模型的训练方案和推理流程如图4所示。可控动态模型。可靠地模拟强化学习的未来状态有两个基本要求：（i）生成延迟不应过高，以免成为强化学习系统吞吐量的瓶颈。（ii）生成的状态不仅在视觉上应合理，而且还应与条件动作保持一致。因此，我们的动态模型初始化自预训练的Genie Envisioner [59]，即GE-base变体，该模型继承了LTX-Video [28]的架构进步，并在生成质量与推理速度之间达成了良好的平衡。相比之下，先进的世界模型如Cosmos [1]合成25个多视角观察需要超过10分钟，而GE则只需不到2秒就能达到这样的水平，从而实现了$300 \mathrm { x }$的加速。这种生成效率是适用强化学习训练的重要支柱。

![](images/3.jpg)  
Fig. 3: Qualitative imaginations produced by RISE. Given initial multi-view context and candidate action chunks, RISE can (a) emulate a variety of future accordingly, (b) simulate failure cases with corresponding reward drops, and (c) maintain coherent predictions consistent with real executions.

尽管GE-Base具有高效性，但其最初是基于文本而非细粒度机器人动作进行条件化的。为了赋予模型精确的动作可控性，便于将其进一步转移到特定任务场景中，我们在大规模动作标注数据集上进一步优化该模型，包括Agibot World [11]和Galaxea [43]，通过引入额外的轻量级动作编码器。此外，与原始GE-Base训练相比，我们对上下文帧施加了更强的噪声，以提高在遇到运动模糊和可能出现的视觉伪影时的生成稳健性，这些情况发生在录制和合成的数据中。然而，在异构动作数据上微调可控世界模型时，当每次优化迭代的同一批次中包含多样化的任务和视觉领域时，往往会导致不稳定和收敛缓慢。我们通过任务中心批处理策略缓解了这个问题，该策略使每个批次从少量任务中采样，同时覆盖更多相关于不同动作的同一任务样本。从直观上看，该批处理策略优先考虑在同一场景下的动作多样性，而非任务多样性的批优化，从而有助于改善动作可控性。从经验上来看，应用这一策略提升了任务特定微调的效率，如表V所示，同时也增强了策略改进，如表IV所示。通过这些设计选择，我们的动态模型能够提供快速且准确的多视角状态预测，以支持自我改进循环。

![](images/4.jpg)  
Fig. 4: Workflow of compositional world model. Top: Training recipe upon proper model initialization. Bottom: Inference pipeline that yields rewarded samples for policy optimization. Both modules are compatible with multi-view images. We omit text prompt for both policy and value model for brevity.

进度值模型。基于想象的策略改进在很大程度上依赖于一个与奖励相关的信号，该信号在（i）长时间范围内密集且（ii）对接触丰富的操作中的微小失败敏感。因此，我们学习了一个值估计器 $\nu$ ，该估计器将传感器观察映射到一个用于评分想象推演的标量值。 $\nu$ 的参数设置源自预训练的 VLA 策略 $\pi _{0.5}$ [8]，这带来了两个优势。首先，$\pi _{0.5}$ 已在广泛的机器人数据集上进行训练，因此具有自然转移到值估计的机器人中心理解。其次，策略主干与多视角输入兼容，而通用 VLM 通常是在没有这种适应的单视角图像上开发的。至于训练，我们用简单的时间进度估计作为目标为 $\nu$ 进行热启动，这为我们的值模型提供了对单调时间结构的粗略理解。

$$
\mathcal { L } _ { \mathrm { p r o g } } = \mathbb { E } _ { ( o _ { t } , \ell ) \sim \mathcal { D } _ { \mathrm { e x p } } } \left[ ( \mathcal { V } ( o _ { t } , \ell ) - \ d _ { t } / \ d _ { T } ) ^ { 2 } \right] ,
$$

其中 $t$ 索引当前时刻在长度为 $T$ 的回合内。尽管进度回归提供了密集的信号，但它通常过于平滑，可能对失败不够敏感，特别是在接触丰富的环境中，执行错误可能在视觉上表现得很微妙。为了解决这个问题，我们通过时间差分（TD）学习[77] 增强进度损失，该方法利用成功的演示和失败的推演来建立一个区分成功与错误的价值函数。

$$
\begin{array} { r l } & { \mathcal { L } _ { \mathrm { T D } } = \mathbb { E } _ { ( o _ { t } , \ell , o _ { t + 1 } ) \sim \mathcal { D } } \left[ ( \mathcal { V } ( o _ { t } , \ell ) - y _ { t } ) ^ { 2 } \right] , } \\ & { \quad y _ { t } = r _ { t } + \gamma \mathcal { V } ( o _ { t + 1 } , \ell ) , } \end{array}
$$

其中 $\gamma$ 是时间折扣因子，$r_{t}$ 在中间步骤设定为 0，而在成功和失败的 episode 结束时分别为 $+1$ 和 $-1$。我们的最终价值学习目标简单地结合了两个项 ${\mathcal{L}}_{\mathcal{V}} = {\mathcal{L}}_{\mathrm{prog}} + {\mathcal{L}}_{\mathrm{TD}}$，以利用两个项分别提供的学习稳定性和误差敏感性。

# B. 策略预热基于现实世界经验，另外通过最优优势 $\mathbb { 1 }$ 来提示推演策略 $\pi _ { \mathrm { r o l l o u t } }$，以推断具有积极意图的动作。

![](images/5.jpg)  
Fig. 5: Self-improving loop of RISE. Our learning pipeline encompasses two stages. Top: Rollout stage. Prompted with an optimal advantage, the rollout policy interacts with the world model to produce rollout data. Bottom: Training stage. The behavior policy is then trained to generate proper action under an advantage-conditioning scheme.

在进行在线策略改进之前，我们首先使用离线收集的数据对学习过程进行预热，这将策略锚定在目标任务上一个物理上合理的行为分布，避免后期的盲目探索。数据构成和训练目标主要遵循 RECAP [2]。对于每个任务，我们在离线收集的数据上微调预训练的策略，即 $\pi _ { 0 . 5 }$ [8]，该数据包括专家演示、成功和失败的策略推演以及人工干预的修正。在训练过程中，策略基于一个优势信号，该信号由我们学习的价值模型 $\nu$ 标记，如公式 (2) 所示，视 $\hat { o } _ { t + k }$ 为离线录制视频中的后续帧。与 RECAP 中对离线数据和策略推演标记优势的做法不同，在早期实验中，我们发现为这两个来源分配优势比仅为推演标记优势的结果更差。因此，只有推演数据被分配学习到的优势，而专家和人工修正数据则直接与最佳优势配对，记作 1。由此，这一预热阶段使得策略能够吸收不同质量的动作数据，这对于下一阶段的自我改进，即以在线方式从试错中学习，是至关重要的。

# C. 通过世界模型自我改进

通过在离线数据的预热阶段获得的优势条件能力，我们将组合世界模型作为交互式模拟器来改进策略。自我改进循环迭代执行推演阶段和训练阶段，如图5所示。推演阶段。首先，我们从预热离线数据集中采样一个初始状态。结合观测，我们

$$
\hat { \mathbf { a } } _ { t } = \pi _ { \mathrm { r o l l o u t } } ( \mathbb { 1 } , o _ { t } , \ell ) .
$$

视觉历史和动作提议被输入到动态模型中以合成下一个 $H$ 个视觉状态。然后这些想象的状态被价值模型评估，以计算提议动作的实际优势，记作 $A ^ { \pi _ { \mathrm { r o l l o u t } } } ( o _ { t } , \hat { \bf a } _ { t } , \ell )$。我们将 $\mathbb { 1 }$ 定义为推导最佳动作的促进优势，而 $A ^ { \pi _ { \mathrm { r o l l o u t } } } ( o _ { t } , \hat { \bf a } _ { t } , \ell )$ 表示评估的优势，反映生成动作的真实效用。这个优势被离散化为代表当前状态下动作的实际优势的 $N$ 个均匀区间之一。为了在在线训练过程中扩大状态覆盖范围，想象的状态也将作为后续推演的输入。从每个离线状态开始，考虑到生成视频模型的已知误差积累问题[38]，这样的连续交互最多进行两次。推演策略参数通过指数移动平均（EMA）[40] 更新，结合来自行为策略权重的成分。RISE 与先前也利用世界模型作为学习环境的方法[44, 93, 13] 之间的一个主要区别在于，RISE 避免明确模拟终端状态以获得奖励，而是直接为提议的动作生成一次性优势。训练阶段。在线策略推演数据 $\langle o , \hat { a } , A \rangle$ 形成批次样本以优化策略。给定评估优势 $A$ 作为条件，VLA 的训练旨在最小化其输出与提议动作 $\hat { a }$ 之间的距离。这使得策略能够从想象中发现的高优势成功和低优势失败中学习。为了防止在探索过程中的灾难性遗忘，我们还将离线标记数据混入批次数据中。离线和在线经验在统一学习目标下被利用：TABLE l-orska o，该目标在通用流匹配标准下进行优化[7, 8]。

<table><tr><td rowspan="2">Method</td><td colspan="2">Dynamic Brick Sorting</td><td colspan="2">Backpack Packing</td><td colspan="2">Box Closing</td></tr><tr><td>Succ. (%)</td><td>Score</td><td>Succ. (%)</td><td>Score</td><td>Succ. (%)</td><td>Score</td></tr><tr><td>π0.5 [8]</td><td>35.00</td><td>8.28</td><td>30.00</td><td>4.25</td><td>35.00</td><td>7.50</td></tr><tr><td>π0.5+DAgger [73, 45]</td><td>15.00</td><td>6.10</td><td>50.00</td><td>7.00</td><td>40.00</td><td>7.50</td></tr><tr><td>π0.5+PPO [75]</td><td>10.00</td><td>7.68</td><td>35.00</td><td>5.88</td><td>10.00</td><td>4.75</td></tr><tr><td>π0.5+DSRL [80]</td><td>10.00</td><td>6.65</td><td>10.00</td><td>3.50</td><td>10.00</td><td>7.63</td></tr><tr><td>RECAP [2]</td><td>50.00</td><td>9.00</td><td>40.00</td><td>6.13</td><td>60.00</td><td>8.13</td></tr><tr><td>RISE (Ours)</td><td>85.00</td><td>9.78</td><td>85.00</td><td>9.50</td><td>95.00</td><td>9.88</td></tr></table>

$$
\pi ( A ^ { \pi _ { \mathrm { r o l l o u t } } } ( o , \hat { \mathbf { a } } _ { t } , \ell ) , o _ { t } , \ell )  \hat { \mathbf { a } } .
$$

# D. 实现细节

世界模型训练。动态模型经历两个阶段。在Galaxea [43] 和 Agibot World [11] 的预训练阶段，使用16个NVIDIA H100 GPU，全球批量大小为512，耗时约七天。随后在任务特定微调阶段，使用8个NVIDIA H100 GPU，全球批量大小为64，耗时约三天。价值模型从预训练的VLA [8] 参数化，直接在任务特定数据上进行微调，这得益于从策略主干所继承的以机器人为中心的知识。我们仅在前10k个训练步骤中应用进度估计损失，对剩余的40k步骤额外增加时间差学习损失。在8个GPU上总批量大小为64时，模型约在一天的训练后收敛。重要的是，我们的世界模型的两个模块仅在策略学习阶段应用，因此在实际政策执行过程中没有推理开销。策略训练。策略热身阶段主要遵循RECAP [2]在离线收集的数据集上的训练过程，其中策略基于我们学习的价值模型所标记的优势进行条件化。随后自我提升阶段大约进行10k步。对于这两个阶段，全球批量大小为8个GPU上的64。任务特定数据。我们的世界模型和策略对每个任务共享相同的离线数据集，包括专家演示和成功与失败的策略推演，除了策略学习还使用部分DAgger数据以丰富恢复模式，类似于RECAP [2]。

# IV. 评估

我们进行全面评估以调查RISE的能力。特别是，我们关注以下问题：比较分析：RISE是否在实际灵巧的长期任务中优于现有主流的强化学习和模仿学习方法？设计选择：如何将世界模型有效集成到强化学习循环中，并且每个模块设计是否都是必要的？

# A. 真实世界实验设置

我们的现实世界实验使用一台具备绝对关节控制的双7自由度AgileX机器人。我们对三个灵巧的长时间任务进行基准测试，包括：动态砖块分类：机器人需要在如图2(a)所示的工作传送带上动态分类各种砖块；背包打包：该任务面临如图2(b)所示的顺应性和可变形物体操控挑战；包装关闭：该任务要求精确的双手协调来包装一个杯子，如图2(c)所示。值得注意的是，我们在实践中对最具挑战性的任务——动态砖块分类进行了消融实验。超参数在不同变体中保持固定。详细的机器人设置和评估指标包含在附录中。

# B. 主要结果

基线。我们将RISE与最先进的模仿学习和强化学习基线进行基准测试。每个对照组的开发都遵循相似的计算预算。每个变体的实现和数据组成细节在附录中进行了详细说明。

• $\pi _ { 0 . 5 }$ [8]：一种最先进的视觉语言模型（VLA），在网络规模的多机器人数据上进行预训练，并在任务示例上进行微调。 $ \pi _ { 0 . 5 } + $ DAgger [73, 45]：一种交互式基线，利用政策内的人类修正来减轻曝光偏差。 • $\pi _ { 0 . 5 } + \mathbf { P P O }$ [75]：一种标准的在线强化学习基线，通过PPO微调VLA权重。 • $\pi _ { 0 . 5 } + \mathrm { D S R L }$ [80]：一种样本高效的方法，通过优化扩散潜在噪声来引导冻结的VLA。 • RECAP [2]：一种在优势条件下的离线强化学习方法 [23, 48]，最初基于专有预训练策略构建，即 $\pi _ { 0 . 6 }$ [2]。由于无法访问 $\pi _ { 0 . 6 }$，我们将此方法应用于与我们的参数调优和离线数据库相同的 $\pi _ { 0 . 5 }$。结果。我们在表I中展示定量结果，报告成功率和阶段性评分，同时在附录中提供评估标准。尽管 $\pi _ { 0 . 5 }$ 提供了初步能力，但我们观察到在线适应（PPO，DSRL）会导致严重的不稳定性。这导致性能下降，例如，在动态砖块排序任务中出现明显下降 $( 3 5 \% 1 0 \% )$。RECAP验证了优势条件的好处，但未能超越RISE。值得注意的是，我们的方法在背包打包中获得了 $40 \%$ 的提高，同时在砖块和箱子任务上的成功率分别提高到 $85 \%$ 和 $9 5 \% $。总体而言， 表II：关于离线数据比例的消融实验。总体性能在0.6时达到峰值，表明平衡的离线数据对于复杂的泛化至关重要。

<table><tr><td rowspan="2">Ratio</td><td rowspan="2">Pick&amp;Place Succ. (%)</td><td rowspan="2">Sort Acc. (%)</td><td colspan="2">Complete</td></tr><tr><td>Succ. (%)</td><td>Score</td></tr><tr><td>0.1</td><td>15.00</td><td>83.33</td><td>5.00</td><td>1.35</td></tr><tr><td>0.3</td><td>78.75</td><td>80.95</td><td>25.00</td><td>7.03</td></tr><tr><td>0.6</td><td>90.00</td><td>87.50</td><td>50.00</td><td>8.32</td></tr><tr><td>0.9</td><td>90.00</td><td>80.56</td><td>30.00</td><td>7.90</td></tr></table>

表 III：在线动作和状态集成的消融实验。结果表明，结合 rollout 策略提出的在线动作和动态模型生成的在线状态是必要的。

<table><tr><td>Online Action</td><td>Online State</td><td>Pick&amp;Place Succ. (%)</td><td>Sort Acc. (%)</td><td>Complete Succ. (%)</td><td>Score</td></tr><tr><td></td><td></td><td>80.00</td><td>76.56</td><td>35.00</td><td></td></tr><tr><td>×</td><td></td><td>96.25</td><td>84.42</td><td>40.00</td><td>6.98 8.73</td></tr><tr><td>√</td><td>*</td><td>98.75</td><td>92.41</td><td>70.00</td><td>9.43</td></tr></table>

表 IV：关于动态模型和价值模型的模块设计的消融实验。 “不包含进展”表示价值模型的训练没有辅助进展损失。我们的完整架构在所有指标上被证明是最有效的。

<table><tr><td colspan="2">Module Variants</td><td>| Pick&amp;Place Succ. (%)</td><td>Sort Acc. (%)</td><td colspan="2">Complete Succ. (%) Score</td></tr><tr><td rowspan="2">Dynamics</td><td>w/o Pre-train</td><td>97.50</td><td>60.26</td><td>15.00</td><td>7.43</td></tr><tr><td>w/o Task-Centric</td><td>93.75</td><td>89.33</td><td>40.00</td><td>8.78</td></tr><tr><td rowspan="2">Value</td><td>w/o Progress</td><td>95.00</td><td>86.84</td><td>50.00</td><td>8.78</td></tr><tr><td>w/o TD Learning</td><td>98.75</td><td>72.15</td><td>35.00</td><td>8.38</td></tr><tr><td>RISE (Ours)</td><td>w/ all designs</td><td>98.75</td><td>92.41</td><td>70.00</td><td>9.43</td></tr></table>

RISE在所有任务中显著超越了所有强化学习和模仿学习基线，成功率始终保持在高水平。

# C. 消融研究

在强化学习训练中，应该分配多少比例的离线数据？仅依赖在线经验往往会因为离线示范与在线推理之间的分布转变而导致性能崩溃。为了解决这个问题，我们研究了离线数据的最佳混合比例以保持性能。如表 II 所示，我们观察到明显的权衡。当离线数据比例过低（例如 0.1）时，成功率骤降至 $5\%$。这验证了我们的假设：不足的离线保留在面对大量在线数据时导致了灾难性遗忘。相反，过高的比例（例如 0.9）也会降低性能。我们将其归因于过度正则化，导致策略过于受限于离线分布，妨碍其探索和发现更优策略的能力。

VLA模型能否受益于世界模型生成的在线动作或状态？为验证这一点，我们评估了三种变体：一种是不含在线信号的基线，一种仅含在线动作，另一种是完整的RISE，包含两者。我们的结果确认了在线信号的必要性。如表III所示，引入在线动作使成功率从$3 5 \%$提高到$4 0 \%$。我们将这一改进归因于扩展的动作空间探索；与离线数据中通常存在的静态行为模式不同，在线推演使VLA能够区分高优势动作和次优失败。关键是，纳入在线状态进一步将成功率提高到$7 0 \%$。这表明动态生成的在线状态提供了更丰富、几乎不受限制的训练分布，从而克服了固定离线数据集的局限性。各模块对RISE的影响有多大？表IV中的定量结果突显了每个组件的重要性。在动态模型中，去除视觉预训练使排序精度下降$3 2 . 1 5 \%$，完成率降低至$15 \%$，这突显了视觉先验的必要性。缺乏以任务为中心的设计使完成率降低$30 \%$，验证了对干扰的过滤。对于价值模型，去掉进度回归使成功率降低$20 \%$，确认了稠密信号的重要性。此外，省略TD学习导致$3 5 \%$的下降，证明了其在稳健估计中的作用。

![](images/6.jpg)  
Fig. 6: Qualitative Comparison on Dynamics Models. Cosmos [1] and Genie Envisioner [59] suffer from geometric distortion, motion blurring, and physical inconsistency, whereas our method showcases temporally coherent and physically consistent results with Ground Truth (GT).

表 V：动态模型的定量比较。↑（↓）表示更高（更低）更好。我们的方法在图 2 中的实际任务和桥梁数据集 [81] 中显示出更高的运动准确性（EPE）和感知质量。

<table><tr><td>Method</td><td>PSNR ↑</td><td>LPIPS ↓</td><td>SSIM ↑</td><td>FVD ↓</td><td>EPE ↓</td></tr><tr><td colspan="6">Experiment #1: Fine-tuning on our real world tasks</td></tr><tr><td>Cosmos</td><td>21.17</td><td>0.14</td><td>0.79</td><td>97.90</td><td>1.21</td></tr><tr><td>GE</td><td>21.16</td><td>0.11</td><td>0.79</td><td>85.72</td><td>1.05</td></tr><tr><td>RISE (w/o Task-Centric)</td><td>22.67</td><td>0.08</td><td>0.80</td><td>61.22</td><td>0.68</td></tr><tr><td>RISE (Ours)</td><td>23.90</td><td>0.07</td><td>0.82</td><td>66.84</td><td>0.54</td></tr><tr><td colspan="6">Experiment #2: Fine-tuning on Bridge dataset [81]</td></tr><tr><td>Cosmos</td><td>21.32</td><td>0.14</td><td>0.80</td><td>73.21</td><td>1.18</td></tr><tr><td>GE</td><td>21.47</td><td>0.12</td><td>0.79</td><td>64.55</td><td>0.96</td></tr><tr><td>RISE (w/o Task-Centric)</td><td>22.61</td><td>0.10</td><td>0.78</td><td>49.07</td><td>0.72</td></tr><tr><td>RISE (Ours)</td><td>23.68</td><td>0.10</td><td>0.82</td><td>45.21</td><td>0.64</td></tr></table>

动态模型的可靠性如何？我们将RISE与Cosmos和Genie Envisioner (GE)进行比较，以探讨其可靠性。我们使用PSNR、SSIM、LPIPS和FVD来评估生成质量，并结合光流端点误差（EPE）评估动作可控性。从定量上看，表V强调了RISE在相同实验设置下超越所有基准的方法。特别地，EPE的显著降低验证了我们的任务中心预训练，确认了优先考虑动作条件的动态确实有效地提升了运动感知，超越了常规的像素级重建。从定性上看，虽然基准方法存在模糊和运动学不一致的问题，但RISE生成的动态在物理上是合理的，并且具有高保真度。附录中提供了额外比较。

# V. 相关工作

# A. 机器人学习的世界模型

世界模型被设想为通过内部想象实现有效规划和学习的一种途径。早期的机器人和控制方法集中于在潜在空间中进行抽象状态建模，使用低容量动态模型，这些模型在捕捉现实世界操作所需的丰富视觉和接触动态方面存在局限。近期在大规模生成建模方面的进展使得在高保真观察空间中重新定义世界模型成为可能。然而，将这些模型适配为增强学习的交互环境仍然具有挑战性。大多数方法优先考虑视觉的合理性而非行动的可控性，导致高昂的推理成本，阻碍其在增强学习循环中的使用。除了动态预测之外，奖励和价值塑造也为将这些模型应用于策略改进带来了额外瓶颈。先前的努力主要依赖稀疏的终端奖励或朝向目标状态的启发式距离，这对于长时间范围的操作提供了不足的指导，并且在长期预测误差下表现脆弱。重要的是，先前的研究集中于模拟基准、低级控制问题或短期任务（例如，抓取和放置），在接触丰富且复杂动态的实际任务中验证有限。受到先前努力的激励，这些努力小心地整合异构模块以应对挑战性的世界建模问题，我们无缝地组合了动态模型和价值函数，以实现对各种动作的忠实模拟。

# B. 强化学习在基础策略中的应用

强化学习越来越多地用于增强 VLA 基础策略在操作稳健性和精确性上的表现。大量研究在模拟环境中通过强化学习对 VLA 进行后期训练调整 [60, 69, 16, 67]，这些环境中的交互成本低、可重置且可并行 [63, 56, 14, 61, 17]。然而，这种可扩展性在现实世界中并不存在，因为现实中的交互是串行的、缓慢的且劳动密集型。因此，之前在真实世界的强化学习研究受到限制，主要重用离线数据，而在线交互仅在有限的机器人硬件上进行，这可能会成为策略改进的瓶颈，并且难以扩展 [65, 85, 4, 64]。关于学习稳定性，一些研究建议在优化额外的残差策略 [85] 或仅优化输入噪声分布 [80, 58] 时，冻结大规模预训练的策略。在大多数参数不变的情况下，这些方法牺牲了策略对目标任务的适应性。相比之下，RECAP [2] 通过优势条件化的形式 [23, 48] 使得预训练策略的微调得以实现，消除了调整去噪链以适配扩散或流匹配策略 [51] 的复杂性。为了为策略优化导出可靠的优势，近期的研究依赖于视觉语言模型，并使用进度估计的公式，这在数值上是稳定的，并且不需要繁琐的标注 [66, 94, 2, 92, 25]。然而，这一目标容易出现过拟合问题，对细微失败的敏感度较低 [2, 58]。与以前的方法不同，我们通过将学习环境从物理世界转移到通过学习得到的世界模型中的想象空间，实现了在策略上的强化学习。此外，我们的价值模型在稳定性和失败敏感度方面受到进度估计和时序差分学习 [77] 的双重益处。

# VI. 结论

我们提出了RISE，一个通过想象实现机器人工具基础策略的在线强化学习框架。RISE在训练过程中用想象替代物理环境，使得在线改进具有可扩展性，而无需承担现实世界探索的高昂成本和风险。系统的核心是一个组合式世界模型，它将动力学和价值模型协同构建，利用适当的配方高效模拟状态并估计优势，以便于策略改进。在涵盖动态交互、可变形物体处理和双手协调等现实任务中，RISE持续超越强有力的后训练基准，证明了世界模型可以作为有效的学习环境，提升在复杂操作任务中的策略表现。我们希望这项工作能够为社区在探索可扩展的自我改进VLA模型时提供参考。

# VII. 局限性与未来工作

想象与现实之间的差距。RISE的有效性受限于所学习世界模型的准确性和覆盖面。尽管我们的组合设计相较于先前的生成模拟器改善了可控性和一致性，但模型在罕见或代表性不足的场景中仍可能产生物理上不合理的过渡。弥补这一差距需要未来在不确定性感知想象和明确编码几何属性的物理约束原则整合方面的研究。模拟与真实数据的平衡。我们的结果表明，适量的现实数据对于锚定学习过程仍然至关重要。然而，模拟推演与真实世界经验之间的最佳比例还需要进一步的参数调整。理解这些离线数据的有效性和原理仍是一个开放性问题。从物理成本到计算成本。RISE将机器人学习的主要瓶颈从物理交互转移到了计算。虽然这种权衡减轻了物理交互的负担，但训练高保真度的世界模型需要高昂的计算成本。提高世界模型的效率对于计算受限的环境至关重要。展望。综合来看，这些限制建议了一条有前景的道路，即将学习型模拟整合到更广泛的数据生态系统中，在这个生态系统中，基于模型的强化学习可以补充稀缺的物理交互。在这两个关键组成部分之间发现适当的平衡指向了自适应、稳健且样本高效的机器人智能的未来。

# VIII. 致谢

本研究得到了中国国家自然科学基金（62206172）的支持。此项工作部分得到了由香港赛马会慈善信托基金资助的自主智能系统JC STEM实验室的支持。

# REFERENCES

[1] Arslan Ali, Junjie Bai, Maciej Bala, Yogesh Balaji, Aaron Blakeman, Tiffany Cai, Jiaxin Cao, Tianshi Cao, Elizabeth Cha, Yu-Wei Chao, et al. World simulation with video foundation models for physical ai. arXiv preprint arXiv:2511.00062, 2025. 4, 7, 8, 19   
[2] Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Kevin Black, Ken Conley, Grace Connors, James Darpinian, Karan Dhabalia, Jared DiCarlo, Danny Driess, et al. $\pi _ { 0 . 6 } ^ { * }$ : a vla that learns from experience. arXiv preprint arXiv:2511.14759, 2025. 3, 5, 6, 8, 14, 16, 17, 19   
[3] Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, et al. V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. arXiv preprint arXiv:2506.09985, 2025. 8   
[4] Philip J Ball, Laura Smith, Ilya Kostrikov, and Sergey Levine. Efficient online reinforcement learning with offline data. In ICML, 2023. 8   
[5] Leonardo Barcellona, Andrii Zadaianchuk, Davide Allegro, Samuele Papa, Stefano Ghidoni, and Efstratios Gavves. Dream to Manipulate: Compositional world models empowering robot imitation learning with imagination. arXiv preprint arXiv:2412.14957, 2024. 2, 8   
[6] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. GROOT N1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734, 2025. 19 [7] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. $\pi _ { 0 }$ : A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024. 1, 6, 19 [8] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. $\pi _ { 0 . 5 }$ :a vision-languageaction model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025. 1, 2, 4, 5, 6, 16, 17, 19 [9] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. RT-1: Robotics transformer for real-world control at scale. In RSS, 2023. 1   
[10] Jake Bruce, Michael D Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, et al. Genie: Generative interactive environments. In ICML, 2024. 8   
[11 Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Xindong He, Xu Huang, et al. AgiBot World Colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. In IROS, 2025. 4, 6, 19   
[12] Qingwen Bu, Yanting Yang, Jisong Cai, Shenyuan Gao, Guanghui Ren, Maoqing Yao, Ping Luo, and Hongyang Li. Univla: Learning to act anywhere with task-centric latent actions. In RSS, 2025. 19   
[13] Akshay L Chandra, Iman Nematollahi, Chenguang Huang, Tim Welschehold, Wolfram Burgard, and Abhinav Valada. DiWA: Diffusion policy adaptation with world models. arXiv preprint arXiv:2508.03645, 2025. 5, 8   
[14] Kang Chen, Zhihao Liu, Tonghe Zhang, Zhen Guo, Si Xu, Hao Lin, Hongzhi Zang, Quanlu Zhang, Zhaofei Yu, Guoliang Fan, et al. $\pi _ { R L }$ : Online rl fine-tuning for flow-based vision-language-action models. arXiv preprint arXiv:2510.25889, 2025. 8   
[15] Li Chen, Chonghao Sima, Kashyap Chitta, Antonio Loquercio, Ping Luo, Yi Ma, and Hongyang Li. Intelligent robot manipulation requires self-directed learning. OpenReview, 2026. URL https://openreview.net/forum? id=Seb7rprW1Y. Accessed: 2026-01-02. 2   
[16] Tianxing Chen, Zanxin Chen, Baijun Chen, Zijian Cai, Yibin Liu, Zixuan Li, Qiwei Liang, Xianliang Lin, Yiheng Ge, Zhenyu Gu, et al. RoboTwin 2.0: A scalable data generator and benchmark with strong domain randomization for robust bimanual robotic manipulation. arXiv preprint arXiv:2506.18088, 2025. 8   
[17] Zengjue Chen, Runliang Niu, He Kong, Qi Wang, Qianli Xing, and Zipei Fan. TGRPO: Finetuning vision-language-action model via trajectory-wise group relative policy optimization. arXiv preprint arXiv:2506.08440, 2025. 8   
[18] Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, and Shuran Song. Diffusion Policy: Visuomotor policy learning via action diffusion. In RSS, 2023. 19   
[19] Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, and Shuran Song. Universal Manipulation Interface: In-thewild robot teaching without in-the-wild robots. In RSS, 2024. 19   
[20] Yilun Du, Sherry Yang, Pete Florence, Fei Xia, Ayzaan Wahid, Brian Ichter, Pierre Sermanet, Tianhe Yu, Pieter Abbeel, Joshua B. Tenenbaum, Leslie Pack Kaelbling, Andy Zeng, and Jonathan Tompson. Video Language Planning. In ICLR, 2024. 2, 8   
[21] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In Forty-first international conference on machine learning, 2024. 15   
[22] Kuan Fang, Fangchen Liu, Pieter Abbeel, and Sergey Levine. MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting. In RSS, 2024.   
[23] Kevin Frans, Seohong Park, Pieter Abbeel, and Sergey Levine. Diffusion guidance is a controllable policy improvement operator. arXiv preprint arXiv:2505.23458, 2025. 6, 8   
[24] Shenyuan Gao, Siyuan Zhou, Yilun Du, Jun Zhang, and Chuang Gan. AdaWorld: Learning adaptable world models with latent actions. arXiv preprint arXiv:2503.18938, 2025. 8   
[25] Seyed Kamyar Seyed Ghasemipour, Ayzaan Wahid, Jonathan Tompson, Pannag Sanketi, and Igor Mordatch. Self-improving embodied foundation models. arXiv preprint arXiv:2509.15155, 2025. 2, 8, 19   
[26] Yanjiang Guo, Lucy Xiaoyang Shi, Jianyu Chen, and Chelsea Finn. Ctrl-world: A controllable generative world model for robot manipulation. arXiv preprint arXiv:2510.10125, 2025. 2, 8   
[27] David Ha and Jürgen Schmidhuber. Recurrent World Models Facilitate Policy Evolution. In NeurIPS, 2018. 2,8   
[28] Yoav HaCohen, Nisan Chiprut, Benny Brazowski, Daniel Shalem Dudu Moshe Fitan Richardson Eran Levin, Guy Shiran, Nir Zabari, Ori Gordon, et al. LTX-Video: Realtime video latent diffusion. arXiv preprint arXiv:2501.00103, 2024. 2, 4   
[29] Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi. Dream to Control: Learning Behaviors by Latent Imagination. arXiv preprint arXiv:1912.01603, 2019. 2, 8   
[30] Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi, and Jimmy Ba. Mastering Atari with Discrete World Models. In ICLR, 2021. 2, 8   
[31] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. Mastering Diverse Domains through World Models. arXiv preprint arXiv:2301.04104, 2023. 2,8   
[32] Danijar Hafner, Wilson Yan, and Timothy Lillicrap. Training agents inside of scalable world models. arXiv preprint arXiv:2509.24527, 2025. 8   
[33] Nicklas Hansen, Yixin Lin, Hao Su, Xiaolong Wang, Vikash Kumar, and Aravind Rajeswaran. MoDem: Accelerating visual model-based reinforcement learning with demonstrations. arXiv preprint arXiv:2212.05698, 2022. 8   
[34] Nicklas Hansen, Hao Su, and Xiaolong Wang. Temporal difference learning for model predictive control. In ICML, 2022. 8   
[35] Nicklas Hansen, Hao Su, and Xiaolong Wang. TD-MPC2: Scalable, robust world models for continuous control. arXiv preprint arXiv:2310.16828, 2023. 8   
[36] Nicklas Hansen, Jyothir SV, Vlad Sobal, Yann LeCun, Xiaolong Wang, and Hao Su. Hierarchical world models as visual whole-body humanoid controllers. arXiv preprint arXiv:2405.18418, 2024. 8   
[37] Zheyuan Hu, Robyn Wu, Naveen Enock, Jasmine Li, Riya Kadakia, Zackory Erickson, and Aviral Kumar. RaC: Robot learning for long-horizon tasks by scaling recovery and correction. arXiv preprint arXiv:2509.07953, 2025. 2   
[38] Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. Self Forcing: Bridging the train-test gap in autoregressive video diffusion. arXiv preprint arXiv:2506.08009, 2025. 5   
[39] Chia-Yu Hung, Navonil Majumder, Haoyuan Deng, Liu Renhang, Yankang Ang, Amir Zadeh, Chuan Li, Dorien Herremans, Ziwei Wang, and Soujanya Poria. NORA-1.5: A vision-language-action model trained using world model-and action-based preference rewards. arXiv preprint arXiv:2511.14659, 2025. 8   
[40] Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry P. Vetrov, and Andrew Gordon Wilson. Averaging weights leads to wider optima and better generalization. In UAI, 2018. 5   
[1 Joe g Soe, Zo n, J , u  , Kaushil Kundalia, Yen-Chen Lin, et al. DreamGen: Unlocking generalization in robot learning through video world modelc In CoRI 2025 8 10   
[42] Haoran Jiang, Jin Chen, Qingwen Bu, Li Chen, Modi Shi, Yanjie Zhang, Delong Li, Chuanzhe Suo, Chuang Wang, Zhihui Peng, and Hongyang Li. Whole-BodyVLA: Towards unified latent vla for whole-body loco-manipulation control. In ICLR, 2026. 19   
[43] Tao Jiang, Tianyuan Yuan, Yicheng Liu, Chenhao Lu, Jianning Cui, Xiao Liu, Shuiqi Cheng, Jiyang Gao, Huazhe Xu, and Hang Zhao. Galaxea open-world dataset and g0 dual-system vla model. arXiv preprint arXiv:2509.00576, 2025. 4, 6, 19   
[44] Zhennan Jiang, Kai Liu, Yuxin Qin, Shuai Tian, Yupeng Zheng, Mingcai Zhou, Chao Yu, Haoran Li, and Dongbin Zhao. World4RL: Diffusion world models for policy refinement with reinforcement learning for robotic manipulation. arXiv preprint arXiv:2509.19080, 2025. 5, 8   
[45] Michael Kelly, Chelsea Sidrane, Katherine Driggs-Campbell, and Mykel J Kochenderfer. HG-DAgger: Interactive imitation learning with human experts. In ICRA, 2019. 2, 6   
[46] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Paul Foster, Pannag R. Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. OpenVLA: An open-source vision-languageaction model. In CoRL, 2024. 1, 19   
[47] Moo Jin Kim, Chelsea Finn, and Percy Liang. Fine-tuning vision-language-action models: Optimizing speed and success. arXiv preprint arXiv:2502.19645, 2025. 19   
[48] Aviral Kumar, Xue Bin Peng, and Sergey Levine. Reward-conditioned policies. arXiv preprint arXiv:1912.13465, 2019. 6, 8   
[49] Patrick Lancaster, Nicklas Hansen, Aravind Rajeswaran, and Vikash Kumar. MoDem-V2: Visuo-motor world models for real-world robot manipulation. In ICRA, 2024. 8   
[50] Yann LeCun. A path towards autonomous machine intelligence. Open Review, 2022. 2, 8   
[51] Kun Lei, Huanyu Li, Dongjie Yu, Zhenyu Wei, Lingxiao Guo, Zhennan Jiang, Ziyu Wang, Shiyu Liang, and Huazhe Xu. RL-100: Performant robotic manipulation with real-world reinforcement learning. arXiv preprint arXiv:2510.14830, 2025. 8   
[52] Sergey Levine, Aviral Kumar, George Tucker, and Justin Fu. Offline reinforcement learning: Tutorial, review, and perspectives on open problems. arXiv preprint arXiv:2005.01643, 2020. 2   
[53] Chengshu Li, Ruohan Zhang, Josiah Wong, Cem Gokmen, Sanjana Srivastava, Roberto Martín-Martín, Chen Wang, Gabrael Levine, Wensi Ai, Benjamin Martinez, et al. BEHAVIOR-1K: A human-centered, embodied ai benchmark with 1,000 everyday activities and realistic simulation. arXiv preprint arXiv:2403.09227, 2024. 19   
[541 Chenhao Ji Andreas Krauce and Marco Hutter Robotic World Model: A neural network simulator for robust policy optimization in robotics. arXiv preprint arXiv:2501.10100, 2025. 8   
[55] Dacheng Li, Yunhao Fang, Yukang Chen, Shuo Yang, Shiyi Cao, Justin Wong, Michael Luo, Xiaolong Wang, Hongxu Yin, Joseph E Gonzalez, et al. WorldModelBench: Judging video generation models as world models. arXiv preprint arXiv:2502.20694, 2025. 2   
[56] Haozhan Li, Yuxin Zuo, Jiale Yu, Yuhao Zhang, Zhaohui Yang, Kaiyan Zhang, Xuekai Zhu, Yuchen Zhang, Tianxing Chen, Ganqu Cui, et al. SimpleVLA-RL: Scaling vla training via reinforcement learning. arXiv preprint arXiv:2509.09674, 2025. 2, 8   
[57] Xinqing Li, Xin He, Le Zhang, Min Wu, Xiaoli Li, and Yun Liu. A comprehensive survey on world models for embodied ai. arXiv preprint arXiv:2510.16732, 2025. 2   
[58] Yunfei Li, Xiao Ma, Jiafeng Xu, Yu Cui, Zhongren Cui, Zhigang Han, Liqun Huang, Tao Kong, Yuxiao Liu, Hao Niu, et al. GR-RL: Going dexterous and precise for long-horizon robotic manipulation. arXiv preprint arXiv:2512.01801, 2025. 8   
[59] Yue Liao, Pengfei Zhou, Siyuan Huang, Donglin Yang, Shengcong Chen, Yuxin Jiang, Yue Hu, Jingbin Cai, Si Liu, Jianlan Luo, et al. Genie Envisioner: A unified world foundation platform for robotic manipulation. arXiv preprint arXiv:2508.05635, 2025. 2, 4, 7, 8, 16, 19   
[60] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. LIBERO: Benchmarking knowledge transfer for lifelong robot learning. In NeurIPS, 2023. 2, 8   
[61] Jijia Liu, Feng Gao, Bingwen Wei, Xinlei Chen, Qingmin Liao, Yi Wu, Chao Yu, and Yu Wang. What can rl bring to vla generalization? an empirical study. In NeurIPS, 2025. 2, 8   
[62] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. RDT-1B: A diffusion foundation model for bimanual manipulation. arXiv preprint arXiv:2410.07864, 2024. 19   
[63] Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. VLA-RL: Towards masterful and general robotic manipulation with scalable reinforcement learning. arXiv preprint arXiv:2505.18719, 2025. 2, 8   
[64] Jianlan Luo, Zheyuan Hu, Charles Xu, You Liang Tan, Jacob Berg, Archit Sharma, Stefan Schaal, Chelsea Finn, Abhishek Gupta, and Sergey Levine. SERL: A software suite for sample-efficient robotic reinforcement learning. In ICRA, 2024. 2, 8   
[65] Jianlan Luo, Charles Xu, Jeffrey Wu, and Sergey Levine. Precise and dexterous robotic manipulation via human-in-the-loop reinforcement learning. Science Robotics, 2025. 2, 8, 17   
[661 Yecheng Jason Ma Joev Heina Chuvuan Fu Dhruv Shah, Jacky Liang, Zhuo Xu, Sean Kirmani, Peng Xu, Danny Driess, Ted Xiao, et al. Vision language models are in-context value learners. In ICLR, 2024. 2, 8   
[67] Oier Mees, Lukas Hermann, Erick Rosete-Beas, and Wolfram Burgard. CALVIN: A benchmark for language-conditioned policy learning for long-horizon robot manipulation tasks. RA-L, 2022. 8   
[68] Russell Mendonca, Shikhar Bahl, and Deepak Pathak. Structured world models from human videos. In CoRL, 2023. 8   
[69] Yao Mu, Tianxing Chen, Zanxin Chen, Shijia Peng, Zhiqian Lan, Zeyu Gao, Zhixuan Liang, Qiaojun Yu, Yude Zou, Mingkun Xu, et al. RoboTwin: Dual-arm robot benchmark with generative digital twins. In CVPR, 2025. 8   
[70] Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar, and Yuke Zhu. RoboCasa: Large-scale simulation of everyday tasks for generalist robots. arXiv preprint arXiv:2406.02523, 2024. 19   
[71] Abby O'Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open X-Embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration. In ICRA, 2024. 19   
[72] Xue Bin Peng, Aviral Kumar, Grace Zhang, and Sergey Levine. Advantage-weighted regression: Simple and scalable off-policy reinforcement learning. arXiv preprint arXiv:1910.00177, 2019. 2   
[73] Stephane Ross, Geoffrey Gordon, and Drew Bagnell. A reduction of imitation learning and structured prediction to no-regret online learning. In AISTATS, 2011. 2, 6   
[74] Pascal Roth, Jonas Frey, Cesar Cadena, and Marco Hutter. Learned perceptive forward dynamics model for safe and platform-aware robotic navigation. In RSS, 2025. 8   
[75] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017. 6   
[76] Modi Shi, Li Chen, Jin Chen, Yuxiang Lu, Chiming Liu, Guanghui Ren, Ping Luo, Di Huang, Maoqing Yao, and Hongyang Li. Is diversity all you need for scalable robotic manipulation? arXiv preprint arXiv:2507.06219, 2025.   
[77] Richard S. Sutton. Learning to predict by the methods of temporal differences. Machine learning, 1988. 2, 5, 8   
[78] Richard S. Sutton. Dyna, an integrated architecture for learning, planning, and reacting. ACM Sigart Bulletin, 1991. 2, 8   
[79] Thomas Unterthiner, Sjoerd Van Steenkiste, Karol Kurach, Raphaël Marinier, Marcin Michalski, and Sylvain Gelly. Fvd: A new metric for video generation. 2019.   
[80] Andrew Wagenmaker, Yunchu Zhang, Mitsuhiko Nakamoto, Seohong Park, Waleed Yagoub, Anusha Nagabandi, Abhishek Gupta, and Sergey Levine. Steering your diffusion policy with latent space reinforcement learning. In CoRL, 2025. 2, 6, 8, 14, 16, 17   
[81] Homer Rich Walke, Kevin Black, Tony Z Zhao, Quan Vuong, Chongyi Zheng, Philippe Hansen-Estruch, Andre Wang He, Vivek Myers, Moo Jin Kim, Max Du, et al. BridgeData v2: A dataset for robot learning at scale. In CoRL, 2023. 7, 19   
[82] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli. Image quality assessment: From error visibility to structural similarity. IEEE transactions on image processing, 2004. 8   
[83] Longyan Wu, Checheng Yu, Jieji Ren, Li Chen, Ran Huang, Guoying Gu, and Hongyang Li. FreeTac-Man: Robot-free visuo-tactile data collection system for contact-rich manipulation. In ICRA, 2026. 19   
[84] Philipp Wu, Alejandro Escontrela, Danijar Hafner, Pieter Abbeel, and Ken Goldberg. DayDreamer: World models for physical robot learning. In CoRL, 2023. 8   
[85] Wenli Xiao, Haotian Lin, Andy Peng, Haoru Xue, Tairan He, Yuqi Xie, Fengyuan Hu, Jimmy Wu, Zhengyi Luo, Linxi Fan, et al. Self-improving vision-languageaction models with data generation via residual rl. arXiv preprint arXiv:2511.00091, 2025. 2, 8, 17, 19   
[86] Jiazhi Yang, Kashyap Chitta, Shenyuan Gao, Long Chen, Yuqian Shao, Xiaosong Jia, Hongyang Li, Andreas Geiger, Xiangyu Yue, and Li Chen. ReSim: Reliable World Simulation for Autonomous Driving. In NeurIPS, 2025. 2   
[87] Sherry Yang, Yilun Du, Seyed Kamyar Seyed Ghasemipour, Jonathan Tompson, Leslie Pack Kaelbling, Dale Schuurmans, and Pieter Abbeel. Learning interactive real-world simulators. In ICLR, 2024. 2, 8   
[88] Sherry Yang, Jacob Walker, Jack Parker-Holder, Yilun Du, Jake Bruce, Andre Barreto, Pieter Abbeel, and Dale Schuurmans. Video as the new language for real-world decision making. In ICML, 2024. 8   
[89] Seonghyeon Ye, Joel Jang, Byeongguk Jeon, Sejune Joo, Jianwei Yang, Baolin Peng, Ajay Mandlekar, Reuben Tan, Yu-Wei Chao, Bill Yuchen Lin, et al. Latent action pretraining from videos. arXiv preprint arXiv:2410.11758, 2024. 19   
[90] Tianhe Yu, Garrett Thomas, Lantao Yu, Stefano Ermon, James Y Zou, Sergey Levine, Chelsea Finn, and Tengyu Ma. Mopo: Model-based offline policy optimization. In NeurIPS, 2020. 2   
[91] Hongzhi Zang, Mingjie Wei, Si Xu, Yongji Wu, Zhen Guo, Yuanqing Wang, Hao Lin, Liangzhi Shi, Yuqing Xie, Zhexuan Xu, et al. RLinf-VLA: A unified and efficient framework for vla+ rl training. arXiv preprint arXiv:2510.06710, 2025. 17   
[92] Shaopeng Zhai, Qi Zhang, Tianyi Zhang, Fuxian Huang, Haoran Zhang, Ming Zhou, Shengzhe Zhang, Litao Liu, Civu Iin ond Jionamioo Dona A vision lonaua action-critic model for robotic real-world reinforcement learning. arXiv preprint arXiv:2509.15937, 2025. 2, 8   
[93] Jiahui Zhang, Ze Huang, Chun Gu, Zipei Ma, and Li Zhang. Reinforcing action policies by prophesying. arXiv preprint arXiv:2511.20633, 2025. 5, 8   
[94] Jiahui Zhang, Yusen Luo, Abrar Anwar, Sumedh Anand Sontakke, Joseph J Lim, Jesse Thomason, Erdem Biyik, and Jesse Zhang. ReWiND: Language-guided rewards teach robot policies without new demonstrations. arXiv preprint arXiv:2505.10911, 2025. 8   
[95] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE conference on computer vision and pattern recognition, 2018. 8   
[96] Gaoyue Zhou, Hengkai Pan, Yann LeCun, and Lerrel Pinto. DINO-WM: World models on pre-trained visual features enable zero-shot planning. arXiv preprint arXiv:2411.04983, 2024. 8   
[97] Siyuan Zhou, Yilun Du, Jiaben Chen, Yandong Li, Dit-Yan Yeung, and Chuang Gan. RoboDreamer: Learning compositional world models for robot imagination. arXiv preprint arXiv:2404.12377, 2024. 2, 8   
[98] Chuning Zhu, Raymond Yu, Siyuan Feng, Benjamin Burchfiel, Paarth Shah, and Abhishek Gupta. Unified world models: Coupling video and action diffusion for pretraining on large robotic datasets. In RSS, 2025. 8   
[99] Fangqi Zhu, Hongtao Wu, Song Guo, Yuxiao Liu, Chilam Cheang, and Tao Kong. IRASim: Learning interactive real-robot action simulators. arXiv preprint arXiv:2406.14540, 2024. 2, 8   
[100] Fangqi Zhu, Zhengyang Yan, Zicong Hong, Quanxin Shou, Xiao Ma, and Song Guo. WMPO: World modelbased policy optimization for vision-language-action models. arXiv preprint arXiv:2511.09515, 2025. 8   
[101] Wanrong Zhu, Jack Hessel, Anas Awadalla, Samir Yitzhak Gadre, Jesse Dodge, Alex Fang, Youngjae Yu, Ludwig Schmidt, William Yang Wang, and Yejin Choi. Multimodal C4: An open, billion-scale corpus of images interleaved with text. In NeurIPS, 2023. 19   
[102] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, Quan Vuong, Vincent Vanhoucke, Huong T. Tran, Radu Soricut, Anikait Singh, Jaspiar Singh, Pierre Sermanet, Pannag R. Sanketi, Grecia Salazar, Michael S. Ryoo, Krista Reymann, Kanishka Rao, Karl Pertsch, Igor Mordatch, Henryk Michalewski, Yao Lu, Sergey Levine, Lisa Lee, Tsang-Wei Edward Lee, Isabel Leal, Yuheng Kuang, Dmitry Kalashnikov, Ryan Julian, Nikhil J. Joshi, Alex Irpan, Brian Ichter, Jasmine Hsu, Alexander Herzog, Karol Hausman, Keerthana Gopalakrishnan, Chuyuan Fu, Pete Florence, Chelsea Finn, Kumar Avinava Dubey, Danny Driess, Tianli Ding, Krzysztof Marcin Choromanski, Xi Chen, Yevgen Chebotar, Justice Carbajal, Noah

Brown, Anthony Brohan, Montserrat Gonzalez Arenas, and Kehang Han. RT-2: Vision-language-action models transfer web knowledge to robotic control. In CoRL, 2023. 19

# APPENDIX

The appendix is organized as follows:

• In Appendix Sec. IX, we present additional experimental results, including some ablation studies on minor components and visualization of the learned representations.   
• In Appendix Sec. X, we list the comprehensive experimental settings, including hyperparameter configurations and hardware environments.   
• In Appendix Sec. XI, we elaborate on the implementation details of modules of RISE.   
• In Appendix Sec. XII, we provide a conceptual comparison between our method and several highly related works.   
• In Appendix Sec. XIII, we provide more qualitative visualizations.   
In Appendix Sec. XIV, we analyze failure mode of RISE.   
In Appendix Sec. XV, we include additional related work on vision-language-action models.   
In Appendix Sec. XVI, we list the license for each asset used in this paper, i.e., data and pre-trained weights.   
• In Appendix Sec. XVII, we envision the broader impact of the proposed method.

![](images/7.jpg)  
IX. ADDITIONAL RESULTS   
Fig. 7: Task success rate across advantage bins. A clear performance drop is observed from high to low advantage levels, especially in Sorting. This confirms that our policy effectively captures behavior diversity through advantage conditioning.

Can bins with different advantages reveal different performance of the policy? RISE utilizes advantage-based bins to guide RL training. We investigate whether the policy yields diverse task performance when conditioned on different bins. To this end, we evaluate the policy conditioned on high (Bin 10), neutral (Bin 5), and low (Bin 1) advantage bins. Results in Fig. 7 show a performance drop from bin 10 to bin 1, which supports our hypothesis. This performance drop is primarily attributed to sorting errors, as the success rate for sort deteriorates more significantly than for pick-and-place. Furthermore, the agent displays increased instability with lower bin indices. These findings demonstrate that our learned advantages are convincing and that the policy effectively captures the diversity of behaviors through our conditioning RL.

Can extended training of RL baselines match RISE's performance? To verify that our gains are not simply due to more training, we extended the RECAP and DSRL baselines with an extra $5 0 \mathrm { k }$ steps under the same batch size of our method. As shown in Fig. 8, RECAP saturates at a $3 0 \%$ to $5 0 \%$ success rate, while DSRL saturates at $5 \%$ to $1 0 \%$ . In contrast, RISE yields a $+ 3 5 \%$ improvement (boosting success rate from $5 0 \%$ to $8 5 \%$ with only $9 k$ additional steps. We attribute this efficiency to online world model interaction, providing diverse samples to mitigate overfitting.

![](images/8.jpg)  
Fig. 8: Learning dynamics of RL alternatives. Compared to RECAP [2] and DSRL [80], RISE yields significantly higher results, which cannot be attained by the competing methods even with extended training [2] and increased realworld interactions [80].

TABLE VI: Quantitative ablation on the pre-training of our dynamics model.   

<table><tr><td>Method</td><td>PSNR ↑</td><td>LPIPS ↓</td><td>SSIM ↑</td><td>FVD ↓</td><td>EPE ↓</td></tr><tr><td>RISE (w/o pre-train)</td><td>20.95</td><td>0.11</td><td>0.78</td><td>83.36</td><td>1.09</td></tr><tr><td>RISE (Ours)</td><td>23.90</td><td>00.07</td><td>0.82</td><td>66.84</td><td>0.54</td></tr></table>

What is the impact of pre-training and task-centric strategies on the generation quality of future dynamics? We investigate the impact of strategies on the generation quality of future dynamics. As shown in Table VI, pre-training significantly enhances video generation fidelity. Moreover, Fig. 10 provides visual comparisons, revealing that ablated variants (specifically w/o task-centric and w/o pre-train) suffer from action misalignment and severe blurring, whereas our method maintains high consistency with ground truth dynamics. Additionally, a sample-wise optical flow analysis in Fig. 9 isolates the role of the task-centric mechanism. The results demonstrate that this objective effectively enhances motion sensitivity, yielding sharper and more physically coherent predictions.

# X. ReaL-WorLD EXPERiMEntal DETailS

# A. Task Evaluation Standard

To provide a fine-grained analysis of policy performance beyond binary success, we define a quantitative evaluation rubric detailed in Table VII. Given that our tasks involve multistage and long-horizon planning (as qualitatively illustrated in Figure 16), a simple success/failure metric fails to capture the incremental progress of the agent. Therefore, we decompose each task into distinct sub-goals, with a total score of 10 per episode to ensure consistency across different tasks. Throughout the paper, each of our evaluation results is based on an average score of 20 autonomous trials.

![](images/9.jpg)  
Fig. 9: Task-centric versus non-task-centric during pretrain stage. The optical flow maps demonstrate that our method captures action adherence more effectively during the initial stages of pre-training.

For the Dynamic Brick Sorting task, the scoring mechanism focuses on both manipulation robustness and classification accuracy. As the task involves processing a stream of objects, points are accumulated dynamically: successful grasping rewards the robot's low-level control, while correct placement into color-matched bins rewards semantic understanding. The score is capped at 10 to represent perfect clearing of the workspace.

For the Backpack Packing and Box Closing tasks, which are strictly sequential, we adopt a milestone-based scoring system. As shown in Table VII, these tasks are divided into four logical phases, with intermediate rewards assigned upon the completion of each sub-goal. This stepwise evaluation allows us to pinpoint exactly where a policy might degrade—whether during the initial interaction with deformable objects or during precision-critical phases like zipping or tab insertion.

TABLE VII: Task evaluation standard.   

<table><tr><td>Task</td><td>Sub-goals</td><td>Total</td><td>Score</td></tr><tr><td>Conveyor</td><td>Grasp brick Place in matched bin Workspace cleared</td><td>10</td><td>1.0 each 1.5 each 10.0 max</td></tr><tr><td>Backpack</td><td>Open bag &amp; Insert items Lift to settle contents Zip halfway Zip fully</td><td>10</td><td>2.5 5.0 7.5 10.0 max</td></tr><tr><td>Box</td><td>Load cup Fold side flaps Fold rear flap Tuck locking tab</td><td>10</td><td>2.5 5.0 7.5 10.0 max</td></tr></table>

# B. Real-World Deployment

To bridge the gap between the discrete, low-frequency inference of the VLA model and the continuous, high-frequency requirements of real-world robotic control, we implemented an asynchronous control framework operating directly in joint space. Specifically, the VLA policy predicts action chunks with a horizon of $H ~ = ~ 5 0$ steps at a relatively low inference frequency, while the robot controller executes joint commands at a $3 0 ~ \mathrm { H z }$ frequency. Instead of executing these chunks sequentially, which would cause motion freezing during inference, we adopt a Temporal Ensembling strategy that continuously integrates newly predicted action chunks into a running execution plan.

This integration is governed by a linear weighting scheme designed to smooth out transitions and suppress highfrequency jitter. When a new action chunk $\mathbf { a } ^ { \mathrm { n e w } }$ is received from the inference thread, it overlaps with the unexecuted portion of the existing action sequence $\mathbf { a } ^ { \mathrm { { o l d } } }$ in the buffer. For any time step $t$ within this overlapping window, the final executed action command $\mathbf { a } _ { t } ~ \in ~ \mathbb { R } ^ { 1 4 }$ (corresponding to the bi-manual setup in Figure 11) is derived via a time-varying linear interpolation between the previous plan $\mathbf { a } ^ { \mathrm { { o l d } } }$ and the new prediction $\mathbf { a } ^ { \mathrm { n e w } }$ .This ensures that the robot's trajectory is primarily guided by the established plan at the beginning of the update to maintain continuity, while gradually shifting priority to the latest sensory observations towards the end.

# XI. IMPLeMENtaTion DEtaiLS

# A. Task-specific Data Composition

Dynamic Brick Sorting includes 3063 human demonstration data and 610 policy rollout data. Backpack Packing covers 2478 human demonstrations and 507 policy rollout data. Box Closing features 2286 human demonstrations, 524 policy rollouts, and 540 human corrections (DAgger) data.

# B. Dynamics Model

Our dynamics model operates on multi-view RGB observations $( 1 9 2 \times 2 5 6 )$ captured from top-down and bilateral wrist cameras, conditioned on future actions. We employ a Flow Matching objective for training. For timestep scheduling, we adopt the Logit-Normal distribution following SD3 [21], defined as $\mathrm { l o g i t } ( t ) \sim \mathcal { N } ( m , s ^ { 2 } )$ ,with $m = 0 . 2$ and $s = 1 . 0$ .

![](images/10.jpg)  
0a adhere to control actions.

![](images/11.jpg)  
Fig. 11: Experimental setup. We utilize a bi-manual platform for our tasks. Each arm possesses 6 DoF along with a 1-DoF gripper, equipped with a wrist-mounted camera. To provide a global view, a top-down camera is positioned centrally between the arms at a height of approximately $0 . 7 5 \mathrm { ~ m ~ }$ The control frequency is set to $3 0 \mathrm { H z }$ Top Left: We apply Gripper A for brick sorting and backpack packing, while applying Gripper B for box closing for the higher precision requirement.

Optimization is performed using AdamW with a constant learning rate of $1 \times 1 0 ^ { - 4 }$ after a linear warmup for $2 \mathrm { k }$ steps. During inference, we solve the flow ODE using the Euler discrete formulation, with 50 denoising steps. See Table VIII for more configurations.

# C. Value Model

The training configurations of the value model are listed in Table IX. For each task, the total training takes about $5 0 \mathrm { k }$ steps. For the first $1 0 \mathrm { k }$ steps, we apply progress estimate loss only, whereas for the remaining steps, we apply both progress estimate and Temporal Difference learning loss jointly. Notably, both dynamics model and value model are kept frozen during the self-improving loop for policy optimization.

TABLE VIII: Hyper-parameters of dynamics model.   

<table><tr><td>Hyperparameter</td><td>Value</td></tr><tr><td>Basics</td><td></td></tr><tr><td>Model initialization</td><td>GE-Base [59]</td></tr><tr><td>Input / Prediction frames</td><td>4 / 25</td></tr><tr><td>Number of views</td><td>3</td></tr><tr><td>Sampling frequency (pre-train / Fine-tune)</td><td>30 / 15 Hz</td></tr><tr><td>Optimization</td><td></td></tr><tr><td>Training steps (pre-train / Fine-tune)</td><td>120k / 50k</td></tr><tr><td>Batch size (pre-train / Fine-tune)</td><td>512 / 64</td></tr><tr><td>Optimizer</td><td>AdamW</td></tr><tr><td>Learning rate</td><td>1 × 10−4</td></tr><tr><td>Conditioned noise level σ</td><td>0.2</td></tr></table>

# D. Policy Optimization

The policy first gets warmed up mainly following the offline RL approach [2] with two differences. RECAP discretizes the labeled advantages into binary bins, yet we find that discretizing advantages into 10 bins with uniform intervals yields higher results. Moreover, directly assigning human demonstrations to the highest bins while labeling only the policy rollout data stabilizes learned behavior. These two discrepancies might emerge from the fact that our model initialization $\pi _ { 0 . 5 }$ is not pre-trained with advantage condi-$\pi _ { 0 . 6 } ^ { * }$ where RECAP is instantiated. Subsequently, we start the selfimproving loop with configurations listed in Table X.

# E. Baseline Implementation

Throughout this paper, all policy variants, including baseline and our policy, are instantiated on pre-trained $\pi _ { 0 . 5 }$ to fairly evaluate the effectiveness of various post-training strategies.

a $\pi _ { 0 . 5 }$ : This variant is fine-tuned on our human demonstration corpus only via imitation learning, without using policy rollout or human correction data.

b) DSRL: The overall training configurations follow the official implementation of DSRL [80]. We utilize the $\pi _ { 0 . 5 }$ model [8] as the base policy. To adapt the policy, we initialize the replay buffer with 10 trajectories collected from the base policy sampled with standard Gaussian noise $w \sim \mathcal { N } ( 0 , I )$ followed by 70 online steering episodes to fine-tune the behavior.

![](images/12.jpg)  
F1Conceptual comparisons wih hihly-related work. Different from prir works that heavily eyon ffpoliy o   [  a-L model as an interactive environment.

TABLE IX: Hyper-parameters of value model.   

<table><tr><td>Hyperparameter</td><td>Value</td></tr><tr><td>Basics</td><td></td></tr><tr><td>Model initialization</td><td>π0.5 [8]</td></tr><tr><td>Input frames</td><td>1</td></tr><tr><td>Number of views</td><td>3</td></tr><tr><td>Optimization</td><td></td></tr><tr><td>Training steps</td><td>50k</td></tr><tr><td>Batch size</td><td>64</td></tr><tr><td>Optimizer</td><td>AdamW</td></tr><tr><td>Learning rate</td><td>2.5 × 10−5</td></tr><tr><td>Value discount factor</td><td>0.995</td></tr></table>

TABLE X: Hyper-parameters of policy self-improving.   

<table><tr><td>Hyperparameter</td><td>Value</td></tr><tr><td>Batch size</td><td>64</td></tr><tr><td>Optimizer</td><td>cosine</td></tr><tr><td>Learning rate</td><td>1 × 10−4</td></tr><tr><td>Minimum learning rate ratio</td><td>0.1</td></tr><tr><td>Rollout ema decay rate</td><td>0.995</td></tr><tr><td>Action chunk size</td><td>50</td></tr><tr><td>Action dimension</td><td>14</td></tr></table>

c) PPO: We initialize the PPO policy via a pre-trained $\pi _ { 0 . 5 }$ model. At the rollout stage, we sample real-world trajectories, preserving the inference noise and log probabilities calculated according to RLinf [91]. During training, we use this stored inference noise to generate on-policy actions with gradient. We then compute the PPO loss by combining these actions with the new and old log probabilities and advantages. The PPO policy is updated by the PPO loss.

d) DAgger: Due to hardware constraints that preclude high-frequency mode switching, we adopt a singleintervention protocol where the human supervisor takes over upon imminent failure and completes the episode. This variant is trained on both expert demonstrations and additional human correction data via imitation learning.

e)RECAP: This variant follows the recipe of the policy warm-up stage, detailed in Sec. XI-D.

# XII. CONCEPTUAL COMPARISONS WITH Highly-Related Work

We conceptually compare our method with highly-related work in Fig. 12. Contrary to prior methods that learn from off-policy data through costly real-world interactions, RISE enables on-policy reinforcement learning with a learned world model that generates new states and assigns advantage for each action chunk.

# XIII. QUALITATIVE VISUALIZATIONS

Compositional World Model. We visualize rollout trajectories conditioned on distinct action sequences. As shown in Fig. 15, the dual-arm robot starts with the left arm grasping a blue brick. The expert trajectory executes a smooth pickand-place operation into the target (blue) box, accompanied by an increasing reward curve. Similarly, the rollout driven by optimized actions exhibits a comparable trend. Notably, the generated video maintains high fidelity, accurately capturing complex environmental dynamics such as the operating conveyor belt. The corresponding reward curve shows improvement but remains slightly below the expert baseline, likely due to minor deviations in the optimized actions or subtle visual artifacts in the imagination. In contrast, the suboptimal trajectory clearly depicts the arm misplacing the brick into the wrong (yellow) box. Consequently, the reward rises during the picking phase but drops significantly once the arm moves toward the incorrect target. These results demonstrate the reliability of our world model in capturing both visual realism and logical consistency.

Dynamics Model. We provide a comprehensive visual assessment to benchmark our dynamics model against state-of-theart alternatives. As shown in Fig. 19, our method distinctly outperforms other approaches, particularly in maintaining high image quality and precise action alignment. Extending this analysis, Fig. 18 presents additional rollout results on the Galaxea and Agibot World environments, confirming our model's consistency in complex domains.

![](images/13.jpg)  
alivizats v ooepab success and failure, highlighted in green and red, respectively.

![](images/14.jpg)  
al two losses to feature both visual sensitivity and numerical stability.

value model in Fig. 14.

# XIV. FAILURE MODES

Value Model. We showcase the predicted value trajectory over time alongside corresponding visual observations in Fig. 13. Green regions indicate successful execution, while red regions highlight inferior or suboptimal actions. The value model assigns increasing scores during successful executions (e.g., accurate sorting, stable grasping, and successful cover closure), while degrading when subtle failures occur, such as missed grasps, failure to release, or the cover getting stuck. Moreover, we visualize the impact of each loss for training

We depict representative failure behaviors of the RISE policy in Fig. 17. In Dynamic Brick Sorting, failures stem from temporal inconsistency, manifesting as tracking failure or grasp slippage, alongside classification noise. In Backpack Packing, high deformability induces stowing failure and lifting instability, while surface compliance leads to zipper stuck or miss. In Box Closing, tight geometric tolerances cause incomplete loading, whereas bi-manual synchronization errors result in flap misalignment or tab deformation.

# XV. ADDITIONAL RELATED WORK ON VLA MODELS

One recent breakthrough in robot learning is the VLA framework that integrates general-purpose vision-language models with low-level robotic control. Building off pre-trained vision-language models, RT2 [102] and OpenVLA [46] represent actions as discretized bins following the training procedure of language models. OpenVLA-OFT [47] parallelizes the decoding process of chunked actions to improve inference latency. To overcome the multi-modality issue of robot actions where a variety of actions are correlated with the same state, GROOT [6], $\pi$ -series [7, 8, 2], and RDT [62] further incorporate action generation with diffusion or flow matching-based architecture inspired by diffusion policy [18]. The massive training of these models is primarily supported by teleoperated robot datasets [71, 11, 43]. Other data corpora derived from simulators [70, 53], wearable devices [19, 83], neural synthesis [41], and generic internet [101] are also considered for the lack of costly real-world robot data. Effective approaches are proposed to incorporate heterogeneous data sources uniformly, even without sufficient action labels [12, 89, 42]. Despite advanced architecture and data scaling, VLAs still struggle with complex manipulation that requires high dexterity and precision [85, 25, 2], where our self-improving approach excels.

# XVI. LIcENsE OF AssETS

Our dynamics model is built on pre-trained Genie Envisioner [59] under the Apache License 2.0. The pre-training of our dynamics model leverages two large-scale public datasets, where Agibot World [11] is under CC BY-NC-SA 4.0 and Galaxea [43] is under Apache-2.0 license. Some comparisons of the dynamics model are conducted on the Bridge dataset [81] under Creative Commons Attribution 4.0 International License. Additionally, Cosmos-Predict2.5 [1] is applied as a baseline under the Apache License 2.0. Both our policy and value model are initialized from the pre-trained $\pi _ { 0 . 5 }$ [8] under the Apache License 2.0.

# XVII. BROADER IMPACT

Overall, this work contributes to a growing vision of robots that learn continuously and efficiently by reasoning about the consequences of their actions via imagination. By improving robustness without excessive physical data collection costs, this work may contribute to safer and more reliable robotic systems that assist humans in physically demanding or hazardous tasks.

![](images/15.jpg)  
u soR where the rewards become negative.

![](images/16.jpg)  
o THn ikorMiulaoecpac. Bottom: Achieving high-precision bi-manual control in Box Closing.

![](images/17.jpg)  
or result in unsuccessful folding and tucking.

![](images/18.jpg)  
Fig. 18: Dynamics model rollouts. Each video clip is ordered top to bottom.

![](images/19.jpg)  
Fig. 19: Comparisons with other generative counterparts.