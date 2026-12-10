# Mem-T：为长时间记忆智能体密集奖励

阎伟岳1，彭博慈1，范宣博1，郭家鑫1，李乾坤2†，张炎1† 1北京大学 2南洋理工大学 ywyue25@stu.pku.edu.cn ‡ 通讯作者。 https://github.com/yanweiyue/Mem-T https://huggingface.co/EdwinYue/Mem-T-4B

摘要 自主记忆智能体通过自我管理记忆的处理、存储和检索，突破了预定义的记忆处理管道，因其自主性和适应性而受到越来越多的关注。然而，现有的训练范式仍然受限：智能体通常在获得稀疏和延迟的奖励之前，需要长时间遍历记忆操作序列，这妨碍了记忆管理策略的真正端到端优化。为了解决这一局限，我们提出了Mem-T，这是一种自主记忆智能体，能够与轻量级层次记忆数据库接口，以对流输入进行动态更新和多轮检索。为有效训练长时间跨度的记忆管理能力，我们进一步提出了MoT-GRPO，这是一种基于树的强化学习框架，通过记忆操作树反向传播和事后信用分配，将稀疏的终端反馈转化为密集的逐步监督，从而实现记忆构建和检索的联合优化。大量实验表明，Mem-T表现优秀，超越了如A-Mem和Mem0等框架，提升幅度高达14.92%；同时，Mem-T在准确性和效率的帕累托前沿上表现出色，相较于GAM减少每个查询的推理词元约24.45%，且不牺牲性能。

## 1. 引言

随着大语言模型（LLMs）迅速发展为强大的智能体，它们在各个领域取得了显著的成功。然而，由于基础模型有限的上下文窗口，人工智能智能体在长期不一致性和在延续的多轮交互中上下文遗忘方面面临固有挑战。作为一个有前景的前沿，记忆系统动态构建并利用历史交互中的记忆，从而在有限的上下文窗口之外维持时间一致性和长期智能，因此已成为现代智能体系统的核心组成部分。

![](images/1.jpg)  
Figure 1 | The paradigm comparison between the previous trainable memory agent and Mem-T.

追踪记忆系统的演变，早期框架如 MemGPT [Packer et al., 2023]、Mem0 [Chhikara et al., 2025] 和 A-Mem [Xu et al., 2025] 主要依赖手工设计的提示和启发式规则，指导冻结的大型语言模型在填充预定义的记忆结构时进行操作。因此，它们的性能本质上受到基础模型指令跟随能力和严格的人为先验的限制，常常导致次优结果 [Wu et al., 2025a, Xiong et al., 2025]。相比之下，最近的研究如 Memory-R1 [Yan et al., 2025b]、Mem-α [Wang et al., 2025] 和 MemTool [Lumer et al., 2025] 采用强化学习（例如 GRPO [Shao et al., 2024]）来训练大型语言模型，使其形成动态记忆管理和检索的自适应策略，通常被称为记忆智能体。这一转变构成了根本性范式变更，将记忆管理从静态的指令遵循转变为自适应策略优化的问题 [Hu et al., 2026b]。然而，当前训练记忆智能体的范式仍然受到时间信用分配的基本限制 [Pignatelli et al., 2024]，即在长时间记忆操作序列中难以将稀疏和延迟的奖励归因于因果行动。这一限制在以记忆为中心的任务中尤为突出，智能体可能在数百万个标记的上下文中执行数百次记忆操作，经历约 500 个回合，才会收到来自零星问答准确性信号的二进制 0/1 奖励 [Tan et al., 2025, Wu et al., 2025a]。现有方法未能弥补这一差距，因为它们在所有记忆操作中无差别地传播稀疏的终端奖励，而没有密集的监督或过程级归因 [Wang et al., 2025, Yan et al., 2025b]。因此，这种极端稀疏性阻碍了对完整记忆操作轨迹的有效优化。更正式地说：我们如何实现一个完全可训练的记忆智能体框架，联合优化记忆构建和检索，并通过密集奖励和准确的过程级归因进行监督？

为了解决这一挑战，我们提出了Mem-T，一种在名为记忆操作树引导的GRPO（MoT-GRPO）下优化的简化层次记忆智能体，基于过程监督和以归因为中心的训练范式。从功能上讲，Mem-T整合了三个核心能力：(i) 形成操作和 (ii) 演化操作，以在动态信息流中维护和优化层次记忆数据库，以及 (iii) 一种检索操作，进行多轮自主搜索以提供准确的记忆线索。为了共同优化这些组件，MoT-GRPO采用了一种双轨训练机制，整合了记忆检索和构建。为了优化记忆检索，它构建多个记忆操作树（MoT）以探索多样的轨迹，利用分支拓扑将稀疏的结果奖励反向传播到中间节点，从而生成密集的过程级信号并识别关键搜索路径。为了优化记忆构建，MoT的效用通过事后归因明确归属回源记忆项，监督相应的形成和演化操作。这一范式有效减轻了奖励稀疏性和归因模糊性，使记忆交互既可解释又可学习。我们的贡献可以总结为： • 统一记忆框架。我们提出了Mem-T，一种采用层次结构的简化记忆管理智能体，整合了事实记忆、经验记忆和工作记忆，并智能地协调记忆操作的完整生命周期。 • 树引导优化。我们提出了MoT-GRPO，一种基于记忆操作树的范式，通过节点级奖励反向传播和事后归因来解决时序信用分配问题。通过将稀疏的终端奖励转变为对中间操作的密集监督，它实现了记忆形成、演化和检索的联合优化。 • 实验评价。对四个记忆基准进行的全面评估表明，Mem-T在保持更优的帕累托前沿的同时实现了最先进的性能，与GAM和A-Mem基线相比，在F1值上提升了高达14.92%，每个查询的推理词元减少了约24.45%。

## 2. 相关工作

记忆智能体架构。近年来，记忆智能体迅速发展，从基于启发式的方法系统（如 Memory-Bank [Zhong et al., 2024] 和 MemGPT [Packer et al., 2023]）演变为更具智能体特征的架构，包括 Mem0 [Chhikara et al., 2025]、MemOS [Li et al., 2025] 和 A-Mem [Xu et al., 2025]。功能上，先前的研究可以分为三类：(I) 事实记忆，保留声明性知识以保证长期一致性 [Zhong et al., 2024]；(II) 经验记忆，从轨迹中提炼经验以支持持续自我改进 [Zhao et al., 2024]；(III) 工作记忆，管理动态上下文以应对持续任务 [Wu et al., 2025b]。操作上，记忆生命周期包括 (I) 形成，将原始上下文转化为高价值记忆；(II) 演化，将新见解与现有记忆整合。表 1 | 不同记忆智能体系统的比较。x: 不包括；: 包括但基于启发式；s: 包括且可训练。缩写：Fact.=事实记忆，Exp.=经验记忆，Work.=工作记忆，Form.=记忆形成，Evol.=记忆演化，Retr.=记忆检索，Proc. Attr.=过程归因。

<table><tr><td rowspan="2">Method</td><td colspan="3">Functions</td><td colspan="3">Operations</td><td rowspan="2">Proc. Attr.</td></tr><tr><td></td><td></td><td></td><td>Fact. Exp. Work. Form. Evol. Retr.</td><td></td><td></td></tr><tr><td>MemAgent</td><td>X</td><td>x</td><td></td><td>DD</td><td>5</td><td>x</td><td>×</td></tr><tr><td>Context-Folding</td><td>x</td><td>x</td><td>Ds</td><td></td><td>*</td><td>x</td><td>x</td></tr><tr><td>Memory-R1</td><td></td><td>x</td><td>x</td><td>x</td><td>ss</td><td></td><td>x</td></tr><tr><td>Mem-α</td><td></td><td>x</td><td>0</td><td></td><td></td><td>xx</td><td>x</td></tr><tr><td>MemSearcher</td><td>SOD</td><td>x</td><td>x</td><td>x</td><td>x</td><td></td><td>x</td></tr><tr><td>LightSearcher</td><td>x</td><td>0</td><td>x</td><td>*</td><td>x</td><td>S</td><td>x</td></tr><tr><td>Mem-T</td><td>S</td><td>5</td><td>S</td><td>S</td><td>S</td><td>S</td><td>S</td></tr></table>

存储；以及（III）检索，从记忆库中执行准确的检索。如表1所示，尽管我们的Mem-T设计简化，但涵盖了所有三个功能类别和操作阶段。

记忆智能体的强化学习。随着记忆系统在复杂性上不断扩展，基础模型在管理记忆方面的有效性逐渐成为主要性能瓶颈。因此，强化学习（RL）已成为赋予大型语言模型（LLM）自适应记忆管理能力的核心范式 [Hu et al., 2026b]。当前研究涵盖广泛的领域，从短期工作记忆到长期事实和经验记忆。 工作记忆。RL已被用于使智能体在单一任务中自主管理执行上下文 [Chen et al., 2025a, Yu et al., 2025]，特别是在深度研究和网页浏览等环境中 [Sun et al., 2025, Ye et al., 2025a, Zhou et al., 2025]。 长期事实记忆。先前的工作针对记忆管理的不同阶段：Memory-R1 [Yan et al., 2025b] 强调记忆的演变，Mem-α [Wang et al., 2025] 同时关注形成与演变，而 MemSearcher [Yuan et al., 2025] 则专注于训练智能体利用检索工具。 长期经验记忆。诸如 LightSearcher [Lan et al., 2025] 和 MemRL [Zhang et al., 2026] 的方法改善了技能的获取、精炼和重用。尽管取得了这些进展，基于RL的方法在稀疏奖励和长时间跨度环境中的时间信用分配方面仍存在局限，妨碍了在整个记忆构建和利用管道中有效的优化，如表1所示。

## 3. 方法

## 3.1. Mem-T 工作流程

层次记忆定义。我们考虑智能体与连续信息流 $X = \{ x _ { 1 } , x _ { 2 } , \ldots , x _ { T } \}$ 进行交互。在每个时间步 $t$，对应于当前块 $x _ { t }$ 的处理，系统维护一个层次记忆状态 $\textstyle { \mathcal { M } } _ { t }$。

$$
\mathcal { M } _ { t } = \langle \mathcal { M } _ { t } ^ { \mathrm { w o r k } } , \mathcal { M } _ { t } ^ { \mathrm { f a c t } } , \mathcal { M } _ { t } ^ { \mathrm { e x p } } , \mathcal { M } _ { t } ^ { \mathrm { r a w } } \rangle .\tag{1}
$$

![](images/2.jpg)  
Figure 2 | The overall framework of our proposed Mem-T.

在这个层次结构中，工作记忆 $ ( M _ { t } ^ { \mathrm { w o r k } } ) $ 在每一步迭代更新简明摘要，保持每个回合内的一致性。长期记忆由三个模块组成：事实记忆 $ ( M _ { t } ^ { \mathrm { f a c t } } ) $ 存储宣言性知识，经验记忆 $ ( \boldsymbol { M } _ { t } ^ { \mathrm { e x p } } ) $ 捕获程序性知识，原始记忆 $ ( M _ { t } ^ { \mathrm { r a w } } ) $ 归档跨会话的原始数据。形式上，我们有：

$$
\begin{array} { r l } & { M _ { t } ^ { \mathrm { f a c t } } = \{ m _ { i } ^ { \mathrm { f a c t } } \mid m _ { i } ^ { \mathrm { f a c t } } = ( f _ { i } , t _ { i } ^ { \mathrm { s t a r t } } , t _ { i } ^ { \mathrm { e n d } } ) \} _ { i = 1 } ^ { N _ { f } } , } \\ & { M _ { t } ^ { \mathrm { e x p } } = \{ m _ { j } ^ { \mathrm { e x p } } \mid m _ { j } ^ { \mathrm { e x p } } = ( e _ { j } , t _ { j } ^ { \mathrm { s t a r t } } , t _ { j } ^ { \mathrm { e n d } } ) \} _ { j = 1 } ^ { N _ { e } } , } \\ & { M _ { t } ^ { \mathrm { r a w } } = \{ m _ { l } ^ { \mathrm { r a w } } \mid m _ { l } ^ { \mathrm { r a w } } = ( x _ { l } , t _ { l } ^ { \mathrm { r a w } } ) \} _ { l = 1 } ^ { t } , } \end{array}\tag{2}
$$

其中每个 $m^{(\cdot)}$ 代表一个原子记忆单元。具体而言，$f_{i}$ 和 $e_{j}$ 分别表示由有效时间窗口 $[t^{\mathrm{start}}, t^{\mathrm{end}}]$ 约束的具体事实和策略。记忆操作管道。在这个层次化记忆的基础上，我们将智能体的交互形式化为双轨决策过程，包括连续记忆构建和按需记忆利用。第一阶段：连续记忆构建。当智能体处理输入流 $x_{t}$ 时，它通过记忆形成策略 $\pi_{\mathrm{form}}$ 主动构建新的记忆候选。该策略扫描原始输入以识别显著信息，并在形成动作空间 $\mathcal{A}_{\mathrm{form}} = \{\mathrm{CrtFact, CrtExp, CrtRaw, UpdWork}\}$ 上操作。这里，CrtFact、CrtExp 和 CrtRaw 分别提取原子声明事实、程序策略和原始数据，而 UpdWork 更新会话级工作摘要。正式情况下，形成过程被定义为：

$$
\begin{array} { r l r } & { } & { a _ { \mathrm { f o r m } } \sim \pi _ { \mathrm { f o r m } } ( \cdot | x _ { t } , M _ { t } ^ { \mathrm { w o r k } } ) , \quad a _ { \mathrm { f o r m } } \subseteq \mathcal { A } _ { \mathrm { f o r m } } , } \\ & { } & { M _ { t } ^ { \mathrm { c a n d } } = \{ m \mid m  \mathrm { E x e c u t e } ( o p ) , \forall o p \in a _ { \mathrm { f o r m } } \} , } \end{array}\tag{3}
$$

其中 $M _ { t } ^ { \mathrm { c a n d } }$ 表示从 $x _ { t }$ 中提取的候选记忆集合。对于每个候选记忆 $m \in M _ { t } ^ { \mathrm { c a n d } }$，记忆演化策略 $\pi _ { \mathrm { e v o l } }$ 将其整合到 $\mathcal { M } _ { t }$ 中。具体来说，策略考虑与 $m _ { : }$ 相关的 $\mathcal { M } _ { t }$ 中的记忆，并从动作空间 $\mathcal { A } _ { \mathrm { e v o l } } = \{ \mathtt { A D D }$ , UPDATE, DELETE, IGNORE}$ 中随机采样一个演化动作 $a _ { \mathrm { e v o l } } \sim \pi _ { \mathrm { e v o l } } ( \cdot \mid m , M _ { t } )$。综上所述，这些动作定义了要添加的记忆集合 $( \Delta ^ { + } )$ 和要移除的记忆集合 $\left( \Delta ^ { - } \right)$：

$$
\begin{array} { r l } & { \Delta ^ { + } = \{ m | a _ { \mathrm { e v o l } } = \mathrm { A D D } \} \cup \{ m _ { \mathrm { r e f i n e d } } | a _ { \mathrm { e v o l } } = \mathrm { U P D A T E } \} , } \\ & { \Delta ^ { - } = \{ m _ { \mathrm { t a r g e t } } | a _ { \mathrm { e v o l } } = \mathrm { D E L E T E } \} \cup \{ m _ { \mathrm { o l d } } | a _ { \mathrm { e v o l } } = \mathrm { U P D A T E } \} . } \end{array}\tag{4}
$$

因此，记忆存储相应地被更新：

$$
\ M _ { t + 1 } = ( M _ { t } \setminus \Delta ^ { - } ) \cup \Delta ^ { + } .\tag{5}
$$

第二阶段：按需记忆检索。基于构建的记忆库 $\begin{array} { r } { \boldsymbol { M } _ { t } , } \end{array}$ 当查询 $q$ 出现时，智能体采用多轮检索进行响应。在此过程中，记忆检索策略 $\pi _ { \mathrm { r e t r } }$ 从检索动作空间 $\mathcal { A } _ { \mathrm { r e t r } ; }$ 中选择动作，该空间包括对每个记忆模块的查询和一个终止信号：

$$
\mathcal { R } _ { \mathrm { r e t r } } = \{ \mathtt { S e a r c h } ( r , \mathrm { k e y } , \mathrm { t o p k } ) \ | \ r \in \mathcal { M } _ { t } \} \cup \{ \mathrm { F i n i s h } \} ,\tag{6}
$$

其中 r 是要检索的记忆类型，key 是检索查询。与单步检索不同，$\pi _ { \mathrm { r e t r } }$ 作为序列决策策略运行。在每一步 $k$ ，基于查询 q 和历史上下文 $h _ { k - 1 }$ ，该上下文包含已检索的相关记忆集 $\boldsymbol { \mathcal { M } } _ { k - 1 } ^ { \mathrm { r e l } }$ 和推理状态 $\mathfrak { z } _ { k - 1 }$ ，策略采样一个动作 $a _ { k }$ 。

$$
a _ { k } \sim \pi _ { \mathrm { r e t r } } ( \cdot \mid q , M _ { t } , h _ { k - 1 } ) , \quad a _ { k } \in \mathcal { A } _ { \mathrm { r e t r } } .\tag{7}
$$

这个迭代过程通过聚合每个搜索步骤的观察，积累了相关记忆集 $\boldsymbol { \mathcal { M } } ^ { \mathrm { r e l } }$。最后，当策略选择完成动作时，循环终止，表示收集到的信息足以支持最终答案 $y \sim P _ { \theta } ( \cdot \mid q , M ^ { \mathrm { r e l } } )$。

## 3.2. MoT-GRPO 用于记忆检索

在长时间跨度的场景中，记忆操作链变得非常长，使得信用分配和奖励稀疏成为主要挑战。为了解决这些问题，我们提出了记忆操作树GRPO（MoT-GRPO），灵感来自于之前的强化学习方法[Ji et al., 2025, Shao et al., 2024]。 记忆操作树构建。在检索阶段，为了实现高效的推演生成并获得密集的中间信号，我们采用了迭代分支推演方法来构建记忆操作树（MoT）。正式地，我们将MoT中的一个节点定义为一个元组 $\nu = \langle a _ { r e t r } , h \rangle$，表示特定操作 $a _ { r e t r } \in \mathcal { A } _ { \mathrm { r e t r } }$ 及推理上下文 h。对于每个查询，我们初始化一组 G 个独立的MoTs $\{ \mathcal { T } _ { 0 } ^ { ( i ) } \} _ { i = 1 } ^ { G }$。每棵树 $\mathcal { T } _ { 0 } ^ { ( i ) }$ 最初包含一个单一的种子轨迹 $\tau ^ { ( i ) }$，该轨迹是通过从根状态 $( q , \mathcal { M } _ { t } , h _ { 0 } = \emptyset )$ 进行完整推演获得的。

$$
\mathcal { T } _ { 0 } ^ { ( i ) } = \{ \tau ^ { ( i ) } \} , \quad i = 1 , \dots , G
$$

$$
\tau ^ { ( i ) } = ( \nu _ { 1 } ^ { ( i ) } , \nu _ { 2 } ^ { ( i ) } , \ldots , \nu _ { L _ { i } } ^ { ( i ) } ) , \mathrm { w h e r e } \nu _ { k } ^ { ( i ) } = \langle a _ { k } ^ { ( i ) } , h _ { k } ^ { ( i ) } \rangle .\tag{8}
$$

随后，我们在 M 次扩展回合中迭代地对每个 $\mathscr { T } ^ { ( i ) }$ 进行加密。在每个扩展回合 $j \in \{ 1 , \dots , M \}$ 中，我们随机从每棵树 $\mathcal { T } _ { j - 1 } ^ { ( i ) }$ 中抽取 $N _ { \nu }$ 个非终端中心节点 $\{ \upsilon _ { n } ^ { * } \} _ { n = 1 } ^ { N _ { \upsilon } }$。对于每个节点 $\nu ^ { * }$ 及其对应的上下文历史 $h _ { \nu ^ { * } }$，策略执行新的推演以生成分支轨迹 Tbranch：

$$
\begin{array} { r } { \tau _ { \mathrm { b r a n c h } } \sim \pi _ { \mathrm { r e t r } } ( \cdot \mid q , M _ { t } , h _ { \nu ^ { * } } ) , } \\ { \tau _ { \mathrm { n e w } } = \mathrm { P a t h } ( \nu ^ { * } ) \oplus \tau _ { \mathrm { b r a n c h } } . } \end{array}\tag{9}
$$

新生成的轨迹随后被嫁接到树上，更新其状态为 $\mathcal { T } _ { j } ^ { ( i ) }$。经过 M 轮，这个过程产生了最终的 G 个运动目标集合 $\{ \mathcal { T } _ { M } ^ { ( i ) } \} _ { i = 1 } ^ { G }$ 节点级奖励反向传播。我们不仅依赖稀疏的终端奖励，还为每个节点 $\nu$ 分配一个密集奖励 $R ( \nu )$，综合即时检索质量和预期未来成功。形式上，对于具有检索记忆 $\boldsymbol { \mathcal { M } } _ { \boldsymbol { \nu } } ^ { \mathrm { r e l } }$ 的节点 v，我们定义奖励为：

$$
R ( \nu ) = \mathbb { I } _ { \mathrm { f m t } } ( \nu ) \cdot ( \alpha \cdot \mathrm { E v i d } ( \nu ) + \mathrm { P e r f o r m } ( \nu ) )\tag{10}
$$

这里，$\mathbb { I } _ { \mathrm { f m t } } ( \nu )$ 用作二元有效性掩码，以确保工具调用的语法正确性；Evid(u) 衡量即时证据密度，计算为在 $\boldsymbol { \mathcal { M } } _ { \nu } ^ { \mathrm { r e l } }$ 中检索到的真实证据的比例；而 Perform(ν) 表示节点 v 的预期终端性能。对于叶节点，它被定义为通过 F1 分数或准确率衡量的答案质量。对于内部节点，它的计算方式为所有子节点 Ch(ν) 的 Perform(·) 的平均值：

$$
\mathrm { P e r f o r m } ( \nu ) = \left\{ \begin{array} { l l } { \mathrm { F 1 } ( \nu ) , } & { \nu \in \mathcal { V } _ { \mathrm { l e a f } } , } \\ { \frac { 1 } { | \mathrm { C h } ( \nu ) | } \displaystyle \sum _ { u \in \mathrm { C h } ( \nu ) } \mathrm { P e r f o r m } ( u ) , } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$

该公式确保高奖励节点应遵循有效格式、检索相关证据并导致高质量结果。双尺度优势估计。为了实现基于树的信用分配，我们在树内和树间级别上进行分组优势估计。树内优势 $A _ { \mathrm { i n t r a } } ( \nu )$ 评估同一棵树内节点的相对质量。对于树 $\mathscr { T } ^ { ( i ) }$ 中的节点 v，我们使用该特定树得出的均值 $\bar { \mu _ { \mathrm { i n t r a } } ^ { ( i ) } }$ 和标准差 $\sigma _ { \mathrm { i n t r a } } ^ { ( i ) }$ 对 $R ( \nu )$ 进行标准化：

$$
A _ { \mathrm { i n t r a } } ( \nu ) = \frac { R ( \nu ) - \mu _ { \mathrm { i n t r a } } ^ { ( i ) } } { \sigma _ { \mathrm { i n t r a } } ^ { ( i ) } + \epsilon }\tag{11}
$$

与此同时，为了捕捉每个节点的全局优势，我们计算与全局均值 $\mu _ { \mathrm { g l o b a l } }$ 和标准差 $\sigma _ { \mathrm { g l o b a l } }$ 相对的跨树优势 $A _ { \mathrm { { i n t e r } } } ( \nu )$，该计算覆盖整个集合 $\{ \mathcal { T } ^ { ( i ) } \} _ { i = 1 } ^ { G }$。

$$
A _ { \mathrm { i n t e r } } ( \nu ) = \frac { R ( \nu ) - \mu _ { \mathrm { g l o b a l } } } { \sigma _ { \mathrm { g l o b a l } } + \epsilon }\tag{12}
$$

最终的优势 $A _ { \mathrm { t o t a l } } ( \nu )$ 权衡了这些视角：

$$
A _ { \mathrm { t o t a l } } ( \nu ) = A _ { \mathrm { i n t r a } } ( \nu ) + A _ { \mathrm { i n t e r } } ( \nu ) .\tag{13}
$$

通过这种双尺度设计，树内优势支持在相似上下文中进行可靠的局部比较，并有效地进行信贷分配，以识别对最终结果产生关键影响的节点。同时，树间优势促进交叉树竞争，引导优化朝向全局高质量解决方案。优化目标。遵循 GRPO 概念，我们直接利用双尺度优势 $A _ { \mathrm { t o t a l } } ( \nu )$ 来优化检索策略 $\pi _ { \theta }$，通过最大化：

$$
\mathcal { T } ( \theta ) = \mathbb { E } _ { q \sim \mathcal { D } } \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { | \mathcal { T } ^ { ( i ) } | } \sum _ { \nu \in \mathcal { T } ^ { ( i ) } } \left( \mathcal { L } _ { \mathrm { c l i p } } - \beta \mathbb { D } _ { \mathrm { K L } } \left( \pi _ { \theta } | | \pi _ { \mathrm { r e f } } \right) \right) \right]\tag{14}
$$

其中 $\pi _ { \mathrm { r e f } }$ 通过 KL 惩罚系数 β 限制更新。核心项 $\mathcal { L } _ { \mathrm { c l i p } }$ 对概率比 $\rho _ { \nu , t } ( \theta ) = \pi _ { \theta } ( a _ { \nu , t } | \cdot ) / \pi _ { \theta _ { \mathrm { o l d } } } ( a _ { \nu , t } | \cdot )$ 应用标准的 PPO 裁剪。

$$
\mathcal { L } _ { \mathrm { c l i p } } = \operatorname* { m i n } \left( \rho _ { v , t } ( \theta ) A _ { \mathrm { t o t a l } } ( \nu ) , \mathrm { c l i p } ( \rho _ { v , t } ( \theta ) , 1 \pm \epsilon ) A _ { \mathrm { t o t a l } } ( \nu ) \right)\tag{15}
$$

## 3.3. 用于记忆构建的 MoT-GRPO

与检索不同，记忆构建跨越数百个步骤，奖励延迟到下游查询，并且其质量与大多数查询无关，从而导致严重的信用分配模糊性。为了解决这个问题，我们提出了事后信用分配（Hindsight Credit Assignment），它将来自下游检索轨迹的优势信号反向传播到上游构建动作。事后信用分配。令 $a _ { \mathrm { m e m } }$ 为处理源轮次 $\chi _ { \mathrm { s r c } }$ 的记忆操作，以产生一个记忆条目 m。对于一个具有真实证据 $X _ { \mathrm { e v i } } ^ { q }$ 的查询 q，我们通过聚合来自终端叶节点 $\upsilon _ { L } \in \mathcal { V } _ { \mathrm { l e a v e s } }$ 的优势 $A _ { \mathrm { t o t a l } } ( \nu _ { L } )$ 来定义事后得分 $S ( a _ { \mathrm { m e m } } )$。

$$
S ( a _ { \mathrm { m e m } } ) = \frac { 1 } { | \mathcal { V } _ { \mathrm { l e a v e s } } | } \sum _ { \nu _ { L } \in \mathcal { V } _ { \mathrm { l e a v e s } } } A _ { \mathrm { t o t a l } } ( \nu _ { L } ) \cdot \varrho ( a _ { \mathrm { m e m } } , \nu _ { L } )\tag{16}
$$

信用系数 $\varrho$ 集成了两个不同的信号：

$$
\varrho ( a _ { \mathrm { m e m } } , \upsilon _ { L } ) = \underbrace { \mathbb { I } ( X _ { \mathrm { s r c } } \cap X _ { \mathrm { e v i } } ^ { q } \neq \varnothing ) } _ { \mathrm { E v i d e n c e ~ A l i g n m e n t ~ G a t e } } + \lambda \cdot \underbrace { \mathbb { I } ( m \in \mathcal { M } _ { \upsilon _ { L } } ) } _ { \mathrm { R e t r i e v a l ~ T r a c e ~ G a t e } }\tag{17}
$$

证据对齐门通过将理想证据转变 $X _ { \mathrm { e v i } } ^ { q }$ 的构建质量与答案准确性关联，从而归因于成功推理的效果。它认为，成功的推理根本上依赖于将真实标注证据有效转化为记忆。因此，最终答案的优势作为评估这些关键源转的构建的代理标志。相反，检索轨迹门（权重为 $\lambda = 0 . 1$）捕捉在实际检索树中的 m 的经验效用。它认识到，任何涉及终端路径 $\boldsymbol { \mathcal { M } } _ { \boldsymbol { \nu _ { L } } }$ 的记忆条目 m 客观上调节模型的决策过程，奖励其功能贡献对成功轨迹的建构过程。值得注意的是，在缺乏真实标注证据的情况下，该机制自然依赖于检索轨迹门，确保在多样化数据集上的稳健泛化。策略优化。为了优化记忆构建策略，我们采用基于排名的抽样来策划高质量训练数据集 $\mathcal { D } _ { \mathrm { m e m } } ^ { * }$。我们首先丢弃无效工具调用的轨迹。随后，我们根据其事后得分 $S ( a _ { \mathrm { m e m } } )$ 对所有候选动作进行排名，并保留每个操作类别中的前 50% 百分位。最后，将 $\mathcal { D } _ { \mathrm { m e m } } ^ { * }$ 视为专家演示的集合，我们训练策略 $\pi _ { \theta }$（包括 $\pi _ { \mathrm { f o r m } }$ 和 $\pi _ { \mathrm { e v o l } }$），以最大化这些选定动作的对数似然：

$$
\mathcal { L } _ { \mathrm { O f f } } ( \theta ) = - \mathbb { E } _ { ( x , a _ { \mathrm { m e m } } ) \sim \mathcal { D } _ { \mathrm { m e m } } ^ { * } } \left[ \log \pi _ { \theta } ( a _ { \mathrm { m e m } } \mid x , \mathcal { M } _ { t } ) \right] .\tag{18}
$$

这种离线优化有效地将从下游的 MoT-GRPO 搜索树中获取的“事后智慧”提炼成面向未来的记忆构建策略。

表 2 | 在 LoCoMo 基准上的性能比较，评估指标为 F1 和 BLEU-1。‡：GAM 论文推荐使用 gpt-4o-mini；我们也使用 Qwen3-4B 进行了复现以进行公平比较。#：由于 Memory-R1 不是开源的，我们如实报告其原始论文中提供的结果。 <table><tr><td rowspan="2">方法</td><td rowspan="2">基础 LLM</td><td colspan="2">单跳</td><td colspan="2">多跳</td><td colspan="2">时间相关</td><td colspan="2">开放领域</td><td colspan="2">总体</td></tr><tr><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td></tr><tr><td colspan="10">无训练方法</td></tr><tr><td>VANILLA</td><td>Qwen3-4B</td><td>40.68</td><td>31.54</td><td>23.23</td><td>16.76</td><td>18.97</td><td>13.42</td><td>13.87</td><td>10.70</td><td>31.50</td><td>23.94</td></tr><tr><td>RAG</td><td>Qwen3-4B</td><td>49.45</td><td>44.94</td><td>23.50</td><td>17.13</td><td>43.07</td><td>37.35</td><td>20.23</td><td>14.94</td><td>41.59</td><td>36.45</td></tr><tr><td>MemGPT</td><td>Qwen3-4B</td><td>14.00</td><td>11.77</td><td>16.68</td><td>13.99</td><td>12.56</td><td>10.94</td><td>11.61</td><td>9.16</td><td>14.05</td><td>11.84</td></tr><tr><td>MemoryBank</td><td>Qwen3-4B</td><td>26.65</td><td>17.72</td><td>25.52</td><td>19.44</td><td>9.15</td><td>7.44</td><td>16.42</td><td>12.39</td><td>22.34</td><td>15.66</td></tr><tr><td>Mem0</td><td>Qwen3-4B</td><td>47.28</td><td>40.72</td><td>35.40</td><td>27.36</td><td>46.84</td><td>39.48</td><td>26.64</td><td>21.04</td><td>43.71</td><td>36.78</td></tr><tr><td>MemoryOS</td><td>Qwen3-4B</td><td>48.35</td><td>42.57</td><td>35.24</td><td>27.30</td><td>40.98</td><td>32.68</td><td>22.08</td><td>17.93</td><td>42.83</td><td>36.26</td></tr><tr><td>LightMem</td><td>Qwen3-4B</td><td>43.78</td><td>38.84</td><td>30.78</td><td>25.80</td><td>44.71</td><td>40.72</td><td>18.93</td><td>14.42</td><td>40.01</td><td>35.27</td></tr><tr><td>A-Mem</td><td>Qwen3-4B</td><td>44.62</td><td>38.26</td><td>27.24</td><td>21.07</td><td>43.85</td><td>35.97</td><td>15.40</td><td>12.71</td><td>39.43</td><td>33.04</td></tr><tr><td>GAM</td><td>Qwen3-4B</td><td>32.23</td><td>25.54</td><td>32.23</td><td>28.66</td><td>26.26</td><td>22.52</td><td>18.45</td><td>14.47</td><td>30.17</td><td>24.81</td></tr><tr><td>GAM</td><td>gpt-4o-mini</td><td>57.75</td><td>52.10</td><td>42.29</td><td>34.44</td><td>59.45</td><td>53.11</td><td>29.73</td><td>24.74</td><td>53.48</td><td>47.33</td></tr><tr><td colspan="10">有训练方法</td><td></td></tr><tr><td>MEM1</td><td>MEM1-7B</td><td>27.48</td><td>22.10</td><td>18.98</td><td>15.56</td><td>30.52</td><td>23.48</td><td>14.21</td><td>11.43</td><td>25.68</td><td>20.50</td></tr><tr><td>MemAgent</td><td>MemAgent-14B</td><td>35.86</td><td>29.64</td><td>27.86</td><td>22.72</td><td>37.93</td><td>31.85</td><td>20.31</td><td>16.47</td><td>33.82</td><td>27.97</td></tr><tr><td>Memory-R1-PPO‡</td><td>Mem-R1-8B‡</td><td>32.52</td><td>24.47</td><td>26.86</td><td>23.47</td><td>41.57</td><td>26.11</td><td>45.30</td><td>39.18</td><td>34.08</td><td>25.54</td></tr><tr><td>Memory-R1-GRPO‡</td><td>Mem-R1-8B‡</td><td>35.73</td><td>27.70</td><td>35.65</td><td>30.77</td><td>49.86</td><td>38.27</td><td>47.42</td><td>41.24</td><td>39.25</td><td>31.21</td></tr><tr><td colspan="10">我们的方法 Mem-T</td><td></td></tr><tr><td>无训练</td><td>Qwen3-4B</td><td>53.97</td><td>49.15</td><td>38.44</td><td>31.70</td><td>53.99</td><td>48.08</td><td>26.44</td><td>23.37</td><td>49.38</td><td>44.11</td></tr><tr><td>使用 GRPO</td><td>Qwen3-4B</td><td>59.43</td><td>54.65</td><td>38.40</td><td>30.51</td><td>60.78</td><td>56.10</td><td>23.46</td><td>20.16</td><td>53.56</td><td>48.33</td></tr><tr><td>使用 MoT-GRPO</td><td>Qwen3-4B</td><td>63.75</td><td>57.95</td><td>45.09</td><td>36.58</td><td>65.13</td><td>60.12</td><td>32.97</td><td>28.94</td><td>58.65</td><td>52.63</td></tr></table>

## 4. 实验

## 4.1. 实验设置

评估与基准测试。我们在四个具有挑战性的长文本基准上评估所提出的框架，包括 LoCoMo [Maharana et al., 2024]、LongMemEval [Wu et al., 2025a]、HotpotQA [Yang et al., 2018] 和 NarrativeQA [Koisky et al., 2017]。LoCoMo 和 LongMemEval 侧重于长期对话式问答。我们遵循 Memory-R1 [Yan et al., 2025b] 的方法，采用相同的训练数据配置，将 LoCoMo 数据集划分为 1:1:8 的训练/验证/测试集，以确保公平比较。其余三个基准被视为域外数据集，以评估我们方法的泛化能力。具体而言，对于 HotpotQA，遵循 [Yan et al., 2025a, Yu et al., 2025]，我们通过将黄金支持文档与 400 个无关的维基百科文档进行连接来构建长文本输入。关于数据集的更多细节见 A.1 节。

基准线。我们将Mem-T与十三个基准进行比较，这些基准分为两组：（I）无训练方法：该组包括无内存的方法，如普通长LLM和检索增强生成（RAG）[Lewis et al., 2020]，以及基于内存的方法，包括MemGPT [Packer et al., 2023]、MemoryBank [Zhong et al., 2024]、Mem0 [Chhikara et al., 2025]、LightMem [Fang et al., 2025]、A-Mem [Xu et al., 2025]和GAM [Yan et al., 2025a]。（II）基于训练的方法：该组包括MemAgent [Yu et al., 2025]和Mem1 [Zhou et al., 2025]，主要侧重于工作记忆，以及Memory-R1 [Yan et al., 2025b]和Mem-α [Wang et al., 2025]，主要旨在增强事实记忆。对于所有基准，当可用时，采用官方实现和发布的参数。实现细节。我们选择不同规模的LLM主干，包括Qwen3-4B和Qwen3-8B [Yang et al., 2025]。所有方法使用BGE-M3作为嵌入模型[Chen et al., 2025b]。在使用MoT-GRPO进行训练时，我们为每个查询生成三个树（G = 3），最大树深度为4。在每次扩展轮中，我们选择三个节点 $\left( N _ { \nu } = 3 \right)$ 进行分支扩展。内存检索的训练进行200步。内存构建的训练基于包含10k个内存操作的数据集。在推理时，Mem-T允许最多进行6步推理。所有检索操作默认为返回最相似的前5个项目。更多训练设置和参数配置列在A.2节。

## 4.2. 主要结果

高性能。如表2和表5所示，Mem-T在LoCoMo基准测试中在无训练和基于训练的基线模型上均实现了显著更好的性能。当使用Qwen3-4B和Qwen3-8B时，Mem-T分别提高了F1分数14.92（34.13% ↑）和14.55（33.08% ↑）。即使在没有训练的情况下，Mem-T的分层和高度智能的记忆系统也实现了优越的性能，相较于其他方法提高了F1分数5.67（12.97% ↑）。此外，MoT-GRP0相比于无训练和GRP0基线进一步增强了LLM的记忆管理能力，额外带来了9.27（18.77% ↑）和5.09（9.50% ↑）的F1分数提升。这些结果表明，与密集奖励共同检索和构建训练的MoT-GRPO更适合长时间记忆智能体。值得注意的是，作为最先进的记忆系统（GAM）在将主干网络从gpt-4o-mini切换到Qwen3-4B时，F1分数存在23.31的差距，突显了系统性提升模型级记忆管理能力的重要性。跨域泛化。为了评估MoT-GRPO所学习的记忆管理能力是否可以跨任务转移，我们评估了Mem-T在三项域外任务上的表现。如表3所示，基线模型如LightMem在LongMemEval上表现不佳，但未能在其他基准上实现泛化，在HotpotQA和NarrativeQA上分别落后于Mem-T 27.73和13.51。基于训练的MEM-1在域内QA基准HotpotQA上表现良好，相较于无训练方法提高了2.38，但在强调长时对话理解的基准上遭遇显著降级，在Mem-T的表现上落后46.8和16.8。相反，Mem-T学习了有效的...

表3 | OOD 基准（HotpotQA、LongMemEval、NarrativeQA）的评估结果。所有方法，除了使用原始论文中训练的 7B 模型的 MEM1，其余均基于 Qwen3-4B 模型实现。 <table><tr><td>方法</td><td>HotpotQA F1↑</td><td>LongMemEval 准确率↑</td><td>NarrativeQA F1↑</td><td>平均值</td></tr><tr><td colspan="5">无训练方法</td></tr><tr><td>VANILLA</td><td>21.89</td><td>38.80</td><td>18.09</td><td>26.26</td></tr><tr><td>RAG</td><td>50.13</td><td>56.60</td><td>21.17</td><td>42.63</td></tr><tr><td>MemGPT</td><td>18.24</td><td>23.00</td><td>8.39</td><td>16.54</td></tr><tr><td>MemoryBank</td><td>16.90</td><td>26.20</td><td>9.65</td><td>17.58</td></tr><tr><td>A-Mem</td><td>30.46</td><td>61.30</td><td>25.18</td><td>38.98</td></tr><tr><td>Mem0</td><td>31.96</td><td>53.60</td><td>27.63</td><td>37.73</td></tr><tr><td>MemoryOS</td><td>26.86</td><td>46.80</td><td>23.45</td><td>32.37</td></tr><tr><td>LightMem</td><td>38.62</td><td>63.10</td><td>16.78</td><td>39.50</td></tr><tr><td>GAM</td><td>52.98</td><td>61.80</td><td>28.32</td><td>47.70</td></tr><tr><td colspan="5">训练方法</td></tr><tr><td>MEM1</td><td>55.36</td><td>19.00</td><td>13.49</td><td>29.28</td></tr><tr><td>Mem-α</td><td>58.80</td><td>52.00</td><td>28.56</td><td>46.45</td></tr><tr><td>Mem-T</td><td>66.35</td><td>65.80</td><td>30.29</td><td>54.15</td></tr></table>通过在 LoCoMo 上训练的记忆管理策略在所有三个域外基准上达到了最先进的性能，平均相比其他方法提升了 6.45（13.52% ↑）。值得注意的是，Mem-T 从长时程对话良好泛化到 HotpotQA 的 QA 设置，超越其他方法 7.55。具备经济性。如图 3 和图 4 所示，Mem-T 在 LoCoMo 和 HotpotQA 数据集中展现出卓越的性价比，处于帕累托前沿。与 GAM 相比，Mem-T 不仅在 F1 分数上实现了 5.17 ~ 28.48 的提升，还将每个查询的推理开销降低了 19.94% ~ 24.45%。

![](images/3.jpg)  
Figure 3 | The comparison of the performance and inference cost on the LoCoMo dataset. Different shapes of the scatter points represent various types of baselines.

![](images/4.jpg)  
Figure 4 | The comparison of the performance and inference cost on the HotpotQA dataset. Different shapes of the scatter points represent various types of baselines.

## 4.3. 框架分析

表4 | 在LoCoMo数据集上的消融研究。所有条目的评估指标均设置为F1。

消融研究 我们对分层记忆架构和MoT-GRPO训练范式进行了消融研究，结果如表4所示： (1) 无记忆模块，分别去除了工作记忆 $\left( M _ { \mathrm { w o r k } } \right)$、事实记忆 $\left( \boldsymbol { \mathcal { M } } _ { \mathrm { f a c t } } \right)$、体验记忆 $( M _ { \mathrm { e x p } } )$ 和原始记忆 $\left( \boldsymbol { \mathcal { M } } _ { \mathrm { r a w } } \right)$ 存储。在强调长时间对话中的信息提取的LoCoMo上，事实记忆被证明是最关键的组成部分，导致性能显著下降3.40。 (2) 无优化策略，在内存检索（w/o Retr. Opt.）和构建（w/o Cons. Opt.）阶段用基线模型替换MoT-GRPO优化策略。消除检索优化导致性能显著下降5.28，而去除构建优化导致下降3.29。这些明显的下降验证了MoT-GRPO的两个阶段都是至关重要的。 (3) 无优势项，去除了树内 $\left( A _ { \mathrm { i n t r a } } \right)$ 或树间 $\left( A _ { \mathrm { i n t e r } } \right)$ 的优势。去除 $A _ { \mathrm { { i n t e r } } }$ 导致更大的性能下降（4.56）相比去除 $A _ { \mathrm { i n t r a } }$（1.70），表明跨树优势估计对稳定的强化学习训练至关重要，同时结合这两种信号则实现了最佳性能。

<table><tr><td>Method</td><td>Single</td><td>Multi</td><td>Temporal</td><td>Open</td><td>Overall</td></tr><tr><td>Vanilla Mem-T</td><td>63.75</td><td>45.09</td><td>65.13</td><td>32.97</td><td>58.65</td></tr><tr><td colspan="6">Ablation of Memory Modules</td></tr><tr><td>w/o  $M _ { \mathrm { w o r k } }$ </td><td>63.24 60.80</td><td>43.42</td><td>63.38</td><td>30.90</td><td>57.59</td></tr><tr><td> $w / o ~ \mathcal { M } _ { \mathrm { f a c t } }$ </td><td></td><td>40.10</td><td>64.23</td><td>22.39</td><td>55.25</td></tr><tr><td> $w / o \ M _ { \mathrm { e x p } }$ </td><td>61.94</td><td>43.96</td><td>62.64</td><td>27.42</td><td>56.60</td></tr><tr><td> $w / o \ M _ { \mathrm { r a w } }$ </td><td>62.19</td><td>42.84</td><td>62.41</td><td>29.38</td><td>56.61</td></tr><tr><td colspan="6">Ablation of MoT-GRPO</td></tr><tr><td>w/o Retr. Opt.</td><td>57.91</td><td>43.85</td><td>56.69</td><td>30.73</td><td>53.37</td></tr><tr><td>w/o Cons. Opt.</td><td>61.41</td><td>41.15</td><td>61.17</td><td>25.24</td><td>55.36</td></tr><tr><td> $w / o A _ { \mathrm { i n t r a } }$ </td><td>62.08</td><td>43.08</td><td>63.52</td><td>31.53</td><td>56.95</td></tr><tr><td> $w / o A _ { \mathrm { i n t e r } }$ </td><td>58.33</td><td>43.52</td><td>59.58</td><td>30.59</td><td>54.09</td></tr></table>

敏感性分析 我们分析了 Mem-T 对三个核心参数的敏感性。结果如图 5 和图 7 所示。在最大检索步数方面，我们观察到随着步数从 2 增加到 6，性能有显著提升，F1 分数从 53.45 提升至 58.65。然而，进一步将步数从 6 延长到 10，仅带来微乎其微的收益（< 0.5%），同时每次查询的词元消耗从约 9k 线性增加到约 21k。对于操作树的数量 G，将 G 从 1 增加到 3 可带来显著收益，提升 LoCoMo 的 F1 分数从 54.20 到 58.65， HotpotQA 的 F1 分数从 62.49 到 66.54。然而，进一步增加 G 到 5 造成收益递减，平均改善幅度仅为 0.35，同时计算成本却不成比例地增加了约 67%。因此，我们将最大检索步数设为 6，G 设为 3，以平衡效率与开销。更多分析见章节 B.2。

![](images/5.jpg)

![](images/6.jpg)  
Figure 5 | (Left) Parameter sensitivity analysis on the max inference retrieval steps on the LoCoMo; (Right) Parameter sensitivity analysis on the number of operation trees per query(G) when training with MoT-GRPO on the LoCoMo and HotpotQA dataset.

## 4.4. 案例研究

我们展示了一个案例研究，比较了Mem-T与Qwen3-4B基线在记忆处理轨迹上的表现，如图6所示，以展示通过我们的训练范式获得的增强能力。如所示，基线在整个记忆生命周期中展现出了严重的局限性。在形成阶段，它缺乏准确的信息提取能力，无法将相对时间戳（如“昨天”）解析为具体日期。在演变过程中，它未能区分更新和添加操作，错误地用无关的新记忆覆盖现有实体记录。最后，它的检索机制仅限于模糊的原始查询，缺乏处理多步骤推理的逻辑深度。相比之下，Mem-T在三个方面展示了卓越的能力：①准确的信息提取：它准确处理原始信息（例如，将“昨天”转化为正确的具体日期），确保初始记忆条目在时间上有依据且事实完整；②合理的记忆演变：它对记忆演变工具的使用标准有深刻的理解。通过明确区分状态更新与新知识获取，它保持了记忆的原子性，防止关键信息的遗忘；③多步骤检索：它不再进行模糊搜索，而是自主将复杂查询分解为子问题，并从合适的存储中检索。这种逐步的记忆查找将来自不同记忆条目的答案进行综合。

![](images/7.jpg)  
Figure 6 | Case Study comparing Mem-T against baseline.

## 5. 结论

在本文中，我们提出了 Mem-T，一个综合性的分层记忆框架，以及 MoT GRPO，一种针对记忆智能体的新型强化学习范式。通过将稀疏终端奖励分解为通过记忆操作树形成的密集逐步监督，MoT-GRPO 实现了记忆构建和检索策略的联合优化。大量实验表明，Mem-T不仅在领域内和领域外的基准测试中达到了最先进的性能，而且在任务准确性和推理开销之间实现了优越的帕累托效率。我们相信，Mem-T 代表了从基于启发式的存储向完全可学习、以归因为中心的记忆系统的转变，为开发能够终身学习的自我进化智能体铺平了道路。

## References

Qingyao Ai, Yichen Tang, Changyue Wang, Jianming Long, Weihang Su, and Yiqun Liu. Memorybench: A benchmark for memory and continual learning in llm systems. arXiv preprint arXiv:2510.17281, 2025.

Guoxin Chen, Zile Qiao, Xuanzhong Chen, Donglei Yu, Haotian Xu, Wayne Xin Zhao, Ruihua Song Wenbiao Yin, Huifeng Yin, Liwen Zhang, Kuan Li, Minpeng Liao, Yong Jiang, Pengjun Xie, Fei Huang, and Jingren Zhou. Iterresearch: Rethinking long-horizon agents via markovian state reconstruction, 2025a. URL https://arxiv.org/abs/2511.07327.

Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. M3-embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation, 2025b. URL https://arxiv.org/abs/2402.03216.

Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. MemO: Building production-ready ai agents with scalable long-term memory. arXiv preprint arXiv:2504.19413, 2025.

Jizhan Fang, Xinle Deng, Haoming Xu, Ziyan Jiang, Yuqi Tang, Ziwen Xu, Shumin Deng, Yunzhi Yao, Mengru Wang, Shuofei Qiao, et al. Lightmem: Lightweight and efficient memory-augmented generation. arXiv preprint arXiv:2510.18866, 2025.

Sirui Hong, Mingchen Zhuge, Jonathan Chen, Xiawu Zheng, Yuheng Cheng, Jinlin Wang, Ceyao Zhang, Zili Wang, Steven Ka Shing Yau, Zijuan Lin, Liyang Zhou, Chenyu Ran, Lingfeng Xiao, Chenglin Wu, and Jürgen Schmidhuber. MetaGPT: Meta programming for A multi-agent collaborative framework. In The Twelfth International Conference on Learning Representations, 2024.

Yuyang Hu, Jiongnan Liu, Jiejun Tan, Yutao Zhu, and Zhicheng Dou. Memory matters more: Event-centric memory as a logic map for agent searching and reasoning, 2026a. URL https : //arxiv.org/abs/2601.04726.

Yuyang Hu, Shichun Liu, Yanwei Yue, Guibin Zhang, Boyang Liu, Fangyi Zhu, Jiahang Lin, Honglin Guo, Shihan Dou, Zhiheng Xi, Senjie Jin, Jiejun Tan, Yanbin Yin, Jiongnan Liu, Zeyu Zhang, Zhongxiang Sun, Yutao Zhu, Hao Sun, Boci Peng, Zhenrong Cheng, Xuanbo Fan, Jiaxin Guo, Xinlei Yu, Zhenhong Zhou, Zewen Hu, Jiahao Huo, Junhao Wang, Yuwei Niu, Yu Wang, Zhenfei Yin, Xiaobin Hu, Yue Liao, Qiankun Li, Kun Wang, Wangchunshu Zhou, Yixin Liu, Dawei Cheng, Qi Zhang, Tao Gui, Shirui Pan, Yan Zhang, Philip Torr, Zhicheng Dou, Ji-Rong Wen, Xuanjing Huang, Yu-Gang Jiang, and Shuicheng Yan. Memory in the age of ai agents, 2026b. URL https://arxiv. org/abs/2512.13564.

Yuxiang Ji, Ziyu Ma, Yong Wang, Guanhua Chen, Xiangxiang Chu, and Liaoni Wu. Tree search for llm agent reinforcement learning, 2025. URL https://arxiv. org/abs/2509.21240.

Tomá Koisk, Jonathan Schwarz, Phil Blunsom, Chris Dyer, Karl Moritz Hermann, Gábor Melis, and Edward Grefenstette. The narrativeqa reading comprehension challenge, 2017. URL https : //arxiv.org/abs/1712.07040.

Hengzhi Lan, Yue Yu, Li Qian, Li Peng, Jie Wu, Wei Liu, Jian Luan, and Ting Bai. Lightsearcher: Efficient deepsearch via experiential memory, 2025. URL https://arxiv.org/abs/2512.06653.

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. In Hugo Larochelle, Marc'Aurelio Ranzato, Raia Hadsell, Maria-Florina Balcan, and Hsuan-Tien Lin, editors, Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Processing Systems 2020, NeurIPS 2020, December 6-12, 2020, virtual, 2020. URL https ://proceedings .ne urips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html.

Tianle Li, Ge Zhang, Quy Duc Do, Xiang Yue, and Wenhu Chen. Long-context llms struggle with long in-context learning. arXiv preprint arXiv:2404.02060, 2024.

Zhiyu Li, Shichao Song, Hanyu Wang, Simin Niu, Ding Chen, Jiawei Yang, Chenyang Xi, Huayi Lai, Jihao Zhao, Yezhaohui Wang, Junpeng Ren, Zehao Lin, Jiahao Huo, Tianyi Chen, Kai Chen, Kehang Li, Zhiqiang Yin, Qingchen Yu, Bo Tang, Hongkang Yang, Zhi-Qin John Xu, and Feiyu Xiong. Memos: An operating system for memory-augmented generation (mag) in large language models, 2025. URL https://arxiv.org/abs/2505.22101.

Jiaheng Liu, Dawei Zhu, Zhiqi Bai, Yancheng He, Huanxuan Liao, Haoran Que, Zekun Wang, Chenchen Zhang, Ge Zhang, Jiebin Zhang, Yuanxing Zhang, Zhuo Chen, Hangyu Guo, Shilong Li, Ziqiang Liu, Yong Shan, Yifan Song, Jiayi Tian, Wenhao Wu, Zhejian Zhou, Ruijie Zhu, Junlan Feng, Yang Gao, Shizhu He, Zhoujun Li, Tianyu Liu, Fanyu Meng, Wenbo Su, Yingshui Tan, Zili Wang, Jian Yang, Wei Ye, Bo Zheng, Wangchunshu Zhou, Wenhao Huang, Sujian Li, and Zhaoxiang Zhang. A comprehensive survey on long context language modeling, 2025. URL https : / /arxiv . org/ab s/2503.17407.

Elias Lumer, Anmol Gulati, Vamse Kumar Subbiah, Pradeep Honaganahalli Basavaraju, and James A Burke. Memtool: Optimizing short-term memory management for dynamic tool calling in llm agent multi-turn conversations. arXiv preprint arXiv:2507.21428, 2025.

Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei Fang. Evaluating very long-term conversational memory of LLM agents. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1385113870, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.747. URL https://aclanthology.org/2024.acl-1ong.747/.

Charles Packer, Vivian Fang, ShishirG Patil, Kevin Lin, Sarah Wooders, and JosephE Gonzalez. Memgpt: Towards llms as operating systems. arXiv preprint arXiv:2310.08560, 2023.

Eduardo Pignatelli, Johan Ferret, Matthieu Geist, Thomas Mesnard, Hado van Hasselt, Olivier Pietquin, and Laura Toni. A survey of temporal credit assignment in deep reinforcement learning, 2024. URL https://arxiv.org/abs/2312.01072.

Cheng Qian, Emre Can Acikgoz, Qi He, Hongru Wang, Xiusi Chen, Dilek Hakkani-Tür, Gokhan Tur, and Heng Ji. ToolRL: Reward is all tool learning needs. arXiv preprint arXiv:2504.13958, 2025.

Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef. Zep: A temporal knowledge graph architecture for agent memory. CoRR, abs/2501.13956, 2025. doi: 10.48550/A RXIV.2501.13956. URL https://doi.0rg/10.48550/arXiv.2501.13956.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Weiwei Sun, Miao Lu, Zhan Ling, Kang Liu, Xuesong Yao, Yiming Yang, and Jiecao Chen. Scaling long-horizon LLM agent via context-folding. CoRR, abs/2510.11967, 2025. doi: 10.48550/ARXIV .2510.11967.URL https://doi.org/10.48550/arXiv.2510.11967.

Haoran Tan, Zeyu Zhang, Chen Ma, Xu Chen, Quanyu Dai, and Zhenhua Dong. MemBench: Towards more comprehensive evaluation on the memory of LLM-based agents. In Findings of the Association for Computational Linguistics: ACL 2025, pages 1933619352, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-256-5. doi: 10.18653/v1/2025.findings-acl .989.URL https://aclanthology.org/2025.findings-acl.989/.

Yu Wang, Ryuichi Takanobu, Zhiqi Liang, Yuzhen Mao, Yuanzhe Hu, Julian J. McAuley, and Xiaojian Wu. Mem-α: Learning memory construction via reinforcement learning. CoRR, abs/2509.25911, 2025. doi: 10.48550/ARXIV.2509.25911. URL https://doi.org/10.48550/arXiv.2509. 25911.

Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. Longmemeval: Benchmarking chat assistants on long-term interactive memory. In The Thirteenth International

Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025. OpenReview.net, 2025a. URLhttps://openreview.net/forum?id=pZiyCaVuti.

Qingyun Wu, Gagan Bansal, Jieyu Zhang, Yiran Wu, Beibin Li, Erkang Zhu, Li Jiang, Xiaoyun Zhang, Shaokun Zhang, Jiale Liu, Ahmed Hassan Awadallah, Ryen W White, Doug Burger, and Chi Wang. Autogen: Enabling next-gen llm applications via multi-agent conversation, 2023. URL https://arxiv.org/abs/2308.08155.

Xixi Wu, Kuan Li, Yida Zhao, Liwen Zhang, Litu Ou, Huifeng Yin, Zhongwang Zhang, Yong Jiang, Pengjun Xie, Fei Huang, Minhao Cheng, Shuai Wang, Hong Cheng, and Jingren Zhou. ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization. CoRR, abs/2509.13313, 2025b. doi: 10.48550/ARXIV.2509.13313.

Zidi Xiong, Yuping Lin, Wenya Xie, Pengfei He, Zirui Liu, Jiliang Tang, Himabindu Lakkaraju, and Zhen Xiang. How memory management impacts llm agents: An empirical study of experience-following behavior, 2025. URL https://arxiv.org/abs/2505.16067.

Renjun Xu and Jingwen Peng. A comprehensive survey of deep research: Systems, methodologies, and applications, 2025. URL https://arxiv.org/abs/2506.12594.

Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-MEM: Agentic Memory for LLM Agents. CoRR, abs/2502.12110, 2025. doi: 10.48550/ARXIV.2502.12110.

B. Y. Yan, Chaofan Li, Hongjin Qian, Shuqi Lu, and Zheng Liu. General agentic memory via deep research, November 2025a.

Sikuan Yan, Xiufeng Yang, Zuchao Huang, Ercong Nie, Zifeng Ding, Zonggen Li, Xiaowen Ma, Hinrich Schütze, Volker Tresp, and Yunpu Ma. Memory-R1: Enhancing large language model agents to manage and utilize memories via reinforcement learning. arXiv preprint arXiv:2508.19828, 2025b.

An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. URL https://arxiv.org/abs/2505.09388.

Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. Hotpotqa: A dataset for diverse, explainable multi-hop question answering, 2018. URL https://arxiv.org/abs/1809.09600.

Rui Ye, Zhongwang Zhang, Kuan Li, Huifeng Yin, Zhengwei Tao, Yida Zhao, Liangcai Su, Liwen Zhang, Zile Qiao, Xinyu Wang, et al. Agentfold: Long-horizon web agents with proactive context management. arXiv preprint arXiv:2510.24699, 2025a.

Shicheng Ye, Chao Yu, Kaiqiang Ke, Chengdong Xu, and Yinqi Wei. $\mathrm { H } ^ { 2 } \mathrm { r }$ : Hierarchical hindsight reflection for multi-task LLM agents. CoRR, abs/2509.12810, 2025b. doi: 10.48550/ARXIV.2509. 12810. URL https://doi.org/10.48550/arXiv.2509.12810.

Hongli Yu, Tinghong Chen, Jiangtao Feng, Jiangjie Chen, Weinan Dai, Qiying Yu, Ya-Qin Zhang, Wei-Ying Ma, Jingjing Liu, Mingxuan Wang, et al. Memagent: Reshaping long-context llm with multi-conv rl-based memory agent. arXiv preprint arXiv:2507.02259, 2025.

Qianhao Yuan, Jie Lou, Zichao Li, Jiawei Chen, Yaojie Lu, Hongyu Lin, Le Sun, Debing Zhang, and Xianpei Han. MemSearcher: Training LLMs to Reason, Search and Manage Memory via End-to-End Reinforcement Learning, November 2025.

Guibin Zhang, Haotian Ren, Chong Zhan, Zhenhong Zhou, Junhao Wang, He Zhu, Wangchunshu Zhou, and Shuicheng Yan. Memevolve: Meta-evolution of agent memory systems. arXiv preprint arXiv:2512.18746, 2025.

Shengtao Zhang, Jiaqian Wang, Ruiwen Zhou, Junwei Liao, Yuchen Feng, Weinan Zhang, Ying Wen, Zhiyu Li, Feiyu Xiong, Yutao Qi, Bo Tang, and Muning Wen. Memrl: Self-evolving agents via runtime reinforcement learning on episodic memory, 2026. URL https : //arxiv. org/abs/2601. 03192.

Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. Expel: LLM agents are experiential learners. In Michael J. Wooldridge, Jennifer G. Dy, and Sriraam Natarajan, editors, Thirty-Eighth AAAI Conference on Artificial Intelligence, AAAI 2024, Thirty-Sixth Conference on Innovative Applications of Artificial Intelligence, IAAI 2024, Fourteenth Symposium on Educational Advances in Artificial Intelligence, EAAI 2014, February 20-27, 2024, Vancouver, Canada, pages 1963219642. AAAI Press, 2024. doi: 10.1609/AAAI.V38I17.29936. URL https://doi.org/10.1609/aaai.v38i17.29936.

Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and Yanlin Wang. Memorybank: Enhancing large language models with long-term memory. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 1972419731, 2024.

Zijian Zhou, Ao Qu, Zhaoxuan Wu, Sunghwan Kim, Alok Prakash, Daniela Rus, Jinhua Zhao, Bryan Kian Hsiang Low, and Paul Pu Liang. MEM1: Learning to synergize memory and reasoning for efficient long-horizon agents. arXiv preprint arXiv:2506.15841, 2025.

## A. Supplementary Experimental Setup

## A.1. Dataset Description

LoCoMo([Maharana et al., 2024]) is a benchmark of very long-term conversational dialogues designed to evaluate long-range memory and reasoning capabilities in agent systems. The dataset consists of 10 extended conversations, each spanning dozens of sessions and hundreds of dialogue turns, with an average of around 600 turns and roughly 16K tokens per conversation. Questions in the LoCoMo QA evaluation are annotated with answer locations and categorized into types such as single-hop, multi-hop, open-domain, temporal reasoning, and adversarial, targeting different memory and inference challenges. In our experiments on LoCoMo QA, we follow standard practice in related work and do not use adversarial question data, which aligns with previous evaluations [Chhikara et al., 2025, Xu et al., 2025].

Hotpotqa([Yang et al., 2018]) is a widely-used multi-hop reasoning benchmark that requires models to aggregate information across multiple supporting documents to reach an answer. To evaluate performance in long-context scenarios, we follow the synthesis methodology proposed in recent work [Yan et al., 2025a, Yu et al., 2025], where the golden paragraphs containing the necessary evidence are embedded within a haystack of distractor content. In our experiments, we specifically utilize the 56K-token(eval 400) version of this synthetic HotpotQA dataset. This setup effectively transforms the reasoning task into a long-range retrieval and inference challenge, testing the agent's ability to filter out extensive irrelevant information while maintaining the precision required for multi-step logical reasoning.

LoneMemEval([Wu et al., 2025a]) is specifically designed to evaluate the long-term interactive memory capabilities of LLM-driven chat assistants, addressing the underexplored challenge of sustained memory performance in prolonged user-AI interactions. It comprehensively assesses five core memory abilities, information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention, through 500 manually curated questions embedded in freely scalable user-assistant chat histories, with two standard configurations: LONGMEMEVALS (115k tokens per question) and LONGMEMEVALM (\~ 1.5 million tokens across 500 sessions). Following previous works [Fang et al., 2025, Rasmussen et al., 2025, Wang et al., 2025], we use the LONGMEMEVALS dataset.

NarrativeQA([Koisky et al., 2017]) is a large-scale reading comprehension benchmark that assesses models' ability to understand and reason over long narrative text, such as books and movie scripts. The full NarrativeQA dataset contains on the order of tens of thousands of human-written question—answer pairs associated with over a thousand story documents, where questions require synthesis across global document structure rather than shallow pattern matching. Questions are constructed based on human-generated abstractive summaries, encouraging deep narrative understanding and integrative reasoning beyond local context overlaps. Following [Hu et al., 2026a], we randomly sampled 10 long documents from the NarrativeQA corpus and used their associated 298 QA pairs to measure performance on long-range narrative question answering.

## A.2. Implementation Details

MoT-GRPO for Memory Retrieval Training Implementation Details. We utilize the Ray distributed framework combined with vLLM as the inference backend, employing XFormers to optimize attention mechanisms. The model is trained with a global batch size of 32. We adopt a peak learning rate of $5 \times 1 0 ^ { - 6 }$ with a warmup ratio of 0.285. To ensure training stability and prevent reward hacking, we set the KL divergence coefficient to 0.001.

Context and Efficiency. To support extensive memory retrieval operations, we configure the system with an extended context window, allowing for a maximum prompt length of 40,960 tokens and a maximum observation history of 20,480 tokens. For computational efficiency, we employ Fully Sharded Data Parallel (FSDP) with parameter, gradient, and optimizer offloading, performing all computations in bfloat16 precision.

MoT-GRPO for Memory Construction Training Configuration. The training is conducted on a single node equipped with 8 GPUs, utilizing the LLaMA-Factory framework. To maximize computational efficiency and handle the memory footprint of full-parameter updates, we employ DeepSpeed ZeRO-3 combined with Flash Attention 2. The maximum sequence length is truncated to 6, 144 tokens.

Hyperparameters. The global batch size is set to 32 (calculated with a per-device batch size of 2 and 2 gradient accumulation steps). We optimize the model for 200 steps using a cosine learning rate scheduler, with a peak learning rate of $5 \times 1 0 ^ { - 6 }$ and a warmup ratio of 0.1. The training uses bfloat16 precision, and 10% of the dataset is reserved for validation to monitor convergence.

## B. Supplementary Experiment

## B.1. Generalization Experiments Across Other LLMs

Table 5 demonstrates the generalization capabilities of Mem-T when applied to the Qwen3-8B model. The results indicate that our approach significantly outperforms all existing baselines across most metrics in the LoCoMo benchmark. Notably, even our training-free variant achieves an Overall F1 score of 50.08, surpassing previously established trained models such as Memory-R1 and MemAgent.

Table 5 | Performance comparison on the LoCoMo benchmark, with F1 and BLEU-1 as the evaluation metrics. ‡: As Memory-R1 is not open-source, we faithfully report the results provided in their original paper.
<table><tr><td rowspan="2">Method</td><td rowspan="2">LLM</td><td colspan="2">Single-Hop</td><td colspan="2">Multi-Hop</td><td colspan="2">Temporal</td><td colspan="2">Open Domain</td><td colspan="2">Overall</td></tr><tr><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td><td>F1↑</td><td>B1↑</td></tr><tr><td>Training-free Methods</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>RAG</td><td>Qwen3-8B</td><td>49.62</td><td>43.98</td><td>23.64</td><td>17.82</td><td>37.93</td><td>33.80</td><td>21.39</td><td>16.33</td><td>40.77</td><td>35.43</td></tr><tr><td>MemGPT</td><td>Qwen3-8B</td><td>16.23</td><td>13.08</td><td>18.13</td><td>13.72</td><td>15.87</td><td>11.39</td><td>14.18</td><td>10.66</td><td>16.38</td><td>12.71</td></tr><tr><td>MemoryBank</td><td>Qwen3-8B</td><td>26.50</td><td>19.48</td><td>26.52</td><td>18.93</td><td>15.49</td><td>11.36</td><td>15.92</td><td>12.09</td><td>23.66</td><td>17.31</td></tr><tr><td>Mem0</td><td>Qwen3-8B</td><td>45.92</td><td>39.93</td><td>27.80</td><td>19.97</td><td>43.64</td><td>33.82</td><td>18.37</td><td>13.84</td><td>40.41</td><td>33.42</td></tr><tr><td>MemoryOS</td><td>Qwen3-8B</td><td>48.77</td><td>43.47</td><td>29.19</td><td>24.87</td><td>42.98</td><td>35.27</td><td>18.50</td><td>15.09</td><td>42.12</td><td>36.65</td></tr><tr><td>LightMem</td><td>Qwen3-8B</td><td>49.89</td><td>44.48</td><td>33.98</td><td>27.60</td><td>44.53</td><td>39.65</td><td>19.37</td><td>14.05</td><td>43.98</td><td>38.51</td></tr><tr><td>A-Mem</td><td>Qwen3-8B</td><td>47.75</td><td>41.36</td><td>32.35</td><td>24.82</td><td>36.80</td><td>30.71</td><td>18.62</td><td>14.98</td><td>40.92</td><td>34.56</td></tr><tr><td>GAM</td><td>Qwen3-8B</td><td>46.62</td><td>40.15</td><td>32.18</td><td>24.96</td><td>46.42</td><td>39.71</td><td>13.56</td><td>10.32</td><td>41.84</td><td>35.39</td></tr><tr><td>Trained Methods</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>MEM1</td><td>MEM1-7B</td><td>27.48</td><td>22.10</td><td>18.98</td><td>15.56</td><td>30.52</td><td>23.48</td><td>14.21</td><td>11.43</td><td>25.68</td><td>20.50</td></tr><tr><td>MemAgent</td><td>MemAgent-14B</td><td>35.86</td><td>29.64</td><td>27.86</td><td>22.72</td><td>37.93</td><td>31.85</td><td>20.31</td><td>16.47</td><td>33.82</td><td>27.97</td></tr><tr><td>Memory-R1-PPO‡</td><td>Mem-R1-8B</td><td>32.52</td><td>24.47</td><td>26.86</td><td>23.47</td><td>41.57</td><td>26.11</td><td>45.30</td><td>39.18</td><td>34.08</td><td>25.54</td></tr><tr><td>Memory-R1-GRPO#</td><td>Mem-R1-8B</td><td>35.73</td><td>27.70</td><td>35.65</td><td>30.77</td><td>49.86</td><td>38.27</td><td>47.42</td><td>41.24</td><td>39.25</td><td>31.21</td></tr><tr><td>Our Method</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>w/o training</td><td>Qwen3-8B</td><td>55.89</td><td>51.14</td><td>38.13</td><td>30.33</td><td>53.30</td><td>47.02</td><td>23.55</td><td>20.18</td><td>50.08</td><td>44.55</td></tr><tr><td>with MoT-GRPO</td><td>Qwen3-8B</td><td>63.65</td><td>57.97</td><td>42.38</td><td>34.72</td><td>66.85</td><td>62.29</td><td>34.33</td><td>31.47</td><td>58.53</td><td>52.89</td></tr></table>

When combined with our specific training, the performance further improves to 58.53 F1, particularly excelling in Single-Hop and Temporal reasoning tasks, thereby confirming the robust transferability and effectiveness of our framework across different LLM backbones.

## B.2. Sensitivity Analysis

![](images/8.jpg)  
Figure 7 | Parameter sensitivity analysis on the number of nodes selected for branch expansion when training with MoT-GRPO on the LoCoMo and HotpotQA dataset.

Regarding the number of nodes selected for branch expansion, as shown in Figure 7, we observe that increasing the number of nodes selected for branch expansion from 1 to 3 leads to significant performance improvements, with the F1 score rising from 56.08 to 58.65 on LoCoMo and from 64.89 to 66.35 on HotpotQA. However, further increasing the expansion breadth beyond 3 nodes yields diminishing returns; for instance, at a node count of 5, the F1 scores for both datasets plateau or even slightly decrease. Given that a larger number of expansion nodes significantly increases the search space and computational latency, we select 3 as the optimal number of nodes for branch expansion to achieve the best trade-off between reasoning accuracy and inference efficiency.

## B.3. Training Curves

![](images/9.jpg)  
Figure 8 | Reward curves of memory retrieval training under MoT-GRPO.

Regarding the memory retrieval training stage, Figure 8 illustrates the evolution of rewards under the MoT-GRPO framework. The smoothed reward curve exhibits a consistent upward trend, climbing from an initial value of approximately 0.30 to over 0.50 by the 200th step. Although the raw rewards show significant variance, typical of reinforcement learning in complex reasoning tasks, the steady improvement in the moving average confirms that the agent effectively learns to optimize its retrieval strategies to maximize task-specific gains.

![](images/10.jpg)  
Figure 9 | Loss curves of memory construction training under MoT-GRPO.

For the memory construction training stage, Figure 9 presents the training loss over 180 steps. The curve shows a sharp initial descent, with the loss dropping rapidly from 1.8 to below 0.4 within the first 50 steps, indicating efficient convergence. In the subsequent phase, the loss stabilizes and fluctuates marginally around 0.25, suggesting that the model has successfully captured the underlying patterns for memory synthesis and state updates. The overall stability of the loss curve demonstrates the robustness of the memory construction process under our policy optimization framework.

```python
CreateExperienceTool
class CreateExperienceTool(BaseTool):
def __init__(self):
```

## C. Prompts of Mem-T

## C.1. Memory Formation

```python
CreateFactTool
class CreateFactTool(BaseTool):
def __init__(self):
super().__init__
name="create_fact",
description=(
"Extract 'Factual Memory' (Concrete, verifiable
statements about WHAT happened).\n"
"CRITICAL RULES:\n"
"1. Full Entity Scan: Extract attributes and
relationships between all entities mentioned (e.g.,
specific objects, places, third parties), not just
the user.\n"
"2. Pay special attention to time information,
including relative times like 'yesterday' or 'the
week before' in the text.\n"
"Target two specific types of facts:\n"
"1. User Factual Memory: Verifiable facts about the
user's events experienced, identity, preferences,
items owned, and specific constraints.\n"
"2. Environment Factual Memory: Explicit states of the
external world, object properties, document
knowledge, or tool states, and other entities.\n"
),
parameters={
"fact": {
"type": "string",
"description": "The concise, standalone
declarative statement. E.g., 'The user prefers
Python for backend tasks' or 'The API endpoint
v2 is deprecated'."
},
"start_time": {
"type": "string",
"description": "The time when the event occurred
or the time when the attribute is valid. Use an
empty string if it does not exist."
},
"end_time": {
"type": "string",
"description": "The end time of the event or the
expiration time of the attribute. Use an empty
string if it does not exist."
}
} ,
required=["fact", "start_time", "end_time"]
)
```

super().\_\_init\_\_   
name="create\_experience".   
description="Extract 'Experiential Memory' (Actionable   
lessons, patterns, or HOw-T0 perform a task)\n"   
"This tool captures lessons learned, reasoning   
patterns, and executable skills.\n"   
"1. Strategy-based: Reusable heuristics, workflows, or   
insights derived from reasoning (e.g., 'To solve X   
, method Y is most efficient').\n"   
"2. Case-based: Key trajectories of Success or Failure   
that serve as examples (e.g., 'Attempting action A   
under condition B caused error C').\n"   
"3. Skill-based: Validated code snippets, tool usage   
protocols, or functions that the agent can execute   
.\n",   
parameters={   
"experience": {   
"type": "string"   
"description": "The distilled content of the   
experience. It should be formulated as a rule,   
a cause-effect relationship, or a guideline for   
future actions."   
},   
"start\_time": {   
"type": "string",   
"description": "The time when the event occurred   
or the time when the attribute is valid. Use an   
empty string if it does not exist."   
},   
"end\_time": {   
"type": "string",   
"description": "The end time of the event or the   
expiration time of the attribute. Use an empty   
string if it does not exist."   
}   
},   
required=["experience","start\_time","end\_time"]   
)

## UpdatePersonaTool

```python
class UpdatePersonaTool(BaseTool):
def __init__(self):
super().__init__
name="update_persona"
description="If there is new and important information
about the person, such as hobbies, participated
projects or significant events, update(add or modify)
the full character profile for that person.",
parameters={
"name": {
"type": "string",
"description": "Name of the person. Or 'User' if
the user does not have a specified name."
},
"profile": {
"type": "string" ,
"description": "The full, concise and updated
```

```lua
persona text."
}
},
required=["name", "profile"]
)
```

## UpdateSummaryTool

```python
class UpdateSummaryTool(BaseTool):
def init (self):
super().__init__
name="update_summary"
description="If there is new information based on the
current conversation, update the runtime summary of the
sessions."
parameters={
"content": {
"type": "string"
"description": "The concise, complete and updated
summary text."
}
} ,
required=["content"]
```

## C.2. Memory Evolution

## AddItemTool

```python
class AddItemTool(BaseTool):
def __init__(self, vector_db: VectorDBBase, collection_name: str):
super().__init__
name="add_item"
description="Add a new memory item.",
parameters={
"document": {"type": "string", "description": "The
content."},
"turn_time": {"type": "string", "description": "The
time of the turn that generated this item."},
"start_time": {"type": "string", "description": "Start
time."},
"end_time": {"type": "string", "description": "End
time."},
},
required=["document"]
)
self.db = vector_db
self.collection_name = collection_name
```

```python
UpdateItemTool
class UpdateItemTool(BaseTool):
def __init__(self, vector_db: VectorDBBase, collection_name: str):
```

```python
super().__init__
name="update_item",
description="Update an existing memory item.",
parameters={
"id": {"type": "string", "description": "The ID of the
item to update."},
"document": {"type": "string", "description": "Enrich
the content with more details and update the
statistical data or factual frequencies mentioned.
Must save the original time information of
previously items in the document."},
"turn_time": {"type": "string", "description": "The
time of the turn that generated this update."},
"start_time": {"type": "string", "description": "New
start time."},
"end_time": {"type": "string", "description": "New end
time."},
},
required=["id", "document"]
)
self.db = vector_db
self.collection_name = collection_name
```

## DeleteItemTool

```python
class DeleteItemTool(BaseTool):
def __init__(self, vector_db: VectorDBBase, collection_name: str):
super().__init__
name="delete_item",
description="Delete an existing memory item. Use when an
item is explicitly negated or wrong.",
parameters={
"id": {"type": "string", "description": "The ID to
delete."}
},
required=["id"]
)
self.db = vector_db
self.collection name = collection name
```

## IgnoreItemTool

```python
class IgnoreItemTool(BaseTool):
def __init__(self):
super().__init__
name="ignore_item"
description="Do nothing. If the item is completely
redundant in both *semantic meaning* and *time range
*."
parameters={
"reason": {"type": "string", "description": "Reason
for ignoring."}
},
required=["reason"]
)
```

## C.3. Memory Retrieval

```python
SearchSummaryTool
class SearchSummaryTool(BaseTool):
def __init__(self, vector_db: VectorDBBase):
super().__init__
name="search_summary"
description="Retrieve relevant summaries to quickly
understand the context background.",
parameters={"query": {"type": "string", "description": "
Query string."}},
required=["query"]
)
self.db = vector_db
```

## SearchFactsTool

```python
class SearchFactsTool(BaseTool):
def __init__(self, vector_db: VectorDBBase, top_k: int):
super().__init__
name="search_facts"
description = "Retrieve 'Factual Memory' (Concrete,
verifiable statements about WHAT happened).\n"
"Target two specific types of facts:\n"
"1. User Factual Memory: Verifiable facts about the
user's identity, stable preferences, important
events, habits,
"historical commitments, and specific constraints.\n"
"2. Environment Factual Memory: Explicit states of the
external world, object properties, I
"document knowledge, or tool states.\n",
parameters = {"query": {"type": "string",
"description": "A self-contained,
semantically rich search query
rewritten from the user's intent
.\n"
"Instead of raw
questions like
Does he like it
?', use specific
declarative
queries like
"'User preference
regarding spicy
food' or '
Attributes of
Object X'."}},
required=["query"]
)
self.db = vector_db
self.top_k = top_k
```

## SearchExperiencesTool

```python
class SearchExperiencesTool(BaseTool):
def __init__(self, vector_db: VectorDBBase, top_k: int):
super().__init__
name="search_experiences",
description=(
"Extract 'Experiential Memory' (Actionable lessons,
patterns, or HOw-TO perform a task)\n"
"This tool captures lessons learned, reasoning
patterns, and executable skills.:\n"
"1. Strategy-based: Reusable heuristics, workflows, or
insights derived from reasoning (e.g., 'To solve X
method Y is most efficient').\n"
"2. Case-based: Key trajectories of Success or Failure
that serve as examples (e.g., 'Attempting action A
under condition B caused error C').\n"
"3. Skill-based: Validated code snippets, tool usage
protocols, or functions that the agent can execute
.\n"
"Avoid recording raw dialogue history; focus on the
distilled 'Lesson' or 'Rule'."
),
parameters={
"query": {
"type": "string"
"description": (
"A self-contained, semantically rich search
query rewritten from the user's intent. \n"
"Formulate problem-solving queries like
Standard workflow for analyzing finance
reports' "
"or 'How to handle TimeoutError in API calls
,"
)
}
},
required=["query"]
)
self.db = vector_db
self.top_k = top_k
```

## SearchPersonasTool

```python
class SearchPersonasTool(BaseTool):
def __init__(self, vector_db: VectorDBBase):
super().__init__
name="search_personas"
description="Retrieve character profiles or insights for
specific individuals.",
parameters={
"name": {"type": "string", "description": "Name of the
target individual for exact lookup."},
"query": {"type": "string", "description": "Query
string to find personas by traits; ignored if 'name
' is provided."}
},
required=["query"]
```

```python
)
self.db = vector_db
```

## SearchTurnsTool

```python
class SearchTurnsTool(BaseTool):
def __init__(self, vector_db: VectorDBBase, top_k: int):
super().__init__
name="search_turns"
description="Retrieve specific raw dialogue history (Raw
Turns). \n"
"Use this tool for questions about specific
past conversations, verifying exact quotes,
or checking 'what was' in detail. \n"
"Raw turns provide the most authentic context
that summaries or facts might miss.",
parameters={
"query": {"type": "string", "description": "Keywords
or specific quotes."},
"top_k": {"type": "integer", "description": "The
number of turns to retrieve. Default is 5."}
},
required=["query"]
)
self.db = vector_db
```

## FinishTool

```python
class FinishTool(BaseTool):
def _init__(self, benchmark_name: str = "locomo", category: str =
"):
self.benchmark_name = benchmark_name
self.category = str(category) if category else ""
description = "Call this when you are confident that you can
give the correct final answer. Or you should continue to
retrieve more information."
super().__init__
name="finish"
description=description,
parameters={"answer": {"type": "string", "description": II
The concise answer following the Final Result Format
."}},
required=["answer"]
)
```