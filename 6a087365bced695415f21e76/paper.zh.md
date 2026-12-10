# GDPO：多奖惩强化学习优化的群体奖励解耦归一化策略优化

刘士扬1, 董鑫*, 陆希鸣, 吊世哲, 彼得·贝尔恰克, 刘名杰, 陈敏宏, 尹鸿旭, 汪宇强, 郑光婷1, 崔野津, 贾恩·考茨, 帕夫洛·莫尔查诺夫

# 英伟达

随着语言模型能力的不断提升，用户期望它们不仅能够提供准确的回答，还能在多种场景下表现出符合多样化人类偏好的行为。为实现这一目标，强化学习（RL）管道开始引入多个奖励，每个奖励捕捉一种独特的偏好，以指导模型朝向这些预期的行为。然而，近期的研究在多奖励设定下默认应用群体相对策略优化（GRPO），却未对其适用性进行检验。本文展示了直接将GRPO应用于规范不同的推演奖励组合导致这些组合坍缩为相同的优势值，从而降低了训练信号的分辨率，导致次优收敛，并在某些情况下引发早期训练失败。为此，我们提出了群体奖励-解耦归一化策略优化（GDPO），这是一种新的策略优化方法，通过解耦个体奖励的归一化，更真实地保留其相对差异，从而实现更精确的多奖励优化，并显著提升训练稳定性。我们在三个任务上比较了GDPO与GRPO：工具调用、数学推理和编码推理，评估了正确性指标（准确率、错误率）和约束遵循指标（rmat、长度）。在所有设定中，GDPO始终优于GRPO，证明了其在多奖励强化学习优化中的有效性和普适性。

![](images/1.jpg)  

实现：HF-TRL，verl，Nemo-RL | 链接：项目，实验室 图1 | (a)：GDPO的概述，该方法在每个奖励上执行组内归一化，然后应用批量优势归一化，以保持独立于奖励数量的稳定数值范围，并提高更新稳定性。(b)：Qwen2.5-Instruct-1.5B工具调用强化学习的五次运行中，中位数和四分位距奖励曲线，表明GDPO在正确性和格式奖励得分上始终收敛到高于GRPO的结果。

# 1. 引言

随着语言模型能力的不断提升，对其行为的期望也相应增长。人们对模型的需求不仅仅是提供准确的回答，还希望它们在多种情境下展现出符合人类广泛偏好的行为。这些偏好涵盖了有效性[1, 2, 3]、安全性[4]、回答的一致性和逻辑性[5, 6]、性别偏见[7]以及许多其他目标。满足这样异质的需求在单一模型中是一个挑战。强化学习（RL）已成为对齐大型语言模型以实现如此多样化的人类偏好的实际训练流程。特别是，最近的基于RL的方法开始在训练中引入多种奖励，每种奖励旨在捕捉不同的人类偏好，并共同驱动模型朝向人类偏好的行为。尽管对多奖励RL的兴趣日益增长，但最近的工作[1, 3, 5]主要集中在奖励设计本身，并且通常直接依赖于将群体相对策略优化（GRPO）应用于多奖励RL优化，而往往没有检验GRPO是否适合优化异质奖励的组合。本文重新审视GRPO在多奖励设置中的适用性，并表明直接应用GRPO来规范化不同组合的推演奖励可能导致它们崩溃为相同的优势值，这有效限制了训练信号的精度，如图所示。这种崩溃消除了奖励维度之间的重要区分，导致不准确的策略更新、次优的奖励收敛，并且在许多情况下，导致训练早期失败。为克服这些挑战，我们提出了群体奖励解耦规范化政策优化（GDPO），它解耦每个单独奖励的群体规范化，如图1a所示，以确保不同奖励组合之间的区分能够更好地保留，并更准确地反映模型响应之间的相对差异。这有助于更精确的多奖励优化，并显著改善训练收敛。在这种解耦的群体规范化之后，我们应用批量优势规范化，以确保优势的大小不会随着单个奖励数量的增加而增加。我们在三个任务上比较GDPO和GRPO：工具调用、数学推理和代码推理。这些任务涵盖了多种目标，包括工具调用的准确性和格式正确性、数学推理的准确性与推理长度约束的一致性，以及代码通过率和错误率。在所有任务中，GDPO的收敛性更好。例如，在图1b中，使用GDPO训练Qwen2.5-1.5B-Instruct在工具调用任务中比GRPO获得了更高的正确性和格式合规性。在具有挑战性的数学任务中，GDPO始终优于GRPO。例如，使用GDPO训练DeepSeek-R1-1.5B和Qwen3-4B-Instruct在AIME上相对GRPO的准确性提高了$6.3\%$和$2.3\%$，同时保持了更多的简短响应。综上所述，这些结果证明了GDPO的有效性和通用性，显示出GDPO作为多奖励RL优化的一个更好替代方案，优于GRPO。我们的贡献如下： • GRPO奖励崩溃的分析。我们展示了在多奖励RL优化中，幼稚地应用GRPO可能会将不同的推演奖励组合崩溃为相同的优势值，从而降低学习信号的分辨率。 • 修复GRPO奖励崩溃。我们提出GDPO，分别对每个奖励进行群体解耦规范化，以更好地保留跨奖励的区分，并实现更准确的多奖励优化。 • 除GDPO外，我们还系统性地概述了如何修改奖励函数和调整奖励权重，以更加忠实地对齐不同优先级的偏好。 • 我们对工具调用、数学推理和代码推理三个任务进行了广泛的实验，比较GDPO在优化对应于准确性、格式正确性、长度约束和代码质量等广泛奖励方面的有效性。在所有设置中，GDPO始终优于GRPO，显示出训练收敛性提高和下游性能更强，能够更紧密地与多样的偏好集对齐。

# 2. GRPO在多奖励强化学习中奖励信号崩溃的倾向

近期出现了诸如群体相对策略优化（GRPO）及其变种（包括DAPO和Reinforce++-Baseline）等广泛采用的强化学习算法，因其高效性和简洁性而受到关注。与近端策略优化（PPO）不同，GRPO通过利用群体相对优势估计进行策略更新，从而不再需要价值模型。目前，GRPO主要用于优化单一目标奖励，通常关注准确性。然而，随着模型能力的不断提升，近期的研究越来越倾向于优化多目标奖励，使之更好地符合人类偏好。现有的多奖励强化学习方法通常采用简单直接的策略：将所有奖励组件相加并直接应用GRPO。形式上，对于给定的问题回答对$( q _ { i } , o _ { j } )$，其中行为策略$\pi _ { \theta _ { \mathrm { o l d } } }$采样$G$个响应$\{ o _ { j } \} _ { j = 1 } ^ { G }$，假设有$n$个目标，第$j$个响应的聚合奖励$r$被计算为每个目标奖励的总和：

$$
r _ { \mathrm { s u m } } ^ { ( i , j ) } = r _ { 1 } ^ { ( i , j ) } + \cdot \cdot \cdot + r _ { n } ^ { ( i , j ) }
$$

第 $j$ 个响应的组相对优势通过对组级聚合奖励进行归一化获得：

$$
A _ { \mathrm { s u m } } ^ { ( i , j ) } = \frac { r _ { \mathrm { s u m } } ^ { ( i , j ) } - \operatorname* { m e a n } \{ r _ { \mathrm { s u m } } ^ { ( i , 1 ) } , \dots , r _ { \mathrm { s u m } } ^ { ( i , G ) } \} } { \mathrm { s t d } \{ r _ { \mathrm { s u m } } ^ { ( i , 1 ) } , \dots , r _ { \mathrm { s u m } } ^ { ( i , G ) } \} }
$$

相应的多奖励 GRPO 优化目标可以表示为：

$$
\mathrm { o } \left( \theta \right) = \mathbb { E } _ { ( q _ { i } , o _ { j } ) \sim D , \ \left\{ \sigma _ { j } \right\} _ { j = 1 } ^ { G } \sim \pi \sigma _ { \mathrm { o d d } } \left( \cdot \vert q \right) } \left[ \frac { 1 } { G } \sum _ { j = 1 } ^ { G } \frac { 1 } { \left. \sigma _ { j } \right. } \sum _ { t = 1 } ^ { \vert o _ { j } \vert } \mathrm { m i n } \left( s _ { i , t } ( \theta ) A _ { \mathrm { s u m } } ^ { ( i , j ) } , \ \mathrm { c l i p } ( s _ { i , t } ( \theta ) , 1 - \epsilon , 1 + \epsilon ) A _ { \mathrm { s u m } } ^ { ( i , j ) } , \ \right. \right.
$$

其中 st(θ) = πθ1d( (q,o，$\epsilon$ 表示裁剪阈值。为了清晰起见，我们在此公式中省略了 KL 散度损失项。我们首先重新审视将 GRPO 应用于多奖励强化学习优化的这一普遍做法，并识别出一个先前被忽视的问题，即 GRP 本质上压缩了奖励信号，导致优势估计中的信息损失。为了说明这一点，我们从一个简单的训练设置开始，然后扩展到更一般的情况。考虑一个场景，我们为每个问题生成两个推演以计算组相对优势，任务涉及两个二元奖励 $r _ { 1 } , r _ { 2 } \in \{ 0 , 1 \}$ 。因此，每个推演的总奖励可以取值为 $\{ 0 , 1 , 2 \}$ 。

如图 2 所示，我们枚举了组内所有可能的推演奖励组合，表示为（推演 $1 ^ { \prime } { \tt s }$ 总奖励，推演 $2 ^ { \prime } { \tt s }$ 总奖励）及其相应的归一化优势，表示为（推演 $1 ^ { \prime } s$ 归一化优势，推演 ${ \boldsymbol { \mathcal { Z } } } ^ { \prime } { \boldsymbol { s } }$ 归一化优势）。尽管在排序时有六种不同的组合，但在应用组内奖励归一化后，仅有两个唯一优势组会合并。具体而言，$( 0 , 1 )$，$( 0 , 2 )$，和 $( 1 , 2 )$ 产生相同的归一化优势 $A _ { \mathrm { s u m } }$ 为（−0.7071, 0.7071），而 $( 0 , 0 )$，$( 1 , 1 )$，和 $( 2 , 2 )$ 的结果均为 $( 0 , 0 )$。这表明了 GRPO 在多奖励优化中优势计算的基本局限性，过度压缩了丰富的组内奖励信号。直观上，$( 0 , 2 )$ 应该产生比 $( 0 , 1 )$ 更强的学习信号，因为总奖励为 2 表示同时满足两个奖励，而奖励为 1 仅对应于实现一个。因此，当另一个推演仅获得零奖励时，$( 0 , 2 )$ 应该产生比 $( 0 , 1 )$ 更大的相对优势。这一局限性也可能引入训练不稳定的风险，因其导致不准确的优势估计。如图 5 所示，在使用 GRPO 进行训练时，正确奖励分数在大约 400 次训练步骤后开始下降，这表明部分训练崩溃。

最近，Dr.GRPO 和 DeepSeek-v3.2 采用了一种变体的 GRPO，移除了标准差归一化项 $A _ { \mathrm { s u m } } ^ { ( i , j ) } = r _ { \mathrm { s u m } } ^ { ( i , j ) } - \mathrm { m e a n } \{ r _ { \mathrm { s u m } } ^ { ( i , 1 ) } , \dots , r _ { \mathrm { s u m } } ^ { ( i , G ) } \}$。尽管这些工作进行了一些修改，但在此背景下，我们发现专门去除标准差归一化确实缓解了优势的计算问题：$( 0 , 1 )$ 和 $( 0 , 2 )$ 现在分别具有 $( - \theta . 5 , \theta . 5 )$ 和 $( - 1 . 0 , 1 . 0 )$ 的显著优势。然而，当将此设置推广到更大数量的推演次数，同时固定奖励数量时，如图 3 所示，我们观察到这种固定仅轻微增加了与 GRPO 相比的独特优势组数量。在固定推演次数为四次的设置下，也观察到类似的趋势，但奖励数量逐渐增加。在这种情况下，我们也仅观察到独特优势组数量的适度提升。此外，我们在第 4.1.1 节中实证检验了去除标准差归一化项的有效性，发现该修改并没有带来更好的收敛性或下游评估性能。

![](images/2.jpg)  
Figure 2 | Comparison of GRPO and GDPO advantage computation in a two-binary-reward, two-rollout example. GRPO maps different reward combinations into only two distinct advantage groups, whereas GDPO normalizes each reward independently and retains three distinct groups of advantage values. We skip the batch-wise normalization calculation step in GDPO here for simplicity since it does not change the number of distinct advantage groups.

# 3. 方法

# 3.1. 群体奖励-解耦归一化策略优化

为了解决这些挑战，我们提出了群体奖励-解耦归一化策略优化（GDPO），这一方法旨在更好地保持不同奖励组合之间的区分，并更准确地捕捉它们在最终优势中的相对差异。与直接对聚合奖励总和应用群体归一化的GRPO不同，GDPO通过在聚合之前先对每个奖励分别进行群体归一化来解耦这一过程。具体而言，GDPO并不是首先将所有$n$个奖励相加（如公式1所示），然后应用群体归一化以获得$A_{ \mathrm { s u m } }$（公式2），而是计算第$i^{\mathrm{th}}$个问题的第$j^{\mathrm{th}}$次推演的每个奖励的归一化优势，具体为：

$$
A _ { 1 } ^ { ( i , j ) } = \frac { r _ { 1 } ^ { ( i , j ) } - \operatorname * { m e a n } \{ r _ { 1 } ^ { ( i , 1 ) } , \ldots , r _ { 1 } ^ { ( i , G ) } \} } { \operatorname { s t d } \{ r _ { 1 } ^ { ( i , 1 ) } , \ldots , r _ { 1 } ^ { ( i , G ) } \} } , \quad \ldots , \quad A _ { n } ^ { ( i , j ) } = \frac { r _ { n } ^ { ( i , j ) } - \operatorname * { m e a n } \{ r _ { n } ^ { ( i , 1 ) } , \ldots , r _ { n } ^ { ( i , G ) } \} } { \operatorname { s t d } \{ r _ { n } ^ { ( i , 1 ) } , \ldots , r _ { n } ^ { ( i , G ) } \} }
$$

![](images/3.jpg)  
Figure 3 | Comparison of the number of distinct advantage groups produced by GRPO, GRPO without standard deviation normalization (GRPO w/o std), and GDPO. As the number of rollouts (left) or rewards (right) grows, GDPO consistently preserve a substantially larger number ofdistinct advantage groups compared to GRPO and GRPO w/o std. This results in advantage estimations that provide more expressive training signals.

用于策略更新的总体优势则通过首先对所有目标的归一化优势进行求和来获得：

$$
\hat { A } _ { \mathrm { s u m } } ^ { ( i , j ) } = \frac { A _ { \mathrm { s u m } } ^ { ( i , j ) } = A _ { 1 } ^ { ( i , j ) } + \dots + A _ { n } ^ { ( i , j ) } } { \mathrm { s u m } } \cdot
$$

然后将批次优势归一化应用于多重奖励优势的总和，这确保了 $\hat { A } _ { \mathrm { s u m } } ^ { ( i , j ) }$ 的引入。通过实证研究，我们还发现这个归一化步骤提高了训练的稳定性，如附录 A 所示，去掉批次归一化有时会导致收敛失败。

通过分离每个奖励的归一化，GDPO 缓解了 GRPO 优势估计中存在的信息损失问题，如图 2 所示。需要注意的是，由于 GDPO 中的批次归一化步骤并未改变不同优势组的数量，因此为了清晰起见，此处省略了该步骤。从图中，我们可以看到在采用 GRPO 时，不同的奖励组合，如 $( 0 , 2 )$ 和 $( 0 , 1 )$ ，导致相同的归一化优势，掩盖了它们之间的微妙差异。相比之下，GDPO 通过为每个组合分配不同的优势值来保留这些细微差别，例如，经过 GDPO 归一化后，奖励组合 $( 0 , 1 )$ 变为 $\left( - \theta . 7 0 7 1 , \theta . 7 0 7 1 \right)$ ，而 $( 0 , 2 )$ 变为 $\left( - 1 . 4 1 4 2 , 1 . 4 1 4 2 \right)$ ，这更恰当地反映了 $( 0 , 2 )$ 应该比 $( 0 , 1 )$ 产生更强的学习信号。类似地，当将推演次数扩展到三个时，GRPO 会将 $( 1 , 1 , 1 )$ 分配优势值 $( \theta , \theta , \theta )$ 。然而，$( 1 , 1 , 1 )$ 可能来自异构奖励划分，如 $r _ { 1 } = ( 1 , 1 , 0 )$ 或 $r _ { 2 } = ( 0 , 0 , 1 )$ ，此时 GDPO 将产生非零优势，从而保留了各奖励维度之间的有意义差异。

我们进一步量化了GDPO的有效性，通过比较在两种实验设置下GDPO、GRPO和不带标准化的GRPO所产生的不同优势组数量，如图3所示。在具有不同数量推演的双奖励场景中，GDPO始终产生显著更高数量的不同优势组，随着推演数量的增加，差距进一步扩大。另一方面，当固定推演数量为四并增加奖励数量时，出现了类似的模式，GDPO表现出随着目标数量的增长，优势粒度逐渐增大。这表明，所提出的解耦归一化方法有效地增加了所有强化学习设置中不同优势组的数量，并使优势估计更加精确。除了这些理论上的改进外，我们还观察到使用GDPO始终会导致更稳定的训练曲线和更好的收敛性。例如，在工具调用任务中，GDPO在格式奖励和正确性奖励上都实现了更好的收敛，如图中所示，GDPO还消除了在数学推理任务中GRPO观察到的训练崩溃问题，如图5所示，使用GDPO训练的模型在整个训练过程中持续提高了正确性奖励分数。第4节的额外实证结果进一步确认了GDPO在各种下游任务中与目标偏好实现更强对齐的能力。

# 3.2. 有效地纳入优先级变化

到目前为止，我们假设所有目标的权重相等。然而，在实际应用中，这一假设并不总是成立。本节将系统性地概述如何调整与不同目标相关联的奖励权重，或修改奖励函数以优先考虑更重要的目标。我们还将讨论在基础奖励难度差异显著时，这两种设计选择的不同表现。通常实践中会为每个奖励分配不同的权重，以编码目标之间的不同优先级，使得 $r _ { \mathrm { s u m } } = w _ { 1 } r _ { 1 } + \cdots + w _ { n } r _ { n }$，从而控制每个奖励对政策更新所用最终优势的贡献。而在 GDPO 中，这种加权应用于每个奖励的归一化优势，如下所示：

$$
A _ { \mathrm { s u m } } ^ { ( i , j ) } = w _ { 1 } A _ { 1 } ^ { ( i , j ) } + \cdot \cdot \cdot + w _ { n } A _ { n } ^ { ( i , j ) }
$$

然而，我们发现调整奖励权重并不总能在基础目标的难度水平存在显著差异时产生预期的行为。如果一个目标远比其他目标容易，模型往往会专注于最大化该目标的奖励，而不考虑分配的权重。因此，为了更有效地迫使模型将更多注意力分配给与更具挑战性的目标相关的奖励，权重差异必须足够大，以补偿难度的差异。然而，即使进行了这样的调整，模型仍可能更倾向于优化更容易获得的奖励，而不是用户希望优先考虑的目标，这一点在第4.2.1节中我们通过实证进行了验证。因此，一些近期的研究通过将较容易的奖励与较困难的奖励相结合来应对这种奖励黑客现象。具体来说，给定两个奖励 $r_{k}$ 和 $r_{l}$，将 $r_{k}$ 条件化于 $r_{l}$ 可以表述为：

$$
r _ { k } = { \left\{ \begin{array} { l l } { r _ { k } , } & { { \mathrm { i f ~ } } r _ { l } \geq t } \\ { 0 , } & { { \mathrm { o t h e r w i s e } } . } \end{array} \right. }
$$

通过这样的奖励函数设计，模型只有在奖励$r_{l}$满足预定义的评分阈值$t$时才能接收到奖励$r_{k}$，因此，模型被迫始终优先最大化人类优先的奖励，从而完全缓解了上述问题。在第4.2.1节中展示了该策略的实证有效性，其中使用条件奖励函数训练的模型在优先目标上的表现优于那些没有条件限制但只对优先奖励赋予了更大权重的模型。我们还观察到，在解决主导的奖励问题后，为细粒度优先级调整分配不同的奖励权重也能更真实地反映最终模型的行为。

# 4. 实验

我们首先评估 GDPO 在工具调用任务（第 4.1 节）中的有效性，与 GRPO 进行比较，该任务需要优化两个奖励：工具调用正确性和格式合规性。接着，我们呈现一项消融研究，考察 GRPO 在有和没有标准差归一化情况下的训练收敛性和下游性能。然后，我们在数学推理任务（第 4.2 节）中比较 GDPO 和 GRPO，该任务优化两个隐含竞争的奖励：准确性和长度限制。我们进一步开展广泛的分析，考察不同奖励权重的影响，以及修改奖励函数以更好地反映人类偏好的不同优先级，特别是在奖励在难度上存在显著差异时。最后，我们将优化的奖励数量扩展到三个，并在编码推理（第 4.3 节）中比较 GRPO 和 GDPO，联合优化代码生成准确性、长度限制的遵循率和错误率，进一步证明 GDPO 在具有三个奖励目标的设置中有效地进行了泛化。

# 4.1. 工具调用

![](images/4.jpg)  
Figure 4 | Median and IQR reward curves across five runs of Qwen2.5-1.5B on the tool-calling task for GDPO, GRPO, and GRPO w/o std. GDPO consistently converges to higher correctness and format rewards, while GRPO w/o std matches correctness gains but fails to converge on the format reward.

我们在工具调用任务上将 GDPO 与 GRPO 进行比较，遵循 ToolRL [12] 的设置。具体而言，该模型经过训练学习如何将外部工具结合到推理轨迹中，以解决用户任务，遵循附录 B 所示的输出格式，其中推理步骤必须包含在 <think></think> 中，工具调用必须出现在 <tool_call></tool_call> 中，模型的最终答案必须放在 <response></response> 内。我们采用与 ToolRL 相同的训练集进行强化学习训练，该训练集包含来自 ToolACE [15] 的 2000 个样本，来自 Hammar [16] 的 1000 个样本和来自 xLAM [17] 的 1000 个样本。每个训练实例包含一个问题及其对应的真实工具调用。训练包含两个奖励：格式奖励：格式奖励 $\mathcal { R } _ { \mathrm { f o r m a t } } \in \{ 0 , 1 \}$ 用于检查模型输出是否满足所需结构，并且在正确的顺序中包含所有必要字段。 •正确性奖励：正确性奖励 $\mathcal { R } _ { \mathrm { c o r r e c t } } \in [ - 3 , 3 ]$ 通过工具名称匹配、参数名称匹配和参数内容匹配三个指标评估模型生成的工具调用与真实调用的对比。关于奖励公式的完整描述见附录 C。我们使用 GRPO 和 GDPO 训练 Qwen-2.5-Instruct (1.5B 和 3B) [18]，利用 verl [19] 进行了 100 步训练，采用 ToolRL 的 GRPO 配方中的原始超参数设置。我们对每个训练问题使用四次推演，批量大小为 512，最大响应长度为 1024。完整的超参数配置列在附录 D 中。我们在伯克利函数计算排行榜 (BFCL-v3) [20] 上评估训练好的模型，该排行榜是一个全面的基准，涵盖了广泛的挑战，包括单步推理、多步工具使用、实时执行、无关工具拒绝、同时多工具选择和多工具执行。我们通过五次运行对模型进行了 GRPO 和 GDPO 的微调，并在表 1 中报告了 BFCL-v3 的平均准确性和平均格式正确性。此外，我们在图 4 中绘制了两种方法的中位数训练曲线及四分位范围。从训练曲线中，我们观察到 GDPO 在所有运行中格式和正确性奖励得分上始终收敛到更高的值。尽管 GDPO 在达到格式奖励收敛时所需的步数变异性较大，但最终比 GRPO 达到了更好的格式合规性。对于正确性奖励，GDPO 显示出更快的早期改进，并在后期阶段达到比 GRPO 基线更高的奖励得分，证明了 GDPO 在提供更准确的优势估计方面的有效性，从而导致更好的优化。表 1 | GDPO 和 GRPO 训练的 Qwen2.5-Instruct-1.5B/3B 模型在工具调用准确性和格式正确性方面的比较。报告结果为五次运行的平均值。

<table><tr><td></td><td></td><td>Live Ocerall Acc ↑ Multi Turn Overall Acc ↑ Non-Live Overall Acc ↑</td><td></td><td>Avg Acc ↑</td><td>Correct Format ↑</td></tr><tr><td>Qwen2.5-Instruct-1.5B</td><td>37.89%</td><td>0.12%</td><td>15.63%</td><td>17.88%</td><td>4.74%</td></tr><tr><td>GRPO</td><td>50.63%</td><td>2.04%</td><td>37.87%</td><td>30.18%</td><td>76.33%</td></tr><tr><td>GDPO</td><td>55.36%</td><td>2.50%</td><td>40.58%</td><td>32.81%</td><td>80.66%</td></tr><tr><td>Qwen2.5-Instruct-3B</td><td>63.57%</td><td>1.38%</td><td>30.75%</td><td>31.90%</td><td>58.37%</td></tr><tr><td>GRPO</td><td>69.23%</td><td>3.14%</td><td>45.24%</td><td>39.20%</td><td>81.64%</td></tr><tr><td>GDPO</td><td>71.22%</td><td>4.59%</td><td>46.79%</td><td>40.87%</td><td>82.23%</td></tr></table>

在表1中展示的BFCL-v3评估中，GDPO在平均工具调用准确率和格式正确性方面也始终优于GRPO训练的对照组。在训练Qwen2.5-Instruct-1.5B时，GDPO在Live/non-Live任务上分别提升了近5%和3%，在整体平均准确率上大约提升了$2.7 \%$，格式正确率提高了超过4%相较于GRPO。对于3B模型，观察到类似的改进，GDPO在所有子任务中继续优于GRPO，准确率提升最高可达2%，并且提供了更好的格式合规率。

# 4.1.1. 在 GRPO 中去除标准差归一化项是否有任何好处？

表 2 | GRPO、GRPO 无标准差，以及 GDPO 训练的 Qwen2.5-Instruct-1.5B/3B 模型在工具调用准确性和格式正确性上的比较。报告的结果是五次运行的平均值。

<table><tr><td></td><td>Live Ocerall Acc ↑</td><td>Multi Turn Overall Acc ↑</td><td>Non-Live Overall Acc ↑</td><td>Avg Acc ↑</td><td>Correct Format ↑</td></tr><tr><td>Qwen2.5-1.5B-Instruct</td><td>37.89%</td><td>0.12%</td><td>15.63%</td><td>17.88%</td><td>4.74%</td></tr><tr><td>GRPO</td><td>50.63%</td><td>2.04%</td><td>37.87%</td><td>30.18%</td><td>76.33%</td></tr><tr><td>GRPO w/o std</td><td>47.19%</td><td>1.47%</td><td>39.11%</td><td>29..26%</td><td>0%</td></tr><tr><td>GDPO</td><td>55.36%</td><td>2.50%</td><td>40.58%</td><td>32.81%</td><td>80.66%</td></tr></table>

从图3可以回忆到，在GRPO中去掉标准差归一化项（表示为GRPO w/0 std）会略微增加不同优势组的数量。在本节中，我们将实证检验这一修改的有效性。按照之前的实验，我们运行GRPO w/o std五次，并报告在BFCL-v3上的平均准确率和平均格式正确率。在图1b中显示的奖励训练曲线中，我们观察到，尽管GRPO w/o std收敛到一个与GDPO相似且高于标准GRPO的正确性奖励，但它并未完全改善格式奖励。这一失败导致BFCL-v3上的正确格式比例为$0\%$（见表2），表明模型并未学习到所需的输出结构。这也表明，单纯去掉标准差归一化项以增加优势多样性可能会引入训练的不稳定性，从而最终阻碍多奖励强化学习中的成功收敛。

# 4.2. 数学推理

我们考虑一个数学推理任务，该任务优化两个隐性竞争的奖励：准确性和遵循长度限制。我们的目标是在保持生成输出在预定义的响应长度内的同时，提高模型在具有挑战性的数学问题上的表现，以鼓励高效的问题解决。我们使用 GRPO 和 GDPO 对 DeepSeek-R1-1.5B、DeepSeek-R1-7B [8] 和 Qwen3-4B-Instruct [21] 进行训练，训练数据集为 DeepScaleR-Preview 数据集 [22]，包括 4 万个竞争水平的数学问题，训练持续 500 步。训练使用 verl [19]，并遵循原始 DeepSeek-R1 提示格式 [8]。根据 DLER 设置 [14]，我们引入动态采样、更高的裁剪阈值和来自 DAPO [9] 的 token-mean 损失，使用 16 次推演，批量大小为 512，最大响应长度为 8000 个词元。完整的超参数设置在附录 E 中提供。训练使用两个奖励：长度奖励：长度奖励 $\mathcal { R } _ { \mathrm { l e n g t h } } \in \{ 0 , 1 \}$ 检查模型的输出是否保持在目标长度 $\it l$ 内，所有剩余实验的目标长度设置为 4000 个词元。

$$
\mathcal { R } _ { \mathrm { l e n g t h } } = \left\{ \begin{array} { l l } { 1 , } & { \mathrm { i f ~ r e s p o n s e ~ l e n g t h } \leq l } \\ { 0 , } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$

正确性奖励：正确性奖励 $\mathcal { R } _ { \mathrm { c o r r e c t } } \in \{ 0 , 1 \}$ 表示从模型的响应中提取的最终答案是否与真实标注数据相匹配。我们在 AIME-24 [23]、AMC（AMC 2022 和 AMC 2023） [24]、MATH [25]、Minerva [26] 和 Olympiad Bench [27] 上比较了 GRPO 和 GDPO 训练的模型。所有评估均使用 vLLM 作为推理后端，采样温度为 0.6，$t o p _ { p } = 0 . 9 5$，最大响应长度为 32k 词元。对于每个评估问题，我们生成 16 个样本，并报告平均 pass@1 分数和平均超长比率，记作 Exceed，衡量超过预定义长度限制 4000 词元的模型响应所占的百分比。

![](images/5.jpg)  
Figure 5 | Training behavior of GRPO and GDPO on DeepSeek-R1-1.5B across correctness reward, length reward, and maximum batch response length. Both methods rapidly maximize the length reward, briefly suppressing correctness, yet GDPO subsequently recovers it and surpasses GRPO. After roughly 400 steps, GRPO's correctness score declines and its length-constraint violations increase, as reflected by risingmaximum response lengths. In contrast, GDPO continues to improve correctness while steadily improving the control over response length.

从图5中展示的GRPO和GDPO在DeepSeek-R1-1.5B上的训练曲线来看，我们首先观察到无论优化方法为何，模型倾向于最大化更容易的奖励。在这种情况下，长度奖励更容易优化，GRPO和GDPO在大约前100步训练内都达到了满分的长度得分。我们还看到，长度奖励的快速上升与正确性奖励的早期下降相吻合，这表明这两种奖励在竞争。在训练的初始阶段，模型优先满足长度约束，往往以更具挑战性的正确性目标为代价。然而，从正确性奖励的轨迹来看，我们观察到GDPO比GRPO更有效地恢复了正确性奖励，在相似的训练步数下达到了更高的正确性得分。我们还观察到，GRPO的训练在400步后开始不稳定，正确性奖励得分逐渐下降，而GDPO的正确性得分则持续提高。此外，尽管GDPO和GRPO在整个训练过程中保持了几乎完美的长度得分，我们也记录了每个训练批次中的最大响应长度，以评估模型在更极端情况下如何满足长度约束。结果显示，尽管GRPO几乎达到了满分长度奖励，但其最大响应长度在大约400步训练后开始急剧增加，而GDPO的最大响应长度则持续下降。在附录中的图9和图10中，我们可以看到在DeepSeek-R1-7B和Qwen3-4B-Instruct的训练曲线中，GDPO始终提供了更好的长度约束对齐。这一对比进一步说明了GDPO在多奖励优化方面的有效性，相较于GRPO。

此外，表3中的基准结果显示，经过GDPO训练的模型不仅在推理效率上较原始模型有显著提高，在AIME上的超长比例减少了高达80%，而且在大多数任务上也提供了更高的准确性。此外，GDPO在准确性和长度约束目标上通常优于GRPO。对于DeepSeek-R1-1.5B，GDPO在所有基准上均优于GRPO，在MATH、AIME和奥林匹克测试中分别提高了准确性2.6% / 6.7% / 2.3%，同时在所有任务中也减少了超长比例。对于DeepSeek-R1-7B和Qwen3-4B-Instruct也呈现出类似趋势，GDPO实现了更强的准确性与效率权衡。在更具挑战性的AIME基准上，GDPO的准确性提高了近3%，而超长率减少至0.2%和0.1%，相比之下，DeepSeek-R1-7B和Qwen3-4B-Instruct在GRPO下的超长率分别为2.1%和2.5%。这些结果表明，GDPO不仅在多种数学任务中提高了推理准确性，同时也更有效地遵守了长度约束，突显了其在多重奖励优化中的优势。表3 | GRPO和GDPO训练的DeepSeek-R1-1.5B/7B模型在数学推理基准测试中的Pass@1准确性和超出长度约束的响应比例比较。

<table><tr><td rowspan="2" colspan="2"></td><td colspan="3">DeepSeek-R1-1.5B</td><td colspan="3">DeepSeek-R1-7B</td><td colspan="3">Qwen3-4B-Instruct</td></tr><tr><td></td><td>GRPO</td><td>GDPO</td><td>-</td><td>GRPO</td><td>GDPO</td><td></td><td>GRPO</td><td>GDPO</td></tr><tr><td rowspan="2">MATH</td><td>Acc ↑|</td><td>84.3%</td><td>83.6%</td><td>86.2%</td><td>93.6%</td><td>94.1%</td><td>93.9%</td><td>94.6%</td><td>93.9%</td><td>93.9%</td></tr><tr><td>Exceed ↓</td><td>35.0%</td><td>1.5%</td><td>0.8%</td><td>26.0%</td><td>0.5%</td><td>0.1%</td><td>11.3%</td><td>0.8%</td><td>0.1%</td></tr><tr><td rowspan="2">AIME</td><td>Acc ↑</td><td>29.8%</td><td>23.1%</td><td>29.4%</td><td>55.4%</td><td>50.2%</td><td>53.1%</td><td>63.7%</td><td>54.6%</td><td>56.9%</td></tr><tr><td>Exceed ↓</td><td>91.5%</td><td>10.8%</td><td>6.5%</td><td>85.6%</td><td>2.1%</td><td>0.2%</td><td>71.3%</td><td>2.5%</td><td>0.1%</td></tr><tr><td rowspan="2">AMC</td><td>Acc ↑</td><td>62.0%</td><td>64.5%</td><td>69.0%</td><td>82.9%</td><td>83.8%</td><td>84.0%</td><td>84.5%</td><td>85.2%</td><td>84.3%</td></tr><tr><td>Exceed ↓</td><td>67.5%</td><td>3.2%</td><td>2.3%</td><td>57.2%</td><td>0.6%</td><td>0.3%</td><td>33.9%</td><td>0.7%</td><td>0.1%</td></tr><tr><td rowspan="2">Minerva</td><td>Acc ↑|</td><td>38.41.%</td><td>43.5%</td><td>44.0%</td><td>49.8%</td><td>53.2%</td><td>53.8%</td><td>50.7%</td><td>52.4%</td><td>51.9%</td></tr><tr><td>Exceed ↓</td><td>51.4%</td><td>1.7%</td><td>0.3%</td><td>41.8%</td><td>0.2%</td><td>0.1%</td><td>9.1%</td><td>0.3%</td><td>0.1%</td></tr><tr><td rowspan="2">Olympiad</td><td>Acc ↑</td><td>44.1%</td><td>44.3%</td><td>46.6%</td><td>58.2%</td><td>60.2%</td><td>59.7%</td><td>65.7%</td><td>66.8%</td><td>67.5%</td></tr><tr><td>Exceed ↓</td><td>70.1%</td><td>2.6%</td><td>1.9%</td><td>60.6%</td><td>1.1%</td><td>0.4%</td><td>41.3%</td><td>1.6%</td><td>1.0%</td></tr></table>

![](images/6.jpg)  
4.2.1. Impact analysis of different reward priority variation configurations   
Figure 6 | Average accuracy and exceed-length ratios for GRPO/GDPO-trained DeepSeek-R1-7B models under varying length reward weights $\{ 1 . 0 , 0 . 7 5 , 0 . 5 , 0 . 2 5 \}$ , with and without the conditioned length reward $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ , on mathematical reasoning tasks.

到此为止，我们假设所有奖励的优先级都是相同的。然而，如图 5 所示，模型通常在优化较容易的目标时，会牺牲较困难的目标，即使这两个目标的奖励权重相同。在本节中，我们研究调整奖励权重是否能够引导模型在期望时优先优化正确性奖励而非长度奖励，特别是在两个目标在难度上存在明显差异的情况下。

我们首先将 $\mathcal { R } _ { \mathrm { c o r r e c t } }$ 的奖励权重固定为 1，记作 $w _ { \mathrm { c o r r e c t } }$，同时在集合 $\{ 0 . 2 5 , 0 . 5 , 0 . 7 5 , 1 . 0 \}$ 上变化 $\mathcal { R } _ { \mathrm { l e n g t h } }$ 的奖励权重，记作 $w _ { \mathrm { l e n g t h } }$。这一设置使我们能够研究减少 $w _ { \mathrm { l e n g t h } }$ 是否促使模型优先最大化更具挑战性的正确性奖励。我们在 DeepSeek-R1-7B 上进行此实验，并在图 6 中绘制 MATH 和 AIME 的平均准确率和超出平均长度比例。其余任务的完整结果见附录 G。

从结果来看，我们观察到将 $w _ { \mathrm { l e n g t h } }$ 降低到 0.75 或 0.5 对平均超长比的影响很小，GRPO 在 AIME 上的变化仅为 $0 . 4 \%$ 和 $0 . 2 \%$，GDPO 的变化为 $1 . 3 \%$ 和 $0 . 6 \%$。此外，降低 $w _ { \mathrm { l e n g t h } }$ 不一定会放宽长度约束，因为将 $w _ { \mathrm { l e n g t h } }$ 从 0.75 降至 0.5 并未在 AIME 或 MATH 上对 GRPO 或 GDPO 一致地增加超长比。这表明，仅仅调整奖励权重并不能可靠地促使在目标具有实质性难度差异时产生预期的优先级。只有当 $w _ { \mathrm { l e n g t h } }$ 降至 0.25，使其足以补偿目标之间的难度差异时，我们才在 GRPO 和 GDPO 的 AIME 上，以及 GDPO 的 MATH 上观察到超长比的明显变化。

![](images/7.jpg)  
Figure 7 | Training curves of GRPO and GDPO with the conditioned length reward $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ on DeepSeek-R1-7B across correctness reward, length reward.

接下来，我们研究将更简单的长度奖励与更具挑战性的正确性奖励相结合，是否可以帮助减轻这两个目标之间的难度差异，并帮助改善优先级对齐。遵循第3.2节中的公式，我们将原始的长度奖励 $\mathcal { R } _ { \mathrm { l e n g t h } }$ 替换为定义为条件长度奖励：

$$
\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } } = \left\{ \begin{array} { l l } { 1 , } & { \mathrm { i f ~ r e s p o n s e ~ l e n g t h } \leq l } \\ { 0 , } & { \mathrm { o t h e r w i s e . } } \end{array} \right.
$$

在这种公式中，模型仅在生成的响应也是正确时才会获得长度奖励。首先，我们观察到采用修改后的奖励函数 $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ 可以防止模型在训练初期过于激进地最大化长度奖励。这种奖励设计还有助于避免模型在尝试满足长度约束时正确性奖励得分的大幅下降。从图7中可以看出，训练初期平均正确性奖励仅略有下降，随后逐渐恢复。

从表4中，我们还观察到，使用$\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$相比仅仅调整$\mathcal { R } _ { \mathrm { l e n g t h } }$的权重$w _ { \mathrm { l e n g t h } }$，对于GRPO和GDPO而言，平均超过长度比例的增加更为显著，这表明更有效地放宽了长度约束。然而，GRPO未能将这一放宽的约束转化为有意义的准确性提升。相反，GDPO更有效地优先考虑了正确性奖励，相较于不使用$\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$，在训练中取得了更一致的准确性提升，同时引入了大幅较小的长度违反增幅。例如，使用带有$\tilde { \mathcal { R } }$长度的GDPO在AIME上实现了$4 . 4 \%$的准确性提升，并将长度超过比例降低了$1 6 . 9 \%$，在AMC上实现了$3 \%$的准确性提升，同时比GRPO在使用相同奖励时减少了4.8%的长度违反。表4 | GRPO与GDPO DeepSeek-R1-7B模型的比较，分别在有条件的长度奖励$\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$的情况下，和不使用该奖励的情况下，针对数学推理基准中Pass@1的准确性和超过长度约束的输出比例进行的比较。

<table><tr><td rowspan="3"></td><td rowspan="3"></td><td colspan="4">DeepSeek-R1-7B</td></tr><tr><td></td><td colspan="2">Rlength</td><td colspan="2">Rlength</td></tr><tr><td></td><td>- GRPO</td><td>GDPO</td><td>GRPO</td><td>GDPO</td></tr><tr><td rowspan="2">MATH</td><td>Acc ↑ |</td><td>93.6%</td><td>94.1%</td><td>93.9%</td><td>93.2%</td><td>93.9%</td></tr><tr><td>Exceed ↓|</td><td>26.0%</td><td>0.5%</td><td>0.1%</td><td>2.7%</td><td>1.4%</td></tr><tr><td rowspan="2">AIME</td><td>Acc ↑ |</td><td>55.4%</td><td>50.2%</td><td>53.1%</td><td>53.3%</td><td>57.7%</td></tr><tr><td>Exceed ↓</td><td>85.6%</td><td>2.1%</td><td>0.2%</td><td>29.2%</td><td>12.3%</td></tr><tr><td rowspan="2">AMC</td><td>Acc ↑ |</td><td>82.9%</td><td>83.8%</td><td>84.0%</td><td>82.9%</td><td>85.9%</td></tr><tr><td>Exceed ↓</td><td>57.2%</td><td>0.6%</td><td>0.3%</td><td>8.6%</td><td>3.8%</td></tr><tr><td rowspan="2">Minerva</td><td>Acc ↑ |</td><td>49.8%</td><td>53.2%</td><td>53.8%</td><td>53.2%</td><td>53.4%</td></tr><tr><td>Exceed ↓</td><td>41.8%</td><td>0.2%</td><td>0.1%</td><td>2.5%</td><td>1.0%</td></tr><tr><td rowspan="2">Olympiad</td><td>Acc ↑ |</td><td>58.2%</td><td>60.2%</td><td>59.7%</td><td>59.1%</td><td>60.8%</td></tr><tr><td>Exceed ↓ |</td><td>60.6%</td><td>1.1%</td><td>0.4%</td><td>10.3%</td><td>6.2%</td></tr></table>

我们研究在通过条件长度奖励减轻困难差异后，调整奖励权重 $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$（记作 $\tilde { w } _ { \mathrm { l e n g t h } }$）是否更准确地反映了细粒度偏好调整。我们固定正确性奖励权重，并将 $\tilde { w } _ { \mathrm { l e n g t h } }$ 变为 $\{ 0.25, 0.5, 0.75, 1.0 \}$。如图6所示，使用条件奖励训练的模型表现得更可预测。例如，将 $\tilde { w } _ { \mathrm { l e n g t h } }$ 从1.0降低到0.25，GRPO和GDPO在MATH和AIME上的超长比例稳步增加，而调整原始的 $\mathcal { R } _ { \mathrm { l e n g t h } }$ 权重时观察到的不稳定结果形成对比。最后，在所有设置中，包括不同的奖励公式和不同的奖励权重，GDPO始终提供比GRPO更好的准确性与效率的权衡。

# 4.3. 编码推理

表 5 | 比较使用 GRPO 和 GDPO 训练的 DeepSeek-R1-7B 模型在编码通过率、超长率和错误率上的表现，涵盖编码推理基准。在这里，$\mathcal { R } _ { \mathrm { p a s s } } + \tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ 指优化 $\mathcal { R } _ { \mathrm { p a s s } }$ 和 $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ ，而 $\mathcal { R } _ { \mathrm { p a s s } } + \tilde { \mathcal { R } } _ { \mathrm { l e n g t h } } + \mathcal { R } _ { \mathrm { b u g } }$ 则指优化 $\mathcal { R } _ { \mathrm { p a s s } }$、$\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ 和 $\mathcal { R } _ { \mathrm { b u g } }$ 。

<table><tr><td rowspan="3"></td><td rowspan="3"></td><td colspan="5">DeepSeek-R1-7B</td></tr><tr><td></td><td>RPass + Rlength</td><td></td><td>RPass + Rlength + RBug</td><td></td></tr><tr><td>-</td><td>GRPO2-obj</td><td>GDPO2-obj</td><td>GRPO3-obj</td><td>GDPO3-obj</td></tr><tr><td rowspan="3">Apps</td><td>Pass ↑ |</td><td>28.1%</td><td>67.2%</td><td>68.3%</td><td>68.1%</td><td>67.8%</td></tr><tr><td>Exceed ↓</td><td>73.9%</td><td>5.2%</td><td>5.0%</td><td>11.2%</td><td>8.5%</td></tr><tr><td>Bug ↓ |</td><td>32.9%</td><td>25.0%</td><td>23.5%</td><td>20.3%</td><td>18.8%</td></tr><tr><td rowspan="3">Codecontests</td><td>Pass ↑|</td><td>47.3%</td><td>63.2%</td><td>65.8%</td><td>65.6%</td><td>65.6%</td></tr><tr><td>Exceed ↓</td><td>83.0%</td><td>14.2%</td><td>14.3%</td><td>19.3%</td><td>15.8%</td></tr><tr><td>Bug ↓|</td><td>29.7%</td><td>14.1%</td><td>13.2%</td><td>3.9%</td><td>2.5%</td></tr><tr><td rowspan="3">Codeforces</td><td>Pass ↑ |</td><td>46.5%</td><td>68.1%</td><td>71.2%</td><td>69.5%</td><td>69.4%</td></tr><tr><td>Exceed ↓</td><td>82.8%</td><td>18.1%</td><td>18.4%</td><td>16.9%</td><td>13.6%</td></tr><tr><td>Bug ↓|</td><td>27.8%</td><td>7.0%</td><td>5.6%</td><td>2.5%</td><td>1.8%</td></tr><tr><td rowspan="3">Taco</td><td>Pass ↑ |</td><td>28.1%</td><td>45.1%</td><td>48.4%</td><td>44.4%</td><td>45.1%</td></tr><tr><td>Exceed ↓</td><td>78.0%</td><td>11.8%</td><td>10.8%</td><td>14.7%</td><td>10.6%</td></tr><tr><td>Bug ↓|</td><td>48.9%</td><td>37.7%</td><td>36.2%</td><td>30.0%</td><td>28.0%</td></tr></table>

我们研究GDPO在优化超过两个奖励时是否继续优于GRPO，特别是在我们的编码推理任务中。与数学推理设置类似，目标是提高模型的编码性能，同时将输出限制在预定义的目标长度内。此外，我们引入了第三个目标，鼓励模型生成无错误的代码。我们通过在Eurus-2-RL数据集[28]上训练DeepSeek-R1-7B来比较GDPO和GRPO，该数据集包含24000个编码问题，每个问题都有多个测试用例。训练使用verl [19] 框架进行400步，并采用与数学推理实验中相同的超参数配置。训练优化三个奖励：通过率奖励：通过率奖励 $\mathcal { R } _ { \mathrm { p a s s } } \in [ 0 , 1 ]$ 衡量生成代码通过的测试用例的比例：

$$
\mathcal { R } _ { \mathrm { p a s s } } = \frac { \mathrm { n u m b e r ~ o f ~ p a s s e d ~ t e s t ~ c a s e s } } { \mathrm { t o t a l ~ t e s t ~ c a s e s } } .
$$

条件长度奖励：长度奖励 $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } } \in \{ 0 , 1 \}$ 检查模型的响应是否保持在目标长度 $\it l $ 之内，并且生成的代码是否满足正确性要求：

$$
\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } } = \left\{ \begin{array} { l l } { 1 , } & { \mathrm { i f ~ r e s p o n s e ~ l e n g t h } \ \leq l \ \mathrm { a n d } \ \mathcal { R } _ { \mathrm { p a s s } } = 1 , } \\ { 0 , } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$

Bug奖励：Bug奖励 $\mathcal { R } _ { \mathrm { b u g } } \in \{ 0 , 1 \}$ 表示生成的代码是否在运行时或编译时没有错误。为了进行评估，我们在PRIME [28] 的验证集上评估训练好的模型，该验证集包括Apps [29]、CodeContests [30]、Codeforces2和Taco [31]。我们采用与数学推理评估相同的设置，使用采样温度为0.6，$t o p _ { p }$ 值为0.95，以及最大响应长度为$3 2 \mathrm { k }$ 词元。对于每个评估问题，我们生成16次推演，并报告平均测试用例通过率、平均超长比和平均Bug比率，其中Bug比率衡量生成代码中导致运行时错误或编译错误的比例。

我们在两种配置下比较了 GDPO 和 GRPO： (1) 使用 $\mathcal { R } _ { \mathrm { p a s s } }$ 和 $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ 的两奖励设置， (2) 使用 $\mathcal { R } _ { \mathrm { p a s s } }$、$\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ 和 $\mathcal { R } _ { \mathrm { b u g } }$ 的三奖励设置。我们将 GRPO 的两奖励和三奖励版本分别记作 GRPO $^ 2$ 和 GRPO $^ { 3 }$ obj，GDPO 也采用相同的标记。如表 5 所示，GDPO $^ 2$ -obj 在所有任务中提高了通过率，相比之下 GRPO $^ 2$ obj 的通过率则保持不变，且长度超标比率相似。例如，GDPO $^ 2$ obj 将 Codecontests 的通过率提高了 $2 . 6 \%$，而长度超标比率仅增加了 $0 . 1 \%$，同时在 Taco 上与 GRPO $^ 2$ obj 相比实现了 $3 . 3 \%$ 的通过率提升和 $1 \%$ 的长度违规减少。在三奖励设置中同样保持了类似的模式，其中 GDPO $^ { 3 }$ $\mathbf { o b j }$ 在所有目标之间取得了显著更好的平衡，保持了与 GRPO $^ { 3 }$ -obj 相似的通过率，同时显著降低了长度超标比率和缺陷比率。总体而言，这些结果表明，随着奖励信号数量的增加，GDPO 仍然有效。在两奖励和三奖励配置中，它在所有目标之间始终实现了比 GRPO 更有利的权衡。

# 5. 相关工作

GRPO变种 已提出若干扩展的群体相对策略优化（GRPO）以增强该框架的稳定性、有效性和效率。这些方法探索了群体归一化或策略更新的替代形式，同时仍然基于核心GRPO原则。例如，为了提高稳定性，群体序列策略优化（GSPO）根据序列似然而非词元级别定义重要性比率，执行序列级别的裁剪、奖励和优化。为了提高强化学习性能，解耦裁剪和动态抽样策略优化（DAPO）引入了四项关键技术：高额裁剪、动态采样、词元级策略梯度损失和过长奖励塑形。为了促进高效推理，群体过滤策略优化（GFPO）通过在训练期间针对每个问题抽样更大的组并根据长度和每词元奖励比率过滤响应，解决了长度膨胀的问题。在同一方向上，做对长度惩罚（DLER）提出了一种结合批量奖励归一化、更高裁剪、动态采样和简单截断长度惩罚的训练方案，实现了最先进的准确性和效率权衡。

多奖励强化学习 近年来，越来越多的研究探讨了结合多种奖励信号的强化学习方法。其中一个主要用途是建模多样的人类偏好。例如，从人类反馈中进行的安全强化学习[37]将人类对有用性和无害性的偏好分离，在微调过程中动态调整这两个目标之间的平衡。类似地，从个性化人类反馈中进行的强化学习（RLPHF）[38]通过为每种偏好训练不同的策略模型并在推理期间将它们合并，以优化大型语言模型（LLMs）以适应多种（有时是相互冲突的）偏好。ALARM（通过层次奖励对齐语言模型）[39]引入了一种层次奖励结构，综合捕捉响应质量、风格、公平性和一致性等维度。在大型语言模型的最新发展中，也整合了多奖励优化以处理复杂任务。例如，DeepSeek V3.2 [40]集成了基于规则的结果奖励、长度惩罚和语言一致性奖励，以增强推理和自主能力。多奖励强化学习的另一个重要近期应用是提高推理模型的效率，同时保持任务性能，主要是通过引入基于长度的奖励函数与基于结果的奖励相结合。例如，O1-Pruner [41]和[42]应用了标准化长度惩罚，以确保压缩比例恰当。类似地，[43]通过惩罚与样本组中最短正确响应的偏离来促进简洁性。L1 [44]引入了长度受控策略优化（LCPO），以优化准确性，同时确保响应不超过目标长度。最后，[45]提出了一种自适应奖励调整方法，基于模型性能动态调整准确性和响应长度之间的权衡。

# 6. 结论

与之前的研究不同，之前的研究主要集中于为多重奖励强化学习设计新的奖励函数，假设 GRPO 是默认的优化方法。本研究重新审视一个基本但常被忽视的问题：GRPO 是否真正适合于多重奖励优化。我们的分析显示，直接将 GRPO 应用于总奖励可能导致不同的奖励组合崩溃为相同的优势值。这种崩溃消除了奖励维度之间的重要区别，产生不准确的策略更新和较弱的优化性能，并且在许多情况下会导致训练的早期失败。为了解决这一限制，我们引入了组间解耦策略优化（GDPO），这是对 GRPO 的一种简单有效的改进，旨在适应多重奖励强化学习。GDPO 为每个奖励单独执行归一化，以保留跨奖励差异，并结合批次优势归一化，以保持随着额外奖励的加入而稳定的数值范围。这些改动导致了更好的收敛行为和更忠实于意图喜好结构的模型。我们还提出了一项系统研究，将人类偏好优先级纳入训练过程，并解释当目标之间的难度差异较大时，如何调整奖励函数。通过对工具调用、数学推理和代码推理的广泛实验，我们证明了 GDPO 始终优于 GRPO。其优势在不同数量的奖励、不同模型和不同奖励函数中均得到了验证。总体来看，我们的研究结果表明，GDPO 是一种比 GRPO 更加稳定、准确且与偏好对齐的优化方法，为在现实环境中使语言模型与多样化的人类偏好保持一致奠定了坚实基础。

# References

[1] Wei Lu, Ruochn Zhou, Yiyun Deng, Yuzhen Huang, Junteng Liu, Yuntian Deng, Yizhe Zhang, and Junxian He. Learn to reason efficiently with adaptive length-based reward shaping. arXiv preprint arXiv:2505.15612, 2025.   
[2] Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changju Jiang, Cheng Chen, Cheng Li, Chenjun Xiao, Chenzhuang Du, Chonghua Liao, et al. Kimi k1. 5: Scaling reinforcement learning with lms. arXiv preprint arXiv:2501.12599, 2025.   
[3] Pranjal Aggarwal and Sean Welleck. L1: Controlling how long a reasoning model thinks with reinforcement learning. arXiv preprint arXiv:2503.04697, 2025.   
[4] Tong Mu, Alec Helyar, Johannes Heidecke, Joshua Achiam, Andrea Vallone, Ian Kivlichan, Molly Lin, Alex Beutel, John Schulman, and Lilian Weng. Rule based rewards for language model safety. Advances in Neural Information Processing Systems, 37:108877108901, 2024.   
[5] Yi Chen, Yuying Ge, Rui Wang, Yixiao Ge, JunhaoCheng, Ying Shan, and Xihui Liu. Grpo-care: Consistencyaware reinforcement learning for multimodal reasoning, 2025.   
[6] Aixin Liu, Aoxue Mi, Bangai Lin, Bing Xue, Binun Wang, Binheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, et al. Deepseek-v3. 2: Pushing the frontier of open large language models. arXiv preprint arXiv:2512.02556, 2025.   
[7] Tao Zhang, Ziqian Zeng, YuxiangXiao YuxiangXiao, Huiping Zhuang, Cen Chen, James R Foulds, and Shimei Pan. Genderalign: An alignment dataset for mitigating gender bias in large language models. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1129311311, 2025.   
[8] Day Guo, Dejan Yng, Howei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wan Xio Bi, e alDeepseek-r: Incentivizig reasoning capability in lls vi reinorcemet learning.rXiv preprint arXiv:2501.12948, 2025.   
[9] Qiying u, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiochen Zuo, Yu Yue, Winan Dai, Tiantin Fan, Gong Liu, Lingjun Liu, et al. Dapo: An open-source llm reinforcement learning system at scale. arXiv preprint arXiv:2503.14476, 2025.   
[10] Jian Hu, Jason Klein Liu, Haoian Xu, and Wei Shen. Reinrce++:An eent rh algorithm with robusness to both prompt and reward models. arXiv preprint arXiv:2501.03262, 2025.   
[] John Schulman, Flp Wolski PrafullaDharial, AlecRadford, and Oleg Klimov. roxial policy ptitin algorithms. arXiv preprint arXiv:1707.06347, 2017.   
[12] Cheng Qian, Emre Can Acikgoz, Qi He, Hongru Wang, Xiusi Chen, Dilek Hakkani-Tür, Gokhan Tur, and Heng Ji. Toolrl: Reward is all tool learning needs. arXiv preprint arXiv:2504.13958, 2025.   
[13] Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding r1-zero-like training: A critical perspective. arXiv preprint arXiv:2503.20783, 2025.   
[14] Shih-Yang Liu, Xin Dong, Ximing Lu, Shizhe Diao, Mingje Liu, Min-Hung Chen, Honu Yin, Yu-Chian Frank Wang, Kwang-Tin Cheng, Yejn Choi, et al. Dler:Doing lengh penalty right-incentiizing more intelgence pr token via reinforcement learning. arXiv preprint arXiv:2510.15110, 2025.   
[15] Weiwen Lu, Xu Huang, Xingshan Zeng, Xinlong Hao, Shuai Yu, Dexun Li, Shuai Wang, Weinan Gan, Zhenying L, Yuanqing Yu, et al. Toolace: Winning the points of llm function calling.arXiv prerint arXiv:2409.00920, 2024.   
[16] Qiqiang Lin, Muning Wen, QiuyingPeng, Guanyu Nie, Junwei Liao, Jun Wang, Xiaoyun Mo, Jiamu Zhou, Cheng Cheg, Yin Zhao, et al. Hammer: Robust function-calling or on-device language models via function masking. arXiv preprint arXiv:2410.04587, 2024.   
[17] Jianguo Zhang, Tian Lan, Ming Zhu, Zuxin Lu, Thai Quoc Hoang, Shirley Kokane, Weiran Yao, Juntao Tan, Akshara rabhakar, Haolin Chen, e alxlam: family o large action models to empower ai agent systems. In Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 1158311597, 2025.   
[18] Qwen, :, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jan Yang, Janhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, and Zihan Qiu. Qwen2.5 technical report, 2025.   
[19] Guanming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridfow: A flexible and efficient rlhf framework. arXiv preprint arXiv: 2409.19256, 2024.   
[isat HoFanCharhe-J  is urh onSian Joseh . Th berkenci ceebrFrools entivluatinlrnguemos. In Forty-second International Conference on Machine Learning.   
[21] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.   
[22] Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Tang, Manan Roongta, Colin Cai, Jeffry Luo, Tianjun Zhang, Erran Li, Raluca Ada Popa, and Ion Stoica. Deepscaler: Surpassing o1-preview with a 1.5b model by scaling rl.https://pretty-radio-b75.notion.site/DeepScaleR-Surpassing-01-Preview-with-a-1- 5B-Model-by-Scaling-RL-19681902c1468005bed8ca303013a4e2, 2025. Notion Blog.   
[23] MAA. American invitational mathematics examination - aime. In American Invitational Mathematics Examination - AIME 2024, 2024.   
[24] MAA. American invitational mathematics examination - amc. In American Invitational Mathematics Examination - AMC, 2024.   
[25] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. arXiv preprint arXiv:2103.03874, 2021.   
[26] Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slon, Cem Anil, Imanol Schlag, Theo Gutman-Solo,t al Solving quantitativereasoning problems with language models. Advances in neural information processing systems, 35:38433857, 2022.   
[27] Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, Zhen Leng Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie Hung, Yuxiang Zhang, et al. Olympiadbench: A challenging benchmark for promoting agi with olympiad-level bilingual multimodal scientific problems. arXiv preprint arXiv:2402.14008, 2024.   
[28] Ganqu Cui, Lifan Yuan, Zefan Wang, Hanbin Wang, Yuchen Zhang, Jiacheng Chen, Wendi Li, Bingxiang He, Yuchen Fan, Tianyu Yu, et al. Process reinorcement through implicit rewards. arXiv preprint arXiv:2502.01456, 2025.   
[29] Dan Hendrycks, Steven Basart, Saurav Kadavath, Mantas Mazeika, Akul Arora, Ethan Guo, Colln Burns, Samir Puranik, Horace He, Dawn Song, et al. Measuring coding challenge competence with apps. arXiv preprint arXiv:2105.09938, 2021.   
[30] Yujia Li, David Choi, Junyoung Chung, Nate Kushman, Julian Schrittwieser, Rémi Leblond, Tom Eccles, James Keeling, Felix Gimeno, Agustin Dal Lago, et al. Competition-level code generation with alphacode. Science, 378(6624):10921097, 2022.   
[31] Rongao Li, Jie Fu, Bo-Wen Zhang, Tao Huang, Zhihong Sun, Chen Lyu, Guang Liu, Zhi Jin, and Ge Li. Taco: Topics in algorithmic code generation dataset. arXiv preprint arXiv:2312.14852, 2023.   
[32] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Jun-Mei Song, Mingchuan Zhang, Y. K. Li, Yu Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. ArXiv, abs/2402.03300, 2024.   
[33] Chuje Zheng, Shixun Liu, Mingze Li, Xiong-Hui Chen, BowenYu, Chang Gao, Kai Dang, Yuqig Lu, Rui Men, An Yang, Jingren Zhou, and Junyang Lin. Group sequence policy optimization. ArXiv, abs/2507.18071, 2025.   
[34] Qiyin Yu, Zheng Zhang, Ruoei Zhu, Yufen Yuan, Xiochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, Lingun Lu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jaze Chen, Jiangje Chen, Chengyi Wang, Honglin Yu, Weinan Dai, Yuxuan Song, Xiang Wei, Haodong Zhou, Jingjing Liu, Wei Ma, Ya-Qin Zhang, Lin Yan, Mu Qiao, Yong-Xu Wu, and Mingxuan Wang. Dapo: An open-source llm reinforcement learning system at scale. ArXiv, abs/2503.14476, 2025.   
[35] Vaishnavi Shrivastava, Ahmed Awadallah, Vidhisha Balachandran, Shivam Garg, Harkirat Singh Behl, and Dimitris Papailiopoulos. Sample more to think less: Group filtered policy optimization for concise reasoning. ArXiv, abs/2508.09726, 2025.   
[36] Shih-Yang Liu, Xin Dong, Ximig Lu, Shize Diao, Minje Liu, Min-Hung Chen, Honu Yin, Yu-ChiaFrank Wang, Kwang-Ting Cheng, Yejin Choi, Jan Kautz, and Pavlo Molchanov. Dler: Doing length penalty right - incentivizing more intelligence per token via reinforcement learning. ArXiv, abs/2510.15110, 2025.   
[37] Josef Dai, Xuehai Pan, Ruiyang Sun, Jiaming Ji, Xinbo Xu, Mickel Liu, Yizhou Wang, and Yaodong Yang. Safe rlhf: Safe reinforcement learning from human feedback. ArXiv, abs/2310.12773, 2023.   
[38] Joel Jang, Sugoe Kim, Bil Yuchen Lin, Yizhong Wang, Jack Hessel Luke S. Zettleye, Han Hajhzi, Yejn Choi, and PrithvirajAmmanabrolu. Personalized soups: Personalized large language model alignment via post-hoc parameter merging. ArXiv, abs/2310.11564, 2023.   
[39] Yuhang Lai, Syan Wang, Shujn Liu, Xuanjg Huang, and Zhongyu Wei.Alar:Algn language moels via hierarchical rewards modeling. In Annual Meeting of the Association for Computational Linguistics, 2024.   
[40] DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bing-Li Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenhao Xu, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Erhang Li, Fangqi Zhou, Fangyun Lin, Fucong Dai, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoran Wei, Haowei Zhang, Hao sheng Luo, Haozhe Ji, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Huixian Qu, Hui Zeng, Jialiang Huang, Jiashi Li, Jiaxin Xu, Jiewen Hu, JingChang Chen, Jingting Xiang, Jingyang Yuan, Jing Cheng, Jinhua Zhu, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Jun-Mei Song, Kai Dong, Kaige Gao, Kang Guan, Kexin Huang, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Liang Zhao, Liangsheng Yin, Lihua Guo, Ling-Li Luo, Linwang Ma, Litong Wang, Liyue Zhang, M. S. Di, M. Y. Xu, Mingchuan Zhang, Minghua Zhang, Min Tang, Mingxu Zhou, P. Huang, Peixin Cong, Peiyi Wang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shueg Zhou, Shutig Pan, Songyag Zhou, Tao Ni, Tao Yun, Tian Pei, Tian Ye, Tianyuan Yue, Waning Zeng, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjun Gao, Wentao Zhang, Xi Gao, Xiangwen Wang, Xiaoling Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyuan Li, Xu Chen, Xuecheng Su, Xuehai Pan, Xuheng Lin, Xuwei Fu, Y. Q. Wang, Yang Zhang, Yanhong Xu, Yanru Ma, Yao Li, Yao Zhao, Yaofeng Sun, Yaoui Wang, Yi Qian, Yingpu Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yi Xiong, Ying He, Ying Zhou, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuduan Wang, Yue Gong, Yuhan Wu Yuheng Zou, Yukun Li, Yunfan Xiong, Yu-Wei Luo, Yu mei You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehua Zhao, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhen guo Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhiyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zi-Rui Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Zizheng Pan, Zongqing Yao, Bei Feng, Hui Li, J. L. Cai, Jiaqi Ni, Lei Xu, Meng Li, Ning Tian, R. J.Chen, Ruiqi Jin, S. S. Li, Shua Zou, Tianyu Sun, X. Q. Li, Xiangyu Jin, Xiaojin Shen, Xiaosha Chen, Xinnan Song, Xinyi Zhou, Y. X. Zhu, Yanping Huang, Yao Li, Yi Zheng, Yuchen Zhu, Yunxiang Ma, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, Dong-Li Ji, Jian Liang, Jianzhong Guo, Jin Chen, Leyi Xia, Miaojun Wang, Mingming Li, Peng Zhang, Ruyi Chen, Shangmian Sun, Shao-Kang Wu, Shengfeng Ye, T.Wang, W. L. Xiao, Wei An, Xianzu Wang, Xiaowen Sun, Xiaoxiang Wang, Ying Tang, Yukun Zha, Ze-Na Zhang, Zhenghua Ju, Zhen Zhang, and Zihua Qu. Deepseek-v3.2: Pushing the frontier of open large language models. 2025.   
[41] Haotian Luo, Li Shen, Haiying He, Yibo Wang, Shiwei Lu, Wei Li, Naiqiang Tan, Xiaochun Cao, and Dacheng Tao. O1-pruner: Length-harmonizing fine-tuning for o1-like reasoning pruning. ArXiv, abs/2501.12570, 2025.   
[42] Daman Arora and Andrea Zanette. Training language models to reason effcently. ArXiv, abs/2502.04463, 2025.   
[43] Jingyang Yi and Jiazheng Wang. Shorterbetter: Guiding reasoning models to find optimal inference lengh fr efficient reasoning. ArXiv, abs/2504.21370, 2025.   
[44] Pranjal Aggarwal and Sean Welleck. L1: Controlling how long a reasoning model thinks with reinforcment learning. ArXiv, abs/2503.04697, 2025.   
[5 JinyanSu nd ClaireCardieThinkig st and riht: Balanc accracy and reasonig lengh with adaptive rewards. ArXiv, abs/2505.18298, 2025.

# A. Training stability issue of GDPO without batch-wise advantage normalization

![](images/8.jpg)  
Figure 8 | Training stability of GDPO with and without batch-wise advantage normalization. Runs without normalization occasionally fail to converge.

# B. ToolRL Training Prompt Format

System Prompt for ToolRL Training

You are a helpful dialogue assistant capable of leveraging tool calls to solve user tasks and provide structured chat responses.

# Available Tools

In your response, you can use the following tools: { { Tool List } }

Steps for Each Turn

1. Think: Recall relevant context and analyze the current user goal.   
2. Decide on Tool Usage: If a tool is needed, specify the tool and its parameters.   
3. Respond Appropriately: If a response is needed, generate one while maintaining consistency across user queries.

# Output Format

<think> Your thoughts and reasoning </think>   
<tool_call> {"name": Tool name", "parameters": {"Parameter name": "Parameter content", “ ". … ….": 66 ...}}   
{"name": "", "parameters": {"…" " “ •.• ." " .. ."}   
</tool_call>   
<response>AI's final response </response>

# Important Notes

1. You must always include the <think> field to outline your reasoning. Provide at least one of <tool_call> or <response>. Decide whether to use <tool_call> (possibly multiple times), <response>, or both. 2.You can invoke multiple tool calls simultaneously in the <tool_cal> fields. Each tool call should be a JSON object with a "name" field and a "parameters" field containing a dictionary of parameters. If no parameters are needed, leave the "parameters" field an empty dictionary. 3. Refer to the previous dialogue records in the history, including the user's queries, previous <tool_call>, <response>, and any tool feedback noted as <obs> (if exists).

# User Prompt for ToolRL Training

# Dialogue History

<user> { { Initial User Input } } </user>

<think> Round 1 Model Thought </think> { { Round 1 model output <tool_ call> or <response> } } <obs> Round 1 Observation </obs>

<user> { { User Input } } </user>

… …

# C. Tool Calling Reward Functions

Format Reward. The format reward $\mathcal { R } _ { \mathrm { f o r m a t } } \in \{ 0 , 1 \}$ checks whether the model output satisfies the required structure and contains all necessary fields in the correct order:

$$
\mathcal { R } _ { \mathrm { f o r m a t } } = \left\{ \begin{array} { l l } { 1 , } & { \mathrm { i f ~ a l l ~ r e q u i r e d ~ f i e l d s ~ a p p e a r ~ a n d ~ a r e ~ i n ~ t h e ~ c o r r e c t ~ o r d e r } , } \\ { 0 , } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$

Correctness Reward. The correctness reward $\mathcal { R } _ { \mathrm { c o r r e c t } } \in [ - 3 , 3 ]$ evaluates the predicted tool calls $P =$ $\{ P _ { 1 } , \ldots , P _ { m } \}$ against the ground-truth calls $G = \{ G _ { 1 } , \ldots , G _ { n } \}$ . It consists of three components:

Tool Name Matching:

$$
r _ { \mathrm { n a m e } } = { \frac { \left| N _ { G } \cap N _ { P } \right| } { \left| N _ { G } \cup N _ { P } \right| } } \in [ 0 , 1 ] ,
$$

where $N _ { G }$ and $N _ { P }$ are the sets of tool names from ground-truth and predicted calls, respectively.

Parameter Name Matching:

$$
r _ { \mathrm { p a r a m } } = \sum _ { G _ { j } \in G } \frac { | \mathrm { k e y s } ( G _ { j } ) \cap \mathrm { k e y s } ( P _ { j } ) | } { | \mathrm { k e y s } ( G _ { j } ) \cup \mathrm { k e y s } ( P _ { j } ) | } \in [ 0 , | G | ] ,
$$

where $\mathrm { k e y s } ( G _ { j } )$ and $\mathrm { k e y s } ( P _ { j } )$ are the parameter names of the ground-truth and predicted calls.

Parameter Content Matching:

$$
r _ { \mathrm { v a l u e } } = \sum _ { G _ { j } \in G } \sum _ { k \in \mathrm { k e y s } ( G _ { j } ) } \mathbf { 1 } [ P _ { G } [ k ] = P _ { P } [ k ] ] \in \left[ 0 , \sum _ { G _ { j } \in G } | \mathrm { k e y s } ( G _ { j } ) | \right] ,
$$

where $P _ { G } [ k ]$ and $P _ { P } [ k ]$ are the parameter values for the ground-truth and predicted calls.

Total Match Score:

where

$$
\begin{array} { r l } { { } } & { { r _ { \mathrm { m a t c h } } } = { r _ { \mathrm { n a m e } } } + { r _ { \mathrm { p a r a m } } } + { r _ { \mathrm { v a l u e } } } \in [ 0 , S _ { \mathrm { m a x } } ] , } \\ { \ } & { { } } \\ { \displaystyle \ S _ { \mathrm { m a x } } = 1 + | G | + \sum _ { G _ { j } \in G } | \mathrm { k e y s } ( G _ { j } ) | . } \end{array}
$$

The final correctness reward is computed by finding the optimal matching between $P$ and $G$ to maximize the total match score:

$$
\mathcal { R } _ { \mathrm { c o r r e c t } } = 6 \cdot \frac { R _ { \mathrm { m a x } } } { S _ { \mathrm { m a x } } } - 3 \in [ - 3 , 3 ] .
$$

where $R _ { \mathrm { m a x } }$ denotes the total match score from the optimal matching.

# D. ToolRL Hyperparameters Setting

Table 6 | GDPO verl training configuration. All hyperparameter settings are kept identical to those used in ToolRL[12].   

<table><tr><td>Parameter</td><td>Value</td></tr><tr><td>trainer.total_epochs</td><td>15</td></tr><tr><td>data.train_batch_size</td><td>512</td></tr><tr><td>actor_rollout_ref.actor.ppo_mini_batch_size</td><td>128</td></tr><tr><td>data.max_prompt_length</td><td>2048</td></tr><tr><td>actor_rollout_ref.actor.optim.lr</td><td>1.00E-06</td></tr><tr><td>actor_rollout_ref.rollout.n</td><td>4</td></tr><tr><td>algorithm.kl_ctrl.kl_coef</td><td>0.001</td></tr></table>

# E. Math/Coding Reasoning Hyperparameters Setting

Table 7 | GDPO verl training configuration   

<table><tr><td>Parameter</td><td>Value</td></tr><tr><td>data.train_batch_size</td><td>512</td></tr><tr><td>actor_rollout_ref.actor.ppo_mini_batch_size</td><td>64</td></tr><tr><td>actor_rollout_ref.actor.ppo_epochs</td><td>1</td></tr><tr><td>data.max_prompt_length</td><td>1024</td></tr><tr><td>actor_rollout_ref.actor.optim.lr</td><td>1.00E-06</td></tr><tr><td>actor_rollout__ref.rollout.temperature</td><td>1</td></tr><tr><td>actor_rollout_ref.rollout.n</td><td>16</td></tr><tr><td>actor_rollout_ref.actor.clip_ratio_low</td><td>0.2</td></tr><tr><td>actor_rollout_ref.actor.clip_ratio_high</td><td>0.28</td></tr><tr><td>algorithm.filter_groups.enable</td><td>TRUE</td></tr><tr><td>algorithm.filter_groups.metric</td><td>seq_reward</td></tr><tr><td>actor_rollout_ref.actor.kl_loss_coef</td><td>0.0005</td></tr><tr><td>actor_rollout_ref.actor.kl_loss_type</td><td>mse</td></tr></table>

# F. Training curves of GRPO and GDPO when training DeepSeek-R1-7B and Qwen3-4B-Instruct with $\mathcal { R } _ { \mathrm { l e n g t h } }$ and $\mathcal { R }$ correct on math reasoning data.

![](images/9.jpg)  
Figure 9 | Training behavior of GRPO and GDPO when optimizing DeepSeek-R1-7B across correctness reward, length reward, and maximum batch response length on math reasoning data. We can see that GDPO maintains improving correctness and better adherence to length constraints over GRPO.

![](images/10.jpg)  
Figure 10 | Training behavior of GRPO and GDPO when optimizing Qwen3-4B-Instruct across correctness reward, length reward, and maximum batch response length on math reasoning data. We can seethat GDPO maintains improving correctness and better adherence to length constraints over GRPO.

# G. Comparison of GRPO/GDPO finetuned DeepSeek-R1-7B models under varying length reward weights $\{ 1 . 0 , 0 . 7 5 , 0 . 5 , 0 . 2 5 \}$ with and without the conditioned length reward $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ on math reasoning tasks

Table 8 | Comparison of GRPO/GDPO finetuned DeepSeek-R1-7B models under varying length reward weights $\{ 1 . 0 , 0 . 7 5 , 0 . 5 , 0 . 2 5 \}$ with the normal length reward $\mathcal { R } _ { \mathrm { l e n g t h } }$ on math reasoning tasks

Table 9 | Comparison of GRPO/GDPO finetuned DeepSeek-R1-7B models under varying length reward weights $\{ 1 . 0 , 0 . 7 5 , 0 . 5 , 0 . 2 5 \}$ with the conditioned length reward $\tilde { \mathcal { R } } _ { \mathrm { l e n g t h } }$ on math reasoning tasks   

<table><tr><td></td><td>Length Reward Weight</td><td>MATH ↑</td><td>Exceed ↓</td><td>AIME ↑</td><td>Exceed ↓</td><td>Amc ↑</td><td>Exceed ↓</td><td>Minerva ↑</td><td>Exceed ↓</td><td>Olympiad ↑</td><td>Exceed ↓</td><td>Avg Acc ↑</td><td>Avg Exceed ↓</td></tr><tr><td>DeepSeek-R1-7B</td><td>-</td><td>93.6%</td><td>26.0%</td><td>55.4%</td><td>85.6%</td><td>82.9%</td><td>57.2%</td><td>49.8%</td><td>41.8%</td><td>58.2%</td><td>60.6%</td><td>68.0%</td><td>54.2%</td></tr><tr><td rowspan="4">GRPO-Rlength</td><td>0.25</td><td>94.0%</td><td>0.5%</td><td>53.3%</td><td>4.9%</td><td>83.8%</td><td>0.6%</td><td>53.2%</td><td>1.9%</td><td>59.8%</td><td>2.4%</td><td>68.8%</td><td>2.1%</td></tr><tr><td>0.5</td><td>94.2%</td><td>0.%</td><td>52.1%</td><td>2.3%</td><td>83.2%</td><td>0..8%</td><td>53.9%</td><td>0.2%</td><td>60.2%</td><td>0.8%</td><td>68.7%</td><td>0.9%</td></tr><tr><td>0.75</td><td>93.5%</td><td>0.3%</td><td>51.2%</td><td>2.5%</td><td>83.0%</td><td>0.5%</td><td>53.4%</td><td>0.1%</td><td>58.2%</td><td>1.5%</td><td>67.8%</td><td>1.0% 0.9%</td></tr><tr><td>1.0</td><td>94.1%</td><td>0.5%</td><td>500.2%</td><td>2.1%</td><td>83.8%</td><td>00.6%</td><td>53.2%</td><td>0.2%</td><td>60.2%</td><td>1.1%</td><td>68.3%</td><td></td></tr><tr><td rowspan="4">GDPO-Rlength</td><td>0.25</td><td>94.2%</td><td>0.5%</td><td>54.7%</td><td>3.9%</td><td>84.5%</td><td>1.4%</td><td>54.1%</td><td>1.1%</td><td>59.1%</td><td>1.3%</td><td>69.3%</td><td>1.6%</td></tr><tr><td>0.5</td><td>93.2%</td><td>0.2%</td><td>53.8%</td><td>00.8%</td><td>84.1%</td><td>0.%</td><td>53.3%</td><td>0.2%</td><td>58.5%</td><td>1.1%</td><td>68.6%</td><td>0.5%</td></tr><tr><td>0.75</td><td>936%</td><td>0..2%</td><td>54.4%</td><td>1.5%</td><td>83.4%</td><td>0..2%</td><td>53.4%</td><td>0.3%</td><td>58.8%</td><td>0.6%</td><td>688.7%</td><td>0.5%</td></tr><tr><td>1.0</td><td>93.9%</td><td>0.1%</td><td>53.1%</td><td>0.2%</td><td>84.0%</td><td>0.3%</td><td>53.8%</td><td>0.1%</td><td>59.3%</td><td>0.4%</td><td>68.8%</td><td>0.2%</td></tr></table>

<table><tr><td></td><td>Length Reward Weight</td><td>MATH ↑</td><td>Exceed ↓</td><td>AIME ↑</td><td>Exceed ↓</td><td>Amc ↑</td><td>Exceed ↓</td><td>Minerva ↑</td><td>Exceed ↓</td><td>Olympiad ↑</td><td></td><td>Exceed ↓ | Avg Acc ↑</td><td>Avg Exceed ↓</td></tr><tr><td rowspan="2">DeepSeek-R1-7B</td><td>-</td><td>93.6%</td><td>26.0%</td><td>55.4%</td><td>85.6%</td><td>82.9%</td><td>57.2%</td><td>49.8%</td><td>41.8%</td><td>58.2%</td><td>60.6%</td><td>68.0%</td><td>54.2%</td></tr><tr><td>0.25</td><td>94.4%</td><td>6.4%</td><td>56.8%</td><td>51.2%</td><td>85.8%</td><td>18.2%</td><td>54.5%</td><td>6.5%</td><td>61.2%</td><td>18.8%</td><td>70.6%</td><td>20.2%</td></tr><tr><td rowspan="4">GRPO-¯Rlength</td><td>0.5</td><td>94.2%</td><td>4.0%</td><td>56.5%</td><td>43.8%</td><td>85.9%</td><td>13.6%</td><td>54.8%</td><td>7.1%</td><td>60.6%</td><td>17.2%</td><td>70.4%</td><td>17.1%</td></tr><tr><td>0.75</td><td>94.1%</td><td>3.4%</td><td>55.5%</td><td>388.3%</td><td>85.2%</td><td>111.2%</td><td>54.3%</td><td>5.7%</td><td>60.8%</td><td>14.3%</td><td>70.0%</td><td>14.6%</td></tr><tr><td>1.0</td><td>93.2%</td><td>2.7%</td><td>53.3%</td><td>29.2%</td><td>822.9%</td><td>8.6%</td><td>53.2%</td><td>2.5%</td><td>59.1%</td><td>10.3%</td><td>68.3%</td><td>10.7%</td></tr><tr><td>0.25</td><td>94.9%</td><td>5.1%</td><td>57.7%</td><td>32.8%</td><td>86.2%</td><td>11.2%</td><td>54.9%</td><td>5.1%</td><td>62.1%</td><td>14.6%</td><td>71.2%</td><td>13.8%</td></tr><tr><td rowspan="3">GDPO-Rlength</td><td>0.5</td><td>94.5%</td><td>3.1%</td><td>57.7%</td><td>32.1%</td><td>85.8%</td><td>9.3%</td><td>54.1%</td><td>3.9%</td><td>61.6%</td><td>13.3%</td><td>70.8%</td><td>12.3%</td></tr><tr><td>0.75</td><td>94.6%</td><td>2.8%</td><td>56.0%</td><td>31.9%</td><td>86.9%</td><td>10.3%</td><td>53.0%</td><td>2.6%</td><td>61.3%</td><td>12.8%</td><td>70.4%</td><td>12.1%</td></tr><tr><td>1.0</td><td>93.9%</td><td>1.4%</td><td>57.7%</td><td>12.3%</td><td>85.9%</td><td>3.8%</td><td>53.4%</td><td>1.0%</td><td>60.8%</td><td>6.2%</td><td>70.4%</td><td>4.9%</td></tr></table>