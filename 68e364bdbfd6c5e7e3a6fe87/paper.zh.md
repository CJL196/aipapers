# DAPO：一个可大规模应用的开源大型语言模型（LLM）强化学习系统

1ByteDance：Insiu 或 Al Idusty Research（AI）团队；  
香港大学：Unity 3开发团队；  
清华大学：SIA-Lab、清华大学人工智能研究院（AIR）以及字节跳动旗下的“ByteDance Seed”项目。

完整的作者名单请参见“Contributions”部分。

# 摘要

推理能力的提升为大型语言模型（LLMs）带来了前所未有的推理能力，其中强化学习（RL）是实现复杂推理的核心技术。然而，目前最先进的大型语言模型在推理方面的关键技术细节仍然被保密（例如在 OpenAI 的 o1 博文中以及 DeepSeek R1 的技术报告中），因此学术界仍难以重现他们的强化学习训练结果。我们提出了“解耦片段采样与动态策略优化”（Decoupled Clip and Dynamic Sampling Policy Optimization, DAPo）算法，并开源了一个基于 Qwen2.5-32B 基模型的先进大规模强化学习系统；该系统在 AIME 2024 比赛中的得分达到了 50 分。与以往那些隐瞒训练细节的研究不同，我们详细展示了该算法的四个关键组成部分，这些部分是确保大规模语言模型强化学习成功的关键。此外，我们还开源了我们的训练代码（该代码是基于 verl 框架开发的），同时附带了一个精心策划和处理过的数据集。这些开源组件的存在提高了研究的可重复性，并为未来的大型语言模型强化学习研究提供了有力支持。

日期：2025年3月17日

联系人：zhouhao@air.tsinghua.edu.cn, wangmingxuan.89@bytedance.com  
项目页面：https://dapo-sia.github.io/

![](images/1.jpg)  
Figure 1 AIME 2024 scores of DAPO on the Qwen2.5-32B base model, outperforming the previous SoTA DeepSeekR1-Zero-Qwen-32B using $5 0 \%$ training steps. The x-axis represents the gradient update steps.

# 1 引言

在测试阶段采用的扩展技术（例如 OpenAI 的 o1 [1] 和 DeepSeek 的 R1 [2]）为大型语言模型（Large Language Models, LLMs） [37] 带来了革命性的范式变革。这些扩展技术使得模型能够在思维过程中进行更长时间的逻辑推理，从而展现出更为复杂的推理能力；因此，在像 AIME 和 Codeforces 这类竞争性数学与编程任务中，这些模型表现得更为出色。

推动这一革命的核心技术是大规模强化学习（Reinforcement Learning，简称RL），它能够引发诸如自我验证和迭代优化等复杂的高级推理行为。然而，关于可扩展强化学习训练的具体算法及其实现方式仍然是一个未解之谜，这些信息并未在现有的相关技术报告中被公开[1, 2, 811]。在本文中，我们指出了大规模强化学习训练过程中存在的主要障碍，并开源了一个真正可扩展的强化学习系统。该系统包括了完全公开源代码的算法、训练程序以及数据集，从而为业界提供了基于强化学习的解决方案，并实现了与行业标准相当的学习成果。

我们在 Qwen2.5-32B [12] 模型上进行了实验，该模型被用作强化学习（RL）的预训练模型。在我们的首次 GRPO（Genetic Reinforcement Programming）实验中，我们在 AIME 竞赛中仅获得了 30 分的分数——这一表现明显低于 DeepSeek 的 RL 算法（47 分）。深入分析后发现，传统的 GRPO 方法存在一些关键问题，例如熵崩塌、奖励噪声以及训练过程的不稳定性。学术界普遍面临类似的技术挑战，即在尝试重现 DeepSeek 的实验结果时遇到了困难 [13–19]；这表明 R1（第一篇相关研究论文）中可能遗漏了一些重要的训练细节，而这些细节对于开发出可大规模应用且具有可重复性的强化学习系统来说是非常关键的。

为缩小这一差距，我们发布了一个开源的、基于 state-of-the-art 技术的大规模 Large Language Model (LLM) 强化学习 (RL) 系统。该系统使用 Qwen2.5-32B 模型在 AIME 2024 测试中取得了 50 分的成绩，显著优于 DeepSeek-R1-Zero-Qwen-32B [2] 技术所取得的 47 分（使用 50% 的训练步骤来实现这一结果，如图 1 所示）。我们提出了“Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)”算法，并引入了 4 种关键技术，使强化学习能够在长计算时间 (long-CoT) 的 RL 环境中发挥出更好的性能。具体细节将在第 3 节中详细介绍。

1. Clip-Higher，促进系统的多样性，避免熵崩溃；

2. 动态采样，提升训练效率和稳定性；

3. 令牌级策略梯度损失，这在长链条思维（long-CoT）强化学习场景中至关重要；

4. 过长的奖励塑形，减少奖励噪声并稳定训练。

我们的实现基于 Verl [20] 的研究成果。通过公开我们最先进的强化学习（RL）系统（包括训练代码和数据），我们希望能够为大规模的 LLM（Large Language Models）强化学习研究提供有价值的见解，从而惠及整个学术界和社区。

# 2 预备阶段

# 2.1 近端策略优化（Proximal Policy Optimization, PPO）

PPO[21]引入了一种用于策略优化的“裁剪替代目标”（clipped surrogate objective）。通过使用“裁剪”（clip）机制将策略更新限制在当前策略附近的范围内，PPO能够稳定训练过程并提高样本采集效率。具体来说，PPO通过最大化以下目标来更新策略：

$$
\begin{array} { r } { \ \gamma _ { 0 } ( \theta ) = \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \varrho _ { \le t } \sim \pi _ { \theta , \mathrm { d d } } ( \cdot | q ) } \left[ \operatorname* { m i n } \left( \frac { \pi _ { \theta } \big ( o _ { t } \big | q , o _ { < t } \big ) } { \pi _ { \theta _ { \mathrm { o l d } } } \big ( o _ { t } \big | q , o _ { < t } \big ) } \hat { A } _ { t } , \ \mathrm { c l i p } \left( \frac { \pi _ { \theta } \big ( o _ { t } \big | q , o _ { < t } \big ) } { \pi _ { \theta _ { \mathrm { o l d } } } \big ( o _ { t } \big | q , o _ { < t } \big ) } , 1 - \varepsilon , 1 + \varepsilon \right) \hat { A } _ { t } \right) \right] . } \end{array}
$$

其中 $(q, a)$ 是来自数据分布 $\mathcal{D}$ 的一个问题-答案对，$\varepsilon$ 是重要性采样比率的上限（即剪裁范围），${\hat{A}}_t$ 是时间步 $t$ 时的优势估计值。根据价值函数 $V$ 和奖励函数 $R$，${\hat{A}}_t$ 是使用广义优势估计（Generalized Advantage Estimation, GAE）[22] 算法计算得出的。

$$
\hat { A } _ { t } ^ { \mathrm { G A E } ( \gamma , \lambda ) } = \sum _ { l = 0 } ^ { \infty } ( \gamma \lambda ) ^ { l } \delta _ { t + l } ,
$$

where /hwєә/
adv. 在哪里
pron. 哪里
n. 地点
Definition: pron. & conj. Whether.
adv. At or in what place; hence, in what situation, position,
or circumstances; -- used interrogatively.
adv. At or in which place; at the place in which; hence, in the
case or instance in which; -- used relatively.
adv. To what or which place; hence, to what goal, result, or
issue; whither; -- used interrogatively and relatively; as, where are
you going?
conj. Whereas.
n. Place; situation.

$$
\delta _ { l } = R _ { l } + \gamma V ( s _ { l + 1 } ) - V ( s _ { l } ) , \quad 0 \leq \gamma , \lambda \leq 1 .
$$

![](images/2.jpg)  
FguThecrah E   n thenroy  theacormode erat poabilhe RL training process, both before and after applying Clip-Higher strategy.

# 2.2 组相对策略优化（Group Relative Policy Optimization，GRPO）

与 PPO 相比，GRPO 不再需要使用价值函数，而是通过组内相对比较的方式来评估个体之间的优势。对于任意一个问题-答案对 $(q, a)$，行为策略 $\pi_{\theta_{\mathrm{old}}}$ 会随机生成一组由 $G$ 个个体组成的回答集合 $\{o_i\}_{i=1}^{G}$。随后，会计算该个体在各个奖励 $\{R_i\}_{i=1}^{G}$ 上所获得的优势（即该个体相对于其他个体的表现）。

$$
\hat { A } _ { i , t } = \frac { r _ { i } - \mathrm { m e a n } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } { \mathrm { s t d } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } .
$$

类似于 PPO，GRPO 也采用了一种被“限制”（或“截断”）的目标函数，并加入了一个直接强加的 KL （Kullback-Leibler）惩罚项：

$$
\begin{array} { l } { \mathcal { I } _ { \mathrm { G R P O } } ( \theta ) = \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ \sigma _ { i } \} _ { i = 1 } ^ { G } \sim \pi ^ { _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } } \\ { \displaystyle \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { | \sigma _ { i } | } \sum _ { t = 1 } ^ { | \sigma _ { i } | } \left( \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \mathrm { c l i p } \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon , 1 + \varepsilon \Bigr ) \hat { A } _ { i , t } \right) - \beta D _ { \mathrm { K L } } ( \pi _ { \theta } | | \pi _ { \mathrm { r e f } } ) \right) \right] , } \end{array}
$$

where /hwєә/
adv. 在哪里
pron. 哪里
n. 地点
Definition: pron. & conj. Whether.
adv. At or in what place; hence, in what situation, position,
or circumstances; -- used interrogatively.
adv. At or in which place; at the place in which; hence, in the
case or instance in which; -- used relatively.
adv. To what or which place; hence, to what goal, result, or
issue; whither; -- used interrogatively and relatively; as, where are
you going?
conj. Whereas.
n. Place; situation.

$$
r _ { i , t } ( \theta ) = \frac { \pi _ { \theta } \big ( o _ { i , t } \mid q , o _ { i , < t } \big ) } { \pi _ { \theta _ { \mathrm { o l d } } } \big ( o _ { i , t } \mid q , o _ { i , < t } \big ) } .
$$

值得注意的是，GRPO是在样本级别上计算目标的。具体来说，GRPO会先计算每个生成序列中的平均损失值，再对这些不同样本的损失值进行平均处理。正如我们将在第3.3节中讨论的那样，这种处理方式可能会对算法的性能产生影响。

# 2.3 移除 KL 散度（KL Divergence）

KL惩罚项（KL penalty term）用于调节在线策略（online policy）与冻结的参考策略（frozen reference policy）之间的差异。在RLHF（Reinforcement Learning from Humans）场景中，强化学习的目标是使模型行为与初始模型的行为保持一致，同时避免模型行为与初始模型产生过大的偏差。然而，在训练长CoT（Long-Cotangent Space）推理模型时，模型分布可能会与初始模型产生显著差异；因此，这种约束措施变得没有必要了。因此，我们将在所提出的算法中删除KL惩罚项。

# 2.4 基于规则的奖励建模

奖励模型的使用通常会遇到“奖励作弊”（reward hacking）的问题[2429]。因此，我们直接采用可验证任务的最终准确率作为结果奖励，该奖励的计算规则如下：

$$
R ( \hat { y } , y ) = \left\{ \begin{array} { l l } { 1 , } & { \mathrm { i s \_ e q u i v a l e n t } ( \hat { y } , y ) } \\ { - 1 , } & { \mathrm { o t h e r w i s e } } \end{array} \right.
$$

其中 $y$ 表示真实答案（ground-truth answer），$\hat{y}$ 表示预测答案（predicted answer）。事实证明，这种方法是激活基础模型推理能力的有效手段；这一方法已在多个领域得到验证，例如自动化定理证明 [3033]、计算机编程 [3437] 以及数学竞赛 [2] 等。

# 3 DAPO

我们提出了“解耦剪辑与动态采样策略优化”（Decouple Clip and Dynamic Sampling Policy Optimization，简称 DAPO）算法。DAPO 会为每个问题 $q$ 及其对应的答案 $a$ 随机生成一组输出结果 $\{ o _{i} \}_{i = 1}^{G}$，并通过以下目标函数来优化策略：

$$
\begin{array} { r l } { \mathcal { I } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ \sigma _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | \sigma _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \infty _ { i } } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \exp \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] } \\ { \mathrm { s . t . } \ } & { 0 < \left| \{ o _ { i } \mid \mathsf { i } \mathsf { s } _ { - } \mathsf { e q u i v a l e n t } ( a , o _ { i } ) \} \right| < G , } \end{array}
$$

where /hwєә/
adv. 在哪里
pron. 哪里
n. 地点
Definition: pron. & conj. Whether.
adv. At or in what place; hence, in what situation, position,
or circumstances; -- used interrogatively.
adv. At or in which place; at the place in which; hence, in the
case or instance in which; -- used relatively.
adv. To what or which place; hence, to what goal, result, or
issue; whither; -- used interrogatively and relatively; as, where are
you going?
conj. Whereas.
n. Place; situation.

$$
r _ { i , t } ( \theta ) = \frac { \pi _ { \theta } ( o _ { i , t } \mid q , o _ { i , < t } ) } { \pi _ { \theta _ { \mathrm { o l d } } } ( o _ { i , t } \mid q , o _ { i , < t } ) } , \quad \hat { A } _ { i , t } = \frac { R _ { i } - \mathrm { m e a n } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } { \mathrm { s t d } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } .
$$

完整的代码可以在算法（Algorithm）部分找到。在本节中，我们将介绍使用 DAPO（数据自动编程工具）时的关键技术。

# 3.1 提高上限：让可能性不再受限制（即“上限不再被人为限制”）

在我们最初的实验中，使用朴素的PPO算法[21]或GRPO算法[38]时，我们观察到了“熵崩溃”现象：随着训练的进行，策略的熵值迅速减小（见图2b）。某些群体的样本响应几乎完全相同。这表明探索行为受到限制，策略在早期就呈现出了确定性特征（即行为模式是固定的），从而可能阻碍算法的扩展能力（即难以在更大型数据集上充分发挥算法的效果）。

我们提出了 Clip-Higher 策略来解决这个问题。在 Clipped Proximal Policy Optimization (PPO-Clip) [21] 中引入了“重要性采样比例阈值”的概念，以此来限制模型的“信任区域”（即模型相信某些选择为正确的范围），从而增强模型的学习效果。当某个“探索性动作”（即模型认为不太可能成功的行动）的概率被过严格地限制时，该动作就更难被模型采纳；而那些更有可能成功的“利用性动作”的概率则相对容易被模型采纳。

具体来说，当 $\varepsilon = 0.2$（大多数算法的默认值）且 $\hat{A}_{i, t} > 0$（系统试图增加概率）时，假设有两种行为的概率分别为 $\pi_{\theta_{\mathrm{old}}(o_i \mid q) = 0.01$ 和 $0.9$。这些行为所对应的概率上限分别为 $0.012$ 和 $1.08$（计算公式为 $\pi_{\theta_{\mathrm{old}} \cdot (1 + \epsilon)$）。这表明，那些具有较高概率（例如 $0.9$）的“探索性” tokens 并不会受到任何限制，它们的概率可以继续大幅增加（甚至达到 $0.99$）。相反，对于那些概率较低的“探索性” tokens 来说，要实现概率的显著提升则要困难得多。从实证数据来看，我们发现被限制在上限范围内的 tokens 的平均概率也较低：$\pi_{\theta}(o_i \mid q) < 0.2$（见图 3a）。这一发现支持了我们的直觉——即上限值确实限制了低概率“探索性” tokens 的概率增长空间，从而可能抑制了系统的探索行为。

![](images/3.jpg)  
Figure 3 The mean up-clipped probability as well as the ratio of prompts with accuracy=1.

遵循“Clip-Higher”策略，我们将较低的裁剪范围（$\varepsilon _ { \mathrm { l o w } }$）与较高的裁剪范围（$\mathrm { \bar { c } h i g h }$）分开处理，这一点在方程10中有明确说明。

$$
\begin{array} { r l } { \mathcal { I } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ \sigma _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | \sigma _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \lfloor \sigma _ { i } \rfloor } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \exp \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] } \\ { \mathrm { s . t . } } & { 0 < \left| \{ o _ { i } \mid \mathbf { i s } _ { - } \mathbf { e q u i v a l e n t } ( a , o _ { i } ) \} \right| < G . } \end{array}
$$

我们将 $\varepsilon_{high}$ 的值调高，以便为低概率事件的发生留下更多空间。如图 2 所示，这种调整有效地提升了策略的熵（即策略的复杂度或随机性），从而有助于生成更多样化的样本。而 $\varepsilon_{low}$ 保持不变，因为如果增加其值，这些低概率事件的概率将会被降至 0，进而导致采样空间的“坍塌”（即所有样本都变得高度相似）。

# 3.2 人越多越热闹：动态采样技术

现有的强化学习（RL）算法在遇到某些提示的准确度等于 $\{ o _ { i } \} _ { i = 1 } ^ { G }$ 时，会遇到“梯度下降”问题；这些提示所带来的“优势”其实为零。由于优势值为零，因此对应的策略梯度也会降为零，这不仅会降低梯度数值的大小，还会增加梯度信号的噪声敏感性（即导致梯度信号的不稳定），从而降低样本采集的效率。从实验数据来看（如图3b所示），准确度为1的提示数量持续增加；这意味着每批样本中有效（即能对模型训练产生实际影响）的提示数量在不断减少，进而导致梯度分布的方差增大，从而削弱了梯度信号在模型训练中的作用。

在方程11中，我们仅选择那些具有有效梯度的提示（prompt），同时确保每批提示的数量保持一致。每批样本的采样成本是动态变化的。在训练开始之前，我们会持续采样，直到该批样本全部由 accuracy 值介于 0 和 1 之间的样本组成。

$$
\begin{array} { r l } { \mathcal { I } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ o _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | o _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \infty _ { i } } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \exp \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] } \\ { \mathrm { s . t . } \ } & { 0 < \left| \{ o _ { i } \mid \mathrm { i s } _ { - } \mathrm { e q u i v a l e n t } ( a , o _ { i } ) \} \right| < G . } \end{array}
$$

![](images/4.jpg)  
(a) Entropy of actor model's generation probabilities.   
(b) Average length of actor model-generated responses   
FgrThe roy he robabil struio  hecomode as w s he hange resh.

需要注意的是，这种策略并不一定会降低训练效率。因为当强化学习（RL）系统是同步运行的且采样阶段没有采用流水线处理方式时，样本的生成时间通常会被生成长尾分布（即分布中尾部概率较大的样本）所占用。此外，如图6所示，我们发现使用动态采样方法时，实验的性能反而能够更快地达到预期目标。

# 3.3 杠杆平衡机制：基于代币级别的策略梯度损失（Rebalancing Mechanism: Token-Level Policy Gradient Loss）

原始的 GRPO 算法采用了样本级别的损失计算方法：首先对每个样本中的每个“token”（即数据单元）的损失进行平均处理，然后再将所有样本的损失汇总起来。在这种方法中，每个样本在最终的损失计算中被赋予相同的权重。然而，我们发现这种损失减少方法在涉及 Long-CoT（Long Context Training）的强化学习（RL）场景中会引入一些问题。

由于在损失计算中所有样本都被赋予相同的权重，因此那些包含更多令牌（即更长响应内容）的样本对总损失的贡献会相对较低。这可能导致两个负面后果：首先，对于高质量的长样本来说，这种机制会阻碍模型从中学习与推理相关的规律；其次，过长的样本往往包含低质量的文本内容（如无意义的杂乱信息或重复的词语）。因此，由于样本级别的损失计算无法有效惩罚这些不良现象，结果会导致模型的信息内容熵（ICR entropy）和响应长度变得异常（如图4a和图4b所示）。

我们在长序列 Contextual Transfer (long-CoT) 强化学习 (RL) 情景中引入了一种基于 Token 的策略梯度损失 (Token-level Policy Gradient Loss)，以解决上述问题（即模型中的异常行为或错误行为）。

$$
\begin{array} { r l } { \mathcal { T } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \left\{ \boldsymbol { o } _ { i } \right\} _ { i = 1 } ^ { G } \sim \pi _ { \boldsymbol { \theta } _ { \mathrm { o d d } } } ( \cdot | \boldsymbol { q } ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | \boldsymbol { o } _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \left. \boldsymbol { o } _ { i } \right. } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , ~ \mathrm { c l i p } \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] , } \\ { \mathrm { s . t . } } & { 0 < \left| \left\{ O _ { i } ~ \mid \mathbf { i s } _ { - } \mathbf { e q u i v a l e n t } ( a , o _ { i } ) \right\} \right| < G . } \end{array}
$$

在这种环境下，较长的序列对整体梯度更新的影响会比较短的序列更大。此外，从单个符号（token）的角度来看，无论某个特定的生成模式出现在多长的响应片段中，该模式都可能带来奖励的增加或减少；这种影响不会因为响应片段的长度而有所改变（即该模式总是以相同的方式被“激发”或“抑制”）。

# 3.4 捉迷藏：过长的奖励塑造过程（即奖励设计所需的时间或步骤过于漫长）

在强化学习（RL）的训练过程中，我们通常会为生成的样本设定一个最大长度；如果样本超过了这个长度，就会将其截断。我们发现，对于被截断的样本进行不当的奖励调整（即不合理地设定奖励函数）可能会导致奖励信号出现“噪声”，从而严重干扰训练的顺利进行。

![](images/5.jpg)  
FuTheay  theacor mod AMEanhe ry   probil, o be after applying Overlong Reward Shaping strategy.

默认情况下，我们会给被截断的样本分配一个负面的惩罚性奖励。这种做法可能会给训练过程带来干扰，因为一个论据的合理性仅仅因为其长度过长就被视为“不合理”并受到惩罚。这样的惩罚机制可能会导致模型对自身推理过程的正确性产生困惑。

为了研究这种“奖励噪声”（即奖励信号中的随机波动或错误）的影响，我们首先采用了一种称为“过长样本过滤”（Overlong Filtering）的策略，该策略可以掩盖被截断的样本所造成的数据丢失问题。我们发现，这种策略显著稳定了训练过程并提升了模型的性能，如图5所示。

输入初始策略模型 $\pi _{\theta}$、奖励模型 $R$、任务提示集 $\mathcal{D}$ 以及超参数 $\varepsilon_{1circ w}$, $\varepsilon_{\mathrm{high}}$。

1. 对于 $\mathrm{step} = 1, \ldots, \mathrm{M}$，执行以下操作：
   2. 从 $\mathcal{D}$ 中抽取一个批次 $\mathcal{D}_{b}$。
   3. 更新旧策略模型 $\pi_{\theta_{old}} \to \pi_{\theta}$。
   4. 对于 $\mathcal{D}_{b}$ 中的每个问题 $q$，根据旧策略模型 $\pi_{\theta_{old}}$ 生成 $G$ 个输出结果 $\{o_{i}\}_{i = 1}^{G}$。
   5. 通过运行奖励模型 $R$，为每个生成的输出结果 $o_{i}$ 计算对应的奖励 $r_{i}$。
   6. 过滤掉不符合要求的输出结果 $o_{i}$，并将剩余的结果添加到动态采样缓冲区中（参见动态采样公式（11））。
   7. 如果缓冲区大小 $n_{b} < N$，则继续执行步骤 2–6。
   8. 对于缓冲区中的每个输出结果 $o_{i}$，计算其第 $t$ 个字符对应的概率 $\hat{A}_{i, t}$（参见公式（9）。
   9. 重复步骤 1–8，进行 $\mu$ 次迭代。

10. 最后，通过最大化 DAPO 目标函数（参见公式（8）来更新策略模型 $\pi_{\theta}$，并输出更新后的策略模型 $\pi_{\theta}$。

此外，我们提出了“Soft Overlong Punishment”（公式13）这种基于长度的惩罚机制，旨在调整对截断后样本的奖励机制。具体来说，当响应长度超过预先设定的最大值时，系统会启动一个惩罚程序。在该惩罚区间内，响应越长，所受到的惩罚就越重。这种惩罚会叠加在基于规则的计算出的正确性奖励上，从而促使模型避免生成过长的响应。

$$
R _ { \mathrm { l e n g t h } } ( y ) = \left\{ \begin{array} { l l } { 0 , } & { | y | \leq L _ { \mathrm { m a x } } - L _ { \mathrm { c a c h e } } } \\ { \frac { \left( L _ { \mathrm { m a x } } - L _ { \mathrm { c a c h e } } \right) - | y | } { L _ { \mathrm { c a c h e } } } , } & { L _ { \mathrm { m a x } } - L _ { \mathrm { c a c h e } } < | y | \leq L _ { \mathrm { m a x } } } \\ { - 1 , } & { L _ { \mathrm { m a x } } < | y | } \end{array} \right.
$$

![](images/6.jpg)  
Figure 6 The training progress before and after applying dynamic sampling on a baseline setting.

# 3.5 数据集转换

我们的数据集通过网络爬取和人工标注的方式，从网络以及各类官方竞赛的官方网站中收集而来。数学题目的答案通常以多种形式出现（如表达式、公式或数字），这使得设计能够准确解析这些答案的规则变得非常困难。为了利用规则来提供准确的奖励信号，并尽量减少公式解析器可能引入的错误（这一思路受到了AIME项目的启发），我们选择将答案转换为整数形式，因为整数形式更容易被解析。例如，如果原始答案的形式是 $\frac{a + \sqrt{b}}{c}$，我们会指导大型语言模型（LLM）修改问题，使其变为 $a + b + c$。经过这样的处理和转换后，我们得到了DAPO-Math-17K数据集，该数据集包含17,000个问题，每个问题都对应一个整数形式的答案。

# 4 实验

# 4.1 培训详情

在这项工作中，我们特别关注用于评估我们算法的数学任务，这些数学任务可以很容易地应用于其他场景。我们采用了 verl 框架 [20] 来进行训练。作为基线算法，我们使用了朴素型 GRPO [38]，并通过群体奖励规范化（group reward normalization）来评估我们算法的优势。

对于超参数的优化，我们采用了 AdamW [39] 优化器，其学习率固定为 $1 \times 10^{-6}$，并在 20 个优化步骤中逐步增加学习率。在数据集的展开（rollout）过程中，每个提示对应的提示批次大小为 512，每个提示会随机生成 16 个响应。在训练过程中，每个优化步骤的批量大小也为 512，即每次优化会更新 16 次模型的参数。在“过长奖励 shaping”（Overlong Reward Shaping）机制中，我们将预期的最大响应长度设置为 16,384 个令牌，并额外分配 4,096 个令牌作为“软惩罚缓存”（soft惩罚机制）。因此，生成响应的最大令牌数量被设置为 20,480 个。至于“Clip-Higher”机制，我们将其剪裁参数 $\varepsilon_{\mathrm{low}}$ 设置为 0.2，$\varepsilon_{\mathrm{high}}$ 设置为 0.28，从而有效平衡了模型在探索（exploration）与利用（exploitation）之间的平衡。在 AIME（Automatic Image Generation Evaluation）评估中，我们会重复进行 32 次实验，并统计平均结果（avg@32）以确保结果的稳定性。评估过程中的推理超参数被设置为温度值（temperature）为 1.0、TopPP（TopPP）为 0.7。

# 4.2 主要结果

在 AIME 2024 上进行的实验表明，DAPO 已成功地将 Qwen-32B 基础模型训练成了一个强大的推理模型，其性能超过了 DeepSeek 使用 R1 方法对 Qwen2.5-32B 进行的实验结果。从图 1 可以看出，该模型在 AIME 2024 上的表现有了显著提升：准确率从接近 0% 提升到了 50%。值得注意的是，这种提升仅通过使用 DeepSeek-R1-Zero-Qwen-32B 所需训练步骤的一半就实现了。

我们在方法论中分析了每种训练技术的贡献，具体细节见表1。观察到的改进结果表明这些技术在强化学习（RL）训练中的有效性；每种技术都为 AIME 2024 的比赛结果提升了若干分（即提升了模型的准确度）。值得注意的是，在使用普通的 GRPO（Group Random Placement）算法设置下，仅通过从 Qwen2.5-32B 基础模型进行训练，模型的准确率最高只能达到 30%。

表1 DAPO应用的渐进技术主要结果

<table><tr><td>模型</td><td>AIME24avg@32</td></tr><tr><td>DeepSeek-R1-Zero-Qwen-32B</td><td>47</td></tr><tr><td>Naive GRPO</td><td>30</td></tr><tr><td>+ 过长过滤</td><td>36</td></tr><tr><td>+ 高级裁剪</td><td>38</td></tr><tr><td>+ 软性过长惩罚</td><td>41</td></tr><tr><td>+ 令牌级损失</td><td>42</td></tr><tr><td>+ 动态采样 (DAPO)</td><td>50</td></tr></table>

对于-token级别的损失（即针对每个token产生的损失），尽管它对模型的性能提升作用有限，但我们发现它能够增强训练过程的稳定性，并使模型的训练长度（即训练过程中产生的数据量）以更健康的方式（即更稳定、更可控的方式）逐渐增加。

在应用动态采样（Dynamic Sampling）方法时，虽然由于需要过滤掉梯度为零的数据，需要采样的数据量会增加，但整体的训练时间并不会受到显著影响。如图6所示，尽管采样实例的数量增加了，但由于所需的训练步骤减少了，模型的收敛时间反而更短了。

# 4.3 培训动态

在大语言模型上应用强化学习不仅是一个前沿的研究方向，也是一个本质上是复杂的系统工程挑战——其各个子系统之间存在着紧密的相互依赖关系。对任何单个子系统的修改都可能在整个系统中产生连锁反应，由于这些组件之间的复杂相互作用，可能导致无法预见的后果。即便是看似微小的初始条件变化（例如数据或超参数的细微差异），也可能在迭代的强化学习过程中被放大，从而导致最终结果出现显著偏差。这种复杂性常常让研究人员面临两难局面：即使经过细致的分析，并且有充分的理由相信某项修改会改善训练过程的效果，实际结果却往往与预期的轨迹大相径庭。因此，在实验过程中密切监控关键的中间结果至关重要，这有助于迅速识别问题根源，并最终对系统进行优化或改进。

生成的响应内容的长度是一个与模型训练的稳定性和性能密切相关的指标（如图7a所示）。响应内容的长度增加为模型提供了更广阔的“探索空间”，从而能够采样到更复杂的推理行为，并通过训练逐步强化这些行为。然而需要注意的是，响应内容的长度在训练过程中并不总是呈持续的上升趋势；在某些阶段，其长度可能会出现停滞甚至下降的情况，这一点在相关研究文献[2]中也有体现。我们通常会将响应内容的长度与模型的验证准确率一起用作评估指标，以便判断模型是否出现了性能恶化。

在强化学习中，训练过程中奖励的变化动态一直是一个关键的监控指标（如图7b所示）。在大多数实验中，奖励的增加趋势相对稳定，并且不会因为实验设置的调整而出现显著波动或下降。这表明，只要奖励信号足够可靠，语言模型就能够有效地拟合训练集的数据分布。然而，我们发现训练集上的最终奖励值与验证集上的准确率之间往往关联不大，这暗示了模型可能存在过拟合现象（即模型对训练集数据过度适应，而无法泛化到新的数据）。

•行动者模型（Actor Model）的熵（Entropy）与模型的探索能力密切相关，也是我们在实验中密切关注的关键指标。直观而言，模型的熵需要保持在适当的范围内：过低的熵意味着概率分布过于“集中”（即某些结果的出现概率过高），从而导致模型的探索能力下降；而过高的熵则可能导致模型过度探索（例如生成无意义的随机内容或重复性的输出）。对于生成概率（Generation Probability）而言，情况正好相反。正如第3.1节所展示的那样，通过应用“Clip-Higher”策略，我们有效地解决了熵值急剧下降的问题。在后续实验中，我们发现维持熵值缓慢上升的趋势有助于提升模型的性能（如图7c和图7d所示）。

![](images/7.jpg)  
FuThe merurve response engh, rewar scoregnerati entropy an the mean probabily  DAPO, which show the dynamic of RL training and serveas esential monitoring indicators toidentiy potentialissues.

# 4.4 案例研究

在强化学习（RL）的训练过程中，我们观察到一个有趣的现象：演员模式（Actor mode）的推理方式会随着时间的推移而动态演变。具体来说，算法不仅会强化那些有助于正确解决问题的现有推理模式，还会逐渐产生一些全新的、最初并不存在的推理方式。这一发现揭示了强化学习算法的适应性和探索能力，同时也为理解该模型的学习机制提供了新的视角。

例如，在 Arlgemoel 训练中，观察到了几乎不存在回溯行为（即没有在决策过程中选择之前的状态）。然而，随着降雨情况的发展，该模型开始表现出明显的回溯行为（即选择之前的决策状态），如表格中所显示的那样。这一观察结果为进一步探索强化学习（RL）过程中推理能力的产生机制提供了线索，我们将这方面作为未来的研究课题。

# 5 结论

在本文中，我们发布了一个完全开源的系统，用于大规模的大型语言模型（LLM）与强化学习（RL）的结合，该系统涵盖了算法、代码基础架构以及数据集。该系统在大型LLM与RL的结合场景中展现了行业领先的性能表现（在使用预训练的Qwen-32B模型的AIME 50比赛中取得了优异成绩）。我们还提出了“Decoupled Clip”和“Dynamic Sampling Policy”这两种全新的强化学习策略。

# 问题：

由于四面体 $S - ABC$ 的底面 $ABC$ 是一个等边三角形，点 $A$ 在平面 $ABC$ 上的投影点 $H$ 同时也是三角形 $ABC$ 的垂心；二面角 $H - AB - C$ 的度数为 $30^\circ$，且 $SA = 2$。请求出该四面体的体积。答案以 $m$ 的形式给出，因此需要求出 $k + m$ 的值。

# 回复：

让我们来考虑这个问题：我们需要确定……

接下来，设点 $S$ 的坐标为 $(x_0, y_0, z_0)$。由于 $SA = 2$，根据距离公式，我们有：  
$$
\sqrt{(x_0)^2 + (y_0)^2 + (z_0)^2} = 2
$$  
因此，可以得出：  
$$
x_0^2 + y_0^2 + z_0^2 = 4
$$  
现在，请记住：点 $H$ 是点 $S$ 在某个平面上的正交投影（即 $H$ 到该平面的垂足）。

不过，稍等片刻，让我们用更加严谨的几何方法来重新思考一下这些涉及平面的二面角问题。假设平面 $\alpha_1 = ABC$ 完全位于 xy 坐标平面内（即 $z = 0$），平面 $\alpha_2 = SBC$ 上的一个点 $A$ 垂直投影到平面 $\alpha_2$ 上后落在了点 $H$ 上。现在，考虑直线 $l = AB$……

表2：强化学习中反思性行为（reflective behavior）的出现

我们提出了优化（DAPo）算法，并介绍了四种关键技术，使得强化学习（RL）在解决需要长时间运行的强化学习（long-CoT RL）问题时能够更加高效且效果显著。此外，通过将训练代码和数据集开源，我们为更广泛的研究社区和社会提供了实用的强化学习解决方案，使所有人都能从中受益。

# 贡献

# 项目负责人

于启英1,2,4

# 算法

邱莹 $Yuş^{1, 2, 4}$, 郑张1, 朱若菲1, 元玉峰1, 左晓晨1, 岳玥1

# 基础设施\*

魏南·D $^ { 1 , 2 , 4 }$、田天帆 $^ { 1 }$、高山虹 $^ { 1 }$、刘俊才（Juncai Liu）$\bot$、刘凌军（Lingjun Liu）$\bot$、刘鑫（Xin Liu）$\bot$、林海斌 $^ { 1 }$、林志奇（Zhiqi Lin）$\bot$、博勒（Bole）$\mathrm { Ma ^ { 1 } }$、盛光明（Guangming Sheng）$^ { 1 , 3 }$、童宇轩（Yuxuan Tong）$^ { 1 , 2 , 4 }$、于启英（Qiying Yu）$^ { 1 , 2 , 4 }$、张奇（Chi Zhang）$^ { 1 }$、张默凡（Mofan Zhang）$^ { 1 }$、张如（Ru Zhang）$^ { 1 }$、王张（Wang Zhang）$^ { 1 }$、朱航（Hang Zhu）$^ { 1 }$、朱金华（Jinhua Zhu）$^ { 1 }$

*姓氏按字母顺序排列

# 数据集

陈杰（Jaze Chen）1、陈江杰（Jiangjie Chen）$^ { 1, 4 }$、王成毅（Chengyi Wang）$^ { 1 }$、余洪利（Hongli Yu）$^ { 1, 2, 4 }$、宋玉轩（Yuxuan Song）$^ { 1, 2, 4 }$、魏翔鹏（Xiangpeng Wei）$^ { 1 }$、余启英（Qiying Yu）$^ { 1, 2, 4 }$

# 监督

郝周2,4；刘京京2,4；马卫英2,4；张雅琴2,4；闫琳1,4；乔牧1,4；吴永辉1；王明轩1,4

# 所属机构/单位

1ByteDance Seed  
2清华大学人工智能产业研究院（AIR）  
3香港大学  
4清华大学人工智能产业研究院与ByteDance Seed联合研发的SIA实验室

# 致谢

我们感谢字节跳动的杜正寅（Zhengyin Du）、胡胜定（Shengding Hu）、沈凯（Kai Shen）、詹天洋（Tianyang Zhan）、肖震（Zhen Xiao）、郑仁杰（Renjie Zheng）、韩立（Li Han）、姜凯华（Kaihua Jiang）以及其他同事对 DAPo 项目的支持。