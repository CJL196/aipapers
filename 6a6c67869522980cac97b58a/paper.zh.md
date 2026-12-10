# Astrolabe: 面向蒸馏自回归视频模型的前向过程强化学习导航

张松春 $^{1}$ , 薛泽越 $^{2,3}$ , 付思铭 $^{2}$ , 黄杰 $^{2}$ , 孔湘浩 $^{1}$ , 马跃 $^{1}$ , 黄浩扬 $^{2}$ , 段楠 $^{2§}$ , 和饶安怡 $^{1§}$ $^{1}$ 香港科技大学 $^{2}$ 京东探索学院 $^{3}$ 香港大学 项目页面

![](images/1.jpg)  
Fig. 1: Astrolabe efficiently aligns distilled streaming video models with human preferences without re-distillation, enhancing baselines (e.g., Causal Forcing [64], LongLive [51] and Infinite-RoPE [53]) by mitigating artifacts and improving temporal consistency. We demonstrate boosted perceptual quality across: (Top) single-prompt short, (Middle) single-prompt long, and (Bottom) multi-prompt long video generation.

摘要。蒸馏自回归(AR)视频模型能够实现高效的流媒体生成，但往往与人类视觉偏好存在不一致。现有的强化学习(RL)框架并不适合这些架构，通常需要昂贵的Zhang等人的再蒸馏或与求解器耦合的反向过程优化，这会引入相当大的内存和计算开销。我们提出Astrolabe，这是一个针对蒸馏AR模型的高效在线RL框架。为了克服现有的瓶颈，我们引入了一种基于负样本意识微调的前向过程RL公式。通过在推理端直接对比正样本和负样本，这种方法在不需要反向过程展开的情况下建立了隐式的策略改进方向。为了将这种对齐扩展到长视频，我们提出了一种流式训练方案，通过滚动KV缓存逐步生成序列，仅对局部片段窗口应用RL更新，同时基于先前的上下文进行调整，以确保长范围的一致性。最后，为了减轻奖励破解，我们整合了一个多奖励目标，该目标通过不确定性意识的选择性正则化和动态参考更新来稳定。大量实验表明，我们的方法在多个蒸馏AR视频模型中持续提高生成质量，成为一个稳健且可扩展的对齐解决方案。关键词：视频生成 · 蒸馏自回归模型 · 强化微调

## 1 引言

最近，在扩散模型方面的进展使得视频合成的质量达到了前所未有的水平，但将这些系统应用于实时交互式应用仍然面临挑战。传统视频扩散模型依赖于广泛的多步骤去噪过程，导致生成延迟不可接受。此外，大多数架构采用的双向注意机制共同处理所有帧，这使得流式生成变得不可行，因为帧必须顺序产生。这些限制促使了向高效自回归替代方案的范式转变。为了解决这些限制，几种蒸馏自回归模型相继出现。这些方法通过分布匹配蒸馏将预训练的双向视频扩散模型蒸馏为高效的自回归模型。得到的模型利用KV缓存进行流式推理，实现实时生成，并有潜力支持长视频生成。然而，尽管蒸馏确保学生模型模仿教师模型的分布，但并未针对人类偏好进行优化。因此，生成的输出常常表现出伪影和不自然的运动动态，与人类偏好不一致。同时，在线强化学习在使大语言模型与人类偏好对齐方面表现出了很高的有效性。这一成功引发了一个自然的问题：在线强化学习是否可以应用于将蒸馏的流式视频模型与人类视觉期望对齐，而无需回归到计算成本昂贵的预训练或再蒸馏流程？通过现有方法对这些模型进行对齐带来了非平凡的挑战。之前对奖励引导蒸馏的尝试仅是通过优先考虑高奖励样本来偏置监督蒸馏损失。虽然这将输出分布向高奖励区域转移，但缺乏主动探索的机制，并未对次优生成样本进行惩罚。另一方面，通过反向过程优化应用在线强化学习需要沿采样轨迹进行对数概率估计。这使得算法与特定求解器耦合，并需要存储中间轨迹状态，增加了相当大的内存和计算开销，从而削弱了流式模型的效率优势。

我们提出了Astrolabe，一个高效且稳定的在线强化学习框架，用于蒸馏的自回归视频模型，如图2所示。首先，为了绕过奖励加权蒸馏的限制以及逆过程强化学习的开销，我们引入了一种针对蒸馏自回归视频生成的无轨迹对齐策略。借鉴负向感知微调的原理，我们的方法通过对比正向生成和负向生成，建立了隐式策略改进方向。我们的方法只需干净的推理端点，避免了解析器特定的展开和完整轨迹存储，更好地保留了流媒体架构固有的效率。然后，尽管这有效解决了每个片段的对齐问题，但扩大到长视频仍面临挑战：天真的展开和反向传播通过扩展序列是代价高昂的。为了解决这个问题，我们引入了一种流媒体训练方案，逐步生成视频，同时仅对短片段应用强化学习更新，依赖之前的上下文以保持长范围一致性。此外，为了防止模型在牺牲整体美感的情况下进行奖励黑客行为，框架采用了涵盖视觉质量、运动动态和文本对齐的多奖励公式。这一优化过程通过不确定性感知选择性正则化策略进一步稳定，该策略限制KL惩罚仅适用于缺乏辅助共识的样本，并配有动态参考更新机制，以适应在线学习过程中的分布变化。在各种蒸馏自回归模型上的大量实验验证了我们方法的有效性。图1展示了一组多样的代表性结果，证明所提出的框架在不同设置下始终提升了生成质量。综合评估显示在多个基准测试中都有改善。总之，我们工作的主要贡献如下：（1）Astrolabe，一个旨在将蒸馏流媒体视频模型与人类视觉偏好对齐的在线强化学习框架；（2）一种流媒体训练方案，通过在历史上下文下的分段优化，实现长视频的可扩展对齐；（3）一套稳定化技术，包括多奖励优化和动态正则化，以减轻奖励黑客行为。

## 2 相关工作

## 2.1 视频生成模型

扩散模型在视频合成方面取得了显著成功 $[4,5,8,14,17,18,38,48,57,59,61]$。扩散变压器（DiTs） $[2,34]$ 的强大扩展性促进了大规模模型的出现 $[3,27,42,52]$，这些模型通过联合去噪所有帧生成高质量内容。然而，这种全序列生成需要同时处理所有帧，这导致显著的延迟并阻碍实时交互。因此，自回归方法 $[10, 19, 26, 45–47, 50, 58, 60]$ 应运而生，通过顺序生成帧来实现流式生成。

## 2.2 自回归视频生成

为了绕过双向扩散模型的限制，自回归（AR）方法通过顺序生成帧实现流式生成。虽然AR模型本质上适用于实时应用，但早期依赖教师强制（TF）的方法在长视频合成期间遭遇严重的误差累积。最近的研究探讨了新颖的训练范式以解决训练与测试之间的不匹配问题。扩散强制 $[6]$ 在任意噪声水平下引入条件，而CausVid $[55]$ 采用块因果注意力并通过DMD $[54]$ 提炼双向教师。更近期的Self-Forcing $[22]$ 及其后续研究 $[9,13,30,51,53]$ 建立了系统性减轻误差累积的后训练框架。通过识别这些框架初始ODE蒸馏阶段的架构缺口，因果强制 $[64]$ 发现从双向教师蒸馏违反了帧级单射性。通过改用AR教师初始化，该方法理论上弥补了这一缺口，实现了更优的实时生成。

## 2.3 生成模型的强化学习

最近在大语言模型上的成功 $[12,33]$ 突显了通过像 GRPO $[36]$ 这样的内存高效算法进行在线强化学习的有效性。对于扩散模型，DiffusionDPO $[41]$ 利用离线策略对，而 DanceGRPO $[49]$ 和 Flow-GRPO $[28]$ 则通过估计逆轨迹的对数概率进行对齐。这些逆过程方法本质上将训练目标与特定求解器耦合，并要求完整的轨迹存储。为了解决这个问题，DiffusionNFT $[62]$ 引入了与求解器无关的前向过程策略优化。在此基础上，WorldCompass $[44]$ 最近将 NFT 适配到自回归世界模型 $[39]$。然而，他们的框架直接优化了大型预蒸馏教师模型。将强化学习扩展到高效的蒸馏自回归视频模型仍然是一个未解决的问题。

## 3 方法论

基于为实时生成优化的蒸馏自回归视频扩散模型，我们的目标是在后训练阶段通过在线强化学习进一步使其与人类偏好对齐。我们提出了Astrolabe，这是一个结合了流式推演与前向流程强化学习优化的内存高效框架。第3.1节回顾了自回归视频扩散和前向流程强化学习的基础。第3.2节详细介绍了我们用于可扩展探索的内存高效流式推演机制。第3.3节呈现了在线强化学习优化策略，包括剪辑级别的前向流程强化学习和流式长调优。最后，第3.4节构建了我们的多奖励设计和选择性正则化方法，以减轻奖励黑客行为。

![](images/2.jpg)  
Fig. 2: Overview of Astrolabe. We propose a memory-efficient RL framework for distilled streaming video models. The method combines group-wise streaming rollout using a rolling KV cache for efficient group-wise sampling (see left), and clip-level forward-process RL for solver-agnostic optimization (see middle). To scale to long videos, we utilize Streaming Long Tuning with detached historical gradients. Furthermore, a multi-reward formulation paired with uncertainty-based selective regularization is employed to effectively mitigate reward hacking during training (see right). The pseudocode of the algorithm can be found in the supplementary materials.

## 3.1 基础知识

自回归视频扩散模型。自回归视频模型将联合分布分解为 $p(x_{1:N}) = \prod_{i=1}^{N} p(x_i | x_{<i})$。遵循流匹配公式，每个条件 $p(x_i | x_{<i})$ 通过定义概率路径 $x_i^t = (1 - t)x_i + t\epsilon_i$ 来建模，其中 $\epsilon_i \sim \mathcal{N}(0, I)$ 且 $t \in [0, 1]$。该模型预测在文本 c 和前帧 KV 缓存的条件下的速度场 $v_\theta$。训练范式如教师强制（TF）和扩散强制（DF）最小化预测目标与真实目标之间的逐帧均方误差（MSE）。在 TF 中，时间步 t 在具有干净真实背景 $x_{<i}$ 的帧之间共享，而在 DF 中，针对每个帧使用噪声背景 $x_{j<i}^{t_j}$ 采样独立的时间步 $t_i$。两者都由于训练背景和推理时生成之间的不匹配而受到曝光偏差的影响。为了解决这个问题，自强制 [22] 采用自回归推演 $\{x_{1:N}^\theta\} \sim \prod_{i=1}^{N} p_\theta(x_i | x_{<i})$ 来模拟推理动态。目标是将模型在这些自生成轨迹上的速度预测与教师模型提供的评分对齐。前向过程强化学习。为了避免反向过程强化学习的似然估计挑战，DiffusionNFT [62] 通过直接将奖励应用于前向过程来优化扩散模型。给定一个带有归一化奖励 $\tilde{r} \in [0,1]$ 的干净生成样本 $x$，为时间步 $t \in [0,1]$ 构建一个噪声版本 $x^t$。使用当前 $(v_{\theta})$ 和旧的 $(v_{\theta_{\mathrm{old}}})$ 速度预测器，通过插值定义隐式的正负策略：

$$
v ^ {+} = (1 - \beta) v _ {\theta_ {\mathrm{old}}} + \beta v _ {\theta}, \quad v ^ {-} = (1 + \beta) v _ {\theta_ {\mathrm{old}}} - \beta v _ {\theta}\tag{1}
$$

其中 $\beta$ 控制插值强度。策略损失将这些隐式策略与目标前进速度 $v_{target}$ 进行对比：

$$
\mathcal {L} _ {\mathrm{policy}} = \tilde {r} \| v ^ {+} - v _ {t a r g e t} \| _ {2} ^ {2} + (1 - \tilde {r}) \| v ^ {-} - v _ {t a r g e t} \| _ {2} ^ {2}\tag{2}
$$

这种无轨迹的表述只需要干净生成的样本，从而实现高效、与求解器无关的训练。

## 3.2 节省内存的流式推演

标准强化学习范式依赖于全局奖励的序列级推演。对于自回归（AR）视频生成，这引入了两个关键瓶颈：时间信用分配问题，稀疏的全局评分未能孤立局部的视觉退化，以及对长序列维护独立KV缓存所需的庞大内存开销。为了克服这些限制，我们提出了一种基于组的流式推演策略。

滚动 KV 缓存与帧汇聚。我们维护一个滚动 KV 缓存以限制内存使用。生成的剪辑序列用 $x_{1}, x_{2}, \ldots, x_{N}$ 表示。在第 n 次生成步骤中，天真的缓存完整历史 $x_{<n}$ 会导致 KV 内存成本线性增长，随着视频长度的增加，迅速变得不可承受。为了解决这个问题，我们构建了一个限制的视觉上下文窗口 $C_{n}$，由两个部分组成：一个永久保留的 S 帧汇聚，锚定全球语义上下文以防止长距离漂移，以及一个包含 L 个最新帧的滚动窗口，提供细粒度的局部条件。模型专注于 $C_{n}$ 的 KV 缓存来生成下一个剪辑 $x_{n} \sim \pi_{\theta}(\cdot | \mathcal{C}_{n}, c)$。由于 S 和 L 是固定的超参数，与总视频长度 N 无关，因此驻留的 KV 内存保持不变，无论视频多长，从而实现实时流式推理。剪辑级别的组样本。我们并不是从头生成 G 个独立的长轨迹，而是自回归地样本化视觉历史一次，并将其 KV 缓存冻结为共享前缀。在第 n 步中，利用 $C_{n}$ 的内存高效 KV 状态，模型并行解码 G 个独立的候选剪辑：

$$
x _ {n} ^ {(i)} \sim \pi_ {\theta} (\cdot | \mathcal {C} _ {n}, c), \quad \mathrm{for} i \in \{1, \ldots , G \}\tag{3}
$$

此片段级推演将生成开销限制在本地块上，而不是整个序列。通过在所有 G 候选之间共享冻结的上下文前缀，分组采样的额外成本仅在每一步中产生一次，而不是每个轨迹中产生一次，从而显著减少推演时间并消除强化学习中的内存溢出瓶颈。

## 3.3 在线强化学习优化

剪辑级前向过程强化学习。对于每个候选项 $x_{n}^{(i)}$，我们评估复合奖励 $R(x_{n}^{(i)}, c)$ 并通过分组均值中心化计算其优势 $A^{(i)}$：

$$
A ^ {(i)} = R (x _ {n} ^ {(i)}, c) - \frac {1}{G} \sum_ {j = 1} ^ {G} R (x _ {n} ^ {(j)}, c)\tag{4}
$$

该优势随后被归一化为 $\tilde{r}_{i} = \text{clip}(A^{(i)}/A_{\text{max}})/2 + 0.5$。对于我们的 T = 4 蒸馏模型，时间步 t 是从 $T_{distill}$ 中采样的。至关重要的是，我们舍弃了 DiffusionNFT [62] 的自适应损失加权，因为它在蒸馏自回归设置中会在大离散化间隙下触发梯度爆炸。在给定文本 c 和共享的 KV 缓存 $C_{n}$ 的情况下，我们构建有噪声的样本 $x_{n}^{t,(i)}$ 以预测速度 $v_{\theta}$ 和 $v_{\theta_{old}}$。模型通过隐式策略损失 $L_{policy}$（方程 2）直接优化，方法是用 $x_{n}^{t,(i)}$ 代入来推导 $v_{target}$。为了进一步缓解奖励黑客攻击，该目标还结合了不确定性感知的选择性 KL 惩罚（第 3.4 节）。流式长调优。蒸馏自回归模型存在训练短/测试长的不匹配情况，累积的预测误差会导致不可避免的长时间退化。为了解决这个问题，我们的训练范式严格模拟长序列推断的动态，同时将前向推理与梯度计算解耦。具体而言，我们首先执行完全的前向传递，以累积 KV 缓存到目标步骤。当达到活跃训练窗口 $x_{n}$ 时，所有前置帧 $x_{<n}$ 的 KV 缓存显式地从计算图中分离。这一分离的缓存作为历史上下文，模仿自回归生成过程中遇到的逐步噪声条件。然后通过活跃窗口反向传播梯度。该精确公式本质上限制了训练内存的使用，避免了通过扩展轨迹进行反向传播的成本。

## 3.4 奖励设计与正则化

多重奖励构造。标量奖励函数模糊了特定的质量维度，并常常无意中促使模型偏向于利用某一属性而忽视其他属性。为了解决这个问题，我们构造了一个复合奖励，整合了三个不同的维度：视觉质量（VQ）、运动质量（MQ）和文本-视频对齐（TA）。我们计算视觉质量（VQ）奖励，通过获取前30%帧的平均HPSv3 $[31]$ 分数。排除低分帧可以防止瞬时运动模糊对整体美学评估造成不成比例的惩罚。对于运动质量（MQ）奖励，我们使用预训练的VideoAlign $[29]$ 在灰度输入上严格评估时间一致性；去除颜色迫使指标专注于运动动态而非纹理。最后，文本对齐（TA）奖励利用标准RGB VideoAlign来衡量文本与生成视频之间的语义对应关系。

不确定性感知惩罚。为防止均匀的 KL 正则化无差别地抑制高质量生成结果，我们引入了一种选择性 KL 惩罚，旨在针对奖励篡改通过奖励等级不一致进行惩罚。对于每个候选样本 $x_{n}^{(i)}$，我们通过主奖励模型 $p$ 和 $M - 1$ 个辅助模型之间的等级差异来量化样本的不确定性：$\Delta_{\mathrm{rank}}^{(i)} = \mathrm{rank}_p^{(i)} - \frac{1}{M - 1}\sum_{m\neq p}\mathrm{rank}_m^{(i)}$。高正值表明可能存在缺乏集成共识的奖励篡改。我们使用 $\mathcal{M}^{(i)} = \mathbb{1}[\Delta_{\mathrm{rank}}^{(i)} > \tau]$ 来对这些风险样本进行屏蔽，其中 $\tau$ 是正差异的 $(1 - \rho)$ 分位数（风险比为 $\rho$）。总目标为 $\mathcal{L} = \mathcal{L}_{\mathrm{policy}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}$，KL 惩罚严格应用于被屏蔽样本，保留对干净数据的优化灵活性。此外，为了减轻在线强化学习中的分布偏移，策略 $\theta_{\mathrm{old}}$ 采用 EMA 更新，当策略偏离超过 $\tau_{\mathrm{KL}}$ 或感知的历时达到 $K_{\mathrm{max}}$ 时，参考策略条件性地重置为 $(\theta_{\mathrm{ref}}\gets \theta)$。

## 4 实验

## 4.1 实验设置

实施细节。为了验证我们方法的有效性，我们在蒸馏自回归模型上评估Astrolabe。我们采用通过自强制 $[22]$、因果强制 $[64]$ 和长寿命 $[51]$ 训练的基本模型作为我们的主要基线。训练提示来自VidProM数据集 $[43]$，具体利用在DanceGRPO $[49]$中引入的过滤子集。我们采用秩为r = 256和缩放因子$\alpha = 256$的低秩适应（LoRA）进行参数高效的微调。为了在优化过程中最大化内存效率，我们不为当前策略$v_{\theta}$和旧策略$v_{\theta_{old}}$存储独立的全参数副本。而是两个策略共享一个冻结的基模型，我们在前向传播过程中在各自的轻量级LoRA之间切换，从而减少GPU内存开销。训练操作分布在48个NVIDIA H200 GPU上。每个周期处理48个提示，保持每个提示的候选剪辑组大小G = 24。在奖励计算中，我们将VideoAlign $[29]$和HPSv3 $[31]$整合到我们的工作流程中。更多细节可以在补充材料中找到。

## 4.2 短视频单提示生成

我们首先在短视频、单提示设置下验证我们的方法。按照 VBench 协议 $[24]$，我们使用 946 个标准提示对模型进行评估。为了确保与自强法的公平比较，我们在采样过程中利用增广提示测试集，其中提示通过 Qwen2.5-7B-Instruct $[1]$ 使用 Wan2.1 $[42]$ 系统提示进行扩展。我们将 Astrolabe 与多种蒸馏自回归模型整合，比较它们与原生自回归模型和双向扩散基线的表现。表 1 中的定量结果显示，Astrolabe 在所有自强法变体中始终提升性能。在 LongLive $[51]$ 和因果自强 $[64]$ 中观察到的类似提升进一步证明了该框架在不同基础架构中的通用性。为了进一步评估与人类偏好的对齐程度，我们从 MovieGenBench $[35]$ 中策划了 100 个多样化的提示进行评估。我们计算 HPSv3 和运动质量分数，以量化美学吸引力和时间一致性方面的改进。结果表明，我们的强化学习调优模型在这些指标上优于其基础版本，同时保持了原始检查点的相同推理速度。图 3 中的定性结果进一步确认，Astrolabe 产生了更清晰的纹理和更优的运动一致性，而不牺牲系统吞吐量。

![](images/3.jpg)  
Fig. 3: Qualitative comparison under the short-video, single-prompt setting. We evaluate our framework (+Ours) against other baselines. Visual results confirm that our method generates videos with significantly sharper textures and superior motion coherence, aligning better with human preferences. More results can be found in supplementary material.

## 4.3 长视频单提示生成

在单提示长视频生成设置下，我们使用 VBench-Long 协议评估我们的方法。对于官方数据集中每个提示，我们生成一个 30 秒的视频，并随后使用标准的 VBench-Long 评估脚本将其划分为局部剪辑。值得注意的是，虽然 LongLive 天生支持长视频生成，但 Self-Forcing 和 Causal-Forcing 仅在 5 秒序列上进行训练。为了使这些短上下文模型能够进行长时间跨度的生成，我们整合了 Infinity-RoPE [53] 来外推它们的位置信息嵌入。此外，我们对这些配置进行了严格基准测试，与包括 SkyReels-V2 [7] 和 FramePack [56] 在内的开源解决方案进行比较。表 2 中的定量结果报告了标准的 VBench-Long 指标，这些指标衡量了长时间跨度的质量和时间一致性。结果表明，我们的强化学习框架也能够提高长视频基准的性能，证明在短视频上进行的对齐优化可以有效外推到更长的时间跨度。图 4 中的定性结果进一步确认了 Astrolabe 在较长时间段内提供了更锐利的纹理和更优的运动一致性。

Table 1: Quantitative results on VBench benchmarks. Integrating our approach into existing distilled models yields consistent improvements in motion quality, semantic alignment, and overall generation quality.

<table><tr><td>Method</td><td>Total↑</td><td>Quality↑</td><td>Semantic↑</td><td>HPSv3↑</td><td>MQ↑</td><td>Throughput↑</td></tr><tr><td colspan="7">Diffusion Models</td></tr><tr><td>LTX-Video [15]</td><td>80.00</td><td>82.30</td><td>70.79</td><td>8.32</td><td>1.34</td><td>8.98</td></tr><tr><td>Wan2.1 [42]</td><td>84.26</td><td>85.30</td><td>80.09</td><td>9.26</td><td>1.62</td><td>0.78</td></tr><tr><td colspan="7">AR Models</td></tr><tr><td>SkyReels-V2 [7]</td><td>82.67</td><td>84.70</td><td>74.53</td><td>9.08</td><td>1.59</td><td>0.49</td></tr><tr><td>MAGI-1 [40]</td><td>79.18</td><td>82.04</td><td>67.74</td><td>7.95</td><td>1.52</td><td>0.19</td></tr><tr><td>NOVA [10]</td><td>80.12</td><td>80.39</td><td>79.05</td><td>8.21</td><td>1.63</td><td>0.88</td></tr><tr><td>PyramidFlow [25]</td><td>81.72</td><td>84.74</td><td>69.62</td><td>8.76</td><td>1.50</td><td>6.70</td></tr><tr><td colspan="7">Distilled AR Models</td></tr><tr><td>CausVid [55]</td><td>81.20</td><td>84.05</td><td>69.80</td><td>7.56</td><td>1.22</td><td>17.0</td></tr><tr><td>Reward Forcing [30]</td><td>84.13</td><td>84.84</td><td>81.32</td><td>8.74</td><td>1.65</td><td>23.1</td></tr><tr><td>Self-Forcing [22]</td><td>83.74</td><td>84.48</td><td>80.77</td><td>9.36</td><td>1.65</td><td>17.0</td></tr><tr><td>+ Ours</td><td>83.79+.05</td><td>84.51+.03</td><td>80.92+.15</td><td>10.72+1.36</td><td>1.71+.06</td><td>17.0</td></tr><tr><td>LongLive [51]</td><td>83.22</td><td>83.68</td><td>81.37</td><td>9.38</td><td>1.51</td><td>20.7</td></tr><tr><td>+ Ours</td><td>84.93+1.71</td><td>85.83+2.15</td><td>81.36-.01</td><td>11.03+1.65</td><td>1.64+.13</td><td>20.7</td></tr><tr><td>Causal Forcing [64]</td><td>84.04</td><td>84.59</td><td>81.84</td><td>9.48</td><td>1.69</td><td>17.0</td></tr><tr><td>+ Ours</td><td>84.46+.42</td><td>85.15+.56</td><td>81.72-.12</td><td>10.84+1.36</td><td>1.80+.11</td><td>17.0</td></tr></table>

Table 2: Quantitative results on VBench-Long benchmarks. Integrating our method consistently improves the performance of long video generation baselines across both video quality and human preference metrics.

<table><tr><td>Method</td><td>Total↑</td><td>Quality↑</td><td>Semantic↑</td><td>HPSv3↑</td><td>MQ↑</td></tr><tr><td>SkyReels-V2 [7]</td><td>75.29</td><td>80.77</td><td>53.37</td><td>8.72</td><td>1.54</td></tr><tr><td>FramePack [56]</td><td>81.95</td><td>83.61</td><td>75.32</td><td>8.94</td><td>1.58</td></tr><tr><td>Self-Forcing [22]</td><td>81.59</td><td>83.82</td><td>72.70</td><td>9.12</td><td>1.61</td></tr><tr><td>+ Ours</td><td>82.03</td><td>84.36</td><td>72.71</td><td>10.38</td><td>1.72</td></tr><tr><td>LongLive [51]</td><td>83.52</td><td>85.44</td><td>75.82</td><td>9.21</td><td>1.48</td></tr><tr><td>+ Ours</td><td>84.07</td><td>86.12</td><td>75.87</td><td>10.67</td><td>1.64</td></tr><tr><td>Causal Forcing [64]</td><td>82.87</td><td>84.36</td><td>76.91</td><td>9.28</td><td>1.65</td></tr><tr><td>+ Ours</td><td>84.24</td><td>86.18</td><td>76.48</td><td>10.52</td><td>1.74</td></tr></table>

![](images/4.jpg)  
Fig. 4: Qualitative results under the single-prompt long-video setting. Our framework (+Ours) effectively translates alignment optimizations from short videos to extended temporal horizons. Our approach delivers enhanced visual details and more stable throughout the sequence.

## 4.4 长视频多提示生成

为了证明我们的框架有效提升人类偏好对齐，我们在交互式多提示长视频生成的设置中评估Astrolabe。我们直接将该方法应用于基线，展示Astrolabe如何进一步增强它们的能力。遵循LongLive的既定协议，我们整理了100组叙事脚本。每组包含六个连续的10秒提示，产生60秒的长格式视频。为了确保公平比较，短上下文基线（Self-Forcing, Causal-Forcing）通过在自回归推演期间进行提示切换而适配为多提示生成。相对而言，LongLive本身支持带有交互指令的生成外推。我们在提示边界处对生成的视频进行分割，以评估文本对齐情况。随后在每10秒的间隔计算CLIP分数以测量每个剪辑的语义一致性。表3中的定量结果表明，Astrolabe提升了整体生成质量，在视觉美学和长距离运动一致性方面都有显著改善。图6中的定性示例进一步展示了在扩展视频生成期间所带来的这些增强。这些结果表明，我们的框架在复杂的多提示设置中提升了帧级美学和时间一致性。

![](images/5.jpg)

Fig. 5: Performance improvements across different models. We evaluate our method on three models. The dashed grey lines indicate the baseline performance of the respective base models. The results demonstrate that our approach consistently improves both HPSv3 and MQ scores across all three models.  
![](images/6.jpg)  
Fig. 6: Qualitative comparison of multi-prompt long-video generation. We compare the LongLive [51] with our method. The generated sequences exhibit noticeable improvements in visual aesthetics and fine details during complex narrative transitions.

## 4.5 消融研究

我们进行消融研究以验证方法的每个组成部分。除非另有说明，所有消融实验均在因果强制与短视频对齐的条件下进行。更多讨论和细节可以在补充材料中找到。流式训练方案。表4比较了30秒视频生成的不同推演和优化策略。序列级推演结合完全反向传播导致内存溢出错误。我们的片段级群组采样与分离上下文相比于片段级完全反向传播在减少内存消耗方面表现最佳，约降低了$\approx2\times$，同时提升了HPSv3和MQ。效率提升源于通过共享候选片段间的历史上下文，减少了冗余计算。

Table 3: Quantitative evaluation on long video generation. We compare these overall metrics alongside CLIP Scores evaluated across 10-second intervals (0-60s).

<table><tr><td rowspan="2">Method</td><td rowspan="2">Quality Score $\uparrow$ </td><td rowspan="2">Consistency Score $\uparrow$ </td><td rowspan="2">Aesthetic Score $\uparrow$ </td><td colspan="6">CLIP Score $\uparrow$ </td></tr><tr><td>0-10</td><td>10-20</td><td>20-30</td><td>30-40</td><td>40-50</td><td>50-60</td></tr><tr><td>SkyReels-V2 [7]</td><td>81.55</td><td>94.72</td><td>56.83</td><td>25.31</td><td>23.40</td><td>22.50</td><td>21.62</td><td>21.67</td><td>20.91</td></tr><tr><td>FramePack [56]</td><td>84.40</td><td>96.77</td><td>59.44</td><td>26.51</td><td>22.60</td><td>22.18</td><td>21.53</td><td>21.98</td><td>21.62</td></tr><tr><td>Self-Forcing [22]</td><td>83.94</td><td>95.74</td><td>58.45</td><td>26.24</td><td>24.87</td><td>23.46</td><td>21.92</td><td>22.05</td><td>21.07</td></tr><tr><td>+ Ours</td><td>84.72</td><td>95.98</td><td>59.62</td><td>26.42</td><td>24.75</td><td>23.95</td><td>22.40</td><td>21.85</td><td>21.50</td></tr><tr><td>LongLive [51]</td><td>84.28</td><td>96.05</td><td>59.89</td><td>26.63</td><td>25.77</td><td>24.65</td><td>23.99</td><td>24.52</td><td>24.11</td></tr><tr><td>+ Ours</td><td>85.15</td><td>96.16</td><td>60.75</td><td>26.80</td><td>26.15</td><td>24.45</td><td>24.55</td><td>24.30</td><td>24.65</td></tr><tr><td>Causal-Forcing [64]</td><td>84.12</td><td>95.88</td><td>59.15</td><td>26.45</td><td>25.60</td><td>23.98</td><td>22.85</td><td>22.48</td><td>22.45</td></tr><tr><td>+ Ours</td><td>84.95</td><td>95.63</td><td>60.32</td><td>26.58</td><td>25.12</td><td>23.85</td><td>23.40</td><td>23.10</td><td>22.95</td></tr></table>

![](images/7.jpg)  
(a) Multi-reward design

![](images/8.jpg)  
(b) Different $\beta$ values  
Fig. 7: Ablation studies on reward formulation and interpolation strength. (a) Optimizing a single objective induces reward hacking and degrades other quality dimensions, whereas our aggregated formulation balances visual aesthetics and motion consistency. (b) The parameter $\beta$ controls the implicit contrast between positive and negative samples, with $\beta = 1.0$ yielding the optimal trade-off for quality.

奖励设计与正则化。表4分析了我们的目标公式。单一奖励优化会导致黑客攻击：仅使用VQ训练导致静态帧的崩溃，虽然提高了HPSv3，但却降低了MQ。我们的多奖励公式（VQ+MQ+TA）防止了这种单一目标过拟合，实现了平衡的改进。此外，均匀的KL正则化过于限制学习，而省略它会导致不稳定和早期MQ平台期（图8a）。我们采用的选择性KL惩罚结合EMA参考更新，只对高不确定性预测进行自适应惩罚，从而解决了这个问题。这种针对性的方法保留了对自信样本的优化自由，有效地平衡了探索与所有指标上稳定收敛之间的关系。去除自适应加权。DiffusionNFT [62] 使用自归一化的$x_{0}$作为损失的缩放因子。然而，图8b显示这种自适应加权导致了蒸馏AR设置的不稳定性。在大离散化间隙下，这个动态分母变得不稳定，导致预测的$x_{0}$范数在50步后爆炸，并引发奖励的急剧崩溃。相反，去除这个缩放因子则限制了$x_{0}$范数，并确保奖励改进的稳定和单调。

![](images/9.jpg)

Table 4: Ablation studies on each component. (a) and (b) show the impact of the streaming strategy and selective KL regularization. (c) compares different reward combinations.  
(a) Streaming Training

<table><tr><td>Config</td><td>HPSv3↑</td><td>MQ↑</td><td>Mem↓</td></tr><tr><td>Seq + Full BP</td><td>OOM</td><td>OOM</td><td>&gt;140</td></tr><tr><td>Seq + Detach</td><td>10.21</td><td>1.72</td><td>96.4</td></tr><tr><td>Clip + Full BP</td><td>10.58</td><td>1.76</td><td>112.3</td></tr><tr><td>Clip+Detach</td><td>10.84</td><td>1.80</td><td>54.3</td></tr></table>

选择性KL正则化

<table><tr><td>Strategy</td><td>HPSv3↑</td><td>MQ↑</td><td>TA↑</td></tr><tr><td>No KL</td><td>10.67</td><td>1.74</td><td>-0.068</td></tr><tr><td>Uni. ( $\lambda = 1e^{-4}$ )</td><td>10.52</td><td>1.71</td><td>0.012</td></tr><tr><td>Uni. ( $\lambda = 5e^{-4}$ )</td><td>10.28</td><td>1.68</td><td>0.028</td></tr><tr><td>Sel.+EMA</td><td>10.84</td><td>1.80</td><td>0.065</td></tr></table>

多奖励形式化

<table><tr><td>Reward</td><td>HPSv3↑</td><td>MQ↑</td><td>TA↑</td><td>VB↑</td><td>Reward</td><td>HPSv3↑</td><td>MQ↑</td><td>TA↑</td><td>VB↑</td></tr><tr><td>Baseline</td><td>9.48</td><td>1.69</td><td>-0.015</td><td>84.04</td><td>VQ + MQ</td><td>10.67</td><td>1.74</td><td>-0.068</td><td>83.95</td></tr><tr><td>VQ only</td><td>10.92</td><td>1.58</td><td>-0.075</td><td>83.21</td><td>VQ + TA</td><td>10.71</td><td>1.62</td><td>0.055</td><td>84.12</td></tr><tr><td>MQ only</td><td>9.31</td><td>1.82</td><td>-0.058</td><td>83.67</td><td>MQ + TA</td><td>9.45</td><td>1.78</td><td>0.051</td><td>84.08</td></tr><tr><td>TA only</td><td>9.42</td><td>1.62</td><td>0.082</td><td>84.25</td><td>All (Ours)</td><td>10.84</td><td>1.80</td><td>0.065</td><td>84.46</td></tr></table>

(a) Ablation on KL penalty.  
![](images/10.jpg)

![](images/11.jpg)  
(b) Ablation on adaptive weight.  
Fig. 8: Ablation study of stabilization techniques in Astrolabe. (a) Effect of the selective KL penalty. (b) Impact of the dynamic adaptive weight mechanism.

$\beta$ 的影响。图 7 展示了参数 $\beta$ 的消融实验，该参数决定了集成到旧策略中的隐式指导方向的尺度。实证结果表明，改变 $\beta$ 直接影响生成序列的时间动态。在我们的实验设置中，设置 $\beta = 1$ 相较于较小的值如 $\beta = 0.1$，能够获得更高的整体视觉质量和运动质量。因此，我们采用 $\beta = 1$ 作为默认配置，以维持生成的稳定性。

## 5 结论

我们提出了Astrolabe，一个在线强化学习框架，用于将蒸馏的自回归视频模型与人类偏好对齐。通过利用一种高效内存的前向过程强化学习公式，我们的方法消除了反向过程替代方案的轨迹存储开销。为了实现长视频的可扩展性，我们引入了一种流式训练方案，并结合局部窗口优化，达到恒定的峰值内存。为了防止奖励操控，我们实施了多奖励公式，并结合不确定性感知的选择性KL惩罚。通过在多个蒸馏流式架构和基准上的广泛实验，验证了我们方法的有效性和通用性。

## References

1. Bai, J., Bai, S., Chu, Y., Cui, Z., Dang, K., Deng, X., Fan, Y., Ge, W., Han, Y., Huang, F., et al.: Qwen technical report. arXiv preprint arXiv:2309.16609 (2023) 8

2. Bao, F., Nie, S., Xue, K., Cao, Y., Li, C., Su, H., Zhu, J.: All are worth words: A vit backbone for diffusion models. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 22669–22679 (2023) 3

3. Bao, F., Xiang, C., Yue, G., He, G., Zhu, H., Zheng, K., Zhao, M., Liu, S., Wang, Y., Zhu, J.: Vidu: a highly consistent, dynamic and skilled text-to-video generator with diffusion models. arXiv preprint arXiv:2405.04233 (2024) 3

4. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., Levi, Y., English, Z., Voleti, V., Letts, A., et al.: Stable video diffusion: Scaling latent video diffusion models to large datasets. arXiv preprint arXiv:2311.15127 (2023) 2, 3

5. Blattmann, A., Rombach, R., Ling, H., Dockhorn, T., Kim, S.W., Fidler, S., Kreis, K.: Align your latents: High-resolution video synthesis with latent diffusion models. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 22563–22575 (2023) 2, 3

6. Chen, B., Martí Monsó, D., Du, Y., Simchowitz, M., Tedrake, R., Sitzmann, V.: Diffusion forcing: Next-token prediction meets full-sequence diffusion. Advances in Neural Information Processing Systems 37, 24081–24125 (2024) 4

7. Chen, G., Lin, D., Yang, J., Lin, C., Zhu, J., Fan, M., Zhang, H., Chen, S., Chen, Z., Ma, C., et al.: Skyreels-v2: Infinite-length film generative model. arXiv preprint arXiv:2504.13074 (2025) 10, 13

8. Chen, H., Xia, M., He, Y., Zhang, Y., Cun, X., Yang, S., Xing, J., Liu, Y., Chen, Q., Wang, X., et al.: Videocrafter1: Open diffusion models for high-quality video generation. arXiv preprint arXiv:2310.19512 (2023) 2, 3

9. Cui, J., Wu, J., Li, M., Yang, T., Li, X., Wang, R., Bai, A., Ban, Y., Hsieh, C.J.: Self-forcing++: Towards minute-scale high-quality video generation. arXiv preprint arXiv:2510.02283 (2025) 2, 4

10. Deng, H., Pan, T., Diao, H., Luo, Z., Cui, Y., Lu, H., Shan, S., Qi, Y., Wang, X.: Autoregressive video generation without vector quantization. arXiv preprint arXiv:2412.14169 (2024) 4, 10

11. Gao, K., Shi, J., Zhang, H., Wang, C., Xiao, J., Chen, L.: Ca2-vdm: Efficient autoregressive video diffusion model with causal generation and cache sharing. arXiv preprint arXiv:2411.16375 (2024) 4

12. Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al.: Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948 (2025) 2, 4

13. Guo, Y., Yang, C., He, H., Zhao, Y., Wei, M., Yang, Z., Huang, W., Lin, D.: End-to-end training for autoregressive video diffusion via self-resampling. arXiv preprint arXiv:2512.15702 (2025) 4

14. Gupta, A., Yu, L., Sohn, K., Gu, X., Hahn, M., Li, F.F., Essa, I., Jiang, L., Lezama, J.: Photorealistic video generation with diffusion models. In: European Conference on Computer Vision. pp. 393–411. Springer (2024) 2, 3

15. HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., Levin, E., Shiran, G., Zabari, N., Gordon, O., et al.: Ltx-video: Realtime video latent diffusion. arXiv preprint arXiv:2501.00103 (2024) 10

16. He, H., Ye, Y., Liu, J., Liang, J., Wang, Z., Yuan, Z., Wang, X., Mao, H., Wan, P., Pan, L.: Gardo: Reinforcing diffusion models without reward hacking. arXiv preprint arXiv:2512.24138 (2025) 8

17. He, Y., Yang, T., Zhang, Y., Shan, Y., Chen, Q.: Latent video diffusion models for high-fidelity long video generation. arXiv preprint arXiv:2211.13221 (2022) 2, 3

18. Ho, J., Salimans, T., Gritsenko, A., Chan, W., Norouzi, M., Fleet, D.J.: Video diffusion models. Advances in neural information processing systems 35, 8633–8646 (2022) 2, 3

19. Hong, W., Ding, M., Zheng, W., Liu, X., Tang, J.: Cogvideo: Large-scale pretraining for text-to-video generation via transformers. arXiv preprint arXiv:2205.15868 (2022) 4

20. Hong, Y., Mei, Y., Ge, C., Xu, Y., Zhou, Y., Bi, S., Hold-Geoffroy, Y., Roberts, M., Fisher, M., Shechtman, E., et al.: Relic: Interactive video world model with long-horizon memory. arXiv preprint arXiv:2512.04040 (2025) 2

21. Hu, J., Hu, S., Song, Y., Huang, Y., Wang, M., Zhou, H., Liu, Z., Ma, W.Y., Sun, M.: Acdit: Interpolating autoregressive conditional modeling and diffusion transformer. arXiv preprint arXiv:2412.07720 (2024) 4

22. Huang, X., Li, Z., He, G., Zhou, M., Shechtman, E.: Self forcing: Bridging the train-test gap in autoregressive video diffusion. arXiv preprint arXiv:2506.08009 (2025) 2, 4, 5, 8, 10, 13

23. Huang, Y., Guo, H., Wu, F., Zhang, S., Huang, S., Gan, Q., Liu, L., Zhao, S., Chen, E., Liu, J., et al.: Live avatar: Streaming real-time audio-driven avatar generation with infinite length. arXiv preprint arXiv:2512.04677 (2025) 2

24. Huang, Z., He, Y., Yu, J., Zhang, F., Si, C., Jiang, Y., Zhang, Y., Wu, T., Jin, Q., Chanpaisit, N., et al.: Vbench: Comprehensive benchmark suite for video generative models. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 21807–21818 (2024) 8

25. Jin, Y., Sun, Z., Li, N., Xu, K., Jiang, H., Zhuang, N., Huang, Q., Song, Y., Mu, Y., Lin, Z.: Pyramidal flow matching for efficient video generative modeling. arXiv preprint arXiv:2410.05954 (2024) 10

26. Kondratyuk, D., Yu, L., Gu, X., Lezama, J., Huang, J., Schindler, G., Hornung, R., Birodkar, V., Yan, J., Chiu, M.C., et al.: Videopoet: A large language model for zero-shot video generation. arXiv preprint arXiv:2312.14125 (2023) 4

27. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B., Zhang, J., et al.: Hunyuanvideo: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603 (2024) 3

28. Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P., Zhang, D., Ouyang, W.: Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470 (2025) 3, 4

29. Liu, J., Liu, G., Liang, J., Yuan, Z., Liu, X., Zheng, M., Wu, X., Wang, Q., Xia, M., Wang, X., et al.: Improving video generation with human feedback. In: The Thirty-ninth Annual Conference on Neural Information Processing Systems (2025) 7, 8

30. Lu, Y., Zeng, Y., Li, H., Ouyang, H., Wang, Q., Cheng, K.L., Zhu, J., Cao, H., Zhang, Z., Zhu, X., et al.: Reward forcing: Efficient streaming video generation with rewarded distribution matching distillation. arXiv preprint arXiv:2512.04678 (2025) 2, 4, 10

31. Ma, Y., Wu, X., Sun, K., Li, H.: Hpsv3: Towards wide-spectrum human preference score. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 15086–15095 (2025) 7, 8

32. Millon, E.: Krea realtime 14b: Real-time video generation (2025), https://github.com/krea-ai/realtime-video 4

33. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al.: Training language models to follow instructions with human feedback. Advances in neural information processing systems 35, 27730–27744 (2022) 2, 4

34. Peebles, W., Xie, S.: Scalable diffusion models with transformers. In: Proceedings of the IEEE/CVF international conference on computer vision. pp. 4195–4205 (2023) 3

35. Polyak, A., Zohar, A., Brown, A., Tjandra, A., Sinha, A., Lee, A., Vyas, A., Shi, B., Ma, C.Y., Chuang, C.Y., et al.: Movie gen: A cast of media foundation models. arXiv preprint arXiv:2410.13720 (2024) 9

36. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al.: Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300 (2024) 4

37. Shin, J., Li, Z., Zhang, R., Zhu, J.Y., Park, J., Shechtman, E., Huang, X.: Motion-stream: Real-time video generation with interactive motion controls. arXiv preprint arXiv:2511.01266 (2025) 2

38. Singer, U., Polyak, A., Hayes, T., Yin, X., An, J., Zhang, S., Hu, Q., Yang, H., Ashual, O., Gafni, O., et al.: Make-a-video: Text-to-video generation without text-video data. arXiv preprint arXiv:2209.14792 (2022) 3

39. Sun, W., Zhang, H., Wang, H., Wu, J., Wang, Z., Wang, Z., Wang, Y., Zhang, J., Wang, T., Guo, C.: Worldplay: Towards long-term geometric consistency for real-time interactive world modeling. arXiv preprint arXiv:2512.14614 (2025) 4

40. Teng, H., Jia, H., Sun, L., Li, L., Li, M., Tang, M., Han, S., Zhang, T., Zhang, W., Luo, W., et al.: Magi-1: Autoregressive video generation at scale. arXiv preprint arXiv:2505.13211 (2025) 10

41. Wallace, B., Dang, M., Rafailov, R., Zhou, L., Lou, A., Purushwalkam, S., Ermon, S., Xiong, C., Joty, S., Naik, N.: Diffusion model alignment using direct preference optimization. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 8228–8238 (2024) 4

42. Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.W., Chen, D., Yu, F., Zhao, H., Yang, J., et al.: Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314 (2025) 2, 3, 8, 10

43. Wang, W., Yang, Y.: Vidprom: A million-scale real prompt-gallery dataset for text-to-video diffusion models. Advances in Neural Information Processing Systems 37, 65618–65642 (2024) 8

44. Wang, Z., Wang, T., Zhang, H., Zuo, X., Wu, J., Wang, H., Sun, W., Wang, Z., Cao, C., Zhao, H., et al.: Worldcompass: Reinforcement learning for long-horizon world models. arXiv preprint arXiv:2602.09022 (2026) 4

45. Weissenborn, D., Täckström, O., Uszkoreit, J.: Scaling autoregressive video models. arXiv preprint arXiv:1906.02634 (2019) 4

46. Wu, C., Huang, L., Zhang, Q., Li, B., Ji, L., Yang, F., Sapiro, G., Duan, N.: Godiva: Generating open-domain videos from natural descriptions. arXiv preprint arXiv:2104.14806 (2021) 4

47. Wu, C., Liang, J., Ji, L., Yang, F., Fang, Y., Jiang, D., Duan, N.: Nüwa: Visual synthesis pre-training for neural visual world creation. In: European conference on computer vision. pp. 720–736. Springer (2022) 4

48. Xing, J., Xia, M., Zhang, Y., Chen, H., Yu, W., Liu, H., Liu, G., Wang, X., Shan, Y., Wong, T.T.: Dynamicrafter: Animating open-domain images with video diffusion priors. In: European Conference on Computer Vision. pp. 399–417. Springer (2024) 2, 3

49. Xue, Z., Wu, J., Gao, Y., Kong, F., Zhu, L., Chen, M., Liu, Z., Liu, W., Guo, Q., Huang, W., et al.: Dancegrpo: Unleashing grupo on visual generation. arXiv preprint arXiv:2505.07818 (2025) 3, 4, 8

50. Yan, W., Zhang, Y., Abbeel, P., Srinivas, A.: Videogpt: Video generation using vq-vae and transformers. arXiv preprint arXiv:2104.10157 (2021) 4

51. Yang, S., Huang, W., Chu, R., Xiao, Y., Zhao, Y., Wang, X., Li, M., Xie, E., Chen, Y., Lu, Y., et al.: Longlive: Real-time interactive long video generation. arXiv preprint arXiv:2509.22622 (2025) 1, 2, 4, 8, 9, 10, 11, 12, 13

52. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., Yang, Y., Hong, W., Zhang, X., Feng, G., et al.: Cogvideo: Text-to-video diffusion models with an expert transformer. arXiv preprint arXiv:2408.06072 (2024) 3

53. Yesiltepe, H., Meral, T.H.S., Akan, A.K., Oktay, K., Yanardag, P.: Infinity-rope: Action-controllable infinite video generation emerges from autoregressive self-rollout. arXiv preprint arXiv:2511.20649 (2025) 1, 4, 10

54. Yin, T., Gharbi, M., Zhang, R., Shechtman, E., Durand, F., Freeman, W.T., Park, T.: One-step diffusion with distribution matching distillation. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 6613–6623 (2024) 2, 4

55. Yin, T., Zhang, Q., Zhang, R., Freeman, W.T., Durand, F., Shechtman, E., Huang, X.: From slow bidirectional to fast autoregressive video diffusion models. In: Proceedings of the Computer Vision and Pattern Recognition Conference. pp. 22963–22974 (2025) 4, 10

56. Zhang, L., Cai, S., Li, M., Wetzstein, G., Agrawala, M.: Frame context packing and drift prevention in next-frame-prediction video diffusion models. arXiv preprint arXiv:2504.12626 (2025) 10, 13

57. Zhao, M., Bao, F., Li, C., Zhu, J.: Egsde: Unpaired image-to-image translation via energy-guided stochastic differential equations. Advances in Neural Information Processing Systems 35, 3609–3623 (2022) 3

58. Zhao, M., He, G., Chen, Y., Zhu, H., Li, C., Zhu, J.: Riffex: A free lunch for length extrapolation in video diffusion transformers. arXiv preprint arXiv:2502.15894 (2025) 4

59. Zhao, M., Wang, R., Bao, F., Li, C., Zhu, J.: Controlvideo: conditional control for one-shot text-driven video editing and beyond. Science China Information Sciences 68(3), 132107 (2025) 2, 3

60. Zhao, M., Zhu, H., Wang, Y., Yan, B., Zhang, J., He, G., Yang, L., Li, C., Zhu, J.: Ultravico: Breaking extrapolation limits in video diffusion transformers. arXiv preprint arXiv:2511.20123 (2025) 4

61. Zhao, M., Zhu, H., Xiang, C., Zheng, K., Li, C., Zhu, J.: Identifying and solving conditional image leakage in image-to-video diffusion model. Advances in Neural Information Processing Systems 37, 30300–30326 (2024) 2, 3

62. Zheng, K., Chen, H., Ye, H., Wang, H., Zhang, Q., Jiang, K., Su, H., Ermon, S., Zhu, J., Liu, M.Y.: Diffusionnft: Online diffusion reinforcement with forward process. arXiv preprint arXiv:2509.16117 (2025) 3, 4, 6, 7, 13, 1

63. Zheng, Z., Peng, X., Yang, T., Shen, C., Li, S., Liu, H., Zhou, Y., Li, T., You, Y.: Open-sora: Democratizing efficient video production for all. arXiv preprint arXiv:2412.20404 (2024) 2

64. Zhu, H., Zhao, M., He, G., Su, H., Li, C., Zhu, J.: Causal forcing: Autoregressive diffusion distillation done right for high-quality real-time interactive video generation. arXiv preprint arXiv:2602.02214 (2026) 1, 4, 8, 9, 10, 13

## A Hyperparameters

We provide detailed hyperparameter in Table S1.

Table S1: Comprehensive Hyperparameters for Astrolabe Training. We detail the configurations used across the model architecture, optimization, diffusion process, reinforcement learning, and streaming rollout.

<table><tr><td>Module</td><td>Hyperparameter</td><td>Value</td></tr><tr><td rowspan="2">Model &amp; Video Specs</td><td>Base Architecture</td><td>Causal Wan 2.1</td></tr><tr><td>Video Resolution (H × W)</td><td>480 × 832</td></tr><tr><td rowspan="4">LoRA Fine-Tuning</td><td>Rank (r)</td><td>256</td></tr><tr><td>Scaling Factor (α)</td><td>256</td></tr><tr><td>Dropout Rate</td><td>0.0</td></tr><tr><td>Gradient Checkpointing</td><td>True</td></tr><tr><td rowspan="7">Optimization</td><td>Hardware</td><td>48 × NVIDIA GPUs</td></tr><tr><td>Precision Mode</td><td>bf16 (Mixed Precision)</td></tr><tr><td>Optimizer</td><td>AdamW (β1=0.9, β2=0.999)</td></tr><tr><td>Learning Rate (η)</td><td>1e-5</td></tr><tr><td>Weight Decay</td><td>1e-4</td></tr><tr><td>Epsilon (ε)</td><td>1e-8</td></tr><tr><td>Max Gradient Norm</td><td>1.0</td></tr><tr><td rowspan="3">Diffusion Process</td><td>Distillation Timesteps (T)</td><td>4 (sampled from [1000, 750, 500, 250])</td></tr><tr><td>Timestep Shift</td><td>5.0</td></tr><tr><td>Forward Process Noise Level</td><td>0.7</td></tr><tr><td rowspan="6">Selective Regularization</td><td>Interpolation Strength (β)</td><td>1.0</td></tr><tr><td>KL Penalty Weight (λKL)</td><td>1e-4</td></tr><tr><td>Advantage Clip Max</td><td>5.0</td></tr><tr><td>Reward Normalization</td><td>Global Std with Per-Prompt Tracking</td></tr><tr><td>EMA Decay Rate (γ)</td><td>0.9</td></tr><tr><td>EMA Update Interval</td><td>1 step</td></tr><tr><td rowspan="3">Streaming Rollout</td><td>Window Selection Strategy</td><td>Random Choice</td></tr><tr><td>Rolling Window Size (L)</td><td>21 (Self-Forcing) / 15 (Longlive)</td></tr><tr><td>Frame Sink Size (S)</td><td>3</td></tr></table>

## B Theoretical Proofs and Analysis

We extend the theoretical foundation of DiffusionNFT $[62]$ from global, non-autoregressive continuous-time diffusion to the settings of autoregressive (AR) streaming generation and few-step distilled models. Specifically, we prove the optimality of local advantage guidance (Theorem 1), and establish a reward lower bound via selective KL penalty (Theorem 2).

## B.1 Conditional Improvement via Advantage Guidance

Theorem 1 (Conditional Improvement via Advantage Guidance). Let $C_{n}$ be the frozen context at step n, $\tilde{r}(x_{n},\mathcal{C}_{n})\in[0,1]$ the normalized advantage, and $\alpha\triangleq\alpha(x_{n}^{t},\mathcal{C}_{n})=\mathbb{E}_{\pi_{\mathrm{old}}}\left[\tilde{r}\mid x_{n}^{t},\mathcal{C}_{n}\right]$ the posterior positive probability. Define the implicit positive/negative distributions:

$$
\pi^ {+} (x _ {n} \mid \mathcal {C} _ {n}) = \frac {\tilde {r} \cdot \pi_ {\mathrm{old}}}{\mathbb {E} [ \tilde {r} ]}, \quad \pi^ {-} (x _ {n} \mid \mathcal {C} _ {n}) = \frac {(1 - \tilde {r}) \cdot \pi_ {\mathrm{old}}}{\mathbb {E} [ 1 - \tilde {r} ]}\tag{5}
$$

and the local policy loss ( $\beta > 0$ controls negative repulsion strength):

$$
\mathcal {L} _ {\mathrm{policy}} ^ {(n)} (\theta) = \mathbb {E} _ {t, x _ {n} ^ {t}} \Big [ \| v _ {\theta} - v ^ {+} \| ^ {2} + \beta \| v _ {\theta} - v ^ {-} \| ^ {2} \Big ]\tag{6}
$$

where $v^{\pm}$ are conditional flow matching targets under $\pi^{\pm}$ . Then the optimal velocity field satisfies:

$$
v _ {\theta} ^ {*} = v _ {\mathrm{old}} + \frac {1 - \alpha (1 + \beta)}{(1 + \beta) (1 - \alpha)} \big (v ^ {+} - v _ {\mathrm{old}} \big)\tag{7}
$$

which strictly shifts the local transition toward the advantage-weighted policy in the typical regime $\alpha(1+\beta)<1$ .

Proof. Since the joint distribution factorizes as $p(x_{1:N}) = \prod_{n} p(x_{n} \mid \mathcal{C}_{n})$ , the velocity field at step n is strictly conditioned on $C_{n}$ . By Bayes' theorem, the posterior decomposes as:

$$
\pi_ {\mathrm{old}} (x _ {n} ^ {0} \mid x _ {n} ^ {t}, \mathcal {C} _ {n}) = \alpha \pi^ {+} (x _ {n} ^ {0} \mid x _ {n} ^ {t}, \mathcal {C} _ {n}) + (1 - \alpha) \pi^ {-} (x _ {n} ^ {0} \mid x _ {n} ^ {t}, \mathcal {C} _ {n})\tag{8}
$$

By the law of total expectation, the baseline velocity inherits this mixture:

$$
v _ {\mathrm{old}} = \alpha v ^ {+} + (1 - \alpha) v ^ {-}\tag{9}
$$

Let $\delta^{+} = v^{+} - v_{\mathrm{old}}$ . From Eq. (9), $v^{-} - v_{\mathrm{old}} = -\frac{\alpha}{1 - \alpha}\delta^{+}$ . Substituting into the loss and writing $u = v_{\theta} - v_{\mathrm{old}}$ :

$$
\mathcal {L} = \mathbb {E} \Big [ \| u - \delta^ {+} \| ^ {2} + \beta \big \| u + \frac {\alpha}{1 - \alpha} \delta^ {+} \big \| ^ {2} \Big ]\tag{10}
$$

Setting $\partial \mathcal{L} / \partial u = 0$ :

$$
(1 + \beta) u ^ {*} = \delta^ {+} - \frac {\beta \alpha}{1 - \alpha} \delta^ {+} = \frac {1 - \alpha (1 + \beta)}{1 - \alpha} \delta^ {+}\tag{11}
$$

which yields the stated result. When $\alpha > 0$ and $\alpha(1 + \beta) < 1$ , the shift aligns with $v^{+} - v_{old}$ , pushing the model toward the high-advantage region. As $\beta \to 0$ , this degrades to standard reward-weighted regression. Thus, optimizing the local advantage strictly improves $\pi_{\theta}(x_{n} \mid \mathcal{C}_{n})$ without requiring gradients across the full trajectory.

## B.2 Performance Lower Bound with Selective Trust Region

Theorem 2 (Performance Lower Bound with Selective Trust Region). Let $\hat{R}(x)$ be the proxy reward, $R^{*}(x)$ the true preference with $|R^{*}|\leq R_{\mathrm{max}}$ , and $\mathcal{U} = \{x\mid \Delta_{\mathrm{rank}}(x) > \tau \}$ the high-uncertainty region. Assume:

\- (A3) For $x \notin U$ : $|\hat{R}(x) - R^{*}(x)| \leq \epsilon_{\mathrm{safe}}$ .
- (A4) Under $\pi_{ref}$ : $E_{\pi_{ref}}[|\hat{R}-R^{*}| \mid x \in U] \leq \epsilon_{\mathrm{risk}}$ , with $\epsilon_{risk} \gg \epsilon_{safe}$ .

Define the selective velocity MSE in U:

$$
\mathcal {L} _ {\mathrm{KL}} (\theta) = \mathbb {E} _ {x \sim \pi_ {\theta}, x \in \mathcal {U}} \int_ {0} ^ {1} \frac {\| v _ {\theta} (x _ {t} , t) - v _ {\mathrm{ref}} (x _ {t} , t) \| ^ {2}}{\sigma^ {2} (t)} d t\tag{12}
$$

Then the true reward of $\pi_{\theta}$ is lower-bounded by:

$$
\mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} ] \geq \mathbb {E} _ {\pi_ {\theta}} [ \hat {R} ] - \epsilon_ {\mathrm{safe}} - \pi_ {\theta} (\mathcal {U}) \bigl (\epsilon_ {\mathrm{risk}} + 2 R _ {\mathrm{max}} \sqrt {\mathcal {L} _ {\mathrm{KL}}} \bigr)\tag{13}
$$

Proof. Step 1: Regional decomposition.

$$
\mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} ] = \mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} \mid x \notin \mathcal {U} ] \cdot \pi_ {\theta} (\mathcal {U} ^ {C}) + \mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} \mid x \in \mathcal {U} ] \cdot \pi_ {\theta} (\mathcal {U})\tag{14}
$$

Step 2: Safe region. By (A3), $E_{\pi_{\theta}}[R^{*} \mid x \notin U] \geq E_{\pi_{\theta}}[\hat{R} \mid x \notin U] - \epsilon_{safe}$ .

Step 3: Risk region. Since (A4) holds for $\pi_{\mathrm{ref}}$ , transferring to $\pi_{\theta}$ requires bounding the distribution shift. By the TV dual representation with $|f| \leq 2R_{\max}$ :

$$
\mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} \mid \mathcal {U} ] \geq \mathbb {E} _ {\pi_ {\theta}} [ \hat {R} \mid \mathcal {U} ] - \epsilon_ {\mathrm{risk}} - 4 R _ {\mathrm{max}} \cdot D _ {\mathrm{TV}} (\pi_ {\theta} \| \pi_ {\mathrm{ref}} \mid \mathcal {U})\tag{15}
$$

Step 4: KL–TV connection. By Girsanov's theorem, the KL divergence restricted to U equals $\frac{1}{2}L_{KL}$ . Pinsker's inequality then gives:

$$
D _ {\mathrm{TV}} \leq \sqrt {\frac {1}{2} D _ {\mathrm{KL}}} = \frac {1}{2} \sqrt {\mathcal {L} _ {\mathrm{KL}}}\tag{16}
$$

Step 5: Assembly. Combining Steps 1–4 with $\pi_{\theta}(\mathcal{U}^{C}) \leq 1$ yields the stated bound.

Theoretical Insight. Unlike global KL penalties that indiscriminately constrain all exploration, Astrolabe's selective penalty acts only through the $\pi_{\theta}(\mathcal{U}) \cdot 2R_{\max}\sqrt{\mathcal{L}_{\mathrm{KL}}}$ term. In safe regions ( $x \notin \mathcal{U}$ ), the policy explores freely; the trust region activates only when $\pi_{\theta}$ drifts into the high-uncertainty region $\mathcal{U}$ , naturally balancing exploration and stability.

## C Algorithm

We provide the detailed pseudocode for the training procedures of the Astro-labe framework. Algorithm 1 outlines the core forward-process reinforcement learning pipeline, termed NFT Training with Selective KL Regularization. It details the multi-reward evaluation, uncertainty quantification via rank disagreement, and the selective application of the KL penalty to mitigate reward hacking during short-clip optimization. To scale this alignment to long-sequence generation without exceeding memory constraints, Algorithm 2 presents the Streaming Training for Long Video. This algorithm leverages a rolling KV cache and detaches historical context, applying gradient updates exclusively to local active windows while maintaining long-range temporal coherence.

## D More Qualitative Results

We present additional qualitative comparisons on 30-second long video generation under the single-prompt setting in Figures S2–S29. Qualitative comparisons showing improvements over baseline distilled models and competing methods. As shown in Figure S1, our method consistently produces higher-quality and more temporally coherent videos compared to the Krea 14B baseline $[32]$ , demonstrating that our approach yields notable improvements even when applied on top of large-scale 14B models.

![](images/12.jpg)  
Fig. S1: Qualitative comparison between Krea 14B (odd rows) and with our method (+Ours, even rows)

## E Discussion

While Astrolabe establishes a robust and memory-efficient paradigm for aligning distilled autoregressive video models, several limitations warrant further investigation.

Reliance on the Capability of Reward Models. Astrolabe fundamentally depends on the accuracy of the selected reward models. Currently, open-source video evaluation models (e.g., VideoAlign) exhibit strong proficiency in assessing short-term aesthetics and text-video alignment. However, their ability to evaluate complex physics, long-horizon causality, and multi-entity interactions in minute-scale videos remains limited. Consequently, if the reward model fails to penalize subtle temporal hallucinations in extended sequences, Astrolabe cannot explicitly correct them. Developing more robust, physics-aware reward models for long-form video represents a critical next step for the community.

Inherent Bottlenecks of the Base Architecture. As a post-training RL framework, Astrolabe excels at shifting the generation distribution toward high-reward regions and mitigating error accumulation. However, reinforcement learning cannot arbitrarily instantiate capabilities that are entirely absent from the distilled base model. For instance, if the original streaming models (e.g., Self-Forcing or LongLive) inherently lack the capacity to render highly complex spatial geometries or specific domain knowledge due to extreme distillation, our method can optimize the presentation of existing knowledge but cannot overcome the fundamental capacity ceiling of the base architecture.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 NFT Training with Selective KL Regularization
Require: Policy $\pi_{\theta}$, behavior policy $\pi_{\theta_{\text{old}}}$, KL reference $\pi_{\theta_{\text{ref}}}$; reward functions $\{R_m\}_{m=1}^M$; prompts $\mathcal{D}$; hyperparameters $\beta$, $\lambda_{\text{KL}}$, $K_{\text{max}}$, $\tau_{\text{KL}}$
Ensure: Optimized policy $\pi_{\theta}$
1: Initialize $\theta_{\text{old}} \leftarrow \theta$, $\theta_{\text{ref}} \leftarrow \theta$
2: Initialize risk buffer $\mathcal{B} \leftarrow \emptyset$, KL ratio $\rho \leftarrow \rho_0$, $k_{\text{last}} \leftarrow 0$
3: for each epoch $k$ do
4:    // Phase 1: Rollout and multi-reward evaluation
5:    Sample prompts $\{c_i\}_{i=1}^B \sim \mathcal{D}$
6:    Generate samples $\{x_0^{(i)}\}$ using $\pi_{\theta_{\text{old}}}$
7:    Compute rewards $\{r_m^{(i)} = R_m(x_0^{(i)}, c_i)\}$ for each reward model $m$
8:    Compute advantages $\{A^{(i)}\}$ from primary reward
9:    // Compute reward uncertainty via rank disagreement
10:    for each reward model $m$ do
11:    $\text{rank}_m^{(i)} \leftarrow \text{Rank}(\{r_m^{(j)}\}_{j=1}^B) \quad \triangleright$ Rank samples by reward $m$
12:    end for
13:    $\Delta_{\text{rank}}^{(i)} \leftarrow \text{rank}_{\text{primary}}^{(i)} - \frac{1}{M-1} \sum_{m \neq \text{primary}} \text{rank}_m^{(i)}$
14:    // Adaptive threshold via risk compensation
15:    $\rho \leftarrow \text{UPDATERISKRATIO}(\mathcal{B}, \{\Delta_{\text{rank}}^{(i)}\}, \rho)$
16:    $\tau \leftarrow \text{Percentile}(\{\Delta_{\text{rank}}^{(i)} | \Delta_{\text{rank}}^{(i)} \geq 0\}, 100 - 100\rho)$
17:    $\mathcal{M}^{(i)} \leftarrow \mathbb{1}[\Delta_{\text{rank}}^{(i)} &gt; \tau]$    ▷ High-uncertainty mask
18:    // Phase 2: Forward process optimization
19:    for each mini-batch ($x_0, A, \mathcal{M}$) do
20:    Sample $t \sim \mathcal{U}(\mathcal{T})$
21:    $x_t \leftarrow (1 - t)x_0 + t\epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$
22:    $v_\theta, v_{\theta_{\text{old}}}, v_{\theta_{\text{ref}}} \leftarrow \pi_\theta(x_t, t), \pi_{\theta_{\text{old}}} (x_t, t), \pi_{\theta_{\text{ref}}} (x_t, t)$
23:    // Policy loss
24:    $v^+ \leftarrow \beta \cdot v_\theta + (1 - \beta) \cdot v_{\theta_{\text{old}}}$
25:    $v^- \leftarrow (1 + \beta) \cdot v_{\theta_{\text{old}}} - \beta \cdot v_\theta$
26:    $\tilde{r} \leftarrow \text{clip}(A/A_{\text{max}})/2 + 0.5$
27:    $\mathcal{L}_{\text{policy}} \leftarrow \tilde{r} \|v^+ - x_0\|^2 + (1 - \tilde{r}) \|v^-$ - $x_0\|^2$
28:    // Selective KL: only on high-uncertainty samples
29:    $\mathcal{L}_{\text{KL}} \leftarrow \frac{1}{|\mathcal{M}|} \sum_{i:\mathcal{M}(i)=1} \|v_\theta^{(i)} - v_{\theta_{\text{ref}}}^{(i)}\|^2$
30:    $\mathcal{L} \leftarrow \mathcal{L}_{\text{policy}} + \lambda_{\text{KL}} \cdot \mathcal{L}_{\text{KL}}$
31:    Update: $\theta \leftarrow \theta - \eta\nabla_\theta\mathcal{L}$
32:    end for
33:    // Adaptive reference update based on KL divergence
34:    if $L_{KL} &gt; τ_{KL}$ or $k - k_{last} &gt; K_{max}$ then
35:    $θ_{ref} \leftarrow θ$    ▷ Reset KL reference
36:    $k_{last} \leftarrow k$
37:    end if
38:    $θ_{old} \leftarrow γ \cdot θ_{old} + (1 - γ) \cdot θ$
39: end for
</div>

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Streaming Training for Long Video
Require: Policy $\pi_{\theta}$, behavior policy $\pi_{\theta_{\text{old}}}$, KL reference $\pi_{\theta_{\text{ref}}}$; rewards $\{R_m\}$; prompts $\mathcal{D}$; window size $W$, total frames $F$
Ensure: Optimized policy $\pi_{\theta}$
1: Initialize $\theta_{\text{old}} \leftarrow \theta$, $\theta_{\text{ref}} \leftarrow \theta$, risk buffer $\mathcal{B} \leftarrow \emptyset$, $\rho \leftarrow \rho_0$
2: for each epoch $k$ do
3: // Select training window (synced across GPUs)
4: $s \leftarrow \text{SELECTWINDOW}(F, W)$, $F_{\text{req}} \leftarrow s + W$
5: // Phase 1: Efficient rollout with multi-reward
6: Sample prompts $\{c_i\}_{i=1}^B \sim \mathcal{D}$
7: Generate partial videos $\{x_0^{(i)}[0 : F_{\text{req}}]\}$ using $\pi_{\theta_{\text{old}}}$
8: Extract window: $x_{0,W}^{(i)} \leftarrow x_0^{(i)}[s : s + W]$
9: Compute rewards $\{r_m^{(i)} = R_m(x_{0,W}^{(i)}, c_i)\}$ for each model $m$
10: Compute advantages $\{A^{(i)}\}$
11: // Reward uncertainty via rank disagreement
12: for each reward model $m$ do
13: $\text{rank}_m^{(i)} \leftarrow \text{Rank}(\{r_m^{(j)}\}_{j=1}^B)$
14: end for
15: $\Delta_{\text{rank}}^{(i)} \leftarrow \text{rank}_{\text{primary}}^{(i)} - \frac{1}{M-1} \sum_{m \neq \text{primary}} \text{rank}_m^{(i)}$
16: $\rho \leftarrow \text{UPDATERISKRATIO}(\mathcal{B}, \{\Delta_{\text{rank}}^{(i)}\}, \rho)$
17: $\tau \leftarrow \text{Percentile}(\{\Delta_{\text{rank}}^{(i)} \geq 0\}, 100 - 100\rho)$
18: $\mathcal{M}^{(i)} \leftarrow \mathbb{1}[\Delta_{\text{rank}}^{(i)} &gt; \tau]$
19: // Phase 2: Window-focused optimization with selective KL
20: for each mini-batch ($x_0, A, \mathcal{M}$) do
21: Sample $t \sim \mathcal{U}(\mathcal{T})$, $x_t \leftarrow (1 - t)x_0 + t\varepsilon$
22: $v_\theta, v_{\theta_{\text{old}}}, v_{\theta_{\text{ref}}} \leftarrow \text{STREAMINGNFT}(x_t, t, s, W)$
23: Extract: $v_\theta, w, v_{\theta_{\text{old}}}, w, v_{\theta_{\text{ref}}}, w, x_0, W$
24: // Policy loss on window
25: $v^+ \leftarrow \beta \cdot v_\theta, w + (1 - \beta) \cdot v_{\theta_{\text{old}}}, w$
26: $v^- \leftarrow (1 + \beta) \cdot v_{\theta_{\text{old}}}, w - \beta \cdot v_\theta, w$
27: $\tilde{r} \leftarrow \text{clip}(A/A_{\text{max}})/2 + 0.5$
28: $\mathcal{L}_{\text{policy}} \leftarrow \tilde{r} \|v^+ - x_{0,W}\|^2 + (1 - \tilde{r}) \|v^-$ - $x_{0,W}\|^2$
29: // Selective KL on high-uncertainty samples
30: $\mathcal{L}_{\text{KL}} \leftarrow \frac{1}{|\mathcal{M}|} \sum_{i: \mathcal{M}(i)=1} \|v_\theta^*(i) - v_{\theta_{\text{ref}}, W}^{(i)}\|^2$
31: Update: $\theta \leftarrow \theta - \eta\nabla_\theta(\mathcal{L}_{\text{policy}} + \lambda_{\text{KL}}\mathcal{L}_{\text{KL}})$
32: end for
33: // Adaptive reference update
34: if $\mathcal{L}_{\text{KL}} &gt; \tau_{\text{KL}}$ or $k - k_{\text{last}} &gt; K_{\text{max}}$ then
35: $θ_{\text{ref}} \leftarrow θ, k_{\text{last}} &lt; k$
36: end if
37: $θ_{\text{old}} \leftarrow γ \cdot θ_{\text{old}} + (1 - γ) \cdot θ$
38: end for
</div>

Photorealistic closeup video of two pirate ships battling each other as they sail inside a cup of coffee.  
![](images/13.jpg)

Extreme close up of a 24 year old woman's eye blinking, standing in Marrakech during magic hour, cinematic film shot in 70mm, depth of field, vivid colors, cinematic  
![](images/14.jpg)  
Fig. S2: Qualitative comparison on long video generation (30s) under the single-prompt setting (Set 1).

A petri dish with a bamboo forest growing within it that has tiny red pandas running around.  
![](images/15.jpg)

A Chinese Lunar New Year celebration video with Chinese Dragon.  
![](images/16.jpg)  
Fig. S3: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 2).

The Glenfinnan Viaduct is a historic railway bridge in Scotland, UK, that crosses over the west highland line between the towns of Mallaig and Fort William. It is a stunning sight as a steam train leaves the bridge, traveling over the arch-covered viaduct. The landscape is dotted with lush greenery and rocky mountains, creating a picturesque backdrop for the train journey. The sky is blue and the sun is shining, making for a beautiful day to explore this majestic spot.

![](images/17.jpg)

A white cat driving in a car through a busy downtown street with tall buildings and pedestrians in the background  
![](images/18.jpg)  
Fig. S4: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 3).

An astronaut runs on the surface of the moon, the low angle shot shows the vast background of the moon, the movement is smooth and appears lightweight  
![](images/19.jpg)

Close up shot of a living flame wisp darting through a bustling fantasy market at night.  
![](images/20.jpg)  
Fig. S5: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 4).

A first-person POV shot rapidly flies towards a house's front door at 10x speed.  
![](images/21.jpg)

A giant humanoid, made of fluffy blue cotton candy, stomping on the ground, and roaring to the sky, clear blue sky behind them.  
![](images/22.jpg)  
Fig. S6: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 5).

A man standing in front of a burning building giving the 'thumbs up' sign.  
![](images/23.jpg)

humans walking into a dragon's open jaws descending into the underworld  
![](images/24.jpg)  
Fig. S7: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 6).

A chimp on the sidewalk doing a backflip on a skateboard.  
![](images/25.jpg)

A truck rolling backwards down a hill while a family chases it with balloons and cakes in their arms.  
![](images/26.jpg)  
Fig. S8: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 7).

Top view timelapse video of an artwork being drawn by hand with colored markers, the artwork shows a dragon flying over a castle  
![](images/27.jpg)

A red panda taking a bite of a pizza  
![](images/28.jpg)  
Fig. S9: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 8).

A cute golden dragon is walking like a model on stage, and the audience is clapping for him.  
![](images/29.jpg)

A female warrior rushes towards the camera, and suddenly she turns into a holographic monster.  
![](images/30.jpg)  
Fig. S10: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 9).

A man is eating salad  
![](images/31.jpg)

A car is on fire and exploding.  
![](images/32.jpg)  
Fig. S11: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 10).

A red bird transforms into a flag  
![](images/33.jpg)

A curtain transforms into a dancing girl  
![](images/34.jpg)  
Fig. S12: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 11).

a photorealistic video of a butterfly that can swim navigating underwater through a beautiful coral reef  
![](images/35.jpg)

a walking figure made out of water tours an art gallery with many beautiful works of art in different styles  
![](images/36.jpg)  
Fig. S13: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 12).

An ethereal moment as a figure is tethered to a majestic butterfly, soaring through a cosmic night filled with floating petals and vibrant colors, symbolizing the delicate balance between dreams and reality  
![](images/37.jpg)

Close-up of a majestic white dragon with pearlescent, silver-edged scales, icy blue eyes, elegant ivory horns, and misty breath. Focus on detailed facial features and textured scales, set against a softly blurred background  
![](images/38.jpg)  
Fig. S14: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 13).

a tortoise whose body is made of glass, with cracks that have been repaired using kintsugi, is walking on a black sand beach at sunset  
![](images/39.jpg)

A dynamic motion shot of a paper airplane morphing into a swan. The pointed nose becomes a graceful neck and head, wings unfolding and expanding. The camera moves around as the flat surfaces gain volume, creases softening into feathers. The tail section splits into webbed feet. The transformation finishes as the swan's plumage turns pristine white, its beak forming from the paper's final fold.  
![](images/40.jpg)  
Fig. S15: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 14).

A hot air balloon descending back to the ground.  
![](images/41.jpg)

Flying cars zoom through a futuristic cityscape, maneuvering around towering skyscrapers while lights flicker on the buildings, creating a constantly shifting pattern.  
![](images/42.jpg)  
Fig. S16: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 15).

A medieval castle overlooking a bustling renaissance fair.  
![](images/43.jpg)

A post-apocalyptic city overrun by nature, with vines covering buildings.  
![](images/44.jpg)  
Fig. S17: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 16).

A vibrant carnival buzzes with activity as people enjoy rides, play games, and admire colorful lights, the energy and excitement filling the air.  
![](images/45.jpg)

A futuristic city park features holographic art installations, with people walking through, pausing to admire the digital displays that blend seamlessly with the natural surroundings.  
![](images/46.jpg)  
Fig. S18: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 17).

People stroll along a vibrant city street, neon signs flashing and flickering overhead as cars pass by, and pedestrians weave through the bustling nightlife.  
![](images/47.jpg)

A fish driving a tiny submarine, exploring an underwater city.  
![](images/48.jpg)  
Fig. S19: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 18).

A monkey dressed as an astronaut, floating in a space station while juggling bananas.  
![](images/49.jpg)

A butterfly in a tiny race car, speeding around a track made of flowers.  
![](images/50.jpg)  
Fig. S20: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 19).

A person painting a sunset in the sky with a giant paintbrush.  
![](images/51.jpg)

A person playing a grand piano underwater in a crystal-clear lake.  
![](images/52.jpg)  
Fig. S21: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 20).

A person fishing for stars in a night sky with a glowing fishing rod.  
![](images/53.jpg)

A person playing an electric guitar made of lightning, with thunderous sound waves.  
![](images/54.jpg)  
Fig. S22: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 21).

A person holding an umbrella that turns rain into colorful confetti.  
![](images/55.jpg)

A person riding a giant tortoise through a desert of glass sand.  
![](images/56.jpg)  
Fig. S23: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 22).

A person playing a drum set made of thunderclouds, with each beat creating a lightning flash.  
![](images/57.jpg)

Two people on roller skates colliding in a rink, both spinning out of control.  
![](images/58.jpg)  
Fig. S24: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 23).

A surfer accelerating on a wave, carving through the water.  
![](images/59.jpg)

An astronaut fighting a large dinosaur  
![](images/60.jpg)  
Fig. S25: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 24).

Macro shot of a man wearing an antique diving helmet with dark glass and a jetpack walking on lava as a dragon flies behind him in the sky. Realistic style  
![](images/61.jpg)

An arc shot around a bonfire on a beach at night, with friends laughing and dancing in the flickering light.  
![](images/62.jpg)  
Fig. S26: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 25).

A zoom-out from a single person standing in the middle of a desert, revealing the expansive, empty sand dunes around them.  
![](images/63.jpg)

A pull-out from a dancer's feet moving gracefully, expanding to show the entire stage and audience.  
![](images/64.jpg)  
Fig. S27: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 26).

a toy robot wearing blue jeans and a white t shirt taking a pleasant stroll in Antarctica during a colorful festival  
![](images/65.jpg)

a woman wearing a green dress and a sun hat taking a pleasant stroll in Johannesburg South Africa during a winter storm  
![](images/66.jpg)  
Fig. S28: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 27).

an adorable kangaroo wearing purple overalls and cowboy boots taking a pleasant stroll in Mumbai India during a colorful festival  
![](images/67.jpg)

an adorable kangaroo wearing a green dress and a sun hat taking a pleasant stroll in Johannesburg South Africa during a colorful festival  
![](images/68.jpg)  
Fig. S29: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 28).