# 视频模型可以通过可验证奖励进行推理

朱廷辉 $^{♠}$ 张胜 $^{♣}$ 黄耀云 $^{\heartsuit}$ 宋塞莱娜 $^{♦}$ 温小飞 $^{♠}$ 李远凯 $^{♠}$ 潘浩丰 $^{♣}$ 陈木昊 $^{♠}$ 加州大学戴维斯分校 ◆ 微软研究院 $^{\heartsuit}$ 南加州大学 $^{\diamond}$ 加州大学圣克鲁斯分校 {thuzhu, muhchen}@ucdavis.edu shezhan@microsoft.com 项目页面: https://darthzhu.github.io/VideoRLVR-page/

## 摘要

视频扩散模型在感知真实性和时间一致性方面取得了快速进展，但其主要仍然优化于可行生成而非可验证推理。这个限制在生成的视频必须满足明确的空间、时间或逻辑约束的任务中尤为显著。受可验证奖励强化学习（RLVR）在面向推理的语言模型中的作用启发，我们提出了VideoRLVR，这是一种优化视频扩散模型的实用方案，采用基于规则的反馈。VideoRLVR将视频推理表述为可验证视觉轨迹的生成，包含一个SDE-GRPO优化主干、密集分解奖励和早期步聚焦策略以实现高效训练。早期步聚焦策略将策略优化限制在早期去噪阶段，减少训练延迟约40%，同时保持性能。我们在Maze、FlowFree和Sokoban这三个具有客观成功标准的程序生成领域评估了VideoRLVR。在这些任务中，VideoRLVR始终优于监督微调基线，密集分解奖励在低成功率设置中尤为重要。我们的强化学习优化模型在这些可验证推理基准和跨领域基准上也超越了评估的专有和开源视频生成模型。这些结果表明，可验证的强化学习可以将视频模型从感知模仿推动至更可靠的符合规则的视觉推理。

## 1 引言

最近，大语言模型（LLMs）的进展重新定义了生成模型的角色，从内容生产者转变为越来越强大的推理系统 $[11, 33, 6]$。这一转变背后的一个关键直觉是模型可以通过生成中间状态而不仅仅是最终答案来外化问题解决过程。这 raises a natural question for video generation: 如果语言模型能够通过词元序列进行推理，那么视频模型是否也能通过帧序列进行推理？视频为这一想法提供了一个有吸引力的基础，其中每一帧可以表示在目标导向过程中一个中间视觉状态。在导航 $[7]$、拼图解决 $[14]$ 和具身规划 $[28]$ 等领域中，生成的视频因此可以被视为不仅仅是运动合成，而是一个有时间顺序的视觉状态链 $[40]$，它编码了视觉推理轨迹。

尽管有这种潜力，当前的视频扩散模型仍主要针对感知质量、时间一致性和合理运动进行优化 $[13, 46, 37]$。虽然大规模视频模型已经开始显现出视觉推理的迹象 $[40, 12, 38]$，但在标准训练目标下，这些能力仍然难以可靠地引出和验证。核心挑战在于感知合理性与客观正确性之间的错配。对真实标注视频的监督微调（SFT）可以教会模型有效轨迹的视觉形式，但并不直接优化采样输出的正确性。因此，模型可能模仿类似解决方案的模式，却未能满足使这些解决方案有效的基本规则 $[9, 29]$。这表明一个类比，即以推理为导向的大语言模型，其中预训练提供广泛的生成能力，SFT 教授推理轨迹的格式，而带可验证奖励的强化学习（RLVR）是优化客观正确性所必需的第三个阶段，如图1所示。

![](images/1.jpg)  

Figure 1: Evolution towards verifiable video reasoning. Top: Comparison between perception-focused generation and reasoning-intensive tasks. Bottom: We introduce VideoRLVR, the missing puzzle in the training paradigm for video reasoning models.

在本研究中，我们介绍了VideoRLVR，一种将可验证奖励应用于视频模型的强化学习系统方案。我们的框架具有三个主要组件。首先，我们采用SDE-GRPO优化主干网络$[24]$来优化流匹配视频模型。其次，我们提出了一种早期步骤聚焦策略，以提高视频强化学习的效率。该策略不再对整个去噪轨迹应用随机探索和反向传播，而是将优化集中在早期去噪阶段，因为粗略结构和长程规划在此时已被大致确定$[39]$。最后，我们设计了密集分解奖励，将稀疏任务成功拆分为可验证的结构组件，即使在完全成功的情况较少时，也能提供有意义的反馈。为获取密集奖励信号，我们通过生成解轨迹与基于规则的规划器相结合，并将每个逻辑过渡与视频帧序列对齐，构建了可验证的视频推理数据。

我们在一个针对基于规则的验证设计的多任务套件上评估了我们的RLVR配方，包括Maze、FlowFree和Sokoban。实验结果表明，VideoRLVR在视频推理方面的表现超越了监督模仿。在所有三个领域中，经过强化学习优化的模型始终实现了比用于初始化训练的SFT检查点更高的成功率，分别在Maze、FlowFree和Sokoban上获得了6.1%、5.5%和3.2%的提升。与持续的监督训练相比，VideoRLVR在更困难的任务上获得了更大的收益，表明可验证的奖励提供了超出模仿本身可以捕捉的优化信号。我们进一步在VBVR的域外划分上评估了VideoRLVR，在这里VideoRLVR显示出超越训练领域的迁移改进。我们的消融实验进一步表明，在低成功率领域，密集分解奖励至关重要，而早期步骤集中策略使训练时间减少了约40%，同时保持几乎相同的性能。最后，VideoRLVR在我们的可验证推理基准测试中超越了多种专有和开源视频生成模型，表明有针对性的可验证强化学习可以显著提高生成视觉轨迹的逻辑正确性。

## 总结来说，我们的贡献如下：

1. 我们提出了VideoRLVR，这是一种强化学习框架，通过可验证的奖励来优化视频扩散模型，包括密集分解的奖励函数，以提供有关规则可验证视觉轨迹的信息反馈。 2. 我们提出了一个可扩展的训练管道，该管道结合了基于规则的轨迹生成、SDE-GRPO优化及早步聚焦策略，将训练时间减少约40%，同时保留性能。 3. 我们展示了VideoRLVR在Maze、FlowFree和Sokoban上优于监督微调以及竞争性的专有和开源视频生成模型，同时在VBVR上也表现出改善的领域外迁移能力。

## 2 相关工作

用于扩散和流匹配模型的强化学习。强化学习越来越多地用于将扩散和基于流的生成模型与人类偏好、感知目标和特定任务奖励对齐 $[43]$。之前的研究将去噪建模为一个顺序决策过程，并应用策略梯度或偏好优化方法来改进文本到图像和视频生成 $[2, 8, 36]$。对于流匹配模型，近期的方法通过引入随机过渡或替代偏好目标来解决常微分方程采样的确定性特征，从而实现似然比或GRPO风格的优化 $[24, 44, 5, 27]$。其他扩展将这些思想应用于视频或具身目标 $[1, 25]$。然而，现有工作优化的感知或基于偏好的标准如美学、文本呈现、图像保真度、几何一致性或运动质量 $[21, 22]$。相比之下，我们的工作研究用于可验证视频推理的强化学习，其中奖励是根据客观任务规则计算的，成功程度依赖于生成视觉轨迹的逻辑正确性。

视频生成模型中的推理。近期的研究开始探讨视频生成模型是否可以作为推理系统，而不仅仅是视觉合成器。大规模视频模型在视觉难题和顺序预测任务上展现出了新兴能力，这促使人们认为视频生成可以被解释为一系列视觉状态或“帧链”。基准测试工作进一步评估视频模型在需要时间一致性、空间规划或规则满足等以推理为导向的任务上的表现。其他研究将视频模型分析为世界模拟器或物理推理者，强调了它们在捕捉因果和物理结构方面的潜力与局限。这些研究表明视频模型可能包含有用的视觉推理先验，但也显示出标准生成目标并不能可靠地产生规则正确的轨迹。我们的工作通过直接优化视频模型以实现可验证的奖励，使用基于规则的成功标准，而不仅仅依赖于监督模仿或零样本生成，来填补这一空白。 可验证奖励的强化学习和推理模型。使用可验证奖励的强化学习在以推理为导向的语言模型的最近进展中发挥了重要作用。在这些环境中，模型根据目标正确性信号（如数学等值、可执行代码测试或基于规则的验证）获得奖励，而不仅仅是依赖人类的偏好判断。这种范式具有吸引力，因为它在结果可以被自动检查时提供了可扩展的监督，这有助于开发新兴行为，如搜索和回溯。我们的工作将这种训练从语言输出扩展到视频轨迹。虽然文本推理通常通过最终答案的正确性来验证，但视频推理则需要对视觉、时间和过程约束进行轨迹级验证。我们研究了可验证的强化学习如何在这些标准下优化视频扩散模型。

## 3 问题表述

视频推理中的RLVR。根据[40]，我们将视频推理形式化为一个条件生成任务，其中模型生成一个视觉状态的时间序列，其转变和终态可以与任务特定规则进行核对。给定初始图像 $I_{0}$ 和文本指令 T，令 $c = (I_{0}, T)$ 表示条件输入。模型生成一个视频 $V = \{I_{0}, I_{1}, \ldots, I_{F-1}\}$，其中 F 是帧数。与标准视频合成主要评估感知质量和时间一致性不同，视频推理要求生成的序列满足任务特定的正确性标准。这种阐述使我们能够将视频生成视为在初始状态和指令的条件下寻找有效视觉轨迹的过程。

视频生成作为马尔可夫决策过程。为了将强化学习应用于流匹配视频生成，我们将逆去噪过程表述为潜变量上的马尔可夫决策过程（MDP）。该MDP是在去噪步骤上定义的，而不是推理步骤，其中奖励是在最终视频解码后计算的。在去噪步骤 $k \in \{1, \ldots, K\}$ 时，状态是噪声级别 $t_k$ 下的噪声视频潜变量 $x_{t_k}$，而动作是模型速度预测 $\hat{v}_{\theta}(x_{t_k}, t_k, c)$，该预测决定下一个潜变量的均值更新。在常微分方程（ODE）求解器下，转移由 $x_{t_{k+1}} = x_{t_k} + (t_{k+1} - t_k)a_k$ 给出。在最后的去噪步骤后，解码的视频 $V$ 收到由验证器衍生的奖励 $R(\mathbf{V}, c)$。该表述中的一个基本挑战是，标准的流匹配使用确定性的ODE求解器，使其成为初始噪声 $x_{1}$ 的确定性函数。在这种确定性求解器下，下一个潜变量是 $(x_{t_{k}}, c)$ 的确定性函数，从而没有可处理的随机转移密度 $\pi_{\theta}(x_{t_{k+1}} \mid x_{t_{k}}, c)$ 用于似然比策略梯度。在第4节中，我们通过采用基于随机微分方程（SDE）的表述来解决这个问题，以引入与流匹配生成兼容的随机转移。任务。为了在不同的推理领域评估 VideoRLVR，我们在三个规则可验证的视觉推理领域上实例化我们的框架：迷宫、无流和推箱子。我们选择这些任务是因为它们满足三个特性：1）解决方案的正确性可以通过基于规则的验证器检查，2）可以生成大规模的训练和测试实例，3）任务涵盖不同层次的推理复杂性。迷宫主要测试在显式障碍约束下的空间连通性，无流需要全局一致的非重叠路径连通性和隐式约束，而推箱子则引入了物体交互、不可逆转的转移和较长的推理周期。

## 4 RLVR 视频推理模型的配方

我们提出了 VideoRLVR，一种针对视频模型优化的系统性方法，具有可验证的奖励。该方法由三个组成部分构成：1) SDE-GRPO 优化主干；2) Early-Step Focus 优化策略；3) 密集分解奖励的设计与获取。

## 4.1 用于视频推理的SDE-GRPO

GRPO [32] 通过估计样本输出组的相对优势而不需要训练单独的评论员，使其非常适合可验证的奖励设置。然而，标准的流匹配模型使用确定性的常微分方程（ODE）采样器生成样本，这不提供在去噪步骤上可处理的随机转移密度。遵循 Flow-GRPO [24]，我们将确定性的去噪动态转化为具有高斯对数概率的随机转移。随机去噪转移。对于离散的去噪调度 $\{t_k\}_{k=1}^K$，随机微分方程（SDE）公式定义了一个高斯转移：

$$
\pi_ {\theta} (x _ {t _ {k + 1}} \mid x _ {t _ {k}}, c) = \mathcal {N} \big (x _ {t _ {k + 1}}; \mu_ {\theta} (x _ {t _ {k}}, t _ {k}, c), \sigma_ {k} ^ {2} \mathbf {I} \big),\tag{1}
$$

其中 $\mu_{\theta}(x_{t_k}, t_k, c)$ 是模型引起的均值更新，而 $\sigma_k^2$ 是 SDE 转换方差。这种随机转换使得闭式对数概率和似然比策略梯度成为可能。GRPO 目标。对于每个条件，给定一组 G 个采样视频，我们计算验证者导出的奖励，并在组内标准化以获得优势 $A_{i}$ 。对于每个样本 i 和去噪步骤 k，我们计算维度标准化的对数比：

$$
\log \rho_ {i, k} = \log \frac {\pi_ {\theta} (x _ {t _ {k + 1}} ^ {(i)} \mid x _ {t _ {k}} ^ {(i)} , c _ {i})}{\pi_ {\mathrm{old}} (x _ {t _ {k + 1}} ^ {(i)} \mid x _ {t _ {k}} ^ {(i)} , c _ {i})} = - \frac {1}{2 \sigma_ {k} ^ {2}} \cdot \frac {1}{D} \sum_ {d = 1} ^ {D} \left[ \left(x _ {t _ {k + 1}} ^ {(i)} - \mu_ {\theta} ^ {(i, k)}\right) _ {d} ^ {2} - \left(x _ {t _ {k + 1}} ^ {(i)} - \mu_ {\mathrm{old}} ^ {(i, k)}\right) _ {d} ^ {2} \right],\tag{2}
$$

其中 $\mu_{\theta}^{(i,k)} = \mu_{\theta}(x_{t_k}^{(i)}, t_k, c_i)$，$\mu_{\mathrm{old}}^{(i,k)} = \mu_{\mathrm{old}}(x_{t_k}^{(i)}, t_k, c_i)$，$D$ 为潜在元素的数量。策略损失采用 PPO 风格的裁剪：

$$
\mathcal {L} _ {\text { policy }} = - \mathbb {E} _ {i, k} \left[ \min \left(\rho_ {i, k} A _ {i}, \operatorname{clip} (\rho_ {i, k}, 1 - \varepsilon , 1 + \varepsilon) A _ {i}\right) \right].\tag{3}
$$

我们还通过闭式KL惩罚对策略进行额外的正则化，以应对参考模型：

$$
\mathcal {L} _ {\mathrm{KL}} = \mathbb {E} _ {k} \left[ \frac {1}{D} \frac {\| \mu_ {\theta} - \mu_ {\mathrm{ref}} \| _ {2} ^ {2}}{2 \sigma_ {k} ^ {2}} \right].\tag{4}
$$

最终目标为 $L_{VideoRLVR} = L_{policy} + \beta L_{KL}$，其中 $\beta$ 控制正则化的强度。

## 4.2 高效视频强化学习的早期步骤聚焦

视频强化学习相比文本强化学习成本显著更高，因为每次推演需生成并反向传播高维时空潜变量。因此，所有 K 次去噪步骤的完整 SDE-GRPO 更新会产生巨大的内存和时间开销。然而，并非所有去噪步骤对推理目标的贡献相同。早期高噪声步骤主要负责粗略布局、物体放置和长距离结构，而后期低噪声步骤则主要细化局部外观并将生成内容整合到特定的视觉轨迹中。基于这一观察，我们引入了早期步骤聚焦。在强化学习优化过程中，我们对生成和奖励评估采样完整的去噪轨迹，但将随机扰动、对数概率计算和梯度反向传播限制在前 L < K 次去噪步骤。这形成了一种高效的探索-利用权衡：早期的去噪步骤接收随机扰动和策略梯度更新以进行高层次推理，而后期步骤则保持生成先验并细化视觉细节。策略损失变为：

$$
\mathcal {L} _ {\mathrm{ESF}} = - \mathbb {E} _ {i, k \leq L} \left[ \min \left(\rho_ {i, k} A _ {i}, \operatorname{clip} (\rho_ {i, k}, 1 - \varepsilon , 1 + \varepsilon) A _ {i}\right) \right] + \beta \mathcal {L} _ {\mathrm{KL}} ^ {k \leq L}.\tag{5}
$$

在我们的实验中，我们使用 K = 20 个去噪步骤和 L = 10 个早期步骤。这在保留推理性能的同时，将训练延迟减少了约 40%，这表明早期去噪阶段承载了大部分与奖励相关的结构信号。

## 4.3 可验证的奖励设计与获取

VideoRLVR的一个关键要求是生成的视频能够被自动解析和评估。现有的视频推理数据集$[45, 38]$通常缺乏研究视频推理的RLVR所需的规模、任务多样性或细粒度的难度变化。我们使用基于规则的规划器合成任务实例，这些规划器会采样初始配置，通过有效的行动序列解决该配置，并将生成的状态轨迹呈现为视频。对于每条轨迹，我们保留环境元数据，例如网格布局、终点位置、物体状态和目标条件，这些数据用于自动验证和奖励计算。每个离散的环境动作都映射到一个唯一的帧转换$I_{f} \rightarrow I_{f+1}$，使得生成的视频可以直接解释为推理轨迹。具体的任务生成细节在A节中提供。根据数据整理过程中的元数据，我们现在能够将任务规则转换为密集奖励信号。我们不是仅使用一个二元成功奖励信号，而是将每个任务分解为结构组件，测量朝向有效解决方案的部分进展。这在低成功率领域尤其重要，因为大多数采样的视频获得零奖励，因此在GRPO组内几乎没有变化。任务感知奖励函数。我们使用任务感知奖励函数进行异构领域的联合训练。对于每个条件输入$c$，调度器识别任务$\mathcal{T}(c) \in \{\text{Maze}, \text{FlowFree}, \text{Sokoban}\}$并使用相应的奖励评估生成的视频：

$$
R (\mathbf {V}, c) = R _ {\mathcal {T} (c)} (\mathbf {V}, c).\tag{6}
$$

这允许在保持特定任务验证标准的同时进行混合任务强化学习批次。密集奖励公式。对于每个任务，我们将全局目标分解为可测量的基于规则的组成部分：\- 迷宫。我们将奖励定义为：$R_{\text{maze}} = R_{\text{conn}} \cdot R_{\text{wall}}$，其中 $R_{\text{conn}}$ 测量起点到目标的路径连通性，$R_{\text{wall}}$ 则对违反墙壁的行为进行惩罚。与加法公式相比，乘法形式通过仅对同时满足连通性和墙壁一致性的轨迹分配高分，从而在GRPO组内产生更明显的奖励区分，提供更具信息性的相对优势。

\- FlowFree. 我们结合了四个结构指标：$R_{\text{ff}} = \lambda_{\text{valid}} R_{\text{valid}} + \lambda_{\text{pres}} R_{\text{pres}} + \lambda_{\text{conn}} R_{\text{conn}} + \lambda_{\text{fill}} R_{\text{fill}}$，其中 $R_{\text{valid}}$ 测量端点到端点路径的有效性，$R_{\text{pres}}$ 测量给定端点的保护，$R_{\text{conn}}$ 测量4连通颜色区域，$R_{\text{fill}}$ 测量有效路径颜色的网格覆盖情况。权重 $\lambda_{\text{valid}}, \lambda_{\text{pres}}, \lambda_{\text{conn}}, \lambda_{\text{fill}}$ 平衡了这些组件的相对重要性。在我们的实验中，它们分别设置为0.15、0.35、0.30和0.20。 \- Sokoban. 我们使用最终状态和过程有效性的奖励组合：$R_{\mathrm{sok}} = \lambda_{\mathrm{state}} R_{\mathrm{state}} + \lambda_{\mathrm{proc}} R_{\mathrm{proc}}$，其中 $R_{\mathrm{state}}$ 测量盒子在目标单元格上的放置情况，$R_{\mathrm{proc}}$ 测量符合Sokoban移动规则的有效过渡的比例。权重 $\lambda_{\mathrm{state}}$ 和 $\lambda_{\mathrm{proc}}$ 平衡最终状态的正确性和过程的有效性。在所有实验中，我们使用 $\lambda_{\mathrm{state}} = \lambda_{\mathrm{proc}} = 0.5$。

## 5 实验

在本节中，我们从两个角度评估VideoRLVR。首先，我们在三个可验证推理领域（迷宫、FlowFree和仓库番）中与监督微调和竞争性视频生成基线进行比较。然后，我们利用VBVR的域外拆分测试训练域以外的迁移能力。这些实验共同评估可验证强化学习在域内基于规则的正确性和域外视觉推理行为方面是否有所改善。

Table 1: Comparison of our method with other baselines. We report Precision (Prec), Recall (Rec), F1, and Success Rate (SR). Bold indicates the best and underlined indicates second best.

<table><tr><td rowspan="2">Model</td><td colspan="4">Maze</td><td colspan="4">FlowFree</td><td colspan="4">Sokoban</td></tr><tr><td>Prec</td><td>Rec</td><td>F1</td><td>SR</td><td>Prec</td><td>Rec</td><td>F1</td><td>SR</td><td>Prec</td><td>Rec</td><td>F1</td><td>SR</td></tr><tr><td colspan="13">Proprietary Models</td></tr><tr><td>Sora 2</td><td>15.8</td><td>17.2</td><td>16.5</td><td>3.1</td><td>10.8</td><td>5.1</td><td>5.8</td><td>0.0</td><td>8.5</td><td>4.8</td><td>5.4</td><td>0.0</td></tr><tr><td>Kling V3</td><td>24.8</td><td>15.7</td><td>19.2</td><td>23.5</td><td>18.8</td><td>2.7</td><td>4.7</td><td>0.0</td><td>5.7</td><td>2.7</td><td>3.7</td><td>0.0</td></tr><tr><td>Veo 3.1</td><td>22.8</td><td>18.1</td><td>20.2</td><td>26.0</td><td>23.9</td><td>4.7</td><td>7.5</td><td> $\underline{4.0}$ </td><td>22.2</td><td>6.0</td><td>9.4</td><td>0.0</td></tr><tr><td colspan="13">Open-Source Models</td></tr><tr><td>CogVideoX1.5</td><td>13.3</td><td>10.8</td><td>11.9</td><td>0.0</td><td>18.7</td><td>2.2</td><td>3.9</td><td>0.0</td><td>3.2</td><td>0.3</td><td>0.5</td><td>0.0</td></tr><tr><td>HunyuanVideo</td><td>17.3</td><td>11.4</td><td>13.8</td><td>2.2</td><td>12.5</td><td>2.9</td><td>4.8</td><td>0.0</td><td>8.2</td><td>2.7</td><td>3.2</td><td>0.0</td></tr><tr><td>Wan2.2-TI2V-5B</td><td>18.3</td><td>12.2</td><td>14.6</td><td>0.0</td><td>17.4</td><td>2.0</td><td>3.4</td><td>0.0</td><td>4.1</td><td>0.7</td><td>1.0</td><td>0.0</td></tr><tr><td colspan="13">SFT Models</td></tr><tr><td>Wan-R1</td><td>20.9</td><td>65.6</td><td>31.7</td><td>31.9</td><td>20.9</td><td>3.6</td><td>6.1</td><td>0.0</td><td>7.7</td><td>2.1</td><td>3.3</td><td>0.0</td></tr><tr><td>VBVR-Wan2.2</td><td>62.7</td><td>77.8</td><td>69.4</td><td>60.8</td><td>17.9</td><td>5.6</td><td>8.5</td><td>1.7</td><td>16.2</td><td>1.7</td><td>3.1</td><td>0.0</td></tr><tr><td>SFT Epoch 5</td><td>80.2</td><td>83.0</td><td>81.6</td><td>66.1</td><td>42.8</td><td>42.2</td><td>42.4</td><td>2.4</td><td>33.6</td><td>11.9</td><td>17.6</td><td> $\underline{2.9}$ </td></tr><tr><td>SFT Epoch 10</td><td>80.4</td><td>85.1</td><td>82.7</td><td> $\underline{69.0}$ </td><td>43.1</td><td>42.5</td><td>42.8</td><td>2.5</td><td>32.8</td><td>11.6</td><td>17.1</td><td>2.7</td></tr><tr><td colspan="13">RL Model</td></tr><tr><td>VideoRLVR</td><td>82.1</td><td>86.9</td><td>84.4</td><td> $\underline{72.2}$ </td><td>44.3</td><td>43.8</td><td>44.0</td><td> $\underline{7.9}$ </td><td>34.0</td><td>12.5</td><td>29.4</td><td> $\underline{6.1}$ </td></tr></table>

## 5.1 实验设置

数据集。我们在三个程序生成的推理领域的多任务套件上进行训练和评估：迷宫、FlowFree 和推箱子。为了防止模型对特定视觉特征的过拟合，我们在数据集中应用了多样的颜色主题，鼓励模型依赖结构不变性。每个样本由一幅输入图像、一条任务指令和一段 $480 \times 832$ 分辨率的81帧真实视频组成。总训练数据集包含30,000个样本（每个任务10,000个样本）。对于测试集，我们保留了一组3,000个样本（每个任务1,000个样本），这些样本是用不重叠的随机种子生成的。数据集构建的详细信息见B.1节。 基础模型和SFT基准。我们使用Wan2.2-TI2V-5B [37]，一个最先进的视频生成模型，作为我们的基础模型。它以 $480 \times 832$ 的分辨率生成 $F = 81$ 帧。我们首先通过在真实解决视频上训练模型，使用标准流匹配目标来建立一个SFT基准。这个SFT检查点为模型提供必要的感知和结构先验，作为RL优化的初始策略和参考策略 $\pi_{\mathrm{ref}}$。 基准。为了评估我们方法的有效性，我们将我们的模型与竞争性的专有和开源视频生成基准进行比较。对于专有模型，我们使用 Sora 2 [30]、Kling V3 [20] 和 Veo 3.1 [40]。对于开源模型，我们与 Wan2.2-TI2V-5B [37]、CogVideoX1.5-5B-I2V [13] 和 HunyuanVideo-I2V [41] 进行比较。我们还与专门的基于SFT的视频推理模型进行比较，包括 Wan-R1 [45] 和 VBVR-Wan2.2 [38] 。Wan-R1 采用与我们相同的基础模型，并在迷宫和推箱子领域上进行训练，使用LoRA [15] 。VBVR-Wan2.2 利用 Wan2.2-I2V-A14B [37] 并在VBVR数据集上使用LoRA进行训练。 训练配置。我们以学习率 $1 \times 10^{-5}$ 训练SFT基准5个轮次。对于VideoRLVR，我们从SFT检查点初始化，并在相同的训练集上训练1个轮次，使用SDE-GRPO作为优化骨架。我们使用组大小 G = 16，T = 20 的去噪步骤，学习率 $5 \times 10^{-6}$ ，以及KL系数 $\beta = 0.04$ 。遵循4.2节中的Early-Step Focus策略，反向传播和SDE注入限制在去噪轨迹的前L = 10步骤中。所有训练实验均在8个NVIDIA B200 GPU上进行。 评估。我们使用两组互补的评估指标对结果进行评估：1) 轨迹对齐指标，包括精确度（Prec）、召回率（Rec）和F1，这些指标测量与参考解决方案在像素、单元或动作级别的对齐程度；2) 符号成功率，验证视频是否符合基本任务规则。评估细节见B.2节。

## 5.2 主要结果

表1将VideoRLVR与监督基线和竞争性视频生成模型进行了比较，使用我们的可验证推理基准。RLVR始终优于监督基线。VideoRLVR在所有三个推理领域均取得了一致的提升。与用于初始化强化学习的SFT第5个训练周期检查点相比，VideoRLVR在迷宫（Maze）任务上的成功率提高了6.1%，在流量自由（FlowFree）任务上提高了5.5%，在推箱子（Sokoban）任务上提高了3.2%。值得注意的是，VideoRLVR的表现显著超越了近期最先进的闭源模型在视觉推理任务上的表现，验证了可验证强化学习在通用视频预训练在复杂逻辑任务上仍显不足的领域中的有效性。在高复杂度任务中的优越扩展性能。为了隔离RLVR相对于扩展监督学习的具体优势，我们评估了一个更强的SFT基线（SFT第10个训练周期），代表在相同的第5个训练周期检查点上进行进一步监督训练的结果。正如表1和图2所示，随着任务难度的增加，VideoRLVR比持续的SFT更具鲁棒性。在迷宫领域，RLVR在SFT第10个训练周期检查点上建立了3.2%的优势，并且在迷宫规模增大时表现出更少的性能下降。在流量自由（FlowFree）任务中，VideoRLVR比SFT第10个训练周期提高了5.4%，而持续的SFT对第5个训练周期检查点几乎没有改进。在推箱子（Sokoban）任务中，持续的SFT轻微降低了性能，而VideoRLVR比SFT第10个训练周期提高了3.4%。这些趋势表明，可验证奖励提供了一种优化信号，而这种信号并未被额外的模仿训练单独捕捉。

![](images/2.jpg)  

Figure 2: Success rate of different grid size for maze. n represents the number of samples falling into this range

## 5.3 与大语言模型的比较

为了确定我们的推理领域是否可以仅通过语言推理来解决，我们对前沿的大语言模型在迷宫任务上进行了基准测试。表2展示了最先进模型的结果，包括GPT-5.5 Pro和Gemini 3.1 Pro，与我们的RLVR优化视频模型进行了对比。尽管这些大语言模型在文本领域展现出复杂的推理能力，但在迷宫任务中却表现出明显的性能下降。这一差异凸显了表示瓶颈：大语言模型必须在迷宫的词元化渲染上进行推理，而我们的video模型则直接在视觉潜在空间中运作，该空间本质上保留了复杂视觉推理所需的视觉拓扑关系。这些结果表明，对于视觉推理，直接生成和优化视觉轨迹可能比仅通过语言词元表示解决任务更为有效。

Table 2: Comparison with LLMs on maze tasks.

<table><tr><td rowspan="2">Model</td><td colspan="4">Maze</td></tr><tr><td>Prec</td><td>Rec</td><td>F1</td><td>SR</td></tr><tr><td>GPT 4o</td><td>11.7</td><td>13.0</td><td>12.3</td><td>0.0</td></tr><tr><td>GPT 5.5 Pro</td><td>76.0</td><td>70.1</td><td>72.9</td><td>66.0</td></tr><tr><td>Gemini 2.5 Flash</td><td>11.2</td><td>10.5</td><td>10.9</td><td>0.0</td></tr><tr><td>Gemini 3.1 Pro</td><td>26.8</td><td>27.0</td><td>26.9</td><td>23.0</td></tr><tr><td>VideoRLVR</td><td>82.1</td><td>86.9</td><td>84.4</td><td>72.2</td></tr></table>

## 5.4 OOD 结果

为了评估 VideoRLVR 是否能够超越训练领域进行迁移，我们在 VBVR 的域外分割上测试了我们的模型 [38]。该基准涵盖多个推理类别，因此提供了一个更广泛的测试，以确定 VideoRLVR 是否改进了超越 Maze、FlowFree 和 Sokoban 的一般视频推理行为。如表 3 所示，VideoRLVR 在 5B 基线之上有显著提升，将平均得分从 26.2 提高到 60.2，在所有 VBVR-OOD 类别中均有增益。VideoRLVR 的表现也与更大的 14B VBVR-Wan2.2 模型相竞争，尽管使用了更小的 5B 主干和更少的训练数据，但仍达到了类似的平均得分。这些结果表明，VideoRLVR 学习了可迁移的视觉推理能力，能够超越生成的训练任务进行泛化。

Table 3: OOD evaluation on VBVR. We report average performance and category-wise scores on the VBVR-OOD split.

<table><tr><td>Model</td><td>Avg.</td><td>Abst.</td><td>Know.</td><td>Perc.</td><td>Spat.</td><td>Trans.</td></tr><tr><td colspan="7">5B Models</td></tr><tr><td>CogVideoX1.5</td><td>26.2</td><td>28.1</td><td>23.5</td><td>25.0</td><td>25.4</td><td>28.2</td></tr><tr><td>VideoRLVR</td><td>60.2</td><td>65.5</td><td>62.0</td><td>59.7</td><td>58.8</td><td>58.2</td></tr><tr><td colspan="7">14B Models</td></tr><tr><td>Wan2.2-I2V-A14B</td><td>32.9</td><td>40.5</td><td>30.8</td><td>34.3</td><td>23.6</td><td>30.7</td></tr><tr><td>VBVR-Wan2.2</td><td>61.0</td><td>76.8</td><td>57.2</td><td>54.7</td><td>61.8</td><td>61.5</td></tr></table>

## 6 分析

在本节中，我们分析了 VideoRLVR 的主要组件，包括 GRPO 组大小、早期步骤关注、KL 正则化、密集奖励设计以及定性生成行为。

## 6.1 消融研究

组大小的影响。在GRPO中，组大小G会影响组相对优势估计的稳定性。我们在迷宫推理领域中研究该超参数的影响，如图3所示。我们的结果表明，性能随组大小呈正相关，主要由于奖励分布统计的稳定性。尽管奖励的期望样本标准差是策略多样性的一个特性，但小组大小（例如，$G \leq 4$）会对该值提供噪声大且常常有偏的估计。这导致优势计算中出现显著波动，因为小组平均值未能准确代表当前策略的性能水平。将组大小增加到$G = 16$为估计相对优势提供了更稳定的比较集，从而提高了我们实验中的训练稳定性。然而，我们观察到超过此点后收益递减。此外，由于视频生成仍然是一个重要的计算瓶颈，增加G会导致推演时间和显存开销线性增加。因此，我们将G设为16，以在优势估计稳定性与计算成本之间取得实际平衡。

![](images/3.jpg)  

Figure 3: Scaling results with group size.

早期聚焦策略。为了验证我们的早期聚焦策略的有效性，我们在迷宫领域进行了一项对照实验。我们将总推理预算固定为 T = 20 个去噪步骤，并比较在整条轨迹（L = 20）与前 L = 10 步中计算梯度和噪声注入时的推理性能。如表4所示，成功率和 F1 分数几乎没有变化，而训练时间大幅减少。这表明早期去噪步骤携带了大量与奖励相关的视觉推理结构信号。由于后期去噪步骤主要负责局部纹理细化，因此在这种情境下，它们对验证器派生的推理目标的贡献较小。因此，将反向传播和噪声注入限制在这些早期步骤上，作为一种计算上高效的优化路径，显著减少了训练时间而没有降低性能。

Table 4: Comparisons of computing over full denoising steps and Early-Step Focus on Maze.

<table><tr><td>Gradient Steps</td><td>F1</td><td>SR</td><td>Time / step</td></tr><tr><td>20 (Full)</td><td>84.6</td><td>72.3</td><td>156 s</td></tr><tr><td>10 (Early 10 steps)</td><td>84.4</td><td>72.2</td><td>93.5 s</td></tr></table>

KL约束。KL散度约束对于维持模型的生成先验至关重要。我们在C.1节中展示了一个定性示例。如图5所示，在GRPO优化的早期阶段去除KL惩罚（$\beta = 0$）可能导致奖励挖掘行为。在没有这种正则化的情况下，模型可能会生成在视觉上不可信的模式，这些模式虽然满足部分验证器的要求，但却降低了生成质量。施加一个恒定的惩罚$\beta = 0.04$成功地将优化锚定到原始质量，确保逻辑成功的提升不影响模型固有的视觉可信度。

## 6.2 奖励设计

为了评估我们稠密解构奖励设计的必要性，我们研究了基于成功率的稀疏奖励 $(R \in \{0, 1\})$ 的有效性。该消融实验旨在确定在不同任务复杂度下，二元反馈是否足够。

Table 5: Training with a sparse binary success reward.

<table><tr><td>Steps</td><td>0</td><td>200</td><td>400</td><td>600</td><td>800</td><td>1000</td></tr><tr><td>Maze</td><td>66.1</td><td>67.2</td><td>68.9</td><td>70.1</td><td>71.5</td><td>72.9</td></tr><tr><td>FlowFree</td><td>2.4</td><td>2.3</td><td>2.5</td><td>2.4</td><td>2.6</td><td>2.5</td></tr></table>

我们的结果在表5中展示，稀疏的成功奖励在不同领域中表现不同。在像迷宫这样的领域中，基准模型已经达到了相当不错的成功率，稀疏的奖励信号足以提供有价值的梯度。模型能够在小组推演中频繁遇到成功，从而区分有利和不利的轨迹。相反，在像FlowFree和推箱子这样的高复杂度任务中，初始成功率接近零，稀疏奖励提供的有用信号很少。在这些环境中，模型遭受极端的梯度稀疏问题。由于在小组推演G中成功的机会极少，优势估计的有效性降低。这突显了视频强化学习中的一个关键冷启动问题：虽然二元成功是最终目标，但在低性能起点探索高维潜在空间时，这一信号是远远不够的。稠密的可分解奖励通过对中间结构特性的部分奖励来解决这个问题，使策略在全面成功变得频繁之前获得有用的反馈。

![](images/4.jpg)  

Figure 4: Qualitative case study across three reasoning domains. We compare generations from the SFT baseline (Epoch 5) and the VideoRLVR model.

## 6.3 案例研究

图4展示了Maze、FlowFree和Sokoban中的定性示例。SFT基线模型通常能够捕捉到各领域的视觉格式，例如绘制路径、为网格着色或渲染物体，但它可能无法满足任务规则。例如，SFT的输出可能包含不连通的路径、不一致的颜色连通性或无效的物体移动。在Sokoban的示例中，SFT模型生成了视觉上看似合理但无效的捷径，而非有效的推箱子动作序列。相比之下，经过VideoRLVR优化的模型更能持续满足我们验证器检查的符号约束。在展示的示例中，该模型生成了连通路径、更连贯的网格解以及更有效的物体移动，同时保持了任务整体的视觉结构。这些定性结果支持了定量发现：可验证的强化学习在基于规则的正确性方面优于单纯的监督模仿学习。

## 7 结论

本研究探讨了具有可验证奖励的强化学习在视频推理中的应用，并提出了VideoRLVR，这是一种优化视频推理模型的实用方法。通过结合规则可验证的数据生成、SDE-GRPO优化主干、密集分解奖励和早期步骤聚焦，VideoRLVR解决了感知视频合成与任务水平逻辑正确性之间的差距。我们的实验表明，监督微调提供了重要的视觉和结构先验，但在仅通过模仿进行优化时，可能在更困难的推理任务上达到平稳状态或退化。相比之下，可验证的强化学习在迷宫、流动自由和推箱子等任务中的成功率有所提高，密集分解奖励在低成功率领域尤其有效。我们进一步表明，早期步骤聚焦将训练时间缩短了约40％，推理性能几乎没有观察到损失。总体而言，我们的结果表明，可验证的强化学习可以显著提高生成视频的逻辑正确性，使开源视频模型在视觉推理基准测试中超越更强的一般用途视频生成基线。

## References

[1] Zhaochong An, Orest Kupyn, Théo Uscidda, Andrea Colaco, Karan Ahuja, Serge Belongie, Mar Gonzalez-Franco, and Marta Tintore Gazulla. Vggrpo: Towards world-consistent video generation with 4d latent reward. arXiv preprint arXiv:2603.26599, 2026.

[2] Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, and Sergey Levine. Training diffusion models with reinforcement learning. arXiv preprint arXiv:2305.13301, 2023.

[3] Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Leo Jing, David Schnurr, Joe Taylor, Troy Luhman, Eric Luhman, et al. Video generation models as world simulators. OpenAI Blog, 1(8):1, 2024.

[4] Zefan Cai, Haoyi Qiu, Tianyi Ma, Haozhe Zhao, Gengze Zhou, Kung-Hsiang Huang, Parisa Kordjamshidi, Minjia Zhang, Wen Xiao, Jiuxiang Gu, et al. Mmgr: Multi-modal generative reasoning. arXiv preprint arXiv:2512.14691, 2025.

[5] Wentse Chen, Shiyu Huang, Yuan Chiang, Tim Pearce, Wei-Wei Tu, Ting Chen, and Jun Zhu. Dgpo: discovering multiple strategies with diversity-guided policy optimization. In Proceedings of the AAAI conference on artificial intelligence, volume 38, pages 11390–11398, 2024.

[6] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

[7] Yifei Dong, Fengyi Wu, Yilong Dai, Lingdong Kong, Guangyu Chen, Xu Zhu, Qiyu Hu, Tianyu Wang, Johnalbert Garnica, Feng Liu, et al. Language-conditioned world modeling for visual navigation. arXiv preprint arXiv:2603.26741, 2026.

[8] Ying Fan, Olivia Watkins, Yuqing Du, Hao Liu, Moonkyung Ryu, Craig Boutilier, Pieter Abbeel, Mohammad Ghavamzadeh, Kangwook Lee, and Kimin Lee. Dpok: Reinforcement learning for fine-tuning text-to-image diffusion models. Advances in Neural Information Processing Systems, 36:79858–79885, 2023.

[9] Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard Zemel, Wieland Brendel, Matthias Bethge, and Felix A Wichmann. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2(11):665–673, 2020.

[10] Google DeepMind. Gemini 3.1 Pro Model Card. https://deepmind.google/models/model-cards/gemini-3-1-pro/, February 2026.

[11] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

[12] Ziyu Guo, Xinyan Chen, Renrui Zhang, Ruichuan An, Yu Qi, Dongzhi Jiang, Xiangtai Li, Manyuan Zhang, Hongsheng Li, and Pheng-Ann Heng. Are video models ready as zero-shot reasoners? an empirical study with the mme-cof benchmark. arXiv preprint arXiv:2510.26802, 2025.

[13] Wenyi Hong, Ming Ding, Wendi Zheng, Xinghan Liu, and Jie Tang. Cogvideo: Large-scale pretraining for text-to-video generation via transformers. arXiv preprint arXiv:2205.15868, 2022.

[14] Sepidehsadat Sepid Hossieni, Mohammad Amin Shabani, Saghar Irandoust, and Yasutaka Furukawa. Puzzlefusion: Unleashing the power of diffusion models for spatial puzzle solving. Advances in Neural Information Processing Systems, 36:9574–9597, 2023.

[15] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Liang Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. Iclr, 1(2):3, 2022.

[16] Jingcheng Hu, Yinmin Zhang, Qi Han, Daxin Jiang, Xiangyu Zhang, and Heung-Yeung Shum. Open-reasoner-zero: An open source approach to scaling up reinforcement learning on the base model. arXiv preprint arXiv:2503.24290, 2025.

[17] Yixu Huang, Tinghui Zhu, and Muhao Chen. Learning adaptive reasoning paths for efficient visual reasoning. arXiv preprint arXiv:2604.14568, 2026.

[18] Ziqi Huang, Ning Yu, Gordon Chen, Haonan Qiu, Paul Debevec, and Ziwei Liu. Vchain: Chain-of-visual-thought for reasoning in video generation. arXiv preprint arXiv:2510.05094, 2025.

[19] Bingyi Kang, Yang Yue, Rui Lu, Zhijie Lin, Yang Zhao, Kaixin Wang, Gao Huang, and Jiashi Feng. How far is video generation from world model: A physical law perspective. arXiv preprint arXiv:2411.02385, 2024.

[20] Kling AI. All you need to know about kling video 3.0. https://kling.ai/blog/kling-video-3-0-ai-director-features-guide, February 2026.

[21] Rui Li, Yuanzhi Liang, Ziqi Ni, Haibing Huang, Chi Zhang, and Xuelong Li. Growing with the generator: Self-paced grupo for video generation. arXiv preprint arXiv:2511.19356, 2025.

[22] Yuming Li, Yikai Wang, Yuying Zhu, Zhongyu Zhao, Ming Lu, Qi She, and Shanghang Zhang. Branchgrpo: Stable and efficient grupo with structured branching in diffusion models. arXiv preprint arXiv:2509.06040, 2025.

[23] Zhong-Zhi Li, Duzhen Zhang, Ming-Liang Zhang, Jiaxin Zhang, Zengyan Liu, Yuxuan Yao, Haotian Xu, Junhao Zheng, Pei-Jie Wang, Xiuyi Chen, et al. From system 1 to system 2: A survey of reasoning large language models. arXiv preprint arXiv:2502.17419, 2025.

[24] Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Wanli Ouyang. Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470, 2025.

[25] Xiao Liu, Yifan Zhou, Fabian Weigend, Shubham Sonawani, Shuhei Ikemoto, and Heni Ben Amor. Diff-control: A stateful diffusion-based policy for imitation learning. In 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 7453–7460. IEEE, 2024.

[26] Yang Luo, Xuanlei Zhao, Baijiong Lin, Lingting Zhu, Liyao Tang, Yuqi Liu, Ying-Cong Chen, Shengju Qian, Xin Wang, and Yang You. V-reasonbench: Toward unified reasoning benchmark suite for video generation models. arXiv preprint arXiv:2511.16668, 2025.

[27] David McAllister, Songwei Ge, Brent Yi, Chung Min Kim, Ethan Weber, Hongsuk Choi, Haiwen Feng, and Angjoo Kanazawa. Flow matching policy gradients. arXiv preprint arXiv:2507.21053, 2025.

[28] Zhiting Mei, Tenny Yin, Ola Shorinwa, Apurva Badithela, Zhonghe Zheng, Joseph Bruno, Madison Bland, Lihan Zha, Asher Hancock, Jaime Fernández Fisac, et al. Video generation models in robotics-applications, research challenges, future directions. arXiv preprint arXiv:2601.07823, 2026.

[29] Saman Motamed, Laura Culp, Kevin Swersky, Priyank Jaini, and Robert Geirhos. Do generative video models understand physical principles? In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 948–958, 2026.

[30] OpenAI. Sora 2 system card. https://openai.com/index/sora-2-system-card/, September 2025.

[31] OpenAI. GPT-5.5 System Card. https://openai.com/index/gpt-5-5-system-card/, April 2026.

[32] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

[33] Aaditya Singh, Adam Fry, Adam Perelman, Adam Tart, Adi Ganesh, Ahmed El-Kishky, Aidan McLaughlin, Aiden Low, AJ Ostrow, Akhila Ananthram, et al. Openai gpt-5 system card. arXiv preprint arXiv:2601.03267, 2025.

[34] Selena Song, Ziming Xu, Zijun Zhang, Kun Zhou, Jiaxian Guo, Lianhui Qin, and Biwei Huang. Learning plug-and-play memory for guiding video diffusion models. arXiv preprint arXiv:2511.19229, 2025.

[35] Jingqi Tong, Yurong Mou, Hangcheng Li, Mingzhe Li, Yongzhuo Yang, Ming Zhang, Qiguang Chen, Tianyi Liang, Xiaomeng Hu, Yining Zheng, et al. Thinking with video: Video generation as a promising multimodal reasoning paradigm. arXiv preprint arXiv:2511.04570, 2025.

[36] Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, and Nikhil Naik. Diffusion model alignment using direct preference optimization. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 8228–8238, 2024.

[37] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.

[38] Maijunxian Wang, Ruisi Wang, Juyi Lin, Ran Ji, Thaddäus Wiedemer, Qingying Gao, Dezhi Luo, Yaoyao Qian, Lianyu Huang, Zelong Hong, et al. A very big video reasoning suite. arXiv preprint arXiv:2602.20159, 2026.

[39] Ruisi Wang, Zhongang Cai, Fanyi Pu, Junxiang Xu, Wanqi Yin, Maijunxian Wang, Ran Ji, Chenyang Gu, Bo Li, Ziqi Huang, et al. Demystifing video reasoning. arXiv preprint arXiv:2603.16870, 2026.

[40] Thaddäus Wiedemer, Yuxuan Li, Paul Vicol, Shixiang Shane Gu, Nick Matarese, Kevin Swersky, Been Kim, Priyank Jaini, and Robert Geirhos. Video models are zero-shot learners and reasoners. arXiv preprint arXiv:2509.20328, 2025.

[41] Bing Wu, Chang Zou, Changlin Li, Duojun Huang, Fang Yang, Hao Tan, Jack Peng, Jianbing Wu, Jiangfeng Xiong, Jie Jiang, et al. Hunyuanvideo 1.5 technical report. arXiv preprint arXiv:2511.18870, 2025.

[42] Siye Wu, Jian Xie, Yikai Zhang, Aili Chen, Kai Zhang, Yu Su, and Yanghua Xiao. Arm: Adaptive reasoning model. arXiv preprint arXiv:2505.20258, 2025.

[43] Zeyue Xue, Siming Fu, Jie Huang, Shuai Lu, Haoran Li, Yijun Liu, Yuming Li, Xiaoxuan He, Mengzhao Chen, Haoyang Huang, et al. A systematic post-train framework for video generation. arXiv preprint arXiv:2604.25427, 2026.

[44] Zeyue Xue, Jie Wu, Yu Gao, Fangyuan Kong, Lingting Zhu, Mengzhao Chen, Zhiheng Liu, Wei Liu, Qiushan Guo, Weilin Huang, et al. Dancegrpo: Unleashing grupo on visual generation. arXiv preprint arXiv:2505.07818, 2025.

[45] Cheng Yang, Haiyuan Wan, Yiran Peng, Xin Cheng, Zhaoyang Yu, Jiayi Zhang, Junchi Yu, Xinlei Yu, Xiawu Zheng, Dongzhan Zhou, et al. Reasoning via video: The first evaluation of video models' reasoning abilities through maze-solving tasks. arXiv preprint arXiv:2511.15065, 2025.

[46] Ruihan Yang, Prakhar Srivastava, and Stephan Mandt. Diffusion probabilistic modeling for video generation. Entropy, 25(10):1469, 2023.

[47] Weihao Zeng, Yuzhen Huang, Qian Liu, Wei Liu, Keqing He, Zejun Ma, and Junxian He. Simplerl-zoo: Investigating and taming zero reinforcement learning for open base models in the wild. arXiv preprint arXiv:2503.18892, 2025.

[48] Chenyu Zhang, Daniil Cherniavskii, Antonios Tragoudaras, Antonios Vozikis, Thijmen Nijdam, Derck WE Prinzhorn, Mark Bodracska, Nicu Sebe, Andrii Zadaianchuk, and Efstratios Gavves. Morpheus: Benchmarking physical reasoning of video generative models with real physical experiments. arXiv preprint arXiv:2504.02918, 2025.

[49] Tinghui Zhu, Kai Zhang, Jian Xie, and Yu Su. Deductive beam search: Decoding deducible rationale for chain-of-thought reasoning. arXiv preprint arXiv:2401.17686, 2024.

## A Dataset Generation Details

We generate all training and evaluation instances using rule-based algorithms so that each sample has a known valid trajectory and task metadata for automatic verification. Each generated instance consists of an initial visual state, a textual task instruction, a ground-truth state/action trajectory, and a rendered video. The generation process differs by task, but all domains are designed so that retained samples have verified valid solutions.

## A.1 Maze Generation

For Maze, we first generate a connected maze graph using standard maze-carving algorithms, including depth-first search, Prim's algorithm, and Kruskal's algorithm. Given a generated maze, we set the logical start and goal cells to opposite corners, $(0,0)$ and $(n-1,n-1)$ , respectively. The ground-truth trajectory is obtained by running shortest-path search on the maze graph from the start to the goal. This produces a sequence of adjacent logical cells that forms a valid path without crossing walls.

To render this logical trajectory as a continuous visual path, we expand logical cell coordinates into pixel-level path coordinates. For every move between adjacent cells, we insert the corresponding corridor cell between them, producing a continuous walkable sequence in the rendered maze. Step directions are then derived by differencing successive coordinates, yielding a sequence of discrete actions in $\{U, D, L, R\}$ . This action sequence is used to render the ground-truth video and to support verifier-based evaluation of connectivity and wall consistency.

## A.2 FlowFree Generation

For FlowFree, we generate the solution first and derive the puzzle from it. We construct a Hamiltonian path over the $n \times n$ grid using Warnsdorff-style search: at each step, the algorithm prioritizes neighboring cells with the fewest onward unvisited moves, with random tie-breaking and bounded retries. This produces a full-coverage path over the grid.

We then partition the Hamiltonian path into k contiguous segments, where k is the number of colors. The split indices are sampled randomly subject to the constraint that each segment contains at least two cells. For each segment, the two endpoints become the colored endpoint dots shown in the puzzle, while the full segment is retained as the ground-truth flow for that color. Because the puzzle is constructed from the solution trajectory, every generated instance has a known valid solution by construction. The verifier can therefore check endpoint preservation, color connectivity, non-overlap, and grid coverage against the stored segment metadata.

## A.3 Sokoban Generation

For Sokoban, we first synthesize a candidate level by sampling connected floor cells, player position, box positions, and target positions. During sampling, we apply basic deadlock filtering to avoid trivially unsolvable configurations, such as boxes placed in wall corners where they cannot be pushed out. Candidate levels are then passed to a symbolic Sokoban solver.

The solver performs breadth-first search over the discrete state space. Each state is represented by the player position and the set of box positions, written as $(p, B)$ where p is the player cell and B is a set of occupied box cells. At each expansion, the solver considers the four possible player moves. If the target cell is empty floor, the player moves without changing the box set. If the target cell contains a box, the move is valid only when the cell beyond the box is also empty floor; in that case, the box is pushed one cell forward. The goal condition is satisfied when the set of box positions matches the set of target positions.

Because breadth-first search explores states in increasing action length, the first returned solution is an optimal-move trajectory under this transition model. To control generation cost, we cap the number of expanded states. Candidate levels that cannot be solved within the cap are discarded and regenerated. Thus, every retained Sokoban sample has a verified valid trajectory, along with process-level metadata for checking player motion, box motion, illegal pulls, teleportation, and final target satisfaction.

![](images/5.jpg)  
Figure 5: Qualitative example of reward hacking in the absence of KL-divergence regularization. It preserves the wall constraint, and saturates all paths to connect two endpoints, thereby achieving a maximal reward.

## B Experimental Setup

## B.1 Dataset

\- Maze: We generate 10,000 samples with grid dimensions ranging from $7 \times 7$ to $21 \times 21$ . Each instance pairs an unsolved layout containing start and goal markers with a ground-truth video that renders the contiguous path between them.

\- FlowFree: We generate 10,000 puzzles with grid sizes between $5 \times 5$ and $8 \times 8$ by splitting Hamiltonian paths into colored segments, ensuring that a valid solution must occupy all available cells. The initial frame displays only the discrete color-pair endpoints, and the video unrolls the progressive coloring of each path.

\- Sokoban: This domain includes 10,000 puzzles with grid sizes from $6 \times 6$ to $10 \times 10$ and 1–3 boxes. Solution trajectories are capped at 60 moves. The input frame depicts the initial board configuration, while the video unrolls the solution at a resolution of one agent push per frame, ensuring strict alignment between temporal and logical steps.

## B.2 Evaluation

Trajectory Alignment Metrics. To measure the alignment with the ground-truth reference, we compute precision, recall, and F1 at the unit most natural to each task's solution manifold:

\- Maze (Pixel-level): We compute a change mask between the initial and final frames to isolate the generated path from the static background. This ensures the metric captures the model's intervention rather than background reconstruction.

\- FlowFree (Cell-level): We extract mean colors for each grid cell in the terminal frame. This avoids penalizing anti-aliasing artifacts and focuses on the semantic correctness of the path coloring.

\- Sokoban (Action-level): Since multiple trajectories can yield the same final state, we decode the video into a symbolic action sequence $a \in \{\mathrm{U}(\mathrm{Up}), \mathrm{D}(\mathrm{Down}), \mathrm{L}(\mathrm{Left}), \mathrm{R}(\mathrm{Right})\}$ . We report position-aligned F1, which penalizes out-of-order or invalid moves.

Symbolic Success Rate. Alignment with a single GT reference is insufficient to detect valid alternative solutions or visually plausible but rule-violating outputs. We therefore implement binary success detectors that parse the video V into symbolic states to verify task-specific rules:

\- Maze Success: Requires a connected path between markers without violating wall constraints.

\- FlowFree Success: Validates endpoint preservation, color connectivity, and the grid fill-rate.

\- Sokoban Success: Evaluates process validity over all frames, checking that player and box displacements follow physics-based rules and the final state matches the target.

## C Analysis

## C.1 KL Constraint

To study the role of KL regularization, we compare VideoRLVR training with and without the KL penalty while keeping all other hyperparameters fixed. Both runs start from the same SFT checkpoint, use the same group size, denoising-step budget, reward function, and training prompts, but differ in the KL coefficient $\beta$ . The regularized setting uses the default value $\beta = 0.04$ , while the ablated setting sets $\beta = 0$ , removing the constraint to the SFT reference policy. We inspect generations from an early stage of GRPO training, where policy drift and reward-hacking behavior are most visible. This controlled comparison isolates the effect of the KL term on preserving the model's visual prior during verifier-driven optimization.