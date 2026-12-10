# WoVR: 世界模型作为后训练强化学习可变形策略的可靠模拟器

Zhennan Jiang2,3,4,∗ Shangqing Zhou2,3,∗ Yutong Jiang3 Zefang Huang4 Mingjie Wei4 Yuhui Chen2,3 Tianxing Zhou4 Zhen Guo5 Hao Lin5 Quanlu Zhang5 Yu Wang1 Haoran Li2,3, Chao $\mathbf { V } \mathbf { u } ^ { 1 , }$ Dongbin Zhao2,3,4 ∗同等贡献 †通讯作者 1清华大学 2中国科学院自动化研究所 3中国科学院大学 4中关村学院 5英飞凌智能科技 https://huggingface.co/Collections/RLinf/wovr $\pmb { \mathcal { Q } }$ https://github.com/RLinf/RLinf

摘要：强化学习（RL）有望为视觉语言-动作（VLA）模型解锁超越模仿学习的能力，但其对大规模真实世界交互的需求阻碍了在物理机器人上的直接部署。近期研究尝试使用学习到的世界模型作为策略优化的模拟器，但闭环想象推演不可避免地受到幻觉和长时间范围误差累积的影响。这些误差不仅降低了视觉逼真度——它们还腐蚀了优化信号，促使策略利用模型不准确性，而非真正的任务进展。我们提出了WoVR，一种可靠的基于世界模型的强化学习框架，用于后训练的VLA策略。WoVR不假设一个可信的世界模型，而是明确调节RL与不完美的想象动态之间的互动。它通过可控的动作条件视频世界模型提高推演稳定性，通过关键帧初始化推演重塑想象交互，以减小有效误差深度，并通过世界模型与策略的共同进化维持策略与模拟器的对齐。在LIBERO基准和真实机器人操作上的广泛实验表明，WoVR能够实现稳定的长时间范围想象推演和有效的策略优化，将LIBERO的平均成功率从$39.95\%$提高到$69.2\%$（增加$29.3$百分点），将真实机器人成功率从$61.7\%$提高到$91.7\%$（增加$30.0$百分点）。这些结果表明，当幻觉得到明确控制时，学习到的世界模型可以作为强化学习的实用模拟器。

# 1 引言

视觉语言动作（VLA）模型近年来被越来越多地应用于机器人操作，其中动作通过条件语言指令和视觉观察进行端到端生成。大多数现有的VLA系统通过模仿学习进行训练。尽管在许多下游任务中效果显著，这种范式从根本上限制了VLA策略的性能上限，因为它受到演示数据质量和覆盖范围的严格限制。近期研究表明，针对VLA的强化学习可以显著提高策略性能并减少对模仿数据的依赖。然而，大多数方法依赖于标准的在线优化算法，如近端策略优化（PPO）或群体相对策略优化（GRPO），这些方法需要大规模的环境并行性以实现稳定和高效的训练。这一要求在现实世界中的机器人强化学习中是不可行的，因为物理机器人交互的成本昂贵、速度慢，且往往需要大量人力监督。尽管已探索了基于模拟的替代方案，准确对齐模拟器与现实世界动态依然极具挑战性，尤其是在接触丰富的操作任务中。这些限制促使我们用学习的世界模型替代真实环境交互，作为策略优化的模拟器。

![](images/1.jpg)  

Figure 1: Hallucination in Closed-Loop World Model Rollouts. The world model imagines a successful grasp (green frames), but real-world execution fails (red frames).To address this critical mismatch, we propose three hallucination-aware mechanisms.

最近大规模生成视频模型的进展使这一方向变得日益可行。一些工作直接将预训练的视频生成器视为模拟器，并在想象中完全执行强化学习。然而，学习到的世界模型并不是可靠的模拟器。在本研究中，我们将幻觉定义为在闭环交互中想象结果与真实结果之间的系统性不匹配。世界模型可能会生成视觉上似是而非的推演，同时在策略的作用下预测出物理上不正确的状态转变，甚至出现虚假的成功信号（图1）。幻觉不仅仅是生成工件——它从根本上破坏了强化学习。在闭环自回归推演中，由于以下原因，预测误差会随着时间跨度的延长而加重： • 自回归反馈：模型基于自身生成的帧进行条件化，从而放大早期的微小误差； • 分布偏移：随着策略的演变，其动作分布逐渐偏离用于训练世界模型的数据，导致分布外的预测失败。 如果将幻觉轨迹直接用于策略优化，强化学习就会被鼓励去利用系统性模型错误，而非真正的任务进展。这引出了一个关键问题：如果世界模型不可避免地会出现幻觉，强化学习如何能在不完美的想象动态下保持可靠性？

我们认为，使用世界模型进行强化学习并非主要是建模问题，而是可靠性问题。为了使基于世界模型的强化学习可行，必须在三个相互关联的层面上控制幻觉：可控模拟器设计、可靠的交互协议以及策略与模型的对齐。为此，我们提出了WoVR，一种基于世界模型的框架，用于后训练的视觉-语言-动作策略，结合强化学习，基于RLinf构建。WoVR并不假设学习到的世界模型是一个可信的模拟器，而是明确调节强化学习如何与不完美的想象动态进行交互。我们首先通过构建一个具有稳定自回归上下文建模的推演稳定、动作可控的视频世界模型来增强模拟器本身，从而减少长期漂移和结构崩溃。然而，仅仅改善模拟器是不够的，因为预测误差在长推演过程中不可避免地会积累。因此，我们通过关键帧初始化推演（KIR）重塑想象交互，缩短有效预测深度，通过在任务关键状态附近初始化轨迹来限制学习过程中幻觉的累积。最后，由于策略优化改变了动作分布并导致策略与世界模型之间的分布不匹配，我们引入了$P A C E$，一种与策略对齐的共同演化策略，通过在不断变化的策略分布下迭代精炼世界模型来恢复对齐，而无需持续的在线监督。这些组成部分共同构成了一个统一的幻觉感知强化学习框架，使得在想象中能够可靠地优化策略。总之，我们的贡献如下： • 我们确定了在闭环想象交互下的幻觉作为基于世界模型的强化学习在视觉-语言-动作中的一个基本可靠性挑战，显示出自回归误差的积累和政策引发的分布偏移可以系统性地破坏优化信号。 • 我们提出了WoVR，一个幻觉感知的强化学习框架，联合调节可控模拟器设计、可靠的想象交互和与策略对齐的共同演化策略，完全以想象中的稳定策略优化。 • 广泛的实验表明，WoVR在感知和时间指标上实现了最先进的世界模型质量，同时保持高效的推演效率（23 FPS）。更重要的是，WoVR在下游任务中表现出强大的性能，将LIBERO的平均成功率从$39.95\%$ 提高到$69.2\%$（增加$29.3$ 个百分点），将真实机器人成功率从$61.7\%$ 提高到$91.7\%$（增加$30.0$ 个百分点）。

# 2 相关工作

# 2.1 在线强化学习微调大语言模型

在政策驱动的强化学习中[5, 12]，越来越多地被采用来对VLA模型进行微调，超越模仿学习[5, 6]。然而，直接将在线政策微调转移到真实机器人上仍然不切实际，因为这类方法需要大规模的并行推演、重复的环境重置，以及紧密耦合的策略—环境交互，而这些在现实硬件支持下是困难的。为了解决这个问题，一些离策略的方法[8, 25]引入了离线数据重用或人工干预，但在在线更新过程中往往面临可扩展性有限和性能下降的问题。另一种方向是构建大规模真实机器人基础设施，但现有系统[26, 27]仍无法在规模上实际支持完全的在线政策算法。这些局限性表明，针对VLA的在线强化学习的挑战是系统性的，而非算法性的，这促使我们探索基于世界模型的方法，以将策略优化与真实世界交互解耦。

# 2.2 世界模型

最近在大型通用世界模型方面的进展显示出在大视角变化下强大的长期生成和空间记忆能力。然而，这些模型依赖于复杂的自我强制/DMD训练流程，需要大量的预训练数据，无法从零开始训练，并主要设计用于鼠标键盘控制的导航任务。相比之下，具身操作展示了固定视点、局部约束动态和细粒度的物体交互，导致根本不同的建模目标、数据分布和推理要求。为了解决具身设置，先前的工作通过使用投影末端效应器位置、自适应层归一化（AdaLN）基础的逐帧动作注入、交叉注意力和基于专家模型（MoE）条件等方法，将预训练的视频模型转化为动作条件下的世界模型。尽管这些方法改善了动作响应能力，但普遍存在推理速度慢、长期自回归生成中的严重误差累积和细粒度物理交互建模不稳定等问题，限制了其在强化学习中的可扩展性。

# 2.3 世界模型作为模拟器

许多研究验证了真实环境中 VLA 性能与学习的世界模型之间的相关性 [43, 46, 42, 49]，展示了世界模型在分布外泛化中的潜力 [43]，并探讨了使用 WM 生成的合成数据来训练 VLA 的方法 [46, 42]。然而，这些方法并未将世界模型视为真正的模拟器。World-Env [21] 和 WMPO [22] 迈出了重要一步，将学习到的世界模型视为模拟器，旨在避免在强化学习过程中与真实环境的昂贵交互。尽管有这些进展，这两种方法基本上仍然把世界模型视为标准模拟器的直接替代品，机械地将基于策略的强化学习与想象中的推演结合在一起。它们没有明确解决在幻觉动态下进行强化学习的根本挑战，在此情况下，闭环预测误差会积累并激励策略利用模型的不准确性。因此，这些方法缺乏专门的机制来调节推演时域、抑制成功后的幻觉或将政策优化与世界模型的可靠性制度对齐。

# 3 初步研究

# 3.1 强化学习用于大语言模型的微调

近期的研究越来越多地采用强化学习对 VLA 策略进行后训练，超越模仿学习。在这种情况下，策略优化通常被表述为一个马尔可夫决策过程（MDP），由以下五元组定义：$\mathcal { M } = ( \mathcal { O } , \mathcal { A } , P , R , \gamma )$。在每个时间步 $t$，给定一个视觉观测 $o _ { t } \in \mathcal { O }$ 和一个语言指令 $l _ { t }$，VLA 策略输出一个分块动作 $a _ { t } \sim \pi _ { \theta } ( \cdot \mid o _ { t } , l _ { t } ) \in \mathcal { A }$，这会导致状态转移 $o _ { t + 1 } \sim P ( \cdot \mid o _ { t } , a _ { t } )$ 并产生标量奖励 $r _ { t } = R ( o _ { t } , a _ { t } )$。强化学习的目标是最大化期望折现回报：

$$
J ( \pi _ { \theta } ) = \mathbb { E } _ { \tau \sim \pi _ { \theta } } \left[ \sum _ { t = 1 } ^ { T } \gamma ^ { t - 1 } r _ { t } \right] ,
$$

其中 $\gamma \in ( 0 , 1 ]$ 是折扣因子。按照标准的基于策略的强化学习，策略通过策略梯度目标进行优化：

$$
\nabla _ { \theta } J ( \pi _ { \theta } ) = \mathbb { E } _ { \tau \sim \pi _ { \theta } } \left[ \sum _ { t = 1 } ^ { T } \nabla _ { \theta } \log \pi _ { \theta } ( a _ { t } \mid o _ { t } , l _ { t } ) A ( o _ { t } , a _ { t } ) \right] ,
$$

其中 $A ( o _ { t } , a _ { t } )$ 表示优势函数。一般来说，优势函数的定义为 $A ( o _ { t } , a _ { t } ) = Q ( o _ { t } , a _ { t } ) - V ( o _ { t } )$，其中 $Q ( o _ { t } , a _ { t } )$ 是动作值函数，表示在观察到 $o _ { t }$ 时采取动作 $a _ { t }$ 后的预期回报，而 $V ( o _ { t } )$ 是状态值函数，估计在当前策略下的预期回报。

$$
A ( o _ { t } , a _ { t } ) = Q ( o _ { t } , a _ { t } ) - V ( o _ { t } ) ,
$$

# 3.2 问题定义

尽管基于策略的强化学习为微调VLA策略提供了一个原则性的框架，但由于高交互成本和环境并行性有限，直接在现实世界的机器人环境中应用它往往是不切实际的。为了解决这一限制，我们的目标是用一个学习的世界模型替代真实环境的交互，该模型可以作为策略优化的模拟器。我们将原始的马尔可夫决策过程（MDP）重新表述为一个世界模型-马尔可夫决策过程（WM-MDP），其定义为转移动态 $\hat { P } _ { \phi } ( o _ { t + 1 } \mid o _ { t } , a _ { t } )$ 由一个以 $\phi$ 为参数的学习世界模型近似，而 $\hat { R } _ { \psi } ( o _ { t } , a _ { t } )$ 表示一个以 $\psi$ 为参数的奖励函数。

$$
\mathcal { M } _ { \mathrm { W M } } = ( \mathcal { O } , \mathcal { A } , \hat { P } _ { \phi } , \hat { R } _ { \psi } , \gamma ) ,
$$

![](images/2.jpg)  

Figure 2: Overview of WoVR. WoVR builds a reliability-driven reinforcement learning framework entirely around the learned world model. It first strengthens the world model as a controllable simulator, ensuring rollout-stable and action-responsive generation. On top of this simulator, it designs a reliable interaction protocol via Keyframe-Initialized Rollouts (KIR) and masked GRPO to reduce effective error depth and prevent optimization on hallucinated success. Finally, it maintains policy-model alignment through PACE, which co-evolves the world model with the evolving policy to mitigate distribution shift and preserve simulator reliability.

在 $\mathcal { M } _ { \mathrm { W M } }$ 中，轨迹是通过与世界模型交互而生成的，而不是与物理环境交互。具体而言，给定一个观察 $o _ { t }$ 和从策略中采样的动作 $a _ { t }$，下一个观察和奖励可以通过获得，这使得策略能够完全在想象中执行闭环推演。在这种表述下，策略优化目标的形式保持不变：

$$
\tilde { o } _ { t + 1 } \sim \hat { P } _ { \phi } ( \cdot \mid o _ { t } , a _ { t } ) , \quad \tilde { r } _ { t } = \hat { R } _ { \psi } \big ( \tilde { o } _ { t + 1 } \big ) ,
$$

$$
J _ { \mathrm { W M } } ( \pi _ { \theta } ) = \mathbb { E } _ { \tau \sim \pi _ { \theta } , \hat { P } _ { \phi } } \left[ \sum _ { t = 1 } ^ { T } \gamma ^ { t - 1 } \hat { r } _ { t } \right] .
$$

# 4 方法

我们提出了WoVR，一个可靠性驱动的基于世界模型的强化学习框架，用于后训练视觉语言-行动（VLA）策略，而无需进行并行的现实世界交互。如图2所示，WoVR将学习到的世界模型视为一个生成模拟器，并围绕闭环想象中的幻想控制构建了整个强化学习管道。具体而言，WoVR在三个相互关联的层次上调节可靠性。(1) 模拟器层控制：我们构建了一个具有可控动作和推演稳定性的视讯世界模型，采用双通道动作注入和首帧锚定，以抑制长时间范围的漂移。(2) 交互层重塑：我们通过关键帧初始化推演（KIR）和掩码GRPO重新设计想象中的交互，以减少有效错误深度并防止在幻想成功上进行优化。(3) 对齐层调节：我们引入了PACE，一种政策模型共同演化策略，通过定期将世界模型与演变中的政策对齐来减轻分布转移。

![](images/3.jpg)  

Figure 3: Architecture of the proposed action-conditioned world model. The world model is built upon a video diffusion backbone and conditioned on actions via a dual-channel action injection design, enabling frame-level controllability and stable chunk-by-chunk autoregressive generation for long-horizon imagined rollouts.

这些组件共同实现了完全基于想象的可扩展和可靠的在线优化。

# 4.1 稳定化的行动条件世界模型

WoVR 依赖于一个学习到的视频世界模型，作为闭环想象交互的生成模拟器。然而，长时间的推演容易出现幻觉，全球场景结构随着推演长度的增加而逐渐漂移，背景也会崩溃。因此，我们设计世界模型，使其具备可控行动性和推演稳定性，以便在迭代的、基于策略的生成过程中，模拟的动态保持一致。

主干网络和动作条件化。我们的世界模型建立在 Wan2.2-TI2V-5B 视频扩散主干网络之上。与传统图像到视频生成不同，具身模拟需要明确的动作条件化，以确保预测的状态转换对策略产生因果响应。为此，我们通过双通道动作注入设计将 Wan2.2-TI2V 重新构造成一个动作条件生成器，同时保留原有的 DiT 结构，并实现帧级可控性。具体而言，在每个 DiT 块中，动作嵌入通过两个互补的途径影响生成。首先，动作嵌入与扩散时间步嵌入融合，并通过 AdaLN-Zero 风格的调制应用，直接塑造特征层面的去噪动态。其次，我们保留原有的跨注意力操作，但用动作嵌入替换文本嵌入，使得动作能够跨层次全局性地条件化网络。这两个途径共同为动作条件的视频生成提供了局部调制和全局上下文。首帧锚定以提高推演稳定性。即使在强大的动作条件化下，逐块自回归生成仍然可能积累错误，导致空间漂移和逐渐的背景崩溃。为抑制这种长远的退化，我们采用了首帧锚定的推理上下文。在每个自回归步骤中，模型条件化于 $\left[ o _ { 0 } , o _ { t ^ { \prime } - c ^ { \prime } : t ^ { \prime } } \right]$，将情节的初始参考帧与来自前一个块的最新记忆帧连接起来。这种持久的参考约束了全局外观和场景布局，因为许多自注意力头在去噪过程中自然关注首帧，符合先前的研究发现。

![](images/4.jpg)  

Figure 4: Visualization of self attention probability map. During the denoising process, many attention heads focus on the first frame of the sequence.

通过双通道动作条件和首帧锚定，我们获得了一个具有推演稳定性的世界模型，该模型可以用作闭环交互的生成模拟器。从首帧锚定的上下文 $\left[ o _ { 0 } , o _ { t ^ { \prime } - c ^ { \prime } : t ^ { \prime } } \right]$ 开始，我们首先使用噪声 $z _ { t + 1 : t + H } ^ { \mathrm { n o i s e } } \sim { \mathcal { N } } ( 0 , \mathbf { I } )$ 将其编码为潜在表示 $[ z _ { 0 } , z _ { t - c : t } ]$ ，然后将连接的潜在表示 [z0, zt−c:t, zt+1:t+] 输入模型。模型预测未来的潜在表示 $\hat { z } _ { t + 1 : t + H }$，这些潜在表示被解码为帧 $\widehat { O } _ { t ^ { \prime } + 1 : t ^ { \prime } + H ^ { \prime } }$ 并附加到上下文中。通过逐块迭代这个过程，世界模型在策略的动作下生成长时间范围的想象推演，同时保持全球场景的一致性，这些推演随后被用作强化学习的模拟环境。我们使用纠正流目标 [52] 训练世界模型。令 $x _ { 1 } = z _ { t + 1 : t + H }$ 表示目标未来潜在表示，而 $x _ { 0 } \sim \mathcal { N } ( 0 , \mathbf { I } )$ 作为形状相同的噪声。给定采样时间 $t \in [ 0 , 1 ]$，我们获得中间潜在表示 $x _ { t }$，并训练模型 $u ( \cdot ; \phi )$ 来预测速度 $v _ { t }$：

$$
\mathcal { L } = \mathbb { E } _ { x _ { 0 } , x _ { 1 } , c , t } \left[ \left\| u ( x _ { t } , c , t ; \phi ) - v _ { t } \right\| ^ { 2 } \right] ,
$$

条件 $c$ 包括第一帧锚定的上下文和动作。为了缩小闭环推理中的训练推理差距，我们在训练期间通过向非参考上下文潜变量 $z _ { t - c : t }$ 中注入扩散噪声来额外应用嘈杂上下文。这会减少上下文中脆弱的视觉复制，并在模型长时间使用自生成帧时提高其鲁棒性 [53, 46]。作为强化学习的模拟器时，世界模型还必须提供奖励信号。在现实世界的机器人操作中，设计密集奖励通常是不切实际的，训练通常依赖于稀疏的成功标注。因此，我们引入了一种学习型奖励分类器，该分类器基于预测的下一个观察结果生成二元成功信号。具体而言，给定来自世界模型生成的观察结果 $\tilde { o } _ { t + 1 }$，奖励模型 $R \psi$ 预测任务成功的概率，稀疏奖励定义为其中 $\mathbb { I } ( \cdot )$ 表示指示函数。根据 HiL-SERL [16]，奖励分类器被实现为轻量级网络，并使用标注成功状态的二元交叉熵（BCE）损失进行训练。

$$
r _ { t + 1 } = \mathbb { I } \left( R _ { \psi } ( \tilde { o } _ { t + 1 } ) \geq 0 . 5 \right) ,
$$

# 4.2 具幻觉意识的想象策略优化

WoVR 通过与学习到的世界模型进行交互，优化 VLA 策略，该世界模型充当闭环想象推演的生成模拟器。关键困难在于，在从初始状态开始的长时间推演中，世界模型的误差会迅速累积，最终可能产生视觉上可信但物理上不正确的转变，甚至出现虚假的成功信号。如果强化学习盲目信任这样的推演，策略将被引导优化到幻觉结果而不是实际任务进展。

![](images/5.jpg)  

Figure 5: Illustration of the effect of Keyframe-Initialized Rollouts (KIR). Starting from the initial state, long-horizon rollouts accumulate prediction errors in early stages, leading to hallucinated success that contradicts the ground-truth failure. In contrast, Keyframe-Initialized Rollouts initialize rollouts near critical states, enabling physically consistent predictions that correctly model failure, which in turn facilitates more efficient and stable policy learning.

为了减少想象交互的有效误差深度，我们引入了关键帧初始化推演（KIR）。如图 5 所示，我们并不总是从情节开始 $o _ { 0 }$ 初始化推演，而是从靠近任务关键中间状态的关键帧 $o _ { k }$ 中初始化一部分推演，特别是当前策略遇到的失败状态。其动机在于，许多决定性的接触和修正都发生在这些状态附近，而从 $o _ { 0 }$ 开始则迫使世界模型在达到这些状态之前预测一个长的前缀，在此期间，累积误差可能已经使推演脱轨。我们采用组相对策略优化（GRPO）使用已想象的推演来更新策略。在每次更新中，我们抽样一组想象的轨迹并计算组相对优势，随后优化一个裁剪的 GRPO 目标。由于在想象中达到成功后，幻觉通常占主导地位，我们会对成功后的步骤进行屏蔽，并通过其有效长度对每条轨迹进行归一化。形式上，给定在世界模型中采样的一组想象轨迹 $\{ \tau ^ { ( i ) } \} _ { i = 1 } ^ { G }$，我们计算回报 $R ( \tau ^ { ( i ) } )$ 和组相对优势 $\hat { A } ^ { ( i ) }$，

$$
\tau ^ { ( i ) } = \{ ( o _ { t } ^ { ( i ) } , a _ { t } ^ { ( i ) } , \hat { r } _ { t } ^ { ( i ) } ) \} _ { t = 1 } ^ { T } , \qquad o _ { t + 1 } ^ { ( i ) } \sim \hat { P } _ { \phi } ( \cdot \mid o _ { t } ^ { ( i ) } , a _ { t } ^ { ( i ) } ) ,
$$

$$
R ( \tau ^ { ( i ) } ) = \sum _ { t = 1 } ^ { | \tau ^ { ( i ) } | } \gamma ^ { t - 1 } \hat { r } _ { t } ^ { ( i ) } , \qquad \hat { A } ^ { ( i ) } = R ( \tau ^ { ( i ) } ) - \frac { 1 } { G } \sum _ { j = 1 } ^ { G } R ( \tau ^ { ( j ) } ) .
$$

令 $T _ { i } ^ { \mathrm { v a l i d } }$ $\begin{array} { r } { \rho _ { t } ^ { ( i ) } ( \theta ) = \frac { \pi _ { \theta } ( a _ { t } ^ { ( i ) } | o _ { t } ^ { ( i ) } , l ) } { \pi _ { \theta _ { \mathrm { o l d } } } ( a _ { t } ^ { ( i ) } | o _ { t } ^ { ( i ) } , l ) } } \end{array}$

$$
J _ { \mathrm { G R P O } } ( \theta ) = \mathbb { E } \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { T _ { i } ^ { \mathrm { v a l i d } } } \sum _ { t = 1 } ^ { T _ { i } ^ { \mathrm { v a l i d } } } \operatorname* { m i n } \Bigl ( \rho _ { t } ^ { ( i ) } ( \theta ) \hat { A } ^ { ( i ) } , \mathrm { c l i p } \Bigl ( \rho _ { t } ^ { ( i ) } ( \theta ) , 1 - \epsilon , 1 + \epsilon \Bigr ) \hat { A } ^ { ( i ) } \Bigr ) \right] .
$$

该目标还与KIR相辅相成：关键帧初始化的推演往往能以更少的有效步骤达到任务分辨率，而轨迹长度的归一化则增加了它们每个时间步的贡献，因此梯度主要由短暂且对任务至关重要的片段主导，而不是长时间、容易漂移的延续部分。

# 4.3 PACE：策略对齐共演

在策略优化完全在学习到的世界模型内进行的同时，策略的动作分布不断演变并偏离用以训练初始世界模型的数据。这种固有的分布漂移导致模拟器与不断改进的策略之间的失配逐渐积累，最终降低了想象推演的可靠性。为了解决这一问题，我们引入了 PACE，一个世界模型与策略的共进化策略。PACE 并不将世界模型视为一个固定的、静态的模拟器，而是允许世界模型与 VLA 策略在整个训练过程中共同演变。具体而言，我们通过低频的、以策略驱动的精细化来实现这种共进化：我们首先使用从基础 VLA 策略收集的轨迹训练一个初始世界模型，记为 $\mathrm{W M_{B a s e}}$。在 $\mathrm{W M_{B a s e}}$ 中进行的策略优化的第一阶段后，我们在演变的策略下收集有限的一组额外推演，并利用这些数据进一步精细化世界模型。经过精细化的模型称为 $\mathrm{W M_{E v o}}$。值得注意的是，这种精细化只执行一次（或在非常低的频率下），这使得 $P A C E$ 有别于传统的基于模型的强化学习方法，后者在策略优化期间以高频率持续更新动态模型。这种低频精细化提供了两个关键优势。首先，与现实世界的在线强化学习不同，它不需要在政策训练期间进行持续的人类监督或环境重置，从而显著降低了操作开销。其次，通过将世界模型与不断演变的策略分布对齐，$P A C E$ 减少了模型错误的累积，并在不牺牲训练稳定性的情况下维持了模拟器的可靠性。系统实施方面。我们在 RLinf [24] 的基础上构建 WoVR，以支持高效的分布式想象推演和训练。具体而言，我们用学习到的世界模型替代 RLinf 的环境后端，实现了可扩展的闭环推演，而无需真实模拟器。GPU 配置的详细信息见附录 A。

# 5 实验

我们进行大量实验以评估WoVR作为基于世界模型的强化学习框架在训练后VLA策略中的有效性。我们的实验设计旨在系统性地回答以下三个问题： • Q1：所提出的世界模型是否足够稳定、可控且高效，可以作为闭环强化学习的模拟器？ • Q2：与现有的基于世界模型的强化学习方法相比，WoVR能否有效提高VLA任务的性能？ • Q3：使用WoVR优化的策略能否可靠地迁移到现实世界的机器人操作任务中？

为了回答这些问题，我们评估学习到的世界模型的质量以及下游策略的性能。在世界模型评估中，我们专注于在闭环、逐块自回归推断下的长时间跨度、动作条件的视频生成。我们采用标准的感知和分布度量，包括LPIPS、FID、FVD和FloLPIPS。具体而言，LPIPS（学习的感知图像块相似性）使用深度特征表示测量帧级感知相似性；FID（Fréchet Inception Distance）通过特征统计评估生成帧与真实帧之间的分布相似性；FVD（Fréchet Video Distance）将这种比较扩展到时间域，以评估视频级的真实性和运动一致性；FloLPIPS测量沿着估计的光流轨迹的运动对齐感知相似性，强调在动作条件动态下的时间一致性。由于世界模型旨在作为闭环在线强化学习的模拟器使用，我们还报告推理吞吐量（每秒帧数）以量化生成效率。对于策略评估，我们使用任务成功率（SR）作为主要指标，反映现实世界机器人操作中常见的稀疏奖励设置。所有成功率是在固定初始条件下通过多次独立推演计算得出的。我们将WoVR与多种具有代表性的基线进行比较，这些基线涵盖了世界模型质量和策略优化。对于世界模型质量，我们包括EVAC，该模型在绝对末端执行器动作的条件下进行生成，以及Cosmos-Predict2和OpenSora，后者作为WMPO中采用的世界模型主干。所有比较模型都在相同的逐块自回归生成协议下进行评估，以确保公平比较。对于策略优化，我们考虑以下基线：OpenVLA-OFT-base：一个完全通过模仿学习训练的基础VLA策略；GRPO（在线）：在相同的推演预算下，通过与真实环境的交互进行训练；WMPO：使用基于OpenSora的世界模型进行强化学习。所有基于世界模型的方法都在各自的模拟器中训练到收敛，而GRPO则在相同的推演预算下报告，以确保公平比较。所有实验均在八台NVIDIA H100 GPU上进行。

# 5.1 Q1：世界模型是否稳定、可控且高效？

我们首先调查所提出的世界模型是否足够稳定、可控和高效，以充当闭环强化学习的模拟器。特别是，我们专注于在逐块自回归推断下进行长时间跨度、动作条件的视频生成，其中建模误差可能会累积并严重影响下游策略优化。实验设置。我们在LIBERO环境中进行所有世界模型的评估[59]。收集了总共3000条VLA推演轨迹，每条长度为512帧，用于训练世界模型。此外，另外200条长度相同的保留轨迹专门用于评估。我们将WoVR与三种代表性的基于动作条件的世界模型进行比较：EVAC、Cosmos-Predict2和WMPO中采用的OpenSora。其中，EVAC基于绝对末端执行器动作进行视频生成，而Cosmos-Predict2、OpenSora和WoVR均采用残余动作表示。在评估过程中，所有基线模型遵循相同的逐块自回归生成协议，以确保公正比较。具体而言，每个模型通过对4帧视觉上下文和一个8步动作块进行条件预测未来视频片段，并自回归生成后续的8帧。对于第一个块，由于仅有单一初始图像可用，因此复制初始帧以填充上下文窗口，以对齐不同方法的推理过程。我们通过使用标准视频生成度量（包括LPIPS、FID、FVD和FloLPIPS）比较预测视频与真实轨迹，定量评估生成的推演结果。

Table 1: World model quality, motion consistency, and efficiency comparison. Rollout denotes the rollout horizon length.   

<table><tr><td rowspan="2">Method</td><td rowspan="2">Rollout</td><td colspan="5">Metrics</td></tr><tr><td>FPS ↑</td><td>LPIPS [54]↓</td><td>FID [55]↓</td><td>FVD [56]↓</td><td>FloLPIPS [57]↓</td></tr><tr><td rowspan="3">EVAC [42]</td><td>512</td><td rowspan="3">2.7</td><td>0.146</td><td>46.528</td><td>345.818</td><td>0.205</td></tr><tr><td>256</td><td>0.130</td><td>49.153</td><td>354.983</td><td>0.192</td></tr><tr><td>128</td><td>0.106</td><td>44.337</td><td>423.132</td><td>0.166</td></tr><tr><td rowspan="3">Cosmos-Predict2 [58]</td><td>512</td><td rowspan="3">3.50</td><td>0.315</td><td>165.862</td><td>275.737</td><td>0.265</td></tr><tr><td>256</td><td>0.226</td><td>106.324</td><td>203.853</td><td>0.306</td></tr><tr><td>128</td><td>0.164</td><td>77.555</td><td>304.456</td><td>0.281</td></tr><tr><td rowspan="3">OpenSora [22]</td><td>512</td><td rowspan="3">7.00</td><td>0.105</td><td>38.478</td><td>89.391</td><td>0.156</td></tr><tr><td>256</td><td>0.082</td><td>33.577</td><td>94.998</td><td>0.122</td></tr><tr><td>128</td><td>0.069</td><td>33.413</td><td>111.643</td><td>0.113</td></tr><tr><td rowspan="3">WoVR (Ours)</td><td>512</td><td></td><td>0.091</td><td>34.252</td><td>68.011</td><td>0.154</td></tr><tr><td>256</td><td rowspan="2">23.0</td><td>0.063</td><td>24.378</td><td>50.041</td><td>0.102</td></tr><tr><td>128</td><td>0.047</td><td>18.553</td><td>39.047</td><td>0.079</td></tr></table>

定量结果。表1总结了不同推演时间范围的定量比较。从表中可以看出，WoVR在所有评估指标上始终优于EVAC、Cosmos-Predict2和OpenSora。尤其是，WoVR在所有测试的推演长度上都达到了最低的LPIPS、FID、FVD和FloLPIPS得分，表明其具有更高的视觉保真度、更强的时间一致性和更准确的动作条件动态。随着推演时间范围的增加，这些改进变得更加明显，表明WoVR在长时间自回归生成中的误差累积方面更具鲁棒性。尽管采用了比OpenSora更大的主干网络（Wan，${ \sim } 5 \mathrm { B }$），WoVR依然通过仅需五个扩散步骤和利用3D VAE进行时空潜在编码，获得了更高的推理吞吐量，而OpenSora通常依赖于更多的采样步骤和2D VAE。

# 5.2 Q2：WoVR 能否有效提高 VLA 任务的表现？

接下来，我们评估所提出的世界模型是否能够有效支持强化学习，并提升 VLA 策略的任务表现。除了世界模型的逼真度外，此实验直接评估 WoVR 作为策略优化模拟器的实际价值。 实验设置。我们在多个 LIBERO 任务套件上进行策略优化实验，包括空间、对象、目标和长任务套件。作为基础策略，按照 SimpleVLA-RL 的方法，我们从 OpenVLA-OFT 初始化，并执行单轨迹监督微调。每个 LIBERO 套件包含 10 个任务。对于每个套件，我们分配总共 2,500 次真实环境推演预算。我们首先使用基础 VLA 策略收集 1,500 次轨迹（每个任务 150 次），用于训练初始世界模型 $\mathrm { W M _ { B a s e } }$。在想象中的第一次策略优化阶段后，我们在更新的策略下收集了额外的 1,000 次轨迹，并用它们来优化世界模型 $\mathrm { W M _ { E v o } }$，将模拟器与演化中的策略分布对齐。为了平衡对齐质量与计算效率，我们在实践中仅执行一次共演化步骤，导致从 $\mathrm { W M _ { B a s e } }$ 到 $\mathrm { W M _ { E v o } }$ 的一次优化，而非多次迭代交替。为确保公平比较，所有方法都被分配相同的每个套件 2,500 次真实环境推演预算。对于基于世界模型的方法，包括 WMPO 和 WoVR，这些轨迹专用于世界模型的训练和优化，而策略优化则完全在学习到的世界模型内通过想象推演进行，没有进一步与真实模拟器交互。相比之下，GRPO 直接与真实模拟器交互，并消耗相同的 2,500 轨迹预算进行在线策略优化。

Table 2: Task success rates $( \% )$ across LIBERO task suites. The base policy is OpenVLA-OFT trained with one-trajectory supervised fine-tuning (one-trajectory SFT). All methods use 2,500 trajectories collected from the ground-truth simulator. GRPO (Online) consumes them for on-policy interaction, whereas WMPO and $\mathbf { W o V R }$ use them only for world model training and perform policy optimization via imagined rollouts. Improvements are shown in parentheses relative to the base policy.   

<table><tr><td></td><td>Spatial</td><td>Object</td><td>Goal</td><td>Long</td><td>Avg ↑</td></tr><tr><td>OpenVLA-OFT-base [1]</td><td>61.5</td><td>36.3</td><td>48.2</td><td>13.7</td><td>39.9</td></tr><tr><td>GRPO (online) [14]</td><td>66.6</td><td>45.1</td><td>52.1</td><td>14.5</td><td>44.6</td></tr><tr><td>WMPO [22]</td><td>67.8</td><td>48.0</td><td>54.6</td><td>13.7</td><td>46.2</td></tr><tr><td>WoVR (Ours)</td><td>81.5 (+20.0)</td><td>82.0 (+45.7)</td><td>77.5 (+29.3)</td><td>35.8 (+22.1)</td><td>69.2 (+29.3)</td></tr></table>

表 2 总结了在共享模拟器轨迹预算下 LIBERO 套件的成功率：GRPO 使用 2,500 条轨迹进行在线优化，而 WMPO 和 WoVR 仅用于训练世界模型并通过想象的推演优化策略。定量结果。表 2 报告了在共享模拟器轨迹预算下 LIBERO 套件的任务成功率。基础策略的表现中等，反映了在稀疏奖励和有限演示下模仿学习的局限性。虽然 GRPO 优于基础策略，但其收益伴随着较高的交互成本。在实践中，每次策略更新需要近千条额外的模拟器轨迹，使优化过程在现实交互约束下样本效率低下。这突显了在数据稀缺的机器人环境中，纯在线强化学习的根本限制。WMPO 进一步提高了短期和中期套件（空间、物体和目标）的性能，证明基于世界模型的优化可以带来超出在线交互的好处。然而，WMPO 在 LIBERO-Long 套件上的性能没有提升，该套件由更长时间范围的任务构成。在这些任务中，自回归生成后期的推演不稳定性降低了策略优化效果，导致未能超越基础策略。相比之下，WoVR 在所有评估的套件中始终实现了最高的成功率。值得注意的是，与基础策略相比，WoVR 在空间上提高了 $+ 20.0 \%$，在物体上提高了 $+ 45.7 \%$，在目标上提高了 $+ 29.3 \%$，在长时间范围的 LIBERO-Long 套件上提高了 $+ 22.1 \%$。平均而言，WoVR 的成功率达到 $69.2 \%$，显著超越了 GRPO $(44.6 \%)$ 和 WMPO $(46.2 \%)$。这些结果表明，所提出的世界模型的稳定性和可控性的提升直接转化为更有效的策略优化。特别是在长时间范围任务上的强劲表现突显了在想象推演中抑制误差累积对于利用学习的模拟器进行可靠强化学习的关键性。

# 5.3 Q3：使用 WoVR 优化的策略是否能可靠地迁移到现实世界？

最后，我们评估通过 WoVR 优化的策略是否能够可靠地转移到真实世界的机器人操作任务上。实验设置 我们的实验是在 Franka Emika Panda 机器人上进行的。我们考虑两个接触丰富的操作任务：（i）取香蕉，该任务要求将香蕉取下并放置到盘子上；（ii）取面包，该任务要求将面包取下并放置到指定的面包标记上。对于每个任务，我们收集了 10 个远程操作的演示，以预训练基础 VLA 策略，并额外收集了 150 次来自基础策略的推演以训练世界模型。训练完成后，我们将得到的策略部署到物理机器人上，并在每个任务上进行 30 次独立试验，评估成功率。

![](images/6.jpg)  

Figure 6: Real-world setup on a Franka Panda for Pick Banana and Pick Bread.

Table 3: Real-world success rates ( $\%$ , 30 trials per task) on a Franka Panda robot. Improvements are shown in parentheses relative to the base policy.   

<table><tr><td>Method</td><td>Pick Banana</td><td>Pick Bread</td><td>Avg</td></tr><tr><td>OpenVLA-OFT-base</td><td>46.7 (14/30)</td><td>76.7 (23/30)</td><td>61.7</td></tr><tr><td>WoVR (Ours)</td><td>93.3 (28/30) (+46.6)</td><td>90.0 (27/30) (+13.3)</td><td>91.7 (+30.0)</td></tr></table>

量化结果。表3报告了真实世界的成功率。在“采摘香蕉”任务中，基线策略的成功率为 $46.67\%$ (14/30)，而 WoVR 将其提高到 $93.3\%$ (28/30)。在“采摘面包”任务中，WoVR 将成功率从 $76.67\%$ (23/30) 提高到 $90.0\%$ (27/30)。这些结果表明，$\mathbf{W o V R}$ 在策略优化过程中无需额外的在线交互，便能够持续实现真实世界的提升，显示了优化行为的模拟到现实的强转移能力。

# 6 消融研究

# 6.1 世界模型机制的消融实验

我们首先对所提世界模型的核心设计选择进行消融研究，旨在理解不同的上下文建模机制如何影响长时间视频生成的稳定性。具体而言，我们调查以下因素：（i）用作视觉上下文的记忆帧数；（ii）固定参考帧的使用；（iii）在训练期间向上下文帧添加噪声的影响。实验变种。我们将完整的WoVR模型与三个消融变种进行比较：• WoVR w/o ref，去除了上下文窗口中的固定参考帧； WoVR w. mem $_ { | = 1 }$，仅使用单帧上下文； WoVR w/o noisy context，禁用训练期间对上下文帧的噪声注入。所有变种均在LIBERO-Spatial套件上进行训练和评估。我们使用1,500条VLA推演轨迹训练世界模型，并在24条保留轨迹上进行评估。定量结果。表4报告了在不同推演时间范围下通过LPIPS、FID和FVD测量的定量结果。与使用单帧上下文相比，采用带有固定参考锚点的多帧上下文在所有指标上显著提高了性能。

Table 4: Ablation study on world model mechanisms (LIBERO-Spatial). Rollout denotes the rollout horizon length.   

<table><tr><td></td><td></td><td colspan="4">Metrics</td></tr><tr><td>Method</td><td>Rollout</td><td>LPIPS↓</td><td>FID↓</td><td>FVD↓</td><td>FloLPIPS↓</td></tr><tr><td rowspan="3">WoVR (Ours)</td><td>512</td><td>0.091</td><td>36.687</td><td>73.493</td><td>0.154</td></tr><tr><td>256</td><td>0.069</td><td>27.238</td><td>63.948</td><td>0.110</td></tr><tr><td>128</td><td>0.051</td><td>20.780</td><td>49.017</td><td>0.081</td></tr><tr><td rowspan="3">WoVR w/o ref</td><td>512</td><td>0.133</td><td>73.942</td><td>123.502</td><td>0.168</td></tr><tr><td>256</td><td>0.089</td><td>49.406</td><td>86.000</td><td>0.116</td></tr><tr><td>128</td><td>0.064</td><td>35.559</td><td>86.146</td><td>0.090</td></tr><tr><td rowspan="3">WoVR w. mem=1</td><td>512</td><td>0.120</td><td>64.501</td><td>86.042</td><td>0.165</td></tr><tr><td>256</td><td>0.086</td><td>46.790</td><td>81.742</td><td>0.117</td></tr><tr><td>128</td><td>0.065</td><td>36.047</td><td>79.605</td><td>0.095</td></tr><tr><td rowspan="3">WoVR w/o noisy context</td><td>512</td><td>0.099</td><td>44.712</td><td>77.284</td><td>0.160</td></tr><tr><td>256</td><td>0.074</td><td>31.691</td><td>61.660</td><td>0.115</td></tr><tr><td>128</td><td>0.054</td><td>23.444</td><td>58.836</td><td>0.085</td></tr></table>

为了更好地理解这些定量趋势背后的失效模式，我们在图7中提供了定性比较。如图所示，没有固定参考框架或噪声背景的模型在长时间推演中表现出明显的空间漂移和对象消失现象，而完整的WoVR模型则在视觉上保持稳定并与真实标注数据一致。移除参考框架导致性能明确下降，尤其是在长推演期间。这一结果表明，用固定参考框架锚定背景有效地抑制了自回归反馈循环中的误差积累，这对于保持长时间视频生成的稳定性至关重要。此外，禁用背景帧上的噪声注入也会导致明显的性能下降。虽然在短推演中降幅适中，但随着推演长度的增加，这一差距变得更加明显。这一观察表明，向背景帧添加适度噪声能够通过减少对精确条件输入的过度依赖来提高长时间生成的鲁棒性，从而减轻训练和推理之间的差距。总体而言，这些结果表明，所提出的背景建模策略——结合固定参考框架、多帧记忆窗口和嘈杂背景增强——在稳定长时间视频生成中发挥着关键作用。这些机制使WoVR在闭环自回归推理下保持高保真度和时间一致性，为下游强化学习提供了更可靠的模拟器。

# 6.2 策略优化机制消融实验

接下来，我们在WoVR的策略优化流程中剔除关键组件，旨在了解不同设计选择如何影响下游VLA任务的表现。特别地，我们关注于促进稳定策略学习和有效利用已学得的世界模型的机制。实验设置。所有实验均在LIBERO-Spatial套件上进行，采用与第5.2节中描述的相同训练协议、数据预算和评估程序。具体而言，基础VLA策略是按照与Q2相同的演示设置进行预训练，策略优化则是采用基于世界模型的强化学习进行的。任务表现通过LIBERO-Spatial任务的平均成功率来衡量。

![](images/7.jpg)  

Figure 7: Qualitative ablation results on LIBERO-Spatial. Ablated variants exhibit error accumulation and visual drift under long-horizon rollouts, while the full WoVR model remains stable and consistent with the ground truth.

我们将完整的WoVR框架与以下去除变体进行比较：•WoVR w/o KIR，去除了基于关键帧的初始化，从世界模型中随机采样初始状态开始策略优化；•WoVR w/o PACE，禁用了世界模型与更新策略的共同演化，在策略优化期间保持世界模型不变。定量结果。表5报告了在LIBERO-Spatial套件上的成功率。完整的WoVR框架实现了最高的性能，平均成功率为0.815。去除基于关键帧的初始化导致性能显著下降，成功率降至0.782。该结果表明，KIR在通过提供有意义的初始状态来稳定早期策略学习方面发挥了重要作用。禁用世界模型的共同演化进一步导致性能降至0.71。这表明，持续使用更新的策略推演来优化世界模型对于维持模拟器的准确性和防止在策略优化过程中出现累积模型错误至关重要。

# 7 结论

在本研究中，我们从可靠性的角度重新审视了基于世界模型的强化学习在变换学习代理（VLA）策略中的应用。我们并没有假设学习得到的世界模型是一个可靠的模拟器，而是识别出在闭环想象交互中产生的虚假现象作为主要障碍：自回归误差累积和策略引起的分布转变可以系统性地破坏优化信号，导致强化学习利用模型的不准确性，而不是实际任务的进展。

Table 5: Ablation on policy optimization mechanisms on LIBERO-Spatial. Success rate is averaged over all tasks in the suite.   

<table><tr><td>Method</td><td>Success Rate ↑</td></tr><tr><td>WoVR (Ours)</td><td>0.815</td></tr><tr><td>WoVR w/o KIR</td><td>0.782</td></tr><tr><td>WoVR w/o PACE</td><td>0.710</td></tr></table>

为了在不完美的动态条件下使想象中的强化学习成为可能，我们引入了WoVR，一个关注幻觉的框架，该框架在三个互相关联的层面上控制幻觉。首先，通过构建一个在策略驱动生成下具有回放稳定性和可控操作的视频世界模型，我们增强了模拟器本身，提高了长期一致性。其次，由于残差预测误差是不可避免的，我们通过关键帧初始化回放（KIR）重塑交互协议，以减少有效误差深度，并将学习集中在动态必须正确的任务关键部分。第三，为了防止不断演变的策略漂出模拟器的训练分布，我们通过PACE维持策略与模拟器的一致性，这是一种政策对齐的共进化策略，可以在不需要持续在线监督的情况下减轻分布不匹配。对LIBERO和真实物体操作任务的大量实验表明，WoVR能够实现稳定的长期想象回放和有效的在政策优化，相较于模仿学习取得了显著的提升，并能可靠地迁移到物理机器人上。总体而言，我们的结果表明，学习到的世界模型可以作为强化学习的实用模拟器，当幻觉显式通过设计、交互和对齐进行调节时。然而，WoVR虽然减少了幻觉，但并未完全消除，特别是在极长时间范围或对接触高度敏感的情境中，它仍然依赖于学习的奖励建模和有限的真实数据精炼，因此更广泛的可靠性保障仍是未来研究的开放方向。

# References

[1] M. J. Kim, C. Finn, and P. Liang.Fine-tunig vision-language-action models: Optiizng speed and success. arXiv preprint arXiv:2502.19645, 2025.   
[2] K. Black, N. Brown, D. Driess, A. Esmail, M. Equi, C. Finn, N. Fusai, L. Groom, K. Hausman, B. Ichter, et al. $\pi _ { 0 }$ : A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024.   
[3] P. Intelligence, K. Black, N. Brown, J. Darpinian, K. Dhabalia, D. Driess, A. Esmail, M. Equi, CFinn, N. Fusai, M. Y. Galliker, D. Ghosh, L. Groom, K. Hausman, B. Ichter, S. Jakubczak, et al. $\pi _ { 0 . 5 }$ : a vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.   
[4] H. Li, Y. Chen, W. Cui, W. Liu, K. Liu, M. Zhou, Z. Zhang, and D. Zhao. Survey of visionlanguage-action models for embodied manipulation. arXiv preprint arXiv:2508.15201, 2025.   
[5] H. Zang, M. Wei, S. Xu, Y. Wu, Z. Guo, Y. Wang, H. Lin, L. Shi, Y. Xie, Z. Xu, Z. Liu, K. Chen, W. Tang, Q. Zhang, W. Zhang, C. Yu, and Y. Wang. Rlinf-vla: A unified and efficient framework for vla+rl training, 2025.   
[6] J. Liu, F. Gao, B. Wei, X. Chen, Q. Liao, Y. Wu, C. Yu, and Y. Wang. What can rl bring to vla generalization? an empirical study. arXiv preprint arXiv:2505.19789, 2026.   
[7] K. Chen, Z. Liu, T. Zhang, Z. Guo, S. Xu, H. Lin, H. Zang, X. Li, Q. Zhang, Z. Yu, G. Fan, T. Huang, Y. Wang, and C. Yu. $\pi _ { \tt R L }$ : Online rl fine-tuning for flow-based vision-language-action models, 2026.   
[8] Y.Chen, S. Tian, S. Liu, Y. Zhou, H. Li, and D. Zhao. Conrft: A reinorced fine-tuning method for vla models via consistency policy. In Proceedings of Robotics: Science and Systems, RSS 2025, Los Angeles, CA, USA, Jun 21-25, 2025, 2025. doi:10.15607/RSS.2025.XXI.019.   
[9] G. Lu, W. Guo, C. Zhang, Y. Zhou, H. Jiang, Z. Gao, Y. Tang, and Z. Wang. Vla-rl: Towards masterful and general robotic manipulation with scalable reinforcement learning. arXiv preprint arXiv:2505.18719, 2025.   
[10] Y. Li, X. Ma, J. Xu, Y. Cui, Z. Cui, Z. Han, L. Hua, T. Kong, Y. Liu, H. Niu, W. Peg, J. Qiao, Z. Ren, H. Shi, Z. Su, J. Tian, Y. Xiao, S. Zhang, L. Zheng, H. Li, and Y. Wu. Gr-rl: Going dexterous and precise for long-horizon robotic manipulation, 2025.   
[11] K. Lei, H. Li, D. Yu, Z. Wei, L. Guo, Z. Jiang, Z. Wang, S. Liang, and H. Xu. Rl-100: Performant robotic manipulation with real-world reinforcement learning, 2025.   
[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.   
[13] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. K. Li, Y. Wu, and D. Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.   
[14] D. Guo, D. Yang, H. Zhang, J. Song, R. Zhang, R. Xu, Q. Zhu, S. Ma, P. Wang, X. Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.   
[15] W. Cui, C. Zhao, S. Wei, J. Zhang, H. Geng, Y. Chen, and H. Wang. Gapartmanip: a large-scale dataset for generalizable and actionable part manipulation with material-agnostic articulated objects. In IEEE International Conference on Robotics and Automation. IEEE, 2025.   
[16] J. Luo, C. Xu, J. Wu, and S. Levine. Precise and dexterous robotic manipulation via humanin-the-loop reinforcement learning. Science Robotics, 10(105):eads5033, 2025.   
[17] H. Li, Y. Zuo, J. Yu, Y. Zhang, Z. Yang, K. Zhang, X. Zhu, Y. Zhang, T. Chen, G. Cui, et al. Simplevla-rl: Scaling vla training via reinforcement learning. arXiv preprint arXiv:2509.09674, 2025.   
[18] Z. Zheng, X. Peng, T. Yang, C. Shen, S. Li, H. Liu, Y. Zhou, T. Li, and Y. You. Open-sora: Democratizing efficient video production for all. arXiv preprint arXiv:2412.20404, 2024.   
[19] X. Peng, Z. Zheng, C. Shen, T. Young, X. Guo, B. Wang, H. Xu, H. Liu, M. Jiang, W. Li, et al. Open-sora 2.0: Training a commercial-level video generation model in $2 0 0 k$ arXiv preprint arXiv:2503.09642, 2025.   
[20] T. Wan, A. Wang, B. Ai, B. Wen, C. Mao, C.-W. Xie, D. Chen, F. Yu, H. Zhao, J. Yang, et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.   
[21] J. Xiao, Y. Yang, X. Chang, R. Chen, F. Xiong, M. Xu, W.-S. Zheng, and Q. Zhang. Worldenv: Leveraging world model as a virtual environment for vla post-training. arXiv preprint arXiv:2509.24948, 2025.   
[22] F. Zhu, Z. Yan, Z. Hong, Q. Shou, X. Ma, and S. Guo. Wmpo: World model-based policy optimization for vision-language-action models. arXiv preprint arXiv:2511.09515, 2025.   
[23] H. Li, P. Ding, R. Suo, Y. Wang, Z. Ge, D. Zang, K. Yu, M. Sun, H. Zhang, D. Wang, and W. Su. Vla-rft: Vision-language-action reinforcement fine-tuning with verified rewards in world simulators. arXiv preprint arXiv:2510.00406, 2025.   
[24] C. Yu, Y. Wang, Z. Guo, H. Lin, S. Xu, H. Zang, Q. Zhang, Y. Wu, C. Zhu, J. Hu, et al. Rlinf: Flexible and efficient large-scale reinforcement learning via macro-to-micro flow transformation. arXiv preprint arXiv:2509.15965, 2025.   
[25] X. Yuan, T. Mu, S. Tao, Y. Fang, M. Zhang, and H. Su. Policy decorator: Model-agnostic online refinement for large policy model, 2024.   
[6] M. Pan, S. Feng, Q. Zha, X. Li, J. Song, C. Qu, Y. Wang, C. Li, Z. Xiog, Z. Chen, Y. Liu, and J. Luo. Sop: A scalable online post-training system for vision-language-action models. arXiv preprint arXiv:2601.03044, 2026.   
[27] H. Zang, S. Yu, H. Lin, T. Zhou, Z. Huang, Z. Guo, X. Xu, J. Zhou, Y. Sheng, S. Zhang, F. Gao, W. Tang, Y. Yue, Q. Zhang, X. Chen, C. Yu, and Y. Wang. Rlinf-user: A unified and extensible system for real-world online policy learning in embodied ai, 2026.   
[28] X. He, C. Peng, Z. Liu, B. Wang, Y. Zhang, Q. Cui, F. Kang, B. Jiang, M. An, Y. Ren, B. Xu, H.-X. Guo, K. Gong, S. Wu, W. Li, X. Song, Y. Liu, Y. Li, and Y. Zhou. Matrixgame 2.0: An open-source real-time and streaming interactive world model. arXiv preprint arXiv:2508.13009, 2025.   
[29] Y. Zhang, C. Peng, B. Wang, P. Wang, Q. Zhu, F. Kang, B. Jiang, Z. Gao, E. Li, Y. Liu, and Y. Zhou. Matrix-game: Interactive world foundation model. arXiv preprint arXiv:2506.18701, 2025.   
[30] J. Li, J. Tang, Z. Xu, L. Wu, Y. Zhou, S. Shao, T. Yu, Z. Cao, and Q. Lu. Hunyuan-gamecraft: High-dynamic interactive game video generation with hybrid history condition. arXiv preprint arXiv:2506.17201, 2025.   
[31] J. Tang, J. Liu, J. Li, L. Wu, H. Yang, P. Zhao, S. Gong, X. Yuan, S. Shao, and Q. Lu. Hunyuan-gamecraft-2: Instruction-following interactive game world model. arXiv preprint arXiv:2511.23429, 2025.   
[32] X. Mao, S. Lin, Z. Li, C. Li, W. Peng, T. He, J. Pang, M. Chi, Y. Qiao, and K. Zhang. Yume: An interactive world generation model. arXiv preprint arXiv:2507.17744, 2025.   
[33] X. Mao, Z. Li, C. Li, X. Xu, K. Ying, T. He, J. Pang, Y. Qiao, and K. Zhang. Yume-1.5: A text-controlled interactive world generation model. arXiv preprint arXiv:2512.22096, 2025.   
[34] R. Team, Z. Gao, Q. Wang, Y. Zeng, J. Zhu, K. L. Cheng, Y. Li, H. Wang, Y. Xu, S. Ma, Y. Chen, J. Liu, Y. Cheng, Y. Yao, J. Zhu, Y. Meng, K. Zheng, Q. Bai, J. Chen, Z. Shen, Y. Yu, X. Zhu, Y. Shen, and H. Ouyang. Advancing open-source world models. arXiv preprint arXiv:2601.20540, 2026.   
X.H .   H .o in autoregressive video diffusion. arXiv preprint arXiv:2506.08009, 2025.   
[36] Y. Lu, Y. Zeng, H. Li, H. Ouyang, Q. Wang, K. L. Cheng, J. Zhu, H. Cao, Z. Zhang, X. Zhu, Y. Shen, and M. Zhang. Reward forcing: Efficient streaming video generation with rewarded distribution matching distillation. arXiv preprint arXiv:2512.04678, 2025.   
[37] H. Zhu, M. Zhao, G. He, H. Su, C. Li, and J. Zhu. Causal forcing: Autoregressive diffusion distillation done right for high-quality real-time interactive video generation. arXiv preprint arXiv:2602.02214, 2026.   
[8] T. Yin, Q. Zhang, R. Zhang, W. T. Freeman, F. Durand, E. Shechtman, and X. Huang. From slow bidirectional to fast autoregressive video diffusion models. arXiv preprint arXiv:2412.07772, 2025.   
[39] T. Yin, M. Gharbi, T. Park, R. Zhang, E. Shechtman, F. Durand, and W. T. Freeman. Improved distribution matching distillation for fast image synthesis. arXiv preprint arXiv:2405.14867, 2024.   
..ar . Z.h, Dr .. re T. ar.O diffusion with distribution matching distillation. arXiv preprint arXiv:2311.18828, 2024.   
[41] Y. Liao, P. Zhou, S. Huang, D. Yang, S. Chen, Y. Jiang, Y. Hu, J. Cai, S. Liu, J. Luo, L. Chen, S. Yan, M. Yao, and G. Ren. Genie envisioner: A unified world foundation platform for robotic manipulation. arXiv preprint arXiv:2508.05635, 2025.   
[42] Y. Jiang, S. Chen, S. Huang, L. Chen, P. Zhou, Y. Liao, X. He, C. Liu, H. Li, M. Yao, and G. Ren. Enerverse-ac: Envisioning embodied environments with action condition. arXiv preprint arXiv:2505.09723, 2025.   
[43] J. Quevedo, A. K. Sharma, Y. Sun, V. Suryavanshi, P. Liang, and S. Yang. Worldgym: World model as an environment for policy evaluation. arXiv preprint arXiv:2506.00613, 2025.   
[44] A. Bagchi, Z. Bao, H. Bharadhwaj, Y.-X. Wang, P. Tokmakov, and M. Hebert. Walk through paintings: Egocentric world models from internet priors. arXiv preprint arXiv:2601.15284, 2026.   
[45] F. Zhu, H. Wu, S. Guo, Y. Liu, C. Cheang, and T. Kong. Irasim: A fine-grained world model for robot manipulation. arXiv preprint arXiv:2406.14540, 2025.   
[46] Y. Guo, L. X. Shi, J. Chen, and C. Finn. Ctrl-world: A controllable generative world model for robot manipulation. arXiv preprint arXiv:2510.10125, 2025.   
[7] Y.Li, Y. Zhu, J. Wen, C. Shen, and Y. Xu. Wordeval: World model as real-worldrobot policis evaluator. arXiv preprint arXiv:2505.19017, 2025.   
[48] Y. Zhu, J. Feng, W. Zheng, Y. Gao, X. Tao, P. Wan, J. Zhou, and J. Lu. Astra: General interactive world model with autoregressive denoising. arXiv preprint arXiv:2512.08931, 2026.   
[49] Z. Jiang, K. Liu, Y. Qin, S. Tian, Y. Zheng, M. Zhou, C. Yu, H. Li, and D. Zhao. World4rl: Diffusion world models for policy refinement with reinforcement learning for robotic manipulation. arXiv preprint arXiv:2509.19080, 2025.   
[50] J. Shin, Z. Li, R. Zhang, J.-Y. Zhu, J. Park, E. Shechtman, and X. Huang. Motionstream: Real-time video generation with interactive motion controls. arXiv preprint arXiv:2511.01266, 2025.   
[51] S. Yang, W. Huang, R. Chu, Y. Xiao, Y. Zhao, X. Wang, M. Li, E. Xie, Y. Chen, Y. Lu, S. Han, and Y. Chen. Longlive: Real-time interactive long video generation. arXiv preprint arXiv:2509.22622, 2025.   
[52] P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saii, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, D. Podell, T. Dockhorn, Z. English, K. Lacey, A. Goodwin, Y. Marek, and R. Rombach. Scaling rectified flow transformers for high-resolution image synthesis. arXiv preprint arXiv:2403.03206, 2024.   
[53] B. Chen, D. M. Monso, Y. Du, M. Simchowitz, R. Tedrake, and V. Sitzmann. Diffusion forcing: Next-token prediction meets full-sequence diffusion. arXiv preprint arXiv:2407.01392, 2024.   
[54] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 586595, 2018.   
[55] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter. Gans trained by a two time-scale update rule converge to a local nash equilibrium. Advances in neural information processing systems, 30, 2017.   
[56] T. Unterthiner, S. Van Steenkiste, K. Kurach, R. Marinier, M. Michalski, and S. Gelly. Towards accurate generative models of video: A new metric & challenges. arXiv preprint arXiv:1812.01717, 2018.   
[57] D. Danier, F. Zhang, and D. Bull. Flolpips: A bespoke video quality metric for frame interpoation. arXiv preprint arXiv:2207.08119, 2022.   
[58] J. Pennington, P. Joshi, and A. Bhide. Develop custom physical ai foundation models with nvidia cosmos predict-2. https://developer.nvidia.com/blog/ develop-custom-physical-ai-foundation-models-with-nvidia-cosmos-predict-2/, June 11 2025. NVIDIA Developer Blog.   
[59] B. Liu, Y. Zhu, C. Gao, Y. Feng, Q. Liu, Y. Zhu, and P. Stone. Libero: Benchmarking knowledge transfer for lifelong robot learning. arXiv preprint arXiv:2306.03310, 2023.

# A GPU Allocation Strategy

The reinforcement-learning pipeline can be decomposed into three components: Generation, Simulator, and Training. In WoVR, the Simulator is instantiated by the learned world model, which generates the next observation given the current observation and action. In the rollout phase, Generation performs policy inference to produce an (optionally chunked) action from the current observation, while the Simulator executes the action and returns the next observation; this closed-loop interaction repeats until a batch of trajectories is collected. In the optimization phase, Training updates the VLA policy using the collected trajectories, after which the system alternates back to rollout for the next iteration.

Following the system abstraction in RLinf-VLA, WoVR adopts a collocated (shared) GPU allocation strategy, where the three RL pipeline components co-exist on the same set of GPUs, with the Simulator implemented as the world-model rollout module. Unlike physical simulators that require dedicated device-side state, WoVR's simulator is a neural network; thus, offload/onload can be naturally realized by swapping only the model parameters between GPU and host memory, without migrating any external simulator state. In its original form, collocated execution relied on frequent $\mathrm { G P U } \{  \mathrm { C P U }$ offload/onload to keep only one component resident on GPUs at a time; however, in embodied settings the simulator and generator must interact iteratively, making per-interaction offload/onload prohibitively expensive. Therefore, we use the modified collocated strategy: offload/onload for Generation and Simulator happens only at the beginning and end of the rollout phase, avoiding repeated transfers during closed-loop imagined interaction, as illustrated in Fig. 8.

![](images/8.jpg)  
Figure 8: Collocated GPU Allocation Strategy