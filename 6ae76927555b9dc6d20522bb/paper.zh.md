# Pixel Reasoner：利用好奇心驱动的强化学习激励像素空间推理

* 王浩哲 $^{1,2}$ , * Alex Su $^{1,3}$ , 任威明 $^{1,4}$ , 林方震 $^{2}$ , 陈文虎 $^{1,4}$ 滑铁卢大学 $^{1}$ , 香港科技大学 $^{2}$ , 中国科学技术大学 $^{3}$ , Vector研究所 $^{4}$

## 摘要

思维链推理已显著提升大语言模型（LLMs）在多个领域的性能。然而，这一推理过程一直局限于文本空间，限制了其在视觉密集型任务中的有效性。为解决这一局限，我们引入了像素空间推理的概念。在这一新颖框架中，视觉-语言模型（VLMs）配备了一系列视觉推理操作，例如放大和选择帧。这些操作使 VLMs 能够直接检查、查询并基于视觉证据进行推断，从而提升视觉任务的推理保真度。在 VLMs 中培养此类像素空间推理能力面临显著挑战，包括模型初始能力的失衡及其对新引入的像素空间操作的抵触。我们通过两阶段训练方法应对这些挑战。第一阶段使用合成的推理轨迹进行指令微调，使模型熟悉新的视觉操作。随后，强化学习（RL）阶段利用好奇心驱动的奖励机制，平衡像素空间推理与文本推理之间的探索。借助这些视觉操作，VLMs 能够与信息丰富的图像或视频等复杂视觉输入交互，主动收集所需信息。我们证明，该方法显著提升了 VLMs 在多种视觉推理基准上的性能。我们的 7B 参数模型 Pixel-Reasoner 在 V* bench 上达到 84% 的准确率，在 TallyQA-Complex 上达到 74%，在 InfographicsVQA 上达到 84%，标志着迄今开源模型所取得的最高精度。这些结果凸显了像素空间推理的重要性以及我们框架的有效性。

## 1 引言

近期的进展表明，视觉-语言模型（VLMs）在复杂推理能力的开发方面取得了显著成果。领先的模型在 MathVista [Lu et al., 2023]、MMMU [Yue et al., 2024]、MEGA-Bench [Chen et al., 2024] 等多种多模态推理基准测试中均表现出色。支撑这些最先进的 VLMs 的通用范式是：处理多模态查询以提取相关线索，随后仅通过文本格式进行推理过程（CoT [Wei et al., 2022]）。尽管取得了成功，但当前主流的文本推理范式存在固有的局限性：仅依赖文本文本来表达中间推理步骤，会限制视觉-语言模型（VLMs）在视觉密集型任务上所能达到的深度和准确性。由于缺乏与视觉输入的直接交互——例如绘制线条/标记、高亮显示区域或放大细节——阻碍了模型与信息丰富的图像进行互动的能力。因此，VLMs 往往难以捕捉细粒度的视觉细节，包括微小物体、细微的空间关系、嵌入式的小文本以及视频中的微妙动作。

![](images/1.jpg)  

Figure 1: Illustration of Pixel Reasoner. When asked a visually-rich question, Pixel-Reasoner first inspects the visual inputs. Then it iteratively refines its understanding and evolve its reasoning by leveraging visual operations, such as ZOOM-IN for images and SELECT-FRAMES for videos, ultimately arriving at a conclusion.  

Figure 2: The Learning Trap. Our approach combines a warm-start instruction tuning phase and curiosity-driven RL phase to overcome the learning trap.

这些局限性促使我们对视觉语言模型（VLMs）在推理过程中如何更无缝地参与视觉模态进行根本性的重新思考。由此引出我们的研究问题：

## 视觉语言模型能否在视觉模态内部更直接地执行推理步骤，利用计算性视觉操作作为动作来引导推理？

我们引入了像素空间推理（pixel-space reasoning）的概念，提出了一种新的范式：推理过程不仅限于文本化形式，而是积极融入直接作用于视觉输入的操作。模型不再仅仅将视觉观测结果转化为文本线索，而是在整个推理过程中主动操控和交互视觉信息——例如执行“放大”（ZOOM-IN）或“选择帧”（SELECT-FRAME）等操作。这些视觉操作成为其推理链中的关键步骤，使模型能够以更高的保真度检查、质疑并基于视觉证据进行推断。我们将该问题框架化为开发具备一系列视觉操作能力的视觉语言模型（VLM）。这一新颖框架涉及策略性地选择和应用于视觉输入的适当视觉操作，逐步深化理解、演进推理过程，并最终得出结论。 为赋予这种像素空间推理的新能力，我们遵循指令微调（instruction tuning）和强化学习（RL）的通用后训练范式。然而，培养像素空间推理面临重大挑战。首先，现有的 VLM 在执行预定义视觉操作方面表现出有限的零样本能力，因此需要细致的指令微调以建立对这些新视觉操作的基础理解。此初始训练阶段还必须保留模型固有的自我纠错能力，从而为后续 RL 阶段中的试错做好准备。其次，经过预热启动的模型在其成熟的文本推理能力与其新兴的像素空间推理能力之间存在显著的能力差异，这造成了阻碍有效获取像素空间推理的“学习陷阱”。一方面，模型在视觉操作方面的初始无能导致其获得的负面反馈多于文本推理；另一方面，相当一部分训练查询并不严格需要视觉操作，这使得模型可以绕过这些尚未充分发展的技能。这些因素束缚了像素空间推理的培养，导致过早停止使用视觉操作的努力，进而限制了像素空间推理的提升。

为应对这些挑战，我们的方法结合了冷启动指令微调阶段与强化学习阶段。在指令微调方面，我们合成了 7,500 条推理轨迹，旨在培养模型对视觉操作的掌握能力以及自我纠错能力。经过这一细致的冷启动指令微调后，我们的强化学习方法利用一种基于好奇心驱动的奖励机制，以平衡像素空间推理中的探索与利用，从而激励像素级推理。强化学习阶段从多个公开图像和视频数据集中收集了另外 7,500 个样本 [Feng et al., 2025, Xu et al., 2025]。最终模型 Pixel-Reasoner 基于 Qwen2.5-VL-7B [Bai et al., 2025] 构建，在多个包含丰富信息的图像/视频视觉推理基准测试（如 V\* [Wu and Xie, 2024]、TallyQA [Acharya et al., 2019]、MVBench [Li et al., 2024a] 和 InfographicsVQA [Mathew et al., 2021]）上均展现出显著的性能提升。在这些基准测试中，Pixel-Reasoner 取得了已知最佳开源性能，甚至超越了 Gemini-2.5-Pro [Team et al., 2024a] 和 GPT-4o [Hurst et al., 2024] 等专有模型。我们进一步开展了全面的消融研究，深入探讨我们的框架如何有效培养像素空间推理能力。我们的贡献如下：1. 首次引入像素空间推理的概念；2. 识别出在培养这种新型推理能力时存在的训练陷阱；3. 提出了一种新颖的两阶段后训练方法，包括细致的指令微调阶段和基于好奇心驱动的强化学习阶段；4. 在视觉密集型基准测试上，通过像素空间推理实现了最先进（state-of-the-art）的结果。

## 2 问题表述

我们引入了像素空间推理（pixel-space reasoning），这是一种新型范式，使模型能够直接对视觉输入应用操作，而非仅依赖文本推理。形式上，考虑一个视觉-语言查询 $\mathbf{x} = [V,L]$，其中 $V$ 表示视觉输入（例如图像或视频），$L$ 为文本查询。模型 $\pi_{\theta}$ 通过在像素空间和文本空间中进行迭代推理过程构建解 $\mathbf{y} = [y_1,\dots ,y_n]$。在每一步 $t$，模型根据初始查询 $\mathbf{x}$ 和所有先前推理步骤集合 $\mathbf{y}_{t - 1} = [y_1,\dots ,y_{t - 1}]$ 生成推理片段 $y_{t}\sim \pi_{\theta}(\cdot |\mathbf{x},\mathbf{y}_{t - 1})$。与主流的文本推理范式不同，像素空间推理允许每个推理步骤 $y_{t}$ 属于以下两种类型之一： \- 文本思考（Textual Thinking）：仅在文本领域内进行推理的步骤，例如计算方程或利用领域知识推导结论等。 \- 视觉操作（Visual Operations）：激活视觉操作以直接操纵或从视觉输入中提取信息的步骤。视觉操作 $y_{t}$ 涉及调用预定义函数 $f$，产生执行结果 $\mathbf{e}_t = f(y_t)$。例如，模型可能生成 $y_{t}$ 以触发 select\_frame 操作 $f_{\mathrm{SF}}$，并在 $y_{t}$ 中指定参数（例如 "target\_frame"），从而检索特定帧的视觉 token $\mathbf{e}_t$。随后，该推理步骤更新为 $y_{t} \leftarrow \text{concat}(y_{t}, \mathbf{e}_t)$，将执行结果 $\mathbf{e}_t$ 纳入以供后续推理使用。当生成指定的结束 token 时，该迭代推理过程结束。我们旨在通过强化学习（RL）培养像素空间推理能力，其目标是优化视觉-语言模型（VLM）策略 $\pi_{\theta}$，使其最大化数据集 $D$ 上的期望奖励：

$$
\max _ {\theta} \mathbb {E} \left[ r (\mathbf {x}, \mathbf {y}) \Big | \mathbf {x} \sim \mathcal {D}, \mathbf {y} \sim \pi_ {\theta} (\mathbf {y} | \mathbf {x}) \right]
$$

对于 $r(\mathbf{x}, \mathbf{y})$，一种常见的方法是采用二元正确性奖励（binary correctness reward），该奖励用于评估针对给定查询 $\mathbf{x}$ 所生成解 $\mathbf{y}$ 的正确性 [DeepSeek-AI et al., 2025, Liu et al., 2025]：

$$
r (\mathbf {x}, \mathbf {y}) = \left\{ \begin{array}{l l} 1 & \text { if   the   solution   y   contains   the   correct   answer   to   query   x }, \\ 0 & \text { otherwise }. \end{array} \right.
$$

在本研究中，我们关注两种类型的视觉输入：图像和视频。具体而言，我们考虑两种类型的视觉操作：ZOOM-IN 用于检查目标图像中指定区域的细节，以及 SELECT-FRAME 用于分析视频序列中的特定帧。这些视觉操作的详细协议见附录。

## 3 热启动指令微调

我们的目标是利用现有的视觉语言模型（VLMs）培养一种全新的像素空间推理范式。然而，一个显著的初始挑战是，诸如 Qwen2.5-VL-Instruct 等经过指令微调的模型在执行新型视觉操作方面表现出有限的零样本能力（如附录中的分析所示）。这种局限性可能源于其标准训练数据中缺乏此类交互操作。为了为后续强化学习中利用视觉操作奠定必要基础，本节将阐述我们在数据策展和指令微调方面的方法。 收集种子数据集：我们的数据策展流程旨在收集高质量的像素空间推理轨迹。这些轨迹旨在作为我们策略的专家演示，展示视觉操作的有效利用。因此，我们首先选择三个数据集：SA1B [Kirillov et al., 2023]、FineWeb [Ma et al., 2024] 和 STARQA [Wu et al., 2024]。这些数据集提供了多样化的模态和内容，涵盖具有广泛分割掩码的自然场景、多样化的网页以及需要情境推理的真实世界视频。在这三个数据集中，它们的高视觉复杂性为细粒度分析提供了丰富的视觉信息，而其明确的注释则作为轨迹合成的关键参考视觉线索。关于这些数据集的详细描述可在附录中找到。

![](images/2.jpg)  

Figure 3: Direct Distillation from GPT4o may generate "bypassing trajectories" where the model ignores the visual operations and performs textual correction trajectories by inserting reasoning. We thus adopt a template-based synthesis strategy.

定位参考视觉线索。为确保视觉操作对于解决视语言查询确实必要，我们选择或合成需要定位丰富视觉信息中细粒度视觉线索的查询。FineWeb 和 STARQA 数据集已提供与答案参考视觉线索配对的视语言查询。对于 SA1B 数据集，我们首先利用 GPT-4o 识别图像中的特定目标视觉细节，例如小物体或特定属性。随后，我们提示 GPT-4o 基于识别出的细节及对应图像生成自然语言查询，构建出必须定位该特定线索的细粒度视觉问题。 综合专家轨迹。基于筛选出的需进行细粒度视觉分析的视语言查询，我们随后使用 GPT-4o 综合专家轨迹。如图 3 (a) 所示，我们发现直接从 GPT-4o 进行蒸馏有时会导致“绕过轨迹”。在这种情况下，GPT-4o 偶尔能仅通过其文本推理能力绕过错误的视觉操作并得出正确答案。此类轨迹存在误导策略的风险，因为它们忽略了执行视觉操作时的错误结果。为缓解此问题并确保对综合轨迹的完全控制，我们采用基于模板的综合方法。如图 3 (b) 所示，该模板将像素空间推理轨迹结构化为一系列步骤：首先对整体视觉输入进行分析，接着触发特定的视觉操作以提取细粒度细节，然后对这些详细视觉线索进行分析，最终得出答案。为了按照此模板综合轨迹，我们利用与每个视语言查询关联的参考视觉线索。我们首先提示 GPT-4o 生成总结整个视觉输入的文本描述。然后，利用参考视觉线索，提示 GPT-4o 针对该线索进行更详细的文本分析。通过组合这些文本思维片段并纳入针对参考视觉线索的视觉操作，我们获得了一种有效交织文本推理与所需视觉操作的像素空间推理轨迹。除了有助于策略理解视觉操作有效利用的基本单次传递轨迹外，我们还合成了由错误引发的自我纠正轨迹。这些轨迹旨在保留并培养策略在遇到意外输入或执行过程中出现错误时做出适当反应的能力。如图 4 所示，我们通过故意选择不正确或不适当的视觉线索（如不相关的视频帧或过大的图像区域）来得出正确答案，从而综合此类轨迹。随后，我们在引入正确的参考视觉线索之前，插入针对这些干扰视觉线索的视觉操作和文本思维片段，从而模拟由错误引发的轨迹中的自我纠正行为。 热启动指令微调。我们将两种主要类型的像素空间推理轨迹纳入训练数据：单次传递轨迹和由错误引发的自我纠正轨迹。对于不需要细粒度视觉分析的视语言查询，我们还纳入了纯文本推理轨迹。这种混合数据组成使策略能够仅在必要时自适应地采用像素空间推理。我们采用标准的监督微调（SFT）损失进行训练。然而，我们对代表视觉操作执行输出的令牌以及在自我纠正轨迹中特别指定的错误视觉操作令牌应用损失掩码。屏蔽错误操作可防止策略学习执行错误动作。

![](images/3.jpg)  

Figure 5: RL Requires Incentives to Explore Pixel-space Reasoning. Without proper incentives, the policy learns to bypass the nascent pixel-space reasoning, resulting in declining RaPR.

![](images/4.jpg)  

Figure 6: The Training Trend of our Curiosity-Driven Reward Scheme. We leverage curiosity bonus to encourages exploration and efficiency penalty to punish excessive visual operations.

## 4 好奇心驱动的强化学习

预启动模型（warm-started model）通常在其能力方面存在显著差异：具备熟练的文本推理能力，但像素空间推理能力尚处于萌芽阶段。这种固有的不平衡形成了一个“学习陷阱”，阻碍了像素空间推理的发展，其根源在于两个相互协同的问题。首先，模型初期对视觉操作的掌握有限，经常导致失败或输出错误，从而相比基于文本的推理，产生更高频率的负面反馈。其次，相当一部分训练查询并未严格要求通过视觉处理才能给出正确响应，这使得模型可以忽视视觉操作的结果，或直接依赖其更擅长的文本推理。这种相互作用催生了一种有害的循环：初期的失败会抑制进一步尝试的意愿，导致模型过早放弃探索和掌握视觉操作。如图 5 所示，在使用标准强化学习 [DeepSeek-AI et al., 2025, Wang et al., 2025a] 训练预启动模型且缺乏适当激励的情况下，策略学会绕过尚未成熟的视觉操作。为了打破这一循环，我们提出了一种由好奇心驱动的奖励机制，旨在激励对像素空间推理的持续探索，该机制灵感来源于传统强化学习中由好奇心驱动的探索方法 [Pathak et al., 2017]。与仅依赖外在奖励以判断正确性不同，这一好奇心奖励专门激励执行像素空间操作的行为。通过对这种主动实践给予内在奖励，我们旨在增强模型初具雏形的视觉技能，并抵消因早期操作失败及随之而来的负面反馈所导致的探索受挫现象。这类似于一个由好奇心驱使的儿童，可能会反复尝试一项困难的运动任务，并从每次尝试中学习，而不是立即退回到一项更容易、已掌握的技能。具体而言，我们将此目标形式化为一个约束优化问题。令 $\mathbf{1}_{\mathrm{PR}}(\mathbf{y})$ 表示响应 $\mathbf{y}$ 使用像素空间推理的指示函数，$\mathbf{n}_{\mathrm{vo}}(\mathbf{y})$ 代表视觉操作的数量。目标是在精心设计的两个关键约束下最大化期望的正确性结果，以培养像素空间推理能力：

$$
\max _ {\theta} \mathbb {E} \left[ r (\mathbf {x}, \mathbf {y}) \Big | \mathbf {x} \sim \mathcal {D}, \mathbf {y} \sim \pi_ {\theta} (\mathbf {y} | \mathbf {x}) \right]\tag{1}
$$

$$
\text { subject   to } \quad \operatorname{RaPR} (\mathbf {x}) \doteq \mathbb {E} \left[ \mathbf {1} _ {\mathrm{PR}} (\mathbf {y}) \mid \mathbf {y} \sim \pi_ {\theta} (\mathbf {y} | \mathbf {x}) \right] \geq H, \mathbf {n} _ {\mathrm{vo}} (\mathbf {y}) \leq N\tag{2}
$$

在此，第一个约束涉及针对查询 $x$ 触发的像素空间推理比率（Rate of Pixel-space Reasoning, RaPR，发音同“rapper”）。我们规定，该比率在查询 $x$ 的所有推演轨迹 $y$ 上的平均值不得低于预设阈值 $H$。这一要求旨在促使策略在相当比例的查询中始终尝试像素空间推理，从而引导其探索这一较为陌生的推理路径。第二个约束对任何单个响应中所使用的视觉操作数量设定了上限 $N$。这确保了在鼓励探索的同时，计算保持高效，且不会导致单个响应的视觉处理过程过于复杂或冗长。通过拉格朗日松弛 [Lemaréchal, 2001]，该约束优化问题可转化为无约束问题，进而得到一个单一奖励函数。该技术常用于约束强化学习 [Achiam et al., 2017; Wang et al., 2022, 2023]。经转换后得到的修改奖励函数 $r'(\mathbf{x}, \mathbf{y})$ 详见附录：

$$
r ^ {\prime} (\mathbf {x}, \mathbf {y}) = r (\mathbf {x}, \mathbf {y}) + \alpha \cdot r _ {\text { curiosity }} (\mathbf {x}, \mathbf {y}) + \beta \cdot r _ {\text { penalty }} (\mathbf {y}),\tag{3}
$$

$$
\text { where } \quad r _ {\text { curiosity }} (\mathbf {x}, \mathbf {y}) = \max (\mathrm{H} - \operatorname{RaPR} (\mathbf {x}), 0) \cdot \mathbf {1} _ {\mathrm{PR}} (\mathbf {y})\tag{4}
$$

$$
r _ {\mathrm{penalty}} (\mathbf {y}) = \min (N - \mathbf {n} _ {\mathrm{vo}} (\mathbf {y}), 0)\tag{5}
$$

改进后的奖励函数包含两个附加项。第一项 $r_{\mathrm{curiosity}}(\mathbf{x}, \mathbf{y})$ 构成了我们好奇心机制的核心。它提供了一种内在奖励，直接鼓励模型满足其对像素空间操作的“好奇心”，特别是针对那些历史尝试频率较低的查询。类似于婴儿对未见环境或新颖交互的好奇与探索，当采用像素空间推理的程度 $\mathrm{RaPR}(\mathbf{x})$ 低于目标阈值 H 时，该项会为响应 y 提供采用像素空间推理的额外奖励（bonus）。这一好奇心奖励有效地降低了尝试视觉操作的激活能，使模型更具“探究性”并愿意涉足不确定性较高的推理路径。第二项 $r_{\mathrm{penalty}}(\mathbf{y})$ 在响应层面充当效率惩罚，通过考量执行的视觉操作数量 $\mathbf{n}_{\mathrm{vo}}(\mathbf{y})$ 相对于期望最大值 N 的比例，对视觉操作中的冗余进行惩罚。系数 $\alpha\geq0$ 和 $\beta\geq0$ 为非负的拉格朗日乘子。这些乘子可以自动调整，例如通过对偶梯度下降 [Bishop and Nasrabadi, 2006, Wang et al., 2020]，也可以设为预定义的超参数 [Wang et al., 2022]。出于简便考虑，我们在实验中采用后者。我们在附录中提供了一个具体示例，以说明这些超参数如何体现我们对策略的预期属性。该奖励方案提供了一种动态奖励机制，随着训练的进行自动调整探索奖励。如图 6 所示，好奇心奖励被设计为在训练初期 RaPR 较低时达到最高，从而积极激励探索。随着策略掌握像素空间推理能力，该奖励自然减弱。这种动态特性防止了策略出现“奖励黑客”现象——即策略可能学会过度依赖探索奖励而非优化任务正确性。

## 5 实验

本节首先概述训练与评估设置，随后探讨像素空间推理的有效性，并研究培养像素空间推理的关键因素。训练数据与评估设置：利用第3节所述的数据构建流程，我们组装了一个包含7,500条轨迹的数据集，用于预热指令微调。该数据集包括使用GPT-4o合成的5,500条像素空间推理轨迹，涵盖图像、网页和视频等领域。同时，我们纳入2,000条文本空间推理轨迹以平衡视觉操作的使用。在强化学习（RL）阶段，我们从SFT数据集、InfographicVQA [Mathew et al., 2021] 以及公开可用数据集 [Xu et al., 2025, Wu et al., 2024] 中构建了15,000个查询。有关数据集组成的详细信息请参阅附录。

我们使用贪婪解码在四个具有代表性的多模态基准测试上评估了我们的模型及其他基线方法：TallyQA、V*、InfographicVQA 和 MVBench。该选择涵盖了广泛的视觉理解任务，从细粒度的物体识别到静态和动态场景中的高层推理。具体而言，V*（V-Star）[Wu and Xie, 2024] 评估多模态大语言模型（MLLMs）处理高分辨率、视觉复杂图像并关注细粒度视觉细节的能力。TallyQA [Acharya et al., 2019] 包含需要对物体数量进行推理的问题，通常要求模型在复杂场景中定位、区分并统计物体。MVBench [Li et al., 2024a] 是一个综合性基准测试，旨在评估多模态大语言模型在 20 项具有挑战性的视频任务上的时间理解能力，这需要超越静态图像分析的推理能力。InfographicVQA [Mathew et al., 2021] 评估模型理解融合文本与视觉内容的复杂信息图图像的能力，包括图表、示意图和带注释的图像。在该基准测试上取得成功需要解析布局、读取嵌入式文本，并将视觉元素与语义意义联系起来。

Table 1: Our main results on the four evaluated benchmarks.

<table><tr><td>Model Metric</td><td>Size</td><td>V* Bench Acc</td><td>TallyQA-complex Acc</td><td>MVBench-test Acc</td><td>InfoVQA-test ANLS</td></tr><tr><td colspan="6">Models w/o Tools</td></tr><tr><td>GPT-4o</td><td>-</td><td>62.8</td><td>73.0</td><td>64.6</td><td>80.7</td></tr><tr><td>Gemini-2.0-Flash</td><td>-</td><td>73.2</td><td>73.8</td><td>-</td><td>86.5</td></tr><tr><td>Gemini-2.5-Pro</td><td>-</td><td>79.2</td><td>74.0</td><td>-</td><td>84.0</td></tr><tr><td>Qwen2.5-VL</td><td>7B</td><td>70.4</td><td>68.6</td><td>63.8</td><td>80.7</td></tr><tr><td>Video-R1</td><td>7B</td><td>51.2</td><td>42.6</td><td>63.9</td><td>67.9</td></tr><tr><td>LongLLava</td><td>13B</td><td>68.5</td><td>64.6</td><td>54.6</td><td>65.4</td></tr><tr><td>Gemma3</td><td>27B</td><td>62.3</td><td>54.3</td><td>56.8</td><td>59.4</td></tr><tr><td colspan="6">Models with Tools</td></tr><tr><td>Visual Sketchpad (GPT-4o)</td><td>-</td><td>80.4</td><td>-</td><td>-</td><td>-</td></tr><tr><td>IVM-Enhance (GPT-4V)</td><td>-</td><td>81.2</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaLI-3-VPD</td><td>5B</td><td>70.9</td><td>-</td><td>-</td><td>-</td></tr><tr><td>SEAL</td><td>7B</td><td>74.8</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaLI-X-VPD</td><td>55B</td><td>76.6</td><td>-</td><td>-</td><td>-</td></tr><tr><td colspan="6">Ours (Initialized from Qwen2.5-VL-7B)</td></tr><tr><td>Pixel-Reasoner</td><td>7B</td><td>84.3</td><td>73.8</td><td>67.8</td><td>84.0</td></tr><tr><td colspan="6">Ablation Baselines (Ablated from Pixel-Reasoner)</td></tr><tr><td>Warm-Start Model (w/o RL)</td><td>7B</td><td>79.0</td><td>67.9</td><td>59.0</td><td>74.3</td></tr><tr><td>RL w/o Curiosity</td><td>7B</td><td>81.1</td><td>71.8</td><td>66.4</td><td>80.7</td></tr><tr><td>RL w/o Warm-Start</td><td>7B</td><td>81.7</td><td>72.2</td><td>65.6</td><td>81.2</td></tr><tr><td>RL w/o Correction-Data</td><td>7B</td><td>80.1</td><td>69.8</td><td>63.6</td><td>78.2</td></tr></table>

对比模型与实现。我们与多种模型进行了对比。\- 无工具模型：我们包含了 GPT-4o [Hurst et al., 2024]、Gemini-2.0-Flash [Team et al., 2024b] 和 Gemini-2.5-Pro [Team et al., 2024a]。这些模型无法使用工具，仅通过思维链进行回答。我们还纳入了 Qwen2.5-VL [Bai et al., 2025] 和 Gemma3 [Team et al., 2025]，以展示通用视觉语言模型（VLM）的性能。此外，由于算法相似性，我们还对比了基于强化学习的 VLM 模型 Video-R1 [Feng et al., 2025]。进一步地，我们加入了 LongLlava [Wang et al., 2024]，因为其旨在扩展图像输入规模以处理高分辨率图像（V*）和长视频序列（MVBench）。\- 有工具模型：我们包含了 Visual Sketchpad [Hu et al., 2024a]，该模型赋能 GPT-4o 使用放大、深度等不同工具。我们还纳入了指令引导的视觉掩码方法 [Zheng et al., 2024]，该方法可在给定图像中高亮显示目标区域。最后，我们加入了视觉程序蒸馏（VPD）[Hu et al., 2024b]，旨在将工具推理能力蒸馏至 PaLI 等闭源 VLM 中。这些模型专为 V* Bench 基准测试设计。我们从原始 V* Bench 论文中引入了 SEAL [Wu and Xie, 2024]，该方法利用视觉引导搜索工具来增强对高分辨率图像的理解。Pixel-Reasoner 在 $8 \times A800(80G)$ GPU 上训练，分别使用 Open-R1 和 OpenRLHF 进行指令微调与强化学习。鉴于优势消失问题 [Wang et al., 2025a]，我们采用带有选择性样本中继的 GRPO [DeepSeek-AI et al., 2025]。我们将在附录中提供详细的训练信息，并开源代码、模型和数据以支持可复现性。

## 5.1 主要结果

表1显示，Pixel-Reasoner在全部四个基准测试中均取得了最高的开源模型成绩。值得注意的是，参数量仅为7B的Pixel-Reasoner不仅在所有基准测试中大幅超越了包括27B参数的Gemma3在内的更大规模开源模型，还击败了依赖外部工具的专业模型（如基于GPT-4V的IVM-Enhance）。此外，Pixel-Reasoner的卓越能力延伸至超越领先的专有模型，其在V-star Bench上以5.1个百分点的优势领先于Gemini-2.5-Pro（84.3 vs 79.2），并在所列所有模型中获得最高总分。 我们观察到，强化学习（RL）训练对取得优异结果至关重要。我们的消融实验模型“Warm-Start Model (w/o RL)”在许多基准测试中的表现甚至低于原始检查点Qwen2.5-VL。经过RL训练后，其性能跃升至最先进水平（SoTA）。这反映了RL训练对于培养像素级推理能力的必要性。RL阶段的关键优势在于其能够克服第4节中识别出的“学习陷阱”。与依赖静态专家演示的监督式微调不同，RL允许模型主动探索初生的像素空间操作，并通过试错进行学习。这种探索对于构建稳健的策略至关重要，可防止模型退回到其更强健但已存在的文本推理路径。

![](images/5.jpg)

![](images/6.jpg)

![](images/7.jpg)  

Figure 7: Trainig Dynamics of Ablation Baselines. During RL training, different baselines show different trends in triggering pixel-space reasoning (Left), and the error rate of utilizing visual operations (Middle). Our curiosity-driven reward scheme effectively cultivates pixel-space reasoning by actively practicing and enhancing this nascent ability, as evidenced by the narrowed gap in return between the two reasoning paradigms (Right).

性能结果深刻印证了我们提出的像素空间推理范式的巨大潜力。在将 Pixel-Reasoner 与消融基线“无好奇心的强化学习（RL w/o Curiosity）”和“无预热的强化学习（RL w/o Warm-Start）”进行对比时，这一潜力得到了进一步凸显。由于缺乏足够的激励措施且对视觉操作的利用能力有限，这些基线最终退化为文本空间推理，导致在各基准测试上的平均性能下降了 2.5 个百分点。这些实证收益验证了像素空间推理的有效性——通过使模型能够主动参与视觉操作，这种新的推理范式促进了更精确的视觉理解，从而增强了推理能力。

## 5.2 探究“学习陷阱”：培养像素空间推理的关键因素

本节通过分析强化学习（RL）中培养像素空间推理的两个关键因素来探究“学习陷阱”：首先，策略在利用视觉操作方面的基础熟练度；其次，激励措施在鼓励 RL 过程中采用像素空间推理中的作用。为了更深入地理解表 1 中的结果，我们分析了各种基线的训练动态，如图 7 所示。具体而言，左图显示了采用像素空间推理策略的训练 rollout 比例，中图指示了执行视觉操作相关的错误率，右图比较了两种推理范式之间的预期正确性，突出了这两种能力随训练时间变化的差异。此外，附录提供了绕过像素空间推理的具体轨迹示例，从而说明了“学习陷阱”。 有效利用视觉操作需要指令微调。一个关键的发现是，细致的热身启动指令微调对于提升策略对视觉操作的掌握程度及其自我纠错能力至关重要。为了证明这一点，我们分析了源自三种不同指令微调模型的 RL 训练动态：(a) 热身启动模型（Warm-Start Model），该模型经历了提出的热身启动指令微调阶段。(b) 无纠错模型（No-Correction Model），仅使用单遍专家轨迹进行微调，但不包含由错误引发的自我纠正轨迹。(c) 零样本模型（Zero-Shot Model），即 Qwen2.5-VL-Instruct，使用可用的视觉操作零样本提示。训练动态揭示了截然不同的结果： \- 零样本模型（橙色线条）以约 20% 的较低 RaPR（Reasoning with pixel-space Actions Proportion，基于像素动作的推理比例）开始，该比例在 RL 过程中逐渐下降并最终降至零。这种触发视觉操作的初始低倾向导致其在视觉操作上获得的练习不足。因此，与更成熟的文本推理相比，其初步的像素空间推理带来的预期回报较低，从而导致 RaPR 不断降低。这说明初始视觉操作熟练度的有限性会形成一种有害循环，阻碍像素空间推理的发展。由于视觉操作的使用极少，其视觉操作错误率也保持在较低水平。 \- 无纠错模型（蓝色线条）仅通过单遍专家轨迹训练，最初表现出 RaPR 的增加，表明其有尝试视觉操作的倾向。然而，这一趋势很快被视觉操作失败率的显著且持续上升所掩盖。高错误率凸显了该模型无法有效应对视觉任务中意外或错误结果的能力。这种缺陷直接源于其指令微调阶段缺乏由错误引发的自我纠正轨迹。因此，策略陷入了一种奖励作弊循环：它通过表面执行视觉操作获得好奇心奖励（增加了 RaPR），但忽略了由此产生的错误，最终依赖其文本推理得出最终答案并确保持续的正确性奖励。 \- 相比之下，热身启动模型（紫色线条，即“PixelReasoner”）作为 RL 的基础并得到适当的激励，使得像素空间推理的成功培养成为可能，同时未出现视觉操作过高的错误率。这强调了热身启动阶段提供的全面指令微调的重要性。 培养新型推理能力需要激励措施。为了评估激励措施的影响，我们比较了从热身启动模型出发、带有和不带有好奇心驱动激励措施的 RL 训练动态。 \- 不带好奇心的标准 RL（灰色线条）。曲线显示视觉操作的使用率（RaPR）持续下降，在 240 个梯度步内从约 0.55 降至 0。这种下降是因为在没有特定探索动力的情况下，策略倾向于使用其更发达的文本推理，而非初期能力较弱的像素空间推理。随着视觉操作使用的减少，其失败率保持在较低水平。

\- 我们的模型（紫色曲线）同样以热启动模型为起点，但引入了基于好奇心的探索奖励，展现出更为复杂且最终取得成功的轨迹。在最初的50个梯度步中，Pixel-Reasoner 的 RaPR 出现下降，随后在约150个梯度步内进入平台期。在此阶段，尽管像素空间推理相对于文本推理处于劣势（如图7右侧所示），策略仍受好奇心奖励驱动，持续探索像素空间推理。直到200个梯度步后，策略才开始有效利用像素空间推理的优势。其 RaPR 主动且显著上升，同时视觉操作的低失败率保持稳定。这表明，稳健的热启动指令微调与基于好奇心的激励相结合，使策略不仅能够进行探索，还能掌握新的像素空间推理能力。此外需注意，由于训练查询中视觉密集型任务占比较高，Pixel-Reasoner 的 RaPR 相对较高，达到 $80\%$。测试集的曲线见附录。

## 6 相关工作

视觉语言模型的训练后优化。指令微调（instruction tuning）和强化学习 [Ouyang et al., 2022, Wang et al., 2025b,c] 等训练后技术对于将大型视觉语言模型（VLMs）适配到超出初始预训练的复杂任务至关重要。LLaVA [Liu et al., 2023]、Llava-OV [Li et al., 2024b]、Infinity-MM [Gu et al., 2024] 和 MAmmoTH-VL [Guo et al., 2024] 表明，扩展指令微调数据集并增加任务多样性可显著提升 VLM 在各类多模态基准测试中的泛化能力。最近，越来越多的研究将强化学习应用于多模态领域 [Deng et al., 2025, Huang et al., 2025, Feng et al., 2025]。这些方法通常采用多阶段流程，首先对昂贵的数据蒸馏数据进行监督微调（SFT），然后应用强化学习进一步精炼模型的推理能力。VL-Rethinker [Wang et al., 2025a] 探索了更直接的强化学习方法以培养 VLM 的慢思考能力，并引入了选择性样本回放（SSR）以应对 GRPO 中的优势消失问题。 配备工具的视觉语言模型。近期的研究探讨了通过外部工具增强 VLM 或使其能够对输入执行像素级操作。Chain-of-Manipulation [Qi et al., 2025] 和视觉程序蒸馏（VPD）[Hu et al., 2024b] 专注于训练模型有效利用工具或蒸馏基于工具的推理。Visual Sketchpad [Hu et al., 2024a] 为 GPT-4o 等模型配备了深度感知和 Python 绘图等工具。像 o3 [Jaech et al., 2024] 这样的模型展示了通过动态应用缩放或翻转等操作来“用图像思考”的能力，从而提升视觉理解能力。特定的工具如指令引导视觉掩码（Instruction-Guided Visual Masking）[Zheng et al., 2024] 和 SEAL [Wu and Xie, 2024] 已被集成到这些框架中。

## 7 结论

在本文中，我们首次展示了如何激励现有视觉-语言模型进行像素空间推理。我们的热启动指令微调与好奇心驱动强化学习对于实现最先进的性能均至关重要。然而，目前我们的工作仍局限于两种基本操作，尚不足以应对更广泛的复杂任务。我们的框架易于扩展至其他操作，例如深度图生成、图像搜索等。未来，研究社区可共同努力，不仅丰富视觉操作库，还开发更复杂的内在奖励机制以支持像素空间推理，从而构建能力更强的视觉-语言模型。

## References

Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. arXiv preprint arXiv:2310.02255, 2023.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9556–9567, 2024.

Jiacheng Chen, Tianhao Liang, Sherman Siu, Zhengqing Wang, Kai Wang, Yubo Wang, Yuansheng Ni, Wang Zhu, Ziyan Jiang, Bohan Lyu, et al. Mega-bench: Scaling multimodal evaluation to over 500 real-world tasks. arXiv preprint arXiv:2410.10563, 2024.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022.

Kaituo Feng, Kaixiong Gong, Bohao Li, Zonghao Guo, Yibing Wang, Tianshuo Peng, Benyou Wang, and Xiangyu Yue. Video-r1: Reinforcing video reasoning in mllms. arXiv preprint arXiv:2503.21776, 2025.

Guowei Xu, Peng Jin, Hao Li, Yibing Song, Lichao Sun, and Li Yuan. Llava-cot: Let vision language models reason step-by-step, 2025. URL https://arxiv.org/abs/2411.10440.

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

Penghao Wu and Saining Xie. V?: Guided visual search as a core mechanism in multimodal llms. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13084–13094, 2024.

Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In Proceedings of the AAAI conference on artificial intelligence, volume 33, pages 8076–8084, 2019.

Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 22195–22206, 2024a.

Minesh Mathew, Viraj Bagal, Rubèn Pérez Tito, Dimosthenis Karatzas, Ernest Valveny, and CV Jawahar. Infographicvqa. 2022 ieee. In CVF Winter Conference on Applications of Computer Vision (WACV), pages 2582–2591, 2021.

Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024a.

Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024.

DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bingxuan Wang, Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jiawei Wang, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong,

Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao, Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen, R. L. Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shutting Pan, S. S. Li, Shuang Zhou, Shaoqing Wu, Shengfeng Ye, Tao Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wanjia Zhao, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, W. L. Xiao, Wei An, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xiaowen Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y. K. Li, Y. Q. Wang, Y. X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Y. X. Zhu, Yanhong Xu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Ying Tang, Yukun Zha, Yuting Yan, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhicheng Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning, 2025. URL https://arxiv.org/abs/2501.12948.

Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding r1-zero-like training: A critical perspective. arXiv preprint arXiv:2503.20783, 2025.

Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, and Ross Girshick. Segment anything, 2023. URL https://arxiv.org/abs/2304.02643.

Xueguang Ma, Shengyao Zhuang, Bevan Koopman, Guido Zuccon, Wenhu Chen, and Jimmy Lin. Visa: Retrieval augmented generation with visual source attribution, 2024. URL https://arxiv.org/abs/2412.14457.

Bo Wu, Shoubin Yu, Zhenfang Chen, Joshua B Tenenbaum, and Chuang Gan. Star: A benchmark for situated reasoning in real-world videos, 2024. URL https://arxiv.org/abs/2405.09711.

Haozhe Wang, Chao Qu, Zuming Huang, Wei Chu, Fangzhen Lin, and Wenhu Chen. Vl-rethinker: Incentivizing self-reflection of vision-language models with reinforcement learning. arXiv preprint arXiv:2504.08837, 2025a.

Deepak Pathak, Pulkit Agrawal, Alexei A Efros, and Trevor Darrell. Curiosity-driven exploration by self-supervised prediction. In International conference on machine learning, pages 2778–2787. PMLR, 2017.

Claude Lemaréchal. Lagrangian relaxation. Computational combinatorial optimization: optimal or provably near-optimal solutions, pages 112–156, 2001.

Joshua Achiam, David Held, Aviv Tamar, and Pieter Abbeel. Constrained policy optimization. In International conference on machine learning, pages 22–31. PMLR, 2017.

Haozhe Wang, Chao Du, Panyan Fang, Shuo Yuan, Xuming He, Liang Wang, and Bo Zheng. Roi-constrained bidding via curriculum-guided bayesian reinforcement learning. In Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 4021–4031, 2022.

Haozhe Wang, Chao Du, Panyan Fang, Li He, Liang Wang, and Bo Zheng. Adversarial constrained bidding via minimax regret optimization with causality-aware reinforcement learning. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 2314–2325, 2023.

Christopher M Bishop and Nasser M Nasrabadi. Pattern recognition and machine learning, volume 4. Springer, 2006.

Haozhe Wang, Jiale Zhou, and Xuming He. Learning context-aware task reasoning for efficient meta-reinforcement learning. arXiv preprint arXiv:2003.01373, 2020.

Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024b.

Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, et al. Gemma 3 technical report. arXiv preprint arXiv:2503.19786, 2025.

Xidong Wang, Dingjie Song, Shunian Chen, Chen Zhang, and Benyou Wang. Longllava: Scaling multi-modal llms to 1000 images efficiently via a hybrid architecture. arXiv preprint arXiv:2409.02889, 2024.

Yushi Hu, Weijia Shi, Xingyu Fu, Dan Roth, Mari Ostendorf, Luke Zettlemoyer, Noah A Smith, and Ranjay Krishna. Visual sketchpad: Sketching as a visual chain of thought for multimodal language models. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024a.

Jinliang Zheng, Jianxiong Li, Sijie Cheng, Yinan Zheng, Jiaming Li, Jihao Liu, Yu Liu, Jingjing Liu, and Xianyuan Zhan. Instruction-guided visual masking. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.

Yushi Hu, Otilia Stretcu, Chun-Ta Lu, Krishnamurthy Viswanathan, Kenji Hata, Enming Luo, Ranjay Krishna, and Ariel Fuxman. Visual program distillation: Distilling tools and programmatic reasoning into vision-language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9590–9601, 2024b.

Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow instructions with human feedback. Advances in neural information processing systems, 35:27730–27744, 2022.

Haozhe Wang, Haoran Que, Qixin Xu, Minghao Liu, Wangchunshu Zhou, Jiazhan Feng, Wanjun Zhong, Wei Ye, Tong Yang, Wenhao Huang, et al. Reverse-engineered reasoning for open-ended generation. arXiv preprint arXiv:2509.06160, 2025b.

Haozhe Wang, Qixin Xu, Che Liu, Junhong Wu, Fangzhen Lin, and Wenhu Chen. Emergent hierarchical reasoning in llms through reinforcement learning. arXiv preprint arXiv:2509.03646, 2025c.

Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36:34892–34916, 2023.

Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024b.

Shuhao Gu, Jialing Zhang, Siyuan Zhou, Kevin Yu, Zhaohu Xing, Liangdong Wang, Zhou Cao, Jintao Jia, Zhuoyi Zhang, Yixuan Wang, et al. Infinity-mm: Scaling multimodal performance with large-scale and high-quality instruction data. arXiv preprint arXiv:2410.18558, 2024.

Jarvis Guo, Tuney Zheng, Yuelin Bai, Bo Li, Yubo Wang, King Zhu, Yizhi Li, Graham Neubig, Wenhu Chen, and Xiang Yue. Mammoth-vl: Eliciting multimodal reasoning with instruction tuning at scale. arXiv preprint arXiv:2412.05237, 2024.

Yihe Deng, Hritik Bansal, Fan Yin, Nanyun Peng, Wei Wang, and Kai-Wei Chang. Openvlthinker: An early exploration to complex vision-language reasoning via iterative self-improvement. arXiv preprint arXiv:2503.17352, 2025.

Wenxuan Huang, Bohan Jia, Zijie Zhai, Shaosheng Cao, Zheyu Ye, Fei Zhao, Zhe Xu, Yao Hu, and Shaohui Lin. Vision-r1: Incentivizing reasoning capability in multimodal large language models, 2025. URL https://arxiv.org/abs/2503.06749.

Ji Qi, Ming Ding, Weihan Wang, Yushi Bai, Qingsong Lv, Wenyi Hong, Bin Xu, Lei Hou, Juanzi Li, Yuxiao Dong, and Jie Tang. Cogcom: A visual language model with chain-of-manipulations reasoning, 2025. URL https://arxiv.org/abs/2402.04236.

Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. Openai o1 system card. arXiv preprint arXiv:2412.16720, 2024.

## Appendix

## A Limitations

In this work, we pose a fundamental rethinking of vision-language reasoning, and introduce the concept of pixel-space reasoning. While we show the effectiveness of our approach to cultivating pixel-space reasoning, this improvement is still bottleneck-ed by limited data that spans across tasks and contents. In addition, we focus on two specific visual operations to handle primary media formats of images and videos. In the future, we endeavor to include more visual operations and examine the effectiveness of pixel-space reasoning on more diverse collections of tasks.

## B Derivations of Curiosity-Driven Reward

The primary objective is to maximize the expected correctness outcome, formalized as a constrained optimization problem. Let $r(\mathbf{x}, \mathbf{y})$ be the original correctness reward for a query x and response y. The policy generating responses is denoted by $\pi_{\theta}(\mathbf{y}|\mathbf{x})$ .

The optimization problem is:

$$
\max _ {\theta} \mathbb {E} \left[ r (\mathbf {x}, \mathbf {y}) \Big | \mathbf {x} \sim \mathcal {D}, \mathbf {y} \sim \pi_ {\theta} (\mathbf {y} | \mathbf {x}) \right]\tag{6}
$$

$$
\text { subject   to } \quad C _ {1} (\theta ; \mathbf {x}) \equiv \operatorname{RaPR} (\mathbf {x}) - H \geq 0\tag{7}
$$

$$
C _ {2} (\mathbf {y}) \equiv \mathrm{N} - \mathbf {n} _ {\mathrm{vo}} (\mathbf {y}) \geq 0\tag{8}
$$

where:

\- $\mathrm{RaPR}(\mathbf{x}) \doteq \mathbb{E}\left[\mathbf{1}_{\mathrm{PR}}(\mathbf{y}) \mid \mathbf{y} \sim \pi_{\theta}(\mathbf{y}|\mathbf{x})\right]$ is the Rate of Pixel-space Reasoning for query $\mathbf{x}$ .

\- H is a predefined minimum threshold for $\mathrm{RaPR}(\mathbf{x})$ .

\- $\mathbf{n}_{\mathrm{vo}}(\mathbf{y})$ is the number of visual operations in response $\mathbf{y}$ .

\- N is a predefined upper bound on $\mathbf{n}_{\mathrm{vo}}(\mathbf{y})$ .

Constraint (7) is an expectation-level constraint for a given query x, while constraint (8) applies to each individual response y.

To incorporate these constraints into the objective, a common technique is the method of Lagrangian Relaxation. For a maximization problem, this typically involves subtracting terms proportional to the constraint violations (when constraints are written as $g(x) \leq 0$ ) from the original objective function $r(\mathbf{x}, \mathbf{y})$ . If we rewrite our constraints as $g_{1}(\theta; \mathbf{x}) \equiv \mathrm{H} - \mathrm{RaPR}(\mathbf{x}) \leq 0$ and $g_{2}(\mathbf{y}) \equiv \mathbf{n}_{\mathrm{vo}}(\mathbf{y}) - \mathrm{N} \leq 0$ , the standard Lagrangian modification to the per-instance reward would be:

$$
r _ {\text { Lagrangian }} (\mathbf {x}, \mathbf {y}; \theta) = r (\mathbf {x}, \mathbf {y}) - \lambda_ {1} (\mathrm{H} - \operatorname{RaPR} (\mathbf {x})) - \lambda_ {2} (\mathbf {n} _ {\mathrm{vo}} (\mathbf {y}) - \mathrm{N})\tag{9}
$$

where $\lambda_{1},\lambda_{2}\geq0$ are Lagrange multipliers. The overall optimization objective would then be to maximize $\mathbb{E}\left[r_{\mathrm{Lagrangian}}(\mathbf{x},\mathbf{y};\theta)\right]$ with respect to $\theta$ , and to minimize with respect to the multipliers.

However, directly applying this standard formulation has two problems. Firstly, this formulation has an over-satisfaction issue. The term $-\lambda_{2}(\mathbf{n}_{\mathrm{vo}}(\mathbf{y})-\mathrm{N})$ would provide a positive reward if $\mathbf{n}_{\mathrm{vo}}(\mathbf{y})<\mathrm{N}$ (i.e., the constraint is "over-satisfied"), potentially encouraging the policy to use far fewer visual operations than necessary. Secondly, the term $-\lambda_{1}(\mathrm{H}-\mathrm{RaPR}(\mathbf{x}))$ operates on the expectation-level and does not properly reward individual responses $y\sim\pi_{\theta}$ .

Therefore, we adopt the following modified reward function:

$$
r ^ {\prime} (\mathbf {x}, \mathbf {y}) = r (\mathbf {x}, \mathbf {y}) + \alpha \cdot \max (\mathrm{H} - \operatorname{RaPR} (\mathbf {x}), 0) \cdot \mathbf {1} _ {\mathrm{PR}} (\mathbf {y}) + \beta \cdot \min (\mathrm{N} - \mathbf {n} _ {\mathrm{vo}} (\mathbf {y}), 0)\tag{10}
$$

where $\alpha \geq 0, \beta \geq 0$ are fixed hyperparameters.

This formulation offers several benefits. Firstly, the clipping mechanism addresses the oversatisfaction issue while preserving equivalence to the original constrained objective [Wang et al., 2022]. The clipping ensures the penalties are active only when the respective constraints are violated, otherwise the penalties are zero, thus avoiding over-statisfaction.

Secondly, this structure allows $\alpha,\beta$ to be treated as fixed hyperparameters. In standard Lagrangian methods (Eq. 9), multipliers are often dynamically adjusted; for example, Karush-Kuhn-Tucker (KKT) conditions imply that multipliers for inactive constraints (those satisfied with slack) are zero. The clipping zeros out the penalties when constraints are satisfied, thereby obviating the need for dynamic adjustment of $\alpha,\beta$ based on constraint satisfaction levels.

In addition, the inclusion of the indicator $\mathbf{1}_{\mathrm{PR}}(\mathbf{y})$ converts the query-level expectation constraint into a response-level reward. Intuitively, this term acts as a targeted incentive: it rewards the specific behavior of engaging in pixel-space reasoning precisely when the average rate of such reasoning is below the desired threshold. The multiplier $\alpha \geq 0$ scales this incentive. It provides an implicit penalty for missing out on the potential bonuses the policy could have earned by employing pixel-space reasoning.

## C Data and Training Details

![](images/8.jpg)  
Figure 8: A detailed illustration of our data generation pipeline.

## C.1 Protocols of Visual Operations

We include two primary visual operations: cropping an image and selecting frames from a video.

CropImage This operation allows the model to zoom in on a specific region of an image by providing a bounding box. The input includes a two-dimensional bounding box bbox\_2d—a list of numeric coordinates $[x_{1}, y_{1}, x_{2}, y_{2}]$ constrained within the image dimensions—and a target\_image index indicating which image to operate on (indexed from 1, where 1 refers to the original image). This operation helps the model focus on fine-grained details.

SelectFrames This operation enables the model to select a subset of frames from a video. The input target\_frames is a list of integer indices specifying which frames to extract from a 16-frame sequence, with a limit of no more than 8 frames. This allows the model to focus on key temporal moments relevant to the query.

## C.2 Instruction Tuning Data

Details of Seed Datasets We selected datasets based on two key attributes: high visual complexity requiring fine-grained analysis, and the presence of explicit annotations that can serve as targets or anchors for visual operations. Based on these criteria, our data sources include:

\- SA1B [Kirillov et al., 2023]: A large-scale dataset of high-resolution natural scenes offering rich visual detail and complexity.

\- FineWeb [Ma et al., 2024]: Consists of webpage screenshots paired with Question-Answering (QA) instances and precise bounding box annotations for answer regions, offering explicit spatial targets for visual analysis.

\- STARQA [Wu et al., 2024]: Provides video data with QA pairs and annotated temporal windows indicating relevant visual contents for answers, offering both visual and temporal context for potential video-specific operations.

Detailed Data Pipeline Illustration. As the Fig. 8 depicts, after we obtain reference visual cues from seed data, we input both the whole HR image or video and the corresponding localized reference visual cues to gpt. Then we use template-based method to extract whole visual input analysis and local detailed analysis before we concatenate the whole analysis, localized reference visual cue and the partial analysis to form the single-pass trajectory. We utilize the reference visual cue to get the wrong visual cues to insert in the obtained single-pass trajectories to get self-correction trajectory.

Single-pass and Self-correction Data Synthesis Details

<table><tr><td>Category</td><td>Trajectory Type</td><td>Proportion</td></tr><tr><td rowspan="4">Image</td><td>single-pass</td><td>30%</td></tr><tr><td>Recrop once</td><td>20%</td></tr><tr><td>Recrop twice</td><td>20%</td></tr><tr><td>Further zoom-in</td><td>30%</td></tr><tr><td rowspan="2">Video</td><td>single-pass</td><td>90%</td></tr><tr><td>Reselect</td><td>10%</td></tr></table>

Table 2: Self-correction trajectory types and corresponding proportions.

Here single-pass means no error is inserted in the trajectory. Recrop once means we randomly select a bbox that has no intersection with the reference visual cue and insert it before the correct visual operation. Recrop twice means we randomly select 2 bboxes that have no intersection with the reference visual cue and insert them sequentially before the correct visual operation. Further zoom-in means we select an inaccurate bbox that contains the reference visual cue but is excessively larger than it, and we insert it before the correct visual operation. Reselect means we sample frame indexes that have no intersection with the reference visual cue's frame indexes, and we insert it before the correct visual operation.

## C.3 Training Details

Implementation Details. For Instruction Tuning, we adapt the Open-R1 code to implement SFT loss with loss masks. For RL, we implement based on OpenRLHF. We adopt GRPO [DeepSeek-AI et al., 2025] with selective sample replay [Wang et al., 2025a], because we witness significant issues of vanishing advantages. As shown in Fig. 9, our reward scheme incorporates curiosity bonus and efficiency penalty in addition to correctness rewards, which provides more variance in rewards. However, the ratio of queries that suffer from reward uniformity steadily increases to 90% as training progresses, leading to a drastic plunge in performance evidenced by the ratios of "response-all-incorrect" queries. During RL training, we employed a near on-policy RL paradigm, where the behavior policy was synchronized with the improvement policy after every 512 queries, which we define as an episode. The replay buffer for SSR persisted for the duration of each episode before being cleared. For each query, we sampled 8 responses. The training batch size was set to 256 query-response pairs. Our 7B model is trained on $4 \times 8$ sets of A800 (80G) for 20 hours.

Training Hyperparameters. For Instruction Tuning, we use a batch size of 128. The learning rate is $1e^{-6}$ with 10% warm up steps. For RL, we set employ a cosine learning rate schedule with initial learning rate $1e^{-6}$ and 3% warm up iterations. During RL training, we sample 8 trajectories per training query and set hyperparameters to $\alpha = 0.5$ , $\beta = 0.05$ , H = 0.3, and N = 1. This configuration reflects our objectives: the threshold H = 0.3 encourages the policy to utilize pixel-space reasoning in approximately 30% of responses generated for a given query, while N = 1 promotes efficiency by favoring responses that require at most one visual operation. Under these parameters, a response can receive a maximum exploration bonus of approximately

![](images/9.jpg)

Figure 9: Trainig Dynamics of RL without SSR. The ratio of reward uniformity steadily saturates to 90%.  
![](images/10.jpg)  
In the selected frames, the lamp is clearly on, as the light is visible and illuminating the scene. The person is seen interacting with the lamp, and the light is a prominent feature in the frames.\n\n\boxed{B}  
Figure 10: Pixel-Reasoner effectively captures key frames that are most informative for solving the query.

$0.5 \times (0.3 - 1/8) \approx 0.0875$ , while each additional visual operation beyond the first incurs a penalty of $-0.05$ .

## D Additional Analysis

## D.1 Statistics

Qwen2.5-VL-Instruct shows limited Zero-Shot Ability in utilizing novel visual operations. We include the protocols of visual operations in the system prompt for Qwen2.5-VL-Instruct. Initially, it invokes visual operations in 20.2% training rollouts, where 40.6% of them incurs error and 36.2% leads to incorrect answer. This results in 23.2% average accuracy when utilizing pixel-space reasoning, in contrast to 49.5% average accuracy when utilizing textual reasoning.

RaPR of Pixel-Reasoner on the Evaluation Benchmarks. Our Pixel-Reasoner adaptively triggers pixel-space reasoning with a portion of 78.53% on V-Star, 57.78% on TallyQA-Complex, 58.95% on InfographicsVQA, and 66.95% on MVBench.

## D.2 Case Analysis

We show successful trajectories in Fig. 11 and Fig. 10. We also provide concrete examples to show the failure modes when the policy suffers from "the learning trap".

![](images/11.jpg)  
The cropped image focuses on the \"Iron Man\" section. The text states: \"Tony Stark creates an armor to save his life, then evolving it into Iron Man.\\" The year 2008 is also mentioned, which corresponds to the movie \"Iron Man.\\"\n\n\boxed{Iron Man}  
Figure 11: Pixel-Reasoner effectively identifies the relevant region within the infographic and performs targeted analysis, either by refining the crop or directly answering the query.

Failure mode 1: Hallucination. In the example below, the policy hallucinates as if the operations are successfully executed.

```txt
The video shows a table with various items, including vegetables and a bowl.
The person is seen interacting with the vegetables, specifically placing them into the bowl. At one point, the person is seen shuffling some letters on the table. The video does not clearly show the sequence or order of the letters throughout the video.
Now I will select some frames to look clearer at the sequence of the letters.

Execution error:max() arg is an empty sequence

The cropped video frames show the person continuing to prepare the salad and shuffle the letters. The letters appear to be in a different arrangement compared to the beginning of the video.\n\n\boxed{B}
```

Failure mode 2: No-Reaction. In the example below, the policy ignores the error message and proceeds with textual reasoning.

```txt
The video shows a person in a kitchen. The person interacts with objects on the stove, including a pot. At one point, the person appears to handle an object on the counter and then moves away from the stove area. The sequence of actions suggests the person might have placed an item down or completed an action involving the counter.\n\nNow I will select some frames to look clearer at which object was put down by the person.
Execution error:max() arg is an empty sequence
It seems there was an issue with selecting frames. Let me describe the scene instead:\n\nThe person in the video is standing near the stove with a pot on it. After interacting with the pot, the person moves to the counter area. It appears the person may have placed an object (like a box or a paper/notebook) down on the counter before moving away. The object is not visible in the provided frames, but the sequence of actions suggests it was placed there.\n\n\boxed{C}
```

## E Prompts

## E.1 Prompts Used in RL Training

During RL training, we append the following prompt after the user query.

```txt
{question}
\n\nGuidelines: Understand the given visual information and the user query. Determine if
```

```txt
it is beneficial to employ the given visual operations (tools). For a video, we can look closer by `select_frames`. For an image, we can look closer by `crop_image`. Reason with the visual information step by step, and put your final answer within \\boxed{}.
```

## E.2 Prompts Used in Data Synthesis

## E.2.1 Prompt for Question-answer Pair Generation for SA1B

```txt
have little content, we prompt gpt-4o to first determine if the image is information-rich. If yes, gpt-4o needs to use zoom-in tool to first crop a small part of the image, and then ask a question about objects in the small region. Otherwise, gpt-4o should reply Not valid. Here is the prompt for gpt-4o:

You are an expert in generating questions about small details in a image. You will be given a HR image. First determin if the image is an information-rich image. If it is not, return 'Not valid'. If it is, choose a small region and use crop image tool to zoom in. According to both cropped image and whole image. Generate a question about objects in the small region. The question should be about the small object or its color, material. Also generate 4 choices. One of them is the correct answer. Others are wrong. It should not be ambiguous. For example if you ask about the color of a person's shoes, there should either be only one person or you specify which person you are referring to. Please make sure the object is small. Don't ask about questions related to the cropped image. For example, don't ask 'What is the color of the frame in the cropped image?' because the cropped image will not be provided. Put the question in the following format:
<question>
QUESTION HERE
</question>
Here is an example question:
<question>
question: What is the color of the person's shoes?
choices:
A: Red
B: Blue
C: Green
D: Yellow
correct_answer: A
<question>
question: What is the child on the crosswalk holding?
choices:
A: Ice cream
B: Ball
C: Book
D: None
correct_answer: C
</question>
Here is the tool description {tool_description}. For each tool call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
Stop generating after you call a tool.
Here is the image.
```  
E.2.2 Prompts for Expert Trajectory Synthesis

## For SA1B dataset:

You are an expert in generating trajectories involving image cropping and answering

```txt
questions. You will be given an image and one cropped part of it and a question. First, you need to briefly analyze the whole image, then generate: "Now I will zoom in to look clearer at 'query object or text'." Then you need to analyze the cropped part and answer the question. Put your answer choice in \boxed{).

Here is an example:

question: What is the price mentioned for renting the single house?
choices:
A: 9,000 Baht
B: 10,000 Baht
C: 8,500 Baht
D: 12,000 Baht

Analyzing the whole image: The image shows a lively street scene with people celebrating, possibly during a festival. There is a pickup truck with people on it, and others walking around. A signboard with text is visible in the background, which seems to contain information about renting or selling a house.

Now I will zoom in to look clearer at the text on the signboard.

Analyzing the cropped part: The cropped image focuses on the signboard. The text on the signboard mentions "SALE / RENT SINGLE HOUSE" and specifies the price for renting as **9,000 Baht**.

\boxed{A}

Here is the question, image and cropped part:
{text}
```

## For Fineweb dataset:

```txt
You are an expert in generating trajectories involving image cropping and answering questions. You will be given an image and one cropped part of it and a question. First you need to briefly analyze the whole image, then generate: "Now I will zoom in to look clearer at the part about 'query'." Then you need to analyze the cropped part and answer the question. Put your answer in \boxed{} . Final answer should be text from article. Don't change the original text or include irrelevant text from the article. The answer should be in one sentence.

Here are some examples:

question: What are the key responsibilities of a leader?

Analyzing the whole image: The document appears to be an article titled "Top 7 Skills a Leadership Training Should Teach Managers." It discusses various aspects of leadership training, including leadership essentials, change management, performance coaching, and conflict management. The article emphasizes the importance of leadership skills in managing teams effectively.

Now I will zoom in to look clearer at the part about "key responsibilities of a leader."

Analyzing the cropped part: The cropped part focuses on "Leadership Essentials," which outlines the basics of leadership, including understanding the role of a leader and the key responsibilities of a leader.

\boxed{building relationships, setting expectations, delegation, and developing a goal-oriented approach.}

question: Who won the first SEC championship in football?

Analyzing the whole image: The document is a Wikipedia article titled "SEC Championship Game." It provides an overview of the Southeastern Conference (SEC) Football Championship Game, including its history, format, results, and notable
```

```txt
moments. The article also includes a table summarizing the results of all SEC Championship games since its inception in 1992.

Now I will zoom in to look clearer at the part about "who won the first SEC championship in football."

Analyzing the cropped part: The cropped section includes a table of results from all SEC Championship games. The first game, held in 1992, lists #2 Alabama defeating #12 Florida with a score of 28-21 at Legion Field in Birmingham, Alabama.

\boxed{Alabama}

Here is the question and image:
{text}
```

```txt
You are an expert in generating trajectories involving frame selection and answering questions. You will be given 16 images (video frames) in chronological order and several selected frames from them and a question. First you need to briefly analyze the whole video, then generate: "Now I will select some frames to look clearer at 'query object or text'." Then you need to analyze the selected frames and answer the question. Put your answer choice in \boxed{).

Here are some examples:

question: why did the woman take the measuring spoons away from the boy?
choices:
A: do not need it anymore
B: feeding
C: finish eating the piece
D: so can take picture
E: wants to play with it

Analyzing the video:
The video shows a woman and a boy in a kitchen setting. The boy is sitting on the counter, holding measuring spoons, while the woman appears to be engaged in a baking or cooking activity. The woman interacts with the boy, guiding him as they work with ingredients like flour and eggs. Toward the end, the woman takes the measuring spoons away from the boy.

Now I will select some frames to look clearer at why the woman took the measuring spoons away from the boy.

Analyzing the selected frames:
In the selected frames, the woman is seen taking the measuring spoons from the boy.
The boy appears to have finished using the spoons to add ingredients to the bowl.
The woman likely takes the spoons to proceed with the next step in the cooking process.

\boxed{A}

question: Which object was put down by the person?
choices:
A: The cup/glass/bottle.
B: The clothes.
C: The bag.
D: The book

Analyzing the video:
The video shows a person entering a room and sitting at a table. The person appears to be holding a sandwich and a book. She places the book on the table, eats the sandwich, and then picks up the book again to read. Toward the end of the video, the person leaves the table, leaving the book behind.

Now I will select some frames to look clearer at which object was put down by the
```

person.

In the selected frames, the person is seen entering the room holding a sandwich and a book. She places the book on the table before eating the sandwich. The book remains on the table as the person continues her activity and eventually leaves the room.

\boxed{D}

Here is the question and video: {text}

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper's contributions and scope?

Answer: [Yes]

Justification: We have double-checked that the claims accurately reflect them.

Guidelines:

\- The answer NA means that the abstract and introduction do not include the claims made in the paper.

\- The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A No or NA answer to this question will not be perceived well by the reviewers.

\- The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

\- It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Guidelines:

\- The answer NA means that the paper has no limitation while the answer No means that the paper has limitations, but those are not discussed in the paper.

\- The authors are encouraged to create a separate "Limitations" section in their paper.

\- The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

\- The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

\- The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

\- The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

\- If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

\- While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren't acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: We detail the assumptions and problem formulation in Section 2. We provide derivations of constrained policy optimization in the appendix.

Guidelines:

\- The answer NA means that the paper does not include theoretical results.

\- All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

\- All assumptions should be clearly stated or referenced in the statement of any theorems.

\- The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

\- Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

\- Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: we include detailed information in the experiment section and in the appendix. Guidelines:

\- The answer NA means that the paper does not include experiments.

\- If the paper includes experiments, a No answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

\- If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

\- Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general, releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

\- While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

## Answer: [Yes]

Justification: We will make code, data and models public.

## Guidelines:

\- The answer NA means that paper does not include experiments requiring code.

\- Please see the NeurIPS code and data submission guidelines (https://nips.cc/public/guides/CodeSubmissionPolicy) for more details.

\- While we encourage the release of code and data, we understand that this might not be possible, so “No” is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

\- The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines (https://nips.cc/public/guides/CodeSubmissionPolicy) for more details.

\- The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

\- The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

\- At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

\- Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer, etc.) necessary to understand the results?

Answer: [Yes]

Justification: We confirmed they are provided in experiment section and in the appendix.

Guidelines:

\- The answer NA means that the paper does not include experiments.

\- The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

\- The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [No]

Justification: Due to the high computational cost of our experiments, we did not perform multiple runs and thus did not report error bars. Nonetheless, we used fixed seeds and consistent settings across experiments to ensure stable and representative results.

Guidelines:

\- The answer NA means that the paper does not include experiments.

\- The authors should answer "Yes" if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

\- The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

\- The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

\- The assumptions made should be given (e.g., Normally distributed errors).

\- It should be clear whether the error bar is the standard deviation or the standard error of the mean.

\- It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a $96\%$ CI, if the hypothesis of Normality of errors is not verified.

\- For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g. negative error rates).

\- If error bars are reported in tables or plots, The authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: We confirmed we include this information.

Guidelines:

\- The answer NA means that the paper does not include experiments.

\- The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

\- The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

\- The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn't make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics https://neurips.cc/public/EthicsGuidelines?

Answer: [Yes]

Justification: We have reviewed and fully adhered to the NeurIPS Code of Ethics throughout our research process, including data usage, experimental design, and reporting. No ethical concerns were identified in the course of this work.

Guidelines:

\- The answer NA means that the authors have not reviewed the NeurIPS Code of Ethics.

\- If the authors answer No, they should explain the special circumstances that require a deviation from the Code of Ethics.

\- The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: Our work has potential positive societal impacts by advancing the capabilities of multimodal models, which could benefit applications such as assistive technologies and education. However, like other general-purpose AI systems, it also poses risks of misuse, such as generating misleading or harmful content. We encourage responsible use and open discussion regarding the deployment of such technologies.

Guidelines:

\- The answer NA means that there is no societal impact of the work performed.

\- If the authors answer NA or No, they should explain why their work has no societal impact or why the paper does not address societal impact.

\- Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

\- The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

\- The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

\- If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pretrained language models, image generators, or scraped datasets)?

Answer: [NA].

Justification: Our work does not involve the release of pretrained language models, image generators, or scraped datasets that pose a high risk of misuse. Therefore, no specific safeguards are required.

Guidelines:

\- The answer NA means that the paper poses no such risks.

\- Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

\- Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

\- We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: All datasets and code assets used in our work are properly cited in the paper, along with their respective licenses. We ensured compliance with the terms of use of each asset, and included license details where applicable.

Guidelines:

\- The answer NA means that the paper does not use existing assets.

\- The authors should cite the original paper that produced the code package or dataset.

\- The authors should state which version of the asset is used and, if possible, include a URL.

\- The name of the license (e.g., CC-BY 4.0) should be included for each asset.

\- For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

\- If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, paperswithcode.com/datasets has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

\- For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

\- If this information is not available online, the authors are encouraged to reach out to the asset's creators.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [Yes]

Justification: We introduce new assets in the form of code and data used in our experiments. These assets are accompanied by clear documentation, including usage instructions, data schema descriptions, and license information.

Guidelines:

\- The answer NA means that the paper does not release new assets.

\- Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

\- The paper should discuss whether and how consent was obtained from people whose asset is used.

\- At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [NA]

Justification: Our work does not involve any research with human subjects or crowdsourced participants.

Guidelines:

\- The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

\- Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

\- According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [NA]

Justification: Our work does not involve any research with human subjects or crowdsourced participants, and therefore IRB approval is not required.

Guidelines:

\- The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

\- Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

\- We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

\- For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigorousness, or originality of the research, declaration is not required.

Answer: [Yes]

Justification: We detail in Section 3 how we employ GPT4o to synthesize training data.

Guidelines:

\- The answer NA means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

\- Please refer to our LLM policy (https://neurips.cc/Conferences/2025/LLM) for what should or should not be described.