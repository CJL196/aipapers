# HiCoGen: 通过强化学习在扩散模型中实现分层组合文本到图像生成

洪纪扬 $^{1}$ , 朱宇成 $^{1}$ , 韩文成 $^{1}$ ,
陶润舟 $^{2}$ , 邱忠英 $^{2}$ , 杨建飞 $^{2}$ , 沈剑兵 $^{1\dagger}$ $^{1}$ 澳门大学 CIS 物联网技术与服务国家重点实验室 $^{2}$ 浙江零跑汽车研发有限公司 † 通讯作者

## 摘要

近期的扩散模型进展展示了在简单提示下生成高质量图像的显著能力。然而，当面对涉及多个对象和层次结构的复杂提示时，现有模型难以准确遵循指令，导致概念遗漏、混淆和组合性差等问题。为了解决这些局限性，我们提出了一种基于新颖合成链（Chain of Synthesis, CoS）范式的层次组合生成框架（Hierarchical Compositional Generative framework, HiCoGen）。HiCoGen并非单一生成，而是首先利用大型语言模型（Large Language Model, LLM）将复杂提示分解为最小语义单元。然后，它逐步合成这些单元，生成的图像在每一步中为下一步骤提供关键的视觉上下文，确保所有文本概念被忠实地构建到最终场景中。为了进一步优化这一过程，我们引入了强化学习（Reinforcement Learning, RL）框架。关键是，我们识别到标准扩散采样器有限的探索能力阻碍了有效的强化学习。我们理论证明，通过集中随机性于早期生成阶段，可以最大化样本多样性，并基于这一见解，提出了新颖的衰减随机性计划（Decaying Stochasticity Schedule）来增强探索。我们的RL算法随后由一个层次奖励机制引导，该机制在全局、主体和关系层面共同评估图像。我们还构建了HiCoPrompt，一个具有层次提示的新文本到图像基准，用于严格评估。实验表明，我们的方法在概念覆盖和组合准确性方面显著优于现有方法。

## 1. 引言

扩散模型已在文本到图像生成方面取得了显著进展。许多文本到图像模型已被证明能够生成高质量和多样化的图像。然而，现有的图像扩散模型未能生成涵盖复杂长提示中所有概念的图像。尽管配备了更强大的文本编码器（如CLIP、T5-编码器），但使用复杂提示进行图像生成的挑战仍未得到解决。具体而言，复杂提示包含大量信息，导致文本和图像领域之间存在较大的语义鸿沟，如图1所示。这导致了几个问题：① 概念缺失，模型由于文本描述过长而忽视了提示的部分内容；② 概念混淆，文本编码器未能捕捉层级关系，导致模型依赖先验并生成对象之间的错误交互；③ 整体质量下降，生成图像的视觉保真度下降。

![](images/1.jpg)  
Figure 1. The motivation of HiCoGen. The semantic gap between text and images widens as the complexity of the text increases, particularly involving the prompts with a hierarchical relationship. While a single T2I model performs well in generating individual objects, it suffers from concept missing and confusion when processing complex prompts. HiCoGen employs a Chain of Synthesis for complex text to preserve the semantic content.

与此形成鲜明对比的是，大型语言模型（LLMs）通过不仅扩展计算量，还扩展推理过程本身，展示了强大的推理时推理能力：如链式思维 $[10]$ 和强化学习风格的推理框架（例如 Deepseek-R1 $[11]$）等技术，明确将复杂问题分解为一系列中间步骤。这种内容级推理时扩展的形式与最近关于扩散推理时扩展的工作 $[12]$ 截然不同，后者将额外的计算资源分配给解码过程（例如，探索更多噪声或为固定的整体提示采样轨迹），同时保持文本输入及其语义不变。受到前者工作的启发，我们提出了一个不同的问题：“我们能否将类似的逐步、内容感知的处理范式引入视觉合成，而不仅仅是扩展扩散模型的采样过程，以克服整体生成的局限？”为了在视觉合成中实现这一原则，我们提出了合成链（Chain of Synthesis, CoS），一种将整体生成替换为逐步、部分构建过程的新范式。在这一范式的基础上，我们的框架 HiCoGen 是首个实现该范式的系统，专门针对具有复杂分层和关系结构的提示（例如，“一个人手持物体站在另一个同样手持物体的人旁边”）进行工程设计。在 HiCoGen 中，我们首先利用 LLM 将复杂提示分解为一组最小语义单元并重写提示以便生成。然后，框架迭代合成这些单元：每一步生成的图像成为下一步的关键视觉上下文。该过程构建了一个视觉组合路径，逐步用具体的视觉信息替换相互交织的文本描述，确保最终复杂场景的忠实构建。此外，为了优化 CoS 流程的保真度，我们引入了基于 GRPO $[11]$ 的强化学习（RL）框架。然而，有效地将 RL 应用于扩散模型是一个主要挑战，因为标准采样方法提供了有限的探索空间，阻碍了最佳生成策略的发现。为了克服这一根本性障碍，我们首先对随机采样动态进行了严格的理论分析。我们证明了样本多样性与早期随机性密切相关。基于这一洞察，我们引入了一种衰减随机性调度（Decaying Stochasticity Schedule），这是一种新颖的采样机制，能够证明性地最大化探索，因此对于有效的 RL 至关重要。在这一增强采样器的基础上，我们的 RL 算法受一个新颖的分层奖励机制的指导，该机制为逐步监督提供全局、主体和关系层面的奖励。最后，为了促进对 T2I 模型中组合推理的严格标准化评估，这是我们工作的核心能力，我们构建了 HiCoPrompt。这是一个新颖的、系统生成的基准，具有明确的分层和组合结构。对 HiCoPrompt 的广泛实验验证了我们的 HiCoGen 显著超越了现有模型。我们的贡献可以总结为：- 我们提出了一种新颖的合成链（CoS）范式用于组合生成，并提出了 HiCoGen，这是首个实现该逐步过程的 T2I 模型框架，克服了整体方法的局限。- 结合我们增强的采样器和基于 GRPO 的算法，我们设计了一种新颖的分层奖励机制，提供对组合方面的细粒度监督。- 我们确定了标准扩散采样器有限探索作为基于 RL 优化的关键障碍。我们证明了通过集中早期生成阶段的随机性可实现最佳样本多样性，并引入了衰减随机性调度来实现这一目标。- 我们构建了具有明确分层结构的 HiCoPrompt 基准，以促进组合文本到图像生成中的稳健评估。

## 2. 相关工作

文本到图像扩散模型。从基于UNet的扩散模型（例如，LDM [4]，SDXL [13]）到更强大的基于Transformer的扩散模型（例如，DiT [3]，SD3 [7]，FLUX [5]），文本到图像扩散模型已经证明能够生成高保真图像。然而，它们在处理涉及多个实体或主题的复杂提示时常常无法生成图像。为了引入更多的可控性，最近的工作 $[14–19]$ 包括额外的适配器或调整提示以实现更准确的生成。基于主题的扩散模型。虽然T2I模型可以生成多样化的通用概念图像，但它们在合成用户提供的特定主题图像时仍然存在困难。DreamBooth $[20]$ 和文本反转 $[21]$ 应用LoRA $[22]$ 来插入特定概念并执行基于主题的生成。然而，这些方法仅关注于训练过的主题，且在泛化能力上有限。为提高泛化能力，最近的工作 $[23–26]$ 引入了用于基于主题生成或自定义生成的上下文生成框架。尽管如此，上下文生成仍然存在遗漏给定概念或混淆不同概念的问题。扩散强化学习。受到LLMs通过人类反馈（RLHF）进行微调成功的启发，DDPO [28]、Diffusion-DPO [29] 和DPOK [30] 将直接偏好优化（DPO）[31] 引入扩散模型，以与人类偏好对齐。近期的工作 $[32, 33, 33, 34]$ 验证了通过强化学习改善扩散的效果。受Deepseek-R1 [11] 在强化学习训练思维过程中的成功激励，Flow-GRPO [35] 和Dance-GRPO [36] 采用GRPO [37] 进一步提升视觉生成的性能。

![](images/2.jpg)  
Figure 2. The overall pipeline of our proposed HiCoGen framework. When facing a complex hierarchical compositional prompt, HiCoGen applies the Chain of Synthesis to progressively construct the image part-by-part and employs in-context generative models to assemble the different components into the final image. This ensures all the concepts in the text domain are present in the image domain.

## 3. 方法

## 3.1. 初步研究

扩散模型。扩散的正向过程是将高斯噪声项 $\epsilon$ 线性添加到真实数据 $z_{0}$ 上：

$$
\mathbf {z} _ {t} = (1 - t) \mathbf {z} _ {0} + t \epsilon ,\tag{1}
$$

其中 $u = \epsilon - z_{0}$ 被定义为限制流中的“速度” [7]。为了达到更低的噪声水平 $s$，我们有：

$$
\mathbf {z} _ {s} = \mathbf {z} _ {t} + \hat {\mathbf {u}} \cdot (s - t)\tag{2}
$$

其中 $\hat{u}$ 是在时间步 t 的去噪模型输出。根据这个输出，噪声潜变量最终可以转换为清晰版本。GRPO。在条件 c 下，生成模型将从模型 $\pi_{\theta_{old}}$ 中采样多个输出 $\{y_{1}, y_{2}, \ldots, y_{n}\}$ 并利用奖励模型计算一组奖励 $\{r_{1}, r_{2}, \ldots, r_{n}\}$。每个输出的优势函数 $A_{i}$ 将计算如下：

$$
A _ {i} = \frac {r _ {i} - \operatorname{mean} \left(\left\{r _ {1} , r _ {2} , \dots , r _ {n} \right\}\right)}{\operatorname{std} \left(\left\{r _ {1} , r _ {2} , \dots , r _ {n} \right\}\right)}\tag{3}
$$

然后，策略模型 $\pi_{\theta}$ 可以通过最大化以下目标函数来进行优化：

$$
\begin{array}{l} \mathcal {J} (\theta) = \mathbb {E} _ {\{y _ {i} \} _ {i = 1} ^ {n} \sim \pi_ {\theta_ {\mathrm{old}}} (\cdot | \mathbf {c}), \mathbf {a} _ {t, i} \sim \pi_ {\theta_ {\mathrm{old}}} (\cdot | \mathbf {s} _ {t, i})} \\ \left[ \frac {1}{n} \sum_ {i = 1} ^ {n} \frac {1}{T} \sum_ {t = 1} ^ {T} \min \left(\rho_ {t, i} A _ {i}, \operatorname{clip} (\rho_ {t, i}, 1 - \epsilon , 1 + \epsilon) A _ {i}\right) \right], \end{array}\tag{4}
$$

## 3.2. HiCoGen 框架

扩散模型通常难以处理长篇或复杂的文本条件，尤其是在提示涉及多个复杂主题时。HiCoGen框架的核心思想是将难以处理的整体生成任务转化为一系列可处理的单主题生成和上下文组合任务。HiCoGen首先生成一个语义单元的高保真实例，然后迭代地将这些结果逐个整合到新场景中，使用之前生成的图像作为某些文本信息的表示，如图2所示。解析与重写语言模型。给定复杂的输入提示O，我们首先使用语义解析器（例如语言模型）将其分解为有序的以主题为中心的组件集。

$$
\begin{array}{l} \mathcal {O} = \{P ^ {(1)}, P ^ {(2)}, \dots , P ^ {(n)} \}, \\ P ^ {(i)} = \{c ^ {(1)}, c ^ {(2)}, \dots , c ^ {(m)} \}, \end{array}\tag{5}
$$

其中 $P_{i}$ 是第 i 个主题的子提示，可以分解为多个细粒度组件（或属性）$c_{j}$。然后，LLM 还在每个层级重写提示，使其能够生成图像。每一层的提示仅为该层特定主题或属性提供详细描述，而高层仅包含一般类别信息而不包含此类细节。合成链。执行 CoS 的一个主要挑战是如何组装生成的内容。对于带有多模态注意力的文本到图像 DiT 模型，输入 $z$ 是文本词元 $c$ 和噪声潜变量 $z_{t}$ 的串联结果，可以表示如下：

$$
z = \operatorname{concat} (c, z _ {t}),\tag{6}
$$

在潜在域中生成特定内容 $\{z_{0}^{0}, z_{0}^{1}, \cdots, z_{0}^{m}\}$ 后，我们将这些生成的内容留存，以便继续进行文本到图像的生成。具体格式如下：

$$
\hat {z} = \mathrm{concat} (P ^ {(i)}, \hat {z _ {t}}, z _ {0} ^ {0}, z _ {0} ^ {1}, \dots z _ {0} ^ {m}),\tag{7}
$$

在这里，我们创建一个包含层次信息 $\hat{z}$ 的输入 $\{z_{0}^{0}, z_{0}^{1}, \cdots, z_{0}^{m}\}$ 和文本 $P^{i}$，从而减少对特定内容的原始提示描述的需求。这个过程可以持续进行，直到生成一个涵盖整个提示的图像。

$$
z ^ {'} = \operatorname{concat} (\mathcal {O}, z _ {t} ^ {'}, \hat {z} _ {0} ^ {0}, \hat {z} _ {0} ^ {1}, \dots \hat {z} _ {0} ^ {n}),\tag{8}
$$

其中 $z_{0}$ 表示在时间步 t = 0 时的清晰潜变量。该链式合成汇集了所有生成的结果，并促进了层次关系的生成。

## 3.3. 层级奖励

为了为扩散模型的质量和准确性提供全面且细致的奖励信号，我们提出了一种新颖的层次奖励机制。它不仅关注全局的文本与图像对齐或美学质量，还旨在深入图像内部，以量化关键对象及其之间关系的准确性。我们的整体奖励函数 $R_{total}$ 是三个核心组件的加权和：全局奖励 $R_{global}$、特定对象奖励 $R_{subject}$ 和对象关系奖励 $R_{relationship}$。

$$
R _ {\mathrm{total}} = R _ {\mathrm{global}} + R _ {\mathrm{subject}} + R _ {\mathrm{relationship}},\tag{9}
$$

全局奖励。全局奖励 $R_{total}$ 旨在从整体角度评估生成图像的整体质量。它由两个主要方面组成：文本-图像对齐和人类偏好。

$$
R _ {\text { global }} = w _ {\text { clip }} \cdot S _ {\text { clip }} + w _ {h p s} \cdot S _ {\text { hps }}\tag{10}
$$

其中 $S_{clip}$ 和 $S_{hps}$ 分别表示来自 CLIP 模型的图像奖励分数 [8] 和人类偏好分数 [38]。特定主题奖励。在许多生成任务中，准确描绘一个或多个关键主题至关重要。$R_{subject}$ 旨在评估这些特定主题的真实性和属性。对于特定主题，我们首先使用 GroundingDino [39] 定位提示中的关键主题位置，获得它们的边界框，然后裁剪出该主题。定位到相应主题后，我们使用 DI-NOv2 [40] 评估裁剪部分与先前生成的中间图像之间的相似性。我们使用余弦相似度 $\cos(\cdot,\cdot)$ 计算嵌入向量，该过程可以表示为：

$$
S _ {\mathrm{DINOv2}} = \cos (\mathrm{DINOv2} (I _ {\text {cropped }}), \mathrm{DINOv2} (I _ {\text {ref}}))\tag{11}
$$

其中 $I_{cropped}$ 和 $I_{ref}$ 分别表示裁剪后的图像和参考图像。此外，主体的许多关键属性（如颜色和姿势）仅通过嵌入相似性很难捕捉。为此，我们利用强大的视觉语言模型（VLM）作为基于规则的奖励模型来执行奖励过程。对于图像中的 N 个关键主体，主体奖励 $R_{subject}$ 是每个主体得分的聚合：

$$
R _ {\text { subject }} = \frac {1}{N} \sum_ {i = 1} ^ {N} \left(w _ {\text { dino }} \cdot S _ {\text { DINOv2 }} ^ {(i)} + w _ {\text { vlm }} \cdot S _ {\text { vlm }} ^ {(i)}\right)\tag{12}
$$

关系奖励。由于主体图像是通过独立参考图像生成的，因此出现以下问题：1）渲染对象似乎漂浮或感觉脱离，交互区域显得非常僵硬，导致明显的后期处理效果；2）对象的比例显著放大。因此，奖励侧重于主体注入与图像主要内容之间的关系，以及交互是否合理。我们提示 VLM 关注给定主体之间的关系。

$$
R _ {\text { relationship }} = \frac {1}{N} \sum_ {i = 1} ^ {N} \left(S _ {\mathrm{vlm}} ^ {(i)}\right)\tag{13}
$$

在实际实施中，我们使得视觉语言模型（VLM）来验证层级关系和相对比例。请参阅补充材料以获取提示格式。

## 3.4. 衰减随机性计划

抽样随机微分方程。为了促进强化学习的探索，我们在标准的反向扩散过程中增加了一个可控随机性项 $\eta(t) \geq 0$。由此得到的反向时间随机微分方程，从 $t = T$ 演变到 0 为：

$$
\mathrm{d} \mathbf {z} _ {t} = \left[ \mathbf {f} (\mathbf {z} _ {t}, t) - g (t) ^ {2} \nabla_ {\mathbf {z} _ {t}} \log p _ {t} (\mathbf {z} _ {t}) \right] \mathrm{d} t + g (t) \eta (t) \mathrm{d} \mathbf {w} _ {t}, (1 4)
$$

其中 f 和 g 分别是漂移和扩散系数，$w_{t}$ 是标准 Wiener 过程。我们的目标是确定 $\eta(t)$ 的最优调度，以最大化样本多样性。最优随机性调度。去噪过程具有不同的时间阶段。最近的研究 [41] 将其分为早期的“泛化时间”，用于建立全局结构，以及后期的“崩溃时间”，用于细化细节。这驱动我们在早期集中探索努力。我们通过旨在最大化样本多样性来形式化这一直觉，样本多样性通过 $\mathrm{Tr}(\mathrm{Cov}(\mathbf{z}_{0}))$ 量化，并且在固定的总随机性预算下进行。定理 1（多样性最大化的最优随机性分配）。考虑方程 14 中的逆 SDE，其固定预算为 $\int_{0}^{T}\eta(t)^{2}dt=C>0$。在以下假设 1 和假设 2 下，最大化最终样本多样性 $\mathrm{Tr}(\mathrm{Cov}(\mathbf{z}_{0}))$ 的调度 $\eta(t)$ 是时间 t 的单调递减函数（从 T 到 0）。假设 1（线性化）。SDE 动力学可以通过围绕均值确定性轨迹 $\bar{z}_{t}$ 进行线性化来分析。假设 2（递增收缩性）。漂移的雅可比矩阵 $A_{t}$ 随着 $t \rightarrow 0$ 而越来越收缩。这反映了得分函数在将潜变量崩溃到数据流形上的主导作用日益增强，从“泛化时间”过渡到“崩溃时间”。定理 1 的证明。在假设 1 下，协方差矩阵 $\mathbf{\Sigma}_{t} = \mathrm{Cov}(\mathbf{z}_{t})$ 根据李雅普诺夫方程演变：$\frac{d\mathbf{\Sigma}_t}{dt} = \mathbf{A}_t\mathbf{\Sigma}_t + \mathbf{\Sigma}_t\mathbf{A}_t^\top +g(t)^2\eta (t)^2\mathbf{I}$。最终的协方差，从 $\mathbf{\Sigma}_T = \mathbf{0}$ 开始，是向后时间积分得到的解：

$$
\pmb {\Sigma} _ {0} = \int_ {0} ^ {T} \pmb {\Phi} (0, s) \left(g (s) ^ {2} \eta (s) ^ {2} \mathbf {I}\right) \pmb {\Phi} (0, s) ^ {\top} d s,\tag{15}
$$

其中 $\Phi(t,s)$ 是线性化系统的状态转移矩阵。因此，我们求解变分问题：

$$
\max _ {\eta (t) ^ {2} \geq 0} \int_ {0} ^ {T} \eta (s) ^ {2} W (s) d s, \quad \text { s.t. } \int_ {0} ^ {T} \eta (s) ^ {2} d s = C,\tag{16}
$$

权重 $W(s) = \operatorname{Tr}\left(g(s)^{2}\Phi(0, s)\Phi(0, s)^{\top}\right)$。最优解按权重 $W(s)$ 成比例分配预算。权重 $W(s)$ 量化了时间 $s$ 的扰动对最终方差的影响。根据假设2，系统的收缩性随着时间向0的推进而增加。这意味着动态系统在较晚的时刻对扰动的抑制更加积极。因此，在较大的 $s$（较早的时间）时，传播算子 $\Phi(0,s)$ 受到的总体抑制较少，这暗示着 $W(s)$ 是一个随着 $s$ 从 $T$ 变到0而单调递减的函数。为最大化目标，预算 $\eta(s)^{2}$ 必须分配在 $W(s)$ 最高的地方，即在较早的时刻。因此，最优调度 $\eta(t)$ 是单调递减的。在我们的框架中，我们将这一原则应用于修正流。我们通过将其确定性常微分方程与我们原则性的随机调度结合，采用余弦衰减进行增强：

$$
\begin{array}{c} \eta (t) = \eta_ {\min} + \frac {1}{2} (\eta_ {\max} - \eta_ {\min}) \left(1 + \cos \left(\frac {\pi (T _ {\max} - t)}{T _ {\max}}\right)\right), \\ t \in [ 0, T _ {\max} ]. \end{array} \tag {1}\tag{17}
$$

![](images/3.jpg)  
Figure 3. Illustration of our proposed HiCoPrompt dataset. It features clearly defined multiple hierarchical relationships, as well as thoroughly described concrete subjects and attributes.

该计划将探索重点放在结构形成的关键早期阶段，同时在最终精细化阶段保持忠实度，从而为探索与开发的权衡提供了最佳解决方案。

## 4. HiCoPrompt 数据集

为了构建一个用于挑战性文本到图像生成的层次化组合提示数据集，我们提出了 HiCoPrompt 数据集。该数据集为单张图像定义了多个主题及其多个属性，这是其他现有 T2I 基准所缺失的。具体而言，HiCoPrompt 中的每个提示描述了多个主题及其结构化的特定属性（例如，服装或持有物）。每个属性由描述性限定词修饰。与其他 T2I 基准的比较见于表 1。该基准包括 3000 个用于测试的提示和 12000 个用于强化学习训练的提示。数据集将可用。主题生成。初始阶段专注于建立核心要素的基础。我们首先选择了一组多样的主要主题（例如，猫、国王、宇航员），这些主题因其高视觉表现和修改潜力而被选中。对于每个主题，我们使用 ChatGPT 生成基本的可量化核心属性。这些属性作为注入描述性细节的标准槽，确保其丰富性和独特性。属性重写。第二阶段通过应用不同的修饰符和详细描述引入描述性变化。我们要求大型语言模型以富有想象力的形式重写属性。重写将简单的类别转化为具有复杂概念的特定对象。

<table><tr><td>Benchmark</td><td>Prompts</td><td>Sources</td><td>#Subjects/Prompt</td><td>Subject Description</td><td>Hierarchy</td><td>Composition</td><td>Length</td></tr><tr><td>DrawBench [43]</td><td>200</td><td>Human</td><td>1-4</td><td>Simple</td><td>×</td><td>×</td><td>15</td></tr><tr><td>T2I-CompBench [44]</td><td>5,000</td><td>Template</td><td>1-4</td><td>Simple</td><td>×</td><td>×</td><td>10</td></tr><tr><td>T2I-CompBench++ [45]</td><td>8,000</td><td>Template</td><td>1-4</td><td>Simple</td><td>×</td><td>×</td><td>14</td></tr><tr><td>DPG-Bench [46]</td><td>1,065</td><td>Template</td><td>1-3</td><td>Simple</td><td>×</td><td>×</td><td>84</td></tr><tr><td>LongBench-T2I [47]</td><td>500</td><td>LLM</td><td>9</td><td>Detailed</td><td>×</td><td>√</td><td>683</td></tr><tr><td>HiCoPrompt(Ours)</td><td>3,000</td><td>LLM</td><td>4-12</td><td>Detailed</td><td>√</td><td>√</td><td>219</td></tr></table>

Table 1. Comparison of other T2I benchmarks. The primary challenge of HiCoPrompt compared to other datasets lies in its detailed and specific descriptions for each subject, ensuring that even subjects within the same category exhibit distinct characteristics. At the same time, there exists a clear hierarchical relationship between subjects.

<table><tr><td>Methods</td><td> $Acc_{exist} \uparrow$ </td><td> $Acc_{attribute} \uparrow$ </td><td> $Acc_{relationship} \uparrow$ </td><td>CLIP Score↑</td><td>HPSv2↑</td></tr><tr><td>SDXL [13]</td><td>0.2672</td><td>0.0825</td><td>0.0760</td><td>0.2676</td><td>0.2379</td></tr><tr><td>Stable-Diffusion-3 [7]</td><td>0.3669</td><td>0.2991</td><td>0.3026</td><td>0.2774</td><td>0.2810</td></tr><tr><td>FLUX.1-dev [5]</td><td>0.4456</td><td>0.3805</td><td>0.4035</td><td>0.2628</td><td>0.2974</td></tr><tr><td>FLUX.1-Krea [6]</td><td>0.5172</td><td>0.5992</td><td>0.6400</td><td>0.2641</td><td>0.2952</td></tr><tr><td>Qwen-Image [48]</td><td>0.6292</td><td>0.6907</td><td>0.7829</td><td>0.2687</td><td>0.2913</td></tr><tr><td>MS-Diffusion [23]</td><td>0.4552</td><td>0.1274</td><td>0.1960</td><td>0.2556</td><td>0.2330</td></tr><tr><td>OminiGen [24]</td><td>0.5818</td><td>0.6791</td><td>0.6789</td><td>0.2646</td><td>0.2893</td></tr><tr><td>OminiControl [25]</td><td>0.4032</td><td>0.6583</td><td>0.3044</td><td>0.2607</td><td>0.2886</td></tr><tr><td>UNO [26]</td><td>0.4400</td><td>0.6923</td><td>0.3697</td><td>0.2691</td><td>0.2698</td></tr><tr><td>HiCoGen(ours)</td><td>0.7127</td><td>0.7673</td><td>0.8203</td><td>0.3192</td><td>0.3357</td></tr></table>

Table 2. Comparison of the proposed HiCoGen and other text-to-image models. HiCoGen outperforms other text-to-image models or subject-driven generative models in all metrics.

子提示重构。完整的复合提示是通过组合多个主题而组装的，每个主题都具有这些属性的结构化混合。我们要求大语言模型通过在主题之间加入必要的介词或动作，来构建最终提示，从而整合不同的句子。该构建过程如图3所示。

## 5. 实验

## 5.1. 实验设置

我们采用了基于流的扩散模型FLUX和UNO LoRA权重进行主体驱动生成。所有实验均在8块A100 80G GPU上进行。我们使用AdamW优化器，固定学习率为1e-4进行微调。LoRA的秩和alpha均设置为512，样本数量设置为16。我们使用Qwen2.5-VL-3B作为解析和重写的大语言模型以及奖励模型。我们的衰减随机性调度器中的$\eta_{max}$设置为1.0。更多细节请参见补充材料。

## 5.2. 评估指标

为了进一步研究强化学习微调如何改善所提出的 HiCoGen，我们设计了三个相应的指标，以评估基于 GPT-4o 的结果。我们提示 GPT-4o 在三个维度上进行推理：1) 主体/属性是否存在？2) 属性是否与给定描述详细对齐？3) 主体的关系（例如，互动、比例）是否准确？此外，我们还采用了常用的 CLIP 分数 $[8]$ 和 HPSv2 $[38]$ 分数进行比较。

## 5.3. 定量结果

我们主要将HiCoGen与两类方法进行比较：端到端文本到图像生成模型（例如，SDXL [13]、SD3 [7]、FLUX [5]）和主题驱动的文本到图像生成模型（例如，MS-Diffusion [23]、UNO [26]）。对于这些仅支持单一主题生成的主题驱动模型，我们采用了多步骤的方法，将新主题与提示逐一注入图像中。如表2所示，HiCoGen在所有指标上均优于其他文本到图像模型。在存在主题和属性准确性方面，HiCoGen相比于以处理复杂提示而著称的Qwen-Image提高了9%。HiCoGen在视觉吸引力指标HPSv2上也超越了FLUX和Qwen-Image，提升幅度为0.04。值得注意的是，在这种任务中使用主题驱动生成模型（例如UNO）能更好地保留提示中的属性细节，尽管概念缺失仍然存在。

## 5.4. 定性结果

在图4中，我们展示了我们的HiCoGen与其他文本到图像方法的视觉结果比较。传统的T2I模型擅长描绘单一主体。FLUX和FLUX-Krea在HiCoPrompt中取得了良好的视觉效果。 单一主体生成提示：
在一个赛博朋克的城市风景中，一只毛茸茸的白猫坐着，穿着一件独特设计的手工编织毛衣，毛衣由柔软的渐变纱线制成，边缘是深海蓝色，靠近领口处则为温暖的日出粉色。这只猫还佩戴着一副夸张的玩具眼镜，眼镜由光泽感半透明的霓虹蓝塑料制成，稍微反射周围的光辉。在它的爪子中，握着一个小型发光LED显示屏，外框是薄而科幻的蓝色，面板呈现哑光质感，显示着“Be cool”字样，用整齐的发光浅色字母书写。在一个美丽的公园里，一位年轻女性穿着一件生动流畅的无肩带上衣，面料轻盈，装饰着热带花卉图案。她搭配了一副光泽黑色框架的时尚太阳镜。她的造型还增加了一堆由五彩珠子和闪亮小饰品组成的分层项链。她站在一个穿着色彩鲜艳的条纹夏威夷衬衫的男人旁边，衬衫色调有青色、橙色、红色和黄色，采用轻便的棉布，设计宽松。这个男人同样佩戴着太阳镜，手中握着一块现代感十足、条纹从紫色到橙色、带有柔和波浪图案的滑板。

![](images/4.jpg)  
Figure 4. The visual result of our HiCoGen. HiCoGen greatly mitigates the issue of concept missing or confusion in image generation. When handling prompts with clear hierarchical relationships and multiple complex subjects, it significantly outperforms other T2I models.

<table><tr><td colspan="3">Reward</td><td rowspan="2"> $Acc_{exist} \uparrow$ </td><td rowspan="2"> $Acc_{attribute} \uparrow$ </td><td rowspan="2"> $Acc_{relationship} \uparrow$ </td><td rowspan="2">CLIP Score↑</td><td rowspan="2">HPSv2↑</td></tr><tr><td>Global-Level</td><td>Subject-Level</td><td>Relationship-Level</td></tr><tr><td>√</td><td>√</td><td>√</td><td>0.7128</td><td>0.7672</td><td>0.8202</td><td>0.3192</td><td>0.3357</td></tr><tr><td></td><td>√</td><td>√</td><td>0.6828</td><td>0.7743</td><td>0.7810</td><td>0.2670</td><td>0.2720</td></tr><tr><td>√</td><td></td><td>√</td><td>0.6924</td><td>0.6206</td><td>0.7164</td><td>0.3208</td><td>0.3346</td></tr><tr><td>√</td><td>√</td><td></td><td>0.7038</td><td>0.7558</td><td>0.7689</td><td>0.3106</td><td>0.3327</td></tr></table>

Table 3. The ablation studies of using different rewards in HiCoGen.

<table><tr><td rowspan="2">Models</td><td colspan="3"> $Acc_{exist} \uparrow$ </td><td colspan="3"> $Acc_{attribute} \uparrow$ </td><td colspan="3"> $Acc_{relationship} \uparrow$ </td></tr><tr><td>1</td><td>2</td><td>3</td><td>1</td><td>2</td><td>3</td><td>1</td><td>2</td><td>3</td></tr><tr><td>Qwen-Image</td><td>0.93</td><td>0.80</td><td>0.36</td><td>0.93</td><td>0.61</td><td>0.54</td><td>0.89</td><td>0.85</td><td>0.61</td></tr><tr><td>UNO</td><td>0.62</td><td>0.42</td><td>0.28</td><td>0.94</td><td>0.62</td><td>0.53</td><td>0.52</td><td>0.34</td><td>0.25</td></tr><tr><td>HiCoGen</td><td>0.92</td><td>0.81</td><td>0.41</td><td>0.95</td><td>0.74</td><td>0.62</td><td>0.89</td><td>0.86</td><td>0.71</td></tr></table>

Table 4. Different number of subjects in generated images.

然而，图像与给定提示之间存在一些不一致之处。例如，它们未能准确体现“从深海蓝色的下摆到靠近领口的温暖日出粉色”的描述，而FLUX-Krea错误地增加了一只额外的猫爪来“握住LED板”。在处理多个主题时，文本到图像模型往往会产生概念混淆。例如，FLUX-Krea $[6]$ 和 Qwen-Image $[48]$ 错误地将“花卉服装”属性应用于不同的主题，或者FLUX错误地将“叠戴项链”指派给错误的主题。

## 5.5. 消融研究

对于消融实验，我们在 HiCoGen 上进行实验，以分析不同奖励组件的贡献。如表 3 所示，结果表明，结合全局、主体和关系奖励能够获得最佳的整体性能。去除主体奖励会显著降低属性准确率（约下降 14%），而去除关系奖励则会削弱关系构建（准确率约降低 4%）。

## 5.6. 讨论

生成主题的准确性。在定性结果中，我们初步证明，在提示中涉及的主题越多，生成模型生成相应图像的难度就越大。当集中生成1-2个主题时，生成图像的质量和准确性都很出色。然而，当主题数量增加到3个时，准确性显著下降（现有准确度为51%，属性准确度为33.5%）。尽管如此，HiCoGen仍然优于Qwen-Image和UNO，如表4所示。扩散强化学习中的随机性。在图5中，我们给出了使用不同随机策略采样结果之间相似性的曲线。我们采用SSIM、PSNR和LPIPS来衡量不同样本之间的相似性，以及经过训练的模型的结果。需要注意的是，SSIM和PSNR的较低值表示采样结果之间的相似性较低。与基线相比，从我们的流程中采样的图像具有较低的相似性，这意味着样本的多样性，从而导致HPSv2评分的较高值。

![](images/5.jpg)

![](images/6.jpg)  
(b) SSIM

(a) HPSv2  
![](images/7.jpg)  
(c) LPIPS

![](images/8.jpg)  
(d) PSNR  
Figure 5. Similarity between samples in diffusion GRPO during the training process. The samples obtained from baseline are highly similar, which reduces the diversity of the samples.

## 6. 结论

文本到图像的扩散模型常常无法完整表达复杂提示中的所有概念。在本研究中，我们提出了 HiCoGen，采用合成链（Chain of Synthesis）来缓解模型从复杂文本生成图像的难度。它应用大语言模型（LLM）对复杂提示进行解析和重写，将其拆分为多个子提示，以指导每次中间图像的生成。随后，这些中间图像会与提示一起输入到一个以主题驱动的生成模型中，以整合这些概念，直到最终图像中体现出复杂提示中的所有概念。为确保准确的合成链，我们引入了层级奖励机制用于扩散强化学习（RL）微调，在全局层面、主题层面和关系层面提供奖励。此外，我们证明了通过在早期生成阶段集中随机性，可以实现最佳样本多样性。最后，我们提出了新的文本到图像基准，HiCoPrompt，挑战文本到图像模型生成包含复杂提示中所有概念的图像。在 HiCoPrompt 上的实验证明了 HiCoGen 的有效性。

## References

[1] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Neural Information Processing Systems, 33:6840–6851, 2020. 1

[2] Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, Emily L Denton, Kamyar Ghasemipour, Raphael Gontijo Lopes, Burcu Karagol Ayan, Tim Salimans, et al. Photorealistic text-to-image diffusion models with deep language understanding. Neural Information Processing Systems, 35:36479–36494, 2022. 1

[3] William Peebles and Saining Xie. Scalable diffusion models with transformers. In International Conference on Computer Vision, pages 4195-4205, 2023. 2

[4] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In Computer Vision and Pattern Recognition, pages 10684-10695, 2022. 2

[5] Black Forest Labs. Flux. https://github.com/black-forest-labs/flux, 2024. 2, 6

[6] Sangwu Lee, Titus Ebbecke, Will Beddow Erwann Millon, Le Zhuo, Iker García-Ferrero, Liam Esparraguera, Mihai Petrescu, Gian Saß, Gabriel Menezes, and Victor Perez. Flux.1 krea [dev]. https://github.com/krea-ai/flux-krea, 2025. 6, 8

[7] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In International Conference on Machine Learning, 2024. 1, 2, 3, 6

[8] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International Conference on Machine Learning, pages 8748–8763, 2021. 1, 4, 6

[9] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140):1–67, 2020. 1

[10] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Neural Information Processing Systems, 35:24824–24837, 2022. 2

[11] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025. 2

[12] Nanye Ma, Shangyuan Tong, Haolin Jia, Hexiang Hu, Yu-Chuan Su, Mingda Zhang, Xuan Yang, Yandong Li, Tommi Jaakkola, Xuhui Jia, et al. Inference-time scaling for diffusion models beyond scaling denoising steps. arXiv preprint arXiv:2501.09732, 2025. 2

[13] Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. Sdxl: Improving latent diffusion models for high-resolution image synthesis. arXiv preprint arXiv:2307.01952, 2023. 2, 6

[14] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Adding conditional control to text-to-image diffusion models. In International Conference on Computer Vision, pages 3836-3847, 2023. 2

[15] Hu Ye, Jun Zhang, Sibo Liu, Xiao Han, and Wei Yang. Ip-adapter: Text compatible image prompt adapter for text-to-image diffusion models. arXiv preprint arXiv:2308.06721, 2023.

[16] Can Qin, Shu Zhang, Ning Yu, Yihao Feng, Xinyi Yang, Yingbo Zhou, Huan Wang, Juan Carlos Niebles, Caiming Xiong, Silvio Savarese, et al. Unicontrol: a unified diffusion model for controllable visual generation in the wild. In Neural Information Processing Systems, pages 42961-42992, 2023.

[17] Ming Li, Taojiannan Yang, Huafeng Kuang, Jie Wu, Zhaoning Wang, Xuefeng Xiao, and Chen Chen. Controlnet ++: Improving conditional controls with efficient consistency feedback. In European Conference on Computer Vision, pages 129–147. Springer, 2025.

[18] Hongji Yang, Wencheng Han, Yucheng Zhou, and Jianbing Shen. Dc-controlnet: Decoupling inter-and intra-element conditions in image generation with diffusion models. International Conference on Computer Vision, 2025.

[19] Yuhang Ma, Shanyuan Liu, Ao Ma, Xiaoyu Wu, Dawei Leng, and Yuhui Yin. Hico: Hierarchical controllable diffusion model for layout-to-image generation. Neural Information Processing Systems, 37:128886–128910, 2024. 2

[20] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch, Michael Rubinstein, and Kfir Aberman. Dreambooth: Fine tuning text-to-image diffusion models for subject-driven generation. In Computer Vision and Pattern Recognition, pages 22500–22510, 2023. 2

[21] Rinon Gal, Yuval Alaluf, Yuval Atzmon, Or Patashnik, Amit Haim Bermano, Gal Chechik, and Daniel Cohen-or. An image is worth one word: Personalizing text-to-image generation using textual inversion. In International Conference on Learning Representations, 2023. 2

[22] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. International Conference on Learning Representations, 1(2):3, 2022. 2

[23] Xierui Wang, Siming Fu, Qihan Huang, Wanggui He, and Hao Jiang. Ms-diffusion: Multi-subject zero-shot image personalization with layout guidance. arXiv preprint arXiv:2406.07209, 2024. 2, 6

[24] Shitao Xiao, Yueze Wang, Junjie Zhou, Huaying Yuan, Xingrun Xing, Ruiran Yan, Chaofan Li, Shutting Wang, Tiejun Huang, and Zheng Liu. Omnigen: Unified image generation. In Computer Vision and Pattern Recognition, pages 13294–13304, 2025. 6

[25] Zhenxiong Tan, Songhua Liu, Xingyi Yang, Qiaochu Xue, and Xinchao Wang. Ominicontrol: Minimal and universal

control for diffusion transformer. In International Conference on Computer Vision, pages 14940-14950, 2025. 6

[26] Shaojin Wu, Mengqi Huang, Wenxu Wu, Yufeng Cheng, Fei Ding, and Qian He. Less-to-more generalization: Unlocking more controllability by in-context generation. arXiv preprint arXiv:2504.02160, 2025. 2, 6

[27] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow instructions with human feedback. Neural Information Processing Systems, 35:27730–27744, 2022. 2

[28] Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, and Sergey Levine. Training diffusion models with reinforcement learning. In International Conference on Learning Representations, 2024. 2

[29] Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, and Nikhil Naik. Diffusion model alignment using direct preference optimization. In Conference on Computer Vision and Pattern Recognition, pages 8228-8238, 2024. 2

[30] Ying Fan, Olivia Watkins, Yuqing Du, Hao Liu, Moonkyung Ryu, Craig Boutilier, Pieter Abbeel, Mohammad Ghavamzadeh, Kangwook Lee, and Kimin Lee. Dpok: Reinforcement learning for fine-tuning text-to-image diffusion models. Neural Information Processing Systems, 36:79858–79885, 2023. 2

[31] Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. Neural Information Processing Systems, 36:53728–53741, 2023. 2

[32] Kelin Yu, Sheng Zhang, Harshit Soora, Furong Huang, Heng Huang, Pratap Tokekar, and Ruohan Gao. Genflowrl: Shaping rewards with generative object-centric flow in visual reinforcement learning. In International Conference on Computer Vision, pages 13183–13192, 2025. 2

[33] Ziyu Guo, Renrui Zhang, Chengzhuo Tong, Zhizheng Zhao, Rui Huang, Haoquan Zhang, Manyuan Zhang, Jiaming Liu, Shanghang Zhang, Peng Gao, et al. Can we generate images with cot? let's verify and reinforce image generation step by step. arXiv preprint arXiv:2501.13926, 2025. 2

[34] Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, and Sergey Levine. Training diffusion models with reinforcement learning. arXiv preprint arXiv:2305.13301, 2023. 2

[35] Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Wanli Ouyang. Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470, 2025. 3

[36] Zeyue Xue, Jie Wu, Yu Gao, Fangyuan Kong, Lingting Zhu, Mengzhao Chen, Zhiheng Liu, Wei Liu, Qiushan Guo, Weilin Huang, et al. Dancegrpo: Unleashing grupo on visual generation. arXiv preprint arXiv:2505.07818, 2025. 3

[37] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024. 3

[38] Xiaoshi Wu, Keqiang Sun, Feng Zhu, Rui Zhao, and Hongsheng Li. Better aligning text-to-image models with human preference. arXiv preprint arXiv:2303.14420, 1(3), 2023. 4, 6

[39] Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Qing Jiang, Chunyuan Li, Jianwei Yang, Hang Su, et al. Grounding dino: Marrying dino with grounded pre-training for open-set object detection. In European Conference on Computer Vision, pages 38–55. Springer, 2024. 4

[40] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy V. Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel HAZIZA, Francisco Massa, Alaaeldin El-Nouby, Mido Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Herve Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski. DINOv2: Learning robust visual features without supervision. Transactions on Machine Learning Research, 2024. Featured Certification. 4

[41] Giulio Biroli, Tony Bonnaire, Valentin De Bortoli, and Marc Mézard. Dynamical regimes of diffusion models. Nature Communications, 15(1):9957, 2024. 4

[42] ChatGPT. Professional communication. Accessed: 12 July 2024. 5, 6

[43] Mayu Otani, Riku Togashi, Yu Sawai, Ryosuke Ishigami, Yuta Nakashima, Esa Rahtu, Janne Heikkilä, and Shin'ichi Satoh. Toward verifiable and reproducible human evaluation for text-to-image generation. In Computer Vision and Pattern Recognition, pages 14277–14286, 2023. 6

[44] Kaiyi Huang, Kaiyue Sun, Enze Xie, Zhenguo Li, and Xi-hui Liu. T2i-compbench: A comprehensive benchmark for open-world compositional text-to-image generation. Neural Information Processing Systems, 36:78723–78747, 2023. 6

[45] Kaiyi Huang, Chengqi Duan, Kaiyue Sun, Enze Xie, Zhenguo Li, and Xihui Liu. T2i-compbench++: An enhanced and comprehensive benchmark for compositional text-to-image generation. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025. 6

[46] Xiwei Hu, Rui Wang, Yixiao Fang, Bin Fu, Pei Cheng, and Gang Yu. Ella: Equip diffusion models with llm for enhanced semantic alignment. arXiv preprint arXiv:2403.05135, 2024. 6

[47] Yucheng Zhou, Jiahao Yuan, and Qianning Wang. Draw all your imagine: A holistic benchmark and agent framework for complex instruction-based image generation. arXiv preprint arXiv:2505.24787, 2025. 6

[48] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, Yuxiang Chen, Zecheng Tang, Zekai Zhang, Zhengyi Wang, An Yang, Bowen Yu, Chen Cheng, Dayiheng Liu, Deqing Li, Hang Zhang, Hao Meng, Hu Wei, Jingyuan Ni, Kai Chen, Kuan Cao, Liang Peng, Lin Qu, Minggang Wu, Peng Wang, Shuting Yu, Tingkun Wen, Wensen Feng, Xiaoxiao Xu, Yi Wang, Yichang Zhang, Yongqiang Zhu, Yujia Wu, Yuxuan Cai, and Zenan Liu. Qwen-image technical report, 2025. 6, 8

# HiCoGen: Hierarchical Compositional Text-to-Image Generation in Diffusion Models via Reinforcement Learning Supplementary Material

![](images/9.jpg)

Figure 6. The intermediate results of the Chain of Synthesis.  
![](images/10.jpg)  
Figure 7. The intermediate prompt of the Chain of Synthesis (zoom in for details).

## 7. Implementation details

The weights of the reward are set to $w_{clip} = 0.7$ , $w_{hps} = 1.4$ , $w_{dino} = 0.7$ , $w_{vlm} = 0.7$ . The size of the trainset and testset is set to 12,000 and 3,000, respectively. The number of de-noise steps is set to 16 when sampling. The $\eta_{max}$ and $\eta_{min}$ are set to 1.0 and 0. The output image size is set to $512 \times 512$ , with the reference image size being $320 \times 320$ . The total training step is set to 300 with a batch size of 12.

![](images/11.jpg)  
Figure 8. More visual results of the HiCoGen

## 8. Chain of Synthesis

Fig. 6 shows the case of how the HiCoGen performs Chain of Synthesis. The first row showcases the CoS of three subjects in HiCoGen. It first generates two subjects in one intermediate output, and then includes the third subject in the final output. Besides, we also present the scaling results of four subjects in the second row. The third row shows the result of the HiCoGen on how to generate subjects with hierarchical relationships. For example, it generates clothing and items of the subject, and then generates the final image. Fig. 7 indicates the whole workflow of the parse and rewrite LLM. For a long and complex HiCoPrompt, it is first parsed according to subjects (e.g., gentleman, young girl, and golden retriever). Then, the sub-prompt is continued to be parsed if it contains multiple attributes that can be generated. Thus, we replace the long and complex prompt with a structured prompt composed of several semantic units.

## 9. More Visual Results

Fig. 8 presents additional visual results produced by HiCoGen, as well as the results from other methods. We also illustrate the CoS process involved in the generation. Through CoS, HiCoGen generates all the concepts from the HiCoPrompt.

## Subject Generation

## Attribute Rewrite

![](images/12.jpg)

![](images/13.jpg)

## 10. Prompt

## 10.1. Dataset Creation Prompt

In this section, we demonstrate the prompt used to construct the dataset. First, a subject is randomly selected from a predefined character pool. Then, this subject will be assigned up to three attributes. After that, these attributes are rewritten into a more detailed version. Finally, these prompts are reframed into the final prompts by LLMs.

## Subject Reward

![](images/14.jpg)

![](images/15.jpg)  
10.2. Reward Prompt

![](images/16.jpg)

![](images/17.jpg)

## 10.3. Evaluation Prompt