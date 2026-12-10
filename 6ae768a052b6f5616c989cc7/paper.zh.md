# REVISOR：超越文本反思，迈向长视频理解中的多模态内省推理

李加泽 $^{1\ddagger,*}$，尹浩 $^{1\ddagger}$，谭文辉 $^{3\ddagger}$，陈景阳 $^{1\ddagger}$，徐博森 $^{3}$，曲宇迅 $^{1}$，陈怡静 $^{3}$，居建忠 $^{1,\dagger}$，罗振波 $^{1}$，吕健 $^{1}$ $^{1}$ 小米公司 MiLM Plus 团队 $^{3}$ 中国人民大学

## 摘要

依赖纯文本重思考机制的自我反思方法在大多数多模态任务中表现良好。然而，当直接应用于长视频理解场景时，它们表现出明显的局限性。其根本原因可归结为两点：（1）长视频理解涉及更丰富且动态变化的视觉输入，仅对文本信息进行重思考是不足的，必须引入专门针对视觉信息的进一步重思考过程；（2）纯文本基的反思机制缺乏跨模态交互能力，无法在反思过程中充分整合视觉信息。受此启发，我们提出了 REVISOR（REflective Visual Segment Oriented Reasoning，面向反射性视觉片段的推理），这是一种用于工具增强型多模态反思的新型框架。REVISOR 使大型多语言模型（MLLMs）能够在文本和视觉模态之间协同构建内省式反思过程，显著提升了其对长视频的理解与推理能力。为确保 REVISOR 在强化学习过程中能够学会准确审查与问题高度相关的视频片段，我们设计了双重属性解耦奖励（Dual Attribution Decoupled Reward, DADR）机制。该机制被集成到 GRPO 训练策略中，强制约束模型的推理过程与其所选用的视频证据之间的因果对齐。值得注意的是，REVISOR 框架无需额外的监督微调或外部模型，即可显著增强 MLLMs 的长视频理解能力，并在 VideoMME、LongVideoBench、MLVU 和 LVBench 等四个基准测试上取得了令人瞩目的结果。

## 1. 引言

多模态推理是许多现实世界应用的基础，例如解读科学图表、执行几何推理以及解决复杂的视觉-语言理解任务。然而，当基于强化学习（RL）的推理策略 [12] 从纯文本模型迁移到多模态设置 [30, 36, 55] 时，它们往往未能显示出相对于“快思考”模型的明显优势，甚至在某些情况下表现更差。这一现象主要源于当前的多模态大语言模型（MLLMs）通常在词元级马尔可夫假设 [26, 58] 下生成输出，依赖于局部上下文依赖关系。这种局部性往往导致重复或错误的推理步骤 [59]。最近的研究表明，引入自我反思机制 [16, 28] 可以缓解这些问题。通过明确引导模型回顾、评估和修正其推理轨迹，自我反思有助于剪枝无效或错误的推理路径，提高逻辑一致性，并促进更深层次的多模态理解 [10, 41]。尽管反思机制取得了显著进展，但大多数研究仍依赖于纯文本的重考虑过程。这些方法在一般多模态任务中表现良好，然而，当直接应用于长视频理解时，其局限性变得明显。正如我们在第 2.1 节的实验中所示，代表性的基于文本的反思方法 VL-Rethinker [42] 在长视频场景下导致性能下降。我们将此现象归因于两个主要因素：
- 与图像理解不同，长视频推理涉及更丰富且动态变化的视觉输入。仅靠基于文本的反思不足以在未经过显式重新考虑视觉信息的情况下纠正推理错误。
- 纯文本反思缺乏跨模态交互能力，阻止了模型在反思过程中整合视觉线索。这一限制制约了 MLLMs 在视频理解任务中的推理改进潜力。

![](images/1.jpg)  
Figure 1. Operational workflow of the proposed REVISOR framework, contrasting it with traditional reflection mechanisms. The top panel illustrates a typical traditional approach, often employing a text-based re-evaluation mechanism. In contrast, the bottom panel details the REVISOR framework. This process involves two distinct stages: (1) Initial Inference, which generates a preliminary reasoning trace and identifies critical regions for detailed analysis; and (2) Reflective Reasoning, which integrates this initial trace with newly sampled, fine-grained visual evidence to yield a refined and robust final prediction.

SOR（Reflective Visual Segment Oriented Reasoning，反思性视觉片段定向推理）是一种旨在提升视频理解能力的全新两阶段推理框架。REVISOR 利用一种工具增强的多模态反思机制，使多模态大语言模型（MLLMs）能够在文本和视觉模态之间协同构建内省式反思过程，从而增强其推理能力。如图 1 所示，REVISOR 由一个 MLLM 与一个视觉工具箱协作组成。在第一阶段，MLLM 执行初始推理步骤，识别需要进一步检查的视频片段，并调用视觉工具箱从这些片段中重采样关键帧作为补充输入。在第二阶段，MLLM 将初始推理轨迹与审查过的视觉帧相结合，迭代优化其推理过程，最终生成更准确的回答。 仅依赖 GRPO [35] 训练中基于最终答案的验证强化，会限制 REVISOR 在其反思阶段识别与问题相关的审查片段的能力。为了克服这一局限，我们在第 3.2 节提出了一种双属性解耦奖励（Dual Attribution Decoupled Reward, DADR）机制。该机制在最终答案验证奖励的基础上，补充了因果片段充分性奖励（Causal Segment Sufficiency Reward, CSSR）。CSSR 强制模型推理与所选视频证据之间的因果对齐，仅在答案完全源自这些片段时才给予正确性奖励。该机制显式地鼓励模型关注信息丰富的视觉线索，同时隐式地抑制对无关或虚假内容的依赖，从而提升 REVISOR 的多模态推理一致性和整体鲁棒性。 REVISOR 框架无需额外的监督微调（SFT）或外部模型，即可显著提升 MLLMs 的视频理解能力。在 VideoMME [9]、LongVideoBench [48]、MLVU [62] 和 LVBench [43] 基准测试中，REVISOR consistently 将基础模型的准确率平均提升了约 $2\%$。第 5 节的扩展分析验证了 REVISOR 成功的两个关键驱动因素：(1) 对于长视频理解，回顾和优化视觉信息比重新思考文本推理过程更为关键；(2) DADR 机制确保了显著视觉线索的精确召回和利用。 综上所述，本文的贡献主要有三个方面：
- 我们诊断了传统基于文本的自我反思机制应用于长视频理解时性能不佳的根本原因。
- 我们提出了 REVISOR，这是一种两阶段推理框架，将传统的基于文本的自我反思机制转化为工具增强的多模态机制，显著提升了模型在长视频理解任务中的推理能力和准确性。

![](images/2.jpg)

![](images/3.jpg)  
Textual reflection mechanisms have struggled with long-form video understanding

![](images/4.jpg)  
Figure 2. Motivation for proposing a multimodal reflection mechanism. Left: Text-only reflection mechanisms, such as VL-Rethinker, achieve significant performance improvements in image understanding tasks. Middle: However, applying the same text-based reflection strategy to long-form video understanding leads to performance degradation. Right: Incorporating a revisit of key video segments during the reflection stage effectively improves performance on video understanding tasks.

我们将 DADR 机制整合到 GRPO 方法中，使多模态大语言模型（MLLMs）能够在强化学习训练过程中的自我反思阶段学会审查正确的视频内容，从而最大化 REVISOR 对长视频理解的性能提升。

## 2. 动机

第2.1节表明，仅依赖文本的反思机制不足以应对长视频理解任务。其根本原因在于，与静态图像不同，长视频包含更为丰富且动态变化的视觉信息，使得纯文本重评估难以有效纠正推理错误。在第2.2节中，我们初步论证了在反思阶段引入视觉重评估过程的重要性，初步实验表明，该方法显著提升了多模态大语言模型（MLLMs）在长视频理解任务中的准确性。

## 2.1. 基于文本的反思困境

自我反思机制是提升模型性能的关键策略，最初被应用于大语言模型（LLM）以增强其复杂推理能力。该方法在扩展至多模态语境后也展现出令人瞩目的成效。如图 2 左侧所示，代表性的 VL-Rethinker 方法在各种图像理解基准测试中均实现了显著的性能提升。然而，尽管此类机制运行于多模态框架内，其反思过程仍完全基于文本。它们未包含对视觉输入的重新评估，因此被归类为文本驱动的反思机制。如图 2 中部所示，将这些基于文本的反思机制应用于长视频理解任务时，反而导致模型性能下降。为排除这种性能退化源于 VL-Rethinker 缺乏视频训练数据的可能性，我们开发了一个配备纯文本驱动反思机制的可比模型，并在视频数据上对其进行训练。详细信息见附录第 9 节。我们的实验表明，该模型同样未能改善长视频理解任务中的性能。我们将此现象归因于两个主要因素：(1) 与静态图像相比，长视频包含更为丰富且动态的视觉内容。因此，仅重新评估基于文本的表征不足以纠正推理错误，必须引入视觉重新评估过程。(2) 纯文本驱动的反思机制本质上缺乏跨模态交互能力，无法在反思过程中充分整合视觉信息，从而限制了多模态大语言模型（MLLMs）在长视频理解任务中的性能提升。

## 2.2. 整合视觉反思的必要性

为证实第2.1节中提出的主张，即重新评估视觉信息能够提升多模态大语言模型（MLLMs）在长视频理解任务中的准确性，我们进行了一项初步验证实验。在NExT-GQA [50]、ReXTime [4] 和 CG-Bench [3] 等数据集中，已标注出回答每个问题所需的关键视频片段，这些片段仅占总时长的极小部分。基于这些数据，我们首先让MLLMs根据原始视频帧和问题进行初始推理；随后，向模型提供已标注的关键片段，并指示其结合先前的推理结果与新提供的视觉线索，对问题进行重新评估以生成最终答案。如图2右侧所示，在反思阶段引入视觉重思过程后，模型在NExT-GQA、ReXTime和CG-Bench数据集上的平均准确率提升了约7.3%。相比之下，仅基于文本信息的反思带来的提升微乎其微。这些结果证实了两个关键洞察：（1）在视频理解领域，视觉反思的作用远大于文本反思；（2）当MLLMs在该重思阶段有效回顾关键视觉线索时，其在长视频理解任务中的准确性可得到显著提升。

## 3. 方法论

在本节中，我们提出 REVISOR（Reflective VIsual Segment Oriented Reasoning，即反思性视觉片段导向推理），这是一种新颖的两阶段推理框架，旨在增强长视频理解能力。REVISOR 利用一种工具增强的多模态反思机制，使多模态大语言模型（MLLMs）能够在文本和视觉模态之间协同构建反思过程，从而提升其推理能力。

## 3.1. 工具增强的多模态反思

REVISOR 的核心概念包含一个两阶段推理框架：（1）初始推理阶段，用于生成初步推理轨迹并识别需进一步审查的关键时刻；（2）反思推理阶段，将初始分析与新采样的细粒度视觉证据相结合，从而得出精炼的最终答案。该信息流的概览如图 1 所示。 **阶段 1：初始推理与视觉审查提议。**
该过程始于视频 $V$ 和用户提出的问题 $Q$。为降低多模态大语言模型（MLLM）的计算成本和上下文长度限制带来的影响，我们首先对视频帧进行稀疏均匀采样，生成初始帧集 $F_{init} = f_{1}, f_{2}, \ldots, f_{N}$，其中 $N$ 表示采样帧的数量。记 MLLM 为 $\mathcal{M}$，其输入包括问题 $Q$ 和初始帧集 $F_{init}$。模型被提示执行思维链（chain-of-thought）推理过程以生成初步推理轨迹。重要的是，除了生成推理内容外，模型还被指示识别并输出一个时间片段 $S$，该片段被认为是与其结论最相关或最不确定的。该输出表示为一个结构化元组，包含初始推理轨迹 $T_{init}$ 和提议的审查片段 $S$。我们将此阶段形式化为：

$$
(T _ {i n i t}, S) = \mathcal {M} _ {i n f e r} (Q, F _ {i n i t}),\tag{1}
$$

其中 $\mathcal{M}_{infer}$ 表示以初始推理模式运行的多模态大语言模型（MLLM）。片段 $S = [t_{start}, t_{end}]$ 指定了需要仔细检查的视频区间的时间起始和结束时间戳。模型提出 $S$ 的能力自然涌现于其推理过程 $T_{init}$ 中，通过该过程，模型阐述了视频中哪些部分最为关键或存在歧义。视觉工具箱调用：检索并审查片段帧。在接收到来自 MLLM 提出的片段 $S$ 后，REVISOR 框架启动视觉工具箱，记为 $T$。$T$ 的作用是对原始视频 $V$ 进行针对性的、高密度的帧重采样，且仅限于由 $S$ 指定的时间窗口内。对于片段 $S = [t_{start}, t_{end}]$，工具箱生成一个更密集的帧序列，形式化表示为：

$$
F _ {r e v i e w} = \mathrm{SampleDense} (V, [ t _ {s t a r t}, t _ {e n d} ]),\tag{2}
$$

其中，SampleDense( $\cdot$ ) 表示一种采样函数，与初始的稀疏采样相比，它以更高的时间分辨率（例如，提高帧率 FPS）提取视频帧。这一借助工具的过程将定位细粒度视觉细节的计算和流程负担卸载掉，使多模态大语言模型（MLLM）能够专注于关键时刻的深入考察，而无需以全分辨率处理整个视频。 阶段二：反思推理与答案精炼。最终阶段的核心在于反思与自我修正。在此阶段重新调用 MLLM，使其在更丰富且结构化的上下文框架中运行。该反思阶段的输入包括：(1) 原始问题 $Q$，(2) 初始推理轨迹 $T_{init}$，以及 (3) 新获取的高密度采样视觉证据 $F_{review}$。通过让模型访问其自身的初始推理过程 $T_{init}$，REVISOR 框架实现了某种形式的上下文内反思（in-context reflection），促使模型根据来自 $F_{review}$ 的增强型视觉数据重新评估其初步结论。此过程使得 MLLM 能够验证其早期假设、解决阶段一中识别出的歧义，或纠正先前的误读。精炼后的推理轨迹 $T_{refine}$ 和最终答案 $A_{final}$ 的生成形式化如下：

$$
(T _ {r e f i n e}, A _ {f i n a l}) = \mathcal {M} _ {r e f l e c t} (Q, T _ {i n i t}, F _ {r e v i e w}),\tag{3}
$$

其中，$\mathcal{M}_{reflect}$ 表示以反思模式运行的多模态大语言模型（MLLM）。这种反思机制模拟了人类专家的分析过程：先进行初步概览，随后对关键证据进行深入考察，最后形成结论。通过以这种迭代方式构建 MLLM 的推理过程，REVISOR 提升了复杂视频理解任务中响应的准确性与可靠性。

## 3.2. 双重归因解耦奖励

在标准实践中，基于最终答案验证的奖励信号与强化学习相结合，以端到端的方式训练上述工具增强的多模态大语言模型（MLLM）。具体而言，通常采用 GRPO 算法来最大化期望总奖励，从而稳定训练过程，并在复杂的视频–时间动作空间中鼓励探索。由参数 $\theta$ 参数化的策略 $\pi_{\theta}$ 根据输入 $(Q, V)$ 生成推理轨迹 $\tau = (T_{init}, S, T_{refine}, A_{final})$。整体目标是最大化期望累积奖励 $J(\theta)$：

![](images/5.jpg)  
Figure 3. Overview of the Dual-Attribution Decoupled Reward Mechanism (DADR). Final Answer Verification Reward (top) is derived from verifying the correctness of the model's synthesized final answer, directly targeting the accuracy objective of the reflective stage. Conversely, Causal Segment Sufficiency Reward (bottom) is granted upon verifying an attribution answer derived exclusively from reviewed video segments, thereby guiding the model to identify and utilize segments highly pertinent to the user query.

$$
J (\theta) = \mathbb {E} _ {(Q, V) \sim \mathcal {D}, \tau \sim \pi_ {\theta} | (Q, V)} [ \mathcal {R} (\tau) ].\tag{4}
$$

然而，如表3所示，使用GRPO算法并以最终答案验证作为唯一奖励函数来训练REVISOR框架，会导致其在长视频理解任务上的性能较基线模型下降。这一局限主要源于REVISOR推理过程的复杂性，该过程由三个部分组成：初始推理内容、视频回顾分割区间以及反思推理阶段。因此，即使模型正确输出了视频回顾片段，也未能获得足够的正向反馈；相反，错误的片段预测也未受到充分的惩罚。这种不平衡阻碍了模型在强化学习过程中有效学习识别关键视频片段（支持证据见第5.2节）。为解决此问题，我们将视频回顾片段定位的奖励与通用奖励信号解耦，并提出了一种双归因解耦奖励机制（Dual-Attribution Decoupled Reward Mechanism, DADR），如图3所示。该机制将最终输出的奖励与额外的因果奖励相结合，确保所提出的片段 $S$ 足以推导出正确结论。总奖励 $\mathcal{R}(\tau)$ 定义为两个不同组成部分的加权和：最终答案验证奖励（$R_{final}$）和因果片段充分性奖励（$R_{causal}$）：

$$
\mathcal {R} (\tau) = \lambda_ {1} R _ {f i n a l} + \lambda_ {2} R _ {c a u s a l},\tag{5}
$$

其中 $\lambda_{1}$ 和 $\lambda_{2}$ 是控制奖励平衡的超参数。项 $R_{final}$ 是一个标准的任务特定奖励，用于验证最终精炼答案 $A_{final}$ 与真实标注数据（ground truth）$A^{*}$ 的一致性。因果片段充分性奖励（Causal Segment Sufficiency Reward, CSSR）旨在确保所提出的审查片段 S（在阶段 1 中生成）的质量。仅当模型能够仅基于问题 Q 和从 S 中提取的密集采样视觉证据 $F_{review}$ 推导出正确答案 $A^{*}$ 时，CSSR 才会提供正向信号。这隐式地促使多模态大语言模型（MLLM）选择真正具有因果关系且对任务充分的片段，从而避免选择不相关或过长的片段。为了形式化这一过程，我们使用相同的 MLLM M，但仅以原始问题 Q 和细粒度视觉证据 $F_{review}$ 为条件，定义一个基于归因的答案 $\hat{A}$。此步骤作为对所提出片段 S 的关键充分性测试。令 $M_{suff}$ 表示此充分性预测模式：

$$
\hat {A} = \mathcal {M} _ {s u f f} (Q, F _ {r e v i e w}).\tag{6}
$$

因果段充分性奖励随后基于这种归因预测的正确性进行定义：

$$
R _ {c a u s a l} = \mathbb {I} (\hat {A} = A ^ {*}).\tag{7}
$$

Table 1. Evaluation results of the four long-form video understanding benchmarks. \* indicates models trained with the text-based reflection mechanism using the same dataset as ours. \* represents our reproduction. ↑ highlights the superior performance of the REVISOR framework relative to the base model Qwen2.5-VL-7B.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Model Size</td><td rowspan="2">Video Tokens</td><td colspan="2">VideoMME</td><td rowspan="2">LongVideoBench</td><td rowspan="2">MLVU</td><td rowspan="2">LVBench</td></tr><tr><td>Long</td><td>Overall</td></tr><tr><td>Gemini-1.5-Pro[39]</td><td>-</td><td>-</td><td>67.4</td><td>75</td><td>64</td><td>-</td><td>-</td></tr><tr><td>GPT4o[14]</td><td>-</td><td>-</td><td>65.3</td><td>71.9</td><td>66.7</td><td>64.6</td><td>-</td></tr><tr><td>ShareGPT4Video[5]</td><td>8B</td><td>-</td><td>37.9</td><td>43.6</td><td>39.7</td><td>46.4</td><td>-</td></tr><tr><td>Video-LLaVA[22]</td><td>7B</td><td>-</td><td>38.1</td><td>40.4</td><td>39.1</td><td>47.3</td><td>-</td></tr><tr><td>LongVA[60]</td><td>7B</td><td>224K</td><td>47.6</td><td>54.3</td><td>-</td><td>56.3</td><td>-</td></tr><tr><td>LongVU[37]</td><td>7B</td><td>8K</td><td>59.5</td><td>60.6</td><td>-</td><td>65.4</td><td>-</td></tr><tr><td>Vamba[34]</td><td>10B</td><td>-</td><td>-</td><td>57.8</td><td>55.9</td><td>65.9</td><td>42.1</td></tr><tr><td>LLaVA-OneVision[17]</td><td>7B</td><td>6K</td><td>-</td><td>46.7</td><td>56.4</td><td>64.7</td><td>-</td></tr><tr><td>Hour-LLaVA[23]</td><td>7B</td><td>-</td><td>55</td><td>63.6</td><td>60.4</td><td>-</td><td>45.6</td></tr><tr><td>VideoChat-Flash[19]</td><td>7B</td><td>8K</td><td>55.4</td><td>65.3</td><td>-</td><td>74.7</td><td>48.2</td></tr><tr><td>NVILA[25]</td><td>8B</td><td>8K</td><td>54.8</td><td>64.2</td><td>70.1</td><td>57.7</td><td>-</td></tr><tr><td>Open-o3-Video[31]</td><td>7B</td><td>2K</td><td>54.9</td><td>63.6</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Video-MTR[51]</td><td>7B</td><td>4K</td><td>51.0</td><td>59.0</td><td>-</td><td>48.4</td><td>-</td></tr><tr><td>Video-R1[8]</td><td>7B</td><td>8K</td><td>-</td><td>61.4</td><td>-</td><td>-</td><td>-</td></tr><tr><td>LongVILA-R1[7]</td><td>7B</td><td>-</td><td>55.2</td><td>65.1</td><td>58</td><td>-</td><td>-</td></tr><tr><td>VL-Rethinker[42]</td><td>7B</td><td>8K</td><td>51.9</td><td>62.1</td><td>56.4</td><td>63.2</td><td>37.2</td></tr><tr><td>Qwen2.5-VL*[2]</td><td>7B</td><td>8K</td><td>53.2</td><td>63.4</td><td>57.4</td><td>69</td><td>39.2</td></tr><tr><td>Qwen2.5-VL*[2]</td><td>7B</td><td>8K</td><td>53.4</td><td>64.3</td><td>56.5</td><td>67.3</td><td>40.2</td></tr><tr><td>Ours</td><td>7B</td><td>8K</td><td>56.2 ↑2.8</td><td>65.7 ↑1.4</td><td>57.5 ↑1.0</td><td>69.8 ↑2.5</td><td>42 ↑1.8</td></tr></table>

将因果奖励 $R_{causal}$ 纳入 GRPO 优化循环，可引导 REVISOR 框架朝着策略 $\pi_{\theta}$ 演进，该策略不仅能生成准确的答案，还能在初始推理阶段稳健地识别出得出这些答案所需的关键时序证据。

## 4. 实验

我们首先在8.1节详细介绍实验设置。随后在4.2节展示REVISOR框架在长视频理解任务中的性能。接着，4.3节通过消融实验评估REVISOR各个组件的贡献。关于REVISOR的案例研究请参阅附录第10节。

## 4.1. 实验设置

训练细节。我们采用 Qwen2.5-VL-7B [2] 作为基础模型。训练使用 verl 框架 [38] 进行，并进一步扩展以支持 REVISOR 的训练。我们的训练过程遵循 DAPO [58]，包含单阶段强化学习阶段。数据集构建。我们总共使用了来自 STAR [20]、PerceptionTest [32]、NExT-QA [49]、CLEVRER [57]、LLaVA-Video-178K [61]、TimeRFT [45]、CG-Bench [3] 和 ReXTime [4] 的 25K 个训练样本。关于数据集选择过程的详细信息见附录第 8.2 节。超参数选择。在实验中，我们设置 $\lambda_{1}=0.6$ 和 $\lambda_{2}=0.3$。我们采用 AdamW [27] 作为优化器，学习率为 $1\times10^{-6}$，批次大小为 32。rollout 数量设置为 8。在训练和评估期间，输入中的视频词元总数限制为最多 8192。更多细节请参见附录第 8.1 节。

## 4.2. 主要结果

长视频理解任务。我们在四个广泛使用的长视频基准上评估了我们的方法：VideoMME [9]、LongVideoBench [48]、MLVU [62] 和 LVBench [43]。如表1所示，在输入8K视频词元的情况下，REVISOR 在 VideoMME 上取得了 65.7% 的成绩，比基础模型 Qwen2.5-VL-7B 高出 1.4%。值得注意的是，REVISOR 在 VideoMME 的长视频子集上比基础模型高出 2.8%，在包含长达 120 分钟视频的 MLVU 上高出 2.5%。这表明随着视频时长的增加，准确回顾相关视频内容变得愈发关键。与最新的纯文本推理方法 Video-R1 [8] 相比，REVISOR 在 VideoMME 上提升了 4.3%，证明了 DADR 机制的引入相较于纯文本推理具有明显优势。此外，与基于文本的反思方法（如 VL-Rethinker 以及我们自行训练的仅基于文本的视频数据反思方法）相比，REVISOR 分别提升了 3.6% 和 2.3%，突显了 REVISOR 中视觉反思的必要性。

Table 2. Evaluation results for the temporal video grounding task, including the Charades-STA and NExT-GQA benchmarks. Bold fonts highlight the best performance.

<table><tr><td rowspan="2">Model</td><td colspan="2">Charades-STA</td><td colspan="2">NExT-GQA</td></tr><tr><td>R@0.7</td><td>mIoU</td><td>R@0.7</td><td>mIoU</td></tr><tr><td>Qwen2.5-VL-7B[2]</td><td>15.5</td><td>36.9</td><td>7.5</td><td>20.9</td></tr><tr><td>VTimeLLM[13]</td><td>14.7</td><td>34.6</td><td>9.7</td><td>24.4</td></tr><tr><td>iMOVE[18]</td><td>26.1</td><td>47.3</td><td>-</td><td>-</td></tr><tr><td>TimeChat[33]</td><td>13.4</td><td>-</td><td>6.2</td><td>20.6</td></tr><tr><td>VideoChat-TPO[53]</td><td>18.4</td><td>38.2</td><td>8.2</td><td>27.7</td></tr><tr><td>TVG-R1[6]</td><td>23.9</td><td>46.7</td><td>10</td><td>29.3</td></tr><tr><td>Ours</td><td>31.8</td><td>51.4</td><td>11.9</td><td>33.2</td></tr></table>

时序视频定位任务。如表2所示，REVISOR在Charades-STA数据集[11]上取得了51.4%的mIoU，超越了此前基于SFT的最先进方法iMOVE [18] 4.1% mIoU。此外，它在Charades-STA和NExT-GQA [50]数据集上的表现分别优于基于强化学习的时序定位模型TVG-R1 [6] 4.7% mIoU和3.9% mIoU，展现了其在时序视频定位方面的卓越能力。

Table 3. Ablation study of the Dual Attribution Decoupled Reward mechanism. V-MME, LongVB, LV, and NExT-G represent VideoMME, LongVideoBench, LVBench, and NExT-GQA, respectively. Bold fonts highlight the best performance. The row marked in gray represents our base model.

<table><tr><td> $\lambda_1$ </td><td> $\lambda_2$ </td><td>V-MME</td><td>LongVB</td><td>LV</td><td>MLVU</td><td>NExT-G</td></tr><tr><td>-</td><td>-</td><td>64.3</td><td>56.5</td><td>40.2</td><td>67.3</td><td>20.87</td></tr><tr><td>0.3</td><td>0.6</td><td>64.0</td><td>56.0</td><td>41.1</td><td>68.7</td><td>33.9</td></tr><tr><td>0.6</td><td>0.0</td><td>62.2</td><td>54.0</td><td>40.8</td><td>68.3</td><td>32.1</td></tr><tr><td>0.6</td><td>0.3</td><td>65.7</td><td>57.5</td><td>42.0</td><td>69.8</td><td>33.2</td></tr></table>

## 4.3. 消融实验

双属性解耦奖励。我们对DADR机制进行了深入探究。如表3所示，将$\lambda_{2}$设为0（即仅使用最终答案验证奖励）会导致REVISOR在Video-MME上的得分从$65.7\%$降至$62.2\%$，低于基座模型Qwen2.5-VL-7B取得的$64.3\%$。这一结果表明，若缺乏CSSR组件，模型无法从稀疏奖励信号中学习如何定位正确的审查片段$S$。更多消融实验结果请参阅附录第8.3节。当$\lambda_{2}$的值超过$\lambda_{1}$时，模型的时序视频定位能力得到提升，但其长视频理解性能却下降（例如MLVU得分从$69.8\%$降至$68.7\%$）。这是因为模型过度专注于定位正确的审查片段$S$，而忽视了如何利用$S$推导出正确答案。因此，我们将$\lambda_{1}$的值设定为大于$\lambda_{2}$，以促使模型不仅准确识别正确的审查片段$S$，还能利用它来增强推理能力。

Table 4. Ablation study of the training data composition. SVQ, TRF, RXT, and CGB represent short video QA, TimeRFT, ReX-Time, and CG-Bench, respectively. V-MME, LVB, LV, and NExTG represent VideoMME, LongVideoBench, LVBench, and NExTGQA, respectively. Bold fonts highlight the best performance. The row marked in gray represents our base model.

<table><tr><td>SVQ</td><td>TRF</td><td>RXT</td><td>CGB</td><td>V-MME</td><td>LVB</td><td>LV</td><td>MLVU</td><td>NExT-G</td></tr><tr><td>-</td><td>-</td><td>-</td><td>-</td><td>64.3</td><td>56.5</td><td>40.2</td><td>67.3</td><td>20.9</td></tr><tr><td>√</td><td></td><td></td><td></td><td>62.6</td><td>52.7</td><td>38.6</td><td>66.7</td><td>25.0</td></tr><tr><td>√</td><td>√</td><td></td><td></td><td>63.8</td><td>56.8</td><td>40.3</td><td>67.6</td><td>22.6</td></tr><tr><td>√</td><td>√</td><td>√</td><td></td><td>64.0</td><td>57.1</td><td>40.5</td><td>68.4</td><td>29.5</td></tr><tr><td>√</td><td>√</td><td>√</td><td>√</td><td>65.7</td><td>57.5</td><td>42.0</td><td>69.8</td><td>33.2</td></tr></table>

数据构成。如表 4 所示，随着更多样化数据集的加入，REVISOR 的长视频理解能力得到提升。具体而言，其在 MLVU 上的性能从 $66.7\%$ 提升至 $69.8\%$ 。值得注意的是，即使仅使用短视频问答数据集进行训练，REVISOR 在 NExT-GQA 上的 mIoU 也从 $20.9\%$ 提升至 $25\%$ 。这一结果表明，结合 DADR 机制后，我们的框架能够有效地将其理解能力转化为对正确评论片段 $S$ 的精准定位。

## 5. 扩展分析

本节详细阐述了全面的分析实验，验证了 REVISOR 框架成功所依赖的两个关键因素：（1）在长视频理解任务中，对视觉信息的重新审视比文本推理过程的重新审视更为关键。（2）DADR 机制有效提升了多模态大语言模型（MLLM）检索关键视觉信息的准确性。

## 5.1. 视觉重构的重要性

第2节提出并初步论证了，纯文本反思在长视频理解中的局限性源于长视频输入相较于静态图像具有更丰富且更动态的本质特性。仅基于文本信息的反思不足以纠正推理错误，因此需要引入专门的视觉反思流程。本节通过对REVISOR输出的分析，为该观点提供了进一步的间接证据。图4左侧展示了训练过程中REVISOR反思阶段内文本推理长度与视频回顾长度的演变情况。随着训练的推进，文本推理的长度稳步下降。这一趋势明确表明，通过与强化学习环境中的交互，模型逐渐认识到文本反思在长视频理解任务中所起作用相对较小。相比之下，被回顾的视频片段长度先增加后减少。我们将此归因于模型初期扩大了对关键视频片段的搜索范围，以确保包含高度相关的内容；随后则学会剔除冗余部分。这种精炼过程使模型能够精准定位足以回答给定问题的最小视频片段。

![](images/6.jpg)

![](images/7.jpg)  
Figure 4. The superior efficacy of visual reflection over textual reflection in long-form video understanding. The left panel demonstrates that the length of the generated textual reflection consistently decreases throughout training. The right panel further indicates that forcing the model to perform longer textual reflection actually leads to a degradation in model performance.

基于上述发现，我们进一步对反思过程中生成文本的长度进行了对比实验。通过系统提示鼓励模型进行更深层次的深思，使模型在反思阶段输出更广泛的文本推理。然而，如图4右侧所示，这一干预反而导致模型在视频理解任务上的性能下降。该结果进一步证实，纯文本反思对于视频理解任务并非至关重要；相反，生成更多无效的推理内容会对性能产生负面影响。

## 5.2. 视觉信息检索的准确性

在第3.2节中，我们提出了DADR机制，以在反思阶段实现更精确的关键视频片段回溯。为评估其有效性，我们在视觉反思阶段针对REVISOR处理的视频片段开展了定向实验。本研究旨在考察训练过程中引入DADR机制对回顾性视频片段提取精度的影响。为此，我们设计了一项对比实验：分别使用包含与不包含DADR机制训练的模型，提取回答特定问题所需的关键视频片段。随后，将这些提取的片段输入原始Qwen2.5-VL-7B模型，由该模型仅基于给定片段生成回答。由于模型架构和参数保持一致，回答的正确性完全取决于检索到的视频片段与对应问题的相关性。因此，通过比较Qwen2.5-VL-7B在两种条件下的回答准确率，即可间接评估视频片段提取过程的精度。

![](images/8.jpg)  
Figure 5. Comparative accuracy of key moment review across different methods. Methods based on the REVISOR framework and its variants are highlighted in blue, while different Temporal Grounding baselines are represented in green.

如图5所示，在训练过程中应用DADR机制时，模型在反思阶段重访的视频片段通常更为准确。这清楚地表明，DADR机制使多模态大语言模型（MLLMs）能够在强化学习过程中学会回忆关键视频片段。此外，我们将DADR机制与四种时间定位方法TimeR1 [45]、TVG-R1 [6]、Open-o3-Video [31] 和 VideoChat-R1.5 [52] 进行了对比分析，发现DADR在回忆相关视频片段方面仍能达到最高准确率。

## 6. 结论

基于文本的反思方法无法捕捉长视频推理的复杂性，后者高度依赖丰富且动态的视觉信息。我们提出了 REVISOR，一种工具增强的多模态反思框架，通过回顾关键视觉内容来纠正初始推理过程中产生的错误。为了训练 REVISOR 精确定位与每个查询最相关的视频片段，我们在 GRPO 中引入了双重归因解耦奖励（DADR）机制。在四个长视频理解基准上的广泛实验表明，REVISOR 持续带来显著的性能提升。相关工作请参阅附录第 7 节。

## References

[1] Lakshya A Agrawal, Shangyin Tan, Dilara Soylu, Noah Ziems, Rishi Khare, Krista Opsahl-Ong, Arnav Singhvi, Herumb Shandilya, Michael J Ryan, Meng Jiang, et al. Gepa: Reflective prompt evolution can outperform reinforcement learning. arXiv preprint arXiv:2507.19457, 2025. 1

[2] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025. 6, 7, 2

[3] Guo Chen, Yicheng Liu, Yifei Huang, Yuping He, Baoqi Pei, Jilan Xu, Yali Wang, Tong Lu, and Limin Wang. Cg-bench: Clue-grounded question answering benchmark for long video understanding. arXiv preprint arXiv:2412.12075, 2024. 3, 6

[4] Jr-Jen Chen, Yu-Chien Liao, Hsi-Che Lin, Yu-Chu Yu, Yen-Chun Chen, and Frank Wang. Rextime: A benchmark suite for reasoning-across-time in videos. Advances in Neural Information Processing Systems, 37:28662–28673, 2024. 3, 6

[5] Lin Chen, Xilin Wei, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Zhenyu Tang, Li Yuan, et al. Sharegpt4video: Improving video understanding and generation with better captions. Advances in Neural Information Processing Systems, 37:19472–19495, 2024. 6

[6] Ruizhe Chen, Tianze Luo, Zhiting Fan, Heqing Zou, Zhaopeng Feng, Guiyang Xie, Hansheng Zhang, Zhuochen Wang, Zuozhu Liu, and Zhang Huaijian. Datasets and recipes for video temporal grounding via reinforcement learning. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing: Industry Track, pages 983–992, 2025. 7, 8, 2

[7] Yukang Chen, Wei Huang, Baifeng Shi, Qinghao Hu, Hanrong Ye, Ligeng Zhu, Zhijian Liu, Pavlo Molchanov, Jan Kautz, Xiaojuan Qi, et al. Scaling rl to long videos. arXiv preprint arXiv:2507.07966, 2025. 6

[8] Kaituo Feng, Kaixiong Gong, Bohao Li, Zonghao Guo, Yibing Wang, Tianshuo Peng, Junfei Wu, Xiaoying Zhang, Benyou Wang, and Xiangyu Yue. Video-r1: Reinforcing video reasoning in mllms. arXiv preprint arXiv:2503.21776, 2025. 6

[9] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 24108–24118, 2025. 2, 6

[10] Kanishk Gandhi, Ayush Chakravarthy, Anikait Singh, Nathan Lile, and Noah D Goodman. Cognitive behaviors that enable self-improving reasoners, or, four habits of highly effective stars. arXiv preprint arXiv:2503.01307, 2025. 1

[11] Jiyang Gao, Chen Sun, Zhenheng Yang, and Ram Nevatia. Tall: Temporal activity localization via language query. In Proceedings of the IEEE international conference on computer vision, pages 5267-5275, 2017. 7

[12] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025. 1

[13] Bin Huang, Xin Wang, Hong Chen, Zihan Song, and Wenwu Zhu. Vtimellm: Empower llm to grasp video moments. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14271–14280, 2024. 7, 2

[14] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024. 6

[15] Pu Jian, Junhong Wu, Wei Sun, Chen Wang, Shuo Ren, and Jiajun Zhang. Look again, think slowly: Enhancing visual reflection in vision-language models. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 9262–9281, 2025. 1

[16] Aviral Kumar, Vincent Zhuang, Rishabh Agarwal, Yi Su, John D Co-Reyes, Avi Singh, Kate Baumli, Shariq Iqbal, Colton Bishop, Rebecca Roelofs, et al. Training language models to self-correct via reinforcement learning. arXiv preprint arXiv:2409.12917, 2024. 1

[17] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024. 6

[18] Jiaze Li, Yaya Shi, Zongyang Ma, Haoran Xu, Huihui Xiao, Ruiwen Kang, Fan Yang, Tingting Gao, Di Zhang, et al. imove: Instance-motion-aware video understanding. In Findings of the Association for Computational Linguistics: ACL 2025, pages 23959–23975, 2025. 7, 2

[19] Xinhao Li, Yi Wang, Jiashuo Yu, Xiangyu Zeng, Yuhan Zhu, Haian Huang, Jianfei Gao, Kunchang Li, Yinan He, Chenting Wang, Yu Qiao, Yali Wang, and Limin Wang. Videochat-flash: Hierarchical compression for long-context video modeling, 2025. 6

[20] Yansheng Li, Linlin Wang, Tingzhu Wang, Xue Yang, Junwei Luo, Qi Wang, Youming Deng, Wenbin Wang, Xian Sun, Haifeng Li, et al. Star: A first-ever dataset and a large-scale benchmark for scene graph generation in large-size satellite imagery. IEEE Trans. Pattern Anal. Mach. Intell, 47(3):1832–1849, 2025. 6

[21] Hao Liang, Jiapeng Li, Tianyi Bai, Xijie Huang, Linzhuang Sun, Zhengren Wang, Conghui He, Bin Cui, Chong Chen, and Wentao Zhang. Keyvideollm: Towards large-scale video keyframe selection, 2024. 1

[22] Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 5971–5984, 2024. 6

[23] Jingyang Lin, Jialian Wu, Ximeng Sun, Ze Wang, Jiang Liu, Yusheng Su, Xiaodong Yu, Hao Chen, Jiebo Luo, Zicheng Liu, et al. Unleashing hour-scale video training for long video-language understanding. arXiv preprint arXiv:2506.05332, 2025. 6

[24] Ye Liu, Kevin Qinghong Lin, Chang Wen Chen, and Mike Zheng Shou. Videomind: A chain-of-lora agent for long video reasoning, 2025. 1

[25] Zhijian Liu, Ligeng Zhu, Baifeng Shi, Zhuoyang Zhang, Yuming Lou, Shang Yang, Haocheng Xi, Shiyi Cao, Yuxian Gu, Dacheng Li, et al. Nvila: Efficient frontier visual language models. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 4122–4134, 2025. 6

[26] Jieyi Long. Large language model guided tree-of-thought. arXiv preprint arXiv:2305.08291, 2023. 1

[27] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101, 2017. 6

[28] Aman Madaan, Niket Tandon, Prakhar Gupta, Skyler Hallinan, Luyu Gao, Sarah Wiegreffe, Uri Alon, Nouha Dziri, Shrimai Prabhumoye, Yiming Yang, et al. Self-refine: Iterative refinement with self-feedback. Advances in Neural Information Processing Systems, 36:46534–46594, 2023. 1

[29] Yuanbin Man, Ying Huang, Chengming Zhang, Bingzhe Li, Wei Niu, and Miao Yin. Adacm $^{2}$ : On understanding extremely long-term video with adaptive cross-modality memory reduction, 2025. 1

[30] Fanqing Meng, Lingxiao Du, Zongkai Liu, Zhixiang Zhou, Quanfeng Lu, Daocheng Fu, Tiancheng Han, Botian Shi, Wenhai Wang, Junjun He, et al. Mm-eureka: Exploring the frontiers of multimodal reasoning with rule-based reinforcement learning. arXiv preprint arXiv:2503.07365, 2025. 1

[31] Jiahao Meng, Xiangtai Li, Haochen Wang, Yue Tan, Tao Zhang, Lingdong Kong, Yunhai Tong, Anran Wang, Zhiyang Teng, Yujing Wang, et al. Open-o3 video: Grounded video reasoning with explicit spatio-temporal evidence. arXiv preprint arXiv:2510.20579, 2025. 6, 8

[32] Viorica Patraucean, Lucas Smaira, Ankush Gupta, Adria Recasens, Larisa Markeeva, Dylan Banarse, Skanda Koppula, Mateusz Malinowski, Yi Yang, Carl Doersch, et al. Perception test: A diagnostic benchmark for multimodal video models. Advances in Neural Information Processing Systems, 36:42748–42761, 2023. 6

[33] Shuhuai Ren, Linli Yao, Shicheng Li, Xu Sun, and Lu Hou. Timechat: A time-sensitive multimodal large language model for long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14313-14323, 2024. 7, 2

[34] Weiming Ren, Wentao Ma, Huan Yang, Cong Wei, Ge Zhang, and Wenhu Chen. Vamba: Understanding hour-long videos with hybrid mamba-transformers. arXiv preprint arXiv:2503.11579, 2025. 6

[35] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024. 2

[36] Haozhan Shen, Peng Liu, Jingcheng Li, Chunxin Fang, Yibo Ma, Jiajia Liao, Qiaoli Shen, Zilun Zhang, Kangjia Zhao, Qianqian Zhang, et al. Vlm-r1: A stable and generalizable r1-style large vision-language model. arXiv preprint arXiv:2504.07615, 2025. 1

[37] Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, et al. Longvu: Spatiotemporal adaptive compression for long video-language understanding. arXiv preprint arXiv:2410.17434, 2024. 6, 1

[38] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient rlhf framework. In Proceedings of the Twentieth European Conference on Computer Systems, pages 1279–1297, 2025. 6

[39] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024. 6

[40] Jingqi Tong, Yurong Mou, Hangcheng Li, Mingzhe Li, Yongzhuo Yang, Ming Zhang, Qiguang Chen, Tianyi Liang, Xiaomeng Hu, Yining Zheng, Xinchi Chen, Jun Zhao, Xuanjing Huang, and Xipeng Qiu. Thinking with video: Video generation as a promising multimodal reasoning paradigm, 2025. 1

[41] Zhongwei Wan, Zhihao Dou, Che Liu, Yu Zhang, Dongfei Cui, Qinjian Zhao, Hui Shen, Jing Xiong, Yi Xin, Yifan Jiang, et al. Srpo: Enhancing multimodal llm reasoning via reflection-aware reinforcement learning. arXiv preprint arXiv:2506.01713, 2025. 1

[42] Haozhe Wang, Chao Qu, Zuming Huang, Wei Chu, Fangzhen Lin, and Wenhu Chen. Vl-rethinker: Incentivizing self-reflection of vision-language models with reinforcement learning. arXiv preprint arXiv:2504.08837, 2025. 1, 6

[43] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Ming Ding, Xiaotao Gu, Shiyu Huang, Bin Xu, et al. Lvbench: An extreme long video understanding benchmark. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 22958–22967, 2025. 2, 6

[44] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large language model as agent, 2024. 1

[45] Ye Wang, Ziheng Wang, Boshen Xu, Yang Du, Kejun Lin, Zihan Xiao, Zihao Yue, Jianzhong Ju, Liang Zhang, Dingyi Yang, et al. Time-r1: Post-training large vision language model for temporal video grounding. arXiv preprint arXiv:2503.13377, 2025. 6, 8

[46] Zikang Wang, Boyu Chen, Zhengrong Yue, Yi Wang, Yu Qiao, Limin Wang, and Yali Wang. Videochat-a1: Thinking with long videos by chain-of-shot reasoning, 2025. 1

[47] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for llm reasoning on long videos, 2025. 1

[48] Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: A benchmark for long-context interleaved video-language understanding. Advances in Neural Information Processing Systems, 37:28828–28857, 2024. 2, 6

[49] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining

temporal actions. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9777–9786, 2021. 6

[50] Junbin Xiao, Angela Yao, Yicong Li, and Tat-Seng Chua. Can i trust your answer? visually grounded video question answering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13204-13214, 2024. 3, 7

[51] Yuan Xie, Tianshui Chen, Zheng Ge, and Lionel Ni. Videomtr: Reinforced multi-turn reasoning for long video understanding. arXiv preprint arXiv:2508.20478, 2025. 6

[52] Ziang Yan, Xinhao Li, Yinan He, Zhengrong Yue, Xiangyu Zeng, Yali Wang, Yu Qiao, Limin Wang, and Yi Wang. Videochat-r1. 5: Visual test-time scaling to reinforce multimodal reasoning by iterative perception. arXiv preprint arXiv:2509.21100, 2025. 8

[53] Ziang Yan, Zhilin Li, Yinan He, Chenting Wang, Kunchang Li, Xinhao Li, Xiangyu Zeng, Zilei Wang, Yali Wang, Yu Qiao, et al. Task preference optimization: Improving multimodal large language models with vision task alignment. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 29880–29892, 2025. 7, 2

[54] Shuo Yang, Yuwei Niu, Yuyang Liu, Yang Ye, Bin Lin, and Li Yuan. Look-back: Implicit visual re-focusing in mllm reasoning. arXiv preprint arXiv:2507.03019, 2025. 1

[55] Yi Yang, Xiaoxuan He, Hongkun Pan, Xiyan Jiang, Yan Deng, Xingtao Yang, Haoyu Lu, Dacheng Yin, Fengyun Rao, Minfeng Zhu, et al. R1-onevision: Advancing generalized multimodal reasoning through cross-modal formalization. arXiv preprint arXiv:2503.10615, 2025. 1

[56] Linli Yao, Haoning Wu, Kun Ouyang, Yuanxing Zhang, Caiming Xiong, Bei Chen, Xu Sun, and Junnan Li. Generative frame sampler for long video understanding, 2025. 1

[57] Kexin Yi, Chuang Gan, Yunzhu Li, Pushmeet Kohli, Jiajun Wu, Antonio Torralba, and Joshua B Tenenbaum. Clevrer: Collision events for video representation and reasoning. arXiv preprint arXiv:1910.01442, 2019. 6

[58] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gao-hong Liu, Lingjun Liu, et al. Dapo: An open-source llm reinforcement learning system at scale. arXiv preprint arXiv:2503.14476, 2025. 1, 6

[59] Jinghan Zhang, Xiting Wang, Fengran Mo, Yeyang Zhou, Wanfu Gao, and Kunpeng Liu. Entropy-based exploration conduction for multi-step reasoning. arXiv preprint arXiv:2503.15848, 2025. 1

[60] Peiyuan Zhang, Kaichen Zhang, Bo Li, Guangtao Zeng, Jingkang Yang, Yuanhan Zhang, Ziyue Wang, Haoran Tan, Chunyuan Li, and Ziwei Liu. Long context transfer from language to vision. arXiv preprint arXiv:2406.16852, 2024. 6

[61] Yuanhan Zhang, Jinming Wu, Wei Li, Bo Li, Zejun Ma, Ziwei Liu, and Chunyuan Li. Video instruction tuning with synthetic data. arXiv preprint arXiv:2410.02713, 2024. 6

[62] Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping

Xiong, Bo Zhang, et al. Mlvu: Benchmarking multi-task long video understanding. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 13691-13701, 2025. 2, 6

# REVISOR: Beyond Textual Reflection, Towards Multimodal Introspective Reasoning in Long-Form Video Understanding

Supplementary Material

## 7. Related Work

Long-Form Video Understanding. In long-form video understanding, the visual inputs are far more complex than those in image-based tasks. Consequently, identifying and distilling only the question-relevant information from large amounts of redundant visual content becomes crucial for improving model performance. Existing approaches can be grouped into three categories: external-model augmentation, agentic methods, and model-internalized selection.

External-model augmentation techniques [21, 29, 37], rely on vision-text similarity models like CLIP for keyframe selection. While efficient, these methods perform static, one-shot selection, limiting their adaptability to complex or evolving queries. Agentic approaches [24, 46] address this limitation through iterative frameworks that dynamically refine frame selection. For example, VideoAgent [44] employs an LLM as a central agent in a state-action-observation loop, whereas VideoTree [47] adopts a hierarchical tree structure to perform coarse-to-fine search, directing computation toward the most relevant segments. More recent model-internalized selection methods [40] embed frame selection directly into the model's reasoning process. GenS [56] trains a lightweight generative sampler to identify query-relevant frames end to end, though the selection and QA stages remain decoupled.

Our proposed REVISOR framework, after reinforcement learning training, can autonomously identify and explore visual content that requires additional careful review during the inference stage. Unlike previous methods that are limited to statically searching for important video segments based solely on the question itself, our approach fully integrates with the reasoning capabilities of MLLMs. This allows it to engage in deeper deliberation and, through comprehensive interaction with its ongoing reasoning, more precisely pinpoint critical visual information, thereby significantly enhancing the model's reasoning ability.

Self-Reflection Mechanism. Incorporating self-reflection into inference has been shown to improve model performance $[12]$ . Self-Refine $[28]$ implements an iterative feedback–revision loop without requiring additional training or external supervision. SCoRe $[16]$ adopts multi-round reinforcement learning to cultivate reflective reasoning skills, yielding substantial gains. GEPA $[1]$ further introduces a Pareto-based reflective prompt-evolution framework that outperforms reinforcement learning in both sample efficiency and overall performance.

Extending self-reflection to multimodal settings likewise yields consistent improvements $[15, 54]$ . VL-Rethinker $[42]$ incorporates a self-verification-and-correction stage via reinforcement learning, substantially enhancing multimodal reasoning. SRPO $[41]$ further strengthens self-reflection and self-correction by curating reflection-oriented supervised data and introducing a reflection-aware reward under group relative policy optimization, significantly boosting complex multimodal reasoning.

However, existing multimodal self-reflection mechanisms still depend on text-based re-evaluation processes. They lack explicit reflective operations over visual information and therefore remain fundamentally text-centric. The REVISOR framework proposed in this paper addresses this limitation by extending text-centric reflection into a truly multimodal reflective process.

![](images/9.jpg)  
Figure 6. REVISOR framework training dataset composition. The training dataset for the REVISOR framework consists of three tasks: Short Video QA, Temporal Grounding, and Grounded Video QA, totaling 25K training samples. The parenthetical value for each dataset denotes its specific sample contribution.

## 8. More Experimental Details on REVISOR

In Sec. 8.1, we present the detailed experimental setup for experiments involving the REVISOR framework. Sec. 8.2 outlines the composition of the training data for the REVISOR framework. Sec. 8.3 then presents supplementary experimental results, including comprehensive results on the Temporal Video Grounding task and complete ablation studies on the reward scaling factors $\lambda_{1}$ and $\lambda_{2}$ .

## 8.1. Detailed Experimental Setup

Our experiments utilized Qwen2.5-VL-7B as the base model, which comprises a visual encoder, a merger projector, and a large language model. REVISOR was trained using a single stage of reinforcement learning, eliminating the need for an additional supervised fine-tuning phase. We extended the verl framework to support REVISOR's training. Following the approach in DAPO, we removed the KL regularization term from GRPO.

Table 5. Comprehensive evaluation of REVISOR on the temporal video grounding task. Bold text indicates the best performance.

<table><tr><td rowspan="2">Model</td><td colspan="4">Charades-STA</td><td colspan="4">NExT-GQA</td></tr><tr><td>R@0.3</td><td>R@0.5</td><td>R@0.7</td><td>mIoU</td><td>R@0.3</td><td>R@0.5</td><td>R@0.7</td><td>mIoU</td></tr><tr><td>Qwen2.5-VL-7B[2]</td><td>57.1</td><td>33.6</td><td>15.5</td><td>36.9</td><td>31.6</td><td>18.1</td><td>7.5</td><td>20.9</td></tr><tr><td>VTimeLLM[13]</td><td>55.3</td><td>34.3</td><td>14.7</td><td>34.6</td><td>37.9</td><td>20.2</td><td>9.7</td><td>24.4</td></tr><tr><td>iMOVE[18]</td><td>71.7</td><td>51.3</td><td>26.1</td><td>47.3</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>TimeChat[33]</td><td>51.5</td><td>32.2</td><td>13.4</td><td>-</td><td>34.1</td><td>17.9</td><td>6.2</td><td>20.6</td></tr><tr><td>VideoChat-TPO[53]</td><td>58.3</td><td>40.2</td><td>18.4</td><td>38.2</td><td>41.2</td><td>23.4</td><td>8.2</td><td>27.7</td></tr><tr><td>TVG-R1[6]</td><td>70.8</td><td>50.5</td><td>23.9</td><td>46.7</td><td>41.7</td><td>20.8</td><td>10.0</td><td>29.3</td></tr><tr><td>Ours</td><td>76.5</td><td>57.3</td><td>31.8</td><td>51.4</td><td>47.6</td><td>25.5</td><td>11.9</td><td>33.2</td></tr></table>

Table 6. Complete ablation study of the Dual Attribution Decoupled Reward mechanism. Bold fonts highlight the best performance. The row marked in gray represents our base model.

<table><tr><td> $\lambda_1(R_{final})$ </td><td> $\lambda_2(R_{causal})$ </td><td>VideoMME</td><td>LongVideoBench</td><td>LVBench</td><td>MLVU</td><td>NExT-GQA</td></tr><tr><td>-</td><td>-</td><td>64.3</td><td>56.5</td><td>40.2</td><td>67.3</td><td>20.87</td></tr><tr><td>0.3</td><td>0.6</td><td>64.0</td><td>56.0</td><td>41.1</td><td>68.7</td><td>33.9</td></tr><tr><td>0.6</td><td>0.0</td><td>62.2</td><td>54.0</td><td>40.8</td><td>68.3</td><td>32.1</td></tr><tr><td>0.45</td><td>0.45</td><td>64.3</td><td>57.3</td><td>41.2</td><td>68.5</td><td>33.7</td></tr><tr><td>0.5</td><td>0.4</td><td>64.9</td><td>57.1</td><td>41.8</td><td>69.0</td><td>33.4</td></tr><tr><td>0.6</td><td>0.3</td><td>65.7</td><td>57.5</td><td>42.0</td><td>69.8</td><td>33.2</td></tr><tr><td>0.8</td><td>0.1</td><td>64.6</td><td>57.6</td><td>40.3</td><td>68.4</td><td>31.6</td></tr></table>

Key hyperparameters were set as follows: $\lambda_{1} = 0.6$ , $\lambda_{2} = 0.3$ , a learning rate of $1 \times 10^{-6}$ , a batch size of 32, and 8 rollouts. During both training and evaluation, input video tokens were limited to a maximum of 8192, sampled at 1 FPS. For the Review Segment, the sampling rate was increased to 2 FPS, while still adhering to a maximum of 8192 video tokens. Absolute timestamps were displayed in the lower-left corner of each image frame. The entire training phase consisted of 792 optimization steps.

## 8.2. Detailed Information of Training Data

As detailed in Fig. 6, our training corpus spans three tasks central to video understanding: Short Video QA, Temporal Grounding, and Grounded Video QA. For Short Video QA, we aggregate data from LLaVA-Video-178K, CLEVRER, NExT-QA, PerceptionTest, and STAR, all of which provide short video clips ( $\leq$ a few minutes). From these datasets, we sample a balanced set of 20K video–question–answer triplets. The Temporal Grounding task is sourced directly from TimeRFT without further filtering. For Grounded Video QA, we incorporate CG-Bench and ReXTime, from which we randomly select 2K examples.

## 8.3. Supplementary Experimental Results

Temporal Video Grounding. As summarized in Tab. 5, we conduct an extensive assessment of REVISOR's temporal grounding performance across both the Charades-STA and NExT-GQA benchmarks. On Charades-STA, REVISOR attains an R@0.3 accuracy of 76.5%, surpassing the prior state-of-the-art method iMOVE by a margin of 4.8%. On NExT-GQA, REVISOR reaches an R@0.5 accuracy of 25.5%, outperforming TVG-R1, designed explicitly with reinforcement learning to enhance temporal localization, by 4.3%. Together, these results highlight the robustness and effectiveness of REVISOR, equipped with DADR, in achieving precise temporal video localization.

Ablation Study of DADR Mechanism. We conducted an in-depth analysis of the Dual Attribution Decoupled Reward (DADR) mechanism. As shown in Tab. 6, when $\lambda_{2} = 0$ , that is, when only the Final Answer Verification Reward is applied, the performance of REVISOR on Video-MME decreases substantially from 65.7% to 62.2%, even falling below the base model. This demonstrates that, without the Causal Segment Sufficiency Reward (CSSR), the model struggles to reliably identify the correct review segment S due to the sparsity of the reward signal.

When $\lambda_{2}$ exceeds $\lambda_{1}$ , the model's temporal grounding improves; however, its long-video reasoning capability degrades. For example, MLVU performance declines from 69.8% to 68.7%, suggesting that the model overemphasizes locating the review segment S while underutilizing it for answer derivation. Consequently, we set $\lambda_{1} > \lambda_{2}$ to encourage accurate localization of S while still promoting strong reasoning based on it.

![](images/10.jpg)  
Figure 7. Successful example of the REVISOR framework: achieving more accurate detail capture. By reviewing key video segments, the REVISOR framework accurately identified that the fish in the cage exhibited surprise when they saw the cartoon snake. Without visual reflection, the model mistakenly believed the fish's emotion was anger.

Nonetheless, if $\lambda_{1}$ is too large and $\lambda_{2}$ too small, the model's ability to locate $S$ deteriorates, harming long-form video understanding. Conversely, when $\lambda_{1}$ is only slightly greater than $\lambda_{2}$ , REVISOR identifies $S$ effectively but fails to fully leverage it for reasoning, resulting in strong temporal grounding but weaker long-video comprehension. Empirically, we find that $\lambda_{1} = 0.6$ and $\lambda_{2} = 0.3$ provide an effective balance, enabling REVISOR to both accurately localize $S$ and utilize it to enhance reasoning performance.

## 9. Training Qwen2.5-VL-7B with Textual Reflection Mechanism on Video Data

To ensure a fair comparison, we train a Qwen2.5-VL-7B model equipped with a text-based self-reflection mechanism using the datasets listed in Fig. 6. Specifically, unlike REVISOR, the text-reflection model generates only textual output during the reflection phase. Apart from this distinction, all other experimental settings remain identical to those of REVISOR. The learning rate is set to $1 \times 10^{-6}$ , the total batch size is 32, and the number of rollouts is set to 8. In addition, the total number of input video tokens is capped at 8192. The prompt template is shown in Fig. 11.

## 10. Case Study of REVISOR Framework

Improved Video Reasoning Capability. The REVISOR framework can significantly enhance the long-form video understanding capabilities of MLLMs. Fig. 7, Fig. 8, and Fig. 9 respectively demonstrate these improvements from three perspectives: more precise detail capture, more comprehensive scene understanding, and more accurate object counting.

Visual Reflection is Even More Important. In this paper, we repeatedly emphasize that, for long-video understanding tasks, visual reflection is more important than textual reflection. In Sec. 5.1, we quantitatively validate this conclusion by monitoring changes in the length of textual reflections during training. Here, we further illustrate this point with a concrete example. As shown in Fig. 10, during training, the textual reflection generated by the REVISOR framework for a given question becomes increasingly concise, while its retrieval of key video segments becomes increasingly accurate. Ultimately, the model precisely identifies the critical 25-second segment within a 300-second video, confirming that respiratory cells could potentially be used in treatment for cardiovascular disease. This phenomenon is not an isolated incident; similar observations were made across virtually all samples.

## 11. Prompt Templates of REVISOR

The complete prompt template used during the training of the REVISOR framework consists of three primary components: the system prompt, the initial reasoning stage, and the reflective reasoning stage. Fig. 12 illustrates the templates for both the initial reasoning and reflective reasoning stages, while Fig. 13 presents the system prompt template. A key distinction from the plain-text reflection mechanism is that, during the initial reasoning stage, the REVISOR framework identifies the critical video segments that require further examination.

![](images/11.jpg)

![](images/12.jpg)  
(B) To avoid being hit by a truck
(D) He is taking photos on the edge of the cliff  
<think> Oh, I see. The question is asking about a specific scene where a man in black clothes stands on the edge of a cliff. The video seems to show a sequence of events involving a truck, a motorcycle, and a dramatic cliff scene. The man in black clothes appears to be in a tense situation, possibly trying to avoid being hit by the truck. The other options don't seem to fit the context of the video. Let's zoom in on the segment where the man in black is on the cliff to understand his actions better.</think> <time\_interval> [119.2, 174]</time\_interval>  
<rethink> Let's analyze the video segment to determine why the man in black clothes stands on the edge of the cliff. The video shows a sequence of events involving a truck, a motorcycle, and a dramatic cliff scene. The man in black clothes appears to be in a tense situation, possibly trying to avoid being hit by the truck. The other options don't seem to fit the context of the video. The man in black clothes is likely trying to avoid the truck, which is why he is standing on the edge of the cliff. Therefore, the correct answer is B. </rethink> <answer> B </answer>

Figure 8. Successful example of the REVISOR framework: achieving more accurate scene understanding. By reviewing key video segments, the REVISOR framework accurately determined that the man was standing on the cliff edge to avoid an oncoming truck. Without this visual reflection, the model erroneously concluded that he was merely taking photos on the cliff.  
![](images/13.jpg)

![](images/14.jpg)  
<think> Oh, I see. The question is about identifying the number of individuals in a team dressed in yellow. Let's analyze the video to find the segment where this team is performing. The video shows various teams performing acrobatic routines, and we need to focus on the team dressed in yellow. The segment from 48.1 to 59.2 seconds seems to feature the team in yellow performing a routine. I'll use the temporal\_zoom\_in\_tool to zoom in on this interval to count the number of individuals in the team.</think><time\_interval>[48.1, 59.2]</time\_interval>  
<rethink> Let's analyze the video segment from 48.1 to 59.2 seconds to determine the number of individuals in the team dressed in yellow. In this segment, we can see a group of performers in yellow outfits executing a routine. By closely examining the frames, it appears that there are 4 individuals in the team. Therefore, the answer is (A). </rethink> <answer> A </answer>  
Figure 9. Successful example of the REVISOR framework: achieving more accurate object counting. By reviewing key video segments, the REVISOR framework accurately identified four team members wearing yellow. Without this visual reflection, the model erroneously counted only three.

![](images/15.jpg)

User Question: For which diseases will respiratory cells potentially be used in treatment?
(A) Respiratory diseases (B) Cancer treatment (C) Cardiovascular disease (D) Alzheimer's disease.

<think> In order to answer the question accurately, I will need to find the video segment where respiratory cells are discussed in relation to various diseases. The video introduces the terms "RESPIROCYTE" and "BLOOD CELL," which are vital for transporting oxygen and carbon dioxide in the body. There seems to be some mention of various diseases that could potentially be treated using respiratory cells. A specific focus is placed on "CARDIOVASCULAR DISEASE," and while this is an important clue, the video also makes a passing reference to conditions like "ALZHEIMER'S DISEASE" and even cancer. These references need to be explored further to determine if respiratory cells have any role in these conditions. It's also worth noting that there is mention of other medical terms, but I will focus on the sections specifically related to respiratory cells and their functions in disease treatment. </think><time\_interval> [150.5, 175.0)</time\_interval>

<rethink> After analyzing the segment, I can confirm that the video provides some key insights into the potential therapeutic use of respiratory cells, particularly in relation to their roles in transporting gases such as oxygen and carbon dioxide. However, the segment also includes mentions of various diseases, which could make it difficult to pinpoint a single condition. While "CARDIOVASCULAR DISEASE" is indeed discussed, the video also brings up "CANCER TREATMENT" and even touches on "ALZHEIMER'S DISEASE" in a less direct way. These references add complexity, as they may imply that respiratory cells could have broader applications in medicine. Although the information about cardiovascular disease is fairly clear, the mention of cancer and Alzheimer's raises some questions about the scope of the treatment possibilities for respiratory cells. In conclusion, while cardiovascular disease is the most likely option, the broader context of the video leads me to consider that respiratory cells could have a potential role in other diseases as well. </rethink> <answer> B </answer>

![](images/16.jpg)

<think> To accurately answer the question, I need to pinpoint the video segment where the discussion of respiratory cells as potential treatments occurs. The video provides information on "RESPIROCYTE" and "BLOOD CELL," focusing on their involvement in transporting oxygen and carbon dioxide. Although the discussion seems to touch on a variety of diseases, the term "CARDIOVASCULAR DISEASE" is mentioned in connection with respiratory cells. This implies that respiratory cells could potentially be used in treatments related to cardiovascular conditions. The video offers hints on how respiratory cells function, and this segment seems to have information relevant to treatment applications. I will analyze the segment more closely to extract this critical information. </think><time\_interval> [180.5, 205.0] </time\_interval>

<rethink> Upon reviewing the video segment, it becomes clear that respiratory cells are connected to the treatment of various diseases, particularly focusing on their role in transporting gases such as oxygen and carbon dioxide. The term "RESPIROCYTE" is directly mentioned, suggesting their involvement in medical treatments. The video also brings up "CARDIOVASCULAR DISEASE," which indicates the possible use of respiratory cells in treatment for this condition. However, the discussion also briefly mentions "ALZHEIMER'S DISEASE," creating some ambiguity. While cardiovascular disease is clearly suggested, the Alzheimer's mention could confuse the interpretation. Given the context of the segment, it seems the primary disease under consideration here is cardiovascular disease, although other conditions are hinted at in passing. </rethink> <answer> C </answer>

![](images/17.jpg)

<think>To answer the question, I need to identify the segment in the video where respiratory cells are discussed in relation to treatment. The video mentions "RESPIROCYTE" and "BLOOD CELL" and discusses their role in oxygen and carbon dioxide transport. It also briefly touches on "CARDIOVASCULAR DISEASE," suggesting a potential use of respiratory cells in treating this condition. Let's zoom in on the segment around the discussion of respiratory cells and their function in the blood to determine the relevant information. </think><time\_interval> [238.9, 260.2] </time\_interval>

<rethink> Let's analyze the video segment focusing on the discussion of respiratory cells and their potential use in treating diseases. The video mentions "RESPIROCYTE" and "BLOOD CELL," highlighting their role in oxygen and carbon dioxide transport. It also explicitly states "CARDIOVASCULAR DISEASE," indicating that respiratory cells might be used in treating this condition. Therefore, the correct answer is related to cardiovascular disease. The segment from 238.9 to 260.2 seconds is crucial for understanding this information. </rethink> <answer> C </answer>

Figure 10. As training progressed, REVISOR's outputted reflective text paragraphs became increasingly concise, and the video segments it referenced grew more precise. Ultimately, it accurately concluded that respiratory cells could potentially be used in the treatment of cardiovascular disease.

![](images/18.jpg)  
Figure 11. The complete prompt template used during the training of Qwen2.5-VL-7B equipped with a pure text-based reflection mechanism, covering both the initial reasoning and reflective reasoning stages.

![](images/19.jpg)  
Figure 12. Reasoning prompt template for REVISOR framework training

![](images/20.jpg)  
Figure 13. System prompt template for training the REVISOR framework.