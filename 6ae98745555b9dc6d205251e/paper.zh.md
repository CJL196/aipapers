# WorldMM：面向长视频推理的动态多模态记忆智能体

吴英耀¹* 金康善¹* 尹宰洪²† 黄成柱¹,³† ¹ KAIST ² NTU新加坡 ³ DeepAuto.ai {wgcyeo, kangsan.kim, sungju.hwang}@kaist.ac.kr jaehong.yoon@ntu.edu.sg https://worldmm.github.io

## 摘要

近期视频大语言模型在理解短视频方面展现出强大能力，但受限于上下文容量以及抽象过程中关键视觉细节的丢失，将其扩展至长达数小时甚至数天的视频仍极具挑战。现有的记忆增强方法通过利用视频片段的文本摘要来缓解这一问题，然而这些方法过度依赖文本，在复杂场景推理时未能充分利用视觉证据。此外，基于固定时间尺度的检索进一步限制了其捕捉跨可变时长事件的能力。为解决上述问题，我们提出了 WorldMM，一种新型的多模态记忆智能体，它构建并检索多种互补的记忆，涵盖文本和视觉表示。WorldMM 包含三种类型的记忆：情景记忆（Episodic Memory）索引多个时间尺度上的事实事件；语义记忆（Semantic Memory）持续更新高层概念知识；视觉记忆（Visual Memory）保留关于场景的详细信息。在推理阶段，自适应检索代理根据查询迭代选择最相关的记忆源，并利用多种时间粒度，直至确定已收集到足够信息。WorldMM 在五个长视频问答基准测试中显著优于现有基线方法，相比以往的最先进方法平均性能提升 8.4%，证明了其在长视频推理中的有效性。

## 1. 引言

随着视频大语言模型（video LLMs）$[1, 4, 23, 47]$ 在智能眼镜和家庭机器人等现实世界应用中的日益部署，这些模型现在需要处理并推理长达数小时甚至数天的超长视频 $[7, 32, 41]$。近期研究 $[6, 19, 20]$ 引入了基于记忆的方法，即从抽象化的视频表示中构建外部记忆。此类方法通过检索少量相关记忆片段，使模型能够聚焦于关键信息，从而减少输入词元（token）的数量。与处理视频中所有帧所需的高计算成本相比（如图 1(a) 所示），这是一种更高效且有效的策略。尽管前景广阔，但大多数现有方法仍高度依赖文本表示。通常，每个检测到的事件或片段都会被转换为字幕、摘要或结构化文本描述，以供下游的检索和推理使用 $[19, 30, 41]$。尽管 Long 等人 $[20]$ 在构建记忆时纳入了视觉输入，但其多模态特征的使用仅限于实体识别，且在推理过程中未得到充分利用（图 1(b)）。此外，现有模型 $[20, 41]$ 通常检索固定数量的片段，且具有预确定的时长，例如检索三个 30 秒的片段。这种视频记忆代理中僵化的架构设计面临以下两大局限性。 首先，它们未能自适应地结合视频中的视觉信息与文本记忆进行检索和生成。视觉细节对于许多需要属性识别、空间推理或精确场景理解的现实任务至关重要，而这些知识无法完全通过文本表征。同时，如图 1(c) 所示，在响应生成过程中始终包含字幕和帧的固定策略会导致次优结果，因为过多的视觉上下文甚至可能分散模型的注意力。因此，一种用于选择多模态记忆的自适应机制至关重要，以便为给定查询检索最具信息量的参考依据，而这一领域在以往研究中尚未得到探索。 其次，检索固定数量的片段限制了模型处理需要不同时间范围的查询的能力。例如，“我把眼镜放在哪了？”这类问题可能只需要几秒钟的视频内容，而“足球比赛下半场发生了什么？”则需要更长的时间上下文。为了简化实现，现有方法检索预定长度的片段 $[19, 20, 41]$，这本质上忽视了现实世界中事件多样的时间尺度，从而限制了灵活性。相反，检索器应动态地在多个时间尺度上收集信息，根据需要在小时级的摘要与分钟级的细节之间进行结合。

![](images/1.jpg)  
Figure 1. Concept Figure. (a) A day-long video sampled at 1 fps has frames that exceed the context limits of video LLMs. (b) M3-Agent [20] relies on textual representation of video, which can underrepresent visual information. (c) EgoRAG [41] retrieves both captions and the corresponding visual frames, but irrelevant frames may distract model. (d) WorldMM (Ours) constructs multiple memories, incorporating both textual and visual representations, and uses adaptive memory retrieval to effectively leverage multimodal information.

为填补这一空白，我们提出了 WorldMM，这是一种新颖的基于记忆的代理（agent），它构建独立的文本记忆和视觉记忆，并采用自适应检索代理（retrieval agent）为每个查询选择最优的记忆模态和时间粒度。文本记忆由两个部分组成：情景记忆（episodic memory），用于存储不同时间尺度上的多个事件；以及语义记忆（semantic memory），通过知识图谱组织，捕捉关系和习惯等高层级、长期知识。视觉记忆将长视频划分为短期片段，并在检索语料库中进行索引，使模型能够在需要时访问视觉信息。检索代理迭代地跨模态和时间尺度选择最相关的记忆，确保代理仅检索每个查询所需的必要信息。因此，这种多模态记忆选择设计防止了模型在检索给定查询的数据时被强制依赖成对但非必要的模态记忆，从而最大限度地减少推理过程中的潜在干扰。此外，WorldMM 能够通过在秒、分钟和小时等不同时间尺度上操作的多图机制，在适当的时间范围内以不同的粒度级别检索信息。当选择情景记忆进行检索时，检索代理会搜索各个记忆，从所有时间层级收集可能相关的信息。随后，对这些候选信息进行联合审查，以确定哪些信息应用于回答查询。最终，我们动态访问短期和长期视频上下文，仅组装推理所需的必要信息。此外，该模型通过迭代选择记忆和查询，在多轮中执行检索，从而扩展了可能的组合范围，并允许为每个查询自适应地选择信息。我们在五个持续时间从小时到周的长视频问答基准上评估了 WorldMM。所提出的方法始终优于强大的基线模型，包括长视频大语言模型（LLM）和增强记忆的模型。全面的消融研究进一步证明了我们多记忆、多尺度设计的有效性。具体而言，情景记忆支持跨多个时间尺度的事件推理，视觉记忆提升了针对对象和动作中心查询的性能，而语义记忆增强了长期上下文的推理能力。当所有记忆被自适应集成时，模型取得了最佳的总体结果。这些结果表明，我们的多模态记忆系统代表了向鲁棒的长视频推理迈进的一个有前景的方向。

## 2. 相关工作

## 2.1. 长视频理解

现有的视频大语言模型在理解短视频方面展现出强大的能力，而近期的研究重点已转向对更长视频的推理。当前的专有模型（如 GPT-5 [23] 和 Gemini 2.5 [4]）通过利用扩展的上下文长度，已将视频理解能力提升至分钟甚至小时级别 [2, 7, 19, 32, 43]。然而，这些模型仍然面临高昂的计算成本，且均匀采样每一帧往往并非最优选择，尤其对于关注局部事件的问题而言 [25, 31]。为解决这些挑战，学界探索了多种策略。视觉词元压缩 [5, 12, 13, 18, 27, 33, 45] 通过减少词元数量来提升效率，但往往会丢失细粒度细节，从而限制了对细微或稀疏事件的捕捉。关键帧选择 [29, 37] 仅保留信息量最大的帧以减少冗余，但在视频流过长时难以检测到相关帧，并可能遗漏罕见事件。更近的研究则聚焦于以推理为核心的训练与推理方法 [24, 35, 36, 38, 44]，通过强化学习和自适应测试时扩展增强了长程时间定位能力，然而在超过十小时的超长视频上仍面临可扩展性瓶颈。

![](images/2.jpg)  
Figure 2. Overview of WorldMM. (Left) Multimodal Memory Construction: WorldMM builds three complementary memories (episodic, semantic, and visual memory) that capture temporal events, long-term relations, and visual details from video streams. (Middle) Adaptive Memory Retrieval: A retrieval agent iteratively selects and integrates relevant information from diverse memories for a given query. (Right) Response Generation: The retrieved content and reasoning history are used by a response agent to produce a grounded response.

除了小时级视频外，新兴基准正推动视频理解和推理向长达数天甚至数周的连续记录发展 $[3, 16, 30, 41]$ 。由于帧数量庞大且存在长期时间依赖关系，上述策略在这些场景下难以奏效。这凸显了需要更高效、具备上下文感知能力且可扩展的方法来处理超长视频。

## 2.2. 基于记忆的视觉语言模型

为了有效地对长视频进行推理，研究者引入了基于检索增强生成（RAG）的方法，通过检索相关的帧或片段而非采样帧来替代传统的处理方式。这些方法通常利用文本和视觉线索检索与查询相关的信息，使模型能够聚焦于关键片段 $[15, 21, 39]$。一些近期方法通过构建图结构来编码跨帧的多模态交互，从而扩展了这一思路 $[26, 28, 40]$。然而，这些模型依赖文本表示或视觉特征与查询特征之间的简单相似度得分，限制了其在长视频序列上进行整体理解和复杂推理的能力。 除了基于朴素检索的设计外，基于记忆的方法应运而生，旨在为视频流构建结构化知识。EgoRAG $[41]$ 组织分层级的文本记忆，以层级方式存储来自第一人称视角视频流的事件，支持对全天活动的推理。Ego-R1 $[30]$ 在此基础上进一步利用以视觉为中心的工具结合迭代推理，实现长时程推理。HippoMM $[19]$ 提出了一种双过程记忆机制，结合多模态线索的语义摘要。M3-Agent $[20]$ 则通过处理多模态上下文构建以实体为中心的长期记忆，并采用迭代推理从记忆中检索相关知识。尽管取得上述进展，现有工作仍难以充分整合多模态信息，并动态地在不同时间尺度上检索知识，以应对复杂的长视频场景。

## 3. WorldMM

我们提出了 WorldMM，这是一种新颖的框架，利用视频流的文本和视觉上下文构建多模态记忆，以实现对长视频的全面理解和推理。如图 2 所示，该模型分为三个阶段：多模态记忆构建、自适应记忆检索和响应生成。给定一个长视频流，WorldMM 首先构建多个记忆，包括两个文本记忆和一个视觉记忆（第 3.1 节）。接着，一个检索代理从不同记忆和时间尺度中迭代地收集与查询相关的信息，直到积累足够的知识来回答问题（第 3.2 节）。最后，将查询连同检索到的内容和检索历史输入到响应代理中，以生成回答（第 3.3 节）。

## 3.1. 多模态记忆构建

如第 1 节所述，用于长视频理解的有效记忆智能体必须满足两个关键要求：1) 自适应地利用视觉信息与文本记忆；2) 跨不同时间范围检索知识。为实现这一目标，WorldMM 构建了三种类型的记忆，每种记忆编码跨越不同模态的互补性视频知识。情景记忆（Episodic memory）捕获多个动态时间尺度上的多样化事件；语义记忆（Semantic memory）增量更新高层关系知识；视觉记忆（Visual memory）则保留空间与外观细节。三者共同构成一个全面的 multimodal 记忆体系，支持对长视频的情景检索、语义推理及基于视觉的理解。 **情景记忆构建** 情景记忆由多个文本图组成，每个图编码不同时间分辨率下发生的事件。在构建这些图之前，我们首先在基础时间尺度 $t_{0}$ 上执行细粒度描述生成（fine-grained captioning）。我们将视频划分为长度为 $t_{0}$ 的短片段，并利用视频大语言模型将每个片段转换为对应的描述文本。大多数现有方法在记忆构建过程中依赖固定的时间尺度 [20, 41]，忽视了现实世界事件的多样化跨度。相比之下，我们引入了一种由多种时间分辨率组成的多尺度记忆结构，能够以不同密度层级灵活地编码信息：

$$
\mathcal {T} = \{t _ {0}, t _ {1}, \dots , t _ {N} \}, \quad t _ {0} <   t _ {1} <   \dots <   t _ {N}.\tag{1}
$$

对于每个时间尺度 $t_{i} \in T$，视频被划分为长度为 $t_{i}$ 的不重叠片段。对这些片段进行描述并转化为事实三元组（实体-动作-实体），以构建知识图谱 $G_{t_{i}}$。最终，情景记忆表示为一组知识图谱：

$$
\mathcal {M} _ {e} = \{G _ {t _ {0}}, G _ {t _ {1}}, \dots , G _ {t _ {N}} \}.\tag{2}
$$

这种多尺度情景记忆使得推理能够扎根于时间维度，既涵盖细粒度的事件细节，又兼顾长程的叙事理解。 语义记忆构建：语义记忆捕捉视频中关于关系和习惯的长期、动态演化的知识。由于情景图是从独立事件中构建的，它们无法保留遥远场景之间的连续性，也无法捕捉高层级知识。相比之下，语义记忆维护一个持续演化的图结构，随时间不断整合关系性和习惯性知识。为了构建这一持续更新的记忆，我们首先以固定时间尺度 $t_{s}$ 将输入视频划分为粗粒度片段。为每个片段生成文本描述，并将其转换为语义三元组 $T_{t_{s}}^{k}$ ，重点关注概念性知识而非特定事件的细节。这些三元组通过合并新知识与保留稳定关系的巩固过程，增量式地整合到一个不断演化的语义图中。具体而言，首先基于嵌入的相似度来识别当前图 $G_{t_{s}}^{k}$ 与新提取三元组 $T_{t_{s}}^{k+1}$ 之间重叠或冲突的部分。随后，将匹配到的三元组连同新三元组一同提供给大语言模型（LLM），由后者确定需要移除的陈旧或冲突三元组 $T_{remove}$ 以及应当修订或新增的三元组 $T_{update}$ 。形式上，巩固过程可表示为：
Consolidate $(G_{t_s}^k, T_{t_s}^{k+1}) = (G_{t_s}^k \setminus T_{\text{remove}}) \cup T_{\text{update}}$ . (3)
最终得到的语义记忆是一个持续演化的知识图谱 $\mathcal{M}_s = G_{t_s}^M$ ，其中 $M$ 表示最终片段的索引，用于捕捉视频的长期知识。 视觉记忆构建：视觉记忆捕捉文本无法完全传达的丰富视觉细节，包括详细的物体外观、场景动态以及精确的空间上下文。WorldMM 显式构建视觉记忆，以使推理扎根于视觉证据。我们考虑两种调用视觉记忆的场景：当检索代理搜索与特定关键词相关的场景时，以及当代理在之前的检索步骤中确定了时间戳以便检查相应帧时。因此，我们采用两种互补策略来构建视觉记忆：通过自然语言查询进行基于特征的检索，以及基于时间戳的检索以实现精确的时间定位。具体而言，我们将每个视频划分为时长为 $t_{v}$ 的短且固定长度的片段，使用多模态编码器将每个片段 $V_{t_{v}}^{k}$ 编码为视觉特征 $f_{v}^{k}$ ，从而形成一个由嵌入集合构成的基于特征的视觉记忆：

$$
\mathcal {M} _ {v} ^ {f} = \{f _ {v} ^ {1}, f _ {v} ^ {2}, \ldots , f _ {v} ^ {L} \}.\tag{4}
$$

同时，为了支持基于时间戳的检索，每一帧都与其对应的时间戳配对：

$$
\mathcal {M} _ {v} ^ {I} = \left\{\left(t _ {i}, I _ {i}\right) \mid I _ {i} = V (t _ {i}), t _ {i} \in [ 0, \operatorname{len} (V) ] \right\}.\tag{5}
$$

这使得能够直接访问视频中特定时刻的视觉证据。最后，完整的视觉记忆通过将特征级嵌入与帧级索引相结合，整合了这两个组成部分 $M_{v} = M_{v}^{f} \cup M_{v}^{I}$。

## 3.2. 自适应记忆检索

在本节中，我们阐述 WorldMM 如何根据给定查询，从相应的时间范围内动态检索最相关的多模态记忆。针对长视频的检索智能体推理需要整合来自多个记忆源的异构信息。为此，检索智能体基于用户问题和检索历史，迭代地决定访问哪个记忆源以及发出何种查询。利用各记忆组件的显著特性，它自适应地选择最相关的源并生成模态特定的查询 $[14, 42]$ 。通过连续迭代，智能体逐步优化其检索策略并构建更完善的知识集合。形式上，我们将检索智能体 $\mathbf{R}$ 定义为一个多模态推理模块，用于迭代地选择记忆源并制定相应的查询。在第 $i$ 次迭代中，$\mathbf{R}$ 以用户查询 $q$ 和先前检索历史集合 $r_{<i} = \{r_1, \ldots, r_{i-1}\}$ 作为输入，并输出一个记忆–查询对或停止信号：

$$
\mathcal {R} (q, r _ {<   i}) = \left\{ \begin{array}{l l} (m _ {i}, q _ {i}) & \text { if   } r _ {<   i} \text {   insufficient   and   } i \leq N, \\ \text { STOP } & \text { otherwise }, \end{array} \right.\tag{6}
$$

其中 $m_{i} \in \{M_{e}, M_{s}, M_{v}\}$，N 表示最大迭代次数。如果检索器输出记忆–查询对 $(m_{i}, q_{i})$，它将使用搜索查询 $q_{i}$ 从记忆 $m_{i}$ 中检索相关信息，并带着更新后的上下文 $r_{\leq i}$ 进入下一次迭代。当检索器输出 STOP 时，表明已收集到足够的信息。此时迭代过程终止，所有检索结果 $\{r_{1}, \ldots, r_{n}\}$ 被传递给响应智能体以生成最终回复。 情景记忆检索（Episodic Memory Retrieval）
情景记忆检索由检索器提供的查询 q 引导，该查询指定了从情景记忆中获取的目标信息。主要挑战在于确定合适的时间范围，因为情景记忆包含覆盖不同时间跨度的多个图。WorldMM 采用由粗到细的多尺度检索策略。具体而言，对于每个时间图 $G_{t_{i}}$，模型首先基于个性化 PageRank (PPR) 分数和查询 q，利用基于图的检索框架检索出前 k 个候选描述文本，遵循 Gutiérrez 等人 [11] 的方法。随后，大语言模型充当跨尺度重排序器，联合分析所有时间尺度下的查询和候选项。它选择最相关的时间范围并细化检索内容，最终输出前 m 个描述文本。通过从多尺度记忆中进行检索，模型利用了粗粒度的时间背景和细粒度的细节信息。 语义记忆检索（Semantic Memory Retrieval）
语义记忆同样以图的形式表示，并使用基于 PPR 的检索算法进行查询。与在节点及其时间结构上操作的情景记忆检索不同，语义检索侧重于编码为实体间边的关系知识。由于标准的 PPR 分数衡量的是节点层面的相关性，我们通过将每条边的得分设为其两个连接节点的 PPR 值之和，对其进行调整以适应基于边的推理。然后选取对应于最高分边的前 k 个三元组作为最终的检索结果。 视觉记忆检索（Visual Memory Retrieval）
根据第 3.1 节，视觉记忆检索以两种互补模式运行：基于特征的搜索和基于时间戳的访问。在基于特征的模式下，检索智能体构建查询 q，使用多模态编码器将其编码为文本特征 $f_{t}$，并根据 $f_{t}$ 与视觉特征之间的余弦相似度，从 $M_{v}^{f}$ 中检索出前 k 个相关的视频片段。在基于时间戳的模式下，当确定了特定的时间范围（通常在情景检索之后），直接从 $M_{v}^{I}$ 中获取相应的帧。通过结合这两种模式，WorldMM 实现了对语义和时间层面视觉信息的灵活且有效的访问。

## 3.3. 响应生成

最后，当检索智能体判定已收集到充分的信息时，检索过程终止。随后，将包含所选记忆、对应查询及检索结果的检索历史与原始用户查询一并传递给响应智能体。响应智能体基于检索到的信息生成最终答案。这种检索器与响应器的明确分离使各组件能够专注于各自的目标，从而确保高效的检索和响应生成。

## 4. 实验结果

## 4.1. 实验设置

数据集与评估指标：我们在五个需要长视频推理能力的基准测试上评估 WorldMM 的性能。EgoLifeQA $[41]$ 和 Ego-R1 Bench $[30]$ 包含为期一周的视频，而 HippoVlog $[19]$ 采用博客风格内容，需同时理解音频和视频流。我们还在 LVBench $[32]$ 和 Video-MME (long) $[7]$ 上评估通用视频理解能力，这些基准测试使用小时级长度的视频。所有基准测试均采用多项选择题形式，并以准确率作为评估指标。更多数据集细节请参阅附录 A。

基线方法 我们将 WorldMM 与一系列全面的基线方法进行对比，涵盖基础视频大语言模型、长视频理解模型、检索增强生成（RAG）系统以及基于记忆的模型。基础视频大语言模型包括 GPT-5 $[23]$、Gemini 2.5 Pro $[4]$ 和 Qwen3-VL-8B-Instruct $[1]$；长视频理解模型包括 VideoChat-Flash $[18]$、TimeR1 $[35]$ 和 Video-RTS $[36]$，这些模型均在输入容量范围内对帧进行均匀采样。我们进一步评估了 RAG 方法，包括 LightRAG $[10]$ 和 HippoRAG $[11]$ 等文本检索方法（用于检索视频字幕），以及 Video-RAG $[21]$（用于检索相关片段）。最后，我们与用于长视频推理的基于记忆的框架进行了对比，包括 EgoRAG $[41]$、EgoR1 $[30]$、HippoMM $[19]$ 和 M3-Agent $[20]$。 实现细节 我们采用 VLM2Vec-V2 [22] 作为视觉记忆检索的多模态编码器。在记忆构建过程中，使用 GPT-5-mini 来构建情景记忆和语义记忆。我们将本方法与两种视频大语言模型结合进行实验：GPT-5 和 Qwen3-VL-8B-Instruct，它们分别作为检索和响应智能体，记为 WorldMM-GPT 和 WorldMM-8B。我们在情景记忆中应用针对特定数据集的时间尺度进行时间分割。例如，对于 Ego-LifeQA 数据集，我们使用 30 秒、3 分钟、10 分钟和 1 小时的时间间隔。其他基准测试的配置、更多实验细节及提示词详见附录 B。

Table 1. Performance of WorldMM with various baselines across long video QA benchmarks. “-” denotes a proprietary backbone.

<table><tr><td>Model</td><td></td><td>EgoLife QA</td><td>Ego-R1 Bench</td><td>Hippo Vlog</td><td>LV Bench</td><td>Video-MME (L)</td><td>Avg.</td></tr><tr><td colspan="8">Base Models</td></tr><tr><td>Qwen3-VL-8B [1]</td><td>8B</td><td>38.6</td><td>35.7</td><td>74.4</td><td>48.3</td><td>61.0</td><td>51.6</td></tr><tr><td>Gemini 2.5 Pro [4]</td><td>-</td><td>46.4</td><td>46.7</td><td>72.0</td><td>57.0</td><td>55.7</td><td>55.6</td></tr><tr><td>GPT-5 [23]</td><td>-</td><td>48.6</td><td>46.3</td><td>75.7</td><td>60.4</td><td>74.3</td><td>61.1</td></tr><tr><td colspan="8">Long Video LLMs</td></tr><tr><td>VideoChat-Flash [18]</td><td>7B</td><td>34.2</td><td>42.7</td><td>58.0</td><td>33.2</td><td>44.1</td><td>42.4</td></tr><tr><td>Time-R1 [35]</td><td>7B</td><td>48.8</td><td>48.0</td><td>54.6</td><td>31.1</td><td>37.6</td><td>44.0</td></tr><tr><td>Video-RTS [36]</td><td>7B</td><td>48.2</td><td>47.4</td><td>59.0</td><td>39.8</td><td>47.9</td><td>48.6</td></tr><tr><td colspan="8">RAG-based Video LLMs</td></tr><tr><td>LightRAG [10]</td><td>-</td><td>48.8</td><td>52.3</td><td>47.4</td><td>30.4</td><td>46.6</td><td>45.1</td></tr><tr><td>HippoRAG [11]</td><td>-</td><td>59.6</td><td>56.0</td><td>63.2</td><td>54.0</td><td>52.1</td><td>57.0</td></tr><tr><td>Video-RAG [21]</td><td>-</td><td>55.4</td><td>49.7</td><td>65.1</td><td>33.1</td><td>55.4</td><td>51.7</td></tr><tr><td colspan="8">Memory-based Video LLMs</td></tr><tr><td>EgoRAG [41]</td><td>-</td><td>52.0</td><td>49.0</td><td>57.5</td><td>32.2</td><td>41.1</td><td>46.4</td></tr><tr><td>Ego-R1 [30]</td><td>3B</td><td>53.0</td><td>52.0</td><td>58.8</td><td>34.1</td><td>42.7</td><td>48.1</td></tr><tr><td>HippoMM [19]</td><td>-</td><td>54.6</td><td>53.0</td><td>71.9</td><td>38.2</td><td>41.6</td><td>51.8</td></tr><tr><td>M3-Agent [20]</td><td>7B</td><td>53.5</td><td>52.0</td><td>65.5</td><td>49.3</td><td>55.3</td><td>55.1</td></tr><tr><td colspan="8">WorldMM (Ours)</td></tr><tr><td>WorldMM-8B</td><td>8B</td><td>56.4</td><td>52.0</td><td>69.7</td><td>55.4</td><td>66.0</td><td>59.9</td></tr><tr><td>WorldMM-GPT</td><td>-</td><td>65.6</td><td>65.3</td><td>78.3</td><td>61.9</td><td>76.6</td><td>69.5</td></tr></table>

## 4.2. 主要结果

表1展示了所提出的WorldMM模型与基线模型的评估结果。WorldMM在各项长视频理解基准测试中均显著优于所有基线模型。具体而言，WorldMM-GPT的平均得分达到69.5%，比最强基线高出8.4%。与基础模型相比，我们模型的两种变体在平均意义上均超越了对应的基线模型8%以上，凸显了本框架在无需完整处理视频的情况下利用强大推理能力的有效性。另一方面，长视频大语言模型类别中的模型表现最弱，在EgoLifeQA和Ego-R1 Bench上的所有结果均低于50%，表明这些方法在处理长达数天的视频时效果不佳。与此同时，包括我们在内的基于检索和记忆的方法在Ego-LifeQA和Ego-R1 Bench上的得分大多高于52%，这表明对于长视频理解而言，选择性地检索相关片段比处理完整的视频序列更为有效。与其他同样依赖GPT主干网络的基于检索的模型（如HippoRAG和HippoMM）相比，我们的模型在平均准确率上取得了显著更高的成绩（69.5% vs. 57.0% 和 51.8%）。这些结果表明，整合文本和视觉记忆并自适应地选择时间范围对于有效的视频推理至关重要。

## 4.3. 多模态记忆的有效性

为了考察我们框架中各个记忆模块的贡献，我们进行了消融实验，通过调整可用记忆的组成来进行评估。表2汇总的评估结果表明，随着更多记忆的引入，性能持续提升。这一发现证实了不同的记忆能够捕捉互补的知识形式。本节后续的所有实验均使用 WorldMM-GPT 进行。

![](images/3.jpg)  
Figure 3. Memory type utilization of WorldMM on five distinctive categories in EgoLifeQA.

情景记忆的影响 为了考察 WorldMM 中检索数据模态带来的性能差异，我们分别仅使用情景记忆（E）和仅使用视觉记忆（V）对模型进行评估，并将结果汇报于表 2。平均而言，仅使用情景记忆的性能比仅使用视觉记忆高出 20%。这主要是因为文本信息更容易被组织成图结构，从而实现高效检索，而将视觉帧索引为结构化表示仍然具有挑战性。 视觉记忆的影响 视觉记忆在对感知理解要求较高的类别（如物体识别或动作解释）中发挥着尤为重要的作用。如表 2 所示，在 EgoLifeQA 和 Ego-R1 Bench 的 EntityLog 和 EventRecall 类别，以及 HippoVlog 的 Visual 和 Audio+Visual 类别中，视觉记忆显著提升了准确率。完整配置（E+S+V）相较于无视觉配置（E+S）的平均提升幅度为 4.2%。这一改进源于视觉信息保留了难以用文本表征的空间和感知细节。如图 4(a) 所示，当仅依赖情景记忆时，模型未能捕捉到诸如烘焙食品种类等物体细节，导致回答错误。相比之下，视觉记忆提供了包含完整场景的相应帧，从而能够准确解释物体和活动。 语义记忆的影响 语义记忆对于需要基于长期依赖和抽象关系进行推理的类别最为有益。这一效果在 EgoLifeQA 和 Ego-R1 Bench 的 HabitInsight 和 Relation-Map 类别中表现得尤为明显。配备完整记忆的模型在 HabitInsight 上达到了 76.9% 的准确率，相较于不使用语义记忆的设置（E+V）提升了 23%。这一显著增益表明，语义记忆充当了一个结构化知识库，捕获了随时间积累的关系性或习惯性知识。图 4(b) 中的定性示例阐明了这一行为：仅靠情景记忆无法推断超出单一事件的习惯性动作。相反，语义记忆捕捉到了厨房湿巾的重复使用情况，使模型能够通过长期推理得出正确答案。

Table 2. Performance of WorldMM across multiple benchmarks using different memory types. E, S, and V denote episodic, semantic, and visual memories, respectively. Combinations with “+” indicate multiple memory types are used.

<table><tr><td rowspan="2">Model</td><td colspan="6">EgoLifeQA</td><td colspan="6">Ego-R1 Bench</td><td colspan="5">HippoVlog</td><td rowspan="2">LVBench</td><td rowspan="2">Video-MME (L)</td><td rowspan="2">Avg.</td></tr><tr><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Aud.</td><td>Vis.</td><td>A+V</td><td>Summ.</td><td>Avg.</td></tr><tr><td>E</td><td>57.6</td><td>61.1</td><td>70.5</td><td>61.6</td><td>69.8</td><td>62.6</td><td>54.5</td><td>70.7</td><td>53.9</td><td>52.6</td><td>57.9</td><td>57.0</td><td>72.4</td><td>73.2</td><td>68.4</td><td>80.4</td><td>73.6</td><td>60.6</td><td>72.7</td><td>64.9</td></tr><tr><td>V</td><td>40.8</td><td>35.7</td><td>36.1</td><td>34.4</td><td>39.7</td><td>37.2</td><td>36.5</td><td>34.1</td><td>23.1</td><td>31.6</td><td>28.2</td><td>34.2</td><td>35.2</td><td>66.4</td><td>54.8</td><td>48.8</td><td>51.3</td><td>47.4</td><td>64.2</td><td>44.9</td></tr><tr><td>E+S</td><td>56.8</td><td>61.9</td><td>73.8</td><td>62.4</td><td>71.4</td><td>63.4</td><td>59.3</td><td>68.3</td><td>69.2</td><td>57.9</td><td>60.5</td><td>61.0</td><td>70.8</td><td>75.2</td><td>68.8</td><td>80.4</td><td>73.8</td><td>58.8</td><td>74.1</td><td>66.8</td></tr><tr><td>E+V</td><td>59.2</td><td>63.5</td><td>70.5</td><td>60.8</td><td>68.8</td><td>63.3</td><td>65.1</td><td>68.3</td><td>53.9</td><td>47.4</td><td>57.9</td><td>63.0</td><td>73.2</td><td>77.2</td><td>70.8</td><td>79.6</td><td>75.2</td><td>59.8</td><td>76.0</td><td>66.9</td></tr><tr><td>E+S+V</td><td>62.4</td><td>64.3</td><td>75.4</td><td>62.4</td><td>71.4</td><td>65.6</td><td>64.6</td><td>70.7</td><td>76.9</td><td>57.9</td><td>63.2</td><td>65.3</td><td>75.6</td><td>81.6</td><td>73.2</td><td>82.8</td><td>78.3</td><td>61.9</td><td>76.6</td><td>69.5</td></tr></table>

![](images/4.jpg)  
Figure 4. Qualitative results. (a) Episodic memory alone cannot capture detailed visual context. The retrieval agent dynamically retrieves from visual memory, enabling access to fine-grained visual details. (b) To address the limitations of episodic memory in representing relationships or habitual behaviors, the retrieval agent proactively accesses semantic memory, allowing it to incorporate habitual knowledge.

在多模态记忆上的自适应检索为了进一步分析不同类别在 WorldMM 中对各类记忆模态的依赖差异，我们量化了每个类别在所有检索迭代中各记忆类型的调用比例。如图 3 所示，尽管情景记忆在所有任务中都发挥着基础作用，但某些类别更倾向于频繁选择它而非其他记忆类型：HabitInsight（习惯洞察）和 RelationMap（关系图谱）主要依赖于语义记忆，反映出其对基于长期模式进行推理的依赖。相比之下，EntityLog（实体日志）和 EventRecall（事件回忆）则更多地从视觉记忆中受益，因为视觉记忆提供了文本未能完全捕捉的细粒度感知细节。这种选择性利用表明，模型能够针对每个类别动态强调最相关的记忆类型，并以上下文依赖的方式发挥每种记忆类型的优势。这些结果证实，不同类型的记忆具有独特且互补的优势。

## 4.4. 动态时间范围检索

我们使用时间交并比（tIoU）评估不同时间尺度事件上的情景记忆检索性能，tIoU 衡量检索片段与真实标注数据（ground truth）片段之间的重叠程度，即其交集持续时间与并集持续时间的比值。我们将 WorldMM 与多种模型在时间定位、单模态检索、长程自我中心视频检索及关键帧选择任务上进行比较。基线模型的详细信息见附录 C.1。如表 3 所示，WorldMM 的 tIoU 得分显著优于强基线模型。值得注意的是，基于推理的检索和关键帧选择方法的 tIoU 值较低，表明其在处理长输入上下文时存在困难。此外，图 5 表明，更高的 tIoU 与整体准确率提升直接相关，尤其在理解长视频方面表现更为明显。

## 4.5. 多轮检索的效能

我们通过限制最大检索步数来验证模型多轮方法的有效性。图 7 的结果表明，在所有基准测试中，随着迭代次数的增加，性能持续提升。值得注意的是，在 EgoLifeQA 基准上，允许最多五步检索相较于单步检索带来了 9.3% 的性能提升。这一增益源于多次迭代使检索智能体能够收集更多相关信息，并在早期尝试效果不佳时优化其检索策略。此类优化的一个示例见附录 F.2，其中模型修正了初始不相关的检索结果，从而生成更准确且更具上下文依据的回答。

Table 3. Average tIoU (%) across three benchmarks.

<table><tr><td>Model</td><td>EgoLifeQA</td><td>Ego-R1 Bench</td><td>LVBench</td></tr><tr><td>Time-R1 [35]</td><td>0.58</td><td>0.59</td><td>2.70</td></tr><tr><td>Qwen3 Emb. [46]</td><td>4.35</td><td>2.87</td><td>4.54</td></tr><tr><td>HippoRAG [11]</td><td>4.00</td><td>3.28</td><td>4.30</td></tr><tr><td>InternVideo2 [34]</td><td>3.36</td><td>2.60</td><td>3.55</td></tr><tr><td>EgoRAG [41]</td><td>3.60</td><td>2.73</td><td>3.50</td></tr><tr><td>Ego-R1 [30]</td><td>3.70</td><td>2.89</td><td>3.60</td></tr><tr><td>AKS [29]</td><td>2.75</td><td>2.30</td><td>3.52</td></tr><tr><td>WorldMM (Ours)</td><td>10.09</td><td>9.17</td><td>9.57</td></tr></table>

Table 4. Comparison of model variants by changing each module.

<table><tr><td rowspan="2">Model</td><td colspan="6">EgoLifeQA</td><td>LVBench</td></tr><tr><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Acc.</td></tr><tr><td colspan="8">Episodic Memory</td></tr><tr><td>Fixed Timescale</td><td>44.8</td><td>51.6</td><td>60.7</td><td>51.2</td><td>58.7</td><td>51.8</td><td>47.9</td></tr><tr><td>Embedding Retrieval</td><td>45.6</td><td>52.4</td><td>59.0</td><td>54.4</td><td>52.4</td><td>52.0</td><td>50.9</td></tr><tr><td colspan="8">Semantic Memory</td></tr><tr><td>w/o Consolidation</td><td>48.8</td><td>53.2</td><td>57.4</td><td>51.2</td><td>60.7</td><td>53.0</td><td>54.2</td></tr><tr><td colspan="8">Visual Memory</td></tr><tr><td>Feature Retrieval</td><td>45.6</td><td>51.6</td><td>62.3</td><td>58.4</td><td>55.6</td><td>53.6</td><td>52.4</td></tr><tr><td>Timestamp Retrieval</td><td>41.6</td><td>50.0</td><td>63.9</td><td>56.8</td><td>54.0</td><td>51.8</td><td>52.9</td></tr><tr><td>WorldMM (Ours)</td><td>49.6</td><td>56.4</td><td>63.9</td><td>58.4</td><td>58.7</td><td>56.4</td><td>55.4</td></tr></table>

![](images/5.jpg)  
Figure 5. Average tIoU and performance of WorldMM and baselines.

![](images/6.jpg)  
Figure 6. Average latency and performance of WorldMM and baselines.

![](images/7.jpg)  
Figure 7. Accuracy of WorldMM with different maximum retrieval steps.

## 4.6. 效率分析

为评估我们框架的效率，我们在 EgoLifeQA 数据集上随机抽取的 100 个查询上测量了 WorldMM 的端到端延迟。如图 6 所示，与基线方法相比，我们的方法实现了更优的延迟–准确率权衡。长视频大语言模型带来了显著更高的推理延迟，同时性能仍相对较低。尽管基于检索增强生成（RAG）或记忆的方法提供了更好的延迟表现，但它们通常需要进行大量的预处理，且存在明显的性能差距。相比之下，WorldMM 通过允许检索智能体自适应地终止迭代，并仅检索相关片段，从而实现了低延迟和显著更高的准确率。

## 4.7. 记忆模块的有效性

为实现有效的长视频推理，WorldMM 针对不同记忆模块采用了不同的策略。表 4 报告了 WorldMM-8B 在各种模块配置下的结果，各方法细节详见附录 C.2。对于情景记忆，使用固定的单一时间尺度或嵌入向量替代图结构，分别导致平均准确率下降 6.1% 和 4.4%，这凸显了多尺度结构化知识的重要性。对于语义记忆，移除巩固过程会导致需要长期推理的任务类别准确率下降约 7%，这表明支持长期推理需要知识的持续整合。最后，对于视觉记忆，禁用其双模检索机制会导致准确率下降约 3%，表明每种模式在检索特定场景或访问更广泛的时间范围方面均提供了互补的优势。

## 5. 结论

我们提出了 WorldMM，一种新颖的记忆智能体，旨在感知并记住以长视频流形式呈现的世界。为了解决长视频推理中的挑战，我们引入了一种多模态、多尺度的记忆机制，通过自适应检索整合文本和视觉信息。通过在多种模态和时间尺度上构建独立的记忆，并结合一个能够迭代识别相关信息的检索智能体，我们的方法实现了对长视频的有效且灵活的推理。我们在多个涵盖从小时级到周级视频的基准数据集上验证了模型的有效性，结果表明 WorldMM 提供了一种具有潜力的解决方案，能够在各种长视频推理任务中展现出稳健的性能。

## 致谢

本研究得到了韩国政府（MSIT）资助的信息通信技术技术规划与评估院（IITP） grants（RS-2019-II190075，人工智能研究生院项目（KAIST））、韩国国家研究基金会（NRF）由韩国政府（MSIT）资助的 grant（RS-2023-00256259）、韩国健康福利部及科学技术信息通信部支持的韩国药物发现机器学习账本编排项目（K-MELLODDY）grant（RS-2024-00460870）、韩国科学技术信息通信部（MSIT）支持并与全球AI前沿实验室国际合作研究相关的研究所信息与通信技术规划与评估院（IITP）grants（RS-2024-00469482 & RS-2024-00509279）、韩国政府（MSIT）资助的信息通信技术规划与评估院（IITP）grant（RS-2022-II220713，适用于现实问题的元学习），以及南洋理工大学（NTU）启动资金的支持。

## References

[1] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025. 1, 5, 6, 14, 15

[2] Keshigeyan Chandrasegaran, Agrim Gupta, Lea M. Hadzic, Taran Kota, Jimming He, Cristóbal Eyzaguirre, Zane Durante, Manling Li, Jiajun Wu, and Li Fei-Fei. Hourvideo: 1-hour video-language understanding. In Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024, 2024. 2

[3] Guo Chen, Lidong Lu, Yicheng Liu, Liangrui Dong, Lidong Zou, Jixin Lv, Zhenquan Li, Xinyi Mao, Baoqi Pei, Shihao Wang, et al. Towards multimodal lifelong understanding: A dataset and agentic baseline. arXiv preprint arXiv:2603.05484, 2026. 3

[4] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025. 1, 2, 5, 6, 14, 15

[5] Saul José Rodrigues dos Santos, António Farinhas, Daniel C. McNamee, and André F. T. Martins. ∞-video: A training-free approach to long video understanding via continuous-time memory consolidation. In Forty-second International Conference on Machine Learning, ICML 2025, Vancouver, BC, Canada, July 13-19, 2025, 2025. 2

[6] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In Computer Vision

- ECCV 2024 - 18th European Conference, Milan, Italy, September 29-October 4, 2024, Proceedings, Part XXII, pages 75–92. Springer, 2024. 1

[7] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Caifeng Shan, Ran He, and Xing Sun. Video-mme: The first-ever comprehensive evaluation benchmark of multimodal llms in video analysis. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 24108–24118. Computer Vision Foundation / IEEE, 2025. 1, 2, 5, 12, 13

[8] Sanchit Gandhi, Patrick Von Platen, and Alexander M Rush. Distil-whisper: Robust knowledge distillation via large-scale pseudo labelling. arXiv preprint arXiv:2311.00430, 2023. 13  
[9] Google DeepMind. Gemini 3 flash model card, 2025. 17

[10] Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, and Chao Huang. LightRAG: Simple and fast retrieval-augmented generation. In Findings of the Association for Computational Linguistics: EMNLP 2025, pages 10746–10761, Suzhou, China, 2025. Association for Computational Linguistics. 5, 6, 13, 14, 15

[11] Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi, Sizhe Zhou, and Yu Su. From RAG to memory: Non-parametric continual learning for large language models. In Forty-second International Conference on Machine Learning, ICML 2025, Vancouver, BC, Canada, July 13-19, 2025, 2025. 5, 6, 8, 13, 14, 15, 16

[12] Bo He, Hengduo Li, Young Kyun Jang, Menglin Jia, Xuefei Cao, Ashish Shah, Abhinav Shrivastava, and Ser-Nam Lim. MA-LMM: memory-augmented large multimodal model for long-term video understanding. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2024, Seattle, WA, USA, June 16-22, 2024, pages 13504–13514. IEEE, 2024. 2

[13] Sunil Hwang, Jaehong Yoon, Youngwan Lee, and Sung Ju Hwang. EVEREST: efficient masked video autoencoder by removing redundant spatiotemporal tokens. In Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024, 2024. 2

[14] Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju Hwang, and Jong Park. Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 7036–7050, Mexico City, Mexico, 2024. Association for Computational Linguistics. 4

[15] Soyeong Jeong, Kangsan Kim, Jinheon Baek, and Sung Ju Hwang. VideoRAG: Retrieval-augmented generation over video corpus. In Findings of the Association for Computational Linguistics: ACL 2025, pages 21278–21298, Vienna, Austria, 2025. Association for Computational Linguistics. 3

[16] Kangsan Kim, Yanlai Yang, Suji Kim, Woongyeong Yeo, Youngwan Lee, Mengye Ren, and Sung Ju Hwang. MA-EgoQA: Question answering over egocentric videos from

multiple embodied agents. arXiv preprint arXiv:2603.09827, 2026. 3

[17] Mingxin Li, Yanzhao Zhang, Dingkun Long, Keqin Chen, Sibo Song, Shuai Bai, Zhibo Yang, Pengjun Xie, An Yang, Dayiheng Liu, et al. Qwen3-vl-embedding and qwen3-vl-reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. arXiv preprint arXiv:2601.04720, 2026. 17

[18] Xinhao Li, Yi Wang, Jiashuo Yu, Xiangyu Zeng, Yuhan Zhu, Haian Huang, Jianfei Gao, Kunchang Li, Yinan He, Chenting Wang, Yu Qiao, Yali Wang, and Limin Wang. Videochat-flash: Hierarchical compression for long-context video modeling. In The Fourteenth International Conference on Learning Representations, ICLR 2026, Rio de Janeiro, Brazil, April 23-27, 2026, 2026. 2, 5, 6, 14, 15

[19] Yueqian Lin, Qinsi Wang, Hancheng Ye, Yuzhe Fu, Hai Li, Yiran Chen, et al. Hippomm: Hippocampal-inspired multimodal memory for long audiovisual event understanding. arXiv preprint arXiv:2504.10739, 2025. 1, 2, 3, 5, 6, 12, 14, 15

[20] Lin Long, Yichen He, Wentao Ye, Yiyuan Pan, Yuan Lin, Hang Li, Junbo Zhao, and Wei Li. Seeing, listening, remembering, and reasoning: A multimodal agent with long-term memory. In The Fourteenth International Conference on Learning Representations, ICLR 2026, Rio de Janeiro, Brazil, April 23-27, 2026, 2026. 1, 2, 3, 4, 5, 6, 13, 14, 15, 18

[21] Yongdong Luo, Xiawu Zheng, Guilin Li, Shukang Yin, Haojia Lin, Chaoyou Fu, Jinfa Huang, Jiayi Ji, Fei Chao, Jiebo Luo, and Rongrong Ji. Video-RAG: Visually-aligned retrieval-augmented long video comprehension. In Advances in Neural Information Processing Systems 39: Annual Conference on Neural Information Processing Systems 2025, NeurIPS 2025, San Diego, CA, USA, December 2 - 7, 2025, 2025. 3, 5, 6, 13, 14, 15

[22] Rui Meng, Ziyan Jiang, Ye Liu, Mingyi Su, Xinyi Yang, Yuepeng Fu, Can Qin, Raghuveer Thirukovalluru, Xuan Zhang, Zeyuan Chen, Ran Xu, Caiming Xiong, Yingbo Zhou, Wenhu Chen, and Semih Yavuz. VLM2vec-v2: Advancing multimodal embedding for videos, images, and visual documents. Transactions on Machine Learning Research, 2026. 5

[23] OpenAI. Openai gpt-5 system card. arXiv preprint arXiv:2601.03267, 2025. 1, 2, 5, 6, 14, 15

[24] Kun Ouyang, Yuanxin Liu, Linli Yao, Yishuo Cai, Hao Zhou, Jie Zhou, Fandong Meng, and Xu Sun. Conan: Progressive learning to reason like a detective over multi-scale visual evidence. arXiv preprint arXiv:2510.20470, 2025. 2

[25] Jongwoo Park, Kanchana Ranasinghe, Kumara Kahatapitiya, Wonjeong Ryu, Donghyun Kim, and Michael S Ryoo. Too many frames, not all useful: Efficient strategies for long-form video QA. In Workshop on Video-Language Models @ NeurIPS 2024, 2025. 2

[26] Xubin Ren, Lingrui Xu, Long Xia, Shuaiqiang Wang, Dawei Yin, and Chao Huang. Videorag: Retrieval-augmented generation with extreme long-context videos. arXiv preprint arXiv:2502.01549, 2025. 3

[27] Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, Zhuang Liu, Hu Xu, Hyunwoo J. Kim, Bilge Soran, Raghuraman Krishnamoorthi, Mohamed Elhoseiny, and Vikas Chandra. Longvu: Spatiotemporal adaptive compression for long video-language understanding. In Forty-second International Conference on Machine Learning, ICML 2025, Vancouver, BC, Canada, July 13-19, 2025, 2025. 2

[28] Xiaoqian Shen, Wenxuan Zhang, Jun Chen, and Mohamed Elhoseiny. Vgent: Graph-based retrieval-reasoning-augmented generation for long video understanding. In Advances in Neural Information Processing Systems 39: Annual Conference on Neural Information Processing Systems 2025, NeurIPS 2025, San Diego, CA, USA, December 2 - 7, 2025, 2025. 3

[29] Xi Tang, Jihao Qiu, Lingxi Xie, Yunjie Tian, Jianbin Jiao, and Qixiang Ye. Adaptive keyframe sampling for long video understanding. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 29118–29128. Computer Vision Foundation / IEEE, 2025. 2, 8, 14, 16

[30] Shulin Tian, Ruiqi Wang, Hongming Guo, Penghao Wu, Yuhao Dong, Xiuying Wang, Jingkang Yang, Hao Zhang, Hongyuan Zhu, and Ziwei Liu. Ego-r1: Chain-of-tool-thought for ultra-long egocentric video reasoning. arXiv preprint arXiv:2506.13654, 2025. 1, 3, 5, 6, 8, 12, 13, 14, 15, 16

[31] Shaoguang Wang, Ziyang Chen, Yijie Xu, Weiyu Guo, and Hui Xiong. Less is more: Token-efficient video-qa via adaptive frame-pruning and semantic graph integration. arXiv preprint arXiv:2508.03337, 2025. 2

[32] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Ming Ding, Xiaotao Gu, Shiyu Huang, Bin Xu, Yuxiao Dong, and Jie Tang. Lvbench: An extreme long video understanding benchmark. In IEEE/CVF International Conference on Computer Vision, ICCV 2025, Honolulu, Hawaii, USA, October 19 - 23, 2025, pages 22958–22967. IEEE, 2025. 1, 2, 5, 12

[33] Xidong Wang, Dingjie Song, Shunian Chen, Junying Chen, Zhenyang Cai, Chen Zhang, Lichao Sun, and Benyou Wang. LongLLaVA: Scaling multi-modal LLMs to 1000 images efficiently via a hybrid architecture. In Findings of the Association for Computational Linguistics: EMNLP 2025, pages 21419–21436, Suzhou, China, 2025. Association for Computational Linguistics. 2

[34] Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Guo Chen, Baoqi Pei, Rongkun Zheng, Zun Wang, Yansong Shi, Tianxiang Jiang, Songze Li, Jilan Xu, Hongjie Zhang, Yifei Huang, Yu Qiao, Yali Wang, and Limin Wang. Internvideo2: Scaling foundation models for multimodal video understanding. In Computer Vision - ECCV 2024 - 18th European Conference, Milan, Italy, September 29-October 4, 2024, Proceedings, Part LXXXV, pages 396–416. Springer, 2024. 8, 14, 16

[35] Ye Wang, Ziheng Wang, Boshen Xu, Yang Du, Kejun Lin, Zihan Xiao, Zihao Yue, Jianzhong Ju, Liang Zhang, Dingyi Yang, Xiangnan Fang, Zewen He, Zhenbo Luo, Wenxuan

Wang, Junqi Lin, Jian Luan, and Qin Jin. Time-r1: Post-training large vision language model for temporal video grounding. In Advances in Neural Information Processing Systems 39: Annual Conference on Neural Information Processing Systems 2025, NeurIPS 2025, San Diego, CA, USA, December 2 - 7, 2025, 2025. 2, 5, 6, 8, 14, 15, 16

[36] Ziyang Wang, Jaehong Yoon, Shoubin Yu, Md Mohaiminul Islam, Gedas Bertasius, and Mohit Bansal. Video-RTS: Rethinking reinforcement learning and test-time scaling for efficient and enhanced video reasoning. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 28126–28140, Suzhou, China, 2025. Association for Computational Linguistics. 2, 5, 6, 14, 15

[37] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for LLM reasoning on long videos. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 3272–3283. Computer Vision Foundation / IEEE, 2025. 2

[38] Yuan Xie, Tianshui Chen, Zheng Ge, and Lionel Ni. Videomtr: Reinforced multi-turn reasoning for long video understanding. arXiv preprint arXiv:2508.20478, 2025. 2

[39] Zeyu Xu, Junkang Zhang, Qiang Wang, and Yi Liu. E-vrag: Enhancing long video understanding with resource-efficient retrieval augmented generation. arXiv preprint 2508.01546, 2025. 3

[40] Zhucun Xue, Jiangning Zhang, Xurong Xie, yuxuan cai, Yong Liu, Xiangtai Li, and Dacheng Tao. AdavideoRAG: Omni-contextual adaptive retrieval-augmented efficient long video understanding. In Advances in Neural Information Processing Systems 39: Annual Conference on Neural Information Processing Systems 2025, NeurIPS 2025, San Diego, CA, USA, December 2 - 7, 2025, 2025. 3

[41] Jingkang Yang, Shuai Liu, Hongming Guo, Yuhao Dong, Xiamengwei Zhang, Sicheng Zhang, Pengyun Wang, Zitang Zhou, Binzhu Xie, Ziyue Wang, Bei Ouyang, Zhengyu Lin, Marco Cominelli, Zhongang Cai, Bo Li, Yuanhan Zhang, Peiyuan Zhang, Fangzhou Hong, Joerg Widmer, Francesco Gringoli, Lei Yang, and Ziwei Liu. Ego life: Towards egocentric life assistant. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 28885–28900. Computer Vision Foundation / IEEE, 2025. 1, 2, 3, 4, 5, 6, 8, 12, 13, 14, 15, 16

[42] Woongyeong Yeo, Kangsan Kim, Soyeong Jeong, Jinheon Baek, and Sung Ju Hwang. Universalrag: Retrieval-augmented generation over corpora of diverse modalities and granularities. arXiv preprint arXiv:2504.20734, 2025. 4

[43] Emmanouil Zaranis, António Farinhas, Saul Santos, Beatriz Canaverde, Miguel Moura Ramos, Aditya K Surikuchi, André Viveiros, Baohao Liao, Elena Bueno-Benito, Nithin Sivakumaran, et al. Movie facts and fibs (mf $^{2}$ ): A benchmark for long movie understanding. arXiv preprint arXiv:2506.06275, 2025. 2

[44] Congzhi Zhang, Zhibin Wang, Yinchao Ma, Jiawei Peng, Yi-han Wang, Qiang Zhou, Jun Song, and Bo Zheng. Rewatch-

r1: Boosting complex video reasoning in large vision-language models through agentic data synthesis. In The Fourteenth International Conference on Learning Representations, ICLR 2026, Rio de Janeiro, Brazil, April 23-27, 2026, 2026. 2

[45] Pan Zhang, Xiaoyi Dong, Yuhang Cao, Yuhang Zang, Rui Qian, Xilin Wei, Lin Chen, Yifei Li, Junbo Niu, Shuangrui Ding, et al. Internlm-xcomposer2.5-omnilive: A comprehensive multimodal system for long-term streaming video and audio interactions. arXiv preprint arXiv:2412.09596, 2024. 2

[46] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, et al. Qwen3 embedding: Advancing text embedding and reranking through foundation models. arXiv preprint arXiv:2506.05176, 2025. 8, 14, 16

[47] Yuanhan Zhang, Jinming Wu, Wei Li, Bo Li, Zejun Ma, Ziwei Liu, and Chunyuan Li. LLaVA-Video: Video Instruction Tuning With Synthetic Data. Trans. Mach. Learn. Res., 2025, 2025. 1

# WorldMM: Dynamic Multimodal Memory Agent for Long Video Reasoning

Supplementary Material

In this supplementary material, we provide additional details on the dataset (Sec. A), additional implementation details (Sec. B) and descriptions on experiments (Sec. C). We also present detailed and additional experimental results (Secs. D and E), qualitative analyses (Sec. F), and a discussion of limitations and broader impacts (Sec. G).

## A. Additional Details on Dataset

In this section, we provide additional details for each dataset used in our experiments. Tab. 5 summarizes the datasets, including the number of queries, domain categories, and the average video duration.

Table 5. Summary of benchmark datasets used in experiments.

<table><tr><td>Dataset</td><td># Queries</td><td>Domain</td><td>Avg. Video Length</td></tr><tr><td>EgoLifeQA [41]</td><td>500</td><td>Egocentric</td><td>44.3h</td></tr><tr><td>Ego-R1 Bench [30]</td><td>300</td><td>Egocentric</td><td>44.3h</td></tr><tr><td>HippoVlog [19]</td><td>1,000</td><td>Vlog</td><td>0.45h</td></tr><tr><td>LVBench [32]</td><td>1,534</td><td>General</td><td>1.14h</td></tr><tr><td>Video-MME (L) [7]</td><td>900</td><td>General</td><td>0.69h</td></tr></table>

## A.1. EgoLifeQA

EgoLifeQA [41] is a set of questions designed to test the capability of models to understand and remember everyday life from week-long video recordings. It includes questions that require recalling past events, tracking object locations, and reasoning over long-term activities. In our experiments, we use questions from the perspective of a single participant (A1: JAKE), along with his corresponding video stream, which spans 44.3 hours. The benchmark is organized into five distinct categories as follows.

EntityLog (Ent.) Questions that require recalling information about objects, such as their locations, states, or interactions. (Example: “Who used the screwdriver first?”)

EventRecall (EvR.) Questions that ask about specific past events, including what happened, when it occurred, and relevant context. (Example: “Shure mentioned Tiramisu, when was the last time we discussed making Tiramisu?”)

HabitInsight (Hab.) Questions aimed at identifying a person's recurring behaviors or long-term activity patterns. (Example: “What food does Alice love to eat?”)

RelationMap (Rel.) Questions involving understanding social relationships and interactions between people. (Example: “Who usually sings when Shure plays the guitar?”)

TaskMaster (Task) Questions focused on ongoing or pending tasks that require reasoning about what actions still need to be completed. (Example: “What are we planning to do in the afternoon?”)

## A.2. Ego-R1 Bench

Ego-R1 Bench $[30]$ is designed as a complementary evaluation to EgoLifeQA, but with a distinct focus on model reasoning. While both benchmarks focus on the same week-long egocentric video, Ego-R1 Bench targets multi-step, tool-augmented reasoning over ultra-long video. We reorganize query types of Ego-R1 Bench to the category adopted by EgoLifeQA, as shown in Tab. 6.

Table 6. Classification of queries under the EgoLifeQA category.

<table><tr><td>Category</td><td>Ego-R1 Category</td></tr><tr><td>EntityLog</td><td>EntityLog, FoodLog, HealthLog, TechLog</td></tr><tr><td>EventRecall</td><td>EventRecall, Event Recollection, Event Memory</td></tr><tr><td>HabitInsight</td><td>HabitInsight, Behavior Habit(s)</td></tr><tr><td>RelationMap</td><td>RelationMap, Interpersonal Relationships</td></tr><tr><td>TaskMaster</td><td>TaskMaster, Future Plan(s)</td></tr></table>

## A.3. HippoVlog

HippoVlog [19] contains 25 daily vlog videos with 1,000 multiple-choice questions for continuous audiovisual event understanding. The benchmark evaluates a model's ability to handle modality-specific information, with Auditory (Aud.) questions requiring reasoning over the audio stream (or transcript) and Visual (Vis.) questions focusing on the visual content. Auditory+Visual (A+V) queries test the model's ability to integrate information across both modalities, while Summarization (Summ.) questions assess higher-level reasoning over long temporal spans, requiring synthesis of events and semantic understanding from the continuous video.

## A.4. LVBench

LVBench [32] consists of 103 long videos, typically longer than an hour, with 1,549 multiple-choice questions for extreme long video understanding. The videos cover a general and diverse set of domains. Questions include both visual perception for recognizing entities or events in short segments and summarization for higher-level reasoning across extended sequences, evaluating models' ability to integrate information over both local and long-horizon contexts. In our experiments, we categorize questions into three groups based on their segment length, defined as the duration of video required to answer the question: Short (<30s), Medium (Med.) (30s\~5min), and Long (>5min). We excluded 15 questions without segment tags, leaving 1,534 questions in total for evaluation.

## A.5. Video-MME

Video-MME [7] is a comprehensive video understanding benchmark with 2,700 questions and varying video durations. In this experiment, we use only the long subset (>30min), containing 900 questions, to assess the model's capability on long video reasoning. We adopt the categories provided by the benchmark, with acronyms as follows: Action Reasoning (ARES), Action Recognition (AREC), Attribute Perception (ATTR), Counting Problem (CNT), Information Synopsis (ISYN), OCR Problems (OCR), Object Reasoning (ORES), Object Recognition (OREC), Spatial Perception (SPER), Spatial Reasoning (SRES), Temporal Perception (TPER), and Temporal Reasoning (TRES).

## B. Additional Implementation Details

We provide additional details on the baseline setup (Sec. B.1), the configuration of our proposed WorldMM (Sec. B.2), and the prompts used (Sec. B.3).

## B.1. Baseline Setup

Base Models & Long Video LLMs For all base models and long video LLMs, the video input is uniformly sampled at 0.5 fps and capped at 768 frames due to context length limitations, as described in Sec. 1. In this setting, the models operate solely on visual frames without access to video captions or speech transcripts.

RAG-based Video LLMs For text-based RAG video models, we construct a knowledge base from video captions. Specifically, each video is segmented into 30 second chunks, and set of captions from these segments serve as retrieval pool. LightRAG [10] performs dual-level retrieval, selecting either fine-grained (low-level) or abstracted (high-level) information from the knowledge graph generated from set of captions depending on the query. HippoRAG [11], in contrast, retrieves raw captions ranked by their PPR scores, treating each caption as a separate document. For Video-RAG [21] model, retrieval is performed directly on the raw video using tools such as optical character recognition (OCR) and automatic speech recognition (ASR) to extract textual signals. Unless otherwise stated, we follow the retrieval specifications described in each model's corresponding paper or implementation.

Memory-based Video LLMs Memory-based video LLMs construct explicit memories from the video stream. For EgoRAG [41] and Ego-R1 [30], which build hierarchical textual memories, we use the same temporal granularity applied when constructing WorldMM's memory. For models that perform iterative reasoning, including Ego-R1 [30] and M3-Agent [20], we evaluate the checkpoints released by authors and set the maximum number of reasoning iterations to 5 to ensure consistent evaluation across all systems. All other implementation details follow the official specifications provided by the respective authors.

## B.2. WorldMM

To construct multi-scale episodic memory, video captioning is performed at each temporal unit by passing sampled video frames along with transcripts generated using Distil-Whisper large-v3.5 $[8]$ . Moreover, we tailor the temporal resolutions to each dataset's duration. For EgoLifeQA and Ego-R1 Bench, which contain week-long videos, we use four broad timescales: 30 seconds, 3 minutes, 10 minutes, and 1 hour. For HippoVlog, LVBench, and Video-MME, which contain shorter recordings averaging about an hour, we adopt shorter timescales of 10 seconds, 30 seconds, 3 minutes, and 10 minutes to better match their temporal structure. For semantic memory, triplets with a similarity score above 0.6 are consolidated using an LLM, and the top 10 triplets are retrieved at query time. The retrieval agent is limited to a maximum of five iterations, consistent with the baseline evaluation setting.

## B.3. Prompts

To construct and retrieve memory, and to generate the final response of WorldMM, we employ carefully optimized prompts for use with an LLM. In particular, we use prompts for video captioning (Fig. 9), episodic triple extraction (Figs. 10 and 11) and multi-scale memory construction (Fig. 12), adapted from Yang et al. [41]. Furthermore, we utilize prompts for multi-scale memory retrieval (Fig. 13), semantic triple extraction (Fig. 14), semantic consolidation (Fig. 15), iterative reasoning by the retrieval agent (Fig. 16), and final response generation (Fig. 17).

## C. Additional Description on Experiments

In this section, we provide additional description of the settings used in our ablation experiments.

## C.1. Dynamic Temporal Scope Retrieval (Sec. 4.4)

To evaluate performance on dynamic temporal reasoning with WorldMM, we employ several approaches, including temporal grounding model, embedding-based retrieval models, hierarchical retrieval models, and keyframe selection method. For each method, we measure tIoU using either the returned timestamps or the timestamps of the selected content. For the temporal grounding model, we use Time-R1 [35], with a slightly modified prompt that enables it to return both the evidence timestamps and the corresponding grounded responses. We sample videos at 0.5 fps and provide up to 768 frames. For embedding-based and hierarchical retrieval models, we follow the configurations described in Sec. B.1. Additionally, we include Qwen3 Emb., which applies the Qwen3-Embedding-4B [46] text encoder for caption retrieval, and InternVideo2, which encodes each segment using InternVideo2 [34] as an video encoder with uniform 16 frame averaging to enable segment-level retrieval. Both methods retrieve 30 second segments based on similarity search. For key frame selection, we apply AKS [29], which selects keyframes from the 0.5 fps sampled sequence. For tIoU evaluation, we interpret frames as representing their corresponding 30 second segments.

Table 7. Category-wise performance breakdown of WorldMM and baselines on EgoLifeQA, Ego-R1 Bench, HippoVlog, and LVBench.

<table><tr><td rowspan="2">Model</td><td colspan="6">EgoLifeQA</td><td colspan="6">Ego-R1 Bench</td><td colspan="5">HippoVlog</td><td colspan="4">LVBench</td></tr><tr><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Aud.</td><td>Vis.</td><td>A+V</td><td>Summ.</td><td>Avg.</td><td>Short</td><td>Med.</td><td>Long</td><td>Avg.</td></tr><tr><td colspan="22">Base Models</td></tr><tr><td>Qwen3-VL-8B [1]</td><td>35.2</td><td>30.2</td><td>39.3</td><td>46.4</td><td>46.0</td><td>38.6</td><td>31.8</td><td>41.5</td><td>38.5</td><td>42.1</td><td>44.7</td><td>35.7</td><td>73.6</td><td>74.0</td><td>69.2</td><td>80.8</td><td>74.4</td><td>48.8</td><td>44.4</td><td>53.4</td><td>48.3</td></tr><tr><td>Gemini 2.5 Pro [4]</td><td>43.2</td><td>40.5</td><td>41.0</td><td>55.2</td><td>52.4</td><td>46.4</td><td>43.9</td><td>56.1</td><td>53.9</td><td>47.4</td><td>47.4</td><td>46.7</td><td>69.2</td><td>75.2</td><td>63.6</td><td>80.0</td><td>72.0</td><td>57.1</td><td>52.2</td><td>65.2</td><td>57.0</td></tr><tr><td>GPT-5 [23]</td><td>47.2</td><td>42.1</td><td>47.5</td><td>53.6</td><td>55.6</td><td>48.6</td><td>41.8</td><td>58.5</td><td>53.9</td><td>52.6</td><td>50.0</td><td>46.3</td><td>73.6</td><td>75.6</td><td>69.2</td><td>84.4</td><td>75.7</td><td>59.1</td><td>59.1</td><td>69.1</td><td>60.4</td></tr><tr><td colspan="22">Long Video LLMs</td></tr><tr><td>VideoChat-Flash [18]</td><td>28.8</td><td>32.5</td><td>37.7</td><td>37.6</td><td>38.1</td><td>34.2</td><td>43.4</td><td>43.9</td><td>38.5</td><td>31.6</td><td>44.7</td><td>42.7</td><td>60.8</td><td>59.2</td><td>56.4</td><td>55.6</td><td>58.0</td><td>34.9</td><td>23.1</td><td>44.6</td><td>33.2</td></tr><tr><td>Time-R1 [35]</td><td>39.2</td><td>50.8</td><td>65.6</td><td>48.8</td><td>47.6</td><td>48.8</td><td>49.2</td><td>48.8</td><td>46.2</td><td>42.1</td><td>44.7</td><td>48.0</td><td>58.2</td><td>58.2</td><td>49.4</td><td>52.4</td><td>54.6</td><td>32.1</td><td>23.6</td><td>40.2</td><td>31.1</td></tr><tr><td>Video-RTS [36]</td><td>40.8</td><td>48.4</td><td>62.3</td><td>48.8</td><td>47.6</td><td>48.2</td><td>47.6</td><td>46.3</td><td>53.9</td><td>52.6</td><td>47.4</td><td>48.0</td><td>58.8</td><td>62.0</td><td>56.8</td><td>58.4</td><td>59.0</td><td>43.4</td><td>25.7</td><td>49.5</td><td>39.8</td></tr><tr><td colspan="22">RAG-based Video LLMs</td></tr><tr><td>LightRAG [10]</td><td>40.8</td><td>48.4</td><td>67.2</td><td>50.4</td><td>44.4</td><td>48.8</td><td>54.0</td><td>61.0</td><td>46.2</td><td>42.1</td><td>42.1</td><td>52.3</td><td>51.6</td><td>46.0</td><td>44.8</td><td>47.2</td><td>47.4</td><td>30.2</td><td>28.6</td><td>34.3</td><td>30.4</td></tr><tr><td>HippoRAG [11]</td><td>48.8</td><td>60.3</td><td>70.5</td><td>60.8</td><td>66.7</td><td>59.6</td><td>54.5</td><td>65.9</td><td>69.2</td><td>52.6</td><td>50.0</td><td>56.0</td><td>72.4</td><td>53.2</td><td>54.0</td><td>73.2</td><td>63.2</td><td>54.9</td><td>47.5</td><td>62.3</td><td>54.0</td></tr><tr><td>Video-RAG [21]</td><td>49.6</td><td>56.3</td><td>67.2</td><td>55.2</td><td>54.0</td><td>55.4</td><td>48.7</td><td>58.5</td><td>53.9</td><td>47.4</td><td>44.7</td><td>49.7</td><td>63.2</td><td>64.8</td><td>63.6</td><td>68.8</td><td>65.1</td><td>32.9</td><td>30.2</td><td>39.7</td><td>33.1</td></tr><tr><td colspan="22">Memory-based Video LLMs</td></tr><tr><td>EgoRAG [41]</td><td>40.0</td><td>56.3</td><td>62.3</td><td>54.4</td><td>52.4</td><td>52.0</td><td>46.6</td><td>56.1</td><td>46.2</td><td>47.4</td><td>55.3</td><td>49.0</td><td>64.8</td><td>53.2</td><td>47.6</td><td>64.4</td><td>57.5</td><td>32.4</td><td>32.0</td><td>31.9</td><td>32.2</td></tr><tr><td>Ego-R1 [30]</td><td>51.2</td><td>53.2</td><td>63.9</td><td>50.4</td><td>50.8</td><td>53.0</td><td>50.8</td><td>63.4</td><td>38.5</td><td>36.8</td><td>57.9</td><td>52.0</td><td>57.2</td><td>58.8</td><td>52.0</td><td>67.2</td><td>58.8</td><td>32.5</td><td>36.5</td><td>37.3</td><td>34.1</td></tr><tr><td>HippoMM [19]</td><td>45.6</td><td>53.2</td><td>70.5</td><td>55.2</td><td>58.7</td><td>54.6</td><td>51.9</td><td>56.1</td><td>46.2</td><td>52.6</td><td>57.9</td><td>53.0</td><td>68.8</td><td>77.6</td><td>59.2</td><td>82.0</td><td>71.9</td><td>40.7</td><td>33.3</td><td>35.8</td><td>38.2</td></tr><tr><td>M3-Agent [20]</td><td>44.4</td><td>54.8</td><td>62.3</td><td>56.8</td><td>54.0</td><td>53.5</td><td>52.4</td><td>58.5</td><td>38.5</td><td>42.1</td><td>52.6</td><td>52.0</td><td>68.4</td><td>72.4</td><td>50.8</td><td>70.4</td><td>65.5</td><td>53.0</td><td>40.7</td><td>48.5</td><td>49.3</td></tr><tr><td colspan="22">WorldMM (Ours)</td></tr><tr><td>WorldMM-8B</td><td>49.6</td><td>56.4</td><td>63.9</td><td>58.4</td><td>58.7</td><td>56.4</td><td>48.2</td><td>63.4</td><td>53.9</td><td>52.6</td><td>57.9</td><td>52.0</td><td>69.6</td><td>73.6</td><td>65.2</td><td>70.4</td><td>69.7</td><td>55.0</td><td>54.1</td><td>59.8</td><td>55.4</td></tr><tr><td>WorldMM-GPT</td><td>62.4</td><td>64.3</td><td>75.4</td><td>62.4</td><td>71.4</td><td>65.6</td><td>64.6</td><td>70.7</td><td>76.9</td><td>57.9</td><td>63.2</td><td>65.3</td><td>75.6</td><td>81.6</td><td>73.2</td><td>82.8</td><td>78.3</td><td>58.3</td><td>65.4</td><td>72.1</td><td>61.9</td></tr></table>

## C.2. Efficacy of Memory Modules (Sec. 4.7)

To assess the contribution of each component within WorldMM's multimodal memory system, we evaluate several ablated variants in Sec. 4.7. In this section, we detail each variant of WorldMM created by selectively disabling a specific component. For episodic memory variants, we first construct a fixed timescale variant by replacing hierarchical episodic memory with a single fixed timescale memory. Specifically, we use the episodic memory of the finest granularity timescale. We also experiment an embedding retrieval variant in which the model's graph-based episodic retrieval is replaced with an embedding-based similarity search using Qwen-Embedding-4B. To examine the effect of semantic consolidation, we use a w/o consolidation version that bypasses the consolidation procedure to update the memory and instead store the raw extracted triplets without any update to existing memory. Finally, for visual memory, we ablate components of dual-retrieval mechanism by evaluating systems that rely exclusively on either feature retrieval through natural-language keyword search or timestamp retrieval based purely on temporal indices.

## D. Detailed Experimental Results

In this section, we provide extended results and analyses of the experimental results.

Main results Tabs. 7 and 8 present the category-wise performance breakdown of WorldMM and baseline methods. Beyond overall benchmark averages, WorldMM consistently outperforms existing approaches across most categories. Notably, the gains are particularly pronounced in categories that rely on visual information. For instance, in the EntityRecall category of EgoLifeQA, where visual cues can help answering, WorldMM exceeds the previous best method, Ego-R1, by a substantial 11.2%. Similarly, on HippoVlog, our model achieves a 4% improvement in the Aud. and A+V categories, both of which require visual reasoning. These margins are greater than those observed in categories that do not explicitly depend on visual content, highlighting the strong advantage of our multimodal multi-memory architecture.

Table 8. Category-wise performance breakdown of WorldMM and baselines on Video-MME (L).

<table><tr><td>Model</td><td>ARES</td><td>AREC</td><td>ATTR</td><td>CNT</td><td>ISYN</td><td>OCR</td><td>ORES</td><td>OREC</td><td>SPER</td><td>SRES</td><td>TPER</td><td>TRES</td><td>Avg.</td></tr><tr><td colspan="14">Base Models</td></tr><tr><td>Qwen3-VL-8B [1]</td><td>62.2</td><td>54.0</td><td>51.9</td><td>43.8</td><td>68.1</td><td>42.9</td><td>62.9</td><td>57.4</td><td>33.3</td><td>45.5</td><td>33.3</td><td>67.0</td><td>61.0</td></tr><tr><td>Gemini 2.5 Pro [4]</td><td>56.9</td><td>47.6</td><td>66.7</td><td>41.7</td><td>71.8</td><td>57.1</td><td>53.3</td><td>40.7</td><td>0.0</td><td>72.7</td><td>66.7</td><td>48.4</td><td>55.7</td></tr><tr><td>GPT-5 [23]</td><td>71.1</td><td>69.8</td><td>70.4</td><td>47.9</td><td>88.3</td><td>57.1</td><td>75.8</td><td>74.1</td><td>33.3</td><td>72.7</td><td>50.0</td><td>75.8</td><td>74.3</td></tr><tr><td colspan="14">Long Video LLMs</td></tr><tr><td>VideoChat-Flash [18]</td><td>35.0</td><td>42.9</td><td>37.0</td><td>31.3</td><td>34.4</td><td>42.9</td><td>60.0</td><td>46.3</td><td>33.3</td><td>54.5</td><td>33.3</td><td>46.2</td><td>44.1</td></tr><tr><td>Time-R1 [35]</td><td>20.6</td><td>28.6</td><td>25.9</td><td>35.4</td><td>31.9</td><td>35.7</td><td>53.3</td><td>48.2</td><td>33.3</td><td>36.4</td><td>50.0</td><td>44.0</td><td>37.6</td></tr><tr><td>Video-RTS [36]</td><td>43.3</td><td>52.4</td><td>40.7</td><td>39.6</td><td>33.7</td><td>42.9</td><td>60.8</td><td>53.7</td><td>33.3</td><td>45.5</td><td>50.0</td><td>49.5</td><td>47.9</td></tr><tr><td colspan="14">RAG-based Video LLMs</td></tr><tr><td>LightRAG [10]</td><td>41.7</td><td>30.2</td><td>40.7</td><td>35.4</td><td>54.0</td><td>50.0</td><td>46.7</td><td>61.1</td><td>33.3</td><td>45.5</td><td>50.0</td><td>52.8</td><td>46.6</td></tr><tr><td>HippoRAG [11]</td><td>45.6</td><td>47.6</td><td>40.7</td><td>37.5</td><td>52.2</td><td>42.9</td><td>52.9</td><td>64.8</td><td>66.7</td><td>54.5</td><td>50.0</td><td>70.3</td><td>52.1</td></tr><tr><td>Video-RAG [21]</td><td>51.7</td><td>47.6</td><td>37.0</td><td>39.6</td><td>49.7</td><td>57.1</td><td>62.1</td><td>68.5</td><td>66.7</td><td>45.5</td><td>50.0</td><td>68.1</td><td>55.4</td></tr><tr><td colspan="14">Memory-based Video LLMs</td></tr><tr><td>EgoRAG [41]</td><td>31.1</td><td>55.6</td><td>33.3</td><td>22.9</td><td>41.1</td><td>28.6</td><td>44.6</td><td>48.2</td><td>33.3</td><td>54.5</td><td>66.7</td><td>48.4</td><td>41.1</td></tr><tr><td>Ego-R1 [30]</td><td>37.2</td><td>52.4</td><td>40.7</td><td>35.4</td><td>38.0</td><td>35.7</td><td>42.1</td><td>51.9</td><td>66.7</td><td>63.6</td><td>50.0</td><td>52.8</td><td>42.7</td></tr><tr><td>HippoMM [19]</td><td>41.1</td><td>42.9</td><td>55.6</td><td>35.4</td><td>38.7</td><td>35.7</td><td>37.9</td><td>53.7</td><td>33.3</td><td>54.5</td><td>50.0</td><td>47.3</td><td>41.6</td></tr><tr><td>M3-Agent [20]</td><td>52.2</td><td>57.1</td><td>59.3</td><td>45.8</td><td>51.5</td><td>42.9</td><td>54.6</td><td>64.8</td><td>33.3</td><td>45.5</td><td>50.0</td><td>71.4</td><td>55.3</td></tr><tr><td colspan="14">WorldMM (Ours)</td></tr><tr><td>WorldMM-8B</td><td>65.0</td><td>66.7</td><td>59.3</td><td>41.7</td><td>72.4</td><td>42.9</td><td>67.5</td><td>72.2</td><td>33.3</td><td>54.5</td><td>66.7</td><td>69.2</td><td>66.0</td></tr><tr><td>WorldMM-GPT</td><td>81.1</td><td>73.0</td><td>70.4</td><td>54.2</td><td>85.3</td><td>42.9</td><td>75.0</td><td>77.8</td><td>33.3</td><td>72.7</td><td>66.7</td><td>79.1</td><td>76.6</td></tr></table>

![](images/8.jpg)  
Figure 8. Memory type utilization of WorldMM on four distinctive categories in HippoVlog.

Efficacy of multimodal memory Fig. 8 shows memory type utilization of our model on HippoVlog benchmark, where categories are grouped by their modality requirements. The Audio category requires reasoning over spoken content and therefore is expected to depend primarily on textual memory derived from caption transcripts, while the Visual category focuses on visual understanding and correspondingly is designed to rely more on visual memory. Our results clearly support these expectations, showing that the Audio category predominantly activates textual memory while the Visual category relies heavily on visual memory, indicating that each category effectively leverages the required memory. Moreover, the Summarization category, which requires long-term reasoning, utilizes semantic memory more than any other category, demonstrating the complementary roles and effectiveness of each memory module in handling different reasoning demands. Together with this distribution of memory usage and the demonstrated performance gains in Tab. 2, these underscore the effectiveness of our multimodal multi-memory framework.

Dynamic temporal scope retrieval Tabs. 9 and 10 detail the per-category tIoU and accuracy results for WorldMM and baseline methods. While WorldMM significantly outperforms existing baselines on average, the results on LVBench particularly highlight the effectiveness of our dynamic episodic memory. In LVBench's Long category, where answering requires reasoning over more than five minutes of video, WorldMM outperforms the baselines by a notably larger margin than in categories that require shorter timescale, underscoring its ability to flexibly retrieve and integrate information over diverse temporal spans.

Table 9. Category-wise average tIoU (%) breakdown of WorldMM and dynamic temporal scope retrieval baselines.

<table><tr><td rowspan="2">Model</td><td colspan="6">EgoLifeQA</td><td colspan="6">Ego-R1 Bench</td><td colspan="4">LVBench</td></tr><tr><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Short</td><td>Med.</td><td>Long</td><td>Avg.</td></tr><tr><td>Time-R1 [35]</td><td>0.34</td><td>0.72</td><td>1.07</td><td>0.52</td><td>0.41</td><td>0.58</td><td>0.27</td><td>0.84</td><td>0.71</td><td>1.15</td><td>1.58</td><td>0.59</td><td>3.10</td><td>2.60</td><td>1.00</td><td>2.70</td></tr><tr><td>Qwen3 Emb. [46]</td><td>2.87</td><td>4.31</td><td>5.58</td><td>2.98</td><td>8.91</td><td>4.35</td><td>2.68</td><td>2.74</td><td>3.85</td><td>2.74</td><td>3.70</td><td>2.87</td><td>4.48</td><td>6.20</td><td>1.75</td><td>4.54</td></tr><tr><td>HippoRAG [11]</td><td>3.02</td><td>4.19</td><td>4.99</td><td>2.12</td><td>8.36</td><td>4.00</td><td>3.32</td><td>2.85</td><td>3.28</td><td>2.23</td><td>4.07</td><td>3.28</td><td>4.23</td><td>5.76</td><td>1.88</td><td>4.30</td></tr><tr><td>InternVideo2 [34]</td><td>2.09</td><td>4.42</td><td>6.04</td><td>2.00</td><td>3.88</td><td>3.36</td><td>2.71</td><td>2.55</td><td>3.09</td><td>1.85</td><td>2.32</td><td>2.60</td><td>3.66</td><td>4.71</td><td>0.87</td><td>3.55</td></tr><tr><td>EgoRAG [41]</td><td>3.20</td><td>3.38</td><td>4.62</td><td>3.10</td><td>4.82</td><td>3.60</td><td>2.40</td><td>3.07</td><td>4.08</td><td>2.19</td><td>3.78</td><td>2.73</td><td>4.10</td><td>3.38</td><td>0.91</td><td>3.50</td></tr><tr><td>Ego-R1 [30]</td><td>3.31</td><td>3.52</td><td>5.03</td><td>2.87</td><td>5.18</td><td>3.70</td><td>2.57</td><td>2.83</td><td>4.13</td><td>2.83</td><td>4.12</td><td>2.89</td><td>4.08</td><td>3.72</td><td>1.14</td><td>3.60</td></tr><tr><td>AKS [29]</td><td>2.42</td><td>2.77</td><td>3.08</td><td>2.93</td><td>2.67</td><td>2.75</td><td>2.03</td><td>2.48</td><td>2.99</td><td>2.58</td><td>3.04</td><td>2.30</td><td>3.81</td><td>4.11</td><td>1.10</td><td>3.52</td></tr><tr><td>WorldMM (Ours)</td><td>9.79</td><td>10.43</td><td>11.85</td><td>7.73</td><td>12.97</td><td>10.09</td><td>8.91</td><td>9.85</td><td>8.86</td><td>9.63</td><td>9.58</td><td>9.17</td><td>7.53</td><td>14.41</td><td>10.02</td><td>9.57</td></tr></table>

Table 10. Category-wise performance breakdown of WorldMM and dynamic temporal scope retrieval baselines.

<table><tr><td rowspan="2">Model</td><td colspan="6">EgoLifeQA</td><td colspan="6">Ego-R1 Bench</td><td colspan="4">LVBench</td></tr><tr><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Ent.</td><td>EvR.</td><td>Hab.</td><td>Rel.</td><td>Task</td><td>Avg.</td><td>Short</td><td>Med.</td><td>Long</td><td>Avg.</td></tr><tr><td>Time-R1 [35]</td><td>39.2</td><td>50.8</td><td>65.6</td><td>48.8</td><td>47.6</td><td>48.8</td><td>49.2</td><td>48.8</td><td>46.2</td><td>42.1</td><td>44.7</td><td>48.0</td><td>32.1</td><td>23.6</td><td>40.2</td><td>31.1</td></tr><tr><td>Qwen3 Emb. [46]</td><td>44.0</td><td>59.5</td><td>70.5</td><td>58.4</td><td>68.3</td><td>57.8</td><td>51.9</td><td>65.9</td><td>61.5</td><td>57.9</td><td>47.4</td><td>54.0</td><td>52.9</td><td>49.1</td><td>62.3</td><td>53.2</td></tr><tr><td>HippoRAG [11]</td><td>48.8</td><td>60.3</td><td>70.5</td><td>60.8</td><td>66.7</td><td>59.6</td><td>54.5</td><td>65.9</td><td>69.2</td><td>52.6</td><td>50.0</td><td>56.0</td><td>54.9</td><td>47.5</td><td>62.3</td><td>54.0</td></tr><tr><td>InternVideo2 [34]</td><td>40.8</td><td>54.0</td><td>60.7</td><td>51.2</td><td>52.4</td><td>50.6</td><td>50.3</td><td>56.1</td><td>46.2</td><td>47.4</td><td>52.6</td><td>51.0</td><td>47.4</td><td>37.3</td><td>53.4</td><td>45.7</td></tr><tr><td>EgoRAG [41]</td><td>40.0</td><td>56.3</td><td>62.3</td><td>54.4</td><td>52.4</td><td>52.0</td><td>46.6</td><td>56.1</td><td>46.2</td><td>47.4</td><td>55.3</td><td>49.0</td><td>32.4</td><td>32.0</td><td>31.9</td><td>32.2</td></tr><tr><td>Ego-R1 [30]</td><td>51.2</td><td>53.2</td><td>63.9</td><td>50.4</td><td>50.8</td><td>53.0</td><td>50.8</td><td>63.4</td><td>38.5</td><td>36.8</td><td>57.9</td><td>52.0</td><td>32.5</td><td>36.5</td><td>37.3</td><td>34.1</td></tr><tr><td>AKS [29]</td><td>41.6</td><td>51.6</td><td>63.9</td><td>51.2</td><td>52.4</td><td>50.6</td><td>51.3</td><td>63.4</td><td>46.2</td><td>36.8</td><td>50.0</td><td>51.7</td><td>43.3</td><td>33.9</td><td>39.2</td><td>40.4</td></tr><tr><td>WorldMM (Ours)</td><td>62.4</td><td>64.3</td><td>75.4</td><td>62.4</td><td>71.4</td><td>65.6</td><td>64.6</td><td>70.7</td><td>76.9</td><td>57.9</td><td>63.2</td><td>65.3</td><td>58.3</td><td>65.4</td><td>72.1</td><td>61.9</td></tr></table>

## E. Additional Experimental Results

We additionally present experimental results supporting the design of WorldMM, including ablation studies on backbone configurations (Sec. E.1) and the impact of temporal scales (Sec. E.2).

## E.1. Generalization to Different Backbones

To evaluate the flexibility and robustness of WorldMM across different backbone models, we conduct experiments with a diverse set of configurations. Specifically, in addition to the setup based on the GPT-5 model series and VLM2Vec-V2, we further incorporate Gemini 3 Flash [9] and Qwen3-VL-Embedding-2B [17]. As shown in Tab. 11, WorldMM demonstrates strong robustness to backbone selection, with the Gemini-based variant even outperforming others on EgoLifeQA. These results highlight that WorldMM generalizes well across different backbone architectures and can be seamlessly integrated with a wide range of state-of-the-art models without requiring architecture-specific modifications.

Table 11. Performance of WorldMM with various backbones.

<table><tr><td>Model</td><td>EgoLifeQA</td><td>LVBench</td><td>VideoMME (L)</td></tr><tr><td>WorldMM-Gemini + Qwen3-VL-Emb</td><td>67.4</td><td>61.5</td><td>74.9</td></tr><tr><td>WorldMM-Gemini + VLM2Vec-V2</td><td>68.2</td><td>61.7</td><td>75.8</td></tr><tr><td>WorldMM-GPT + Qwen3-VL-Emb</td><td>66.0</td><td>61.4</td><td>75.8</td></tr><tr><td>WorldMM-GPT + VLM2Vec-V2</td><td>65.6</td><td>61.9</td><td>76.6</td></tr></table>

## E.2. Impact of Temporal Scales

While multiscale episodic memory improves overall performance, we verify that these gains result from the multiscale architecture rather than specific temporal constraints. The temporal scales used in our experiments are chosen based on empirical statistics of real-world event durations. To assess the sensitivity of WorldMM to these specific values, we introduce perturbations to the temporal scales and report the performance on EgoLifeQA in Tab. 12. The results demonstrate that WorldMM maintains consistent performance across these variations, indicating that the improvements stem from the multiscale memory design itself, rather than a reliance on precisely calibrated temporal windows.

Table 12. Performance with different episodic timescales.

<table><tr><td>Temporal Scale</td><td>Acc</td></tr><tr><td>20s/2m/5m/50m</td><td>65.2</td></tr><tr><td>30s/3m/10m/1h</td><td>65.6</td></tr><tr><td>1m/5m/15m/1.5h</td><td>64.8</td></tr></table>

## F. Qualitative Results

In this section, we qualitatively analyze WorldMM's memory construction (Sec. F.1) and its multi-turn reasoning and refinement capabilities (Sec. F.2).

## F.1. Memory Construction

Tab. 13 presents an example of episodic triplet extraction. Given a caption generated from sampled frames of a segment along with its corresponding transcript, an LLM is prompted (using the prompt in Fig. 11) to extract episodic triplets. Semantic triplets are extracted using a different prompt (Fig. 14), designed to focus on long-term dependencies and capture more abstract relationships across the segments, as shown in Tab. 14. To better capture persistent knowledge across segments, we introduce semantic consolidation, which incrementally updates the semantic graph by integrating new triplets and resolving conflicts. Using embedding-based matching and an LLM, duplicated or conflicting triplets are removed, and new or revised ones are added, generating an evolving semantic memory, as shown in Tab. 15. For instance, the new triplet “[I, uses WeChat for, money transfers]” is merged with the existing triplet to consolidate redundant information, and conflicting triplets, such as “[Lucia, dislikes, overly sweet food]” versus “[Lucia, likes, sweet desserts]”, are removed to ensure consistency in the semantic memory.

## F.2. Multi-turn Refinement

WorldMM demonstrates the effectiveness of multi-turn reasoning by progressively refining its retrieval strategy to answer questions, as shown in Tab. 16. In this example, the first round retrieves episodic memory using a narrow keyword focused on the “discussion” of the air conditioning, but it provides insufficient detail about the activity. In the second round, the model expands to a more general keyword, “air conditioning”, which enables retrieval of every scene where the air conditioning is involved to obtain sufficient textual evidence. Moreover, in the third round, since the textual evidence fails to capture specific visual details of the scene, WorldMM refines its strategy to retrieve video frames corresponding to the relevant timestamp. Through this stepwise process, WorldMM effectively refines its search strategy with different keyword strategies and memory types to respond to the question.

## G. Limitation and Broader Impact

While WorldMM serves as an effective multimodal memory agent for long video reasoning, it still requires careful preprocessing, including video captioning, triplet extraction, and semantic consolidation. Yet, this limitation is not unique to our approach but a broader constraint shared by existing memory-based video LLMs. For example, M3-

Agent $[20]$ incurs even heavier preprocessing due to its reliance on entity recognition, and many other approaches operate with offline preprocessing. In contrast, WorldMM is designed for online operation. Memories are updated at fixed intervals (e.g., every 10 seconds), and the required preprocessing for each segment can be performed within these windows. Moreover, new information can be seamlessly integrated into the knowledge graph, and our consolidation mechanism efficiently refines the knowledge base without requiring the reconstruction of memory from scratch.

With strong long-term reasoning capabilities and support for real-time updates, WorldMM serves as a practical solution for streaming scenarios such as egocentric assistants and embodied agents. This foundation enables richer and more persistent assistance for everyday tasks and accessibility. However, the continuous accumulation of structured knowledge over periods of time raises serious privacy and security concerns. Real-world deployments must therefore enforce safeguard policies, including strict access controls, secure data handling, and privacy protections.

Table 13. Example of episodic triplet extraction.

<table><tr><td>Caption</td><td>I stand and walk to the other side of the dining table. Katrina asks, “Is this for tomorrow’s game?”“Yes—let’s think about what to do tomorrow,” I say. I raise my right hand as Katrina walks toward me. Lucia asks, “Using ancient poems? Or what else?” Katrina says, “I’m not good with ancient poems.” Tasha asks, “Then what else to use?” Katrina says, “I’ll be out in the first round. My room is already cleaned up.” “Okay,” I say. I turn toward the stairs, put down my phone, look back at the living room door, and walk into the second-floor living room. Lucia adds, “For example, not coming out.” Katrina says, “Let me check that place we’re going to.” Tasha asks, “I just want to ask which fields it has expanded into.” Lucia says, “Okay.”</td></tr><tr><td>Extracted Triplets</td><td>[I, stand at, dining table][I, walk to, other side of the dining table][Katrina, asks about, tomorrow][I, confirm, tomorrow][I, raise, right hand][Katrina, walks toward, I][Lucia, asks about, using ancient poems][Katrina, says, not good with ancient poems][Tasha, asks, what else to use][Katrina, says, I will be out in the first round][Katrina, has, room already cleaned up][I, turn toward, stairs][I, put down, phone][I, look back at, living room door][I, walk into, second-floor living room][Lucia, adds, not coming out as an example][Katrina, says, let me check that place we’re going to][Lucia, says, Okay]</td></tr></table>

Table 14. Example of semantic triplet extraction.

<table><tr><td>Caption</td><td>I got up, moved my phone, and checked it before turning it off. Alice expressed her feelings towards me, and I responded by checking my phone&#x27;s chat interface. Alice then questioned her appearance, and I turned off the phone, looking around at the snacks and utensils on the table. I stood up, grabbed a pack of snacks, and proceeded to my room to enjoy them. Alice asked about something being fancy, and I fetched my glasses, placing them on the table. ... I managed my phone, swiping through pages, and interacted with others as I went about my tasks. I observed Alice and Tasha, discussing what to feed a cat, and continued interacting with my phone. As the environment darkened, I engaged with the surroundings, noting the layout and structures. Finally, I moved towards a house with blue-green walls, managing my power bank and surveying the area.</td></tr><tr><td>Extracted Triplets</td><td>[I, assigns tasks to, Katrina][I, handles reimbursements for, Alice][I, uses WeChat for, money transfers][I, often eats, snacks][I, wears, glasses][Lucia, dislikes, overly sweet food][Alice, expresses romantic feelings toward, I][Katrina, helps with, expense tracking][I, requires PDFs for, reimbursement][Tasha, participates in, house demolition tasks][Lucia, participates in, house demolition tasks]</td></tr></table>

Table 15. Example of semantic consolidation.

<table><tr><td rowspan="5">Original Triplets</td><td>[I, uses WeChat to send money]</td><td></td></tr><tr><td>[I, wears, glasses]</td><td></td></tr><tr><td>[I, often eats, fruits]</td><td></td></tr><tr><td>[Lucia, likes, sweet desserts]</td><td></td></tr><tr><td>[Tasha, participates in, household projects]</td><td></td></tr><tr><td rowspan="11">New Triplets</td><td>[I, assigns tasks to, Katrina]</td><td></td></tr><tr><td>[I, handles reimbursements for, Alice]</td><td></td></tr><tr><td>[I, uses WeChat for, money transfers]</td><td></td></tr><tr><td>[I, often eats, snacks]</td><td></td></tr><tr><td>[I, wears, glasses]</td><td></td></tr><tr><td>[Lucia, dislikes, overly sweet food]</td><td>% conflicts with existing “likes sweet desserts”</td></tr><tr><td>[Alice, expresses romantic feelings toward, I]</td><td></td></tr><tr><td>[Katrina, helps with, expense tracking]</td><td></td></tr><tr><td>[I, requires PDFs for, reimbursement]</td><td></td></tr><tr><td>[Tasha, participates in, house demolition tasks]</td><td></td></tr><tr><td>[Lucia, participates in, house demolition tasks]</td><td></td></tr><tr><td rowspan="10">Consolidated Triplets</td><td>[I, assigns tasks to, Katrina]</td><td></td></tr><tr><td>[I, handles reimbursements for, Alice]</td><td></td></tr><tr><td>[I, uses, WeChat to send money]</td><td>% merged with “uses WeChat for money transfers”</td></tr><tr><td>[I, often eats, fruits and snacks]</td><td>% merged and generalized “fruits” and “snacks”</td></tr><tr><td>[I, wears, glasses]</td><td>% merged with duplicate in new triples</td></tr><tr><td>[Alice, expresses romantic feelings toward, I]</td><td></td></tr><tr><td>[Katrina, helps with, expense tracking]</td><td></td></tr><tr><td>[I, requires PDFs for, reimbursement]</td><td></td></tr><tr><td>[Tasha, participates in, house demolition tasks]</td><td>% refined general triple “household projects”</td></tr><tr><td>[Lucia, participates in, house demolition tasks]</td><td></td></tr></table>

Table 16. Example of the multi-turn refinement of WorldMM.

<table><tr><td>Question</td><td>What were we doing last time we discussed the air conditioning temperature?(A) Eating hot pot (B) Shopping (C) Playing piano (D) Picking up a package</td></tr><tr><td>Answer</td><td>A</td></tr><tr><td>Round 1</td><td>Decision: Search // Memory: EpisodicSearch Query: discussing the air conditioning temperatureRetrieved:[DAY2 13:36:00-13:39:00]I joined my colleagues at the dining table and engaged in a discussion about the food while preparing to eat. ... During the meal, we discussed the air conditioner situation in the rooms.Tasha and Katrina talked about where the remotes were and who had access, with Shure mentioning that his room&#x27;s AC had been on continuously due to a borrowed remote from me. I listened to their conversation, ...[DAY2 17:48:00-17:51:00]I coordinated with Shure and Lucia to find a suitable spot for my power bank, initially placing it on a flower pot as Shure suggested, but realizing it was unstable. ... We discussed the room environment, including turning off the air conditioner that was blowing cold air. Shure clarified that the remote we had was for the TV, not the air conditioner, prompting me to inquire about the correct remote. ...</td></tr><tr><td>Round 2</td><td>Decision: Search // Memory: EpisodicSearch Query: air conditioningRetrieved:[DAY2 17:48:30-17:49:00]“Flip it and put it underneath,” I say. ... “Wow, this, this...” Lucia murmurs. “How do you turn off this air conditioner? It’s blowing so cold up here.” I adjust the power bank for a better position. Shure says, “Just tell it to turn off, it’ll turn off.” “Really? It’s voice-controlled?” Lucia asks. I secure the power bank and turn to Shure and Lucia. Shure adds, “No, this is the TV remote.” “Where is it?” I ask, and I chat with them.[DAY2 18:34:01-18:34:29]I watch Shure set the air conditioner to 26 degrees. “Save the Earth,” I say. “Everyone’s responsibility,” I laugh. I kneel, then sit on the sofa. Shure asks, “Seriously, you think it’s good to record this?” I look at my friends chatting and watch the movie. Shure says, “We’re still using the AC.” Shure says, “He really can’t hear a thing.” I watch Shure take a few steps. I laugh. Shure says, “Hahaha, it’s like we’re watching a silent movie.” I smile and keep watching the movie. “Whoa, this is classic,” I say. I stand up. “Come on, let’s have a drink,” I say.[DAY2 18:33:00-18:33:30]I walk in front of the fill light, pass behind Choiszt, and move toward the curtain. ... “The popularity is always high,” I say. Shure: “Ha.” Choiszt: “Turn it on.” “Turn on the air conditioner?” I ask. Lucia: “I’ll just, I suggest I drink water directly from a bowl.” Lucia: “So later I’ll eat with this bowl.”</td></tr><tr><td>Round 3</td><td>Decision: Search // Memory: VisualSearch Query: DAY2 18:34:01-18:34:29Retrieved:[IMAGE](Author Note: They are gathered around a table cooking and sharing a hot pot meal while watching a projection on the wall.)</td></tr><tr><td>Round 4</td><td>Decision: Answer</td></tr><tr><td>Response</td><td>A</td></tr></table>

![](images/9.jpg)  
Figure 9. Prompt for video caption generation.

![](images/10.jpg)  
Figure 10. Prompt for named entity recognition (NER). Recognized named entities are used to extract episodic triplets as shown in Fig. 11.

```txt
Your task is to construct an RDF (Resource Description Framework) graph from the given passages and named entity lists. Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph.

Pay attention to the following requirements:
• Each triple should contain at least one, but preferably two, of the named entities in the list for each passage.
• When resolving pronouns, if the pronoun refers to the first-person (e.g., I, me, my), keep it as “I” instead of replacing with terms like “speaker” or “narrator”. For other pronouns, clearly resolve them to their specific names to maintain clarity.

Convert the paragraph into a JSON dict, it has a named entity list and a triple list.

Example:

Radio City is India’s first private FM radio station and was started on 3 July 2001. It plays Hindi, English and regional songs. Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features.

{ “named_entities”:
    [“Radio City”, “India”, “3 July 2001”, “Hindi”, “English”, “May 2008”, “PlanetRadiocity.com”]
}

{ “triples”: [
    [“Radio City”, “located in”, “India”],
    [“Radio City”, “is”, “private FM radio station”],
    [“Radio City”, “started on”, “3 July 2001”],
    [“Radio City”, “plays songs in”, “Hindi”],
    [“Radio City”, “plays songs in”, “English”],
    [“Radio City”, “forayed into”, “New Media”],
    [“Radio City”, “launched”, “PlanetRadiocity.com”],
    [“PlanetRadiocity.com”, “launched in”, “May 2008”],
    [“PlanetRadiocity.com”, “is”, “music portal”],
    [“PlanetRadiocity.com”, “offers”, “news”],
    [“PlanetRadiocity.com”, “offers”, “videos”],
    [“PlanetRadiocity.com”, “offers”, “songs”]
]}
```  
Figure 11. Prompt for episodic triplet extraction.

![](images/11.jpg)  
Figure 12. Prompt for episodic memory construction to generate coarser-level caption.

![](images/12.jpg)  
Figure 13. Prompt for episodic memory retrieval to select from multiple timescales.

```txt
You are tasked with extracting semantic knowledge from episodic triples. Your goal is to infer generalizable information that extends beyond the specific episode. Focus on capturing valid semantic triples that can guide reasoning about behavior, relationships, or preferences.

# What to Extract
1. Relationships: social bonds or roles between entities that persist over time (e.g., “Alice is a friend with Bob”, “Jason is a teacher of Alice”).
2. Attributes & Preferences: tendencies, likes/dislikes, personality-like traits, or behavioral habits (e.g., “Alice prefers not having dessert”, “Bob enjoys music”).
3. Habits & Capabilities: actions or patterns that suggest what an entity often does, can do, or tends to do (e.g., “Alice often helps friends”, “Jason can give advice”).
4. Conceptual Knowledge: directly useful facts that support reasoning, but avoid overly broad taxonomic statements (e.g., “Alice’s office is near Cafe X”, “Bob’s gym is closed on Sundays”).

# What to Avoid
- One-off events or transient states (e.g., “ate pizza yesterday”, “was late once”) unless explicitly declared as a preference/role
- Broad taxonomy or trivia unrelated to behavior (e.g., “a laptop is electronics”, “Paris is in France”)
- Speculative or mind-reading inferences without textual support (e.g., motives, beliefs not evidenced)

# Important Notes
- Prefer to base semantic triples on multiple supporting episodes.
- BUT if a single episode clearly reflects a role, preference, habit, or capability, it is valid to include it.
- Each semantic triple MUST have at least one supporting episodic triple.
- Reduce duplication. If multiple episodic triples support the same or very similar semantic knowledge, merge them into one semantic triple rather than repeating.
- The ‘episodic_evidence[i]’ list must always point to the indices that support ‘semantic_triples[i]’.
- Aim for broad coverage: extract as many valid semantic triples as reasonably supported by the input.

# Output Format
- Return ONLY a JSON object with the following two keys:
  - ‘semantic_triples’ (List[List[str]]): Each item is a triple [subject, predicate, object].
  - ‘episodic_evidence’ (List[List[int]]): Each item is a list of 0-based indices pointing to the input episodic triples that support the corresponding semantic triple at the same position.
- The two lists MUST have the same length and aligned order.
- If no semantic knowledge is inferable, return: {“semantic_triples”: [], “episodic_evidence”: []}

Example:

Episodic triples:
0. [“Alice”, “talks to”, “Bob”],
1. [“Alice”, “laughs with”, “Bob”],
2. [“Alice”, “doesn’t eat cake”, “at restaurant”],
3. [“Alice”, “shares personal stories with”, “Bob”],
4. [“Alice”, “brings coffee to”, “Bob”],
5. [“Jason”, “talks to”, “Alice”],
6. [“Alice”, “declines dessert”, “at friend’s house”]

Output:
{
    “semantic_triples”: [
    [“Alice”, “is a friend with”, “Bob”],
    [“Alice”, “prefers”, “not having dessert”]
    ],
    “episodic_evidence”: [
    [0, 1, 3],
    [2, 6]
    ]
}
```  
Figure 14. Prompt for semantic triplet extraction.

```txt
You are tasked with consolidating semantic knowledge by processing a new semantic triple against relevant existing knowledge from previous timestamps.

Your job is to make two decisions:
1. Which existing triples to remove/pop — those that should be merged with the new triple or conflict with it
2. How to update the new triple — to capture merged information or resolve conflicts

# Consolidation Rules
1. Merge Similar Information: If existing triples express very similar information to the new triple, remove them and update the new triple to contain the most complete/accurate form.
2. Resolve Conflicts: If the new triple conflicts with existing ones, decide which is more accurate/recent and remove outdated ones.
3. Update with Context: Use information from existing triples to make the new triple more specific or more accurate.
4. Preserve Unique Information: Only remove existing triples when they are redundant or conflicting.

# Output Format
Return ONLY a JSON object with the following two keys:
- 'updated_triple' (List[str]): The new triple, possibly updated [subject, predicate, object].
- 'triples_to_remove' (List[int]): Indices of existing triples to remove (empty list if none).

Example:

New triple: ["Alice", "enjoys", "coffee"]

Existing triples:
0. ["Alice", "likes", "beverages"]
1. ["Alice", "favors", "to have coffee after dinner"]
2. ["Alice", "prefers", "hot drinks"]
3. ["Alice", "likes to drink", "coffee"]

Output:
{
    "updated_triple": ["Alice", "likes", "coffee"],
    "triples_to_remove": [1, 3]
}
```  
Figure 15. Prompt for semantic memory consolidation.

![](images/13.jpg)  
Figure 16. Prompt for retrieval agent to decide retrieval strategy.

![](images/14.jpg)  
Figure 17. Prompt for response agent to generate response based on retrieved results.