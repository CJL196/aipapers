# OASIS：面向流式视频推理的按需分层事件记忆

梁志嘉 $^{1*}$ 李嘉明 $^{1*}$ 陈伟凯 $^{\dagger}$ 张彦浩 $^{2}$ 卢浩然 $^{2}$ 李冠斌 $^{1,3,4\dagger}$ $^{1}$ 中山大学 $^{2}$ OPPO人工智能中心 $^{3}$ 深圳Loop区域研究所 $^{4}$ 广东省大数据分析与处理重点实验室 liangzhj56@mail2.sysu.edu.cn, liguanbin@mail.sysu.edu.cn

![](images/1.jpg)

![](images/2.jpg)  
Figure 1. (a) Comparison of the OASIS framework with conventional streaming video understanding methods. Full Context Method: Blindly stacks all historical frames into the MLLM, leading to high cost and attention collapse. Naive RAG Method: Uses a fixed-policy (e.g., top-k) retrieval that is not task-adaptive. The rigid memory access policy retrieve and stack evidence into a single context window alongside the present-moment frames all the time, inevitably contaminates the reasoning process. OASIS: The model first performs a Coarse Reasoning using a Short Context. If insufficient, it initiates a Fine Reasoning phase, infers what additional evidence would make the answer decidable, and uses this semantic hypothesis to route a precise jump into the hierarchical event memory. (b) On the query “Were there any teddy bear dolls in the classroom?”, Naive RAG embeds the raw query and broadly matches “in classroom”, retrieving semantically irrelevant memories. OASIS infer what evidence is needed to solve the problem based on memory, yielding a precise answer.

## 摘要

流式视频推理要求模型在历史无限增长而有效证据稀缺的环境中运行。在此类场景下，相关信号犹如绿洲——微小、关键且极易淹没于冗余的荒漠之中。扩大记忆容量只会加剧荒漠化，而激进压缩则会导致绿洲干涸。真正的难点在于确定“看哪里”，而非“记多少”。为此，我们提出 OASIS，一种用于流式视频推理的新型框架，通过结构化按需检索机制应对这一挑战。该框架将流式历史记录组织为分层事件结构，并将推理过程视为受控的精化过程：首先进行短上下文推理，仅在出现不确定性时才执行基于语义对齐的检索。由于检索由高层意图驱动而非嵌入相似度，所获取的记忆内容显著更准确且噪声更低。此外，该机制具备即插即用特性，无需训练，可无缝适配各类流式多模态大语言模型（MLLM）主干网络。在多个基准数据集和不同主干网络上的实验表明，OASIS 在保持有限词元成本和低请求延迟的同时，显著提升了长时程准确性与组合推理能力。代码已开源：https://github.com/Solus-sano/OASIS

## 1. 引言

流式视频推理植根于时间智能的原生范式——世界并非以打乱的片段呈现，而是作为单一连续的流。自动驾驶、安防操作员、AR眼镜和具身智能体：它们都需要对持续展开的世界进行解读，且无法回退浏览。这一范式极具挑战性，因为时间上下文无限增长，而每个查询所需的信息却极其稀疏。一方面，天真地保留所有过去帧会导致注意力被淹没在噪声的海洋中；另一方面，永久压缩这些帧可能会抹去微妙但关键的证据。单纯扩大词元预算或提高压缩率只是将失败发生的位置转移，并未解决核心难题：长流式视频大多冗余，但每个查询通常依赖于过去某些微小且高度局部化的区域。与机器不同，人类并不试图保留过往感知的全部。相反，我们让绝大部分感知退入潜在长期记忆，并专注于当前正在处理的即时世界切片。具体而言，我们首先在一个短工作窗口内进行操作，仅当不确定性增加时，才主动回忆特定的先前时刻——通常是时间线上包含决定性事实的一个小片段。换言之，人类并不背负整片沙漠；而是在当下需要时寻找绿洲。因此，流式视频推理中的关键操作并非存储、压缩或词元调度，而是按需识别长期经验中的正确区域。这一观察结果催生了一种不同的计算原语。流式视频推理的核心能力不在于存储更多历史，而在于精准定位其中的决定性区域。因此，合适的范式是按需且分层的事件级检索，其中短期上下文作为操作基础，而长期历史仅在当下信息不足以确定答案时才被访问。从这一视角来看，流式视频推理最好被理解为一种时间路由问题——即识别能够解决查询的唯一先前事件。我们通过提出 OASIS（On-Demand Architected Semantic Indexed Slices，按需构建语义索引切片）来具体实现这一原则——这是一种使“寻 oasis”显式化的分层事件记忆机制。OASIS 维护三个互补的时间表示层级：(i) 捕捉近期现状的高保真短窗口，(ii) 保留近期但非即时结构的中等分辨率缓冲区，以及 (iii) 总结长期历史的multi-resolution 事件层级。随着流的展开，该层级通过分割和结构合并在线更新，从而生成一个紧凑且具有语义可导航性的过去记忆。

关键在于，OASIS 的执行推理分为两个阶段，如图 1(a) 所示。系统从短工作上下文开始，即粗粒度推理阶段，在此阶段仅使用即时可访问的近期窗口和长期摘要进行回答。如图 2 所示，这保持了焦点，限制了注意力噪声，并确保了当前状态的保真度。当短上下文无法提供足够信号时，OASIS 进入细粒度推理阶段。它并非整体扩大窗口，而是推断哪些额外证据能使答案具有可判定性，并利用这一语义假设引导精确跳转至分层事件记忆库。因此，检索到的证据并非通过暴力相似性搜索获得，而是通过针对最相关历史区域的语义引导推理获得。如图 1(b) 所示，与通常检索视觉相似但语义无关的记忆并导致错误答案的朴素基于 RAG 的检索不同，OASIS 利用微妙却关键的线索来检索正确的事件，从而在冗长杂乱的视频流中实现准确推理。这种严谨的优化消除了流式视频模型的两种主要失败模式：由无界窗口引起的注意力崩溃，以及由基于相似性的检索导致的语义错位。此外，我们的方案即插即用且无需训练。OASIS 不改变底层多模态大模型 (MLLM)，也不需要任何额外的训练：它作为结构化的记忆策略置于顶层，可以直接与不同的流式 MLLM 主干网络配合使用。我们的实证结果表明，OASIS 持续提高了长视域下的正确率，提升了组合查询的推理准确率，同时大幅降低了活跃窗口预算。这些结果验证了结构化访问是扩展时间能力的关键决定因素。总之，我们的贡献有三方面：
- 我们将流式视频推理重新构建为一种时间路由任务——核心难点不在于容量，而在于在浩瀚的历史中定位正确的区域。
- 我们提出了 OASIS，它通过分层事件记忆和两阶段优化协议实现了这一观点，达成了语义引导、按需检索的效果。
- 我们在多个 MLLM 主干网络上对 OASIS 进行了实证验证，表明其在无需训练的情况下，仍能取得显著的长视域增益、受限的 Token 成本和较低的请求延迟。

## 2. 相关工作

## 2.1. 长视频理解

大型语言模型（LLM）的兴起已在多个领域引发了范式转变 $[12, 14, 33, 47]$ 。在视频理解方面，多模态大语言模型（MLLMs） $[7, 11, 13, 19, 34, 39, 48, 49]$ 取得了显著进展，但由于视觉词元数量庞大，长视频的理解仍然具有挑战性。现有方法通常采用稀疏帧采样或时间池化 $[2, 5, 6, 11, 21, 22, 35, 37, 45, 46, 55]$ 以适应有限的上下文窗口。尽管这些策略在全局摘要任务中有效，但往往会丢弃下游推理所需的关键细粒度时间证据。最近的研究转而探索针对查询的全视频自适应检索。VideoTree $[36]$ 将视频组织为从粗到细的树结构，以优先将计算资源分配给与查询相关的区域。VideoMind $[20]$ 进一步结合智能体规划与时间定位技术，在预录制视频中定位相关片段。然而，这两种方法均假设视频是固定且完全可观测的，当视频流增长时需要重新处理。相比之下，OASIS 维护一个在线的、有界的事件森林（Event Forest），支持在连续流式传输场景下跨查询复用，而无需重建搜索结构。

![](images/3.jpg)  
Figure 2. A critical failure case of prior methods under real-time querying. When asked, “What color are the cars directly in front now?”, the baseline model (top) processes an excessively large context, but its attention is distracted by a previously salient event (the “other car”), causing the relevant signal to be drowned in noise and yielding an incorrect answer. In contrast, OASIS (bottom) adopts an Adaptive Short Context that constrains attention to the most relevant Short Window/Memory, enabling stable grounding and correct prediction.

## 2.2. 流式视频理解

流式视频理解需要具备实时响应能力和在线交互性。早期方法 $[4, 15, 42, 43, 57]$ 试图通过堆叠或压缩来容纳所有历史数据，然而不断增长的词元预算迫使它们进行高度概括，从而导致细粒度细节的不可逆丢失。替代方法 $[26, 41, 50, 51, 58]$ 采用具有层次结构的外部记忆机制，但其僵化的检索与堆叠策略必然将检索到的线索与当前帧连接起来，导致异构时间信息纠缠，并在推理过程中引发注意力崩溃。

## 2.3. 检索增强生成

检索增强生成（RAG）通过检索外部知识并将其作为条件上下文供给大语言模型（LLM），从而丰富其响应内容 [8, 10, 21, 23, 29, 40]。然而，标准 RAG 关键性地假设用户的原始查询已经是有效的检索查询——这一假设在复杂的多步交互场景中往往不成立。为缓解这一问题，迭代式 RAG $[30]$ 使模型能够提出初始假设，然后反复检索新证据以 refine 答案，直至达到自洽状态。受迭代式和智能体检索范式的启发，OASIS 通过在线维护的分层记忆，实现了面向流式视频推理的意图驱动检索。

## 3. 方法

本文提出了 OASIS，这是一种免训练的代理系统，能够处理流式视频并回答视频中任意时刻提出的交错问题。具体而言，我们引入了一种分层动态记忆机制，将视频流总结为紧凑且具有语义可导航性的过去信息表示。该记忆模块包含高保真短窗口、中等分辨率缓冲区、多分辨率事件层级以及问答摘要，以捕捉不同粒度的记忆内容。基于该记忆结构，OASIS 提出了一种两阶段推理策略：首先对最近窗口和总结性记忆进行粗粒度推理，随后通过细粒度推理过程在多分辨率事件层级中检索证据。OASIS 的整体框架如图 3 所示。

## 3.1. 分层事件记忆

为解决多模态大语言模型（MLLM）中的注意力坍塌问题并实现高效的长期记忆管理，OASIS 采用了一种分层事件记忆结构，包括高保真短窗口、中等分辨率缓冲区和多分辨率事件层级，以捕捉视频帧中的信息。 **短窗口**。给定由 $n$ 个视频帧组成的视频 $V = \{X_{t}\}_{t=1}^{n}$（记为 $X_{t}$），以及在第 $t_{i}$ 帧提出的第 $i$ 个问题，我们引入一个高保真短窗口来管理流式视频中的当前帧。该短窗口在第 $t_{i}$ 帧保留当前帧 $W_{s} = \{X_{t}\}_{t=t_{i}-\tau_{s}}^{t_{i}}$，其帧率为 $r_{s}$，其中 $\tau_{s}$ 是一个较小的数值，表示当前帧的时间间隔。短窗口保留了用于准确进行当下推理所需的细粒度视觉和时序细节。

![](images/4.jpg)  
Figure 3. (a) An overview of OASIS's multi-resolution event hierarchy and the two-phase reasoning policy that executes adaptive temporal routing. (b) The dynamic merging strategy used for the online and bounded maintenance of the event forest.

中等分辨率缓冲区。此外，OASIS 引入了一个中等分辨率缓冲区，以保留近期但非即时的结构信息。该缓冲区保留来自 $W_{m} = \{X_{t}\}_{t=t_{i}-\tau_{m}}^{t_{i}}$ 的帧，其帧率为较低的 $r_{m}$（$r_{m} < r_{s}$），其中 $\tau_{m}$ 表示中等分辨率帧的时间间隔。与短窗口不同，中等分辨率缓冲区利用当前帧之前更宽范围帧的信息，从而扩大了多模态大语言模型（MLLM）的感知视野。 多分辨率事件层级。采用短期窗口和中等分辨率缓冲区使得 MLLM 能够维持对近期事件的上下文记忆。然而，对于流式视频而言，这种朴素的信息累积方式是不可持续的。随着视频的播放，所需内存呈线性增长，迅速超出当前 MLLM 上下文窗口的限制，导致严重的可扩展性瓶颈。为克服这一问题，我们引入了一种多分辨率事件层级，组织为“事件森林”（Event Forest），用于总结和结构化事件，以维护紧凑且全面的记忆历史。事件森林 $\mathbf{F}$ 由一系列事件节点组成，这些节点通过对视频流按顺序、不重叠的时间窗口进行处理而动态填充。具体而言，对于每 incoming 的包含 $t_{m}$ 帧的窗口，我们均匀采样 $n_{f}$ 个关键帧，并将其内容抽象为一个新的事件节点，随即添加到森林中。这确保了我们的表示形式与实时流保持同步。初始时，第 $j$ 个节点 $R_{j}$ 通过以下方式构建：

$$
\mathbf {R} _ {j} = \big ([ t _ {s} ^ {(j)}, t _ {e} ^ {(j)} ], \mathbf {F} _ {j}, s _ {j}, \mathbf {e} _ {j}, d _ {j} \big).\tag{1}
$$

此处 $[t_{s}^{(j)}, t_{e}^{(j)}]$ 表示从节点 $R_{j}$ 中抽象出的视频时间区间。需注意，初始状态下 $t_{s}^{(j)} - t_{e}^{(j)} = t_{m}$。$F_{j}$ 是 $n_{f}$ 个关键帧组成的四维张量堆栈。$s_{j}$ 是由多模态大语言模型（MLLM）生成的文本摘要，用于描述当前窗口内的可观测事实。$\mathbf{e}_{j} = \mathbf{E}(s_{j})$ 是嵌入编码器 $\mathbf{E}$ 输出的该摘要的嵌入向量。$d_{j}$ 表示节点的层级。所有直接从视频流创建的节点均被初始化为层级为 0 的叶子节点，即 $d_{j} = 0$。我们将根节点集合记为 $R = \{R_{j}\}_{j=1}^{|\mathcal{R}|}$ 。 **节点合并**。根节点集合的无限增长会使 MLLM 的上下文检索在计算上不可行。为防止此问题，我们引入了一种具有有界复杂度的在线合并机制，以合并根节点集合中的节点。当根节点数量 $|R|$ 超过预设阈值 $n_{r}$ 时，该机制将被触发。我们采用一种感知层级的策略，贪婪地合并具有最高合并分数的时间相邻根节点对。对于满足 $t_{e}^{(j)} = t_{s}^{(k)}$ 的时间相邻根节点对 $(\mathbf{R}_{j}, \mathbf{R}_{k})$，其合并分数估计如下：

$$
\operatorname{score} \left(\mathbf {R} _ {j}, \mathbf {R} _ {k}\right) = \cos \left(\mathbf {e} _ {j}, \mathbf {e} _ {k}\right) - \lambda \left(d _ {j} + d _ {k}\right).\tag{2}
$$

该评分函数优雅地平衡了两个相互竞争的目标。余弦相似度函数 $\cos(\cdot)$ 促进了语义和时间上连贯事件的融合。$\lambda$ 是一个超参数，用于对合并具有高层级且 $d_{j}$ 和 $d_{k}$ 较大的节点进行惩罚。这避免了过度抽象，并保留了记忆的层级粒度。选定的配对 $(\mathbf{R}_j,\mathbf{R}_k)$ 随后被融合成一个新的父节点 $R_{l}$，其形式化为：

$$
\begin{array}{r l} & {\mathbf {R} _ {l} = \big ([ t _ {s} ^ {(l)}, t _ {e} ^ {(l)} ], \mathbf {F} _ {l}, \mathbf {s} _ {l}, \mathbf {e} _ {l}, d _ {l} \big),} \\ & {\qquad t _ {s} ^ {(l)} = t _ {s} ^ {(j)}, \quad t _ {e} ^ {(l)} = t _ {e} ^ {(k)},} \\ & {\qquad \mathbf {F} _ {l} = \mathrm{Uniform} (\mathbf {F} _ {j} \oplus \mathbf {F} _ {k})} \\ & {\qquad s _ {l} = \mathrm{Merge} \big (s _ {j}, s _ {k} \big),} \\ & {\qquad \mathbf {e} _ {l} = \mathbf {E} (s _ {l}),} \\ & {\qquad d _ {l} = \max \left(d _ {j}, d _ {k}\right) + 1.} \end{array}\tag{3}
$$

此处 $\oplus$ 表示拼接操作。Uniform( $\cdot$ ) 表示均匀帧采样操作。Merge( $\cdot$ ) 表示由大语言模型执行的摘要合并过程。随后，$R_{j}$ 和 $R_{k}$ 从根节点集合中移除，而新节点 $R_{l}$ 被添加至根节点集合。事件森林 F 中 $R_{l}$ 与 $(\mathbf{R}_{j}, \mathbf{R}_{k})$ 之间的父子关系也随之更新。该设计使得事件森林能够自适应地组织长视频流，并通过聚合根节点的摘要 $\{s_{j}\}_{j=1}^{|\mathcal{R}|}$ 生成有限规模的长视频摘要。问答摘要：我们还提出了一种问答（QA）摘要，以捕捉历史问答信息。对于在第 $t_{i}$ 帧提出的每个问题 $q_{i}$ 及其对应的答案 $a_{i}$，OASIS 利用大语言模型将问题和帧的内容聚合到当前的 QA 摘要中，

$$
s _ {\mathrm{qa}} \leftarrow \operatorname{LLM} \bigl (s _ {\mathrm{qa}}, (q _ {i}, a _ {i}) \bigr).\tag{4}
$$

问答摘要旨在为多模态大语言模型（MLLM）提供低成本的对话上下文，并确保多轮对话中的命名一致性。此外，我们还维护所有问答历史 $Q = \{q_j, a_j\}_{j=1}^i$。具体而言，我们通过 $\mathbf{e}_j^{\mathrm{q}} = \mathbf{E}(q_j \oplus a_j)$ 为每个问答对估计一个嵌入向量，用于后续的检索操作。

## 3.2. 两阶段推理

为实现记忆上下文中的显式“绿洲探寻”，OASIS 提出了一种两阶段推理策略，该策略分为两个阶段。首先，OASIS 对即时可用的记忆进行粗略推理，并判断信息是否足以回答问题。如果信息充足，OASIS 直接输出答案；否则，进入精细推理阶段，从多分辨率事件层次结构中检索长期证据以支持回答。

粗略推理。当提出一个问题 $q_{i}$ 时，OASIS 仅利用即时可用的记忆，通过多模态大语言模型（MLLM）生成模型响应。具体而言，给定即时可用记忆 $C_{coarse}$（包含短窗口 $W_{s}$ 中的所有帧、中等分辨率缓冲区 $W_{m}$、所有根节点 $\{s_{j}\}_{j=1}^{|\mathcal{R}|}$ 的摘要以及问答历史摘要 $s_{qa}$）以及提出的问题 $q_{i}$，MLLM 首先输出一个具有粗略推理过程的初步响应。该过程公式化如下，其中 $p_{sys}$ 为系统提示词。得益于我们的事件森林结构，$\{s_{i}\}_{i=1}^{|\mathcal{R}|}$ 的大小受到限制，从而避免了因长输入上下文导致的过高 Token 开销和注意力坍塌问题。随后，我们修改提示词以引导模型考虑两种情况。如果即时可用记忆（例如当前帧或通用知识）包含回答 $q_{i}$ 所需的所有事实，则提示模型直接生成最终答案。如果信息不足或问题涉及遥远过去的特定细节，则指示模型不要猜测。相反，它必须通过调用特定工具来发出需要更深层次记忆搜索的信号。这两种情况的区分是通过解析模型初始响应 $\hat{a}$ 中的特殊 Token 实现的。被 `<answer>...</answer>` 标签包裹的响应表示模型已自信地形成了直接答案，随即将其定稿。相比之下，包含 `<tool\_call>` Token 的响应表明模型识别出信息不足，从而触发精细推理阶段。这一设计迫使模型优先使用高分辨率、近期的信息，从根本上抑制了用旧证据回答当前问题的注意力错位现象。

$$
\text { Think }, \hat {a} _ {i} \leftarrow \operatorname{MLM} \bigl (p _ {\text { sys }}, \mathbf {C} _ {\text { coarse }}, q _ {i} \bigr),\tag{5}
$$

精细推理。精细推理通过规划、检索和回答的方式进行处理。OASIS 首先生成一个检索查询 $I_{i}$，该查询可直接从模型的初始响应 $\hat{a}_{i}$ 中派生。检索查询 $I_{i}$ 是一个面向任务的高级语义内部查询，相比原始问题 $q_{i}$，它能提供更精确的检索线索。（例如，对于问题 $q_{i}$ “刚才有人在那里吗？”以及客厅场景的视频帧，$I_{i}$ 被设定为“客厅里的人”）。随后，我们使用嵌入编码器 E 将 $I_{i}$ 编码为嵌入向量 $\mathbf{E}(I_{i})$。该嵌入向量用于估算检索得分，从而在多分辨率事件层级结构和问题解答（QA）历史中选择最相关的内容。针对多分辨率事件层级结构，我们从事件森林 F 中选出与 $I_{i}$ 相关的 $k_{f}$ 个节点。为了确保信息的多样性并避免检索具有直接血缘关系的节点（例如父节点及其子节点），我们采用了一种贪婪剪枝策略。我们迭代地选择相似度得分最高的节点 $\operatorname{argmax}_{j}\cos(\mathbf{E}(I_{i}),\mathbf{e}_{j})$，然后从其祖先和后代中移除候选池中的相关节点，以便进行后续选择。同时，针对 QA 历史 Q，我们与 $I_{i}$ 一起检索出检索得分最高的前 $k_{q}$ 个历史问答对，即 $\operatorname{TopK}_{j}\cos(\mathbf{E}(I_{i}),\mathbf{e}_{j}^{\mathrm{q}})$ 。检索内容 $C_{fine}$ 包括所选 $k_{f}$ 个节点的關鍵帧张量以及检索到的 $k_{q}$ 个 QA 对。获得检索内容后，我们更新多模态大语言模型（MLLM）的输入上下文，并生成最终答案 $a_{i}$ 。

$$
a _ {i} \leftarrow \operatorname{MLLM} \left(p _ {\text { sys }}, \mathbf {C} _ {\text { coarse }}, q _ {i}, \mathbf {C} _ {\text { fine }}\right).\tag{6}
$$

这种战略性检索是实现动态视频环境中准确且时间一致理解的关键。

## 4. 实验

## 4.1. 基准

为全面评估 OASIS 的能力，我们选取了三个流式视频基准：OVO-Bench [24]、Streaming-Bench [17] 和 StreamBench [41]。 OVO-Bench：该基准专注于对时间敏感的在线理解任务。我们重点关注实时理解（Real-time Understanding）与回溯追踪（Backward Tracing）两个场景。实时理解直接探测模型克服注意力坍塌并精确定位当前时刻的能力；回溯追踪则直接测试其长期记忆检索能力。 StreamingBench：该基准系统地评估了流式理解能力，涵盖实时视觉、多源输入及上下文理解等方面。它通过为每个视频提供5个问题来模拟连续的多次问答交互。我们遵循官方的全上下文（All Context）设置，即向模型提供完整的视频流。 StreamBench：我们另外在 StreamBench 上进行了评估，这是一个开放式基准；由于篇幅限制，详细的设置与结果见补充材料。

## 4.2. 实现细节

我们的实验基于 Qwen3-VL-8B [28]、Qwen2.5-VL-7B [1] 和 GLM-4.6V [9]。对于 OASIS 的分层记忆机制，我们将短窗口 $(\mathbf{W}_s)$ 的持续时间设置为 $\tau_s = 8\mathrm{s}$，帧率为 $r_s = 2$ fps；中分辨率缓冲区 $(\mathbf{W}_m)$ 的持续时间设置为 $\tau_m = 32\mathrm{s}$，帧率为 $r_m = 1$ fps。事件森林 $(\mathcal{F})$ 中的每个事件节点的关键帧预算为 $n_f = 16$，根集上限为 $n_r = 4$ 个节点，合并惩罚系数为 $\lambda = 0.1$。为了最大化效率，所有管理任务（摘要生成、合并、问答更新）及最终推理均使用同一个多模态大语言模型（MLLM）实例。我们采用 Qwen3-Embedding-0.6B [56] 作为嵌入编码器 E。在细粒度推理阶段，我们检索 $k_f = 2$ 个事件节点和 $k_q = 1$ 个问答对。所有实验均在单块 NVIDIA A800 80GB GPU 上完成。

## 4.3. 基线

为了提供全面的对比，我们将 OASIS 与两类最先进的（SOTA）模型进行基准测试。首先，我们与 SOTA 离线多模态大语言模型（Offline MLLMs）进行比较，以基于通用视觉推理能力确立性能上限。这包括顶级开源模型：LongVA [53]、LLaMA-VID [16]、LLaVA-Hound [54]、LLaVA-Video7B [55]、InternVL2 [5]、LLaVA-OneVision-7B [11]、VideooLLaMA2 [49]、MiniCPM-V 2.6 [44]、VILA-1.5 [18]、InternLM-XCP2.5 [52]、MovieChat [31]、FreeVA [38]、Qwen2.5-VL [1]、Qwen2-VL [34]，以及强大的闭源模型如 Gemini-1.5 Pro [32] 和 GPT-4o [25]。其次，我们还与 SOTA 在线多模态大语言模型（Online MLLMs）进行了直接对比。这包括 Flash-VStream [50]、VideoLLM-online [4]、Dispider [27] 和 StreamChat [41]。我们严格遵守在线协议来模拟在线推理：对于时间戳 $t_{i}$ 处的查询 $q_{i}$，模型仅能访问视频片段 $V_{t_{i}} = \{X_{t}\}_{t=1}^{t_{i}}$ 及先前的问答历史 $Q_{t_{i}}$。

## 4.4. 主要结果

OVO-Bench 上的结果。我们在表 1 中将 OASIS 与 OVO-Bench 上的现有基线模型进行了比较。在配备 OASIS 框架后，两个基础模型（Qwen2.5-VL-7B 和 Qwen3-VL-8B）在感知（Perception）和回溯（Backward）场景下均取得了提升。最引人注目的结果来自感知场景，该场景明确测试模型在不被历史干扰的情况下定位当前时刻的能力——这是对注意力坍缩困境的直接测试。借助 OASIS，Qwen3-VL-8B 实现了高达 +11.35 的提升。这一结果有力地证明，一个更优越的框架可以超越暴力的上下文处理：OASIS 的粗粒度推理阶段通过强制聚焦于高分辨率的短窗口，从根本上解决了注意力坍缩问题。同时，在回溯场景中，OASIS 带来了 +6.02 的提升，表明其带有计划驱动检索增强生成（RAG）的精粒度推理阶段有效地克服了不可逆的信息丢失问题。我们注意到，Qwen2.5-VL-7B 的性能提升较为温和。这是因为 OASIS 的智能体策略高度依赖基础大语言模型的指令遵循能力，而 Qwen3-VL 模型的这一能力更强。跨主干网络泛化性。为了验证 OASIS 并不局限于 Qwen 系列模型，我们在表 3 中进一步评估了 GLM-4.6V 在 OVO-Bench 上的表现。OASIS 使 GLM-4.6V 在感知任务上提升了 +13.43，在回溯任务上提升了 +3.92，这表明性能增益源于所提出的记忆策略，而非针对特定主干网络的实现。结合上述 Qwen 系列的结果，这支持了 OASIS 在不同多模态大语言模型（MLLM）家族中的即插即用特性。StreamingBench 上的结果。我们还评估了 StreamingBench 数据集，结果如表 2 所示。OASIS 在所有四个子任务中均取得了提升。在多连续单元（MCU）任务中的提升尤为显著。该任务旨在通过呈现高度相似且连续的片段来诱导注意力坍缩。OASIS 在此处的成功再次归功于我们的两阶段策略。此外，自适应连续单元（ACU）任务的改进表明，OASIS 的短窗口能有效捕捉实时瞬态事件。顺序问答（SQA）任务中的显著提升证明，在处理多轮对话中的共指和长期依赖关系时，OASIS 的计划驱动 RAG 和问答摘要机制优于朴素 RAG。StreamBench 上的结果。我们还观察到在更具开放性的 StreamBench 基准测试中也取得了一致的提升；

Table 1. Comparison on the OVO-Bench benchmark. We report the accuracy(%) on the Perception and Backward subset. The best results are indicated by bolding. $\ddagger$ denotes results reproduced by us, while others are taken from prior works.

<table><tr><td rowspan="2">Model</td><td rowspan="2">frames</td><td colspan="7">Perception</td><td colspan="4">Backward</td></tr><tr><td>OCR</td><td>ACR</td><td>ATR</td><td>STU</td><td>FPD</td><td>OJR</td><td>Avg</td><td>EPM</td><td>ASI</td><td>HLD</td><td>Avg</td></tr><tr><td>Gemini 1.5 Pro</td><td>1fps</td><td>85.91</td><td>66.97</td><td>79.31</td><td>58.43</td><td>63.37</td><td>61.96</td><td>69.32</td><td>58.59</td><td>76.35</td><td>52.64</td><td>62.54</td></tr><tr><td>GPT-4o</td><td>64</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td></tr><tr><td>LLaVA-Video-7B</td><td>64</td><td>69.13</td><td>58.72</td><td>68.83</td><td>49.44</td><td>74.26</td><td>59.78</td><td>62.32</td><td>56.23</td><td>53.47</td><td>51.53</td><td>53.74</td></tr><tr><td>LLaVA-OneVision-7B</td><td>64</td><td>66.44</td><td>57.80</td><td>73.28</td><td>53.37</td><td>71.29</td><td>61.96</td><td>62.04</td><td>56.24</td><td>55.41</td><td>21.51</td><td>43.71</td></tr><tr><td>Qwen2-VL-7B</td><td>64</td><td>40.40</td><td>50.46</td><td>63.76</td><td>47.19</td><td>66.34</td><td>53.55</td><td>50.98</td><td>48.71</td><td>35.45</td><td>45.03</td><td>43.73</td></tr><tr><td>Qwen2-VL-72B</td><td>64</td><td>65.77</td><td>60.55</td><td>69.83</td><td>51.69</td><td>69.31</td><td>54.35</td><td>61.92</td><td>52.53</td><td>60.81</td><td>57.53</td><td>56.95</td></tr><tr><td>Flash-VStream-7B</td><td>1fps</td><td>24.16</td><td>29.36</td><td>28.45</td><td>33.71</td><td>25.74</td><td>28.80</td><td>28.37</td><td>39.06</td><td>37.16</td><td>5.91</td><td>27.38</td></tr><tr><td>VideoLLM-online-8B</td><td>2fps</td><td>8.05</td><td>2.83</td><td>12.04</td><td>14.04</td><td>45.54</td><td>21.10</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td>16.24</td></tr><tr><td>StreamChat $^{\ddagger}$ </td><td>15fps</td><td>51.68</td><td>47.71</td><td>58.62</td><td>41.01</td><td>61.06</td><td>47.83</td><td>50.12</td><td>50.17</td><td>54.05</td><td>37.63</td><td>47.39</td></tr><tr><td>Dispider</td><td>1fps</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>45.43</td><td>36.06</td></tr><tr><td>Qwen2.5-VL-7B $^{\ddagger}$ </td><td>0.5fps</td><td>76.51</td><td>57.80</td><td>68.10</td><td>46.63</td><td>66.34</td><td>56.52</td><td>60.93</td><td>49.83</td><td>58.11</td><td>44.62</td><td>50.24</td></tr><tr><td>+ OASIS</td><td>-</td><td>85.23</td><td>72.48</td><td>66.38</td><td>52.25</td><td>67.33</td><td>64.67</td><td>67.26</td><td>51.85</td><td>58.78</td><td>48.92</td><td>52.61</td></tr><tr><td>Qwen3-VL-8B $^{\ddagger}$ </td><td>0.5fps</td><td>83.89</td><td>58.72</td><td>70.69</td><td>56.18</td><td>69.31</td><td>64.13</td><td>66.79</td><td>51.18</td><td>60.81</td><td>43.55</td><td>51.19</td></tr><tr><td>+ OASIS</td><td>-</td><td>91.95</td><td>80.73</td><td>81.03</td><td>67.42</td><td>67.33</td><td>79.89</td><td>78.14</td><td>61.95</td><td>60.14</td><td>47.31</td><td>57.21</td></tr></table>

Table 2. Comparison on StreamingBench. We report accuracy(%) on All Real-Time Video Understanding (Real-Time All), Misleading Context Understanding (MCU), Anomaly Context Understanding (ACU), and Sequential Question Answering (SQA). $^{\dagger}$ denotes a dynamic frame rate: 1 fps for durations under 5 min, 0.5 fps for 5–10 min, and 0.2 fps for over 10 min. The best scores are highlighted in bold. $^{\ddagger}$ denotes results reproduced by us, while others are taken from prior works.

<table><tr><td>Model</td><td>frames</td><td>Real-Time All</td><td>ACU</td><td>MCU</td><td>SQA</td></tr><tr><td>Gemini 1.5 pro</td><td>1 fps</td><td>75.69</td><td>51.41</td><td>40.73</td><td>54.80</td></tr><tr><td>GPT-4o</td><td>64</td><td>73.28</td><td>41.20</td><td>38.40</td><td>32.80</td></tr><tr><td>LLaVA-OneVision-7B</td><td>32</td><td>71.12</td><td>35.60</td><td>36.00</td><td>27.27</td></tr><tr><td>Qwen2-VL-7B</td><td> $0.2–1$  fps $^{\dagger}$ </td><td>69.04</td><td>31.20</td><td>26.00</td><td>39.60</td></tr><tr><td>InternVL-V2-8B</td><td>16</td><td>63.72</td><td>32.00</td><td>31.20</td><td>32.32</td></tr><tr><td>Video-LLama2-7B</td><td>32</td><td>49.52</td><td>24.80</td><td>26.80</td><td>18.67</td></tr><tr><td>StreamChat $^{\ddagger}$ </td><td>15 fps</td><td>60.14</td><td>28.80</td><td>22.40</td><td>32.00</td></tr><tr><td>Qwen2.5-VL-7B $^{\ddagger}$ </td><td>0.5 fps</td><td>65.99</td><td>33.20</td><td>30.12</td><td>34.00</td></tr><tr><td>+ OASIS</td><td>-</td><td>70.59</td><td>38.80</td><td>36.00</td><td>46.00</td></tr><tr><td>Qwen3-VL-8B $^{\ddagger}$ </td><td>0.5 fps</td><td>72.83</td><td>35.63</td><td>35.74</td><td>43.90</td></tr><tr><td>+ OASIS</td><td>-</td><td>78.22</td><td>42.74</td><td>49.60</td><td>48.40</td></tr></table>

Table 3. Cross-backbone generalization on OVO-Bench. We report average accuracy(%) on the Perception and Backward subsets. $\ddagger$ denotes results reproduced by us.

<table><tr><td>Model</td><td>frames</td><td>Perception Avg</td><td>Backward Avg</td></tr><tr><td>GLM-4.6V‡</td><td>0.5 fps</td><td>54.96</td><td>51.35</td></tr><tr><td>+ OASIS</td><td>-</td><td>68.39</td><td>55.27</td></tr></table>

详细的子集结果与分析见补充材料。

Table 4. Ablation study on OVO-Bench. We quantify the impact of each memory component in our OASIS system. ‘Perception Avg’ and ‘Backward Avg’ denote the average performance on the Perception and Backward subset, respectively.

<table><tr><td>Medium Buffer</td><td>Event Forest</td><td>Short Window</td><td>Perception Avg</td><td>Backward Avg</td></tr><tr><td>✓</td><td>✕</td><td>✕</td><td>74.31</td><td>54.00</td></tr><tr><td>✕</td><td>✕</td><td>✓</td><td>77.66</td><td>51.93</td></tr><tr><td>✕</td><td>✓</td><td>✓</td><td>76.52</td><td>48.65</td></tr><tr><td>✓</td><td>✕</td><td>✓</td><td>77.18</td><td>54.15</td></tr><tr><td>✓</td><td>✓</td><td>✕</td><td>70.37</td><td>56.89</td></tr><tr><td>✓</td><td>✓</td><td>✓</td><td>78.14</td><td>57.21</td></tr></table>

Table 5. The ablation of key factors in the OASIS on the OVO-Bench dataset. ‘Native RAG’ denotes directly retrieving events with questions. ‘Flatten Memory’ denotes there is no limit to the number of root nodes in the event forest, allowing the root nodes to grow indefinitely.

<table><tr><td>Method</td><td>Perception Avg</td><td>Backward Avg</td></tr><tr><td>Flatten Memory</td><td>76.70</td><td>55.78</td></tr><tr><td>w/o RAG</td><td>76.19</td><td>55.22</td></tr><tr><td>Naïve RAG</td><td>78.01</td><td>56.13</td></tr><tr><td>OASIS</td><td>78.14</td><td>57.21</td></tr></table>

## 4.5. 消融实验

我们进行了一系列严格的消融实验，以解构 OASIS 框架并量化每个核心组件的贡献。我们使用 OVO-Bench 作为主要的消融基准。所有变体均使用 Qwen3-VL-8B 作为推理主干网络。关于记忆系统的消融：我们在表 4 中进行了消融研究，以量化记忆系统中各个组件的贡献。当仅使用高帧率短窗口 $\mathbf{W}_s$ 时，感知得分（Perception score）达到 77.66，而回溯得分（Backward score）仅为 51.93。当仅使用中缓冲 $\mathbf{W}_m$ 时，感知得分降至 74.31，而回溯得分提升至 54.00。这一比较表明，较长的采样间隔有助于提升对依赖长期记忆问题的回答能力，但会引发注意力坍塌，从而降低即时场景的性能。在引入事件森林（Event Forest）后，回溯得分进一步提升至 57.21，证明了事件森林在建模长期依赖性方面的有效性。

推理策略的消融实验。我们在表5中进行了消融研究，以验证我们推理策略的设计。当移除RAG阶段——即模型仅基于短窗口$W_{s}$、中等缓冲区$W_{m}$以及事件森林（Event Forest）中的根摘要来回答问题时，回溯类问题（Backward questions）的性能显著下降。将我们的细粒度推理过程替换为基于朴素RAG的检索策略（直接使用原始问题文本进行检索），导致OVO-Bench回溯轨道上的准确率从57.21降至56.13。这表明，基于历史摘要生成检索线索，能使模型比仅使用问题本身更有效地定位相关过往事件。当我们将分层的事件森林替换为扁平化的记忆结构——移除根节点限制$n_{r}$并允许无限制的根节点增长时，感知能力（Perception）和回溯准确率均出现下降。主要原因是过多的根节点增加了粗粒度摘要的词元数量，降低了检索效率，并阻碍了分层推理过程中有效的父子去重。 词元消耗。如图4所示，我们将OASIS的平均词元消耗与全上下文基线进行了对比。基线的词元使用量与视频时长呈正相关，在StreamingBench上达到29,517个词元（视频平均时长7–8分钟），在OVO-Bench和StreamBench上也呈现出按比例的高数值（视频平均时长4–4.5分钟）。相比之下，OASIS在所有数据集上的词元消耗保持在约10k的稳定水平。 延迟与响应性。除了词元效率外，我们还分析了表6中的实际墙钟延迟。OASIS实现了0.19秒的低请求处理延迟（RPD），表明查询时的响应几乎可以在用户问题到达后立即启动。在OVO-Bench上，由于额外的由粗到细的推理阶段，端到端单次查询延迟从单遍基线的4.14秒增加到OASIS的6.52秒。重要的是，检索本身是轻量级的，仅需0.11秒；主要的查询时间成本仍来自多模态大语言模型（MLLM）推理（触发时为3.45秒粗粒度推理和3.06秒细粒度推理）。记忆维护操作与查询无关，并在流式传输期间异步运行。借助32秒的缓冲窗口，7.73秒的节点生成成本和6.52秒的根合并成本可与传入的视频流重叠处理。

![](images/5.jpg)  
Figure 4. Comparison of Average Token Consumption per query between OASIS and the baseline. The Qwen3-VL-8B uniformly samples video at 0.5 fps.

Table 6. Latency and responsiveness of OASIS. RPD is measured on StreamBench following [41]; all other latency numbers are measured on OVO-Bench with Qwen3-VL-8B on one A800 GPU.

<table><tr><td>Metric</td><td>Time (s)</td></tr><tr><td>Request Processing Delay (RPD)</td><td>0.19</td></tr><tr><td>Baseline end-to-end per query</td><td>4.14</td></tr><tr><td>OASIS end-to-end per query</td><td>6.52</td></tr><tr><td>Memory update (generate node)</td><td>7.73</td></tr><tr><td>Memory update (merge root)</td><td>6.52</td></tr><tr><td>Embedding &amp; RAG retrieval</td><td>0.11</td></tr><tr><td>MLLM inference (coarse)</td><td>3.45</td></tr><tr><td>MLLM inference (fine, if triggered)</td><td>3.06</td></tr></table>

## 5. 结论

在本工作中，我们从结构视角重新审视了流式视频推理任务。我们将该任务重构为时间路由——即从浩瀚的时间序列中定位关键证据的能力。基于这一观点，我们提出了 OASIS，一种分层事件记忆机制，支持选择性精炼：默认在短上下文中进行推理，仅在语义需要时才检索长期证据。该方法具有模型无关且无需训练的特性，能够与现有多模态大语言模型无缝集成，同时显著提升效率与准确性。

## 致谢

本研究部分得到国家重点研发计划（项目编号：2024YFB3908503）和国家自然科学基金（项目编号：62322608）的支持。

# OASIS：面向流式视频推理的按需分层事件记忆

补充材料

## 6. 基准测试

## 6.1. OVO-Bench

OVO-Bench [24] 旨在评估大型视频理解模型在真实且时间受限的条件下对在线视频的理解能力。其核心协议简洁明了：在任意播放时刻，模型接收一个问题，并必须仅依据截至该时刻可用的信息进行回答。OVO-Bench 包含 644 个独立视频，涵盖七大主要领域（如体育、电子游戏、教程等）。任务被划分为三个互补的类别：回溯推理（Backward Tracing）、实时视觉感知（Real-Time Visual Perception）和前瞻主动响应（Forward Active Responding）。回溯推理用于探测记忆与回顾性推理能力，包括情景记忆（Episodic Memory, EPM）、动作序列识别（Action Sequence Identification, ASI）和幻觉检测（Hallucination Detection, HLD）。实时视觉感知评估模型在当前时刻及近期过去的感知敏锐度，重点关注空间理解（Spatial Understanding, STU）、物体识别（Object Recognition, OJR）、属性识别（Attribute Recognition, ATR）、动作识别（Action Recognition, ACR）、光学字符识别（Optical Character Recognition, OCR）以及未来预测（Future Prediction, FPD）。前瞻主动响应则评估模型在充分证据积累之前延迟作答的能力，例如重复事件计数（Repetition Event Count, REC）、连续步骤识别（Sequential Steps Recognition, SSR）和线索揭示响应（Clues Reveal Responding, CRR）。在本研究中，我们将实验重点放在回溯推理和实时视觉感知这两个类别上，以探究情景回忆与瞬时视觉理解之间的权衡关系。

## 6.2. StreamingBench

StreamingBench [17] 在逼真的流式视频和多轮交互场景下评估多模态大语言模型（MLLMs）。该数据集包含 900 个视频和 4,500 个问题，涵盖八种视频类型。为模拟持续交互，我们从每个视频中采样五个时间戳，并在每个时间戳提出问题。该基准测试分为三个评估维度。实时视觉理解（Real-Time Visual Understanding）衡量即时视觉 comprehension，包括物体感知（OP）、因果推理（CR）、片段摘要（CS）、属性感知（ATP）、事件理解（EU）、文本丰富理解（TR）、前瞻性推理（PR）、空间理解（SU）、动作感知（ACP）和计数（CT）。全源理解（Omni-Source Understanding）要求同步整合视频和音频源，包括情绪识别（ER）、场景理解（SCU）、来源判别（SD）和多模态对齐（MA）。上下文理解（Contextual Understanding）旨在针对复杂时间上下文进行稳健推理，其中包括误导上下文理解（MCU），即早期帧可能引入干扰项；异常上下文理解（ACU），要求检测细微的异常；顺序问答（SQA），其中后续问题与先前问题紧密依赖；以及主动输出（PO），用于测试模型何时应选择生成答案。我们的实验侧重于被动式实时视觉理解以及 ACU/MCU/SQA 上下文子集，以评估模型在模糊或混淆流中的稳定性。

Table 7. Results on HourVideo. We report overall accuracy(%). HourVideo contains egocentric videos spanning 20–120 minutes, providing a direct test of hour-scale temporal reasoning.

<table><tr><td>Model</td><td>Accuracy</td></tr><tr><td>Qwen3-VL-8B‡</td><td>35.11</td></tr><tr><td>+ OASIS</td><td>37.35</td></tr></table>

## 6.3. StreamBench

StreamBench [41] 聚焦于在线视频中的复杂多轮交互。该数据集包含 306 个视频和超过 1800 个问题，每个视频对应多个带时间戳的查询，以模拟迭代搜索和对话模式。问题均为开放式问答；在基线评估中，我们使用 LLaMA3-8B 报告结果。任务分为六类：对象搜索（Object Search, OS）、长期记忆搜索（Long-term Memory Search, LM）、短期记忆搜索（Short-term Memory Search, SM）、对话交互（Conversational Interaction, CI）、基于知识的问答（Knowledge-based QA, KG）以及简单事实问答（Simple Factual, SF）。StreamBench 强调模型在高自由度复杂多轮交互中保持检索准确性和对话连贯性的能力。

## 7. 长周期评估

为在主论文所述的短至中持续时间基准之外进一步验证 OASIS，我们还在两个更具挑战性的长时域设置中对其进行了评估。首先，我们在 HourVideo $[3]$ 上进行了测试，其第一人称视角视频时长跨度为 20–120 分钟，从而直接对小时级时间推理能力提出了要求。其次，我们从 OVO-Bench 中构建了一个长视频子集，仅选取时长超过 15 分钟的视频。这两项分析通过聚焦于长期记忆保持与检索质量最为关键的场景，对主论文形成了有益补充。如表 7 所示，OASIS 将 Qwen3-VL-8B 的性能从 35.11% 提升至 37.35%，表明所提出的分层事件记忆机制在时间跨度扩展至小时级视频时依然具有显著优势。

Table 8. Results on long clips from OVO-Bench. We select only videos longer than 15 minutes and report accuracy(%) on the resulting subsets.

<table><tr><td>Subset</td><td>#Examples</td><td>Qwen3-VL-8B</td><td>+ OASIS</td></tr><tr><td>Long-clip perception</td><td>37</td><td>56.76</td><td>70.27</td></tr><tr><td>Long-clip backward</td><td>10</td><td>30.00</td><td>50.00</td></tr></table>

表 8 进一步在包含多种时长视频的基准测试中，单独隔离出长时程场景。在时长超过 15 分钟的视频上，OASIS 将前向/感知子集的准确率从 56.76% 提升至 70.27%，将后向子集的准确率从 30.00% 提升至 50.00%。这些提升幅度大于主论文中报告的平均增益，表明随着历史上下文量的增加以及朴素上下文累积方法变得更加脆弱，OASIS 的优势愈发显著。

## 8. StreamBench上的详细结果

StreamBench [41] 为 OVO-Bench 和 StreamingBench 提供了互补的评估设置：其问题具有开放性，任务空间更加多样，且多轮交互模式的约束较少。这使得它在评估 OASIS 是否能够超越高度结构化的基准格式方面尤为有用。遵循官方协议，我们使用 LLaMA-3-8B 作为裁判模型，基于语义相似度进行评估。如表 9 所示，OASIS 在 StreamBench 的多种开放型任务中均取得了显著的提升。特别是长期记忆搜索（Long-term Memory Search, LM）和短期记忆搜索（Short-term Memory Search, SM）上的改进表明，由粗到细的策略在更自由的交互形式下，既有助于近期的定位，也有助于历史信息的检索。对话交互（Conversational Interaction, CI）上的增益进一步说明，问答摘要与检索机制有助于在多轮对话中保持一致性。总体而言，这些结果通过展示 OASIS 在答案空间约束较少、且问题需要更灵活的检索与推理时依然有效，对主论文中的基准测试形成了有力补充。

## 9. 细推理中检索算法的详细信息

为避免父节点与其子节点同时被检索导致的冗余，我们采用贪心剪枝策略。算法 1 展示了该过程：首先计算事件森林中所有节点与检索查询 $I_{i}$ 的相似度得分；随后迭代选取得分最高的节点，并从候选池中移除其祖先和后代节点。这一机制迫使检索器从不同的事件分支中寻求证据，从而确保最终集合 $E^{\star}$ 在最大化信息多样性的同时，为每个事件选择最优粒度。

## 10. 超参数分析

我们对所提出的 OASIS 方法中的三个关键超参数 $\lambda$、$k_{f}$ 和 $k_{q}$ 进行了敏感性分析，以评估模型性能对参数选择的鲁棒性。

## 10.1. $\lambda$ 的敏感性分析 $\lambda$ 是一个超参数，用于控制事件节点之间的相似性与事件森林中节点的层次结构之间的权衡。如表 10 所示，我们比较了我们的方法在 OVO-Bench 上不同 $\lambda$ 值下的性能。结果表明，该方法对 $\lambda$ 的选择具有很强的鲁棒性；在测试范围内，Perception Avg（感知平均指标）的总体差异小于 1%。

## 10.2. $k_{f}$ 的敏感性分析 $k_{f}$ 是一个超参数，用于控制从事件森林中检索的事件节点数量。表 11 展示了在 OVO-Bench 上性能随 $k_{f}$ 的变化情况。将 $k_{f}$ 从 1 增加到 2 带来了显著的性能提升，表明检索更多节点至关重要。然而，进一步将 $k_{f}$ 增加到 3 仅在感知（Perception）子集上带来边际改善，而在逆向（Backward）子集上反而导致性能轻微下降。因此，我们选择 $k_{f} = 2$，以在性能和计算效率之间保持最佳平衡。

## 10.3. $k_{q}$ 的敏感性分析 $k_{q}$ 是一个超参数，用于控制从问题记忆中检索的前序问题的数量。如表 12 所示，我们在 Streaming-Bench 的顺序问答（Sequential Question Answering, SQA）子集上评估了本方法的性能。结果明确表明，在测试范围内，SQA 准确率随 $k_{q$ 值的增加呈正相关变化，并在 $k_{q} = 3$ 时达到最佳结果 49.20。

## 11. 计算效率分析

我们对 OASIS 的计算效率进行了全面分析，重点关注两个关键指标：峰值 GPU 内存占用量和请求处理延迟 [41]。

## 11.1. GPU 内存峰值占用

长上下文多模态大语言模型的高内存消耗是阻碍其在边缘设备或标准服务器上部署的主要瓶颈。我们在 OVO-Bench 上测量了推理期间的峰值 GPU 内存使用情况。如表 13 所示，基线方法消耗了大量 76.59 GB 的内存，达到了单块 <div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
算法 1 事件森林的贪心剪枝策略检索

Table 9. Results on StreamBench. We report accuracy(%) on 6 subsets. The best scores are highlighted in bold. ‡ denotes results reproduced by us, while others are taken from prior works. ‘Avg’ denotes the average performance.

<table><tr><td>Model</td><td>frames</td><td>OS</td><td>LM</td><td>SM</td><td>CI</td><td>KG</td><td>SF</td><td>Avg</td></tr><tr><td>GPT-4o</td><td>50</td><td>60.5</td><td>61.2</td><td>64.4</td><td>72.3</td><td>93.9</td><td>74.7</td><td>71.0</td></tr><tr><td>LLaMA-VID</td><td>180</td><td>33.9</td><td>38.2</td><td>44.1</td><td>58.4</td><td>76.9</td><td>57.1</td><td>51.2</td></tr><tr><td>LLaVA-Hound</td><td>8</td><td>37.6</td><td>43.2</td><td>53.4</td><td>55.7</td><td>76.3</td><td>62.0</td><td>54.7</td></tr><tr><td>LongVA</td><td>8</td><td>41.1</td><td>47.4</td><td>57.6</td><td>59.8</td><td>80.7</td><td>66.1</td><td>52.4</td></tr><tr><td>MiniCMP-v2.6</td><td>8</td><td>37.6</td><td>51.9</td><td>43.7</td><td>65.7</td><td>66.2</td><td>64.2</td><td>56.6</td></tr><tr><td>VILA-1.5</td><td>8</td><td>36.1</td><td>44.4</td><td>50.8</td><td>68.3</td><td>78.6</td><td>65.5</td><td>57.1</td></tr><tr><td>InternVL-V2</td><td>8</td><td>38.5</td><td>46.6</td><td>50.9</td><td>67.6</td><td>81.0</td><td>62.2</td><td>57.6</td></tr><tr><td>InternLM-XCP2.5</td><td>8</td><td>38.8</td><td>43.3</td><td>50.8</td><td>65.6</td><td>88.4</td><td>60.5</td><td>57.7</td></tr><tr><td>MovieChat</td><td>32</td><td>18.6</td><td>20.4</td><td>26.5</td><td>42.3</td><td>67.2</td><td>35.8</td><td>35.3</td></tr><tr><td>FreeVA</td><td>4</td><td>35.6</td><td>37.5</td><td>43.7</td><td>58.8</td><td>84.0</td><td>53.7</td><td>56.3</td></tr><tr><td>Video-online</td><td>5 fps</td><td>41.4</td><td>48.8</td><td>52.9</td><td>62.7</td><td>69.2</td><td>64.1</td><td>56.4</td></tr><tr><td>Flash-VStream</td><td>1 fps</td><td>37.1</td><td>44.5</td><td>48.6</td><td>58.1</td><td>66.4</td><td>59.2</td><td>52.1</td></tr><tr><td>StreamChat $^{\ddagger}$ </td><td>15 fps</td><td>40.7</td><td>43.6</td><td>47.1</td><td>63.0</td><td>89.1</td><td>73.8</td><td>59.5</td></tr><tr><td>Qwen2.5-VL-7B $^{\ddagger}$ </td><td>0.5 fps</td><td>36.1</td><td>41.3</td><td>41.0</td><td>50.5</td><td>76.5</td><td>62.3</td><td>51.1</td></tr><tr><td>+ OASIS</td><td>-</td><td>35.9</td><td>39.4</td><td>44.1</td><td>54.5</td><td>76.9</td><td>64.9</td><td>52.4</td></tr><tr><td>Qwen3-VL-8B $^{\ddagger}$ </td><td>0.5 fps</td><td>33.8</td><td>50.5</td><td>47.8</td><td>69.4</td><td>73.5</td><td>62.6</td><td>56.0</td></tr><tr><td>+ OASIS</td><td>-</td><td>47.0</td><td>53.6</td><td>54.3</td><td>71.7</td><td>86.1</td><td>67.6</td><td>62.1</td></tr></table>

要求：事件森林 $F$，节点集合 $\{R_{j}\}$，检索查询 $I_{i}$，嵌入编码器 E，检索节点数量 $k_{f}$ 保证：选定的事件节点 $E^{\star}$（最多 $k_{f}$ 个，层次去重）

1: $C \leftarrow \{R_{j} \mid R_{j} \in F\}$ ▷ 使用所有节点初始化候选集
2: $s_{j} \leftarrow \cos(\mathbf{E}(I_{i}), \mathbf{e}_{j})$ for each $R_{j} \in C$ ▷ 计算相似度得分
3: 按 $s_{j}$ 降序排序 C
4: $E^{\star} \leftarrow \varnothing$ 5: while $|E^{\star}| < k_{f}$ and $C \neq \varnothing$ do
6: $R^{\star} \leftarrow$ 从 C 中弹出得分最高的节点
7: $E^{\star} \leftarrow E^{\star} \cup \{R^{\star}\}$ 8: $C \leftarrow C \setminus (\text{Ancestors}(R^{\star}) \cup \text{Descendants}(R^{\star}))$ ▷ 剪枝谱系节点
9: end while
10: return $E^{\star}$
</div> A800 (80GB) GPU。这种过大的显存占用主要归因于为存储完整视频历史而线性增长的 KV-cache。相比之下，完整的 OASIS 框架仅消耗 28.48 GB，显著降低了内存需求。即使启用所有内存组件，OASIS 也能轻松适应消费级硬件的限制，或者在企业级 GPU 上支持更大的批量大小。消融实验行进一步表明，我们的内存组件非常轻量，与基础模型权重相比，Event Forest 带来的开销极小。

Table 10. The ablation of $\lambda$ on OVO-Bench. Perception Avg and Backward Avg denote the average performance on the Perception and Backward subset, respectively.

<table><tr><td>λ</td><td>Perception Avg</td><td>Backward Avg</td></tr><tr><td>0.0</td><td>78.26</td><td>57.06</td></tr><tr><td>0.1</td><td>78.14</td><td>57.21</td></tr><tr><td>0.2</td><td>78.74</td><td>57.37</td></tr><tr><td>0.5</td><td>78.62</td><td>57.84</td></tr><tr><td>1.0</td><td>78.65</td><td>57.82</td></tr></table>

Table 11. The ablation of $k_{f}$ on OVO-Bench. Perception Avg and Backward Avg denote the average performance on the Perception and Backward subset, respectively.

<table><tr><td> $k_f$ </td><td>Perception Avg</td><td>Backward Avg</td></tr><tr><td>1</td><td>77.12</td><td>56.74</td></tr><tr><td>2</td><td>78.14</td><td>57.21</td></tr><tr><td>3</td><td>78.39</td><td>56.90</td></tr></table>

Table 12. The ablation of $k_{q}$ on Sequential Question Answering of StreamingBench.

<table><tr><td> $k_q$ </td><td>SQA Acc</td></tr><tr><td>1</td><td>48.40</td></tr><tr><td>2</td><td>48.80</td></tr><tr><td>3</td><td>49.20</td></tr></table>

Table 13. Component-wise breakdown of Peak GPU Memory usage on OVO-Bench. We compare the full-context baseline against OASIS with various memory components enabled. Event Forest, Medium Buffer, and Short Window denote the three tiers of our hierarchical memory. The baseline nearly exhausts the A800 memory, while OASIS significantly reduces the footprint.

<table><tr><td>Method</td><td>Medium Buffer</td><td>Event Forest</td><td>Short Window</td><td>GPU Memory(GB)</td></tr><tr><td>OASIS</td><td>√</td><td>✗</td><td>✗</td><td>20.91</td></tr><tr><td>OASIS</td><td>✗</td><td>✗</td><td>√</td><td>20.09</td></tr><tr><td>OASIS</td><td>✗</td><td>√</td><td>√</td><td>24.40</td></tr><tr><td>OASIS</td><td>√</td><td>✗</td><td>√</td><td>22.28</td></tr><tr><td>OASIS</td><td>√</td><td>√</td><td>✗</td><td>26.15</td></tr><tr><td>OASIS</td><td>√</td><td>√</td><td>√</td><td>28.48</td></tr><tr><td>Qwen3-VL-8B</td><td>-</td><td>-</td><td>-</td><td>76.59</td></tr></table>

## 12. 定性分析

我们提供了具体的可视化示例，以展示 OASIS 如何在流式场景中自适应地处理不同类型的查询。我们选取了两个具有代表性的案例：一个需要实时感知（Real-time Perception），另一个需要长期检索（Long-term Retrieval）。图 5 展示了 OASIS 处理实时感知查询的过程，在该过程中，由于注意力坍塌（attention collapse），完整上下文建模失效。尽管存在明确的时间提示“now”，基线模型却错误地将注意力集中在历史上呈现的卡片上，导致答案错误。这一失败案例凸显了我们粗粒度推理阶段（Coarse Reasoning stage）的有效性：OASIS 基于短窗口（Short Window）进行推理，准确感知到桌面上当前存在的五张卡片。关键在于，模型自主评估认为该局部上下文已足够，从而避免了噪声历史信息，并生成了精确且无幻觉的回答。 图 6 将完整的 OASIS 框架与其仅含粗粒度推理的变体（左侧）进行对比，以证明细粒度推理阶段（fine reasoning stage）的必要性。在缺乏检索能力的情况下，模型仅依赖短窗口和摘要，因证据缺失（Evidence Missing）而失败，并错误地得出结论：白色盘子从未出现过。相比之下，完整的 OASIS 框架（右侧）成功弥补了这一缺陷。在识别出当前上下文中的信息不足后，它主动规划语义假设，推断该物体可能出现在厨房或餐厅区域，并执行精确检索。该操作从长期历史中检索到了特定的餐桌事件，使模型能够准确地锚定答案。

## 13. 提示词细节

我们提供了实现中使用的精确提示词。图7展示了主推理模型的系统指令，详细说明了两阶段推理策略的指南。关于记忆维护，图8展示了用于从中层缓冲区生成事件节点的提示词，而图9则描绘了将两个相邻事件节点动态合并为统一摘要的指令。图10概述了用于迭代更新问答摘要的提示词。

## 14. 未来工作

OASIS 目前处于免训练模式，利用多模态大语言模型（MLLM）进行零样本推理。尽管该范式在标准场景中表现有效，但在需要多跳检索或细粒度视觉定位的任务中存在局限性。我们将通过构建面向时间规划指令微调的数据集来解决这一问题，使模型能够学习最优搜索策略，而非完全依赖提示工程。这种监督式优化将提升代理式检索在长视频流中的鲁棒性与精度。

## References

[1] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025. 6

![](images/6.jpg)  
Figure 5. Visualization of OASIS handling a Real-time Perception query.

![](images/7.jpg)  
Figure 6. Visualization of OASIS handling a Long-term Memory query.

[2] Shyamal Buch, Arsha Nagrani, Anurag Arnab, and Cordelia Schmid. Flexible frame selection for efficient video reasoning. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 29071-29082, 2025. 2

[3] Keshigeyan Chandrasegaran, Agrim Gupta, Lea M Hadzic, Taran Kota, Jimming He, Cristóbal Eyzaguirre, Zane Durante, Manling Li, Jiajun Wu, and Li Fei-Fei. Hourvideo: 1-hour video-language understanding. Advances in Neural Informa-

```markdown
You are an expert multimodal assistant on virtual reality headset for streaming video QA.
You are looking at a video of a real-world scene, and you are answering real-time questions for user

## Inputs (separate fields)
- now_window_frames: fine-grained frames from NowWindow, very recent video frames that the headset is looking at.
- short_term_frames: fine-grained frames from ShortTermWindow.
- long_term_events: textual summaries (and/or coarse frames) of longer segments.
- qa_history_summary: summary of prior Q/A.

## Decision Policy
- Read the user question + provided frames/summaries, briefly think step-by-step about the question
- After thinking, you can call `rag_retrieval` with a precise interest description, the tool will return the specific video clips and question-and-answer history that are most relevant to your description.
- Once you confirm your final answer, place the final answer inside <answer> and </answer>.

## Forming the Retrieval Query
- Be specific and brief (≤ 20 words), prefer noun phrases.
- Include disambiguators when available: who/what, action, location/region, salient attributes (color/count).
- Avoid vague queries (“more info”, “look again”).

## Tool
You may fetch missing details by issuing a concise interest description (entity, action, time anchor, location, attributes).
<tools>
{
    "type": "function",
    "function": {
    "name_for_human": "rag_retrieval",
    "name": "rag_retrieval",
    "description": "Retrieve details based on a concise interest description.",
    "parameters": {
    "type": "object",
    "properties": {
    "text_input": {
    "type": "string",
    "description": "Short, specific description to retrieve."
    }
    },
    "required": ["text_input"]
    }
    }
}
</tools>

## Tool Call Format (example)
<tool_call>
{"name": "rag_retrieval", "arguments": {"text_input": "man opens car trunk, parking lot"}}</tool_call>
```  
Figure 7. System Prompt Template used in OASIS.

![](images/8.jpg)

Figure 8. Event Summary Prompt Template used in OASIS.  
![](images/9.jpg)  
Figure 9. Event Merge Prompt Template used in OASIS.

large language model for streaming video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 18407–18418, 2024. 3, 6

[5] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In Proceed-

ings of the IEEE/CVF conference on computer vision and pattern recognition, pages 24185-24198, 2024. 2, 6

[6] Dingxin Cheng, Mingda Li, Jingyu Liu, Yongxin Guo, Bin Jiang, Qingbin Liu, Xi Chen, and Bo Zhao. Enhancing long video understanding via hierarchical event-based memory. arXiv preprint arXiv:2409.06299, 2024. 2

[7] Wenliang Dai, Junnan Li, Dongxu Li, Anthony Tiong, Junqi

![](images/10.jpg)  
Figure 10. QA Summary Prompt Template used in OASIS.

Zhao, Weisheng Wang, Boyang Li, Pascale N Fung, and Steven Hoi. Instructblip: Towards general-purpose vision-language models with instruction tuning. Advances in neural information processing systems, 36:49250–49267, 2023. 2

[8] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In European Conference on Computer Vision, pages 75–92. Springer, 2024. 3

[9] Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, et al. Glm-4.5 v and glm-4.1 v-thinking: Towards versatile multimodal reasoning with scalable reinforcement learning. arXiv preprint arXiv:2507.01006, 2025. 6

[10] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-augmented generation for knowledge-intensive nlp tasks. Advances in neural information processing systems, 33:9459–9474, 2020. 3

[11] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024. 2, 6

[12] Jiaming Li, Zhijia Liang, Weikai Chen, Lin Ma, and Guanbin Li. Guided: Granular understanding via identification, detection, and discrimination for fine-grained open-vocabulary object detection. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025. 2

[13] KunChang Li, Yinan He, Yi Wang, Yizhuo Li, Wenhai Wang, Ping Luo, Yali Wang, Limin Wang, and Yu Qiao. Videochat: Chat-centric video understanding. arXiv preprint arXiv:2305.06355, 2023. 2

[14] Mingcheng Li, Xiaolu Hou, Ziyang Liu, Dingkang Yang,

Ziyun Qian, Jiawei Chen, Jinjie Wei, Yue Jiang, Qingyao Xu, and Lihua Zhang. Mccd: Multi-agent collaboration-based compositional diffusion for complex text-to-image generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 13263–13272, 2025. 2

[15] Wei Li, Bing Hu, Rui Shao, Leyang Shen, and Liqiang Nie. Lion-fs: Fast & slow video-language thinker as online video assistant. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 3240–3251, 2025. 3

[16] Yanwei Li, Chengyao Wang, and Jiaya Jia. Llama-vid: An image is worth 2 tokens in large language models. In European Conference on Computer Vision, pages 323–340. Springer, 2024. 6

[17] Junming Lin, Zheng Fang, Chi Chen, Zihao Wan, Fuwen Luo, Peng Li, Yang Liu, and Maosong Sun. Streamingbench: Assessing the gap for mllms to achieve streaming video understanding. arXiv preprint arXiv:2411.03628, 2024. 6, 1

[18] Ji Lin, Hongxu Yin, Wei Ping, Pavlo Molchanov, Mohammad Shoeybi, and Song Han. Vila: On pre-training for visual language models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 26689-26699, 2024. 6

[19] Jiajun Liu, Yibing Wang, Hanghang Ma, Xiaoping Wu, Xiaoqi Ma, Xiaoming Wei, Jianbin Jiao, Enhua Wu, and Jie Hu. Kangaroo: A powerful video-language model supporting long-context video input. arXiv preprint arXiv:2408.15542, 2024. 2

[20] Ye Liu, Kevin Qinghong Lin, Chang Wen Chen, and Mike Zheng Shou. Videomind: A chain-of-lora agent for long video reasoning. arXiv preprint arXiv:2503.13444, 2025. 3

[21] Yongdong Luo, Xiawu Zheng, Xiao Yang, Guilin Li, Haojia Lin, Jinfah Huang, Jiayi Ji, Fei Chao, Jiebo Luo, and Rongrong Ji. Video-rag: Visually-aligned retrieval-augmented

long video comprehension. arXiv preprint arXiv:2411.13093, 2024. 2, 3

[22] Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 12585–12602, 2024. 2

[23] Mingyang Mao, Mariela M Perez-Cabarcas, Utteja Kallakuri, Nicholas R Waytowich, Xiaomin Lin, and Tinoosh Mohsenin. Multi-rag: A multimodal retrieval-augmented generation system for adaptive video understanding. arXiv preprint arXiv:2505.23990, 2025. 3

[24] Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, et al. Ovo-bench: How far is your video-llms from real-world online video understanding? In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 18902–18913, 2025. 6, 1

[25] OpenAI. Gpt-4o system card. Technical report, OpenAI, 2024. System card. Accessed: 2025-11-12. Please cite as “OpenAI (2024)” per the document. 6

[26] Rui Qian, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Shuangrui Ding, Dahua Lin, and Jiaqi Wang. Streaming long video understanding with large language models. Advances in Neural Information Processing Systems, 37:119336–119360, 2024. 3

[27] Rui Qian, Shuangrui Ding, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Dahua Lin, and Jiaqi Wang. Dispider: Enabling video llms with active real-time interaction via disentangled perception, decision, and reaction. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 24045–24055, 2025. 6

[28] QwenLM. Qwen3-vl. https://github.com/QwenLM/Qwen3-VL, 2025. GitHub repository. Apache-2.0 license. Accessed: 2025-11-12. 6

[29] Bhaskarjit Sarmah, Dhagash Mehta, Benika Hall, Rohan Rao, Sunil Patel, and Stefano Pasquali. Hybridrag: Integrating knowledge graphs and vector retrieval augmented generation for efficient information extraction. In Proceedings of the 5th ACM International Conference on AI in Finance, pages 608–616, 2024. 3

[30] Zhihong Shao, Yeyun Gong, Yelong Shen, Minlie Huang, Nan Duan, and Weizhu Chen. Enhancing retrieval-augmented large language models with iterative retrieval-generation synergy. arXiv preprint arXiv:2305.15294, 2023. 3

[31] Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu, Haozhe Chi, Xun Guo, Tian Ye, Yanting Zhang, et al. Moviechat: From dense token to sparse memory for long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 18221–18232, 2024. 6

[32] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024. 6

[33] Yael Vinker, Tamar Rott Shaham, Kristine Zheng, Alex Zhao, Judith E Fan, and Antonio Torralba. Sketchagent: Language-

driven sequential sketch generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 23355–23368, 2025. 2

[34] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024. 2, 6

[35] Yun Wang, Long Zhang, Jingren Liu, Jiaqi Yan, Zhanjie Zhang, Jiahao Zheng, Xun Yang, Dapeng Wu, Xiangyu Chen, and Xuelong Li. Episodic memory representation for long-form video understanding. arXiv preprint arXiv:2508.09486, 2025. 2

[36] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for llm reasoning on long videos. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 3272–3283, 2025. 3

[37] Yushen Wei, Yang Liu, Hong Yan, Guanbin Li, and Liang Lin. Visual causal scene refinement for video question answering. In Proceedings of the 31st ACM International Conference on Multimedia, pages 377–386, 2023. 2

[38] Wenhao Wu. Freeva: Offline mllm as training-free video assistant. arXiv preprint arXiv:2405.07798, 2024. 6

[39] Junlin Xie, Zhihong Chen, Ruifei Zhang, Xiang Wan, and Guanbin Li. Large multimodal agents: A survey. arXiv preprint arXiv:2402.15116, 2024. 2

[40] Weijian Xie, Xuefeng Liang, Yuhui Liu, Kaihua Ni, Hong Cheng, and Zetian Hu. Weknow-rag: An adaptive approach for retrieval-augmented generation integrating web search and knowledge graphs. arXiv preprint arXiv:2408.07611, 2024. 3

[41] Haomiao Xiong, Zongxin Yang, Jiazuo Yu, Yunzhi Zhuge, Lu Zhang, Jiawen Zhu, and Huchuan Lu. Streaming video understanding and multi-round interaction with memory-enhanced knowledge. arXiv preprint arXiv:2501.13468, 2025. 3, 6, 8, 1, 2

[42] Zhenyu Yang, Yuhang Hu, Zemin Du, Dizhan Xue, Shengsheng Qian, Jiahong Wu, Fan Yang, Weiming Dong, and Changsheng Xu. Svbench: A benchmark with temporal multi-turn dialogues for streaming video understanding. arXiv preprint arXiv:2502.10810, 2025. 3

[43] Linli Yao, Yicheng Li, Yuancheng Wei, Lei Li, Shuhuai Ren, Yuanxin Liu, Kun Ouyang, Lean Wang, Shicheng Li, Sida Li, et al. Timechat-online: 80% visual tokens are naturally redundant in streaming videos. In Proceedings of the 33rd ACM International Conference on Multimedia, pages 10807-10816, 2025. 3

[44] Yuan Yao, Tianyu Yu, Ao Zhang, Chongyi Wang, Junbo Cui, Hongji Zhu, Tianchi Cai, Haoyu Li, Weilin Zhao, Zhihui He, et al. Minicpm-v: A gpt-4v level mllm on your phone. arXiv preprint arXiv:2408.01800, 2024. 6

[45] Jinhui Ye, Zihan Wang, Haosen Sun, Keshigeyan Chandrasegaran, Zane Durante, Cristobal Eyzaguirre, Yonatan Bisk, Juan Carlos Niebles, Ehsan Adeli, Li Fei-Fei, et al. Rethinking temporal search for long-form video understanding.

In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 8579–8591, 2025. 2

[46] Sicheng Yu, Chengkai Jin, Huanyu Wang, Zhenghao Chen, Sheng Jin, Zhongrong Zuo, Xiaolei Xu, Zhenbang Sun, Bingni Zhang, Jiawei Wu, et al. Frame-voyager: Learning to query frames for video large language models. arXiv preprint arXiv:2410.03226, 2024. 2

[58] Minghang Zheng, Yuxin Peng, Benyuan Sun, Yi Yang, and Yang Liu. Hierarchical event memory for accurate and low-latency online video temporal grounding. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 21589–21599, 2025. 3

[47] Zhengrong Yue, Shaobin Zhuang, Kunchang Li, Yanbo Ding, and Yali Wang. V-stylist: Video stylization via collaboration and reflection of mllm agents. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 3195–3205, 2025. 2

[48] Boqiang Zhang, Kehan Li, Zesen Cheng, Zhiqiang Hu, Yuqian Yuan, Guanzheng Chen, Sicong Leng, Yuming Jiang, Hang Zhang, Xin Li, et al. Videollama 3: Frontier multimodal foundation models for image and video understanding. arXiv preprint arXiv:2501.13106, 2025. 2

[49] Hang Zhang, Xin Li, and Lidong Bing. Video-llama: An instruction-tuned audio-visual language model for video understanding. arXiv preprint arXiv:2306.02858, 2023. 2, 6

[50] Haoji Zhang, Yiqin Wang, Yansong Tang, Yong Liu, Jiashi Feng, Jifeng Dai, and Xiaojie Jin. Flash-vstream: Memory-based real-time understanding for long video streams. arXiv preprint arXiv:2406.08085, 2024. 3, 6

[51] Haoji Zhang, Yiqin Wang, Yansong Tang, Yong Liu, Jiashi Feng, and Xiaojie Jin. Flash-vstream: Efficient real-time understanding for long video streams. arXiv preprint arXiv:2506.23825, 2025. 3

[52] Pan Zhang, Xiaoyi Dong, Yuhang Zang, Yuhang Cao, Rui Qian, Lin Chen, Qipeng Guo, Haodong Duan, Bin Wang, Linke Ouyang, et al. Internlm-xcomposer-2.5: A versatile large vision language model supporting long-contextual input and output. arXiv preprint arXiv:2407.03320, 2024. 6

[53] Peiyuan Zhang, Kaichen Zhang, Bo Li, Guangtao Zeng, Jingkang Yang, Yuanhan Zhang, Ziyue Wang, Haoran Tan, Chunyuan Li, and Ziwei Liu. Long context transfer from language to vision. arXiv preprint arXiv:2406.16852, 2024. 6

[54] Ruohong Zhang, Liangke Gui, Zhiqing Sun, Yihao Feng, Keyang Xu, Yuanhan Zhang, Di Fu, Chunyuan Li, Alexander G Hauptmann, Yonatan Bisk, et al. Direct preference optimization of video large multimodal models from language model reward. In Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 694–717, 2025. 6

[55] Yuanhan Zhang, Jinming Wu, Wei Li, Bo Li, Zejun Ma, Ziwei Liu, and Chunyuan Li. Video instruction tuning with synthetic data, 2024. URL https://arxiv.org/abs/2410.02713, 17. 2, 6

[56] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, et al. Qwen3 embedding: Advancing text embedding and reranking through foundation models. arXiv preprint arXiv:2506.05176, 2025. 6

[57] Zicheng Zhao, Kangyu Wang, Shijie Li, Rui Qian, Weiyao Lin, and Huabin Liu. Cogstream: Context-guided streaming video question answering. arXiv preprint arXiv:2506.10516, 2025. 3