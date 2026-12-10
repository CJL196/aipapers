# VIDEOSEARCH-R1：通过软查询细化实现迭代式视频检索与推理

李瑞贤$^{1*}$，崔成$^{1*}$，高道焕$^{2*}$，金钟夏$^{2}$，以及金贤宇·J.$^{1\dagger}$ $^{1}$ 韩国科学技术院，大田广域市，韩国 {seohyunlee, choisw0823, hyunwoojkim}@kaist.ac.kr $^{2}$ 韩国大学，首尔特别市，韩国 {ikodoh, jonghakim}@korea.ac.kr

摘要。随着视频语料库在规模和任务复杂性上的不断扩展，从大规模语料库中检索相关视频（视频间推理），并在检索到的内容中执行细粒度的、由查询条件驱动的任务（如时间定位）（视频内推理），对方法的需求日益增长。然而，现有方法通常将检索视为预处理步骤；因此，当初始检索失败时，缺乏细化搜索的机制，导致后续细粒度视频内推理失败。此外，尽管近期的智能体框架推动了视频理解的发展，但它们通常假设与查询相关的视频已经给定，仅专注于视频内推理任务。为了解决这些局限性，我们提出了 VIDEOSEARCH-R1，这是一个用于迭代式视频检索和推理的智能体框架，通过与视频搜索引擎进行多轮交互来实现。具体而言，我们引入了软查询优化（Soft Query Refinement, SQR），在连续潜在空间中优化搜索查询词元，而不是在离散文本空间中重写查询，从而实现更高效、更细粒度的调整。SQR 及其推理过程使用组相对策略优化（Group Relative Policy Optimization, GRPO）进行训练，并由源自检索任务和下游任务的任务级奖励信号引导。在此基础上，VIDEOSEARCH-R1 在视频语料库时刻检索（Video Corpus Moment Retrieval, VCMR）的三个数据集上实现了最先进的性能，能够从大规模语料库中迭代检索视频，优化搜索查询，并在检索到的内容中执行精确的查询条件时间定位。我们的分析表明，SQR 能有效优化原始查询，且相比显式的文本级查询优化，所需的生成词元显著减少。代码和模型检查点已在 mlvlab.github.io/VideoSearch-R1 公开。关键词：强化学习 · 智能体人工智能 · 视频检索

## 1 引言

随着大规模视频语料库的快速增长，近期研究主要集中在如何根据用户查询高效且准确地检索相关视频 $[8,14,$

![](images/1.jpg)  
Fig. 1: An illustrative example of VIDEOSEARCH-R1. As an agentic AI system, VIDEOSEARCH-R1 enables multi-turn interaction through iterative video retrieval and reasoning, leveraging an external video search engine. This pipeline unifies corpus-level inter-video reasoning (e.g., video retrieval) with intra-video reasoning (e.g., temporal grounding) grounded in the retrieved video.

[15, 19–22, 41, 43]。尽管这些方法通过视频间推理在标准的视频级检索基准上取得了优异性能，但仅定位到正确的视频尚不足以满足实际应用需求。在实践中，用户不仅需要粗粒度的视频间推理，还需要在被检索视频内进行与查询相关的视频内推理。例如，除了识别相关视频外，系统还需进行细粒度推理，如定位描述事件的具体时间戳、提取具有时间依据的证据，或对检索到的视频进行问答处理。

然而，现有管道 $[10, 47, 48]$ 将跨视频检索视为片内推理之前的预处理阶段：跨视频检索模型 $[8, 14, 15, 19–22, 41, 43]$ 针对整个视频语料库优化粗粒度相关性，而片内推理模块 $[3, 5, 11, 35, 44, 45]$ 则在单个视频内部独立运作。因此，此类管道受限于其解耦架构，其中跨视频检索中的失败会传播至后续的片内推理。这些局限性促使在智能体 AI 系统中构建一个迭代式的视频检索与推理框架，其中检索和推理通过交互循环紧密集成。该系统不再将跨视频检索视为一次性预处理步骤，而是自主检索相关视频、动态细化搜索查询，并对检索到的内容执行基于查询条件的片内推理。如图 1 所示，该框架通过多轮交互，实现了大规模视频语料库上的整体跨视频推理以及细粒度的片内推理。

此类智能体范式近期通过检索增强生成（RAG）在自然语言处理领域展现出巨大潜力，其中搜索引擎被视为外部工具 $[1, 13, 16]$。例如，Search-R1 $[13]$ 提出了一种基于强化学习（RL）的框架，使大语言模型（LLM）能够生成搜索查询，并迭代优化查询与推理过程以提供最终答案。受此启发，视频理解领域也涌现出类似工作，将搜索机制与核心视觉-语言模型（VLM）相融合 [23, 29, 41]。具体而言，视频智能体框架整合了对象追踪器、OCR 模型、时间定位器和视频描述器等外部工具，以促进长视频理解；在此类场景中，模型往往难以在海量视觉词元中识别出显著的视觉线索。然而，与显式检索外部知识的文本智能体系统不同，大多数现有视频智能体框架隐含地假设与查询相关的视频已知，即跳过了视频检索阶段。尽管在该假设下这些设计行之有效，但当用户期望系统在帧内推理之前从大规模语料库中动态识别并检索相关视频时，此类设计便显得次优。

为此，我们提出了 VIDEOSEARCH-R1，这是一个智能体框架，集成视频搜索引擎，通过多轮交互执行迭代式视频检索与推理。该框架迭代地检索候选视频、验证查询-视频匹配度、优化搜索查询，并执行视频内推理。在查询优化方面，不同于显式的文本级查询优化（即硬查询优化），我们引入了软查询优化（Soft Query Refinement, SQR），其在连续潜在空间中生成查询表示，从而实现更高效且细粒度的优化。软查询被附加到原始查询之后以指导后续检索，并通过组相对策略优化（Group Relative Policy Optimization, GRPO）[30] 与推理过程联合优化，以最大化任务级奖励。我们在视频语料库时刻检索（Video Corpus Moment Retrieval, VCMR）[4] 任务上训练和评估了 VIDEOSEARCH-R1，该任务要求模型首先根据文本查询从语料库中检索相关视频，随后进行时间定位，以预测检索视频中与查询最对应的时刻戳。VIDEOSEARCH-R1 在 ActivityNet-FIG、Charades-FIG 和 DiDeMo-FIG 三个 VCMR 基准测试的跨视频检索和视频内时间定位任务上均取得了最先进的性能。我们的深入分析表明，提出的 SQR 能有效优化原始查询以提升检索性能，同时相比硬查询优化所需生成的词元数量显著减少。综上所述，我们的贡献主要体现在三个方面：第一，我们提出了 VIDEOSEARCH-R1，这是一种用于迭代式视频检索与推理的智能体框架。它通过视频搜索引擎迭代检索候选视频，验证查询-视频匹配度，优化搜索查询，并通过多轮交互执行视频内推理。第二，我们引入了软查询优化（SQR），它在连续潜在空间中生成软查询词元以实现细粒度优化，同时相比硬查询优化所需的生成词元更少。通过在 VIDEOSEARCH-R1 中联合优化跨视频检索和视频内推理，它在视频检索和时间定位的三个 VCMR 基准测试上均取得了最先进的性能。

## 2 相关工作

视频检索与重排序。视频检索 $[8, 14, 15, 19–22, 41, 43]$ 是一项多模态任务，旨在根据文本查询检索最相关的视频。早期方法 $[8,21,22,41,43]$ 通常基于 CLIP $[28]$，通过独立的编码器对视频和文本进行编码，并在共享嵌入空间中利用余弦相似度对候选项进行排序。尽管效率较高，但由于缺乏跨模态交互，这种双编码器范式主要捕获的是粗粒度的对齐信息。为解决这一局限性，近期方法利用视觉语言模型（VLMs）$[14,15,20,36,39]$ 来建模细粒度的跨模态交互，并通过针对每个查询对固定的 Top-K 候选视频集进行重排序来提升检索性能。

智能体AI的多轮推理。智能体AI中的多轮推理范式因其作为解决复杂分析问题的一种有效策略而近期备受关注$[12,31,37,46]$。在此设定中，诸如工具调用或文档检索等中间动作会被动态确定，以逐步优化解决方案。该框架在视频理解领域也展现出潜力，其中多轮推理有助于解读复杂的时序依赖关系和长程事件$[23,24,40]$。此外，近期研究采用包括GRPO$[30]$在内的强化学习（RL）方法，以实现推理轨迹的优化，并使中间决策更好地与下游目标对齐$[13,26,27,38,49,50]$。在本工作中，我们引入了VIDEOSEARCH-R1，它通过多轮交互迭代地检索相关视频、细化查询、验证查询-视频的对齐性，并执行视频内推理。大语言模型中的软推理。最近的研究探索了软推理，旨在通过更新连续潜在状态来编码中间计算过程，同时最小化长篇文本生成，从而降低显式文本级思维链（chain-of-thought）的开销$[9,17,32–34,42]$。例如，Coconut$[9]$利用大语言模型的最终隐藏状态作为推理状态的紧凑表示。基于这一研究方向，我们将软推理的概念扩展至查询细化以增强视频检索，并提出了软查询细化（SQR）。

## 3 方法

我们提出了一种视频智能体模型 VIDEOSEARCH-R1，这是一种迭代式的视频检索与推理框架，能够自主检索视频、验证查询与视频的匹配度、优化搜索查询，并执行片内推理。此外，我们还引入了软查询优化（Soft Query Refinement, SQR）方法，该方法直接在连续潜在空间中生成查询表示，从而实现高效且细粒度的调整。首先，我们对 VIDEOSEARCH-R1 进行概述，随后详细介绍其训练和推理流程。

## 3.1 VIDEOSEARCH-R1 与软查询优化

给定用户查询，VIDEOSEARCH-R1 通过调用外部搜索引擎迭代地检索候选视频并验证其与查询的相关性。令 $t \geq 1$ 表示迭代式视频检索与推理循环的当前轮次，初始轮次由原始用户查询 $q_{1}$ 初始化。在第 $t$ 轮，VIDEOSEARCH-R1 使用查询 $q_{t}$ 调用视频搜索引擎 $R$（一种跨模态密集嵌入检索器，即 Qwen3-VL-Embedding-2B [18]）。该搜索引擎基于全局相似度从视频库 $\mathcal{V}$ 中返回排名最高的候选视频 $v_{t}$，具体公式为：

![](images/2.jpg)  
Fig. 2: Comparison between hard query refinement and our Soft Query Refinement (SQR). SQR generates soft query tokens to perform fine-grained adjustments to the original query representation. In SQR, the soft query tokens are trained using the InfoNCE objective $L_{ret}$ , which provides richer discriminative supervision than the standard next-token prediction used in hard query refinement.

$$
v _ {t} = \mathcal {R} (q _ {t}) = \underset {v \in \mathcal {V}} {\arg \max} f (q _ {t}) ^ {\top} f (v),\tag{1}
$$

其中 $f$ 表示视频搜索引擎 $R$ 的编码器。然而，视频级检索无法保证与查询的细粒度语义对齐。为了通过迭代视频检索和推理在轮次 $t$ 中优化检索结果，VIDEOSEARCH-R1 在推理过程中执行验证步骤。给定当前查询 $q_{t}$ 和检索到的视频 $v_{t}$，模型评估视频内容是否满足预期的时序语义，并生成匹配指示符 $y_{t}^{ret} \in \{'match', 'not match'\}$，表示 $v_{t}$ 是否与 $q_{t}$ 对齐，同时输出相应的中间推理轨迹 $r_{t}$。

若检索结果被判定为不匹配（即 $y_{t}^{ret} = 'not match'$），模型将执行软查询重构（SQR），自回归地生成固定数量的软查询词元 $q_{t}^{soft} \in R^{N \times D}$ 作为连续潜在嵌入，其中 $N$ 为软查询词元的数量，$D$ 为隐藏层维度。具体而言，在自回归解码过程中，对应于先前生成的词元的隐藏状态通过线性层进行投影，并直接用作下一个词元的输入嵌入。在生成 $N$ 个软查询词元 $q_{t}^{soft}$ 后，将其附加到原始查询 $q_{1}$ 以形成下一轮的细化查询，定义为 $q_{t+1} = [q_{1} \| q_{t}^{soft}]$ 。随后使用该细化查询重新调用搜索引擎。如图 2 所示，与基于显式文本级重写硬查询细化的方法（图 2a）不同，SQR 能够在生成更少词元的同时实现对查询表示更细粒度的调整（图 2b）。这一迭代检索与推理过程持续至第 $k$ 轮，此时要么识别出有效匹配项，要么达到预定义的最大轮数 $T$。当识别出有效匹配项时（即 $y_{t}^{ret} = 'match'$），模型进入视频内推理阶段，以预测检索视频中与查询相关片段的精确时间边界 $y^{time}$（即开始和结束时间戳）。若在允许的迭代次数内未找到有效匹配项，则该回合被视为失败案例。整体框架如图 3 所示，每轮交互的模板如表 1 所示。

![](images/3.jpg)  
Fig. 3: Iterative video retrieval and reasoning of VIDEOSEARCH-R1. Given an initial query $q_{1}$ , VIDEOSEARCH-R1 retrieves the top-1 video from a corpus via a video search engine and performs verification, producing a reasoning trace $r_t$ and a matching decision $y_{t}^{\mathrm{ret}}$ . If $y_{t}^{\mathrm{ret}} = \text{not match}'$ , the model performs SQR by generating soft query tokens $q_{t}^{\mathrm{soft}} \in \mathbb{R}^{N \times D}$ to construct a refined query $q_{t+1} = [q_1 \| q_t^{\mathrm{soft}}]$ . If matched, the model conducts temporal grounding to predict the start and end timestamps $y^{\mathrm{time}}$ .

## 3.2 训练流程

为优化迭代式视频检索与推理框架，我们采用在视频推理模型中广泛使用的标准两阶段训练流程 $[6,7,49]$ 。在第一阶段，我们执行监督微调（SFT），以结构化推理模板初始化 VIDEOSearch-R1，并鼓励生成具有意义的软查询词元，从而提升视频检索性能。第二阶段通过 GRPO $[30]$ 应用基于强化学习的策略优化，使模型能够探索多样化的推理轨迹并强化高奖励行为，进而同时提升跨视频检索的准确性和视频内推理的质量。我们将此训练范式实例化应用于视频语料库时刻检索（VCMR）任务，该任务自然契合我们的统一目标：给定文本查询，模型需首先从大规模语料库中检索相关视频，随后预测所检索视频中与查询最匹配的精确时间边界。第一阶段：SFT 冷启动。在 SFT 阶段，我们以 Qwen3-VL-2B-Instruct [2] 为基座初始化 VIDEOSEARCH-R1，并训练其遵循结构化推理模式，同时在迭代式视频检索与推理流水线中发展软查询生成能力。具体而言，我们对推理轨迹 $r$ 以及两个输出变量 $y^{ret}$ 和 $y^{time}$ 进行监督学习，分别对应于查询-视频匹配验证和精确时间戳预测。推理轨迹和输出变量通过以下目标函数进行优化：

$$
\mathcal {L} _ {\mathrm{verif}} = - \log P (r, y ^ {\mathrm{ret}} | q, v), \mathcal {L} _ {\mathrm{time}} = - \log P (y ^ {\mathrm{time}} | q, v, r, y ^ {\mathrm{ret}}).\tag{2}
$$

为了获得推理轨迹 r 的高质量思维链（CoT）标注，我们利用了一个强大的视觉语言模型 Qwen3-VL-30B-A3B-Thinking [2]。我们

Table 1: Template of a single turn within the multi-turn interaction of VIDEOSEARCH-R1. This process iterates until either the maximum number of turns is reached or the model verifies that the retrieved video matches the query.

系统提示：你是一个视频检索助手。你的任务是根据用户查询对检索到的视频进行分析。在<think>...</think>内，逐步比较查询要求与视频中可见的证据。判断视频中是否出现符合查询的场景，并确定其发生的具体时间范围。如果视频中出现了符合查询的场景，请严格按照以下格式输出：<think>...</think><answer>matched</answer> <start>...</start> <end>...</end><REFINE>。即使匹配成功，你也必须在末尾附加特殊标记<REFINE>，以允许进一步的潜在优化。如果视频中未出现符合查询的场景，请严格输出：<answer>not matched</answer><REFINE>。在此情况下，必须附加特殊标记以启动潜在的查询更新。你必须在输出的最末尾始终附加特殊标记<REFINE>。不要编造超出可见内容的细节。<think>... </think>内的内容需简洁明了。不要输出指定标签之外的任何内容。

```txt
User: [user query], [retrieved video]

Assistant (match): <think>...</think><answer>matched</answer>
<start>...</start><end>...</end><REFINE>

Assistant (mismatch): <think>...</think><answer>not matched</answer>
<REFINE>
```

从 VCMR 数据集中采样 2K 个查询-视频对，其中包含 1K 个正例（即搜索引擎检索到正确视频的情况）和 1K 个负例（即检索失败的情况）。对于正例（匹配）查询-视频对，模型被训练以生成两部分内容：一是解释查询与检索视频之间的语义对齐关系 $L_{verif}$ ，二是为真实时间边界提供依据 $L_{time}$ 。对于负例对，仅对 $L_{verif}$ 施加监督信号，促使模型解释查询与视频之间的语义不匹配。随后，模型通过软查询生成（soft query generation）优化查询，并在下一轮重新调用搜索引擎。尽管思维链（CoT）轨迹可以直接基于真实标注的查询-视频对进行标注，但软查询词元缺乏显式监督。为解决这一问题，我们采用基于 InfoNCE [25] 的对比目标对软查询进行优化，如图 2b 所示。具体而言，在模型自回归生成 $N$ 个软查询词元 $q^{\mathrm{soft}}$ 后，将这些词元追加至原始查询中，并在搜索引擎的嵌入空间中优化这些词元，使其与真实视频 $v$ 的相似度最大化，同时与负样本视频 $\mathcal{V}^{\mathrm{neg}}$ 的相似度最小化，其形式化为：

$$
\mathcal {L} _ {\mathrm{ret}} = - \log \left(\frac {\exp \Big (f \big ([ q _ {1} \| q ^ {\mathrm{soft}} ] \big) ^ {\top} f (v) \Big)}{\exp \big (f ([ q _ {1} \| q ^ {\mathrm{soft}} ]) ^ {\top} f (v) \big) + \sum_ {v ^ {-} \in \mathcal {V} ^ {\mathrm{neg}}} \exp \big (f ([ q _ {1} \| q ^ {\mathrm{soft}} ]) ^ {\top} f (v ^ {-}) \big)}\right)\tag{3}
$$

通过式 (3) 显式地融入负视频信息，这一对比目标为 SQR（短查询推理）提供了比用于训练硬查询优化的传统下一个词元预测更丰富、更具判别性的监督信号。因此，整体 SFT（监督微调）目标定义如下：

$$
\mathcal {L} _ {\mathrm{SFT}} = \mathcal {L} _ {\mathrm{verif}} + \mathcal {L} _ {\mathrm{ret}} + \mathbb {1} _ {y ^ {\mathrm{ret}} = \text { `match`}} (\mathcal {L} _ {\mathrm{time}}).\tag{4}
$$

第二阶段：通过 GRPO 进行训练。在模型获得结构化推理模式和软查询生成能力后，我们进入第二阶段，使用 GRPO 对模型进行优化。尽管 SFT 提供了稳定的初始化，但它并未显式地优化检索与推理之间的交互作用。因此，我们采用强化学习来探索更优的推理轨迹和更有效的查询细化策略。为了使策略优化与交错框架的目标保持一致，我们设计了四种互补的奖励信号：格式、验证、检索和时间定位。

格式奖励 $R^{format}$ 鼓励模型遵循预定义的推理结构和软查询结构，强制执行对表 1 中模板的合规性，该模板反映了迭代式视频检索与推理过程。如果模型输出严格遵循所需格式（例如，推理过程包含在 `<think>...<think>` 中，匹配结果包含在 `<answer>...</answer>` 中，预测的时间戳分别包含在 `<start>...</start>` 和 `<end>...</end>` 中），则赋予奖励 1；否则为 0。验证奖励 $R^{verif}$ 监督查询-视频匹配的验证过程。如果模型正确判断视频是否与查询匹配，则赋予奖励 1；否则为 0。为了在强化学习（RL）期间监督软查询词元，我们复用微调（SFT）阶段的检索损失 $L_{ret}$，并将相应的奖励定义为 $R^{ret} = \exp(-L_{\text{ret}})$，以鼓励提升检索性能。最后，时间定位奖励 $R^{time}$ 通过直接计算预测时间戳与真实时间戳之间的交并比（IoU），促进在检索内容内实现精确的时刻定位，从而增强片内推理质量。总体而言，第 i 个样本的最终奖励定义如下：

$$
R _ {i} = R _ {i} ^ {\mathrm{format}} + R _ {i} ^ {\mathrm{verif}} + R _ {i} ^ {\mathrm{ret}} + \mathbb {1} _ {y ^ {\mathrm{ret}} = \mathrm{match}}, (R _ {i} ^ {\mathrm{time}}).\tag{5}
$$

然后通过归一化每组内的奖励来计算优势 $A_{i}$：

$$
A _ {i} = \frac {R _ {i} - \mathrm{mean} (\{R _ {j} \})}{\mathrm{std} (\{R _ {j} \})}.\tag{6}
$$

我们采用 GRPO 作为强化学习算法来训练 VIDEOSEARCH-R1，在跨视频检索和片内推理过程中传播奖励信号，从而实现对迭代式视频检索与推理的整体优化。

## 3.3 通过多轮交互进行推理

VIDEOSEARCH-R1 通过迭代视频检索与推理执行多轮交互，该过程包含外部视频搜索、检索视频验证、软查询优化以及选定视频内的时间定位。在每一轮中，模型首先基于原始查询评估当前查询与检索视频之间的语义对齐程度。若识别出不匹配，则生成 N 个软查询词元（soft query tokens），并将这些词元追加到原始查询嵌入序列中，输入至视频搜索引擎 R。搜索引擎随后根据优化后的查询对候选视频进行重新排序，并返回排名第一的视频。新检索到的视频将被纳入上下文，用于后续的验证步骤。此多轮交互过程将持续进行，直至模型验证出正确匹配并生成最终的时间定位预测，或者达到最大检索轮数 T；若达到最大轮数仍未成功，则该回合被视为失败。

## 4 实验

基准与数据集。为了评估 VIDEOSEARCH-R1 在跨视频检索和片内推理方面的联合能力，我们采用了 recently 引入的视频语料库时刻检索（Video Corpus Moment Retrieval, VCMR）任务 [4]，这是一个针对语料库级时间定位的挑战性基准。VCMR 要求模型首先从语料库中检索出与给定文本查询相关的视频（视频检索），然后在检索到的视频中定位查询的精确起始和结束时间戳（时间定位）。我们在三个 VCMR 基准上进行了实验：ActivityNet-FIG、DiDeMo-FIG 和 Charades-FIG。 评估指标。我们报告了 VCMR 及其子任务视频检索（VR）的性能。对于 VR，我们采用召回率@K（Recall@K, R@K），其中 $K \in \{1, 5, 10, 100\}$。对于 VCMR，我们使用不同时间交并比（IoU）阈值下的 R@K 来评估端到端性能，具体 IoU $\in \{0.3, 0.5, 0.7\}$（记为 IoU/R@1）。如果模型识别出了真实标注视频，且预测的时间跨度与真实标注时间跨度的 IoU 超过指定阈值，则判定预测正确。若未能检索到正确的视频，则 VCMR 指标的得分为零。此外，我们通过测量预测“匹配”或“不匹配”的准确率来评估验证（VER）性能。

实现细节。我们采用 Qwen3-VL-Embedding-2B [18] 作为视频搜索引擎，该引擎能够根据文本查询从大规模视频语料库中检索出排名最高的视频（top-1）。VIDEOSEARCH-R1 基于 Qwen3-VL-2B-Instruct [2] 进行微调。在训练过程中，通过将视频以 1 FPS 的频率采样至最多 64 帧，将视觉词元（visual tokens）的总数设置为 4,096。我们使用 N = 8 个软查询词元（soft query tokens）。在第一阶段（监督微调 SFT），我们使用 AdamW 优化器，学习率为 2e-5，在每个数据集上对 2K 个样本进行 2K 步的微调。在第二阶段（强化学习 RL），我们从 SFT 的检查点初始化模型，并使用 AdamW 进行优化，学习率为 5e-7，权重衰减为 0.01，最大梯度范数为 1.0。我们将 KL 散度系数设置为 $\beta = 0.01$，推演规模（rollout size）设置为 G = 8，解码温度设置为 1.0。我们将最大推理轮次设置为 T = 2。基线方法。为了确保公平比较，我们引入了两个基于相同主干视觉语言模型（VLM）Qwen3-VL-2B-Instruct [2] 且参数量相同的基线模型。第一个基线使用零样本（ZS）模型，第二个基线则在与 VIDEOSEARCH-R1 相同的训练数据集上进行微调（FT）。微调后的基线模型被训练用于直接预测检索到的视频是否与查询匹配，并估计其时间边界，但它不生成用于细化的软查询词元。我们还应用了与 VIDEOSEARCH-R1 相同的多轮推理流程。具体而言，如果模型判定 top-1 检索到的视频与查询不匹配，它将依次评估由搜索引擎返回的 top-2、top-3 及后续候选视频。

Table 2: Results on VCMR, VER, and VR.

<table><tr><td rowspan="2">Dataset</td><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td rowspan="4">Charades-FIG</td><td>CONQUER [10]</td><td>-</td><td>1.2</td><td>0.7</td><td>-</td><td>2.8</td><td>9.0</td><td>14.1</td><td>51.7</td></tr><tr><td>SQuiDNet [47]</td><td>-</td><td>2.6</td><td>0.9</td><td>-</td><td>11.7</td><td>33.9</td><td>44.0</td><td>51.7</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>12.2</td><td>7.2</td><td>2.9</td><td>30.0</td><td rowspan="2">21.6</td><td rowspan="2">41.8</td><td rowspan="2">51.5</td><td rowspan="2">84.2</td></tr><tr><td>Qwen3-VL-2B (FT)</td><td>12.9</td><td>10.4</td><td>7.2</td><td>74.7</td></tr><tr><td></td><td>VIDEOSEARCH-R1</td><td>16.5</td><td>13.4</td><td>8.2</td><td>75.7</td><td>24.6</td><td>42.9</td><td>52.2</td><td>84.7</td></tr><tr><td rowspan="4">DiDeMo-FIG</td><td>CONQUER [10]</td><td>-</td><td>5.5</td><td>3.7</td><td>-</td><td>14.8</td><td>40.4</td><td>54.0</td><td>91.5</td></tr><tr><td>SQuiDNet [47]</td><td>-</td><td>2.9</td><td>0.5</td><td>-</td><td>16.9</td><td>44.6</td><td>59.3</td><td>91.5</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td rowspan="2">54.8</td><td rowspan="2">79.3</td><td rowspan="2">85.6</td><td rowspan="2">97.0</td></tr><tr><td>Qwen3-VL-2B (FT)</td><td>23.6</td><td>22.1</td><td>16.7</td><td>73.1</td></tr><tr><td></td><td>VIDEOSEARCH-R1</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr><tr><td rowspan="4">ActivityNet-FIG</td><td>CONQUER [10]</td><td>-</td><td>3.0</td><td>1.6</td><td>-</td><td>13.5</td><td>36.4</td><td>50.0</td><td>89.3</td></tr><tr><td>SQuiDNet [47]</td><td>-</td><td>4.7</td><td>2.1</td><td>-</td><td>32.6</td><td>79.9</td><td>87.9</td><td>89.3</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>17.2</td><td>10.1</td><td>5.8</td><td>63.0</td><td rowspan="2">55.1</td><td rowspan="2">78.8</td><td rowspan="2">86.7</td><td rowspan="2">98.1</td></tr><tr><td>Qwen3-VL-2B (FT)</td><td>29.1</td><td>19.2</td><td>11.4</td><td>83.1</td></tr><tr><td></td><td>VIDEOSEARCH-R1</td><td>33.8</td><td>22.3</td><td>12.3</td><td>83.3</td><td>61.1</td><td>81.7</td><td>88.5</td><td>98.4</td></tr></table>

## 4.1 主要结果

在表2中，我们在Charades-FIG、DiDeMo-FIG和ActivityNet-FIG数据集上评估了VIDEOSEARCH-R1。Qwen3-VL-2B（ZS）和Qwen3-VL-2B（FT）取得了相同的视频检索（VR）结果，因为这两个基线模型在多轮推理过程中均未更新查询表示。相比之下，VIDEOSEARCH-R1通过结构化查询重构（SQR）迭代优化查询表示，在使用相同搜索引擎的情况下显著提升了VR性能。例如，在ActivityNet-FIG上，R@1提升了6.0，突显了在多轮交互中对查询进行迭代优化的重要性。此外，VIDEOSEARCH-R1在验证准确率（VER）以及时空定位任务中的视频到片段匹配（VCMR）方面均大幅优于零样本和微调基线。值得注意的是，与Qwen3-VL-2B（FT）相比，VIDEOSEARCH-R1在DiDeMo-FIG上的R@1提升了9.7（原文表述“improves 0.3/R@1 by 9.7”疑为笔误或特定指标缩写，按常规理解应指R@1提升9.7）。这些结果证明了在基于智能体的框架内，通过基于强化学习的策略学习联合优化检索与推理的有效性。

## 4.2 消融实验

训练阶段的影响。如表3所示，与零样本模型相比，SFT冷启动（第1阶段）通过强制遵循规定的推理模板并赋予模型基本的SQR能力，奠定了坚实的基础，从而显著提升了VR任务上的R@1指标。然而，在VCMR任务的时序定位方面，提升幅度有限。相比之下，第2阶段（SFT + RL）在应用GRPO后取得了显著改善。这种差异表明，尽管SFT主要增强了结构化的推理模式，但在提升真实的时序推理能力方面效果较弱，而后者通过后续的强化学习训练得到了进一步强化。

Table 3: Ablation studies of training stages on DiDeMo-FIG.

<table><tr><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td></tr><tr><td>VIDEOSEARCH-R1 (Stage1)</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>VIDEOSEARCH-R1 (Stage1 + Stage2)</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

Table 4: Ablation studies of reward design on DiDeMo-FIG.

<table><tr><td rowspan="2">Stage</td><td colspan="3">Rewards</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td> $R^{\text{ret}}$ </td><td> $R^{\text{verif}}$ </td><td> $R^{\text{time}}$ </td><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Stage 1</td><td></td><td></td><td></td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>Stage 1 + Stage 2</td><td>✓</td><td></td><td></td><td>18.6</td><td>17.3</td><td>13.0</td><td>65.0</td><td>58.0</td><td>81.4</td><td>87.4</td><td>97.5</td></tr><tr><td>Stage 1 + Stage 2</td><td>✓</td><td>✓</td><td></td><td>19.3</td><td>17.3</td><td>13.3</td><td>75.0</td><td>59.7</td><td>82.6</td><td>88.3</td><td>97.7</td></tr><tr><td>Stage 1 + Stage 2</td><td>✓</td><td>✓</td><td>✓</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

对奖励设计的消融实验。为了考察强化学习阶段各奖励信号的独立贡献，我们在表4中对 $R^{ret}$ 、$R^{verif}$ 和 $R^{time}$ 进行了消融研究。首先，引入检索奖励 $R^{ret}$ 提升了 VR 性能，表明该信号促使 SQR 生成与相应视频嵌入对齐程度更高的查询表示。此外，加入验证奖励 $R^{verif}$ 增强了模型评估检索视频与查询之间语义一致性的能力，从而显著提高了验证准确率并带来了更可靠的检索决策。最后，添加时间定位奖励 $R^{time}$ 通过促进更精确的推理和边界预测，显著改善了时间定位性能，但在 VER 和 VR 上略有权衡。总体而言，这些结果表明，每个奖励组件针对迭代式检索-推理流程的不同阶段，而它们的组合实现了在结构格式化、检索对齐、验证可靠性以及细粒度时间定位方面的整体优化。

## 4.3 分析

SQR 分析。我们首先通过考察检索性能随软查询词元数量增加的变化，对 SQR 进行深入分析。如图 4 所示，随着附加软查询词元的增多，平均 R@1 持续提升，这表明软查询词元逐步细化了原始查询。图 6 展示了一个定性示例：随着软词元被添加到原始查询中，真值视频的排名逐渐提升。在没有软查询词元的情况下，视频搜索引擎检索到的是错误视频（视频 1），仅捕捉到粗略概念“一位女士在梳头”。随着引入更多软词元，检索结果开始捕捉视频 2 中更具体的属性，如“金发”和“由人梳理”。最终，在使用八个软词元后，搜索引擎通过进一步捕捉上下文“浅蓝色墙壁”，成功将真值视频（视频 3）以排名第一的位置检索出来。这些发现表明，SQR 能有效引导连续查询表示向目标视频嵌入靠拢，从而提升检索精度，并为片内时间定位奠定坚实基础。

![](images/4.jpg)

![](images/5.jpg)  
Fig. 5: Effect of multi-turn inference. The performance on VCMR saturates at T = 3.

Fig. 4: Effect of the number of soft tokens. R@1 is computed over samples with refined queries.  
![](images/6.jpg)

![](images/7.jpg)  
Fig. 6: Changes in the retrieved video as the number of soft tokens increases. The rank of the ground-truth video gradually improves as soft tokens are appended, capturing increasingly fine-grained semantics.

为了进一步分析连续潜在空间细化的必要性，我们将 SQR 与基于显式文本级查询细化的硬查询细化（HQR）进行了比较。如表 5 所示，与 HQR 带来的 3.7 提升相比，SQR 在 VR 任务中将 R@1 提升了 7.2。这表明，直接优化连续的查询表示能够实现比依赖离散查询细化更精细的调整。此外，HQR 生成的细化查询显著更长且更为冗长（平均 26.8 个词元），而 SQR 仅需八个软查询词元即可实现更优越的性能。图 7 提供了一个定性示例：在该示例中，HQR 检索到了错误的视频，而 SQR 仅使用八个潜在词元便成功细化了查询表示并检索到了正确的视频。值得注意的是，即使应用了 HQR，搜索引擎在排名第一位仍返回了错误的视频。我们推测，HQR 生成的较长重写查询引入了语义噪声，这可能会混淆那些依赖跨模态嵌入相似度而非具备强大指令遵循能力的视频搜索引擎。相比之下，SQR 直接在连续的嵌入空间中运行，使得仅用少量潜在词元即可对查询表示进行更精确的调整。总体而言，这些结果表明，与 HQR 相比，SQR 以更高效和精确的方式细化查询嵌入，从而在显著提升检索性能的同时，大幅减少了所需生成的词元数量。

Table 5: Quantitative results of hard query refinement (HQR) and our soft query refinement (SQR) on ActivityNet-FIG

<table><tr><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td><td rowspan="2"># tokens</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>17.2</td><td>10.1</td><td>5.8</td><td>63.0</td><td>55.1</td><td>78.8</td><td>86.7</td><td>98.1</td><td>-</td></tr><tr><td>VIDEOSEARCH-R1 + HQR</td><td>33.2</td><td>22.3</td><td>11.9</td><td>82.2</td><td>57.6</td><td>77.2</td><td>85.4</td><td>97.8</td><td>26.8</td></tr><tr><td>VIDEOSEARCH-R1 + SQR</td><td>33.8</td><td>22.3</td><td>12.3</td><td>83.3</td><td>61.1</td><td>81.7</td><td>88.5</td><td>98.4</td><td>8.0</td></tr></table>

多轮推理的影响。图5展示了随着推理轮次增加的性能变化趋势。我们观察到从第一轮到第二轮性能有明显提升，之后当T = 3时性能趋于饱和。这表明少量的精炼轮次足以在计算效率与检索精度之间实现有效平衡。

定性结果。最后，我们在图 1 中展示了一个定性案例研究，以说明 VIDEOSEARCH-R1 的多轮推理过程。针对关于“一名身穿深灰色 T 恤的男子在室内给黑色鞋子涂润肤露”的文本查询，t = 1 时的初始检索返回了一个排名靠前的候选视频，该视频仅存在表面视觉相似性（例如，男子给鞋子涂润肤露），但未能捕捉到详细的语义信息。在验证阶段，模型识别出这一差异，并生成了中间推理轨迹以解释缺失的语义线索（例如，指出该男子身穿浅灰色 T 恤，处于室外环境，且背景中没有木门或挂画），从而正确预测了“不匹配”决策并生成 <REFINE> 标记。基于此不匹配情况，模型通过 SQR 生成软查询标记。当在 t = 2 时重新调用搜索引擎时，优化后的查询表示成功将真实标注数据（ground-truth）视频提升至排名第 1，而该视频此前排名第 14。在确认匹配（‘match’）后，模型准确地定位了目标时刻（起始：0.0s，结束：9.86s），IoU 为 0.89。该示例展示了我们迭代式检索与推理框架的自我修正能力，即通过潜在空间中的查询优化解决早期的检索错误，随后进行细粒度的时序推理。

![](images/8.jpg)  
Fig. 7: Qualitative comparison between SQR and HQR.

## 5 结论

本文提出 VIDEOSEARCH-R1，一种将视频间检索与视频内推理统一于迭代多轮循环中的智能体框架。该模型自主检索候选视频，验证其与用户意图的语义对齐程度，优化搜索查询，并基于检索内容进行推理。此外，我们提出软查询优化（Soft Query Refinement, SQR），这是一种在连续潜在空间中进行查询优化的机制，替代了显式的词元级重写。通过避免冗长的文本重写，SQR 以显著更少的生成词元实现高效且细粒度的查询调整。借助强化学习训练，VIDEOSEARCH-R1 在 VCMR 数据集上取得了最先进的性能，证明了这种迭代检索-推理流水线为复杂的大规模视频理解提供了稳健、具备自我修正能力的基础架构。

致谢

本研究得到了韩国科学与信息通信技术部（MSIT）InnoCORE 项目（AI Meta-Scientist，项目编号 N10260110，资助比例 30%）、韩国政府资助的电子与电信研究所（ETRI）拨款（项目编号 26ZR1200，“自主视觉增强与扩展技术研究”，资助比例 30%），以及韩国政府（MSIT）资助的信息通信技术规划与评价院（IITP）拨款（项目编号 RS-2024-00443251，“精准安全的 multimodal、multilingual 个性化 AI 导师”，资助比例 40%）的支持。

## References

1. Asai, A., Wu, Z., Wang, Y., Sil, A., Hajishirzi, H.: Self-rag: Learning to retrieve, generate, and critique through self-reflection. In: ICLR (2024)

2. Bai, S., Cai, Y., Chen, R., Chen, K., Chen, X., Cheng, Z., Deng, L., Ding, W., Gao, C., Ge, C., et al.: Qwen3-vl technical report. arXiv preprint arXiv:2511.21631 (2025)

3. Cao, Z., Zhang, B., Du, H., Yu, X., Li, X., Wang, S.: Flashvtg: Feature layering and adaptive score handling network for video temporal grounding. In: WACV (2025)

4. Chen, H., Wang, X., Chen, H., Zhang, Z., Feng, W., Huang, B., Jia, J., Zhu, W.: Verified: A video corpus moment retrieval benchmark for fine-grained video understanding. In: NeurIPS (2024)

5. Cheng, Z., Leng, S., Zhang, H., Xin, Y., Li, X., Chen, G., Zhu, Y., Zhang, W., Luo, Z., Zhao, D., et al.: Videollama 2: Advancing spatial-temporal modeling and audio understanding in video-llms. arXiv preprint arXiv:2406.07476 (2024)

6. Feng, K., Gong, K., Li, B., Guo, Z., Wang, Y., Peng, T., Wu, J., Zhang, X., Wang, B., Yue, X.: Video-r1: Reinforcing video reasoning in mllms. In: NeurIPS (2025)

7. Feng, K., Zhang, M., Li, H., Fan, K., Chen, S., Jiang, Y., Zheng, D., Sun, P., Zhang, Y., Sun, H., et al.: Onethinker: All-in-one reasoning model for image and video. arXiv preprint arXiv:2512.03043 (2025)

8. Gorti, S.K., Vouitsis, N., Ma, J., Golestan, K., Volkovs, M., Garg, A., Yu, G.: X-pool: Cross-modal language-video attention for text-video retrieval. In: CVPR (2022)

9. Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., Tian, Y.: Training large language models to reason in a continuous latent space. In: COLM (2025)

10. Hou, Z., Ngo, C.W., Chan, W.K.: Conquer: Contextual query-aware ranking for video corpus moment retrieval. In: ACM MM (2021)

11. Huang, B., Wang, X., Chen, H., Song, Z., Zhu, W.: Vtimellm: Empower llm to grasp video moments. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 14271–14280 (2024)

12. Jain, C., Wu, Y., Zeng, Y., Liu, J., Dai, S., Shao, Z., Wu, Q., Wang, H.: Simpledoc: Multi-modal document understanding with dual-cue page retrieval and iterative refinement. In: EMNLP (2025)

13. Jin, B., Zeng, H., Yue, Z., Yoon, J., Arik, S., Wang, D., Zamani, H., Han, J.: Search-r1: Training llms to reason and leverage search engines with reinforcement learning. In: COLM (2025)

14. Ko, D., Lee, J.S., Choi, M., Meng, Z., Kim, H.J.: Bidirectional likelihood estimation with multi-modal large language models for text-video retrieval. In: ICCV (2025)

15. Lee, J.S., Ko, B., Cho, J., Lee, H., Byun, J., Kim, H.J.: Captioning for text-video retrieval via dual-group direct preference optimization. In: EMNLP Findings (2025)

16. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.t., Rocktäschel, T., et al.: Retrieval-augmented generation for knowledge-intensive nlp tasks. NeurIPS (2020)

17. Li, B., Sun, X., Liu, J., Wang, Z., Wu, J., Yu, X., Chen, H., Barsoum, E., Chen, M., Liu, Z.: Latent visual reasoning. In: ICLR (2026)

18. Li, M., Zhang, Y., Long, D., Chen, K., Song, S., Bai, S., Yang, Z., Xie, P., Yang, A., Liu, D., et al.: Qwen3-vl-embedding and qwen3-vl-reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. arXiv preprint arXiv:2601.04720 (2026)

19. Lin, S.C., Lee, C., Shoeybi, M., Lin, J., Catanzaro, B., Ping, W.: Mm-embed: Universal multimodal retrieval with multimodal llms. In: ICLR (2025)

20. Liu, Y., Zhang, Y., Cai, J., Jiang, X., Hu, Y., Yao, J., Wang, Y., Xie, W.: Lamra: Large multimodal model as your advanced retrieval assistant. In: CVPR (2025)

21. Liu, Y., Xiong, P., Xu, L., Cao, S., Jin, Q.: Ts2-net: Token shift and selection transformer for text-video retrieval. In: ECCV (2022)

22. Luo, H., Ji, L., Zhong, M., Chen, Y., Lei, W., Duan, N., Li, T.: Clip4clip: An empirical study of clip for end to end video clip retrieval. arXiv preprint arXiv:2104.08860 (2021)

23. Luo, Y., Zheng, X., Li, G., Yin, S., Lin, H., Fu, C., Huang, J., Ji, J., Chao, F., Luo, J., et al.: Video-rag: Visually-aligned retrieval-augmented long video comprehension. In: NeurIPS (2025)

24. Min, J., Buch, S., Nagrani, A., Cho, M., Schmid, C.: Morevqa: Exploring modular reasoning models for video question answering. In: CVPR (2024)

25. Oord, A.v.d., Li, Y., Vinyals, O.: Representation learning with contrastive predictive coding. arXiv preprint arXiv:1807.03748 (2018)

26. Park, J., Na, J., Kim, J., Kim, H.J.: Deepvideo-r1: Video reinforcement fine-tuning via difficulty-aware regressive grupo. In: NeurIPS (2025)

27. Peiyuan, F., He, Y., Huang, G., Lin, Y., Zhang, H., Zhang, Y., Li, H.: Agile: A novel reinforcement learning framework of llm agents. NeurIPS (2024)

28. Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models from natural language supervision. In: ICML (2021)

29. Ren, X., Xu, L., Xia, L., Wang, S., Yin, D., Huang, C.: Videorag: Retrieval-augmented generation with extreme long-context videos. arXiv preprint arXiv:2502.01549 (2025)

30. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al.: Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300 (2024)

31. Shen, Y., Song, K., Tan, X., Li, D., Lu, W., Zhuang, Y.: Hugginggpt: Solving ai tasks with chatgpt and its friends in hugging face. NeurIPS (2023)

32. Su, D., Zhu, H., Xu, Y., Jiao, J., Tian, Y., Zheng, Q.: Token assorted: Mixing latent and text tokens for improved language model reasoning. In: ICML (2025)

33. Sun, G., Hua, H., Wang, J., Luo, J., Dianat, S., RABBANI, M., Rao, R., Tao, Z.: Latent chain-of-thought for visual reasoning. In: NeurIPS (2025)

34. Tan, W., Li, J., Ju, J., Luo, Z., Song, R., Luan, J.: Think silently, think fast: Dynamic latent compression of llm reasoning chains. In: NeurIPS (2025)

35. Wang, C., Feng, K., Chen, D., Wang, Z., Li, Z., Gao, S., Meng, M., Zhou, X., Zhang, M., Shang, Y., et al.: Adatooler-v: Adaptive tool-use for images and videos. arXiv preprint arXiv:2512.16918 (2025)

36. Wang, P., Bai, S., Tan, S., Wang, S., Fan, Z., Bai, J., Chen, K., Liu, X., Wang, J., Ge, W., et al.: Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191 (2024)

37. Wang, Q., Ding, R., Chen, Z., Wu, W., Wang, S., Xie, P., Zhao, F.: Vidorag: Visual document retrieval-augmented generation via dynamic iterative reasoning agents. In: EMNLP (2025)

38. Wang, Q., Ding, R., Zeng, Y., Chen, Z., Chen, L., Wang, S., Xie, P., Huang, F., Zhao, F.: Vrag-rl: Empower vision-perception-based rag for visually rich information understanding via iterative reasoning with reinforcement learning. In: NeurIPS (2025)

39. Wang, Y., Li, K., Li, X., Yu, J., He, Y., Chen, G., Pei, B., Zheng, R., Wang, Z., Shi, Y., et al.: Internvideo2: Scaling foundation models for multimodal video understanding. In: ECCV (2024)

40. Wang, Z., Yu, S., Stengel-Eskin, E., Yoon, J., Cheng, F., Bertasius, G., Bansal, M.: Videotree: Adaptive tree-based video representation for llm reasoning on long videos. In: CVPR (2025)

41. Wu, W., Luo, H., Fang, B., Wang, J., Ouyang, W.: Cap4video: What can auxiliary captions do for text-video retrieval? In: CVPR (2023)

42. Xu, Y., Guo, X., Zeng, Z., Miao, C.: Softcot: Soft chain-of-thought for efficient reasoning with llms. In: ACL (2025)

43. Xue, H., Sun, Y., Liu, B., Fu, J., Song, R., Li, H., Luo, J.: Clip-vip: Adapting pre-trained image-text model to video-language representation alignment. arXiv preprint arXiv:2209.06430 (2022)

44. Yan, Z., Li, X., He, Y., Yue, Z., Zeng, X., Wang, Y., Qiao, Y., Wang, L., Wang, Y.: Videochat-r1.5: Visual test-time scaling to reinforce multimodal reasoning by iterative perception. In: NeurIPS (2025)

45. Yang, A., Nagrani, A., Seo, P.H., Miech, A., Pont-Tuset, J., Laptev, I., Sivic, J., Schmid, C.: Vid2seq: Large-scale pretraining of a visual language model for dense video captioning. In: CVPR (2023)

46. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K.R., Cao, Y.: React: Synergizing reasoning and acting in language models. In: ICLR (2023)

47. Yoon, S., Hong, J.W., Yoon, E., Kim, D., Kim, J., Yoon, H.S., Yoo, C.D.: Selective query-guided debiasing for video corpus moment retrieval. In: ECCV (2022)

48. Zhang, H., Sun, A., Jing, W., Nan, G., Zhen, L., Zhou, J.T., Goh, R.S.M.: Video corpus moment retrieval with contrastive learning. In: SIGIR (2021)

49. Zhang, H., Gu, X., Li, J., Ma, C., Bai, S., Zhang, C., Zhang, B., Zhou, Z., He, D., Tang, Y.: Thinking with videos: Multimodal tool-augmented reinforcement learning for long video reasoning. In: CVPR (2026)

50. Zhou, Y., He, Y., Su, Y., Han, S., Jang, J., Bertasius, G., Bansal, M., Yao, H.: Reagent-v: A reward-driven multi-agent framework for video understanding. In: NeurIPS (2025)

# VIDEOSEARCH-R1: Iterative Video Retrieval and Reasoning via Soft Query Refinement (Supplement)

Seohyun Lee $^{1*}$ , Seoung Choi $^{1*}$ , Dohwan Ko $^{2*}$ , Jongha Kim $^{2}$ , and Hyunwoo J. Kim $^{1\dagger}$

$^{1}$ KAIST, Daejeon, Republic of Korea
{seohyunlee, choisw0823, hyunwoojkim}@kaist.ac.kr $^{2}$ Korea University, Seoul, Republic of Korea
{ikodoh, jonghakim}@korea.ac.kr

The supplement is organized into the following sections:

S1: Effect of the InfoNCE objective in Stage 1.

S2: Additional analysis on Hard Query Refinement.

S3: Effect of scaling Stage 1 training data.

S4–S5: Scaling analyses on the video search engine and SQR.

S6: Implementation details for HQR training.

S7: Cross-dataset generalization analysis.

S8: Cross-task evaluation on VideoQA.

S9: Qualitative comparison between HQR and SQR.

## S1 Effect of InfoNCE objective in Stage 1

We analyze the efficacy of the InfoNCE retrieval objective used in Stage 1. To isolate its contribution, we ablate the InfoNCE objective from Stage 1 while keeping the rest of the training pipeline unchanged. Table 1 shows the results. We find that removing InfoNCE causes a noticeable drop in retrieval tasks, especially VR, and thereby also degrades VCMR performance. These results suggest that retrieval-aware representation learning during the cold-start stage provides a stronger initialization for Stage 2 optimization. As a result, policy refinement can build on a better-aligned retrieval space.

## S2 Analysis on Hard Query Refinement (baseline)

In this section, we provide a deeper analysis of Hard Query Refinement (HQR) to support our main motivation to develop Soft Query Refinement (SQR). We hypothesize that HQR in video retrieval is relatively less effective than SQR, especially when the ground-truth video is NOT available to the model. In other words, simply using a larger or more powerful reasoning model may not be sufficient to improve the video retrieval performance (or reliably recover the target video). To this end, we scale the query refiner from 2B to 8B in a simple retrieval-retry setting. When the initial top-1 retrieval is incorrect, the model rewrites the query and re-issues the retrieval. As shown in Table 2, retrieval performance generally improves with model size, but the gains are modest and quickly saturate. This result suggests that scaling reasoning capacity alone is insufficient to resolve the ambiguity of HQR.

Table 1: Effect of removing InfoNCE loss during Stage 1.

<table><tr><td rowspan="2">Method</td><td>InfoNCE</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td></td><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>VideoSearch-R1(Stage 1)</td><td>×</td><td>19.6</td><td>17.7</td><td>12.4</td><td>66.7</td><td>55.6</td><td>78.2</td><td>84.9</td><td>96.7</td></tr><tr><td>VideoSearch-R1(Stage 1)</td><td>√</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>VideoSearch-R1(Stage 1 + Stage2)</td><td>×</td><td>31.2</td><td>28.4</td><td>17.6</td><td>74.4</td><td>56.3</td><td>78.6</td><td>84.9</td><td>96.7</td></tr><tr><td>VideoSearch-R1(Stage 1 + Stage2)</td><td>√</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

![](images/9.jpg)  
Fig. 1: Illustration of three HQR methods.

We next examine which form of HQR is most effective for recovering the rank of the ground-truth video. To this end, we compare several HQR variants on retrieval failures, where refinement is triggered only when the initially retrieved video is incorrect. Figure 1 illustrates the differences among the three variants in how they refine the original query. HQR-Rewrite allows the model to freely rewrite the query in order to retrieve the correct video. HQR-Aug preserves the original query and appends an additional refinement. HQR-InstructionAug explicitly distinguishes visually matched aspects from missing ones, instructing the model to suppress the former and emphasize the latter.

As shown in Fig. 2, HQR-InstructionAug achieves the best performance among the HQR variants. This result suggests that effective hard query refinement is not simply a matter of rewriting the query from scratch, but of selectively redistributing semantic emphasis toward the missing aspects of the target video. In many failure cases, the retriever appears to overemphasize only part of the query, causing the ground-truth video to be ranked lower. In such cases, guiding the model to downweight the already matched aspects and up-weight the missing ones is often sufficient to recover the target video. Based on this observation, we adopt HQR-InstructionAug as the default HQR design in our experiments, as it provides the strongest hard-refinement baseline among the variants we tested. Notably, even this optimized HQR setting yields only limited gains. SQR outperforms HQR not simply because the HQR baseline is less optimized, but because hard rewriting itself remains challenging when the model cannot directly access the target video. Implementation details for the HQR setup are provided in Sec. S6.

Table 2: Effect of HQR module scale in the retrieval-retry setting. We scale the Qwen3-VL [3] rewriter from 2B to 8B. Ours denotes VIDEOSEARCH-R1 with a 2B rewriter.

<table><tr><td>Model</td><td>Size</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td colspan="6">ActivityNet</td></tr><tr><td rowspan="3">Qwen3-VL</td><td>2B</td><td>54.8</td><td>77.6</td><td>85.4</td><td>97.4</td></tr><tr><td>4B</td><td>54.9</td><td>76.6</td><td>84.3</td><td>97.0</td></tr><tr><td>8B</td><td>55.3</td><td>78.4</td><td>86.2</td><td>98.0</td></tr><tr><td>Ours</td><td>2B</td><td>61.1</td><td>81.7</td><td>88.5</td><td>98.4</td></tr><tr><td colspan="6">Charades</td></tr><tr><td rowspan="3">Qwen3-VL</td><td>2B</td><td>21.7</td><td>41.5</td><td>51.2</td><td>83.6</td></tr><tr><td>4B</td><td>21.8</td><td>39.1</td><td>48.2</td><td>81.8</td></tr><tr><td>8B</td><td>22.2</td><td>41.5</td><td>50.8</td><td>84.0</td></tr><tr><td>Ours</td><td>2B</td><td>24.6</td><td>42.9</td><td>52.2</td><td>84.7</td></tr><tr><td colspan="6">DiDeMo</td></tr><tr><td rowspan="3">Qwen3-VL</td><td>2B</td><td>55.5</td><td>78.8</td><td>85.2</td><td>96.6</td></tr><tr><td>4B</td><td>55.3</td><td>76.9</td><td>83.1</td><td>95.9</td></tr><tr><td>8B</td><td>55.6</td><td>79.2</td><td>85.6</td><td>97.0</td></tr><tr><td>Ours</td><td>2B</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td></tr></table>

![](images/10.jpg)  
Fig. 2: Effect of query refinement methods on initially mismatched queries. Evaluated with Qwen3-VL-Embedding-2B [3] and Qwen3-VL-Embedding-8B [3].

Table 3: Effect of scaling Stage 1 training data.

<table><tr><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td><td>#S1 Train</td><td>#S2 Train</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td><td></td><td></td></tr><tr><td>Qwen3-VL-2B [1] (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td><td>-</td><td>-</td></tr><tr><td>VideoSearch-R1 (Stage 1)</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td><td>2K</td><td>-</td></tr><tr><td>VideoSearch-R1 (Stage 1)</td><td>22.5</td><td>20.7</td><td>14.8</td><td>70.4</td><td>58.0</td><td>80.9</td><td>87.3</td><td>97.7</td><td>22.3K</td><td>-</td></tr><tr><td>VideoSearch-R1 (Stage 1 + Stage 2)</td><td>33.3</td><td>30.2</td><td>19.7</td><td>74.6</td><td>59.0</td><td>82.0</td><td>87.8</td><td>97.5</td><td>2K</td><td>22.3K</td></tr></table>

## S3 Analysis of Scaling Stage 1 Training Data

We investigate whether the performance gain by Stage 2 can be obtained simply by increasing the scale of the dataset in Stage 1 by a factor of 10. We compare the

Table 4: Scaling up Video Search Engine size on DiDeMo-FIG.

<table><tr><td rowspan="2">Video Search Engine Size</td><td rowspan="2">Method</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td rowspan="2">2B</td><td>Qwen3-VL-2B [1] (ZS)</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td></tr><tr><td>VideoSearch-R1(Stage1)</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td rowspan="2">8B</td><td>Qwen3-VL-2B [1] (ZS)</td><td>23.6</td><td>11.6</td><td>4.5</td><td>65.9</td><td>61.3</td><td>84.5</td><td>90.0</td><td>98.0</td></tr><tr><td>VideoSearch-R1(Stage1)</td><td>26.0</td><td>24.0</td><td>17.4</td><td>70.0</td><td>63.5</td><td>84.3</td><td>90.0</td><td>98.3</td></tr></table>

VideoSearch-R1 pipeline in Table 3 obtained by increasing the amount of Stage 1 training data. Concretely, we generate additional synthetic reasoning data with Qwen3-VL-30B [1], matching the volume of data used in Stage 2, and use them to augment Stage 1 training. Scaling Stage 1 with additional synthetic reasoning data yields a stronger supervised baseline. However, it does not recover the gains of Stage 2. Stage 1 relies on supervised imitation and InfoNCE, requiring the model to learn retrieval, temporal grounding, and answer generation jointly. Moreover, even when the reasoning traces are generated by a much stronger model, they are not guaranteed to induce behaviors that jointly improve retrieval and temporal grounding. By contrast, Stage 2 uses reward-based optimization to let the model discover such behaviors directly from task-level signals, rather than relying solely on imitation of provided reasoning traces.

## S4 Effect of Scaling the Video Search Engine

We investigate whether the limited effectiveness of HQR is due to the video search engine not adequately responding to textual refinement instructions. For this analysis, we scale the search engine from Qwen3-VL-Embedding-2B [3] to Qwen3-VL-Embedding-8B [3] and evaluate both zero-shot retrieval and Stage 1 training. Table 4 shows that the 8B search engine is substantially stronger than the 2B model across zero-shot retrieval and Stage 1 evaluation. While query refinement remains beneficial even with the stronger 8B search engine, Fig. 2 shows that scaling the search engine does not qualitatively change the behavior of HQR, and the gains from hard query refinement remain limited. These observations suggest that improving the video search engine alone is insufficient to fully address the limitation of HQR, which further motivates our use of soft query refinement.

## S5 Effect of Scaling the SQR Module

We next examine the effect of scaling the SQR module. As shown in Table 5, scaling the SQR module from 2B to 4B consistently improves performance across VCMR, VER, and VR. These results indicate that increasing the capacity of the soft refinement module improves the overall retrieval pipeline. While the advantage of the 4B model is less evident in the zero-shot setting, likely because it behaves more conservatively, the improvement becomes much clearer after task-specific training. This suggests that the larger SQR module learns a more effective refinement policy, leading to stronger overall performance.

Table 5: Effect of scaling the VideoSearch-R1 on DiDeMo-FIG.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Size</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td rowspan="2">Qwen3-VL [1](ZS)</td><td>2B</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td rowspan="2">54.8</td><td rowspan="2">79.3</td><td rowspan="2">85.6</td><td rowspan="2">97.0</td></tr><tr><td>4B</td><td>16.6</td><td>9.5</td><td>4.0</td><td>69.2</td></tr><tr><td rowspan="2">VideoSearch-R1 (Stage1)</td><td>2B</td><td>20.4</td><td>18.7</td><td>14.0</td><td>66.0</td><td>57.4</td><td>80.6</td><td>86.8</td><td>97.3</td></tr><tr><td>4B</td><td>27.2</td><td>25.3</td><td>19.0</td><td>73.7</td><td>58.6</td><td>80.6</td><td>87.2</td><td>97.9</td></tr></table>

Table 6: Cross-dataset generalization performance. VideoSearch-R1 is trained on one dataset and evaluated on another without target-dataset fine-tuning.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Train</td><td rowspan="2">Test</td><td colspan="3">VCMR</td><td>VER</td><td colspan="4">VR</td></tr><tr><td>0.3/R@1</td><td>0.5/R@1</td><td>0.7/R@1</td><td>Acc</td><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>-</td><td>DiDeMo-FIG</td><td>22.0</td><td>10.6</td><td>4.0</td><td>62.8</td><td>54.8</td><td>79.3</td><td>85.6</td><td>97.0</td></tr><tr><td>VideoSearch-R1</td><td>Charades-FIG</td><td>DiDeMo-FIG</td><td>26.1</td><td>17.3</td><td>7.1</td><td>65.8</td><td>57.2</td><td>80.4</td><td>86.6</td><td>97.0</td></tr><tr><td>Qwen3-VL-2B (ZS)</td><td>-</td><td>Charades-FIG</td><td>12.2</td><td>7.2</td><td>2.9</td><td>30.0</td><td>21.6</td><td>41.8</td><td>51.5</td><td>84.2</td></tr><tr><td>VideoSearch-R1</td><td>DiDeMo-FIG</td><td>Charades-FIG</td><td>15.1</td><td>9.3</td><td>4.0</td><td>51.3</td><td>23.4</td><td>43.6</td><td>53.4</td><td>84.9</td></tr></table>

## S6 Implementation Details for HQR Training

As discussed in Sec. S2, HQR lacks a unique ground-truth rewritten query for supervision. Instead, we rely on the hard-query rewriting scheme that achieved the strongest retrieval improvement in our analysis. Using Qwen3-VL-30B [1], we generate refined queries with reasoning path and use them as cold-start targets for HQR training. For a fair comparison, we keep the overall training setup identical to SQR, except that HQR uses explicit textual query rewrites instead of soft query tokens. In Stage 1, the InfoNCE objective used in SQR is not available for HQR, since the refinement is produced in discrete text space. We therefore use supervised fine-tuning with next-token prediction on the constructed rewrite targets. We use the same reasoning, verification, and grounding supervision as in SQR. In Stage 2, we follow the same GRPO reward design and hyperparameter setting as in SQR. Retrieval rewards are computed in the same way, except that retrieval is performed with the rewritten text query in HQR rather than with soft query tokens as in SQR.

## S7 Cross-dataset Generalization

VideoSearch-R1 learns transferable query refinement rather than relying only on dataset-specific retrieval patterns. To evaluate cross-dataset transfer, we train VideoSearch-R1 on one video corpus and evaluate it on another corpus without target-dataset fine-tuning. As shown in Table 6, VideoSearch-R1 consistently improves over the zero-shot Qwen3-VL-2B baseline in both transfer directions. Notably, it improves VCMR 0.5/R@1 from 10.6 to 17.3 when transferring from Charades-FIG to DiDeMo-FIG, and from 7.2 to 9.3 when transferring from DiDeMo-FIG to Charades-FIG. The corresponding gains in VR further indicate that the refinement policy remains effective across different video corpora. These results suggest that VideoSearch-R1 does not merely memorize corpus-specific biases, but transfers its iterative verification and refinement behavior across datasets. Instead, VideoSearch-R1 can transfer its iterative verification and refinement behavior across different video corpora.

Table 7: Cross-task evaluation on IntentQA. We report VideoQA accuracy and video retrieval performance.

<table><tr><td rowspan="2">Method</td><td rowspan="2" colspan="2">Size VQA Acc.</td><td colspan="4">VR</td></tr><tr><td>R@1</td><td>R@5</td><td>R@10</td><td>R@100</td></tr><tr><td>Qwen3-VL [1]</td><td>2B</td><td>39.4</td><td>29.5</td><td>49.7</td><td>59.9</td><td>88.0</td></tr><tr><td>VideoSearch-R1</td><td>2B</td><td> $\mathbf{57.3} \uparrow 17.9$ </td><td> $\mathbf{34.2} \uparrow 4.7$ </td><td> $\mathbf{55.4} \uparrow 5.7$ </td><td> $\mathbf{65.0} \uparrow 5.1$ </td><td> $\mathbf{92.1} \uparrow 4.1$ </td></tr></table>

## S8 Cross-task Evaluation: VideoQA

VideoSearch-R1 extends beyond temporal grounding to retrieval-conditioned VideoQA. To evaluate whether the proposed iterative retrieval-and-reasoning framework can transfer to a different intra-video reasoning task, we conduct an additional evaluation on IntentQA $[2]$ . In this setting, the model first retrieves a relevant video from the corpus and then answers the given question based on the retrieved content. As shown in Table 7, VideoSearch-R1 improves VideoQA accuracy from 39.4 to 57.3 over the Qwen3-VL-2B baseline. It also improves retrieval performance, increasing VR R@1 from 29.5 to 34.2 and R@100 from 88.0 to 92.1. These results suggest that the learned verification and query refinement policy can benefit retrieval-conditioned video reasoning beyond temporal grounding.

In the crowd, a woman with a short ponytail suddenly rises and maintains her gaze towards the stage. Focus on short ponytail in crowd when retrieve query

![](images/11.jpg)

## S9 Comparison between HQR and SQR: A Case Study

## Video Search Engine

## Hard Query Refine (Best among candidates)

In the crowd, a woman with a short ponytail suddenly rises and maintains her gaze towards the stage.

![](images/12.jpg)  
Present : Crowd, Stage, Woman with short ponytail
Missing : Gazing stage in crowd

![](images/13.jpg)  
Present : Stage, Woman in crowd
Missing : Woman with short ponytail

![](images/14.jpg)  
Present : Suddenly rising woman with short ponytail gazing stage in crowd

![](images/15.jpg)

![](images/16.jpg)  
Present : Crowd, Woman with short ponytail
Missing : Gazing stage in crowd

![](images/17.jpg)  
Present : Stage, Woman with ponytail in crowd
Missing : Woman with short ponytail, Gazing stage in crowd, Suddenly rising  
Present : Crowd, Stage, Woman in crowd
Missing : Woman with short ponytail

![](images/18.jpg)  
Present : Stage, Woman in crowd
Missing : Woman with short ponytail,
Gazing stage in crowd

![](images/19.jpg)  
Present : Crowd, Stage, Woman with short ponytail
Missing : Gazing stage in crowd

![](images/20.jpg)  
Present : Crowd, Stage, Woman with short ponytail
Missing : Gazing stage in crowd

![](images/21.jpg)  
Present : Stage, Woman in crowd
Missing : Woman with short ponytail

![](images/22.jpg)

![](images/23.jpg)  
Present : Crowd, Woman with short ponytail
Missing : Gazing stage in crowd  
Present : Crowd, Stage, Woman in crowd
Missing : Woman with short ponytail

![](images/24.jpg)

![](images/25.jpg)

![](images/26.jpg)  
GT Video Rank : 8  
GT Video Rank : 7  
GT Video Rank : 1

Fig. 3: Qualitative comparison between SQR and HQR.

![](images/27.jpg)  
Fig. 4: Qualitative comparison between SQR and HQR.

GT Video Rank : 3

![](images/28.jpg)  
Fig. 5: Qualitative comparison between SQR and HQR.

![](images/29.jpg)

## Hard Query Refine (Best among candidates)

## Soft Query Refine

The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/30.jpg)  
Present : Baby stands up
unsupported. Touching with one hand,
Smiling
Missing : Touching bench

![](images/31.jpg)  
Present : Baby stands up unsupported. Touching with one hand, Smiling
Missing : Touching bench

![](images/32.jpg)  
Present : The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/33.jpg)  
Present : The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/34.jpg)  
Present : The baby stands up unsupported, touching the bench with one hand and smiling.

![](images/35.jpg)  
Present : Baby stands up
unsupported. Touching with one hand, ✓
Smiling
Missing : Touching bench ✗

![](images/36.jpg)  
Present : Baby smiling. Touching with one hand.
Missing : Baby stands up unsupported.

![](images/37.jpg)  
Present : Baby smiling. Touching with one hand.
Missing : Baby stands up unsupported.

![](images/38.jpg)  
Present : Baby smiling. Touching with one hand.
Missing : Baby stands up unsupported.

![](images/39.jpg)  
Present : Baby smiling. Touching with one hand
Missing : Baby stands up unsupported.

![](images/40.jpg)

![](images/41.jpg)  
Present : Baby smiling. Touching with one hand
Missing : Baby stands up unsupported.  
Present : Baby smiling. Touching with one hand
Missing : Baby stands up unsupported.

![](images/42.jpg)  
GT Video Rank : 2

![](images/43.jpg)  
GT Video Rank : 2

![](images/44.jpg)  
Present : Baby standing, Baby smiling
Missing : Baby stands up unsupported, Touching bench with one hand
GT Video Rank : 1

Fig. 6: Qualitative comparison between SQR and HQR.

Present : Groom, Priest

Present : Groom, priest.
Missing : Groom's embrace of the priest, Two other individuals present.

Individual 1

![](images/45.jpg)  
Present : Groom, Priest  
Present : Groom, priest.  
Present : Groom's embrace of the priest

![](images/46.jpg)

## Hard Query Refine (Best among candidates)

![](images/47.jpg)  
The camera captures the moment of the groom's embrace of the priest with two other individuals present.

![](images/48.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present

![](images/49.jpg)  
Rank 1 (GT Video)

![](images/50.jpg)  
Present : Groom's embrace of the priest with two other individuals present.

![](images/51.jpg)  
Present : Groom's embrace of the priest with two other individuals present.

![](images/52.jpg)  
Present : Groom's embrace of the priest with two other individuals present.

![](images/53.jpg)

![](images/54.jpg)

![](images/55.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.

![](images/56.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.  
Missing : Groom's embrace of the priest, Two other individuals present.

![](images/57.jpg)

![](images/58.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.

![](images/59.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.

![](images/60.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.  
GT Video Rank : 2

![](images/61.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.  
GT Video Rank : 2

![](images/62.jpg)  
Missing : Groom's embrace of the priest, Two other individuals present.  
GT Video Rank : 1

Fig. 7: Qualitative comparison between SQR and HQR.

## References

1. Bai, S., Cai, Y., Chen, R., Chen, K., Chen, X., Cheng, Z., Deng, L., Ding, W., Gao, C., Ge, C., et al.: Qwen3-vl technical report. arXiv preprint arXiv:2511.21631 (2025)

2. Li, J., Wei, P., Han, W., Fan, L.: Intentqa: Context-aware video intent reasoning. In: CVPR (2023)

3. Li, M., Zhang, Y., Long, D., Chen, K., Song, S., Bai, S., Yang, Z., Xie, P., Yang, A., Liu, D., et al.: Qwen3-vl-embedding and qwen3-vl-reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. arXiv preprint arXiv:2601.04720 (2026)