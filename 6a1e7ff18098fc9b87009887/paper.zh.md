# 关于多模态大语言模型的视频时间定位的综述

吴建龙、刘伟和聂利强均来自中国哈尔滨工业大学深圳校区计算机科学与技术学院（电子邮箱：wujianlong@hit.edu.cn；liuwei030224@gmail.com；nieliqiang@gmail.com）。

###### 摘要

近期在视频时序定位（VTG）领域的进展显著提升了细粒度视频理解，主要得益于多模态大语言模型（MLLMs）。凭借卓越的多模态理解和推理能力，基于MLLM的VTG方法（VTG-MLLMs）逐渐超越了传统的微调方法。它们不仅在性能上具有竞争力，还在零样本、多任务和多领域设置中表现出色。尽管已有关于视频-语言理解的广泛调研，但专门针对VTG-MLLMs的全面评述仍然稀缺。为填补这一空白，本调查通过三维分类法系统性地审视当前关于VTG-MLLMs的研究：1）MLLM的功能角色，强调其架构的重要性；2）训练范式，分析时序推理和任务适应的策略；3）视频特征处理技术，这些技术决定了时空表示的有效性。我们还讨论了基准数据集、评估协议，并总结了经验发现。最后，我们识别了现有的限制并提出了有前景的研究方向。有关更多资源和详细信息，读者可访问我们的仓库 https://github.com/ki-lw/Awesome-MLLMs-for-Video-Temporal-Grounding。

索引词：

视频-语言理解，视频时间定位，细粒度时间理解，视觉-语言模型，大语言模型，多模态学习。

## 1 引言

未修剪视频内容在监控、娱乐和自主系统等领域的迅速增长，催生了对能够进行精确时间理解的系统的迫切需求。现实世界中的应用，包括时刻检索、场景编辑和时序问答，要求不仅准确识别事件的发生，还要精确掌握它们的发生时刻。现有的视频-语言模型主要集中在全局或粗略的视频理解上，使其在需要自然语言描述的事件进行细粒度时间定位的任务中显得不足。为了填补这一能力缺口，视频时间定位（Video Temporal Grounding，VTG）作为一个关键的研究领域应运而生。VTG涉及定位与给定文本查询特定对应的视频片段，从而能够与视频内容进行详细的交互。VTG的核心挑战在于准确对齐复杂的语言语义与时间分布的视觉信息，同时处理视频中的复杂时间关系。如图2所示，VTG涵盖几个紧密相关但截然不同的任务：(a) 视频时刻检索，目标是识别与自然语言描述相匹配的视频片段；(b) 稠密视频字幕生成，要求为多个事件生成时间对齐的字幕；(c) 视频亮点检测，旨在选择与给定查询最相关的片段；(d) 基于时间的视频问答，涉及精确确定回答问题所需的时间证据。这些任务共同定义了当代VTG研究的范围，并突显了复杂时间推理的必要性。尽管已经取得了重大进展，但基于传统深度学习架构的早期VTG方法依然面临显著限制。这包括在视觉和语言模态之间架起语义鸿沟的挑战、对时间上下文建模不足，以及泛化能力有限。之前的方法通常依赖于手动设计的提议生成机制或简单的时间边界回归，这些方法缺乏灵活性和可解释性。最近，大型语言模型（LLMs）及其多模态变种，即多模态大型语言模型（MLLMs）的出现，极大地重塑了视频-语言理解领域。这些模型提供强大的跨模态推理、指令跟随能力和鲁棒的零-shot 泛化，显著增强了有效VTG的潜力。受这些进展的激励，一种快速增长的研究方向，即VTG-MLLMs，开始出现，利用MLLMs来进行时间定位任务。该子领域的迅速演变在图1中有直观的展示，展示了代表性VTG-MLLM方法的时间变迁概览。与传统方法单一依赖视觉主干和任务特定头部不同，VTG-MLLMs利用通用基础设施。

![img-0.jpeg](images/1.jpeg)
Fig. 1: An overview timeline of representative VTG-MLLMs. This timeline is organized according to the initial arXiv release dates of each work, with corresponding conference acceptance details included where applicable.

MLLMs 用于推理时间关系、对齐语义和定位相关视频片段，既可以直接也可以间接。VTG-MLLMs 采用多样的架构策略，部分方法将 MLLMs 作为高层次的语义基础支持者 [29, 30]，而另一些方法则明确用于边界预测 [31, 32]。因此，VTG-MLLM 领域现在涵盖了多种架构创新、训练范式和表示技术 [33, 34, 35]。然而，VTG-MLLM 研究的快速演变和复杂性为导航当前文献带来了挑战。现有的调查研究主要集中在一般的视频语言建模 [36, 37, 38, 39, 40] 或者从 preLLM 视角覆盖 VTG [41, 42, 43, 44]，在系统分析 LLM 时代 VTG 方面留下了显著的空白。为了填补这一空白，我们首次提出了一项专门针对 VTG-MLLMs 的综合性调查，涵盖至 2025 年 5 月的文献。本调查系统地组织了近期发展，识别了新兴技术趋势，并概述了未来的研究机会。具体而言，我们引入了一个结构化的三维分类法： - MLLMs 的功能角色：根据 MLLMs 是否作为辅助下游基础任务的促进者，或直接预测时间边界的执行者进行分类。 - 训练范式：区分预训练、微调和无训练的方法，每种方法在泛化、任务专业化和监督要求方面都有独特的权衡。 - 视频特征处理技术：研究表示和整合视频输入的策略，包括时空词元化和时间建模技术。我们的分类法提供了一种渐进的分析框架，引导读者从 MLLMs 的高层次角色到训练范式，再到视频特征处理方法。通过以这种分层方式构建我们的调查（见图 3），我们旨在提供清晰的结构，推动比较分析，并识别 VTG-MLLMs 中尚待深入探索的途径。本调查的剩余部分组织如下：第二节介绍 VTG-MLLMs 的基础知识，包括 VTG 任务的概述和 MLLMS 背后的基础概念。第三节呈现近期 VTG-MLLM 研究的详细分类法，从 MLLMs 的功能角色、训练范式和视频特征处理策略三个关键维度对方法进行分类。这些类别及其子类型在图 3 中进行了说明。第四节提供基准数据集、评估协议的概述，以及对现有 VTG-MLLMs 的实证结果的比较分析。第五节讨论了开放挑战和未来的研究方向。最后，第六节总结了本调查。

# 2 初步准备

在本节中，我们将概述核心的视觉-语言任务，以及关于多模态大语言模型的基础背景。

# 2.1 视频时序定位

在本调查中，我们全面概述了四个主要的视频时序生成（VTG）任务：视频时刻检索、密集视频字幕生成、视频精彩片段检测和时间基础的视频问答。接下来的各小节中，我们将简要描述每个任务。

# 2.1.1 视频时刻检索

视频时刻检索（MR）[45, 46]，亦称为时间句子定位[47, 48]、视频时刻定位[49, 50]或时间视频定位[27, 51]，旨在根据自然语言查询识别和定位未剪辑视频中的时间片段（见图2 (a)）。该任务是评估视频时序图像理解多模态语言模型（VTG-MLLMs）时序定位能力的最直接和基础的基准。它不仅需要文本描述与特定视频片段的准确对齐，还需能够将视频内容映射到精确的时间边界，测试模型对细粒度时序关系和未剪辑视频语义连贯性的理解能力。

# 2.1.2 稠密视频字幕生成

密集视频字幕（DC）涉及为未经剪辑视频中发生的所有重要事件或动作生成详细的、时间上有基础的描述，以及其对应的开始和结束时间戳（见图2 (b)）。不同于MR，MR旨在根据文本查询定位单一特定时刻，DC通过识别多个事件及其复杂的时间依赖关系来捕获完整的叙事。此任务评估模型理解较长时间上下文和视频中细微交互的能力。此外，DC明确挑战模型处理重叠事件的能力，这是利用大语言模型实现全面细致的视频理解所必需的。输入：在视频中定位文本查询“人正在整理地面”提到的视觉内容。输出：从34.6秒到54.0秒。

![img-1.jpeg](images/2.jpeg)
(a) Video Moment Retrieval Task

从62秒到65秒，切豆腐成方块。从70秒到77秒，将豆腐煮沸。从100秒到113秒，在锅中加热高汤、酱油、味醂和清酒。

![img-2.jpeg](images/3.jpeg)
(b) Dense Video Captioning Task

高亮时间戳为 34、35、36、37、38、39、40、41、42、43、44、45、46、47、48、49、50、51、52、53、54、55、56、57、58、59、60 秒。

![img-3.jpeg](images/4.jpeg)
(c) Video Highlight Detection Task

答案：仔细观察婴儿。 &amp; 相关视频时刻：从 24.5 到 27.9 秒。

![img-4.jpeg](images/5.jpeg)
(d) Temporally Grounded Video Question Answering Task
Fig. 2: Illustration of four core tasks in VTG: video moment retrieval, dense video captioning, video highlight detection, and temporally grounded video question answering. These tasks encompass a range of temporal reasoning challenges, including precise segment localization, multi-event description generation, highlight identification, and time-sensitive question answering, each requiring fine-grained temporal understanding.

# 2.1.3 视频亮点检测

视频高亮检测（HD）旨在识别未修剪视频中与给定文本查询最匹配的关键帧或短片段，通常通过为这些时刻分配重要性或相关性得分来实现。与主要在事件级别操作的MR和DC不同，HD强调帧级精度。该任务评估模型准确定位与文本提示紧密相关的显著视频片段的能力，并评估其上下文重要性。这种细粒度对齐对于需要高时间精度以识别关键事件的应用至关重要。

# 2.1.4 时间相关的视频问答

时间基础的视频问答（GQA），也称为基础视频问答或问题的时间视频定位，扩展了传统视频问答的范畴，不仅要求模型回答问题，还需识别并定位包含相关视觉证据的确切时间区间（见图 2 (d)）。与多模态推理相比，GQA 增加了将时间定位与多模态推理相结合的复杂性。这一任务对于开发可解释的视频问答系统尤为重要，因为它要求文本答案与视频内容中的视觉证据之间建立明确且可解释的联系。

# 2.2 多模态大语言模型

多模态大语言模型（MLLMs）通过集成多模态编码器，如图像编码器、视频编码器和专门的跨模态适配器，扩展了传统的大语言模型（LLMs）。以视频大语言模型（Video-LLM）为例，视频编码器处理一系列降采样帧 $V$，将其转换为视觉词元 $F^v = E_v(V)$。这些视觉词元随后通过视觉适配器进行投影，以与语言模型的嵌入空间对齐，生成对齐的视觉词元 $X^v = Q(F^v)$。与此同时，输入的文本查询 $q$，可能包含指令、提示或其他文本元素，通过文本编码器编码为语言词元 $X^t$。视觉词元和文本词元被串联成一个统一的输入序列 $[X^{v},X^{t}]$，接着由大语言模型处理以生成相应的推理。目前对多模态大语言模型的研究重点在于最大限度地提高利用大语言模型高级能力的效率。初步研究主要集中在设计跨模态适配器，旨在将非语言模态的特征映射到语言模型的语义嵌入空间。Flamingo 作为一个开创性模型，通过门控跨注意力机制集成了视觉和语言模态。随后，BLIP、mPLUG 和 LanguageBind 等各种方法采用了 Q-Former 架构以对齐视觉表示，而 LLaVA 系列模型则引入了多层感知器（MLPs）作为更简单但有效的模态集成连接器。此外，最近的研究提出了轻量化和高效的对齐模块，持续提升性能和模型的紧凑性。除了架构发展，训练策略也是另一个关键研究方向。研究人员编制了大规模多模态预训练数据集，以促进强大而多样的表示学习。指令调优数据集和专门针对思维链推理的特定数据集已被开发，以提升多模态大语言模型的任务理解和泛化能力。此外，LoRA、LISA 和 DoRA 等参数高效的微调方法相继出现，使在不进行广泛再训练的情况下，实现高效的任务特定或领域特定适配成为可能。

## 3 多维度VTG-MLLM分类法

如引言（第1节）所述，我们采用三维分类法来解构VTG-MLLMs的复杂性。本节将深入探讨这一分类的具体内容。我们的分类法（如图3所示），从高层次的架构考虑到细致的处理技术，将通过以下几个维度进行详细探讨： - MLLMs的功能角色（第3.1节）：我们将分析MLLMs的架构定位——作为辅助下游任务的促进者还是直接进行时间预测的执行者——如何塑造其整体设计及对时间感知的影响。 - 训练范式（第3.2节）：本小节将区分预训练、微调和无训练范式。分析将集中于每种策略在泛化能力、任务特定适应性和整体资源需求方面所呈现的固有权衡。 - 视频特征处理技术（第3.3节）：在这里，我们将系统性地审视表示和整合视频输入的多种方法。这包括对令牌预算内的时空令牌化机制的深入分析，以及各种时间建模方法，使模型能够有效处理和推理动态视觉内容。 这一结构化的检视将为我们在后续章节中对VTG-MLLM领域内具体方法论和趋势的详细回顾提供基础。

### 3.1 MLLMs在VTG-MLLMs中的功能角色

多模态大型语言模型（MLLMs）的功能角色表征了它们在视频时序生成（VTG）管道中的架构集成，决定了它们是作为辅助模块促进跨模态理解，还是作为直接进行时间基础推理的核心推理引擎。因此，现有的VTG-MLLMs可以分为两种范式：1）促进者，在这种模式下，MLLMs从视频内容生成结构化文本表示，以支持下游模块；2）执行者，在这种模式下，MLLMs通过集成多模态推理直接进行时间边界预测。

#### 3.1.1 促进者

在促进者角色中，多语言大型模型作为中介，通过将复杂的视频数据转化为结构化文本形式，如图 4 (a) 所示。我们将这一过程形式化为一个条件生成问题：$T=\text{MLLM}_{\text{facilitator}}(V),$ (1) 其中 $V$ 表示输入视频，$T$ 代表生成的文本描述。生成的文本输出可以直接促进数据集构建，或在专用下游模块中作为语义辅助。该范式下出现了两个主要应用领域：数据集构建和专家模块集成。数据集构建：多语言大型模型被广泛应用于合成文本注释，显著提高模型训练和评估的数据集创建与扩展效率。例如，Di 和 Xie *[91]* 利用 Llama2 *[128]* 将 Ego4D *[129]* 中的带时间戳叙述转化为时间上基础的问答对。类似地，Bao 等人 *[100]* 在 VidMorp 中使用 GPT-4o *[130]* 自动生成与视频帧对齐的伪标注句子。其他研究 *[95, 97]* 同样使用了 BLIP-2 *[71]*、LLaVA *[22]* 和 Gemini-1.5 *[131]* 等先进模型来自动化注释过程，并丰富 VTG 任务的数据集。专家模块集成：除了数据集生成，多语言大型模型的文本输出还可以直接用于 VTG 系统，作为基于相似性的基础方法中的语义输入，或通过跨模态集成增强视觉表示的额外信号。例如，Qu 等人 *[29]* 使用 Video-ChatGPT *[132]* 生成多粒度的剪辑标题，促进使用 Sentence-BERT *[133]* 的迭代查询匹配。类似地，Xu 等人 *[94]* 利用 MiniGPT-v2 *[134]* 生成标题，并使用 Baichuan2 *[135]* 进行查询重写，以减少语言偏见。此外，Cai 等人 *[90]* 利用 LLaVA-1.5 *[74]* 生成段落级叙述，并通过跨注意机制 *[14, 17]* 将其与视频特征在时间上对齐，从而增强上下文理解和鲁棒性。总结：促进者框架具有计算效率高、易于部署和固有可扩展性等优势，只需对预训练的多语言大型模型进行最小调整。然而，依赖静态预训练模型存在诸如固有偏见的传播 [136] 和原始训练数据的限制等问题，可能影响文本输出的可靠性和下游性能。此外，现成的多语言大型模型的固定性质固有地限制了其进行复杂时间推理的能力，造成较为复杂的管道设计难以完全解决的性能瓶颈。尽管如此，作为促进者，多语言大型模型仍然在有效的数据集策划中具有重要价值，提供丰富的任务特定数据，这对推动 VTG 研究至关重要。

![img-5.jpeg](images/6.jpeg)
Fig. 3: Taxonomy of VTG-MLLMs, encompassing three primary dimensions: Functional Roles of MLLMs (Facilitators / Executors), Training Paradigms (Pretraining / Fine-Tuning / Training-Free), and Feature Processing Techniques (Visual Features / Temporal Features), each with distinct sub-categories reflecting the diverse strategies employed in this field.

![img-6.jpeg](images/7.jpeg)
(a) MLLMs as Facilitators

![img-7.jpeg](images/8.jpeg)
(b) MLLMs as Executors
Fig. 4: Visualization of the distinct functional roles of MLLMs in VTG-MLLMs. The left panel depicts MLLMs as Facilitators, where they generate textual descriptions from video inputs, serving either as training data for downstream tasks or as auxiliary signals within expert modules. The right panel illustrates MLLMs as Executors, directly processing queries, video content, and temporal information (e.g., timestamps) to produce grounded outputs through a sequence-to-sequence prediction framework.

# 3.1.2 执行器

当作为执行者时，大语言模型直接执行视觉变换生成（VTG）的核心任务，将问题表述为端到端的序列到序列（seq-to-seq）预测挑战。在这种设置中，如图 4(b) 所示，模型同时处理原始视频输入和任务特定的文本提示，以生成时间对齐的输出：

$$
Y = \operatorname {M L L M} _ {\text {e x e c u t o r}} (V, Q, \tau), \tag {2}
$$

其中 $V$ 表示输入的视频流，$Q$ 是文本查询，而 $\tau$ 可选地封装时间先验。输出 $Y$ 表示与视频时间轴对齐的预测答案、时间戳或任务特定的词元。该范式有潜力在生成框架中统一视频理解。然而，它面临一个重大障碍：标准的多模态大语言模型（MLLMs）[59, 132] 经常难以捕捉细粒度的时间依赖性。这一挑战主要源于其视觉编码器将视频视为无序的“特征袋”，从而丢弃了在精确事件定位中至关重要的顺序信息。为解决这些挑战，研究主要集中在两个方向：架构增强和训练优化。 架构增强：架构创新旨在提升 MLLMs 的时间感知和推理能力。这些增强通常涉及修改输入特征处理管道或将时间感知直接集成到 LLM 的内部结构中。一方面的研究专注于在 LLM 处理视频特征之前增强视频特征表示。例如，Momentor [28] 中的方法将显式时间位置编码注入帧级特征，以改善时间定位。Grounded-VideoLLM [34] 采用双流架构分别捕捉空间和时间动态，LLaVA-MR [105] 引入组件以减少冗余并强调关键动态时刻。这些策略旨在为 LLM 提供更丰富的时间上下文，为随后的推理奠定更强的基础。另一种互补方法则修改 LLM 的内部架构或输出机制，以更好地处理时间线索。例如，GeLM [115] 引入灵活的基础标记以检索时间证据，TRACE [31] 增加任务特定解码头以实现结构化时间输出。VideoExpert [125] 集成并行推理和生成模块进行专门处理。类似地，VideoMind [35] 将复杂任务分解为特定角色，如带时间戳解码器的基础标记器和协调它们的规划者，采用了无缝协作的 Chain-of-LoRA 策略。虽然这些方法能显著提升时间理解，但可能会引入权衡，例如增加计算开销或降低通用灵活性。 训练优化：有效的优化策略对赋予 MLLMs 强大的时间理解能力至关重要，使其成为能够执行的执行者。这些策略通常形成综合管道，将新颖的训练课程与时间任务和数据集相结合。一种普遍的方法是多阶段训练框架，例如 VTimeLLM [26] 和 SlowFocus [116]，逐步完善模型的时间定位能力。另一个新兴方向是通过强化学习（RL）进行优化。Time-R1 [124] 专门为时间推理调整了基于 RL 的策略，而 VideoChat-R1 [126] 探索了组相对策略优化（GRPO） [137] 的有效性。为了进一步增强时间感知，许多方法引入显式推理任务。例如，TPE-VLLM [120] 引入了针对边界检测和持续时间推理的新训练目标，改善其对复杂时间关系的处理。所有这些策略的基础是对高质量、时间注释数据集的依赖。例如，来自 TimeChat 的 TimeIT 数据集提供了丰富的时间戳注释，对于指令调优至关重要，而 TimeSuite [33] 则提供了一整套多样化的数据集，以促进更全面的时间学习。 总结：执行者范式代表着统一的、端到端的时间基础设施的关键转变，使 MLLMs 能够在紧密耦合的序列到序列框架内同时处理视频内容和文本查询。这种方法支持灵活的输入和输出格式，捕捉复杂的视觉-文本关联，而无需依赖模块化的级联架构。然而，这种灵活性是有代价的，通常需要大量注释数据集、显著的计算资源和复杂的训练程序。尽管面临这些挑战，执行者方法仍然是推动细粒度视频理解的一个有前景的方向，有潜力通过将更深层次的时间推理集成到多模态模型中来根本重塑该领域。

### 3.2 VTG-MLLMs 的训练范式

基于多模态大型语言模型的功能性差异化，本小节探讨了用于有效视频时间定位的模型适配训练范式。训练方法的选择不仅反映了系统的设计目标，即是构建通用型模型还是特定任务模型，还反映了在监督、资源效率和可扩展性之间的权衡。我们将当前的视频时间定位多模态大型语言模型的方法归类为三种主要范式：预训练、微调和无训练管道。

#### 3.2.1 预训练 VTG-MLLMs

VTG-MLLMs中的预训练旨在通过大规模监督学习为模型赋予强大的时间推理能力。从根本上讲，像大多数生成性多模态方法一样，预训练过程涉及训练模型生成目标输出 $T$，通常包括时间标注，例如事件顺序、时间戳或持续时间，基于输入视频 $V$ 和文本提示 $P$。正式的目标表示为在数据集 $\mathcal{D}$ 上最小化预训练损失：$\mathcal{L}_{\text{pretrain}}=\sum_{(V,T)\in\mathcal{D}}\mathcal{L}_{\text{gen}}(T\mid V,P).$（3）然而，与通用的MLLMs不同，基于预训练的VTG-MLLMs的主要创新不在于架构设计，而在于创建复杂的训练策略和专业的预训练数据集，以针对复杂的时间理解优化公式（3）。我们重点关注该方法的两个关键方面：普遍的预训练策略和高质量的时间数据集。普遍的预训练策略：VTG预训练的基石是多阶段的渐进监督学习流程。如在执行者模型的背景下介绍的（第3.1.2节），该策略基于增量学习的原则，引导模型从粗略理解过渡到细粒度定位。例如，VTimeLLM *[26]*通过其边界感知的三阶段流程来阐明这一点，该流程依次处理特征对齐、指令调优和精确边界优化。同样，SlowFocus *[116]*在其最后的训练阶段整合了混合频率采样，以增强时间分辨率。这种多阶段理念已成为事实上的标准，许多其他模型如TimeMarker *[114]*、GroundingGPT *[109]* 和LLaVA-ST *[113]*采用类似的分层框架，以逐步提升时间感知。尽管多阶段监督仍然是主流，但一波新的研究正在探索创新的改进，旨在提高精度和效率。一个特别突出的方向是强化学习的应用。受到强化学习及像GRPO *[137]*在代码生成和数学等复杂推理领域成功启发，研究人员已开始将这些方法改编用于VTG。强化学习允许直接优化特定任务的指标，如IoU，通过设计一个复合奖励函数来鼓励结构化推理过程和高预测准确性。在这方面的开创性工作中，Time-R1 *[124]*引入了一种以推理为导向的框架，具有新颖的奖励机制；VideoChat-R1 *[126]*进一步提供了利用GRPO的系统探索，而MUSEG *[127]*则通过使推理跨多个分散事件进行解決了单一片段的限制。除此之外，其他新型策略也在不断涌现。例如，Seq2Time *[107]*采用以数据为中心的策略，合成具有自生成时间线索的顺序训练数据，而TimeRefine *[112]*则将时间归根作为一个迭代优化任务，使模型能够自我提高其定位准确性。

高质量时间数据集：高质量、时间标注的多模态数据集对于预训练和指令微调VTG模型至关重要，提供了实现稳健泛化所需的多样化上下文。基于早期的努力，如TimeIT *[27]* 和VTimeLLM *[26]*，后续工作沿着几个关键方向发展。其中一个主要方向旨在增强数据规模和多样性，以实现更有效的预训练。例如，VTG-IT-120K *[108]* 基于TimeIT，加入了来自YT-Temporal-180M *[138]* 的注释，InternVid-G *[32]* 通过段级标题和难负样本丰富了InternVid10M-FLT *[139]* 以实现更精确的标定，Vid-Morp *[100]* 则利用真实视频的伪标签化来扩大数据创建规模。另一个平行方向是开发专门的指令微调数据集，以使模型与复杂的时间推理对齐。Moment-10M *[28]* 从YT-Temporal-1B *[140]* 中抽样，旨在此目的，而E.T. Instruct 164K *[51]* 则通过提供跨九个不同任务的经过筛选的数据集来补充这一点，特别针对多事件和时间敏感场景。更近期，前沿数据集开始通过整合空间维度 *[122]* 或推动时空理解 *[113]* 来拓宽VTG的范围。这些数据集及其他众多贡献 *[33, 34, 124]*，共同凸显了构建更加全面和细致数据资源以应对全方位时间推理挑战的明确轨迹。总结：预训练范式赋予MLLM强大的时间标定能力，支持多样化下游VTG任务的泛化。然而，这种方法也带来了重要挑战，包括训练的高计算成本以及构建大规模高质量时间数据集所需的巨大努力。有效的预训练策略必须谨慎平衡任务复杂性和学习进展，以最大化时间理解，使其成为一个值得持续研究的关键领域。

#### 3.2.2 微调 VTG-MLLMs

与资源密集型的预训练范式（第3.2.1节）相比，微调VTG-MLLMs提供了一种更具计算效率的方法，所需的任务特定数据集较小。在这一范式内的研究可以大致分为两个主要方向：对MLLMs的直接微调和与MLLMs的离线文本化，二者与第3.1节中讨论的功能角色密切相关。 对MLLMs的直接微调：这种方法直接微调通用预训练的MLLMs，同时保持其原始架构，通过任务特定的训练目标将其适配于VTG任务。这些方法通常将VTG重新框定为一个序列到序列的预测问题，利用模型中已经嵌入的上下文理解能力。例如，SeViLA *[102]* 将BLIP-2 *[71]*适配为两个互联的组件——定位器和回答者——战略性地将定位器的输出与回答者相链接，以增强时间精度。类似地，LLaViLo *[103]* 引入轻量级适配器来整合视频-文本特征，利用多目标损失函数实现更精细的时间定位。TGB *[119]*则通过利用CNN提取的光流特征作为低维运动线索，提出了一种独特的方法，在不显著增加模型复杂性的情况下增强时间感知。此外，最近的创新集中于优化BLIP-2以实现细粒度时间理解。值得注意的是，Mr.BLIP *[117]* 探索新颖的多模态输入序列，以提高对事件的时间理解，而LLaVA-MR *[105]* 引入了一种动态词元压缩策略，减少时空特征中的冗余并捕获更细粒度的事件线索。尽管这些方法效率较高，但仍面临灾难性遗忘的挑战 *[141]*。随着模型适应于微调数据，它们常常会丧失预训练期间获得的通用能力，导致在更广泛的视频理解任务上的表现下降。 与MLLMs的离线文本化：另一种微调策略在静态环境中使用MLLMs，将原始视频输入转换为文本描述，随后指导下游模块。这种方法有效地弥补了无结构视觉数据与语言条件学习任务之间的差距，通常整合来自传统VTG方法的组件。例如，GPTSee *[98]* 生成详细的视频描述，随后与文本查询进行匹配以支持时刻定位。EI-VLG *[96]* 结合这些描述作为对比学习框架中的环境线索，精细化候选片段的时间精度。为了解决冗余问题，LMR *[99]* 利用交叉注意力突出查询相关片段，提高上下文对齐。类似地，TEA *[90]* 将这些文本输出与视觉特征整合，以增强语义区分性和时间精度。尽管这种方法可以显著提高时间定位的准确性，但它继承了来自传统VTG方法的某些局限。例如，早期的两阶段匹配方法 *[142, 143]* 通常依赖于预定义的片段边界，限制了全局上下文建模。同时，直接回归方法 *[144, 145]* 可能因注意力偏差而将视觉相似的片段误解为语义相同。相比之下，微调的MLLMs提供了更丰富、更具上下文感知的嵌入，使视觉相似的事件与不同的文本语义对齐，提高整体鲁棒性。 总结：微调VTG-MLLMs提供了预训练和完全无训练方法之间的实际折衷，显著降低了计算开销，同时增强了任务特定的时间对齐。然而，这些方法在本质上是任务优化的，限制了它们在更广泛的视频理解领域的泛化能力。因此，微调模型通常在窄且明确的任务上表现出色，但在更广泛的泛化上则面临挑战——这是未来研究的一个关键挑战。

#### 3.2.3 无需训练的 VTG-MLLMs

无训练的方法代表了时间视频处理中的多语言大模型（VTG-MLLMs）快速发展的新范例，因其低计算开销和零样本特性而显著，消除了对标注监督的需求。这些方法通过利用预训练的基础模型（如 MLLMs 和 LLMs）以及专门的专家工具 *[71, 133, 146]*，绕过了端到端训练的需求，实现了基于推理的管道进行时间定位。虽然它们在结构上与微调方法（第 3.2.2 节）有相似之处，但无训练方法通过用现成模型替代可训练组件而独树一帜，显著减少了对特定任务参数更新的需求。目前的无训练 VTG-MLLMs 通常采用两种主要策略之一：特征相似性匹配和基于 LLM 的推理，这两种策略在利用 MLLM 生成的文本化内容进行时间定位的方式上有所不同。 特征相似性匹配：该策略依赖通过预训练编码器从自然语言查询和文本化视频内容中提取高维语义表示。然后，通过识别与查询 $\mathbf{q}$ 的相似性得分最大化的视频跨度 $s^{*}$ 来实现时间定位，形式化为：$s^{*}=\operatorname*{arg\,max}_{s_{i}\in\mathcal{S}}\text{sim}(E_{Q}(\mathbf{q}),E_{V}(\mathbf{v_{s_{i}}})),$ (4)，其中 $\mathcal{S}=\{s_{1},s_{2},\ldots,s_{N}\}$ 表示候选视频跨度的集合，$E_{Q}(\cdot)$ 和 $E_{V}(\cdot)$ 是查询和视频的冻结编码器，而 $\text{sim}(\cdot,\cdot)$ 表示余弦相似度等相似性函数。例如，Moment-GPT *[101]* 通过结合来自 MiniGPT-v2 *[134]* 的帧级标题和来自 Video-ChatGPT *[132]* 的段级标题，扩展了 VTG-GPT *[94]* 框架，并使用基于相似性的检索方法将其与文本查询匹配。TFVTG *[92]* 进一步细化了这一范式，通过 LLM 将复杂查询分解为子事件，然后通过 BLIP-2 Q-Former *[71]* 进行段匹配。最终预测通过考虑子事件顺序和关系的时间感知过滤整合定位的跨度，从而提高时间定位的准确性。 基于 LLM 的推理：该替代策略将 VTG 视为高层次的文本推理任务，利用 LLM 的推理能力理解和定位基于丰富视频描述的时间段。例如，Grounding-prompter *[93]* 将 VTG 重新制定为长期文本理解任务，将语音转录和视觉标题与时间戳注释对齐。它采用四步多尺度去噪的思维链方法，通过迭代提示逐步精细化粗略的时间预测。类似地，DeVi *[30]* 使用 Video-LLaVA *[58]* 进行分层的多尺度标题生成，随后使用 GPT-4o *[130]* 进行查询驱动的精细化。这个多阶段推理过程允许模型更好地捕捉事件依赖性和细粒度时间结构，从而在无需额外训练的情况下实现更准确的定位。 除了这些主导策略，出现的方法还在探索无训练时间定位的新方法。例如，NumPro *[106]* 引入了一种独特的编号方案，灵感来自漫画面板的顺序，为每个视频帧插入数字标识符，以增强时间可追溯性。这种细微的视觉嵌入形式使 LLM 能更有效地跟踪帧序列，而无需修改模型架构或进行微调，保持了视频理解的通用性，同时提高了时间精度。 总结：无训练的 VTG-MLLMs 为传统微调方法提供了一种轻量化、模块化的替代方案，有效地将 VTG 分解为可管理的子任务，即标题生成、匹配和推理，而无需大量训练的计算开销。通过利用强大的预训练模型和现成组件，这些方法降低了特定领域适应的成本和复杂性，使其在数据可用性和计算资源有限的情况下成为一种引人注目的选择。然而，它们对预定义嵌入和静态表示的依赖可能在捕捉细粒度时间依赖性时引发挑战，这依然是一个持续创新的领域。

### 3.3 VTG-MLLMs中的视频特征处理

在我们分类法的最细粒度层面上，我们考察支撑VTG-MLLMs的视频特征提取策略。如在功能角色的分类法中讨论的那样，基于促进者的方法通常依赖于预训练的、冻结的模块来提供高层次的视频嵌入。相比之下，面向执行者的设计则需要更复杂的机制来处理原始视频输入，反映了它们在时间推理和事件定位中更直接的参与。本小节聚焦于在基于执行者的VTG-MLLMs中提取和处理视觉与时间特征的关键策略。

#### 3.3.1 高效的视觉特征处理

Given the dense nature of frame-level information and the constrained input size of most LLMs, efficient visual feature handling is essential for capturing fine-grained temporal cues without overwhelming the model. These techniques can be broadly categorized into three main approaches, as illustrated in Fig. 5: Learnable Token-Based Compression, Pooling-Based Compression, and Coarse-to-Fine Progressive Refinement. ![img-8.jpeg](images/9.jpeg)
(a) Learnable Token-Based Compression

![img-9.jpeg](images/10.jpeg)
(b) Pooling-Based Compression

![img-10.jpeg](images/11.jpeg)
(c) Coarse-to-Fine Progressive Refinement

Figure 5: Representative strategies for maximizing information utility within limited input token budgets: (a) Learnable Token-Based Compression, (b) Pooling-Based Compression, and (c) Coarse-to-Fine Progressive Refinement.

可学习的基于令牌的压缩：该策略采用可学习的令牌将高维视觉特征压缩为简洁且易于管理的表示，如图 5 (a) 所示。形式上，给定一组可训练的令牌 $\mathbf{Q}$ 和原始视觉特征 $\mathbf{V}$，压缩表示 $\mathbf{C}$ 通过参数化函数 $f_{\text{compress}}$ 获得：$\mathbf{C}=f_{\text{compress}}(\mathbf{Q},\mathbf{V};\theta)$ (5)，其中 $\theta$ 表示可学习的参数。例如，VTG-LLM *[108]* 引入了基于槽的令牌压缩，在该方法中，一组可学习的槽嵌入基于相似性聚合原始视觉令牌的信息。TRACE *[31]* 采用类似的策略，通过槽嵌入将稠密视觉输入压缩为紧凑的摘要。ReVision-LLM *[110]* 采用类似于 [CLS] 的令牌 *[147]* 通过自注意力聚合段特征，提供紧凑且语义丰富的表示，有效地作为等式 (5) 的另一实例。基于池化的压缩：池化技术聚合局部或全局视觉特征，以减少维度但保留关键的语义信息，如图 5 (b) 所示。例如，LITA *[111]* 在空间和时间维度上应用多粒度池化，而 Grounded-VideoLLM *[34]* 和 TimeMarker *[114]* 则使用动态可调的池化核来捕捉分层视觉线索。LLaVA-MR *[105]* 引入基于令牌方差的选择，优先选择高方差的令牌以更有效地捕捉动态内容。或者，TimeSuite *[33]* 通过令牌重排和映射减少令牌开销，实现了在没有额外参数的情况下压缩。

![img-11.jpeg](images/12.jpeg)
(a) Temporal Embedding

![img-12.jpeg](images/13.jpeg)
(b) Token Concatenation

![img-13.jpeg](images/14.jpeg)
(c) Intrinsic Reasoning

![img-14.jpeg](images/15.jpeg)
(d) Feature Infusion
Fig. 6: Illustration of temporal feature processing strategies in VTG-MLLMs, categorized into (a)-(b) Explicit Modeling, which directly integrates timestamp information through methods like temporal embedding and token concatenation, and (c)-(d) Implicit Modeling, which relies on the reasoning capabilities of LLMs to infer temporal relationships through intrinsic reasoning and feature infusion.

![img-15.jpeg](images/16.jpeg)

![img-16.jpeg](images/17.jpeg)

粗到细的渐进式精炼：这些方法不是在一开始就压缩密集的帧级特征，而是逐步精炼时间预测，以在严格的词元限制下提高效率，如图5(c)所示。SeViLA [102] 是一个早期示例，它通过在答案预测之前选择语言感知的关键帧，采用粗到细的定位策略。类似地，HawkEye [32] 采用递归定位方法，在迭代阶段逐步缩小时间搜索空间。另一个显著的策略涉及多阶段精炼——首先识别一个粗略的时间片段，然后调整其边界——这一方法被ReVisionLLM [110]、SlowFocus [116] 和VideoMind [35] 有效地应用，以减少词元开销，同时保持准确性。总结：在VTG-MLLMs中，有效处理视觉特征至关重要，以调和密集视频数据的丰富性和输入词元的限制。上述讨论的策略代表了信息减少的不同理念。基于词元和池化方法实现了即时压缩。相比之下，渐进式精炼采用迭代方法，选择性地将计算资源集中在时间相关的片段上。这些技术对于使MLLMs能够处理详细的视频序列至关重要，能够在捕捉精细的时间细节（对精确定位至关重要）和保持计算可处理性之间取得重要平衡。

# 3.3.2 时序表示与建模

与全球视频理解任务不同，细粒度时间定位要求对时间关系进行精确推理，以将视频帧与时间戳区间对齐。这个要求对于诸如时刻检索和密集视频描述等 VTG 任务至关重要，这些任务依赖于准确的时间边界预测。实现这种时间精度的可靠时间戳表示机制是必不可少的。为了解决这些挑战，VTG-MLLM 中的时间特征建模大致可以分为显式建模和隐式建模策略，二者的区别在于时间线索是否直接注入到模型的输入流中，或通过其架构设计和推理能力上下文化地同化。显式建模：显式建模策略直接将时间信息嵌入到 MLLM 的输入或特征表示中，如图 6 (a)-(b) 所示。这些方法旨在通过在视觉特征空间中引入显式时间标记，提供精确的时间上下文，从而增强模型将视频帧与时间戳对齐的能力。广泛来说，这些方法可以分为两种主要方法：时间嵌入和词元串联，每种方法都有不同的时间线索集成机制。时间嵌入。一种常见的方法是使用专门的时间嵌入增强视觉词元，有效地将时间信息集成到输入词元的序列中。如果 $\mathbf{v}_{i}$ 代表第 $i$ 个视觉词元，$\mathbf{e}_{t_{i}}$ 是其对应的时间嵌入，则可以形成增强的视觉词元 $\mathbf{v}_{i}^{{}^{\prime}}$：$\mathbf{v}_{i}^{{}^{\prime}}=\mathbf{v}_{i}+\mathbf{e}_{t_{i}}.$ (6)

例如，VTG-LLM *[108]* 引入了可学习的绝对时间嵌入，并初始化为零，保留了由预训练编码器生成的视觉词元的原始语义完整性。相比之下，LITA *[111]* 采用相对时间表示，将视频分割成 $T$ 个等长片段，并为每个片段分配唯一的时间词元（例如，$\langle 1\rangle$ 到 $\langle T\rangle$），提供了一种粗略但计算上高效的时间结构。Momentor *[28]* 采用了更细粒度的方法，定义了 $N$ 个可学习的锚点，每个锚点表示视频内的特定时间位置。这些锚点定义了一个连续的时间特征空间，通过插值实现更精确的定位。其他方法也利用明确的时间编码。例如，TGB *[119]*、SlowFocus *[116]* 和 LLaVA-ST *[113]* 结合了时间位置嵌入，以增强微调过程中的时间意识。这些嵌入提供了清晰的时间上下文，改善了时间对齐，同时并未显著改变 MLLMs 的基础架构。

#### 词元连接

另一种方法涉及直接从采样帧中对时间戳进行标记，将这些时间标记与视觉和文本标记结合，形成统一的输入序列。如果 $\mathbf{S}_{P}$、$\mathbf{S}_{V}$ 和 $\mathbf{S}_{T}$ 分别表示提示标记序列、视觉标记序列和标记化时间戳，最终输入序列 $\mathbf{S}_{input}$ 可以表示为连接：$\mathbf{S}_{input}=\text{Concat}(\mathbf{S}_{P},\mathbf{S}_{V},\mathbf{S}_{T})$。（7）具体的顺序和交错策略可能有所不同。例如，LLaVA-MR *[105]* 根据帧采样率动态选择相对帧索引或绝对时间戳，将这些标记与像 $\langle time\_begin\rangle$ 和 $\langle time\_end\rangle$ 这样的特殊标记交错，以表示时间边界。TimeMarker *[114]* 采用类似的策略，在输入序列中插入明确的时间分隔符（例如，“second2.0”），以增强时间上下文。此外，Mr.BLIP *[117]* 系统地探索时间表示的各种设计选择，包括相对时间与绝对时间、小数与整数格式以及不同的标记排序方案，评估其对模型性能的影响。TRACE *[31]* 进一步扩展了这一方法，通过将时间标记化与视觉特征嵌入结合，提供了空间和时间信息紧密结合的表示。隐式建模：隐式建模策略旨在通过潜在表示捕获视频数据中的时间关系，利用大语言模型固有的推理和上下文理解能力。与显式方法直接将时间戳与视觉输入关联不同，隐式方法更流畅地整合时间线索，嵌入时间知识而无需明确的时间标记。这些策略一般分为两大类：内在推理和特征注入，每类采用不同技术将时间上下文嵌入视觉表示，如图 6 (c)-(d) 所示。

内在推理。该方法依赖于大语言模型（LLM）从视觉特征与时间相关语言提示之间的相互作用中间接推断时间关系的固有能力。这些方法并不嵌入明确的时间戳，而是利用数值线索、迭代优化和边界感知推理来捕捉时间动态。例如，NumPro *[106]* 直接在视频帧中引入数值索引，使得LLM能够通过位置意识推断序列顺序。Grounded-VideoLLM *[34]* 采用类似策略，将专业的时间标记引入LLM的词汇中，实现时间与语义的统一建模。TimeRefine *[112]* 将时间基准重新框定为一个逐步优化任务，模型首先预测粗略时间区间（例如，“15.0秒到27.5秒”），随后通过预测偏移调整（例如，“+4.0秒和-1.5秒”）来优化这些估算，从而通过迭代推理实现细粒度定位。其他模型，如VTimeLLM *[26]* 和TPE-VLLM *[120]*，则在预训练期间整合了边界感知任务，明确教会模型推理事件持续时间和过渡，从而在无需显式时间标记的情况下提升时间精确性。 特征注入。特征注入技术通过对特征提取过程的条件设定，将时间上下文直接整合到视觉特征表示中。这通常通过如Q-Former等架构来实现，旨在共同学习时空嵌入。形式上，给定原始视觉特征 $\mathbf{V}_{raw}$ 和时间描述符 $\mathbf{T}_{desc}$（例如，“此帧在2秒时采样”），注入的特征 $\mathbf{F}_{infused}$ 可以生成为：$\mathbf{F}_{infused}=\text{Extractor}(\mathbf{V}_{raw},\mathbf{T}_{desc};\theta),$ (8) 其中Extractor（例如，一个Q-Former）在条件设定下处理 $\mathbf{V}_{raw}$，使模型能够在不显式时间标记化的情况下捕捉微妙且依赖上下文的时间线索。例如，TimeChat *[27]* 和TemporalVLM *[118]* 通过提供这种时间描述符作为条件输入来利用此方法，指导模型整合时间上下文。类似地，TimeSuite *[33]* 生成捕捉长时间间隔内时间动态的段级特征，从而实现更全面的时间推理。 总结：时间表示和建模是赋予视觉时间生成多模态大语言模型（VTG-MLLM）精确时间定位能力的基础。显式建模策略直接为MLLM提供明确的时间信息，从而对时间线索实现直接控制和可解释性。相反，隐式建模则利用LLM固有的顺序处理和推理能力，或在特征提取过程中更微妙地整合时间上下文。这些方法反映了对如何更好地将时间的连续性与LLM的离散符号处理相结合的持续探索，最终塑造了模型进行细微时间推理和准确边界预测的能力。

## 4 实验评估

在本节中，我们对各种VTG-MLLM在四个核心任务上的性能进行了全面分析。首先，我们确定实验设置，概述形成公正比较基础的基准数据集和评估指标。随后，我们呈现详细的性能比较，考虑零样本和微调场景，以评估它们的泛化能力和任务特定效能。

TABLE 1: Comparative statistics of major datasets commonly used in VTG. These datasets span a range of tasks, including MR, DC, HD, and GQA, as described in Section 2.1. Key dataset attributes include the number of videos, average video duration, average moment duration, total number of queries, and average query length, providing a comprehensive overview of their scale and complexity.

|  Dataset | Year | Task | #Videos | Duration / Video | Duration / Moment | #Queries | #Words / Query  |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  Charades-STA [148] | 2017 | MR | 6,672 | 0.5min | 8.1s | 16,128 | 7.2  |
|  ActivityNet-Captions [7] | 2017 | MR & DC | 14,926 | 1.96min | 36.2s | 71,957 | 14.8  |
|  YouCook2 [149] | 2017 | DC | 2,000 | 5.26min | - | 15,433 | 8.8  |
|  QVHighlights [54] | 2021 | MR & HD | 10,148 | 2.5min | 24.6s | 10,310 | 11.3  |
|  NExT-GQA [11] | 2023 | GQA | 1,557 | 0.70min | 6.92s | 8,911 | -  |

# 4.1 实验设置

本小节概述了本调查中采用的基本实验设置。我们首先介绍用于评估的基准数据集，接着描述用于评估不同 VTG 任务中模型性能的评估指标。

# 4.1.1 基准数据集

基准数据集是视频到文本生成（VTG）研究发展的基础，为模型训练和标准化比较提供了必需的视频内容和相应的自然语言注释。当前的VTG数据集可大致分为两类：标准基准，这些数据集已得到建立并广泛采纳于研究界；以及新兴基准，旨在通过针对复杂场景（如长期时间推理和细粒度事件区别）来填补现有数据集的空白。考虑到篇幅限制，本小节重点介绍我们实验评估中使用的若干标准基准的关键特征（第4.2节和第4.3节）。这些数据集的比较统计在表1中汇总。关于其他标准和新兴基准的综合评审包含在补充材料中。Charades-STA [148] 来源于Charades数据集 [150]，广泛用于多模态回归（MR）。该数据集包含约6.7k个描述室内日常活动的视频，配有约16.1k的查询-时刻对。视频平均时长为30秒，时刻平均时长为8秒，文本查询简洁（平均7.2个单词），使其适用于以动作为中心的定位任务。ActivityNet-Captions [7] 是人类活动数据集ActivityNet [151] 的扩展，主要应用于描述生成（DC），虽然在MR任务中也较为流行。其包含约15k个视频，每个视频注释有多个时间上本地化的事件（平均每个视频3.65个事件）。视频平均时长为1.96分钟，平均时刻长度为36.2秒，且描述性查询较长（14.8个单词），使其适合于对复杂时间结构和叙事进行模型评估。YouCook2 [149] 提供了一个大规模指导视频数据集，专为程序活动理解而设计，主要应用于DC。它包含2,000个长且未剪辑的烹饪视频，共计176小时，涉及89种不同的食谱，形成约15.4k个查询-时刻对。每个视频都有密集的注释，准确标注步骤级指令句子的时间边界（平均为8.8个单词）。QVHighlights [54] 专为基于查询的高清（HD）而设计，也适用于MR。该数据集包含约10.1k个YouTube视频，每个视频被裁剪为固定时长150秒，并有约10.3k个查询-时刻对。QVHighlights的一个独特方面是它允许每个查询有多个不重叠的时刻，这反映了显著视频亮点的非线性特性，平均时长约为24.6秒。其测试集的评估通过一个官方服务器进行管理 $^{1}$ 。NExT-GQA [11] 扩展了NExT-QA数据集 [152]，旨在支持需要时间定位作为证据的问答任务研究。它为约8.9k个问答对新增了精确的时间注释，涉及1.6k个视频，标定回答问题所需的关键片段（平均6.9秒）。一个显著特征是其弱监督设置，仅验证集和测试集提供真实的时间标签。

# 4.1.2 评估指标

VTG-MLLMs 的有效评估依赖于明确的度量标准，这些标准评估预测时刻的时间定位准确性和与真实标注片段的语义一致性。视频时刻检索通过两个关键指标来量化定位准确性：均值交并比（mIoU）[148] 量化预测和真实标注片段之间的平均重叠，指示定位准确性；以及在 IoU 阈值为 $m$ 的情况下，排名前 $n$ 的召回率 （$R@n$ （$IoU = m$））[153] 量化排名前 $n$ 的检索片段与真实标注的 IoU 大于或等于阈值 $m$ 的案例百分比，适用于不同的 IoU 阈值（例如，$R@1$ 在 IoU=0.3/0.5/0.7 时）。密集视频字幕生成依赖于时间精度和语言质量。关键指标包括：SODA_c[154] 评估字幕与时间片段之间的结构对齐，强调事件分割的一致性；METEOR[155] 和 CIDEr [156] 评估生成字幕与参考字幕之间的语言相似性，考虑语言的精准度和召回率；F1 分数则衡量视频中实例的精确度和召回率的调和平均，以评估覆盖率和相关性。视频亮点检测通常依赖于以下指标：均值平均精度（mAP）测量在不同 IoU 阈值下的精确度-召回率曲线下的面积，例如 0.5 和 0.75，反映模型准确排名和定位关键时刻的能力；HIT@1 [157] 计算排名最高的亮点预测与真实亮点匹配的实例比例，提供第一选择准确性的直接衡量标准。

TABLE 2: Zero-shot performance comparison on video moment retrieval benchmarks (Charades-STA [148] and ActivityNet-Captions [7]). Methods are grouped by training paradigm (PT: pretraining, TF: training-free). The best results are boldfaced, and the second-best results are underlined. This formatting convention is uniformly adopted across all subsequent tables unless explicitly noted otherwise.

|  Method | Paradigm | Charades-STA [148] |   |   |   | ActivityNet-Captions [7]  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  mIoU | R@0.3 | R@0.5 | R@0.7 | mIoU | R@0.3 | R@0.5 | R@0.7  |
|  Time-R1 [124] | PT | - | 78.1 | 60.8 | 35.3 | - | - | - | -  |
|  VideoMind [35] | PT | 50.2 | 73.5 | 59.1 | 31.2 | 33.3 | 48.4 | 30.3 | 15.7  |
|  TimeMarker [114] | PT | 48.4 | 73.5 | 51.9 | 26.9 | - | - | - | -  |
|  VideoChat-T [33] | PT | - | 69.9 | 48.7 | 24.0 | - | - | - | -  |
|  LLaVA-ST [113] | PT | 42.4 | 63.1 | 44.8 | 23.4 | - | - | - | -  |
|  MeCo [123] | PT | - | - | 44.4 | 17.5 | - | - | - | -  |
|  E.T.Chat [51] | PT | - | - | 43.2 | 19.4 | - | - | - | -  |
|  VideoExpert [125] | PT | 41.1 | 61.5 | 40.3 | 20.9 | - | - | - | -  |
|  TRACE [31] | PT | - | - | 40.3 | 19.4 | 39.0 | - | 37.7 | 24.0  |
|  VideoChat-TPO [121] | PT | 38.1 | 58.3 | 40.2 | 18.4 | - | - | - | -  |
|  MLLM-TA [104] | PT | - | - | 37.9 | 18.1 | - | - | 27.6 | 18.3  |
|  Ground-VideoLLM [34] | PT | 36.8 | 54.2 | 36.4 | 19.7 | 36.1 | 46.2 | 30.3 | 19.0  |
|  VTG-LLM [108] | PT | - | - | 33.8 | 15.7 | - | - | - | -  |
|  TPE-VLLM [120] | PT | 34.7 | 55.5 | 33.1 | 14.7 | 36.1 | 50.4 | 35.4 | 19.2  |
|  TimeChat [27] | PT | - | - | 32.2 | 13.4 | - | - | - | -  |
|  HawkEye [32] | PT | 33.7 | 50.6 | 31.4 | 14.5 | 32.7 | 49.1 | 29.3 | 10.7  |
|  TemporalVLM [118] | PT | - | - | 30.1 | 13.2 | - | - | - | -  |
|  GroundingGPT [109] | PT | - | - | 29.6 | 11.9 | - | - | - | -  |
|  VTimeLLM [26] | PT | 31.2 | 51.0 | 27.5 | 11.4 | 30.4 | 44.0 | 27.8 | 14.3  |
|  Momentor [28] | PT | 28.5 | 42.6 | 26.6 | 11.6 | 29.3 | 42.9 | 23.0 | 12.4  |
|  TFVTG [92] | TF | 44.5 | 67.0 | 50.0 | 24.3 | 34.1 | 49.3 | 27.0 | 13.4  |
|  VTG-GPT [94] | TF | 39.8 | 59.5 | 43.7 | 25.9 | 30.5 | 47.1 | 28.3 | 12.8  |
|  Moment-GPT [101] | TF | 36.5 | 58.2 | 38.4 | 21.6 | 30.8 | 48.1 | 31.1 | 14.9  |
|  ChatVTG [29] | TF | 34.9 | 52.7 | 33.0 | 15.9 | 27.2 | 40.7 | 22.5 | 9.4  |

时间归属视频问答综合了时间定位和问答准确性的指标：mIoU 与 MR 的设置相同；平均预测交集（mIoP）评估预测段与真实时刻重叠的比例，作为一种替代的对齐指标；Acc@QA 衡量的是正确回答的问题的百分比，与时间归属无关；而 Acc@GQA 则通过要求答案正确且时间归属准确来扩展 Acc@QA，其中预测段必须达到至少 0.5 的 IoP 得分。

# 4.2 零-shot 性能比较

零样本评估衡量的是VTG-MLLM在不进行任何数据集特定微调的情况下对新数据集的泛化能力。这种评估对于理解不同模型的固有适应性和稳健性至关重要，反映了它们在不同视频定位任务中转移知识的能力。为清晰起见，模型根据其训练范式进行分类：预训练（PT）方法（第3.2.1节），依赖于大规模的多模态数据集来构建通用的定位能力；以及无训练（TF）方法（第3.2.3节），利用预训练的基础模型而无需额外的特定任务训练。视频时刻检索。表2展示了在Charades-STA [148]和ActivityNet-Captions [7]基准上的零样本性能比较。PT方法：在基于预训练的方法中，Time-R1 [124]、VideoMind [35]和TimeMarker [114]等模型展示了最先进的零样本性能，尤其是在Charades-STA数据集上。特别是Time-R1，获得最高召回分数的成功可能源于其创新的强化学习应用。同样，TRACE [31]和TPE-VLLM [120]在ActivityNet-Captions上也取得了有竞争力的结果，得益于其细粒度的时间建模和边界感知处理。TF方法：在无训练类别中，像TFVTG [92]和VTG-GPT [94]等方法也展现了竞争力的表现，特别是在Charades-STA上。值得注意的是，TFVTG在mIoU和R@0.5方面超越了多个基于预训练的模型。这些模型受益于灵活的模块化设计，利用强大的预训练语言和视觉模型而无需特定任务的微调。密集视频字幕生成。表3展示了在ActivityNet-Captions [7]和YouCook2 [149]基准上的零样本性能比较。PT方法：在预训练类别中，像TRACE [31]、Grounded-VideoLLM [34]和VTimeLLM [26]等方法在包括SODA_c、CIDEr和METEOR等关键指标上始终取得强劲成绩。TRACE在ActivityNet-Captions和YouCook2上表现出色，反映了其对细粒度时序编码和序列生成的有效整合。TF方法：由于无训练方法通常依赖于离线，因此通常不包括在此评估中。

TABLE 3: Zero-Shot performances on dense video captioning benchmarks (ActivityNet-Captions [7] and YouCook2 [149]).

|  Method | Paradigm | ActivityNet-Captions [7] |   |   |   | YouCook2 [149]  |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  SODA_c | CIDEr | METEOR | F1 Score | SODA_c | CIDEr | F1 Score  |
|  TRACE [31] | PT | 6.0 | 25.9 | 6.4 | 39.3 | 2.2 | 8.1 | 22.4  |
|  Ground-VideoLLM [34] | PT | 6.0 | - | 6.8 | - | - | - | -  |
|  VTimeLLM [26] | PT | 5.8 | 27.6 | 6.8 | - | 0.9 | 3.4 | -  |
|  VideoExpert [125] | PT | - | - | - | - | 2.1 | 6.0 | -  |
|  VTG-LLM [108] | PT | 5.1 | 20.7 | 5.9 | 34.8 | 1.5 | 5.0 | 17.5  |
|  TimeChat [27] | PT | 4.7 | 19.0 | 5.7 | 36.9 | 1.2 | 3.4 | 12.6  |
|  Momentor [28] | PT | 2.3 | 14.9 | 4.7 | - | - | - | -  |
|  TemporalVLM [118] | PT | - | - | - | - | 1.2 | 3.7 | 13.1  |

TABLE 4: Zero-Shot performance comparison on video highlight detection benchmark QVHighlights [54].

|  Method | Paradigm | mAP | HIT@1  |
| --- | --- | --- | --- |
|  VideoExpert [125] | PT | 35.8 | 52.7  |
|  TRACE [31] | PT | 26.8 | 42.7  |
|  VideoChat-T [33] | PT | 26.5 | 54.1  |
|  MLLM-TA [104] | PT | 19.2 | 31.8  |
|  VTG-LLM [108] | PT | 16.5 | 33.5  |
|  TemporalVLM [118] | PT | 16.4 | 31.3  |
|  TimeChat [27] | PT | 14.5 | 23.9  |
|  Momentor [28] | PT | 7.6 | -  |

生成描述的多语言大模型（MLLMs）与通常用于密集字幕的标准在线评估协议不直接对齐。视频高亮检测。表4展示了在QVHighlights [54] 基准上的零样本性能比较，这是一个专门设计用于在视频中定位与查询相关的高亮时刻的具有挑战性的数据集。预训练方法：在基于预训练的方法中，VideoExpert [125] 以最高的mAP得分脱颖而出，反映了其捕捉细粒度时间关系和准确排名高亮时刻的强大能力。相较之下，videoChat-T [33] 在Hit@1指标上领先，展示了其卓越的单次定位准确性，突显了其在识别显著时间区域中的有效性。无训练方法：在这种情况下，训练无关的方法通常被排除在直接比较之外，因为它们通常依赖于帧-查询相似度评分，这在高亮检测任务中天然对齐。这些方法虽然有效，但缺乏在严格定义的零样本场景中所需的结构化、端到端的时间定位能力。时间基础的视频问答。表5展示了在NExT-GQA [11] 基准上的零样本性能，这是一个相对较新的数据集，旨在评估视频中的时间基础问答。预训练方法：在基于预训练的方法中，VideoMind [35] 在时间定位上展现出了卓越的强度，在所有IoU相关指标上均取得了最高得分。这一专业能力得益于其系统的、逐步解决GQA问题的方法，从而在Acc@GQA表现上也取得了优异成绩。同时，VideoChat-TPO [121] 展现出了强大且具竞争力的结果，突显其独特的任务偏好优化策略的有效性。无训练方法：在无训练类别中，DeVi [30] 脱颖而出，在mIoP、Acc@GQA 和Acc@QA中取得了最高分。这表明其在细粒度视频时间理解方面具有很强的能力，这很可能归功于经过精心设计的流程，有效结合了预训练MLLM的感知能力和LLM的推理能力。总结：四个任务的实验结果表明，预训练方法由于其显式的时间学习和大规模数据暴露，通常展现出强大的零样本性能，特别是在如时刻检索等任务中表现出色。尽管由于架构差异，训练无关的方法在密集字幕和高亮检测中无法直接比较，但像DeVi [30]这样的模型表明，通过良好设计的管道，训练无关的方法在合适的任务中仍能实现强大的时间推理能力。

# 4.3 微调性能比较

微调评估评估了VTG-MLLMs在特定基准数据集的训练分割上训练后的性能。与零样本评估不同，后者测试模型在没有接触特定任务数据的情况下的泛化能力，这一设置允许模型适应领域特定的分布和任务需求，通常导致显著的性能提升。值得注意的是，NExT-GQA基准被排除在此评估之外，因为其数据集定义没有提供专门的训练分割，从而阻止了微调。为了更好地反映训练范式的差异，我们将模型分为两类：预训练（PT）（第3.2.1节）和微调（FT）（第3.2.2节）。PT指的是经过大规模多模态预训练后，对下游训练分割进行特定任务微调的模型。相比之下，FT专门设计用于在下游任务的训练分割上直接进行训练。 视频时刻检索。表6展示了在Charades-STA上的微调性能。PT方法：基于预训练的模型在基准测试上进行微调时表现出显著的性能提升。特别是，基于强化学习的方法Time-R1和VideoChat-R1表现突出，凸显了强化学习在MLLM微调过程中的深远潜力。紧随其后，VideoChat-T和VideoChatTPO等模型也取得了极具竞争力的结果。这些结果强调了大规模预训练作为特定任务适应基础的好处，使模型能够进一步完善其时间基础能力。 FT方法：专为直接微调设计的模型在Charades-STA上的表现也十分出色。LLaVA-MR以最高的mIoU、R@0.5和R@0.7领先，超越了所有PT方法。Mr.BLIP紧随其后，在mIoU和强召回率上表现良好。在ActivityNet-Captions上，Mr.BLIP在所有报告的模型中实现了最佳的R@0.5和R@0.7。这表明，经过良好优化的微调可以有效利用现有大型视觉-语言模型的强泛化能力，而无需进行大量与时间理解相关的预训练。

TABLE 5: Zero-Shot performance comparison on temporally grounded video QA benchmark NExT-GQA [11].

|  Method | Paradigm | mIoP | IoP@0.3 | IoP@0.5 | mIoU | IoU@0.3 | IoU@0.5 | Acc@GQA | Acc@QA  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  DeVi [30] | TF | 39.3 | - | 37.9 | 22.3 | - | 17.4 | 28.0 | 71.6  |
|  VideoMind [35] | PT | 39.0 | 56.0 | 35.3 | 31.4 | 50.2 | 25.8 | 28.2 | -  |
|  VideoChat-TPO [121] | PT | 35.6 | 47.5 | 32.8 | 27.7 | 41.2 | 23.4 | 25.5 | -  |
|  VideoExpert [125] | PT | 34.6 | 45.3 | 29.3 | 27.9 | 41.0 | 22.4 | 21.6 | 71.1  |
|  HawkEye [32] | PT | - | - | - | 25.7 | 37.0 | 19.5 | - | -  |
|  Ground-VideoLLM [34] | PT | 34.5 | 42.6 | 34.4 | 21.1 | 30.2 | 18.0 | 26.7 | -  |
|  SeViLA [102] | PT | 29.5 | 34.7 | 22.9 | 21.7 | 29.2 | 13.8 | 16.6 | 68.1  |
|  VTimeLLM [26] | PT | 27.9 | 30.3 | 23.8 | 18.3 | 27.7 | 14.1 | 12.7 | -  |

TABLE 6: Fine-Tuning performance comparison on video moment retrieval benchmark Charades-STA [148].

|  Charades-STA [148]  |   |   |   |   |
| --- | --- | --- | --- | --- |
|  Method | Paradigm | mIoU | R@0.5 | R@0.7  |
|  LLaVA-MR [105] | FT | 59.8 | 70.7 | 49.6  |
|  Mr.BLIP [117] | FT | 58.6 | 69.3 | 49.3  |
|  VideoLights [97] | FT | 52.9 | 62.0 | 41.1  |
|  ReCorrect [100] | FT | 48.7 | 54.4 | 31.1  |
|  LMR [99] | FT | - | 55.9 | 35.2  |
|  LLaViLo [103] | FT | - | 55.7 | 33.4  |
|  Time-R1 [124] | PT | - | 72.2 | 50.1  |
|  VideoChat-R1 [126] | PT | 60.8 | 71.7 | 50.2  |
|  VideoChat-T [33] | PT | - | 67.1 | 43.0  |
|  VideoChat-TPO [121] | PT | 55.0 | 65.0 | 40.7  |
|  SpaceVLLM [122] | PT | - | 63.6 | 38.5  |
|  TRACE [31] | PT | - | 61.7 | 41.4  |
|  VideoExpert [125] | PT | 52.2 | 60.8 | 36.5  |
|  HawkEye [32] | PT | 49.3 | 58.3 | 28.8  |
|  VTG-LLM [108] | PT | - | 57.2 | 33.4  |
|  TemporalVLM [118] | PT | - | 54.5 | 29.0  |
|  MLLM-TA [104] | PT | - | 48.9 | 25.3  |
|  TimeChat [27] | PT | - | 46.7 | 23.7  |

TABLE 7: Fine-Tuning performance comparison on dense video captioning benchmark YouCook2 [149].

|  Method | Paradigm | SODA_c | CIDEr | F1 Score  |
| --- | --- | --- | --- | --- |
|  TRACE [31] | PT | 6.7 | 35.5 | 31.8  |
|  VideoExpert [125] | PT | 4.2 | 18.7 | -  |
|  VTG-LLM [108] | PT | 3.6 | 13.4 | 20.6  |
|  TimeChat [27] | PT | 3.4 | 11.0 | 19.5  |
|  TemporalVLM [118] | PT | 3.4 | 13.2 | 20.0  |

密集视频字幕生成与视频高光检测。表7和表8分别展示了YouCook2上的DC和QVHighlights上的HD的微调性能。预训练方法：在YouCook2上的DC任务中，TRACE在基于预训练的方法中明显突出，获得了最高的SODA_c、CIDEr和F1得分。VideoExpert在结果上也很有竞争力，特别是在SODA_c和CIDEr方面。针对QVHighlights上的HD，VideoChat-TPO在预训练方法中表现卓越，以最高的mAP和Hit@1领先。VideoExpert同样获得了具有竞争力的mAP，而VideoChat-T显示出强劲的Hit@1得分。对于DC和HD，这些结果表明，通过微调，预训练模型能够有效适应这些任务的特定细微差别。

TABLE 8: Fine-Tuning performance comparison on video highlight detection benchmark QVHighlights [54].

|  Method | Paradigm | mAP | HIT@1  |
| --- | --- | --- | --- |
|  VideoChat-TPO [121] | PT | 38.8 | 66.2  |
|  VideoExpert [125] | PT | 36.1 | 61.0  |
|  TRACE [31] | PT | 31.8 | 51.5  |
|  VideoChat-T [33] | PT | 27.0 | 55.3  |
|  TemporalVLM [118] | PT | 25.1 | 43.0  |
|  VTG-LLM [108] | PT | 24.1 | 41.3  |
|  MLLM-TA [104] | PT | 23.9 | 40.1  |
|  TimeChat [27] | PT | 21.7 | 37.9  |

FT 方法：在标准微调协议下，DC 和 HD 的 FT 方法结果在所呈现的表格中缺失。这主要由于两个原因。首先，“使用 MLLMs 的离线文本化”类型的 FT 方法（如第 3.2.2 节所述）采用的架构与 DC 和 HD 的评估设置不兼容，这类似于在这些基准上的零-shot 评估中排除 TF 方法。其次，针对这些特定任务的“MLLMs 的直接微调”虽然理论上是可行的，但在当前的公共研究中尚未报告。DC 的复杂性（生成多个时间顺序的描述）和 HD 的细微要求（识别与查询相关的细节）可能需要更专业的架构适应或微调策略，以便直接应用 MLLMs，而这些在目前文献中相较于其在 MR 中的应用尚未得到深入探索。总结：微调使 VTG-MLLMs 更好地与任务特定目标和数据集特征对齐，从而带来显著的性能提升。诸如 TRACE [31] 和 VideoExpert [125] 的 PT 方法从中受益匪浅，始终在各项任务中排名靠前。同时，LLaVA-MR [105] 和 Mr.BLIP [117] 等 FT 方法在 MR 中取得了竞争力甚至超越的结果，突显了直接监督的有效性。FT 方法在 DC 和 HD 等任务中的缺失反映了当前的架构局限，将这一方向标记为未来研究中一个尚待探索但前景广阔的领域。

# 5 限制与未来方向

LLM 与 VTG 的结合已带来了显著的进展，在理解和定位视频中时间事件方面展示了卓越的潜力。然而，仍然存在几个关键的限制。本节概述了主要挑战并提出未来的研究方向，重点关注 1) 训练范式，2) 特征表示，3) 时间建模，4) 多模态集成。 训练范式：尽管微调（第 3.2.2 节）和无训练（第 3.2.3 节）方法提供了实际优势，但其性能在根本上受到其预训练基础能力的限制 *[58, 132]*。这些策略在传递复杂 VTG 所需的细粒度时间细微差别能力方面本质上受到限制，尤其是在基础模型缺乏这种理解的情况下。为了解决这一限制，未来的研究应沿两条互补路径推进。主要路径涉及提升预训练范式（第 3.2.1 节）本身，通过开发更有针对性的目标和数据集，以促进基础模型中更深层次的本土时间感知。并行地，更灵活的路径在于开创先进的后训练技术，如强化学习，提供一种强有力的机制，以超越传统的监督微调（SFT）来提升模型的专业技能。这些技术之间的协同作用可能定义下一代最先进的 VTG-MLLM。 特征表示：高效且有效的特征表示在 VTG-MLLM 中仍然是一个重大挑战。准确的时间对齐，特别是在需要细粒度事件区分的长视频或任务中，要求处理稠密的高分辨率视觉输入。然而，这与当前 LLM 架构的严格输入词元限制直接冲突。现有的特征压缩策略（第 3.3.1 节）有助于缓解这一问题，但通常会冒着丢弃关键时间线索的风险，从而可能影响对齐的准确性。为克服此问题，未来的工作可以探索动态优先选择最相关视觉词元的自适应词元选择策略，同时积极过滤冗余信息。诸如时间显著性检测、基于注意力的词元剪枝和层次特征聚合等技术可以显著减少计算负担，而不损失精准度。此外，开发更紧凑且语义丰富的视频嵌入可以进一步提升在广泛视频理解任务中的可扩展性 *[159, 160]*。 时间建模：准确的时间推理是 VTG 的核心，但仍然是一个开放挑战。当前方法在时间信息表示上差异很大，包括显式（例如，绝对时间戳 *[114]*，帧索引 *[105]*）和隐式（例如，相对位置 *[111]*）建模策略（第 3.3.2 节）。然而，对于最有效的方法并没有明确的共识，也没有全面理解这些策略之间的权衡。未来的研究应专注于开发统一且具有表现力的时间编码机制，有效捕捉细粒度事件细节和长期依赖关系。这需要探索创新的表示，将持续时间、顺序和因果关系等时间属性直接嵌入 MLLM 的潜在空间。此外，将时间推理任务集成到预训练中，如序列预测、持续时间估计和多步因果推理，可以显著提高对齐的精确度和鲁棒性。 多模态集成：虽然大多数当前的 VTG-MLLM 依赖于视觉和文本输入，但现实世界的视频本质上是多模态的，通常包含丰富的音频信号，提供补充的时间线索。例如，语音、脚步声和背景噪音等声音可以作为精确的时间标记，增强对齐的准确性，特别是在视觉模糊场景中 *[161, 162]*。然而，有效整合这些额外的模态存在几个挑战，包括需要精确的时间对齐、大规模多模态数据集的稀缺性以及增加的计算复杂性。为解决这些问题，未来的工作应专注于开发能够以高时间精度联合建模音频-视觉信号的多模态融合架构。潜在的方法包括利用自监督学习来预训练多模态编码器、设计动态加权不同输入流的跨模态注意力机制，以及创建合成的多模态训练数据以减少对昂贵人工标注的依赖。此外，将预训练的音频-语言模型（如 Whisper *[163]*）与视觉对齐流水线集成，可以进一步增强复杂多通道视频内容中的时间推理能力。

## 6 结论

在本次调研中，我们对VTG-MLLMs进行了全面回顾，这是细粒度视频理解中的一个关键领域。MLLMs通过引入先进的推理和跨模态对齐能力，显著改变了VTG，超越了传统的任务特定方法。我们系统地对当前方法进行了分类和分析，将MLLMs分为促进者和执行者的功能角色。此外，我们考察了多种训练范式，包括预训练、微调和无训练方法，以及前沿的视频特征处理技术，如视觉特征压缩和显式与隐式时间建模。为了支持持续的研究，我们提供了广泛使用的数据集和基准比较的结构化概述，突出了不同VTG-MLLM架构中的关键性能趋势。最后，我们识别了当前挑战，并提出未来的研究方向，以应对训练效率、时间表示和多模态集成方面的限制。

## References

- [1] Y. Wang, K. Li, Y. Li, Y. He, B. Huang, Z. Zhao, H. Zhang, J. Xu, Y. Liu, Z. Wang et al., “Internvideo: General video foundation models via generative and discriminative learning,” arXiv:2212.03191, 2022.
- [2] Y. Wang, K. Li, X. Li, J. Yu, Y. He, G. Chen, B. Pei, R. Zheng, Z. Wang, Y. Shi et al., “Internvideo2: Scaling foundation models for multimodal video understanding,” in ECCV, 2024, pp. 396–416.
- [3] M. Wang, J. Xing, J. Mei, Y. Liu, and Y. Jiang, “Actionclip: Adapting language-image pretrained models for video action recognition,” TNNLS, vol. 36, no. 1, pp. 625–637, 2023.
- [4] A. Yang, A. Nagrani, P. H. Seo, A. Miech, J. Pont-Tuset, I. Laptev, J. Sivic, and C. Schmid, “Vid2seq: Large-scale pretraining of a visual language model for dense video captioning,” in CVPR, 2023, pp. 10 714–10 726.
- [5] M. Regneri, M. Rohrbach, D. Wetzel, S. Thater, B. Schiele, and M. Pinkal, “Grounding action descriptions in videos,” TACL, vol. 1, pp. 25–36, 2013.
- [6] L. Anne Hendricks, O. Wang, E. Shechtman, J. Sivic, T. Darrell, and B. Russell, “Localizing moments in video with natural language,” in ICCV, 2017, pp. 5803–5812.
-

[7] R. Krishna, K. Hata, F. Ren, L. Fei-Fei, and J. Carlos Niebles, “Dense-captioning events in videos,” in *ICCV*, 2017, pp. 706–715.
- [8] T. Wang, R. Zhang, Z. Lu, F. Zheng, R. Cheng, and P. Luo, “End-to-end dense video captioning with parallel decoding,” in *ICCV*, 2021, pp. 6847–6857.
- [9] Y. Song, J. Vallmitjana, A. Stent, and A. Jaimes, “Tvsum: Summarizing web videos using titles,” in *CVPR*, 2015, pp. 5179–5187.
- [10] B. Xiong, Y. Kalantidis, D. Ghadiyaram, and K. Grauman, “Less is more: Learning highlight detection from video duration,” in *CVPR*, 2019, pp. 1258–1267.
- [11] J. Xiao, A. Yao, Y. Li, and T.-S. Chua, “Can i trust your answer? visually grounded video question answering,” in *CVPR*, 2024, pp. 13 204–13 214.
- [12] J.-J. Chen, Y.-C. Liao, H.-C. Lin, Y.-C. Yu, Y.-C. Chen, and F. Wang, “Rextime: A benchmark suite for reasoning-across-time in videos,” in *NeurIPS*, 2024, pp. 28 662–28 673.
- [13] D. Zhang, X. Dai, X. Wang, Y.-F. Wang, and L. S. Davis, “Man: Moment alignment network for natural language moment retrieval via iterative graph adjustment,” in *CVPR*, 2019, pp. 1247–1257.
- [14] W. Moon, S. Hyun, S. Park, D. Park, and J.-P. Heo, “Query-dependent video representation for moment retrieval and highlight detection,” in *CVPR*, 2023, pp. 23 023–23 033.
- [15] M. Ma, S. Yoon, J. Kim, Y. Lee, S. Kang, and C. D. Yoo, “Vlanet: Video-language alignment network for weakly-supervised video moment retrieval,” in *ECCV*, 2020, pp. 156–171.
- [16] M. Zhang, Y. Yang, X. Chen, Y. Ji, X. Xu, J. Li, and H. T. Shen, “Multi-stage aggregated transformer network for temporal language localization in videos,” in *CVPR*, 2021, pp. 12 669–12 678.
- [17] Y. Liu, S. Li, Y. Wu, C.-W. Chen, Y. Shan, and X. Qie, “Umt: Unified multi-modal transformers for joint video moment retrieval and highlight detection,” in *CVPR*, 2022, pp. 3042–3051.
- [18] Y. Yuan, T. Mei, and W. Zhu, “To find where you talk: Temporal sentence localization in video with attention based location regression,” in *AAAI*, 2019, pp. 9159–9166.
- [19] S. Zhang, S. Roller, N. Goyal, M. Artetxe, M. Chen, S. Chen, C. Dewan, M. Diab, X. Li, X. V. Lin et al., “Opt: Open pre-trained transformer language models,” *arXiv:2205.01068*, 2022.
- [20] H. W. Chung, L. Hou, S. Longpre, B. Zoph, Y. Tay, W. Fedus, Y. Li, X. Wang, M. Dehghani, S. Brahma et al., “Scaling instruction-finetuned language models,” *JMLR*, vol. 25, no. 70, pp. 1–53, 2024.
- [21] D. Guo, D. Yang, H. Zhang, J. Song, R. Zhang, R. Xu, Q. Zhu, S. Ma, P. Wang, X. Bi et al., “Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning,” *arXiv:2501.12948*, 2025.
- [22] H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in *NeurIPS*, 2023, pp. 34 892–34 916.
- [23] W. Dai, J. Li, D. LI, A. Tiong, J. Zhao, W. Wang, B. Li, P. N. Fung, and S. Hoi, “Instructblip: Towards general-purpose vision-language models with instruction tuning,” in *NeurIPS*, 2023, pp. 49 250–49 267.
- [24] Z. Cheng, S. Leng, H. Zhang, Y. Xin, X. Li, G. Chen, Y. Zhu, W. Zhang, Z. Luo, D. Zhao, and L. Bing, “Videollama 2: Advancing spatial-temporal modeling and audio understanding in video-llms,” *arXiv:2406.07476*, 2024.
- [25] L. Xu, Y. Zhao, D. Zhou, Z. Lin, S. K. Ng, and J. Feng, “Pllava: Parameter-free llava extension from images to videos for video dense captioning,” *arXiv:2404.16994*, 2024.
- [26] B. Huang, X. Wang, H. Chen, Z. Song, and W. Zhu, “Vtimellm: Empower llm to grasp video moments,” in *CVPR*, 2024, pp. 14 271–14 280.
- [27] S. Ren, L. Yao, S. Li, X. Sun, and L. Hou, “Timechat: A time-sensitive multimodal large language model for long video understanding,” in *CVPR*, 2024, pp. 14 313–14 323.
- [28] L. Qian, J. Li, Y. Wu, Y. Ye, H. Fei, T.-S. Chua, Y. Zhuang, and S. Tang, “Momentor: Advancing video large language model with fine-grained temporal reasoning,” in *ICML*, 2024, pp. 41 340–41 356.
- [29] M. Qu, X. Chen, W. Liu, A. Li, and Y. Zhao, “Chatvtg: Video temporal grounding via chat with video dialogue large language models,” in *CVPR*, 2024, pp. 1847–1856.
- [30] H. Qin, J. Xiao, and A. Yao, “Question-answering dense video events,” *arXiv:2409.04388*, 2024.
- [31] Y. Guo, J. Liu, M. Li, X. Tang, Q. Liu, and X. Chen, “Trace: Temporal grounding video llm via causal event modeling,” in *ICLR*, 2025.
- [32] Y. Wang, X. Meng, J. Liang, Y. Wang, Q. Liu, and D. Zhao, “Hawkeye: Training video-text llms for grounding text in videos,” *arXiv:2403.10228*, 2024.
- [33] X. Zeng, K. Li, C. Wang, X. Li, T. Jiang, Z. Yan, S. Li, Y. Shi, Z. Yue, Y. Wang et al., “Timesuite: Improving mllms for long video understanding via grounded tuning,” in *ICLR*, 2025.
- [34] H. Wang, Z. Xu, Y. Cheng, S. Diao, Y. Zhou, Y. Cao, Q. Wang, W. Ge, and L. Huang, “Grounded-videollm: Sharpening fine-grained temporal grounding in video large language models,” *arXiv:2410.03290*, 2024.
- [35] Y. Liu, K. Q. Lin, C. W. Chen, and M. Z. Shou, “Videomind: A chain-of-lora agent for long video reasoning,” *arXiv:2503.13444*, 2025.
- [36] C. Li, Z. Gan, Z. Yang, J. Yang, L. Li, L. Wang, J. Gao et al., “Multimodal foundation models: From specialists to general-purpose assistants,” *arXiv:2309.10020*, 2023.
- [37] Y. Zhu, X. Li, C. Liu, M. Zolfaghari, Y. Xiong, C. Wu, Z. Zhang, J. Tighe, R. Manmatha, and M. Li, “A comprehensive study of deep video action recognition,” *arXiv:2012.06567*, 2020.
- [38] M. Abdar, M. Kollati, S. Kuraparthi, F. Pourpanah, D. McDuff, M. Ghavamzadeh, S. Yan, A. Mohamed, A. Khosravi, E. Cambria et al., “A review of deep learning for video captioning,” *TPAMI*, pp. 1–20, 2024.
- [39] Z. Xing, Q. Feng, H. Chen, Q. Dai, H. Hu, H. Xu, Z. Wu, and Y.-G. Jiang, “A survey on video diffusion models,” *ACM Computing Surveys*, vol. 57, no. 2, pp. 1–42, 2024.
- [40] J. Zhang, J. Huang, S. Jin, and S. Lu, “Vision-language models for vision tasks: A survey,” *TPAMI*, vol. 46, no. 8, pp. 5625–5644, 2024.
- [41] X. Liu, X. Nie, Z. Tan, J. Guo, and Y. Yin, “A survey on natural language video localization,” *arXiv:2104.00234*, 2021.
- [42] Y. Yang, Z. Li, and G. Zeng, “A survey of temporal activity localization via language in untrimmed videos,” in *ICCST*, 2020, pp. 596–601.
- [43] X. Lan, Y. Yuan, X. Wang, Z. Wang, and W. Zhu, “A survey on temporal sentence grounding in videos,” *TOMCCAP*, vol. 19, no. 2, pp. 1–33, 2023.
- [44] H. Zhang, A. Sun, W. Jing, and J. T. Zhou, “Temporal sentence grounding in videos: A survey and future directions,” *TPAMI*, vol. 45, no. 8, pp. 10 443–10 465, 2023.
- [45] S. Zhang, H. Peng, J. Fu, and J. Luo, “Learning 2d temporal adjacent networks for moment localization with natural language,” in *AAAI*, 2020, pp. 12 870–12 877.
- [46] K. Q. Lin, P. Zhang, J. Chen, S. Pramanick, D. Gao, A. J. Wang, R. Yan, and M. Z. Shou, “Univtg: Towards unified video-language temporal grounding,” in *ICCV*, 2023, pp. 2794–2804.
- [47] W. Yang, T. Zhang, Y. Zhang, and F. Wu, “Local correspondence network for weakly supervised temporal sentence grounding,” *TIP*, vol. 30, pp. 3252–3262, 2021.
- [48] D. Liu, X. Qu, J. Dong, P. Zhou, Y. Cheng, W. Wei, Z. Xu, and Y. Xie, “Context-aware biaffine localizing network for temporal sentence grounding,” in *CVPR*, 2021, pp. 11 235–11 244.
- [49] S. Xiao, L. Chen, S. Zhang, W. Ji, J. Shao, L. Ye, and J. Xiao, “Boundary proposal network for two-stage natural language video localization,” in *AAAI*, 2021, pp. 2986–2994.
- [50] H. Zhang, A. Sun, W. Jing, L. Zhen, J. T. Zhou, and R. S. M. Goh, “Natural language video localization: A revisit in span-based question answering framework,” *TPAMI*, vol. 44, no. 8, pp. 4252–4266, 2021.
- [51] Y. Liu, Z. Ma, Z. Qi, Y. Wu, Y. Shan, and C. W. Chen, “Et bench: Towards open-ended event-level video-language understanding,” in *NeurIPS*, 2024, pp. 32 076–32 110.
- [52] L. Zhou, Y. Zhou, J. J. Corso, R. Socher, and C. Xiong, “End-to-end dense video captioning with masked transformer,” in *CVPR*, 2018, pp. 8739–8748.
- [53] V. Iashin and E. Rahtu, “Multi-modal dense video captioning,” in *CVPRW*, 2020, pp. 958–959.
- [54] J. Lei, T. L. Berg, and M. Bansal, “Detecting moments and highlights in videos via natural language queries,” in *NeurIPS*, 2021, pp. 11 846–11 858.
- [55] G. Chen, Y. Liu, Y. Huang, Y. He, B. Pei, J. Xu, Y. Wang, T. Lu, and L. Wang, “Cg-bench: Clue-grounded question answering benchmark for long video understanding,” *arXiv:2412.12075*, 2024.
- [56] H. Liu, X. Ma, C. Zhong, Y. Zhang, and W. Lin, “Timecraft: Navigate weakly-supervised temporal grounded video question answering via bi-directional reasoning,” in *ECCV*, 2025, pp. 92–107.
- [57] H. Zhang, X. Li, and L. Bing, “Video-llama: An instruction-tuned audio-visual language model for video understanding,”

in EMNLP, 2023, pp. 543–553.
- [58] B. Lin, Y. Ye, B. Zhu, J. Cui, M. Ning, P. Jin, and L. Yuan, “Video-llava: Learning united visual representation by alignment before projection,” arXiv:2311.10122, 2023.
- [59] K. Li, Y. He, Y. Wang, Y. Li, W. Wang, P. Luo, Y. Wang, L. Wang, and Y. Qiao, “Videochat: Chat-centric video understanding,” arXiv:2305.06355, 2023.
- [60] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in ICLR, 2020.
- [61] Q. Sun, Y. Fang, L. Wu, X. Wang, and Y. Cao, “Eva-clip: Improved training techniques for clip at scale,” arXiv:2303.15389, 2023.
- [62] Y. Fang, W. Wang, B. Xie, Q. Sun, L. Wu, X. Wang, T. Huang, X. Wang, and Y. Cao, “Eva: Exploring the limits of masked visual representation learning at scale,” in CVPR, 2023, pp. 19 358–19 369.
- [63] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark et al., “Learning transferable visual models from natural language supervision,” in ICML, 2021, pp. 8748–8763.
- [64] C. Feichtenhofer, Y. Li, K. He et al., “Masked autoencoders as spatiotemporal learners,” in NeurIPS, 2022, pp. 35 946–35 958.
- [65] Z. Tong, Y. Song, J. Wang, and L. Wang, “Videomae: Masked autoencoders are data-efficient learners for self-supervised video pre-training,” in NeurIPS, 2022, pp. 10 078–10 093.
- [66] L. Wang, B. Huang, Z. Zhao, Z. Tong, Y. He, Y. Wang, Y. Wang, and Y. Qiao, “Videomae v2: Scaling video masked autoencoders with dual masking,” in CVPR, 2023, pp. 14 549–14 560.
- [67] J. Wang, Y. Ge, R. Yan, Y. Ge, K. Q. Lin, S. Tsutsui, X. Lin, G. Cai, J. Wu, Y. Shan et al., “All in one: Exploring unified video-language pre-training,” in CVPR, 2023, pp. 6598–6608.
- [68] G. Sun, W. Yu, C. Tang, X. Chen, T. Tan, W. Li, L. Lu, Z. Ma, Y. Wang, and C. Zhang, “video-salmonn: Speech-enhanced audio-visual large language models,” in ICML, 2024, pp. 47 198–47 217.
- [69] S. Azad, V. Vineet, and Y. S. Rawat, “Hierarq: Task-aware hierarchical q-former for enhanced video understanding,” arXiv:2503.08585, 2025.
- [70] J.-B. Alayrac, J. Donahue, P. Luc, A. Miech, I. Barr, Y. Hasson, K. Lenc, A. Mensch, K. Millican, M. Reynolds et al., “Flamingo: a visual language model for few-shot learning,” in NeurIPS, 2022, pp. 23 716–23 736.
- [71] J. Li, D. Li, S. Savarese, and S. Hoi, “Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models,” in ICML, 2023, pp. 19 730–19 742.
- [72] Q. Ye, H. Xu, G. Xu, J. Ye, M. Yan, Y. Zhou, J. Wang, A. Hu, P. Shi, Y. Shi et al., “mplug-owl: Modularization empowers large language models with multimodality,” arXiv:2304.14178, 2023.
- [73] S. Huang, L. Dong, W. Wang, Y. Hao, S. Singhal, S. Ma, T. Lv, L. Cui, O. K. Mohammed, B. Patra et al., “Language is not all you need: Aligning perception with language models,” in NeurIPS, 2023, pp. 72 096–72 109.
- [74] H. Liu, C. Li, Y. Li, and Y. J. Lee, “Improved baselines with visual instruction tuning,” in CVPR, 2024, pp. 26 296–26 306.
- [75] F. Li, R. Zhang, H. Zhang, Y. Zhang, B. Li, W. Li, Z. Ma, and C. Li, “Llava-next-interleave: Tackling multi-image, video, and 3d in large multimodal models,” arXiv:2407.07895, 2024.
- [76] J. Ye, H. Xu, H. Liu, A. Hu, M. Yan, Q. Qian, J. Zhang, F. Huang, and J. Zhou, “mplug-owl3: Towards long image-sequence understanding in multi-modal large language models,” arXiv:2408.04840, 2024.
- [77] K. Chen, D. Shen, H. Zhong, H. Zhong, K. Xia, D. Xu, W. Yuan, Y. Hu, B. Wen, T. Zhang et al., “Evlm: An efficient vision-language model for visual understanding,” arXiv:2407.14177, 2024.
- [78] M. Shi, S. Wang, C.-Y. Chen, J. Jain, K. Wang, J. Xiong, G. Liu, Z. Yu, and H. Shi, “Slow-fast architecture for video multi-modal large language models,” arXiv:2504.01328, 2025.
- [79] A. Miech, D. Zhukov, J.-B. Alayrac, M. Tapaswi, I. Laptev, and J. Sivic, “Howto100m: Learning a text-video embedding by watching hundred million narrated video clips,” in ICCV, 2019, pp. 2630–2640.
- [80] M. Bain, A. Nagrani, G. Varol, and A. Zisserman, “Frozen in time: A joint video and image encoder for end-to-end retrieval,” in ICCV, 2021, pp. 1728–1738.
- [81] C. Schuhmann, R. Beaumont, R. Vencu, C. Gordon, R. Wightman, M. Cherti, T. Coombes, A. Katta, C. Mullis, M. Wortsman et al., “Laion-5b: An open large-scale dataset for training next generation image-text models,” in NeurIPS, 2022, pp. 25 278–25 294.
- [82] L. Li, Y. Yin, S. Li, L. Chen, P. Wang, S. Ren, M. Li, Y. Yang, J. Xu, X. Sun et al., “M^{3}it: A large-scale dataset towards multi-modal multilingual instruction tuning,” arXiv:2306.04387, 2023.
- [83] Z. Yin, J. Wang, J. Cao, Z. Shi, D. Liu, M. Li, X. Huang, Z. Wang, L. Sheng, L. Bai et al., “Lamm: Language-assisted multi-modal instruction-tuning dataset, framework, and benchmark,” in NeurIPS, 2023, pp. 26 650–26 685.
- [84] H. Shao, S. Qian, H. Xiao, G. Song, Z. Zong, L. Wang, Y. Liu, and H. Li, “Visual cot: Advancing multi-modal language models with a comprehensive dataset and benchmark for chain-of-thought reasoning,” in NeurIPS, 2024, pp. 8612–8642.
- [85] T. Gao, P. Chen, M. Zhang, C. Fu, Y. Shen, Y. Zhang, S. Zhang, X. Zheng, X. Sun, L. Cao et al., “Cantor: Inspiring multimodal chain-of-thought of mllm,” in ACM MM, 2024, pp. 9096–9105.
- [86] J. Wu, Z. Zhang, Y. Xia, X. Li, Z. Xia, A. Chang, T. Yu, S. Kim, R. A. Rossi, R. Zhang et al., “Visual prompting in multimodal large language models: A survey,” arXiv:2409.15310, 2024.
- [87] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen et al., “Lora: Low-rank adaptation of large language models,” in ICLR, 2022.
- [88] R. Pan, X. Liu, S. Diao, R. Pi, J. Zhang, C. Han, and T. Zhang, “Lisa: layerwise importance sampling for memory-efficient large language model fine-tuning,” in NeurIPS, 2024, pp. 57 018–57 049.
- [89] S.-Y. Liu, C.-Y. Wang, H. Yin, P. Molchanov, Y.-C. F. Wang, K.-T. Cheng, and M.-H. Chen, “Dora: Weight-decomposed low-rank adaptation,” in ICML, 2024, pp. 32 100–32 121.
- [90] W. Cai, J. Huang, S. Gong, H. Jin, and Y. Liu, “Mllm as video narrator: Mitigating modality imbalance in video moment retrieval,” arXiv:2406.17880, 2024.
- [91] S. Di and W. Xie, “Grounded question-answering in long egocentric videos,” in CVPR, 2024, pp. 12 934–12 943.
- [92] M. Zheng, X. Cai, Q. Chen, Y. Peng, and Y. Liu, “Training-free video temporal grounding using large-scale pre-trained models,” in ECCV, 2025, pp. 20–37.
- [93] H. Chen, X. Wang, H. Chen, Z. Song, J. Jia, and W. Zhu, “Grounding-prompter: Prompting llm with multimodal information for temporal sentence grounding in long videos,” arXiv:2312.17117, 2023.
- [94] Y. Xu, Y. Sun, Z. Xie, B. Zhai, and S. Du, “Vtg-gpt: Tuning-free zero-shot video temporal grounding with gpt,” Applied Sciences, vol. 14, no. 5, p. 1894, 2024.
- [95] H. Chen, X. Wang, H. Chen, Z. Zhang, W. Feng, B. Huang, J. Jia, and W. Zhu, “Verified: A video corpus moment retrieval benchmark for fine-grained video understanding,” arXiv:2410.08593, 2024.
- [96] H. Lee, S. Hong, M. Sung, and J. Choi, “Infusing environmental captions for long-form video language grounding,” arXiv:2408.02336, 2024.
- [97] D. Paul, M. R. Parvez, N. Mohammed, and S. Rahman, “Videolights: Feature refinement and cross-task alignment transformer for joint video highlight detection and moment retrieval,” arXiv:2412.01558, 2024.
- [98] Y. Sun, Y. Xu, Z. Xie, Y. Shu, and S. Du, “Gptsee: Enhancing moment retrieval and highlight detection via description-based similarity features,” SPL, vol. 31, pp. 521–525, 2024.
- [99] W. Liu, B. Miao, J. Cao, X. Zhu, B. Liu, M. Nasim, and A. Mian, “Context-enhanced video moment retrieval with large language models,” arXiv:2405.12540, 2024.
- [100] P. Bao, C. Kong, Z. Shao, B. P. Ng, M. H. Er, and A. C. Kot, “Vid-morp: Video moment retrieval pretraining from unlabeled videos in the wild,” arXiv:2412.00811, 2024.
- [101] Y. Xu, Y. Sun, B. Zhai, M. Li, W. Liang, Y. Li, and S. Du, “Zero-shot video moment retrieval via off-the-shelf multimodal large language models,” in AAAI, 2025, pp. 8978–8986.
- [102] S. Yu, J. Cho, P. Yadav, and M. Bansal, “Self-chained image-language model for video localization and question answering,” in NeurIPS, 2023, pp. 76 749–76 771.
- [103] K. Ma, X. Zang, Z. Feng, H. Fang, C. Ban, Y. Wei, Z. He, Y. Li, and H. Sun, “Llavilo: Boosting video moment retrieval via adapter-based multimodal modeling,” in ICCV, 2023, pp. 2798–2803.
- [104] Y. Liu, H. Hou, F. Ma, S. Ni, and F. R. Yu, “Mllm-ta: Leveraging multimodal large language models for precise temporal video grounding,” SPL, vol. 32, pp. 281–285, 2025.
- [105] W. Lu, J. Li, A. Yu, M.-C. Chang, S. Ji, and M. Xia, “Llava-mr: Large language-and-vision assistant for video moment retrieval,”

arXiv:2411.14505, 2024.
- [106] Y. Wu, X. Hu, Y. Sun, Y. Zhou, W. Zhu, F. Rao, B. Schiele, and X. Yang, “Number it: Temporal grounding videos like flipping manga,” arXiv:2411.10332, 2024.
- [107] A. Deng, Z. Gao, A. Choudhuri, B. Planche, M. Zheng, B. Wang, T. Chen, C. Chen, and Z. Wu, “Seq2time: Sequential knowledge transfer for video llm temporal grounding,” arXiv:2411.16932, 2024.
- [108] Y. Guo, J. Liu, M. Li, D. Cheng, X. Tang, D. Sui, Q. Liu, X. Chen, and K. Zhao, “Vtg-llm: Integrating timestamp knowledge into video llms for enhanced video temporal grounding,” in AAAI, 2025, pp. 3302–3310.
- [109] Z. Li, Q. Xu, D. Zhang, H. Song, Y. Cai, Q. Qi, R. Zhou, J. Pan, Z. Li, V. Tu et al., “Groundinggpt: Language enhanced multimodal grounding model,” in ACL, 2024, pp. 6657–6678.
- [110] T. Hannan, M. M. Islam, J. Gu, T. Seidl, and G. Bertasius, “Revisionillm: Recursive vision-language model for temporal grounding in hour-long videos,” arXiv:2411.14901, 2024.
- [111] D.-A. Huang, S. Liao, S. Radhakrishnan, H. Yin, P. Molchanov, Z. Yu, and J. Kautz, “Lita: Language instructed temporal-localization assistant,” in ECCV, 2025, pp. 202–218.
- [112] X. Wang, F. Cheng, Z. Wang, H. Wang, M. M. Islam, L. Torresani, M. Bansal, G. Bertasius, and D. Crandall, “Timerefine: Temporal grounding with time refining video llm,” arXiv:2412.09601, 2024.
- [113] H. Li, J. Chen, Z. Wei, S. Huang, T. Hui, J. Gao, X. Wei, and S. Liu, “Llava-st: A multimodal large language model for fine-grained spatial-temporal understanding,” arXiv:2501.08282, 2025.
- [114] S. Chen, X. Lan, Y. Yuan, Z. Jie, and L. Ma, “Timemarker: A versatile video-llm for long and short video understanding with superior temporal localization ability,” arXiv:2411.18211, 2024.
- [115] Q. Chen, S. Di, and W. Xie, “Grounded multi-hop videoqa in long-form egocentric videos,” in AAAI, 2025, pp. 2159–2167.
- [116] M. Nie, D. Ding, C. Wang, Y. Guo, J. Han, H. Xu, and L. Zhang, “Slowfocus: Enhancing fine-grained temporal understanding in video llm,” in NeurIPS, 2024.
- [117] B. Meinardus, A. Batra, A. Rohrbach, and M. Rohrbach, “The surprising effectiveness of multimodal large language models for video moment retrieval,” arXiv:2406.18113, 2024.
- [118] F. J. Fateh, U. Ahmed, H. Khan, M. Z. Zia, and Q.-H. Tran, “Video llms for temporal reasoning in long videos,” arXiv:2412.02930, 2024.
- [119] Y. Wang, Y. Wang, P. Wu, J. Liang, D. Zhao, Y. Liu, and Z. Zheng, “Efficient temporal extrapolation of multimodal large language models with temporal grounding bridge,” in EMNLP, 2024, pp. 9972–9987.
- [120] X. Li, B. Wang, G. Shi, C. Feng, and J. Teng, “Mitigating the discrepancy between video and text temporal sequences: A time-perception enhanced video grounding method for llm,” in COLING, 2025, pp. 9804–9813.
- [121] Z. Yan, Z. Li, Y. He, C. Wang, K. Li, X. Li, X. Zeng, Z. Wang, Y. Wang, Y. Qiao et al., “Task preference optimization: Improving multimodal large language models with vision task alignment,” arXiv:2412.19326, 2024.
- [122] J. Wang, Z. Liu, Y. Li, J. Ge, H. Xie, Y. Zhang et al., “Spacevllm: Endowing multimodal large language model with spatio-temporal video grounding capability,” arXiv:2503.13983, 2025.
- [123] Z. Pang, M. Otani, and Y. Nakashima, “Measure twice, cut once: Grasping video structures and event semantics with llms for video temporal localization,” arXiv:2503.09027, 2025.
- [124] Y. Wang, Z. Wang, B. Xu, Y. Du, K. Lin, Z. Xiao, Z. Yue, J. Ju, L. Zhang, D. Yang, X. Fang, Z. He, Z. Luo, W. Wang, J. Lin, J. Luan, and Q. Jin, “Time-r1: Post-training large vision language model for temporal video grounding,” arXiv:2503.13377, 2025.
- [125] H. Zhao, G.-P. Ji, R. Yan, H. Xiong, and Z. Li, “Videoexpert: Augmented llm for temporal-sensitive video understanding,” arXiv:2504.07519, 2025.
- [126] X. Li, Z. Yan, D. Meng, L. Dong, X. Zeng, Y. He, Y. Wang, Y. Qiao, Y. Wang, and L. Wang, “Videochat-r1: Enhancing spatio-temporal perception via reinforcement fine-tuning,” arXiv:2504.06958, 2025.
- [127] F. Luo, S. Lou, C. Chen, Z. Wang, C. Li, W. Shen, J. Guo, P. Li, M. Yan, J. Zhang et al., “Museg: Reinforcing video temporal understanding via timestamp-aware multi-segment grounding,” arXiv:2505.20715, 2025.
- [128] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Rozière, N. Goyal, E. Hambro, F. Azhar et al., “Llama: Open and efficient foundation language models,” arXiv:2302.13971, 2023.
- [129] K. Grauman, A. Westbury, E. Byrne, Z. Chavis, A. Furnari, R. Girdhar, J. Hamburger, H. Jiang, M. Liu, X. Liu et al., “Ego4d: Around the world in 3,000 hours of egocentric video,” in CVPR, 2022, pp. 18 995–19 012.
- [130] OpenAI, “Gpt-4o,” 2024. [Online]. Available: https://openai.c om/index/hello-gpt-4o/
- [131] G. Team, P. Georgiev, V. I. Lei, R. Burnell, L. Bai, A. Gulati, G. Tanzer, D. Vincent, Z. Pan, S. Wang et al., “Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context,” arXiv:2403.05530, 2024.
- [132] M. Maaz, H. Rasheed, S. Khan, and F. S. Khan, “Video-chatgpt: Towards detailed video understanding via large vision and language models,” in ACL, 2024.
- [133] N. Reimers and I. Gurevych, “Sentence-bert: Sentence embeddings using siamese bert-networks,” in EMNLP, 2019, pp. 3982–3992.
- [134] J. Chen, D. Zhu, X. Shen, X. Li, Z. Liu, P. Zhang, R. Krishnamoorthi, V. Chandra, Y. Xiong, and M. Elhoseiny, “Minigpt-v2: large language model as a unified interface for vision-language multi-task learning,” arXiv:2310.09478, 2023.
- [135] A. Yang, B. Xiao, B. Wang, B. Zhang, C. Bian, C. Yin, C. Lv, D. Pan, D. Wang, D. Yan et al., “Baichuan 2: Open large-scale language models,” arXiv:2309.10305, 2023.
- [136] K. C. Fraser and S. Kiritchenko, “Examining gender and racial bias in large vision-language models using a novel dataset of parallel images,” in EACL, 2024, pp. 690–713.
- [137] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. Li, Y. Wu et al., “Deepseekmath: Pushing the limits of mathematical reasoning in open language models,” arXiv:2402.03300, 2024.
- [138] R. Zellers, X. Lu, J. Hessel, Y. Yu, J. S. Park, J. Cao, A. Farhadi, and Y. Choi, “Merlot: Multimodal neural script knowledge models,” in NeurIPS, 2021, pp. 23 634–23 651.
- [139] Y. Wang, Y. He, Y. Li, K. Li, J. Yu, X. Ma, X. Li, G. Chen, X. Chen, Y. Wang et al., “Internvid: A large-scale video-text dataset for multimodal understanding and generation,” arXiv:2307.06942, 2023.
- [140] R. Zellers, J. Lu, X. Lu, Y. Yu, Y. Zhao, M. Salehi, A. Kusupati, J. Hessel, A. Farhadi, and Y. Choi, “Merlot reserve: Neural script knowledge through vision and language and sound,” in CVPR, 2022, pp. 16 375–16 387.
- [141] Y. Zhai, S. Tong, X. Li, M. Cai, Q. Qu, Y. J. Lee, and Y. Ma, “Investigating the catastrophic forgetting in multimodal large language models,” arXiv:2309.10313, 2023.
- [142] S. Chen, W. Jiang, W. Liu, and Y.-G. Jiang, “Learning modality interaction for temporal sentence localization and event captioning in videos,” in ECCV, 2020, pp. 333–351.
- [143] H. Wang, Z.-J. Zha, L. Li, D. Liu, and J. Luo, “Structured multi-level interaction network for video moment localization via language query,” in CVPR, 2021, pp. 7026–7035.
- [144] J. Wang, L. Ma, and W. Jiang, “Temporally grounding language queries in videos by contextual boundary-aware prediction,” in AAAI, 2020, pp. 12 168–12 175.
- [145] Y.-W. Chen, Y.-H. Tsai, and M.-H. Yang, “End-to-end multi-modal video temporal grounding,” in NeurIPS, 2021, pp. 28 442–28 453.
- [146] S. Chen, Y. Wu, C. Wang, S. Liu, D. Tompkins, Z. Chen, and F. Wei, “Beats: Audio pre-training with acoustic tokenizers,” arXiv:2212.09058, 2022.
- [147] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “Bert: Pre-training of deep bidirectional transformers for language understanding,” in NAACL, 2019, pp. 4171–4186.
- [148] J. Gao, C. Sun, Z. Yang, and R. Nevatia, “Tall: Temporal activity localization via language query,” in ICCV, 2017, pp. 5267–5275.
- [149] L. Zhou, C. Xu, and J. Corso, “Towards automatic learning of procedures from web instructional videos,” in AAAI, 2018, pp. 7590–7598.
- [150] G. A. Sigurdsson, G. Varol, X. Wang, A. Farhadi, I. Laptev, and A. Gupta, “Hollywood in homes: Crowdsourcing data collection for activity understanding,” in ECCV, 2016, pp. 510–526.
- [151] F. Caba Heilbron, V. Escorcia, B. Ghanem, and J. Carlos Niebles, “Activitynet: A large-scale video benchmark for human activity understanding,” in CVPR, 2015, pp. 961–970.
- [152] J. Xiao, X. Shang, A. Yao, and T.-S. Chua, “Next-qa: Next phase of question-answering to explaining temporal actions,” in CVPR, 2021, pp. 9777–9786.
- [153] R. Hu, H. Xu, M. Rohrbach, J. Feng, K. Saenko, and T. Darrell,

“Natural language object retrieval,” in *CVPR*, 2016, pp. 4555–4564.
- [154] S. Fujita, T. Hirao, H. Kamigaito, M. Okumura, and M. Nagata, “Soda: Story oriented dense video captioning evaluation framework,” in *ECCV*, 2020, pp. 517–531.
- [155] S. Banerjee and A. Lavie, “Meteor: An automatic metric for mt evaluation with improved correlation with human judgments,” in *ACL Workshop*, 2005, pp. 65–72.
- [156] R. Vedantam, C. Lawrence Zitnick, and D. Parikh, “Cider: Consensus-based image description evaluation,” in *CVPR*, 2015, pp. 4566–4575.
- [157] W. Liu, T. Mei, Y. Zhang, C. Che, and J. Luo, “Multi-task deep visual-semantic embedding for video thumbnail selection,” in *CVPR*, 2015, pp. 3707–3715.
- [158] Y. Zhong, W. Ji, J. Xiao, Y. Li, W. Deng, and T.-S. Chua, “Video question answering: Datasets, algorithms and challenges,” in *EMNLP*, 2022, pp. 6439–6455.
- [159] X. Wang, Q. Si, J. Wu, S. Zhu, L. Cao, and L. Nie, “Retake: Reducing temporal and knowledge redundancy for long video understanding,” *arXiv:2412.20504*, 2024.
- [160] Y. Li, C. Wang, and J. Jia, “Llama-vid: An image is worth 2 tokens in large language models,” in *ECCV*, 2024, pp. 323–340.
- [161] I. Viertola, V. Iashin, and E. Rahtu, “Temporally aligned audio for video with autoregression,” in *ICASSP*, 2025, pp. 1–5.
- [162] G. Yariv, I. Gat, S. Benaim, L. Wolf, I. Schwartz, and Y. Adi, “Diverse and aligned audio-to-video generation via text-to-video model adaptation,” in *AAAI*, 2024, pp. 6639–6647.
- [163] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, “Robust speech recognition via large-scale weak supervision,” in *ICML*, 2023, pp. 28 492–28 518.