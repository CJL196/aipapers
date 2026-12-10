# 思考后验证：面向长视频理解的假设-验证多智能体框架

王正$^{1,2}$ 陈浩然$^{1}$ 秦浩轩$^{1}$ 魏志鹏$^{3}$ 钱天问$^{4}$ {zhengwang, 211124120004, 302023315145, congbai}@zjut.edu.cn, zwei@icsi.berkeley.edu, twqian@cs.ecnu.edu.cn $^{1}$ 浙江工业大学计算机学院，中国浙江 $^{2}$ 浙江省视觉信息智能处理重点实验室，中国浙江 $^{3}$ 加州大学伯克利分校，美国加利福尼亚州 $^{4}$ 华东师范大学计算机科学与技术学院，中国上海

## 摘要

长视频理解面临诸多挑战，主要源于密集的视频冗余、长程时间依赖关系，以及基于链式推理和检索的智能体容易积累语义漂移和相关性驱动错误。我们认为，长视频推理不应始于反应式检索，而应从审慎的任务建模开始：模型必须首先阐明，对于每个候选答案而言，视频中哪些内容必须为真。这一“先思考后查找”的原则催生了 VideoHV-Agent 框架，该框架将视频问答重构为一个结构化的假设-验证过程。具体而言，基于视频摘要，Thinker（思考者）将候选答案重写为可检验的假设；Judge（裁判）推导出一个判别性线索，指明需要核查的具体证据；Verifier（验证器）利用局部细粒度的视频内容对线索进行定位与测试；Answer（回答）智能体则整合经过验证的证据以生成最终答案。在三个长视频理解基准上的实验表明，VideoHV-Agent 在保持最先进准确率的同时，提供了更强的可解释性、更优的逻辑严谨性以及更低的计算成本。我们将代码公开如下：https://github.com/Haorane/VideoHV-Agent。

## 1. 引言

大语言模型（LLM）显著提升了视频理解能力，展现出强大的多模态理解力以及新兴的长程推理能力。然而，长视频问答（VideoQA）仍具挑战性：模型必须处理密集且冗余的内容，并在广阔的时间跨度上进行推理，这往往导致信息过载和级联推理错误 $[42]$ 。尽管思维链（CoT）提示引入了逐步推理机制 $[3]$ ，但长的推理链容易引发语义漂移和误差累积 $[4, 33]$ 。此外，逐帧处理计算成本高昂，且会导致无关内容的混杂。

![](images/1.jpg)  
Figure 1. From correlation-based search to hypothesis verification: prior agents search and aggregate related clips, while VideoHV-Agent verifies testable clues with focused visual evidence.

为应对扩展的时间尺度，主流方法通常采用两种策略：(i) 通过关键帧/片段选择对输入进行降采样 $[25, 40]$；或 (ii) 采用多阶段流水线，先定位候选时刻，再对其进行推理 $[17, 23, 24]$。近期，基于智能体（agent-based）的框架 $[5, 18, 35]$ 已成为长视频理解的一种有前景的方法。这些系统通常利用大语言模型（LLM）的观察、推理和行动能力。它们使用预训练的图像描述模型获取离线文本描述，然后让智能体规划多步信息检索：迭代地搜索并聚合在语义上与问题相关的视频片段。然而，现有的基于智能体的框架本质上仍由相关性驱动。一方面，大多数规划器将视频的复杂性分解为视频长度、冗余性和细粒度信息等维度，却忽视了问题的复杂性，例如多实体间的组合约束、时间顺序以及因果前置条件，而这些对于长形式视频问答（VideoQA）至关重要。因此，长程推理能力依然薄弱，早期的检索错误往往会在后续步骤中传播 $[19, 34]$。另一方面，检索被视为一种反应式过程。智能体反复搜索与当前计划相关性的片段，然后根据所获取的内容重新规划，导致昂贵的试错循环，且未明确检查证据是否实际支持或反驳某个候选答案。因此，长形式视频问答的核心难点不仅在于定位相关片段，更在于首先确定应当寻找什么。我们认为，推理应从 deliberate task formulation（深思熟虑的任务构建）开始：在收集证据之前，系统必须阐明对于每个可能的答案成立，视频中必须满足哪些条件。这一“先思考后查找”的原则将长视频推理重构为一种结构化探究，而非纯粹由相关性驱动的搜索，如图 1 所示。

为此，我们提出了 VideoHV-Agent，这是一个多智能体框架，将长视频理解重构为假设-验证过程，从而实现了“先思考后验证”的原则。在获取采样帧的文本描述后，我们首先构建一个基于查询条件的视频摘要，以快速评估在粗略证据下哪些答案是合理的。随后，我们可以推理出哪些答案可能是正确的以及原因何在。由于该摘要本质上较为粗略，这一初步推理具有不确定性，必须转化为具体的信息需求。VideoHV-Agent 通过两阶段推理流程解决这一问题。在第一阶段，Thinker 智能体将每个答案选项重写为一个明确的、可测试的假设，具体规定关键实体、动作及时间因果约束；同时，Judge 智能体生成一个简洁的线索，捕捉区分各假设所需的最小视觉观察信息。在第二阶段，Verifier 智能体将上述线索锚定于视频中，定位少量相关片段，并调用细粒度描述来检验观测到的证据是否支持、部分支持或反驳该线索。最后，Answer 智能体将经过验证的证据与摘要上下文相结合，提供带有透明推理链的答案。通过将基于相关性检索转变为假设-验证机制，VideoHV-Agent 能够实现基于证据、逻辑一致且可解释的长视频问答推理。综上所述，我们的主要贡献如下：
- 我们引入了一种用于长视频问答的假设-验证范式，其推理过程首先构建可测试的假设，然后针对视频证据对其进行验证。
- 我们将此范式实现为一个多智能体框架 VideoHV-Agent，其中包含生成假设的 Thinker 智能体、提炼判别性线索的 Judge 智能体、执行线索引导的证据收集与验证并进行详细视频分析的 Verifier 智能体，以及将已验证证据整合至最终决策中的 Answer 智能体。
- 在三个长视频理解基准上的大量实验表明，VideoHV-Agent 达到了最先进的性能，同时在可解释性、逻辑准确性和计算效率方面均有提升。

## 2. 相关工作

## 2.1. 思维链推理

思维链（Chain-of-Thought, CoT）提示 $[36]$ 已被广泛采用，以引导长视频理解中的多步推理。它使大语言模型能够将复杂问题分解为中间步骤，从而模拟人类的解题过程。ViQAgent $[24]$ 将 CoT 推理与视觉定位相结合，利用追踪对象将推理步骤与视频内容对齐。TraveLER $[27]$ 采用智能体管道执行“询问-定位-评估-重规划”循环，其中每个子问题被依次推导并回答。VideoINSTA $[18]$ 通过引入基于事件和基于上下文的信息以及多轮自我反思推理机制，提升了时空推理能力，从而增强了自信的自我评估。AoTD $[28]$ 将自动生成的思维链（CoTs）纳入指令微调过程，证明了构建精心设计的 CoT 对于指令微调的重要性。尽管取得了这些进展，但基于 CoT 的系统在长视频上下文中往往仍较为脆弱，原因在于语义漂移，即早期的推理错误会不断累积。此外，大多数此类系统缺乏显式的中间推理结果验证机制，使其容易受到幻觉或错误假设传播的影响。

## 2.2. 长视频的高效上下文化

为减轻长视频的处理负担，多种方法在推理前对视频上下文进行抽象或压缩。LVNet [25] 和 VideoTree [35] 分别通过基于关键词的帧选择和层次聚类来减小输入规模。VideoMindPlace [10] 进一步通过布局映射和手物交互组织活动区域，以提升空间对齐能力。LLoVi [40] 采用短时视觉描述器对片段进行摘要，随后由大语言模型（LLM）聚合这些摘要以实现更高效的长程理解。VideoAgent [5] 构建显著对象与事件的记忆库，从而实现更具针对性的推理。另一种高效处理长上下文的途径是引入检索增强生成（RAG）。Video-RAG [21] 从视频中提取用于光学字符识别（OCR）、自动语音识别（ASR）及目标信息的辅助检索请求，并将提取出的辅助文本与查询和视频结合以生成响应。相比之下，基于定位的方法试图在推理过程中缩小搜索窗口。TraveLER [27] 在子问题回答阶段利用定位技术，基于关键帧相关性检索相关时刻。MoReVQA [23] 提出了一种具备定位与推理能力的多阶段规划机制。尽管这些策略提升了效率并改善了视觉对齐效果，但它们通常依赖于静态流水线，无法动态回溯原始证据。重要的是，它们在推理各阶段缺乏逻辑验证，限制了其在多步推理设置中的可靠性。

## 2.3. 专用智能体框架

随着大型视觉语言模型（LVLMs）的出现，基于智能体的系统已成为提升模块化能力的重要范式。例如，VideoAgent [31] 构建了一个具备预测答案、自我反思以及发现缺失信息能力的智能体流水线。VideoAgent [5] 构建了结构化记忆模块以存储时空信息，并支持跨长序列的交互式规划。MASR [2] 在基于智能体的框架中引入了一种分层、由粗到细的注意力聚焦机制。OmAgent [42] 将视频理解（LVU）表述为检索与生成过程，并采用分治策略进行任务规划与执行。ViQAgent [24] 将思维链（CoT）框架与由专用对象定位模型驱动的具身推理相结合。VideoAgent2 [44] 执行不确定性引导的信息检索，并在专用工具模型的协助下，每轮调整检索计划以收集额外信息。这些基于智能体的设计证明了在长视频处理中将规划、摘要和行动分离的重要性，为跨视频时间线的模块化推理奠定了基础。

## 2.4. 多智能体协作框架

一种较新的趋势涉及用于视频理解的协作式多智能体框架。TraveLER $[27]$ 通过将其分布式部署于专用的大语言模型（LLM）智能体，成为这一范式的典型代表。类似地，VideoMultiAgents $[13]$ 引入了特定模态的智能体，每个智能体专注于处理如视觉或语言等特定的输入类型。VideoMind $[20]$ 则利用低秩自适应（LoRA）微调技术 $[9]$，将单个大型视觉语言模型（LVLM）适配为四个具有特定角色的智能体。尽管这些架构开始模拟集体智能，但大多数实现仍采用静态或松耦合的流程，缺乏智能体间的显式验证机制及动态反馈回路。它们倾向于按模态或功能对任务进行划分，但在利用推理能力以实现可验证的协作方面尚存不足。

## 3. 方法

## 3.1. 问题设定

给定长视频 $V = \{f_{t}\}_{t=1}^{L}$ 和带有多个选项的问题 Q，其中选项为 $O = \{o_{i}\}$ ，我们的目标是返回一个答案 A，该答案由明确且详细的视频证据 E 支持。

## 3.2. 整体框架

我们提出 VideoHV-Agent，这是一个如图 2 所示的包含三个阶段的框架：上下文摘要、两步推理和证据整合。两步推理阶段将长视频问答重构为假设-验证过程，该过程可通过自我精炼循环进行迭代。伪代码如算法 1 所示。具体而言，VideoHV-Agent 主要包含四个协同智能体。在假设生成步骤中，Thinker 智能体观察摘要后的视频描述，并为候选答案提出可测试的假设 $H$；Judger 智能体评估其质量，并推导出一个简洁的线索 $\kappa$，以明确需要验证的内容。在验证步骤中，Verifier 智能体在视频中对该线索进行定位（grounding），收集视觉证据 $E$ 对其进行测试；一旦线索得到验证（由验证状态 $S$ 表示），Answer 智能体结合摘要与收集的证据，生成最终答案 $A$。该框架实现了对长视频内容的可解释、基于证据的推理。

## 3.2.1. 上下文摘要

为解决长视频中的冗余和复杂时序结构问题，我们遵循先前工作 $[31, 44]$ ，首先通过图像描述（captioning）将每帧转换为文本描述 $P_{v}$ ，然后从帧级描述中导出一个紧凑的、以查询条件为依赖的摘要 $P_{s}$ 。尽管摘要生成步骤依赖于问题，因此无法完全离线执行，但与需要重复进行视觉编码的帧级描述相比，其计算开销较轻。在以往的方法中，帧级描述和摘要被简单地拼接成一个长的上下文序列 $[31]$ ，模型同时用于局部推理和全局推理，导致时间成本随帧数线性增长。相比之下，我们将两者的角色解耦：帧级描述仅用于片段定位（clip grounding），而简洁的摘要则用于其他阶段的全局推理。该设计在必要时保留详细信息，同时保持整体上下文的紧凑性并提高处理效率。

## 3.2.2. 两步推理

鉴于摘要，VideoHV-Agent 能够快速缩小可能的答案范围，但仅凭摘要不足以可靠地解答问题。此外，直接对所有帧级描述进行推理也不切实际：这不仅耗时，而且描述主要关注显著内容，往往缺失精确回答所需细粒度关系或事件。因此，VideoHV-Agent 采用两步假设验证过程。首先，它推断摘要中可能缺失的信息，并提出明确构想潜在未见上下文的假设。然后，它执行验证步骤，检查详细视觉证据是否满足这些假设，从而实现准确且高效长视频推理。以下概述该两步推理流程，完整方法细节见第3.3节。

![](images/2.jpg)  
Figure 2. Overview of the proposed VideoHV-Agent framework. The framework first (a) summarizes the long video captions, then performs (b) two-step reasoning where a Thinker and a Judge agent rewrite options into hypotheses and a discriminative clue, and a Verifier agent grounds this clue to collect visual evidence, finally an Answer agent integrates the evidence to (c) answer the question.

假设生成。基于摘要化的视频上下文，Thinker 智能体将每个答案候选项 $o_{i}$ 重写为一个可检验的假设 $h_{i}$，该假设明确了为使 $o_{i}$ 成立，视频中必须为真的条件。逐一直接验证所有假设会忽略它们之间的逻辑关系。为解决这一问题，我们引入一个 Judge 智能体来评估假设集，并归纳出一个判别性线索 $\kappa$，该线索浓缩了区分这些假设所需检查的关键差异。 假设验证。在线索 $\kappa$ 的指导下，Verifier 智能体定位评估 $\kappa$ 所需的最小时间上下文，以收集证据；调用细粒度工具（例如详细描述）以获取证据；并输出结构化的状态 status($\kappa$) $\in$ {VERIFIED, PARTIAL, NOT\_VERIFIED} 以及简洁的理由。

## 3.2.3. 自我完善循环

为提升鲁棒性，VideoHV-Agent 引入了一种模拟人类假设修正过程的自我精炼机制。当验证状态不明确时，系统会重新生成更精炼的假设与更新后的线索，以进行额外一轮推理阶段。该过程使用两种再生提示：(i) 特异性增强，在验证失败时使假设更加具体且可检验；(ii) 判别力增强，在假设重叠时提高语义对比度。这确保每一轮推理循环都能逐步提升假设的清晰度与验证的精确性，从而得出稳定且逻辑严密的结论。

## 3.2.4. 证据整合

在最后阶段，整合所有验证结果以推断最合理的答案。结合汇总的上下文与经过验证的证据，视频信息足以解答该问题。答案智能体重新评估每个候选选项，检查其与证据是否存在冲突，并构建推理链，阐明所测试的内容、观察到的现象以及得到支持或反驳的依据。最终预测通过明确的、基于证据的推理过程生成。

## 3.3. 两步推理的细节

## 3.3.1. 第一步：假设

假设生成。我们将答案形成过程建模为假设起草：针对每个候选选项 $o_{i}$，Thinker Agent 生成一个可检验的假设 $h_{i}$，若该假设在视频中得到观察证实，则 $o_{i}$ 即为正确。假设 $h_{i}$ 明确了使 $o_{i}$ 成立所必须满足的视频内容，具体指明显著实体/对象、动作/事件以及时间/因果约束。在生成假设之前，Thinker Agent 仅利用摘要上下文过滤掉无意义或明显错误的选项，从而减少后续验证步骤中的无关噪声，并避免不必要的推理成本。形式上，我们将选项集 $O = \{o_{i}\}$ 映射到假设集 $H = \{h_{i}\}$，二者保持一一对应关系，以备后续验证使用。线索生成。为了增强判别力，Judge Agent 进一步为假设集 $H$ 生成一条简洁的线索 $\kappa$。该线索总结了能够区分 $h_{i}$ 与其他竞争假设的最小观察信息，例如特定的物体交互、事件顺序或仅在 $h_{i}$ 为真时才成立的视觉结果。此线索为 Verification 步骤中的 Verifier Agent 提供聚焦指导，明确需要检查的内容以及何种证据可以支持或反驳该假设。

## 3.3.2. 第二步：验证

时间定位。给定线索 $\kappa$，验证器利用帧级描述来定位最可能包含该线索的时间窗口，重点在于捕捉决定性证据中的片段细节，而非分析整个视频。详细描述。在选定时间戳范围后，验证器会重新访问窗口内的原始帧，并调用细粒度描述以提取用于验证的详细证据，确保系统的能力不受初始视觉到文本转换的限制。每次调用最多处理五帧。

线索验证。$\kappa$ 的线索验证状态为 status( $\kappa$ ) $\in$ {VERIFIED, PARTIAL, NOT\_VERIFIED} 之一，并附带简洁的理由（时间戳、实体、关系）。VERIFIED 表示该线索可由证据验证，且结合汇总上下文可据此线索得出答案。随后，验证器智能体将所有收集到的证据综合为一份记录逻辑推理过程的推理轨迹，供回答智能体进一步使用。PARTIAL 表示线索的部分内容已通过观察得到验证，但仍需补充其他证据。由于单轮证据收集可能不充分或易出错，当当前评估结果不明确时，验证器可触发额外的收集轮次，并明确指定所需的进一步观察内容及帧范围。接着，VideoHV-Agent 执行一个仅用于验证的小型自我优化循环，从新时间戳中检索详细描述，并将其整合到推理上下文中。NOT\_VERIFIED 状态表明智能体发现该线索次优，应与假设一同重新生成。当呈现 NOT\_VERIFIED 状态时，将激活大型假设-验证自我优化循环。
<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
算法 1 VideoHV-Agent 要求：视频 V；问题 Q；答案选项 O；帧级描述 $P_{v}$ ；大语言模型 $F_{llm}$ ；视频摘要器 $F_{vs}$ ；确保：假设 H；线索 $\kappa$ ；证据 E；验证状态 S；最终答案 A； 1: // 上下文摘要 2: $\mathcal{P}_{f} \leftarrow F_{vc}(V)$ 3: $\mathcal{P}_{s} \leftarrow F_{vs}(\mathcal{P}_{f}, Q)$ 4: // 两阶段推理 5: for t=1 to T do 6: 步骤 1：假设生成 7: $H \leftarrow F_{llm}(Q, O, \mathcal{P}_{s}, prompt_{\text{Hypothesis}})$ 8: $\kappa \leftarrow F_{llm}(H, \mathcal{P}_{s}, prompt_{\text{Judge}})$ 9: 步骤 2：假设验证 10: $E \leftarrow F_{llm}(\kappa, \mathcal{P}_{f}, prompt_{\text{Evidence}})$ 11: $S \leftarrow F_{llm}(\kappa, E, prompt_{\text{Verify}})$ 12: if S == NOT_VERIFIED then 13: continue 14: else 15: break 16: end if 17: end for 18: // 证据整合 19: $A \leftarrow F_{llm}(Q, O, \mathcal{P}_{s}, \kappa, E, prompt_{\text{Answer}})$ 20: return A
</div>

## 4. 实验

## 4.1. 数据集与评估指标

我们在准确率指标下将 VideoHV-Agent 与强大的零样本和监督基线模型进行比较，并在三个多项选择题视频问答基准上评估其性能：(i) EgoSchema $[22]$ 是一个基于 Ego4D 构建的大规模仅测试基准，旨在评估对时长为 3 分钟的第一人称视频的深层推理能力。该基准包含来自 250 多个小时真实世界影像的 5,000 道多项选择题，其中 500 道公开标注的问题用于验证。(ii) NextQA $[37]$ 强调自然日常视频中因果和时序推理。它包括 5,440 个视频和 48,000 个问题，平均时长为 43 秒。我们在包含 570 个视频和 5,000 个问题的验证集上进行评估。(iii) IntentQA $[15]$ 侧重于理解叙事视频中角色的意图。它包含 4,303 个视频和 16,000 个问答对，其中测试集包含 567 个视频和 2,134 个问题。关于较长视频（VideoMME-L $[6]$）的结果见补充材料。

## 4.2. 实现细节

我们在实验中以每秒 1 帧（fps）的速率提取所有视频帧。遵循文献 [31, 44] 中的设置，我们采用基于片段（clip-based）的图像描述模型 LaViLa [43] 作为 EgoSchema 数据集的帧级描述生成器；对于 NextQA 和 IntentQA 数据集，则使用 CogAgent [8] 生成帧级描述。所有四个智能体均选用 GPT-4o [11] 作为大语言模型（LLM）主干网络。其他备选主干网络的详细信息见补充材料。在验证阶段进行细粒度描述时，我们也采用 GPT-4o 来生成分层细致的文本描述。

Table 1. Zero-Shot Performance on EgoSchema subset compared to the state of the art.

<table><tr><td>Method</td><td>Accuracy (%)</td></tr><tr><td>TS-LLAVA [26]</td><td>57.8</td></tr><tr><td>HCQA [41]</td><td>58.8</td></tr><tr><td>VideoAgent [31]</td><td>60.2</td></tr><tr><td>VideoTree [35]</td><td>66.2</td></tr><tr><td>LVNet [25]</td><td>68.2</td></tr><tr><td>Tarsier [29]</td><td>68.6</td></tr><tr><td>LifelongMemory [32]</td><td>72.0</td></tr><tr><td>VideoMultiAgents [13]</td><td>75.4</td></tr><tr><td>VideoAgent2 [44]</td><td>80.6</td></tr><tr><td>VideoHV-Agent</td><td>81.0</td></tr></table>

Table 2. Results on NextQA dataset compared to the state of the art.

<table><tr><td>Method</td><td>val set</td><td>ATP-hard subset</td></tr><tr><td colspan="3">Supervised</td></tr><tr><td>ViLA [30]</td><td>74.4</td><td>-</td></tr><tr><td>VideoChat2 [16]</td><td>79.5</td><td>68.2</td></tr><tr><td>LLaVA-OV [14]</td><td>80.2</td><td>-</td></tr><tr><td>LinVT-Qwen2-VL [7]</td><td>85.5</td><td>69.1</td></tr><tr><td colspan="3">Zero-shot</td></tr><tr><td>SeViLA [39]</td><td>63.6</td><td>50.8</td></tr><tr><td>VideoAgent [31]</td><td>71.3</td><td>58.4</td></tr><tr><td>TS-LLAVA [26]</td><td>73.6</td><td>-</td></tr><tr><td>LLoVi [40]</td><td>73.8</td><td>-</td></tr><tr><td>VideoMultiAgents [13]</td><td>79.6</td><td>-</td></tr><tr><td>VideoAgent2 [44]</td><td>80.5</td><td>68.2</td></tr><tr><td>VideoHV-Agent</td><td>80.7</td><td>71.2</td></tr></table>

## 4.3. 主要结果

如表1、表2和表3所示，VideoHV-Agent在所有数据集的零样本方法中达到了最先进（SOTA）水平。结果表明，视频智能体在时间顺序理解、常识理解和角色行为意图等任务上表现优异。在NextQA ATP-hard子集上，我们的准确率显著提升。VideoHV-Agent不仅对简单问题有效，在难题上的表现更为出色，这证明了其具备解决复杂问题的能力。这一结果也与我们侧重于因果推理的假设验证方法相一致。VideoHV-Agent在两个划分（splits）上均展现出卓越的性能，凸显了该方法的鲁棒性。

Table 3. Zero-Shot performance on IntentQA compared to the state of the art.

<table><tr><td>Method</td><td>Accuracy (%)</td></tr><tr><td>SeViLA [39]</td><td>60.9</td></tr><tr><td>IG-VLM [12]</td><td>65.3</td></tr><tr><td>VideoTree [35]</td><td>66.9</td></tr><tr><td>LLoVi [40]</td><td>67.1</td></tr><tr><td>TS-LLAVA [26]</td><td>67.9</td></tr><tr><td>ENTER [1]</td><td>71.5</td></tr><tr><td>LVNet [25]</td><td>71.7</td></tr><tr><td>VideoINSTA [18]</td><td>72.8</td></tr><tr><td>VideoAgent2 [44]</td><td>73.9</td></tr><tr><td>VideoHV-Agent</td><td>75.6</td></tr></table>

Table 4. Ablation of framework components.

<table><tr><td>Method</td><td>Accuracy(%)</td></tr><tr><td>w/o hypothesis</td><td>76.0</td></tr><tr><td>w/o clue</td><td>78.6</td></tr><tr><td>w/o verification status</td><td>74.0</td></tr><tr><td>VideoHV-Agent</td><td>81.0</td></tr></table>

## 4.4. 消融实验

框架组件的消融实验。如表4所示，我们进行了全面的消融研究以验证所提框架中各个组件的有效性：(i) 移除假设生成模块。去除假设生成模块并直接从原始选项差异中提取线索会导致准确率下降5%。这表明显式假设（能够捕捉关键事件、实体及时间-因果关系）为下游推理提供了至关重要的结构；缺乏这些假设会导致信息丢失，进而降低性能。(ii) 移除线索生成模块。禁用线索生成模块后准确率为78.6%。线索将高层假设转化为具体且可验证的视觉证据（例如行为、位置、时间顺序、物体交互）。移除线索会削弱验证焦点，降低针对性证据收集的有效性。(iii) 移除验证状态。特别是，移除显式验证状态导致性能下降7%，证明验证机制在功能上是必要的，而非仅为装饰性解释。该机制实现了自适应自我优化，能够在需要时收集额外证据，并对质量较差的假设或线索进行重新生成。若无此机制，自我优化过程将被禁用，从而导致性能大幅下降。

![](images/3.jpg)  
Figure 3. Ablations of different maximum number of loops.

![](images/4.jpg)  
(a) Number of Hypothesis-verification

![](images/5.jpg)  
(b) Number of Verification-only  
Figure 4. Proportion of samples with different numbers of loops.

(iv) 完整模型。包含思考者（Thinker）、评判者（Judger）、验证器（Verifier）和回答者（Answer）智能体的完整框架实现了最高的 81.0% 准确率。循环次数的消融实验。我们研究了不同最大循环次数对 VideoHV-Agent 的影响。假设-验证指的是自我优化的循环次数；仅验证表示验证器在验证假设时查找额外信息的次数。如图 3 所示，在 EgoSchema 子集上的性能随着循环次数的增加而提升，达到峰值后趋于稳定。图 4 展示了 VideoHV-Agent 实际执行的循环次数。其中，执行 1 次循环的比例最高。这些结果表明，VideoHV-Agent 通常能高效地识别关键信息，而在必要时，额外的循环可以进一步细化检索过程。然而，超过一定阈值后，额外的迭代所带来的收益微乎其微。

Table 5. Averaged time cost comparison with other agent-based methods.

<table><tr><td>Method</td><td>Time Cost(s)</td><td>Accuracy(%)</td></tr><tr><td>VideoAgent [31]</td><td>129.46</td><td>60.2</td></tr><tr><td>VideoTree [35]</td><td>160.21</td><td>66.2</td></tr><tr><td>VideoMultiAgents [13]</td><td>134.90</td><td>75.4</td></tr><tr><td>VideoHV-Agent</td><td>123.66</td><td>81.0</td></tr></table>

## 4.5. 运营效率

大多数基于智能体的视频问答（VideoQA）系统采用“探索–推理–再次探索”的模式。大语言模型（LLM）智能体会反复进行规划、检索新片段、更新信念状态，并发出进一步查询。每个循环都会触发额外的视觉编码、字幕生成以及长上下文推理，且此类循环的数量通常随视频长度增加而增长。因此，推理成本几乎与帧数和交互循环深度呈线性关系，导致这些方法在处理长视频时速度缓慢，且对冗余内容敏感。如表 5 所示，VideoHV-Agent 不仅比现有方法实现了更高的准确率，还提供了显著更低的单问题延迟，从而在性能和效率方面获得双重提升。这一改进源于其设计：首先将帧级字幕浓缩为全局摘要，并由判别性线索引导假设验证阶段，将搜索范围缩小至最小的时间窗口。随后，验证器仅针对少量目标帧进行细粒度字幕分析，而非重复扫描整个视频。通过保留决策相关信息并避免逐帧或多轮推理的冗余计算，VideoHV-Agent 保持了相对较低的整体推理时间。

## 4.6. 按问题类型划分的性能分析

为了验证我们假设-验证方法的有效性，我们在 NextQA 数据集上分析了该方法在不同问题类型上的准确率：(i) 因果类（Causal），用于考察因果关系；(ii) 时序类（Temporal），专注于事件随时间的顺序与交互；以及 (iii) 描述类（Descriptive），强调关键场景、物体及动作。如图 6 所示，我们将本方法与 VideoAgent 和 VideoMultiAgents 进行了对比。基于智能体的视频理解框架下，我们的方法在以上三个类别中均取得了最佳性能，证明了“假设-验证”范式在常识推理、因果推理以及时序推理中的通用有效性。

![](images/6.jpg)  
Figure 5. Qualitative study of event understanding in long videos. VideoHV-Agent uses hypothesis–verification to locate decisive evidence, highlighting its ability to avoid search purposefully and ground conclusions in explicit visual proof.

![](images/7.jpg)  
Figure 6. Comparison for different types of NextQA questions.

## 4.7. 定性研究

在图5中，我们定性展示了VideoHV-Agent的有效性。面对多种可能的衣物缝合方式，Thinker（思考模块）构建可检验的假设，并明确区分这些假设所需的视觉线索。在检查早期帧（第3–8帧）时，Verifier（验证模块）发现证据不足，因此将相关线索标记为未验证，而非进行猜测。在第二轮中，它考察后续帧（第31–35帧），检测到清晰的缝纫动作（例如：亮起的缝纫机、压脚下的布料以及人工对齐操作），从而得出与真实标注数据一致的已验证判断。该案例展示了针对性的证据检索、鲁棒的 uncertainty 处理机制，以及将视觉观察直接关联至逻辑决策的透明推理过程。

## 5. 结论

我们提出了VideoHV-Agent，这是一个基于假设-验证范式构建的用于长视频问答的多智能体框架。与以往的单智能体或基于检索的方法不同，它将推理过程分解为可由专用智能体执行的显式、可验证步骤。通过测试结构化假设而非聚合噪声证据，VideoHV-Agent能够过滤虚假信息，聚焦于决策相关的观察结果，并实现透明的智能体协调。从而实现了更鲁棒、可解释且逻辑一致的视频理解。在EgoSchema、NextQA和IntentQA上的实验表明，VideoHV-Agent以高效的计算成本和出色的可解释性取得了最先进的准确率。

## 6. 致谢

本研究部分得到了国家自然科学基金（No. 62302453）、浙江省自然科学基金（No. LMS25F020003）以及上海市科技重大专项（2025SHZDZX025G16）的支持。

## References

[1] Hammad Ayyubi, Junzhang Liu, Ali Asgarov, Zaber Ibn Abdul Hakim, Najibul Haque Sarker, Zhecan Wang, Chia-Wei Tang, Hani Alomari, Md Atabuzzaman, Xudong Lin, et al. Enter: Event based interpretable reasoning for videoqa. arXiv preprint arXiv:2501.14194, 2025. 6

[2] Shiwen Cao, Zhaoxing Zhang, Junming Jiao, Juyi Qiao, Guowen Song, Rong Shen, and Xiangbing Meng. Masr: Self-reflective reasoning through multimodal hierarchical attention focusing for agent-based video understanding. arXiv preprint arXiv:2504.17213, 2025. 3

[3] Zhenfang Chen, Qinhong Zhou, Yikang Shen, Yining Hong, Zhiqing Sun, Dan Gutfreund, and Chuang Gan. Visual chain-of-thought prompting for knowledge-based visual reasoning. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 1254–1262, 2024. 1

[4] Xiaoxue Cheng, Junyi Li, Wayne Xin Zhao, and Ji-Rong Wen. Chainlm: Empowering large language models with improved chain-of-thought prompting. In Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024), pages 2969–2983, 2024. 1

[5] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In European Conference on Computer Vision, pages 75–92. Springer, 2024. 1, 2, 3

[6] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 24108–24118, 2025. 5, 1

[7] Lishuai Gao, Yujie Zhong, Yingsen Zeng, Haoxian Tan, Dengjie Li, and Zheng Zhao. Linvt: Empower your image-level large language model to understand videos. arXiv preprint arXiv:2412.05185, 2024. 6

[8] Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxiao Dong, Ming Ding, et al. Cogagent: A visual language model for gui agents. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14281-14290, 2024. 6

[9] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. ICLR, 1(2):3, 2022. 3

[10] Zeyi Huang, Yuyang Ji, Xiaofang Wang, Nikhil Mehta, Tong Xiao, Donghyun Lee, Sigmund Vanvalkenburgh, Shengxin Zha, Bolin Lai, Licheng Yu, et al. Building a mind palace: Structuring environment-grounded semantic graphs for effective long video analysis with llms. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 24169–24179, 2025. 2

[11] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihindra, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024. 6

[12] Wonkyun Kim, Changin Choi, Wonseok Lee, and Wonjong Rhee. An image grid can be worth a video: Zero-shot video question answering using a vlm. IEEE Access, 2024. 6

[13] Noriyuki Kugo, Xiang Li, Zixin Li, Ashish Gupta, Arpan-deep Khatua, Nidhish Jain, Chaitanya Patel, Yuta Kyuragi, Yasunori Ishii, Masamoto Tanabiki, et al. Videomultiagents: A multi-agent framework for video question answering. arXiv preprint arXiv:2504.20091, 2025. 3, 6, 7

[14] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024. 6

[15] Jiapeng Li, Ping Wei, Wenjuan Han, and Lifeng Fan. Intentqa: Context-aware video intent reasoning. In Proceedings of the IEEE/CVF international conference on computer vision, pages 11963–11974, 2023. 5

[16] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 22195-22206, 2024. 6

[17] Kailing Li, Qi'ao Xu, Tianwen Qian, Yuqian Fu, Yang Jiao, and Xiaoling Wang. Clivis: Unleashing cognitive map through linguistic-visual synergy for embodied visual reasoning, 2025. 1

[18] Ruotong Liao, Max Erler, Huiyu Wang, Guangyao Zhai, Gengyuan Zhang, Yunpu Ma, and Volker Tresp. Videoinsta: Zero-shot long video understanding via informative spatial-temporal reasoning with llms. In Findings of the Association for Computational Linguistics: EMNLP 2024, pages 6577-6602, 2024. 1, 2, 6

[19] Zengrong Lin, Zheng Wang, Tianwen Qian, Pan Mu, Sixian Chan, and Cong Bai. Neighborretr: Balancing hub centrality in cross-modal retrieval, 2025. 2

[20] Ye Liu, Kevin Qinghong Lin, Chang Wen Chen, and Mike Zheng Shou. Videomind: A chain-of-lora agent for long video reasoning. arXiv preprint arXiv:2503.13444, 2025. 3

[21] Yongdong Luo, Xiawu Zheng, Xiao Yang, Guilin Li, Haojia Lin, Jinfa Huang, Jiayi Ji, Fei Chao, Jiebo Luo, and Rongrong Ji. Video-rag: Visually-aligned retrieval-augmented long video comprehension. arXiv preprint arXiv:2411.13093, 2024. 3

[22] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very long-form video language understanding. Advances in Neural Information Processing Systems, 36:46212–46244, 2023. 5

[23] Juhong Min, Shyamal Buch, Arsha Nagrani, Minsu Cho, and Cordelia Schmid. Morevqa: Exploring modular reasoning models for video question answering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 13235-13245, 2024. 1, 3

[24] Tony Montes and Fernando Lozano. Viqagent: Zero-shot video question answering via agent with open-vocabulary grounding validation. arXiv preprint arXiv:2505.15928, 2025. 1, 2, 3

[25] Jongwoo Park, Kanchana Ranasinghe, Kumara Kahatapitiya, Wonjeong Ryu, Donghyun Kim, and Michael S Ryoo. Too many frames, not all useful: Efficient strategies for long-form video qa. In Workshop on Video-Language Models@NeurIPS 2024, 2024. 1, 2, 6

[26] Tingyu Qu, Mingxiao Li, Tinne Tuytelaars, and Marie-Francine Moens. Ts-llava: Constructing visual tokens through thumbnail-and-sampling for training-free video large language models. arXiv preprint arXiv:2411.11066, 2024. 6

[27] Chuyi Shang, Amos You, Sanjay Subramanian, Trevor Darrell, and Roei Herzig. Traveler: A modular multi-lmm agent framework for video question-answering. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 9740–9766, 2024. 2, 3

[28] Yudi Shi, Shangzhe Di, Qirui Chen, and Weidi Xie. Enhancing video-llm reasoning via agent-of-thoughts distillation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 8523–8533, 2025. 2

[29] Jiawei Wang, Liping Yuan, Yuchen Zhang, and Haomiao Sun. Tarsier: Recipes for training and evaluating large video description models, 2024. 6

[30] Xijun Wang, Junbang Liang, Chun-Kai Wang, Kenan Deng, Yu Lou, Ming C Lin, and Shan Yang. Vila: Efficient video-language alignment for video question answering. In European Conference on Computer Vision, pages 186–204. Springer, 2024. 6

[31] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large language model as agent. In European Conference on Computer Vision, pages 58–76. Springer, 2024. 3, 5, 6, 7

[32] Ying Wang, Yanlai Yang, Mengye Ren, and et al. Lifelong-memory: Leveraging llms for answering queries in long-form egocentric videos. arXiv preprint arXiv:2312.05269, 2023. 6

[33] Yifei Wang, Zhenkai Li, Tianwen Qian, Huanran Zheng, Zheng Wang, Yuqian Fu, and Xiaoling Wang. Streameqa: Towards streaming video understanding for embodied scenarios, 2025. 1

[34] Zheng Wang, Kun Huang, Zengrong Lin, and Cong Bai. Event-driven hybrid and cross-stage guide for video corpus moment retrieval. In Proceedings of the 2025 International Conference on Multimedia Retrieval, page 1367–1376, New York, NY, USA, 2025. Association for Computing Machinery. 2

[35] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for llm reasoning on long videos. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 3272-3283, 2025. 1, 2, 6, 7

[36] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al.

Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022. 2

[37] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9777–9786, 2021. 5

[38] Zeyuan Yang, Delin Chen, Xueyang Yu, Maohao Shen, and Chuang Gan. Vca: Video curious agent for long video understanding. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 20168–20179, 2025. 1

[39] Shoubin Yu, Jaemin Cho, Prateek Yadav, and Mohit Bansal. Self-chained image-language model for video localization and question answering. Advances in Neural Information Processing Systems, 36, 2024. 6

[40] Ce Zhang, Taixi Lu, Md Mohaiminul Islam, Ziyang Wang, Shoubin Yu, Mohit Bansal, and Gedas Bertasius. A simple llm framework for long-range video question-answering. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 21715–21737, 2024. 1, 2, 6

[41] Haoyu Zhang, Yuquan Xie, Yisen Feng, Zaijing Li, Meng Liu, and Liqiang Nie. Hcqa @ ego4d egoschema challenge 2024, 2024. 6

[42] Lu Zhang, Tiancheng Zhao, Heting Ying, Yibo Ma, and Kyusong Lee. Omagent: A multi-modal agent framework for complex video understanding with task divide-and-conquer. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 10031–10045, 2024. 1, 3

[43] Yue Zhao, Ishan Misra, Philipp Krähenbühl, and Rohit Girdhar. Learning video representations from large language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6586-6597, 2023. 5

[44] Zhuo Zhi, Qiangqiang Wu, Wenbo Li, Yinchuan Li, Kun Shao, Kaiwen Zhou, et al. Videoagent2: Enhancing the llm-based agent system for long-form video understanding by uncertainty-aware cot. arXiv preprint arXiv:2504.04471, 2025. 3, 5, 6

# Think, Then Verify: A Hypothesis-Verification Multi-Agent Framework for Long Video Understanding

Supplementary Material

## A. Result on VideoMME-L

To further evaluate the generalization capability of our framework under broader video distributions and more diverse question types, we extend our experiments to VideoMME-L $[6]$ , a large-scale benchmark designed for general VideoQA. Compared with EgoSchema, IntentQA, and NextQA, VideoMME-L covers more open-domain content and varied reasoning scenarios, providing a more comprehensive evaluation setting.

Table S1 reports results on VideoMME-L, where our method remains strong, outperforming the recent Video Curious Agent (VCA) in ICCV'25 [38]. Under the same LLM/caption backbone (Table S2), we consistently outperform the standard chain-of-thought reasoning and achieve the largest gains over prior approaches.

In addition to accuracy, our framework demonstrates favorable efficiency across datasets. On NextQA, where the average video duration is 39.5s, our framework requires 74.48s per sample on average. On EgoSchema, with an average duration of 180s, the runtime is 123.67s. Notably, on the long-video benchmark VideoMME-L, which has an average duration of 2466.7s, our method only takes 181.82s per sample on average. These results indicate that our approach maintains stable and scalable computational cost even as video length increases substantially, highlighting its practicality for real-world long-form VideoQA scenarios.

## B. Results on Different Backbones

To better understand the contribution of our hypothesis-verification architecture independent of backbone strength, we conduct additional controlled experiments with different LLM and caption backbones. Since existing methods adopt a variety of backbone configurations, directly comparing overall performance may obscure the architectural contribution. Therefore, we explicitly disentangle backbone effects by evaluating different backbone combinations within a unified setting.

In Table 1, 7 of the 9 baselines already use strong LLM backbones: 2 use GPT-4 and 5 use GPT-4o, while only TS-LLAVA and Tarsier do not. To further isolate the contribution of the hypothesis–verification design, Table S2 reports a fair backbone-controlled setting and also shows the baselines that do not perform hypothesis verification, but use standard chain-of-thought reasoning (CoT). Under identical backbone and captioner, our method achieves the best performance. Our framework remains consistently effective, indicating that our gains are not solely driven by using a stronger model.

Table S1. Results on VideoMME-L, with VCA (ICCV'25).

<table><tr><td>LLM</td><td>Methods</td><td>Accuracy (%)</td></tr><tr><td rowspan="4">GPT-4o</td><td>CoT</td><td>46.7</td></tr><tr><td>VideoTree</td><td>54.2 (+7.5%)</td></tr><tr><td>VCA</td><td>56.3 (+9.6%)</td></tr><tr><td>Ours</td><td>60.6 (+13.9%)</td></tr></table>

Table S2. Extra EgoSchema results under different LLM/captioner.

<table><tr><td>LLM</td><td>Caption Model</td><td>Methods</td><td>Egoschema</td></tr><tr><td rowspan="3">Claude-3-Haiku</td><td>-</td><td>CoT</td><td>60.9</td></tr><tr><td>LaViLa</td><td>LifelongMemory</td><td>64.8 (+3.9%)</td></tr><tr><td>LaViLa</td><td>Ours</td><td>65.4 (+4.5%)</td></tr><tr><td rowspan="4">GPT-3.5</td><td>-</td><td>CoT</td><td>60.4</td></tr><tr><td>GPT-4o</td><td>LVNet</td><td>61.0 (+0.6%)</td></tr><tr><td>LaViLa</td><td>LifelongMemory</td><td>64.0 (+3.6%)</td></tr><tr><td>LaViLa</td><td>Ours</td><td>76.2 (+15.8%)</td></tr><tr><td rowspan="4">GPT-4o</td><td>-</td><td>CoT</td><td>66.0</td></tr><tr><td>GPT-4o</td><td>LVNet</td><td>68.2 (+2.2%)</td></tr><tr><td>GPT-4o</td><td>LifelongMemory</td><td>72.0 (+6.0%)</td></tr><tr><td>GPT-4o</td><td>Ours</td><td>81.0 (+15.0%)</td></tr></table>

## C. Details of prompt in VideoHV-Agent

We present all prompts used in the VideoHIV-Agent. First, frame-level information is integrated through Context Summarization. In the Hypothesis Generation stage, the agent observes the summarized video description and proposes a set of testable hypotheses for the candidate answers. In the Clue Generation stage, the agent evaluates the quality of these hypotheses and derives a concise clue that specifies what needs to be verified. In the Clue Verification stage, the agent grounds the clue in the video content and collects visual evidence to test it. When the verification result is inconclusive or lacks sufficient discriminative power, a hypothesis regeneration process is triggered. Specifically, Discriminability Enhancement addresses the problem of insufficient discrimination between hypotheses, while Specificity Enhancement makes the hypotheses more concrete and testable when verification fails. The final stage, Evidence Integration, integrates all verification results to infer the most plausible answer.

## Context Summarization

You are given some language descriptions of a first-person view video. The video is {length} seconds long. Each sentence describes a 1.0s clip. The descriptions are sequential and non-overlapping which cover the whole video exactly. Here are the descriptions: {interval text}. Please give me a {words} words summary. When doing summarization, remember that your summary will be used to answer this multiple choice question: {question}

## Hypothesis Generation

## [Instruction]

You are a reasoning planner. Given a video-related question and several answer options. Pay special attention to, if the option is clearly inappropriate for the context, do not generate a corresponding hypothesis. Rewrite remaining option into a testable hypothesis that can be verified from the video evidence.

## Each hypothesis must specify:

\- The key entities or objects involved,

\- The main action or event,

\- The temporal or causal relation among them.

## [Inputs]

Question: {question}

Options: {options}

Context summary: {video summary}

## [Output format]

Return option (It must be a complete option, not just numbers) and hypotheses.

## Clue Generation

## [Instruction]

You are a reasoning analyst. Given several rewritten hypotheses corresponding to different answer options of a video question, analyze how distinct they are in terms of testable evidence in the video. Your task has three parts:

## Compare Hypotheses:

Identify the core difference in entities, actions, events, causal/temporal relations, or visual evidence type (e.g., spatial layout, sequence of actions, emotional expression).

## Generate a Distinguishing Clue:

Produce a concise description of what kind of video evidence could distinguish between these hypotheses. For example: “Check whether the person hands the object before or after speaking,” or “Verify if the dog appears indoors or outdoors.”

## Assign a Distinction Score (0–1):

Give a numeric score representing how distinguishable the hypotheses are based on likely video evidence, and provide the reasons for the score: 0.0–0.3: Hypotheses are too similar or overlapping 0.4–0.6: Moderate distinction but may require nuanced understanding

## 0.7–1.0: Strongly distinct, clearly testable difference

If the distinction score < 0.5, subsequent hypotheses need to be regenerated.

[Inputs]

Question: {question}

Hypotheses: {hypotheses}

Context summary: {video summary}

## Clue Verification

## [Instruction]

You are a reasoning verifier. You will verify whether a distinguishing clue derived from multiple hypotheses can be supported or refuted by the provided video context information.

## Follow this reasoning plan:

## 1. Clue Understanding

Reinterpret the clue in plain terms: what needs to be verified? Identify what kind of evidence (objects, actions, relations, timing, spatial layout) would support or contradict it.

## 2. Contextual Search

Examine the given video summary, transcript, or extracted description. Find sentences, events, or visual cues that are relevant to the clue.

## 3. Reasoning Trace

Step by step, explain how the found evidence relates to the clue. Explicitly note whether the evidence supports or contradicts each hypothesis. Maintain logical transparency: show what was observed, what inference was drawn, and what conclusion followed.

## 4. Final Output

Summarize whether the clue was verified, partially verified, or not found. Provide a short reasoning trace and the relevant evidence snippet.

Question: {question}

Frame level caption: {frame caption}

## [Output format]

"reasoning\_trace": "[

Step 1: Identify action/event ...,

Step 2: Compare with clue condition ...,

Step 3: Draw inference ...

“verification\_result”: “verified / partially\_verified / not\_verified”,

If you cannot verify clues well and which frames might be helpful for verification, describe what additional evidence is needed. Call only one tool at a time and frame\_range no more than 5 frames. If the verification result is not\_verified, it means the clue is not good and needs to be regenerated.

## Evidence Integration

## [Instruction]

You are an answer reasoning agent. Given a video question, and the verification results of the distinguishing clues, infer which option is best supported by the evidence. You must:

1. Integrate Verification Results

2. Resolve Conflicts

If multiple hypotheses are partially verified, reason which one is more strongly aligned with the overall context and clues. If all clues are unverified, indicate uncertainty and suggest that additional evidence is needed.

3. Generate a Transparent Reasoning Chain Summarize what was tested, what was found, and how it leads to your conclusion. Avoid just “guessing.” Show cause-effect reasoning.

4. Output a Final Answer

Specify the chosen option (0/1/2/...) and briefly justify it based on evidence.

5. Note that you should only refer to the Verification Results, not accept them wholesale.

[Inputs]
Question: {question}
Option: {options}
Clue Verification Results: {verification\_outputs}
Context summary: {video summary}

## [Output format]

“explanation”: “Give a concise, human-readable rationale connecting evidence to conclusion.”

## Discriminability Enhancement

## [Instruction]

You are a reasoning planner for video question answering. The previous round of hypotheses had low distinction, meaning the hypotheses were too similar or not easily distinguishable based on video evidence. Your task is to regenerate a new set of hypotheses—each still grounded in its respective option, but now rewritten to maximize their semantic and evidential differences so that they can be clearly tested and compared from the video. Follow these reasoning steps:

## 1. Analyze Distinction Feedback

Identify why the distinction score was low (e.g., overlapping actions, vague entities, lack of temporal or causal contrast). Determine what types of features (action, timing, spatial layout, emotion, interaction) can be emphasized to make them more distinct.

## 2. Regenerate Option-based Hypotheses

Keep each hypothesis aligned with its original option's meaning. Rewrite it to highlight unique, observable, and discriminative aspects of the event. Ensure that each hypothesis involves different entities, actions, outcomes, or temporal relations whenever possible.

## [Inputs]

Question: {question}

Options: {option}

Previous hypotheses: {previous\_hypotheses}

Verification feedback: {verification\_feedback}

Context summary: {video summary}

[Output format]  
Return option (It must be a complete option, not just numbers) and hypothesis.

## Specificity Enhancement

## [Instruction]

You are a reasoning planner improving video-based hypotheses for a multiple-choice question. Each hypothesis must correspond directly to one answer option. The previous verification phase failed to confirm the clues, so you need to regenerate hypotheses that are: Still faithful to their respective answer options, More concretely testable from the video evidence, Better aligned with the available context.

## Follow these reasoning steps:

## 1. Analyze Verification Feedback

Identify why the previous verification failed (e.g., missing actions, unclear subject, no visible timing, or too abstract). Determine what type of visual or contextual evidence is available or missing.

## 2. Regenerate Option-based Hypotheses

For each option, rewrite its hypothesis to make it more specific, testable, and observable within the context. Preserve each option's core meaning (do not alter its logical claim). Avoid unverifiable statements (e.g., emotions, intentions, unseen causes). If an option is clearly impossible to verify from context, note that no valid hypothesis can be formed.

[Inputs]

Question: {question}

Options: {option}

Previous hypotheses: {previous\_hypotheses}

Verification feedback: {verification\_feedback}

Context summary: {video summary}

## [Output format]

Return option (It must be a complete option, not just

numbers) and hypothesis.