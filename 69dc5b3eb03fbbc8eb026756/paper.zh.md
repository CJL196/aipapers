# VideoScore2：在生成视频评估中思考再评分

1Xuan $\mathbf { H e } ^ { * }$ † 2Dongfu Jiang\*† 3Ping Nie 4Minghao Liu 7Zhengxuan Jiang 2Mingyi Su 6Wentao Ma 6Junru Lin 2Chun Ye 6Yi Lu 2Keming Wu 2Benjamin Schneider 2Quy Duc Do 2Zhuofeng Li 6Yiming Jia 2Yuxuan Zhang 9Guo Cheng 2Haozhe Wang 5Wangchunshu Zhou 8Qunshu Lin 5Yuanxing Zhang 2,5Ge Zhang 5Wenhao Huang 2Wenhu Chen† 1伊利诺伊大学厄尔法堡，2滑铁卢大学，3独立，4乔治亚州AI，$^ { 5 } \mathbf { M }$ A- 6多伦多大学，7浙江大学，8Abaka AI，9Netmind.AI †xuanhe4@illinois.edu {dongfu.jiang, wenhuchen}@uwaterloo.ca

# 摘要

最近在文本到视频生成方面的进展产生了越来越逼真和多样化的内容，然而，由于其多面性，包括视觉质量、语义对齐和物理一致性，评估这些视频依然是一个基本挑战。现有的评估器和奖励模型仅限于单一不透明的得分，缺乏可解释性，或仅提供粗略分析，无法充分捕捉视频质量评估的综合特性。我们提出了ViDEOScORE2，一个多维度、可解释且与人类对齐的框架，明确评估视觉质量、文本到视频的对齐以及物理/常识一致性，同时生成详细的推理链条。我们的模型在一个大规模数据集VIDEOFEEDBACK2上进行训练，该数据集包含27,168个具有评分和推理轨迹的人类注释视频，涵盖三个维度，采用监督微调和随后使用群体相对策略优化（GRPO）的强化学习的两阶段流程，以增强分析的稳健性。大量实验表明，ViDEOScORE2在我们的领域内基准视频质量评估视频基准（VIDEOScORE-BENCHv2）上实现了44.35 $( + 5 . 9 4 )$ 的优越表现，在四个领域外基准（VideoGenReward-Bench, VideoPhy2等）上的平均表现为50.37 $( + 4 . 3 2 )$，同时提供了可解释的评估，通过有效的奖励建模为最佳样本生成架起了评估与可控生成之间的桥梁。项目页面：https://TIGER-AI-Lab.github.io/VideoScore2/.

# 1 引言

近期文本到视频（T2V）生成的进展（OpenAI, 2024; Kuaishou, 2025; Wan et al., 2025）使得模型能够生成越来越逼真且连贯的视频，拓展了其在娱乐、教育和仿真等领域的潜力。然而，评估这些视频的质量依然是一个核心瓶颈。与文本或图像评估不同，视频评估必须共同考虑视觉逼真度、与提示的语义一致性和物理合理性等维度。这些能力要求主干视觉语言模型（VLM）不仅具备卓越的视觉理解能力，还需具备全面的物理常识。目前已经开发了许多强大的视频评估/奖励模型，并在各种视频偏好和评分基准测试中表现出色，例如VideoScore（He et al., 2024）、VideoPhy2（Bansal et al., 2025）、VideoReward（Liu et al., 2025）等。然而，尽管这些工作在评分准确性上表现出色，但它们最终都归结为一个单一的不透明分数，缺乏责任感的理由。此外，这些模型均是通过对收集的数据集进行监督微调训练的，这限制了它们在O0D数据点上的泛化能力（Chu et al., 2025）。

![](images/1.jpg)  

Figure 1: Overview of VIDEOScoRE2. We curate data from five different prompt sources and 22 T2V models with human annotated scores and rationale, which is further used for 2-stage training

为了填补这一空白，我们提出了 ViDEoScoRE2，这是一个多维度、可解释且与人类对齐的 AI 生成视频评估器。ViDEoScoRE2 不仅在三个维度上输出结构化的评分——(1) 视觉质量，(2) 文本对齐，以及 (3) 物理/常识一致性——还在给出判断之前提供详细的思维链分析。这种“评分前思考”的设计使 ViDEoScoRE2 在评估器中独树一帜，能够实现透明且类人的推理。此外，与一些因 SFT 训练而限制于领域内设置的先前模型不同，ViDEoScoRE2 在多样的领域外基准上展示了强大的泛化能力，证实了其在视频生成中的稳健性和可靠性。

为了训练ViDEoScoRE2，我们策划了一个大规模的多维评估数据集VIDEOFEEDBACK2，该数据集结合了质量评分和推理轨迹。这些文本到视频的提示来自于现有数据集以及我们在一些特殊场景下（例如多个动作、OCR文本、摄像机运动）手动设计的案例。视频是由20多个T2V模型生成的，这些模型涵盖了从早期基线到最新最先进的现代生成系统，标志着更细粒度的视频质量梯度。我们的注释员被指示在三个维度上提供评分（1-5）以及简短的诊断评论，之后通过LLM半盲评分和对齐流程扩展为详细的推理。这一设计生成了一个多样化、可靠且增强推理的数据集，为ViDEoSCORE2提供评估内容和推理方式的基础。因此，我们共生成了2933个独特提示、27168个生成视频和81504个带推理的评分。我们还将500个示例拆分为一个新的视频点评分基准：VIDEOSCORE-BENCH-V2。在实验中，我们采用了两阶段的训练流程。首先，应用冷启动监督微调（SFT）来灌输结构化输出格式和基本推理能力。然后，我们利用群体相对策略优化（GRPO）和强化学习进一步增强分析的稳健性、精炼可解释性，并使评估与人类偏好分布对齐。

大量实验证明了VIDEOSCORE2的有效性。在领域内的ViDEoScoRE-BENCH-v2上，VIDEOSCORE2在点得分准确率上达到了44.35 $\left( + 5 . 9 4 \right)$，在放宽准确率上达到了90.78 $_ { ( + 4 . 0 1 ) }$，在PLCC上达到了60.37 $\left( + 8 . 3 2 \right)$，与之前的最先进技术相比有显著提升。我们的模型在领域外（OOD）基准测试中也始终表现优越，在2个OOD偏好和2个OOD点得分基准测试中平均达到了50.37 $( + 4 . 3 2 )$的性能。此外，我们展示了VIDEOSCORE2作为T2V生成的奖励模型的潜力，采用Best-of-N (BoN)采样方法。我们还进行了详细的消融研究，以了解SFT推理的重要性、冷启动SFT在强化学习中的应用以及得分输出格式等的影响。结果表明，结合冷启动SFT和推理的强化学习是最佳实践。

# 2 相关工作

# 2.1 文本生成视频

文本到视频（T2V）生成的研究随着大型扩散和基于 Transformer 的架构的引入而迅速发展。早期的里程碑包括 ModelScope（Wang 等，2023），这是提供 T2V 开源扩散流程的首个项目之一，使得该任务广泛可访问。随后，VideoCrafter2（Chen 等，2024）在数据约束下改善了时间保真度，并增强了运动真实感。最近，CogVideoX（Yang 等，2024）采用了大型 DiT 主干网络，实现了高分辨率和叙事连贯性。在工业规模上，OpenAI Sora（OpenAI，2024）被定位为“世界模拟器”，能够生成具有丰富物理真实感的长视频。同样，一项开源工作 StepVideo-T2V（Ma 等，2025a）强调了可扩展训练和高效架构设计，以支持长且连贯的视频合成。其他商业系统如 Veo 3（Google，2025a）、Kling-1.6（Kuaishou，2025）和 Pika-2.2（Pika-Labs，2025）进一步突出了在可控性和以人为本的生成方面的进展。尽管取得了这些成就，从视觉感知到语义推理的视频质量系统性及与人类对齐的评估仍然有限，凸显了多维和可解释的评估框架的需求。

# 2.2 视觉奖励建模

奖励建模已成为在图像和视频领域使生成模型与人类偏好对齐的核心范式。早期方法如Dover（Wu et al., 2023a）和ImageReward（Xu et al., 2023）提供单一标量评分，尽管有效，但不足以捕捉视觉质量的多维特性。近期的方法如VideoReward（Liu et al., 2025）、UnifiedReward（Wang et al., 2025c）和Q-Insight（Li et al., 2025）引入了多维评分，但仅限于数值评价，缺乏解释性推理。其他努力，例如LiFT（Wang et al., 2025b），提供简短的分析评论，但依然较为宽泛，缺乏系统评估所需的深度。针对这些局限性，ViDEOScoRE2提供多维评估以及长篇分析推理，使其评估既与人类对齐，又易于解释。此外，与许多依赖于SFT训练的现有奖励模型往往导致较差泛化能力不同，ViDEOScoRE2在OOD基准测试中表现稳健，凸显了其作为更可靠评估者的潜力。

# 2.3 视频理解与推理

视频理解和推理一直是多模态学习中的一个长期挑战。自2022年以来，基于变换器的模型已成为视频理解的主干。像视频Swin变换器（刘等，2021）和InternVideo（王等，2022）这样的工作展示了大规模预训练和分层时间建模的优势。扩展到视频语言推理，模型如Video-LLaMA（张等，2023）、Video-LLaVA（林等，2024b）和mPLUG-Owl-V（叶等，2024）将大语言模型与视频对齐，用于开放式问答和定位。近期的研究强调了长视频理解，包括LongVLM（翁等，2024）、Video-ChatGPT（马兹等，2024），以及像Video-MME（傅等，2025）和VideoEval-Pro（马等，2025b）这样的基准测试，强调对扩展视频推理的更现实的开放式评估。

Table 1: Comparison of VIDEOScORE2 and existing reward models for multi-dimensions, rationale support, and dataset recency.   

<table><tr><td>Method</td><td>Input</td><td>Multi-Dim</td><td>Rationale</td><td>data recency (yy.mm)</td></tr><tr><td>DeQA-Score</td><td>image</td><td>X</td><td>X</td><td>24.10</td></tr><tr><td>Q-Insight</td><td>image</td><td>✓</td><td>X</td><td>24.10</td></tr><tr><td>VisionReward</td><td>video</td><td>X</td><td>X</td><td>24.08</td></tr><tr><td>VideoReward</td><td>video</td><td>✓</td><td>X</td><td>24.09</td></tr><tr><td>UnifiedReward</td><td>video</td><td>✓</td><td>X</td><td>24.12</td></tr><tr><td>VIDEoSCORE2</td><td>video</td><td>✓</td><td>✓</td><td>25.04</td></tr></table>

![](images/2.jpg)  

Figure 2: Prompt source proportion.

Table 2: Definition and Checklist of Evaluation Dimensions.   

<table><tr><td>Dimension</td><td>Definition and Checklist</td></tr><tr><td>Visual Quality</td><td>Quality of visual viewing experience, including resolution, overall and local clarity, smoothness, brightness stability, distortions, etc.</td></tr><tr><td>Text Alignment</td><td>The alignment between video content and text prompt, in terms of subjects, actions, details, styles, and sequential events, etc.</td></tr><tr><td>Physical / Common-sense Consistency</td><td>Whether the video is normal and aligns with common sense, or physical laws, based on everyday knowledge and intuition. Check for abrupt changes, distortions, counterintuitive scenes, and anything weird and abnormal.</td></tr></table>

# 3 数据集整理

# 3.1 数据准备

提示收集。我们的数据集提示来源于两大部分：现有的数据集VidProM（Wang和Yang，2024）和Koala-36M（Wang等，2025a），以及手动收集的部分。VidProM提供来自生成模型社区的真实用户查询，而Koala-36M则包含可以转化为文本到视频提示的详细结构化描述。由于一些原始提示较为抽象、不完整或不适合，我们采用了两阶段过滤流程：（1）基于规则的过滤，用于移除因长度、格式或其他限制因素不适合的提示；（2）使用LLM语义过滤或修订，丢弃或修订那些抽象、不连贯或不适合短视频生成的提示。详见附录A.1。对于手动收集的部分，我们关注三类：多动作、OCR文本和相机运动。此设计是基于当前文本到视频（T2V）模型在表达多重动作（Wang等，2024b）、渲染可读文本以及重现相机运动方面已知的局限性。为了构造多动作和OCR文本提示，我们首先设计约100个种子示例，然后请LLM进行创意扩展，而相机运动提示则通过直接在一些采样提示后附加运动指令（例如，“向左平移”、“向上倾斜”）来构建。

视频集合 我们从超过 $20 ~ \mathrm{T2V}$ 模型中收集了视频，这些模型包括早期扩散系统如 ModelScope（Wang et al., 2023）以及先进生成器如 StepVideo-T2V（Ma et al., 2025a）和 Kling-1.6（Kuaishou, 2025）。在标注时，模型被分为四个大致层级（差/早期、中等、好、完美/现代）。对于每个提示，我们随机抽取10个模型生成视频，确保各层级之间的均衡分布。这一设计使得可以在具有相同语义内容但不同质量水平的视频之间进行直接比较，从而提高评分的一致性和可靠性。通过覆盖 $256 \times 256$ 到 $1980 \times 982$ 的广泛分辨率（830 fps 的帧率）和持续时间（16s），我们的数据集提供了多样的可变性，帮助 VIDEoScoRE2 从低质量输出学习到接近照片真实感的生成（详见附录 A.2，视频示例见 A.3）。 评估维度 我们从三个维度评估视频：视觉质量、文本对齐和物理/常识一致性，以捕捉保真度、语义准确性和内容层级推理。与具有五个维度的 VideoScore（He et al., 2024）不同，我们去除了动态度（主要依赖于提示）并将时间一致性归入视觉质量之下。

# 3.2 标注

我们在表2中提供了特定维度的检查列表，以帮助标注人员理解任务。标注人员需要为每个维度分配整数分数（15）和简短评论，稍后由大语言模型扩展为完整的理由。例如，评论可以是：“分辨率低，亮度不稳定”或“提示中的第二和第三个动作缺失”。我们的团队由15名标注人员组成，他们经过带注释的示例和试点轮次（每个3050个视频）的培训，并得到评审反馈以确保一致性。详细指南见附录A.4。质量控制通过定期审核得以确保，其中$10 \mathrm{-}20\%$的数据被抽查以验证评分准确性和评论质量。工作不一致的标注人员收到反馈，并需要修订他们的标注。如表3所示，标注者间一致性（IAA）显示出良好的标注可靠性。

Table 3: Inter-Annotator Agreement (IAA) results $( \mathcal { R } \ / \alpha )$ . $\mathcal { R } = .$ Relaxed Match (all annotator scores within a margin of 1), $\alpha =$ Krippendorff's Alpha.   

<table><tr><td>Trial</td><td>VQ</td><td>TA</td><td>PC</td></tr><tr><td>1 (n = 30)</td><td>93.33 / 92.06</td><td>93.33 / 82.71</td><td>83.33 / 82.99</td></tr><tr><td>2 (n = 30)</td><td>96.67 / 90.61</td><td>80.00 / 77.62</td><td>80.00 / 80.95</td></tr></table>

Table 4: Human inspection on the difference between model score and human score in augmented-scoring.   

<table><tr><td colspan="4">4951 videos, 14853 scores in total</td></tr><tr><td>Difference</td><td>0</td><td>1</td><td>2 ≥3</td></tr><tr><td>Counts</td><td>4710</td><td>7698</td><td>2062 383</td></tr><tr><td colspan="4">Bad videos (diff. ≥3 in any dim.) : 337 / 4951</td></tr></table>

![](images/3.jpg)  

Figure 4: Rationale length (num of words). Most are in 200-600 words.

![](images/4.jpg)  

Figure 5: Human annotated score distribution in SFT data.

# 3.3 SFT 数据处理

理由引出 我们使用 Claude-4-Sonnet（Anthropic, 2025）（开启思考模式）来引出类似于 CoT 的理由（Wei et al., 2023）。LLM 接收评估指令、采样帧、标注者评论（无分数）和 23 个少量示例（见附录 A.5）。其输出与人类评分进行比较，随后进行调整： (i) 如果差异 $\leq 1$，保留人类评分； (ii) 如果差异 $= 2$，取两者的平均值； (iii) 如果任何维度差异 $\geq 3$，则整体条目重新评分，最多三次。重抽样后，少于 $10 \%$ 的条目被丢弃。在 4,951 个视频（14,853 个评分）中，我们在表 4 报告人类与模型差异的分布。 与评分对齐的理由 由于最终评分有时可能与理由中提到的评分相差一分，我们使用 GPT-5-mini（OpenAI, 2025）来对齐理由与评分（提示模板见附录 A.5）。这种轻量级的调整保持了理由的含义，同时确保了评分的一致性：通常仅涉及小的编辑，比如软化或加强质量问题的描述（例如，“轻微模糊”变为“明显模糊”）。理由长度分布见图 4，评分分布见图 5。 构建 SFT 和 RL 的数据 经过处理后，我们获得了 27,168 个样本（称为 VIDE-OFEEDBACK2），四个质量等级的视频比例（从最好到最差）分别为 $10.36\%$，$33.53\%$，$41.77\%$ 和 $12.54\%$（见附录 A.2）。500 个视频被保留作为测试集（VIDEoScORE-BENCH-v2），其余用于训练。SFT 数据采用 QA 格式，其中查询指定任务（表 11），答案提供理由和评分。对于 RL，我们遵循 Video-R1（Liu et al., 2025），使用相同结构的问题和解决方案来计算准确性奖励。

# 4 视频评分2

# 4.1 训练与推理设置

SFT 冷启动。我们为 ViDEoScoRE2 采用了两阶段训练策略。为了确保基本的格式遵循能力和任务熟悉度，我们首先进行监督微调（SFT）作为冷启动。训练是在 LLaMA-Factory（Zheng et al., 2024a）框架下实施，并以 Qwen2.5-VL-7B-Instruct（Bai et al., 2025）作为基础模型。为了准备 SFT 检查点以初始化 RL，我们考虑 VIDEoScoRE-BENCH-v2 的表现和训练损失的稳定性：高基准分数可能表明在领域内测试中存在过拟合，并且对其他任务的泛化能力较弱。在平衡这些因素的基础上，我们采用附录 D.1 中描述的配置作为我们的主要 SFT 模型。关于采样帧率、学习率和训练轮数的其他消融试验报告见附录 D.2 和 D.3。强化学习 我们进一步训练 SFT 检查点，使用开源视频强化学习框架 Video-R1（Feng et al., 2025），实施 GRPO（Shao et al., 2024），以增强其分析鲁棒性和人类一致性：•准确性奖励。奖励由匹配程度定义。该奖励信号的设计遵循这样一个原则，即仅当所有维度上的预测与真实值相差 $\pm 1$ 时，才应获得非零奖励。在五分制中，偏差为一分是边际可接受的，而偏差为两分或更多则表明严重误判，并且往往与真实评估相悖。

$$
R _ { \mathrm { a c c } } = \left\{ \begin{array} { l l } { 1 . 0 } & { \mathrm { i f ~ a l l ~ t h r e e ~ d i m e n s i o n s ~ m a t c h ~ e x a c t l } } \\ { 0 . 7 } & { \mathrm { i f ~ t w o ~ m a t c h ~ a n d ~ o n e ~ d i f f e r s ~ b y ~ 1 } , } \\ { 0 . 4 } & { \mathrm { i f ~ o n e ~ m a t c h e s ~ a n d ~ t w o ~ d i f f e r ~ b y ~ 1 } , } \\ { 0 . 1 } & { \mathrm { i f ~ a l l ~ t h r e e ~ d i f f e r ~ b y ~ 1 } , } \\ { 0 } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$

• 格式奖励。为了确保输出包含推理和最终分数，如果响应包含 <think $>$ 标签且有推理，则赋值 $R _ { \mathrm { f m t } } = 1$，否则赋值 $R _ { \mathrm { f m t } } = 0$。最终奖励。根据 Video-R1 中一般视频推理任务的设定，最终奖励 $R = R _ { \mathrm { a c c } } + \lambda R _ { \mathrm { f m t } }$。实际上，当从 SFT 检查点开始时，输出已经符合查询模板，使得格式奖励变得多余；因此我们设定 $\lambda = 0$ 以关注准确性。相比之下，从没有 SFT 的基础模型进行强化学习时，往往会出现格式偏差，因此我们设定 $\lambda = 0 . 3$ 来鼓励有效的推理和分数。强化学习训练使用 2e-6 的学习率，每次推演生成 $G = 8$ 次，在 $4 \times \mathbf { A } 1 0 0$ 的 GPU 上进行（每 100 步约 8 小时）。在 VIDEoScoRE-BENCH-v2 和 OOD 基准上的评估显示，性能在约 300 步时达到峰值；此后，在 VIDEOScoRE-BENCHv2 上的表现下降（附录 D.5）。因此，我们采用 300 步检查点来报告所有结果。推理。SFT 和强化学习模型输出自由格式的文本，包括推理和最终分数，遵循相同的查询模板（表 11）。为了通用化离散预测 $\{ 1 , 2 , 3 , 4 , 5 \}$，我们将解码温度设置为 0.7，并使用词元级概率将其转换为软浮动分数：

$$
\tilde { y } = \arg \operatorname* { m a x } _ { s } p ( s ) \times \frac { p ( s ) } { \sum _ { j = 1 } ^ { 5 } p ( j ) } .
$$

这在 [1, 5] 范围内生成了更平滑的评分，同时保持了可解释性。我们在表 7 中进一步消融了评分格式（整数 vs. 浮点数）和附录 D.4 中的推理帧率（2、4、8）；所有报告的结果都使用 2 帧率和归一化的浮点评分。

# 4.2 基准测试

除了在 ViDEOScoRE-BENCH-v2 上进行的领域内测试，我们还在四个领域外基准上进行了进一步评估，测试模型在各种视频理解和质量评估场景下的泛化能力。领域外基准可以根据评估任务分为两类：成对偏好和得分。成对偏好基准要求评估模型比较一对视频，并识别出哪一个展示了更高的质量。• VideoGenReward-Bench（Liu 等，2025）基于 VideoGen-Eval（Yang 等，2025）构建，包含 4,691 个视频和 25,234 对。注释者提供在视觉质量、运动质量、文本对齐和整体偏好等维度上的成对偏好标签。• T2VQA-DB（Kou 等，2024）为每个视频分配一个人类质量评分（0-100）。我们抽样 2,000 个视频，并通过比较视频的评分得出 1,822 对偏好。两个偏好基准都有平局情况，对于输出浮动分数的模型，如果两个视频的评分差在模型评分范围的 $5\%$ 之内，我们认为这两个视频具有相等的偏好。（例如，在 [0.0, 5.0] 中，评分 3.28 vs. $3 . 2 6 \Rightarrow$ 平局）。

![](images/5.jpg)  

Figure 6: Accuracy rewards in RL training.

![](images/6.jpg)  
Best-of-N comparison averaged on VBench's 5 dimensions   

Figure 7: Comparison of Best-of-N sampling with VIDEOScORE2 and random ones on averaged 5 VBench dimensions.

得分基准关注评估者的数值预测（经过适当再缩放后）在整体质量或细分维度上与真实标注分数的对齐程度。• MJ-Bench-Video（Tong等人，2025）包含2,170个带有人为标注的视频，标记了$\{ 0 , 1 , 2 \}$的细节级别得分。我们使用{细腻度、对齐度、一致性和连贯性}并平均VIDEOScORE2的三个维度，以与它们的整体得分进行比较。• VideoPhy2-test（Bansal等人，2025）包括3,396个视频，这些视频在语义一致性和物理一致性上按照15分制进行了注释，直接匹配VIDEOScORE2的第二和第三维度。为了在不同焦点和维度的基准间保持一致性，我们进行了维度映射和真实标注得分再缩放，具体细节见附录B.1。

# 4.3 基准模型

为确保对VIDEOScoRE2进行全面而严谨的评估，我们对超过10种基线方法进行了评估，这些方法涵盖了多种方法论家族，分为两类。在提示多模态大语言模型时，我们使用与训练数据相同的查询模板，并提供采样的视频帧作为当前最先进的支持视觉的大语言模型的输入，以进行直接评分，包括Gemini-2.5-Pro（谷歌，2025b）、GPT-5（OpenAI，2025）、Claude-4-Sonnet（Anthropic，2025）、Grok-4（xAI，2025）、GLM-4.1v-9b-Thinking（团队等，2025）、Llama-4-Maverick（Meta，2025）和Qwen2.5-VL-72B-Instruct（Bai等，2025）。视觉奖励/评分模型可以根据是否支持视频输入进行分类。

• 仅图像模型：我们采用 ImageReward（Xu 等，2023）、DeQA-Score（You 等，2025）和 Q-Insight（Li 等，2025）。对于视频评估，帧以与视频模型相同的帧率进行采样。ImageReward 和 DeQA-Score 生成一个总体分数，而 Q-Insight 支持特定维度的查询，我们将其与 VIDEoScORE2 的三个维度对齐。 • 视频能力模型：我们包括 VideoReward（Liu 等，2025）、UnifiedReward（Wang 等，2025c）、VideoScore（He 等，2024）和 VideoPhy2（Bansal 等，2025），这些模型支持多维评分。其他模型如 VisionReward（Xu 等，2024）、Q-Align（Wu 等，2023b）和 DOVER（Wu 等，2023a）仅提供一个总体分数。大多数模型输出分数时没有详细推理。VisionReward 使用细粒度的二元问题汇总成一个分数，但缺乏明确的解释。LiFT 添加了简短的评论，但这些仍然是高层次和肤浅的。相比之下，VIDEOScORE2 生成维度级分数和综合分析，使其评估更具可解释性。由于不同模型使用不同的维度和尺度，我们对所有输出进行重新缩放和调整，以匹配 ViDEOScoRE2 的设置（详见附录 B.2）。

# 4.4 评估结果

我们在表5中报告了ViDEoSCORE-BENCH-v2的结果，包括准确率（无松弛和有松弛）和相关性指标（PLCC）。对于浮点输出模型，准确率的分数经过四舍五入，而相关性的分数保持原始值。VIDEOScoRE2在所有维度和指标上超过了最佳基线。我们进一步在四个领域外（OoD）基准上进行了测试：两个成对偏好和两个分数点（第4.2节）。在表格中，Overall表示一个明确的总体分数，而$A \nu g$是各维度的均值；偏好结果包括平局。如表6所示，虽然ViDEoScoRE2并不总是在每个基准上都是最佳模型，但它实现了最高的整体平均分。

Table 5: Accuracy and correlation between model answer and human score on ViDEoSCORE-BENCH-v2. Relaxed Accuracy counts cases where the prediction differs from the ground truth by at most one point. Bold denotes the best model and the underlined denotes the second best.   

<table><tr><td rowspan="2">VideoScore-Bench-v2</td><td colspan="4">Accuracy</td><td colspan="4">Relaxed Accuracy</td><td colspan="4">PLCC</td></tr><tr><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td></tr><tr><td colspan="10">Prompting MLLM</td><td></td><td></td><td></td></tr><tr><td>Claude-Sonnet-4</td><td>33.07</td><td>29.86</td><td>23.85</td><td>28.93</td><td>76.35</td><td>76.95</td><td>61.92</td><td>71.74</td><td>20.17</td><td>30.64</td><td>18.01</td><td>22.94</td></tr><tr><td>Gemini-2.5-Pro</td><td>29.92</td><td>29.72</td><td>24.07</td><td>27.90</td><td>71.49</td><td>70.88</td><td>61.45</td><td>67.94</td><td>26.71</td><td>32.96</td><td>19.75</td><td>26.47</td></tr><tr><td>GPT-5</td><td>30.72</td><td>27.91</td><td>20.08</td><td>26.24</td><td>73.90</td><td>72.29</td><td>60.84</td><td>69.01</td><td>13.38</td><td>23.34</td><td>17.24</td><td>17.99</td></tr><tr><td>GLM-4.1v-9B</td><td>33.27</td><td>31.46</td><td>21.42</td><td>28.72</td><td>80.76</td><td>77.15</td><td>61.22</td><td>73.04</td><td>28.03</td><td>16.80</td><td>10.18</td><td>18.34</td></tr><tr><td colspan="10">Reward/Scoring Models for Image</td><td colspan="3"></td></tr><tr><td>ImageReward</td><td>29.06</td><td>28.06</td><td>27.26</td><td>28.13</td><td>65.13</td><td>68.94</td><td>61.72</td><td>65.26</td><td>28.23</td><td>40.76</td><td>23.26</td><td>30.75</td></tr><tr><td>DeQA-Score</td><td>36.87</td><td>28.66</td><td>32.06</td><td>32.53</td><td>85.37</td><td>77.15</td><td>80.96</td><td>81.16</td><td>44.87</td><td>23.96</td><td>29.73</td><td>32.85</td></tr><tr><td>Q-Insight</td><td>33.60</td><td>30.60</td><td>31.00</td><td>31.73</td><td>81.40</td><td>77.40</td><td>75.60</td><td>78.13</td><td>41.05</td><td>25.44</td><td>27.54</td><td>31.34</td></tr><tr><td colspan="10">Reward/Scoring Models for Video</td><td colspan="3"></td></tr><tr><td>VideoScore1.1</td><td>41.48</td><td>34.87</td><td>38.88</td><td>38.41</td><td>90.98</td><td>82.37</td><td>86.97</td><td>86.77</td><td>49.00</td><td>30.90</td><td>47.00</td><td>42.30</td></tr><tr><td>VideoReward</td><td>23.45</td><td>28.86</td><td>-</td><td>26.16</td><td>60.32</td><td>67.74</td><td>-</td><td>64.03</td><td>46.36</td><td>48.31</td><td>-</td><td>47.34</td></tr><tr><td>UnifiedReward</td><td>25.20</td><td>27.20</td><td>22.80</td><td>25.07</td><td>71.00</td><td>64.80</td><td>68.00</td><td>67.93</td><td>58.61</td><td>43.91</td><td>53.64</td><td>52.05</td></tr><tr><td>VisionReward</td><td>41.28</td><td>33.47</td><td>35.07</td><td>36.61</td><td>87.17</td><td>84.37</td><td>82.16</td><td>84.57</td><td>46.85</td><td>45.32</td><td>38.25</td><td>43.47</td></tr><tr><td>Q-Align</td><td>28.66</td><td>28.06</td><td>27.86</td><td>28.19</td><td>75.55</td><td>69.74</td><td>68.94</td><td>71.41</td><td>54.71</td><td>34.01</td><td>37.78</td><td>42.17</td></tr><tr><td>AIGVE-MACS</td><td>20.12</td><td>12.48</td><td>14.09</td><td>15.56</td><td>62.37</td><td>46.48</td><td>45.27</td><td>51.37</td><td>27.30</td><td>6.90</td><td>13.03</td><td>15.74</td></tr><tr><td>VideoPhy2-AutoEval</td><td>-</td><td>28.46</td><td>16.23</td><td>22.35</td><td>-</td><td>73.75</td><td>52.31</td><td>63.03</td><td>-</td><td>35.42</td><td>25.41</td><td>30.42</td></tr><tr><td>Dover</td><td>39.08</td><td>31.06</td><td>31.86</td><td>34.00</td><td>84.77</td><td>74.75</td><td>75.92</td><td>78.48</td><td>50.24</td><td>32.83</td><td>33.00</td><td>38.69</td></tr><tr><td colspan="10">ViDEOScORE2</td><td colspan="3"></td></tr><tr><td>Ours</td><td>50.10</td><td>43.88</td><td>39.08</td><td>44.35</td><td>92.99</td><td>91.38</td><td>87.98</td><td>90.78</td><td>60.13</td><td>62.60</td><td>52.73</td><td>60.37</td></tr><tr><td>Δ over Best Baseline</td><td>+8.62</td><td>+9.01</td><td>+0.20</td><td>+5.94</td><td>+2.80</td><td>+7.01</td><td>+1.01</td><td>+4.01</td><td>+1.52</td><td>+14.29</td><td>-0.91</td><td>+8.32</td></tr></table>

Table 6: Performance comparison on out-of-domain benchmarks, with 2 pairwise preference benchmarks and 3 point-score benchmarks. Bold denotes the best model and the underlined denotes the second best. For "OOD Preference Benchmark," performance is computed over all test samples.   

<table><tr><td rowspan="2">OOD Bench</td><td rowspan="2">Average</td><td colspan="2">OOD Preference Benchmark</td><td colspan="2">OOD Point Score Benchmark</td></tr><tr><td>VideoGen- Reward Bench</td><td>T2VQA-DB (Preference)</td><td>MJ-Bench -Video</td><td>VideoPhy2 -test</td></tr><tr><td colspan="6">Reward/Scoring Models for Image</td></tr><tr><td>ImageReward</td><td>37.40</td><td>47.14</td><td>43.46</td><td>37.51</td><td>21.48</td></tr><tr><td>DeQA-Score</td><td>40.54</td><td>53.88</td><td>35.22</td><td>44.19</td><td>28.85</td></tr><tr><td>Q-Insight</td><td>46.05</td><td>54.05</td><td>46.65</td><td>52.58</td><td>30.90</td></tr><tr><td colspan="6">Reward/Scoring Models for Video</td></tr><tr><td>VideoScore-v1.1</td><td>38.87</td><td>16.79</td><td>39.18</td><td>71.57</td><td>27.95</td></tr><tr><td>VideoReward</td><td>44.73</td><td>59.69</td><td>36.15</td><td>51.75</td><td>31.33</td></tr><tr><td>UnifiedReward</td><td>37.22</td><td>53.31</td><td>50.39</td><td>23.18</td><td>22.02</td></tr><tr><td>VisionReward</td><td>42.86</td><td>54.31</td><td>37.64</td><td>56.91</td><td>22.58</td></tr><tr><td>Q-Align</td><td>32.62</td><td>42.05</td><td>43.24</td><td>21.97</td><td>23.22</td></tr><tr><td>AIGVE-MACS</td><td>30.48</td><td>37.09</td><td>36.91</td><td>31.00</td><td>16.93</td></tr><tr><td>VideoPhy2</td><td>29.13</td><td>30.75</td><td>24.12</td><td>24.00</td><td>37.64</td></tr><tr><td>Dover</td><td>42.70</td><td>54.27</td><td>44.62</td><td>43.69</td><td>28.21</td></tr><tr><td colspan="6">VIdEOSCORE2</td></tr><tr><td>Ours</td><td>50.37</td><td>51.53</td><td>50.60</td><td>65.77</td><td>33.58</td></tr></table>

Table 7: Ablations on RL start point, rationale in SFT and score output format.   

<table><tr><td rowspan="2">Ablations</td><td>In-Domain</td><td colspan="2">OOD Preference Benchmark</td><td colspan="2">OOD Point Score Benchmark</td></tr><tr><td>VideoScore-BencH-v2</td><td>VideoGen- Reward-Bench</td><td>T2VQA-DB (Preference)</td><td>MJ-Bench -Video</td><td>VideoPhy2 -test</td></tr><tr><td>RL w/o SFT</td><td>36.70</td><td>54.53</td><td>54.54</td><td>56.43</td><td>27.69</td></tr><tr><td rowspan="2">RL w/ SFT w/ CoT (default)</td><td>44.53</td><td>51.53</td><td>50.60</td><td>65.77</td><td>33.58</td></tr><tr><td>39.81</td><td>50.79</td><td>52.36</td><td>66.88</td><td>30.02</td></tr><tr><td rowspan="2">w/o CoT Normalized (default)</td><td>32.17</td><td>54.74</td><td>58.63</td><td>59.06</td><td>21.83</td></tr><tr><td>44.53</td><td>51.53</td><td>50.60</td><td>65.77</td><td>33.58</td></tr><tr><td>Raw Int Score</td><td>45.83</td><td>51.19</td><td>30.22</td><td>66.51</td><td>34.51</td></tr></table>

为了进一步验证VIDEOSCORE2在视频评估中的有效性，我们进行人类检查，以检查其预测的分数是否合理，以及分析是否准确和适当。定性示例见附录E。

# 4.5 基于视频分数的最优采样方法

我们使用最佳 $n$（BoN）采样（$n = 5$）评估 VIDEOScoRE2，模型从候选视频中选择最佳视频。使用了六个中等或较差质量的 T2V 模型，避免使用非常强的模型，以突出 BoN 效应。在 500 个提示下，每个模型生成 $500 \times 5$ 个视频。VBench 上的比较（图 7）显示 BoN 一直优于随机采样，确认 VIDEOScoRE2 有效引导更高质量的选择。完整结果见附录 C.4。

# 4.6 消融研究

除了对 SFT 设置、RL 训练步骤以及推理配置的消融研究（附录 D），我们还进行了以下研究，为设计 ViDEOScORE2 提供更多见解，总结见表 7。 冷启动。我们比较了从基础 Qwen2.5-VL-7B-Instruct 初始化的 RL 与 SFT 检查点。尽管 SFT 版本在每个基准上并不总是优越，但在 VIDEOScoRE-BENCH-V2 和 OOD 基准上，其平均得分更高。这表明 SFT 提供了一个更强的起点，使 RL 能够专注于奖励对齐，而不是任务格式。 有无理由的 SFT。我们进一步测试了有无类似思维链（CoT）的理由的 SFT。虽然基于 CoT 的版本在偏好基准上略显不足，但在点得分基准上表现明显更好，因此平均提升了泛化能力。这确认了理由不仅对可解释性重要，而且对整体鲁棒性有益。 得分格式。我们通过比较原始整数得分和标准化浮动得分来消融输出格式。虽然整数在 OOD 点得分基准上表现略有优势，但在 OOD 偏好任务中表现明显较差。使用标准化浮动得分则实现了更好的平衡，保持了点得分的准确性，同时在偏好设置中捕捉到了更细微的质量差异。

# 5 结论

在本研究中，我们引入了VIDEoScoRE2，用于多维度、可解释且符合人类标准的AI生成视频评估。通过建立一个全面的注释管道，收集多样的提示、生成视频以及可靠的分数和理由，我们能够在二阶段范式中训练VIDEoScoRE2。综合实验表明，我们的模型在域内和域外基准测试中均优于现有评估器。我们相信，VIDEoScoRE2为可信的评估和与人类对齐的生成视频模型训练开辟了一条新路径。此外，我们的评估结果还显示，模型在评估生成模型中的物理和常识方面依然存在困难，这凸显了视频评估器对世界模型的重要性。我们将这一方向留作未来研究的探索。

# 伦理声明

本研究遵循ICLR伦理规范。在本研究中，未涉及人类受试者或动物实验。使用的所有数据集，包括我们整理的ViDEOFEEDBACK2，均符合相关使用指南进行来源和处理，确保未侵犯隐私或知识产权。在提示收集过程中，我们应用严格的过滤以排除不适宜、危害性或其他不当内容，并确保提示中未涉及个人可识别信息（PII）或敏感实体。用于标注的视频由公开可用的文本到视频模型生成，仅保留非敏感、安全的提示。我们的标注指南强调公平性和一致性，所有标注员均接受培训，以避免引入偏见或歧视性的判断。未收集或使用任何个人可识别信息，也未进行可能引发隐私或安全问题的实验。我们致力于在整个研究过程中保持透明、公正和诚信。

# 可复现性声明

论文中使用的所有代码和数据集将在论文接受后开源。我们还提供了详尽的训练（见附录 D）和评估（见附录 C）细节，以帮助社区进行复现。

# REFERENCES

Anthropic. Claude-sonnet-4. https://www.anthropic.com/news/claude-4, 2025.

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.   
Hritik Bansal, Clark Peng, Yonatan Bitton, Roman Goldenberg, Aditya Grover, and Kai-Wei Chang. Videophy-2: A challenging action-centric physical commonsense evaluation in video generation, 2025.URL https://arxiv.org/abs/2503.06800.   
Haoxin Chen, Yong Zhang, Xiaodong Cun, Menghan Xia, Xintao Wang, Chao Weng, and Ying Shan. Videocrafter2: Overcoming data limitations for high-quality video diffusion models, 2024.   
Tianzhe Chu, Yuexiang Zhai, Jihan Yang, Shengbang Tong, Saining Xie, Dale Schuurmans, Quoc V. Le, Sergey Levine, and Yi Ma. Sft memorizes, rl generalizes: A comparative study of foundation model post-training. ArXiv, abs/2501.17161, 2025. URL https: / /api. semanticscholar.org/CorpusID:275932560.   
Weichen Fan, Chenyang Si, Junhao Song, Zhenyu Yang, Yinan He, Long Zhuo, Ziqi Huang, Ziyue Dong, Jingwen He, Dongwei Pan, et al. Vchitect-2.0: Parallel transformer for scaling up video diffusion models. arXiv preprint arXiv:2501.08453, 2025.   
Kaituo Feng, Kaixiong Gong, Bohao Li, Zonghao Guo, Yibing Wang, Tianshuo Peng, Junfei Wu, Xiaoying Zhang, Benyou Wang, and Xiangyu Yue. Video-r1: Reinforcing video reasoning in mllms, 2025.URL https://arxiv.org/abs/2503.21776.   
Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Caifeng Shan, Ran He, and Xing Sun. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis, 2025. URL https://arxiv.org/abs/2405.21075.

Google. Google-veo3. https://aistudio.google.com/models/veo-3,2025a.

Google. Gemini-2.5-pro. https://deepmind.google/models/gemini/pro/,2025b.

Yuwei Guo, Ceyuan Yang, Anyi Rao, Zhengyang Liang, Yaohui Wang, Yu Qiao, Maneesh Agrawala, Dahua Lin, and Bo Dai. Animatediff: Animate your personalized text-to-image diffusion models without specific tuning. International Conference on Learning Representations, 2024.

Yoav HaCohen, Nisan Chiprut, Benny Brazowski, Daniel Shalem, Dudu Moshe, Eitan Richardson, Eran Levin, Guy Shiran, Nir Zabari, Ori Gordon, Poriya Panet, Sapir Weissbuch, Victor Kulikov, Yaki Bitterman, Zeev Melumian, and Ofir Bibi. Ltx-video: Realtime video latent diffusion. arXiv preprint arXiv:2501.00103, 2024.

Xuan He, Dongfu Jiang, Ge Zhang, Max Ku, Achint Soni, Sherman Siu, Haonan Chen, Abhranil Chandra, Ziyan Jiang, Aaran Arulraj, Kai Wang, Quy Duc Do, Yuansheng Ni, Bohan Lyu, Yaswanth Narsupalli, Rongqi Fan, Zhiheng Lyu, Yuchen Lin, and Wenhu Chen. Videoscore: Building automatic metrics to simulate fine-grained human feedback for video generation, 2024. URLhttps://arxiv.org/abs/2406.15252.

Levon Khachatryan, Andranik Movsisyan, Vahram Tadevosyan, Roberto Henschel, Zhangyang Wang, Shant Navasardyan, and Humphrey Shi. Text2video-zero: Text-to-image diffusion models are zero-shot video generators. arXiv preprint arXiv:2303.13439, 2023.

Tengchuan Kou, Xiaohong Liu, Zicheng Zhang, Chunyi Li, Haoning Wu, Xiongkuo Min, Guangtao Zhai, and Ning Liu. Subjective-aligned dataset and metric for text-to-video quality assessment, 2024.URL https://arxiv.org/abs/2403.11956.

Kuaishou. Kling-1.6. https://app.klingai.com/global,2025.

Weiqi Li, Xuanyu Zhang, Shijie Zhao, Yabin Zhang, Junlin Li, Li Zhang, and Jian Zhang. Q-insight: Understanding image quality via visual reinforcement learning. arXiv preprint arXiv:2503.22679, 2025.

Bin Lin, Yunyang Ge, Xinhua Cheng, Zongjian Li, Bin Zhu, Shaodong Wang, Xianyi He, Yang Ye, Shenghai Yuan, Liuhan Chen, et al. Open-sora plan: Open-source large video generation model. arXiv preprint arXiv:2412.00131, 2024a.

Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection, 2024b. URL ht tps : / / arxiv. org/abs/2311.10122.

Jie Liu, Gongye Liu, Jiajun Liang, Ziyang Yuan, Xiaokun Liu, Mingwu Zheng, Xiele Wu, Qiulin Wang, Wenyu Qin, Menghan Xia, et al. Improving video generation with human feedback. arXiv preprint arXiv:2501.13918, 2025.

Ze Liu, Jia Ning, Yue Cao, Yixuan Wei, Zheng Zhang, Stephen Lin, and Han Hu. Video swin transformer, 2021.URL https://arxiv.org/abs/2106.13230.

Juoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, Yu Zhou, Deshan Sun, Deyu Zhou, Jian Zhou, Kaijun Tan, Kang An, Mei Chen, Wei Ji, Qiling Wu, Wen Sun, Xin Han, Yanan Wei, Zheng Ge, Aojie Li, Bin Wang, Bizhu Huang, Bo Wang, Brian Li, Changxing Miao, Chen Xu, Chenfei Wu, Chenguang Yu, Dapeng Shi, Dingyuan Hu, Enle Liu, Gang Yu, Ge Yang, Guanzhe Huang, Gulin Yan, Haiyang Feng, Hao Nie, Haonan Jia, Hanpeng Hu, Hanqi Chen, Haolong Yan, Heng Wang, Hongcheng Guo, Huilin Xiong, Huixin Xiong, Jiahao Gong, Jianchang Wu, Jiaoren Wu, Jie Wu, Jie Yang, Jiashuai Liu, Jiashuo Li, Jingyang Zhang, Junjing Guo, Junzhe Lin, Kaixiang Li, Lei Liu, Lei Xia, Liang Zhao, Liguo Tan, Liwen Huang, Liying Shi, Ming Li, Mingliang Li, Muhua Cheng, Na Wang, Qiaohui Chen, Qinglin He, Qiuyan Liang, Quan Sun, Ran Sun, Rui Wang, Shaoliang Pang, Shiliang Yang, Sitong Liu, Siqi Liu, Shuli Gao, Tiancheng Cao, Tianyu Wang, Weipeng Ming, Wenqing He, Xu Zhao, Xuelin Zhang, Xianfang Zeng, Xiaojia Liu, Xuan Yang, Yaqi Dai, Yanbo Yu, Yang Li, Yineng Deng, Yingming Wang, Yilei Wang, Yuanwei Lu, Yu Chen, Yu Luo, Yuchu Luo, Yuhe Yin, Yuheng Feng, Yuxiang Yang, Zecheng Tang, Zekai Zhang, Zidong Yang, Binxing Jiao, Jiansheng Chen, Jing Li, Shuchang Zhou, Xiangyu Zhang, Xinhao Zhang, Yibo Zhu, Heung-Yeung Shum, and Daxin Jiang. Step-video-t2v technical report: The practice, challenges, and future of video foundation model, 2025a. URL https://arxiv.org/abs/2502.10248.

Wentao Ma, Weiming Ren, Yiming Jia, Zhuofeng Li, Ping Nie, Ge Zhang, and Wenhu Chen. Videoeval-pro: Robust and realistic long video understanding evaluation, 2025b. URL ht tps : //arxiv.org/abs/2505.14640.

Xin Ma, Yaohui Wang, Xinyuan Chen, Gengyun Jia, Ziwei Liu, Yuan-Fang Li, Cunjian Chen, and Yu Qiao. Latte: Latent diffusion transformer for video generation, 2025c. URL https : / / arxiv.org/abs/2401.03048.

Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Shahbaz Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024), 2024.

Meta. Llama-4-herd. https://ai.meta.com/blog/ llama-4-multimodal-intelligence/,2025.

John Mullan, Duncan Crawbuck, and Aakash Sastry. Hotshot-XL, October 2023. URL ht tps : //github.com/hotshotco/hotshot-xl.

OpenAI. Openai sora. https: //openai. com/sora, 2024.

OpenAI. Gpt-5. https://openai.com/index/introducing-gpt-5/,2025.

Pika-Labs. Pika-v2.2. https://pikalabs.org/pika-2-2,2025.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models, 2024. URL https : / / arxiv . org/abs / 2402 . 03300.

Spencer Sterling. Zeroscope v2, 2024. URL https://huggingface.co/cerspense/ zeroscope_v2_576w.

CreateAI Team. Ruyi-mini-7b. https://github.com/IamCreateAI/Ruyi-Models, 2024a.

Genmo Team. Mochi l. https://github.com/genmoai/models, 2024b.

✓ Team, Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, Shuaiqi Duan, Weihan Wang, Yan Wang, Yean Cheng, Zehai He, Zhe Su, Zhen Yang, Ziyang Pan, Aohan Zeng, Baoxu Wang, Bin Chen, Boyan Shi, Changyu Pang, Chenhui Zhang, Da Yin, Fan Yang, Guoqing Chen, Jiazheng Xu, Jiale Zhu, Jiali Chen, Jing Chen, Jinhao Chen, Jinghao Lin, Jinjiang Wang, Junjie Chen, Leqi Lei, Letian Gong, Leyi Pan, Mingdao Liu, Mingde Xu, Mingzhi Zhang, Qinkai Zheng, Sheng Yang, Shi Zhong, Shiyu Huang, Shuyuan Zhao, Siyan Xue, Shangqin Tu, Shengbiao Meng, Tianshu Zhang, Tianwei Luo, Tianxiang Hao, Tianyu Tong, Wenkai Li, Wei Jia, Xiao Liu, Xiaohan Zhang, Xin Lyu, Xinyue Fan, Xuancheng Huang, Yanling Wang, Yadong Xue, Yanfeng Wang, Yanzi Wang, Yifan An, Yifan Du, Yiming Shi, Yiheng Huang, Yilin Niu, Yuan Wang, Yuanchang Yue, Yuchen Li, Yutao Zhang, Yuting Wang, Yu Wang, Yuxuan Zhang, Zhao Xue, Zhenyu Hou, Zhengxiao Du, Zihan Wang, Peng Zhang, Debing Liu, Bin Xu, Juanzi Li, Minlie Huang, Yuxiao Dong, and Jie Tang. $\mathrm { G l m } { \cdot } 4 . 5 \mathrm { v }$ and $\mathrm { g l m } { - } 4 . 1 \mathrm { v }$ -thinking: Towards versatile multimodal reasoning with scalable reinforcement learning, 2025. URL https: //arxiv.org/abs/2507.01006.

Haibo Tong, Zhaoyang Wang, Zhaorun Chen, Haonian Ji, Shi Qiu, Siwei Han, Kexin Geng, Zhongkai Xue, Yiyang Zhou, Peng Xia, Mingyu Ding, Rafael Rafailov, Chelsea Finn, and Huaxiu Yao. Mj-video: Fine-grained benchmarking and rewarding video preferences in video generation, 2025.URL https://arxiv.org/abs/2502.01719.

Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, Jianyuan Zeng, Jiayu Wang, Jingfeng Zhang, Jingren Zhou, Jinkai Wang, Jixuan Chen, Kai Zhu, Kang Zhao, Keyu Yan, Lianghua Huang, Mengyang Feng, Ningyi Zhang, Pandeng Li, Pingyu Wu, Ruihang Chu, Ruili Feng, Shiwei Zhang, Siyang Sun, Tao Fang, Tianxing Wang, Tianyi Gui, Tingyu Weng, Tong Shen, Wei Lin, Wei Wang, Wei Wang, Wenmeng Zhou, Wente Wang, Wenting Shen, Wenyuan Yu, Xianzhong Shi, Xiaoming Huang, Xin Xu, Yan Kou, Yangyu Lv, Yifei Li, Yijing Liu, Yiming Wang, Yingya Zhang, Yitong Huang, Yong Li, You Wu, Yu Liu, Yulin Pan, Yun Zheng, Yuntao Hong, Yupeng Shi, Yutong Feng, Zeyinzi Jiang, Zhen Han, Zhi-Fan Wu, and Ziyu Liu. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.

Jiuniu Wang, Hangjie Yuan, Dayou Chen, Yingya Zhang, Xiang Wang, and Shiwei Zhang. Modelscope text-to-video technical report, 2023. URL https : / /arxiv . org/abs /2308. 06571.

Qiuheng Wang, Yukai Shi, Jiarong Ou, Rui Chen, Ke Lin, Jiahao Wang, Boyuan Jiang, Haotian Yang, Mingwu Zheng, Xin Tao, Fei Yang, Pengfei Wan, and Di Zhang. Koala-36m: A large-scale video dataset improving consistency between fine-grained conditions and video content, 2025a. URLhttps://arxiv.org/abs/2410.08260.

Wenhao Wang and Yi Yang. Vidprom: A million-scale real prompt-gallery dataset for text-to-video diffusion models, 2024. URL https://arxiv.org/abs/2403.06098.

Yaohui Wang, Xinyuan Chen, Xin Ma, Shangchen Zhou, Ziqi Huang, Yi Wang, Ceyuan Yang, Yinan He, Jiashuo Yu, Peiqing Yang, et al. Lavie: High-quality video generation with cascaded latent diffusion models. IJCV, 2024a.

Yi Wang, Kunchang Li, Yizhuo Li, Yinan He, Bingkun Huang, Zhiyu Zhao, Hongjie Zhang, Jilan Xu, Yi Liu, Zun Wang, Sen Xing, Guo Chen, Junting Pan, Jiashuo Yu, Yali Wang, Limin Wang, and Yu Qiao. Internvideo: General video foundation models via generative and discriminative learning,2022.URL https://arxiv.org/abs/2212.03191.

Yibin Wang, Zhiyu Tan, Junyan Wang, Xiaomeng Yang, Cheng Jin, and Hao Li. Lift: Leveraging human feedback for text-to-video model alignment, 2025b. URL ht tps : / / arxiv . org/ abs/2412.04814.

Yibin Wang, Yuhang Zang, Hao Li, Cheng Jin, and Jiaqi Wang. Unified reward model for multimodal understanding and generation. arXiv preprint arXiv:2503.05236, 2025c.

Yiping Wang, Xuehai He, Kuan Wang, Luyao Ma, Jianwei Yang, Shuohang Wang, Simon Shaolei Du, and Yelong Shen. Is your world simulator a good story presenter? a consecutive eventsbased benchmark for future long video generation, 2024b. URL ht tps : / / arxiv . org/abs / 2412.16211.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models, 2023.URLhttps://arxiv.org/abs/2201.11903.

Yuetian Weng, Mingfei Han, Haoyu He, Xiaojun Chang, and Bohan Zhuang. Longvlm: Efficient long video understanding via large language models, 2024. URL https: / /arxiv. org/ abs/2404.03384.

Haoning Wu, Erli Zhang, Liang Liao, Chaofeng Chen, Jingwen Hou Hou, Annan Wang, Wenxiu Sun Sun, Qiong Yan, and Weisi Lin. Exploring video quality assessment on user generated contents from aesthetic and technical perspectives. In International Conference on Computer Vision (ICCV), 2023a.

Haoning Wu, Zicheng Zhang, Weixia Zhang, Chaofeng Chen, Chunyi Li, Liang Liao, Annan Wang, Erli Zhang, Wenxiu Sun, Qiong Yan, Xiongkuo Min, Guangtai Zhai, and Weisi Lin. Q-align: Teaching lmms for visual scoring via discrete text-defined levels. arXiv preprint arXiv:2312.17090, 2023b. Equal Contribution by Wu, Haoning and Zhang, Zicheng. Project Lead by Wu, Haoning. Corresponding Authors: Zhai, Guangtai and Lin, Weisi.

xAI. Grok-4. https://x.ai/news/grok-4,2025.

Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, and Yuxiao Dong. Imagereward: learning and evaluating human preferences for text-to-image generation. In Proceedings of the 37th International Conference on Neural Information Processing Systems, pages 1590315935, 2023.   
Jiazheng Xu, Yu Huang, Jiale Cheng, Yuanming Yang, Jiajun Xu, Yuan Wang, Wenbo Duan, Shen Yang, Qunlin Jin, Shurun Li, Jiayan Teng, Zhuoyi Yang, Wendi Zheng, Xiao Liu, Ming Ding, Xiaohan Zhang, Xiaotao Gu, Shiyu Huang, Minlie Huang, Jie Tang, and Yuxiao Dong. Visionreward: Fine-grained multi-dimensional human preference learning for image and video generation, 2024.URL https://arxiv.org/abs/2412.21059.   
Yuhang Yang, Ke Fan, Shangkun Sun, Hongxiang Li, Ailing Zeng, FeiLin Han, Wei Zhai, Wei Liu, Yang Cao, and Zheng-Jun Zha. Videogen-eval: Agent-based system for video generation evaluation. arXiv preprint arXiv:2503.23452, 2025.   
Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, et al. Cogvideox: Text-to-video diffusion models with an expert transformer. arXiv preprint arXiv:2408.06072, 2024.   
Qinghao Ye, Haiyang Xu, Guohai Xu, Jiabo Ye, Ming Yan, Yiyang Zhou, Junyang Wang, Anwen Hu, Pengcheng Shi, Yaya Shi, Chenliang Li, Yuanhong Xu, Hehong Chen, Junfeng Tian, Qi Qian, Ji Zhang, Fei Huang, and Jingren Zhou. mplug-owl: Modularization empowers large language models with multimodality, 2024. URL https: //arxiv.org/abs/2304.14178.   
Zhiyuan You, Xin Cai, Jinjin Gu, Tianfan Xue, and Chao Dong. Teaching large language models to regress accurate image quality scores using score distribution. In IEEE Conference on Computer Vision and Pattern Recognition, 2025.   
Shenghai Yuan, Jinfa Huang, Yujun Shi, Yongqi Xu, Ruijie Zhu, Bin Lin, Xinhua Cheng, Li Yuan, and Jiebo Luo. Magictime: Time-lapse video generation models as metamorphic simulators. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025.   
Hang Zhang, Xin Li, and Lidong Bing.Video-llama: An instruction-tuned audio-visual language model for video understanding, 2023. URL https : / /arxiv.org/abs/2306. 02858.   
Yaowei Zheng, Richong Zhang, Junhao Zhang, Yanhan Ye, Zheyan Luo, Zhangchi Feng, and Yongqiang Ma. Llamafactory: Unified efficient fine-tuning of $1 0 0 +$ language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations), Bangkok, Thailand, 2024a. Association for Computational Linguistics. URLhttp://arxiv.org/abs/2403.13372.   
Zangwei Zheng, Xiangyu Peng, Tianji Yang, Chenhui Shen, Shenggui Li, Hongxin Liu, Yukun Zhou, Tianyi Li, and Yang You. Open-sora: Democratizing efficient video production for all. arXiv preprint arXiv:2412.20404, 2024b.

# APPENDIX

# A Data Collection and Processing 16

A.1 Collecting Text-to-Video Prompts 16   
A.2 Statistics of Generated Videos 18   
A.3 Video Examples from Different Quality Tiers. . 19   
A.4 Annotation Details. 21   
A.5 Prompt Templates for Annotation Processing 22

# B Evaluation Suite 24

B.1 Dimension Matching and Modification in Out-of-Domain Benchmarks . . . . . 24   
B.2 Dimension Matching and Score Rescaling for Baselines . 25

# C Full Evaluation Results 27

C.1 Full Results on VideoGen-Reward-Bench 27   
C.2 Full Results on MJ-Bench-Video . 28   
C.3 Full Results on VideoPhy2-test 29   
C.4 Full Results of Best-of-N sampling on VBench 30

# D Experiment Setuo and Ablation Studies 31

D.1 SFT experiment setup 31   
D.2 Ablation on sampling fps in SFT training 31   
D.3 Ablation on learning rate and epochs in SFT training 32   
D.4 Ablation on inference settings 33   
D.5 Ablation on RL training steps . 34

# E Case Studies 35

The Use of Large Language Models 37

# A Data Collection and Processing

A.1 COLLectIng TExt-To-ViDEo PromPtS

Source 1: VidProM

# Rule-based filtering.

•NSFW probability. The original dataset provides a probability that a given prompt may lead to NSFW content. We exclude prompts with NSFW probability greater than 0.2, following the original dataset's setting.   
Trigger-word filtering. Exclude prompts intended for image-to-video generation, which explicitly mention image attachments, and prompts specifying aspect ratios, or duration, which cannot be freely controlled in most T2V models. The trigger-word list includes: ["screen size", "16:9", "1:1", "3:4", "4k", "8k", "seconds", "message", "attach"].   
•Length control. Only prompts between 15 and 100 words are retained.

LLM Semantic filtering. To filter out unsuitable prompts, we use GPT-4o-mini for semantic checks and exclude problematic ones. Specifically, we remove prompts that:

•vague or meaningless, lacking a concrete task, •containing specific people or names, •missing substantive verbs or motion, closer to images than videos, describing over three actions or events, too complex for short videos.

SOurce 2: KOaLA-36M

# Rule-based filtering.

•Since prompts come from real video captions, we only keep those associated with video segments shorter than 5 seconds; longer captions usually describe too many actions and are unsuitable for short video generation. •Each videocaption pair includes a clarity score and an aesthetic quality score. We exclude captions with clarity score below 0.95 or aesthetic score below 4.0.

# LLM Semantic filtering and revising

Same semantic checks as for VidProM, removing ambiguous or low-quality prompts.

SOURCE 3: OCR-TEXT (MANUALLY COLLEcTED).

For the OCR-text category, we first drafted seed prompts that explicitly required text to appear in the video, then expanded them using LLMs to create realistic yet creative scenarios where text naturally integrates into the scene. These prompts are diverse and challenging, often harder to generate than purely human-written ones. For example:

•A painter adds brush strokes to a canvas, with a palette that says 'Portrait of a Lady, Acrylic Paints, Warm Tones and Fine Detail'.   
•A photographer adjusts their lens with 'Capture the Perfect Shot: Photography Tips and Tricks' displayed on a screen in front of them.

In total, 200 prompts were collected.

For the multi-action category, we followed a similar approach as OCR-text. We first drafted seed prompts containing two or three connected actions, then expanded and rewritten them with LLMs to produce diverse, story-like scenarios. In total, 200 prompts were collected, each describing a short narrative with three consecutive actions. For example:

•A woman adjusts her glasses, glances at the book with focus, and flips to the next page with a smile.   
A fluffy orange cat swats a ball of yarn, sends it rolling, then dashes after it and pounces mid-roll.

SOurcE 5: CaMera Motion (manuaLLy colLectEd).

For the camera-motion category, we did not generate entirely new prompts. Instead, we augmented existing prompts by appending explicit camera movement instructions at the end. Common motions include "Zoom in," "Zoom out," "Pan left," "Pan right," "Pan up," "Pan down," "Tilt up," "Til down," and "Tracking shot." This simple yet effective strategy allows the dataset to capture scenarios where video realism depends on both content generation and dynamic camera behavior.

![](images/7.jpg)  
Figure 8: Distribution of Length (Num of Words) for the Prompt Set.

![](images/8.jpg)  
Figure 9: Word Cloud for the Prompt Set.

# A.2 StATIstiCS OF GENERaTED VIDEOS

We generate videos for annotation using more than twenty text-to-video (T2V) models, spanning from early diffusion-based systems such as ModelScope (Wang et al., 2023) to recent high quality generators like Kling-1.6 (Kuaishou, 2025). This ensures a broad quality spectrum, covering both weak and strong generations.

As discussed in Section 3.1, to facilitate fairer comparisons and improve annotation reliability, we categorize these models into four coarse quality tiers. For each prompt, ten videos are sampled from ten different models while maintaining a balanced distribution across the four tiers. Typically 1-2 from "Poor / Early", 3-4 from Moderate, 3-4 from "Good", and 1 from "Perfect / Modern". The resulting videos vary widely in characteristics, with durations ranging from 1 to 6 seconds, resolutions from $2 5 6 \times 2 5 6$ up to $1 9 2 0 \times 9 8 2$ , and frame rates from 8 to 30 fps. A full summary of the models (and its variants) used is provided in Table 8.

Table 8:Detailed information of videos in our dataset, including t2v-model sources, video fps, resolution, duration, etc.   

<table><tr><td>T2V Model (Suffix code in dataset)</td><td>Open Source</td><td>FPS</td><td>Resolution</td><td>Duration</td><td>Num</td><td>Proportion</td></tr><tr><td colspan="7">Tier1: Perfert / Modern. 2814 videos, 10.36%</td></tr><tr><td>Kling-1.6 (Kuaishou, 2025) (r)</td><td>N</td><td>24.0</td><td>1280*720</td><td>5.0s</td><td>611</td><td>2.25%</td></tr><tr><td>Sora (OpenAI, 2024) (s)</td><td>N</td><td>30.0</td><td>1920*982</td><td>10.0s</td><td>298</td><td>1.10%</td></tr><tr><td>Pika-2.2 (Pika-Labs, 2025) (t)</td><td>N</td><td>24.0</td><td>1280*720</td><td>5.0s</td><td>321</td><td>1.18%</td></tr><tr><td>StepVideo-T2V (Ma et al., 2025a) (y)</td><td>Y</td><td>25.0</td><td>992*544</td><td>4.0s</td><td>741</td><td>2.73%</td></tr><tr><td>Wanx-2.1 (14B) (Wan et al., 2025) (w)</td><td>Y</td><td>25.0</td><td>832*480</td><td>3.9s</td><td>281</td><td>1.03%</td></tr><tr><td>Ruyi (Team, 2024a) (A)</td><td>Y</td><td>24.0</td><td>1008*576</td><td>5.0s</td><td>184</td><td>0.68%</td></tr><tr><td>CogVideoX-1.5 (Yang et al., 2024) (g)</td><td>Y</td><td>10.0</td><td>1360*768</td><td>4.0s</td><td>378</td><td>1.39%</td></tr></table>

Tier2: Good. 9598 videos, $3 3 . 5 3 \%$   

<table><tr><td>Wanx-2.1 (1.3B) (Wan et al., 2025) (v)</td><td>Y</td><td>24.0</td><td>832*480</td><td>3.9s</td><td>1497</td><td>5.51%</td></tr><tr><td>MagicTime (Yuan et al., 2025) (q)</td><td>Y</td><td>8.0</td><td>512*512</td><td>2.0s</td><td>1741</td><td>6.41%</td></tr><tr><td>Mochi1-Preview (Team, 2024b) (c)</td><td>Y</td><td>10.0</td><td>848*480</td><td>1.9s</td><td>1649</td><td>6.07%</td></tr><tr><td>LaVie-base (Wang et al., 2024a) (h)</td><td>Y</td><td>8.0</td><td>512*320</td><td>2.0s</td><td>1547</td><td>5.69%</td></tr><tr><td>CogVideoX (5B) (Yang et al., 2024) (f)</td><td>Y</td><td>10.0</td><td>720*480</td><td>4.0s</td><td>1786</td><td>6.57%</td></tr><tr><td>OpenSora-Plan (v1.3) (Lin et al., 2024a) (u)</td><td>Y</td><td>18.0</td><td>640*352</td><td>5.2s</td><td>1378</td><td>5.07%</td></tr></table>

Tier3: Moderate. 11349 videos, $4 1 . 7 7 \%$   

<table><tr><td>CogVideoX (2B) (Yang et al., 2024) (e)</td><td>Y</td><td>10.0</td><td>720*480</td><td>4.0s</td><td>1774</td><td>6.53%</td></tr><tr><td>LTX-Video-0.9.5 (HaCohen et al., 2024) (z)</td><td>Y</td><td>25.0</td><td>704*480</td><td>4.8s</td><td>1692</td><td>6.23%</td></tr><tr><td>OpenSora (v1.2) (Zheng et al., 2024b) (x)</td><td>Y</td><td>8.0</td><td>640*480</td><td>1.6s</td><td>907</td><td>3.34%</td></tr><tr><td>Latte (Ma et al., 2025c) (b)</td><td>Y</td><td>10.0</td><td>512*512</td><td>1.6s</td><td>1510</td><td>5.56%</td></tr><tr><td>VideoCrafter2 (Chen et al., 2024) (n)</td><td>Y</td><td>10.0</td><td>512*320</td><td>1.6s</td><td>1172</td><td>4.31%</td></tr><tr><td>Vchitect-2.0 (Fan et al., 2025) (p)</td><td>Y</td><td>10.0</td><td>512*320</td><td>1.6s</td><td>1235</td><td>4.55%</td></tr><tr><td>AnimateDiff (Guo et al., 2024) (a)</td><td>Y</td><td>10.0</td><td>512*512</td><td>2.4s</td><td>1755</td><td>6.46%</td></tr><tr><td>Hotshot-XL (Mullan et al., 2023) (m)</td><td>Y</td><td>8.0</td><td>673*384</td><td>1.0s</td><td>1304</td><td>4.80%</td></tr></table>

Tier4: Poor / Early. 3407 videos, $1 2 . 5 4 \%$   

<table><tr><td>ModelScope (Wang et al., 2023) (d)</td><td>Y</td><td>10.0</td><td>256*256</td><td>2.4s</td><td>967</td><td>3.56%</td></tr><tr><td>LTX-Video-0.9.1 (HaCohen et al., 2024) (i)</td><td>Y</td><td>10.0</td><td>704*512</td><td>3.3s</td><td>1333</td><td>4.91%</td></tr><tr><td>ZeroScope (Sterling, 2024) (j)</td><td>Y</td><td>10.0</td><td>256*256</td><td>2.4s</td><td>395</td><td>1.45%</td></tr><tr><td>T2V-Zero (Khachatryan et al., 2023) (k)</td><td>Y</td><td>10.0</td><td>256*256</td><td>0.8s</td><td>712</td><td>2.62%</td></tr></table>

All: 27168 videos

# A.3 Video Examples from Different Quality Tiers.

Below we show some videos of each quality tier, from "Perfect / Modern" to "Poor / Early".

![](images/9.jpg)

Example video of the quality tier "Perfect / Modern", from Kling-1.6. Prompt is: A woman ties a red ribbon around a gift box, carefully wraps it in shiny paper, and then smiles as she hands it to her friend.

![](images/10.jpg)

Example video of the quality tier "Perfect / Modern", from Sora. Prompt is: A young man in glasses and a gray t-shirt stands on a wooden deck, gesturing with his hands and expressing different emotions. The background shows a scenic forest with tall trees and a clear sky. His facial expressions change as he moves his hands, sometimes near his face, indicating various reactions. The camera captures him in a steady medium shot, focusing on his upper body and gestures.

![](images/11.jpg)

Example video of the quality tier "Good", from LaVie-base. Prompt is: A hawk perches on a leafless tree branch, facing away from the camera and gazing up at the clear blue sky. The calm scene features a few wispy clouds and barren tree branches. The hawk remains still, with occasional head movements, set against a peaceful, natural backdrop.

![](images/12.jpg)

Example video of the quality tier "Good", from MagicTime. Prompt is: A scene showing the lost bunny, its eyes wide with fear, as it navigates through a dense forest, with Sammy guiding it safely home.

![](images/13.jpg)

Example video of the quality tier "Moderate", from AnimateDiff. Prompt is: 5 boys of age 17 standing outside a school building. Three of them are looking at other students passing by, one is looking at his mobile, and two are talking to each other. Crane up.

![](images/14.jpg)

Example video of the quality tier "Moderate", from Hotshot-XL. Prompt is: A cozy family kitchen with breakfast items on the table. Xiao Ming, wearing traditional home attire, engages in a lively conversation with his parents, emphasizing the warmth of family bonds and traditional values.

MA

Example video of the quality tier "oor / Early", from ModelScope. Prompt is: The Kurdish king wears a crown of gold on his head in 1850. He is imposing, serious, authoritative, loving, tall, and handsome. He walks among the people in Kurdish clothes. Tilt down.

![](images/15.jpg)

Example video of the quality tier "Poor/Early", from Text2Video-Zero. Prompt is: A busy highway with cars and trucks moving in both directions under a clear blue sky. The scene, filmed from a moving vehicle, highlights a white van with 'Martinez returns from Florida' on its side.

# A.4 ANNOTatIoN DETaiLS.

Main Instructions The main instruction required annotators to assign a score for each dimension based on its definition and to provide a short comment describing the issues observed. For instance, under Visual Quality, comments could include "low resolution," "local blur," or "brightness flicker." For Text-to-Video Alignment, annotators were asked to note missing elements from the prompt, while for Physical/Common-Sense Consistency, they were instructed to highlight any violations of physical laws, common sense, or abnormal artifacts.

Detailed Guidelines In addition, we provided detailed annotation guidelines to ensure consistency: (i) if a dimension was rated 5, the comment could be omitted, since in such cases a templatebased rationale could be generated; (ii) if a video was entirely black or unrecognizable, it should be skipped. Dimension-specific clarifications were also given:

•Visual Quality: Videos scoring 5 should look almost perfect, comparable to real footage; while videos scoring 1 corresponds to severe flaws, where the subject, object, or motion is hardly identifiable, or strong distortion/disconnection is present.   
Text-to-Video Alignment: For prompts with multiple actions (e.g., "Open the refrigerator, put the elephant in, and close the door"), all actions must be checked for faithful realization. While alignment often correlates with visual quality, clear and smooth videos may still fail to match the prompt. Annotators were instructed to focus on whether the prompt content was expressed correctly, ignoring minor extra details unless they severely misled the meaning.   
•Physical/Common-Sense Consistency: Most videos contain at least minor physical issues, but the severity varies. If a prompt itself is unrealistic or absurd, annotators were instructed to disregard this and judge the video independently. Complex reasoning was unnecessary; everyday common sense was considered sufficient for evaluation.

Furthermore, annotators are informed that each batch of 10 videos they see sequentially corresponded to the same prompt but came from different T2V models with diverse quality levels, enabling fairer and more calibrated scoring.

# A.5 PROMPT TEMPLATES fOR ANNOTaTIoN PROCEsSING

Table 9 shows the prompt template in LLM augmented scoring for eliciting detailed thinking from human annotated quality comments. Table 10 shows the prompt template for revising analysis process when the human-annotated score and then adjusted model score are inconsistent with the thinking model's output analysis. Table 11 shows the prompt template for building query in SFT data and running inference.

Table 9: Prompt template in LLM augmented scoring for eliciting detailed thinking from human annotated quality comments.

We are collecting and processing human annotations for the quality evaluation of AI-generated videos.

# Dimension definitions:

(1) Visual Quality:

words written by the annotators are also mostly derived from the above factors.

(2) Text Alignment:

sometimes only indicate the elements that are missing from the video.

(3) Physical/Common-sense Consistency:

observed in the video.

W medium, and 5 means very good.

professional, and comprehensive. $\mathbf { \tilde { \tilde { \tilde { \tilde { \tilde { \tilde { \tilde } } } } } } } \mathbf { D O }$ NOT mention any human comment in your thinking\*\*; you should pretend not to

# Output format:

Your response must follow the format below strictly:   
{   
orevisualquality score" (this field is only allowed to be a number between 1 and 5, inclusive, , "scoret2v" "quality score" (this field is only allowed to be a number between 1 and 5, inclusive), score_phy" "quality score" (this field is only allowed to be a number between 1 and 5, inclusive), }   
DO NOT include any text before or after the json block.

# Here is the Input:

Text prompt used to generate the video: \$prompt   
Comment for "visual quality": \$comment_visual   
Cont r xt--delt" helement vents ot press o ligeheido \$ot

Table 10: Prompt template for revising analysis process when the human-annotated score and then adjusted model score are inconsistent with the thinking model's output analysis..

<table><tr><td>I  Text Alignment, and (3) Physical/Common-sense Consistency.</td></tr><tr><td>I  ground truth scores. The scale of score is [1, 2, 3, 4, 5].</td></tr><tr><td>**Important Notes:**</td></tr><tr><td>(  o he aly al  </td></tr><tr><td>for better evaluation.     e needed so that the content reasonably reflects the provided scores.</td></tr><tr><td>video, since the final output is expected to be based on the video as a whole.</td></tr><tr><td>specific, you may extend your output accordingly.</td></tr><tr><td>Output format:</td></tr><tr><td>Your response must follow the format below strictly:</td></tr><tr><td>{ &quot;new_thinking&quot;: &quot;modified analysis&quot; (this field is only allowed to be string), }</td></tr><tr><td>DO NOT include any text before or after the dictionary block.</td></tr><tr><td></td></tr><tr><td>Here is the input:</td></tr><tr><td>multi-dimensional analysis: $thinking</td></tr><tr><td>ground truth score of Dim-1 &quot;Visual Quality&quot;:$v_score</td></tr><tr><td>ground-truth scoreof Dim-2 &quot;Text-to-Video Alignment&quot;:$t_score</td></tr></table>

Table 11: Prompt template for building query in SFT data and running inference.

<table><tr><td>consistency&#x27;.</td></tr><tr><td>Below is the definition of each dimension:</td></tr><tr><td>(1) visual quality:</td></tr><tr><td> </td></tr><tr><td>watching experience&#x27; The keywords writen by the annotators are also mostly derived from the above factors.</td></tr><tr><td>(2) text alignment:</td></tr><tr><td>T the keywords written by annotators sometimes only indicate the elements that are missing from the video.</td></tr><tr><td>(3) physical/common-sense consistency: Tys he</td></tr><tr><td> specific abnormalities or inconsistencies they observed in the video.</td></tr><tr><td></td></tr><tr><td>Here we provide an AI video generated by text-to-video models and its text prompt:</td></tr><tr><td>$t2v_prompt.</td></tr><tr><td> be in the range of 1 - 5.</td></tr></table>

# B Evaluation SuITe

# B.1 Dimension Matching and Modification In Out-of-Domain Benchmarks

Since different benchmarks define varying dimensions and scoring scales, we align them with the three evaluation dimensions of ViDEOScoRE2 (visual quality, text alignment, and physical consistency) and, where necessary, rescale their ground-truth scores. Below we summarize the mapping rules for each benchmark.

VideoGenReward Bench. This is a pairwise preference benchmark containing 4,691 videos, forming 25,234 video pairs. It evaluates three dimensions—visual quality (VQ), text alignment (TA), and motion quality (MQ)—and also provides an Overall preference label indicating which video is better overall. Among these, VQ and TA correspond closely to VIDEOScoRE2 's first two dimensions (despite slight definitional differences), so these two dimensions are used for this benchmark. For the Overall preference, we use the mean of all available dimension scores from ViDEoScoRE2 or the baseline method (if the baseline only has one quality score output, then that score is used directly).

T2VQA-DB. Originally a human-annotated video quality dataset with 10,000 videos, each labeled with a single quality score in the range [1,100]. We sample 2,000 videos and construct 1,822 pairs by comparing human-annotated scores. Since the dataset provides only one dimension (the final score), we predict preference by averaging all dimension scores from ViDEOScORE2 or the baseline method (if the baseline only has one quality score output, then that score is used directly).

MJ-Bench-Video. This benchmark contains 2,170 videos and adopts a point-score format with five dimensions: fineness, alignment, consistency & coherence, safety, and bias & fairness. We select the first three, which correspond to VIDEoScoRE2 's three evaluation dimensions. For baselines with only one final score, we "broadcast" this score across multiple dimensions. The benchmark uses a $\{ 0 , 1 , 2 \}$ scale, whereas VIDEOScoRE2 and other baselines output (or are normalized to) integer scores in [1,5]. Thus, we apply the following mapping, where $x$ denotes the original score of each dimension, $v , t , p$ denote the rescaled score of for "visual quality", "text alignment" and "physical consistency", respectively:

$$
v = { \{ \begin{array} { l l } { 0 } & { { \mathrm { i f ~ } } x \in \{ 1 , 2 \} , } \\ { 1 } & { { \mathrm { i f ~ } } x \in \{ 3 , 4 \} , \quad t = { \{ \begin{array} { l l } { 0 } & { { \mathrm { i f ~ } } x = 1 , } \\ { 1 } & { { \mathrm { i f ~ } } x \in \{ 2 , 3 \} , \quad p = { \{ \begin{array} { l l } { 0 } & { { \mathrm { i f ~ } } x = 1 , } \\ { 1 } & { { \mathrm { i f ~ } } x \in \{ 2 , 3 \} , } \\ { 2 } & { { \mathrm { i f ~ } } x \in \{ 4 , 5 \} , } \end{array}  } } \end{array}  } } \end{array} } p = { \{ \begin{array} { l l } { 0 } & { { \mathrm { i f ~ } } x = 1 , } \\ { 1 } & { { \mathrm { i f ~ } } x \in \{ 2 , 3 \} , } \\ { 2 } & { { \mathrm { i f ~ } } x \in \{ 4 , 5 \} . } \end{array}  }
$$

The benchmark also provides an Overall score, for which we again take the mean of all available dimension scores (or the single dimension if only one is provided), rescaled into $\{ 0 , 1 , 2 \}$ using the same rule.

VideoPhy2-test. This benchmark contains 3,396 videos with two dimensions, SA: semantic adherence and PC: physical consistency. These map perfectly to VIDEOScORE2 's second and third dimensions. For baselines lacking one of the dimensions (e.g., VideoReward, which provides VQ, TA, MQ but no physical consistency), we skip the missing dimension. The scoring scale is $\{ 1 , 2 , 3 , 4 , 5 \}$ , so no rescaling is required.

S different baselie models adopt varyig evaluation dimensions and scorig scales, we apply dimension matching and score rescaling to make them compatible with VIDEoScORE-BENCH-V2 and ViDEOScoRE2. Our goal is to ensure that all baselines output scores on the three dimensions—visual quality (v), text alignment (t), and physical consistency (p)—within a unified range of integers 1-5. A summary of the mapping rules is provided in Table 12.

Baseline Dimension Matching. With $v , t$ , and $p$ to denote the score of visual quality, text alignment, physical/common-sense consistency, respectively, we consider three cases:

Broadcast. Some baselines only output a single final score. In this case, we broadcast the same score to our three dimensions $v , t$ , and $p$ .   
Good Match. Some baselines already report dimensions that closely match ours, so we directly use their outputs without modification.   
•Customized. For baselines with different or partially overlapping dimensions, we design customized mappings. VideoReward: outputs Visual Quality, Text Alignment, and Motion Quality. We use the outputs of first two dimensions as $v$ and $t$ , and skip Motion Quality. AIGVE-MACS: outputs multiple fine-grained dimensions. We average {technical quality, element quality, action quality $\}$ as $v$ , average {element presence, action presence} as $t$ , and use physics as $p$ : VideoPhy2-Auto-Eval: outputs Semantic Adherence (SA) and Physical Consistency (PC). We use SA as $t$ and PC as $p$ , while skipping $v$ .

Baseline Score Rescaling. To make results comparable, we rescale all baseline outputs into a unified integer range of 15. A summary of the mapping rules is provided in Table 12.

• Linear Scaling or No Scaling. For baselines with well-defined score ranges (e.g., [0,1], [0,100]), we apply linear normalization followed by rounding to the nearest integer in $\{ 1 , 2 , 3 , 4 , 5 \}$ . Ordinal categories using Gaussian-distribution quantile thresholds. For baselines without fixed score bounds, we adopt an ordinal mapping based on Gaussian-distribution quantile thresholds. Specifically, raw scores are assumed to approximately follow a Gaussian distribution and are divided into five categories using the $20 \%$ , $40 \%$ , $60 \%$ , and $80 \%$ quantiles of the standard normal distribution. If the raw scores typically fall within [-2.0, 2.0] and we assume a Gaussian Distribution $N ( 0 , 1 )$ , thus apply the following mapping:

$$
\mathrm { s c o r e } = \left\{ \begin{array} { l l } { 1 } & { \mathrm { i f } \ z < \Phi ^ { - 1 } ( 0 . 2 ) , } \\ { 2 } & { \mathrm { i f } \ \Phi ^ { - 1 } ( 0 . 2 ) \le z < \Phi ^ { - 1 } ( 0 . 4 ) , } \\ { 3 } & { \mathrm { i f } \ \Phi ^ { - 1 } ( 0 . 4 ) \le z < \Phi ^ { - 1 } ( 0 . 6 ) , } \\ { 4 } & { \mathrm { i f } \ \Phi ^ { - 1 } ( 0 . 6 ) \le z < \Phi ^ { - 1 } ( 0 . 8 ) , } \\ { 5 } & { \mathrm { o t h e r w i s e , } } \end{array} \right.
$$

where $z$ is the raw model score and $\Phi ^ { - 1 }$ denotes the inverse CDF of the standard Gaussian.

ImageReward and VisionReward: most scores are in [-2.0, 2.0], assume $N ( 0 , 1 )$ and follow the mapping above.   
VideoReward: most scores are in [-3.0, 3.0], so we assume a Gaussian Distribution $N ( 0 , 1 . 5 )$ , and $z$ is replaced by $z / 1 . 5$ in the rules above to firstly normalize the raw score before converting it to integers.

Table 12: Rescale output scores and map dimensions of baselines models to align with our VIdEoScorE2 and ViDEoScorE-BEncH-v2.   

<table><tr><td>Model</td><td>Dimension Mapping</td><td>Original Scale</td><td>Score Rescaling Method</td></tr><tr><td colspan="4">Reward/Scoring Models for Image (averaged on sampled frames)</td></tr><tr><td>ImageReward</td><td>Broadcast</td><td>most in [-2.0,2.0]</td><td>Ordinal categories using Gaussian-distribution quantile thresholds.</td></tr><tr><td>DeQA-Score</td><td>Broadcast</td><td>[0.0, 5.0]</td><td>Linearly amplify and round</td></tr><tr><td>Q-Insight</td><td>Good Match</td><td>[1.0, 5.0]</td><td>Linearly amplify and round</td></tr><tr><td colspan="4">Reward/Scoring Models for Video</td></tr><tr><td>VideoReward</td><td>Customized</td><td>most in [-4.0,4.0]</td><td>Ordinal categories using Gaussian-distribution quantile thresholds.</td></tr><tr><td>UnifiedReward</td><td>Good Match</td><td>{1,2,3,4,5}</td><td>No rescaling</td></tr><tr><td>VisionReward</td><td>Broadcast</td><td>most in [-1.0,1.0]</td><td>Ordinal categories using Gaussian-distribution quantile thresholds.</td></tr><tr><td>Q-Align</td><td>Broadcast</td><td>[0.0, 1.0]</td><td>Linearly amplify and round</td></tr><tr><td>AIGVE-MACS</td><td>Customized</td><td>{1,2,3,4,5}</td><td>No rescaling</td></tr><tr><td>VideoPhy2</td><td>Customized</td><td>{1,2,3,4,5}</td><td>No rescaling</td></tr><tr><td>Dover</td><td>Broadcast</td><td>[0.0, 1.0]</td><td>Linearly amplify and round</td></tr></table>

# C FuLl Evaluation Results

C.1 FuLL ResultS on ViDEoGen-REward-BEncH

VideoGen-Reward-Bench is a video preferenc over three dimensions: visual quality, text alignment, and motion quality. The task is to compare a pair of videos and judge which one is better along these axes. Among them, the first two dimensions are broadly aligned with ours, while the benchmark also provides an additional measure of overall preference.

For the preference benchmarks, we report results under two settings. The w/ ties version includes all test entries, where in some cases the two compared videos (including the ground-truth reference) are judged as equally preferred. The w/o ties version is a subset obtained by removing those entries with equal preference labels. The ful evaluation results of preference prediction accuracy are shown in Table 13.

Table 13: Full evaluation results on VideoGen-Reward-Bench. Bold denotes the best model and the underlined denotes the second best.   

<table><tr><td rowspan="2">VideoGen-Reward-Bench</td><td>Visual Quality</td><td></td><td>Text Alignment</td><td></td><td>Overall</td></tr><tr><td>w ties</td><td>w/o ties</td><td>w ties w/o ties</td><td>w ties</td><td>w/o ties</td></tr><tr><td colspan="6">Reward/Scoring Models for Image (averaged on sampled frames)</td></tr><tr><td>ImageReward</td><td>31.64</td><td>51.40</td><td>44.00</td><td>60.72 47.14</td><td>58.61</td></tr><tr><td>DeQA-Score</td><td>41.07</td><td>69.55</td><td>36.22 53.23</td><td>53.88</td><td>67.91</td></tr><tr><td>Q-Insight</td><td>30.68</td><td>66.34</td><td>42.11 59.47</td><td>54.05</td><td>66.34</td></tr><tr><td colspan="6">Reward/Scoring Models for Video</td></tr><tr><td>VideoScore-v1.1</td><td>47.41</td><td>30.84</td><td>26.09</td><td>30.85 16.79</td><td>40.19</td></tr><tr><td>VideoReward</td><td>53.21</td><td>75.58</td><td>52.75</td><td>72.18 59.69</td><td>73.66</td></tr><tr><td>UnifiedReward</td><td>41.27</td><td>39.42</td><td>40.11</td><td>36.58 53.31</td><td>58.83</td></tr><tr><td>VisionReward</td><td>35.89</td><td>59.03</td><td>44.86</td><td>61.15 54.31</td><td>67.58</td></tr><tr><td>Q-Align</td><td>32.01</td><td>52.98</td><td>35.77</td><td>51.06 42.05</td><td>52.52</td></tr><tr><td>AIGVE-MACS</td><td>38.05</td><td>30.80</td><td>30.76</td><td>11.66 37.09</td><td>37.08</td></tr><tr><td>VideoPhy2</td><td>-</td><td>-</td><td>37.04</td><td>22.14 30.75</td><td>26.41</td></tr><tr><td>Dover</td><td>39.34</td><td>68.87</td><td>38.01</td><td>55.65 54.27</td><td>68.58</td></tr><tr><td colspan="6">Ours</td></tr><tr><td>VIDEOSCORE2 (SFT only) VIdeoScore2 (RL w/o SFT)</td><td>37.74 34.67</td><td>63.17</td><td>43.07</td><td>61.35</td><td>50.79 63.80</td></tr><tr><td></td><td></td><td>65.87</td><td>48.70</td><td>65.92 54.53</td><td>65.59</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>VideoScore2 (SFT + RL)</td><td>37.44</td><td>63.08</td><td>42.87</td><td>60.61 51.53</td><td>63.72</td></tr></table>

To maximize compatibility with the evaluation dimensions of ViDEOScORE2, we selected three aspects from MJ-Bench-Video that are most semantically aligned: Fineness, Alignment, and Coherence & Consistency. These aspects correspond respectively to the three dimensions in VIDEOScoRE2: visual quality, text alignment, and physical/commonsense consistency.

The full evaluation results of the three aspects and the overall scores are shown in Table 14, with prediction accuracy between model outputs and ground truths adopted as metrics.

Table 14: Full evaluation results on MJ-Bench-Video. Bold denotes the best model and the underlined denotes the second best.   

<table><tr><td rowspan="2">MJ-Bench-Video</td><td colspan="4">Accuracy</td></tr><tr><td>Fineness</td><td>Alignment</td><td>Coherence &amp; Consistency</td><td>Overall</td></tr><tr><td colspan="5">Reward/Scoring Models for Image (averaged on sampled frames)</td></tr><tr><td>ImageReward</td><td>47.05</td><td>28.07</td><td>29.03</td><td>37.51</td></tr><tr><td>DeQA-Score</td><td>18.57</td><td>51.20</td><td>52.40</td><td>44.19</td></tr><tr><td>Q-Insight</td><td>12.72</td><td>42.86</td><td>28.07</td><td>52.58</td></tr><tr><td colspan="5">Reward/Scoring Models for Video</td></tr><tr><td>VideoScore-v1.1</td><td>13.69</td><td>64.19</td><td>79.22</td><td>71.57</td></tr><tr><td>VideoReward</td><td>79.36</td><td>38.99</td><td>-</td><td>51.75</td></tr><tr><td>UnifiedReward</td><td>43.50</td><td>21.98</td><td>18.16</td><td>23.18</td></tr><tr><td>VisionReward</td><td>36.31</td><td>55.99</td><td>67.51</td><td>56.91</td></tr><tr><td>Q-Align</td><td>14.77</td><td>31.74</td><td>26.41</td><td>21.97</td></tr><tr><td>AIGVE-MACS</td><td>20.18</td><td>26.27</td><td>21.39</td><td>31.00</td></tr><tr><td>VideoPhy2-Auto-Eval</td><td>-</td><td>38.97</td><td>7.89</td><td>24.00</td></tr><tr><td>Dover</td><td>29.26</td><td>45.67</td><td>48.02</td><td>43.69</td></tr><tr><td colspan="5">Ours</td></tr><tr><td>VIDEOSCORE2 (SFT only)</td><td>33.95</td><td>46.20</td><td>57.80</td><td>66.88</td></tr><tr><td>VIDeOScorE2 (RL w/o SFT)</td><td>64.68</td><td>32.79</td><td>57.27</td><td>56.43</td></tr><tr><td>VideoScore2 (SFT + RL)</td><td>22.50</td><td>48.58</td><td>66.79</td><td>65.77</td></tr></table>

Video-Phy2-Test is a human-annotated test set with two dimensions: semantic adherence and physical consistency (abbreviated as semantic and physical in our tables). These two dimensions correspond directly to the latter two evaluation dimensions in our framework.

The full evaluation results of the two dimensions are shown in Table 15, with prediction accuracy and PLCC between model outputs and ground truths adopted as metrics.

Table 15: Full evaluation results on Video-Phy2-test. Bold denotes the best model and the underlined denotes the second best.   

<table><tr><td>Video-Phy2-test</td><td colspan="3">Accuracy PLCC</td></tr><tr><td></td><td>Semantic Physical</td><td>Avg</td><td>Semantic</td><td>Physical Avg</td></tr><tr><td colspan="5">Reward/Scoring Models for Image (averaged on sampled frames)</td></tr><tr><td>ImageReward</td><td>23.73 19.23</td><td>21.48</td><td>15.28</td><td>3.07 9.18</td></tr><tr><td>DeQA-Score</td><td>28.74 28.96</td><td>28.85</td><td>3.55 2.14</td><td>2.85</td></tr><tr><td>Q-Insight</td><td>29.21 32.59</td><td>30.90</td><td>22.45 4.98</td><td>13.72</td></tr><tr><td colspan="5">Reward/Scoring Models for Video</td></tr><tr><td>VideoScore-v1.1</td><td>29.81 26.08</td><td>27.95</td><td>11.61</td><td>13.09 12.35</td></tr><tr><td>VideoReward</td><td>31.33 -</td><td>31.33</td><td>34.54 -</td><td>34.54</td></tr><tr><td>UnifiedReward</td><td>17.64 26.39</td><td>22.02</td><td>34.57 22.78</td><td>28.68</td></tr><tr><td>VisionReward</td><td>31.95 13.20</td><td>22.58</td><td>28.11 13.67</td><td>20.89</td></tr><tr><td>Q-Align</td><td>18.43 28.00</td><td>23.22</td><td>5.52 2.70</td><td>4.11</td></tr><tr><td>AIGVE-MACS</td><td>12.23 21.63</td><td>16.93</td><td>8.09 11.90</td><td>10.00</td></tr><tr><td>VideoPhy2-Auto-Eval</td><td>37.96 37.31</td><td>37.64</td><td>38.64 29.84</td><td>34.24</td></tr><tr><td>Dover</td><td>26.56 29.86</td><td>28.21</td><td>3.85 1.15</td><td>2.50</td></tr><tr><td colspan="5">Ours</td></tr><tr><td>VIDEOSCORE2 (SFT only)</td><td>32.24 27.80</td><td>30.02</td><td>27.22</td><td>13.85</td><td>20.54</td></tr><tr><td>VIDEOSCORE2 (RL only)</td><td>31.71 23.66</td><td>27.69</td><td>39.07</td><td>16.90</td><td>27.99</td></tr><tr><td>VIdeOSCoRe2 (SFT + RL)</td><td>37.48</td><td>29.67 33.58</td><td>41.08</td><td>17.57</td><td>29.33</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

# C.4 FULL RESULTS OF BEST-OF-N SAMpLINg oN VBENCH

Table 16: Quality evaluatioin of eight T2V models on V-Bench with BoN sampling by our VIDEOScoRE2, compared with random ones. We can see consistent improvement.   

<table><tr><td rowspan="3">Best-of-N</td><td colspan="10">Dimensions in VBench</td></tr><tr><td colspan="2">Average</td><td colspan="2">Subject</td><td colspan="2">Background</td><td colspan="2">Aesthetic</td><td colspan="2">Imaging</td><td colspan="2">Motion</td></tr><tr><td>Random</td><td>BoN</td><td>Random</td><td>BoN</td><td>Random</td><td>BoN</td><td>Random</td><td>BoN</td><td>Random</td><td>BoN</td><td>Random</td><td>BoN</td></tr><tr><td>Lavie-base</td><td>82.85</td><td>83.07</td><td>95.40</td><td>95.69</td><td>96.89</td><td>97.08</td><td>56.64</td><td>57.15</td><td>67.99</td><td>67.98</td><td>97.34</td><td>97.47</td></tr><tr><td>AnimateDiff</td><td>81.97</td><td>83.15</td><td>91.16</td><td>94.18</td><td>94.30</td><td>95.64</td><td>60.90</td><td>60.28</td><td>69.36</td><td>69.01</td><td>94.14</td><td>96.64</td></tr><tr><td>VideoCrafter1</td><td>80.03</td><td>80.63</td><td>95.35</td><td>95.58</td><td>95.76</td><td>96.05</td><td>46.00</td><td>47.67</td><td>67.03</td><td>67.58</td><td>95.99</td><td>96.26</td></tr><tr><td>ModelScope</td><td>78.75</td><td>79.70</td><td>93.68</td><td>95.07</td><td>95.52</td><td>96.40</td><td>46.23</td><td>47.60</td><td>61.64</td><td>62.32</td><td>96.66</td><td>97.10</td></tr><tr><td>ZeroScope</td><td>76.36</td><td>77.84</td><td>91.32</td><td>93.04</td><td>94.50</td><td>95.37</td><td>45.27</td><td>47.55</td><td>55.25</td><td>56.95</td><td>95.48</td><td>96.30</td></tr><tr><td>LVDM</td><td>75.33</td><td>76.26</td><td>88.79</td><td>89.91</td><td>93.14</td><td>93.81</td><td>41.01</td><td>42.00</td><td>60.94</td><td>62.24</td><td>92.75</td><td>93.35</td></tr></table>

# D EXPErimenT SEtuo ANd ABLation StUdiES

# D.1 SFT EXPERIMENT SETUP

We conduct SFT with sampling fps of 2, a maximum frame resolution of $9 6 0 \times 7 2 0$ , learning rates of 5e-5, and epochs of 2 with one epoch taking about 6 hours on $8 \times \mathsf { A } 8 0 0$ GPUs.

# D.2 ABLATION ON SAMPLING FPS IN SFT TRAINING

During training, videos are sampled at 2 fps, which we find sufficient for evaluation: "visual quality" primarily reflects global perceptual properties, "text alignment" focuses on semantic adherence, and most issues of "physical consistency" or abnormal events typically last longer than half a second, ensuring they can still be captured at this frame rate.

We also conduct an ablation on a 17k subset to study the effect of training sampling fps, comparing 2, 4, and 8 fps settings. As shown in Table 17, increasing the sampling rate does not yield significant performance gains, while it noticeably increases computational cost and training time. Therefore, we adopt 2 fps as the default setting in our main SFT experiments and in all subsequent ablations of other hyper-parameters.

Table 17: Ablation results on a 17k subset of VIDEOSCoRE2 data for different sampling fps in SFT.   

<table><tr><td rowspan="2">Train Sampling fps (17k subset)</td><td colspan="4">Accuracy</td><td colspan="4">Relaxed Accuracy</td><td colspan="4">PLCC</td></tr><tr><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td></tr><tr><td>2fps</td><td>54.67</td><td>39.33</td><td>46.67</td><td>46.89</td><td>94.00</td><td>81.33</td><td>90.00</td><td>88.44</td><td>73.62</td><td>60.24</td><td>54.72</td><td>62.86</td></tr><tr><td>4fps</td><td>48.67</td><td>42.67</td><td>49.33</td><td>46.89</td><td>94.00</td><td>82.00</td><td>92.67</td><td>89.56</td><td>67.87</td><td>61.85</td><td>63.86</td><td>64.53</td></tr><tr><td>8fps</td><td>51.00</td><td>45.33</td><td>48.00</td><td>48.11</td><td>92.00</td><td>85.33</td><td>88.67</td><td>88.67</td><td>64.34</td><td>65.71</td><td>52.05</td><td>60.70</td></tr></table>

We perform ablations on two key hyper-parameters: learning rate 1e-5, 2e-5, 5e-5, 1e-4, 2e-4 and epochs $\{ 1 , 2 , 3 \}$ . The results on VIDEOScORE-BENCH-V2 are summarized in Table 18.

For learning rate, $1 \times 1 0 ^ { - 4 }$ achieves slightly higher accuracy than $5 \times 1 0 ^ { - 5 }$ , but its loss curve is less stable and shows lower values in the second epoch, as shown in Figure 10 and 11, suggesting potential overfitting, which could harm performance on out-of-domain benchmarks. By contrast, 2e-5 exhibits a much higher loss curve in later stages, indicating underfitting. Balancing in-domain accuracy and loss smoothness, we choose 5e-5 as the default learning rate.

For epochs, the 2-epoch setting outperforms both 1 and 3 epochs, and is therefore adopted as the main version. This chosen SFT checkpoint also serves as the base model for subsequent RL coldstart training.

![](images/16.jpg)  
Figure 10: Training loss in ablations of learning rate, 2e-5, 5e-5, and 1e-4 are shown.

![](images/17.jpg)  
Figure 11: Training loss in ablations of training epoch, 1epoch, 2epoch, and 3epoch are shown.

Table 18: Ablation results on ViDEoScoRE-BENCH-v2 for different learning rate and epochs in SFT.   

<table><tr><td rowspan="2">SFT ablations</td><td colspan="4">Accuracy</td><td colspan="4">Relaxed Accuracy</td><td colspan="4">PLCC</td></tr><tr><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual Align</td><td>Phy</td><td>Avg</td></tr><tr><td>Main (LR = 5e-5, 2epoch)</td><td>43.69</td><td>40.88</td><td>34.87</td><td>39.81</td><td>90.38</td><td>86.97</td><td>83.77</td><td>87.04</td><td>56.74</td><td>58.24 44.72</td><td>53.23</td></tr><tr><td>Ablation (LR = 1e-5)</td><td>41.60</td><td>38.20</td><td>31.20</td><td>37.00</td><td>87.80</td><td>81.40</td><td>79.40 82.87</td><td>47.37</td><td>45.80</td><td>35.40</td><td>42.86</td></tr><tr><td>Ablation (LR = 2e-5)</td><td>42.77</td><td>38.55</td><td>34.94</td><td>38.75</td><td>90.76</td><td>85.14</td><td>80.72 85.54</td><td>54.17</td><td>52.77</td><td>40.99</td><td>49.31</td></tr><tr><td>Ablation (LR = 1e-4)</td><td>41.08</td><td>41.48</td><td>37.48</td><td>40.01</td><td>88.58</td><td>87.38</td><td>81.76 85.91</td><td>53.73</td><td>56.94</td><td>42.87</td><td>51.18</td></tr><tr><td>Ablation (LR = 2e-4)</td><td>41.48</td><td>40.48</td><td>37.48</td><td>39.81</td><td>89.38</td><td>87.58</td><td>83.37</td><td>86.78</td><td>51.93 56.15</td><td>45.53</td><td>51.20</td></tr><tr><td>Ablation (1epoch)</td><td>42.29</td><td>40.28</td><td>30.26</td><td>37.61</td><td>90.78</td><td>87.98</td><td>79.16</td><td>85.97</td><td>50.42 56.30</td><td>32.92</td><td>46.55</td></tr><tr><td>Ablation (3epoch)</td><td>45.29</td><td>37.28</td><td>38.88</td><td>40.48</td><td>92.39</td><td>87.38</td><td>85.77</td><td>88.51</td><td>58.34 56.71</td><td>49.60</td><td>54.88</td></tr></table>

# D.4 ABLATION ON INFERENCE SETTINGS

We also conduct an ablation on inference sampling rates, testing 2 fps, 4 fps, and 8 fps on VIDEoScoRE-BENCH-v2. Results in Table 19 show that 2 fps achieves the best performance, which aligns with our expectation: two frames per second are sufficient to capture most quality issues for evaluation, while higher frame rates introduce redundant information and potential noise that may interfere with the model's judgment.

Table 19: Ablation results on VIDEOScORE-BENCH-v2 for different inference configurations.   

<table><tr><td rowspan="2">Inference Sampling fps</td><td colspan="4">Accuracy</td><td colspan="4">Relaxed Accuracy</td><td colspan="4">PLCC</td></tr><tr><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td></tr><tr><td>2fps</td><td>50.10</td><td>43.88</td><td>39.08</td><td>44.35</td><td>92.99</td><td>91.38</td><td>87.98</td><td>90.78</td><td>60.13</td><td>62.60</td><td>52.73</td><td>60.37</td></tr><tr><td>4fps</td><td>46.80</td><td>44.20</td><td>38.28</td><td>43.09</td><td>90.00</td><td>87.60</td><td>84.20</td><td>87.27</td><td>60.13</td><td>57.53</td><td>43.55</td><td>53.74</td></tr><tr><td>8fps</td><td>41.67</td><td>40.77</td><td>37.61</td><td>40.02</td><td>85.81</td><td>88.96</td><td>83.78</td><td>86.18</td><td>56.28</td><td>58.27</td><td>41.86</td><td>52.14</td></tr></table>

# D.5 ABLATION ON RL TRAINING STEPS

We evaluated multiple intermediate checkpoints during RL training. Considering three evaluation metrics jointly, performance peaked around 300 steps. Beyond this point, scores on ViDEoSCORE-BeNCH-v2 showed a clear decline., as shown in Table 20. Therefore, for all main experiments, we report results based on the 300-step checkpoint.

Table 20: Ablation on RL training steps. Accuracy and correlation between model answer and human score on VIDEOSCORE-BENCH-v2. Relaxed Accuracy counts cases where the prediction differs from the ground truth by at most one point.   

<table><tr><td rowspan="2">RL steps</td><td colspan="4">Accuracy</td><td colspan="4">Relaxed Accuracy</td><td colspan="4">PLCC</td></tr><tr><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td><td>Visual</td><td>Align</td><td>Phy</td><td>Avg</td></tr><tr><td>200</td><td>50.50</td><td>42.89</td><td>39.28</td><td>44.22</td><td>92.79</td><td>91.59</td><td>87.80</td><td>90.73</td><td>65.14</td><td>62.95</td><td>57.60</td><td>61.90</td></tr><tr><td>300</td><td>50.10</td><td>43.88</td><td>39.08</td><td>44.35</td><td>92.99</td><td>91.38</td><td>87.98</td><td>90.78</td><td>65.78</td><td>62.60</td><td>52.73</td><td>60.37</td></tr><tr><td>400</td><td>46.20</td><td>43.80</td><td>36.00</td><td>42.00</td><td>92.80</td><td>90.20</td><td>85.40</td><td>89.47</td><td>64.57</td><td>58.87</td><td>44.61</td><td>61.72</td></tr><tr><td>500</td><td>47.60</td><td>45.80</td><td>40.00</td><td>44.47</td><td>90.20</td><td>91.40</td><td>87.80</td><td>89.80</td><td>61.57</td><td>60.59</td><td>52.10</td><td>58.09</td></tr><tr><td>600</td><td>50.60</td><td>43.40</td><td>41.40</td><td>45.13</td><td>91.40</td><td>89.90</td><td>87.20</td><td>89.50</td><td>62.89</td><td>56.49</td><td>51.62</td><td>57.00</td></tr><tr><td>700</td><td>48.00</td><td>45.20</td><td>38.00</td><td>43.73</td><td>90.80</td><td>88.20</td><td>87.60</td><td>88.87</td><td>64.28</td><td>57.07</td><td>49.43</td><td>56.93</td></tr><tr><td>833</td><td>45.00</td><td>45.60</td><td>37.80</td><td>42.80</td><td>91.40</td><td>89.60</td><td>85.60</td><td>88.87</td><td>64.68</td><td>59.19</td><td>46.04</td><td>56.64</td></tr></table>

# E Case StuDIES

![](images/18.jpg)

t2v-prompt: A woman in Indian attire greeting in Indian style. The camera zooms out, and the doors shut widely in front of camera.

![](images/19.jpg)  
Figure 12: Case study of VIDEoScoRE2 evaluation (1)

![](images/20.jpg)

t2v-prompt: A farmer in the field planting corn with a hoe, and the corn quickly matures. The farmer wipes off sweat and smiles.

![](images/21.jpg)  
Figure 13: Case study of VIDEoScoRE2 evaluation (2)

t2v-prompt: A young blond man sitting on a bench, holdng a fishing rod, with the fishing line out. Wide-angle.

VideoScore2: hinkLetmeanalyze this ide

\*\*Visual Quality\*\*:..The resolution is very high and maintains crisp detail across scenes.., Colors are well-balanced.….wide-angle framing effectively captures the landscape..., Overall visual quality is excellent (5/5)

![](images/22.jpg)  
Figure 14: Case study of VIDEoScoRE2 evaluation (3)

\*\*Text Alignment\*\*: ….Holding a fishing rod  present.., Fishing line out present and clearly visible.., alignment is essentially perfect (5/5)

\*\*Physical Consistency\*\*: The man's posture and grip look natural for fishing.., with lighting and shadows consistent with outdoor conditions. (5/5) </think>

\*\*Overall assess\*\*: 5 5 5

# F The Use Of Large Language Models

Large language models (LLMs), including GPT-5, Gemini-2.5-Pro were used in the preparation of this paper. Their role was limited to supporting writing by suggesting phrasing alternatives, correcting grammar, and improving readability. All technical content, experimental design, analysis, and conclusions were created and verified by the authors.