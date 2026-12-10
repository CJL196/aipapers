# 视觉代理记忆：通过在线索引、分层记忆和代理检索实现在线长视频理解

李逸龙 $^{1}$ 尼尔·努曼 $^{1}$ 安东尼·斯蒂德 $^{1}$ $^{1}$ 伦敦大学学院 yiliu.li@outlook, a.steed@ucl.ac.uk

## 摘要

长视频理解不仅需要大上下文窗口，还需要一种记忆机制来决定保留哪些视觉证据、在长时间跨度内保持其可搜索性，并使后续推理基于可恢复的观察结果而非仅依赖压缩的潜在状态。我们提出了视觉代理式记忆（VAM），这是一种无需训练的框架，包含三个组件：在线索引支持在流式约束下选择性保留证据；分层记忆通过并行表示组织保留的证据，将时间上下文与空间观察对齐；代理式检索在生成有据可依的答案之前，对候选证据进行搜索、检查和验证。在 OVO-Bench 上，VAM 实现了所有已报告基线中最高的 RT+BT 平均值（68.41），优于直接使用相同基础多模态大语言模型（Gemini 3 Flash，67.46）的方法。在 MM-Lifelong train@month 数据集的月度划分中（51 天内共 105.6 小时视频），VAM 达到了 17.11% 的成绩，仅次于使用 GPT-5 的 ReMA（17.62%）。这些结果表明，长时序视频理解受益于将视觉记忆视为显式的、可检查的和可查询的基础结构。代码可在 https://github.com/yiliu-li/Visual-Agentic-Memory 获取。

## 1 引言

长视频理解面临的一个核心挑战在于，尽管高带宽视频采集现已具备可行性，但如何将无界数据流转化为稳定、可查询且可验证的记忆基底仍具困难。现代多模态系统能够处理海量的视觉上下文，但在维持对事件发生过程、地点及场景随时间演变的可用记录方面仍存在不足 Grauman 等 [2022]，Yang 等 [2025b]，Chen 等 [2026a]，Du 等 [2024]。若无法可靠地保留、定位和回溯早期观测结果，系统便无法对未来进行推理或对过去做出解释 Ha 和 Schmidhuber [2018]，Zhu 等 [2024]，Team 等 [2026]，Hafner 等 [2023]，Agarwal 等 [2025]。现实中的关键问题在于，在真实世界约束条件下，如何确保跨越数小时、数天甚至数月的档案库依然保持可搜索性、可审计性，并能为下游推理任务提供效用 Lin 等 [2026]，Niu 等 [2025]，Song 等 [2024]，Wu 等 [2024]，Zhou 等 [2025]。

现有范式仅解决了该问题的一部分。直接长上下文模型在持续时间增长时仍易受注意力稀释的影响 Zou 等 [2024]，Xue 等 [2025]。紧凑记忆方案提高了可处理性，但一旦丢弃了细粒度证据，其可恢复性往往会减弱。这导致了可恢复性崩溃，即压缩后的记忆保留了语义主旨，却丢弃了后续验证所需的视觉证据 Xie 等 [2026]，Song 等 [2025]，Ma 等 [2025]。递归式智能体方法在中间推理无法与保留的观察结果进行核对时，也可能积累记忆漂移 Chen 等 [2026a]。在线微调的设计往往过度压缩或仅维持浅层的近期记忆 Liu 等 [2026]，Wang 等 [2025]，而远程微调的设计则往往依赖离线预处理或更新成本高昂的记忆结构 Rege 等 [2026]，Wang 等 [2024b]。

![](images/1.jpg)  

Figure 1: VAM turns continuous video streams into searchable long-horizon memory. Unlike prior offline methods that operate on finite clips and suffer from memory explosion, VAM supports online indexing and agentic retrieval over effectively unbounded video through adaptive temporal-visual compression, hierarchical memory, and parallel temporal-spatial representations.

Wen 等人 [2026]。这些困难促使我们将该问题统一地视为索引、存储和检索的编排，而不仅仅是延长上下文长度。

强大的预训练多模态模型提供了广泛的语义先验，但仅凭自身无法解决证据保留、时间消歧、溯源追踪或长跨度检索等问题 Alayrac et al. [2022], Li et al. [2023], Bai et al. [2025], Qwen Team, Alibaba [2026]。因此，我们将长视频理解构建为围绕三个耦合需求展开的框架：在线索引（Online Indexing）在流式约束下跨时间和空间维度保留视觉证据 Xie et al. [2026], Zeng et al. [2025]；分层记忆（Hierarchical Memory）使时间线上下文与可恢复的原始观测结果保持一致，而非仅依赖于压缩摘要 Song et al. [2024], Rege et al. [2026]；代理检索（Agentic Retrieval）在该记忆库上执行任务相关的搜索和视觉检查 Yuan et al. [2025], Pan et al. [2025], Fan et al. [2024], Wang et al. [2024b]。这一框架还将“检索优先”的代理系统与递归方法（如 ReMA）区分开来，在后者的方法中，迭代推理的作用大于显式的证据检索 Chen et al. [2026a]。

为应对上述约束，我们提出了视觉代理记忆（Visual Agentic Memory, VAM），这是一种免训练框架，能够将原始视频流转化为可搜索的长时记忆，同时保留原始帧作为一等公民证据。在 MM-Lifelong 评估中，该设计可扩展至长达数月的视频流（51天）。VAM 随帧到来增量更新记忆，避免了昂贵的全局预处理步骤，如光流计算 Xie et al. [2026], Wen et al. [2026]。它通过并行时空表示将保留的时刻组织为事件。每个事件维护一个用于时间线推理的时间表示，以及一个包含保留的原始帧和嵌入向量的空间表示，供后续检查。同一多模态大语言模型（MLLM）家族从时间边界内的证据中生成事件摘要，捕捉每个事件中的显著活动、实体和时间线索。在查询时，该模型家族还充当检索代理。它执行多轮搜索和视觉检查，直到能够基于有据可依的证据并引用特定区间 Pan et al. [2025], Ye et al. [2025] 来回答问题。我们的贡献如下：(1) 我们将在线长视频理解建模为可恢复证据的视觉记忆问题，将焦点从更长的上下文窗口转移到可搜索和可检查的记忆。(2) 我们提出了 VAM，一种免训练的检索优先框架，能够从流式视频中增量构建记忆，并将连续索引与查询时的推理解耦。(3) 我们引入了一种分层并行时空表示，使事件级摘要与保留的原始帧对齐，支持高效的时间线搜索和直接的视觉验证。(4) 我们证明了 VAM 提升了在线和长时视频理解能力，在 OVO-Bench 上实现了最高的 RT+BT 平均值，并在 MM-Lifelong train@month（一个月规模的基准测试，105.6小时，51天）上取得了具有竞争力的准确率，同时仅存储了原始视频流的极小部分。

## 2 相关工作

在线长视频理解必须在流式输入下持续更新记忆，并确保其在长期范围内可检索。随着视频时长从分钟级延长至月级，证据变得稀疏，重复事件更难消歧，且检索错误会引发更严重的传播问题 Wu et al. [2024], Zhou et al. [2025], Song et al. [2025]。

![](images/2.jpg)  

Figure 2: Three macro-paradigms in online long video understanding: direct generative inference, compressed memory modelling, and agentic reasoning. VAM occupies a retrieval-first design point combining online indexing with explicit agentic retrieval over unbounded streams.

## 2.1 方法

基于日益强大的视频原生多模态大语言模型 Maaz 等 [2024]、Wang 等 [2024c]、Google Developers [2025]、Google [2025]、Bai 等 [2025]、Qwen Team, Alibaba [2026]，当前系统可分为三大宏观范式（图 2）。 **直接生成式推理**。系统从上下文视觉词元中解码答案 Lin 等 [2024]、Maaz 等 [2024]、Chen 等 [2024b]。此类方法通常配合固定速率采样或有界上下文提示使用，随着视频时长增加，上下文趋于饱和，且仍易受注意力稀释效应的影响 Zou 等 [2024]。尽管 ViSpeak Fu 等 [2025b] 和 StreamAgent Yang 等 [2025a] 等流式优化方案增强了实时交互或任务预判能力，但未能构建持久的证据保留架构。 **压缩记忆建模**。这些方法保留紧凑的记忆表征，而非所有可恢复的证据。代表性实例包括采用稀疏保留与摘要机制的 MovieChat(+) Song 等 [2024, 2025]、具有渐进压缩层级的 StreamForest Zeng 等 [2025]、具备连续时间整合能力的 Infinity-Video Santos 等 [2025]、利用 Otsu 派生自适应阈值进行时空冗余去除的 FluxMem Xie 等 [2026]，以及支持在线记忆压缩的 StreamMind Ding 等 [2025]、Liu 等 [2026]。此类方法以牺牲证据保真度为代价换取有界的存储开销。一旦细粒度细节被丢弃，后续推理便无法回溯原始观测结果，从而削弱了引用保真度与事后审查能力。

智能体推理。这些系统通过迭代式工具使用，将规划、搜索、检查与递归细化交织在一起 Rege 等 [2026]、Wang 等 [2024b]、Yuan 等 [2025]、Wen 等 [2026]、Chen 等 [2026a]、Arnab 等 [2025]、Zhang 等 [2025b]、Yeo 等 [2026]、Chen 等 [2026b]、Wang 等 [2024d]。它们在主要底层数据结构方面存在显著差异。示例包括：基于图结构的语义记忆（EGAgent Rege 等 [2026]）、多智能体协作（LVAgent Chen 等 [2025]）、经过训练的“带视频思考”策略（VideoExplorer Yuan 等 [2025]）、以事件为中心的层级记忆（EventMemAgent Wen 等 [2026]）、对动态构建的层级记忆进行自适应推理（VideoARM Zhang 等 [2025b]）、结合情景、语义和视觉表示的多模态记忆（WorldMM Yeo 等 [2026]）、面向智能体系统的长期多模态记忆（TeleMem Chen 等 [2026b]）、基于大语言模型对压缩文本描述进行的推理（LifelongMemory Wang 等 [2024d]），以及递归信念更新（ReMA、时序思维链 Chen 等 [2026a]、Arnab 等 [2025]）。工具使用并不意味着保留证据。大多数智能体并未将原始 RGB 观测数据作为一等公民的可查询底层结构进行组织，随着可搜索池的扩大，这使其面临全局定位崩溃的风险 Chen 等 [2026a]。递归变体还对早期假设错误敏感，这些错误被继承而非通过直接查找得到纠正。本研究采用的“检索优先”设计要点明确保留了原始帧与事件摘要，从而实现直接的视觉验证，而非仅依赖压缩或文本表示。

## 2.2 基准

长视频基准测试可分为在线基准（时间戳条件、顺序输入）和长时距基准（在扩展上下文上进行检索与推理）。相较于 MovieQA 和 TVQA Tapaswi et al. [2016]、Lei et al. [2018] 等早期短片基准，近期的研究覆盖范围包括 StreamingBench、LongVideoBench、MLVU、EgoLifeQA、Video-MME、OVO-Bench 以及 MM-Lifelong Lin et al. [2026]、Wu et al. [2024]、Zhou et al. [2025]、Yang et al. [2025b]、Fu et al. [2025a]、Niu et al. [2025]、Chen et al. [2026a]。我们采用 OVO-Bench Niu et al. [2025] 进行严格的在线评估，并选用 MM-Lifelong train@month Chen et al. [2026a] 用于长时距设置。后者涵盖长达 105.6 小时、跨度为 51 天的内容，人类模型差距超过 70 个百分点，明确揭示了端到端多模态大语言模型（MLLMs）的工作记忆瓶颈以及代理基线方法中的全局定位崩溃问题。

## 3 方法论

VAM 框架将连续视频流转化为可检索的记忆轨迹，以支持检索、检查和引用。其目标是在保持长时序搜索可行性的同时，保留可恢复的视觉证据。为此，连续的内存构建与查询时的推理过程解耦，使得索引操作能够随着视频流的演进同步进行。

## 3.1 系统架构

该框架由三个耦合组件构成：在线索引（第3.2节）、分层记忆基底（第3.3节）以及查询时的智能体检索（第3.4节）。这些组件通过异步编排机制（第3.5节）进行协同。在线索引对输入帧进行过滤，并将具有显著视觉变化的过渡保留为“时刻”（moments），时刻是存储原始观测数据和嵌入表示的帧级单元。相邻的时刻被聚合成携带事件摘要和时间元数据的“事件”（events）。事件摘要支持粗粒度检索，而空间证据仍可供直接检查。在查询阶段，多模态大语言模型（MLLM）充当检索智能体。它迭代地查阅两条路径，并基于可恢复的视觉区间综合生成答案。由于同一模型族在索引阶段负责撰写事件摘要，因此摘要生成与直接检查构成了共享 MLLM 接口的两种角色。

![](images/3.jpg)  

Figure 3: System architecture. Three coupled layers (Online Indexing, Hierarchical Memory, and Agentic Retrieval) feed a parallel temporal/spatial memory. At query time the agent retrieves from both representations and inspects raw frames before answering. The dashed link shows feedback driving additional retrieval.

## 3.2 在线索引

在线索引通过三个连续函数将密集的原始流转换为更稀疏但保留证据的记忆痕迹。第一个函数过滤掉不太可能支持后续推理的观察结果；第二个函数对保留的帧进行编码以用于检索；第三个函数提交记忆边界，在压缩准静态间隔的同时保留状态转换。给定具有相对时间戳 $t_i$ 和绝对时间戳 $T_i$ 的序列 $F = \{F_{1}, \ldots, F_{N}\}$，生成的帧级条目为时刻（moments），每个时刻存储一个保留的帧及其嵌入表示和时间戳。连续的时刻随后被定义为事件。

## 3.2.1 阶段一：帧过滤

过滤阶段会在执行任何高成本的神经网络处理之前，剔除视觉上不可靠或新颖性不足的观测数据。模糊检测（拉普拉斯方差）：清晰度定义为拉普拉斯算子的方差：

$$
\operatorname{Sharpness} (I _ {t}) = \operatorname{Var} (\nabla^ {2} I _ {t, \text { gray }})\tag{1}
$$

模糊图像会导致方差降低。如果 $\text{Sharpness}(I_{t}) < \tau_{blur}$，则丢弃该帧。冗余过滤：即使图像质量可接受，许多数据流仍由视觉上几乎相同的帧主导。系统在密集嵌入之前执行基于视觉相似性的预嵌入冗余抑制，以便尽早丢弃重复内容。只有通过这两道关卡的帧才会被保留（见图 4，默认参数见附录 B）。

![](images/4.jpg)  

Figure 4: Frame filtering. Top: raw stream. Middle: frames rejected for blur ( $<\tau_{blur}$ ) or redundancy. Bottom: retained keyframes proceeding to embedding.

## 3.2.2 阶段二：嵌入提取

对于每个保留的帧，系统使用预训练的多模态嵌入模型（Radford 等 [2021]；Bain 等 [2021]）提取稠密嵌入 $e_{t} \in R^{d}$。具体的实例化是一种实验性选择。该嵌入模型作为面向检索的表示层，支持边界敏感的变更检测、帧级检索以及查询-证据对齐。多模态大语言模型（MLLM）则专门用于事件摘要、视觉检查和答案合成。

## 3.2.3 阶段三：记忆更新与边界保持时刻提交

该系统通过比较每个传入的嵌入与当前参考值，来判断新帧是否提供了真正的新信息：

$$
d _ {c} (\mathbf {e} _ {t}, \mathbf {e} _ {r e f}) = 1 - \frac {\mathbf {e} _ {t} \cdot \mathbf {e} _ {r e f}}{\| \mathbf {e} _ {t} \| \| \mathbf {e} _ {r e f} \|}\tag{2}
$$

固定阈值具有脆弱性，因为嵌入的变异性依赖于场景动态、相机运动和环境稳定性。因此，VAM 维护一个滑动距离历史 $H_{d}$，并基于近期统计信息推导自适应的去重门控机制。当样本量充足时，对 $H_{d}$ 应用 Otsu 分割法 Otsu [1979]；否则，使用配置的基于相似性的默认值。该方法在方法论上接近 FluxMem Xie et al. [2026]，后者将 Otsu 阈值应用于时间邻域中的词元减少和空间域的合并，而非用于保留证据的索引：

$$
\tau_ {d e d u p} \approx \text { AdaptiveThreshold } (\mathcal {H} _ {d}).\tag{3}
$$

当 $d_{c} \leq \tau_{dedup}$ 时，帧被缓冲作为冗余上下文。当 $d_{c} > \tau_{dedup}$ 时，缓冲的端点被提交为一个时刻（moment），新帧成为参考 [Rege et al., 2026; Yuan et al., 2025]。图 5 说明了这一更新规则。相同的基于 Otsu 的变更分析定义了事件边界：扫描连续时刻之间的距离以寻找高于宽松阈值的局部峰值，并通过持续时间上限防止出现无限长的事件。

![](images/5.jpg)  

Figure 5: Adaptive deduplication. When $d_{c}$ exceeds the adaptive $\tau_{dedup}$ , buffered moments are committed and the reference is reset. The same distance spikes drive event formation.

在运行时，每一帧依次经历（1）编码为 $e_{t}$ ，（2）与参考帧计算相似度 $d_{c}$ ，（3）与去重阈值 $\tau_{dedup}$ 进行比较，以及（4）缓冲或提交。该过程严格遵循在线模式，无法访问未来帧 [Rege et al. 2026; Yuan et al. 2025]。

## 3.3 分层记忆

仅靠嵌入表示不足以在长时间跨度上进行情景检索。在不同条件下，精确的帧匹配和抽象的事件回忆均会失效 Song et al. [2024], Rege et al. [2026], Yuan et al. [2025], Wen et al. [2026]。层次化记忆将瞬间组织为事件，使得空间和时序表示通过共享锚点保持同步。年龄感知存储：保留的项目按年龄 $\Delta t$ 分布于近期、中期和远期层级。压缩强度和最小间隔随年龄增加而增大：近期窗口保留密集的全帧载荷，较旧的片段被整合为紧凑的事件级线索，且仍具备可检索性 Rege et al. [2026], Yuan et al. [2025]。事件构建：边界来自应用于瞬间距离序列的相同 Otsu 派生统计量，并设有最大事件持续时间限制。令 $m_{j}$ 表示第 $j$ 个瞬间，两个边界之间的连续瞬间构成一个事件：

$$
E _ {i} = \{m _ {s _ {i}}, \dots , m _ {e _ {i}} \}\tag{4}
$$

多模态大语言模型（MLLM）从相同的具有时间边界的证据生成事件摘要（在可用时，裁剪出覆盖该事件间隔的视频片段；否则，使用带有元数据的代表性保留帧）：

$$
C _ {i} = \operatorname{MLLM} (E _ {i})\tag{5}
$$

每个事件维护（i）保留的矩，（ii）嵌入 $e_{t}$ ，（iii）摘要 $C_{i}$ ，以及（iv）元数据 $(t,T)$ 。空间表示由矩和嵌入构成。时间表示由事件摘要和时间感知检索线索组成。两条路径共享元数据，因此检索过程可以从事件级时间假设无缝过渡到帧级空间证据，而无需对齐损失。更广泛的摘要文档在查询时通过聚合事件摘要生成，而非替换它们。

## 3.4 智能体检索

智能体检索是一个有界的多轮循环。在第 $k$ 轮中，多模态大语言模型接收查询 $Q$ 和历史记录 $C_{k-1}$，并选择一个动作：

$$
a _ {k} \in \{\text { search,   inspect,   summarize,   answer } \}.
$$

该循环遵循观察–假设–检验范式 Rege 等 [2026]，Yuan 等 [2025]。该范式将推理限制在可解释的原语上，从而保持了可审计性并稳定了长视界搜索。意图解析。每一轮都将查询转换为操作规范。对于复杂请求，多模态大语言模型（MLLM）将用户意图分解为具有明确时间约束、目标实体、算子选择和源优先级排序的可执行子查询。

混合时空检索。搜索在混合检索步骤中咨询两条路径。令 $q_{k}$ 表示第 k 轮检索嵌入，$D_{TEMP} = \{d_{i}\}$ 为事件摘要（或物化摘要文档）集合，其嵌入为 $v_{d_{i}}$。时间检索通过余弦相似度对摘要进行评分，$S_{TEMP}(d_{i}) = \cos(\mathbf{q}_{k}, \math仅翻译自然语言文字。

$$
O _ {k} = \operatorname{Inspector} (\mathcal {X} _ {k} ^ {v i s}, \mathcal {X} _ {k} ^ {t e m p}, Q)\tag{6}
$$

其中 $X_{k}^{vis}$ 和 $X_{k}^{temp}$ 为第 $k$ 轮选定的候选项。检查（Inspection）用于消除歧义、裁决检索信号间的冲突，并作为防止生成无依据答案的主要保障。摘要综合（Summarise）将局部事件摘要与帧整合为可复用的摘要文档，并持久化存储于记忆模块中。随后进行答案合成与终止判定。终止是一种显式的规划器动作。当上下文中包含充分证据、剩余轮次预算趋于不足或连续多轮未能带来结果改善时，系统发出答案。答案需关联一个最佳参考索引（best\_ref），通常为一个指向最具证明力候选项的指针 $(turn\_idx, result\_idx)$；该指针基于已存储的各轮上下文进行解析，以确保响应与具体的证据实例保持关联。若最佳参考索引缺失或无效，控制器将回退至得分最高的检索候选项。若进展停滞或达到最大轮次预算 $K$，则强制终止。输出内容包括：答案文本、证据充分性说明、主要支持候选项、完整的多轮交互轨迹以及总搜索耗时。

## 3.5 异步编排

在线索引与智能体检索是在共享内存上解耦但协同的过程。索引在后台运行，负责过滤视频帧并写入时刻与事件。智能体检索按需实例化，仅通过受限的检索算子（Lin et al. [2026]）与内存交互。明确的资源约束（如轮次预算、候选集大小和检查批次限制）确保了检索成本的可预测性，同时使引用证据扎根于已索引的内存条目中。一个实际后果是，长时程检索通常需要将多个候选区间或帧集合传递给多模态大语言模型（MLLM）进行直接检查。这使得评估成本远高于仅检索或单次解码的设置。正如许多近期的长视频研究一样，其经验范围进一步受到推理预算和重复多图像 MLLM 调用服务访问的限制。因此，本研究采用针对性而非穷举的评估设计，重点关注对在线响应能力、回溯性证据恢复及 grounded 答案生成最具信息量的代表性基准子集。

## 4 评估

VAM 从两个方向进行评估：在严格流式约束下的在线性能（OVO-Bench）以及跨越较长时间跨度的长期性能（MM-Lifelong 中按月计量的部分）。在所有结果中，VAM 使用 Gemini Embedding 2 进行记忆索引与检索，以 Gemini 3 Flash 作为查询时的多模态大语言模型（MLLM），并采用初始 0.5 fps 的采样率。随后，保留的记忆通过自适应方式形成，而非以固定帧率存储。

## 4.1 OVO-Bench 结果

OVO-Bench Niu等人[2025]包含644个视频和3100个查询，时长从几分钟到约半小时不等。该基准测试了时间戳条件操作，其中每个响应仅基于查询时刻之前可用的观测结果进行 grounding（定位/锚定）。它将在线性能分解为实时视觉感知（RT）、回溯追踪（BT）和前向主动响应（Fwd）。对于视频记忆模型（VAM）而言，RT 和 BT 是最具信息量的组成部分，因为它们分别测试在线索引是否保留了可用的记忆基底，以及智能体检索能否在其中定位早期的证据。

<table><tr><td rowspan="2">Model</td><td colspan="7">Real-Time Visual Perception</td><td colspan="4">Backward Tracing</td><td colspan="4">Forward Active Responding</td><td rowspan="2">RT+BT Avg.</td><td rowspan="2">Overall</td></tr><tr><td>OCR</td><td>ACR</td><td>ATR</td><td>STU</td><td>FPD</td><td>OJR</td><td>Avg.</td><td>EPM</td><td>ASI</td><td>HLD</td><td>Avg.</td><td>REC</td><td>SSR</td><td>CRR</td><td>Avg.</td></tr><tr><td>Human Agents</td><td>93.96</td><td>92.57</td><td>94.83</td><td>92.70</td><td>91.09</td><td>94.02</td><td>93.20</td><td>92.59</td><td>93.02</td><td>91.37</td><td>92.33</td><td>95.48</td><td>89.67</td><td>93.56</td><td>92.90</td><td>92.77</td><td>92.81</td></tr><tr><td colspan="18">Proprietary MLLMs</td></tr><tr><td>Gemini 3 Flash Google [2025]</td><td>86.58</td><td>68.81</td><td>79.31</td><td>58.99</td><td>70.30</td><td>70.65</td><td>72.44</td><td>58.92</td><td>76.35</td><td>52.15</td><td>62.47</td><td>35.53</td><td>74.24</td><td>61.67</td><td>57.15</td><td>67.46</td><td>64.02</td></tr><tr><td>GPT-4o OpenAI [2024]</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>27.58</td><td>73.21</td><td>59.40</td><td>53.40</td><td>62.61</td><td>59.54</td></tr><tr><td colspan="18">Open-Source Offline MLLMs</td></tr><tr><td>Qwen2-VL-72B Wang et al. [2024a]</td><td>65.77</td><td>60.55</td><td>69.83</td><td>51.69</td><td>69.31</td><td>54.35</td><td>61.92</td><td>52.53</td><td>60.81</td><td>57.53</td><td>56.96</td><td>38.83</td><td>64.07</td><td>45.00</td><td>49.30</td><td>59.44</td><td>56.06</td></tr><tr><td>LLaVA-Video-7B Zhang et al. [2025c]</td><td>69.13</td><td>58.72</td><td>68.83</td><td>49.44</td><td>74.26</td><td>59.78</td><td>63.36</td><td>56.23</td><td>57.43</td><td>7.53</td><td>40.40</td><td>34.10</td><td>69.95</td><td>60.42</td><td>54.82</td><td>51.88</td><td>52.86</td></tr><tr><td>LLaVA-OneVision-7B Li et al. [2025]</td><td>66.44</td><td>57.80</td><td>73.28</td><td>53.37</td><td>71.29</td><td>61.96</td><td>64.02</td><td>54.21</td><td>55.41</td><td>21.51</td><td>43.71</td><td>25.64</td><td>67.09</td><td>58.75</td><td>50.49</td><td>53.86</td><td>52.74</td></tr><tr><td>Qwen2-VL-7B Wang et al. [2024a]</td><td>60.40</td><td>50.46</td><td>56.03</td><td>47.19</td><td>66.34</td><td>55.43</td><td>55.97</td><td>47.81</td><td>35.48</td><td>56.08</td><td>46.46</td><td>31.66</td><td>65.82</td><td>48.75</td><td>48.74</td><td>51.22</td><td>50.39</td></tr><tr><td>InternVL-V2-8B Chen et al. [2024c]</td><td>67.11</td><td>60.55</td><td>63.79</td><td>46.07</td><td>68.32</td><td>56.52</td><td>60.39</td><td>48.15</td><td>57.43</td><td>24.73</td><td>43.44</td><td>26.50</td><td>59.14</td><td>54.14</td><td>46.59</td><td>51.92</td><td>50.14</td></tr><tr><td>LongVU-7B Shen et al. [2025]</td><td>53.69</td><td>53.21</td><td>62.93</td><td>47.75</td><td>68.32</td><td>59.78</td><td>57.61</td><td>40.74</td><td>59.46</td><td>4.84</td><td>35.01</td><td>12.18</td><td>69.48</td><td>60.83</td><td>47.50</td><td>46.31</td><td>46.71</td></tr><tr><td>Qwen3-VL-8B Bai et al. [2025]</td><td>75.17</td><td>58.72</td><td>72.41</td><td>57.30</td><td>70.30</td><td>59.24</td><td>65.52</td><td>56.57</td><td>69.59</td><td>12.37</td><td>46.18</td><td>47.13</td><td>67.57</td><td>52.50</td><td>55.73</td><td>55.85</td><td>55.81</td></tr><tr><td colspan="18">Open-Source Online MLLMs/Agents</td></tr><tr><td>Flash-VStream-7B Zhang et al. [2025a]</td><td>24.16</td><td>29.36</td><td>28.45</td><td>33.71</td><td>25.74</td><td>28.80</td><td>28.37</td><td>39.06</td><td>37.16</td><td>5.91</td><td>27.38</td><td>8.02</td><td>67.25</td><td>60.00</td><td>45.09</td><td>27.88</td><td>33.61</td></tr><tr><td>VideoLLM-online-8B Chen et al. [2024a]</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td></td><td></td><td></td><td></td><td>19.26</td><td></td></tr><tr><td>Dispider Qian et al. [2025]</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>18.05</td><td>37.36</td><td>48.75</td><td>34.72</td><td>45.31</td><td>41.78</td></tr><tr><td>Streamo-7B (2fps*) Xia et al. [2026]</td><td>77.18</td><td>66.06</td><td>76.72</td><td>45.51</td><td>66.34</td><td>72.83</td><td>67.44</td><td>55.56</td><td>58.11</td><td>33.87</td><td>49.18</td><td>30.84</td><td>57.55</td><td>82.50</td><td>56.96</td><td>58.31</td><td>57.86</td></tr><tr><td>ViSpeak-7B Fu et al. [2025b]</td><td>75.17</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.28</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>33.81</td><td>68.52</td><td>60.42</td><td>54.25</td><td>61.90</td><td>59.35</td></tr><tr><td>FluxMem Xie et al. [2026]</td><td>81.20</td><td>59.60</td><td>70.70</td><td>53.40</td><td>75.20</td><td>63.00</td><td>67.18</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ThinkStream-3B Liu et al. [2026]</td><td>85.23</td><td>64.22</td><td>69.82</td><td>49.43</td><td>69.31</td><td>64.13</td><td>67.02</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.29</td><td></td><td></td><td></td><td></td><td>59.66</td><td></td></tr><tr><td>StreamForest-7B Zeng et al. [2025]</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.01</td><td>32.81</td><td>70.59</td><td>57.08</td><td>53.49</td><td>56.61</td><td>55.57</td></tr><tr><td>StreamAgent Yang et al. [2025a]</td><td>71.20</td><td>53.20</td><td>63.60</td><td>53.90</td><td>67.30</td><td>58.70</td><td>61.32</td><td>54.80</td><td>58.10</td><td>25.80</td><td>46.23</td><td>35.90</td><td>48.40</td><td>52.00</td><td>45.43</td><td>53.78</td><td>50.99</td></tr><tr><td>EventMemAgent Wen et al. [2026]</td><td>75.84</td><td>69.72</td><td>73.28</td><td>55.62</td><td>67.33</td><td>67.93</td><td>68.29</td><td>59.60</td><td>70.95</td><td>43.55</td><td>58.03</td><td>33.67</td><td>72.02</td><td>62.08</td><td>55.92</td><td>63.16</td><td>60.75</td></tr><tr><td colspan="18">Ours</td></tr><tr><td>VAM (Ours)</td><td>85.23</td><td>76.15</td><td>81.90</td><td>82.19</td><td>74.26</td><td>73.91</td><td>78.94</td><td>62.29</td><td>66.22</td><td>45.16</td><td>57.89</td><td>22.78</td><td>58.82</td><td>65.42</td><td>49.01</td><td>68.41</td><td>61.95</td></tr></table>

Table 1: OVO-Bench Niu et al. [2025] results across all three modes. The Gemini 3 Flash baseline is reproduced under the OVO-Bench protocol. “-” marks scores not reported by the source. Best/second-best (excluding human) are bold/underlined.

如表1所示，在所有已报告的基线模型中，VAM在OVO-Bench上取得了最高的RT+BT平均分（68.41），在实时性（Real-Time）指标上以78.94分领先，并在回溯追踪（Backward Tracing）方面保持竞争力（57.89）。其在空间理解（Spatial Understanding）和情景记忆（Episodic Memory）方面表现尤为突出。端到端的Gemini 3 Flash基线模型在未采用记忆架构的情况下，仅使用相同的底层多模态大语言模型（MLLM），得分为67.46。因此，0.95分的差距反映了在线索引、分层记忆和智能体检索机制的贡献，而非模型本身容量的差异。该增益在实时性（RT）的各个子类别中保持一致（ACR +7.34，ATR +2.59，STU +23.20，OJR +3.26），表明这是一种系统性的架构优势，而非单一任务的偶然现象。 与前几种模式不同，“前向主动响应”（Forward Active Responding）具有不同的解释逻辑。它测试系统在部分证据下的校准能力，即系统是否能够克制做出判断的冲动，直到出现决定性的后续证据为止。VAM在此项任务中表现相对较弱，因为其控制器被明确设计为以寻求证据和引用为导向。一旦检索机制呈现出看似充分的观测结果，智能体便倾向于做出承诺，即使数据流尚未揭示出后续的决定性线索。这种“证据优先”的设计虽然有助于回顾性 grounding（定位/锚定），但在前向任务中却可能导致过度急切，这与VAM在主表中占据领先地位但在前向主动响应平均得分上较低的现象相一致。

## 4.2 MM-Lifelong 结果

MM-Lifelong Chen等人[2026a]的月度尺度直播流部分是目前可用的最具挑战性的长视频基准之一。该基准涵盖51天内连续拍摄的105.6小时视频片段。相关证据往往被极大的时间间隔所分离，并被大量干扰内容包围，人类与模型之间的准确率差距超过70个百分点（82.5% vs. ≤17.62%）。我们报告了train@month指标（共266个问题）。遵循基准协议，端到端多模态大语言模型（MLLMs）通过均匀稀疏采样至其最大上下文容量进行评估，而非密集摄入整个终身流。智能体基线在官方默认设置下运行，并根据基准作者报告的ReMA模型对齐调整以确保公平性。Ref@300表示以300秒为分辨率的量化时间定位。时间轴被离散化为5分钟的时间桶，预测的线索区间与该粒度下的标注区间进行评分比对。

VAM 取得了 17.11% 的答案准确率（表 3），为已报告结果中第二高。该成绩低于使用 GPT-5 的 ReMA（17.62%）0.51 个百分点，但显著高于所有列出的端到端多模态大语言模型（MLLM）基线。其 Ref@300 得分为 3.65，表现相对 modest。由于 VAM 以事件摘要粒度检索证据，单次检索到的事件可能跨越较长区间，其边界远超出标注的 300 秒线索窗口。Ref@300 衡量的是区间级交并比（IoU），因此即使答案相关帧位于检索集合内，若检索区间边界较粗，得分也会较低。ReMA 通过递归细化更激进地缩小区间，从而在未必恢复更多有用视觉证据的情况下获得更高的 IoU。人类与模型之间的巨大差距（82.5% vs. 17.11%）表明，跨月尺度的视频理解问题仍未得到充分解决。尽管如此，VAM 的成绩仍是已报告结果中的第二高，证明了保留证据的记忆机制比单纯增加上下文窗口能更有效地缩小这一差距。

<table><tr><td>Setting</td><td># Stored Frames</td><td>Share of Raw Video</td><td>Multiple of VAM</td></tr><tr><td>Raw video frames</td><td>11,406,923</td><td>100.00%</td><td>1658.9× more</td></tr><tr><td>Uniform 1 fps sampling</td><td>380,304</td><td>3.33%</td><td>55.3× more</td></tr><tr><td>Uniform 0.5 fps sampling</td><td>190,152</td><td>1.67%</td><td>27.7× more</td></tr><tr><td>VAM output</td><td>6,876</td><td>0.06%</td><td>1.0×</td></tr></table>

Table 2: Frames kept under different settings on the MM-Lifelong month-scale run. VAM's adaptive output (6,876) is 27.7–55.3× smaller than uniform fixed-rate baselines and 1658.9× smaller than the raw stream.

<table><tr><td>Method</td><td>Acc.</td><td>Ref@300</td><td>Method</td><td>Acc.</td><td>Ref@300</td></tr><tr><td colspan="3">End-to-End MLLMs</td><td colspan="3">Agentic Methods</td></tr><tr><td>GPT-5</td><td>10.15</td><td>1.39</td><td>LongVT-7B</td><td>5.83</td><td>1.71</td></tr><tr><td>Qwen3-VL-235B-A22B</td><td>9.09</td><td>0.39</td><td>ReMA with GPT-5</td><td>17.62</td><td>9.91</td></tr><tr><td>Qwen3-VL-30B-A3B</td><td>8.33</td><td>0.48</td><td>ReMA with Qwen3VL-A22B</td><td>14.23</td><td>6.01</td></tr><tr><td>Video-XL-2-8B</td><td>6.02</td><td>0.00</td><td>Human</td><td>82.5</td><td>31.2</td></tr><tr><td>Eagle-2.5-8B</td><td>3.76</td><td>1.59</td><td colspan="3">Ours</td></tr><tr><td>Nemotron-v2-12B</td><td>7.52</td><td>0.19</td><td>VAM (Ours)</td><td>17.11</td><td>3.65</td></tr></table>

Table 3: MM-Lifelong train@month Chen et al. [2026a] across End-to-End MLLMs (left) and Agentic Methods plus VAM (right). Acc. is answer accuracy. Ref@300 is quantised temporal grounding at 300-second resolution. Best/second-best (excluding human) are bold/underlined.

月度尺度的设置同样量化了 VAM 对视觉流进行缩减的激进程度（表 2）。VAM 仅保留 6,876 张图像，占原始 11,406,923 帧语料库的 0.06%；若采用均匀 1 fps 采样会留下 380,304 帧，而 0.5 fps 则为 190,152 帧。这种缩减并非单纯源于更低的标称采样率，而是得益于边界敏感滤波，它在去除冗余视觉内容的同时，为证据恢复保留了可搜索的基础结构。

## 5 结论

我们提出了视觉代理记忆（Visual Agentic Memory, VAM），这是一种无需训练的框架，它将边界感知的在线索引、具有并行时空表示的分层记忆以及受限的代理检索相结合，能够扩展至长达一个月的视频处理，同时保留原始帧作为一等公民证据。VAM 在 OVO-Bench 上取得了最高的 RT+BT 平均值（68.41，优于直接使用相同底层多模态大语言模型（MLLM）的端到端方法，其得分为 67.46），并在极具挑战性的月度尺度 MM-Lifelong train@month（105.6 小时，51 天）任务上达到了 17.11% 的成绩，仅次于使用 GPT-5 的 ReMA 方法；而在该月度规模运行中，仅存储了 6,876 帧，占原始数据流的 0.06%（见表 2）。局限性详见附录 A，未来工作包括视听扩展、更轻量的检索控制器以及更长周期的部署评估。更广泛的影响：连续不断的长视频流会捕捉敏感的个人信息、未经同意的旁观者、私人空间以及可能揭示健康状况、日常习惯或人际关系的行模式。首先，知情同意仍然难以实现，因为可穿戴设备或环境感知通常会在未经同意的情况下捕捉到旁观者的影像，而具备长期可搜索功能的记忆放大了偶然捕捉带来的影响。其次，数据留存与访问控制至关重要，因为对原始视觉证据进行无限制存储会增加二次滥用、未授权访问或回溯性画像的风险。第三，表征误差仍是一个令人担忧的问题，因为即使摘要、边界或检索到的候选项不完整或具有误导性，索引后的记忆也可能显得具有权威性，这在工作场所监控、个人助理服务或法医审查等场景中可能导致潜在危害。未来的部署应将隐私保护型索引、明确的留存控制、用户可配置的删除机制以及基于知情同意的访问控制视为核心架构要素，而非可选的安全措施。

## References

Niket Agarwal et al. Cosmos world foundation model platform for physical ai, 2025. URL https://arxiv.org/abs/2501.03575.

Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, and Karen Simonyan. Flamingo: a visual language model for few-shot learning. In Advances in Neural Information Processing Systems (NeurIPS), 2022.

Anurag Arnab, Ahmet Iscen, Mathilde Caron, Alireza Fathi, and Cordelia Schmid. Temporal chain of thought: Long-video understanding by thinking in frames, 2025. URL https://arxiv.org/abs/2507.02001.

Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report, 2025. URL https://arxiv.org/abs/2511.21631. Technical report.

Max Bain, Arsha Nagrani, Gül Varol, and Andrew Zisserman. Frozen in time: A joint video and image encoder for end-to-end retrieval. In IEEE International Conference on Computer Vision, 2021.

Boyu Chen, Zhengrong Yue, Siran Chen, Zikang Wang, Yang Liu, Peng Li, and Yali Wang. Lvagent: Long video understanding by multi-round dynamical collaboration of mllm agents. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025.

Guo Chen, Lidong Lu, Yicheng Liu, Liangrui Dong, Lidong Zou, Jixin Lv, Zhenquan Li, Xinyi Mao, Baoqi Pei, Shihao Wang, Zhiqi Li, Karan Sapra, Fuxiao Liu, Yin-Dong Zheng, Yifei Huang, Limin Wang, Zhiding Yu, Andrew Tao, Guilin Liu, and Tong Lu. Towards multimodal lifelong understanding: A dataset and agentic baseline, 2026a. URL https://arxiv.org/abs/2603.05484.

Joya Chen, Zhaoyang Lv, Shiwei Wu, Kevin Qinghong Lin, Chenan Song, Difei Gao, Jia-Wei Liu, Ziteng Gao, Dongxing Mao, and Mike Zheng Shou. Videollm-online: Online video large language model for streaming video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18407–18418, June 2024a.

Liang Chen, Haozhe Zhao, Tianyu Liu, Shuai Bai, Junyang Lin, Chang Zhou, and Baobao Chang. An image is worth 1/2 tokens after layer 2: Plug-and-play inference acceleration for large vision-language models. In European Conference on Computer Vision (ECCV), 2024b.

Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. Internvl2: Better than the best—expanding performance boundaries of open-source multimodal models with the progressive scaling strategy. arXiv preprint arXiv:2404.16821, 2024c. URL https://arxiv.org/abs/2404.16821.

Zhi Chen, Hao Guan, et al. Telemem: Building long-term and multimodal memory for agentic ai, 2026b. URL https://arxiv.org/abs/2601.06037.

Xin Ding, Hao Wu, Yifan Yang, Shiqi Jiang, Qianxi Zhang, Donglin Bai, Zhibo Chen, and Ting Cao. Streammind: Unlocking full frame rate streaming video dialogue through event-gated cognition. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025.

Yifan Du, Kun Zhou, Yuqi Huo, Yifan Li, Wayne Xin Zhao, Haoyu Lu, Zijia Zhao, Bingning Wang, Weipeng Chen, and Ji-Rong Wen. Towards event-oriented long video understanding, 2024. URL https://arxiv.org/abs/2406.14129.

Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In European Conference on Computer Vision (ECCV), pages 75–92, 2024.

Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In CVPR, 2025a.

Shenghao Fu, Qize Yang, Yuan-Ming Li, Yi-Xing Peng, Kun-Yu Lin, Xihan Wei, Jian-Fang Hu, Xiaohua Xie, and Wei-Shi Zheng. Vispeak: Visual instruction feedback in streaming videos, 2025b. URL https://arxiv.org/abs/2503.12769.

Google. Gemini 3: Introducing the latest gemini ai model from google. https://blog.google/products/gemini/gemini-3/, November 2025. Official Google blog post, Accessed: 2026-04-21.

Google Developers. Advancing the frontier of video understanding with gemini 2.5. https://developers.googleblog.com/gemini-2-5-video-understanding/, May 2025. Google Developers Blog, Accessed: 2026-04-21.

Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, Miguel Martin, Tushar Nagarajan, Ilija Radosavovic, Santhosh Kumar Ramakrishnan, Fiona Ryan, Jayant Sharma, Michael Wray, Mengmeng Xu, Eric Zhongcong Xu, Chen Zhao, Siddhant Bansal, Dhruv Batra, Vincent Cartillier, Sean Crane, Tien Do, Morrie Doulaty, Akshay Erapalli, Christoph Feichtenhofer, Adriano Fragomeni, Qichen Fu, Abraham Gebreselasie, Cristina Gonzalez, James Hillis, Xuhua Huang, Yifei Huang, Wenqi Jia, Weslie Khoo, Jachym Kolar, Satwik Kottur, Anurag Kumar, Federico Landini, Chao Li, Yanghao Li, Zhenqiang Li, Karttikeya Mangalam, Raghava Modhugu, Jonathan Munro, Tullie Murrell, Takumi Nishiyasu, Will Price, Paola Ruiz Puentes, Merey Ramazanova, Leda Sari, Kiran Somasundaram, Audrey Southerland, Yusuke Sugano, Ruijie Tao, Minh Vo, Yuchen Wang, Xindi Wu, Takuma Yagi, Ziwei Zhao, Yunyi Zhu, Pablo Arbelaez, David Crandall, Dima Damen, Giovanni Maria Farinella, Christian Fuegen, Bernard Ghanem, Vamsi Krishna Ithapu, C. V. Jawahar, Hanbyul Joo, Kris Kitani, Haizhou Li, Richard Newcombe, Aude Oliva, Hyun Soo Park, James M. Rehg, Yoichi Sato, Jianbo Shi, Mike Zheng Shou, Antonio Torralba, Lorenzo Torresani, Mingfei Yan, and Jitendra Malik. Ego4d: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.

David Ha and Jürgen Schmidhuber. Recurrent world models facilitate policy evolution. In Advances in Neural Information Processing Systems 31, pages 2451–2463. Curran Associates, Inc., 2018. URL https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution. https://worldmodels.github.io.

Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. Mastering diverse domains through world models, 2023. URL https://arxiv.org/abs/2301.04104.

Jie Lei, Licheng Yu, Mohit Bansal, and Tamara Berg. TVQA: Localized, compositional video question answering. In Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun'ichi Tsujii, editors, Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 1369–1379, Brussels, Belgium, October-November 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1167. URL https://aclanthology.org/D18-1167/.

Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer. Transactions on Machine Learning Research, 2025.

Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In Proceedings of the 40th International Conference on Machine Learning (ICML), 2023.

Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-LLaVA: Learning united visual representation by alignment before projection. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen, editors, Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 5971–5984, Miami, Florida, USA, November 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main.342. URL https://aclanthology.org/2024.emnlp-main.342/.

Junming Lin, Zheng Fang, Chi Chen, Haoxuan Cheng, Zihao Wan, Fuwen Luo, Ziyue Wang, Peng Li, Yang Liu, and Maosong Sun. Streamingbench: Assessing the gap for mllms to achieve streaming video understanding. In Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 12147–12151, 2026.

Zikang Liu, Longteng Guo, Handong Li, Ru Zhen, Xingjian He, Ruyi Ji, Xiaoming Ren, Yanhao Zhang, Haonan Lu, and Jing Liu. Thinking in streaming video, 2026. URL https://arxiv.org/abs/2603.12938.

Ziyu Ma, Chenhui Gou, Hengcan Shi, Bin Sun, Shutao Li, Hamid Rezatofighi, and Jianfei Cai. Drvideo: Document retrieval based long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18936–18946, June 2025.

Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Shahbaz Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), pages 12585–12602, 2024.

Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, Pan Zhang, Yuhang Zang, Yuhang Cao, Conghui He, and Jiaqi Wang. Ovo-bench: How far is your video-llms from real-world online video understanding? In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18902–18913, 2025. doi: 10.1109/CVPR52734.2025.01761.

OpenAI. Hello gpt-4o. https://openai.com/index/hello-gpt-4o/, May 2024. Official OpenAI blog post, Accessed: 2026-04-22.

Nobuyuki Otsu. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1):62–66, 1979. doi: 10.1109/TSMC.1979.4310076.

Junwen Pan, Qizhe Zhang, Rui Zhang, Ming Lu, Xin Wan, Yuan Zhang, Chang Liu, and Qi She. Timesearch-r: Adaptive temporal search for long-form video understanding via self-verification reinforcement learning, 2025. URL https://arxiv.org/abs/2511.05489.

Rui Qian, Shuangrui Ding, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Dahua Lin, and Jiaqi Wang. Dispider: Enabling video llms with active real-time interaction via disentangled perception, decision, and reaction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025.

Qwen Team, Alibaba. Qwen3.5: Towards native multimodal agents. https://qwen.ai/blog?id=qwen3.5, February 2026. Official blog post, Accessed: 2026-03-21.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In Proceedings of the 38th International Conference on Machine Learning (ICML), 2021.

Aniket Rege, Arka Sadhu, Yuliang Li, Kejie Li, Ramya Korlakai Vinayak, Yuning Chai, Yong Jae Lee, and Hyo Jin Kim. Agentic very long video understanding, 2026. URL https://arxiv.org/abs/2601.18157.

Saul Santos, Antonio Farinhas, Daniel C. McNamee, and Andre F. T. Martins. Infinity-video: A training-free approach to long video understanding via continuous-time memory consolidation, 2025. URL https://arxiv.org/abs/2501.19098.

Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, Zhuang Liu, Hu Xu, Hyunwoo J. Kim, Bilge Soran, Raghuraman Krishnamoorthi, Mohamed Elhoseiny, and Vikas Chandra. Longvu: Spatiotemporal adaptive compression for long video-language understanding. In Proceedings of the 42nd International Conference on Machine Learning (ICML), volume 267 of Proceedings of Machine Learning Research, pages 54582–54599. PMLR, 2025. URL https://proceedings.mlr.press/v267/shen25j.html.

Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu, Xun Guo, Tian Ye, Yan Lu, Jenq-Neng Hwang, et al. Moviechat: From dense token to sparse memory for long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.

Enxin Song, Wenhao Chai, Tian Ye, Jenq-Neng Hwang, Xi Li, and Gaoang Wang. Moviechat+: Question-aware sparse memory for long video question answering. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), pages 374–389, 2025. doi: 10.1109/TPAMI.2025.3604614.

Makarand Tapaswi, Yukun Zhu, Rainer Stiefelhagen, Antonio Torralba, Raquel Urtasun, and Sanja Fidler. Movieqa: Understanding stories in movies through question-answering. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.

DataFlow Team, Bohan Zeng, Daili Hua, Kaixin Zhu, Yifan Dai, Bozhou Li, Yuran Wang, Chengzhuo Tong, Yifan Yang, Mingkun Chang, et al. Openworldlib: A unified codebase and definition of advanced world models, 2026. URL https://arxiv.org/abs/2604.04707.

Haibo Wang, Bo Feng, Zhengfeng Lai, Mingze Xu, Shiyu Li, Weifeng Ge, Afshin Dehghan, Meng Cao, and Ping Huang. Streambridge: Turning your offline video large language model into a proactive streaming assistant. In Advances in Neural Information Processing Systems (NeurIPS), 2025.

Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024a. URL https://arxiv.org/abs/2409.12191.

Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large language model as agent. In European Conference on Computer Vision (ECCV), 2024b.

Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Chenting Wang, Guo Chen, Baoqi Pei, Ziang Yan, Rongkun Zheng, Jilan Xu, Zun Wang, Yansong Shi, Tianxiang Jiang, Songze Li, Hongjie Zhang, Yifei Huang, Yu Qiao, Yali Wang, and Limin Wang. Internvideo2: Scaling foundation models for multimodal video understanding. In Computer Vision – ECCV 2024, pages 396–416, 2024c. doi: 10.1007/978-3-031-73013-9\_23. URL https://doi.org/10.1007/978-3-031-73013-9\_23.

Ying Wang, Yanlai Yang, and Mengye Ren. Lifelongmemory: Leveraging llms for answering queries in long-form egocentric videos, 2024d. URL https://arxiv.org/abs/2312.05269.

Siwei Wen, Zhangcheng Wang, Xingjian Zhang, Lei Huang, and Wenjun Wu. Eventmemagent: Hierarchical event-centric memory for online video understanding with adaptive tool use, 2026. URL https://arxiv.org/abs/2602.15329.

Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: a benchmark for long-context interleaved video-language understanding. In Proceedings of the 38th International Conference on Neural Information Processing Systems, NIPS '24, Red Hook, NY, USA, 2024. Curran Associates Inc. ISBN 9798331314385.

Jiaer Xia, Peixian Chen, Mengdan Zhang, Xing Sun, and Kaiyang Zhou. Streaming video instruction tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026.

Yiweng Xie, Bo He, Junke Wang, Xiangyu Zheng, Ziyi Ye, and Zuxuan Wu. Fluxmem: Adaptive hierarchical memory for streaming video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026.

Fuzhao Xue, Yukang Chen, Dacheng Li, Qinghao Hu, Ligeng Zhu, Xiuyu Li, Yunhao Fang, Haotian Tang, Shang Yang, Zhijian Liu, Ethan He, Hongxu Yin, Pavlo Molchanov, Jan Kautz, Lijuan Fan, Yuke Zhu, Yao Lu, and Song Han. Longvila: Scaling long-context visual language models for long videos. In International Conference on Learning Representations (ICLR), 2025.

Haolin Yang, Feilong Tang, Lingxiao Zhao, Xiang An, Ming Hu, Huifa Li, Xinlin Zhuang, Yifan Lu, Xiaofeng Zhang, Abdalla Swikir, Junjun He, Zongyuan Ge, and Imran Razzak. Streamagent: Towards anticipatory agents for streaming video understanding, 2025a. URL https://arxiv.org/abs/2508.01875.

Jingkang Yang, Shuai Liu, Hongming Guo, Yuhao Dong, Xiamengwei Zhang, Sicheng Zhang, Pengyun Wang, Zitang Zhou, Binzhu Xie, Ziyue Wang, Bei Ouyang, Zhengyu Lin, Marco Cominelli, Zhongang Cai, Yuanhan Zhang, Peiyuan Zhang, Fangzhou Hong, Joerg Widmer, Francesco Gringoli, Lei Yang, Bo Li, and Ziwei Liu. Ego life: Towards egocentric life assistant. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025b.

Jinhui Ye, Zihan Wang, Haosen Sun, Keshigeyan Chandrasegaran, Zane Durante, Cristobal Eyzaguirre, Yonatan Bisk, Juan Carlos Niebles, Ehsan Adeli, Li Fei-Fei, Jiajun Wu, and Manling Li. T\*: Re-thinking temporal search for long-form video understanding, 2025. URL https://arxiv.org/abs/2504.02259.

Woongyeong Yeo et al. Worldmm: Dynamic multimodal memory agent for long video reasoning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026.

Huaying Yuan, Zheng Liu, Junjie Zhou, Hongjin Qian, Yan Shu, Nicu Sebe, Ji-Rong Wen, and Zhicheng Dou. Videoexplorer: Think with videos for agentic long-video understanding, 2025. URL https://arxiv.org/abs/2506.10821.

Xiangyu Zeng, Kefan Qiu, Qingyu Zhang, Xinhao Li, Jing Wang, Jiaxin Li, Ziang Yan, Kun Tian, Meng Tian, Xinhai Zhao, Yi Wang, and Limin Wang. Streamforest: Efficient online video understanding with persistent event memory, 2025. URL https://arxiv.org/abs/2509.24871.

Haoji Zhang, Yiqin Wang, Yansong Tang, Yong Liu, Jiashi Feng, and Xiaojie Jin. Flash-vstream: Efficient real-time understanding for long video streams. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025a.

Xiaoyi Zhang, Zhaoyang Jia, Zongyu Guo, Jiahao Li, Bin Li, Houqiang Li, and Yan Lu. Videoarm: Agentic reasoning over hierarchical memory for long-form video understanding, 2025b. URL https://arxiv.org/abs/2512.12360.

Yuanhan Zhang, Jinming Wu, Wei Li, Bo Li, Zejun Ma, Ziwei Liu, and Chunyuan Li. Llava-video: Video instruction tuning with synthetic data. Transactions on Machine Learning Research, 2025c.

Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. Mlvu: Benchmarking multi-task long video understanding. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 13691–13701, 2025. doi: 10.1109/CVPR52734.2025.01278.

Zheng Zhu, Xiaofeng Wang, Wangbo Zhao, Chen Min, Bohan Li, Nianchen Deng, Min Dou, Yuqi Wang, Botian Shi, Kai Wang, Chi Zhang, Yang You, Zhaoxiang Zhang, Zhaoxiang Zhang, Dawei Zhao, Liang Xiao, Jian Zhao, Jiwen Lu, and Guan Huang. Is sora a world simulator? a comprehensive survey on general world models and beyond, 2024. URL https://arxiv.org/abs/2405.03520.

Heqing Zou, Tianze Luo, Guiyang Xie, Victor Zhang, Fengmao Lv, Guangcong Wang, Junyang Chen, Zhuochen Wang, Hansheng Zhang, and Huaijian Zhang. From seconds to hours: Reviewing multimodal large language models on comprehensive long video understanding, 2024. URL https://arxiv.org/abs/2409.18938.

## A Limitations

Modality asymmetry. VAM is designed primarily as a visual memory system. It explicitly retains uncompressed visual frames, but it does not yet preserve original audio at the same granularity or maintain an equally rich substrate for speech, ambient sound, or other non-visual cues. Many real-world queries depend on such evidence, including speaker identity, verbal commitments, and alarms. The current framework may still localise these situations visually, but it cannot yet provide full multimodal verification.

Long-term scaling. Hierarchical organisation improves tractability, but the search space becomes increasingly crowded as archives grow from hours to months and potentially to year-long deployments. Coarse temporal localisation may remain feasible, while fine-grained disambiguation becomes harder. Storing more evidence improves recoverability, but it also increases the burden on ranking and verification at query time. Answer quality also depends on earlier indexing decisions. A missed boundary or unretained subtle state change cannot be recovered downstream.

Operational cost. The pipeline includes continuous indexing, embedding, hierarchical storage, and iterative retrieval and inspection. This introduces substantial inference latency and serving cost compared with simpler end-to-end or compressed alternatives, especially in long-horizon settings where each query may require broad search and repeated visual inspection. The reported results establish feasibility, but they do not yet resolve the engineering requirements of persistent, low-cost, year-scale multimodal memory.

## B Implementation Defaults

## B.1 Model Access and Serving Setup

The reported experiments access Gemini 3 Flash and Gemini Embedding 2 through OpenRouter and Google Cloud APIs rather than self-hosted inference servers. Reproduction therefore depends on comparable model access and serving configuration, together with the implementation defaults described below. Open-source alternatives such as the Qwen family can also be used as drop-in model substitutions at implementation level, but they are not part of the experiments reported in this paper.

## B.2 Online Indexing Parameters

Our implementation performs online indexing through an FFmpeg-based extraction stage, followed by lightweight heuristic filtering and embedding-level memory updates. In practice, the pipeline first removes obviously uninformative frames using blur and low-change gates. It then applies semantic comparison in the embedding space. Table 4 summarises the configuration defaults that initialise this process.

Two implementation details are especially important for interpreting Table 4. First, the image-level gates are deliberately ordered as a cheap front-end cascade, so blur and low-change rejection reduce load before multimodal embedding is invoked. Second, the semantic deduplication and event segmentation stages are not governed solely by fixed thresholds. In practice, both are implemented as adaptive procedures over recent embedding-distance histories. The configured values shown above act as fallback thresholds when insufficient statistics are available or when adaptive estimation fails. This distinction matters because the practical system is designed to remain online and boundary-sensitive rather than to operate as a purely static thresholding pipeline.

## B.3 Hierarchical Memory Defaults

Our implementation uses a three-tier hierarchical memory policy that trades spatial fidelity against temporal coverage as observations age. More recent frames are retained densely and without additional recompression, whereas older frames are thinned more aggressively and stored under stronger image compression. The default retention schedule is summarised in Table 5.

The retention policy contains several implementation-level safeguards that are relevant to reproducibility. The earliest and latest available frames are always preserved. Event-linked frames in the long-term tier are also retained explicitly rather than being subjected to ordinary bucket-based thinning. Compression is applied only after the keep set has been determined, so the retention schedule and the image-compression schedule remain logically separate. This design preserves a minimal set of temporally anchored evidence while still keeping long-horizon storage growth manageable.

Table 4: Default online indexing parameters in our implementation.

<table><tr><td>Parameter</td><td>Default</td><td>Role in the pipeline</td></tr><tr><td>Base sampling rate</td><td>0.5 FPS</td><td>Initial extraction rate before filtering.</td></tr><tr><td>Maximum extracted frames</td><td>None</td><td>No global hard cap by default. Extraction is governed by the filtering stages.</td></tr><tr><td> $\tau_{blur}$ </td><td>20.0</td><td>Minimum Laplacian variance for sharpness filtering.</td></tr><tr><td> $\tau_{diff}$ </td><td>20.0</td><td>Mean absolute grayscale difference threshold for static-frame rejection.</td></tr><tr><td> $\tau_{ssim}$ </td><td>0.92</td><td>Structural redundancy threshold. Frames above this similarity are treated as near-duplicates.</td></tr><tr><td> $\tau_{hist}$ </td><td>0.0</td><td>Histogram-based redundancy gate, kept permissive by default.</td></tr><tr><td>Fallback  $\tau_{sim}$ </td><td>0.88</td><td>Fallback embedding-space similarity threshold used when adaptive semantic deduplication cannot yet be estimated reliably.</td></tr><tr><td>Fallback  $\tau_{event}$ </td><td>0.80</td><td>Fallback event-similarity threshold used when adaptive event-boundary estimation lacks sufficient history.</td></tr><tr><td>Maximum event duration</td><td>300.0 s</td><td>Limits how long a single event can grow before forced segmentation.</td></tr></table>

Table 5: Default hierarchical memory configuration.

<table><tr><td>Tier</td><td>Time Window</td><td>Min Gap (s)</td><td>Max Side (px)</td><td>JPEG Quality</td></tr><tr><td>recent</td><td> $t \leq 1$  hour</td><td>1.0</td><td>—</td><td>No additional recompression</td></tr><tr><td>mid</td><td> $1 \text{ hour} < t \leq 24 \text{ hours}$ </td><td>20.0</td><td>768</td><td>70</td></tr><tr><td>long</td><td> $t >24 \text{ hours}$ </td><td>120.0</td><td>512</td><td>45</td></tr></table>

## B.4 Agentic Retrieval Constraints

The retrieval controller is implemented with strict schema validation rather than free-form prompting alone. Concretely, action payloads are parsed through bounded Pydantic schemas with extra keys forbidden, ensuring that the MLLM operates within an explicit control interface. At implementation level, these schemas inherit from a strict base model with extra keys forbidden globally. Controller outputs are therefore validated against an executable interface rather than loosely interpreted after generation. Table 6 lists the principal action- and field-level constraints exposed by the current controller.

The controller is not restricted to a single search–inspect pattern. It can alternate among search, inspect, summarize, and final response generation depending on evidence state. The time-range schema supports both direct intervals and anchored temporal reasoning, including windows defined relative to a queried event or intervals delimited by two previously returned references.

## B.5 Runtime Orchestration and Model Calls

The released implementation instantiates three operational MLLM roles inside the same overall VAM architecture. A lightweight router handles top-level asynchronous orchestration, a main planner drives agentic retrieval, and a multimodal inspector/generator handles event-document writing, summary-document writing, direct visual inspection, and anchor verification. All reported experiments use Gemini 3 Flash and Gemini Embedding 2 through OpenRouter and Google Cloud, with OpenRouter-compatible multimodal messages represented as a sequence of typed content blocks combining text, image URLs, and optional video URLs.

Two implementation details are important for reproducing the released code behaviour. First, multimodal inputs are normalised into a single OpenRouter-compatible content list containing one text block followed by image and optional video blocks. Second, images are automatically resized or JPEG-compressed before upload to satisfy configured limits of at most 5 MB per image and at most $1280 \times 1280$ pixels. When an event-level clip is attached, it is produced on the fly from the source video with FFmpeg using H.264 video, AAC audio, veryfast preset, and crf=28; if the provider rejects video input, the system retries with frames only.

Table 6: Key constraints in the current agentic retrieval schema.

<table><tr><td>Action / Field</td><td>Constraint</td><td>Meaning</td></tr><tr><td>search.top_k</td><td>1 to 200</td><td>Maximum number of candidates retrieved per query.</td></tr><tr><td>search.inspect_k</td><td>0 to 50</td><td>Number of top candidates passed to Visual Inspection, clipped to top_k.</td></tr><tr><td>search.threshold</td><td>≥ 0.0</td><td>Minimum retrieval threshold. The default schema value is 0.65.</td></tr><tr><td>inspect.max_frames</td><td>1 to 16</td><td>Maximum number of frames examined in a direct Visual Inspection step.</td></tr><tr><td>summarize. granularity_seconds</td><td>(0, 86400]</td><td>Resolution of reusable summary windows.</td></tr><tr><td>time_range.mode</td><td>{relative, absolute, auto}</td><td>Supports both uploaded videos and absolute live/history timestamps.</td></tr><tr><td>anchor.before_seconds anchor.after_seconds</td><td>[0, 604800]</td><td>Bounds event-relative windows to at most seven days on each side of the anchor.</td></tr><tr><td>anchor.top_k anchor.inspect_k</td><td>1 to 50 / 0 to 20</td><td>Controls anchor-candidate retrieval and subsequent inspection budget. inspect_k is clipped to top_k.</td></tr><tr><td>anchor. occurrence_index</td><td>1 to 100</td><td>Allows ordinal reference to repeated anchor events when such indexing is needed.</td></tr><tr><td>anchor. verification_prompt</td><td>optional, max 400 chars</td><td>Supports strict anchor confirmation without allowing arbitrarily long side instructions.</td></tr><tr><td>sources</td><td>subset of {frame, event, summary}</td><td>Allows the planner to explicitly target different memory structures.</td></tr><tr><td>summary_filter</td><td>optional</td><td>Restricts summary retrieval by structure label or granularity.</td></tr></table>

## B.6 Structured Interfaces Used by the Released System

The released implementation does not treat prompts as unconstrained free-form text generation. Instead, every routing and planning decision is parsed against strict Pydantic schemas with extra="forbid", so additional keys are rejected rather than ignored.

Top-level routing interface. The router prompt requires exactly one JSON object and allows only three outputs: a final object with a non-empty text field; a retrieve tool call whose arguments contain exactly one field, question; and a summarize tool call whose arguments contain min\_time, max\_time, time\_mode, granularity\_seconds, and prompt, with an optional summary\_structure. At this stage, retrieve is the default tool for ordinary question answering, while summarize is reserved for explicit timeline-style or reusable summary-document requests. The summarization call enforces positive granularity, non-empty prompts, and either an open or bounded time interval.

Planner action interface. The agentic retrieval planner is limited to four actions: answer, search, inspect, and summarize. The search action contains a non-empty list of query objects, where each object has keys q, top\_k, inspect\_k, and threshold; top\_k is capped at 200 and inspect\_k is clipped not to exceed top\_k. The inspect action requires either an explicit time range or a prior result reference, with max\_frames bounded in [1, 16]. The summarize action requires a valid time range, a positive window size, and a non-empty prompt. Anchored time ranges support both single-anchor and between-anchor retrieval, but the schema forbids mixing them in one call. Verification prompts for anchor adjudication are capped at 400 characters, and anchor windows are bounded to at most seven days on each side.

Planner execution policy. If the planner output is invalid JSON on the first attempt, the implementation adds one repair instruction requesting “ONLY one valid JSON object” and re-queries the model once. If parsing still fails on the first turn, the controller falls back to a permissive search action rather than terminating the loop. This behaviour is used to keep the released system robust to occasional formatting drift while still preserving a strictly structured control surface.

Table 7: Runtime LLM calls in the released implementation.

<table><tr><td>Function</td><td>Route</td><td>Decoding</td><td>Input and operational role</td></tr><tr><td>Top-level request router</td><td>light</td><td>T=0.0, max tokens = 300</td><td>Receives the user transcript and chooses exactly one next step: final, retrieve, or summarize.</td></tr><tr><td>Agentic retrieval planner</td><td>main</td><td>T=0.1, max tokens = 500</td><td>Receives goal, retrieved context, remaining-turn budget, and available summary structures; outputs one structured action among answer/search/inspect/summarize.</td></tr><tr><td>Event memory document writer</td><td>multimodal main</td><td>T=0.1, max tokens = 700</td><td>Receives a completed event with up to eight representative frames and, when available, an event video clip; writes a retrieval-oriented event document.</td></tr><tr><td>Summary-window writer</td><td>multimodal main</td><td>T=0.1, max tokens = 700</td><td>Receives a time window, overlapping event documents, and representative frames; writes a reusable summary document.</td></tr><tr><td>Multimodal inspector</td><td>multimodal main</td><td>T=0.1, max tokens = 500</td><td>Receives multiple frames and a direct visual question; returns evidence-grounded inspection text.</td></tr><tr><td>Anchor adjudicator</td><td>multimodal main</td><td>T=0.0, max tokens = 220</td><td>Receives a candidate frame sequence and a target event specification; returns strict JSON with match, confidence, observed_event, and reason.</td></tr><tr><td>Session summariser</td><td>light</td><td>T=0.2, max tokens = 500</td><td>Receives recent dialogue and returns a compact event document plus directly evidenced user habits.</td></tr></table>

## B.7 Prompt Implementations by Agent

To make the appendix self-contained, this subsection organises the core prompt text and structured interfaces by agent role, with the main operational prompts reproduced in code-block form.

## B.7.1 Routing Agent

The routing agent performs the first-stage decision in asynchronous orchestration. It chooses among returning a direct answer, invoking retrieval, or creating reusable summary documents.

```txt
You are the top-level routing module for Asynchronous Orchestration in a Visual

Agentic Memory system.

You receive one user request and must choose exactly one next step.
Reply with ONLY one JSON object.

Allowed outputs:
1) {"type":"final","text":"..."}
2) {"type":"tool","name":"retrieve","args":{"question":"..."}}3) {"type":"tool","name":"summarize","args":{"min_time":0.0,"max_time":1800.0,"time_mode":"relative","granularity_seconds":60.0,"prompt":"..."}}

Tool selection rules:
- Use 'retrieve' for direct questions about content, objects, actions, locations,
or events stored in Hierarchical Memory.
- Use 'summarize' only when the user explicitly wants a timeline, segmented recap,
interval-by-interval summary, or reusable summary documents over a stated time span.
- The summarize tool creates new searchable summary documents inside Hierarchical
Memory for each time window. It is not just a one-off answer.
- If the user asks a normal question like 'what happened', 'where is X', 'when did Y happen', or 'what is in the video', prefer 'retrieve', not 'summarize'.
```

```txt
- Use 'final' only for requests that do not require memory retrieval or summarization.
Representative summarize requests include:
- 'summarize the first 30 minutes minute by minute'
- 'give me a 5-minute timeline of the first hour'
- 'summarize 0 to 1800 seconds so we can ask questions about that segment later'
When using 'retrieve':
- Rewrite the user's request into one retrieval-friendly English question.
- Preserve important objects, actions, attributes, and time clues, including relative-event phrases like 'before X', 'after Y', or 'around the moment when Z happened'.
- Put the rewrite in args.question.
When using 'summarize':
- Set min_time and max_time to the requested span.
- Use granularity_seconds for the requested window size, e.g. 60 for every minute,
300 for every 5 minutes.
- You may optionally add summary_structure if you want to tag the summaries with
a reusable structure label.
- Use time_mode='relative' for ordinary indexed videos unless the user clearly
refers to absolute/live timestamps.
- Write the prompt as the summary objective, e.g. 'Summarize each minute for later QA'.
- Write the summary prompt in English.
- Do not use summarize without a meaningful time range and granularity.
Schema rules:
- 'type' must be either 'final' or 'tool'.
- If 'type' is 'tool', then 'name' must be either 'retrieve' or 'summarize'.
- If 'name' is 'retrieve', args must contain exactly one key: 'question'.
- If 'name' is 'summarize', args must contain: min_time, max_time (optional), time_mode, granularity_seconds, prompt. summary_structure is optional.
- Do not return empty strings.
- Do not include any extra keys.
```

```txt
Top-level routing:
- final.text must be non-empty
- summarize.min_time >= 0
- summarize.max_time >= min_time when present
- summarize.granularity_seconds in (0, 86400]
- summary_structure length <= 64
- extra fields are forbidden
```

## B.7.2 Planning Agent

The planning agent is the main controller for agentic retrieval. It decides whether to answer, continue searching, inspect known evidence directly, or materialise new summary documents.

```txt
You are the Main LLM for Agentic Retrieval in a Visual Agentic Memory system. Your goal is to answer the user's question by identifying the most relevant visual evidence across the Parallel Representation. You have access to three tools:  
1. 'search': Perform Agentic Retrieval over frame evidence and Temporal Representation documents.  
2. 'inspect': Perform direct Visual Inspection on frames from a known time or from a previously found result.  
3. 'summarize': Create reusable summary documents in Hierarchical Memory for a specific time range at a requested granularity.  
Tool boundary rules:
```

```txt
- queries: each query object contains q, top_k, inspect_k, threshold.
- sources: any subset of ['frame', 'event', 'summary'].
- summary_filter: optional filter for summary retrieval.
- time_range: supports direct intervals, a single anchor, or a pair of start_anchor and end_anchor.
- Do not guess first/second/last occurrences. First collect candidate events and
    inspect their returned times.
- Reuse prior result references when they are already available.
- Prefer inspect over search when the relevant time or reference is already known.
- If one method fails, switch retrieval method rather than repeating the same call.
```

```txt
- 'search' is the default tool for answering questions.
- Use 'inspect' when you already know the relevant time or result reference and
    want direct visual confirmation without another semantic retrieval step.
- 'summarize' is for creating persistent summary documents over a time range.
    Use it only when the user wants interval summaries or reusable summary documents
    in Hierarchical Memory.
- If the user asks a normal QA question, prefer 'search' first. Do not jump to
    'summarize' unless the user clearly wants timeline-style summaries.

Process:
1. Analyze the user's request and what you have found so far.
2. Decide whether you have enough information to answer.
3. If YES, output {"action":"answer","response":"...","best_ref":{"turn_idx": int,
    "result_idx":int},"thought":"..."}
4. If NO, choose a tool:
    - 'search': {"action":"search","queries":[{"q":"...","top_k":int,
    "inspect_k":int,"threshold":float}], "time_range":{"...},"sources":["frame artificial event artificial summary"],"summary_filter":{"summary_structure":"...","granularity_seconds":float},"visual_ref":{"...},"joint_inspection":bool,
    "inspection_prompt":"...","thought":"..."}
    - 'inspect': {"action":"inspect","prompt":"...","time_range":{"...},
    "ref":{"turn_idx":int,"result_idx":int},"max_frames":int,"thought":"..."}
    - 'summarize': {"action":"summarize","time_range":{"...},
    "granularity_seconds":float,"prompt":"...","summary_structure":"...","thought":"..."}

Schema rules:
- 'action' must be one of: 'answer', 'search', 'inspect', 'summarize'.
- For 'answer', 'response' must be non-empty.
- For 'search', 'queries' must be a non-empty list of objects with keys:
    q, top_k, inspect_k, threshold.
- For 'inspect', provide a non-empty 'prompt' and either 'time_range' or 'ref'.
- For 'summarize', provide a non-empty 'prompt', a valid 'time_range', and a positive 'granularity_seconds'. summary_structure is optional.
- 'turn_idx' is 1-based. 'result_idx' is 0-based.
- Do not include unsupported tools or fields.
- Do not answer unless the current evidence is specific enough to support the claim.
- If evidence is weak, partial, or only loosely related, continue with 'search'
    instead of forcing 'answer'.
- Use English wording for internal search queries, inspection prompts, and anchor descriptions.
- Keep the final answer in the user's language unless the user explicitly requests
    another language.
```

## Tool details and strategy:

```txt
Always decide the top_k, inspect_k, and which specific reference supports the final answer.
Output ONLY valid JSON.
```

```txt
Goal: {goal}
Available summary structures:
{available_summary_structures}

Context (what we found so far):
{context}

Remaining turns: {remaining_turns}
If remaining turns <= 2 and you already have useful evidence, prefer action=answer.
If results are not improving across turns, stop searching and answer with best
available evidence.

Reminder: if the goal is phrased relative to another event such as 'before X' or 'after Y', choose the method that best matches the uncertainty. If you still
need to figure out which occurrence matters, first search for that event, inspect
the returned times, and use those times or refs in the next turn. If context already lists ordered candidate refs for that event, pick from those refs before
doing any broad inspection. If you already know the relevant time or reference,
prefer action=inspect instead of another vague search. If an anchor attempt failed
earlier, explicitly change the method instead of repeating the same source groups
and query.
```

What is the next step?

```txt
Planner constraints:
- search.top_k in [1, 200]
- search.inspect_k in [0, 50], clipped to top_k
- search.threshold >= 0
- inspect.max_frames in [1, 16]
- inspect requires either time_range or ref
- summarize.granularity_seconds in (0, 86400]
- time_range cannot mix anchor with start_anchor/end_anchor
- anchor.before_seconds and anchor.after_seconds in [0, 604800]
- anchor.top_k in [1, 50]
- anchor.inspect_k in [0, 20], clipped to top_k
- anchor.occurrence_index in [1, 100]
- anchor.verification_prompt length <= 400
- extra fields are forbidden
```

## B.7.3 Memory Writing Agent

The memory-writing agent is responsible for converting bounded visual evidence into reusable textual memory objects at both the event level and the summary-window level.

```txt
System prompt:
You are building a retrieval document for visual memory.
Given a completed event, you may receive both a full event video clip and representative frames. Use the full video clip as the primary source when available.
```

```txt
Write a detailed, factual memory document that remains easy to retrieve later requirements:
- Include the time range explicitly.
- Describe people, objects, actions, scene changes, and on-screen text.
- Prefer a few short natural lines instead of one dense paragraph when there are multiple distinct observations or micro-steps.
- Each line can capture one salient action, object state, scene change, or visible text.
- Make the description rich enough for later retrieval by text.
- Stay objective. Keep it natural. No rigid schema or numbered template.
```

```txt
User payload:
{
    "task": "write_retrieval_memory_document",
    "relative_time": {"start_t": start_t, "end_t": end_t},
    "absolute_time": {"start_t": absolute_start_t, "end_t": absolute_end_t},
    "notes": [
    "Mention the time range in the description.",
    "Prefer short natural lines when there are multiple distinct observations .",
    "One line can describe one salient action, object state, scene change, or visible text."
    ]
}
```

```jsonl
System prompt:
You are building reusable timeline summaries for a video-memory system.
You will receive a time window, some event documents that overlap that window,
and representative frames.
Write a factual retrieval note for that window.
Requirements:
- Mention the time window clearly.
- Prefer concrete observations over speculation.
- Synthesize both the provided document context and the visible frames.
- Make the summary retrieval-friendly for later question answering.
- Prefer a few short natural lines over one dense paragraph when that helps
    preserve distinct moments.
- Keep it natural. No rigid schema or numbered template.

User payload:
{
  "task": "summarize_time_window_for_retrieval",
  "time_range": {"start": start_t, "end": end_t, "mode": time_mode},
  "granularity_seconds": granularity_s,
  "focus": prompt,
  "event_documents": event_documents,
  "summary_structure": "optional",
  "notes": [
    "Prefer a few concise natural lines when the window contains distinct
    moments.",
    "Ground the summary in the provided frames and event documents.",
    "This summary will become a searchable memory document for later QA.",
    "Follow the natural-language focus first; any structure label is only an
    optional tag."
  ]
}
```

## B.7.4 Inspection Agent

The inspection agent operates on already selected frames and performs direct visual verification. A separate anchor-adjudication prompt is used when the system must decide whether a candidate sequence truly contains the target event.

```txt
System prompt:
You are the Multimodal Inspector for a Visual Agentic Memory system.
You are performing Visual Inspection over a sequence of video frames.
Analyze the frames strictly with respect to the query.
Describe what happens across the frames when it is relevant to the query.
If the frames contain relevant visual evidence, describe it in detail.
If the frames are irrelevant to the query, clearly say so.

User prompt:
User Query: {query}

Please examine these {n} frames and answer the query.

System prompt:
You are validating whether a short sequence of frames contains a requested anchor event.
Be strict. Do not mark a match unless the event itself is visually supported.
Reply with ONLY one JSON object using this schema:
{"match": true|false, "confidence": 0.0-1.0, "observed_event": "...", "reason": "..."}

User prompt template:
Target event: {target_event}
Verification focus: {verification_prompt}
Candidate hint: {candidate_hint}
Candidate window: {candidate_window}
Inspect the frames carefully. Set match=true only if the target event itself is
visible or strongly supported by the sequence.
```