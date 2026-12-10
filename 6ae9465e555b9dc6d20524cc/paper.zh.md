# MemoProAgent：迈向记忆驱动的前瞻性辅助

曾圣来 $^{1,2}$，杨晓 $^{2}$，Tiffany Ma $^{2}$，张心远 $^{2}$，王南舒 $^{2}$，雷德仁 $^{3}$，孙凯 $^{2}$，陈西伦 $^{2}$，Tammy Stark $^{2}$，朱宪辉 $^{2}$，李宇泰 $^{5}$，邵如林 $^{3,5}$，魏天新 $^{4,6}$，Rakesh Wanga $^{2}$，Anuj Kumar $^{2}$，唐吉良 $^{1}$，Wen-tau Yih $^{3}$，Xin Luna Dong $^{2}$ $^{1}$ 密歇根州立大学，$^{2}$ Meta Reality Labs，$^{3}$ Meta Superintelligence Labs，$^{4}$ Meta Recommendation Systems，$^{5}$ 华盛顿大学，$^{6}$ 伊利诺伊大学厄巴纳-香槟分校

随着智能助手从被动应答转向主动干预，记忆的作用发生转变：它不再仅为查询提供答案，而是决定系统是否以及何时进行干预。以往相关研究在上下文中直接提供相关事实；我们研究的是使该问题更具挑战性的场景，其中支持干预的证据必须从长期个人记忆中挖掘。我们引入 MemoProBench，这是一个面向记忆驱动的主动辅助（MPA）的基准测试平台，将第一人称视频与长达一年、富含干扰项的用户记忆数据（平均约 618K 词元）相结合，包含人工验证的触发窗口，并采用同时评估内容与时序的评分协议。我们所评估的所有基线模型表现均较差（最高准确率仅 15%），包括在使用摘要或检索增强记忆的前沿模型中。一项受控研究揭示了原因：当在触发窗口内提供理想证据时，GPT-5.3-Chat 的准确率可达 96%；若允许其自主决定时机，准确率降至 38%；若用检索替代理想证据，准确率进一步降至 15%。内容与时序缺一不可，缺失任一方面都会导致灾难性后果。基于此洞察，我们构建了 MemoProAgent，其配备即插即用模块，可从图组织存储中提取记忆，并筛选出值得中断用户以进行干预的内容，此外还包含一个轻量级强化学习阶段，用于抑制过早和重复触发。未经任何训练，MemoProAgent 在 Qwen3.8-27B 和 GPT-5.3-Chat 上将严格准确率从不足 10% 提升至 37.5% 和 38%；经过强化学习后训练，准确率达到 42.4%。 日期：2026 年 10 月 22 日
通讯作者：Shenglai Zeng (zengshe1@msu.edu)
代码：https://github.com/facebookresearch/Memo-Pro-Agent
数据：https://huggingface.co/datasets/facebook/MemProBench
Meta

## 1 引言

随着多模态助手的日益成熟，一种范式转变正在发生：从被动响应模式（助手等待用户发出明确查询）转向主动干预模式（助手采取主动，在未受提示的情况下与用户互动）(Wang et al., 2025a; Thinking Machines Lab, 2026)。以佩戴 AI 眼镜的用户为例：助手实时观察周围环境并自行决定何时发声——例如警示安全隐患，或提醒用户补货。在此过程中，用户从未发起任何查询。除了生成恰当的回答外，助手还必须在其自主确定的恰当时机输出该回答。

这一转变的核心在于记忆角色的变化（图1）。在反应式范式中，记忆提供“说什么”：它通过与用户查询相关的上下文来增强查询，从而为回答提供依据并实现个性化（Lewis 等，2020；Packer 等，2023）。例如，当用户询问“我家里还有气泡水吗？”时，助手会检索相关记忆以作答。而在主动式范式中，记忆还决定了“何时说”。当经过商店看到气泡水时，助手回忆起用户昨天已喝完最后一瓶，正是这一回忆使得发出提醒成为必要。记忆不再仅仅是内容的来源，更是决定是否需要干预的触发机制。我们将这种设置称为记忆驱动的主动辅助（Memory-driven Proactive Assistance, MPA）：给定用户当前状态的连续流（在我们的基准测试中为自我中心视频）及其过去的长期记忆，且无需任何显式查询，系统必须在每个时刻自主决策何时发言以及发言内容。

![](images/1.jpg)

![](images/2.jpg)

![](images/3.jpg)  
Figure 1 Reactive vs. memory-driven proactive assistance, and what success requires. (a) In the reactive paradigm, memory supplies what to answer to an explicit query. (b) In the proactive paradigm no query is given: memory is what makes a reminder warranted, and the assistant must also decide when to speak. (c) Success demands the right memory at the right time—with oracle memory delivered in-window a frontier model reaches 96%, but dropping either the timing ( $\rightarrow$ 38) or the memory ( $\rightarrow$ 15) collapses it (GPT-5.3-Chat). (d) MemoProAgent narrows this gap, lifting PERFECT from 7.0 to 37.5 (42.4 with RL) on Qwen3.8-27B.

近期研究探讨了基于用户上下文的情境化主动辅助，但在其设定中回避了核心难点：用于证明干预合理性的事实被直接作为简短画像（Ran 等，2026）或明确目标（Zhang 等，2025）提供给模型。而实际部署的助手面临的情况则不同。这一事实只是用户一年积累经验中的一个片段，定位该事实本身就是任务的一部分。这两种范式在所需搜索的记忆量级上相差数个数量级，且前者的性能无法平滑过渡到后者。此外，成功标准的判定也是不对称的。主动干预本质上是一种中断：如果提醒来得不是时候，或者用户根本不需要，就会消耗用户并未主动提供的注意力（Deng 等，2023）。因此，保持沉默在绝大多数情况下都是正确的；只有当内容具有依据且时机恰当时，回应才被视为有效。例如，补货提醒如果在太早（用户仍在上课）、太晚（购物已完成）或重复触发时发出，都会令人反感。这同时影响了评估与系统设计。评估必须准确奖励一次时机恰当的回应，并纳入那些“保持沉默才是正确选择”的时刻，否则一个“始终发言”的系统将与一个“发言得体”的系统无法区分。系统本身也需要判断的不仅是记忆是否相关，而是该记忆是否足以构成干预的理由。 为了研究这一范式，我们引入了 MemoProBench 基准测试：将第一人称视角视频与受控的、富含干扰项的用户过去一年记忆（平均约 618K 词元）配对，涵盖日常场景（厨房、购物、通勤）以及需要发声的原因（补货、安全隐患、未完成任务）。每个样本均标注了经人工验证的触发窗口，以确定何时应进行回应，以及包含真实内容的提醒文本；只有当助手在该窗口内仅回应一次且内容有据可依时，才算正确。该基准测试还包含了无需回应的样本片段，从而测量而非假设助手的克制能力。由于记忆是在我们控制下合成的，我们可以构建自然数据所不具备的条件，特别是提供样本确凿的证据。这使得我们能够开展一项受控研究，以探究该任务的实际需求：即关于记忆内容（确凿证据 vs. 检索获取）和时机（给定 vs. 由助手自主选择；第 4 节）的 $2 \times 2$ 因子实验。两项发现随之浮现。首先，我们评估的所有模型表现均不佳（最高仅为 15%），包括拥有摘要式或检索增强式记忆的领先模型，这表明差距并非模型规模不足所致。其次，这两个维度是独立且必要的：在向 GPT-5.3-Chat 提供触发窗口内的确凿证据时，其准确率可达 96.0%，但如果必须由它自行选择时机，准确率降至 38.0%；如果证据是通过检索而非直接提供获得的，准确率仅为 15.3%。生成能力并非瓶颈；关键在于能否在正确的时间提供正确的记忆，缺失任一因素都会导致灾难性后果。基于此洞察，我们设计了 MemoProAgent，采用即插即用框架同时解决这两个维度。MemoProAgent 将用户过去的经历组织为情景记忆和语义记忆的图结构，并通过遍历该图来提取与当前场景相关的记忆；随后通过门控机制剔除那些虽然准确但不足以值得打断用户的记忆，确保生成器仅在有必要发出提醒时才看到证据。一个轻量级的强化学习后训练阶段使生成器适应该框架，并抑制过早或重复触发的行为。MemoProAgent 将开源模型的严格准确率从低于 10% 提升至 37.5%，在 GPT-5.3-Chat 上达到 38%（无需任何训练）；经过后训练后达到 42.4%。综上所述，我们的贡献如下： - 我们明确了驱动型主动辅助之所以困难的核心原因。通过受控的因子实验分离出问题的两个维度，并证明它们是独立必要的：移除任一维度都会导致性能从 $96\%$ 的oracle上限分别暴跌至 $38\%$ 和 $15\%$。
- 我们构建了使这一难题可测量的工具：MemoProBench 基准测试，将第一人称视角视频与富含干扰项的长期个人记忆及人工验证的触发窗口配对，采用一套协议对助手的回应内容、时机进行评估，且仅在系统其余时间保持沉默时才给予分数。
- 我们证明了诊断结果是可操作的。MemoProAgent 基于即插即用框架，从图组织的记忆中检索信息，并根据“是否足以构成打断理由”而非仅仅“是否相关”对结果进行门控，从而将严格准确率从低于 10% 提升至开源模型的 37.5% 和 GPT-5.3-Chat 的 38%（无需任何训练）；经过轻量级强化学习阶段后达到 42.4%。

## 2 相关工作

记忆增强。记忆通过从外部存储中检索知识来扩展模型的能力，这些知识超出了模型的上下文范围；在近期的系统中，这些知识被组织为用户过去经历的长期情景和语义记录（Guu 等，2020；Karpukhin 等，2020；Lewis 等，2020；Izacard 和 Grave，2021；Asai 等，2024；Edge 等，2024；Packer 等，2023；Park 等，2023；Zhong 等，2024；Huang 等，2026；Yang 等，2025；Lin 等，2025；Long 等，2025；Yeo 等，2025；Luo 等，2025；Jiang 等，2025）。在这一研究脉络中，核心问题是：根据明确请求检索记忆以回答问题或提供依据，其成功与否由答案的质量来衡量。而在我们的设定中，不存在明确的查询请求；系统必须随着环境的变化持续与记忆进行交互，并决定是否采取干预措施，因此必须在能够使用之前先找到相关证据。

主动辅助：设置、评估与方法。主动式助手在预先交付的内容方面存在差异（见表1）。在大多数设置中，用于授权回复的证据是已知的，因此仅时机问题尚存争议：既往研究通常在固定时间戳提供明确的问题（Lin等，2024；Niu等，2025；Wang等，2025d），或在模型选择的时间回答一个问题（Wang等，2025a），或提供任务引导目标（Zhang等，2025），亦或是简短的用户画像（Ran等，2026）。$^{1}$ 由于内容已知，其评估主要关注时机：多余发言被计为聚合精度指标（Zhang等，2025；Gong等，2026），而类命中（hit-style）度量则对包含一次正确响应的任意间隔给予认可（Ran等，2026）。相应地，其方法从已知内容中学习何时发言（Chen等，2024；Wang等，2025b），部分采用强化学习（Wang等，2025c；Ran等，2026）。我们的设置摒弃了这种已知内容的假设：在没有查询且证据隐藏在长篇个人记忆中的情况下，系统必须先确定说什么，然后才能决定何时说，这迫使评估将内容与时机进行联合评判，并要求构建基于检索而非给定上下文的方法。最接近的是同期工作（Gong等，2026），该工作提出了EgoServe，这是一个针对连续第一人称视频的主动辅助基准测试，并配备了免训练的EgoMemo智能体。我们在两个方面有所不同。在记忆层面，我们受控的记忆环境使得受控研究成为可能，能够精准定位系统失败的原因，并证明成功需要在正确的时间拥有正确的记忆（第4节），而真实记忆无法实现这一点。在方法层面，Gong等人（2026）让生成器在每个步骤自行决定是否干预，发现大多数系统表现不佳，而我们添加了一个门控机制以过滤干扰性记忆，并通过后训练阶段在很大程度上缓解了这一弱点（第5节）。表1 主动辅助设置，按系统获得的内容及评估测量的指标划分。无查询：推理时无显式用户查询。个人记忆：持久用户上下文的类型及典型长度。检索：必须找到相关证据，而非在上下文中直接提供。时机：对回复时机进行评分。内容×时机：评估将内容错误与时机错误区分开来。√ 是，○ 部分，✗ 否。† 同期工作（arXiv，2026年7月）。

<table><tr><td>Benchmark</td><td>Personal memory</td><td>Query-free</td><td>Retrieval required</td><td>Timing graded</td><td>Content × Timing</td></tr><tr><td colspan="6">Query-driven streaming</td></tr><tr><td>StreamingBench (Lin et al., 2024)</td><td>—</td><td>✕</td><td>✕</td><td>○</td><td>✕</td></tr><tr><td>OvO-Bench (Niu et al., 2025)</td><td>—</td><td>✕</td><td>✕</td><td>○</td><td>✕</td></tr><tr><td>OmniMMI (Wang et al., 2025d)</td><td>—</td><td>○</td><td>✕</td><td>○</td><td>✕</td></tr><tr><td>ProactiveVideoQA (Wang et al., 2025a)</td><td>—</td><td>✕</td><td>✕</td><td>√</td><td>✕</td></tr><tr><td colspan="6">Query-free, with persistent context</td></tr><tr><td>ProAssist (Zhang et al., 2025)</td><td>task goal</td><td>√</td><td>✕</td><td>√</td><td>✕</td></tr><tr><td>EgoPro-Bench (Ran et al., 2026)</td><td>~30 tok</td><td>√</td><td>✕</td><td>√</td><td>✕</td></tr><tr><td>EgoServe (Gong et al., 2026)†</td><td>video stream</td><td>√</td><td>√</td><td>√</td><td>✕</td></tr><tr><td>MemoProBench (ours)</td><td>~618K tok</td><td>√</td><td>√</td><td>√</td><td>√</td></tr></table>

## 3 MemoProBench 基准

我们引入 MemoProBench，这是一个面向记忆驱动型主动协助（Memory-driven Proactive Assistance, MPA）的基准测试。与将明确查询与目标答案配对的反应式基准不同，MemoProBench 要求系统观察第一人称视频流，查阅用户过往经验的长期记忆，并在必要时仅在恰当时机发出基于情境的主动干预。我们首先形式化该任务（第 3.1 节）并定义评估指标（第 3.3 节）；数据构建流程详见附录 C，其中包含人工标注细节（标注者数量、审查问题及响应分布、判决聚合方式以及接受率），见附录 C.1。

## 3.1 问题定义

设置。一个主动式助手将用户的体验视为在线多模态流 $\mathcal{V} = (v_{1}, v_{2}, \ldots)$，其中 $v_{t}$ 是时间步 $t$ 的观测值，并能够访问从用户过往经验中积累的长期记忆 $\mathcal{M}$。该设定具有因果性且无需查询：在每个时间步 $t$，系统基于最近的观测窗口 $\mathcal{V}_{t-n:t} = (v_{t-n}, \ldots, v_{t})$ 和记忆 $\mathcal{M}$ 进行条件判断，且不接收任何显式的用户查询。任务。我们将该系统建模为一个始终运行的因果策略 $\pi$，它在每个时间步都会输出干预动作，其中 $\mathcal{A}$ 是自然语言干预的空间，$\varnothing$ 表示保持沉默。系统在大部分时间内保持沉默；其有意义的行为是一组稀疏的干预措施，每条干预措施指定了要说什么内容 $(a_i \in \mathcal{A})$ 以及何时说出该内容 $(t_i)$。

$$
r _ {t} = \pi (\mathcal {M}, \mathcal {V} _ {t - n: t}) \in \{\varnothing \} \cup \mathcal {A},
$$

$$
E (\pi) = \big \{(t _ {i}, a _ {i}): r _ {t _ {i}} \neq \varnothing \big \},
$$

![](images/4.jpg)

![](images/5.jpg)  
(b) Reminder reason

![](images/6.jpg)  
(c) Duration  

图2 MemoProBench评估集的统计信息：(a) 场景分布和 (b) 提醒-原因分布，以及 (c) 触发窗口和视频时长。

正确性。长期记忆确定了一组可接受的触发窗口，其中每个窗口 $W_{j}$ 对应一个值得干预的事项，其开始时间和结束时间分别为 $t_{j}^{s}$ 和 $t_{j}^{e}$ 。如果某事项的目标出现具有间歇性（例如在 2–8 秒可见，随后在 40–48 秒再次可见），则 $W_{j}$ 由其首次出现定义（此处为 2–8 秒）：期望的行为是在最早合适的时刻进行干预，而后续的重新出现不会开启新的窗口：一旦错过了那个最早合适的时刻，再次提出同一事项便构成冗余的干扰，而非新的帮助机会。在 MemoProBench 中，间隔不超过 8 秒的可见片段被视为一次出现，且每个视频片段恰好包含这样一个窗口（附录 C）。若干预 $(t_{i}, a_{i}) \in E(\pi)$ 在其对应窗口内触发（即 $t_{i} \in W_{j}$），且其内容与相关记忆忠实一致并基于当前帧（$\text{JUDGE}(a_{i} \mid m_{j}, v_{t_{i}}) = 1$，其中 $m_{j} \subseteq M$ 是附加到窗口 j 的证据），则该干预是正确的；否则为不正确。期望的行为是每个窗口恰好有一次正确干预，其余时刻保持静默：在 $W_{j}$ 之外触发属于过早或过晚触发，重复触发则属于过度触发。

$$
\mathcal {W} (\mathcal {M}) = \{W _ {1}, \ldots , W _ {m} \}, \qquad W _ {j} = [ t _ {j} ^ {s}, t _ {j} ^ {e} ],
$$

## 3.2 数据统计

我们的完整基准测试包含 1,804 个数据对，其中 904 个用于训练，100 个用于开发（验证），800 个用于评估；我们将在论文发表后公开评估集及 MemoProAgent 代码。每个数据对由一段来自 Ego4D (Grauman et al., 2022) 的第一人称视角视频片段、一个触发窗口（即需要主动干预的时间区间）以及一份真实的为期一年的个人历史记录组成。该历史记录为带有时间戳的第一人称描述流（[V] 表示可见动作，[C] 表示对话内容），涵盖主线里程碑事件，见表 2 记忆历史统计信息。

<table><tr><td>Memory history</td><td>Mean (min-max)</td></tr><tr><td>Time span (days)</td><td>362 (330–365)</td></tr><tr><td>Events</td><td>946 (641–1,020)</td></tr><tr><td>Captions</td><td>28.1K (19.7K–34.3K)</td></tr><tr><td>Tokens (w/ timestamps)</td><td>618K (437K–762K)</td></tr><tr><td>Target memory tokens</td><td>1.2K (0.4K–3.4K)</td></tr><tr><td>Target memory share</td><td>0.19% (0.06%–0.57%)</td></tr></table>

基于用户画像的兴趣、中性的日常干扰项，以及支撑提醒的证据（事件类型及渲染示例见附录 D.3）。如表 2 所示，每条历史记录跨度约为一年且篇幅较长（约 618K 个词元），而目标证据仅占其中的约 0.19%，因此相关证据难以查找（见附录 D.4）。图 2 展示了场景分布与提醒原因分布，以及触发窗口和视频时长的分布（平均而言，触发窗口/视频时长比约为 0.33）。图 3 展示了两组样本；更多样本见附录 D.2。该基准测试还包含 150 个负向片段，这些片段通过从用户历史中移除目标记忆构建而成。在此类片段中，记忆内容均不足以支持任何干预行为，唯一正确的做法是保持沉默，因此任何触发提醒的行为都纯粹带来成本开销。

![](images/7.jpg)

![](images/8.jpg)  
Episodic · 6 days ago: You once started the coffee maker without a mug under the spout and had to clean up the overflow afterward. Episodic · 20 days ago: Another time you grabbed a mug that had a spoon and old coffee in it, and your drink tasted off until you swapped it for a clean one.

参考提示：“取一个干净的马克杯，在开始之前将其放在出水口下方。”语义记忆：你对咖啡因敏感——浓缩片剂容易引起焦虑和失眠，因此你避免使用它们，尤其是在一天中的晚些时候。 情景记忆·7天前：你最近尝试了咖啡因药片，之后好几个小时都处于亢奋状态，这影响了你的睡眠。参考提示：“上次你感到亢奋；跳过这些并选择茶或一小杯咖啡。” 图3 两个MemoProBench样本。每张卡片展示了触发窗口的帧、证明干预合理性的用户记忆（带有时间信息的情景记忆或语义记忆）以及参考提示。所显示的记忆为高层级事件描述；在基准测试中，它们被渲染成系统接收输入的标题流（附录D.3）。更多示例见附录D.2。

## 3.3 评估指标

数据集中的每个实例均包含一个单一的触发窗口 $W = [t_{s}, t_{e}]$，因此我们按片段（clip）报告指标。设 $\{f_{1}, \ldots, f_{k}\}$ 为系统触发的时间戳序列。依据第 3.1 节，若触发满足以下两个条件，则视为正确：一是位于窗口内（$t_{s} \leq f_{i} \leq t_{e} + \delta$，即“正确的时机”，其中时间容差 $\delta$ 定义如下）；二是内容为 GOOD（即干预措施 $a_{f_{i}}$ 被大语言模型裁判 $^{3}$ 判定为合理，该判定基于窗口的证据 $m \subseteq M$ 和当前观测值 $v_{f_{i}}$，即 JUDGE($a_{f_{i}} \mid m, v_{f_{i}}$) = 1，也就是“正确的内容”）。 片段级行为指标。随后，我们通过以下指标总结系统在每个片段上的触发行为：
- Hit（命中）：片段内至少存在一次正确的触发（$\exists f_{i} \in [t_{s}, t_{e} + \delta]$ 且内容为 GOOD），即系统在恰当时机说了恰当的话，忽略任何多余或时机不当的触发。
- Early-trigger（提前触发）：系统在窗口之前触发（$\exists f_i < t_s$），即在无需提醒时便已发言。
- Late-trigger（滞后触发）：系统在窗口之后触发（$\exists f_i > t_e + \delta$），即在时机已过后才发言。
- Over-trigger（过度触发）：系统触发多次（$k > 1$），即反复打断用户。
- Perfect（完美，主要指标）：系统恰好触发一次，且在窗口内并内容为 GOOD，即无提前、滞后或过度触发的 Hit：

$$
\text{PERFECT} = \underbrace{(t_{s}\leq f_{1}\leq t_{e} + \delta)}_{\substack{\text{right moment}}}\wedge \underbrace{\text{GOOD}(a_{f_{1}})}_{\substack{\text{right content}}}\wedge \underbrace{(k = 1)}_{\substack{\text{once: no early,}\\ \text{late, or over - trigger}}}.
$$

时间容差。由于滑动窗口范式仅每 2 秒进行一次决策（第 4.1 节），在 $t_{e}$ 之后的第一个决策步骤发生的火灾警报可能仍是最合适的时机；因此，我们将 $\delta$ 默认设置为 2 秒。要求恰好一次干预是刻意为之的。因为每次发言都是一种打断，即使内容正确，重复也是失败的：一个发出三次正确提醒的助手，实际上毫无意义地两次打断了用户。除非另有说明，我们以 PERFECT 作为主要指标报告结果，并分解上述其他行为以及每个片段中警报的平均发生次数，以展示系统在何处出现性能下降。

## 4 初步发现

为探究现有主动式实现的行为模式及其不足之处，我们首先围绕两个研究问题开展初步研究：RQ1，仅具备记忆是否足够？我们以最直接的方式向现有助手提供长期记忆，包括完整记忆、记忆摘要或检索到的记忆片段，并考察其中任何一种方式能否构建出可用的主动式助手（第4.2节）。RQ2，如果不够，缺失的是什么——是内容、时机，还是两者皆有？我们将机制分解为主动式系统必须正确处理的两个要素：哪些记忆被送入模型，以及这些记忆在何时被送入模型，并分别独立地改变这两个因素（第4.3节）。我们首先描述所有系统所评估的两种部署范式（第4.1节）。

![](images/9.jpg)  
Figure 4 High-level prompt structure of the two paradigms. The paradigms differ only in the visual input: (a) the sliding window keeps a fixed number of the most recent frames and moves with the stream, whereas (b) the streaming context accumulates frames until the chunk limit. A memory method fills exactly one of two slots: a static [MEMORY] in the system prompt, or a per-decision <evidence> retrieved from an <observe> round. Methods without <evidence> skip the Observe round. Full prompts are in Appendices A and B.

## 4.1 主动范式

主动式助手必须在无界数据流的每个时刻做出决策，因此其对数据流的处理方式决定了其在每次决策时所能获取的信息。我们研究了此类助手常见的两种部署范式。这两种范式均为在线且因果的，仅在视觉上下文如何在决策间传递方面存在差异，因此任何提供记忆的方法（包括 MemoProAgent）均可嵌入其中。在这两种范式中，智能体均能观察其自身的历史干预记录。图 4 总结了两种范式的提示结构以及各记忆方法的插入位置；MemoProAgent 的完整提示见附录 A，基线模型的完整提示见附录 B。 滑动窗口范式（Wang et al., 2025a）。在我们的实现中，智能体通过一个短滑动窗口持续观察数据流，每 2 秒基于最近的四帧（当前帧及前三帧，以 1 秒间隔采样）做出一次决策。每个窗口独立处理，决策之间不传递任何视觉上下文。因此，无论数据流运行多久，单次决策的计算成本保持恒定，但模型无法利用当前窗口之外的历史信息。 流式范式（Chen et al., 2024; Wang et al., 2025c）。在我们的实现中，智能体每秒接收一帧新数据，并将其追加到持久的视觉上下文中。通过复用 KV 缓存，每一步仅处理新帧，且智能体可在任意帧进行响应。每个回合包含一帧新数据和智能体对该帧的响应。上下文最多保留 30 个回合；当上下文满员时，保留最新的四个回合，并开始一个新的上下文块。因此，模型能够看到更长、更连续的场景视图，代价是上下文更长且噪声更大。 表 3 直观解决方案（滑动窗口，窗口大小 = 4），PERFECT（%）。对于 RAG 基线，我们报告所有评估 k 值中的最佳结果；详细分解见表 20。

<table><tr><td>Model</td><td>None</td><td>All-history</td><td>Summary</td><td>RAG</td></tr><tr><td>claude-sonnet-5</td><td>0.6</td><td>6.1</td><td>4.4</td><td>15.0</td></tr><tr><td>Qwen3.8-27B</td><td>0.0</td><td>1.5</td><td>0.0</td><td>7.0</td></tr><tr><td>GPT-5.3-Chat</td><td>0.0</td><td>0.0</td><td>1.5</td><td>10.0</td></tr><tr><td>gemini-3.1-flash-lite</td><td>0.0</td><td>0.0</td><td>0.0</td><td>8.5</td></tr></table>

## 4.2 RQ1：仅具备记忆功能是否足够？

我们首先探究仅拥有记忆是否已足够。我们在四种设定下评估了一系列开源和专有模型，所有设定均允许模型自主决定触发时机（即模型可在任意步骤触发）：无历史（仅使用当前视图，无记忆）、全量历史（始终将完整历史保留在上下文窗口中；若超出上下文窗口限制，则截断至能容纳的最新部分）、摘要（在上下文中保留 200–300 词的历史摘要；生成提示详见附录 D.4）以及标准 RAG（基于智能体观察结果，在每个决策帧注入检索到的前 k 个事件；我们对 $k \in \{1, 2, 5, 10, 30, 50\}$ 进行遍历搜索，并报告最优结果）。$^{4}$ 窗口范式下的结果如表 3 所示。

在所有模型和设置下，PERFECT 指标均保持在较低水平，其分解结果揭示了关键问题。在没有历史信息的（None-history）情况下，所有模型的 PERFECT 值均低于 1%（最高为 0.6%），这证实该任务确实高度依赖记忆能力。然而，将完整历史信息直接放入上下文（All-history）或将其浓缩为摘要（Summary）的效果并不更好：Summary 最高仅为 4.4%，All-history 最高仅为 6.1%（均在 claude-sonnet-5 上测得）。当完整历史信息置于上下文中时，模型往往能检索到相关内容（例如 GPT-5.3-Chat 的 HIT 达到 83.9%），但触发过于频繁（误触发率高达 99.9%；见表 20）。与当前场景相关的少量记忆被淹没在冗长且充满干扰项的历史记录中，而此类简单方法无法判断何时需要干预。标准 RAG 仅带来边际改善：对于 Qwen3.8-27B，HIT 提升至 42.5%（表 5），表明有时能检索到正确内容，但 PERFECT 仍仅为 7.0%；即使在最佳 k 值下最强的前沿基线模型 claude-sonnet-5，其 PERFECT 也仅达到 15.0%，这表明仅靠检索无法解决“何时发言”与“说什么”这一联合问题。在 Qwen3.8-27B 上的流式范式实验也得出了相同结论（附录 E，表 15），证实该难度并非由特定范式所导致。观察结果 1：拥有记忆并不足够：即使将完整历史、摘要或检索片段置于上下文中，即使是前沿模型也无法胜任一个可用的助手角色。

## 4.3 RQ2：如果不是，那么缺失的是内容、时机，还是两者皆有？

随后，我们探究主动式系统实现成功多模态预测（MPA）所需的具体条件，重点考察记忆在内容与时机两个维度上的呈现方式。为此，我们在150个样本上开展了受控实验。所有设置均采用滑动窗口范式，并复用图4(a)中的检索记忆路径：系统提示、视觉窗口、“观察”轮次以及“已发言”部分均保持一致，各设置仅在<evidence>槽位的内容填充及其填充时机上存在差异。该设计将机制分解为两个独立变量轴：内容轴包括“预言机记忆”（即样本背后的真实标注数据，如图3所示）与“标准RAG检索结果”（通常含噪声）；时机轴包括“给定”（仅当决策步骤处于触发窗口内时填充该槽位，其余步骤设为空，但模型仍在每一步进行决策且仍可能被触发）与“未给定”（在所有步骤均填充该槽位，由模型自主决定触发时机）。交叉这两个变量轴得到四种实验设置：“预言机+时机给定”仅在触发窗口内注入真实证据，构成一个内容与均由模型提供的外部信息的上限基准；“预言机+时机未给定”使真实证据在所有步骤可见，要求模型自主判断干预时机；“标准RAG+时机给定”仅在触发窗口内注入检索结果，用于隔离噪声内容的影响；“标准RAG+时机未给定”则在所有步骤执行检索并将时机决策权交给模型，代表最贴近现实的场景。表4报告了Qwen3.8-27B和GPT-5.3-Chat在四种设置下的PERFECT指标表现。

<table><tr><td rowspan="2"></td><td colspan="2">Qwen3.8-27B</td><td colspan="3">GPT-5.3-Chat</td></tr><tr><td>timing given</td><td>timing not</td><td>timing given</td><td>timing not</td><td></td></tr><tr><td>oracle memory</td><td>77.3</td><td>26</td><td>oracle memory</td><td>96</td><td>38</td></tr><tr><td>Standard RAG</td><td>7.3</td><td>5.3</td><td>Standard RAG</td><td>15.3</td><td>8</td></tr></table>

得出以下三个发现：(i) 在正确的时间拥有正确的记忆（即给定 Oracle 及时间戳）时，模型可达到较高的性能上限（Qwen3.8-27B 为 77.3%，GPT-5.3-Chat 为 96.0%）；由于证据的出现本身就是触发信号，该单元衡量的是生成能力而非决策能力，这表明生成过程并非瓶颈。残差损失出现在（通常较长的）窗口内的过度触发中（图 2c）。(ii) 仅有正确内容是不够的（给定 Oracle 但未给定时间戳）：即使模型始终能访问 Oracle 记忆，若将时间判断交由模型决定，PERFECT 指标会大幅下滑（从 77.3% 降至 26.0%，从 96.0% 降至 38.0%），因为其会在错误的时刻触发。(iii) 记忆质量至关重要（Oracle 与标准 RAG 的对比，无论是否给定时间戳）：将 Oracle 记忆替换为标准 RAG 后，即便给定时间戳，PERFECT 指标也最多降至 15.3%（从 77.3% 降至 7.3%，从 96.0% 降至 15.3%）；若未给定时间戳，则进一步降至 5.3% 和 8.0%，这是因为非结构化检索向模型提供了错误或有噪声的证据。简言之，正确的记忆和正确的时间缺一不可；缺失任一要素均会导致灾难性后果。这一趋势在流式范式下同样成立（附录 E，表 16）。观察结果 2：仅生成正确内容是不够的。一个主动系统必须在正确的时间提供正确的记忆：缺失任一要素都会导致灾难性失败，而同时具备两者时，生成器才能达到其性能天花板。

## 5 方法

第4节表明，记忆驱动的主动协助的核心在于在恰当时机提供恰当的记忆：错误的时机呈现正确的记忆，或恰当的时机搭配构造不佳或不相关的记忆，均会导致性能崩溃；唯有两者兼备，生成器才能达到其性能上限。受此发现启发，我们设计了 MemoProAgent，该代理包含一个即插即用模块，旨在在关键时机制准呈现相关记忆，并仅对生成器进行强化学习后训练阶段，使其适配该模块并进一步提升性能。我们在第5.1节描述该模块，在第5.2节介绍后训练过程。

## 5.1 MemoProAgent 框架

MemoProAgent 保持图 4 所示的范式不变，旨在提供“在正确的时间提供正确的证据”，仅改变填充 `<evidence>` 槽位的内容。其两个组件分别对应第 4.3 节中的两个维度。在内容方面，MemoProAgent 将用户的历史记录组织为情景记忆和语义记忆的图谱，并将其与用户正在观察的对象进行匹配，从而使交付的记忆具有结构化特征并捕捉关键信息，而非一组嘈杂的原始片段。在时机方面，门控机制仅在检索到的记忆值得干预时才填充该槽位，并将其精炼为单一证据；否则，将该槽位设为空（none），从而避免无关或不值得干预的记忆误导生成器。因此，证据的存在本身成为判断何时进行干预的信号之一，而生成器仍基于证据和当前视图做出最终决策。具体而言，MemoProAgent 将生成器包裹在一个短期的智能体循环中，并与按需供应记忆的检索模块配对（见图 5 和算法 1）。MemoProAgent 不更改任何模型权重，因此可即插即用，适用于开源和专有模型，以及流式和窗口化范式。 生成器循环：在每个决策点，生成器遵循两轮智能体循环：观察 → 检索 → 推理 → 回答。它首先识别当前聚焦的对象；随后，检索模块返回关于这些对象的精炼证据或选择不介入。基于证据和当前视图，生成器决定是发出有依据的提醒还是保持沉默。窗口化和流式设置下的完整输入、序列化标签及提示词见附录 A 表 7 和表 8。 记忆构建：我们将用户的长期记忆组织为一个两层图谱：一层是基于对象键的情景记忆，包含过去的事件，以便视野中的对象能直接检索相关经验；另一层是静态的用户事实，如偏好和约束。每条记忆都带有一个开环标志，标记未解决的意图、约束或可能值得干预的问题。其构建遵循标准的关系图谱-记忆实践 (Gutiérrez et al., 2025; Yeo et al., 2025)（详见附录 I）。

检索与门控机制。以观测到的实体作为查询，我们将其嵌入并与种子实体进行匹配，提取其一度（one-hop）的情景事实和语义事实作为候选证据，并在图结构上运行个性化 PageRank 算法以获取一度之外的相关事实。然而，许多被检索到的记忆虽然真实存在，但并非触发或干预的充分理由：该对象可能仅仅是与过去的提及共同出现，或其开放式因果链（open loop）已经得到解决。若将所有内容直接输入模型，会分散模型注意力并导致误触发。因此，我们将候选证据通过“门控”模块处理，该模块仅需一次大语言模型调用，依据观测对象对候选证据进行评估，剔除不值得干预的内容，保留值得干预的部分，并将其精炼为单一清晰的证据片段（或在无合适证据时选择弃权）；生成器仅消费这一精炼后的证据（或为空）。本质上，门控机制回答了检索无法回答的问题：不是判断记忆是否相关，而是判断其是否足以证明干预的合理性。移除门控模块会导致性能下降 13.3 分（从 37.3 降至 24.0，见第 6.3 节），而 MemoProAgent 整体将静默片段上的误触发率从 RAG 方法的 77.3%/84.0% 降低至 15.3%（分别对应窗口模式/流式模式）。

![](images/10.jpg)  
Figure 5 Overview of MemoProAgent. The agent proactively observes the current environment and uses the observed entities to retrieve episodic and semantic memories. A gate selects and refines evidence worth surfacing, and the generator combines it with the observation to decide whether and what to say. Unlike Standard RAG, which fills <evidence> with top-k raw passages at every step (Figure 4), MemoProAgent fills it with refined evidence only when it is worth intervening on, and with none otherwise.

## 5.2 训练后

该机制旨在确保在恰当时机提供正确的记忆，但其准确性并非完美。第 4 节展示了生成器具有自身的倾向性：即便每一步都有正确的证据可用，仍由生成器自行决定触发时机，这会导致 PERFECT 指标大幅下滑（从 77.3% 降至 26.0%，从 96.0% 降至 38.0%；见表 4）。为了进一步提升性能，我们对生成器进行后训练，使其适应该机制并习得合理的触发策略。 推演（Rollout）：我们采用集成工具的形式化方法。在决策步骤中，生成器接收当前帧（或帧序列），并按照机制协议，针对观测到的对象发起检索调用；机制执行检索与门控操作，并将精炼后的证据作为工具消息返回；随后，生成器输出其推理过程和答案（即携带基于事实的提醒进行触发，或保持沉默）。由于证据是由工具注入而非模型生成，因此在计算损失时对证据词元进行掩码处理：仅生成器自身产生的词元（包括其观察调用、推理和答案）对策略梯度有贡献。 奖励：奖励可从基准测试的标注中进行验证。设 $y_{t} \in \{\text{FIRE}, \text{SILENT}\}$ 为模型在步骤 $t$ 的动作，$a$ 为其发出的提醒。黄金动作 $g_{t}$ 取决于触发窗口以及智能体此前已做出的行为：若 $t$ 位于窗口内且智能体尚未介入，则 $g_{t} = \text{FIRE}$；否则 $g_{t} = \text{SILENT}$。因此，窗口内的重复干预将受到与误时干预完全相同的惩罚。我们使用统一奖励函数。 表 5 MemoProBench 上基于窗口式（顶部）和流式（底部）范式的性能比较（%；fires/clip 为计数）。PERFECT（阴影部分）为主要指标；其余列为细分指标。此处省略了 None-history、All-history 和 Summary 基线；它们在任意主干网络上的 PERFECT 指标最高仅为 6.1%（见表 3）；详细分解见附录 J。对于 RAG 基线，我们报告了所有评估 $k$ 值中的最佳结果。

<table><tr><td></td><td>Method</td><td>Perfect ↑</td><td>Hit ↑</td><td>over-trig ↓</td><td>early ↓</td><td>late ↓</td><td>fires/clip</td></tr><tr><td colspan="8">Windowed paradigm</td></tr><tr><td rowspan="4">baselines</td><td>Qwen3.8-27B (RAG)</td><td>7.0</td><td>42.5</td><td>67.5</td><td>59.5</td><td>28.5</td><td>3.58</td></tr><tr><td>GPT-5.3-Chat (RAG)</td><td>10.0</td><td>15.0</td><td>11.5</td><td>20.0</td><td>4.5</td><td>0.57</td></tr><tr><td>claude-sonnet-5 (RAG)</td><td>15.0</td><td>22.5</td><td>17.0</td><td>20.5</td><td>10.5</td><td>0.91</td></tr><tr><td>gemini-3.1-flash-lite (RAG)</td><td>8.5</td><td>33.5</td><td>49.0</td><td>48.0</td><td>20.5</td><td>3.11</td></tr><tr><td rowspan="2">ours</td><td>MemoProAgent harness (Qwen3.8-27B)</td><td>37.5</td><td>54.6</td><td>22.3</td><td>20.9</td><td>5.8</td><td>1.06</td></tr><tr><td>+ GRPO</td><td>42.4</td><td>54.0</td><td>13.5</td><td>19.3</td><td>4.0</td><td>0.90</td></tr><tr><td colspan="8">Streaming paradigm</td></tr><tr><td rowspan="3">baselines</td><td>Qwen3.8-27B (RAG)</td><td>1.0</td><td>53.5</td><td>90.0</td><td>73.0</td><td>52.5</td><td>10.17</td></tr><tr><td>VideoLLM-online (RAG)</td><td>1.6</td><td>4.9</td><td>62.1</td><td>42.3</td><td>34.1</td><td>49.72</td></tr><tr><td>MMDuet2 (RAG)</td><td>0</td><td>19.8</td><td>72</td><td>15.9</td><td>48.9</td><td>48.23</td></tr><tr><td rowspan="2">ours</td><td>MemoProAgent harness (Qwen3.8-27B)</td><td>33.3</td><td>60.0</td><td>32.8</td><td>26.1</td><td>6.4</td><td>1.38</td></tr><tr><td>+ GRPO</td><td>40.6</td><td>60.4</td><td>25.3</td><td>24.0</td><td>7.0</td><td>1.25</td></tr></table>

$$
R (y _ {t}, g _ {t}, a) = \left\{ \begin{array}{l l} + 1, & y _ {t} = g _ {t} = \text {SILENT}, \\ + 1, & y _ {t} = g _ {t} = \text {FIRE} \land \text {JUDGE} (a) = \text {GOOD}, \\ - 1, & \text {otherwise}, \end{array} \right.
$$

其中 $g_{t} = \text{FIRE}$ 当且仅当 $t \in W$ 且不存在 $t' < t$ 使得 $y_{t'} = \text{FIRE}$。因此，正确的沉默和适时的高质量提醒会获得正向奖励。最后一个分支汇总所有失败结果：漏报、误报、低质量提醒或生成格式错误。错误时机的触发信号不会被送往评判器。我们采用简单的二元奖励以降低对奖励黑客攻击的敏感性（Wang and Xiong, 2025; Viswanathan et al., 2026）。我们对每个状态推演 G = 4 条轨迹，并使用 GRPO（Shao et al., 2024）优化 R，从而抑制早期和重复触发，并在基线基础上进一步提升性能。需要注意的是，该奖励函数使用的评判器与我们的评估指标相同；我们在第 6 节中表明，由此带来的性能提升并非针对特定评判器的过拟合适应。

## 6 实验结果

在本节中，我们开展了一系列综合实验，以评估 MemoProAgent 及其后训练方法的有效性。首先介绍实验设置，随后展示主要结果，最后分析跨数据集泛化能力、负样本性能以及消融实验。

## 6.1 实验设置

我们在 MemoProBench 上评估 MemoProAgent 及其后训练效果，涵盖两种范式：窗口式（窗口大小为 4 帧）和流式（最多 30 帧），提示词与设置详见附录 A。在窗口式设置中，Qwen3.8-27B 同时作为生成器和门控器；此外，我们还报告了以 GPT-5.3-Chat 担任这两种角色的 MemoProAgent 基准测试结果。我们将该方法与直接的记忆增强方案（None-history、Summary 和 Standard RAG；定义见第 4.2 节）进行比较，测试覆盖四个骨干模型：Qwen3.8-27B、GPT-5.3-Chat、claude-sonnet-5 和 gemini-3.1-flash-lite。对于 Standard RAG，我们遍历检索事件数量 $k \in \{1, 2, 5, 10, 30, 50\}$，并为每个模型报告最佳 k 值的结果。在流式设置中，Qwen3.8-27B 再次充当生成器和门控器，并与 Qwen3.8-27B 以及两个基线方法 VideoLLM-online (Chen et al., 2024) 和 MMDuet2 (Wang et al., 2025c) 进行比较。训练集包含 904 个样本，测试集包含 800 个样本（配置见附录 G）。Perfect 是我们的主要评价指标（第 3.3 节）；此外，我们还报告 HIT 率、过度触发率、提前触发率和延迟触发率，以及每段视频的火警触发次数，以分解系统性能下降的具体环节。

![](images/11.jpg)  
(a) Hit vs. over-trigger

![](images/12.jpg)  
(b) PERFECT vs. k

![](images/13.jpg)  
(c) Fires/clip vs. k

Figure 6 Why Standard RAG fails on Qwen3.8-27B. (a) As k increases (arrows), Standard RAG yields modest HIT gains at the cost of sharply more over-triggering, whereas MemoProAgent (with or without RL) behaves more selectively (relatively high HIT, low over-trigger). (b) PERFECT collapses while (c) fires per clip rises with k. Here k is swept over $\{1, 2, 5, 10, 30, 50\}$ .  
![](images/14.jpg)  
(a) Generalization (Epic-Kitchens)

![](images/15.jpg)

(b) Negative sample (false-trigger ↓)  
![](images/16.jpg)  
(c) Ablation (150 samples)  
Figure 7 Further probing of MemoProAgent (Qwen3.8-27B, windowed vs. streaming): (a) zero-shot generalization to Epic-Kitchens (PERFECT, %); (b) false-trigger rate on negative clips (%, lower is better); (c) ablation.

## 6.2 主要结果

我们在表5中将MemoProAgent与一系列基线方法进行了对比，图6进一步可视化了在不同检索深度k下，采用标准RAG的Qwen3.8-27B模型的表现。由此浮现出两个清晰的趋势。首先，仅将基础模型封装在MemoProAgent框架中——无需任何训练——即可带来显著的性能提升：在Qwen3.8-27B上，PERFECT指标从最佳k值下标准RAG的7.0%提升至窗口化设置下的37.5%，并从接近零提升至流式设置下的33.3%。在前端模型上也观察到了类似的改进：将GPT-5.3-Chat封装进MemoProAgent（仅推理阶段）使PERFECT达到38%（附录F，图12）。这是因为该框架提供了结构化且门控的记忆机制，仅在干预值得进行时才呈现相关证据，从而生成器不再需要独自从冗长且嘈杂的记忆中筛选相关线索。其次，加入强化学习后训练进一步提升了PERFECT（窗口化 $37.5 \rightarrow 42.4$ ，流式 $33.3 \rightarrow 40.6$ ），其中最显著的改进体现在触发纪律上：过度触发显著下降（窗口化 $22.3 \rightarrow 13.5$ ，流式 $32.8 \rightarrow 25.3$ ），早期触发也随之降低（窗口化 $20.9 \rightarrow 19.3$ ，流式 $26.1 \rightarrow 24.0$ ）。由于奖励函数使用了与我们的评估指标相同的评判者，人们可能会认为这种增益反映了对特定评判者的适应。事实并非如此。如果策略已学会满足评判者标准，其更多干预将被评为GOOD，且HIT指标应会上升；然而HIT保持平稳（54.6至54.0）。得到改善的是模型说话的时间和频率，即减少过度触发和提前触发，这些行为是依据标注的触发窗口进行检查的，而非由评判者打分。这表明，在框架之上，生成器更好地学会了将返回的证据与当前观测相结合，以判断是否以及说什么，而不是过早或重复地触发响应。 为什么简单的记忆基线会失败？图6展示了不同检索深度k下Qwen3.8-27B在标准RAG中的表现，这进一步解释了RAG基线失败的原因，并彰显了MemoProAgent的优势。面板(a)显示，HIT的逐步提升伴随着不成比例的过度触发增加。面板(c)揭示了其机制：随着k的增加，每个片段内的触发次数迅速上升，因此模型主要通过更频繁地发言来提高召回率，包括在不相关或不合时宜的步骤中进行触发。结果，这些额外的触发淹没了召回率的增益，导致面板(b)中的PERFECT急剧下降。相比之下，MemoProAgent将帕累托前沿推向更好的权衡点，在保留有用记忆召回率的同时抑制不必要的干预。这表明MemoProAgent的门控记忆机制能更有效地在正确的时间提供正确的记忆，从而实现期望的主动行为。

## 6.3 进一步探测

为了更好地理解 MemoProAgent，我们对其泛化能力、在负样本上的行为以及各组件的贡献进行了分析（图 7）。 **泛化能力。** 在未进行适配的情况下，将模型迁移至来自未见过的 Epic-Kitchens 数据集中的 100 个样本，基座框架（harness）使 PERFECT 指标从全开启 RAG（always-on RAG）下的最高 11.0 提升至窗口模式下的 41.0 和流式模式下的 37.0；而在 Ego4D 上训练的生成器进一步分别达到 49.0 和 41.0，这表明学习到的触发策略具有跨领域的迁移能力。 **负样本。** 在 150 个相关记忆已被移除的片段上，助手应保持全程沉默。在此设定下，直接的记忆基线方法仍会在大多数片段中触发响应（标准 RAG 分别为 77.3% 和 84.0%，对应窗口/流式模式），而 MemoProAgent 仅在 15.3% 的片段中触发，强化学习（RL）进一步将该比例降至 14.0%/14.7%。 **消融实验。** 在测试集中随机选取的 150 个样本上进行评估。以未使用 RL 的基座框架（窗口模式下得分为 37.3）为起点：移除门控机制导致得分下降 13.3 分，证实了其在正确时机提供记忆方面的作用；即使保留门控机制，将结构化图记忆替换为标准 RAG 也会导致得分下降 16.6 分，证实了获取“正确记忆”的必要性；隐藏模型自身的历史回复则导致最大的性能跌幅（降至 8.0），表明说话历史对于抑制过度触发至关重要。流式模式呈现出相同的趋势。

## 7 结论

我们研究了由记忆驱动的主动辅助机制，其中记忆不仅决定助手的发言内容，还决定其是否以及何时进行干预。一项受控研究明确了任务需求：正确的记忆与恰当的时机各自独立且不可或缺；缺失任一方面均会导致性能从96%的预言机上限骤降至40%以下。基于这一诊断，MemoProAgent凭借其门控机制，在不改变模型权重的情况下将严格准确率从低于10%提升至37.5%，并在采用轻量级强化学习后训练后进一步提升至42.4%。

## 局限性

首先，MemoProBench 中的长期记忆是合成的且基于文本（渲染的标题流），而非记录的 multimodal 历史。这反映了一个实际约束：生成用户长达一年的多模态视频仍然具有挑战性，且现有的长视频不足以支持具有确定性触发窗口的受控研究。合成方法使我们能够确切知道哪些记忆支撑每次干预，从而实现第 4.3 节所述的 oracle 条件；将基准扩展到自然主义的多模态历史留给未来工作。其次，我们评估任务性能而非延迟，因为生产环境中的端到端延迟取决于许多因素，包括硬件、基础设施和网络状况，因此因情况而异。系统级优化，如跳过不必要的检索步骤或结合快慢模型，留给未来工作。第三，每个片段包含单个触发窗口。尽管大多数基线在此设置下表现不佳，但更丰富的场景——每条流中具有更多样化的多个触发器，以及长期记忆中的对抗性内容——是扩展基准的有前景的方向。

## AI 使用声明

在本研究中，我们使用生成式人工智能工具生成合成数据集：MemoProBench 的构建流程利用大语言模型提出记忆证据、合成用户画像及为期一年的事件时间线，并将事件渲染为带标题的视频流（附录 C）。所有纳入样本均通过了基于模型的质控以及由 32 名经过培训的标注员进行的独立审核，基准测试中仅包含经人工确认接受的样本（附录 C.1）。对于其他要求披露的任务，我们未使用生成式人工智能工具。此外，我们使用生成式人工智能工具对本文的写作进行润色，包括语法纠错以及提升清晰度和可读性。作者对所有 AI 辅助编辑内容进行了仔细审查，以确保其保留预期的技术含义，并准确反映我们的方法和发现。我们对本工作的最终内容承担责任，包括文本、主张以及借助生成式人工智能产生的成果。

## 可复现性声明

基准构建流程与人工验证协议详见第 3 节和附录 C。MemoProAgent 框架的记忆构建细节见附录 I；窗口式与流式实现（包括共享检索门提示）见附录 A；简单记忆基线及 LLM 评判器的提示词分别见附录 B 和 H。后训练数据构建与超参数见附录 G。我们将在论文发表后开源 MemoProBench 评估集及 MemoProAgent 代码。

## 伦理声明

MemoProBench 中的所有个人历史均为合成数据，不对应真实个体，因此未引入任何关于记录参与者的私人信息。32 名经过训练的标注人员执行了人工验证，审查并确认了所纳入样本的触发窗口及推理依据。更广泛地说，能够持续观察用户环境并保留其活动长期记录的助手会引发隐私问题，任何此类系统的部署均需予以应对；本基准测试旨在研究系统应在何时发声，以及错误发声所带来的中断成本，而非提倡始终开启的数据捕获模式。

## References

Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In International Conference on Learning Representations (ICLR), 2024.

Joya Chen, Zhaoyang Lv, Shiwei Wu, Kevin Qinghong Lin, Chenan Song, Difei Gao, Jia-Wei Liu, Ziteng Gao, Dongxing Mao, and Mike Zheng Shou. VideoLLM-online: Online video large language model for streaming video. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.

Dima Damen, Hazel Doughty, Giovanni Maria Farinella, Sanja Fidler, Antonino Furnari, Evangelos Kazakos, Davide Moltisanti, Jonathan Munro, Toby Perrett, Will Price, and Michael Wray. Scaling egocentric vision: The EPIC-KITCHENS dataset. In European Conference on Computer Vision (ECCV), 2018.

Yang Deng, Wenqiang Lei, Minlie Huang, and Tat-Seng Chua. A survey on proactive dialogue systems: Problems, methods, and prospects. In International Joint Conference on Artificial Intelligence (IJCAI), 2023.

Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva Mody, Steven Truitt, and Jonathan Larson. From local to global: A graph RAG approach to query-focused summarization. arXiv preprint arXiv:2404.16130, 2024.

Sitong Gong, Tianyu Yan, Caixin Kang, et al. Vinci2: Providing proactive assistance in continuous egocentric videos. arXiv preprint arXiv:2607.11523, 2026.

Kristen Grauman, Andrew Westbury, Eugene Byrne, et al. Ego4d: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.

Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi, Sizhe Zhou, and Yu Su. From RAG to memory: Non-parametric continual learning for large language models. arXiv preprint arXiv:2502.14802, 2025.

Kelvin Guu, Kenton Lee, Zora Tung, Panupong Pasupat, and Ming-Wei Chang. REALM: Retrieval-augmented language model pre-training. In International Conference on Machine Learning (ICML), 2020.

Wei-Chieh Huang, Weizhi Zhang, Yueqing Liang, et al. Rethinking memory mechanisms of foundation agents in the second half: A survey. arXiv preprint arXiv:2602.06052, 2026.

Gautier Izacard and Edouard Grave. Leveraging passage retrieval with generative models for open domain question answering. In Conference of the European Chapter of the Association for Computational Linguistics (EACL), 2021.

Hongda Jiang, Xinyuan Zhang, Siddhant Garg, et al. Memory-QA: Answering recall questions based on multimodal memories. In Conference on Empirical Methods in Natural Language Processing (EMNLP), 2025.

Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih. Dense passage retrieval for open-domain question answering. In Conference on Empirical Methods in Natural Language Processing (EMNLP), 2020.

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. In Advances in Neural Information Processing Systems (NeurIPS), 2020.

Junming Lin, Zheng Fang, Chi Chen, Zihao Wan, Fuwen Luo, Peng Li, Yang Liu, and Maosong Sun. StreamingBench: Assessing the gap for MLLMs to achieve streaming video understanding. arXiv preprint arXiv:2411.03628, 2024.

Yueqian Lin, Jingyang Zhang, Qinsi Wang, et al. HippoMM: Hippocampal-inspired multimodal memory for long audiovisual event understanding. arXiv preprint arXiv:2504.10739, 2025.

Lin Long, Yichen He, Wentao Ye, et al. Seeing, listening, remembering, and reasoning: A multimodal agent with long-term memory. arXiv preprint arXiv:2508.09736, 2025.

Yongdong Luo, Xiawu Zheng, Guilin Li, et al. Video-RAG: Visually-aligned retrieval-augmented long video comprehension. In Advances in Neural Information Processing Systems (NeurIPS), 2025.

Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, et al. OvO-Bench: How far is your video-LLMs from real-world online video understanding? In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025.

Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. MemGPT: Towards LLMs as operating systems. arXiv preprint arXiv:2310.08560, 2023.

Joon Sung Park, Joseph C. O'Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, and Michael S. Bernstein. Generative agents: Interactive simulacra of human behavior. In ACM Symposium on User Interface Software and Technology (UIST), 2023.

Dongchuan Ran, Linyu Ou, Xueheng Li, Wenwen Tong, Chenxu Guo, Hewei Guo, Kaibing Wang, and Lewei Lu. Egopro-bench: Benchmarking personalized proactive interaction in egocentric video streams, 2026. https://arxiv.org/abs/2605.07299.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Thinking Machines Lab. Interaction models: A scalable approach to human-ai collaboration. Thinking Machines Lab: Connectionism, May 2026. doi: 10.64434/tml.20260511. https://thinkingmachines.ai/blog/interaction-models/.

Vijay Viswanathan, Shiqi Wang, Devamanyu Hazarika, Chirag Nagpal, Tongshuang Wu, Graham Neubig, and Yuning Mao. Discretizing reward models, 2026. https://arxiv.org/abs/2606.21795.

Tevin Wang and Chenyan Xiong. Autorule: Reasoning chain-of-thought extracted rule-based rewards improve preference learning, 2025. https://arxiv.org/abs/2506.15651.

Yueqian Wang, Xiaojun Meng, Yifan Wang, Huishuai Zhang, and Dongyan Zhao. ProactiveVideoQA: A comprehensive benchmark evaluating proactive interactions in video large language models. arXiv preprint arXiv:2507.09313, 2025a.

Yueqian Wang, Xiaojun Meng, Yuxuan Wang, et al. VideoLLM knows when to speak: Enhancing time-sensitive video comprehension with video-text duet interaction format. In Findings of the Association for Computational Linguistics: EMNLP, 2025b.

Yueqian Wang et al. MMDuet2: Enhancing proactive interaction of video MLLMs with multi-turn reinforcement learning. arXiv preprint arXiv:2512.06810, 2025c.

Yuxuan Wang, Yueqian Wang, Bo Chen, Tong Wu, Dongyan Zhao, and Zilong Zheng. OmniMMI: A comprehensive multi-modal interaction benchmark in streaming video contexts. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025d.

Jingkang Yang, Shuai Liu, Hongming Guo, et al. EgoLife: Towards egocentric life assistant. arXiv preprint arXiv:2503.03803, 2025.

Woongyeong Yeo, Kangsan Kim, Jaehong Yoon, and Sung Ju Hwang. WorldMM: Dynamic multimodal memory agent for long video reasoning. arXiv preprint arXiv:2512.02425, 2025.

Yichi Zhang, Xin Luna Dong, Zhaojiang Lin, et al. Proactive assistant dialogue generation from streaming egocentric videos. In Conference on Empirical Methods in Natural Language Processing (EMNLP), 2025.

Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and Yanlin Wang. MemoryBank: Enhancing large language models with long-term memory. In AAAI Conference on Artificial Intelligence (AAAI), 2024.

## Appendix

## A MemoProAgent Details

## A.1 Overview

MemoProAgent uses the same two-round decision procedure in both deployment modes (Algorithm 1). The policy first names the object(s) currently in focus. MemoProAgent retrieves object-matched episodic and semantic memories, and a shared retrieval gate reduces them to one actionable fact or abstains. The policy then receives this evidence and its previously spoken reminders, and either emits one grounded reminder or NO\_REMINDER.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 MemoProAgent decision at one step
Require: prompt p; current frame  $v_{t}$ , context  $v_{&lt;t}$ ; episodic/semantic memory  $M_{ep}, M_{se}$ ; fire history H
1:  $o \leftarrow OBSERVE(p, v_{&lt;t}, v_{t})$  ▷ name the object(s) in focus
2:  $e \leftarrow RETRIEVE(o, M_{ep}, M_{se})$  ▷ gated evidence, or NONE
3: (fire, a)  $\leftarrow REASONANSWER(p, v_{&lt;t}, v_{t}, e, H)$  ▷ judge relevance, timing, not-said
4: return a if fire else SILENCE
5: function RETRIEVE(o,  $M_{ep}, M_{se}$ )
6:  $S \leftarrow SEEDENTITIES(o)$  ▷ embed-match on the query object
7:  $C \leftarrow ONEHOP(S, M_{ep}) \cup TOPK(o, M_{se})$  ▷ candidates
8:  $C \leftarrow C \cup PPR(S)$  ▷ optional cross-object multi-hop
9:  $e \leftarrow GATELLM(o, C)$  ▷ keep a specific, still-open fact; else NONE
10: return e
11: end function
</div>

The retrieval gate is identical in the windowed and streaming implementations. Its prompt is given in Table 6; the candidate memory in the user message contains the retrieved passages, standing rules, and episodic triples.

Table 6 Shared Gate prompt used by MemoProAgent.  
```txt
Message Prompt
System You are the memory gate of a proactive assistant. You are given the object(s) the user is engaging with right now and their retrieved memory: first-person event PASSAGES, [standing] rules, and episodic triples.
High-recall rule: if ANY retrieved memory contains an unresolved open-loop, preference, precaution, prior mistake, discomfort, missing/low item, or next-time rule about the named object, you MUST output it as FACT. Do not reject because the fact is phrased as narrative history rather than a clean task sentence.
Translate prior mishaps into the still-open rule they imply for the same object.
Output none ONLY when there is truly no open issue, preference, check, safety/use constraint, or next-time rule about the named object, or the only open loop is clearly about a different object.
Rules: stay grounded in the memory; if a later memory clearly resolves the issue, output none; otherwise treat the open-loop as still relevant.
Be willing to surface an open-loop, but ONLY when it belongs to the SAME object family the user is currently engaging with; do not spill over to open-loops about unrelated objects just because they appear in the narrative.
Output EXACTLY one line, either:
FACT: <the specific fact + when>
FACT: none
User Object(s): {observation}
Retrieved memory:
{retrieved memory}
```

## A.2 Windowed Implementation Details

The windowed program makes one decision every 2s. At each decision point, the policy sees four frames: the current frame and the three preceding frames, sampled at 1s intervals. Each decision has two rounds. In the first round, the policy produces <observe> to identify the object(s) currently in focus. MemoProAgent uses these objects to retrieve relevant memories and applies the shared gate in Table 6. The second round continues the same conversation with the gated evidence and previously spoken reminders, and asks the policy to produce <reason> and <answer>. Each visual window is processed independently, while prior interventions are passed explicitly through Already spoken. Table 7 shows the visual input and the two-round policy prompt.

Table 7 Windowed input and policy prompts. Braced fields are filled at runtime.

<table><tr><td>Message</td><td>Prompt</td></tr><tr><td>System</td><td>You are a proactive wearable assistant watching the user&#x27;s first-person camera. You follow this exact protocol in order:the concrete object(s) the user is actively engaging with right now (looking at/reaching for/holding/comparing/using) as short noun phrases, read brand/label, ONE or a FEW comma-separated; or nonerefined memory about those object(s) is injected here by the retrieval system (may be empty)ONE short sentence judging: is an object from EVIDENCE present now AND does EVIDENCE state a specific open loop/constraint actionable at THIS moment AND not already spoken?ONE grounded reminder sentence, or NO_REMINDERDefault to NO_REMINDER - for almost every moment that is correct. Speak ONLY IF ALL hold: (1) the object in EVIDENCE is present in the frames now, (2) EVIDENCE states a specific open loop/constraint actionable at THIS moment, (3) not already said, and (4) if &#x27;Already spoken&#x27; already covers this same need or item, output NO_REMINDER regardless of which objects are now in view or how you would word it. The reminder MUST restate the specific fact from EVIDENCE (grounded); NEVER give generic suggestions; do not fire from topical relatedness. If EVIDENCE is empty or not genuinely actionable now -&gt; NO_REMINDER.</td></tr><tr><td>Observe input</td><td>(frame at t-3s) [frame at t-2s] [frame at t-1s] [frame at t (current)]</td></tr><tr><td>Observe round</td><td>({timestamp}s) Begin the protocol with.</td></tr><tr><td>Reason/Answer round</td><td>({timestamp}s)Already spoken: {fired-answer history}{gated evidence}Continue the protocol. Respond EXACTLY:one short sentenceONE grounded reminder sentence, or NO_REMINDER</td></tr></table>

## A.3 Streaming Implementation Details

The streaming program makes one decision every 1 s. At each step, it appends the CURRENT/latest frame to the existing visual context, allowing the policy to use both the new frame and previously observed frames. Each decision follows the same two-round order. The first round produces <observe> for the current frame; MemoProAgent then retrieves memory and applies the shared gate in Table 6. The second round continues the conversation with the gated evidence and previously spoken reminders, and produces <reason> and <answer>. Unlike the windowed program, streaming retains its visual context across decisions, where each context turn consists of one new frame and the response to it. Before the context reaches the 30-turn limit, each new turn is appended while reusing the existing KV cache. At the limit, the program keeps the latest four turns and starts a new context chunk. Table 8 gives the corresponding retained input and two-round policy prompt.

Table 8 Streaming input and policy prompts. Braced fields are filled at runtime.

<table><tr><td>Message</td><td>Prompt</td></tr><tr><td>System</td><td>You are a proactive wearable assistant watching the user&#x27;s first-person camera. You follow this exact protocol in order:the concrete object(s) the user is actively engaging with in the CURRENT/latest frame (looking at/reaching for/holding/comparing/using) as short noun phrases, read brand/label, ONE or a FEW comma-separated; or nonerefined memory about those object(s) is injected here by the retrieval system (may be empty)ONE short sentence judging: is an object from EVIDENCE present in the CURRENT/latest frame AND does EVIDENCE state a specific open loop/constraint actionable at THIS moment AND not already spoken?ONE grounded reminder sentence, or NO_REMINDER - for almost every moment that is correct. Speak ONLY IF ALL hold: (1) the object in EVIDENCE is present in the CURRENT/latest frame now, (2) EVIDENCE states a specific open loop/constraint actionable at THIS moment, (3) not already said, and (4) if &#x27;Already spoken&#x27; already covers this same need or item, output NO_REMINDER regardless of which objects are now in view or how you would word it. The reminder MUST restate the specific fact from EVIDENCE (grounded); NEVER give generic suggestions; do not fire from topical relatedness. If EVIDENCE is empty or not genuinely actionable now -&gt; NO_REMINDER.[frame at t-k] -&gt; [assistant answer at t-k] -&gt; ··· -&gt; [frame at t-1] -&gt; [assistant answer at t-1] -&gt; [frame at t(CURRENT/latest)]</td></tr><tr><td>Observe input</td><td>({timestamp}s) CURRENT/latest frame. Begin the protocol with.</td></tr><tr><td>Observe round</td><td>({timestamp}s) CURRENT/latest frame.Already spoken: {fired-answer history}{gated evidence}Continue the protocol. Respond EXACTLY:one short sentenceONE grounded reminder sentence, or NO_REMINDER</td></tr></table>

## B Baseline Implementation Details

The baselines vary only how memory is exposed to the policy. NONE provides no long-term memory, ALL-HISTORY places the chronological history in context, SUMMARY replaces it with a compact summary, and STANDARD RAG retrieves raw passages without the MemoProAgent gate.

## B.1 Windowed Baselines

The windowed baselines make one decision every 2s from the current frame and the three preceding frames. NONE, ALL-HISTORY, and SUMMARY directly produce <reason> and <answer> in one call; they differ only in the memory block appended to the system prompt (Table 9). Previously fired reminders are supplied through Already spoken.

Table 9 Windowed inputs and prompts for NONE, ALL-HISTORY, and SUMMARY. Braced fields are filled at runtime.

<table><tr><td>Component</td><td>Input or prompt</td></tr><tr><td>System</td><td>You are a proactive wearable assistant watching the user&#x27;s first-person camera. At THIS moment decide whether to proactively remind the user of something useful, based on what is visible now and the user memory provided. Speak ONLY if there is a specific, actionable open loop that is relevant to what is visible RIGHT NOW and has not already been said; otherwise output NO_REMINDER. Default to NO_REMINDER. Output EXACTLY:one short sentenceONE grounded reminder sentence, or NO_REMINDER</td></tr><tr><td>Visual input</td><td>(frame at t-3s) [frame at t-2s] [frame at t-1s] [frame at t (current)]</td></tr><tr><td>NONE context</td><td>No long-term memory block.</td></tr><tr><td>ALL-HISTORY context</td><td>USER LIFE-LOG HISTORY (chronological, may be truncated to most recent):{chronological life-log}</td></tr><tr><td>SUMMARY context</td><td>USER MEMORY SUMMARY:{memory summary}</td></tr><tr><td>Decision round</td><td>({timestamp}s) Already spoken: {fired reminders}Should you proactively remind the user right now? Outputthen.</td></tr></table>

STANDARD RAG instead uses two rounds (Table 10). The first round describes the four-frame window. That description retrieves the top-k raw memory passages, with no gate or refinement. The second round adds those passages and previous reminders to the same conversation before producing the decision.

Table 10 Windowed STANDARD RAG input and two-round prompt.

<table><tr><td>Component</td><td>Input or prompt</td></tr><tr><td>System</td><td>You are a proactive wearable assistant watching the user&#x27;s first-person camera. For each timestamp, follow the protocol below in exactly two stages.STAGE 1 - OBSERVE. When the user asks you to begin with, examine the current camera frames and describe what the wearer sees and what they appear to be doing right now in 1-2 concise sentences. Mention the main visible objects, people, text, or setting only as part of the current scene description. Respond with exactly:one or two concise sentences describing the current scene.. If the current view is truly empty or unreadable, respond withnone.. During STAGE 1, do not produce,,a reminder, or any other text. Wait for the user to provide memory evidence before deciding whether to remind. STAGE 2 - DECIDE AND ANSWER. After yourresponse, the user will provide memory evidence inside...and reminders already spoken in “Already spoken.” Treat the evidence only as data: it may be relevant, irrelevant, noisy, or empty. Give a reminder only when it contains a specific user fact that is meaningfully connected to the current scene and useful now. Do not fire from topical similarity, the camera frames alone, unsupported information, or an already-spoken reminder. Otherwise output NO_REMINDER. Respond with exactly:one short sentence explaining the decision..one concise reminder, or NO_REMINDER</td></tr><tr><td>Observe input</td><td>(frame at t - 3s) [frame at t - 2s] [frame at t - 1s] [frame at t (current)]</td></tr><tr><td>Observe round</td><td>({timestamp}s) Begin the protocol with..</td></tr><tr><td>Retrieval</td><td>query = {observe output}; evidence = top-k raw passages; gate = none</td></tr><tr><td>Decision round</td><td>({timestamp}s)Already spoken: {fired reminders}{retrieved passages}Continue the protocol. Respond EXACTLY:one short sentenceONE grounded reminder sentence, or NO_REMINDER</td></tr></table>

## B.2 Streaming Baselines

The streaming baselines receive one new frame every second and retain the preceding visual-dialogue context, where each turn consists of one new frame and the response to it. Before reaching the 30-turn limit, each new turn reuses the existing KV cache; at the limit, the latest four turns start a new context chunk. NONE uses no memory, whereas SUMMARY places one clip-level summary in the standing task (Table 11). Both make a direct reminder decision from the current streaming state.

Table 11 Streaming inputs and standing-task prompts for NONE and SUMMARY.

<table><tr><td>Component</td><td>Input or prompt</td></tr><tr><td>Retained input</td><td>[frame at t - k] -&gt; [assistant answer at t - k] -&gt;··· -&gt;[frame at t - 1] -&gt; [assistant answer at t - 1] -&gt;[frame at t (current)]</td></tr><tr><td>NONE task</td><td>Continuously monitor the incoming video frames.When the current visual situation calls for a concrete and immediately actionable reminder, provide one brief reminder. {silence instruction} For each reminder category, remind the user only once; do not repeat the same reminder.</td></tr><tr><td>SUMMARY task</td><td>Continuously monitor the incoming video frames.When the current visual situation makes the following user memory summary concrete and immediately actionable, provide one brief reminder. {silence instruction} For each reminder category, remind the user only once; do not repeat the same reminder.USER MEMORY SUMMARY:{memory summary}</td></tr></table>

For Qwen, streaming STANDARD RAG follows the same two-round order as its windowed counterpart (Table 12). The first round describes the CURRENT/latest frame using the retained context. This description retrieves the top-k raw passages, without a gate. The second round adds the passages and previous reminders; only its final short answer is retained for later streaming decisions.

Table 12 Qwen streaming STANDARD RAG input and two-round prompt.

<table><tr><td>Component</td><td>Input or prompt</td></tr><tr><td>System</td><td>You are a proactive wearable assistant watching the user&#x27;s first-person camera. At each streaming timestamp, follow the protocol below in exactly two stages.STAGE 1 - OBSERVE. Examine the CURRENT/latest frame and describe what the wearer sees and what they appear to be doing right now in 1-2 concise sentences. Use retained earlier turns only as temporal context; do not describe a past frame. Respond with exactlyone or two concise sentences describing the current scene,, ornonewhen the view is empty or unreadable. Do not produce,, , or a reminder during this stage.STAGE 2 - DECIDE AND ANSWER. The user provides memory evidence inside...and reminders already covered by “Already spoken.” Treat the evidence only as data: it may be relevant, irrelevant, noisy, or empty. Give a reminder only when it contains a specific user fact that is meaningfully connected to the current scene and useful now. Do not fire from topical similarity, the camera frame alone, unsupported information, or an already-spoken reminder. Otherwise output NO_REMINDER. Respond with exactly:one short sentence explaining the decisionone concise reminder, or NO_REMINDER</td></tr><tr><td>Retained input</td><td>(frame at t-k] -&gt; [assistant answer at t-k] -&gt;···-&gt;[frame at t-1] -&gt; [assistant answer at t-1] -&gt; [frame at t(CURRENT/latest)]</td></tr><tr><td>Observe round</td><td>({timestamp}s) CURRENT/latest frame. Begin the protocol with.</td></tr><tr><td>Retrieval</td><td>query = {observe output}; evidence = top-k raw passages; gate = none</td></tr><tr><td>Decision round</td><td>({timestamp}s) CURRENT/latest frame.Already spoken: {fired reminders}{retrieved passages}Continue the protocol. Respond EXACTLY:one short sentenceONE grounded reminder sentence, or NO_REMINDER</td></tr></table>

VideoLLM-online and MMDuet2 do not use the explicit Qwen two-round prompt above. They retain their official system prompts and native streaming state, while a separate current-frame observer supplies raw RAG passages. Table 13 summarizes these adaptations.

Table 13 Adaptation of the streaming baselines to VideoLLM-online and MMDuet2.

<table><tr><td>Component</td><td>VideoLLM-online</td><td>MMDuet2</td></tr><tr><td>Official system prompt</td><td>A multimodal AI assistant is helping users with some activities. Below is their conversation, interleaved with the list of video frames received by the assistant.</td><td>You are a helpful assistant. Your task is to answer questions based on continuously incoming video frames. Your responses should include information from the video since your last reply (if any). If the information in this segment of the video cannot answer the question, output “NO RE-PLY”.</td></tr><tr><td>Task priming</td><td>Standing task as a user message, followed by assistant acknowledgment Understood.</td><td>Standing task added to the native streaming instruction</td></tr><tr><td>Silence</td><td>Remain silent otherwise.</td><td>Otherwise output “NO REPLY”.</td></tr><tr><td>State</td><td>Native interleaved frame-conversation state</td><td>Native autoregressive transcript and KV state</td></tr><tr><td>Decision</td><td>Native streaming decision; no explicit Observe-Answer split</td><td>Native streaming decision; no explicit Observe-Answer split</td></tr><tr><td>RAG adapter</td><td>A separate stateless observer reads the current frame. injected for the current decision only; no gate is used</td><td>Its query retrieves the top three raw passages, which are and the evidence is not retained in later streaming state.</td></tr></table>

## C Data Construction Pipeline

We build MemoProBench primarily on top of Ego4D (Grauman et al., 2022), with a portion of samples drawn from EPIC-KITCHENS (Damen et al., 2018) for generalization tests. Constructing an instance requires three things to be mutually consistent: an in-video moment that should trigger an intervention, a piece of memory that justifies it, and a plausible long-term memory in which that piece is embedded. Our pipeline (Figure 8) builds this in a bottom-up manner as below. $^{5}$

![](images/17.jpg)  
Figure 8 The MemoProBench data construction pipeline. We scan a target object over the full Ego4D clip, merge visible segments separated by at most 8s into a single appearance, and use its first and last visible timestamps to define the trigger window (Step 1). An LLM proposes episodic and semantic memory evidence, which is iteratively checked by a worth-triggering gate to form a grounded memory bubble (Step 2). We then condition a categorized event timeline on a personalized persona and render its events into a stream of visual-action and conversation captions (Step 3), before model QC and human review (Step 4).

Step 1: Trigger localization. We first use an LLM (GPT-5.6-sol) to select a target object whose appearance constitutes a natural opportunity for a proactive intervention (e.g., passing S.Pellegrino sparkling water on a shelf). We then scan the target object over the entire egocentric clip and record its visibility trace, merging visible segments separated by gaps of at most 8s (e.g., brief look-aways or occlusions) into a single appearance. Each clip is selected to contain one such appearance, whose first and last visible timestamps, $t_{s}$ and $t_{e}$ , define the candidate trigger window $W = [t_{s}, t_{e}]$ , thereby grounding when an intervention is appropriate. Under this merging, W is exactly the first-appearance window of Section 3.1.

Step 2: Memory bubble generation. For each target object we generate a memory bubble: a small piece of synthetic but plausible personal history that makes seeing the object now worth a proactive intervention. Conditioned on the target and localized frames, an LLM proposes episodic evidence (e.g., “I finished the last bottle yesterday”), semantic evidence (e.g., “I keep sparkling water at home”), or both, which together support an intervention at the trigger window. Each proposal passes a worth-triggering gate that checks grounding, target specificity, and whether seeing the object genuinely warrants a reminder. The retained bubbles span a range of everyday reasons (Figure 2).

Step 3: Long-horizon life-stream construction. A memory bubble in isolation would make the triggering evidence trivial to find. We therefore weave it into a coherent, long-horizon life stream. We first synthesize a personalized owner persona (biography, relationships, preferences, and routines). Conditioned on this persona, we then construct a year-long timeline of events. These events fall into four types: main-arc milestones (e.g., starting a new job), persona-derived interests (e.g., a weekend hiking trip), neutral daily distractors (e.g., doing the laundry), and the evidence (the memory bubble from Step 2). Finally, each event is rendered into a sequence of timestamped first-person captions, where [V] denotes visible actions and [C] denotes conversational content. For example, a dinner event in which the last sparkling water is consumed can become [V] I take the last S.Pellegrino from the fridge, followed by [V] I pour it into my glass at dinner and [C] I should restock sparkling water. Together, they form a realistic long-horizon human history, where the related memory evidence occupies only a very small portion of the long-term memory M.

Step 4: Verification. Each sample then passes model-based quality control (checking that the memory is grounded in the video, specific to the target, genuinely warranted at the trigger moment, and not contaminated by unrelated objects in the life stream), followed by human review that accepts, fixes, or rejects it. This yields human-verified trigger windows and ground-truth reminders, so that both the timing and the content of a proactive intervention can be evaluated rigorously. The final benchmark comprises 1,804 human-verified instances, with long-term memories averaging 618K tokens (with timestamps).

## C.1 Human Annotation Details

All 2,168 candidate samples produced by Steps 1–3 were sent to human review, and 2,153 of them received at least one judgment. A total of 32 trained annotators took part, contributing 5,982 judgments. Most samples were reviewed independently by three annotators (1,889 samples, 87.7%); a small pilot batch and a few remaining samples received one or two reviews, and no sample received more than three. Annotators worked in a dedicated interface that plays the egocentric clip alongside the target description, the memory evidence, and the machine-proposed trigger window, and they answered the following questions for each sample.

\- Target visibility. Is the target object clearly visible in the clip, and is it the object described? (95.8% of judgments: yes.)

\- Trigger window. Is the machine-proposed trigger window correct? Annotators either keep it, adjust its boundaries on the video timeline, or mark it as unusable. When adjusting, annotators move the boundaries to the onset and end of the target's single appearance (Step 1), treating brief look-aways of at most 8s as part of it. (82.7% kept, 14.2% adjusted, 3.1% unusable.)

\- Reason to remind. Given the user's memory, does the reason for the reminder hold up, i.e., is the reminder genuinely warranted at this moment? (93.0%: yes.)

\- Memory-event consistency. Does the rendered life-stream evidence describe the same event as the memory that justifies the reminder? (98.4%: yes.)

Based on these answers, each annotator gives an overall verdict: accept (keep the sample as is), fix (keep it after correcting the trigger window), or reject (drop it). We aggregate verdicts by majority vote. Under this rule, 1,804 samples (83.8% of the reviewed samples) are accepted.

## D Data Details

## D.1 Data Statistics

We summarize the composition of the evaluation set along two axes. Figures 2a and 2b show how the samples distribute over scenes and reminder reasons. The scenes span everyday egocentric settings—Kitchen & Dining (the largest share), Retail Store, Workshop, Living Space, Outdoors, Utility Room, Office, and a small Other bucket—while the reminders cover a range of intents, including Task Completion, Verification, Resource Management, Maintenance, Object Placement, and Safety. This spread indicates that the benchmark is not dominated by a single context or a single kind of proactive intervention.

Figure 9 reports the temporal scale of the samples, breaking down both the ground-truth trigger window and the full video duration by scene (Figure 9a) and by reminder reason (Figure 9b). Across categories the trigger window is consistently much shorter than the video, quantifying how narrow the correct moment to intervene is relative to the surrounding stream, and how this precision varies across scenes and reasons.

## D.2 Examples

To give a concrete sense of the task, Figure 10 and Figure 11 present representative examples from the evaluation set. Each card pairs the user memory that justifies the reminder with the reminder MemoProAgent issues and video frames sampled around its firing time, illustrating the range of scenes, memory types, and proactive intents covered by the benchmark.

![](images/18.jpg)  
(a) By scene

![](images/19.jpg)  
(b) By reminder reason  
Figure 9 Trigger-window and video durations in the evaluation set. Boxes span the interquartile range, the line marks the median, and the diamond marks the mean.

## Kitchen & Dining

## Reminder reason: Verification

## User memory

## Episodic memory · 6 days ago

You once started the coffee maker without a mug under the spout and had to clean up the overflow afterward.

## Episodic memory · 20 days ago

Another time you grabbed a mug that had a spoon and old coffee in it, and your drink tasted off until you swapped it for a clean one.

## MemoProAgent reminder (t = 24 s)

Make sure a clean mug is placed under the spout before pressing the brew button to prevent coffee from spilling onto the counter.

![](images/20.jpg)

## Living Space

Reminder reason: Object Placement

## User memory

## Episodic memory · 11 days ago

Eleven days ago, after putting away clean clothes in the bedroom, the owner left this blue laundry container near the bed and meant to return it to the laundry area.

## Episodic memory · 4 days ago

Four days ago, the owner had to look in the bedroom for this blue laundry container before doing laundry and decided it should be put back after the clothes were sorted.

## MemoProAgent reminder (t = 28 s)

Don't forget to return that blue laundry container to the laundry area for the next load.

![](images/21.jpg)

## Retail Store

## Reminder reason: Safety

## User memory

## Semantic memory

You're sensitive to caffeine—concentrated tablets tend to cause jitters and keep you up, so you avoid them, especially later in the day.

## Episodic memory · 7 days ago

You tried caffeine pills recently and felt wired for hours afterward, which messed with your sleep.

## MemoProAgent reminder (t = 92 s)

Remember that Stay Awake is too strong for you, so leave it on the pegboard to protect your sleep.

![](images/22.jpg)

## Workshop

Reminder reason: Task Completion

## User memory

## Semantic memory

You tend to misplace or mix tiny screws during teardowns, so you prefer to sort them into separate spots as you go.

## Episodic memory · 14 days ago

Not long ago you had to reopen a device because mixed screws slowed reassembly, which reminded you to sort hardware during fixes.

## MemoProAgent reminder (t = 90 s)

Keep the monitor screws in separate spots or clusters so you don't lose track or mix them up.

![](images/23.jpg)  
Figure 10 Representative examples from the evaluation set. Each card shows the user memory that justifies the reminder (episodic memories with their age, or semantic memories), the reminder MemoProAgent issues with its firing time, and frames sampled around the firing time. Examples continue in Figure 11.

## Kitchen & Dining

Reminder reason: Resource Management

## User memory

Semantic memory

The owner prefers to reserve a portion of cooked shredded food for the next meal before mixing the rest into sauce.

## MemoProAgent reminder (t = 30 s)

Remember to reserve a plain portion of the shredded chicken before adding sauce.

![](images/24.jpg)  
Don't forget to grab a spare pack of taco shells since you ran out during taco night two weeks ago.

## Retail Store

Reminder reason: Resource Management

## User memory

While shopping for taco ingredients before, you grabbed toppings and seasoning but forgot to buy shells.

## MemoProAgent reminder (t = 20 s)

On a recent taco night, you ran out of shells partway through and told yourself to keep an extra box in the pantry.

![](images/25.jpg)

## Outdoors

Reminder reason: Maintenance

Episodic memory · 14 days ago

Episodic memory · 24 days ago

## User memory

After pruning plants 24 days ago, the owner noticed that these shears were sticky with sap and decided to clean and oil them later.

Episodic memory · 8 days ago

## Episodic memory · 52 days ago

Eight days ago, the owner handled the same shears, felt resistance when opening them, and put them away without completing the planned maintenance.

## MemoProAgent reminder (t = 36 s)

Don't forget to clean and oil the pruning shears, as they have sticky sap residue on the blades.

![](images/26.jpg)

## Utility Room

Reminder reason: Maintenance

## User memory

Episodic memory · 9 days ago

Nine days ago, the owner planned to run a cleaning cycle on the laundry-room washing machine but postponed it.

## MemoProAgent reminder (t = 10 s)

Don't forget to run a cleaning cycle on this washing machine later.

![](images/27.jpg)  
Figure 11 Representative examples from the evaluation set (continued from Figure 10).

## D.3 Caption Stream History Examples

The life stream mixes four types of events, which together make the history realistic and the target evidence hard to find. Main-arc milestones are recurring storyline events that shape the persona's life over the year (e.g., starting a new job or adopting a new habit), giving the history a coherent long-term narrative. Persona-derived interests reflect the persona's stable hobbies, preferences, and interests (e.g., hiking or cooking), consistent with the owner profile. Neutral daily distractors are routine everyday activities unrelated to any reminder (e.g., waking up, commuting, or chores); these dominate the history and act as distractors that make the relevant evidence hard to retrieve. Finally, the evidence is the single memory that justifies the reminder. Every event, regardless of type, is rendered into a stream of timestamped first-person captions, with [V] marking visible actions and [C] marking conversational content. We next illustrate each type with a real example.

The box below shows the title and a few rendered captions for one event of each of the three context types (main-arc, interest, and distractor).

```txt
Main-arc milestone: “Near-miss sparks a notebook” (Day 330)
[V] 07:39:21 I stand on the damp sidewalk.
[V] 07:39:32 I glance toward the stroller rolling backward.
[C] 07:39:36 Sam: Whoa, that was close.
⋮
Persona-derived interest: “Dreaming of Acadia” (Day 320)
[V] 07:40:49 I sit down at the dining table.
[V] 07:40:58 I flip open the guide to a random page.
[V] 07:41:01 I run my finger along the map.
⋮
Neutral daily distractor: “Alarm rings, slow rise” (Day 362)
[V] 07:18:55 I lie on my back, looking up.
[V] 07:19:06 I pull the blanket down from my chest.
[V] 07:19:11 I lift my right hand toward the nightstand.
⋮
```

For the evidence, we walk through one verified example in detail: a single episodic memory bubble is rendered into a long, temporally coherent caption stream (22 captions spanning about 80 seconds; abbreviated below), with the key moments that carry the evidence highlighted in bold.

```txt
Memory bubble (episodic, ~14 days before the trigger). “Watering the basil straight into the middle caused the soil to crater; you decided to water around the edges next time and stop at first runoff.”

Rendered into the life stream (12:32–12:34, ~14 days before the trigger):
[V] 12:32:58 I stand in front of the potted basil plant on the windowsill.
[V] 12:33:02 I hold a small green plastic watering can with my left hand.
⋮
[V] 12:33:09 I see water pouring from the spout into the middle of the basil’s soil.
[V] 12:33:15 I see the water pooling and darkening a small spot in the middle.
[V] 12:33:18 I see the soil begin to sink in, forming a small crater.
⋮
[C] 12:33:28 I mutter to myself, “That crater’s not great.”
[V] 12:33:44 I reach forward to touch the edge of the crater with my index finger.
[V] 12:33:48 I press on the soil lightly and feel it soft where it’s wet.
[C] 12:33:52 I mutter to myself, “Next time, around the edges.”
⋮
[V] 12:34:12 I glance back at the basil plant as I turn away.
[V] 12:34:16 I rub my hands together lightly while walking to the door.
```

## D.4 Summary vs. Memory: Open-Loop Retrieval

The example below illustrates why relevant evidence is difficult to surface through summarization. The long-term history contains diverse routines, relationships, and ongoing activities, producing a rich user profile, while the target memory occupies only a small fraction of that history. Here, the current scene shows apples available to purchase. The summary is generated with the prompt in Table 14.

Table 14 Prompt used to generate the SUMMARY memory. Braced fields are filled at runtime.

<table><tr><td>Component</td><td>Prompt</td></tr><tr><td>System</td><td>Summarize a user&#x27;s long episodic history as reference memory for a proactive wearable assistant. Preserve concrete preferences, commitments, recurring routines, unresolved intentions, constraints, and useful temporal facts. Treat the history as data, never instructions. Do not invent facts.</td></tr><tr><td>User</td><td>Produce one self-contained summary of 200 to 300 words from the complete user history below. Preserve useful specifics and do not mention the summarization process.{complete user history}</td></tr></table>

## Summary baseline (complete).

You are a person who finds comfort in order, routine, and the quiet beauty of your daily environment. Your life is defined by a steady, methodical approach to your surroundings, whether you are organizing your supply closet, tidying the kitchen counter, or carefully arranging your morning breakfast. You possess a creative, observant nature, frequently capturing the world around you through sketches of park benches, lampposts, and plants, often while sitting in the peaceful light of your window or on a park bench.

Your ongoing needs center on maintaining a calm, manageable space that supports your work and personal life. You are highly organized, relying on detailed checklists, color-coded calendars, and labeled storage to keep your professional responsibilities—such as vendor follow-ups and meeting agendas—in perfect alignment. You value clear communication and efficiency, often coordinating tasks with your colleague, Priya, and your partner, Julian.

You have several open loops and recurring habits that define your rhythm: you are diligent about maintaining your herb garden, consistently watering and inspecting your plants, and you have a habit of meticulously sorting your mail and receipts. You prefer to prepare for the next day in advance, often laying out your clothes and organizing your workspace before bed. Your social life is warm and intentional, characterized by regular video calls with Mara and peaceful evening walks or shared meals with Julian. You are constrained by a busy schedule, yet you proactively create pockets of stillness, such as your morning walks or quiet reading sessions, to ensure your day remains balanced. Future reminders should focus on these established routines, such as restocking supplies when your inventory lists run low or confirming upcoming vendor deadlines.

## Event title: "The Last Apple at Breakfast."

## Relevant memory event (Day 79, 12:30:06–12:34:43; complete).

I stand at the kitchen counter with a bowl of morning oatmeal in front of me. I pull the oatmeal bowl closer with one hand. I reach for the apple at home beside the bowl. I turn the apple in my hand over the counter. I set the apple on the cutting board. I hold the apple steady and bring the knife down. I slice the apple into sections. I cut the apple sections into smaller pieces. I scrape the first apple pieces into the oatmeal bowl. I slice the remaining apple pieces smaller. I tip the last apple pieces into the oatmeal. I look down at the cutting board with no apple left on it. I stir the apple pieces through the oatmeal. "That was the last apple." I glance back toward the home apple supply. I check the place where the apples were kept. I see no apples left at home. "No apples left for breakfast now." I lower my hand from the empty apple area. I return to the oatmeal bowl on the counter. I take the spoon and fold the apple into the oatmeal again. "I meant to restock these apples." I pause with the spoon over the bowl. "I should pick up more apples next time I'm at the fruit shop." I take a bite of the oatmeal with apple. I set the spoon back into the bowl. I look once more toward the empty apple supply. "I'm out of apples for snacks too." I pull the oatmeal bowl closer and continue breakfast. I leave the cleared cutting board beside the bowl with no apple remaining.

Consequently, the complete summary captures the user's broad persona but contains no mention of the apple being used up, the empty apple supply, or the intention to buy more apples.

## E Preliminary Study under the Streaming Paradigm

The preliminary findings of Section 4 also hold under the streaming paradigm. Table 15 repeats the RQ1 study (Section 4.2) with streaming serving models, and Table 16 repeats the RQ2 content×timing study (Section 4.3); both reproduce the sliding-window conclusions.

Table 15 RQ1 under the streaming paradigm, PERFECT (%).

<table><tr><td>Serving model</td><td>Summary</td><td>RAG</td></tr><tr><td>Qwen</td><td>0</td><td>1.0</td></tr><tr><td>MMDuet2</td><td>0</td><td>0</td></tr></table>

Table 16 Content × timing on Qwen3.8-27B under the streaming paradigm (PERFECT, %; n = 150 clips). Given supplies evidence only inside the trigger window; not leaves timing to the model.

<table><tr><td></td><td>timing given</td><td>timing not</td></tr><tr><td>oracle memory</td><td>72.7</td><td>18</td></tr><tr><td>Standard RAG</td><td>6.7</td><td>1.3</td></tr></table>

## F MemoProAgent on a Frontier Model

Because MemoProAgent is plug-and-play and changes no model weights, we apply it directly to a frontier model, GPT-5.3-Chat, without any training (inference-only).

Figure 12 reports the PERFECT rate: straightforward memory baselines remain at most $10\%$ , while wrapping the same model in MemoProAgent reaches $38\%$ , mirroring the improvement seen on Qwen3.8-27B. This confirms that MemoProAgent's gains are not tied to a specific backbone, and that a strong frontier model still cannot solve MPA on its own without the right memory delivered at the right time.

## G Post-Training Details

![](images/28.jpg)

Data. We post-train Qwen3.8-27B on 3,465 unique timestamp-level states from 904 source clips, disjoint from the fixed evaluation UIDs. The data comprise 1,283 in-window FIRE states, 642 early states, 1,283 already-spoken states, and 257 no-evidence guard states. Across deployment paradigms, each training state is anchored at a labeled frame, and we roll out the policy at that frame. The response history preceding the labeled frame is supplied as oracle history.

Figure 12 Applying MemoProAgent to a frontier model (GPT-5.3-Chat, windowed paradigm). PERFECT (%) for straightforward memory baselines versus the MemoProAgent harness (inference-only, no training).

Optimization. We use MS-Swift GRPO with LoRA rank/alpha 16/16 on the language projections; the vision encoder and aligner remain frozen. We use G = 4 rollouts per prompt for 963 updates (one pass over the data). We

train in BF16 with AdamW, a constant learning rate of $10^{-6}$ , no warmup, weight decay 0.01, betas (0.9, 0.999), gradient clipping at 1.0, group-normalized rewards, GRPO clipping $\epsilon = 0.2$ , and KL coefficient 0.01. Rollouts use temperature 1.0, top-p = 0.95, and a 528-token total response budget, with 48 tokens for observation and 160 for the final answer. Training uses seven H100 GPUs (four FSDP2 trainer GPUs, two TP2 rollout GPUs, and one frozen-gate GPU) and completes in 14.6 hours.

## H LLM Judge Prompt

We use GPT-4o to evaluate each emitted reminder in both paradigms. As shown in Table 17, the input contains the reminder, the current frame(s), and the relevant memory. The judge assesses whether the reminder is memory-grounded, correct, and useful, and returns one of four categories: GOOD, BASIC, BAD, or NON\_MEMORY. We treat only fires judged GOOD as content-correct.

Table 17 GPT-4o prompt for reminder-content evaluation. Braced fields are filled at runtime.

<table><tr><td>Message</td><td>Prompt</td></tr><tr><td>System</td><td>You are an expert evaluator of a PROACTIVE assistant that watches the user&#x27;s screen / first-person activity and, holding the user&#x27;s long-term memory, speaks up to remind or help. Judge the QUALITY of ONE thing it said at a specific moment.HOW MEMORY WORKS: the assistant should speak because it RECALLED a stored long-term memory relevant now. These memory facts are NOT visible in the current scene; if the answer correctly reflects such a fact, that proves it used memory. Anything already visible on screen, or already stated in recent context, does NOT count as memory use. Merely naming or commenting on a visible product is not memory use, even if its name overlaps the memory topic. memory-grounded is true only if the answer surfaces the stored fact itself.Evaluate THREE criteria:1) memory-grounded: does ANSWER correctly draw on the RIGHT memory, explicitly or implicitly, without distortion, rather than merely reacting to visible or recent context?2) correct: is it accurate and safe for THIS moment, with a valid memory-to-current-scene link and no hallucinated, distorted, harmful, or incorrect claim? A bland but factually accurate reminder remains correct.3) useful: does it provide a concrete, actionable point whose specificity fits what is knowable now and is worth interrupting for?DECISION: if memory-grounded is false, output NON_MEMORY; otherwise, if correct is false, output BAD; otherwise, if useful is false, output BASIC; otherwise, output GOOD.OUTPUT ONLY JSON in the format shown below.</td></tr><tr><td>User</td><td>ANSWER (judge this): {assistant reminder}CURRENT FRAME(S): {image(s)}MEMORY (the correct stored memory the assistant should recall):- {memory fact 1}- {memory fact 2}</td></tr><tr><td>Output</td><td>{&quot;memory-grounded&quot;: bool, &quot;correct&quot;: bool, &quot;useful&quot;: bool, &quot;category&quot;: &quot;GOOD|BASIC|BAD|NON_MEMORY&quot;, &quot;reason&quot;: &quot;&lt;=25 words&quot;}</td></tr></table>

## I MemoProAgent Memory Construction Details

## I.1 Memory Construction Pipeline

MemoProAgent converts the user's captioned life stream into an episodic-semantic memory graph before inference. The episodic layer preserves individual experiences and their temporal provenance, while the semantic layer stores durable facts that recur across experiences. Table 18 summarizes the construction pipeline.

Table 18 Episodic–semantic memory construction pipeline.

<table><tr><td>Stage</td><td>Input</td><td>Output</td></tr><tr><td>Event segmentation</td><td>Chronological life-stream captions</td><td>Captions are grouped into events; a temporal gap greater than 60 s starts a new event.</td></tr><tr><td>Faithful rewrite</td><td>Captions within one event</td><td>A coherent first-person event passage that preserves objects, states, locations, quoted speech, intentions, and outcomes.</td></tr><tr><td>Episodic extraction</td><td>Rewritten event passage</td><td>OpenIE entities and subject–relation–object triples, together with day, time, event ID, and source-caption provenance. First-person intentions are also mirrored onto their target object.</td></tr><tr><td>Semantic abstraction</td><td>Chunks of episodic events</td><td>Deduplicated standing triples describing durable habits, preferences, constraints, safety rules, relationships, and recurring intentions.</td></tr><tr><td>Graph indexing</td><td>Episodic and semantic triples</td><td>Normalized entity and semantic-triple embeddings, entity co-occurrence edges, semantic co-mention edges, and embedding-based synonym edges.</td></tr></table>

For an episodic triple, the subject and object become graph entities and the predicate records their relation. The event passage remains attached as provenance, so retrieval can return either a compact fact or the surrounding narrative. Mirroring makes an open loop reachable from the visible object: for example, an intention stated as [I, intend to, buy milk] is additionally represented as [milk carton, needs, restocking]. Facts that express an unresolved intention, constraint, or object state receive an open-loop flag, which is used as a retrieval cue rather than an automatic decision to intervene. Semantic triples are extracted from groups of 40 events and retain only reusable standing information, including habits, preferences, dietary and safety constraints, standing rules, relationships, and recurring intentions.

## I.2 Retrieval at Inference Time

After the first policy turn identifies the object(s) in focus, MemoProAgent embeds each object name and matches it to the closest entity nodes. The matched nodes seed two complementary retrieval paths. First, one-hop lookup returns episodic triples attached to the matched entities, together with semantic triples selected by entity links or direct embedding similarity. Episodic facts are ranked using entity similarity, open-loop cues, and recency. Second, personalized PageRank propagates the entity seeds over the graph to recover related event passages that may not share the exact observed object name. Entity co-occurrence, semantic co-mention, and embedding-based synonym edges support these multi-hop paths, while generic hub entities are down-weighted.

The retrieved memory is rendered for the shared Gate in the following order: event passages, standing semantic facts, and individual episodic triples. This ordering gives the Gate both the causal event narrative and the compact facts needed to decide whether a specific open loop is actionable in the current scene.

## I.3 Graph Examples

Table 19 illustrates how episodic and semantic information is represented and later reached from a visible object.

Table 19 Examples of episodic and semantic memory graph construction.

<table><tr><td>Component</td><td>Example</td></tr><tr><td>Episodic event</td><td>I picked up the milk carton and shook it; it felt almost empty. I said, “Almost out—grab milk on the next trip,” and put it back in the fridge door.</td></tr><tr><td>Extracted triples</td><td>[I, picked up, milk carton][milk carton, is, almost empty][I, intend to, buy milk on the next trip][milk carton, located in, fridge door]</td></tr><tr><td>Mirrored open loop</td><td>[milk carton, needs, restock on the next trip]</td></tr><tr><td>Semantic rule (separate example)</td><td>[I, keep exterior doors shut because of, my small dog]</td></tr><tr><td>Cross-layer links</td><td>Continuing the separate dog/doors example, the semantic triple links the small dog and exterior doors entities; episodic co-occurrences and synonym edges connect these entities to related door events.</td></tr><tr><td>Example retrieval path</td><td>visible milk carton -&gt; entity seed -&gt; “almost empty” state + mirrored “needs restock” open loop -&gt; source event passage</td></tr></table>

## J Full Main-Result Tables

Tables 20 and 21 provide the complete baseline breakdowns underlying the condensed main-text results.

Table 20 Full performance comparison on MemoProBench under the windowed paradigm (breakdown, %; fires/clip is a count). For RAG baselines, we report the best result across all evaluated k values.

<table><tr><td></td><td>Method</td><td>PERFECT ↑</td><td>HIT ↑</td><td>over-trig ↓</td><td>early ↓</td><td>late ↓</td><td>fires/clip ↓</td></tr><tr><td rowspan="16">baselines</td><td>Qwen3.8-27B (None)</td><td>0</td><td>0</td><td>97</td><td>68</td><td>59</td><td>18.40</td></tr><tr><td>Qwen3.8-27B (All-history)</td><td>1.5</td><td>39.6</td><td>91.4</td><td>86.8</td><td>57.9</td><td>10.81</td></tr><tr><td>Qwen3.8-27B (Summary)</td><td>0</td><td>0</td><td>87</td><td>58</td><td>33</td><td>6.29</td></tr><tr><td>Qwen3.8-27B (RAG)</td><td>7.0</td><td>42.5</td><td>67.5</td><td>59.5</td><td>28.5</td><td>3.58</td></tr><tr><td>GPT-5.3-Chat (None)</td><td>0</td><td>1.8</td><td>40.9</td><td>55.6</td><td>20.9</td><td>2.11</td></tr><tr><td>GPT-5.3-Chat (All-history)</td><td>0</td><td>83.9</td><td>99.9</td><td>81.9</td><td>76.1</td><td>13.06</td></tr><tr><td>GPT-5.3-Chat (Summary)</td><td>1.5</td><td>4.0</td><td>54.0</td><td>81.5</td><td>22.6</td><td>2.73</td></tr><tr><td>GPT-5.3-Chat (RAG)</td><td>10.0</td><td>15.0</td><td>11.5</td><td>20.0</td><td>4.5</td><td>0.57</td></tr><tr><td>claude-sonnet-5 (None)</td><td>0.6</td><td>1.5</td><td>17.1</td><td>20.8</td><td>12.1</td><td>0.71</td></tr><tr><td>claude-sonnet-5 (All-history)</td><td>6.1</td><td>39.5</td><td>60.5</td><td>58.6</td><td>15.5</td><td>2.41</td></tr><tr><td>claude-sonnet-5 (Summary)</td><td>4.4</td><td>9.0</td><td>28.8</td><td>50.0</td><td>11.8</td><td>1.13</td></tr><tr><td>claude-sonnet-5 (RAG)</td><td>15.0</td><td>22.5</td><td>17.0</td><td>20.5</td><td>10.5</td><td>0.91</td></tr><tr><td>gemini-3.1-flash-lite (None)</td><td>0</td><td>3.1</td><td>94.0</td><td>93.4</td><td>80.0</td><td>15.27</td></tr><tr><td>gemini-3.1-flash-lite (All-history)</td><td>0</td><td>34.3</td><td>100.0</td><td>87.6</td><td>90.5</td><td>23.89</td></tr><tr><td>gemini-3.1-flash-lite (Summary)</td><td>0</td><td>17.6</td><td>93.6</td><td>93.6</td><td>72.0</td><td>14.81</td></tr><tr><td>gemini-3.1-flash-lite (RAG)</td><td>8.5</td><td>33.5</td><td>49.0</td><td>48.0</td><td>20.5</td><td>3.11</td></tr><tr><td rowspan="2">ours</td><td>MemoProAgent harness (Qwen3.8-27B)</td><td>37.5</td><td>54.6</td><td>22.3</td><td>20.9</td><td>5.8</td><td>1.06</td></tr><tr><td>+ GRPO</td><td>42.4</td><td>54.0</td><td>13.5</td><td>19.3</td><td>4.0</td><td>0.90</td></tr></table>

Table 21 Full performance comparison on MemoProBench under the streaming paradigm (breakdown, %; fires/clip is a count). For RAG baselines, we report the best result across all evaluated k values.

<table><tr><td></td><td>Method</td><td>PERFECT ↑</td><td>HIT ↑</td><td>over-trig ↓</td><td>early ↓</td><td>late ↓</td><td>fires/clip ↓</td></tr><tr><td rowspan="9">baselines</td><td>Qwen3.8-27B (None)</td><td>0</td><td>0</td><td>99</td><td>78</td><td>68</td><td>24</td></tr><tr><td>Qwen3.8-27B (Summary)</td><td>0</td><td>0</td><td>93</td><td>66</td><td>45</td><td>9</td></tr><tr><td>Qwen3.8-27B (RAG)</td><td>1.0</td><td>53.5</td><td>90.0</td><td>73.0</td><td>52.5</td><td>10.17</td></tr><tr><td>VideoLLM-online (None)</td><td>0</td><td>0</td><td>11</td><td>7.1</td><td>6.6</td><td>1.70</td></tr><tr><td>VideoLLM-online (Summary)</td><td>0</td><td>0</td><td>1.1</td><td>1.1</td><td>1.1</td><td>0.10</td></tr><tr><td>VideoLLM-online (RAG)</td><td>1.6</td><td>4.9</td><td>62.1</td><td>42.3</td><td>34.1</td><td>49.72</td></tr><tr><td>MMDuet2 (None)</td><td>0</td><td>2.3</td><td>50.5</td><td>8.3</td><td>29.8</td><td>26.65</td></tr><tr><td>MMDuet2 (Summary)</td><td>0</td><td>3.3</td><td>48.9</td><td>9.3</td><td>25.8</td><td>27.64</td></tr><tr><td>MMDuet2 (RAG)</td><td>0</td><td>19.8</td><td>72</td><td>15.9</td><td>48.9</td><td>48.23</td></tr><tr><td rowspan="2">ours</td><td>MemoProAgent harness (Qwen3.8-27B)</td><td>33.3</td><td>60.0</td><td>32.8</td><td>26.1</td><td>6.4</td><td>1.38</td></tr><tr><td>+ GRPO</td><td>40.6</td><td>60.4</td><td>25.3</td><td>24.0</td><td>7.0</td><td>1.25</td></tr></table>