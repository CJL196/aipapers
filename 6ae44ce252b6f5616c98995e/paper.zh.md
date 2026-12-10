# SVMemAgent：面向查询无关在线帧选择的流式视频记忆智能体

Dohwan Ko $^{1,2\dagger}$，Ji Soo Lee $^{3}$，Pierce Chuang $^{2}$，Debojeet Chatterjee $^{2}$，Ashish Shenoy $^{2}$，Yichao Lu $^{2}$，Seungwhan Moon $^{2}$，Xin Luna Dong $^{2}$，Vikas Bhardwaj $^{2}$，以及 Hyunwoo J. Kim $^{3*}$ $^{1}$ 韩国首尔高丽大学 $^{2}$ Meta AI $^{3}$ 韩国大田 KAIST

摘要。大多数关键帧选择研究聚焦于离线场景，假设能够预先获取完整的视频和查询。相比之下，现实世界的流媒体场景要求在未知视频持续时间的情况下进行在线帧选择，且在选择过程中无法访问查询或未来帧。为解决这一问题，我们引入了流式视频记忆（SVMem），这是一种紧凑且具有代表性的先前观察内容记忆结构，随着视频流的展开而持续更新。基于此设定，我们提出了流式视频记忆智能体（SVMemAgent），该智能体通过在每个时间步决定是用新到达的帧替换现有记忆帧还是将其丢弃，从而动态维护记忆。SVMemAgent 使用组相对策略优化（GRPO）进行训练，其任务驱动奖励源自多样化的问答对。这种训练方式使策略在训练阶段隐式地暴露于查询分布中，从而确保在推理阶段（此时查询不可用）时，SVMem 能保留具有普遍信息量的关键帧。在在线和离线视频基准上的实验表明，SVMemAgent 始终优于在线帧选择的基线方法，并达到了与假设可访问完整视频和查询的离线方法相媲美的性能。通过任务驱动奖励，SVMemAgent 学习出一种涌现的关键帧选择策略，该策略倾向于包含文本信息的帧，这可能有助于下游的视频问答（VideoQA）任务。关键词：在线视频理解 · 关键帧选择 · 记忆智能体 · 组相对策略优化

## 1 引言

关键帧选择在长视频理解中使视频大语言模型（VideoLLMs）$[11, 13, 14, 26, 28]$能够在有限的上下文窗口内处理长视频。现有方法主要研究离线场景下的这个问题，在这种场景下，完整的视频和相应的查询可以提前获得。基于这一假设，帧选择可以自然地表述为一个简单的检索问题，即从完整视频中选出与查询相关的帧（图1a）。然而，这种离线设置忽略了现实世界中的流媒体场景，如可穿戴设备和具身智能系统，在这些场景中，帧是依次到达的，视频时长未知，且在帧选择时可能没有用户查询。因此，在流媒体场景中，必须按顺序选择帧，无法访问未来的视觉内容或用户查询。

![](images/1.jpg)  
Fig. 1: (a) Offline frame selection methods simply retrieve query-relevant frames with access to the full video, whereas (b) SVMemAgent sequentially updates SVMem without access to the query or future frames, deciding whether to discard the current frame or use it to replace an existing memory slot.

在线流式场景中的逐帧选择面临两大关键挑战。首先，由于在流式传输过程中总时长未知，简单的固定间隔帧采样无法保证在查询到达前内存占用保持在容量限制之内。其次，由于帧选择在查询到达之前发生，决策只能依赖历史帧和当前流入帧，而无法访问未来帧或查询信息。这些约束使得现有的离线帧选择方法（仅从完整视频中识别与查询相关的帧）不适合直接应用于在线场景。

为应对这些挑战，我们首先构建了流式视频内存（Streaming Video Memory, SVMem），该机制仅维护帧的子集，而无需存储整个视频流。如图 1b 所示，SVMem 由 SVMemAgent 进行顺序更新；SVMemAgent 负责决定是将现有内存帧替换为新到达的帧，还是将其丢弃，且在此过程中无法访问查询信息或未来帧。一旦流式传输结束并提供查询，下游视频大语言模型（VideoLLM）便利用 SVMem 最终状态中存储的帧来处理该查询。我们使用带有任务驱动奖励的组相对策略优化（Group Relative Policy Optimization, GRPO）[20] 来训练 SVMemAgent。尽管在帧选择阶段无法访问推理时的查询，但通过奖励信号，SVMemAgent 能够从训练查询分布中学习关于信息丰富帧的一般先验知识。此外，我们引入了多样性感知优势折扣（Diversity-Aware Advantage Discounting, DAAD），对表现出低奖励方差但高状态多样性的策略施加惩罚。这有助于缓解过拟合于那些对帧选择决策 largely insensitive（几乎不敏感）的非信息性奖励信号的问题，例如偏向语言的查询或静态场景。在严格的在线流式设置下，SVMemAgent 的表现持续优于在线帧选择基线方法，甚至在与假设可访问完整视频和查询的离线方法相比时也具有竞争力。我们观察到，SVMemAgent 隐式地学习优先选择包含文本等具有信息量且非冗余的帧，以服务于未来的查询回答。综上所述，我们的贡献主要有三点：(1) 我们提出了 SVMem，这是一种针对严格在线流式设置的内存机制，要求在未知时长、有限内存容量以及无法访问查询信息的条件下进行帧选择。(2) 我们提出了 SVMemAgent，通过在流式传输展开过程中丢弃或替换帧，维持紧凑且具有代表性的内存。我们结合任务驱动奖励与 DAAD 正则化对该智能体进行训练。(3) 在在线和离线视频基准上的大量实验表明，SVMemAgent 持续优于现有的帧选择基线方法，并达到了与假设可访问完整视频和查询的离线方法相媲美的性能。

## 2 相关工作

在线视频理解。近期研究开始将视频大语言模型（VideoLLMs）应用于在线流式处理场景。一类工作 $[2,7,10,17,25]$ 采用以数据为中心的方法，引入指令跟随数据集来训练 VideoLLMs，使其能够对流式视频生成及时响应。例如，VideoLLM-online $[2]$ 提出了一种叙事流式数据集，鼓励基于用户动作序列主动生成描述。另一类工作 $[4,12,15,18,24]$ 则侧重于架构修改，以实现流式视频处理。例如，StreamChat $[24]$ 结合了长短期记忆模块，以高效处理长视频中的查询。然而，大多数现有方法依赖无需训练的启发式规则进行记忆维护，而我们的记忆智能体通过强化学习直接学习一种与查询无关的帧选择策略。 视频理解中的关键帧选择。关键帧选择旨在识别出信息密集的紧凑帧子集，使 VideoLLMs 能够在有限的上下文窗口内处理长视频。现有方法可根据选择时可用的信息进行分类。离线方法 $[9,15,22]$ 假设可以访问完整视频或用户查询。例如，AKS $[22]$ 递归地将视频划分为层次结构，并基于基于 CLIP 的查询-帧相关性来选择关键帧。然而，在在线流式设置 $[8,25,27]$ 中，必须在缺乏对查询或总视频时长先验知识的情况下选择帧。TimeChat-Online $[25]$ 通过检测相对于最近保留帧的特征变化来移除冗余帧，而 MA-LMM $[8]$ 则在固定容量的记忆库中迭代合并相邻的帧对。

视觉推理中的强化学习。受基于强化学习（RL）的大语言模型后训练技术——尤其是组相对策略优化（GRPO）[20]——成功的启发，近期研究已将带有可验证奖励的强化学习扩展至多模态模型 [5, 6, 14, 16]。Visual-RFT [16] 将 GRPO 与任务特定的可验证奖励相结合，应用于视觉感知任务（包括检测和定位），并展现出比监督微调显著更高的数据效率。在视频领域，Video-R1 [5] 引入了一种时间感知的 GRPO 变体，以激励视频大语言模型（VideoLLMs）的时间推理能力。然而，这些方法主要利用强化学习增强 VideoLLM 自身的推理能力，并假设能够完整访问输入视频；而我们采用 GRPO 来训练一个轻量级外部策略，用于在线记忆维护。源自多样化问答对的驱动式奖励使该策略在训练过程中接触到广泛的查询分布，从而使其能够在严格的在线流式约束下，学习到一种与查询无关的先验知识，以保留信息丰富的帧。

![](images/2.jpg)  
Fig. 2: Illustration of SVMemAgent and GRPO training with task-driven rewards. SVMemAgent integrates (a) a semantic branch designed for content-aware memory updates and (b) a temporal branch for maintaining uniform temporal coverage. (c) During training, SVMemAgent is optimized using GRPO with task-driven rewards to learn a general prior over informative frames without requiring query information at inference time.

## 3 方法

SVMemAgent 在视频流处理过程中对 SVMem 进行顺序更新。它首先决定丢弃或保留当前帧，若保留该帧，则确定替换哪个记忆槽位。我们首先介绍 SVMem 与 SVMemAgent 的整体设计，随后详述其训练与推理流程。

## 3.1 SVMem

我们考虑一种严格的在线流式视频理解设定，该设定受限于两个条件：（1）视频帧以每秒 1 帧（FPS）的速度依次到达，且未来帧及视频总时长不可访问；（2）在帧选择阶段用户查询不可用，从而形成一种与查询无关的设定。在这些约束下，我们引入了一个存储最多 $K$ 个帧的 SVMem M。在每个时间步 $t$，新帧 $v_{t}$ 到达，系统必须决定是丢弃 $v_{t}$ 还是用它替换现有的 $K$ 个记忆槽位中的一个。当查询在任意时间戳到达时，相应的记忆状态 $M = \{v_{m_{1}}, v_{m_{2}}, \ldots, v_{m_{K}}\}$ 和用户查询将被提供给视频大语言模型（如 InternVL3.5 [23] 或 Qwen3-VL [1]），用于生成答案。

## 3.2 SVMemAgent

为了在流式处理过程中对 SVMem 进行顺序更新，我们引入了 SVMemAgent。由于在内存更新期间既无法获取查询信息也无法获知整个数据流的总时长，SVMemAgent 联合考虑了每一帧所描绘的内容及其在已观测数据流中发生的时间位置。因此，如图 2a 和 2b 所示，SVMemAgent 采用了一种双分支架构，分别建模语义理解与时间覆盖能力。该代理采用两阶段动作策略：首先做出丢弃决策；若必要，则进一步执行替换决策。

双分支决策模块。在语义分支中，图像编码器 $f$ 首先从每个输入帧 $v_{t}$ 中提取视觉特征 $e_{t} = f(v_{t}) \in \mathbb{R}^{D}$，其中 $D$ 表示隐藏维度。随后，轻量级 Transformer 层对当前帧、现有记忆槽以及全局流上下文之间的语义关系进行建模。具体而言，Transformer 处理 $K + 2$ 个输入词元：(1) SVMem 中的帧（$K$ 个词元）—当前存储在记忆中的帧的视觉特征 $\{e_{m_{k}}\}_{k=1}^{K}$；(2) 当前帧（1 个词元）—输入帧的特征 $e_{t}$；以及 (3) 流上下文（1 个词元）—所有先前观测帧的平均特征，作为视频流的摘要，$c_{t} = \frac{1}{t} \sum_{i=0}^{t-1} e_{i}$。两个预测头被应用于 Transformer 的输出以生成丢弃和替换分数。丢弃头利用对应于当前帧词元的表示来生成标量丢弃分数 $d^{sem} \in \mathbb{R}$。替换头利用 $K$ 个记忆槽词元的表示来生成替换分数 $r^{sem} \in \mathbb{R}^{K}$。时间分支仅使用帧的时间戳，而不依赖语义特征，以鼓励对直至当前时间戳的观测流进行时间覆盖。它处理对应于 $K$ 个记忆帧和当前帧的 $K+1$ 个输入词元。具体而言，每个记忆槽由其归一化时间戳 $m_{k}/t \in [0,1)$ 表示，而当前帧被分配固定的位置 $t/t = 1.0$。这些标量时间戳通过正弦位置编码后接线性投影层转换为 $D$ 维嵌入。生成的词元由浅层 Transformer 层进行处理。随后应用丢弃头和替换头以产生时间丢弃和替换分数，分别记为 $d^{temp}$ 和 $r^{temp}$。双分支输出结合如下：

$$
d = w _ {d} \cdot d ^ {\mathrm{sem}} + (1 - w _ {d}) \cdot d ^ {\mathrm{temp}} \in \mathbb {R},\tag{1}
$$

$$
r = w _ {r} \cdot r ^ {\mathrm{sem}} + (1 - w _ {r}) \cdot r ^ {\mathrm{temp}} \in \mathbb {R} ^ {K},\tag{2}
$$

其中 $w_{d}, w_{r} \in [0,1]$ 分别表示丢弃和替换决策的平衡权重。两阶段动作决策：在每个时间步，SVMemAgent 首先基于 $P_{d} = \text{sigmoid}(d)$ 决定丢弃动作，即若 $P_{d} > 0.5$ 则执行‘丢弃’（discard），否则执行‘保留’（retain）。当丢弃动作为‘保留’时，选择具有最高替换概率的记忆槽位，该概率由 $P_{r}(k) = \text{softmax}(r)_{k}$ 给出，并用当前帧进行替换，即替换动作等于 $\arg\max_{k} P_{r}(k)$ 。在 GRPO 训练期间（见第 3.3 节），两个动作均改为从 $P_{d}$ 和 $P_{r}$ 中随机采样，以支持策略探索。

## 3.3 训练流程

SVMemAgent 的训练分为两个阶段：(1) 使用伪标签进行冷启动训练，以初始化双分支策略；(2) GRPO，通过引入多样性感知优势折扣（DAAD）的任务驱动奖励对策略进行优化。

阶段一：基于伪标签的冷启动训练。由于缺乏针对查询无关在线帧选择的真实标注数据，我们分别为每个决策分支构建启发式伪标签。语义分支的伪标签旨在保留能够代表视频流的帧，同时确保这些帧与当前内存内容之间保持非冗余性。为此，我们采用教师视觉编码器 $g$ 基于余弦相似度计算相关性和新颖性得分。如果当前帧在足够代表视频流（相关性）且为内存贡献了尚未捕获的新信息（新颖性），则予以保留。具体而言，当相关性与新颖性得分之和超过预设阈值时，丢弃伪标签被赋值为 0（保留），否则赋值为 1（丢弃）。若当前帧被保留（即未被丢弃），则替换伪标签被赋值为与当前帧最相似的内存槽索引，从而降低内存中的冗余度。

尽管语义分支的伪标签侧重于保留信息丰富且非冗余的视觉内容，时间分支的伪标签则致力于在整个视频流中实现均衡的时间覆盖。在每个时间步 t，当记忆体已提供足够均匀的时间覆盖时，分配丢弃伪标签；否则，我们评估所有可能的替换操作，并将替换伪标签分配给能使时间均匀性最大化的候选项。每个分支分别使用其对应的伪标签进行训练。丢弃头采用二元交叉熵（BCE）损失以做出丢弃/保留决策，而替换头则针对 K 个记忆槽采用分类交叉熵（CE）损失进行训练。 阶段 2：基于 DAAD 的 GRPO。虽然冷启动训练提供了稳定的策略初始化，但伪标签并不能直接优化下游 VideoQA 的性能。因此，如图 2c 所示，我们进一步利用任务驱动奖励通过 GRPO 对 SVMemAgent 进行优化。由于 SVMemAgent 在推理阶段的帧选择过程中无法访问查询，我们通过任务驱动奖励信号使其隐式地利用训练查询分布。这使得智能体能够保留在多种潜在查询中普遍有用的帧，从而学习关于视觉重要性的与查询无关的先验知识。在 GRPO 中，动作从丢弃头和替换头采样，相应的策略被联合优化。为了评估帧选择决策的质量，我们通过衡量所选帧支持回答用户查询的有效性来定义任务驱动奖励。具体而言，对于第 i 次推演（rollout），我们将包含 K 帧的最终记忆状态 $M_{T}^{i}$ 和查询 q 输入到一个冻结的 VideoLLM 奖励模型中。奖励定义为分配给真实响应 y 的平均逐词元对数概率：

$$
R ^ {i} = \frac {1}{| y |} \sum_ {j = 1} ^ {| y |} \log P _ {\mathrm{VideoLLM}} \left(y _ {j} \mid y _ {<   j}, \mathcal {M} _ {T} ^ {i}, q\right),\tag{3}
$$

这对应于平均词元级交叉熵损失取负值。该目标直接将策略优化与下游视频问答（VideoQA）性能对齐。由于 SVMemAgent 专为查询无关的流式场景设计，针对单个查询-答案对进行优化可能导致模型过拟合于特定查询的视觉线索。因此，我们对每个视频使用四个不同的查询以促进更广泛的泛化能力。然而，我们观察到显著不同的记忆状态可能产生几乎相同的奖励信号，表明奖励信号对帧选择决策 largely 不敏感。这种现象可能在以下情况出现：查询仅凭语言先验即可回答（即语言偏差型查询），或不同帧子集包含语义等价信息，尤其在静态场景中。无论根本原因如何，此类推演组为帧选择提供了弱监督，并向策略优化中注入噪声，从而阻碍智能体学习到有意义的选择策略。为解决这一问题，我们提出多样性感知优势折扣机制（Diversity-Aware Advantage Discounting, DAAD）。我们首先将最终记忆状态之间的平均成对 Jaccard 距离作为状态多样性度量指标：

$$
D _ {\mathrm{Jac}} = \frac {2}{G (G - 1)} \sum_ {g <   g ^ {\prime}} \left(1 - \frac {| \mathcal {M} _ {T} ^ {(g)} \cap \mathcal {M} _ {T} ^ {(g ^ {\prime})} |}{| \mathcal {M} _ {T} ^ {(g)} \cup \mathcal {M} _ {T} ^ {(g ^ {\prime})} |}\right),\tag{4}
$$

其中 $G$ 表示组大小。随后，我们定义一个优势折扣分数 $\alpha$，用于量化记忆多样性与奖励变化之比：

$$
\alpha = \text { sigmoid } \left(\lambda - \frac {D _ {\text { Jac }}}{\text { std } \left(\{R ^ {j} \} _ {j = 1} ^ {G}\right)}\right),\tag{5}
$$

其中 $\lambda$ 是预定义的阈值。$\alpha$ 自适应地重新缩放归一化的 GRPO 优势：

$$
\hat {A} ^ {i} = \alpha \cdot \frac {R ^ {i} - \mathrm{mean} \left(\{R ^ {j} \} _ {j = 1} ^ {G}\right)}{\mathrm{std} \left(\{R ^ {j} \} _ {j = 1} ^ {G}\right)}.\tag{6}
$$

当采样的策略生成高度多样化的记忆状态，但奖励差异仅微乎其微时，优化信号很可能被噪声主导而非有意义的策略改进。在此类情况下，$\alpha$ 趋近于 0，从而有效抑制不可靠的策略梯度。反之，当奖励变化始终反映记忆质量的差异时，$\alpha$ 趋近于 1，进而保留原始的 GRPO 优势。

Table 1: Comparison of frame selection methods. Red rows indicate baselines evaluated under relaxed online or offline settings, where the query, the video duration, or both are known in advance. Blue rows denote baselines evaluated under the strict online setting, where both the query and video duration are unknown.

<table><tr><td>Method</td><td>Unknown Query</td><td>Unknown Duration</td><td>Description</td></tr><tr><td>Uniform</td><td>√</td><td>✗</td><td>Evenly spaced frames across the full video</td></tr><tr><td>Random</td><td>√</td><td>✗</td><td>Randomly sampled frames from the full video</td></tr><tr><td>Clustering</td><td>√</td><td>✗</td><td>K-means over the full video; frames nearest to centroids</td></tr><tr><td>StreamChat [24]</td><td>✗</td><td>√</td><td>Ebbinghaus memory + K-means compression + CLIP retrieval</td></tr><tr><td>AKS [22]</td><td>✗</td><td>✗</td><td>Query-aware recursive hierarchical keyframe splitting based on CLIP</td></tr><tr><td>M-LLM Selector [9]</td><td>✗</td><td>✗</td><td>A distilled CLIP model trained to predict query-frame relevance scores.</td></tr><tr><td>FIFO</td><td>√</td><td>√</td><td>First-in-first-out memory update with fixed-interval sampling</td></tr><tr><td>Reservoir</td><td>√</td><td>√</td><td>Vitter&#x27;s Algorithm R with decreasing replace probability</td></tr><tr><td>TimeChat-Online [25]</td><td>√</td><td>√</td><td>Feature change detection against last kept frame</td></tr><tr><td>Flash-VStream [27]</td><td>√</td><td>√</td><td>PCA + temporally-ordered sequential K-means clustering</td></tr><tr><td>MA-LMM [8]</td><td>√</td><td>√</td><td>Adjacent-pair consolidation in fixed memory bank</td></tr><tr><td>SVMemAgent (Ours)</td><td>√</td><td>√</td><td>A streaming video memory agent with sequential discard-and-replacement policy decisions</td></tr></table>

## 3.4 推理流程

与依赖随机动作采样以进行策略探索的训练过程不同，推理阶段采用确定性的贪婪策略来构建记忆状态。具体而言，丢弃决策计算为 $1_{[P_{d}>0.5]}$，而替换槽位则通过 $\arg\max_{k} P_{r}(k)$ 进行选择。当查询在任意时间戳到达时，相应的记忆状态和查询将被传递给下游的 VideoLLM 以生成响应。我们首先存储初始的 K 帧以填充记忆缓存，并在记忆达到满容量时激活 SVMemAgent。如果在记忆未满之前有查询到达，则使用截至该时间戳已观测到的所有帧。

## 4 实验

我们在离线和在线视频理解基准上评估了我们的方法。离线基准在视频流结束后提出问题，而在线基准则在视频流过程中的任意时间戳提出问题。在评估期间，SVMemAgent 以每秒1帧（FPS）的严格在线方式处理视频，在选择帧时无法访问未来帧、总视频时长或用户查询。当查询到达时，可用的记忆状态被提供给下游的视频大语言模型（VideoLLMs），即 InternVL3.5-8B [23] 和 Qwen3-VL-8B [1]。 实现细节：在 SVMemAgent 中，我们采用 DINOv3-Base $[21]$ 作为图像编码器 f，语义分支和时间分支分别使用8层和2层的 Transformer 编码器，总共包含1.96亿参数。在训练过程中，SVMem 的最大记忆预算设置为 K = 16。我们从 Video-R1 $[5]$ 和 LongVILA $[3]$ 数据集中选取视频-问题-答案样本的子集，并过滤掉时长小于64秒的视频。在冷启动训练中，使用 DINOv3-Huge $[21]$ 作为教师图像编码器 g 用于伪标签生成。对于 GRPO 训练，我们设置 rollout 组大小 G 为 32，并将 DAAD 阈值设为 $\lambda = 40$。我们使用 InternVL3.5-2B $[23]$ 作为任务驱动监督下的 VideoLLM 奖励模型。

Table 2: Comparison with baselines of the strict online streaming setting.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Methods</td><td colspan="3">Offline video benchmarks</td><td>Online video benchmark</td><td rowspan="2">Average</td></tr><tr><td>VideoMME</td><td>LongVideoBench</td><td>EgoSchema</td><td>RVS-Ego</td></tr><tr><td rowspan="5">InternVL3.5-8B</td><td>FIFO</td><td>55.8</td><td>55.9</td><td>51.6</td><td>51.8</td><td>53.8</td></tr><tr><td>Reservoir</td><td>60.4</td><td>57.7</td><td>54.8</td><td>53.1</td><td>56.5</td></tr><tr><td>TimeChat-Online [25]</td><td>59.7</td><td>58.0</td><td>53.8</td><td>49.0</td><td>55.1</td></tr><tr><td>Flash-VStream [27]</td><td>57.3</td><td>57.9</td><td>54.2</td><td>53.5</td><td>55.7</td></tr><tr><td>MA-LMM [8]</td><td>59.5</td><td>57.5</td><td>54.4</td><td>51.0</td><td>55.6</td></tr><tr><td></td><td>SVMemAgent (ours)</td><td>61.5</td><td>58.5</td><td>55.6</td><td>54.1</td><td>57.4</td></tr><tr><td rowspan="5">Qwen3-VL-8B</td><td>FIFO</td><td>54.4</td><td>55.6</td><td>66.7</td><td>57.3</td><td>58.5</td></tr><tr><td>Reservoir</td><td>59.1</td><td>57.8</td><td>73.6</td><td>58.2</td><td>62.2</td></tr><tr><td>TimeChat-Online [25]</td><td>59.3</td><td>57.7</td><td>72.0</td><td>55.4</td><td>61.1</td></tr><tr><td>Flash-VStream [27]</td><td>57.2</td><td>57.0</td><td>72.0</td><td>58.8</td><td>61.2</td></tr><tr><td>MA-LMM [8]</td><td>59.2</td><td>57.1</td><td>72.4</td><td>58.6</td><td>61.8</td></tr><tr><td></td><td>SVMemAgent (ours)</td><td>60.6</td><td>58.0</td><td>76.2</td><td>58.8</td><td>63.4</td></tr></table>

基线方法。我们将 SVMemAgent 与一系列启发式及最先进（state-of-the-art）的帧选择基线方法进行对比。为确保比较的公平性，我们根据这些基线是否满足问题的核心约束条件进行分类，即在在线流媒体场景下、视频时长未知的情况下进行与查询无关（query-agnostic）的帧选择。直接可比的基线均在相同的严格在线设置和内存预算下进行评估，且无法访问未来帧或用户查询。相比之下，离线方法和感知查询的方法则单独报告。我们在表 1 中总结了所有基线方法。

## 4.1 视频基准测试结果

与严格在线流式基线的比较。表2在严格在线流式设置下，将SVMemAgent与启发式和最先进的帧选择基线进行了对比。在该设置中，帧选择过程中无法获取未来帧、视频总时长和查询信息。在这些约束条件下，SVMemAgent在平均准确率方面始终优于其他竞争方法。例如，当与InternVL3.5-8B集成时，SVMemAgent相较于Flash-VStream将平均准确率提升了1.7%。值得注意的是，尽管SVMemAgent在使用GRPO训练时以InternVL3.5-2B作为奖励模型，但它能有效泛化到不同的主干视频语言模型Qwen3-VL-8B。具体而言，SVMemAgent在平均准确率上超越了TimeChat-Online达2.3%，证明了所学习记忆策略的跨模型迁移能力。 与宽松在线或离线基线的比较。在表3中，我们进一步将SVMemAgent与在宽松在线或离线设置下评估的基线进行比较。在这些设置中，帧选择过程可以利用额外信息，如视频总时长、查询信息或两者兼有。尽管可用信息显著较少，SVMemAgent仍优于大多数竞争方法。特别是，当使用InternVL3.5-8B进行评估时，尽管SVMemAgent在帧选择期间完全无法访问用户查询，其性能仍比利用查询信息进行关键帧选择的StreamChat高出1.8%。总体而言，这些结果表明，SVMemAgent学习了一种自适应的记忆维护策略，能够在严格在线约束下依次丢弃并替换帧，同时达到与信息访问权限更强的方法相当的性能水平。

Table 3: Comparison with baselines under relaxed online or offline settings.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Methods</td><td colspan="2">Setting assumptions</td><td colspan="3">Offline video benchmarks</td><td>Online video benchmark</td><td rowspan="2">Average</td></tr><tr><td>Unknown Query</td><td>Unknown Duration</td><td>VideoMME</td><td>LongVideoBench</td><td>EgoSchema</td><td>RVS-Ego</td></tr><tr><td rowspan="6">InternVL3.5-8B</td><td>Uniform</td><td>√</td><td>✗</td><td>61.3</td><td>57.4</td><td>55.4</td><td>53.9</td><td>57.0</td></tr><tr><td>Random</td><td>√</td><td>✗</td><td>59.7</td><td>57.5</td><td>55.4</td><td>53.9</td><td>56.6</td></tr><tr><td>Clustering</td><td>√</td><td>✗</td><td>62.5</td><td>58.4</td><td>55.0</td><td>53.0</td><td>57.2</td></tr><tr><td>StreamChat [24]</td><td>✗</td><td>√</td><td>58.9</td><td>59.3</td><td>52.2</td><td>52.0</td><td>55.6</td></tr><tr><td>AKS [22]</td><td>✗</td><td>✗</td><td>61.6</td><td>60.4</td><td>54.4</td><td>53.5</td><td>57.5</td></tr><tr><td>M-LLM Selector [9]</td><td>✗</td><td>✗</td><td>53.8</td><td>51.9</td><td>49.0</td><td>42.3</td><td>49.2</td></tr><tr><td></td><td>SVMemAgent (ours)</td><td>√</td><td>√</td><td>61.5</td><td>58.5</td><td>55.6</td><td>54.1</td><td>57.4</td></tr><tr><td rowspan="6">Qwen3-VL-8B</td><td>Uniform</td><td>√</td><td>✗</td><td>61.1</td><td>58.3</td><td>75.2</td><td>58.5</td><td>63.3</td></tr><tr><td>Random</td><td>√</td><td>✗</td><td>59.8</td><td>57.1</td><td>72.2</td><td>58.8</td><td>62.0</td></tr><tr><td>Clustering</td><td>√</td><td>✗</td><td>62.2</td><td>58.0</td><td>75.0</td><td>59.7</td><td>63.7</td></tr><tr><td>StreamChat [24]</td><td>✗</td><td>√</td><td>59.4</td><td>60.3</td><td>71.8</td><td>58.1</td><td>62.4</td></tr><tr><td>AKS [22]</td><td>✗</td><td>✗</td><td>61.6</td><td>61.1</td><td>75.0</td><td>59.0</td><td>64.2</td></tr><tr><td>M-LLM Selector [9]</td><td>✗</td><td>✗</td><td>52.0</td><td>50.4</td><td>62.5</td><td>41.0</td><td>51.5</td></tr><tr><td></td><td>SVMemAgent (ours)</td><td>√</td><td>√</td><td>60.6</td><td>58.0</td><td>76.2</td><td>58.8</td><td>63.4</td></tr></table>

Table 4: Effect of each training stage.  

Table 5: Effect of each branch.

<table><tr><td>Model</td><td colspan="2">Cold-start GRPO</td><td colspan="2">Offline Online</td><td>Average</td></tr><tr><td rowspan="2">InternVL3.5-8B</td><td>√</td><td></td><td>57.9</td><td>52.9</td><td>56.7</td></tr><tr><td>√</td><td>√</td><td>58.5</td><td>54.1</td><td>57.5</td></tr><tr><td rowspan="2">Qwen3-VL-8B</td><td>√</td><td></td><td>64.1</td><td>58.2</td><td>62.6</td></tr><tr><td>√</td><td>√</td><td>64.9</td><td>58.8</td><td>63.4</td></tr></table>

<table><tr><td>Model</td><td colspan="2">Temporal Semantic</td><td colspan="2">Offline Online</td><td>Average</td></tr><tr><td rowspan="3">InternVL3.5-8B</td><td>√</td><td></td><td>57.6</td><td>54.1</td><td>56.8</td></tr><tr><td></td><td>√</td><td>55.5</td><td>51.4</td><td>54.5</td></tr><tr><td>√</td><td>√</td><td>58.5</td><td>54.1</td><td>57.5</td></tr><tr><td rowspan="3">Qwen3-VL-8B</td><td>√</td><td></td><td>63.7</td><td>58.2</td><td>62.4</td></tr><tr><td></td><td>√</td><td>62.2</td><td>54.6</td><td>60.3</td></tr><tr><td>√</td><td>√</td><td>64.9</td><td>58.8</td><td>63.4</td></tr></table>

## 4.2 消融实验

我们对 SVMemAgent 各训练阶段进行了消融研究，并分析了其时间和语义分支。此外，我们评估了在不同内存预算下的推理时性能。各训练阶段的性能如表 4 所示，在冷启动训练后应用 GRPO 始终能提升两种主干模型的性能，平均增益为 0.8%。这表明 GRPO 中的任务驱动奖励监督比启发式伪标签监督更能优化策略，使智能体能够选择在多种查询下均具有广泛适用性的帧。各分支的效果如表 5 所示，仅使用时间分支优于仅使用语义分支，表明在视频时长未知的情况下，维持记忆的时间一致性是查询无关型记忆维护的稳健策略。结合两个分支在两种主干模型上均取得了最佳结果，突显了联合考虑时间覆盖率和信息内容保留的必要性。

奖励模型的影响。表6中，我们通过将GRPO训练期间使用的奖励模型从InternVL3.5-2B替换为Qwen3-VL-2B，进一步评估了SVMemAgent对奖励模型的敏感性。使用Qwen3-VL-2B训练的策略取得了几乎相同的性能表现：当分别使用InternVL3.5-8B和Qwen3-VL-8B作为下游视频语言模型进行评估时，平均准确率差异仅为0.1%和0.3%。这些结果表明，SVMemAgent学习到了一个鲁棒的策略，该策略在很大程度上对奖励模型的选择不敏感。 内存预算扩展。图3a展示了推理阶段内存预算从K=4变化至K=64时的影响。尽管SVMemAgent仅在K=16的条件下进行训练，但在大多数内存预算下，其性能均持续优于其他在线帧选择基线方法。这些结果表明，所提出的策略学习到了可扩展的内存管理行为，能够泛化到不同的内存容量场景中。

Table 6: Results with different reward models.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Reward model</td><td colspan="3">Offline video benchmarks</td><td>Online video benchmark</td><td rowspan="2">Average</td></tr><tr><td>VideoMME</td><td>LongVideoBench</td><td>EgoSchema</td><td>RVS-Ego</td></tr><tr><td rowspan="2">InternVL3.5-8B</td><td>Qwen3-VL-2B</td><td>61.4</td><td>58.9</td><td>55.0</td><td>53.9</td><td>57.3</td></tr><tr><td>InternVL3.5-2B</td><td>61.5</td><td>58.5</td><td>55.6</td><td>54.1</td><td>57.4</td></tr><tr><td rowspan="2">Qwen3-VL-8B</td><td>Qwen3-VL-2B</td><td>61.1</td><td>57.7</td><td>75.0</td><td>58.4</td><td>63.1</td></tr><tr><td>InternVL3.5-2B</td><td>60.6</td><td>58.0</td><td>76.2</td><td>58.8</td><td>63.4</td></tr></table>

![](images/3.jpg)  
(a)

![](images/4.jpg)  
(b)

![](images/5.jpg)  
(c)  
Fig. 3: (a) Performance across different memory budgets, measured by the number of stored frames; (b) performance across different query arrival times; and (c) performance across varying levels of query novelty. Query novelty is computed as the mean cosine distance between a test-query embedding and its 10 nearest training-query embeddings, obtained using Sentence-BERT [19]. Higher values indicate that the query is more out-of-distribution relative to the training queries.

## 4.3 分析

为深入理解 SVMemAgent 为何在在线流式处理约束下表现优异，我们进行了详尽的分析。SVMemAgent 对查询到达时间的变化是否具有鲁棒性？图 3b 评估了 SVMemAgent 在不同查询到达时间范围内的性能。尽管训练期间的平均查询到达时间为 196 秒，但 SVMemAgent 在所有评估的到达时间下均持续优于基线方法。这一结果表明，所学习的内存维护策略能够泛化至超出训练时的到达分布；尽管模型事先不知晓用户查询的具体到达时间，这也凸显了其在现实世界流式应用中的适用性。

Table 7: Ablation studies on DAAD.

<table><tr><td rowspan="2">Models</td><td colspan="2">InternVL3.5</td><td colspan="2">Qwen3-VL</td></tr><tr><td colspan="2">w/o DAAD w/ DAAD</td><td colspan="2">w/o DAAD w/ DAAD</td></tr><tr><td>Average</td><td>56.3</td><td>57.4</td><td>62.9</td><td>63.4</td></tr></table>

Table 8: Per-frame latency breakdown of SVMemAgent under the strict online setting.

<table><tr><td></td><td colspan="3">Image Enc. Semantic Temporal</td><td>Total</td></tr><tr><td># of Params. (M)</td><td>85.7</td><td>86.8</td><td>23.1</td><td>195.6</td></tr><tr><td>Latency (ms/frame)</td><td>7.0</td><td>6.8</td><td>2.2</td><td>16.2 (61.7 FPS)</td></tr></table>

SVMemAgent 在面对未见过的查询时是否具有良好的泛化能力？由于 SVMemAgent 在流式处理过程中无需访问查询即可执行帧选择，且仅使用每个视频对应的四个查询的任务驱动奖励进行训练，因此评估所学策略在查询分布偏移下的鲁棒性至关重要。为此，我们针对查询新颖性（query novelty）所引发的查询分布偏移进行评估，该指标定义为每个 Sentence-BERT 测试查询嵌入与其最近的 10 个训练查询嵌入之间的平均余弦距离 [19]。如图 3c 所示，SVMemAgent 在整个查询新颖性范围内均持续优于所有基线方法，表明所学策略即使在面对与训练期间遇到的查询显著不同的新查询时，也能有效泛化。

哪些样本会被 DAAD 折扣？我们观察到，尽管每次推演（rollout）包含一组多样的帧，但在 $D_{Jac} = 0.9$ 的情况下，定义为负损失的结果奖励已经很高，且跨推演的变化微乎其微，标准差 $\text{std}(R) = 0.000003$。这表明奖励主要取决于查询本身，而非帧选择策略。例如，对于“为什么某人在走平衡木时伸展双臂”这一问题，仅凭语言偏见即可回答，即“为了保持平衡”。因此，基于语言偏见的查询-答案对引入了噪声监督信号，这可能导致使用原始优势（advantages）进行策略优化时不稳定。相比之下，DAAD 成功识别了此类情况，并赋予优势折扣分数 $\alpha = 0$，将其优势降低至 $\hat{A} = 0$。这防止了噪声监督对帧选择策略学习产生不利影响。如表 7 所示，引入 DAAD 始终能比未引入 DAAD 的变体提升性能，证明了其在稳定策略优化方面的有效性。SVMemAgent 学习了何种策略？给定一段以一名男子讲述旅行经历为主、穿插少量短场景的视频，SVMemAgent 隐式地学会了避免冗余的“说话人头”（talking-head）帧，转而保留来自较少见场景的帧，因为这些场景更有可能包含与下游问题相关的信息。当长时间的谈话场景已存储在记忆中时，SVMemAgent 会反复用描绘相似谈话场景的新输入帧替换相同的记忆槽位。此外，当记忆中已包含足够的谈话场景信息时，它会进一步丢弃此类帧。结果，所学策略成功保留了一段该男子展示照片的短片，这对于回答下游问题“在该男子展示的照片中，哪张照片最先出现？”至关重要。相比之下，离线均匀采样反复选择该男子讲话的视觉相似帧，导致记忆状态高度冗余并给出错误答案。

SVMemAgent 展现出的另一个引人关注的行为是其保留包含文本信息帧的倾向。这种涌现行为是通过在不同问答对上的任务驱动奖励进行 GRPO 训练而习得的，表明智能体认识到文本内容是下游视频问答（VideoQA）的决定性证据。例如，给定一个展示某人涂抹口红的视频，且下游问题询问所使用的第一个口红的产品编号。SVMemAgent 识别并保留了包含产品编号的关键帧，从而使视频大语言模型（VideoLLM）能够生成正确答案。相比之下，离线均匀采样捕获的是视觉上重复且信息量较少的帧，最终导致答案错误。总体而言，与离线均匀采样相比，存储在内存中的含文本帧比例从 33.8% 增加到 40.8%，这表明 SVMemAgent 隐式地将文本内容视为未来问答的有价值信息来源，并在内存维护过程中优先保留此类帧。效率分析。在推理阶段，参数量为 195.6M 的轻量级 SVMemAgent 会在每一帧到达时被调用，仅利用当前内存状态和输入帧来更新内存。如表 8 所示，SVMemAgent 实现了 61.7 FPS 的内存维护速度，在严格的在线设置下，每帧仅增加 16.2 ms 的额外延迟。

## 5 结论

我们提出了 SVMem，这是一种针对严格在线视频理解的记忆建模方法。在该设定下，视频帧按顺序到达，总流时长未知，且在记忆维护阶段无法获取查询信息。基于此建模框架，我们设计了 SVMemAgent，通过丢弃与替换决策来维持紧凑的流式记忆。SVMemAgent 采用 GRPO 进行训练，并结合任务驱动奖励，使其能够在不访问查询或未来帧的情况下，学习用于选择信息量丰富帧的通用先验知识。在多个视频基准上的实验表明，尽管离线方法通常假设拥有更强的信息访问权限，SVMemAgent 仍一致优于在线帧选择基线方法及大多数离线方法。

## References

1. Bai, S., Cai, Y., Chen, R., Chen, K., Chen, X., Cheng, Z., Deng, L., Ding, W., Gao, C., Ge, C., et al.: Qwen3-vl technical report. arXiv preprint arXiv:2511.21631 (2025)

2. Chen, J., Lv, Z., Wu, S., Lin, K.Q., Song, C., Gao, D., Liu, J.W., Gao, Z., Mao, D., Shou, M.Z.: Videollm-online: Online video large language model for streaming video. In: CVPR (2024)

3. Chen, Y., Xue, F., Li, D., Hu, Q., Zhu, L., Li, X., Fang, Y., Tang, H., Yang, S., Liu, Z., et al.: Longvila: Scaling long-context visual language models for long videos. arXiv preprint arXiv:2408.10188 (2024)

4. Di, S., Yu, Z., Zhang, G., Li, H., Zhong, T., Cheng, H., Li, B., He, W., Shu, F., Jiang, H.: Streaming video question-answering with in-context video kv-cache retrieval. In: ICLR (2025)

5. Feng, K., Gong, K., Li, B., Guo, Z., Wang, Y., Peng, T., Wu, J., Zhang, X., Wang, B., Yue, X.: Video-r1: Reinforcing video reasoning in mllms. In: NeurIPS (2025)

6. Feng, K., Zhang, M., Li, H., Fan, K., Chen, S., Jiang, Y., Zheng, D., Sun, P., Zhang, Y., Sun, H., et al.: Onethinker: All-in-one reasoning model for image and video. In: CVPR (2026)

7. Fu, S., Yang, Q., Li, Y.M., Peng, Y.X., Lin, K.Y., Wei, X., Hu, J.F., Xie, X., Zheng, W.S.: Vispeak: Visual instruction feedback in streaming videos. arXiv preprint arXiv:2503.12769 (2025)

8. He, B., Li, H., Jang, Y.K., Jia, M., Cao, X., Shah, A., Shrivastava, A., Lim, S.N.: Ma-lmm: Memory-augmented large multimodal model for long-term video understanding. In: CVPR (2024)

9. Hu, K., Gao, F., Nie, X., Zhou, P., Tran, S., Neiman, T., Wang, L., Shah, M., Hamid, R., Yin, B., et al.: M-llm based video frame selection for efficient video understanding. In: CVPR (2025)

10. Huang, Z., Li, X., Li, J., Wang, J., Zeng, X., Liang, C., Wu, T., Chen, X., Li, L., Wang, L.: Online video understanding: A comprehensive benchmark and memory-augmented method. In: CVPR (2025)

11. Ko, D., Lee, J., Kang, W.Y., Roh, B., Kim, H.: Large language models are temporal and causal reasoners for video question answering. In: EMNLP (2023)

12. Li, W., Hu, B., Shao, R., Shen, L., Nie, L.: Lion-fs: Fast & slow video-language thinker as online video assistant. In: CVPR (2025)

13. Li, X., Wang, Y., Yu, J., Zeng, X., Zhu, Y., Huang, H., Gao, J., Li, K., He, Y., Wang, C., et al.: Videochat-flash: Hierarchical compression for long-context video modeling. arXiv preprint arXiv:2501.00574 (2024)

14. Li, X., Yan, Z., Meng, D., Dong, L., Zeng, X., He, Y., Wang, Y., Qiao, Y., Wang, Y., Wang, L.: Videochat-r1: Enhancing spatio-temporal perception via reinforcement fine-tuning. In: NeurIPS (2025)

15. Liu, J., Yu, Z., Lan, S., Wang, S., Fang, R., Kautz, J., Li, H., Alvare, J.M.: Streamchat: Chatting with streaming video. arXiv preprint arXiv:2412.08646 (2024)

16. Liu, Z., Sun, Z., Zang, Y., Dong, X., Cao, Y., Duan, H., Lin, D., Wang, J.: Visual-rft: Visual reinforcement fine-tuning. In: ICCV (2025)

17. Qian, R., Ding, S., Dong, X., Zhang, P., Zang, Y., Cao, Y., Lin, D., Wang, J.: Dispider: Enabling video llms with active real-time interaction via disentangled perception, decision, and reaction. arXiv preprint arXiv:2501.03218 (2025)

18. Qian, R., Dong, X., Zhang, P., Zang, Y., Ding, S., Lin, D., Wang, J.: Streaming long video understanding with large language models. In: NeurIPS (2024)

19. Reimers, N., Gurevych, I.: Sentence-bert: Sentence embeddings using siamese bert-networks. In: EMNLP (2019)

20. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al.: Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300 (2024)

21. Siméoni, O., Vo, H.V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., et al.: Dinov3. arXiv preprint arXiv:2508.10104 (2025)

22. Tang, X., Qiu, J., Xie, L., Tian, Y., Jiao, J., Ye, Q.: Adaptive keyframe sampling for long video understanding. In: CVPR (2025)

23. Wang, W., Gao, Z., Gu, L., Pu, H., Cui, L., Wei, X., Liu, Z., Jing, L., Ye, S., Shao, J., et al.: Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. arXiv preprint arXiv:2508.18265 (2025)

24. Xiong, H., Yang, Z., Yu, J., Zhuge, Y., Zhang, L., Zhu, J., Lu, H.: Streaming video understanding and multi-round interaction with memory-enhanced knowledge. In: ICLR (2025)

25. Yao, L., Li, Y., Wei, Y., Li, L., Ren, S., Liu, Y., Ouyang, K., Wang, L., Li, S., Li, S., et al.: Timechat-online: 80% visual tokens are naturally redundant in streaming videos. arXiv preprint arXiv:2504.17343 (2025)

26. Zhang, B., Li, K., Cheng, Z., Hu, Z., Yuan, Y., Chen, G., Leng, S., Jiang, Y., Zhang, H., Li, X., et al.: Videollama 3: Frontier multimodal foundation models for image and video understanding. arXiv preprint arXiv:2501.13106 (2025)

27. Zhang, H., Wang, Y., Tang, Y., Liu, Y., Feng, J., Jin, X.: Flash-vstream: Efficient real-time understanding for long video streams. In: ICCV (2025)

28. Zhang, Y., Wu, J., Li, W., Li, B., Ma, Z., Liu, Z., Li, C.: Video instruction tuning with synthetic data. arXiv preprint arXiv:2410.02713 (2024)