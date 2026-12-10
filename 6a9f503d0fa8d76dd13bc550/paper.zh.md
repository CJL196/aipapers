# ShallowStream：面向流式视频理解的浅层索引与深层应答

Jitai Hao $^{1,*}$ Ke Yang $^{1,*}$ Qiang Huang $^{1,\dagger}$ Jun Yu $^{1,\dagger}$ $^{1}$ 哈尔滨工业大学（深圳）
*同等贡献。†通讯作者。

## 摘要

流式视频理解是具身智能、自动驾驶、工业监控、安防预警及可穿戴助手等实际场景中的一项关键能力。然而，利用多模态大语言模型（MLLMs）处理连续视频流面临极高的计算开销。现有工作已探索通过视觉词元剪枝、词元合并、量化、按需帧检索和上下文卸载来降低流式处理开销。然而，多数现有方法忽视了模型深度这一维度。对逐帧输入的MLLM反复执行全深度预填充开销巨大，不仅带来沉重的计算负担，还会导致KV缓存规模随预填充深度呈线性增长。为应对上述挑战，我们提出ShallowStream，这是一种新颖的框架，利用MLLM的浅层网络同步完成帧编码与检索索引构建。在视频流处理过程中，ShallowStream基于浅层网络的KV缓存维持一个常驻的轻量级索引。在查询响应阶段，我们利用浅层网络生成的注意力分数对上下文帧进行打分，并采用多样性感知选择策略检索精准且完备的参考证据。ShallowStream的性能与当前最强的流式方法持平，同时将每帧预填充开销最高降低52.1倍，10秒的端到端延迟最高降低11.9倍。
进行中 通讯作者：{huangqiang, yujun}@hit.edu.cn 代码仓库：https://github.com/CURRENTF/ShallowStream

## 1 引言

近年来，多模态大语言模型（MLLMs）在多种视觉任务中展现出强大的能力 $[2, 3, 9]$。在此进展的推动下，流式视频理解因其在具身智能、自动驾驶、监控与预警、AR眼镜、体育解说、健身指导等场景中的直接应用价值而日益重要 $[4, 10, 21, 24]$。在离线长视频理解中，完整的视频内容与查询问题在推理前均已完备。相比之下，流式视频理解要求模型对连续的视频流进行因果式处理，且无法预知未来的查询内容。此类流式工作负载呈现显著的不对称性：视频帧持续抵达，而查询请求则间歇性触发。

![](images/1.jpg)  
Figure 1 Continuous-stream efficiency. Per-frame prefill and end-to-end latency with one query every 10s. Latency are normalized to ShallowStream. Performance is the full OVO-Bench average.

在查询无关的流式处理阶段，模型会持续编码传入内容并维护历史上下文，此时未来的问题尚未知晓。在查询响应阶段，它识别并检索相关证据以回答突发的查询。因此，传入的视频帧构成主导的稳态工作负载，而查询请求则十分稀疏，这使得逐帧预填充成为首要的系统开销。如图1所示，现有代表性方法产生了巨大的逐帧预填充开销，直接导致严重的端到端延迟。综上所述，以往的视频流式处理工作面临三大挑战： \- 昂贵的流式处理（流式处理）。许多以KV为核心的方法在未获知未来问题前，通过完整的Transformer堆栈对每一个视频帧进行预填充 $[10, 19, 47]$ 。后续的缓存缩减操作会降低保留的上下文规模与GPU显存占用，但计算开销已然产生，且构建了可能永远不会被注意力机制访问的深层KV缓存。 \- 有损的证据精简（流式处理）。通过对不断扩张的历史KV缓存采用查询无关的压缩、合并或淘汰策略来降低内存占用，可能会丢弃未来回溯查询所需的关键证据 $[8, 19, 22, 47]$ 。反之，保留完整的视频状态虽能防止信息丢失，却会导致难以承受的显存消耗，且往往依赖于带宽受限的卸载机制 $[10, 18]$ 。 \- 低效的历史利用（查询响应）。始终将历史信息附加到当前上下文中会增加延迟并干扰对当前场景的感知 $[31]$ ，而按需方法可能在决定是否激活历史信息之前，需要执行缓慢的答案级推理 $[23, 54]$ 。我们观察到，在流式视频理解任务中，仅利用模型的浅层网络作为检索器，已足以识别与问题相关的历史证据。如图2所示，Qwen3-VL-8B [2] 和 LLaVA-OneVision-7B [20] 分别在全部28层和32层结构中的第4层与第3层就已展现出强大的检索能力。基于这一观察，我们提出ShallowStream，这是一种新型架构，它将轻量级的查询无关流式处理与选择性的查询响应解耦。在OVO-Bench上，ShallowStream的性能与最强的现有流式方法 $[10, 23, 27, 53]$ 相当，同时大幅降低了计算开销。如图1所示，对于长视频，它将逐帧预填充耗时与10秒端到端延迟分别最高降低52.1倍与11.9倍。这些结果共同确立了一个极具优势的效率-性能运行点，适用于连续视频流。具体而言，ShallowStream通过两阶段设计系统地解决了上述挑战： \- 浅层编码：在连续流式处理期间，ShallowStream仅通过语言Transformer的浅层处理传入的视频数据单元，通过规避不必要的深层预填充，大幅削减了稳态计算开销。 \- 全历史视觉索引：它从浅层KV构建轻量级视觉索引，在无需为整个视频流维持全深度状态的情况下保留对历史证据的访问权限；可选的长聚类压缩技术可稳定长序列历史下的内存占用。 \- 选择性查询响应：接收到查询后，一个轻量级的查询Logit门控评估检索需求，避免昂贵的推理轮次，仅在检索到的历史证据和近期上下文上触发全深度处理。借此，ShallowStream将查询无关的流式处理与查询响应解耦，有效推迟了高昂的深度计算，直至传入的问题明确标识出需要进行全深度处理的历史证据。进而，它在维持极小流处理期预填充开销的同时，保留了对过往视觉证据的访问能力以支持回溯推理，实现了优异的运行点。

## 2 相关工作

流式视频理解。与离线长视频理解（即在推理前即可获取完整视频和问题）不同，流式视频理解基于持续增长的因果视频流：视频帧依次到达，未来观测信息不可获取，且用户的提问可能在任意时刻发生 $[4, 10, 21, 24, 27, 28, 31, 37, 47, 48]$ 。因此，流式视频系统通常涉及两个阶段。在与查询无关的流处理阶段，模型持续编码传入的视觉内容，并维护可复用的历史信息；在查询响应阶段，模型负责判断是否需要调用历史信息、定位相关证据，进而生成问题的答案。

查询无关的流式处理。在对未来问题未知的前提下，现有方法通常通过循环记忆、KV缓存管理或紧凑视觉表征来构建历史表征。VideoStreaming $[28]$ 在视频片段间传递记忆，而 VideoLLaMB $[37]$ 则借助循环记忆桥接将其串联。以KV为核心的方法为已准入的视觉内容构建逐层状态：ReKV $[10]$ 将完整的视频K/V存储于RAM或磁盘中，StreamKV $[8]$ 采用分段自适应压缩，而 StreamMem $[47]$、InfiniPot-V $[19]$ 与 HERMES $[53]$ 则分别利用代理查询注意力、时间冗余与值归一化，以及层次化近期性与注意力线索来限制缓存容量。在KV管理之外，TimeChat-Online $[49]$ 与 StreamingTOM $[7]$ 在多模态大模型执行完整预填充前对视觉词元进行精简，Vista $[25]$ 则建立紧凑的场景摘要索引，同时将高分辨率帧驻留于CPU内存中。在此阶段，ShallowStream 通过将历史信息保留于轻量级浅层索引中以缓解内存压力，并支持对长流式数据实施可选压缩。

查询阶段回答。在查询时，现有方法或复用已存储的记忆，或检索与查询相关的证据。StreamMem $[47]$、InfiniPot-V $[19]$ 与 HERMES $[53]$ 直接复用压缩的 KV 缓存，而 ReKV $[10]$、StreamKV $[8]$、LiveVLM $[27]$ 及 V-Rex $[18]$ 则检索历史状态。StreamingTOM $[7]$ 从量化记忆中提取词元组，Vista $[25]$ 则召回附带高分辨率内容的索引场景。然而，如 SimpleStream $[31]$ 所示，若对每个查询均依赖历史记忆，虽有利于回溯性问答，却会削弱对当前场景的感知能力。OASIS $[23]$ 与 WeaveTime $[54]$ 改为仅在当前证据不足或不确定性较高时触发检索，但这需先执行一次用于路由的答案级推理，且在激活检索后还需再进行一轮推理。相比之下，ShallowStream 采用轻量级门控机制，仅在门控激活后才对选定的历史证据或近期上下文执行全深度预填充，从而避免了为作出路由决策而进行的高开销多模态大模型推理过程。

## 3 观察

背景与符号说明。在流式视频理解任务中，视频按因果顺序依次到达，构成视频单元序列 $X = \{x_{t}\}_{t=1}^{\infty}$ ，其中 $x_{t}$ 表示第 $t$ 个单元。各单元包含的采样帧数因模型而异：Qwen3-VL 为 2 帧，LLaVA-OneVision 为 1 帧。在任意查询时刻 $T$，系统仅能访问已观测到的前缀 $X_{\leq T} = \{x_{t}\}_{t=1}^{T}$ ；既无法获知未来视频 $X_{>T}$ ，也无法提前得知用户在该时刻将提出的问题 $q_{T}$ 。为简洁起见，下文若无歧义，将 $q_{T}$ 简记为 $q$，模型生成的答案简记为 $y$。

![](images/2.jpg)

![](images/3.jpg)  
Figure 2 Layer-wise retrieval capability and stream-time prefill cost on LVBench. The left and right plots show results for Qwen3-VL-8B and LLaVA-OneVision-7B, respectively. We vary only the layer used for video-question matching. Latency is measured per video unit.

我们以一个预训练的多模态大语言模型（MLLM）作为基础模型。该模型由视觉编码器 $E_{v}$ 和一个包含 $L$ 层的语言 Transformer $F = \{F^{i}\}_{i=0}^{L-1}$ 构成。视觉编码器将每个视频单元 $x_{t}$ 映射为一组视觉词元，其视觉词元索引集记为 $P_{t}$；第 $i$ 层 $F^{i}$ 将输入隐藏状态 $H_{t}^{i}$ 映射至 $H_{t}^{i+1}$，并输出键/值状态 $K_{t}^{i}$ 与 $V_{t}^{i}$。我们将剪枝边界 $P \ll L$ 定义为首个深层的索引。据此，区间 $[0, P)$ 内的层构成浅层 MLLM，区间 $[P, L)$ 内的层构成深层 MLLM，两者的并集则构成完整 MLLM。 观察发现：浅层足以胜任检索任务。我们的实证研究表明，在流式视频理解中，浅层 MLLM 表征具备从长期历史中筛选出与问题相关视频单元的充足能力。这一现象也与先前的研究结论相吻合，即浅层与中间层表征可能蕴含更丰富的语义信息 $[16, 26, 44]$ 。为将该检索能力与下游的答案生成过程相隔离，我们在 LVBench $[35]$ 数据集上，基于我们提出的注意力 Sink 流式时间预填充配置 $[10]$ 开展了实验。具体而言，我们利用不同候选层级的表征对历史视频单元进行排序，随后仅将全深度模型应用于得分最高的单元以生成答案（有关密集全历史记录对照实验的详情见附录 A.3）。如图 2 所示，检索能力在浅层即可显现，而流式计算成本则随网络深度增加而持续攀升。受此启发，ShallowStream 仅使用浅层 MLLM 进行连续视频编码与证据索引，并将高耗时的全深度计算推迟至问题抵达时再行执行，且严格将其限定于检索所得的证据之上。

## 4 浅层流

我们提出ShallowStream，将查询无关的流处理与查询阶段响应解耦。高频流处理阶段仅执行浅层MLLM预填充，并维护轻量级的全历史视觉索引。在低频查询阶段，查询Logit门控判定是否需调用历史证据，浅层索引负责定位相关单元，且全深度预填充仅分配给选定的视频单元。图3展示了该端到端流水线。第4.1节详述查询无关的浅层索引构建方法，涵盖逐单元浅预填充、全历史缓存维护与单元级视觉索引。第4.2节阐述查询Logit路由、浅层证据检索及选择性全深度答案生成。

![](images/4.jpg)  
Figure 3 Overview of ShallowStream. Incoming video units are processed only by the shallow MLLM layers to build a lightweight visual memory. At query time, a query-logit gate determines whether historical retrieval is needed; when activated, shallow-layer attention scoring, cross-layer frame voting, and max-min diversity selection identify the evidence frame to retrieve. The selected history and recent context are then processed by the full-depth MLLM for answer generation. Under a constrained memory budget, the optional long-cluster module compresses older units into fixed-size representatives.

## 4.1 查询无关的浅层索引构建

流式浅层预填充。在流式视频场景中，需依次处理每个视频单元以实时响应传入查询。每个到达的视频单元被编码为 $H_{t}^{0} = E_{\mathrm{v}}(x_{t})$，并仅通过浅层网络 $[0, P)$ 处理以生成用于检索的键值（KV）。在细粒度记忆中，我们同时保留 $H_{t}^{0}$ 与各浅层状态，使得后续被选中的单元能够直接从第 $0$ 层输入语言 Transformer，而无需存储全深度的 KV 缓存。在可选的长聚类模式下，较早的单元级状态将由下文定义的固定大小代表元进行替换。

$$
\left(\boldsymbol {H} _ {t} ^ {i + 1}, \boldsymbol {K} _ {t} ^ {i}, \boldsymbol {V} _ {t} ^ {i}\right) = F ^ {i} \left(\boldsymbol {H} _ {t} ^ {i}; \mathcal {C} _ {t - 1} ^ {i}\right), \qquad i = 0, \ldots , P - 1.\tag{1}
$$

此处，$C_{t-1}^{i}$ 表示第 $i$ 层可访问的因果流式 KV 缓存。通过跳过深层 $F^{P}, \ldots, F^{L-1}$，ShallowStream 将每个词元的模型计算量从 L 层降低至 P 层。全历史浅层缓存。为便于查询访问远端历史信息，ShallowStream 在每个浅层均保留所有已观测词元的键值对（KVs）：

$$
C _ {T} ^ {\mathrm{shallow}} = \left\{\left(\boldsymbol {K} _ {1: T} ^ {i}, \boldsymbol {V} _ {1: T} ^ {i}\right) \right\} _ {i = 0} ^ {P - 1}.\tag{2}
$$

此处，$K_{1:T}^{i}$与$V_{1:T}^{i}$表示在第$i$层拼接$x_{1},\ldots,x_{T}$的键值（K/V）后的结果。针对每个单元$x_{t}$，我们将其视觉编码、浅层KV缓存及时间戳统一记录为$m_{t}=\{H_{t}^{0},(K_{t}^{i},V_{t}^{i})_{i=0}^{P-1},t\}$。这些键值缓存使得查询向量能够在层$[0, P)$的各层中有效关注历史视频内容。为便于证据检索，我们在每一浅层均保留了视觉词元的键向量。单元级多样性描述符。通过对最后一层浅层中的$P_{t}$个原始键求平均，并进行$\ell_{2}$归一化，我们获得固定长度的单元描述符：

$$
\boldsymbol {k} _ {t} = \operatorname{Norm} \left(\frac {1}{| \mathcal {P} _ {t} |} \sum_ {p \in \mathcal {P} _ {t}} \operatorname{vec} \left(\boldsymbol {K} _ {t, p} ^ {P - 1}\right)\right),\tag{3}
$$

其中，$\text{vec}(\cdot)$ 将所有键头展平，且 $\text{Norm}(z) = z/\|z\|_{2}$ 为L2归一化。该紧凑表征支持记忆管理与多样性感知选择，而未池化的浅层键则保留了细粒度检索信号。历史与近期证据集。我们将流式记忆 $M_{T}$ 按查询时刻的角色进行划分：最新的 $N_{r}$ 个单元构成近期上下文 $R_{T}$，其余部分构成历史上下文 $H_{T}$：

$$
\mathcal {M} _ {T} = \mathcal {H} _ {T} \cup \mathcal {R} _ {T}, \qquad \mathcal {R} _ {T} = \{m _ {t} \mid T - N _ {r} <   t \leq T \}, \quad \mathcal {H} _ {T} = \mathcal {M} _ {T} \setminus \mathcal {R} _ {T}.\tag{4}
$$

两个池均在所有浅层保留KV缓存。为维持当前场景感知，近期上下文始终被保留，而历史单元仅针对需要回溯证据的查询进行选取。可选的上下文压缩。当$M_{T}$超过保留历史预算B时，可选模块会将较旧的历史信息压缩为长期簇$L_{T}$，同时详细保留$R_{T}$与近期历史$S_{T} \subset H_{T}$：

$$
\mathcal {M} _ {T} ^ {(B)} = \left\{ \begin{array}{l l} \mathcal {H} _ {T} \cup \mathcal {R} _ {T}, & \mathrm{Mem} (\mathcal {M} _ {T}) \leq B, \\ \mathcal {L} _ {T} \cup \mathcal {S} _ {T} \cup \mathcal {R} _ {T}, & \mathrm{Mem} (\mathcal {M} _ {T}) > B. \end{array} \right.\tag{5}
$$

长期聚类在时间相邻的单元上以增量方式构建。当移出详细窗口的单元其特征描述符 $k_{t}$ 与质心 $c_{j}$ 相似度足够高时，该单元将并入最新簇 $C_{j}$；否则将创建新簇。对于规模为 $n_{j}$ 的簇，其分配与质心更新为：

$$
C (m _ {t}) = \left\{ \begin{array}{l l} C _ {j}, & \boldsymbol {k} _ {t} ^ {\top} \boldsymbol {c} _ {j} \geq \tau , \\ C _ {j + 1}, & \text { otherwise }, \end{array} \right. \quad \boldsymbol {c} _ {j} \leftarrow \text { Norm } \bigg (\frac {n _ {j} \boldsymbol {c} _ {j} + \boldsymbol {k} _ {t}}{n _ {j} + 1} \bigg).\tag{6}
$$

每个簇维护固定大小的代表性浅层KV，并通过滑动平均进行更新：

$$
(\overline {{\boldsymbol {K}}} _ {j} ^ {i}, \overline {{\boldsymbol {V}}} _ {j} ^ {i}) \leftarrow \frac {n _ {j} (\overline {{\boldsymbol {K}}} _ {j} ^ {i} , \overline {{\boldsymbol {V}}} _ {j} ^ {i}) + (\boldsymbol {K} _ {t} ^ {i} , \boldsymbol {V} _ {t} ^ {i})}{n _ {j} + 1}.\tag{7}
$$

此外，每个簇均维护一个输入级视觉表征 $\overline{H}_{j}^{0}$（例如，保留距离质心 $c_{j}$ 最近的源单元，或对视觉嵌入求平均）。更新完成后，该簇会将详细档案中其成员的逐单元浅层状态予以替换。查询操作会对簇质心计算得分；若该簇被命中，则直接调用单一代表 $\overline{H}_{j}^{0}$，而无需将其还原为全部成员。每个簇的归档存储空间固定，且主机至设备的数据传输量仅为每个被选簇输送一个代表特征，与该簇的成员数量无关。当未压缩的 $H_{T} \cup R_{T}$ 可完整装入内存时，将停用此近似机制。

## 4.2 查询时回答

全历史浅层查询预填充。在查询阶段，我们将查询向量 q 拼接至缓存的视频历史序列中，并令其通过浅层网络；在每一层中，均对详细记忆中的精确逐单元键值对执行注意力计算，若启用则同步对长期聚类簇的代表性键值对进行注意力计算：

$$
\left(\boldsymbol {H} _ {q} ^ {i + 1}, \boldsymbol {Q} _ {q} ^ {i}\right) = F ^ {i} \left(\boldsymbol {H} _ {q} ^ {i}; \boldsymbol {C} _ {T} ^ {i}\right), \qquad i = 0, \ldots , P - 1,\tag{8}
$$

其中，$C_{T}^{i}$ 表示对应于 $M_{T}$ 的第 $i$ 层保留KV缓存（在公式5的压缩情况下为 $\mathcal{M}_{T}^{(B)}$），$Q_{q}^{i}$ 表示原始查询状态。无压缩模式可提供精确的完整历史浅层注意力，而长程聚类模式则通过精细的近期单元与压缩的历史代表性token来覆盖全时间线。查询Logit检索门控。并非所有问题都适合检索完整的视频历史：回溯性问题依赖早期证据，而当前场景问题仅凭近期上下文即可作答。ShallowStream 直接基于预训练多模态大模型的输出空间，对查询进行判别以区分上述情形。我们将查询 $q$ 置于包含少量示例与两个单词元选项的固定路由提示 $r(q)$ 中：A 表示需调用早期视频记忆，B 表示最新视频片段已足够。单次纯文本前向传播即可生成对应的下一词元logit。

$$
\ell_ {\mathrm{ret}} (q) = \operatorname{Logit} _ {A} (r (q)), \quad \ell_ {\mathrm{recent}} (q) = \operatorname{Logit} _ {B} (r (q)).\tag{9}
$$

我们将其logit差值作为语义检索得分，并与特定主干网络对应的阈值 $\tau_{g}$ 进行比较：

$$
g (q) = \mathbf {1} \left[ \ell_ {\mathrm{ret}} (q) - \ell_ {\mathrm{recent}} (q) \geq \tau_ {g} \right].\tag{10}
$$

当 $g(q) = 0$ 时，系统仅使用 $R_{T}$；当 $g(q) = 1$ 时，系统从已保留的详细历史中进行检索，并在启用时额外检索长期聚类。我们仅在独立于基准测试的校准集上选取一次 $\tau_{g}$，并在评估阶段将其冻结。因此，该门控机制直接复用了预训练模型对回溯性问题与当前场景问题的语义区分能力，无需训练独立的路由器或依赖基准测试标签；附录 A.5 详述了校准协议。证据检索。当门控激活检索时，我们保留词元级别的证据信息，而非将各详细单元聚合为单一的相似度得分。令 $\mathcal{P}(\mathcal{S}_{T}) = \bigcup_{m_{t} \in \mathcal{S}_{T}} \mathcal{P}_{t}$ 表示详细历史记忆中的候选视觉词元；在未压缩模式下，$S_{T} = H_{T}$。在第 $i$ 个浅层中，我们基于最后一个提示词元重建至这些候选词元的缩放版 RoPE 感知 Q-K 注意力，并对所有注意力头取平均。将该词元级注意力记为 $\alpha_{i,p}$ ，我们保留

$$
\mathcal {V} _ {i} ^ {M} = \mathrm{TopM} _ {p \in \mathcal {P} (\mathcal {S} _ {T})} \alpha_ {i, p}, \qquad i = 0, \ldots , P - 1.\tag{11}
$$

每个历史单元每对应一个属于它的选定词元，即获得一票：

$$
v _ {t} = \sum_ {i = 0} ^ {P - 1} \sum_ {p \in \mathcal {P} _ {t}} \mathbf {1} \big [ p \in \mathcal {V} _ {i} ^ {M} \big ], \qquad m _ {t} \in \mathcal {S} _ {T}.\tag{12}
$$

我们依据 $v_{t}$ 对单元进行排序，并以累积注意力权重作为打破平局的标准。为避免将证据预算消耗于冗余时刻，我们仅保留投票排名前4K的候选项。在公式(3)的归一化描述符空间中，最大-最小选择策略首先选取距离最远的一对单元作为初始集合，随后迭代地将“与已选集合最小余弦距离最大”的候选项纳入，直至剩余 K 个单元。稀疏检索得到的命中项仍可能遗漏解读选定时刻所需的局部时序上下文。因此，在构建最终证据前，我们会利用各命中项的时序邻接单元对其进行扩充：

$$
\mathcal {E} _ {\mathrm{det}} (q) = \left\{ \begin{array}{l l} \mathcal {R} _ {T}, & g (q) = 0, \\ \mathcal {R} _ {T} \cup \mathrm{Nbr} \big (\mathrm{DivTopK} _ {K} (\mathcal {S} _ {T}; v, k) \big), & g (q) = 1, \end{array} \right.\tag{13}
$$

此处，DivTopK 表示基于投票排序与描述符的多样性选择方法，Nbr( $\cdot$ ) 返回检索到的单元及其时序邻居。采用长簇压缩时，我们额外通过浅层查询对簇中心打分进行选择。详细单元与簇代表元经去重后按时间顺序还原。门控机制负责判断是否需要历史数据，而词元投票、多样性选择与簇中心检索则决定具体调用哪些细粒度时刻片段或压缩时间区间。

$$
\mathcal {E} _ {\mathrm{cl}} (q) = \left\{ \begin{array}{l l} \varnothing , & g (q) = 0, \\ \mathrm{TopK} _ {K _ {\ell}} \left(\mathcal {L} _ {T}; Q _ {q} ^ {P - 1}, c\right), & g (q) = 1, \end{array} \right.\tag{14}
$$

选定单元组装。浅层键值缓存（KVs）用于支持查询上下文构建与证据选择，但不会作为部分深度的生成状态延续。针对 $\mathcal{E}_{\mathrm{det}}(q)$ ，我们提取所选原始单元保留的输入状态 $H_{t}^{0}$ ；针对 $\mathcal{E}_{\mathrm{cl}}(q)$ ，我们为每个选定簇提取一个固定大小的输入代表元 $\overline{H}_{j}^{0}$ ；此过程不执行成员级恢复或全历史帧传输。选择性重预填充与生成。ShallowStream 仅将这些选定的输入级视觉状态与问题拼接，并从输入起始处执行全部 L 层语言模型层，以确保生成阶段采用一致的全深度表征：

$$
\begin{array}{r l r} & {\widetilde {H} ^ {0} = \mathrm{Compose} \Big (\{H _ {t} ^ {0} \} _ {t \in \mathcal {E} _ {\mathrm{det}} (q)}, \{\overline {{H}} _ {j} ^ {0} \} _ {j \in \mathcal {E} _ {\mathrm{cl}} (q)}, q \Big),} \\ & {\widetilde {H} ^ {i + 1} = F ^ {i} \Big (\widetilde {H} ^ {i} \Big),} & {i = 0, \ldots , L - 1,} \\ & {\hat {\boldsymbol {y}} = \arg \max _ {\boldsymbol {y}} p _ {\Theta} \Big (\boldsymbol {y} \mid \widetilde {H} ^ {L} \Big).} \end{array}\tag{15}
$$

仅选定的详细单元与簇代表元执行全深度计算。主机至设备的数据传输量受所选证据预算限制，其开销已纳入端到端查询测量值。未被选中的详细单元与压缩区间仍可经浅层索引检索，从而避免了对整条数据流进行全深度预填充，亦避免了直接基于未完整的浅层状态接续生成。

## 5 实验

## 实验设置

数据集与指标。参照近期流式视频相关研究$[10, 53]$ ，我们在OVO-Bench$[21]$ 和StreamingBench$[24]$ 上对ShallowStream进行评估。OVO-Bench明确区分了实时视觉感知与回溯追踪，使我们能够考察目标模型在按需检索早期证据的同时，是否仍能维持对当前场景的理解。StreamingBench则针对更广泛的连续视频场景提供补充性评估，并验证该能力能否在回溯查询设定之外有效泛化。此外，我们采用LVBench$[35]$ 开展分析实验，重点考察逐层检索能力与流式前缀填充开销。

基线方法。我们选取的基线不仅流式处理性能强劲，其核心机制亦与 ShallowStream 密切相关。专用在线多模态大语言模型包括 VideoLLM-online $[4]$ 、 Flash-VStream $[52]$ 、 Dispider $[29]$ 、 TimeChat-Online $[49]$ 、 StreamForest $[51]$ 和 Streamo $[41]$ 。这些方法专为因果视频处理设计，提供了极具竞争力的参考。相比之下，无需训练的离线转在线方法具有更直接的对比价值。ReKV $[10]$ 、 StreamKV $[8]$ 和 LiveVLM $[27]$ 用于检索历史的完整深度或压缩状态；HERMES $[53]$ 将保留的 KV 缓存组织为层级记忆；CausalMem $[32]$ 维护一个动态固定配额记忆库；SimpleStream $[31]$ 提供了强有力的近期窗口基线。OASIS $[23]$ 与 WeaveTime $[54]$ 则改为按需激活历史检索。整体而言，这些基线涵盖了仅近期上下文、KV 保留与检索、记忆压缩、固定配额记忆以及条件检索。我们同时报告了原始 LLaVA-OneVision-7B $[20]$ 和 Qwen3-VL-8B $[2]$ 主干网络的基准表现，以便有效量化各项性能增益。表1 OVO-Bench上的主要结果。$\ddagger$ 标记的基线结果出自我们的受控复现。$\dagger$ 标记的结果启用了长簇压缩。短横线表示未报告的条目。

<table><tr><td rowspan="2">Model / Method</td><td rowspan="2">#Frames</td><td colspan="7">Real-Time Visual Perception</td><td colspan="4">Backward Tracing</td><td rowspan="2">Avg.</td></tr><tr><td>OCR</td><td>ACR</td><td>ATR</td><td>STU</td><td>FPD</td><td>OJR</td><td>Avg.</td><td>EPM</td><td>ASI</td><td>HLD</td><td>Avg.</td></tr><tr><td colspan="14">Open-source Online MLLMs</td></tr><tr><td>VideoLLM-online-8B [4]</td><td>2 fps</td><td>8.1</td><td>23.9</td><td>12.1</td><td>14.0</td><td>45.5</td><td>21.2</td><td>20.8</td><td>22.2</td><td>18.8</td><td>12.2</td><td>17.7</td><td>19.3</td></tr><tr><td>Flash-VStream-7B [52]</td><td>1 fps</td><td>25.5</td><td>32.1</td><td>29.3</td><td>33.7</td><td>29.7</td><td>28.8</td><td>29.9</td><td>36.4</td><td>33.8</td><td>5.9</td><td>25.4</td><td>27.6</td></tr><tr><td>Dispider-7B [29]</td><td>1 fps</td><td>57.7</td><td>49.5</td><td>62.1</td><td>44.9</td><td>61.4</td><td>51.6</td><td>54.6</td><td>48.5</td><td>55.4</td><td>4.3</td><td>36.1</td><td>45.3</td></tr><tr><td>TimeChat-Online-7B [49]</td><td>1 fps</td><td>75.2</td><td>46.8</td><td>70.7</td><td>47.8</td><td>69.3</td><td>61.4</td><td>61.9</td><td>55.9</td><td>59.5</td><td>9.7</td><td>41.7</td><td>51.8</td></tr><tr><td>StreamForest-7B [51]</td><td>1 fps</td><td>68.5</td><td>53.2</td><td>71.6</td><td>47.8</td><td>65.4</td><td>60.9</td><td>61.2</td><td>58.9</td><td>64.9</td><td>32.3</td><td>52.0</td><td>56.6</td></tr><tr><td>Streamo-7B [41]</td><td>1 fps</td><td>79.2</td><td>57.8</td><td>75.0</td><td>49.4</td><td>64.4</td><td>70.1</td><td>66.0</td><td>54.6</td><td>52.0</td><td>31.7</td><td>46.1</td><td>56.1</td></tr><tr><td colspan="14">Offline-to-Online Methods</td></tr><tr><td>LLaVA-OneVision-7B [20]</td><td>32</td><td>66.4</td><td>53.2</td><td>71.6</td><td>51.1</td><td>72.3</td><td>59.2</td><td>62.3</td><td>53.9</td><td>52.7</td><td>18.8</td><td>41.8</td><td>52.1</td></tr><tr><td>+ ReKV [10]</td><td>0.5 fps</td><td>52.4</td><td>54.1</td><td>69.8</td><td>43.3</td><td>67.3</td><td>57.1</td><td>57.3</td><td>57.6</td><td>56.1</td><td>18.8</td><td>44.2</td><td>50.8</td></tr><tr><td>+ HERMES‡ [53]</td><td>0.5 fps</td><td>71.1</td><td>61.5</td><td>74.1</td><td>52.3</td><td>72.3</td><td>66.3</td><td>66.3</td><td>62.0</td><td>60.8</td><td>26.9</td><td>49.9</td><td>58.1</td></tr><tr><td>+ WeaveTime [54]</td><td>1 fps</td><td>72.5</td><td>69.7</td><td>74.1</td><td>53.4</td><td>75.2</td><td>67.9</td><td>68.8</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>+ CausalMem [32]</td><td>0.5 fps</td><td>71.8</td><td>61.5</td><td>76.7</td><td>48.9</td><td>76.2</td><td>66.8</td><td>65.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>+ SimpleStream‡ [31]</td><td>4</td><td>77.2</td><td>71.6</td><td>75.9</td><td>52.3</td><td>77.2</td><td>71.7</td><td>71.0</td><td>53.2</td><td>52.0</td><td>43.6</td><td>49.6</td><td>60.3</td></tr><tr><td>+ ShallowStream (Ours)</td><td>1 fps</td><td>87.3</td><td>73.4</td><td>77.6</td><td>62.9</td><td>74.3</td><td>77.2</td><td>75.4</td><td>50.2</td><td>50.7</td><td>46.2</td><td>49.0</td><td>62.2</td></tr><tr><td>+ ShallowStream (Ours)†</td><td>1 fps</td><td>87.3</td><td>73.4</td><td>77.6</td><td>63.5</td><td>74.3</td><td>77.2</td><td>75.5</td><td>50.5</td><td>50.7</td><td>46.2</td><td>49.1</td><td>62.3</td></tr><tr><td>Qwen3-VL-8B [2]</td><td>64</td><td>76.5</td><td>58.7</td><td>75.0</td><td>59.0</td><td>68.3</td><td>59.2</td><td>66.1</td><td>53.2</td><td>66.9</td><td>9.7</td><td>43.3</td><td>54.7</td></tr><tr><td>+ HERMES‡ [53]</td><td>2 fps</td><td>85.2</td><td>64.2</td><td>73.3</td><td>55.6</td><td>70.3</td><td>65.8</td><td>69.1</td><td>50.5</td><td>65.5</td><td>19.9</td><td>45.3</td><td>57.2</td></tr><tr><td>+ OASIS [23]</td><td>-</td><td>92.0</td><td>80.7</td><td>81.0</td><td>67.4</td><td>67.3</td><td>79.9</td><td>78.1</td><td>62.0</td><td>60.1</td><td>47.3</td><td>57.2</td><td>67.7</td></tr><tr><td>+ SimpleStream‡ [31]</td><td>4</td><td>92.0</td><td>81.7</td><td>81.9</td><td>69.7</td><td>75.3</td><td>81.0</td><td>80.2</td><td>53.2</td><td>60.1</td><td>44.1</td><td>52.5</td><td>66.4</td></tr><tr><td>+ ShallowStream (Ours)</td><td>1 fps</td><td>92.0</td><td>83.5</td><td>82.8</td><td>71.9</td><td>75.3</td><td>79.9</td><td>80.9</td><td>52.5</td><td>72.3</td><td>49.5</td><td>58.1</td><td>69.5</td></tr><tr><td>+ ShallowStream (Ours)†</td><td>1 fps</td><td>92.0</td><td>83.5</td><td>82.8</td><td>71.9</td><td>76.2</td><td>79.9</td><td>81.0</td><td>51.2</td><td>71.0</td><td>50.0</td><td>57.4</td><td>69.2</td></tr></table>

在各模型系列内部进行解读。实现细节。我们采用 Qwen3-VL-8B-Instruct $[2]$ 与 LLaVA-OneVision-7B $[20]$ 对 ShallowStream 进行评估，代码基于 PyTorch 实现，并集成 Hugging Face Transformers 与 FlashAttention-2。两个主干网络在两项基准任务上均以 1 FPS 的帧率进行采样。评估阶段，所有 Gate 模块及检索相关设置均保持冻结。附录 A.2 汇总了完整配置信息，Gate 校准细节详见附录 A.5。

## 5.2 总体性能

主要结果。ShallowStream 无需特定任务训练即可匹敌最领先的流式方法，并在多种多模态大语言模型主干网络上提供了理想的精度-效率权衡点。表1和表2在回溯性证据追踪与广泛实时视觉理解任务上对该能力进行了评估。基于 Qwen3-VL-8B，ShallowStream 在 OVO-Bench 和 StreamingBench 上分别取得 69.5 和 78.2 的成绩；其基于 LLaVA-OneVision-7B 的变体则分别达到 62.2 和 75.5。

## 5.3 效率

性能与效率。ShallowStream 在持续流式处理开销大幅降低的前提下，达到了与当前最先进流媒体方法相当的性能。如图1所示，该方法将每帧预填充时间和10秒端到端延迟分别最高缩短了52.1倍和11.9倍。所有效率指标均在统一实验协议下测得，测试平台为搭载 Qwen3-VL-8B 模型的单张 NVIDIA RTX 5090 显卡，数据集选用五个按 1 FPS 采样的 OVO-Bench Backward 长视频。对于各对比方法，计时起点均设定在视频帧解码完成之后，自回归生成步数固定为16个可见答案词元。我们分别独立评估了流式处理阶段的每帧预填充开销，以及单次查询响应所需的计算量。ShallowStream 将其浅层归档缓存于主机内存中；文中报告的流式与查询耗时已涵盖归档更新、选定状态迁移、上下文组装及生成环节。显存分析仅汇报 GPU 峰值显存占用，而非 CPU与GPU 联合总容量。 表2 StreamingBench实时视觉理解子集上的主要结果。标注 ‡ 的基线结果来自我们的受控重跑实验。标注 † 的方法启用了长簇压缩。短横线表示未报告的数据。

<table><tr><td rowspan="2">Model / Method</td><td rowspan="2">#Frames</td><td colspan="10">Real-Time Visual Understanding</td><td rowspan="2">Avg.</td></tr><tr><td>OP</td><td>CR</td><td>CS</td><td>ATP</td><td>EU</td><td>TR</td><td>PR</td><td>SU</td><td>ACP</td><td>CT</td></tr><tr><td colspan="13">Open-source Online MLLMs</td></tr><tr><td>Flash-VStream-7B [52]</td><td>-</td><td>25.9</td><td>43.6</td><td>24.9</td><td>23.9</td><td>27.3</td><td>13.1</td><td>18.5</td><td>25.2</td><td>23.9</td><td>48.7</td><td>23.2</td></tr><tr><td>VideoLLM-online-8B [4]</td><td>2 fps</td><td>39.1</td><td>40.1</td><td>34.5</td><td>31.1</td><td>46.0</td><td>32.4</td><td>31.5</td><td>34.2</td><td>42.5</td><td>27.9</td><td>36.0</td></tr><tr><td>Dispider-7B [29]</td><td>1 fps</td><td>74.9</td><td>75.5</td><td>74.1</td><td>73.1</td><td>74.4</td><td>59.9</td><td>76.1</td><td>62.9</td><td>62.2</td><td>45.8</td><td>67.6</td></tr><tr><td>TimeChat-Online-7B [49]</td><td>1 fps</td><td>80.2</td><td>82.0</td><td>79.5</td><td>83.3</td><td>76.1</td><td>78.5</td><td>78.7</td><td>64.6</td><td>69.6</td><td>58.0</td><td>75.4</td></tr><tr><td>StreamForest-7B [51]</td><td>1 fps</td><td>83.1</td><td>82.8</td><td>82.7</td><td>84.3</td><td>77.5</td><td>78.2</td><td>76.9</td><td>69.1</td><td>75.6</td><td>54.4</td><td>77.3</td></tr><tr><td colspan="13">Offline-to-Online Methods</td></tr><tr><td>LLaVA-OneVision-7B [20]</td><td>32</td><td>77.7</td><td>76.6</td><td>77.6</td><td>81.9</td><td>71.7</td><td>71.7</td><td>66.7</td><td>65.5</td><td>65.7</td><td>44.0</td><td>71.0</td></tr><tr><td>+ ReKV [10, 53]</td><td>0.5 fps</td><td>74.4</td><td>78.9</td><td>78.6</td><td>77.1</td><td>68.3</td><td>67.9</td><td>67.6</td><td>62.6</td><td>64.3</td><td>44.6</td><td>69.2</td></tr><tr><td>+ HERMES‡ [53]</td><td>0.5 fps</td><td>78.2</td><td>79.7</td><td>86.8</td><td>81.5</td><td>69.2</td><td>73.2</td><td>75.0</td><td>64.2</td><td>68.6</td><td>45.6</td><td>73.2</td></tr><tr><td>+ StreamKV [8]</td><td>1 fps</td><td>74.7</td><td>78.1</td><td>87.7</td><td>79.4</td><td>70.8</td><td>67.6</td><td>70.4</td><td>64.6</td><td>64.0</td><td>45.1</td><td>71.0</td></tr><tr><td>+ WeaveTime [54]</td><td>1 fps</td><td>71.5</td><td>81.3</td><td>86.8</td><td>78.6</td><td>75.2</td><td>73.2</td><td>72.2</td><td>69.1</td><td>68.8</td><td>44.7</td><td>72.1</td></tr><tr><td>+ SimpleStream‡ [31]</td><td>4</td><td>80.4</td><td>71.9</td><td>85.2</td><td>85.5</td><td>76.1</td><td>73.8</td><td>69.4</td><td>65.5</td><td>71.1</td><td>37.3</td><td>73.5</td></tr><tr><td>+ LiveVLM [27]</td><td>0.5 fps</td><td>79.8</td><td>79.7</td><td>84.9</td><td>80.7</td><td>67.1</td><td>70.1</td><td>74.1</td><td>66.3</td><td>68.0</td><td>42.5</td><td>71.3</td></tr><tr><td>+ CausalMem [32]</td><td>0.5 fps</td><td>82.6</td><td>79.7</td><td>83.2</td><td>83.2</td><td>69.6</td><td>78.4</td><td>75.0</td><td>67.3</td><td>70.9</td><td>39.4</td><td>74.3</td></tr><tr><td>+ ShallowStream (Ours)</td><td>1 fps</td><td>82.8</td><td>67.2</td><td>83.9</td><td>90.8</td><td>71.7</td><td>81.9</td><td>64.8</td><td>70.7</td><td>74.8</td><td>35.2</td><td>75.5</td></tr><tr><td>+ ShallowStream (Ours)†</td><td>1 fps</td><td>82.8</td><td>67.2</td><td>83.9</td><td>90.8</td><td>72.3</td><td>81.9</td><td>64.8</td><td>70.7</td><td>74.8</td><td>35.2</td><td>75.6</td></tr><tr><td>Qwen3-VL-8B [2]</td><td>64</td><td>80.4</td><td>75.0</td><td>83.0</td><td>83.5</td><td>74.2</td><td>84.4</td><td>77.8</td><td>63.8</td><td>69.7</td><td>57.0</td><td>75.9</td></tr><tr><td>+ SimpleStream‡ [31]</td><td>4</td><td>79.3</td><td>72.7</td><td>89.9</td><td>84.8</td><td>73.6</td><td>79.1</td><td>83.3</td><td>71.1</td><td>76.8</td><td>39.4</td><td>76.5</td></tr><tr><td>+ HERMES‡ [53]</td><td>2 fps</td><td>79.0</td><td>77.3</td><td>81.4</td><td>84.2</td><td>73.6</td><td>77.9</td><td>87.0</td><td>70.7</td><td>72.5</td><td>61.1</td><td>76.6</td></tr><tr><td>+ ShallowStream (Ours)</td><td>1 fps</td><td>79.3</td><td>71.9</td><td>89.9</td><td>85.8</td><td>77.4</td><td>79.1</td><td>88.9</td><td>71.5</td><td>77.3</td><td>52.9</td><td>78.2</td></tr><tr><td>+ ShallowStream (Ours)†</td><td>1 fps</td><td>79.3</td><td>71.9</td><td>90.2</td><td>85.5</td><td>77.4</td><td>79.1</td><td>88.9</td><td>71.5</td><td>77.3</td><td>49.7</td><td>78.0</td></tr></table>

显存扩展性。通过紧凑保留早期特征，长簇压缩机制避免了完整浅层历史引发加速器显存的持续膨胀。图4左侧子图对比了开启与关闭压缩功能的最终版ShallowStream方法；后者保留了完整的第0至4层浅层K/V历史。在64至1,024帧的范围内，压缩使峰值GPU显存稳定维持在约18 GiB的水平；相比之下，未压缩版本的显存需求增长至21.76 GiB，而HERMES与OASIS在处理长前缀时所需的GPU显存更高。实时余量。无论是开启长簇压缩（LC-on）还是保留完整浅层历史（LC-off），ShallowStream的处理耗时均显著低于实时处理阈值。针对五部无帧数上限的长视频（含588至1,198个采样帧），图4右侧子图通过整合查询计算与连续预填充过程，评估了不同查询间隔下的总计算开销。在80秒的查询间隔下，上述两种配置版本的计算耗时均约为2.6秒，而HERMES为6.2秒，OASIS高达50.4秒。附录A.6进一步验证表明，即使保留的上下文历史持续增长，LC-off配置仍能维持良好的系统响应能力。

![](images/5.jpg)

![](images/6.jpg)  
Figure 4 Continuous-stream memory and compute demand. Left: Peak GPU memory over lengths from 64 to 1,024 frames, averaged over five videos. Both variants use the final calibrated Gate and token-vote retriever. Right: For a query interval x, each curve combines mean query computation over the same five long-video cases with stream-time prefill accumulated over x seconds at 1 FPS. The dashed y = x boundary separates configurations that finish within the query interval (below) from those whose compute exceeds it (above).

## 5.4 分析

本文分析了 ShallowStream 背后的两个核心决策：应在何时检索历史信息，以及应筛选哪些历史信息。正文重点探讨门控路由、词元投票排序、多样性及定性检索行为。补充分析分别考察了附录 A.3 中的注意力上下文与检索深度、附录 A.4 中的剪枝边界准确率与开销、附录 A.5 中与基准无关的门控校准机制，以及附录 A.6 中保留历史信息条件下的查询时间扩展性。综合结果表明，基于观测设定的 P = 5 边界能在较低的流处理开销下取得最高准确率；同时，随着流数据的持续增长，其路由机制与全历史浅层检索均能保持高效。

![](images/7.jpg)

![](images/8.jpg)  
Figure 5 Gate ablation on OVO-Bench. Left: overall quality versus retrieval rate under controlled routing alternatives with fixed branch outputs. Right: the final Gate's retrieval allocation by benchmark section.

![](images/9.jpg)  
Figure 6 Retriever ablation on OVO-Bench queries selected by the calibrated Gate. Rankers are compared with diversity and temporal expansion disabled; diversity is compared with preceding-unit expansion.

校准门可有效区分历史需求。始终仅依赖近期上下文的路由策略可能遗漏关键的历史证据，而无差别检索则会使多模态大语言模型暴露于干扰性视频噪声之中。如图5所示，该校准门主要通过针对回溯性问题触发历史检索、同时为当前场景问题保留近期上下文，从而规避了上述两种失效情形。其在向后查询与实时查询上表现出的显著差异化路由行为证实，检索过程严格遵循实际历史信息需求，而非盲目实施。结合图6的检索器结果，上述发现表明ShallowStream不仅能够准确判断何时需要引入历史信息，还能高效检索出相关证据。完整的提示词模板及独立于评测基准的校准协议详见附录A.5。

![](images/10.jpg)  
Figure 7 Qualitative retrieval case study on OVO-Bench EPM. For the question “Where is the red and white checkered rug?” (ground-truth answer: E), each row shows the eight historical units selected by pooled shallow Q-K, pooled shallow Q-K with max-min diversity, and the final token-vote retriever with max-min diversity. Only the final retriever selects complementary evidence that supports the correct answer.

词元投票增强了浅层证据检索。相较于其他对比的排序器，我们的词元投票检索器提供了最强的证据筛选信号，而最大最小多样性机制通过抑制重复选择进一步提升了整体效果。图6显示，当关闭多样性与时间扩展功能时，取自末尾提示词元的词元投票表现优于池化浅层Q-K及独立的SigLIP编码器[33]，这充分证明了查询上下文感知词元信号的有效性。在词元投票与前序单元扩展策略固定的条件下，最大最小多样性通过让有限的证据预算分散至重合度更低的片段，实现了进一步的性能增益。 词元投票与多样性共同筛选出互补的证据。图7可视化了查询上下文感知的词元投票如何改变检索结果。池化浅层Q-K方法反复偏向相似的厨房视角，并预测答案为B。引入最大最小多样性虽拓宽了时间覆盖范围，但特征选择仍锚定于相同的池化相关性信号，因而同样得出相同答案。最终检索器融合了词元级相关性与多样性，能够覆盖场景内的互补视角，从而正确回答E。该示例清晰阐明了两者的核心作用：词元投票负责定位契合特定查询的证据，而最大最小选择机制则避免将有限的检索预算消耗在冗余片段上。

## 6 结论

我们提出了ShallowStream，该方法将轻量级的查询无关流式处理与查询时的按需解答进行了有效解耦。其仅通过浅层多模态大模型（MLLM）层处理输入视频，且仅在查询请求到达时，通过查询 logits 门控与多样性感知词元投票机制筛选出与查询相关的证据，随后激活全深度计算完成回答。在两种多模态大模型主干网络上，ShallowStream均取得了与当前最先进流式方法相当的性能，同时显著降低了计算量、延迟及 GPU 显存占用增长，为连续视频理解确立了一个高效的运行点。

## 人工智能使用说明

生成式人工智能工具被用于生成独立于基准的合成问题及用于门控校准的路由标签，并对论文进行润色。作者审查了生成的校准数据，以确保其与回顾性与近期性路由的定义保持一致，并审阅了所有经人工智能辅助处理的文本。作者对本文的最终内容承担全部责任。

## 伦理声明

本研究提出了一种用于流式视频理解的计算方法，并结合现有预训练模型与公开基准对其进行评估。该工作不涉及人类受试者研究，未收集个人或敏感数据，亦未在安全关键场景中部署。本研究未发现该方法存在特定的伦理问题。

## 可复现性声明

实现细节、模型与基准配置、校准流程及评估协议详见论文正文与附录。源代码与实验配置已托管于 https://github.com/CURRENTF/ShallowStream。上述材料共同明确了复现本文结果所需的数据处理流程、推理设置及测量方法。

## References

[1] Shehreen Azad, Vibhav Vineet, and Yogesh Singh Rawat. Streamready: Learning what to answer and when in long streaming videos. ArXiv, abs/2603.08620, 2026. URL https://api.semanticscholar.org/CorpusID:286377314.

[2] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Ke qin Chen, Xiong-Hui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Rongyao Fang, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Qidong Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Li Ying Meng, Xuancheng Ren, Xin yi Ren, Sibo Song, Yu chen Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yihe Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Botao Zheng, Humen Zhong, Jingren Zhou, Fanxi Zhou, Jingren Zhou, Yuanzhi Zhu, and Keming Zhu. Qwen3-vl technical report. ArXiv, abs/2511.21631, 2025. URL https://api.semanticscholar.org/CorpusID:283262018.

[3] Shuai Bai, Ke qin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. ArXiv, abs/2502.13923, 2025. URL https://api.semanticscholar.org/CorpusID:276449796.

[4] Joya Chen, Zhaoyang Lv, Shiwei Wu, Kevin Qinghong Lin, Chenan Song, Difei Gao, Jia-Wei Liu, Ziteng Gao, Dongxing Mao, and Mike Zheng Shou. Videollm-online: Online video large language model for streaming video. 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18407–18418, 2024. URL https://api.semanticscholar.org/CorpusID:270560262.

[5] Joya Chen, Ziyun Zeng, Yiqi Lin, Yiqi Lin, Wei Li, Zejun Ma, and Mike Zheng Shou. Live: Learning video llm with streaming speech transcription at scale. 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 29083–29095, 2025. URL https://api.semanticscholar.org/CorpusID:277993668.

[6] Tao Chen, Kun Zhang, Qiong Wu, Xiao Chen, Chaokun Chang, Xiaoshuai Sun, Yiyi Zhou, and Rongrong Ji. Scaling the long video understanding of multimodal large language models via visual memory mechanism. ArXiv, abs/2603.29252, 2026. URL https://api.semanticscholar.org/CorpusID:286977474.

[7] Xueyi Chen, Keda Tao, Kele Shao, and Huan Wang. Streamingtom: Streaming token compression for efficient video understanding. ArXiv, abs/2510.18269, 2025. URL https://api.semanticscholar.org/CorpusID:282246334.

[8] Yilong Chen, Xiang Bai, Zhibin Wang, Chengyu Bai, Yuhan Dai, Ming Lu, and Shanghang Zhang. Streamkv: Streaming video question-answering with segment-based kv cache retrieval and compression. ArXiv, abs/2511.07278, 2025. URL https://api.semanticscholar.org/CorpusID:282913012.

[9] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Zhong Muyan, Qinglong Zhang, Xizhou Zhu, Lewei Lu, Bin Li, Ping Luo, Tong Lu, Yu Qiao, and Jifeng Dai. Intern vl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 24185–24198, 2023. URL https://api.semanticscholar.org/CorpusID:266521410.

[10] Shangzhe Di, Zhelun Yu, Guanghao Zhang, Haoyuan Li, Tao Zhong, Hao Cheng, Bolin Li, Wanggui He, Fangxun Shu, and Hao Jiang. Streaming video question-answering with in-context video kv-cache retrieval. ArXiv, abs/2503.00540, 2025. URL https://api.semanticscholar.org/CorpusID:276741475.

[11] Xin Ding, Hao Wu, Yifan Yang, Shiqi Jiang, Donglin Bai, Zhibo Chen, and Ting Cao. Streammind: Unlocking full frame rate streaming video dialogue through event-gated cognition. 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 13448–13459, 2025. URL https://api.semanticscholar.org/CorpusID:276903154.

[12] Shenghao Fu, Qize Yang, Yuan-Ming Li, Yi-Xing Peng, Kun-Yu Lin, Xihan Wei, Jianfang Hu, Xiaohua Xie, and Wei-Shi Zheng. Vispeak: Visual instruction feedback in streaming videos. 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 21778–21788, 2025. URL https://api.semanticscholar.org/CorpusID:277066592.

[13] Haonan Ge, Yiwei Wang, Hang Wu, and Yujun Cai. What should a streaming video model remember? ArXiv, abs/2606.16353, 2026. URL https://api.semanticscholar.org/CorpusID:289299850.

[14] Jitai Hao, Qiang Huang, Hao Liu, Xinyan Xiao, Zhaochun Ren, and Jun Yu. A token is worth over 1,000 tokens: Efficient knowledge distillation through low-rank clone. ArXiv, abs/2505.12781, 2025. URL https://api.semanticscholar.org/CorpusID:278740403.

[15] Jitai Hao, Hao Liu, Xinyan Xiao, Qiang Huang, and Jun Yu. Uni-x: Mitigating modality conflict with a two-end-separated architecture for unified multimodal models. ArXiv, abs/2509.24365, 2025. URL https://api.semanticscholar.org/CorpusID:281674376.

[16] Jitai Hao, Yuke Zhu, Tianjian Wang, Jun Yu, Xin Xin, Bo Zheng, Zhaochun Ren, and Sheng Guo. Omnikv: Dynamic context selection for efficient long-context llms. In International Conference on Learning Representations, 2025. URL https://api.semanticscholar.org/CorpusID:278601790.

[17] Jitai Hao, Qiang Huang, Yaowei Wang, Min Zhang, and Jun Yu. Deltakv: Residual-based kv cache compression via long-range similarity. ArXiv, abs/2602.08005, 2026. URL https://api.semanticscholar.org/CorpusID:285454299.

[18] Donghyuk Kim, Sejeong Yang, Wonjin Shin, and Joo-Young Kim. V-rex: Real-time streaming video llm acceleration via dynamic kv cache retrieval. 2026 IEEE International Symposium on High Performance Computer Architecture (HPCA), pages 1–14, 2025. URL https://api.semanticscholar.org/CorpusID:283895999.

[19] Minsoo Kim, Kyuhong Shim, Jungwook Choi, and Simyung Chang. Infinipot-v: Memory-constrained kv cache compression for streaming video understanding. ArXiv, abs/2506.15745, 2025. URL https://api.semanticscholar.org/CorpusID:279465408.

[20] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer. ArXiv, abs/2408.03326, 2024. URL https://api.semanticscholar.org/CorpusID:271719914.

[21] Yifei Li, Junbo Niu, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qi He, Xiao wen Dong, Haodong Duan, Shuangrui Ding, Rui Qian, Pan Zhang, Yuhang Zang, Yuhang Cao, Conghui He, and Jiaqi Wang. Ovo-bench: How far is your video-llms from real-world online video understanding? 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18902–18913, 2025. URL https://api.semanticscholar.org/CorpusID:275458756.

[22] Yucheng Li, Huiqiang Jiang, Qianhui Wu, Xufang Luo, Surin Ahn, Chengruidong Zhang, Amir H. Abdi, Dongsheng Li, Jianfeng Gao, Yuqing Yang, and Lili Qiu. Scbench: A kv cache-centric analysis of long-context methods. ArXiv, abs/2412.10319, 2024. URL https://api.semanticscholar.org/CorpusID:274763141.

[23] Zhijia Liang, Jiaming Li, Weikai Chen, Yanhao Zhang, Haonan Lu, and Guanbin Li. Oasis: On-demand hierarchical event memory for streaming video reasoning. ArXiv, abs/2604.17052, 2026. URL https://api.semanticscholar.org/CorpusID:287635604.

[24] Junming Lin, Zheng Fang, Chi Chen, Zihao Wan, Fuwen Luo, Peng Li, Yang Liu, and Maosong Sun. Streamingbench: Assessing the gap for mllms to achieve streaming video understanding. ArXiv, abs/2411.03628, 2024. URL https://api.semanticscholar.org/CorpusID:273850338.

[25] Haocheng Lu, Nan Zhang, Wei Tao, Xiaoyang Qu, Guokuan Li, Jiguang Wan, and Jianzong Wang. Vista: Scene-aware optimization for streaming video question answering under post-hoc queries. ArXiv, abs/2602.08448, 2026. URL https://api.semanticscholar.org/CorpusID:285454172.

[26] Kevin Meng, David Bau, Alex Andonian, and Yonatan Belinkov. Locating and editing factual associations in gpt. Advances in Neural Information Processing Systems 35, 2022. URL https://api.semanticscholar.org/CorpusID:255825985.

[27] Zhenyu Ning, Guangda Liu, Qihao Jin, Wenchao Ding, Minyi Guo, and Jieru Zhao. Livevlm: Efficient online video understanding via streaming-oriented kv cache and retrieval. ArXiv, abs/2505.15269, 2025. URL https://api.semanticscholar.org/CorpusID:278783116.

[28] Rui Qian, Xiao wen Dong, Pan Zhang, Yuhang Zang, Shuangrui Ding, Dahua Lin, and Jiaqi Wang. Streaming long video understanding with large language models. ArXiv, abs/2405.16009, 2024. URL https://api.semanticscholar.org/CorpusID:270063250.

[29] Rui Qian, Shuangrui Ding, Xiao wen Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Dahua Lin, and Jiaqi Wang. Dispider: Enabling video llms with active real-time interaction via disentangled perception, decision, and reaction. 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 24045–24055, 2025. URL https://api.semanticscholar.org/CorpusID:275336693.

[30] Jihao Qiu, Lingxi Xie, Xinyue Huo, Qi Tian, and Qixiang Ye. Longvideo-r1: Smart navigation for low-cost long video understanding. ArXiv, abs/2602.20913, 2026. URL https://api.semanticscholar.org/CorpusID:286000722.

[31] Yujiao Shen, Shulin Tian, Jingkang Yang, and Ziwei Liu. A simple baseline for streaming video understanding. ArXiv, abs/2604.02317, 2026. URL https://api.semanticscholar.org/CorpusID:287073889.

[32] Baiyang Song, Yu-Lin Lin, Qiong Wu, Tao Chen, Jun Peng, Xiao Chen, Yiyi Zhou, and Rongrong Ji. Towards a dynamic and fixed-budget memory bank for efficient streaming video understanding. ArXiv, abs/2606.25658, 2026. URL https://api.semanticscholar.org/CorpusID:289630861.

[33] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim M. Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier H'enaff, Jeremiah Harmsen, Andreas Steiner, and Xiao-Qi Zhai. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. ArXiv, abs/2502.14786, 2025. URL https://api.semanticscholar.org/CorpusID:276482166.

[34] Haibo Wang, Bo Feng, Zhengfeng Lai, Mingze Xu, Shiyu Li, Weifeng Ge, Afshin Dehghan, Meng Cao, and Ping Huang. Streambridge: Turning your offline video large language model into a proactive streaming assistant. ArXiv, abs/2505.05467, 2025. URL https://api.semanticscholar.org/CorpusID:278394112.

[35] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. Lvbench: An extreme long video understanding benchmark. 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 22958–22967, 2024. URL https://api.semanticscholar.org/CorpusID:270391637.

[36] Yiyu Wang, Xuyang Liu, Xiyan Gui, Xinying Lin, Boxue Yang, Chenfei Liao, Tailai Chen, and Linfeng Zhang. Accelerating streaming video large language models via hierarchical token compression. ArXiv, abs/2512.00891, 2025. URL https://api.semanticscholar.org/CorpusID:283450494.

[37] Yuxuan Wang, Yiqi Song, Cihang Xie, Yang Liu, and Zilong Zheng. Videollamb: Long streaming video understanding with recurrent memory bridges. 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 24170–24181, 2024. URL https://api.semanticscholar.org/CorpusID:280422760.

[38] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Videotree: Adaptive tree-based video representation for llm reasoning on long videos. 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 3272–3282, 2024. URL https://api.semanticscholar.org/CorpusID:270094803.

[39] Siwei Wen, Zhangcheng Wang, Xingjian Zhang, Lei Huang, and Wenjun Wu. Eventmemagent: Hierarchical

event-centric memory for online video understanding with adaptive tool use. ArXiv, abs/2602.15329, 2026. URL https://api.semanticscholar.org/CorpusID:285659749.

[40] Hang Wu, Sherin M. Mathews, Yujun Cai, Ming-Hsuan Yang, and Yiwei Wang. Semantic-aware adaptive visual memory for streaming video understanding. ArXiv, abs/2605.07897, 2026. URL https://api.semanticscholar.org/CorpusID:288147794.

[41] Jiaer Xia, Peixian Chen, Mengdan Zhang, Xing Sun, and Kaiyang Zhou. Streaming video instruction tuning. ArXiv, abs/2512.21334, 2025. URL https://api.semanticscholar.org/CorpusID:284153645.

[42] Jun Xiao, Jiajun Chen, Tianxiang Sun, Xun Yang, and Angela Yao. Mukv: Multi-grained kv cache compression for long streaming video question-answering. ArXiv, abs/2605.22269, 2026. URL https://api.semanticscholar.org/CorpusID:288650113.

[43] Junlin Xie, Quanlong Zheng, Ruifei Zhang, Kuo Wang, Yanhao Zhang, Jinguo Luo, Haonan Lu, Xiang Wan, and Guanbin Li. Streamrag: Enhancing real-time video understanding with retrieval augmentation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 38870–38879, June 2026.

[44] Ji Xin, Rodrigo Nogueira, Yaoliang Yu, and Jimmy J. Lin. Early exiting bert for efficient document ranking. In SUSTAINLP, 2020. URL https://api.semanticscholar.org/CorpusID:226283755.

[45] Shuhang Xun, Sicheng Tao, Jungang Li, Yibo Shi, Zhixin Lin, Zhanhui Zhu, Yibo Yan, Hanqian Li, Linghao Zhang, Shikang Wang, Yixin Liu, Hanbo Zhang, Xuming Hu, and Yinghao Ma. Rtv-bench: Benchmarking mllm continuous perception, understanding and reasoning through real-time video. ArXiv, abs/2505.02064, 2025. URL https://api.semanticscholar.org/CorpusID:278326974.

[46] Yibin Yan, Jilan Xu, Shangzhe Di, Yikun Liu, Yudi Shi, Qirui Chen, Zeqian Li, Yifei Huang, and Weidi Xie. Learning streaming video representation via multitask training. 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 9900–9912, 2025. URL https://api.semanticscholar.org/CorpusID:278165314.

[47] Yanlai Yang, Zhuokai Zhao, Satya Narayan Shukla, Aashu Singh, Shlok Kumar Mishra, Lizhu Zhang, and Mengye Ren. Streammem: Query-agnostic kv cache memory for streaming video understanding. ArXiv, abs/2508.15717, 2025. URL https://api.semanticscholar.org/CorpusID:280700196.

[48] Zhenyu Yang, Yuhang Hu, Zemin Du, Dizhan Xue, Shengsheng Qian, Jiahong Wu, Fan Yang, Weiming Dong, and Changsheng Xu. Svbench: A benchmark with temporal multi-turn dialogues for streaming video understanding. ArXiv, abs/2502.10810, 2025. URL https://api.semanticscholar.org/CorpusID:276408575.

[49] Linli Yao, Yichen Li, Yuancheng Wei, Lei Li, Shuhuai Ren, Yuanxin Liu, Kun Ouyang, Lean Wang, Shicheng Li, Sida Li, Lingpeng Kong, Qi Liu, Yuanxing Zhang, and Xu Sun. Timechat-online: 80% visual tokens are naturally redundant in streaming videos. Proceedings of the 33rd ACM International Conference on Multimedia, 2025. URL https://api.semanticscholar.org/CorpusID:278033234.

[50] Woongyeong Yeo, Kangsan Kim, Jaehong Yoon, and Sung Ju Hwang. Worldmm: Dynamic multimodal memory agent for long video reasoning. ArXiv, abs/2512.02425, 2025. URL https://api.semanticscholar.org/CorpusID:283458398.

[51] Xiangyun Zeng, Kefan Qiu, Qingyu Zhang, Xinhao Li, Jing Wang, Jiaxi Li, Ziang Yan, Kun Tian, Meng Tian, Xinhai Zhao, Yi Wang, and Limin Wang. Streamforest: Efficient online video understanding with persistent event memory. ArXiv, abs/2509.24871, 2025. URL https://api.semanticscholar.org/CorpusID:281674907.

[52] Haoji Zhang, Yiqin Wang, Yansong Tang, Yong Liu, Jiashi Feng, and Xiaojie Jin. Flash-vstream: Efficient real-time understanding for long video streams. 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pages 21059–21069, 2025. URL https://api.semanticscholar.org/CorpusID:280011608.

[53] Haowei Zhang, Shudong Yang, Jinlan Fu, See-Kiong Ng, and Xipeng Qiu. Hermes: Kv cache as hierarchical memory for efficient streaming video understanding. ArXiv, abs/2601.14724, 2026. URL https://api.semanticscholar.org/CorpusID:284917012.

[54] Yulin Zhang, Cheng Shi, and Sibei Yang. Weavetime: Stream from earlier frames into emergent memory in videollms. ArXiv, abs/2602.22142, 2026. URL https://api.semanticscholar.org/CorpusID:286011636.

## A Appendix

## A.1 Other Related Work

Representation Learning, Model Adaptation, and Architecture Design. Beyond explicitly maintaining historical memory, another line of work improves the representations, training objectives, and architectures underlying multimodal models. StreamFormer converts an image-pretrained vision transformer into a streaming backbone through causal temporal attention and jointly learns video-level semantics, frame-level temporal dynamics, and fine-grained spatial information $[46]$ . LiveCC densely interleaves timestamp-aligned video frames and automatic speech recognition transcripts, enabling large-scale weakly supervised training for temporally aligned understanding and real-time commentary $[5]$ . Streamo further unifies real-time narration, action understanding, event captioning, temporal grounding, and time-sensitive question answering through streaming video instruction tuning $[41]$ . Beyond streaming-specific training, Uni-X mitigates modality conflict in unified multimodal models through a two-end-separated architecture $[15]$ . These approaches improve or adapt the underlying model itself, whereas ShallowStream focuses on constructing and selectively reusing historical representations without requiring a streaming-specific backbone.

Always-On and Proactive Interaction. Streaming assistants must determine not only what to answer, but also when expensive language reasoning or an interaction should be initiated. StreamMind introduces event-gated LLM invocation, using a constant-cost streaming feature extractor to invoke the language model only when relevant events are detected $[11]$ . Dispider disentangles perception, decision, and reaction so that a lightweight module can continue monitoring the stream while an asynchronous language model generates a response $[29]$ . StreamBridge adapts offline video LLMs to streaming interaction using a compressed multi-round memory buffer and a separate lightweight activation model for proactive responses $[34]$ . ViSpeak considers visual behavior itself as an instruction, enabling a model to react to gestures and other visually expressed interaction cues $[12]$ . StreamReady instead models whether sufficient supporting evidence has arrived, explicitly penalizing answers that are produced either before or substantially after their evidence $[1]$ . These methods decide when to invoke or respond with an MLLM; in contrast, the ShallowStream gate is activated after a question arrives and determines whether answering it requires historical evidence.

Memory Construction, Compression, and Query-Time Retrieval. A closely related line of work formulates efficient context use through incremental memory construction, compact state representation, and query-dependent evidence retrieval. StreamRAG performs online event segmentation, reuses computation across adjacent frames to accelerate knowledge extraction, and dynamically adjusts retrieval according to the temporal sensitivity of each query $[43]$ . MuKV retains patch-, frame-, and segment-level KV representations and uses semi-hierarchical retrieval to preserve both fine-grained spatial cues and global temporal context $[42]$ . FlexMem writes visual KV states through a dual-pathway compression mechanism and supports different memory-reading policies for long-video and streaming tasks $[6]$ . More broadly, DeltaKV compresses KV caches using residual representations derived from long-range similarity $[17]$ . EventMemAgent maintains an event-oriented short-term buffer and a structured long-term event memory, while using adaptive tools to acquire additional fine-grained evidence $[39]$ . Unlike caption-based external memories or fully computed KV stores, ShallowStream preserves history in a lightweight shallow index and postpones full-depth multimodal prefill until a query identifies the evidence that is actually needed.

Concurrent Streaming-Memory Methods. Several recent concurrent studies further investigate what should be retained under a fixed streaming-memory budget. SelectStream keeps the current observation directly visible to a frozen VLM while exposing historical information through a fixed-capacity latent memory graph and a query-conditioned evidence budget $[13]$ . SAVEMem uses a pseudo-question bank as a lightweight semantic prior during online memory construction and adapts the retrieval scope among short-, mid-, and long-term memory according to the query $[40]$ . These methods reinforce the importance of separating current-scene perception from historical recall, while differing in whether history is represented through latent memory structures or structured semantic summaries.

Efficient Model Execution and Adaptation. Efficiency can also be improved by reducing redundant visual computation, compressing token flow, or transferring model knowledge more compactly. Streaming Token Compression jointly accelerates the vision encoder and LLM prefill: its cacher reuses visual features from temporally similar frames, while its pruner removes tokens with low spatial and temporal salience $[36]$ . This differs from methods that compress visual tokens only after independently encoding every frame $[7, 49]$ . At the model-adaptation level, Low-Rank Clone improves knowledge-distillation efficiency through compact low-rank clones $[14]$ . Streaming-specific encoding reuse and compact knowledge transfer target complementary sources of efficiency, whereas ShallowStream controls when full model depth is executed and which historical evidence is processed during streaming inference.

Query-Driven Long-Video Agents. Agentic long-video methods provide another perspective on query-time evidence acquisition. VideoTree constructs a query-adaptive hierarchical representation and progressively expands relevant video segments from coarse to fine temporal granularity $[38]$ . WorldMM maintains complementary episodic, semantic, and visual memories, from which an adaptive agent iteratively selects both a memory type and a temporal scale $[50]$ . LongVideo-R1 similarly navigates from high-level summaries to detailed clips and terminates retrieval once it judges that sufficient evidence has been obtained $[30]$ . These approaches demonstrate the value of adaptive multi-step retrieval, but generally assume that the complete video can be randomly accessed and that the query is available before evidence search. They are therefore distinct from query-agnostic stream processing, where future questions and future observations are both unavailable.

Continuous and Interactive Evaluation. Recent benchmarks extend streaming evaluation beyond single-turn questions posed at fixed timestamps. RTV-Bench introduces multi-timestamp questions whose answers evolve as the scene changes, separately probing continuous perception, understanding, and reasoning $[45]$ . The ProReady-QA benchmark introduced with StreamReady annotates answer-evidence windows and proactive multi-turn questions, allowing correctness and response timing to be evaluated jointly $[1]$ . ViSpeak-Bench evaluates visually triggered instructions, interruptions, and proactive interaction $[12]$ . Together with OVO-Bench, StreamingBench, and SVBench $[21, 24, 48]$ , these benchmarks show that streaming results are only comparable when the evaluation specifies query timing, future-frame visibility, evidence availability, interaction history, and whether stream processing continues concurrently with answer generation.

## A.2 Implementation Details

Table 3 summarizes the fixed configurations used in our main experiments. Both backbones use 1 FPS on both benchmarks and share the same evidence selection and decoding budgets, while the pruning boundary, Gate threshold, and video unit definition follow their respective architectures. Shallow KVs and input-level visual states are archived in host memory. In LC-off runs, this archive preserves every detailed unit; in LC-on runs, units outside the detailed window are replaced by fixed-size cluster KVs and one input representative per cluster. Query latency is measured from query entry to generation completion and therefore includes host-to-device transfer and selected-context assembly.

## A.3 Attention Context and Retrieval Depth

The layer-wise diagnostic in Figure 2 follows the stream-time prefill configuration used by ReKV [10]. During causal stream processing, each incoming video unit uses an attention sink together with a bounded local window. This restriction applies to stream-time prefill rather than the retrieval scope: ShallowStream still retains a full-history shallow index and can retrieve evidence from the entire observed stream. Under this deployment-oriented configuration, shallow representations already provide effective video-question matching signals, while deeper stream-time prefill incurs additional computation.

An additional dense complete-causal-prefix control confirms that the preferred retrieval depth depends on the stream-time attention regime. Dense full-history attention can refine retrieval representations through deeper processing, but its prefill cost grows with the accumulated history and therefore does not provide bounded per-unit cost for open-ended streams. ShallowStream instead targets practical bounded-context streaming, where retrieval signals emerge early and full-depth computation can be reserved for query-relevant evidence.

Table 3 Main implementation settings for the two evaluated backbones.

<table><tr><td>Setting</td><td>Qwen3-VL-8B</td><td>LLaVA-OneVision-7B</td></tr><tr><td colspan="3">Backbone and Stream Processing</td></tr><tr><td>Pruning boundary P</td><td>5</td><td>4</td></tr><tr><td>Sampling rate, OVO / StreamingBench</td><td>1 / 1 FPS</td><td>1 / 1 FPS</td></tr><tr><td>Video unit</td><td>2 frames</td><td>1 frame</td></tr><tr><td>Stream prefill window</td><td>64 units, 128 frames</td><td>128 units, 128 frames</td></tr><tr><td colspan="3">Query Routing</td></tr><tr><td>Gate prompt</td><td>ten shot</td><td>ten shot</td></tr><tr><td>Gate calibration set</td><td colspan="2">200 shared query-only examples</td></tr><tr><td>Gate threshold  $\tau_g$ </td><td>11.0</td><td>0.875</td></tr><tr><td colspan="3">Evidence Selection and Generation</td></tr><tr><td>Query representation</td><td colspan="2">last prompt token</td></tr><tr><td>Visual candidates per shallow layer</td><td colspan="2">64 tokens</td></tr><tr><td>Vote-ranked candidate pool</td><td colspan="2">32 historical units</td></tr><tr><td>Selected historical evidence</td><td colspan="2">8 units with max-min diversity</td></tr><tr><td>Temporal expansion</td><td colspan="2">one preceding unit per selected unit</td></tr><tr><td>Recent context, retrieval / recent-only</td><td colspan="2">6 / 2 units</td></tr><tr><td>Maximum new tokens</td><td colspan="2">16</td></tr></table>

## A.4 Pruning-Boundary Accuracy and Cost

The first five layers already form an effective visual evidence index, allowing ShallowStream to retain its strongest accuracy without unnecessary continuous-stream depth. Figure 8 reports a full OVO-Bench Backward sweep that varies only the pruning boundary while holding routing, evidence selection, and recent-only outputs fixed. The P = 5 boundary, selected beforehand from LVBench, achieves the strongest EPM, HLD, and Backward average, with the latter reaching 58.27; increasing the boundary through P = 19 provides no further gain.

Table 4 Cost summary under the final calibrated Gate and token-vote retriever. Stream-time prefill is averaged over the same five long videos; query components use the matched full-history LC-off setting.

<table><tr><td>Measurement</td><td>Setting or component</td><td>Cost</td></tr><tr><td rowspan="3">Stream-time prefill</td><td>P=1</td><td>9.47 ms/frame</td></tr><tr><td>P=5</td><td>10.72 ms/frame</td></tr><tr><td>P=19</td><td>15.53 ms/frame</td></tr><tr><td rowspan="3">Query-time computation</td><td>Full query</td><td>1.759 s/query</td></tr><tr><td>Gate</td><td>92.7 ms/query</td></tr><tr><td>Evidence selection</td><td>106.0 ms/query</td></tr></table>

Shallow Processing Preserves Accuracy at Lower Cost. ShallowStream's efficiency advantage follows directly from restricting continuous stream processing to shallow layers. As shown in Table 4, the observation-motivated $P = 5$ boundary requires $31.0\%$ less per-frame prefill than $P = 19$ while preserving the strongest accuracy in Figure 8. Gate routing and evidence selection also occupy only a small fraction of total query computation. Thus, shallow continuous encoding preserves the method's favorable operating point even after accounting for its stronger query-time evidence selection.

## A.5 Query-Logit Gate Calibration

We construct a benchmark-independent query-only calibration set from synthetically generated labeled questions under the same retrospective-versus-recent routing definition as the ten-shot prompt. No OVO-

![](images/11.jpg)  
Figure 8 Sensitivity to the pruning boundary P on OVO-Bench Backward under the final calibrated Gate and token-vote retriever. Routing and evidence selection are held fixed across depths.

Bench or StreamingBench queries are used. For each backbone, we apply the ten-shot prompt and compute $s(q) = \ell_{\mathrm{ret}}(q) - \ell_{\mathrm{recent}}(q)$ . We select a backbone-specific threshold using a precision-first criterion that requires the one-sided 95% Wilson lower bound on retrieval precision to be at least 90%, and freeze it before evaluating either benchmark.

Table 5 Query-logit Gate calibration on the benchmark-independent query-only set.

<table><tr><td>Backbone</td><td> $\tau_g$ </td><td>Precision</td><td>95% lower bound</td><td>Recall</td></tr><tr><td>Qwen3-VL-8B</td><td>11.0</td><td>96.04%</td><td>91.47%</td><td>97.00%</td></tr><tr><td>LLaVA-OneVision-7B</td><td>0.875</td><td>97.78%</td><td>90.63%</td><td>44.00%</td></tr></table>

## A.6 Query-Time Scaling with Retained History

We evaluate the cost of querying a retained shallow history across a 16× range under full-history LC-off and the matched final LC-on setting. These wall-clock measurements include transfer from the host-resident archive and selected-context assembly. Total query latency remains nearly unchanged as the history grows under both settings. Long-cluster compression also keeps evidence-selection cost essentially constant, while Gate and decoding latency remain nearly invariant. Thus, even the complete shallow history remains responsive, while compression additionally bounds the history-dependent selection stage.

![](images/12.jpg)  
Observed history (frames)  
Figure 9 Query-time scaling on an NVIDIA RTX 5090. All six collected history lengths are shown. (a) Total query latency and time to first token (TTFT). (b) Evidence-selection and Gate latency. (c) Decoding latency. Solid circles denote full-history LC-off and dashed squares denote the matched final LC-on setting. Curves show means over five retrieval queries, and shaded regions denote 95% confidence intervals.

## A.7 Ten-Shot Router Prompt

For reproducibility, the complete prompt template used by our ten-shot query-logit router is given below. [Input video question] denotes the question inserted at inference time.

```txt
Ten-Shot Query-Logit Router Prompt

You are deciding whether answering a video question requires retrieving older video memory. The system already has the latest video segment immediately available. Do not answer the video question itself.

Routing options:
A. Answering reliably requires inspecting earlier video memory.
B. The latest video segment is sufficient; older video memory is unnecessary.

Here are labeled routing examples:

Example 1:
Video question: What object is the person holding in the latest visible moment?
Correct routing option: B

Example 2:
Video question: Where did the person leave the keys near the beginning of the video?
Correct routing option: A

Example 3:
Video question: What word is currently displayed on the screen?
Correct routing option: B

Example 4:
Video question: How many times did the bell ring over the course of the video?
Correct routing option: A

Example 5:
Video question: Which item did the cook pick up first?
Correct routing option: A

Example 6:
Video question: What color is the vehicle visible in the latest scene?
Correct routing option: B

Example 7:
Video question: What was inside the box before it was emptied?
Correct routing option: A

Example 8:
Video question: What action is the person performing right now?
Correct routing option: B
```

Example 9:

Video question: Which object is immediately to the left of the cup in the latest frame? Correct routing option: B

Example 10:

Video question: How has the room changed compared with its appearance earlier in the video? Correct routing option: A

Now route this video question:

<video\_question>

[Input video question]

</video\_question>

Output only A or B.

Routing answer: