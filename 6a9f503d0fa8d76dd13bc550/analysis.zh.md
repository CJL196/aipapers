# 1. 论文基本信息

## 1.1. 标题

论文标题为 **ShallowStream: Index Shallow then Answer Deep for Streaming Video Understanding**。其中“Index Shallow then Answer Deep”（先浅层索引，再深层回答）概括了全文的核心思想：在视频流持续到达、但未来问题尚不可知的阶段，只用多模态大语言模型（MLLM）的浅层（shallow layers）构建轻量索引；只有当真实问题到达时，才把计算资源集中到与问题相关的证据片段上，并用全深度模型生成答案。

## 1.2. 作者

作者为：

* Jitai Hao¹\*  
* Ke Yang¹\*  
* Qiang Huang¹†  
* Jun Yu¹†  

  作者单位均为哈尔滨工业大学（深圳），即 Harbin Institute of Technology (Shenzhen)。标注 $\*Equal contribution$ 表示前两位作者贡献相当；标注 `†Corresponding authors` 表示 Qiang Huang 与 Jun Yu 为通讯作者。论文也给出通讯邮箱 `{huangqiang, yujun}@hit.edu.cn` 和开源仓库地址 `images/1.jpg)
*该图像是Figure 1柱状图，展示了连续流效率对比。左图显示归一化延迟，ShallowStream在每帧Prefill和10秒端到端延迟上均最低（基准为1）。右图显示OVO整体平均性能，ShallowStream达到69.5，优于HERMES（57.2）和OASIS（67.7）。*

## 2.2. 核心贡献/主要发现

论文的主要贡献可归纳为：

1. **观察：浅层足够用于检索**  
   在流式视频理解中，MLLM 的浅层已经能够较强地识别与问题相关的历史视频单元。作者通过图 2 展示：Qwen3-VL-8B 在第 4 层（共 28 层）、LLaVA-OneVision-7B 在第 3 层（共 32 层）附近已经表现出很强检索能力，而继续增加预填充层数会显著增加延迟。

下图（原文 Figure 2）展示层级检索能力与流式预填充成本之间的关系。

![](images/2.jpg)

![Figure 2 Layer-wise retrieval capability and stream-time prefill cost on LVBench. The left and right plots show results for Qwen3-VL-8B and LLaVA-OneVision-7B, respectively. We vary only the layer used for video-question matching. Latency is measured per video unit.](images/3.jpg)
*该图像是折线图，展示了在LVBench基准上，随着模型层级索引（Layer Index）的变化，视频问答准确率（QA Mean）与流式预填充延迟（Latency Mean）的变化趋势。横轴为层级索引，左纵轴为准确率百分比，右纵轴为延迟（ms/unit）。随着层级加深，延迟显著增加，而准确率呈现波动。*

2. **提出 ShallowStream 框架**  
   ShallowStream 将流式系统拆成两个阶段：

   * 查询无关（query-agnostic）流处理阶段：只执行浅层预填充，维护轻量全历史视觉索引；
   * 查询时（query-time）回答阶段：通过轻量门控判断是否需要历史检索，用浅层注意力进行证据选择，再对选定证据执行全深度预填充与生成。

3. **设计轻量检索机制**  
   包括浅层键值索引、单元级多样性描述符、query-logit gate、token voting、max-min diversity selection、时间邻居扩展，以及可选的长程聚类压缩。

4. **实现显著效率收益**  
   在 OVO-Bench 上，ShallowStream 与最强流式方法性能相当，同时大幅降低每帧预填充延迟和 10 秒端到端延迟。论文报告在长视频上，每帧预填充延迟最高降低 52.1 倍，10 秒端到端延迟最高降低 11.9 倍。

---

# 3. 预备知识与相关工作

## 3.1. 基础概念

### 3.1.1. 流式视频理解与非对称负载

流式视频理解（streaming video understanding）是指模型必须按时间顺序处理连续视频流。与离线视频理解不同，模型不能访问未来帧，也不能提前知道用户会在何时提出什么问题。

论文使用如下记号描述视频流：

$X = \{x_{t}\}_{t=1}^{\infty}$

其中 $x_t$ 表示第 $t$ 个视频单元。对 Qwen3-VL，一个视频单元包含 2 个采样帧；对 LLaVA-OneVision，一个视频单元包含 1 个采样帧。在查询时间 $T$，系统只能访问已观测前缀：

$$
X_{\leq T} = \{x_{t}\}_{t=1}^{T}
$$

未来视频 $X_{>T}$ 和未提出的问题 $q_T$ 都不可知。

这种设定的核心困难是：系统必须在不知道未来问题的时候，预先决定保留多少计算结果；如果保留太少，会丢失历史证据；如果保留太多或计算太深，又会浪费大量资源。

### 3.1.2. 多模态大语言模型、视觉词元、预填充与键值缓存

多模态大语言模型（multimodal large language model, MLLM）通常包含：

* 视觉编码器（vision encoder）$E_v$：把图像或视频帧转换成视觉词元（visual tokens）；
* 语言 Transformer（language Transformer）$F = \{F^i\}_{i=0}^{L-1}$：处理文本和视觉词元序列，并生成答案。

  视觉词元（visual token）可以理解为模型把一张图切成若干小块或特征单元后得到的离散/连续表示，供 Transformer 处理。

`prefill`（预填充）指模型在处理输入序列时，为后续自回归生成计算并缓存键值状态的过程。对于 Transformer 语言模型，每一层在处理 token 时会产生：

* Key 向量：用于匹配历史词元；
* Value 向量：用于聚合历史信息。

  这些键值通常会被缓存为 KV cache（键值缓存），以便后续 token 生成时不必重复计算历史词元。

### 3.1.3. 模型深度、浅层与全深度

语言 Transformer 有 $L$ 层。论文定义一个“剪枝边界”（pruning boundary）$P \ll L$，把模型分成两部分：

* 浅层 MLLM：层 `[0, P)`
* 深层 MLLM：层 `[P, L)`

  ShallowStream 的关键设计是：在持续视频流处理阶段只运行浅层 `[0, P)`，而在最终回答阶段对选中证据运行完整 $L$ 层。这里的“全深度”（full-depth）指从第 0 层到第 `L-1` 层全部执行。

### 3.1.4. 注意力机制与 RoPE 感知评分

论文依赖 Transformer 注意力进行检索评分。虽然本文没有重新写出标准注意力公式，但理解 Eq. (11) 需要补充 Transformer 注意力计算。标准缩放点积注意力为：

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

其中：

* $Q$：查询向量（query）
* $K$：键向量（key）
* $V$：值向量（value）
* $d_k$：键向量维度，用于缩放防止点积过大
* $\mathrm{softmax}(\cdot)$：把分数归一化为概率分布

  在视觉-语言模型中，问题 token 可以作为 query，历史视频视觉词元可以作为 key/value。论文 Eq. (11) 使用“last prompt token”的注意力分数来评估哪些视觉词元与问题最相关。

论文还提到 RoPE-aware Q-K attention（旋转位置编码感知注意力）。RoPE（Rotary Position Embedding）是一种把位置信息嵌入注意力向量旋转中的技术。这里可理解为：注意力分数不是忽略位置的简单相似度，而是考虑了视频词元时间位置与查询位置关系的评分。

### 3.1.5. 检索、门控、多样性选择与长程聚类压缩

本文包含几个关键机制：

* `retrieval index`（检索索引）：把历史视频单元编码为轻量表示，使问题到来时可以快速查找相关证据。
* `query-logit gate`（查询 logit 门控）：通过一次文本前向计算判断是否需要检索历史。
* `token voting`（词元投票）：不是把每个视频单元压缩成一个粗粒度分数，而是统计该单元中有多少视觉词元被浅层注意力选中，从而保留 token 级证据。
* `max-min diversity selection`（最大最小多样性选择）：在候选单元中选择彼此差异较大的证据，避免选出一堆冗余相似帧。
* `long-cluster compression`（长程聚类压缩）：当历史很长时，把较旧单元聚成固定大小代表，降低内存增长。

  ---

## 3.2. 前人工作

### 3.2.1. 查询无关流处理

在查询无关阶段，已有方法主要围绕如何持续维护视频历史表示。论文相关工作中提到：

* VideoStreaming：通过跨片段传播记忆来连接视频内容。
* VideoLLaMB：使用循环记忆桥（recurrent memory bridges）连接片段。
* ReKV：保存完整视频 KV cache，可放在 RAM 或磁盘上。
* StreamKV：基于片段进行自适应压缩与检索。
* StreamMem、InfiniPot-V、HERMES：通过代理查询注意力、时间冗余、Value Norm、层级近期性与注意力线索等机制约束 KV cache 大小。
* TimeChat-Online、StreamingTOM：在完整 MLLM 预填充前减少视觉词元。
* Vista：索引紧凑场景摘要，同时把高分辨率帧存储在 CPU 内存中。

  这些方法大多仍会在某些阶段为视频内容构建较深层状态，或者通过压缩、合并、卸载来缓解内存问题。论文认为这仍然可能花费了“未来不会被用到”的深度计算。

### 3.2.2. 查询时回答

在查询时，已有方法大致分两类：

1. 直接使用或检索历史状态  
   StreamMem、InfiniPot-V、HERMES 复用压缩 KV；ReKV、StreamKV、LiveVLM、V-Rex 检索历史状态；StreamingTOM 从量化记忆中取词元组；Vista 召回索引场景及高分辨率内容。

2. 按需触发检索  
   OASIS 和 WeaveTime 先判断当前证据是否不足，再触发历史检索。但论文指出，这类方法可能需要一次答案级推理进行路由，若检索激活还需要第二次推理，代价较高。

ShallowStream 的区别是：路由不依赖昂贵完整推理，而是用浅层查询 logit 做轻量判断；检索选择也主要在浅层索引中完成，最后只对选定证据做全深度计算。

---

## 3.3. 技术演进

从技术脉络看，流式视频理解经历了如下演进：

1. **离线长视频问答**：视频完整可得，问题也已知，因此可以先检索、再推理，甚至使用多轮 agent。
2. **在线视频 LLM**：开始强调因果流式处理，但往往需要训练专用流式模型。
3. **训练无关的离线转在线方法**：使用现有 MLLM，但通过 KV cache、记忆、压缩、检索来处理流式历史。
4. **KV 与记忆优化**：包括裁剪、合并、量化、层级记忆、事件摘要、CPU/GPU 分层存储。
5. **查询自适应与按需检索**：试图只在需要历史时访问历史，减少无关历史干扰。
6. **深度感知的流式处理**：本文提出的新视角——不再默认每一帧都必须经过完整模型深度，而是把浅层作为“流式索引层”，把深层作为“证据回答层”。

   因此，ShallowStream 处在“KV cache 管理”“检索增强流式推理”“模型深度利用”三条技术线的交叉点。

---

## 3.4. 差异化分析

与主要相关方法相比，ShallowStream 的核心差异如下：

* 相比 ReKV 等 KV-centric 方法：这些方法通常对完整视频 KV cache 进行存储或检索，但视频帧仍可能经过全深度预填充；ShallowStream 在流处理阶段只浅层预填充。
* 相比 StreamKV、InfiniPot-V、HERMES、StreamMem 等压缩方法：它们主要压缩已经构建的 KV 状态，计算已经发生；ShallowStream 试图避免不必要的深度计算。
* 相比 TimeChat-Online、StreamingTOM 等视觉词元裁剪方法：它们关注“处理多少视觉 token”，ShallowStream 关注“处理多少 Transformer 层”。
* 相比 OASIS、WeaveTime 等按需检索方法：它们可能需要进行完整答案级推理来路由；ShallowStream 用单 token logit 差值做轻量门控。
* 相比 SimpleStream 等近期上下文基线：它们依赖近期帧，可能无法回答需要回溯很早历史的问题；ShallowStream 保留浅层全历史索引，可选择性检索早期证据。
* 相比长视频 agent（VideoTree、WorldMM、LongVideo-R1）：这些方法通常假设完整视频可随机访问且问题已知；流式场景中未来问题和未来帧都不可知，ShallowStream 专门解决这一差异。

  ---

# 4. 方法论

## 4.1. 方法原理

ShallowStream 的核心直觉是：

> 视频流处理阶段的任务不是立即回答未来问题，而是建立一个能够被未来问题检索的轻量历史索引。  
> 因此，可以只使用 MLLM 浅层完成索引；等到问题到来后，再对真正需要的证据调用全深度模型。

这带来三个好处：

1. 大幅降低高频帧预填充成本；
2. 避免为所有历史帧维护全深度 KV cache；
3. 保留全历史可检索性，同时把昂贵深层计算限制在少量证据上。

   下图（原文 Figure 3）展示了完整流程：视频单元先经过浅层 MLLM 构建轻量视觉记忆；查询到来时，先通过 query-logit gate 判断是否需要历史；若需要，则用浅层注意力评分、跨层帧投票和 max-min 多样性选择检索证据；最后把选中历史和近期上下文交给全深度 MLLM 生成答案。可选的 long-cluster 模块用于压缩旧单元以稳定内存。

   ![Figure 3 Overview of ShallowStream. Incoming video units are processed only by the shallow MLLM layers to build a lightweight visual memory. At query time, a query-logit gate determines whether historical retrieval is needed; when activated, shallow-layer attention scoring, cross-layer frame voting, and max-min diversity selection identify the evidence frame to retrieve. The selected history and recent context are then processed by the full-depth MLLM for answer generation. Under a constrained memory budget, the optional long-cluster module compresses older units into fixed-size representatives.](images/4.jpg)
   *该图像是ShallowStream框架的流程图（Figure 3）。它展示了流式视频输入的管道概览，包括仅使用浅层MLLM构建视觉记忆、检索门控机制、基于注意力评分和多样性选择的视觉记忆检索，以及可选的长时聚类模块和基于证据的深度学习回答生成。*

---

## 4.2. 核心方法详解

### 4.2.1. 符号定义与总体流程

论文基于一个预训练 MLLM。该模型包含：

* 视觉编码器 $E_v$
* 语言 Transformer $F = \{F^i\}_{i=0}^{L-1}$，共 $L$ 层
* 剪枝边界 $P$，满足 $P \ll L$

  第 $i$ 层输入隐藏状态 $H_t^i$，输出 $H_t^{i+1}$，并产生 Key 与 Value：

$K_t^i,\quad V_t^i$

视觉编码器把视频单元 $x_t$ 映射成视觉词元集合，其索引集记为：

$P_t$

浅层 MLLM 是层 `[0,P)`，深层 MLLM 是层 `[P,L)`。

整体流程分为：

1. 查询无关浅层索引构建；
2. 可选长程聚类压缩；
3. 查询时门控与证据检索；
4. 选择性全深度生成。

   ---

### 4.2.2. 查询无关浅层索引构建

#### 4.2.2.1. 流式浅层预填充

当新视频单元 $x_t$ 到达时，ShallowStream 先通过视觉编码器得到初始视觉隐藏状态：

$H_t^0 = E_v(x_t)$

然后只让浅层处理它，而不是全部 $L$ 层。Eq. (1) 为：

$$
\left(\boldsymbol {H} _ {t} ^ {i + 1}, \boldsymbol {K} _ {t} ^ {i}, \boldsymbol {V} _ {t} ^ {i}\right) = F ^ {i} \left(\boldsymbol {H} _ {t} ^ {i}; \mathcal {C} _ {t - 1} ^ {i}\right), \qquad i = 0, \ldots , P - 1.\tag{1}
$$

符号解释：

* $\boldsymbol{H}_t^i$：第 $t$ 个视频单元在第 $i$ 层的隐藏状态。
* $\boldsymbol{H}_t^{i+1}$：第 $t$ 个视频单元经过第 $i$ 层后的输出隐藏状态。
* $\boldsymbol{K}_t^i$：第 $i$ 层产生的 Key 状态。
* $\boldsymbol{V}_t^i$：第 $i$ 层产生的 Value 状态。
* $F^i$：第 $i$ 层 Transformer 层函数。
* $\mathcal{C}_{t-1}^i$：第 $i$ 层可访问的因果流式 KV cache，即历史已处理内容。
* $P$：浅层边界；$i=0,\ldots,P-1$ 表示只执行前 $P$ 层。
* 跳过 $F^P,\ldots,F^{L-1}$，因此每个单元的计算深度从 $L$ 降到 $P$。

  这里的关键是：流式阶段不产生也不保留全深度 KV，只产生浅层 KV 作为索引基础。

#### 4.2.2.2. 全历史浅层缓存

为了在查询时能够访问远距离历史，ShallowStream 保留所有已观测单元在每一浅层的 KV：

$$
C _ {T} ^ {\mathrm{shallow}} = \left\{\left(\boldsymbol {K} _ {1: T} ^ {i}, \boldsymbol {V} _ {1: T} ^ {i}\right) \right\} _ {i = 0} ^ {P - 1}.\tag{2}
$$

符号解释：

* $C_T^{\mathrm{shallow}}$：到时间 $T$ 为止保留的浅层缓存集合。
* $K_{1:T}^i$：第 $i$ 层所有历史单元 $x_1,\ldots,x_T$ 的 Key 拼接。
* $V_{1:T}^i$：第 $i$ 层所有历史单元的 Value 拼接。
* $i=0,\ldots,P-1$：只包括浅层，不包括深层。

  对每个详细单元 $x_t$，系统存储：

$$
m_t=\{H_t^0,(K_t^i,V_t^i)_{i=0}^{P-1},t\}
$$

即：

* 原始视觉输入状态 $H_t^0$
* 浅层 KV
* 时间戳 $t$

  这样，未来若该单元被选中，可以从 layer 0 重新进入全深度 Transformer，而不需要保存其全深度 KV。

#### 4.2.2.3. 单元级多样性描述符

为了做多样性选择和记忆管理，作者为每个单元构造固定长度描述符。Eq. (3) 为：

$$
\boldsymbol {k} _ {t} = \operatorname {Norm} \left(\frac {1}{| \mathcal {P} _ {t} |} \sum_ {p \in \mathcal {P} _ {t}} \operatorname {vec} \left(\boldsymbol {K} _ {t, p} ^ {P - 1}\right)\right).\tag{3}
$$

符号解释：

* $\boldsymbol{k}_t$：第 $t$ 个视频单元的紧凑描述符。
* $\mathcal{P}_t$：第 $t$ 个单元的视觉词元索引集合。
* $|\mathcal{P}_t|$：该单元包含的视觉词元数量。
* $\boldsymbol{K}_{t,p}^{P-1}$：第 $t$ 个单元中第 $p$ 个视觉词元在最后一浅层 `P-1` 的 Key 向量。
* $\operatorname{vec}(\cdot)$：把所有注意力头展平成一个向量。
* $\operatorname{Norm}(z)=z/\|z\|_2$：归一化为单位向量。
* 平均操作：把一个单元内所有视觉词元的浅层 Key 聚合成一个单元级向量。

  这个描述符不是用来替代细粒度 Key，而是用于：

* 长程聚类；
* 多样性选择；
* 固定长度记忆管理。

#### 4.2.2.4. 历史证据集与近期上下文

系统把当前流式记忆 $M_T$ 分成近期上下文和历史上下文：

$$
\mathcal {M} _ {T} = \mathcal {H} _ {T} \cup \mathcal {R} _ {T}, \qquad \mathcal {R} _ {T} = \{m _ {t} \mid T - N _ {r} <   t \leq T \}, \quad \mathcal {H} _ {T} = \mathcal {M} _ {T} \setminus \mathcal {R} _ {T}.\tag{4}
$$

符号解释：

* $\mathcal{M}_T$：当前总记忆集合。
* $\mathcal{R}_T$：最近 $N_r$ 个单元构成的近期上下文。
* $\mathcal{H}_T$：除近期上下文外的历史上下文。
* $N_r$：保留多少个近期单元。
* $t$：单元时间索引。

  近期上下文 $\mathcal{R}_T$ 总是用于当前场景感知；历史单元 $\mathcal{H}_T$ 只有当问题需要回溯证据时才检索。

---

### 4.2.3. 可选长程聚类压缩

当记忆超过预算 $B$ 时，ShallowStream 可以启用可选压缩，把较旧历史聚成长期簇，同时保留近期与近中期详细单元。Eq. (5) 为：

$$
\mathcal {M} _ {T} ^ {(B)} = \left\{ \begin{array} { l l } \mathcal {H} _ {T} \cup \mathcal {R} _ {T}, & \mathrm {Mem} (\mathcal {M} _ {T}) \leq B, \\ \mathcal {L} _ {T} \cup \mathcal {S} _ {T} \cup \mathcal {R} _ {T}, & \mathrm {Mem} (\mathcal {M} _ {T}) > B. \end{array} \right.\tag{5}
$$

符号解释：

* $\mathcal{M}_T^{(B)}$：在内存预算 $B$ 下的最终记忆配置。
* $\mathrm{Mem}(\mathcal{M}_T)$：当前详细记忆占用的存储量。
* $B$：可保留的历史详细记忆预算。
* $\mathcal{L}_T$：长期簇集合。
* $\mathcal{S}_T \subset \mathcal{H}_T$：仍然以详细形式保留的近中期历史。
* $\mathcal{R}_T$：始终详细保留的近期上下文。

  如果内存未超预算，就保留所有详细历史；如果超过预算，就把更老的历史压缩为固定大小簇代表。

#### 4.2.3.1. 簇分配与质心更新

较旧单元离开详细窗口时，会加入最近簇或开启新簇。Eq. (6) 为：

$$
C (m _ {t}) = \left\{ \begin{array} { l l } C _ { j }, & \boldsymbol {k} _ {t} ^ {\top} \boldsymbol {c} _ {j} \geq \tau , \\ C _ { j + 1 }, & \text { otherwise }, \end{array} \right. \quad \boldsymbol {c} _ {j} \leftarrow \operatorname {Norm} \bigg (\frac {n _ {j} \boldsymbol {c} _ {j} + \boldsymbol {k} _ {t}}{n _ {j} + 1} \bigg).\tag{6}
$$

符号解释：

* $C(m_t)$：单元 $m_t$ 被分配到的簇。
* $C_j$：第 $j$ 个长期簇。
* $c_j$：第 $j$ 个簇的质心向量。
* $k_t$：第 $t$ 个单元的 Eq. (3) 描述符。
* $\tau$：簇相似性阈值，不是门控阈值 $\tau_g$。
* $n_j$：簇 $C_j$ 当前成员数。
* 若 $k_t^\top c_j \geq \tau$，说明该单元与当前簇相似，加入 $C_j$；否则开启新簇 $C_{j+1}$。
* 质心更新采用归一化运行平均，使簇质心表示该簇整体语义。

#### 4.2.3.2. 簇级 KV 代表更新

每个簇维护固定大小浅层 KV 代表。Eq. (7) 为：

$$
(\overline {{\boldsymbol {K}}} _ {j} ^ {i}, \overline {{\boldsymbol {V}}} _ {j} ^ {i}) \leftarrow \frac {n _ {j} (\overline {{\boldsymbol {K}}} _ {j} ^ {i} , \overline {{\boldsymbol {V}}} _ {j} ^ {i}) + (\boldsymbol {K} _ {t} ^ {i} , \boldsymbol {V} _ {t} ^ {i})}{n _ {j} + 1}.\tag{7}
$$

符号解释：

* $\overline{K}_j^i$：第 $j$ 个簇在第 $i$ 浅层的平均 Key 代表。
* $\overline{V}_j^i$：第 $j$ 个簇在第 $i$ 浅层的平均 Value 代表。
* $K_t^i,V_t^i$：新加入单元在第 $i$ 浅层的 KV。
* 该更新也是运行平均，因此簇的存储不随成员数无限增长。

  每个簇还维护一个输入级视觉代表 $\overline{H}_j^0$。作者说明其可以是：

* 离质心最近的源单元；
* 平均视觉嵌入。

  被选中时，系统只消费这一个代表，而不是恢复所有成员，因此主机到设备传输量固定。

---

### 4.2.4. 查询时浅层查询预填充与门控

当问题 $q$ 到达时，系统先把问题附加到已缓存视频历史上，并只通过浅层处理问题。Eq. (8) 为：

$$
\left(\boldsymbol {H} _ {q} ^ {i + 1}, \boldsymbol {Q} _ {q} ^ {i}\right) = F ^ {i} \left(\boldsymbol {H} _ {q} ^ {i}; \boldsymbol {C} _ {T} ^ {i}\right), \qquad i = 0, \ldots , P - 1.\tag{8}
$$

符号解释：

* $\boldsymbol{H}_q^i$：查询 $q$ 在第 $i$ 层的隐藏状态。
* $\boldsymbol{H}_q^{i+1}$：经过第 $i$ 层后的查询状态。
* $\boldsymbol{Q}_q^i$：第 $i$ 层的原始查询状态，用于后续证据评分。
* $F^i$：第 $i$ 层。
* $\boldsymbol{C}_T^i$：第 $i$ 层保留的视频历史 KV cache。
* $i=0,\ldots,P-1$：仍然只执行浅层。

  这一步允许查询在浅层“看到”全部历史索引。未压缩模式下提供精确全历史浅层注意力；长程聚类模式下则通过近期详细单元和压缩历史代表覆盖完整时间线。

#### 4.2.4.1. Query-Logit Retrieval Gate

并非所有问题都需要回溯历史。有些问题是“当前画面里有什么”，只需要近期上下文；有些问题是“早期发生了什么”，需要历史检索。ShallowStream 用模型自身输出 logit 做轻量判断。

作者构造一个固定路由 prompt `r(q)`，包含少量示例和两个单 token 选项：

* A：需要更早视频记忆；
* B：最新视频段已足够。

  一次文本-only 前向计算得到 next-token logits。Eq. (9) 为：

$$
\ell_ {\mathrm{ret}} (q) = \operatorname {Logit} _ {A} (r (q)), \quad \ell_ {\mathrm{recent}} (q) = \operatorname {Logit} _ {B} (r (q)).\tag{9}
$$

符号解释：

* $\ell_{\mathrm{ret}}(q)$：模型预测输出 token A 的 logit，即需要检索历史。
* $\ell_{\mathrm{recent}}(q)$：模型预测输出 token B 的 logit，即近期上下文足够。
* `r(q)`：把问题 $q$ 放入路由 prompt 后的完整输入。
* $\operatorname{Logit}_A$ 和 $\operatorname{Logit}_B$：分别取对应 token 的未归一化分数。

  门控函数为：

$$
g (q) = \mathbf {1} \left[ \ell_ {\mathrm{ret}} (q) - \ell_ {\mathrm{recent}} (q) \geq \tau _ {g} \right].\tag{10}
$$

符号解释：

* `g(q)`：二值门控结果。
* $\mathbf{1}[\cdot]$：指示函数，条件成立为 1，否则为 0。
* $\ell_{\mathrm{ret}}(q)-\ell_{\mathrm{recent}}(q)$：检索历史相对近期上下文的语义偏好分数。
* $\tau_g$：每个 backbone 校准一次并冻结的阈值。

  若 $g(q)=0$，只用 $\mathcal{R}_T$；若 $g(q)=1$，从详细历史检索，并可同时使用长期簇。

这个门控的优势是：它不需要训练单独 router，也不使用 benchmark 标签；它复用预训练模型对“回顾性 vs 当前性”问题的语义区分。论文附录说明，门控阈值在一个 benchmark-independent calibration set 上校准。

---

### 4.2.5. 证据检索与多样性选择

当 $g(q)=1$ 时，系统需要决定哪些历史单元是证据。ShallowStream 不把每个单元简单压成一个全局相似度分数，而是保留 token 级证据。

#### 4.2.5.1. Token-level attention voting

设：

$$
\mathcal {P}(\mathcal {S}_{T}) = \bigcup_{m_{t} \in \mathcal {S}_{T}} \mathcal {P}_{t}
$$

表示详细历史记忆 $\mathcal{S}_T$ 中所有候选视觉词元。未压缩模式下：

$S_T = H_T$

在每个浅层 $i$，系统重建从最后一个 prompt token 到候选视觉词元的缩放 RoPE-aware Q-K attention，并跨注意力头平均，记为：

$\alpha_{i,p}$

然后每层保留注意力最高的 $M$ 个视觉词元。Eq. (11) 为：

$$
\mathcal {V} _ {i} ^ {M} = \mathrm {TopM} _ {p \in \mathcal {P} (\mathcal {S} _ {T})} \alpha_ {i, p}, \qquad i = 0, \ldots , P - 1.\tag{11}
$$

符号解释：

* $\alpha_{i,p}$：第 $i$ 层、视觉词元 $p$ 的注意力分数。
* $\mathrm{TopM}$：选择分数最高的 $M$ 个词元。
* $\mathcal{V}_i^M$：第 $i$ 层被选中的 top-M 词元集合。
* $p \in \mathcal{P}(\mathcal{S}_T)$：候选词元来自详细历史。
* $i=0,\ldots,P-1$：跨所有浅层选择。

  这里 $M$ 在论文实现中设置为每层 64 个候选视觉词元。

#### 4.2.5.2. 单元投票

每个历史单元根据其词元被选中的次数获得票数。Eq. (12) 为：

$$
v _ {t} = \sum_ {i = 0} ^ {P - 1} \sum_ {p \in \mathcal {P} _ {t}} \mathbf {1} \big [ p \in \mathcal {V} _ { i } ^ { M } \big ], \qquad m _ {t} \in \mathcal {S} _ {T}.\tag{12}
$$

符号解释：

* $v_t$：第 $t$ 个单元的总票数。
* 外层求和：对所有浅层 $i$ 累计。
* 内层求和：对该单元内所有视觉词元 $p$ 累计。
* $\mathbf{1}[p \in \mathcal{V}_i^M]$：如果该词元在第 $i$ 层被选中，则为 1，否则为 0。
* $m_t \in \mathcal{S}_T$：只统计详细历史候选。

  投票机制让一个单元如果有多个视觉词元被查询注意力选中，就会获得更高证据权重。

#### 4.2.5.3. 多样性选择与时间扩展

论文先按票数排名，用累计注意力质量作为 tie-breaker，再保留前 `4K` 个候选。随后在 Eq. (3) 的归一化描述符空间中使用 max-min selection：

* 初始化选择最远的一对候选；
* 重复添加“与已选集合最小余弦距离最大”的候选；
* 直到保留 $K$ 个单元。

  这样避免证据预算被冗余相似帧占满。最终详细证据集合定义为：

$$
\mathcal {E} _ {\mathrm{det}} (q) = \left\{ \begin{array} { l l } \mathcal {R} _ {T}, & g (q) = 0, \\ \mathcal {R} _ {T} \cup \mathrm {Nbr} \big ( \mathrm {DivTopK} _ {K} (\mathcal {S} _ {T}; v, k) \big ), & g (q) = 1, \end{array} \right.\tag{13}
$$

符号解释：

* $\mathcal{E}_{\mathrm{det}}(q)$：最终用于详细全深度处理的证据集合。
* 若门控为 0，只用近期上下文 $\mathcal{R}_T$。
* 若门控为 1，包含近期上下文，并加入多样性选择的历史证据。
* $\mathrm{DivTopK}_K(\mathcal{S}_T;v,k)$：根据票数 $v$ 与描述符 $k$ 从候选集中选择 $K$ 个多样单元。
* $\mathrm{Nbr}(\cdot)$：返回被选单元及其时间邻居。论文实现中选择每个被选单元的一个前邻单元，以补充局部时序上下文。

#### 4.2.5.4. 长期簇检索

如果启用长程压缩，还需要从簇集合中选择证据。Eq. (14) 为：

$$
\mathcal {E} _ {\mathrm{cl}} (q) = \left\{ \begin{array} { l l } \varnothing , & g (q) = 0, \\ \mathrm {TopK} _ { K _ { \ell } } \left( \mathcal {L} _ { T } ; Q _ { q } ^ { P - 1 } , c \right) , & g (q) = 1, \end{array} \right.\tag{14}
$$

符号解释：

* $\mathcal{E}_{\mathrm{cl}}(q)$：被选中的长期簇集合。
* $\varnothing$：空集，门控为 0 时不检索长期簇。
* $\mathcal{L}_T$：长期簇集合。
* $Q_q^{P-1}$：查询在最后一浅层的查询表示。
* $c$：簇质心集合。
* $\mathrm{TopK}_{K_\ell}$：从簇中按查询-质心相关性选择 $K_\ell$ 个簇。

  详细单元与簇代表会去重，并按时间顺序恢复。门控决定“是否需要历史”，token voting、多样性选择和簇质心检索决定“使用哪些证据”。

---

### 4.2.6. 选择性全深度回答生成

浅层 KV 只用于上下文化查询和证据选择，不作为生成状态直接续写。对详细证据，系统收集其保留的输入状态 $H_t^0$；对簇证据，收集一个固定大小输入代表 $\overline{H}_j^0$。

完整组装与生成公式为 Eq. (15)：

$$
\begin{array} { r l r } & { \widetilde {H} ^ {0} = \mathrm {Compose} \Big (\{H _ {t} ^ {0} \} _ {t \in \mathcal {E} _ {\mathrm{det}} (q)}, \{\overline {{H}} _ {j} ^ {0} \} _ {j \in \mathcal {E} _ {\mathrm{cl}} (q)}, q \Big ), } \\ & { \widetilde {H} ^ {i + 1} = F ^ {i} \Big (\widetilde {H} ^ {i} \Big ), } & { i = 0, \ldots , L - 1 , } \\ & { \hat { \boldsymbol {y} } = \arg \max _ { \boldsymbol {y} } p _ {\Theta} \Big ( \boldsymbol {y} \mid \widetilde {H} ^ {L} \Big ). } \end{array}\tag{15}
$$

符号解释：

* $\widetilde{H}^0$：最终输入到全深度模型的组合状态。
* $\mathrm{Compose}(\cdot)$：把选中详细单元、选中簇代表和问题 $q$ 拼接/组织成输入序列。
* $\{H_t^0\}_{t \in \mathcal{E}_{\mathrm{det}}(q)}$：选中历史单元的原始视觉状态。
* $\{\overline{H}_j^0\}_{j \in \mathcal{E}_{\mathrm{cl}}(q)}$：选中簇的视觉代表。
* $F^i$：第 $i$ 层完整 Transformer 层。
* $i=0,\ldots,L-1$：执行全部 $L$ 层。
* $\widetilde{H}^L$：全深度处理后的最终隐藏状态。
* $p_\Theta(y\mid\widetilde{H}^L)$：参数为 $\Theta$ 的模型生成答案 $y$ 的概率。
* $\hat{y}$：argmax 得到的最终答案。

  这一步的意义是：只有被检索出的证据和近期上下文会接受完整深度计算。未选中单元仍可通过浅层索引被未来问题发现，但不会占用全深度计算与全深度 KV。

---

## 4.3. 关键直觉

ShallowStream 的合理性来自三个相互耦合的直觉：

1. **检索与回答可以解耦**  
   检索只需要“找到相关片段”，不一定需要完整深层推理。浅层表示已经包含强语义匹配信号。

2. **浅层索引可作为历史记忆**  
   全历史保留浅层 KV，而不是全深度 KV，显著降低存储。由于保留了 $H_t^0$，一旦选中，可以重新进入全模型生成一致表示。

3. **门控与多样性选择能控制证据质量**  
   query-logit gate 避免对当前场景问题盲目检索历史；token voting 保留细粒度相关词元；max-min diversity 避免证据冗余；时间邻居扩展补充局部上下文。

---

# 5. 实验设置

## 5.1. 数据集

### 5.1.1. OVO-Bench

论文使用 OVO-Bench 评估流式视频理解。OVO-Bench 的特点是把实时视觉感知（Real-Time Visual Perception）与后向追踪（Backward Tracing）分开，因此很适合检验一个方法是否同时具备：

* 当前场景理解；
* 历史证据回溯；
* 按需检索历史的能力。

  表 1 中出现的子任务包括：

* OCR：文字识别相关任务。
* ACR：动作/场景相关理解任务。
* ATR：时间相关理解任务。
* STU：空间理解任务。
* FPD：细粒度感知任务。
* OJR：对象/场景判断任务。
* EPM：事件或过程记忆相关任务。
* ASI：动作序列/事件结构相关任务。
* HLD：长程依赖或早期线索相关任务。

  论文在分析中给出一个 OVO-Bench EPM 的样例问题：

> “Where is the red and white checkered rug?”  
> 真实答案（Ground Truth）：E

该问题用于展示不同检索器选择证据的质量差异。下图（原文 Figure 7）显示：pooled shallow Q-K 会重复选择相似厨房视角；加入 max-min diversity 后覆盖更广但仍受 pooled relevance 锚定；最终 token-vote + max-min diversity 能选择互补证据并答对。

![Figure 7 Qualitative retrieval case study on OVO-Bench EPM. For the question “Where is the red and white checkered rug?” (ground-truth answer: E), each row shows the eight historical units selected by pooled shallow Q-K, pooled shallow Q-K with max-min diversity, and the final token-vote retriever with max-min diversity. Only the final retriever selects complementary evidence that supports the correct answer.](images/10.jpg)
*该图像是图7，展示了OVO-Bench EPM上的定性检索案例研究。图中包含三行，分别对应使用pooled shallow Q-K、pooled shallow Q-K加max-min多样性以及最终的token-vote加max-min多样性检索器选择的八个历史帧。结果显示，仅最终的检索器选出了支持正确答案（E）的互补证据，而前两种方法预测错误（B）。*

### 5.1.2. StreamingBench

论文使用 StreamingBench 的 Real-Time Visual Understanding 子集，作为对更广泛连续视频场景的补充评估。表 2 中出现子任务包括：

* OP：物体感知（Object Perception）
* CR：计数（Counting）
* CS：颜色/形状等属性理解
* ATP：动作理解（Action Perception/Understanding）
* EU：事件理解
* TR：时间理解
* PR：空间/对象关系理解
* SU：场景理解
* ACP：复杂感知/属性组合
* CT：计数或跟踪相关任务

  它用于验证 ShallowStream 的方法是否不只对 OVO-Bench 的特定回溯任务有效，也能迁移到更广流式理解任务。

### 5.1.3. LVBench

LVBench 主要用于观察实验，尤其是图 2 的层级检索能力与流式预填充成本。它包含极端长视频，便于观察历史增长时浅层检索是否仍然足够。

---

## 5.2. 评估指标

论文没有逐一给出所有指标的数学定义，但根据实验协议可补足如下标准定义。

### 5.2.1. 准确率与子集平均

#### 概念定义

准确率（accuracy）衡量模型预测答案与真实标注（Ground Truth）一致的比例。对于选择题或短答案任务，预测正确得 1，错误得 0。子集平均用于把多个任务类别的准确率汇总成一个总性能分数。

#### 数学公式

单任务准确率：

$$
Acc = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\hat{y}_i = y_i]
$$

其中 $N$ 是样本数量，$\hat{y}_i$ 是模型预测，$y_i$ 是真实答案，$\mathbf{1}[\cdot]$ 是指示函数。

若一个子集包含 $C$ 个任务类别，且每个类别平均准确率为 $Acc_c$，则常见宏观平均为：

$$
Avg = \frac{1}{C}\sum_{c=1}^{C}Acc_c
$$

论文表 1 的 Real-Time Visual Perception Avg 和 Backward Tracing Avg 分别是对应类别的平均；Overall Avg 可理解为两个区域平均的平均。例如 ShallowStream (Qwen3-VL)：

$\frac{80.9 + 58.1}{2}=69.5$

#### 符号解释

* $N$：测试样本数。
* $\hat{y}_i$：第 $i$ 个样本的模型预测。
* $y_i$：第 $i$ 个样本的真实答案。
* $C$：任务类别数。
* $Acc_c$：第 $c$ 个类别上的准确率。

### 5.2.2. 延迟与实时性

#### 概念定义

延迟（latency）衡量完成计算所需墙钟时间。论文重点比较：

* 每帧预填充延迟（per-frame prefill latency）：持续流处理中平均处理一帧所需时间。
* 10 秒端到端延迟（10-second end-to-end latency）：按每 10 秒一个查询的负载模式估算总体响应成本。
* 查询计算时间（query computation）：问题到来后完成门控、检索、全深度预填充和生成所需时间。
* 实时边界：若查询间隔为 $x$ 秒，系统总计算需求小于 $x$ 秒则可实时。

#### 数学公式

每帧预填充延迟：

$$
t_{\mathrm{frame}} = \frac{T_{\mathrm{stream\_prefill}}}{N_{\mathrm{frames}}}
$$

其中：

* $T_{\mathrm{stream\_prefill}}$：某段流式预填充总时间。
* $N_{\mathrm{frames}}$：该段内帧数。

  查询延迟：

$$
T_{\mathrm{query}} = T_{\mathrm{gate}} + T_{\mathrm{select}} + T_{\mathrm{transfer}} + T_{\mathrm{full\_prefill}} + T_{\mathrm{decode}}
$$

其中：

* $T_{\mathrm{gate}}$：query-logit gate 时间。
* $T_{\mathrm{select}}$：浅层证据选择时间。
* $T_{\mathrm{transfer}}$：从主机内存到设备内存传输选中状态的时间。
* $T_{\mathrm{full\_prefill}}$：对选中证据执行全深度预填充的时间。
* $T_{\mathrm{decode}}$：生成答案 token 的时间。

  对于 1 FPS、每 $x$ 秒一个查询的实时需求，论文 Figure 4 右侧可近似写为：

$$
D(x)=T_{\mathrm{query}} + x \cdot r \cdot t_{\mathrm{frame}}
$$

其中 $r=1$ 帧/秒。若 $D(x) \leq x$，则平均计算需求低于查询间隔。

10 秒端到端延迟对应 $x=10$：

$$
D(10)=T_{\mathrm{query}} + 10 \cdot t_{\mathrm{frame}}
$$

#### 符号解释

* $t_{\mathrm{frame}}$：单帧预填充时间。
* $T_{\mathrm{query}}$：单次查询总延迟。
* `D(x)`：查询间隔为 $x$ 秒时所需总计算时间。
* $r$：帧采样率，论文为 1 FPS。
* $x$：查询间隔，例如 10 秒。

### 5.2.3. 内存

#### 概念定义

论文报告 GPU 峰值内存分配（peak GPU memory），用于衡量不同方法在长视频流中是否会导致显存增长不可控。它反映的是加速器上实际分配内存的最大值，而不是 CPU-GPU 合计容量。

#### 数学公式

峰值 GPU 内存：

$$
\mathrm{PeakGPU} = \max_{t \in [0,T]} M_{\mathrm{GPU}}(t)
$$

其中：

* $M_{\mathrm{GPU}}(t)$：时刻 $t$ 的 GPU 已分配内存。
* `[0,T]`：从流开始到查询结束的观测区间。

### 5.2.4. 门控指标

#### 概念定义

门控（gate）用于判断是否检索历史。论文在 benchmark-independent calibration set 上报告 precision、recall 和 one-sided 95% Wilson lower bound on retrieval precision。

* 精确率（precision）：门控预测“需要检索”的样本中，真实需要检索的比例。
* 召回率（recall）：真实需要检索的样本中，门控成功识别的比例。
* Wilson lower bound：用于估计 precision 下界的统计置信区间，避免样本量较小时直接点估计不可靠。

#### 数学公式

令：

* TP：真实需要检索且门控预测需要检索；
* FP：真实不需要检索但门控预测需要检索；
* FN：真实需要检索但门控预测不需要检索。

  Precision：

$$
\mathrm{Precision}=\frac{TP}{TP+FP}
$$

Recall：

$$
\mathrm{Recall}=\frac{TP}{TP+FN}
$$

单侧 Wilson 下界常用形式为：

$$
LB = \frac{\hat{p} + \frac{z^2}{2n} - z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
$$

其中：

* $\hat{p}$：样本 precision 估计。
* $n$：用于估计 precision 的样本数，通常为正类候选数量。
* $z$：对应置信水平的正态分位数。95% 单侧对应 $z\approx1.645$；若按 95% 双侧常用 $z\approx1.96$，论文表述为一侧 95% lower bound，但核心思想是给出保守下界。
* `LB`：precision 的下界。

#### 符号解释

* TP、FP、FN：混淆矩阵中的真阳性、假阳性、假阴性。
* $\hat{p}$：precision 点估计。
* `LB`：precision 的统计下界。

  ---

## 5.3. 对比基线

论文选择两类基线：

### 5.3.1. 开源在线 MLLM

* VideoLLM-online-8B：专门面向在线流式视频的 MLLM。
* Flash-VStream-7B：面向长视频流实时理解。
* Dispider-7B：解耦感知、决策与反应，支持主动实时交互。
* TimeChat-Online-7B：在线视频理解，强调视觉词元冗余削减。
* StreamForest-7B：持久事件记忆。
* Streamo-7B：流式视频指令微调。

  这些方法提供流式专用模型参照。

### 5.3.2. 离线转在线训练无关方法

* ReKV：在上下文视频 KV cache 中检索历史。
* StreamKV：基于片段的 KV cache 检索与压缩。
* LiveVLM：流式 KV cache 与检索。
* HERMES：把 KV cache 组织为层级记忆。
* CausalMem：动态固定预算记忆库。
* SimpleStream：强近期窗口基线。
* OASIS：按需层级事件记忆。
* WeaveTime：从早期帧编织记忆。
* V-Rex：动态 KV cache 检索加速。
* StreamMem、InfiniPot-V：压缩 KV 并直接复用。

  这些方法覆盖近期上下文、KV 保留与检索、记忆压缩、固定预算记忆、条件检索等多种机制。

论文还报告原始 LLaVA-OneVision-7B 与 Qwen3-VL-8B 作为 backbone 基线，便于看性能增益来自模型家族还是方法设计。

---

## 5.4. 实现细节与配置

论文使用两个 backbone：

* Qwen3-VL-8B-Instruct
* LLaVA-OneVision-7B

  实现基于 PyTorch、Hugging Face Transformers 和 FlashAttention-2。两个 backbone 均在 OVO-Bench 和 StreamingBench 上以 1 FPS 采样。Gate 和检索设置冻结用于评测。浅层 KV 与输入级视觉状态保存在主机内存。LC-off 保留所有详细单元；LC-on 将详细窗口外单元替换为固定大小簇 KV 与每簇一个输入代表。查询延迟从问题进入测量到生成完成，包括主机到设备传输和上下文组装。

以下是原文 Table 3 的结果：

| Setting | Qwen3-VL-8B | LLaVA-OneVision-7B |
|---|---:|---:|
| Pruning boundary P | 5 | 4 |
| Sampling rate, OVO / StreamingBench | 1 / 1 FPS | 1 / 1 FPS |
| Video unit | 2 frames | 1 frame |
| Stream prefill window | 64 units, 128 frames | 128 units, 128 frames |
| Gate prompt | ten shot | ten shot |
| Gate calibration set | 200 shared query-only examples | 200 shared query-only examples |
| Gate threshold $\tau_g$ | 11.0 | 0.875 |
| Query representation | last prompt token | last prompt token |
| Visual candidates per shallow layer | 64 tokens | 64 tokens |
| Vote-ranked candidate pool | 32 historical units | 32 historical units |
| Selected historical evidence | 8 units with max-min diversity | 8 units with max-min diversity |
| Temporal expansion | one preceding unit per selected unit | one preceding unit per selected unit |
| Recent context, retrieval / recent-only | 6 / 2 units | 6 / 2 units |
| Maximum new tokens | 16 | 16 |

---

# 6. 实验结果与分析

## 6.1. 核心结果分析

### 6.1.1. 总体性能与效率定位

论文主结果围绕两个问题：

1. ShallowStream 是否能保持或超过最强流式方法性能？
2. 它是否真的大幅降低流式持续计算成本？

   Figure 1 显示，ShallowStream 在归一化延迟上显著最低，同时 OVO-Bench 平均性能较高。具体而言，左图比较 per-frame prefill 与 10s end-to-end latency，右图比较完整 OVO-Bench average performance。

   ![Figure 1 Continuous-stream efficiency. Per-frame prefill and end-to-end latency with one query every 10s. Latency are normalized to ShallowStream. Performance is the full OVO-Bench average.](images/1.jpg)
   *该图像是Figure 1柱状图，展示了连续流效率对比。左图显示归一化延迟，ShallowStream在每帧Prefill和10秒端到端延迟上均最低（基准为1）。右图显示OVO整体平均性能，ShallowStream达到69.5，优于HERMES（57.2）和OASIS（67.7）。*

在 OVO-Bench 上，Qwen3-VL 版本的 ShallowStream 达到 69.5 平均分，高于 OASIS 的 67.7、SimpleStream 的 66.4 和 HERMES 的 57.2。LLaVA-OneVision 版本达到 62.2，高于 SimpleStream 的 60.3 和 HERMES 的 58.1。

在 StreamingBench Real-Time Visual Understanding 子集上，Qwen3-VL 版本的 ShallowStream 达到 78.2，高于 HERMES 的 76.6 和 SimpleStream 的 76.5。LLaVA-OneVision 版本达到 75.5/75.6，也高于多数离线转在线基线。

这表明 ShallowStream 不是单纯牺牲性能换速度，而是在两个 backbone 上同时取得较强准确率与显著效率优势。

以下是原文 Table 1 的结果。表中标注 $\ddagger$ 的方法为论文受控重跑结果，$\dagger$ 表示启用 long-cluster compression，`-` 表示未报告。

<table>
<thead>
<tr>
<th rowspan="2">Model / Method</th>
<th rowspan="2">#Frames</th>
<th colspan="7">Real-Time Visual Perception</th>
<th colspan="4">Backward Tracing</th>
<th rowspan="2">Avg.</th>
</tr>
<tr>
<th>OCR</th>
<th>ACR</th>
<th>ATR</th>
<th>STU</th>
<th>FPD</th>
<th>OJR</th>
<th>Avg.</th>
<th>EPM</th>
<th>ASI</th>
<th>HLD</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="14">Open-source Online MLLMs</td>
</tr>
<tr>
<td>VideoLLM-online-8B [4]</td>
<td>2 fps</td>
<td>8.1</td>
<td>23.9</td>
<td>12.1</td>
<td>14.0</td>
<td>45.5</td>
<td>21.2</td>
<td>20.8</td>
<td>22.2</td>
<td>18.8</td>
<td>12.2</td>
<td>17.7</td>
<td>19.3</td>
</tr>
<tr>
<td>Flash-VStream-7B [52]</td>
<td>1 fps</td>
<td>25.5</td>
<td>32.1</td>
<td>29.3</td>
<td>33.7</td>
<td>29.7</td>
<td>28.8</td>
<td>29.9</td>
<td>36.4</td>
<td>33.8</td>
<td>5.9</td>
<td>25.4</td>
<td>27.6</td>
</tr>
<tr>
<td>Dispider-7B [29]</td>
<td>1 fps</td>
<td>57.7</td>
<td>49.5</td>
<td>62.1</td>
<td>44.9</td>
<td>61.4</td>
<td>51.6</td>
<td>54.6</td>
<td>48.5</td>
<td>55.4</td>
<td>4.3</td>
<td>36.1</td>
<td>45.3</td>
</tr>
<tr>
<td>TimeChat-Online-7B [49]</td>
<td>1 fps</td>
<td>75.2</td>
<td>46.8</td>
<td>70.7</td>
<td>47.8</td>
<td>69.3</td>
<td>61.4</td>
<td>61.9</td>
<td>55.9</td>
<td>59.5</td>
<td>9.7</td>
<td>41.7</td>
<td>51.8</td>
</tr>
<tr>
<td>StreamForest-7B [51]</td>
<td>1 fps</td>
<td>68.5</td>
<td>53.2</td>
<td>71.6</td>
<td>47.8</td>
<td>65.4</td>
<td>60.9</td>
<td>61.2</td>
<td>58.9</td>
<td>64.9</td>
<td>32.3</td>
<td>52.0</td>
<td>56.6</td>
</tr>
<tr>
<td>Streamo-7B [41]</td>
<td>1 fps</td>
<td>79.2</td>
<td>57.8</td>
<td>75.0</td>
<td>49.4</td>
<td>64.4</td>
<td>70.1</td>
<td>66.0</td>
<td>54.6</td>
<td>52.0</td>
<td>31.7</td>
<td>46.1</td>
<td>56.1</td>
</tr>
<tr>
<td colspan="14">Offline-to-Online Methods</td>
</tr>
<tr>
<td>LLaVA-OneVision-7B [20]</td>
<td>32</td>
<td>66.4</td>
<td>53.2</td>
<td>71.6</td>
<td>51.1</td>
<td>72.3</td>
<td>59.2</td>
<td>62.3</td>
<td>53.9</td>
<td>52.7</td>
<td>18.8</td>
<td>41.8</td>
<td>52.1</td>
</tr>
<tr>
<td>+ ReKV [10]</td>
<td>0.5 fps</td>
<td>52.4</td>
<td>54.1</td>
<td>69.8</td>
<td>43.3</td>
<td>67.3</td>
<td>57.1</td>
<td>57.3</td>
<td>57.6</td>
<td>56.1</td>
<td>18.8</td>
<td>44.2</td>
<td>50.8</td>
</tr>
<tr>
<td>+ HERMES‡ [53]</td>
<td>0.5 fps</td>
<td>71.1</td>
<td>61.5</td>
<td>74.1</td>
<td>52.3</td>
<td>72.3</td>
<td>66.3</td>
<td>66.3</td>
<td>62.0</td>
<td>60.8</td>
<td>26.9</td>
<td>49.9</td>
<td>58.1</td>
</tr>
<tr>
<td>+ WeaveTime [54]</td>
<td>1 fps</td>
<td>72.5</td>
<td>69.7</td>
<td>74.1</td>
<td>53.4</td>
<td>75.2</td>
<td>67.9</td>
<td>68.8</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>+ CausalMem [32]</td>
<td>0.5 fps</td>
<td>71.8</td>
<td>61.5</td>
<td>76.7</td>
<td>48.9</td>
<td>76.2</td>
<td>66.8</td>
<td>65.7</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>+ SimpleStream‡ [31]</td>
<td>4</td>
<td>77.2</td>
<td>71.6</td>
<td>75.9</td>
<td>52.3</td>
<td>77.2</td>
<td>71.7</td>
<td>71.0</td>
<td>53.2</td>
<td>52.0</td>
<td>43.6</td>
<td>49.6</td>
<td>60.3</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)</td>
<td>1 fps</td>
<td>87.3</td>
<td>73.4</td>
<td>77.6</td>
<td>62.9</td>
<td>74.3</td>
<td>77.2</td>
<td>75.4</td>
<td>50.2</td>
<td>50.7</td>
<td>46.2</td>
<td>49.0</td>
<td>62.2</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)†</td>
<td>1 fps</td>
<td>87.3</td>
<td>73.4</td>
<td>77.6</td>
<td>63.5</td>
<td>74.3</td>
<td>77.2</td>
<td>75.5</td>
<td>50.5</td>
<td>50.7</td>
<td>46.2</td>
<td>49.1</td>
<td>62.3</td>
</tr>
<tr>
<td>Qwen3-VL-8B [2]</td>
<td>64</td>
<td>76.5</td>
<td>58.7</td>
<td>75.0</td>
<td>59.0</td>
<td>68.3</td>
<td>59.2</td>
<td>66.1</td>
<td>53.2</td>
<td>66.9</td>
<td>9.7</td>
<td>43.3</td>
<td>54.7</td>
</tr>
<tr>
<td>+ HERMES‡ [53]</td>
<td>2 fps</td>
<td>85.2</td>
<td>64.2</td>
<td>73.3</td>
<td>55.6</td>
<td>70.3</td>
<td>65.8</td>
<td>69.1</td>
<td>50.5</td>
<td>65.5</td>
<td>19.9</td>
<td>45.3</td>
<td>57.2</td>
</tr>
<tr>
<td>+ OASIS [23]</td>
<td>-</td>
<td>92.0</td>
<td>80.7</td>
<td>81.0</td>
<td>67.4</td>
<td>67.3</td>
<td>79.9</td>
<td>78.1</td>
<td>62.0</td>
<td>60.1</td>
<td>47.3</td>
<td>57.2</td>
<td>67.7</td>
</tr>
<tr>
<td>+ SimpleStream‡ [31]</td>
<td>4</td>
<td>92.0</td>
<td>81.7</td>
<td>81.9</td>
<td>69.7</td>
<td>75.3</td>
<td>81.0</td>
<td>80.2</td>
<td>53.2</td>
<td>60.1</td>
<td>44.1</td>
<td>52.5</td>
<td>66.4</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)</td>
<td>1 fps</td>
<td>92.0</td>
<td>83.5</td>
<td>82.8</td>
<td>71.9</td>
<td>75.3</td>
<td>79.9</td>
<td>80.9</td>
<td>52.5</td>
<td>72.3</td>
<td>49.5</td>
<td>58.1</td>
<td>69.5</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)†</td>
<td>1 fps</td>
<td>92.0</td>
<td>83.5</td>
<td>82.8</td>
<td>71.9</td>
<td>76.2</td>
<td>79.9</td>
<td>81.0</td>
<td>51.2</td>
<td>71.0</td>
<td>50.0</td>
<td>57.4</td>
<td>69.2</td>
</tr>
</tbody>
</table>

以下是原文 Table 2 的结果。该表展示 StreamingBench Real-Time Visual Understanding 子集。

<table>
<thead>
<tr>
<th rowspan="2">Model / Method</th>
<th rowspan="2">#Frames</th>
<th colspan="10">Real-Time Visual Understanding</th>
<th rowspan="2">Avg.</th>
</tr>
<tr>
<th>OP</th>
<th>CR</th>
<th>CS</th>
<th>ATP</th>
<th>EU</th>
<th>TR</th>
<th>PR</th>
<th>SU</th>
<th>ACP</th>
<th>CT</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="13">Open-source Online MLLMs</td>
</tr>
<tr>
<td>Flash-VStream-7B [52]</td>
<td>-</td>
<td>25.9</td>
<td>43.6</td>
<td>24.9</td>
<td>23.9</td>
<td>27.3</td>
<td>13.1</td>
<td>18.5</td>
<td>25.2</td>
<td>23.9</td>
<td>48.7</td>
<td>23.2</td>
</tr>
<tr>
<td>VideoLLM-online-8B [4]</td>
<td>2 fps</td>
<td>39.1</td>
<td>40.1</td>
<td>34.5</td>
<td>31.1</td>
<td>46.0</td>
<td>32.4</td>
<td>31.5</td>
<td>34.2</td>
<td>42.5</td>
<td>27.9</td>
<td>36.0</td>
</tr>
<tr>
<td>Dispider-7B [29]</td>
<td>1 fps</td>
<td>74.9</td>
<td>75.5</td>
<td>74.1</td>
<td>73.1</td>
<td>74.4</td>
<td>59.9</td>
<td>76.1</td>
<td>62.9</td>
<td>62.2</td>
<td>45.8</td>
<td>67.6</td>
</tr>
<tr>
<td>TimeChat-Online-7B [49]</td>
<td>1 fps</td>
<td>80.2</td>
<td>82.0</td>
<td>79.5</td>
<td>83.3</td>
<td>76.1</td>
<td>78.5</td>
<td>78.7</td>
<td>64.6</td>
<td>69.6</td>
<td>58.0</td>
<td>75.4</td>
</tr>
<tr>
<td>StreamForest-7B [51]</td>
<td>1 fps</td>
<td>83.1</td>
<td>82.8</td>
<td>82.7</td>
<td>84.3</td>
<td>77.5</td>
<td>78.2</td>
<td>76.9</td>
<td>69.1</td>
<td>75.6</td>
<td>54.4</td>
<td>77.3</td>
</tr>
<tr>
<td colspan="13">Offline-to-Online Methods</td>
</tr>
<tr>
<td>LLaVA-OneVision-7B [20]</td>
<td>32</td>
<td>77.7</td>
<td>76.6</td>
<td>77.6</td>
<td>81.9</td>
<td>71.7</td>
<td>71.7</td>
<td>66.7</td>
<td>65.5</td>
<td>65.7</td>
<td>44.0</td>
<td>71.0</td>
</tr>
<tr>
<td>+ ReKV [10, 53]</td>
<td>0.5 fps</td>
<td>74.4</td>
<td>78.9</td>
<td>78.6</td>
<td>77.1</td>
<td>68.3</td>
<td>67.9</td>
<td>67.6</td>
<td>62.6</td>
<td>64.3</td>
<td>44.6</td>
<td>69.2</td>
</tr>
<tr>
<td>+ HERMES‡ [53]</td>
<td>0.5 fps</td>
<td>78.2</td>
<td>79.7</td>
<td>86.8</td>
<td>81.5</td>
<td>69.2</td>
<td>73.2</td>
<td>75.0</td>
<td>64.2</td>
<td>68.6</td>
<td>45.6</td>
<td>73.2</td>
</tr>
<tr>
<td>+ StreamKV [8]</td>
<td>1 fps</td>
<td>74.7</td>
<td>78.1</td>
<td>87.7</td>
<td>79.4</td>
<td>70.8</td>
<td>67.6</td>
<td>70.4</td>
<td>64.6</td>
<td>64.0</td>
<td>45.1</td>
<td>71.0</td>
</tr>
<tr>
<td>+ WeaveTime [54]</td>
<td>1 fps</td>
<td>71.5</td>
<td>81.3</td>
<td>86.8</td>
<td>78.6</td>
<td>75.2</td>
<td>73.2</td>
<td>72.2</td>
<td>69.1</td>
<td>68.8</td>
<td>44.7</td>
<td>72.1</td>
</tr>
<tr>
<td>+ SimpleStream‡ [31]</td>
<td>4</td>
<td>80.4</td>
<td>71.9</td>
<td>85.2</td>
<td>85.5</td>
<td>76.1</td>
<td>73.8</td>
<td>69.4</td>
<td>65.5</td>
<td>71.1</td>
<td>37.3</td>
<td>73.5</td>
</tr>
<tr>
<td>+ LiveVLM [27]</td>
<td>0.5 fps</td>
<td>79.8</td>
<td>79.7</td>
<td>84.9</td>
<td>80.7</td>
<td>67.1</td>
<td>70.1</td>
<td>74.1</td>
<td>66.3</td>
<td>68.0</td>
<td>42.5</td>
<td>71.3</td>
</tr>
<tr>
<td>+ CausalMem [32]</td>
<td>0.5 fps</td>
<td>82.6</td>
<td>79.7</td>
<td>83.2</td>
<td>83.2</td>
<td>69.6</td>
<td>78.4</td>
<td>75.0</td>
<td>67.3</td>
<td>70.9</td>
<td>39.4</td>
<td>74.3</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)</td>
<td>1 fps</td>
<td>82.8</td>
<td>67.2</td>
<td>83.9</td>
<td>90.8</td>
<td>71.7</td>
<td>81.9</td>
<td>64.8</td>
<td>70.7</td>
<td>74.8</td>
<td>35.2</td>
<td>75.5</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)†</td>
<td>1 fps</td>
<td>82.8</td>
<td>67.2</td>
<td>83.9</td>
<td>90.8</td>
<td>72.3</td>
<td>81.9</td>
<td>64.8</td>
<td>70.7</td>
<td>74.8</td>
<td>35.2</td>
<td>75.6</td>
</tr>
<tr>
<td>Qwen3-VL-8B [2]</td>
<td>64</td>
<td>80.4</td>
<td>75.0</td>
<td>83.0</td>
<td>83.5</td>
<td>74.2</td>
<td>84.4</td>
<td>77.8</td>
<td>63.8</td>
<td>69.7</td>
<td>57.0</td>
<td>75.9</td>
</tr>
<tr>
<td>+ SimpleStream‡ [31]</td>
<td>4</td>
<td>79.3</td>
<td>72.7</td>
<td>89.9</td>
<td>84.8</td>
<td>73.6</td>
<td>79.1</td>
<td>83.3</td>
<td>71.1</td>
<td>76.8</td>
<td>39.4</td>
<td>76.5</td>
</tr>
<tr>
<td>+ HERMES‡ [53]</td>
<td>2 fps</td>
<td>79.0</td>
<td>77.3</td>
<td>81.4</td>
<td>84.2</td>
<td>73.6</td>
<td>77.9</td>
<td>87.0</td>
<td>70.7</td>
<td>72.5</td>
<td>61.1</td>
<td>76.6</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)</td>
<td>1 fps</td>
<td>79.3</td>
<td>71.9</td>
<td>89.9</td>
<td>85.8</td>
<td>77.4</td>
<td>79.1</td>
<td>88.9</td>
<td>71.5</td>
<td>77.3</td>
<td>52.9</td>
<td>78.2</td>
</tr>
<tr>
<td>+ ShallowStream (Ours)†</td>
<td>1 fps</td>
<td>79.3</td>
<td>71.9</td>
<td>90.2</td>
<td>85.5</td>
<td>77.4</td>
<td>79.1</td>
<td>88.9</td>
<td>71.5</td>
<td>77.3</td>
<td>49.7</td>
<td>78.0</td>
</tr>
</tbody>
</table>

## 6.2. 效率、延迟与内存分析

### 6.2.1. 持续流处理成本

论文效率测量使用单张 NVIDIA RTX 5090，模型为 Qwen3-VL-8B，在五条长 OVO-Bench Backward 视频上以 1 FPS 采样。所有方法的时间测量从视频帧解码之后开始，生成固定为 16 个可见答案 token。ShallowStream 的浅层归档保存在主机内存中；报告的时间包括归档更新、选中状态传输、上下文组装与生成。

Figure 1 与正文共同显示：ShallowStream 相比全深度预填充方法显著降低 per-frame prefill 与 10s end-to-end latency。正文称最高降低 52.1 倍与 11.9 倍。该收益来自 Eq. (1) 中把每单元计算从 $L$ 层降到 $P$ 层。对 Qwen3-VL 来说，$P=5$，而总层数 $L=28$，理论深度比例约为 18%；实际延迟降低还受硬件、KV cache、传输和注意力实现影响。

### 6.2.2. 内存缩放

论文 Figure 4 左侧比较启用与禁用 long-cluster compression 的内存表现。LC-off 保留完整 layer 0–4 浅层 KV 历史；LC-on 在 64–1024 帧范围内使峰值 GPU 内存几乎保持约 18 GiB，而未压缩变体增长到约 21.76 GiB。HERMES 与 OASIS 在长前缀下需要更多 GPU 内存。

这说明 ShallowStream 的浅层索引虽然保留全历史，但可选压缩可以稳定内存增长。其关键不是完全放弃历史，而是把历史从“详细全深度 KV”变成“浅层 KV + 固定簇代表”。

Figure 4 右侧展示不同查询间隔下的计算需求。对查询间隔 $x$，曲线组合了五条长视频的平均查询计算和按 1 FPS 累积 $x$ 秒的流式预填充。虚线 $y=x$ 为实时边界。在 80 秒间隔时，ShallowStream 两种匹配变体约需 2.6 秒计算，而 HERMES 为 6.2 秒，OASIS 为 50.4 秒。这表明 ShallowStream 有更大实时余量。

下图（原文 Figure 4 左侧）展示连续流内存需求：

![](images/5.jpg)

下图（原文 Figure 4 右侧）展示查询间隔与计算需求：

![Figure 4 Continuous-stream memory and compute demand. Left: Peak GPU memory over lengths from 64 to 1,024 frames, averaged over five videos. Both variants use the final calibrated Gate and token-vote retriever. Right: For a query interval x, each curve combines mean query computation over the same five long-video cases with stream-time prefill accumulated over x seconds at 1 FPS. The dashed y = x boundary separates configurations that finish within the query interval (below) from those whose compute exceeds it (above).](images/6.jpg)
*该图像是图4的右侧部分，展示了连续流内存和计算需求。横轴为查询间隔x（秒），纵轴为计算/查询周期（秒，对数刻度）。图中包含ShallowStream（LC on/off）、HERMES和OASIS的计算曲线，以及一条表示实时处理的虚线边界y=x。*

以下是原文 Table 4 的结果：

<table>
<thead>
<tr>
<th>Measurement</th>
<th>Setting or component</th>
<th>Cost</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">Stream-time prefill</td>
<td>P=1</td>
<td>9.47 ms/frame</td>
</tr>
<tr>
<td>P=5</td>
<td>10.72 ms/frame</td>
</tr>
<tr>
<td>P=19</td>
<td>15.53 ms/frame</td>
</tr>
<tr>
<td rowspan="3">Query-time computation</td>
<td>Full query</td>
<td>1.759 s/query</td>
</tr>
<tr>
<td>Gate</td>
<td>92.7 ms/query</td>
</tr>
<tr>
<td>Evidence selection</td>
<td>106.0 ms/query</td>
</tr>
</tbody>
</table>

从 Table 4 可看出：

* $P=1$ 时预填充最快，约 9.47 ms/frame，但论文后续 Figure 8 显示 $P=5$ 在准确率上更强。
* $P=5$ 时约 10.72 ms/frame，比 $P=19$ 的 15.53 ms/frame 少约 31.0%。
* 查询总延迟约 1.759 s，其中 Gate 约 92.7 ms，证据选择约 106.0 ms，占比很小。说明主要查询成本来自选中证据上的全深度预填充与生成，而路由和检索本身很轻量。

  ---

## 6.3. 消融实验与参数分析

### 6.3.1. 门控路由是否有效

论文 Figure 5 分析 calibrated Gate 的质量-成本前沿。左侧比较不同受控路由策略下总体质量与检索率的关系，右侧展示最终 Gate 按 benchmark section 的检索分配。

![该图像是标题为“Quality-cost frontier”的散点图。横轴表示检索率（Retrieval rate, %），纵轴表示总体得分（Overall score, %）。图中展示了不同方法的性能分布，包括Zero-shot、Recent、Ten-shot、Retrieve以及最终的Final方法，其中Final方法在得分和检索率之间取得了较好的平衡。](images/7.jpg)
*该图像是标题为“Quality-cost frontier”的散点图。横轴表示检索率（Retrieval rate, %），纵轴表示总体得分（Overall score, %）。图中展示了不同方法的性能分布，包括Zero-shot、Recent、Ten-shot、Retrieve以及最终的Final方法，其中Final方法在得分和检索率之间取得了较好的平衡。*

![Figure 5 Gate ablation on OVO-Bench. Left: overall quality versus retrieval rate under controlled routing alternatives with fixed branch outputs. Right: the final Gate's retrieval allocation by benchmark section.](images/8.jpg)
*该图像是柱状图，展示了Figure 5中Final Gate的检索率分配情况。横轴包含Back.和Real-Time两个类别，纵轴为检索率（%）。其中Back.类别的检索率为48.7%，Real-Time类别的检索率为4.9%。*

结果显示：

* 始终只使用近期上下文会漏掉需要历史证据的问题；
* 盲目检索会把无关历史噪声引入上下文，损害当前场景理解；
* 校准 Gate 主要在 Backward Tracing 上触发历史检索，在 Real-Time Visual Perception 上保持较低检索率。

  原文说明 Gate 在 Backward 和 Real-Time 上的检索率差异明显：Backward 约 48.7%，Real-Time 约 4.9%。这说明它不是无条件检索，而是按历史需求路由。

不过，从 Table 5 可见 LLaVA-OneVision 的 Gate recall 只有 44.00%，而 Qwen3-VL recall 为 97.00%。这意味着 LLaVA backbone 的 gate 在 calibration set 上较保守，可能漏掉一部分需要检索的问题。论文仍报告了较强总体性能，但这一路由召回差异值得深入分析。

### 6.3.2. 检索器与多样性选择

Figure 6 比较不同 ranker 与 diversity 设置。Ranker 包括：

* Pooled Q-K：把每个单元或查询聚合为向量做相似度；
* SigLIP：独立视觉-语言编码器；
* Token vote：本文最终方法。

  在禁用 diversity 和 temporal expansion 时，token vote 优于 pooled shallow Q-K 和 SigLIP。固定 token vote 与 preceding-unit expansion 后，max-min diversity 进一步提升性能。

  ![Figure 6 Retriever ablation on OVO-Bench queries selected by the calibrated Gate. Rankers are compared with diversity and temporal expansion disabled; diversity is compared with preceding-unit expansion.](images/9.jpg)
  *该图像是Figure 6，展示了在 calibrated Gate 选择的 OVO-Bench 查询上的 Retriever 消融实验柱状图。图表分为 Ranker 和 Diversity 两部分，比较了 Pooled Q-K、SigLIP、Token vote 等指标，以及无多样性（59.77%）与最终方法（61.21%）的激活准确率（%）。*

Figure 7 进一步给出定性案例：对于“Where is the red and white checkered rug?”，pooled shallow Q-K 重复选择相似厨房视角，预测 B；max-min diversity 扩大时间覆盖但仍受 pooled relevance 锚定，答案仍错；最终 token-vote + max-min diversity 选择互补视角，正确回答 E。

![Figure 7 Qualitative retrieval case study on OVO-Bench EPM. For the question “Where is the red and white checkered rug?” (ground-truth answer: E), each row shows the eight historical units selected by pooled shallow Q-K, pooled shallow Q-K with max-min diversity, and the final token-vote retriever with max-min diversity. Only the final retriever selects complementary evidence that supports the correct answer.](images/10.jpg)
*该图像是图7，展示了OVO-Bench EPM上的定性检索案例研究。图中包含三行，分别对应使用pooled shallow Q-K、pooled shallow Q-K加max-min多样性以及最终的token-vote加max-min多样性检索器选择的八个历史帧。结果显示，仅最终的检索器选出了支持正确答案（E）的互补证据，而前两种方法预测错误（B）。*

这说明两个组件分工明确：

* token voting 负责识别查询相关细粒度证据；
* max-min selection 负责避免证据冗余；
* temporal expansion 负责补充局部时序上下文。

### 6.3.3. 剪枝边界敏感性

Figure 8 在 OVO-Bench Backward 上变化剪枝边界 $P$，固定路由、证据选择和 recent-only 输出。结果显示：

* $P=5$ 已在 EPM、HLD 和 Backward Avg 上达到最强；
* Backward Avg 达到约 58.27；
* 将边界增加到 $P=19$ 不再提供准确率收益。

  ![Figure 8 Sensitivity to the pruning boundary P on OVO-Bench Backward under the final calibrated Gate and token-vote retriever. Routing and evidence selection are held fixed across depths.](images/11.jpg)
  *该图像是图8，展示了在OVO-Bench Backward数据集上，准确率(%)随剪枝边界P变化的敏感性分析。图中包含EPM、ASI、HLD及Backward Avg.四条曲线，横轴为剪枝边界P，纵轴为准确率百分比。*

Table 4 也佐证 $P=5$ 的成本-性能平衡：比 $P=19$ 少 31% 预填充成本，却保持最强准确率。附录说明 $P=5$ 是根据 LVBench 预先选择，不是对 OVO 测试集调参，因此方法设置相对严谨。

### 6.3.4. 查询时间随历史长度缩放

Figure 9 在 16 倍历史长度范围内评估查询时间，包括 LC-off 全历史浅层保留和 LC-on 匹配最终设置。测量包含主机归档传输与上下文组装。结果显示总查询延迟几乎不随历史增长变化；证据选择成本在 LC-on 下也基本保持恒定；Gate 与解码延迟接近不变。

![该图像是折线图，展示了不同配置下的延迟分析。图(a)显示了查询响应延迟（Total和TTFT）；图(b)展示了选择控制中的检索和门控延迟；图(c)展示了解码延迟。横轴数值从64到1,024，纵轴为延迟（ms），对比了LC-off和LC-on两种状态。](images/12.jpg)
*该图像是折线图，展示了不同配置下的延迟分析。图(a)显示了查询响应延迟（Total和TTFT）；图(b)展示了选择控制中的检索和门控延迟；图(c)展示了解码延迟。横轴数值从64到1,024，纵轴为延迟（ms），对比了LC-off和LC-on两种状态。*

这支撑论文一个重要主张：浅层全历史索引虽然保留所有历史单元，但查询阶段不会因历史无限增长而出现线性爆炸；压缩进一步稳定选择阶段。

### 6.3.5. Gate 校准与 benchmark-independent 设置

论文使用合成生成的标记问题构造 query-only calibration set，不使用 OVO-Bench 或 StreamingBench 问题。对每个 backbone，计算：

$$
s(q)=\ell_{\mathrm{ret}}(q)-\ell_{\mathrm{recent}}(q)
$$

然后选择一个 backbone-specific 阈值，要求 retrieval precision 的 one-sided 95% Wilson lower bound 至少 90%。该阈值在评测前冻结。

以下是原文 Table 5 的结果：

| Backbone | $\tau_g$ | Precision | 95% lower bound | Recall |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 11.0 | 96.04% | 91.47% | 97.00% |
| LLaVA-OneVision-7B | 0.875 | 97.78% | 90.63% | 44.00% |

解释：

* Qwen3-VL 门控 precision 很高且 recall 很高，说明它能较准确地识别需要历史检索的问题。
* LLaVA-OneVision precision 很高，但 recall 只有 44%，说明其门控偏保守，可能不触发许多确实需要检索的问题。
* 论文选择 precision-first 阈值，是为了降低错误检索带来的噪声；但这也可能牺牲部分回溯能力。

  ---

# 7. 总结与思考

## 7.1. 结论总结

ShallowStream 提出了一个针对流式视频理解的重要视角：模型深度本身可以作为效率优化维度。已有方法主要削减视觉词元数量或压缩 KV cache，但 ShallowStream 指出，许多方法仍然让每一帧经过全深度 MLLM 预填充，导致大量成本花在“未来可能根本不会被问到”的帧上。

论文通过实验观察到：浅层表示已经足以支持视频-问题匹配与历史证据检索。因此，ShallowStream 在流式阶段只运行浅层模型，维护全历史浅层索引；在查询阶段使用轻量 query-logit gate 判断是否需要历史，再通过 token voting、max-min diversity selection 和时间扩展选择证据，最后只对选中证据与近期上下文执行全深度预填充与生成。

结果上，ShallowStream 在两个 backbone 上均取得强性能：

* OVO-Bench：Qwen3-VL 69.5，LLaVA-OneVision 62.2；
* StreamingBench：Qwen3-VL 78.2，LLaVA-OneVision 75.5/75.6；
* 每帧预填充延迟最高降低 52.1 倍；
* 10 秒端到端延迟最高降低 11.9 倍；
* long-cluster compression 使峰值 GPU 内存在长流式历史下保持稳定。

  总体而言，论文建立了一个高效、实用、性能与速度兼顾的流式视频理解 operating point。

## 7.2. 局限性与未来工作

论文作者主要强调了效率与性能优势，但从文本中可以识别若干潜在局限。

### 7.2.1. 工作版本与实验范围

正文标注 Work in Progress，说明部分结论可能仍会迭代。实验主要集中在 OVO-Bench、StreamingBench 和 LVBench，且效率测量使用单一 GPU（NVIDIA RTX 5090）和 Qwen3-VL-8B。未来需要在更多硬件、更大模型、真实在线设备场景中验证。

### 7.2.2. Gate 的 backbone 依赖与召回差异

Table 5 显示 LLaVA-OneVision Gate recall 仅 44%，明显低于 Qwen3-VL。这说明 query-logit 路由在不同预训练模型中的可迁移性不一致。precision-first 阈值虽然减少错误检索，但可能漏掉需要回溯的问题。未来可以研究：

* 自适应阈值；
* 多 token 路由；
* 带成本约束的学习型 gate；
* 按任务类别动态调整路由策略。

### 7.2.3. 浅层检索能力并非理论保证

图 2 和图 8 支持浅层足够，但这仍是经验观察。某些问题可能需要复杂跨层推理、对象状态变化或细粒度时间关系，浅层匹配信号未必充分。未来可研究浅层-中层联合索引，或根据查询难度动态选择索引深度。

### 7.2.4. 长程聚类压缩可能损失细节

LC-on 用固定大小簇代表替代旧详细单元，有利于内存稳定，但若簇内包含多个关键但语义不相似事件，可能把证据平均化。论文用近中期详细窗口和簇质心检索缓解这一问题，但极端长流、低频事件、短瞬态目标仍可能困难。

### 7.2.5. 主机到设备传输成本

ShallowStream 将浅层归档放在主机内存，查询时传输选中状态。虽然论文说传输被证据预算 bound，但在真实边缘设备、弱 PCIe/NVLink 带宽场景下，传输可能成为瓶颈。未来可研究更紧凑表示、分层预取、异步 memory manager。

### 7.2.6. 生成一致性假设

浅层 KV 只用于选择，不用于生成；选中单元必须从 $H_t^0$ 重新全深度计算。这保证了生成表示一致性，但也意味着一旦证据预算较大，查询成本会上升。未来可以研究如何安全地部分复用浅层状态以进一步加速。

## 7.3. 个人启发与批判

这篇论文最大的启发是：在流式系统中，“什么时候做深度计算”可能比“如何压缩深度计算结果”更根本。传统方法常把问题看成如何管理 KV cache，而 ShallowStream 把问题看成如何延迟计算、如何只为真正需要的问题证据调用深层模型。这个思想可以迁移到很多实时多模态系统：

* 自动驾驶：只在检测到潜在危险事件时触发完整场景推理；
* 工业监控：浅层索引持续记录，异常查询到来时只检索相关片段；
* 可穿戴助手：平时低功耗轻量记录，用户提问时再检索历史视觉证据；
* 多模态 agent：浅层用于快速路由，深层用于复杂推理。

  从批判角度看，论文结果很强，但有几个地方需要谨慎理解：

1. <strong>“性能相当”</strong>不等于全面最优  
   在 OVO-Bench Backward 上，Qwen3-VL ShallowStream 的 Backward Avg 为 58.1，高于 OASIS 的 57.2，但 EPM 为 52.5，低于 OASIS 的 62.0。LLaVA ShallowStream Backward Avg 为 49.0，略低于 SimpleStream 的 49.6。也就是说，优势来自总体效率-性能平衡，而非每个子任务都最强。

2. **Gate 与检索器的误差可能相互放大**  
   若 gate 漏检，检索器无法补救；若 gate 误检，检索器可能引入无关历史噪声。论文 Figure 5 说明该机制能控制这种风险，但更复杂、多轮、模糊问题下的误差传播仍需评估。

3. **基准协议可能低估真实流式挑战**  
   实验按 1 FPS、固定生成 16 token、特定查询间隔测量。真实场景可能有更高 FPS、更长答案、多轮对话、并发用户、网络抖动和硬件限制。未来需要更接近部署的长程压力测试。

4. **合成 calibration 数据的双刃剑**  
   使用 benchmark-independent synthetic questions 避免泄漏，很好；但合成问题分布是否覆盖真实用户问题，仍是关键。若真实问题表达更含糊、多目标或时间跨度更复杂，gate 可能需要额外适配。

总的来说，ShallowStream 是一项有明确工程直觉与实验支撑的流式视频理解框架。它没有追求单点极致准确率，而是提出并验证了一个更实用的设计原则：持续记录可以浅，关键回答可以深。