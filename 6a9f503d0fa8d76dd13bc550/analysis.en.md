# 1. Bibliographic Information

## 1.1. Title
The paper is titled **ShallowStream: Index Shallow then Answer Deep for Streaming Video Understanding**. The title describes the central idea very directly: during a continuous video stream, the system should build its memory index using only the shallow layers of a multimodal language model, but when an actual question arrives, it should answer using the full-depth model over the evidence selected by that shallow index. In other words, the expensive deep computation is deferred until the point at which a query identifies the relevant historical video content.

## 1.2. Authors
The authors are:

* Jitai Hao, equal contribution, Harbin Institute of Technology (Shenzhen).
* Ke Yang, equal contribution, Harbin Institute of Technology (Shenzhen).
* Qiang Huang, corresponding author, Harbin Institute of Technology (Shenzhen).
* Jun Yu, corresponding author, Harbin Institute of Technology (Shenzhen).

  The paper lists correspondence as `{huangqiang, yujun}@hit.edu.cn` and provides a code repository at `images/1.jpg)
*该图像是Figure 1柱状图，展示了连续流效率对比。左图显示归一化延迟，ShallowStream在每帧Prefill和10秒端到端延迟上均最低（基准为1）。右图显示OVO整体平均性能，ShallowStream达到69.5，优于HERMES（57.2）和OASIS（67.7）。*

## 2.2. Main Contributions / Findings

The paper’s main contributions are:

1. **A new architectural perspective for streaming video understanding.**  
   The authors treat model depth as a first-class design variable. Instead of reducing only token count or KV size, they reduce the depth of stream-time computation.

2. **Empirical evidence that shallow layers are sufficient for retrieval.**  
   The paper shows that in models such as Qwen3-VL-8B and LLaVA-OneVision-7B, retrieval quality emerges at layer 4 or 3, much earlier than the final layer. This motivates using shallow states as an always-on index.

3. **The ShallowStream framework.**  
   ShallowStream decouples query-agnostic stream processing from query-time answering:
   * During the stream, each incoming video unit is processed only through shallow layers and stored in a lightweight visual index.
   * At query time, a lightweight gate decides whether historical retrieval is needed.
   * If retrieval is needed, shallow-layer attention, token voting, diversity selection, and temporal expansion identify relevant historical units.
   * Only the selected evidence and recent context are passed through the full-depth language Transformer for answer generation.

4. **Strong efficiency-performance tradeoffs.**  
   On OVO-Bench and StreamingBench, ShallowStream achieves performance on par with or better than strong streaming baselines while drastically reducing per-frame prefill latency and end-to-end query latency. The paper reports reductions of up to 52.1 times in per-frame prefill latency and up to 11.9 times in 10-second end-to-end latency.

5. **A memory-stabilizing optional long-cluster module.**  
   When the stream becomes very long, older detailed units can be compressed into fixed-size cluster representatives. This reduces memory growth while preserving a shallow path for future retrieval.

---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### 3.1.1. Multimodal Large Language Models

A multimodal large language model, abbreviated `MLLM`, is a model that can process more than one modality, typically visual inputs such as images or video frames together with text. In video understanding, an MLLM usually consists of two main parts:

1. A **vision encoder**, which converts each frame or short video unit into visual tokens.
2. A **language Transformer**, which processes visual tokens and text tokens together and generates an answer.

   In the paper, the vision encoder is denoted $E_{\mathrm{v}}$, and the language Transformer is denoted $F = \{F^{i}\}_{i=0}^{L-1}$, where $L$ is the total number of layers. A pretrained MLLM can therefore be viewed as a stack of Transformer layers. The early layers are called **shallow layers**, and later layers are called **deep layers**.

A Transformer layer usually contains self-attention and feed-forward operations. For a beginner, the most important piece for this paper is attention. A standard scaled dot-product attention operation can be written as:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Here:

* $Q$ is the query matrix, representing what the current token wants to look for.
* $K$ is the key matrix, representing information about other tokens.
* $V$ is the value matrix, containing the information that can be passed forward.
* $d_k$ is the dimension of each key vector, used to scale the dot product.
* $\mathrm{softmax}(\cdot)$ converts attention scores into a probability distribution.

  In many Transformer implementations, once keys and values are computed for a token, they are stored in a cache. This cache is called a `KV cache`. During autoregressive generation, the cache allows the model to attend to previously processed tokens without recomputing all their representations.

### 3.1.2. Video Units, Frames, Tokens, and Prefill

In video MLLMs, raw video frames are not processed directly as pixels. They are first converted into visual tokens by the vision encoder. A **video unit** is the chunk of video that the language Transformer treats as one streaming unit. In the paper:

* For Qwen3-VL, one video unit contains 2 sampled frames.
* For LLaVA-OneVision, one video unit contains 1 frame.

  The paper uses the notation $X = \{x_t\}_{t=1}^{\infty}$ for the incoming video stream, where $x_t$ is the $t$-th video unit.

**Prefill** means processing an input sequence through the language model before generating the next token. In streaming video understanding, incoming frames must be prefilled continuously, even if no question has arrived yet. If every frame is prefilled through all $L$ layers, the computational cost is high. ShallowStream reduces this by prefilling only through the first $P$ layers during stream processing, where $P$ is called the **pruning boundary**.

### 3.1.3. Streaming Video Understanding vs Offline Long-Video Understanding

Offline long-video understanding assumes the entire video and question are available before inference. Streaming video understanding is harder because:

* Frames arrive causally over time.
* The model cannot see future frames.
* The question may arrive at any time.
* The system must maintain useful history without knowing which history will be needed later.

  This creates two distinct phases:

1. **Query-agnostic stream processing.**  
   The model continuously encodes incoming frames and maintains reusable memory, but it does not know future questions.

2. **Query-time answering.**  
   When a question arrives, the model decides whether it needs historical evidence, retrieves that evidence, and generates an answer.

ShallowStream is designed around this asymmetry: high-frequency stream processing should be cheap; low-frequency query answering can be more expensive.

### 3.1.4. Retrieval, Indexing, and Diversity Selection

A retrieval system typically builds an index over stored items and then selects the most relevant items for a query. In this paper, the “items” are historical video units, and the “query” is the user’s text question.

Retrieval alone is not always enough. If the system selects several near-identical frames, it may waste its evidence budget. **Diversity-aware selection** avoids redundant choices by selecting frames that are both relevant and diverse. The paper uses a max-min diversity selection strategy, which can be understood as repeatedly choosing the next candidate whose minimum distance to the already selected set is largest.

For normalized descriptors, cosine similarity and cosine distance are simple because normalized vectors have unit length. If $a$ and $b$ are $\ell_2$-normalized, then:

$\cos(a, b) = a^{\top}b$

and cosine distance can be written as:

$d_{\cos}(a, b) = 1 - a^{\top}b$

The paper does not need a separate learning step for the retriever; it uses attention and representation cues from the pretrained model.

### 3.1.5. Query-Logit Gate

A gate is a binary decision mechanism. In this paper, the gate decides whether a query requires historical memory. It is called a **query-logit gate** because it uses the next-token logits produced by the pretrained language model when given a routing prompt.

The routing prompt offers two options:

* $A$: earlier video memory is required.
* $B$: the latest video segment is sufficient.

  The model computes the logit for token $A$ and the logit for token $B$, and compares their difference to a threshold.

## 3.2. Previous Works

The paper organizes related work into several categories.

### 3.2.1. KV-Centric Streaming Methods

Many methods maintain or compress the `KV cache` generated by the full model. Examples mentioned in the paper include:

* **ReKV**  
  Stores complete video KV states, often in RAM or on disk, and retrieves historical KV states at query time. This preserves evidence but incurs heavy stream-time computation and large cache sizes.

* **StreamKV**  
  Applies segment-wise adaptive compression to KV caches.

* **StreamMem**  
  Uses proxy-query attention, temporal redundancy, or Value Norm cues to bound cache size.

* **InfiniPot-V**  
  Compresses KV cache under memory constraints for streaming video understanding.

* **HERMES**  
  Organizes retained KV states as hierarchical memory and uses attention cues for efficient streaming.

The limitation identified by the paper is that KV-centric methods usually spend full-depth computation during stream processing. Compression may reduce retained memory, but the deep computation has already occurred.

### 3.2.2. Token Compression and Visual Reduction

Some methods reduce visual tokens before or during full MLLM processing:

* **TimeChat-Online**  
  Observes that many visual tokens are redundant in streaming video and reduces tokens before full MLLM prefill.

* **StreamingTOM**  
  Performs streaming token compression.

* **Streaming Token Compression methods**  
  Reuse visual features across temporally similar frames and prune low-salience tokens.

These methods reduce width or token count, but they often still process retained information through the full model depth.

### 3.2.3. On-Demand Retrieval and Conditional Memory Use

Another group of methods avoids using historical memory for every query:

* **OASIS**  
  Uses on-demand hierarchical event memory for streaming video reasoning. The paper notes that methods like OASIS may require an answer-level inference pass to decide whether retrieval is needed and another pass when retrieval is activated.

* **WeaveTime**  
  Streams from earlier frames into emergent memory and activates retrieval under uncertainty.

* **Vista**  
  Indexes compact scene summaries while storing high-resolution frames in CPU memory.

* **V-Rex**  
  Performs dynamic KV cache retrieval to accelerate streaming video LLMs.

These methods improve query-time efficiency, but the paper argues that routing often still requires expensive model inference.

### 3.2.4. Simple Recent-Window Baselines

The paper also compares against **SimpleStream**, a strong recent-window baseline. SimpleStream focuses on current-scene understanding and may avoid full history. This is useful because always appending full history can distract the model and increase latency. ShallowStream tries to combine the strengths of recent-only processing with selective historical retrieval.

## 3.3. Technological Evolution

Streaming video understanding can be viewed as evolving through several stages:

1. **Offline video understanding.**  
   The full video is available. The model selects frames or clips, then answers.

2. **Naive streaming inference.**  
   Frames are processed one by one or in chunks, but the model often performs full-depth prefill for all frames.

3. **KV-cache management.**  
   Systems store, compress, evict, or retrieve KV caches to handle growing history.

4. **Token-level compression.**  
   Redundant visual tokens are pruned, merged, or quantized.

5. **Conditional retrieval and routing.**  
   The model attempts to decide when history is needed and which history to retrieve.

6. **Depth-aware streaming computation.**  
   The paper’s proposed direction: decide not only which tokens to keep, but also how many model layers are needed for each phase.

ShallowStream fits into the latest stage by separating computation depth from computation context. It does not merely reduce tokens; it reduces the depth of continuous stream processing.

## 3.4. Differentiation Analysis

The main differences between ShallowStream and prior methods are:

* **Depth dimension.**  
  Many prior methods reduce token count or cache size. ShallowStream reduces the number of Transformer layers executed during stream-time prefill.

* **Query-agnostic lightweight index.**  
  The system maintains a full-history shallow index rather than full-depth KV states for every historical unit.

* **Selective full-depth answering.**  
  Expensive deep computation is performed only on retrieved evidence and recent context at query time.

* **Lightweight routing.**  
  The query-logit gate uses a single text-only forward pass and logit comparison, rather than a costly answer-level inference to decide whether to retrieve.

* **Token-level retrieval.**  
  Instead of collapsing each unit to one similarity score, ShallowStream votes across shallow-layer attention tokens, preserving fine-grained evidence.

* **Diversity-aware evidence selection.**  
  The method avoids spending the retrieval budget on redundant frames.

In short, ShallowStream is not simply “retrieve fewer frames.” It is “index continuously using shallow layers, then answer using deep layers only where needed.”

---

# 4. Methodology

## 4.1. Principles

The guiding principle of ShallowStream is **asymmetric computation allocation**:

* During the stream, process cheaply and continuously.
* During answering, process selectively and deeply.

  The paper observes that shallow-layer representations can already identify which historical video units are relevant to a question. The following figures illustrate this observation. As layer index increases, retrieval quality saturates early, while stream-time latency continues to grow.

  ![](images/2.jpg)

  ![Figure 2 Layer-wise retrieval capability and stream-time prefill cost on LVBench. The left and right plots show results for Qwen3-VL-8B and LLaVA-OneVision-7B, respectively. We vary only the layer used for video-question matching. Latency is measured per video unit.](images/3.jpg)
  *该图像是折线图，展示了在LVBench基准上，随着模型层级索引（Layer Index）的变化，视频问答准确率（QA Mean）与流式预填充延迟（Latency Mean）的变化趋势。横轴为层级索引，左纵轴为准确率百分比，右纵轴为延迟（ms/unit）。随着层级加深，延迟显著增加，而准确率呈现波动。*

Based on this observation, ShallowStream uses two stages:

1. **Query-agnostic shallow index construction.**  
   Each arriving video unit is encoded and processed through shallow layers only. Shallow `KV cache` states are retained as a lightweight visual index.

2. **Selective query-time answering.**  
   When a question arrives, the system performs shallow query prefill, gates retrieval, retrieves relevant historical units using token voting and diversity selection, then runs the selected units and recent context through the full-depth Transformer for answer generation.

The following figure shows the end-to-end pipeline.

![Figure 3 Overview of ShallowStream. Incoming video units are processed only by the shallow MLLM layers to build a lightweight visual memory. At query time, a query-logit gate determines whether historical retrieval is needed; when activated, shallow-layer attention scoring, cross-layer frame voting, and max-min diversity selection identify the evidence frame to retrieve. The selected history and recent context are then processed by the full-depth MLLM for answer generation. Under a constrained memory budget, the optional long-cluster module compresses older units into fixed-size representatives.](images/4.jpg)
*该图像是ShallowStream框架的流程图（Figure 3）。它展示了流式视频输入的管道概览，包括仅使用浅层MLLM构建视觉记忆、检索门控机制、基于注意力评分和多样性选择的视觉记忆检索，以及可选的长时聚类模块和基于证据的深度学习回答生成。*

## 4.2. Query-Agnostic Shallow Index Construction

### 4.2.1. Streaming Shallow Prefill

During continuous stream processing, ShallowStream does not run the full language Transformer. It processes each incoming video unit through only the shallow layers.

The vision encoder first maps video unit $x_t$ to visual input states:

$H_t^0 = E_{\mathrm{v}}(x_t)$

Here:

* $x_t$ is the $t$-th video unit.
* $E_{\mathrm{v}}$ is the vision encoder.
* $H_t^0$ is the layer-0 input state for the language Transformer, consisting of visual token representations for unit $x_t$.

  Then only shallow layers `[0, P)` are executed:

$$
\left(\boldsymbol {H} _ {t} ^ {i + 1}, \boldsymbol {K} _ {t} ^ {i}, \boldsymbol {V} _ {t} ^ {i}\right) = F ^ {i} \left(\boldsymbol {H} _ {t} ^ {i}; \mathcal {C} _ {t - 1} ^ {i}\right), \qquad i = 0, \ldots , P - 1.\tag{1}
$$

Symbol explanation:

* $P$ is the pruning boundary, the first deep layer index. In the main Qwen3-VL experiments, $P=5$.
* $i$ is the current shallow layer index.
* $F^i$ is the $i$-th language Transformer layer.
* $\boldsymbol{H}_t^i$ is the hidden state of unit $x_t$ entering layer $i$.
* $\boldsymbol{H}_t^{i+1}$ is the hidden state leaving layer $i$ and entering layer $i+1$.
* $\boldsymbol{K}_t^i$ and $\boldsymbol{V}_t^i$ are the key and value states produced by layer $i$ for unit $x_t$.
* $\mathcal{C}_{t-1}^i$ is the causal streaming `KV cache` accessible to layer $i$ before processing unit $t$.

  The key design choice is to stop at layer `P-1`. By skipping layers $F^P$ through $F^{L-1}$, ShallowStream reduces stream-time computation from $L$ layers to $P$ layers.

For a beginner, this means that while the stream is running, the system computes only the early part of the Transformer for each frame. The deeper layers are not evaluated for every incoming frame.

### 4.2.2. Full-History Shallow Cache

ShallowStream retains shallow `KV cache` states for all observed units, not just the most recent window:

$$
C _ {T} ^ {\mathrm{shallow}} = \left\{\left(\boldsymbol {K} _ {1: T} ^ {i}, \boldsymbol {V} _ {1: T} ^ {i}\right) \right\}_{i = 0} ^ {P - 1}.\tag{2}
$$

Symbol explanation:

* $T$ is the current query time.
* $C_T^{\mathrm{shallow}}$ is the shallow cache after observing units `1` through $T$.
* $\boldsymbol{K}_{1:T}^i$ is the concatenation of key states for units $x_1,\ldots,x_T$ at shallow layer $i$.
* $\boldsymbol{V}_{1:T}^i$ is the concatenation of value states for units $x_1,\ldots,x_T$ at shallow layer $i$.
* $i=0,\ldots,P-1$ are the shallow layer indices.

  For each detailed unit $x_t$, ShallowStream stores:

$$
m_t = \left\{H_t^0, (K_t^i, V_t^i)_{i=0}^{P-1}, t\right\}
$$

This memory entry contains:

* The layer-0 visual encoding $H_t^0$.
* The shallow-layer key-value states.
* The timestamp or unit index $t$.

  The stored $H_t^0$ is important. ShallowStream does not continue generation from shallow states. If a unit is selected later, it can be re-entered into the full Transformer from layer 0.

### 4.2.3. Unit-Level Diversity Descriptor

To support diversity-aware retrieval and optional compression, ShallowStream computes a compact descriptor for each unit. The descriptor is obtained by averaging raw keys from the last shallow layer over all visual tokens in that unit, then applying $\ell_2$ normalization:

$$
\boldsymbol {k} _ {t} = \operatorname{Norm} \left(\frac {1}{| \mathcal {P} _ {t} |} \sum_{p \in \mathcal {P} _ {t}} \operatorname{vec} \left(\boldsymbol {K} _ {t, p} ^ {P - 1}\right)\right)\tag{3}
$$

Symbol explanation:

* $\mathcal{P}_t$ is the set of visual-token indices belonging to unit $x_t$.
* $|\mathcal{P}_t|$ is the number of visual tokens in unit $t$.
* $\boldsymbol{K}_{t,p}^{P-1}$ is the key vector for token $p$ in unit $t$ at the last shallow layer.
* $\operatorname{vec}(\cdot)$ flattens all key heads into a single vector.
* $\operatorname{Norm}(z) = z / \|z\|_2$ normalizes the vector to unit length.
* $\boldsymbol{k}_t$ is the fixed-length descriptor for unit $t$.

  This descriptor summarizes the visual content of the unit in a compact form. The unpooled shallow keys are still kept for fine-grained token-level retrieval.

### 4.2.4. Historical and Recent Evidence Sets

At query time, the memory is partitioned into historical and recent parts. The latest $N_r$ units form the recent context, and the rest form historical context:

$$
\mathcal {M} _ {T} = \mathcal {H} _ {T} \cup \mathcal {R} _ {T}, \qquad \mathcal {R} _ {T} = \{m _ {t} \mid T - N _ {r} <   t \leq T \}, \quad \mathcal {H} _ {T} = \mathcal {M} _ {T} \setminus \mathcal {R} _ {T}.\tag{4}
$$

Symbol explanation:

* $\mathcal{M}_T$ is the streaming memory at time $T$.
* $\mathcal{R}_T$ is the recent context, containing the latest $N_r$ units.
* $\mathcal{H}_T$ is the historical context, containing older retained units.
* $N_r$ is the recent-context size.

  The recent context is always used for current-scene awareness. Historical units are used only when retrieval is triggered.

### 4.2.5. Optional Long-Cluster Compression

For very long streams, retaining every detailed shallow state can still grow memory. ShallowStream therefore offers an optional long-cluster compression module. When the retained history exceeds a budget $B$, older history is compressed into fixed-size clusters while preserving recent context and near-term history:

$$
\mathcal {M} _ {T} ^ {(B)} = \left\{ \begin{array} { l l} \mathcal {H} _ {T} \cup \mathcal {R} _ {T}, & \mathrm{Mem} (\mathcal {M} _ {T}) \leq B, \\ \mathcal {L} _ {T} \cup \mathcal {S} _ {T} \cup \mathcal {R} _ {T}, & \mathrm{Mem} (\mathcal {M} _ {T}) > B. \end{array} \right.\tag{5}
$$

Symbol explanation:

* $\mathcal{M}_T^{(B)}$ is the memory under compression budget $B$.
* $\mathrm{Mem}(\mathcal{M}_T)$ is the memory footprint of the current detailed memory.
* $B$ is the retained-history memory budget.
* $\mathcal{L}_T$ is the set of long-term compressed clusters.
* $\mathcal{S}_T \subset \mathcal{H}_T$ is near-term detailed history preserved outside the recent window.
* $\mathcal{R}_T$ remains the recent context.

  If memory is below budget, ShallowStream keeps the full detailed history. If memory exceeds budget, older units are replaced by cluster representatives.

Clusters are built incrementally. A unit leaving the detailed window joins the latest cluster $C_j$ if its descriptor is similar enough to the cluster centroid; otherwise it starts a new cluster:

$$
C (m _ {t}) = \left\{ \begin{array} { l l} C _ {j}, & \boldsymbol {k} _ {t} ^ {\top} \boldsymbol {c} _ {j} \geq \tau , \\ C _ {j + 1}, & \text { otherwise }, \end{array} \right. \quad \boldsymbol {c} _ {j} \leftarrow \text { Norm } \bigg (\frac {n _ {j} \boldsymbol {c} _ {j} + \boldsymbol {k} _ {t}}{n _ {j} + 1}\bigg)\tag{6}
$$

Symbol explanation:

* $C(m_t)$ is the cluster assigned to unit $m_t$.
* $\boldsymbol{k}_t$ is the unit descriptor from Equation 3.
* $\boldsymbol{c}_j$ is the centroid vector of cluster $j$.
* $\tau$ is a cluster assignment similarity threshold.
* $n_j$ is the current size of cluster $j$.
* The centroid update is an incremental running average, normalized with $\operatorname{Norm}$.

  Each cluster maintains fixed-size representative shallow keys and values updated via running average:

$$
(\overline {{\boldsymbol {K}}} _ {j} ^ {i}, \overline {{\boldsymbol {V}}} _ {j} ^ {i}) \leftarrow \frac {n _ {j} (\overline {{\boldsymbol {K}}} _ {j} ^ {i} , \overline {{\boldsymbol {V}}} _ {j} ^ {i}) + (\boldsymbol {K} _ {t} ^ {i} , \boldsymbol {V} _ {t} ^ {i})}{n _ {j} + 1}.\tag{7}
$$

Symbol explanation:

* $\overline{\boldsymbol{K}}_j^i$ is the representative key state for cluster $j$ at shallow layer $i$.
* $\overline{\boldsymbol{V}}_j^i$ is the representative value state for cluster $j$ at shallow layer $i$.
* $\boldsymbol{K}_t^i$ and $\boldsymbol{V}_t^i$ are the incoming unit’s shallow key-value states.
* $n_j$ is the cluster size before adding the new unit.

  Each cluster also maintains an input-level visual representative $\overline{H}_j^0$, such as the source unit closest to the centroid or an averaged visual embedding. After compression, the cluster replaces the per-unit shallow states of its members. A query can score the cluster centroid, and if the cluster is selected, the system uses the single representative $\overline{H}_j^0$ rather than recovering all original member units.

This is an approximation. The paper notes that it is disabled when the uncompressed history fits in memory.

## 4.3. Query-Time Answering

### 4.3.1. Full-History Shallow Query Prefill

When a query $q$ arrives, the system appends the question to the cached video history and processes only the query tokens through the shallow layers. The query attends to retained shallow `KV cache` states:

$$
\left(\boldsymbol {H} _ {q} ^ {i + 1}, \boldsymbol {Q} _ {q} ^ {i}\right) = F ^ {i} \left(\boldsymbol {H} _ {q} ^ {i}; \boldsymbol {C} _ {T} ^ {i}\right), \qquad i = 0, \ldots , P - 1.\tag{8}
$$

Symbol explanation:

* $H_q^i$ is the query state entering shallow layer $i$.
* $F^i$ is the $i$-th shallow Transformer layer.
* $H_q^{i+1}$ is the query state leaving layer $i$.
* $Q_q^i$ is the raw query state produced at layer $i$, used for retrieval scoring.
* $C_T^i$ is the retained layer-$i$ `KV cache` corresponding to the current memory $\mathcal{M}_T$, or the compressed memory $\mathcal{M}_T^{(B)}$ when long-cluster compression is enabled.
* $P$ is the pruning boundary.

  In uncompressed mode, the query can attend to the exact shallow states of all detailed historical units. In compressed mode, the query attends to detailed recent and near-term units plus fixed-size cluster representatives.

### 4.3.2. Query-Logit Retrieval Gate

Not every question needs historical retrieval. Some questions ask about the current scene; others ask about events earlier in the video. ShallowStream uses a lightweight gate to decide whether to retrieve.

The question $q$ is placed into a fixed routing prompt `r(q)` with a small number of demonstrations. The prompt asks the model to choose between two single-token options:

* $A$: earlier video memory is required.
* $B$: the latest video segment is sufficient.

  A single text-only forward pass produces logits for these choices:

$$
\ell_ {\mathrm{ret}} (q) = \operatorname{Logit} _ {A} (r (q)), \quad \ell_ {\mathrm{recent}} (q) = \operatorname{Logit} _ {B} (r (q)).\tag{9}
$$

Symbol explanation:

* $\ell_{\mathrm{ret}}(q)$ is the logit for token $A$, meaning retrieval is needed.
* $\ell_{\mathrm{recent}}(q)$ is the logit for token $B$, meaning recent context is sufficient.
* `r(q)` is the routing prompt containing the question and demonstrations.
* $\operatorname{Logit}_A$ and $\operatorname{Logit}_B$ extract the corresponding output logits.

  The gate uses the difference between these logits and compares it to a backbone-specific threshold $\tau_g$:

$$
g (q) = \mathbf {1} \left[ \ell_ {\mathrm{ret}} (q) - \ell_ {\mathrm{recent}} (q) \geq \tau _ {g} \right]\tag{10}
$$

Symbol explanation:

* `g(q)` is the binary gate output.
* $\mathbf{1}[\cdot]$ is the indicator function, equal to 1 if the condition inside is true and 0 otherwise.
* $\tau_g$ is the calibration threshold.

  If $g(q)=0$, the system uses only the recent context $\mathcal{R}_T$. If $g(q)=1$, it retrieves from retained detailed history and, if enabled, long-term clusters.

The threshold is selected once on a benchmark-independent calibration set and frozen during evaluation. This is important: the gate is not trained on the benchmark being tested, and it does not require a full answer generation pass to decide whether retrieval is needed.

### 4.3.3. Evidence Retrieval Using Token Voting

When retrieval is active, ShallowStream preserves token-level evidence rather than scoring each unit with a single pooled similarity. Let:

$$
\mathcal{P}(\mathcal{S}_{T}) = \bigcup_{m_t \in \mathcal{S}_{T}} \mathcal{P}_{t}
$$

where:

* $\mathcal{S}_T$ is the set of detailed historical units eligible for retrieval.
* In uncompressed mode, $\mathcal{S}_T = \mathcal{H}_T$.
* $\mathcal{P}(\mathcal{S}_T)$ is the union of visual-token indices across those historical units.

  At each shallow layer $i$, the system reconstructs scaled RoPE-aware query-key attention from the last prompt token to candidate visual tokens and averages across attention heads. Denoting this token-level attention by $\alpha_{i,p}$, it keeps the top-$M$ attended tokens per layer:

$$
\mathcal {V} _ {i} ^ {M} = \mathrm{TopM} _ {p \in \mathcal {P} (\mathcal {S} _ {T})} \alpha_ {i, p}, \qquad i = 0, \ldots , P - 1.\tag{11}
$$

Symbol explanation:

* $\alpha_{i,p}$ is the averaged attention score from the last prompt token to visual token $p$ at shallow layer $i$.
* $\mathrm{TopM}$ selects the $M$ largest values.
* $\mathcal{V}_i^M$ is the set of top-$M$ candidate visual tokens at layer $i$.
* $P$ is the number of shallow layers.
* $M$ is the per-layer visual candidate budget.

  Each historical unit receives one vote for every selected token belonging to it:

$$
v _ {t} = \sum_ {i = 0} ^ {P - 1} \sum_ {p \in \mathcal {P} _ {t}} \mathbf {1} \big [ p \in \mathcal {V} _ {i} ^ {M} \big ], \qquad m _ {t} \in \mathcal {S} _ {T}.\tag{12}
$$

Symbol explanation:

* $v_t$ is the vote count for unit $m_t$.
* $p \in \mathcal{P}_t$ means token $p$ belongs to unit $t$.
* $\mathbf{1}[p \in \mathcal{V}_i^M]$ is 1 if token $p$ is among the top-$M$ attended tokens at layer $i$.
* The sum over $i$ accumulates votes across all shallow layers.

  Units are ranked by $v_t$. If multiple units have the same vote count, accumulated attention mass is used as a tie-breaker. To avoid redundant selections, the paper retains the top `4K` vote-ranked candidates, then applies max-min diversity selection until $K$ units remain.

The final evidence set for detailed units is:

$$
\mathcal {E} _ {\mathrm{det}} (q) = \left\{ \begin{array} { l l} \mathcal {R} _ {T}, & g (q) = 0, \\ \mathcal {R} _ {T} \cup \mathrm{Nbr} \big (\mathrm{DivTopK} _ {K} (\mathcal {S} _ {T}; v, k) \big), & g (q) = 1, \end{array} \right.\tag{13}
$$

Symbol explanation:

* $\mathcal{E}_{\mathrm{det}}(q)$ is the selected detailed evidence set.
* `g(q)` is the gate output from Equation 10.
* $\mathcal{R}_T$ is always included for current-scene awareness.
* $\mathrm{DivTopK}_K(\mathcal{S}_T; v, k)$ selects $K$ historical units using vote ranking $v$ and diversity descriptors $k$.
* $\mathrm{Nbr}(\cdot)$ expands each selected unit with temporal neighbors, specifically preceding units in the implementation.
* When $g(q)=0$, no historical retrieval is used.

  If long-cluster compression is enabled, cluster evidence is also selected:

$$
\mathcal {E} _ {\mathrm{cl}} (q) = \left\{ \begin{array} { l l} \varnothing , & g (q) = 0, \\ \mathrm{TopK} _ {K _ {\ell}} \left(\mathcal {L} _ {T}; Q _ {q} ^ {P - 1}, c\right), & g (q) = 1, \end{array} \right.\tag{14}
$$

Symbol explanation:

* $\mathcal{E}_{\mathrm{cl}}(q)$ is the selected cluster evidence set.
* $\varnothing$ means no clusters are selected.
* $\mathcal{L}_T$ is the set of long-term clusters.
* $Q_q^{P-1}$ is the shallow query state at the last shallow layer.
* $c$ denotes cluster centroid representations.
* $K_\ell$ is the number of clusters to select.

  Detailed units and cluster representatives are deduplicated and restored to temporal order before final assembly.

### 4.3.4. Selected-Unit Assembly and Selective Full-Depth Generation

The shallow `KV cache` is used for retrieval, but not for final generation. For detailed evidence, the system gathers the retained layer-0 visual states $H_t^0$. For compressed clusters, it gathers one fixed-size input representative $\overline{H}_j^0$ per selected cluster.

The final selected context is assembled with the question and processed through all $L$ language layers:

$$
\begin{array} { r l r } & { \widetilde { H } ^ { 0 } = \mathrm { C o m p o s e } \Big ( \{ H _ { t } ^ { 0 } \} _ { t \in \mathcal { E } _ { \mathrm { d e t } } ( q ) } , \{ \overline { { H } } _ { j } ^ { 0 } \} _ { j \in \mathcal { E } _ { \mathrm { c l } } ( q ) } , q \Big ) , } \\ & { \widetilde { H } ^ { i + 1 } = F ^ { i } \Big ( \widetilde { H } ^ { i } \Big ) , } & { i = 0, \ldots , L - 1, } \\ & { \hat { \boldsymbol { y } } = \arg \max _ { \boldsymbol { y } } p _ { \Theta } \Big ( \boldsymbol { y } \mid \widetilde { H } ^ { L } \Big ) . } \end{array}\tag{15}
$$

Symbol explanation:

* $\widetilde{H}^0$ is the assembled full model input, containing selected visual states and the question.
* $\mathrm{Compose}(\cdot)$ concatenates or otherwise assembles selected units and the query into a consistent input sequence.
* $\mathcal{E}_{\mathrm{det}}(q)$ is the selected detailed evidence set.
* $\mathcal{E}_{\mathrm{cl}}(q)$ is the selected cluster evidence set.
* $H_t^0$ is the layer-0 visual state for detailed unit $t$.
* $\overline{H}_j^0$ is the input representative for selected cluster $j$.
* $q$ is the user question.
* $\widetilde{H}^{i+1}$ is the hidden state after layer $i$ in full-depth processing.
* $F^i$ is the full model’s $i$-th layer.
* $L$ is the total number of language Transformer layers.
* $\hat{\boldsymbol{y}}$ is the predicted answer.
* $p_\Theta(\boldsymbol{y} \mid \widetilde{H}^L)$ is the model probability of answer $\boldsymbol{y}$ given the final hidden states.
* $\arg\max$ selects the highest-probability answer, which in autoregressive decoding corresponds to a decoding procedure producing the final response.

  Only selected detailed units and selected cluster representatives receive full-depth computation. Unselected history remains discoverable through the shallow index but is not deeply processed.

## 4.4. Complete Step-by-Step Execution View

To make the method concrete, the full pipeline can be described as follows.

1. **Video unit arrives.**  
   The vision encoder converts the unit into visual tokens.

2. **Shallow stream prefill.**  
   Only layers `0` through `P-1` are executed. Shallow `KV cache` states are stored.

3. **Memory update.**  
   The unit descriptor is computed. If memory exceeds the budget, the optional long-cluster module compresses older units into fixed-size representatives.

4. **Query arrives.**  
   The question is appended and processed through shallow layers, attending to retained shallow history.

5. **Gate decision.**  
   The query-logit gate compares the $A$ and $B$ logits to determine whether historical retrieval is needed.

6. **If no retrieval is needed.**  
   The system uses the recent context only.

7. **If retrieval is needed.**  
   Token-level shallow attention is computed, top tokens are voted by unit, diversity selection chooses evidence units, and temporal neighbors are expanded.

8. **Cluster selection if enabled.**  
   Long-term clusters are scored by shallow query states, and the best cluster representatives are selected.

9. **Full-depth answer generation.**  
   The selected evidence and recent context are assembled with the question and passed through all $L$ Transformer layers to generate the answer.

This design is faithful to the paper’s central slogan: **index shallow, answer deep**.

---

# 5. Experimental Setup

## 5.1. Datasets

The paper evaluates ShallowStream on three benchmarks:

### 5.1.1. OVO-Bench

OVO-Bench is a benchmark for online video understanding. It separates:

* **Real-Time Visual Perception**, which tests current-scene understanding.
* **Backward Tracing**, which tests whether the model can retrieve earlier evidence.

  This is a well-chosen benchmark for ShallowStream because the method explicitly tries to preserve recent perception while enabling retrospective retrieval.

The paper’s Figure 7 provides an intuitive example of a retrospective query:

> “Where is the red and white checkered rug?”  
> Ground-truth answer: E

This example requires retrieving complementary historical views rather than relying only on the latest frames.

### 5.1.2. StreamingBench

StreamingBench evaluates broader continuous-video scenarios. The paper reports results on the Real-Time Visual Understanding subset. It tests whether the method transfers beyond retrospective-query settings.

### 5.1.3. LVBench

LVBench is an extreme long-video benchmark. The paper uses it primarily for analysis, especially the layer-wise retrieval capability experiment and pruning-boundary calibration.

## 5.2. Evaluation Metrics

The paper uses performance metrics and efficiency metrics. Some formulas are not written explicitly in the main text, so they are reconstructed from standard definitions and the experimental context.

### 5.2.1. Accuracy

Most benchmark tables report percentage accuracy for subtasks and averages. The basic accuracy metric is:

$A = \frac{C}{N} \times 100\%$

Symbol explanation:

* $A$ is accuracy percentage.
* $C$ is the number of correctly answered examples.
* $N$ is the total number of examples.

  For category averages, the paper typically uses an arithmetic mean over task-level accuracies:

$$
A_{\mathrm{avg}} = \frac{1}{|\mathcal{T}|} \sum_{\tau \in \mathcal{T}} A_\tau \times 100\%
$$

Symbol explanation:

* $\mathcal{T}$ is the set of tasks in the category.
* $A_\tau$ is the accuracy on task $\tau$.
* $A_{\mathrm{avg}}$ is the average score.

### 5.2.2. Per-Frame Prefill Latency

Per-frame prefill latency measures the steady-state cost of processing incoming video before any query is answered. A simple formalization is:

$$
L_{\mathrm{frame}} = \frac{T_{\mathrm{stream}}}{N_{\mathrm{frame}}}
$$

Symbol explanation:

* $L_{\mathrm{frame}}$ is per-frame prefill latency.
* $T_{\mathrm{stream}}$ is total stream-time prefill time.
* $N_{\mathrm{frame}}$ is the number of processed frames.

  The paper sometimes measures per video unit, but Figure 1 and the abstract emphasize per-frame cost.

### 5.2.3. End-to-End Latency

End-to-end latency measures the time from query arrival or relevant streaming point to answer generation. In the paper’s 10-second setting, the system receives one query every 10 seconds. The total cost includes stream processing accumulated over the interval and the query-time computation:

$$
L_{\mathrm{e2e}} \approx L_{\mathrm{stream}} + L_{\mathrm{query}}
$$

Symbol explanation:

* $L_{\mathrm{e2e}}$ is end-to-end latency for the query interval.
* $L_{\mathrm{stream}}$ is the accumulated continuous stream processing cost.
* $L_{\mathrm{query}}$ is query-time computation cost, including gate, retrieval, transfer, assembly, and generation.

  The reported 11.9 times reduction is for 10-second end-to-end latency under the described protocol.

### 5.2.4. Normalized Latency

Figure 1 normalizes latency to ShallowStream. If $L_m$ is the latency of method $m$ and $L_s$ is the latency of ShallowStream, then:

$$
L_{m}^{\mathrm{norm}} = \frac{L_m}{L_s}
$$

Symbol explanation:

* $L_m^{\mathrm{norm}}$ is the latency of method $m$ normalized by ShallowStream.
* $L_s$ is ShallowStream latency.
* A value greater than 1 means the method is slower than ShallowStream.

### 5.2.5. Peak GPU Memory

Peak GPU memory is the maximum allocated GPU memory during a run:

$$
M_{\mathrm{peak}} = \max_{t} m_t
$$

Symbol explanation:

* $M_{\mathrm{peak}}$ is peak GPU memory.
* $m_t$ is the GPU memory allocation at time $t$.

  The paper explicitly reports peak GPU allocation rather than combined CPU-GPU capacity.

### 5.2.6. Retrieval Rate

Retrieval rate measures how often the gate activates historical retrieval:

$$
R_{\mathrm{retr}} = \frac{N_{\mathrm{gate}=1}}{N_{\mathrm{queries}}} \times 100\%
$$

Symbol explanation:

* $R_{\mathrm{retr}}$ is retrieval rate.
* $N_{\mathrm{gate}=1}$ is the number of queries for which the gate outputs 1.
* $N_{\mathrm{queries}}$ is the total number of queries.

### 5.2.7. Gate Precision and Recall

The query-logit gate is evaluated as a binary classifier:

* Positive class: historical retrieval is truly needed.
* Prediction positive: $g(q)=1$.
* Prediction negative: $g(q)=0$.

  Precision is:

$$
\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}} \times 100\%
$$

Recall is:

$$
\mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}} \times 100\%
$$

Symbol explanation:

* $\mathrm{TP}$ is true positives: retrieval was predicted and was truly needed.
* $\mathrm{FP}$ is false positives: retrieval was predicted but was not truly needed.
* $\mathrm{FN}$ is false negatives: retrieval was not predicted but was truly needed.

### 5.2.8. Wilson Lower Bound

The paper selects the gate threshold using a one-sided 95% Wilson lower bound on retrieval precision. A standard Wilson lower bound for a binomial proportion is:

$$
p_{\mathrm{lb}} =
\frac{
\hat{p} + \frac{z^2}{2n}
-
z \sqrt{
\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}
}
}{
1 + \frac{z^2}{n}
}
$$

Symbol explanation:

* $\hat{p}$ is the observed precision.
* $n$ is the number of positive predictions used for calibration.
* $z$ is the standard normal quantile for the desired confidence level; for one-sided 95%, $z \approx 1.645$.
* $p_{\mathrm{lb}}$ is the lower confidence bound on precision.

  The authors require this lower bound to be at least 90%.

## 5.3. Baselines

The paper compares ShallowStream against two broad classes of methods.

### 5.3.1. Open-Source Online MLLMs

These methods are built or adapted for streaming video:

* VideoLLM-online-8B.
* Flash-VStream-7B.
* Dispider-7B.
* TimeChat-Online-7B.
* StreamForest-7B.
* Streamo-7B.

  They are representative because they are directly designed for causal online video processing.

### 5.3.2. Offline-to-Online and Training-Free Methods

These methods adapt pretrained MLLMs to streaming settings:

* ReKV.
* HERMES.
* WeaveTime.
* CausalMem.
* SimpleStream.
* StreamKV.
* LiveVLM.
* OASIS.
* Original LLaVA-OneVision-7B.
* Original Qwen3-VL-8B.

  They cover several mechanisms: recent-only context, KV retention and retrieval, memory compression, fixed-budget memory, and conditional retrieval. This gives a good view of whether ShallowStream improves depth efficiency without losing the strengths of existing retrieval and compression strategies.

## 5.4. Implementation Details

The paper evaluates ShallowStream with Qwen3-VL-8B-Instruct and LLaVA-OneVision-7B. Both use 1 FPS on OVO-Bench and StreamingBench. Implementation uses PyTorch, Hugging Face Transformers, and FlashAttention-2. Shallow `KV cache` states and input-level visual states are archived in host memory.

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th>Setting</th>
<th>Qwen3-VL-8B</th>
<th>LLaVA-OneVision-7B</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="3"><strong>Backbone and Stream Processing</strong></td>
</tr>
<tr>
<td>Pruning boundary P</td>
<td>5</td>
<td>4</td>
</tr>
<tr>
<td>Sampling rate, OVO / StreamingBench</td>
<td>1 / 1 FPS</td>
<td>1 / 1 FPS</td>
</tr>
<tr>
<td>Video unit</td>
<td>2 frames</td>
<td>1 frame</td>
</tr>
<tr>
<td>Stream prefill window</td>
<td>64 units, 128 frames</td>
<td>128 units, 128 frames</td>
</tr>
<tr>
<td colspan="3"><strong>Query Routing</strong></td>
</tr>
<tr>
<td>Gate prompt</td>
<td>ten shot</td>
<td>ten shot</td>
</tr>
<tr>
<td>Gate calibration set</td>
<td colspan="2">200 shared query-only examples</td>
</tr>
<tr>
<td>Gate threshold τ_g</td>
<td>11.0</td>
<td>0.875</td>
</tr>
<tr>
<td colspan="3"><strong>Evidence Selection and Generation</strong></td>
</tr>
<tr>
<td>Query representation</td>
<td colspan="2">last prompt token</td>
</tr>
<tr>
<td>Visual candidates per shallow layer</td>
<td colspan="2">64 tokens</td>
</tr>
<tr>
<td>Vote-ranked candidate pool</td>
<td colspan="2">32 historical units</td>
</tr>
<tr>
<td>Selected historical evidence</td>
<td colspan="2">8 units with max-min diversity</td>
</tr>
<tr>
<td>Temporal expansion</td>
<td colspan="2">one preceding unit per selected unit</td>
</tr>
<tr>
<td>Recent context, retrieval / recent-only</td>
<td colspan="2">6 / 2 units</td>
</tr>
<tr>
<td>Maximum new tokens</td>
<td colspan="2">16</td>
</tr>
</tbody>
</table>

Some important settings:

* For Qwen3-VL-8B, the pruning boundary is $P=5$.
* For LLaVA-OneVision-7B, the pruning boundary is $P=4$.
* Retrieval selects 8 historical units with max-min diversity.
* Each selected unit is expanded by one preceding unit.
* Recent context is 6 units when retrieval is active and 2 units in recent-only mode.
* Generation is limited to 16 new tokens.

  ---

# 6. Results & Analysis

## 6.1. Overall Performance

The main performance results are reported on OVO-Bench and StreamingBench. The paper uses two symbol conventions:

* `‡` indicates baseline results from controlled reruns by the authors.
* `†` indicates ShallowStream with long-cluster compression enabled.
* Dashes indicate unreported entries.

  The following are the results from Table 1 of the original paper:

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
  <td colspan="14"><strong>Open-source Online MLLMs</strong></td>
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
  <td colspan="14"><strong>Offline-to-Online Methods</strong></td>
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

### Interpretation of OVO-Bench Results

For Qwen3-VL-8B, ShallowStream reaches:

* Real-Time Visual Perception average: 80.9
* Backward Tracing average: 58.1
* Overall average: 69.5

  This is higher than OASIS, which reports an overall 67.7, and higher than SimpleStream, which reports 66.4. ShallowStream also outperforms HERMES on overall OVO-Bench, 69.5 versus 57.2.

For LLaVA-OneVision-7B, ShallowStream reaches:

* Real-Time Visual Perception average: 75.4 without compression, 75.5 with compression
* Backward Tracing average: 49.0 without compression, 49.1 with compression
* Overall average: 62.2 without compression, 62.3 with compression

  This exceeds HERMES at 58.1 and SimpleStream at 60.3. However, the backward tracing score is close to SimpleStream and not dramatically higher. This suggests that while ShallowStream’s overall performance is strong, some retrospective abilities may still be limited by backbone retrieval capacity, gate recall, or the evidence budget.

The main result is that ShallowStream achieves competitive or superior performance while using only 1 FPS stream processing and shallow stream-time prefill.

The following are the results from Table 2 of the original paper:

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
<td colspan="13"><strong>Open-source Online MLLMs</strong></td>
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
<td colspan="13"><strong>Offline-to-Online Methods</strong></td>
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

### Interpretation of StreamingBench Results

On StreamingBench, ShallowStream is strongest with Qwen3-VL-8B:

* ShallowStream: 78.2 average
* HERMES: 76.6 average
* SimpleStream: 76.5 average

  This supports the claim that the method is not only good for retrospective retrieval but also transfers to broader real-time visual understanding.

For LLaVA-OneVision-7B, ShallowStream reaches 75.5 or 75.6, slightly above CausalMem at 74.3 and SimpleStream at 73.5. The gain is smaller, again suggesting backbone-dependent retrieval behavior.

## 6.2. Efficiency and Real-Time Analysis

The efficiency story is central to the paper. ShallowStream reduces stream-time work by avoiding deep prefill. The paper reports that on long videos, it reduces per-frame prefill latency by up to 52.1 times and 10-second end-to-end latency by up to 11.9 times.

Figure 1 shows that many existing methods have high normalized per-frame prefill and 10-second end-to-end latency, while ShallowStream is normalized to 1.

![Figure 1 Continuous-stream efficiency. Per-frame prefill and end-to-end latency with one query every 10s. Latency are normalized to ShallowStream. Performance is the full OVO-Bench average.](images/1.jpg)
*该图像是Figure 1柱状图，展示了连续流效率对比。左图显示归一化延迟，ShallowStream在每帧Prefill和10秒端到端延迟上均最低（基准为1）。右图显示OVO整体平均性能，ShallowStream达到69.5，优于HERMES（57.2）和OASIS（67.7）。*

The memory analysis shows that long-cluster compression helps stabilize peak GPU memory. The uncompressed shallow archive still keeps full layer-0 through layer-`P-1` history, so memory can grow. With compression enabled, peak GPU memory remains nearly flat around about 18 GiB over 64 to 1024 frames, while the uncompressed variant grows to about 21.76 GiB.

![](images/5.jpg)

The right side of Figure 4 combines query computation and continuous prefill at different query intervals. The dashed line $y=x$ represents the real-time boundary: below the line, the system finishes within the query interval.

![Figure 4 Continuous-stream memory and compute demand. Left: Peak GPU memory over lengths from 64 to 1,024 frames, averaged over five videos. Both variants use the final calibrated Gate and token-vote retriever. Right: For a query interval x, each curve combines mean query computation over the same five long-video cases with stream-time prefill accumulated over x seconds at 1 FPS. The dashed y = x boundary separates configurations that finish within the query interval (below) from those whose compute exceeds it (above).](images/6.jpg)
*该图像是图4的右侧部分，展示了连续流内存和计算需求。横轴为查询间隔x（秒），纵轴为计算/查询周期（秒，对数刻度）。图中包含ShallowStream（LC on/off）、HERMES和OASIS的计算曲线，以及一条表示实时处理的虚线边界y=x。*

At an 80-second query interval, ShallowStream requires about 2.6 seconds of total compute, compared with 6.2 seconds for HERMES and 50.4 seconds for OASIS. This is a strong systems result because it shows that the savings are not only in isolated per-frame cost but in the combined steady-state streaming and query workload.

The paper also reports a detailed query-time cost breakdown.

The following are the results from Table 4 of the original paper:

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

The numbers show that:

* $P=1$ is fastest per frame at 9.47 milliseconds, but accuracy is weaker.
* $P=5$ costs 10.72 milliseconds per frame, only slightly more than $P=1$, but achieves the strongest accuracy.
* $P=19$ costs 15.53 milliseconds per frame, about 45 percent more than $P=5$, without further accuracy gains according to the paper’s sweep.
* The query-time gate costs only 92.7 milliseconds per query, and evidence selection costs 106.0 milliseconds per query, while the full query time is 1.759 seconds.

  This means the retrieval and routing overhead is small relative to full query processing. The main saving comes from not prefilling the entire stream through the full model.

## 6.3. Gate Routing Analysis

The gate is designed to avoid two extremes:

* Always retrieving history can distract the model and add latency.
* Never retrieving history can miss necessary retrospective evidence.

  Figure 5 analyzes gate behavior. The left plot compares overall quality versus retrieval rate under controlled routing alternatives. The right plot shows that the final gate allocates retrieval primarily to backward tracing queries, with a retrieval rate around 48.7 percent on Backward, while using retrieval only about 4.9 percent of the time on Real-Time queries.

  ![该图像是标题为“Quality-cost frontier”的散点图。横轴表示检索率（Retrieval rate, %），纵轴表示总体得分（Overall score, %）。图中展示了不同方法的性能分布，包括Zero-shot、Recent、Ten-shot、Retrieve以及最终的Final方法，其中Final方法在得分和检索率之间取得了较好的平衡。](images/7.jpg)
  *该图像是标题为“Quality-cost frontier”的散点图。横轴表示检索率（Retrieval rate, %），纵轴表示总体得分（Overall score, %）。图中展示了不同方法的性能分布，包括Zero-shot、Recent、Ten-shot、Retrieve以及最终的Final方法，其中Final方法在得分和检索率之间取得了较好的平衡。*

  ![Figure 5 Gate ablation on OVO-Bench. Left: overall quality versus retrieval rate under controlled routing alternatives with fixed branch outputs. Right: the final Gate's retrieval allocation by benchmark section.](images/8.jpg)
  *该图像是柱状图，展示了Figure 5中Final Gate的检索率分配情况。横轴包含Back.和Real-Time两个类别，纵轴为检索率（%）。其中Back.类别的检索率为48.7%，Real-Time类别的检索率为4.9%。*

This is an important qualitative result. It shows that the gate is not simply retrieving every history-heavy query. It behaves differently by category, which supports the claim that it distinguishes historical need from current-scene queries.

The gate calibration results are also informative.

The following are the results from Table 5 of the original paper:

<table>
<thead>
<tr>
<th>Backbone</th>
<th>τ_g</th>
<th>Precision</th>
<th>95% lower bound</th>
<th>Recall</th>
</tr>
</thead>
<tbody>
<tr>
<td>Qwen3-VL-8B</td>
<td>11.0</td>
<td>96.04%</td>
<td>91.47%</td>
<td>97.00%</td>
</tr>
<tr>
<td>LLaVA-OneVision-7B</td>
<td>0.875</td>
<td>97.78%</td>
<td>90.63%</td>
<td>44.00%</td>
</tr>
</tbody>
</table>

For Qwen3-VL-8B, the gate has both high precision and high recall, suggesting it can reliably identify retrospective queries. For LLaVA-OneVision-7B, precision is very high but recall is only 44 percent. This means when LLaVA-OneVision’s gate says retrieval is needed, it is usually right, but it misses many queries that would benefit from retrieval. This may explain why LLaVA-OneVision ShallowStream is strong overall but not overwhelmingly better on backward tracing.

The high-precision, low-recall policy is reasonable for a system where retrieval is expensive or can introduce distraction. It avoids many false retrievals but may sacrifice some historical recall.

## 6.4. Retriever Ablation and Token Voting

The paper compares several evidence-selection strategies:

* Pooled shallow query-key similarity.
* Independent SigLIP similarity.
* Token voting from shallow attention.
* Max-min diversity selection.
* Temporal expansion.

  Figure 6 shows that token voting is stronger than pooled shallow query-key and SigLIP when diversity and expansion are disabled. Adding max-min diversity further improves the final retriever.

  ![Figure 6 Retriever ablation on OVO-Bench queries selected by the calibrated Gate. Rankers are compared with diversity and temporal expansion disabled; diversity is compared with preceding-unit expansion.](images/9.jpg)
  *该图像是Figure 6，展示了在 calibrated Gate 选择的 OVO-Bench 查询上的 Retriever 消融实验柱状图。图表分为 Ranker 和 Diversity 两部分，比较了 Pooled Q-K、SigLIP、Token vote 等指标，以及无多样性（59.77%）与最终方法（61.21%）的激活准确率（%）。*

This result supports a subtle but important design decision. A single pooled similarity per frame is easier to compute, but it may miss which parts of the frame are relevant. Token voting preserves token-level evidence: if a specific region of a frame strongly attends to the question, that frame receives votes. Across layers, this accumulates into a more robust frame score.

The qualitative case study makes this even clearer. Figure 7 compares three retrievers on an EPM question about a red and white checkered rug. Pooled shallow query-key retrieval selects redundant similar views and predicts the wrong answer. Diversity broadens coverage but remains anchored to the same pooled relevance signal. The final token-vote retriever with max-min diversity selects complementary evidence and predicts the correct answer.

![Figure 7 Qualitative retrieval case study on OVO-Bench EPM. For the question “Where is the red and white checkered rug?” (ground-truth answer: E), each row shows the eight historical units selected by pooled shallow Q-K, pooled shallow Q-K with max-min diversity, and the final token-vote retriever with max-min diversity. Only the final retriever selects complementary evidence that supports the correct answer.](images/10.jpg)
*该图像是图7，展示了OVO-Bench EPM上的定性检索案例研究。图中包含三行，分别对应使用pooled shallow Q-K、pooled shallow Q-K加max-min多样性以及最终的token-vote加max-min多样性检索器选择的八个历史帧。结果显示，仅最终的检索器选出了支持正确答案（E）的互补证据，而前两种方法预测错误（B）。*

This example is valuable because it shows the practical difference between “select several relevant frames” and “select several complementary relevant frames.” Diversity alone is not enough if the underlying relevance signal is poor. Token voting supplies query-specific fine-grained relevance, while diversity prevents redundant use of the evidence budget.

## 6.5. Pruning-Boundary Analysis

The pruning boundary $P$ controls how deep the stream-time prefill goes. The paper’s observation is that shallow layers are enough for retrieval, but how shallow is too shallow?

Figure 8 sweeps the pruning boundary on OVO-Bench Backward while holding routing and evidence selection fixed. The selected $P=5$ boundary achieves the strongest EPM, HLD, and Backward average, with Backward average reaching 58.27. Increasing the boundary through $P=19$ provides no further gain.

![Figure 8 Sensitivity to the pruning boundary P on OVO-Bench Backward under the final calibrated Gate and token-vote retriever. Routing and evidence selection are held fixed across depths.](images/11.jpg)
*该图像是图8，展示了在OVO-Bench Backward数据集上，准确率(%)随剪枝边界P变化的敏感性分析。图中包含EPM、ASI、HLD及Backward Avg.四条曲线，横轴为剪枝边界P，纵轴为准确率百分比。*

This supports the central thesis: deeper stream-time prefill is unnecessary for retrieval and only increases continuous cost. At the same time, $P=1$ is not enough. A very shallow boundary saves a little latency but loses retrieval quality. The sweet spot found by the paper is a small number of layers, 4 or 5 depending on backbone.

## 6.6. Query-Time Scaling with Retained History

A natural concern with full-history indexing is whether querying becomes slower as history grows. Figure 9 tests wall-clock query latency as observed history grows from 64 to 1024 frames.

![该图像是折线图，展示了不同配置下的延迟分析。图(a)显示了查询响应延迟（Total和TTFT）；图(b)展示了选择控制中的检索和门控延迟；图(c)展示了解码延迟。横轴数值从64到1,024，纵轴为延迟（ms），对比了LC-off和LC-on两种状态。](images/12.jpg)
*该图像是折线图，展示了不同配置下的延迟分析。图(a)显示了查询响应延迟（Total和TTFT）；图(b)展示了选择控制中的检索和门控延迟；图(c)展示了解码延迟。横轴数值从64到1,024，纵轴为延迟（ms），对比了LC-off和LC-on两种状态。*

The paper reports that total query latency remains nearly unchanged as history grows, both for full-history LC-off and matched LC-on settings. The long-cluster compression keeps evidence-selection cost essentially constant. Gate and decoding latency also remain nearly invariant.

This is an important systems result. It means the shallow index does not merely reduce stream-time cost at the expense of exploding query-time retrieval cost. Query-time scaling remains controlled under the evaluated range.

## 6.7. Overall Strengths and Weaknesses of the Results

The results strongly support the efficiency argument. ShallowStream obtains a favorable operating point because it avoids full-depth stream prefill and still remains competitive on accuracy.

However, the evidence also reveals some subtleties:

* The biggest gains appear with Qwen3-VL-8B.
* LLaVA-OneVision-7B has high gate precision but low recall, which may limit retrospective retrieval.
* Backward tracing improvements are not always dramatic compared with SimpleStream.
* The evaluation is benchmark QA, not full open-world interactive deployment.
* Long-cluster compression is optional and approximate; the paper mainly demonstrates memory stabilization, not perfect long-history fidelity.

  Still, the central conclusion is well supported: shallow stream-time indexing can preserve strong performance while drastically reducing steady-state computation.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

ShallowStream proposes a depth-aware framework for streaming video understanding. Instead of running every incoming video unit through the full multimodal language model, it uses shallow layers to encode frames and build a lightweight retrieval index. At query time, it uses a query-logit gate, shallow attention scoring, token voting, diversity selection, and temporal expansion to retrieve relevant evidence, and then runs the full model only on selected historical evidence and recent context.

The paper’s main conclusion is that model depth is a major but previously underexplored source of streaming overhead. By separating shallow query-agnostic indexing from deep query-time answering, ShallowStream achieves strong performance on OVO-Bench and StreamingBench while greatly reducing per-frame prefill latency, end-to-end latency, and memory growth.

## 7.2. Limitations & Future Work

The paper does not have a formal limitations section in the provided text, but several limitations can be inferred from the method and experiments.

### 7.2.1. Dependence on Backbone Retrieval Quality

The method relies on the empirical observation that shallow layers are sufficient for retrieval. This appears true for Qwen3-VL-8B and LLaVA-OneVision-7B, but the observation may not transfer to all MLLMs. If a model’s shallow layers lack strong cross-modal grounding, retrieval quality may degrade.

A future direction is to adapt the pruning boundary per model or per query. Instead of fixed $P=5$, the system could dynamically choose how many layers to use based on confidence, query type, or video complexity.

### 7.2.2. Gate Recall Can Be Low

The query-logit gate is high-precision but may have low recall. The LLaVA-OneVision calibration shows precision above 97 percent but recall of only 44 percent. This avoids unnecessary retrieval but may miss some historical queries.

Future work could improve this with:

* Better calibration.
* Multi-label routing.
* Hierarchical gates.
* Confidence-aware fallback retrieval.
* End-to-end training of a tiny router without breaking the lightweight property.

### 7.2.3. Approximate Long-Cluster Memory

The optional long-cluster compression is useful for memory stability, but it replaces detailed units with fixed-size representatives. This may lose fine-grained evidence for very long streams. The paper notes that compression is disabled when the detailed history fits in memory, but for hours-long streams, compression becomes important.

Better cluster representations, adaptive cluster budgets, or event-aware compression could improve this component.

### 7.2.4. Benchmark Scope

The evaluation uses public video QA benchmarks. These are valuable, but real streaming assistants involve more open-ended behavior, interruptions, multi-turn dialogue, visual instructions, and safety-critical timing. Future work could evaluate on interactive or embodied environments.

### 7.2.5. Hardware and Deployment Assumptions

The latency and memory results are measured on a specific GPU, RTX 5090, with host-memory archival and selected transfer. Edge devices, automotive processors, or mobile accelerators may have different memory-transfer bottlenecks. The method is promising for real-time systems, but deployment studies under heterogeneous hardware would strengthen the claims.

## 7.3. Personal Insights & Critique

The most attractive idea in this paper is that it reframes streaming video efficiency as a **depth scheduling problem**, not only a token compression problem. Many efficient systems ask, “How few tokens should I keep?” ShallowStream asks, “For which phase of the workload should I execute which layers?” This is a systems-level insight.

The paper also makes an important conceptual distinction between:

* **Memory retention for retrieval** and **state retention for generation**.

  Traditional KV-centric methods often retain full-depth states because generation could theoretically need them. ShallowStream argues that retrieval can be done with shallow states, while full-depth generation can be recomputed on a small selected subset. This is a smart tradeoff when frames arrive continuously but queries are sparse.

The token-vote retriever is another strong contribution. Instead of summarizing each frame into one similarity score, it accumulates evidence from many tokens across shallow layers. This gives the retriever a more interpretable and localized signal. The qualitative example in Figure 7 is convincing because it shows that redundancy is a real failure mode in video retrieval. Selecting eight similar kitchen views can be worse than selecting four diverse views covering different parts of the scene.

However, some assumptions deserve scrutiny. The claim that shallow layers are sufficient for retrieval is empirically supported but not guaranteed. Retrieval may fail when the question requires compositional reasoning, temporal counting, or rare subtle events that are not salient in early layers. In such cases, a shallow retriever may not find the correct frame, and the deep answer generator will never see it. This is the classic retrieval bottleneck: the final answer is only as good as the retrieved evidence.

Another subtle issue is the routing prompt. The gate uses a fixed ten-shot prompt with options $A$ and $B$. This is elegant and training-free, but it can be brittle. Different phrasings, languages, ambiguity, or multi-intent questions may confuse the binary decision. A more robust gate might estimate evidence insufficiency from uncertainty rather than only retrospective versus current wording.

The long-cluster module is practical but approximate. It reduces memory, but it also changes the retrieval space from exact units to compressed representatives. If the system is used for forensic or safety-critical monitoring, losing fine-grained historical evidence may be unacceptable. A hybrid policy with priority events, temporal resolution, or query-conditioned unclustering might be useful.

Overall, ShallowStream is a promising framework for efficient streaming video understanding. Its main value is not just a new retrieval algorithm, but a clearer architectural principle: in streaming systems, most frames only need to be indexed, not deeply reasoned about. Full-depth reasoning should be spent selectively when a question demands evidence. If this principle transfers to other streaming domains, such as audio streams, robot sensors, or multi-sensor embodied agents, it could be broadly impactful.