# 1. Bibliographic Information

## 1.1. Title

The paper's title is **"Semantic-Aware Adaptive Visual Memory for Streaming Video Understanding"**. The central topic is a novel framework called `SAVEMem` that addresses the challenge of managing visual memory in online streaming video understanding by introducing semantic awareness into compression and adaptive retrieval scope into query answering, all without requiring model training.

## 1.2. Authors

The paper is authored by:

- **Hang Wu** (University of California, Merced) — First author and corresponding author, specializing in video understanding and multimodal AI.
- **Sherin Mary Mathews** (US Bank) — Co-author from an industry background.
- **Yujun Cai** (University of Queensland) — Corresponding author, with research in embodied AI and video understanding.
- **Ming-Hsuan Yang** (University of California, Merced) — Senior researcher known for computer vision and deep learning.
- **Yiwei Wang** (University of California, Merced) — Researcher working on multimodal learning and video understanding.

  The team spans academia (UC Merced, University of Queensland) and industry (US Bank), suggesting both theoretical rigor and practical deployment considerations.

## 1.3. Journal/Conference

The paper is published as a **preprint on arXiv** (arXiv:2605.07897), dated May 2026. It has not yet been formally accepted at a peer-reviewed venue. However, the quality of experimental validation (three benchmarks, ablation studies, efficiency analysis) and the clear methodological contribution suggest it targets top-tier venues such as CVPR, NeurIPS, or ICLR.

## 1.4. Publication Year

**2026** (May 2026).

## 1.5. Abstract

The paper tackles the challenge of **online streaming video understanding**, where a model must process continuous visual inputs and respond to user queries in real time. The core problem is that the video stream is unbounded and queries arrive at unpredictable times, making memory management critical. Existing methods compress visual tokens using only visual similarity heuristics, and retrieval is typically added after compression is finalized, making the two stages hard to coordinate. The authors propose `SAVEMem`, a **training-free dual-stage framework** that: (1) introduces semantic awareness into memory generation via a fixed pseudo-question bank, and (2) adapts retrieval scope per query using an anchor-conditioned recency gate and late interaction scoring. Applied to `Qwen2.5-VL` without any training, `SAVEMem` improves the `OVO-Bench` overall score from 52.27 to 62.69 and reduces peak GPU memory by 48% at 128 frames.

## 1.6. Original Source Link

- **arXiv page:** https://arxiv.org/abs/2605.07897
- **PDF:** https://arxiv.org/pdf/2605.07897v1
- **Code:** https://github.com/wuhang03/savemem
- **Publication status:** Preprint on arXiv (not yet peer-reviewed at a conference).

  ---

# 2. Executive Summary

## 2.1. Background & Motivation

### The Core Problem

**Online streaming video understanding** requires a model to watch a video as it unfolds (frame by frame) and answer questions that may arrive at any moment. This is fundamentally different from **offline video question answering**, where the entire video is available before the model processes it.

The key challenge is **memory management**:
- The video stream is **unbounded** — it could last hours or days.
- The model has a **finite memory budget** (e.g., GPU memory is limited).
- Queries arrive at **unpredictable times** and may ask about the present ("What is happening now?") or the distant past ("What did the person do 10 minutes ago?").

  This creates a coupled difficulty: the model must decide **what to keep, what to discard, and how to retrieve** — all without knowing when or what the query will be.

### Gaps in Prior Research

The authors identify two specific gaps:

1. **Compression decisions lack semantic awareness.** Existing methods like `FluxMem` use **visual similarity** (e.g., cosine similarity between neighboring frame tokens) to decide which tokens to keep or discard. However, two visually similar tokens may have very different **semantic importance** — one might contain a critical event (e.g., a person picking up a knife) while the other is redundant background. Visual similarity alone cannot distinguish these cases.

2. **Retrieval and compression are decoupled and hard to coordinate.** Methods like `ReKV` and `LiveVLM` add retrieval at the **KV-cache level** after compression is already finalized. This makes the two stages operate on different representations and prevents them from being jointly optimized. Additionally, many retrieval methods require **fine-tuning**, which contradicts the goal of a plug-and-play solution.

### The Innovative Idea

`SAVEMem` introduces a **semantic prior** into compression (via a fixed pseudo-question bank that scores tokens by semantic salience) and makes retrieval **adaptive per query** (via an anchor-conditioned recency gate that dynamically decides whether to search short-term, mid-term, or long-term memory). Both stages share a single scoring mechanism (`MaxSim`), enabling coordination without training.

## 2.2. Main Contributions / Findings

1. **`SAVEMem` framework:** A training-free, dual-stage architecture that (a) builds a three-tier streaming memory with semantic-aware compression and (b) performs query-aware adaptive retrieval.

2. **Consistent benchmark improvements:** Applied to `Qwen2.5-VL` without training, `SAVEMem` improves `OVO-Bench` from 52.27 to 62.69 (7B model) and 52.23 to 57.34 (3B model), outperforming training-free competitors like `FluxMem` and `HERMES`, and even matching or exceeding some training-based methods.

3. **Efficiency gains:** Sub-linear token growth with respect to video length and 48% reduction in peak GPU memory at 128 frames compared to the backbone model.

   ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### Multimodal Large Language Models (MLLMs)

An **MLLM** is a model that can process both text and visual inputs simultaneously. A typical MLLM consists of three components:

- **Visual Encoder:** Converts raw image/video frames into a sequence of **visual tokens** (numerical vectors). For example, `Qwen2.5-VL` processes each frame into a grid of tokens.
- **Modality Projector:** Maps visual tokens into the same representation space as text tokens, so the language model can "understand" them.
- **Large Language Model (LLM):** Takes the combined sequence of visual and text tokens and generates a natural language answer.

  In this paper, the backbone MLLM is `Qwen2.5-VL-7B-Instruct`, which uses a `ViT` (Vision Transformer) encoder followed by a language model decoder.

### Visual Tokens

When a frame is processed by the visual encoder, it is divided into patches (like a grid), and each patch becomes a **visual token** — a vector of fixed dimension (e.g., 512-dimensional). A single frame at 28×28 resolution yields $512 \times 28 \times 28$ visual tokens (as stated in the implementation details, though this likely refers to the hidden dimension being 512 and spatial resolution being 28×28, yielding $28 \times 28 = 784$ tokens per frame with 512 dimensions each).

### Streaming Video Understanding vs. Offline

- **Offline:** The entire video is available before processing. The model can use **bidirectional attention** (each token can attend to all other tokens, past and future) and global pooling.
- **Streaming/Online:** Frames arrive one by one. The model can only access frames up to the current time $t$ (causal constraint). This is more realistic for applications like autonomous driving or smart glasses.

### KV-Cache (Key-Value Cache)

In a transformer-based LLM, during the **prefill** phase (processing the input sequence), each layer computes **Key** and **Value** matrices from the input tokens. These are cached so that during the **decode** phase (generating output token by token), the model doesn't need to recompute them. The **KV-cache** is the collection of all these cached Key and Value tensors across layers.

In streaming video, the KV-cache grows linearly with the number of frames processed, which is problematic. Methods like `ReKV` store and retrieve KV-cache entries; `SAVEMem` instead operates on **visual tokens** (hidden states) before they enter the LLM, which is more memory-efficient.

### Late Interaction (ColBERT-style)

**Late interaction** is a retrieval technique originally proposed in `ColBERT` (Khattab & Zaharia, 2020). Instead of compressing all query and document tokens into a single vector (early interaction / bi-encoder), late interaction keeps **all token-level representations** and computes similarity at the token level:

- For each token in the document, find the **maximum** similarity with any token in the query (called `MaxSim`).
- Then **average** these maxima across all document tokens.

  This is more expressive than single-vector similarity because it allows different parts of the query to match different parts of the document, but it is more expensive than early interaction. `SAVEMem` adapts this mechanism for visual token retrieval.

### Exponential Moving Average (EMA)

An **EMA** is a way to compute a running average that gives more weight to recent observations. For a sequence of values $x_1, x_2, \ldots, x_t$, the EMA at time $t$ is:

$$
\text{EMA}_t = \alpha \cdot x_t + (1 - \alpha) \cdot \text{EMA}_{t-1}
$$

where $\alpha \in (0, 1)$ controls how much weight recent values get. In `SAVEMem`, EMA is used to track the typical affinity between queries and the short-term memory, enabling an adaptive gate that doesn't require a fixed threshold.

## 3.2. Previous Works

### FluxMem (Xie et al., CVPR 2026)

`FluxMem` is a strong training-free baseline that uses a **hierarchical memory** with **adaptive Otsu-based thresholds** for token pruning. `Otsu's method` is a classic image segmentation technique that finds the optimal threshold to separate two classes (foreground/background) by minimizing intra-class variance. `FluxMem` adapts this to decide which tokens to keep based on visual similarity distributions. The key limitation: decisions are based purely on visual similarity, not semantic content.

### ReKV (Di et al., ICLR 2025)

`ReKV` operates at the **KV-cache level**: during encoding, all KV entries are stored; at query time, relevant KV entries are retrieved by comparing query embeddings with stored keys. This requires storing the full KV-cache, which grows linearly with video length — not memory-bounded.

### LiveVLM (Ning et al., 2025)

`LiveVLM` separates short-term and long-term memory and performs online retrieval from compressed KV-caches. It uses attention-based pruning for compression but does not incorporate semantic signals into the compression decision.

### StreamMem (Yang et al., 2025)

`StreamMem` maintains a bounded memory by continuously re-compressing all stored KV entries together with new ones at each step. It uses **chat template tokens** as a generic proxy signal (compliant with the query-agnostic constraint) to guide compression. This is the closest predecessor to `SAVEMem`'s pseudo-question bank idea.

### SimpleStream (Shen et al., 2026)

`SimpleStream` shows that feeding only the last $N$ frames to an off-the-shelf VLM is already competitive on many benchmarks. This exposes a **perception-memory trade-off**: recent frames are sufficient for present-oriented queries, but distant-past queries require memory. `SAVEMem`'s recency gate directly addresses this trade-off by adapting retrieval scope per query.

### HERMES (Zhang et al., 2026)

`HERMES` uses the KV-cache as hierarchical memory for streaming video, with different cache sizes (4K, 6K) controlling the memory budget. It's a training-free method that operates at the KV-cache level.

### StreamForest (Zeng et al., NeurIPS 2025)

`StreamForest` maintains a **persistent event memory** for efficient online video understanding, requiring training. It achieves 56.61 on `OVO-Bench` with a 7B model.

## 3.3. Technological Evolution

The field of streaming video understanding has evolved through roughly four generations:

1. **Generation 1 — Naive frame accumulation:** Feed all frames to an offline VLM. Fails due to memory explosion.
2. **Generation 2 — Visual token compression:** Compress tokens before they enter the LLM (e.g., `ToMe`, `FluxMem`). Uses visual similarity heuristics.
3. **Generation 3 — KV-cache management:** Store and retrieve KV entries at inference (e.g., `ReKV`, `LiveVLM`, `StreamMem`). Operates at a different representation level.
4. **Generation 4 — Unified semantic-aware frameworks (this paper):** `SAVEMem` bridges generations 2 and 3 by (a) injecting semantic priors into token-level compression and (b) performing query-aware retrieval over the compressed tokens, all training-free.

## 3.4. Differentiation Analysis

| Aspect | FluxMem | ReKV/LiveVLM | StreamMem | SAVEMem |
|--------|---------|--------------|-----------|---------|
| **Compression signal** | Visual similarity (Otsu threshold) | Attention scores | Chat template tokens | Pseudo-question bank (semantic prior) |
| **Retrieval level** | None (pure compression) | KV-cache entries | KV-cache entries | Visual tokens (hidden states) |
| **Query-awareness in compression** | No | No | Partial (proxy tokens) | No (query-agnostic by design) |
| **Adaptive retrieval scope** | No | Fixed | Fixed | Yes (recency gate) |
| **Training required** | No | Some fine-tuning | No | No |
| **Stage coordination** | Single stage | Two stages (disconnected) | Two stages (disconnected) | Two stages (shared MaxSim primitive) |

The core innovation of `SAVEMem` is: (1) using a **semantic prior** (pseudo-question bank) rather than visual similarity to guide compression, and (2) an **adaptive retrieval scope** that adjusts per query based on temporal target, with both stages sharing a unified scoring mechanism.

---

# 4. Methodology

## 4.1. Problem Formulation

### Task Definition

The paper studies **online streaming video question answering (StreamingVQA)**. Formally, given a continuous video stream $V = \{v_t\}_{t=1}^{\infty}$ and a natural-language query $q$ issued at timestamp $T$, the model must produce an answer:

$$
a = f \big (q, \mathcal {V} _ {[ 0, T ]} \big), \quad \mathcal {V} _ {[ 0, T ]} = \{v _ {t} \} _ {t = 1} ^ {T}.
$$

**Symbol explanation:**
- $V = \{v_t\}_{t=1}^{\infty}$: the infinite video stream, where $v_t$ is the frame at time $t$.
- $q$: the user's natural-language query.
- $T$: the timestamp at which the query arrives.
- $\mathcal{V}_{[0,T]} = \{v_t\}_{t=1}^{T}$: the observed prefix of frames (all frames up to and including time $T$).
- $f$: the model function that maps (query, observed frames) to an answer.

### Three Streaming Constraints

The problem is defined by three constraints:

- **(C1) No future access:** The model cannot use any frame $v_t$ where $t > T$. This enforces causality.
- **(C2) Query-agnostic encoding:** All memory construction must proceed **without** conditioning on $q$. Fixed surrogate signals (like the pseudo-question bank) are compliant because they carry no information about the actual query.
- **(C3) Bounded memory:** Total memory is capped at a constant $B$ independent of video length.

### Two-Phase Paradigm

All methods satisfying C1–C3 follow a **two-phase design**:
1. **Encoding phase** (as frames arrive, $t \leq T$): Build a compact visual memory in a query-agnostic manner.
2. **Inference phase** (at $t = T$ when query arrives): Retrieve relevant entries conditioned on $q$.

## 4.2. System Overview

`SAVEMem` is a **dual-stage framework** that decouples these two phases:

- **Stage 1 (Query-agnostic):** Builds a three-tier streaming memory online using semantic priors from a pseudo-question bank.
- **Stage 2 (Query-aware):** Performs adaptive retrieval over the built memory, with a recency gate and late interaction scoring.

  The following figure (Figure 2 from the original paper) shows the complete framework architecture:

  ![Figure 2 Framework of SAVEMem. Stage 1 builds a three-tier streaming memory query-agnostically through a Recency Anchor, Temporal Semantic Pruning, and Spatial Semantic Selection guided by a pseudo-question prior; Stage 2 retrieves query-relevant frames query-awarely via an anchor-conditioned recency gate and late interaction between query and memory tokens.](images/4.jpg)
  *该图像是SAVEMem框架示意图，分为两阶段。第一阶段为流式记忆生成，通过伪问题引导，利用近期锚点、时间语义剪枝和空间语义选择构建三级记忆。第二阶段为自适应记忆检索，基于锚点的近期门控机制，结合查询与记忆的晚期交互，从短、中、长期记忆中检索相关帧以生成答案。*

## 4.3. Stage 1: Streaming Memory Generation (Query-Agnostic)

### 4.3.1. Query-Agnostic Semantic Prior

**Motivation:** Visual similarity identifies redundant tokens (tokens whose neighbors are similar can be safely removed), but it cannot distinguish between a token containing a critical event and a visually similar token containing unimportant background. To inject semantic importance without knowing the actual query, `SAVEMem` scores each visual token against a **fixed pseudo-question bank**.

The pseudo-question bank $Q$ consists of five generic probes:

```python
_PSEUDO_QUESTIONS = (
    "What objects are visible in the scene?",
    "How many items or people can be seen?",
    "What actions or events are happening?",
    "What has changed in the scene?",
    "Describe the spatial arrangement of objects.",
)
```

These cover the main semantic axes commonly queried in streaming video: object presence, counting, action/event occurrence, scene change, and spatial layout.

For each visual token $v$, the **semantic salience score** is computed via `MaxSim`:

$$
s (v) = \max _ {q \in Q} \cos (v, q).
$$

**Symbol explanation:**
- $v$: a single visual token (a vector in the hidden representation space of the vision encoder).
- $Q$: the fixed set of pseudo-question token embeddings.
- $q \in Q$: one pseudo-question token (after encoding through the same tokenizer/projector).
- $\cos(v, q)$: cosine similarity between the visual token vector and the pseudo-question token vector, computed as $\frac{v \cdot q}{\|v\| \cdot \|q\|}$.
- $\max_{q \in Q}$: take the maximum over all pseudo-questions, capturing whether the token aligns with **at least one** semantic axis.
- `s(v)`: the resulting scalar salience score for token $v$. Higher values mean the token is semantically important (matches at least one common query intent).

**Design choices:**
- The bank is instantiated **once** at model load and shared across all videos and queries.
- Each `s(v)` is computed **once per token** at encoding time and **reused** across every subsequent tier transition.
- The prior adds only **one `MaxSim` operation per frame** to the streaming cost (negligible overhead).
- This is compliant with constraint C2 because the pseudo-questions are fixed and carry no information about the actual query $q$.

### 4.3.2. Three-Tier Memory Architecture

The memory is organized into three tiers with different temporal granularities:

1. **$\mathcal{M}_{\text{short}}$ (Short-term / Recency Anchor):** A **FIFO (First-In-First-Out) buffer** of the most recent $S$ frames (default $S = 4$). Tokens are preserved in **full fidelity** — no compression occurs here. This anchors the model's perception of the present moment.

2. **$\mathcal{M}_{\text{mid}}$ (Mid-term):** Holds up to $M$ frames (default $M = 16$). When $\mathcal{M}_{\text{short}}$ overflows, the oldest frame is evicted to $\mathcal{M}_{\text{mid}}$ via **Temporal Semantic Pruning**.

3. **$\mathcal{M}_{\text{long}}$ (Long-term):** Stores frames evicted from $\mathcal{M}_{\text{mid}}$ via **Spatial Semantic Selection**. Subject to a global token budget $B$ (default $B = 2048$) enforced by **Selective Forgetting**.

   The data flow is:

$$
\text{New frame} \xrightarrow{\text{encode}} \mathcal{M}_{\text{short}} \xrightarrow{\text{overflow}} \mathcal{M}_{\text{mid}} \xrightarrow{\text{overflow}} \mathcal{M}_{\text{long}} \xrightarrow{\text{budget exceeded}} \text{discard lowest-}s(v)\text{ tokens}
$$

### 4.3.3. Temporal Semantic Pruning (Short → Mid Transition)

When $\mathcal{M}_{\text{short}}$ exceeds capacity $S$, the oldest frame is evicted to $\mathcal{M}_{\text{mid}}$ via **Temporal Semantic Pruning**.

**Procedure:**
- For the evicted frame, examine each token and determine if it is **well-represented by its temporal neighbors** (tokens in adjacent frames that are visually similar).
- Tokens that are redundant given temporal neighbors are **removed** (they contribute no new information).
- Tokens with **high `s(v)`** (semantically salient) are **spared** regardless of temporal redundancy.
- Tokens at **scene boundaries** (detected by large visual discontinuities between frames) are also spared.

  This augments the visual-similarity-based baseline (as in `FluxMem`) with the semantic prior as an **additional retention criterion**: a token is kept if it is either (a) temporally non-redundant, or (b) semantically salient, or (c) at a scene boundary.

### 4.3.4. Spatial Semantic Selection (Mid → Long Transition)

When $\mathcal{M}_{\text{mid}}$ exceeds capacity $M$, the oldest frame is evicted to $\mathcal{M}_{\text{long}}$ via **Spatial Semantic Selection**.

**Procedure:**
- **Spatial coverage** is treated as a **hard constraint**: tokens must remain spatially dispersed across the frame (no two retained tokens should be adjacent in the spatial grid).
- **Within** the constraint of spatial dispersion, `s(v)` is used as the **ranking criterion**: among tokens at similar spatial positions, the one with higher semantic salience is retained.
- This ensures that retained tokens in $\mathcal{M}_{\text{long}}$ are both **spatially informative** (covering different regions of the frame) and **semantically important** (aligned with queryable content).

### 4.3.5. Selective Forgetting (Global Budget Enforcement)

Beyond per-tier capacities, a **global token budget** $B$ must be maintained. After each frame addition:

- If $\text{NumTokens}(\mathcal{M}_{\text{short}} \cup \mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}) > B$, the **lowest-scoring tokens** (by `s(v)`) in $\mathcal{M}_{\text{long}}$ are evicted until the budget is restored.

  This yields an **$O(1)$ memory footprint** independent of video length — a critical property for deployment on commodity GPUs.

**Important design note:** All retained tokens carry their **original hidden states** throughout the hierarchy. No synthetic or averaged representation is introduced. This means the LLM sees the same token embeddings it would have seen without compression, just with fewer tokens.

### 4.3.6. Algorithm Summary (Stage 1)

The following is the pseudocode for Stage 1 as presented in the paper (Algorithm 1, lines 1–8):

```
Require: streaming frames {f_t}, pseudo-question Q, tier capacities S, M, token budget B

for each incoming frame f_t do:
    1. Encode f_t → V_t (visual tokens)
    2. Compute s_t ← MaxSim(V_t, Q) for each token
    3. Append (V_t, s_t) to M_short
    4. if |M_short| > S: evict oldest to M_mid via TEMPORAL SEMANTIC PRUNE
    5. if |M_mid| > M: evict oldest to M_long via SPATIAL SEMANTIC SELECT
    6. while NumTokens(M_short ∪ M_mid ∪ M_long) > B:
       discard the lowest-s token in M_long
    end while
end for
```

## 4.4. Stage 2: Adaptive Memory Retrieval (Query-Aware)

### 4.4.1. Anchor-Conditioned Recency Gate

**Motivation:** Streaming queries differ in temporal target. Some refer to the most recent context (e.g., "What is the person doing now?"), while others probe distant past events (e.g., "What did the person do 10 minutes ago?"). The `recency gate` determines whether the aged tiers ($\mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$) need to be consulted at all.

**Procedure:**

Upon query arrival at $t = T$:

1. Compute the **affinity** between the query $q$ and the recency anchor $\mathcal{M}_{\text{short}}$:
   $$
\text{affinity} = \text{MaxSim}(\mathcal{M}_{\text{short}}, q)
$$

This is the maximum cosine similarity between any token in $\mathcal{M}_{\text{short}}$ and any token in the query $q$.

2. Compare this against a **running statistic** (EMA) of past affinities accumulated during streaming:
   $$
\text{if } \text{affinity} \geq \rho \cdot \overline{\sigma}_{\text{short}}^{\text{ema}} \text{ then return } \mathcal{M}_{\text{short}} \text{ directly (bypass aged-tier retrieval)}
$$

**Symbol explanation:**
- $\rho$: a task-dependent hyperparameter (the "gate ratio"). Set to $\rho = 0.1$ for real-time queries (easy to pass the gate, so short-term is usually sufficient) and $\rho = 2.0$ for backward queries (harder to pass, forcing retrieval from aged tiers).
- $\overline{\sigma}_{\text{short}}^{\text{ema}}$: the exponential moving average of past query-anchor affinities. This is computed online during streaming as a running estimate of "typical" affinity levels for this video.
- $\rho \cdot \overline{\sigma}_{\text{short}}^{\text{ema}}$: the adaptive threshold. A higher $\rho$ makes it harder for the gate to be satisfied, forcing more queries to consult the aged tiers.

  **Why EMA instead of a fixed threshold?** A fixed threshold would not adapt to the specific content and distribution of affinities in each video. By calibrating against the anchor's own history, the gate is **self-adapting**: if a video has consistently high affinity between queries and recent frames (e.g., repetitive scenes), the gate will naturally favor short-term retrieval; if affinities are low (e.g., rapidly changing scenes), the gate will more often trigger retrieval from aged tiers.

### 4.4.2. Query-Aware Late Interaction

**When the gate routes the query to the aged tiers**, the following scoring is performed.

The query $q$ is encoded with the **same tokenizer** used for the pseudo-question bank in Stage 1, so query tokens and visual hidden states already lie in a **shared representation space** — no additional projection or encoding pass is needed.

For each candidate frame $g \in \mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$, compute the **frame-level relevance score** via ColBERT-style late interaction:

$$
\sigma (g) = \frac {1}{| g |} \sum_ {i = 1} ^ {| g |} \max _ {q _ {j} \in q} \cos \left(g _ {i}, q _ {j}\right).
$$

**Symbol explanation:**
- $g$: a candidate frame in the aged memory tiers.
- $|g|$: the number of visual tokens in frame $g$ (after compression in Stage 1).
- $g_i$: the $i$-th visual token (vector) in frame $g$.
- $q_j$: the $j$-th query token (vector) from the encoded query $q$.
- $\cos(g_i, q_j)$: cosine similarity between visual token $g_i$ and query token $q_j$.
- $\max_{q_j \in q}$: for each visual token, find the query token that is most similar to it. This captures the best "match" between each visual element and the query.
- $\frac{1}{|g|} \sum_{i=1}^{|g|}$: average these per-token maxima across all tokens in the frame. This gives the frame-level relevance score.

  **Why this design?** The decision (which frames to retrieve) is made at **frame level**, while the evidence is aggregated from **token level**. This matches:
- The granularity at which Stage 1 operates on visual redundancy (per-token decisions).
- The granularity at which queries typically refer to events (frame-spanning, but evidence distributed across multiple tokens within a frame).

  **Reusing the `MaxSim` primitive** across both stages means that query-agnostic compression and query-aware retrieval share a **single scoring mechanism**, enabling coordination without joint training.

### 4.4.3. Adaptive Retrieval with Anchor Preservation

After computing $\sigma(g)$ for all candidate frames in $\mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$:

1. **Rank** frames by $\sigma(\cdot)$ in descending order.
2. **Select top-$K$** frames as the retrieved set $R$.
3. **The size $K$ adapts to score dispersion:**
   - If scores are **well-separated** (large gap between top scores and the rest): few frames are clearly relevant → aggressive filtering (small $K$).
   - If scores are **tightly clustered** (many frames have similar relevance): evidence is diffuse → keep more candidates (larger $K$). This is useful for counting or coverage-style queries where signal is spread across many frames.
4. **The recency anchor $\mathcal{M}_{\text{short}}$ is appended unconditionally**, yielding the final retrieved set:
   $$
\mathcal{M}^{\star} = \mathcal{M}_{\text{short}} \cup R
$$

This asymmetry reflects the design split: the anchor holds recent input at full fidelity and covers present-oriented queries, whereas the aged tiers span a long history where most frames are irrelevant to any given query.

## 4.5. Complete Pipeline Summary

The following figure (Figure 1 from the original paper) provides an overview of the complete `SAVEMem` pipeline and its performance gains:

![该图像是展示SAVEMem性能提升的柱状图。图表对比了Qwen2.5VL-3B/7B模型及其与SAVEMem结合后的准确率，涵盖OVO-Bench、StreamingBench和ODV-Bench等基准测试。结果显示集成SAVEMem后，各场景准确率均有显著提升，例如在OVO-Bench Real-time上提升了25.1%。](images/1.jpg)
*该图像是展示SAVEMem性能提升的柱状图。图表对比了Qwen2.5VL-3B/7B模型及其与SAVEMem结合后的准确率，涵盖OVO-Bench、StreamingBench和ODV-Bench等基准测试。结果显示集成SAVEMem后，各场景准确率均有显著提升，例如在OVO-Bench Real-time上提升了25.1%。*

![Figure 1 Overview of SAVEMem. A two-stage pipeline decouples query-agnostic semantic memory generation from query-aware retrieval, yielding consistent gains over Qwen2.5-VL backbones across multiple streaming benchmarks.](images/3.jpg)
*该图像是SAVEMem框架的可视化示意图，展示了三层流式记忆结构。图中将视频帧按时间跨度分为长期、中期和短期三个层级，并演示了针对特定查询（如“准备调料”）从长期记忆中选择性遗忘无关内容、检索相关候选帧的过程，体现了语义感知的自适应记忆管理机制。*

The two-stage pipeline operates as follows:
1. Frames arrive sequentially → Stage 1 builds three-tier memory with semantic priors (query-agnostic).
2. Query arrives at time $T$ → Stage 2 first checks the recency gate, then performs late-interaction retrieval over aged tiers (query-aware).
3. Retrieved frames $\mathcal{M}^{\star}$ are fed to the frozen MLLM for answer generation.

   ---

# 5. Experimental Setup

## 5.1. Datasets

### OVO-Bench (Niu et al., CVPR 2025)

`OVO-Bench` ("How Far is your Video-LLMs from Real-world Online Video Understanding?") is a benchmark specifically designed for streaming video understanding. The authors use two subsets:

- **Real-Time Visual Perception (837 QA pairs, 6 tasks):** Tests perception at the current timestamp.
  - **OCR** (Optical Character Recognition): Reading text visible in the current frame.
  - **ACR** (Action Recognition): Identifying the action being performed right now.
  - **ATR** (Attribute Recognition): Recognizing object attributes (color, shape, etc.).
  - **STU** (Spatial Understanding): Understanding spatial relationships between objects.
  - **FPD** (Future Prediction): Predicting what will happen next.
  - **OJR** (Object Recognition): Identifying objects in the scene.

- **Backward Tracing (631 QA pairs, 3 tasks):** Requires the model to trace back to past events.
  - **EPM** (Episodic Memory): Recalling specific past events.
  - **ASI** (Action Sequence Identification): Identifying the order of past actions.
  - **HLD** (Hallucination Detection): Correctly refusing to answer about events that did not occur.

### StreamingBench (Lin et al., 2024)

The authors use the **Real-Time Visual Understanding subset** with 2,500 QA pairs, which evaluates the perception of visual changes in streaming inputs.

### ODV-Bench (Zeng et al., NeurIPS 2025)

A benchmark for **online streaming video understanding in autonomous driving**, with two subsets:
- **Static:** Fine-grained object and action recognition, spatial relation description.
- **Dynamic:** Trajectory prediction and risk event assessment.

  **Why these datasets?** Together, they cover the full spectrum of streaming queries: present-oriented (Real-Time Perception), past-oriented (Backward Tracing), and domain-specific (autonomous driving). This tests both the compression quality (can we preserve relevant details?) and retrieval quality (can we find the right frames?).

## 5.2. Evaluation Metrics

The paper uses **accuracy** as the evaluation metric across all benchmarks, reported as percentages.

### Accuracy

**Conceptual Definition:** The proportion of correctly answered questions out of the total number of questions in a subset. This is the standard metric for question-answering benchmarks.

**Mathematical Formula:**

$$
\text{Accuracy} = \frac{\text{Number of correct answers}}{\text{Total number of questions}} \times 100\%
$$

**Symbol explanation:**
- "Correct answers": Model responses that match the ground-truth answer (determined by exact match or LLM-based judgment, depending on the benchmark's protocol).
- "Total number of questions": The size of the evaluation subset (e.g., 837 for Real-Time Visual Perception).

### Overall Score

The "Overall" column in Table 1 is the **unweighted mean** of the Real-Time Visual Perception average and the Backward Tracing average:

$$
\text{Overall} = \frac{\text{Avg.}_{\text{rt.}} + \text{Avg.}_{\text{bw.}}}{2}
$$

## 5.3. Baselines

The paper compares against three categories:

1. **Proprietary Models:** `Gemini 1.5 Pro`, `GPT-4o` — closed-source, large-scale models with access to much more compute.
2. **Open-source Offline MLLMs:** `LLaVA-Video`, `Qwen2-VL`, `InternVL2`, `LongVU` — models designed for offline (full-video) processing, repurposed for streaming evaluation.
3. **Open-source Online MLLMs:**
   - **Training-based:** `VideoLLM-Online`, `Dispider`, `Flash-VStream`, `ViSpeak`, `ThinkStream`, `TimeChat-Online`, `StreamForest`.
   - **Training-free:** `Qwen2.5-VL` (backbone), `FluxMem`, `HERMES`.

     `SAVEMem` is compared within the **training-free** category (its primary claim) and also benchmarked against training-based methods to demonstrate competitiveness.

## 5.4. Implementation Details

- **Backbone:** `Qwen2.5-VL-7B-Instruct` (frozen, no training).
- **Frame sampling:** 1 FPS, up to 256 frames.
- **Visual token budget per frame:** $512 \times 28 \times 28$ (i.e., 28×28 spatial grid with 512-dimensional hidden states).
- **Stage 1 configuration:**
  - Recency anchor capacity: $S = 4$ frames.
  - Mid-term tier capacity: $M = 16$ frames.
  - Global token budget: $B = 2048$.
- **Stage 2 configuration:**
  - Recency-gate ratio: $\rho = 0.1$ (real-time queries), $\rho = 2.0$ (backward queries).
  - Retrieval budget $K$: adapts based on score dispersion.
- **Hardware:** Single NVIDIA GPU.

  ---

# 6. Results & Analysis

## 6.1. Core Results on OVO-Bench

The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Size</th>
<th rowspan="2">Frames</th>
<th colspan="7">Real-Time Visual Perception</th>
<th colspan="4">Backward Tracing</th>
<th rowspan="2">Overall</th>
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
<tr><td colspan="15"><b>Proprietary Models</b></td></tr>
<tr><td>Gemini 1.5 Pro [29]</td><td>-</td><td>1 fps</td><td>85.91</td><td>66.97</td><td>79.31</td><td>58.43</td><td>63.37</td><td>61.96</td><td>69.32</td><td>58.59</td><td>76.35</td><td>52.64</td><td>62.54</td><td>65.93</td></tr>
<tr><td>GPT-4o [11]</td><td>-</td><td>64</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>62.60</td></tr>
<tr><td colspan="15"><b>Open-source Offline MLLMs</b></td></tr>
<tr><td>LLaVA-Video [46]</td><td>7B</td><td>64</td><td>69.80</td><td>59.63</td><td>66.38</td><td>50.56</td><td>72.28</td><td>61.41</td><td>63.34</td><td>51.18</td><td>64.19</td><td>9.68</td><td>41.68</td><td>52.51</td></tr>
<tr><td>Qwen2-VL [33]</td><td>7B</td><td>64</td><td>69.13</td><td>53.21</td><td>63.79</td><td>50.56</td><td>66.34</td><td>60.87</td><td>60.65</td><td>44.44</td><td>66.89</td><td>34.41</td><td>48.58</td><td>54.61</td></tr>
<tr><td>InternVL2 [5]</td><td>8B</td><td>64</td><td>68.46</td><td>58.72</td><td>68.97</td><td>44.94</td><td>67.33</td><td>55.98</td><td>60.73</td><td>43.10</td><td>61.49</td><td>27.41</td><td>44.00</td><td>52.36</td></tr>
<tr><td>LongVU [26]</td><td>7B</td><td>1 fps</td><td>55.70</td><td>49.54</td><td>59.48</td><td>48.31</td><td>68.32</td><td>63.04</td><td>57.40</td><td>43.10</td><td>66.22</td><td>9.14</td><td>39.49</td><td>48.45</td></tr>
<tr><td colspan="15"><b>Open-source Online MLLMs (Training-Based)</b></td></tr>
<tr><td>VideoLLM-Online [3] [CVPR 2024]</td><td>8B</td><td>2 fps</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td>19.26</td></tr>
<tr><td>Dispider [25] [CVPR 2025]</td><td>7B</td><td>1 fps</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>45.30</td></tr>
<tr><td>Flash-VStream [43] [ICCV 2025]</td><td>7B</td><td>1 fps</td><td>25.50</td><td>32.11</td><td>29.31</td><td>33.71</td><td>29.70</td><td>28.80</td><td>29.86</td><td>36.36</td><td>33.78</td><td>5.91</td><td>25.35</td><td>27.61</td></tr>
<tr><td>ViSpeak [8] [ICCV 2025]</td><td>7B</td><td>1 fps</td><td>75.20</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.30</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>61.91</td></tr>
<tr><td>ThinkStream [17]</td><td>3B</td><td>1 fps</td><td>85.23</td><td>64.22</td><td>69.83</td><td>49.44</td><td>69.31</td><td>64.13</td><td>67.03</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.30</td><td>59.66</td></tr>
<tr><td>TimeChat-Online [40] [ACM MM 2025]</td><td>7B</td><td>1 fps</td><td>75.20</td><td>46.80</td><td>70.70</td><td>47.80</td><td>69.30</td><td>61.40</td><td>61.90</td><td>55.90</td><td>59.50</td><td>9.70</td><td>41.70</td><td>51.80</td></tr>
<tr><td>StreamForest [41] [NeurIPS 2025]</td><td>7B</td><td>1 fps</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.02</td><td>56.61</td></tr>
<tr><td colspan="15"><b>Open-source Online MLLMs (Training-Free)</b></td></tr>
<tr><td>Qwen2.5-VL-3B [1]</td><td>3B</td><td>1 fps</td><td>77.18</td><td>52.29</td><td>68.97</td><td>41.01</td><td>67.33</td><td>60.87</td><td>61.27</td><td>49.83</td><td>53.38</td><td>26.34</td><td>43.18</td><td>52.23</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>3B</td><td>1 fps</td><td>89.26</td><td>68.81</td><td>73.28</td><td>55.62</td><td>64.36</td><td>69.57</td><td>70.15</td><td>47.81</td><td>56.76</td><td>29.03</td><td>44.53</td><td>57.34 (+5.12)</td></tr>
<tr><td>Qwen2.5-VL-7B [1]</td><td>7B</td><td>1 fps</td><td>67.79</td><td>55.05</td><td>67.24</td><td>42.13</td><td>66.34</td><td>60.87</td><td>59.90</td><td>51.52</td><td>58.78</td><td>23.66</td><td>44.65</td><td>52.27</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>7B</td><td>1 fps</td><td>91.95</td><td>68.81</td><td>81.03</td><td>65.73</td><td>70.30</td><td>71.74</td><td>74.93</td><td>50.84</td><td>62.84</td><td>37.63</td><td>50.44</td><td>62.69 (+10.41)</td></tr>
</tbody>
</table>

**Analysis:**

- On the **7B model**, `SAVEMem` achieves an overall score of **62.69**, which:
  - Surpasses all training-free competitors (`FluxMem` at 57.22, `HERMES` at 58.26/59.20).
  - Exceeds most training-based methods (`StreamForest` at 56.61, `ThinkStream` at 59.66).
  - Rivals `ViSpeak` (61.91, training-based) and approaches proprietary models (`Gemini 1.5 Pro` at 65.93).
  - Represents a **+10.41 point improvement** over the raw backbone.

- On the **3B model**, gains are smaller (+5.12) but still significant, suggesting the method scales with model capacity.

- **Real-Time Visual Perception** shows the largest gains: OCR jumps from 67.79 → 91.95 (+24.16), STU from 42.13 → 65.73 (+23.60), ATR from 67.24 → 81.03 (+13.79). These tasks depend on **fine-grained visual details** preserved by the semantic prior during compression.

- **Backward Tracing** shows more modest but consistent gains: HLD improves by 13.97 (23.66 → 37.63), reflecting the role of query-aware retrieval in limiting exposure to irrelevant evidence (reducing hallucinations).

- **Episodic Memory (EPM)** shows a small decrease on both backbones (51.52 → 50.84 on 7B). The authors attribute this to the bounded-memory trade-off: target episodes visually dissimilar to the query may receive low relevance scores under late interaction.

### Training-Free Comparison (Table 2)

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Frames</th>
<th colspan="7">Real-Time Visual Perception</th>
<th colspan="4">Backward Tracing</th>
<th rowspan="2">Overall</th>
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
<tr><td colspan="14"><b>Backbone: Qwen2.5-VL-3B</b></td></tr>
<tr><td>Qwen2.5-VL-3B [1]</td><td>1 fps</td><td>77.18</td><td>52.29</td><td>68.97</td><td>41.01</td><td>67.33</td><td>60.87</td><td>61.27</td><td>49.83</td><td>53.38</td><td>26.34</td><td>43.18</td><td>52.23</td></tr>
<tr><td>+ FluxMem [37] [CVPR 2026]</td><td>1 fps</td><td>83.22</td><td>56.88</td><td>67.24</td><td>47.75</td><td>68.32</td><td>63.59</td><td>64.50</td><td>47.47</td><td>54.73</td><td>24.19</td><td>42.13</td><td>53.31</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>1 fps</td><td>89.26</td><td>68.81</td><td>73.28</td><td>55.62</td><td>64.36</td><td>69.57</td><td>70.15</td><td>47.81</td><td>56.76</td><td>29.03</td><td>44.53</td><td>57.34</td></tr>
<tr><td colspan="14"><b>Backbone: Qwen2.5-VL-7B</b></td></tr>
<tr><td>Qwen2.5-VL-7B [1]</td><td>1 fps</td><td>67.79</td><td>55.05</td><td>67.24</td><td>42.13</td><td>66.34</td><td>60.87</td><td>59.90</td><td>51.52</td><td>58.78</td><td>23.66</td><td>44.65</td><td>52.27</td></tr>
<tr><td>+ HERMES (6K) [44]</td><td>0.5 fps</td><td>85.91</td><td>60.55</td><td>74.14</td><td>52.81</td><td>70.30</td><td>66.85</td><td>68.42</td><td>49.49</td><td>58.78</td><td>33.33</td><td>48.10</td><td>58.26</td></tr>
<tr><td>+ HERMES (4K) [44]</td><td>0.5 fps</td><td>85.23</td><td>64.22</td><td>71.55</td><td>53.37</td><td>74.26</td><td>65.22</td><td>68.98</td><td>48.48</td><td>62.16</td><td>37.63</td><td>49.43</td><td>59.20</td></tr>
<tr><td>+ FluxMem [37] [CVPR 2026]</td><td>1 fps</td><td>81.21</td><td>59.63</td><td>70.69</td><td>53.37</td><td>75.25</td><td>63.04</td><td>67.20</td><td>48.48</td><td>64.19</td><td>29.03</td><td>47.24</td><td>57.22</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>1 fps</td><td>91.95</td><td>68.81</td><td>81.03</td><td>65.73</td><td>70.30</td><td>71.74</td><td>74.93</td><td>50.84</td><td>62.84</td><td>37.63</td><td>50.44</td><td>62.69</td></tr>
</tbody>
</table>

**Key observations:**
- `SAVEMem` outperforms `FluxMem` by **+5.47** on the 7B backbone and **+4.03** on the 3B backbone.
- Against `HERMES` (which uses 0.5 fps, i.e., fewer frames), `SAVEMem` at 1 fps still achieves higher scores, suggesting better per-frame utilization.
- The improvement over the backbone is **much larger than the improvement from backbone → FluxMem**, indicating that the semantic prior provides a qualitatively different signal beyond visual similarity.

## 6.2. Results on StreamingBench and ODV-Bench

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th>StreamingBench</th>
<th colspan="2">ODV-Bench</th>
</tr>
<tr>
<th>Real-time</th>
<th>Static</th>
<th>Dynamic</th>
</tr>
</thead>
<tbody>
<tr><td>LongVA [45]</td><td>60.0</td><td>31.8</td><td>56.6</td></tr>
<tr><td>LLaVA-OV [14]</td><td>71.1</td><td>34.2</td><td>55.1</td></tr>
<tr><td>Flash-VStream [43]</td><td>23.2</td><td>24.8</td><td>40.2</td></tr>
<tr><td>Dispider [25]</td><td>67.6</td><td>32.5</td><td>52.7</td></tr>
<tr><td>Qwen2.5-VL-3B</td><td>68.9</td><td>46.0</td><td>55.9</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>70.7 (+1.8)</td><td>47.9 (+1.9)</td><td>56.6 (+0.7)</td></tr>
<tr><td>Qwen2.5-VL-7B</td><td>73.9</td><td>48.3</td><td>57.5</td></tr>
<tr><td>+ SAVEMem (Ours)</td><td>76.0 (+2.1)</td><td>57.0 (+8.7)</td><td>60.7 (+3.2)</td></tr>
</tbody>
</table>

**Analysis:**
- The largest gain is on **ODV-Bench Static** with the 7B model: +8.7 points (48.3 → 57.0). This category tests fine-grained object recognition under compression, directly aligning with the semantic prior's design goal of preserving semantically important tokens.
- Gains are **smaller on the 3B model** (1.8–1.9 points), suggesting the method benefits from a stronger backbone's representational capacity.
- `SAVEMem` + 7B backbone surpasses `LLaVA-OV` (71.1 → 76.0 on StreamingBench), a larger offline model, demonstrating the value of memory management.

## 6.3. Efficiency Analysis

The following figures (Figure 3 from the original paper) show the efficiency characteristics:

![该图像是柱状图，展示了不同视频长度（8至128帧）下保留Token数量的变化。纵轴为Token计数，横轴为视频帧数。蓝色和绿色柱体分别代表最终保留Token数和峰值保留Token数，并配有误差线及散点分布。数据显示随视频变长，保留的Token总量呈上升趋势。](images/5.jpg)
*该图像是柱状图，展示了不同视频长度（8至128帧）下保留Token数量的变化。纵轴为Token计数，横轴为视频帧数。蓝色和绿色柱体分别代表最终保留Token数和峰值保留Token数，并配有误差线及散点分布。数据显示随视频变长，保留的Token总量呈上升趋势。*

![该图像是柱状图，展示了GPU内存占用与视频长度（帧数）的关系。横轴为8至128帧的视频长度，纵轴为GB单位的内存大小。图中蓝色与橙色柱体随帧数增加呈现同步上升趋势，顶部带有误差线，直观反映了模型显存消耗随输入数据量增长的变化情况。](images/6.jpg)
*该图像是柱状图，展示了GPU内存占用与视频长度（帧数）的关系。横轴为8至128帧的视频长度，纵轴为GB单位的内存大小。图中蓝色与橙色柱体随帧数增加呈现同步上升趋势，顶部带有误差线，直观反映了模型显存消耗随输入数据量增长的变化情况。*

![该图像是展示GPU内存占用与帧偏移量关系的折线图。图中实线表示平均显存消耗，虚线代表上限，阴影区域显示波动范围。随着Frame offset从0增至120，GPU memory（GB）从约17.5GB平稳上升至18.5GB左右，体现了模型在流式处理中的显存增长趋势。](images/7.jpg)

**Key findings:**

1. **Sub-linear token growth:** As input length grows 16× (8 → 128 frames), retained tokens increase only from ~1.8k to ~3.7k. This is the joint effect of Temporal Semantic Pruning, Spatial Semantic Selection, and Selective Forgetting.

2. **Near-flat GPU memory:** Peak GPU memory rises mildly from 15.5 GB to 18.5 GB, compared to 35.8 GB for the uncompressed backbone at 128 frames — a **48% reduction**.

3. **Fast saturation:** The memory trajectory within a single 128-frame run follows a concave curve with narrowing variance, indicating the three-tier cascade quickly converges to a steady state.

4. **Budget-bounded processing:** Stage 1 transforms long-video processing from a **length-bounded** problem (memory grows with video) into a **budget-bounded** problem (memory is capped at constant $B$), making Stage 2 retrieval tractable on commodity GPUs.

## 6.4. Ablation Studies

The following are the results from Table 4 of the original paper:

<table>
<thead>
<tr>
<th>Variant</th>
<th>rt.</th>
<th>bw.</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr><td colspan="4"><b>(a) Two-stage decomposition</b></td></tr>
<tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr>
<tr><td>Stage 1 only</td><td>68.16</td><td>47.42</td><td>57.79</td></tr>
<tr><td>Stage 2 only</td><td>71.07</td><td>48.83</td><td>59.95</td></tr>
<tr><td><b>S1 + S2 (ours)</b></td><td><b>74.93</b></td><td><b>50.44</b></td><td><b>62.69</b></td></tr>
</tbody>
</table>

**Interpretation:** Both stages contribute independently (Stage 1 alone: +5.52; Stage 2 alone: +7.68), and their combination yields +10.42, indicating **complementary benefits** — compression quality and retrieval quality address different failure modes.

<table>
<thead>
<tr>
<th>Variant</th>
<th>rt.</th>
<th>bw.</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr><td colspan="4"><b>(b) Pseudo-question prior Q</b></td></tr>
<tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr>
<tr><td>Random vectors</td><td>65.78</td><td>46.32</td><td>56.05</td></tr>
<tr><td>Single prompt</td><td>70.51</td><td>48.95</td><td>59.73</td></tr>
<tr><td><b>Bank (ours)</b></td><td><b>74.93</b></td><td><b>50.44</b></td><td><b>62.69</b></td></tr>
</tbody>
</table>

**Interpretation:**
- **Random vectors** still improve over baseline (56.05 vs. 52.27), because they act as a form of **stratified sampling** — tokens similar to random directions are retained, providing some diversity. But the gain is much smaller than a structured prior.
- **Single prompt** (e.g., "What is happening in the video?") reaches 59.73 but suffers from **single-view coverage bias** — it can only capture one semantic axis.
- The **full bank** (5 prompts) aggregates multi-view priors, better approximating the latent query distribution, and achieves 62.69.

  <table>
  <thead>
  <tr>
  <th>Variant</th>
  <th>rt.</th>
  <th>bw.</th>
  <th>Avg.</th>
  </tr>
  </thead>
  <tbody>
  <tr><td colspan="4"><b>(c) Recency gate</b></td></tr>
  <tr><td>baseline</td><td>59.90</td><td>44.65</td><td>52.27</td></tr>
  <tr><td>No gate</td><td>69.84</td><td>48.27</td><td>59.06</td></tr>
  <tr><td>Always gate</td><td>73.62</td><td>45.18</td><td>59.40</td></tr>
  <tr><td><b>EMA (ours)</b></td><td><b>74.93</b></td><td><b>50.44</b></td><td><b>62.69</b></td></tr>
  </tbody>
  </table>

**Interpretation:**
- **No gate** (always retrieve from all tiers): 59.06 — retrieval adds value but dilutes the signal with irrelevant frames.
- **Always gate** (always return only short-term): 59.40 — excels on rt. (73.62) but collapses on bw. (45.18) because it never consults history.
- **EMA gate** (adaptive): 62.69 — the best of both worlds, achieving high rt. (74.93) AND high bw. (50.44) simultaneously. This validates the necessity of **adaptive scope**.

## 6.5. Semantic Score Distribution Analysis

The following figure (Figure 4 from the original paper) shows the semantic score distributions:

![该图像是展示帧级语义分数的柱状图。横轴为帧ID（171至207），纵轴为语义分数。图中蓝色柱体表示普通帧，第187帧被红星高亮标记且分数最高，绿色柱体代表最后一帧。该图直观呈现了SAVEMem框架基于语义显著性进行长程保留的帧级评分机制。](images/8.jpg)
*该图像是展示帧级语义分数的柱状图。横轴为帧ID（171至207），纵轴为语义分数。图中蓝色柱体表示普通帧，第187帧被红星高亮标记且分数最高，绿色柱体代表最后一帧。该图直观呈现了SAVEMem框架基于语义显著性进行长程保留的帧级评分机制。*

![Figure 4 Semantic score distributions from the pseudo-question bank at the frame level (left) and token level within a single frame (right).](images/9.jpg)

**Key insights:**

- **Frame-level scores** are tightly clustered (0.054–0.063 range), with no systematic gap between short-term and mid-term tiers. This confirms that the prior provides only **weak frame-wise discrimination** — neighboring frames in continuous video are inherently similar in semantics. This justifies the design choice of using **relative ranking within a sliding window** rather than absolute thresholds for Temporal Semantic Pruning.

- **Token-level scores** within a single frame are **heavily right-skewed**: most tokens cluster near 0.05 with a small high-score tail beyond 0.15. This validates **Spatial Semantic Selection** — retaining a small subset of high-scoring tokens preserves informative content while discarding the low-score majority reduces intra-frame redundancy.

- The contrast between the two distributions shows that **temporal and spatial informativeness exhibit fundamentally different statistical structures**, motivating distinct selection operators at the two granularities.

## 6.6. Case Study Analysis

The paper provides a qualitative example (Figure 1) with the query "What did the person do before preparing meat?" on a cooking video:

1. **Stage 1 behavior:** The seasoning-preparation frames are retained in $\mathcal{M}_{\text{mid}}$ (they have higher semantic salience due to object actions), while visually redundant frames are pushed to $\mathcal{M}_{\text{long}}$ or discarded.
2. **Stage 2 behavior:** The recency gate detects low affinity between the query and $\mathcal{M}_{\text{short}}$ (which holds the meat-preparation content), so the query is routed to the aged tiers. Late interaction over $\mathcal{M}_{\text{mid}} \cup \mathcal{M}_{\text{long}}$ surfaces the seasoning step.
3. **Result:** The correct answer is generated.

   This demonstrates the **coordination** between the two stages: semantic-aware compression preserves the right content, and the adaptive gate correctly routes the query to where that content resides.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

`SAVEMem` presents a principled solution to the memory management challenge in streaming video understanding. By introducing a **semantic prior** into compression and an **adaptive retrieval gate** at inference, the framework achieves:

- **+10.41 point improvement** on `OVO-Bench` over the backbone without any training.
- **48% reduction** in peak GPU memory at 128 frames.
- **Consistent gains** across three benchmarks (`OVO-Bench`, `StreamingBench`, `ODV-Bench`).
- **Competitive performance** against both training-free and training-based methods.

  The