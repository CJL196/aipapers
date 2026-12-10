# 1. Bibliographic Information

## 1.1. Title
**Title:** SVMemAgent: A Streaming Video Memory Agent for Query-Agnostic Online Frame Selection

## 1.2. Authors
The paper is authored by **Dohwan Ko** (Korea University), **Ji Soo Lee** (KAIST), and researchers from Meta AI including **Pierce Chuang**, **Debojeet Chatterjee**, **Ashish Shenoy**, **Yichao Lu**, **Seungwhan Moon**, **Xin Luna Dong**, and **Vikas Bhardwaj**. The project also involves **Hyunwoo J. Kim** (KAIST) as a corresponding author. This collaboration bridges academic research in multimodal learning and industrial-scale AI development.

## 1.3. Journal/Conference
The paper was published as a preprint on **arXiv** on September 16, 2026. While not yet assigned to a specific peer-reviewed conference proceedings in this snapshot, arXiv serves as the primary open-access repository for cutting-edge computer vision and artificial intelligence research.

## 1.4. Publication Year
**Year:** 2026

## 1.5. Abstract
The abstract highlights that traditional keyframe selection methods operate in offline environments where the entire video and the user's query are available beforehand. In contrast, real-world streaming applications (e.g., wearable cameras, embodied AI) require selecting frames sequentially without knowing the video's total length or the user's upcoming question. To solve this, the authors introduce **Streaming Video Memory (SVMem)**, a compact buffer updated continuously as the video arrives. They propose **SVMemAgent**, a policy network that decides whether to discard an incoming frame or replace an existing one in the memory. The agent is trained using **Group Relative Policy Optimization (GRPO)** with rewards derived from diverse question-answer pairs, teaching it to keep generally informative frames even when no query is present at inference time. Experiments show SVMemAgent outperforms online baselines and rivals offline methods, while implicitly learning to prioritize frames containing textual information beneficial for Video Question Answering (VideoQA).

## 1.6. Original Source Link
- **Source Link:** https://arxiv.org/abs/2609.18540
- **PDF Link:** https://arxiv.org/pdf/2609.18540v1
- **Publication Status:** Preprint (open-access repository).

  ---

# 2. Executive Summary

## 2.1. Background & Motivation
**Background & Motivation:** 
Modern Video Large Language Models (VideoLLMs) struggle to process extremely long videos because their context windows (the amount of data they can process at once) are limited. To manage this, systems traditionally use **keyframe selection**, which picks a few representative frames from a full video. However, almost all existing research operates in an **offline setting**: the system has access to the complete video timeline and the user's specific question before deciding which frames to keep. 

This assumption breaks down in real-time streaming scenarios. Imagine a body-worn camera recording an entire day, or an autonomous robot navigating a warehouse. Frames arrive one by one at a fixed rate (e.g., 1 frame per second). The system does not know how long the stream will last, nor does it know what question a human might ask about the video later. If the system randomly picks frames or relies on heuristics, it might fill its limited memory with irrelevant talking-head footage, losing crucial evidence needed to answer a later question. Therefore, there is a critical gap in developing a memory maintenance strategy that makes intelligent, forward-looking decisions under strict real-time constraints without access to future data or queries.

## 2.2. Main Contributions / Findings
**Main Contributions / Findings:** 
The paper makes three primary contributions:
1. **Strict Online Memory Formulation:** Introduces *Streaming Video Memory (SVMem)*, a memory architecture designed specifically for settings where video duration is unknown, frame rates are low (1 FPS), and queries are completely absent during the recording phase.
2. **SVMemAgent Algorithm:** Proposes a novel agent that maintains this memory using a two-stage decision process (discard or replace). It employs a dual-branch neural network to evaluate both visual content semantics and temporal timing. The agent is trained via Reinforcement Learning (specifically GRPO with a novel regularization technique called DAAD) to learn a generalizable policy for retaining informative frames.
3. **State-of-the-Art Performance:** Demonstrates through extensive benchmarking that SVMemAgent surpasses all existing online frame selection methods and achieves performance highly competitive with offline methods that have significantly more information available during selection. It also reveals an emergent property where the model learns to prioritize frames containing text, which heavily benefits downstream QA tasks.

   ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To fully comprehend this paper, readers should understand the following core concepts:
*   **Video Large Language Models (VideoLLMs):** AI systems capable of processing both visual frames and natural language. They extend standard LLMs with vision encoders to understand video content. Their performance is heavily constrained by input sequence length (context window).
*   **Offline vs. Online Settings:** An *offline* setting implies batch processing where all data is available upfront. An *online* (or streaming) setting processes data sequentially in real-time, making immediate decisions without knowledge of future inputs.
*   **Reinforcement Learning (RL) & GRPO:** RL is a machine learning paradigm where an agent learns to make decisions by receiving rewards or penalties. *Group Relative Policy Optimization (GRPO)* is a modern RL algorithm adapted from Large Language Model post-training. Unlike traditional RL that requires a separate "critic" network to estimate baseline values, GRPO generates multiple output groups for a single prompt, calculating relative advantages within the group. This reduces computational overhead and stabilizes training.
*   **Task-Driven Rewards:** Instead of giving a numerical score directly, the "reward" for an action is determined by how well a downstream model (the VideoLLM) performs on a specific task using the results of that action.

## 3.2. Previous Works
The authors categorize prior research into three streams:
1.  **Online Video Understanding:** Approaches like *StreamChat* and *VideoLLM-online* modify architectures or train instruction-following datasets to handle streaming. However, they largely rely on hand-crafted heuristics for managing memory buffers rather than learning optimal policies.
2.  **Keyframe Selection:** Offline methods like *AKS* and *M-LLM Selector* use query relevance (often via CLIP embeddings) to pick frames. Online methods like *TimeChat-Online* and *MA-LMM* remove redundancy based on feature changes or consolidate adjacent frames. These struggle when future frames or total durations are unknown.
3.  **RL for Visual Reasoning:** Recent works apply GRPO to improve the reasoning capabilities of VideoLLMs themselves (e.g., *Video-R1*, *Visual-RFT*). These methods still assume full access to the input video, differing fundamentally from the external memory agent proposed here.

## 3.3. Technological Evolution
The field has evolved from rigid, heuristic-based frame sampling (like uniform or random picking) toward learned, relevance-based retrieval. However, the transition to **query-agnostic online memory management** represents a significant leap. Traditional RL focuses on optimizing the model's internal weights; this paper innovates by applying RL externally to optimize the **information flow** into the model's context window under severe physical/bandwidth constraints.

## 3.4. Differentiation Analysis
The core differentiator of SVMemAgent is its **query-agnostic, sequential nature**. Unlike AKS or M-LLM Selector, which calculate similarity between the incoming frame and a known query, SVMemAgent only sees past and present frames. Unlike FIFO (First-In-First-Out) or Reservoir sampling, which drop frames arbitrarily or uniformly, SVMemAgent actively evaluates semantic relevance and temporal spacing. It essentially builds a "future-proof" summary of the video stream purely based on what information tends to be useful for answering questions in general.

---

# 4. Methodology

## 4.1. Principles
The core principle of SVMemAgent is **adaptive, dual-constraint memory maintenance**. Because the agent cannot see the future or the query, it must approximate usefulness by balancing two competing priorities: **(1) Semantic Importance:** Does this frame contain novel, high-value visual information? and **(2) Temporal Coverage:** Is this frame filling a gap in the timeline to ensure the memory represents the whole video evenly? By jointly optimizing these via reinforcement learning with downstream task rewards, the agent learns to build a compact, representative summary of an unknown-length video.

## 4.2. Core Methodology In-depth (Layer by Layer)

### 4.2.1. Streaming Video Memory Formulation (SVMem)
The system maintains a memory buffer denoted as $\mathcal{M}$. Under strict online constraints, frames arrive sequentially at a rate of 1 frame per second. At any timestep $t$, the system receives a new frame $v_t$. The agent must decide immediately whether to **discard** $v_t$ entirely or **retain** it by replacing one of the existing slots in $\mathcal{M}$. The buffer has a hard capacity limit $K$ (e.g., 16 frames). Once the stream ends and a query $q$ arrives, the final state of $\mathcal{M}$ along with $q$ is fed into a frozen VideoLLM to generate an answer.

### 4.2.2. Dual-Branch Decision Module Architecture
SVMemAgent employs a specialized dual-branch architecture to process incoming data, allowing it to weigh visual content against temporal progression independently.

**The Semantic Branch:** 
This branch assesses the visual informativeness of frames. First, a visual encoder (specifically `DINOv3-Base`) extracts a hidden vector representation for each frame:
$e_{t} = f(v_{t}) \in \mathbb{R}^{D}$
where $f$ is the image encoder, $v_t$ is the incoming frame, $D$ is the hidden dimension, and $e_t$ is the resulting feature vector. 

These features are fed into lightweight transformer layers. Crucially, the transformer processes exactly $K + 2$ input tokens:
1.  **Memory Tokens:** Features of the $K$ frames currently stored in memory, $\{e_{m_{k}}\}_{k=1}^{K}$.
2.  **Current Frame Token:** The feature $e_t$ of the newly arrived frame.
3.  **Stream Context Token:** A global summary calculated as the average feature of all previously observed frames up to time $t$: $c_{t} = \frac{1}{t} \sum_{i=0}^{t-1} e_{i}$.

    Two prediction heads sit on top of this transformer. The **discard head** reads the representation of the *current frame token* to produce a scalar discard score $d^{\mathrm{sem}} \in \mathbb{R}$. The **replacement head** reads the representations of the *$K$ memory slot tokens* to produce a vector of replacement scores $r^{\mathrm{sem}} \in \mathbb{R}^{K}$.

**The Temporal Branch:**
This branch ignores visual content entirely to prevent the model from just picking visually striking frames repeatedly. Instead, it enforces even distribution over time. It takes the raw timestamps of the $K$ memory frames and the current frame. Each timestamp is normalized to a fraction between 0 and 1 (e.g., $m_k/t \in [0,1)$ for memory frames, and $t/t = 1.0$ for the current frame). These scalars are projected into $D$-dimensional vectors using **sinusoidal positional encodings** followed by a linear layer. A shallow transformer processes these $K+1$ tokens, producing temporal discard and replacement scores, denoted as $d^{\mathrm{temp}}$ and $r^{\mathrm{temp}}$.

**Fusion of Decisions:**
The scores from both branches are linearly combined using balancing hyperparameters $w_d$ and $w_r$ (which range from 0 to 1):
$d = w _ {d} \cdot d ^ {\mathrm{sem}} + (1 - w _ {d}) \cdot d ^ {\mathrm{temp}} \in \mathbb {R},$
$r = w _ {r} \cdot r ^ {\mathrm{sem}} + (1 - w _ {r}) \cdot r ^ {\mathrm{temp}} \in \mathbb {R} ^ {K},$
Here, $d$ represents the final scalar score determining if the frame should be discarded, and $r$ represents the vector of scores determining which memory slot to overwrite if the frame is kept.

### 4.2.3. Two-Stage Action Policy
At every timestep $t$, the agent executes a strict two-step decision protocol:
1.  **Discard Decision:** Calculate the probability of retention using a sigmoid activation function on the combined discard score: $P_{d} = \text{sigmoid}(d)$. If $P_{d} > 0.5$, the action is 'retain'; otherwise, it is 'discard'.
2.  **Replacement Decision (Conditional):** If the frame is retained, the agent calculates replacement probabilities across all memory slots using a softmax function: $P_{r}(k) = \text{softmax}(r)_{k}$. The slot with the highest probability, $\arg\max_{k} P_{r}(k)$, is selected to be overwritten by the current frame $v_t$.

    During training (GRPO stage), actions are sampled stochastically from these distributions to encourage exploration. During inference, a deterministic greedy approach is used.

### 4.2.4. Training Pipeline: Cold-Start & GRPO with DAAD
Training occurs in two phases to bridge the gap between heuristic initialization and optimized task performance.

**Stage 1: Cold-Start Training with Pseudo-Labels:**
Since no ground truth exists for online frame selection, heuristic labels guide the initial policy. For the semantic branch, a teacher encoder computes *relevance* (similarity to the overall stream) and *novelty* (difference from current memory). High relevance + high novelty = retain. If retained, the most similar existing memory slot is flagged for replacement to reduce redundancy. For the temporal branch, pseudo-labels force the model to maintain uniform time gaps. Each branch is trained individually using Binary Cross-Entropy loss for discards and Cross-Entropy loss for replacements.

**Stage 2: GRPO with Diversity-Aware Advantage Discounting (DAAD):**
Cold-start training optimizes heuristics, not actual VideoQA performance. Thus, GRPO is applied to refine the policy using task-driven rewards. Four distinct queries are generated per video to expose the agent to a broad distribution of potential questions. The reward for a rollout group $i$ is calculated based on how well the final memory state $\mathcal{M}_T^i$ helps the frozen VideoLLM predict the ground-truth answer $y$:
`R ^ {i} = \frac {1}{| y |} \sum_ {j = 1 } ^ {| y |} \log P _ {\mathrm{VideoLLM}} \left(y _ {j } \mid y _ {<   j}, \mathcal {M} _ {T} ^ {i}, q\right),`
This formula represents the negative log-likelihood (cross-entropy) averaged across all tokens in the correct answer, directly aligning memory maintenance with QA accuracy.

*Challenge addressed by DAAD:* Sometimes, vastly different sets of selected frames result in nearly identical rewards. This happens if the query is easily answered by language priors (e.g., "Why did he raise his arms?" -> "to balance") or if scenes are highly static. In such cases, the reward signal becomes noisy and uninformative regarding the frame selection policy itself.

To fix this, the authors introduce **Diversity-Aware Advantage Discounting (DAAD)**. First, they measure how different the memory states within a GRPO group are using the mean pairwise Jaccard distance:
$D _ {\mathrm{Jac}} = \frac {2}{G (G - 1)} \sum_ {g <   g ^ {\prime}} \left(1 - \frac {| \mathcal {M} _ {T} ^ {(g)} \cap \mathcal {M} _ {T} ^ {(g ^ {\prime})} |}{| \mathcal {M} _ {T} ^ {(g)} \cup \mathcal {M} _ {T} ^ {(g ^ {\prime})} |}\right),$
where $G$ is the group size, and $|\cdot|$ denotes set cardinality. Jaccard distance ranges from 0 (identical sets) to 1 (completely disjoint sets).

Next, they compute a discount factor $\alpha$ by comparing this diversity against the variance in rewards:
`\alpha = \text { sigmoid } \left(\lambda - \frac {D _ {\text { Jac }}}{\text { std } \left(\{R ^ {j } \}_ {j = 1 } ^ {G}\right)}\right),`
Here, $\lambda$ is a threshold (set to 40). If memory states are highly diverse ($D_{Jac}$ is large) but rewards barely change (low standard deviation), $\alpha$ approaches 0. This suppresses the policy gradient, preventing the model from chasing noise. Finally, the normalized advantages are rescaled:
`\hat {A } ^ {i} = \alpha \cdot \frac {R ^ {i} - \mathrm{mean} \left(\{R ^ {j } \}_ {j = 1 } ^ {G}\right)}{\mathrm{std}(\{R ^ {j } \}_ {j = 1 } ^ {G})}.`
When reward differences genuinely reflect better memory choices, $\alpha$ stays near 1, preserving the optimization signal.

### 4.2.5. Inference Pipeline
At inference time, the agent fills the first $K$ frames directly into memory to establish a baseline. Once capacity is reached, the deterministic greedy policy activates: if $P_d > 0.5$, retain and replace the slot with highest $P_r(k)$; otherwise, discard. This runs efficiently in real-time without accessing future frames or the query.

![Fig. 1: (a) Offline frame selection methods simply retrieve query-relevant frames with access to the full video, whereas (b) SVMemAgent sequentially updates SVMem without access to the query or future frames, deciding whether to discard the current frame or use it to replace an existing memory slot.](images/1.jpg)  
*该图像是SVMemAgent架构对比示意图。左侧(a)展示离线帧选择方法，利用完整视频和查询检索关键帧；右侧(b)展示在线选择机制，SVMemAgent在无查询及未来帧信息下，决定丢弃当前帧或用其替换内存中的现有帧，体现了流式视频记忆代理的实时处理特性。*

Figure 1 clearly contrasts the fundamental difference between offline and online paradigms. Part (a) shows how offline methods can look ahead and use the query to fish out perfect frames from the full dataset. Part (b) illustrates SVMemAgent's reality: a sequential, blind update mechanism that must decide to swap or drop frames purely based on what has passed and what is arriving right now.

---

# 5. Experimental Setup

## 5.1. Datasets
The authors utilized subsets of the **Video-R1** and **LongVILA** datasets. Videos shorter than 64 seconds were filtered out to focus on long-context understanding. 
For evaluation, they employed four major benchmarks:
*   **Offline Benchmarks:** `VideoMME`, `LongVideoBench`, and `EgoSchema`. In these tests, the query is provided only after the video concludes.
*   **Online Benchmark:** `RVS-Ego` (Real-world Video Stream Ego). Queries are posed at arbitrary timestamps during the video playback.
    The choice of datasets ensures a rigorous test of both general video comprehension and strict real-time streaming constraints.

## 5.2. Evaluation Metrics
*   **Accuracy:** The primary metric used across all benchmarks. It quantifies the percentage of correctly answered questions in VideoQA tasks. Higher accuracy indicates that the selected frame subset successfully retained the necessary visual evidence for the downstream model to reason correctly.
*   **Reward Metric (Cross-Entropy Loss):** Defined during training as the negative average log-probability of the ground-truth answer tokens given the retrieved memory. While not reported as a final benchmark score, it serves as the direct proxy for evaluating how much the selected frames aid the generative process.
    `R ^ {i} = \frac {1}{| y |} \sum_ {j = 1 } ^ {| y |} \log P _ {\mathrm{VideoLLM}} \left(y _ {j } \mid y _ {<   j}, \mathcal {M} _ {T} ^ {i}, q\right)`
*   **Latency (ms/frame):** Measures the computational cost added by the memory agent per incoming frame, ensuring feasibility for real-time deployment.

## 5.3. Baselines
Baselines are split into two categories to prove SVMemAgent's constraint compliance:
1.  **Strict Online Baselines:** `FIFO` (drops oldest frames), `Reservoir Sampling`, `TimeChat-Online` (feature-change detection), `Flash-VStream` (sequential clustering), and `MA-LMM` (pair consolidation). These operate without query/future knowledge.
2.  **Relaxed/Offline Baselines:** `Uniform` sampling, `Random` sampling, `Clustering` (K-means on full video), `StreamChat` (uses query for retrieval), `AKS` (hierarchical splitting), and `M-LLM Selector`. These have superior information access. Comparing against these proves SVMemAgent's ability to compete despite severe limitations.

    ---

# 6. Results & Analysis

## 6.1. Core Results Analysis
SVMemAgent establishes a new state-of-the-art for online frame selection. Across various backbone models (InternVL3.5-8B and Qwen3-VL-8B), it consistently outperforms all heuristic and learned online baselines. Notably, it achieves scores that rival or exceed offline methods like StreamChat and AKS, which are granted access to the full video timeline and the specific user query during frame selection. The results demonstrate that learning a query-agnostic, task-driven memory policy yields far more robust and informative frame subsets than either naive sampling or query-dependent retrieval.

## 6.2. Data Presentation (Tables)
The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Methods</th>
<th colspan="3">Offline video benchmarks</th>
<th>Online video benchmark</th>
<th rowspan="2">Average</th>
</tr>
<tr>
<th>VideoMME</th>
<th>LongVideoBench</th>
<th>EgoSchema</th>
<th>RVS-Ego</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="5">InternVL3.5-8B</td>
<td>FIFO</td>
<td>55.8</td>
<td>55.9</td>
<td>51.6</td>
<td>51.8</td>
<td>53.8</td>
</tr>
<tr>
<td>Reservoir</td>
<td>60.4</td>
<td>57.7</td>
<td>54.8</td>
<td>53.1</td>
<td>56.5</td>
</tr>
<tr>
<td>TimeChat-Online [25]</td>
<td>59.7</td>
<td>58.0</td>
<td>53.8</td>
<td>49.0</td>
<td>55.1</td>
</tr>
<tr>
<td>Flash-VStream [27]</td>
<td>57.3</td>
<td>57.9</td>
<td>54.2</td>
<td>53.5</td>
<td>55.7</td>
</tr>
<tr>
<td>MA-LMM [8]</td>
<td>59.5</td>
<td>57.5</td>
<td>54.4</td>
<td>51.0</td>
<td>55.6</td>
</tr>
<tr>
<td></td>
<td><strong>SVMemAgent (ours)</strong></td>
<td><strong>61.5</strong></td>
<td><strong>58.5</strong></td>
<td><strong>55.6</strong></td>
<td><strong>54.1</strong></td>
<td><strong>57.4</strong></td>
</tr>
<tr>
<td rowspan="5">Qwen3-VL-8B</td>
<td>FIFO</td>
<td>54.4</td>
<td>55.6</td>
<td>66.7</td>
<td>57.3</td>
<td>58.5</td>
</tr>
<tr>
<td>Reservoir</td>
<td>59.1</td>
<td>57.8</td>
<td>73.6</td>
<td>58.2</td>
<td>62.2</td>
</tr>
<tr>
<td>TimeChat-Online [25]</td>
<td>59.3</td>
<td>57.7</td>
<td>72.0</td>
<td>55.4</td>
<td>61.1</td>
</tr>
<tr>
<td>Flash-VStream [27]</td>
<td>57.2</td>
<td>57.0</td>
<td>72.0</td>
<td>58.8</td>
<td>61.2</td>
</tr>
<tr>
<td>MA-LMM [8]</td>
<td>59.2</td>
<td>57.1</td>
<td>72.4</td>
<td>58.6</td>
<td>61.8</td>
</tr>
<tr>
<td></td>
<td><strong>SVMemAgent (ours)</strong></td>
<td><strong>60.6</strong></td>
<td><strong>58.0</strong></td>
<td><strong>76.2</strong></td>
<td><strong>58.8</strong></td>
<td><strong>63.4</strong></td>
</tr>
</tbody>
</table>

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Methods</th>
<th colspan="2">Setting assumptions</th>
<th colspan="3">Offline video benchmarks</th>
<th>Online video benchmark</th>
<th rowspan="2">Average</th>
</tr>
<tr>
<th>Unknown Query</th>
<th>Unknown Duration</th>
<th>VideoMME</th>
<th>LongVideoBench</th>
<th>EgoSchema</th>
<th>RVS-Ego</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="6">InternVL3.5-8B</td>
<td>Uniform</td>
<td>√</td>
<td>✗</td>
<td>61.3</td>
<td>57.4</td>
<td>55.4</td>
<td>53.9</td>
<td>57.0</td>
</tr>
<tr>
<td>Random</td>
<td>√</td>
<td>✗</td>
<td>59.7</td>
<td>57.5</td>
<td>55.4</td>
<td>53.9</td>
<td>56.6</td>
</tr>
<tr>
<td>Clustering</td>
<td>√</td>
<td>✗</td>
<td>62.5</td>
<td>58.4</td>
<td>55.0</td>
<td>53.0</td>
<td>57.2</td>
</tr>
<tr>
<td>StreamChat [24]</td>
<td>✗</td>
<td>√</td>
<td>58.9</td>
<td>59.3</td>
<td>52.2</td>
<td>52.0</td>
<td>55.6</td>
</tr>
<tr>
<td>AKS [22]</td>
<td>✗</td>
<td>✗</td>
<td>61.6</td>
<td>60.4</td>
<td>54.4</td>
<td>53.5</td>
<td>57.5</td>
</tr>
<tr>
<td>M-LLM Selector [9]</td>
<td>✗</td>
<td>✗</td>
<td>53.8</td>
<td>51.9</td>
<td>49.0</td>
<td>42.3</td>
<td>49.2</td>
</tr>
<tr>
<td></td>
<td><strong>SVMemAgent (ours)</strong></td>
<td>√</td>
<td>√</td>
<td>61.5</td>
<td>58.5</td>
<td>55.6</td>
<td>54.1</td>
<td>57.4</td>
</tr>
<tr>
<td rowspan="6">Qwen3-VL-8B</td>
<td>Uniform</td>
<td>√</td>
<td>✗</td>
<td>61.1</td>
<td>58.3</td>
<td>75.2</td>
<td>58.5</td>
<td>63.3</td>
</tr>
<tr>
<td>Random</td>
<td>√</td>
<td>✗</td>
<td>59.8</td>
<td>57.1</td>
<td>72.2</td>
<td>58.8</td>
<td>62.0</td>
</tr>
<tr>
<td>Clustering</td>
<td>√</td>
<td>✗</td>
<td>62.2</td>
<td>58.0</td>
<td>75.0</td>
<td>59.7</td>
<td>63.7</td>
</tr>
<tr>
<td>StreamChat [24]</td>
<td>✗</td>
<td>√</td>
<td>59.4</td>
<td>60.3</td>
<td>71.8</td>
<td>58.1</td>
<td>62.4</td>
</tr>
<tr>
<td>AKS [22]</td>
<td>✗</td>
<td>✗</td>
<td>61.6</td>
<td>61.1</td>
<td>75.0</td>
<td>59.0</td>
<td>64.2</td>
</tr>
<tr>
<td>M-LLM Selector [9]</td>
<td>✗</td>
<td>✗</td>
<td>52.0</td>
<td>50.4</td>
<td>62.5</td>
<td>41.0</td>
<td>51.5</td>
</tr>
<tr>
<td></td>
<td><strong>SVMemAgent (ours)</strong></td>
<td>√</td>
<td>√</td>
<td>60.6</td>
<td>58.0</td>
<td>76.2</td>
<td>58.8</td>
<td>63.4</td>
</tr>
</tbody>
</table>

The following are the results from Table 4 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="2">Cold-start GRPO</th>
<th colspan="2">Offline Online</th>
<th>Average</th>
</tr>
<tr>
<th>Cold-start</th>
<th>GRPO</th>
<th>Offline</th>
<th>Online</th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2">InternVL3.5-8B</td>
<td>√</td>
<td></td>
<td>57.9</td>
<td>52.9</td>
<td>56.7</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td>58.5</td>
<td>54.1</td>
<td>57.5</td>
</tr>
<tr>
<td rowspan="2">Qwen3-VL-8B</td>
<td>√</td>
<td></td>
<td>64.1</td>
<td>58.2</td>
<td>62.6</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td>64.9</td>
<td>58.8</td>
<td>63.4</td>
</tr>
</tbody>
</table>

The following are the results from Table 5 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="2">Temporal Semantic</th>
<th colspan="2">Offline Online</th>
<th>Average</th>
</tr>
<tr>
<th>Temporal</th>
<th>Semantic</th>
<th>Offline</th>
<th>Online</th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">InternVL3.5-8B</td>
<td>√</td>
<td></td>
<td>57.6</td>
<td>54.1</td>
<td>56.8</td>
</tr>
<tr>
<td></td>
<td>√</td>
<td>55.5</td>
<td>51.4</td>
<td>54.5</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td>58.5</td>
<td>54.1</td>
<td>57.5</td>
</tr>
<tr>
<td rowspan="3">Qwen3-VL-8B</td>
<td>√</td>
<td></td>
<td>63.7</td>
<td>58.2</td>
<td>62.4</td>
</tr>
<tr>
<td></td>
<td>√</td>
<td>62.2</td>
<td>54.6</td>
<td>60.3</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td>64.9</td>
<td>58.8</td>
<td>63.4</td>
</tr>
</tbody>
</table>

The following are the results from Table 6 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Reward model</th>
<th colspan="3">Offline video benchmarks</th>
<th>Online video benchmark</th>
<th rowspan="2">Average</th>
</tr>
<tr>
<th>VideoMME</th>
<th>LongVideoBench</th>
<th>EgoSchema</th>
<th>RVS-Ego</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2">InternVL3.5-8B</td>
<td>Qwen3-VL-2B</td>
<td>61.4</td>
<td>58.9</td>
<td>55.0</td>
<td>53.9</td>
<td>57.3</td>
</tr>
<tr>
<td>InternVL3.5-2B</td>
<td>61.5</td>
<td>58.5</td>
<td>55.6</td>
<td>54.1</td>
<td>57.4</td>
</tr>
<tr>
<td rowspan="2">Qwen3-VL-8B</td>
<td>Qwen3-VL-2B</td>
<td>61.1</td>
<td>57.7</td>
<td>75.0</td>
<td>58.4</td>
<td>63.1</td>
</tr>
<tr>
<td>InternVL3.5-2B</td>
<td>60.6</td>
<td>58.0</td>
<td>76.2</td>
<td>58.8</td>
<td>63.4</td>
</tr>
</tbody>
</table>

The following are the results from Table 7 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Models</th>
<th colspan="2">InternVL3.5</th>
<th colspan="2">Qwen3-VL</th>
</tr>
<tr>
<th>w/o DAAD</th>
<th>w/ DAAD</th>
<th>w/o DAAD</th>
<th>w/ DAAD</th>
</tr>
</thead>
<tbody>
<tr>
<td>Average</td>
<td>56.3</td>
<td>57.4</td>
<td>62.9</td>
<td>63.4</td>
</tr>
</tbody>
</table>

## 6.3. Ablation Studies / Parameter Analysis
*   **Training Stages:** Applying GRPO after cold-start training yielded consistent average gains of 0.8%, proving that task-driven rewards successfully refine the heuristic baseline into a highly effective, QA-focused policy.
*   **Branch Effectiveness:** Isolating the branches revealed that temporal uniformity alone performs surprisingly well (outperforming the semantic branch alone). This suggests that in unknown-duration streams, evenly spreading frames over time is a robust fallback strategy. However, combining both branches achieved peak performance (57.5% and 63.4% averages), proving that neither modality is sufficient on its own.
*   **Reward Model Robustness:** Swapping the reward model from InternVL3.5-2B to Qwen3-VL-2B altered results by less than 0.3%, demonstrating that the learned memory policy generalizes excellently regardless of the specific generative backbone used to grade its performance.
*   **Memory Budget Scaling:** Testing capacities from $K=4$ to $K=64$ showed SVMemAgent consistently beating baselines. Crucially, the model trained at $K=16$ scaled gracefully to larger budgets, indicating it learned intrinsic logic for information density rather than rigid, fixed-interval sampling rules.
*   **Query Novelty & Arrival Time:** The agent remained robust across varying query arrival times and highly novel queries (computed via Sentence-BERT cosine distances), confirming it does not merely memorize training patterns but truly understands generalized visual relevance.
*   **Efficiency:** With 195.6M parameters, the agent processes frames at 61.7 FPS (16.2 ms latency per frame), making it highly viable for edge devices and real-time pipelines.

    ![该图像是展示SVMemAgent性能对比的折线图。横轴为内存预算（帧数），纵轴为平均准确率。图中红色带圆点曲线代表SVMemAgent，在4至64帧的范围内，其准确率始终高于其他基线方法，表明该方法在不同内存限制下均能保持最优的视频帧选择效果。](images/3.jpg)
    *该图像是展示SVMemAgent性能对比的折线图。横轴为内存预算（帧数），纵轴为平均准确率。图中红色带圆点曲线代表SVMemAgent，在4至64帧的范围内，其准确率始终高于其他基线方法，表明该方法在不同内存限制下均能保持最优的视频帧选择效果。*

Figure 3a visually confirms the scalability claim. As the allowed memory budget expands from 4 to 64 frames, SVMemAgent's red curve sits persistently above other methods, validating that its selective retention logic scales proportionally with available resources.

![该图像是展示不同视频帧选择方法性能随查询到达时间变化的折线图。横轴为查询到达时间（秒），纵轴代表MA-LMM指标。图中红色曲线在初期表现最优，随后随时间推移呈下降趋势，与其他如TimeChat和Reservoir等方法形成对比，反映了在线帧选择策略的动态特性。](images/4.jpg)  
*该图像是展示不同视频帧选择方法性能随查询到达时间变化的折线图。横轴为查询到达时间（秒），纵轴代表MA-LMM指标。图中红色曲线在初期表现最优，随后随时间推移呈下降趋势，与其他如TimeChat和Reservoir等方法形成对比，反映了在线帧选择策略的动态特性。*

Figure 3b illustrates the temporal robustness of the agent. Despite training bias, the model maintains stable and superior accuracy regardless of whether a question is asked early, mid-stream, or late in the video timeline, proving its utility for unpredictable user interactions.

![该图像是展示Flash-VStream与FIFO算法性能对比的折线图。横轴为查询新颖度（Query Novelty，余弦距离），纵轴为数值指标。图中显示随着查询新颖度增加，各方法得分均下降；其中Flash-VStream在多数区间表现优于FIFO，验证了其在流式视频处理中的有效性。](images/5.jpg)  
*该图像是展示Flash-VStream与FIFO算法性能对比的折线图。横轴为查询新颖度（Query Novelty，余弦距离），纵轴为数值指标。图中显示随着查询新颖度增加，各方法得分均下降；其中Flash-VStream在多数区间表现优于FIFO，验证了其在流式视频处理中的有效性。*

Figure 3c tracks performance against query novelty. As questions become increasingly distant from the training distribution, performance naturally degrades for all models, yet SVMemAgent maintains the highest absolute accuracy, underscoring the strength of its query-agnostic foundational prior.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper introduces **SVMemAgent**, a pioneering framework for maintaining a compact, representative video memory under strict online streaming constraints. By decoupling frame selection from query availability and employing a dual-branch architecture optimized via GRPO with Diversity-Aware Advantage Discounting, the system successfully learns to prioritize temporally distributed, semantically rich frames. Empirical evaluations demonstrate that this approach surpasses existing online baselines and competes directly with computationally heavier offline methods, marking a substantial advancement in efficient, real-time video understanding.

## 7.2. Limitations & Future Work
While highly effective, the methodology exhibits certain boundaries. The reliance on **task-driven rewards** means the quality of the memory policy is indirectly tethered to the capability of the frozen VideoLLM used as a reward model; if the reward model struggles with nuanced reasoning, the agent may fail to receive adequate gradients. Furthermore, the emergent tendency to heavily favor **frames containing text** might lead to suboptimal memory usage in purely visual domains (e.g., sports analytics or mechanical inspection) where subtle motion dynamics outweigh explicit OCR signals. Future research could explore dynamic domain-specific weighting for the semantic branch and investigate self-supervised reward formulations that do not strictly depend on a downstream QA generation step.

## 7.3. Personal Insights & Critique
The application of Reinforcement Learning—typically reserved for training massive generative networks—to a lightweight, external memory manager is a brilliantly pragmatic move. It elegantly bypasses the curse of dimensionality associated with optimizing raw pixel sequences. The introduction of **DAAD** is particularly insightful; by mathematically detecting "flat reward landscapes" amidst high state diversity, the authors directly solve a notorious instability problem in RL (signal-to-noise ratio collapse). 

From a broader perspective, this framework shifts the paradigm of VideoLLM optimization. Instead of forcing models to ingest everything, it advocates for **aggressive, intelligent compression at the ingestion layer**. This principle of "learned boundary filtering" is highly transferable. It could profoundly benefit fields requiring continuous sensor data streams, such as autonomous driving perception, medical endoscopy monitoring, or archival CCTV analysis, where bandwidth and storage are perpetually scarce, but retrieving the precise moment of an anomaly is critical.