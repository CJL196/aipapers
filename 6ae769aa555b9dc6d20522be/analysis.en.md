# 1. Bibliographic Information

## 1.1. Title
The central topic of the paper is **"VideoSearch-R1: Iterative Video Retrieval and Reasoning via Soft Query Refinement"**. It introduces an agentic artificial intelligence system designed to autonomously retrieve relevant videos from massive corpora and perform fine-grained temporal reasoning within them.

## 1.2. Authors
The authors are **Seohyun Lee**, **Seoung Choi**, and **Hyunwoo J. Kim** from KAIST (Daejeon, Republic of Korea), along with **Dohwan Ko** and **Jongha Kim** from Korea University (Seoul, Republic of Korea). Their backgrounds lie in computer vision, multimodal learning, and reinforcement learning for language models.

## 1.3. Journal/Conference
The paper was published as a preprint on **arXiv** in July 2026. While not listed in a traditional peer-reviewed conference proceeding, arXiv serves as the primary open-access repository for cutting-edge AI research, indicating the work is highly current and actively shared within the machine learning community.

## 1.4. Publication Year
2026

## 1.5. Abstract
The abstract highlights the growing challenge of processing large-scale video data, which requires two distinct capabilities: finding the correct video among millions (**inter-video reasoning**) and accurately locating specific events within that video (**intra-video reasoning**). Traditional pipelines handle these tasks sequentially; if the initial video retrieval fails, subsequent fine-grained reasoning collapses. Furthermore, existing agentic frameworks usually assume the target video is already provided. To solve this, the authors propose **VIDEOSEARCH-R1**, a multi-turn interactive framework. Its core innovation is **Soft Query Refinement (SQR)**, which updates search queries in a continuous latent space rather than rewriting discrete text. The system is optimized via Reinforcement Learning (specifically GRPO) using task-level rewards. It achieves state-of-the-art performance across three major Video Corpus Moment Retrieval (VCMR) benchmarks while requiring significantly fewer generated tokens than explicit text-refinement methods.

## 1.6. Original Source Link
Official Source/PDF: https://arxiv.org/abs/2607.00446
Status: Preprint (Open Access)

---

# 2. Executive Summary

## 2.1. Background & Motivation
In modern multimedia applications, users rarely accept merely finding a generic "relevant" video. They require precise, query-conditioned answers embedded within that video. This necessitates bridging **inter-video reasoning** (searching across a vast corpus to pick the right file) and **intra-video reasoning** (deeply analyzing the chosen video to find exact timestamps or answer questions). 

Historically, these two stages are decoupled. A search engine finds a video, passes it to a reasoning module, and if the wrong video is retrieved initially, the reasoning module simply fails. Additionally, recent "Agentic AI" models (AI systems that plan and execute multi-step tasks) excel at understanding a single long video but generally skip the heavy lifting of searching large databases. The motivation here is clear: real-world applications demand a unified, self-correcting agent that can iteratively refine its search strategy when initial retrieval attempts fail.

## 2.2. Main Contributions / Findings
The paper makes three primary contributions:
1. **Agentic Iterative Framework:** VIDEOSEARCH-R1 unifies corpus-level search and fine-grained temporal grounding into a closed-loop, multi-turn interaction system.
2. **Soft Query Refinement (SQR):** A novel mechanism that refines search queries by appending learnable continuous latent tokens rather than generating verbose, discrete text rewrites. This drastically reduces token overhead while improving semantic alignment.
3. **Reinforcement Learning Optimization:** By training the model with Group Relative Policy Optimization (GRPO) driven by multi-component reward signals (format, verification, retrieval, and temporal grounding), the system achieves state-of-the-art results on three VCMR benchmarks. Ablation studies confirm that SQR is significantly more effective and efficient than traditional hard text-query rewriting.

   ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To fully grasp this paper, readers must understand several foundational concepts:
*   **Inter-Video vs. Intra-Video Reasoning:** Inter-video reasoning operates at the dataset level (e.g., ranking thousands of videos to find the one matching a description). Intra-video reasoning operates at the segment level (e.g., identifying a 5-second clip within a 10-minute video that matches a specific action).
*   **Agentic AI & Multi-Turn Interaction:** An agentic system acts autonomously to achieve goals. Instead of a single forward pass, it interacts iteratively with tools (like a search engine), observes outcomes, and adjusts its behavior in subsequent turns.
*   **Group Relative Policy Optimization (GRPO):** A reinforcement learning algorithm derived from Proximal Policy Optimization (PPO). Unlike PPO, GRPO eliminates the need for a separate critic network by estimating advantages (the relative quality of an action compared to others in a group of sampled trajectories), making training more memory-efficient and stable.
*   **Continuous Latent Space vs. Discrete Text Space:** Language models naturally operate on discrete tokens (words). However, continuous latent spaces represent information as vectors of real numbers. Manipulating queries in this space allows for smoother, finer-grained semantic adjustments without generating lengthy textual explanations.

## 3.2. Previous Works
Prior literature typically splits the pipeline. Early video retrieval relied on dual-encoder architectures like CLIP, calculating cosine similarity between text and video embeddings, which captures coarse semantic alignment but misses fine-grained interactions. More recently, Vision-Language Models (VLMs) have been used to rerank top-$K$ candidates. Separately, Temporal Grounding models analyze individual videos to predict start/end timestamps. 

On the AI agent front, Retrieval-Augmented Generation (RAG) allows LLMs to fetch external knowledge dynamically. Papers like Search-R1 train LLMs to iteratively search and reason in text domains. However, video-centric agentic frameworks largely bypass database search, assuming the video context is already provided to the model, leaving a gap for large-scale video retrieval agents.

## 3.3. Technological Evolution
The field has evolved from rigid, single-pass retrieval → to decoupled retrieval-and-grounding pipelines → to tightly integrated agentic loops. The current state-of-the-art seeks to merge retrieval and reasoning into a single, self-correcting policy. VIDEOSEARCH-R1 fits precisely into this timeline by adopting a reinforcement learning paradigm to teach the model *when* to stop searching and *how* to subtly nudge its query representation toward the correct target.

## 3.4. Differentiation Analysis
Unlike previous methods that either fail silently upon retrieval error or rely on brittle text-based query rewriting, VIDEOSEARCH-R1 explicitly optimizes for **query recovery in a continuous latent space**. Its key differentiator is replacing human-readable (but semantically noisy and token-heavy) rewritten queries with compact, continuously adjustable soft tokens, trained end-to-end with downstream reasoning tasks.

---

# 4. Methodology

## 4.1. Principles
The core principle of VIDEOSEARCH-R1 is **iterative, self-correcting retrieval**. Rather than treating the search engine as a static black box, the model treats it as an external tool it interacts with repeatedly. Upon receiving a candidate video, the model verifies whether the visual evidence satisfies the query. If it mismatches, the model does not give up; instead, it generates latent "refinement tokens" that are appended to the original query, shifting the search direction subtly in the embedding space before retrying. This loop continues until a match is found or a maximum iteration limit is reached. Theoretical intuition relies on the fact that continuous vector adjustments allow for more precise semantic steering than discretized token predictions, especially when dealing with complex cross-modal alignments.

## 4.2. Core Methodology In-depth

### 4.2.1. Iterative Retrieval and Reasoning Pipeline
The framework operates in discrete turns $t \ge 1$. At each turn, given the current query $q_t$, the model invokes an external cross-modal dense embedding retriever (the video search engine $\mathcal{R}$) to fetch the top-1 candidate video $v_t$ from the corpus $\mathcal{V}$:

$$
v _ {t} = \mathcal {R} (q _ {t}) = \underset {v \in \mathcal {V}} {\arg \max} f (q _ {t}) ^ {\top} f (v),\tag{1}
$$

Here, $f(\cdot)$ denotes the encoder function of the search engine that maps both the query and video into a shared continuous embedding space. The dot product measures similarity. Crucially, retrieving the highest global similarity does not guarantee fine-grained semantic alignment with the user's intent. Therefore, the model performs a **verification step**. It processes $(q_t, v_t)$ and generates an intermediate reasoning trace $r_t$ alongside a binary matching indicator $y_{t}^{ret} \in \{'match', 'not match'\}$.

If $y_{t}^{ret} = 'not match'$, the model initiates **Soft Query Refinement (SQR)**. Instead of writing new words, the model autoregressively generates a fixed sequence of $N$ soft query tokens $q_{t}^{soft} \in \mathbb{R}^{N \times D}$, where $D$ is the hidden dimension. During decoding, the hidden state corresponding to the previous token is linearly projected and used directly as the input embedding for the next soft token. These continuous vectors are then concatenated with the original query $q_1$ to form the updated query for the next turn:

$$
q_{t+1} = [q_{1} \| q_{t}^{soft}]
$$

The refined query $q_{t+1}$ re-invoke the search engine. If $y_{t}^{ret} = 'match'$, the loop terminates, and the model proceeds to **intra-video reasoning** (temporal grounding), predicting the precise start and end timestamps $y^{\mathrm{time}}$ of the event within $v_t$.

![Fig. 6: Changes in the retrieved video as the number of soft tokens increases. The rank of the ground-truth video gradually improves as soft tokens are appended, capturing increasingly fine-grained semantics.](images/7.jpg)
*该图像是图6，展示了检索视频排名随软Token数量增加的变化。图表分为Video1、Video2和GT video三个排名主导区域。随着软Token增多，代表真实视频的绿线Rank值显著下降并稳定在高位，表明检索精度随语义细化而提升。*

### 4.2.2. Stage 1: Supervised Fine-Tuning (SFT) Cold Start
Before reinforcement learning can be applied, the model must learn structured reasoning patterns and how to generate meaningful soft tokens. This is achieved via Supervised Fine-Tuning (SFT). Using a strong Vision-Language Model (Qwen3-VL-30B-A3B-Thinking) as a teacher, high-quality Chain-of-Thought (CoT) traces $r$ are synthesized for a subset of matching and non-matching query-video pairs.

The SFT stage optimizes three objectives simultaneously:
1. **Verification Loss:** Encourages accurate reasoning traces and matching decisions.
   $$
\mathcal {L} _ {\mathrm {verif}} = - \log P (r, y ^ {\mathrm {ret}} | q, v)
$$
2. **Temporal Grounding Loss:** Applied only when a match is verified, supervising timestamp prediction.
   $$
\mathcal {L} _ {\mathrm {time}} = - \log P (y ^ {\mathrm {time}} | q, v, r, y ^ {\mathrm {ret}})
$$
3. **Retrieval Contrastive Loss (InfoNCE):** Because soft tokens lack discrete labels, they are trained using a contrastive objective. After generating $q^{\mathrm{soft}}$, the refined query $[q_1 \| q^{\mathrm{soft}}]$ is pushed closer to the ground-truth video $v$ and pulled away from negative videos $\mathcal{V}^{\mathrm{neg}}$:

   $$
\mathcal {L} _ {\mathrm {ret}} = - \log \left(\frac {\exp \Big (f \big ([ q _ {1} \| q ^ {\mathrm {soft}} ] \big) ^ {\top} f (v) \Big)}{\exp \big (f ([ q _ {1} \| q ^ {\mathrm {soft}} ]) ^ {\top} f (v) \big) + \sum_ {v ^ {-} \in \mathcal {V} ^ {\mathrm {neg}}} \exp \big (f ([ q _ {1} \| q ^ {\mathrm {soft}} ]) ^ {\top} f (v ^ {-}) \big)}\right)\tag{3}
$$

The overall SFT loss combines these:
$$
\mathcal {L} _ {\mathrm {SFT}} = \mathcal {L} _ {\mathrm {verif}} + \mathcal {L} _ {\mathrm {ret}} + \mathbb {1} _ {y ^ {\mathrm {ret}} = \text { `match`}} (\mathcal {L} _ {\mathrm {time}}).\tag{4}
$$

### 4.2.3. Stage 2: Reinforcement Learning via GRPO
SFT establishes behavioral templates but lacks direct optimization for the complex trade-offs between retrieval accuracy and grounding precision. Thus, Group Relative Policy Optimization (GRPO) is employed. The model samples multiple reasoning trajectories (rollouts) per query. Each trajectory is evaluated by a composite reward function $R_i$:

$$
R _ {i} = R _ {i} ^ {\mathrm {format}} + R _ {i} ^ {\mathrm {verif}} + R _ {i} ^ {\mathrm {ret}} + \mathbb {1} _ {y ^ {\mathrm {ret}} = \mathrm {match}}, (R _ {i} ^ {\mathrm {time}}).\tag{5}
$$

Where:
*   $R^{format}$: Rewards strict compliance with the output template (e.g., correctly wrapping thoughts in $<think>$ tags).
*   $R^{verif}$: Rewards correct identification of video-query matches.
*   $R^{ret}$: Derived from the negative InfoNCE loss ($R^{ret} = \exp(-L_{ret})$), rewarding higher semantic alignment scores.
*   $R^{time}$: Calculates the Intersection over Union (IoU) between predicted and ground-truth timestamps to encourage precise moment localization.

    The advantage $A_i$ for each sample is computed by normalizing rewards within the sampled group to reduce variance:

$$
A _ {i} = \frac {R _ {i} - \mathrm {mean} (\{R _ {j} \})}{\mathrm {std} (\{R _ {j} \})}.\tag{6}
$$

These normalized advantages guide the policy gradient updates, enabling the model to discover highly effective query refinement strategies that purely supervised imitation might miss.

---

# 5. Experimental Setup

## 5.1. Datasets
The authors evaluate VIDEOSEARCH-R1 on three benchmarks under the **Video Corpus Moment Retrieval (VCMR)** task:
1.  **ActivityNet-FIG:** Focuses on fine-grained activity recognition with diverse, often complex actions in naturalistic settings.
2.  **DiDeMo-FIG:** Contains densely captioned videos requiring precise alignment between text descriptions and short temporal segments.
3.  **Charades-FIG:** Features everyday social interactions captured in controlled environments, emphasizing fine-grained temporal localization.
    These datasets are chosen because they mandate both robust corpus-level retrieval and pixel/frame-level temporal precision, perfectly aligning with the dual-objective nature of VIDEOSEARCH-R1.

## 5.2. Evaluation Metrics
The evaluation rigorously tests both stages of the pipeline:
*   **Video Retrieval (VR):** Quantifies the ability to find the correct video file. Measured via **Recall@K (R@K)**.
    *   *Conceptual Definition:* Measures the percentage of test queries where the ground-truth video appears within the top $K$ retrieved results.
    *   *Mathematical Formula:* $R@K = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{I}(\text{rank}(q) \le K)$, where $\mathbb{I}$ is the indicator function.
    *   *Symbol Explanation:* $Q$ represents the total set of queries, and $\text{rank}(q)$ is the position of the ground-truth video for query $q$.
*   **VCMR End-to-End Performance:** Tests the joint success rate of retrieval plus grounding. Reported as **IoU/R@K**.
    *   *Conceptual Definition:* Requires the model to not only retrieve the right video but also predict a temporal interval that overlaps sufficiently with the ground truth.
    *   *Mathematical Formula:* $IoU = \frac{\text{length}(y^{pred} \cap y^{gt})}{\text{length}(y^{pred} \cup y^{gt})}$
    *   *Symbol Explanation:* $y^{pred}$ and $y^{gt}$ are the predicted and ground-truth temporal intervals (start, end). Overlap thresholds of $\{0.3, 0.5, 0.7\}$ are used.
*   **Verification Accuracy (VER):** Measures the correctness of the binary matching decision (`match` vs $not\ match$).

## 5.3. Baselines
To ensure fair comparison, two primary baselines built on the identical Qwen3-VL-2B backbone are introduced:
1.  **Zero-Shot (ZS):** The raw foundation model without any fine-tuning.
2.  **Fine-Tuned (FT):** Standard supervised fine-tuning on the target datasets without iterative retrieval or soft token generation.
    Additionally, established retrieval-specific models **CONQUER** and **SQuiDNet** are included for historical context, demonstrating that VIDEOSEARCH-R1 surpasses specialized architectures despite using a smaller 2B parameter backbone.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis
VIDEOSEARCH-R1 demonstrates substantial gains over zero-shot and fine-tuned baselines across all metrics. The iterative retrieval mechanism proves critical: while standard fine-tuning improves reasoning, it cannot recover from incorrect initial retrievals. In contrast, VIDEOSEARCH-R1's soft refinement successfully steers the search engine toward the correct video in subsequent turns. Notably, on DiDeMo-FIG, it achieves a **9.7% absolute improvement** in end-to-end VCMR performance over the fine-tuned baseline.

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Dataset</th>
<th rowspan="2">Method</th>
<th colspan="3">VCMR</th>
<th rowspan="2">VER<br>A</th>
<th colspan="4">VR</th>
</tr>
<tr>
<th>0.3/R@1</th>
<th>0.5/R@1</th>
<th>0.7/R@1</th>
<th>Acc</th>
<th>R@1</th>
<th>R@5</th>
<th>R@10</th>
<th>R@100</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="4">Charades-FIG</td>
<td>CONQUER [10]</td>
<td>-</td>
<td>1.2</td>
<td>0.7</td>
<td>-</td>
<td>2.8</td>
<td>9.0</td>
<td>14.1</td>
<td>51.7</td>
</tr>
<tr>
<td>SQuiDNet [47]</td>
<td>-</td>
<td>2.6</td>
<td>0.9</td>
<td>-</td>
<td>11.7</td>
<td>33.9</td>
<td>44.0</td>
<td>51.7</td>
</tr>
<tr>
<td>Qwen3-VL-2B (ZS)</td>
<td>12.2</td>
<td>7.2</td>
<td>2.9</td>
<td>30.0</td>
<td>21.6</td>
<td>41.8</td>
<td>51.5</td>
<td>84.2</td>
</tr>
<tr>
<td>Qwen3-VL-2B (FT)</td>
<td>12.9</td>
<td>10.4</td>
<td>7.2</td>
<td>74.7</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr>
<td></td>
<td>VIDEOSEARCH-R1</td>
<td>16.5</td>
<td>13.4</td>
<td>8.2</td>
<td>75.7</td>
<td>24.6</td>
<td>42.9</td>
<td>52.2</td>
<td>84.7</td>
</tr>
<tr>
<td rowspan="4">DiDeMo-FIG</td>
<td>CONQUER [10]</td>
<td>-</td>
<td>5.5</td>
<td>3.7</td>
<td>-</td>
<td>14.8</td>
<td>40.4</td>
<td>54.0</td>
<td>91.5</td>
</tr>
<tr>
<td>SQuiDNet [47]</td>
<td>-</td>
<td>2.9</td>
<td>0.5</td>
<td>-</td>
<td>16.9</td>
<td>44.6</td>
<td>59.3</td>
<td>91.5</td>
</tr>
<tr>
<td>Qwen3-VL-2B (ZS)</td>
<td>22.0</td>
<td>10.6</td>
<td>4.0</td>
<td>62.8</td>
<td>54.8</td>
<td>79.3</td>
<td>85.6</td>
<td>97.0</td>
</tr>
<tr>
<td>Qwen3-VL-2B (FT)</td>
<td>23.6</td>
<td>22.1</td>
<td>16.7</td>
<td>73.1</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr>
<td></td>
<td>VIDEOSEARCH-R1</td>
<td>33.3</td>
<td>30.2</td>
<td>19.7</td>
<td>74.6</td>
<td>59.0</td>
<td>82.0</td>
<td>87.8</td>
<td>97.5</td>
</tr>
<tr>
<td rowspan="4">ActivityNet-FIG</td>
<td>CONQUER [10]</td>
<td>-</td>
<td>3.0</td>
<td>1.6</td>
<td>-</td>
<td>13.5</td>
<td>36.4</td>
<td>50.0</td>
<td>89.3</td>
</tr>
<tr>
<td>SQuiDNet [47]</td>
<td>-</td>
<td>4.7</td>
<td>2.1</td>
<td>-</td>
<td>32.6</td>
<td>79.9</td>
<td>87.9</td>
<td>89.3</td>
</tr>
<tr>
<td>Qwen3-VL-2B (ZS)</td>
<td>17.2</td>
<td>10.1</td>
<td>5.8</td>
<td>63.0</td>
<td>55.1</td>
<td>78.8</td>
<td>86.7</td>
<td>98.1</td>
</tr>
<tr>
<td>Qwen3-VL-2B (FT)</td>
<td>29.1</td>
<td>19.2</td>
<td>11.4</td>
<td>83.1</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr>
<td></td>
<td>VIDEOSEARCH-R1</td>
<td>33.8</td>
<td>22.3</td>
<td>12.3</td>
<td>83.3</td>
<td>61.1</td>
<td>81.7</td>
<td>88.5</td>
<td>98.4</td>
</tr>
</tbody>
</table>

## 6.2. Ablation Studies / Parameter Analysis
The authors conduct rigorous ablation studies to validate architectural choices:
*   **Training Stages:** As shown in Table 3, Stage 1 (SFT) improves structural reasoning and basic retrieval, but temporal grounding sees marginal gains. Introducing Stage 2 (GRPO) triggers a massive leap in VCMR performance (e.g., jumping from 20.4 to 33.3 on DiDeMo-FIG 0.3/R@1), proving that reward-driven exploration is essential for fine-grained optimization.
*   **Reward Design:** Table 4 isolates the impact of individual rewards. Removing retrieval or verification rewards degrades search capability, while removing the temporal grounding reward severely harms final moment localization, confirming that each signal targets a distinct phase of the pipeline.
*   **Soft vs. Hard Query Refinement:** Perhaps the most critical finding is in Table 5. Comparing Soft Query Refinement (SQR) against the best Hard Query Refinement (HQR) variant reveals that SQR achieves superior retrieval accuracy (R@1 of 61.1 vs 57.6) while using only **8 continuous tokens** compared to HQR's verbose average of **26.8 textual tokens**. This proves that operating in continuous latent space avoids the semantic noise and token bloat inherent in discrete text rewriting.

    The following are the results from Table 3, 4, and 5 of the original paper:

    <table>
    <thead>
    <tr>
    <th rowspan="2">Method</th>
    <th colspan="3">VCMR</th>
    <th rowspan="2">VER<br>A</th>
    <th colspan="4">VR</th>
    </tr>
    <tr>
    <th>0.3/R@1</th>
    <th>0.5/R@1</th>
    <th>0.7/R@1</th>
    <th>Acc</th>
    <th>R@1</th>
    <th>R@5</th>
    <th>R@10</th>
    <th>R@100</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>Qwen3-VL-2B (ZS)</td>
    <td>22.0</td>
    <td>10.6</td>
    <td>4.0</td>
    <td>62.8</td>
    <td>54.8</td>
    <td>79.3</td>
    <td>85.6</td>
    <td>97.0</td>
    </tr>
    <tr>
    <td>VIDEOSEARCH-R1 (Stage1)</td>
    <td>20.4</td>
    <td>18.7</td>
    <td>14.0</td>
    <td>66.0</td>
    <td>57.4</td>
    <td>80.6</td>
    <td>86.8</td>
    <td>97.3</td>
    </tr>
    <tr>
    <td>VIDEOSEARCH-R1 (Stage1 + Stage2)</td>
    <td>33.3</td>
    <td>30.2</td>
    <td>19.7</td>
    <td>74.6</td>
    <td>59.0</td>
    <td>82.0</td>
    <td>87.8</td>
    <td>97.5</td>
    </tr>
    </tbody>
    </table>

    <table>
    <thead>
    <tr>
    <th rowspan="2">Stage</th>
    <th colspan="3">Rewards</th>
    <th colspan="3">VCMR</th>
    <th rowspan="2">VER<br>A</th>
    <th colspan="4">VR</th>
    </tr>
    <tr>
    <th>$R^{\text{ret}}$</th>
    <th>$R^{\text{verif}}$</th>
    <th>$R^{\text{time}}$</th>
    <th>0.3/R@1</th>
    <th>0.5/R@1</th>
    <th>0.7/R@1</th>
    <th>Acc</th>
    <th>R@1</th>
    <th>R@5</th>
    <th>R@10</th>
    <th>R@100</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>Stage 1</td>
    <td></td>
    <td></td>
    <td></td>
    <td>20.4</td>
    <td>18.7</td>
    <td>14.0</td>
    <td>66.0</td>
    <td>57.4</td>
    <td>80.6</td>
    <td>86.8</td>
    <td>97.3</td>
    </tr>
    <tr>
    <td>Stage 1 + Stage 2</td>
    <td>✓</td>
    <td></td>
    <td></td>
    <td>18.6</td>
    <td>17.3</td>
    <td>13.0</td>
    <td>65.0</td>
    <td>58.0</td>
    <td>81.4</td>
    <td>87.4</td>
    <td>97.5</td>
    </tr>
    <tr>
    <td>Stage 1 + Stage 2</td>
    <td>✓</td>
    <td>✓</td>
    <td></td>
    <td>19.3</td>
    <td>17.3</td>
    <td>13.3</td>
    <td>75.0</td>
    <td>59.7</td>
    <td>82.6</td>
    <td>88.3</td>
    <td>97.7</td>
    </tr>
    <tr>
    <td>Stage 1 + Stage 2</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>33.3</td>
    <td>30.2</td>
    <td>19.7</td>
    <td>74.6</td>
    <td>59.0</td>
    <td>82.0</td>
    <td>87.8</td>
    <td>97.5</td>
    </tr>
    </tbody>
    </table>

    <table>
    <thead>
    <tr>
    <th rowspan="2">Method</th>
    <th colspan="3">VCMR</th>
    <th rowspan="2">VER<br>A</th>
    <th colspan="4">VR</th>
    <th rowspan="2"># tokens</th>
    </tr>
    <tr>
    <th>0.3/R@1</th>
    <th>0.5/R@1</th>
    <th>0.7/R@1</th>
    <th>Acc</th>
    <th>R@1</th>
    <th>R@5</th>
    <th>R@10</th>
    <th>R@100</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>Qwen3-VL-2B (ZS)</td>
    <td>17.2</td>
    <td>10.1</td>
    <td>5.8</td>
    <td>63.0</td>
    <td>55.1</td>
    <td>78.8</td>
    <td>86.7</td>
    <td>98.1</td>
    <td>-</td>
    </tr>
    <tr>
    <td>VIDEOSEARCH-R1 + HQR</td>
    <td>33.2</td>
    <td>22.3</td>
    <td>11.9</td>
    <td>82.2</td>
    <td>57.6</td>
    <td>77.2</td>
    <td>85.4</td>
    <td>97.8</td>
    <td>26.8</td>
    </tr>
    <tr>
    <td>VIDEOSEARCH-R1 + SQR</td>
    <td>33.8</td>
    <td>22.3</td>
    <td>12.3</td>
    <td>83.3</td>
    <td>61.1</td>
    <td>81.7</td>
    <td>88.5</td>
    <td>98.4</td>
    <td>8.0</td>
    </tr>
    </tbody>
    </table>

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
VIDEOSEARCH-R1 successfully bridges the longstanding gap between coarse video retrieval and fine-grained temporal grounding. By framing the problem as an iterative, agentic interaction and introducing Soft Query Refinement, the authors demonstrate that continuous latent-space adjustments are vastly superior to discrete text rewriting for recovering failed searches. Coupled with a multi-component GRPO training regimen, the model achieves state-of-the-art performance on challenging VCMR benchmarks while maintaining computational efficiency.

## 7.2. Limitations & Future Work
The authors note that retrieval performance saturates after roughly 3 inference turns, suggesting diminishing returns beyond that point. Additionally, the framework currently relies on an external, predefined video search engine. Future iterations could explore end-to-end differentiable search engines or scaling the approach to even longer, untrimmed video streams where temporal ambiguity is higher.

## 7.3. Personal Insights & Critique
This paper represents a highly sophisticated step toward truly autonomous video agents. My primary insight is the elegant realization that **query space manipulation is better handled as a continuous vector adjustment than a linguistic translation task**. Traditional NLP assumes that fixing a bad search query means rewriting a better sentence; however, video encoders do not parse grammar—they parse semantic embeddings. Pushing the query vector closer to the target class in latent space is fundamentally more aligned with how the retrieval model operates.

Furthermore, the application of GRPO here is particularly apt. Because the reward landscape for joint retrieval and grounding is sparse and delayed (you only know if grounding succeeded if retrieval succeeded), standard supervised learning struggles to assign credit correctly. RL allows the model to "discover" that appending specific soft tokens consistently yields better downstream grounding rewards. 

One area for potential expansion lies in cross-domain generalization. While the supplement demonstrates transferability across datasets, applying SQR to domains with drastically different visual priors (e.g., medical imaging or surveillance footage) would test the robustness of the learned refinement policy. Overall, this work establishes a compelling blueprint for integrating external tools into multimodal reasoning loops without sacrificing granularity or efficiency.