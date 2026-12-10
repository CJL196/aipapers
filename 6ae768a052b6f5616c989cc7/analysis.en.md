# 1. Bibliographic Information

## 1.1. Title
**REVISOR: Beyond Textual Reflection, Towards Multimodal Introspective Reasoning in Long-Form Video Understanding**

## 1.2. Authors & Affiliations
The authors are Jiaze Li, Hao Yin, Wenhui Tan, Jingyang Chen, Boshen Xu, Yuxun Qu, Yijing Chen, Jianzhong Ju, Zhenbo Luo, and Jian Luan. Their research backgrounds span artificial intelligence, computer vision, and natural language processing. They are affiliated with **MiLM Plus, Xiaomi Inc.** and **Renmin University of China**, indicating strong industrial-academic collaboration focused on multimodal foundation models.

## 1.3. Journal/Conference & Publication Status
This work was published as a preprint on **arXiv** on November 17, 2025. As a preprint, it has undergone peer review but has not yet been officially assigned to a specific top-tier conference or journal. Given the rapid pace of multimodal AI research, preprints often represent cutting-edge developments that are highly influential in the community prior to formal publication.

## 1.4. Abstract Summary
The abstract identifies a critical gap in current multimodal large language models (MLLMs): existing self-reflection mechanisms rely solely on text-based re-evaluation, which fails in long-form video understanding due to the rich, dynamic nature of visual inputs and the lack of cross-modal interaction during reflection. To address this, the authors propose **REVISOR**, a tool-augmented two-stage framework that enables collaborative introspection across textual and visual modalities. They also introduce the **Dual Attribution Decoupled Reward (DADR)** mechanism integrated into Group Relative Policy Optimization (GRPO) reinforcement learning, which ensures causal alignment between the model's reasoning and the selected video evidence. Experiments show REVISOR significantly improves long-form video understanding on four major benchmarks without requiring additional supervised fine-tuning (SFT) or external models.

## 1.5. Original Source Link
Official arXiv page: https://arxiv.org/abs/2511.13026
PDF link: https://arxiv.org/pdf/2511.13026v3
Status: Preprint (Open Access)

# 2. Executive Summary

## 2.1. Background & Motivation
Multimodal reasoning is essential for applications like scientific figure interpretation, geometric reasoning, and complex vision-language tasks. When reinforcement learning (RL)-based reasoning strategies are transferred from text-only models to multimodal settings, they often underperform compared to simpler "fast-thinking" models. This degradation stems from how MLLMs currently operate: they typically generate outputs under a **token-level Markov assumption**, meaning they rely heavily on local contextual dependencies rather than global logical consistency. This locality leads to repetitive or incorrect reasoning steps.

Self-reflection mechanisms were introduced to mitigate this by guiding models to review, evaluate, and revise their reasoning trajectories. However, nearly all existing multimodal reflection methods remain **text-driven**. They do not re-evaluate the original visual inputs. When applied to long-form video understanding, these text-only methods paradoxically degrade performance. The authors identify two root causes: (1) long-form videos contain significantly richer and more dynamic visual information than static images, making pure text re-evaluation insufficient to correct errors; (2) text-only mechanisms lack cross-modal interaction, preventing the model from fully integrating visual cues during reflection. Motivated by this, the paper proposes a genuinely multimodal reflective reasoning framework.

## 2.2. Main Contributions / Findings
The paper makes three primary contributions:
1. **Diagnosis of Text-Only Reflection Failure:** The authors empirically and theoretically demonstrate why conventional text-based self-reflection mechanisms fail in long-form video scenarios, highlighting the necessity of visual re-evaluation.
2. **REVISOR Framework:** They propose a novel two-stage, tool-augmented multimodal reflection framework that transforms text-centric reflection into a cross-modal introspective process. It dynamically identifies critical video segments, densifies their frame sampling, and refines reasoning based on both initial traces and new visual evidence.
3. **Dual Attribution Decoupled Reward (DADR):** They design a specialized reward mechanism integrated into RL training. DADR decouples the reward for identifying the correct video segment from the final answer verification, enforcing causal alignment between selected evidence and correct reasoning. This enables the model to learn precise visual retrieval during reinforcement learning without supervised fine-tuning.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To fully comprehend this paper, readers should understand several core concepts:
*   **Multimodal Large Language Models (MLLMs):** AI systems capable of processing and generating responses across multiple data modalities, primarily text and images/video. Unlike traditional language models, MLLMs feature visual encoders that convert pixels into embeddings, which are then projected into the language model's semantic space for joint reasoning.
*   **Long-Form Video Understanding:** Refers to analyzing video content lasting minutes to hours. The primary challenge lies in managing massive visual context while maintaining temporal coherence and focusing on query-relevant events without being overwhelmed by redundant footage.
*   **Self-Reflection Mechanisms:** Inspired by human cognitive processes, these mechanisms prompt AI models to generate an initial chain-of-thought (reasoning trace), critically evaluate its own output, and iteratively refine it before producing a final answer. This reduces hallucination and logical fallacies.
*   **Group Relative Policy Optimization (GRPO):** A modern reinforcement learning algorithm used for training LLMs/MLLMs. Unlike standard Proximal Policy Optimization (PPO), GRPO eliminates the need for a separate critic model. It estimates the advantage function by comparing multiple sampled responses within a group relative to their mean, making training more memory-efficient and stable.
*   **Temporal Video Grounding:** A downstream task where the goal is to locate the exact time interval in a long video that corresponds to a given natural language description or question. It serves as a proxy for evaluating a model's ability to retrieve critical visual evidence.

## 3.2. Previous Works & Technological Evolution
Prior research on multimodal reasoning has largely followed a text-centric trajectory. **VL-Rethinker** ([42]) pioneered reinforcement learning-based self-reflection for vision-language models but restricted its revision phase to textual reasoning traces. Similarly, **Video-R1** ([8]) and **SRPO** ([41]) enhanced multimodal reasoning through RL but did not explicitly incorporate visual re-sampling during reflection.

In long-video understanding, early approaches relied on **external-model augmentation** (e.g., using CLIP for static keyframe selection) or **agentic frameworks** (e.g., VideoAgent, VideoTree) that hierarchically searched for relevant segments. More recent methods attempted **model-internalized selection**, embedding frame selection directly into the reasoning loop. However, none systematically combined iterative visual re-examination with structured reflection rewards. REVISOR bridges this gap by treating visual segment localization as an intrinsic part of the reflective reasoning loop rather than a preprocessing step.

## 3.3. Differentiation Analysis
Unlike VL-Rethinker, which only revisits text, REVISOR introduces a **tool-augmented visual workflow**. Instead of passively re-reading its own words, the model actively invokes a `temporal_zoom_in_tool` to extract high-density frames from a self-proposed temporal interval. Furthermore, unlike standard RL fine-tuning that only rewards final answers, REVISOR's DADR mechanism provides explicit credit for selecting causally sufficient video segments. This shifts the paradigm from reactive text correction to proactive multimodal evidence gathering.

# 4. Methodology

## 4.1. Core Principles
The fundamental intuition behind REVISOR is that human experts do not solve complex long-video questions by merely rereading their initial notes; they go back to watch the critical scenes again. Formally, the method operates on a **two-stage introspective reasoning pipeline** coupled with a **decoupled reward signal**. Stage 1 generates a coarse reasoning path and pinpoints uncertain/ambiguous temporal intervals. Stage 2 densifies the visual sampling within those intervals and performs cross-modal refinement. The training objective uses GRPO augmented with DADR to optimize both answer accuracy and evidence retrieval precision simultaneously.

## 4.2. Two-Stage Tool-Augmented Multimodal Reflection
The architectural flow consists of three sequential operational phases. I will explain each step alongside its corresponding mathematical formulation.

**Phase 1: Initial Inference and Visual Review Proposal**
Given a long-form video $V$ and a user question $Q$, the system first mitigates computational and context-length bottlenecks by performing **sparse, uniform frame sampling**. This produces an initial low-resolution frame set $F_{init} = \{f_1, f_2, \ldots, f_N\}$, where $N$ is the number of sampled frames.
The Multimodal Large Language Model, denoted as $\mathcal{M}$, receives $(Q, F_{init})$ and is prompted to perform chain-of-thought reasoning. Crucially, the model is instructed to output not only its preliminary reasoning trace but also the temporal segment it deems most critical or ambiguous. This yields a structured tuple $(T_{init}, S)$, where $T_{init}$ is the textual reasoning trace and $S = [t_{start}, t_{end}]$ specifies the start and end timestamps of the proposed review interval. The process is formalized as:
$$
(T_{init}, S) = \mathcal{M}_{infer}(Q, F_{init})
$$
Here, $\mathcal{M}_{infer}$ represents the MLLM operating in initial inference mode. The segment proposal emerges naturally from the model's internal uncertainty mapping during $T_{init}$.

**Phase 2: Visual Toolbox Call (Dense Re-Sampling)**
Once the temporal interval $S$ is identified, the REVISOR framework triggers an external **Visual Toolbox**, denoted as $\mathcal{T}$. The toolbox's role is to perform targeted, high-density re-sampling exclusively within the boundaries of $S$. Using a higher temporal resolution (e.g., increased frames-per-second) compared to the initial sparse sampling, it extracts a refined frame sequence $F_{review}$. This step offloads the heavy lifting of frame extraction, allowing the LLM to focus purely on semantic integration. The operation is defined as:
$$
F_{review} = \mathrm{SampleDense}(V, [t_{start}, t_{end}])
$$
where $\mathrm{SampleDense}(\cdot)$ denotes the high-frequency sampling function restricted to the query range.

**Phase 3: Reflective Reasoning and Answer Refinement**
In the final stage, the MLLM is invoked again in a **reflection mode**, $\mathcal{M}_{reflect}$. The input context is enriched with three components: (1) the original question $Q$, (2) the initial reasoning trace $T_{init}$, and (3) the newly acquired dense visual evidence $F_{review}$. By exposing the model to both its own preliminary thoughts and the high-fidelity visual ground truth for the specific interval, REVISOR enables in-context self-correction. The model validates hypotheses, resolves ambiguities, and synthesizes a final response. This is formalized as:
$$
(T_{refine}, A_{final}) = \mathcal{M}_{reflect}(Q, T_{init}, F_{review})
$$
where $T_{refine}$ is the refined reasoning trace and $A_{final}$ is the optimized answer. This mirrors expert analytical workflows: overview $\rightarrow$ pinpoint $\rightarrow$ deep dive $\rightarrow$ conclusion.

## 4.3. Dual Attribution Decoupled Reward (DADR) Training Strategy
Training REVISOR end-to-end using only final-answer verification creates a sparse and imbalanced reward landscape. If the model correctly identifies the segment $S$ but fails the final derivation, or vice versa, standard reinforcement learning struggles to attribute credit accurately. To solve this, the authors decouple the reward signal into two distinct components within the GRPO optimization loop.

The overall policy $\pi_{\theta}$ parameterized by $\theta$ generates a complete reasoning trajectory $\tau = (T_{init}, S, T_{refine}, A_{final})$ based on input `(Q, V)`. The base RL objective maximizes expected cumulative reward:
$$
J(\theta) = \mathbb{E}_{(Q, V) \sim \mathcal{D}, \tau \sim \pi_{\theta} | (Q, V)} [\mathcal{R}(\tau)]
$$
However, instead of a scalar reward, REVISOR employs the **Dual Attribution Decoupled Reward**:
$$
\mathcal{R}(\tau) = \lambda_1 R_{final} + \lambda_2 R_{causal}
$$
Here, $\lambda_1$ and $\lambda_2$ are hyperparameters balancing the two reward streams.
*   $R_{final}$ is a standard binary verification reward: it equals `1` if $A_{final}$ matches the ground truth $A^{*}$, and `0` otherwise. This targets the ultimate answer accuracy objective.
*   $R_{causal}$ is the **Causal Segment Sufficiency Reward (CSSR)**. It enforces that the selected segment $S$ actually contains all necessary visual information to derive the correct answer independently.

    To compute $R_{causal}$, the framework conducts a sufficiency test. Using the same MLLM in a specific prediction mode $\mathcal{M}_{suff}$, the model is queried *only* with the original question and the dense visual evidence from the proposed segment, completely ignoring $T_{init}$ and $A_{final}$:
$$
\hat{A} = \mathcal{M}_{suff}(Q, F_{review})
$$
If this isolated attribution answer $\hat{A}$ exactly matches the ground truth $A^{*}$, the causal reward is granted:
$$
R_{causal} = \mathbb{I}(\hat{A} = A^{*})
$$
where $\mathbb{I}(\cdot)$ is the indicator function returning `1` for true and `0` for false. 

By integrating $R_{causal}$ into GRPO, the model learns that merely guessing the correct timestamp is insufficient; it must retrieve temporally precise segments that are causally sufficient for answering the query. This explicitly discourages reliance on irrelevant background footage or spurious correlations, directly optimizing the model's multimodal reasoning consistency.

# 5. Experimental Setup

## 5.1. Datasets
The training corpus comprises **25,000 samples** curated from three distinct task categories to ensure diverse reasoning patterns:
1.  **Short Video QA (20,000 samples):** Aggregated from LLaVA-Video-178K, CLEVRER, NExT-QA, PerceptionTest, and STAR. These provide foundational visual comprehension and object/action tracking skills.
2.  **Temporal Grounding (2,500 samples):** Sourced directly from TimeRFT. This teaches the model the critical skill of isolating precise chronological boundaries for specific queries.
3.  **Grounded Video QA (2,000 samples):** Randomly selected from CG-Bench and ReXTime. These datasets require complex temporal reasoning and clue-grounded justification, directly aligned with the REVISOR reflection objective.

    These datasets were chosen because long-form video understanding fundamentally decomposes into visual recognition, temporal localization, and cross-modal logical synthesis. Covering all three ensures the RL agent generalizes across different reasoning complexities.

## 5.2. Evaluation Metrics
The paper evaluates performance using two primary metric families:
1.  **Accuracy (%):** Used for video QA tasks (VideoMME, LongVideoBench, MLVU, LVBench). Conceptually, it measures the percentage of questions answered correctly. It focuses on overall semantic comprehension and logical deduction capability. Formula: $\text{Accuracy} = \frac{\text{Number of Correct Answers}}{\text{Total Number of Questions}} \times 100\%$.
2.  **mIoU and Recall@K (R@K):** Used for temporal video grounding tasks (Charades-STA, NExT-GQA). 
    *   **Conceptual Definition:** mIoU (mean Intersection over Union) quantifies the overlap between the predicted time interval and the ground-truth interval. R@K measures the proportion of predictions where the overlap ratio exceeds a threshold $K$ (typically `0.5` or `0.7`). These metrics focus on precise temporal localization ability.
    *   **Mathematical Formula (mIoU):** For a single query, $\text{IoU} = \frac{|[t_{pred}^{start}, t_{pred}^{end}] \cap [t_{gt}^{start}, t_{gt}^{end}]|}{|[t_{pred}^{start}, t_{pred}^{end}] \cup [t_{gt}^{start}, t_{gt}^{end}]|}$. The benchmark reports the average IoU across all queries.
    *   **Symbol Explanation:** $t_{pred}$ denotes predicted start/end times; $t_{gt}$ denotes ground truth start/end times; $|\cdot|$ represents the duration of the temporal intersection/union.

## 5.3. Baselines & Model Configuration
**Base Model:** Qwen2.5-VL-7B (7 billion parameters), a state-of-the-art open-source vision-language model.
**Training Configuration:** Single-stage RL using the verl framework extended to support REVISOR. Following DAPO methodology, KL regularization is removed from GRPO. Hyperparameters: $\lambda_1 = 0.6$, $\lambda_2 = 0.3$, AdamW optimizer, learning rate $1 \times 10^{-6}$, batch size 32, 8 rollouts per batch, max 8192 video tokens for inputs/reviews. Total optimization steps: 792.
**Baselines:** Commercial giants (Gemini-1.5-Pro, GPT-4o), closed/open-source specialized models (ShareGPT4Video, Video-LLaVA, LongVA, LongVU, Vamba, LLaVA-OneVision, Hour-LLaVA, VideoChat-Flash, NVILA, Open-o3-Video, Video-MTR, Video-R1, LongVILA-R1, TVG-R1), and text-reflection counterparts (VL-Rethinker, custom text-only Qwen2.5-VL trained on video data). These baselines represent the full spectrum of commercial API limitations, architectural innovations, and prior RL/text-reflection approaches.

# 6. Results & Analysis

## 6.1. Core Results Analysis
REVISOR demonstrates consistent improvements across all long-form video benchmarks without supplementary SFT or external modules. On **VideoMME**, it achieves 65.7%, outperforming the base model by 1.4%. Notably, gains are larger on the "Long" subset (+2.8%) and **MLVU** (+2.5%), confirming that as video duration increases, accurate visual re-evaluation becomes exponentially more valuable. Compared to pure text-reflection RL methods like VL-Rethinker, REVISOR gains 3.6%, empirically validating the thesis that textual rethinking alone cannot resolve visual ambiguities in long videos.

For temporal grounding, REVISOR excels at pinpointing critical moments. On Charades-STA, it reaches 51.4% mIoU, surpassing SFT-based iMOVE and RL-based TVG-R1 by significant margins. This proves that the DADR mechanism successfully trains the model to retrieve causally sufficient evidence rather than relying on broad, uninformative context.

## 6.2. Data Presentation (Tables)
The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Model Size</th>
<th rowspan="2">Video Tokens</th>
<th colspan="2">VideoMME</th>
<th rowspan="2">LongVideoBench</th>
<th rowspan="2">MLVU</th>
<th rowspan="2">LVBench</th>
</tr>
<tr>
<th>Long</th>
<th>Overall</th>
</tr>
</thead>
<tbody>
<tr><td>Gemini-1.5-Pro</td><td>-</td><td>-</td><td>67.4</td><td>75</td><td>64</td><td>-</td><td>-</td></tr>
<tr><td>GPT4o</td><td>-</td><td>-</td><td>65.3</td><td>71.9</td><td>66.7</td><td>64.6</td><td>-</td></tr>
<tr><td>ShareGPT4Video</td><td>8B</td><td>-</td><td>37.9</td><td>43.6</td><td>39.7</td><td>46.4</td><td>-</td></tr>
<tr><td>Video-LLaVA</td><td>7B</td><td>-</td><td>38.1</td><td>40.4</td><td>39.1</td><td>47.3</td><td>-</td></tr>
<tr><td>LongVA</td><td>7B</td><td>224K</td><td>47.6</td><td>54.3</td><td>-</td><td>56.3</td><td>-</td></tr>
<tr><td>LongVU</td><td>7B</td><td>8K</td><td>59.5</td><td>60.6</td><td>-</td><td>65.4</td><td>-</td></tr>
<tr><td>Vamba</td><td>10B</td><td>-</td><td>-</td><td>57.8</td><td>55.9</td><td>65.9</td><td>42.1</td></tr>
<tr><td>LLaVA-OneVision</td><td>7B</td><td>6K</td><td>-</td><td>46.7</td><td>56.4</td><td>64.7</td><td>-</td></tr>
<tr><td>Hour-LLaVA</td><td>7B</td><td>-</td><td>55</td><td>63.6</td><td>60.4</td><td>-</td><td>45.6</td></tr>
<tr><td>VideoChat-Flash</td><td>7B</td><td>8K</td><td>55.4</td><td>65.3</td><td>-</td><td>74.7</td><td>48.2</td></tr>
<tr><td>NVILA</td><td>8B</td><td>8K</td><td>54.8</td><td>64.2</td><td>70.1</td><td>57.7</td><td>-</td></tr>
<tr><td>Open-o3-Video</td><td>7B</td><td>2K</td><td>54.9</td><td>63.6</td><td>-</td><td>-</td><td>-</td></tr>
<tr><td>Video-MTR</td><td>7B</td><td>4K</td><td>51.0</td><td>59.0</td><td>-</td><td>48.4</td><td>-</td></tr>
<tr><td>Video-R1</td><td>7B</td><td>8K</td><td>-</td><td>61.4</td><td>-</td><td>-</td><td>-</td></tr>
<tr><td>LongVILA-R1</td><td>7B</td><td>-</td><td>55.2</td><td>65.1</td><td>58</td><td>-</td><td>-</td></tr>
<tr><td>VL-Rethinker</td><td>7B</td><td>8K</td><td>51.9</td><td>62.1</td><td>56.4</td><td>63.2</td><td>37.2</td></tr>
<tr><td>Qwen2.5-VL*</td><td>7B</td><td>8K</td><td>53.2</td><td>63.4</td><td>57.4</td><td>69</td><td>39.2</td></tr>
<tr><td>Qwen2.5-VL*</td><td>7B</td><td>8K</td><td>53.4</td><td>64.3</td><td>56.5</td><td>67.3</td><td>40.2</td></tr>
<tr><td><b>Ours</b></td><td>7B</td><td>8K</td><td><b>56.2 ↑2.8</b></td><td><b>65.7 ↑1.4</b></td><td><b>57.5 ↑1.0</b></td><td><b>69.8 ↑2.5</b></td><td><b>42 ↑1.8</b></td></tr>
</tbody>
</table>

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="2">Charades-STA</th>
<th colspan="2">NExT-GQA</th>
</tr>
<tr>
<th>R@0.7</th>
<th>mIoU</th>
<th>R@0.7</th>
<th>mIoU</th>
</tr>
</thead>
<tbody>
<tr><td>Qwen2.5-VL-7B</td><td>15.5</td><td>36.9</td><td>7.5</td><td>20.9</td></tr>
<tr><td>VTimeLLM</td><td>14.7</td><td>34.6</td><td>9.7</td><td>24.4</td></tr>
<tr><td>iMOVE</td><td>26.1</td><td>47.3</td><td>-</td><td>-</td></tr>
<tr><td>TimeChat</td><td>13.4</td><td>-</td><td>6.2</td><td>20.6</td></tr>
<tr><td>VideoChat-TPO</td><td>18.4</td><td>38.2</td><td>8.2</td><td>27.7</td></tr>
<tr><td>TVG-R1</td><td>23.9</td><td>46.7</td><td>10</td><td>29.3</td></tr>
<tr><td><b>Ours</b></td><td><b>31.8</b></td><td><b>51.4</b></td><td><b>11.9</b></td><td><b>33.2</b></td></tr>
</tbody>
</table>

## 6.3. Ablation Studies & Parameter Analysis
**DADR Mechanism Validation:** Table 3 demonstrates that removing causal rewards ($\lambda_2 = 0$) catastrophically drops Video-MME performance to 62.2%, even falling below the base model (64.3%). This confirms that without explicit guidance on segment sufficiency, GRPO cannot navigate the sparse reward landscape to locate useful video intervals. Conversely, overly emphasizing causal rewards ($\lambda_2 > \lambda_1$) boosts temporal grounding but harms long-video reasoning (e.g., MLVU drops to 68.7%), as the model optimizes for pinpointing segments at the expense of synthesizing them into coherent answers. The optimal balance $\lambda_1=0.6, \lambda_2=0.3$ ensures robust localization and effective reasoning utilization.

**Data Composition:** Table 4 shows performance scales positively with dataset diversity. Including Grounded Video QA datasets (CG-Bench, ReXTime) pushes MLVU accuracy to 69.8%. Notably, training purely on short-video QA still improves NExT-GQA grounding by 4.1%, proving that the DATR mechanism inherently teaches precise temporal retrieval capabilities transferable across domains.

## 6.4. Extended Analysis (Visual vs Text Reflection)
To validate their core hypothesis, the authors analyzed the evolution of generated reasoning traces during training. Figure 4 (left) shows that as RL progresses, the length of textual reflection steadily decreases, while the duration of reviewed video segments initially expands (to ensure coverage) and then contracts (to focus on minimal sufficient evidence). This quantitatively proves that long-form video reasoning relies critically on **visual re-examination** rather than textual deliberation. Furthermore, artificially forcing longer textual reasoning via prompts degraded performance (Figure 4, right), reinforcing that adding ineffectual textual loops harms rather than helps video comprehension. Finally, Figure 5 confirms REVISOR retrieves key moments with higher accuracy than dedicated temporal grounding RL models, validating DADR's effectiveness in isolating salient visual cues.

![Figure 1. Operational workflow of the proposed REVISOR framework, contrasting it with traditional reflection mechanisms. The top panel illustrates a typical traditional approach, often employing a text-based re-evaluation mechanism. In contrast, the bottom panel details the REVISOR framework. This process involves two distinct stages: (1) Initial Inference, which generates a preliminary reasoning trace and identifies critical regions for detailed analysis; and (2) Reflective Reasoning, which integrates this initial trace with newly sampled, fine-grained visual evidence to yield a refined and robust final prediction.](images/1.jpg)
*Figure 1 from the original paper illustrates the REVISOR workflow, contrasting traditional text-based reflection with the proposed two-stage multimodal process.*

![Figure 3. Overview of the Dual-Attribution Decoupled Reward Mechanism (DADR). Final Answer Verification Reward (top) is derived from verifying the correctness of the model's synthesized final answer, directly targeting the accuracy objective of the reflective stage. Conversely, Causal Segment Sufficiency Reward (bottom) is granted upon verifying an attribution answer derived exclusively from reviewed video segments, thereby guiding the model to identify and utilize segments highly pertinent to the user query.](images/5.jpg)
*Figure 3 from the original paper details the DADR mechanism, showing how final answer verification and causal segment sufficiency rewards operate in parallel to guide RL training.*

![该图像是展示REVISOR模型训练过程的折线与柱状组合图。横轴为训练步数，左侧纵轴表示视频片段时长（分钟），右侧纵轴表示反思内容长度（token）。图中显示，随着训练进行，40步平均的视频片段时长与反思内容长度均呈下降趋势并趋于稳定，表明模型逐渐聚焦于关键视觉证据。](images/6.jpg)
*Figure 4 (left panel) from the original paper tracks training progress, demonstrating that textual reflection length consistently decreases while optimal video segment duration stabilizes, proving visual reflection dominates long-form reasoning.*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
This paper successfully diagnoses a critical bottleneck in multimodal AI: text-only self-reflection is fundamentally mismatched with the dynamic, high-bandwidth nature of long-form video understanding. By introducing REVISOR, the authors transform reflection into a proactive, tool-augmented, cross-modal introspection process. The coupled DADR training strategy solves the credit assignment problem in RL, enabling models to autonomously learn when and where to visually re-examine content. Extensive experiments prove that REVISOR reliably enhances reasoning accuracy, temporal grounding precision, and evidence retrieval capability across major benchmarks, establishing a new paradigm for post-training multimodal reasoning.

## 7.2. Limitations & Future Work
The authors implicitly acknowledge several constraints:
1.  **Computational Overhead:** While REVISOR avoids external models, the two-stage inference and dense re-sampling increase latency and token consumption compared to zero-shot or fast-thinking baselines.
2.  **Temporal Window Rigidity:** The framework relies on fixed temporal intervals $[t_{start}, t_{end}]$. Videos often contain spatially important but temporally continuous actions that a rigid zoom-in might fragment or miss contextual transitions.
3.  **Tool Dependency:** The success hinges on the `temporal_zoom_in_tool` functioning flawlessly. Robustness to sampling artifacts or extreme motion blur remains an open challenge.
    Future work could explore adaptive frame selection (beyond temporal bounding boxes), spatial-temporal attention gating during reflection, and distillation techniques to compress the multi-stage process into a single forward pass for deployment efficiency.

## 7.3. Personal Insights & Critique
**Inspiration & Transferability:** The core insight—that reflection modality must match input complexity—is highly generalizable. It strongly suggests applying similar "modality-matched reflection" to audio reasoning (auditory re-listening vs. textual self-correction) or document QA (re-scanning specific PDF regions vs. re-reading summaries). The DADR mechanism is particularly elegant; decoupling intermediate evidence rewards from final answer rewards is a principled solution to the sparse reward problem in RLHF.

**Critical Assessment:** The empirical results are robust, and the ablation studies thoroughly justify architectural choices. However, the reliance on a fixed maximum token budget (8192) during the reflection stage means extremely long videos or highly granular questions may still face context truncation despite dynamic sampling. Additionally, while the paper proves visual reflection outperforms textual reflection, it does not explore hybrid approaches where lightweight textual verification coexists with targeted visual re-inspection. Nevertheless, REVISOR represents a mature, well-validated step toward cognitively plausible multimodal agents, shifting the field from passive generation to active, evidence-grounded investigation.