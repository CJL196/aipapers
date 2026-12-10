# 1. Bibliographic Information

## 1.1. Title
**VIDEOTREE: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos**

The central topic is a **training-free framework** for long-form video understanding. It constructs a **query-adaptive hierarchical tree representation** from video keyframes to efficiently and effectively answer questions about long videos using a Large Language Model (LLM).

## 1.2. Authors
Ziyang Wang*, Shoubin Yu*, Elias Stengel-Eskin*, Jaehong Yoon, Feng Cheng, Gedas Bertasius, Mohit Bansal (*Equal contribution).

All authors are affiliated with the **UNC Chapel Hill** (University of North Carolina at Chapel Hill). The research backgrounds of the group span **vision-language reasoning**, **video understanding**, and **large language model (LLM) reasoning**, as evidenced by their previous work on hierarchical video embeddings, captioning, and long-range video QA.

## 1.3. Journal/Conference
This paper is a **preprint** published on **arXiv** (arXiv:2405.19209). It has not been formally published in a peer-reviewed conference or journal as of the current date. The work is likely submitted to a top-tier venue in computer vision or natural language processing (e.g., CVPR, NeurIPS, ACL, ECCV). Given the authors’ reputation and the quality of the work, it has high potential for acceptance.

## 1.4. Publication Year
2024.

## 1.5. Abstract
The paper proposes **VIDEOTREE**, a **training-free** framework for LLM reasoning over long videos. It addresses two main challenges: **informational overload** (redundant video frames) and the **lack of hierarchical structure** in existing methods. VIDEOTREE first uses **adaptive breadth expansion** to dynamically select keyframes relevant to the query. Then, **relevance-guided depth expansion** builds a tree-based representation that captures coarse-to-fine details. Finally, the hierarchical query-relevant information is fed into an LLM for reasoning. The method achieves strong accuracy on EgoSchema (61.1%), NExT-QA (75.6%), and Video-MME (long split), outperforming many proprietary models like GPT-4V, and does so with less inference time.

## 1.6. Original Source Link
- **Official source:** https://arxiv.org/abs/2405.19209
- **PDF:** https://arxiv.org/pdf/2405.19209.pdf
- **Project page:** https://videotree2024.github.io/

  Publication status: **Preprint** on arXiv (not yet peer-reviewed).

---

# 2. Executive Summary

## 2.1. Background & Motivation

### 2.1.1. Core Problem
Long-form video understanding is extremely challenging because videos can be **30 minutes to an hour long** and contain huge amounts of **redundant or irrelevant information**. When a user asks a question about such a video, an AI system must (i) **find the relevant parts** without being overwhelmed by irrelevant frames, and (ii) **capture fine-grained details** when needed, while ignoring irrelevant details in other parts.

### 2.1.2. Why Important?
With the explosion of long video content (e.g., ego-centric videos, movie analysis, surveillance), there is a pressing need for models that can reason over long videos without expensive per-video training. Existing training-free methods (e.g., LLoVi, VideoAgent) either sample frames **uniformly** (leading to overload) or treat the video as a **flat list** of frames (missing hierarchical structure). They fail to **adaptively zoom into informative regions** and ignore the fact that some video segments are “information-dense” (need many frames) while others are “information-sparse” (need few frames).

### 2.1.3. Entry Point & Innovation
The key insight is to leverage the **inherent hierarchical structure of videos** (scenes, events, sub-events) in a **top-down, coarse-to-fine** manner. Instead of starting from all frames, VIDEOTREE first identifies rough **clusters** of frames relevant to the query, then **recursively sub-clusters** those clusters to get finer details. This is inspired by human behavior: when watching a long video, we first skim for the general area of interest, then watch the relevant parts more carefully.

## 2.2. Main Contributions / Findings

1. **Proposal of VIDEOTREE** – a training-free, adaptive, hierarchical framework that constructs a **tree-based representation** of video for LLM reasoning.
2. **Adaptive Breadth Expansion** – dynamically determines how many keyframes to sample by iteratively clustering, captioning, and scoring relevance until enough information is gathered.
3. **Relevance-guided Depth Expansion** – for clusters deemed relevant, recursively sub-clusters to extract finer details; for irrelevant clusters, stops expanding, thus saving computation.
4. **Strong empirical results** – Outperforms existing training-free methods on EgoSchema, NExT-QA, and Video-MME (long split), often with **fewer captions and less inference time**.
5. **Efficiency–effectiveness trade-off** – VIDEOTREE achieves better accuracy with fewer frames than uniform-sampling baselines such as LLoVi and VideoAgent.

   ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### 3.1.1. What is a “Training-Free” Approach for Video Understanding?
Traditional video QA models require **end-to-end training** on large video-text datasets, which is expensive and may not generalize to unseen video domains. **Training-free** methods avoid this by using **off-the-shelf** components:
- A **vision-language model (VLM)** (e.g., CLIP, LLaVA) that can caption a single image or short clip.
- A **large language model (LLM)** (e.g., GPT-4) that can reason over text descriptions.

  The pipeline is: sample frames from video → caption each frame with VLM → feed all captions as text into LLM → LLM answers the question. This approach is modular and can be improved by swapping components.

### 3.1.2. Keyframe Selection & Clustering
**Keyframes** are representative frames from a video. Instead of processing every frame (which is costly), we select a subset. Simple methods sample uniformly (e.g., every 1 second). More advanced methods use **visual clustering** (e.g., K-Means) to group similar frames, then pick the frame closest to the cluster centroid as the keyframe. This reduces redundancy.

**K-Means Clustering** (from the paper):
- Given a set of frame features $f_1, f_2, ..., f_n$ (each is a vector from a visual encoder like CLIP), we want to partition them into $k$ clusters $\{C_1, ..., C_k\}$.
- The algorithm finds cluster centroids $\{c_1, ..., c_k\}$ such that the sum of squared distances from each point to its assigned centroid is minimized.

### 3.1.3. Hierarchical Structure of Video
Long videos naturally have a **hierarchical** structure: a top-level **scene** (e.g., “kitchen”) → sub-events (e.g., “washing dishes”, “drying dishes”) → fine-grained actions (e.g., “opening the faucet”, “scrubbing plate”). This structure is often ignored by methods that treat video as a flat list of frames.

### 3.1.4. Vision-Language Models (VLM)
A VLM (e.g., LaViLa, CogAgent, LLaVA) can take an image (or short video clip) and generate a natural language description. For example, given a frame of a person holding a phone, the VLM might output: “A person is looking at a smartphone screen.”

### 3.1.5. Relevance Scoring with LLM
Given a set of captions (each describing a cluster) and a question, we can ask an LLM (e.g., GPT-4) to assign a relevance score (e.g., 1 = not relevant, 2 = somewhat relevant, 3 = highly relevant) to each caption. This allows the system to focus on the most promising parts of the video.

## 3.2. Previous Works

### 3.2.1. Structural Video Representation
Earlier works like **HierVL** (Ashutosh et al., 2023) and **VideoReCap** (Islam et al., 2024) also attempt to capture hierarchical video structure. However, they are **bottom-up**: they first extract fine-grained details at the clip level, then aggregate into higher-level representations. This is computationally heavy because they process all details first. VIDEOTREE is **top-down**: it starts coarse and only drills down where needed, making it more efficient.

### 3.2.2. Video Understanding with LLMs (Training-Free)
- **LLoVi** (Zhang et al., 2023): Uses dense frame captions (every 1 second) and then an LLM summarizes. Suffers from information overload.
- **VideoAgent** (Wang et al., 2024): Uses an LLM as an agent to iteratively select frames via a search process. It is non-hierarchical and can be slow.
- **LangRepo** (Kahatapitiya et al., 2024): Uses a language repository of captions but lacks adaptive depth.

  All these treat the video as a flat list of frames. VIDEOTREE innovates by introducing a **tree** structure.

## 3.3. Technological Evolution

The field has evolved:
1. **End-to-end trained models** (e.g., Video-LLaVA) – good performance but require large-scale training.
2. **Training-free pipelines** (LLoVi, VideoAgent) – modular, no training, but inefficient or flat.
3. **VIDEOTREE** – introduces hierarchical, query-adaptive selection while still training-free.

## 3.4. Differentiation Analysis

VIDEOTREE differs from prior work in three key ways:
- **Adaptive keyframe count**: Instead of fixed uniform sampling, it increases the number of clusters iteratively until enough relevant information is found.
- **Hierarchical depth**: It builds a tree where each node expands into finer sub-clusters only if the parent cluster is relevant, enabling coarse-to-fine reasoning.
- **Efficiency**: By focusing computation only on relevant parts, it uses fewer captions and fewer LLM calls while achieving higher accuracy.

  ---

# 4. Methodology

## 4.1. Principles

The core idea is **top-down, query-adaptive hierarchy**. We start with a coarse set of clusters covering the whole video. We identify clusters that are relevant to the query. For those clusters, we recursively break them into smaller clusters to get more detail. For irrelevant clusters, we stop. This produces a tree where each leaf node corresponds to a keyframe caption, and the total number of captions is automatically adapted to the query and video content. Finally, we flatten the tree into a temporally ordered list of captions and feed them to the LLM.

## 4.2. Core Methodology In-depth (Layer by Layer)

The entire pipeline is shown in Figure 1 of the original paper (reproduced below). It consists of three steps: **Adaptive Breadth Expansion**, **Relevance-guided Depth Expansion**, and **LLM Video Reasoning**.

![img-0.jpeg](images/1.jpeg)
*该图像是示意图，展示了VIDEOTREE在长视频上进行LLM推理的过程。首先，通过自适应广度扩展识别第一层关键帧，然后利用相关性引导的深度扩展探索视频的层次结构，最终将提取的信息输入LLM推理器以回答查询。*

### 4.2.1. Adaptive Breadth Expansion (Step 1)

**Goal:** Build the first level of the tree by selecting a set of keyframes that are collectively relevant to the query. The number of keyframes is not fixed: we iteratively increase the cluster count until we have enough highly relevant clusters.

#### Step 1.1: Visual Clustering
Given a video $V$ with $n$ frames $F_1, F_2, ..., F_n$, we first extract visual features using a pre-trained visual encoder $E$ (e.g., EVA-CLIP-8B):
\[
f_i = E(F_i), \quad f_i \in \mathbb{R}^d
\]
where $f_i$ is a $d$-dimensional feature vector capturing the visual content of frame $i$.

We then group these features into $k$ clusters using K-Means clustering:
\[
(C_1, ..., C_k), (c_1, ..., c_k) = \text{K-Means}((f_1, ..., f_n), k)
\]
Here:
- $C_i$ is the set of frames belonging to cluster $i$.
- $c_i$ is the centroid (mean vector) of cluster $i$.
- $k$ is the initial number of clusters (set to 8 for EgoSchema, 4 for NExT-QA).

  The key idea: frames that are visually similar (e.g., same scene) group together, so we can represent each cluster by a single **keyframe** – the frame closest to the centroid:
\[
F_{key,i} = \arg\min_{F \in C_i} \|E(F) - c_i\|
\]

#### Step 1.2: Cluster Captioning
For each cluster, we caption the keyframe (or a short clip around it) using a VLM captioner $Cap(\cdot)$ (e.g., LaViLa, CogAgent):
\[
t_i = Cap(F_{key,i})
\]
where $t_i$ is a natural language description of cluster $i$ (e.g., “A person is opening a washing machine”).

#### Step 1.3: Relevance Scoring
Now we need to assess whether the extracted information is **sufficient** to answer the query $Q$. We feed all cluster captions $\{t_1, ..., t_k\}$ together with the query $Q$ into an LLM $F_{llm}$, and ask it to output a relevance score $r_i \in \{1,2,3\}$ for each caption, where:
- 1 = not relevant
- 2 = somewhat relevant
- 3 = highly relevant

  The prompt is shown in Table 16 of the paper (see Appendix). The LLM returns a list of scores.

#### Step 1.4: Iteration Control
We count how many clusters have high relevance (score 3). If the number of high-relevance clusters is below a threshold `rele_num_thresh` (e.g., 4), we consider the current clustering insufficient – we may be missing important parts. In that case, we **double** the number of clusters $k$ (e.g., from 8 to 16) and repeat Steps 1.1–1.3. If the count reaches the threshold, or if $k$ exceeds a maximum allowed value `max_breadth` (e.g., 32), we stop and keep the clusters as the first tree level.

This adaptive loop ensures that VIDEOTREE automatically grows the breadth until enough relevant information is captured. The full algorithm is given in Algorithm 1 (Section 10 of the paper).

### 4.2.2. Relevance-guided Depth Expansion (Step 2)

**Goal:** For clusters that are relevant (score 2 or 3), we want to expand them into finer sub-clusters to capture detailed information. For irrelevant clusters (score 1), we stop because more frames would just introduce noise.

#### Sub-clustering Decision
For each first-level cluster $C_i$ (and its associated frames), we perform **hierarchical sub-clustering** based on its relevance score $r_i$:
- If $r_i = 1$ (not relevant): Do not expand. Keep only the representative keyframe from the first level.
- If $r_i = 2$ (somewhat relevant): Re-cluster the frames in $C_i$ into $w$ sub-clusters using K-Means (with $k = w$). $w$ is the **branch width** hyper-parameter (e.g., 4).
- If $r_i = 3$ (highly relevant): Similar to score 2, but we also retain the first-level keyframe. This creates a deeper tree (two levels of sub-clusters).

  Formally, for a cluster $C_i$ that is to be expanded, we apply the same clustering and captioning steps as in Step 1, but only on the frames belonging to $C_i$:
\[
(\hat{C}_{i,1}, ..., \hat{C}_{i,w}), (\hat{c}_{i,1}, ..., \hat{c}_{i,w}) = \text{K-Means}(E(\text{frames in } C_i), w)
\]
We then caption each sub-cluster’s keyframe and optionally (for score 3) keep the first-level caption too. The resulting structure is a tree: root → level-1 cluster → level-2 sub-clusters.

The depth expansion is applied to **all** level-1 clusters that have score ≥ 2. The maximum tree depth is set to 3 (i.e., two levels of sub-clustering).

### 4.2.3. LLM Video Reasoning (Step 3)

**Goal:** Feed the hierarchical information to the LLM to produce an answer.

We traverse the tree **in a top-down, left-right manner**, collecting all keyframe captions (both from first-level expanded nodes and leaf sub-clusters). We then sort these captions in **temporal order** (based on the original frame timestamps) and concatenate them into a single textual description of the video. Finally, we pass this description along with the query to the LLM, which outputs the answer (and optionally an explanation). The prompt used is shown in Table 17.

**Algorithm 1** (from paper) summarizes the entire VIDEOTREE process:

```
Algorithm 1 VIDEOTREE
Require: Video frames V, query Q, initial k, threshold rele_num_thresh,
        max_breadth, branch width w, visual encoder E, LLM F_llm, captioner F_vlm
1: k ← k_init
2: while k ≤ max_breadth do
3:     C ← VisualClustering(E, V, k)
4:     Cap ← ClusterCaptioning(F_vlm, V, C)
5:     R ← RelevanceScoring(F_llm, C, Q, Cap)
6:     if count(r∈R | r = high) ≥ rele_num_thresh then
7:         Tree ← Tree.append(C)
8:         break
9:     end if
10:    k ← k*2
11: end while
12: for C_i ∈ C do
13:     Ĉ_i ← DepthExpansion(E, C_i, R_i, w)
14:     Tree ← Tree.append(Ĉ_i)
15: end for
16: Cap←GetCaptions(F_vlm, V, Tree)
17: pred_answer ← LLMReasoning(F_llm, Cap, Q)
18: return pred_answer
```

---

# 5. Experimental Setup

## 5.1. Datasets

Three datasets are used:

1. **EgoSchema** (Mangalam et al., 2024):
   - **Source:** 5,000 multiple-choice QA pairs over 250 hours of egocentric (first-person) video.
   - **Length:** Average 180 seconds (3 minutes) per video.
   - **Domain:** Human activities (e.g., cooking, cleaning, crafting).
   - **Split:** Official validation set has 500 questions (called “EgoSchema Subset”); results on full test set are also reported.
   - **Why chosen:** Standard benchmark for long-form video QA; videos are long enough to test hierarchical understanding.

2. **NExT-QA** (Xiao et al., 2021):
   - **Source:** 5,440 videos with ~52K questions focusing on **causal** and **temporal** reasoning.
   - **Length:** Average 44 seconds per video.
   - **Question types:** Temporal, Causal, Descriptive.
   - **Why chosen:** Tests the method’s ability to handle fine-grained temporal reasoning.

3. **Video-MME** (Fu et al., 2024):
   - **Source:** Comprehensive validation benchmark; we focus on the **long split**.
   - **Length:** Average 44 minutes, range 30–60 minutes.
   - **Domain:** Diverse (open-ended QA, multiple-choice).
   - **Why chosen:** Validates performance on very long videos where information overload is severe.

**Example data sample (EgoSchema):**  
Given a video of a person cleaning a house, the question might be:  
“What does the person do immediately after entering the kitchen?”  
Options: A. Open the fridge, B. Wash hands, C. Turn on the stove, D. Empty the dishwasher, E. Close the door.

## 5.2. Evaluation Metrics

### Accuracy
For all datasets, the evaluation metric is **standard classification accuracy** (top-1 for multiple-choice QA).

- **Conceptual Definition:** Accuracy measures the fraction of questions for which the model selects the correct answer among the given choices.
- **Mathematical Formula:**
  \[
  \text{Accuracy} = \frac{\text{Number of correct predictions}}{\text{Total number of predictions}}
  \]
- **Symbol Explanation:** No symbols are needed beyond the plain ratio.

  No other metrics are used; all comparisons are based on accuracy.

## 5.3. Baselines

The paper compares VIDEOTREE against three categories of baselines:

1. **Training-free methods with open-source captioners and proprietary LLMs:**
   - `LLoVi` (Zhang et al., 2023): Uniform dense captioning → LLM summarization → answer.
   - `VideoAgent` (Wang et al., 2024): Iterative frame search using an LLM agent.
   - `Vamos` (Wang et al., 2023), `ProViQ` (Choudhury et al., 2023), etc.

2. **Methods using open-source captioners and open-source LLMs:**
   - `LangRepo` (Kahatapitiya et al., 2024): Uses a language repository of captions + LLM.
   - `MVU` (Ranasinghe et al., 2024), `Video-LLaVA+INTP` (Shang et al., 2024).

3. **Methods using proprietary multimodal LLMs (MLLMs):**
   - `IG-VLM` (Kim et al., 2024): Uses GPT-4V.
   - `LVNet` (Park et al., 2024): Uses GPT-4o for captioning and reasoning.
   - `GPT-4V`, `GPT-4o`, `Gemini 1.5 Pro` – these are given directly on Video-MME.

     Why these baselines are representative: They cover the spectrum from simple uniform sampling (LLoVi) to agent-based search (VideoAgent) to full end-to-end MLLMs (GPT-4V), allowing a thorough comparison.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis

### Comparison on EgoSchema and NExT-QA

The main results are in Table 1 of the paper. We reproduce it fully below (using HTML for merged cells).

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">(M)LLM</th>
<th colspan="2">EgoSchema</th>
<th colspan="4">NExT-QA</th>
</tr>
<tr>
<th>Sub.</th>
<th>Full</th>
<th>Tem.</th>
<th>Cau.</th>
<th>Des.</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="8"><strong>Based on Open-source Captioners and LLMs</strong></td>
</tr>
<tr>
<td>MVU</td>
<td>Mistral-13B</td>
<td>60.3</td>
<td>37.6</td>
<td>55.4</td>
<td>48.1</td>
<td>64.1</td>
<td>55.2</td>
</tr>
<tr>
<td>LangRepo</td>
<td>Mixtral-8×7B</td>
<td>66.2†</td>
<td>41.2</td>
<td>51.4</td>
<td>64.4</td>
<td>69.1</td>
<td>60.9</td>
</tr>
<tr>
<td>Video-LLaVA+INTP</td>
<td>Vicuna-7B v1.5</td>
<td>-</td>
<td>38.6</td>
<td>58.6</td>
<td>61.9</td>
<td>72.2</td>
<td>62.7</td>
</tr>
<tr>
<td colspan="8"><strong>Based on Proprietary MLLMs</strong></td>
</tr>
<tr>
<td>IG-VLM</td>
<td>GPT-4V</td>
<td>59.8</td>
<td>-</td>
<td>63.6</td>
<td>69.8</td>
<td>74.7</td>
<td>68.6</td>
</tr>
<tr>
<td>LVNet</td>
<td>GPT-4o</td>
<td>68.2</td>
<td>61.1</td>
<td>65.5</td>
<td>75.0</td>
<td>81.5</td>
<td>72.9</td>
</tr>
<tr>
<td colspan="8"><strong>Based on Open-source Captioners and Proprietary LLMs</strong></td>
</tr>
<tr>
<td>ProViQ</td>
<td>GPT-3.5</td>
<td>57.1</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>64.6</td>
</tr>
<tr>
<td>LLoVi</td>
<td>GPT-3.5</td>
<td>57.6</td>
<td>50.3</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>MoReVQA</td>
<td>PaLM-2</td>
<td>-</td>
<td>51.7</td>
<td>64.6</td>
<td>70.2</td>
<td>-</td>
<td>69.2</td>
</tr>
<tr>
<td>Vamos</td>
<td>GPT-4</td>
<td>51.2</td>
<td>48.3</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>LLoVi</td>
<td>GPT-4</td>
<td>61.2</td>
<td>-</td>
<td>61.0</td>
<td>69.5</td>
<td>75.6</td>
<td>67.7</td>
</tr>
<tr>
<td>VideoAgent</td>
<td>GPT-4</td>
<td>60.2</td>
<td>54.1</td>
<td>64.5</td>
<td>72.7</td>
<td>81.1</td>
<td>71.3</td>
</tr>
<tr>
<td>VideoAgent [9]</td>
<td>GPT-4</td>
<td>62.8</td>
<td>60.2</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>LifelongMemory</td>
<td>GPT-4</td>
<td>64.1</td>
<td>58.6</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td><strong>VIDEOTREE (Ours)</strong></td>
<td><strong>GPT-4</strong></td>
<td><strong>66.2</strong></td>
<td><strong>61.1</strong></td>
<td><strong>70.6</strong></td>
<td><strong>76.5</strong></td>
<td><strong>83.9</strong></td>
<td><strong>75.6</strong></td>
</tr>
</tbody>
</table>

**Analysis:**  
- VIDEOTREE outperforms all open-source captioner + proprietary LLM baselines, including LLoVi (+5.0% on EgoSchema subset) and VideoAgent (+6.0% on subset).  
- On NExT-QA full average, VIDEOTREE surpasses the previous best (VideoAgent) by 4.3% (75.6 vs 71.3).  
- Even against strong proprietary MLLMs (IG-VLM, LVNet), VIDEOTREE is competitive, especially given it uses only an open-source captioner and GPT-4 as LLM.

### Video-MME Long Split Results (Table 2)

<table>
<thead>
<tr>
<th>Method</th>
<th>Acc</th>
</tr>
</thead>
<tbody>
<tr><td colspan="2"><strong>Proprietary MLLM</strong></td></tr>
<tr><td>GPT-4V</td><td>53.5</td></tr>
<tr><td>GPT-4o</td><td>65.3</td></tr>
<tr><td>Gemini 1.5 Pro</td><td>67.4</td></tr>
<tr><td colspan="2"><strong>Open-Source MLLM</strong></td></tr>
<tr><td>LongVA</td><td>46.2</td></tr>
<tr><td>VITA</td><td>48.6</td></tr>
<tr><td>InternVL2-34B</td><td>52.6</td></tr>
<tr><td>VILA-1.5-40B</td><td>53.8</td></tr>
<tr><td>Oryx-1.5-34B</td><td>59.3</td></tr>
<tr><td>LLaVA-NeXT-Video-72B</td><td>61.5</td></tr>
<tr><td>Qwen2-VL-72B</td><td>62.2</td></tr>
<tr><td colspan="2"><strong>Training-free Approach</strong></td></tr>
<tr><td>LLoVi</td><td>48.8</td></tr>
<tr><td><strong>VIDEOTREE (Ours)</strong></td><td><strong>54.2</strong></td></tr>
</tbody>
</table>

**Analysis:**  
- VIDEOTREE outperforms GPT-4V (53.5) and many open-source MLLMs that were trained on video (e.g., InternVL2-34B, VILA-1.5-40B) despite being training-free.  
- The gap to GPT-4o (65.3) and Gemini 1.5 Pro (67.4) suggests room for improvement, likely due to the captioner’s limitations on very long contexts.

## 6.2. Data Presentation (Tables)

All major results tables from the paper have been presented above (Tables 1, 2). Additional results from the supplementary (IntentQA, Video-MME short/medium) are discussed in the paper but not reproduced here for brevity.

## 6.3. Ablation Studies / Parameter Analysis

### 6.3.1. Efficiency–Effectiveness Trade-off (Table 3)

<table>
<thead>
<tr>
<th>Method</th>
<th>Captions</th>
<th>Captioner (s)</th>
<th>Keyfr. (s)</th>
<th>QA (s)</th>
<th>Overall (s)</th>
<th>Acc.</th>
</tr>
</thead>
<tbody>
<tr><td>LLoVi-fast</td><td>16</td><td>2.0</td><td>0</td><td>1.9</td><td>3.9</td><td>57.8</td></tr>
<tr><td>LLoVi-best</td><td>180</td><td>22.4</td><td>0</td><td>2.4</td><td>24.8</td><td>61.2</td></tr>
<tr><td><strong>VIDEOTREE-fast</strong></td><td><strong>13.6</strong></td><td><strong>1.6</strong></td><td><strong>4.4</strong></td><td><strong>1.8</strong></td><td><strong>7.8</strong></td><td><strong>63.6</strong></td></tr>
<tr><td><strong>VIDEOTREE-best</strong></td><td><strong>62.4</strong></td><td><strong>7.8</strong></td><td><strong>10.2</strong></td><td><strong>2.1</strong></td><td><strong>20.1</strong></td><td><strong>66.2</strong></td></tr>
</tbody>
</table>

**Analysis:**  
- VIDEOTREE-fast, with only 13.6 captions (vs 16 for LLoVi-fast), already achieves 63.6% accuracy—higher than LLoVi-best (61.2%).  
- The total inference time for VIDEOTREE-best (20.1s) is less than LLoVi-best (24.8s) while achieving +5.0% accuracy.  
- The “Keyfr.” column (time spent on hierarchical keyframe extraction) is a new overhead, but it is offset by savings in captioning.

### 6.3.2. Number of Captions (Figure 3 from paper)

![img-2.jpeg](images/3.jpeg)

**Analysis:**  
- For a similar number of captions (e.g., 7-14), VIDEOTREE outperforms both LLoVi and VideoAgent by ~6% on average.  
- As the number of captions increases, LLoVi and VideoAgent saturate or even degrade (VideoAgent drops at 14 captions), while VIDEOTREE continues to improve, reaching its peak at 62.4 captions. This demonstrates that the hierarchical structure allows VIDEOTREE to effectively incorporate more frames without introducing noise.

### 6.3.3. Component Ablation (Table 5)

| Module | ES Acc. |
|--------|---------|
| VIDEOTREE | 66.2 |
| - Depth Expansion | 64.4 |
| - Adaptive Breadth Expansion | 61.2 |

Removing depth expansion (flat tree) drops accuracy by 1.8%; removing adaptive breadth expansion (fixed #clusters) drops by another 3.2%. This confirms that both components are essential.

### 6.3.4. Open-Source LLM Reasoner (Table 4)

| Method | LLM | # Caps | Acc | Inf Time (s) |
|--------|-----|--------|-----|--------------|
| LLoVi | Mistral-7B | 180 | 50.8 | - |
| LangRepo | Mistral-7B | 180 | 60.8 | 87.2 |
| VIDEOTREE | Mistral-7B | 32 | 63.0 | 24.3 |
| LangRepo | Mixtral-8x7B | 180 | 66.2 | 162.1 |
| VIDEOTREE | Mixtral-8x7B | 32 | 71.0 | 50.3 |

VIDEOTREE outperforms both baselines on both smaller and larger open-source LLMs, with many fewer captions and lower inference time (e.g., 50.3s vs 162.1s for Mixtral).

### 6.3.5. Other Ablations (Supplementary)
- **Branch width** (Table 11): Best at 4 (66.2%). Too narrow (2) or too wide (5) reduces performance but still beats the uniform baseline.
- **Max breadth** (Table 12): Best at 32 (66.2%). Smaller values reduce frames but also accuracy.
- **Threshold** (Table 13): Best at 4 (66.2%); lower values more efficient but less accurate.
- **Visual encoder** (Table 10): VIDEOTREE is robust: even with OpenCLIP-B (88M params), accuracy is 66.0%, comparable to 8B encoder (66.2%).
- **LLM** (Table 15): Using GPT-3.5 instead of GPT-4 drops accuracy to 57.6%, but still above LLoVi/GPT-3.5 (51.2%) and VideoAgent/GPT-3.5 (48.8%).

  ---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

VIDEOTREE proposes a **training-free, hierarchical, query-adaptive** method for long-form video QA. By constructing a tree of keyframes where only relevant branches are expanded, it achieves **state-of-the-art accuracy** among training-free methods on EgoSchema (61.1% full), NExT-QA (75.6% avg), and Video-MME long split (54.2%), while using **fewer captions and less inference time**. The method is modular and can incorporate improved captioners and LLMs.

## 7.2. Limitations & Future Work

The authors acknowledge:
- **Captioner dependency**: Performance is bounded by the captioner’s ability to faithfully describe frames. Better captioners would directly improve VIDEOTREE.
- **Hyper-parameter sensitivity**: Branch width, max depth, threshold—though ablation shows robustness, optimal values vary per dataset.
- **No training**: While training-free is an advantage, it also means the system cannot adapt to video-specific patterns (e.g., domain-specific vocabulary).

  Future directions suggested:
- Incorporate **stronger captioners** (e.g., fine-tuned on egocentric video).
- Extend to **open-world** video tasks beyond multiple-choice QA.
- Explore **dynamic tree pruning** during inference for further speedup.

## 7.3. Personal Insights & Critique

**Strengths:**
- The **top-down hierarchical** approach is intuitive and mimics human attention. It is a clear conceptual improvement over flat uniform sampling.
- The **adaptive iteration** for breadth is clever: it automatically adjusts granularity based on query requirements.
- The paper provides **extensive ablations** (component, hyper-parameter, captioner, LLM) that convincingly show the method’s robustness.

**Potential Issues:**
- The **relevance scoring** relies on an LLM (GPT-4) judging captions from the same LLM’s future reasoning step. There is a potential **confirmation bias**: the scorer might overestimate relevance of captions that align with the LLM’s prior knowledge, and the final reasoning uses the same LLM. This could be mitigated by using a separate, simpler relevance model.
- **Efficiency on extremely long videos** (e.g., 1-hour) may still be high: the depth expansion requires multiple K-Means iterations. The paper reports 20.1s per EgoSchema video (3 min), but for 44-min videos, the overhead might grow linearly. The method must be scaled carefully.
- **Generalization to new domains** not seen by the captioner (e.g., surgical videos) may suffer.

**Transferability:**
The tree construction idea can be applied to **document QA** (hierarchical sections), **long audio analysis**, and **multi-modal reasoning** with other modalities (e.g., point clouds). The modularity is a key advantage.

Overall, VIDEOTREE is a well-executed, principled contribution to long-form video reasoning. It sets a new standard for training-free methods and opens up the possibility of hierarchical, query-adaptive representations for large-scale video understanding.