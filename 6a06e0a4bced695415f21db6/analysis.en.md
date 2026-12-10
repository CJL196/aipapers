# 1. Bibliographic Information

## 1.1. Title
The title of the paper is **"LoCoT2V-Bench: Benchmarking Long-Form and Complex Text-to-Video Generation"**. This indicates that the central topic of the research is the creation of a standardized benchmark (a test suite) specifically designed to evaluate and assess the capabilities of AI models in generating long-form videos (videos longer than 10 seconds) based on complex textual descriptions.

## 1.2. Authors
The authors of the paper are **Xiangqing Zheng**, **Chengyue Wu**, **Kehai Chen**, and **Min Zhang**. Based on the content and affiliations typically found in such papers (though specific affiliations are not explicitly detailed in the provided text snippet, the rigorous nature of the work suggests a strong academic or industrial research background), these researchers are likely affiliated with institutions focusing on Computer Vision, Artificial Intelligence, and Multimedia Computing. Their work involves constructing datasets and designing evaluation frameworks for generative AI models.

## 1.3. Journal/Conference
The paper was published on **arXiv** (Cornell University's arXiv repository) with the identifier `2510.26412`. The publication date is listed as **2025-10-30**. As a preprint, it represents the latest research findings before potential peer-reviewed publication in a top-tier conference like CVPR, ICCV, or NeurIPS, which are common venues for this type of work. The "2025" date suggests this is a forward-looking or very recent work within the provided context.

## 1.4. Publication Year
The paper was published in **2025**.

## 1.5. Abstract
The paper addresses the challenge of evaluating long-form video generation under complex textual inputs. While current models excel at generating short clips, assessing long, multi-scene videos remains difficult. The authors present **LoCoT2V-Bench**, a benchmark constructed from 234 real-world videos featuring multi-scene prompts with hierarchical metadata (e.g., character settings, camera behaviors). They also propose **LoCoT2V-Eval**, a multi-dimensional evaluation framework covering perceptual quality, text-video alignment (coarse and fine-grained), temporal quality, dynamic quality, and a novel metric called **Human Expectation Realization Degree (HERD)**. Experiments on 13 representative models reveal that while they achieve strong perceptual quality and background consistency, they struggle significantly with fine-grained text-video alignment and character consistency. The findings suggest that improving prompt faithfulness and identity preservation is a key challenge for the field.

## 1.6. Original Source Link
The paper is available as a preprint on arXiv.
*   **Link:** https://arxiv.org/abs/2510.26412
*   **PDF Link:** https://arxiv.org/pdf/2510.26412v2
*   **Status:** Preprint (arXiv).

# 2. Executive Summary

## 2.1. Background & Motivation
The core problem the paper aims to solve is the lack of rigorous evaluation methods for **Long-Form Video Generation (LVG)** when dealing with **complex textual inputs**. Currently, the field of AI-generated content (AIGC) has seen rapid advancements in text-to-video models (like OpenAI's Sora, Runway Gen-3, etc.), which can produce high-quality short clips (typically a few seconds). However, generating long-form videos (defined here as >10 seconds) containing multiple scenes, consistent characters, and complex narratives remains a significant technical hurdle.

Existing benchmarks (such as EvalCrafter, VBench, VBench-Long) primarily focus on short videos or rely on simplified prompts. They often overlook finer-grained details like character consistency across scenes, precise camera movements, and higher-level narrative elements. The motivation is that without a challenging, real-world benchmark, the true capabilities and limitations of current LVG models cannot be accurately diagnosed, hindering further progress.

## 2.2. Main Contributions / Findings
The paper makes three primary contributions:
1.  **LoCoT2V-Bench:** A new benchmark dataset constructed from 234 curated real-world videos across 18 themes. It features multi-scene prompts with hierarchical metadata (character settings, camera behaviors). The prompts are significantly longer and more complex (avg. 248 words) than previous benchmarks.
2.  **LoCoT2V-Eval:** A comprehensive, multi-dimensional evaluation framework. It goes beyond simple visual quality to assess Perceptual Quality, Text-Video Alignment (Overall and Fine-Grained), Temporal Quality, Dynamic Quality, and **HERD** (Human Expectation Realization Degree).
3.  **Benchmarking & Analysis:** The authors evaluated 13 representative LVG methods. The key finding is a pronounced capability disparity: models are good at **Perceptual Quality** and **Background Consistency** but are markedly weak in **Fine-Grained Text-Video Alignment** and **Character Consistency**. This suggests that simply making videos longer or prettier is easier than making them semantically accurate and consistent over time.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, several foundational concepts are essential:

*   **Text-to-Video (T2V) Generation:** This is the task of generating a video clip conditioned on a textual description (prompt). It typically involves deep learning models like **Diffusion Models** or **Autoregressive Transformers**.
*   **Long-Form Video Generation (LVG):** This refers to generating videos that are longer than standard short clips (e.g., >10 seconds). This requires maintaining temporal consistency, managing multiple scenes, and often handling complex narratives.
*   **Multimodal Large Language Models (MLLMs):** These are AI models (like GPT-4V, Qwen-VL) that can understand and process multiple types of data simultaneously, such as text and images/videos. They are used in this paper to "watch" videos and answer questions about them (Video Question Answering or VQA).
*   **Hierarchical Metadata:** This refers to structured information organized in layers. For a video, this might mean the top level is the "Scene," the next level is "Characters" within that scene, and the next is "Attributes" of those characters.
*   **Diffusion Models:** A class of generative models that learn to create data by reversing a process of gradually adding noise. They are the current state-of-the-art for image and video generation.
*   **Optical Flow:** A technique used in computer vision to describe the motion of objects between consecutive frames in a video. It represents the pattern of apparent motion of objects, surfaces, and edges.

## 3.2. Previous Works
The paper discusses several prior benchmarks and methods:
*   **EvalCrafter & VBench:** Early comprehensive benchmarks for video generation. They established multi-dimensional evaluation but focused mostly on short videos with simple prompts.
*   **VBench-Long:** An extension of VBench for longer videos. However, the authors note it still relies on simplified prompts.
*   **VBench 2.0:** A newer version that attempts to address complex plot and landscape generation but is limited by the amount of data.
*   **VMBench:** Focuses on perception-aligned motion generation.
*   **AniMaker & FilMaster:** Benchmarks focusing on storytelling or animation, but often with limited sample sizes or specific domains.

    The paper differentiates itself by constructing prompts from **real-world videos** rather than synthetic or simple captions, resulting in significantly higher complexity (average length 248.85 words vs. 125.46 in VBench 2.0).

## 3.3. Technological Evolution
The field has evolved from generating static images to short video clips, and now towards long-form, movie-like content. Evaluation has evolved from simple metrics like **FID** (Fréchet Inception Distance, measuring visual quality) and **CLIP-Score** (measuring text-image similarity) to more complex, multi-dimensional frameworks involving MLLMs for semantic understanding. This paper represents the cutting edge of evaluation evolution by introducing "Human Expectation" metrics and fine-grained, hierarchical verification.

## 3.4. Differentiation Analysis
The core difference in this paper's approach is the **source and complexity of the data**. Unlike previous works that might manually write simple prompts (e.g., "A dog running in the park"), LoCoT2V-Bench uses MLLMs to describe real, complex YouTube videos, then uses LLMs to expand them into rich, story-like narratives with specific character constraints. This creates a test suite that is much closer to real-world user demands for high-fidelity video generation.

# 4. Methodology

The methodology consists of two main parts: the construction of the benchmark (**LoCoT2V-Bench**) and the design of the evaluation framework (**LoCoT2V-Eval**).

## 4.1. Principles
The core principle is **"Real-World Driven, Hierarchical Evaluation."** Instead of testing models on synthetic data, the authors believe models should be tested on data derived from professional or high-quality real-world videos to ensure the evaluation is relevant. The evaluation principle is to break down the complex task of "video generation" into granular, verifiable sub-tasks (character consistency, background stability, fine-grained alignment) using a hierarchical structure.

## 4.2. Core Methodology In-depth (Layer by Layer)

### 4.2.1. LoCoT2V-Bench Construction
The benchmark is built through a multi-stage pipeline designed to ensure high quality and complexity.

**Step 1: Source Video Collection**
The authors collected thousands of short-form videos (30-60 seconds) from YouTube using 18 predefined thematic keywords (e.g., "Nature," "Daily Life"). These were manually filtered to remove watermarks, occlusions, or low-quality content, resulting in a final set of **234 videos**.

**Step 2: Raw Prompt Generation**
A powerful **Multimodal Large Language Model (MLLM)** is used to watch each video and generate a descriptive text summary. To ensure quality, a **self-refine** paradigm is used: the model generates a description, checks it against the video, and refines it if necessary.

**Step 3: Prompt Content Expansion**
Raw descriptions are often too simple. The authors use a Large Language Model (LLM, specifically mentioned as GPT-5 in the paper context) to expand these descriptions into **story-like prompts**. This involves:
*   Adding specific character names and traits.
*   Ensuring logical coherence.
*   Removing uncertain expressions (e.g., "maybe") to make evaluation unambiguous.
*   Ensuring character completeness (distinctive attributes).

**Step 4: Prompt Post-Processing**
LLMs sometimes repeat character names. The pipeline tracks names and forces the LLM to generate new, unique names if duplicates are detected. It also checks for unsafe content (violence, PII) and filters it out. Finally, human verification is performed to ensure everything meets the standards.

### 4.2.2. LoCoT2V-Eval Framework
The evaluation framework is multi-dimensional. We will detail the calculation methods for each dimension.

#### Dimension 1: Perceptual Quality (PQ)
This measures the visual fidelity and aesthetic appeal of the video. It uses a method called **DeQA-Score** (a state-of-the-art Image Quality Assessment model) combined with a **multi-scale pyramid sampling strategy**. This means the video is analyzed at different temporal scales (zooming in on short windows and zooming out on the whole video) to catch both local and global quality issues.

The mathematical formulation for the video-level Perceptual Quality score is:

$$
\mathrm{PQ}(v) = \frac{1}{|W|} \sum_{w \in W} \frac{1}{n_{\alpha}} \sum_{f \in w} \mathrm{DeQA}(f)
$$

Where:
*   $v$ is the video being evaluated.
*   $W$ is the set of temporal windows (segments) the video is divided into.
*   $w$ represents a specific temporal window within $W$.
*   $n_{\alpha}$ is the number of frames sampled within that window.
*   $f$ represents a specific frame within the window $w$.
*   $\mathrm{DeQA}(f)$ is the perceptual quality score of frame $f$ calculated by the DeQA model.
*   $\alpha$ represents the window ratio (defining the scale).

    In plain terms: The video is split into windows. Frames are sampled from each window. Each frame gets a quality score. The scores are averaged per window, and then averaged across all windows.

#### Dimension 2: Text-Video Alignment (TVA)
This measures how well the video matches the text prompt. It is evaluated in a **coarse-to-fine** manner.

**Sub-dimension: Overall Alignment (OA)**
This is a global check. Instead of using simple CLIP scores (which might miss complex semantics), the authors use a strong MLLM to act as a judge. The MLLM is given the video and the prompt and asked to score the alignment on a 0-100 scale based on characters, settings, and interactions.

**Sub-dimension: Fine-Grained Alignment (FGA)**
This is the core innovation for handling complex prompts. It uses a **Hierarchical and Dendriform VQA (Visual Question Answering) Framework**. The prompt is decomposed into scenes. Each scene is broken down into facets: **Character**, **Background**, and **Camera Movement**. Then, a tree-structured verification process occurs.

First, the system checks if the scene exists (`g(s)`). If not, the score is 0. If yes, it checks the facets.

The final Fine-Grained Alignment score is calculated as:

$$
S_{\mathrm{FGA}} = \frac{1}{|S|} \sum_{s \in S} g(s) \cdot F(s)
$$

Where:
*   $S$ is the set of all scenes in the prompt.
*   $s$ is a specific scene.
*   `g(s)` is an indicator function (1 if the scene exists in the video, 0 if not).
*   `F(s)` is the score of the facets within the scene (if $g(s)=1$).

    The scene score `F(s)` is the average of the applicable facet scores:

$$
F(s) = \frac{1}{|B_s|} \sum_{b \in B_s} f_s^b
$$

Where:
*   $B_s$ is the set of applicable facets in scene $s$ (e.g., $\{char, bg, cam\}$).
*   $b$ is a specific facet.
*   $f_s^b$ is the score of facet $b$ in scene $s$.

    For the **Character** facet specifically, the score is derived by checking attributes (e.g., "Is the man tall?") and actions (e.g., "Is the man running?"). The character score $f_s^{\mathrm{char}}$ is:

$$
f_s^{\mathrm{char}} = \frac{1}{|\mathcal{C}_s|} \sum_{c \in \mathcal{C}_s} \frac{f_{\mathrm{attr}}^c + f_{\mathrm{action}}^c}{2}
$$

Where:
*   $\mathcal{C}_s$ is the set of characters in scene $s$.
*   $c$ is a specific character.
*   $f_{\mathrm{attr}}^c$ is the score for the character's attributes.
*   $f_{\mathrm{action}}^c$ is the score for the character's actions.

    This hierarchical approach ensures that if a model misses a whole scene, it is penalized heavily, and if it includes the scene but gets the details wrong, it is penalized granularly.

#### Dimension 3: Temporal Quality (TQ)
This measures consistency over time.

*   **Character Consistency (CC):** Uses **SAM3** (Segment Anything Model孿3) to track character trajectories across frames. It then calculates the average cosine similarity of the visual embeddings (using **FG-CLIP2**) of the character in different frames. High similarity means the character looks the same throughout the video.
*   **Background Consistency (BC):** Calculates the semantic similarity between adjacent frames using FG-CLIP2. Unlike some methods that mask out characters, this method uses the full frame, as CLIP models are trained on complete images.
*   **Warping Error (WE):** Uses optical flow to align consecutive frames and calculates the pixel difference. High error indicates flickering or morphing artifacts. The score is normalized using $e^{-ax}$.

#### Dimension 4: Dynamic Quality (DQ)
This measures if the video is "alive" and moving naturally.

*   **Frame-Level:** Measures **Motion Smoothness** (is the motion physically consistent?) and **Dynamic Degree** (is there enough motion?).
*   **High-Level:** This is an advanced metric often overlooked. It looks at long-range dynamics using concepts like **Aperiodicity** (how much the video changes pattern over time) and **Information Variance**.

    The **Auto-Correlation Factor (ACF)** is used to calculate aperiodicity. Given features at a specific pixel location `(h, w)` across $N$ frames, $\{F_{i, h, w}\}_{i=1}^N$, the ACF is defined as:

$$
\mathbf{ACF}(\{F_{i, h, w}\}_{i=1}^N) = \frac{1}{N - K_0} \sum_{k=K_0}^N \sum_{i=1}^k \frac{1}{k} \mathbf{SIM}(F_{i, h, w}, F_{N-k+i, h, w})
$$

Where:
*   $K_0$ is the minimal segment length (set to $\lfloor N / 8 \rfloor$).
*   $\mathbf{SIM}$ is the cosine similarity between feature vectors.
*   $N$ is the total number of frames.

    The **Patch-level Aperiodicity** ($S_{pa}$) is then derived from the ACF:

$$
S_{pa} = 1 - \frac{1}{HW} \sum_{h, w} \mathbf{ACF}(\{F_{i, h, w}\}_{i=1}^N)
$$

Where $H$ and $W$ are the height and width of the feature map. A score closer to 1 means the video is less repetitive (more aperiodic).

#### Dimension 5: Human Expectation Realization Degree (HERD)
This is a novel metric designed to bridge the gap between objective metrics and subjective human feeling. It evaluates dimensions like **Emotional Response**, **Narrative Flow**, and **Character Development**.

It uses a **Decoupled Auditor-Evaluator Framework**:
1.  **Auditor:** An MLLM watches the video and writes a factual report (e.g., "The lighting is dark," "The character smiles"). It does *not* see the prompt expectations.
2.  **Evaluator:** Another MLLM reads the *Auditor's report* and the *Prompt Expectations* (generated by GPT-5). It scores how well the report fulfills the expectations.

    The final HERD score is the macro-average of the normalized dimension scores:

$$
S_{\mathrm{HERD}} = \frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} s_d
$$

Where:
*   $\mathcal{D}$ is the set of HERD dimensions (Emotional, Narrative, etc.).
*   $s_d$ is the normalized score for dimension $d$.

    The following figure (Figure 2 from the original paper) illustrates the architecture of the LoCoT2V-Eval framework, showing how these different dimensions (Fine-Grained Alignment, HERD, Character Consistency) are integrated:

    ![该图像是LoCoT2V-Eval框架的示意图，展示了长视频生成的评估方法，包括细粒度对齐、HERD评分、角色一致性和其他方法。图中明确划分了场景、角色、背景和元数据的考量因素，以及多轮问答机制在评估中的应用。](images/2.jpg)
    *该图像是LoCoT2V-Eval框架的示意图，展示了长视频生成的评估方法，包括细粒度对齐、HERD评分、角色一致性和其他方法。图中明确划分了场景、角色、背景和元数据的考量因素，以及多轮问答机制在评估中的应用。*

# 5. Experimental Setup

## 5.1. Datasets
The primary dataset used is **LoCoT2V-Bench**, constructed by the authors.
*   **Source:** 234 real-world videos collected from YouTube.
*   **Themes:** 18 predefined themes (e.g., Daily Life, Nature, Virtual).
*   **Characteristics:** The videos are 30-60 seconds long. The associated prompts are highly complex, averaging **248.85 words** per prompt, which is significantly higher than previous benchmarks like VBench-Long (7.64 words) or VBench 2.0 (125.46 words).
*   **Why chosen:** This dataset was chosen to provide a rigorous, real-world challenge that exposes weaknesses in long-term consistency and complex instruction following, which synthetic datasets fail to do.

    The following are the results from Table 1 of the original paper, comparing LoCoT2V-Bench to other benchmarks:

    <table>
    <thead>
    <tr>
    <th>Benchmarks</th>
    <th>Samples</th>
    <th>Avg. Words</th>
    <th>Complexity</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>EvalCrafter (Liu et al., 2024b)</td>
    <td>700</td>
    <td>12.33</td>
    <td>3.74</td>
    </tr>
    <tr>
    <td>VBench-Long (Huang et al., 2024b)</td>
    <td>946</td>
    <td>7.64</td>
    <td>2.54</td>
    </tr>
    <tr>
    <td>VBench 2.0 (Zheng et al., 2025)</td>
    <td>90</td>
    <td>125.46</td>
    <td>8.13</td>
    </tr>
    <tr>
    <td>VMBench (Ling et al., 2025)</td>
    <td>1050</</td>
    <td>26.23</td>
    <td>5.24</td>
    </tr>
    <tr>
    <td>AniMaker (Shi et al., 2025)</td>
    <td>50</td>
    <td>143.34</td>
    <td>5.75</td>
    </tr>
    <tr>
    <td>FilMaster (Huang et al., 2025)</td>
    <td>10</td>
    <td>95.70</td>
    <td>8.07</td>
    </tr>
    <tr>
    <td>LoCoT2V-Bench (ours)</td>
    <td>234</td>
    <td>248.85</td>
    <td>8.70</td>
    </tr>
    </tbody>
    </table>

## 5.2. Evaluation Metrics
The experiments utilize the LoCoT2V-Eval framework, which includes the following metrics:

1.  **Perceptual Quality (PQ):**
    *   **Concept:** Measures the visual fidelity and aesthetic quality of the video frames.
    *   **Formula:** $\mathrm{PQ}(v) = \frac{1}{|W|} \sum_{w \in W} \frac{1}{n_{\alpha}} \sum_{f \in w} \mathrm{DeQA}(f)$.
    *   **Symbol Explanation:** As defined in Section 4.2.2.

2.  **Text-Video Alignment (TVA):**
    *   **Overall Alignment (OA):** Global semantic match.
    *   **Fine-Grained Alignment (FGA):** Detailed, hierarchical verification of characters, backgrounds, and camera movements.
    *   **Formula:** $S_{\mathrm{FGA}} = \frac{1}{|S|} \sum_{s \in S} g(s) \cdot F(s)$.
    *   **Symbol Explanation:** As defined in Section 4.2.2.

3.  **Temporal Quality (TQ):**
    *   **Character Consistency (CC):** Identity stability over time.
    *   **Background Consistency (BC):** Environment stability.
    *   **Warping Error (WE):** Pixel-level flickering artifacts.

4.  **Dynamic Quality (DQ):**
    *   **Concept:** Measures the richness and smoothness of motion.
    *   **Formula (Aperiodicity):** $S_{pa} = 1 - \frac{1}{HW} \sum_{h, w} \mathbf{ACF}(\{F_{i, h, w}\}_{i=1}^N)$.
    *   **Symbol Explanation:** As defined in Section 4.2.2.

5.  **Human Expectation Realization Degree (HERD):**
    *   **Concept:** Evaluates emotional and narrative fulfillment.
    *   **Formula:** $S_{\mathrm{HERD}} = \frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} s_d$.
    *   **Symbol Explanation:** As defined in Section 4.2.2.

## 5.3. Baselines
The paper evaluates **13 representative Long Video Generation (LVG) methods**. These are categorized into two types based on their input requirements:
*   **Multi-prompt Input Methods:** Models that require the long prompt to be pre-decomposed into scene-level prompts (e.g., FreeNoise, MEVG, FreeLong, DiTCtrl, StoryAdapter).
*   **Direct Input Methods:** Models that accept the full, complex long prompt directly (e.g., CausVid, FIFO-Diffusion, SkyReels-V2, Vlogger, VGoT, SANA-Video, LongLive, LongSANA).

    These baselines were chosen because they represent the state-of-the-art in both extending short video models and generating multi-scene narratives.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The main results (Table 2) reveal a significant **"capability disparity"** among current models.
*   **Strengths:** Models perform well in **Perceptual Quality (PQ)** (e.g., LongSANA at 84.11%) and **Background Consistency (BC)** (most >90%). This means current models are good at generating pretty frames and keeping the environment stable.
*   **Weaknesses:** There is a sharp drop in performance for **Fine-Grained Alignment (FGA)** and **Character Consistency (CC)**. Most models score below 40% in Character Consistency. This indicates that while the background stays still, the characters often change appearance, get lost, or fail to follow specific detailed instructions from the prompt.
*   **Top Performer:** **LongLive** generally achieves the best overall performance, particularly in HERD (81.30%) and Temporal Quality, suggesting it aligns better with human expectations of narrative flow.

## 6.2. Data Presentation (Tables)

The following are the results from Table 2 of the original paper, showing the performance of 13 baseline models across all evaluation dimensions:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="1">Quality</th>
<th colspan="2">Text-Video Alignment</th>
<th colspan="4">Temporal Quality</th>
<th rowspan="2">HERD</th>
<th rowspan="2">Dynamic Quality</th>
<th rowspan="2">Avg.</th>
</tr>
<tr>
<th></th>
<th>OA</th>
<th>Avg. FGA</th>
<th>CC</th>
<th>BC</th>
<th>WE</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="11"><strong>Multi-prompt Input Methods</strong></td>
</tr>
<tr>
<td>FreeNoise (Qiu et al., 2023)</td>
<td>73.89</td>
<td>18.12</td>
<td>10.38</td>
<td>14.25</td>
<td>15.38</td>
<td>98.77</td>
<td>95.39</td>
<td>69.85</td>
<td>53.65</td>
<td>50.55</td>
<td>52.44</td>
</tr>
<tr>
<td>MEVG (Oh et al., 2024)</td>
<td>40.74</td>
<td>23.08</td>
<td>10.81</td>
<td>16.95</td>
<td>5.55</td>
<td>90.68</td>
<td>90.05</td>
<td>62.09</td>
<td>44.93</td>
<td>33.78</td>
<td>39.70</td>
</tr>
<tr>
<td>FreeLong (Lu et al., 2024)</td>
<td>66.78</td>
<td>35.26</td>
<td>16.10</td>
<td>25.68</td>
<td>20.98</td>
<td>97.52</td>
<td>92.05</td>
<td>70.18</td>
<td>58.03</td>
<td>46.10</td>
<td>53.35</td>
</tr>
<tr>
<td>DiTCtrl (Cai et al., 2025)</td>
<td>56.55</td>
<td>48.25</td>
<td>45.54</td>
<td>46.90</td>
<td>25.72</td>
<td>96.86</td>
<td>94.92</td>
<td>72.50</td>
<td>60.75</td>
<td>49.37</td>
<td>57.21</td>
</tr>
<tr>
<td>StoryAdapter (Mao et al., 2024)</td>
<td>79.62</td>
<td>52.89</td>
<td>36.00</td>
<td>44.45</td>
<td>39.05</td>
<td>98.90</td>
<td>95.11</td>
<td>77.69</td>
<td>68.76</td>
<td>50.36</td>
<td>64.17</td>
</tr>
<tr>
<td colspan="11"><strong>Direct Input Methods</strong></td>
</tr>
<tr>
<td>CausVid (Yin et al., 2025)</td>
<td>69.23</td>
<td>44.96</td>
<td>26.73</td>
<td>35.85</td>
<td>45.97</td>
<td>98.98</td>
<td>95.76</td>
<td>80.24</td>
<td>68.53</td>
<td>58.06</td>
<td>62.38</td>
</tr>
<tr>
<td>FIFO-Diffusion (Kim et al., 2024)</td>
<td>70.94</td>
<td>13.89</td>
<td>9.94</td>
<td>11.92</td>
<td>20.26</td>
<td>98.08</td>
<td>89.95</td>
<td>69.43</td>
<td>66.87</td>
<td>53.72</td>
<td>54.58</td>
</tr>
<tr>
<td>SkyReels-V2 (Chen et al., 2025a)</td>
<td>70.43</td>
<td>52.80</td>
<td>38.25</td>
<td>45.53</td>
<td>29.19</td>
<td>98.97</td>
<td>95.52</td>
<td>74.56</td>
<td>79.56</td>
<td>60.24</td>
<td>66.06</td>
</tr>
<tr>
<td>Vlogger (Zhuang et al., 2024)</td>
<td>62.96</td>
<td>37.29</td>
<td>29.47</td>
<td>33.38</td>
<td>23.11</td>
<td>95.64</td>
<td>85.08</td>
<td>67.94</td>
<td>60.23</td>
<td>41.37</td>
<td>53.18</td>
</tr>
<tr>
<td>VGoT (Zheng et al., 2024)</td>
<td>82.73</td>
<td>49.64</td>
<td>29.71</td>
<td>39.68</td>
<td>32.66</td>
<td>99.44</td>
<td>97.59</td>
<td>76.56</td>
<td>67.89</td>
<td>59.83</td>
<td>65.34</td>
</tr>
<tr>
<td>SANA-Video (Chen et al., 2025b)</td>
<td>73.99</td>
<td>41.75</td>
<td>26.19</td>
<td>33.97</td>
<td>28.17</td>
<td>98.52</td>
<td>90.89</td>
<td>72.53</td>
<td>70.68</td>
<td>59.30</td>
<td>62.09</td>
</tr>
<tr>
<td>LongLive (Yang et al., 2025a)</td>
<td>80.51</td>
<td>55.50</td>
<td>36.15</td>
<td>45.83</td>
<td>54.92</td>
<td>99.18</td>
<td>96.89</td>
<td>83.66</td>
<td>81.30</td>
<td>61.52</td>
<td>70.56</td>
</tr>
<tr>
<td>LongSANA (Chen et al., 2025b)</td>
<td>84.11</td>
<td>38.06</td>
<td>21.52</td>
<td>29.79</td>
<td>39.28</td>
<td>99.53</td>
<td>97.61</td>
<td>78.81</td>
<td>78.70</td>
<td>59.73</td>
<td>66.23</td>
</tr>
</tbody>
</table>

The following figure (Figure 3 from the original paper) shows the correlation heatmap between different evaluation dimensions, revealing that Text-Video Alignment (TVA) is strongly correlated with Temporal Quality (TQ) and HERD, while Perceptual Quality (PQ) correlates well with Dynamic Quality (DQ):

![Figure 3. Correlations between different evaluation dimensions. Correlations are computed across all generated samples.](images/3.jpg)
*该图像是一个热图，展示了不同评估维度之间的相关性，具体包括感知质量（PQ）、文本视频对齐（TVA）、动态质量（DQ）、时间质量（TQ）和人类期望实现度（HERD）。各维度的相关性通过数值表示，1.00表示完全相关，颜色深浅反映相关性强度。*

## 6.3. Ablation Studies / Parameter Analysis
The authors conducted several analyses to validate the components of their evaluation framework:

*   **Correlations between Metrics:** They found that **Text-Video Alignment (TVA)** has stronger correlations with **Temporal Quality (TQ)** and **HERD** than other dimensions. This makes sense because all three rely heavily on understanding the prompt semantics. **Perceptual Quality (PQ)** correlates well with **Dynamic Quality (DQ)**, indicating that visually high-quality videos also tend to have better motion.
*   **Human Character Consistency Check:** The authors tested whether calculating Background Consistency (BC) is better done by masking out characters or using the full frame. They found that using the **full frame** (their chosen method) aligns significantly better with human preferences (PLCC 52.80 vs 18.63) than masking characters. This suggests that humans perceive the background consistency in the context of the whole scene.
*   **HERD Implementation Comparison:** They compared their "Auditor-Evaluator" framework for HERD against a simple "Direct Scoring" method and a "QA-based" method. The following figure (Figure 4 from the original paper) shows that their proposed method generally achieves higher and more stable alignment with human judgments across dimensions like Emotional Response and Narrative Flow:

    ![Figure 4. Human alignment comparison among different HERD implementations. We display PLCC scores in this figure.](images/4.jpg)
    *该图像是一个柱状图，展示了不同 HERD 实现中的人类对齐比较。图中列出了情感反应、叙事流、角色发展、视觉风格、主题表达和整体印象等六个维度的分数。HERD 的得分普遍高于 QA 基础和直接评分方法，尤其在情感反应和视觉风格上表现突出。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper successfully introduces **LoCoT2V-Bench**, a challenging benchmark for long-form, complex text-to-video generation, and **LoCoT2V-Eval**, a holistic evaluation framework. The key conclusion is that while current state-of-the-art models can generate visually pleasing frames with stable backgrounds, they fail to maintain **fine-grained semantic alignment** and **character identity** over long durations. The proposed HERD metric effectively bridges the gap between objective metrics and subjective human expectations, providing a more comprehensive assessment of video generation quality.

## 7.2. Limitations & Future Work
*   **Limitations:** The paper relies on MLLMs and LLMs for prompt construction and evaluation. While powerful, these models can have inherent biases or hallucinations, which might affect the ground truth quality of the benchmark or the evaluation scores. The benchmark size (234 videos) is curated and high-quality but smaller than massive-scale datasets.
*   **Future Work:** The authors suggest that future research should focus on improving **prompt faithfulness** (sticking to the detailed text) and **identity preservation** (keeping characters consistent). The benchmark itself serves as a tool to drive this research.

## 7.3. Personal Insights & Critique
*   **Innovation:** The shift from "simple prompts" to "complex, story-like prompts" derived from real videos is a crucial evolution. It moves the field from "can you generate a video of X?" to "can you generate a *coherent movie* based on a script?".
*   **HERD Metric:** The introduction of HERD is particularly insightful. Most technical metrics focus on pixels or vectors, but HERD attempts to measure "narrative success" and "emotional impact," which are ultimately what users care about in long-form content.
*   **Critical View:** One potential issue is the computational cost of this evaluation framework. Running MLLMs (like GPT-5) for every video to generate hierarchical VQA chains and HERD reports is likely very expensive and time-consuming compared to calculating FID or CLIP scores. This might limit the accessibility of the benchmark for smaller research groups.
*   **Transferability:** The methodology of using an "Auditor-Evaluator" split to reduce hallucination in scoring is a brilliant design pattern that could be applied to other generative AI evaluation tasks, such as evaluating long-text generation or complex image generation.