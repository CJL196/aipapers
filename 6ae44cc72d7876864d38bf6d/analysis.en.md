# 1. Bibliographic Information

## 1.1. Title
**Visual Agentic Memory: Enabling Online Long Video Understanding via Online Indexing, Hierarchical Memory, and Agentic Retrieval**

## 1.2. Authors
The authors are **Aiden Yiliu Li**, **Nels Numan**, and **Anthony Steed**, all affiliated with the **University College London (UCL)**. Their combined expertise bridges computer vision, multimodal learning, and embodied intelligence, positioning them to tackle foundational challenges in temporal video reasoning.

## 1.3. Journal/Conference
The paper was published as a preprint on **arXiv**. While it is not currently tied to a specific peer-reviewed conference proceeding in traditional publishing pipelines, the structured submission and rigorous benchmarking indicate high relevance to top-tier computer vision and AI venues. 

## 1.4. Publication Year
**2026** (Specifically published at UTC: 2026-05-15T17:44:53.000Z).

## 1.5. Abstract
The abstract outlines a critical gap in long-form video comprehension: simply expanding context windows does not solve the problem of retaining, locating, and verifying visual evidence over extended periods. To address this, the authors propose **Visual Agentic Memory (VAM)**, a training-free framework comprising three modules: (1) `Online Indexing`, which selectively retains visually significant frames under streaming conditions; (2) `Hierarchical Memory`, which structures evidence into parallel temporal and spatial representations; and (3) `Agentic Retrieval`, which systematically searches, inspects, and verifies evidence before answering. VAM achieves state-of-the-art performance on OVO-Bench (68.41 RT+BT average) and the month-scale MM-Lifelong benchmark (17.11%), while compressing massive video streams by nearly 99.94%.

## 1.6. Original Source Link
**arXiv Preprint:** https://arxiv.org/abs/2605.16481  
**PDF Link:** https://arxiv.org/pdf/2605.16481v1  
*Status:* Official open-access preprint.

---

# 2. Executive Summary

## 2.1. Background & Motivation
Modern multimodal systems can process large amounts of visual data, yet they fundamentally fail to maintain a stable, queryable, and verifiable record of past events across hours or months. Traditional approaches suffer from several fatal flaws:
*   **Direct Generative Inference:** Relies on fixed-rate sampling and bounded context windows, leading to *attention dilution* where the model loses track of crucial early events as duration increases.
*   **Compressed Memory Modelling:** Discards fine-grained visual details to save space, causing a *recoverability collapse*. Once a frame is compressed into a textual summary, the system cannot revisit the original pixel-level evidence to verify claims.
*   **Recursive Agentic Approaches:** Iteratively refine hypotheses without grounding them in preserved raw observations, leading to memory drift and uncorrectable early errors.

    VAM enters this landscape by treating long-video understanding not as a context-window expansion problem, but as a **memory substrate orchestration** challenge. The core motivation is to decouple continuous evidence preservation from query-time reasoning, ensuring that raw visual frames remain first-class, retrievable objects.

## 2.2. Main Contributions / Findings
1.  **Evidence-Recoverable Problem Formulation:** Shifts the paradigm from maximizing input context to building an explicitly inspectable and queryable visual memory trace.
2.  **Training-Free Framework (VAM):** Proposes a pipeline that incrementally builds memory from streaming video without requiring model retraining, relying instead on structural orchestration.
3.  **Hierarchical Parallel Representation:** Introduces a dual-pathway memory storing both coarse event summaries (for fast timeline search) and fine-grained raw frames/embeddings (for direct visual verification).
4.  **Empirical Validation:** Demonstrates superior real-time perception and backward tracing capabilities on OVO-Bench, and competitive accuracy on highly demanding month-scale benchmarks (MM-Lifelong), while reducing stored data to 0.06% of the raw stream.

    ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To fully grasp VAM, novices must understand three core concepts:
*   **Multimodal Large Language Models (MLLMs):** Advanced AI architectures capable of simultaneously processing and reasoning over both text and visual inputs (e.g., images, video frames). They act as the cognitive engine that writes summaries and answers queries.
*   **Agentic AI (Agents):** Systems that do not merely passively respond to prompts but actively plan, execute sequential steps, utilize external tools (like search functions), and evaluate their own outputs to achieve complex goals.
*   **Context Window vs. Memory Substrate:** A context window is the limited amount of information an AI model can "see" at once during a single computation. A memory substrate is an external, persistent repository that allows the system to retrieve old information later. VAM focuses heavily on optimizing the latter because context windows are physically constrained by hardware.

## 3.2. Previous Works
The authors categorize existing research into three macro-paradigms:
1.  **Direct Generative Inference:** Early streaming systems like `ViSpeak` and `StreamAgent` enhance real-time interaction but lack persistent evidence preservation. They rely on fixed sampling rates, saturating quickly as video length grows.
2.  **Compressed Memory Modelling:** Methods such as $MovieChat(+)$ and `FluxMem` aggressively prune redundant frames using similarity thresholds or sparse retention strategies. While computationally efficient, they discard low-level visual data, making retrospective fact-checking impossible.
3.  **Agentic Reasoning:** Recent works like `ReMA`, `EventMemAgent`, and `VideoExplorer` employ iterative tool-use loops. However, most treat memories as abstract graphs or compressed text descriptions rather than keeping raw visual evidence accessible for inspection.

## 3.3. Technological Evolution
The field has evolved from naive dense-frame ingestion → to smart frame pruning → to interactive agent-based querying. VAM represents the mature synthesis of these stages: it utilizes intelligent pruning (to handle streaming volume) but safeguards the pruned data by maintaining raw frame backups alongside semantic summaries, thereby enabling true verification rather than just hypothesis generation.

## 3.4. Differentiation Analysis
Unlike recursive agents that "think aloud" over compressed notes, VAM adopts a **retrieval-first design**. Its primary innovation is the explicit retention of raw RGB observations as a queryable substrate. Furthermore, VAM is entirely **training-free**, relying on prompt engineering and system orchestration rather than gradient updates, making it highly adaptable to different underlying MLLM families.

---

# 4. Methodology

## 4.1. Principles
The core principle of VAM is the strict decoupling of **continuous indexing** from **query-time reasoning**. Instead of forcing the model to watch a 50-hour video all at once, VAM continuously processes incoming frames in the background, filters out useless data, and commits meaningful transitions into a hierarchical database. When a question arrives, an agentic controller navigates this database, pulling up summaries for broad strokes and raw frames for precise verification.

## 4.2. Core Methodology In-depth

### 4.2.1. System Architecture Overview
The system is built upon three coupled layers orchestrated asynchronously. The first layer ingests video and filters frames. The second organizes these frames into "events" and attaches summaries. The third acts as an intelligent researcher that reads the summaries, fetches the corresponding frames, inspects them visually, and synthesizes an answer. 
The following figure (Figure 3 from the original paper) illustrates this architecture:

![Figure 3: System architecture. Three coupled layers (Online Indexing, Hierarchical Memory, and Agentic Retrieval) feed a parallel temporal/spatial memory. At query time the agent retrieves from both representations and inspects raw frames before answering. The dashed link shows feedback driving additional retrieval.](images/3.jpg)
*该图像是图3，展示了视觉代理记忆（VAM）的系统架构。系统包含三个耦合层：在线索引处理视频流并构建事件；分层存储维护平行的时间表示与空间表示；代理检索根据查询从两者中检索证据，经视觉检查后生成基于事实的答案，虚线箭头表示反馈机制。*

### 4.2.2. Online Indexing (Building the Trace)
Online indexing transforms a dense, uncompressed video stream into a sparse but evidence-rich memory trace through three consecutive stages.

**Stage 1: Frame Filtering.** Before heavy neural processing occurs, cheap heuristic filters remove unreliable or useless frames. First, sharpness is evaluated using the variance of the Laplacian operator (a standard image processing technique to measure edge contrast). If a frame is too blurry, it is discarded based on the following rule:
\$
\operatorname{Sharpness} (I _ {t}) = \operatorname{Var} (\nabla^ {2} I _ {t, \text { gray }})\tag{1}
\$
Here, $I_t$ represents the grayscale version of the frame at time $t$, $\nabla^2$ denotes the Laplacian operator (which calculates second-order derivatives to highlight edges), and $\operatorname{Var}$ computes the statistical variance across the image. A low variance indicates a flat, blurry image lacking structural detail. Frames falling below a threshold $\tau_{blur}$ are rejected. Second, redundancy is filtered by comparing structural similarity. Only frames passing both gates advance to neural encoding. 
The following figure (Figure 4 from the original paper) demonstrates this filtering cascade:

![Figure 4: Frame filtering. Top: raw stream. Middle: frames rejected for blur ( $<\\tau_{blur}$ ) or redundancy. Bottom: retained keyframes proceeding to embedding.](images/4.jpg)
*该图像是图4，展示了视频帧过滤流程图。顶部为原始输入流；中间层通过“质量门”处理：第一道门依据拉普拉斯方差小于阈值检测模糊并剔除，第二道门依据结构相似性（SSIM）大于等于阈值过滤冗余帧；底部输出保留的关键帧并送入嵌入编码器。*

**Stage 2: Embedding Extraction.** Each retained frame is passed through a pre-trained multimodal embedding model (such as CLIP-style encoders). This produces a dense vector $e_t \in \mathbb{R}^d$ that numerically represents the frame's semantic content. These embeddings serve as the backbone for fast, cosine-similarity-based retrieval, while the actual pixel frames are saved separately for direct visual inspection.

**Stage 3: Memory Update and Boundary-Preserving Moment Commit.** The system dynamically decides if a new frame provides genuinely novel information by measuring its divergence from a moving reference frame. This is calculated using the cosine distance metric:
\$
d _ {c} (\mathbf {e} _ {t}, \mathbf {e} _ {r e f}) = 1 - \frac {\mathbf {e} _ {t} \cdot \mathbf {e} _ {r e f}}{\| \mathbf {e} _ {t} \| \| \mathbf {e} _ {r e f} \|}\tag{2}
\$
In this formula, $\mathbf{e}_t$ is the embedding of the current incoming frame, $\mathbf{e}_{ref}$ is the embedding of the last committed reference frame, $\cdot$ denotes the dot product, and $\|\cdot\|$ represents the L2 norm (Euclidean magnitude). A score close to 0 means the frames are nearly identical; a score closer to 2 means they are completely dissimilar. 

To avoid brittle fixed thresholds, VAM tracks a sliding history of distances, denoted $\mathcal{H}_d$. It applies an algorithm called Otsu partitioning to statistically separate "stable scene" distances from "scene change" distances, automatically deriving an adaptive deduplication threshold:
\$
\tau_ {d e d u p} \approx \text { AdaptiveThreshold } (\mathcal {H} _ {d}).\tag{3}
\$
When $d_c > \tau_{dedup}$, the buffered sequence of similar frames is finalized into a **Moment** (a timestamped keyframe entry), and the current frame becomes the new reference. Peaks in this distance signal drive the creation of event boundaries.
The following figure (Figure 5 from the original paper) visualizes how distance spikes trigger moment commits and event formations:

![Figure 5: Adaptive deduplication. When $d_{c}$ exceeds the adaptive $\\tau_{dedup}$ , buffered moments are committed and the reference is reset. The same distance spikes drive event formation.](images/5.jpg)
*该图像是Figure 5示意图，展示了自适应去重机制。图中横轴为时间流，纵轴为余弦距离 $d_c(e_t, e_{ref})$。当距离曲线超过橙色虚线表示的自适应阈值 $ au_{dedup}$ 时，触发事件形成并重置参考帧集（Commit Moment）。下方的连续帧流标记了缓冲期与新的参考点。*

### 4.2.3. Hierarchical Memory (Storing Evidence)
Raw embeddings alone are insufficient for long timelines. VAM groups moments into **Events** using the boundary spikes identified during indexing. An event $E_i$ is defined as a contiguous sequence of moments:
\$
E _ {i} = \{m _ {s _ {i}}, \dots , m _ {e _ {i}} \}\tag{4}
\$
Where $m_s$ and $m_e$ represent the start and end moments bounding the interval. 

Once an event is formed, the system leverages the MLLM to generate a natural language summary of the bounded clip, ensuring high-level semantics are preserved:
\$
C _ {i} = \operatorname{MLLM} (E _ {i})\tag{5}
\$
Each event thus maintains a **Parallel Representation**: 
1. *Spatial Pathway:* Contains the retained raw frames and their dense embeddings for ground-truth visual lookup.
2. *Temporal Pathway:* Contains the event summary $C_i$ and time metadata for fast semantic matching.
   Additionally, an age-aware tier policy manages storage costs: recent events keep dense frames; older events undergo JPEG recompression and increased temporal spacing, though the earliest and latest frames of any dataset are permanently anchored to prevent total data loss.

### 4.2.4. Agentic Retrieval (Answering Queries)
At query time, an MLLM acts as a bounded agent operating in a multi-turn loop. It selects from four primitive actions: `search`, `inspect`, `summarize`, or `answer`.

**Hybrid Temporal-Spatial Retrieval (`search` action):** The agent converts the user query $Q$ into a retrieval embedding $q_k$. It then scores candidates across two pathways simultaneously. Temporal retrieval measures semantic alignment against event summaries:
\$
S_{TEMP}(d_i) = \cos(\mathbf{q}_{k}, \mathbf{v}_{d_i})
\$
where $v_{d_i}$ are the summary document embeddings. Simultaneously, spatial retrieval measures visual alignment against frame-level embeddings:
\$
S_{VIS}(F_t) = \cos(\mathbf{q}_{k}, \mathbf{e}_{t})
\$\$
This hybrid approach ensures the agent locates both the broad contextual scene and the specific object/action details.

**Grounded Inspection (`inspect` action):** Retrieved candidates are treated as provisional. The agent invokes a direct visual inspection step to adjudicate conflicts:
\$
O _ {k} = \operatorname{Inspector} (\mathcal {X} _ {k} ^ {v i s}, \mathcal {X} _ {k} ^ {t e m p}, Q)\tag{6}
\$
Here, $\mathcal{X}_k^{vis}$ represents the candidate frames, $\mathcal{X}_k^{temp}$ represents the candidate summary text, and $Q$ is the ongoing query. The Inspector explicitly evaluates whether the visual pixels actually support the textual hypothesis, preventing hallucination. Finally, the agent emits an `answer` action anchored to a concrete pointer (`best_ref`) linking back to the specific turn and result index, guaranteeing full auditability.

---

# 5. Experimental Setup

## 5.1. Datasets
1.  **OVO-Bench:** A strict online evaluation benchmark containing 644 videos and 3,100 queries. Videos range from minutes to half an hour. Crucially, each response must be grounded *only* in observations available up to the query timestamp, simulating real-world streaming constraints.
2.  **MM-Lifelong (train@month split):** An extreme long-horizon benchmark featuring 105.6 hours of continuous footage captured over 51 days. It exposes the working-memory bottlenecks of modern models, with human performance exceeding model performance by over 70 percentage points.

    These datasets were chosen because short-clip benchmarks no longer reflect industrial reality (e.g., security cameras, egocentric wearables, dashcams). VAM required testbeds that demand persistent evidence tracking and massive temporal disambiguation.

## 5.2. Evaluation Metrics
1.  **Real-Time Visual Perception (RT) & Backward Tracing (BT) Average:** Composite metrics evaluating how well a system perceives live events and retrospectively retrieves earlier evidence. RT measures immediate reaction; BT measures retrospective recall. Higher is better.
2.  **Answer Accuracy (Acc.):** The standard classification/regression metric representing the percentage of correctly answered questions.
3.  **Ref@300:** Quantized temporal grounding measured at a 300-second resolution. It calculates the Intersection-over-Union (IoU) between the predicted clue interval and the annotated ground-truth interval. Specifically, the timeline is discretized into 5-minute bins, and the overlap is scored. High Ref@300 indicates precise pinpointing of *when* something happened, not just *what* happened.

## 5.3. Baselines
VAM is compared against:
*   **Proprietary MLLMs:** Gemini 3 Flash, GPT-4o.
*   **Open-Source Offline MLLMs:** Qwen2-VL family, LLaVA-Video, InternVL-V2.
*   **Online/Streaming Agents:** Streamo, ViSpeak, FluxMem, ThinkStream, StreamForest, StreamAgent, EventMemAgent.
*   **Recursive Agentic Baselines:** ReMA (with GPT-5 and Qwen3VL), LongVT.
    These baselines represent the absolute state-of-the-art across direct generation, memory compression, and agentic tool-use paradigms.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis
VAM demonstrates significant architectural advantages over pure model capacity upgrades. On OVO-Bench, VAM achieves the highest RT+BT average of **68.41**, surpassing the end-to-end Gemini 3 Flash baseline (67.46). Because both use the same base MLLM, this +0.95 gain is strictly attributable to VAM's indexing and retrieval structure. VAM particularly excels in Spatial Understanding (+23.20 vs baseline) and Episodic Memory.

On the grueling MM-Lifelong month-scale split, VAM achieves **17.11%** accuracy, placing second overall and vastly outperforming all end-to-end baselines. However, its Ref@300 score (3.65) lags behind ReMA (9.91). The authors clarify that this is a granularity trade-off: VAM operates at event-summary level, returning slightly broader intervals that contain the truth but extend beyond the exact 300-second annotation window. ReMA's aggressive recursive refinement narrows intervals more tightly, inflating its IoU score despite potentially recovering less robust visual evidence. 

## 6.2. Data Presentation (Tables)
The following are the results from Table 1 of the original paper: OVO-Bench performance across all modes.

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="7">Real-Time Visual Perception</th>
<th colspan="4">Backward Tracing</th>
<th colspan="4">Forward Active Responding</th>
<th rowspan="2">RT+BT Avg.</th>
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
<th>REC</th>
<th>SSR</th>
<th>CRR</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr><td>Human Agents</td><td>93.96</td><td>92.57</td><td>94.83</td><td>92.70</td><td>91.09</td><td>94.02</td><td>93.20</td><td>92.59</td><td>93.02</td><td>91.37</td><td>92.33</td><td>95.48</td><td>89.67</td><td>93.56</td><td>92.90</td><td>92.77</td><td>92.81</td></tr>
<tr><td colspan="18">Proprietary MLLMs</td></tr>
<tr><td>Gemini 3 Flash Google [2025]</td><td>86.58</td><td>68.81</td><td>79.31</td><td>58.99</td><td>70.30</td><td>70.65</td><td>72.44</td><td>58.92</td><td>76.35</td><td>52.15</td><td>62.47</td><td>35.53</td><td>74.24</td><td>61.67</td><td>57.15</td><td>67.46</td><td>64.02</td></tr>
<tr><td>GPT-4o OpenAI [2024]</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>27.58</td><td>73.21</td><td>59.40</td><td>53.40</td><td>62.61</td><td>59.54</td></tr>
<tr><td colspan="18">Open-Source Offline MLLMs</td></tr>
<tr><td>Qwen2-VL-72B Wang et al. [2024a]</td><td>65.77</td><td>60.55</td><td>69.83</td><td>51.69</td><td>69.31</td><td>54.35</td><td>61.92</td><td>52.53</td><td>60.81</td><td>57.53</td><td>56.96</td><td>38.83</td><td>64.07</td><td>45.00</td><td>49.30</td><td>59.44</td><td>56.06</td></tr>
<tr><td>LLaVA-Video-7B Zhang et al. [2025c]</td><td>69.13</td><td>58.72</td><td>68.83</td><td>49.44</td><td>74.26</td><td>59.78</td><td>63.36</td><td>56.23</td><td>57.43</td><td>7.53</td><td>40.40</td><td>34.10</td><td>69.95</td><td>60.42</td><td>54.82</td><td>51.88</td><td>52.86</td></tr>
<tr><td>LLaVA-OneVision-7B Li et al. [2025]</td><td>66.44</td><td>57.80</td><td>73.28</td><td>53.37</td><td>71.29</td><td>61.96</td><td>64.02</td><td>54.21</td><td>55.41</td><td>21.51</td><td>43.71</td><td>25.64</td><td>67.09</td><td>58.75</td><td>50.49</td><td>53.86</td><td>52.74</td></tr>
<tr><td>Qwen2-VL-7B Wang et al. [2024a]</td><td>60.40</td><td>50.46</td><td>56.03</td><td>47.19</td><td>66.34</td><td>55.43</td><td>55.97</td><td>47.81</td><td>35.48</td><td>56.08</td><td>46.46</td><td>31.66</td><td>65.82</td><td>48.75</td><td>48.74</td><td>51.22</td><td>50.39</td></tr>
<tr><td>InternVL-V2-8B Chen et al. [2024c]</td><td>67.11</td><td>60.55</td><td>63.79</td><td>46.07</td><td>68.32</td><td>56.52</td><td>60.39</td><td>48.15</td><td>57.43</td><td>24.73</td><td>43.44</td><td>26.50</td><td>59.14</td><td>54.14</td><td>46.59</td><td>51.92</td><td>50.14</td></tr>
<tr><td>LongVU-7B Shen et al. [2025]</td><td>53.69</td><td>53.21</td><td>62.93</td><td>47.75</td><td>68.32</td><td>59.78</td><td>57.61</td><td>40.74</td><td>59.46</td><td>4.84</td><td>35.01</td><td>12.18</td><td>69.48</td><td>60.83</td><td>47.50</td><td>46.31</td><td>46.71</td></tr>
<tr><td>Qwen3-VL-8B Bai et al. [2025]</td><td>75.17</td><td>58.72</td><td>72.41</td><td>57.30</td><td>70.30</td><td>59.24</td><td>65.52</td><td>56.57</td><td>69.59</td><td>12.37</td><td>46.18</td><td>47.13</td><td>67.57</td><td>52.50</td><td>55.73</td><td>55.85</td><td>55.81</td></tr>
<tr><td colspan="18">Open-Source Online MLLMs/Agents</td></tr>
<tr><td>Flash-VStream-7B Zhang et al. [2025a]</td><td>24.16</td><td>29.36</td><td>28.45</td><td>33.71</td><td>25.74</td><td>28.80</td><td>28.37</td><td>39.06</td><td>37.16</td><td>5.91</td><td>27.38</td><td>8.02</td><td>67.25</td><td>60.00</td><td>45.09</td><td>27.88</td><td>33.61</td></tr>
<tr><td>VideoLLM-online-8B Chen et al. [2024a]</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td>-</td><td>-</td><td>-</td><td>-</td><td>19.26</td><td>-</td></tr>
<tr><td>Dispider Qian et al. [2025]</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>18.05</td><td>37.36</td><td>48.75</td><td>34.72</td><td>45.31</td><td>41.78</td></tr>
<tr><td>Streamo-7B (2fps*) Xia et al. [2026]</td><td>77.18</td><td>66.06</td><td>76.72</td><td>45.51</td><td>66.34</td><td>72.83</td><td>67.44</td><td>55.56</td><td>58.11</td><td>33.87</td><td>49.18</td><td>30.84</td><td>57.55</td><td>82.50</td><td>56.96</td><td>58.31</td><td>57.86</td></tr>
<tr><td>ViSpeak-7B Fu et al. [2025b]</td><td>75.17</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.28</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>33.81</td><td>68.52</td><td>60.42</td><td>54.25</td><td>61.90</td><td>59.35</td></tr>
<tr><td>FluxMem Xie et al. [2026]</td><td>81.20</td><td>59.60</td><td>70.70</td><td>53.40</td><td>75.20</td><td>63.00</td><td>67.18</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
<tr><td>ThinkStream-3B Liu et al. [2026]</td><td>85.23</td><td>64.22</td><td>69.82</td><td>49.43</td><td>69.31</td><td>64.13</td><td>67.02</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.29</td><td>-</td><td>-</td><td>-</td><td>-</td><td>59.66</td><td>-</td></tr>
<tr><td>StreamForest-7B Zeng et al. [2025]</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.01</td><td>32.81</td><td>70.59</td><td>57.08</td><td>53.49</td><td>56.61</td><td>55.57</td></tr>
<tr><td>StreamAgent Yang et al. [2025a]</td><td>71.20</td><td>53.20</td><td>63.60</td><td>53.90</td><td>67.30</td><td>58.70</td><td>61.32</td><td>54.80</td><td>58.10</td><td>25.80</td><td>46.23</td><td>35.90</td><td>48.40</td><td>52.00</td><td>45.43</td><td>53.78</td><td>50.99</td></tr>
<tr><td>EventMemAgent Wen et al. [2026]</td><td>75.84</td><td>69.72</td><td>73.28</td><td>55.62</td><td>67.33</td><td>67.93</td><td>68.29</td><td>59.60</td><td>70.95</td><td>43.55</td><td>58.03</td><td>33.67</td><td>72.02</td><td>62.08</td><td>55.92</td><td>63.16</td><td>60.75</td></tr>
<tr><td colspan="18">Ours</td></tr>
<tr><td>VAM (Ours)</td><td>85.23</td><td>76.15</td><td>81.90</td><td>82.19</td><td>74.26</td><td>73.91</td><td>78.94</td><td>62.29</td><td>66.22</td><td>45.16</td><td>57.89</td><td>22.78</td><td>58.82</td><td>65.42</td><td>49.01</td><td>68.41</td><td>61.95</td></tr>
</tbody>
</table>

The following are the results from Table 3 of the original paper: MM-Lifelong train@month comparison.

<table>
<thead>
<tr>
<th>Method</th>
<th>Acc.</th>
<th>Ref@300</th>
<th>Method</th>
<th>Acc.</th>
<th>Ref@300</th>
</tr>
<tr>
<td colspan="3">End-to-End MLLMs</td>
<td colspan="3">Agentic Methods</td>
</tr>
</thead>
<tbody>
<tr>
<td>GPT-5</td>
<td>10.15</td>
<td>1.39</td>
<td>LongVT-7B</td>
<td>5.83</td>
<td>1.71</td>
</tr>
<tr>
<td>Qwen3-VL-235B-A22B</td>
<td>9.09</td>
<td>0.39</td>
<td>ReMA with GPT-5</td>
<td>17.62</td>
<td>9.91</td>
</tr>
<tr>
<td>Qwen3-VL-30B-A3B</td>
<td>8.33</td>
<td>0.48</td>
<td>ReMA with Qwen3VL-A22B</td>
<td>14.23</td>
<td>6.01</td>
</tr>
<tr>
<td>Video-XL-2-8B</td>
<td>6.02</td>
<td>0.00</td>
<td>Human</td>
<td>82.5</td>
<td>31.2</td>
</tr>
<tr>
<td>Eagle-2.5-8B</td>
<td>3.76</td>
<td>1.59</td>
<td colspan="3">Ours</td>
</tr>
<tr>
<td>Nemotron-v2-12B</td>
<td>7.52</td>
<td>0.19</td>
<td>VAM (Ours)</td>
<td>17.11</td>
<td>3.65</td>
</tr>
</tbody>
</table>

## 6.3. Parameter & Efficiency Analysis
VAM drastically reduces storage footprint without sacrificing performance. On the MM-Lifelong month-long run, raw video contained ~11.4 million frames. Even uniform 1 fps sampling would require ~380k frames. VAM's adaptive indexing compresses this to just **6,876 frames (0.06% of raw data)**. This proves that boundary-sensitive, evidence-driven pruning is far superior to static rate-limiting. Additionally, the strong performance on Forward Active Responding is intentionally moderated by VAM's design; the agent is engineered to seek citation proof, making it cautious about committing to predictions until sufficient evidence is gathered, even if it means withholding a forecast prematurely.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
VAM establishes that long-horizon video understanding is fundamentally an information architecture problem rather than a pure scaling problem. By integrating adaptive online indexing, hierarchical memory tiering, and strict agentic retrieval/inspection loops, VAM delivers a transparent, auditable, and highly efficient pipeline. It successfully narrows the human-model gap on massive scale datasets while consuming a fraction of the computational and storage resources required by competitors.

## 7.2. Limitations & Future Work
The authors acknowledge three primary limitations:
1.  **Modality Asymmetry:** VAM is heavily optimized for vision. Audio (speech, ambient alarms, environmental sounds) lacks an equally rich preservation substrate, limiting holistic situational awareness.
2.  **Long-Term Scaling:** As archives expand toward years, coarse temporal localization remains easy, but fine-grained disambiguation degrades. Search and verification costs scale non-linearly with memory density.
3.  **Operational Cost:** The multi-turn agentic loop involving repeated visual inspections demands substantial inference latency, hindering deployment in ultra-low-latency real-time applications.

    Future work targets audio-visual integration, lighter retrieval controllers, and privacy-preserving indexing mechanisms.

## 7.3. Personal Insights & Critique
**Inspirations & Transferability:** VAM's separation of indexing and retrieval is a masterclass in modular AI design. This architecture could be directly transferable to **autonomous vehicle logging**, **industrial asset monitoring**, and **legal/forensic video analysis**, where verifiable chain-of-custody and exact timestamp retrieval are legally mandated. The strict Pydantic schema validation for agent actions is also a brilliant move toward reproducible, safe agentic control, mitigating common LLM hallucination issues in planning loops.

**Critique & Unverified Assumptions:** The reliance on adaptive Otsu thresholds for event boundaries assumes that visual distance correlates perfectly with semantic importance. In videos where a camera pans slowly across a static scene, the embedding distance might spike artificially due to motion parallax, fragmenting a single logical event into multiple noisy ones. Furthermore, the system's heavy dependence on repeated MLLM calls for inspection introduces a significant financial and latency bottleneck for commercial scaling. Finally, the lack of native audio handling severely limits applicability in scenarios dominated by verbal contracts or acoustic cues, which are often the crux of investigative inquiries.