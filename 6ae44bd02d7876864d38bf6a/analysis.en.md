# 1. Bibliographic Information

## 1.1. Title
**Title:** OASIS: On-Demand Hierarchical Event Memory for Streaming Video Reasoning

## 1.2. Authors
**Authors:** Zhijia Liang, Jiaming Li, Weikai Chen, Yanhao Zhang, Haonan Lu, Guanbin Li
**Affiliations:** The authors are primarily affiliated with Sun Yat-sen University, with contributions from OPPO AI Center, Shenzhen Loop Area Institute, and Guangdong Key Laboratory of Big Data Analysis and Processing. Guanbin Li serves as a corresponding author.

## 1.3. Journal/Conference
**Journal/Conference:** Published on arXiv (preprint server). While not formally peer-reviewed at a top-tier conference yet, arXiv serves as the primary dissemination platform for cutting-edge computer vision and multimodal learning research. The rapid publication timeline indicates active community interest in real-time streaming video understanding.

## 1.4. Publication Year
**Publication Year:** 2026 (Released: April 18, 2026)

## 1.5. Abstract
**Abstract:** The paper addresses the challenge of streaming video reasoning, where historical context grows infinitely while useful evidence remains highly sparse. Traditional methods either drown models in redundant data or lose crucial details through aggressive compression. OASIS introduces a novel, training-free framework that organizes streaming history into a hierarchical event memory. It employs a controlled refinement strategy: initially performing coarse reasoning on a short working context, and only triggering semantically grounded retrieval (fine reasoning) when uncertainty arises. Driven by high-level intent rather than simple embedding similarity, OASIS achieves precise on-demand retrieval, significantly improving long-horizon accuracy and compositional reasoning while maintaining bounded token costs and low latency.

## 1.6. Original Source Link
**Original Source Link:** https://arxiv.org/abs/2604.17052
**Status:** Official Preprint on arXiv. Code is publicly available at https://github.com/Solus-sano/OASIS.

---

# 2. Executive Summary

## 2.1. Background & Motivation
**Background & Motivation:** Real-world applications like autonomous driving, security monitoring, augmented reality (AR) glasses, and embodied agents operate in a continuous, unbounded streaming regime. The core problem lies in the mismatch between infinite temporal history and highly localized, task-specific evidence. Naively retaining all past frames causes `attention collapse` (where the model loses focus on current signals amidst historical noise), while permanent compression irreversibly erases decisive facts. 

Unlike humans who maintain a focused working memory and selectively recall specific past moments only when necessary, machines struggle to distinguish between essential signal and redundant desert. The entry point of this paper is the realization that the central difficulty in streaming video is not storage capacity or token scheduling, but **temporal routing**: discovering exactly where to look in the vast history. The innovative idea is to treat streaming reasoning as an "oasis-seeking" mechanism, implementing structured, on-demand retrieval driven by semantic intent rather than brute-force context stacking.

## 2.2. Main Contributions / Findings
**Main Contributions / Findings:**
1. **Paradigm Shift:** Reframes streaming video reasoning from a capacity-scaling problem to a temporal routing task, emphasizing on-demand identification of decisive regions.
2. **OASIS Framework:** Introduces a hierarchical event memory (comprising short windows, medium buffers, and a dynamically merging Event Forest) paired with a two-phase reasoning protocol (coarse inference followed by semantic fine reasoning).
3. **Plug-and-Play Implementation:** The architecture is entirely training-free and model-agnostic, attaching seamlessly to various streaming Multimodal Large Language Models (MLLMs).
4. **Empirical Validation:** Demonstrates substantial gains in long-horizon accuracy, compositional reasoning, and real-time perception across multiple benchmarks (OVO-Bench, StreamingBench, StreamBench), while drastically reducing token consumption and keeping request latency low.

   ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To fully grasp the paper, several foundational concepts must be understood:
- **Multimodal Large Language Model (MLLM):** A large-scale AI architecture capable of processing and generating both visual (images/video frames) and textual inputs simultaneously. They typically utilize a vision encoder to convert frames into tokens, which are then fed into a transformer-based language model for reasoning.
- **Retrieval-Augmented Generation (RAG):** An AI paradigm where a model first searches an external knowledge base or memory for relevant information before generating an answer. Standard RAG relies on embedding similarity between the query and retrieved documents.
- **Attention Collapse:** A critical failure mode in Transformer-based sequence models when processing excessively long contexts. The self-attention mechanism distributes computational focus across thousands of tokens, causing the model to lose precision on immediate, critical signals (the "needle in a haystack" problem).
- **Streaming Video Understanding:** The task of analyzing video sequences that arrive continuously over time, requiring the system to make real-time decisions without access to future frames or the ability to rewind arbitrarily.

## 3.2. Previous Works
Prior approaches to long-video understanding generally fall into three categories:
1. **Sparse Frame Sampling / Temporal Pooling:** Methods compress videos by selecting a fixed subset of frames (e.g., every 3rd second) to fit within context limits. While efficient for global summarization, they discard fine-grained temporal evidence.
2. **Hierarchical Tree Structures:** Approaches like `VideoTree` organize videos into coarse-to-fine trees to allocate computation preferentially. However, these assume fully observed, offline videos and require rebuilding search structures as the stream grows.
3. **Online Memory Stacking:** Early streaming methods attempt to retain all history via compression or external memory buffers but rigidly concatenate retrieved cues with current frames, entangling heterogeneous temporal information and inducing attention collapse.

## 3.3. Technological Evolution
The field has evolved from naive context stacking $\rightarrow$ static sampling/pooling $\rightarrow$ offline hierarchical structuring $\rightarrow$ online adaptive routing. The technological gap addressed here is the lack of an **online-maintained, bounded memory structure** that supports cross-query reuse without continuous rebuilding. OASIS bridges this by introducing an `Event Forest` that updates asynchronously and merges nodes dynamically, enabling true real-time interactivity.

## 3.4. Differentiation Analysis
Compared to baseline RAG or naive context accumulation, OASIS differs fundamentally in retrieval strategy. Standard RAG embeds the raw user question and retrieves top-k visually similar segments, often returning irrelevant memories (e.g., retrieving "classroom" objects when asked about a "teddy bear"). OASIS bypasses direct query matching. Instead, it forces the model to first evaluate its current context, infer what *missing* evidence would make the answer decidable, and generates a task-oriented internal hypothesis to route retrieval. This shifts retrieval from `keyword/visual similarity` to `semantic intent-driven planning`.

---

# 4. Methodology

## 4.1. Principles
The core principle of OASIS is **controlled refinement**. The system operates under a dual-phase cognitive architecture inspired by human working memory. It maintains a bounded operational substrate (recent frames and summaries) and treats long-term history as a navigable database. By default, the model attempts to answer using only this short context. Only when the model detects insufficient information does it trigger a fine-grained retrieval phase. This minimizes token overhead and prevents attention dilution, ensuring that retrieval is always semantically justified rather than computationally wasteful.

## 4.2. Core Methodology In-depth (Layer by Layer)

### 4.2.1. Hierarchical Event Memory Construction
OASIS maintains a hierarchical memory consisting of three tiers to manage temporal scales efficiently. First, a `Short Window` captures the immediate present. Given a video stream $V = \{X_{t}\}_{t=1}^{n}$ and a query raised at frame $t_{i}$, the short window retains recent frames $W_{s} = \{X_{t}\}_{t=t_{i}-\tau_{s}}^{t_{i}}$ at a high frame rate $r_{s}$, preserving fine-grained visual details for real-time grounding. Second, a `Medium-Resolution Buffer` expands the perceptual field slightly backward, retaining frames $W_{m} = \{X_{t}\}_{t=t_{i}-\tau_{m}}^{t_{i}}$ at a lower rate $r_{m}$ ($r_{m} < r_{s}$), capturing transitional context without overwhelming the model. Third, to handle long-term history, OASIS constructs a `Multi-Resolution Event Hierarchy` organized as an `Event Forest`. As the video stream unfolds, sequential non-overlapping temporal windows are processed. For every incoming window of $t_{m}$ frames, the system uniformly samples $n_{f}$ key frames and abstracts the content into a new event node, immediately adding it to the forest to stay synchronized with the live stream. Initially, the $j$-th node $R_{j}$ is constructed by:
\$
\mathbf {R} _ {j} = \big ([ t _ {s} ^ {(j)}, t _ {e} ^ {(j)} ], \mathbf {F} _ {j}, s _ {j}, \mathbf {e} _ {j}, d _ {j} \big).
\$
Here, $[t_{s}^{(j)}, t_{e}^{(j)}]$ denotes the time interval covered by the node. $\mathbf{F}_{j}$ is a 4D tensor of sampled key frames. $s_{j}$ is a natural language summary of observable facts generated by an MLLM. $\mathbf{e}_{j} = \mathbf{E}(s_{j})$ is the embedding vector of this summary produced by an encoder $\mathbf{E}$. Finally, $d_{j}$ represents the hierarchical depth level. All nodes originating directly from the video stream are initialized as level-0 leaf nodes ($d_{j} = 0$). The collection of these initial nodes forms the root set $\mathcal{R}$.

### 4.2.2. Dynamic Node Merging and Maintenance
If left unmanaged, the root set would grow linearly and indefinitely, making retrieval computationally prohibitive. To enforce bounded complexity, OASIS implements an online merging mechanism triggered whenever $|\mathcal{R}|$ exceeds a threshold $n_{r}$. The system greedily selects temporally adjacent root pairs $(\mathbf{R}_{j}, \mathbf{R}_{k})$ with the highest structural merging score. The scoring function elegantly balances semantic coherence against hierarchical preservation:
\$
\operatorname{score} \left(\mathbf {R} _ {j}, \mathbf {R} _ {k}\right) = \cos \left(\mathbf {e} _ {j}, \mathbf {e} _ {k}\right) - \lambda \left(d _ {j} + d _ {k}\right).
\$
In this equation, $\cos(\cdot)$ measures the cosine similarity between the embeddings of adjacent nodes, promoting the fusion of semantically related events. The term $\lambda \left(d _ {j} + d _ {k}\right)$ applies a penalty weighted by hyperparameter $\lambda$, discouraging the premature merging of deeply nested nodes to avoid over-abstraction and preserve granular memory. Once a pair is selected, they are fused into a parent node $R_{l}$ formulated as:
\$
\begin{array}{r l} & {\mathbf {R} _ {l} = \big ([ t _ {s} ^ {(l)}, t _ {e} ^ {(l)} ], \mathbf {F} _ {l}, \mathbf {s} _ {l}, \mathbf {e} _ {l}, d _ {l} \big),} \\ & {\qquad t _ {s} ^ {(l)} = t _ {s} ^ {(j)}, \quad t _ {e} ^ {(l)} = t _ {e} ^ {(k)},} \\ & {\qquad \mathbf {F} _ {l} = \mathrm{Uniform} (\mathbf {F} _ {j} \oplus \mathbf {F} _ {k})} \\ & {\qquad s _ {l} = \mathrm{Merge} \big (s _ {j}, s _ {k} \big),} \\ & {\qquad \mathbf {e} _ {l} = \mathbf {E} (s _ {l}),} \\ & {\qquad d _ {l} = \max \left(d _ {j}, d _ {k}\right) + 1.} \end{array}
\$
Here, $\oplus$ denotes concatenation, $\mathrm{Uniform}(\cdot)$ resamples frames to maintain the budget $n_f$, and $\mathrm{Merge}(\cdot)$ uses an LLM to synthesize the two summaries chronologically. The parent node replaces the children in the root set, establishing a directed acyclic graph that adaptsively summarizes long streams.

### 4.2.3. QA Summary Update Mechanism
To handle multi-turn dialogues coherently, OASIS maintains a Question-Answer (QA) summary. When a query $q_{i}$ yields an answer $a_{i}$, the system iteratively updates the running dialogue context:
\$
s _ {\mathrm{qa}} \leftarrow \operatorname{LLM} \bigl (s _ {\mathrm{qa}}, (q _ {i}, a _ {i}) \bigr).
\$
This compact summary prevents exponential growth in dialogue history while preserving entity consistency. Additionally, each historical pair is embedded as $\mathbf{e}_j^{\mathrm{q}} = \mathbf{E}(q_j \oplus a_j)$ for targeted retrieval during the fine reasoning phase.

### 4.2.4. Two-Phase Reasoning Strategy
OASIS executes a disciplined two-stage reasoning policy to balance fidelity and reach. Upon receiving a question $q_{i}$, the system first engages `Coarse Reasoning`. It supplies the MLLM with an immediately accessible context $\mathbf{C}_{\text{coarse}}$, comprising the short window $W_s$, medium buffer $W_m$, root node summaries $\{s_j\}$, and the QA summary $s_{qa}$. The model evaluates the query using:
\$
\text { Think }, \hat {a} _ {i} \leftarrow \operatorname{MLM} \bigl (p _ {\text { sys }}, \mathbf {C} _ {\text { coarse }}, q _ {i} \bigr).
\$
Crucially, the system prompt enforces a strict dichotomy in the output. If the current context holds sufficient facts, the model outputs the answer wrapped in $<answer>...</answer>$ tags, terminating the process. If information is lacking or distant, it must invoke a specific tool using the `<tool_call>` token instead of guessing. This parsing mechanism actively suppresses hallucination and prevents the model from erroneously applying old evidence to resolve present-moment queries.

### 4.2.5. Fine Reasoning and Greedy Pruning
When the `<tool_call>` token is detected, the system transitions to `Fine Reasoning`. The model first plans a semantic retrieval hypothesis $I_{i}$ extracted from its intermediate thoughts. Unlike raw questions, $I_{i}$ acts as a task-oriented internal query (e.g., transforming "Was there anyone there?" into "people in the living room"). This hypothesis is encoded as $\mathbf{E}(I_{i})$ and compared against the Event Forest and QA history. To retrieve diverse evidence, OASIS employs a `Greedy Pruning Strategy` (Algorithm 1) to prevent lineage redundancy (retrieving both a parent and child node). The algorithm initializes a candidate pool $C$, computes similarity scores $s_j$, sorts them descendingly, and iteratively selects the top node while simultaneously removing its ancestors and descendants from $C$:
```python
Require: Event forest F with node set {R_j}, retrieval query I_i, embedding encoder E, number of retrieved nodes k_f
Ensure: Selected event nodes E^⋆ (up to k_f, hierarchically deduplicated)
1:  C ← {R_j | R_j ∈ F}   ▷ initialize candidate set with all nodes
2:  s_j ← cos(E(I_i), e_j) for each R_j ∈ C   ▷ compute similarity scores
3:  sort C by s_j in descending order
4:  E^⋆ ← ∅ 
5:  while |E^⋆| < k_f and C ≠ ∅ do
6:       R^⋆ ← pop highest-scoring node from C
7:       E^⋆ ← E^⋆ ∪ {R^⋆} 
8:       C ← C \ (Ancestors(R^⋆) ∪ Descendants(R^⋆))   ▷ prune lineage nodes
9:  end while
10: return E^⋆
```
Finally, the retrieved key frames and QA pairs form $\mathbf{C}_{\text{fine}}$, which is appended to the coarse context to generate the definitive response:
\$
a _ {i} \leftarrow \operatorname{MLLM} \left(p _ {\text { sys }}, \mathbf {C} _ {\text { coarse }}, q _ {i}, \mathbf {C} _ {\text { fine }}\right).
\$

![Figure 1. (a) Comparison of the OASIS framework with conventional streaming video understanding methods. Full Context Method: Blindly stacks all historical frames into the MLLM, leading to high cost and attention collapse. Naive RAG Method: Uses a fixed-policy (e.g., top-k) retrieval that is not task-adaptive. The rigid memory access policy retrieve and stack evidence into a single context window alongside the present-moment frames all the time, inevitably contaminates the reasoning process. OASIS: The model first performs a Coarse Reasoning using a Short Context. If insufficient, it initiates a Fine Reasoning phase, infers what additional evidence would make the answer decidable, and uses this semantic hypothesis to route a precise jump into the hierarchical event memory. (b) On the query “Were there any teddy bear dolls in the classroom?”, Naive RAG embeds the raw query and broadly matches “in classroom”, retrieving semantically irrelevant memories. OASIS infer what evidence is needed to solve the problem based on memory, yielding a precise answer.](images/2.jpg)  
*该图像是OASIS框架示意图。图(a)展示了长短期视频流与分层事件记忆结构；图(b)对比了传统RAG与OASIS在查询“教室是否有泰迪熊”时的表现：OASIS通过粗推理生成语义假设，精准检索到相关事件（书架上的毛绒动物）并得出正确结论，而传统方法因盲目匹配关键词导致检索失败。*

Figure 1(b) vividly contrasts this approach with naive RAG. Where traditional embedding search broadly matches keywords and retrieves irrelevant memories, OASIS's semantic hypothesis precisely routes to the correct historical event, yielding accurate answers.

---

# 5. Experimental Setup

## 5.1. Datasets
The authors evaluated OASIS across four distinct streaming benchmarks:
1. **OVO-Bench:** Focuses on realistic online understanding under strict temporal constraints. It features 644 independent videos. Key evaluation subsets include `Perception` (testing real-time visual grounding and resistance to attention collapse) and `Backward` (testing episodic memory and retrospective reasoning across long horizons).
2. **StreamingBench:** Simulates continuous multi-turn interactions with 900 videos and 4,500 questions. It evaluates `Real-Time All` understanding, `Misleading Context Understanding (MCU)` (handling distractors), `Anomaly Context Understanding (ACU)` (detecting subtle changes), and `Sequential Question Answering (SQA)` (tracking long-term dependencies).
3. **StreamBench:** An open-ended benchmark focusing on complex multi-turn dialogue and object/memory search tasks under less constrained formats.
4. **HourVideo & Long-Clip OVO-Bench:** Constructed specifically to stress-test hour-scale egocentric videos (>20 mins) and long clips (>15 mins), validating long-horizon capability.

## 5.2. Evaluation Metrics
The primary metric used throughout the study is **Accuracy (%)**, quantifying the percentage of correctly answered queries.
**Conceptual Definition:** Measures the model's precision in aligning its final prediction with ground-truth labels or expert annotations. In streaming contexts, it reflects both perceptual grounding accuracy and logical consistency across time.
**Mathematical Formula:**
\$
\mathrm{Accuracy} = \frac{N_{correct}}{N_{total}} \times 100\%
\$
**Symbol Explanation:** $N_{correct}$ is the number of queries where the model's output matches the reference answer. $N_{total}$ is the total number of evaluated queries in the benchmark subset.

## 5.3. Baselines
OASIS was benchmarked against two extensive categories:
1. **Offline SOTA MLLMs:** Including Gemini-1.5 Pro, GPT-4o, LLaVA-OneVision, InternVL2, LongVA, and Qwen2.5-VL. These represent maximum performance ceilings given unlimited context availability.
2. **Online SOTA MLLMs:** Including Flash-VStream, VideoLLM-online, Dispider, and StreamChat. These simulate the online protocol where models only see history up to timestamp $t_i$, providing fair comparisons for streaming-specific architectures.

   ---

# 6. Results & Analysis

## 6.1. Core Results Analysis
OASIS consistently outperforms baselines, particularly excelling in tasks prone to attention collapse or requiring deep episodic recall. On OVO-Bench, equipping Qwen3-VL-8B with OASIS yielded a massive $+11.35$ gain in the Perception scenario, proving that constraining attention to a short-window successfully eliminates distraction from historically salient but irrelevant events. Concurrently, Backward reasoning improved by $+6.02$, demonstrating that plan-driven retrieval effectively compensates for irreversible information loss. Cross-backbone tests on GLM-4.6V confirmed the framework's generalizability with a $+13.43$ Perception gain. On StreamingBench, OASIS achieved dominant results in MCU ($+13.86$ improvement) and SQA ($+9.50$ improvement), highlighting superior stability under misleading contexts and conversational dependency tracking.

## 6.2. Data Presentation (Tables)
The following are the results from [Table 1] of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">frames</th>
<th colspan="7">Perception</th>
<th colspan="4">Backward</th>
</tr>
<tr>
<th>OCR</th><th>ACR</th><th>ATR</th><th>STU</th><th>FPD</th><th>OJR</th><th>Avg</th>
<th>EPM</th><th>ASI</th><th>HLD</th><th>Avg</th>
</tr>
</thead>
<tbody>
<tr><td>Gemini 1.5 Pro</td><td>1fps</td><td>85.91</td><td>66.97</td><td>79.31</td><td>58.43</td><td>63.37</td><td>61.96</td><td>69.32</td><td>58.59</td><td>76.35</td><td>52.64</td><td>62.54</td></tr>
<tr><td>GPT-4o</td><td>64</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td></tr>
<tr><td>LLaVA-Video-7B</td><td>64</td><td>69.13</td><td>58.72</td><td>68.83</td><td>49.44</td><td>74.26</td><td>59.78</td><td>62.32</td><td>56.23</td><td>53.47</td><td>51.53</td><td>53.74</td></tr>
<tr><td>LLaVA-OneVision-7B</td><td>64</td><td>66.44</td><td>57.80</td><td>73.28</td><td>53.37</td><td>71.29</td><td>61.96</td><td>62.04</td><td>56.24</td><td>55.41</td><td>21.51</td><td>43.71</td></tr>
<tr><td>Qwen2-VL-7B</td><td>64</td><td>40.40</td><td>50.46</td><td>63.76</td><td>47.19</td><td>66.34</td><td>53.55</td><td>50.98</td><td>48.71</td><td>35.45</td><td>45.03</td><td>43.73</td></tr>
<tr><td>Qwen2-VL-72B</td><td>64</td><td>65.77</td><td>60.55</td><td>69.83</td><td>51.69</td><td>69.31</td><td>54.35</td><td>61.92</td><td>52.53</td><td>60.81</td><td>57.53</td><td>56.95</td></tr>
<tr><td>Flash-VStream-7B</td><td>1fps</td><td>24.16</td><td>29.36</td><td>28.45</td><td>33.71</td><td>25.74</td><td>28.80</td><td>28.37</td><td>39.06</td><td>37.16</td><td>5.91</td><td>27.38</td></tr>
<tr><td>VideoLLM-online-8B</td><td>2fps</td><td>8.05</td><td>2.83</td><td>12.04</td><td>14.04</td><td>45.54</td><td>21.10</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td>16.24</td></tr>
<tr><td>StreamChat ‡</td><td>15fps</td><td>51.68</td><td>47.71</td><td>58.62</td><td>41.01</td><td>61.06</td><td>47.83</td><td>50.12</td><td>50.17</td><td>54.05</td><td>37.63</td><td>47.39</td></tr>
<tr><td>Dispider</td><td>1fps</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>45.43</td><td>36.06</td></tr>
<tr><td>Qwen2.5-VL-7B ‡</td><td>0.5fps</td><td>76.51</td><td>57.80</td><td>68.10</td><td>46.63</td><td>66.34</td><td>56.52</td><td>60.93</td><td>49.83</td><td>58.11</td><td>44.62</td><td>50.24</td></tr>
<tr><td>+ OASIS</td><td>-</td><td>85.23</td><td>72.48</td><td>66.38</td><td>52.25</td><td>67.33</td><td>64.67</td><td>67.26</td><td>51.85</td><td>58.78</td><td>48.92</td><td>52.61</td></tr>
<tr><td>Qwen3-VL-8B ‡</td><td>0.5fps</td><td>83.89</td><td>58.72</td><td>70.69</td><td>56.18</td><td>69.31</td><td>64.13</td><td>66.79</td><td>51.18</td><td>60.81</td><td>43.55</td><td>51.19</td></tr>
<tr><td>+ OASIS</td><td>-</td><td>91.95</td><td>80.73</td><td>81.03</td><td>67.42</td><td>67.33</td><td>79.89</td><td>78.14</td><td>61.95</td><td>60.14</td><td>47.31</td><td>57.21</td></tr>
</tbody>
</table>

The following are the results from [Table 2] of the original paper:

| Model | frames | Real-Time All | ACU | MCU | SQA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Gemini 1.5 pro | 1 fps | 75.69 | 51.41 | 40.73 | 54.80 |
| GPT-4o | 64 | 73.28 | 41.20 | 38.40 | 32.80 |
| LLaVA-OneVision-7B | 32 | 71.12 | 35.60 | 36.00 | 27.27 |
| Qwen2-VL-7B | 0.2–1 fps † | 69.04 | 31.20 | 26.00 | 39.60 |
| InternVL-V2-8B | 16 | 63.72 | 32.00 | 31.20 | 32.32 |
| Video-LLama2-7B | 32 | 49.52 | 24.80 | 26.80 | 18.67 |
| StreamChat ‡ | 15 fps | 60.14 | 28.80 | 22.40 | 32.00 |
| Qwen2.5-VL-7B ‡ | 0.5 fps | 65.99 | 33.20 | 30.12 | 34.00 |
| + OASIS | - | 70.59 | 38.80 | 36.00 | 46.00 |
| Qwen3-VL-8B ‡ | 0.5 fps | 72.83 | 35.63 | 35.74 | 43.90 |
| + OASIS | - | 78.22 | 42.74 | 49.60 | 48.40 |

The following are the results from [Table 3] of the original paper:

| Model | frames | Perception Avg | Backward Avg |
| :--- | :--- | :--- | :--- |
| GLM-4.6V‡ | 0.5 fps | 54.96 | 51.35 |
| + OASIS | - | 68.39 | 55.27 |

The following are the results from [Table 4] of the original paper:

| Medium Buffer | Event Forest | Short Window | Perception Avg | Backward Avg |
| :--- | :--- | :--- | :--- | :--- |
| ✓ | ✕ | ✕ | 74.31 | 54.00 |
| ✕ | ✕ | ✓ | 77.66 | 51.93 |
| ✕ | ✓ | ✓ | 76.52 | 48.65 |
| ✓ | ✕ | ✓ | 77.18 | 54.15 |
| ✓ | ✓ | ✕ | 70.37 | 56.89 |
| ✓ | ✓ | ✓ | 78.14 | 57.21 |

The following are the results from [Table 5] of the original paper:

| Method | Perception Avg | Backward Avg |
| :--- | :--- | :--- |
| Flatten Memory | 76.70 | 55.78 |
| w/o RAG | 76.19 | 55.22 |
| Naïve RAG | 78.01 | 56.13 |
| OASIS | 78.14 | 57.21 |

The following are the results from [Table 9] of the original paper:

| Model | frames | OS | LM | SM | CI | KG | SF | Avg |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GPT-4o | 50 | 60.5 | 61.2 | 64.4 | 72.3 | 93.9 | 74.7 | 71.0 |
| LLaMA-VID | 180 | 33.9 | 38.2 | 44.1 | 58.4 | 76.9 | 57.1 | 51.2 |
| LLaVA-Hound | 8 | 37.6 | 43.2 | 53.4 | 55.7 | 76.3 | 62.0 | 54.7 |
| LongVA | 8 | 41.1 | 47.4 | 57.6 | 59.8 | 80.7 | 66.1 | 52.4 |
| MiniCMP-v2.6 | 8 | 37.6 | 51.9 | 43.7 | 65.7 | 66.2 | 64.2 | 56.6 |
| VILA-1.5 | 8 | 36.1 | 44.4 | 50.8 | 68.3 | 78.6 | 65.5 | 57.1 |
| InternVL-V2 | 8 | 38.5 | 46.6 | 50.9 | 67.6 | 81.0 | 62.2 | 57.6 |
| InternLM-XCP2.5 | 8 | 38.8 | 43.3 | 50.8 | 65.6 | 88.4 | 60.5 | 57.7 |
| MovieChat | 32 | 18.6 | 20.4 | 26.5 | 42.3 | 67.2 | 35.8 | 35.3 |
| FreeVA | 4 | 35.6 | 37.5 | 43.7 | 58.8 | 84.0 | 53.7 | 56.3 |
| Video-online | 5 fps | 41.4 | 48.8 | 52.9 | 62.7 | 69.2 | 64.1 | 56.4 |
| Flash-VStream | 1 fps | 37.1 | 44.5 | 48.6 | 58.1 | 66.4 | 59.2 | 52.1 |
| StreamChat ‡ | 15 fps | 40.7 | 43.6 | 47.1 | 63.0 | 89.1 | 73.8 | 59.5 |
| Qwen2.5-VL-7B ‡ | 0.5 fps | 36.1 | 41.3 | 41.0 | 50.5 | 76.5 | 62.3 | 51.1 |
| + OASIS | - | 35.9 | 39.4 | 44.1 | 54.5 | 76.9 | 64.9 | 52.4 |
| Qwen3-VL-8B ‡ | 0.5 fps | 33.8 | 50.5 | 47.8 | 69.4 | 73.5 | 62.6 | 56.0 |
| + OASIS | - | 47.0 | 53.6 | 54.3 | 71.7 | 86.1 | 67.6 | 62.1 |

## 6.3. Ablation Studies / Parameter Analysis
Ablations confirm the necessity of each architectural choice. Using only the Short Window yields high Perception (77.66) but poor Backward recall (51.93), proving long-term structures are essential for memory. Removing the Event Forest degrades Backward accuracy significantly. Replacing OASIS's plan-driven retrieval with Naïve RAG drops Backward accuracy by $1.08\%$, validating that generating semantic hypotheses outperforms direct keyword matching. Furthermore, flattening the Event Forest (allowing unbounded root growth) reduces both metrics, confirming that hierarchical pruning and bounded synthesis are critical for efficient attention management. Hyperparameter sensitivity tests show robustness for $\lambda$ (merge penalty) and identify optimal settings at $k_f=2$ (nodes to retrieve) and $k_q=3$ (historical QA pairs to retrieve).

## 6.4. Efficiency and Latency Analysis
Token efficiency is dramatically improved. A full-context baseline scales linearly with duration, reaching ~29k tokens per query. OASIS stabilizes token consumption at ~10k regardless of video length. In terms of latency, OASIS achieves a Request Processing Delay (RPD) of just 0.19s. End-to-end per-query latency increases modestly from 4.14s to 6.52s due to the two-pass reasoning, but memory maintenance operations (node generation: 7.73s, root merging: 6.52s) run asynchronously during streaming, ensuring the system never bottlenecks real-time interaction. GPU memory footprint is reduced from 76.59 GB (baseline) to 28.48 GB (full OASIS), enabling deployment on consumer-grade hardware.

![Figure 4. Comparison of Average Token Consumption per query between OASIS and the baseline. The Qwen3-VL-8B uniformly samples video at 0.5 fps.](images/5.jpg)
*该图像是图4，展示了OASIS与基线模型（Qwen3-VL-8B）在三个流媒体基准测试中的平均Token消耗对比。柱状图显示，在StreamingBench、OVO-Bench和StreamBench上，OASIS（粉色）的Token数量均显著低于基线（蓝色），表明其在保持推理能力的同时有效降低了计算成本。*

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
OASIS successfully reframes streaming video reasoning as a problem of temporal routing and selective refinement. By architecting a bounded, hierarchical Event Forest and enforcing a strict coarse-to-fine retrieval policy, the framework overcomes the twin failures of attention collapse and semantic misalignment prevalent in existing MLLMs. The method delivers state-of-the-art accuracy across multiple benchmarks, significantly lowers computational overhead, and functions as a highly effective, training-free plugin for modern multimodal backbones.

## 7.2. Limitations & Future Work
The authors acknowledge that the current training-free, zero-shot prompting paradigm struggles with highly complex multi-hop retrieval and fine-grained visual grounding tasks. Future work aims to curate specialized instruction-tuning datasets to supervise the planning and search strategies, transitioning from zero-shot prompting to learned agentic behaviors for more robust temporal navigation.

## 7.3. Personal Insights & Critique
**Inspirations & Transferability:** The conceptual shift from "how much to remember" to "where to look" is profoundly impactful. This paradigm could easily transfer to other long-context domains like legal document analysis, financial report auditing, or codebase debugging, where irrelevant context frequently obscures critical logic. The greedy pruning strategy for hierarchical trees is a clever algorithmic solution to the redundancy problem in vector databases.
**Potential Issues:** While OASIS greatly mitigates attention collapse, relying on LLM-generated summaries ($s_j$) inherently introduces a risk of cumulative abstraction error. Over many merge cycles, minute visual distinctions might be linguistically flattened. Additionally, the asynchronous nature of node merging requires careful system engineering; if the video arrives faster than the LLM can summarize and merge, the queue could theoretically stall, though the paper's design mitigates this by separating memory maintenance from query execution. Overall, OASIS represents a highly mature, production-ready advancement in streaming multimodal intelligence.