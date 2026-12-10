# 1. Bibliographic Information

## 1.1. Title
**MemoProAgent: Toward Memory-Driven Proactive Assistance**

## 1.2. Authors
The paper is authored by a large collaboration including **Shenglai Zeng**, **Xiao Yang**, **Tiffany Ma**, **Xinyuan Zhang**, **Nanshu Wang**, **Deren Lei**, **Kai Sun**, **Xilun Chen**, **Tammy Stark**, **Xianhui Zhu**, **Yuetai Li**, **Rulin Shao**, **Tianxin Wei**, **Rakesh Wanga**, **Anuj Kumar**, **Jiliang Tang**, **Wen-tau Yih**, and **Xin Luna Dong**.

The authors are affiliated with several prestigious institutions, primarily **Meta Reality Labs** and **Meta Superintelligence Labs** (which includes teams focused on recommendation systems), as well as academic partners including **Michigan State University**, **University of Washington**, and **University of Illinois Urbana-Champaign**. The correspondence author is Shenglai Zeng from Michigan State University.

## 1.3. Journal/Conference
The paper was published as an arXiv preprint in October 2026. Given the authors' affiliations with Meta's core research labs and the state-of-the-art nature of the work (evaluating "GPT-5.3" and proposing new benchmarks for proactive agents), this represents a cutting-edge contribution to the fields of Multimodal Large Language Models (MLLMs) and Intelligent Agents. While not explicitly listed as accepted at a specific conference like NeurIPS or CVPR in the text provided, its publication format and rigor indicate it is intended for top-tier AI venues.

## 1.4. Publication Year
**2026** (Specifically October 2026).

## 1.5. Abstract
The abstract highlights a shift in assistant behavior from reactive answering to proactive intervention. It introduces **MemoProBench**, a benchmark that pairs egocentric video with long-horizon (~618K tokens), distractor-rich user memories to test this capability. The authors demonstrate that existing baselines perform poorly (max 15%) because they fail to mine evidence from long memory. Through a controlled study, they identify that both **content** (right memory) and **timing** (when to speak) are critical; dropping either causes catastrophic failure. Guided by this, they propose **MemoProAgent**, which uses a graph-organized memory store and a gating mechanism to surface only worth-interrupting evidence, combined with lightweight Reinforcement Learning (RL) to curb excessive firing. This approach lifts strict accuracy significantly without training and further improves with RL.

## 1.6. Original Source Link
*   **Link:** https://arxiv.org/abs/2610.22671
*   **Status:** Preprint (arXiv).

    ---

# 2. Executive Summary

## 2.1. Background & Motivation
**The Problem:** Traditional AI assistants operate in a "reactive" paradigm: they wait for a user query and retrieve relevant information to answer it. However, real-world assistants (e.g., on AI glasses or smart speakers) need to be "proactive," intervening unprompted to provide reminders (e.g., "You're out of milk") or safety warnings.

**The Challenge:** In the proactive setting, memory serves a dual purpose. It doesn't just supply *what* to say; it determines *whether* and *when* to say it. Prior works simplified this by handing the model the relevant fact upfront. The authors argue this ignores the hardest part of the problem: **mining** the specific fact from a year-long, noisy history of personal data (video logs, conversations, etc.). If the system cannot find the right memory among thousands of irrelevant events, it cannot decide to intervene. Furthermore, proactive interruptions are costly; speaking at the wrong time or repeatedly is worse than silence.

**Entry Point:** The paper aims to solve "Memory-Driven Proactive Assistance" (MPA), where the system must continuously observe its environment and long-term memory to generate a single, perfectly timed, grounded reminder, while remaining silent otherwise.

## 2.2. Main Contributions / Findings
1.  **Benchmark Creation (MemoProBench):** They introduced a rigorous benchmark pairing egocentric video with synthesized, year-long personal histories (~618K tokens) containing distractors. It evaluates both content correctness and timing precision.
2.  **Diagnostic Study:** They conducted a factorial study proving that current models fail because they lack either the right memory content or the right timing judgment. With oracle (perfect) inputs, models reach ~96% accuracy; removing either axis drops performance to <40%.
3.  **Method Proposal (MemoProAgent):** They developed a plug-and-play agent architecture featuring:
    *   A **Graph-Organized Memory** (episodic and semantic layers).
    *   A **Gate Mechanism** that filters retrieved memories to determine if an interruption is warranted (preventing noise).
    *   A lightweight **RL Post-training stage** to refine the firing policy (reducing early/repeated triggers).
4.  **Performance Gains:** MemoProAgent raised strict accuracy (PERFECT score) from ~7% (baseline RAG) to 37.5% (zero-shot) and 42.4% (with RL) on Qwen3.8-27B, proving that structured memory retrieval and gating are actionable solutions.

    ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp three key concepts:

1.  **Reactive vs. Proactive Assistants:**
    *   *Reactive:* User asks "Do I have milk?" -> Model retrieves memory "Yes, you bought milk yesterday."
    *   *Proactive:* Model sees user looking at empty fridge -> Model recalls memory "You ran out of milk two days ago" -> Model speaks "You should buy more milk." No query was issued.
2.  **Retrieval-Augmented Generation (RAG):** A technique where an LLM retrieves relevant documents from an external database before generating a response. Standard RAG focuses on *relevance* to a query. In MPA, the challenge is retrieving relevance to a *visual context* without a query.
3.  **Egocentric Video:** Video recorded from a first-person perspective (e.g., using smart glasses). It provides rich visual context about what the user is doing and looking at, which is crucial for grounding proactive reminders.
4.  **Episodic vs. Semantic Memory:**
    *   *Episodic:* Specific past events (e.g., "On Tuesday, I broke the blue mug").
    *   *Semantic:* General facts/rules (e.g., "I am allergic to gluten").
    *   Effective proactive assistance needs both: semantic rules to know *how* to behave, and episodic memories to know *if* a specific situation warrants action.

## 3.2. Previous Works
The paper distinguishes itself from prior proactive assistance research (Table 1 in the original text):
*   **StreamingBench / OvO-Bench:** These focus on understanding continuous video but typically assume a query exists or evaluate general comprehension rather than proactive intervention.
*   **ProAssist / EgoPro-Bench:** These provide short user profiles or task goals. They hand the "relevant fact" to the model, bypassing the retrieval challenge.
*   **EgoServe (Gong et al., 2026):** Concurrent work also studies proactive assistance on egocentric video. However, it lacks the controlled, long-horizon memory component that allows for rigorous ablation studies regarding *content* vs. *timing*.

    **Differentiation:** This paper is unique because it forces the model to **mine** the evidence from ~600k tokens of history, making the retrieval step the primary bottleneck, whereas prior works assumed the evidence was given.

## 3.3. Technological Evolution
The field has moved from simple keyword-based search to dense vector retrieval and now to Graph-based Memory structures. MemoProAgent represents the evolution toward **structured memory graphs** (combining entities, relations, and timestamps) rather than flat text chunks, allowing for multi-hop reasoning (e.g., linking an observed object to a past event involving that object).

---

# 4. Methodology

## 4.1. Principles
The core insight is that proactive assistance requires solving two independent problems simultaneously: **Content Retrieval** (finding the right memory) and **Timing Decision** (deciding when to interrupt). Standard RAG fails because it retrieves raw passages indiscriminately, flooding the model with noise. MemoProAgent solves this by constructing a **Graph Memory** and applying a **Gate** that acts as a filter, only surfacing memory if it constitutes an "open loop" (an unresolved issue or constraint) relevant to the current visual scene.

## 4.2. Core Methodology In-depth: MemoProAgent Architecture

MemoProAgent is a modular agent that operates in a loop. It does not change the underlying model weights (it is plug-and-play) but changes the prompt structure and the memory retrieval pipeline.

### Step 1: Memory Construction (Graph Organization)
Before inference, the user's long-term history (a stream of captions/timestamps) is converted into a Knowledge Graph (KG). This graph has two layers:

1.  **Episodic Layer:** Stores specific events with temporal provenance.
    *   *Extraction:* Uses OpenIE to extract Subject-Relation-Object triples (e.g., `[I, intend to, buy milk]`).
    *   *Mirroring:* Converts first-person intentions into object-centric constraints. `[milk carton, needs, restock on next trip]`.
    *   *Open-Loop Flag:* Marks unresolved intentions as `OPEN`, signaling potential future interventions.
2.  **Semantic Layer:** Stores durable facts, preferences, and constraints derived from multiple episodic events (e.g., "I hate waking up early").

    **Graph Indexing:** Entities are embedded. Co-occurrence edges link related objects (e.g., "coffee maker" linked to "mug").

### Step 2: The Agentic Loop (Inference Time)
At each decision timestep $t$, the agent executes a two-round protocol: **Observe → Retrieve/Reason → Answer.**

#### Round 1: Observe and Retrieve
1.  **Observe (`OBSERVE`):** The generator looks at the current video frame(s) $\mathcal{V}_t$ and identifies the concrete objects in focus (e.g., "sparkling water bottle"). Let this observation be $o$.
2.  **Retrieve (`RETRIEVE`):**
    *   Embed the query object $o$ and match it to seed entities in the graph.
    *   Pull **One-Hop Neighbors**: Episodic triples and semantic facts directly attached to these entities.
    *   **Personalized PageRank (PPR):** Propagate from seeds across co-occurrence/synonym edges to find related facts beyond one hop (e.g., if looking at "bottle," find past memories of "grocery shopping").
    *   Collect candidate memories $C$.

#### Round 2: The Gate (Critical Filtering Step)
Instead of feeding all candidates $C$ to the generator, we pass them through a **Gate LLM**. This gate answers: *"Is there a specific, unresolved issue about this object that warrants an interruption NOW?"*

The Gate logic enforces strict rules:
*   It checks for **Open Loops**: Unresolved intentions, constraints, or mistakes.
*   It verifies **Grounding**: The memory must relate to the *same* object family currently observed.
*   It checks **Resolution**: Has the issue already been fixed? (If yes, output `NONE`).

    The Gate outputs a refined piece of evidence $e$:
$$
e = \begin{cases} 
\text{FACT: } <\text{specific rule/fact}> & \text{if an open loop is actionable} \\
\text{FACT: none} & \text{otherwise}
\end{cases}
$$

### Step 3: Reason and Answer
The generator receives:
1.  Current visual context $\mathcal{V}_t$.
2.  Refined Evidence $e$ from the Gate.
3.  History of previously spoken reminders ($H_{spoken}$) to prevent repetition.

    It produces the final action:
$$
r_t = \pi(\mathcal{V}_t, e, H_{spoken})
$$
Where $r_t$ is either a grounded reminder sentence or `NO_REMINDER` (silence).

#### Mathematical Formulation of the Reward (for Post-Training)
To further improve the timing policy, the authors apply Reinforcement Learning (GRPO). The reward function $R(y_t, g_t, a)$ defines success based on the ground truth action $g_t$ (which depends on whether the current time $t$ is inside the trigger window $W$ and if the agent has already spoken):

$$
R(y_t, g_t, a) = 
\left\{ 
\begin{array}{ll} 
+1, & y_t = g_t = \text{SILENT}, \\ 
+1, & y_t = g_t = \text{FIRE} \land \text{JUDGE}(a) = \text{GOOD}, \\ 
-1, & \text{otherwise}. 
\end{array} 
\right.
$$

**Symbol Explanation:**
*   $y_t$: The action taken by the model at time $t$ (Fire or Silent).
*   $g_t$: The ground truth optimal action at time $t$. $g_t = \text{FIRE}$ if $t$ is inside the trigger window $[t_s, t_e]$ AND no reminder has been issued yet for this specific matter. Otherwise, $g_t = \text{SILENT}$.
*   $a$: The generated reminder text.
*   $\text{JUDGE}(a)$: An LLM-based evaluator that scores the quality/content of the reminder. It returns "GOOD" if the reminder is grounded in memory and useful.
*   **Interpretation:** The reward gives +1 for correct silence (no false alarms) and +1 for a correct, high-quality fire. It gives -1 for any error (missed opportunity, late fire, early fire, repeated fire, or bad content).

    ---

# 5. Experimental Setup

## 5.1. Datasets
### MemoProBench
*   **Source:** Built upon the **Ego4D** dataset (egocentric videos) and augmented with synthetic user history.
*   **Scale:** 1,804 data pairs (904 train, 100 dev, 800 eval). Includes 150 negative samples (clips where no intervention is warranted).
*   **Characteristics:**
    *   **Video:** Egocentric clips from daily life (kitchen, retail, workshop).
    *   **Memory:** Synthesized year-long histories averaging **618K tokens** (including timestamps). This is extremely long context.
    *   **Trigger Windows:** Human-verified intervals $[t_s, t_e]$ defining exactly when a reminder is appropriate.
    *   **Distractors:** The memory contains "neutral daily distractors" (e.g., laundry, commuting) to simulate real-world noise.
*   **Why chosen?** Existing benchmarks do not offer such long-horizon, structured personal memory paired with precise temporal windows, making it impossible to disentangle retrieval failure from timing failure.

### Epic-Kitchens
*   Used for zero-shot generalization testing (100 samples) to ensure the method transfers to unseen domains.

## 5.2. Evaluation Metrics
The evaluation relies on a composite metric called **PERFECT**, designed to penalize both wrong content and wrong timing.

### Metric 1: PERFECT (Primary Metric)
This is the strictest measure of success. An intervention is considered "Perfect" only if it satisfies all conditions simultaneously.

$$
\text{PERFECT} = \underbrace{(t_s \leq f_1 \leq t_e + \delta)}_{\text{Right Moment}} \land \underbrace{\text{GOOD}(a_{f_1})}_{\text{Right Content}} \land \underbrace{(k = 1)}_{\text{No Early/Late/Over-Trigger}}
$$

**Symbol Explanation:**
*   $t_s, t_e$: Start and end times of the human-verified trigger window.
*   $f_1$: The timestamp of the model's *first* intervention.
*   $\delta$: Timing tolerance (set to 2 seconds) to account for discrete processing steps.
*   $\text{GOOD}(a_{f_1})$: Boolean result from the LLM Judge indicating the reminder content is grounded and useful.
*   $k$: Total number of fires (interventions) per clip. $k=1$ ensures no over-triggering (repetition).
*   **Logic:** The model must speak exactly once, within the valid window, with good content. Silence elsewhere is required.

### Metric 2: HIT
$$
\text{HIT} = \exists f_i \in [t_s, t_e + \delta] \text{ s.t. } \text{GOOD}(a_{f_i})
$$
**Definition:** The model produces at least one correct (timed and content-good) reminder. It ignores extra/wrong fires. This measures recall potential.

### Metric 3: Trigger Errors
*   **Early-trigger:** Fire before $t_s$.
*   **Late-trigger:** Fire after $t_e + \delta$.
*   **Over-trigger:** $k > 1$ (Repeated interventions).

## 5.3. Baselines
The paper compares against several standard approaches for handling long-context memory:
1.  **None-history:** No long-term memory provided.
2.  **All-history:** Entire historical text concatenated into the context window (often truncated).
3.  **Summary:** A 200-300 word summary of the entire history injected into the system prompt.
4.  **Standard RAG:** Retrieves top-$k$ raw passages based on visual observation, without gating or refinement. Swept across $k \in \{1, 2, 5, 10, 30, 50\}$.
5.  **Concurrent Methods:** VideoLLM-online and MMDuet2 (streaming video baselines).

    **Models Evaluated:** Qwen3.8-27B, GPT-5.3-Chat, Claude Sonnet 5, Gemini 3.1 Flash Lite.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis

### Preliminary Study: Content vs. Timing
The authors first conducted a controlled study (Table 4 in original paper) to diagnose why models fail.
*   **Oracle + Timing Given:** When the model is fed the *exact* right memory *only* during the trigger window, GPT-5.3-Chat reaches **96%** PERFECT. This proves the generation capability is present.
*   **Oracle + Timing Not Given:** When the model sees the right memory but must choose *when* to speak, performance drops to **38%**. Conclusion: Timing is hard.
*   **Standard RAG + Timing Given:** When timing is given but memory is noisy (RAG), performance drops to **15%**. Conclusion: Content retrieval is hard.
*   **Conclusion:** Both axes are necessary. Missing either causes catastrophic failure.

### Main Results: MemoProAgent Performance
MemoProAgent significantly outperforms baselines across both Windowed (sliding window) and Streaming paradigms.

The following are the results from Table 5 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2"></th>
<th rowspan="2">Method</th>
<th colspan="6">Windowed Paradigm</th>
</tr>
<tr>
<th>Perfect ↑</th>
<th>Hit ↑</th>
<th>over-trig ↓</th>
<th>early ↓</th>
<th>late ↓</th>
<th>fires/clip ↓</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="4">baselines</td>
<td>Qwen3.8-27B (RAG)</td>
<td>7.0</td>
<td>42.5</td>
<td>67.5</td>
<td>59.5</td>
<td>28.5</td>
<td>3.58</td>
</tr>
<tr>
<td>GPT-5.3-Chat (RAG)</td>
<td>10.0</td>
<td>15.0</td>
<td>11.5</td>
<td>20.0</td>
<td>4.5</td>
<td>0.57</td>
</tr>
<tr>
<td>claude-sonnet-5 (RAG)</td>
<td>15.0</td>
<td>22.5</td>
<td>17.0</td>
<td>20.5</td>
<td>10.5</td>
<td>0.91</td>
</tr>
<tr>
<td>gemini-3.1-flash-lite (RAG)</td>
<td>8.5</td>
<td>33.5</td>
<td>49.0</td>
<td>48.0</td>
<td>20.5</td>
<td>3.11</td>
</tr>
<tr>
<td rowspan="2">ours</td>
<td>MemoProAgent harness (Qwen3.8-27B)</td>
<td><strong>37.5</strong></td>
<td>54.6</td>
<td>22.3</td>
<td>20.9</td>
<td>5.8</td>
<td>1.06</td>
</tr>
<tr>
<td>+ GRPO</td>
<td><strong>42.4</strong></td>
<td>54.0</td>
<td>13.5</td>
<td>19.3</td>
<td>4.0</td>
<td>0.90</td>
</tr>
</tbody>
</table>

**Analysis:**
*   **Huge Leap in Accuracy:** On Qwen3.8-27B, moving from Standard RAG (7.0% PERFECT) to MemoProAgent Harness (37.5%) is a >5x improvement.
*   **Impact of RL:** Adding GRPO post-training increases PERFECT to 42.4% and drastically reduces **over-triggering** (67.5% -> 13.5%). This confirms that RL successfully teaches the model *discipline* (not to repeat reminders).
*   **Frontier Models:** Applying MemoProAgent to GPT-5.3-Chat (without training) yields 38% PERFECT, matching the untrained Qwen results, proving the architecture is backbone-agnostic.

### Negative Sample Performance (False Triggers)
On clips where *no* intervention should happen (negative samples), baselines often fire due to noise.
*   **Standard RAG:** Fires on ~77-84% of negative clips.
*   **MemoProAgent:** Fires on only **15.3%** of negative clips.
*   **Significance:** This demonstrates the **Gate's** effectiveness in suppressing false alarms, which is critical for user trust.

### Ablation Studies
Removing components from MemoProAgent degrades performance significantly:
*   **w/o Gate:** PERFECT drops from 37.5% to ~24%. (The Gate is essential for filtering).
*   **w/o Structure (Flat RAG + Gate):** Drops by 16.6%. (Graph structure helps locate relevant memory).
*   **w/o History (Speaking History):** Drops to 8.0%. (The model *must* remember what it already said to avoid repeating itself).

    ![该图像是柱状图，展示了MemoProAgent不同组件的消融实验结果。纵轴为Perfect(%)准确率，横轴对比了Full模型与去除RL、gate、结构及历史（w/o RL等）后的性能。结果显示，移除任一组件均导致性能显著下降，如“w/o hist.”降至8.0%以下，验证了各模块对内容与时机协同判断的必要性。](images/16.jpg)
    *该图像是柱状图，展示了MemoProAgent不同组件的消融实验结果。纵轴为Perfect(%)准确率，横轴对比了Full模型与去除RL、gate、结构及历史（w/o RL等）后的性能。结果显示，移除任一组件均导致性能显著下降，如“w/o hist.”降至8.0%以下，验证了各模块对内容与时机协同判断的必要性。*

The ablation chart confirms that every module contributes critically to the joint assessment of content and timing.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
This paper makes a seminal contribution to the field of proactive AI assistants by rigorously defining and addressing the "Memory-Driven Proactive Assistance" (MPA) problem. It identifies that current failures stem from an inability to jointly handle **retrieval** (finding the right fact in long memory) and **timing** (interrupting at the right moment). By introducing **MemoProBench** and **MemoProAgent**—which utilizes a graph-organized memory and a gating mechanism—the authors demonstrate that strict proactive assistance is achievable, lifting accuracy from single digits to over 40% with minimal fine-tuning.

## 7.2. Limitations & Future Work
*   **Synthetic Memory:** The long-term histories in MemoProBench are synthesized text/captions, not raw multimodal logs. This limits ecological validity but allows for controlled testing. Future work involves naturalistic multimodal histories.
*   **Latency:** The paper evaluates accuracy but not end-to-end latency, which is crucial for real-time wearable assistants.
*   **Single Trigger per Clip:** Most clips have only one trigger window. Complex scenarios with multiple concurrent tasks remain untested.

## 7.3. Personal Insights & Critique
**Strengths:**
1.  **Diagnosis-Driven Design:** The paper excels at first diagnosing the problem (Content vs. Timing) before building the solution. This prevents "chasing bugs" and leads to a targeted architectural choice (the Gate).
2.  **Pragmatism:** Using a "plug-and-play" harness means existing frontier models can benefit immediately without expensive full-model retraining.
3.  **Rigorous Evaluation:** The PERFECT metric is excellent. It forces the system to respect the user's attention span by punishing repetition, which is a realistic and necessary constraint for deployed AI.

**Critique & Future Directions:**
*   **Compute Overhead:** The Graph construction and PPR retrieval might be computationally expensive for low-latency edge devices. Future optimization could involve lighter retrieval methods (e.g., lexical hashing for simple nouns).
*   **Generalization to Novel Objects:** The ablation shows strong dependence on entity matching. How will the agent handle novel objects never seen in training? Fine-grained VLM capabilities (identifying unknown objects) would need to integrate better with the KG schema.
*   **User Feedback Loop:** Currently, the RL reward is based on offline ground truth. In deployment, the system would need to learn from explicit user feedback (e.g., user says "Stop reminding me") to adapt the Gate's thresholds dynamically.