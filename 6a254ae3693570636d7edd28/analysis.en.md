# 1. Bibliographic Information

## 1.1. Title
The paper is titled **"Darwinian Memory: A Training-Free Self-Regulating Memory System for GUI Agent Evolution"**. The title reflects the core idea: a memory system inspired by Darwinian evolution (survival of the fittest) that self-regulates without requiring additional training, enabling agents to evolve their behavior for graphical user interface (GUI) tasks.

## 1.2. Authors
The authors are: Hongze Mi (Didichuxing Co. Ltd), Yibo Feng (Didichuxing Co. Ltd & The Chinese University of Hong Kong, Shenzhen), WenJie Lu (Didichuxing Co. Ltd), Song Cao (Tianjin University), Jinyuan Li (Tianjin University), Yanming Li (Didichuxing Co. Ltd & Sun Yat-sen University), Xuelin Zhang (Didichuxing Co. Ltd), Haotian Luo (Sun Yat-sen University), Songyang Peng (Fudan University), He Cui (Didichuxing Co. Ltd), Tengfei Tian (Didichuxing Co. Ltd), Jun Fang (Didichuxing Co. Ltd), Hua Chai (Didichuxing Co. Ltd), Naiqiang Tan (Didichuxing Co. Ltd) – corresponding author.

The team includes researchers from a major ride-hailing company (Didichuxing) and several top Chinese universities, indicating a mix of industrial and academic expertise in AI agents, multimodal models, and GUI automation.

## 1.3. Journal/Conference
The paper is a preprint posted on arXiv (arXiv:2601.22528) on January 30, 2026. It has not yet been published at a formal conference or journal. arXiv is a widely used preprint repository for computer science, physics, and related fields; papers on arXiv are often later accepted at top conferences like NeurIPS, ICML, or ACL.

## 1.4. Publication Year
2026 (preprint).

## 1.5. Abstract
The paper addresses the challenge of long-horizon, cross-application GUI automation using Multimodal Large Language Model (MLLM) agents. Existing memory systems suffer from two bottlenecks: (1) rigidity of monolithic paradigms that store complete trajectories as static sequences, making them brittle in dynamic environments, and (2) stagnation from static storage where outdated or suboptimal experiences accumulate as toxic priors. To overcome these, the authors propose the **Darwinian Memory System (DMS)**, which treats memory as a dynamic ecosystem governed by “survival of the fittest”. DMS decomposes complex trajectories into independent, reusable units and implements Utility-driven Natural Selection that tracks survival value, prunes suboptimal paths, and inhibits high-risk plans. Extensive experiments on a real-world multi-app benchmark (AndroidWorld) show that DMS boosts general-purpose MLLMs without training costs, achieving average gains of 18.0% in success rate and 33.9% in execution stability, while reducing task latency.

## 1.6. Original Source Link
The official arXiv page is: [https://arxiv.org/abs/2601.22528](https://arxiv.org/abs/2601.22528). The PDF is available at [https://arxiv.org/pdf/2601.22528v1](https://arxiv.org/pdf/2601.22528v1). This is a preprint; not yet peer-reviewed.

# 2. Executive Summary

## 2.1. Background & Motivation

The core problem: Multimodal Large Language Model (MLLM) agents can automate GUI interactions by perceiving screens and taking actions, but they are limited by context window sizes. When tasks become long (many steps) or span multiple apps, the agent suffers from “context amnesia” (forgetting earlier steps) and “hallucinations” (confabulating incorrect actions). Memory systems that store and retrieve past trajectories can help, but existing approaches have two critical flaws:

1. **Rigidity of monolithic paradigms**: They store entire workflow trajectories as indivisible wholes. When the GUI environment changes (e.g., layout updates, different app version), the entire stored sequence becomes invalid because it is too inflexible to adapt.
2. **Stagnation in static storage**: Memories accumulate without any verification of temporal validity. Suboptimal or outdated trajectories persist and pollute the agent’s reasoning, causing it to repeat inefficient or failed behaviours (context pollution).

   These problems are particularly severe in GUI domains where environments are non-stationary (apps update, UI states vary). The paper argues that current memory systems lack an evolutionary mechanism to prune obsolete strategies and adapt to layout shifts.

The entry point: The authors draw inspiration from biological natural selection—populations evolve by retaining advantageous traits, exploring new paths through mutation, and eliminating unfit individuals. They propose to treat agent memory as a dynamic ecosystem where memories compete for survival based on utility, recency, and reliability.

## 2.2. Main Contributions / Findings

Primary contributions:

* **Structural memory paradigm**: Deconstruct monolithic workflows into reusable action subsequences (sub-tasks) that decouple high-level intent from low-level state. This enables flexible composition and provides the substrate for evolution.
* **Darwinian Memory System (DMS)**: A self-evolving ecosystem that autonomously prunes toxic priors (outdated or failed memories) and adapts to environmental shifts. It incorporates:
  - **Utility-driven Natural Selection** (survival value based on usage, recency, reliability)
  - **Probabilistic mutation** ( $\epsilon$-greedy exploration) to escape local optima
  - **Bayesian risk assessment** to suppress high-risk plans and generate evolutionary pressure.
* **Extensive empirical validation**: On the AndroidWorld benchmark (live Android emulator with 116 tasks across 20 apps), DMS combined with a simple Planner-Actor baseline (PA-Lite) significantly boosts performance of general-purpose MLLMs (Qwen2.5-VL-72B, GLM-4.5V, Seed1.6-VL, Qwen3-VL-30B) without training or architectural modifications. Key results:
  - Success rate increases by up to 25.4% (Qwen2.5-VL-72B) compared to the memory-free baseline, reaching 66.4% – surpassing many specialized fine-tuned models.
  - Execution stability (Success Retention Rate) improves dramatically, e.g., from 36.5% to 84.7% for Qwen3-VL-30B.
  - Task latency reduces over repeated runs as the agent reuses stored efficient trajectories.
  - The memory footprint stays bounded due to self-regulation, despite continual operation.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

To understand this paper, one needs familiarity with several concepts from AI and GUI agents.

**Multimodal Large Language Model (MLLM)**: An extension of large language models (LLMs) that can process not just text but also images (and sometimes audio/video). Examples include GPT-4V, Gemini, Qwen2.5-VL. In GUI agents, the MLLM receives a screenshot image and a text instruction, and outputs actions like taps or swipes.

**GUI Agent**: An AI program that interacts with a graphical user interface (e.g., mobile phone screen, desktop) by perceiving the current screen (via screenshot or accessibility tree) and taking actions (tap, swipe, type text) to accomplish a user goal (e.g., "send an email to John").

**Context Window**: The maximum number of tokens (words/image patches) an LLM can process in a single forward pass. For long-horizon tasks, the history of observations and actions quickly exceeds the context limit, forcing the agent to forget or truncate earlier steps, causing context amnesia.

**Memory System for Agents**: A mechanism that stores past experiences (trajectories) and retrieves relevant ones when needed, effectively extending the context beyond the window. Common approaches include Retrieval-Augmented Generation (RAG) (retrieve similar past trajectories and inject them into prompt) and summarization-based memory.

**Retrieval-Augmented Generation (RAG)**: A technique where, given a query, a retrieval system finds relevant documents from a database and appends them to the LLM's prompt. For GUI agents, the “documents” are past successful action sequences.

**Planner-Actor Framework**: A hierarchical decomposition where a high-level Planner breaks a complex goal into sub-tasks, and a low-level Actor executes each sub-task step-by-step. The Planner re-plans when the environment changes or sub-tasks fail.

**Bayesian Inference**: A statistical method that updates the probability of a hypothesis as more evidence becomes available. Here, it is used to estimate the failure probability of a plan.

**Beta-Binomial Conjugate Model**: A Bayesian model where the prior distribution of a success probability is a Beta distribution, and after observing successes/failures, the posterior is also a Beta distribution. This allows efficient sequential updates.

**Elbow Method**: A heuristic to determine the optimal number of clusters in clustering algorithms. Here, it is used to find the cutoff point on the survival value curve where diminishing returns become significant, so as to prune low-value memories.

## 3.2. Previous Works

The paper discusses related work in two areas:

**GUI Agents**: Early works used supervised fine-tuning (SFT) or reinforcement learning (RL) with large datasets of GUI interactions (e.g., CogAgent, UI-TARS, UI-Venus). More recently, hierarchical frameworks (e.g., Agent-S2, UFO, Cradle) decompose tasks into sub-goals. However, these methods still lack a sustainable memory mechanism to manage long interaction histories. The paper emphasizes that without memory, the agent inevitably suffers from context amnesia.

**Memory and Experience Learning**: Inspired by generative agents (Park et al., 2023), RAG is commonly used. Methods like EchoTrail-GUI and MobileUse use autonomous exploration to filter data. Advanced frameworks like R2D2 (Huang et al., 2025b) and H2R (Ye et al., 2025) use dynamic replay and hindsight reflection to refine decision-making. The paper also mentions MemEvolve (Zhang et al., 2025b) that adapts the memory system via meta-evolution. However, these methods generally rely on monolithic storage and lack survival-based selection, leading to accumulation of toxic priors.

## 3.3. Technological Evolution

The timeline: Initially, LLM-based GUI agents relied on large context windows to “see” the whole history, but that is impractical for long tasks. Then RAG memory was introduced to store and retrieve entire trajectories. This improved performance but suffered from brittleness because whole sequences were reused rigidly. The next step was to decompose workflows into finer-grained units (sub-tasks) and use reflection to improve. DMS goes further by adding an evolutionary layer that actively adapts the memory content, not just storing but also selecting and mutating memories.

## 3.4. Differentiation Analysis

Compared to prior memory systems:

* **Monolithic vs. Composable**: Existing systems store whole trajectories (e.g., AndroidGen, EchoTrail-GUI). DMS breaks them into reusable sub-task units, allowing flexible recombination when UI states differ.
* **Static vs. Evolutionary**: Prior systems have no mechanism to remove obsolete or harmful memories (they accumulate forever). DMS tracks survival value and prunes low-value entries, and even mutates high-value ones to explore better alternatives.
* **Training-Free**: Many specialized GUI agents require fine-tuning or RL. DMS works with any MLLM without additional training, just by prompting and using the memory mechanism.
* **Risk-Aware**: DMS uses Bayesian estimation to actively suppress high-risk plans, creating evolutionary pressure that drives the agent to find better solutions. This is absent in systems like MobileUse or EchoTrail-GUI.

# 4. Methodology

## 4.1. Principles

The core idea is to analogize agent memory to a biological ecosystem: each memory entry is like an organism that “lives” in the memory store. Its survival depends on how often it is reused (fitness), how recently it was last used (recency), and how reliable it is (low failure rate). The memory ecosystem evolves through natural selection: low-fitness memories are pruned, while high-fitness memories are retained. Additionally, mutation introduces variation: with a small probability, the agent ignores a retrieved memory and tries a new trajectory; if the new trajectory is more efficient, it replaces the old one. A feedback regulation mechanism (Bayesian risk score) further suppresses plans that have historically failed, forcing exploration.

The **Planner-Actor** framework is used as the backbone, where the Planner generates sub-tasks (plans) and the Actor executes them. Memory is integrated at the Actor level: before executing a sub-task, the system retrieves a stored trajectory that matches the precondition and goal. If retrieved, the Actor replays the stored actions deterministically; otherwise, it generates actions from scratch. Memory entries are created after successful Actor executions.

The theoretical basis: The system reaches a steady-state equilibrium where the ratio of bad to good memories is proportional to the ratio of the LLM's inherent failure probability to the verification detection accuracy (see Appendix C of the paper). The mutation probability $\epsilon$ acts as a catalyst for evolutionary speed.

## 4.2. Core Methodology In-depth (Layer by Layer)

We will go through the system workflow step by step, integrating formulas from the paper.

### 4.2.1. Problem Formulation

The GUI environment is modeled as a deterministic transition function $\mathcal{E}$. State $s_t \in \mathcal{E}$, action $a_t \in \mathcal{A}$. Transition: $s_{t+1} = \mathcal{E}(s_t, a_t)$.

The agent uses a canonical Planner-Actor policy $\pi$ consisting of:
- Planner $P$: given observation $o_t$ (derived from $s_t$) and system prompt $q$, produces a short sequence of sub-tasks:  
  $P(T, o_t, q) = \{p_1, p_2, \dots, p_k\}$, where $k \leq 5$.
- Actor $A$: for each sub-task $p_i$, generates atomic actions: `a_t = A(o_t, q, p_i)`.

  Execution loop: Planner generates sub-tasks → Actor executes sequentially → if all succeed, the overall task may be finished; if any fails, Planner replans.

This is the baseline (PA-Lite). DMS adds a memory bank on top.

### 4.2.2. Memory Construction

Instead of summarizing a long atomic trajectory (which is costly and prone to hallucination), DMS reuses the Planner's sub-tasks as natural summaries. Each sub-task $p_i$ is formatted as a pair:  
$p_i = \langle \text{Precondition}, \text{Goal} \rangle$  
where **Precondition** describes the required UI state before starting, and **Goal** describes the desired state transformation.

A memory entry $m$ is then a tuple:  
$m = (p, \tau, s_{meta})$  
where:
- $p$ is the semantic index (the sub-task pair).
- $\tau = \{(o_0, a_0), \dots, (o_T, a_T)\}$ is the dense execution trajectory (the sequence of observations and actions performed by the Actor to achieve the sub-task).
- $s_{meta}$ includes metadata like success status and description.

  Trajectories with $|\tau| = 1$ (single atomic action) are filtered out to retain only non-trivial patterns.

**Why this helps**: The sub-task itself is a natural ground-truth summary of the atomic actions that follow, eliminating the need for a separate summarization step (which could hallucinate). The “Precondition-Goal” format allows the memory to be matched even if the exact UI state differs slightly, as long as the precondition is similar.

### 4.2.3. Memory Utilization Mechanism

**Dual-Factor Retrieval**: Before executing a sub-task $\hat{p} = \langle \hat{p}_{pre}, \hat{p}_{goal} \rangle$, the system scores each stored memory $p = \langle p_{pre}, p_{goal} \rangle$ using:  
\$
\text{Score}(\hat{p}, p) = \text{sim}(\phi(\hat{p}_{\text{pre}}), \phi(p_{\text{pre}})) \cdot \text{sim}(\phi(\hat{p}_{\text{goal}}), \phi(p_{\text{goal}}))
\$  
where $\phi(\cdot)$ is an embedding function (e.g., a sentence encoder) and $\text{sim}(\cdot, \cdot)$ denotes cosine similarity. The multiplicative formulation ensures that both the starting context and the objective must match; a high score only if both conditions are satisfied. This reduces false positives compared to matching only the goal.

**Storage Architecture**: High-dimensional trajectories $\tau$ are stored on disk; their semantic summaries $p$ are encoded as dense index vectors in memory. On a retrieval hit, the Actor directly replays the stored $\tau$, bypassing MLLM generation. This saves tokens and reduces latency, while also providing deterministic execution (no variance).

**$\epsilon$-Mutation and Evolutionary Replacement**: To prevent getting stuck in local optima (always using the same memorized path), the agent occasionally ignores the retrieved memory and attempts a new execution with probability $\epsilon$. Formally:  
\$
\pi_{\text{exec}}(s_t) = \begin{cases} 
\text{Replay}(\tau_{\text{retrieved}}), & p = 1 - \epsilon \\
\text{Actor}(s_t, q) \ (\text{Mutation}), & p = \epsilon 
\end{cases}
\$  
If the mutated trajectory $\tau'$ is successful and more efficient (shorter length $|\tau'| < |\tau|$), it triggers an **evolutionary replacement**: the existing memory entry is overwritten with the new trajectory. This continuously drives the system toward more efficient strategies.

### 4.2.4. Self-Regulation Strategy

Unbounded memory growth leads to storage overhead and retrieval slowdown due to noise. DMS uses a **survival value** $S(m_i)$ to score each memory, and prunes low-scoring ones.

**Survival Value** $S(m_i)$ is a product of three factors:

1. **Marginal Utility with Cold-Start Protection**:  
   $U(n_i) = \ln(1 + n_i) + V_{\text{new}}$  
   where $n_i$ is the number of times the memory has been reused. The $\ln$ term captures diminishing marginal returns: the first few uses give a big boost, but after many uses additional gains are small. $V_{\text{new}}$ is a boost factor (e.g., 1.0) for recent memories to prevent premature pruning of new entries (cold-start protection).

2. **Adaptive Temporal Decay**:  
   $D(\Delta t, n_i) = \frac{1}{1 + e^{\beta(\Delta t - T_{\text{half}}(n_i))}}$  
   This is a Sigmoid-shaped decay that penalizes dormancy. $\Delta t$ is the logical time steps since last retrieval. The half-life $T_{\text{half}}(n_i)$ extends with usage:  
   $T_{\text{half}}(n_i) = T_{\text{base}} + \mu \cdot \ln(1 + n_i)$  
   $T_{\text{base}}$ is the base retention span (e.g., 30 steps), $\mu$ controls how much usage extends half-life. So a frequently reused memory decays more slowly than an infrequently used one.

3. **Reliability Penalty**:  
   $P(K_i) = \frac{1}{1 + \gamma K_i}$  
   where $K_i$ is the number of verification failures (detected by a post-execution verifier – see Appendix D). $\gamma$ is a penalty severity coefficient (e.g., 1.0). This rapidly decreases the score of error-prone trajectories.

The final survival value:  
\$
S = \underbrace{\left[\ln(1 + n_i) + V_{\text{new}}\right]}_{\text{Utility}} \cdot \underbrace{\left[\frac{1}{1 + e^{\beta(\Delta t - T_{\text{half}}(n_i))}}\right]}_{\text{Adaptive Decay}} \cdot \underbrace{\left[\frac{1}{1 + \gamma K_i}\right]}_{\text{Reliability}}
\$

**Adaptive Memory Regulation**: The system ranks memories by $S$ descending. To decide how many to keep, it uses the **Elbow Method** on the curve $f(k) = S(m_{(k)})$ (the $k$-th largest score). The optimal cutoff $k^*$ is the index that maximizes the discrete second-order gradient:  
$k^* = \operatorname*{arg\,max}_k \nabla^2 f(k)$  
Intuitively, this finds the point where the scores transition from a steep drop to a long tail (the “elbow”). Memories beyond $k^*$ are pruned.

Pruning is triggered when memory reaches a preset capacity $C_{min}$. However, if the elbow score $f(k^*)$ is still high (above the mean $\mu$), the system interprets the overflow as "valuable experience" and expands the capacity instead:  
$C_{\min} \leftarrow \min(C_{\min} + \Delta_{step}, C_{\max})$

### 4.2.5. Risk Assessment and Feedback Regulation

To prevent the agent from repeatedly attempting known failure plans, DMS builds a **Bayesian reputation model** for each sub-task plan $p_i$.

**Bayesian Reputation Modeling**: Let $\theta_i \in [0,1]$ be the failure tendency of plan $p_i$. Given $F_i$ failures and $S_i$ successes among stored memories that match that plan, the posterior distribution over $\theta_i$ is:  
$p(\theta_i | D_i) = \text{Beta}(\theta_i | F_i + \alpha, S_i + \beta)$  
using a Beta-Binomial conjugate prior with smoothing parameters $\alpha, \beta$ (global priors). The expected failure probability $\mu_i$ is derived by Bayesian smoothing:  
$\mu_i = \frac{F_i + M \cdot T_{\text{global}}}{F_i + S_i + M}$  
where $M = \alpha + \beta$ is the prior strength, and $T_{\text{global}} = \alpha / (\alpha + \beta)$ is the global failure rate.

**Uncertainty-Aware Risk Scoring**: To handle cold-start (few observations), the posterior standard deviation $\sigma_i$ is computed:  
`\sigma_i = \sqrt{ \frac{\mu_i (1 - \mu_i)}{F_i + S_i + M + 1} }`  
The final **Risk Score** $T_i$ is a Lower Confidence Bound (LCB):  
$T_i = \mu_i - \sigma_i$  
Using the lower bound means we consider the worst-case plausible failure rate, which is conservative and encourages exploration when uncertainty is high (because $\sigma_i$ is large, making $T_i$ low).

**Dynamic Thresholding**: The rejection threshold $\tau$ adapts to overall ecosystem health. If the global error rate $T_{\text{global}}$ is high, the threshold tightens:  
`\tau = \tau_{\text{base}} \cdot (1 - \lambda \cdot T_{\text{global}})`  
where $\lambda$ is penalty sensitivity. Plans with $T_i > \tau$ are suppressed (they are re-planned or not accepted), effectively pruning maladaptive mutations. This drives the agent to explore more viable strategies.

### 4.2.6. Verification Mechanism (Appendix D)

To detect failures in replayed memories, DMS includes a **Verifier Agent** that uses MLLM reasoning to check if the executed history actually achieved the sub-task goal. The verifier is non-parametric and uses the same MLLM with a specific prompt. It prioritizes the history of actions as primary evidence; the final screenshot is used as a secondary contradiction check. The verifier outputs `{"verified_success": true/false}`. A memory that fails verification increments its $K_i$ counter. After accumulating $K_{\text{limit}}$ failures (set to 3 in experiments), the memory is deleted. This $K$-Verification Policy reduces the effective false negative rate exponentially: $P_{\text{FN}}^{\text{effective}} \approx (P_{\text{FN}})^K$, making the system robust even with a moderately accurate verifier.

### 4.2.7. Algorithm Summary

The full DMS loop is formalized in Algorithm 1 in the paper (Appendix D). Key steps:
1. Planner generates sub-tasks $p_i$.
2. For each $p_i$, retrieve matching memory $m$.
3. If memory exists and risk score below threshold and random probability > $\epsilon$: replay stored trajectory.
4. Else: Actor generates new trajectory (mutation).
5. Execute trajectory; verify success/failure.
6. Update memory statistics (usage count, failure count, etc.).
7. At planned maintenance intervals, compute survival values, apply elbow pruning.
8. Update Bayesian risk scores for all memories.

   This completes the methodology description.

# 5. Experimental Setup

## 5.1. Datasets

The experiments use the **AndroidWorld** benchmark (Rawles et al., 2024), which is an online, dynamic benchmark running on a live Android emulator. It contains 116 distinct tasks spread across 20 real-world applications (e.g., Clock, Contacts, Files, Notes, Recipe, Calendar, etc.). Tasks are parameterized (e.g., different contact names, dates), yielding millions of unique variants. This tests a model's adaptability to diverse user instructions and dynamic UI states. Each task is evaluated over multiple runs to measure stability.

Example tasks (from paper case studies): "BrowserDraw" (draw a shape in browser), "ExpenseAddMultiple", "FilesDeleteFile", "MarkorCreateNote", "NotesRecipeCount", "OsmAndFavorite", "RecipeDeleteDup", "ClockStopWatch", "ContactsAddContact", "TasksDueOnDate", "SimpleCalendar", "SystemWifiTurnOff", "CalendarAddEvent", etc.

Difficulty levels: Easy, Medium, Hard (as reported in ablation Table 2).

## 5.2. Evaluation Metrics

The paper defines three main metrics:

1. **Success Rate (SR)** – the fundamental metric:
   - Conceptual Definition: The proportion of tasks that the agent completes successfully out of all tasks attempted in a given experimental round.
   - Formula:  
     $\mathrm{SR} = \frac{1}{M} \sum_{i=1}^{M} S_i$  
     where $M$ is the total number of tasks, $S_i \in \{0,1\}$ indicates success on task $i$.
   - Symbol Explanation: $M$ = number of tasks, $S_i$ = binary outcome.

2. **Success Retention Rate (SRR)** – measures stability:
   - Conceptual Definition: The probability that a successful outcome on one trial is followed by another success on the next trial. This quantifies the reproducibility of success given a previous success, i.e., how stable the agent's correct reasoning is.
   - Formula:  
     `\mathrm{SRR} = P(x_{t+1} = 1 \mid x_t = 1) = \frac{ \sum_{t=1}^{N-1} \mathbb{I}(x_t = 1 \ \wedge \ x_{t+1} = 1)}{\sum_{t=1}^{N-1} \mathbb{I}(x_t = 1)}`
   - Symbol Explanation: $x_t$ is the binary success indicator at trial $t$, $N$ is total number of consecutive trials, $\mathbb{I}(\cdot)$ is an indicator function (1 if condition true, else 0). SRR ranges [0,1]; higher values indicate that once the agent succeeds, it is likely to succeed again.

3. **Memory Reuse Rate (MRR)** – measures how much the agent relies on memory:
   - Conceptual Definition: Proportion of atomic actions that were executed via memory retrieval (i.e., replayed from stored trajectories) out of all executed actions.
   - Formula:  
     $\mathrm{MRR} = \frac{ \sum_{i=1}^{M} |A_i^{\text{mem}}| }{ \sum_{i=1}^{M} |A_i| }$
   - Symbol Explanation: $A_i$ is the set of all atomic actions for task $i$, $A_i^{\text{mem}} \subseteq A_i$ are actions from retrieved memory, $|\cdot|$ is the count of actions.

     Additionally, task latency (execution time in seconds) and memory storage size (MB) are monitored.

## 5.3. Baselines

The paper compares against a wide range of methods on AndroidWorld. They are categorized as:
- **Proprietary models**: GPT-4o, Gemini-1.5-Pro, Claude Computer-Use.
- **Fine-tuned or specialized GUI agents**: Aguvis (GPT-4o or Qwen2-VL-72B), UGround, Aria-UI, AndroidGen, EchoTrail-GUI, Agent-S2, V-Droid, Seed1.5-VL, UI-TARS, MobileUse, UI-Venus.
- **Memory-based methods**: EchoTrail-GUI, MobileUse, AndroidGen, Agent-S2 (which uses memory).
- **Open-source MLLM baselines**: Qwen2.5-VL-72B, Qwen3-VL-30B-A3B, GLM-4.5V, Seed1.6-VL used as backbones for PA-Lite (the memory-free baseline) and DMS-PA-Lite.

  The baselines are chosen to cover different architectural complexities (simple MLLM, specialized agents, closed-source) and memory paradigms. The paper compares against both best-performing specialized models and the same backbones without DMS to isolate the effect.

# 6. Results & Analysis

## 6.1. Core Results Analysis

The main results are presented in Table 1 (paper) and Figure 1. DMS-PA-Lite achieves a success rate of 66.4% with Qwen2.5-VL-72B, surpassing all prior methods, including UI-Venus (65.9%) and V-Droid (59.5%). This is significant because DMS-PA-Lite is a training-free, zero-shot approach using a simple Planner-Actor, while UI-Venus and V-Droid require fine-tuning or specialized modules.

The following are the results from **Table 1** of the original paper:

| Method | Univ. | Weights | Train. | Mem. | Model | SR↑ |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-4o | ✓ | ✗ | ✓ | ✗ | GPT-4o | 34.5 |
| Aguvis | ✓ | ✗ | ✗ | ✗ | GPT-4o + Aguvis | 37.1 |
| UGround | ✗ | ✗ | ✓ | ✗ | GPT-4o | 44.0 |
| Aria-UI | ✓ | ✗ | ✗ | ✗ | GPT-4o + Aria-UI | 44.8 |
| AndroidGen | ✗ | ✗ | ✓ | ✓ | GPT-4o | 46.8 |
| EchoTrail-GUI | ✗ | ✗ | ✓ | ✓ | GPT-4o | 51.7 |
| Gemini | ✓ | ✗ | ✓ | ✗ | Gemini-1.5-Pro | 22.8 |
| Claude | ✓ | ✗ | ✓ | ✗ | Claude Computer-Use | 27.9 |
| Agent-S2 | ✓ | ✗ | ✓ | ✓ | Claude-3.7-Sonnet | 54.3 |
| V-Droid | ✗ | ✓ | ✗ | ✓ | V-Droid | 59.5 |
| Seed1.5-VL | ✓ | ✓ | ✓ | ✗ | Seed1.5-VL | 62.1 |
| Aguvis | ✓ | ✓ | ✗ | ✗ | Qwen2-VL-72B-Instruct† | 26.1 |
| Qwen2.5-VL | ✓ | ✓ | ✓ | ✗ | Qwen2.5-VL-72B-Instruct | 35.0 |
| EchoTrail-GUI | ✗ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 46.6 |
| UI-TARS | ✓ | ✓ | ✗ | ✗ | Qwen2.5-VL-72B-Instruct† | 46.6 |
| MobileUse | ✗ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 62.9 |
| UI-Venus | ✓ | ✓ | ✗ | ✗ | Qwen2.5-VL-72B-Instruct† | 65.9 |
| PA-Lite | ✓ | ✓ | ✓ | ✗ | Qwen3-VL-30B-A3B-Instruct | 25.0 |
| PA-Lite | ✓ | ✓ | ✓ | ✗ | GLM-4.5V | 38.0 |
| PA-Lite | ✓ | ✗ | ✓ | ✗ | Seed1.6-VL | 41.0 |
| PA-Lite | ✓ | ✓ | ✓ | ✗ | Qwen2.5-VL-72B-Instruct | 41.0 |
| DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | Qwen3-VL-30B-A3B-Instruct | 44.0 (↑19.0) |
| DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | GLM-4.5V | 50.4 (↑12.4) |
| DMS-PA-Lite | ✓ | ✗ | ✓ | ✓ | Seed1.6-VL | 56.0 (↑15.0) |
| DMS-PA-Lite | ✓ | ✓ | ✓ | ✓ | Qwen2.5-VL-72B-Instruct | 66.4 (↑25.4) |

Key observations:
- DMS provides consistent gains across all backbones: +19.0% for Qwen3-VL-30B, +12.4% for GLM-4.5V, +15.0% for Seed1.6-VL, +25.4% for Qwen2.5-VL-72B.
- The gain is largest for the strongest backbone (Qwen2.5-VL-72B), suggesting DMS effectively capitalizes on the model's existing planning capabilities.
- DMS-PA-Lite (open-weight, training-free) outperforms closed-source models like GPT-4o (34.5%) and Claude (27.9%), and even surpasses specialized fine-tuned models like UI-TARS (46.6%) and MobileUse (62.9%).

## 6.2. Data Presentation (Tables)

We now present **Table 2** from the ablation study (Section 5.1). This table shows the contribution of each DMS component.

| Method | Easy | Medium | Hard | Overall |
| --- | --- | --- | --- | --- |
| DMS-PA-Lite (Ours) | 82.0% | 60.0% | 26.3% | 66.4% |
| w/o Feedback Regulation | 56.6% | 39.4% | 13.2% | 40.1% |
| w/o Dynamic Thresholding | 51.6% | 37.2% | 7.9% | 36.6% |
| Standard Goal-Based Key | 45.9% | 24.5% | 15.8% | 29.7% |
| w/o Self-Regulation | 52.5% | 37.2% | 26.3% | 39.2% |
| PA-Lite (Baseline) | 57.4% | 26.6% | 15.8% | 41.0% |

Interpretation:
- Removing **Feedback Regulation** (the Bayesian risk assessment and dynamic thresholding) causes a drop of 26.3% overall, showing that evolutionary pressure from risk scoring is critical.
- Removing **Dynamic Thresholding** (using fixed threshold) drops 29.8%: without adaptive tolerance, the system becomes brittle.
- **Standard Goal-Based Key** (matching only goal, not precondition) achieves only 29.7%, even worse than the memory-free baseline (41.0%): this confirms that naive goal-only retrieval in dynamic GUIs causes negative transfer (mismatched trajectories poison the agent).
- **w/o Self-Regulation** (no pruning, memory accumulates unchecked) drops to 39.2%, still slightly worse than baseline, but not as catastrophic as others. However, the additional analysis (Figure 8) shows that without self-regulation, memory grows 258% more and latency increases 18.8%, making the system inefficient.

  Next, **Table 3** from Appendix A shows the action space. We transcribe it using HTML due to merged cells:

  <table>
  <thead>
  <tr>
  <th rowspan="2">Agent Action</th>
  <th colspan="2">Action Details</th>
  </tr>
  <tr>
  <th>Arguments</th>
  <th>Description</th>
  </tr>
  </thead>
  <tbody>
  <tr>
  <td>swipe</td>
  <td>startx, starty, endx, endy, durationms</td>
  <td>Swipe from the given start coordinates to the given end coordinates.</td>
  </tr>
  <tr>
  <td>input_text</td>
  <td>text, clear</td>
  <td>Input the given text into a focused input field. If clear true, clears the input field before typing.</td>
  </tr>
  <tr>
  <td>press_key</td>
  <td>press_key</td>
  <td>Enter the given keycode.</td>
  </tr>
  <tr>
  <td>tap</td>
  <td>index, x, y, durationms</td>
  <td>Tap or Long Press a UI element or coordinate.</td>
  </tr>
  <tr>
  <td>start_app</td>
  <td>package</td>
  <td>Start the given app.</td>
  </tr>
  <tr>
  <td>remember</td>
  <td>information</td>
  <td>Remember the given information. This is used to store information in the tool's memory.</td>
  </tr>
  <tr>
  <td>complete</td>
  <td>success, reason</td>
  <td>Complete the tool. This is used to indicate that the tool has completed its task.</td>
  </tr>
  </tbody>
  </table>

Finally, **Table 4** from Appendix F presents a detailed case study. We transcribe it fully:

| Task | Model | Diff | Round 1 | | | Round 2 | | | Round 3 | | | Round 4 | | | Round 5 | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | S | T | R | S | T | R | S | T | R | S | T | R | S | T | R |
| BrowserDraw | Qwen2.5-72B | Easy | 0 | 226.9 | 0.00 | 0 | 279.9 | 0.58 | 1 | 112.3 | 0.07 | 1 | 496.0 | 0.36 | 1 | 154.7 | 0.67 |
| ExpenseAddMultiple | Qwen2.5-72B | Med | 1 | 339.2 | 0.10 | 0 | 779.4 | 0.07 | 0 | 342.2 | 0.05 | 1 | 328.1 | 0.11 | 1 | 295.6 | 0.13 |
| FilesDeleteFile | Qwen2.5-72B | Med | 1 | 335.9 | 0.00 | 1 | 317.2 | 0.11 | 1 | 151.7 | 0.40 | 0 | 220.0 | 0.00 | 1 | 301.9 | 0.50 |
| MarkorCreateNote | Qwen2.5-72B | Med | 1 | 197.0 | 0.09 | 1 | 437.3 | 0.13 | 0 | 111.6 | 0.41 | 1 | 256.7 | 0.64 | 1 | 103.2 | 0.67 |
| NotesRecipeCount | Qwen2.5-72B | Easy | 0 | 341.2 | 0.18 | 1 | 290.8 | 0.13 | 0 | 225.4 | 0.24 | 1 | 260.9 | 0.08 | 1 | 71.0 | 0.78 |
| OsmAndFavorite | Qwen2.5-72B | Med | 0 | 369.4 | 0.04 | 0 | 287.1 | 0.21 | 1 | 110.2 | 0.15 | 1 | 170.5 | 0.26 | 1 | 82.3 | 0.30 |
| RecipeDeleteDup | Qwen2.5-72B | Easy | 0 | 292.8 | 0.29 | 0 | 281.4 | 0.24 | 1 | 1349.5 | 0.37 | 0 | 166.3 | 0.28 | 0 | 175.1 | 0.26 |
| ClockStopWatch | Qwen3-30B | Easy | 0 | 43.5 | 0.00 | 1 | 20.8 | 0.00 | 0 | 68.8 | 0.00 | 1 | 21.6 | 0.00 | 1 | 18.1 | 0.08 |
| ContactsAddContact | Qwen3-30B | Easy | 1 | 63.6 | 0.00 | 1 | 75.5 | 0.00 | 0 | 65.1 | 0.50 | 1 | 65.2 | 0.00 | 1 | 72.9 | 0.50 |
| FilesDeleteFile | Qwen3-30B | Med | 1 | 166.6 | 0.00 | 1 | 126.3 | 0.29 | 0 | 204.6 | 0.48 | 0 | 141.7 | 0.60 | 1 | 115.5 | 0.75 |
| NotesIsTodo | Qwen3-30B | Easy | 1 | 55.2 | 0.00 | 1 | 47.9 | 0.50 | 0 | 159.7 | 0.67 | 1 | 48.6 | 0.61 | 1 | 46.1 | 0.50 |
| RecipeDeleteNoise | Qwen3-30B | Med | 1 | 510.3 | 0.00 | 1 | 423.4 | 0.09 | 0 | 562.8 | 0.05 | 0 | 377.8 | 0.39 | 1 | 238.9 | 0.06 |
| TasksDueOnDate | Qwen3-30B | Easy | 1 | 102.7 | 0.00 | 0 | 38.5 | 0.80 | 0 | 34.4 | 1.00 | 1 | 37.4 | 0.80 | 1 | 99.6 | 0.77 |
| NotesIsTodo | Seed1.6-VL | Easy | 1 | 114.9 | 0.00 | 0 | 146.6 | 0.33 | 1 | 144.0 | 0.00 | 1 | 132.1 | 0.00 | 1 | 155.3 | 0.00 |
| NotesTodoCount | Seed1.6-VL | Med | 1 | 168.5 | 0.54 | 0 | 91.2 | 0.43 | 1 | 103.2 | 0.00 | 1 | 119.9 | 0.00 | 0 | 96.3 | 0.67 |
| SimpleCalendar | Seed1.6-VL | Med | 0 | 68.5 | 0.00 | 1 | 131.4 | 0.00 | 0 | 325.6 | 0.00 | 1 | 117.8 | 0.00 | 1 | 137.7 | 0.00 |
| SystemWifiTurnOff | Seed1.6-VL | Easy | 1 | 47.1 | 0.57 | 0 | 35.0 | 0.67 | 1 | 50.5 | 0.40 | 1 | 89.9 | 0.29 | 1 | 51.2 | 0.50 |
| ContactsAddContact | GLM-4.5V | Easy | 1 | 186.6 | 0.00 | 0 | 138.3 | 0.00 | 1 | 139.6 | 0.00 | 1 | 141.1 | 0.00 | 1 | 123.4 | 0.00 |
| ExpenseAddSingle | GLM-4.5V | Easy | 0 | 598.9 | 0.08 | 1 | 499.5 | 0.00 | 1 | 710.9 | 0.17 | 0 | 554.4 | 0.05 | 1 | 519.3 | 0.00 |
| CalendarAddEvent | GLM-4.5V | Hard | 0 | 1010.3 | 0.00 | 1 | 392.4 | 0.00 | 0 | 764.4 | 0.90 | 1 | 523.3 | 0.05 | 1 | 471.1 | 0.21 |

## 6.3. Ablation Studies / Parameter Analysis

The paper performs an ablation study (Table 2) to isolate the effect of each DMS component. We already described it. Additionally, the effect of Self-Regulation on memory size and latency is shown in Figure 8 (paper). The paper reports that without Self-Regulation, memory usage grows 258% more and average latency increases 18.8% (164.3s vs 202.9s). This validates that self-regulation is essential for both storage efficiency and inference speed.

The paper also investigates the dynamics of memory reuse (Figure 4). The following figure from the paper (Figure 4) shows a heatmap of memory reuse across 5 rounds for three models:

![img-3.jpeg](images/4.jpeg)
*该图像是一个热图，展示了四个模型在五轮执行中的记忆重用率。颜色越深表示重用率越高，各模型的重用概率在不同条件下的表现有所不同。*

Interpretation: Reuse rates climb from near zero in Round 1 to over 30% in later rounds, confirming that the memory system accumulates useful trajectories over time. The plateau at 30-36% is intentional to prevent overfitting (the $\epsilon$-mutation ensures some exploration).

Another important analysis is the stability (SRR) shown in Figure 5b. The following figure presents SRR comparisons:

![img-5.jpeg](images/6.jpeg)
*该图像是一个极坐标图，展示了不同模型在多个应用上的性能比较。图中清晰标示出各模型的成功率和执行稳定性，以不同颜色区分，便于读者快速了解各模型的优劣。*

DMS drastically improves SRR: Qwen3-VL-30B goes from 36.5% to 84.7%; GLM-4.5V from 53.0% to 87.0%. This means that with DMS, once the agent succeeds, it is highly likely to succeed again, whereas without memory, success is often coincidental and not reproducible.

## 6.4. Additional Analysis: Memory Footprint and Latency

The following figure (Figure 6) shows memory maintenance over 1,000 planning cycles, oscillating around 5 MB:

![img-6.jpeg](images/7.jpeg)
*该图像是示意图，展示了内存大小随时间变化的趋势。图中呈现的两条曲线分别表示平均趋势和全局均值，显示出内存占用的波动情况。通过此图，我们可以观察到内存的变化规律及其稳定性。*

This demonstrates that DMS autonomously bounds memory usage, preventing unbounded growth.

The following figure (Figure 7) visualizes normalized execution time across 8 sequential rounds:

![img-7.jpeg](images/8.jpeg)
*该图像是图表，展示了DMS-PA-Lite在各执行轮次中的表现。横轴为执行轮次，纵轴为不同任务的成功率，色彩深浅表示成功率的变化，反映了DMS在任务执行中的稳定性与效果。*

DMS-PA-Lite transitions from high latency (dark blue) to low latency (light yellow) as rounds progress, indicating that stored trajectories are reused and reasoning becomes faster. The baseline shows no such trend.

Finally, the impact of Self-Regulation on memory and latency is shown in Figure 8:

![img-9.jpeg](images/10.jpeg)
*该图像是图表，展示了自我调节对系统效率的影响。左侧显示了累计内存使用量（MB）与执行计划数量的关系，右侧为不同配置下的平均推理延迟（秒）的条形图。*

Without self-regulation (w/o SR), memory grows linearly and latency remains high. DMS keeps memory bounded and latency lower.

Overall, the experimental results strongly validate the effectiveness of DMS in improving success rate, stability, and efficiency, while keeping memory growth under control.

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

The paper introduced the **Darwinian Memory System (DMS)**, a training-free, self-regulating memory that treats agent memory as an evolving ecosystem. Key findings:

* **Composable memory units** (Precondition-Goal pairs) overcome the rigidity of monolithic trajectories.
* **Utility-driven natural selection** actively prunes obsolete and harmful memories, preventing context pollution.
* **Probabilistic mutation** and **Bayesian risk assessment** drive continuous self-optimization, enabling agents to escape local optima.
* On the AndroidWorld benchmark, DMS consistently boosts success rate (up to 25.4% absolute), execution stability (SRR up to 84.7%), and reduces latency, all without modifying the underlying MLLM.

  The work establishes a new paradigm for lifelong learning in GUI agents, drawing inspiration from biological evolution.

## 7.2. Limitations & Future Work

The authors themselves acknowledge limitations:

* The verification mechanism relies on the same MLLM's reasoning, which can be imperfect. The $K$-Verification policy mitigates this but not perfectly.
* The memory system's efficacy is bounded when sub-tasks require high-granularity atomic actions (single steps) that are filtered out, or when deep logical reasoning is needed (the paper notes that some tasks like “RecipeDeleteDuplicateRecipes” require longer convergence).
* The paper only tests on AndroidWorld (mobile) – other environments (desktop, web) may have different characteristics.
* The mutation probability $\epsilon$ and other hyperparameters may need tuning per MLLM.
* The system’s theoretical equilibrium derivation assumes a stationary failure probability; in reality, the LLM’s failure probability may shift with context.

  Future directions suggested: Extending to other domains, incorporating multiple memory stores for different task types, and exploring automatic hyperparameter optimization.

## 7.3. Personal Insights & Critique

This paper offers a creative and well-engineered solution to a practical problem. The Darwinian analogy is not just a metaphor but is operationalized with concrete algorithms (survival value, mutation, natural selection). The combination of Bayesian risk assessment and the Elbow method for pruning is elegant and justifiable from first principles.

**Strengths**:
- The paper clearly identifies two critical bottlenecks (rigidity and stagnation) and provides a systematic solution.
- The method is training-free, making it immediately applicable to any frontier MLLM.
- Extensive experiments with multiple backbones and thorough ablation studies convincingly demonstrate the contribution of each component.
- The inclusion of theoretical analysis (Appendix C) provides a solid foundation for understanding the system's equilibrium.

  **Potential Issues / Room for Improvement**:
- The reliance on a separate verifier adds inference cost; though the verifier is called only when a memory is replayed and fails. The paper does not report the verifier's accuracy or overhead.
- The cold-start problem: in early rounds, memory is empty, so the system performs like baseline. The paper's multi-round setup mitigates this, but real-world deployment may require a pre-populated memory.
- The evaluation uses AndroidWorld, which is a simulator; real device variability (network delays, app crashes) is not modeled.
- The paper does not compare against methods that use associative memory or other non-RAG memory (e.g., differentiable neural memory). It would be interesting to see if those could adapt as well.
- The threshold parameters ($\epsilon$, $V_{new}$, etc.) were manually set; sensitivity analysis would be useful.

  **Broader Impact**: This work could significantly improve the reliability and efficiency of GUI agents for assistive technology, automation, and testing. However, as with any autonomous agent, safety and privacy concerns must be addressed (the authors note this in their Impact Statement). The evolutionary nature of memory might lead to unintended behaviours if verification fails. Nonetheless, the paper takes a responsible step by including a verification mechanism.

**Transferability**: The DMS architecture is not limited to GUI agents; it could be applied to any sequential decision-making agent (robotics, web navigation, game playing) where policies can be decomposed into sub-tasks and memory can be stored as trajectories. The concept of survival value and Bayesian risk scoring is general.

In summary, this is a high-quality paper that makes a significant contribution to the field of LLM-based agents. The ideas are clearly presented, the experiments are thorough, and the results are compelling. The DMS is a practical, scalable, and biologically inspired memory system that moves beyond static storage toward dynamic evolution.