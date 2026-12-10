# 1. Bibliographic Information
## 1.1. Title
The central topic of the paper is addressing reward sparsity and temporal credit assignment problems in training autonomous memory agents for long-horizon tasks. It proposes a new autonomous memory agent architecture (`Mem-T`) and a novel tree-guided reinforcement learning framework (`MoT-GRPO`) that converts sparse terminal rewards into dense step-wise supervision for end-to-end optimization of memory management policies.

## 1.2. Authors
The authors are Yanwei Yue, Boci Peng, Xuanbo Fan, Jiaxin Guo (Peking University), Qiankun Li (Nanyang Technological University), and corresponding author Yan Zhang (Peking University). All authors are affiliated with top-tier academic institutions with active research programs in large language models and AI agents, focusing on cutting-edge problems in memory-augmented agent systems.

## 1.3. Journal/Conference
This work is released as a preprint on arXiv, the leading open-access preprint repository for computer science research. As of May 2026, it has not yet been formally peer-reviewed and published in a conference/journal, but it targets top-tier AI/ML venues such as NeurIPS, ICLR, or ACL given the novelty and impact of the work.

## 1.4. Publication Year
Published on arXiv on 2026-01-30, so publication year is 2026.

## 1.5. Abstract
The paper identifies that existing autonomous memory agents (which manage memory processing, storage, and retrieval endogenously instead of relying on predefined pipelines) suffer from sparse and delayed rewards: agents often execute hundreds of memory operations over long sequences before receiving a final reward, which prevents effective end-to-end optimization of memory management policies. To address this limitation, the authors introduce `Mem-T`, an autonomous memory agent that interfaces with a lightweight hierarchical memory database to support dynamic updates and multi-turn retrieval over streaming input. They further propose `MoT-GRPO`, a tree-guided reinforcement learning framework that transforms sparse terminal feedback into dense step-wise supervision via memory operation tree backpropagation and hindsight credit assignment, enabling joint optimization of memory construction and retrieval. Extensive experiments show Mem-T outperforms existing frameworks (A-Mem, Mem0) by up to 14.92%, and operates on a favorable accuracy-efficiency Pareto frontier, reducing inference tokens per query by ~24.45% relative to GAM without sacrificing performance.

## 1.6. Original Source Link
Original abstract source: https://arxiv.org/abs/2601.23014  
PDF link: https://arxiv.org/pdf/2601.23014  
Publication status: Preprint, not yet formally published in a peer-reviewed venue.

# 2. Executive Summary
## 2.1. Background & Motivation
The core problem this paper aims to solve is: how to enable effective end-to-end training of autonomous memory agents for long-horizon tasks, where extreme reward sparsity and poor credit assignment prevent optimization of sequential memory operations.

This problem is critically important because: Large language models (LLMs) are limited by fixed finite context windows, so memory systems that extend agent capabilities beyond context windows are a core component of modern long-horizon AI agents. Autonomous memory agents (which learn to manage memory instead of following fixed heuristic rules) are more adaptive and capable than older heuristic systems, but existing training paradigms fail to address the sparse reward problem: agents get only a single reward at the end of a long sequence of hundreds of memory operations, with no feedback on individual steps.

The key gap in prior research is: Existing RL-based memory agent training methods propagate the sparse final reward equally across all memory operations, with no process-level attribution, so they cannot effectively optimize long-horizon trajectories. Most prior work also only optimizes either memory construction or retrieval, not both jointly, and rarely covers all types of memory and all stages of the memory lifecycle.

The paper's innovative entry point is: Use memory operation trees to explore multiple retrieval trajectories, then backpropagate final rewards from leaves to all intermediate nodes to generate dense step-wise rewards, and use hindsight credit assignment to attribute successful retrieval outcomes back to earlier memory construction steps, enabling joint optimization of the full memory management pipeline.

## 2.2. Main Contributions / Findings
1. **Unified Memory Agent Framework**: Proposes `Mem-T`, a hierarchical memory agent architecture that covers all three core memory types (working, factual, experiential) and all three stages of the memory lifecycle (formation, evolution, retrieval), making it the first fully trainable, end-to-end autonomous memory agent that covers the full memory management workflow.
2. **Novel Training Paradigm**: Proposes `MoT-GRPO`, a tree-guided reinforcement learning framework that solves the temporal credit assignment problem for long-horizon memory agents. It converts sparse terminal rewards into dense step-wise supervision via node-wise reward backpropagation through memory operation trees, and uses hindsight credit assignment to supervise upstream memory construction operations, enabling joint optimization of all memory management steps.
3. **Empirical State-of-the-Art Results**: Extensive experiments across 4 standard benchmarks show Mem-T achieves up to 14.92% F1 improvement over prior state-of-the-art methods, and is significantly more token-efficient, reducing inference tokens per query by ~24.45% compared to the prior SOTA GAM while maintaining higher accuracy. It also generalizes well across out-of-domain tasks and different LLM backbones.

# 3. Prerequisite Knowledge & Related Work
## 3.1. Foundational Concepts
- **Large Language Model (LLM)**: A large transformer-based neural language model trained on massive text data, which serves as the backbone for modern AI agents.
- **LLM Agent**: An AI system built on an LLM that can autonomously make decisions, interact with users/environments, and complete long-horizon tasks over multiple turns, rather than just answering single isolated queries.
- **Memory Agent**: An LLM agent with a dedicated external memory system that stores, updates, and retrieves information from past interactions, to overcome the limited fixed context window of LLMs (which cannot process more than a fixed number of tokens per inference step).
- **Autonomous vs Heuristic Memory Systems**: Heuristic memory systems use hand-crafted rules and fixed predefined pipelines to manage memory (e.g., always store all new facts, always retrieve top 10 most similar entries). Autonomous memory agents let the LLM itself learn to decide what to store, how to update memory, and what to retrieve, making them more adaptive to different tasks.
- **Reinforcement Learning (RL)**: A training paradigm where an agent learns a decision policy (rule for choosing actions) by receiving rewards for good outcomes and penalties for bad outcomes, rather than training on fixed labeled data.
- **GRPO (Group Relative Policy Optimization)**: A recent RL algorithm for fine-tuning LLMs that is more computationally efficient than the older Proximal Policy Optimization (PPO), as it estimates advantages from multiple trajectories without needing a separate value function network.
- **Temporal Credit Assignment**: A core problem in RL for long sequences of actions: how to attribute the final reward (good or bad) to each individual action taken earlier in the sequence, to identify which actions caused the final outcome. This becomes extremely difficult for long sequences where only a final reward is available.
- **Sparse Reward**: A reward setting where the agent only receives a reward signal at the end of a long sequence of actions, with no reward after individual intermediate steps. This makes training very difficult because the agent gets no feedback on whether individual steps are good or bad.

## 3.2. Previous Works
Prior work can be grouped into three categories:
1. **Heuristic-Based Memory Systems**: Early work including MemGPT, Mem0, A-Mem, and MemoryBank relies on hand-crafted prompts and rules to manage memory. The LLM itself remains frozen, so performance is limited by the base LLM's ability to follow instructions and the quality of human-designed rules. For example, MemGPT uses fixed prompt instructions to let the LLM manage memory swapping, but does not train the LLM to optimize memory management.
2. **RL-Trained Memory Agents**: Recent work including Memory-R1, Mem-α, and MemTool applies RL to train memory management policies, but all suffer from the same core limitation: they only use sparse terminal rewards (a single reward at the end of the full trajectory) and do not implement structured credit assignment. They propagate the final reward equally across all steps, which does not work for long-horizon sequences with hundreds of steps. Most also only optimize either memory construction or retrieval, not both.

   The base GRPO algorithm (that MoT-GRPO builds on) has the following core objective:
\$
\mathcal{L}_{GRPO} = \mathbb{E}\left[ \min\left( \rho A, \text{clip}(\rho, 1-\epsilon, 1+\epsilon) A \right) - \beta D_{KL}(\pi || \pi_{ref}) \right]
\$
Where:
- $\rho = \frac{\pi_{\theta}(a|s)}{\pi_{old}(a|s)}$ is the ratio of the probability of action $a$ under the new policy ($\pi_{\theta}$) vs the old policy ($\pi_{old}$)
- $A$ is the advantage of the action (how much better it is than average)
- $\epsilon$ is the clipping range that prevents large unstable updates
- $\beta$ is the KL penalty coefficient
- $D_{KL}(\pi || \pi_{ref})$ is the KL divergence between the new policy and the reference policy, which prevents the new policy from diverging too far from the reference to stabilize training.

3. **Credit Assignment for LLM Agents**: Existing work on credit assignment focuses primarily on reasoning tasks (e.g., math problem solving) and does not adapt to the specific structure of memory management operations, so they cannot be directly applied to jointly optimize memory construction and retrieval.

## 3.3. Technological Evolution
The field of LLM memory systems has evolved through three clear stages:
1. **Stage 1 (Pre-2023)**: Fixed heuristic rule-based memory systems, all operations follow predefined human-written rules, no training of the LLM for memory management.
2. **Stage 2 (2023 - Early 2025)**: Early RL-trained memory agents, which shift to end-to-end training but still use sparse terminal rewards with no structured credit assignment, and only optimize part of the memory lifecycle.
3. **Stage 3 (This Work, 2026)**: Fully trainable, attribution-centric memory agents that jointly optimize all stages of memory management, with dense rewards and structured credit assignment for long-horizon sequences. This work represents a paradigm shift from heuristic memory to fully learnable memory systems.

## 3.4. Differentiation Analysis
Compared to all prior work, this paper has the following core innovations:
- Unlike heuristic-based memory systems, Mem-T is fully trainable, so the LLM learns to optimize memory management for downstream tasks instead of following fixed rules.
- Unlike prior RL-trained memory agents, MoT-GRPO solves the reward sparsity and credit assignment problem by generating dense step-wise rewards via memory operation tree backpropagation.
- Unlike all prior work, Mem-T covers all three core memory types (working, factual, experiential) and all three stages of the memory lifecycle (formation, evolution, retrieval), and jointly optimizes all components, which no previous system does.

# 4. Methodology
## 4.1. Core Principles
The core principles guiding the design of Mem-T and MoT-GRPO are:
1. **Hierarchical Organization**: Split memory into separate modules for different types of information, enabling efficient management and targeted retrieval.
2. **Dual-Track Workflow**: Separate memory management into two continuous processes: (1) ongoing memory construction (forming new memory and updating existing memory) as the agent processes streaming input, and (2) on-demand retrieval when a query needs to be answered.
3. **Dense Reward via Tree Backpropagation**: For retrieval, construct a tree of possible memory operation trajectories, then backpropagate final rewards from leaf nodes up to all intermediate nodes, giving every memory operation a dense reward signal.
4. **Hindsight Credit Assignment for Construction**: Attribute rewards from successful retrieval trajectories back to the earlier memory construction operations that created the useful memory entries, so upstream construction steps also get training signals even though they occur long before the final reward.

## 4.2. Mem-T: Hierarchical Memory Architecture and Workflow
### 4.2.1 Hierarchical Memory Definition
Mem-T models an agent interacting with a continuous input stream $X = \{x_1, x_2, ..., x_T\}$, where $x_t$ is the input chunk at time step $t$. At each step $t$, the agent maintains a hierarchical memory state $\mathcal{M}_t$ defined as:
$$
\mathcal { M } _ { t } = \langle \mathcal { M } _ { t } ^ { \mathrm { w o r k } } , \mathcal { M } _ { t } ^ { \mathrm { f a c t } } , \mathcal { M } _ { t } ^ { \mathrm { e x p } } , \mathcal { M } _ { t } ^ { \mathrm { r a w } } \rangle \tag{1}
$$
Explanation of each component:
- $\mathcal{M}_t^{\mathrm{work}}$ (Working Memory): Maintains a concise running summary of the current session, to preserve coherence within the current task/episode.
- $\mathcal{M}_t^{\mathrm{fact}}$ (Factual Memory): Long-term storage for declarative, verifiable facts (e.g., "The user's birthday is January 1").
- $\mathcal{M}_t^{\mathrm{exp}}$ (Experiential Memory): Long-term storage for procedural knowledge and lessons learned (e.g., "To solve multi-hop questions about the user, first search for user facts then related events").
- $\mathcal{M}_t^{\mathrm{raw}}$ (Raw Memory): Archives the original unprocessed input for later reference if needed.

  Formally, all long-term memory components are structured as:
$$
\begin{array} { r l } & { M _ { t } ^ { \mathrm { f a c t } } = \{ m _ { i } ^ { \mathrm { f a c t } } \mid m _ { i } ^ { \mathrm { f a c t } } = ( f _ { i } , t _ { i } ^ { \mathrm { s t a r t } } , t _ { i } ^ { \mathrm { e n d } } ) \} _ { i = 1 } ^ { N _ { f } } , } \\ & { M _ { t } ^ { \mathrm { e x p } } = \{ m _ { j } ^ { \mathrm { e x p } } \mid m _ { j } ^ { \mathrm { e x p } } = ( e _ { j } , t _ { j } ^ { \mathrm { s t a r t } } , t _ { j } ^ { \mathrm { e n d } } ) \} _ { j = 1 } ^ { N _ { e } } , } \\ & { M _ { t } ^ { \mathrm { r a w } } = \{ m _ { l } ^ { \mathrm { r a w } } \mid m _ { l } ^ { \mathrm { r a w } } = ( x _ { l } , t _ { l } ^ { \mathrm { r a w } } ) \} _ { l = 1 } ^ { t } , } \end{array}\tag{2}
$$
Each memory entry includes a validity time window $[t^{\mathrm{start}}, t^{\mathrm{end}}]$ to track when the information is valid, which is critical for temporal reasoning.

The overall architecture of Mem-T is shown below:

![Figure 2 | The overall framework of our proposed Mem-T.](images/2.jpg)
*该图像是图示，展示了Mem-T的整体框架，分为记忆构建和记忆检索两部分。记忆构建使用动态更新机制，通过操作树进行高效的记忆管理，而记忆检索则通过迭代查询实现信息获取。公式 $J(\theta) = E_{\pi}D(\hat{r}, 0) + \sum_{t} \sum_{i \in \mathcal{T}} \frac{1}{|\mathcal{T}|} \sum_{v \in \mathcal{V}_{t}} L(\phi)$ 用于优化记忆管理过程。*

### 4.2.2 Phase 1: Continuous Memory Construction
As the agent processes each new input chunk $x_t$, it first performs memory formation, then memory evolution to update the memory store.

1. **Memory Formation**: The agent uses a formation policy $\pi_{\mathrm{form}}$ to extract candidate memories from $x_t$, conditioned on the current working memory. The formation action space is: $\mathcal{A}_{\mathrm{form}} = \{\mathrm{CrtFact}, \mathrm{CrtExp}, \mathrm{CrtRaw}, \mathrm{UpdWork}\}$, where each action corresponds to creating a new entry of that memory type, or updating the working memory summary.

   Formally, the formation process is:
$$
\begin{array} { r l r } & { } & { a _ { \mathrm { f o r m } } \sim \pi _ { \mathrm { f o r m } } ( \cdot | x _ { t } , M _ { t } ^ { \mathrm { w o r k } } ) , \quad a _ { \mathrm { f o r m } } \subseteq \mathcal { A } _ { \mathrm { f o r m } } , } \\ & { } & { M _ { t } ^ { \mathrm { c a n d } } = \{ m \mid m = \mathrm{Execute}(op) , \forall o p \in a _ { \mathrm { f o r m } } \} , } \end{array}\tag{3}
$$
where $M_t^{\mathrm{cand}}$ is the set of candidate memories extracted from $x_t$.

2. **Memory Evolution**: For each candidate memory $m \in M_t^{\mathrm{cand}}$, the evolution policy $\pi_{\mathrm{evol}}$ integrates it into the existing memory store $\mathcal{M}_t$. The evolution action space is $\mathcal{A}_{\mathrm{evol}} = \{\mathrm{ADD}, \mathrm{UPDATE}, \mathrm{DELETE}, \mathrm{IGNORE}\}$, corresponding to adding the new candidate, updating an existing relevant memory, deleting an outdated memory, or ignoring the redundant candidate.

   The policy samples an evolution action $a_{\mathrm{evol}} \sim \pi_{\mathrm{evol}}(\cdot | m, \mathcal{M}_t)$. The set of added memories $\Delta^+$ and removed memories $\Delta^-$ is defined as:
$$
\begin{array} { r l } & { \Delta ^ { + } = \{ m | a _ { \mathrm { e v o l } } = \mathrm { A D D } \} \cup \{ m _ { \mathrm { r e f i n e d } } | a _ { \mathrm { e v o l } } = \mathrm { U P D A T E } \} , } \\ & { \Delta ^ { - } = \{ m _ { \mathrm { t a r g e t } } | a _ { \mathrm { e v o l } } = \mathrm { D E L E T E } \} \cup \{ m _ { \mathrm { o l d } } | a _ { \mathrm { e v o l } } = \mathrm { U P D A T E } \} . } \end{array}\tag{4}
$$
The memory store is then updated to get the new state for the next step:
$$
\ M _ { t + 1 } = ( M _ { t } \setminus \Delta ^ { - } ) \cup \Delta ^ { + } .\tag{5}
$$

### 4.2.3 Phase 2: On-Demand Memory Retrieval
When a query $q$ arrives, the agent uses sequential multi-turn retrieval instead of single-step retrieval, to iteratively gather relevant information. The retrieval action space is:
$$
\mathcal { A } _ { \mathrm { r e t r } } = \{ \mathtt { S e a r c h } ( r , \mathrm { k e y } , \mathrm { t o p k } ) \ | \ r \in \mathcal { M } _ { t } \} \cup \{ \mathrm { F i n i s h } \} \tag{6}
$$
where $\mathtt{Search}(r, \mathrm{key}, \mathrm{topk})$ means search memory type $r$ with query key $\mathrm{key}$, returning the top $\mathrm{topk}$ most relevant entries. `Finish` signals that enough information has been gathered to output the final answer.

At each retrieval step $k$, the policy samples an action conditioned on the query $q$, the full memory store $\mathcal{M}_t$, and the retrieval history $h_{k-1}$ (which includes all previously retrieved memory and the current reasoning state):
$$
a _ { k } \sim \pi _ { \mathrm { r e t r } } ( \cdot \mid q , M _ { t } , h _ { k - 1 } ) , \quad a _ { k } \in \mathcal { A } _ { \mathrm { r e t r } } .\tag{7}
$$
This process repeats until `Finish` is selected, all retrieved relevant memory is aggregated into $\mathcal{M}^{\mathrm{rel}}$, and the final answer is sampled as $y \sim P_{\theta}(\cdot | q, \mathcal{M}^{\mathrm{rel}})$.

## 4.3. MoT-GRPO for Memory Retrieval Optimization
To solve the sparse reward problem for long-horizon retrieval, MoT-GRPO constructs Memory Operation Trees (MoT) to explore multiple retrieval trajectories, then backpropagates rewards to generate dense step-wise supervision.

### 4.3.1 Memory Operation Tree Construction
For each query, we construct an ensemble of $G$ independent Memory Operation Trees. Each node $\nu$ in the tree is a tuple $\nu = \langle a_{\mathrm{retr}}, h \rangle$, representing a retrieval action $a_{\mathrm{retr}}$ and its associated reasoning context $h$.

The construction process:
1. **Initialization**: Each tree starts with a single full rollout (trajectory of retrieval actions) from the root state $(q, \mathcal{M}_t, h_0 = \emptyset)$:
   $$
\mathcal { T } _ { 0 } ^ { ( i ) } = \{ \tau ^ { ( i ) } \} , \quad i = 1 , \dots , G
$$
$$
\tau ^ { ( i ) } = ( \nu _ { 1 } ^ { ( i ) } , \nu _ { 2 } ^ { ( i ) } , \ldots , \nu _ { L _ { i } } ^ { ( i ) } ) , \mathrm { w h e r e } \nu _ { k } ^ { ( i ) } = \langle a _ { k } ^ { ( i ) } , h _ { k } ^ { ( i ) } \rangle .\tag{8}
$$

2. **Iterative Branch Expansion**: We perform $M$ rounds of expansion to add new branches to the tree. In each round $j$:
   - Sample $N_\nu$ non-terminal pivot nodes from the current tree $\mathcal{T}_{j-1}^{(i)}$
   - For each pivot node $\nu^*$ with context $h_{\nu^*}$, run a new rollout from that node to generate a new branch trajectory:
     $$
\begin{array} { r } { \tau _ { \mathrm { b r a n c h } } \sim \pi _ { \mathrm { r e t r } } ( \cdot \mid q , M _ { t } , h _ { \nu ^ { * } } ) , } \\ { \tau _ { \mathrm { n e w } } = \mathrm { P a t h } ( \nu ^ { * } ) \oplus \tau _ { \mathrm { b r a n c h } } . } \end{array}\tag{9}
$$
   - Graft the new branch onto the tree to get the updated tree $\mathcal{T}_j^{(i)}$

     After $M$ rounds, we get the final ensemble of $G$ memory operation trees.

### 4.3.2 Node-wise Reward Backpropagation
Instead of only assigning a reward to the final leaf node, we assign a dense reward $R(\nu)$ to every node in the tree, combining immediate evidence quality and expected future performance:
$$
R ( \nu ) = \mathbb { I } _ { \mathrm { f m t } } ( \nu ) \cdot ( \alpha \cdot \mathrm { E v i d } ( \nu ) + \mathrm { P e r f o r m } ( \nu ) )\tag{10}
$$
Explanation of each term:
- $\mathbb{I}_{\mathrm{fmt}}(\nu)$: Binary validity mask, equal to 1 if the retrieval action has valid syntax/format, 0 otherwise (penalizes invalid tool calls).
- $\mathrm{Evid}(\nu)$: Immediate evidence density, equal to the proportion of required ground-truth evidence that has already been retrieved up to this node, measuring how much useful information the agent has gathered so far.
- $\mathrm{Perform}(\nu)$: Expected terminal performance of this node, calculated recursively:
  $$
\mathrm { P e r f o r m } ( \nu ) = \left\{ \begin{array} { l l } { \mathrm { F 1 } ( \nu ) , } & { \nu \in \mathcal { V } _ { \mathrm { l e a f } } , } \\ { \frac { 1 } { | \mathrm { C h } ( \nu ) | } \displaystyle \sum _ { u \in \mathrm { C h } ( \nu ) } \mathrm { P e r f o r m } ( u ) , } & { \mathrm { o t h e r w i s e } . } \end{array} \right.
$$
For leaf nodes (end of trajectory), $\mathrm{Perform}(\nu)$ is the final answer quality (F1 score/accuracy). For internal nodes, it is the average performance of all child nodes, so expected performance backpropagates up the tree from leaves to all intermediate nodes. This gives every node a dense reward signal, solving the reward sparsity problem.

### 4.3.3 Dual-Scale Advantage Estimation
To calculate the advantage (how much better a node is than average, used for policy update), MoT-GRPO uses a dual-scale advantage combining intra-tree and inter-tree comparison:

1. **Intra-Tree Advantage**: Compares the node's reward to other nodes in the same tree:
   $$
A _ { \mathrm { i n t r a } } ( \nu ) = \frac { R ( \nu ) - \mu _ { \mathrm { i n t r a } } ^ { ( i ) } } { \sigma _ { \mathrm { i n t r a } } ^ { ( i ) } + \epsilon }\tag{11}
$$
Where $\mu_{\mathrm{intra}}^{(i)}$ is the mean reward of all nodes in tree $i$, $\sigma_{\mathrm{intra}}^{(i)}$ is the standard deviation, and $\epsilon$ is a small constant to avoid division by zero. This captures relative quality within the same trajectory tree, supporting local credit assignment.

2. **Inter-Tree Advantage**: Compares the node's reward to all nodes across the entire ensemble of trees:
   $$
A _ { \mathrm { i n t e r } } ( \nu ) = \frac { R ( \nu ) - \mu _ { \mathrm { g l o b a l } } } { \sigma _ { \mathrm { g l o b a l } } + \epsilon }\tag{12}
$$
Where $\mu_{\mathrm{global}}$ is the global mean reward across all nodes in all trees, $\sigma_{\mathrm{global}}$ is the global standard deviation. This captures the global advantage of the node relative to all alternative trajectories.

The final total advantage is the sum of the two:
$$
A _ { \mathrm { t o t a l } } ( \nu ) = A _ { \mathrm { i n t r a } } ( \nu ) + A _ { \mathrm { i n t e r } } ( \nu ) .\tag{13}
$$
This dual-scale design combines the benefits of local comparison (for accurate credit assignment within a trajectory) and global comparison (to push the policy towards globally high-quality actions).

### 4.3.4 Optimization Objective
Following the GRPO paradigm, the objective to maximize for the retrieval policy is:
$$
\mathcal { J } ( \theta ) = \mathbb { E } _ { q \sim \mathcal { D } } \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { | \mathcal { T } ^ { ( i ) } | } \sum _ { \nu \in \mathcal { T } ^ { ( i ) } } \left( \mathcal { L } _ { \mathrm { c l i p } } - \beta \mathbb { D } _ { \mathrm { K L } } \left( \pi _ { \theta } | | \pi _ { \mathrm { r e f } } \right) \right) \right]\tag{14}
$$
Where $\pi_{\mathrm{ref}}$ is the initial reference policy, $\beta$ is the KL penalty coefficient that prevents the updated policy from diverging too far from the reference to stabilize training. The clipped term $\mathcal{L}_{\mathrm{clip}}$ is:
$$
\mathcal { L } _ { \mathrm { c l i p } } = \operatorname* { m i n } \left( \rho _ { \nu , t } ( \theta ) A _ { \mathrm { t o t a l } } ( \nu ) , \mathrm { c l i p } ( \rho _ { v , t } ( \theta ) , 1 \pm \epsilon ) A _ { \mathrm { t o t a l } } ( \nu ) \right)\tag{15}
$$
Where $\rho_{\nu, t}(\theta) = \frac{\pi_{\theta}(a_{\nu, t} | \cdot)}{\pi_{\theta_{\mathrm{old}}}(a_{\nu, t} | \cdot)}$ is the probability ratio of the action under the new vs old policy, and clipping prevents excessively large unstable updates, consistent with standard GRPO/PPO.

## 4.4. MoT-GRPO for Memory Construction Optimization
Memory construction operations happen hundreds of steps before the final reward when answering a query, so credit assignment is even more challenging. MoT-GRPO uses hindsight credit assignment to attribute retrieval rewards back to upstream construction steps.

### 4.4.1 Hindsight Credit Assignment
Let $a_{\mathrm{mem}}$ be a memory construction operation that processes source input turns $X_{\mathrm{src}}$ to produce a memory entry $m$. For a query $q$ with ground-truth required evidence $X_{\mathrm{evi}}^q$, we calculate a hindsight score $S(a_{\mathrm{mem}})$ for the construction operation by aggregating the total advantage from all terminal leaf nodes in the retrieval trees:
$$
S ( a _ { \mathrm { m e m } } ) = \frac { 1 } { | \mathcal { V } _ { \mathrm { l e a v e s } } | } \sum _ { \nu _ { L } \in \mathcal { V } _ { \mathrm { l e a v e s } } } A _ { \mathrm { t o t a l } } ( \nu _ { L } ) \cdot \varrho ( a _ { \mathrm { m e m } } , \nu _ { L } )\tag{16}
$$
The credit coefficient $\varrho(a_{\mathrm{mem}}, \nu_L)$ combines two gating signals:
$$
\varrho ( a _ { \mathrm { m e m } } , \upsilon _ { L } ) = \underbrace { \mathbb { I } ( X _ { \mathrm { s r c } } \cap X _ { \mathrm { e v i } } ^ { q } \neq \varnothing ) } _ { \mathrm { E v i d e n c e ~ A l i g n m e n t ~ G a t e } } + \lambda \cdot \underbrace { \mathbb { I } ( m \in \mathcal { M } _ { \upsilon _ { L } } ^ { \mathrm { r e l } } ) } _ { \mathrm { R e t r i e v a l ~ T r a c e ~ G a t e } }\tag{17}
$$
Explanation of each gate:
1. **Evidence Alignment Gate**: Equals 1 if the source input processed by $a_{\mathrm{mem}}$ contains ground-truth evidence required for the query, 0 otherwise. This gate gives credit to construction operations that correctly extract required evidence, since good retrieval depends on good memory construction.
2. **Retrieval Trace Gate**: Equals 1 if the memory entry $m$ produced by $a_{\mathrm{mem}}$ was actually retrieved in the final successful trajectory $\nu_L$, 0 otherwise. This captures the empirical utility of the memory entry: if it was used to get a good outcome, the construction operation that created it gets credit. $\lambda = 0.1$ is the weight for this gate.

   This mechanism works even when ground-truth evidence is not available: it falls back to only using the Retrieval Trace Gate, so it generalizes to unlabeled settings.

### 4.4.2 Policy Refinement for Construction
To train the construction policies ($\pi_{\mathrm{form}}$ and $\pi_{\mathrm{evol}}$):
1. Filter out trajectories with invalid tool calls.
2. Rank all candidate construction actions by their hindsight score $S(a_{\mathrm{mem}})$, and keep only the top 50% of actions within each operation category. These high-scoring actions are treated as expert demonstrations.
3. Train the construction policies to maximize the log-likelihood of these expert actions, with the objective:
   $$
\mathcal { L } _ { \mathrm { O f f } } ( \theta ) = - \mathbb { E } _ { ( x , a _ { \mathrm { m e m } } ) \sim \mathcal { D } _ { \mathrm { m e m } } ^ { * } } \left[ \log \pi _ { \theta } ( a _ { \mathrm { m e m } } \mid x , \mathcal { M } _ { t } ) \right] .\tag{18}
$$
where $\mathcal{D}_{\mathrm{mem}}^*$ is the dataset of top expert actions. This offline distillation effectively transfers the "hindsight wisdom" from downstream retrieval to upstream memory construction, so the agent learns to create useful memory entries that improve later retrieval.

# 5. Experimental Setup
## 5.1. Datasets
The authors evaluate on 4 standard long-context memory benchmarks:
1. **LoCoMo**: An in-domain benchmark of very long-term conversational dialogues, designed to evaluate long-range memory and reasoning for agents. It contains 10 extended conversations with an average of ~600 turns and ~16K tokens per conversation. Questions are categorized into single-hop, multi-hop, temporal, and open-domain, testing different memory capabilities. The authors use a standard 1:1:8 train/validation/test split following prior work. This is the main dataset for training and in-domain evaluation.
2. **LongMemEval**: An out-of-domain benchmark designed to evaluate long-term interactive memory of chat assistants, testing 5 core capabilities: information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention. The authors use the standard LONGMEMEVALS configuration with ~115k tokens per question.
3. **HotpotQA**: A standard multi-hop reasoning benchmark. To test long-horizon performance, the authors use a modified version where gold evidence documents are embedded in 400 irrelevant distractor documents, resulting in 56K-token long inputs, turning it into a long-range retrieval and reasoning challenge.
4. **NarrativeQA**: A large-scale reading comprehension benchmark that requires deep understanding of long narrative texts (books, movie scripts). The authors use a random sample of 10 long documents with 299 associated QA pairs to evaluate long-range narrative question answering.

   The use of one in-domain training dataset and three out-of-domain evaluation benchmarks is a strong test of generalization, which is critical for practical memory agents that need to handle unseen tasks. All four datasets are standard, widely used benchmarks in the field, so they are appropriate for validating performance.

## 5.2. Evaluation Metrics
The authors use three core evaluation metrics, explained below:

### 5.2.1 F1 Score
**Conceptual Definition**: F1 score measures the overlap between the predicted answer and ground-truth answer, balancing precision (how much of the prediction is correct) and recall (how much of the ground truth is recovered). It is the standard metric for QA and information extraction tasks.

**Mathematical Formula**:
\$
F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
\$
Where:
- $\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$: Proportion of predicted tokens/entities that appear in the ground truth.
- $\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$: Proportion of ground-truth tokens/entities that are correctly predicted.

### 5.2.2 BLEU-1 Score
**Conceptual Definition**: BLEU (Bilingual Evaluation Understudy) is a metric that measures n-gram overlap between the predicted answer and ground truth. BLEU-1 specifically uses 1-gram (single word) overlap, measuring how many individual words are correctly predicted.

**Mathematical Formula**:
\$
\text{BLEU-1} = \text{BP} \times \frac{\text{count}_{\text{clip}}(1)}{\text{count}(1)}
\$
Where:
- $\text{count}_{\text{clip}}(1)$: Number of 1-grams in the prediction that also appear in the reference, clipped by the maximum count of each 1-gram in the reference.
- $\text{count}(1)$: Total number of 1-grams in the prediction.
- $\text{BP} = \begin{cases} 1 & \text{if } |\text{prediction}| \geq |\text{reference}| \\ e^{1 - \frac{|\text{reference}|}{|\text{prediction}|}} & \text{otherwise} \end{cases}$ is the brevity penalty that penalizes overly short predictions.

### 5.2.3 Accuracy
**Conceptual Definition**: Accuracy measures the proportion of questions that are answered completely correctly, used for choice-based or binary evaluation tasks.

**Mathematical Formula**:
\$
\text{Accuracy} = \frac{\text{Number of correct answers}}{\text{Total number of questions}}
\$

## 5.3. Baselines
The authors compare against 13 representative baselines split into two categories:
1. **Training-free Baselines**: Vanilla LLM (no memory), RAG (Retrieval-Augmented Generation), MemGPT, MemoryBank, Mem0, LightMem, A-Mem, GAM. These are the most widely used existing heuristic and training-free memory systems, so they provide a fair comparison to existing non-trainable approaches.
2. **Trained Baselines**: MEM1, MemAgent, Memory-R1, Mem-α. These are the current state-of-the-art trained memory agents, so comparing against them demonstrates whether the proposed method outperforms existing trained approaches.

   All baselines use official implementations and released parameters when available, so the comparison is fair and reproducible.

# 6. Results & Analysis
## 6.1. Core Results Analysis
The main in-domain results on the LoCoMo benchmark are shown in Table 2 below:
The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Base LLM</th>
<th colspan="2">Single-Hop</th>
<th colspan="2">Multi-Hop</th>
<th colspan="2">Temporal</th>
<th colspan="2">Open Domain</th>
<th colspan="2">Overall</th>
</tr>
<tr>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
<th>F1↑</th>
<th>B1↑</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="12">Training-free Methods</td>
</tr>
<tr>
<td>VANILLA</td>
<td>Qwen3-4B</td>
<td>40.68</td>
<td>31.54</td>
<td>23.23</td>
<td>16.76</td>
<td>18.97</td>
<td>13.42</td>
<td>13.87</td>
<td>10.70</td>
<td>31.50</td>
<td>23.94</td>
</tr>
<tr>
<td>RAG</td>
<td>Qwen3-4B</td>
<td>49.45</td>
<td>44.94</td>
<td>23.50</td>
<td>17.13</td>
<td>43.07</td>
<td>37.35</td>
<td>20.23</td>
<td>14.94</td>
<td>41.59</td>
<td>36.45</td>
</tr>
<tr>
<td>MemGPT</td>
<td>Qwen3-4B</td>
<td>14.00</td>
<td>11.77</td>
<td>16.68</td>
<td>13.99</td>
<td>12.56</td>
<td>10.94</td>
<td>11.61</td>
<td>9.16</td>
<td>14.05</td>
<td>11.84</td>
</tr>
<tr>
<td>MemoryBank</td>
<td>Qwen3-4B</td>
<td>26.65</td>
<td>17.72</td>
<td>25.52</td>
<td>19.44</td>
<td>9.15</td>
<td>7.44</td>
<td>16.42</td>
<td>12.39</td>
<td>22.34</td>
<td>15.66</td>
</tr>
<tr>
<td>Mem0</td>
<td>Qwen3-4B</td>
<td>47.28</td>
<td>40.72</td>
<td>35.40</td>
<td>27.36</td>
<td>46.84</td>
<td>39.48</td>
<td>26.64</td>
<td>21.04</td>
<td>43.71</td>
<td>36.78</td>
</tr>
<tr>
<td>MemoryOS</td>
<td>Qwen3-4B</td>
<td>48.35</td>
<td>42.57</td>
<td>35.24</td>
<td>27.30</td>
<td>40.98</td>
<td>32.68</td>
<td>22.08</td>
<td>17.93</td>
<td>42.83</td>
<td>36.26</td>
</tr>
<tr>
<td>LightMem</td>
<td>Qwen3-4B</td>
<td>43.78</td>
<td>38.84</td>
<td>30.78</td>
<td>25.80</td>
<td>44.71</td>
<td>40.72</td>
<td>18.93</td>
<td>14.42</td>
<td>40.01</td>
<td>35.27</td>
</tr>
<tr>
<td>A-Mem</td>
<td>Qwen3-4B</td>
<td>44.62</td>
<td>38.26</td>
<td>27.24</td>
<td>21.07</td>
<td>43.85</td>
<td>35.97</td>
<td>15.40</td>
<td>12.71</td>
<td>39.43</td>
<td>33.04</td>
</tr>
<tr>
<td>GAM</td>
<td>Qwen3-4B</td>
<td>32.23</td>
<td>25.54</td>
<td>32.23</td>
<td>28.66</td>
<td>26.26</td>
<td>22.52</td>
<td>18.45</td>
<td>14.47</td>
<td>30.17</td>
<td>24.81</td>
</tr>
<tr>
<td>GAM</td>
<td>gpt-4o-mini</td>
<td>57.75</td>
<td>52.10</td>
<td>42.29</td>
<td>34.44</td>
<td>59.45</td>
<td>53.11</td>
<td>29.73</td>
<td>24.74</td>
<td>53.48</td>
<td>47.33</td>
</tr>
<tr>
<td colspan="12">Trained Methods</td>
</tr>
<tr>
<td>MEM1</td>
<td>MEM1-7B</td>
<td>27.48</td>
<td>22.10</td>
<td>18.98</td>
<td>15.56</td>
<td>30.52</td>
<td>23.48</td>
<td>14.21</td>
<td>11.43</td>
<td>25.68</td>
<td>20.50</td>
</tr>
<tr>
<td>MemAgent</td>
<td>MemAgent-14B</td>
<td>35.86</td>
<td>29.64</td>
<td>27.86</td>
<td>22.72</td>
<td>37.93</td>
<td>31.85</td>
<td>20.31</td>
<td>16.47</td>
<td>33.82</td>
<td>27.97</td>
</tr>
<tr>
<td>Memory-R1-PPO‡</td>
<td>Mem-R1-8B‡</td>
<td>32.52</td>
<td>24.47</td>
<td>26.86</td>
<td>23.47</td>
<td>41.57</td>
<td>26.11</td>
<td>45.30</td>
<td>39.18</td>
<td>34.08</td>
<td>25.54</td>
</tr>
<tr>
<td>Memory-R1-GRPO‡</td>
<td>Mem-R1-8B‡</td>
<td>35.73</td>
<td>27.70</td>
<td>35.65</td>
<td>30.77</td>
<td>49.86</td>
<td>38.27</td>
<td>47.42</td>
<td>41.24</td>
<td>39.25</td>
<td>31.21</td>
</tr>
<tr>
<td colspan="12">Our Method Mem-T</td>
</tr>
<tr>
<td>w/o training</td>
<td>Qwen3-4B</td>
<td>53.97</td>
<td>49.15</td>
<td>38.44</td>
<td>31.70</td>
<td>53.99</td>
<td>48.08</td>
<td>26.44</td>
<td>23.37</td>
<td>49.38</td>
<td>44.11</td>
</tr>
<tr>
<td>with GRPO</td>
<td>Qwen3-4B</td>
<td>59.43</td>
<td>54.65</td>
<td>38.40</td>
<td>30.51</td>
<td>60.78</td>
<td>56.10</td>
<td>23.46</td>
<td>20.16</td>
<td>53.56</td>
<td>48.33</td>
</tr>
<tr>
<td>with MoT-GRPO</td>
<td>Qwen3-4B</td>
<td>63.75</td>
<td>57.95</td>
<td>45.09</td>
<td>36.58</td>
<td>65.13</td>
<td>60.12</td>
<td>32.97</td>
<td>28.94</td>
<td>58.65</td>
<td>52.63</td>
</tr>
</tbody>
</table>

Key observations:
- Mem-T with MoT-GRPO achieves an overall F1 of 58.65, outperforming the best prior baseline (Mem0 at 43.71) by 14.94 percentage points, matching the paper's claim of up to 14.92% improvement. Even untrained Mem-T already outperforms all other baselines with the same 4B base model, showing that the hierarchical architecture itself is very effective.
- MoT-GRPO provides a large gain over untrained Mem-T (+9.27 F1) and over vanilla GRPO (+5.09 F1), confirming that dense reward and credit assignment are effective.
- Mem-T with a 4B base model outperforms GAM with gpt-4o-mini (58.65 vs 53.48 F1), showing that the method's improvement is complementary to stronger base models, and can achieve high performance even with smaller models.

  The out-of-domain generalization results are shown in Table 3 below:
The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th>Method</th>
<th>HotpotQA F1↑</th>
<th>LongMemEval Acc↑</th>
<th>NarrativeQA F1↑</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="5">Training-free Methods</td>
</tr>
<tr>
<td>VANILLA</td>
<td>21.89</td>
<td>38.80</td>
<td>18.09</td>
<td>26.26</td>
</tr>
<tr>
<td>RAG</td>
<td>50.13</td>
<td>56.60</td>
<td>21.17</td>
<td>42.63</td>
</tr>
<tr>
<td>MemGPT</td>
<td>18.24</td>
<td>23.00</td>
<td>8.39</td>
<td>16.54</td>
</tr>
<tr>
<td>MemoryBank</td>
<td>16.90</td>
<td>26.20</td>
<td>9.65</td>
<td>17.58</td>
</tr>
<tr>
<td>A-Mem</td>
<td>30.46</td>
<td>61.30</td>
<td>25.18</td>
<td>38.98</td>
</tr>
<tr>
<td>Mem0</td>
<td>31.96</td>
<td>53.60</td>
<td>27.63</td>
<td>37.73</td>
</tr>
<tr>
<td>MemoryOS</td>
<td>26.86</td>
<td>46.80</td>
<td>23.45</td>
<td>32.37</td>
</tr>
<tr>
<td>LightMem</td>
<td>38.62</td>
<td>63.10</td>
<td>16.78</td>
<td>39.50</td>
</tr>
<tr>
<td>GAM</td>
<td>52.98</td>
<td>61.80</td>
<td>28.32</td>
<td>47.70</td>
</tr>
<tr>
<td colspan="5">Trained Methods</td>
</tr>
<tr>
<td>MEM1</td>
<td>55.36</td>
<td>19.00</td>
<td>13.49</td>
<td>29.28</td>
</tr>
<tr>
<td>Mem-α</td>
<td>58.80</td>
<td>52.00</td>
<td>28.56</td>
<td>46.45</td>
</tr>
<tr>
<td>Mem-T</td>
<td>66.35</td>
<td>65.80</td>
<td>30.29</td>
<td>54.15</td>
</tr>
</tbody>
</table>

Key observations: Mem-T achieves an average score of 54.15 across the three OOD benchmarks, outperforming the next best baseline (GAM at 47.70) by 6.45 percentage points, and outperforms all baselines on every individual benchmark. This confirms that the memory management skills learned by MoT-GRPO generalize very well to unseen out-of-domain tasks.

In terms of efficiency, Mem-T lies on the favorable accuracy-efficiency Pareto frontier for both datasets, as shown below:

![Figure 3 | The comparison of the performance and inference cost on the LoCoMo dataset. Different shapes of the scatter points represent various types of baselines.](images/3.jpg)
*该图像是图表，展示了在LoCoMo数据集上不同方法的F1得分与推理成本的比较。图中的散点代表了各种基线方法，各种形状的散点对应不同的基线。红色虚线表示Pareto前沿，体现了准确性与效率之间的权衡。*

![Figure 4 | The comparison of the performance and inference cost on the HotpotQA dataset. Different shapes of the scatter points represent various types of baselines.](images/4.jpg)
*该图像是图表，展示了在 HotpotQA 数据集上各种方法的 F1 分数与推理成本的比较。不同形状的散点代表了不同类型的基线方法，Pareto 前沿以红星标出，体现了准确性与效率的权衡关系。*

Compared to GAM, Mem-T reduces inference tokens per query by ~24.45% while achieving higher accuracy, so it is both more accurate and more efficient than prior methods.

## 6.2. Ablation Studies
The ablation study results verifying the contribution of each component are shown in Table 4 below:
The following are the results from Table 4 of the original paper:

<table>
<thead>
<tr>
<th>Method</th>
<th>Single</th>
<th>Multi</th>
<th>Temporal</th>
<th>Open</th>
<th>Overall</th>
</tr>
</thead>
<tbody>
<tr>
<td>Vanilla Mem-T (full)</td>
<td>63.75</td>
<td>45.09</td>
<td>65.13</td>
<td>32.97</td>
<td>58.65</td>
</tr>
<tr>
<td colspan="6">Ablation of Memory Modules</td>
</tr>
<tr>
<td>w/o $M_{\mathrm{work}}$</td>
<td>63.24</td>
<td>43.42</td>
<td>63.38</td>
<td>30.90</td>
<td>57.59</td>
</tr>
<tr>
<td>w/o $\mathcal{M}_{\mathrm{fact}}$</td>
<td>60.80</td>
<td>40.10</td>
<td>64.23</td>
<td>22.39</td>
<td>55.25</td>
</tr>
<tr>
<td>w/o $M_{\mathrm{exp}}$</td>
<td>61.94</td>
<td>43.96</td>
<td>62.64</td>
<td>27.42</td>
<td>56.60</td>
</tr>
<tr>
<td>w/o $M_{\mathrm{raw}}$</td>
<td>62.19</td>
<td>42.84</td>
<td>62.41</td>
<td>29.38</td>
<td>56.61</td>
</tr>
<tr>
<td colspan="6">Ablation of MoT-GRPO</td>
</tr>
<tr>
<td>w/o Retr. Opt.</td>
<td>57.91</td>
<td>43.85</td>
<td>56.69</td>
<td>30.73</td>
<td>53.37</td>
</tr>
<tr>
<td>w/o Cons. Opt.</td>
<td>61.41</td>
<td>41.15</td>
<td>61.17</td>
<td>25.24</td>
<td>55.36</td>
</tr>
<tr>
<td>w/o $A_{\mathrm{intra}}$</td>
<td>62.08</td>
<td>43.08</td>
<td>63.52</td>
<td>31.53</td>
<td>56.95</td>
</tr>
<tr>
<td>w/o $A_{\mathrm{inter}}$</td>
<td>58.33</td>
<td>43.52</td>
<td>59.58</td>
<td>30.59</td>
<td>54.09</td>
</tr>
</tbody>
</table>

Key results:
1. **Memory Modules**: Removing any memory module reduces performance. Factual memory is the most critical, removing it causes a 3.4 F1 drop, which aligns with the fact that most memory tasks rely heavily on factual memory. All four modules contribute to performance.
2. **MoT-GRPO Components**: Removing retrieval optimization causes the largest drop of 5.28 F1, removing construction optimization causes a 3.29 F1 drop, so both components are critical, with retrieval optimization being the biggest contributor.
3. **Advantage Terms**: Removing inter-tree advantage causes a larger drop (4.56 F1) than removing intra-tree advantage (1.7 F1), so both terms contribute, and combining both gives the best performance.

## 6.3. Parameter Sensitivity Analysis
The authors analyze the effect of core hyperparameters:
1. **Maximum retrieval steps**: Increasing steps from 2 to 6 increases F1 from 53.45 to 58.65, but further increasing to 10 gives less than 0.5% gain while more than doubling token consumption. 6 steps is the optimal trade-off.
2. **Number of operation trees $G$**: Increasing $G$ from 1 to 3 gives a large F1 gain (from 54.2 to 58.65 on LoCoMo), but further increasing to 5 gives only 0.35 gain while increasing compute by 67%, so $G=3$ is optimal.
3. **Number of expansion nodes per round**: Increasing from 1 to 3 gives large gains, but further increasing beyond 3 gives diminishing returns and higher compute, so 3 nodes is optimal.

   The authors' default hyperparameter choices are well-optimized for the trade-off between performance and efficiency.

# 7. Conclusion & Reflections
## 7.1. Conclusion Summary
This paper introduces Mem-T, a fully autonomous hierarchical memory agent, and MoT-GRPO, a novel reinforcement learning training paradigm for long-horizon memory agents. MoT-GRPO solves the core problems of sparse rewards and temporal credit assignment by using memory operation trees to backpropagate sparse terminal rewards into dense step-wise supervision, and uses hindsight credit assignment to attribute retrieval rewards back to earlier memory construction steps, enabling joint optimization of all stages of memory management. Extensive experiments across 4 benchmarks show Mem-T achieves state-of-the-art performance, with up to 14.92% F1 improvement over prior methods, while being more token-efficient (reducing inference tokens by ~24.45% compared to prior SOTA GAM) and generalizing well across out-of-domain tasks and different LLM backbones. This work represents a paradigm shift from heuristic-based fixed memory systems to fully learnable, attribution-centric memory management for autonomous agents, paving the way for open-ended lifelong learning agents.

## 7.2. Limitations & Future Work
The authors do not explicitly state major limitations, but implicit future directions suggested by this work are:
1. Extending Mem-T to open-ended lifelong learning settings, where the agent continuously acquires new memory over very long periods, to test whether the framework scales to lifelong learning.
2. Exploring scaling laws for Mem-T: testing how performance improves as the base LLM size increases, and whether the benefits of MoT-GRPO persist for very large models.
3. Applying the MoT-GRPO credit assignment framework to other long-horizon agent tasks beyond memory management, such as tool use, web navigation, and deep research, where sparse reward and credit assignment are also core problems.

## 7.3. Personal Insights & Critique
This work makes a highly valuable contribution to the field of LLM agents by addressing a core, understudied problem: reward sparsity in training memory agents for long-horizon tasks. The idea of using memory operation trees to densify rewards is intuitive and effective, and hindsight credit assignment for memory construction is a clever solution to the problem of assigning credit to steps that occur hundreds of steps before the final reward.

A key strength of this work is that it provides a complete, end-to-end framework that covers all stages of the memory lifecycle, unlike most prior work that only covers one or two stages. The empirical results are very compelling, showing large gains over prior SOTA on both in-domain and out-of-domain benchmarks, and the method is also more inference-efficient, which is a major practical advantage for real-world agent applications.

Potential areas for future improvement:
1. The current framework uses ground-truth evidence for the evidence alignment gate; while it works without ground-truth via the retrieval trace gate, future work could explore how to improve credit assignment further in fully unsupervised settings without any labeled ground-truth evidence, which would be useful for open-ended continuous interaction.
2. Training with multiple memory operation trees per query increases training computational cost, though inference cost is lower than prior methods. Future work could explore efficient tree search methods to reduce training compute while retaining the benefits of dense rewards.
3. The method could be extended to collaborative multi-agent settings, where each agent maintains its own memory and shares memory with other agents, which is an important emerging area for multi-agent AI.

   Overall, this is a high-quality, impactful piece of research that advances the state of the art in memory agents, and the core idea of tree-based reward densification can be applied to many other long-horizon agent tasks beyond memory management.