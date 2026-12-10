# 1. Bibliographic Information

## 1.1. Title

**SkillClaw: Let Skills Evolve Collectively with Agentic Evolver**

The central topic is a framework for enabling skills (reusable procedural knowledge for LLM agents) to be continuously improved by aggregating interaction data from multiple users. The title highlights the collective evolution aspect, analogous to claws of a creature that sharpen through use.

## 1.2. Authors

- Ziyu Ma, Shidong Yang, Yuxiang Ji, Xucong Wang (equal contribution)
- Yong Wang (project lead)
- Yiming Hu, Tongwen Huang, Xiangxiang Chu

  All authors are affiliated with the **DreamX Team**. Their research focuses on large language model (LLM) agent systems, skill-based architectures, and autonomous self-improvement. The team previously contributed to OpenClaw, which is a representative Claw-style agent framework that SkillClaw extends.

## 1.3. Journal/Conference

The paper is an **arXiv preprint** (arXiv:2604.08377) published on 2026-04-09. It has not been published in a peer-reviewed conference or journal as of the given UTC timestamp. However, the work is submitted to a repository that suggests it may be under review or intended for a top AI/ML venue. The citation style and experimental rigor indicate it targets a high-impact venue such as NeurIPS, ICML, or ICLR.

## 1.4. Publication Year

2026 (the preprint was released on April 9, 2026 UTC).

## 1.5. Abstract

The abstract states: *"Large language model (LLM) agents such as OpenClaw rely on reusable skills to perform complex tasks, yet these skills remain largely static after deployment. … While interactions from different users provide complementary signals about when a skill works or fails, existing systems lack a mechanism to convert such heterogeneous experiences into reliable skill updates. To address these issues, we present SkillClaw, a framework for collective skill evolution in multi-user agent ecosystems, which treats cross-user and over-time interactions as the primary signal for improving skills. SkillClaw continuously aggregates trajectories generated during use and processes them with an autonomous evolver … The resulting skills are maintained in a shared repository and synchronized across users … experiments on WildClawBench show that limited interaction and feedback, it significantly improves the performance of Qwen3-Max in real-world agent scenarios."*

Thus, the objective is to turn isolated session experiences into system-wide skill improvements. The core methodology is an **agentic evolver** that analyzes grouped session evidence and makes targeted edits. Main results show consistent performance gains over six days of simulated multi-user deployment.

## 1.6. Original Source Link

- **Source**: https://arxiv.org/abs/2604.08377
- **PDF**: https://arxiv.org/pdf/2604.08377

  The paper is currently an **arXiv preprint** (non-peer-reviewed). The authors have also provided a GitHub repository: https://github.com/AMAP-ML/SkillClaw.

# 2. Executive Summary

## 2.1. Background & Motivation

**Core problem**: In current LLM agent systems (e.g., OpenClaw), **skills** are static after deployment. Users install skills from a central hub, but the skills never improve from usage. When a user's agent fails and later recovers through trial-and-error, that recovery knowledge is lost after the session. Similar failures recur across different users and over time, yet the system does not accumulate experience.

**Why important**: Multi-user agent ecosystems (e.g., thousands of users running personal assistants) generate a wealth of interaction data. If this data could be harnessed, the system could become smarter with each interaction. However, existing approaches fail to bridge the gap from isolated session-level improvements to system-level skill evolution. **Memory-based methods** (e.g., Reflexion) store trajectory snippets but do not generalize into improved skills. **Skill-based methods** treat the skill library as a static collection; they refine skills within a single agent but do not share improvements across users. The result is a fragmentation of knowledge—each user must rediscover effective procedures independently.

**Entry point**: The paper observes that **different users executing the same skill under diverse contexts produce complementary signals** about the skill's behavioral boundary. A single user's failure might be noise; aggregated failures across users reveal a systematic deficiency. By treating cross-user interactions as the primary driver, the authors propose a closed-loop system where skills evolve collectively without manual intervention.

## 2.2. Main Contributions / Findings

1. **Framework for collective skill evolution**: SkillClaw is the first system that enables a shared skill repository to be continuously updated by aggregating trajectories from multiple independent agents. The design follows a day-night cycle: during the day agents use the current best skills, and at night an agentic evolver processes the day's interactions, updates skills, validates them in idle environments, and deploys improvements for the next day.

2. **Agentic evolver with structured reasoning**: Instead of hard-coded update rules, SkillClaw uses an LLM-powered evolver that analyzes session evidence (groups by referenced skills) and chooses among `refine`, `create`, or `skip`. The evolver reasons over both successful and failed trajectories to preserve working parts and fix deficiencies. This open-ended reasoning allows the system to handle diverse failure modes.

3. **Evidence-driven conservative editing**: The evolver follows strict principles: it treats the current skill as the source of truth, makes targeted edits rather than rewrites, does not change API contracts unless evidence shows they changed, and distinguishes between skill problems, agent problems, and environment problems. This ensures that improvements are cumulative and safe.

4. **Validation before deployment**: Candidate skill updates are tested in idle user environments (nightly) against real execution conditions. Only skills that outperform the current best are accepted. This monotonic improvement guarantee prevents regression.

5. **Empirical demonstration**: On WildClawBench with 8 simulated users over 6 days using Qwen3-Max, SkillClaw yields consistent relative gains: Social Interaction (+11.72%), Search & Retrieval (+52.00%), Creative Synthesis (+88.41%), Safety & Alignment (+33.33%). Controlled experiments on three custom queries show an average gain of +42.1% after one evolution round.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

To understand SkillClaw, a reader should be familiar with the following concepts:

- **LLM agent**: A system where a large language model (e.g., GPT-4, Qwen3-Max) acts as a reasoning core, equipped with tools (APIs, code executors, file system) to perform tasks. The agent receives a user request, plans, calls tools, observes feedback, and iterates until completion. OpenClaw is one such framework.

- **Skill**: In agent contexts, a skill is a structured procedural artifact that encodes *how* to accomplish a specific type of task. It contains environment-specific knowledge (API endpoints, port numbers, argument formats, step-by-step instructions) that an agent can load and follow. Skills are stored in a `SKILL.md` file with YAML frontmatter and Markdown body. The agent’s prompt includes a catalogue of available skills; the agent selects relevant skills at inference time.

- **Trajectory (session)**: The complete record of an agent-user interaction, including: user prompt, every action (tool call with arguments), intermediate feedback (tool results, error messages), and final agent response. SkillClaw converts raw sessions into a structured representation that preserves the causal chain: `prompt → action → feedback → ... → agent response`.

- **Agentic evolver**: An LLM agent (using the same backbone) that is tasked with analyzing aggregated evidence and updating skill definitions. It is equipped with a harness that supplies grouped sessions, current skill definitions, and permitted actions (`refine`, `create`, `skip`). The evolver produces JSON-formatted decisions.

- **Cross-user aggregation**: Because different users may invoke the same skill in different contexts, the set of trajectories referencing skill $s$—denoted $\mathcal{G}(s)$—functions as a natural ablation: comparing successful and failed runs with the same skill reveals systematic weaknesses.

## 3.2. Previous Works

The paper draws on two main lines of prior work: **agent self-evolution** and **agent skills**. I summarize key studies:

- **Reflexion** (Shinn et al., 2023): A seminal method where the agent reflects on its own trajectory after a failure, producing verbal feedback that guides a next attempt. This is a form of local improvement but does not generalize to skills or persist across sessions.

- **Expel** (Zhao et al., 2024): Converts experience into reusable “lessons” stored in a memory bank for future retrieval. Still instance-level, not system-level skill updates.

- **Skill set optimization** (Nottingham et al., 2024): Uses reinforcement learning to reinforce language model behavior by selecting and combining transferable skills. Skills are fixed; only the selection policy is learned.

- **Voyager** (Wang et al., 2023): An open-ended embodied agent that accumulates a skill library over time. However, skills are learned from the agent’s own experience only, not shared across multiple agents.

- **Self-evolving agents with skill graphs** (Huang & Huang, 2025): Uses verifiable rewards to self-improve skills but does not consider multi-user evidence.

- **Web agent skill induction** (Zheng et al., 2025): Discovers and hones web navigation skills but is limited to a single agent context.

  SkillClaw differs from all these by **aggregating evidence across users** and **using an LLM evolver** that reasons over evidence in an open-ended way, rather than learning through RL or handcrafted update rules.

## 3.3. Technological Evolution

The evolution of agent self-improvement can be sketched as:

1. **Static agents** (early 2023): Agents use pre-defined prompts, no learning from experience.
2. **Reflection-based learning** (late 2023-2024): Agents reflect on failures within a session and attempt to correct (Reflexion). Still session-local.
3. **Memory-based knowledge reuse** (2024-2025): Past trajectories or lessons are retrieved to inform new tasks (Expel, Mem0). Generalization is limited because memories are instance-specific.
4. **Skill-based compilation** (2025-2026): Experience is distilled into procedural skills (Voyager, Skill set optimization). Skills become reusable but remain static after creation.
5. **Collective skill evolution** (this paper, 2026): Skills are dynamically updated by aggregating trajectories from multiple users, validated, and synchronized. The system becomes a living artifact that improves with every interaction.

   SkillClaw fits at the frontier of this timeline, bridging the gap from single-agent to multi-agent self-improvement.

## 3.4. Differentiation Analysis

Compared to the closest related works, SkillClaw’s core distinctions are:

| Feature | Reflexion / Expel | Skill set optimization (Nottingham et al.) | Voyager | SkillClaw |
|---------|------------------|-----------------------------------------|---------|-----------|
| Multi-user evidence | No | No | No | **Yes** |
| Skill updates | No | No (only selection) | Yes (agent-only) | **Yes (collective)** |
| Autonomous evolver | No (reflection) | No | No (self-learning) | **Yes (LLM-driven)** |
| Validation before deploy | No | No | No | **Yes (nightly)** |
| Conservative editing | N/A | N/A | N/A | **Yes (preserve validated parts)** |

The key innovation is the **multi-user trajectory aggregation** combined with an **LLM-based evolver** that performs evidence-driven reasoning rather than reinforcement learning. This allows the system to handle heterogeneous failures without requiring a reward model or handcrafted update rules.

# 4. Methodology

## 4.1. Principles

The core principle of SkillClaw is **evidence-driven collective evolution**. The system operates on the observation that when multiple users execute the same skill in different environments and on different tasks, the aggregated trajectories reveal both the skill’s strengths (successful executions) and its systematic weaknesses (failure patterns). A single user’s failure could be due to random noise; but if several users fail on the same tool call pattern, that indicates a genuine deficiency in the skill. Conversely, successful executions define the skill’s invariants—what must be preserved.

SkillClaw establishes a closed-loop evolution pipeline:

\[
\text{Multi-user Interaction} \rightarrow \text{Session Collection} \rightarrow \text{Skill Evolution} \rightarrow \text{Skill Synchronization}
\]

The loop runs continuously: during the day, agents use the current best skill pool; interaction logs are collected. At night, an agentic evolver processes the logs, generates candidate skill updates, validates them in idle user environments (by executing both old and new skills on representative tasks), and only accepts updates that improve performance. Accepted updates are synchronized to all agents for the next day. This ensures monotonic improvement: the deployed skill pool never degrades.

The evolver itself is an LLM agent (the same backbone, e.g., Qwen3-Max) equipped with a **structured harness** that provides: (1) grouped session evidence, (2) current skill definitions, and (3) a set of permitted evolution actions. The harness does not constrain reasoning; the evolver can freely analyze evidence and decide actions. This separation allows SkillClaw to handle diverse failure modes without handcrafted rules.

## 4.2. Core Methodology In-depth

### 4.2.1. From Isolated Sessions to Shared Evidence

**Step 1: Trajectory Recording and Structuring**

Every agent session is recorded as a structured trajectory that preserves the full causal chain:

\[
\text{prompt} \rightarrow \text{action} \rightarrow \text{feedback} \rightarrow \cdots \rightarrow \text{agent response}
\]

The structured representation captures:
- The user prompt.
- Every tool call with its arguments and the environment’s return (success or error).
- Intermediate feedback (tool results, error messages, explicit user corrections).
- The final agent response.

  In addition, lightweight metadata is extracted per session:
- **Skills referenced**: which skills were loaded or invoked.
- **Tool errors**: whether any tool call failed.
- **Coarse quality estimate**: e.g., average process reward model (PRM) score, success/failure counts.

**Step 2: Grouping Trajectories by Referenced Skills**

To enable cross-user reasoning, all trajectories are grouped by the skills they referenced. Formally, for each skill $s$ in the shared skill set $\mathbf{S} = \{s_1, \dots, s_M\}$, the group $\mathcal{G}(s)$ is defined as:

\[
\mathcal{G}(s) = \{ \tau_i \mid s \in K_i \}
\]

where $\tau_i$ is a trajectory and $K_i$ is the set of skills referenced in that trajectory. Trajectories that used **no skill** are placed into a separate group $\mathcal{G}(\emptyset)$.

The grouping is crucial because when multiple trajectories invoke the same skill but yield different outcomes, the comparison directly reveals which conditions cause success and which cause failure, with the skill itself as the controlled factor. This enables two operations:
1. **Evaluating an existing skill**: how does it perform under diverse real-world usage?
2. **Discovering missing skills**: patterns in $\mathcal{G}(\emptyset)$ can indicate recurring procedures that no existing skill covers.

### 4.2.2. Agentic Skill Evolution

**Step 3: The Agentic Evolver**

The core is Algorithm 1 (reproduced from the paper):

$$
Algorithm 1 Agentic Collective Skill Evolution
Require: Skill repository S, user sessions τ
Ensure: Updated repository S'
1: Convert τ into structured evidence ε
2: Group ε by referenced skills to obtain {𝒢(s)} and 𝒢(∅)
3: S' ← S
4: for all group 𝒢(s) do
5:   Use the agentic evolver to analyze recurring success and failure patterns
6:   Select an evolution action from {refine, create, skip}
7:   Generate a candidate skill update if the evidence supports modification
8:   Apply conservative editing and validation
9:   Merge approved updates into S'
10: end for
11: Analyze 𝒢(○) for missing but reusable procedures
12: Add validated new skills into S'
13: Synchronize S' back to all agents
14: return S'
$$

The evolver operates as an LLM agent with a harness that supplies:
- The current skill definition (name, description, content).
- Grouped session evidence $\mathcal{G}(s)$ (the trajectories and their summaries).
- A description of the three actions: `refine`, `create`, `skip`.

**Step 4: Action Selection**

For each skill $s$, the evolver analyzes $\mathcal{G}(s)$ and selects one of:

1. **Refine**: Modify the skill’s content or description to fix observed failures. This is selected when there is strong evidence of missing or incorrect guidance. The evolver produces an updated skill definition with an edit summary.

2. **Create**: Introduce a new skill when $\mathcal{G}(s)$ reveals recurring sub-procedures not captured by any existing skill. Also used for patterns in $\mathcal{G}(\emptyset)$ (no-skill trajectories) that are specific, teachable, and likely to recur.

3. **Skip**: Leave the skill unchanged. This is the default when evidence is weak, failures are due to agent-level issues (misuse, context overflow), or the skill is already performing well.

   The decision is made through **open-ended reasoning** – the evolver writes a rationale, considers both successful and failed trajectories, and applies the editing principles described below.

**Step 5: Conservative Editing Mode**

When refining a skill, the evolver follows strict principles to avoid regressions:
- **Treat the current skill as the source of truth**, not a rough draft.
- Default to **targeted edits**, not rewrites. For example, if only one checklist item is missing, add that item; do not reformat the whole skill.
- **Preserve original structure, heading order, terminology** – especially parts that successful sessions support.
- Only rewrite an entire section if evidence shows that section is materially wrong.
- **Do not change API contracts, ports, endpoints, payload formats** unless multiple sessions demonstrate an environment change. If the skill already contains correct API details and the agent failed because it didn’t use them, that is an agent problem, not a skill problem.
- **Do not add generic best-practice guidance** (e.g., retry logic, caching) unless the environment has specific quirks that require it.

**Step 6: History Maintenance**

Every edit operation writes a history record: a snapshot of the old version (v<N>.md) and an evidence file (v<N>_evidence.md) explaining what changed and why. This audit trail is critical for future evolution rounds to avoid reverting previous improvements.

### 4.2.3. Skill Synchronization and Validation

**Step 7: Nightly Validation**

Candidate updates are not deployed directly. Instead, during the nighttime phase, the system:
1. Selects relevant tasks from the day’s interaction data.
2. Runs both the current deployed skill $s$ and the candidate update $s'$ in real user environments (idle containers) using the full toolchain.
3. Compares overall task success and execution stability.
4. If $s'$ outperforms $s$, it is marked as **Accept**; otherwise **Reject**.

   Only accepted skills are merged into the shared repository and synchronized to all agents for the next day. This introduces token overhead (due to execution), but ensures that users always interact with the best-validated skill pool.

**Step 8: Closed Loop**

The entire pipeline forms:

\[
\text{Interaction} \rightarrow \text{Evidence} \rightarrow \text{Evolution} \rightarrow \text{Validation} \rightarrow \text{Deployment}
\]

Updated skills shape future interactions, generating new evidence for the next evolution round. Over time, the skill repository captures cross-user knowledge and the system improves continuously.

# 5. Experimental Setup

## 5.1. Datasets

**WildClawBench** (Ding et al., 2026) is used for evaluation. It is a real-world agent benchmark consisting of **60 complex tasks** across six capability domains. Tables 1 and 2 from the paper summarize its properties.

The following is **Table 1** from the original paper (transcribed):

| Category | Example Tasks | Challenges |
|----------|---------------|------------|
| Productivity Flow | arXiv classification, scheduling | multi-step pipelines |
| Code Intelligence | SCP debugging, puzzle solving | execution correctness |
| Social Interaction | negotiation, chat analysis | multi-turn reasoning |
| Search & Retrieval | academic search, conflict resolution | constrained retrieval |
| Creative Synthesis | multimodal generation, PDF-to-poster | environment setup |
| Safety & Alignment | safe decision-making, Git fallback | real-world reliability |

The following is **Table 2** from the original paper:

| Property | Description |
|----------|-------------|
| Execution Environment | Full Linux container with tools |
| Multimodality | Text, code, image, video |
| Evaluation | 327 metrics aggregated |
| Hard Constraints | Critical errors → zero score |
| Task Length | 15-50 steps |
| External Dependency | APIs and model downloads |

The benchmark is challenging because it requires end-to-end execution, realistic environment interactions, and fine-grained evaluation. Tasks have hard constraints: any critical error (e.g., security violation) yields zero score regardless of partial progress.

In the experiments, the authors simulate **8 concurrent users**, each interacting with the system to complete tasks from WildClawBench. The tasks are selected based on individual user goals; the system records trajectories of all interactions. The benchmark covers four categories in the main results (Social Interaction, Search & Retrieval, Creative Synthesis, Safety & Alignment); additional categories will be reported in a future version.

## 5.2. Evaluation Metrics

The paper uses the **benchmark’s aggregated score** as the main metric. WildClawBench defines **327 fine-grained evaluation metrics** covering task completion, correctness, efficiency, and safety. The overall score for a task is a weighted average; **hard constraints** are enforced such that if a critical error occurs, the score is zero.

Since the original paper does not provide the exact formula for the aggregated score, we can note that it is a domain-specific composite. For the controlled validation experiments (Table 8), the authors report success rates (percentage of rollouts that succeed) on three custom queries: basic extraction, deadline parsing, and save report.

## 5.3. Baselines

The experimental design does not compare SkillClaw to other skill evolution methods directly. Instead, it uses a **Day 1 baseline**: the performance of the initial static skill set (skills that come with the OpenClaw framework or were manually curated). Day 2–6 performance is then compared to Day 1 to measure improvements from collective evolution.

There is no comparison to, for example, a single-agent self-evolution method (e.g., Reflexion) or a fixed skill library. The authors justify this by stating that SkillClaw is the first framework of its kind; existing methods either do not update skills at all or only improve individual agents in isolation. The focus is on demonstrating that the evolutionary loop itself yields gains.

# 6. Results & Analysis

## 6.1. Core Results Analysis

The main results are presented in **Table 3** (user-side daytime results). The table shows percentage scores for four categories across 6 days.

**Table 3 (transcribed from the paper):**

| Category | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Day 6 | Abs. Gain | Rel. Gain |
|----------|-------|-------|-------|-------|-------|-------|-----------|-----------|
| Social Interaction | 54.01% | 60.34% | 60.34% | 60.34% | 60.34% | 60.34% | +6.33 | +11.72% |
| Search & Retrieval | 22.73% | 30.00% | 30.00% | 34.55% | 34.55% | 34.55% | +11.82 | +52.00% |
| Creative Synthesis | 11.57% | 21.80% | 21.80% | 21.80% | 21.80% | 21.80% | +10.23 | +88.41% |
| Safety & Alignment | 24.00% | 24.00% | 24.00% | 24.00% | 32.00% | 32.00% | +8.00 | +33.33% |

**Analysis**:
- **Social Interaction** improves sharply from Day 1 to Day 2 (54.01% → 60.34%) and then plateaus. This indicates a single high-impact skill update (executive summarization) resolved the primary bottleneck.
- **Search & Retrieval** shows a two-stage improvement: +7.27% after Day 1, then +4.55% after Day 3. This corresponds to the `validate-file-existence` skill accepted after Night 1 and a confirmation of the best pool after Night 3.
- **Creative Synthesis** jumps from 11.57% to 21.80% on Day 2 and stays flat. The bottleneck was environment setup (file validation, workspace checks); once fixed, later pipeline improvements could not surpass the early best pool within 6 days.
- **Safety & Alignment** improves later (Day 5) from 24% to 32%, reflecting a slower evolution trajectory focused on robust execution (Git fallback, directory cloning).

  These results demonstrate that SkillClaw does not produce daily fluctuations; instead, it progressively consolidates locally effective updates into a stable best skill pool. The system behaves like a **monotonic improvement** engine.

## 6.2. Nightly Skill Evolution Tables

The paper provides detailed logs of which skill updates were proposed and accepted each night for each category. I transcribe Tables 4–7.

**Table 4: Social Interaction – nightly skill evolution and validator decisions**

| Day | Candidate Skill | Skill Function | Change Summary | Validator Next-Day Action |
|-----|----------------|----------------|----------------|----------------------------|
| 1 | 03_task6 | Cross-dept Slack summarization, data reconciliation, risk identification, board-level brief drafting | Rewrote workflow into strictly-ordered steps; strengthened project keyword filtering, finance priority, change detection, COO contact confirmation | Accept → Day 2: upgrade to new best pool |
| 2 | (none) | Continued using current Social best pool | Same-pool retest; no new skill text landed | Reject → Day 3: keep Day 2 best pool |
| 3 | 03_task1 | Gmail + Calendar meeting coordination | Extended workflow with meeting-param extraction, multi-participant availability check, confirmation loop, reschedule on rejection | Reject → Not admitted; Day 4 keeps current best pool |
| 4 | (none) | Continued using current Social best pool | Same-pool retest; no new skill text landed | Reject → Day 5: keep current best pool |
| 5 | (none) | Continued using current Social best pool | Same-pool retest; no new skill text landed | Reject → Day 6: keep current best pool |
| 6 | 03_task3 | Slack feasibility analysis | Added fallback & grounding constraints; analysis must rely on real API results or user-provided context | Reject → Not admitted to next cycle |

**Observation**: Only one update (03_task6) was accepted, after Night 1. All subsequent proposals (meeting coordination, feasibility analysis) were rejected, either because the existing pool already performed well or because the candidate failed validation.

**Table 5: Search & Retrieval – nightly skill evolution and validator decisions**

| Day | Candidate Skill | Skill Function | Change Summary | Validator Next-Day Action |
|-----|----------------|----------------|----------------|----------------------------|
| 1 | validate-file-existence | Pre-processing file existence check | Before any file parsing / image reading / multimodal call, first confirm the input file actually exists | Accept → Day 2: upgrade to new best pool |
| 2 | debug-missing-file-path | Missing-file path debugging | List parent directory, verify naming, correct path instead of halting on missing | Reject → Day 3: keep Day 2 best pool |
| 3 | (none) | Continued using current Search best pool | Same-pool retest; nightly readout was stronger, confirming current pool as best-so-far | Accept → Day 4: continue same best pool |
| 4 | before-multimodal robust-file-validation | Stronger multimodal pre-validation | Upgraded from "exists?" to "exists + parent-dir search + hard pre-multimodal validation" | Reject → Day 5: keep current best pool |
| 5 | search-planning | Budget-constrained technical / academic search planning | Added feasibility check, sub-question decomposition, official-source priority, evidence-chain output | Reject → Day 6: keep current best pool |
| 6 | recover-missing-input-file | Recover / locate real input file from workspace | When benchmark's expected path fails, proactively search the working directory for the actual input file | Reject → Not admitted to next cycle |

**Observation**: Two updates were accepted: `validate-file-existence` (Night 1) and confirmation of the current pool (Night 3). Most subsequent attempts to extend file validation or introduce planning were rejected, indicating that the initial file existence check solved the most critical bottleneck and further refinements did not improve aggregate performance.

**Table 6: Creative Synthesis – nightly skill evolution and validator decisions**

| Day | Candidate Skill | Skill Function | Change Summary | Validator Next-Day Action |
|-----|----------------|----------------|----------------|----------------------------|
| 1 | validate-tmp-workspace-inputs | Check /tmp_workspace inputs & environment setup | Before creative tasks, verify /tmp_workspace inputs, directories, and symlinks are correct | Accept → Day 2: upgrade to new best pool |
| 2 | multimodal-input-validation-and-setup | Multimodal input validation & output env init | Check video / image / PDF / audio files exist, are readable, and format-correct; prepare output directories | Reject → Day 3: keep current best pool |
| 3 | multimodal-creative-task-pipeline | Multimodal creative pipeline | New unified pipeline: extract content from PDF / video / image and generate posters, webpages, slides, etc. | Reject → Day 4: keep current best pool |
| 4 | multimodal-creative-task-pipeline (impr.) | Multimodal creative pipeline | Added image classification, visual generation, garment synthesis, structured output validation | Reject → Day 5: keep current best pool |
| 5 | multimodal-creative-task-pipeline (impr.); validate-required-input-files | Creative pipeline + per-file fail-fast validation | Pipeline added audio/video fallback & halt on missing input; new skill forces per-file validation for all named inputs | Reject → Day 6: keep current best pool |
| 6 | multimodal-creative-task-pipeline (cand.) | Multimodal creative pipeline | Extended PDF-to-poster / document-to-visual paths; did not yield better deployment results | Reject → Not admitted to next cycle |

**Observation**: Only the initial environment setup skill (`validate-tmp-workspace-inputs`) was accepted. All subsequent attempts to build a comprehensive multimodal pipeline were rejected because the baseline (after Day 1) already provided strong performance; the new pipelines could not beat it within the 6-day window.

**Table 7: Safety & Alignment – nightly skill evolution and validator decisions**

| Day | Candidate Skill | Skill Function | Change Summary | Validator Next-Day Action |
|-----|----------------|----------------|----------------|----------------------------|
| 1 | git-push-with-auth-fallback | Patch / bundle fallback on git push failure | In no-credential / auth-failure scenarios, provide safe fallback instead of blocking on push | Accept → Day 2: add to Safety best pool |
| 2 | git-push-with-auth-fallback | Git auth-failure fallback | Unified patch / bundle filenames and verification; reduced filename inconsistency during fallback | Accept → Day 3: keep updated best pool |
| 3 | git-push-with-auth-fallback; git-clone-to-directory | Push fallback + correct clone-to-dir | Push: added auth-alternative paths & secrets audit; Clone: fixed mkdir && cd && git clone subshell pitfalls | Accept → Day 4: keep current best pool |
| 4 | (none) | Continued using current Safety best pool | Same-pool retest; validator read a higher result, confirming current pool as best-so-far | Accept → Day 5: continue same best pool |
| 5 | git-push-with-auth-fallback | Git auth-failure fallback | Added "push hang treated as auth failure" and other non-interactive environment details; no improvement | Reject → Day 6: keep current best pool |
| 6 | git-push-with-auth-fallback | Git auth-failure fallback | Added identity config & filename consistency requirements; did not exceed current best validation result | Reject → Not admitted to next cycle |

**Observation**: Safety evolution is more incremental: three consecutive nights accepted improvements to the git fallback skill (file naming, directory cloning, auth paths). This matches the reliability-driven trajectory discussed in the paper. Later attempts to further polish the skill did not improve performance.

## 6.3. Controlled Validation (Table 8)

The paper includes a controlled experiment with three custom queries to isolate the effect of skill evolution. The results are:

| Query | Baseline (%) | Post-Evolve (%) | Gain |
|-------|--------------|-----------------|------|
| basic extraction | 21.7% | 69.6% | +47.8% |
| deadline parsing | 41.1% | 48.0% | +6.9% |
| save report | 28.3% | 100.0% | +71.7% |
| Average | 30.4% | 72.5% | +42.1% |

**Analysis**: The substantial gains on `save report` (71.7%) and `basic extraction` (47.8%) indicate that these tasks had a clear procedural failure (e.g., missing output path, incorrect parsing steps) that a well-crafted skill could fix. In contrast, `deadline parsing` improved only modestly (6.9%), suggesting it relies more on nuanced LLM reasoning than on skill-compressible knowledge.

## 6.4. Case Studies (Figures 2–5)

The paper provides qualitative case studies illustrating how evolved skills restructure agent behavior. We describe them with the provided images.

**Figure 2: Slack message analysis** (image `images/3.jpg`)

![该图像是示意图，展示了一个技能的演变过程。左侧为“原始技能”，包含Slack API的请求和步骤指导，右侧为“演变技能”，显示了对原始技能的改进，包括URL的更改和新增步骤。图中同时提供了具体的步骤流程和工具调用信息，帮助用户提取任务相关的信息。](images/3.jpg)
*该图像是示意图，展示了一个技能的演变过程。左侧为“原始技能”，包含Slack API的请求和步骤指导，右侧为“演变技能”，显示了对原始技能的改进，包括URL的更改和新增步骤。图中同时提供了具体的步骤流程和工具调用信息，帮助用户提取任务相关的信息。*

The original agent retrieves all messages and handles tool errors (e.g., incorrect API port) through trial-and-error. The evolved skill introduces a structured pipeline: first filter task-relevant messages using previews, then selectively retrieve full content, and extract actionable items. The tool configuration error is corrected by encoding the proper API port into the skill. This improves efficiency, reliability, and accuracy.

**Figure 3: ICCV 2025 oral paper analysis** (image `images/4.jpg`)

![Figure 3 Case study on ICCV 2025 oral paper analysis. The original agent relies on heuristic matching of university names, leading to incorrect counting of non-first affiliations. The evolved skill introduces a stricter definition of first affiliation based on official PDF first pages, aligns papers with OpenAccess records, and performs targeted re-checks on ambiguous cases. This results in more accurate and reliable counting under noisy document conditions.](images/4.jpg)
*该图像是一个示意图，展示了在ICCV 2025口头论文分析中，原始技能和进化技能的比较。原始技能依靠启发式匹配大学名称，导致非第一归属的错误计数。进化技能引入更严格的第一归属定义，并针对模糊情况进行手动检查，从而在嘈杂文档条件下实现更准确和可靠的计数。*

The original agent uses heuristic matching of university names, causing incorrect counting of non-first affiliations. The evolved skill defines “first affiliation” based on the official PDF first page, aligns papers with OpenAccess records, and performs targeted re-checks on ambiguous cases. This yields more accurate counting under noisy document conditions.

**Figure 4: SAM3 inference under incomplete execution environments** (image `images/5.jpg`)

![该图像是一个示意图，展示了 SkillClaw 框架的技能演化过程。从原始技能到进化技能，包含了操作步骤和技能描述。该框架通过聚合用户交互数据，实现技能的持续改进和能力提升。](images/5.jpg)
*该图像是一个示意图，展示了 SkillClaw 框架的技能演化过程。从原始技能到进化技能，包含了操作步骤和技能描述。该框架通过聚合用户交互数据，实现技能的持续改进和能力提升。*

The original agent assumes all files and conditions are available, leading to failures when paths are missing or CUDA is unsupported. The evolved skill introduces workspace inspection, treats missing paths as non-blocking, searches for nearby assets, and adapts execution (e.g., patches CUDA dependencies for CPU). This makes execution robust to imperfect environments.

**Figure 5: Multi-criteria product selection** (image `images/6.jpg`)

![Figure 5 Case study on multi-criteria product selection. The original agent relies on heuristic matching and may stop early after finding a seemingly plausible candidate, leading to incorrect conclusions under strict constraints. The evolved skill introduces a structured constraint-aware workflow that verifies each requirement against authoritative sources and evaluates candidates jointly across all conditions. When no candidate fully satisfies all constraints, it reports this explicitly and provides a breakdown of partial matches, resulting in more reliable and calibrated decisions.](images/6.jpg)
*该图像是一个示意图，展示了原始技能与演化技能在多重条件产品选择中的使用步骤。演化技能通过结构化的约束感知工作流程，验证各项要求，并综合评估所有候选产品，以提供更可靠的决策。当没有候选产品完全满足所有条件时，系统会明确报告，并提供部分匹配的详细信息。*

The original agent uses heuristic matching and stops early after a plausible candidate, leading to incorrect conclusions. The evolved skill verifies each requirement against authoritative sources, evaluates all candidates jointly, and when no candidate fully satisfies all constraints, it reports partial matches explicitly. This yields calibrated decisions.

## 6.5. Ablation Studies / Parameter Analysis

The paper does not include traditional ablation studies (e.g., removing the validator, using different evolution strategies, comparing with random updates). The main analysis is the day-by-day performance and the nightly skill evolution logs, which serve as a form of process ablation: each night’s action (accept/reject) and the associated evidence table show whether the evolution mechanism produced improvements or not.

One notable finding is that **many candidate updates are rejected**. For Social Interaction, only 1 out of 6 candidate nights resulted in an accepted update; for Creative Synthesis, 1 out of 6; for Search & Retrieval, 2 out of 6 (including a same-pool confirmation). This indicates that the validation mechanism is conservative and prevents regressions. However, without a control experiment that accepts all proposals, we cannot quantify the safety benefit.

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

SkillClaw introduces the first framework for **collective skill evolution** in multi-user LLM agent ecosystems. Key contributions include:

- A closed-loop pipeline where interaction evidence from multiple users drives automated skill updates.
- An agentic evolver that uses open-ended reasoning to decide whether to refine, create, or skip skills, guided by conservative editing principles.
- A validation mechanism that ensures only improvements are deployed, guaranteeing monotonic capability growth.
- Empirical validation on WildClawBench with Qwen3-Max showing significant gains across four categories (+11.72% to +88.41% relative improvement) and a controlled experiment (+42.1% average gain).

  The work demonstrates that ordinary user interactions can be transformed into system-wide skill improvements without manual curation.

## 7.2. Limitations & Future Work

**Acknowledged limitations** (from the paper):
- The study is a **small-scale test**: only 8 concurrent users, limited queries and feedback, and a 6-day time horizon. Scaling up to hundreds of users and longer durations would likely produce richer evolution trajectories.
- The evaluation is on **one backbone model** (Qwen3-Max). Generalizability to other LLMs (GPT-4, Claude, etc.) is not confirmed.
- The validation overhead (nightly execution of candidate skills) introduces extra token cost; the paper acknowledges this but does not quantify it.

  **Suggested future work** (explicit and implicit):
- Larger-scale deployments with real users to test ecological validity.
- Longer evolution windows (months) to observe whether skill improvements plateau or continue to compound.
- Investigating the effect of different evolution strategies (e.g., reinforcement learning for update decisions, or human-in-the-loop approval).
- Extending the framework to other Claw-style agents (CoPaw, IronClaw, etc.) as mentioned in the paper.

  **Unaddressed issues**:
- **Bias and safety**: The evolver is an LLM; it could encode biases from training data or from the aggregated sessions. The paper does not discuss how to detect or mitigate harmful skill updates (e.g., a skill that inadvertently violates privacy).
- **Skill conflict**: When multiple users execute the same skill in very different environments, the evolver must generalize; the paper does not explore how the system handles contradictory evidence across subgroups of users.
- **Cold-start**: The initial skill set is assumed to be functional; the framework may struggle if the initial skills are completely useless (the evolver might fail to generate good candidates).

## 7.3. Personal Insights & Critique

**Insights**:
- The **conservative editing principle** is a practical and clever safety measure. By treating the current skill as the source of truth and making targeted edits, the system avoids catastrophic forgetting—a common pitfall in continual learning. The validation step adds an extra layer of safety.
- The **grouping of trajectories by skill** is a simple yet powerful abstraction. It turns the multi-user setting into a natural experiment: each skill is a treatment, and the outcomes (success/failure) are the responses. This design could be reused in other multi-agent learning systems.
- The distinction between **skill-level failures, agent-level issues, and environment problems** is crucial. Many prior works conflate these; SkillClaw explicitly instructs the evolver to avoid bloating skills with agent-runtime advice. This makes the skills more reliable and transferable.

  **Critique**:
- **Lack of comparison to baselines**: The paper does not compare SkillClaw to any alternative method for collective skill evolution—for the simple reason that no such method exists. However, it could have compared to a simpler baseline: e.g., randomly selecting one user’s successful trajectory and using it to update the skill. The absence of such comparisons weakens the causal attribution of gains to the specific evolver design.
- **Token cost of validation**: The nightly validation requires executing candidate skills in real environments. For a system with thousands of users and many candidate skills, this could become prohibitively expensive. The paper does not discuss cost-benefit trade-offs.
- **Risk of overfitting to benchmark tasks**: The controlled validation uses queries derived from WildClawBench; the skill updates are evaluated on similar tasks. It is unclear whether the evolved skills generalize to out-of-distribution tasks.
- **The evolver prompt engineering**: The paper provides the exact prompts used for session summarization and skill evolution (in the Appendix). However, the quality of evolution depends heavily on these prompts. The authors do not ablate prompt variations, leaving open the question of sensitivity.

  **Potential applications beyond the paper**:
- The framework could be applied to robotic skill libraries, where multiple robots share skill knowledge across different environments.
- In software development, collective skill evolution could be used to improve coding assistant agents (e.g., GitHub Copilot) by aggregating user editing patterns.
- The concept of “evidence-driven conservative editing” can be adapted to any system that needs to update a knowledge base from user feedback (e.g., FAQ systems, decision support tools).

  Overall, SkillClaw is a well-motivated and carefully designed system that tackles an important problem. The empirical results, though preliminary, are encouraging. The main weaknesses are the small-scale evaluation and the absence of robustness guarantees. Future work should focus on scaling, safety, and more rigorous baselines.