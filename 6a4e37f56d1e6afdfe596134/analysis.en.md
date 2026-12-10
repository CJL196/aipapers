# 1. Bibliographic Information

## 1.1. Title
The central topic of the paper is **Video Models Can Reason with Verifiable Rewards**. It explores the application of Reinforcement Learning with Verifiable Rewards (RLVR) to video diffusion models, aiming to shift these models from mere perceptual imitation to verifiable visual reasoning.

## 1.2. Authors
The authors are **Tinghui Zhu** (University of California, Davis), **Sheng Zhang** (Microsoft Research), **James Y. Huang** (University of Southern California), **Selena Song** (University of California, Santa Cruz), **Xiaofei Wen** (University of California, Davis), **Yuankai Li** (University of California, Davis), **Hoifung Poon** (Microsoft Research), and **Muhao Chen** (University of California, Davis). Their research backgrounds span computer vision, natural language processing, and reinforcement learning, with affiliations in top-tier academic institutions and industrial research labs.

## 1.3. Journal/Conference
The paper is currently available as a preprint on **arXiv** (arXiv:2605.15458). As of the provided metadata, it has not yet been published in a specific journal or conference proceedings, though it is dated May 2026. The venue status is "preprint".

## 1.4. Publication Year
2026

## 1.5. Abstract
The paper introduces **VideoRLVR**, a framework designed to optimize video diffusion models using rule-based feedback (verifiable rewards). The core motivation is that existing video models excel at perceptual realism but fail at tasks requiring explicit spatial, temporal, or logical constraints. VideoRLVR formulates video reasoning as generating verifiable visual trajectories. Its main components include an **SDE-GRPO** optimization backbone (for flow-matching models), **dense decomposed rewards** (to provide informative feedback), and an **Early-Step Focus** strategy (to restrict optimization to the early denoising phase for efficiency). Evaluated on Maze, FlowFree, and Sokoban tasks, VideoRLVR consistently outperforms supervised fine-tuning (SFT) baselines and competitive proprietary/open-source models, demonstrating that verifiable RL can enhance rule-consistent visual reasoning.

## 1.6. Original Source Link
*   **ArXiv Link:** https://arxiv.org/abs/2605.15458
*   **PDF Link:** https://arxiv.org/pdf/2605.15458v1
*   **Status:** Preprint

# 2. Executive Summary

## 2.1. Background & Motivation
The core problem addressed in this paper is the limitation of current video diffusion models in performing **verifiable reasoning**. While these models have achieved remarkable progress in perceptual realism (making videos look real) and temporal coherence (making motion smooth), they are primarily optimized for "plausible generation" rather than "correct generation." This is a significant gap in tasks where generated videos must satisfy explicit rules, such as solving a maze, connecting colored paths without overlap, or moving boxes in Sokoban.

The specific challenge lies in the mismatch between **perceptual plausibility** and **objective correctness**. Supervised Fine-Tuning (SFT) on ground-truth solution videos teaches the model the *visual style* of a correct solution but does not directly optimize the *logical correctness* of the output. Consequently, models might imitate the look of a solution (e.g., drawing a line) while violating the underlying rules (e.g., the line goes through a wall).

The paper's entry point is inspired by the success of **Reinforcement Learning with Verifiable Rewards (RLVR)** in reasoning-oriented Large Language Models (LLMs). Just as RL helps LLMs optimize for mathematical correctness or code execution by providing rule-based rewards, the authors propose applying a similar paradigm to video models to enforce logical consistency in visual trajectories.

## 2.2. Main Contributions / Findings
The paper's primary contributions are:

1.  **VideoRLVR Framework:** A systematic recipe for applying RLVR to video models. It integrates three key components:
    *   **SDE-GRPO:** An optimization backbone that adapts Group Relative Policy Optimization (GRPO) for flow-matching video models by introducing stochastic transitions (SDE) to enable policy gradient updates.
    *   **Early-Step Focus:** A training efficiency strategy that restricts the computationally expensive RL optimization (noise injection and backpropagation) to the early denoising steps, where coarse structure and reasoning are determined. This reduces training latency by ~40% without performance loss.
    *   **Dense Decomposed Rewards:** A reward design mechanism that breaks sparse binary success signals into granular, verifiable structural components (e.g., connectivity, wall consistency). This provides informative gradients even when full success is rare.

2.  **Scalable Pipeline:** The authors constructed a scalable training pipeline combining rule-based trajectory generation (using planners for Maze, FlowFree, Sokoban) with the SDE-GRPO optimizer.

3.  **Empirical Validation:** The paper demonstrates that VideoRLVR significantly improves over SFT baselines on Maze, FlowFree, and Sokoban. It also outperforms evaluated proprietary (Sora 2, Kling V3, Veo 3.1) and open-source (CogVideoX1.5, HunyuanVideo) models on these reasoning benchmarks. Furthermore, it shows improved out-of-domain transfer on the VBVR benchmark.

    The key finding is that verifiable RL provides an optimization signal that imitation learning (SFT) cannot capture, effectively moving video models from perceptual imitation toward reliable, rule-consistent visual reasoning.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp several foundational concepts in generative AI and reinforcement learning:

*   **Video Diffusion Models:** These are generative models that learn to create videos by reversing a gradual noising process (denoising). They start with random noise and iteratively refine it to produce a coherent video sequence.
*   **Flow Matching:** A newer paradigm often used as a continuous-time generalization or alternative to diffusion models. It models the generation process as learning a vector field (velocity) that transforms a noise distribution into a data distribution. The paper uses a flow-matching model (Wan2.2) as its base.
*   **ODE vs. SDE:**
    *   **ODE (Ordinary Differential Equation):** Standard flow matching often uses an ODE solver for generation, which is deterministic. Given the same starting noise, it produces the exact same video.
    *   **SDE (Stochastic Differential Equation):** An SDE introduces randomness (stochasticity) into the transition steps. This is crucial for Reinforcement Learning because it allows the model to "explore" different outcomes, which is necessary for calculating policy gradients.
*   **Reinforcement Learning (RL):** A machine learning paradigm where an agent learns to make decisions by performing actions in an environment and receiving rewards or penalties.
*   **Policy Gradient:** A family of RL algorithms that optimize the parameters of a policy (the model's decision-making strategy) directly by gradient ascent on the expected reward.
*   **GRPO (Group Relative Policy Optimization):** An efficient variant of policy gradient methods (like PPO). Instead of training a separate "critic" model to estimate values, GRPO samples a group of outputs, calculates the relative advantage of each output within the group based on rewards, and updates the policy accordingly. This is well-suited for verifiable tasks where rewards can be computed automatically.

## 3.2. Previous Works
The paper situates itself within three main areas of prior work:

1.  **RL for Diffusion/Flow-Matching:** Previous research has applied RL to align diffusion models with human preferences (e.g., aesthetics, text rendering). However, most of this work focused on **perceptual** or **preference-based** criteria. The current paper differentiates itself by focusing on **verifiable reasoning** rewards (logic, rules) rather than subjective human preference.
2.  **Reasoning in Video Generation:** Recent studies have investigated whether video models can act as "world simulators" or reasoners. Benchmarks like VBVR (Visual Reasoning Benchmark for Video) have been proposed. These works suggest that while video models have priors for reasoning, standard objectives don't reliably yield rule-correct results. This paper addresses that gap directly.
3.  **Verifiable RL in LLMs:** The inspiration for this work comes from the success of RLVR in training reasoning-oriented LLMs (like DeepSeek-R1 or OpenAI o1). In these models, rewards are derived from objective correctness (e.g., compiling code). The authors extend this concept from text sequences to visual trajectories.

## 3.3. Technological Evolution
The field has evolved from:
1.  **Pure Perceptual Generation:** Early video models focused solely on visual fidelity.
2.  **Text-Conditioned Generation:** Models learned to follow text prompts for content.
3.  **Supervised Reasoning Attempts:** Fine-tuning models on reasoning task data (SFT) to teach them the *format* of reasoning.
4.  **Verifiable RL (Current State):** This paper represents the next step, using RL to optimize for the *correctness* of the reasoning itself, analogous to the evolution seen in LLMs (Pre-training -> SFT -> RLVR).

## 3.4. Differentiation Analysis
The core difference between this paper and prior work is the **objective function**. While previous RL-for-video work optimized for aesthetics or human preference scores, VideoRLVR optimizes for **rule-based verification**. Additionally, the **Early-Step Focus** is a novel efficiency contribution specific to the high-dimensional nature of video latents, distinguishing it from standard text RL applications.

# 4. Methodology

## 4.1. Principles
The core principle of VideoRLVR is to treat video generation as a **Markov Decision Process (MDP)** where the goal is to generate a sequence of visual states (frames) that satisfy specific logical rules. Instead of just predicting the next frame based on visual similarity, the model is guided by a reward signal that verifies whether the generated trajectory adheres to the rules of the task (e.g., "Is the path connected?", "Did the box move legally?").

The methodology rests on three pillars:
1.  **Optimization Backbone:** Using SDE-GRPO to make flow-matching models trainable via policy gradients.
2.  **Efficiency Strategy:** Early-Step Focus to reduce computational cost.
3.  **Reward Design:** Dense decomposed rewards to provide granular feedback.

## 4.2. Core Methodology In-depth (Layer by Layer)

### 4.2.1. Formulating Video Generation as an MDP
The authors define the MDP over the denoising steps of the flow-matching model.
*   **State:** The noisy video latent $x_{t_k}$ at a specific denoising time step $t_k$.
*   **Action:** The model's velocity prediction $\hat{v}_{\theta}(x_{t_k}, t_k, c)$, which dictates how to update the latent to the next step.
*   **Transition:** Under a standard ODE solver, this is deterministic: $x_{t_{k+1}} = x_{t_k} + (t_{k+1} - t_k)a_k$.
*   **Reward:** A verifier-derived reward $R(\mathbf{V}, c)$ is computed only after the final video $V$ is fully decoded.

    A fundamental challenge arises here: standard flow matching uses a deterministic ODE solver. In RL, we need a probability distribution over actions (transitions) to compute the likelihood ratio (the probability of taking an action under the current policy vs. the old policy). A deterministic transition has no tractable density for this.

### 4.2.2. SDE-GRPO Optimization Backbone
To solve the determinism problem, the authors adopt an **SDE-based formulation**. They convert the deterministic denoising into a stochastic process.

**Step 1: Stochastic Denoising Transitions**
They define a Gaussian transition for each denoising step. This introduces noise into the step, making it stochastic and allowing for the calculation of log-probabilities.

The formula for this stochastic transition is:

$$
\pi_ {\theta} (x _ {t _ {k + 1}} \mid x _ {t _ {k}}, c) = \mathcal {N} \big (x _ {t _ {k + 1}}; \mu_ {\theta} (x _ {t _ {k}}, t _ {k}, c), \sigma_ {k} ^ {2} \mathbf {I} \big),\tag{1}
$$

*   **Symbol Explanation:**
    *   $\pi_{\theta}$: The policy (the video model) with parameters $\theta$.
    *   $x_{t_{k+1}}$: The state (latent) at the next denoising step.
    *   $x_{t_k}$: The state at the current denoising step.
    *   $c$: The conditioning input (e.g., the initial image and text instruction).
    *   $\mathcal{N}$: The Gaussian (Normal) distribution.
    *   $\mu_{\theta}(x_{t_k}, t_k, c)$: The mean of the distribution, which is the "predicted" next state derived from the model's velocity output.
    *   $\sigma_{k}^2 \mathbf{I}$: The variance of the distribution. $\sigma_k^2$ is the scalar variance at step $k$, and $\mathbf{I}$ is the identity matrix, implying isotropic Gaussian noise.

**Step 2: GRPO Objective (Log-Ratio Calculation)**
GRPO updates the policy by comparing the log-probability of an action under the current policy versus the old policy. The authors calculate the dimension-normalized log-ratio:

$$
\log \rho_ {i, k} = \log \frac {\pi_ {\theta} (x _ {t _ {k + 1}} ^ {(i)} \mid x _ {t _ {k}} ^ {(i)} , c _ {i})}{\pi_ {\mathrm{old}} (x _ {t _ {k + 1}} ^ {(i)} \mid x _ {t _ {k}} ^ {(i)} , c _ {i})} = - \frac {1}{2 \sigma_ {k} ^ {2}} \cdot \frac {1}{D} \sum_ {d = 1} ^ {D} \left[ \left(x _ {t _ {k + 1}} ^ {(i)} - \mu_ {\theta} ^ {(i, k)}\right) _ {d} ^ {2} - \left(x _ {t _ {k + 1}} ^ {( {(i)} } - \mu_ {\mathrm{old}} ^ {(i, k)}\right) _ {d} ^ {2} \right],\tag{2}
$$

*   **Symbol Explanation:**
    *   $\log \rho_{i, k}$: The logarithm of the probability ratio for sample $i$ at step $k$.
    *   $\pi_{\theta}$ and $\pi_{\mathrm{old}}$: The current and old policies, respectively.
    *   $x_{t_{k+1}}^{(i)}$: The actual sampled next state.
    *   $\mu_{\theta}^{(i,k)}$ and $\mu_{\mathrm{old}}^{(i,k)}$: The mean predictions of the next state from the current and old models.
    *   $D$: The total number of elements (dimensions) in the latent vector.
    *   The summation $\sum_{d=1}^{D}$ calculates the squared Euclidean distance between the sampled state and the predicted mean for both policies. The term $\frac{1}{D}$ normalizes this by the dimensionality, which is crucial for stabilizing gradients in high-dimensional video latents.

**Step 3: Policy Loss with Clipping**
To prevent the policy from changing too drastically (which can destabilize training), they use a PPO-style clipping mechanism on the ratio $\rho_{i, k} = \exp(\log \rho_{i, k})$.

$$
\mathcal {L} _ {\text { policy }} = - \mathbb {E} _ {i, k} \left[ \min \left(\rho_ {i, k} A _ {i}, \operatorname{clip} (\rho_ {i, k}, 1 - \varepsilon , 1 + \varepsilon) A _ {i}\right) \right].\tag{3}
$$

*   **Symbol Explanation:**
    *   $\mathcal{L}_{\text{policy}}$: The policy loss to be minimized.
    *   $\mathbb{E}_{i, k}$: The expectation over samples $i$ and denoising steps $k$.
    *   $A_i$: The advantage estimate for sample $i$, calculated by normalizing the rewards within the group (GRPO style).
    *   $\varepsilon$: A small hyperparameter (e.g., 0.2) defining the clipping range.
    *   The $\min$ function ensures that if the ratio $\rho_{i, k}$ moves outside the interval $[1-\varepsilon, 1+\varepsilon]$, the loss is calculated using the clipped value, discouraging large updates.

**Step 4: KL Regularization**
To ensure the model doesn't drift too far from its original generative capabilities (preventing "reward hacking" where it generates weird patterns to get rewards), a KL-divergence penalty is added against a reference model.

$$
\mathcal {L} _ {\mathrm{KL}} = \mathbb {E} _ {k} \left[ \frac {1}{D} \frac {\| \mu_ {\theta} - \mu_ {\mathrm{ref}} \| _ {2} ^ {2}}{2 \sigma_ {k} ^ {2}} \right].\tag{4}
$$

*   **Symbol Explanation:**
    *   $\mathcal{L}_{\mathrm{KL}}$: The KL penalty loss.
    *   $\mu_{\theta}$ and $\mu_{\mathrm{ref}}$: The mean predictions of the current policy and the reference policy (usually the SFT initialization).
    *   $\| \cdot \|_2^2$: The squared L2 norm (Euclidean distance).
    *   This term penalizes the current model predictions if they deviate significantly from the reference model's predictions.

        The final objective combines these: $L_{VideoRLVR} = L_{policy} + \beta L_{KL}$.

### 4.2.3. Early-Step Focus for Efficient Video RL
Video RL is expensive because backpropagating through high-dimensional latents for every denoising step is computationally heavy. The authors observe that early denoising steps (high noise) determine the **coarse structure** (layout, object placement), while later steps (low noise) refine **local appearance** (texture). Since reasoning is largely about structure, they propose focusing the optimization on the early steps.

**Step 1: Restricting Optimization**
Instead of computing gradients and noise injection for all $K$ steps, they restrict it to the first $L$ steps (where $L < K$).

**Step 2: Modified Loss**
The policy loss is modified to only sum over steps $k \leq L$:

$$
\mathcal {L} _ {\mathrm{ESF}} = - \mathbb {E} _ {i, k \leq L} \left[ \min \left(\rho_ {i, k} A _ {i}, \operatorname{clip} (\rho_ {i, k}, 1 - \varepsilon , 1 + \varepsilon) A _ {i}\right) \right] + \beta \mathcal{L}_{\mathrm{KL}}^{k \leq L}.\tag{5}
$$

*   **Symbol Explanation:**
    *   $\mathcal{L}_{\mathrm{ESF}}$: The Early-Step Focus loss.
    *   The expectation $\mathbb{E}_{i, k \leq L}$ explicitly limits the computation to the first $L$ steps.
    *   The KL term is also restricted to these steps.

        This strategy allows the later steps to act as a "refinement prior" from the pre-trained model, saving significant computation (about 40% latency reduction) while preserving reasoning performance.

### 4.2.4. Verifiable Reward Design and Acquisition
To provide useful feedback, the authors design **Dense Decomposed Rewards**. Instead of a sparse "1 for success, 0 for failure," they decompose the reward into verifiable structural components.

**Step 1: Task-Aware Dispatch**
A dispatcher identifies the task type $\mathcal{T}(c)$ (Maze, FlowFree, or Sokoban) and computes the corresponding reward.

$$
R (\mathbf {V}, c) = R _ {\mathcal {T} (c)} (\mathbf {V}, c).\tag{6}
$$

**Step 2: Dense Reward Formulations**
For each task, specific metrics are defined:

*   **Maze:** $R_{\text{maze}} = R_{\text{conn}} \cdot R_{\text{wall}}$.
    *   Uses a **multiplicative** form. $R_{\text{conn}}$ checks if there is a path from start to goal. $R_{\text{wall}}$ checks for wall violations. Multiplication ensures that a violation in either component results in a low reward, creating sharp separation between good and bad trajectories.

*   **FlowFree:** $R_{\text{ff}} = \lambda_{\text{valid}} R_{\text{valid}} + \lambda_{\text{pres}} R_{\text{pres}} + \lambda_{\text{conn}} R_{\text{conn}} + \lambda_{\text{fill}} R_{\text{fill}}$.
    *   Uses an **additive** weighted sum. Components include path validity ($R_{\text{valid}}$), endpoint preservation ($R_{\text{pres}}$), color connectivity ($R_{\text{conn}}$), and grid fill rate ($R_{\text{fill}}$). Weights $\lambda$ balance these factors.

*   **Sokoban:** $R_{\mathrm{sok}} = \lambda_{\mathrm{state}} R_{\mathrm{state}} + \lambda_{\mathrm{proc}} R_{\mathrm{proc}}$.
    *   Combines final-state correctness (box on target) and process validity (legal moves).

        These dense rewards allow the model to receive credit for partial progress (e.g., "the path is connected but goes through a wall" gives a better signal than just "fail"), the following figure (Figure 1 from the original paper) illustrates the evolution towards this paradigm:

        ![Figure 1: Evolution towards verifiable video reasoning. Top: Comparison between perception-focused generation and reasoning-intensive tasks. Bottom: We introduce VideoRLVR, the missing puzzle in the training paradigm for video reasoning models.](images/1.jpg)
        *该图像是示意图，展示了视频生成与视频推理任务之间的对比。上半部分列出了传统视频生成的特点，如视觉真实感、时间一致性和可信运动；下半部分介绍了训练模式，强调了增强学习与可验证奖励（RLVR）的重要性，指出其在视频推理模型中的缺失环节。*

# 5. Experimental Setup

## 5.1. Datasets
The experiments utilize a **multi-task suite** of three procedurally generated reasoning domains. The authors chose these domains because they have objective success criteria, allow for large-scale generation, and span different complexity levels.

1.  **Maze:** Tests spatial connectivity and obstacle avoidance.
    *   **Generation:** Uses maze-carving algorithms (DFS, Prim's). Start and goal are at corners.
    *   **Data:** 10,000 training samples, 1,000 test samples. Grid sizes $7 \times 7$ to $21 \times 21$.
    *   **Sample Form:** An input image of the unsolved maze, a text instruction, and an 81-frame ground-truth video ($480 \times 832$) showing the path being drawn.

2.  **FlowFree:** Tests global consistency and non-overlapping paths.
    *   **Generation:** Constructs a Hamiltonian path and partitions it into colored segments.
    *   **Data:** 10,000 training samples. Grid sizes $5 \times 5$ to $8 \times 8$.
    *   **Sample Form:** Initial frame with colored endpoints; video shows progressive coloring.

3.  **Sokoban:** Tests object interaction and irreversible transitions.
    *   **Generation:** Samples levels, filters deadlocks, solves with BFS to ensure valid trajectories.
    *   **Data:** 10,000 training samples. Grid sizes $6 \times 6$ to $10 \times 10$.
    *   **Sample Form:** Initial board state; video shows box pushes.

        These datasets are effective because they provide **verifiable ground truth** and **metadata** (grid layouts, object states) for automatic reward calculation, which is essential for RL.

## 5.2. Evaluation Metrics
The paper uses two families of metrics to evaluate performance:

1.  **Trajectory Alignment Metrics (Precision, Recall, F1):**
    *   **Conceptual Definition:** These measure how closely the generated video aligns with a specific ground-truth reference at the unit level relevant to the task (pixel, cell, or action).
    *   **Mathematical Formulas:**
        *   **Precision:** $P = \frac{TP}{TP + FP}$
        *   **Recall:** $R = \frac{TP}{TP + FN}$
        *   **F1 Score:** $F1 = 2 \cdot \frac{P \cdot R}{P + R}$
    *   **Symbol Explanation:** `TP` (True Positives) are correctly generated units; `FP` (False Positives) are incorrect units generated; `FN` (False Negatives) are missed units from the ground truth.
    *   **Task-Specific Application:**
        *   **Maze:** Pixel-level alignment of the drawn path.
        *   **FlowFree:** Cell-level alignment of grid colors.
        *   **Sokoban:** Action-level alignment of the move sequence.

2.  **Symbolic Success Rate (SR):**
    *   **Conceptual Definition:** A binary metric (0 or 1) indicating whether the generated video satisfies the *underlying rules* of the task, regardless of whether it matches the specific ground-truth reference exactly. This is the primary metric for reasoning capability.
    *   **Calculation:** Determined by rule-based verifiers.
        *   **Maze:** Is there a connected path from start to goal without wall violations?
        *   **FlowFree:** Are all endpoints connected correctly without overlap?
        *   **Sokoban:** Are all moves legal and is the final state correct?

## 5.3. Baselines
The paper compares VideoRLVR against a comprehensive set of baselines:

*   **Proprietary Models:** Sora 2, Kling V3, Veo 3.1. These represent state-of-the-art commercial video generators.
*   **Open-Source Models:** CogVideoX1.5, HunyuanVideo, Wan2.2-TI2V-5B (the base model used in this work).
*   **SFT Models (Supervised Fine-Tuning):**
    *   **Wan-R1:** A model trained on Maze/Sokoban with LoRA.
    *   **VBVR-Wan2.2:** A model trained on the VBVR dataset.
    *   **SFT Epoch 5/10:** The authors' own SFT checkpoints trained on the generated dataset. Epoch 5 is the initialization for RL.

        These baselines are representative because they cover general-purpose generators (proprietary/open-source) and specialized supervised learners, allowing the authors to isolate the specific gain from verifiable RL.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The main results demonstrate that **VideoRLVR consistently outperforms all baselines** across the three reasoning domains.

The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="4">Maze</th>
<th colspan="4">FlowFree</th>
<th colspan="4">Sokoban</th>
</tr>
<tr>
<th>Prec</th>
<th>Rec</th>
<th>F1</th>
<th>SR</th>
<th>Prec</th>
<th>Rec</th>
<th>F1</th>
<th>SR</th>
<th>Prec</th>
<th>Rec</th>
<th>F1</th>
<th>SR</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="13"><strong>Proprietary Models</strong></td>
</tr>
<tr>
<td>Sora 2</td>
<td>15.8</td>
<td>17.2</td>
<td>16.5</td>
<td>3.1</td>
<td>10.8</td>
<td>5.1</td>
<td>5.8</td>
<td>0.0</td>
<td>8.5</td>
<td>4.8</td>
<td>5.4</td>
<td>0.0</td>
</tr>
<tr>
<td>Kling V3</td>
<td>24.8</td>
<td>15.7</td>
<td>19.2</td>
<td>23.5</td>
<td>18.8</td>
<td>2.7</td>
<td>4.7</td>
<td>0.0</td>
<td>5.7</td>
<td>2.7</td>
<td>3.7</td>
<td>0.0</td>
</tr>
<tr>
<td>Veo 3.1</td>
<td>22.8</td>
<td>18.1</td>
<td>20.2</td>
<td>26.0</td>
<td>23.9</td>
<td>4.7</td>
<td>7.5</td>
<td>4.0</td>
<td>22.2</td>
<td>6.0</td>
<td>9.4</td>
<td>0.0</td>
</tr>
<tr>
<td colspan="13"><strong>Open-Source Models</strong></td>
</tr>
<tr>
<td>CogVideoX1.5</td>
<td>13.3</td>
<td>10.8</td>
<td>11.9</td>
<td>0.0</td>
<td>18.7</td>
<td>2.2</td>
<td>3.9</td>
<td>0.0</td>
<td>3.2</td>
<td>0.3</td>
<td>0.5</td>
<td>0.0</td>
</tr>
<tr>
<td>HunyuanVideo</td>
<td>17.3</td>
<td>11.4</td>
<td>13.8</td>
<td>2.2</td>
<td>12.5</td>
<td>2.9</td>
<td>4.8</td>
<td>0.0</td>
<td>8.2</td>
<td>2.7</td>
<td>3.2</td>
<td>0.0</td>
</tr>
<tr>
<td>Wan2.2-TI2V-5B</td>
<td>18.3</td>
<td>12.2</td>
<td>14.6</td>
<td>0.0</td>
<td>17.4</td>
<td>2.0</td>
<td>3.4</td>
<td>0.0</td>
<td>4.1</td>
<td>0.7</td>
<td>1.0</td>
<td>0.0</td>
</tr>
<tr>
<td colspan="13"><strong>SFT Models</strong></td>
</tr>
<tr>
<td>Wan-R1</td>
<td>20.9</td>
<td>65.6</td>
<td>31.7</td>
<td>31.9</td>
<td>20.9</td>
<td>3.6</td>
<td>6.1</td>
<td>0.0</td>
<td>7.7</td>
<td>2.1</td>
<td>3.3</td>
<td>0.0</td>
</tr>
<tr>
<td>VBVR-Wan2.2</td>
<td>62.7</td>
<td>77.8</td>
<td>69.4</td>
<td>60.8</td>
<td>17.9</td>
<td>5.6</td>
<td>8.5</td>
<td>1.7</td>
<td>16.2</td>
<td>1.7</td>
<td>3.1</td>
<td>0.0</td>
</tr>
<tr>
<td>SFT Epoch 5</td>
<td>80.2</td>
<td>83.0</td>
<td>81.6</td>
<td>66.1</td>
<td>42.8</td>
<td>42.2</td>
<td>42.4</td>
<td>2.4</td>
<td>33.6</td>
<td>11.9</td>
<td>17.6</td>
<td>2.9</td>
</tr>
<tr>
<td>SFT Epoch 10</td>
<td>80.4</td>
<td>85.1</td>
<td>82.7</td>
<td>69.0</td>
<td>43.1</td>
<td>42.5</td>
<td>42.8</td>
<td>2.5</td>
<td>32.8</td>
<td>11.6</td>
<td>17.1</td>
<td>2.7</td>
</tr>
<tr>
<td colspan="13"><strong>RL Model</strong></td>
</tr>
<tr>
<td>VideoRLVR</td>
<td>82.1</td>
<td>86.9</td>
<td>84.4</td>
<td>72.2</td>
<td>44.3</td>
<td>43.8</td>
<td>44.0</td>
<td>7.9</td>
<td>34.0</td>
<td>12.5</td>
<td>29.4</td>
<td>6.1</td>
</tr>
</tbody>
</table>

**Analysis:**
*   **Superiority over SFT:** VideoRLVR improves Success Rate (SR) over the SFT Epoch 5 initialization by **+6.1% (Maze)**, **+5.5% (FlowFree)**, and **+3.2% (Sokoban)**. This validates that verifiable RL provides a signal beyond imitation.
*   **Superiority over Baselines:** VideoRLVR significantly outperforms proprietary models like Sora 2 and Kling V3, which struggle with the strict logical constraints (often achieving 0.0% SR on FlowFree/Sokoban).
*   **Scaling with Difficulty:** The gap between VideoRLVR and SFT widens on harder tasks (e.g., FlowFree). Continued SFT (Epoch 10) shows diminishing returns or even degradation, whereas RL continues to improve. The following figure (Figure 2 from the original paper) illustrates this robustness on Maze scaling:

    ![Figure 2: Success rate of different grid size for maze. n represents the number of samples falling into this range](images/2.jpg)
    *该图像是图表，展示了不同迷宫网格大小下的成功率。横轴表示网格大小（H × W 单元），纵轴为成功率，包含三条曲线，分别代表 SFT Epoch 5、SFT Epoch 10 和 SDE-GRPO 的结果。*

*   **Comparison with LLMs:** The paper also compares against LLMs (Table 2). While GPT-5.5 Pro performs well, VideoRLVR surpasses it (72.2% vs 66.0% SR). This suggests that operating directly in the visual latent space preserves topological relationships better than tokenizing the visual input for text models.

## 6.2. Ablation Studies / Parameter Analysis

### 6.2.1. Impact of Group Size
The authors analyze the effect of the GRPO group size $G$ on the Maze task.
*   **Finding:** Performance scales positively with group size. Small groups ($G \leq 4$) lead to noisy advantage estimates because the sample standard deviation is unstable. Increasing to $G=16$ stabilizes training. Diminishing returns are observed beyond this point.
*   **Trade-off:** Larger $G$ increases linear computational cost (rollout time and VRAM). The authors chose $G=16$ as a balance.

    The following figure (Figure 3 from the original paper) shows the scaling results:

    ![Figure 3: Scaling results with group size.](images/3.jpg)
    *该图像是图表，展示了不同组大小下在 Maze、FlowFree 和 Sokoban 三个任务中的成功率变化。随着组大小的增加，Maze 的成功率显著高于其他两个任务，在组大小为 5 时达到最高。图中标注了 SFT epoch 5 的位置，使用虚线区分不同任务的表现。*

### 6.2.2. Early-Step Focus Ablation
The authors compare training over the full denoising trajectory ($L=20$) versus the early steps ($L=10$).

The following are the results from Table 4 of the original paper:

| Gradient Steps | F1   | SR   | Time / step |
| :--- | :--- | :--- | :--- |
| 20 (Full) | 84.6 | 72.3 | 156 s |
| 10 (Early 10 steps) | 84.4 | 72.2 | 93.5 s |

*   **Finding:** Restricting gradients to the first 10 steps preserves nearly identical performance (F1 and SR) while reducing training time per step from 156s to 93.5s (a ~40% reduction). This confirms the hypothesis that early steps contain the reward-relevant structural signal for reasoning.

### 6.2.3. KL Constraint Ablation
The authors investigate the effect of removing the KL penalty ($\beta=0$).
*   **Finding:** Without regularization, the model exhibits "reward hacking." It generates patterns that maximize the verifier reward (e.g., connecting endpoints) but look visually implausible or degrade in quality.
*   **Conclusion:** The KL penalty is essential to anchor the optimization to the original generative prior, ensuring logical success does not come at the cost of visual quality. The following figure (Figure 5 from the original paper) shows a qualitative example of this reward hacking:

    ![Figure 5: Qualitative example of reward hacking in the absence of KL-divergence regularization. It preserves the wall constraint, and saturates all paths to connect two endpoints, thereby achieving a maximal reward.](images/5.jpg)
    *该图像是图表，展示了在缺乏KL散度正则化的情况下的奖励黑客现象。图中保留了墙约束，并饱和了所有路径以连接两个端点，从而实现最大化奖励。*

### 6.2.4. Reward Design Ablation
The authors compare the proposed **Dense Decomposed Rewards** against a **Sparse Binary Reward** (1 for success, 0 otherwise).

The following are the results from Table 5 of the original paper:

| Steps | 0    | 200  | 400  | 600  | 800  | 1000 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Maze | 66.1 | 67.2 | 68.9 | 70.1 | 71.5 | 72.9 |
| FlowFree | 2.4 | 2.3 | 2.5 | 2.4 | 2.6 | 2.5 |

*   **Finding:**
    *   On **Maze** (where baseline success is decent), sparse rewards work reasonably well.
    *   On **FlowFree** (where baseline success is near 0%), sparse rewards fail completely. The model receives almost no positive signal, leading to "gradient sparsity" and no learning.
*   **Conclusion:** Dense rewards are crucial for "cold-start" problems in complex domains where success is rare. They provide partial credit for intermediate structural correctness.

## 6.3. Out-of-Domain (OOD) Results
To test generalization, the authors evaluated VideoRLVR on the **VBVR-OOD** benchmark, which contains various reasoning categories not seen during training (Abstraction, Knowledge, Perception, Spatial, Transformation).

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th>Model</th>
<th>Avg.</th>
<th>Abst.</th>
<th>Know.</th>
<th>Perc.</th>
<th>Spat.</th>
<th>Trans.</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="7"><strong>5B Models</strong></td>
</tr>
<tr>
<td>CogVideoX1.5</td>
<td>26.2</td>
<td>28.1</td>
<td>23.5</td>
<td>25.0</td>
<td>25.4</td>
<td>28.2</td>
</tr>
<tr>
<td><strong>VideoRLVR</strong></td>
<td><strong>60.2</strong></td>
<td><strong>65.5</strong></td>
<td><strong>62.0</strong></td>
<td><strong>59.7</strong></td>
<td><strong>58.8</strong></td>
<td><strong>58.2</strong></td>
</tr>
<tr>
<td colspan="7"><strong>14B Models</strong></td>
</tr>
<tr>
<td>Wan2.2-I2V-A14B</td>
<td>32.9</td>
<td>40.5</td>
<td>30.8</td>
<td>34.3</td>
<td>23.6</td>
<td>30.7</td>
</tr>
<tr>
<td>VBVR-Wan2.2</td>
<td>61.0</td>
<td>76.8</td>
<td>57.2</td>
<td>54.7</td>
<td>61.8</td>
<td>61.5</td>
</tr>
</tbody>
</table>

*   **Analysis:** VideoRLVR (5B) substantially improves over the baseline CogVideoX1.5 (5B), jumping from 26.2 to 60.2 average score. It performs competitively with the much larger VBVR-Wan2.2 (14B) model. This suggests that the reasoning capabilities learned through verifiable RL are transferable and not just overfitting to the specific training tasks.

## 6.4. Qualitative Analysis
The paper provides qualitative comparisons (Figure 4) showing that while the SFT baseline captures the visual format, it often violates rules (e.g., disconnected paths, illegal shortcuts). VideoRLVR generates outputs that are both visually coherent and logically consistent. The following figure (Figure 4 from the original paper) illustrates these improvements:

![Figure 4: Qualitative case study across three reasoning domains. We compare generations from the SFT baseline (Epoch 5) and the VideoRLVR model.](images/4.jpg)
*该图像是图表，展示了在三个推理领域（Maze、FlowFree 和 Sokoban）中，初始、SFT 基线（Epoch 5）和 VideoRLVR 模型的生成对比。通过这些示例，可以观察到 VideoRLVR 模型在合理性和规则一致性方面的改进。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper successfully demonstrates that **Reinforcement Learning with Verifiable Rewards (RLVR)** is a powerful paradigm for enhancing video models. By introducing **VideoRLVR**—a framework combining SDE-GRPO, Early-Step Focus, and Dense Decomposed Rewards—the authors bridge the gap between perceptual imitation and logical correctness. The method consistently outperforms supervised fine-tuning and state-of-the-art proprietary models on rule-based reasoning tasks (Maze, FlowFree, Sokoban) and shows promising out-of-domain generalization. The key takeaway is that optimizing for objective, verifiable correctness allows video models to "reason" through visual trajectories effectively.

## 7.2. Limitations & Future Work
While the paper presents strong results, there are implicit limitations and avenues for future work:
*   **Computational Cost:** Although Early-Step Focus mitigates this, video RL is still significantly more expensive than text RL or standard SFT due to the high dimensionality of the data.
*   **Verifier Dependency:** The method relies on the existence of rule-based verifiers. For open-ended creative tasks where rules are subjective or undefined, this specific RLVR approach might not be directly applicable.
*   **Task Specificity:** The current evaluation is focused on grid-based, puzzle-like tasks. Future work could explore more complex, continuous physical environments or long-horizon planning tasks in realistic settings.
*   **Reward Design:** Designing effective dense decomposed rewards requires domain knowledge. Automating this reward decomposition process could be a valuable direction.

## 7.3. Personal Insights & Critique
*   **Innovation:** The shift from perceptual RL to verifiable RL in video is a significant conceptual leap. The "Early-Step Focus" is a particularly insightful contribution, leveraging the specific properties of diffusion models (coarse-to-fine generation) to solve a practical RL problem (efficiency).
*   **Rigor:** The ablation studies are thorough, validating the necessity of each component (dense rewards, KL penalty, early steps). The comparison with LLMs is also compelling, highlighting the unique advantage of visual latent spaces for certain reasoning tasks.
*   **Potential Impact:** This work lays the groundwork for "World Models" that are not just visually realistic but also logically consistent. This is crucial for applications in robotics, simulation, and planning where visual plausibility is insufficient without physical or logical correctness.
*   **Critique:** One potential unverified assumption is that the "early steps" always correspond to "reasoning." While true for these structured tasks, in more complex natural videos, the boundary between high-level semantics and low-level texture might be less distinct. However, the empirical results strongly support the authors' intuition in the tested domains.