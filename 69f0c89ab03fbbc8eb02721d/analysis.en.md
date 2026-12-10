# 1. Bibliographic Information
## 1.1. Title
The central topic of the paper is **RISE**: a scalable self-improving framework for robotic Vision-Language-Action (VLA) policies that uses a compositional world model to enable reinforcement learning entirely in simulated imagination, eliminating the high cost and safety risks of real-world on-policy interaction.
## 1.2. Authors
Authors are Jiazhi Yang, Kunyang Lin, Jinwei Li, Wencong Zhang, Tianwei Lin, Longyan Wu, Zhizhong Su, Hao Zhao, Ya-Qin Zhang, Li Chen, Ping Luo, Xiangyu Yue, and Hongyang Li. Most authors are affiliated with top research institutions in China (The Chinese University of Hong Kong, Shanghai Innovation Institute, etc.), specializing in robotic foundation models and embodied intelligence. The first four authors contribute equally, with Jiazhi Yang as project lead.
## 1.3. Journal/Conference
This work is posted as a preprint on arXiv, the leading open preprint server for computer science and robotics research, which is widely trusted and accessed by the global research community. It has not yet been formally published in a peer-reviewed conference or journal as of the current date.
## 1.4. Publication Year
2026 (published on arXiv 11 February 2026).
## 1.5. Abstract
Current large-scale VLA robot models remain brittle on contact-rich and dynamic manipulation tasks because of exposure bias from imitation learning: minor execution deviations compound into task failures. While reinforcement learning (RL) can improve robustness, on-policy RL in the physical world is limited by safety risks, high hardware cost, and labor-intensive environment resets. This paper presents RISE, a scalable RL framework for robots that uses world model-based imagination to replace real interaction. At its core is a Compositional World Model that separates functionality into (1) a controllable dynamics model that predicts multi-view future states, and (2) a progress value model that evaluates imagined outcomes to generate informative advantages for policy improvement. This compositional design allows each component to use the architecture and objective best suited for its role. RISE implements a closed-loop self-improving pipeline that generates imaginary rollouts, estimates advantages, and updates the policy entirely in imagination, with no costly additional physical interaction. Evaluated on three challenging real-world tasks, RISE achieves more than +35% absolute performance increase on dynamic brick sorting, +45% on backpack packing, and +35% on box closing compared to prior state-of-the-art methods.
## 1.6. Original Source Link
Original source: https://arxiv.org/abs/2602.11075, PDF link: https://arxiv.org/pdf/2602.11075v1, publication status: preprint.
# 2. Executive Summary
## 2.1. Background & Motivation
- **Core Problem**: Current state-of-the-art generalist robot policies are based on large VLA models trained via imitation learning (IL) on expert demonstrations. Despite scaling in model capacity and data, these models are still brittle for contact-rich, dynamic manipulation tasks. IL suffers from exposure bias: when the robot drifts off the expert trajectory, it has no recovery skills, leading to compounding errors.
- **Importance & Existing Gaps**: RL offers a natural solution to this problem, as it lets robots improve from their own successes and failures. However, on-policy RL in the real world has critical limitations: high safety risk, high time/hardware cost, and labor-intensive environment resets. Prior real-world RL relies mostly on offline data, which suffers from distribution shift that bottlenecks policy improvement. World models (which predict future outcomes from past data) have been proposed to enable RL in imagination, but existing world models have two key flaws: they prioritize visual realism over action controllability and have prohibitive inference latency, and they rely on sparse terminal rewards that do not provide dense learning signals for intermediate steps.
- **Innovative Entry Point**: RISE solves these problems with a compositional world model that factorizes world modeling into two independent sub-problems (dynamics prediction and value estimation), allowing each to be optimized for its specific role. This enables stable, efficient on-policy RL entirely in imagination, with no additional real-world interaction cost.
## 2.2. Main Contributions / Findings
1. **Framework Innovation**: RISE is the first principled framework for scalable on-policy RL of VLA policies that shifts all interaction from the physical world to imagination space, eliminating the cost and safety barriers of real-world on-policy RL.
2. **Architectural Innovation**: The core Compositional World Model design, with task-centric batching for improved dynamics controllability and combined progress regression + Temporal-Difference learning for failure-sensitive dense value estimation, provides stable, informative learning signals for policy improvement.
3. **Empirical Validation**: Rigorous evaluation on three challenging real-world manipulation tasks demonstrates that RISE significantly outperforms all existing state-of-the-art IL and RL baselines, with absolute success rate gains of 35-45%. Extensive ablation studies confirm that every core component contributes to performance improvements.
# 3. Prerequisite Knowledge & Related Work
## 3.1. Foundational Concepts
- **Vision-Language-Action (VLA) Model**: A type of foundation model for robots that takes multi-view visual observations and a natural language task instruction as input, and outputs a sequence of motor actions for the robot to execute. VLA models are pre-trained on large multi-robot datasets to generalize to new tasks.
- **Imitation Learning (IL)**: The standard training paradigm for VLA models, where the model learns to mimic expert human demonstrations. It is easy to scale, but suffers from *exposure bias*: the model never sees out-of-distribution states (drifted from the expert trajectory) during training, so it cannot recover from small deviations, leading to compounding errors.
- **Reinforcement Learning (RL)**: A trial-and-error learning paradigm where the agent learns by receiving rewards for good outcomes and penalties for bad outcomes, and updates its policy to maximize total reward. RL naturally handles exposure bias, but requires large amounts of interaction with the environment.
- **On-policy RL**: RL that collects new interaction data using the current version of the policy to update it, which provides accurate learning signals but requires large amounts of new interaction. Off-policy RL uses old pre-collected data, which saves interaction cost but suffers from distribution shift.
- **World Model**: A model trained on past robot experience that can predict future states resulting from a given sequence of actions in a current state. World models enable RL to run entirely in "imagination" (simulated by the model) without interacting with the real physical environment.
- **Advantage Function**: In RL, the advantage function `A(s, a)` quantifies how much better (or worse) action $a$ in state $s$ is compared to the average performance of the current policy in state $s$. It is used as the learning signal to update the policy to prefer higher-advantage (better) actions.
## 3.2. Previous Works
- **World Models for Robot Learning**: Early world models used low-capacity latent dynamics models that could not capture rich visual and contact dynamics for real-world manipulation. Recent work uses large generative video models for high-fidelity prediction, but most prioritize visual realism over action controllability, have very high inference latency that makes them unsuitable for use in an RL loop, and rely on sparse terminal rewards that do not provide dense learning signals. Most prior work is validated only in simulation, not on challenging real-world tasks.
- **RL for VLA Foundation Policies**: Most existing RL adaptation of VLA models runs RL in simulation, which suffers from the sim-to-real gap for real-world deployment. Real-world RL approaches mostly rely on offline data or limited real interaction, which bottlenecks improvement. Many approaches freeze most pre-trained VLA parameters and only optimize small residual components, which limits adaptability. Recent advantage-conditioned methods like RECAP rely on offline data and are not sensitive to subtle failures.
## 3.3. Technological Evolution
The field of general-purpose robot control has evolved in four stages:
1. (Pre-2022) Task-specific imitation learning: Robots trained for individual tasks, no cross-task generalization.
2. (2022-present) Scaled VLA foundation models: Large pre-trained VLA models that generalize to new tasks from language instructions, but limited by imitation learning's exposure bias.
3. (2024-present) RL post-training for VLA: Researchers attempt to improve VLA robustness with RL, but hit the barrier of high real-world interaction cost.
4. (Current frontier) World model-based imagination RL: The new direction of using world models to enable RL in imagination, which is where this paper sits. RISE advances the frontier by solving the core problems of controllability, speed, and reward signaling that plagued prior work.
## 3.4. Differentiation Analysis
Compared to prior work, RISE has three core innovations:
1. **Compositional design**: Unlike monolithic world models that do both dynamics prediction and reward estimation in a single model, RISE factorizes these two problems into independent modules, so each can be optimized for its specific role.
2. **On-policy RL entirely in imagination**: Unlike prior real-world RL that requires costly real on-policy interaction, RISE generates on-policy rollouts entirely in the world model, so no additional physical interaction is needed for policy improvement.
3. **Dense failure-sensitive advantage estimation**: Unlike prior work that uses sparse terminal rewards or only coarse progress regression, RISE combines progress regression with Temporal-Difference learning to get dense value estimates that are sensitive to subtle failures in contact-rich tasks, providing much better learning signals.
# 4. Methodology
## 4.1. Principles
The core principle of RISE is to shift the entire on-policy RL interaction loop from the physical real world into an imagined environment built from a learned compositional world model. By splitting world modeling into two independent components, RISE enables each component to use the best architecture and training objective for its role, resulting in a more accurate and efficient simulation environment for policy improvement. The full pipeline has three stages: (1) train the compositional world model on offline real-world data, (2) warm up the policy on offline data to get an initial baseline with advantage conditioning capability, (3) iteratively improve the policy via a closed loop of imaginary rollout generation and policy update, entirely in imagination.
## 4.2. Core Methodology In-depth
### 4.2.1. Problem Formulation (Preliminaries)
We first define core notation:
- $\omega_t = [m_t^1, ..., m_t^n]$: Multi-view observation at time step $t$, with $n$ camera views.
- $\mathbf{O}_t = \{o_{t-N}, ..., o_{t-1}, o_t\}$: Historical observation window of length $N$, used to capture temporal dependency.
- `\mathbf{a}_t = [a_t, a_{t+1}, ..., a_{t+H-1}] \sim \pi(\cdot | o_t, \ell)`: Action chunk of length $H$ (a sequence of $H$ consecutive actions) sampled from policy $\pi$, where $\ell$ is the natural language task instruction. Action chunking generates multiple steps of action at once for efficiency.

#### 4.2.1.1 World Model Formulation
The world model has two components:
1. **Dynamics Model $\mathcal{D}$**: Predicts future observations conditioned on historical context and action sequence:
   $$
\hat{o}_{t+1}, \ldots, \hat{o}_{t+H} = \mathcal{D} ( \mathbf{O}_t, \mathbf{a}_t )
$$
Where $\hat{o}_{t+k}$ is the predicted observation at time $t+k$.

2. **Value Model $\mathcal{V}$**: Assigns a scalar progress score (how close the observation is to task completion) to any observation conditioned on the task instruction: $\mathcal{V}(\hat{o}_t, \ell)$.

   The advantage (learning signal for RL) is calculated as the average value improvement over the action chunk, compared to the initial state:
$$
A ( o_t , \mathbf{a}_t , \ell ) = \left( \frac { 1 } { H } \sum _ { k = 1 } ^ { H } \mathcal { V } ( \hat { o } _ { t + k } , \ell ) \right) - \mathcal { V } ( o _ { t } , \ell ) ,
$$
Where:
- $A(o_t, \mathbf{a}_t, \ell)$: Advantage of action chunk $\mathbf{a}_t$ in state $o_t$ for task $\ell$.
- A positive advantage means the action chunk makes progress toward task completion, a negative advantage means it makes the state worse.

#### 4.2.1.2 RL Problem Formulation
The problem is formalized as a standard Markov Decision Process (MDP) $(\mathcal{O}, \ell, \mathcal{A}, H, r)$, where $\mathcal{O}$ is observation space, $\mathcal{A}$ is action space, and $r$ is reward function. The objective is to maximize expected total reward over trajectories:
$$
\mathcal{I} ( \pi ) = \mathbb { E } _ { \tau \sim \rho _ { \pi } } [ \sum _ { t = 0 } ^ { T } r ( o _ { t } , \mathbf { a } _ { t } ) ]
$$
Where $\tau = (o_0, \mathbf{a}_0, ..., o_T)$ is a trajectory, and $\rho_\pi(\tau)$ is the trajectory distribution induced by policy $\pi$.

RISE uses the advantage-conditioned probabilistic inference framework from prior work. The target policy distribution is constructed by weighting the reference (old) policy $\pi_{\text{ref}}$ by the probability of improvement:
$$
\hat { \pi } ( \mathbf { a } _ { t } | o _ { t } , \ell ) \propto \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } | o _ { t } , \ell ) \cdot p ( I \mid A ^ { \pi _ { \mathrm { r e f } } } ( o _ { t } , \mathbf { a } _ { t } , \ell ) ) ^ { \beta } .
$$
Where $I$ is the event of improvement. Applying Bayes' rule simplifies this to:
$$
p ( I \mid \mathbf { a } _ { t } , o _ { t } , \ell ) \propto \frac { \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } \mid I , o _ { t } , \ell ) p ( I \mid o _ { t } , \ell ) } { \pi _ { \mathrm { r e f } } ( \mathbf { a } _ { t } \mid o _ { t } , \ell ) } .
$$
Setting $\beta=1$ cancels the reference policy term, so the target policy becomes the distribution of actions that lead to improvement. Practically, this is implemented by conditioning the policy on discretized advantages.
### 4.2.2. Compositional World Model
The Compositional World Model splits functionality into two independent modules: a controllable dynamics model to predict future states, and a progress value model to estimate value for advantage calculation. The workflow is shown below (Figure 4 from the original paper):

![Fig. 4: Workflow of compositional world model. Top: Training recipe upon proper model initialization. Bottom: Inference pipeline that yields rewarded samples for policy optimization. Both modules are compatible with multi-view images. We omit text prompt for both policy and value model for brevity.](images/4.jpg)
*该图像是RISE框架的示意图，展示了从任务中心批处理到策略优化的工作流程。上部分展示了使用成功和失败数据的生成设想器与进展和TD学习模块，下部分则展示了动态模型和价值模型的整合过程，以便于生成多视图预测并优化策略。*

#### 4.2.2.1 Controllable Dynamics Model
The dynamics model requires two key properties for RL: (1) fast inference to support high-throughput training, (2) high action controllability (predictions are consistent with input actions, not just visually plausible).
- **Initialization**: Initialized from Genie Envisioner (GE) base, a pre-trained video diffusion model with a strong tradeoff between generation quality and speed. GE is ~300x faster than competing models like Cosmos: GE generates 25 multi-view observations in <2 seconds, while Cosmos takes over 10 minutes. This speed is critical for large-scale RL training.
- **Adaptation for action control**: A lightweight action encoder is added to the original text-conditioned GE, and higher noise is added to context frames during fine-tuning to improve robustness to motion blur and visual artifacts.
- **Task-Centric Batching**: Fine-tuning on heterogeneous multi-task data is unstable when batches mix many different tasks. Task-Centric Batching samples each batch from a small number of tasks, with many samples of the same task with different actions. This prioritizes learning action diversity for the same scene over scene diversity, improving action controllability.

#### 4.2.2.2 Progress Value Model
The value model requires two key properties: (1) dense signal for all intermediate states, (2) sensitivity to subtle failures in contact-rich manipulation.
- **Initialization**: Initialized from a pre-trained VLA backbone ($\pi_{0.5}$), which provides pre-existing robot-centric visual understanding and native multi-view input compatibility, unlike generic vision-language models.
- **Training Objective**: Combines two complementary loss terms:
  1. Progress regression loss, which provides a coarse dense signal of task progress:
     $$
  \mathcal { L } _ { \mathrm { p r o g } } = \mathbb { E } _ { ( o _ { t } , \ell ) \sim \mathcal { D } _ { \mathrm { e x p } } } \left[ ( \mathcal { V } ( o _ { t } , \ell ) - \ d _ { t } / \ d _ { T } ) ^ { 2 } \right] ,
  $$
  Where $d_t$ is the current timestep in an episode of length $d_T$, so $d_t/d_T$ is the fraction of the episode completed.

  2. Temporal-Difference (TD) learning loss, which adds failure sensitivity:
     $$
  \begin{array} { r l } & { \mathcal { L } _ { \mathrm { T D } } = \mathbb { E } _ { ( o _ { t } , \ell , o _ { t + 1 } ) \sim \mathcal { D } } \left[ ( \mathcal { V } ( o _ { t } , \ell ) - y _ { t } ) ^ { 2 } \right] , } \\ & { \quad y _ { t } = r _ { t } + \gamma \mathcal { V } ( o _ { t + 1 } , \ell ) , } \end{array}
  $$
  Where $\gamma$ is the discount factor, and $r_t$ is 0 for intermediate steps, +1 for end of successful episodes, and -1 for end of failed episodes. This trains the value model to distinguish success from failure.

The final value loss is:
$$
\mathcal{L}_\mathcal{V} = \mathcal{L}_{\mathrm{prog}} + \mathcal{L}_{\mathrm{TD}}
$$
This combines the dense stable signal from progress regression with the failure sensitivity from TD learning.
### 4.2.3. Policy Warm-up on Real-world Experience
Before starting the self-improvement loop, RISE warm-starts the policy on offline collected real-world data to anchor the policy to a physically plausible behavior distribution and teach it advantage conditioning:
- The policy is fine-tuned on offline data including expert demonstrations, success/failure policy rollouts, and human-intervened corrections.
- Only policy rollout data is labeled with advantages from the value model; expert demonstrations and human corrections are directly assigned the maximum advantage (optimal behavior), which improves training stability per early experiments.
- The policy is trained to be conditioned on discretized advantages, which is required for the later self-improvement step.
### 4.2.4. Closed-Loop Self-Improving Pipeline
After warm-up, the policy is iteratively improved via alternating Rollout and Training stages, entirely inside the compositional world model. The loop structure is shown in Figure 5 from the original paper:

![Fig. 5: Self-improving loop of RISE. Our learning pipeline encompasses two stages. Top: Rollout stage. Prompted with an optimal advantage, the rollout policy interacts with the world model to produce rollout data. Bottom: Training stage. The behavior policy is then trained to generate proper action under an advantage-conditioning scheme.](images/5.jpg)
*该图像是RISE系统的示意图，展示了其自我提升学习流程。图中分为两个阶段：上部为并行回滚阶段，展示了如何从观测和提示的优势中生成回滚数据；下部为训练阶段，行为策略通过评估优势进行训练以生成适当的动作。整个过程支持高效的数据生成和策略更新。*

#### 4.2.4.1 Rollout Stage
Step-by-step rollout process:
1. Sample an initial state from the warm-up offline dataset.
2. Prompt the rollout policy with the maximum (optimal) advantage to generate an action chunk intended to be optimal:
   $$
\hat { \mathbf { a } } _ { t } = \pi _ { \mathrm { r o l l o u t } } ( \mathbb { 1 } , o _ { t } , \ell ) .
$$
Where $\mathbb{1}$ denotes the maximum optimal advantage prompt.
3. Feed the historical observations and generated action chunk into the dynamics model to synthesize $H$ future imagined states.
4. Feed the imagined states into the value model to calculate the actual advantage of the action chunk (the true utility, not the prompted optimal advantage).
5. Discretize the advantage into bins for training conditioning.
6. The latest imagined state is used as input for the next rollout step, up to a maximum of 2 consecutive imaginary steps to limit error accumulation from generative models.
7. The rollout policy is updated as an Exponential Moving Average (EMA) of the latest trained behavior policy to maintain stability.

   Key difference from prior work: RISE does not need to simulate the entire task to get a terminal reward, it directly calculates chunk-wise advantage for each action chunk, which is more efficient and fits the limited prediction horizon of generative world models.

#### 4.2.4.2 Training Stage
After collecting a batch of on-policy imaginary rollout data $\langle o, \hat{a}, A \rangle$, the behavior policy is updated. The objective is to train the policy to generate action $\hat{a}$ conditioned on evaluated advantage $A$, observation $o$, and task instruction $\ell$, optimized via standard flow-matching loss (same as the base VLA model). To prevent catastrophic forgetting, training batches mix imaginary rollout data with offline labeled data, so both real and imaginary experience are used.

### 4.2.5. Implementation Notes
- Both the dynamics model and value model are only used during training, so they add **zero computational overhead** during real-world inference (deployment).
- Pre-training of the dynamics model takes 7 days on 16 NVIDIA H100 GPUs, task-specific fine-tuning takes 3 days on 8 H100s, value model training takes 1 day on 8 H100s, and policy self-improvement takes ~10k steps on 8 H100s.
# 5. Experimental Setup
## 5.1. Datasets
- **Pre-training Datasets**: Two large-scale public robot datasets: Agibot World (CC BY-NC-SA 4.0) and Galaxea (Apache 2.0). Bridge Data v2 (Creative Commons Attribution 4.0) is used for additional dynamics model evaluation.
- **Task-specific Real-world Datasets**: Collected by the authors for three evaluation tasks:
  1. Dynamic Brick Sorting: 3063 human demonstrations, 610 policy rollouts.
  2. Backpack Packing: 2478 human demonstrations, 507 policy rollouts.
  3. Box Closing: 2286 human demonstrations, 524 policy rollouts, 540 human correction data.
- **Experimental Hardware**: A dual 7-DoF AgileX bi-manual robot, with 3 cameras (two wrist cameras, one top-down global camera), shown below:

  ![Fig. 11: Experimental setup. We utilize a bi-manual platform for our tasks. Each arm possesses 6 DoF along with a 1-DoF gripper, equipped with a wrist-mounted camera. To provide a global view, a top-down camera is positioned centrally between the arms at a height of approximately $0 . 7 5 \\mathrm { ~ m ~ }$ The control frequency is set to $3 0 \\mathrm { H z }$ Top Left: We apply Gripper A for brick sorting and backpack packing, while applying Gripper B for box closing for the higher precision requirement.](images/11.jpg)
  *该图像是实验设置的示意图，展示了一个双手臂机器人平台。每个手臂具有6个自由度和1个自由度的夹具，腕部安装了摄像头。为了提供全局视图，顶部中央位置有一台高约0.75米的顶部摄像头。该系统以30Hz的频率进行控制，左上角的Gripper A用于砖块排序和背包打包，而Gripper B则用于更高精度要求的箱子关闭。*

All three tasks are challenging contact-rich, dynamic manipulation tasks, which are exactly the use case RISE is designed for, so they effectively validate the method's performance.
## 5.2. Evaluation Metrics
### 5.2.1. Policy Performance Metrics
1. **Success Rate (%)**:
   - Concept: Percentage of independent evaluation trials that fully complete the task, the primary overall performance metric.
   - Formula:
     $$
   \text{Success Rate} = \frac{\text{Number of successfully completed trials}}{\text{Total number of evaluation trials}} \times 100\%
   $$
   All evaluations use 20 independent trials per method.

2. **Stage-wise Score**:
   - Concept: For long-horizon multi-stage tasks, binary success/failure does not capture incremental progress. This metric assigns points to each completed sub-goal, giving a fine-grained comparison of how far the policy progresses before failing. Maximum score is 10 for all tasks, per the rubric below:

     <table>
     <thead>
     <tr>
     <th>Task</th>
     <th>Sub-goals</th>
     <th>Total</th>
     <th>Score per step</th>
     </tr>
     </thead>
     <tbody>
     <tr>
     <td>Dynamic Brick Sorting</td>
     <td>Grasp brick, Place in matched bin, Workspace cleared</td>
     <td>10</td>
     <td>1.0 per grasp/place, 10.0 max for full clearance</td>
     </tr>
     <tr>
     <td>Backpack Packing</td>
     <td>Open bag & Insert items, Lift to settle contents, Zip halfway, Zip fully</td>
     <td>10</td>
     <td>2.5, 5.0, 7.5, 10.0 for completed steps</td>
     </tr>
     <tr>
     <td>Box Closing</td>
     <td>Load cup, Fold side flaps, Fold rear flap, Tuck locking tab</td>
     <td>10</td>
     <td>2.5, 5.0, 7.5, 10.0 for completed steps</td>
     </tr>
     </tbody>
     </table>

### 5.2.2. Dynamics Model Evaluation Metrics
1. **PSNR (Peak Signal-to-Noise Ratio)**: Measures pixel-level reconstruction quality, higher = better. Formula: $\text{PSNR} = 10 \log_{10}\left(\frac{\text{MAX}_I^2}{\text{MSE}}\right)$, where $\text{MAX}_I$ is maximum pixel value and MSE is mean squared error between predicted and ground truth pixels.
2. **SSIM (Structural Similarity Index)**: Measures structural similarity between predicted and ground truth frames, higher = better, range 0-1.
3. **LPIPS (Learned Perceptual Image Patch Similarity)**: Measures perceptual similarity using deep features, lower = better.
4. **FVD (Frechet Video Distance)**: Measures similarity between the distribution of generated and real videos, lower = better.
5. **EPE (End-Point Error)**: Measures motion prediction error, lower = better action controllability.
## 5.3. Baselines
All baselines are built on the same pre-trained $\pi_{0.5}$ VLA backbone for fair comparison, with matched compute budget:
1. **$\pi_{0.5}$**: Vanilla pre-trained VLA fine-tuned only on task demonstrations via imitation learning, the base baseline.
2. **$\pi_{0.5}$ + DAgger**: Standard interactive imitation learning with on-policy human corrections to fix exposure bias.
3. **$\pi_{0.5}$ + PPO**: Standard online real-world RL via Proximal Policy Optimization, the standard online RL baseline.
4. **$\pi_{0.5}$ + DSRL**: Recent sample-efficient real-world RL method that steers frozen VLA policies, state-of-the-art sample-efficient RL baseline.
5. **RECAP**: Recent advantage-conditioned offline RL for VLA, state-of-the-art offline RL baseline.
# 6. Results & Analysis
## 6.1. Core Results Analysis
RISE significantly outperforms all baselines on all three real-world tasks:
- Vanilla VLA ($\pi_{0.5}$) only achieves 30-35% success rate, as expected for imitation-only training.
- Online RL baselines (PPO, DSRL) actually degrade performance compared to vanilla VLA, due to unstable training and distribution shift.
- RECAP (best prior offline RL baseline) improves over vanilla VLA, but still falls far behind RISE.
- RISE achieves 85% success on dynamic brick sorting, 85% on backpack packing, and 95% on box closing, which is a 35-50% absolute improvement over vanilla VLA and 30-45% over the best prior baseline.
## 6.2. Data Presentation (Tables)
The following are the main policy performance results from Table I of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="2">Dynamic Brick Sorting</th>
<th colspan="2">Backpack Packing</th>
<th colspan="2">Box Closing</th>
</tr>
<tr>
<th>Succ. (%)</th>
<th>Score</th>
<th>Succ. (%)</th>
<th>Score</th>
<th>Succ. (%)</th>
<th>Score</th>
</tr>
</thead>
<tbody>
<tr>
<td>$\pi_{0.5}$ [8]</td>
<td>35.00</td>
<td>8.28</td>
<td>30.00</td>
<td>4.25</td>
<td>35.00</td>
<td>7.50</td>
</tr>
<tr>
<td>$\pi_{0.5}$+DAgger [73, 45]</td>
<td>15.00</td>
<td>6.10</td>
<td>50.00</td>
<td>7.00</td>
<td>40.00</td>
<td>7.50</td>
</tr>
<tr>
<td>$\pi_{0.5}$+PPO [75]</td>
<td>10.00</td>
<td>7.68</td>
<td>35.00</td>
<td>5.88</td>
<td>10.00</td>
<td>4.75</td>
</tr>
<tr>
<td>$\pi_{0.5}$+DSRL [80]</td>
<td>10.00</td>
<td>6.65</td>
<td>10.00</td>
<td>3.50</td>
<td>10.00</td>
<td>7.63</td>
</tr>
<tr>
<td>RECAP [2]</td>
<td>50.00</td>
<td>9.00</td>
<td>40.00</td>
<td>6.13</td>
<td>60.00</td>
<td>8.13</td>
</tr>
<tr>
<td>RISE (Ours)</td>
<td>85.00</td>
<td>9.78</td>
<td>85.00</td>
<td>9.50</td>
<td>95.00</td>
<td>9.88</td>
</tr>
</tbody>
</table>

The following are dynamics model comparison results from Table V of the original paper:

<table>
<thead>
<tr>
<th>Method</th>
<th>PSNR ↑</th>
<th>LPIPS ↓</th>
<th>SSIM ↑</th>
<th>FVD ↓</th>
<th>EPE ↓</th>
</tr>
</thead>
<tbody>
<tr>
<th colspan="6">Experiment #1: Fine-tuning on real-world tasks</th>
</tr>
<tr>
<td>Cosmos</td>
<td>21.17</td>
<td>0.14</td>
<td>0.79</td>
<td>97.90</td>
<td>1.21</td>
</tr>
<tr>
<td>GE</td>
<td>21.16</td>
<td>0.11</td>
<td>0.79</td>
<td>85.72</td>
<td>1.05</td>
</tr>
<tr>
<td>RISE (w/o Task-Centric)</td>
<td>22.67</td>
<td>0.08</td>
<td>0.80</td>
<td>61.22</td>
<td>0.68</td>
</tr>
<tr>
<td>RISE (Ours)</td>
<td>23.90</td>
<td>0.07</td>
<td>0.82</td>
<td>66.84</td>
<td>0.54</td>
</tr>
<tr>
<th colspan="6">Experiment #2: Fine-tuning on Bridge dataset</th>
</tr>
<tr>
<td>Cosmos</td>
<td>21.32</td>
<td>0.14</td>
<td>0.80</td>
<td>73.21</td>
<td>1.18</td>
</tr>
<tr>
<td>GE</td>
<td>21.47</td>
<td>0.12</td>
<td>0.79</td>
<td>64.55</td>
<td>0.96</td>
</tr>
<tr>
<td>RISE (w/o Task-Centric)</td>
<td>22.61</td>
<td>0.10</td>
<td>0.78</td>
<td>49.07</td>
<td>0.72</td>
</tr>
<tr>
<td>RISE (Ours)</td>
<td>23.68</td>
<td>0.10</td>
<td>0.82</td>
<td>45.21</td>
<td>0.64</td>
</tr>
</tbody>
</table>

RISE's dynamics model outperforms all prior generative world models on all metrics, especially EPE (action controllability), confirming the effectiveness of the task-centric design. Qualitative comparison below shows RISE generates more physically consistent predictions:

![Fig. 6: Qualitative Comparison on Dynamics Models. Cosmos \[1\] and Genie Envisioner \[59\] suffer from geometric distortion, motion blurring, and physical inconsistency, whereas our method showcases temporally coherent and physically consistent results with Ground Truth (GT).](images/6.jpg)
*该图像是图表，展示了在动态模型上的定性比较。最上方为真实值（GT），中间为RISE方法，底部为Cosmos和GE方法。RISE方法展示了更佳的一致性与物理拟真性，而Cosmos和GE则存在几何扭曲、模糊和动作不一致的问题。*

## 6.3. Ablation Studies / Parameter Analysis
All ablations are conducted on the most challenging dynamic brick sorting task.

### 6.3.1 Offline data mixing ratio
Results for different offline data ratios (rest is imaginary rollout data):

<table>
<thead>
<tr>
<th>Offline Ratio</th>
<th>Complete Succ. (%)</th>
<th>Score</th>
</tr>
</thead>
<tbody>
<tr>
<td>0.1</td>
<td>5.00</td>
<td>1.35</td>
</tr>
<tr>
<td>0.3</td>
<td>25.00</td>
<td>7.03</td>
</tr>
<tr>
<td>0.6</td>
<td>50.00</td>
<td>8.32</td>
</tr>
<tr>
<td>0.9</td>
<td>30.00</td>
<td>7.90</td>
</tr>
</tbody>
</table>

Performance peaks at 0.6: too little offline data leads to catastrophic forgetting (success rate drops to 5%), too much offline data leads to over-regularization and limited exploration, so a balanced mix is optimal.

### 6.3.2 Effect of online signals
Results for variants with different online components:

<table>
<thead>
<tr>
<th>Online Action</th>
<th>Online State</th>
<th>Complete Succ. (%)</th>
<th>Score</th>
</tr>
</thead>
<tbody>
<tr>
<td>×</td>
<td>×</td>
<td>35.00</td>
<td>6.98</td>
</tr>
<tr>
<td>√</td>
<td>×</td>
<td>40.00</td>
<td>8.73</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td>70.00</td>
<td>9.43</td>
</tr>
</tbody>
</table>

Both online actions (explore new actions) and online imagined states (expand state distribution) contribute large performance gains, confirming that world model-generated on-policy data is critical for improvement.

### 6.3.3 Effect of core modules
Ablation of each core component:

<table>
<thead>
<tr>
<th>Variant</th>
<th>Complete Succ. (%)</th>
<th>Score</th>
</tr>
</thead>
<tbody>
<tr>
<td>w/o dynamics pre-training</td>
<td>15.00</td>
<td>7.43</td>
</tr>
<tr>
<td>w/o task-centric batching</td>
<td>40.00</td>
<td>8.78</td>
</tr>
<tr>
<td>w/o progress loss (value)</td>
<td>50.00</td>
<td>8.78</td>
</tr>
<tr>
<td>w/o TD loss (value)</td>
<td>35.00</td>
<td>8.38</td>
</tr>
<tr>
<td>Full RISE</td>
<td>70.00</td>
<td>9.43</td>
</tr>
</tbody>
</table>

Every core component contributes significantly to performance: removing any component drops success rate by 20-55%, confirming the design is well-motivated.

### 6.3.4 Learning dynamics comparison
Even with extended training, baselines cannot reach RISE's performance: RISE achieves 85% success after only 9k steps, while RECAP saturates at 50% and DSRL at 10%, as shown in the learning curve below:

![Fig. 8: Learning dynamics of RL alternatives. Compared to RECAP \[2\] and DSRL \[80\], RISE yields significantly higher results, which cannot be attained by the competing methods even with extended training \[2\] and increased realworld interactions \[80\].](images/8.jpg)
*该图像是一个图表，展示了不同强化学习算法（RISE、RECAP 和 DSRL）在训练步骤（k）上的成功率和得分变化情况。RISE在大多数训练步骤中显示出明显更高的成功率，表明其在动态操作任务中的优势。*

# 7. Conclusion & Reflections
## 7.1. Conclusion Summary
RISE is a novel framework for self-improving VLA robot policies that enables on-policy reinforcement learning entirely in imagination via a compositional world model, eliminating the high cost, safety risk, and reset overhead of real-world on-policy RL. The compositional design separates dynamics prediction and value estimation, allowing each component to be optimized for its specific role. Extensive experiments on three challenging real-world contact-rich manipulation tasks show that RISE achieves 35-45% absolute success rate gains over prior state-of-the-art methods, and ablation studies confirm that every core component contributes to performance.
## 7.2. Limitations & Future Work
The authors identify the following key limitations:
1. **Imagination-Realism Gap**: Performance is limited by world model accuracy. RISE still generates physically implausible transitions for rare or underrepresented scenarios.
2. **Data Balance Tuning**: The optimal ratio of offline real data to imaginary simulated data is task-dependent and requires manual tuning, and the general principles for balancing are not yet fully understood.
3. **High Computational Cost**: RISE shifts the bottleneck from physical interaction cost to computational cost: training high-fidelity world models requires many GPU days, which is prohibitive for compute-constrained settings.

   Future directions suggested by the authors:
- Add uncertainty awareness and explicit physical/geometric constraints to the world model to reduce the imagination-realism gap.
- Study general principles for balancing real and simulated data to reduce manual tuning.
- Improve world model efficiency to reduce computational cost.
- Integrate RISE into broader robot data ecosystems to combine model-based RL with scarce real-world interaction.
## 7.3. Personal Insights & Critique
- **Impact**: This work makes a very important contribution to robotic foundation model post-training, solving a long-standing problem of how to get the benefits of on-policy RL without the cost of real-world interaction. The compositional design is a clever, elegant solution to the limitations of monolithic world models, and the empirical validation on real-world tasks is much stronger than most prior world model work that is only tested in simulation.
- **Transferability**: The core idea of compositional world modeling for imagination-based RL can be transferred to many other embodied AI domains beyond robotic manipulation, such as autonomous driving, humanoid locomotion, and interactive navigation, where real-world interaction is also costly and risky.
- **Potential Improvements**: One natural future improvement is to add occasional small-scale real-world interaction to fine-tune the world model over time, which would gradually reduce the imagination-realism gap as the policy improves. Another improvement is to explore parameter-efficient fine-tuning methods for the world model to reduce computational cost, making the approach accessible to more research groups.
- **Broader Impact**: This work opens up a promising new direction for scalable self-improving robot intelligence, where robots can continuously improve their policies in imagination without human intervention or costly physical trial-and-error, which will accelerate the development of robust, general-purpose robots for real-world deployment.