# 1. Bibliographic Information

## 1.1. Title
The title of the paper is "WoVR: World Models as Reliable Simulators for Post-Training VLA Policies with RL". The central topic is the development of a reinforcement learning framework named WoVR that utilizes learned world models as reliable simulators to fine-tune Vision-Language-Action (VLA) models, addressing the issue of hallucination in imagined environments.

## 1.2. Authors
The authors are Zhennan Jiang, Shangqing Zhou, Yutong Jiang, Zefang Huang, Mingjie Wei, Yuhui Chen, Tianxing Zhou, Zhen Guo, Hao Lin, Quanlu Zhang, Yu Wang, Haoran Li, Chao Vu, and Dongbin Zhao.
*   **Research Backgrounds & Affiliations:**
    *   **Tsinghua University:** Yu Wang (Corresponding author), Chao Vu (Corresponding author).
    *   **Institute of Automation, Chinese Academy of Sciences:** Zhennan Jiang, Shangqing Zhou, Yuhui Chen, Haoran Li, Dongbin Zhao (Corresponding author).
    *   **University of Chinese Academy of Sciences:** Zhennan Jiang, Shangqing Zhou, Yuhui Chen, Haoran Li.
    *   **Zhongguancun Academy:** Zhennan Jiang, Zefang Huang, Mingjie Wei, Tianxing Zhou, Dongbin Zhao.
    *   **Infinigence AI:** Zhen Guo, Hao Lin, Quanlu Zhang.
        The team consists of researchers from top Chinese academic institutions and an AI research company, indicating a strong collaboration between academia and industry in the field of robotics and embodied AI.

## 1.3. Journal/Conference
The paper is currently available as a preprint on arXiv (arXiv:2602.13977). The provided metadata indicates a publication date of February 15, 2026. As a preprint, it has not yet been published in a specific journal or conference proceedings, but it originates from reputable institutions known for significant contributions to computer vision and robotics.

## 1.4. Publication Year
2026 (based on the provided UTC timestamp).

## 1.5. Abstract
The paper addresses the challenge of applying Reinforcement Learning (RL) to Vision-Language-Action (VLA) models, which is often hindered by the high cost of real-world interaction. While using learned world models as simulators offers a solution, these models suffer from "hallucination"—systematic errors in imagined rollouts that corrupt the RL optimization signal. The authors propose **WoVR**, a framework that explicitly regulates interaction with imperfect world models. It introduces three key mechanisms: a stabilized action-conditioned video world model, Keyframe-Initialized Rollouts (KIR) to reduce error depth, and a Policy-Aligned Co-Evolution (PACE) strategy to maintain alignment between the policy and the simulator. Experiments on LIBERO benchmarks and real-world robots show significant improvements, with success rates increasing by over 29 points on LIBERO and 30 points in real-world tasks, demonstrating that world models can serve as practical simulators when hallucination is controlled.

## 1.6. Original Source Link
*   **arXiv Link:** https://arxiv.org/abs/2602.13977
*   **PDF Link:** https://arxiv.org/pdf/2602.13977v1
*   **Publication Status:** Preprint.

# 2. Executive Summary

## 2.1. Background & Motivation
**Core Problem:**
The core problem is the difficulty of performing Reinforcement Learning (RL) for robotic manipulation using Vision-Language-Action (VLA) models. While RL promises to unlock capabilities beyond simple imitation learning, it requires massive amounts of interaction data. Collecting this data in the real world is expensive, slow, and impractical. Using learned world models as simulators is a promising alternative, but these models are imperfect. They suffer from "hallucination"—where the imagined state diverges from reality—and "long-horizon error accumulation," where small errors compound over time, leading to physically incorrect predictions.

**Importance & Challenges:**
This problem is critical because it represents the bottleneck for advancing robotic intelligence. Current VLA models are limited by the data they imitate. RL is the natural next step, but the "sim-to-real" gap and the cost of physical interaction prevent deployment. Existing world-model-based RL approaches often treat the simulator as a drop-in replacement for the real world, failing to account for the fact that the simulator *hallucinates*. If a policy learns to exploit these hallucinations (e.g., thinking it succeeded when it didn't), it will fail catastrophically when deployed on a real robot.

**Innovative Idea:**
The paper's entry point is to shift the perspective from "building a perfect world model" to "managing an imperfect one." The authors argue that hallucination is inevitable and that the solution lies in a *reliability-driven* framework. WoVR introduces mechanisms to control how the RL algorithm interacts with the simulator, specifically by shortening the effective prediction horizon and keeping the simulator aligned with the evolving policy.

## 2.2. Main Contributions / Findings
**Primary Contributions:**
1.  **Problem Identification:** The authors formally identify hallucination in closed-loop imagined interaction as a fundamental reliability challenge for world-model-based RL, explaining how it corrupts the optimization signal.
2.  **WoVR Framework:** They propose a comprehensive framework with three distinct components:
    *   **Simulator Level:** A stabilized, action-conditioned video world model using dual-channel injection and first-frame anchoring.
    *   **Interaction Level:** Keyframe-Initialized Rollouts (KIR) to reduce error depth and masked GRPO for optimization.
    *   **Alignment Level:** Policy-Aligned Co-Evolution (PACE) to refine the world model as the policy improves.
3.  **Empirical Validation:** They provide extensive experimental validation on LIBERO benchmarks and real-world hardware, demonstrating state-of-the-art performance.

**Key Conclusions:**
The findings conclude that learned world models *can* serve as practical simulators for reinforcement learning, but only if hallucination is explicitly regulated. The results show that WoVR enables stable long-horizon rollouts and effective policy optimization entirely in imagination, leading to substantial performance gains (e.g., +29.3% on LIBERO, +30.0% on real robots) over imitation learning and other RL baselines.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp several foundational concepts in robotics and machine learning:

*   **Vision-Language-Action (VLA) Models:** These are large neural networks that take visual inputs (images/video) and language instructions (text prompts) as input and output robotic actions (e.g., joint movements or end-effector commands). They bridge the gap between high-level human intent and low-level robot control.
*   **Reinforcement Learning (RL):** A machine learning paradigm where an agent learns to make decisions by performing actions in an environment and receiving rewards or penalties. The goal is to maximize the cumulative reward over time.
*   **Imitation Learning (IL):** A specific type of learning where the agent tries to mimic the behavior of an expert (e.g., a human teleoperator) by learning from demonstration data. It is often easier than RL but limited by the quality of the demonstrations.
*   **World Models:** In the context of AI, a world model is a learned representation of the environment's dynamics. It predicts the future state of the world given the current state and an action. In this paper, it refers to a generative video model that simulates the future frames of a robot's camera based on the current frame and the robot's action.
*   **Hallucination:** In generative AI, hallucination refers to the generation of content that is nonsensical or unfaithful to the input or reality. In this paper, it specifically refers to the world model predicting physically impossible state transitions (e.g., an object teleporting) or predicting success when the action would actually fail.
*   **Diffusion Models:** A class of generative models that learn to create data (like images or videos) by reversing a process of gradually adding noise. They are known for high-quality generation.
*   **Rectified Flow:** A specific training objective for generative models that aims to transform noise into data by learning a straight-line (or "rectified") path in the latent space, often leading to faster and more stable sampling than standard diffusion.
*   **Group Relative Policy Optimization (GRPO):** An RL algorithm (a variant of PPO) often used for large language models. It optimizes a policy by comparing the performance of a group of sampled trajectories relative to each other, rather than relying on a separate value network to estimate absolute advantages.

## 3.2. Previous Works
The paper discusses several key areas of prior work:

*   **Online RL Fine-tuning for VLA:** Methods like PPO and GRPO have been used to fine-tune VLA models. However, these require massive parallel environments. Works like *RLinf* and *SimpleVLA-RL* attempt to scale this, but physical hardware remains a bottleneck.
*   **World Models:** Large-scale models like *OpenSora* and *Wan* have shown impressive video generation capabilities. However, they are not inherently action-controllable for robotics. Prior works like *EVAC* and *World-Env* have attempted to condition these models on robot actions, often using techniques like AdaLN (Adaptive Layer Norm) or cross-attention.
*   **World Models as Simulators:** Approaches like *World-Env* and *WMPO* (World Model-based Model-based Policy Optimization) have started using world models to replace physics simulators for RL. However, the authors argue these methods treat the world model as a "black box" simulator without addressing the compounding errors that arise during long-horizon rollouts.

**Crucial Formula for Context:**
To understand the action conditioning mechanism, it is helpful to understand the standard **Attention Mechanism**, which is the backbone of the Transformer architecture used in the VLA and World Model:
$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$
Where $Q$, $K$, and $V$ are Query, Key, and Value matrices. In this paper, the authors modify how inputs (like actions) are projected into these `Q, K, V` matrices to influence the generation process.

## 3.3. Technological Evolution
The field has evolved from:
1.  **Manual Control / Hard-coded Rules:** Robots performed fixed sequences.
2.  **Imitation Learning:** Robots learned from human demos (BC, IL).
3.  **Online RL in Sim:** Robots learned via trial and error in physics engines (Isaac Gym, MuJoCo).
4.  **VLA + RL in Real:** Attempts to apply RL directly to large VLA models on real robots (expensive, slow).
5.  **World Model-based RL (Current State):** Replacing the physics engine with a learned video generator. This paper addresses the reliability gap in this latest step.

## 3.4. Differentiation Analysis
**Core Differences:**
*   **vs. Standard World Models:** Unlike generic video generators (like Sora), WoVR's model is specifically designed for *action-controllability* and *rollout stability* using dual-channel injection and first-frame anchoring.
*   **vs. WMPO / World-Env:** These baselines essentially plug a world model into a standard RL loop. WoVR differentiates itself by explicitly acknowledging the simulator is flawed. It introduces **Keyframe-Initialized Rollouts (KIR)** to prevent the policy from learning from long, drifting hallucinations, and **PACE** to update the simulator based on the policy's behavior, ensuring they stay aligned.

# 4. Methodology

## 4.1. Principles
The core principle of WoVR is **Reliability-Driven Reinforcement Learning**. Instead of striving for a "perfect" world model (which is currently impossible), WoVR accepts that the model will hallucinate and designs a system that is robust to these imperfections. It operates on three levels:
1.  **Simulator Design:** Make the world model as stable and controllable as possible to minimize initial error.
2.  **Interaction Protocol:** Design the RL loop to minimize the *depth* of errors (don't let errors compound for too long) and ignore "hallucinated success."
3.  **Dynamic Alignment:** Continuously align the world model with the policy's current behavior to prevent the policy from drifting into "unknown territories" of the world model where hallucination is high.

## 4.2. Core Methodology In-depth (Layer by Layer)

### 4.2.1. Stabilized Action-Conditioned World Model
The first component of WoVR is the construction of the simulator itself. The goal is to generate future video frames conditioned on robot actions in a way that remains stable over long sequences.

**Backbone and Action Conditioning:**
The model is built upon the **Wan2.2-TI2V-5B** video diffusion backbone. To make it respond to robot actions, the authors use a **Dual-Channel Action Injection** design.
*   **Channel 1 (Local Modulation):** Action embeddings are fused with diffusion timestep embeddings and applied via **AdaLN-Zero** (Adaptive Layer Norm with Zero initialization) modulation. This allows the action to directly shape the denoising features at a local level.
*   **Channel 2 (Global Context):** The original cross-attention operator is retained, but instead of conditioning on text descriptions, it conditions on action embeddings. This provides a global influence of the action across the network layers.

**First-Frame Anchoring for Rollout Stability:**
To prevent the scene from drifting or collapsing over long sequences (a common issue in autoregressive generation), the model uses a **First-Frame Anchored** context. During inference at step $t$, the model conditions on a context window containing the initial frame of the episode $o_0$ and the most recent memory frames $o_{t'-c':t'}$.
*   **Mechanism:** By keeping the first frame $o_0$ in the attention window, the self-attention heads can constantly refer back to the original scene layout, acting as a "grounding" anchor.

**Training Objective (Rectified Flow):**
The world model is trained using the Rectified Flow objective. This is a specific type of flow-matching objective often used to train diffusion models efficiently.
Let $x_1$ be the target future latents (the real video frames in latent space) and $x_0 \sim \mathcal{N}(0, \mathbf{I})$ be pure noise. A time $t \in [0, 1]$ is sampled. The intermediate latent $x_t$ is calculated (typically $x_t = (1-t)x_0 + t x_1$). The model $u$ (parameterized by $\phi$) is trained to predict the velocity vector $v_t$ (which is the direction from noise to data, $v_t = x_1 - x_0$).

The loss function is defined as:
$$ \mathcal{L} = \mathbb{E}_{x_0, x_1, c, t} \left[ \left\| u(x_t, c, t; \phi) - v_t \right\|^2 \right] $$

**Symbol Explanation:**
*   $\mathcal{L}$: The total loss value to be minimized.
*   $\mathbb{E}$: The expectation operator, averaging over the data distribution.
*   $x_0$: The noise sample.
*   $x_1$: The ground truth target data (future video latents).
*   $c$: The conditioning information, which includes the visual context (frames) and the action embeddings.
*   $t$: The sampled timestep.
*   $u(\cdot; \phi)$: The neural network (world model) with parameters $\phi$.
*   $v_t$: The velocity vector, representing the straight line path from noise to data at time $t$.

**Noisy Context Augmentation:**
To bridge the gap between training (where context is clean) and inference (where context is self-generated and potentially noisy), the authors inject noise into the non-reference context latents during training. This makes the model robust to imperfect inputs during rollouts.

The following figure (Figure 3 from the original paper) illustrates the architecture of this action-conditioned world model:

![Figure 3: Architecture of the proposed action-conditioned world model. The world model is built upon a video diffusion backbone and conditioned on actions via a dual-channel action injection design, enabling frame-level controllability and stable chunk-by-chunk autoregressive generation for long-horizon imagined rollouts.](images/3.jpg)
*该图像是示意图，展示了提议的基于动作条件的世界模型架构。该架构基于视频扩散骨干，利用双通道动作注入设计，实现帧级可控性和稳定的逐块自回归生成，适用于长远程想象的滚动过程。*

### 4.2.2. Hallucination-Aware Policy Optimization in Imagination
Once the simulator is built, WoVR optimizes the VLA policy within it. The key challenge here is that errors in the world model accumulate. If a rollout starts from the very beginning ($o_0$) and lasts for 100 steps, a small error at step 1 can make the prediction at step 100 completely wrong.

**Keyframe-Initialized Rollouts (KIR):**
To solve this, WoVR does not always start rollouts from the initial state. Instead, it initializes a portion of rollouts from **Keyframes** ($o_k$). These keyframes are intermediate states, often near critical moments or failure states encountered by the current policy.
*   **Intuition:** By starting closer to the "action," the model has to predict fewer steps into the future. This reduces the "effective error depth," making the simulation more reliable for the specific decision the policy needs to learn.

**Masked GRPO:**
The policy is updated using Group Relative Policy Optimization (GRPO). The authors modify the standard GRPO objective to handle hallucinations.
*   **Masking:** If the world model predicts a "success" (reward=1), the rollout is often masked or stopped because the model might be hallucinating success (predicting the task is done when it isn't).
*   **Normalization:** Trajectories are normalized by their valid length $T_i^{valid}$.

    The optimization objective is defined as:
$$ J_{\mathrm{GRPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{T_i^{\mathrm{valid}}} \sum_{t=1}^{T_i^{\mathrm{valid}}} \operatorname*{min} \Bigl( \rho_t^{(i)}(\theta) \hat{A}^{(i)}, \mathrm{clip} \Bigl( \rho_t^{(i)}(\theta), 1 - \epsilon, 1 + \epsilon \Bigr) \hat{A}^{(i)} \Bigr) \right] $$

**Symbol Explanation:**
*   $J_{\mathrm{GRPO}}(\theta)$: The objective function to maximize with respect to policy parameters $\theta$.
*   $\mathbb{E}$: Expectation over sampled trajectory groups.
*   $G$: The number of trajectories in a group (Group size).
*   $T_i^{\mathrm{valid}}$: The valid length of trajectory $i$ (steps before masking or termination).
*   $\rho_t^{(i)}(\theta)$: The probability ratio $\frac{\pi_\theta(a_t^{(i)} | o_t^{(i)}, l)}{\pi_{\theta_{\mathrm{old}}}(a_t^{(i)} | o_t^{(i)}, l)}$, comparing the new policy to the old policy.
*   $\hat{A}^{(i)}$: The group-relative advantage for trajectory $i$, calculated as $R(\tau^{(i)}) - \frac{1}{G} \sum_{j=1}^{G} R(\tau^{(j)})$.
*   $\mathrm{clip}(\cdot, 1-\epsilon, 1+\epsilon)$: A clipping function that constrains the ratio $\rho$ to the range $[1-\epsilon, 1+\epsilon]$ to prevent large policy updates.
*   $\epsilon$: The clipping hyperparameter (e.g., 0.2).

    The following figure (Figure 5 from the original paper) illustrates the concept of Keyframe-Initialized Rollouts:

    ![Figure 5: Illustration of the effect of Keyframe-Initialized Rollouts (KIR). Starting from the initial state, long-horizon rollouts accumulate prediction errors in early stages, leading to hallucinated success that contradicts the ground-truth failure. In contrast, Keyframe-Initialized Rollouts initialize rollouts near critical states, enabling physically consistent predictions that correctly model failure, which in turn facilitates more efficient and stable policy learning.](images/5.jpg)
    *该图像是示意图，展示了Keyframe-Initialized Rollouts (KIR) 的效果。上部分为真实情况 (GT)，下部分为初始状态滚动和KIR的对比，初始状态滚动在早期阶段积累预测误差，导致虚假的成功，而KIR使得预测更一致，能够正确反映失败，从而促进了更有效和稳定的策略学习。*

### 4.2.3. PACE: Policy-Aligned Co-Evolution
The final component addresses **Distribution Shift**. As the policy improves via RL, it starts taking actions that are different from the data used to train the initial world model. The world model might not know how to react to these new actions, leading to poor predictions.

**PACE Strategy:**
WoVR introduces **PACE** (Policy-Aligned Co-Evolution). Instead of keeping the world model frozen, it is periodically refined.
*   **Process:**
    1.  Train an initial world model ($\mathrm{WM}_{\mathrm{Base}}$) using data from the base policy.
    2.  Optimize the policy inside $\mathrm{WM}_{\mathrm{Base}}$.
    3.  Collect a small set of rollouts using the *updated* policy.
    4.  Use these new rollouts to refine the world model into $\mathrm{WM}_{\mathrm{Evo}}$.
*   **Frequency:** This happens at low frequency (e.g., once or twice during training), distinguishing it from traditional Model-Based RL which updates the dynamics model constantly. This balances stability with alignment.

    The following figure (Figure 2 from the original paper) provides an overview of the entire WoVR framework:

    ![Figure 2: Overview of WoVR. WoVR builds a reliability-driven reinforcement learning framework entirely around the learned world model. It first strengthens the world model as a controllable simulator, ensuring rollout-stable and action-responsive generation. On top of this simulator, it designs a reliable interaction protocol via Keyframe-Initialized Rollouts (KIR) and masked GRPO to reduce effective error depth and prevent optimization on hallucinated success. Finally, it maintains policy-model alignment through PACE, which co-evolves the world model with the evolving policy to mitigate distribution shift and preserve simulator reliability.](images/2.jpg)
    *该图像是WoVR框架的示意图，展示了基于学习的世界模型的可靠强化学习流程。图中包含三个主要部分：稳定的动作条件世界模型、意识到幻觉的策略优化，以及策略对齐的共同进化策略。该框架通过关键帧初始化回路和合作演化来减少错误深度并保持模型与策略的对齐。*

# 5. Experimental Setup

## 5.1. Datasets
The experiments utilize both simulation and real-world data.

*   **LIBERO Benchmark:**
    *   **Source:** LIBERO is a benchmark suite designed for lifelong robot learning.
    *   **Suites Used:** The paper uses four specific suites: **Spatial**, **Object**, **Goal**, and **Long**.
    *   **Characteristics:** These tasks involve robotic manipulation (e.g., picking and placing objects). The "Long" suite specifically tests long-horizon planning capabilities.
    *   **Usage:** Used for training the world model (3,000 trajectories) and evaluating policy performance.
*   **Real-World Data:**
    *   **Source:** Collected via teleoperation on a Franka Emika Panda robot.
    *   **Tasks:** "Pick Banana" and "Pick Bread".
    *   **Scale:** 10 teleoperated demonstrations for pre-training the base VLA, and 150 rollouts for training the world model.

## 5.2. Evaluation Metrics
The paper uses a variety of metrics to evaluate both the quality of the generated video (world model) and the success of the robot policy.

### 5.2.1. Video Generation Metrics (World Model Quality)
These metrics measure how close the imagined video is to the real video.

1.  **LPIPS (Learned Perceptual Image Patch Similarity)**
    *   **Conceptual Definition:** Measures perceptual similarity between two images using deep features from a pre-trained network (like VGG). Unlike pixel-wise metrics (like MSE), LPIPS aligns with human perception, focusing on textures and edges rather than exact pixel matches. Lower is better.
    *   **Mathematical Formula:**
        $$ d(x, x_0) = \sum_l \frac{1}{H_l W_l} \sum_{h,w} w_l \cdot |y^l_{hw} - \hat{y}^l_{hw}|^2 $$
    *   **Symbol Explanation:**
        *   $x, x_0$: The two images being compared.
        *   $l$: The layer index in the deep network.
        *   $H_l, W_l$: Height and width of the feature maps at layer $l$.
        *   $w_l$: A learned weight for layer $l$.
        *   $y^l_{hw}, \hat{y}^l_{hw}$: The feature vector activations at position `(h,w)` in layer $l$ for the two images.

2.  **FID (Fréchet Inception Distance)**
    *   **Conceptual Definition:** Calculates the distance between two distributions of images (real vs. generated). It computes the Fréchet distance between two multivariate Gaussians fitted to the Inception network features of the two datasets. It measures both the quality and diversity of generated images. Lower is better.
    *   **Mathematical Formula:**
        $$ FID(r, g) = \| \mu_r - \mu_g \|^2 + Tr(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}) $$
    *   **Symbol Explanation:**
        *   `r, g`: The real and generated image distributions.
        *   $\mu_r, \mu_g$: The mean feature vectors of the real and generated sets.
        *   $\Sigma_r, \Sigma_g$: The covariance matrices of the features of the real and generated sets.
        *   $Tr(\cdot)$: The trace of a matrix (sum of diagonal elements).

3.  **FVD (Fréchet Video Distance)**
    *   **Conceptual Definition:** An extension of FID for videos. Instead of static image features, it uses features from a 3D ConvNet (like I3D) that capture temporal motion and dynamics. Lower is better.
    *   **Mathematical Formula:** The calculation is identical to FID, but the features $\mu$ and $\Sigma$ are extracted from a video-specific network (e.g., I3D or VideoMAE) instead of a static image network.

4.  **FloLPIPS**
    *   **Conceptual Definition:** Measures perceptual similarity along the estimated optical flow trajectories. It checks if the motion between frames is consistent, not just the static appearance. Lower is better.

### 5.2.2. Policy Performance Metrics
*   **Success Rate (SR):**
    *   **Conceptual Definition:** The percentage of completed episodes where the task was successfully finished (e.g., object placed in the correct bin).
    *   **Mathematical Formula:**
        $$ SR = \frac{N_{success}}{N_{total}} \times 100\% $$
    *   **Symbol Explanation:**
        *   $N_{success}$: Number of successful trials.
        *   $N_{total}$: Total number of trials.

## 5.3. Baselines
The paper compares WoVR against several strong baselines:

*   **World Model Quality Baselines:**
    *   **EVAC:** A prior work on action-conditioned world models using absolute end-effector positions.
    *   **Cosmos-Predict2:** NVIDIA's large-scale world model.
    *   **OpenSora:** An open-source video generation model (used in WMPO).
*   **Policy Optimization Baselines:**
    *   **OpenVLA-OFT-base:** The base VLA policy trained only with imitation learning (Supervised Fine-Tuning).
    *   **GRPO (Online):** Standard RL fine-tuning using the *real* simulator (ground truth). This represents the upper bound of what is achievable with the same data budget if real interaction were cheap.
    *   **WMPO:** A prior method that performs RL entirely inside a world model (OpenSora-based) without the specific reliability mechanisms of WoVR.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The experiments are designed to answer three questions: Q1 (Is the world model stable?), Q2 (Does WoVR improve task performance?), and Q3 (Does it transfer to the real world?).

**Q1: World Model Quality**
WoVR is compared against EVAC, Cosmos-Predict2, and OpenSora.
*   **Analysis:** WoVR achieves the lowest LPIPS, FID, FVD, and FloLPIPS across all rollout horizons (128, 256, 512 frames). This indicates superior visual fidelity and temporal consistency.
*   **Efficiency:** WoVR achieves 23 FPS, significantly higher than OpenSora (7 FPS) and EVAC (2.7 FPS), making it practical for RL which requires massive sampling.

**Q2: Policy Performance (LIBERO)**
*   **Analysis:** WoVR significantly outperforms all baselines.
    *   vs. **OpenVLA (Imitation):** WoVR improves average success from 39.9% to 69.2%. This proves RL adds value over imitation.
    *   vs. **GRPO (Online):** WoVR (69.2%) beats GRPO (44.6%). This is a critical result: WoVR achieves better performance *in imagination* than GRPO does in the *real* simulator (with the same data budget). This highlights the sample efficiency of WoVR.
    *   vs. **WMPO:** WoVR (69.2%) beats WMPO (46.2%). This validates the specific hallucination control mechanisms (KIR, PACE).
    *   **Long Horizon:** On the "Long" suite, WoVR improves (+22.1%), while WMPO shows *no* improvement (0%). This proves WoVR's ability to handle long-horizon error accumulation.

**Q3: Real-World Transfer**
*   **Analysis:** On a Franka Panda robot, WoVR improves success rates from 61.7% (Base) to 91.7%. This confirms that the policies learned in the "hallucinating" world model generalize robustly to physical reality.

## 6.2. Data Presentation (Tables)

The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th rowspan="2">Rollout</th>
<th colspan="5">Metrics</th>
</tr>
<tr>
<th>FPS ↑</th>
<th>LPIPS [54]↓</th>
<th>FID [55]↓</th>
<th>FVD [56]↓</th>
<th>FloLPIPS [57]↓</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">EVAC [42]</td>
<td>512</td>
<td rowspan="3">2.7</td>
<td>0.146</td>
<td>46.528</td>
<td>345.818</td>
<td>0.205</td>
</tr>
<tr>
<td>256</td>
<td>0.130</td>
<td>49.153</td>
<td>354.983</td>
<td>0.192</td>
</tr>
<tr>
<td>128</td>
<td>0.106</td>
<td>44.337</td>
<td>423.132</td>
<td>0.166</td>
</tr>
<tr>
<td rowspan="3">Cosmos-Predict2 [58]</td>
<td>512</td>
<td rowspan="3">3.50</td>
<td>0.315</td>
<td>165.862</td>
<td>275.737</td>
<td>0.265</td>
</tr>
<tr>
<td>256</td>
<td>0.226</td>
<td>106.324</td>
<td>203.853</td>
<td>0.306</td>
</tr>
<tr>
<td>128</td>
<td>0.164</td>
<td>77.555</td>
<td>304.456</td>
<td>0.281</td>
</tr>
<tr>
<td rowspan="3">OpenSora [22]</td>
<td>512</td>
<td rowspan="3">7.00</td>
<td>0.105</td>
<td>38.478</td>
<td>89.391</td>
<td>0.156</td>
</tr>
<tr>
<td>256</td>
<td>0.082</td>
<td>33.577</td>
<td>94.998</td>
<td>0.122</td>
</tr>
<tr>
<td>128</td>
<td>0.069</td>
<td>33.413</td>
<td>111.643</td>
<td>0.113</td>
</tr>
<tr>
<td rowspan="3">WoVR (Ours)</td>
<td>512</td>
<td></td>
<td>0.091</td>
<td>34.252</td>
<td>68.011</td>
<td>0.154</td>
</tr>
<tr>
<td>256</td>
<td rowspan="2">23.0</td>
<td>0.063</td>
<td>24.378</td>
<td>50.041</td>
<td>0.102</td>
</tr>
<tr>
<td>128</td>
<td>0.047</td>
<td>18.553</td>
<td>39.047</td>
<td>0.079</td>
</tr>
</tbody>
</table>

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th></th>
<th>Spatial</th>
<th>Object</th>
<th>Goal</th>
<th>Long</th>
<th>Avg ↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>OpenVLA-OFT-base [1]</td>
<td>61.5</td>
<td>36.3</td>
<td>48.2</td>
<td>13.7</td>
<td>39.9</td>
</tr>
<tr>
<td>GRPO (online) [14]</td>
<td>66.6</td>
<td>45.1</td>
<td>52.1</td>
<td>14.5</td>
<td>44.6</td>
</tr>
<tr>
<td>WMPO [22]</td>
<td>67.8</td>
<td>48.0</td>
<td>54.6</td>
<td>13.7</td>
<td>46.2</td>
</tr>
<tr>
<td>WoVR (Ours)</td>
<td>81.5 (+20.0)</td>
<td>82.0 (+45.7)</td>
<td>77.5 (+29.3)</td>
<td>35.8 (+22.1)</td>
<td>69.2 (+29.3)</td>
</tr>
</tbody>
</table>

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th>Method</th>
<th>Pick Banana</th>
<th>Pick Bread</th>
<th>Avg</th>
</tr>
</thead>
<tbody>
<tr>
<td>OpenVLA-OFT-base</td>
<td>46.7 (14/30)</td>
<td>76.7 (23/30)</td>
<td>61.7</td>
</tr>
<tr>
<td>WoVR (Ours)</td>
<td>93.3 (28/30) (+46.6)</td>
<td>90.0 (27/30) (+13.3)</td>
<td>91.7 (+30.0)</td>
</tr>
</tbody>
</table>

## 6.3. Ablation Studies / Parameter Analysis
The authors conduct ablation studies to verify the necessity of the proposed components.

**World Model Ablation (Table 4):**
*   **Variants:**
    *   `w/o ref`: Removes the fixed reference frame from the context.
    *   $w. mem=1$: Uses only a single frame context (no memory window).
    *   `w/o noisy context`: Disables noise injection during training.
*   **Results:** Removing the reference frame (`w/o ref`) causes the most significant degradation in FID and FVD, especially at long horizons (512). This confirms that anchoring to the first frame is crucial for preventing spatial drift. Using $mem=1$ also hurts performance, showing the importance of the sliding window. Noisy context helps robustness.

**Policy Optimization Ablation (Table 5):**
*   **Variants:**
    *   `w/o KIR`: Removes Keyframe-Initialized Rollouts (always starts from $o_0$).
    *   `w/o PACE`: Removes the co-evolution strategy (world model is frozen).
*   **Results:**
    *   `w/o KIR`: Success rate drops from 0.815 to 0.782. This confirms that reducing the effective error depth is beneficial.
    *   `w/o PACE`: Success rate drops significantly to 0.710. This highlights that as the policy improves, it drifts away from the static world model's distribution, and alignment is necessary for continued optimization.

        The following figure (Figure 7 from the original paper) shows qualitative ablation results, illustrating how the full model maintains stability while ablated variants drift:

        ![Figure 7: Qualitative ablation results on LIBERO-Spatial. Ablated variants exhibit error accumulation and visual drift under long-horizon rollouts, while the full WoVR model remains stable and consistent with the ground truth.](images/7.jpg)
        *该图像是图表，展示了WoVR模型在不同帧数下的表现，包括基准真相和四种变体。对比结果显示，WoVR模型在长时间的预测中保持稳定性，而其他变体则出现误差累积和视觉漂移。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper successfully demonstrates that learned world models can serve as practical simulators for reinforcement learning in robotic manipulation. By identifying hallucination as a reliability issue rather than just a visual fidelity problem, the authors proposed WoVR. This framework integrates a stabilized action-conditioned world model, Keyframe-Initialized Rollouts (KIR), and Policy-Aligned Co-Evolution (PACE). The results show that WoVR enables stable long-horizon imagined rollouts, significantly outperforming both imitation learning baselines and prior world-model-based RL methods (like WMPO) on LIBERO benchmarks and real-world robotic tasks.

## 7.2. Limitations & Future Work
**Limitations:**
*   **Residual Hallucination:** WoVR reduces but does not fully eliminate hallucination, particularly in extremely long-horizon tasks or highly contact-sensitive scenarios.
*   **Reward Modeling Reliance:** The method relies on a learned reward classifier. If the classifier is inaccurate or fooled by the visual hallucinations, the optimization signal will be flawed.
*   **Real Data Dependency:** While it reduces real-world interaction, it still requires a set of real-world trajectories for initial world model training and PACE refinement.

**Future Work:**
*   **Broader Reliability Guarantees:** Developing theoretical or empirical guarantees for simulator reliability.
*   **Contact-Rich Dynamics:** Improving the modeling of fine-grained physical interactions and contact forces, which are notoriously difficult for video-based world models.

## 7.3. Personal Insights & Critique
**Inspirations:**
*   **Shift in Paradigm:** The most inspiring aspect is the shift from trying to build a "perfect" simulator to building a "robust" learning system around an imperfect one. This is a pragmatic approach likely necessary for the near-term future of embodied AI.
*   **Co-evolution:** The PACE strategy is a clever, low-cost solution to the distribution shift problem. It acknowledges that the agent and the environment (simulator) are coupled and must evolve together.

**Potential Issues:**
*   **Keyframe Selection:** The paper mentions initializing from "keyframes" or "failure states." The practical implementation of identifying these states automatically in a high-dimensional visual space without external supervision could be complex and sensitive to the heuristics used.
*   **Computational Cost:** While efficient relative to real-world interaction, training a 5B parameter diffusion model (Wan 2.2) and running it at 23 FPS for RL rollouts still requires substantial GPU resources (the paper uses 8 H100s), which might be a barrier for smaller labs.

**Transferability:**
The principles of WoVR are highly transferable. The concept of "anchoring" to a reference frame and "co-evolving" the simulator could be applied to other domains involving long-horizon sequence generation, such as autonomous driving (predicting traffic) or video game AI, where simulators are often approximate.