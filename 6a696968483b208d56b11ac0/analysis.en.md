# 1. Bibliographic Information

## 1.1. Title
The paper is titled "Manifold-Aware Exploration for Reinforcement Learning in Video Generation".

## 1.2. Authors
The authors are Mingzhe Zheng, Weijie Kong, Yue Wu, Dengyang Jiang, Yue Ma, Xuanhua He, Bin Lin, Kaixiong Gong, Zhao Zhong, Liefeng Bo, Qifeng Chen, and Harry Yang. The research is a collaboration between institutions affiliated with authors $^1$ and $^2$ (likely referring to HKUST and Tencent/Hunyuan based on the context of HunyuanVideo and affiliations typically found in such papers, though specific department names are not explicitly listed in the provided snippet).

## 1.3. Journal/Conference
The paper appears to be a preprint published on arXiv. The source link points to `arxiv.org`. The publication date is listed as 2026-03-23. In the field of Computer Vision and Machine Learning, arXiv is the primary repository for disseminating cutting-edge research before formal conference proceedings.

## 1.4. Publication Year
2026.

## 1.5. Abstract
The paper addresses the unreliability of `Group Relative Policy Optimization (GRPO)` methods (like FlowGRPO) in video generation compared to their success in language and image domains. The core problem identified is the complex solution space of video generation and the excess noise injected during the conversion from deterministic `ODE` (Ordinary Differential Equation) to stochastic `SDE` (Stochastic Differential Equation) for exploration. This noise lowers rollout quality and destabilizes reward estimates. The authors propose `SAGE-GRPO` (Stable Alignment via Exploration), which constrains exploration to the vicinity of the valid video data manifold. At the micro level, it introduces a "Precise Manifold-Aware SDE" with logarithmic curvature correction and a "Gradient Norm Equalizer". At the macro level, it uses a "Dual Trust Region" with a periodic moving anchor and stepwise constraints. Evaluations on HunyuanVideo 1.5 show consistent gains in VQ, MQ, TA, and visual metrics (CLIPScore, PickScore) over previous methods like DanceGRPO and FlowGRPO.

## 1.6. Original Source Link
The paper is available on arXiv: https://arxiv.org/abs/2603.21872. The status is a preprint.

# 2. Executive Summary

## 2.1. Background & Motivation
Reinforcement Learning (RL) has become a powerful tool for aligning generative models with human preferences. In video generation, `Group Relative Policy Optimization (GRPO)` is a popular method. However, applying GRPO to video is significantly less stable than applying it to images or text. The authors identify the root cause: the solution space for videos is incredibly complex and high-dimensional. To train GRPO, the model must generate diverse samples ("rollouts"), which requires converting the deterministic generation path (an ODE) into a stochastic one (an SDE). Existing methods (e.g., FlowGRPO, DanceGRPO) use simple, first-order approximations (like Euler discretization) to calculate how much noise to add. This approximation adds "excess noise energy" (discretization error), effectively pushing the generated samples off the "valid video manifold"—the mathematical surface where all realistic, high-quality videos exist. When samples drift off this manifold, they become low-quality, and the reward signals (which judge quality) become noisy and unreliable, leading to unstable training.

## 2.2. Main Contributions / Findings
The paper proposes `SAGE-GRPO`, a framework designed to keep exploration strictly within the valid region of the video data manifold.
1.  **Micro-Level Constraint (Precise SDE):** Instead of using a linear approximation for noise variance, the authors derive a precise formula by integrating the diffusion coefficient over the timestep. This includes a `logarithmic correction term` that accounts for the curvature of the signal decay, removing unnecessary noise.
2.  **Micro-Level Constraint (Gradient Equalizer):** They observe that gradients in the diffusion process vary wildly in magnitude (exploding at low noise, vanishing at high noise). They introduce a `Gradient Norm Equalizer` to normalize the optimization pressure across different timesteps.
3.  **Macro-Level Constraint (Dual Trust Region):** To prevent the model from drifting off the manifold over long training periods, they propose a `Dual Trust Region` mechanism. This combines a "Periodical Moving Anchor" (which resets the reference point periodically to allow plasticity) with "Step-wise Constraints" (which limits how fast the model changes per step).
    The main finding is that these manifold-aware constraints significantly stabilize training, resulting in better VideoAlign metrics (Visual Quality, Motion Quality, Text Alignment) and higher CLIP/PickScores compared to strong baselines.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, several foundational concepts are required:

*   **Flow Matching / Rectified Flow:** This is a class of generative models that learn to transform a simple distribution (usually Gaussian noise) into a complex data distribution (videos) by learning a "velocity field". The generation process is typically modeled by an Ordinary Differential Equation (ODE): `d\mathbf{x}_t / dt = \mathbf{v}_\theta(\mathbf{x}_t, t)`.
*   **ODE vs. SDE:**
    *   **ODE (Ordinary Differential Equation):** Deterministic. Given a starting point (noise), the path to the output (video) is fixed.
    *   **SDE (Stochastic Differential Equation):** Stochastic. It includes a random noise term (Brownian motion). In RL, we need SDEs to generate diverse samples for exploration.
*   **Manifold Hypothesis:** In machine learning, this hypothesis suggests that high-dimensional data (like videos) actually lies on a lower-dimensional surface (manifold) embedded within the high-dimensional space. Most points in the high-dimensional space are "garbage" (static or meaningless images). The "valid video manifold" refers to the set of all coherent, realistic videos.
*   **GRPO (Group Relative Policy Optimization):** An RL algorithm derived from PPO (Proximal Policy Optimization). Instead of a single baseline, it samples a group of outputs and uses the average reward of the group as a baseline to calculate the "advantage" (how much better one sample is than the group average).
*   **KL Divergence (Kullback-Leibler Divergence):** A measure of how one probability distribution differs from another. In RL alignment, it is often used as a regularization term to prevent the model from changing too drastically from its initial (or previous) state, ensuring stability.

## 3.2. Previous Works
The paper discusses several key prior works:
*   **DDPO / DPOK:** Early methods that treated the denoising process as a Markov Decision Process (MDP) to apply policy gradients.
*   **FlowGRPO (Liu et al., 2025b):** Adapted GRPO to visual generation using flow matching. It converts ODE to SDE for exploration.
*   **DanceGRPO (Xue et al., 2025):** Another visual GRPO method that also relies on ODE-to-SDE conversion.
*   **CPS (Wang & Yu, 2025):** Coefficients-preserving sampling for RL with flow matching.
*   **Limitation of Prior Work:** These methods generally use first-order Taylor expansions (Euler method) to approximate the noise variance when converting ODE to SDE. As shown in the paper, this approximation adds extra energy (noise), pushing samples off the data manifold.

## 3.3. Technological Evolution
The field has evolved from generic diffusion model RL (DDPO) to more efficient GRPO methods tailored for flow matching. Initially, these were applied to images. The current frontier is video generation, which introduces significantly higher complexity (temporal consistency). The evolution has now moved from simply *applying* RL to video to *stabilizing* it, as naive applications lead to instability. This paper represents the "Stability Phase" of this evolution.

## 3.4. Differentiation Analysis
Unlike previous methods that treat the SDE noise injection as a simple linear step, this paper introduces a geometric perspective. It views the problem as "Manifold-Constrained Exploration".
*   **Differentiation in Micro-Level:** Previous methods use $\eta\sqrt{\sigma_t - \sigma_{t+1}}$ or similar linear approximations. SAGE-GRPO uses a mathematically integrated variance with a logarithmic correction term: $\log((1-\sigma_{t+1})/(1-\sigma_t))$.
*   **Differentiation in Macro-Level:** Previous methods often use a fixed KL penalty (anchored to the initial model) which limits how much the model can improve. SAGE-GRPO uses a "Dual Trust Region" with a moving anchor, allowing the model to explore further while still preventing it from drifting into invalid regions.

# 4. Methodology

## 4.1. Principles
The core principle of SAGE-GRPO is **Manifold-Aware Exploration**. The authors hypothesize that the pre-trained video model defines a valid "data manifold" $M$. When performing Reinforcement Learning to maximize a reward, the policy must explore (try new things), but it must not explore off the manifold (i.e., generate bad videos).
*   **Micro Principle:** When injecting noise for exploration (stochasticity), the noise should be "tangent" to the flow trajectory, keeping the sample close to the manifold. This requires precise calculation of the noise variance, not a crude approximation.
*   **Macro Principle:** Over long training horizons, the policy parameters might drift away from the manifold. The optimization needs a control system (like a position-velocity controller) to keep the policy "anchored" to valid regions of the parameter space.

## 4.2. Core Methodology In-depth

The methodology is divided into Micro-level and Macro-level components.

### 4.2.1. Micro-Level: Precise Manifold-Aware SDE

The first step is to formulate the Stochastic Differential Equation (SDE) correctly.

**1. The ODE Baseline:**
The video generation model is based on Rectified Flow, which is defined by an ODE:
$$
\frac{d\mathbf{x}_t}{dt} = \mathbf{v}_\theta(\mathbf{x}_t, t)
$$
Here, $\mathbf{v}_\theta$ is the neural network predicting the velocity (direction) to move the pixel data $\mathbf{x}_t$ from noise ($t=1$) to clear video ($t=0$).

**2. Marginal-Preserving SDE:**
To enable exploration, we add noise. The standard form of a marginal-preserving SDE is:
$$
d\mathbf{z}_t = \left( \mathbf{v}_\theta(\mathbf{x}_t, t) - \frac{1}{2}\varepsilon_t^2 \mathbf{s}_\theta(\mathbf{x}_t) \right) dt + \varepsilon_t d\mathbf{w}_t
$$
*   $\varepsilon_t$: The diffusion coefficient (how loud the noise is).
*   $\mathbf{s}_\theta(\mathbf{x}_t)$: The score function (gradient of the log probability), approximated as $-(\mathbf{x}_t - \hat{\mathbf{x}}_0)/\sigma_t^2$.
*   $d\mathbf{w}_t$: Brownian motion (random noise).
*   The term $-\frac{1}{2}\varepsilon_t^2 \mathbf{s}_\theta(\mathbf{x}_t)$ is the **Itô correction**, ensuring the SDE matches the probability distribution of the ODE.

**3. Precise Variance Integration:**
The critical innovation is calculating the variance of the noise, $\Sigma_t$. Instead of a linear guess, we integrate the squared diffusion coefficient $\varepsilon_s^2$ over the time interval $[\sigma_{t+1}, \sigma_t]$.
The authors choose a diffusion coefficient that matches the geometry of the flow: $\varepsilon_t = \eta \sqrt{\sigma_t / (1 - \sigma_t)}$.
The variance $\Sigma_t$ is calculated as:
$$
\Sigma_t = \int_{\sigma_{t+1}}^{\sigma_t} \varepsilon_s^2 ds = \int_{\sigma_{t+1}}^{\sigma_t} \eta^2 \frac{\sigma_s}{1-\sigma_s} ds
$$
Solving this integral (algebra shown in Appendix A.1) yields the precise formula:
$$
\Sigma_t = \eta^2 \left[ -(\sigma_t - \sigma_{t+1}) + \log\left(\frac{1-\sigma_{t+1}}{1-\sigma_t}\right) \right]
$$
*   **Note:** The term $\log((1-\sigma_{t+1})/(1-\sigma_t))$ is the `logarithmic curvature correction`. It accounts for the fact that the signal coefficient $(1-\sigma_t)$ shrinks geometrically, not linearly. This term is missing in linear approximations like FlowGRPO.

**4. Discrete Update Rule:**
Finally, the discrete step for generating the next frame/noise state $\mathbf{x}_{t+\Delta t}$ is given by the Euler-Maruyama discretization:
$$
\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \mathbf{v}_\theta(\mathbf{x}_t, t)\Delta t + \frac{\Sigma_t}{2}\mathbf{s}_\theta(\mathbf{x}_t) + \Sigma_t^{1/2}\boldsymbol{\epsilon}
$$
*   $\Delta t = \sigma_t - \sigma_{t+1}$.
*   $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ is the injected random noise.
*   Since $\Sigma_t$ is the *integrated* variance, we use $\Sigma_t^{1/2}$ directly as the noise scale, without multiplying by $\sqrt{\Delta t}$ again.

    The following figure (Figure 2 from the original paper) illustrates the geometric interpretation of this strategy:

    ![Figure 2. Geometric interpretation of noise injection strategies. Conventional linear SDEs (red) inject exploration noise using first-order approximations, ignoring signal decay curvature and causing off-manifold drift that results in temporal jitter and artifacts. Our Manifold-Aware SDE (blue) uses a logarithmic correction term so that exploration noise is concentrated closer to the flow trajectory and the video manifold, reducing off-manifold drift.](images/4.jpg)
    *该图像是示意图，展示了噪声注入策略的几何解释。传统的线性SDE（红色区域）在信号衰减曲率上采用一阶近似，导致偏离流形并造成时间抖动和伪影。我们的流形感知SDE（蓝色区域）通过引入对数修正项，使探索噪声集中于流动轨迹和视频流形附近，减少了偏离流形的现象。*

Figure 2: Geometric interpretation of noise injection strategies. Conventional linear SDEs (red) use first-order approximations, ignoring curvature and causing off-manifold drift. Our Manifold-Aware SDE (blue) uses a logarithmic correction term to keep noise closer to the flow trajectory and manifold.

### 4.2.2. Micro-Level: Gradient Norm Equalizer

Even with correct noise, the optimization process suffers from imbalance.

**1. The Imbalance Problem:**
In a Gaussian policy transition $\pi(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\boldsymbol{\mu}_\theta, \Sigma_t \mathbf{I})$, the norm of the gradient with respect to the mean $\boldsymbol{\mu}_\theta$ is inversely proportional to the standard deviation:
$$
\|\nabla_{\boldsymbol{\mu}} \log \pi\| \propto \frac{1}{\Sigma_t^{1/2}}
$$
This means:
*   At high noise ($\sigma \to 1$), $\Sigma_t$ is large, so gradients are tiny (vanishing).
*   At low noise ($\sigma \to 0$), $\Sigma_t$ is small, so gradients are huge (exploding).
    This causes the model to learn mostly from the final few steps of denoising, ignoring the structural formation in early steps.

**2. The Equalizer:**
To fix this, the authors introduce a per-timestep scale $S_t$. First, they estimate a proxy for the gradient norm $N_t$ (derived from $\lambda_t / \Sigma_t^{1/2}$, see Appendix A.5). Then they normalize it:
$$
S_t = \frac{\operatorname{Median}(\{\mathcal{N}_\tau\}_{\tau=1}^T)}{\mathcal{N}_t + \epsilon}
$$
This scale $S_t$ is multiplied into the loss function, ensuring that the contribution of every timestep is roughly equal in magnitude.

### 4.2.3. Macro-Level: Dual Trust Region Optimization

To manage long-term stability, the authors use KL Divergence constraints.

**1. KL Divergence Formulation:**
For Gaussian policies, the KL divergence between the current policy $\pi_\theta$ and a reference policy $\pi_{ref}$ is:
$$
D_{KL}(\pi_\theta || \pi_{ref}) \approx \frac{(\boldsymbol{\mu}_\theta - \boldsymbol{\mu}_{ref})^2}{2\Sigma_t^2}
$$
This acts as a distance metric. If KL is high, the policies are very different.

**2. The Failure of Fixed and Step-wise KL:**
*   **Fixed KL ($\pi_{ref} = \pi_0$):** Anchors the model to the initialization. If the optimal video style is far from the initial model, the model cannot reach it (underfitting).
*   **Step-wise KL ($\pi_{ref} = \pi_{k-1}$):** Anchors to the *previous* step. This limits the speed of change (velocity control). However, it doesn't stop "drift"—you can take small steps in the wrong direction for a long time and eventually wander off the manifold.

**3. Periodical Moving Anchor (Position Control):**
The authors propose updating the reference policy periodically every $N$ steps: $\pi_{ref} = \pi_{k-N}$.
$$
D_{KL}(\pi_\theta || \pi_{ref\_N}) = \frac{(\boldsymbol{\mu}_\theta - \boldsymbol{\mu}_{ref\_N})^2}{2\Sigma_t^2}
$$
This allows the model to explore locally for $N$ steps, then "reset" the anchor to the new position. It enables the model to climb the reward landscape in stages.

**4. Dual Trust Region (Position-Velocity Controller):**
The final constraint combines the moving anchor (position) with the step-wise constraint (velocity):
$$
\mathcal{L}_{KL} = \beta_{pos} \cdot D_{KL}(\pi_\theta || \pi_{ref\_N}) + \beta_{vel} \cdot D_{KL}(\pi_\theta || \pi_{k-1})
$$
*   $\beta_{pos}, \beta_{vel}$ are weights.
*   This acts like a `PD Controller` (Proportional-Derivative) in control theory: it keeps the policy near a valid target (Position) while ensuring smooth transitions (Velocity).

    The following figure (Figure 5 from the original paper) summarizes the SAGE-GRPO framework:

    ![Figure 5. The SAGE-GRPO Framework. Our method resolves the stability-plasticity dilemma with three coupled components: (Left) a manifold-aware SDE that keeps exploration noise tangent to the video manifold, (Middle) a Temporal Gradient Equalizer that balances optimization across timesteps, and (Right) a Dual Trust Region that combines moving anchors and step-wise KL constraints for long-term stable alignment.](images/10.jpg)
    *该图像是一个示意图，展示了SAGE-GRPO框架。该框架通过三个耦合组件解决稳定性与可塑性困境，包括（左）保持探索噪声切线于视频流形的流形感知SDE，（中）平衡各时间步优化的时间梯度均衡器，以及（右）结合移动锚和步长KL约束以实现长期稳定对齐的双重信任区域。*

Figure 5: The SAGE-GRPO Framework. It resolves the stability-plasticity dilemma with: (Left) a manifold-aware SDE, (Middle) a Temporal Gradient Equalizer, and (Right) a Dual Trust Region.

### 4.2.4. Full Objective
The complete loss function combines the GRPO objective (maximizing reward), the gradient equalizer scales, and the dual KL penalty:
$$
\mathcal{L}_{SAGE-GRPO}(\theta) = - \frac{1}{G} \sum_{i=1}^G A_i \cdot \sum_{t=1}^T S_t \cdot \log \pi_\theta(\mathbf{x}_{t-1}^{(i)} | \mathbf{x}_t^{(i)}, \mathbf{c}) - \lambda_{KL} \cdot \mathcal{L}_{KL}
$$
*   $A_i$: Normalized advantage (reward relative to group average).
*   $S_t$: Gradient equalizer scale.
*   $\lambda_{KL}$: Adaptive KL weight (see Appendix A.6 for scheduling logic).

# 5. Experimental Setup

## 5.1. Datasets
*   **Base Model:** Experiments are conducted on **HunyuanVideo 1.5**. This is a large-scale pre-trained video generation model. The authors perform "post-training alignment" on top of this base model.
*   **Reward Model:** They use the original **VideoAlign** (Liu et al., 2025c) model. VideoAlign is a frozen evaluator that provides scores for generated videos. It is not fine-tuned during the experiment, ensuring a fair comparison of optimization algorithms.
*   **Prompts:** Standard text prompts are used to condition the video generation. While specific prompt text examples are given in the qualitative figures (e.g., "A train constructed entirely of edible delights..."), the exact training prompt set is not exhaustively listed, implying the use of standard evaluation prompts.
*   **Sample Characteristics:** Videos contain 81 frames. The GRPO update is performed every 20 sampling steps.

## 5.2. Evaluation Metrics
The paper uses a combination of automatic metrics and a user study.

1.  **VideoAlign Metrics (VQ, MQ, TA):**
    *   **Conceptual Definition:** These are components of the VideoAlign reward model.
        *   **VQ (Visual Quality):** Assesses the aesthetic quality, sharpness, and photorealism of the video frames.
        *   **MQ (Motion Quality):** Assesses the temporal coherence and smoothness of motion.
        *   **TA (Text Alignment):** Assesses how well the video content matches the text prompt.
    *   **Overall Reward:** A weighted sum: $R = w_{vq}S_{vq} + w_{mq}S_{mq} + w_{ta}S_{ta}$.
    *   **Formulas:** The internal formula for VideoAlign is proprietary/neural, but the composite reward is as above.

2.  **CLIPScore:**
    *   **Conceptual Definition:** Measures the similarity between the generated video (or frames) and the text prompt using the CLIP (Contrastive Language-Image Pre-training) model. High similarity indicates good alignment.
    *   **Mathematical Formula:**
        $$ \text{CLIPScore}(I, T) = \max_{i \in I} \cos(\text{encode}_{\text{image}}(i), \text{encode}_{\text{text}}(T)) $$
        (Note: Often averaged over frames for video).
    *   **Symbol Explanation:** $I$ is the image/video, $T$ is the text, $\cos$ is cosine similarity.

3.  **PickScore:**
    *   **Conceptual Definition:** A predictor of human preference. It estimates the probability that a human would prefer the generated image/video over a reference (or simply its absolute quality based on human preference data).
    *   **Mathematical Formula (Generalized):**
        $$ \text{PickScore}(x) = \sigma( \mathbf{w}^T \phi(x) + b ) $$
        where $\phi(x)$ are features from a vision model (like CLIP or HPSv2), and $\mathbf{w}, b$ are learned weights to predict human preference probability.
    *   **Symbol Explanation:** $\sigma$ is the sigmoid function.

## 5.3. Baselines
The paper compares SAGE-GRPO against three strong baselines implemented within the same unified framework:
*   **DanceGRPO (Xue et al., 2025):** A baseline for visual GRPO.
*   **FlowGRPO (Liu et al., 2025b):** A direct predecessor that adapts GRPO to flow matching. It uses a different noise injection strategy (Table 1).
*   **CPS (Wang & Yu, 2025):** Coefficients-preserving sampling method.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The experiments show that SAGE-GRPO achieves consistent gains across metrics.
*   **Comparison:** In "Setting B" (Alignment-Focused weights), SAGE-GRPO with Dual Moving KL achieves the best Overall score (0.8066), significantly outperforming the next best method (CPS with Fixed KL at 0.3705).
*   **Why it matters:** The large gap in Setting B demonstrates that SAGE-GRPO is particularly effective when the optimization target emphasizes semantic alignment. This validates the "Manifold-Aware" hypothesis—by keeping exploration on the manifold, the model can better understand and fulfill complex text instructions without degenerating into visual artifacts.

    The following are the results from Table 2 of the original paper:

    <table>
    <thead>
    <tr>
    <th rowspan="2">Method</th>
    <th rowspan="2">Configuration</th>
    <th colspan="4">VideoAlign Metrics</th>
    <th colspan="2">Visual Metrics</th>
    </tr>
    <tr>
    <th>Overall</th>
    <th>VQ</th>
    <th>MQ</th>
    <th>TA</th>
    <th>CLIPScore</th>
    <th>PickScore</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>HunyuanVideo 1.5 (Original)</td>
    <td>-</td>
    <td>0.0654</td>
    <td>-0.7539</td>
    <td>-0.5870</td>
    <td>1.4063</td>
    <td>0.5409</td>
    <td>0.7397</td>
    </tr>
    <tr>
    <td colspan="8"><strong>Setting A: Averaged Rewards ( $w_{vq} = 1.0, w_{mq} = 1.0, w_{ta} = 1.0$ )</strong></td>
    </tr>
    <tr>
    <td rowspan="2">DanceGRPO</td>
    <td>w/o KL</td>
    <td>0.2768</td>
    <td>-0.7589</td>
    <td>-0.3852</td>
    <td>1.4209</td>
    <td>0.5386</td>
    <td>0.7378</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.0979</td>
    <td>-0.8077</td>
    <td>-0.5091</td>
    <td>1.4147</td>
    <td>0.5403</td>
    <td>0.7355</td>
    </tr>
    <tr>
    <td rowspan="2">FlowGRPO</td>
    <td>w/o KL</td>
    <td>0.2733</td>
    <td>-0.7151</td>
    <td>-0.5286</td>
    <td>1.5170</td>
    <td>0.5443</td>
    <td>0.7394</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.1880</td>
    <td>-0.6771</td>
    <td>-0.5912</td>
    <td>1.4563</td>
    <td>0.5431</td>
    <td>0.7407</td>
    </tr>
    <tr>
    <td rowspan="2">CPS</td>
    <td>w/o KL</td>
    <td>0.6343</td>
    <td>-0.4855</td>
    <td>-0.4021</td>
    <td>1.5219</td>
    <td>0.5479</td>
    <td>0.7412</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.0928</td>
    <td>-0.7156</td>
    <td>-0.5825</td>
    <td>1.3908</td>
    <td>0.5479</td>
    <td>0.7369</td>
    </tr>
    <tr>
    <td rowspan="3">SAGE-GRPO</td>
    <td>w/o KL</td>
    <td>0.4859</td>
    <td>-0.6104</td>
    <td>-0.4141</td>
    <td>1.5104</td>
    <td>0.5423</td>
    <td>0.7360</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.2244</td>
    <td>-0.7438</td>
    <td>-0.5320</td>
    <td>1.5001</td>
    <td>0.5446</td>
    <td>0.7382</td>
    </tr>
    <tr>
    <td>w/ Dual Mov KL</td>
    <td>0.2173</td>
    <td>-0.7881</td>
    <td>-0.4249</td>
    <td>1.4303</td>
    <td>0.5430</td>
    <td><strong>0.7452</strong></td>
    </tr>
    <tr>
    <td colspan="8"><strong>Setting B: Alignment-Focused ( $w_{vq} = 0.5, w_{mq} = 0.5, w_{ta} = 1.0$ )</strong></td>
    </tr>
    <tr>
    <td rowspan="2">DanceGRPO</td>
    <td>w/o KL</td>
    <td>-0.2172</td>
    <td>-0.8854</td>
    <td>-0.6218</td>
    <td>1.2901</td>
    <td>0.5439</td>
    <td>0.7352</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.1290</td>
    <td>-0.7739</td>
    <td>-0.5083</td>
    <td>1.4112</td>
    <td>0.5452</td>
    <td>0.7276</td>
    </tr>
    <tr>
    <td rowspan="2">FlowGRPO</td>
    <td>w/o KL</td>
    <td>0.4773</td>
    <td>-0.5671</td>
    <td>-0.4731</td>
    <td>1.5175</td>
    <td>0.5403</td>
    <td>0.7349</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.2103</td>
    <td>-0.6654</td>
    <td>-0.5506</td>
    <td>1.4263</td>
    <td>0.5427</td>
    <td>0.7408</td>
    </tr>
    <tr>
    <td rowspan="2">CPS</td>
    <td>w/o KL</td>
    <td>0.3694</td>
    <td>-0.6650</td>
    <td>-0.5325</td>
    <td>1.5669</td>
    <td>0.5479</td>
    <td>0.7311</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.3705</td>
    <td>-0.6121</td>
    <td>-0.4787</td>
    <td>1.4613</td>
    <td>0.5458</td>
    <td>0.7364</td>
    </tr>
    <tr>
    <td rowspan="3">SAGE-GRPO</td>
    <td>w/o KL</td>
    <td>-0.1222</td>
    <td>-0.8720</td>
    <td>-0.6046</td>
    <td>1.3544</td>
    <td>0.5404</td>
    <td>0.7357</td>
    </tr>
    <tr>
    <td>w/ Fixed KL</td>
    <td>0.2857</td>
    <td>-0.7062</td>
    <td>-0.4425</td>
    <td>1.4344</td>
    <td>0.5414</td>
    <td>0.7377</td>
    </tr>
    <tr>
    <td>w/ Dual Mov KL</td>
    <td><strong>0.8066</strong></td>
    <td>-0.4765</td>
    <td>-0.2384</td>
    <td>1.5216</td>
    <td><strong>0.5484</strong></td>
    <td>0.7420</td>
    </tr>
    </tbody>
    </table>

## 6.2. Ablation Studies / Parameter Analysis

**1. Impact of Temporal Gradient Equalizer:**
The authors analyzed training dynamics with and without the equalizer.
*   **Observation:** Without the equalizer, the reward curve (Figure 3 in the original paper, specifically FlowGRPO No Balance) is unstable or plateaus. The gradient norms vary by orders of magnitude (Figure 4).
*   **Result:** With the equalizer, the gradient variation is reduced to a constant factor, and the reward curve shows smoother, consistent improvement.

    ![Figure 4. Empirical gradient norm imbalance across noise levels. Observed norms (blue) decrease rapidly as $\\sigma$ increases and match the predicted relationship (red) $\\|\\nabla\\log\\pi\\| \\propto 1/\\Sigma_{t}^{1/2}$ , leading to vanishing gradients at high noise ( $\\sigma \\rightarrow 1$ ) and exploding gradients at low noise ( $\\sigma \\rightarrow 0$ ).](images/9.jpg)
    *该图像是图表，展示了梯度范数与噪声水平之间的关系。观察到的梯度范数（蓝色点）随着 `heta` 的增加而快速下降，并与预测关系（红色曲线） $ abla ext{log} heta ext{ } rac{1}{ heta_{t}^{1/2}}$ 相匹配，显示出在高噪声下梯度消失（ `heta ightarrow 1` ）和在低噪声下梯度爆炸（ `heta ightarrow 0` ）。*

    Figure 4: Empirical gradient norm imbalance. Without correction, gradients explode at low noise and vanish at high noise.

    ![Figure 1. Illustration of SAGE-GRPO. (Left) (a.1) At a higher noise region, Euler-style discretization introduces a purple region of extra energy (discretization error) beyond the true integral; we focus on the true integral region below, not this extra energy. (a.2) Our precise SDE removes unnecessary noise energy in high-noise regions, enabling more precise exploration and a better-learned data manifold. (Right) (b) Our method with improved exploration yields more stable and better-aligned generations compared with DanceGRPO (Xue et al., 2025), FlowGRPO (Liu et al., 2025b), and CPS (Wang & Yu, 2025).](images/3.jpg)
    *该图像是示意图 (b)，展示了不同方法生成的图像，包括 DanceGRPO、FlowGRPO、CPS 和我们的技术。每种方法在相同的训练迭代和采样步骤下产生的结果被展示，以便于进行比较和评估。*

    Figure 3: Reward curves (FlowGRPO example) show that the gradient equalizer (colored lines) stabilizes training and leads to higher final rewards compared to "No Balance".

**2. KL Strategy Ablation:**
The paper compares Fixed KL, Step-wise KL, Moving KL, and the proposed Dual Moving KL.
*   **Observation:** Dual Moving KL achieves the highest mean reward and maintains stable exploration (standard deviation).
*   **Analysis:** Figure 8 shows that Moving KL alone explores quickly initially but drops off later. Dual KL maintains a high, stable exploration level throughout training, preventing the collapse seen in aggressive step-wise updates.

**3. KL Weight Sensitivity:**
The authors test different KL coefficient schedules (fixed $10^{-5}$, two-stage $10^{-7} \to 10^{-5}$).
*   **Result:** The two-stage schedule (gradually increasing the constraint) yields the best results (Figure 7). This suggests that the model needs freedom to explore early on (plasticity) and tighter constraints later on (stability).

    ![该图像是一个示意图，展示了不同 KL 值对本地 VQ 奖励均值的影响。图中包含三条曲线，分别表示 KL 值为 $1 imes 10^{-5}$（红色）、$1 imes 10^{-6}$（黄色）和 $1 imes 10^{-7}$（绿色）时的变化，横轴表示步骤，纵轴表示值。](images/14.jpg)
    *该图像是一个示意图，展示了不同 KL 值对本地 VQ 奖励均值的影响。图中包含三条曲线，分别表示 KL 值为 $1 imes 10^{-5}$（红色）、$1 imes 10^{-6}$（黄色）和 $1 imes 10^{-7}$（绿色）时的变化，横轴表示步骤，纵轴表示值。*

    Figure 7: KL weight ablation. The two-stage schedule (red curve) achieves the most consistent gains in VQ, MQ, and TA rewards.

## 6.3. Qualitative Analysis
The paper provides visual comparisons (Figure 6) which highlight:
*   **Reduced Temporal Jitter:** Baselines often produce flickering or inconsistent motion. SAGE-GRPO maintains smooth trajectories.
*   **Enhanced Alignment:** In complex prompts (e.g., "A train constructed entirely of edible delights"), SAGE-GRPO better adheres to specific details (candy-cane chimneys) compared to baselines which might miss these nuances.
*   **Emotional Depth:** Figure 10 shows that SAGE-GRPO captures subtle emotional cues (e.g., a "contemplative expression" or "somber mood" via lighting) that baselines fail to render.

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper presents `SAGE-GRPO`, a robust framework for aligning video generation models using reinforcement learning. It addresses the critical instability issues in current video GRPO methods by introducing a "Manifold-Aware" perspective.
*   **Micro-Level:** A precise SDE formulation with logarithmic noise correction removes discretization errors, keeping samples on the valid data manifold. A Gradient Norm Equalizer balances learning across timesteps.
*   **Macro-Level:** A Dual Trust Region mechanism (Position-Velocity control) prevents long-term drift while allowing the model to improve significantly.
*   **Outcome:** The method achieves state-of-the-art results on HunyuanVideo 1.5, demonstrating superior stability, visual quality, and text alignment compared to existing baselines.

## 7.2. Limitations & Future Work
*   **Computational Cost:** Like most RL-based alignment methods, GRPO requires generating multiple rollouts and computing rewards, which is computationally expensive compared to simple supervised fine-tuning. The paper does not explicitly claim to solve the compute cost issue, focusing rather on stability within that paradigm.
*   **Reward Dependency:** The performance is still bound by the quality of the reward model (VideoAlign). If the reward model has biases or blind spots, the aligned model will inherit them (reward hacking), although the manifold constraints help mitigate this by preventing drastic deviation.
*   **Generalization:** The experiments are primarily on HunyuanVideo 1.5. Future work could validate the "Precise SDE" formulation on other architectures (e.g., Diffusion Transformers) or modalities.

## 7.3. Personal Insights & Critique
*   **The Manifold Perspective is Powerful:** The framing of "off-manifold drift" is highly intuitive. It explains *why* video RL fails: not just because the algorithm is wrong, but because the search space is full of "junk". Constraining the search to the manifold is a logical and necessary step.
*   **Integration of Math and Heuristics:** The paper combines rigorous mathematical derivation (the integral for $\Sigma_t$) with control theory heuristics (Position-Velocity controller). This hybrid approach is often very effective in deep learning.
*   **Potential for Transfer:** The "Gradient Norm Equalizer" is a generic solution for the imbalance problem in diffusion models. This could likely be applied to other diffusion training tasks (e.g., distillation or simple fine-tuning) to improve convergence, not just RL.
*   **Rigorous Ablation:** The authors did an excellent job isolating the effects of the micro (SDE) and macro (KL) components. The results clearly show that both are necessary; removing either leads to performance drops.
*   **Formula Complexity:** The derivation of the precise SDE (Eq 5-6) is somewhat complex for a practitioner to implement immediately (requiring custom integration logic rather than simple library calls), which might be a barrier to adoption, though the code release will help.