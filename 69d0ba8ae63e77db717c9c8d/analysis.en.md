# 1. Bibliographic Information

## 1.1. Title
The central topic of the paper is "Flow-Factory: A Unified Framework for Reinforcement Learning in Flow-Matching Models." It focuses on creating a standardized, modular software framework designed to facilitate the application of reinforcement learning (RL) algorithms to flow-matching generative models (such as diffusion models).

## 1.2. Authors
The authors are Bowen Ping, Chengyou Jia, and Minnan Luo from Xi'an Jiaotong University, and Hangwei Qian and Ivor Tsang from CFAR and IHPC, A*STAR. Their research backgrounds span computer vision, machine learning, and artificial intelligence, with a focus on generative models and optimization algorithms.

## 1.3. Journal/Conference
The paper was published on arXiv as a preprint (arXiv:2602.12529). As a preprint, it has not yet undergone peer review in a specific conference or journal proceedings, but it serves as a primary source for the latest developments in this specific domain.

## 1.4. Publication Year
2026.

## 1.5. Abstract
The paper presents Flow-Factory, a unified framework designed to address the engineering complexity and fragmentation in applying reinforcement learning to flow-matching models. Its core objective is to decouple algorithms, models, and rewards through a modular, registry-based architecture. This design allows for the seamless integration of new algorithms and architectures, demonstrated by supporting GRPO, DiffusionNFT, and AWM across models like Flux, Qwen-Image, and WAN. The framework offers production-ready memory optimization, flexible multi-reward training, and distributed training support, enabling researchers to prototype and scale innovations with minimal overhead.

## 1.6. Original Source Link
The paper is available as a preprint on arXiv.
Link: https://arxiv.org/abs/2602.12529
PDF Link: https://arxiv.org/pdf/2602.12529v3

# 2. Executive Summary

## 2.1. Background & Motivation
The core problem addressed in this paper is the fragmentation and high engineering barrier associated with aligning diffusion and flow-matching models using reinforcement learning (RL). While RL has proven effective for optimizing generative models based on human preferences, the rapid proliferation of new algorithms (e.g., Flow-GRPO, DanceGRPO) has led to isolated, coupled codebases. This makes it difficult to transfer algorithms across different model architectures or to benchmark them fairly. Additionally, training these models is inefficient due to memory bottlenecks caused by large frozen components (like text encoders) and the lack of flexible reward interfaces to handle complex, multi-objective optimization scenarios.

## 2.2. Main Contributions / Findings
The primary contribution is the introduction of Flow-Factory, a unified and extensible framework. Its key findings and contributions include:
1.  **Registry-Based Modular Architecture:** A design that decouples models, algorithms, rewards, and schedulers, reducing integration complexity from $O(M \times N)$ to $O(M + N)$.
2.  **Preprocessing-Based Memory Optimization:** A two-phase approach that caches condition embeddings before training, allowing frozen components to be offloaded from GPU memory. This reduces memory usage by 13% and improves training speed by 1.74x.
3.  **Flexible Multi-Reward System:** A unified interface supporting both pointwise and groupwise reward models with automatic deduplication and configurable advantage aggregation.
4.  **Validation:** The framework successfully reproduces state-of-the-art results for Flow-GRPO, DiffusionNFT, and AWM on the FLUX.1-dev model, validating its robustness and correctness.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp several foundational concepts:

*   **Flow-Matching Models:** These are a class of generative models that learn to transform a simple probability distribution (usually Gaussian noise) into a complex data distribution by learning a "velocity field." Unlike traditional diffusion models which learn the score function (gradient of the log density), flow matching models directly learn the vector field that dictates how particles move from noise to data. They are often framed as solving an Ordinary Differential Equation (ODE).
*   **Reinforcement Learning (RL):** A machine learning paradigm where an agent learns to make decisions by performing actions in an environment and receiving feedback in the form of rewards. In the context of generative models, the "policy" is the generative model itself, and the "reward" is a score indicating how good the generated sample is (e.g., aesthetic quality, text-image alignment).
*   **Stochastic Differential Equations (SDEs):** Differential equations that incorporate a random noise term. While standard flow matching uses ODEs (deterministic), RL often requires "exploration," which is introduced by adding noise to the sampling process, effectively turning the ODE into an SDE.
*   **Policy Gradient:** A family of RL algorithms that optimize the parameters of the policy directly by estimating the gradient of the expected reward.
*   **Registry Pattern:** A software design pattern used in the paper. It allows classes (like models or algorithms) to be registered in a global dictionary using a string name. This allows the system to instantiate objects dynamically based on configuration files (e.g., YAML) without hard-coding dependencies.

## 3.2. Previous Works
The paper builds upon several recent advancements in aligning generative models:

*   **Flow-GRPO (Liu et al., 2025):** This work extended the deterministic ODE sampling of flow-matching models with stochastic noise injection (SDE) to enable RL exploration. It allows for the calculation of log-probabilities required for policy gradient methods.
*   **DanceGRPO (Xue et al., 2025b):** A variant that uses a specific noise schedule (constant noise) for the SDE formulation.
*   **DiffusionNFT (Zheng et al., 2025):** An algorithm that optimizes a contrastive objective directly on the forward flow-matching process. It identifies policy improvement directions without needing tractable likelihood estimation or SDE-based sampling.
*   **Advantage Weighted Matching (AWM) (Xue et al., 2025a):** This method aligns RL optimization with the flow-matching pretraining objective by weighting the standard velocity matching loss with per-sample advantages (rewards).

## 3.3. Technological Evolution
The field has evolved from standard GANs and VAEs to Diffusion Models, and more recently to Flow-Matching Models, which offer faster sampling. Initially, these models were trained via Maximum Likelihood Estimation. The trend has shifted towards "post-training alignment" using RL to fine-tune these models on specific rewards (like human preference). The current state of the art involves complex SDE formulations and specialized loss functions, which has created the engineering fragmentation that this paper seeks to solve.

## 3.4. Differentiation Analysis
Unlike previous works that introduce specific *algorithms* (like Flow-GRPO or AWM), this paper introduces a *framework*. The core difference is that Flow-Factory does not propose a new mathematical optimization objective. Instead, it proposes a software architecture that unifies existing and future algorithms. Its innovation lies in:
1.  **Decoupling:** Separating the "what" (the model) from the "how" (the algorithm) and the "why" (the reward).
2.  **Efficiency:** Solving the practical memory issues inherent in RL fine-tuning of large models via preprocessing.
3.  **Generality:** Supporting a wider range of reward types (pointwise vs. groupwise) than typical implementations.

# 4. Methodology

## 4.1. Principles
The core methodology of Flow-Factory is built on three design principles:
1.  **Modularity:** Using a registry system to decouple components.
2.  **Efficiency:** Preprocessing static data to minimize runtime memory and computation.
3.  **Flexibility:** Supporting diverse reward models and aggregation strategies.

## 4.2. Core Methodology In-depth

### 4.2.1. Registry-Based Component Decoupling
Flow-Factory addresses the issue of code fragmentation by implementing a registry-based architecture. This architecture defines four abstract base classes that serve as standardized interfaces for different components of the RL pipeline:

1.  **`BaseAdapter`:** Handles model-specific operations such as encoding inputs, performing forward passes, and managing checkpoints.
2.  **`BaseTrainer`:** Contains the algorithmic logic, including how to sample trajectories, compute advantages (a measure of how much better an action is compared to the average), and perform optimization steps.
3.  **`BaseRewardModel`:** Defines the interface for computing reward scores.
4.  **`SDESchedulerMixin`:** A mixin class specifically for stochastic sampling, handling the calculation of log-probabilities required for policy gradient methods.

    By adhering to these interfaces, a new model architecture (e.g., a new diffusion transformer) can be supported simply by implementing `BaseAdapter`. Similarly, a new RL algorithm can be added by implementing `BaseTrainer`. These components are registered globally and instantiated via YAML configuration files. This reduces the complexity of supporting $M$ models and $N$ algorithms from $O(M \times N)$ (where every algorithm needs custom code for every model) to $O(M + N)$.

### 4.2.2. Preprocessing-Based Memory Optimization
Training large generative models with RL is memory-intensive because the models contain large frozen components (like text encoders and Variational Autoencoders (VAEs)) that consume GPU memory even if they are not being trained. Furthermore, RL training involves repeated forward passes for the same prompts, leading to redundant calculations.

Flow-Factory solves this with a two-phase approach:

1.  **Preprocessing Phase:** Before the training loop begins, the framework iterates through the dataset and computes all necessary condition embeddings (e.g., prompt embeddings from the text encoder, pooled outputs, and latents from the VAE). These embeddings are saved to disk.
2.  **Training Phase:** During the actual RL training, the frozen text encoders and VAEs are not loaded onto the GPU. Instead, the pre-computed embeddings are loaded directly from the disk into memory. This means only the main transformer backbone (the part being fine-tuned) resides on the GPU.

    This optimization significantly reduces peak GPU memory usage and increases throughput by eliminating the need to re-encode prompts in every training iteration.

The following figure (Figure 1 from the original paper) illustrates the overall architecture, including the registry system, memory optimization, and multi-reward system:

![该图像是示意图，展示了Flow-Factory框架的模块化架构。图中描述了模型、训练器和奖励的注册系统，强调了基于预处理的内存优化方法以及灵活的多奖励系统。使用$A_i = \\frac{(r_i - \\mu)}{\\sigma}$进行奖励归一化，支持不同奖励的加权组合与自定义聚合策略。此框架旨在简化算法和模型的集成，提升研究与开发效率。](images/1.jpg)
*该图像是示意图，展示了Flow-Factory框架的模块化架构。图中描述了模型、训练器和奖励的注册系统，强调了基于预处理的内存优化方法以及灵活的多奖励系统。使用$A_i = \frac{(r_i - \mu)}{\sigma}$进行奖励归一化，支持不同奖励的加权组合与自定义聚合策略。此框架旨在简化算法和模型的集成，提升研究与开发效率。*

### 4.2.3. Multi-Reward System
Modern RL alignment often requires optimizing for multiple objectives simultaneously (e.g., aesthetic quality and text alignment) or comparing groups of samples. Flow-Factory introduces a flexible multi-reward system comprising:

1.  **Unified Interfaces:** It supports `PointwiseRewardModel` (which scores a single sample) and `GroupwiseRewardModel` (which ranks a group of samples relative to each other).
2.  **Automatic Deduplication:** A `MultiRewardLoader` ensures that if multiple reward configurations share the same underlying backbone model, it is only loaded into memory once.
3.  **Configurable Aggregation:** The system allows for different strategies to combine advantages from multiple rewards, such as weighted sums or GDPO-style normalization.

### 4.2.4. Supported Algorithms: Flow-GRPO and SDE Dynamics
Flow-Factory provides a unified implementation of the Flow-GRPO algorithm. This algorithm modifies the standard deterministic Ordinary Differential Equation (ODE) used in flow matching into a Stochastic Differential Equation (SDE) to enable exploration.

The standard ODE update for a state $x_t$ at time $t$ is:
$x_{t+dt} = x_t + v_\theta(x_t, t) dt$

Flow-GRPO replaces this with the following SDE formulation. The paper presents the formula exactly as follows:

$$
{\pmb x}_{t+dt} = {\pmb x}_t + \left[ {\pmb v}_\theta({\pmb x}_t, t) + \frac{\sigma_t^2}{2t}({\pmb x}_t + (1 - t){\pmb v}_\theta({\pmb x}_t, t)) \right] dt + \sigma_t\sqrt{dt}\epsilon
$$

Where:
*   ${\pmb x}_t$: The state (image or latent) at time $t$.
*   ${\pmb v}_\theta({\pmb x}_t, t)$: The velocity field predicted by the model with parameters $\theta$.
*   `dt`: A small time step.
*   $\sigma_t$: The noise schedule coefficient at time $t$, controlling the magnitude of injected noise.
*   $\epsilon$: Random noise sampled from a standard normal distribution, $\epsilon \sim \mathcal{N}(0, I)$.
*   The term $\frac{\sigma_t^2}{2t}({\pmb x}_t + (1 - t){\pmb v}_\theta({\pmb x}_t, t))$: This is a correction term specific to the probability flow ODE formulation when converting to an SDE, ensuring the marginal distributions match the desired data distribution.

    Flow-Factory supports various noise schedules $\sigma_t$ through the `SDESchedulerMixin` interface, allowing users to switch between different dynamics like Flow-SDE, Dance-SDE, and CPS via configuration.

### 4.2.5. Supported Algorithms: DiffusionNFT
The framework also supports DiffusionNFT, an algorithm that decouples training from the sampling dynamics. It optimizes a contrastive objective directly on the forward process. The paper provides the loss function as:

$$
\mathcal{L}_{\mathrm{NFT}} = \mathbb{E}_{c, t} \left[ r ||v_\theta^+(x_t, c, t) - v||_2^2 + (1 - r) ||v_\theta^-(x_t, c, t) - v||_2^2 \right]
$$

Where:
*   $\mathbb{E}_{c, t}$: The expectation over conditions $c$ (prompts) and time $t$.
*   $r$: A scalar reward signal in the range `[0, 1]`.
*   $v_\theta^+$ and $v_\theta^-$: Represent the velocity fields of the "positive" (preferred) and "negative" policies, respectively. In practice, these are often implicit distributions created by weighting the original model's output.
*   $v$: The target velocity vector (ground truth direction from noise to data).
*   The loss minimizes the distance to the target velocity for the positive policy (weighted by $r$) and the negative policy (weighted by `1-r`). This effectively steers the model towards the positive direction.

### 4.2.6. Supported Algorithms: AWM
Finally, Flow-Factory implements Advantage Weighted Matching (AWM). This method incorporates the per-sample advantage $A$ directly into the standard flow-matching loss. The paper defines the loss as:

$$
\mathcal{L}_{\mathrm{AWM}} = \mathbb{E}_{t, \epsilon} \left[ A(\pmb x_0) \cdot ||\pmb v_\theta(\pmb x_t, t) - (\epsilon - \pmb x_0)||^2 \right]
$$

Where:
*   $\mathbb{E}_{t, \epsilon}$: Expectation over time $t$ and noise $\epsilon$.
*   $A(\pmb x_0)$: The advantage function computed for the original data sample $\pmb x_0$. This represents how much better the reward for this sample is compared to the average.
*   $\pmb v_\theta(\pmb x_t, t)$: The predicted velocity.
*   $(\epsilon - \pmb x_0)$: The target velocity in rectified flow (a specific type of flow matching), where $\epsilon$ is the noise and $\pmb x_0$ is the data.
*   By multiplying the reconstruction error by the advantage $A(\pmb x_0)$, the model focuses more on samples that yield high rewards.

# 5. Experimental Setup

## 5.1. Datasets
The experiments utilize the **FLUX.1-dev** model as the base generative architecture. FLUX is a state-of-the-art open-weight text-to-image model known for high visual quality and efficiency.

For **Reward Models**, the authors select:
1.  **PickScore:** A preference-based reward model trained on user comparisons of images. It evaluates how well an image matches a prompt and general aesthetic preferences.
2.  **Text-Rendering:** A reward model specifically designed to evaluate the accuracy of text rendered within images (a common weakness in generative models).

    These datasets/rewards were chosen because they represent standard, challenging benchmarks for aligning text-to-image models with human intent.

## 5.2. Evaluation Metrics
The primary evaluation metric used in the paper is **PickScore**.

1.  **Conceptual Definition:** PickScore is a learned metric that quantifies the preference for a generated image given a text prompt. It is derived from training a classifier on a dataset of user preferences (e.g., "Pick-a-Pic" dataset). A higher PickScore indicates that the generated image is more likely to be preferred by a human over other alternatives.
2.  **Mathematical Formula:** While the paper does not explicitly provide the formula for PickScore, it is typically implemented as a Vision Transformer (ViT) that takes an image and text prompt as input and outputs a scalar logit representing the preference score. Conceptually, it can be viewed as:
    `Score = \psi(I, T)`
    Where $\psi$ is the neural network representing the reward model, $I$ is the image, and $T$ is the text prompt.
3.  **Symbol Explanation:**
    *   $\psi$: The reward model function.
    *   $I$: The generated image.
    *   $T$: The text prompt.

## 5.3. Baselines
The paper does not compare against external frameworks (like Diffusers or HuggingFace TRL) directly in terms of performance, but rather validates its ability to reproduce the results of specific algorithms. The "baselines" in this context are the **reference implementations** of the following algorithms:
1.  **Flow-GRPO** (Liu et al., 2025)
2.  **DiffusionNFT** (Zheng et al., 2025)
3.  **AWM** (Xue et al., 2025a)

    The goal is to show that Flow-Factory can achieve performance parity with the original, specialized codebases for these algorithms.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The core experimental results demonstrate that Flow-Factory successfully reproduces the performance of state-of-the-art RL algorithms.

1.  **Reproduction of Published Results:** The authors trained FLUX.1-dev using Flow-Factory's implementations of Flow-GRPO, DiffusionNFT, and AWM, optimizing for the PickScore reward. The results showed that all three algorithms achieved consistent reward growth, reaching performance parity with the original reference implementations within similar step counts. This proves that the decoupled architecture does not introduce performance degradation or instability.
2.  **Qualitative Improvement:** Visual comparisons (Figure 3) show that all RL-finetuned variants produce images with enhanced visual quality and better alignment with prompts compared to the base FLUX.1-dev model. This confirms that the framework correctly implements the alignment logic.

    The following figure (Figure 2 from the original paper) shows the reproduction of reward curves, indicating that the framework effectively tracks the optimization trajectory of the supported algorithms:

    ![Figure 2: Reproduction of reward curves for Flow-GRPO, DiffusionNFT, and AWM on Flux.1-dev with PickScore reward.](images/2.jpg)
    *该图像是图表，展示了在 Flux.1-dev 上使用 PickScore 奖励的 Flow-GRPO、DiffusionNFT 和 AWM 的奖励曲线重现情况。图中每条曲线表示不同算法在训练过程中的表现，横轴为步数，纵轴为奖励值。*

## 6.2. Data Presentation (Tables)

The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th>Dynamics</th>
<th>Noise Schedule $\sigma_t$</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td>Flow-SDE</td>
<td>$\eta\sqrt{t}/(1 - t)$</td>
<td>Flow-GRPO (Liu et al., 2025)</td>
</tr>
<tr>
<td>Dance-SDE</td>
<td>$\eta$ (constant)</td>
<td>DanceGRPO (Xue et al., 2025b)</td>
</tr>
<tr>
<td>CPS</td>
<td>$\sigma_{t-1} \sin(\eta\pi/2)$</td>
<td>FlowCPS (Wang and Yu, 2025)</td>
</tr>
<tr>
<td>ODE</td>
<td>`0` (deterministic)</td>
<td>For NFT (Zheng et al., 2025)/AWM (Xue et al., 2025a)</td>
</tr>
</tbody>
</table>

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th>Metric</th>
<th>Without Preprocessing</th>
<th>With Preprocessing</th>
</tr>
</thead>
<tbody>
<tr>
<td>Peak GPU Memory (per device)</td>
<td>61.08 GB</td>
<td>53.14 GB ($\downarrow$13.0%)</td>
</tr>
<tr>
<td>Time per Step</td>
<td>144.02 s</td>
<td>82.68 s (1.74$\times$)</td>
</tr>
</tbody>
</table>

## 6.3. Ablation Studies / Parameter Analysis
The paper effectively treats the "Preprocessing" feature as an ablation study on efficiency.

*   **Memory Efficiency:** As shown in Table 2, enabling preprocessing reduced peak GPU memory usage per device from 61.08 GB to 53.14 GB, a reduction of 13.0%. This is a significant saving, allowing the training to fit on GPUs with less VRAM or enabling larger batch sizes.
*   **Speed Efficiency:** The time per training step dropped from 144.02 seconds to 82.68 seconds, resulting in a **1.74x speedup**. This massive improvement is attributed to the elimination of redundant encoding operations for text prompts and VAE latents during the RL loop.

    The following figure (Figure 3 from the original paper) provides a qualitative comparison of the different algorithms supported by the framework:

    ![Figure 3: Qualitative comparison of different RL algorithms on Flux.1-dev with PickScore reward. Each column shows generations for the same prompt across methods. All RL-finetuned models show improved visual quality compared to the base Flux.1-dev model.](images/3.jpg)
    *该图像是一个图表，展示了不同强化学习算法在Flux.1-dev模型上应用PickScore奖励的定性比较。每列展示了相同提示下各算法的生成结果，所有经过强化学习微调的模型在视觉质量上均优于基础Flux.1-dev模型。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
Flow-Factory introduces a unified, modular framework for applying reinforcement learning to flow-matching models. Its key contributions are a registry-based architecture that decouples models and algorithms, a preprocessing-based memory optimization strategy that significantly boosts efficiency, and a flexible multi-reward system. Experiments confirm that the framework faithfully reproduces state-of-the-art results for algorithms like Flow-GRPO, DiffusionNFT, and AWM on the FLUX.1-dev model, while simultaneously providing substantial improvements in training speed and memory utilization.

## 7.2. Limitations & Future Work
The authors do not explicitly list limitations in the conclusion. However, potential areas for future work or implicit limitations include:
*   **Preprocessing Overhead:** While training is faster, the initial preprocessing phase requires time and disk space to cache embeddings. For extremely large or dynamic datasets where prompts change frequently, this overhead might negate the benefits.
*   **Scope:** The framework currently focuses on flow-matching models. Extending this architecture to other types of generative models (like autoregressive transformers for text) would require further development of the `BaseAdapter` interfaces.

## 7.3. Personal Insights & Critique
Flow-Factory represents a crucial type of contribution in AI research: **engineering infrastructure**. Often, the pace of algorithmic research is hampered by "spaghetti code" and the difficulty of reproducing complex setups.
*   **Value of Modularity:** The reduction of complexity from $O(M \times N)$ to $O(M + N)$ is theoretically sound and practically powerful. It lowers the barrier to entry for researchers who want to try a new reward model on a new architecture without rewriting an entire training loop.
*   **Practical Impact:** The 1.74x speedup is not just a marginal gain; in RL training, where millions of steps might be needed, this represents a massive reduction in cost and carbon footprint.
*   **Transferability:** The principles of Flow-Factory (registry-based decoupling and preprocessing of static inputs) are highly transferable. They could be applied to other domains involving large composite models, such as RLHF (Reinforcement Learning from Human Feedback) for Large Language Models (LLMs), where similar memory bottlenecks exist with frozen reference models. This paper serves as an excellent blueprint for how to design robust machine learning software systems.