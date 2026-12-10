# 1. Bibliographic Information

## 1.1. Title
**Astrolabe: Steering Forward-Process Reinforcement Learning for Distilled Autoregressive Video Models**

## 1.2. Authors
Songchun Zhang $^{1}$, Zeyue Xue $^{2,3}$, Siming Fu $^{2}$, Jie Huang $^{2}$, Xianghao Kong $^{1}$, Yue Ma $^{1}$, Haoyang Huang $^{2}$, Nan Duan $^{2§}$, and Anyi Rao $^{1§}$  
- **Affiliations:**  
  - $^{1}$ HKUST (Hong Kong University of Science and Technology)  
  - $^{2}$ JD Explore Academy  
  - $^{3}$ HKU (The University of Hong Kong)  
  - $^{§}$ indicates corresponding authors.  

## 1.3. Journal/Conference
Preprint submitted on **2026-03-17** to arXiv (identifier: arXiv:2603.17051). At the time of analysis, it has not been formally published in a conference or journal, but its structure and experimental rigor are consistent with top‑tier venues in computer vision (e.g., CVPR, ECCV).

## 1.4. Publication Year
**2026**

## 1.5. Abstract
The paper proposes **Astrolabe**, an efficient online reinforcement learning (RL) framework designed to align **distilled autoregressive (AR) video models** with human visual preferences. Existing RL methods either require costly re‑distillation or heavy memory‑intensive reverse‑process optimization. Astrolabe overcomes these bottlenecks with a **forward‑process RL** formulation that contrasts positive and negative samples at the clean generation endpoint, avoiding reverse‑trajectory unrolling. To scale to long videos, a **streaming training scheme** uses a rolling KV‑cache and applies RL updates to local clip windows while conditioning on prior context to preserve long‑range coherence. A **multi‑reward objective** with **uncertainty‑aware selective regularization** mitigates reward hacking. Extensive experiments show consistent quality improvements across multiple distilled AR video models in short, long, and multi‑prompt settings.

## 1.6. Original Source Link
- **Source:** [https://arxiv.org/abs/2603.17051](https://arxiv.org/abs/2603.17051)  
- **PDF:** [https://arxiv.org/pdf/2603.17051v1](https://arxiv.org/pdf/2603.17051v1)  
- **Status:** Preprint (arXiv).

  ---

# 2. Executive Summary

## 2.1. Background & Motivation
- **Core Problem:** Distilled autoregressive video models enable fast, streaming generation but often produce misaligned outputs with artifacts and unnatural motion—human visual preferences are not satisfied.  
- **Why Important:** Real‑time interactive video applications (e.g., live streaming, gaming) require both speed and perceptual quality. Aligning these efficient models without sacrificing the speed advantage is a pressing need.  
- **Gaps in Prior Work:**  
  - Reward‑weighted distillation (e.g., Reward Forcing) merely biases the distillation loss but lacks exploration and cannot penalize bad samples effectively.  
  - Reverse‑process RL (e.g., DanceGRPO) couples training to specific solvers, stores full denoising trajectories, and incurs high memory/computation overhead, eroding the efficiency of distilled AR models.  
- **Innovative Entry Point:** Astrolabe adapts **forward‑process RL** (inspired by DiffusionNFT) to the AR video setting. By working only with clean generated samples, it avoids trajectory storage. A streaming rollout scheme with rolling KV‑cache and local‑window updates further enables long‑video training within constant GPU memory.

## 2.2. Main Contributions / Findings
1. **Astrolabe Framework:** An online RL framework tailored for distilled AR video models using forward‑process policy optimization, eliminating reverse‑process unrolling.  
2. **Streaming Training Scheme:** A memory‑efficient technique that rolls out long videos progressively with a rolling KV‑cache and backpropagates only through local windows, maintaining long‑range coherence with bounded peak memory.  
3. **Stabilization Techniques:** A multi‑reward objective (visual quality, motion dynamics, text alignment) and uncertainty‑aware selective KL regularization that penalizes only samples likely to be reward hacking, plus dynamic reference updates.  
4. **Consistent Empirical Gains:** Across three distilled AR architectures (Self‑Forcing, LongLive, Causal Forcing), Astrolabe improves perceptual quality (HPSv3, MQ), temporal consistency, and overall VBench scores while keeping inference speed unchanged.

   ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### 3.1.1. Diffusion Models and Flow Matching
**Diffusion models** generate data by gradually denoising a random signal. They define a forward noising process that corrupts a clean data $x_0$ into pure noise over $T$ steps, typically via a Gaussian transition $q(x_t|x_{t-1})$. A neural network is trained to reverse this process, predicting either the noise or the velocity field that transports noise to data.  
**Flow matching** is a continuous‑time formulation where the data‑noise interpolation is $x_t = (1-t)x_0 + t\epsilon$, with $\epsilon \sim \mathcal{N}(0,I)$ and $t \in [0,1]$. The model $v_\theta(x_t, t)$ predicts the **velocity field** (the direction and speed needed to move from $x_t$ toward $x_0$). In practice, the network is often a **Diffusion Transformer (DiT)** operating on patches of video frames.

### 3.1.2. Autoregressive (AR) Video Generation
AR video models factorize the joint distribution as `p(x_{1:N}) = \prod_{i=1}^{N} p(x_i \mid x_{<i})`. Each frame (or clip) $x_i$ is generated conditioned on all previous frames. This naturally enables **streaming generation**—frames are produced one after another. When combined with diffusion, each conditional $p(x_i \mid x_{<i})$ is a diffusion model that takes a **KV‑cache** (key‑value pairs from previous frames) as context.

### 3.1.3. Distillation of Diffusion Models (DMD)
**Distribution Matching Distillation (DMD)** trains a compact student model to match the teacher’s predicted velocity or score at a few discrete timesteps. For example, a teacher that requires 50 denoising steps can be distilled into a student that needs only 4 steps. This is the basis of many distilled AR video models (e.g., CausVid, Self‑Forcing, Causal Forcing).

### 3.1.4. Reinforcement Learning for Generative Alignment
In **RLHF (Reinforcement Learning from Human Feedback)**, a generative model (the policy) is optimized to maximize a reward signal that reflects human preferences. **Online RL** means the policy collects new data (generates videos) during training and is updated based on the reward of those fresh samples. Common techniques include **PPO** and **GRPO**.  
- **GRPO (Group Relative Policy Optimization)** estimates advantages by comparing the reward of a sample to the mean reward of a group generated from the same prompt, eliminating the need for a separate value function.  
- **Reverse‑process RL** (used in DanceGRPO, Flow‑GRPO) requires rolling out the full denoising chain and storing intermediate states to compute log‑probabilities—expensive for video.  
- **Forward‑process RL (DiffusionNFT)** operates only on clean samples $x_0$, constructing an implicit policy improvement direction by contrasting positive and negative velocity predictions, thus avoiding trajectory storage.

### 3.1.5. KV‑Cache and Rolling Cache
In autoregressive transformers, the **KV‑cache** stores key and value tensors from all previous tokens/frames to avoid recomputation. For long videos, the cache grows linearly with sequence length, causing memory issues. A **rolling KV‑cache** retains only a fixed number of recent frames plus a few permanent **frame sinks** to maintain global context, capping memory usage.

### 3.1.6. Reward Hacking
When a model optimizes a proxy reward (e.g., a learned aesthetic predictor) too aggressively, it may find spurious ways to achieve high scores without genuinely improving quality—this is **reward hacking**. Mitigation strategies include multi‑reward aggregation, KL‑regularization, and uncertainty‑aware penalties.

## 3.2. Previous Works

### 3.2.1. Distilled AR Video Models
- **CausVid [55]:** Distills a bidirectional teacher into an AR student using block causal attention and DMD.  
- **Self‑Forcing [22]:** Uses autoregressive rollouts during training to mimic inference conditions, reducing exposure bias.  
- **Causal Forcing [64]:** Addresses frame‑level injectivity in ODE distillation by initializing with an AR teacher, further improving streaming quality.  
- **LongLive [51]:** Supports native long‑video generation with interactive prompting.  
- **Reward Forcing [30]:** Biases the DMD loss by weighting samples according to a reward score—a simple but limited alignment method.

### 3.2.2. RL for Video‑Alignment
- **DanceGRPO [49]:** Applies GRPO to diffusion models by estimating reverse‑trajectory log‑probabilities; demands full trajectory storage.  
- **Flow‑GRPO [28]:** Similar approach for flow matching models.  
- **DiffusionNFT [62]:** Proposes forward‑process RL for diffusion models; uses interpolation of old and new velocity fields to define positive/negative policies. Astrolabe builds directly on this idea.

### 3.2.3. Reward Models
- **HPSv3 [31]:** A wide‑spectrum human preference predictor for images/videos, trained on large‑scale human judgments.  
- **VideoAlign [29]:** A model that evaluates video quality, motion dynamics, and text‑video alignment, also trained on human feedback.

## 3.3. Technological Evolution
The field has moved from **bidirectional diffusion models** (e.g., Wan2.1) that generate all frames at once—accurate but slow—to **AR streaming models** that produce frames incrementally for real‑time applications. Distillation techniques (DMD) enabled these AR models to retain quality while drastically reducing steps. However, distilled models still suffered from perceptual misalignment. Previous RL attempts either (i) re‑weighted distillation (Reward Forcing) without true online exploration, or (ii) used reverse‑process RL that was expensive and coupled to specific solvers. Astrolabe represents the next step: an efficient, solver‑agnostic online RL framework that respects the streaming nature of the models.

## 3.4. Differentiation Analysis
Astrolabe **differs** from:
- **Reward Forcing:** It employs online RL with group‑wise advantage estimation and explicit negative‑sample repulsion, enabling active exploration and penalty for bad samples.  
- **DanceGRPO / Flow‑GRPO:** It requires **no** reverse‑trajectory storage; memory and compute scale with the clip length, not the full sequence.  
- **DiffusionNFT:** It extends forward‑process RL to the multi‑step distilled AR setting (removing problematic adaptive weighting), adds streaming training for long videos, and introduces a multi‑reward selective KL penalty to stabilize training.

  ---

# 4. Methodology

Astrolabe’s framework is illustrated in Figure 2 and comprises three tightly integrated components: (1) a memory‑efficient streaming rollout, (2) clip‑level forward‑process RL optimization, and (3) a stabilized multi‑reward objective with uncertainty‑aware selective regularization. The following subsections unpack each component step‑by‑step, with formulas integrated into the narrative.

![Fig. 2: Overview of Astrolabe. We propose a memory-efficient RL framework for distilled streaming video models. The method combines group-wise streaming rollout using a rolling KV cache for efficient group-wise sampling (see left), and clip-level forward-process RL for solver-agnostic optimization (see middle). To scale to long videos, we utilize Streaming Long Tuning with detached historical gradients. Furthermore, a multi-reward formulation paired with uncertainty-based selective regularization is employed to effectively mitigate reward hacking during training (see right). The pseudocode of the algorithm can be found in the supplementary materials.](images/2.jpg)  
*该图像是示意图，展示了Astrolabe的记忆高效流媒体推出框架。该方法结合了具有滚动KV缓存的组内采样、适用于求解器的在线强化学习优化，以及多奖励体系和奖励黑客缓解策略，以提高生成质量并优化长视频的一致性。*
**Figure 2 (from original paper):** The full Astrolabe pipeline. Left: group‑wise streaming rollout using a rolling KV cache. Middle: clip‑level forward‑process RL with implicit positive/negative policies. Right: multi‑reward evaluation and uncertainty‑based selective KL penalty.

## 4.1. Preliminaries: AR Video Diffusion and Forward‑Process RL

The base policy $\pi_\theta$ is a distilled AR video model that generates clips conditionally on text $c$ and a KV‑cache of previous frames. In the flow matching formulation, the forward noising process for a clip $x$ is:

$$
x^t = (1 - t) x + t \epsilon, \quad \epsilon \sim \mathcal{N}(0, I), \; t \in [0,1].
$$

The model $v_\theta(x^t, t, c, \mathcal{C})$ predicts the **velocity** that drives $x^t$ toward the clean sample $x$. During distillation, the training objective is typically a mean squared error against a teacher’s velocity at a few discrete timesteps $\mathcal{T}_{\text{distill}}$.

**Forward‑process RL** (DiffusionNFT) avoids generating the whole denoising trajectory. Instead, it works with a clean generated clip $x_0$, a normalized reward (advantage) $\tilde{r} \in [0,1]$, and constructs an implicit policy update via velocity interpolation.

## 4.2. Memory‑Efficient Streaming Rollout

Standard RL rollouts for long videos would require storing independent KV‑caches for each candidate and backpropagating through the full sequence, causing prohibitive memory consumption. Astrolabe introduces a **rolling KV‑cache** and **clip‑level group‑wise sampling**.

### 4.2.1. Rolling KV‑Cache with Frame Sinks
At generation step $n$, instead of caching all previous frames $x_{<n}$, the model maintains a fixed‑size context window $\mathcal{C}_n$ composed of:
- A **frame sink** of $S$ permanently retained frames—these anchor the global semantic context and prevent long‑range drift.
- A **rolling window** of $L$ most recent frames that supply fine‑grained local conditioning.

  The next clip is generated as:
$$
x_n \sim \pi_{\theta}(\cdot \mid \mathcal{C}_n, c).
$$

Because both $S$ and $L$ are constants independent of the total video length $N$, the KV‑cache size stays bounded, enabling real‑time streaming rollouts without linear memory growth.

### 4.2.2. Clip‑level Group‑wise Sampling
Instead of running $G$ independent full‑sequence rollouts, the framework generates the visual history **once** and freezes its KV‑cache as a common prefix. Then, at step $n$, using the shared context $\mathcal{C}_n$, the model generates $G$ candidate clips in parallel:

$$
x_n^{(i)} \sim \pi_{\theta}(\cdot \mid \mathcal{C}_n, c), \quad i = 1, \dots, G.
$$

This reduces rollout overhead to the local chunk while sharing the prefix across all candidates, drastically cutting computation.

## 4.3. Online RL Optimization

The collected candidate clips are used to compute advantages and update the policy via forward‑process RL. To handle long videos, a **streaming long tuning** scheme separates context generation from gradient backpropagation.

### 4.3.1. Clip‑level Forward‑Process RL
**Step 1 – Reward and advantage.** Each candidate $x_n^{(i)}$ is scored by a composite reward $R(x_n^{(i)}, c)$ (detailed in §4.4). The advantage is obtained through group‑wise mean‑centering (akin to GRPO):

$$
A^{(i)} = R(x_n^{(i)}, c) - \frac{1}{G}\sum_{j=1}^{G} R(x_n^{(j)}, c).
$$

This advantage is normalized to a **scaled reward** in `[0,1]`:

$$
\tilde{r}_i = \frac{1}{2} \left( \operatorname{clip}\!\left(\frac{A^{(i)}}{A_{\max}}\right) + 1 \right).
$$

**Step 2 – Noised sample and velocity predictions.** A random timestep $t$ is sampled from the distillation timesteps $\mathcal{T}_{\text{distill}} = \{1000, 750, 500, 250\}$ (these are discrete indices in the original noise schedule). The forward‑process noisy copy of the clip is constructed:

$$
x_n^{t,(i)} = (1 - t)\, x_n^{(i)} + t\,\epsilon, \quad \epsilon \sim \mathcal{N}(0, I).
$$

Crucially, the **old policy** $v_{\theta_{\text{old}}}$ and the **current policy** $v_{\theta}$ share a single frozen base model, differing only in their lightweight LoRA adapters, which saves GPU memory. Both velocities $v_{\theta}(x_n^{t,(i)}, t, c, \mathcal{C}_n)$ and $v_{\theta_{\text{old}}}(x_n^{t,(i)}, t, c, \mathcal{C}_n)$ are computed.

**Step 3 – Implicit positive/negative velocities.** Following DiffusionNFT, **positive** and **negative** velocity fields are defined by interpolation:

$$
v^{+} = (1 - \beta) v_{\theta_{\text{old}}} + \beta v_{\theta},
\qquad
v^{-} = (1 + \beta) v_{\theta_{\text{old}}} - \beta v_{\theta}.
$$

Here $\beta > 0$ controls the contrast strength. Intuitively, $v^{+}$ steers the generation toward the current policy (likely higher reward), while $v^{-}$ pushes it away from the low‑reward region.

**Step 4 – Policy loss.** The target velocity $v_{\text{target}}$ is the clean clip $x_0$ itself (in the distilled flow matching setup, the target velocity is $x_0 - \epsilon$, but Astrolabe uses $x_0$ directly, which yields stable training). The policy loss contrasts the two implicit policies:

$$
\mathcal{L}_{\text{policy}} = \tilde{r} \| v^{+} - x_0 \|_2^2 + (1 - \tilde{r}) \| v^{-} - x_0 \|_2^2.
$$

When $\tilde{r} \approx 1$ (high advantage), the positive branch dominates, pulling the model toward $x_0$; when $\tilde{r} \approx 0$ (low advantage), the negative branch enforces a repulsive force away from the low‑quality sample. This trajectory‑free objective requires **no** solver‑specific unrolling and **no** full trajectory storage.

### 4.3.2. Streaming Long Tuning
Directly backpropagating through an entire long sequence would demand memory proportional to the video length. Astrolabe overcomes this via **streaming long tuning**:

1. **Full forward pass:** The model autoregressively generates clips from the start, rolling the KV‑cache forward.  
2. Upon reaching the target training window $x_n$, the KV‑cache of all preceding frames $x_{<n}$ is **detached** from the computation graph. This means gradients will not flow backward into the history.  
3. **Gradient backpropagation** is performed only through the active window $x_n$, with the detached cache serving as frozen conditioning that simulates the noisy context encountered during inference.  

   This bounding of the gradient graph to a single clip window ensures that training memory remains constant regardless of total video length.

## 4.4. Reward Design and Regularization

### 4.4.1. Multi‑Reward Formulation
A single scalar reward often invites reward hacking—e.g., optimizing purely for visual quality may lead to static frames with high aesthetic score but no motion. Astrolabe therefore aggregates **three distinct reward components**:

- **Visual Quality (VQ):** The mean HPSv3 score computed only on the top 30% frames (by per‑frame HPSv3). Excluding low‑scoring frames prevents transient motion blur from overly penalizing overall aesthetics.  
- **Motion Quality (MQ):** The VideoAlign score evaluated on **grayscale** inputs. Removing color forces the metric to focus on temporal dynamics rather than texture artifacts.  
- **Text‑Video Alignment (TA):** The standard RGB VideoAlign score measuring semantic fidelity between the input text and the generated video.

  The three sub‑rewards are combined (by a weighted sum or average, exact formula not disclosed) to form a single primary reward $R_p$ used for advantage computation. The auxiliary models (other reward models) are also retained for uncertainty estimation.

### 4.4.2. Uncertainty‑Aware Selective KL Penalty
Uniform KL regularization can penalize genuinely good generations, slowing training. Astrolabe instead applies a **selective KL penalty** only to samples that are likely to be reward‑hacked.

For each candidate $x_n^{(i)}$, $M$ reward models evaluate it. Let $\text{rank}_p^{(i)}$ be the rank of the candidate according to the primary reward model, and the **ensemble rank** be the average of the ranks from the other `M-1` auxiliary models. The **rank discrepancy** quantifies how much the primary model “over‑likes” the sample relative to the ensemble:

$$
\Delta_{\text{rank}}^{(i)} = \text{rank}_p^{(i)} - \frac{1}{M-1} \sum_{m \neq p} \text{rank}_m^{(i)}.
$$

A large positive $\Delta_{\text{rank}}^{(i)}$ signals that the primary reward is disproportionately high, suggesting the model may have exploited a narrow dimension of the reward (reward hacking).

A mask $\mathcal{M}^{(i)} = \mathbb{1}[\,\Delta_{\text{rank}}^{(i)} > \tau\,]$ identifies such “risky” samples. The threshold $\tau$ is set as the $(1-\rho)$-th percentile of all positive discrepancies, where $\rho$ is a risk ratio (e.g., 10%). The KL penalty is applied **only** to the masked subset:

$$
\mathcal{L}_{\text{KL}} = \frac{1}{|\mathcal{M}|} \sum_{i: \mathcal{M}^{(i)}=1} \| v_{\theta}^{(i)} - v_{\theta_{\text{ref}}}^{(i)} \|^2,
$$

where $v_{\theta_{\text{ref}}}$ is a reference policy (a periodically frozen copy of the current policy). The total loss becomes:

$$
\mathcal{L} = \mathcal{L}_{\text{policy}} + \lambda_{\text{KL}} \mathcal{L}_{\text{KL}}.
$$

This design penalizes only the suspicious samples, preserving the optimization flexibility for clean, high‑quality generations.

### 4.4.3. Dynamic Reference Updates
To cope with the shifting distribution during online learning, the reference policy $\theta_{\text{ref}}$ is reset to the current policy $\theta$ whenever the average KL divergence exceeds a threshold $\tau_{\text{KL}}$ or when $K_{\max}$ training epochs have elapsed. Meanwhile, the old policy $\theta_{\text{old}}$ follows a slow exponential moving average (EMA) with decay $\gamma = 0.9$, updated every step.

## 4.5. Theoretical Foundations (Supplementary)

The supplementary material provides two theorems that justify the local advantage guidance and the selective KL regularization.

**Theorem 1 (Conditional Improvement via Advantage Guidance)**  
Given a frozen context $\mathcal{C}_n$, normalized advantage $\tilde{r} \in [0,1]$, and posterior positive probability $\alpha = \mathbb{E}_{\pi_{\text{old}}}[\tilde{r} \mid x_n^t, \mathcal{C}_n]$, the optimal velocity field under the local policy loss (Eq. 6 in the supplementary) is:

$$
v_\theta^* = v_{\text{old}} + \frac{1 - \alpha(1+\beta)}{(1+\beta)(1-\alpha)} \, (v^{+} - v_{\text{old}}).
$$

When $\alpha(1+\beta) < 1$, the shift is strictly toward the advantage‑weighted policy. This proves that optimizing the local advantage on a clip‑by‑clip basis (without full‑trajectory gradients) is sufficient to improve the transition distribution.

**Theorem 2 (Performance Lower Bound with Selective Trust Region)**  
Let $\hat{R}$ be the proxy reward, $R^*$ the true preference, $\mathcal{U}$ the high‑uncertainty region (rank discrepancy above threshold), and $\epsilon_{\text{safe}}, \epsilon_{\text{risk}}$ error bounds. Then the true reward under policy $\pi_\theta$ satisfies:

$$
\mathbb{E}_{\pi_\theta}[R^*] \ge \mathbb{E}_{\pi_\theta}[\hat{R}] - \epsilon_{\text{safe}} - \pi_\theta(\mathcal{U})\,\bigl(\epsilon_{\text{risk}} + 2R_{\max}\sqrt{\mathcal{L}_{\text{KL}}}\bigr).
$$

The selective KL penalty only reduces the lower bound when the policy explores the uncertain region $\mathcal{U}$, naturally balancing exploration and stability.

---

# 5. Experimental Setup

## 5.1. Datasets

- **Training prompts:** Sampled from **VidProM** [43], specifically the filtered subset from DanceGRPO, containing diverse text prompts.  
- **Evaluation (short‑video):**  
  - **VBench** [24]: 946 standard prompts, augmented with Qwen2.5‑7B‑Instruct using Wan2.1 system prompts.  
  - **MovieGenBench** [35]: 100 diverse prompts for HPSv3 and MQ evaluation.  
- **Evaluation (long‑video):**  
  - **VBench‑Long** [24]: official dataset; 30‑second videos are generated per prompt and then partitioned into clips for scoring.  
  - **Multi‑prompt long‑video:** 100 groups of narrative scripts, each consisting of six successive 10‑second prompts, yielding 60‑second long‑form videos.

## 5.2. Evaluation Metrics

We provide a complete breakdown of each metric used in the paper, following the three‑part structure (concept, formula, symbol explanation).

### 5.2.1. VBench Metrics
VBench is a comprehensive benchmark that evaluates video generation along multiple axes. The primary aggregate scores are:

- **Total Score:** Overall performance, averaged across quality and semantic dimensions.  
- **Quality Score:** Aggregates sub‑metrics covering visual fidelity:  
  - **Subject Consistency:** Measures how well the subject’s appearance is preserved across frames.  
    > `\text{SC} = \frac{1}{N-1}\sum_{i=1}^{N-1} \text{cos\_sim}\bigl(f(I_i), f(I_{i+1})\bigr)`  
    > – $N$ is the number of frames, $I_i$ the $i$‑th frame, $f$ a DINO feature extractor, and $\text{cos\_sim}$ the cosine similarity.  
  - **Background Consistency:** Similar to subject consistency but computed on background regions.  
  - **Temporal Flickering:** Mean absolute difference between consecutive frame features.  
    > `\text{TF} = \frac{1}{N-1}\sum_{i=1}^{N-1} \|f(I_i) - f(I_{i+1})\|_1`  
  - **Motion Smoothness:** Evaluates the coherence of optical flow over time.  
  - **Dynamic Degree:** Average optical flow magnitude to quantify motion intensity.  
    > $ \text{DD} = \frac{1}{N}\sum_{i} \|\vec{v}_i\|_2 $  
    > – $\vec{v}_i$ is the optical flow vector at pixel $i$.  
  - **Aesthetic Quality:** Score from a LAION aesthetic predictor.  
    > $ \text{AES} = g_{\text{LAION}}(I) $  
  - **Imaging Quality:** Score from the MUSIQ model.  
    > $ \text{IQ} = h_{\text{MUSIQ}}(I) $  
- **Semantic Score:** Reflects object class accuracy and other semantic alignment metrics.

  **HPSv3 (Human Preference Score v3):** A pre‑trained neural network that outputs a scalar preference score for an image/video. For a video, the score is averaged over frames:

> $ \text{HPSv3}(\text{video}) = \frac{1}{N}\sum_{i=1}^{N} \text{HPSv3}(I_i) $

**MQ (Motion Quality):** Evaluated by the VideoAlign model on grayscale frames to emphasize motion dynamics:

> $ \text{MQ} = \text{VideoAlign}_{\text{grayscale}}(\text{video}) $

### 5.2.2. CLIP Score
For multi‑prompt long videos, CLIP score measures text‑video alignment at each prompt interval:

> $ \text{CLIP}_k = \cos\_\text{sim}\bigl( \text{CLIP\_T}(p_k), \text{CLIP\_V}(v_k) \bigr) $

where $p_k$ is the prompt at the $k$‑th interval, $v_k$ the corresponding video clip, and $\text{CLIP\_T}, \text{CLIP\_V}$ are the text and image encoders of the CLIP model.

### 5.2.3. Throughput
Measured in **videos per second**, indicating generation speed. Astrolabe preserves the same throughput as its base model because it does not increase inference‑time computation.

## 5.3. Baselines
The method is compared against:
- **Full‑step diffusion models:** LTX‑Video [15], Wan2.1 [42].  
- **AR models:** SkyReels‑V2 [7], MAGI‑1 [40], NOVA [10], PyramidFlow [25].  
- **Distilled AR models:** CausVid [55], Reward Forcing [30], Self‑Forcing [22], LongLive [51], Causal Forcing [64].  
  Astrolabe is applied on top of **Self‑Forcing**, **LongLive**, and **Causal Forcing** to demonstrate its generalizability.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis

### 6.1.1. Short‑Video Single‑Prompt Generation (Table 1)
The following are the results from Table 1 of the original paper:

<table>
<tr><td><b>Method</b></td><td><b>Total↑</b></td><td><b>Quality↑</b></td><td><b>Semantic↑</b></td><td><b>HPSv3↑</b></td><td><b>MQ↑</b></td><td><b>Throughput↑</b></td></tr>
<tr><td colspan="7"><i>Diffusion Models</i></td></tr>
<tr><td>LTX-Video [15]</td><td>80.00</td><td>82.30</td><td>70.79</td><td>8.32</td><td>1.34</td><td>8.98</td></tr>
<tr><td>Wan2.1 [42]</td><td>84.26</td><td>85.30</td><td>80.09</td><td>9.26</td><td>1.62</td><td>0.78</td></tr>
<tr><td colspan="7"><i>AR Models</i></td></tr>
<tr><td>SkyReels-V2 [7]</td><td>82.67</td><td>84.70</td><td>74.53</td><td>9.08</td><td>1.59</td><td>0.49</td></tr>
<tr><td>MAGI-1 [40]</td><td>79.18</td><td>82.04</td><td>67.74</td><td>7.95</td><td>1.52</td><td>0.19</td></tr>
<tr><td>NOVA [10]</td><td>80.12</td><td>80.39</td><td>79.05</td><td>8.21</td><td>1.63</td><td>0.88</td></tr>
<tr><td>PyramidFlow [25]</td><td>81.72</td><td>84.74</td><td>69.62</td><td>8.76</td><td>1.50</td><td>6.70</td></tr>
<tr><td colspan="7"><i>Distilled AR Models</i></td></tr>
<tr><td>CausVid [55]</td><td>81.20</td><td>84.05</td><td>69.80</td><td>7.56</td><td>1.22</td><td>17.0</td></tr>
<tr><td>Reward Forcing [30]</td><td>84.13</td><td>84.84</td><td>81.32</td><td>8.74</td><td>1.65</td><td>23.1</td></tr>
<tr><td>Self-Forcing [22]</td><td>83.74</td><td>84.48</td><td>80.77</td><td>9.36</td><td>1.65</td><td>17.0</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td>83.79 <small>(+.05)</small></td><td>84.51 <small>(+.03)</small></td><td>80.92 <small>(+.15)</small></td><td><b>10.72</b> <small>(+1.36)</small></td><td>1.71 <small>(+.06)</small></td><td>17.0</td></tr>
<tr><td>LongLive [51]</td><td>83.22</td><td>83.68</td><td>81.37</td><td>9.38</td><td>1.51</td><td>20.7</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td>84.93 <small>(+1.71)</small></td><td>85.83 <small>(+2.15)</small></td><td>81.36 <small>(-.01)</small></td><td><b>11.03</b> <small>(+1.65)</small></td><td>1.64 <small>(+.13)</small></td><td>20.7</td></tr>
<tr><td>Causal Forcing [64]</td><td>84.04</td><td>84.59</td><td>81.84</td><td>9.48</td><td>1.69</td><td>17.0</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td>84.46 <small>(+.42)</small></td><td>85.15 <small>(+.56)</small></td><td>81.72 <small>(-.12)</small></td><td><b>10.84</b> <small>(+1.36)</small></td><td>1.80 <small>(+.11)</small></td><td>17.0</td></tr>
</table>

**Key observations:**  
- Astrolabe **consistently and significantly boosts HPSv3** across all three base models, with gains ranging from +1.36 to +1.65. This indicates a strong improvement in human‑perceived visual quality.  
- Motion quality (MQ) also increases for every base model, e.g., from 1.69 to 1.80 on Causal Forcing, confirming better temporal dynamics.  
- Total VBench scores mostly increase, with particularly notable jumps for LongLive (+1.71) and Causal Forcing (+0.42). The semantic score is sometimes slightly lower, which is a minor trade‑off for the large aesthetic gains.  
- **Throughput remains unchanged**, proving that RL alignment does not add inference‑time overhead.

  The qualitative comparison in Figure 3 visually confirms these improvements: $+Ours$ outputs exhibit sharper textures and smoother motion.

  ![Fig. 3: Qualitative comparison under the short-video, single-prompt setting. We evaluate our framework (+Ours) against other baselines. Visual results confirm that our method generates videos with significantly sharper textures and superior motion coherence, aligning better with human preferences. More results can be found in supplementary material.](images/3.jpg)
  *该图像是对比实验结果，展示了在短视频单提示设置下，我们的方法（+Ours）与其他基线的生成效果。视觉结果显示，我们的方法生成的视频具有明显更锐利的纹理和更优越的运动一致性，更好地符合人类偏好。*
  **Figure 3 (from paper):** Our method (+Ours) generates videos with sharper details and superior motion coherence compared to other distilled AR models.

### 6.1.2. Long‑Video Single‑Prompt Generation (Table 2)
The following are the results from Table 2:

<table>
<tr><td><b>Method</b></td><td><b>Total↑</b></td><td><b>Quality↑</b></td><td><b>Semantic↑</b></td><td><b>HPSv3↑</b></td><td><b>MQ↑</b></td></tr>
<tr><td>SkyReels-V2 [7]</td><td>75.29</td><td>80.77</td><td>53.37</td><td>8.72</td><td>1.54</td></tr>
<tr><td>FramePack [56]</td><td>81.95</td><td>83.61</td><td>75.32</td><td>8.94</td><td>1.58</td></tr>
<tr><td>Self-Forcing [22]</td><td>81.59</td><td>83.82</td><td>72.70</td><td>9.12</td><td>1.61</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td>82.03</td><td>84.36</td><td>72.71</td><td><b>10.38</b></td><td>1.72</td></tr>
<tr><td>LongLive [51]</td><td>83.52</td><td>85.44</td><td>75.82</td><td>9.21</td><td>1.48</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td>84.07</td><td>86.12</td><td>75.87</td><td><b>10.67</b></td><td>1.64</td></tr>
<tr><td>Causal Forcing [64]</td><td>82.87</td><td>84.36</td><td>76.91</td><td>9.28</td><td>1.65</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td>84.24</td><td>86.18</td><td>76.48</td><td><b>10.52</b></td><td>1.74</td></tr>
</table>

On 30‑second long videos, the same trend holds: **HPSv3 jumps by 1.2‑1.5 points**, and MQ improves. Quality scores increase substantially (e.g., +2.15 for LongLive on short videos, +0.78 here). This confirms that the streaming long tuning effectively translates short‑clip alignment to extended sequences, even when base models were originally trained only on short clips (Self‑Forcing and Causal Forcing use Infinity‑RoPE for length extrapolation).

Figure 4 provides qualitative evidence of the improved visual details and stability in long videos.

![Fig. 4: Qualitative results under the single-prompt long-video setting. Our framework (+Ours) effectively translates alignment optimizations from short videos to extended temporal horizons. Our approach delivers enhanced visual details and more stable throughout the sequence.](images/4.jpg)  
*该图像是图示展示了在单提示长视频设置下的定性结果。我们的框架（+Ours）有效地将短视频的对齐优化转换为扩展的时间范围，呈现出增强的视觉细节和更稳定的序列表现。*
**Figure 4:** Astrolabe (+Ours) delivers enhanced visual fidelity and consistent quality throughout the 30‑second sequence.

### 6.1.3. Multi‑Prompt Long‑Video Generation (Table 3)
The following are the results from Table 3:

<table>
<thead>
<tr>
<th rowspan="2"><b>Method</b></th>
<th rowspan="2"><b>Quality Score ↑</b></th>
<th rowspan="2"><b>Consistency Score ↑</b></th>
<th rowspan="2"><b>Aesthetic Score ↑</b></th>
<th colspan="6"><b>CLIP Score ↑</b></th>
</tr>
<tr>
<th>0‑10</th><th>10‑20</th><th>20‑30</th><th>30‑40</th><th>40‑50</th><th>50‑60</th>
</tr>
</thead>
<tbody>
<tr><td>SkyReels-V2 [7]</td><td>81.55</td><td>94.72</td><td>56.83</td><td>25.31</td><td>23.40</td><td>22.50</td><td>21.62</td><td>21.67</td><td>20.91</td></tr>
<tr><td>FramePack [56]</td><td>84.40</td><td>96.77</td><td>59.44</td><td>26.51</td><td>22.60</td><td>22.18</td><td>21.53</td><td>21.98</td><td>21.62</td></tr>
<tr><td>Self-Forcing [22]</td><td>83.94</td><td>95.74</td><td>58.45</td><td>26.24</td><td>24.87</td><td>23.46</td><td>21.92</td><td>22.05</td><td>21.07</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td><b>84.72</b></td><td>95.98</td><td>59.62</td><td>26.42</td><td>24.75</td><td>23.95</td><td>22.40</td><td>21.85</td><td>21.50</td></tr>
<tr><td>LongLive [51]</td><td>84.28</td><td>96.05</td><td>59.89</td><td>26.63</td><td>25.77</td><td>24.65</td><td>23.99</td><td>24.52</td><td>24.11</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td><b>85.15</b></td><td>96.16</td><td><b>60.75</b></td><td>26.80</td><td>26.15</td><td>24.45</td><td>24.55</td><td>24.30</td><td>24.65</td></tr>
<tr><td>Causal Forcing [64]</td><td>84.12</td><td>95.88</td><td>59.15</td><td>26.45</td><td>25.60</td><td>23.98</td><td>22.85</td><td>22.48</td><td>22.45</td></tr>
<tr><td>&nbsp;&nbsp;+ Ours</td><td><b>84.95</b></td><td>95.63</td><td>60.32</td><td>26.58</td><td>25.12</td><td>23.85</td><td>23.40</td><td>23.10</td><td>22.95</td></tr>
</tbody>
</table>

Across six prompt transitions in a 60‑second video, Astrolabe improves quality and aesthetic scores for all base models. CLIP scores at later intervals (40‑60 s) are often higher or on par with baselines, indicating that the alignment does not break down as the video lengthens. The qualitative example in Figure 6 demonstrates improved visual aesthetics and fine details during complex narrative transitions.

![Fig. 6: Qualitative comparison of multi-prompt long-video generation. We compare the LongLive \[51\] with our method. The generated sequences exhibit noticeable improvements in visual aesthetics and fine details during complex narrative transitions.](images/6.jpg)  
*该图像是图表，展示了LongLive与我们的生成方法在多提示长视频生成上的定性比较。不同生成模型的序列在视觉美感和复杂叙事转场时的细节上显著改善。*
**Figure 6:** Compared to LongLive, our method (+Ours) produces noticeably better visual aesthetics in multi‑prompt long‑video generation.

## 6.2. Ablation Studies

All ablations are performed on the Causal‑Forcing model for short‑video alignment.

### 6.2.1. Streaming Training Scheme (Table 4a)
The impact of different rollout and optimization strategies:

<table>
<tr><td><b>Config</b></td><td><b>HPSv3↑</b></td><td><b>MQ↑</b></td><td><b>Mem (GB) ↓</b></td></tr>
<tr><td>Seq + Full BP</td><td>OOM</td><td>OOM</td><td> &gt;140</td></tr>
<tr><td>Seq + Detach</td><td>10.21</td><td>1.72</td><td>96.4</td></tr>
<tr><td>Clip + Full BP</td><td>10.58</td><td>1.76</td><td>112.3</td></tr>
<tr><td>Clip + Detach (Ours)</td><td><b>10.84</b></td><td><b>1.80</b></td><td><b>54.3</b></td></tr>
</table>

- **Seq + Full BP** runs out of memory.  
- **Seq + Detach** reduces memory but still yields lower scores because the detached history carries noise.  
- **Clip + Full BP** uses more memory than Ours and achieves slightly lower quality.  
- **Clip + Detach** strikes the best balance: highest HPSv3 and MQ with only 54.3 GB, approximately half the memory of clip‑full‑BP.

  This demonstrates that the streaming rollout with detached context is both memory‑efficient and effective at preserving temporal coherence.

### 6.2.2. Selective KL Regularization (Table 4b and Figure 8a)
The effect of different KL penalty strategies:

<table>
<tr><td><b>Strategy</b></td><td><b>HPSv3↑</b></td><td><b>MQ↑</b></td><td><b>TA↑</b></td></tr>
<tr><td>No KL</td><td>10.67</td><td>1.74</td><td>-0.068</td></tr>
<tr><td>Uniform (λ=1e-4)</td><td>10.52</td><td>1.71</td><td>0.012</td></tr>
<tr><td>Uniform (λ=5e-4)</td><td>10.28</td><td>1.68</td><td>0.028</td></tr>
<tr><td>Selective + EMA (Ours)</td><td><b>10.84</b></td><td><b>1.80</b></td><td><b>0.065</b></td></tr>
</table>

- Removing KL entirely leads to instability (negative TA) and slightly lower MQ.  
- Uniform KL, even with a low weight, reduces HPSv3 and MQ, showing it over‑constrains learning.  
- **Selective KL** achieves the best HPSv3, MQ, and TA, confirming that penalizing only high‑uncertainty samples preserves optimization freedom for good generations.

  Figure 8a further illustrates that selective KL prevents the early plateau in MQ that occurs without KL or with uniform KL.

  ![该图像是一个图表，显示了在不同训练步骤下的 x0 Norm 值变化。红色线条表示在没有自适应权重情况下的结果，而蓝色线条则为有自适应权重的情况，数据呈现了训练过程中的明确趋势。](images/10.jpg)
  *该图像是一个图表，显示了在不同训练步骤下的 x0 Norm 值变化。红色线条表示在没有自适应权重情况下的结果，而蓝色线条则为有自适应权重的情况，数据呈现了训练过程中的明确趋势。*
  **Figure 8a:** Without KL (No KL) and with uniform KL, the MQ plateaus early. Selective KL (Sel.+EMA) maintains improvement.

### 6.2.3. Multi‑Reward Formulation (Table 4c)
Single‑reward training leads to clear hacking:

<table>
<tr><td><b>Reward</b></td><td><b>HPSv3↑</b></td><td><b>MQ↑</b></td><td><b>TA↑</b></td><td><b>VB↑</b></td></tr>
<tr><td>Baseline (no RL)</td><td>9.48</td><td>1.69</td><td>-0.015</td><td>84.04</td></tr>
<tr><td>VQ only</td><td><b>10.92</b></td><td>1.58</td><td>-0.075</td><td>83.21</td></tr>
<tr><td>MQ only</td><td>9.31</td><td>1.82</td><td>-0.058</td><td>83.67</td></tr>
<tr><td>TA only</td><td>9.42</td><td>1.62</td><td><b>0.082</b></td><td>84.25</td></tr>
<tr><td>VQ + MQ</td><td>10.67</td><td>1.74</td><td>-0.068</td><td>83.95</td></tr>
<tr><td>VQ + TA</td><td>10.71</td><td>1.62</td><td>0.055</td><td>84.12</td></tr>
<tr><td>MQ + TA</td><td>9.45</td><td>1.78</td><td>0.051</td><td>84.08</td></tr>
<tr><td>All (Ours)</td><td>10.84</td><td><b>1.80</b></td><td>0.065</td><td><b>84.46</b></td></tr>
</table>

- **VQ only** collapses motion (MQ drops to 1.58) because the model learns to produce static, aesthetically pleasing frames.  
- **MQ only** degrades visual quality.  
- **TA only** yields good alignment but poor motion.  
- The combination **VQ + MQ + TA** achieves the best balance across all metrics, demonstrating that the multi‑reward objective is essential to prevent reward hacking.

### 6.2.4. Removing Adaptive Weighting (Figure 8b)
The original DiffusionNFT used an adaptive weighting that scaled the loss inversely with the $x_0$ norm. In the distilled AR setting with large timestep gaps, this denominator becomes unstable, causing the predicted $x_0$ norm to explode and reward to collapse after ~50 steps. Removing this weighting stabilizes the norm and yields steady reward improvements, as shown in Figure 8b.

![该图像是一个评估结果的折线图，展示了在不同训练步骤下的评估 HP5v3 分数。蓝线代表使用自适应权重的情况，红线表示不使用时的结果。图中显示，随着训练步骤的增加，使用自适应权重的模型表现逐渐提高。 该图提供了模型学习过程中评分的变化趋势。](images/11.jpg)  
*该图像是一个评估结果的折线图，展示了在不同训练步骤下的评估 HP5v3 分数。蓝线代表使用自适应权重的情况，红线表示不使用时的结果。图中显示，随着训练步骤的增加，使用自适应权重的模型表现逐渐提高。 该图提供了模型学习过程中评分的变化趋势。*
**Figure 8b:** The blue line (without adaptive weight) shows stable $x_0$ norm, while the red line (with adaptive weight) explodes, causing a sharp drop in reward (right panel).

### 6.2.5. Impact of Interpolation Strength $\beta$ (Figure 7b)
$\beta$ controls the shift between positive and negative implicit policies. $\beta = 1.0$ yields the best visual and motion quality; $\beta = 0.1$ produces noticeably lower MQ. Astrolabe uses $\beta = 1.0$ as the default.

![该图像是示意图，展示了不同 beta 值下的生成效果。上方展示了 beta=1 和 beta=0.1 的示例，可能用于对比在不同参数设置下生成模型的表现。下方则呈现了相同条件下生成的图像，便于分析不同 beta 值对图像质量的影响。](images/8.jpg)  
*该图像是示意图，展示了不同 beta 值下的生成效果。上方展示了 beta=1 和 beta=0.1 的示例，可能用于对比在不同参数设置下生成模型的表现。下方则呈现了相同条件下生成的图像，便于分析不同 beta 值对图像质量的影响。*
**Figure 7b:** The parameter $\beta = 1.0$ (left) yields superior visual and motion quality compared to $\beta = 0.1$ (right).

### 6.2.6. Performance Curves (Figure 5)
Figure 5 shows the training dynamics on three base models. Both HPSv3 and MQ rise steadily and surpass the baseline (dashed grey lines), demonstrating that Astrolabe’s optimization is reliable and the gains are not due to initial fluctuation.

![该图像是三幅图表，展示了不同训练步骤下的HPSv3和MQ评分。每幅图表分别对应Causal-Forcing、LongLive和Self-Forcing模型，横轴为训练步骤，纵轴为评分，描绘了模型在训练过程中的性能变化。](images/5.jpg)  
*该图像是三幅图表，展示了不同训练步骤下的HPSv3和MQ评分。每幅图表分别对应Causal-Forcing、LongLive和Self-Forcing模型，横轴为训练步骤，纵轴为评分，描绘了模型在训练过程中的性能变化。*
**Figure 5:** Training curves for the three models. HPSv3 (top) and MQ (bottom) steadily increase and exceed baselines.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
Astrolabe is an efficient, scalable online RL framework for aligning distilled AR video models with human visual preferences. By employing **forward‑process RL**, it eliminates the trajectory storage overhead of reverse‑process alternatives. The **streaming training scheme** with rolling KV‑cache and detached history enables alignment of long videos within constant GPU memory. The **multi‑reward objective** and **uncertainty‑aware selective KL penalty** effectively prevent reward hacking without sacrificing exploration. Extensive experiments on three distilled AR architectures demonstrate consistent improvements in visual quality, motion dynamics, and text alignment across short, long, and multi‑prompt scenarios, all while preserving the same inference throughput.

## 7.2. Limitations & Future Work
The authors candidly note several limitations:
- **Reliance on Reward Models:** The quality of alignment is bounded by the accuracy of the reward models (VideoAlign, HPSv3). These models are strong on short‑term aesthetics but may fail to penalize subtle temporal hallucinations or complex physics in minute‑long videos.  
- **Base Model Ceiling:** RL fine‑tuning can only redistribute the existing capabilities of the distilled model; it cannot inject entirely new capacities.  
- **Very long videos (>2 minutes):** While 60‑second generation is demonstrated, further work is needed to extend to even longer horizons while maintaining stability.

  Future directions include developing more robust, physics‑aware reward models and investigating how to combine RL with architectural improvements for longer contexts.

## 7.3. Personal Insights & Critique
Astrolabe is a well‑engineered solution that bridges a practical gap. Its strengths lie in:
- **Efficiency:** Solver‑agnostic forward‑process RL is a clever way to avoid the burden of reverse‑process rollouts, making alignment accessible even with limited compute budgets.  
- **Scalability:** The streaming training scheme is a neat trick to train on long videos without memory blow‑up, and the theoretical justification (Theorem 1, 2) gives confidence in its correctness.  
- **Anti‑hacking Design:** The selective KL penalty based on rank disagreement is a principled method to combat reward hacking; it could be applied beyond video generation.

**Potential issues:**  
- The paper does not fully disclose how the three reward sub‑scores (VQ, MQ, TA) are aggregated into a single scalar for advantage computation. A weighted sum with equal weights is plausible, but the exact combination could affect the balance and should be clarified.  
- The reliance on specific, separately trained reward models (VideoAlign, HPSv3) means the alignment is tied to their biases. A unified reward model trained on a large‑scale human feedback video dataset might be more robust.  
- The experiments are confined to models distilled from Wan2.1; the generalizability to other base diffusion architectures (e.g., Stable Diffusion 3, CogVideo) is not shown.

**Broader Impact:**  
This work makes a convincing case that online RL can be efficiently applied to streaming video models. The forward‑process paradigm could inspire similar alignment methods for other real‑time generative tasks (speech synthesis, interactive image generation) where trajectory storage is prohibitive. Overall, Astrolabe is a solid contribution that pushes the frontier of practical, human‑aligned video generation.