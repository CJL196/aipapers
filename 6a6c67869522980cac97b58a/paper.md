# Astrolabe: Steering Forward-Process Reinforcement Learning for Distilled Autoregressive Video Models

Songchun Zhang $^{1}$ , Zeyue Xue $^{2,3}$ , Siming Fu $^{2}$ , Jie Huang $^{2}$ , Xianghao Kong $^{1}$ , Yue-Ma $^{1}$ , Haoyang Huang $^{2}$ , Nan Duan $^{2§}$ , and Anyi Rao $^{1§}$ $^{1}$ HKUST $^{2}$ JD Explore Academy $^{3}$ HKU Project Page

![](images/1.jpg)  
Fig. 1: Astrolabe efficiently aligns distilled streaming video models with human preferences without re-distillation, enhancing baselines (e.g., Causal Forcing [64], LongLive [51] and Infinite-RoPE [53]) by mitigating artifacts and improving temporal consistency. We demonstrate boosted perceptual quality across: (Top) single-prompt short, (Middle) single-prompt long, and (Bottom) multi-prompt long video generation.

Abstract. Distilled autoregressive (AR) video models enable efficient streaming generation but frequently misalign with human visual preferences. Existing reinforcement learning (RL) frameworks are not naturally suited to these architectures, typically requiring either expensive Zhang. et al. re-distillation or solver-coupled reverse-process optimization that introduces considerable memory and computational overhead. We present Astrolabe, an efficient online RL framework tailored for distilled AR models. To overcome existing bottlenecks, we introduce a forward-process RL formulation based on negative-aware fine-tuning. By contrasting positive and negative samples directly at inference endpoints, this approach establishes an implicit policy improvement direction without requiring reverse-process unrolling. To scale this alignment to long videos, we propose a streaming training scheme that generates sequences progressively via a rolling KV-cache, applying RL updates exclusively to local clip windows while conditioning on prior context to ensure long-range coherence. Finally, to mitigate reward hacking, we integrate a multi-reward objective stabilized by uncertainty-aware selective regularization and dynamic reference updates. Extensive experiments demonstrate that our method consistently enhances generation quality across multiple distilled AR video models, serving as a robust and scalable alignment solution. Keywords: Video Generation · Distilled Autoregressive Models · Reinforcement Fine-tuning

## 1 Introduction

Recent advances in diffusion models $[4,5,8,14,17,18,42,48,59,61,63]$ have enabled unprecedented quality in video synthesis, yet deploying these systems for real-time interactive applications remains challenging. Conventional video diffusion models rely on extensive multi-step denoising processes, resulting in prohibitive generation latencies. Furthermore, the bidirectional attention mechanism employed by most architectures processes all frames jointly, precluding streaming generation, wherein frames must be produced sequentially. These constraints have motivated a paradigm shift toward efficient, autoregressive alternatives. To overcome these constraints, several distilled autoregressive models $[9,20,22,23,37,51]$ have emerged. These methods distill pretrained bidirectional video diffusion models into efficient autoregressive models via distribution matching distillation (DMD) $[54]$ . The resulting models leverage KV-caching for streaming inference, enabling real-time generation with the potential to support long video generation. However, while distillation ensures the student mimics the teacher's distribution, it lacks optimization for human preference. Consequently, the generated outputs frequently exhibit artifacts and unnatural motion dynamics, remaining misaligned with human preferences. Concurrently, online RL has demonstrated high efficacy in aligning LLMs with human preferences $[12, 33]$ . This success motivates a natural question: can online RL be applied to align distilled streaming video models with human visual expectations without reverting to computationally expensive pre-training or re-distillation pipelines? Aligning these models via existing methods introduces non-trivial challenges. Previous attempts at reward-guided distillation $[30]$ merely bias the supervised distillation loss by prioritizing samples with higher rewards. While this shifts the output distribution toward high-reward regions, it lacks a mechanism for active exploration and fails to penalize suboptimal generation samples. On the other hand, applying online RL via reverse-process optimization $[28,49]$ requires log-probability estimation along the sampling trajectory. This couples the algorithm to specific solvers and necessitates storing intermediate trajectory states, adding substantial memory and computational overhead that erodes the efficiency advantages of streaming models.

We present Astrolabe, an efficient and stable online RL framework for distilled AR video models, as shown in Figure 2. Firstly, to bypass the limitations of reward-weighted distillation and the overhead of reverse-process RL, we introduce a trajectory-free alignment strategy tailored for distilled AR video generation. Drawing on the principles of negative-aware fine-tuning [62], our approach contrasts positive and negative generations to establish an implicit policy improvement direction. Requiring only clean inference endpoints, our method sidesteps solver-specific unrolling and full trajectory storage, better preserving the efficiency inherent to streaming architectures. Then, while this resolves per-clip alignment efficiently, scaling to long videos remains challenging: naively unrolling and backpropagating through extended sequences is prohibitively expensive. To address this, we introduce a streaming training scheme that generates videos progressively while applying RL updates only to short segments, conditioning on prior context to retain long-range coherence. Furthermore, to prevent models from reward hacking at the expense of overall aesthetics, the framework employs a multi-reward formulation covering visual quality, motion dynamics, and text alignment. This optimization process is further stabilized by an uncertainty-aware selective regularization strategy that restricts KL penalties to samples lacking auxiliary consensus, alongside a dynamic reference update mechanism that accommodates shifting distributions during online learning. Extensive experiments on various distilled AR models validate the effectiveness of our method. Figure 1 showcases a diverse set of representative results, demonstrating that the proposed framework consistently enhances generation quality across different settings. Comprehensive evaluations demonstrate improvements across multiple benchmarks. In summary, the primary contributions of our work are as follows: (1) Astrolabe, an online reinforcement learning framework formulated to align distilled streaming video models with human visual preferences; (2) a streaming training scheme that enables scalable alignment of long videos via segment-wise optimization under historical context; and (3) a suite of stabilization techniques, encompassing multi-reward optimization and dynamic regularization, to mitigate reward hacking.

## 2 Related Work

## 2.1 Video Generative Models

Diffusion models achieve remarkable success in video synthesis $[4,5,8,14,17,18,38,48,57,59,61]$ . The strong scalability of Diffusion Transformers (DiTs) $[2,34]$ facilitates the emergence of large-scale models $[3,27,42,52]$ that generate high-quality content by jointly denoising all frames. However, this full-sequence generation requires simultaneous processing of all frames, which incurs substantial latency and precludes real-time interaction. Consequently, autoregressive approaches $[10, 19, 26, 45–47, 50, 58, 60]$ emerge to enable streaming generation by producing frames sequentially.

## 2.2 Autoregressive Video Generation

To circumvent the limitation of bidirectional diffusion models, autoregressive (AR) approaches enable streaming generation by producing frames sequentially. While AR models are inherently suitable for real-time applications, early methods $[11,21]$ relying on Teacher Forcing (TF) suffer from severe error accumulation during long-video synthesis. Recent studies explore novel training paradigms to resolve this train-test misalignment. Diffusion Forcing $[6]$ introduces conditioning at arbitrary noise levels, while CausVid $[55]$ employs block causal attention and distills bidirectional teacher via DMD $[54]$ . More recently, Self-Forcing $[22]$ and its successors $[9,13,30,51,53]$ establish post-training frameworks that systematically mitigate error accumulation. Identifying an architectural gap in the initial ODE distillation phase of these frameworks, Causal Forcing $[64]$ reveals that distilling from a bidirectional teacher violates frame-level injectivity. By employing an AR teacher for initialization instead, it theoretically bridges this gap to achieve superior real-time generation.

## 2.3 Reinforcement Learning for Generative Models

Recent successes in large language models $[12,33]$ highlight the efficacy of on-policy reinforcement learning via memory-efficient algorithms like GRPO $[36]$ . For diffusion models, DiffusionDPO $[41]$ utilizes off-policy pairs, while DanceGRPO $[49]$ and Flow-GRPO $[28]$ perform alignment by estimating reverse-trajectory log-probabilities. These reverse-process methods inherently couple the training objective to specific solvers and demand full trajectory storage. To bypass this, DiffusionNFT $[62]$ introduces solver-agnostic forward-process policy optimization. Building on this, WorldCompass $[44]$ recently adapted NFT to autoregressive world models $[39]$ . However, their framework directly optimizes heavy pre-distilled teacher models. Extending RL to highly efficient distilled AR video models remains an open problem.

## 3 Methodology

Given a distilled autoregressive video diffusion model optimized for real-time generation, our goal is to further align it with human preferences through online reinforcement learning in the post-training stage. We propose Astrolabe, a memory-efficient framework combining streaming rollout with forward-process RL optimization. Section 3.1 reviews the foundations of AR video diffusion and forward-process RL. Section 3.2 details our memory-efficient streaming rollout mechanism for scalable exploration. Section 3.3 presents the online RL optimization strategy, encompassing clip-level forward-process RL and streaming long tuning. Finally, Section 3.4 formulates our multi-reward design and selective regularization approach to mitigate reward hacking.

![](images/2.jpg)  
Fig. 2: Overview of Astrolabe. We propose a memory-efficient RL framework for distilled streaming video models. The method combines group-wise streaming rollout using a rolling KV cache for efficient group-wise sampling (see left), and clip-level forward-process RL for solver-agnostic optimization (see middle). To scale to long videos, we utilize Streaming Long Tuning with detached historical gradients. Furthermore, a multi-reward formulation paired with uncertainty-based selective regularization is employed to effectively mitigate reward hacking during training (see right). The pseudocode of the algorithm can be found in the supplementary materials.

## 3.1 Preliminaries

Autoregressive Video Diffusion Models. AR video model factorizes the joint distribution as $p(x_{1:N}) = \prod_{i=1}^{N} p(x_i | x_{<i})$ . Following the flow matching formulation, each conditional $p(x_i | x_{<i})$ is modeled by defining a probability path $x_i^t = (1 - t)x_i + t\epsilon_i$ , where $\epsilon_i \sim \mathcal{N}(0, I)$ and $t \in [0, 1]$ . The model predicts the velocity field $v_\theta$ conditioned on text c and the KV cache of preceding frames. Training paradigms such as Teacher Forcing (TF) and Diffusion Forcing (DF) minimize the frame-wise MSE between the predicted and true targets. In TF, timesteps t are shared across frames with clean ground-truth context $x_{<i}$ , whereas in DF, independent timesteps $t_i$ are sampled for each frame using noisy context $x_{j<i}^{t_j}$ . Both suffer from exposure bias due to the mismatch between training context and inference-time generation. To mitigate this, Self-Forcing [22] employs autoregressive rollouts $\{x_{1:N}^\theta\} \sim \prod_{i=1}^{N} p_\theta(x_i | x_{<i})$ to simulate inference dynamics. The objective aligns the velocity predictions of the model on these self-generated trajectories with the scores provided by teacher model. Forward-Process Reinforcement Learning. To avoid the likelihood estimation challenges of reverse-process RL, DiffusionNFT [62] optimizes diffusion models by applying rewards directly to the forward process. Given a clean generated sample $x$ with a normalized reward $\tilde{r} \in [0,1]$ , a noisy version $x^t$ is constructed for timestep $t \in [0,1]$ . Using the current $(v_{\theta})$ and old $(v_{\theta_{\mathrm{old}}})$ velocity predictors, implicit positive and negative policies are defined via interpolation:

$$
v ^ {+} = (1 - \beta) v _ {\theta_ {\mathrm{old}}} + \beta v _ {\theta}, \quad v ^ {-} = (1 + \beta) v _ {\theta_ {\mathrm{old}}} - \beta v _ {\theta}\tag{1}
$$

where $\beta$ controls the interpolation strength. The policy loss contrasts these implicit policies against the target forward velocity $v_{target}$ :

$$
\mathcal {L} _ {\mathrm{policy}} = \tilde {r} \| v ^ {+} - v _ {t a r g e t} \| _ {2} ^ {2} + (1 - \tilde {r}) \| v ^ {-} - v _ {t a r g e t} \| _ {2} ^ {2}\tag{2}
$$

This trajectory-free formulation requires only clean generated samples, enabling highly efficient, solver-agnostic training.

## 3.2 Memory-Efficient Streaming Rollout

Standard RL paradigms rely on sequence-level rollouts with global rewards. For autoregressive (AR) video generation, this introduces two critical bottlenecks: the temporal credit assignment problem, where sparse global scores fail to isolate localized visual degradation, and the prohibitive memory overhead of maintaining independent KV caches for long sequences. To overcome these limitations, we propose a group-wise streaming rollout strategy.

Rolling KV Cache with Frame Sinks. We maintain a rolling KV cache to bound memory usage. Let the sequence of generated clips be denoted as $x_{1}, x_{2}, \ldots, x_{N}$ . At generation step n, naively caching the full history $x_{<n}$ incurs a KV memory cost that grows linearly with video length, quickly becoming prohibitive for long-horizon rollouts. To resolve this, we construct a restricted visual context window $C_{n}$ comprising two components: a frame sink of S permanently retained frames that anchors global semantic context to prevent long-range drift, and a rolling window of the L most recent frames that provides fine-grained local conditioning. The model attends exclusively to the KV cache of $C_{n}$ to generate the next clip $x_{n} \sim \pi_{\theta}(\cdot | \mathcal{C}_{n}, c)$ . Since S and L are fixed hyperparameters independent of total video length N, the resident KV memory remains constant regardless of how long the video grows, enabling real-time streaming rollout. Clip-level Group-wise Sampling. Rather than generating G independent long trajectories from scratch, we autoregressively sample the visual history exactly once and freeze its KV cache as a shared prefix. At the n-th step, utilizing the memory-efficient KV states of $C_{n}$ , the model decodes G independent candidate clips in parallel:

$$
x _ {n} ^ {(i)} \sim \pi_ {\theta} (\cdot | \mathcal {C} _ {n}, c), \quad \mathrm{for} i \in \{1, \ldots , G \}\tag{3}
$$

This clip-level rollout restricts the generation overhead to the local chunk rather than the full sequence. By sharing the frozen context prefix across all G candidates, the additional cost of group-wise sampling is incurred only once per step rather than once per trajectory, substantially reducing rollout time and eliminating out-of-memory bottlenecks during reinforcement learning.

## 3.3 Online RL Optimization

Clip-level Forward-Process RL. For each candidate $x_{n}^{(i)}$ , we evaluate a composite reward $R(x_{n}^{(i)}, c)$ and compute its advantage $A^{(i)}$ via group-wise mean-centering:

$$
A ^ {(i)} = R (x _ {n} ^ {(i)}, c) - \frac {1}{G} \sum_ {j = 1} ^ {G} R (x _ {n} ^ {(j)}, c)\tag{4}
$$

This advantage is then normalized as $\tilde{r}_{i} = \text{clip}(A^{(i)}/A_{\text{max}})/2 + 0.5$ . For our T = 4 distilled model, the timestep t is sampled from $T_{distill}$ . Crucially, we discard the adaptive loss weighting of DiffusionNFT [62], as it triggers gradient explosion under large discretization gaps in distilled AR settings. Conditioned on text c and the shared KV cache $C_{n}$ , we construct the noised sample $x_{n}^{t,(i)}$ to predict velocities $v_{\theta}$ and $v_{\theta_{old}}$ . The model is optimized directly via the implicit policy loss $L_{policy}$ (Eq. 2) by substituting $x_{n}^{t,(i)}$ to derive $v_{target}$ . To further mitigate reward hacking, this objective is complemented by an uncertainty-aware selective KL penalty (Section 3.4). Streaming Long Tuning. Distilled AR models suffer from a train-short/test-long mismatch, where accumulated prediction errors cause inevitable long-horizon degradation. To address this, our training paradigm strictly simulates the dynamics of long-sequence inference while decoupling the forward rollout from gradient computation. Specifically, we first perform a full forward pass to accumulate the KV cache up to the target step. Upon reaching the active training window $x_{n}$ , the KV cache of all preceding frames $x_{<n}$ is explicitly detached from the computation graph. This detached cache serves as historical context, mimicking the progressively noisy conditions encountered during autoregressive generation. Gradients are then backpropagated through the active window. This exact formulation inherently bounds the training memory usage, circumventing the cost of backpropagation through extended trajectories.

## 3.4 Reward Design and Regularization

Multi-reward Formulation. Scalar reward functions obscure specific quality dimensions and often inadvertently encourage the model to exploit one attribute over others. To address this, we formulate a composite reward integrating three distinct axes: Visual Quality (VQ), Motion Quality (MQ), and Text-Video Alignment (TA). We compute the Visual Quality (VQ) reward as the mean HPSv3 $[31]$ score over the top 30% of frames. Excluding lower-scoring frames prevents transient motion blur from disproportionately penalizing the overall aesthetic assessment. For the Motion Quality (MQ) reward, we evaluate temporal consistency using a pre-trained VideoAlign $[29]$ strictly on grayscale inputs; removing color forces the metric to focus on motion dynamics rather than texture. Finally, the Text Alignment (TA) reward employs the standard RGB VideoAlign to measure the semantic correspondence between the text and the generated video

Uncertainty-Aware Penalty. To prevent uniform KL regularization from indiscriminately suppressing high-quality generations, we introduce a selective KL penalty targeting reward hacking via reward rank disagreement [16]. For each candidate $x_{n}^{(i)}$ , we quantify sample uncertainty as the rank discrepancy between the primary reward model $p$ and $M - 1$ auxiliary models: $\Delta_{\mathrm{rank}}^{(i)} = \mathrm{rank}_p^{(i)} - \frac{1}{M - 1}\sum_{m\neq p}\mathrm{rank}_m^{(i)}$ . High positive values indicate likely reward hacking lacking ensemble consensus. We mask these risky samples using $\mathcal{M}^{(i)} = \mathbb{1}[\Delta_{\mathrm{rank}}^{(i)} > \tau]$ , where $\tau$ is the $(1 - \rho)$ -th percentile of positive discrepancies (with risk ratio $\rho$ ). The total objective $\mathcal{L} = \mathcal{L}_{\mathrm{policy}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}$ applies the KL penalty strictly to masked samples, preserving optimization flexibility for clean data. Furthermore, to mitigate distributional shifts during online RL, the policy $\theta_{\mathrm{old}}$ follows an EMA update, and the reference policy conditionally resets $(\theta_{\mathrm{ref}}\gets \theta)$ when policy deviation surpasses $\tau_{\mathrm{KL}}$ or epochs reach $K_{\mathrm{max}}$ .

## 4 Experiments

## 4.1 Experimental Setup

Implementation Details. To validate the effectiveness of our method, we evaluate Astrolabe on distilled autoregressive models. We adopt base models trained via Self-Forcing $[22]$ , Causal-Forcing $[64]$ , and LongLive $[51]$ as our primary baselines. Training prompts are sampled from the VidProM dataset $[43]$ , specifically utilizing the filtered subset introduced in DanceGRPO $[49]$ . We employ LowRank Adaptation (LoRA) with rank r = 256 and scaling factor $\alpha = 256$ for parameter-efficient fine-tuning. To maximize memory efficiency during optimization, we do not store separate full-parameter copies for the current policy $v_{\theta}$ and the old policy $v_{\theta_{old}}$ . Instead, both policies share a single frozen base model, and we switch between their respective lightweight LoRA during the forward pass, reducing GPU memory overhead. Training operations are distributed across 48 NVIDIA H200 GPUs. Each epoch processes 48 prompts, maintaining a group size of G = 24 candidate clips per prompt. For reward computation, we integrate VideoAlign $[29]$ and HPSv3 $[31]$ into our pipeline. More details can be found in supplementary material.

## 4.2 Short-Video Single-Prompt Generation

We first validate our method under the short-video, single-prompt setting. Following VBench protocols $[24]$ , we evaluate models using 946 standard prompts. To ensure a fair comparison with Self-Forcing, we utilize the augmented prompt test set during sampling, where prompts are expanded via Qwen2.5-7B-Instruct $[1]$ using Wan2.1 $[42]$ system prompts. We integrate Astrolabe with various distilled AR models, comparing them against native AR models and bidirectional diffusion baselines. Quantitative results in Table 1 show that Astrolabe consistently enhances performance across all Self-Forcing variants. Similar gains observed in LongLive $[51]$ and Causal-Forcing $[64]$ further demonstrate the framework's generalizability across different base architectures. To further assess alignment with human preferences, we curate 100 diverse prompts from MovieGenBench $[35]$ for evaluation. We compute HPSv3 and Motion Quality scores to quantify improvements in aesthetic appeal and temporal consistency. Results indicate that our RL-tuned models outperform their base versions in these metrics while maintaining the exact inference speed of the original checkpoints. Qualitative results in Figure 3 further confirm that Astrolabe yields sharper textures and superior motion coherence without sacrificing system throughput.

![](images/3.jpg)  
Fig. 3: Qualitative comparison under the short-video, single-prompt setting. We evaluate our framework (+Ours) against other baselines. Visual results confirm that our method generates videos with significantly sharper textures and superior motion coherence, aligning better with human preferences. More results can be found in supplementary material.

## 4.3 Long-Video Single-Prompt Generation

Under the single-prompt long-video generation setting, we evaluate our method using VBench-Long protocols. For each prompt in the official dataset, we generate a 30-second video and subsequently partition it into localized clips using the standard VBench-Long evaluation scripts. Notably, while LongLive natively supports long-video generation, Self-Forcing and Causal-Forcing are exclusively trained on 5-second sequences. To enable long-horizon generation for these short-context models, we integrate the Infinity-RoPE [53] to extrapolate their positional embeddings. Furthermore, we rigorously benchmark these configurations against open-source solutions, including SkyReels-V2 [7] and FramePack [56]. Quantitative results in Table 2 report standard VBench-Long metrics measuring long-horizon quality and temporal consistency. Results indicate that our RL framework can also improve performance across long-video benchmarks, demonstrating that alignment optimizations conducted on short videos can effectively extrapolate to extended temporal horizons. Qualitative results in Figure 4 further confirm that Astrolabe yields sharper textures and superior motion coherence over extended durations.

Table 1: Quantitative results on VBench benchmarks. Integrating our approach into existing distilled models yields consistent improvements in motion quality, semantic alignment, and overall generation quality.

<table><tr><td>Method</td><td>Total↑</td><td>Quality↑</td><td>Semantic↑</td><td>HPSv3↑</td><td>MQ↑</td><td>Throughput↑</td></tr><tr><td colspan="7">Diffusion Models</td></tr><tr><td>LTX-Video [15]</td><td>80.00</td><td>82.30</td><td>70.79</td><td>8.32</td><td>1.34</td><td>8.98</td></tr><tr><td>Wan2.1 [42]</td><td>84.26</td><td>85.30</td><td>80.09</td><td>9.26</td><td>1.62</td><td>0.78</td></tr><tr><td colspan="7">AR Models</td></tr><tr><td>SkyReels-V2 [7]</td><td>82.67</td><td>84.70</td><td>74.53</td><td>9.08</td><td>1.59</td><td>0.49</td></tr><tr><td>MAGI-1 [40]</td><td>79.18</td><td>82.04</td><td>67.74</td><td>7.95</td><td>1.52</td><td>0.19</td></tr><tr><td>NOVA [10]</td><td>80.12</td><td>80.39</td><td>79.05</td><td>8.21</td><td>1.63</td><td>0.88</td></tr><tr><td>PyramidFlow [25]</td><td>81.72</td><td>84.74</td><td>69.62</td><td>8.76</td><td>1.50</td><td>6.70</td></tr><tr><td colspan="7">Distilled AR Models</td></tr><tr><td>CausVid [55]</td><td>81.20</td><td>84.05</td><td>69.80</td><td>7.56</td><td>1.22</td><td>17.0</td></tr><tr><td>Reward Forcing [30]</td><td>84.13</td><td>84.84</td><td>81.32</td><td>8.74</td><td>1.65</td><td>23.1</td></tr><tr><td>Self-Forcing [22]</td><td>83.74</td><td>84.48</td><td>80.77</td><td>9.36</td><td>1.65</td><td>17.0</td></tr><tr><td>+ Ours</td><td>83.79+.05</td><td>84.51+.03</td><td>80.92+.15</td><td>10.72+1.36</td><td>1.71+.06</td><td>17.0</td></tr><tr><td>LongLive [51]</td><td>83.22</td><td>83.68</td><td>81.37</td><td>9.38</td><td>1.51</td><td>20.7</td></tr><tr><td>+ Ours</td><td>84.93+1.71</td><td>85.83+2.15</td><td>81.36-.01</td><td>11.03+1.65</td><td>1.64+.13</td><td>20.7</td></tr><tr><td>Causal Forcing [64]</td><td>84.04</td><td>84.59</td><td>81.84</td><td>9.48</td><td>1.69</td><td>17.0</td></tr><tr><td>+ Ours</td><td>84.46+.42</td><td>85.15+.56</td><td>81.72-.12</td><td>10.84+1.36</td><td>1.80+.11</td><td>17.0</td></tr></table>

Table 2: Quantitative results on VBench-Long benchmarks. Integrating our method consistently improves the performance of long video generation baselines across both video quality and human preference metrics.

<table><tr><td>Method</td><td>Total↑</td><td>Quality↑</td><td>Semantic↑</td><td>HPSv3↑</td><td>MQ↑</td></tr><tr><td>SkyReels-V2 [7]</td><td>75.29</td><td>80.77</td><td>53.37</td><td>8.72</td><td>1.54</td></tr><tr><td>FramePack [56]</td><td>81.95</td><td>83.61</td><td>75.32</td><td>8.94</td><td>1.58</td></tr><tr><td>Self-Forcing [22]</td><td>81.59</td><td>83.82</td><td>72.70</td><td>9.12</td><td>1.61</td></tr><tr><td>+ Ours</td><td>82.03</td><td>84.36</td><td>72.71</td><td>10.38</td><td>1.72</td></tr><tr><td>LongLive [51]</td><td>83.52</td><td>85.44</td><td>75.82</td><td>9.21</td><td>1.48</td></tr><tr><td>+ Ours</td><td>84.07</td><td>86.12</td><td>75.87</td><td>10.67</td><td>1.64</td></tr><tr><td>Causal Forcing [64]</td><td>82.87</td><td>84.36</td><td>76.91</td><td>9.28</td><td>1.65</td></tr><tr><td>+ Ours</td><td>84.24</td><td>86.18</td><td>76.48</td><td>10.52</td><td>1.74</td></tr></table>

![](images/4.jpg)  
Fig. 4: Qualitative results under the single-prompt long-video setting. Our framework (+Ours) effectively translates alignment optimizations from short videos to extended temporal horizons. Our approach delivers enhanced visual details and more stable throughout the sequence.

## 4.4 Long-Video Multi-Prompt Generation

To demonstrate that our framework effectively improves human preference alignment, we evaluate Astrolabe in the setting of interactive multi-prompt long-video generation. We apply our method directly to the baselines, demonstrating how Astrolabe further enhances their capabilities. Following established protocols from LongLive $[51]$ , we curate 100 groups of narrative scripts. Each group comprises six successive 10-second prompts, yielding 60-second long-form videos. To ensure fair comparisons, short-context baselines (Self-Forcing, Causal-Forcing) are adapted for multi-prompt generation via prompt switching during the autoregressive rollout. LongLive, conversely, natively supports generative extrapolation with interactive instructions. We segment the generated videos at prompt boundaries to evaluate text alignment. CLIP scores are subsequently computed at 10-second intervals to measure clip-wise semantic adherence. Quantitative results in Table 3 show that Astrolabe improves overall generation quality, with noticeable gains in visual aesthetics and long-range motion consistency. Qualitative examples in Figure 6 further illustrate these enhancements during extended video generation. These results suggest that our framework enhances both frame-level aesthetics and temporal consistency in complex multi-prompt setting.

![](images/5.jpg)

Fig. 5: Performance improvements across different models. We evaluate our method on three models. The dashed grey lines indicate the baseline performance of the respective base models. The results demonstrate that our approach consistently improves both HPSv3 and MQ scores across all three models.  
![](images/6.jpg)  
Fig. 6: Qualitative comparison of multi-prompt long-video generation. We compare the LongLive [51] with our method. The generated sequences exhibit noticeable improvements in visual aesthetics and fine details during complex narrative transitions.

## 4.5 Ablation Studies

We conduct ablation studies to validate each component of our method. All ablations are performed on Causal-Forcing with short-video alignment unless otherwise specified. Additional discussion and details can be found in the Supplementary Material. Streaming Training Scheme. Table 4 compares different rollout and optimization strategies for 30-second video generation. Sequence-level rollout with full backpropagation causes out-of-memory errors. Our clip-level group-wise sampling with detached context achieves the best trade-off: it reduces memory consumption by $\approx2\times$ compared to clip-level full backpropagation while improving both HPSv3 and MQ. The efficiency gains stem from sharing historical context across candidate clips reducing redundant computation.

Table 3: Quantitative evaluation on long video generation. We compare these overall metrics alongside CLIP Scores evaluated across 10-second intervals (0-60s).

<table><tr><td rowspan="2">Method</td><td rowspan="2">Quality Score $\uparrow$ </td><td rowspan="2">Consistency Score $\uparrow$ </td><td rowspan="2">Aesthetic Score $\uparrow$ </td><td colspan="6">CLIP Score $\uparrow$ </td></tr><tr><td>0-10</td><td>10-20</td><td>20-30</td><td>30-40</td><td>40-50</td><td>50-60</td></tr><tr><td>SkyReels-V2 [7]</td><td>81.55</td><td>94.72</td><td>56.83</td><td>25.31</td><td>23.40</td><td>22.50</td><td>21.62</td><td>21.67</td><td>20.91</td></tr><tr><td>FramePack [56]</td><td>84.40</td><td>96.77</td><td>59.44</td><td>26.51</td><td>22.60</td><td>22.18</td><td>21.53</td><td>21.98</td><td>21.62</td></tr><tr><td>Self-Forcing [22]</td><td>83.94</td><td>95.74</td><td>58.45</td><td>26.24</td><td>24.87</td><td>23.46</td><td>21.92</td><td>22.05</td><td>21.07</td></tr><tr><td>+ Ours</td><td>84.72</td><td>95.98</td><td>59.62</td><td>26.42</td><td>24.75</td><td>23.95</td><td>22.40</td><td>21.85</td><td>21.50</td></tr><tr><td>LongLive [51]</td><td>84.28</td><td>96.05</td><td>59.89</td><td>26.63</td><td>25.77</td><td>24.65</td><td>23.99</td><td>24.52</td><td>24.11</td></tr><tr><td>+ Ours</td><td>85.15</td><td>96.16</td><td>60.75</td><td>26.80</td><td>26.15</td><td>24.45</td><td>24.55</td><td>24.30</td><td>24.65</td></tr><tr><td>Causal-Forcing [64]</td><td>84.12</td><td>95.88</td><td>59.15</td><td>26.45</td><td>25.60</td><td>23.98</td><td>22.85</td><td>22.48</td><td>22.45</td></tr><tr><td>+ Ours</td><td>84.95</td><td>95.63</td><td>60.32</td><td>26.58</td><td>25.12</td><td>23.85</td><td>23.40</td><td>23.10</td><td>22.95</td></tr></table>

![](images/7.jpg)  
(a) Multi-reward design

![](images/8.jpg)  
(b) Different $\beta$ values  
Fig. 7: Ablation studies on reward formulation and interpolation strength. (a) Optimizing a single objective induces reward hacking and degrades other quality dimensions, whereas our aggregated formulation balances visual aesthetics and motion consistency. (b) The parameter $\beta$ controls the implicit contrast between positive and negative samples, with $\beta = 1.0$ yielding the optimal trade-off for quality.

Reward Design and Regularization. Table 4 ablates our objective formulation. Single-reward optimization induces hacking: VQ-only training collapses into static frames, improving HPSv3 but degrading MQ. Our multi-reward formulation (VQ+MQ+TA) prevents this single-objective overfitting, yielding balanced improvements. Furthermore, uniform KL regularization over-constrains learning, while its omission causes instability and early MQ plateaus (Figure 8a). Our selective KL penalty with EMA reference updates resolves this by adaptively penalizing only high-uncertainty predictions. This targeted approach preserves optimization freedom for confident samples, effectively balancing exploration with stable convergence across all metrics. Removing Adaptive Weighting. DiffusionNFT [62] scales the loss using a self-normalized $x_{0}$ denominator. However, Figure 8b demonstrates this adaptive weighting destabilizes distilled AR setting. Under large discretization gaps, this dynamic denominator becomes volatile, causing the predicted $x_{0}$ norm to explode after 50 steps and triggering a sharp collapse in reward. Conversely, removing this scaling factor bounds the $x_{0}$ norm and ensures steady, monotonic reward improvements.

![](images/9.jpg)

Table 4: Ablation studies on each component. (a) and (b) show the impact of the streaming strategy and selective KL regularization. (c) compares different reward combinations.  
(a) Streaming Training

<table><tr><td>Config</td><td>HPSv3↑</td><td>MQ↑</td><td>Mem↓</td></tr><tr><td>Seq + Full BP</td><td>OOM</td><td>OOM</td><td>&gt;140</td></tr><tr><td>Seq + Detach</td><td>10.21</td><td>1.72</td><td>96.4</td></tr><tr><td>Clip + Full BP</td><td>10.58</td><td>1.76</td><td>112.3</td></tr><tr><td>Clip+Detach</td><td>10.84</td><td>1.80</td><td>54.3</td></tr></table>

(b) Selective KL Reg.

<table><tr><td>Strategy</td><td>HPSv3↑</td><td>MQ↑</td><td>TA↑</td></tr><tr><td>No KL</td><td>10.67</td><td>1.74</td><td>-0.068</td></tr><tr><td>Uni. ( $\lambda = 1e^{-4}$ )</td><td>10.52</td><td>1.71</td><td>0.012</td></tr><tr><td>Uni. ( $\lambda = 5e^{-4}$ )</td><td>10.28</td><td>1.68</td><td>0.028</td></tr><tr><td>Sel.+EMA</td><td>10.84</td><td>1.80</td><td>0.065</td></tr></table>

(c) Multi-Reward Formulation

<table><tr><td>Reward</td><td>HPSv3↑</td><td>MQ↑</td><td>TA↑</td><td>VB↑</td><td>Reward</td><td>HPSv3↑</td><td>MQ↑</td><td>TA↑</td><td>VB↑</td></tr><tr><td>Baseline</td><td>9.48</td><td>1.69</td><td>-0.015</td><td>84.04</td><td>VQ + MQ</td><td>10.67</td><td>1.74</td><td>-0.068</td><td>83.95</td></tr><tr><td>VQ only</td><td>10.92</td><td>1.58</td><td>-0.075</td><td>83.21</td><td>VQ + TA</td><td>10.71</td><td>1.62</td><td>0.055</td><td>84.12</td></tr><tr><td>MQ only</td><td>9.31</td><td>1.82</td><td>-0.058</td><td>83.67</td><td>MQ + TA</td><td>9.45</td><td>1.78</td><td>0.051</td><td>84.08</td></tr><tr><td>TA only</td><td>9.42</td><td>1.62</td><td>0.082</td><td>84.25</td><td>All (Ours)</td><td>10.84</td><td>1.80</td><td>0.065</td><td>84.46</td></tr></table>

(a) Ablation on KL penalty.  
![](images/10.jpg)

![](images/11.jpg)  
(b) Ablation on adaptive weight.  
Fig. 8: Ablation study of stabilization techniques in Astrolabe. (a) Effect of the selective KL penalty. (b) Impact of the dynamic adaptive weight mechanism.

Impact of $\beta$ . Figure 7 ablates the parameter $\beta$ , which determines the scale of the implicit guidance direction integrated into the old policy. Empirical results indicate that varying $\beta$ directly influences the temporal dynamics of the generated sequences. In our experimental setup, setting $\beta = 1$ yields higher overall visual and motion quality compared to a smaller value such as $\beta = 0.1$ . Consequently, we adopt $\beta = 1$ as the default configuration to maintain generation stability.

## 5 Conclusion

We present Astrolabe, an online RL framework for aligning distilled autoregressive video models with human preferences. Utilizing a memory-efficient, forward-process RL formulation, our method eliminates the trajectory storage overhead of reverse-process alternatives. For long-video scalability, we introduce a streaming training scheme with local-window optimization, achieving constant peak memory. To prevent reward hacking, we implement a multi-reward formulation coupled with an uncertainty-aware selective KL penalty. Extensive experiments across multiple distilled streaming architectures and benchmarks validate the effectiveness and generality of our approach.

## References

1. Bai, J., Bai, S., Chu, Y., Cui, Z., Dang, K., Deng, X., Fan, Y., Ge, W., Han, Y., Huang, F., et al.: Qwen technical report. arXiv preprint arXiv:2309.16609 (2023) 8 2. Bao, F., Nie, S., Xue, K., Cao, Y., Li, C., Su, H., Zhu, J.: All are worth words: A vit backbone for diffusion models. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 22669–22679 (2023) 3 3. Bao, F., Xiang, C., Yue, G., He, G., Zhu, H., Zheng, K., Zhao, M., Liu, S., Wang, Y., Zhu, J.: Vidu: a highly consistent, dynamic and skilled text-to-video generator with diffusion models. arXiv preprint arXiv:2405.04233 (2024) 3 4. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., Levi, Y., English, Z., Voleti, V., Letts, A., et al.: Stable video diffusion: Scaling latent video diffusion models to large datasets. arXiv preprint arXiv:2311.15127 (2023) 2, 3 5. Blattmann, A., Rombach, R., Ling, H., Dockhorn, T., Kim, S.W., Fidler, S., Kreis, K.: Align your latents: High-resolution video synthesis with latent diffusion models. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 22563–22575 (2023) 2, 3 6. Chen, B., Martí Monsó, D., Du, Y., Simchowitz, M., Tedrake, R., Sitzmann, V.: Diffusion forcing: Next-token prediction meets full-sequence diffusion. Advances in Neural Information Processing Systems 37, 24081–24125 (2024) 4 7. Chen, G., Lin, D., Yang, J., Lin, C., Zhu, J., Fan, M., Zhang, H., Chen, S., Chen, Z., Ma, C., et al.: Skyreels-v2: Infinite-length film generative model. arXiv preprint arXiv:2504.13074 (2025) 10, 13 8. Chen, H., Xia, M., He, Y., Zhang, Y., Cun, X., Yang, S., Xing, J., Liu, Y., Chen, Q., Wang, X., et al.: Videocrafter1: Open diffusion models for high-quality video generation. arXiv preprint arXiv:2310.19512 (2023) 2, 3 9. Cui, J., Wu, J., Li, M., Yang, T., Li, X., Wang, R., Bai, A., Ban, Y., Hsieh, C.J.: Self-forcing++: Towards minute-scale high-quality video generation. arXiv preprint arXiv:2510.02283 (2025) 2, 4 10. Deng, H., Pan, T., Diao, H., Luo, Z., Cui, Y., Lu, H., Shan, S., Qi, Y., Wang, X.: Autoregressive video generation without vector quantization. arXiv preprint arXiv:2412.14169 (2024) 4, 10 11. Gao, K., Shi, J., Zhang, H., Wang, C., Xiao, J., Chen, L.: Ca2-vdm: Efficient autoregressive video diffusion model with causal generation and cache sharing. arXiv preprint arXiv:2411.16375 (2024) 4 12. Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al.: Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948 (2025) 2, 4 13. Guo, Y., Yang, C., He, H., Zhao, Y., Wei, M., Yang, Z., Huang, W., Lin, D.: End-to-end training for autoregressive video diffusion via self-resampling. arXiv preprint arXiv:2512.15702 (2025) 4 14. Gupta, A., Yu, L., Sohn, K., Gu, X., Hahn, M., Li, F.F., Essa, I., Jiang, L., Lezama, J.: Photorealistic video generation with diffusion models. In: European Conference on Computer Vision. pp. 393–411. Springer (2024) 2, 3 15. HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., Levin, E., Shiran, G., Zabari, N., Gordon, O., et al.: Ltx-video: Realtime video latent diffusion. arXiv preprint arXiv:2501.00103 (2024) 10 16. He, H., Ye, Y., Liu, J., Liang, J., Wang, Z., Yuan, Z., Wang, X., Mao, H., Wan, P., Pan, L.: Gardo: Reinforcing diffusion models without reward hacking. arXiv preprint arXiv:2512.24138 (2025) 8 17. He, Y., Yang, T., Zhang, Y., Shan, Y., Chen, Q.: Latent video diffusion models for high-fidelity long video generation. arXiv preprint arXiv:2211.13221 (2022) 2, 3 18. Ho, J., Salimans, T., Gritsenko, A., Chan, W., Norouzi, M., Fleet, D.J.: Video diffusion models. Advances in neural information processing systems 35, 8633–8646 (2022) 2, 3 19. Hong, W., Ding, M., Zheng, W., Liu, X., Tang, J.: Cogvideo: Large-scale pretraining for text-to-video generation via transformers. arXiv preprint arXiv:2205.15868 (2022) 4 20. Hong, Y., Mei, Y., Ge, C., Xu, Y., Zhou, Y., Bi, S., Hold-Geoffroy, Y., Roberts, M., Fisher, M., Shechtman, E., et al.: Relic: Interactive video world model with long-horizon memory. arXiv preprint arXiv:2512.04040 (2025) 2 21. Hu, J., Hu, S., Song, Y., Huang, Y., Wang, M., Zhou, H., Liu, Z., Ma, W.Y., Sun, M.: Acdit: Interpolating autoregressive conditional modeling and diffusion transformer. arXiv preprint arXiv:2412.07720 (2024) 4 22. Huang, X., Li, Z., He, G., Zhou, M., Shechtman, E.: Self forcing: Bridging the train-test gap in autoregressive video diffusion. arXiv preprint arXiv:2506.08009 (2025) 2, 4, 5, 8, 10, 13 23. Huang, Y., Guo, H., Wu, F., Zhang, S., Huang, S., Gan, Q., Liu, L., Zhao, S., Chen, E., Liu, J., et al.: Live avatar: Streaming real-time audio-driven avatar generation with infinite length. arXiv preprint arXiv:2512.04677 (2025) 2 24. Huang, Z., He, Y., Yu, J., Zhang, F., Si, C., Jiang, Y., Zhang, Y., Wu, T., Jin, Q., Chanpaisit, N., et al.: Vbench: Comprehensive benchmark suite for video generative models. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 21807–21818 (2024) 8 25. Jin, Y., Sun, Z., Li, N., Xu, K., Jiang, H., Zhuang, N., Huang, Q., Song, Y., Mu, Y., Lin, Z.: Pyramidal flow matching for efficient video generative modeling. arXiv preprint arXiv:2410.05954 (2024) 10 26. Kondratyuk, D., Yu, L., Gu, X., Lezama, J., Huang, J., Schindler, G., Hornung, R., Birodkar, V., Yan, J., Chiu, M.C., et al.: Videopoet: A large language model for zero-shot video generation. arXiv preprint arXiv:2312.14125 (2023) 4 27. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B., Zhang, J., et al.: Hunyuanvideo: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603 (2024) 3 28. Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P., Zhang, D., Ouyang, W.: Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470 (2025) 3, 4 29. Liu, J., Liu, G., Liang, J., Yuan, Z., Liu, X., Zheng, M., Wu, X., Wang, Q., Xia, M., Wang, X., et al.: Improving video generation with human feedback. In: The Thirty-ninth Annual Conference on Neural Information Processing Systems (2025) 7, 8 30. Lu, Y., Zeng, Y., Li, H., Ouyang, H., Wang, Q., Cheng, K.L., Zhu, J., Cao, H., Zhang, Z., Zhu, X., et al.: Reward forcing: Efficient streaming video generation with rewarded distribution matching distillation. arXiv preprint arXiv:2512.04678 (2025) 2, 4, 10 31. Ma, Y., Wu, X., Sun, K., Li, H.: Hpsv3: Towards wide-spectrum human preference score. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 15086–15095 (2025) 7, 8 32. Millon, E.: Krea realtime 14b: Real-time video generation (2025), https://github.com/krea-ai/realtime-video 4 33. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al.: Training language models to follow instructions with human feedback. Advances in neural information processing systems 35, 27730–27744 (2022) 2, 4 34. Peebles, W., Xie, S.: Scalable diffusion models with transformers. In: Proceedings of the IEEE/CVF international conference on computer vision. pp. 4195–4205 (2023) 3 35. Polyak, A., Zohar, A., Brown, A., Tjandra, A., Sinha, A., Lee, A., Vyas, A., Shi, B., Ma, C.Y., Chuang, C.Y., et al.: Movie gen: A cast of media foundation models. arXiv preprint arXiv:2410.13720 (2024) 9 36. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al.: Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300 (2024) 4 37. Shin, J., Li, Z., Zhang, R., Zhu, J.Y., Park, J., Shechtman, E., Huang, X.: Motion-stream: Real-time video generation with interactive motion controls. arXiv preprint arXiv:2511.01266 (2025) 2 38. Singer, U., Polyak, A., Hayes, T., Yin, X., An, J., Zhang, S., Hu, Q., Yang, H., Ashual, O., Gafni, O., et al.: Make-a-video: Text-to-video generation without text-video data. arXiv preprint arXiv:2209.14792 (2022) 3 39. Sun, W., Zhang, H., Wang, H., Wu, J., Wang, Z., Wang, Z., Wang, Y., Zhang, J., Wang, T., Guo, C.: Worldplay: Towards long-term geometric consistency for real-time interactive world modeling. arXiv preprint arXiv:2512.14614 (2025) 4 40. Teng, H., Jia, H., Sun, L., Li, L., Li, M., Tang, M., Han, S., Zhang, T., Zhang, W., Luo, W., et al.: Magi-1: Autoregressive video generation at scale. arXiv preprint arXiv:2505.13211 (2025) 10 41. Wallace, B., Dang, M., Rafailov, R., Zhou, L., Lou, A., Purushwalkam, S., Ermon, S., Xiong, C., Joty, S., Naik, N.: Diffusion model alignment using direct preference optimization. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 8228–8238 (2024) 4 42. Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.W., Chen, D., Yu, F., Zhao, H., Yang, J., et al.: Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314 (2025) 2, 3, 8, 10 43. Wang, W., Yang, Y.: Vidprom: A million-scale real prompt-gallery dataset for text-to-video diffusion models. Advances in Neural Information Processing Systems 37, 65618–65642 (2024) 8 44. Wang, Z., Wang, T., Zhang, H., Zuo, X., Wu, J., Wang, H., Sun, W., Wang, Z., Cao, C., Zhao, H., et al.: Worldcompass: Reinforcement learning for long-horizon world models. arXiv preprint arXiv:2602.09022 (2026) 4 45. Weissenborn, D., Täckström, O., Uszkoreit, J.: Scaling autoregressive video models. arXiv preprint arXiv:1906.02634 (2019) 4 46. Wu, C., Huang, L., Zhang, Q., Li, B., Ji, L., Yang, F., Sapiro, G., Duan, N.: Godiva: Generating open-domain videos from natural descriptions. arXiv preprint arXiv:2104.14806 (2021) 4 47. Wu, C., Liang, J., Ji, L., Yang, F., Fang, Y., Jiang, D., Duan, N.: Nüwa: Visual synthesis pre-training for neural visual world creation. In: European conference on computer vision. pp. 720–736. Springer (2022) 4 48. Xing, J., Xia, M., Zhang, Y., Chen, H., Yu, W., Liu, H., Liu, G., Wang, X., Shan, Y., Wong, T.T.: Dynamicrafter: Animating open-domain images with video diffusion priors. In: European Conference on Computer Vision. pp. 399–417. Springer (2024) 2, 3 49. Xue, Z., Wu, J., Gao, Y., Kong, F., Zhu, L., Chen, M., Liu, Z., Liu, W., Guo, Q., Huang, W., et al.: Dancegrpo: Unleashing grupo on visual generation. arXiv preprint arXiv:2505.07818 (2025) 3, 4, 8 50. Yan, W., Zhang, Y., Abbeel, P., Srinivas, A.: Videogpt: Video generation using vq-vae and transformers. arXiv preprint arXiv:2104.10157 (2021) 4 51. Yang, S., Huang, W., Chu, R., Xiao, Y., Zhao, Y., Wang, X., Li, M., Xie, E., Chen, Y., Lu, Y., et al.: Longlive: Real-time interactive long video generation. arXiv preprint arXiv:2509.22622 (2025) 1, 2, 4, 8, 9, 10, 11, 12, 13 52. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., Yang, Y., Hong, W., Zhang, X., Feng, G., et al.: Cogvideo: Text-to-video diffusion models with an expert transformer. arXiv preprint arXiv:2408.06072 (2024) 3 53. Yesiltepe, H., Meral, T.H.S., Akan, A.K., Oktay, K., Yanardag, P.: Infinity-rope: Action-controllable infinite video generation emerges from autoregressive self-rollout. arXiv preprint arXiv:2511.20649 (2025) 1, 4, 10

54. Yin, T., Gharbi, M., Zhang, R., Shechtman, E., Durand, F., Freeman, W.T., Park, T.: One-step diffusion with distribution matching distillation. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 6613–6623 (2024) 2, 4 55. Yin, T., Zhang, Q., Zhang, R., Freeman, W.T., Durand, F., Shechtman, E., Huang, X.: From slow bidirectional to fast autoregressive video diffusion models. In: Proceedings of the Computer Vision and Pattern Recognition Conference. pp. 22963–22974 (2025) 4, 10 56. Zhang, L., Cai, S., Li, M., Wetzstein, G., Agrawala, M.: Frame context packing and drift prevention in next-frame-prediction video diffusion models. arXiv preprint arXiv:2504.12626 (2025) 10, 13 57. Zhao, M., Bao, F., Li, C., Zhu, J.: Egsde: Unpaired image-to-image translation via energy-guided stochastic differential equations. Advances in Neural Information Processing Systems 35, 3609–3623 (2022) 3 58. Zhao, M., He, G., Chen, Y., Zhu, H., Li, C., Zhu, J.: Riffex: A free lunch for length extrapolation in video diffusion transformers. arXiv preprint arXiv:2502.15894 (2025) 4 59. Zhao, M., Wang, R., Bao, F., Li, C., Zhu, J.: Controlvideo: conditional control for one-shot text-driven video editing and beyond. Science China Information Sciences 68(3), 132107 (2025) 2, 3 60. Zhao, M., Zhu, H., Wang, Y., Yan, B., Zhang, J., He, G., Yang, L., Li, C., Zhu, J.: Ultravico: Breaking extrapolation limits in video diffusion transformers. arXiv preprint arXiv:2511.20123 (2025) 4 61. Zhao, M., Zhu, H., Xiang, C., Zheng, K., Li, C., Zhu, J.: Identifying and solving conditional image leakage in image-to-video diffusion model. Advances in Neural Information Processing Systems 37, 30300–30326 (2024) 2, 3 62. Zheng, K., Chen, H., Ye, H., Wang, H., Zhang, Q., Jiang, K., Su, H., Ermon, S., Zhu, J., Liu, M.Y.: Diffusionnft: Online diffusion reinforcement with forward process. arXiv preprint arXiv:2509.16117 (2025) 3, 4, 6, 7, 13, 1 63. Zheng, Z., Peng, X., Yang, T., Shen, C., Li, S., Liu, H., Zhou, Y., Li, T., You, Y.: Open-sora: Democratizing efficient video production for all. arXiv preprint arXiv:2412.20404 (2024) 2 64. Zhu, H., Zhao, M., He, G., Su, H., Li, C., Zhu, J.: Causal forcing: Autoregressive diffusion distillation done right for high-quality real-time interactive video generation. arXiv preprint arXiv:2602.02214 (2026) 1, 4, 8, 9, 10, 13

## A Hyperparameters

We provide detailed hyperparameter in Table S1. Table S1: Comprehensive Hyperparameters for Astrolabe Training. We detail the configurations used across the model architecture, optimization, diffusion process, reinforcement learning, and streaming rollout.

<table><tr><td>Module</td><td>Hyperparameter</td><td>Value</td></tr><tr><td rowspan="2">Model &amp; Video Specs</td><td>Base Architecture</td><td>Causal Wan 2.1</td></tr><tr><td>Video Resolution (H × W)</td><td>480 × 832</td></tr><tr><td rowspan="4">LoRA Fine-Tuning</td><td>Rank (r)</td><td>256</td></tr><tr><td>Scaling Factor (α)</td><td>256</td></tr><tr><td>Dropout Rate</td><td>0.0</td></tr><tr><td>Gradient Checkpointing</td><td>True</td></tr><tr><td rowspan="7">Optimization</td><td>Hardware</td><td>48 × NVIDIA GPUs</td></tr><tr><td>Precision Mode</td><td>bf16 (Mixed Precision)</td></tr><tr><td>Optimizer</td><td>AdamW (β1=0.9, β2=0.999)</td></tr><tr><td>Learning Rate (η)</td><td>1e-5</td></tr><tr><td>Weight Decay</td><td>1e-4</td></tr><tr><td>Epsilon (ε)</td><td>1e-8</td></tr><tr><td>Max Gradient Norm</td><td>1.0</td></tr><tr><td rowspan="3">Diffusion Process</td><td>Distillation Timesteps (T)</td><td>4 (sampled from [1000, 750, 500, 250])</td></tr><tr><td>Timestep Shift</td><td>5.0</td></tr><tr><td>Forward Process Noise Level</td><td>0.7</td></tr><tr><td rowspan="6">Selective Regularization</td><td>Interpolation Strength (β)</td><td>1.0</td></tr><tr><td>KL Penalty Weight (λKL)</td><td>1e-4</td></tr><tr><td>Advantage Clip Max</td><td>5.0</td></tr><tr><td>Reward Normalization</td><td>Global Std with Per-Prompt Tracking</td></tr><tr><td>EMA Decay Rate (γ)</td><td>0.9</td></tr><tr><td>EMA Update Interval</td><td>1 step</td></tr><tr><td rowspan="3">Streaming Rollout</td><td>Window Selection Strategy</td><td>Random Choice</td></tr><tr><td>Rolling Window Size (L)</td><td>21 (Self-Forcing) / 15 (Longlive)</td></tr><tr><td>Frame Sink Size (S)</td><td>3</td></tr></table>

## B Theoretical Proofs and Analysis

We extend the theoretical foundation of DiffusionNFT $[62]$ from global, non-autoregressive continuous-time diffusion to the settings of autoregressive (AR) streaming generation and few-step distilled models. Specifically, we prove the optimality of local advantage guidance (Theorem 1), and establish a reward lower bound via selective KL penalty (Theorem 2).

## B.1 Conditional Improvement via Advantage Guidance

Theorem 1 (Conditional Improvement via Advantage Guidance). Let $C_{n}$ be the frozen context at step n, $\tilde{r}(x_{n},\mathcal{C}_{n})\in[0,1]$ the normalized advantage, and $\alpha\triangleq\alpha(x_{n}^{t},\mathcal{C}_{n})=\mathbb{E}_{\pi_{\mathrm{old}}}\left[\tilde{r}\mid x_{n}^{t},\mathcal{C}_{n}\right]$ the posterior positive probability. Define the implicit positive/negative distributions:

$$
\pi^ {+} (x _ {n} \mid \mathcal {C} _ {n}) = \frac {\tilde {r} \cdot \pi_ {\mathrm{old}}}{\mathbb {E} [ \tilde {r} ]}, \quad \pi^ {-} (x _ {n} \mid \mathcal {C} _ {n}) = \frac {(1 - \tilde {r}) \cdot \pi_ {\mathrm{old}}}{\mathbb {E} [ 1 - \tilde {r} ]}\tag{5}
$$

and the local policy loss ( $\beta > 0$ controls negative repulsion strength):

$$
\mathcal {L} _ {\mathrm{policy}} ^ {(n)} (\theta) = \mathbb {E} _ {t, x _ {n} ^ {t}} \Big [ \| v _ {\theta} - v ^ {+} \| ^ {2} + \beta \| v _ {\theta} - v ^ {-} \| ^ {2} \Big ]\tag{6}
$$

where $v^{\pm}$ are conditional flow matching targets under $\pi^{\pm}$ . Then the optimal velocity field satisfies:

$$
v _ {\theta} ^ {*} = v _ {\mathrm{old}} + \frac {1 - \alpha (1 + \beta)}{(1 + \beta) (1 - \alpha)} \big (v ^ {+} - v _ {\mathrm{old}} \big)\tag{7}
$$

which strictly shifts the local transition toward the advantage-weighted policy in the typical regime $\alpha(1+\beta)<1$ . Proof. Since the joint distribution factorizes as $p(x_{1:N}) = \prod_{n} p(x_{n} \mid \mathcal{C}_{n})$ , the velocity field at step n is strictly conditioned on $C_{n}$ . By Bayes' theorem, the posterior decomposes as:

$$
\pi_ {\mathrm{old}} (x _ {n} ^ {0} \mid x _ {n} ^ {t}, \mathcal {C} _ {n}) = \alpha \pi^ {+} (x _ {n} ^ {0} \mid x _ {n} ^ {t}, \mathcal {C} _ {n}) + (1 - \alpha) \pi^ {-} (x _ {n} ^ {0} \mid x _ {n} ^ {t}, \mathcal {C} _ {n})\tag{8}
$$

By the law of total expectation, the baseline velocity inherits this mixture:

$$
v _ {\mathrm{old}} = \alpha v ^ {+} + (1 - \alpha) v ^ {-}\tag{9}
$$

Let $\delta^{+} = v^{+} - v_{\mathrm{old}}$ . From Eq. (9), $v^{-} - v_{\mathrm{old}} = -\frac{\alpha}{1 - \alpha}\delta^{+}$ . Substituting into the loss and writing $u = v_{\theta} - v_{\mathrm{old}}$ :

$$
\mathcal {L} = \mathbb {E} \Big [ \| u - \delta^ {+} \| ^ {2} + \beta \big \| u + \frac {\alpha}{1 - \alpha} \delta^ {+} \big \| ^ {2} \Big ]\tag{10}
$$

Setting $\partial \mathcal{L} / \partial u = 0$ :

$$
(1 + \beta) u ^ {*} = \delta^ {+} - \frac {\beta \alpha}{1 - \alpha} \delta^ {+} = \frac {1 - \alpha (1 + \beta)}{1 - \alpha} \delta^ {+}\tag{11}
$$

which yields the stated result. When $\alpha > 0$ and $\alpha(1 + \beta) < 1$ , the shift aligns with $v^{+} - v_{old}$ , pushing the model toward the high-advantage region. As $\beta \to 0$ , this degrades to standard reward-weighted regression. Thus, optimizing the local advantage strictly improves $\pi_{\theta}(x_{n} \mid \mathcal{C}_{n})$ without requiring gradients across the full trajectory.

## B.2 Performance Lower Bound with Selective Trust Region

Theorem 2 (Performance Lower Bound with Selective Trust Region). Let $\hat{R}(x)$ be the proxy reward, $R^{*}(x)$ the true preference with $|R^{*}|\leq R_{\mathrm{max}}$ , and $\mathcal{U} = \{x\mid \Delta_{\mathrm{rank}}(x) > \tau \}$ the high-uncertainty region. Assume: \- (A3) For $x \notin U$ : $|\hat{R}(x) - R^{*}(x)| \leq \epsilon_{\mathrm{safe}}$ . - (A4) Under $\pi_{ref}$ : $E_{\pi_{ref}}[|\hat{R}-R^{*}| \mid x \in U] \leq \epsilon_{\mathrm{risk}}$ , with $\epsilon_{risk} \gg \epsilon_{safe}$ . Define the selective velocity MSE in U:

$$
\mathcal {L} _ {\mathrm{KL}} (\theta) = \mathbb {E} _ {x \sim \pi_ {\theta}, x \in \mathcal {U}} \int_ {0} ^ {1} \frac {\| v _ {\theta} (x _ {t} , t) - v _ {\mathrm{ref}} (x _ {t} , t) \| ^ {2}}{\sigma^ {2} (t)} d t\tag{12}
$$

Then the true reward of $\pi_{\theta}$ is lower-bounded by:

$$
\mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} ] \geq \mathbb {E} _ {\pi_ {\theta}} [ \hat {R} ] - \epsilon_ {\mathrm{safe}} - \pi_ {\theta} (\mathcal {U}) \bigl (\epsilon_ {\mathrm{risk}} + 2 R _ {\mathrm{max}} \sqrt {\mathcal {L} _ {\mathrm{KL}}} \bigr)\tag{13}
$$

Proof. Step 1: Regional decomposition.

$$
\mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} ] = \mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} \mid x \notin \mathcal {U} ] \cdot \pi_ {\theta} (\mathcal {U} ^ {C}) + \mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} \mid x \in \mathcal {U} ] \cdot \pi_ {\theta} (\mathcal {U})\tag{14}
$$

Step 2: Safe region. By (A3), $E_{\pi_{\theta}}[R^{*} \mid x \notin U] \geq E_{\pi_{\theta}}[\hat{R} \mid x \notin U] - \epsilon_{safe}$ . Step 3: Risk region. Since (A4) holds for $\pi_{\mathrm{ref}}$ , transferring to $\pi_{\theta}$ requires bounding the distribution shift. By the TV dual representation with $|f| \leq 2R_{\max}$ :

$$
\mathbb {E} _ {\pi_ {\theta}} [ R ^ {*} \mid \mathcal {U} ] \geq \mathbb {E} _ {\pi_ {\theta}} [ \hat {R} \mid \mathcal {U} ] - \epsilon_ {\mathrm{risk}} - 4 R _ {\mathrm{max}} \cdot D _ {\mathrm{TV}} (\pi_ {\theta} \| \pi_ {\mathrm{ref}} \mid \mathcal {U})\tag{15}
$$

Step 4: KL–TV connection. By Girsanov's theorem, the KL divergence restricted to U equals $\frac{1}{2}L_{KL}$ . Pinsker's inequality then gives:

$$
D _ {\mathrm{TV}} \leq \sqrt {\frac {1}{2} D _ {\mathrm{KL}}} = \frac {1}{2} \sqrt {\mathcal {L} _ {\mathrm{KL}}}\tag{16}
$$

Step 5: Assembly. Combining Steps 1–4 with $\pi_{\theta}(\mathcal{U}^{C}) \leq 1$ yields the stated bound. Theoretical Insight. Unlike global KL penalties that indiscriminately constrain all exploration, Astrolabe's selective penalty acts only through the $\pi_{\theta}(\mathcal{U}) \cdot 2R_{\max}\sqrt{\mathcal{L}_{\mathrm{KL}}}$ term. In safe regions ( $x \notin \mathcal{U}$ ), the policy explores freely; the trust region activates only when $\pi_{\theta}$ drifts into the high-uncertainty region $\mathcal{U}$ , naturally balancing exploration and stability.

## C Algorithm

We provide the detailed pseudocode for the training procedures of the Astro-labe framework. Algorithm 1 outlines the core forward-process reinforcement learning pipeline, termed NFT Training with Selective KL Regularization. It details the multi-reward evaluation, uncertainty quantification via rank disagreement, and the selective application of the KL penalty to mitigate reward hacking during short-clip optimization. To scale this alignment to long-sequence generation without exceeding memory constraints, Algorithm 2 presents the Streaming Training for Long Video. This algorithm leverages a rolling KV cache and detaches historical context, applying gradient updates exclusively to local active windows while maintaining long-range temporal coherence.

## D More Qualitative Results

We present additional qualitative comparisons on 30-second long video generation under the single-prompt setting in Figures S2–S29. Qualitative comparisons showing improvements over baseline distilled models and competing methods. As shown in Figure S1, our method consistently produces higher-quality and more temporally coherent videos compared to the Krea 14B baseline $[32]$ , demonstrating that our approach yields notable improvements even when applied on top of large-scale 14B models.

![](images/12.jpg)  
Fig. S1: Qualitative comparison between Krea 14B (odd rows) and with our method (+Ours, even rows)

## E Discussion

While Astrolabe establishes a robust and memory-efficient paradigm for aligning distilled autoregressive video models, several limitations warrant further investigation. Reliance on the Capability of Reward Models. Astrolabe fundamentally depends on the accuracy of the selected reward models. Currently, open-source video evaluation models (e.g., VideoAlign) exhibit strong proficiency in assessing short-term aesthetics and text-video alignment. However, their ability to evaluate complex physics, long-horizon causality, and multi-entity interactions in minute-scale videos remains limited. Consequently, if the reward model fails to penalize subtle temporal hallucinations in extended sequences, Astrolabe cannot explicitly correct them. Developing more robust, physics-aware reward models for long-form video represents a critical next step for the community. Inherent Bottlenecks of the Base Architecture. As a post-training RL framework, Astrolabe excels at shifting the generation distribution toward high-reward regions and mitigating error accumulation. However, reinforcement learning cannot arbitrarily instantiate capabilities that are entirely absent from the distilled base model. For instance, if the original streaming models (e.g., Self-Forcing or LongLive) inherently lack the capacity to render highly complex spatial geometries or specific domain knowledge due to extreme distillation, our method can optimize the presentation of existing knowledge but cannot overcome the fundamental capacity ceiling of the base architecture. <div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 NFT Training with Selective KL Regularization Require: Policy $\pi_{\theta}$, behavior policy $\pi_{\theta_{\text{old}}}$, KL reference $\pi_{\theta_{\text{ref}}}$; reward functions $\{R_m\}_{m=1}^M$; prompts $\mathcal{D}$; hyperparameters $\beta$, $\lambda_{\text{KL}}$, $K_{\text{max}}$, $\tau_{\text{KL}}$

Ensure: Optimized policy $\pi_{\theta}$
1: Initialize $\theta_{\text{old}} \leftarrow \theta$, $\theta_{\text{ref}} \leftarrow \theta$
2: Initialize risk buffer $\mathcal{B} \leftarrow \emptyset$, KL ratio $\rho \leftarrow \rho_0$, $k_{\text{last}} \leftarrow 0$
3: for each epoch $k$ do
4:    // Phase 1: Rollout and multi-reward evaluation
5:    Sample prompts $\{c_i\}_{i=1}^B \sim \mathcal{D}$
6:    Generate samples $\{x_0^{(i)}\}$ using $\pi_{\theta_{\text{old}}}$
7:    Compute rewards $\{r_m^{(i)} = R_m(x_0^{(i)}, c_i)\}$ for each reward model $m$
8:    Compute advantages $\{A^{(i)}\}$ from primary reward
9:    // Compute reward uncertainty via rank disagreement
10:    for each reward model $m$ do
11:    $\text{rank}_m^{(i)} \leftarrow \text{Rank}(\{r_m^{(j)}\}_{j=1}^B) \quad \triangleright$ Rank samples by reward $m$
12:    end for
13:    $\Delta_{\text{rank}}^{(i)} \leftarrow \text{rank}_{\text{primary}}^{(i)} - \frac{1}{M-1} \sum_{m \neq \text{primary}} \text{rank}_m^{(i)}$
14:    // Adaptive threshold via risk compensation
15:    $\rho \leftarrow \text{UPDATERISKRATIO}(\mathcal{B}, \{\Delta_{\text{rank}}^{(i)}\}, \rho)$
16:    $\tau \leftarrow \text{Percentile}(\{\Delta_{\text{rank}}^{(i)} | \Delta_{\text{rank}}^{(i)} \geq 0\}, 100 - 100\rho)$
17:    $\mathcal{M}^{(i)} \leftarrow \mathbb{1}[\Delta_{\text{rank}}^{(i)} &gt; \tau]$    ▷ High-uncertainty mask
18:    // Phase 2: Forward process optimization
19:    for each mini-batch ($x_0, A, \mathcal{M}$) do
20:    Sample $t \sim \mathcal{U}(\mathcal{T})$
21:    $x_t \leftarrow (1 - t)x_0 + t\epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$
22:    $v_\theta, v_{\theta_{\text{old}}}, v_{\theta_{\text{ref}}} \leftarrow \pi_\theta(x_t, t), \pi_{\theta_{\text{old}}} (x_t, t), \pi_{\theta_{\text{ref}}} (x_t, t)$
23:    // Policy loss
24:    $v^+ \leftarrow \beta \cdot v_\theta + (1 - \beta) \cdot v_{\theta_{\text{old}}}$
25:    $v^- \leftarrow (1 + \beta) \cdot v_{\theta_{\text{old}}} - \beta \cdot v_\theta$
26:    $\tilde{r} \leftarrow \text{clip}(A/A_{\text{max}})/2 + 0.5$
27:    $\mathcal{L}_{\text{policy}} \leftarrow \tilde{r} \|v^+ - x_0\|^2 + (1 - \tilde{r}) \|v^-$ - $x_0\|^2$
28:    // Selective KL: only on high-uncertainty samples
29:    $\mathcal{L}_{\text{KL}} \leftarrow \frac{1}{|\mathcal{M}|} \sum_{i:\mathcal{M}(i)=1} \|v_\theta^{(i)} - v_{\theta_{\text{ref}}}^{(i)}\|^2$
30:    $\mathcal{L} \leftarrow \mathcal{L}_{\text{policy}} + \lambda_{\text{KL}} \cdot \mathcal{L}_{\text{KL}}$
31:    Update: $\theta \leftarrow \theta - \eta\nabla_\theta\mathcal{L}$
32:    end for
33:    // Adaptive reference update based on KL divergence
34:    if $L_{KL} &gt; τ_{KL}$ or $k - k_{last} &gt; K_{max}$ then
35:    $θ_{ref} \leftarrow θ$    ▷ Reset KL reference
36:    $k_{last} \leftarrow k$
37:    end if
38:    $θ_{old} \leftarrow γ \cdot θ_{old} + (1 - γ) \cdot θ$
39: end for
</div> <div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Streaming Training for Long Video Require: Policy $\pi_{\theta}$, behavior policy $\pi_{\theta_{\text{old}}}$, KL reference $\pi_{\theta_{\text{ref}}}$; rewards $\{R_m\}$; prompts $\mathcal{D}$; window size $W$, total frames $F$

Ensure: Optimized policy $\pi_{\theta}$
1: Initialize $\theta_{\text{old}} \leftarrow \theta$, $\theta_{\text{ref}} \leftarrow \theta$, risk buffer $\mathcal{B} \leftarrow \emptyset$, $\rho \leftarrow \rho_0$
2: for each epoch $k$ do
3: // Select training window (synced across GPUs)
4: $s \leftarrow \text{SELECTWINDOW}(F, W)$, $F_{\text{req}} \leftarrow s + W$
5: // Phase 1: Efficient rollout with multi-reward
6: Sample prompts $\{c_i\}_{i=1}^B \sim \mathcal{D}$
7: Generate partial videos $\{x_0^{(i)}[0 : F_{\text{req}}]\}$ using $\pi_{\theta_{\text{old}}}$
8: Extract window: $x_{0,W}^{(i)} \leftarrow x_0^{(i)}[s : s + W]$
9: Compute rewards $\{r_m^{(i)} = R_m(x_{0,W}^{(i)}, c_i)\}$ for each model $m$
10: Compute advantages $\{A^{(i)}\}$
11: // Reward uncertainty via rank disagreement
12: for each reward model $m$ do
13: $\text{rank}_m^{(i)} \leftarrow \text{Rank}(\{r_m^{(j)}\}_{j=1}^B)$
14: end for
15: $\Delta_{\text{rank}}^{(i)} \leftarrow \text{rank}_{\text{primary}}^{(i)} - \frac{1}{M-1} \sum_{m \neq \text{primary}} \text{rank}_m^{(i)}$
16: $\rho \leftarrow \text{UPDATERISKRATIO}(\mathcal{B}, \{\Delta_{\text{rank}}^{(i)}\}, \rho)$
17: $\tau \leftarrow \text{Percentile}(\{\Delta_{\text{rank}}^{(i)} \geq 0\}, 100 - 100\rho)$
18: $\mathcal{M}^{(i)} \leftarrow \mathbb{1}[\Delta_{\text{rank}}^{(i)} &gt; \tau]$
19: // Phase 2: Window-focused optimization with selective KL
20: for each mini-batch ($x_0, A, \mathcal{M}$) do
21: Sample $t \sim \mathcal{U}(\mathcal{T})$, $x_t \leftarrow (1 - t)x_0 + t\varepsilon$
22: $v_\theta, v_{\theta_{\text{old}}}, v_{\theta_{\text{ref}}} \leftarrow \text{STREAMINGNFT}(x_t, t, s, W)$
23: Extract: $v_\theta, w, v_{\theta_{\text{old}}}, w, v_{\theta_{\text{ref}}}, w, x_0, W$
24: // Policy loss on window
25: $v^+ \leftarrow \beta \cdot v_\theta, w + (1 - \beta) \cdot v_{\theta_{\text{old}}}, w$
26: $v^- \leftarrow (1 + \beta) \cdot v_{\theta_{\text{old}}}, w - \beta \cdot v_\theta, w$
27: $\tilde{r} \leftarrow \text{clip}(A/A_{\text{max}})/2 + 0.5$
28: $\mathcal{L}_{\text{policy}} \leftarrow \tilde{r} \|v^+ - x_{0,W}\|^2 + (1 - \tilde{r}) \|v^-$ - $x_{0,W}\|^2$
29: // Selective KL on high-uncertainty samples
30: $\mathcal{L}_{\text{KL}} \leftarrow \frac{1}{|\mathcal{M}|} \sum_{i: \mathcal{M}(i)=1} \|v_\theta^*(i) - v_{\theta_{\text{ref}}, W}^{(i)}\|^2$
31: Update: $\theta \leftarrow \theta - \eta\nabla_\theta(\mathcal{L}_{\text{policy}} + \lambda_{\text{KL}}\mathcal{L}_{\text{KL}})$
32: end for
33: // Adaptive reference update
34: if $\mathcal{L}_{\text{KL}} &gt; \tau_{\text{KL}}$ or $k - k_{\text{last}} &gt; K_{\text{max}}$ then
35: $θ_{\text{ref}} \leftarrow θ, k_{\text{last}} &lt; k$
36: end if
37: $θ_{\text{old}} \leftarrow γ \cdot θ_{\text{old}} + (1 - γ) \cdot θ$
38: end for
</div>

Photorealistic closeup video of two pirate ships battling each other as they sail inside a cup of coffee.  
![](images/13.jpg)

Extreme close up of a 24 year old woman's eye blinking, standing in Marrakech during magic hour, cinematic film shot in 70mm, depth of field, vivid colors, cinematic  
![](images/14.jpg)  
Fig. S2: Qualitative comparison on long video generation (30s) under the single-prompt setting (Set 1).

A petri dish with a bamboo forest growing within it that has tiny red pandas running around.  
![](images/15.jpg)

A Chinese Lunar New Year celebration video with Chinese Dragon.  
![](images/16.jpg)  
Fig. S3: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 2).

The Glenfinnan Viaduct is a historic railway bridge in Scotland, UK, that crosses over the west highland line between the towns of Mallaig and Fort William. It is a stunning sight as a steam train leaves the bridge, traveling over the arch-covered viaduct. The landscape is dotted with lush greenery and rocky mountains, creating a picturesque backdrop for the train journey. The sky is blue and the sun is shining, making for a beautiful day to explore this majestic spot.

![](images/17.jpg)

A white cat driving in a car through a busy downtown street with tall buildings and pedestrians in the background  
![](images/18.jpg)  
Fig. S4: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 3).

An astronaut runs on the surface of the moon, the low angle shot shows the vast background of the moon, the movement is smooth and appears lightweight  
![](images/19.jpg)

Close up shot of a living flame wisp darting through a bustling fantasy market at night.  
![](images/20.jpg)  
Fig. S5: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 4).

A first-person POV shot rapidly flies towards a house's front door at 10x speed.  
![](images/21.jpg)

A giant humanoid, made of fluffy blue cotton candy, stomping on the ground, and roaring to the sky, clear blue sky behind them.  
![](images/22.jpg)  
Fig. S6: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 5).

A man standing in front of a burning building giving the 'thumbs up' sign.  
![](images/23.jpg)

humans walking into a dragon's open jaws descending into the underworld  
![](images/24.jpg)  
Fig. S7: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 6).

A chimp on the sidewalk doing a backflip on a skateboard.  
![](images/25.jpg)

A truck rolling backwards down a hill while a family chases it with balloons and cakes in their arms.  
![](images/26.jpg)  
Fig. S8: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 7).

Top view timelapse video of an artwork being drawn by hand with colored markers, the artwork shows a dragon flying over a castle  
![](images/27.jpg)

A red panda taking a bite of a pizza  
![](images/28.jpg)  
Fig. S9: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 8).

A cute golden dragon is walking like a model on stage, and the audience is clapping for him.  
![](images/29.jpg)

A female warrior rushes towards the camera, and suddenly she turns into a holographic monster.  
![](images/30.jpg)  
Fig. S10: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 9).

A man is eating salad  
![](images/31.jpg)

A car is on fire and exploding.  
![](images/32.jpg)  
Fig. S11: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 10).

A red bird transforms into a flag  
![](images/33.jpg)

A curtain transforms into a dancing girl  
![](images/34.jpg)  
Fig. S12: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 11).

a photorealistic video of a butterfly that can swim navigating underwater through a beautiful coral reef  
![](images/35.jpg)

a walking figure made out of water tours an art gallery with many beautiful works of art in different styles  
![](images/36.jpg)  
Fig. S13: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 12).

An ethereal moment as a figure is tethered to a majestic butterfly, soaring through a cosmic night filled with floating petals and vibrant colors, symbolizing the delicate balance between dreams and reality  
![](images/37.jpg)

Close-up of a majestic white dragon with pearlescent, silver-edged scales, icy blue eyes, elegant ivory horns, and misty breath. Focus on detailed facial features and textured scales, set against a softly blurred background  
![](images/38.jpg)  
Fig. S14: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 13).

a tortoise whose body is made of glass, with cracks that have been repaired using kintsugi, is walking on a black sand beach at sunset  
![](images/39.jpg)

A dynamic motion shot of a paper airplane morphing into a swan. The pointed nose becomes a graceful neck and head, wings unfolding and expanding. The camera moves around as the flat surfaces gain volume, creases softening into feathers. The tail section splits into webbed feet. The transformation finishes as the swan's plumage turns pristine white, its beak forming from the paper's final fold.  
![](images/40.jpg)  
Fig. S15: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 14).

A hot air balloon descending back to the ground.  
![](images/41.jpg)

Flying cars zoom through a futuristic cityscape, maneuvering around towering skyscrapers while lights flicker on the buildings, creating a constantly shifting pattern.  
![](images/42.jpg)  
Fig. S16: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 15).

A medieval castle overlooking a bustling renaissance fair.  
![](images/43.jpg)

A post-apocalyptic city overrun by nature, with vines covering buildings.  
![](images/44.jpg)  
Fig. S17: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 16).

A vibrant carnival buzzes with activity as people enjoy rides, play games, and admire colorful lights, the energy and excitement filling the air.  
![](images/45.jpg)

A futuristic city park features holographic art installations, with people walking through, pausing to admire the digital displays that blend seamlessly with the natural surroundings.  
![](images/46.jpg)  
Fig. S18: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 17).

People stroll along a vibrant city street, neon signs flashing and flickering overhead as cars pass by, and pedestrians weave through the bustling nightlife.  
![](images/47.jpg)

A fish driving a tiny submarine, exploring an underwater city.  
![](images/48.jpg)  
Fig. S19: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 18).

A monkey dressed as an astronaut, floating in a space station while juggling bananas.  
![](images/49.jpg)

A butterfly in a tiny race car, speeding around a track made of flowers.  
![](images/50.jpg)  
Fig. S20: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 19).

A person painting a sunset in the sky with a giant paintbrush.  
![](images/51.jpg)

A person playing a grand piano underwater in a crystal-clear lake.  
![](images/52.jpg)  
Fig. S21: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 20).

A person fishing for stars in a night sky with a glowing fishing rod.  
![](images/53.jpg)

A person playing an electric guitar made of lightning, with thunderous sound waves.  
![](images/54.jpg)  
Fig. S22: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 21).

A person holding an umbrella that turns rain into colorful confetti.  
![](images/55.jpg)

A person riding a giant tortoise through a desert of glass sand.  
![](images/56.jpg)  
Fig. S23: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 22).

A person playing a drum set made of thunderclouds, with each beat creating a lightning flash.  
![](images/57.jpg)

Two people on roller skates colliding in a rink, both spinning out of control.  
![](images/58.jpg)  
Fig. S24: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 23).

A surfer accelerating on a wave, carving through the water.  
![](images/59.jpg)

An astronaut fighting a large dinosaur  
![](images/60.jpg)  
Fig. S25: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 24).

Macro shot of a man wearing an antique diving helmet with dark glass and a jetpack walking on lava as a dragon flies behind him in the sky. Realistic style  
![](images/61.jpg)

An arc shot around a bonfire on a beach at night, with friends laughing and dancing in the flickering light.  
![](images/62.jpg)  
Fig. S26: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 25).

A zoom-out from a single person standing in the middle of a desert, revealing the expansive, empty sand dunes around them.  
![](images/63.jpg)

A pull-out from a dancer's feet moving gracefully, expanding to show the entire stage and audience.  
![](images/64.jpg)  
Fig. S27: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 26).

a toy robot wearing blue jeans and a white t shirt taking a pleasant stroll in Antarctica during a colorful festival  
![](images/65.jpg)

a woman wearing a green dress and a sun hat taking a pleasant stroll in Johannesburg South Africa during a winter storm  
![](images/66.jpg)  
Fig. S28: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 27).

an adorable kangaroo wearing purple overalls and cowboy boots taking a pleasant stroll in Mumbai India during a colorful festival  
![](images/67.jpg)

an adorable kangaroo wearing a green dress and a sun hat taking a pleasant stroll in Johannesburg South Africa during a colorful festival  
![](images/68.jpg)  
Fig. S29: Additional qualitative comparison on long video generation (30s) under the single-prompt setting (Set 28).