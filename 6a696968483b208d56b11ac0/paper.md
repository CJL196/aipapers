# Manifold-Aware Exploration for Reinforcement Learning in Video Generation

Mingzhe Zheng $^{*12}$ Weijie Kong $^{*2}$ Yue Wu $^{\ddagger2}$ Dengyang Jiang $^{1}$ Yue Ma $^{1}$ Xuanhua He $^{1}$ Bin Lin $^{2}$ Kaixiong Gong $^{2}$ Zhao Zhong $^{2}$ Liefeng Bo $^{2}$ Qifeng Chen $^{\dagger1}$ Harry Yang $^{\dagger1}$

![](images/1.jpg)

(a.1)  
![](images/2.jpg)  

Prompt: ...A train constructed entirely of edible delights begins its journey... From its candy-cane chimneys, it rhythmically releases vast, billowing clouds of pink marshmallow steam... Prompt: ...Within the cup, a silky, creamy, warm milk foam already forms, ...Then, a delicate, steady stream of dark brown espresso, with hints of glossy caramel, is carefully poured from above...

![](images/3.jpg)  
Figure 1. Illustration of SAGE-GRPO. (Left) (a.1) At a higher noise region, Euler-style discretization introduces a purple region of extra energy (discretization error) beyond the true integral; we focus on the true integral region below, not this extra energy. (a.2) Our precise SDE removes unnecessary noise energy in high-noise regions, enabling more precise exploration and a better-learned data manifold. (Right) (b) Our method with improved exploration yields more stable and better-aligned generations compared with DanceGRPO (Xue et al., 2025), FlowGRPO (Liu et al., 2025b), and CPS (Wang & Yu, 2025).

## Abstract

Group Relative Policy Optimization (GRPO) methods for video generation like FlowGRPO remain far less reliable than their counterparts for language models and images. This gap arises because video generation has a complex solution space, and the ODE-to-SDE conversion used for exploration can inject excess noise, lowering rollout quality and making reward estimates less reliable, which destabilizes post-training alignment. To address this problem, we view the pretrained model as defining a valid video data manifold and formulate the core problem as constraining exploration within the vicinity of this manifold, ensuring that rollout quality is preserved and reward estimates remain reliable. We propose SAGE-GRPO (Stable Alignment via Exploration), which applies constraints at both micro and macro levels. At the micro level, we derive a precise manifold-aware SDE with a logarithmic curvature correction and introduce a gradient norm equalizer to stabilize sampling and updates across timesteps. At the macro level, we use a dual trust region with a periodic moving anchor and stepwise constraints so that the trust region tracks checkpoints that are closer to the manifold and limits long-horizon drift. We evaluate SAGEGRPO on HunyuanVideo1.5 using the original VideoAlign as the reward model and observe consistent gains over previous methods in VQ, MQ, TA, and visual metrics (CLIPScore, PickScore), demonstrating superior performance in both reward maximization and overall video quality. The code and visual gallery are available at here.

## 1. Introduction

Group Relative Policy Optimization (GRPO) is a direct way to align video generation models with reward signals (Ho et al., 2020; Song et al., 2020b;a; Ma et al., 2025; Kong et al., 2024; Wu et al., 2025; Wan et al., 2025; Gao et al., 2025), but it has not yet been as reliable for video as it is for language models and images (Guo et al., 2025; Shao et al., 2024; Achiam et al., 2023; Shen et al., 2025). In GRPO training for video generation, we must draw a group of rollouts by converting the deterministic ODE sampler into an SDE sampler so that the policy can explore through diverse samples (Li et al., 2025a). Video generation has a large, structured solution space, so this exploration is easily disturbed. Current video GRPO baselines such as Dance-GRPO and FlowGRPO rely on an Euler-style discretization and first-order approximations when deriving the SDE noise standard deviation (as shown in Table 1) (Black et al., 2023; Liu et al., 2025b; Xue et al., 2025). The resulting first-order truncation error can inject excess noise energy during sampling (shown in Figure 1(a.1)), which lowers rollout quality in high-noise steps and makes reward evaluation less reliable. This raises the following question: how can we obtain an accurate sampling path that improves rollout quality and stabilizes GRPO for video generation?

![](images/4.jpg)  
Figure 2. Geometric interpretation of noise injection strategies. Conventional linear SDEs (red) inject exploration noise using first-order approximations, ignoring signal decay curvature and causing off-manifold drift that results in temporal jitter and artifacts. Our Manifold-Aware SDE (blue) uses a logarithmic correction term so that exploration noise is concentrated closer to the flow trajectory and the video manifold, reducing off-manifold drift.

Table 1. Comparison of SDE noise injection strategies used in video GRPO.

<table><tr><td>Method</td><td>Standard Deviation  $\Sigma_{t}^{1/2}$ </td></tr><tr><td>DanceGRPO</td><td> $\eta\sqrt{\sigma_{t}-\sigma_{t+1}}$ </td></tr><tr><td>FlowGRPO</td><td> $\eta\sqrt{\frac{\sigma_{t}}{1-\sigma_{t}}(\sigma_{t}-\sigma_{t+1})}$ </td></tr><tr><td>Ours (Precise)</td><td> $\eta\sqrt{\left[-(\sigma_{t}-\sigma_{t+1})+\log\left(\frac{1-\sigma_{t+1}}{1-\sigma_{t}}\right)\right]}$ </td></tr></table>

Flow-matching video generators parameterized by $\theta$ induce trajectories that are constrained by a pre-trained video generation model (Liu et al., 2022; Lipman et al., 2022; Wang et al., 2024). We treat this model as defining a valid data manifold $M \subset R^{D}$ . Because the pre-trained parameters $\theta_{0}$ are not yet sufficient for the target reward, GRPO must update $\theta$ through exploration while keeping trajectories within the vicinity of M so that rollouts remain valid. As shown in Figure 2, FlowGRPO-style SDE exploration can overestimate the noise variance (red), push $z_{t}$ away from M, and produce temporal jitter. We therefore define the core problem of GRPO for video generation as how to constrain exploration within the vicinity of the data manifold so that each update improves rollouts while keeping reward evaluation reliable.

We propose SAGE-GRPO (Stable Alignment via Exploration), which organizes exploration at both micro and macro levels around the manifold. At the micro level, we refine the discrete SDE and couple it with a gradient norm equalizer as part of micro-scale exploration. Concretely, instead of using an area-based first-order variance approximation, we compute the noise variance by integrating diffusion coefficients over each step and add a logarithmic correction $\log\left(\frac{1-\sigma_{t+\Delta t}}{1-\sigma_{t}}\right)$ , which yields a more accurate variance for ODE-to-SDE exploration. As in Figure 1(a.1), this corresponds to integrating only the effective energy under the curve rather than the extra discretization area, and Figure 1(a.2) shows that the resulting precise SDE uses smaller variance while staying closer to the underlying video manifold. Even with this corrected SDE, the diffusion process still has an inherent signal-to-noise imbalance across timesteps: gradients vanish at high noise $(t\rightarrow1)$ and explode at low noise $(t\rightarrow0)$ , which biases learning toward certain phases. The Gradient Norm Equalizer normalizes optimization pressure across timesteps so that updates remain comparable in magnitude, which makes micro-level exploration more precise and stable.

With precise micro-level exploration, the policy after N steps updates tends to move closer to the data manifold; periodically updating a reference model from this trajectory therefore creates a trust region centered at a more manifold-consistent policy. This reduces long-horizon drift and helps avoid off-manifold local optima, as suggested by the red region in Figure 2. Traditional Fixed KL constraints $D_{KL}(\pi_{\theta}||\pi_{0})$ anchor the policy to the initial model $\pi_{0}$ , but as training progresses the optimal policy $\pi^{*}$ may be far from $\pi_{0}$ , which causes underfitting. Step-wise KL constraints $D_{KL}(\pi_{\theta}||\pi_{k-1})$ limit the magnitude of parameter updates per step (velocity control), ensuring smooth local transitions, but they only constrain the instantaneous update direction $\nabla_{\theta}$ and do not bound the cumulative displacement $\|\theta_{k}-\theta_{0}\|$ from the initial parameters. This allows unbounded drift: even if each step is small, the policy can move slowly but consistently away from the manifold over many steps, eventually leading to degradation or reward hacking. To counteract drift while preserving plasticity, we introduce a Periodical Moving Anchor that updates the reference policy $\pi_{ref}$ every N steps, creating a dynamic trust region that repeatedly recenters exploration near a manifoldconsistent policy. We combine the moving anchor with step-wise constraints into a Dual Trust Region objective that provides position control towards the manifold and velocity control between successive policies, forming a position-velocity controller that enables sustained plasticity. We evaluate SAGE-GRPO on HunyuanVideo1.5 (Wu et al., 2025) using the original VideoAlign evaluator (Liu et al., 2025c) (no reward-model fine-tuning) and observe consistent gains over baselines such as DanceGRPO (Xue et al., 2025), FlowGRPO (Liu et al., 2025b), and CPS (Wang & Yu, 2025) in both overall reward and temporal fidelity. Extensive ablations confirm that both the micro-level design (precise manifold-aware SDE with temporal gradient equalization) and the macro-level Dual Trust Region objective are necessary to reduce the stability–plasticity gap. Our main contributions are as follows: \- We formulate GRPO for video generation as a manifold-constrained exploration problem and show that the ODE-to-SDE conversions used in existing methods can inject excess noise in high-noise steps, which reduces rollout quality and makes reward-guided updates less reliable. \- At the micro-level, we constrain exploration with a Precise Manifold-Aware SDE and a Gradient Norm Equalizer, so that sampling noise stays manifold-consistent and updates are balanced across timesteps. \- At the macro-level, we constrain long-horizon exploration with a Dual Trust Region with moving anchors and stepwise constraints, so that the trust region tracks more manifold-consistent checkpoints and prevents drift.

## 2. Related Work

Reinforcement Learning for Diffusion and Flow Matching Models. Reinforcement learning has been adapted to fine-tune diffusion and flow matching models (Liu et al., 2025b; Xue et al., 2025; Xu et al., 2023; Jiang et al., 2025; Wallace et al., 2024; Xu et al., 2025; Lan et al., 2025; Jin et al., 2025; Lin et al., 2025a;b;c; Zhang et al., 2026) for alignment with human preferences. Early approaches such as DDPO (Black et al., 2023) and DPOK (Fan et al., 2023) treated the denoising process as a Markov Decision Process to enable policy gradient estimation. Inspired by GRPO in language models (Shao et al., 2024; Guo et al., 2025), FlowGRPO (Liu et al., 2025b) and DanceGRPO (Xue et al., 2025) adapted GRPO to visual generation via ODE-to-SDE conversion for stochastic exploration (Li et al., 2025a). However, existing methods rely on first-order noise approximations that can drive exploration off the data manifold and overlook the inherent gradient imbalance across timesteps. Preference Alignment for Video Generation. Aligning video generation models with human preferences is an active research area (Zheng et al., 2024; Long et al., 2025;

Huang et al., 2024; Lu et al., 2025; He et al., 2025). Building on video diffusion models (Wan et al., 2025; Kong et al., 2024; Gao et al., 2025), researchers have developed video reward models (Liu et al., 2025c; Xu et al., 2024; Mi et al., 2025; Zhang et al., 2025) and alignment algorithms (Li et al., 2024; Gambashidze et al., 2024; Yu et al., 2024; Zhou et al., 2025; Jia et al., 2025). DanceGRPO (Xue et al., 2025) extends image-based RL to video, while Self-paced GRPO (Li et al., 2025b) proposes curriculum learning that dynamically adjusts reward weights. However, current alignment frameworks face a stability-plasticity dilemma: strict constraints (e.g., fixed KL anchored to initialization) limit plasticity, while relaxed constraints trigger reward hacking or catastrophic forgetting (Liu et al., 2025a; Li et al., 2025c). Unlike existing approaches that rely on heuristic scheduling or static anchors, our method integrates manifold-aware dynamics with a dual trust region to resolve this tension.

## 3. Methodology

We formulate the problem of video alignment as maximizing the expected reward $J(\theta) = \mathbb{E}_{\mathbf{x}_{0} \sim \pi_{\theta}}[R(\mathbf{x}_{0})]$ within a Group Relative Policy Optimization (GRPO) framework. However, a standard application of GRPO to video diffusion models faces specific challenges in maintaining stable and effective exploration on the video manifold. SAGE-GRPO addresses these challenges by designing a unified exploration strategy that operates from micro-level noise injection to macro-level policy constraints, so that every exploration step remains valid and balanced across the diffusion process.

## 3.1. Preliminaries: Flow Matching and Group Relative Policy Optimization

Flow Matching and Rectified Flow. Flow Matching models generation as transport along a probability path $p_{t}(\mathbf{x})$ via an ordinary differential equation (ODE):

$$
\frac {d \mathbf {x} _ {t}}{d t} = \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t),\tag{1}
$$

where $v_{\theta}$ is a neural velocity field. Rectified Flow uses the linear interpolation path:

$$
\mathbf {x} _ {t} = (1 - \sigma_ {t}) \mathbf {x} _ {0} + \sigma_ {t} \mathbf {z} _ {1},\tag{2}
$$

which implies the velocity field:

$$
\mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) = \frac {d \mathbf {x} _ {t}}{d t} = - \frac {d \sigma_ {t}}{d t} (\mathbf {x} _ {0} - \mathbf {z} _ {1}) = \frac {1}{1 - \sigma_ {t}} (\mathbf {x} _ {t} - \mathbf {x} _ {0}).\tag{3}
$$

Group Relative Policy Optimization (GRPO). Given a prompt c, GRPO samples a group of G rollouts and optimizes the diffusion policy $\pi_{\theta}$ using a group-normalized advantage:

$$
\mathcal {L} _ {G R P O} (\theta) = - \frac {1}{G} \sum_ {i = 1} ^ {G} A _ {i} \cdot \sum_ {t = 1} ^ {T} \log \pi_ {\theta} (\mathbf {x} _ {t - 1} ^ {(i)} | \mathbf {x} _ {t} ^ {(i)}, \mathbf {c}),\tag{4}
$$

![](images/5.jpg)  
(a) DanceGRPO

![](images/6.jpg)  
(b) FlowGRPO

![](images/7.jpg)  
(c) CPS

![](images/8.jpg)  
(d) Ours  
Figure 3. Temporal gradient balancing ablation across SDE formulations. Overall VideoAlign reward curves comparing runs with and without the Gradient Norm Equalizer. Without balancing, low-noise timesteps dominate optimization, leading to unstable or plateaued rewards. With balancing, reward curves become smoother with consistent improvement, and gradient scale variation is reduced from more than one order of magnitude to within a small constant factor.

![](images/9.jpg)  
Figure 4. Empirical gradient norm imbalance across noise levels. Observed norms (blue) decrease rapidly as $\sigma$ increases and match the predicted relationship (red) $\|\nabla\log\pi\| \propto 1/\Sigma_{t}^{1/2}$ , leading to vanishing gradients at high noise ( $\sigma \rightarrow 1$ ) and exploding gradients at low noise ( $\sigma \rightarrow 0$ ).

where T is the number of diffusion steps. We defer the reward composition, advantage normalization, and the stochastic rollout formulation to Appendix A and only keep the key equations in the corresponding modules.

## 3.2. SAGE-GRPO Framework

## 3.2.1. MICRO-LEVEL EXPLORATION: PRECISE SDE AND GRADIENT EQUALIZATION

To enable stochastic exploration for GRPO, we perturb Rectified Flow with a marginal-preserving SDE whose noise stays aligned with the video manifold $M \subset R^{D}$ (Figure 2). The key challenge is computing the correct noise standard deviation $\Sigma_{t}^{1/2}$ during discrete SDE discretization. For a marginal-preserving SDE with diffusion coefficient $\varepsilon_{t} = \eta \sqrt{\sigma_{t}/(1 - \sigma_{t})}$ , we integrate the variance over the interval $[\sigma_{t+1}, \sigma_{t}]$ :

$$
\Sigma_ {t} = \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \varepsilon_ {s} ^ {2} \mathrm{d} s = \eta^ {2} \left[ - (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right) \right]\tag{5}
$$

where $\eta$ is the exploration scaling factor. The logarithmic term accounts for the geometric contraction of the signal coefficient $(1 - \sigma_{t})$ , which linear approximations fail to capture. Taking the square root yields the noise standard deviation:

$$
\Sigma_ {t} ^ {1 / 2} = \eta \sqrt {- (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right)}.\tag{6}
$$

Applying Euler-Maruyama discretization with timestep $\Delta t = \sigma_{t} - \sigma_{t+1}$ :

$$
\boxed {\mathbf {x} _ {t + \Delta t} = \mathbf {x} _ {t} + \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) \Delta t + \frac {\Sigma_ {t}}{2} \mathbf {s} _ {\theta} (\mathbf {x} _ {t}) + \Sigma_ {t} ^ {1 / 2} \boldsymbol {\epsilon},}\tag{7}
$$

where $\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ injects stochasticity, $\mathbf{s}_{\theta}(\mathbf{x}_t)\approx -(\mathbf{x}_t - \hat{\mathbf{x}}_0) / \sigma_t^2$ is the score function estimate. Since $\Sigma_{t}$ the integrated variance is over $[\sigma_{t + 1},\sigma_t]$ , the stochastic term is used $\Sigma_t^{1 / 2}$ directly without an additional $\sqrt{\Delta t}$ factor. The Itô correction term $\frac{\Sigma_t}{2}\mathbf{s}_\theta (\mathbf{x}_t)$ ensures consistency with Rectified Flow marginals; a detailed derivation is provided in Appendix A.1. As shown in Figure 2, our method creates a smaller, manifold-aligned exploration region (blue ellipsoid) that stays tangent to the flow trajectory, whereas conventional methods create larger, off-manifold exploration regions (red sphere) that cause state drift. This geometric insight ensures that every exploration step remains within the legal video space, preventing temporal artifacts. Even with correct noise injection, the diffusion process has an inherent signal-to-noise imbalance across timesteps: gradient norms vary by orders of magnitude (Figure 4), following a variance-gradient inverse relationship. For a Gaussian transition $\pi (\mathbf{x}_{t - 1}|\mathbf{x}_t) = \mathcal{N}(\pmb{\mu}_{\theta},\Sigma_t\mathbf{I})$ :

$$
\| \nabla_ {\pmb {\mu}} \log \pi \| \propto \frac {1}{\Sigma_ {t} ^ {1 / 2}},\tag{8}
$$

causing gradients to vanish at high noise $(t \rightarrow 1)$ and explode at low noise $(t \rightarrow 0)$ , biasing learning toward certain phases. To counteract this imbalance, we estimate a per-timestep gradient scale $N_{t}$ from the SDE parameters (Appendix A.5) and apply a robust normalization:

$$
\boxed {S _ {t} = \frac {\operatorname{Median} (\{\mathcal {N} _ {\tau} \} _ {\tau = 1} ^ {T})}{\mathcal {N} _ {t} + \epsilon},}\tag{9}
$$

![](images/10.jpg)  
Figure 5. The SAGE-GRPO Framework. Our method resolves the stability-plasticity dilemma with three coupled components: (Left) a manifold-aware SDE that keeps exploration noise tangent to the video manifold, (Middle) a Temporal Gradient Equalizer that balances optimization across timesteps, and (Right) a Dual Trust Region that combines moving anchors and step-wise KL constraints for long-term stable alignment.

where $\epsilon$ is a small constant. This equalization normalizes optimization pressure across timesteps so that structural and textural updates contribute equally; empirical validation is provided in Figure 3 and Appendix A.5. GRPO With Composite Reward and Group-Normalized Advantage. We score each rollout $x_{0}$ by a composite reward $R(\mathbf{x}_{0})$ and compute the group-normalized advantage $A_{i}$ :

$$
A _ {i} = \frac {r _ {i} - \mu_ {R}}{\sigma_ {R} + \epsilon},\tag{10}
$$

where $r_i = R(\mathbf{x}_0^{(i)})$ , $\mu_R = \frac{1}{G} \sum_{j=1}^{G} r_j$ , and $\sigma_R^2 = \frac{1}{G} \sum_{j=1}^{G} (r_j - \mu_R)^2$ . Full definitions and implementation-aligned details are in Appendix A.4.

## 3.2.2. MACRO-LEVEL EXPLORATION: DUAL TRUST REGION OPTIMIZATION

With micro-level exploration stabilized, we aim to prevent the policy model from drifting away from the data manifold and getting stuck in off-manifold local optima (Figure 2). We frame KL divergence as a dynamic anchoring mechanism that constrains exploration towards the data manifold. KL Divergence as Dynamic Anchor. For a Gaussian policy $\pi(\mathbf{x}_{t-1}|\mathbf{x}_{t})=\mathcal{N}(\boldsymbol{\mu}_{\theta},\Sigma_{t}\mathbf{I})$ , the KL divergence between the current policy $\pi_{\theta}$ and a reference policy $\pi_{ref}$ is:

$$
D _ {K L} (\pi_ {\theta} | | \pi_ {r e f}) = \mathbb {E} _ {\mathbf {x} _ {t} \sim \pi_ {\theta}} \left[ \frac {(\boldsymbol {\mu} _ {\theta} - \boldsymbol {\mu} _ {r e f}) ^ {2}}{2 \Sigma_ {t} ^ {2}} \right] \approx \frac {(\boldsymbol {\mu} _ {\theta} - \boldsymbol {\mu} _ {r e f}) ^ {2}}{2 \Sigma_ {t} ^ {2}}\tag{11}
$$

where $\mu_{\theta}$ and $\mu_{ref}$ are the mean predictions of the current and reference policies, respectively. KL divergence acts as a distance metric in policy space, anchoring the current policy to the reference. The choice of reference determines the constraint nature: a fixed reference creates a hard constraint, while a moving reference enables adaptive exploration. Fixed KL: Hard Constraint Limiting Optimality. Traditional approaches use a fixed reference policy $\pi_{ref} = \pi_{0}$ from the pretrained video generation model. The constraint $D_{KL}(\pi_{\theta}||\pi_{0})$ forces the policy to remain close to the initial distribution. However, as training progresses, the optimal policy $\pi^{*}$ may be far from $\pi_{0}$ , and forcing $D_{KL}(\pi_{\theta}||\pi_{0})$ to be small prevents reaching $\pi^{*}$ , leading to underfitting, which is too restrictive for long-term optimization where the policy needs to explore regions far from initialization. Step-wise KL: Velocity Constraint. Step-wise KL uses the previous step's policy as reference: $\pi_{ref} = \pi_{k-1}$ , where k denotes the optimization step. This constraint $D_{KL}(\pi_{\theta}||\pi_{k-1})$ acts as a velocity limit, restricting the magnitude of parameter updates per step:

$$
\| \nabla_ {\theta} D _ {K L} (\pi_ {\theta} | | \pi_ {k - 1}) \| \propto \| \boldsymbol {\mu} _ {\theta} - \boldsymbol {\mu} _ {k - 1} \| / \Sigma_ {t},\tag{12}
$$

ensuring smooth local transitions. However, velocity control alone only limits the magnitude of $\nabla_{\theta}$ (the update direction) but does not bound the cumulative displacement $\|\theta_{k}-\theta_{0}\|$ from the initial parameters. This allows unbounded drift: the policy move slowly but consistently away from the manifold, eventually leading to degradation or reward hacking. 'Periodical Moving KL: Position Control via Dynamic Trust Region. To counteract drift while maintaining plasticity, we introduce Periodical Moving KL that uses a periodically updated reference policy $\pi_{ref} = \pi_{k-N}$ , where

![](images/11.jpg)  

Prompt: The scene opens on a medium, low-angle shot of a teenage boy on an empty, red-surfaced running track during sunset...

![](images/12.jpg)  

Prompt: ...Issac Newton...sitting at the base of a large, gnarled apple tree...a ripe red apple...lands with a distinct 'thump' on the top of Newton's head...

![](images/13.jpg)  

Prompt: The scene opens with a stunning wide shot...Five children, a diverse group of boys and girls...are running exuberantly across a vast field.

Figure 6. Qualitative comparison against baselines. Three prompts illustrate our core gains: (Top) Reduced temporal jitter while preserving accurate visual contents; (Middle) Enhanced alignment and photorealism under occlusion and lighting changes; (Bottom) Stronger semantic alignment with consistent prompt matching across frames.

N is the update interval. For every N optimization step, we update the reference model: $\pi_{ref} \leftarrow \pi_{\theta}$ , creating a resetting anchor mechanism. This allows the model to perform local exploration within N steps, then establish the new position as a safe region:

$$
D _ {K L} (\pi_ {\theta} | | \pi_ {r e f \_ N}) = \frac {(\pmb {\mu} _ {\theta} - \pmb {\mu} _ {r e f \_ N}) ^ {2}}{2 \Sigma_ {t} ^ {2}},\tag{13}
$$

where $\mu_{ref\_N}$ is the mean prediction from the reference model updated N steps ago. This creates a dynamic trust region that periodically resets the safe zone, similar to a multi-stage relaxed version of TRPO (Schulman et al., 2015), enabling the model to climb the reward landscape in stages (plasticity) while tethered to a valid distribution (stability). Dual KL: Position-Velocity Controller. We combine these two mechanisms into a dual KL objective that provides both position and velocity control:

$$
\mathcal {L} _ {K L} = \beta_ {p o s} \cdot D _ {K L} (\pi_ {\theta} | | \pi_ {r e f \_ N}) + \beta_ {v e l} \cdot D _ {K L} (\pi_ {\theta} | | \pi_ {k - 1}),\tag{14}
$$

where $\beta_{pos}$ and $\beta_{vel}$ are weighting coefficients. The position term $D_{KL}(\pi_{\theta}||\pi_{ref\_N})$ provides the primary directional anchor, preventing long-term drift by constraining the policy to remain within a reasonable distance from a recent valid distribution. The velocity term $D_{KL}(\pi_{\theta}||\pi_{k-1})$ acts as a damping factor, smoothing instantaneous updates and preventing abrupt policy changes. In practice, we compute the step-wise KL using log-probability differences from the rollout phase:

$$
D _ {K L} (\pi_ {\theta} | | \pi_ {k - 1}) \approx \mathbb {E} [ \log \pi_ {k - 1} (\mathbf {x} _ {t - 1} | \mathbf {x} _ {t}) - \log \pi_ {\theta} (\mathbf {x} _ {t - 1} | \mathbf {x} _ {t}) ],\tag{15}
$$

where the expectation is taken over samples generated with the previous policy $\pi_{k-1}$ . The full SAGE-GRPO objective that combines the GRPO policy loss, temporal equalization, and Dual KL regularization is provided in Appendix A.6.

## 4. Experiments

## 4.1. Experimental Setup

Implementation Details. We conduct all experiments on HunyuanVideo 1.5 (Kong et al., 2024) with per-GPU batch size 2 and 4 gradient accumulation steps (effective batch size 8). Each video contains 81 frames, and we apply GRPO updates every 20 sampling steps along the diffusion trajectory. Following (Liu et al., 2025b), we use VideoAlign (Liu et al., 2025c) as the reward oracle, evaluating Visual Quality (VQ), Motion Quality (MQ), and Text Alignment (TA), with overall reward $R = w_{vq}S_{vq} + w_{mq}S_{mq} + w_{ta}S_{ta}$ . We compare SAGE-GRPO against DanceGRPO (Xue et al., 2025), FlowGRPO (Liu et al., 2025b), and CPS (Wang & Yu, 2025). The KL regularization weight is scheduled in $\lambda_{KL} \in [10^{-7}, 10^{-5}]$ according to Appendix A.6.

Table 2. Main Comparison on Video Generation Benchmarks. Comparison of SAGE-GRPO with baselines under two reward settings. The first row reports the original HunyuanVideo 1.5 performance. For each method, we report results without KL regularization (w/o KL) and with their Fixed KL constraints (w/ Fixed KL). For SAGE-GRPO, we demonstrate the w/ Dual Moving KL mechanism. Bold, underline, and gray indicate the best, second best, and third best results, computed across both settings (A+B).

<table><tr><td rowspan="2">Method</td><td rowspan="2">Configuration</td><td colspan="4">VideoAlign Metrics</td><td colspan="2">Visual Metrics</td></tr><tr><td>Overall</td><td>VQ</td><td>MQ</td><td>TA</td><td>CLIPScore</td><td>PickScore</td></tr><tr><td>HunyuanVideo 1.5 (Original)</td><td>-</td><td>0.0654</td><td>-0.7539</td><td>-0.5870</td><td>1.4063</td><td>0.5409</td><td>0.7397</td></tr><tr><td colspan="8">Setting A: Averaged Rewards ( $w_{vq} = 1.0, w_{mq} = 1.0, w_{ta} = 1.0$ )</td></tr><tr><td rowspan="2">DanceGRPO</td><td>w/o KL</td><td>0.2768</td><td>-0.7589</td><td>-0.3852</td><td>1.4209</td><td>0.5386</td><td>0.7378</td></tr><tr><td>w/ Fixed KL</td><td>0.0979</td><td>-0.8077</td><td>-0.5091</td><td>1.4147</td><td>0.5403</td><td>0.7355</td></tr><tr><td rowspan="2">FlowGRPO</td><td>w/o KL</td><td>0.2733</td><td>-0.7151</td><td>-0.5286</td><td>1.5170</td><td>0.5443</td><td>0.7394</td></tr><tr><td>w/ Fixed KL</td><td>0.1880</td><td>-0.6771</td><td>-0.5912</td><td>1.4563</td><td>0.5431</td><td>0.7407</td></tr><tr><td rowspan="2">CPS</td><td>w/o KL</td><td>0.6343</td><td>-0.4855</td><td>-0.4021</td><td>1.5219</td><td>0.5479</td><td>0.7412</td></tr><tr><td>w/ Fixed KL</td><td>0.0928</td><td>-0.7156</td><td>-0.5825</td><td>1.3908</td><td>0.5479</td><td>0.7369</td></tr><tr><td rowspan="3">SAGE-GRPO</td><td>w/o KL</td><td>0.4859</td><td>-0.6104</td><td>-0.4141</td><td>1.5104</td><td>0.5423</td><td>0.7360</td></tr><tr><td>w/ Fixed KL</td><td>0.2244</td><td>-0.7438</td><td>-0.5320</td><td>1.5001</td><td>0.5446</td><td>0.7382</td></tr><tr><td>w/ Dual Mov KL</td><td>0.2173</td><td>-0.7881</td><td>-0.4249</td><td>1.4303</td><td>0.5430</td><td>0.7452</td></tr><tr><td colspan="8">Setting B: Alignment-Focused ( $w_{vq} = 0.5, w_{mq} = 0.5, w_{ta} = 1.0$ )</td></tr><tr><td rowspan="2">DanceGRPO</td><td>w/o KL</td><td>-0.2172</td><td>-0.8854</td><td>-0.6218</td><td>1.2901</td><td>0.5439</td><td>0.7352</td></tr><tr><td>w/ Fixed KL</td><td>0.1290</td><td>-0.7739</td><td>-0.5083</td><td>1.4112</td><td>0.5452</td><td>0.7276</td></tr><tr><td rowspan="2">FlowGRPO</td><td>w/o KL</td><td>0.4773</td><td>-0.5671</td><td>-0.4731</td><td>1.5175</td><td>0.5403</td><td>0.7349</td></tr><tr><td>w/ Fixed KL</td><td>0.2103</td><td>-0.6654</td><td>-0.5506</td><td>1.4263</td><td>0.5427</td><td>0.7408</td></tr><tr><td rowspan="2">CPS</td><td>w/o KL</td><td>0.3694</td><td>-0.6650</td><td>-0.5325</td><td>1.5669</td><td>0.5479</td><td>0.7311</td></tr><tr><td>w/ Fixed KL</td><td>0.3705</td><td>-0.6121</td><td>-0.4787</td><td>1.4613</td><td>0.5458</td><td>0.7364</td></tr><tr><td rowspan="3">SAGE-GRPO</td><td>w/o KL</td><td>-0.1222</td><td>-0.8720</td><td>-0.6046</td><td>1.3544</td><td>0.5404</td><td>0.7357</td></tr><tr><td>w/ Fixed KL</td><td>0.2857</td><td>-0.7062</td><td>-0.4425</td><td>1.4344</td><td>0.5414</td><td>0.7377</td></tr><tr><td>w/ Dual Mov KL</td><td>0.8066</td><td>-0.4765</td><td>-0.2384</td><td>1.5216</td><td>0.5484</td><td>0.7420</td></tr></table>

## 4.2. Main Results

We consider two reward configurations (Table 2): averaged ( $w_{vq} = 1.0$ , $w_{mq} = 1.0$ , $w_{ta} = 1.0$ ) and alignment-focused ( $w_{vq} = 0.5$ , $w_{mq} = 0.5w_{ta} = 1.0$ ). All rewards use the original VideoAlign model as a frozen evaluator (no reward-model fine-tuning), which ensures consistent evaluation across methods. Since current video GRPO baselines are implemented with substantial differences in engineering optimizations, directly reusing them would confound algorithmic effects with infrastructure choices. To obtain a fair comparison, we implement a unified training framework on HunyuanVideo1.5 with shared infrastructure across all methods and vary only the GRPO algorithm itself. Under the averaged-reward setting that matches Longcat-Video (Team et al., 2025), adding KL regularization typically improves visual performance but yields worse reward behavior, which we attribute to reward hacking in the reward model as discussed in previous work (Li et al., 2025b). We compare previous methods and SAGE-GRPO under both averaged and alignment-focused rewards, and evaluate variants with and without KL regularization, as summarized in Table 2. We further study how placing more weight on semantic alignment can reduce reward hacking artifacts. In the alignment-focused setting (Setting B), SAGE-GRPO with Dual Moving KL achieves the best Overall, VQ, MQ, and CLIPScore while remaining close to the best TA, and overall Table 2 suggests that emphasizing alignment provides a more reliable optimization target and yields more stable gains in both reward and visual metrics.

## 4.3. Qualitative Analysis

We provide qualitative examples that complement the quantitative trends. Figure 6 highlights the improvement in coherence, photorealism, and semantic alignment over baselines, especially for prompts that require precise object interactions and long-range motion. Additional visual comparisons demonstrating superior alignment with emotional descriptions in text prompts are presented in Appendix Figure 10.

## 4.4. User Study

To corroborate our automatic metrics, we conducted a user preference study with 29 evaluators on 32 prompts, comparing SAGE-GRPO with baselines (all at iter 100, sampling step 40, Setting B) across Visual Quality, Motion Quality, and Semantic Alignment. Table 3 reports the pairwise win rates of SAGE-GRPO against each baseline.

![](images/14.jpg)  
(a) VQ reward

![](images/15.jpg)  
(b) MQ reward

![](images/16.jpg)  
(c) TA reward  
Figure 7. KL weight ablation on VideoAlign rewards. Comparison of three KL weight schedules: fixed $10^{-5}$ (green), two-stage $10^{-7} \rightarrow 10^{-5}$ (red), and two-stage $10^{-7} \rightarrow 10^{-6}$ (yellow). The two-stage schedule $10^{-7} \rightarrow 10^{-5}$ achieves the strongest and most consistent gains across VQ, MQ, and TA, supporting gradually increasing $\lambda_{KL}$ to tighten the trust region (Appendix A.6).

Table 3. User Preference Study. Win rates of SAGE-GRPO against baselines. Results indicate a strong human preference for our method, especially in Motion Quality, confirming that automatic metrics align with perceptual quality.

<table><tr><td>SAGE-GRPO vs.</td><td>Visual Quality</td><td>Motion Quality</td><td>Semantic Alignment</td></tr><tr><td>DanceGRPO</td><td>85.9%</td><td>75.8%</td><td>79.2%</td></tr><tr><td>FlowGRPO</td><td>83.8%</td><td>79.2%</td><td>71.9%</td></tr><tr><td>CPS</td><td>80.2%</td><td>70.8%</td><td>67.9%</td></tr></table>

(a) Mean reward

## 4.5.1. IMPACT OF TEMPORAL GRADIENT EQUALIZER

## 4.5. Ablation Studies

## 4.5.2. KL STRATEGY ABLATION

To evaluate the effectiveness of the Temporal Gradient Equalizer in Section 3.2.1, we compare training dynamics with and without per-timestep balancing across three SDE formulations and CPS. Figure 3 shows the overall VideoAlign reward curves for baselines and our method. We next study the effect of different KL strategies introduced in Section 3.2.2. Figure 8 reports both the mean reward and standard deviation for four KL strategies, with qualitative comparisons in Appendix Figures 11 and 12. Figure 8a shows that Dual Moving KL consistently outperforms other variants in both convergence speed and final reward while avoiding the collapse observed in aggressive step-wise updates. Figure 8b shows that Moving KL explores quickly initially but exploration falls off; Dual Moving KL maintains higher exploration stably, validating the position-velocity controller interpretation in Equation (14).

## 4.5.3. KL WEIGHT SENSITIVITY

We compare three KL weight schedules: fixed $10^{-5}$ , two-stage $10^{-7} \rightarrow 10^{-5}$ , and milder $10^{-7} \rightarrow 10^{-6}$ . Figure 7 shows that the two-stage schedule yields higher rewards and smoother trajectories across VQ, MQ, and TA, consistent with gradually increasing $\lambda_{KL}$ to tighten the trust region. Implementation details are in Appendix A.6.

Figure 8. KL strategy ablation. (a) Dual Moving KL achieves the highest and most stable reward, supporting the position-velocity control interpretation (Equation (14)). (b) Moving KL attains high exploration in early training steps but the exploration level drops in later stages. Dual Moving KL maintains a higher and more stable exploration level throughout training.  
![](images/17.jpg)

(b) Std (exploration)  
![](images/18.jpg)

## 5. Conclusion

We presented SAGE-GRPO, a manifold-aware GRPO framework for stable reinforcement learning for video generation. The core challenge is to design exploration strategies that respect the manifold structure, where each exploration step stays within the vicinity of the manifold rather than drifting into high-noise regions. At the micro-level, we derive a Precise Manifold-Aware SDE that keeps exploration noise closer to the flow trajectory, and introduce a Gradient Norm Equalizer that normalizes optimization pressure across timesteps. At the macro-level, we propose a Dual Trust Region mechanism combining position and velocity control to reduce off-manifold local optima while enabling sustained plasticity. Experiments on Hunyuan-Video1.5 with VideoAlign reward show consistent improvements over strong baselines and validate the contribution of each component through ablations.

## Impact Statement

This paper presents a method for more stable reinforcement learning alignment of text-to-video generation models. By improving temporal consistency and text alignment under a fixed reward model, our work may strengthen creative tools, scientific communication, and educational content that rely on controllable video synthesis. At the same time, stronger video generation systems can exacerbate existing concerns about misinformation, deepfakes, biased or harmful content, and the computational cost of large-scale training and sampling. Our experiments are conducted in a research setting on an existing model and evaluator, and our user study involves 29 voluntary evaluators rating 32 prompts comparing SAGE-GRPO against baselines in terms of visual quality, motion quality, and semantic alignment; there is no collection of personal data, but any future deployment should include safeguards such as content moderation, dataset auditing, and human oversight to reduce these risks.

## References

Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023. Black, K., Janner, M., Du, Y., Kostrikov, I., and Levine, S. Training diffusion models with reinforcement learning. arXiv preprint arXiv:2305.13301, 2023. Fan, Y., Watkins, O., Du, Y., Liu, H., Ryu, M., Boutilier, C., Abbeel, P., Ghavamzadeh, M., Lee, K., and Lee, K. Dpok: Reinforcement learning for fine-tuning text-to-image diffusion models. Advances in Neural Information Processing Systems, 36:79858–79885, 2023. Gambashidze, A., Kulikov, A., Sosnin, Y., and Makarov, I. Aligning diffusion models with noise-conditioned perception. arXiv preprint arXiv:2406.17636, 2024. Gao, Y., Guo, H., Hoang, T., Huang, W., Jiang, L., Kong, F., Li, H., Li, J., Li, L., Li, X., et al. Seedance 1.0: Exploring the boundaries of video generation models. arXiv preprint arXiv:2506.09113, 2025. Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025. He, D., Feng, G., Ge, X., Niu, Y., Zhang, Y., Ma, B., Song, G., Liu, Y., and Li, H. Neighbor grupo: Contrastive ode policy optimization aligns flow models. arXiv preprint arXiv:2511.16955, 2025. Ho, J., Jain, A., and Abbeel, P. Denoising diffusion probabilistic models. Advances in neural information processing systems, 33:6840–6851, 2020. Huang, T., Jiang, G., Ze, Y., and Xu, H. Diffusion reward: Learning rewards via conditional video diffusion. In European Conference on Computer Vision, pp. 478–495. Springer, 2024. Jia, Z., Nan, Y., Zhao, H., and Liu, G. Reward fine-tuning two-step diffusion models via learning differentiable latent-space surrogate reward. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 12912–12922, 2025. Jiang, D., Liu, D., Wang, Z., Wu, Q., Li, L., Li, H., Jin, X., Liu, D., Li, Z., Zhang, B., et al. Distribution matching distillation meets reinforcement learning. arXiv preprint arXiv:2511.13649, 2025. Jin, D., Xu, R., Zeng, J., Lan, R., Bai, Y., Sun, L., and Chu, X. Semantic context matters: Improving conditioning for autoregressive models. arXiv preprint arXiv:2511.14063, 2025. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B., Zhang, J., et al. Hunyuan-video: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603, 2024. Lan, R., Bai, Y., Duan, X., Li, M., Jin, D., Xu, R., Sun, L., and Chu, X. Flux-text: A simple and advanced diffusion transformer baseline for scene text editing. arXiv preprint arXiv:2505.03329, 2025. Li, J., Feng, W., Chen, W., and Wang, W. Y. Reward guided latent consistency distillation. arXiv preprint arXiv:2403.11027, 2024. Li, J., Cui, Y., Huang, T., Ma, Y., Fan, C., Yang, M., and Zhong, Z. Mixgrpo: Unlocking flow-based grupo efficiency with mixed ode-sde. arXiv preprint arXiv:2507.21802, 2025a. Li, R., Liang, Y., Ni, Z., Huang, H., Zhang, C., and Li, X. Growing with the generator: Self-paced grupo for video generation. arXiv preprint arXiv:2511.19356, 2025b. Li, Y., Wang, Y., Zhu, Y., Zhao, Z., Lu, M., She, Q., and Zhang, S. Branchgrpo: Stable and efficient grpo with structured branching in diffusion models. arXiv preprint arXiv:2509.06040, 2025c. Lin, Y., Lin, Z., Chen, H., Pan, P., Li, C., Chen, S., Wen, K., Jin, Y., Li, W., and Ding, X. Jarvisir: Elevating autonomous driving perception with intelligent image restoration. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 22369–22380, 2025a. Lin, Y., Lin, Z., Lin, K., Bai, J., Pan, P., Li, C., Chen, H., Wang, Z., Ding, X., Li, W., et al. Jarvisart: Liberating human artistic creativity via an intelligent photo retouching agent. arXiv preprint arXiv:2506.17612, 2025b. Lin, Y., Wang, L., Lin, K., Lin, Z., Gong, K., Li, W., Lin, B., Li, Z., Zhang, S., Peng, Y., et al. Jarvisevo: Towards a self-evolving photo editing agent with synergistic editor-evaluator optimization. arXiv preprint arXiv:2511.23002, 2025c. Lipman, Y., Chen, R. T., Ben-Hamu, H., Nickel, M., and Le, M. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022. Liu, H., Huang, H., Wang, J., Liu, C., Li, X., and Ji, X. Diversegrpo: Mitigating mode collapse in image generation via diversity-aware grupo. arXiv preprint arXiv:2512.21514, 2025a. Liu, J., Liu, G., Liang, J., Li, Y., Liu, J., Wang, X., Wan, P., Zhang, D., and Ouyang, W. Flow-grpo: Training flow matching models via online rl. arXiv preprint arXiv:2505.05470, 2025b. Liu, J., Liu, G., Liang, J., Yuan, Z., Liu, X., Zheng, M., Wu, X., Wang, Q., Xia, M., Wang, X., et al. Improving video generation with human feedback. arXiv preprint arXiv:2501.13918, 2025c. Liu, X., Gong, C., and Liu, Q. Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003, 2022. Long, Z., Zheng, M., Feng, K., Zhang, X., Liu, H., Yang, H., Zhang, L., Chen, Q., and Ma, Y. Follow-your-shape: Shape-aware image editing via trajectory-guided region control. arXiv preprint arXiv:2508.08134, 2025. Lu, Y., Zeng, Y., Li, H., Ouyang, H., Wang, Q., Cheng, K. L., Zhu, J., Cao, H., Zhang, Z., Zhu, X., et al. Reward forcing: Efficient streaming video generation with rewarded distribution matching distillation. arXiv preprint arXiv:2512.04678, 2025. Ma, Y., Feng, K., Hu, Z., Wang, X., Wang, Y., Zheng, M., Wang, B., Wang, Q., He, X., Wang, H., et al. Controllable video generation: A survey. arXiv preprint arXiv:2507.16869, 2025. Mi, X., Yu, W., Lian, J., Jie, S., Zhong, R., Liu, Z., Zhang, G., Zhou, Z., Xu, Z., Zhou, Y., et al. Video generation models are good latent reward models. arXiv preprint arXiv:2511.21541, 2025. Nair, A., Gupta, A., Dalal, M., and Levine, S. Awac: Accelerating online reinforcement learning with offline datasets. arXiv preprint arXiv:2006.09359, 2020. Schulman, J., Levine, S., Abbeel, P., Jordan, M., and Moritz, P. Trust region policy optimization. In International conference on machine learning, pp. 1889–1897. PMLR, 2015. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024. Shen, X., Li, Z., Yang, Z., Zhang, S., Zhang, Y., Li, D., Wang, C., Lu, Q., and Tang, Y. Directly aligning the full diffusion trajectory with fine-grained human preference. arXiv preprint arXiv:2509.06942, 2025. Song, J., Meng, C., and Ermon, S. Denoising diffusion implicit models. International Conference on Learning Representations, 2020a. Song, Y., Sohl-Dickstein, J. N., Kingma, D. P., Kumar, A., Ermon, S., and Poole, B. Score-based generative modeling through stochastic differential equations. International Conference On Learning Representations, 2020b. Team, M. L., Cai, X., Huang, Q., Kang, Z., Li, H., Liang, S., Ma, L., Ren, S., Wei, X., Xie, R., et al. Longcat-video technical report. arXiv preprint arXiv:2510.22200, 2025. Wallace, B., Dang, M., Rafailov, R., Zhou, L., Lou, A., Purushwalkam, S., Ermon, S., Xiong, C., Joty, S., and Naik, N. Diffusion model alignment using direct preference optimization. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 8228–8238, 2024. Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.-W., Chen, D., Yu, F., Zhao, H., Yang, J., et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025. Wang, F. and Yu, Z. Coefficients-preserving sampling for reinforcement learning with flow matching. arXiv preprint arXiv:2509.05952, 2025. Wang, F.-Y., Yang, L., Huang, Z., Wang, M., and Li, H. Rectified diffusion: Straightness is not your need in rectified flow. arXiv preprint arXiv:2410.07303, 2024. Wu, B., Zou, C., Li, C., Huang, D., Yang, F., Tan, H., Peng, J., Wu, J., Xiong, J., Jiang, J., et al. Hunyuanvideo 1.5 technical report. arXiv preprint arXiv:2511.18870, 2025. Xu, J., Liu, X., Wu, Y., Tong, Y., Li, Q., Ding, M., Tang, J., and Dong, Y. Imagereward: learning and evaluating human preferences for text-to-image generation. In Proceedings of the 37th International Conference on Neural Information Processing Systems, pp. 15903–15935, 2023. Xu, J., Huang, Y., Cheng, J., Yang, Y., Xu, J., Wang, Y., Duan, W., Yang, S., Jin, Q., Li, S., et al. Visionreward: Fine-grained multi-dimensional human preference learning for image and video generation. arXiv preprint arXiv:2412.21059, 2024. Xu, R., Jin, D., Bai, Y., Lan, R., Duan, X., Sun, L., and Chu, X. Scalar: Scale-wise controllable visual autoregressive learning. arXiv preprint arXiv:2507.19946, 2025. Xue, Z., Wu, J., Gao, Y., Kong, F., Zhu, L., Chen, M., Liu, Z., Liu, W., Guo, Q., Huang, W., et al. Dancegrpo: Unleashing grupo on visual generation. arXiv preprint arXiv:2505.07818, 2025. Yu, X., Bai, C., He, H., Wang, C., and Li, X. Regularized conditional diffusion model for multi-task preference alignment. Advances in Neural Information Processing Systems, 37:139968–139996, 2024. Zhang, S., Zhang, Z., Dai, C., and Duan, Y. E-grpo: High entropy steps drive effective reinforcement learning for flow models. arXiv preprint arXiv:2601.00423, 2026. Zhang, T., Da, C., Ding, K., Yang, H., Jin, K., Li, Y., Gao, T., Zhang, D., Xiang, S., and Pan, C. Diffusion model as a noise-aware latent reward model for step-level preference optimization. arXiv preprint arXiv:2502.01051, 2025. Zheng, M., Xu, Y., Huang, H., Ma, X., Liu, Y., Shu, W., Pang, Y., Tang, F., Chen, Q., Yang, H., et al. Videogen-of-thought: Step-by-step generating multi-shot video with minimal manual intervention. arXiv preprint arXiv:2412.02259, 2024. Zhou, Y., Ling, P., Bu, J., Wang, Y., Zang, Y., Wang, J., Niu, L., and Zhai, G. Fine-grained grupo for precise preference alignment in flow models. arXiv preprint arXiv:2510.01982, 2025.

## A. Appendix

## A.1. Derivation of Manifold-Aware SDE Variance

Derivation To enable stochastic exploration for GRPO, we need to convert the deterministic Rectified Flow ODE into a stochastic differential equation (SDE) that preserves the marginal probability distribution at each timestep. Recall the general form of a marginal-preserving SDE for flow matching:

$$
\mathrm{d} \mathbf {z} _ {t} = \left(\mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) - \frac {1}{2} \varepsilon_ {t} ^ {2} \mathbf {s} _ {\theta} (\mathbf {x} _ {t})\right) \mathrm{d} t + \varepsilon_ {t} \mathrm{d} \mathbf {w} _ {t},\tag{16}
$$

where $\varepsilon_{t}$ is the diffusion coefficient (a function of t), $w_{t}$ is a Brownian motion, and $\mathbf{s}_{\theta}(\mathbf{x}_{t}) \approx -(\mathbf{x}_{t} - \hat{\mathbf{x}}_{0}) / \sigma_{t}^{2}$ is the score function estimate. The Itô correction term $\frac{1}{2}\varepsilon_{t}^{2}\mathbf{s}_{\theta}(\mathbf{x}_{t})$ ensures that the SDE preserves the same marginal distribution as the deterministic ODE. To discretize this SDE, we assume that $\mathbf{v}_{\theta}(\mathbf{x}_{t}, t)$ and $\mathbf{s}_{\theta}(\mathbf{x}_{t})$ remain approximately constant during the interval $[\sigma_{t+1}, \sigma_{t}]$ , where $\sigma_{t}$ is the noise level at timestep t. The key challenge is to compute the integrated variance $\Sigma_{t}$ for the stochastic term. We define:

$$
\Sigma_ {t} := \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \varepsilon_ {s} ^ {2} \mathrm{d} s.\tag{17}
$$

For Rectified Flow, we choose $\varepsilon_{t} = \eta\sqrt{\frac{\sigma_{t}}{1-\sigma_{t}}}$ to match the geometric structure of the flow trajectory, where $\eta$ is the exploration scaling factor. Substituting this form and integrating:

$$
\Sigma_ {t} = \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \eta^ {2} \frac {\sigma_ {s}}{1 - \sigma_ {s}} \mathrm{d} s\tag{18}
$$

$$
= \eta^ {2} \int_ {\sigma_ {t + 1}} ^ {\sigma_ {t}} \left(\frac {1}{1 - \sigma_ {s}} - 1\right) \mathrm{d} s\tag{19}
$$

$$
= \eta^ {2} \left[ - \log (1 - \sigma_ {s}) - \sigma_ {s} \right] _ {\sigma_ {t + 1}} ^ {\sigma_ {t}}\tag{20}
$$

$$
= \eta^ {2} \left[ - (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right) \right].\tag{21}
$$

Taking the square root, we obtain the noise standard deviation:

$$
\Sigma_ {t} ^ {1 / 2} = \eta \sqrt {- (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right)}.\tag{22}
$$

The logarithmic term $\log ((1 - \sigma_{t + 1}) / (1 - \sigma_t))$ accounts for the geometric contraction of the signal coefficient $(1 - \sigma_t)$ , which linear approximations fail to capture. Applying Euler-Maruyama discretization with timestep $\Delta t = \sigma_{t} - \sigma_{t+1}$ , the discretized SDE becomes:

$$
\mathbf {x} _ {t + \Delta t} = \mathbf {x} _ {t} + \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t) \Delta t + \frac {\Sigma_ {t}}{2} \mathbf {s} _ {\theta} (\mathbf {x} _ {t}) + \Sigma_ {t} ^ {1 / 2} \pmb {\epsilon},\tag{23}
$$

where $\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ is the injected stochasticity. Note that $\Sigma_{t}$ is already the integrated variance over the interval $[\sigma_{t + 1},\sigma_t]$ , so the stochastic term uses $\Sigma_t^{1 / 2}$ directly without an additional $\sqrt{\Delta t}$ factor. Problem Formulation. Let the noise level at timestep t be $\sigma_{t}$ . In a Rectified Flow setting, the trajectory connects pure noise ( $\sigma = 1$ ) to data ( $\sigma = 0$ ). We aim to find the precise variance $\Sigma_{t}$ required for the stochastic step such that the marginal distribution is preserved up to the second order. Let $\Delta \sigma = \sigma_{t} - \sigma_{t + 1} > 0$ . We analyze the terms inside the square root of our proposed Eq. 7. Let $V_{t}$ denote the variance term:

$$
V _ {t} = - (\sigma_ {t} - \sigma_ {t + 1}) + \log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right)\tag{24}
$$

Taylor Expansion Analysis. First, we express the logarithmic term using $\Delta\sigma$ :

$$
\log \left(\frac {1 - \sigma_ {t + 1}}{1 - \sigma_ {t}}\right) = \log \left(\frac {1 - (\sigma_ {t} - \Delta \sigma)}{1 - \sigma_ {t}}\right) = \log \left(1 + \frac {\Delta \sigma}{1 - \sigma_ {t}}\right)\tag{25}
$$

Let $x = \frac{\Delta\sigma}{1 - \sigma_t}$ . Since step sizes are small, $|x| < 1$ . We apply the Taylor expansion $\log(1 + x) \approx x - \frac{x^2}{2} + \mathcal{O}(x^3)$ :

$$
\log \left(1 + \frac {\Delta \sigma}{1 - \sigma_ {t}}\right) \approx \frac {\Delta \sigma}{1 - \sigma_ {t}} - \frac {1}{2} \left(\frac {\Delta \sigma}{1 - \sigma_ {t}}\right) ^ {2}\tag{26}
$$

Substituting this back into $V_{t}$ :

$$
V _ {t} \approx - \Delta \sigma + \left(\frac {\Delta \sigma}{1 - \sigma_ {t}} - \frac {1}{2} \frac {\Delta \sigma^ {2}}{(1 - \sigma_ {t}) ^ {2}}\right)\tag{27}
$$

$$
= \Delta \sigma \left(\frac {1}{1 - \sigma_ {t}} - 1\right) - \frac {1}{2} \frac {\Delta \sigma^ {2}}{(1 - \sigma_ {t}) ^ {2}}\tag{28}
$$

$$
= \Delta \sigma \left(\frac {\sigma_ {t}}{1 - \sigma_ {t}}\right) - \mathcal {O} (\Delta \sigma^ {2})\tag{29}
$$

The leading term $\Delta \sigma \frac{\sigma_t}{1 - \sigma_t}$ represents the ideal variance scaling for a geometric schedule, which linear approximations fail to capture.

## A.2. Standard Deviation Comparison: Ours vs. FlowGRPO

Figure 9 compares the noise standard deviation per step between our precise SDE and FlowGRPO under three parameterization regimes to understand how different noise handling strategies affect exploration behavior.

Regime (a): Both methods using FlowGRPO's $\sigma$ schedule. When both methods use FlowGRPO's default $\sigma$ schedule (where $\sigma_{t}$ is set to $\sigma_{\mathrm{max}}$ at early steps), our precise SDE exhibits near-zero standard deviation at the first step. This occurs because our method computes noise variance via integration: $\Sigma_{t} = \int_{\sigma_{t + 1}}^{\sigma_{t}}\varepsilon_{s}^{2}\mathrm{d}s$ . When both endpoints are equal ( $\sigma_{t} = \sigma_{t + 1} = \sigma_{\mathrm{max}}$ ), the integration interval collapses, and the logarithmic term $\log ((1 - \sigma_{t + 1}) / (1 - \sigma_t))$ evaluates to zero, yielding $\Sigma_{t}\approx 0$ . This demonstrates that our integral-based formulation is sensitive to the $\sigma$ schedule and requires proper boundary handling. Regime (b): Both methods using aggressive clamping at $1 - 3 \times 10^{-3}$ . When both methods apply the same clamping threshold $(1 - \sigma) \geq 3 \times 10^{-3}$ (equivalently, $\sigma \leq 1 - 3 \times 10^{-3}$ ), FlowGRPO exhibits explosive behavior at the first step, with standard deviation reaching values around 3.0. This instability arises because FlowGRPO's noise computation involves a ratio $\sigma / (1 - \sigma)$ ; when $(1 - \sigma)$ is clamped to a small constant while $\sigma$ remains large, the denominator becomes artificially small, causing the ratio to explode. In contrast, our precise SDE maintains stable and controlled standard deviation throughout, starting around 1.0 and decaying smoothly, demonstrating that our manifold-aware formulation inherently handles low-noise regimes more robustly. Regime (c): Each method using its default implementation. Under their respective default configurations, FlowGRPO uses its standard $\sigma$ schedule, while our method applies clamping at $(1 - \sigma) \geq 3 \times 10^{-3}$ . Our method maintains a lower standard deviation than FlowGRPO across most of the diffusion trajectory, particularly in later steps. This demonstrates that our precise SDE effectively reduces injected noise magnitude, leading to more refined exploration along the data manifold. Across all three regimes, our method consistently achieves smaller or more stable standard deviation than FlowGRPO. This supports the main-figure narrative (Figure 1): we remove unnecessary high-frequency noise energy in high-noise regions, enabling more precise exploration that stays closer to the data manifold. This behavior aligns with the micro-level exploration design of our SDE in Section 3.2.1.

## A.3. Theoretical Gradient Norm Analysis

Here we derive the relationship between the gradient norm and the noise schedule. For a Gaussian policy $\pi(\mathbf{x}_{t-1}|\mathbf{x}_{t})=\mathcal{N}(\mu_{\theta},\Sigma_{t}\mathbf{I})$ , the gradient of the log-probability with respect to the drift parameter $\mu_{\theta}$ is:

$$
\nabla_ {\mu} \log \pi = \frac {\mathbf {x} _ {s a m p l e} - \mu_ {\theta}}{\Sigma_ {t}}\tag{30}
$$

![](images/19.jpg)

![](images/20.jpg)  
(a) Both using FlowGRPO's $\sigma$ schedule.

![](images/21.jpg)  
(b) Both clamped at $1 - 3 \times 10^{-3}$ .  
(c) Each using default implementation.

Figure 9. Step-wise std comparison: our precise SDE vs. FlowGRPO. (a) When both use FlowGRPO's $\sigma$ schedule, our integral-based formulation yields near-zero std at the first step due to equal endpoints. (b) When both are clamped at $(1 - \sigma) \geq 3 \times 10^{-3}$ , FlowGRPO explodes at step 1, while ours remains stable. (c) Under default implementations, ours maintains lower std across most steps. This supports that we remove ineffective high-frequency noise and explore more precisely along the manifold (Section 3.2.1).

Since $\mathbf{x}_{sample} \sim \mathcal{N}(\mu_{\theta}, \Sigma_{t})$ , the expected norm is proportional to the standard deviation of the noise:

$$
\mathbb {E} [ | | \nabla_ {\mu} \log \pi | | ] \propto \frac {\sqrt {\Sigma_ {t}}}{\Sigma_ {t}} = \frac {1}{\sqrt {\Sigma_ {t}}}\tag{31}
$$

Given our derived Manifold-Aware variance $\Sigma_{t} \approx \eta^{2}\Delta\sigma\frac{\sigma_{t}}{1-\sigma_{t}}$ , the gradient norm scales as:

$$
\| \nabla \| \propto \sqrt {\frac {1 - \sigma_ {t}}{\sigma_ {t} \Delta \sigma}}\tag{32}
$$

This confirms that as $\sigma_{t} \rightarrow 0$ (low noise), the gradient norm explodes, necessitating our proposed Gradient Equalizer.

## A.4. GRPO Reward and Advantage Details

Here we provide the implementation-aligned definitions of reward composition and the group-normalized advantage used in Equation (4). Following VideoAlign (Liu et al., 2025c), we construct a composite reward for a generated video $x_{0}$ :

$$
R (\mathbf {x} _ {0}) = w _ {v q} S _ {v q} (\mathbf {x} _ {0}) + w _ {m q} S _ {m q} (\mathbf {x} _ {0}) + w _ {t a} S _ {t a} (\mathbf {x} _ {0}),\tag{33}
$$

where $S_{vq}$ , $S_{mq}$ , and $S_{ta}$ score visual quality, motion quality, and text alignment, and $w_{vq}$ , $w_{mq}$ , $w_{ta}$ are fixed scalar weights. Given a prompt c, GRPO samples a group of G rollouts $\{\mathbf{x}_{0}^{(i)}\}_{i=1}^{G}$ and computes rewards $r_{i}=R(\mathbf{x}_{0}^{(i)})$ . We use the group mean and standard deviation as a baseline:

$$
\mu_ {R} = \frac {1}{G} \sum_ {j = 1} ^ {G} r _ {j}, \quad \sigma_ {R} = \sqrt {\frac {1}{G} \sum_ {j = 1} ^ {G} (r _ {j} - \mu_ {R}) ^ {2}},\tag{34}
$$

and define the normalized advantage:

$$
A _ {i} = \frac {r _ {i} - \mu_ {R}}{\sigma_ {R} + \epsilon},\tag{35}
$$

where $\epsilon$ is a small constant for numerical stability.

## A.5. Temporal Gradient Equalizer: Derivation of $\mathcal{N}_t$

We outline how to obtain a per-timestep gradient scale proxy $N_{t}$ that is compatible with the SDE transition used in Section 3.2.1. Consider a Gaussian transition $\pi(\mathbf{x}_{t-1} \mid \mathbf{x}_{t}) = \mathcal{N}(\boldsymbol{\mu}_{\theta}, \Sigma_{t}\mathbf{I})$ parameterized through the network output (e.g., velocity/denoiser prediction) and a noise variance $\Sigma_{t}$ determined by the chosen SDE. The log-probability gradient with respect to the mean parameter satisfies:

$$
\nabla_ {\pmb {\mu}} \log \pi = \frac {\mathbf {x} _ {s a m p l e} - \pmb {\mu} _ {\theta}}{\Sigma_ {t}}.\tag{36}
$$

![](images/22.jpg)

Prompt: ...a teenage boy sitting alone in a brightly lit coffee shop,...After savoring the taste, he gently lowers the mug back onto its saucer without a sound. He turns his head slightly, ...with a calm, contemplative expression.  
![](images/23.jpg)  

Prompt: ...An older, white-haired chef in a professional kitchen. His face, etched with lines of fatigue, is illuminated by a single source of side lighting, casting deep shadows that accentuate his somber mood....  
Figure 10. Qualitative comparison highlighting emotional alignment. Two prompts illustrate SAGE-GRPO's ability to better align with emotional descriptions: (Top) A teenage boy in a coffee shop, where SAGE-GRPO captures the "calm, contemplative expression" and gentle motion of lowering the mug, while baselines show neutral expressions and abrupt movements. (Bottom) An older chef in a kitchen, where SAGE-GRPO consistently renders the "lines of fatigue" and "somber mood" through deep side-lighting shadows, while baselines fail to convey the intended emotional depth. Our manifold-aware exploration enables precise alignment with subtle emotional and action cues. Since $\mathbf{x}_{sample} - \boldsymbol{\mu}_{\theta}\sim \mathcal{N}(\mathbf{0},\Sigma_t\mathbf{I})$ , its magnitude is $\mathcal{O}(\Sigma_t^{1 / 2})$ in expectation, yielding the inverse relationship:

$$
\mathbb {E} \big [ \| \nabla_ {\pmb {\mu}} \log \pi \| \big ] \propto \frac {1}{\Sigma_ {t} ^ {1 / 2}}.\tag{37}
$$

In practice, the network does not directly parameterize $\mu_{\theta}$ ; instead, $\mu_{\theta}$ is obtained by composing the network prediction with the SDE/solver update rule, introducing an additional sensitivity factor. Let $\lambda_{t}$ denote the scalar sensitivity from the solver mapping (details depend on the SDE type and discretization). We use the proxy:

$$
\mathcal {N} _ {t} = \frac {\lambda_ {t}}{\Sigma_ {t} ^ {1 / 2}},\tag{38}
$$

and define the Temporal Gradient Equalizer (Equation (9)) as a robust normalization:

$$
S _ {t} = \frac {\mathrm{Median} (\{\mathcal {N} _ {\tau} \} _ {\tau = 1} ^ {T})}{\mathcal {N} _ {t} + \epsilon}.\tag{39}
$$

This produces approximately uniform gradient scales across timesteps, aligning with the empirical observation in Figure 4 and the training-curve improvement in Figure 3.

## A.6. SAGE-GRPO Objective and Adaptive KL Weighting

We provide the complete objective used in SAGE-GRPO, combining GRPO, the Temporal Gradient Equalizer, and Dual KL regularization, together with a principled schedule for the overall KL coefficient. At each optimization step, we sample a group of G rollouts and compute advantages $\{A_{i}\}_{i=1}^{G}$ as in Appendix A.4. Dual KL regularizer. We use two reference policies to implement a position–velocity controller in policy space (Section 3.2.2). The regularizer is where $\pi_{k-1}$ is the previous policy and $\pi_{ref\_N}$ is a periodically refreshed anchor. The term $D_{KL}(\pi_{\theta}\|\pi_{k-1})$ constrains the instantaneous update (velocity control), while $D_{KL}(\pi_{\theta}\|\pi_{ref\_N})$ constrains the cumulative displacement from the anchor (position control). This separation is important for long-horizon training: velocity-only constraints can still accumulate drift, whereas a single fixed anchor can be overly restrictive.

$$
\mathcal {L} _ {K L} = \beta_ {p o s} \cdot D _ {K L} (\pi_ {\theta} \| \pi_ {r e f \_ N}) + \beta_ {v e l} \cdot D _ {K L} (\pi_ {\theta} \| \pi_ {k - 1}),\tag{40}
$$

Adaptive KL weighting. We interpret the overall KL coefficient $\lambda_{KL}$ as a Lagrange multiplier associated with a trust-region constraint $\mathbb{E}[D_{KL}(\pi_{\theta}\|\pi_{ref})] \leq \delta$ . Instead of fixing $\lambda_{KL}$ , we adapt it online so that the realized KL remains close to a target scale, analogous in spirit to adaptive behavior regularization in AWAC (Nair et al., 2020), where a temperature parameter is adapted from advantage statistics. Warm-up (two-stage increase). Let $\lambda_{min} = 10^{-7}$ and $\lambda_{max} = 10^{-5}$ denote the minimum and maximum KL coefficients. During the first K = 100 optimization steps, we use a linear warm-up:

$$
\lambda_ {K L} (k) = \lambda_ {\min} + (\lambda_ {\max} - \lambda_ {\min}) \cdot \frac {k}{K}, \qquad k \leq K,\tag{41}
$$

which corresponds to the two-stage schedules reported in Figure 7. This design keeps the trust region weak early to avoid underfitting, and gradually strengthens it as the policy improves. Conservative feedback control. After warm-up, we apply a proportional feedback update based on the recent KL history, similar to the P-term of a PID controller. Let $\bar{D}_{KL}$ be the mean of the last H = 10 observed KL values and let $D_{target}$ be the desired KL scale. We define the KL error $e_{KL} = \bar{D}_{KL} - D_{target}$ and update where clipping enforces the same bounds as the warm-up stage. Intuitively, if the empirical KL is much larger than $D_{target}$ , the controller reduces $\lambda_{KL}$ to relax the constraint; if it is much smaller, the controller increases $\lambda_{KL}$ to tighten the trust region. This combination of warm-up and feedback control stabilizes the effective trust-region radius and explains the smooth reward trajectories observed in Figure 7.

$$
\lambda_ {K L} \leftarrow \left\{ \begin{array}{l l} 0. 9   \lambda_ {K L}, & \bar {D} _ {K L} > (1 + 0. 5)   D _ {t a r g e t}, \\ 1. 1   \lambda_ {K L}, & \bar {D} _ {K L} <   (1 - 0. 5)   D _ {t a r g e t}, \\ \lambda_ {K L}, & \text { otherwise }, \end{array} \right. \quad \lambda_ {K L} \in [ \lambda_ {\min}, \lambda_ {\max} ],\tag{42}
$$

Full SAGE-GRPO loss. Combining GRPO, the Temporal Gradient Equalizer, and the adaptively weighted Dual KL regularizer yields:

$$
\boxed {\mathcal {L} _ {S A G E - G R P O} (\theta) = - \frac {1}{G} \sum_ {i = 1} ^ {G} A _ {i} \cdot \sum_ {t = 1} ^ {T} S _ {t} \cdot \log \pi_ {\theta} (\mathbf {x} _ {t - 1} ^ {(i)} \mid \mathbf {x} _ {t} ^ {(i)}, \mathbf {c}) - \lambda_ {K L} \cdot \mathcal {L} _ {K L}.}\tag{43}
$$

## A.7. Additional Qualitative Results

We include additional qualitative visualizations to complement the quantitative experiments in Section 4. Figure 10 demonstrates SAGE-GRPO's superior ability to align with emotional descriptions in text prompts, capturing subtle facial expressions and mood cues that baselines often miss. To further validate the effectiveness of different KL strategies discussed in Section 3.2.2, we provide qualitative comparisons across five variants: no KL regularization, Fixed KL (anchored to the initial model $\pi_{0}$ ), Step-wise KL (velocity control only), Moving KL (position control only), and Dual Moving KL (combining both position and velocity control). Figures 11 and 12 show that Dual Moving KL consistently produces more realistic details, better temporal consistency, and stronger alignment with prompt descriptions compared to other KL strategies, which aligns with the quantitative findings in Section 4.2.

![](images/24.jpg)  

Prompt: ...The soldier's features are etched with fatigue and grime; their skin pale against the dark dirt and sweat, their eyes hollow and bloodshot, their chins darkened by the rough stubble of days past...take a slow, measured sip, their throats noticeably moving as they swallow, and a look of desperate relief crosses their faces before they close their eyes.

Figure 11. KL strategy ablation: qualitative comparison (Case 1). Visual comparison across different KL strategies (no KL, Fixed KL, Step-wise KL, Moving KL, Dual Moving KL) on a prompt describing a fatigued soldier. Dual Moving KL produces more realistic facial details, better dirt and grime rendering, and maintains temporal consistency across frames compared to other variants.  
![](images/25.jpg)  

Prompt: ...A canning workshop is completely engulfed in a spreading fire, the entire scene rendered in the turbulent, emotional style of Vincent van Gogh. The flames, composed of thick, swirling, heavy brushstrokes of blazing yellow and fiery orange...Below, panicked workers are depicted not as individuals but as forms of pure movement and terror; their bodies are captured in a frantic, vibrant, chaotic jumble of colors.

Figure 12. KL strategy ablation: qualitative comparison (Case 2). Additional visual comparison demonstrating how different KL strategies affect generation quality. Dual Moving KL consistently achieves better photorealism and alignment with prompt descriptions compared to alternatives, validating the position-velocity control mechanism discussed in Section 3.2.2.