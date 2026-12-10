# ChordEdit: One-Step Low-Energy Transport for Image Editing

Liangsi Lu $^{1}$ , Xuhang Chen $^{2}$ , Minzhe Guo $^{1}$ , Shichu Li $^{3}$ , Jingchao Wang $^{4}$ , Yang Shi $^{1\dagger}$ $^{1}$ Guangdong University of Technology  $^{2}$ Huizhou University
$^{3}$ Shenzhen University  $^{4}$ Peking University † Corresponding author: sudo.shiyang@gmail.com Project page: https://chordedit.github.io

![img-0.jpeg](images/1.jpeg)
Figure 1. ChordEdit. These examples demonstrate our model agnostic, training-free and inversion-free method operating on fast generative models. ChordEdit mitigates the failures of naive single-step editing by deriving a stable, low-energy control field based on optimal transport theory. This field's stability permits a single, large integration step, facilitating precise edits that preserve non-edited regions. Results shown use SD-Turbo (top two rows) and SwiftBrush-v2 (bottom row). Labels indicate the desired semantic change.

# Abstract

The advent of one-step text-to-image (T2I) models offers unprecedented synthesis speed. However, their application to text-guided image editing remains severely hampered, as forcing existing training-free editors into a single inference step fails. This failure manifests as severe object distortion and a critical loss of consistency in non-edited regions, resulting from the high-energy, erratic trajectories produced by naive vector arithmetic on the models' structured fields. To address this problem, we introduce ChordEdit, a model agnostic, training-free, and inversion-free method that fa cilitates high-fidelity one-step editing. We recast editing as a transport problem between the source and target distributions defined by the source and target text prompts. Leveraging dynamic optimal transport theory, we derive a principled, low-energy control strategy. This strategy yields a smoothed, variance-reduced editing field that is inherently stable, facilitating the field to be traversed in a single, large integration step. A theoretically grounded and experimentally validated approach allows ChordEdit to deliver fast, lightweight and precise edits, finally achieving true real-time editing on these challenging models.

# 1. Introduction

The advent of one-step text-to-image (T2I) models, such as SD-Turbo [28], SwiftBrush-v2 [5] and InstaFlow [19], has introduced a new paradigm of real-time image synthesis. By distilling large-scale diffusion models [16, 31] into a compact, single-step inference pathway [17, 18, 20, 31, 36], these models offer unprecedented speed, promising truly interactive applications. This progress naturally raises the expectation that this real-time capability can be directly leveraged for the nuanced task of text-guided image editing.

However, this promise for flexible real-time text-guided image editing remains unmet. Existing one-step text-guided method [24] achieves fast performance by training dedicated networks, sacrificing model-agnostic flexibility and relying on precise inversion. A more flexible alternative, the training-free and inversion-free approach, typically computes an editing field by differencing the drifts conditioned on source and target prompts [14, 36]. Despite its efficacy in traditional multi-step generators, this simple drifts approach fails when forced into the one-step models. The failure manifests as severe object distortion, where the edited entity is warped beyond recognition, and a critical loss of consistency in non-edited regions, causing the background and surrounding structures to disintegrate. These failure modes are visualized in Figure 3. The root cause lies in the editing field computed via naive differencing. While one-step models are distilled to create stable, direct paths from noise to image, this distillation process yields a highly non-linear and sensitive mapping from the text condition to the vector field. Consequently, the naive editing field is inherently unstable, representing the arithmetic difference of two large-magnitude, divergent trajectories, resulting in an erratic, high-energy control field. Applying this volatile field in a single, large integration step tends to accumulate significant error, causing the observed distortions.

To overcome these challenges, we introduce ChordEdit, a training-free, inversion-free and lightweight method that facilitates high-fidelity on fast T2I models. We adopt a different perspective from simple vector arithmetic and recast the editing problem from the principled perspective of dynamic optimal transport (OT) [2], seeking a low-energy chord to transport the source image distribution to the target. Our key contribution is the Chord Control Field, a theoretically-grounded, time-weighted average of the source and target drifts that replaces the instantaneous, erratic drift difference. This formulation acts as a potent temporal smoothing operator, yielding an inherently stable, low-energy field that can be traversed in a single, large integration step. Following this transport, a lightweight proximal refinement can be optionally applied to enhance target semantics. Our framework operates as a black-box by querying the model's velocity or equivalent field to compute our distinct control field, ensuring model agnos ticism. Our experimental results on the PIE-bench [11] benchmark demonstrate that our principled low-energy field addresses the core instability of one-step editing, achieving state-of-the-art efficiency while maintaining high background preservation and semantic fidelity.

![img-1.jpeg](images/2.jpeg)
Figure 2. Comparing ChordEdit (SD-Turbo) against one-step, few-step, and multi-step editing methods on PIE-bench [11], evaluating performance on background consistency (PSNR), semantic alignment (CLIP, referring to CLIP-Edited) [27], and Runtime. Our method facilitates real-time text-guided editing while yielding highly competitive results.

![img-2.jpeg](images/3.jpeg)
Figure 3. One-Step Simple drift editing fails. ChordEdit preserves structure. Simple drifts, a direct drift-difference from a one-step model, induce a high-energy, non-smooth vector field, yielding two disqualifying failures: (i) severe object distortion and (ii) background breakup and spurious structures. Zoomed crops (bottom) highlight the distortions in Simple drifts versus the faithful, photorealistic result of ChordEdit.

# 2. Related Work

We provide a full discussion of related work in the Appendix. Prior work includes GAN-based editing [9, 33] and various diffusion/flow-based editors built on fast T2I mod els *[5, 13, 16, 19, 28, 31]*. These editors often require iterative, multi-step inversion *[8, 9, 10, 11, 15, 22, 23, 25, 33, 34]* or few-step acceleration *[1, 6, 7, 26, 29, 35]*, making real-time interaction infeasible. A central challenge lies in one-step editing. Training-free differential methods *[4, 21]*, such as InfEdit *[36]*, FlowEdit *[14]*, are stable when averaged over multiple steps but collapse in the single-step limit due to high energy and variance. These failure modes are visualized in Figure 3. Conversely, methods such as SwiftEdit *[24]* achieve one-step performance by training a dedicated inversion network, sacrificing model-agnostic flexibility *[12, 32, 38]*. ChordEdit operates in this challenging training-free, inversion-free, single-step regime. Instead of relying on multi-step averaging or trained inverters, we introduce a Chord control field to stabilize the transport, achieving a low-energy, low-variance edit.

## 3 Preliminaries

### 3.1 Conditional Probability Flow and the Editing Problem

Let $t\in[0,1]$ be the time, $x_{t}$ be the image state, and $c$ be the text condition. A pre-trained text-to-image model induces a conditional probability flow with drift $v(x_{t},t,c)$, defined as $\frac{dx_{t}}{dt}=v(x_{t},t,c).$ (3.1) We denote the distribution of $x_{t}$ as $p_{t}(x\mid c)$, where $p_{1}$ is the data distribution and $p_{0}$ is the prior distribution. Given prompts $c_{\mathrm{src}}$ and $c_{\mathrm{tar}}$, we denote an initial image $x_{\mathrm{src}}:=x_{1}\sim p_{1}(x\mid c_{\mathrm{src}})$ and a edited image $x_{\mathrm{tar}}:=x_{0}\sim p_{0}(x\mid c_{\mathrm{tar}})$. Editing amounts to transporting $x_{1}$ to $x_{0}$ by modifying the source flow with the instantaneous residual $\Delta v(x_{t},t)\;=\;v(x_{t},t,c_{\mathrm{tar}})-v(x_{t},t,c_{\mathrm{src}}),$ (3.2) which is the ideal continuous-time control aligning the two conditional dynamics.

### 3.2 Observable Model at Noisy States

Section 3.1 defines the ideal flow state $x_{t}$. We fix the editing anchor to the clean source state $x_{\tau}:=x_{1}$. In practice we cannot access $x_{t}$ at arbitrary $t$, we therefore query the model at a synthetic noisy proxy $z\sim K_{t}(\cdot\mid x_{\tau})$ drawn from a forward noising kernel $K_{t}(\cdot\mid x_{\tau})$ that mimics the noise level at time $t$. Let $Q(z,t,c)$ denote the model’s observable output. For source/target prompts $c_{\mathrm{src}},c_{\mathrm{tar}}$ define the conditional residual $\Delta Q(z,t)\;=\;Q(z,t,c_{\mathrm{tar}})-Q(z,t,c_{\mathrm{src}})$. Let $\mathcal{B}_{t}$ be a time-only linear map from the codomain of $Q(\cdot,t,\cdot)$ to a fixed comparison space $U$ (e.g. drift/velocity units). The observable proxy field is $\mathbf{R}(x_{\tau},t)\;=\;\mathbb{E}_{z\sim K_{t}(\cdot\mid x_{\tau})}\big{[}\,\mathcal{B}_{t}\,\Delta Q(z,t)\,\big{]}.$ (3.3) The expectation $\mathbb{E}[\cdot]$ is over the kernel randomness. In practice we use shared-noise Monte Carlo. If the model exposes the drift directly, we take $\mathcal{B}_{t}\equiv I$ and Eq.(3.3) reduces to $\mathbb{E}[\Delta v(\cdot,t)]$. Although the theory is continuous in $t$, we evaluate $Q$ on a discrete grid $\{t,t-d\}$. This discretization does not alter the definitions above.

### 3.3 Model Parameterizations and the Observable Output $Q$

We instantiate $Q$ and $\mathcal{B}_{t}$ for common one-step models. In all cases $\mathcal{B}_{t}$ is linear and time-dependent only. For noise-prediction models, such as SD-Turbo *[28]*, $Q(z,t,c)=\hat{\epsilon}_{\theta}(z,t,c),\qquad\mathcal{B}_{t}(\hat{\epsilon})=A_{t}^{(\epsilon)}\,\hat{\epsilon},$ (3.4) where $A_{t}^{(\epsilon)}$, a function of the schedule $\alpha_{t},\sigma_{t}$, maps to the drift/velocity comparison domain $U$ and $\hat{\epsilon}$ is predicted noise. Closed-form coefficients for $A_{t}^{(\epsilon)}$ are listed in the Appendix. For velocity models, such as InstaFlow *[19]*, $Q(z,t,c)=\mathbf{v}_{\theta}(z,t,c),\qquad\mathcal{B}_{t}\equiv I,$ (3.5) where $\mathbf{v}_{\theta}$ is velocity prediction. Other parameterizations, such as score-to-drift, $x_{0}$ heads, or consistency models, fit the same template via a time-only linear $\mathcal{B}_{t}$. Details are deferred to the Appendix.

## 4 ChordEdit

Our goal is a training-free, inversion-free editing scheme that remains stable under one-step inference. A Key challenge is that the ideal editing field is unknown, and its naive proxy is high-energy and irregular. As shown in Figure 4, we derive a low-energy estimator by integrating the dynamic optimal transport (OT) view with the observable model of Sec. 3.

### 4.1 OT View: Editing as an Estimation Problem

We define the transport density $\rho_{t}(x)$ as the density evolving from the source boundary $\rho_{1}=p_{1}(\cdot\mid c_{\mathrm{src}})$ to the target boundary $\rho_{0}=p_{0}(\cdot\mid c_{\mathrm{tar}})$. We define $u_{t}(x)$ as the editing vector field that drives this transport. The ideal $u_{t}$ is the one that solves the Benamou–Brenier dynamic OT problem: $\min_{\rho,\,u}$ $\int_{0}^{1}\!\!\int\frac{1}{2}\,\|u_{t}(x)\|^{2}\,\rho_{t}(x)\,dx\,dt$ (4.1)
s.t. $\partial_{t}\rho_{t}(x)+\nabla_{x}\!\cdot\!\big{(}\rho_{t}(x)\,u_{t}(x)\big{)}=0.$ This ideal field $u_{t}$ is unknown. We can only access it via the $\mathbf{R}(x_{\tau},t)$, which was defined in Eq. (3.3). We posit a measurement model where the observable $\mathbf{R}$ is the true field $u_{t}$ corrupted by a zero-mean noise term $\varepsilon_{t}$: $\mathbf{R}(x_{\tau},t)\;=\;u_{t}(x_{\tau})\;+\;\varepsilon_{t},\quad\mathbb{E}[\varepsilon_{t}]=0.$ (4.2) A naive approach would use $u_{\mathrm{nai}}=\mathbf{R}$ as the control, but this noisy measurement’s high-energy nature renders it unstable for single-step integration.

![img-3.jpeg](images/4.jpeg)
Figure 4. Comparison of editing field stability. (a) Multi-step Simple Drift: In conventional multi-step diffusion, the iterative application of the simple drift  $\Delta v$  ensures a stable trajectory. (b) One-step Simple Drift: In distilled models, the naive field  $\Delta v(x_{t}, t)$  is high-energy and volatile. A single, large integration step (solid arrow) accumulates significant error and deviates significantly, as the erratic underlying path (dashed) confirms. (c) Editing by ChordEdit (Ours): We derive a stable, low-energy Chord Control Field by time-averaging the observable fields  $\mathbf{R}(x_{\tau}, t)$  and  $\mathbf{R}(x_{\tau}, t - \delta)$ . This smoothed field facilitates an accurate, single-step transport (red arrow) that faithfully reaches the target  $x_{\mathrm{tar}}$ .

![img-4.jpeg](images/5.jpeg)

![img-5.jpeg](images/6.jpeg)

# 4.2. Chord Control: A Low-Energy Local Estimator

To resolve the instability of the naive field, we seek a locally smoothed, low-energy estimator  $\hat{u}_t$  for the true field  $u_t$ . Fix a short window  $[t - \delta, t]$  and an anchor  $x_{\tau}$ . We determine a locally constant estimate  $u \in \mathbb{R}^d$  by minimizing a strictly convex quadratic surrogate  $\Phi_t(u; x_{\tau})$ :

$$
\Phi_ {t} (u; x _ {\tau}) = t \| u - \hat {u} _ {t - \delta} (x _ {\tau}) \| ^ {2} + \int_ {t - \delta} ^ {t} \| u - \mathbf {R} (x _ {\tau}, \xi) \| ^ {2} d \xi . \tag {4.3}
$$

This objective which derived in the Appendix balances a recursive energy prior  $\hat{u}_{t - \delta}$  against agreement with the new measurements  $\mathbf{R}$ . Setting  $\nabla_{u}\Phi_{t} = 0$  yields the unique minimizer:

$$
u _ {t} ^ {\star} \left(x _ {\tau}\right) = \frac {t}{t + \delta} \hat {u} _ {t - \delta} \left(x _ {\tau}\right) + \frac {1}{t + \delta} \int_ {t - \delta} ^ {t} \mathbf {R} \left(x _ {\tau}, \xi\right) d \xi . \tag {4.4}
$$

Leveraging first-order causal approximations, namely  $\hat{u}_{t - \delta}\approx \mathbf{R}(x_{\tau},t - \delta)$  and  $\int_{t - \delta}^{t}\mathbf{R}(x_{\tau},\xi)d\xi \approx \delta \mathbf{R}(x_{\tau},t)$ , we obtain the practical Chord Control Field:

$$
\hat {u} _ {t} \left(x _ {\tau}\right) = \frac {t \mathbf {R} \left(x _ {\tau} , t - \delta\right) + \delta \mathbf {R} \left(x _ {\tau} , t\right)}{t + \delta}. \tag {4.5}
$$

Eq. (4.5) is a causal one-sided kernel smoothing  $(\hat{u} = K_{\delta}*\mathbf{R})$  of the naive field  $\mathbf{R}$ , where the kernel satisfies  $K_{\delta}\geq 0$ ,  $\int K_{\delta} = 1$ , and  $\mathrm{supp}K_{\delta}\subset [0,\delta ]$ . As proven in Appendix, this averaging provides critical numerical stability. By Jensen's inequality, it is an  $L^2$ -contraction,  $\int \| \hat{u}\| ^2\leq \int \| \mathbf{R}\| ^2$ , suppressing high-energy spikes. Since differentiation commutes with the temporal convolution, the

$L^{\infty}$ -norms (supremum norms) of the field, its time derivative, and its spatial gradient are all contracted, i.e.,  $\| \hat{u} \|_{\infty} \leq \| \mathbf{R} \|_{\infty}$ ,  $\| \partial_t \hat{u} \|_{\infty} \leq \| \partial_t \mathbf{R} \|_{\infty}$ , and  $\| \nabla_x \hat{u} \|_{\infty} \leq \| \nabla_x \hat{\mathbf{R}} \|_{\infty}$ . This directly tightens the standard consistency proxy for explicit Euler which, when applied to our chord field  $\hat{u}$  and the naive field  $\mathbf{R}$ , yields  $\mathcal{C}_{\mathrm{cho}} \leq \mathcal{C}_{\mathrm{nai}}$ . This reduces the local truncation error  $M_{f}$ , which is bounded by  $\mathcal{C}(u)$ , and thus tightens the global  $O(h)$  error bound for our  $h = 1$  step (Appendix Thm. C.6). Furthermore, the step-size stability margin, governed by  $\| \nabla_{x}u\|_{\infty}$ , is preserved or improved (Appendix Prop. D.7). Eq. (4.5) thus enforces a smoother, lower-energy path, mitigating the numerical fragility of the naive approach, as shown in Figure 5.

$$
\mathcal {C} (u) := \left\| \partial_ {t} u \right\| _ {\infty} + \left\| \nabla_ {x} u \right\| _ {\infty} \| u \| _ {\infty}, \tag {4.6}
$$

# 4.3. Proximal Refinement

Given the prediction  $x^{\mathrm{pred}}$  from one-step transport, we introduce an optional proximal refinement. This step, implemented as a single forward pass using only  $c_{\mathrm{tar}}$ , serves to amplify target semantics for challenging edits:

$$
\operatorname {p r o x} \left(x ^ {\text {p r e d}}, t _ {\mathrm {c}}, c _ {\text {t a r}}\right) = \mathcal {B} _ {t _ {\mathrm {c}}} Q \left(x ^ {\text {p r e d}}, t _ {\mathrm {c}}, c _ {\text {t a r}}\right), \tag {4.7}
$$

implemented as one native "predict- $x_0$ " call with a fixed noise draw. This plug-and-play step requires no reinversion, and is not part of the transport. All energy metrics are computed before it. This approach separates structure-preserving transport from semantic enhancement, similar to strategies in multi-step methods [14]. We visualize the effect of this step in Figure 6, and provide a detailed ablation study in the Appendix.

![img-6.jpeg](images/7.jpeg)
Figure 5. 2D Toy Example of Distribution transport. Naive residual fields are high-energy and unstable under coarse discretization. ChordEdit computes a low-energy field (Eq. (4.5)) that drives particles straight to the target with minimal deviation, facilitating reliable one-step transport.

![img-7.jpeg](images/8.jpeg)
Figure 6. Effect of the Proximal Refinement. The refinement step enhances the target editing semantics.

# Algorithm 1 Simplified algorithm for ChordEdit

1: Inputs: source image  $x_{\mathrm{src}}$ ; prompts  $c_{\mathrm{src}}$ ,  $c_{\mathrm{tar}}$ ; step time  $t$ ; window  $\delta$ ; step scale  $\lambda$ ; Proximal Refinement time  $t_{\mathrm{c}}$ .
2: Output: edited image  $x_{\mathrm{tar}}$ .
3: Init:  $x_{\mathrm{in}} \gets x_{\mathrm{src}}$
4:  $\tilde{u} \gets \frac{t\mathbf{R}(x_{\mathrm{in}}, t - \delta) + \delta\mathbf{R}(x_{\mathrm{in}}, t)}{t + \delta}$
5:  $x^{\mathrm{pred}}\gets x_{\mathrm{in}} + \lambda \tilde{u}$
6:  $x_{\mathrm{tar}} \gets \mathrm{prox}\left(x^{\mathrm{pred}}, t_{\mathrm{c}}, c_{\mathrm{tar}}\right)$
7: Return  $x_{\mathrm{tar}}$

# 4.4. ChordEdit Algorithm

Algorithm 1 presents a single-noise  $(n = 1)$  implementation of ChordEdit in VAE latent space. This highly efficient  $n = 1$  configuration is the default setting used for all quantitative benchmarks and qualitative comparisons in our experiments. We provide a detailed analysis and ablation study on the effect of using multiple noise samples in Section 6.2. The full implementation details for the multi-noise variant are deferred to the Appendix. All intermediate variables for  $\tilde{u}$  are parallel-computable within one batch, rendering the transport 1-NFE (Number of Function Evaluations).

# 5. Experiments

# 5.1. Experimental Setup

Dataset and evaluation metrics. We conduct our empirical evaluation on the PIE-bench [11] benchmark, a standard dataset for instruction-based image editing on  $512 \times 512$  im ages. This benchmark comprises 700 samples distributed across 10 distinct editing categories, where each instance provides a source image, textual prompts, and a precise ground-truth mask delineating the edit region. We assess performance along two critical axes: background fidelity and semantic alignment. Background fidelity is quantified using Peak Signal-to-Noise Ratio (PSNR) and Mean Squared Error (MSE), computed exclusively on the non-edited regions. Semantic alignment with the target instruction is measured via CLIP-Whole and CLIP-Edited scores [27], which evaluate the textual-visual consistency of the entire image and the modified region, respectively.

Implementation details. Code is available in supplementary material. All experiments are conducted on a single NVIDIA Titan 24GB GPU. Our framework consists of the 1-NFE Chord transport step and an optional 1-NFE proximal refinement. To present the best overall performance, our default ChordEdit (NFE=2) includes this refinement (parameters:  $n = 1$ ,  $t = 0.90$ ,  $\delta = 0.15$ ,  $\lambda = 1.00$ ,  $t_c = 0.30$ ). These defaults reflect a clear trade-off, as  $\delta$  balances stability against semantic strength, while  $t$  and  $\lambda$  jointly control the transport's semantic intensity, and  $t_c$  amplifies the final edit. We also report the transport-only ChordEdit (w/o prox) in Table 1. For a fair comparison of background fidelity, all methods were similarly evaluated without the use of any internal or external protective masks. We compare against representative multi-/few-/one-step editors. We note that many state-of-the-art editors, especially few-step methods, are architecturally coupled with specific models, such as TurboEdit with SDXL-Turbo, InstantEdit with PeRFlow. Therefore, to fairly evaluate each method's optimal performance, we follow standard practice and report results using their officially specified models. To isolate the gains from our method, a direct comparison on a unified model SwiftBrush-v2 is provided in the One-step category of Table 1.

# 5.2. Comparison with Prior Methods

Quantitative Results. In Table 1, we compare ChordEdit with multi-step, few-step, and one-step editors on PIE-bench. Overall, ChordEdit's training-free, inversion-free design achieves state-of-the-art efficiency, requiring less than half the VRAM of SwiftEdit on the same model while maintaining competitive editing quality. Compared to multi-step methods, ChordEdit shows superior background preservation and highly competitive semantics, yet is significantly faster, such as  $19 \times$  faster than FlowEdit and over  $208 \times$  faster than Direct Inversion. Against few-step editors, ChordEdit leads in semantic fidelity while being at least  $3.4 \times$  faster than the fastest alternative. In the One-step category, our transport-only ChordEdit (w/o prox) validates our core innovation: it achieves a high PSNR at NFE=1, demonstrating our Chord Control Field's stability. Building on this, our full ChordEdit adds an optional refinement to further enhance semantic alignment, achieving the best overall balance without model-specific training, inversion, or protective masking.

Table 1. Quantitative comparison on PIE-bench [11]. T-free: Training-free. I-free: Inversion-free. The best/second/third results in each numeric column are highlighted with yellow / orange / blue backgrounds, respectively. A comprehensive table with extended metrics (e.g., SSIM, Structure Distance) is available in Appendix.

|  Type | Method | Consistency |   |   | CLIP Semantics |   | Properties |   | Efficiency  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  PSNR↑ | MSE⊕↓ | LPIPS⊕↓ | Whole↑ | Edited↑ | T-free | I-free | Step↓ | NFE↓ | Runtime(s)↓ | VRAM(MiB)↓  |
|  Multi-step (≥ 30 steps) | DDIM + MasaCtrl [3, 30] | 21.25 | 8.58 | 106.59 | 24.13 | 21.13 | ✓ | ✗ | 50 | 100 | 55.20 | 12272  |
|   |  Direct Inversion + MasaCtrl [3, 11] | 21.78 | 7.99 | 87.38 | 24.42 | 21.38 | ✓ | ✗ | 50 | 100 | 79.10 | 12272  |
|   |  DDIM + PnP [30, 33] | 21.26 | 8.42 | 113.58 | 25.45 | 22.54 | ✓ | ✗ | 50 | 100 | 28.01 | 9262  |
|   |  Direct Inversion + PnP [11, 33] | 21.43 | 8.10 | 106.26 | 25.48 | 22.63 | ✓ | ✗ | 50 | 100 | 28.03 | 9262  |
|   |  FlowEdit (SD3) [14] | 22.17 | 7.69 | 104.81 | 26.64 | 23.69 | ✓ | ✓ | 33 | 33 | 7.22 | 17140  |
|  Few-step (4 steps) | TurboEdit (SDXL-Turbo) [6] | 21.44 | 9.49 | 108.60 | 24.66 | 21.79 | ✓ | ✓ | 4 | 4 | 2.69 | 13826  |
|   |  InfEdit (SD1.4) [36] | 24.14 | 6.82 | 55.69 | 24.89 | 21.88 | ✓ | ✓ | 4 | 4 | 1.41 | 6502  |
|   |  InstantEdit (PeRFlow-SD1.5) [7] | 23.80 | 4.21 | 60.92 | 24.97 | 21.82 | ✓ | ✗ | 4 | 8 | 1.30 | 16270  |
|  One-step | SwiftEdit (SwiftBrush-v2) [24] | 21.71 | 8.22 | 91.22 | 24.93 | 21.85 | ✗ | ✗ | 1 | 2 | 0.54 | 15060  |
|   |  ChordEdit (SwiftBrush-v2) | 22.04 | 7.13 | 111.22 | 25.12 | 22.58 | ✓ | ✓ | 1 | 2 | 0.38 | 6988  |
|   |  ChordEdit (w/o prox, SD-Turbo) | 23.89 | 5.05 | 88.36 | 24.97 | 21.87 | ✓ | ✓ | 1 | 1 | 0.20 | 6988  |
|   |  ChordEdit (SD-Turbo) | 22.20 | 6.84 | 128.25 | 25.58 | 22.96 | ✓ | ✓ | 1 | 2 | 0.38 | 6988  |

![img-8.jpeg](images/9.jpeg)
Figure 7. Comparison of edited results. Real images are in the first column. Prompts are noted under each row.

Qualitative Results. In Figure 7, visual comparisons confirm our quantitative findings. ChordEdit consistently ad heres to the prompt with exceptional background preservation, avoiding the artifacts or identity failures seen in multi-step methods such as Direct Inversion+PnP. It also demonstrates a strong balance of semantics and consistency compared to other few-step methods. A user study (details in Appendix) further supports this, with participants overwhelmingly preferring our method for both editing semantics  $(42.5\%)$  and background preservation  $(48.3\%)$ .

![img-9.jpeg](images/10.jpeg)
Figure 8. Qualitative Comparison and Energy Visualization. We compare ChordEdit (Ours) against the naive baseline ( $\delta = 0$ , Naive). The naive method's high-energy field leads to artifacts and background corruption. Our ChordEdit derives a stable, low-energy field, resulting in high-fidelity edits that preserve object identity and non-edited regions. Results shown used SwiftBrush-v2 (first column) and SD-Turbo (second and third columns). Energy plots are computed as  $E = \frac{1}{SC}\sum_{s=1}^{S}\sum_{\text{channel}}(\hat{u}_{t_s})^2$ .

![img-10.jpeg](images/11.jpeg)
Figure 9. (top) ChordEdit Stability as a function of Integration Steps. We compare ChordEdit ( $\delta = 0.15$ , red) against the naive baseline ( $\delta = 0$ , blue). The naive field's energy spikes as step  $S \rightarrow 1$ , confirming its unsuitability for large steps. ChordEdit's energy remains low. Consequently, the naive method's background consistency (PSNR) collapses, while ChordEdit maintains high PSNR. (bottom) Analysis of the Perceptual-Semantic Trade-off. Our method ( $\delta \neq 0$ , red) strictly Pareto-dominates the naive baseline ( $\delta = 0$ , blue), consistently achieving superior semantic alignment for any given level of perceptual distortion.

# 6. Ablation Study

We conduct ablation studies to validate ChordEdit's core components. This section analyzes: our Chord Control Field against the naive  $\delta = 0$  baseline, the impact of noise samples, the decoupled contributions of our transport and refinement steps, and model-agnostic performance. A detailed hyperparameter analysis for  $t$ ,  $\delta$ ,  $\lambda$ , and  $t_c$  is deferred to the Appendix.

# 6.1. Analysis of the Chord Control Field

We validate our Chord Control Field (CCF) by ablating its temporal smoothing interval  $\delta$ . Setting  $\delta = 0$  degenerates our CCF into the naive baseline. We report its unweighted, discrete Benamou-Brenier kinetic energy  $\bar{E} = \frac{1}{SCHW}\sum_{s=1}^{S}\sum_{\mathrm{dims}}(\hat{u}_{t_s})^2$ , where  $S$  is the total step count and the inner sum  $\sum_{\mathrm{dims}}$  is over the channel  $C$ , height  $H$ , and width  $W$  dimensions. The quantitative results in Figure 9 (top) confirm our hypothesis: as the step count  $S \to 1$ , the naive field's energy spikes and its PSNR collapses, while our CCF ( $\delta = 0.15$ ) remains stable. This stability provides a superior perceptual-semantic trade-off, as our method strictly Pareto-dominates the naive baseline (Figure 9, bottom). Figure 8 qualitatively confirms this low-energy path prevents artifacts and keeps non-edited regions.

# 6.2. Analysis of Noise

We analyze the effect of Monte-Carlo noise samples  $n$ . Classical practice requires  $n &gt; 1$  to reduce estimator vari- ance, which scales inversely with the number of samples. We hypothesize that Chord Control Field's smoothed, differential construction possesses an intrinsically low variance, rendering additional samples unnecessary.

![img-11.jpeg](images/12.jpeg)
Figure 10. Effect of the number of noise samples. This figure qualitatively confirms that increasing the number of noise samples yields negligible marginal returns.

![img-12.jpeg](images/13.jpeg)
Figure 11. Pareto dominance and Seed robustness. Left: LPIPS-CLIP Pareto fronts [37] comparing ChordEdit (solid) to the naive baseline (dashed). Shaded regions denote the envelope across seeds. Fronts for ChordEdit with  $n = 1 \ldots 4$  are nearly overlapping and dominate the naive counterparts, indicating negligible marginal returns from multi-noise. Right: histograms of CLIP-Edited and PSNR across 20 seeds for single-noise ( $n = 1$ ). Both distributions are tight (CLIP CoV  $0.20\%$ , PSNR CoV  $0.07\%$ ), confirming that ChordEdit one noise is effectively insensitive to the random seed.

Our empirical results validate this hypothesis: (i) Increasing  $n$  yields negligible marginal returns for ChordEdit. As shown in Figure 11 (left), the Pareto fronts for  $n = 1,2,3,4$  are nearly indistinguishable, a finding qualitatively confirmed by Figure 10. (ii) ChordEdit's  $n = 1$  performance is stable, whereas the naive exhibits high variance, relying on  $n &gt; 1$  samples to stabilize. Nonetheless, ChordEdit's  $n = 1$  front strictly Pareto-dominates the naive even at naive's  $n = 4$  samples. (iii) ChordEdit is robust to seed variation at  $n = 1$ . The histograms in Figure 11 (right) show tight performance distributions, confirming our  $n = 1$  performance is stable and reliable. These results establish that ChordEdit achieves state-of-the-art, seed-robust performance using only a single noise sample. Our method's geometric control and intrinsic variance reduction achieve the same precision as traditional methods that rely on costly MC averaging.

Table 2. Ablation of Chord transport field and refinement. Our Chord field drives consistency (PSNR), while the prox step boosts semantics (CLIP-Edited). Full metrics are in the Appendix.

|  Method | Naive (δ = 0) |   | Ours (δ = 0.15) |   | NFE  |
| --- | --- | --- | --- | --- | --- |
|   |  PSNR ↑ | CLIP-Edited ↑ | PSNR ↑ | CLIP-Edited ↑  |   |
|  w/o prox | 21.89 | 20.83 | 23.89 | 21.87 | 1  |
|  w/ prox | 21.38 | 21.96 | 22.20 | 22.96 | 2  |

Table 3. Quantitative comparison on different T2I models. Our method (Ours) consistently outperforms the naive baseline across all tested models. Full details are provided in the Appendix.

|  T2I Method | PSNR ↑ |   | CLIP-Edited ↑  |   |
| --- | --- | --- | --- | --- |
|   |  Naive | Ours | Naive | Ours  |
|  InstaFlow [19] | 22.05 | 23.05 | 20.19 | 21.39  |
|  SwiftBrush-v2 [5] | 20.52 | 22.04 | 21.06 | 22.58  |
|  SD-Turbo [28] | 21.38 | 22.20 | 21.96 | 22.96  |

# 6.3. Analysis of Transport and Refinement

We ablate our framework in Table 2 to show its modularity. The Chord field (w/o prox) prioritizes consistency, achieving a high 23.89 PSNR. This conservative transport, with a 21.87 CLIP-Edited score, is then semantically amplified by the optional prox step, which boosts the score to 22.96. This design effectively separates high-fidelity transport from semantic amplification.

# 6.4. Analysis of T2I Models

We validate ChordEdit's model-agnostic claim. Table 3 confirms our method's robust applicability, consistently outperforming the naive baseline. On SD-Turbo, for instance, it boosts PSNR from 21.38 to 22.20 and the CLIP-Edited score from 21.96 to 22.96.

# 7. Conclusion

We introduced ChordEdit, a training-free, inversion-free framework that solves the instability of one-step image editing. Our method replaces the naive, high-energy drift difference with a principled Chord Control Field. This field's temporal smoothing creates a stable, low-energy transport path, facilitating a single, large integration step while preserving non-edited regions. ChordEdit achieves state-of-the-art efficiency with a runtime of 0.38s and a low VRAM footprint. This speed is achieved not by sacrificing quality, but by maintaining high fidelity and strong semantic alignment, outperforming the naive baseline and other one-step methods. This high-fidelity performance is robustly model-agnostic and seed-insensitive, even with a single noise sample. ChordEdit achieves true real-time, high-fidelity, and consistent generative image editing. We acknowledge the potential for misuse and we intend our work for creative and assistive applications. A full discussion on societal impacts is in the Appendix. References - [1] Amir Alimohammadi, Aryan Mikaeili, Sauradip Nag, Negar Hassanpour, Andrea Tagliasacchi, and Ali Mahdavi Amiri. Cora: Correspondence-aware image editing using few-step diffusion. In SIGGRAPH, 2025. - [2] Jean-David Benamou and Yann Brenier. A computational fluid mechanics solution to the monge-kantorovich mass transfer problem. Numerische Mathematik, 84(3):375–393, 2000. - [3] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan, Xiaohu Qie, and Yinqiang Zheng. Masactrl: Tuning-free mutual self-attention control for consistent image synthesis and editing. In Proceedings of the IEEE/CVF international conference on computer vision, pages 22560–22570, 2023. - [4] Guillaume Couairon, Jakob Verbeek, Holger Schwenk, and Matthieu Cord. Diffedit: Diffusion-based semantic image editing with mask guidance. arXiv:2210.11427, 2022. - [5] Trung Dao, Thuan Hoang Nguyen, Thanh Le, Duc Vu, Khoi Nguyen, Cuong Pham, and Anh Tran. Swiftbrush v2: Make your one-step diffusion model better than its teacher. In Computer Vision – ECCV 2024, pages 176–192. Springer, 2025. - [6] Gilad Deutch, Rinon Gal, Daniel Garibi, Or Patashnik, and Daniel Cohen-Or. Turboedit: Text-based image editing using few-step diffusion models. In SIGGRAPH Asia 2024 Conference Papers, pages 1–12, 2024. - [7] Yiming Gong, Zhen Zhu, and Minjia Zhang. Instantedit: Text-guided few-step image editing with piecewise rectified flow. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 16808–16817, 2025. - [8] Bo Han, Yujun Shen, Yingqing He, Lei Zhang, and Jingren Zhou. Proxedit: Improving tuning-free real image editing with proximal guidance. In WACV, 2024. - [9] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt image editing with cross attention control. arXiv preprint arXiv:2208.01626, 2022. - [10] Inbar Huberman-Spiegelglas, Vladimir Kulikov, and Tomer Michaeli. An edit friendly ddpm noise space: Inversion and manipulations. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12469–12478, 2024. - [11] Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and Qiang Xu. Pnp inversion: Boosting diffusion-based editing with 3 lines of code. International Conference on Learning Representations (ICLR), 2024. - [12] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic: Text-based real image editing with diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023. - [13] Dongjun Kim, Chieh-Hsin Lai, Wei-Hsiang Liao, Naoki Murata, Yuhta Takida, Toshimitsu Uesaka, Yutong He, Yuki Mitsufuji, and Stefano Ermon. Consistency trajectory models: Learning probability flow ode trajectory of diffusion. In The Twelfth International Conference on Learning Representations. - [14] Vladimir Kulikov, Matan Kleiner, Inbar Huberman-Spiegelglas, and Tomer Michaeli. Flowedit: Inversion-free text-based editing using pre-trained flow models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 19721–19730, 2025. - [15] Ruibin Li, Yujun Shen, et al. Source prompt disentangled inversion for boosting image editability with diffusion models. In ECCV, 2024. - [16] Shanchuan Lin, Anran Wang, and Xiao Yang. Sdxl-lightning: Progressive adversarial diffusion distillation. arXiv preprint arXiv:2402.13929, 2024. - [17] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022. - [18] Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003, 2022. - [19] Xingchao Liu, Xiwen Zhang, Jianzhu Ma, Jian Peng, and Qiang Liu. Instaflow: One step is enough for high-quality diffusion-based text-to-image generation. In International Conference on Learning Representations, 2024. - [20] Simian Luo, Yiqin Tan, Longbo Huang, Jian Li, and Hang Zhao. Latent consistency models: Synthesizing high-resolution images with few-step inference, 2023. - [21] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun Wu, Jun-Yan Zhu, and Stefano Ermon. Sdedit: Guided image synthesis and editing with stochastic differential equations. arXiv preprint arXiv:2108.01073, 2021. - [22] Daiki Miyake, Akihiro Iohara, Yu Saito, and Toshiyuki Tanaka. Negative-prompt inversion: Fast image inversion for editing with text-guided diffusion models. In WACV, 2025. - [23] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or. Null-text inversion for editing real images using guided diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 6038–6047, 2023. - [24] Trong-Tung Nguyen, Quang Nguyen, Khoi Nguyen, Anh Tran, and Cuong Pham. Swiftedit: Lightning fast text-guided image editing via one-step diffusion. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 21492–21501, 2025. - [25] Zhizhong Pan, Yijun Li, Xue Bai, Zhuowen Tu, and Ming-Hsuan Yang. Effective real image editing with accelerated iterative diffusion inversion. In ICCV, 2023. - [26] Gaurav Parmar, Krishna Kumar Singh, Richard Zhang, Yijun Li, Jingwan Lu, and Jun-Yan Zhu. Zero-shot image-to-image translation. In ACM SIGGRAPH 2023 conference proceedings, pages 1–11, 2023. - [27] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International conference on machine learning, pages 8748–8763. PmLR, 2021.
- [28] Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin Rombach. Adversarial diffusion distillation. In Computer Vision – ECCV 2024, pages 87–103. Springer, 2024. - [29] Qi Si, Bo Wang, and Zhao Zhang. Contrastive learning guided latent diffusion model for image-to-image translation. arXiv preprint arXiv:2503.20484, 2025. - [30] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In International Conference on Learning Representations. - [31] Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models. In International Conference on Machine Learning, pages 32211–32252. PMLR, 2023. - [32] Nikita Starodubcev, Mikhail Khoroshikh, Artem Babenko, and Dmitry Baranchuk. Invertible consistency distillation for text-guided image editing in around 7 steps. arXiv:2406.14539, 2024. - [33] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali Dekel. Plug-and-play diffusion features for text-driven image-to-image translation. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 1921–1930, 2023. - [34] Bram Wallace, Akash Gokul, and Nikhil Naik. Edict: Exact diffusion inversion via coupled transformations. In CVPR, 2023. - [35] Pengcheng Xu, Qingnan Fan, Fei Kou, Shuai Qin, Hong Gu, Ruoyu Zhao, Charles Ling, and Boyu Wang. Textualize visual prompt for image editing via diffusion bridge. In Proceedings of the AAAI Conference on Artificial Intelligence, 2025. - [36] Sihan Xu, Yidong Huang, Jiayi Pan, Ziqiao Ma, and Joyce Chai. Inversion-free image editing with natural language. CoRR, 2023. - [37] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 586–595, 2018. - [38] Xinrui Zu and Qian Tao. Cot flow: Learning optimal-transport image sampling and editing by contrastive pairs. arXiv preprint arXiv:2406.12140, 2024. 11

# ChordEdit: One-Step Low-Energy Transport for Image Editing

## Supplementary Material

## Contents

1. Introduction 2 2. Related Work 2 3. Preliminaries 3
3.1. Conditional Probability Flow and the Editing Problem 3
3.2. Observable Model at Noisy States 3
3.3. Model Parameterizations and the Observable Output $Q$ 3 4. ChordEdit 3
4.1. OT View: Editing as an Estimation Problem 3
4.2. Chord Control: A Low-Energy Local Estimator 4
4.3. Proximal Refinement 4
4.4. ChordEdit Algorithm 5 5. Experiments 5
5.1. Experimental Setup 5
5.2. Comparison with Prior Methods 5 6. Ablation Study 7
6.1. Analysis of the Chord Control Field 7
6.2. Analysis of Noise 7
6.3. Analysis of Transport and Refinement 8
6.4. Analysis of T2I Models 8 7. Conclusion 8

## A Full Related Work

## B From Dynamic Optimal Transport to the Chord Control Field 12
B.1. Definitions used in the derivation 12
B.2. Dynamic OT objective with $t$ as progress 13
B.3. Local, myopic surrogate of (B.5) and MAP objective 13
B.4. Closed-form minimizer on the window 13
B.5. Causal first-order approximation (Chord estimator) 13

## C Unified Comparison-Domain Map and Closed-Form Coefficients 13
C.1. General Formulation 13
C.2. Noise-Prediction models 13
C.3. Velocity and Flow-Matching models 14
C.4. Other Common Parameterizations 14
C.5. Implementation and Numerical Stability 15

## D Energy Contraction Property of the Chord Control Field 15

## E Gap to the Optimal Control Field 18

## F. Additional Ablation Studies 22
F.1. Additional Analysis of the Chord Control Field 22
F.2. Additional Analysis of Noise 22
F.3. Analysis of Temporal Parameters and Step Scale 22
F.4. Analysis of $\delta$ and $\lambda$ 24

## G More Quantitative Results 25

## H More Qualitative Results 28

## I. Societal Impacts 28

## J. User Study 28

## K ChordEdit algorithm with multi-noise 29

## L Symbols Table 30

## A. Full Related Work

GAN-based image editing. Prior to the dominance of diffusion models, generative adversarial networks (GANs) provided strong latent-space controllability. This included latent-space traversal methods [9, 33], encoder-based inversion for real image editing, text-driven manipulation, and CLIP-guided zero-shot domain adaptation. While offering intuitive control, these methods often face challenges in domain generalization and high-resolution reconstruction for real-world images. Fast One-Step T2I Backbones. The primary enabler for real-time editing is the advent of high-speed generators. These models, often distilled from large-scale diffusion models [16, 31], can synthesize high-fidelity images in a single step. Key examples include adversity-matching or rectified-flow-based generators like SD-Turbo [28], InstaFlow [19], and SwiftBrush-v2 [5]. These backbones provide the foundation for our work, but their fast, non-linear dynamics pose unique challenges for control. Text-guided editing with diffusion/flow models. Prior work on editing with these backbones falls into several categories with distinct trade-offs: - Training-free, Inversion-Required. This is a common multi-step paradigm. Methods first reconstruct a latent representation of the source image via inversion, then steer the generation process using attention control or guidance, such as in PnP *[9, 33]*, NPI *[22, 23]*, or ProxEdit *[8, 11, 15, 25, 34]*. While effective, their reliance on iterative inversion and multi-step sampling (e.g., 30-50 steps) makes real-time application infeasible. - Training-free, Inversion-Free. These methods avoid costly per-image inversion, often relying on short trajectories *[4, 21]*. Differential update strategies, such as FlowEdit *[14]* and InfEdit *[36]*, are stabilized by sample averaging over multiple steps. However, when forced into the one-step limit, this approach collapses, concentrating high energy and variance into a single, unstable transport step, leading to the failures. - Accelerated and Few-Step Editing. Leveraging fast backbones like SDXL-Turbo *[28]*, methods such as TurboEdit *[6]* and InstantEdit *[1, 7]* significantly reduce latency. However, they still require 4-8 steps and often rely on inversion, falling short of true one-step, instant interaction *[29, 35]*. - Training-based One-Step Editing. To achieve true one-step editing, methods like SwiftEdit *[12, 24, 32]* are proposed. SwiftEdit highlights that one-step editing depends on accurate one-step inversion. It achieves this by training a *dedicated inversion network* to predict the noise, enabling a one-step reconstruction and edit. This reliance on extra training, however, sacrifices the model-agnostic, training-free nature that is critical for broad applicability. COT Flow *[38]* uses post-training for one-step transport but is limited to low-resolution 64$\times$64 editing. Our Method. Different from GAN-based editing and multi-step diffusion editors, ChordEdit operates in the challenging training-free, inversion-free, single-step regime. Instead of relying on multi-step differential updates (i.e. InfEdit/ FlowEdit) or trained inversion networks (i.e. SwiftEdit), we introduce a *Chord control field*. This field is constructed directly in the observable residual domain to average and stabilize the high-energy control signal. Paired with a proximal refinement, our method achieves a low-energy, low-variance transport, finally facilitating consistent editing on fast backbones without training or inversion.

## Appendix B From Dynamic Optimal Transport to the Chord Control Field

Standing primitives (from the preliminaries). Given prompts $c_{\mathrm{src}}$ and $c_{\mathrm{tar}}$, we draw the source and target endpoint images as $x_{\mathrm{src}}:=x_{1}\sim p_{1}(x\mid c_{\mathrm{src}}),\qquad x_{\mathrm{tar}}:=x_{0}\sim p_{0}(x\mid c_{\mathrm{tar}}).$ Throughout, $x\in\mathbb{R}^{d}$ denotes the spatial variable and $t\in[0,1]$ is the (diffusion/editing) time, with the convention that $t=1$ corresponds to the source endpoint and $t=0$ to the target endpoint.

### B.1 Definitions used in the derivation

#### (D1) Editing density path.

We denote by $\{\rho_{t}\}_{t\in[0,1]}$ a time-indexed family of densities with boundary conditions $\rho_{1}(\cdot)=p_{1}(\cdot\mid c_{\mathrm{src}}),\qquad\rho_{0}(\cdot)=p_{0}(\cdot\mid c_{\mathrm{tar}}).$ (B.1)

#### (D2) Editing vector field.

The *editing vector field* $u_{t}:\mathbb{R}^{d}\rightarrow\mathbb{R}^{d}$ is the (complete) probability flow that transports $\rho_{1}$ to $\rho_{0}$ via the continuity equation $\partial_{t}\rho_{t}(x)+\nabla\cdot\big{(}\rho_{t}(x)\,u_{t}(x)\big{)}=0\quad\text{for }t\in(0,1).$ (B.2) We emphasize that $u_{t}$ is *not* an additive residual on top of another reference field; it is the unique driver of the editing transport in our formulation.

#### (D3) Observable surrogate of $u_{t}$ at an anchor.

Fix an *anchor* $x_{\tau}$ (in practice we take $x_{\tau}:=x_{\mathrm{src}}$). Let $Q(z,t,c)$ be the model’s observable at noisy state $z$ and time $t$ (e.g., noise/velocity prediction). Let $\mathcal{B}_{t}$ be a time-dependent linear map that converts the model’s units to velocity units, and let $K_{t}(\cdot\mid x_{\tau})$ denote the corruption/noising kernel that produces $z$ conditioned on $x_{\tau}$ at time $t$. Define the observable surrogate $\mathbf{R}(x_{\tau},t)\;:=\;\mathbb{E}_{z\sim K_{t}(\cdot\mid x_{\tau})}\big{[}\;\mathcal{B}_{t}\big{(}Q(z,t,c_{\mathrm{tar}})-Q(z,t,c_{\mathrm{src}})\big{)}\big{]}.$ (B.3)

#### (A1) Local observability (measurement model).

At the anchor and within a short temporal window, the surrogate is an unbiased noisy measurement of the editing field: $\mathbf{R}(x_{\tau},t)\;=\;u_{t}(x_{\tau})\;+\;\varepsilon_{t},\qquad\mathbb{E}[\varepsilon_{t}]=0.$ (B.4)

#### (A2) Short-window local homogeneity.

Fix a small window $[t-\delta,t]$ with $\delta>0$. Within the anchor’s neighborhood, $u_{\xi}(x)\approx u$ is (approximately) constant w.r.t. both $x$ and $\xi\in[t-\delta,t]$; the local mass factor $\rho_{\xi}(x)$ can be absorbed as a (positive) scalar weight.

#### (A3) Recursive energy prior.

The kinetic energy accumulated on $[0,t-\delta]$ induces a quadratic prior around the previous estimate $\hat{u}_{t-\delta}(x_{\tau})$ with weight proportional to the elapsed time $t$. ####

### B.2 Dynamic OT objective with $t$ as progress

The (unregularized) Benamou–Brenier dynamic OT problem directly in the time variable $t$ reads $\min_{\rho,\;u}$ $\int_{0}^{1}\!\!\int\frac{1}{2}\left\|u_{t}(x)\right\|^{2}\rho_{t}(x)\,dx\,dt$ (B.5)
s.t. $\partial_{t}\rho_{t}(x)+\nabla\cdot\left(\rho_{t}(x)\,u_{t}(x)\right)=0,$
$\rho_{1}=p_{1}(\cdot\mid c_{\mathrm{src}}),\;\;\rho_{0}=p_{0}(\cdot\mid c_{\mathrm{tar}}).$ This formulation treats $u_{t}$ as the *complete* field that transports $\rho_{1}$ to $\rho_{0}$; no reference flow is introduced.

### B.3 Local, myopic surrogate of (B.5) and MAP objective

To obtain a causal, single-step estimator of $u_{t}$ at the anchor, we combine (A1)–(A3) over the short window $[t-\delta,t]$ into the following convex quadratic objective: $\Phi_{t}(u;\,x_{\tau})\;=\;t\left\|u\!-\!\hat{u}_{t-\delta}(x_{\tau})\right\|^{2}+\int_{t-\delta}^{t}\!\left\|u\!-\!\mathbf{R}(x_{\tau},\xi)\right\|^{2}d\xi.$ (B.6) The first term encodes the recursive energy prior (A3); the second term enforces local agreement with the measurements (A1) under local homogeneity (A2). All global density factors can be absorbed into the (time) weights without changing the closed form below.

### B.4 Closed-form minimizer on the window

Differentiating (B.6) w.r.t. $u$ and setting the gradient to zero gives $2t\left(u-\hat{u}_{t-\delta}\right)\;+\;2\!\int_{t-\delta}^{t}\!\left(u-\mathbf{R}(x_{\tau},\xi)\right)d\xi\;=\;0,$ (B.7) whence the unique minimizer is $u_{t}^{\star}(x_{\tau})\;=\;\frac{t}{t+\delta}\,\hat{u}_{t-\delta}(x_{\tau})\;+\;\frac{1}{t+\delta}\,\int_{t-\delta}^{t}\mathbf{R}(x_{\tau},\xi)\,d\xi.$ (B.8) Equation (B.8) is exact under (A1)–(A3).

### B.5 Causal first-order approximation (Chord estimator)

For an online single-step implementation, we apply two standard first-order causal approximations on the window $[t-\delta,t]$: $\int_{t-\delta}^{t}\mathbf{R}(x_{\tau},\xi)\,d\xi\;\approx\;\delta\,\mathbf{R}(x_{\tau},t),$ (B.9)
$\hat{u}_{t-\delta}(x_{\tau})\;\approx\;\mathbf{R}(x_{\tau},t-\delta).$ Substituting (B.9) into (B.8) yields the *Chord* estimate used in our implementation: $\hat{u}_{t}(x_{\tau})\;=\;\frac{t\,\mathbf{R}(x_{\tau},t-\delta)\;+\;\delta\,\mathbf{R}(x_{\tau},t)}{t+\delta}.$ (B.10)

#### Remarks on interpretation and accuracy.

(i) By construction, $u_{t}$ (and its estimator $\hat{u}_{t}$) is the *full* editing flow that drives (B.2) from the source boundary $\rho_{1}=p_{1}(\cdot\mid c_{\mathrm{src}})$ to the target boundary $\rho_{0}=p_{0}(\cdot\mid c_{\mathrm{tar}})$ in (B.1). (ii) The approximation error of (B.10) relative to (B.8) is $O(\delta)$ under standard smoothness, while measurement noise enters via (B.4). (iii) If desired, one may replace the scalar time-weights $(t,\delta)$ in (B.6) by density-weighted effective durations without changing the closed-form structure in (B.8)–(B.10).

## Appendix C Unified Comparison-Domain Map and Closed-Form Coefficients

Our framework’s model-agnosticism hinges on a linear, time-dependent map $\mathcal{B}_{t}$, which projects the output $Q$ of any given model into a unified comparison domain $U$ (specifically, the domain of the velocity field $u_{t}$). This section provides the closed-form derivations for $\mathcal{B}_{t}$ under various common model parameterizations.

### C.1 General Formulation

We begin with the general forward noising path, which maps a clean image $x_{0}$ to a noisy state $x_{t}$ using a noise sample $\epsilon\sim\mathcal{N}(0,I)$: $x_{t}=\alpha(t)\,x_{0}+\sigma(t)\,\epsilon.$ (C.1) The corresponding continuous-time velocity (or drift) $u_{t}$ is the time-derivative of this path: $u_{t}:=\dot{x}_{t}=\dot{\alpha}(t)\,x_{0}+\dot{\sigma}(t)\,\epsilon.$ (C.2) Our goal is to find the map $\mathcal{B}_{t}$ such that for any model output $\Delta Q=Q(z_{t},t,c_{\mathrm{tar}})-Q(z_{t},t,c_{\mathrm{src}})$, we have $\mathcal{B}_{t}(\Delta Q)\approx\Delta u_{t}$. We compute this difference using a shared-noise sample $z_{t}$, which implies a fixed $x_{t}$. This ”fixed $x_{t}$” constraint is key, as it implies $\Delta x_{t}=0$: $\Delta(\alpha(t)\,x_{0}+\sigma(t)\,\epsilon)=0\;\Longrightarrow\;\alpha(t)\,\Delta x_{0}+\sigma(t)\,\Delta\epsilon=0.$ (C.3) Assuming $\alpha(t)\neq 0$, this provides a direct linear relationship between the change in the predicted data $\Delta x_{0}$ and the change in the predicted noise $\Delta\epsilon$: $\Delta x_{0}=-(\sigma(t)/\alpha(t))\Delta\epsilon.$ (C.4)

### C.2 Noise-Prediction models

This is the most common parameterization, used by models like SD-Turbo. The model directly predicts the noise sample: $Q(z_{t},t,c)=\hat{\epsilon}_{\theta}(z_{t},t,c)$. We therefore have $\Delta Q=\Delta\hat{\epsilon}$, and we assume $\Delta\hat{\epsilon}\approx\Delta\epsilon$. To find the map $\mathcal{B}_{t}$, we express the velocity difference $\Delta u_{t}$ purely in terms of $\Delta\epsilon$ by substituting the constraint for $\Delta u_{t}$ $=\dot{\alpha}(t)\,\Delta x_{0}+\dot{\sigma}(t)\,\Delta\epsilon$ (C.5)
$=\dot{\alpha}(t)\,\Big{(}-\frac{\sigma(t)}{\alpha(t)}\Delta\epsilon\Big{)}+\dot{\sigma}(t)\,\Delta\epsilon$ (C.6)
$=\Big{(}\dot{\sigma}(t)-\frac{\dot{\alpha}(t)}{\alpha(t)}\sigma(t)\Big{)}\Delta\epsilon.$ (C.7) This gives us a scalar coefficient $A_{t}^{(\epsilon)}$ that defines the map $\mathcal{B}_{t}(\Delta Q)=A_{t}^{(\epsilon)}\Delta Q$: $\boxed{A_{t}^{(\epsilon)}=\dot{\sigma}(t)-\frac{\dot{\alpha}(t)}{\alpha(t)}\,\sigma(t)}.$ (C.8) For the common Variance-Preserving (VP) schedule, where $\alpha(t)^{2}+\sigma(t)^{2}\equiv 1$, we have $2\alpha\dot{\alpha}+2\sigma\dot{\sigma}=0$, which implies $\dot{\sigma}(t)=-(\alpha(t)/\sigma(t))\dot{\alpha}(t)$. Substituting this into Eq. (C.8) yields a simplified form: $A_{t}^{(\epsilon)}$ $=\Big{(}-\frac{\alpha(t)}{\sigma(t)}\dot{\alpha}(t)\Big{)}-\frac{\dot{\alpha}(t)}{\alpha(t)}\sigma(t)$ (C.9)
$=-\frac{\dot{\alpha}(t)}{\alpha(t)\sigma(t)}\big{(}\alpha(t)^{2}+\sigma(t)^{2}\big{)}$ (C.10)
$=-\frac{\dot{\alpha}(t)}{\alpha(t)\sigma(t)}.$ (C.11)
$\boxed{A_{t}^{(\epsilon)}=-\frac{\dot{\alpha}(t)}{\alpha(t)\,\sigma(t)}}.$ (C.12) If the schedule is further parameterized by a continuous-time $\beta(t)$ such that $\alpha(t)=\exp\big{(}-\frac{1}{2}\int_{0}^{t}\beta(s)\,ds\big{)}$, then $\dot{\alpha}(t)=-\frac{1}{2}\beta(t)\alpha(t)$. This gives the final form: $A_{t}^{(\epsilon)}=\frac{\beta(t)}{2\,\sigma(t)}.$ (C.13)

### C.3 Velocity and Flow-Matching models

This is the most direct case, used by models like InstaFlow. The model output is designed to directly predict the velocity: $Q(z_{t},t,c)=u_{\theta}(z_{t},t,c)\approx u_{t}$. Therefore, the output difference $\Delta Q$ is already in the target comparison domain, and the map $\mathcal{B}_{t}$ is simply the identity: $\boxed{\mathbf{R}(x_{\tau},t)=\mathbb{E}_{z\sim K_{t}(\cdot|x_{\tau})}[\Delta u_{\theta}(z,t)],\qquad\mathcal{B}_{t}\equiv I}.$ (C.14)

### C.4 Other Common Parameterizations

We can derive coefficients for $x_{0}$-prediction and $v$-prediction models using the same principles, assuming a VP schedule for simplicity.

#### $x_{0}$-Prediction

Here, $Q=\hat{x}_{0}$, so $\Delta Q=\Delta\hat{x}_{0}\approx\Delta x_{0}$. We map $\Delta x_{0}$ to $\Delta u_{t}$ using the constraint $\Delta\epsilon=-(\alpha(t)/\sigma(t))\Delta x_{0}$: $\Delta u_{t}$ $=\dot{\alpha}(t)\,\Delta x_{0}+\dot{\sigma}(t)\,\Delta\epsilon$ (C.15)
$=\dot{\alpha}(t)\,\Delta x_{0}+\dot{\sigma}(t)\,\Big{(}-\frac{\alpha(t)}{\sigma(t)}\Delta x_{0}\Big{)}$ (C.16)
$=\Big{(}\dot{\alpha}(t)-\frac{\dot{\sigma}(t)\alpha(t)}{\sigma(t)}\Big{)}\Delta x_{0}.$ (C.17) Using the VP relations $\dot{\sigma}=-(\alpha/\sigma)\dot{\alpha}$ and $\alpha^{2}+\sigma^{2}=1$: $\Delta u_{t}$ $=\Big{(}\dot{\alpha}(t)-\frac{(-\alpha(t)/\sigma(t))\dot{\alpha}(t)\,\alpha(t)}{\sigma(t)}\Big{)}\Delta x_{0}$ (C.18)
$=\Big{(}\dot{\alpha}(t)+\frac{\alpha(t)^{2}\dot{\alpha}(t)}{\sigma(t)^{2}}\Big{)}\Delta x_{0}$ (C.19)
$=\dot{\alpha}(t)\,\Big{(}\frac{\sigma(t)^{2}+\alpha(t)^{2}}{\sigma(t)^{2}}\Big{)}\Delta x_{0}.$ (C.20) This yields the map $\mathcal{B}_{t}(\Delta Q)=A_{t}^{(x_{0})}\Delta Q$: $A_{t}^{(x_{0})}=\boxed{\frac{\dot{\alpha}(t)}{\sigma(t)^{2}}}.$ (C.21) #### $v$-Prediction Here, $Q=\hat{v}$, where $v:=\alpha\epsilon-\sigma x_{0}$. Under a VP schedule, the difference $\Delta v$ relates to $\Delta\epsilon$ as: $\Delta v$ $=\alpha\Delta\epsilon-\sigma\Delta x_{0}$ (C.22)
$=\alpha\Delta\epsilon-\sigma\Big{(}-\frac{\sigma}{\alpha}\Delta\epsilon\Big{)}$ (C.23)
$=\Big{(}\frac{\alpha^{2}+\sigma^{2}}{\alpha}\Big{)}\Delta\epsilon=\frac{1}{\alpha}\Delta\epsilon.$ (C.24) Thus, $\Delta\epsilon=\alpha\Delta v$. We map $\Delta v$ to $\Delta u_{t}$ using the coefficient from Eq. (C.12): $\Delta u_{t}=A_{t}^{(\epsilon)}\Delta\epsilon=\Big{(}-\frac{\dot{\alpha}(t)}{\alpha(t)\sigma(t)}\Big{)}(\alpha(t)\Delta v).$ (C.25) This gives the map $\mathcal{B}_{t}(\Delta Q)=A_{t}^{(v)}\Delta Q$: $A_{t}^{(v)}=\boxed{-\frac{\dot{\alpha}(t)}{\sigma(t)}}.$ (C.26)

#### Score-to-drift

If we interpret $u_{t}$ as the drift of the reverse-time SDE associated with the VP schedule, then score-based generative models parameterize this drift by predicting a score field $s_{\theta}(x_{t},t)\approx\nabla_{x}\log p_{t}(x_{t})$ and converting it to a drift via a scalar time-dependent factor. For a VP forward SDE with noise-rate schedule $\beta(t)$, the reverse dynamics can be written as $dx_{t}=\Big{(}f_{t}(x_{t})+\beta(t)\,s_{\theta}(x_{t},t)\Big{)}\,dt+\sqrt{\beta(t)}\,dW_{t},$ (C.27) where $f_{t}$ collects the parts of the drift that do not depend on the learned score and $\beta(t)$ is the same schedule as in the VP path. For a fixed noisy state $x_{t}$ the change in drift between two conditioning signals is therefore $\Delta u_{t}=\beta(t)\,\Delta s_{\theta}(x_{t},t).$ (C.28) Thus these models fit our template with $Q=\hat{s}$ and $\Delta Q\approx\Delta s_{\theta}$, and the map $\mathcal{B}_{t}$ is again time-only: $\mathcal{B}_{t}(\Delta Q)=A_{t}^{(\text{score})}\,\Delta Q,\qquad A_{t}^{(\text{score})}=\boxed{\beta(t)}.$ (C.29) In particular, no dependence on $x_{t}$ appears in $A_{t}^{(\text{score})}$ beyond the scalar schedule $\beta(t)$.

##### Consistency models

Consistency models operate on the probability-flow ODE of an underlying diffusion process and learn a “consistency function” $f_{\theta}(z_{t},t)$ that maps any point $z_{t}$ on an ODE trajectory back to its origin $x_{0}$ *[31]*. Under the parameterization in Eq. (C.1), this means we can simply interpret the model output as an $x_{0}$-prediction, $Q=\hat{x}_{0}=f_{\theta}(z_{t},t),\qquad\Delta Q\approx\Delta x_{0}.$ (C.30) Therefore the same derivation as in the $x_{0}$-prediction case applies, and we can reuse the coefficient $A_{t}^{(x_{0})}=\hat{\alpha}(t)/\sigma(t)^{2}$: $\Delta u_{t}=A_{t}^{(x_{0})}\,\Delta x_{0}=\Big{(}\frac{\hat{\alpha}(t)}{\sigma(t)^{2}}\Big{)}\Delta x_{0}.$ (C.31) Again, the dependence on the particular model enters only through $\Delta Q$; the map $\mathcal{B}_{t}$ itself remains a linear, time-only scaling.

### C.5 Implementation and Numerical Stability

In a practical implementation, the continuous-time derivatives $\hat{\alpha}(t)$ and $\hat{\sigma}(t)$ are approximated using first-order finite differences, e.g., $\hat{\alpha}(t)\approx(\alpha(t)-\alpha(t-\delta))/\delta$. A critical consideration is that the maps involving $\alpha(t)$ in the denominator (e.g., $A_{t}^{(s)}$) become numerically unstable as $\alpha(t)\to 0$, i.e., at $t\approx 1$. Our ChordEdit method queries the field at times $t$ and $t-\delta$ (e.g., $t=0.90,\delta=0.15$), which are bounded away from $t=1$, ensuring $\alpha(t)$ is non-negligible and the map $\mathcal{B}_{t}$ is well-conditioned.

## Appendix D Energy Contraction Property of the Chord Control Field

In this section, we provide the formal justification for the low-energy property of the Chord Control Field. We first demonstrate that the chord estimator, as a form of temporal smoothing, acts as an $L^{2}$-energy contraction on the underlying observable proxy field. We then show how this leads to the pointwise energy bound presented in the main text. We begin by formalizing the chord field $\hat{u}$ as a generalized temporal smoothing operation on the observable proxy field $\mathbf{R}$. The specific estimator derived in Eq. (D.7) is one such example. Let the time-dependent proxy field for a fixed anchor $x_{\tau}$ be denoted $\mathbf{R}(t):=\mathbf{R}(x_{\tau},t)$. We define the corresponding chord field $\hat{u}(t):=\hat{u}_{t}(x_{\tau})$ via a causal convolution with a smoothing kernel $K_{\delta}(s)$: $\hat{u}(t)=(K_{\delta}*\mathbf{R})(t):=\int_{-\infty}^{\infty}K_{\delta}(s)\mathbf{R}(t-s)\,ds.$ (D.1) To match the derivation in Sec. B, this kernel $K_{\delta}$ is assumed to be non-negative ($K_{\delta}(s)\geq 0$), have unit mass ($\int K_{\delta}(s)\,ds=1$), and be causal (e.g., $\operatorname{supp}(K_{\delta})\subset[0,\delta]$ for the integral form in Eq. (D.7), or a discrete recursive form). This frames $\hat{u}(t)$ as a weighted average, or expectation, of the recent history of $\mathbf{R}$.

###### Proposition D.1 ($L^{2}$-Energy Contraction).

Let the observable proxy field $\mathbf{R}(t)$ be in $L^{2}([0,1];\mathbb{R}^{d})$, and let the chord field $\hat{u}(t)$ be generated by convolution with any non-negative, unit-mass kernel $K_{\delta}$ as defined above. The total temporal kinetic energy of the chord field is strictly less than or equal to that of the proxy field: $\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt\leq\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt.$ (D.2) Furthermore, the inequality is *strict* if $K_{\delta}$ is not a Dirac delta function (i.e., it performs non-trivial averaging) and $\mathbf{R}(t)$ is not almost-everywhere constant on $[0,1]$.

###### Proof.

The proof relies on the strict convexity of the squared $\ell_{2}$-norm and Jensen’s inequality. 1. Pointwise Jensen’s Inequality. For any fixed time $t$, we recognize $\hat{u}(t)$ as the expectation of a vector-valued random variable $Z_{s}:=\mathbf{R}(t-s)$, where the probability measure is $d\mathbb{P}(s)=K_{\delta}(s)\,ds$. $\hat{u}(t)=\int_{\mathbb{R}}\mathbf{R}(t-s)K_{\delta}(s)\,ds=\mathbb{E}_{s\sim K_{\delta}}[\mathbf{R}(t-s)].$ (D.3) Let $\varphi(z)=\|z\|^{2}$. This function is strictly convex on $\mathbb{R}^{d}$. By Jensen’s inequality: $\|\hat{u}(t)\|^{2}=\varphi(\mathbb{E}[Z_{s}])\leq\mathbb{E}[\varphi(Z_{s})]=\int_{\mathbb{R}}\|\mathbf{R}(t-s)\|^{2}K_{\delta}(s)\,ds.$ (D.4) Equality holds if and only if the random variable $Z_{s}$ is almost-everywhere constant, i.e., $\mathbf{R}(t-s)$ is constant for $s$ in the support of $K_{\delta}$. 2. Integration and Fubini’s Theorem. We integrate this pointwise inequality over the time interval $t\in[0,1]$. For simplicity, we can consider all functions to be zero-padded outside $[0,1]$ and integrate over $\mathbb{R}$.

$\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt$ $\leq\int_{\mathbb{R}}\left(\int_{\mathbb{R}}\|\mathbf{R}(t-s)\|^{2}K_{\delta}(s)\,ds\right)\,dt$
$=\int_{\mathbb{R}}K_{\delta}(s)\left(\int_{\mathbb{R}}\|\mathbf{R}(t-s)\|^{2}\,dt\right)\,ds$ where we have exchanged the order of integration by Tonelli’s theorem (as the integrand is non-negative). By substituting $\tau=t-s$ (a simple shift), the inner integral becomes $\int_{\mathbb{R}}\|\mathbf{R}(\tau)\|^{2}\,d\tau=\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt$. $\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt$ $\leq\int_{\mathbb{R}}K_{\delta}(s)\left(\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt\right)\,ds$
$=\left(\int_{\mathbb{R}}K_{\delta}(s)\,ds\right)\left(\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt\right).$ Since the kernel $K_{\delta}$ has unit mass ($\int K_{\delta}(s)\,ds=1$), we arrive at the desired result: $\int_{0}^{1}\|\hat{u}(t)\|^{2}\,dt\leq\int_{0}^{1}\|\mathbf{R}(t)\|^{2}\,dt.$ (D.5) 3. Strict Inequality. The inequality is strict if the pointwise Jensen inequality in Eq. (D.4) is strict on a set of $t$ with positive measure. This occurs if $\mathbf{R}(t-s)$ is not constant w.r.t. $s$ on the support of $K_{\delta}$. If $K_{\delta}$ is not a Dirac delta (i.e., its support has positive measure) and $\mathbf{R}(t)$ is not almost-everywhere constant, this condition will be met, guaranteeing a strict reduction in total energy. ∎

###### Remark D.2 (Contraction of Benamou–Brenier Energy).

This proposition extends directly to the full Benamou–Brenier energy functional. The proof above applies pointwise for every $x\in\mathbb{R}^{d}$. $\int_{0}^{1}\frac{1}{2}\|\hat{u}(x,t)\|^{2}\,dt\leq\int_{0}^{1}\frac{1}{2}\|\mathbf{R}(x,t)\|^{2}\,dt.$ (D.6) We can then multiply by the non-negative density $\rho_{t}(x)$ and integrate over $x$: $\mathcal{E}[\hat{u};\rho]$ $=\int_{0}^{1}\int\frac{1}{2}\|\hat{u}(x,t)\|^{2}\rho_{t}(x)\,dx\,dt$
$\leq\int_{0}^{1}\int\frac{1}{2}\|\mathbf{R}(x,t)\|^{2}\rho_{t}(x)\,dx\,dt=\mathcal{E}[\mathbf{R};\rho].$ Thus, the Chord Control Field $\hat{u}$ generates a dynamic flow with strictly lower (or equal) kinetic energy than the naive proxy field $\mathbf{R}$. This general $L^{2}$-contraction property is instantiated in our specific estimator. The general minimizer from Eq. (D.7) is a convex combination of the prior $\hat{u}_{t-\delta}$ and the observations $\mathbf{R}(\xi)$ over the window.

###### Corollary D.3 (Pointwise Energy Bound).

The Chord Control Field estimator $\hat{u}_{t}(x_{\tau})$ from the general solution $\hat{u}_{t}(x_{\tau})=\frac{W_{t}\,\hat{u}_{t-\delta}(x_{\tau})+\int_{t-\delta}^{t}\mathbf{R}(x_{\tau},\xi)\,d\xi}{W_{t}+\delta I}$ (D.7) (assuming $W_{t}$ is a scalar multiple of identity, $W_{t}=w_{t}I$) satisfies the pointwise energy bound: $\|\hat{u}_{t}(x_{\tau})\|^{2}\leq\frac{w_{t}\,\|\hat{u}_{t-\delta}(x_{\tau})\|^{2}+\int_{t-\delta}^{t}\|\mathbf{R}(x_{\tau},\xi)\|^{2}\,d\xi}{w_{t}+\delta}.$ (D.8) Furthermore, applying the first-order approximations from the main text (namely $w_{t}=t$, $\hat{u}_{t-\delta}(x_{\tau})\approx\mathbf{R}(x_{\tau},t-\delta)$, and $\int_{t-\delta}^{t}\mathbf{R}(\cdot,\xi)d\xi\approx\delta\mathbf{R}(\cdot,t)$) yields the final bound: $\|\hat{u}_{t}(x_{\tau})\|^{2}\leq\frac{t\,\|\mathbf{R}(x_{\tau},t-\delta)\|^{2}+\delta\,\|\mathbf{R}(x_{\tau},t)\|^{2}}{t+\delta}.$ (D.9)

###### Proof.

The estimator $\hat{u}_{t}(x_{\tau})$ is a convex combination (a weighted average) of the vectors $\{\hat{u}_{t-\delta}(x_{\tau})\}\cup\{\mathbf{R}(x_{\tau},\xi)\}_{\xi\in[t-\delta,t]}$. The first inequality follows directly from applying Jensen’s inequality to the strictly convex function $\varphi(z)=\|z\|^{2}$. The second inequality is a direct application of the same principle to the final approximated estimator $\hat{u}_{t}(x_{\tau})=\frac{t}{t+\delta}\mathbf{R}(x_{\tau},t-\delta)+\frac{\delta}{t+\delta}\mathbf{R}(x_{\tau},t)$, which is a convex combination of the two endpoint proxy fields. ∎

###### Lemma D.4 (Local truncation error of explicit Euler under a edit control field).

Consider the ODE over one step $[t_{n},t_{n+1}]$ with $t_{n+1}=t_{n}+h$, $\dot{x}(t)=u(x(t),t),\quad x(t)\in\mathbb{R}^{d}.$ (D.10) Assume there exists a set $\mathcal{U}\subset\mathbb{R}^{d}\times[t_{n},t_{n+1}]$ that contains the exact trajectory and on which $\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})},\;\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})},\;\|u\|_{L^{\infty}(\mathcal{U})}\;<\;\infty.$ (D.11) Let the one–step local truncation error be $\tau_{n+1}\;:=\;x(t_{n+1})-\big{(}x(t_{n})+h\,f(x(t_{n}),t_{n})\big{)}.$ (D.12) Then $\|\tau_{n+1}\|\;\leq\;\frac{h^{2}}{2}\,M_{f},$ (D.13) where $M_{f}\;:=\;\sup_{(x,t)\in\mathcal{U}}\big{\|}\,\partial_{t}f(x,t)+\partial_{x}f(x,t)\,f(x,t)\,\big{\|}.$ (D.14) In particular, since $f=u$, $M_{f}\;\leq\;\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\,\|u\|_{L^{\infty}(\mathcal{U})}.$ (D.15) Proof. By the variation-of-constants formula, $x(t_{n+1})\ =\ x(t_{n})+\int_{t_{n}}^{t_{n+1}}f\big{(}x(s),s\big{)}\,ds.$ (D.16) Using the chain rule and $\dot{x}(s)=f(x(s),s)$, $\frac{d}{ds}f\big{(}x(s),s\big{)}$ $=\partial_{t}f\big{(}x(s),s\big{)}+\partial_{x}f\big{(}x(s),s\big{)}\,\dot{x}(s)$
$=\partial_{t}f\big{(}x(s),s\big{)}+\partial_{x}f\big{(}x(s),s\big{)}\,f\big{(}x(s),s\big{)}.$ (D.17) Integrating (D.17) from $t_{n}$ to $s\in[t_{n},t_{n+1}]$ gives $f\big{(}x(s),s\big{)}=f\big{(}x(t_{n}),t_{n}\big{)}+\int_{t_{n}}^{s}\big{(}\partial_{t}f+\partial_{x}f\,f\big{)}\big{(}x(r),r\big{)}\,dr.$ (D.18) Insert (D.18) into (D.16) and subtract the explicit Euler update: $\tau_{n+1}$ $=\int_{t_{n}}^{t_{n+1}}\!\!\Big{(}f\big{(}x(s),s\big{)}-f\big{(}x(t_{n}),t_{n}\big{)}\Big{)}\,ds$ (D.19)
$=\int_{t_{n}}^{t_{n+1}}\!\!\int_{t_{n}}^{s}\big{(}\partial_{t}f+\partial_{x}f\,f\big{)}\big{(}x(r),r\big{)}\,dr\,ds.$

Taking norms and using the definition of $M_{f}$, $\|\tau_{n+1}\|$ $\leq\int_{t_{n}}^{t_{n+1}}\!\!\int_{t_{n}}^{s}\big{\|}\big{(}\partial_{t}f+\partial_{x}f\,f\big{)}\big{(}x(r),r\big{)}\big{\|}\,dr\,ds$ (D.20)
$\leq\int_{t_{n}}^{t_{n+1}}\!\!\int_{t_{n}}^{s}M_{f}\,dr\,ds=\frac{h^{2}}{2}\,M_{f},$ which proves (D.13). Since $f=u$, we directly have $\big{\|}\partial_{t}f+\partial_{x}f\,f\big{\|}\,\leq\,\|\partial_{t}u\|+\|\partial_{x}u\|\,\|u\|,$ (D.21) from which (D.15) follows by taking the supremum over $\mathcal{U}$. ∎

###### Proposition D.5 (Consistency bound for the chord control field).

Let $f_{\text{nai}}(x,t)$ $=\mathbf{R}(x,t),$ (D.22)
$f_{\text{cho}}(x,t)$ $=(K_{\delta}*\mathbf{R})(x,t),$ where the convolution acts only in time,

$(K_{\delta}*\mathbf{R})(x,t)\ =\ \int_{\mathbb{R}}K_{\delta}(t-s)\,\mathbf{R}(x,s)\,ds,$ (D.23) with a nonnegative kernel $K_{\delta}\in L^{1}(\mathbb{R})$ satisfying $\int_{\mathbb{R}}K_{\delta}(s)\,ds=1$. Assume there exists a set $\mathcal{U}\subset\mathbb{R}^{d}\times[t_{n},t_{n+1}]$ that contains the exact trajectory over one step and on which $\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})},\,\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\,<\,\infty,$ (D.24)
$\|\partial_{t}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},\,\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},\,\|\mathbf{R}\|_{L^{\infty}(\mathcal{U})}\,<\,\infty.$ Define the computable consistency proxy for $f=u$ by $\mathcal{C}(u;\mathcal{U}):=\|\partial_{t}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\,\|u\|_{L^{\infty}(\mathcal{U})}.$ (D.25) Then the chord control field does not increase the consistency bound: $\mathcal{C}(K_{\delta}*\mathbf{R};\mathcal{U})\ \leq\ \mathcal{C}(\mathbf{R};\mathcal{U}).$ (D.26) Consequently, the local truncation error constant $M_{f}$ from Lemma D.4 satisfies $M_{f_{\text{cho}}}\leq\mathcal{C}(K_{\delta}*\mathbf{R};\mathcal{U})\leq\mathcal{C}(\mathbf{R};\mathcal{U}).$ (D.27) and hence the explicit Euler local truncation error admits the bound $\|\tau_{n+1}^{\text{ehm}}\|\ \leq\ \frac{h^{2}}{2}\,\mathcal{C}(K_{\delta}*\mathbf{R};\,\mathcal{U})\ \leq\ \frac{h^{2}}{2}\,\mathcal{C}(\mathbf{R};\,\mathcal{U})\,.$ (D.28)

###### Proof.

Since the convolution acts only in time and $K_{\delta}$ does not depend on $x$, the spatial and temporal derivatives commute with convolution: $\partial_{t}(K_{\delta}*\mathbf{R})\ =K_{\delta}*(\partial_{t}\mathbf{R}),\qquad\partial_{x}(K_{\delta}*\mathbf{R})\ =K_{\delta}*(\partial_{x}\mathbf{R}).$ (D.29) By Young’s $L^{1}$–$L^{\infty}$ inequality with $\|K_{\delta}\|_{L^{1}}=1$, $\|K_{\delta}*Z\|_{L^{\infty}(\mathcal{U})}\,\leq\,\|Z\|_{L^{\infty}(\mathcal{U})},\qquad Z\in\{\mathbf{R},\,\partial_{t}\mathbf{R},\,\partial_{x}\mathbf{R}\}.$ (D.30)

Apply (D.29)–(D.30) termwise in (D.25) with $u=K_{\delta}*\mathbf{R}$ to obtain $\|\partial_{t}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})}$ $\leq\|\partial_{t}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},$
$\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})}$ $\leq\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},$ (D.31)
$\|K_{\delta}*\mathbf{R}\|_{L^{\infty}(\mathcal{U})}$ $\leq\|\mathbf{R}\|_{L^{\infty}(\mathcal{U})}.$ Substituting (D.31) into (D.25) yields (D.26). For the connection to the local truncation error, recall from Lemma D.4 that $M_{f}\ =\ \sup_{(x,t)\in\mathcal{U}}\big{\|}\,\partial_{t}f(x,t)+\partial_{x}f(x,t)\,f(x,t)\,\big{\|}\,\leq\,\mathcal{C}(u;\mathcal{U}),$ (D.32) with $f=u$. Taking $u=\mathbf{R}$ and $u=K_{\delta}*\mathbf{R}$ gives (D.27), which in turn implies (D.28) via Lemma D.4. ∎

###### Theorem D.6 (Global $O(h)$ convergence; chord has smaller constants).

Let $t_{n}=t_{0}+nh$ and consider explicit Euler $x_{n+1}=x_{n}+h\,u(x_{n},t_{n}).$ (D.33) where $u\in\{\mathbf{R},\,K_{\delta}*\mathbf{R}\}$ and $K_{\delta}$ is the time–only kernel from Proposition D.5. Assume there is $\mathcal{U}_{T}$ containing the exact and numerical trajectories on $[t_{0},T]$ such that $\|\partial_{x}u\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\partial_{t}u\|_{L^{\infty}(\mathcal{U}_{T})},$
$\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\partial_{t}\mathbf{R}\|_{L^{\infty}(\mathcal{U}_{T})},\ \|\mathbf{R}\|_{L^{\infty}(\mathcal{U}_{T})}<\infty.$ (D.34) Define $L_{u}:=\|\partial_{x}u\|_{L^{\infty}(\mathcal{U}_{T})},$
$M_{u}:=\sup_{(x,t)\in\mathcal{U}_{T}}\big{\|}\partial_{t}u+\partial_{x}u\,u\,\big{\|}.$ (D.35) Then for $e_{n}^{u}:=\|x^{u}(t_{n})-x_{n}^{u}\|$ and all $0\leq n\leq N$, $e_{n}^{u}\ \leq\ \frac{h\,M_{u}}{2L_{u}}\Big{(}\exp(L_{u}\,t_{n})-1\Big{)},$ (D.36) with the convention $e_{n}^{u}\leq\frac{h\,t_{n}}{2}M_{u}$ when $L_{u}=0$. Moreover, $L_{f_{\mathrm{cho}}}\leq L_{f_{\mathrm{nai}}},\qquad M_{f_{\mathrm{cho}}}\leq M_{f_{\mathrm{nai}}},$ (D.37) hence at $t_{N}=T$ there exist $\,\mathsf{C}_{\mathrm{cho}}\leq\mathsf{C}_{\mathrm{nai}}$ independent of $h$ such that $e_{N}^{\mathrm{cho}}\leq\mathsf{C}_{\mathrm{cho}}\,h,\qquad e_{N}^{\mathrm{nai}}\leq\mathsf{C}_{\mathrm{nai}}\,h.$ (D.38)

###### Proof.

Fix $u$ and write $L=\|\partial_{x}f\|_{L^{\infty}}$, $M=M_{u}$. By Lemma D.4, $e_{n+1}^{u}\leq(1+hL)\,e_{n}^{u}+\frac{h^{2}}{2}M.$ (D.39)

Discrete Grönwall gives $e_{n}^{u}\leq\frac{hM}{2}\frac{(1+hL)^{n}-1}{hL}\leq\frac{hM}{2L}\big{(}\exp(Lt_{n})-1\big{)},$ (D.40) which is (D.36). For the comparison, time–only convolution commutes with $\partial_{t},\partial_{x}$ and is $L^{1}$–$L^{\infty}$ nonexpansive, so $\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{\infty}\leq\|\partial_{x}\mathbf{R}\|_{\infty},\quad\|K_{\delta}*\mathbf{R}\|_{\infty}\leq\|\mathbf{R}\|_{\infty},$ (D.41)
$\|\partial_{t}(K_{\delta}*\mathbf{R})\|_{\infty}\leq\|\partial_{t}\mathbf{R}\|_{\infty}.$ Hence $L_{f_{\mathrm{cho}}}\leq L_{f_{\mathrm{nai}}}$ and, by Proposition D.5, $M_{f_{\mathrm{cho}}}\leq M_{f_{\mathrm{nai}}}$, proving (D.37) and (D.38). ∎

###### Remark D.7 (Conclusion of Theorem D.6).

The proof establishes the standard $O(h)$ global convergence of the explicit Euler method via the error recurrence (Eq. (D.39)), the local error bound (Lemma D.4), and the discrete Grönwall inequality. The key insight is that the global error constant $C(f)$ is smaller for the chord control. This is because the chord field’s time derivative $\partial_{t}f_{\mathrm{cho}}$ exhibits $L^{\infty}$ contraction (smoothing) via convolution (Proposition D.5), and its field magnitude $f_{\mathrm{cho}}$ does not increase. This directly reduces the consistency constant, guaranteeing a smaller global error bound for the same step size $h$. Theorem D.6 established that the global $O(h)$ convergence error is governed by the consistency constant $C(f)$, and that $C(f_{\mathrm{cho}})\leq C(f_{\mathrm{nai}})$. This implies that for the same step size $h$, the global error of the chord-controlled path is bounded by that of the naive path, Global Error${}^{\mathrm{cho}}\leq$ Global Error${}^{\mathrm{nai}}$.

###### Corollary D.8 (BIBO boundedness under $f=u$).

Assume the editing field $u$ has at most linear growth, e.g., $\|u(x,t)\|\leq\beta\|x\|+b$ for all $(x,t)$ in the domain of interest. Then the one–step explicit Euler update $x_{n+1}=x_{n}+h\,u(x_{n},t_{n})$ satisfies $\|x_{n+1}\|\leq(1+h\beta)\|x_{n}\|+h\,b.$ (D.42) Moreover, if only the trivial bound is desired (without growth assumptions), $\|x_{n+1}\|\leq\|x_{n}\|+h\,\|u(x_{n},t_{n})\|.$ (D.43)

## Appendix E Gap to the Optimal Control Field

We now analyze the gap between our estimators and the ”true” optimal control $u^{\star}$. We interpret $u^{\star}$ as the solution that minimizes the Benamou–Brenier energy under the controlled continuity equation: $\partial_{t}\rho_{t}+\nabla\cdot\big{(}\rho_{t}\,u\big{)}=0.$ (E.1) The following theorem frames $\mathbf{R}(t)$ as a noisy observation of $u^{\star}(t)$ and shows that the Chord estimator $\hat{u}(t)$ acts as a risk-reducing smoother.

###### Theorem E.1 (Risk Reduction via Kernel Smoothing).

Let the true optimal control $u^{\star}:\mathbb{R}\to\mathbb{R}^{d}$ be $C^{2}$ (twice continuously differentiable). We observe the proxy field $\mathbf{R}(t)=u^{\star}(t)+\eta(t),$ (E.2) where the noise process $\eta(t)$ satisfies: - Zero-mean: $\mathbb{E}[\eta(t)]=0$ for all $t$. - Uncorrelated: $\mathbb{E}[\eta(s)\eta(r)^{\top}]=0$ for almost every $s\neq r$. - Bounded variance: $\mathbb{E}[\|\eta(t)\|^{2}]=\sigma^{2}(t)\leq\bar{\sigma}^{2}<\infty$. Let $K$ be a non-negative, unit-mass, second-order kernel, i.e., $\int K(s)ds=1$, $\int sK(s)ds=0$. Define the kernel family $K_{\delta}(s)=\frac{1}{\delta}K(\frac{s}{\delta})$ for a bandwidth $\delta>0$, and the chord estimator $\hat{u}(t)=(K_{\delta}*\mathbf{R})(t)=\int K_{\delta}(s)\mathbf{R}(t-s)\,ds.$ (E.3) Then, the Mean Squared Error (Risk) of the chord estimator at time $t$ is bounded by:

$\boxed{\mathbb{E}[\|\hat{u}(t)-u^{\star}(t)\|^{2}]\leq\underbrace{c_{1}\delta^{4}\|u^{\star\prime\prime}\|_{\infty}^{2}}_{\text{Bias}^{2}}+\underbrace{\|K_{\delta}\|_{L^{2}}^{2}\sigma^{2}(t)}_{\text{Variance}}},$ (E.4) where $c_{1}=\frac{1}{4}m_{2}(K)^{2}$ and $m_{2}(K)=\int s^{2}K(s)ds$. In contrast, the risk of the naive estimator $\mathbf{R}(t)$ is $\mathbb{E}[\|\mathbf{R}(t)-u^{\star}(t)\|^{2}]=\sigma^{2}(t)$. For a non-degenerate kernel, choosing an appropriate $\delta$ (see Remark E.3) ensures the chord estimator achieves a strictly lower risk. Remark E.2 (Causal (One-Sided) Kernels). The assumption $\int sK(s)ds=0$ (a second-order kernel) requires $K$ to be symmetric, which is non-causal. If we enforce a causal, non-negative kernel (e.g., $\mathrm{supp}(K)\subset[0,1]$ as in our derivation), then $m_{1}(K)=\int sK(s)ds>0$. The Taylor expansion (Step 2 in the proof) will be dominated by the first-order term, yielding a bias of $O(\delta)$ and a squared bias of $O(\delta^{2})$. The risk bound becomes $O(\delta^{2})+O(\delta^{-1})\sigma^{2}(t)$, but the conclusion of risk reduction still holds.

###### Proof.

We decompose the Mean Squared Error (Risk) into its squared bias and variance components. $\mathbb{E}[\|\hat{u}(t)-u^{\star}(t)\|^{2}]$ $=\underbrace{\|\mathbb{E}[\hat{u}(t)]-u^{\star}(t)\|^{2}}_{\text{Bias}^{2}}$ (A)
$+\underbrace{\mathbb{E}[\|\hat{u}(t)-\mathbb{E}[\hat{u}(t)]\|^{2}]}_{\text{Variance}}.$

### 1. Bound on the Bias Term

By the linearity of expectation and convolution, and using (N1) ($\mathbb{E}[\eta(t)]=0$), the expected value of the estimator is: $\mathbb{E}[\hat{u}(t)]$ $=\mathbb{E}[(K_{\delta}*(u^{\star}+\eta))(t)]$ (E.5)
$=(K_{\delta}*u^{\star})(t)+(K_{\delta}*\mathbb{E}[\eta])(t)$
$=(K_{\delta}*u^{\star})(t).$ The bias is the difference between this expectation and the true value: $\mathrm{Bias}(t)=(K_{\delta}*u^{\star})(t)-u^{\star}(t)=\int K_{\delta}(s)\big{(}u^{\star}(t-s)-u^{\star}(t)\big{)}\,ds.$ (E.6) We apply a second-order Taylor expansion to $u^{\star}(t-s)$ around $s=0$: $u^{\star}(t-s)=u^{\star}(t)-su^{\star\prime}(t)+\frac{s^{2}}{2}u^{\star\prime\prime}(t-\theta_{s}s),\quad\theta_{s}\in(0,1).$ (E.7) Substituting this into the bias integral: $\mathrm{Bias}(t)$ $=\int K_{\delta}(s)\left(-su^{\star\prime}(t)+\frac{s^{2}}{2}u^{\star\prime\prime}(\dots)\right)\,ds$
$=-u^{\star\prime}(t)\underbrace{\int sK_{\delta}(s)\,ds}_{=0\text{ (2nd-order)}}+\frac{1}{2}\int s^{2}K_{\delta}(s)u^{\star\prime\prime}(\dots)\,ds.$ The first term vanishes due to the second-order kernel assumption. We bound the remainder: $\|\mathrm{Bias}(t)\|$ $\leq\frac{1}{2}\int s^{2}K_{\delta}(s)\|u^{\star\prime\prime}(t-\theta_{s}s)\|\,ds$
$\leq\frac{1}{2}\|u^{\star\prime\prime}\|_{\infty}\int s^{2}K_{\delta}(s)\,ds.$ Since $\int s^{2}K_{\delta}(s)ds=\int s^{2}\frac{1}{\delta}K(\frac{s}{\delta})ds=\delta^{2}\int u^{2}K(u)du=\delta^{2}m_{2}(K)$, $\|\mathrm{Bias}(t)\|$ $\leq\frac{1}{2}m_{2}(K)\delta^{2}\|u^{\star\prime\prime}\|_{\infty}.$ Squaring this gives the bound on the first term of (A): $\|\mathrm{Bias}(t)\|^{2}\leq\frac{1}{4}m_{2}(K)^{2}\delta^{4}\|u^{\star\prime\prime}\|^{2}_{\infty}.$ (B)

### 2. Bound on the Variance Term

The variance term is the expected norm of the centered estimator $\zeta(t)$: $\zeta(t)=\hat{u}(t)-\mathbb{E}[\hat{u}(t)]=(K_{\delta}*\eta)(t)=\int K_{\delta}(s)\eta(t-s)\,ds.$ (E.8) We write the squared norm as an inner product and apply Fubini’s theorem: $\mathrm{Var}(t)$ $=\mathbb{E}[\langle\zeta(t),\zeta(t)\rangle]$
$=\mathbb{E}\left[\left\langle\int K_{\delta}(s)\eta(t-s)ds,\int K_{\delta}(r)\eta(t-r)dr\right\rangle\right]$
$=\iint K_{\delta}(s)K_{\delta}(r)\mathbb{E}[\langle\eta(t-s),\eta(t-r)\rangle]\,ds\,dr.$ By assumption (N2), the noise is uncorrelated, so the cross-terms where $s\neq r$ (or $t-s\neq t-r$) have zero expectation (a.e.). The integral collapses to the diagonal $s=r$: $\mathrm{Var}(t)$ $=\int K_{\delta}(s)^{2}\mathbb{E}[\|\eta(t-s)\|^{2}]\,ds$
$=\int K_{\delta}(s)^{2}\sigma^{2}(t-s)\,ds.$ Bounding the local variance by the value at $t$ (or by $\sup\sigma^{2}$): $\mathrm{Var}(t)\leq\sigma^{2}(t)\int K_{\delta}(s)^{2}\,ds=\sigma^{2}(t)\|K_{\delta}\|^{2}_{L^{2}}.$ (C)

### 3. Combining the Bounds

Substituting (B) and (C) into (A) yields the theorem’s risk bound. In contrast, the risk of the naive estimator (which corresponds to $K=\delta_{0}$, a Dirac delta) is $\mathbb{E}[\|\mathbf{R}(t)-u^{\star}(t)\|^{2}]=\mathbb{E}[\|\eta(t)\|^{2}]=\sigma^{2}(t)$. Since for any non-degenerate kernel $\|K_{\delta}\|^{2}_{L^{2}}<\infty$ (and specifically $\|K_{\delta}\|^{2}_{L^{2}}\propto\delta^{-1}<\infty$ for $\delta>0$), the chord estimator achieves variance reduction. By choosing $\delta$ appropriately to balance the $O(\delta^{4})$ bias and the $O(\delta^{-1})\sigma^{2}$ variance, the total risk is strictly reduced. ∎

###### Remark E.3 (Optimal Bandwidth).

The scaling of the $L^{2}$ norm is $\|K_{\delta}\|^{2}_{L^{2}}=\int\frac{1}{\delta^{4}}K(\frac{s}{\delta})^{2}ds=\frac{\|K\|^{2}_{L^{2}}}{\delta}$. The risk bound scales as: $\mathrm{Risk}(\delta)\lesssim c_{1}\delta^{4}\|u^{\star\prime\prime}\|^{2}_{\infty}+\frac{\|K\|^{2}_{L^{2}}}{\delta}\sigma^{2}(t).$ (E.9) Minimizing this with respect to $\delta$ gives the classic optimal bandwidth for second-order kernel smoothing, $\delta^{\star}\asymp\left(\frac{\|K\|^{2}_{L^{2}}\sigma^{2}(t)}{\|u^{\star\prime\prime}\|^{2}_{\infty}}\right)^{1/5}$. ###

###### Theorem E.4 (Gap to Benamou–Brenier Optimal Energy).

Let $u^{\star}$ be the true, energy-minimizing optimal control in the space of feasible controls $\mathcal{U}$. Let $\mathcal{U}_{\delta}\subset\mathcal{U}$ be the subspace of controls that are piecewise linear in time (i.e., chords) on a grid of size $\delta$. Let $P_{\delta}:\mathcal{U}\rightarrow\mathcal{U}_{\delta}$ be the $L^{2}_{\rho}$-orthogonal projection onto this subspace, where the $L^{2}_{\rho}$ norm is induced by the Benamou–Brenier energy functional $\mathcal{E}[u;\rho]$. If we identify the idealized chord estimator $\hat{u}$ with this projection, $\hat{u}=P_{\delta}u^{\star}$, the energy gap is bounded by: $\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq\|(I-P_{\delta})u^{\star}\|_{\rho}\cdot\|u^{\star}\|_{\rho}.$ (E.10) Furthermore, if $u^{\star}\in H^{1}$ (i.e., $\partial_{t}u^{\star}$ is in $L^{2}_{\rho}$), the approximation error of the projection is $O(\delta)$, leading to a final bound: $\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq C\delta\|\partial_{t}u^{\star}\|_{\rho}\|u^{\star}\|_{\rho}=O(\delta).$ (E.11)

###### Proof.

The proof proceeds in three steps: defining the weighted Hilbert space, applying a projection identity, and bounding the projection error using approximation theory. 1. Weighted Hilbert Space and Energy. We define $H:=L^{2}_{\rho}([0,1]\times\Omega;\mathbb{R}^{d})$ as the Hilbert space of vector fields weighted by the density $\rho_{t}(x)$. The inner product is: $\langle a,b\rangle_{\rho}:=\int_{0}^{1}\int_{\Omega}a(x,t)\cdot b(x,t)\rho_{t}(x)\,dx\,dt,$ (E.12) with the induced norm $\|a\|_{\rho}^{2}=\langle a,a\rangle_{\rho}$. The Benamou–Brenier kinetic energy is $\mathcal{E}[u;\rho]=\frac{1}{2}\|u\|_{\rho}^{2}$. We define $P_{\delta}:H\rightarrow\mathcal{U}_{\delta}$ as the orthogonal projection onto the subspace of piecewise linear functions (chords) with respect to this inner product. We analyze the idealized, noiseless estimator $\hat{u}=P_{\delta}u^{\star}$. 2. Projection Identity and Upper Bound. For any $u\in H$, we use the algebraic identity $\langle(P_{\delta}-I)u,(P_{\delta}+I)u\rangle_{\rho}=\langle P_{\delta}u,P_{\delta}u\rangle_{\rho}-\langle u,u\rangle_{\rho}$, which gives: $\|P_{\delta}u\|_{\rho}^{2}-\|u\|_{\rho}^{2}=\langle(P_{\delta}-I)u,(P_{\delta}+I)u\rangle_{\rho}.$ (E.13) Applying this to $u=u^{\star}$ and dividing by 2: $\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]$ $=\frac{1}{2}\langle(P_{\delta}-I)u^{\star},(P_{\delta}+I)u^{\star}\rangle_{\rho}$ (E.14)
$\leq\frac{1}{2}\|(I-P_{\delta})u^{\star}\|_{\rho}\cdot\|(I+P_{\delta})u^{\star}\|_{\rho}$ (E.15) by the Cauchy–Schwarz inequality. Since $P_{\delta}$ is an orthogonal projection, its operator norm is $\|P_{\delta}\|\leq 1$. Thus, by the triangle inequality: $\|(I+P_{\delta})u^{\star}\|_{\rho}\leq\|Iu^{\star}\|_{\rho}+\|P_{\delta}u^{\star}\|_{\rho}\leq\|u^{\star}\|_{\rho}+\|u^{\star}\|_{\rho}=2\|u^{\star}\|_{\rho}$ (E.16) Substituting this back, we absorb the constant $\frac{1}{2}\cdot 2=1$ into the inequality: $\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq\|(I-P_{\delta})u^{\star}\|_{\rho}\cdot\|u^{\star}\|_{\rho}.$ (E.17) 3. Approximation Error of Chord Space ($O(\delta)$). The term $\|(I-P_{\delta})u^{\star}\|_{\rho}$ is the minimal $L^{2}_{\rho}$-error when approximating $u^{\star}$ from the subspace $\mathcal{U}_{\delta}$. This is a standard result in approximation theory (a Jackson-type inequality). For a function $u^{\star}$ in the Sobolev space $H^{1}$ (meaning its first derivative $\partial_{t}u^{\star}$ is in $L^{2}_{\rho}$), the error of the best piecewise linear approximation on a grid of size $\delta$ is bounded by the first derivative: $\|(I-P_{\delta})u^{\star}\|_{\rho}\leq C_{\text{app}}\delta\|\partial_{t}u^{\star}\|_{\rho}.$ (E.18) This arises from applying the Poincaré–Wirtinger inequality on each sub-interval $[t_{k},t_{k+1}]$ and summing the errors. The constant $C_{\text{app}}$ depends on the regularity of the grid but not on $\delta$. Substituting Eq. (E.18) into Eq. (E.17) gives the final $O(\delta)$ bound: $\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]\leq\big{(}C_{\text{app}}\delta\|\partial_{t}u^{\star}\|_{\rho}\big{)}\cdot\|u^{\star}\|_{\rho}=O(\delta).$ (E.19) ∎

###### Remark E.5 (Tighter Bound for True Orthogonal Projections).

If $\hat{u}$ is exactly the $L^{2}_{\rho}$-orthogonal projection $P_{\delta}u^{\star}$, the Pythagorean theorem provides a much tighter (and intuitive) result. Since $u^{\star}=P_{\delta}u^{\star}+(I-P_{\delta})u^{\star}$ is an orthogonal decomposition: $\|u^{\star}\|_{\rho}^{2}=\|P_{\delta}u^{\star}\|_{\rho}^{2}+\|(I-P_{\delta})u^{\star}\|_{\rho}^{2}.$ (E.20) Therefore, the energy gap is: $\mathcal{E}[\hat{u};\rho]-\mathcal{E}[u^{\star};\rho]$ $=\frac{1}{2}\big{(}\|P_{\delta}u^{\star}\|_{\rho}^{2}-\|u^{\star}\|_{\rho}^{2}\big{)}$
$=-\frac{1}{2}\|(I-P_{\delta})u^{\star}\|_{\rho}^{2}$ (E.21)
$\leq 0.$ This confirms that the projection onto the chord subspace never increases the energy. The $O(\delta)$ bound derived in the main proof is a looser upper bound, but has the advantage of also holding for quasi-projections or causal smoothing operators (like our implemented kernel) whose operator norms are bounded by 1.

###### Theorem E.6 (One-Step Error and Stability Condition (Euler)).

Assume (A2) ($u\in W^{1,\infty}$), and that $\mathbf{R}$, $K_{\delta}*\mathbf{R}$ have bounded first derivatives in $(x,t)$ on the relevant domain, with $K_{\delta}\geq 0$ and $\int K_{\delta}=1$. The one-step local truncation errors (from Lemma D.4) for the naive and chord controls are bounded by: $\|\tau^{\text{nai}}_{n+1}\|$ $\leq\frac{1}{2}h^{2}\,C_{\text{nai}}$ (E.22)
$\|\tau^{\text{cho}}_{n+1}\|$ $\leq\frac{1}{2}h^{2}\,C_{\text{cho}}$ (E.23) where $C_{\mathrm{nai}}$ and $C_{\mathrm{cho}}$ are the global consistency constants: $\boxed{C_{\mathrm{nai}}:=\sup_{t\in[0,T]}\Big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\mathbf{R}\|\Big{)},}$ (E.24)
$C_{\mathrm{cho}}:=\sup_{t\in[0,T]}\Big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\hat{u}\|\Big{)}.$ Due to the $L^{\infty}$ contraction properties of the kernel $K_{\delta}$, $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$. Furthermore, the stability condition for the explicit Euler method (e.g., $hL<1$) depends only on $L=\sup\|\partial_{x}u\|$ and is identical for both control fields.

###### Proof.

The proof combines the results from Lemma D.4, Proposition D.5, and Theorem D.6. 1. Specialization of Local Error (from Lemma D.4). Lemma D.4 provides a general one-step error bound: $\|\tau_{n+1}\|\leq\tfrac{1}{2}h^{2}\sup_{s\in[t_{n},t_{n+1}]}\Big{(}\|\partial_{t}f(x(s),s)\|+$
$\|\partial_{x}f(x(s),s)\|\cdot\|f(x(s),s)\|\Big{)}.$ For $f=u$, we have $\partial_{x}f=\partial_{x}u$ and $\partial_{t}f=\partial_{t}u$. Substituting these for $u_{\mathrm{nai}}=\mathbf{R}$ and $u_{\mathrm{cho}}=\hat{u}=K_{\delta}*\mathbf{R}$ respectively gives: $\|\tau^{\mathrm{nai}}_{n+1}\|\leq\tfrac{1}{2}h^{2}\sup_{s\in[t_{n},t_{n+1}]}\Big{(}\|\partial_{t}u+\dot{\mathbf{R}}\|+\|\partial_{x}u\|\cdot\|\mathbf{R}\|\Big{)}$
$\|\tau^{\mathrm{cho}}_{n+1}\|\leq\tfrac{1}{2}h^{2}\sup_{s\in[t_{n},t_{n+1}]}\Big{(}\|\partial_{t}u+K_{\delta}*\dot{\mathbf{R}}\|+\|\partial_{x}u\|\cdot\|\hat{u}\|\Big{)}.$ (E.25) Taking the supremum over the full interval $t\in[0,T]$ (instead of just $[t_{n},t_{n+1}]$) defines the global constants $C_{\mathrm{nai}}$ and $C_{\mathrm{cho}}$ as stated in the theorem. 2. Proof of $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$ (from Prop. D.5). The constant $C(f)$ is the sum of a time-derivative term and a field-magnitude term. (i) Time-derivative term: As shown in Prop. D.5, $L^{\infty}$ contraction by the non-negative, unit-mass kernel $K_{\delta}$ ensures: $\sup_{t}\|\partial_{t}u+K_{\delta}*\dot{\mathbf{R}}\|$ $\leq\sup_{t}\|\partial_{t}u\|+\sup_{t}\|K_{\delta}*\dot{\mathbf{R}}\|$
$\leq\sup_{t}\|\partial_{t}u\|+\sup_{t}\|\dot{\mathbf{R}}\|.$ This is bounded by $\sup_{t}\|\partial_{t}u+\dot{\mathbf{R}}\|$. (ii) Field-magnitude term: Since $\|\hat{u}\|_{\infty}\leq\|\mathbf{R}\|_{\infty}$ (Prop. D.5), this term is also bounded by $\sup_{t}\|\mathbf{R}\|$, which provides a conservative bound for the naive term $\sup_{t}\|\mathbf{R}\|$. Since both components of $C_{\mathrm{cho}}$ are less than or equal to their counterparts in $C_{\mathrm{nai}}$, we have $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$.

###### Proposition E.7 (Explicit Euler stability is unaffected by the control design).

Consider one explicit Euler step at time $t_{n}$ for $\dot{x}(t)=u(x(t),t),$ (E.26) with $u\in\{\mathbf{R},\,K_{\delta}*\mathbf{R}\}$ and the time–only convolution $(K_{\delta}*\mathbf{R})(x,t)=\int_{\mathbb{R}}K_{\delta}(t-s)\,\mathbf{R}(x,s)\,ds,\qquad K_{\delta}\geq 0,\,\int_{\mathbb{R}}K_{\delta}=1.$ (E.27) Let $\mathcal{U}\subset\mathbb{R}^{d}\times[t_{n},t_{n+1}]$ contain the exact one–step trajectory and assume $\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})},\;\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})}<\infty.$ (E.28) Define the step–$n$ Jacobian bound $L_{\mathrm{nai}}:=\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})},$ (E.29)
$L_{\mathrm{cho}}:=\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}+\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})}.$ Then, by time–only convolution and Young’s $L^{1}$–$L^{\infty}$ inequality, $L_{\mathrm{cho}}\,\leq\,L_{\mathrm{nai}}.$ (E.30) Consequently, any step–size prescription of the form $h\,\leq\,\phi\big{(}\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}\big{)}\,,$ (E.31) with $\phi:\mathbb{R}_{+}\to\mathbb{R}_{+}$ nonincreasing (e.g. $\phi(L)=\eta/L$ for a chosen $\eta>0$), admits a weakest–case bound that is not tightened by using the chord control: $h^{\mathrm{cho}}_{\mathrm{max}}\,\geq\,h^{\mathrm{nai}}_{\mathrm{max}}.$ (E.32) In particular, the linearized one–step growth factors satisfy $\sup_{(x,t)\in\mathcal{U}}\big{\|}I+h\,\partial_{x}f^{\mathrm{cho}}(x,t)\big{\|}$ $\leq 1+h\,L_{\mathrm{cho}}\,\leq\,1+h\,L_{\mathrm{nai}}$
$\geq\sup_{(x,t)\in\mathcal{U}}\big{\|}I+h\,\partial_{x}f^{\mathrm{nai}}(x,t)\big{\|},$ (E.33) so any stability target expressed as $1+h\,L\leq 1+\eta$ (or equivalently $h\leq\eta/L$) is never harder to meet under the chord control field.

###### Proof.

Since $K_{\delta}$ acts only in time and is independent of $x$, differentiation commutes with convolution: $\partial_{x}(K_{\delta}*\mathbf{R})\,=\,K_{\delta}*(\partial_{x}\mathbf{R}).$ (E.34) With $\|K_{\delta}\|_{L^{1}}=1$, Young’s inequality gives $\|\partial_{x}(K_{\delta}*\mathbf{R})\|_{L^{\infty}(\mathcal{U})}\,\leq\,\|\partial_{x}\mathbf{R}\|_{L^{\infty}(\mathcal{U})}.$ (E.35) Adding $\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}$ to both sides yields (E.30). For any $u$, the Jacobian of the explicit Euler one–step map $x\mapsto x+hu(x,t_{n})$ is $I+h\,\partial_{x}u(x,t_{n})$, hence $\sup_{(x,t)\in\mathcal{U}}\big{\|}I+h\,\partial_{x}u(x,t)\big{\|}\,\leq\,1+h\,\|\partial_{x}u\|_{L^{\infty}(\mathcal{U})}.$ (E.36) Therefore any nonincreasing step–size rule (E.31) that enforces a desired upper bound on (E.36) becomes no stricter when $\|\partial_{x}u\|_{L^{\infty}}$ is replaced by the smaller value $L_{\mathrm{cho}}$. This proves (E.32) and (E.33). ∎ ## 3 Stability and Global Error (from Prop. E.7 and Thm. D.6). As shown in Prop. E.7, the stability of the Euler method depends on the Jacobian $\partial_{x}f=\partial_{x}u$, which is identical for both fields. The stability condition $hL<1$ (where $L=\sup\|\partial_{x}u\|$) is therefore unchanged. As proven in Thm. D.6, the global error is bounded by $\max_{n}\|e_{n}\|\leq\frac{e^{LT}-1}{L}\cdot\frac{h}{2}\cdot C(f).$ Since $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$, it follows directly that for the same step size $h$, the global error bound for the chord control is also smaller or equal. ∎

###### Remark E.8 (Condition for Strict Inequality).

The inequality $C_{\mathrm{cho}}\leq C_{\mathrm{nai}}$ becomes strict, $C_{\mathrm{cho}}<C_{\mathrm{nai}}$, if the kernel $K_{\delta}$ is non-degenerate (not a Dirac delta, $\delta>0$) and the proxy field’s derivative $\mathbf{\dot{R}}$ is not almost-everywhere constant. In this (typical) case, the $L^{\infty}$ smoothing of the time-derivative term is strict ($\|K_{\delta}*\mathbf{\dot{R}}\|_{\infty}<\|\mathbf{\dot{R}}\|_{\infty}$), leading to a strictly smaller error constant and a tighter global error bound.

###### Corollary E.9 (Explicit Error Ratio).

Under the assumptions of Theorem E.6, the ratio of the global error bounds is $\frac{\text{Global Error}^{\mathrm{cho}}}{\text{Global Error}^{\mathrm{nai}}}$ (E.37)
$\leq$ $\frac{\sup_{t}\big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\hat{u}\|\big{)}}{\sup_{t}\big{(}\|\partial_{t}u\|+\|\partial_{x}u\|\,\|\mathbf{R}\|\big{)}}\ \leq\ 1.$ Equality holds only in the degenerate case where the smoothing has no effect (e.g., $\delta=0$ or $\mathbf{\dot{R}}\equiv 0$).

## Appendix F Additional Ablation Studies

### F.1 Additional Analysis of the Chord Control Field

As established in the main paper, the fundamental hypothesis of our work is that the naive editing field (equivalent to ChordEdit with $\delta=0$) is inherently unstable for one-step integration. Our Chord Control Field (CCF) resolves this by introducing a temporal smoothing interval $\delta>0$, which yields a stable, low-energy transport path. To provide a comprehensive validation of this claim, we expand upon the LPIPS-CLIP Pareto analysis of the main text. We conduct an extensive hyperparameter sweep for both the naive baseline ($\delta=0$) and ChordEdit ($\delta\neq 0$) and evaluate the trade-off between semantic alignment (CLIP-Edited) and a wider array of background preservation metrics. Figure 12 visualizes the raw data distributions from this sweep, plotting performance against (left) Mean Squared Error (MSE), (center) Peak Signal-to-Noise Ratio (PSNR), and (right) Structural Similarity Index (SSIM). In all three scatter plots, the ChordEdit samples (red) are visibly concentrated in a superior performance region (e.g., lower MSE, higher PSNR/SSIM for a given CLIP score) compared to the naive baseline (blue), which exhibits a much wider, less stable, and fundamentally inferior distribution. Figure 13 plots the resulting Pareto frontiers from this data. These results unequivocally demonstrate that ChordEdit strictly Pareto-dominates the naive baseline across all three trade-off spaces. This confirms that the instability of the naive field is not limited to a single perceptual metric (like LPIPS) but is a fundamental flaw. By leveraging the temporally-smoothed, low-energy Chord Control Field, our method consistently achieves a superior and more robust performance envelope, enabling high semantic alignment and high structural preservation simultaneously.

### F.2 Additional Analysis of Noise

We validated the robustness of ChordEdit to random noise seeds and established that increasing the number of Monte Carlo (MC) samples ($n$) yields negligible marginal returns. This finding is attributed to the intrinsically low variance of the Chord Control Field, which achieves stability through temporal smoothing rather than costly MC averaging. We expand this analysis here. Figure 14 extends the Pareto-frontier analysis from the main text (which used LPIPS-CLIP) to cover a broader range of background preservation metrics: (left) Mean Squared Error (MSE), (center) Peak Signal-to-Noise Ratio (PSNR), and (right) Structural Similarity Index (SSIM). Consistent with our primary findings, these plots demonstrate that the trade-off between semantic alignment (CLIP-Edited) and structural preservation (MSE/PSNR/SSIM) is virtually independent of the number of noise samples ($n$). The performance distributions (visualized by the scatter points) and their stability (implied by the confidence bands) are nearly indistinguishable whether using $n=1$ or multiple samples with our method. This stability is unique to our method; the naive baseline, in contrast, suffers from high intrinsic variance, causing its $n=1$ performance to be significantly less stable and worse than its multi-sample ($n>1$) configurations. This strongly confirms our hypothesis: the ChordEdit $n=1$ configuration is not a compromise but operates robustly at the optimal performance frontier. This result empirically justifies our default use of $n=1$ for all main experiments, achieving maximum efficiency without sacrificing quality or stability.

### F.3 Analysis of Temporal Parameters and Step Scale

In addition to the core analysis of $\delta$ in the main paper, the performance of ChordEdit is jointly influenced by several key hyperparameters: the primary chord time $t$, the step scale $\lambda$, and the proximal refinement time $t_{c}$. Figure 15 presents a comprehensive ablation study to investigate the sensitivity and trade-offs associated with these parameters.

![img-13.jpeg](images/14.jpeg)
Figure 12. Raw hyperparameter sweep distribution for CCF analysis. We compare the naive baseline  $(\delta = 0$ , blue) against ChordEdit  $(\delta \neq 0$ , red). The plots visualize the trade-off between semantic alignment (CLIP-Edited score) and three standard background preservation metrics: (left) Mean Squared Error (MSE), (center) Peak Signal-to-Noise Ratio (PSNR), and (right) Structural Similarity Index (SSIM). In all three trade-off spaces, the ChordEdit samples (red) occupy a visibly superior region (e.g., lower MSE, higher PSNR/SSIM for a given CLIP score) than the naive baseline, which exhibits a wider, less stable, and inferior performance distribution.

![img-14.jpeg](images/15.jpeg)

![img-15.jpeg](images/16.jpeg)

![img-16.jpeg](images/17.jpeg)
Figure 13. Pareto dominance of the Chord Control Field. These frontiers, derived from the data in Figure 12, confirm the strict Pareto dominance of ChordEdit ( $\delta \neq 0$ , red) over the naive baseline ( $\delta = 0$ , blue) across all three preservation metrics: (left) MSE vs. CLIP, (center) PSNR vs. CLIP, and (right) SSIM vs. CLIP. In every case, the ChordEdit frontier achieves superior semantic alignment (higher CLIP) for any given level of perceptual fidelity, and vice-versa. This empirically validates that the temporal smoothing induced by  $\delta &gt; 0$  is key to resolving the inferior trade-off inherent in the unstable naive approach.

![img-17.jpeg](images/18.jpeg)

![img-18.jpeg](images/19.jpeg)

Analysis of Chord Time  $t$ . The left two panels of Figure 15 illustrate the impact of the main chord time  $t$  on semantic alignment (CLIP-Edited ↑) and background preservation (LPIPS-Unedit ↓). We observe a distinct trade-off: increasing  $t$  (e.g., from 0.80 to 1.00) generally yields stronger semantic alignment, as the model queries the field at a point closer to the final, fully-formed image manifold. However, this comes at the cost of slightly reduced background fidelity (higher LPIPS). The plots also reaffirm our central thesis: the naive baseline ( $\delta = 0.0$ , black and blue lines) consistently occupies an inferior performance region (lower CLIP for a given LPIPS) compared to our smoothed ChordEdit configurations  $(\delta &gt; 0)$ . This quantitative trade-off is qualitatively visualized in Figure 16, which confirms that  $t = 0.90$  provides a robust balance between semantic strength and preservation. Analysis of Refinement Time  $t_c$ . The right two panels of Figure 15 analyze the effect of the proximal refinement time  $t_c$ . The results show a strong, monotonic relationship: increasing  $t_c$  from 0.1 to 0.5 robustly enhances semantic alignment (CLIP). This confirms the role of the proximal step in "sharpening" the edit to better match the target prior. However, this semantic gain is directly coupled with a degradation in background preservation (rising LPIPS), as a "stronger" refinement (higher  $t_c$ ) is more prone to over-editing and affecting non-target regions. Figure 17 provides a clear visual example, showing how increasing  $t_c$  strengthens the target semantic at a modest cost to fidelity, justifying our default choice of  $t_c = 0.30$ .

![img-19.jpeg](images/20.jpeg)
Figure 14. Noise sample analysis across multiple metrics. This figure expands the analysis in the main paper by plotting the semantic-preservation trade-off (CLIP-Edited vs. MSE/PSNR/SSIM) as a function of the number of noise samples  $(n)$ . The overlapping distributions and tight confidence bands confirm that increasing  $n &gt; 1$  provides negligible marginal returns. ChordEdit's performance with  $n = 1$  is already highly stable and robust, validating our default setting.

![img-20.jpeg](images/21.jpeg)

![img-21.jpeg](images/22.jpeg)

![img-22.jpeg](images/23.jpeg)
Figure 15. Ablation study on temporal hyperparameters and step scale. We analyze the sensitivity of ChordEdit to key parameters. (Left two panels): Impact of the main chord time  $t$ . Increasing  $t$  generally improves semantic alignment (CLIP-Edited ↑) at the cost of background preservation (LPIPS-Unedit ↓). (Right two panels): Impact of the proximal refinement time  $t_c$ . Increasing  $t_c$  robustly improves CLIP score, but also monotonically increases LPIPS distortion. This analysis confirms a clear trade-off space, allowing for the principled selection of our default parameters which balance these competing objectives.

![img-23.jpeg](images/24.jpeg)

![img-24.jpeg](images/25.jpeg)

![img-25.jpeg](images/26.jpeg)

# F.4. Analysis of  $\delta$  and  $\lambda$

We conduct a detailed ablation study on the two most critical hyperparameters of the Chord Control Field: the temporal window size  $\delta$  and the step scale  $\lambda$ . Figure 18 presents a comprehensive quantitative analysis, visualizing the joint impact of  $\delta$  and  $\lambda$  on semantic alignment (CLIP) and a suite of background preservation metrics (LPIPS, MSE, SSIM, and PSNR). The 3D surface plots reveal a clear and complex trade-off that validates our core hypothesis. Across all metrics, the naive baseline  $(\delta = 0$ , the front edge of each plot) represents the worst-performing configuration, exhibiting the poorest semantic alignment (lowest CLIP) and the highest distortion (highest LPIPS/MSE, lowest SSIM/PSNR). The impact of  $\delta$  (temporal smoothing) is twofold: 1. On Preservation (Monotonic): As  $\delta$  increases, we observe a robust and monotonic improvement in all background preservation metrics (LPIPS/MSE  $\downarrow$ , SSIM/PSNR  $\uparrow$ ). This confirms that temporal smoothing is fundamentally key to stabilizing the field and reducing distortion. 2. On Semantics (Non-Monotonic): The effect of  $\delta$  on semantic alignment (CLIP) is non-monotonic. Moving from  $\delta = 0$  (naive) to a small  $\delta$  (e.g.,  $\approx 0.15 - 0.3$ ) improves the CLIP score, as smoothing prevents the catastrophic semantic collapse of the naive baseline. However, as  $\delta$  becomes too large (e.g.,  $\delta &gt; 0.3$ ), the smoothing becomes "too conservative," overly suppressing the intended edit and reducing the CLIP score. This explains the existence of an optimal  $\delta$  "sweet spot" that balances stabilizing the edit (improving CLIP) against becoming overly conservative (harming CLIP). Concurrently, increasing  $\lambda$  (the step scale) serves as a more direct control for edit strength, robustly increasing semantic alignment at the expected cost of decreased background fidelity. The smoothness of these surfaces demonstrates that these parameters offer a predictable and stable trade-off.

![img-26.jpeg](images/27.jpeg)
Figure 16. Qualitative analysis of the main chord time  $t$ .

![img-27.jpeg](images/28.jpeg)
Figure 17. Qualitative analysis of the proximal refinement time  $t_c$ .

# G. More Quantitative Results

Table 4 provides the full, unabridged quantitative results that underpin the claims made in the main paper. This detailed table expands upon the main paper's Table 1 by including additional, fine-grained metrics for background and structural preservation: Structural Distance (Struct. Dist.), Structural Similarity Index (SSIM), and Perceptual Similar ity (LPIPS). This data provides a comprehensive view of our method's performance and allows for a deeper analysis. Validating the Chord Control Field. The primary claim of our work is that the naive single-step editing field  $(\delta = 0)$  is unstable, and our Chord Control Field  $(\delta &gt; 0)$  fundamentally resolves this. The detailed metrics in Table 4 provide overwhelming evidence for this claim. When comparing our method (Ours) against the baseline (Naive) across all three models, our method consistently demonstrates superior structural and perceptual fidelity. The Naive rows show significantly higher structural distortion and perceptual error compared to our Ours rows, especially in the LPIPS and Struct. Dist. columns. This trend holds true across all preservation metrics, proving that our temporal smoothing (when  $\delta &gt; 0$ ) is critical for preserving background consistency, not just in pixel space (PSNR), but also in structural (SSIM) and deep-feature (LPIPS) space.

![img-28.jpeg](images/29.jpeg)

![img-29.jpeg](images/30.jpeg)

![img-30.jpeg](images/31.jpeg)

![img-31.jpeg](images/32.jpeg)
Figure 18. Quantitative joint-analysis of  $\delta$  and  $\lambda$ . These 3D surface plots show the trade-off between semantic alignment (CLIP) and background preservation (LPIPS, MSE, SSIM, PSNR). The naive baseline ( $\delta = 0$ , the front edge of each plot) is Pareto-inferior, suffering from low CLIP scores and high distortion (high LPIPS/MSE). Increasing  $\delta$  (our temporal smoothing) robustly and monotonically improves all preservation metrics. Increasing  $\lambda$  (step scale) robustly increases semantic strength (CLIP) at the cost of preservation. Our default parameters are chosen from this smooth, well-behaved trade-off space.

![img-32.jpeg](images/33.jpeg)

![img-33.jpeg](images/34.jpeg)
Figure 19. Qualitative analysis of the temporal window  $\delta$ . We fix other parameters and vary  $\delta$ . The naive baseline ( $\delta = 0.00$ ) consistently fails, producing severe artifacts, distortions, and structural collapse, especially on complex semantic changes (e.g., 'tiger  $\rightarrow$  cat' or 'apple  $\rightarrow$  cat'). Our Chord Control Field ( $\delta &gt; 0$ ) immediately stabilizes the edit, resolving these failures. A value of  $\delta = 0.15$  demonstrates a robust balance between edit stability and semantic strength, validating its choice as our default.

Decoupling Transport (NFE=1) and Refinement (NFE=2). The full table explicitly demonstrates our framework's core design: the decoupling of consistency- preserving transport (NFE=1) from semantic-boosting refinement (+1 NFE). This addresses any concerns regarding the NFE=2 configuration. Let us compare the Ours (w/o prox, SD-Turbo) (NFE=1) variant against the full Ours (SD-Turbo) (NFE=2) variant. The data shows a clear and intentional trade-off. The Ours (w/o prox) variant consistently achieves the best scores across the full suite of background and structural preservation metrics, including Struct. Dist., PSNR, SSIM, and LPIPS. This is the pure, low-energy transport. By adding the optional refinement step, the full Ours (NFE=2) variant trades a predictable amount of this preservation to achieve a significant boost in semantic alignment, as measured by the CLIP-Edited score. This data strongly supports our claim that ChordEdit is a modular framework. Users can choose the NFE=1 variant for maximum fidelity and true one-step performance, or the NFE=2 variant for the best overall semantic alignment, fully vindicating the design presented in the main paper.

![img-34.jpeg](images/35.jpeg)
Figure 20. Qualitative analysis of the step scale  $\lambda$ . We vary  $\lambda$  while keeping other parameters fixed.  $\lambda$  functions as an intuitive 'edit strength' controller. Small values (e.g.,  $\lambda = 0.8$ ) result in subtle, under-edited images ('mountain'). As  $\lambda$  increases, the intensity of the target semantic ('volcano') becomes progressively stronger. This provides a simple and predictable knob for users to modulate the edit's impact.

Table 4. Quantitative comparison of our method against other editing methods on PIE Bench.

|  Type | Method | Struct. | Background Preservation |   |   |   | CLIP Semantics |   | Efficiency  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  Dist. \( {}_{M}^{ + } \downarrow \) | PSNR↑ | MSE \( {}_{M}^{ + } \downarrow \) | SSIM \( {}_{M}^{ + } \uparrow \) | LPIPS \( {}_{M}^{ + } \downarrow \) | Whole \( {}^{ \circ } \) | Edited \( \uparrow \) | Runtime(s) \( \downarrow \) | Step \( \downarrow \) | NFE \( \downarrow \) | VRAM(MiB) \( \downarrow \)  |
|  Multi-step (≥ 20 steps) | DDIM + MasaCtrl | 28.79 | 21.25 | 8.58 | 80.11 | 106.59 | 24.13 | 21.11 | 55.19 | 50 | 100 | 12272  |
|   |  Direct Inversion + MasaCtrl | 24.46 | 21.78 | 7.99 | 81.74 | 87.38 | 24.42 | 21.38 | 79.10 | 50 | 100 | 12272  |
|   |  DDIM + PuP | 28.20 | 21.26 | 8.42 | 78.90 | 113.58 | 25.45 | 22.54 | 28.01 | 50 | 100 | 9262  |
|   |  Direct Inversion + PuP | 24.27 | 21.43 | 8.10 | 79.52 | 106.26 | 25.48 | 22.63 | 28.03 | 50 | 100 | 9262  |
|   |  FlowEdit (SD3) | 12.34 | 22.17 | 7.69 | 83.54 | 104.81 | 26.64 | 23.69 | 7.22 | 33 | 33 | 17140  |
|  Few-step (4 steps) | TurboEdit (SDXL-Turbo) | 13.80 | 21.44 | 9.49 | 80.08 | 108.60 | 24.66 | 21.79 | 2.69 | 4 | 4 | 13826  |
|   |  InfEdit (SD1.4) | 17.06 | 24.14 | 6.82 | 85.02 | 55.69 | 24.89 | 21.88 | 1.41 | 4 | 4 | 6502  |
|   |  InstantEdit (PeRFlow-SD1.5) | 7.14 | 23.80 | 4.21 | 84.84 | 60.92 | 24.97 | 21.82 | 1.30 | 4 | 8 | 16270  |
|  One-step | SwiftEdit (SwiftBrush-v2) | 12.96 | 21.71 | 8.22 | 74.84 | 91.22 | 24.93 | 21.85 | 0.54 | 1 | 2 | 15060  |
|   |  ChordEdit (Naive, InstaFlow) | 13.32 | 22.05 | 10.45 | 73.49 | 103.33 | 22.97 | 20.19 | 0.38 | 1 | 2 | 6198  |
|   |  ChordEdit (Our, InstaFlow) | 6.33 | 23.05 | 5.45 | 82.49 | 53.33 | 24.17 | 21.39 | 0.38 | 1 | 2 | 6198  |
|   |  ChordEdit (Naive, SwiftBrush-v2) | 16.33 | 20.52 | 17.17 | 73.42 | 127.43 | 23.78 | 21.06 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Our, SwiftBrush-v2) | 12.96 | 22.04 | 7.13 | 75.84 | 111.22 | 25.12 | 22.58 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Naive, SD-Turbo) | 25.44 | 21.38 | 9.73 | 74.39 | 131.30 | 25.11 | 21.96 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Naive w/o prox, SD-Turbo) | 19.18 | 21.89 | 10.84 | 77.24 | 105.27 | 23.68 | 20.83 | 0.20 | 1 | 1 | 6988  |
|   |  ChordEdit (Ours, SD-Turbo) | 16.58 | 22.20 | 6.84 | 75.91 | 128.25 | 25.58 | 22.96 | 0.38 | 1 | 2 | 6988  |
|   |  ChordEdit (Ours w/o prox, SD-Turbo) | 10.37 | 23.89 | 5.05 | 81.24 | 88.36 | 24.97 | 21.87 | 0.20 | 1 | 1 | 6988  |

Efficiency and Model Agnosticism. Finally, the table confirms our claims of efficiency and broad applicability. The performance gains of Ours over Naive are consistent across InstaFlow, SwiftBrush-v2, and SD-Turbo, confirming the model-agnostic nature of our Chord Control Field. Furthermore, our VRAM footprint is shown to be exceptionally low, representing a significant practical advantage over memory-intensive methods like SwiftEdit or FlowEdit, making our method far more accessible for real-time applications.

# H. More Qualitative Results

We provide additional qualitative comparisons in Figure 23 and Figure 24. These examples further support the quantitative findings in the main paper. Across a diverse set of editing prompts, our method consistently produces high-fidelity results that adhere to the target prompt while maintaining exceptional background preservation. This contrasts sharply with multi-step methods, which often introduce undesirable artifacts or fail to preserve the subject's identity (e.g., Direct Inversion  $+PnP$ ), and other few-step methods that struggle to balance semantic accuracy with structural consistency. As demonstrated, our method successfully avoids the catastrophic distortions and background collapse seen in naive one-step approaches, validating the stability of our Chord Control Field.

# I. Societal Impacts

The development of high-fidelity, real-time generative models like ChordEdit presents significant opportunities while also necessitating a discussion of societal and ethical considerations. Positive Applications and Broader Impacts. Our primary motivation for developing ChordEdit is to democratize high-end creative tools. The method's core advantages—its speed, resource efficiency (low VRAM), and model-agnostic, training-free nature—make powerful, real-time generative editing accessible to a broader audience, including those without specialized high-end hardware. We envision our work empowering artists, designers, content creators, and hobbyists by providing an intuitive and responsive tool for rapid prototyping, creative exploration, and concept visualization. For example, a designer could instantly visualize different seasonal aesthetics for a landscape (e.g., "fall" to "spring"), or a casual user could easily modify personal photos in real-time. This reduces the barrier to entry for complex image manipulation, fostering greater creative expression. Ethical Considerations and Potential for Misuse. Like all high-fidelity generative models, ChordEdit carries the risk of misuse. As acknowledged in the main paper, the ability to create realistic and consistent edits in real-time could be exploited to generate deceptive content, spread misinformation, or create malicious media. The high quality and structural preservation of our method might make such forgeries more convincing. Furthermore, ChordEdit is a training-free method that operates on pre-trained text-to-image models. It does not, by itself, correct any inherent societal biases (e.g., related to race, gender, or culture) that may be present in these foundational models. As such, edits performed by ChordEdit may reflect or even amplify these underlying biases, depending on the prompts and the backbone model used.

![img-35.jpeg](images/36.jpeg)
Figure 21. User Study Results. Aggregated human preference rates from a four-way blind comparison, matching the data cited in the main paper. ChordEdit was the clear winner in both Semantic Alignment  $(42.5\%)$  and Preservation Quality  $(48.3\%)$ , demonstrating its superior overall performance.

Mitigation and Author Statement. We strongly condemn the use of our technology for any deceptive or harmful purpose. Our work is intended for creative and assistive applications, aimed at augmenting human creativity, not replacing it or enabling deception. We believe the best mitigation strategy lies in the concurrent development of robust detection tools for synthetic media, as well as in fostering public awareness and critical media literacy. We encourage the research community to continue to prioritize the development of ethical guidelines and safeguards alongside the advancement of generative capabilities.

# J. User Study

To complement our quantitative analyses, we conducted a formal user study to assess human perceptual preference. An example of the evaluation form shown to participants is provided in Figure 22. Automated metrics often fail to capture the holistic "quality" or "naturalness" of an edit, so this study was designed to validate our core claim: ChordEdit produces edits that are semantically accurate, and also more structurally consistent and artifact-free than competing methods. For the study setup, we recruited 150 participants with diverse backgrounds. We presented them with a four-way blind comparison, showing the original image, a text prompt, and four edited results from ChordEdit, InfEdit, FlowEdit, and SwiftEdit. The order of all results was randomized to prevent bias. We asked participants to vote for the single best image

Algorithm 2 ChordEdit (Multi-noise $n>1$ version)
1: Inputs: source image $x_{\text{src}}$; prompts $c_{\text{src}},c_{\text{tar}}$; step time $t$; window $\delta$; step scale $\lambda$; Proximal Refinement time $t_{\text{c}}$; number of noise samples $n$.
2: Output: edited image $x_{\text{tar}}$.
3: Init: $x_{\text{in}}\leftarrow x_{\text{src}}$
4: $\hat{u}_{\text{sum}}\leftarrow 0$
5: for $i=1$ to $n$ do
6: $\mathbf{R}_{t-\delta}\leftarrow\mathbf{R}(x_{\text{in}},t-\delta)$
7: $R_{t}\leftarrow R(x_{\text{in}},t)$
8: $\hat{u}_{i}\leftarrow\frac{t\,\mathbf{R}_{t-t}+\delta\,\mathbf{R}_{t}}{t+\delta}$
9: $\hat{u}_{\text{sum}}\leftarrow\hat{u}_{\text{sum}}+\hat{u}_{i}$
10: end for
11: $\hat{u}_{\text{avg}}\leftarrow\hat{u}_{\text{sum}}/n$
12: $x^{\text{pred}}\leftarrow x_{\text{in}}+\lambda\,\hat{u}_{\text{avg}}$
13: $x_{\text{tar}}\leftarrow\text{prox}\left(x^{\text{pred}},t_{\text{c}},c_{\text{tar}}\right)$
14: Return $x_{\text{tar}}$ based on two independent criteria. The first was Semantic Alignment, judging which image best matched the text prompt’s meaning. The second was Preservation Quality, judging which image looked most natural and best preserved the background and non-edited regions, with the fewest artifacts. The study yielded 4,500 total votes (150 participants $\times$ 30 prompts) for each criterion. The results, shown in Figure 21, confirm the data cited in the main paper and show a clear preference for ChordEdit. For Semantic Alignment, ChordEdit was the clear winner, preferred in 42.5% of comparisons. This significantly outperformed FlowEdit (25.3%), while InfEdit (19.6%) and SwiftEdit (12.6%) lagged considerably.Proposition 4 For Preservation Quality, ChordEdit also achieved the top position, securing 48.3% of the vote. This result is particularly compelling, as it shows our method was perceived as more stable and artifact-free than even InfEdit (35.4%), a baseline renowned for its high preservation. FlowEdit (7.1%) and SwiftEdit (9.2%) were frequently penalized by users for artifacts and distortion. In conclusion, the user study strongly validates our claims. ChordEdit was the only method to rank first in both categories. Other methods force a compromise—excelling at either semantics (FlowEdit) or preservation (InfEdit) but failing at the other. ChordEdit was the most preferred for both, confirming it provides the best overall perceptual quality and proving our low-energy, stable transport field translates directly to the most desirable result for human observers.

## Appendix K ChordEdit algorithm with multi-noise

For maximum efficiency, our core ChordEdit algorithm presented in the main paper uses a single noise sample ($n=1$). However, our framework can be directly extended to support multiple Monte Carlo (MC) noise samples ($n>1$) to theoretically further reduce the estimation variance. Algorithm 2 provides the pseudocode for this multi-noise version. The key difference is that we first compute the Chord Control Field $\hat{u}_{i}$ independently for $n$ different noise samples, then average these fields, and finally use this averaged field $\hat{u}_{\text{avg}}$ to perform the single-step transport and subsequent proximal refinement. L. Symbols Table

Table 5. Symbols Table

| Symbol | Description |
| --- | --- |
| t ∈ [0,1] | Time variable for the probability flow. t = 1 corresponds to the source data distribution, and t = 0 to the target noise distribution. |
| xt | The image state at time t. |
| c | The text condition (prompt). |
| csrc,ctar | The source and target text prompts, respectively. |
| xsrc,xtar | The source image (x1) and the desired target image (x0), respectively. |
| pt(x|c) | The probability distribution of xt at time t conditioned on c. |
| p1,p0 | The source data distribution (t = 1) and the target noise distribution (t = 0). |
| z | A synthetic noisy proxy state used to query the model. |
| xτ | The editing anchor, fixed to the clean source image x1 (i.e., xτ := xsrc). |
| v(xt,t,c) | The drift of the conditional probability flow induced by the pre-trained T2I model. |
| Δv(xt,t) | The instantaneous residual field, defined as v(·,ctar) - v(·,csrc). |
| Q(z,t,c) | The model's observable output (e.g., noise prediction, velocity) at noisy state z. |
| ΔQ(z,t) | The conditional residual of the observable, Q(·,ctar) - Q(·,csrc). |
| ˆθ, vθ | The predicted noise and predicted velocity, respectively, from a model. |
| Kt(·|xτ) | The forward noising kernel that maps the anchor xτ to a noisy state z at time t. |
| Bt | A time-only linear map that projects the model's output Q into a unified comparison domain (velocity units). |
| At(ε), At(x0), At(v), At(score) | Specific coefficients defining Bt for noise, x0, v-, and score-to-drift parameterizations. |
| α(t), σ(t) | Coefficients of the noise schedule for the forward path xt = α(t)x0 + σ(t)ε. |
| β(t) | Continuous-time noise schedule parameter (related to α(t)). |
| ut(x) | The ideal, low-energy editing vector field that drives the transport from ρ1 to ρ0. |
| R(xτ,t) | The observable proxy field; the expected value of the mapped observable residual (E[BtΔQ]). |
| εt, η(t) | Zero-mean noise terms in the measurement model R = ut + εt. |
| unai | The naive control field, which simply uses the proxy field: unai = R. |
| ˆut(xτ) | The Chord Control Field: a locally smoothed, low-energy estimator for ut. |
| δ | The temporal window size for smoothing, [t - δ, t]. |
| Φt(u; xτ) | The strictly convex quadratic surrogate objective minimized to find the Chord Control Field. |
| ut*(xτ) | The exact, integral-form minimizer of Φt. |
| Kδ(s) | The causal smoothing kernel that definesˆu as a convolution:ˆu ≈ Kδ * R. |
| λ | The step scale, controlling the magnitude of the applied edit transport. |
| xpred | The predicted image after the single transport step. |
| prox(·) | The optional proximal refinement step. |
| tc | The time parameter used for the proximal refinement step. |
| n | The number of Monte Carlo noise samples used in the estimation. |
| ρt(x) | The transport density, evolving from ρ1 = p1(· | csrc) to ρ0 = p0(· | ctar). |
| E[u; ρ] | The Benamou-Brenier kinetic energy functional, ∫ ∫ 1/2||ut(x)||2ρt(x)dxdt. |
| E | The discrete, unweighted Benamou-Brenier kinetic energy. |
| u* | The true, energy-minimizing optimal control field. |
| h | The step size for numerical integration (in one-step editing, h = 1). |
| τn+1 | The one-step local truncation error of the numerical integrator. |
| f(x,t) | The editing vector field of the ODE, f(x,t) = u(x,t). |
| Mf | Bound on the derivatives of f, related to local error. |
| C(u; U) | A computable proxy for the consistency constant. |

Continued on next page Table 5 - continued from previous page

|  Symbol | Description  |
| --- | --- |
|  Ccho, Cnai | The consistency constants of the underlying ODE for the Chord and Naive fields.  |
|  Lu, Mu | Bounds on the spatial and temporal derivatives of u, used for global error analysis.  |
|  en | The global error of the numerical solution at step n.  |
|  Pi | The L2-orthogonal projection onto the subspace of "chord" functions.  |
|  S | The total number of discrete integration steps (step count).  |
|  s | The step index, s ∈ {1,...,S}.  |

# User Study Evaluation Form

Purpose: This study aims to assess the effectiveness and perceptual quality of various image editing methods. Your feedback will help improve the quality of diffusion-model-based editing techniques.

# Instructions:

1) You will see an original image followed by several edited versions generated by different methods. 2) Please rate each processed image based on the criteria provided below. 3) Use the scale from 1 (Poor) to 5 (Excellent) for your rating.

# Evaluation Criteria:

1) Target Semantics Alignment: Assessing how accurately and convincingly the edited image reflects the intended semantic change (e.g., "turn a dog into a cat," "add sunglasses"). 2) Background Preservation: Evaluating how well the non-edited regions of the image remain consistent with the original (e.g., no unwanted distortions, color shifts, or texture changes in the background). 3) Overall Coherence: Assessing the visual plausibility and naturalness of the entire edited image, considering both the edit and the background. Image Evaluation Example: (Below is a demonstration of one group of images to serve as an example for the evaluation process.)

![img-36.jpeg](images/37.jpeg)
Real image

![img-37.jpeg](images/38.jpeg)
Method A
a dog ... -&gt; a dog with a red dog collar ...

![img-38.jpeg](images/39.jpeg)
Method B

![img-39.jpeg](images/40.jpeg)
Method C

![img-40.jpeg](images/41.jpeg)
Method D

|  Criteria | Method A | Method B | Method C | Method D  |
| --- | --- | --- | --- | --- |
|  Semantics Alignment |  |  |  |   |
|  Background Preservation |  |  |  |   |
|  Overall Coherence |  |  |  |   |

Groups 2 to 30 have been omitted in this section for brevity.

Figure 22. User Study Form Example.

![img-41.jpeg](images/42.jpeg)
Figure 23. Comparison of Methods.

![img-42.jpeg](images/43.jpeg)
Figure 24. Comparison of Methods.