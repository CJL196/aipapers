# 1. Bibliographic Information

## 1.1. Title
The title of the paper is **"ChordEdit: One-Step Low-Energy Transport for Image Editing"**. The central topic is the development of a novel, training-free, and inversion-free method for real-time image editing on fast text-to-image (T2I) models. The title highlights the core innovation: achieving high-fidelity edits in a single step by utilizing a "low-energy transport" strategy derived from optimal transport theory.

## 1.2. Authors
The authors of the paper are **Liangsi Lu**, **Xuhang Chen**, **Minzhe Guo**, **Shichu Li**, **Jingchao Wang**, and **Yang Shi** (corresponding author).

*   **Affiliations**:
    *   Liangsi Lu, Minzhe Guo, Yang Shi: Guangdong University of Technology.
    *   Xuhang Chen: Huizhou University.
    *   Shichu Li: Shenzhen University.
    *   Jingchao Wang: Peking University.
*   **Research Background**: The authors are affiliated with prominent Chinese universities known for strong engineering and computer science research. Their work focuses on computer vision, specifically generative models, diffusion models, and image editing techniques.

## 1.3. Journal/Conference
The paper is available as a preprint on **arXiv** (ID: `2602.19083`). The provided link indicates it was published on February 22, 2026. As a preprint, it has not yet appeared in a specific peer-reviewed conference or journal proceedings, but it targets top-tier venues in computer vision and graphics (e.g., CVPR, ICCV, SIGGRAPH). arXiv is a highly reputable repository for early dissemination of research in AI and computer science.

## 1.4. Publication Year
The paper was published in **2026**.

## 1.5. Abstract
The paper addresses the challenge of applying text-guided image editing to one-step text-to-image (T2I) models (like SD-Turbo). While these models offer unprecedented synthesis speed, existing training-free editors fail when forced into a single inference step, resulting in object distortion and loss of background consistency. This failure is attributed to the high-energy, erratic trajectories produced by naive vector arithmetic on the models' structured fields.

To solve this, the authors introduce **ChordEdit**, a model-agnostic, training-free, and inversion-free method. They recast editing as a transport problem between source and target distributions. By leveraging dynamic optimal transport theory, they derive a low-energy control strategy—a "Chord Control Field"—that is smoothed and variance-reduced. This field allows for a single, large integration step, achieving high-fidelity, real-time editing with precise edits and preserved non-edited regions.

## 1.6. Original Source Link
The official source is the arXiv preprint: **https://arxiv.org/abs/2602.19083**.
The PDF link is: **https://arxiv.org/pdf/2602.19083v2**.
The publication status is **Preprint**.

# 2. Executive Summary

## 2.1. Background & Motivation
The core problem the paper aims to solve is the **instability of one-step image editing** on modern, fast generative models.

*   **Context**: Recent advancements in generative AI have produced "one-step" T2I models (e.g., SD-Turbo, SwiftBrush-v2). These models are distilled from larger diffusion models to generate images in a single forward pass, enabling real-time synthesis.
*   **The Gap**: While generation is fast, editing these images in real-time remains difficult. Existing editing methods generally fall into two categories:
    1.  **Training-based methods**: These require training a dedicated network for inversion or editing, sacrificing flexibility and model-agnosticism.
    2.  **Training-free methods**: These typically rely on "drift differencing" (calculating the difference between the source and target vector fields). While stable in multi-step models, applying this naive approach in a single step on distilled models results in catastrophic failures—severe object distortion and the destruction of background structures.
*   **Root Cause**: The distillation process creates a highly non-linear mapping. The naive editing field (difference of two large vectors) becomes "high-energy" and erratic. Taking a single, large step with such a volatile field accumulates massive error, leading to the observed visual artifacts.

## 2.2. Main Contributions / Findings
The paper introduces **ChordEdit**, a new framework designed to stabilize one-step editing without training or inversion.

*   **Core Contribution - The Chord Control Field**: Instead of using the naive difference of drifts, the authors formulate editing as a **Dynamic Optimal Transport (OT)** problem. They derive a "Chord Control Field," which is a time-weighted average of the source and target drifts. This acts as a temporal smoothing operator, significantly reducing the energy and variance of the editing field.
*   **Methodology**: The method operates by querying the model's velocity field at specific time steps ($t$ and $t-\delta$) and computing a stable, low-energy chord connecting the source and target distributions. An optional "proximal refinement" step is added to enhance target semantics.
*   **Key Findings**:
    *   **Stability**: The Chord Control Field is mathematically proven to be an $L^2$-contraction, meaning it has lower energy than the naive field. This allows for accurate single-step integration.
    *   **Efficiency**: ChordEdit achieves true real-time performance (approx. 0.38s runtime) with low VRAM usage.
    *   **Quality**: It achieves state-of-the-art trade-offs between semantic alignment (how well the edit matches the prompt) and background preservation (how well the rest of the image stays the same), outperforming both multi-step baselines and other one-step methods.
    *   **Model Agnosticism**: The method works across different model architectures (SD-Turbo, SwiftBrush-v2, InstaFlow) without retraining.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand the paper, several foundational concepts in generative modeling are required:

*   **Diffusion Models & Probability Flow ODEs**: Traditional diffusion models generate images by iteratively denoising random noise. This process can be described as a Stochastic Differential Equation (SDE). Alternatively, it can be framed as an Ordinary Differential Equation (ODE) known as a **Probability Flow ODE**. In this formulation, there is a "velocity" or "drift" field $v(x_t, t)$ that dictates how a particle (image state $x_t$) moves from noise ($t=0$) to data ($t=1$).
    *   *Formula*: $\frac{dx_t}{dt} = v(x_t, t)$.
    *   *Relevance*: One-step- models are often distilled to approximate the solution of this ODE in a single step, effectively learning a direct trajectory.

*   **Text-to-Image (T2I) Models**: These are generative models conditioned on text prompts $c$. The velocity field becomes conditional: $v(x_t, t, c)$.

*   **Distillation**: This is the process of compressing a large, slow model (teacher) into a small, fast model (student). In this context, "Rectified Flow" or "Consistency Distillation" techniques are used to train a student model that can predict the velocity to jump directly from noise to image in one step.

*   **Optimal Transport (OT)**: A mathematical theory focused on finding the most efficient way to move mass from one distribution to another (minimizing work/energy). The **Benamou-Brenier** formulation specifically looks at the dynamic path (velocity field) that achieves this transport with minimum kinetic energy.

## 3.2. Previous Works
The paper discusses several categories of prior work:

*   **GAN-based Editing**: Early methods used GANs (Generative Adversarial Networks) for editing by traversing latent spaces. While intuitive, they struggled with high-resolution real-world images.
*   **Multi-step Diffusion Editing**:
    *   **Prompt-to-Prompt / MasaCtrl**: Methods that control the generation process via cross-attention maps. They often require iterative inversion and sampling (30-50 steps), making them slow.
    *   **FlowEdit / InfEdit**: These are training-free, inversion-free methods that compute the editing direction as the difference between the drifts of the source and target prompts ($\Delta v = v_{tar} - v_{src}$). They work well in multi-step settings because the errors average out over many small steps. However, the paper highlights that they fail in the one-step limit.
*   **Few-step / Accelerated Editing**:
    *   **TurboEdit / InstantEdit**: Methods designed for faster models (like SDXL-Turbo) that use 4-8 steps. They are faster than traditional methods but still not "instant" (one-step).
*   **One-step Editing**:
    *   **SwiftEdit**: A state-of-the-art one-step method. However, it relies on training a dedicated inversion network to map the image back to noise, sacrificing model-agnosticism.

## 3.3. Technological Evolution
The field has evolved from **slow, high-fidelity multi-step diffusion** (DDPM, Stable Diffusion v1) to **fast, high-fidelity one-step models** (SD-Turbo, InstaFlow). However, the editing capabilities have lagged. Editing techniques were ported from multi-step to one-step naively, failing due to the mathematical differences in how the models represent trajectories (iterative refinement vs. direct distillation). This paper represents the next step: designing editing algorithms specifically for the dynamics of one-step models.

## 3.4. Differentiation Analysis
The core differentiation of ChordEdit lies in its **theoretical foundation** and **control strategy**:
*   **vs. Naive Drift (FlowEdit/InfEdit)**: Naive methods use instantaneous differencing ($\Delta v$). ChordEdit uses a **time-averaged "Chord" field** derived from Optimal Transport. This smoothing reduces the "energy" (magnitude) of the control signal, preventing the explosion of errors in a single large step.
*   **vs. Training-based (SwiftEdit)**: SwiftEdit relies on a learned, model-specific inversion. ChordEdit is **training-free and inversion-free**, making it a "black-box" plug-and-play solution for any compatible T2I model.
*   **vs. Multi-step**: ChordEdit achieves comparable quality to multi-step methods but with a fraction of the computation (1-2 NFE vs. 50-100 NFE).

# 4. Methodology

## 4.1. Principles
The core principle of ChordEdit is to view image editing not as a simple vector subtraction, but as a **transport problem**. We want to move a probability distribution of images defined by a source prompt $c_{src}$ to a distribution defined by a target prompt $c_{tar}$.

The method relies on **Dynamic Optimal Transport (OT)** theory. The "ideal" editing field would be the one that minimizes the kinetic energy required to transport the mass. However, we cannot observe this ideal field directly. We can only observe a "noisy proxy" via the model's outputs.

The **Chord Control Field** is proposed as a low-energy estimator for this ideal field. It is constructed by smoothing the observable proxy field over a small time window $[t-\delta, t]$. This smoothing acts as a variance reduction technique, creating a stable trajectory that can be traversed in a single large step.

## 4.2. Core Methodology In-depth

### 4.2.1. The Observable Model
First, the paper establishes how to query the pre-trained model. A one-step model defines a conditional probability flow ODE:
\$
\frac{dx_t}{dt} = v(x_t, t, c)
\$
where $x_t$ is the image state at time $t$, and $c$ is the text prompt.

To edit, we conceptually want to apply a control field that shifts the source trajectory to the target trajectory. The naive approach is to simply take the difference of the drifts:
\$
\Delta v(x_t, t) = v(x_t, t, c_{tar}) - v(x_t, t, c_{src})
\$
However, as established, this is unstable.

The paper defines an **Observable Proxy Field** $\mathbf{R}$. Since we cannot query the model at arbitrary continuous times $t$ for a fixed image $x_\tau$ (the source image), we query it at a synthetic noisy state $z$ derived from $x_\tau$ via a noising kernel $K_t$.
\$
\mathbf{R}(x_\tau, t) = \mathbb{E}_{z \sim K_t(\cdot|x_\tau)} [ \mathcal{B}_t ( Q(z, t, c_{tar}) - Q(z, t, c_{src}) ) ]
\$
*   `Q(z, t, c)`: The model's output (e.g., predicted noise or velocity).
*   $\mathcal{B}_t$: A linear map to convert the model's output units into velocity/drift units.
*   $\mathbf{R}$: The expected residual field, representing the observable difference between target and source dynamics.

### 4.2.2. The Optimal Transport Formulation
The authors frame the editing problem using the Benamou-Brenier dynamic OT objective. We seek a vector field $u_t(x)$ that transports the source density $\rho_1$ (distribution of source images) to the target density $\rho_0$ (distribution of target images) while minimizing the kinetic energy:
\$
\min_{\rho, u} \int_0^1 \int \frac{1}{2} \| u_t(x) \|^2 \rho_t(x) \,dx\,dt
\$
subject to the continuity equation $\partial_t \rho_t + \nabla \cdot (\rho_t u_t) = 0$.

Since the true optimal field $u_t$ is unknown, we treat the observable $\mathbf{R}$ as a noisy measurement: $\mathbf{R} = u_t + \varepsilon_t$.

### 4.2.3. Deriving the Chord Control Field
To find a stable estimate $\hat{u}_t$ for the true field $u_t$, the authors minimize a strictly convex quadratic surrogate objective $\Phi_t$ over a small time window $[t-\delta, t]$.

The objective function balances a recursive energy prior (based on the previous estimate $\hat{u}_{t-\delta}$) against agreement with the new measurements $\mathbf{R}$:
\$
\Phi_t(u; x_\tau) = t \| u - \hat{u}_{t-\delta}(x_\tau) \|^2 + \int_{t-\delta}^t \| u - \mathbf{R}(x_\tau, \xi) \|^2 d\xi
\$
*   The first term $t \| u - \hat{u}_{t-\delta} \|^2$ acts as a prior, pulling the estimate towards the previous state to ensure temporal consistency.
*   The second term $\int \| u - \mathbf{R} \|^2 d\xi$ is a data fidelity term, ensuring the estimate fits the recent observations.

    To find the minimizer, we set the gradient $\nabla_u \Phi_t = 0$. Solving this yields the unique minimizer $u_t^\star$:
\$
u_t^\star(x_\tau) = \frac{t}{t + \delta} \hat{u}_{t-\delta}(x_\tau) + \frac{1}{t + \delta} \int_{t-\delta}^t \mathbf{R}(x_\tau, \xi) d\xi
\$
This is an exact solution under the model's assumptions.

For a practical, causal online implementation, the authors apply first-order approximations:
1.  $\hat{u}_{t-\delta}(x_\tau) \approx \mathbf{R}(x_\tau, t-\delta)$
2.  $\int_{t-\delta}^t \mathbf{R}(x_\tau, \xi) d\xi \approx \delta \mathbf{R}(x_\tau, t)$

    Substituting these into the minimizer formula gives the **Chord Control Field** estimator used in the algorithm:
\$
\hat{u}_t(x_\tau) = \frac{t \mathbf{R}(x_\tau, t-\delta) + \delta \mathbf{R}(x_\tau, t)}{t + \delta}
\$
This formula is the heart of the method. It computes a weighted average of the residual field at the current time $t$ and the previous time $t-\delta$. This temporal smoothing acts as a low-pass filter on the erratic control signal, reducing its energy and variance.

The following figure illustrates the stability comparison between the naive approach and ChordEdit:

![img-3.jpeg](images/4.jpeg)
*该图像是图表，展示了多步简单漂移编辑的过程。在图中，$N(0, I)$ 表示初始分布，箭头表示编辑过程中的步骤，包括从源点 $x_{sec}$ 到目标点 $x_{tar}$ 的路径。底部展示了编辑效果的对比。*

Figure 4. Comparison of editing field stability. (a) Multi-step Simple Drift: In conventional multi-step diffusion, the iterative application of the simple drift $\Delta v$ ensures a stable trajectory. (b) One-step Simple Drift: In distilled models, the naive field $\Delta v(x_{t}, t)$ is high-energy and volatile. A single, large integration step (solid arrow) accumulates significant error and deviates significantly. (c) Editing by ChordEdit (Ours): We derive a stable, low-energy Chord Control Field by time-averaging the observable fields $\mathbf{R}(x_{\tau}, t)$ and $\mathbf{R}(x_{\tau}, t - \delta)$. This smoothed field facilitates an accurate, single-step transport (red arrow) that faithfully reaches the target $x_{\mathrm{tar}}$.

### 4.2.4. Proximal Refinement
After the transport step, the method includes an optional "proximal refinement" to boost the semantic strength of the edit. This is a single forward pass using only the target prompt $c_{tar}$ at a specific time $t_c$.
\$
\operatorname{prox}(x^{\text{pred}}, t_{\mathrm{c}}, c_{\text{tar}}) = \mathcal{B}_{t_{\mathrm{c}}} Q(x^{\text{pred}}, t_{\mathrm{c}}, c_{\text{tar}})
\$
This step helps "sharpen" the image to align better with the target semantics without requiring re-inversion.

The effect of this refinement is visualized below:

![img-7.jpeg](images/8.jpeg)
*该图像是图示，展示了真实图像与经过不同处理后的图像效果。如左侧为原图，中间为未使用修正的图像，右侧为使用修正后的图像，凸显目标编辑语义的增强。*

Figure 6. Effect of the Proximal Refinement. The refinement step enhances the target editing semantics.

### 4.2.5. Algorithm Summary
The complete process is summarized in Algorithm 1:
1.  **Input**: Source image $x_{src}$, prompts $c_{src}, c_{tar}$, time parameters $t, \delta$, and refinement time $t_c$.
2.  **Compute Chord Field**: Calculate the smoothed field $\tilde{u}$ using the formula derived above.
3.  **Transport**: Update the image: $x^{pred} = x_{in} + \lambda \tilde{u}$ (where $\lambda$ is a step scale).
4.  **Refine**: Apply the proximal refinement to get the final $x_{tar}$.

    This 1-NFE (Number of Function Evaluations) transport + 1-NFE refinement results in a highly efficient 2-NFE total process.

# 5. Experimental Setup

## 5.1. Datasets
The experiments are conducted on the **PIE-bench** (Prompt-based Image Editing Benchmark).
*   **Source & Scale**: PIE-bench is a standard dataset for instruction-based image editing containing **700 samples** distributed across **10 distinct editing categories** (e.g., object replacement, style transfer).
*   **Characteristics**: Each instance provides a source image, a pair of textual prompts (source and target), and a precise ground-truth mask delineating the edit region.
*   **Usage**: It is chosen because it allows for rigorous evaluation of both semantic alignment (did the edit happen?) and background preservation (did only the edit region change?).

## 5.2. Evaluation Metrics
The paper evaluates performance using two main axes: Background Fidelity and Semantic Alignment.

### 5.2.1. Background Fidelity Metrics
These metrics measure how well the non-edited regions are preserved.

*   **Peak Signal-to-Noise Ratio (PSNR)**:
    *   **Conceptual Definition**: PSNR is a traditional metric measuring the quality of reconstruction. It calculates the ratio between the maximum possible power of a signal and the power of corrupting noise. In editing, it compares the pixel values of the original background to the edited background. Higher is better.
    *   **Mathematical Formula**:
        \$
        \text{PSNR} = 10 \cdot \log_{10}\left(\frac{\text{MAX}_I^2}{\text{MSE}}\right)
        \$
    *   **Symbol Explanation**:
        *   $\text{MAX}_I$: The maximum possible pixel value of the image (e.g., 255 for 8-bit images).
        *   $\text{MSE}$: The Mean Squared Error between the original and edited images.

*   **Mean Squared Error (MSE)**:
    *   **Conceptual Definition**: The average of the squares of the errors (the average squared difference between the estimated values and the actual value). Lower is better.
    *   **Mathematical Formula**:
        \$
        \text{MSE} = \frac{1}{mn} \sum_{i=0}^{m-1} \sum_{j=0}^{n-1} [I(i, j) - K(i, j)]^2
        \$
    *   **Symbol Explanation**:
        *   `I, K`: Two images (original and edited) of size $m \times n$.

*   **Learned Perceptual Image Patch Similarity (LPIPS)**:
    *   **Conceptual Definition**: A deep-learning based metric that measures the perceptual similarity between two images. Unlike PSNR, it aligns with human perception, focusing on structural and textural changes rather than just pixel differences. Lower is better.
    *   **Mathematical Formula**:
        \$
        LPIPS(x, x_0) = \sum_{l} \frac{1}{H_l W_l} \sum_{i,j} w_l \| \hat{y}_{i,j}^l - \hat{y}_{0, i,j}^l \|_2^2
        \$
    *   **Symbol Explanation**:
        *   $x, x_0$: The two images being compared.
        *   $l$: Index over the layers of a pre-trained VGG network.
        *   $H_l, W_l$: Height and width of the feature maps at layer $l$.
        *   $\hat{y}^l$: The normalized feature maps at layer $l$.
        *   $w_l$: A weight assigned to layer $l$.

### 5.2.2. Semantic Alignment Metrics
These metrics measure how well the edited image matches the target text prompt.

*   **CLIP Score**:
    *   **Conceptual Definition**: A metric utilizing the CLIP (Contrastive Language-Image Pre-training) model. It measures the cosine similarity between the feature embedding of the image and the text embedding of the prompt. Higher is better. The paper uses "CLIP-Whole" (entire image) and "CLIP-Edited" (masked region only).
    *   **Mathematical Formula**:
        \$
        \text{Score} = \frac{I^T}{\|I\| \|T\|}
        \$
    *   **Symbol Explanation**:
        *   $I$: The normalized feature vector of the image from the CLIP vision encoder.
        *   $T$: The normalized feature vector of the text from the CLIP text encoder.

## 5.3. Baselines
The paper compares against a comprehensive set of baselines:
*   **Multi-step**: DDIM + MasaCtrl, Direct Inversion + MasaCtrl, DDIM + PnP, FlowEdit (SD3).
*   **Few-step**: TurboEdit (SDXL-Turbo), InfEdit (SD1.4), InstantEdit (PeRFlow-SD1.5).
*   **One-step**: SwiftEdit (SwiftBrush-v2).

    These baselines are representative of the different paradigms: attention-based control, inversion-based, differential-based, and training-based one-step editing.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The paper demonstrates that ChordEdit achieves a state-of-the-art balance between efficiency and quality.

*   **Quantitative Analysis**: Looking at Table 1, ChordEdit (SD-Turbo) achieves a **PSNR of 22.20** and a **CLIP-Edited score of 22.96**.
    *   Compared to **SwiftEdit** (the other one-step method), ChordEdit has higher PSNR (22.20 vs 21.71) and higher CLIP-Edited (22.96 vs 21.85), while being faster (0.38s vs 0.54s) and using significantly less VRAM (6988 MB vs 15060 MB).
    *   Compared to **FlowEdit** (a multi-step baseline), ChordEdit is much faster (0.38s vs 7.22s) with comparable background consistency (PSNR 22.20 vs 22.17) and competitive semantics.
*   **Qualitative Analysis**: As shown in Figure 7, ChordEdit produces clean, photorealistic edits. Unlike the naive drift method (shown in Figure 3), which suffers from "object distortion" and "background breakup," ChordEdit maintains the structure of the non-edited regions (e.g., the background in the "cat" or "horse" examples) while accurately applying the semantic change.

    The following are the results from Table 1 of the original paper:

    <table>
    <thead>
    <tr>
    <th rowspan="2">Type</th>
    <th rowspan="2">Method</th>
    <th colspan="3">Consistency</th>
    <th colspan="2">CLIP Semantics</th>
    <th colspan="2">Properties</th>
    <th colspan="4">Efficiency</th>
    </tr>
    <tr>
    <th>PSNR↑</th>
    <th>MSE⊕↓</th>
    <th>LPIPS⊕↓</th>
    <th>Whole↑</th>
    <th>Edited↑</th>
    <th>T-free</th>
    <th>I-free</th>
    <th>Step↓</th>
    <th>NFE↓</th>
    <th>Runtime(s)↓</th>
    <th>VRAM(MiB)↓</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td rowspan="5">Multi-step (≥ 30 steps)</td>
    <td>DDIM + MasaCtrl [3, 30]</td>
    <td>21.25</td>
    <td>8.58</td>
    <td>106.59</td>
    <td>24.13</td>
    <td>21.13</td>
    <td>✓</td>
    <td>✗</td>
    <td>50</td>
    <td>100</td>
    <td>55.20</td>
    <td>12272</td>
    </tr>
    <tr>
    <td>Direct Inversion + MasaCtrl [3, 11]</td>
    <td>21.78</td>
    <td>7.99</td>
    <td>87.38</td>
    <td>24.42</td>
    <td>21.38</td>
    <td>✓</td>
    <td>✗</td>
    <td>50</td>
    <td>100</td>
    <td>79.10</td>
    <td>12272</td>
    </tr>
    <tr>
    <td>DDIM + PnP [30, 33]</td>
    <td>21.26</td>
    <td>8.42</td>
    <td>113.58</td>
    <td>25.45</td>
    <td>22.54</td>
    <td>✓</td>
    <td>✗</td>
    <td>50</td>
    <td>100</td>
    <td>28.01</td>
    <td>9262</td>
    </tr>
    <tr>
    <td>Direct Inversion + PnP [11, 33]</td>
    <td>21.43</td>
    <td>8.10</td>
    <td>106.26</td>
    <td>25.48</td>
    <td>22.63</td>
    <td>✓</td>
    <td>✗</td>
    <td>50</td>
    <td>100</td>
    <td>28.03</td>
    <td>9262</td>
    </tr>
    <tr>
    <td>FlowEdit (SD3) [14]</td>
    <td>22.17</td>
    <td>7.69</td>
    <td>104.81</td>
    <td>26.64</td>
    <td>23.69</td>
    <td>✓</td>
    <td>✓</td>
    <td>33</td>
    <td>33</td>
    <td>7.22</td>
    <td>17140</td>
    </tr>
    <tr>
    <td rowspan="3">Few-step (4 steps)</td>
    <td>TurboEdit (SDXL-Turbo) [6]</td>
    <td>21.44</td>
    <td>9.49</td>
    <td>108.60</td>
    <td>24.66</td>
    <td>21.79</td>
    <td>✓</td>
    <td>✓</td>
    <td>4</td>
    <td>4</td>
    <td>2.69</td>
    <td>13826</td>
    </tr>
    <tr>
    <td>InfEdit (SD1.4) [36]</td>
    <td>24.14</td>
    <td>6.82</td>
    <td>55.69</td>
    <td>24.89</td>
    <td>21.88</td>
    <td>✓</td>
    <td>✓</td>
    <td>4</td>
    <td>4</td>
    <td>1.41</td>
    <td>6502</td>
    </tr>
    <tr>
    <td>InstantEdit (PeRFlow-SD1.5) [7]</td>
    <td>23.80</td>
    <td>4.21</td>
    <td>60.92</td>
    <td>24.97</td>
    <td>21.82</td>
    <td>✓</td>
    <td>✗</td>
    <td>4</td>
    <td>8</td>
    <td>1.30</td>
    <td>16270</td>
    </tr>
    <tr>
    <td rowspan="4">One-step</td>
    <td>SwiftEdit (SwiftBrush-v2) [24]</td>
    <td>21.71</td>
    <td>8.22</td>
    <td>91.22</td>
    <td>24.93</td>
    <td>21.85</td>
    <td>✗</td>
    <td>✗</td>
    <td>1</td>
    <td>2</td>
    <td>0.54</td>
    <td>15060</td>
    </tr>
    <tr>
    <td>ChordEdit (SwiftBrush-v2)</td>
    <td>22.04</td>
    <td>7.13</td>
    <td>111.22</td>
    <td>25.12</td>
    <td>22.58</td>
    <td>✓</td>
    <td>✓</td>
    <td>1</td>
    <td>2</td>
    <td>0.38</td>
    <td>6988</td>
    </tr>
    <tr>
    <td>ChordEdit (w/o prox, SD-Turbo)</td>
    <td>23.89</td>
    <td>5.05</td>
    <td>88.36</td>
    <td>24.97</td>
    <td>21.87</td>
    <td>✓</td>
    <td>✓</td>
    <td>1</td>
    <td>1</td>
    <td>0.20</td>
    <td>6988</td>
    </tr>
    <tr>
    <td>ChordEdit (SD-Turbo)</td>
    <td>22.20</td>
    <td>6.84</td>
    <td>128.25</td>
    <td>25.58</td>
    <td>22.96</td>
    <td>✓</td>
    <td>✓</td>
    <td>1</td>
    <td>2</td>
    <td>0.38</td>
    <td>6988</td>
    </tr>
    </tbody>
    </table>

    ![img-8.jpeg](images/9.jpeg)
    *该图像是一个比较编辑结果的示意图，展示了不同方法在一次性和多步骤编辑中的表现。第一列为真实图像，随后是多步骤和少数步骤的方法，最后是基于ChordEdit的一步编辑结果，体现了在不同编辑场景下的可视化效果。*

Figure 7. Comparison of edited results. Real images are in the first column. Prompts are noted under each row.

## 6.2. Ablation Studies / Parameter Analysis
The authors conduct detailed ablation studies to validate the design choices.

### 6.2.1. Effect of the Chord Control Field ($\delta$)
The parameter $\delta$ controls the temporal smoothing window.
*   **Naive Baseline ($\delta=0$)**: Setting $\delta=0$ degenerates the Chord field into the naive drift difference. As shown in Figure 9 (top), as the step count $S \to 1$, the energy of the naive field spikes, and the background consistency (PSNR) collapses.
*   **ChordEdit ($\delta=0.15$)**: With smoothing, the energy remains low and stable. Figure 9 (bottom) shows that ChordEdit strictly Pareto-dominates the naive baseline, achieving better semantic alignment (CLIP) for any given level of perceptual distortion (LPIPS).

    ![img-10.jpeg](images/11.jpeg)
    *该图像是图表，展示了ChordEdit稳定性与步骤的关系。上方分别显示了能量与步骤的关系以及PSNR与步骤的关系，红色表示ChordEdit（$eta = 0.15$），蓝色表示基础方法（$eta = 0$）。下方分析了感知-语义搜索空间及Pareto前沿主导关系，表明ChordEdit在任何感知失真水平下都优于基础方法。*

Figure 9. (top) ChordEdit Stability as a function of Integration Steps. We compare ChordEdit ($\delta = 0.15$, red) against the naive baseline ($\delta = 0$, blue). The naive field's energy spikes as step $S \rightarrow 1$, confirming its unsuitability for large steps. ChordEdit's energy remains low. Consequently, the naive method's background consistency (PSNR) collapses, while ChordEdit maintains high PSNR. (bottom) Analysis of the Perceptual-Semantic Trade-off. Our method ($\delta \neq 0$, red) strictly Pareto-dominates the naive baseline ($\delta = 0$, blue), consistently achieving superior semantic alignment for any given level of perceptual distortion.

### 6.2.2. Number of Noise Samples ($n$)
Standard stochastic solvers often use multiple noise samples ($n > 1$) to reduce variance. The paper hypothesizes that the Chord field's intrinsic smoothing makes this unnecessary.
*   **Results**: Figure 11 shows that increasing $n$ from 1 to 4 yields negligible marginal returns. The Pareto fronts for $n=1, 2, 3, 4$ are nearly overlapping.
*   **Robustness**: The $n=1$ configuration is robust to random seeds, with tight distributions of CLIP and PSNR scores (low Coefficient of Variation). This confirms that ChordEdit achieves high stability without the computational cost of multiple samples.

    ![img-12.jpeg](images/13.jpeg)
    *该图像是图表，展示了ChordEdit与原始方法在LPIPS和CLIP编辑结果上的帕累托支配关系。左侧为LPIPS-CLIP的帕累托前沿比较，右侧为CLIP和PSNR在20个种子下的直方图，反映了ChordEdit在单噪声条件下的稳定性和一致性。*

Figure 11. Pareto dominance and Seed robustness. Left: LPIPS-CLIP Pareto fronts [37] comparing ChordEdit (solid) to the naive baseline (dashed). Shaded regions denote the envelope across seeds. Fronts for ChordEdit with $n = 1 \ldots 4$ are nearly overlapping and dominate the naive counterparts, indicating negligible marginal returns from multi-noise. Right: histograms of CLIP-Edited and PSNR across 20 seeds for single-noise ($n = 1$). Both distributions are tight (CLIP CoV $0.20\%$, PSNR CoV $0.07\%$), confirming that ChordEdit one noise is effectively insensitive to the random seed.

### 6.2.3. Transport vs. Refinement
Table 2 analyzes the contribution of the transport step and the proximal refinement.
*   **Transport Only (w/o prox)**: Achieves high PSNR (23.89) but lower CLIP-Edited (21.87). This represents the "safe," structure-preserving transport.
*   **With Refinement (w/ prox)**: PSNR drops slightly to 22.20, but CLIP-Edited jumps to 22.96. This confirms the refinement step's role in boosting semantics at a minor cost to fidelity.

    <table>
    <thead>
    <tr>
    <th rowspan="2">Method</th>
    <th colspan="2">Naive (δ = 0)</th>
    <th colspan="2">Ours (δ = 0.15)</th>
    <th rowspan="2">NFE</th>
    </tr>
    <tr>
    <th>PSNR ↑</th>
    <th>CLIP-Edited ↑</th>
    <th>PSNR ↑</th>
    <th>CLIP-Edited ↑</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>w/o prox</td>
    <td>21.89</td>
    <td>20.83</td>
    <td>23.89</td>
    <td>21.87</td>
    <td>1</td>
    </tr>
    <tr>
    <td>w/ prox</td>
    <td>21.38</td>
    <td>21.96</td>
    <td>22.20</td>
    <td>22.96</td>
    <td>2</td>
    </tr>
    </tbody>
    </table>

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper successfully introduces **ChordEdit**, a novel framework for real-time, one-step image editing. By recasting editing as a transport problem and applying Dynamic Optimal Transport theory, the authors derive a "Chord Control Field." This field effectively stabilizes the high-energy trajectories inherent to one-step generative models. The method is training-free, inversion-free, and model-agnostic. Experiments on PIE-bench demonstrate that ChordEdit achieves state-of-the-art efficiency (0.38s runtime) while maintaining high background preservation and semantic fidelity, outperforming existing one-step and few-step baselines.

## 7.2. Limitations & Future Work
*   **Limitations**: The authors acknowledge that the method relies on specific hyperparameters ($t, \delta, \lambda, t_c$). While defaults are provided, optimal performance might require tuning for specific model architectures or types of edits. Additionally, while the method preserves background well, extremely complex structural edits might still pose challenges.
*   **Future Work**: The paper suggests exploring the application of this low-energy transport principle to other generative tasks, such as video editing or 3D generation, where stability in single-step or few-step regimes is also crucial. Further theoretical work on tightening the bounds of the OT formulation could also be beneficial.

## 7.3. Personal Insights & Critique
*   **Innovation**: The application of Optimal Transport theory to stabilize the editing field is a theoretically elegant and practically effective solution. The distinction between "naive drift" and "low-energy chord" provides a clear intuition for why previous methods failed on one-step models.
*   **Practicality**: The fact that the method works as a "black-box" on multiple model architectures (SD-Turbo, SwiftBrush, InstaFlow) is a significant strength. It lowers the barrier to adoption for practitioners using different fast backbones.
*   **Efficiency**: The result that $n=1$ noise sample is sufficient is a major practical win. It removes the need for expensive Monte Carlo estimation loops, contributing to the "true real-time" capability.
*   **Potential Issue**: The method introduces several parameters ($t, \delta, t_c$). While the paper provides a sensitivity analysis, a user might find the need to tune these for a specific new model slightly cumbersome compared to a completely parameter-free approach. However, the provided defaults seem robust across the tested models.