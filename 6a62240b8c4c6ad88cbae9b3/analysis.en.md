# 1. Bibliographic Information

## 1.1. Title
The central topic of the paper is `HiCoGen` (Hierarchical Compositional Generative framework), a novel approach for text-to-image generation. It focuses on solving the problem of generating images from complex, hierarchical text prompts using a "Chain of Synthesis" paradigm and reinforcement learning.

## 1.2. Authors
The authors are Hongji Yang, Yucheng Zhou, Wencheng Han, Runzhou Tao, Zhongying Qiu, Jianfei Yang, and Jianbing Shen († Corresponding author).
*   **Affiliations**:
    *   $^1$ SKL-IOTSC, CIS, University of Macau.
    *   $^2$ Zhejiang ZEEKR Automobile Research & Development Co., Ltd.
*   **Research Background**: The team appears to be a collaboration between academia (University of Macau) and industry (ZEEKR), focusing on computer vision, specifically deep learning, diffusion models, and AI-driven content generation (AIGC).

## 1.3. Journal/Conference
The paper is currently available as a preprint on `arXiv` (ID: 2511.19965). It has not yet been officially published in a journal or conference proceedings at the time of this analysis.

## 1.4. Publication Year
2025 (based on the arXiv ID 2511.19965 and citation of 2025 works like Deepseek-R1).

## 1.5. Abstract
The paper addresses the limitations of existing diffusion models in generating images from complex, hierarchical prompts (issues like concept omission and confusion). The authors propose `HiCoGen`, a framework built on a novel `Chain of Synthesis (CoS)` paradigm. This approach uses a Large Language Model (LLM) to decompose complex prompts into minimal semantic units and synthesizes them iteratively, using previous generation steps as visual context. To optimize this, they introduce a reinforcement learning (RL) framework with a novel `Decaying Stochasticity Schedule` to improve exploration and a hierarchical reward mechanism for supervision. They also introduce `HiCoPrompt`, a new benchmark for evaluating hierarchical text-to-image generation. Experiments show `HiCoGen` outperforms existing methods in concept coverage and compositional accuracy.

## 1.6. Original Source Link
*   **arXiv Abstract**: https://arxiv.org/abs/2511.19965
*   **PDF Link**: https://arxiv.org/pdf/2511.19965.pdf
*   **Publication Status**: Preprint.

# 2. Executive Summary

## 2.1. Background & Motivation
*   **Core Problem**: Current state-of-the-art text-to-image (T2I) diffusion models (like Stable Diffusion XL, FLUX) excel at generating high-quality images for simple prompts. However, they struggle significantly with "complex prompts" that involve multiple objects, detailed attributes, and hierarchical structures (e.g., "one person holding an object standing next to another person..."). The core issues are:
    1.  **Concept Missing**: The model ignores parts of the prompt.
    2.  **Concept Confusion**: The model mixes up attributes between different objects.
    3.  **Poor Compositionality**: The spatial and logical relationships between objects are incorrect.
*   **Why It Matters**: As generative AI becomes more integrated into creative workflows, the ability to handle complex, nuanced instructions is critical. The "semantic gap" between complex textual descriptions and the holistic generation process of current models is a major bottleneck.
*   **Entry Point**: The authors draw inspiration from Large Language Models (LLMs), which use techniques like `Chain-of-Thought (CoT)` to break down complex reasoning problems. Instead of the standard "monolithic" generation (generating the whole image at once based on the full text), they propose a progressive, step-by-step construction process—visual synthesis as a chain of operations.

## 2.2. Main Contributions / Findings
*   **Chain of Synthesis (CoS) Paradigm**: The introduction of a new generation paradigm where a complex prompt is decomposed into minimal semantic units by an LLM. The image is built iteratively, with each step using the previously generated image as a visual context for the next step.
*   **HiCoGen Framework**: The first concrete implementation of CoS for T2I models, specifically designed to handle hierarchical and relational structures.
*   **Reinforcement Learning Optimization**:
    *   **Decaying Stochasticity Schedule**: A theoretical contribution proving that sample diversity (crucial for RL exploration) is maximized by concentrating stochasticity (randomness) in the early stages of generation. They implement this as a cosine decay schedule.
    *   **Hierarchical Reward Mechanism**: A novel reward system that evaluates images at three levels: global (overall quality), subject (fidelity of specific objects), and relationship (interaction between objects).
*   **HiCoPrompt Benchmark**: A new dataset of 3,000 test prompts and 12,000 training prompts with explicit hierarchical structures, designed to rigorously test compositional capabilities.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp the following concepts:

*   **Diffusion Models**: These are generative models that learn to reverse a process of gradually adding noise to data. Imagine taking a clear image and slowly turning it into static noise. A diffusion model learns to take that static noise and step-by-step "denoise" it back into a coherent image. This paper specifically uses `Rectified Flow` (a type of flow-matching model), which formulates this process as an ordinary differential equation (ODE) moving from noise to data.
*   **Latent Space**: Instead of working directly with pixels, modern models (like SDXL) work in a compressed "latent" space, a lower-dimensional representation of the image that captures its essential features.
*   **Large Language Models (LLMs)**: AI models (like GPT-4 or Qwen) trained on vast amounts of text to understand and generate human-like text. They are capable of reasoning and decomposition.
*   **Reinforcement Learning (RL)**: A machine learning paradigm where an agent learns to make decisions by performing actions and receiving rewards or penalties. In this context, the "agent" is the image generator, the "action" is the sampling/denoising steps, and the "reward" is how good the final image looks.
*   **GRPO (Group Relative Policy Optimization)**: A specific RL algorithm popularized by DeepSeek-R1. Unlike standard PPO (Proximal Policy Optimization), which requires a separate "critic" model to estimate value, GRPO estimates the advantage (how much better an action was than average) by sampling a group of outputs at once and comparing them to the group's mean score.
*   **Chain-of-Thought (CoT)**: A prompting technique where LLMs are encouraged to "show their work" by breaking down a problem into intermediate steps before giving a final answer.

## 3.2. Previous Works
The paper categorizes related work into three main areas:

1.  **Text-to-Image Diffusion Models**:
    *   **Key Models**: LDM (Latent Diffusion Models), SDXL, SD3 (Stable Diffusion 3), DiT (Diffusion Transformers), FLUX.
    *   **Gap**: While these produce high-fidelity images, they fail on complex, multi-entity prompts due to the large semantic gap between the long text and the holistic image generation.
    *   **Controllability Attempts**: Works like ControlNet or IP-Adapter try to add control via spatial maps or image inputs, but they don't inherently solve the semantic decomposition of complex text.

2.  **Subject-Driven Diffusion Models**:
    *   **Key Models**: DreamBooth, Custom Diffusion, Textual Inversion.
    *   **Focus**: These allow generating a *specific* person or object (a subject) provided by the user.
    *   **Gap**: They often struggle when multiple custom subjects are involved or when the prompt describes complex interactions between them. "In-Context Generation" methods (like MS-Diffusion) attempt this but still suffer from concept missing.

3.  **Diffusion Reinforcement Learning**:
    *   **Key Models**: DDPO, Diffusion-DPO, DPOK.
    *   **Focus**: Aligning diffusion models with human preferences (e.g., making images more aesthetic) using RL.
    *   **Gap**: Previous methods often treat the generation as a monolithic process. This paper applies RL specifically to optimize the *compositional pathway* and addresses the issue of limited exploration in standard diffusion samplers.

## 3.3. Technological Evolution
The field has evolved from simple GANs to Diffusion Models, which offer better stability and quality. The focus has shifted from "any image" to "accurate image" (alignment). Initially, alignment meant matching the general style. Now, it means precise compositional accuracy (getting the right objects in the right places with the right attributes). This paper represents a shift from "inference-time scaling" (just doing more denoising steps) to "content-level scaling" (changing *how* the content is constructed, akin to LLM reasoning).

## 3.4. Differentiation Analysis
Unlike standard T2I models that try to solve the complex prompt in one go, `HiCoGen` explicitly breaks the problem down. Unlike standard subject-driven models that might paste subjects together, `HiCoGen` uses a rigorous RL framework with a theoretically grounded sampling schedule to ensure the integration is natural and the attributes are correct. The key differentiator is the combination of `Chain of Synthesis` with the `Decaying Stochasticity Schedule` for RL optimization.

# 4. Methodology

## 4.1. Principles
The core principle of `HiCoGen` is to transform the difficult problem of generating a complex scene from a long text into a series of easier problems: generating a simple scene, then adding elements one by one.
1.  **Decomposition**: Use an LLM to break a complex prompt into a list of subjects and their attributes.
2.  **Iterative Synthesis**: Generate the first subject/scene. Then, use that generated image as a "reference" or "context" to generate the next subject into the scene, and so on.
3.  **Optimization via RL**: Use reinforcement learning to teach the model *how* to best combine these elements, ensuring they don't look pasted and that attributes aren't lost. A key insight here is that standard samplers are too deterministic for effective RL learning, so a new noise schedule is introduced.

## 4.2. Preliminary
Before diving into `HiCoGen`, the paper establishes the mathematical foundation for the generative model and the RL algorithm used.

**Diffusion Models (Rectified Flow):**
The paper uses Rectified Flow, which models the generation process as transforming noise into data.
*   **Forward Process**: The forward process linearly interpolates between real data $z_0$ and Gaussian noise $\epsilon$:
    $$
    \mathbf{z}_t = (1 - t) \mathbf{z}_0 + t \epsilon \tag{1}
    $$
    Here, $t$ is a time step from 0 to 1. When $t=0$, we have the image $z_0$; when $t=1$, we have noise $\epsilon$. The term $u = \epsilon - z_0$ is defined as the "velocity" in the flow matching framework.
*   **Reverse Process**: To generate an image, we start from noise and "reverse" this flow. To go from a noisy state $t$ to a less noisy state $s$, we use the estimated velocity $\hat{u}$ from the model:
    $$
    \mathbf{z}_s = \mathbf{z}_t + \hat{\mathbf{u}} \cdot (s - t) \tag{2}
    $$
    This equation updates the latent representation step-by-step until we reach $s=0$ (the clear image).

**GRPO (Group Relative Policy Optimization):**
The paper uses GRPO for optimization.
*   **Sampling**: Given a condition $c$ (the prompt), the model $\pi_{\theta_{old}}$ generates a group of outputs $\{y_1, y_2, \ldots, y_n\}$.
*   **Reward Calculation**: A reward model evaluates each output to get rewards $\{r_1, r_2, \ldots, r_n\}$.
*   **Advantage Function**: The advantage $A_i$ measures how much better output $y_i$ is compared to the average of the group. This eliminates the need for a separate value network.
    $$
    A_i = \frac{r_i - \operatorname{mean}(\{r_1, r_2, \dots, r_n\})}{\operatorname{std}(\{r_1, r_2, \dots, r_n\})} \tag{3}
    $$
*   **Objective**: The model is updated to maximize the objective function $\mathcal{J}(\theta)$, which uses a clipped surrogate objective (similar to PPO) to prevent updates that are too large:
    $$
    \begin{array}{l} 
    \mathcal{J} (\theta) = \mathbb{E} _ {\{y _ {i} \} _ {i = 1 } ^ {n} \sim \pi_ {\theta_ {\mathrm{old}}} (\cdot | \mathbf {c}), \mathbf {a} _ {t, i} \sim \pi_ {\theta_ {\mathrm{old}}} (\cdot | \mathbf {s} _ {t, i})} \\ 
    \left[ \frac {1}{n} \sum_ {i = 1 } ^ {n} \frac {1}{T} \sum_ {t = 1 } ^ {T} \min \left(\rho_ {t, i} A _ {i}, \operatorname{clip} (\rho_ {t, i}, 1 - \epsilon , 1 + \epsilon) A _ {i}\right) \right], 
    \end{array} \tag{4}
    $$
    Here, $\rho_{t,i}$ is the probability ratio between the new policy and the old policy. The clipping ensures stable training.

## 4.3. HiCoGen Framework
The `HiCoGen` framework replaces monolithic generation with the `Chain of Synthesis`.

### 4.3.1. Parse & Rewrite LLM
The first step is to handle the complex text prompt $O$. An LLM acts as a semantic parser.
*   **Decomposition**: It splits the prompt into an ordered set of subject-centric components $P^{(i)}$. Each $P^{(i)}$ can be further broken down into fine-grained components (attributes) $c^{(j)}$.
    $$
    \begin{array}{l} 
    \mathcal {O} = \{P ^ {(1)}, P ^ {(2)}, \dots , P ^ {(n)} \}, \\ 
    P ^ {(i)} = \{c ^ {(1)}, c ^ {(2)}, \dots , c ^ {(m)} \}, 
    \end{array} \tag{5}
    $$
*   **Rewriting**: The LLM rewrites the prompt for each step. Crucially, at step $i$, the prompt provides detailed description *only* for subject $i$. For subjects already generated (or yet to be generated), it uses general categorical information to avoid cluttering the generation context.

### 4.3.2. Chain of Synthesis (CoS)
This is the core generation pipeline. Standard T2I models take a concatenation of text tokens $c$ and noisy latents $z_t$ as input:
    $$
    z = \operatorname{concat} (c, z _ {t}), \tag{6}
    $$
`HiCoGen` modifies this input to include the "visual context" of previously generated subjects. Suppose we have already generated specific contents (latents) $\{z_{0}^{0}, z_{0}^{1}, \cdots, z_{0}^{m}\}$. To generate the next part, we feed these existing latents into the model along with the current sub-prompt $P^{(i)}$:
    $$
    \hat {z} = \mathrm{concat} (P ^ {(i)}, \hat {z _ {t}}, z _ {0} ^ {0}, z _ {0} ^ {1}, \dots z _ {0} ^ {m}), \tag{7}
    $$
Here, $\hat{z}$ is the input to the diffusion model. By including $z_0^0, \dots$, the model "sees" what has already been drawn. This process repeats, concatenating more generated latents until the final image is produced:
    $$
    z ^ {'} = \operatorname{concat} (\mathcal {O}, z _ {t} ^ {'}, \hat {z} _ {0} ^ {0}, \hat {z} _ {0} ^ {1}, \dots \hat {z} _ {0} ^ {n}), \tag{8}
    $$
This iterative assembly ensures that the visual representation replaces complex text descriptions, reducing the cognitive load on the text encoder and ensuring all concepts are present.

The following figure (Figure 2 from the original paper) illustrates this pipeline:

![Figure 2. The overall pipeline of our proposed HiCoGen framework. When facing a complex hierarchical compositional prompt, HiCoGen applies the Chain of Synthesis to progressively construct the image part-by-part and employs in-context generative models to assemble the different components into the final image. This ensures all the concepts in the text domain are present in the image domain.](images/2.jpg)
*该图像是示意图，展示了 HiCoGen 框架的整体流程。它描述了如何通过分步构建图像、采用上下文生成模型将文本中的概念映射至图像，确保文本域中的所有概念在图像域中得以体现。*

## 4.4. Hierarchical Reward
To guide the RL training, `HiCoGen` uses a composite reward function $R_{total}$ that evaluates the image at multiple levels of granularity:
    $$
    R _ {\mathrm{total}} = R _ {\mathrm{global}} + R _ {\mathrm{subject}} + R _ {\mathrm{relationship}} \tag{9}
    $$

### 4.4.1. Global Reward
This assesses overall image quality and alignment.
    $$
    R _ {\text { global }} = w _ {\text { clip }} \cdot S _ {\text { clip }} + w _ {h p s} \cdot S _ {\text { hps }} \tag{10}
    $$
*   $S_{clip}$: CLIP score, measuring the similarity between the text prompt and the image.
*   $S_{hps}$: Human Preference Score (v2), a metric trained on human aesthetic preferences.

### 4.4.2. Subject-Specific Reward
This focuses on the fidelity of individual subjects.
*   **Detection**: It uses `GroundingDino` (an object detection model) to find the bounding boxes of key subjects mentioned in the prompt.
*   **Crop**: The subject is cropped from the generated image ($I_{cropped}$).
*   **Visual Similarity**: It compares the cropped subject to a reference image ($I_{ref}$) using `DINOv2` embeddings.
    $$
    S _ {\mathrm{DINOv2}} = \cos (\mathrm{DINOv2} (I _ {\text {cropped }}), \mathrm{DINOv2} (I _ {\text {ref}})) \tag{11}
    $$
    Cosine similarity measures the angle between two vectors; a value of 1 means they are identical.
*   **VLM Verification**: Since embeddings might miss specific details (like color), a Vision-Language Model (VLM) is also used to check attributes.
*   **Aggregation**:
    $$
    R _ {\text { subject }} = \frac {1}{N} \sum_ {i = 1 } ^ {N} \left(w _ {\text { dino }} \cdot S _ {\text { DINOv2 }} ^ {(i)} + w _ {\text { vlm }} \cdot S _ {\text { vlm }} ^ {(i)}\right) \tag{12}
    $$

### 4.4.3. Relationship Reward
This ensures the subjects interact naturally and don't look like they were simply pasted in. It uses a VLM to judge the spatial relationships, proportions, and interactions between subjects.
    $$
    R _ {\text { relationship }} = \frac {1}{N} \sum_ {i = 1 } ^ {N} \left(S _ {\mathrm{vlm}} ^ {(i)}\right) \tag{13}
    $$

## 4.5. Decay Stochasticity Schedule
The authors identify a critical problem: standard diffusion samplers are too deterministic, providing little diversity for RL to explore. To fix this, they introduce a controllable stochasticity term $\eta(t)$ into the reverse process, turning the ODE into a Stochastic Differential Equation (SDE):
    $$
    \mathrm{d} \mathbf {z} _ {t} = \left[ \mathbf {f} (\mathbf {z} _ {t}, t) - g (t) ^ {2} \nabla_ {\mathbf {z} _ {t}} \log p _ {t} (\mathbf {z} _ {t}) \right] \mathrm{d} t + g (t) \eta (t) \mathrm{d} \mathbf {w} _ {t}, \tag{14}
    $$
Here, $\mathbf{w}_t$ is a Wiener process (random noise). The goal is to find the optimal schedule for $\eta(t)$ to maximize sample diversity.

**Theorem 1**: The paper proves that to maximize sample diversity (measured by the trace of the covariance matrix of the final samples, $\mathrm{Tr}(\mathrm{Cov}(\mathbf{z}_{0}))$), $\eta(t)$ should be a monotonically decreasing function (high at the start $t=T$, low at the end $t=0$).

*   **Intuition**: Early stages of generation ("generalization time") establish the global structure (layout, composition). Adding noise here explores different compositions. Later stages ("collapse time") refine details; adding noise here only creates grainy artifacts without changing the composition. Therefore, exploration should happen early.
*   **Mathematical Proof Sketch**: By linearizing the SDE dynamics (Assumption 1) and noting that the system becomes increasingly "contractive" (suppressing changes) as $t \to 0$ (Assumption 2), they show that the impact of a perturbation (noise) is maximized if applied early.
    The final covariance is derived as:
    $$
    \pmb {\Sigma} _ {0} = \int_ {0} ^ {T} \pmb {\Phi} (0, s) \left(g (s) ^ {2} \eta (s) ^ {2} \mathbf {I}\right) \pmb {\Phi} (0, s) ^ {\top} d s, \tag{15}
    $$
    where $\Phi$ is the state transition matrix. The weight `W(s)`, representing the impact of noise at time $s$, is higher at earlier times ($s=T$). Thus, the budget of noise $\int \eta(t)^2 dt$ should be allocated to earlier times.

**Implementation**: They implement this optimal schedule using a cosine decay on Rectified Flow:
    $$
    \begin{array}{c} 
    \eta (t) = \eta_ {\min} + \frac {1}{2} (\eta_ {\max} - \eta_ {\min}) \left(1 + \cos \left(\frac {\pi (T _ {\max} - t)}{T _ {\max}}\right)\right), \\ 
    t \in [ 0, T _ {\max} ]. 
    \end{array} \tag{17}
    $$
This ensures high exploration at the beginning of the sampling chain and high fidelity at the end.

# 5. Experimental Setup

## 5.1. Datasets
The experiments rely on two main data sources:
1.  **HiCoPrompt (Proposed Benchmark)**: A new dataset created by the authors to address the lack of rigorous benchmarks for hierarchical prompts.
    *   **Construction**:
        *   *Subject Generation*: Select diverse subjects (e.g., cat, astronaut).
        *   *Attribute Rewriting*: Use ChatGPT to generate detailed, imaginative attributes (e.g., specific clothing colors, material textures).
        *   *Sub-Prompt Reframing*: Combine subjects with prepositions to create a single complex prompt describing multiple subjects with distinct attributes.
    *   **Scale**: 3,000 test prompts and 12,000 training prompts.
    *   **Characteristics**: Prompts are long (avg length 219 words), have multiple subjects (4-12), and explicit hierarchical relationships.
        The following figure (Figure 3 from the original paper) illustrates the dataset construction:

        ![Figure 3. Illustration of our proposed HiCoPrompt dataset. It features clearly defined multiple hierarchical relationships, as well as thoroughly described concrete subjects and attributes.](images/3.jpg)
        *该图像是示意图，展示了我们提出的 HiCoPrompt 数据集的结构。图中包括了主题-属性生成、属性重写和子提示组合等多个层次的关系，以及具体的主题和属性描述。*

2.  **Comparison with Existing Benchmarks**: The paper compares HiCoPrompt to DrawBench, T2I-CompBench, and LongBench-T2I, highlighting that HiCoPrompt is unique in its focus on *detailed* subject attributes and *hierarchical* relationships rather than just length.

    The following are the results from Table 1 of the original paper:

    <table>
    <thead>
    <tr>
    <th>Benchmark</th>
    <th>Prompts</th>
    <th>Sources</th>
    <th>#Subjects/Prompt</th>
    <th>Subject Description</th>
    <th>Hierarchy</th>
    <th>Composition</th>
    <th>Length</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>DrawBench [43]</td>
    <td>200</td>
    <td>Human</td>
    <td>1-4</td>
    <td>Simple</td>
    <td>&times;</td>
    <td>&times;</td>
    <td>15</td>
    </tr>
    <tr>
    <td>T2I-CompBench [44]</td>
    <td>5,000</td>
    <td>Template</td>
    <td>1-4</td>
    <td>Simple</td>
    <td>&times;</td>
    <td>&times;</td>
    <td>10</td>
    </tr>
    <tr>
    <td>T2I-CompBench++ [45]</td>
    <td>8,000</td>
    <td>Template</td>
    <td>1-4</td>
    <td>Simple</td>
    <td>&times;</td>
    <td>&times;</td>
    <td>14</td>
    </tr>
    <tr>
    <td>DPG-Bench [46]</td>
    <td>1,065</td>
    <td>Template</td>
    <td>1-3</td>
    <td>Simple</td>
    <td>&times;</td>
    <td>&times;</td>
    <td>84</td>
    </tr>
    <tr>
    <td>LongBench-T2I [47]</td>
    <td>500</td>
    <td>LLM</td>
    <td>9</td>
    <td>Detailed</td>
    <td>&times;</td>
    <td>&radic;</td>
    <td>683</td>
    </tr>
    <tr>
    <td><strong>HiCoPrompt(Ours)</strong></td>
    <td><strong>3,000</strong></td>
    <td><strong>LLM</strong></td>
    <td><strong>4-12</strong></td>
    <td><strong>Detailed</strong></td>
    <td><strong>&radic;</strong></td>
    <td><strong>&radic;</strong></td>
    <td><strong>219</strong></td>
    </tr>
    </tbody>
    </table>

## 5.2. Evaluation Metrics
The paper employs both automatic metrics and GPT-based evaluations.

1.  **GPT-4o based Accuracy Metrics**:
    *   **Conceptual Definition**: These metrics use GPT-4o to act as a judge. It checks if the generated image satisfies specific constraints derived from the prompt.
    *   **$Acc_{exist}$**: Measures if all subjects mentioned in the prompt exist in the image.
    *   **$Acc_{attribute}$**: Measures if the attributes (color, clothing, objects held) match the specific detailed descriptions in the prompt.
    *   **$Acc_{relationship}$**: Measures if the spatial relationships and interactions between subjects are correct.

2.  **CLIP Score**:
    *   **Conceptual Definition**: Measures the semantic similarity between the text prompt and the generated image. Higher is better, indicating better alignment.
    *   **Mathematical Formula**:
        $$ \text{CLIP Score} = \max_{i \in \text{image crops}} \frac{\text{ImageFeature}_i \cdot \text{TextFeature}}{||\text{ImageFeature}_i|| \cdot ||\text{TextFeature}||} $$
    *   **Symbol Explanation**: $\cdot$ is the dot product, $||\cdot||$ is the Euclidean norm (L2 norm). It computes the cosine similarity between the image and text embeddings.

3.  **HPSv2 (Human Preference Score v2)**:
    *   **Conceptual Definition**: A learned metric that predicts human aesthetic preference for an image. It is trained on large datasets of human comparisons.
    *   **Mathematical Formula**: (As a learned model, the exact formula is the neural network forward pass, typically denoted as $S = f_{\text{HPS}}(I)$). The paper refers to the score $S_{\text{hps}}$.

## 5.3. Baselines
The method is compared against:
*   **Standard T2I Models**: SDXL, Stable-Diffusion-3, FLUX.1-dev, FLUX.1-Krea, Qwen-Image.
*   **Subject-Driven Models**: MS-Diffusion, OminiGen, OminiControl, UNO.
*   **Why these baselines?**: SDXL/SD3/FLUX represent the current SOTA in general generation. Qwen-Image is noted for handling complex prompts. Subject-driven models like UNO represent the previous best attempt at generating multiple specific subjects.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The paper demonstrates that `HiCoGen` significantly outperforms all baselines on the HiCoPrompt benchmark.
*   **Compositional Accuracy**: `HiCoGen` achieves $Acc_{exist} = 0.7127$, $Acc_{attribute} = 0.7673$, and $Acc_{relationship} = 0.8203$. This is a substantial improvement over the next best model (Qwen-Image), particularly in attributes (approx. 9% improvement).
*   **Visual Quality**: It also achieves the highest HPSv2 score (`0.3357`), suggesting that the step-by-step synthesis does not sacrifice aesthetic quality for accuracy. In fact, the higher CLIP score (`0.3192`) indicates better text-image alignment.

    The following are the results from Table 2 of the original paper:

    | Methods | $Acc_{exist} \uparrow$ | $Acc_{attribute} \uparrow$ | $Acc_{relationship} \uparrow$ | CLIP Score$\uparrow$ | HPSv2$\uparrow$ |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | SDXL [13] | 0.2672 | 0.0825 | 0.0760 | 0.2676 | 0.2379 |
    | Stable-Diffusion-3 [7] | 0.3669 | 0.2991 | 0.3026 | 0.2774 | 0.2810 |
    | FLUX.1-dev [5] | 0.4456 | 0.3805 | 0.4035 | 0.2628 | 0.2974 |
    | FLUX.1-Krea [6] | 0.5172 | 0.5992 | 0.6400 | 0.2641 | 0.2952 |
    | Qwen-Image [48] | 0.6292 | 0.6907 | 0.7829 | 0.2687 | 0.2913 |
    | MS-Diffusion [23] | 0.4552 | 0.1274 | 0.1960 | 0.2556 | 0.2330 |
    | OminiGen [24] | 0.5818 | 0.6791 | 0.6789 | 0.2646 | 0.2893 |
    | OminiControl [25] | 0.4032 | 0.6583 | 0.3044 | 0.2607 | 0.2886 |
    | UNO [26] | 0.4400 | 0.6923 | 0.3697 | 0.2691 | 0.2698 |
    | **HiCoGen(ours)** | **0.7127** | **0.7673** | **0.8203** | **0.3192** | **0.3357** |

### 6.1.1. Visual Comparison
The paper provides qualitative comparisons (Figure 4). It highlights that while FLUX-Krea and Qwen-Image produce good single subjects, they fail on complex prompts.
*   **Example 1 (Cat)**: FLUX-Krea adds an extra paw to the cat to hold the LED board (anatomical error/compensation) and fails to render the specific gradient of the sweater correctly.
*   **Example 2 (Couple)**: FLUX-Krea and Qwen-Image confuse attributes, giving the "floral clothing" attribute to the wrong subject (the man instead of the woman) or misplacing accessories like necklaces.
*   **HiCoGen Performance**: It successfully renders all described attributes (gradient sweater, glasses, correct clothing for the man and woman) and maintains correct relationships.

    The following figure (Figure 4 from the original paper) shows these visual results:

    ![Figure 4. The visual result of our HiCoGen. HiCoGen greatly mitigates the issue of concept missing or confusion in image generation. When handling prompts with clear hierarchical relationships and multiple complex subjects, it significantly outperforms other T2I models.](images/4.jpg)
    *该图像是插图，展示了使用 HiCoGen 模型生成的视觉效果。图中展现了多种图像生成模型在处理具有层次关系和复杂主题提示时的对比，显示出 HiCoGen 在概念缺失和混淆问题上的显著优势。*

## 6.2. Ablation Studies / Parameter Analysis

### 6.2.1. Ablation on Reward Components
The authors analyze the contribution of each part of the hierarchical reward ($R_{global}$, $R_{subject}$, $R_{relationship}$).
*   **Result**: Removing the subject reward causes a significant drop in attribute accuracy (from 0.7672 to 0.6206). This confirms that the DINOv2 and VLM-based subject checks are crucial for maintaining fine-grained details.
*   **Result**: Removing the relationship reward lowers relationship accuracy (from 0.8202 to 0.7164), validating the need for explicit supervision on interactions.

    The following are the results from Table 3 of the original paper:

    <table>
    <thead>
    <tr>
    <th colspan="3">Reward</th>
    <th rowspan="2">$Acc_{exist} \uparrow$</th>
    <th rowspan="2">$Acc_{attribute} \uparrow$</th>
    <th rowspan="2">$Acc_{relationship} \uparrow$</th>
    <th rowspan="2">CLIP Score$\uparrow$</th>
    <th rowspan="2">HPSv2$\uparrow$</th>
    </tr>
    <tr>
    <th>Global-Level</th>
    <th>Subject-Level</th>
    <th>Relationship-Level</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>&check;</td>
    <td>&check;</td>
    <td>&check;</td>
    <td>0.7128</td>
    <td>0.7672</td>
    <td>0.8202</td>
    <td>0.3192</td>
    <td>0.3357</td>
    </tr>
    <tr>
    <td></td>
    <td>&check;</td>
    <td>&check;</td>
    <td>0.6828</td>
    <td>0.7743</td>
    <td>0.7810</td>
    <td>0.2670</td>
    <td>0.2720</td>
    </tr>
    <tr>
    <td>&check;</td>
    <td></td>
    <td>&check;</td>
    <td>0.6924</td>
    <td>0.6206</td>
    <td>0.7164</td>
    <td>0.3208</td>
    <td>0.3346</td>
    </tr>
    <tr>
    <td>&check;</td>
    <td>&check;</td>
    <td></td>
    <td>0.7038</td>
    <td>0.7558</td>
    <td>0.7689</td>
    <td>0.3106</td>
    <td>0.3327</td>
    </tr>
    </tbody>
    </table>

### 6.2.2. Number of Subjects
The paper analyzes performance as the number of subjects increases (Table 4).
*   **Trend**: As the number of subjects increases from 1 to 3, accuracy decreases for all models.
*   **HiCoGen Robustness**: While `HiCoGen` also sees a decline (e.g., relationship accuracy drops from 0.89 to 0.71), it maintains a significant lead over baselines like Qwen-Image and UNO. UNO, in particular, collapses on relationship accuracy when moving to 3 subjects (dropping to 0.25).

    The following are the results from Table 4 of the original paper:

    | Models | $Acc_{exist} \uparrow$ | | | $Acc_{attribute} \uparrow$ | | | $Acc_{relationship} \uparrow$ | | |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | | **1** | **2** | **3** | **1** | **2** | **3** | **1** | **2** | **3** |
    | Qwen-Image | 0.93 | 0.80 | 0.36 | 0.93 | 0.61 | 0.54 | 0.89 | 0.85 | 0.61 |
    | UNO | 0.62 | 0.42 | 0.28 | 0.94 | 0.62 | 0.53 | 0.52 | 0.34 | 0.25 |
    | **HiCoGen** | **0.92** | **0.81** | **0.41** | **0.95** | **0.74** | **0.62** | **0.89** | **0.86** | **0.71** |

### 6.2.3. Stochasticity Schedule Analysis
Figure 5 demonstrates the effectiveness of the `Decaying Stochasticity Schedule`.
*   **HPSv2 Score**: The proposed scheduler achieves a higher HPSv2 score (~0.34) compared to the baseline (~0.32) over training iterations.
*   **Sample Diversity (SSIM, LPIPS, PSNR)**: The paper measures the similarity between samples generated during RL training.
    *   **Baseline**: High SSIM/PSNR and low LPIPS indicate samples are very similar to each other (low diversity).
    *   **Proposed Scheduler**: Lower SSIM/PSNR and higher LPIPS indicate samples are more diverse. This diversity is crucial for the RL algorithm to explore different compositional strategies and find the optimal one.

        The following figure (Figure 5 from the original paper) shows these performance curves:

        ![该图像是一个图表，展示了在训练迭代中，我们的调度器与基线模型的HPSv2性能比较。随着训练迭代的增加，我们的调度器的性能逐渐提升，最终达到约0.34，而基线模型的性能略低，约为0.32。](images/5.jpg)
        *该图像是一个图表，展示了在训练迭代中，我们的调度器与基线模型的HPSv2性能比较。随着训练迭代的增加，我们的调度器的性能逐渐提升，最终达到约0.34，而基线模型的性能略低，约为0.32。*

        ![该图像是图表，展示了在不同训练迭代下SSIM的变化。蓝色线条代表“我们的调度器”，绿色线条为“基线”。随着训练迭代的增加，SSIM值呈下降趋势。](images/6.jpg)
        *该图像是图表，展示了在不同训练迭代下SSIM的变化。蓝色线条代表“我们的调度器”，绿色线条为“基线”。随着训练迭代的增加，SSIM值呈下降趋势。*

        ![该图像是折线图，展示了我们的方法（蓝线）与基线（绿线）在不同训练迭代中的LPIPS值变化。随着训练迭代的增加，基线的LPIPS值变化幅度较小，而我们的调度器表现出更稳定的趋势。](images/7.jpg)
        *该图像是折线图，展示了我们的方法（蓝线）与基线（绿线）在不同训练迭代中的LPIPS值变化。随着训练迭代的增加，基线的LPIPS值变化幅度较小，而我们的调度器表现出更稳定的趋势。*

        ![该图像是一个折线图，展示了训练迭代过程中两种调度器的 PSNR 值变化。蓝色线条代表“我们的调度器”，绿色线条代表“基线”，随着迭代次数的增加，PSNR 值有不同程度的下降。](images/8.jpg)
        *该图像是一个折线图，展示了训练迭代过程中两种调度器的 PSNR 值变化。蓝色线条代表“我们的调度器”，绿色线条代表“基线”，随着迭代次数的增加，PSNR 值有不同程度的下降。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
`HiCoGen` presents a significant advancement in handling complex text-to-image generation. By shifting from a monolithic generation approach to a `Chain of Synthesis` paradigm, it effectively decomposes the difficulty of complex prompts. The integration of a theoretically grounded `Decaying Stochasticity Schedule` within a GRPO-based RL framework allows for effective optimization of this iterative process. The introduction of the `HiCoPrompt` benchmark provides a valuable resource for the community to evaluate hierarchical compositional capabilities. The results consistently show superior performance in concept coverage, attribute accuracy, and relationship fidelity compared to current state-of-the-art models.

## 7.2. Limitations & Future Work
*   **Limitations**: The authors acknowledge that as the number of subjects increases (beyond 3), the accuracy of all models, including `HiCoGen`, drops significantly. While `HiCoGen` is more robust, the task remains extremely challenging.
*   **Computational Cost**: The iterative nature of `Chain of Synthesis` (generating images step-by-step) is inherently more computationally expensive than single-step generation, as it involves multiple passes of the diffusion model.
*   **Future Work**: The authors suggest that future work could focus on improving the accuracy for scenes with a very high number of subjects (4+) and optimizing the efficiency of the synthesis chain.

## 7.3. Personal Insights & Critique
*   **Inspiration**: The most inspiring aspect is the cross-pollination of ideas from LLMs (Chain-of-Thought) into Computer Vision. It validates the hypothesis that "reasoning" (step-by-step planning) is as important for visual generation as it is for text generation.
*   **Theoretical Rigor**: The theoretical analysis of stochasticity in diffusion RL is a strong contribution. It moves beyond heuristic tweaks and provides a mathematical justification for *why* we should inject noise at specific times, which could be applicable to other diffusion-based RL tasks.
*   **Potential Issues**:
    *   **Dependency on LLMs**: The framework heavily relies on the LLM's ability to correctly parse and rewrite prompts. If the LLM makes a mistake in decomposition (e.g., grouping wrong attributes together), the entire image generation pipeline will propagate that error.
    *   **Visual Glitches**: While the results are impressive, iterative generation can sometimes lead to inconsistencies in lighting or style between the initially generated subjects and the background added later. The hierarchical reward tries to mitigate this, but it remains a potential issue.
    *   **Benchmark Bias**: The HiCoPrompt benchmark, while rigorous, is constructed by LLMs. If the construction process has specific biases, models might overfit to this specific style of "complexity" rather than general compositional reasoning.
*   **Transferability**: The `Chain of Synthesis` concept is highly transferable. It could be applied to video generation (generating scene layout, then adding objects, then animating them) or 3D asset generation.