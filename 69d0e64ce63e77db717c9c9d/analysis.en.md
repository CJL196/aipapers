# 1. Bibliographic Information
## 1.1. Title
The central topic of the paper is **3D-VLA**, a novel generative world model that unifies 3D perception, language reasoning, multimodal goal generation, and action prediction for embodied AI and robotic manipulation. The full title is *3D-VLA: A 3D Vision-Language-Action Generative World Model*.

## 1.2. Authors
The authors are Haoyu Zhen, Xiaowen Qiu, Peihao Chen, Jincheng Yang, Xin Yan, Yilun Du, Yining Hong, and Chuang Gan. Most authors are affiliated with top computer science/AI research institutions including the University of Massachusetts Amherst, MIT, and Tsinghua University, with core expertise in 3D vision, generative AI, and embodied AI.

## 1.3. Journal/Conference
This work is released as a preprint on arXiv, the leading preprint server for computer science research. It has not yet been peer-reviewed and published in a formal conference or journal as of April 2026. arXiv is a reputable venue for early sharing of cutting-edge research in AI and computer vision.

## 1.4. Publication Year
2024 (uploaded to arXiv on March 14, 2024).

## 1.5. Abstract
This work addresses two key limitations of existing vision-language-action (VLA) models for embodied AI: 1) most existing VLA models rely on 2D inputs, lacking 3D understanding of the physical world where robots operate; 2) existing models learn a direct mapping from perception to action, ignoring world dynamics and the human-inspired approach of imagining future goal states to plan actions. To solve these problems, the authors propose 3D-VLA, a 3D-enabled embodied foundation model that unifies 3D perception, reasoning, and action through a generative world model. 3D-VLA builds on a 3D-based large language model (LLM) backbone, adds special interaction tokens for embodied environment engagement, integrates pre-trained embodied diffusion models aligned to the LLM for predicting goal images and point clouds. The authors also curate a large-scale 3D embodied instruction dataset with 2 million 3D-language-action pairs extracted from existing robotics datasets. Experiments show that 3D-VLA significantly improves performance on reasoning, multimodal generation, and planning tasks in embodied environments, demonstrating strong potential for real-world robotic applications.

## 1.6. Original Source Link
Original source: https://arxiv.org/abs/2403.09631  
PDF link: https://arxiv.org/pdf/2403.09631v1  
Publication status: Preprint (unpublished in peer-reviewed venue).

# 2. Executive Summary
## 2.1. Background & Motivation
The core problem this paper aims to solve is the lack of 3D-aware generative world models for embodied robotic manipulation. All existing VLA models are either 2D-based, or only support static 3D scene reasoning without action planning or future state generation.

This problem is critically important because robots operate in 3D physical space, and 3D spatial understanding is required for accurate object manipulation, spatial reasoning, and task completion. Prior work has two major gaps:
1. Most existing embodied foundation models use 2D image inputs, which cannot capture the full 3D structure of the environment, leading to poor spatial reasoning for tasks like "place the farthest cup into the middle drawer".
2. Existing models learn a direct mapping from perception to action, unlike humans who first imagine the final goal state then plan actions to reach it. This means they ignore world dynamics and lack the generative world modeling capability that improves planning.
3. There is a lack of large-scale 3D annotated embodied datasets to train such 3D-aware generative models.

   The paper's innovative entry point is to build a unified model that combines 3D perception, LLM reasoning, generative goal prediction, and action generation, paired with a custom-curated large 3D embodied dataset.

## 2.2. Main Contributions / Findings
The primary contributions of this paper are:
1. **Novel Model Architecture**: Propose 3D-VLA, the first unified 3D generative world model for embodied AI that integrates 3D perception, language reasoning, multimodal goal generation (RGB-D images and 3D point clouds), and action prediction.
2. **Large-Scale Dataset**: Curate a 2M-sample 3D embodied instruction tuning dataset, built by annotating existing robotics and human-object interaction datasets with depth, 3D bounding boxes, and structured language instructions, addressing the lack of 3D annotated embodied data.
3. **Technical Design**: Introduce specialized interaction tokens to enable the LLM to represent objects, locations, scenes, and actions for embodied interaction; design an efficient alignment approach to connect pre-trained diffusion models for different modalities to the LLM embedding space using a transformer projector and low-rank adaptation.
4. **Empirical Results**: Extensive experiments show that 3D-VLA outperforms all existing 2D and 3D baseline models by a large margin across diverse tasks, including 3D reasoning, object localization, goal generation, and long-horizon action planning, with good generalization to unseen tasks.

   The key conclusion is that integrating 3D understanding and generative world modeling (imagining goal states before planning) significantly improves embodied AI performance compared to 2D-only direct perception-to-action mapping.

# 3. Prerequisite Knowledge & Related Work
## 3.1. Foundational Concepts
All core concepts are explained below for novice readers:
- **Embodied AI**: A field of AI that studies intelligent agents (such as robots) that interact with physical environments, rather than only processing passive static data. Key tasks include robotic manipulation, navigation, and task planning.
- **Vision-Language-Action (VLA) Model**: A type of multimodal foundation model that takes visual input (images, point clouds) and text instruction input, and outputs actions for an embodied agent to execute a user-specified task.
- **Generative World Model**: A model that learns to predict future states of the world given the current state and task instruction. It mimics human cognition: humans imagine what the world will look like after completing a task, then use this imagined goal to plan actions.
- **Large Language Model (LLM)**: A transformer-based neural network trained on massive text data that can understand and generate natural language, and is commonly used as a reasoning backbone for modern multimodal AI.
- **3D Point Cloud**: A 3D data representation consisting of a set of points in 3D space, each with coordinates (x,y,z) and often color information. Unlike 2D images (which are 2D projections of 3D scenes), point clouds capture the full 3D structure of an environment.
- **Diffusion Model**: A state-of-the-art class of generative AI models that generates high-quality data (images, 3D point clouds) by gradually denoising random noise to match the input condition.
- **Low-Rank Adaptation (LoRA)**: A parameter-efficient fine-tuning method for large models that freezes pre-trained model weights and only trains small low-rank matrices, dramatically reducing the computational cost of fine-tuning large models.

## 3.2. Previous Works
The paper categorizes prior work into three main groups:
1. **Multimodal Language Models**: Recent works have developed powerful multimodal LLMs that support vision-language understanding and generation, such as BLIP-2, Flamingo, LLaVA, and Unified-IO. However, none of these models can process 3D inputs or output actions for embodied tasks.
2. **Vision-Language-Action Models**: Existing VLA models for robotics such as RT-2 and PALM-E are all based on 2D visual features, lack 3D spatial understanding, and learn direct perception-to-action mapping without generative world modeling.
3. **3D Foundation Models**: Recent works such as 3D-LLM, Point-LLM, and Chat-3D have integrated 3D point cloud features into LLMs for 3D scene understanding. However, these models only support reasoning about the current observable static scene, they cannot predict future goal states or generate actions for embodied interaction.

## 3.3. Technological Evolution
The field has evolved in three clear phases:
1. Phase 1 (2021-2023): 2D vision-language models are extended to 2D VLA models for robotics, bringing LLM reasoning capabilities to robotic control, but limited by 2D-only perception.
2. Phase 2 (2023): 3D foundation models are developed, extending multimodal LLMs to 3D perception, but limited to static scene reasoning with no embodied action or world modeling capabilities.
3. This work (2024): Fills the gap by extending 3D foundation models to embodied generative world modeling, adding goal generation and action prediction for robotic manipulation.

## 3.4. Differentiation Analysis
Compared to prior work, 3D-VLA has the following core innovations:
- vs 2D VLA models (RT-2, PALM-E): 3D-VLA uses 3D input instead of 2D, and adds generative world modeling of future goal states instead of direct perception-to-action mapping.
- vs existing 3D foundation models (3D-LLM, Point-LLM): 3D-VLA adds embodied interaction tokens, generative goal generation for multiple modalities, and action prediction, which are not supported by prior 3D LLMs focused on static reasoning.
- vs existing generative goal models: 3D-VLA is the first model to unify 3D scene understanding, LLM reasoning, and diffusion-based generation of both RGB-D images and 3D point cloud goal states in a single architecture.

# 4. Methodology
## 4.1. Core Principles
The core design of 3D-VLA is inspired by human action planning: humans first understand the 3D structure of the current environment, imagine what the environment will look like after completing the task (the goal state), then plan actions to reach that imagined goal. 3D-VLA implements this workflow by:
1. Using a 3D-enabled LLM backbone to understand 3D scenes and natural language instructions.
2. Adding special tokens to the LLM vocabulary to enable representation of objects, locations, scenes, and actions for embodied interaction.
3. Pre-training modality-specific diffusion models for goal generation, aligned to the LLM output to provide imagined goal information that improves action planning.

## 4.2. 3D Embodied Instruction Tuning Dataset Construction
The authors first curate a large-scale 3D dataset, which is a core contribution of the work.
### 4.2.1. Data Sources
The dataset is built by extracting and annotating 3D information from existing public embodied datasets:
1. **Robot Datasets**: 12 datasets from the Open-X Embodiment dataset, plus Dobb-E, RH20T, and two simulated datasets RLBench and CALVIN.
2. **Human-Object Interaction Datasets**: Epic-Kitchens (no depth annotations) and HOI4D (with 3D annotations), to add human interaction demonstrations that improve robot imitation learning.

   In total, the dataset contains 316k episodes and 2 million 3D-language-action data pairs, covering all major embodied task types.

### 4.2.2. Visual Annotation Pipeline
1. **Depth and Optical Flow Estimation**: For datasets without native depth annotations, the authors use ZoeDepth (a state-of-the-art monocular depth estimation model) to predict depth for every frame, and RAFT to estimate optical flow. Optical flow is used to align depth across video frames: static backgrounds across frames have their depth values scaled to ensure consistency.
2. **Point Cloud Generation**: After obtaining consistent depth maps, 3D point clouds are generated by projecting RGB-D pixels into 3D space using camera intrinsics and poses.
3. **3D Annotations Generation**:
   - **3D Bounding Boxes**: Text instructions are parsed with spaCy to extract object nouns, then Grounded-SAM (an open-world object grounding model) is used to get 2D object masks. These masks are lifted to 3D to get 3D bounding boxes. The manipulated object is selected based on high optical flow (moving objects have higher flow than static background).
   - **Goal Annotations**: Future frame RGB-D and point clouds are used as ground-truth goal states for training generation.
   - **Action Annotations**: 7 degree-of-freedom (DoF) robot actions (3D position, 3D rotation, gripper open/closed state) are taken directly from source datasets.

### 4.2.3. Language Annotation Pipeline
The authors combine template-based prompting with ChatGPT augmentation to generate diverse natural language instruction-answer pairs:
1. Pre-defined templates are used to structure annotations for different tasks. An example template for task caption is:
   $$
   The initial scene is <scene></scene> and the final scene is <scene></scene>. Describe the task. Answer: INSTRUCTION.
   $$
2. ChatGPT is used with 2-3 few-shot human-written demonstrations to rewrite template prompts into diverse natural language forms, improving the model's generalization to different prompt styles.

## 4.3. 3D-VLA Model Architecture
### 4.3.1 Backbone
3D-VLA uses BLIP2-Flan-T5-XL as the pre-trained backbone, following the 3D-LLM approach to integrate 3D features: multi-view 2D visual features are aggregated into fixed-size 3D scene embeddings that can be inserted directly into the LLM input sequence. During training, only the input/output embeddings of new tokens and the Q-former weights are unfrozen, with the rest of the backbone fine-tuned efficiently via LoRA.

### 4.3.2 Special Interaction Tokens
To enable embodied interaction, the authors add a set of special interaction tokens to the LLM vocabulary:
1. **Object tokens**: $<obj></obj>$ wrap object nouns in text, helping the model identify which objects are being manipulated or referred to.
2. **Location tokens**: 256 location tokens $<loc0-255>$ encode 3D axis-aligned bounding boxes (6 tokens total, one for each bound of the x/y/z axes).
3. **Scene tokens**: $<scene></scene>$ wrap 3D scene embeddings, enabling the model to process interleaved 3D scenes and text, and understand dynamic changes between initial and goal scenes.
4. **Action tokens**: Discrete tokens encode 7 DoF robot actions:
   - $<aloc0-255>$: Encode arm position coordinates
   - $<arot0-255>$: Encode arm rotation
   - $<gripper0/1>$: Encode gripper open (1) / closed (0) state
   - `<ACT_SEP>`: Separate consecutive actions in an action sequence.

## 4.4. Injecting Goal Generation Ability
To enable generative world modeling (predicting future goal states), the authors add pre-trained embodied diffusion models aligned to the LLM backbone.
### 4.4.1 Pre-training Embodied Diffusion Models
General diffusion models trained on internet data produce poor results for embodied goal generation: they often alter the entire scene incorrectly instead of only modifying the target object. To solve this, the authors train two modality-specific diffusion models on the curated 3D dataset:
1. **RGBD-to-RGBD Diffusion**: Built on Stable Diffusion v1.4, concatenates RGB latent and depth latent as conditional input, fine-tuned to generate goal RGBD images given initial RGBD and task instruction.
2. **Point Cloud-to-Point Cloud Diffusion**: Built on Point-E (a text-to-3D diffusion model), adds conditional input of the initial point cloud, fine-tuned to generate goal point clouds given initial point cloud and instruction.

### 4.4.2 Aligning Diffusion Models to LLM
To connect the LLM output to the diffusion models, the authors add special modality tokens: $<image></image>$ for goal images and $<pcd></pcd>$ for goal point clouds. The LLM generates the instruction context between these modality tokens, then a **transformer-based projector** maps the LLM's output embeddings to the conditional input embedding space required by the diffusion models.

To train this alignment efficiently, the authors use the following approach:
- Pre-trained diffusion models are fine-tuned with LoRA to avoid catastrophic forgetting and reduce computational cost.
- Only the new token embeddings, LLM output projection layer, and the projector are trained from scratch.
- The total training objective is the sum of the LLM language modeling loss and the diffusion model denoising loss:
  \$
  \mathcal{L}_{total} = \mathcal{L}_{LLM} + \mathcal{L}_{DM}
  \$
  Where $\mathcal{L}_{LLM}$ is the standard cross-entropy language modeling loss for text and action tokens, and $\mathcal{L}_{DM}$ is the denoising loss for diffusion models:
  \$
  \mathcal{L}_{DM} = \mathbb{E}_{x_t, \epsilon, t} \left[ \|\epsilon - \epsilon_\theta(x_t, c)\|^2 \right]
  \$
  - $x_t$: Noisy data sample at diffusion timestep $t$
  - $\epsilon$: Ground-truth noise added to the clean data
  - $\epsilon_\theta$: Diffusion model's noise prediction network
  - $c$: Conditional embedding generated by the projector from LLM output

# 5. Experimental Setup
## 5.1. Datasets
The authors train 3D-VLA on the curated 3D embodied dataset, and evaluate on held-out test splits of standard benchmarks:
1. **3D Reasoning & Localization**: Embodied QA on RoboVQA; Task Caption, Dense Caption, Localization on 11 Open-X Embodiment datasets; What-if QA on RT-1 dataset.
2. **Multimodal Goal Generation**: 4000 unseen episodes from the Open-X Embodiment test split.
3. **Embodied Action Planning**: RLBench (with seen and unseen tasks); CALVIN long-horizon multi-task benchmark (train on scenes A/B/C/D, test on scene D).

   All benchmarks are standard in the embodied AI/robotics field, so they provide a fair and comprehensive validation of 3D-VLA's performance across task types.

## 5.2. Evaluation Metrics
All metrics used in the paper are explained below:
### 5.2.1 Language Reasoning Metrics
1. **BLEU-n**:
   - Definition: Measures n-gram (sequence of n words) overlap between model-generated text and ground-truth reference text. Higher scores indicate better generation quality.
   - Formula:
     \$
     BLEU = BP \cdot \exp\left( \sum_{n=1}^N w_n \log p_n \right)
     \$
   - Symbols: `BP` = brevity penalty (penalizes overly short generations), $p_n$ = n-gram precision, $w_n$ = uniform weighting (usually $1/N$). BLEU-1 uses n=1 (unigrams), BLEU-4 uses n=4 (4-grams).
2. **METEOR**:
   - Definition: Measures similarity between generated and reference text based on unigram overlap, with support for stemming and synonym matching, better accounts for recall than BLEU. Higher scores indicate better quality.
   - Formula: `METEOR = F_1 \cdot (1 - penalty)`, where $F_1$ is the harmonic mean of precision and recall, penalty penalizes incorrect word order.
3. **ROUGE-L**:
   - Definition: Measures the length of the longest common subsequence between generated and reference text, evaluates content overlap and word order. Higher scores indicate better quality.
   - Formula:
     \$
     ROUGE-L = \frac{(1 + \beta^2) R_l P_l}{R_l + \beta^2 P_l}
     \$
   - Symbols: $R_l$ = recall of the longest common subsequence, $P_l$ = precision, $\beta$ = weighting parameter.
4. **EM@1 (Exact Match at 1)**: Percentage of first predictions that exactly match the ground-truth answer. Higher values indicate better accuracy.

### 5.2.2 Localization Metrics
1. **IoU (Intersection over Union)**:
   - Definition: Measures overlap between predicted 3D bounding box and ground-truth 3D bounding box. Higher values indicate more accurate localization.
   - Formula:
     \$
     IoU = \frac{Volume(P \cap G)}{Volume(P \cup G)}
     \$
   - Symbols: $P$ = predicted bounding box, $G$ = ground-truth bounding box.
2. **Acc@25 / Acc@50**: Percentage of predictions where IoU is greater than 0.25 (Acc@25) or 0.5 (Acc@50). Higher values indicate better localization.

### 5.2.3 Generation Metrics
1. **PSNR (Peak Signal-to-Noise Ratio)**: Measures pixel-wise error between generated image and ground-truth. Higher values (in decibels) indicate lower error and better quality. Formula:
   \$
   PSNR = 10 \log_{10} \left( \frac{MAX_I^2}{MSE} \right)
   \$
   Symbols: $MAX_I$ = maximum possible pixel value, `MSE` = mean squared error between generated and ground-truth pixels.
2. **CLIP Sim (CLIP Similarity)**: Measures cosine similarity between CLIP embeddings of generated and ground-truth images, capturing semantic similarity. Range 0-1, higher is better. Formula:
   \$
   CLIP\ Sim = \frac{v_g^T v_t}{\|v_g\| \|v_t\|}
   \$
   Symbols: $v_g$ = CLIP embedding of generated image, $v_t$ = CLIP embedding of ground-truth image.
3. **SSIM (Structural Similarity Index)**: Measures structural similarity between generated and ground-truth images. Range 0-1, higher is better.
4. **FID (Fréchet Inception Distance)**: Measures distance between the distribution of generated images and the distribution of real ground-truth images. Lower values indicate better quality.
5. **P-FID (Point Cloud FID)**: Equivalent of FID for point clouds, lower values indicate better quality.
6. **Chamfer-L1 Distance**: Measures average closest point distance between generated and ground-truth point clouds. Lower values indicate higher similarity. Formula:
   \$
   Chamfer(P, G) = \frac{1}{|P|} \sum_{p \in P} \min_{g \in G} \|p - g\|_1 + \frac{1}{|G|} \sum_{g \in G} \min_{p \in P} \|g - p\|_1
   \$
   Symbols: $P$ = generated point cloud, $G$ = ground-truth point cloud.

### 5.2.4 Action Planning Metric
**Task Success Rate**: Percentage of tasks that are completed successfully. Higher values indicate better planning performance. For long-horizon tasks, it measures the percentage of sequences that complete at least N consecutive tasks.

## 5.3. Baselines
The authors compare against representative, state-of-the-art baselines for each task:
1. 3D Reasoning: 3D-LLM (existing 3D foundation model), BLIP2 FlanT5-xL, OpenFlamingo, LLaVA-7B (representative 2D multimodal LLMs).
2. Localization: Kosmos-2, CoVLM (state-of-the-art 2D grounding models, with depth projection to get 3D bounding boxes).
3. Image Goal Generation: Instruct-P2P (image editing diffusion), SuSIE (goal generation diffusion), NeXt-GPT (multimodal LLM with generation capability).
4. Point Cloud Goal Generation: Point-E (text-to-3D diffusion model).
5. Action Planning (RLBench): LanCon-Learn (state-of-the-art language-conditioned multi-task manipulation).
6. Action Planning (CALVIN): MCIL (state-of-the-art language-conditioned sequence-to-sequence model).

# 6. Results & Analysis
## 6.1. Core Results Analysis: 3D Reasoning
The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th>Tasks</th>
<th>Models</th>
<th>BLEU-1</th>
<th>BLEU-2</th>
<th>BLEU-3</th>
<th>BLEU-4</th>
<th>METEOR</th>
<th>ROUGH-L</th>
<th>EM@1</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="6">Embodied QA</td>
<td>3D-LLM*</td>
<td>1.05</td>
<td>0.38</td>
<td>0.15</td>
<td>0.02</td>
<td>12.96</td>
<td>0.91</td>
<td>0.00</td>
</tr>
<tr>
<td>BLIP2 OPT2.7B*</td>
<td>7.39</td>
<td>3.17</td>
<td>0.03</td>
<td>0.02</td>
<td>3.87</td>
<td>7.40</td>
<td>3.03</td>
</tr>
<tr>
<td>BLIP2 FlanT5xL*</td>
<td>22.84</td>
<td>16.17</td>
<td>12.50</td>
<td>10.11</td>
<td>11.41</td>
<td>32.01</td>
<td>10.31</td>
</tr>
<tr>
<td>OpenFlamingo4B*</td>
<td>9.50</td>
<td>6.51</td>
<td>5.14</td>
<td>4.29</td>
<td>6.84</td>
<td>10.40</td>
<td>1.21</td>
</tr>
<tr>
<td>LLaVA7B*</td>
<td>11.66</td>
<td>8.06</td>
<td>6.01</td>
<td>4.58</td>
<td>12.59</td>
<td>14.17</td>
<td>5.67</td>
</tr>
<tr>
<td>BLIP2 FlanT5xL</td>
<td>37.31</td>
<td>27.20</td>
<td>20.32</td>
<td>15.48</td>
<td>17.80</td>
<td>38.92</td>
<td>15.35</td>
</tr>
<tr>
<td rowspan="6">Task Caption</td>
<td>3D-VLA</td>
<td>48.34</td>
<td>38.55</td>
<td>31.72</td>
<td>26.80</td>
<td>23.72</td>
<td>49.33</td>
<td>24.53</td>
</tr>
<tr>
<td>3D-LLM*</td>
<td>0.78</td>
<td>0.16</td>
<td>0.07</td>
<td>0.05</td>
<td>0.57</td>
<td>1.33</td>
<td>0.00</td>
</tr>
<tr>
<td>BLIP2 FlanT5xL*</td>
<td>8.50</td>
<td>2.07</td>
<td>0.35</td>
<td>0.00</td>
<td>3.40</td>
<td>8.45</td>
<td>0.00</td>
</tr>
<tr>
<td>OpenFlamingo4B*</td>
<td>7.61</td>
<td>1.64</td>
<td>0.37</td>
<td>0.00</td>
<td>4.74</td>
<td>9.36</td>
<td>0.00</td>
</tr>
<tr>
<td>LLaVA7B*</td>
<td>2.63</td>
<td>0.69</td>
<td>0.16</td>
<td>0.00</td>
<td>2.63</td>
<td>4.65</td>
<td>0.00</td>
</tr>
<tr>
<td>BLIP2 FlanT5xL</td>
<td>22.05</td>
<td>11.40</td>
<td>5.72</td>
<td>3.16</td>
<td>8.72</td>
<td>26.12</td>
<td>7.75</td>
</tr>
<tr>
<td></td>
<td>3D-VLA</td>
<td>55.69</td>
<td>45.88</td>
<td>39.39</td>
<td>34.88</td>
<td>27.57</td>
<td>62.01</td>
<td>29.34</td>
</tr>
<tr>
<td rowspan="2">What-if QA</td>
<td>BLIP2 FlanT5xL</td>
<td>28.23</td>
<td>11.47</td>
<td>4.49</td>
<td>0.06</td>
<td>8.27</td>
<td>28.41</td>
<td>5.85</td>
</tr>
<tr>
<td>3D-VLA</td>
<td>53.09</td>
<td>40.94</td>
<td>34.34</td>
<td>29.38</td>
<td>26.83</td>
<td>52.82</td>
<td>14.7</td>
</tr>
<tr>
<td rowspan="3">Dense Caption</td>
<td>3D-LLM*</td>
<td>0.52</td>
<td>0.22</td>
<td>0.16</td>
<td>0.13</td>
<td>0.34</td>
<td>0.64</td>
<td>0.00</td>
</tr>
<tr>
<td>BLIP2 FlanT5xL</td>
<td>36.17</td>
<td>24.72</td>
<td>18.06</td>
<td>13.96</td>
<td>17.83</td>
<td>40.56</td>
<td>13.10</td>
</tr>
<tr>
<td>3D-VLA</td>
<td>51.90</td>
<td>42.83</td>
<td>38.11</td>
<td>34.62</td>
<td>25.25</td>
<td>55.91</td>
<td>39.49</td>
</tr>
</tbody>
</table>

* denotes zero-shot transfer without training on the authors' dataset.

  Analysis:
- 3D-VLA outperforms all baselines on all reasoning tasks by a large margin. Zero-shot 3D-LLM performs very poorly because it is pre-trained on static 3D scenes, not robotic embodied data, which demonstrates the value of the curated 3D embodied dataset.
- Trained 3D-VLA outperforms trained BLIP2 (the same backbone without 3D enhancements) by 10-25 BLEU-4 points across all tasks, proving that 3D information and the proposed design significantly improve embodied reasoning.

## 6.2. Core Results Analysis: 3D Localization
The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th>Methods</th>
<th>IoU ↑</th>
<th>Acc@25 ↑</th>
<th>Acc@50 ↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>Kosmos-2 (w/ GT Depth)</td>
<td>10.92</td>
<td>12.73</td>
<td>3.85</td>
</tr>
<tr>
<td>CoVLM (w/ GT Depth)</td>
<td>19.81</td>
<td>25.39</td>
<td>16.61</td>
</tr>
<tr>
<td>3D-VLA</td>
<td>29.33</td>
<td>42.26</td>
<td>27.09</td>
</tr>
</tbody>
</table>

Analysis: 3D-VLA outperforms 2D grounding baselines by a large margin, even when the baselines use ground-truth depth. This confirms that 3D-native processing and 3D annotations during training lead to much more accurate object localization, which is critical for robotic manipulation.

## 6.3. Core Results Analysis: Multimodal Goal Generation
The following are the results from Table 3 (RGB image goal generation) of the original paper:

<table>
<thead>
<tr>
<th>Method</th>
<th>PSNR ↑</th>
<th>CLIP Sim ↑</th>
<th>SSIM ↑</th>
<th>FID ↓</th>
</tr>
</thead>
<tbody>
<tr>
<td>Instruct-P2P</td>
<td>14.41</td>
<td>0.909</td>
<td>0.389</td>
<td>0.309</td>
</tr>
<tr>
<td>SuSIE</td>
<td>15.20</td>
<td>0.898</td>
<td>0.549</td>
<td>0.182</td>
</tr>
<tr>
<td>NeXT-GPT</td>
<td>8.86</td>
<td>0.199</td>
<td>0.153</td>
<td>0.432</td>
</tr>
<tr>
<td>Instruct-P2P*</td>
<td>16.67</td>
<td>0.941</td>
<td>0.628</td>
<td>0.178</td>
</tr>
<tr>
<td>3D-VLA w/o Pred BBox</td>
<td>17.02</td>
<td>0.919</td>
<td>0.632</td>
<td>0.173</td>
</tr>
<tr>
<td>3D-VLA</td>
<td>17.21</td>
<td>0.920</td>
<td>0.636</td>
<td>0.177</td>
</tr>
</tbody>
</table>

* denotes trained on the authors' dataset.

  The following are the results from Table 4 (point cloud goal generation) of the original paper:

  <table>
  <thead>
  <tr>
  <th>Models</th>
  <th>P-FID ↓</th>
  <th>Chamfer-L1 ↓</th>
  </tr>
  </thead>
  <tbody>
  <tr>
  <td>Point-E*</td>
  <td>5.241</td>
  <td>0.159</td>
  </tr>
  <tr>
  <td>3D-VLA w/o Pred BBox</td>
  <td>4.914</td>
  <td>0.143</td>
  </tr>
  <tr>
  <td>3D-VLA</td>
  <td>4.796</td>
  <td>0.139</td>
  </tr>
  </tbody>
  </table>

* denotes trained on the authors' dataset.

  Qualitative generation results are shown below (Figure 3 from the original paper, input left, ground-truth middle, 3D-VLA prediction right):

  ![该图像是示意图，展示了不同的3D任务输入、目标状态和预测目标。左侧为实际输入图像，分别展示了从指定位置放置物体与抓取行为的示例，中央列展示了目标状态，右侧展示了模型预测的最终目标状态。](images/3.jpg)
  *该图像是示意图，展示了不同的3D任务输入、目标状态和预测目标。左侧为实际输入图像，分别展示了从指定位置放置物体与抓取行为的示例，中央列展示了目标状态，右侧展示了模型预测的最终目标状态。*

Analysis:
- 3D-VLA outperforms all existing generative baselines on both image and point cloud goal generation, even compared to Instruct-P2P trained on the same dataset. This is because the 3D-aware LLM backbone better comprehends the instruction and scene, leading to better generation.
- 3D-VLA with predicted 3D bounding boxes outperforms the variant without predicted bounding boxes, confirming that object localization helps the model focus generation on the target object, improving output quality.
- Qualitative results show that 3D-VLA correctly preserves the static background and only modifies the target object according to the instruction, which is a major improvement over general diffusion models that often alter the entire scene incorrectly.

## 6.4. Core Results Analysis: Embodied Action Planning
The following are the results from Table 5 (RLBench action planning) of the original paper (metric = task success rate, higher = better):

<table>
<thead>
<tr>
<th></th>
<th>Put Knife</th>
<th>Take Umbrella</th>
<th>Pick up Cup</th>
<th>Pick up Cup (unseen)</th>
</tr>
</thead>
<tbody>
<tr>
<td>LanCon-Learn</td>
<td>28.8</td>
<td>45.6</td>
<td>23.2</td>
<td>-</td>
</tr>
<tr>
<td>LanCon-Learn w/ His.</td>
<td>32.2</td>
<td>50.8</td>
<td>44.2</td>
<td>-</td>
</tr>
<tr>
<td>3D-VLA</td>
<td>68</td>
<td>52</td>
<td>40</td>
<td>24</td>
</tr>
</tbody>
</table>

The following are the results from Table 6 (CALVIN long-horizon action planning) of the original paper (metric = percentage of sequences completing at least N tasks in a row, higher = better):

<table>
<thead>
<tr>
<th rowspan="2"></th>
<th colspan="5">Tasks completed in a row ↑</th>
</tr>
<tr>
<th>1</th>
<th>2</th>
<th>3</th>
<th>4</th>
<th>5</th>
</tr>
</thead>
<tbody>
<tr>
<td>MCIL</td>
<td>28.2</td>
<td>2.5</td>
<td>0.3</td>
<td>0</td>
<td>0</td>
</tr>
<tr>
<td>3D-VLA</td>
<td>44.7</td>
<td>16.3</td>
<td>8.1</td>
<td>1.6</td>
<td>0</td>
</tr>
</tbody>
</table>

Analysis:
- 3D-VLA outperforms the baseline LanCon-Learn on most RLBench tasks, even though LanCon-Learn uses additional history observation input while 3D-VLA uses open-loop control (no history input). 3D-VLA also achieves 24% success on the unseen pick-up-cup task, demonstrating good generalization to unseen tasks.
- On CALVIN long-horizon planning, 3D-VLA significantly outperforms the baseline MCIL: 44.7% vs 28.2% for 1 completed task, 16.3% vs 2.5% for 2 consecutive completed tasks. This confirms that imagined goal generation from the generative world model improves action planning performance.

## 6.5. Ablation Studies
The paper implicitly verifies the effectiveness of key components through ablations:
1. **3D information vs 2D only**: All comparisons with 2D baselines show that adding 3D information improves performance by a large margin across all tasks.
2. **Predicted 3D bounding boxes**: Removing predicted bounding boxes reduces goal generation performance, confirming that object localization improves generation quality.
3. **Generative goal modeling**: Action planning results confirm that adding generative goal modeling improves performance compared to direct perception-to-action mapping used by baselines.

# 7. Conclusion & Reflections
## 7.1. Conclusion Summary
3D-VLA is the first unified 3D generative world model that integrates 3D perception, language reasoning, multimodal goal generation, and embodied action planning for robotic manipulation. The authors curated a large-scale 3D embodied instruction dataset with 2 million 3D-language-action pairs to address the lack of 3D annotated embodied data. Extensive experiments show that 3D-VLA significantly outperforms existing 2D and 3D baselines across diverse tasks, including 3D reasoning, object localization, multimodal goal generation, and long-horizon action planning, demonstrating the clear benefits of integrating 3D understanding and generative world modeling for embodied AI.

## 7.2. Limitations & Future Work
The authors do not explicitly state major limitations in this preprint, but the open future research directions implied by this work are:
1. The current model is evaluated on held-in test splits and simulated datasets; future work needs to validate its performance on real-world robot hardware for real-world deployment.
2. The model currently generates only single-step final goal states; future work can extend it to generate sequential future states for improved long-horizon planning.
3. Future work can explore scaling the model to larger datasets and larger backbone models to further improve performance and generalization.

## 7.3. Personal Insights & Critique
1. **Inspiration**: This work aligns model design with human cognitive processing (imagine the goal first, then plan actions), which is a meaningful improvement over the common direct perception-to-action paradigm used by most existing VLA models. It clearly demonstrates that integrating generative world modeling into embodied foundation models brings significant performance gains.
2. **Transferability**: The approach of aligning pre-trained modality-specific diffusion models to an LLM via a lightweight projector can be transferred to many other domains, such as autonomous driving (predicting future scene states for motion planning) and indoor embodied navigation.
3. **Potential Improvements**: The current model uses open-loop action prediction; integrating closed-loop feedback with re-planning based on new observations would likely further improve performance, especially for long-horizon tasks. Additionally, the dataset is built by annotating existing datasets; future large-scale collection of real-world 3D embodied data would further improve generalization.
4. **Value**: This work addresses a critical gap between 3D foundation models and practical embodied robotic applications, and provides a valuable open-source dataset and model architecture that can serve as a strong baseline for future research in 3D embodied AI.