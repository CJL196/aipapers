# 1. Bibliographic Information
## 1.1. Title
The paper is titled *PhyEdit: Towards Real-World Object Manipulation via Physically-Grounded Image Editing*. Its central topic is developing a 3D-aware image editing framework that achieves physically accurate object manipulation (correct scaling, positioning, perspective alignment) by integrating explicit geometric priors and joint 2D-3D supervision.
## 1.2. Authors
All authors are affiliated with Zhejiang University, Hangzhou, China:
- Ruihang Xu: Research focus on generative vision models, multi-instance image generation
- Dewei Zhou: Research focus on controllable visual generation, spatial control in diffusion models
- Fan Ma: Research focus on 3D vision and generative models
- Xiaolong Shen: Research focus on 3D human pose estimation and video understanding
- Yi Yang (corresponding author): Professor, leading research in computer vision, multimodal learning, and generative AI
## 1.3. Publication Venue & Status
As of the current date (2026-08-23), the paper is published as a preprint on arXiv. It has not yet appeared in a peer-reviewed conference or journal.
## 1.4. Publication Year
The preprint was published on 2026-04-08 (UTC).
## 1.5. Abstract
This work addresses the limitation that existing image editing models often produce physically implausible object manipulations (incorrect scaling, positioning, perspective) due to missing explicit 3D geometry and perspective mechanisms. The authors propose PhyEdit, a Diffusion Transformer (DiT)-based image editing framework that uses explicit 3D geometric simulation as plug-and-play 3D-aware visual guidance, combined with joint 2D-3D supervision to improve physical accuracy. To support training and evaluation, they also introduce RealManip-40K, a real-world dataset of paired manipulation images with depth annotations, and ManipEval, a benchmark with multi-dimensional metrics for 3D spatial control and geometric consistency. Extensive experiments show PhyEdit outperforms all existing baselines (including strong closed-source commercial models) on 3D geometric accuracy and manipulation consistency.
## 1.6. Original Source Links
- Preprint page: https://arxiv.org/abs/2604.07230
- PDF link: https://arxiv.org/pdf/2604.07230v3
- Open-source code repository: https://github.com/nenhang/PhyEdit

  ---
# 2. Executive Summary
## 2.1. Background & Motivation
### Core Problem
Existing image editing models (including state-of-the-art diffusion models) are only capable of 2D-level object manipulation, and fail at physically accurate 3D spatial manipulation: they often produce incorrect object scaling when moving objects along the depth axis, inconsistent positioning that violates perspective laws, and incorrect occlusion ordering.
### Importance & Research Gaps
Physically accurate 3D object manipulation is critical for high-impact applications including robotic manipulation visual planning, interactive world models, AR/VR content creation, and digital content production. Prior research has two key gaps:
1. **Missing explicit 3D control mechanisms**: Most generative models attempt to learn 3D geometry implicitly from data, without explicit perspective projection or physical constraint modules, leading to implausible outputs.
2. **Missing real-world datasets and 3D-aware benchmarks**: Existing image editing datasets focus on 2D changes, while 3D datasets are mostly synthetic and lack non-rigid real-world objects. Existing benchmarks only evaluate 2D metrics (e.g., image similarity) and ignore 3D geometric accuracy.
### Innovative Entry Point
The authors propose to inject explicit, plug-and-play 3D geometric priors into DiT-based image editing pipelines, avoiding heavy architecture modifications. They also address the data gap by constructing a large real-world 3D manipulation dataset and a comprehensive 3D-aware evaluation benchmark.
## 2.2. Main Contributions & Findings
The work makes three core contributions:
1. **Method**: PhyEdit, a DiT-based physically grounded image editing framework. It uses a 3D transformation module to generate a depth-aware preview of the manipulated scene as explicit guidance, plus a joint 2D-3D supervision strategy to optimize for both appearance and geometric accuracy. The framework is plug-and-play and can be adapted to any DiT-based editor with minimal modifications.
2. **Data & Benchmark**: RealManip-40K, a real-world dataset of 40,000 paired object manipulation images with depth annotations, object masks, and 3D coordinate labels, covering diverse scenes, single/multi-object manipulations, occlusions, and depth changes. ManipEval, a multi-dimensional benchmark for evaluating 3D manipulation accuracy, including metrics for 2D spatial alignment, depth accuracy, 3D point cloud similarity, image quality, and physical plausibility.
3. **SOTA Performance**: PhyEdit outperforms all tested baselines (including 3 closed-source commercial models: Nano Banana Pro, GPT-Image-1.5, Qwen-Image-2.0-Pro) on nearly all manipulation-related metrics. For example, it reduces Chamfer distance (3D point cloud similarity metric) by 6.4 points compared to the strongest commercial baseline Nano Banana Pro, and improves 3D depth accuracy by ~5 points. Ablation studies confirm that both the 3D preview guidance and joint 2D-3D supervision contribute significantly to performance gains.

   ---
# 3. Prerequisite Knowledge & Related Work
## 3.1. Foundational Concepts
We explain all core technical terms required to understand the paper, for a beginner audience:
### Diffusion Models
Generative models that learn to generate realistic data (e.g., images) by gradually reversing a noise injection process: during training, Gaussian noise is gradually added to real images until the input becomes pure noise; the model learns to predict and remove noise step by step. For editing tasks, diffusion models can be conditioned on text, reference images, or other signals to generate edited outputs.
### Diffusion Transformer (DiT)
A variant of diffusion model that uses Transformer layers (instead of the traditional U-Net architecture) for the denoising network. DiTs are more flexible at handling multi-modal conditioning (combining text, images, and other control signals), making them ideal for image editing tasks.
### Flow Matching
A modern training objective for diffusion models, as an alternative to traditional score matching. It defines a linear interpolation path between real data points and random noise points, and trains the model to predict the *velocity* (rate of change) of points moving along this path from noise to data. Flow matching leads to more stable training and faster inference than standard diffusion objectives.
### Low-Rank Adaptation (LoRA)
A parameter-efficient fine-tuning technique for large pre-trained models. Instead of fine-tuning all model weights, LoRA freezes the pre-trained model and only trains small low-rank matrices inserted into the model's attention layers. This reduces the number of trainable parameters by 10-100x, while preserving the pre-trained model's capabilities.
### Depth Estimation
The computer vision task of predicting a depth map from one or more input images, where each pixel value in the depth map represents the distance of the corresponding 3D scene point from the camera.
### 3D Unprojection/Projection
- Unprojection: The process of converting 2D image pixels (with corresponding depth values and camera pose parameters) into 3D point coordinates in the real world.
- Projection: The reverse process: converting 3D world points back into 2D pixel coordinates on the image plane, using camera intrinsic and pose parameters.
### Intersection over Union (IoU)
A metric to measure the overlap between two regions (e.g., bounding boxes, segmentation masks). It is calculated as the area of intersection of the two regions divided by the area of their union, ranging from 0 (no overlap) to 1 (perfect overlap).
### Chamfer Distance
A metric to measure the similarity between two 3D point clouds. It is calculated as the average of the minimum Euclidean distance from each point in the first point cloud to the closest point in the second point cloud, plus the same average calculated in reverse. Lower Chamfer distance indicates higher similarity between the two point clouds.
## 3.2. Previous Works
### 2D Object Manipulation
Prior 2D manipulation methods fall into two categories:
1. **Drag-based methods**: These allow users to manipulate objects by dragging control points on the image, e.g., DragGAN, DragDiffusion, GoodDrag, LightningDrag. However, they require per-image optimization at inference time (slow) and lack 3D geometric awareness, leading to incorrect scaling for depth movements.
2. **Explicit manipulation methods**: These manipulate selected regions via translation, inpainting, and refinement, e.g., Move-and-Act, PixelMan. They struggle with complex occlusions and multi-object interactions, and also lack 3D awareness.
### 3D Object Manipulation
Prior 3D-aware manipulation methods have two main paradigms:
1. **Reconstruction-first methods**: These first reconstruct explicit 3D geometry (e.g., 3D Gaussian splats, meshes) from the input image, manipulate the 3D asset, then render it back to 2D, e.g., GaussianEditor. Their output quality is highly dependent on reconstruction accuracy, and they struggle with non-rigid objects (e.g., fabrics, human faces) and complex scenes.
2. **Implicit 3D prior methods**: These inject 3D information into diffusion models without explicit reconstruction, e.g., applying 3D transforms in latent space, encoding spatial information into tokens, or using video priors, e.g., GeoDiffuser, Diffusion Handles, ChronoEdit. These methods still lack explicit geometric constraints, leading to inconsistent 3D positioning.
### Datasets & Benchmarks
Existing image editing datasets (e.g., Instruction-based Image Manipulation dataset) focus on 2D motion or appearance changes, and lack annotations for 3D depth changes. Existing 3D datasets (e.g., Objaverse-XL, Objectron) are mostly synthetic, and only contain isolated rigid objects, lacking real-world complex scenes and non-rigid objects. Existing evaluation benchmarks only measure 2D image similarity, and ignore 3D geometric accuracy and physical plausibility.
## 3.3. Technological Evolution
The field of object manipulation in image editing has evolved along three stages:
1. **Early 2D editing**: Traditional image editing tools (e.g., Photoshop) require manual user operation, with no automatic geometric alignment.
2. **Generative 2D editing**: Diffusion-based editing methods enable text-guided 2D object manipulation, but lack 3D awareness.
3. **3D-aware editing**: Recent methods attempt to inject 3D priors into generative models, but either rely on heavy reconstruction or lack explicit geometric constraints.
   PhyEdit is the first work to combine explicit 3D geometric simulation preview guidance with joint 2D-3D supervision in a plug-and-play DiT framework, while also providing the first large real-world 3D manipulation dataset and 3D-aware benchmark.
## 3.4. Differentiation Analysis
Compared to prior methods, PhyEdit has three core innovations:
1. **Plug-and-play 3D guidance**: Unlike prior 3D-aware methods that require heavy architecture modifications or explicit 3D reconstruction, PhyEdit only adds a 3D preview as an additional input condition to the DiT, making it compatible with any existing DiT-based editor with minimal changes.
2. **Joint pixel-level 2D-3D supervision**: Unlike prior methods that only optimize for 2D appearance, PhyEdit adds explicit pixel-level depth supervision to ensure geometric consistency, without sacrificing image quality.
3. **Real-world data and benchmark**: RealManip-40K is the first large real-world dataset for 3D object manipulation, and ManipEval is the first benchmark that comprehensively evaluates 3D geometric accuracy and physical plausibility, filling a critical gap in the field.

   ---
# 4. Methodology
## 4.1. Core Principles
The core idea of PhyEdit is to inject explicit 3D geometric priors into the DiT editing pipeline without heavy architecture modifications, to ensure physically accurate object manipulation. The framework is designed around three key design choices:
1. Use an off-the-shelf 3D foundation model to estimate scene depth and camera pose, then generate a 3D-transformed preview of the manipulated object as explicit visual guidance for the DiT.
2. Train the DiT with joint supervision: a standard 2D flow matching loss for appearance consistency, plus an additional pixel-level depth loss for geometric consistency.
3. Train on a large real-world dataset of 3D manipulation pairs to generalize to diverse real scenes and non-rigid objects.

   The overall framework architecture is shown in the following figure (Figure 2 from the original paper):

   ![Figure 2: Overview of PhyEdit. User and target inputs are first processed via the 3D transformation module. The resulting conditions are then fed into the backbone for the training forward pass, followed by 2D and 3D level joint supervision.](images/10.jpg)
   *该图像是 PhyEdit 框架的流程示意图（Figure 2），展示了从用户输入到 3D 变换模块处理，再经骨干网络训练前向传播，最终通过 2D 和 3D 级联合监督进行优化的完整过程。*

## 4.2. Core Methodology In-depth
### 4.2.1. Preliminaries
#### Diffusion Transformer for Image Editing
DiT models use Transformer layers for denoising, and support flexible multi-modal conditioning. For each denoising step, the input to the DiT is a sequence of tokens:
$$
\mathbf {T} = \left[ \mathbf {T} _ {\mathrm{text}}; \mathbf {T} _ {\mathrm{latent}}; \mathbf {T} _ {\mathrm{cond}} \right],\tag{1}
$$
Where:
- $\mathbf{T}_{\text{text}}$: Embedding of the text editing prompt
- $\mathbf{T}_{\text{latent}}$: Token sequence of the noisy image latent
- $\mathbf{T}_{\text{cond}}$: Token sequence of additional conditioning signals (e.g., reference images, previews)
- $[\cdot;\cdot]$: Denotes concatenation of token sequences.

#### Flow Matching Objective
PhyEdit uses flow matching as the training objective for the DiT. Given a clean image latent $z_0$ and Gaussian noise $\epsilon \sim \mathcal{N}(0, \mathbf{I})$, flow matching defines a linear interpolation path between the clean latent and noise, parameterized by $t \in [0,1]$ (0 = clean data, 1 = pure noise):
$$
\mathbf {z} _ {t} = (1 - t) \mathbf {z} _ {0} + t \boldsymbol {\epsilon}.\tag{2}
$$
The target velocity (rate of change) of points along this path is $v^{*} = \epsilon - z_0$. The DiT is trained to predict this velocity, with the flow matching loss:
$$
\mathcal {L} _ {\mathrm{flow}} = \mathbb {E} _ {t, \mathbf {z} _ {0}, \epsilon} \left[ \left\| v _ {\theta} (\mathbf {T}, t) - (\epsilon - \mathbf {z} _ {0}) \right\| _ {2} ^ {2} \right].\tag{3}
$$
Where $v_{\theta}$ is the velocity predicted by the DiT model with parameters $\theta$.
#### Multi-View 3D Foundation Model
PhyEdit uses an off-the-shelf multi-view 3D foundation model (e.g., Depth-Anything-3) to predict scene depth and camera parameters from input images. Given N input images $\{I_{i}\}_{i=1}^{N}$, the model first encodes each image, pairs each with a learnable camera token, then processes the full sequence with a cross-view Transformer:
$$
\left[ \left\{z _ {\mathrm{cam}, i} \right\}; \left\{\mathbf {Z} _ {i} \right\} \right] = F \Big (\left[ \left\{x _ {\mathrm{cam}, i} \right\}; \left\{E (I _ {i}) \right\} \right] \Big), \quad i = 1, \ldots , N.\tag{4}
$$
Where:
- $E(\cdot)$: Shared image encoder
- $x_{\text{cam},i}$: Learnable camera token for the i-th input view
- $F$: Cross-view Transformer
- $z_{\text{cam},i}$: Output camera feature for the i-th view
- $\mathbf{Z}_i$: Output visual token sequence for the i-th view.

  Prediction heads then output the depth map and camera pose for each view:
$$
D _ {i} = H _ {d} (\mathbf {Z} _ {i}), \qquad (R _ {i}, t _ {i}) = H _ {\mathrm{cam}} (z _ {\mathrm{cam}, i}),\tag{5}
$$
Where:
- $H_d$: Shared depth prediction head
- $H_{\text{cam}}$: Shared camera pose prediction head
- $D_i$: Predicted depth map for the i-th view
- $(R_i, t_i)$: Predicted camera rotation matrix and translation vector for the i-th view.

  ---
### 4.2.2. Model Architecture
PhyEdit consists of three core components: the 3D transformation module, the DiT denoising backbone, and the joint 2D-3D supervision loss.
#### 3D Transformation Module
This module generates an explicit 3D-transformed preview of the manipulated scene as guidance for the DiT. Given the source image $I_{\text{src}}$, object mask $M_o$ (manual or automatically generated), and 3D transition vector $\Delta p_o$ (the desired 3D movement of the object), the steps are:
1. Predict the source image depth $D$ and camera pose `(R, t)` using the 3D foundation model.
2. Unproject the masked object pixels from the source image into 3D point coordinates:
   $$
\mathbf {P} _ {o} = \operatorname{Unproj} (I _ {\mathrm{src}}, M _ {o}, D, R, t),\tag{6}
$$
Where $\operatorname{Unproj}(\cdot)$ is the 3D unprojection function that converts 2D pixels + depth + camera pose into 3D world points.
3. Apply the desired 3D transition to the object point cloud:
   $$
\mathbf {P} _ {o} ^ {\prime} = \mathbf {P} _ {o} + \Delta \mathbf {p} _ {o},\tag{7}
$$
4. Project the transformed 3D point cloud back to the 2D image plane to generate the preview image $I_{\text{prev}}$:
   $$
I _ {\mathrm{prev}} = \operatorname{Proj} (\mathbf {P} _ {o} ^ {\prime}, R, t).\tag{8}
$$
Where $\operatorname{Proj}(\cdot)$ is the 2D projection function.

This preview image is used as an additional conditioning input for the DiT, alongside the source image. The preview provides explicit geometric guidance for the desired object position and scale, while the source image provides appearance details to preserve object identity.
#### DiT Backbone Forward Pass
During training, the DiT input token sequence is extended to include both the source image and the 3D preview tokens:
$$
\mathbf {T} = \left[ \mathbf {T} _ {\mathrm{text}}; \mathbf {T} _ {\mathrm{latent}}; \mathbf {T} _ {\mathrm{src}}; \mathbf {T} _ {\mathrm{prev}} \right],\tag{9}
$$
Where $\mathbf{T}_{\text{src}}$ is the source image token sequence, and $\mathbf{T}_{\text{prev}}$ is the 3D preview token sequence. The DiT then predicts the denoising velocity:
$$
v _ {\theta} (\mathbf {T}, t) = \mathrm{MM-DiT} (\mathbf {T}, t).\tag{10}
$$
Where $\mathrm{MM-DiT}$ refers to the multi-modal DiT backbone (the authors use Qwen-Image-Edit as the base backbone).
#### Joint 2D-3D Supervision
The standard flow matching loss only optimizes for 2D appearance, and does not enforce geometric consistency. PhyEdit adds an additional pixel-level depth supervision loss to improve 3D accuracy.
First, the predicted velocity is used to estimate the clean edited latent:
$$
\hat {\mathbf {z}} _ {0} = \mathbf {z} _ {t} - t v _ {\theta} (\mathbf {T}, t),\tag{11}
$$
The clean latent is then decoded into the edited RGB image:
$$
\hat {I} _ {\mathrm{edit}} = \mathrm{Dec} (\hat {\mathbf {z}} _ {0}),\tag{12}
$$
Where $\mathrm{Dec}(\cdot)$ is the DiT's image decoder. The depth map of the edited image $D_{\text{edit}}$ is predicted using the 3D foundation model, and compared to the ground-truth target depth map $D_{\text{tgt}}$ using the scale-invariant logarithmic (SILog) loss:
$$
\mathcal {L} _ {\mathrm{depth}} = \mathrm{SI} \mathrm{Log} \left(D _ {\mathrm{edit}}, D _ {\mathrm{tgt}}\right),\tag{13}
$$
The SILog loss is defined as:
$$
\begin{array}{r} \mathrm{SILog} (D _ {\mathrm{pred}}, D _ {\mathrm{tgt}}) = \frac {1}{N} \sum_ {i = 1} ^ {N} \Delta_ {i} ^ {2} - \frac {1}{N ^ {2}} \left(\sum_ {i = 1} ^ {N} \Delta_ {i}\right) ^ {2}, \\ \Delta_ {i} = \log D _ {\mathrm{pred}} (i) - \log D _ {\mathrm{tgt}} (i), \end{array}\tag{14}
$$
Where $N$ is the number of valid depth pixels (pixels belonging to the manipulated object). The SILog loss is scale-invariant, meaning it is robust to global scale shifts in depth estimation, which is common for single-view depth models.

The final joint training objective is:
$$
\mathcal {L} = \mathcal {L} _ {\text { flow }} + \lambda_ {d} \mathcal {L} _ {\text { depth }},\tag{15}
$$
Where $\lambda_d$ is a hyperparameter that balances the weight of the depth loss (set to 0.1 in the paper's experiments).

---
### 4.2.3. RealManip-40K Dataset Construction
To train PhyEdit for real-world 3D manipulation, the authors constructed the RealManip-40K dataset, a large real-world dataset of paired manipulation images with depth annotations. Samples from the dataset are shown below (Figure 3 from the original paper):

![Figure 3: Samples from RealManip-40K. The objects are annotated with red and orange boxes. The normalized 3D object coordinates `(x, y, z)` follow an image-aligned coordinate system with the origin at the top-left-near corner.](images/11.jpg)
*该图像是图3，展示了RealManip-40K数据集中的样本。图像分为三行，分别展示了具有显著深度变化的多类物体、不同遮挡水平下的源/目标物体以及涉及多物体重定位的复杂场景。物体由红色和橙色框标注，并给出了归一化3D坐标 `(x, y, z)` 的变化。*

The dataset construction pipeline consists of four stages, shown in the following figure (Figure 4 from the original paper):

![Figure 4: Dataset Construction Pipeline. The workflow consists of four key stages: data source filtering, camera-static clip extraction, depth and mask processing, and depth-aware frame pair selection. At the bottom of the second column, the symbols and represent 3D viewing frustums, denoting that Cluster 1 and Cluster 2 have different camera viewpoints.](images/12.jpg)
*该图像是论文 Figure 4 所示的数据集构建流程示意图。流程包含四个阶段：数据源筛选、相机静态片段提取、深度与掩码处理以及深度感知帧对选择。图中展示了从视频过滤到最终生成合格图像对的完整流水线，底部符号代表具有不同视角的 3D 视锥。*

#### Stage 1: Data Source Filtering
The authors collect high-resolution video clips from multiple public datasets: OpenVid-1M, VIDGEN-1M, OpenUniDataset, plus object tracking datasets LaSOT, GoT-10K, TrackingNet. Clips are filtered using video quality assessment (VQA) and motion estimation to retain only high-quality, dynamic clips with object movement.
#### Stage 2: Camera-Static Clip Extraction
To ensure that object movement in the clip is due to actual 3D manipulation rather than camera movement, the authors filter for clips with static cameras. Instead of using optical flow or feature matching, they use the camera tokens predicted by the 3D foundation model (from Eq. 5) and cluster them with DBSCAN:
$$
\mathcal {C} = \mathrm{DBSCAN} \biggl (\{z _ {\mathrm{cam}} ^ {(k)} \} _ {k = 1} ^ {K}; \epsilon , N _ {\min} \biggr),\tag{16}
$$
Where $z_{\text{cam}}^{(k)}$ is the camera token for the k-th frame in the clip, $\epsilon$ is the DBSCAN neighborhood radius, and $N_{\min}$ is the minimum number of samples per cluster. Clusters with high density correspond to clips with static cameras, as the camera token remains consistent for static viewpoints.
#### Stage 3: Depth & Mask Processing
For each static camera clip, the authors:
1. Predict per-frame depth maps using the 3D foundation model.
2. Detect main objects on key frames using an open-world detector (YOLO26).
3. Propagate object masks across the entire clip using a video object tracker (SAM3).
#### Stage 4: Depth-Aware Frame Pair Selection
To select pairs with clear 3D object movement, the authors first unproject each masked object into 3D, then compute the representative 3D coordinate of the object as the median of its point cloud:
$$
\mathbf {c} _ {o} ^ {(k)} = \text { Median } \left(\text { Unproj } (I ^ {(k)} * M _ {o} ^ {(k)}, D ^ {(k)}, R ^ {(k)}, t ^ {(k)})\right),\tag{17}
$$
Where $M_o^{(k)}$ is the object mask for frame k. The 3D displacement of the object between frame i and frame j is calculated as the L2 distance between their representative coordinates:
$$
d _ {o} ^ {(i, j)} = \left\| \mathbf {c} _ {o} ^ {(i)} - \mathbf {c} _ {o} ^ {(j)} \right\| _ {2}.\tag{18}
$$
The pair of frames with the largest displacement is selected for the dataset. Additional filtering steps (depth thresholding, VLM verification) are applied to remove samples with incorrect masks or insufficient 3D movement. Finally, each pair is annotated with text prompts describing the manipulation, for training text-guided editing.

RealManip-40K contains 40,000 paired images, covering diverse scenes (indoor, outdoor, desktop, etc.), object types (rigid, non-rigid, daily objects), single and multi-object manipulations, occlusions, and large depth changes.

---
# 5. Experimental Setup
## 5.1. Datasets
### Training Dataset
The model is trained on the RealManip-40K dataset described in Section 4.2.3.
### Evaluation Dataset
Evaluation is conducted on the ManipEval benchmark, constructed by the authors:
- It contains 200 image pairs, with ~320 total manipulated objects.
- 50% of pairs contain a single manipulated object, 50% contain multiple manipulated objects (2-4 objects per pair).
- Each pair includes ground-truth depth annotations, object masks, and 3D coordinate labels.
- It covers diverse scenes, object categories, and manipulation types (translation along X/Y/Z axes, rotation, multi-object movement).
## 5.2. Evaluation Metrics
The ManipEval benchmark uses metrics across 5 categories, each defined below:
### 1. 2D Spatial Accuracy
These metrics measure the 2D alignment between the manipulated object in the edited image and the ground-truth target.
#### DIoU (Distance IoU)
**Concept**: Extends standard IoU to also penalize the distance between the centers of two bounding boxes, providing a more accurate measure of spatial alignment than standard IoU.
**Formula**:
$$
\text{DIoU} = \text{IoU} - \frac{\rho^2(b, b^{gt})}{c^2}
$$
Where:
- $\text{IoU}$: Standard intersection over union between the predicted bounding box $b$ and ground-truth bounding box $b^{gt}$
- $\rho(b, b^{gt})$: Euclidean distance between the centers of $b$ and $b^{gt}$
- $c$: Diagonal length of the smallest enclosing box that contains both $b$ and $b^{gt}$.
#### Mask IoU
**Concept**: Standard IoU calculated between the predicted segmentation mask of the manipulated object and the ground-truth mask, measuring the overlap of the object regions.
---
### 2. Depth Accuracy
These metrics measure the accuracy of the depth of the manipulated object in the edited image.
#### AbsRel (Absolute Relative Error)
**Concept**: Measures the average relative difference between the predicted depth and ground-truth depth for the manipulated object pixels. Lower values indicate better depth accuracy.
**Formula**:
$$
\mathrm{AbsRel} = \frac {1}{| \Omega |} \sum_ {i \in \Omega} \frac {| D _ {i} ^ {\mathrm{pred}} - D _ {i} ^ {\mathrm{tgt}} |}{D _ {i} ^ {\mathrm{tgt}}}.\tag{19}
$$
Where:
- $\Omega$: Set of valid pixels belonging to the manipulated object
- $D_i^{\text{pred}}$: Predicted depth of pixel i
- $D_i^{\text{tgt}}$: Ground-truth depth of pixel i.
#### $\delta_{1.25}$
**Concept**: The ratio of object pixels where the predicted depth is within 25% of the ground-truth depth (i.e., the maximum of the ratio of predicted to ground-truth depth and its inverse is less than 1.25). Higher values indicate better depth accuracy.
**Formula**:
$$
\delta_{1.25} = \frac{1}{|\Omega|} \sum_{i \in \Omega} \mathbb{I}\left( \max\left(\frac{D_i^{\text{pred}}}{D_i^{\text{tgt}}}, \frac{D_i^{\text{tgt}}}{D_i^{\text{pred}}}\right) < 1.25 \right)
$$
Where $\mathbb{I}(\cdot)$ is the indicator function that equals 1 if the condition is true, 0 otherwise.
---
### 3. 3D Manipulation Accuracy
These metrics measure the 3D alignment between the manipulated object's point cloud and the ground-truth point cloud.
#### Chamfer Distance
**Concept**: Measures the average distance between corresponding points in the predicted and ground-truth 3D point clouds of the manipulated object. Lower values indicate better 3D alignment.
**Formula**:
$$
\begin{array}{l} \mathrm{CD} (P ^ {\text {pred}}, P ^ {\text {tgt}}) = \frac {1}{| P ^ {\text {pred}} |} \sum_ {p \in P ^ {\text {pred}}} \min _ {q \in P ^ {\text {tgt}}} \| p - q \| _ {2} \\ \qquad + \frac {1}{| P ^ {\text {tgt}} |} \sum_ {q \in P ^ {\text {tgt}}} \min _ {p \in P ^ {\text {pred}}} \| q - p \| _ {2}. \end{array}\tag{20}
$$
Where:
- $P^{\text{pred}}$: Predicted 3D point cloud of the manipulated object
- $P^{\text{tgt}}$: Ground-truth 3D point cloud of the manipulated object.
#### Centroid Distance
**Concept**: Measures the Euclidean distance between the centroid (average 3D coordinate) of the predicted object point cloud and the ground-truth centroid. Lower values indicate better 3D positioning accuracy.
**Formula**:
$$
\mathbf {c} ^ {\text {pred}} = \frac {1}{| P ^ {\text {pred}} |} \sum_ {p \in P ^ {\text {pred}}} p, \quad \mathbf {c} ^ {\text {tgt}} = \frac {1}{| P ^ {\text {tgt}} |} \sum_ {q \in P ^ {\text {tgt}}} q,\tag{21}
$$
$$
\operatorname{CentroidDist} \left(P ^ {\text {pred}}, P ^ {\text {tgt}}\right) = \left\| \mathbf {c} ^ {\text {pred}} - \mathbf {c} ^ {\text {tgt}} \right\| _ {2}.\tag{22}
$$
---
### 4. Image Quality & Consistency
These metrics measure the visual quality and appearance consistency of the edited image.
#### RA-DINO (Relocation-Aware DINO Similarity)
**Concept**: Extends standard DINO feature similarity (a measure of image appearance similarity) to penalize errors in the object's relocation vector. Higher values indicate better appearance consistency and relocation accuracy.
**Formula**:
First, decompose the predicted relocation vector $v^{\text{pred}}$ into components parallel and orthogonal to the ground-truth relocation vector $v^{\text{tgt}}$:
$$
e _ {\parallel} = \frac {\| \mathbf {v} _ {\parallel} - \mathbf {v} ^ {\mathrm{tgt}} \| _ {2}}{\| \mathbf {v} ^ {\mathrm{tgt}} \| _ {2} + \varepsilon}, \qquad e _ {\perp} = \frac {\| \mathbf {v} _ {\perp} \| _ {2}}{\| \mathbf {v} ^ {\mathrm{tgt}} \| _ {2} + \varepsilon},\tag{23}
$$
Where $\varepsilon$ is a small constant to avoid division by zero. The RA-DINO score is then:
$$
S _ {\text { RA - DINO }} = S _ {\text { DINO }} \cdot \exp \left(- \alpha e _ {\parallel} - \beta e _ {\perp}\right).\tag{24}
$$
Where $S_{\text{DINO}}$ is the standard DINOv3 feature similarity between the edited and target images, $\alpha=1$ and $\beta=0.8$ are hyperparameters.
#### DeQA Score
**Concept**: A general perceptual image quality metric that measures the realism and aesthetic quality of the edited image. Higher values indicate better image quality.
---
### 5. VLM Physical Plausibility
#### Phys-VLM
**Concept**: A VLM-based (Vision-Language Model) metric that evaluates the physical plausibility of the edited image, including lighting consistency, shadow correctness, contact and occlusion ordering, perspective consistency, and global scene coherence. The VLM assigns a score from 1 (severe physical artifacts) to 5 (perfect physical plausibility), with higher values indicating better physical consistency.
## 5.3. Baselines
The authors compare PhyEdit against 12 baselines grouped into 5 categories:
1. **Drag-based methods**: GoodDrag, LightningDrag. These are representative state-of-the-art drag-based 2D editing methods.
2. **Explicit manipulation methods**: Move-and-Act, PixelMan. These are representative explicit region-based 2D manipulation methods.
3. **3D-aware editing methods**: OBJECT 3DIT, GeoDiffuser, DiffusionHandles. These are representative prior 3D-aware image editing methods.
4. **Video-prior methods**: ChronoEdit. A state-of-the-art editing method that uses video priors for spatial manipulation.
5. **Commercial closed-source models**: Nano Banana Pro (Gemini 3 Pro Image), GPT-Image-1.5, Qwen-Image-2.0-Pro. These are the strongest publicly available commercial image editing models, used as upper-bound baselines.

   All baselines are provided with the maximum possible spatial information (masks, coordinates, explicit text descriptions of 3D movement) to ensure fair comparison.

---
# 6. Results & Analysis
All metrics in the experiments are linearly normalized to the [0, 100] range for readability, with higher values better for metrics marked with $\uparrow$, lower values better for metrics marked with $\downarrow$.
## 6.1. Core Results Analysis
The following are the quantitative results from Table 1 of the original paper:

| Method | DIoU↑ | Mask IoU↑ | AbsRel↓ | $\delta_{1.25}$↑ | Chamfer↓ | Centroid↓ | RA-DINO↑ | DeQA↑ | Phys-VLM↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GeoDiffuser | 51.72 | 20.10 | 67.64 | 31.40 | 73.41 | 64.56 | 14.78 | 56.72 | 54.62 |
| DiffusionHandles | 56.22 | 18.88 | 57.36 | 31.73 | 73.00 | 59.65 | 17.08 | 61.83 | 46.90 |
| Move-and-Act | 46.89 | 10.97 | 68.47 | 29.30 | 64.59 | 63.62 | 13.01 | 60.79 | 60.85 |
| OBJECT 3DIT | 46.63 | 10.18 | 66.93 | 32.75 | 62.30 | 64.14 | 14.31 | 48.01 | 66.65 |
| GoodDrag | 51.07 | 13.29 | 69.60 | 34.19 | 51.27 | 58.39 | 20.85 | 74.08 | 85.08 |
| PixelMan | 49.48 | 11.49 | 66.46 | 35.10 | 50.18 | 57.13 | 21.17 | 72.79 | 73.60 |
| Qwen-Image-Edit | 53.28 | 13.80 | 64.63 | 40.61 | 46.31 | 52.48 | 26.09 | 75.67 | 90.55 |
| LightningDrag | 53.81 | 18.90 | 57.07 | 35.99 | 45.76 | 53.57 | 21.92 | 73.60 | 88.60 |
| ChronoEdit | 48.92 | 9.26 | 65.80 | 36.35 | 45.02 | 54.40 | 21.73 | 75.29 | 92.15 |
| GPT-Image-1.5 $^{\dagger }$ | 52.33 | 11.34 | 70.95 | 36.50 | 39.79 | 52.78 | 23.80 | 75.82 | 88.68 |
| Qwen-Image-2.0-Pro $^{\dagger }$ | 56.48 | 15.60 | 55.93 | 41.39 | 29.64 | 43.48 | 31.04 | 68.26 | 82.91 |
| Nano Banana Pro $^{\dagger }$ | 59.97 | 18.93 | 55.02 | 46.11 | 25.33 | 35.62 | 34.77 | 77.48 | 91.06 |
| Ours | 65.33 | 27.20 | 49.53 | 51.08 | 18.93 | 32.12 | 36.91 | 75.48 | 93.72 |

*$^{\dagger}$ denotes proprietary closed-source commercial models*

### Key Findings:
1. **Overall SOTA Performance**: PhyEdit outperforms all 12 baselines (including the 3 closed-source commercial models) on 7 out of 9 metrics, including all 3D manipulation metrics (Chamfer, Centroid, AbsRel, $\delta_{1.25}$), 2D spatial metrics (DIoU, Mask IoU), RA-DINO, and Phys-VLM. Its DeQA score is nearly identical to the base Qwen-Image-Edit model, indicating that the geometric accuracy gains are achieved without sacrificing image quality.
2. **Performance vs Commercial Baselines**: Compared to the strongest commercial baseline Nano Banana Pro:
   - DIoU improves by 5.36 points (65.33 vs 59.97)
   - Chamfer distance reduces by 6.4 points (18.93 vs 25.33)
   - RA-DINO improves by 2.14 points (36.91 vs 34.77)
   - Phys-VLM improves by 2.66 points (93.72 vs 91.06)
3. **Multi-Object Manipulation Advantage**: The performance gap between PhyEdit and baselines is even larger in multi-object scenarios: the Chamfer distance gap vs Nano Banana Pro increases from 5.19 points in single-object scenes to 6.58 points in multi-object scenes, and the $\delta_{1.25}$ gap increases from 1.91 to 8.02 points. This shows PhyEdit is better at maintaining consistent 3D geometry for multiple objects simultaneously.

   Qualitative comparison results are shown below (Figure 5 from the original paper):

   ![该图像是 PhyEdit 论文中的定性结果对比图。图中展示了多组真实场景下的物体编辑任务，左侧为输入图像及掩码，右侧为本文方法与其他基线方法的生成结果对比，旨在直观展示该方法在物体缩放、位置调整及几何一致性方面的优越性能。](images/13.jpg)
   *该图像是 PhyEdit 论文中的定性结果对比图。图中展示了多组真实场景下的物体编辑任务，左侧为输入图像及掩码，右侧为本文方法与其他基线方法的生成结果对比，旨在直观展示该方法在物体缩放、位置调整及几何一致性方面的优越性能。*

Baselines often fail to move objects correctly, leave duplicate objects at the source position, place objects at incorrect depths, or fail to handle occlusions. PhyEdit produces physically accurate manipulations with correct positioning, scaling, occlusions, and object identity preservation.

PhyEdit also supports continuous object manipulation along a trajectory, as shown below (Figure 6 from the original paper):

![Figure 6: Continuous object manipulation along a trajectory. Given the initial image and a trajectory, PhyEdit performs continuous editing (solid borders). Intermediate frames are further interpolated by a video model (dashed borders). Notably, this robotic arm is out of our training distribution, demonstrating our strong generalization.](images/14.jpg)
*该图像是展示 PhyEdit 框架进行连续物体操作的示意图（图 6）。左侧为初始图像及带红色轨迹的 3D 模拟，右侧序列显示机械臂沿轨迹移动的编辑结果，实线框为 PhyEdit 生成，虚线框为视频模型插值，体现了对训练分布外物体的泛化能力。*

The model can generate physically consistent keyframes along the trajectory, which can be interpolated into a smooth manipulation video using a video interpolation model. The robotic arm in this example is out of the training distribution, demonstrating strong generalization ability.
## 6.2. Ablation Studies
### 6.2.1. Depth Supervision Methods Ablation
The authors compare three different depth supervision strategies to validate their design choice of pixel-level depth supervision. The architectures of the three variants are shown below (Figure 7 from the original paper):

![Figure 7: Architectures of different depth supervision methods. The core difference is highlighted by a red dashed box.](images/15.jpg)
*该图像是示意图，展示了图7中三种不同的深度监督方法架构(a)、(b)和(c)。红色虚线框突出了核心差异，包括在潜空间或像素空间预测深度，以及使用MSELoss或SILogLoss进行监督。*

1. **Latent-to-Latent Supervision**: Trains a small DiT module to predict the latent of the depth map from the image latent, supervising at the latent level.
2. **Latent-to-Depth Supervision**: Adds a DPT head on top of the latent module to predict the depth map from DiT hidden features, without decoding the edited image to pixels.
3. **Ours (Pixel-level Supervision)**: Decodes the edited image to RGB pixels, then predicts its depth and supervises against the ground-truth depth (the method used in PhyEdit).

   The quantitative results are shown in Table 2 of the original paper:

   | Method | DIoU↑ | AbsRel↓ | Chamfer↓ | RA-DINO↑ |
   | --- | --- | --- | --- | --- |
   | w/o Supervision | 62.37 | 50.92 | 24.52 | 33.53 |
   | Latent-to-Latent | 60.48 | 49.78 | 28.61 | 32.29 |
   | Latent-to-Depth | 64.19 | 49.73 | 20.87 | 35.93 |
   | Ours (pixel-level) | 65.33 | 49.53 | 18.93 | 36.91 |

### Key Findings:
- All depth supervision variants improve depth accuracy (AbsRel) over the no-supervision baseline.
- Latent-to-Latent supervision performs the worst: it reduces 2D and 3D accuracy compared to no supervision, as latent-level depth signals are too imprecise for manipulation.
- Latent-to-Depth supervision improves performance over no supervision, but is still worse than pixel-level supervision.
- Pixel-level supervision achieves the best performance across all metrics, as it provides the most precise geometric alignment signal.

  Qualitative comparison of methods with and without depth supervision is shown below (Figure 8 from the original paper):

  ![Figure 8: Qualitative comparison of methods with and without depth supervision.](images/17.jpg)
  *该图像是 Figure 8 的定性对比插图，展示了有无深度监督（depth supervision）对物体编辑效果的影响。上半部分为无监督的目标图像，下半部分为有监督的结果。红色框线突出显示了在引入深度监督后，物体在空间位置和尺度上的物理准确性得到了显著改善。*

Without depth supervision, the model fails to generate the small object at the target position, leaving only a blurry trace. With pixel-level depth supervision, the object is generated correctly at the target position with accurate scale.
---
### 6.2.2. Reference Image Ablation
The authors ablate the effect of the 3D preview reference image and reference-aware training. The results are shown in Table 3 of the original paper:

| Reference | Training | DIoU↑ | AbsRel↓ | Chamfer↓ | RA-DINO↑ |
| --- | --- | --- | --- | --- | --- |
| X | X | 45.58 | 68.22 | 55.38 | 18.85 |
| X | √ | 46.16 | 67.99 | 52.93 | 18.87 |
| √ | X | 53.28 | 64.63 | 46.31 | 26.09 |
| √ | √ | 65.33 | 49.53 | 18.93 | 36.91 |

### Key Findings:
- The 3D preview reference image is critical: adding the reference image alone improves Chamfer distance by ~9 points (55.38 vs 46.31) even without reference-aware training.
- The combination of reference image and reference-aware training provides the largest gain: Chamfer distance reduces by ~27 points (from 46.31 to 18.93), showing that the model learns to effectively use the explicit geometric guidance from the preview.
- Without the reference image, text-only control is very inaccurate, as fine-grained 3D intent is difficult to convey reliably with text alone.

  ---
### Additional Ablation Results
1. **Robustness to 3D Foundation Models**: PhyEdit is not tied to a specific 3D foundation model. Replacing Depth-Anything-3 with other 3D models (DA2, MoGe, VGGT, Pi3X) still leads to performance improvements over Nano Banana Pro, with stronger 3D models leading to better overall performance.
2. **Blind Human Evaluation**: In blind pairwise comparison against Nano Banana Pro, human annotators prefer PhyEdit in 78% of cases for overall plausibility, 81.3% for placement/scale accuracy, 69% for object identity preservation, and 74% for contact/occlusion correctness.
3. **Efficiency**: End-to-end inference for PhyEdit takes 11.78s per image on a single RTX PRO 6000 GPU at 768×432 resolution, compared to 7.67s for the base Qwen-Image-Edit model. The additional overhead comes from the 3D preprocessing step (0.152s) and processing the extra preview condition in the DiT. Peak VRAM usage increases only slightly from 57.7GB to 59.0GB.

   ---
# 7. Conclusion & Reflections
## 7.1. Conclusion Summary
This work makes three core contributions to the field of physically grounded image editing:
1. It proposes PhyEdit, a plug-and-play DiT-based image editing framework that uses explicit 3D geometric preview guidance and joint 2D-3D supervision to achieve physically accurate 3D object manipulation, outperforming all existing baselines including strong closed-source commercial models.
2. It introduces RealManip-40K, the first large real-world dataset for 3D object manipulation, with paired images, depth annotations, and 3D coordinate labels, filling a critical data gap in the field.
3. It proposes ManipEval, the first comprehensive benchmark for evaluating 3D manipulation accuracy, covering metrics for 2D alignment, depth accuracy, 3D point cloud similarity, image quality, and physical plausibility.
   This work represents a significant step towards building interactive world models and enabling real-world applications such as robotic manipulation planning and AR/VR content creation.
## 7.2. Limitations & Future Work
The authors identify three key limitations of the current work:
1. **Insufficient free-form prompt control**: The model's ability to follow additional free-form text instructions (e.g., changing object color/appearance while manipulating position) is limited, as training does not optimize heavily for the text branch.
2. **Failure on extreme cases**: The model struggles with highly complex cluttered scenes, extreme depth movements (e.g., moving an object very close to the camera), and recovering fine details when moving objects from far to near.
3. **Dependence on upstream geometry models**: Errors in upstream depth estimation, camera pose prediction, or object mask estimation propagate to the 3D preview, leading to editing failures. The model also struggles with transparent/reflective objects, and does not model physical dynamics such as collisions or non-rigid deformations.

   The authors suggest future research directions: improving text prompt alignment for combined appearance and manipulation edits, handling extreme motions and fine detail recovery, integrating physical dynamics simulation into the framework, and reducing dependence on upstream 3D models by integrating end-to-end 3D prediction into the DiT backbone.
## 7.3. Personal Insights & Critique
### Strengths
- **Practical design**: The plug-and-play nature of PhyEdit makes it easy to adapt to any existing DiT-based image editor, which lowers the barrier to adoption for both research and industry applications.
- **High-quality data and benchmark**: RealManip-40K and ManipEval fill a critical gap in the field, and will likely enable significant future research in 3D-aware image editing.
- **Strong empirical performance**: Outperforming closed-source commercial models is an impressive result, demonstrating the effectiveness of explicit geometric guidance over implicit 3D learning in large generative models.
### Weaknesses & Potential Improvements
- The current framework still relies on external 3D models, which introduces latency and failure points. Integrating lightweight depth and pose prediction directly into the DiT backbone would make the framework end-to-end and more robust.
- The model only supports rigid object manipulation. Extending it to handle non-rigid deformations (e.g., bending fabric, changing facial expressions) with physical constraints would significantly expand its use cases.
- Inference latency is still relatively high for real-time applications (e.g., AR/VR). Optimizing the 3D preprocessing step and using faster DiT backbones could enable real-time interaction.
### Broader Impact
PhyEdit has significant potential for real-world applications:
- **Robotics**: It can be used as a visual planner for robotic manipulation, generating predicted future states of the scene given desired object movements.
- **Content creation**: It enables physically accurate 3D object manipulation for photo editing, video production, and game design, reducing the need for manual 3D modeling.
- **AR/VR**: It can be used to edit real-world scenes in AR with correct 3D alignment, enabling more realistic interactive experiences.

  Overall, this work represents a major advance in physically grounded image editing, and its open-source dataset, benchmark, and code will likely drive significant progress in the field.