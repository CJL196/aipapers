# 1. Bibliographic Information

## 1.1. Title

The paper’s title, <strong>“BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing”</strong>, identifies the central topic: a method for editing the **geometry** of objects in single images—translating, scaling, rotating, and combining these operations—using **3D-aware visual prompts** instead of only text or coarse 2D cues. The name `BoxCtrl` refers to control through **bounding boxes**, especially the paper’s proposed `RGB 3D bounding box` representation.

The paper argues that geometric editing in 3D space is harder than semantic editing (e.g., “make it look snowy” or “change the object style”) because the model must understand and preserve spatial structure: where the object is, how large it is, and which direction it faces.

## 1.2. Authors

The authors are:

* **Feifei Wang**, City University of Hong Kong, China.
* **Shiyuan Yang**, City University of Hong Kong, China.
* **Xiaoyu Li**, Tencent, China.
* **Jing Liao**, City University of Hong Kong, China, marked with an asterisk, which commonly indicates a corresponding author.

  The affiliations suggest a research group active in computer graphics, computer vision, image generation, or interactive visual editing, with industry collaboration from Tencent. The paper’s emphasis on diffusion models, image manipulation, 3D bounding boxes, and reinforcement learning is consistent with work in generative visual media and controllable image editing.

## 1.3. Journal/Conference

The paper is provided as an **arXiv preprint** at:

* https://arxiv.org/abs/2606.23270v1
* https://arxiv.org/pdf/2606.23270v1

  The metadata supplied gives a publication timestamp of **2026-06-22**, but the source is an arXiv version rather than a confirmed peer-reviewed venue. The paper includes ACM-style `CCS Concepts` and `Additional Key Words and Phrases`, suggesting it may be formatted for an ACM graphics or multimedia venue, but its official acceptance status cannot be determined from the arXiv link alone. Therefore, it should be treated primarily as a **preprint** unless further publication information is available.

## 1.4. Publication Year

The paper is dated **2026** according to the provided metadata. The arXiv identifier `2606.23270v1` also indicates a submission or posting associated with mid-2026.

## 1.5. Abstract

The abstract summarizes the following points:

* **Problem:** Instruction-based image editing and multimodal large language models have made many editing tasks possible, but precise 3D geometric editing—translation, scaling, and rotation—remains difficult.
* **Proposed method:** `BoxCtrl`, a **3D-aware visual prompting framework**.
* **Core representation:** `RGB 3D bounding boxes` projected onto 2D images. Three orthogonal faces are painted with different colors, encoding **position**, **size**, and **orientation** in one compact visual prompt.
* **Key insight:** The colored boxes decouple **geometric control** from **appearance control**, helping the model learn correspondences between faces of the same color in latent space.
* **Training strategy:** A two-stage pipeline:
  1. **Supervised Fine-Tuning (`SFT`)** on a large synthetic paired dataset.
  2. **Reinforcement Learning (`RL`)** on unpaired real-world data, using rewards for geometric accuracy and visual fidelity.
* **Results:** State-of-the-art performance across translation, rotation, scaling, and composite editing tasks.

## 1.6. Original Source Link

The official arXiv source is:

* Abstract page: images/1.jpg)
*该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的实验结果对比图。图中展示了利用3D边界框作为视觉提示进行几何图像编辑的效果，包括餐桌场景的平移和钢琴场景的旋转。上方和下方分别显示了原始图像、编辑后的图像以及带有彩色3D边界框（红色、绿色、蓝色面）的可视化结果，证明了模型在保持视觉保真度的同时实现了精确的几何控制。*

The paper also demonstrates scaling:

![该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的实验结果对比图。图中展示了啤酒瓶和室内沙发的编辑前后效果，以及对应的3D边界框（RGB颜色编码）可视化，体现了模型在几何变换（如平移、缩放）中的控制能力。](images/2.jpg)
*该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的实验结果对比图。图中展示了啤酒瓶和室内沙发的编辑前后效果，以及对应的3D边界框（RGB颜色编码）可视化，体现了模型在几何变换（如平移、缩放）中的控制能力。*

Rotation:

![该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的示意图，展示了3D感知视觉提示框架的效果。图中包含四组对比示例（左右两列），分别展示了黑色玩具车、彩色长方体、毛绒玩具熊以及透明立方体在平移、旋转等几何编辑任务前后的变化。右侧图像显示了物体在3D空间中的位姿调整，同时保留了原始外观细节，体现了BoxCtrl框架在几何控制与外观保持方面的准确性。](images/3.jpg)
*该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的示意图，展示了3D感知视觉提示框架的效果。图中包含四组对比示例（左右两列），分别展示了黑色玩具车、彩色长方体、毛绒玩具熊以及透明立方体在平移、旋转等几何编辑任务前后的变化。右侧图像显示了物体在3D空间中的位姿调整，同时保留了原始外观细节，体现了BoxCtrl框架在几何控制与外观保持方面的准确性。*

And composition of transformations:

![该图像是 该图像展示了BoxCtrl框架在不同编辑任务中的效果对比。从上至下依次包括：红色玩具飞机的平移与缩放编辑、透明3D边界框的形态变化、公园长椅场景的平移编辑，以及底部对应的3D边界框控制示意（如绿色和红色框体），直观体现了3D感知视觉提示在几何图像编辑中的应用。](images/4.jpg)
*该图像是 该图像展示了BoxCtrl框架在不同编辑任务中的效果对比。从上至下依次包括：红色玩具飞机的平移与缩放编辑、透明3D边界框的形态变化、公园长椅场景的平移编辑，以及底部对应的3D边界框控制示意（如绿色和红色框体），直观体现了3D感知视觉提示在几何图像编辑中的应用。*

These examples emphasize the main goal: precise geometric control while preserving object identity, lighting, shadows, and background consistency.

### 2.1.2. Importance and Challenges in Prior Research

Geometric image editing matters for creative tools, virtual try-on, augmented reality, product visualization, robotics data augmentation, and cinematic editing. However, it is difficult for three main reasons.

First, **2D visual prompts are limited**. Many earlier methods use 2D control points, 2D bounding boxes, masks, blobs, or coarse crops. These are easy for users to draw, but they cannot reliably encode 3D orientation or perspective changes. When the object must rotate significantly, 2D cues may produce distorted or implausible geometry.

Second, **3D reconstruction-based methods are powerful but fragile**. Some approaches reconstruct a 3D mesh of the object, edit it in a 3D environment, render the edited mesh, and use the render as guidance. This can support true 3D transformations, but it depends on accurate 3D reconstruction and rendering. Reconstruction errors can propagate into the final image, and the workflow is more complex for ordinary users.

Third, **training data are scarce**. Supervised geometric editing requires pairs of images showing the same object or scene before and after an exact 3D transformation, along with accurate annotations for box position, size, and orientation. Real photographs rarely provide such ground truth because the exact 3D pose of the object and the exact desired edited appearance are unknown.

### 2.1.3. Entry Point and Innovative Idea

The paper’s entry point is to use a visual prompt that is more informative than a 2D box but simpler than a full 3D mesh: an `RGB 3D bounding box`.

A normal gray 3D bounding box can indicate position and scale, but it often leaves orientation ambiguous. By painting three orthogonal faces with different colors—conceptually red, green, and blue—the representation turns orientation into visible color layout. When the box is rotated, the colored faces move and reveal different faces. The diffusion model can learn that, for example, the red face corresponds to one side of the object, the green face to another, and the blue face to a third. This lets the model infer a relative rotation from source to target box.

The second major idea is the training strategy:

* Use a large synthetic dataset for `SFT` to teach the basic transformation-to-edit correspondence.
* Use real-world images without paired edited ground truth in an `RL` stage to improve generalization.
* Use a joint reward function that balances geometric accuracy and visual fidelity.

  This is important because synthetic data are easy to annotate but domain-shifted from real photos. RL on real images can refine behavior without requiring perfect ground-truth edited images.

## 2.2. Main Contributions / Findings

The paper’s main contributions are:

1. **A unified 3D-aware visual prompting framework for geometric image editing.**  
   The method supports translation, scaling, rotation, and composite edits within one model.

2. **A novel `RGB 3D bounding box` representation.**  
   The three colored orthogonal faces encode position, scale, and orientation more explicitly than gray 3D boxes or 2D boxes.

3. **A two-stage training pipeline: `SFT` followed by `RL`.**  
   `SFT` provides basic capability using synthetic paired data. `RL` improves real-world generalization using unpaired real images and a designed reward function.

4. **A scalable synthetic dataset.**  
   The authors construct about **23,976 samples** covering diverse objects and transformations, with precise transformation parameters and `3D bounding box` annotations.

5. **A comprehensive evaluation framework.**  
   The paper evaluates image quality, identity preservation, and geometric accuracy using metrics such as `PSNR`, `SSIM`, `LPIPS`, `CLIP-I`, `DINO-I`, `IoU`, and `RotAcc`.

The key finding is that the `RGB 3D bounding box` prompting mechanism, combined with `SFT-RL`, gives strong geometric accuracy, especially for rotation and composite edits, while preserving visual quality. The ablations show that dual `RGB` boxes are superior to gray boxes or single-box prompts, and that `RL` improves real-world geometric precision.

---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### 3.1.1. Geometric Image Editing in 3D Space

**Geometric image editing** means changing an object’s spatial pose or size rather than only its color, texture, or semantic content.

The paper focuses on three basic transformations:

* **Translation:** moving an object in 3D space.
* **Scaling:** changing the object’s size.
* **Rotation:** changing the object’s orientation.

  A **3D pose** usually includes:

* position, often represented as a center point in world coordinates;
* scale, which may be uniform or non-uniform along axes;
* orientation, often represented by rotation angles or a rotation matrix.

  When a 3D object is photographed, its 3D pose is projected into a 2D image. The resulting 2D appearance depends on perspective, occlusion, lighting, and object texture. Therefore, 3D-aware editing requires the model to reason about how a 3D transformation changes the 2D image.

### 3.1.2. Bounding Boxes and 3D Bounding Boxes

A **bounding box** is a compact spatial representation of an object.

* A **2D bounding box** is a rectangle in the image.
* A **3D bounding box** is a cuboid in 3D space. When projected into the image, it becomes a set of 2D polygons or a wireframe.

  A normal 3D bounding box can encode:

* where the object is;
* how large it is.

  But if all faces look the same, orientation can be ambiguous. Rotating a gray box may produce a visually similar projection. The paper solves this by coloring different faces differently.

### 3.1.3. RGB 3D Bounding Box

The `RGB 3D bounding box` is the core visual prompt.

Conceptually, the three orthogonal faces of the cuboid are painted with distinct colors, such as:

* red face,
* green face,
* blue face.

  When projected onto an image, these colored regions form a distinctive pattern. The pattern changes under rotation, scaling, and translation. Thus, the box simultaneously gives the model:

* **position** through the projected box center or extent;
* **scale** through the projected size;
* **orientation** through which colored face is visible and how the faces are arranged.

  The following schematic fragment illustrates the idea of projected colored boxes and their relationship to the real scene:

  ![该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的示意图。图中展示了一个带有对角线的圆形框图，以及一个由绿色和红色矩形组成的3D边界框投影示意图，下方配有对应的真实场景图像，用于说明3D感知视觉提示框架的几何编辑原理。](images/8.jpg)
  *该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的示意图。图中展示了一个带有对角线的圆形框图，以及一个由绿色和红色矩形组成的3D边界框投影示意图，下方配有对应的真实场景图像，用于说明3D感知视觉提示框架的几何编辑原理。*

### 3.1.4. Diffusion Models and Latent Space

A **diffusion model** is a generative model that learns to turn noise into a desired image. It does this by learning how to reverse a gradual noising process.

In a **latent diffusion model**, the model operates in a compressed latent space rather than directly in pixel space. A latent representation is a lower-dimensional code that a decoder can map back to pixels.

This matters because `BoxCtrl` is built on a diffusion transformer and works by learning correspondences in latent space. The model is not simply pasting pixels; it is regenerating an image conditioned on the source image and boxes.

### 3.1.5. Diffusion Transformer (`DiT`)

A **Diffusion Transformer**, abbreviated `DiT`, is a transformer-based architecture used for diffusion generation.

Instead of a convolutional U-Net, a `DiT` processes image latent patches as tokens. These tokens interact through **self-attention**.

A standard self-attention operation is:

\$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{T}}{\sqrt{d_k}}\right)V
\$

where:

* $Q$ are query vectors, representing what each token is looking for;
* $K$ are key vectors, representing what each token provides;
* $V$ are value vectors, containing the information to be aggregated;
* $d_k$ is the dimensionality of the key/query space;
* $\sqrt{d_k}$ scales the dot products to stabilize attention;
* $\mathrm{softmax}$ converts scores into a probability distribution over tokens.

  This formula is not written in the paper, but it is a standard and important concept for understanding `DiT` blocks and `LoRA` injection into attention projections.

### 3.1.6. Flow Matching

The paper states that `SFT` uses a **flow matching loss**. Flow matching is a training formulation for generative models in which the model learns a velocity field that transports noise toward a target sample.

A common conditional flow-matching objective is:

\$
\mathcal{L}_{\mathrm{FM}}
=
\mathbb{E}_{t,x_0,x_1,c}
\left[
\left\|
v_{\theta}(x_t,c,t)
-
(x_1-x_0)
\right\|_2^2
\right]
\$

where:

* $x_0$ is a noise sample, often drawn from a Gaussian distribution;
* $x_1$ is a clean target latent;
* $x_t$ is an interpolated state between noise and target at time $t$;
* $c$ is conditioning information;
* $v_{\theta}$ is the learned velocity field;
* $x_1-x_0$ is the target velocity direction in a simple linear path;
* $\|\cdot\|_2^2$ is squared Euclidean distance.

  The paper does not provide this exact equation, but it is the standard idea behind flow-matching diffusion transformer training. In `BoxCtrl`, the condition $c$ includes the source image, source box, target box, and optional text instruction.

### 3.1.7. Low-Rank Adaptation (`LoRA`)

**Low-Rank Adaptation**, or `LoRA`, is a parameter-efficient fine-tuning method.

Instead of updating all weights of a large model, `LoRA` inserts small trainable low-rank matrices into existing linear or projection layers.

Suppose a pretrained weight matrix is $W \in \mathbb{R}^{m \times n}$. `LoRA` learns a small update:

\$
W' = W + \Delta W
\$

where:

\$
\Delta W = BA
\$

with:

* $B \in \mathbb{R}^{m \times r}$,
* $A \in \mathbb{R}^{r \times n}$,
* $r \ll \min(m,n)$.

  This is efficient because only $A$ and $B$ are trained. `BoxCtrl` uses `LoRA` in attention projection layers and linear layers of the `DiT` blocks.

### 3.1.8. Visual Prompting

A **visual prompt** is an image-like condition rather than a text prompt. Examples include:

* masks,
* control points,
* sketches,
* 2D bounding boxes,
* rendered 3D meshes,
* source-target reference images.

  Visual prompts can be more precise than text for spatial tasks. `BoxCtrl` uses `RGB 3D bounding boxes` as abstract but geometry-aware visual prompts.

### 3.1.9. Reinforcement Learning for Diffusion Models

In **reinforcement learning**, or `RL`, a model is improved by maximizing a reward.

For image generation, a reward model evaluates generated images. For `BoxCtrl`, the reward checks:

* whether the edited object appears in the correct place and size;
* whether it has the correct orientation;
* whether the edited image remains visually realistic and faithful.

  The paper uses `DiffusionNFT`, an online RL method for diffusion models, to optimize sampling trajectories.

### 3.1.10. Reward Models: `GroundingDINO`, `OrientAnything V2`, and `CLIP`

The method uses existing models as reward functions:

* `GroundingDINO`: open-set object detection; used to estimate the object’s 2D bounding box.
* `OrientAnything V2`: orientation estimation; used to estimate rotation angle.
* `CLIP`: contrastive image-text model; used to measure image similarity or visual fidelity.

  These are not new to the paper but are adapted into a joint reward.

## 3.2. Previous Works

### 3.2.1. Semantic Prompting Methods

Some earlier 3D-aware editing methods use abstract semantic conditioning.

Examples include:

* `Object3DIT`: combines transformation parameters with reference image embeddings.
* `Neural Assets`: uses target 3D pose tokens with appearance features.

  The issue is the **semantic-to-visual gap**: numeric parameters are not directly grounded in the image’s visual structure. `BoxCtrl` instead uses projected visual prompts, which better align with the visual priors of pretrained diffusion transformers.

### 3.2.2. 2D Visual Prompting Methods

2D-guided methods include:

* `Diffusion Handles`: lifts activations to 3D using depth and warps them, then edits.
* `Magic Fixup`: refines coarse 2D crop-and-paste edits using diffusion.
* `FreeFine`: training-free geometric editing on diffusion models.
* `BlobCtrl`: uses blobs for element-level control.
* `GeoDiffuser`: geometry-based image editing.

  These methods can be intuitive, but 2D warping struggles with large rotations and perspective changes. If a chair rotates strongly, a 2D crop or blob cannot accurately predict all visible faces, occlusions, and self-shadow changes.

### 3.2.3. 3D Mesh or Reconstruction-Based Methods

3D-guided methods include:

* `Image Sculpting`: uses single-view reconstruction and 3D manipulation.
* `BlenderFusion`: renders 3D-grounded guidance.
* `3D-Fixup`: uses 3D priors for photo editing.
* `I2V3D`: uses 3D guidance in image-to-video contexts.

  These methods can provide detailed reference images, but they require accurate 3D reconstruction and rendering. Reconstruction errors, mesh artifacts, or projection mismatches can damage the final edit. They also demand more technical expertise.

### 3.2.4. 3D-Aware Generation Methods

Other related systems include:

* `LooseControl`: uses depth-conditioned control but lacks precise orientation representation in the paper’s critique.
* `Build-A-Scene`: supports interactive 3D layout control but can introduce artifacts from warped latent guidance.
* `Customizing Text-to-Image Diffusion with Object Viewpoint Control`: requires multiple views or personalization.
* `ORIGEN`: focuses on orientation grounding in text-to-image generation.
* `Compass Control`: controls multi-object orientation in text-to-image generation.
* `Omran et al.`: targets scene-aware object placement.

  `BoxCtrl` differentiates itself by performing single-image geometric editing end-to-end using `RGB 3D bounding boxes`, avoiding explicit mesh recovery while representing orientation more explicitly than gray boxes.

## 3.3. Technological Evolution

The field has evolved roughly as follows:

1. **Text-based instruction editing**  
   Early controllable editing used text prompts such as “move the cat left.” Flexible but imprecise.

2. **2D visual control**  
   Masks, boxes, points, and blobs improved spatial alignment but remained weak for true 3D transformations.

3. **3D reconstruction and rendering**  
   Lifting objects to 3D enabled real rotations and scaling, but pipelines became heavy and error-prone.

4. **Abstract 3D visual prompting**  
   Gray 3D boxes and pose parameters offered compact control but had orientation ambiguity or semantic-to-visual gaps.

5. **Hybrid supervised/RL training for diffusion**  
   Modern systems combine synthetic supervision with reinforcement learning to improve generalization and task-specific behavior.

`BoxCtrl` sits at the intersection of abstract visual prompting, latent diffusion, synthetic data curation, and diffusion-model reinforcement learning.

## 3.4. Differentiation Analysis

Compared with related methods, `BoxCtrl` differs in several ways:

* **Against text-only editing:**  
  It uses explicit visual geometric conditions, not just ambiguous instructions.

* **Against 2D visual prompting:**  
  Its `RGB 3D bounding boxes` encode orientation and 3D spatial structure more directly.

* **Against gray 3D boxes:**  
  Colored faces disambiguate rotation.

* **Against 3D mesh rendering:**  
  It avoids explicit reconstruction and end-to-end generates edits in latent space.

* **Against synthetic-only training:**  
  It adds `RL` on real images to bridge the sim-to-real domain gap.

* **Against pure reward optimization:**  
  It starts from a strong pretrained model and `SFT`, so the model first learns the task before reinforcement learning refines it.

---

# 4. Methodology

## 4.1. Principles

The core principle of `BoxCtrl` is to separate **geometry** from **appearance** using a compact visual prompt.

The geometry is encoded in the pair of `RGB 3D bounding boxes`:

* $B_s$: source box, representing the object’s original 3D pose.
* $B_t$: target box, representing the desired 3D pose.

  The appearance is taken from the source image:

* $I_s$: original photograph containing the object.

  The model learns to infer a relative geometric transformation from $B_s$ to $B_t$ and apply that transformation to the object in $I_s$.

The colored faces are essential. Because red, green, and blue faces are consistently assigned to different sides of the box, the model can learn correspondences:

* the red face in $B_s$ should correspond to the red face in $B_t$ after rotation;
* the green face indicates another side;
* the blue face indicates the third orthogonal side.

  This gives the diffusion model a visual example of the intended rotation without requiring a rendered mesh or 3D parameters alone.

## 4.2. Task Definition

The paper formalizes the task as:

\$
I_{t}
=
f_{\theta}(z_{0} \mid I_{s}, B_{s}, B_{t}, T)
\$

where:

* $I_t$ is the generated edited image;
* $z_0$ is a sampled noise latent;
* $z_0 \sim \mathcal{N}(0,I)$ means $z_0$ is drawn from a standard Gaussian distribution;
* $I_s$ is the source image;
* $B_s$ is the source `RGB 3D bounding box`;
* $B_t$ is the target `RGB 3D bounding box`;
* $T$ is the text instruction;
* $f_\theta$ is the diffusion transformer parameterized by $\theta$;
* the vertical bar `|` denotes conditioning.

  This equation says that the model maps a noise sample to an image conditioned on the original image, the two boxes, and the instruction.

The desired output should:

* apply the transformation implied by the box pair;
* preserve object identity;
* preserve or plausibly adjust lighting and shadows;
* leave unrelated content unchanged.

## 4.3. RGB 3D Bounding Box Visual Prompting

The paper compares several prompting styles:

* 2D warping-based prompts;
* 3D mesh-based prompts;
* 2D bounding boxes;
* gray 3D bounding boxes;
  `RGB 3D bounding boxes`.

Figure 2 summarizes this comparison. It shows that detailed warping or mesh prompting can be fragile, while abstract 2D or gray 3D boxes lack orientation information. The proposed `RGB 3D boxes` produce more accurate geometric edits.

The following figure (Figure 2 from the original paper) shows the comparison of visual prompting methods:

![Fig. 2. Comparison of visual prompting for geometric editing. We contrast 2D warping-based prompting and 3D mesh prompting with abstract visual prompting, including 2D bounding boxes, 3D gray bounding boxes, and our RGB 3D bounding boxes. The proposed RGB 3D bounding boxes produce notably more accurate geometric edits. Source Image and the 3D Mesh column (both prompting and result) are from Image Sculpting \[Yenphraphai et al. 2024\].](images/5.jpg)
*该图像是图2，展示了用于几何编辑的视觉提示对比。图表分为两行：上行为视觉提示（Source Image, 2D Warp, 3D Mesh, 2D Bbox, Gray 3D Bbox, RGB 3D Bbox），下行为对应的旋转72度编辑结果。对比了基于2D形变、3D网格以及不同边界框（2D、灰色3D、RGB 3D）的提示方法，表明提出的RGB 3D边界框能产生最准确的几何编辑效果。*

The `RGB 3D bounding box` works because:

1. **Position:**  
   The projected box center and extent indicate where the object should be.

2. **Scale:**  
   The projected box size indicates how large the object should be.

3. **Orientation:**  
   The visible colored faces indicate how the object is rotated.

For example, if the source box shows the red face strongly and the target box shows the blue face strongly, the model learns that the object should rotate so that a different side becomes visible.

This representation is more abstract than a rendered mesh but more informative than a gray box. It avoids pixel-level warping artifacts and avoids requiring an exact 3D reconstruction of the object.

The paper also notes that providing both source and target boxes is crucial. A single target box tells the model where to edit, but a source-target pair provides an in-context visual example of the transformation. This helps the model generalize relative transformations to real images.

## 4.4. Architecture and Tokenization

`BoxCtrl` is built on `FLUX.1-Kontext-dev`, a `DiT`-based image editing model. The pipeline overview is shown in Figure 3.

The following figure (Figure 3 from the original paper) shows the pipeline overview:

![Fig. 3. Pipeline Overview. Our method processes instructions, source images, and box pairs into conditional tokens for geometric image editing. The model is trained via SFT followed by RL, utilizing a DiT-based policy optimized using GroundingDINO, OrientAnythingV2, and CLIP as geometry reward models. Key components include: (1) Visual Prompting: 2D-projected 3D boxes with RGB faces; (2) Tokenization: Concatenated sequence of text tokens \[B, L, D\] and visual tokens \[B, 4N, D\]; (3) Box Injection LoRA: Parallel LoRA integrated into QKV, output, and FFN layers; (4) Channel-biased PE: Modality-specific offsets to differentiate noise latent, image condition, source box and target box tokens.](images/6.jpg)
*该图像是BoxCtrl训练范式的流程图（Fig. 3）。展示了通过SFT和RL两阶段训练，利用DiT Blocks和Box Injection LoRA处理文本、噪声及条件分支（源图像与目标框）的流水线，并包含几何奖励模型优化策略。*

Based on the figure caption and text, the architecture includes:

### 4.4.1. Input Conditioning

The model processes:

* text tokens from the instruction $T$;
* a noise latent;
* an image condition from $I_s$;
* a source box condition from $B_s$;
* a target box condition from $B_t$.

  The tokenization is described as concatenating:

* text tokens with shape `[B,L,D]`;
* visual tokens with shape `[B,4N,D]`.

  Here:

* $B$ is batch size;
* $L$ is text sequence length;
* $D$ is hidden dimension;
* $N$ is number of visual tokens per condition;
* `4N` reflects multiple visual condition streams, likely noise latent, source image, source box, and target box.

### 4.4.2. `Box Injection LoRA`

The caption describes a parallel `LoRA` integrated into:

* QKV projections,
* output projection,
* feed-forward network (`FFN`) layers.

  This means the model can adapt to the new box condition without modifying all pretrained weights.

In attention layers, the QKV projections determine queries, keys, and values. Adding `LoRA` there allows the model to learn how to attend between:

* the object in the source image;
* the source box;
* the target box;
* the text instruction.

### 4.4.3. Channel-Biased Positional Encoding

The caption mentions `Channel-biased PE`: modality-specific offsets to differentiate:

* noise latent;
* image condition;
* source box;
* target box.

  This is important because all conditions may be represented as visual tokens in the `DiT`. Without modality-specific offsets, the model might confuse the source image with a box prompt. The offsets help the transformer distinguish “this token is part of the object appearance” versus “this token is a geometric control cue.”

## 4.5. Supervised Fine-Tuning

The first training stage is **Supervised Fine-Tuning**, or `SFT`.

The paper uses `LoRA` for parameter-efficient fine-tuning. `LoRA` weights are injected into attention projection layers and linear layers inside `DiT` blocks.

The training input is a tuple:

* source image;
* source box;
* target box;
* text instruction.

  The model is optimized with a **flow matching loss**. In standard flow-matching terms, this can be written as:

\$
\mathcal{L}_{\mathrm{FM}}
=
\mathbb{E}_{t,x_0,x_1,c}
\left[
\left\|
v_{\theta}(x_t,c,t)
-
(x_1-x_0)
\right\|_2^2
\right]
\$

where:

* $v_\theta$ is the velocity predicted by the `DiT`;
* $x_t$ is the noisy or interpolated latent at timestep $t$;
* $x_0$ is the initial noise latent;
* $x_1$ is the target clean latent;
* $c$ is the conditioning: source image, source box, target box, and text.

  In plain language, the model learns how to move from noise toward the correct edited image under the given conditions.

`SFT` gives the model the fundamental ability to perform geometric editing, but it is mostly trained on synthetic images. Synthetic images are clean and annotated, but they differ from real photographs in texture, illumination, occlusion, background clutter, and camera noise.

## 4.6. Reinforcement Learning

The second stage is online reinforcement learning using `DiffusionNFT`.

The paper adapts `DiffusionNFT` to improve real-world generalization. The idea is that the policy model generates samples, receives rewards, and updates its velocity field to favor high-reward trajectories.

### 4.6.1. Rollout Procedure

During RL training:

1. The current policy $\theta$ generates $K$ context-conditioned samples:

   \$
\{x_0^k\}_{k=1}^K
\$

where $x_0^k$ represents a generated clean latent image sample for the $k$-th rollout.

2. Each sample is evaluated by the reward model. The rewards are normalized:

   \$
r \in [0,1]
\$

3. Forward noise is added to a generated sample to construct an intermediate state $x_t$.

4. The model is optimized so that its velocity field moves toward high-reward samples and away from low-reward samples.

### 4.6.2. DiffusionNFT Objective

The paper presents the following weighted flow-matching loss:

\$
\mathbb{E}_{\boldsymbol{c}, \pi^{\text{old}}(\boldsymbol{x}_0|\boldsymbol{c}), t}
\left[
r
\left\|
\boldsymbol{v}_{\theta}^{+}
(\boldsymbol{x}_t,\boldsymbol{c},t)
-
\boldsymbol{v}
\right\|_2^2
+
(1-r)
\left\|
\boldsymbol{v}_{\theta}^{-}
(\boldsymbol{x}_t,\boldsymbol{c},t)
-
\boldsymbol{v}
\right\|_2^2
\right]
\$

where:

* $\boldsymbol{c}$ is the conditioning signal, containing image, boxes, and text;
* $\pi^{\text{old}}(\boldsymbol{x}_0|\boldsymbol{c})$ is the old policy distribution that generates samples conditioned on $\boldsymbol{c}$;
* $t$ is the diffusion time variable;
* $r$ is the normalized reward for the generated sample;
* $\boldsymbol{v}$ is the target velocity pointing toward the generated clean sample $\boldsymbol{x}_0$;
* $\boldsymbol{v}_{\theta}^{+}$ is the implicit positive policy;
* $\boldsymbol{v}_{\theta}^{-}$ is the implicit negative policy;
* $\|\cdot\|_2^2$ is squared Euclidean distance.

  The positive and negative policies are defined as:

\$
\boldsymbol{v}_{\theta}^{+}(\boldsymbol{x}_t,\boldsymbol{c},t)
:=
(1-\beta)\boldsymbol{v}^{\mathrm{old}}(\boldsymbol{x}_t,\boldsymbol{c},t)
+
\beta\boldsymbol{v}_{\theta}(\boldsymbol{x}_t,\boldsymbol{c},t)
\$

\$
\boldsymbol{v}_{\theta}^{-}(\boldsymbol{x}_t,\boldsymbol{c},t)
:=
(1+\beta)\boldsymbol{v}^{\mathrm{old}}(\boldsymbol{x}_t,\boldsymbol{c},t)
-
\beta\boldsymbol{v}_{\theta}(\boldsymbol{x}_t,\boldsymbol{c},t)
\$

where:

* $\boldsymbol{v}^{\mathrm{old}}$ is the velocity field of the old policy;
* $\boldsymbol{v}_{\theta}$ is the velocity field of the current trainable policy;
* $\beta$ controls the reinforcement strength.

  The intuition is:

* when reward $r$ is high, the loss emphasizes the positive policy and encourages the current model to move toward the generated high-reward sample;
* when reward $r$ is low, the term `(1-r)` emphasizes the negative policy, discouraging trajectories that produce low-reward samples.

  This avoids a simple “generate and maximize scalar reward” update by working through velocity-field regularization, which is compatible with diffusion or flow-matching training.

## 4.7. Reward Function Design

The success of RL depends on the reward. The paper designs a joint reward for:

* translation and scaling;
* rotation;
* visual fidelity.

### 4.7.1. Translation and Scaling Reward

The paper uses 2D bounding-box `IoU`.

It detects the edited object’s bounding box in the generated image using `GroundingDINO`, producing $B_{\text{pred}}$. The target box is $B_{\text{tgt}}$. The reward is:

\$
r_{\text{trans\_scale}}
=
\operatorname{IoU}(B_{\text{pred}},B_{\text{tgt}})
=
\frac{
\operatorname{Area}(B_{\text{pred}} \cap B_{\text{tgt}})
}{
\operatorname{Area}(B_{\text{pred}} \cup B_{\text{tgt}})
}
\$

where:

* $B_{\text{pred}}$ is the predicted 2D bounding box in the edited image;
* $B_{\text{tgt}}$ is the target 2D bounding box derived from the target `3D bounding box`;
* $\cap$ denotes the intersection area;
* $\cup$ denotes the union area.

  This reward is simple but effective for encouraging the object to appear in the correct image region and approximate correct size.

However, it is important to understand its limitations:

* It is a **2D proxy** for 3D translation.
* Depth translation may not significantly change the projected 2D box.
* Scaling reward can conflate object size with camera distance or perspective.
* Detection errors can produce misleading rewards.

### 4.7.2. Rotation Reward

For rotation, the paper uses `OrientAnything-v2` to estimate predicted rotation angle.

Let:

* $\theta_{\text{tgt}}$ be the target rotation angle;
* $\theta_{\text{pred}} \in [0^\circ,360^\circ]$ be the predicted rotation angle in the edited image.

  The reward is:

\$
r_{\mathrm{rot}}
=
0.5
+
0.5\cos(\theta_{\mathrm{pred}}-\theta_{\mathrm{tgt}})
\$

where:

* $\theta_{\text{pred}}$ is the estimated orientation angle;
* $\theta_{\text{tgt}}$ is the desired orientation angle;
* $\cos(\cdot)$ maps angular difference into a smooth score;
* adding `0.5` and multiplying by `0.5` normalizes the reward from `[-1,1]` to `[0,1]`.

  This gives a reward near `1` when the predicted and target angles match, and near `0` when they are opposite.

### 4.7.3. Image Fidelity Reward

The visual fidelity reward $r_{\text{sim}}$ is computed using `CLIP` image similarity. It measures whether the edited image remains globally faithful to the source image, especially outside the edited object or in overall scene style.

A general cosine-similarity form is:

\$
\mathrm{Cos}(u,v)
=
\frac{u^T v}{\|u\|_2\|v\|_2}
\$

where:

* $u$ is the image embedding of the source image;
* $v$ is the image embedding of the edited image;
* $u^T v$ is their dot product;
* $\|u\|_2$ and $\|v\|_2$ are Euclidean norms.

  The paper does not provide the exact CLIP-similarity equation, but cosine similarity between `CLIP` embeddings is the standard form.

### 4.7.4. Joint Reward

The final reward is:

\$
r(I_{\text{pred}}, I_{\text{src}}, T)
=
\lambda_{\text{sim}} r_{\text{sim}}(I_{\text{pred}}, I_{\text{src}})
+
\lambda_{\text{ts}} r_{\text{trans\_scale}}(I_{\text{pred}})
+
\lambda_{\text{rot}} r_{\mathrm{rot}}(I_{\text{pred}})
\$

where:

* $I_{\text{src}}$ is the input source image;
* $I_{\text{pred}}$ is the edited generated image;
* $T$ is the text instruction;
* $\lambda_{\text{sim}}$ weights visual similarity;
* $\lambda_{\text{ts}}$ weights translation and scaling;
* $\lambda_{\text{rot}}$ weights rotation.

  The paper does not explicitly list the numerical weights in the main text shown here, but the design principle is that geometry and fidelity must be balanced. If geometric weights are too high, the model may produce correct boxes but distorted images. If fidelity weight is too high, the model may avoid editing.

### 4.7.5. Zero-Reward Fallback

RL can be unstable if the reward detector fails. The paper introduces a zero-reward fallback:

* If `GroundingDINO` confidence is below `0.25`, the sample is invalid and assigned zero reward.
* If `OrientAnythingV2` confidence is below `0.5`, the sample is invalid and assigned zero reward.

  The paper reports failure rates of approximately:

* $1\%$ for `GroundingDINO`;
* $8\%$ for `OrientAnythingV2`.

  This prevents unreliable positive rewards from misleading the policy, but it may also penalize difficult or unusual images.

## 4.8. Dataset Construction

### 4.8.1. SFT Dataset

The `SFT` dataset contains:

* about **23,976 samples**;
* about **235 objects**;
* built with `Kubric`, which is based on `Blender`;
* objects from the `GSO` dataset, the Google Scanned Objects dataset.

  For each object:

1. The camera viewpoint is fixed.
2. An HDRI environment is randomly chosen as background.
3. The object is placed in the scene.
4. Random transformations are applied:
   * translation range: `[-0.5,0.5]`;
   * scaling range: `[0.3,3.0]`;
   * rotation along the y-axis range: `[-180,180]`.
5. Object placement is adjusted to avoid unnatural ground penetration.
6. Paired images and corresponding box images are rendered.

   Rotations are sampled uniformly every $30^\circ$, and ordered pairs are formed as source and target images. `Gemini-2.5-Flash` is used to generate captions.

The paper includes example instructions such as:

> “Turn left 150.0 degrees, shrink by a factor of 0.90, move left 0.10.”

and:

> “Turn right 120.0 degrees, enlarge by a factor of 1.20, move left 0.10.”

These examples show that the instructions can be composite: rotation, scaling, and translation are combined.

### 4.8.2. RL Dataset

The `RL` dataset contains:

* **1,164 unpaired editing samples**;
* base images from `PIE-Bench` and `Subjects200k`;
* categories:
  * humans: 20%;
  * animals: 40%;
  * scenes: 40%.

    Editing instructions are procedurally generated for translation, rotation, scaling, and composite transformations.

The pipeline is:

1. Use `DetAny3D` to estimate initial 3D bounding boxes in real images.
2. Apply the specified transformation to obtain target 3D bounding boxes.
3. Use the source-target box pair as geometric conditioning.
4. Generate edited images with the policy.
5. Score them using the reward function.

   No ground-truth edited image is needed, which is why this stage can use unpaired real data.

---

# 5. Experimental Setup

## 5.1. Datasets

The experiments use both synthetic and real data.

### 5.1.1. Synthetic Evaluation Set

For synthetic evaluation, the authors curate **100 unseen samples** using the same tools as the SFT dataset. These samples have ground-truth images and annotations, enabling metrics such as `PSNR`, `SSIM`, `LPIPS`, object identity metrics, and geometric accuracy.

### 5.1.2. Real-World Evaluation Set

For real-world validation, they evaluate approximately **100 samples per editing task** from public datasets, including:

* `PIE-Bench`;
* `Subjects200k`;
* `ObjectMover Benchmark`.

  Real-world evaluation does not have perfect ground-truth edited images, so it relies on detection-based and similarity-based metrics, as well as human evaluation mentioned in the supplementary material.

### 5.1.3. Dataset Comparison

The paper compares its dataset against prior geometric editing datasets.

The following are the results from Table 1 of the original paper:

| Dataset | Accurate P | 3D Bboxes | Edit instruction |
| :--- | :--- | :--- | :--- |
| Obj3DIT | √ | ✗ | √ |
| Magic Fixup | ✗ | ✗ | ✗ |
| 3D Fixup | ✗ | ✗ | ✗ |
| Neural Assets | √ | √ | ✗ |
| Blenderfusion | √ | √ | ✗ |
| Ours | √ | √ | √ |

This table supports the paper’s claim that its dataset is comprehensive: it has accurate transformation parameters, 3D bounding boxes, and editing instructions.

## 5.2. Evaluation Metrics

The paper evaluates three aspects:

* image quality;
* identity preservation;
* geometric accuracy.

### 5.2.1. Image Quality Metrics

#### PSNR

**Peak Signal-to-Noise Ratio**, or `PSNR`, measures pixel-level reconstruction quality. Higher is better.

First compute mean squared error:

\$
\mathrm{MSE}(I,\hat{I})
=
\frac{1}{3HW}
\sum_{i=1}^{H}
\sum_{j=1}^{W}
\sum_{c=1}^{3}
\left(
I_{i,j,c}
-
\hat{I}_{i,j,c}
\right)^2
\$

where:

* $H$ and $W$ are image height and width;
* $c$ indexes color channels;
* $I$ is the ground-truth or reference image;
* $\hat{I}$ is the generated image.

  Then:

\$
\mathrm{PSNR}(I,\hat{I})
=
10\log_{10}
\left(
\frac{L^2}{\mathrm{MSE}(I,\hat{I})}
\right)
\$

where:

* $L$ is the maximum pixel value, often `255` for 8-bit images or `1.0` for normalized images.

  `PSNR` is useful for synthetic paired evaluation but can be overly sensitive to small pixel shifts.

#### SSIM

**Structural Similarity Index**, or `SSIM`, measures perceived structural similarity. Higher is better.

For an image patch or window $p$:

\$
\mathrm{SSIM}_p(x,y)
=
\frac{
(2\mu_x\mu_y + C_1)(2\sigma_{xy}+C_2)
}{
(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)
}
\$

The final SSIM is the average over windows:

\$
\mathrm{SSIM}(x,y)
=
\frac{1}{N}
\sum_{p=1}^{N}
\mathrm{SSIM}_p(x,y)
\$

where:

* $x$ and $y$ are corresponding patches;
* $\mu_x$ and $\mu_y$ are mean intensities;
* $\sigma_x^2$ and $\sigma_y^2$ are variances;
* $\sigma_{xy}$ is covariance;
* $N$ is the number of patches;
* $C_1=(K_1L)^2$ and $C_2=(K_2L)^2$ stabilize the division;
* typical constants are $K_1=0.01$, $K_2=0.03$.

  `SSIM` focuses on luminance, contrast, and structure rather than raw pixel error.

#### LPIPS

**Learned Perceptual Image Patch Similarity**, or `LPIPS`, measures perceptual distance using deep features. Lower is better.

A standard form is:

\$
d_{\mathrm{LPIPS}}(x,y)
=
\sum_{l=1}^{L}
w_l
\left\|
\phi_l(x)-\phi_l(y)
\right\|_2^2
\$

where:

* $x$ and $y$ are the two images;
* $L$ is the number of feature layers;
* $\phi_l$ extracts normalized features from layer $l$ of a pretrained network;
* $w_l$ are learned scalar weights;
* $\|\cdot\|_2^2$ is squared distance.

  `LPIPS` is more aligned with human perception than `PSNR` for many generative tasks.

### 5.2.2. Identity and Visual Fidelity Metrics

#### CLIP-I

`CLIP-I` measures image similarity using the image encoder of `CLIP`.

Let $f_{\mathrm{CLIP}}$ be the `CLIP` image encoder.

\$
\mathrm{CLIP\text{-}I}(I_a,I_b)
=
\frac{
f_{\mathrm{CLIP}}(I_a)^T
f_{\mathrm{CLIP}}(I_b)
}{
\|f_{\mathrm{CLIP}}(I_a)\|_2
\|f_{\mathrm{CLIP}}(I_b)\|_2
}
\$

where:

* $I_a$ is one image or image crop;
* $I_b$ is the reference image or crop;
* the result is cosine similarity in embedding space.

  Higher `CLIP-I` indicates greater semantic or visual similarity.

#### DINO-I

`DINO-I` is analogous to `CLIP-I`, but uses a `DINO` self-supervised vision model encoder.

\$
\mathrm{DINO\text{-}I}(I_a,I_b)
=
\frac{
f_{\mathrm{DINO}}(I_a)^T
f_{\mathrm{DINO}}(I_b)
}{
\|f_{\mathrm{DINO}}(I_a)\|_2
\|f_{\mathrm{DINO}}(I_b)\|_2
}
\$

where:

* $f_{\mathrm{DINO}}$ is the image encoder from `DINO`;
* the result is cosine similarity.

  `DINO` features often emphasize object-level semantic similarity and can be sensitive to object identity.

### 5.2.3. Geometric Accuracy Metrics

#### IoU

For translation and scaling evaluation, the paper uses bounding-box `IoU`:

\$
\operatorname{IoU}(B_{\text{pred}},B_{\text{tgt}})
=
\frac{
\operatorname{Area}(B_{\text{pred}} \cap B_{\text{tgt}})
}{
\operatorname{Area}(B_{\text{pred}} \cup B_{\text{tgt}})
}
\$

where:

* $B_{\text{pred}}$ is the detected predicted box;
* $B_{\text{tgt}}$ is the target box;
* intersection area is the overlapped region;
* union area is the total region covered by either box.

  Higher `IoU` means better spatial alignment.

For synthetic data, the paper also uses `Grounding-SAM` to extract 2D masks and computes `IoU` between predicted and ground-truth masks.

#### RotAcc

The paper uses `RotAcc` to evaluate rotation accuracy using `OrientAnything-V2`. It does not explicitly define the full formula in the main text, but the rotation reward provides a paper-consistent normalized angular accuracy measure.

A reasonable implementation is:

\$
\mathrm{RotAcc}
=
\frac{1}{N}
\sum_{i=1}^{N}
\left[
0.5
+
0.5\cos(\theta_{\mathrm{pred}}^{(i)}-\theta_{\mathrm{tgt}}^{(i)})
\right]
\$

where:

* $N$ is the number of evaluation samples;
* $\theta_{\mathrm{pred}}^{(i)}$ is the predicted rotation angle for sample $i$;
* $\theta_{\mathrm{tgt}}^{(i)}$ is the target rotation angle for sample $i$;
* the expression is the same normalized cosine reward used for rotation.

  Higher `RotAcc` means better orientation alignment. Some papers may instead use a thresholded angular accuracy, but the formula above is consistent with the rotation scoring used in `BoxCtrl`.

## 5.3. Baselines

The paper compares against several representative models from three paradigms.

### 5.3.1. Instruction-Based Editing Baselines

* `FLUX.1-Kontext-dev`: the base model used by `BoxCtrl`.
* `Qwen-Image-Edit`: strong instruction-based editing model.

  These represent text-conditioned editing.

### 5.3.2. Visual Prompting-Based Editing Baselines

* `Magic Fixup`: uses video-derived priors and diffusion refinement for editing.
* `FreeFine`: training-free geometric image editing on diffusion models.

  These represent 2D or coarse visual prompting approaches.

### 5.3.3. 3D-Aware Generation Baselines

* `LooseControl`: generalized depth conditioning for control.
* `Build-A-Scene`: interactive 3D layout control for diffusion-based generation.

  These represent 3D-aware but more layout- or depth-conditioned methods.

These baselines are representative because they cover the main alternatives to `BoxCtrl`: text-only, 2D visual prompt, and 3D-aware generation.

## 5.4. Implementation Details

The paper provides the following setup:

* Base model: `FLUX.1-Kontext-dev`.
* Image resolution: $512 \times 512$.
* `SFT`:
  * 26K steps;
  * `LoRA` rank 128;
  * learning rate $1 \times 10^{-4}$.
* `RL`:
  * 60 epochs;
  * `LoRA` rank 32;
  * learning rate $3 \times 10^{-4}$.
* Inference:
  * source boxes are detected using `DetAnything3D`;
  * target boxes are synthesized using random translation, scaling, rotation, or combinations.
* Evaluation:
  * synthetic: 100 unseen samples;
  * real-world: approximately 100 samples per editing task from public datasets.

    The smaller `LoRA` rank in RL suggests that RL fine-tunes the already-capable `SFT` model with lower-capacity adaptation, likely to preserve the base model’s generative behavior.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis

The central quantitative comparison is shown in Table 2.

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="3">Translation</th>
<th colspan="3">Scaling</th>
<th colspan="3">Rotation</th>
<th colspan="4">Composite</th>
</tr>
<tr>
<th>IoU↑</th>
<th>CLIP-I ↑</th>
<th>DINO-I ↑</th>
<th>IoU↑</th>
<th>CLIP-I ↑</th>
<th>DINO-I ↑</th>
<th>Rot Acc ↑</th>
<th>CLIP-I ↑</th>
<th>DINO-I ↑</th>
<th>IoU↑</th>
<th>Rot Acc ↑</th>
<th>CLIP-I↑</th>
<th>DINO-I ↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>FLUX-Kontext</td>
<td>0.413</td>
<td>0.977</td>
<td>0.975</td>
<td>0.513</td>
<td>0.978</td>
<td>0.974</td>
<td>0.515</td>
<td>0.980</td>
<td>0.974</td>
<td>0.456</td>
<td>0.554</td>
<td>0.968</td>
<td>0.967</td>
</tr>
<tr>
<td>Qwen-Image-Edit</td>
<td>0.339</td>
<td>0.948</td>
<td>0.948</td>
<td>0.492</td>
<td>0.937</td>
<td>0.897</td>
<td>0.695</td>
<td>0.910</td>
<td>0.857</td>
<td>0.352</td>
<td>0.634</td>
<td>0.931</td>
<td>0.927</td>
</tr>
<tr>
<td>Magic Fixup</td>
<td>0.882</td>
<td>0.940</td>
<td>0.936</td>
<td>0.810</td>
<td>0.935</td>
<td>0.909</td>
<td>0.511</td>
<td>0.844</td>
<td>0.650</td>
<td>0.509</td>
<td>0.626</td>
<td>0.822</td>
<td>0.616</td>
</tr>
<tr>
<td>FreeFine</td>
<td>0.912</td>
<td>0.944</td>
<td>0.944</td>
<td>0.820</td>
<td>0.938</td>
<td>0.907</td>
<td>0.585</td>
<td>0.830</td>
<td>0.591</td>
<td>0.458</td>
<td>0.572</td>
<td>0.812</td>
<td>0.571</td>
</tr>
<tr>
<td>LooseControl</td>
<td>0.407</td>
<td>0.945</td>
<td>0.931</td>
<td>0.486</td>
<td>0.951</td>
<td>0.935</td>
<td>0.505</td>
<td>0.956</td>
<td>0.942</td>
<td>0.444</td>
<td>0.549</td>
<td>0.945</td>
<td>0.928</td>
</tr>
<tr>
<td>Build-A-Scene</td>
<td>0.821</td>
<td>0.867</td>
<td>0.822</td>
<td>0.774</td>
<td>0.846</td>
<td>0.727</td>
<td>0.614</td>
<td>0.755</td>
<td>0.471</td>
<td>0.534</td>
<td>0.641</td>
<td>0.731</td>
<td>0.448</td>
</tr>
<tr>
<td>Ours</td>
<td>0.889</td>
<td>0.957</td>
<td>0.970</td>
<td>0.816</td>
<td>0.957</td>
<td>0.951</td>
<td>0.899</td>
<td>0.901</td>
<td>0.815</td>
<td>0.682</td>
<td>0.841</td>
<td>0.894</td>
<td>0.814</td>
</tr>
</tbody>
</table>

The main observations are:

### 6.1.1. Translation

For translation:

* `FreeFine` has the highest `IoU`: 0.912.
* `Ours` is second: 0.889.
* `Magic Fixup` is third: 0.882.

  `BoxCtrl` is not the absolute best translation score in this table, but it is competitive. More importantly, it also maintains strong `CLIP-I` and `DINO-I`, and it excels in harder tasks.

The high identity scores of `FLUX-Kontext` are misleading for editing quality: `FLUX-Kontext` appears to preserve the input image too strongly, often ignoring the requested movement. Its low `IoU` values indicate weak spatial control.

### 6.1.2. Scaling

For scaling:

* `FreeFine` has the highest `IoU`: 0.820.
* `Ours` is second: 0.816.
* `Magic Fixup` is close: 0.810.

  `BoxCtrl` again shows competitive scaling, while maintaining strong identity. The method is not primarily winning scaling, but scaling is a comparatively simpler task and many methods can perform it.

### 6.1.3. Rotation

For rotation:

* `Ours` clearly leads with `RotAcc` 0.899.
* `Qwen-Image-Edit` is second with 0.695.
* `Build-A-Scene` is 0.614.

  This is the strongest quantitative evidence for the `RGB 3D bounding box` design. Rotation is difficult for 2D warping methods because it requires reasoning about occluded surfaces and perspective. `BoxCtrl` explicitly encodes orientation through colored faces, so it handles rotation much better.

Identity scores for `FLUX-Kontext` and `LooseControl` are higher, but their rotation accuracy is much lower. This highlights a classic trade-off: models can score high on similarity by failing to edit.

### 6.1.4. Composite Editing

Composite editing combines translation, scaling, and rotation. It is the most challenging task.

For `IoU`:

* `Ours`: 0.682, best.
* `Build-A-Scene`: 0.534, second.
* `Magic Fixup`: 0.509, third.

  For `RotAcc`:

* `Ours`: 0.841, best.
* `Build-A-Scene`: 0.641, second.
* `Qwen-Image-Edit`: 0.634, third.

  This is a key result: only `BoxCtrl` successfully controls position, scale, and orientation simultaneously at a high level. The composite task is where the method’s unified framework becomes most valuable.

## 6.2. Qualitative Evaluation

Figure 4 presents qualitative comparisons across translation, scaling, rotation, and composite editing.

The following figure (Figure 4 from the original paper) shows qualitative comparisons with state-of-the-art image editing methods:

![Fig. 4. Qualitative comparison with state-of-the-art image editing methods. We evaluate our approach against instruction-based baselines (FLUX-Kontext, Qwen-Image-Edit), visual prompting-based methods (FreeFine, Magic Fixup), and 3D-aware image generation methods (LooseControl, Build-A-Scene). The results span four categories: translation (Rows 1-2), scaling (Rows 3-4), rotation (Rows 5-6), and composite editing (Rows 7-8). Compared to baselines, our method demonstrates superior geometric precision and visual fidelity, particularly in complex scenarios. Source images are from the ObjectMover Benchmark \[Yu et al. 2025\].](images/7.jpg)
*该图像是图4，展示了与最先进的图像编辑方法的定性比较。结果涵盖平移（第1-2行）、缩放（第3-4行）、旋转（第5-6行）和复合编辑（第7-8行）四类任务。对比了FLUX-Kontext、Qwen-Image-Edit、FreeFine、Magic Fixup、LooseControl和Build-A-Scene等方法。我们的方法在几何精度和视觉保真度上表现优异，特别是在复杂场景中。源图像来自ObjectMover Benchmark。*

The qualitative observations match the quantitative analysis:

* For translation, `FLUX-Kontext`, `Qwen-Image-Edit`, and `LooseControl` show minimal movement.
* `Magic Fixup` may fail to harmonize edits.
* `FreeFine` can produce blurry regions because foreground and background may be processed separately.
* `Build-A-Scene` can introduce artifacts.
* `BoxCtrl` produces precise edits while preserving lighting and shadows.

  For scaling, several baselines under-scale or produce unrealistic backgrounds. `BoxCtrl` preserves natural object placement.

For rotation, baselines often under-rotate or distort objects. `BoxCtrl` produces more accurate rotations without unrealistic deformations.

For composite editing, the other methods struggle to satisfy multiple constraints. `BoxCtrl` is the only one shown to handle position, scale, and orientation simultaneously.

## 6.3. Ablation on Condition Type

The paper tests three conditioning settings:

1. text-only;
2. `RGB 3D bounding boxes` only;
3. `RGB 3D bounding boxes` + text.

   The following are the results from Table 3 of the original paper:

   | Setting | PSNR↑ | SSIM↑ | LPIPS↓ | IoU↑ | RotAcc↑ | CLIP-I↑ | DINO-I↑ |
   | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
   | text | 22.588 | 0.901 | 0.148 | 0.30 | 0.641 | 0.913 | 0.924 |
   | bbox | 26.379 | 0.921 | 0.087 | 0.88 | 0.861 | 0.941 | 0.956 |
   | bbox + text | 26.317 | 0.920 | 0.087 | 0.88 | 0.879 | 0.944 | 0.956 |

This table shows:

* `bbox` massively improves over text-only.
  * `IoU` rises from 0.30 to 0.88.
  * `RotAcc` rises from 0.641 to 0.861.
  * `PSNR` rises from 22.588 to 26.379.
* Adding text gives only small changes.
  * `PSNR` slightly decreases from 26.379 to 26.317.
  * `RotAcc` slightly improves from 0.861 to 0.879.
  * `CLIP-I` slightly improves from 0.941 to 0.944.

    The authors conclude that `RGB 3D bounding boxes` dominate the control signal. Text is useful but not essential for geometric precision.

Figure 5 provides qualitative fragments for condition ablation. One source-image fragment is:

![Fig. 5. Qualitative comparison under different conditions. Left to right: source image, source RGB 3D bbox, ground truth, and ground truth RGB 3D bbox. Results are shown for: (A) text prompting only, (B) RGB 3D bbox only, and (C) RGB 3D bbox + text.](images/15.jpg)
*该图像是论文Fig. 5中的源图像（source image），展示了一个带有纹理的白色马克杯放置在木质桌面上，背景模糊。这是BoxCtrl框架在几何图像编辑任务中用于对比不同提示条件（如文本、RGB 3D边界框）的输入示例。*

The full figure is intended to compare text-only, box-only, and box-plus-text results. The quantitative table is the clearest evidence: boxes are the dominant control.

## 6.4. Ablation on Visual Prompting

This ablation compares:

1. dual gray bounding boxes;
2. single `RGB` bounding box;
3. dual `RGB` bounding boxes.

   The following are the results from Table 4 of the original paper:

   | Setting | PSNR↑ | SSIM↑ | LPIPS↓ | IoU↑ | RotAcc↑ | CLIP-I↑ | DINO-I↑ |
   | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
   | dual gray bboxes | 25.139 | 0.914 | 0.103 | 0.80 | 0.624 | 0.928 | 0.947 |
   | single RGB bbox | 25.859 | 0.917 | 0.097 | 0.84 | 0.752 | 0.935 | 0.952 |
   | dual RGB bboxes | 26.317 | 0.920 | 0.087 | 0.88 | 0.879 | 0.944 | 0.956 |

This is one of the most important ablations because it tests the paper’s core representation.

The trend is clear:

* dual gray boxes are weakest;
* single `RGB` box improves performance;
* dual `RGB` boxes are best.

  The `RotAcc` improvement is dramatic:

* dual gray: 0.624;
* single `RGB`: 0.752;
* dual `RGB`: 0.879.

  This supports the claim that:

1. color disambiguates orientation;
2. providing both source and target boxes helps the model learn relative transformations.

   A diagram fragment from Figure 6 illustrating `RGB` bounding box prompts is:

   ![该图像是示意图，展示了BoxCtrl框架中用于3D感知视觉提示的RGB 3D边界框。上半部分显示了一个带有不同颜色面（红、绿、蓝）的立方体投影到2D图像背景上，下半部分则是该立方体局部面的放大视图，用于编码位置、大小和方向等几何信息。](images/19.jpg)
   *该图像是示意图，展示了BoxCtrl框架中用于3D感知视觉提示的RGB 3D边界框。上半部分显示了一个带有不同颜色面（红、绿、蓝）的立方体投影到2D图像背景上，下半部分则是该立方体局部面的放大视图，用于编码位置、大小和方向等几何信息。*

Another qualitative fragment from the visual prompting comparison is:

![Fig. 6. Qualitative comparison under different visual prompting conditions. Cols (a-c): dual gray, single RGB, and dual RGB bboxes. Top rows: conditions with source (Src). Bottom: results with ground truth (GT).](images/21.jpg)
*该图像是论文Fig. 6的局部截图，展示了不同视觉提示条件下的定性比较结果。图中为一个背对镜头的毛绒玩具熊，背景为模糊的植物和地面，用于展示3D感知视觉提示框架BoxCtrl的图像编辑效果。*

The combined evidence shows that the representation itself is not incidental; it is central to the method’s success.

## 6.5. Ablation on RL

The paper compares `SFT` only versus $SFT + RL$ on synthetic and real datasets.

The following are the results from Table 5 of the original paper:

<table>
<thead>
<tr>
<th colspan="8">Synthetic Dataset</th>
</tr>
<tr>
<th>Setting</th>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
<th>IoU↑</th>
<th>RotAcc↑</th>
<th>CLIP-I↑</th>
<th>DINO-I↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>SFT</td>
<td>26.317</td>
<td>0.920</td>
<td>0.087</td>
<td>0.88</td>
<td>0.879</td>
<td>0.944</td>
<td>0.956</td>
</tr>
<tr>
<td>SFT+RL</td>
<td>25.881</td>
<td>0.918</td>
<td>0.099</td>
<td>0.87</td>
<td>0.850</td>
<td>0.942</td>
<td>0.952</td>
</tr>
<tr>
<th colspan="8">Real Dataset</th>
</tr>
<tr>
<th>Setting</th>
<th colspan="2">IoU↑</th>
<th colspan="2">RotAcc↑</th>
<th colspan="2">CLIP-I↑</th>
<th>DINO-I↑</th>
</tr>
<tr>
<td>SFT</td>
<td colspan="2">0.618</td>
<td colspan="2">0.752</td>
<td colspan="2">0.924</td>
<td>0.866</td>
</tr>
<tr>
<td>SFT+RL</td>
<td colspan="2">0.682</td>
<td colspan="2">0.841</td>
<td colspan="2">0.894</td>
<td>0.814</td>
</tr>
</tbody>
</table>

This table reveals an important nuance:

### 6.5.1. Synthetic Data

On synthetic data, `SFT` alone is slightly better than $SFT + RL$:

* `PSNR`: 26.317 vs 25.881;
* `SSIM`: 0.920 vs 0.918;
* `LPIPS`: 0.087 vs 0.099;
* `IoU`: 0.88 vs 0.87;
* `RotAcc`: 0.879 vs 0.850.

  This suggests that `RL` does not primarily improve performance on the same synthetic distribution. The synthetic task is already well learned by supervised training.

### 6.5.2. Real Data

On real data, `RL` significantly improves geometry:

* `IoU`: 0.618 to 0.682;
* `RotAcc`: 0.752 to 0.841.

  But it reduces some fidelity metrics:

* `CLIP-I`: 0.924 to 0.894;
* `DINO-I`: 0.866 to 0.814.

  This is the expected trade-off: `RL` pushes the model harder to satisfy geometric rewards, sometimes at the cost of exact source similarity. The paper’s claim that `RL` bridges the sim-to-real gap is supported by the real-data geometric improvement.

Figure 7 provides a qualitative SFT versus SFT+RL comparison on synthetic data.

The following figure fragment from Figure 7 shows the qualitative comparison:

![Fig. 7. Qualitative comparison of SFT and SFT+RL on synthetic data. Left to right: source image, ground truth, SFT, and SFT+RL.](images/25.jpg)
*该图像是论文Fig. 7的插图，展示了在合成数据上SFT和SFT+RL方法的定性比较。图中从左至右依次为源图像、真实值（Ground Truth）、SFT结果以及SFT+RL结果，主要呈现了一只靴子在城市广场背景下的3D几何编辑效果。*

On synthetic data, the visual difference may be small because the SFT model already fits the synthetic domain. The main benefit appears on real images, as Table 5 indicates.

## 6.6. Ablation on Reward Function Components

The paper tests:

1. SFT-only;
2. without rotation reward;
3. without translation/scaling reward;
4. without image similarity reward;
5. full joint reward.

   The following are the results from Table 6 of the original paper:

   | Setting | IoU ↑ | Rot Acc ↑ | CLIP-I ↑ | DINO-I ↑ |
   | :--- | :--- | :--- | :--- | :--- |
   | SFT | 0.618 | 0.752 | 0.924 | 0.866 |
   | w/o $r_{\text{rot}}$ | 0.803 | 0.605 | 0.924 | 0.882 |
   | w/o $r_{\text{trans\_scale}}$ | 0.609 | 0.881 | 0.884 | 0.778 |
   | w/o $r_{\text{sim}}$ | 0.696 | 0.917 | 0.879 | 0.752 |
   | Ours | 0.682 | 0.841 | 0.894 | 0.814 |

This ablation is revealing because the components compete with one another.

### 6.6.1. Without Rotation Reward

Removing $r_{\text{rot}}$:

* `IoU` becomes very high: 0.803;
* `RotAcc` drops to 0.605.

  This means the model learns to place and scale objects well but does not prioritize orientation. It may produce high 2D box overlap without correct 3D rotation.

### 6.6.2. Without Translation/Scaling Reward

Removing $r_{\text{trans\_scale}}$:

* `RotAcc` becomes high: 0.881;
* `IoU` drops to 0.609.

  The model focuses on orientation but loses spatial placement.

### 6.6.3. Without Image Similarity Reward

Removing $r_{\text{sim}}$:

* `IoU`: 0.696;
* `RotAcc`: 0.917;
* `CLIP-I`: 0.879;
* `DINO-I`: 0.752.

  Geometry improves further, but visual fidelity degrades, especially `DINO-I`. This shows that the similarity reward is essential for preserving realism.

### 6.6.4. Full Joint Reward

The full model is not the best on every individual metric:

* `IoU` 0.682 is lower than w/o rotation;
* `RotAcc` 0.841 is lower than w/o trans-scale or w/o similarity.

  But it is more balanced:

* geometry is strong;
* fidelity is acceptable.

  Figure 8 gives qualitative comparisons of reward settings. A representative fragment is:

  ![该图像是一张人物照片，展示了一位扎着马尾辫、戴着墨镜的女性的侧面特写，她身穿深色短袖上衣，背景略显模糊。](images/37.jpg)
  *该图像是一张人物照片，展示了一位扎着马尾辫、戴着墨镜的女性的侧面特写，她身穿深色短袖上衣，背景略显模糊。*

The reward ablation supports the design choice of a **joint** reward, but it also exposes the inherent trade-off between geometric precision and visual identity.

## 6.7. Challenging Scenes

The paper evaluates robustness in challenging settings:

* large geometric transformations;
* reflective surfaces;
* complex illumination;
* crowded scene structures;
* occlusion;
* unseen pitch and roll;
* multi-object editing.

  A qualitative example involving complex illumination is:

  ![该图像是一张展示图像编辑效果的示意图，上方标有“Edit”字样。图中描绘了一个室内场景，阳光透过窗户在墙壁和地板上投下清晰的光影，一把小椅子位于光影交界处，墙上挂着一幅风景画。这展示了BoxCtrl框架在几何编辑任务中的应用结果。](images/43.jpg)
  *该图像是一张展示图像编辑效果的示意图，上方标有“Edit”字样。图中描绘了一个室内场景，阳光透过窗户在墙壁和地板上投下清晰的光影，一把小椅子位于光影交界处，墙上挂着一幅风景画。这展示了BoxCtrl框架在几何编辑任务中的应用结果。*

An occlusion-related example is:

![该图像是论文中的示例插图，展示了一个倾斜放置的透明玻璃罐，背景为柔和的粉红色。图片上方标有“Edit”字样，体现了BoxCtrl框架在几何图像编辑任务（如旋转）中的应用效果，展示了模型对物体姿态的精准控制能力。](images/51.jpg)
*该图像是论文中的示例插图，展示了一个倾斜放置的透明玻璃罐，背景为柔和的粉红色。图片上方标有“Edit”字样，体现了BoxCtrl框架在几何图像编辑任务（如旋转）中的应用效果，展示了模型对物体姿态的精准控制能力。*

A pitch/roll example is:

![该图像是一张实景照片，展示了一瓶绿色的“NAKED JUICE”果汁瓶放置在街道背景前。背景是模糊的城市街景，有行人和骑自行车的人，阳光洒在瓶身上，突出了产品的轮廓和颜色。](images/53.jpg)
*该图像是一张实景照片，展示了一瓶绿色的“NAKED JUICE”果汁瓶放置在街道背景前。背景是模糊的城市街景，有行人和骑自行车的人，阳光洒在瓶身上，突出了产品的轮廓和颜色。*

The authors claim that `BoxCtrl`:

* preserves visual coherence under large transformations;
* handles reflective surfaces and complex lighting;
* edits specified objects in crowded scenes;
* manages occlusion by synthesizing hidden regions plausibly;
* generalizes zero-shot to unseen pitch and roll;
* supports multi-object editing iteratively.

  These qualitative results strengthen the case for practical utility. However, the paper does not provide detailed quantitative scores for each challenging category in the main text, so this section is more observational than statistical.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

`BoxCtrl` presents a compelling framework for precise geometric image editing. Its central contribution is the `RGB 3D bounding box` visual prompt, which compactly encodes position, scale, and orientation in a form compatible with pretrained diffusion transformers.

The paper’s methodology is coherent:

* source and target boxes define a geometric transformation;
* colored box faces disambiguate orientation;
* `SFT` on synthetic data teaches basic editability;
* `RL` on real data improves generalization;
* a joint reward balances geometric accuracy with visual fidelity.

  The experimental results show that `BoxCtrl` is especially strong for rotation and composite edits, which are difficult for 2D and text-only methods. Ablations confirm that the `RGB` box design and the dual source-target prompting are critical.

Overall, the paper demonstrates that abstract but geometry-aware visual prompts can be more effective than either ambiguous text or fragile 2D warping for single-image 3D editing.

## 7.2. Limitations & Future Work

The authors do not present a separate limitations section in the main text, but several limitations are visible from the method and experiments.

### 7.2.1. Reward Proxy Mismatch

The translation and scaling reward uses 2D `IoU`, while the task is 3D. A model can receive a high reward for matching 2D boxes even if depth, perspective, or contact with the ground is wrong. This is a proxy mismatch.

A future direction is to use richer geometric rewards:

* depth consistency;
* point clouds;
* 3D pose estimators;
* object-level segmentation;
* differentiable rendering;
* contact and shadow constraints.

### 7.2.2. Circular Reward/Evaluation

The method uses `GroundingDINO`, `OrientAnything`, and `CLIP` for both training rewards and evaluation. This is practical but can introduce bias: the model may be optimized to please the same evaluators. Independent human evaluation helps, but more neutral geometric evaluation would be stronger.

### 7.2.3. Synthetic Domain Bias

The `SFT` dataset is generated with `Kubric` and contains a limited set of objects, backgrounds, lighting, and transformations. Even with `RL`, the model may inherit biases from synthetic training, such as simplified object categories or unrealistic material interactions.

### 7.2.4. Orientation Generalization

The synthetic dataset emphasizes y-axis rotation, while the paper reports zero-shot generalization to pitch and roll. This is promising but should be interpreted cautiously. The model may handle some out-of-plane rotations due to pretrained `DiT` priors and RGB box geometry, but complex pitch/roll combinations may still fail under strong occlusion or non-manifold objects.

### 7.2.5. Fidelity-Geometry Trade-off

Table 5 and Table 6 show that improving geometric accuracy can reduce `CLIP-I` and `DINO-I`. This trade-off is fundamental: if the model changes the object more, it cannot remain pixel-identical to the source. The paper’s weights balance the two, but optimal balance may depend on application.

### 7.2.6. User Workflow

The paper requires source and target boxes. At inference, source boxes are detected with `DetAnything3D`, and target boxes may be synthesized. For real users, constructing accurate target 3D boxes is not trivial. A more interactive UI for 3D box manipulation would be valuable.

### 7.2.7. Multi-Object Editing

The paper mentions multi-object editing via iterative rounds. Iterative editing can accumulate errors: each pass may alter lighting, occlusion, or background consistency. A joint multi-object conditioning mechanism could be more stable.

## 7.3. Personal Insights & Critique

This paper is valuable because it identifies a practical middle ground between text prompts and full 3D reconstruction. `RGB 3D bounding boxes` are simple to render, annotate, and manipulate, yet more expressive than gray 3D boxes. The success suggests that diffusion transformers are highly sensitive to in-context visual examples when those examples are structured and color-correspondent.

The `SFT-RL` pipeline is also insightful. It acknowledges a real problem in controllable generation: paired high-quality geometric editing data are scarce, but rewards can be constructed from detectors and similarity models. RL is especially useful when the goal is not just photorealism but adherence to measurable spatial constraints.

However, I think the strongest caveat is the evaluation design. Geometric editing needs precise 3D validation. 2D `IoU` and learned similarity metrics are useful, but they are not fully sufficient to confirm true 3D consistency. For example:

* an object can be translated toward the camera and its 2D box may still overlap the target;
* a rotated object may have a plausible silhouette but inconsistent hidden faces;
* a model may preserve `CLIP` similarity while changing object texture or identity subtly;
* shadow direction and contact geometry may be wrong even if the box is right.

  Future work could incorporate:

* 3D-aware reward models using point-cloud alignment;
* video-based consistency checks;
* multi-view editing;
* differentiable rendering;
* human preference data for geometric plausibility;
* public benchmarks with real 3D ground truth from LiDAR or calibrated scenes.

  Another interesting possibility is transferring the `RGB 3D bounding box` idea to other domains. For example:

* video editing could use temporally consistent RGB box trajectories;
* robotic manipulation could use visual prompts for object pose control;
* 3D scene generation could use colored boxes as layout priors;
* augmented reality could use projected RGB boxes for interactive editing.

  The paper’s main lesson is not only that `BoxCtrl` works, but that **representation design matters**. A slightly richer visual prompt—three colored faces instead of a gray box—changes the controllability ceiling. This is an important insight for controllable generative modeling: better conditioning can sometimes matter more than larger parameter counts.