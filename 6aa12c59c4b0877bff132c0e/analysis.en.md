# 1. Bibliographic Information

## 1.1. Title

The paper is titled **DragAPart: Learning a Part-Level Motion Prior for Articulated Objects**. The central topic is an interactive image generation model that receives an image and user-specified `drag` operations, then generates a new image in which object parts move in physically plausible ways. Instead of moving the entire object as a rigid or global unit, `DragAPart` targets fine-grained `part-level motion`, such as opening a drawer, swinging a cabinet door, pulling a microwave handle, or articulating a laptop screen.

## 1.2. Authors

The authors are:

* Ruining Li
* Chuanxia Zheng
* Christian Rupprecht
* Andrea Vedaldi

  The authors are affiliated with the **Visual Geometry Group** at the University of Oxford. This group is well known in computer vision and machine learning, especially for work on generative models, 3D vision, image/video understanding, self-supervised learning, and geometry-aware learning. The paper’s topic sits at the intersection of `image generation`, `articulated object modeling`, `interactive editing`, and `motion priors`, which are all consistent with the group’s broader research interests.

## 1.3. Journal/Conference

The paper is associated with the arXiv preprint:

* arXiv: https://arxiv.org/abs/2403.15382
* PDF: https://arxiv.org/pdf/2403.15382v2

  The provided metadata says the paper was published or made available on **2024-03-22**. Based on the information given, the safest classification is that this is an **arXiv preprint** rather than a confirmed journal or conference paper in the supplied metadata. The content style, structure, and references are consistent with a computer-vision workshop/conference paper, but the official venue is not explicitly stated in the provided text.

## 1.4. Publication Year

The paper appeared publicly in **2024**. The version reference in the PDF URL is **v2**, indicating that at least one revision is available.

## 1.5. Abstract

The abstract introduces `DragAPart`, a model that takes an image and a set of `drags` as input and generates a new image of the same object reflecting the effect of those `drags`. Unlike prior work that mainly shifts entire objects, `DragAPart` predicts `part-level interactions`, such as opening or closing drawers.

The authors use this task as a proxy for learning a broad motion model that is not tied to a particular `kinematic structure` or object category. They start from a pretrained image generator and fine-tune it on a new synthetic dataset called `Drag-a-Move`. The method also introduces a new encoding for `drags` and uses dataset randomization to improve generalization. The resulting model generalizes to real images and unseen categories and shows stronger `part-level motion` understanding than prior `motion-controlled generators`.

## 1.6. Original Source Link

The original source is the arXiv page:

https://arxiv.org/abs/2403.15382

The PDF is available at:

https://arxiv.org/pdf/2403.15382v2

The publication status is best described as an arXiv preprint based on the provided information.

---

# 2. Executive Summary

## 2.1. Background & Motivation

### 2.1.1. Core Problem

The paper addresses a specific interactive image generation problem:

> Given one image of an object and one or more `drag` operations, generate a new image of the same object where the dragged parts move in a plausible way.

A `drag` is a sparse motion instruction. For example, the user might click the handle of a drawer and move it outward. A good model should generate an image where that drawer opens, while the rest of the cabinet remains mostly fixed. If the user drags a microwave door handle, the door itself should swing open. If the user drags one drawer of a cabinet, other independent drawers should not necessarily move with it.

This is harder than simply translating an object in the image. The model must understand:

* what parts of the object exist,
* which parts are movable,
* how each part is articulated,
* which parts are physically coupled,
* and how to preserve object identity and appearance while changing state.

  The authors formalize this as learning a conditional distribution:

$$
x \sim \mathbb{P}(x|y, \mathcal{D})
$$

where:

* $y$ is the input image,
* $\mathcal{D}$ is a set of `drags`,
* $x$ is the generated image after the `drag` effects are applied.

### 2.1.2. Why This Problem Is Important

A general-purpose motion model is useful for many applications: image editing, robotics, 3D understanding, affordance detection, animation, and interactive design. However, most deformable-object models are specialized. For example:

* `SMPL` models only humans.
* `SMAL` models certain mammals.
* Skeleton-based models assume a shared `kinematic structure`.

  This makes them hard to generalize to cabinets, microwaves, staplers, buckets, laptops, rice cookers, cars, or arbitrary movable parts.

The authors propose that instead of requiring a universal template for all object shapes, we can learn motion from sparse interactions. A `drag` is a minimal interface: it says, “this physical point should move here,” and the model must infer the rest of the plausible motion. This is analogous to how a robot might reason about an object without knowing its exact 3D template.

### 2.1.3. Challenges in Prior Work

The paper identifies several difficulties:

1. **Foundation models understand appearance but not necessarily articulated motion.**  
   Models such as `Stable Diffusion` or `DALL·E` are trained on billions of images and can produce realistic objects. But the authors observe that they often respond to `drags` by moving the whole object, copying textures, or producing superficial edits, rather than learning part-level articulation.

2. **Training real paired data is difficult.**  
   To learn part motion, one ideally needs pairs of images showing the same object before and after a part moves. Collecting real data with identical camera position, lighting, background, and object state is expensive and error-prone.

3. **Sparse `drag` conditioning is ambiguous.**  
   A single `drag` may be satisfied by many motions. For example, dragging a drawer handle could mean opening the drawer or moving the whole cabinet. The model needs a prior that favors informative, part-level motion.

4. **Existing `drag` encodings are too diffuse.**  
   Prior methods encode sparse `drags` as blurred optical-flow images. This can confuse nearby `drags`, smear motion across unintended parts, and poorly represent the drag endpoint.

### 2.1.4. Paper’s Innovative Idea

The paper’s central idea is to build a `part-level motion prior` using:

* a synthetic dataset with ground-truth articulated motion,
* a pretrained image generator,
* a new multi-resolution `drag` encoding,
* and domain randomization to bridge the gap from synthetic images to real images.

  The authors treat `drag`-conditioned generation not merely as an editing tool, but as a way to learn and probe a generalist motion model.

## 2.2. Main Contributions / Findings

The paper makes several contributions:

1. **`DragAPart`: a part-level drag-conditioned image generator.**  
   It fine-tunes a `Latent Diffusion Model` to accept an image $y$ and sparse `drags` $\mathcal{D}$ and generate a new image $x$ showing part motion.

2. **`Drag-a-Move`: a new synthetic dataset.**  
   The dataset is built from `GAPartNet` 3D assets with part-level articulation annotations. It contains rendered object pairs and sparse `drag` annotations generated from 3D trajectories.

3. **A new `drag` encoding method.**  
   Instead of representing all `drags` in one blurred sparse flow image, the method uses separate channels for each `drag`, separate encodings for the `drag` source and target, and multi-resolution injection into the diffusion network.

4. **Domain randomization for generalization.**  
   Training with random per-part monochromatic textures reduces the model’s tendency to copy pixel values blindly and helps it generalize to real images and unseen categories.

5. **Downstream applications.**  
   The model can be used for:
   * `moving part segmentation`, where the network’s internal features reveal which part would move under a `drag`;
   * `motion analysis`, where the model helps estimate the motion type and parameters of a 3D articulated object.

6. **Strong experimental evidence.**  
   The method outperforms baselines such as `iPoke`, `DragDiffusion`, `DragonDiffusion`, and `DragNUWA` on `PSNR`, `SSIM`, and `LPIPS` for articulated objects and humans. Ablations confirm that the `drag` encoding and domain randomization are important.

The following figure (Figure 1 from the original paper) summarizes the task:

![Fig. 1: Examples of our DragAPart. Each drag in DragAPart represents a part-level interaction, resulting in a physically plausible deformation of the object shape. DragAPart is trained on a new synthetic dataset, Drag-a-Move, for this task, and generalizes well to real data and even unseen categories. The trained model also can be used for segmenting movable parts and analyzing motion prompted by a drag.](images/1.jpg)
*该图像是Fig. 1，展示了DragAPart方法的训练数据、推理结果及应用。左侧为带有稀疏运动场的合成渲染训练数据；中间展示了模型在已知和未知类别（如水桶、订书机、电饭煲、笔记本电脑、汽车）上的推理效果，通过拖拽实现物理合理的形变；右侧展示了运动分析和移动部件分割等应用。*

---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### 3.1.1. Articulated Objects and Parts

An `articulated object` is an object composed of parts that can move relative to one another. Common examples include:

* cabinets,
* drawers,
* doors,
* microwaves,
* laptops,
* staplers,
* buckets,
* robots.

  The motion of such objects can be described using a `kinematic structure`:

* nodes correspond to rigid parts,
* edges correspond to joints,
* joints define allowed motion, such as `hinge` rotation or `slider` translation.

  For example, a drawer is often a `Slider Drawer`: it moves along a linear path. A cabinet door may be a `Hinge Door`: it rotates around a hinge. A microwave door may be a `Hinge Lid` or `Hinge Door` depending on design.

This paper does not require the model to know an explicit kinematic model at test time. Instead, it tries to learn those relationships implicitly from images and `drags`.

### 3.1.2. Drag as a Sparse Motion Instruction

A `drag` is defined in the paper as:

$d = (u, v)$

where:

* $u$ is the origin pixel location in the input image $y$,
* $v$ is the target or termination coordinate.

  In intuitive terms, the user clicks at $u$ and moves the pointer to $v$. The desired physical meaning is:

> The object point visible at $u$ should move toward the location corresponding to $v$.

The paper also notes that $v$ may lie outside the camera’s field of view. This is important because a part can rotate or slide so that the dragged point disappears from view, or because the user may not specify the final point precisely.

### 3.1.3. Diffusion Models and Latent Diffusion

A `diffusion model` is a generative model that learns to remove noise from a corrupted sample. In image generation, the model usually learns to predict noise added to an image latent code.

A `Latent Diffusion Model` performs diffusion not directly in full image pixel space, but in a compressed latent space learned by a `VAE`-style encoder. This is more computationally efficient.

The paper uses this structure:

1. Encode image $x$ into latent code $z$:
   $$
   z = E(x)
   $$

2. Add noise:
   $$
   z_t = \sqrt{1 - \sigma_t^2} z + \sigma_t \epsilon
   $$

3. Train a denoiser $\Phi$ to predict the noise $\epsilon$.

4. At inference, start from random noise and iteratively denoise to generate a new image.

   Here:

* $E$ is the image encoder,
* $z$ is the clean latent representation,
* $t$ is a diffusion timestep,
* $\sigma_t$ is the noise level at step $t$,
* $\epsilon$ is Gaussian noise,
* $\Phi$ is the neural network denoiser.

  `Stable Diffusion` is a well-known `Latent Diffusion Model` originally designed for text-to-image generation. The paper adapts such a model to image-plus-`drag` conditioning.

### 3.1.4. Self-Attention and Cross-Attention in Diffusion Networks

Modern diffusion models often use transformer blocks inside a `UNet`. A key operation is `attention`.

For a query matrix $Q$, key matrix $K$, and value matrix $V$, the standard scaled dot-product attention is:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

where:

* $Q$ represents the current spatial locations whose features we want to update,
* $K$ represents candidate locations to compare against,
* $V$ represents the information to aggregate from those locations,
* $d_k$ is the feature dimensionality of the keys.

  In self-attention, $Q$, $K$, and $V$ all come from the same input. In cross-attention, $Q$ comes from one input while $K$ and $V$ come from another. `DragAPart` uses cross-attention-like conditioning to make the generated image depend on the input reference image $y$.

### 3.1.5. Classifier-Free Guidance

`Classifier-free guidance` is a common technique in diffusion models. During training, the model is sometimes shown the conditioning signal and sometimes shown no condition. At inference, the model can amplify the effect of the condition by combining the conditional and unconditional predictions.

In this paper, the authors mention zeroing out the `drags` $\mathcal{D}$ for 10% of training samples. This enables `classifier-free guidance` at inference. It helps the model control how strongly the `drag` condition affects the generated image.

### 3.1.6. Domain Randomization

`Domain randomization` is a training strategy in which artificial variations are added to synthetic data to make a model less dependent on specific details of the training domain. For example, instead of always using the same texture on a drawer, one can render the drawer with random colors.

The intuition is that if the model cannot rely on copying a fixed color from the input image to the output image, it must learn more about where the object part belongs and how it should move.

## 3.2. Previous Works

### 3.2.1. Training-Free Drag-Based Editing

Several prior methods control image generation or editing with user `drags` without training a new generator from scratch.

#### `DragGAN`

`DragGAN` operates on `StyleGAN`. It searches the latent space of a pretrained generator so that a selected source point moves to a target point. It is strong for interactive editing of generated images, but it usually manipulates the entire image manifold rather than learning a general `part-level motion prior` for arbitrary real objects.

#### `DragDiffusion`

`DragDiffusion` transfers the drag-editing idea to `Stable Diffusion`. It can move points or edit content by updating latents, but the paper notes that methods based on latent feature copying often move handle points visually without producing the correct articulated part motion.

#### `DragonDiffusion`

`DragonDiffusion` also uses `Stable Diffusion` with guidance terms based on feature correspondences. It improves drag-style manipulation, but like many training-free methods, it tends to focus on appearance transfer or object relocation rather than learning fine part articulation.

#### `Motion Guidance`

`Motion Guidance` provides dense motion manipulation by combining diffusion models with differentiable motion estimators. The paper includes it as a baseline but notes that even with dense motion fields, it may fail to preserve object identity and often behaves as global motion guidance rather than part-level motion modeling.

### 3.2.2. Learned Drag and Motion-Conditioned Generators

Some methods train models specifically to respond to motion or `drag` conditioning.

#### `iPoke`

`iPoke` trains a variational autoencoder to synthesize videos where an object responds to poking or dragging. It is relevant because it learns motion from images, but the paper argues that its results can alter identity or produce less faithful part-level motion compared with `DragAPart`.

#### `MCDiff` and `YODA`

The paper mentions `MCDiff` and `YODA` as diffusion or flow-matching models trained for motion-conditioned video synthesis. These are important precedents for learned motion control, though the paper’s main baselines include `iPoke`, `DragDiffusion`, `DragonDiffusion`, `DragNUWA`, and `Motion Guidance`.

#### `DragNUWA`

`DragNUWA` is a large-scale video generator that accepts text, image, and trajectory conditioning. It is impressive for moving objects as whole entities, but the paper finds it weaker for part-level motion. For example, it may rescale or reposition objects instead of opening a drawer or swinging a door.

#### `MotionCtrl`

`MotionCtrl` is another motion controller for video generation. The paper references it in the context of encoding `drags` as sparse optical flow, which motivates the new `drag` encoding proposed by `DragAPart`.

### 3.2.3. Part-Level 3D Data and Articulated Object Understanding

The dataset construction relies on `GAPartNet`, which provides part-level and kinematic annotations for 3D objects. This is important because the authors need ground-truth part motions to create realistic `drag` annotations.

Other related works include:

* `SAPIEN`, a simulator used for rendering articulated objects,
* `CO3D` and `ABO`, real-world object datasets used for qualitative evaluation,
* `Human3.6M`, a human motion dataset used to evaluate whether the method can transfer to human body motion,
* `CLIP`, `DINO`, and `Stable Diffusion` features, used as baselines for feature-based segmentation.

## 3.3. Technological Evolution

The technology timeline can be understood in four stages:

1. **Text-to-image foundation models.**  
   Models such as `DALL·E`, `Stable Diffusion`, and related diffusion models learned to generate images from text. They have strong visual priors but limited precise spatial or physical control.

2. **Controllable image generation.**  
   Methods such as `ControlNet` and image-conditioned diffusion models injected extra spatial controls: edges, depth, segmentation, pose, or reference images. This made diffusion models more interactive but still not necessarily physically grounded.

3. **Drag-based editing and motion control.**  
   `DragGAN`, `DragDiffusion`, `DragonDiffusion`, `Motion Guidance`, `DragNUWA`, and `MotionCtrl` allowed users to move points or trajectories. Many of these methods excelled at object relocation or appearance warping, but not at learning fine articulation.

4. **Part-level motion priors from synthetic interaction data.**  
   `DragAPart` moves toward a learned prior for articulated motion by combining:
   * ground-truth part kinematics,
   * synthetic rendering,
   * sparse `drag` conditioning,
   * architecture-agnostic `drag` encoding,
   * and domain randomization.

     This paper therefore sits at a boundary between interactive image editing and generalist motion modeling.

## 3.4. Differentiation Analysis

Compared with prior drag-conditioned generators, `DragAPart` differs in several important ways.

First, it focuses on `part-level motion`, not object repositioning. A `drag` should make a part move, not simply copy a pixel patch to a new location.

Second, it introduces a new `drag` encoding. Prior methods represent all `drags` in one sparse optical-flow image and often blur it. This can mix nearby `drags` and diffuse motion beyond the intended part. `DragAPart` uses separate channels for each `drag`, separately encodes source and target endpoints, and injects the result at multiple resolutions.

Third, it uses a synthetic dataset with articulated ground truth. The dataset is smaller than large 3D object datasets used for novel view synthesis, but it is carefully designed to provide meaningful part-level `drag` labels.

Fourth, it uses domain randomization to help a synthetic-trained model generalize to real images. This is crucial because the training objects have synthetic textures and white backgrounds, while test images may be real photographs.

Fifth, it treats the learned generator as a `motion prior`, not just an editing tool. This enables downstream applications such as segmenting movable parts and estimating articulated motion.

---

# 4. Methodology

## 4.1. Principles

The method is based on a simple but powerful principle:

> A `drag` specifies how one visible physical point should move; a good motion model should infer the plausible motion of the rest of the object.

The authors do not explicitly fit a 3D template, camera model, or kinematic tree at inference time. Instead, they train a conditional generative model that implicitly learns object parts and their transitions.

The model is trained on synthetic triplets:

$(x, y, \mathcal{D})$

where:

* $y$ is the before image,
* $\mathcal{D}$ are the `drags`,
* $x$ is the after image.

  The model learns:

$\mathbb{P}(x|y, \mathcal{D})$

Because a single `drag` may be compatible with multiple plausible motions, the paper argues that a stochastic generator is appropriate. A deterministic method might choose a trivial solution, such as translating the whole object, whereas a learned distribution can favor nuanced part motions observed in the synthetic data.

The following figure (Figure 2 from the original paper) shows the overall pipeline:

![Fig. 2: The Overall Pipeline of DragAPart. (a) Our model takes as input a single RGB image y and one or more drags D, and generates a second image x that reflects the effect of the drags (Sec. 3.1). (b) We propose a novel flow encoder (Sec. 3.2), which enables us to inject the motion control into the latent diffusion model at different resolutions more efficiently (The resolutions 4 and 2 are for illustrative purposes. Our model generates $256 \\times 256$ images, and the first two latent blocks have resolutions 32 and 16.). (c) At inference time, our model generalizes to real data, synthesizing physically-plausible part-level dynamics.](images/2.jpg)
*该图像是DragAPart方法的总体流程图（图2）。图(a)展示了输入RGB图像和拖拽操作，并标注了分辨率计算公式如$s_1 = H/4$。图(b)详细说明了新颖的流编码器，展示了在不同分辨率下将运动控制注入潜在扩散模型的过程，包括源点和目标点的坐标映射。图(c)展示了推理阶段，通过空间注意力和结合CLIP的交叉注意力机制，生成具有物理合理性的局部动态图像。*

The figure has three important parts:

* the input image and sparse `drags`,
* the proposed multi-resolution `drag` encoder,
* inference on real images producing physically plausible part-level dynamics.

## 4.2. Core Methodology In-depth

### 4.2.1. Formal Problem Definition

The paper defines images as tensors:

$$
x, y \in \mathbb{R}^{3 \times \Omega}
$$

where:

* $\Omega = \{1, \ldots, H\} \times \{1, \ldots, W\}$ is the spatial image grid,
* $H$ is height,
* $W$ is width.

  A single `drag` is:

$$
d = (u, v) \in \Omega \times \mathbb{Z}^2
$$

where:

* $u$ is the origin point inside the input image,
* $v$ is the target point.

  The model receives an image $y$ and a set of `drags`:

$$
\mathcal{D} \subset \Omega \times \mathbb{Z}^2
$$

and must sample:

$$
x \sim \mathbb{P}(x|y, \mathcal{D})
$$

The paper explains the intended physical semantics:

* Let $M$ be the unknown 3D surface of the object in image $y$.
* A `drag` origin $u$ corresponds to some physical point $p \in M$.
* The model should generate a new image where $p$ moves to a new physical location $q$.
* The projection of $q$ should be close to the `drag` target $v$.
* The rest of the object should move according to plausible physical rules.

  This formulation makes clear why the problem is difficult: the model must infer 3D geometry, part relationships, and articulation from a single 2D image and sparse motion cues.

### 4.2.2. Latent Diffusion Backbone and Training Objective

The model is built around a `Latent Diffusion Model`. It contains:

* an encoder $E$,
* a decoder $D$,
* a denoiser $\Phi$.

  For training, the target image $x$ is encoded:

$$
z = E(x)
$$

The latent $z$ has reduced resolution compared with the original image. The paper notes that $z \in \mathbb{R}^{4 \times h \times w}$, where `(h,w)` is smaller than `(H,W)`. This is typical of `Stable Diffusion`, which uses a compressed latent representation.

A noise level $\sigma_t$ is selected according to a noise schedule:

$\sigma_0, \ldots, \sigma_T$

where the noise increases monotonically from 0 to 1.

The noisy latent is:

$$
z_t = \sqrt{1 - \sigma_t^2} z + \sigma_t \epsilon
$$

where:

* $z$ is the clean latent image,
* $z_t$ is the noised latent at step $t$,
* $\sigma_t$ controls how much noise is present,
* $\epsilon$ is Gaussian noise.

  The denoiser $\Phi$ receives the noisy latent $z_t$, timestep $t$, reference image $y$, and `drag` set $\mathcal{D}$. It is trained to predict the noise:

$$
\min_{\varPhi} \mathbb{E}_{(x, y, \mathcal{D}), t, \epsilon \sim \mathcal{N}(0, 1)} \left[ \| \epsilon - \varPhi(z_t, t, y, \mathcal{D}) \|_2^2 \right]
$$

This is the central training objective. It says:

> Given a noisy latent derived from the target image $x$, the network $\Phi$ should predict the noise $\epsilon$ that was added.

The expectation is over:

* dataset samples $(x, y, \mathcal{D})$,
* diffusion timesteps $t$,
* Gaussian noise $\epsilon$.

  The $\ell_2$ norm squared penalizes the difference between the true noise and the predicted noise.

At inference time, the model starts from noise and repeatedly applies the denoiser, conditioned on $y$ and $\mathcal{D}$, to generate the desired image $x$.

### 4.2.3. Injecting the Reference Image Condition

The base diffusion model must accept the reference image $y$ as a condition. The paper follows approaches similar to `Masactrl` and related image-conditioned diffusion methods.

In a standard `UNet` diffusion model, each transformer block contains self-attention. At block $l$, the model has spatial queries, keys, and values:

$$
Q_l, K_l, V_l \in \mathbb{R}^{C_l \times h_l \times w_l}
$$

where:

* $C_l$ is the channel dimension,
* $h_l$ and $w_l$ are the spatial resolution of block $l$.

  To condition on $y$, the clean reference image $y$ is passed through the same denoising network without adding noise to it. Then the keys and values from $y$ replace the keys and values of the generated image:

* original self-attention:
  $$
  \mathrm{Attention}(Q_x, K_x, V_x)
  $$
* conditioned attention:
  $$
  \mathrm{Attention}(Q_x, K_y, V_y)
  $$

where:

* $Q_x$ comes from the noisy latent being generated,
* $K_y$ and $V_y$ come from the clean reference image $y$.

  This turns self-attention into cross-attention between the noisy generated image and the clean source image. Intuitively, the model can look at the reference image to preserve object identity, color, shape, and background structure.

The paper also uses a global image condition derived from `CLIP`. A pretrained `CLIP ViT/L-14` model extracts `[CLS]` tokens from every layer. The features are transformed by linear layers, aggregated by average pooling, and passed through another linear layer. These image features are injected into the model:

* in `Stable Diffusion`, they can replace the textual CLIP encoding,
* in `DiT`, they can replace the class label conditioning.

  This gives the network global information about the reference image in addition to spatial cross-attention.

### 4.2.4. Encoding Sparse Drags

This is one of the core methodological contributions.

#### 4.2.4.1. Prior Sparse Flow Encoding

Earlier methods such as `MotionCtrl` and `DragNUWA` represent `drags` as a sparse optical-flow image:

$$
F(\mathcal{D}) \in \mathbb{R}^{2 \times \Omega}
$$

This image is zero everywhere except at the origin $u$ of each `drag`. At location $u$, the value stores the displacement from the origin to the target:

$v - u$

The paper identifies two problems with this design.

First, the network sees the origin $u$ clearly because it is a spatial pixel location, but the target $v$ is only represented through a displacement vector. The endpoint is therefore less directly encoded.

Second, all `drags` are placed into the same spatial image. If multiple `drags` are nearby, their information can overlap. Previous methods often blur the sparse flow and pass it through convolutional layers. This can make one `drag` affect the wrong part or diffuse motion across unrelated regions.

#### 4.2.4.2. Proposed Multi-Resolution Drag Encoding

`DragAPart` introduces a different encoding.

Assume there is a maximum number of `drags`:

$|\mathcal{D}| \leq N$

Each `drag` is assigned different channels, so different `drags` do not interfere with one another.

For a single `drag`:

$d = (u, v)$

where:

$u = (u_h, u_w)$

the encoding at network resolution $l$ is a tensor:

$$
F_l(u, v) \in \mathbb{R}^{2 \times h_l \times w_l}
$$

This tensor is initialized to negative one everywhere, except at one mapped spatial location:

$$
F_l\left(
\left\lfloor \frac{u_h \cdot h_l}{H} \right\rfloor,
\left\lfloor \frac{u_w \cdot w_l}{W} \right\rfloor
\right)
=
\left(
\frac{u_h \cdot h_l}{H} - \left\lfloor \frac{u_h \cdot h_l}{H} \right\rfloor,
\frac{u_w \cdot w_l}{W} - \left\lfloor \frac{u_w \cdot w_l}{W} \right\rfloor
\right)
\in [0,1]^2
$$

Let us unpack this carefully.

The image resolution is `(H,W)`. The diffusion block resolution is $(h_l,w_l)$. The origin coordinates $(u_h,u_w)$ are mapped from image space to latent/block space by multiplying by $h_l/H$ and $w_l/W$.

The integer part is used as the spatial index:

$$
\left\lfloor \frac{u_h \cdot h_l}{H} \right\rfloor,
\left\lfloor \frac{u_w \cdot w_l}{W} \right\rfloor
$$

The fractional part is stored as the channel value:

$$
\frac{u_h \cdot h_l}{H} - \left\lfloor \frac{u_h \cdot h_l}{H} \right\rfloor,
\frac{u_w \cdot w_l}{W} - \left\lfloor \frac{u_w \cdot w_l}{W} \right\rfloor
$$

This preserves sub-grid information. Since the latent resolution is lower than the image resolution, two nearby `drags` might map to the same integer grid cell. Storing fractional offsets helps the model distinguish them.

Then the full encoding of all `drags` is:

$$
F_l(\mathcal{D}) =
\bigoplus_{(u,v) \in \mathcal{D}}
F_l(u,v)
\oplus
F_l(v,u)
\in
\mathcal{R}^{4N \times h \times w}
$$

Here:

* $\oplus$ denotes concatenation along the channel dimension,
* $F_l(u,v)$ encodes the `drag` origin $u$,
* $F_l(v,u)$ encodes the `drag` target $v$ by swapping the roles of source and target,
* if fewer than $N$ `drags` are present, the tensor is padded with negative ones.

  The result is that each `drag` contributes four channels:

1. origin encoding with fractional offset,
2. target encoding with fractional offset,
3. the swapped representation used in the formula,
4. channel separation for the second endpoint encoding.

   This design has several benefits:

* It avoids mixing all `drags` in one flow map.
* It makes both endpoints explicit.
* It allows the network to inject `drag` information at multiple resolutions.
* It improves disentanglement of different part motions.

### 4.2.5. Architecture-Specific Conditioning

The paper evaluates two diffusion architectures:

1. `Stable Diffusion` with a `UNet` backbone,
2. `DiT`, a `Diffusion Transformer`.

#### 4.2.5.1. Stable Diffusion UNet

For each `UNet` block $l$, the drag encoding $F_l(\mathcal{D})$ is output at the block’s resolution. These features are concatenated along the channel dimension to the input of the transformer block.

The original weights corresponding to the added channels are zero-initialized. This is important because it allows the pretrained `Stable Diffusion` model to start from its original behavior and gradually learn to use the `drag` conditioning without immediately disrupting pretrained parameters.

#### 4.2.5.2. DiT

For `DiT`, the drag encoding is patchified into a sequence of tokens. The paper then uses a token-wise adaptive layer normalization approach, similar to `AdaLN-zero`. The `drag` encoding regresses additional scale and shift parameters $\alpha$, $\gamma$, and $\beta$, which are combined with the parameters regressed from the diffusion timestep.

This allows `DiT` to receive `drag` conditioning without relying on the same `UNet` cross-attention mechanism.

The paper’s ablation results show that the proposed encoding improves both `Stable Diffusion` and `DiT`. This supports the claim that the benefit is not only architecture-specific.

### 4.2.6. Generalization to Real Data via Domain Randomization

The training data are synthetic renderings. This creates a `sim-to-real` gap.

Many objects in `GAPartNet` have simple synthetic textures. If a drawer is always the same color and the whole object has a white background, the model may learn to copy colors or textures rather than understand motion. For example, it could place a target pixel value because it matches a color in the input, not because it corresponds to the moving part.

The authors render a second version of the dataset where each object part is assigned a random monochromatic color. This makes the textures less predictable and forces the model to rely more on spatial and part-level reasoning.

The authors describe this as `domain randomization`. They find that training jointly on regular renderings and random-color renderings improves real-world generalization.

The following figure (Figure 3 from the original paper) shows animations from the dataset with original textures and random per-part colors:

![Fig. 3: Animations from the Drag-a-Move dataset. We visualize two objects with diverse articulation states: the left is rendered with the original texture and the right with each part in a single random color.](images/3.jpg)
*该图像是图3，展示了Drag-a-Move数据集中的动画。左侧为带有原始纹理渲染的物体，右侧为每个部件使用单一随机颜色渲染的物体，展示了不同的关节状态。*

In the training implementation, the last 50,000 iterations sample random texture renderings with probability 20% and regular renderings with probability 80%. This balances generalization with preserving the original synthetic-domain behavior.

### 4.2.7. Downstream Applications

The authors present two downstream uses of the learned `motion prior`.

#### 4.2.7.1. Segmenting Moving Parts

If the model can generate the effect of a `drag`, its internal features should reveal which regions are responsible for that motion.

The paper extracts features from the denoiser with and without `drag` conditioning. For block $l$:

$$
f_l = \mathrm{UNet}(z_t, F_l(\mathcal{D})) - \mathrm{UNet}(z_t, F_l(\phi))
$$

where:

* $z_t$ is a noisy latent,
* $F_l(\mathcal{D})$ is the encoding of the actual `drags`,
* $F_l(\phi)$ is the encoding for no `drags`,
* $\phi$ represents the empty set of `drags`.

  The difference $f_l$ highlights how the internal representation changes when the model is conditioned to move parts.

The authors then cluster these features using K-means and assign clusters based on the `drag` tails. This produces a coarse segmentation of the moving part.

This is useful for affordance estimation: if a user can drag a point and the model predicts motion, the regions activated by the difference may correspond to the part that would move.

#### 4.2.7.2. Motion Analysis for Articulated Objects

The model can also help estimate the motion of known 3D parts.

Given a 3D mesh:

$$
\mathcal{M} = \mathcal{M}_{\text{static}} \cup \mathcal{M}_{\text{moving}}
$$

and a 3D `drag`, the goal is to estimate:

* motion type $t$, such as hinge rotation or slider translation,
* motion parameters $p_{\text{motion}}$, such as angle or displacement.

  The method renders $K$ images $y_k$ from different cameras $C_k$. It projects the 3D `drag` into pixel space as $d_{\text{pixel}}^k$. Then it uses `DragAPart` to generate images:

$$
x_k \sim \mathbb{P}(x_k | y_k, \{d_{\text{pixel}}^k\})
$$

These generated images provide visual guidance for how the object should move under the `drag`. The motion parameters are estimated by minimizing:

$$
\underset{t, p_{\text{motion}}}{\operatorname{argmin}}
\frac{1}{K}
\sum_{k=1}^{K}
\left\|
R\left(
\mathcal{M}_{\text{static}}
\cup
T\left(
\mathcal{M}_{\text{moving}};
t, p_{\text{motion}}
\right),
C_k
\right)
-
x_k
\right\|_2^2
$$

where:

* $R$ is the rendering function,
* $T$ transforms moving parts according to motion type $t$ and parameters $p_{\text{motion}}$,
* $C_k$ is camera $k$,
* $x_k$ is the generated target image for view $k$.

  The paper notes that gradient-based optimization can be prone to local minima, so it uses grid search because the motion parameter space is relatively low-dimensional.

The following figure (Figure 7 from the original paper) shows these applications:

![该图像是论文中的示意图，展示了DragAPart方法在关节物体上的输入与生成结果对比。图b)显示微波炉在拖拽箭头作用下柜门打开；图e)显示橱柜在拖拽箭头作用下柜门和抽屉打开。](images/7.jpg)
*该图像是论文中的示意图，展示了DragAPart方法在关节物体上的输入与生成结果对比。图b)显示微波炉在拖拽箭头作用下柜门打开；图e)显示橱柜在拖拽箭头作用下柜门和抽屉打开。*

---

# 5. Experimental Setup

## 5.1. Datasets

### 5.1.1. Drag-a-Move Dataset

The core dataset is `Drag-a-Move`, introduced by the authors. It is built from existing 3D assets in `GAPartNet`, which provide part-level and kinematic annotations.

The authors select objects that contain at least one part annotated as one of:

* `Hinge Handle`,
* `Slider Drawer`,
* `Hinge Lid`,
* `Hinge Door`.

  This yields 763 candidate 3D models across 16 categories. The selection criterion is intentional: these part types usually have substantial and interpretable articulation.

Each object has a `kinematic tree`:

* nodes are rigid parts,
* edges are joints,
* joints may be fixed or movable.

  The dataset contains animated sequences generated by sampling starting and ending articulation states. The paper describes two animation types:

1. Some joints are locked to closed/rest states, while others move between extreme states.
2. Stationary joints are set to random states, and moving joints transition between randomly selected states.

   The articulation state of moving part $i$ at frame $n$ is given by:

$$
A_{i n} =
\left\{
\begin{array}{ll}
\frac{n}{N} \mathbb{1}_{\{i \in s\}} & \text{if the animation is of type 1} \\
c_i \mathbb{1}_{\{i \notin s\}}
+
\frac{(N - n) a_i + n b_i}{N} \mathbb{1}_{\{i \in s\}}
& \text{if the animation is of type 2}
\end{array}
\right.
$$

where:

* $N$ is the number of transition steps,
* $s$ is the subset of parts that move,
* $\mathbb{1}$ is an indicator function,
* $c_i$ is the random state of stationary part $i$,
* $a_i$ is a random starting state for moving part $i$,
* $b_i$ is a random ending state for moving part $i$.

  The paper also states:

* each asset is rendered for 48 articulation animations,
* each animation has 36 frames,
* rendering uses random lighting and camera viewpoints with `SAPIEN`,
* the dataset amounts to about 40 million unique image pairs.

  A concrete data sample can be understood as follows:

* the input image $y$ shows a closed cabinet,
* a `drag` arrow points from a drawer handle outward,
* the target image $x$ shows the same cabinet with that drawer open,
* other parts remain consistent.

  The `Drag-a-Move` test split contains 150 image pairs from 23 objects not seen during training, spanning 10 categories.

### 5.1.2. Out-of-Distribution and Real Images

The authors also create an `Out-of-Distribution` test split using Blender renderings. This version is intended to be closer to real data than the in-distribution synthetic split.

The `Out-of-Distribution` data has:

* more realistic rendered images,
* `drags` extracted using an off-the-shelf point tracker, `CoTracker`.

  The point tracker introduces inaccuracies that resemble user-defined `drags` more closely than exact 3D ground-truth trajectories.

For real qualitative evaluation, the authors use images from:

* `CO3D`,
* `ABO`.

  They segment objects using `SAM` and manually define plausible `drags`.

### 5.1.3. Human3.6M

To test whether the approach can transfer beyond everyday articulated objects, the authors train a separate model on `Human3.6M`.

The setup follows prior works:

* actors S1, S5, S6, S7, and S8 are used for training,
* actors S9 and S11 are used for testing.

  They randomly sample two frames from a video sequence:

* one as the conditioning image,
* one as the target image.

  The corresponding `drags` are derived from annotated keypoint paths that show sufficient displacement.

## 5.2. Evaluation Metrics

The paper evaluates using:

* `PSNR`,
* `SSIM`,
* `LPIPS`,
* and for segmentation, `mIoU`.

### 5.2.1. PSNR

#### Conceptual Definition

`PSNR`, or Peak Signal-to-Noise Ratio, measures pixel-level reconstruction similarity. It is commonly used when comparing a generated image to a ground-truth image. Higher values mean the generated image is closer to the target in raw pixel values.

It is sensitive to low-level appearance and alignment, but it does not necessarily reflect perceptual quality or semantic correctness.

#### Mathematical Formula

For images $x$ and $y$ with `HW` pixels and $P$ total channels, the mean squared error is:

$$
\mathrm{MSE}(x,y) =
\frac{1}{N}
\sum_{i=1}^{N}
(x_i - y_i)^2
$$

where:

* $N$ is the number of pixel-channel samples,
* $x_i$ is a generated pixel value,
* $y_i$ is the ground-truth pixel value.

  `PSNR` is:

$$
\mathrm{PSNR}(x,y)
=
10 \log_{10}
\left(
\frac{\mathrm{MAX}_I^2}{\mathrm{MSE}(x,y)}
\right)
$$

where:

* $\mathrm{MAX}_I$ is the maximum possible pixel value. For 8-bit images this is often 255. For normalized images in `[0,1]`, it is often 1.

#### Symbol Explanation

* $\mathrm{MSE}$: average squared pixel difference.
* $\mathrm{MAX}_I$: maximum dynamic range of the image.
* Higher `PSNR` indicates smaller average pixel error.

### 5.2.2. SSIM

#### Conceptual Definition

`SSIM`, or Structural Similarity Index Measure, compares images using local luminance, contrast, and structure rather than only raw pixel differences. It is usually more aligned with perceived similarity than `PSNR`.

Values typically range from 0 to 1, where higher is better.

#### Mathematical Formula

For a local window, let:

$\mu_x = \frac{1}{N} \sum_i x_i$

$\mu_y = \frac{1}{N} \sum_i y_i$

$$
\sigma_x^2 = \frac{1}{N} \sum_i (x_i - \mu_x)^2
$$

$$
\sigma_y^2 = \frac{1}{N} \sum_i (y_i - \mu_y)^2
$$

$$
\sigma_{xy} = \frac{1}{N} \sum_i (x_i - \mu_x)(y_i - \mu_y)
$$

Then:

$$
\mathrm{SSIM}(x,y)
=
\frac{
(2\mu_x \mu_y + C_1)
(2\sigma_{xy} + C_2)
}{
(\mu_x^2 + \mu_y^2 + C_1)
(\sigma_x^2 + \sigma_y^2 + C_2)
}
$$

where:

* $\mu_x$ and $\mu_y$ are local means,
* $\sigma_x^2$ and $\sigma_y^2$ are local variances,
* $\sigma_{xy}$ is the local covariance,
* $C_1$ and $C_2$ are small constants to stabilize division.

  In practice, `SSIM` is computed by sliding a window over the image and averaging the result.

#### Symbol Explanation

* `SSIM` higher means better structural similarity.
* The local nature of the metric makes it more robust than global pixel error for image quality.

### 5.2.3. LPIPS

#### Conceptual Definition

`LPIPS`, or Learned Perceptual Image Patch Similarity, measures perceptual similarity using features from a pretrained neural network. It is designed to better match human judgments of image similarity than `PSNR` or `SSIM`.

Lower `LPIPS` means more similar images.

#### Mathematical Formula

A common formulation is:

$$
\mathrm{LPIPS}(x,y)
=
\sum_l
\frac{1}{H_l W_l}
\sum_{h=1}^{H_l}
\sum_{w=1}^{W_l}
\left\|
W_l
\left(
\hat{f}_{l,x}(h,w)
-
\hat{f}_{l,y}(h,w)
\right)
\right\|_2^2
$$

where:

* $l$ indexes layers of a pretrained feature extractor,
* $H_l$ and $W_l$ are the spatial dimensions of layer $l$,
* $f_{l,x}(h,w)$ is the feature vector at spatial position `(h,w)` in layer $l$ for image $x$,
* $\hat{f}_{l,x}(h,w)$ is the L2-normalized feature vector,
* $W_l$ is a learned diagonal weighting vector,
* $\|\cdot\|_2^2$ is squared Euclidean distance.

#### Symbol Explanation

* Lower `LPIPS` means the generated image is more perceptually similar to the target.
* The metric captures texture, shape, and higher-level appearance similarity more effectively than pure pixel metrics.

### 5.2.4. mIoU

#### Conceptual Definition

`mIoU`, mean Intersection-over-Union, is a segmentation metric. For each class, it measures the overlap between predicted mask and ground-truth mask. Higher is better.

#### Mathematical Formula

For a class $c$, let:

* $A_c$ be the predicted region,
* $B_c$ be the ground-truth region.

  Then:

$$
\mathrm{IoU}(c)
=
\frac{|A_c \cap B_c|}{|A_c \cup B_c|}
$$

and:

$$
\mathrm{mIoU}
=
\frac{1}{C}
\sum_{c=1}^{C}
\mathrm{IoU}(c)
$$

where:

* $C$ is the number of classes,
* $|\cdot|$ denotes the area in pixels,
* intersection counts pixels predicted and actually present,
* union counts pixels predicted or actually present.

#### Symbol Explanation

* Higher `mIoU` means better segmentation overlap.
* In the paper’s segmentation experiment, the authors compare `DragAPart` feature clustering against `CLIP`, `DINO`, and `Stable Diffusion` features.

## 5.3. Baselines

The paper compares `DragAPart` with several prior methods that are relevant to drag-conditioned or motion-conditioned image/video generation.

### 5.3.1. iPoke

`iPoke` is a training-based method for controlled stochastic video synthesis. The authors train it on their `Drag-a-Move` dataset for fair comparison. It generates videos, and the last frame is used for image-level evaluation.

### 5.3.2. DragDiffusion

`DragDiffusion` is a training-free drag-editing method based on `Stable Diffusion`. It is included because it represents a strong point-based editing baseline.

### 5.3.3. DragonDiffusion

`DragonDiffusion` uses `Stable Diffusion` with guidance terms to enable drag-style manipulation. It is relevant because it attempts to improve diffusion-based drag editing.

### 5.3.4. DragNUWA

`DragNUWA` is a large video generator with trajectory control. It is used to test whether a large pretrained motion controller can handle part-level articulation without fine-tuning on the new dataset.

### 5.3.5. Motion Guidance

`Motion Guidance` is a diffusion-based image editing method using differentiable motion estimators. The paper compares with both dense motion input and a sparse `drag` adaptation.

### 5.3.6. InstructPix2Pix

`InstructPix2Pix` is included as a qualitative baseline. It edits images using textual instructions. The authors manually craft prompts to describe the `drag` effect. It is excluded from quantitative comparisons because creating textual instructions for every test pair is impractical.

These baselines are representative because they cover:

* training-free diffusion editing,
* learned drag/video generation,
* text-guided image editing,
* and dense or sparse motion control.

## 5.4. Implementation Details

The paper provides useful implementation details:

* The main model uses `Stable Diffusion v1.5` as the pretrained `UNet`-based `Latent Diffusion Model`.
* A `DiT` variant is trained from scratch because no publicly available `DiT` checkpoint trained at internet scale was used.
* Training uses 4 NVIDIA A40 GPUs.
* Batch size is $4 \times 32$.
* Learning rate is $10^{-5}$.
* Training lasts 150,000 iterations using AdamW.
* For the final 50,000 iterations, 20% of samples use random textures and 80% use regular textures.
* `Drags` are zeroed out 10% of the time to enable `classifier-free guidance`.
* Inference uses 50 denoising steps.
* `Classifier-free guidance` weight is 5.
* Generated images are $256 \times 256$.
* Evaluation metrics are computed at $256 \times 256$.

  ---

# 6. Results & Analysis

## 6.1. Core Results Analysis

### 6.1.1. Quantitative Performance on Articulated Objects and Humans

The paper evaluates `DragAPart` on two main benchmarks:

* the in-distribution `Drag-a-Move` test split,
* `Human3.6M`.

  The main quantitative table includes five methods:

* `iPoke`,
* `DragDiffusion`,
* `DragonDiffusion`,
* `DragNUWA`,
* `DragAPart`.

  The following are the results from Table 1 of the original paper:

  <table>
  <thead>
  <tr>
  <th rowspan="2">Method</th>
  <th colspan="3">I.D. Drag-a-Move</th>
  <th colspan="3">Human3.6M [23]</th>
  </tr>
  <tr>
  <th>PSNR↑</th>
  <th>SSIM↑</th>
  <th>LPIPS↓</th>
  <th>PSNR↑</th>
  <th>SSIM↑</th>
  <th>LPIPS↓</th>
  </tr>
  </thead>
  <tbody>
  <tr>
  <td>iPoke [5]</td>
  <td>16.79</td>
  <td>0.883</td>
  <td>0.150</td>
  <td>21.43</td>
  <td>0.856</td>
  <td>0.258</td>
  </tr>
  <tr>
  <td>DragDiffusion [57]</td>
  <td>15.30</td>
  <td>0.773</td>
  <td>0.226</td>
  <td>18.06</td>
  <td>0.707</td>
  <td>0.280</td>
  </tr>
  <tr>
  <td>DragonDiffusion [40]</td>
  <td>17.63</td>
  <td>0.852</td>
  <td>0.162</td>
  <td>19.45</td>
  <td>0.765</td>
  <td>0.258</td>
  </tr>
  <tr>
  <td>DragNUWA [72]</td>
  <td>13.58</td>
  <td>0.765</td>
  <td>0.277</td>
  <td>15.16</td>
  <td>0.668</td>
  <td>0.292</td>
  </tr>
  <tr>
  <td>DragAPart (Ours)</td>
  <td>21.38</td>
  <td>0.925</td>
  <td>0.066</td>
  <td>23.82</td>
  <td>0.870</td>
  <td>0.091</td>
  </tr>
  </tbody>
  </table>

The results are strong.

On the in-distribution `Drag-a-Move` test set:

* `DragAPart` reaches `PSNR` 21.38.
* The next best `PSNR` is `DragonDiffusion` at 17.63.
* `DragAPart` achieves `SSIM` 0.925.
* `DragAPart` achieves the best `LPIPS` at 0.066, much lower than `iPoke`’s 0.150 and `DragonDiffusion`’s 0.162.

  This means `DragAPart` is not only closer pixel-wise, but also better structurally and perceptually.

On `Human3.6M`:

* `DragAPart` reaches `PSNR` 23.82.
* `iPoke` is second at 21.43.
* `DragAPart` has `LPIPS` 0.091, substantially lower than the baselines, which are all above 0.25.

  The large `LPIPS` improvement is especially important because it suggests that `DragAPart` preserves realistic appearance and body structure better than methods that may warp or copy features.

### 6.1.2. Qualitative Comparison

The paper provides qualitative comparisons on real images from `ABO`, human images from `Human3.6M`, and a rendered image from `Drag-a-Move`.

The following figure (Figure 4 from the original paper) shows these comparisons:

![Fig. 4: Qualitative Comparisons on real images from the ABO \[11\] dataset with manually defined drags (a-c) and the Human3.6M \[23\] dataset (d) and a rendered image from our Drag-a-Move test split (e). The images generated by our model are more realistic and capture nuanced part-level dynamics.](images/4.jpg)
*该图像是图4，展示了在ABO数据集（a-c）、Human3.6M数据集（d）及Drag-a-Move渲染图（e）上的定性对比。图中比较了输入图像（带拖拽提示）、InstructPix2Pix、DragDiffusion、DragonDiffusion、DragNUWA、Motion Guidance以及本文方法（Ours）或真实标签（Ground Truth）生成的图像，证明本文方法能更真实地捕捉局部动态。*

The qualitative failures of baselines are consistent with the quantitative results.

The paper notes several patterns:

* Methods based on copying `Stable Diffusion` features tend to move handle-like appearance from the source point to the target point without moving the entire part.
* `DragDiffusion` and `DragNUWA` may rescale or reposition the object instead of articulating a part.
* `Motion Guidance` can preserve less object identity, even when given a dense motion field.
* `InstructPix2Pix` often fails to deform objects significantly when prompted with textual descriptions of the desired motion.
* `DragAPart` generates images that preserve identity and produce plausible part motion.

  This is important because metrics such as `PSNR` can penalize plausible but not pixel-perfect outputs. The qualitative comparisons show that `DragAPart` captures the intended interaction semantics better than baselines.

### 6.1.3. Generalization to Real Images and Unseen Categories

Although the model is trained on synthetic renderings, the paper shows that it generalizes to real images and unseen categories.

The following figure (Figure 6 from the original paper) shows real-data qualitative results:

![该图像是论文DragAPart中的示意图（图号a和d），展示了部分级运动生成的输入与生成结果对比。左列为输入图像，带有黄色箭头指示拖拽方向（如打开笔记本电脑屏幕或橱柜抽屉）；右列为生成图像，显示物体在拖拽动作下产生的相应部分级运动变化。](images/6.jpg)
*该图像是论文DragAPart中的示意图（图号a和d），展示了部分级运动生成的输入与生成结果对比。左列为输入图像，带有黄色箭头指示拖拽方向（如打开笔记本电脑屏幕或橱柜抽屉）；右列为生成图像，显示物体在拖拽动作下产生的相应部分级运动变化。*

The authors highlight that the model can:

* preserve fine-grained texture details,
* generate reasonable shading,
* handle thin structures,
* compose multiple moving parts,
* infer internal structures when parts open,
* generalize to categories not present in training.

  This is a strong empirical point. The model is not merely memorizing synthetic drawer colors or cabinet shapes. It appears to have learned transferable visual cues for articulation.

Additional qualitative results are shown below:

![Fig. C: Additional Qualitative Results.](images/12.jpg)
*该图像是论文Fig. C的定性结果展示图，包含多组输入图像（Input）与生成图像（Generation）的对比。每组展示了不同物体（如笔记本电脑、抽屉、眼镜、垃圾桶等）在黄色箭头指示的拖拽操作下的形变或部件运动效果，验证了模型对铰接物体局部运动先验的学习能力。*

### 6.1.4. Downstream Application Results

The paper applies `DragAPart` to moving part segmentation and motion analysis.

The following figure (Figure 7 from the original paper) shows both applications:

![该图像是论文中的示意图，展示了DragAPart方法在关节物体上的输入与生成结果对比。图b)显示微波炉在拖拽箭头作用下柜门打开；图e)显示橱柜在拖拽箭头作用下柜门和抽屉打开。](images/7.jpg)
*该图像是论文中的示意图，展示了DragAPart方法在关节物体上的输入与生成结果对比。图b)显示微波炉在拖拽箭头作用下柜门打开；图e)显示橱柜在拖拽箭头作用下柜门和抽屉打开。*

For motion analysis, the method recovers motion type and parameters from `drag`-guided generated images. The authors state that the results are relatively consistent across viewpoints.

For segmentation, the difference between drag-conditioned and drag-free internal features gives a coarse mask of the moving part. The segmentation is guided by the `drag`, not by semantic part labels. This is different from standard semantic segmentation and is more directly tied to motion.

The quantitative segmentation evaluation is discussed below with Table A.

## 6.2. Data Presentation (Tables)

### 6.2.1. Table 1: Main Quantitative Comparison

The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="3">I.D. Drag-a-Move</th>
<th colspan="3">Human3.6M [23]</th>
</tr>
<tr>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
</tr>
</thead>
<tbody>
<tr>
<td>iPoke [5]</td>
<td>16.79</td>
<td>0.883</td>
<td>0.150</td>
<td>21.43</td>
<td>0.856</td>
<td>0.258</td>
</tr>
<tr>
<td>DragDiffusion [57]</td>
<td>15.30</td>
<td>0.773</td>
<td>0.226</td>
<td>18.06</td>
<td>0.707</td>
<td>0.280</td>
</tr>
<tr>
<td>DragonDiffusion [40]</td>
<td>17.63</td>
<td>0.852</td>
<td>0.162</td>
<td>19.45</td>
<td>0.765</td>
<td>0.258</td>
</tr>
<tr>
<td>DragNUWA [72]</td>
<td>13.58</td>
<td>0.765</td>
<td>0.277</td>
<td>15.16</td>
<td>0.668</td>
<td>0.292</td>
</tr>
<tr>
<td>DragAPart (Ours)</td>
<td>21.38</td>
<td>0.925</td>
<td>0.066</td>
<td>23.82</td>
<td>0.870</td>
<td>0.091</td>
</tr>
</tbody>
</table>

### 6.2.2. Table 2: Architecture and Flow Encoding Ablation

The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Flow Encoding</th>
<th colspan="3">DiT [44]</th>
<th colspan="3">SD [51, 52]</th>
</tr>
<tr>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
</tr>
</thead>
<tbody>
<tr>
<td>Conv. Input Only</td>
<td>19.56</td>
<td>0.910</td>
<td>0.095</td>
<td>19.97</td>
<td>0.914</td>
<td>0.077</td>
</tr>
<tr>
<td>Conv. Every Block</td>
<td>20.58</td>
<td>0.922</td>
<td>0.078</td>
<td>21.10</td>
<td>0.925</td>
<td>0.067</td>
</tr>
<tr>
<td>Multi-Res. Enc. Every Block</td>
<td>21.11</td>
<td>0.925</td>
<td>0.074</td>
<td>21.38</td>
<td>0.925</td>
<td>0.066</td>
</tr>
</tbody>
</table>

### 6.2.3. Table 3: Domain Randomization Ablation

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Training Data</th>
<th colspan="3">I.D. Drag-a-Move</th>
<th colspan="3">O.O.D. Drag-a-Move</th>
</tr>
<tr>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
</tr>
</thead>
<tbody>
<tr>
<td>w/o Domain Random.</td>
<td>21.38</td>
<td>0.925</td>
<td>0.066</td>
<td>18.03</td>
<td>0.897</td>
<td>0.104</td>
</tr>
<tr>
<td>w/ Domain Random.</td>
<td>21.82</td>
<td>0.928</td>
<td>0.066</td>
<td>19.74</td>
<td>0.920</td>
<td>0.083</td>
</tr>
</tbody>
</table>

### 6.2.4. Table A: Moving Part Segmentation mIoU

The following are the results from Table A of the original paper:

<table>
<thead>
<tr>
<th rowspan="2"># of Clusters $N_c$</th>
<th colspan="5">DragAPart Features</th>
<th colspan="3">Baseline Features</th>
</tr>
<tr>
<th>t=0</th>
<th>t=200</th>
<th>t=500</th>
<th>t=800</th>
<th>t=999</th>
<th>CLIP</th>
<th>DINO</th>
<th>SD</th>
</tr>
</thead>
<tbody>
<tr>
<td>2</td>
<td>22.79</td>
<td>22.71</td>
<td>21.72</td>
<td>23.32</td>
<td>23.39</td>
<td>13.89</td>
<td>21.24</td>
<td>14.47</td>
</tr>
<tr>
<td>3</td>
<td>26.84</td>
<td>27.22</td>
<td>26.94</td>
<td>26.42</td>
<td>25.81</td>
<td>14.00</td>
<td>24.13</td>
<td>14.38</td>
</tr>
<tr>
<td>4</td>
<td>26.06</td>
<td>27.29</td>
<td>26.45</td>
<td>26.62</td>
<td>26.40</td>
<td>14.49</td>
<td>24.16</td>
<td>14.68</td>
</tr>
<tr>
<td>5</td>
<td>25.73</td>
<td>25.48</td>
<td>25.21</td>
<td>26.02</td>
<td>26.10</td>
<td>13.55</td>
<td>24.58</td>
<td>14.62</td>
</tr>
</tbody>
</table>

## 6.3. Ablation Studies / Parameter Analysis

### 6.3.1. Drag Encoding Ablation

Table 2 tests three drag conditioning strategies:

1. convolutional input only,
2. convolutional features injected into every block,
3. the proposed multi-resolution encoding injected into every block.

   The results show a clear progression.

For `Stable Diffusion`:

* `PSNR` improves from 19.97 with input-only convolution to 21.10 with every-block convolution.
* `PSNR` improves further to 21.38 with the proposed multi-resolution encoding.
* `LPIPS` decreases from 0.077 to 0.067 to 0.066.

  For `DiT`:

* `PSNR` improves from 19.56 to 20.58 to 21.11.
* `SSIM` improves from 0.910 to 0.925.
* `LPIPS` improves from 0.095 to 0.074.

  This supports two claims:

* injecting motion conditioning at every block is important;
* the proposed endpoint-aware, channel-separated, multi-resolution encoding is better than blurred flow convolution.

  The following figure (Figure 5 from the original paper) shows qualitative ablations:

  ![Fig. 5: Qualitative Ablations. The visual results are consistent with the numerical ones in Tabs. 2 and 3 and validate our design choices.](images/5.jpg)
  *Fig. 5: Qualitative Ablations. The visual results are consistent with the numerical ones in Tabs. 2 and 3 and validate our design choices.*

### 6.3.2. Domain Randomization Ablation

Table 3 shows the effect of training with random textures.

On in-distribution `Drag-a-Move`, domain randomization slightly improves:

* `PSNR` from 21.38 to 21.82,
* `SSIM` from 0.925 to 0.928,
* `LPIPS` remains 0.066.

  The larger effect is on out-of-distribution data:

* `PSNR` improves from 18.03 to 19.74,
* `SSIM` improves from 0.897 to 0.920,
* `LPIPS` improves from 0.104 to 0.083.

  This is strong evidence that domain randomization helps close the synthetic-to-real gap. It also supports the authors’ concern that simple synthetic textures could allow the model to “cheat” by copying pixel values rather than learning part motion.

### 6.3.3. Moving Part Segmentation Hyperparameters

Table A evaluates segmentation quality using `mIoU` across:

* number of clusters $N_c$,
* diffusion timestep $t$,
* baseline feature types: `CLIP`, `DINO`, `Stable Diffusion`.

  `DragAPart` features perform best in most settings. The best reported value is:

* `mIoU` 27.29,
* with $N_c=4$ and $t=200$.

  Baselines are lower:

* `CLIP` peaks around 14.49,
* `DINO` peaks around 24.58,
  `SD` peaks around 14.68.

The method is also relatively robust across timesteps and cluster counts. This suggests that the drag-conditioned feature difference captures mobility-specific information rather than merely semantic part appearance.

The following figure (Figure B from the original paper) visualizes features:

![Fig. B: Visualization of Image Features. Notably, the features extracted through our DragAPart are smooth and exhibit part-level information.](images/11.jpg)
*该图像是图B（Fig. B）的可视化展示，对比了不同方法提取的图像特征。图中展示了输入图像（Input Image，包括橱柜和微波炉）以及使用本文提出的DragAPart方法（Ours）与CLIP、DINO、SD等方法提取的特征图。结果表明，通过DragAPart提取的特征（Ours列）更加平滑，并且能够清晰地展现物体的部件级（part-level）信息，而其他方法提取的特征则显得较为杂乱或像素化。*

The `DragAPart` features are smoother and more part-aligned than `CLIP`, `DINO`, or `Stable Diffusion` features. This is an important secondary finding: the model’s internal representations are not just useful for generation; they encode part mobility.

### 6.3.4. Failure Modes

The paper also discusses limitations. Failure cases include:

* incorrectly recognizing which parts should move,
* distorting objects from unseen categories unrealistically,
* generating images that are physically implausible.

  The following figure (Figure A from the original paper) shows failure cases:

  ![Fig. A: Failure Cases. While our model is capable of generating images of complex part-level dynamics, it occasionally produces physically implausible samples.](images/10.jpg)
  *该图像是图A（Failure Cases），展示了DragAPart模型在生成复杂部件级动态时的失败案例。图像包含三组对比，分别展示了输入图像（带有拖拽指示箭头）和模型生成的图像。尽管模型能生成复杂动态，但偶尔会产生物理上不可靠的样本，例如抽屉或桌腿变形不自然的情况。*

These failures are important for an honest interpretation of the method. They indicate that the learned prior is strong but not fully grounded in explicit physical constraints. The model relies on statistical regularities learned from limited synthetic data and pretrained image priors.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

The paper presents `DragAPart`, a method for learning a `part-level motion prior` for articulated objects using `drag`-conditioned image generation. The main conclusion is that a pretrained `Latent Diffusion Model` can learn meaningful articulated motion when trained on a carefully constructed synthetic dataset with sparse `drag` annotations.

The paper’s key technical achievements are:

* `Drag-a-Move`, a synthetic dataset of articulated object animations and `drag` annotations;
* a new multi-resolution `drag` encoding that separates endpoints and avoids diffusion across unrelated parts;
* domain randomization that improves generalization from synthetic renderings to real images;
* strong quantitative and qualitative improvements over drag and motion-generation baselines;
* useful downstream applications in moving part segmentation and articulated motion analysis.

  The authors show that the method can respond to `drags` in a way that preserves object identity while producing physically plausible part-level motion. This supports the broader thesis that `drag`-based generation can serve as a proxy for learning generalist motion models.

## 7.2. Limitations & Future Work

The authors acknowledge several limitations.

First, the method does not explicitly enforce consistency across different viewpoints and `drag` conditions. The paper shows qualitative evidence of multi-view consistency in the motion-analysis application, but there is no explicit 3D or video-level consistency mechanism in the core generator.

Second, the authors train separate models for everyday articulated objects and humans. A single universal model for all moving entities would be more general but is not achieved.

Third, the training data scale is limited compared with large image or 3D datasets. The dataset contains hundreds of 3D assets and tens of millions of image pairs, but it is still much smaller than the data used to train modern foundation models. The authors attribute some failures to the limited scale of the training data.

Fourth, the model can produce physically implausible results. Because it is a generative image model rather than an explicit physical simulator, it may violate rigid-body constraints, hinge axes, collision boundaries, or occlusion relationships.

Possible future directions include:

* extending the method to video generation for temporal consistency;
* incorporating explicit 3D geometry or kinematic priors;
* training one model for both objects and humans;
* scaling `Drag-a-Move` with more categories and more realistic materials;
* improving handling of ambiguous or impossible `drags`;
* using the model for robot planning, affordance discovery, and interactive simulation.

## 7.3. Personal Insights & Critique

`DragAPart` is a thought-provoking paper because it reframes interactive image editing as a way to learn physical motion priors. The idea of using sparse `drags` as probes for part mobility is elegant. It avoids the need for a universal deformable template and instead asks: “If a user tells the model that one point should move, can the model infer what the rest of the object should do?”

The most transferable idea is the endpoint-aware `drag` encoding. Representing source and target as separate channels and injecting them at multiple resolutions is likely useful beyond articulated objects. It could be applied to other sparse motion controls, such as robot end-effector commands, deformable object manipulation, or interactive animation.

The domain randomization result is also valuable. It shows that synthetic data does not need to be photorealistic if the model is prevented from exploiting superficial pixel regularities. Random per-part colors are a simple intervention, but Table 3 demonstrates a clear benefit on out-of-distribution data.

There are also important critiques.

First, the evaluation is partly synthetic or Blender-rendered. The in-distribution and out-of-distribution tests both rely on generated data with ground-truth pairs. Real-user `drags` are evaluated qualitatively because no large real paired dataset exists. This makes it harder to quantify true generalization to unconstrained real-world interactions.

Second, the physical semantics of `drag` are under-specified. A `drag` target outside the field of view is conceptually useful, but the paper’s encoding formula maps coordinates using floor division relative to image dimensions. The exact treatment of out-of-bounds targets is not fully detailed. This ambiguity could affect real-world usability.

Third, the method is trained on a relatively narrow set of part types: handles, drawers, lids, and doors. The results on unseen categories are impressive, but “unseen” may still mean visually similar articulated objects rather than radically different kinematic families.

Fourth, the learned model does not enforce hard physical constraints. It can open a drawer, but it may also create impossible overlaps, wrong hinge axes, or inconsistent occlusions. A more principled version might combine the learned prior with explicit 3D kinematics or differentiable physics.

Despite these limitations, the paper makes a strong case that `part-level motion priors` can be learned from synthetic `drag` supervision. It bridges interactive image generation and physical scene understanding in a way that is likely to influence future work on generalist motion models, robot affordance learning, and articulated object reconstruction.