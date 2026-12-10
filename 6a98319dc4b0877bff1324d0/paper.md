# BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing

FEIFEI WANG, City University of Hong Kong, China SHIYUAN YANG, City University of Hong Kong, China XIAOYU LI, Tencent, China JING LIAO $^{*}$ , City University of Hong Kong, China

Source  
Results  
![](images/1.jpg)  
(a)Translation

Source  
Results  
![](images/2.jpg)  
(b) Scaling

Source  
Results  
![](images/3.jpg)  
(c) Rotation

Source  
Results  
![](images/4.jpg)  
(d) Composition  
Fig. 1. Our method takes as input a source image, its corresponding RGB 3D bounding box, and a user-specified transformed RGB 3D bounding box. The model then infers the geometric transformation between the two 3D boxes and faithfully transfers this transformation to the object in the source image. Overall, BoxCtrl enables precise geometric editing, including translation, scaling, rotation, and their compositions within a unified framework, while preserving strong object identity and delivering high visual fidelity. Source images are from the ObjectMover Benchmark [Yu et al. 2025].

As instruction-based editing models and multimodal large language models advance, diverse image editing tasks have become feasible. However, achieving precise and consistent geometric image editing, such as translating, scaling, and rotating in 3D space, remains a major challenge. In this work, we introduce BoxCtrl, a 3D-aware visual prompting framework. Unlike text-only or coarse 2D-guided approaches, our method introduces informative RGB 3D bounding boxes projected onto 2D images as visual prompts. The three orthogonal faces of each box are painted with distinct RGB colors, simultaneously encoding position, size, and orientation to provide a compact, intuitive in-context visual example. The key to BoxCtrl's success lies in these well-designed bounding boxes, which decouple geometric control from appearance control. This enables the model to learn consistent correspondences between faces of the same color in the latent space, leading to a precise understanding of geometric intentions and accurate editing results. We introduce a two-stage training paradigm: Supervised Fine-Tuning (SFT) followed by Reinforcement Learning (RL). To address paired data scarcity, we construct a large-scale synthetic dataset for SFT, equipping the model with fundamental editing capabilities. To bridge the synthetic-to-real domain gap, we incorporate an online RL stage leveraging unpaired real-world data. Guided by a reward function evaluating geometric accuracy and visual fidelity, our SFT-RL strategy significantly enhances geometric precision while maintaining photorealistic quality. Extensive experiments demonstrate that BoxCtrl achieves state-of-the-art performance across translation, rotation, scaling, and composite editing tasks. Our code is available at https://github.com/beaglew/BoxCtrl. CCS Concepts: • Computing methodologies → Image manipulation. Additional Key Words and Phrases: controllable image generation, image editing

## 1 Introduction

With the rapid development of instruction-based image editing models and multimodal large language models, using text prompts to control image editing has been well explored. However, textual descriptions are inherently ambiguous, making them more suitable for coarse-grained editing tasks. For geometric editing tasks that require precise spatial control, such as object translation, scaling, or rotation, text guidance alone is often insufficient for accurate manipulation, even with state-of-the-art models such as FLUX.1 Kontext [Labs et al. 2025], or Qwen-Image-Edit [Wu et al. 2025].

Compared to text conditions, visual conditions are more intuitive and allow more precise control. Therefore, numerous works have emerged exploring visual prompts for geometric image editing [Alzayer et al. 2025; Chen et al. 2025; Cheng et al. 2025; Li et al. 2025; Yenphraphai et al. 2024; Zhu et al. 2025]. Based on the type of visual guidance, we divide these methods into 2D-guided methods and 3D-guided methods. 2D-guided methods [Alzayer et al. 2025; Li et al. 2025; Pandey et al. 2024; Sajnani et al. 2025; Zhu et al. 2025] usually adopt representations such as control points, bounding boxes, or blobs as the conditions. 2D guidance is more direct and user-friendly but inherently limited in editability. When dealing with large geometric transformations in 3D space (e.g., significant 3D rotations), these methods often fail to maintain structural consistency, resulting in distorted or implausible edits. On the other hand, 3D-guided methods [Chen et al. 2025; Cheng et al. 2025; Yenphraphai et al. 2024] use a 3D model as a proxy for editing. They typically require reconstructing a 3D model of the object, applying edits in 3D space, and then projecting the results back into 2D as the conditions for image generation. Although such methods can support diverse geometric edits, obtaining accurate 3D models is challenging. Furthermore, direct manipulation of 3D assets demands a high level of expertise. This requirement for prior knowledge of 3D software presents a significant barrier to entry for non-professional users. To address the limitations of existing methods, we propose 3D-aware visual prompting in a unified framework for precise and effective geometric image editing. We use 3D bounding boxes as our basic representation, as they naturally capture an object's position and scale in 3D space. However, 3D bounding boxes are usually drawn as lines or painted in a single color, which contains position and scale information and fails to represent orientation. To address this, we propose the RGB 3D bounding box representation, where the three orthogonal faces of the box are painted in different colors, clearly indicating the object's position, scale, and orientation as shown in Fig. 1. We adopt FLUX.1-Kontext-dev as our base model for its strong generation capability. However, existing image diffusion models lack precise controllability in 3D space. Furthermore, paired datasets with accurate annotations for geometric image editing are extremely scarce. To address this, we construct a large-scale synthetic dataset including diverse scenes, object categories, and geometric transformation parameters. For each training pair, the background and camera are fixed while the foreground object is randomly translated, rotated, or scaled. During rendering, the precise geometric editing parameters are recorded. The dataset can be easily scaled up to support a wide range of training scenarios and effectively fills the gap in existing resources for accurate supervised geometric editing training. Leveraging our proposed visual prompting and curated paired large-scale synthetic dataset, we can easily perform Supervised Fine-Tuning (SFT) to equip the model with basic geometric editing capabilities. However, relying exclusively on SFT results in limited generalization because of the inherent domain gap between synthetic training data and real-world images.

To address this limitation, we leverage DiffusionNFT [Zheng et al. 2026], an online Reinforcement Learning (RL) approach, to explicitly optimize the model for superior geometric accuracy. This allows us to incorporate real-world training data without requiring paired ground truth. The success of RL hinges on the design of a robust reward function, which acts as the critical signal governing the final model performance. Effective geometric editing entails satisfying dual objectives: precise adherence to the given instructions and the preservation of visual fidelity. To balance these objectives, we design a comprehensive joint geometric reward function that efficiently steers the model toward superior editing accuracy. We leverage Grounding DINO [Liu et al. 2024] to detect the position and size of the edited object for evaluating translation and scaling precision, utilize OrientAnything V2 [Wang et al. 2025] to measure the rotation accuracy of the edited objects, and employ CLIP-I [Radford et al. 2021] to ensure global visual fidelity. By optimizing the diffusion sampling with our well-designed reward function, we significantly enhance the model's adherence to geometric instructions, ensuring superior control accuracy while maintaining high image quality. To validate our method, we construct both synthetic and real-world testing sets, along with comprehensive evaluation metrics to measure geometric editing accuracy. Experimental results demonstrate that our method exhibits strong generalization and achieves the best performance in image quality, object fidelity, and editing accuracy. Our main contributions are summarized as follows: \- We propose a unified framework guided by our novel 3D-aware visual prompting for precise geometric image editing. \- We introduce a two-stage training strategy, first SFT and then RL, and design a comprehensive joint reward function. The reinforcement learning effectively improves the generalization of the SFT model on real data. \- We construct a well-annotated, large-scale synthetic dataset that enables sim-to-real geometric editing, covering object translation, scaling, rotation, and composite edits across a wide range of editing scenarios.

## 2 Related work

## 2.1 Semantic Prompting

3D-aware image editing approaches based on semantic prompting typically leverage transformation parameters as conditioning signals. For instance, Object3DIT [Michel et al. 2023] integrates encoded parameters with reference image embeddings, whereas Neural Assets [Wu et al. 2024] concatenates target 3D pose tokens with appearance features. However, such abstract semantic conditioning often constrains editing precision due to the inherent semantic-to-visual gap. To bridge this gap, our method introduces intuitive 3D-aware visual prompting: RGB 3D bounding boxes. By leveraging the latent visual priors of pretrained Diffusion Transformers (DiTs), this design facilitates significantly more precise and spatially-aware geometric control.

## 2.2 Visual Prompting

2D Guidance. Existing 2D-guided methods primarily rely on handcrafted priors. For instance, Diffusion Handles [Pandey et al. 2024] manipulates model activations based on estimated depth map transformations, while Magic Fixup [Alzayer et al. 2025] and FreeFine [Zhu et al. 2025] refine coarse crop-and-paste 2D edits using diffusion models. However, because they rely on 2D warping, these approaches are inherently limited in handling complex 3D transformations. In contrast, our approach conditions the diffusion process on source and target 3D bounding boxes, which explicitly encode the object's position, scale, and orientation in 3D space. 3D Guidance. Methods such as Image Sculpting [Yenphraphai et al. 2024], BlenderFusion [Chen et al. 2025], and 3D Fixup [Cheng et al. 2025] leverage single-view reconstruction to lift and manipulate objects in 3D space. However, these pipelines are often labor-intensive and contingent upon reconstruction accuracy. To enhance efficiency and robustness, our approach performs geometric editing end-to-end directly within the latent space. By utilizing RGB 3D bounding boxes as dedicated spatial conditioning, our framework cleanly decouples spatial manipulation from appearance modeling, bypassing explicit 3D mesh recovery.

## 2.3 3D-aware image generation

While recent 3D-aware generation methods [Bhat et al. 2024; Eldesokey and Wonka 2025; Koo et al. 2025; Kumari et al. 2024; Min et al. 2025; Omran et al. 2025; Parihar et al. 2025a,b] have made significant strides, they are often constrained by stringent input requirements or specific task formulations. Specifically, several approaches [Kumari et al. 2024; Parihar et al. 2025a] require multiple input views for personalization, whereas Omran et al. [Omran et al. 2025] target generative inpainting for new object placement. Most closely related to our work are LooseControl [Bhat et al. 2024] and Build-A-Scene [Eldesokey and Wonka 2025], which support the rotation editing of existing objects. However, LooseControl lacks precise orientation control due to its depth-only bounding boxes, and Build-A-Scene often introduces artifacts via warped latent guidance. In contrast, our approach enables accurate, photorealistic geometric editing from just a single image.

## 3 Method

## 3.1 Overview

The overall architecture of BoxCtrl is illustrated in Fig. 3. Built upon a DiT backbone, our model utilizes pairs of source and target boxes as in-context visual prompting that enable consistent and precise control over translation, rotation, scaling, and composite edits within a single end-to-end framework. In the subsequent sections, we first detail the task definition and the design of our 3D-aware visual prompting mechanism. Then we introduce the details of our SFT and RL training. Finally, we introduce our pipeline for SFT and RL training dataset curation, which offers a scalable solution for future large-scale training. Task Definition. Given a source image $I_{s}$ , a pair of RGB 3D bounding boxes representing the source and target object poses, denoted as $B_{s}$ and $B_{t}$ , and a text instruction T describing the desired edit, our objective is to synthesize an edited image $I_{t}$ that reflects the transformation specified by $(B_{s}, B_{t}, T)$ while keeping all other elements in $I_{s}$ unchanged. The generation process can be formulated as:

$$
I _ {t} = f _ {\theta} (z _ {0} \mid I _ {s}, B _ {s}, B _ {t}, T),\tag{1}
$$

where $z_{0} \sim \mathcal{N}(0, I)$ denotes a sampled noise latent, and $f_{\theta}$ represents the diffusion transformer.

## 3.2 Visual Prompting

Orientation-aware 3D Bounding Box. Visual prompting provides intuitive and effective guidance for geometric editing. Existing works can be divided into two categories: detailed visual prompting [Alzayer et al. 2025; Chen et al. 2025; Cheng et al. 2025; Yenphraphai et al. 2024; Zhang et al. 2025a; Zhu et al. 2025] and abstract visual prompting [Chen et al. 2024; Li et al. 2025], as shown in Fig. 2. Detailed visual prompting obtains a reference image of the object after geometric transformation through 2D warping [Alzayer et al. 2025; Zhu et al. 2025], or 3D mesh reconstruction and rendering [Chen et al. 2025; Cheng et al. 2025; Yenphraphai et al. 2024; Zhang et al. 2025a], to guide the generation of edited images. However, such pixel-level guidance is fragile: 2D warping often distorts object geometry under large rotations, while 3D mesh-based prompting suffers from reconstruction errors. Abstract visual prompting is more robust, but existing forms are limited in representing 3D transformations. For example, a 2D bounding box[Chen et al. 2024] cannot express 3D transformations, while a 3D gray bounding box can describe object position and scale but still has ambiguity in representing orientation. Our goal is to integrate position, scale, and orientation into a single visual prompting without introducing redundant parameters, while ensuring that the prompting remains sufficiently discriminative across different editing configurations. To achieve this, we encode object orientation by colorizing the box surfaces. When the model observes the rotation of surfaces with consistent colors, it can infer the intended orientation change and apply the corresponding rotation to the object in the source image. This enables the only successful case of chair rotation. Building upon our proposed visual prompting mechanism, we implement a two-stage training framework. We first conduct SFT using our paired synthetic dataset, followed by an online RL stage trained on unpaired real-world data.

## 3.3 Supervised Fine-tuning

We perform SFT to adapt the model for geometric editing tasks. To achieve parameter-efficient fine-tuning, we inject Low-Rank Adaptation (LoRA) [Hu et al. 2022] weights into the attention projection layers and linear layers within the DiT blocks. During training, the model accepts a tuple input comprising the source image, source bounding box, target bounding box, and the text editing instruction. The network is optimized using the flow matching loss [Lipman et al. 2023].

![](images/5.jpg)  
Fig. 2. Comparison of visual prompting for geometric editing. We contrast 2D warping-based prompting and 3D mesh prompting with abstract visual prompting, including 2D bounding boxes, 3D gray bounding boxes, and our RGB 3D bounding boxes. The proposed RGB 3D bounding boxes produce notably more accurate geometric edits. Source Image and the 3D Mesh column (both prompting and result) are from Image Sculpting [Yenphraphai et al. 2024].

## 3.4 Reinforcement Learning

To enhance the model's generalization to real-world data, we employ an RL stage adapted from the DiffusionNFT [Zheng et al. 2026]. The training adheres to an iterative rollout-update cycle: the policy model generates rollouts, receives feedback from the reward model, and updates its parameters to maximize the expected reward. DiffusionNFT Preliminary. DiffusionNFT is a post-training reinforcement learning framework designed to optimize the generation process of diffusion models. Intuitively, the diffusion process "steers" a trajectory from noise to a clean image, and DiffusionNFT optimizes this steering velocity by pulling the model toward high-reward trajectories and pushing it away from low-reward ones. During fine-tuning, the active policy $\theta$ (e.g., a DiT) first generates context-conditioned samples $\{x_{0}^{k}\}_{k=1}^{K}$ to receive normalized rewards $r \in [0, 1]$ . By adding forward noise to $x_{0}$ , the intermediate state $x_{t}$ is constructed. At each state $x_{t}$ , DiffusionNFT optimizes the following weighted flow matching loss to encourage $v_{\theta}$ to follow high-reward paths while penalizing low-reward ones:

$$
\mathbb {E} _ {\boldsymbol {c}, \pi^ {\text { old }} (\boldsymbol {x} _ {0} | \boldsymbol {c}), t} \left[ r \| \boldsymbol {v} _ {\theta} ^ {+} (\boldsymbol {x} _ {t}, \boldsymbol {c}, t) - \boldsymbol {v} \| _ {2} ^ {2} + (1 - r) \| \boldsymbol {v} _ {\theta} ^ {-} (\boldsymbol {x} _ {t}, \boldsymbol {c}, t) - \boldsymbol {v} \| _ {2} ^ {2} \right],\tag{2}
$$

$$
\begin{array}{r l} & {\pmb {v} _ {\theta} ^ {+} (\pmb {x} _ {t}, \pmb {c}, t) := (1 - \beta) \pmb {v} ^ {\mathrm{old}} (\pmb {x} _ {t}, \pmb {c}, t) + \beta \pmb {v} _ {\theta} (\pmb {x} _ {t}, \pmb {c}, t),} \\ & {\pmb {v} _ {\theta} ^ {-} (\pmb {x} _ {t}, \pmb {c}, t) := (1 + \beta) \pmb {v} ^ {\mathrm{old}} (\pmb {x} _ {t}, \pmb {c}, t) - \beta \pmb {v} _ {\theta} (\pmb {x} _ {t}, \pmb {c}, t),} \end{array}
$$

where $v^{old}$ denotes the old policy, $v_{\theta}^{\pm}$ are the implicit positive and negative policies, v is the target velocity pointing to the generated sample $x_{0}$ , and $\beta$ controls the reinforcement strength. Our reward function is meticulously designed to balance geometric precision with visual quality, composed of three key components: (1) spatial alignment for translation and scaling, (2) orientation alignment for rotation, and (3) image fidelity for preserving visual details. Translation and Scaling Reward. The translation and scaling reward is defined using the Intersection over Union (IoU), which simultaneously captures both the position and size of the edited object. We then detect the bounding box of the object in the edited image using GroundingDINO [Liu et al. 2024], denoted as $B_{pred}$ . The reward is computed as the IoU between the predicted and target bounding boxes:

$$
r _ {\text { trans\_scale }} = \operatorname{IoU} (B _ {\text { pred }}, B _ {\text { tgt }}) = \frac {\operatorname{Area} (B _ {\text { pred }} \cap B _ {\text { tgt }})}{\operatorname{Area} (B _ {\text { pred }} \cup B _ {\text { tgt }})}.\tag{3}
$$

Rotation Reward. The rotation reward $r_{rot}$ is designed to enforce rotation angular precision. Let $\theta_{tgt}$ denote the target rotation angle specified by the editing instruction. We employ OrientAnything-v2 [Wang et al. 2025] to estimate the predicted rotation angle of the object in the input image and in the edited image, denoted as $\theta_{pred} \in [0^{\circ}, 360^{\circ}]$ . The reward is formulated as

$$
r _ {\mathrm{rot}} = 0. 5 + 0. 5 \cos (\theta_ {\mathrm{pred}} - \theta_ {\mathrm{tgt}}).\tag{4}
$$

Joint Reward Formulation. To ensure both geometric accuracy and visual fidelity, the joint reward is computed as a weighted sum of specific objectives:

$$
\begin{array}{r l} r (I _ {\text {pred}}, I _ {\text {src}}, T) & = \lambda_ {\text {sim}} r _ {\text {sim}} (I _ {\text {pred}}, I _ {\text {src}}) \\ & + \lambda_ {\text {ts}} r _ {\text {trans\_scale}} (I _ {\text {pred}}) \\ & + \lambda_ {\text {rot}} r _ {\text {rot}} (I _ {\text {pred}}), \end{array}\tag{5}
$$

where $I_{src}$ is the input image, $I_{pred}$ is the edited image, $\lambda_{sim}$ , $\lambda_{ts}$ , and $\lambda_{rot}$ are weighting coefficients for each reward component. The term $r_{sim}$ represents the image similarity reward, calculated via CLIP image similarity [Radford et al. 2021]. To ensure the stability of the RL optimization, we introduce a zero-reward fallback strategy to address detection failures. Specifically, generated samples that fail to meet predefined confidence thresholds are classified as invalid and strictly assigned a zero reward to penalize the policy. We empirically set the thresholds to 0.25 for GroundingDINO and 0.5 for OrientAnythingV2, which constrains the corresponding failure rates to approximately 1% and 8%, respectively.

## 3.5 Dataset Construction

We leverage a hybrid dataset comprising both synthetic and real-world data for the SFT and RL stages, respectively. A key advantage of our approach is that the data acquisition pipelines for both stages are highly scalable. SFT Dataset Curation. As shown in Tab. 1, there are very few geometric datasets containing fixed camera and scene settings, accurate 3D transformation parameters P, precise 3D bounding box annotations, and detailed editing instructions. Video-based datasets are often unsuitable because they inherently couple camera motion with object motion, making it difficult to obtain high-quality samples where only the object's spatial position, scale, or orientation changes while the background and camera remain fixed. To address this issue, we construct a dataset of 23,976 samples about 235 objects with precise transformation annotations using the public Kubric engine [Greff et al. 2022], built on top of Blender and the 3D scanned object dataset GSO [Downs et al. 2022]. Specifically, we filter out 235 visually clean and category-diverse objects from GSO. For each object, we fix the camera viewpoint, randomly choose an HDRI environment as background, and place the object in the scene. We then apply random transformations, including translation (range $[-0.5, 0.5]$ ), scaling (range $[0.3, 3.0]$ ), and rotation along the y-axis (range $[-180, 180]$ ), while adjusting the object to prevent unnatural object-ground penetration. Each transformation yields paired images together with corresponding bounding box images.

![](images/6.jpg)  
Fig. 3. Pipeline Overview. Our method processes instructions, source images, and box pairs into conditional tokens for geometric image editing. The model is trained via SFT followed by RL, utilizing a DiT-based policy optimized using GroundingDINO, OrientAnythingV2, and CLIP as geometry reward models. Key components include: (1) Visual Prompting: 2D-projected 3D boxes with RGB faces; (2) Tokenization: Concatenated sequence of text tokens [B, L, D] and visual tokens [B, 4N, D]; (3) Box Injection LoRA: Parallel LoRA integrated into QKV, output, and FFN layers; (4) Channel-biased PE: Modality-specific offsets to differentiate noise latent, image condition, source box and target box tokens.

To ensure diversity and efficiency, for each object we uniformly sample rotations every $30^{\circ}$ , and form ordered pairs as source and target images. During dataset composition, we control the number of samples per rotation angle to maintain a uniform distribution. Finally, we employ Gemini-2.5-Flash [Comanici et al. 2025] to generate textual captions for each object, resulting in a comprehensive paired dataset that includes the source image, source box, target image, target box, and corresponding edit instruction prompts. RL Dataset Curation. Our RL dataset comprises 1,164 unpaired editing samples. The base images are sourced from PIE-Bench [Ju et al. 2024] and Subjects200k [Tan et al. 2025], spanning diverse categories: humans (20%), animals (40%), and scenes (40%). We procedurally generate editing instructions encompassing translation, rotation, scaling, and composite transformations. Specifically, we utilize DetAny3D [Zhang et al. 2025b] to estimate the initial 3D bounding boxes of objects within the scene. By applying the instruction-specified transformations to these initial poses, we derive the target 3D bounding boxes. The two bounding boxes serve as the geometric conditioning for the model. Crucially, this pipeline obviates the need for ground-truth edited images, thereby enabling the effective utilization of unpaired real-world data during RL training.

Table 1. Comparison of geometric editing datasets. Our dataset is the most comprehensive geometric editing dataset to date, containing high-quality pairs with accurate 3D transformation parameters P, precise 3D bounding box annotations, and detailed editing instructions.

<table><tr><td>Dataset</td><td>Accurate P</td><td>3D Bboxes</td><td>Edit instruction</td></tr><tr><td>Obj3DIT [Michel et al. 2023]</td><td>√</td><td>✗</td><td>√</td></tr><tr><td>Magic Fixup [Alzayer et al. 2025]</td><td>✗</td><td>✗</td><td>✗</td></tr><tr><td>3D Fixup [Cheng et al. 2025]</td><td>✗</td><td>✗</td><td>✗</td></tr><tr><td>Nerual Assets [Wu et al. 2024]</td><td>√</td><td>√</td><td>✗</td></tr><tr><td>Blenderfusion [Chen et al. 2025]</td><td>√</td><td>√</td><td>✗</td></tr><tr><td>Ours</td><td>√</td><td>√</td><td>√</td></tr></table>

## 4 Experiments

## 4.1 Implementation Details

Initialized with FLUX.1-Kontext-dev [Labs et al. 2025], our model is trained on $512 \times 512$ images. We conduct SFT for 26K steps with LoRA rank 128 and $lr = 1 \times 10^{-4}$ , followed by RL for 60 epochs with LoRA rank 32 and $lr = 3 \times 10^{-4}$ . During inference, source boxes are detected via DetAnything3D [Zhang et al. 2025b], while target boxes are synthesized using random translation, scaling, rotation, or combinations thereof. For synthetic evaluation, we curate 100 unseen samples using the tools in Section 3.5. For real-world validation, we evaluate approximately 100 samples per editing task from public datasets [Ju et al. 2024; Tan et al. 2025; Yu et al. 2025]. Baselines. We compare our approach with state-of-the-art open-source models across three paradigms: instruction-based editing (FLUX.1-Kontext-dev [Labs et al. 2025], Qwen-Image-Edit [Wu et al. 2025]), visual prompting-based editing (Magic Fixup [Alzayer et al. 2025], FreeFine [Zhu et al. 2025]), and 3D-aware generation (LooseControl [Bhat et al. 2024], Build-A-Scene [Eldesokey and Wonka 2025]).

## 4.2 Evaluation Metrics

For evaluation on the synthetic dataset with ground-truth annotations and images, we assess the geometric editing performance from the following three aspects: \- Image Quality. We use standard image quality metrics, including PSNR, SSIM [Wang et al. 2004], and LPIPS [Zhang et al. 2018] to evaluate the overall image quality. \- Identity Preservation. We employ DINO-I [Caron et al. 2021] and CLIP-I [Radford et al. 2021] to measure the high-level semantic similarity between the edited objects and ground-truth, quantifying how well the object identity is preserved under geometric transformations. \- Geometric Accuracy. We utilize Grounding-SAM [Ren et al. 2024] to extract 2D masks from both the edited and ground-truth images, and compute the IoU between them to capture spatial alignment and measure the rotation accuracy (RotAcc) of the generated orientations relative to the targets using OrientAnything-V2 [Wang et al. 2025]. For evaluation on real-world data, we evaluate the geometric accuracy, detect the bounding box IoU via Grounding-DINO [Liu et al. 2024] to assess translation and scaling performance, and compute the rotation accuracy between the generated and target orientations using OrientAnything-V2 [Wang et al. 2025], and assess visual fidelity using CLIP-I and DINO-I. We also conducted a human evaluation, with details provided in the Supplementary Material S4.

## 4.3 Quantitative Evaluation

As shown in Tab. 2, FLUX-Kontext yields high similarity scores by trivially reconstructing the input, largely ignoring geometric instructions. Qwen-Image-Edit suffers from inaccurate spatial mapping due to text ambiguity. Although FreeFine and Magic Fixup demonstrate competitive performance in translation and scaling, they struggle significantly with complex rotation and composite tasks. Specifically, LooseControl lacks precise orientation control due to its depth-aware-only boxes. Meanwhile, Build-A-Scene introduces noticeable artifacts via warped latent guidance. Furthermore, both methods require inversion to process real images, causing an inherent editability-fidelity trade-off. In contrast, our method delivers precise translation, scaling, rotation, and composition editing in a unified framework, benefiting from our proposed 3D-aware visual prompting to explicitly represent geometric intentions.

## 4.4 Qualitative Evaluation

Fig. 4 presents qualitative comparisons across four geometric editing tasks. Our method demonstrates superior performance across all editing tasks. Specifically, for translation, FLUX-Kontext, Qwen-Image-Edit, and LooseControl show minimal object movement. Magic Fixup fails to produce harmonious edits because it improperly injects features from the reference image. FreeFine produces blurry images due to the separate processing of foreground and background, and Build-A-Scene introduces artifacts. In contrast, our method achieves precise translation while maintaining natural lighting and shadows, resulting in visually realistic outputs. In the scaling task, FLUX-Kontext, Qwen-Image-Edit, and LooseControl exhibit limited sensitivity to scale changes, resulting in insufficient magnification. While Magic Fixup, FreeFine, and Build-A-Scene can adhere to coarse edits, they often produce unrealistic backgrounds. In contrast, our method achieves precise scaling while maintaining the most natural object placement. For rotation, FLUX-Kontext and LooseControl often under-rotate objects, while Qwen-Image-Edit alters the surrounding scene, leading to spatial inconsistency. Magic Fixup, FreeFine, and Build-A-Scene introduce noticeable distortions and artifacts from warping. Our approach performs accurate rotations without unrealistic deformations. Finally, in compositional editing, only our BoxCtrl successfully controls position, scale, and orientation at the same time. FLUX-Kontext, Qwen-Image-Edit, and LooseControl struggle with instructions, while Magic Fixup, FreeFine, and Build-A-Scene fail to preserve object structure because of the limited capabilities of warping.

## 4.5 Ablation Study

Ablation on Condition Type. We ablate three conditions: (1) text-only, (2) RGB 3D bboxes only, and (3) RGB 3D bboxes + text (ours). As shown in Tab. 3 and Fig. 5, text-only inputs lack precise spatial control due to linguistic ambiguity, whereas RGB 3D bboxes enable reliable manipulation. With and without text yield similar performance, proving our RGB 3D bboxes visual prompting dominates generation. Ablation on Visual Prompting. We conducted an ablation study on the design of the visual prompting by comparing three configurations: (1) gray-scale source and target bboxes, (2) target-only RGB bboxes, and (3) RGB source and target bboxes (our final design). As shown in Tab. 4 and Fig. 6, compared to gray-scale bboxes, RGB bboxes help the model capture face correspondences and distinguish orientations more effectively, thereby reducing ambiguity during editing. Additionally, providing both source and target bboxes as in-context visual examples significantly improves editing accuracy compared to using only target bboxes. This enhancement arises from the model's ability to better learn relative transformations, enabling it to generalize bbox-based geometric changes to real images. Ablation on RL. To validate the effectiveness of RL, we conduct a comprehensive ablation study on both synthetic and real datasets. As shown in Tab. 5, Fig. 7, and Fig. 8, SFT alone is sufficient for the synthetic dataset; on the real dataset, the geometric precision of the SFT-only model degrades significantly. Here, the integration of RL effectively bridges the sim-to-real gap, yielding superior geometric editing precision.

Table 2. Comprehensive comparison on our benchmark. We evaluate our method against state-of-the-art image editing methods across four tasks. $\uparrow$ indicates higher is better. Bold and underline highlight the best and second-best results.

<table><tr><td rowspan="2">Method</td><td colspan="3">Translation</td><td colspan="3">Scaling</td><td colspan="3">Rotation</td><td colspan="4">Composite</td></tr><tr><td>IoU↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td><td>IoU↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td><td>Rot Acc ↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td><td>IoU↑</td><td>Rot Acc ↑</td><td>CLIP-I↑</td><td>DINO-I ↑</td></tr><tr><td>FLUX-Kontext</td><td>0.413</td><td>0.977</td><td>0.975</td><td>0.513</td><td>0.978</td><td>0.974</td><td>0.515</td><td>0.980</td><td>0.974</td><td>0.456</td><td>0.554</td><td>0.968</td><td>0.967</td></tr><tr><td>Qwen-Image-Edit</td><td>0.339</td><td>0.948</td><td>0.948</td><td>0.492</td><td>0.937</td><td>0.897</td><td>0.695</td><td>0.910</td><td>0.857</td><td>0.352</td><td>0.634</td><td>0.931</td><td>0.927</td></tr><tr><td>Magic Fixup</td><td>0.882</td><td>0.940</td><td>0.936</td><td>0.810</td><td>0.935</td><td>0.909</td><td>0.511</td><td>0.844</td><td>0.650</td><td>0.509</td><td>0.626</td><td>0.822</td><td>0.616</td></tr><tr><td>FreeFine</td><td>0.912</td><td>0.944</td><td>0.944</td><td>0.820</td><td>0.938</td><td>0.907</td><td>0.585</td><td>0.830</td><td>0.591</td><td>0.458</td><td>0.572</td><td>0.812</td><td>0.571</td></tr><tr><td>LooseControl</td><td>0.407</td><td>0.945</td><td>0.931</td><td>0.486</td><td>0.951</td><td>0.935</td><td>0.505</td><td>0.956</td><td>0.942</td><td>0.444</td><td>0.549</td><td>0.945</td><td>0.928</td></tr><tr><td>Build-A-Scene</td><td>0.821</td><td>0.867</td><td>0.822</td><td>0.774</td><td>0.846</td><td>0.727</td><td>0.614</td><td>0.755</td><td>0.471</td><td>0.534</td><td>0.641</td><td>0.731</td><td>0.448</td></tr><tr><td>Ours</td><td>0.889</td><td>0.957</td><td>0.970</td><td>0.816</td><td>0.957</td><td>0.951</td><td>0.899</td><td>0.901</td><td>0.815</td><td>0.682</td><td>0.841</td><td>0.894</td><td>0.814</td></tr></table>

Table 3. Ablation of different condition types on the synthetic dataset.

<table><tr><td>Setting</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>IoU↑</td><td>RotAcc↑</td><td>CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>text</td><td>22.588</td><td>0.901</td><td>0.148</td><td>0.30</td><td>0.641</td><td>0.913</td><td>0.924</td></tr><tr><td>bbox</td><td>26.379</td><td>0.921</td><td>0.087</td><td>0.88</td><td>0.861</td><td>0.941</td><td>0.956</td></tr><tr><td>bbox + text</td><td>26.317</td><td>0.920</td><td>0.087</td><td>0.88</td><td>0.879</td><td>0.944</td><td>0.956</td></tr></table>

Table 4. Ablation on visual prompting on the synthetic dataset.

<table><tr><td>Setting</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>IoU↑</td><td>RotAcc↑</td><td>CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>dual gray bboxes</td><td>25.139</td><td>0.914</td><td>0.103</td><td>0.80</td><td>0.624</td><td>0.928</td><td>0.947</td></tr><tr><td>single RGB bbox</td><td>25.859</td><td>0.917</td><td>0.097</td><td>0.84</td><td>0.752</td><td>0.935</td><td>0.952</td></tr><tr><td>dual RGB bboxes</td><td>26.317</td><td>0.920</td><td>0.087</td><td>0.88</td><td>0.879</td><td>0.944</td><td>0.956</td></tr></table>

Table 5. Ablation of RL on the synthetic and real datasets.

<table><tr><td colspan="8">Synthetic Dataset</td></tr><tr><td>Setting</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>IoU↑</td><td>RotAcc↑</td><td>CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>SFT</td><td>26.317</td><td>0.920</td><td>0.087</td><td>0.88</td><td>0.879</td><td>0.944</td><td>0.956</td></tr><tr><td>SFT+RL</td><td>25.881</td><td>0.918</td><td>0.099</td><td>0.87</td><td>0.850</td><td>0.942</td><td>0.952</td></tr><tr><td colspan="8">Real Dataset</td></tr><tr><td>Setting</td><td colspan="2">IoU↑</td><td colspan="2">RotAcc↑</td><td colspan="2">CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>SFT</td><td colspan="2">0.618</td><td colspan="2">0.752</td><td colspan="2">0.924</td><td>0.866</td></tr><tr><td>SFT+RL</td><td colspan="2">0.682</td><td colspan="2">0.841</td><td colspan="2">0.894</td><td>0.814</td></tr></table>

Ablation on Reward Function Component. To justify each component in our reward design, we conduct an ablation study across five settings: (1) SFT-only, (2) w/o rotation reward, (3) w/o translation/scaling reward, (4) w/o image similarity reward, and (5) the full joint reward. Quantitative (Tab. 6) and qualitative (Fig. 8) results confirm that RL-based fine-tuning consistently surpasses the SFT baseline, particularly in real-world generalization. Ablating individual geometric rewards leads to suboptimal performance in corresponding geometric metrics, whereas the joint strategy holistically boosts accuracy across all geometric dimensions. Furthermore, the image similarity reward proves essential for maintaining high visual fidelity and preserving fine-grained details.

Table 6. Ablation of reward function component on the real dataset.

<table><tr><td>Setting</td><td>IoU ↑</td><td>Rot Acc ↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td></tr><tr><td>SFT</td><td>0.618</td><td>0.752</td><td>0.924</td><td>0.866</td></tr><tr><td>w/o  $r_{\text{rot}}$ </td><td>0.803</td><td>0.605</td><td>0.924</td><td>0.882</td></tr><tr><td>w/o  $r_{\text{trans\_scale}}$ </td><td>0.609</td><td>0.881</td><td>0.884</td><td>0.778</td></tr><tr><td>w/o  $r_{\text{sim}}$ </td><td>0.696</td><td>0.917</td><td>0.879</td><td>0.752</td></tr><tr><td>Ours</td><td>0.682</td><td>0.841</td><td>0.894</td><td>0.814</td></tr></table>

## 4.6 Challenging scenes

As shown in Fig. 9, the proposed method demonstrates robustness across several challenging scenarios. It successfully maintains visual coherence under (a) large geometric transformations, (b) reflective surfaces, (c) complex illumination, and (d) accurately editing a specified object in crowded scene structures. Furthermore, the model naturally manages (e) occlusions by preserving physically plausible depth ordering and synthesizing hidden regions. Notably, it achieves zero-shot generalization to unseen (f) pitch and roll rotations, and seamlessly facilitates (g) multi-object editing via an iterative multi-round process.

## 5 Conclusion

In this paper, we introduced a novel 3D-aware visual prompting mechanism utilizing RGB 3D bounding boxes. This design unifies geometric transformations into a single framework, effectively disentangling spatial control from visual appearance. Building upon this mechanism, we devised a two-stage training paradigm. We first address data scarcity via a scalable synthetic pipeline for SFT, establishing fundamental editing capabilities. Subsequently, we bridge the synthetic-to-real domain gap through online RL on unpaired real-world data, guided by a comprehensive joint reward function. Extensive experiments demonstrate that the proposed framework delivers superior performance, successfully balancing precise geometric control with high-fidelity visual preservation.

## Acknowledgments

This work was substantially supported by the Innovation and Technology Fund (ITF) of the Innovation and Technology Commission (ITC) of the Hong Kong Special Administrative Region (HKSAR) Government [Project No. ITS/269/24FP].

## References

Hadi Alzayer, Zhihao Xia, Xuaner (Cecilia) Zhang, Eli Shechtman, Jia-Bin Huang, and Michael Gharbi. 2025. Magic Fixup: Streamlining Photo Editing by Watching Dynamic Videos. ACM Transactions on Graphics 44, 5, 1–25. Shariq Farooq Bhat, Niloy J. Mitra, and Peter Wonka. 2024. LOOSECONTROL: Lifting ControlNet for Generalized Depth Conditioning. In ACM Special Interest Group on Computer Graphics and Interactive Techniques. 1–11. Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, and Armand Joulin. 2021. Emerging Properties in Self-Supervised Vision Transformers. In IEEE/CVF International Conference on Computer Vision. 9650–9660. Jiacheng Chen, Ramin Mehran, Xuhui Jia, Saining Xie, and Sanghyun Woo. 2025. BlenderFusion: 3D-Grounded Visual Editing and Generative Compositing. In arXiv preprint arXiv:2506.17450. Xi Chen, Lianghua Huang, Yu Liu, Yujun Shen, Deli Zhao, and Hengshuang Zhao. 2024. AnyDoor: Zero-shot Object-level Image Customization. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 6593–6602. Yen-Chi Cheng, Krishna Kumar Singh, Jae Shin Yoon, Alexander Schwing, Liang-Yan Gui, Matheus Gadelha, Paul Guerrero, and Nanxuan Zhao. 2025. 3D-Fixup: Advancing Photo Editing with 3D Priors. In ACM Special Interest Group on Computer Graphics and Interactive Techniques. 1–10. Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. 2025. Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities. In arXiv preprint arXiv:2507.06261. Laura Downs, Anthony Francis, Nate Koenig, Brandon Kinman, Ryan Hickman, Krista Reymann, Thomas B. McHugh, and Vincent Vanhoucke. 2022. Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items. In IEEE International Conference on Robotics and Automation. 2553–2560. Abdelrahman Eldesokey and Peter Wonka. 2025. Build-A-Scene: Interactive 3D Layout Control for Diffusion-Based Image Generation. In International Conference on Learning Representations. 1–18.

Klaus Greff, Francois Belletti, Lucas Beyer, Carl Doersch, Yilun Du, Daniel Duckworth, David J. Fleet, Dan Gnanapragasam, Florian Golemo, Charles Herrmann, Thomas Kipf, Abhijit Kundu, Dmitry Lagun, Issam Laradji, Hsueh-Ti (Derek) Liu, Henning Meyer, Yishu Miao, Derek Nowrouzezahrai, Cengiz Oztireli, Etienne Pot, Noha Radwan, Daniel Rebain, Sara Sabour, Mehdi S. M. Sajjadi, Matan Sela, Vincent Sitzmann, Austin Stone, Deqing Sun, Suhani Vora, Ziyu Wang, Tianhao Wu, Kwang Moo Yi, Fangcheng Zhong, and Andrea Tagliasacchi. 2022. Kubric: A Scalable Dataset Generator. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 3749–3761. Edward J Hu, yelong shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations. 1–13. Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and Qiang Xu. 2024. PnP Inversion: Boosting Diffusion-based Editing with 3 Lines of Code. In International Conference on Learning Representations. 1–28. Juil Koo, Paul Guerrero, Chun-Hao P. Huang, Duygu Ceylan, and Minhyuk Sung. 2025. VideoHandles: Editing 3D Object Compositions in Videos Using Video Generative Priors. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 17692–17701. Nupur Kumari, Grace Su, Richard Zhang, Taesung Park, Eli Shechtman, and Jun-Yan Zhu. 2024. Customizing Text-to-Image Diffusion with Object Viewpoint Control. In ACM Special Interest Group on Computer Graphics and Interactive Techniques Asia. 1–13. Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, Sumith Kulal, Kyle Lacey, Yam Levi, Cheng Li, Dominik Lorenz, Jonas Müller, Dustin Podell, Robin Rombach, Harry Saini, Axel Sauer, and Luke Smith. 2025. FLUX. 1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space. In arXiv preprint arXiv:2506.15742. Yaowei Li, Lingen Li, Zhaoyang Zhang, Xiaoyu Li, Guangzhi Wang, Hongxiang Li, Xiaodong Cun, Ying Shan, and Yuexian Zou. 2025. BlobCtrl: Taming Controllable Blob for Element-level Image Editing. In ACM Special Interest Group on Computer Graphics and Interactive Techniques Asia. 1–12. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. 2023. Flow Matching for Generative Modeling. In International Conference on Learning Representations. 1–28. Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Qing Jiang, Chunyuan Li, Jianwei Yang, Hang Su, Jun Zhu, and Lei Zhang. 2024. Grounding DINO: Marrying DINO with Grounded Pre-training for Open-Set Object Detection. In European conference on computer vision. 38–55. Oscar Michel, Anand Bhattad, Eli VanderBilt, Ranjay Krishna, Aniruddha Kembhavi, and Tanmay Gupta. 2023. OBJECT 3DIT: Language-guided 3D-aware Image Editing. In Advances in Neural Information Processing Systems. 3497–3516. Yunhong Min, Daehyeon Choi, Kyeongmin Yeo, Jihyun Lee, and Minhyuk Sung. 2025. ORIGEN: Zero-Shot 3D Orientation Grounding in Text-to-Image Generation. In Advances in Neural Information Processing Systems. 151684-151717. Mohamed Omran, Dimitris Kalatzis, Jens Petersen, Amirhossein Habibian, and Auke Wiggers. 2025. Controllable 3D Placement of Objects with Scene-Aware Diffusion Models. In arXiv preprint arXiv:2506.21446. Karran Pandey, Paul Guerrero, Matheus Gadelha, Yannick Hold-Geoffroy, Karan Singh, and Niloy J. Mitra. 2024. Diffusion Handles Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7695–7704. Rishubh Parihar, Vaibhav Agrawal, Sachidanand VS, and Venkatesh Babu Radhakrishnan. 2025a. Compass Control: Multi Object Orientation Control for Text-to-Image Generation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2791–2801. Rishubh Parihar, Sachidanand VS, and R. Venkatesh Babu. 2025b. Zero-Shot Depth Aware Image Editing with Diffusion Models. In IEEE/CVF International Conference on Computer Vision. 15748–15759. Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. 2021. Learning Transferable Visual Models From Natural Language Supervision. In International Conference on Machine Learning. 8748–8763. Tianhe Ren, Shilong Liu, Ailing Zeng, Jing Lin, Kunchang Li, He Cao, Jiayu Chen, Xinyu Huang, Yukang Chen, Feng Yan, Zhaoyang Zeng, Hao Zhang, Feng Li, Jie Yang, Hongyang Li, Qing Jiang, and Lei Zhang. 2024. Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks. In arXiv preprint arXiv:2401.14159. Rahul Sajnani, Jeroen Vanbaar, Jie Min, Kapil D Katyal, and Srinath Sridhar. 2025. GeoDiffuser: Geometry-Based Image Editing with Diffusion Models. In IEEE/CVF Winter Conference on Applications of Computer Vision. 15748–15759. Zhenxiong Tan, Songhua Liu, Xingyi Yang, Qiaochu Xue, and Xinchao Wang. 2025. OminiControl: Minimal and Universal Control for Diffusion Transformer. In IEEE/CVF International Conference on Computer Vision. 14940–14950. Zhou Wang, A.C. Bovik, H.R. Sheikh, and E.P. Simoncelli. 2004. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing 13, 4 (2004), 600–612. Zehan Wang, Ziang Zhang, Jiayang Xu, Jialei Wang, Tianyu Pang, Chao Du, Hengshuang Zhao, and Zhou Zhao. 2025. Orient Anything V2: Unifying Orientation and Rotation Understanding. In Advances in Neural Information Processing Systems. 52622–52645. Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, Yuxiang Chen, Zecheng Tang, Zekai Zhang, Zhengyi Wang, An Yang, Bowen Yu, Chen Cheng, Dayiheng Liu, Deqing Li, Hang Zhang, Hao Meng, Hu Wei, Jingyuan Ni, Kai Chen, Kuan Cao, Liang Peng, Lin Qu, Minggang Wu, Peng Wang, Shuting Yu, Tingkun Wen, Wensen Feng, Xiaoxiao Xu, Yi Wang, Yichang Zhang, Yongqiang Zhu, Yujia Wu, Yuxuan Cai, and Zenan Liu. 2025. Qwen-Image Technical Report. In arXiv preprint arXiv:2508.02324. Ziyi Wu, Ÿulia Rubanova, Rishabh Kabra, Drew A. Hudson, Igor Gilitschenski, Yusuf Aytar, Sjoerd van Steenkiste, Kelsey R. Allen, and Thomas Kipf. 2024. Neural Assets: 3D-Aware Multi-Object Scene Synthesis with Image Diffusion Models. In Advances in Neural Information Processing Systems. 76289–76318. Jiraphon Yenphraphai, Xichen Pan, Sainan Liu, Daniele Panozzo, and Saining Xie. 2024. Image Sculpting: Precise Object Editing with 3D Geometry Control. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4241–4251. Xin Yu, Tianyu Wang, Soo Ye Kim, Paul Guerrero, Xi Chen, Qing Liu, Zhe Lin, and Xiaojuan Qi. 2025. ObjectMover: Generative Object Movement with Video Prior. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 17682–17691. Hanxue Zhang, Haoran Jiang, Qingsong Yao, Yanan Sun, Renrui Zhang, Hao Zhao, Hongyang Li, Hongzi Zhu, and Zetong Yang. 2025b. Detect Anything 3D in the Wild. In IEEE/CVF International Conference on Computer Vision. 5048–5059. Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. 2018. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 586–595. Zhiyuan Zhang, Dongdong Chen, and Jing Liao. 2025a. I2V3D: Controllable Image-to-video Generation with 3D Guidance. In IEEE/CVF International Conference on Computer Vision. 13360–13371. Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, and Ming-Yu Liu. 2026. DiffusionNFT: Online Diffusion Reinforcement with Forward Process. In International Conference on Learning Representations. 1–22. Hanshen Zhu, Zhen Zhu, Kaile Zhang, Yiming Gong, Yuliang Liu, and Xiang Bai. 2025. Training-free Geometric Image Editing on Diffusion Models. In IEEE/CVF International Conference on Computer Vision. 19130–19140.

Source  
Hint  
Flux-Kontext QwenImageEdit  
Magic Fixup  
FreeFine  
LooseControl  
Build-A-Scene  
Ours  
![](images/7.jpg)  
Fig. 4. Qualitative comparison with state-of-the-art image editing methods. We evaluate our approach against instruction-based baselines (FLUX-Kontext, Qwen-Image-Edit), visual prompting-based methods (FreeFine, Magic Fixup), and 3D-aware image generation methods (LooseControl, Build-A-Scene). The results span four categories: translation (Rows 1-2), scaling (Rows 3-4), rotation (Rows 5-6), and composite editing (Rows 7-8). Compared to baselines, our method demonstrates superior geometric precision and visual fidelity, particularly in complex scenarios. Source images are from the ObjectMover Benchmark [Yu et al. 2025].

![](images/8.jpg)

Src  
Src Box  
![](images/9.jpg)

![](images/10.jpg)

GT  
![](images/11.jpg)  
GT Box

![](images/12.jpg)

(A)  
![](images/13.jpg)

(B)  
![](images/14.jpg)

(C)  
![](images/15.jpg)  
Fig. 5. Qualitative comparison under different conditions. Left to right: source image, source RGB 3D bbox, ground truth, and ground truth RGB 3D bbox. Results are shown for: (A) text prompting only, (B) RGB 3D bbox only, and (C) RGB 3D bbox + text.

Src  
![](images/16.jpg)

(a)  
(b)  
![](images/17.jpg)  
(c)

GT  
![](images/18.jpg)

![](images/19.jpg)

![](images/20.jpg)

![](images/21.jpg)  
Fig. 6. Qualitative comparison under different visual prompting conditions. Cols (a-c): dual gray, single RGB, and dual RGB bboxes. Top rows: conditions with source (Src). Bottom: results with ground truth (GT).

Src  
![](images/22.jpg)

GT  
![](images/23.jpg)

SFT  
![](images/24.jpg)

SFT + RL  
![](images/25.jpg)  
Fig. 7. Qualitative comparison of SFT and SFT+RL on synthetic data. Left to right: source image, ground truth, SFT, and SFT+RL.

Src  
SFT  
![](images/26.jpg)

$\mathbf{w / o}$ $r_\mathrm{rot}$  
![](images/27.jpg)

$\mathbf{w / o}$ $r_{\mathrm{ts}}$  
w/o $r_{\mathrm{sim}}$  
![](images/28.jpg)

![](images/29.jpg)

Ours  
![](images/30.jpg)

![](images/31.jpg)  
"Turn left 150.0 degrees, shrink by a factor of 0.90, move left 0.10."

![](images/32.jpg)

![](images/33.jpg)

![](images/34.jpg)

![](images/35.jpg)

![](images/36.jpg)  
"Turn right 120.0 degrees, enlarge by a factor of 1.20, move left 0.10."

![](images/37.jpg)

Fig. 8. Qualitative comparison of reward settings. Left to right: source image, SFT only, w/o rotation, w/o translation & scaling, w/o image similarity, and ours (joint reward). Source images from PIE-Bench [Ju et al. 2024].

Source  
![](images/38.jpg)

Edit  
![](images/39.jpg)  
(a) Large geometric transformations

Source  
![](images/40.jpg)

![](images/41.jpg)  
(b) Reflective surfaces

Source  
Edit  
![](images/42.jpg)

![](images/43.jpg)

Source  
Edit  
![](images/44.jpg)

![](images/45.jpg)  
(d) Crowded scene structures

(c) Complex illumination  
Source  
Edit  
![](images/46.jpg)

![](images/47.jpg)

Source  
Edit  
![](images/48.jpg)  
Source

![](images/49.jpg)

![](images/50.jpg)

Edit  
(e) Occlusion  
![](images/51.jpg)

Source  
![](images/52.jpg)  
(f) Pitch and roll

Edit  
![](images/53.jpg)

![](images/54.jpg)

![](images/55.jpg)  
(g) Multi-object

![](images/56.jpg)

Fig. 9. Qualitative results in challenging scenarios. Our method demonstrates robustness in complex scenes, enabling precise geometric editing with high visual fidelity. Source images: (a)–(e) and (g) are from Object-Mover Benchmark [Yu et al. 2025]; the $1^{st}$ column of (f) is from PIE-bench [Ju et al. 2024]; and the $3^{rd}$ column of (f) is from Subject200K [Tan et al. 2025].