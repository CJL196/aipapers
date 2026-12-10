# 1. Bibliographic Information

## 1.1. Title
The paper’s central topic is **`3D semantic scene completion`** (`SSC`) under camera observation, guided by external **`geospatial priors`**. Specifically, it asks whether **`satellite imagery`** and **`OpenStreetMap`** (`OSM`) semantic maps can improve complete 3D geometry and semantic prediction beyond the visible field of view of an onboard camera. The title names the method **`GeoScene`**, which uses these geospatial sources as **`soft priors`** rather than strict ground-truth constraints.

## 1.2. Authors
The authors are:

* Meng Wang
* Shougao Zhang
* Wenzhe He
* Ruihui Li
* Nan Hu
* Zhuo Tang
* Kenli Li

  They are affiliated with the **College of Computer Science and Electronic Engineering, Hunan University, China**. The supplied metadata does not give detailed biographical backgrounds, but the author affiliation and the cited self-work indicate a research group active in computer vision, autonomous perception, and **`3D scene understanding`**. Several self-citations, such as `Wang et al. 2025b` (`VLScene`) and `Wang et al. 2025a` (`MixSSC`), suggest prior work in camera-based semantic scene completion and auxiliary guidance for 3D perception.

## 1.3. Journal/Conference
The supplied source is an **arXiv preprint**: `https://arxiv.org/abs/2608.03618`. The formatting and reference style resemble an AAAI/conference-style paper, but the provided metadata does not confirm official acceptance at a peer-reviewed conference or journal. Therefore, it should be treated as a preprint unless additional publication records indicate otherwise.

The arXiv venue is important for computer vision because it enables rapid dissemination, but it is not itself a peer-reviewed archival venue. The paper’s claims of state-of-the-art performance should therefore be evaluated against its experimental protocol and the possibility of benchmark-specific tuning.

## 1.4. Publication Year
The provided publication timestamp is:

`2026-08-04T13:08:14.000Z`

The paper itself describes retrieving satellite and OSM data on `27 January 2026`, so the work is contemporaneous with that geospatial-data snapshot.

## 1.5. Abstract
The abstract summarizes the following chain:

* Camera-based **`3D semantic scene completion`** is difficult because occlusions and limited fields of view leave large regions underconstrained.
* Satellite imagery gives wide-area context, but appearance alone may be structurally weak and unreliable due to spatial or temporal mismatch.
* The proposed method, **`GeoScene`**, jointly uses **`satellite imagery`** and structured **`OpenStreetMap`** cues as **`soft priors`**.
* It learns voxel-wise reliability weights for onboard observations and geospatial guidance.
* These weights control feature refinement in observed and unobserved regions.
* Experiments on **`SemanticKITTI`** and **`SSCBench-KITTI-360`** show improved geometric and semantic completion under the geospatial-prior-assisted setting, especially for large-scale static and geospatially structured classes.

## 1.6. Original Source Link
Original source: `https://arxiv.org/abs/2608.03618`

PDF link: `https://arxiv.org/pdf/2608.03618v1`

The paper is presented as an arXiv preprint with the title **`Geospatial-Prior Guidance for 3D Semantic Scene Completion`**.

---

# 2. Executive Summary

## 2.1. Background & Motivation

### 2.1.1. The core problem
A camera on a vehicle sees only a limited portion of the surrounding 3D world. Buildings, occluders, and the narrow field of view mean that many voxels—small 3D volume cells—receive little or no direct evidence. **`3D semantic scene completion`** (`SSC`) asks the model to infer not only visible geometry but also hidden or unobserved structure, such as roads behind a wall or the full extent of a building beyond the current camera view.

This matters for autonomous systems because planning and navigation require reasoning about **`observed`** and **`unobserved`** regions. A purely reactive camera perception system may complete nearby visible surfaces but fail to provide a globally coherent map of the environment.

### 2.1.2. Why prior work is insufficient
Recent monocular SSC methods have improved by using voxel transformers, tri-plane representations, cross-attention, object-centric reasoning, self-distillation, depth, motion, and other priors. However, the paper argues that these methods still derive context primarily from **`onboard observations`**. Stronger local reasoning cannot supply large-scale structural information outside the sensing range.

Satellite or overhead imagery is a natural complementary source because it sees wide-area layout. But the paper notes that satellite appearance alone may provide uncertain structural guidance. It can be affected by season, illumination, construction, outdated imagery, and spatial misalignment.

The key gap is therefore:

* Onboard cameras provide reliable local evidence where visible, but fail beyond visibility.
* Satellite imagery provides global context, but is weakly structural and potentially noisy.
* **`OpenStreetMap`** provides structured road and building layout, but is coarse, incomplete, and temporal.

  The paper’s motivating question is: **Can these geospatial sources be used as soft guidance rather than hard constraints?**

### 2.1.3. Entry point and innovative idea
The entry point is that geospatial information is **`complementary`** to onboard evidence:

* Street-view images are local, viewpoint-dependent, and precise for visible surfaces.
* Satellite and map data are wide-area, topology-aware, and relatively stable for static structures.

  The innovative idea is to learn **`voxel-wise reliability weights`** rather than simply concatenate satellite and map features into an SSC model. GeoScene estimates:

* an **`observation weight`** for onboard evidence, and
* a **`geospatial weight`** for satellite/OSM guidance.

  These weights are complementary: onboard evidence dominates where the camera sees well, while geospatial guidance helps where regions are occluded or unobserved.

The following figure summarizes the intended advantage: compared with prior SSC methods, GeoScene aims to produce more complete and semantically consistent reconstructions by combining observation and geospatial priors.

![Figure 1: GeoScene integrates geospatial priors to guide 3D semantic scene completion. Compared with previous SSC methods, GeoScene produces geometrically complete and semantically consistent reconstructions by leveraging both observation and geospatial priors.](images/1.jpg)
*该图像是图1，展示了GeoScene框架在3D语义场景补全中的效果对比。左侧为雷达图，显示GeoScene（Ours）在SemanticKITTI和KITTI-360数据集各类别上的mIoU表现优于OccFormer、CGFormer和SGFormer。右侧通过卫星图、OSM地图与不同方法（GeoFormer, CGFormer, GeoScene, Ground Truth）的语义分割结果进行直观对比，证明GeoScene能生成几何完整且语义一致的重建。*

## 2.2. Main Contributions / Findings

The paper states three main contributions:

1. **GeoScene framework**: jointly incorporates satellite imagery and structured OSM cues as soft priors for completing large-scale static structures beyond onboard visibility.
2. **Dual-Priors Weighted Classifier (`DPWC`)**: learns complementary observation and geospatial soft reliability weights.
3. **Weights-Guided Voxel Refiner (`WGVR`)**: performs adaptive voxel-level fusion using the learned weights.

   Empirically, the paper reports:

* On **`SemanticKITTI`** validation: `46.58% IoU`, `18.76% mIoU`, and `32.56% Geo-mIoU`.
* On **`SSCBench-KITTI-360`** test: `49.46% IoU`, `21.59% mIoU`, and `34.89% Geo-mIoU`.
* Largest improvements on geospatially structured static classes: road, sidewalk, building, vegetation, terrain, and related categories.
* In a controlled augmented-baseline comparison, GeoScene outperforms several baselines that receive the same geospatial priors through a lightweight feature-fusion layer.

  The main conclusion is that geospatial priors are most useful when they are **`softly weighted`**, **`spatially adaptive`**, and **`integrated at the voxel level`**, rather than treated as hard ground-truth-like supervision.

---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### 3.1.1. 3D Semantic Scene Completion
**`3D semantic scene completion`** is a dense volumetric perception task. Given partial observations—here, an onboard RGB image—the model predicts a complete 3D grid where each voxel has:

* an **`occupancy`** status: empty or occupied, and
* a **`semantic label`**: car, building, road, vegetation, person, etc.

  The term “completion” is important: the model must infer unseen or occluded regions, not only classify visible voxels.

A simple way to understand SSC is:

* The camera sees a small slice of the world.
* The model must imagine the rest of the scene in 3D.
* The imagined result must be both geometrically plausible and semantically correct.

### 3.1.2. Voxel grids and semantic labels
A **`voxel`** is the 3D equivalent of a pixel. The target space is discretized into a grid of size:

\$
N_X \times N_Y \times N_Z
\$

where:

* $N_X$ is the number of voxels along the forward/lateral x-axis,
* $N_Y$ is the number of voxels along the lateral y-axis,
* $N_Z$ is the number of voxels along the vertical z-axis.

  Each voxel is assigned one of the labels in:

\$
C = \{C_0, C_1, \ldots, C_M\}
\$

where:

* $C_0$ denotes empty space,
* $C_1, \ldots, C_M$ denote semantic classes such as car, road, building, etc.

  The ground-truth scene is:

\$
\hat{Y} \in C^{N_X \times N_Y \times N_Z}
\$

The model predicts a dense grid:

\$
Y = f_{\theta}(I, I_{\mathrm{sat}}, S_{\mathrm{osm}})
\$

where:

* $Y$ contains predicted class scores for all voxels,
* $f_{\theta}$ is the learned mapping with parameters $\theta$,
* $I$ is the onboard RGB image,
* $I_{\mathrm{sat}}$ is the corresponding satellite image,
* $S_{\mathrm{osm}}$ is the structured semantic map derived from OpenStreetMap.

  The final label at each voxel is obtained by selecting the highest-scoring class.

### 3.1.3. Onboard cameras, occlusion, and field-of-view limitation
A single camera has a limited frustum. Voxels behind buildings, outside the camera view, or occluded by foreground objects receive little direct evidence. This produces two failures:

* **`geometric incompleteness`**: missing road, building, or terrain structure.
* **`semantic instability`**: incorrect or fragmented class predictions.

  GeoScene addresses this by bringing in external context from above and from map data.

### 3.1.4. Satellite imagery as geospatial context
**`Satellite imagery`** is an overhead image. It can show roads, buildings, parking areas, vegetation, and other ground-plane layout. In this paper, satellite images are retrieved from the **`Mapbox`** service.

Satellite imagery is useful because it provides wide-area context. But it is not perfect:

* Its resolution may vary.
* Buildings may appear top-down while street views see side surfaces.
* Trees, shadows, seasonal changes, and construction can create mismatches.
* Temporal differences can make the satellite image inconsistent with the driving scene.

  Thus, the paper treats satellite features as **`soft guidance`**, not exact labels.

### 3.1.5. OpenStreetMap as structured map prior
**`OpenStreetMap`** is a community-maintained map database. It contains vector primitives such as roads and building footprints. In this paper, OSM data are queried through the **`Overpass`** interface and rasterized into a semantic map $S_{\mathrm{osm}}$.

OSM provides:

* road networks,
* building footprints,
* coarse semantic layout.

  However, OSM may be incomplete, outdated, or spatially misaligned. It is also mostly static and cannot reliably describe dynamic objects such as cars or people.

GeoScene therefore uses OSM mainly for **`static structure`**, especially roads and buildings.

### 3.1.6. Bird’s-eye view, alignment, and cross-view correspondence
A **`bird’s-eye view`** (`BEV`) is a top-down 2D projection of the 3D scene. Satellite and OSM data are naturally BEV-like, while the camera sees a perspective street view. For fusion to work, the system must align the vehicle-centered ground plane with the map/satellite coordinate frame.

The paper provides a coordinate transformation:

\$
\mathbf { p } _ { \mathrm { veh } } = \mathbf { R } ( - \theta_ { \mathrm { ego } } ) ( \mathbf { p } _ { \mathrm { map } } - \mathbf { p } _ { \mathrm { ego } } )
\$

where:

* $\mathbf { p } _ { \mathrm { veh } }$ is the coordinate in the vehicle-aligned ground plane,
* $\mathbf { p } _ { \mathrm { map } }$ is a satellite pixel or OSM primitive in a common metric map coordinate system,
* $\mathbf { p } _ { \mathrm { ego } }$ is the ego-vehicle position,
* $\theta_ { \mathrm { ego } }$ is the vehicle heading,
* $\mathbf { R } ( \cdot )$ is a 2D rotation matrix.

  This transformation translates map coordinates relative to the ego position and rotates them according to vehicle heading so that satellite and OSM crops are vehicle-aligned.

### 3.1.7. View transformation, LSS, and deformable cross-attention
Camera-based 3D perception needs to convert 2D image features into 3D voxel features. A common method is the **`Lift, Splat, Shoot`** (`LSS`) paradigm: predict a depth distribution, lift image features into 3D, then project them onto a voxel grid.

The paper also uses **`deformable cross-attention`**, a variant of attention that queries relevant spatial locations using learned offsets. A standard attention formulation, useful for understanding the role of cross-attention, is:

\$
\mathrm { Attention } ( Q , K , V ) = \operatorname { softmax } \left( \frac { Q K ^ { T } } { \sqrt { d _ { k } } } \right) V
\$

where:

* $Q$ is the query feature, representing what the voxel wants to retrieve,
* $K$ is the key feature, representing the searchable spatial locations in the image or map,
* $V$ is the value feature, representing the actual information retrieved from those locations,
* $d_k$ is the key dimension,
* $\operatorname{softmax}$ normalizes attention weights.

  Deformable cross-attention does not attend to all locations uniformly; it uses a sparse set of learned sampling points. In GeoScene, query proposals $\mathcal{P}$ are used to query satellite features $F_{\mathrm{geo}}$, allowing observation voxels to incorporate geospatial context.

### 3.1.8. Sparse encoders
Dense 3D voxel grids are memory-heavy. A **`sparse encoder`** processes only non-empty or active voxels, reducing computation. GeoScene uses a sparse encoder to efficiently encode observation voxels after view transformation.

### 3.1.9. Soft reliability weights
A **`reliability weight`** controls how much a feature contributes to prediction. In GeoScene:

* $W_{\mathrm{obs}}$ indicates how reliable the onboard observation is at a voxel.
* $W_{\mathrm{geo}}$ indicates how useful geospatial guidance is at that voxel.

  The weights are **`soft`** because they are continuous values, not binary constraints. They represent relative reliability, not calibrated probabilities.

## 3.2. Previous Works

### 3.2.1. Monocular SSC methods
The paper reviews monocular SSC progress:

* `MonoScene` predicts 3D semantics from a single image and introduces direct volumetric prediction.
* `VoxFormer` uses sparse voxel transformers.
* `OccFormer`, `Symphonize`, `H2GFormer`, `CGFormer`, `VLScene`, `SGFormer`, and `Ocean` improve feature aggregation, contextual reasoning, and efficiency.
* Object-centric feature learning organizes representations around scene entities.

  These methods are strong but remain mostly grounded in onboard observations. They do not explicitly exploit large-scale road-building structure outside visible range.

### 3.2.2. Satellite and overhead-assisted SSC
Recent studies incorporate overhead or satellite imagery into 3D perception:

* `SA-Occ` uses satellite features for 3D prediction.
* `SG-Former` performs satellite-ground fusion for SSC.

  The paper notes that overhead appearance alone can be uncertain. GeoScene’s difference is that it combines satellite appearance with structured OSM semantics and learns adaptive weights.

### 3.2.3. Cross-view geospatial perception
Earlier cross-view work established ground-to-satellite retrieval and pose-aware alignment. BEV-based approaches supported dense satellite-street reasoning for segmentation and map reconstruction. GeoScene builds on this by using geospatial context for volumetric completion, not only 2D localization or segmentation.

## 3.3. Technological Evolution
The field has evolved roughly as follows:

1. **Volumetric prediction from depth/LiDAR**: early SSC reconstructed scenes from depth or point clouds.
2. **Monocular RGB SSC**: methods such as `MonoScene` reduced sensor dependence by learning from camera images.
3. **Transformer-based voxel reasoning**: `VoxFormer`, `OccFormer`, `Symphonize`, and `CGFormer` improved context aggregation.
4. **Auxiliary priors**: depth, motion, semantics, and language guidance were added.
5. **Overhead/geospatial priors**: satellite and map data entered 3D perception.
6. **Adaptive geospatial fusion**: GeoScene adds learned voxel-level reliability weighting between onboard and external sources.

   GeoScene fits into the emerging line of **`geospatially assisted autonomous perception`**, where the goal is not merely to see farther, but to reason globally using map-like priors.

## 3.4. Differentiation Analysis
Compared with related work:

* Unlike standard monocular SSC, GeoScene does not rely solely on onboard features.
* Unlike satellite-only occupancy methods, GeoScene uses structured OSM cues.
* Unlike hard-map fusion, GeoScene treats map and satellite information as **`soft priors`**.
* Unlike simple concatenation or attention fusion, it learns two complementary reliability fields: observation and geospatial.
* Unlike methods that only improve local object-level reasoning, GeoScene targets large-scale static structure beyond visibility.

  The central differentiator is **`weighted adaptive voxel refinement`**: the model learns where to trust the camera and where to trust geospatial guidance.

---

# 4. Methodology

## 4.1. Principles
GeoScene’s core principle is **`reliability-aware complementary fusion`**.

The intuition is:

* If a voxel is clearly observed by the onboard camera, its prediction should mainly depend on local visual evidence.
* If a voxel is unobserved, occluded, or weakly observed, geospatial priors can provide plausible road or building structure.
* If geospatial priors are noisy or misaligned, their influence should be reduced.
* The decision should be voxel-wise and learned, not fixed by hand.

  This is formalized through:

* a **`Geo-Aware View Transformation`**, which lifts observation and geospatial features into 3D,
* a **`Dual-Priors Weighted Classifier`**, which estimates $W_{\mathrm{obs}}$ and $W_{\mathrm{geo}}$,
* a **`Weights-Guided Voxel Refiner`**, which adaptively fuses voxel features.

  The following figure shows the overall framework:

  ![Figure 2: The GeoScene framework for geospatially guided 3D semantic scene completion.](images/2.jpg)
  *该图像是Figure 2，展示了GeoScene框架的示意图，用于地理空间引导的3D语义场景补全。框架结合了车载相机图像、深度图、GPS&IMU数据以及OpenStreetMap和卫星图像，通过图像编码器、Geo编码器和双先验加权分类器等模块，利用观测先验和地理空间先验生成3D特征，最终通过SSC和BEV头进行补全。*

## 4.2. Problem Setup, Inputs, and Output
Given:

* an onboard RGB image $I$,
* a spatially corresponding satellite image $I_{\mathrm{sat}}$,
* a structured semantic map $S_{\mathrm{osm}}$ from OSM,

  GeoScene predicts a complete 3D semantic occupancy grid.

The target space is discretized into a voxel grid of size:

\$
N_X \times N_Y \times N_Z
\$

The label set is:

\$
C = \{C_0, C_1, \ldots, C_M\}
\$

where:

* $C_0$ is empty space,
* $C_1,\ldots,C_M$ are $M$ semantic classes.

  The ground-truth scene is:

\$
\hat{Y} \in C^{N_X \times N_Y \times N_Z}
\$

The learned mapping is:

\$
Y = f_{\theta}(I, I_{\mathrm{sat}}, S_{\mathrm{osm}})
\$

where:

* $Y$ contains predicted class scores for all voxels,
* $\theta$ are the model parameters.

  The final semantic occupancy grid is obtained by choosing the highest-scoring label at each voxel.

## 4.3. Overall Feature Flow
The pipeline proceeds as follows.

1. **Image encoding**  
   The onboard RGB image is fed into an image feature extractor to obtain 2D observation features $F_{\mathrm{obs}}$.

2. **Geospatial encoding**  
   The satellite image and structured semantic masks are processed by a geospatial encoder to obtain 2D geospatial features $F_{\mathrm{geo}}$.

3. **Depth and proposal generation**  
   An off-the-shelf depth estimator predicts a depth map $D$ from the driving image. Visible surface voxels are identified and used as query proposals $\mathcal{P}$.

4. **Geo-aware view transformation**  
   $F_{\mathrm{obs}}$, $F_{\mathrm{geo}}$, $D$, and $\mathcal{P}$ are fused and transformed into 3D voxel features $V_{\mathrm{obs}}$.

5. **Sparse encoding**  
   A sparse encoder processes $V_{\mathrm{obs}}$ efficiently.

6. **Geospatial lifting**  
   After geometric alignment, 2D geospatial features are lifted into BEV space and expanded vertically to obtain geospatial voxel features $V_{\mathrm{geo}}$.

7. **Dual-prior weighting**  
   The query proposals $\mathcal{P}$ and OSM map $S_{\mathrm{osm}}$ are passed into the Dual-Priors Weighted Classifier, which estimates $W_{\mathrm{obs}}$ and $W_{\mathrm{geo}}$.

8. **Weight-guided refinement**  
   The weights and voxel features are integrated by the Weights-Guided Voxel Refiner to produce refined features $V_{\mathrm{fine}}$.

9. **Dense prediction**  
   $V_{\mathrm{fine}}$ is upsampled and linearly projected to produce dense semantic voxel predictions $Y$.

The detailed architecture figure below illustrates the three core modules: Geo-Aware View Transformation, Dual-Priors Weighted Classifier, and Weights-Guided Voxel Refiner.

![Figure 4: Detailed architecture of GeoScene. (a) Geo-Aware View Transformation projects observation and geospatial features into the voxel representation. (b) The Dual-Priors Weighted Classifier learns separate soft reliability fields for observation and geospatial cues. (c) The Weights-Guided Voxel Refiner uses these fields to refine and fuse the two feature streams.](images/4.jpg)
*该图像是GeoScene模型的详细架构示意图（图4）。包含三个主要部分：(a) Geo-Aware View Transformation，将观察和地理空间特征投影为体素表示；(b) Dual-Priors Weighted Classifier，为观察和地理空间线索学习独立的软可靠性场；(c) Weights-Guided Voxel Refiner，利用这些场来优化和融合两个特征流，最终输出精细化的3D体素。*

## 4.4. Geo-Aware View Transformation
The view-transformation module constructs an observation voxel volume:

\$
V_{obs} \in R^{X \times Y \times Z \times C}
\$

where:

* $X$, $Y$, $Z$ are spatial dimensions,
* $C$ is the feature dimension.

  The inputs are:

* observation features $F_{obs}$,
* geospatial features $F_{geo}$,
* depth map $D$,
* query proposals $\mathcal{P}$.

  The process is:

1. **Depth-distribution lifting**  
   Following LSS, the system estimates a depth distribution and combines it with $F_{obs}$ to construct 3D features $F_{3d}$.

2. **Voxel projection**  
   $F_{3d}$ is projected onto the voxel grid to obtain $V_{obs}$.

3. **Geospatial cross-attention**  
   The proposals $\mathcal{P}$ are used as queries in deformable cross-attention over $F_{geo}$. This allows each observation voxel to attend to relevant satellite features.

4. **Sparse encoding**  
   $V_{obs}$ is processed by a sparse encoder to encode non-empty voxels efficiently.

This module is important because it creates a 3D representation that already contains a mixture of street-view evidence and overhead context, while still preserving the camera-derived geometry.

## 4.5. Dual-Priors Weighted Classifier
The **`Dual-Priors Weighted Classifier`** (`DPWC`) estimates two complementary volumetric weight fields:

* an observation weight $W_{\mathrm{obs}}$,
* a geospatial weight $W_{\mathrm{geo}}$.

  It uses:

* voxel proposals $\mathcal{P} \in R^{X \times Y \times Z}$,
* the 2D semantic prior $S_{osm}$.

  The observation weight characterizes the strength of onboard evidence. The geospatial weight controls the contribution of structured spatial cues.

### 4.5.1. Observation Weight
The observation branch derives voxel-wise reliability from local spatial cues encoded in the query proposals $\mathcal{P}$. A lightweight 3D CNN predicts:

\$
W _ {\mathrm { obs } } = \sigma (\phi (\mathcal { P }))
\$

where:

* $W_{\mathrm{obs}}$ is the observation reliability map,
* $\mathcal{P}$ is the set of visible-surface query proposals,
* $\phi(\cdot)$ is a convolutional projection,
* $\sigma(\cdot)$ is the sigmoid function, mapping values into $(0,1)$.

  This weight reflects the relative strength of visible geometric evidence at each voxel.

### 4.5.2. Geospatial Weight
The geospatial branch combines local occupancy density with structured OSM priors.

First, local density is computed as:

\$
\text { Density } = \text { AvgConv3D } (\mathcal { P })
\$

where:

* $\text{AvgConv3D}$ is a 3D average-convolution operation,
* $\mathcal{P}$ is the proposal volume.

  The OSM map $S_{osm}$ is encoded and lifted into 3D to provide static cues such as road and building layouts. Let $E_{osm}$ denote the lifted OSM features. The density, $E_{osm}$, and $W_{obs}$ are fused by a learnable projection $\psi(\cdot)$ to predict:

\$
U _ {\mathrm { base } } = \sigma (\psi ([ \mathrm { Density } , E _ {\mathrm { osm } } , W _ {\mathrm { obs } } ]))
\$

where:

* $U_{\mathrm{base}}$ is the base geospatial weight,
* $[ \mathrm{Density}, E_{\mathrm{osm}}, W_{\mathrm{obs}} ]$ denotes concatenation,
* $\psi(\cdot)$ is a learnable projection,
* $\sigma(\cdot)$ is the sigmoid function.

  An unobserved-region factor is then applied:

\$
U_{factor} = 1 - W_{obs}
\$

This suppresses redundant geospatial guidance in well-observed regions.

Class-aware scaling emphasizes geospatially informative categories:

\$
\widetilde {W} _ {\mathrm { geo } } = U _ {\text { factor } } \odot U _ {\text { base } } \odot (r   M _ {\mathrm { rb } } + o   M _ {\text { oth } })
\$

where:

* $\widetilde{W}_{\mathrm{geo}}$ is the preliminary geospatial weight,
* $U_{\text{factor}} = 1 - W_{\mathrm{obs}}$,
* $U_{\text{base}}$ is the base geospatial weight,
* $\odot$ denotes element-wise multiplication,
* $M_{\mathrm{rb}}$ is the binary mask for road and building cells derived from $S_{\mathrm{osm}}$,
* $M_{\text{oth}} = 1 - M_{\mathrm{rb}}$ is the mask for other cells,
* $r$ and $o$ are scaling coefficients.

  This design says:

* Geospatial priors should be stronger where the camera sees poorly.
* Road and building regions should receive extra geospatial emphasis.
* Other regions should still be allowed some guidance, but with lower or different weighting.

  The paper’s default settings are:

\$
r = 1.5,\quad o = 1.0
\$

### 4.5.3. Complementary Alignment
To balance the two weight fields, GeoScene normalizes and aligns them within their respective spatial domains.

First, binary masks are defined as:

\$
M _ {\mathrm { obs } } = \mathbb { I } [ \mathcal { P } > 0 ], \qquad M _ {\mathrm { geo } } = \mathbf { 1 } - M _ {\mathrm { obs } }
\$

where:

* $M_{\mathrm{obs}}$ marks observed voxels,
* $\mathbb{I}[\cdot]$ is the indicator function,
* $M_{\mathrm{geo}}$ marks unobserved or weakly observed voxels,
* $\mathbf{1}$ is an all-ones mask.

  The alignment operation is:

\$
(W _ {\mathrm { obs } } , W _ {\mathrm { geo } } ) \leftarrow \operatorname { Align } (W _ {\mathrm { obs } } , \widetilde { W } _ {\mathrm { geo } } ; M _ {\mathrm { obs } } , M _ {\mathrm { geo } })
\$

where:

* $\operatorname{Align}$ is the complementary alignment operation,
* $\widetilde{W}_{\mathrm{geo}}$ is the preliminary geospatial weight,
* $W_{\mathrm{obs}}$ and $W_{\mathrm{geo}}$ are the aligned outputs.

  The paper describes alignment as performing three operations:

1. match peak magnitudes of $W_{\mathrm{obs}}$ within $M_{\mathrm{obs}}$ and $\widetilde{W}_{\mathrm{geo}}$ within $M_{\mathrm{geo}}$,
2. adjust joint statistics toward a target mean,
3. clamp values to `[0,1]`.

   This promotes complementary allocation:

* onboard evidence dominates well-observed voxels,
* geospatial guidance supports unobserved or occluded regions.

  The weights represent **`relative reliability`**, not calibrated probabilities.

## 4.6. Weights-Guided Voxel Refiner
The **`Weights-Guided Voxel Refiner`** (`WGVR`) uses $W_{\mathrm{obs}}$ and $W_{\mathrm{geo}}$ to adaptively refine voxel features.

It contains:

* an observation-oriented branch preserving onboard evidence,
* a geospatial-oriented branch introducing structural context,
* a weight-guided fusion stage,
* a global 3D harmonization stage.

  The satellite feature map is first broadcast along the vertical $Z$ dimension to form the geospatial voxel representation:

\$
V_{geo}
\$

The refiner receives:

* $V_{obs}$,
* $V_{geo}$,
* $W_{obs}$,
* $W_{geo}$.

### 4.6.1. Observation-Oriented Branch
The observation branch processes $V_{obs}$ using two stacked $3 \times 3 \times 3$ convolutional blocks, denoted $\mathrm{P}_{\mathrm{obs}}(\cdot)$:

\$
\overline { { V } } _ { \mathrm { obs } } = \mathrm { P } _ { \mathrm { obs } } (V _ { \mathrm { obs }})
\$

where:

* $V_{\mathrm{obs}}$ is the observation voxel feature,
* $\mathrm{P}_{\mathrm{obs}}$ is the observation processing block,
* $\overline{V}_{\mathrm{obs}}$ preserves fine-grained geometric evidence from the street view.

  This branch is designed to avoid over-smoothing locally reliable camera evidence.

### 4.6.2. Geospatial-Oriented Branch
The geospatial branch aggregates street-view and satellite features using $5 \times 5 \times 5$ and $3 \times 3 \times 3$ convolutional blocks, collectively denoted $\mathrm{P}_{\mathrm{geo}}(\cdot)$:

\$
\overline { { V } } _ { \text { geo } } = \mathrm { P } _ { \text { geo } } \big ([ V _ { \text { geo } } , V _ { \text { obs } } ] \big)
\$

where:

* $V_{\mathrm{geo}}$ is the geospatial voxel feature,
* $V_{\mathrm{obs}}$ is the observation voxel feature,
* $[V_{\mathrm{geo}}, V_{\mathrm{obs}}]$ is concatenation,
* $\mathrm{P}_{\mathrm{geo}}$ is the geospatial processing block,
* $\overline{V}_{\mathrm{geo}}$ provides geospatially enriched representations for spatial continuity in unobserved regions.

  The larger $5 \times 5 \times 5$ kernel is intended to capture broader structural context.

### 4.6.3. Weight-Guided Fusion
The two branches are combined according to their learned soft reliability weights:

\$
V _ { \mathrm { w } } = W _ { \mathrm { obs } } \odot \overline { { V } } _ { \mathrm { obs } } + W _ { \mathrm { geo } } \odot \overline { { V } } _ { \mathrm { geo } }
\$

where:

* $V_{\mathrm{w}}$ is the directly weighted fusion output,
* $\odot$ is element-wise multiplication,
* $W_{\mathrm{obs}}$ weights the observation branch,
* $W_{\mathrm{geo}}$ weights the geospatial branch.

  A lightweight 3D fusion block further refines $V_w$ to harmonize the two feature sources.

To reduce scale imbalance between the two weights, GeoScene computes a normalized fusion:

\$
\begin{array}{l}
W _ {\mathrm { sum } } = W _ {\mathrm { obs } } + W _ {\mathrm { geo } }, \\
\overline { { W } } _ {\mathrm { obs } } = \frac { W _ {\mathrm { obs } } } { W _ {\mathrm { sum } } }, \qquad \overline { { W } } _ {\mathrm { geo } } = \frac { W _ {\mathrm { geo } } } { W _ {\mathrm { sum } } }.
\end{array}
\$

where:

* $W_{\mathrm{sum}}$ is the element-wise sum of the two weights,
* $\overline{W}_{\mathrm{obs}}$ is the normalized observation weight,
* $\overline{W}_{\mathrm{geo}}$ is the normalized geospatial weight.

  The normalized blend is:

\$
V _ { \mathrm { norm } } = \overline { { W } } _ { \mathrm { obs } } \odot V _ { \mathrm { obs } } + \overline { { W } } _ { \mathrm { geo } } \odot V _ { \mathrm { geo } }
\$

where:

* $V_{\mathrm{norm}}$ is the normalized fusion output,
* $V_{\mathrm{obs}}$ and $V_{\mathrm{geo}}$ are the original voxel feature streams.

  Finally, the two fusion outputs are combined using a fixed coefficient $\alpha$, followed by a global 3D harmonizer $t(\cdot)$:

\$
V _ { \mathrm { fine } } = t (\alpha V _ { \mathrm { w } } + (1 - \alpha) V _ { \mathrm { norm } })
\$

where:

* $V_{\mathrm{fine}}$ is the refined feature volume,
* $\alpha$ balances the directly weighted fusion and the normalized fusion,
* $t(\cdot)$ is the global 3D harmonizer promoting spatial and semantic consistency.

  The default value is:

\$
\alpha = 0.7
\$

This gives greater emphasis to $V_w$, while still retaining a contribution from $V_{norm}$.

## 4.7. Geospatial BEV Projection
To provide stable supervision for the geospatial branch, GeoScene derives a BEV semantic map from the 3D occupancy labels $\hat{Y}$.

Because static structures are more reliable in overhead views than transient objects, the projection suppresses dynamic categories and emphasizes geospatially stable geometry.

The BEV target is:

\$
\hat{\mathrm{B}} \in \mathcal{C}^{X \times Y}
\$

It is constructed by scanning each vertical column `(x,y)` within a valid height range and selecting the static class with highest priority.

The priority order includes:

1. tall structures: buildings, vegetation, trunks;
2. mid-level elements: fences, poles, signs;
3. ground-level classes: roads, sidewalks, terrain.

   A lightweight BEV head predicts a semantic map $\mathrm{B}$ from geospatial features $F_{\mathrm{geo}}$, supervised by:

\$
\mathcal { L } _ { \mathrm { bev } } = \mathrm { CE } (\mathrm { B } , \hat { \mathrm { B } })
\$

where:

* $\mathcal{L}_{\mathrm{bev}}$ is the BEV auxiliary loss,
* $\mathrm{B}$ is the predicted BEV map,
* $\hat{\mathrm{B}}$ is the constructed ground-truth BEV target,
* $\mathrm{CE}$ is cross-entropy loss.

  This auxiliary objective encourages spatial consistency between 3D voxel reasoning and geospatial semantics.

Importantly, OSM priors are used only to model static scene structure. The suppression of dynamic categories is restricted to the geospatial branch. Dynamic classes remain inferred from onboard observations.

The following figure illustrates the geospatial BEV projection concept:

![该图像是论文 GeoScene 中的地理空间鸟瞰图（BEV）投影示意图。图中洋红色区域代表道路网络（呈十字路口状），绿色区域代表植被，深紫色及块状区域代表建筑物。这是利用 OpenStreetMap 等地理先验信息生成的语义地图，旨在为 3D 语义场景补全提供大范围的结构与语义指导。](images/5.jpg)
*该图像是论文 GeoScene 中的地理空间鸟瞰图（BEV）投影示意图。图中洋红色区域代表道路网络（呈十字路口状），绿色区域代表植被，深紫色及块状区域代表建筑物。这是利用 OpenStreetMap 等地理先验信息生成的语义地图，旨在为 3D 语义场景补全提供大范围的结构与语义指导。*

## 4.8. Training Loss
GeoScene uses the scene-class affinity loss from `MonoScene` to optimize precision, recall, and specificity concurrently. The semantic scene completion loss is:

\$
\mathcal { L } _ { s s c } = \lambda_ { s } \mathcal { L } _ { s c a l } ^ { s e m } + \lambda_ { g } \mathcal { L } _ { s c a l } ^ { g e o } + \lambda_ { c e } \mathcal { L } _ { c e } + \lambda_ { d } \mathcal { L } _ { d }
\$

where:

* $\mathcal{L}_{ssc}$ is the SSC training loss,
* $\mathcal{L}_{scal}^{sem}$ is the semantic scene-class affinity loss,
* $\mathcal{L}_{scal}^{geo}$ is the geometric scene-class affinity loss,
* $\mathcal{L}_{ce}$ is a cross-entropy loss,
* $\mathcal{L}_{d}$ is a Dice-type loss,
* $\lambda_s$, $\lambda_g$, $\lambda_{ce}$, and $\lambda_d$ are loss weights.

  The paper sets:

\$
\lambda_s = 1,\quad \lambda_g = 1,\quad \lambda_{ce} = 3,\quad \lambda_d = 1
\$

The overall training loss includes BEV supervision:

\$
\mathcal { L } = \mathcal { L } _ { s s c } + \lambda_ { b e v } \mathcal { L } _ { b e v }
\$

where:

* $\mathcal{L}$ is the total loss,
* $\lambda_{bev}$ controls BEV supervision strength.

  The default setting is:

\$
\lambda_{bev} = 1.5
\$

---

# 5. Experimental Setup

## 5.1. Datasets
The paper evaluates on two outdoor SSC benchmarks.

### 5.1.1. SemanticKITTI
**`SemanticKITTI`** contains 20 semantic classes and provides 10 training, 1 validation, and 11 test sequences. It is a widely used LiDAR semantic scene understanding dataset adapted for SSC.

Because GPS information is unavailable for the official test split, the authors train on GPS-available sequences, excluding sequence 03, and report results on the validation set.

This choice is necessary because GeoScene requires vehicle pose to align satellite and OSM crops. However, it means the reported SemanticKITTI result is validation-based, not official test-based.

### 5.1.2. SSCBench-KITTI-360
**`SSCBench-KITTI-360`** contains 19 semantic classes with 7 training, 1 validation, and 1 test sequence. The authors follow the official split and report results on the test set.

This benchmark provides a more direct held-out evaluation under the paper’s protocol.

## 5.2. Geospatial Data Acquisition and Alignment
Satellite imagery is retrieved from the **`Mapbox`** service. OSM vector primitives are queried through the **`Overpass`** interface on `27 January 2026`. Mapbox access uses a standard free-tier token.

For each frame:

* the benchmark GPS/IMU pose defines an ego-centered region of $51.2\,m \times 51.2\,m$,
* the satellite crop and rasterized OSM map are resized to $512 \times 512$ pixels,
* the processed ground-plane resolution is $0.1\,m$ per pixel,
* GPS coordinates are converted into a common metric map frame,
* coordinates are translated relative to ego position and rotated according to recorded heading.

  The coordinate transform is:

\$
\mathbf { p } _ { \mathrm { veh } } = \mathbf { R } ( - \theta_ { \mathrm { ego } } ) ( \mathbf { p } _ { \mathrm { map } } - \mathbf { p } _ { \mathrm { ego } } )
\$

where:

* $\mathbf { p } _ { \mathrm { veh } }$ is the vehicle-aligned coordinate,
* $\mathbf { p } _ { \mathrm { map } }$ is the map coordinate,
* $\mathbf { p } _ { \mathrm { ego } }$ is the ego position,
* $\theta_ { \mathrm { ego } }$ is the ego heading,
* $\mathbf { R }$ is a 2D rotation matrix.

  OSM primitives are mapped to coarse categories:

* road-related primitives → road,
* closed building footprints → building,
* unsupported or unmapped locations → others.

  An all-zero OSM map represents missing road/building primitives. Predictions in those regions rely primarily on onboard observations.

The following figure illustrates satellite and OSM inputs conceptually:

![该图像是示意图，展示了论文GeoScene中使用的两种地理空间先验输入。上方为卫星图像（Satellite），显示了街道、车辆和建筑物的俯视视角；下方为OpenStreetMap（OSM）结构化数据，用不同颜色块（如红色代表道路，橄榄色代表建筑）表示场景的几何与语义结构。](images/8.jpg)
*该图像是示意图，展示了论文GeoScene中使用的两种地理空间先验输入。上方为卫星图像（Satellite），显示了街道、车辆和建筑物的俯视视角；下方为OpenStreetMap（OSM）结构化数据，用不同颜色块（如红色代表道路，橄榄色代表建筑）表示场景的几何与语义结构。*

## 5.3. Evaluation Metrics
The paper reports:

* `IoU`,
* `mIoU`,
* `Geo-mIoU`,
* class-wise IoU values,
* time,
* parameters.

### 5.3.1. Class-wise IoU
For a semantic class $c$, **`intersection over union`** (`IoU`) is:

\$
IoU_c = \frac{|P_c \cap G_c|}{|P_c \cup G_c|}
\$

where:

* $P_c$ is the predicted voxel set for class $c$,
* $G_c$ is the ground-truth voxel set for class $c$,
* $|\cdot|$ denotes voxel count,
* $\cap$ is intersection,
* $\cup$ is union.

  A high $IoU_c$ means the predicted region for class $c$ overlaps well with the ground truth and avoids over/under-prediction.

### 5.3.2. mIoU
**`mean IoU`** (`mIoU`) averages IoU over semantic classes:

\$
mIoU = \frac{1}{|C'|} \sum_{c \in C'} IoU_c
\$

where:

* $C'$ is the set of evaluated semantic classes,
* $|C'|$ is the number of evaluated classes.

  In many SSC settings, $C'$ excludes the empty class, because empty voxels dominate the scene and can obscure class-level performance.

### 5.3.3. Geo-mIoU
**`Geo-mIoU`** is a benchmark-specific mean IoU over geospatially structured static classes.

The paper defines it as:

\$
Geo\text{-}mIoU = \frac{1}{|G|} \sum_{c \in G} IoU_c
\$

where:

* $G$ is the set of selected geospatial categories,
* $|G|$ is the number of selected categories.

  For SemanticKITTI, the selected geospatial subset is:

* road,
* sidewalk,
* parking,
* other-ground,
* building,
* vegetation,
* terrain.

  For SSCBench-KITTI-360, the subset is:

* road,
* parking,
* sidewalk,
* other-ground,
* building,
* vegetation,
* terrain,
* other-structure.

  This metric isolates the classes most likely to benefit from overhead map structure.

### 5.3.4. Overall IoU
The paper does not explicitly give the formula for the `IoU` column. In SSC literature, overall `IoU` is commonly computed as a class-agnostic occupancy IoU over non-empty voxels:

\$
IoU^{occ} = \frac{|P_{occ} \cap G_{occ}|}{|P_{occ} \cup G_{occ}|}
\$

where:

* $P_{occ}$ is the predicted set of occupied voxels,
* $G_{occ}$ is the ground-truth set of occupied voxels.

  Alternatively, some SSC papers use an average IoU that includes the empty class. The exact benchmark convention should be consulted for rigorous reproduction. The important point is that the reported `IoU` measures overall completion quality, while `mIoU` measures semantic balance across classes.

### 5.3.5. Time and Parameters
* **Time** measures inference latency or per-sample runtime, usually in seconds.
* **Params** measures model size, typically in millions of trainable parameters.

  These metrics matter because geospatial modules can increase computational cost.

## 5.4. Baselines
The paper compares with representative SSC and satellite-assisted methods:

* `MonoScene`: monocular volumetric SSC baseline.
* `VoxFormer`: sparse voxel transformer.
* `Symphonize` / `Symphonies`: contextual instance-query method.
* `H2GFormer`: horizontal-to-global voxel transformer.
* `CGFormer`: competitive transformer-based SSC method.
* `VLScene`: vision-language guidance distillation.
* `SGFormer`: satellite-ground fusion SSC method.
* `EGS`: enhanced geometry and semantics.
* `Ocean`: recent SSC method.
* `BRGScene`: used in the controlled augmented-baseline table.

  These baselines are representative because they include earlier voxel methods, strong transformer methods, and satellite/geospatial-aware methods.

## 5.5. Implementation Details
GeoScene is trained with:

* optimizer: `AdamW`,
* initial learning rate: $10^{-4}$,
* weight decay: `0.01`,
* multi-step learning-rate schedule,
* 24 epochs,
* batch size 4,
* two NVIDIA A100 GPUs with 80 GB memory.

  The SSC volume spans:

\$
51.2\,m \times 51.2\,m \times 6.4\,m
\$

and contains:

\$
256 \times 256 \times 32
\$

voxels.

SemanticKITTI uses 20 output classes, and SSCBench-KITTI-360 uses 19 output classes.

Default hyperparameters:

* $r = 1.5$,
* $o = 1.0$,
* $\alpha = 0.7$,
* $\lambda_{bev} = 1.5$.

  ---

# 6. Results & Analysis

## 6.1. Core Results Analysis

### 6.1.1. SemanticKITTI validation results
The main SemanticKITTI validation results are shown below. GeoScene achieves the best aggregate performance:

* `IoU`: 46.58
* `mIoU`: 18.76
* `Geo-mIoU`: 32.56

  The largest gains occur on geospatially structured static classes. For example, building IoU reaches 30.1, which is reported as surpassing the previous best by 4.0 points. Road and sidewalk are also improved.

The following are the results from Table 1 of the original paper:

| Methods | IoU | mIoU | Geo-mIoU | road† | sidewalk† | parking† | other-grnd† | building† | car | truck | bicycle | motorcycle | other-vehicle | vegetation† | trunk | terrain† | person | bicyclist | motorcyclist | fence | pole | traf.-sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MonoScene[CVPR'22] | 36.86 | 11.08 | 22.80 | 56.5 | 26.7 | 14.3 | 0.5 | 14.1 | 23.3 | 7.0 | 0.6 | 0.5 | 1.5 | 17.9 | 2.8 | 29.6 | 1.9 | 1.2 | 0.0 | 5.8 | 4.1 | 2.3 |
| VoxFormer[CVPR'23] | 44.15 | 13.35 | 25.56 | 53.6 | 26.5 | 19.7 | 0.4 | 19.5 | 26.5 | 7.3 | 1.3 | 0.6 | 7.8 | 26.1 | 6.1 | 33.1 | 1.9 | 2.0 | 0.0 | 7.3 | 9.2 | 4.9 |
| Symphonize[CVPR'24] | 41.92 | 14.89 | 25.49 | 56.4 | 27.6 | 15.3 | 1.0 | 21.6 | 28.7 | 20.4 | 2.5 | 2.8 | 13.9 | 25.7 | 6.6 | 30.9 | 3.5 | 2.2 | 0.0 | 8.4 | 9.6 | 5.8 |
| H2GFormer[AAAI'24] | 44.69 | 14.29 | 27.52 | 57.0 | 29.4 | 21.7 | 0.3 | 20.5 | 28.2 | 6.8 | 1.0 | 0.9 | 9.3 | 27.4 | 7.8 | 36.3 | 1.2 | 0.1 | 0.0 | 8.0 | 9.9 | 5.8 |
| CGFormer[NIPS'24] | 45.99 | 16.87 | 29.83 | 65.5 | 32.3 | 20.8 | 0.2 | 23.5 | 34.3 | 19.4 | 4.6 | 2.7 | 7.7 | 26.9 | 8.8 | 39.5 | 2.4 | 4.1 | 0.0 | 9.2 | 10.7 | 7.8 |
| VLScene[AAAI'25] | 44.69 | 17.83 | 29.29 | 63.1 | 31.1 | 24.4 | 0.2 | 24.9 | 33.4 | 30.7 | 1.8 | 3.6 | 18.3 | 26.0 | 8.1 | 35.3 | 4.3 | 2.6 | 0.0 | 12.1 | 11.9 | 6.3 |
| SGFormer[CVPR'25] | 45.01 | 16.68 | 29.35 | 60.9 | 31.5 | 19.3 | 2.1 | 26.1 | 32.2 | 20.3 | 3.0 | 3.1 | 11.6 | 27.1 | 8.3 | 38.5 | 3.7 | 1.5 | 0.0 | 9.3 | 11.6 | 7.2 |
| Ocean[AAAI'26] | 46.40 | 17.39 | 30.56 | 66.1 | 34.3 | 21.9 | 0.1 | 23.4 | 34.0 | 19.3 | 3.2 | 2.0 | 15.3 | 28.1 | 8.9 | 40.0 | 3.7 | 1.2 | 0.0 | 10.3 | 10.8 | 7.8 |
| GeoScene | 46.58 | 18.76 | 32.56 | 66.7 | 36.2 | 22.3 | 1.8 | 30.1 | 34.0 | 32.3 | 1.1 | 2.9 | 13.9 | 30.3 | 9.1 | 40.5 | 2.7 | 2.1 | 0.0 | 10.8 | 11.8 | 7.9 |

The table shows that GeoScene is strongest overall. However, some rare dynamic or small classes remain difficult, such as `person`, `bicyclist`, `motorcyclist`, and `motorcycle`. This is expected: geospatial priors mainly assist static structure, while dynamic classes depend on local visual evidence.

### 6.1.2. SSCBench-KITTI-360 test results
On SSCBench-KITTI-360, GeoScene again achieves the best aggregate performance:

* `IoU`: 49.46
* `mIoU`: 21.59
* `Geo-mIoU`: 34.89

  The reported gains over the strongest prior results are:

* `IoU`: +1.27 percentage points,
* `mIoU`: +1.31 percentage points,
* `Geo-mIoU`: +1.43 percentage points.

  Building IoU improves from a previous best of 43.7 to 47.9, which is a strong indication that OSM building footprints and satellite appearance help large static structures.

The following are the results from Table 2 of the original paper:

| Methods | IoU | mIoU | Geo-mIoU | car | bicycle | motocycle | truck | other-vehicle | person | road† | parking† | sidewalk† | other-grnd† | building† | fence | vegetation† | terrain† | pole | traf.-sign | other-struct.† | other-obj. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MonoScene[CVPR'22] | 37.87 | 12.31 | 21.40 | 19.3 | 0.4 | 0.6 | 8.0 | 2.0 | 0.9 | 48.4 | 11.4 | 28.1 | 3.3 | 32.9 | 3.5 | 26.2 | 16.8 | 6.9 | 5.7 | 4.2 | 3.1 |
| VoxFormer[CVPR'23] | 38.76 | 11.91 | 20.68 | 17.8 | 1.2 | 0.9 | 4.6 | 2.1 | 1.6 | 47.0 | 9.7 | 27.2 | 2.9 | 31.2 | 5.0 | 29.0 | 14.7 | 6.5 | 6.9 | 3.8 | 2.4 |
| OccFormer[ICCV'23] | 40.27 | 13.81 | 24.59 | 22.6 | 0.7 | 0.3 | 9.9 | 3.8 | 2.8 | 54.3 | 13.4 | 31.5 | 3.6 | 36.4 | 4.8 | 31.0 | 19.5 | 7.8 | 8.5 | 7.0 | 4.6 |
| Symphonies[CVPR'24] | 44.12 | 18.58 | 25.98 | 30.0 | 1.9 | 5.9 | 25.1 | 12.1 | 8.2 | 54.9 | 13.8 | 32.8 | 6.9 | 35.1 | 8.6 | 38.3 | 11.5 | 14.0 | 9.6 | 14.4 | 11.3 |
| CGFormer[NIPS'24] | 48.07 | 20.05 | 30.49 | 29.9 | 3.4 | 4.0 | 17.6 | 6.8 | 6.6 | 63.9 | 17.2 | 40.7 | 5.5 | 42.7 | 8.2 | 38.8 | 24.9 | 16.2 | 17.5 | 10.2 | 6.8 |
| VLScene[AAAI'25] | 46.08 | 19.10 | 32.27 | 29.0 | 4.7 | 7.7 | 18.3 | 7.6 | 7.4 | 60.1 | 17.4 | 39.0 | 6.0 | 42.1 | 9.6 | 36.5 | 24.8 | 17.0 | 18.8 | 10.5 | 6.5 |
| SGFormer[CVPR'25] | 46.35 | 18.30 | 29.01 | 27.8 | 0.9 | 2.6 | 10.7 | 5.7 | 4.3 | 61.0 | 13.2 | 37.0 | 5.1 | 43.1 | 7.5 | 39.0 | 24.9 | 15.8 | 16.9 | 8.9 | 5.3 |
| EGS[TIP'26] | 48.61 | 19.74 | 29.89 | 30.4 | 2.0 | 3.6 | 12.6 | 9.5 | 14.3 | 63.4 | 34.3 | 37.6 | 5.1 | 34.4 | 9.8 | 32.1 | 20.4 | 17.0 | 9.7 | 11.8 | 7.3 |
| Ocean[AAAI'26] | 48.19 | 20.28 | 33.46 | 29.3 | 3.7 | 4.6 | 15.1 | 7.7 | 6.8 | 63.7 | 17.0 | 40.9 | 5.0 | 43.7 | 8.9 | 39.2 | 24.7 | 16.7 | 19.2 | 10.8 | 8.3 |
| GeoScene | 49.46 | 21.59 | 34.89 | 29.7 | 5.1 | 3.6 | 22.4 | 8.8 | 8.3 | 64.9 | 17.5 | 39.9 | 7.2 | 47.9 | 10.0 | 41.5 | 25.3 | 16.7 | 18.4 | 13.5 | 7.9 |

The gains are consistent with the method’s design: GeoScene helps most where global layout matters, especially roads, buildings, vegetation, terrain, and other structures.

### 6.1.3. Controlled comparison with geospatially augmented baselines
Table 3 is especially important for interpreting the claims. The authors take existing methods marked with `*` and augment them with the same satellite and OSM priors through a lightweight feature-fusion layer, then retrain them under the same protocol.

GeoScene still achieves the best performance:

* `mIoU`: 18.76
* `Geo-mIoU`: 32.56

  It also reports competitive efficiency:

* inference time: 0.186 seconds,
* parameters: 82.0 M.

  The following are the results from Table 3 of the original paper:

  | Method | mIoU | Geo-mIoU | Time (s) | Params (M) |
  |---|---:|---:|---:|---:|
  | MonoScene* | 12.22 | 23.12 | 0.291 | 136.2 |
  | VoxFormer* | 13.88 | 25.84 | 0.278 | 61.7 |
  | BRGScene* | 16.37 | 28.53 | 0.306 | 165.2 |
  | CGFormer* | 17.12 | 29.61 | 0.225 | 125.8 |
  | VLScene* | 17.63 | 30.13 | 0.235 | 51.2 |
  | SGFormer | 16.68 | 29.35 | - | 126.9 |
  | GeoScene | 18.76 | 32.56 | 0.186 | 82.0 |

This table supports the claim that GeoScene is not merely benefiting from the availability of geospatial data. It benefits from **how** it uses them: learned soft reliability weights and weight-guided voxel refinement.

## 6.2. Qualitative Results
The qualitative comparisons show that GeoScene produces more continuous roads and sidewalks, better boundaries for large static regions, and fewer fragmented predictions. These improvements are most visible near road boundaries, intersections, and weakly observed regions.

The following figure shows qualitative comparisons on the SemanticKITTI validation set:

![Figure 3: Qualitative comparisons on the SemanticKITTI validation set.](images/3.jpg)
*该图像是图3，展示了在SemanticKITTI验证集上的定性比较结果。图像包含三行数据，每行从左至右依次为驾驶图像（Driving Image）、卫星图像（Satellite）、OSM分割图（OSM Seg），以及CGFormer、SGFormer、本文方法（Ours）和真值（GT）的3D语义场景补全可视化结果。红色圆圈标出了不同方法在遮挡或视野受限区域的补全差异。*

The visual pattern matches the quantitative metrics: the method’s gains are concentrated in large-scale static structures. The authors also state that satellite appearance and structured OSM information provide complementary context beyond the camera field of view.

## 6.3. Ablation Studies / Parameter Analysis

### 6.3.1. Architecture components
Table 4 is the central architecture ablation. It starts from a base model and progressively adds:

* satellite imagery,
* OSM,
* observation weight $W_{\mathrm{obs}}$,
* geospatial weight $W_{\mathrm{geo}}$,
* Weights-Guided Voxel Refiner (`WGVR`).

  The following are the results from Table 4 of the original paper:

  <table>
  <thead>
  <tr>
  <th rowspan="2">Variant</th>
  <th rowspan="2">Sat.</th>
  <th rowspan="2">OSM</th>
  <th colspan="2">DPWC</th>
  <th rowspan="2">WGVR</th>
  <th rowspan="2">IoU</th>
  <th rowspan="2">mIoU</th>
  </tr>
  <tr>
  <th>W<sub>Obs</sub></th>
  <th>W<sub>Geo</sub></th>
  </tr>
  </thead>
  <tbody>
  <tr>
  <td>Base</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td>44.13</td>
  <td>15.98</td>
  </tr>
  <tr>
  <td>1</td>
  <td>√</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td>44.35</td>
  <td>16.32</td>
  </tr>
  <tr>
  <td>2</td>
  <td>√</td>
  <td>√</td>
  <td></td>
  <td></td>
  <td></td>
  <td>44.26</td>
  <td>16.67</td>
  </tr>
  <tr>
  <td>3</td>
  <td>√</td>
  <td>√</td>
  <td>√</td>
  <td></td>
  <td></td>
  <td>44.58</td>
  <td>17.21</td>
  </tr>
  <tr>
  <td>4</td>
  <td>√</td>
  <td>√</td>
  <td></td>
  <td>√</td>
  <td></td>
  <td>44.13</td>
  <td>17.48</td>
  </tr>
  <tr>
  <td>5</td>
  <td>√</td>
  <td>√</td>
  <td>√</td>
  <td>√</td>
  <td></td>
  <td>45.32</td>
  <td>17.87</td>
  </tr>
  <tr>
  <td>6</td>
  <td>√</td>
  <td>√</td>
  <td>√</td>
  <td>√</td>
  <td>√</td>
  <td>46.58</td>
  <td>18.76</td>
  </tr>
  </tbody>
  </table>

Analysis:

* Adding satellite imagery improves mIoU from 15.98 to 16.32.
* Adding OSM further improves mIoU to 16.67.
* Adding $W_{\mathrm{obs}}$ alone improves mIoU to 17.21.
* Adding $W_{\mathrm{geo}}$ alone improves mIoU to 17.48, a larger semantic gain, indicating that geospatial weighting is especially useful in weakly observed regions.
* Using both weights improves mIoU to 17.87 and IoU to 45.32, confirming complementarity.
* Adding WGVR reaches 18.76 mIoU and 46.58 IoU.

  The full model improves the baseline by:

* +2.78 mIoU,
* +2.45 IoU.

  The authors note that WGVR contributes the largest gain in geometric completion.

### 6.3.2. OSM category ablation
Table 5 isolates the effect of using road-only versus building-only OSM priors.

The following are the results from Table 5 of the original paper:

| Building | Road | Geo-mIoU | mIoU | IoU |
|---|---|---:|---:|---:|
| √ | ✕ | 30.93 | 17.13 | 45.05 |
| ✕ | √ | 31.46 | 17.97 | 45.47 |
| √ | √ | 32.56 | 18.76 | 46.58 |

Analysis:

* Road-only outperforms building-only on all three metrics.
* Combining road and building gives the best result.
* Road topology and building geometry are complementary: roads help continuity and connectivity, while buildings help spatial extents and boundaries.

### 6.3.3. Robustness to satellite translation error
Table 6 tests GPS/IMU translation error by shifting satellite inputs.

The following are the results from Table 6 of the original paper:

| Shift | Geo-mIoU | mIoU | IoU |
|---:|---:|---:|---:|
| 0 m | 32.56 | 18.76 | 46.58 |
| 0.5 m | 31.31 | 18.23 | 45.99 |
| 1 m | 30.71 | 17.99 | 45.64 |
| 2 m | 28.96 | 17.31 | 44.74 |
| 5 m | 26.32 | 16.17 | 42.15 |

Analysis:

* Performance degrades progressively rather than catastrophically.
* Mild errors of 0.5 m reduce mIoU by only 0.53 points.
* Severe 5 m errors still retain 16.17 mIoU and 42.15 IoU.
* The observation pathway appears to provide a fallback when geospatial alignment is poor.

### 6.3.4. Robustness to satellite heading error
Table 7 tests rotation/heading error.

The following are the results from Table 7 of the original paper:

| Angle | Geo-mIoU | mIoU | IoU |
|---:|---:|---:|---:|
| $0^{\circ}$ | 32.56 | 18.76 | 46.58 |
| $1^{\circ}$ | 31.24 | 18.22 | 45.98 |
| $2^{\circ}$ | 30.35 | 17.85 | 45.57 |
| $5^{\circ}$ | 27.08 | 16.54 | 43.90 |
| $10^{\circ}$ | 25.14 | 15.12 | 41.30 |

Analysis:

* Heading errors have a strong effect because rotation can misalign road and building geometry.
* Mild 1° error is tolerated.
* 10° error causes substantial degradation.

  Together, Tables 6 and 7 show that GeoScene’s geospatial benefit depends on reasonably accurate pose alignment. This is a practical limitation for real-world deployment.

### 6.3.5. Complementarity of geospatial sources
Table 8 isolates camera-only, satellite-only, OSM-only, and combined-input settings.

The following are the results from Table 8 of the original paper:

<table>
<thead>
<tr>
<th colspan="3">Cam. Sat. OSM</th>
<th>Geo-mIoU(‰)</th>
<th>mIoU(‰)</th>
<th>IoU(‰)</th>
</tr>
</thead>
<tbody>
<tr>
<td>√</td>
<td></td>
<td></td>
<td>23.46</td>
<td>15.98</td>
<td>44.13</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td></td>
<td>25.34 (+1.88)</td>
<td>16.32 (+0.34)</td>
<td>44.35 (+0.22)</td>
</tr>
<tr>
<td>√</td>
<td></td>
<td>√</td>
<td>28.44 (+4.98)</td>
<td>17.12 (+1.14)</td>
<td>44.98 (+0.85)</td>
</tr>
<tr>
<td>√</td>
<td>√</td>
<td>√</td>
<td>32.56 (+9.10)</td>
<td>18.76 (+2.78)</td>
<td>46.58 (+2.45)</td>
</tr>
</tbody>
</table>

Analysis:

* Satellite alone adds 1.88 Geo-mIoU points.
* OSM alone adds 4.98 Geo-mIoU points, a larger gain.
* Combining both adds 9.10 points over camera-only.

  This supports the claim that structured map semantics can be more immediately useful than raw satellite appearance, while satellite imagery still contributes complementary context.

The following figures illustrate satellite-only and OSM-only completion behavior:

![该图像是示意图，展示了仅使用卫星图像（Satellite only）进行3D语义场景补全的结果。图中通过不同颜色（如粉色代表道路，绿色代表植被，黄色代表建筑）区分语义类别。红框标出了局部细节区域，用于对比展示补全效果。](images/9.jpg)
*该图像是示意图，展示了仅使用卫星图像（Satellite only）进行3D语义场景补全的结果。图中通过不同颜色（如粉色代表道路，绿色代表植被，黄色代表建筑）区分语义类别。红框标出了局部细节区域，用于对比展示补全效果。*

![该图像是3D语义场景补全任务中的语义分割结果可视化图，标题为“OSM only”。图中展示了仅使用OpenStreetMap (OSM) 先验信息时的语义预测结果，不同颜色代表不同语义类别（如道路、植被、建筑等）。红色方框标记了特定区域，用于展示或分析模型在缺乏车载视觉数据时的补全效果与局限性。](images/10.jpg)
*该图像是3D语义场景补全任务中的语义分割结果可视化图，标题为“OSM only”。图中展示了仅使用OpenStreetMap (OSM) 先验信息时的语义预测结果，不同颜色代表不同语义类别（如道路、植被、建筑等）。红色方框标记了特定区域，用于展示或分析模型在缺乏车载视觉数据时的补全效果与局限性。*

### 6.3.6. BEV loss weight sensitivity
Table 9 evaluates $\lambda_{bev}$, the weight of BEV auxiliary supervision.

The following are the results from Table 9 of the original paper:

| $\lambda_{bev}$ | Geo-mIoU (%) | mIoU (%) | IoU (%) |
|---:|---:|---:|---:|
| 0 | 30.96 | 17.45 | 45.44 |
| 0.5 | 30.36 | 17.78 | 45.96 |
| 1.0 | 30.98 | 18.15 | 45.87 |
| 1.5 | 32.56 | 18.76 | 46.58 |
| 2.0 | 31.43 | 18.09 | 46.06 |
| 2.5 | 30.98 | 17.87 | 45.38 |

Analysis:

* Performance peaks at $\lambda_{bev}=1.5$.
* Too much BEV supervision can compete with voxel-level SSC supervision.
* The BEV task is auxiliary, not dominant.

### 6.3.7. Class-aware scaling coefficients
Table 10 evaluates $r$ and $o$ in Eq. (4), which control the relative emphasis on road/building regions versus other regions.

The following are the results from Table 10 of the original paper:

| r | o | Geo-mIoU (%) | mIoU (%) | IoU (%) |
|---:|---:|---:|---:|---:|
| 0.5 | 2.0 | 30.98 | 18.09 | 45.98 |
| 1.0 | 1.5 | 32.12 | 18.53 | 46.36 |
| 1.5 | 1.0 | 32.56 | 18.76 | 46.58 |
| 3.0 | 0.5 | 32.32 | 18.23 | 46.23 |

Analysis:

* Emphasizing road/building regions helps.
* Reversing the scaling hurts.
* Over-emphasizing road/building with $r=3.0$ can suppress complementary information from other regions.

  This suggests the geospatial branch should be biased toward structured static classes but not exclusively limited to them.

### 6.3.8. Fusion coefficient sensitivity
Table 11 evaluates $\alpha$ in Eq. (12), balancing directly weighted fusion and normalized fusion.

The following are the results from Table 11 of the original paper:

| $\alpha$ | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---:|---:|---:|---:|
| 0.3 | 31.33 | 17.99 | 46.03 |
| 0.5 | 31.64 | 18.25 | 46.15 |
| 0.7 | 32.56 | 18.76 | 46.58 |
| 0.9 | 32.18 | 18.30 | 46.32 |

Analysis:

* $\alpha=0.7$ is best.
* The model benefits from both direct weighted fusion and normalized fusion.
* A pure normalized or pure weighted fusion is not optimal.

### 6.3.9. Soft reliability modeling ablation
Table 12 compares hard gating, generic soft weighting, and DPWC.

The following are the results from Table 12 of the original paper:

| Setting | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---|---:|---:|---:|
| Hard weights | 29.32 | 17.32 | 44.79 |
| Soft weights | 30.21 | 17.54 | 44.85 |
| DPWC (ours) | 32.56 | 18.76 | 46.58 |

Analysis:

* Hard gating is too restrictive.
* Generic soft weighting helps but cannot separate observation reliability from geospatial reliability.
* DPWC performs best by learning source-specific soft reliability fields.

  This ablation directly supports the paper’s central design choice.

### 6.3.10. Voxel refinement ablation
Table 13 compares WGVR with simpler fusion strategies.

The following are the results from Table 13 of the original paper:

| Setting | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---|---:|---:|---:|
| Concatenation | 29.76 | 17.12 | 44.79 |
| Addition | 29.98 | 17.65 | 44.43 |
| Attention | 30.45 | 17.87 | 45.32 |
| WGVR (ours) | 32.56 | 18.76 | 46.58 |

Analysis:

* Simple concatenation or addition is insufficient.
* Attention-based fusion improves performance but not as much as WGVR.
* WGVR’s dual-branch weight-guided refinement is important.

  This indicates that the benefit comes not only from having geospatial features, but from how they are refined at the voxel level.

### 6.3.11. BEV target projection strategy
Table 14 compares different ways to project 3D ground truth into BEV supervision.

The following are the results from Table 14 of the original paper:

| Setting | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---|---:|---:|---:|
| Highest-point | 31.02 | 17.54 | 46.01 |
| Majority | 31.43 | 17.31 | 45.92 |
| Geospatial-priority | 32.56 | 18.76 | 46.58 |

Analysis:

* Highest-point projection can be noisy because tall structures or dynamic objects may dominate columns.
* Majority projection captures common class frequency but may lose stable layout.
* Geospatial-priority projection suppresses time-inconsistent labels and retains stable static structures.

  The following figures illustrate BEV projection strategies:

  ![该图像是论文 GeoScene 中的地理空间鸟瞰图（BEV）投影示意图。图中洋红色区域代表道路网络（呈十字路口状），绿色区域代表植被，深紫色及块状区域代表建筑物。这是利用 OpenStreetMap 等地理先验信息生成的语义地图，旨在为 3D 语义场景补全提供大范围的结构与语义指导。](images/5.jpg)
  *该图像是论文 GeoScene 中的地理空间鸟瞰图（BEV）投影示意图。图中洋红色区域代表道路网络（呈十字路口状），绿色区域代表植被，深紫色及块状区域代表建筑物。这是利用 OpenStreetMap 等地理先验信息生成的语义地图，旨在为 3D 语义场景补全提供大范围的结构与语义指导。*

  ![该图像是一张示意图，展示了最高BEV（鸟瞰图）投影的语义分割结果。图中使用了多种颜色来区分不同的语义类别，例如粉色代表道路，绿色代表植被或树木，深紫色代表建筑物或其他结构，蓝色代表其他道路或相关元素。底部的文字标注为“Highest BEV Projection”。](images/6.jpg)
  *该图像是一张示意图，展示了最高BEV（鸟瞰图）投影的语义分割结果。图中使用了多种颜色来区分不同的语义类别，例如粉色代表道路，绿色代表植被或树木，深紫色代表建筑物或其他结构，蓝色代表其他道路或相关元素。底部的文字标注为“Highest BEV Projection”。*

  ![该图像是一张3D语义场景补全的语义分割可视化图。图中使用不同颜色区分了道路（品红色）、植被（绿色）、建筑物（浅紫色/白色）等类别，展示了GeoScene框架在结合卫星图像和OpenStreetMap先验知识后，对车载传感器观测区域及遮挡区域的结构与语义补全效果。](images/7.jpg)
  *该图像是一张3D语义场景补全的语义分割可视化图。图中使用不同颜色区分了道路（品红色）、植被（绿色）、建筑物（浅紫色/白色）等类别，展示了GeoScene框架在结合卫星图像和OpenStreetMap先验知识后，对车载传感器观测区域及遮挡区域的结构与语义补全效果。*

### 6.3.12. Inference-time geospatial dropout
Table 15 tests missing geospatial inputs at inference time without retraining. Satellite and OSM inputs are randomly replaced with zeros.

The following are the results from Table 15 of the original paper:

| Drop ratio | 0% | 10% | 20% | 40% | SGFormer | CGFormer |
|---|---:|---:|---:|---:|---:|---:|
| mIoU (%) | 18.76 | 18.37 | 18.04 | 17.51 | 16.68 | 16.87 |

Analysis:

* Performance declines gradually rather than abruptly.
* At 40% dropout, mIoU remains 17.51, still above the reported SGFormer and CGFormer baselines.
* The observation branch provides a fallback when external priors are intermittent.

  This is an important robustness result because real-world map/satellite availability can be unreliable.

### 6.3.13. Dynamic class analysis
The paper notes that geospatial priors are static, but dynamic classes are not suppressed. On SemanticKITTI, GeoScene increases IoU for several dynamic classes relative to SGFormer:

* car: 32.2 → 34.0,
* truck: 20.3 → 32.3,
* other-vehicle: 11.6 → 13.9,
* bicyclist: 1.5 → 2.1.

  This suggests that better static-scene completion can indirectly help dynamic-object prediction by providing cleaner context and reducing background confusion.

However, the gains on small and rare dynamic classes remain limited. This is consistent with the paper’s design: geospatial priors mainly help static structure.

## 6.4. Failure Cases and Practical Behavior
The appendix includes a failure case under missing OSM coverage. When map information is unavailable, distant roads become fragmented and building boundaries become less stable. When valid map information reappears, structural coherence improves.

The following figures illustrate the missing-OSM failure case:

![该图像是GeoScene框架的示意图，展示了3D语义场景补全的输入与输出。上方为卫星图像或地图视角的2D先验输入，包含道路和建筑区域；下方为对应的3D语义点云或体素渲染结果，使用不同颜色区分车辆、道路、植被等语义类别，体现了结合地理空间先验的3D场景补全效果。](images/11.jpg)
*该图像是GeoScene框架的示意图，展示了3D语义场景补全的输入与输出。上方为卫星图像或地图视角的2D先验输入，包含道路和建筑区域；下方为对应的3D语义点云或体素渲染结果，使用不同颜色区分车辆、道路、植被等语义类别，体现了结合地理空间先验的3D场景补全效果。*

![该图像是示意图，展示了缺失OpenStreetMap (OSM) 数据的情况。上半部分灰色区域标注为“Missing OSM Data”，下半部分显示了一个3D语义场景，包含绿色植被、粉色道路和树木，其中红色和黄色圆圈标记了特定区域，暗示了数据缺失或需要补充的部分。](images/12.jpg)
*该图像是示意图，展示了缺失OpenStreetMap (OSM) 数据的情况。上半部分灰色区域标注为“Missing OSM Data”，下半部分显示了一个3D语义场景，包含绿色植被、粉色道路和树木，其中红色和黄色圆圈标记了特定区域，暗示了数据缺失或需要补充的部分。*

![该图像是GeoScene论文中的示意图（图1），展示了3D语义场景补全的输入与输出示例。上方为卫星图像或先验地图的局部视图，显示了道路和建筑区域；下方为对应的3D语义分割结果，不同颜色代表不同的语义类别（如道路、植被、建筑等），直观体现了利用地理空间先验进行场景补全的效果。](images/13.jpg)
*该图像是GeoScene论文中的示意图（图1），展示了3D语义场景补全的输入与输出示例。上方为卫星图像或先验地图的局部视图，显示了道路和建筑区域；下方为对应的3D语义分割结果，不同颜色代表不同的语义类别（如道路、植被、建筑等），直观体现了利用地理空间先验进行场景补全的效果。*

This is a crucial limitation: soft weighting reduces dependence on unreliable priors, but it cannot fully replace global structure that is absent from both the map and the onboard view.

Additional qualitative comparisons reinforce the main pattern: GeoScene produces more continuous roads, clearer building extents, and fewer fragmented static regions.

![该图像是一张3D语义场景补全方法的可视化对比图。图中展示了CGFormer、SGFormer、本文方法（Ours）以及真实标签（GT）在不同场景下的体素化语义分割结果。通过多行多列的网格布局，直观地比较了各方法在道路、植被和建筑物等几何与语义结构上的补全效果，本文方法在细节和完整性上更接近期望的GT结果。](images/14.jpg)
*该图像是一张3D语义场景补全方法的可视化对比图。图中展示了CGFormer、SGFormer、本文方法（Ours）以及真实标签（GT）在不同场景下的体素化语义分割结果。通过多行多列的网格布局，直观地比较了各方法在道路、植被和建筑物等几何与语义结构上的补全效果，本文方法在细节和完整性上更接近期望的GT结果。*

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
GeoScene presents a geospatial-prior-guided framework for 3D semantic scene completion. It uses satellite imagery and structured OpenStreetMap cues as **`soft auxiliary priors`** rather than hard constraints. The core mechanism is learned voxel-wise reliability weighting:

* $W_{\mathrm{obs}}$ preserves reliable onboard evidence.
* $W_{\mathrm{geo}}$ supports weakly observed or occluded regions.
* The weights are used by a Weights-Guided Voxel Refiner to adaptively fuse observation and geospatial features.

  Experiments on SemanticKITTI and SSCBench-KITTI-360 show improvements in overall completion, especially for large-scale static classes such as road, sidewalk, building, vegetation, and terrain. The method also demonstrates reasonable robustness to mild geospatial misalignment and intermittent missing priors.

The main scientific conclusion is:

**Geospatial context helps 3D scene completion when it is used as adaptive, voxel-level soft guidance rather than as rigid global supervision.**

## 7.2. Limitations & Future Work
The authors explicitly point out several limitations:

1. **Dependence on external geospatial resources**
   Satellite imagery and OSM coverage, temporal consistency, and quality vary by region.

2. **Temporal mismatch**
   Satellite imagery may differ due to seasonal change, illumination, or construction. OSM may be incomplete or outdated.

3. **Static-only map modeling**
   OSM cannot reliably describe temporary road closures, dynamic traffic, construction zones, or other map changes.

4. **Computational overhead**
   The dual-weighting and voxel-refinement modules add computation relative to purely image-based SSC models.

5. **Alignment sensitivity**
   Robustness experiments show that larger translation and heading errors reduce performance.

The paper suggests future work:

* incorporate timestamped geospatial snapshots,
* explicit map-change detection,
* fallback training with missing or corrupted priors.

  Additional reasonable future directions include:

* using high-definition maps when available,
* fusing historical and current satellite imagery,
* modeling uncertainty explicitly rather than only relative reliability,
* cross-city generalization tests,
* integration with online mapping and SLAM,
* using foundation models for geospatial semantics,
* learning when to trust or distrust map sources during training, not only inference.

## 7.3. Personal Insights & Critique

### 7.3.1. Strengths
The paper’s strongest idea is the distinction between **`observed`** and **`unobserved`** reliability. Many geospatial-assisted perception methods simply concatenate overhead features with camera features. GeoScene instead asks a more principled question:

**At each voxel, should the model trust the camera, the map, the satellite, or a mixture?**

This is a compelling formulation because geospatial priors are not uniformly useful. They are most useful behind occlusions and in stable static regions, but harmful when misaligned or outdated.

The ablations support this design:

* Table 12 shows DPWC outperforms hard and generic soft weights.
* Table 13 shows WGVR outperforms concatenation, addition, and attention.
* Table 8 shows satellite and OSM are complementary.
* Table 3 shows GeoScene beats augmented baselines with the same priors.

  These are meaningful experiments because they isolate whether the benefit comes from the data or from the fusion architecture.

### 7.3.2. Potential weaknesses
Several issues deserve careful scrutiny.

First, the SemanticKITTI evaluation is on the validation set because GPS is unavailable for the official test split. This is necessary for the method, but it weakens claims of leaderboard-style state-of-the-art. The SSCBench-KITTI-360 test results help, but generalization across cities and map-quality variations remains uncertain.

Second, the geospatial data are retrieved from a specific service at a specific time. Mapbox imagery and OSM state can change. Although the paper provides retrieval metadata, exact reproducibility may be difficult without a frozen geospatial snapshot.

Third, the `Align` operation is described conceptually but not fully formalized in the main text. If peak matching, target mean, and clamping are not precisely specified, reproduction may be challenging.

Fourth, the method depends on GPS/IMU accuracy. The robustness experiments are useful, but real urban localization can have larger heading errors, multipath issues, or map-frame mismatches.

Fifth, GeoScene’s benefit is primarily on static geospatial classes. Dynamic classes remain hard, and some dynamic-class improvements may be indirect context effects rather than true motion-aware completion.

Sixth, the use of `Geo-mIoU` as a headline metric may overemphasize classes that are structurally easier for map-based methods. A fair full-scene claim should also consider whether performance improves on rare, dynamic, or non-map-aligned categories.

### 7.3.3. Unverified assumptions
The method assumes:

* that satellite and OSM can be aligned well enough to the ego frame,
* that static map structure is mostly temporally consistent,
* that road and building priors are more reliable than generic satellite appearance,
* that observation and geospatial weights can be learned without explicit reliability supervision,
* that dynamic objects can remain safely handled by the onboard stream.

  Some of these are reasonable, but not universally true. In construction zones, newly changed roads, or low-coverage OSM regions, geospatial priors may become actively misleading.

### 7.3.4. Transferable value
The design can transfer to other domains:

* 3D occupancy prediction,
* HD-map completion,
* robot navigation with prior maps,
* satellite-ground fusion for segmentation,
* large-scale environmental monitoring,
* digital twin reconstruction,
* map-assisted SLAM.

  The general lesson is useful beyond SSC: **external priors should be weighted adaptively based on local reliability, not injected uniformly.**

### 7.3.5. Overall assessment
GeoScene is a strong contribution because it addresses a real failure mode in camera-based SSC: limited field of view and occlusion. Its joint use of satellite appearance and structured OSM is more comprehensive than satellite-only guidance, and its learned soft weights provide a practical mechanism for dealing with unreliable external data.

The experimental evidence is broadly convincing under the geospatial-prior-assisted setting. The largest concern is practical dependence on external map data and alignment quality. Future work should focus on robustness to missing, stale, or corrupted geospatial priors and on learning explicit uncertainty rather than only relative reliability.