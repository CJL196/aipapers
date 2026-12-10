# 1. Bibliographic Information

## 1.1. Title

The title is **"Reconstruction as Spatial Evaluation: Diagnosing Cross-View Spatial Intelligence in Large Vision-Language Models"**. The central topic is the introduction of a new benchmark called `RECONSPATIAL` that evaluates whether large vision-language models (LVLMs) can jointly reconstruct 3D scene geometry from multiple camera viewpoints, and how this capability relates to other spatial reasoning tasks.

## 1.2. Authors

The paper is authored by a large collaborative team spanning multiple institutions:

* **Junfei Wu** (NLPR, MAIS, Institute of Automation, Chinese Academy of Sciences; Alibaba Token Hub, Alibaba Group)
* **Qiuyue Wang** (Alibaba Token Hub)
* **Xuhong Huang** (Alibaba Token Hub; The University of Hong Kong)
* **Qihang Peng** (Alibaba Token Hub; The Chinese University of Hong Kong)
* **Mingsheng Li**, **Jian Guan**, **Shuai Bai** (Alibaba Token Hub)
* **Qiang Liu**, **Shu Wu**, **Liang Wang**, **Tieniu Tan** (NLPR, MAIS, CAS)

  The research is a joint effort between **NLPR (National Laboratory of Pattern Recognition) at the Chinese Academy of Sciences** and **Alibaba Token Hub (a division of Alibaba Group)**, with additional collaborations from HKU and CUHK. This is a significant industry-academia collaboration, combining foundational AI research expertise with frontier model development resources.

## 1.3. Journal/Conference

The paper was published as an **arXiv preprint** (arXiv:2611.02026v1) on 2026-11-01. Based on the structure, formatting, and content, it is designed for submission to a top-tier machine learning venue such as **ICLR, NeurIPS, or ICML**. The comprehensive benchmark construction, multi-model evaluation, and diagnostic analyses are characteristic of papers targeting these venues.

## 1.4. Publication Year

**2026** (specifically November 2026, as a preprint).

## 1.5. Abstract

The abstract introduces `RECONSPATIAL`, a benchmark that evaluates cross-view spatial intelligence in LVLMs through **multi-view 3D scene reconstruction**. Given real multi-view images and target-object queries, models must jointly predict **oriented 3D bounding boxes** in a shared, camera-anchored metric coordinate frame. Reconstructions are scored along two complementary axes: **Structure** (relative layout) and **Metric** (physical scale and placement). The benchmark includes nine atomic spatial QA tasks, reconstruction instances across indoor/tabletop/outdoor environments, and an offline navigation task. Evaluating 18 frontier LVLMs reveals a persistent gap between Structure and Metric scores—even GPT-6-Astra achieves 81.4% on Structure but only 58.7% on Metric. Diagnostic analyses link atomic spatial capabilities to reconstruction quality, showing relational consistency alone does not ensure metric accuracy. Spatial fine-tuning yields broad transfer across spatial and general vision-language benchmarks.

## 1.6. Original Source Link

* **arXiv page:** https://arxiv.org/abs/2611.02026v1
* **PDF:** https://arxiv.org/pdf/2611.02026v1
* **Status:** Preprint (as of November 2026)

  ---

# 2. Executive Summary

## 2.1. Background & Motivation

### The Core Problem

Large Vision-Language Models (LVLMs) have made remarkable progress in visual-semantic understanding, but their **spatial intelligence** remains severely limited. A fundamental requirement of spatial reasoning is the ability to combine partial, viewpoint-dependent observations into a coherent three-dimensional understanding of the physical world. The paper identifies a critical evaluation gap:

**Static benchmarks** (e.g., SITE-Bench, ViewSpatial-Bench) assess isolated spatial judgments like "which object is closer?" or "what direction is the chair facing?" However, knowing individual answers does not tell us whether a model can **jointly** recover a geometrically consistent scene. For example, correctly identifying that object A is closer than object B does not guarantee that their 3D positions, sizes, and orientations form a valid spatial layout.

**Embodied benchmarks** (e.g., OpenEQA, ESI-Bench) evaluate spatial understanding through interaction in simulated environments. However, their outcomes jointly depend on perception, exploration, planning, control, and simulator-specific execution, making it impossible to isolate spatial reasoning capability.

This creates an **unmet need**: evaluating whether LVLMs can reason jointly about object geometry across views, independently of interactive execution.

### The Innovative Entry Point

The paper proposes **reconstruction as evaluation**—using the task of jointly predicting oriented 3D bounding boxes from multi-view images as a principled, measurable proxy for spatial intelligence. This approach:

* **Bridges the gap** between static isolated queries and interactive embodied evaluations
* **Isolates spatial reasoning** by providing queried 2D regions (controlling for open-set detection)
* **Provides complementary diagnostic dimensions** through Structure and Metric scores that disentangle relative scene organization from physical scale calibration

  The following figure illustrates the conceptual shift from traditional spatial QA to joint 3D box prediction:

  ![该图像是ReconSpatial基准测试的架构示意图。图中对比了现有的静态与交互式空间QA评估，并展示了新方法流程：模型基于多视图观察（室内、桌面、户外）和对象查询，预测相机锚定的3D边界框参数（如中心点、尺寸、偏航角），最终生成统一的3D场景重建图。](images/1.jpg)
  *该图像是ReconSpatial基准测试的架构示意图。图中对比了现有的静态与交互式空间QA评估，并展示了新方法流程：模型基于多视图观察（室内、桌面、户外）和对象查询，预测相机锚定的3D边界框参数（如中心点、尺寸、偏航角），最终生成统一的3D场景重建图。*

## 2.2. Main Contributions / Findings

The paper makes three primary contributions:

**1. Joint 3D Reconstruction for Spatial Evaluation:** `RECONSPATIAL` establishes a new evaluation paradigm where LVLMs are benchmarked on jointly recovering object-level 3D bounding boxes from real multi-view observations. Complementary Structure and Metric scores distinguish relative scene coherence from physical scale and placement.

**2. A Hierarchical Diagnostic Suite:** Covering indoor, tabletop, and outdoor scenes, the benchmark unifies **1,388 atomic spatial QA items**, **840 reconstruction instances**, and **346 offline navigation episodes** across four evaluation levels (Geometric Perception, Spatial Relations, Reconstruction, Navigation).

**3. Diagnostic Insights and Transferable Supervision:**
* A pervasive **Structure–Metric disparity** is uncovered across all 18 frontier models and all 54 model–domain combinations
* Controlled interventions show that **object-level metric depth** yields larger Metric gains than relational cues
* **Map substitution** experiments decouple spatial perception from planning competence, revealing navigation failures stem primarily from perceptual geometry
* **Spatial fine-tuning** confers broad transfer to both spatial and general vision-language benchmarks

  ---

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts

### Large Vision-Language Models (LVLMs)

An LVLM is an AI model that can process both images and text, generating responses that require understanding visual content. Think of it as a system that can "see" pictures and "read" questions, then answer using both modalities simultaneously. Examples include GPT-4V, Gemini, Claude with vision, and Qwen-VL. The key challenge for spatial reasoning is that these models receive **2D images** but must reason about **3D physical space**.

### Oriented 3D Bounding Boxes

A 3D bounding box is a cuboid that encloses an object in three-dimensional space. An **oriented** 3D bounding box additionally specifies the box's rotation (here, yaw angle about the gravity axis). It is characterized by:
* **Center** $\hat{c}_k \in \mathbb{R}^3$: the 3D coordinates of the box's center in meters
* **Size** $\hat{s}_k \in \mathbb{R}_+^3$: the side lengths (width, height, depth) along the object's own axes
* **Yaw** $\hat{\psi}_k$: the rotation angle about the vertical (gravity) axis

### Camera-Anchored Metric Coordinate Frame

This is a shared reference coordinate system anchored to a specific camera view:
* **+Y** points upward (against gravity)
* **Origin** is the vertical projection of the reference camera center onto the ground/floor/table surface
* **-Z** is the direction the reference camera looks (forward)
* **+X** is to the camera's right

  All predicted quantities are in **meters** (metric), making physical scale directly measurable.

### Multi-View Observations

When we photograph the same scene from different positions, each image captures a partial, viewpoint-dependent view. Combining multiple views allows us to triangulate depth, resolve occlusions, and reconstruct the full 3D layout. This is analogous to how humans use **stereo vision** and **motion parallax** to perceive depth.

### Structure vs. Metric Evaluation Axes

* **Structure** measures whether the model recovers the **relative spatial organization**—which objects are neighbors, their ordering along axes, and the overall shape. It is invariant to translation, rotation, and uniform scaling.
* **Metric** measures whether the model recovers **absolute physical geometry**—correct distances in meters, correct sizes, and correct positions relative to the camera. It penalizes any global scale correction needed.

  The key insight is that a model can get the relative layout right (Structure) while being completely wrong about physical scale (Metric), or vice versa.

### Atomic Spatial QA Tasks

These are individual, isolated questions probing specific spatial capabilities:
* **Pixel correspondence:** Matching the same physical point across two views
* **Camera pose:** Determining the relative direction and rotation of two cameras
* **Depth ordering:** Ranking objects by distance from a camera
* **Metric depth:** Estimating how far objects are in meters
* **Camera-anchored relation:** Direction of one object relative to another in camera coordinates
* **Object-anchored relation:** Direction relative to an object's own orientation
* **Distance ranking:** Ordering object pairs by inter-object distance
* **Object correspondence:** Identifying the same instance across views
* **Nearest object:** Finding which candidate is closest to a reference

## 3.2. Previous Works

### Static Spatial Benchmarks

* **SITE-Bench** (Wang et al., 2025): Evaluates spatial intelligence through isolated queries about relative direction, distance, and layout. Tests individual judgments but not joint scene coherence.
* **ViewSpatial-Bench** (Li et al., 2025a): Focuses on multi-perspective spatial localization in VLMs.
* **OmniSpatial** (Jia et al., 2026): A comprehensive spatial reasoning benchmark for VLMs.
* **MMSI-Bench** (Yang et al., 2026a): Evaluates multi-image spatial intelligence.
* **BLINK** (Fu et al., 2024): Tests whether MLLMs can "see" but not "perceive" spatial information.

### Embodied Benchmarks

* **OpenEQA** (Majumdar et al., 2024): Embodied question answering in simulated environments.
* **ESI-Bench** (Hong et al., 2026): Evaluates embodied spatial intelligence that closes the perception-action loop.
* **ESPIRE** (Zhao et al., 2026b): A diagnostic benchmark for embodied spatial reasoning.

### 3D Reconstruction-Oriented Benchmarks

* **IR3D-Bench** (Liu et al., 2025a): Evaluates VLM scene understanding as inverse rendering of synthetic single-image scenes.
* **Video2Layout** (Huang et al., 2025): Recall and reconstruct metric-grounded cognitive maps from video.
* **Blueprint-Bench** (Petersson et al., 2025): Compares spatial intelligence through 2D floor plans from apartment photographs.

### Key Formula from Related Work (Attention Mechanism)

While not directly from this paper, understanding LVLMs requires the self-attention mechanism that processes visual tokens:

\$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\$

Where $Q$ (query), $K$ (key), and $V$ (value) are matrices derived from input embeddings, and $d_k$ is the dimension of the key vectors. This mechanism allows the model to relate different image regions and text tokens, forming the basis of visual-semantic understanding that spatial reasoning builds upon.

## 3.3. Technological Evolution

The field of spatial evaluation for LVLMs has evolved through three phases:

1. **Phase 1 (2024–2025): Static QA Benchmarks.** Models were tested on isolated spatial judgments (e.g., "which is closer?", "what direction?"). These revealed basic spatial awareness but could not assess joint scene coherence.

2. **Phase 2 (2025–2026): Embodied and Interactive Benchmarks.** Evaluation shifted to simulated environments where models must perceive, navigate, and act. However, performance conflated perception with planning, control, and simulator-specific behaviors.

3. **Phase 3 (2026, this paper): Reconstruction-Based Evaluation.** `RECONSPATIAL` occupies a principled middle ground—requiring joint geometric reasoning from multi-view observations without the confounds of interactive execution or simulator-specific dynamics.

## 3.4. Differentiation Analysis

Compared to existing approaches, `RECONSPATIAL` is distinct in several ways:

| Aspect | Static QA (SITE, etc.) | Embodied (OpenEQA, etc.) | `RECONSPATIAL` |
|--------|----------------------|--------------------------|----------------|
| **Joint reasoning** | ✗ Individual queries only | Implicit in task success | ✓ Explicit joint 3D prediction |
| **Isolates spatial reasoning** | Partially | No (conflated with planning/control) | Yes (2D regions provided) |
| **Real-world data** | Mixed | Simulated | ✓ Real images (ScanNet, nuScenes, etc.) |
| **Metric geometry** | Rarely tested | Indirectly through interaction | ✓ Directly scored against GT boxes |
| **Diagnostic granularity** | Low | Very low (single success metric) | ✓ Four-level hierarchy with 9 atomic tasks |
| **Complementary axes** | Single score | Single score | ✓ Structure + Metric separation |

The core innovation is treating **reconstruction as the evaluation unit**—the scene must be jointly consistent, not just individually correct on isolated queries.

---

# 4. Methodology

## 4.1. Core Principle

The fundamental idea is: **a model that can correctly reconstruct a 3D scene from multiple views demonstrates spatial intelligence more completely than one that can only answer isolated spatial questions.** Reconstruction requires simultaneously satisfying all geometric constraints—relative positions, sizes, orientations, and absolute metric placement—making it a necessary and sufficient test for coherent spatial understanding.

The intuition: if a model knows which object is closer but places them at wrong absolute distances, it fails in practical applications (e.g., robot navigation). Conversely, if it knows correct distances but confuses which object is which, it also fails. Only joint geometric consistency passes both tests.

## 4.2. Problem Formulation (Step-by-Step with Integrated Formulas)

### Step 1: Input Specification

Let $\mathcal{V} = (I_1, \ldots, I_N)$ denote an ordered sequence of multi-view observations, with $I_1$ serving as the **reference view**. The model receives $N$ photographs of the same scene taken from different positions.

Let $\mathcal{Q} = \{q_k\}_{k=1}^K$ denote the target-object queries, where each query specifies:

\$
q_k = (u_k, j_k, \mathbf{b}_k, \ell_k)
\$

**Symbol explanation:**
* $u_k$: a unique object identifier (e.g., "dishwasher_1")
* $j_k$: the designated view number where the object is visible
* $\mathbf{b}_k$: the 2D bounding box of the object in view $I_{j_k}$
* $\ell_k$: the category label (e.g., "dishwasher")

  This design **controls for open-set detection**: by providing the 2D region and category, the model does not need to find objects itself—it must only determine their 3D geometry.

### Step 2: Required Output

Given $\mathcal{V}$ and $\mathcal{Q}$, the evaluated LVLM $F$ is required to output one oriented 3D bounding box for each queried object:

\$
\widehat{\mathcal{S}} = F(\mathcal{V}, \mathcal{Q}) = \{(u_k, \hat{\mathbf{c}}_k, \hat{\mathbf{s}}_k, \hat{\psi}_k)\}_{k=1}^{K}
\$

**Symbol explanation:**
* $\hat{c}_k \in \mathbb{R}^3$: the predicted center of the 3D box, in meters, in the gravity-aligned camera-anchored frame
* $\hat{s}_k \in \mathbb{R}_+^3$: the predicted side lengths [width, height, depth] in meters
* $\hat{\psi}_k$: the predicted yaw angle about the gravity axis (vertical)

  All quantities are expressed in **metres** in a gravity-aligned frame whose horizontal orientation is anchored to $I_1$. Its origin is the vertical projection of the reference-camera center onto the support surface.

### Step 3: Coordinate System Convention

The frame follows the three.js/glTF right-handed convention:
* **+Y** is up (against gravity); $y = 0$ is the floor/ground/table surface
* **Horizontal origin** $(x=0, z=0)$ is directly below the IMAGE-1 camera
* **-Z** is the direction IMAGE-1's camera looks (forward)
* **+X** is to IMAGE-1's right

## 4.3. Complementary Dimensions of Spatial Fidelity (Scoring Methodology)

The reconstruction is evaluated along two complementary axes. This is the methodological core of the paper.

### Structure Score

The Structure score tests whether the model recovers the **relative spatial organization** of the scene, invariant to planar translation, rotation, and uniform scale. It combines three components:

\$
S_{\text{str}} = \frac{1}{3}(S_{\text{adj}} + S_{\text{shape}} + S_{\text{ord}})
\$

**Where:**

**Component 1 — Adjacency ($S_{\text{adj}}$):** Measures whether the model correctly identifies which objects are spatial neighbors. Let $g_i, p_i \in \mathbb{R}^2$ be the horizontal `(x,z)` centers of the $n$ matched ground-truth and predicted objects. For their undirected $k$-nearest-neighbor edge sets $E_G, E_P$ (with `k = \min(3, n-1)`):

\$
r_{\text{adj}} = \frac{|E_G \cap E_P|}{|E_G \cup E_P|}
\$

This is simply the **Jaccard similarity** of the nearest-neighbor graphs—what fraction of edges are correctly predicted.

**Component 2 — Shape ($S_{\text{shape}}$):** Measures whether the model recovers the spatial arrangement (relative positions) after removing translation, rotation, and scale:

\$
r_{\text{shape}} = \max\left\{0, 1 - \frac{\sum_{i=1}^{n} \|g_i - \phi(p_i)\|_2}{n(D/2 + \epsilon)}\right\}
\$

**Symbol explanation:**
* $\phi(p) = aRp + t$ is a least-squares **planar similarity fit** (rotation $R \in \mathrm{SO}(2)$, uniform scale $a$, translation $t$) using the fixed object-ID correspondences
* $D$ is the diagonal of the ground-truth centers' axis-aligned bounding box (a normalization factor)
* $\epsilon = 1/10^9$ is a small constant for numerical stability
* The numerator measures residual distance after optimal alignment; the denominator normalizes by scene size

  Intuitively: we find the best rotation+scale+translation that maps predicted positions to ground-truth positions, then measure how much error remains.

**Component 3 — Axis Order ($S_{\text{ord}}$):** Measures whether the model preserves the correct ordering of objects along the three camera-anchored axes (left-right, front-back, up-down). This is computed using **Kendall's tau-b** (tie-adjusted rank correlation):

\$
S_{\text{ord}} = \frac{1}{3}(S_{\text{lr}} + S_{\text{fb}} + S_{\text{up}})
\$

For each axis:

\$
r_{\text{axis}} = \tau_b = \frac{N_c - N_d}{\sqrt{(N_c + N_d + T_G)(N_c + N_d + T_P)}}
\$

**Symbol explanation:**
* $N_c$: number of concordant pairs (predicted order matches GT order)
* $N_d$: number of discordant pairs (predicted order contradicts GT)
* $T_G$: pairs tied in ground truth (same coordinate value)
* $T_P$: pairs tied in predictions

  **Chance correction:** Each raw similarity $r_j$ is corrected against an empirical random-layout reference $b_j$:

\$
S_j = \text{clip}_{[0,1]}\left(\frac{r_j - b_j}{1 - b_j + \epsilon}\right)
\$

The reference $b_j$ averages 20 draws of random points within the GT bounding box. This ensures Structure measures agreement **beyond chance** rather than rewarding relations that arise in arbitrary layouts.

### Metric Score

The Metric score tests whether the model recovers **physical scale and camera-anchored placement**. It uses a single scale-only least-squares fit (no fitted rotation or translation):

\$
S_{\text{met}} = \frac{1}{3}(S_{\text{pos}} + S_{\text{viewIoU}} + S_{\text{scale}})
\$

**Component 1 — Position ($S_{\text{pos}}$):** The fitted scale $s$ is:

\$
s = \frac{\sum_i \langle G_i, P_i \rangle}{\sum_i \|P_i\|_2^2 + \epsilon}
\$

This is a standard **scalar projection** that finds the best global scale factor. Position accuracy then averages the fraction of matched objects localized within four thresholds:

\$
S_{\text{pos}} = \frac{1}{4n} \sum_{t \in \{0.1, 0.2, 0.4, 0.8\}} \sum_{i=1}^{n} \mathbf{1}[\|G_i - sP_i\|_2 < t \cdot R_g]
\$

**Symbol explanation:**
* $G_i, P_i \in \mathbb{R}^3$: matched ground-truth and predicted 3D centers
* $R_g = \sqrt{\frac{1}{n}\sum_i \|G_i - \bar{G}\|_2^2 + \epsilon}$: the ground-truth **radius of gyration** (a measure of scene extent)
* $\mathbf{1}[\cdot]$: indicator function (1 if condition met, 0 otherwise)
* Thresholds $\{0.1, 0.2, 0.4, 0.8\}$ × $R_g$ create four levels of tolerance

  **Component 2 — View IoU ($S_{\text{viewIoU}}$):** The same fitted scale is applied to predicted centers and box extents, then mean top-down and front-view polygon overlap is computed across objects.

**Component 3 — Scale ($S_{\text{scale}}$):** Penalizes the magnitude of the scale correction itself:

\$
S_{\text{scale}} = \max\left\{0, 1 - \frac{|\log \max(s, 1/10^6)|}{\log 2}\right\}
\$

**Symbol explanation:**
* $s$: the fitted global scale factor
* $\log \max(s, 10^{-6})$: log of the scale (clamped to avoid log(0))
* $\log 2$: normalization so that a 2× scale error gives $S_{\text{scale}} = 0$
* This explicitly rewards models whose predictions are already at correct physical scale

### Summary Table of Scoring Components

The following are the results from Table 1 of the original paper:

<table>
<thead>
<tr>
<th>Score</th>
<th>Component</th>
<th>Quantity tested</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">Structure</td>
<td>Adjacency</td>
<td>Jaccard agreement of local neighbor graphs</td>
</tr>
<tr>
<td>Shape</td>
<td>Residual after planar similarity alignment</td>
</tr>
<tr>
<td>Axis order</td>
<td>Chance-corrected Kendall order on three axes</td>
</tr>
<tr>
<td rowspan="3">Metric</td>
<td>Position</td>
<td>AP over normalized localization thresholds</td>
</tr>
<tr>
<td>View IoU</td>
<td>Mean top-down and front-view box overlap</td>
</tr>
<tr>
<td>Scale</td>
<td>Penalty for the fitted global scale correction</td>
</tr>
</tbody>
</table>

## 4.4. The Diagnostic Hierarchy (Four Evaluation Levels)

The benchmark organizes evaluation into four progressively integrated levels:

**Level 1 — Geometric Perception:** Tests fundamental cross-view geometric capabilities (pixel correspondence, camera pose, depth ordering, metric depth).

**Level 2 — Spatial Relations:** Tests relational understanding (camera-anchored directions, object-anchored directions, distance ranking, object correspondence, nearest object).

**Level 3 — Reconstruction:** Tests joint scene recovery via Structure and Metric scores on oriented 3D boxes.

**Level 4 — Navigation:** Tests path planning from multi-view observations to a target while avoiding obstacles.

The following figure (Figure 2 from the original paper) shows examples across all four levels:

![Figure 2: Examples across the four levels of RECONSPATIAL, with reconstruction scoring schematics and navigation annotations on the shown scene. Bold green options mark reference answers. Prompts are abbreviated; complete examples appear in Appendix A.5.](images/4.jpg)
*该图像是RECONSPATIAL基准测试的示意图，展示了四个层级的空间智能评估任务。L1和L2涵盖几何感知与空间关系等原子级问答；L3展示多视图输入到带结构及度量评分的3D重建输出；L4演示基于地图导航路径规划及碰撞检测。图中包含具体场景示例、参考答案选项及评估指标定义。*

## 4.5. Navigation Task Formulation

Navigation evaluates path planning independently of reconstruction. Each single-room episode provides multi-view observations, a starting viewpoint, and a visual target. The LVLM must predict an **egocentric path** $\widehat{P} = \{\widehat{p}_t\}_{t=1}^T$ on the ground plane relative to the starting viewpoint.

Success is defined as:

\$
\text{Success}(\mathcal{Q}) = \mathbf{1}[d(\mathbf{q}_T, \mathcal{G}) \leq 1\text{m}] \cdot \mathbf{1}[C_{\text{coll}}(\mathcal{Q}) = 1]
\$

**Symbol explanation:**
* $\mathbf{q}_T$: the final waypoint of the predicted path
* $\mathcal{G}$: the target footprint region
* $d(\cdot)$: distance function
* $C_{\text{coll}}$: an avoidability-aware collision check (returns 1 if no unavoidable collisions)
* Both arrival (within 1 meter of target) AND collision avoidance must be satisfied

  **Scale normalization** for leaderboard evaluation:

\$
s_{\text{nav}} = \frac{\|\mathbf{p}_T^*\|_2}{\|\widehat{\mathbf{p}}_T\|_2}, \quad \mathbf{q}_t = s_{\text{nav}} \widehat{\mathbf{p}}_t
\$

This aligns the predicted endpoint distance with the reference endpoint distance, isolating shape/direction errors from scale errors.

## 4.6. Geometric Information Injection Experiment

To diagnose which capabilities contribute to reconstruction, the paper augments prompts with two cue types:

* **Metric depth cues:** Specify object depths in meters along the reference camera's viewing axis
* **Relational cues:** Describe depth order, pairwise directions, distance ranks, and camera motion

  This tests whether providing specific geometric information improves the corresponding aspect of reconstruction.

## 4.7. Layout Verification and Revision

Two additional diagnostic tasks:

* **Verification:** Given two rendered layouts (one correct, one perturbed), select the correct one using scene photographs
* **Revision:** Given photographs and a previous (incorrect) reconstruction, attempt to improve it—optionally with a rendering of the estimate

## 4.8. Spatial Fine-Tuning

The authors fine-tune Qwen3.6-35B-A3B on up to 50k spatial examples spanning Geometric Perception, Spatial Relations, and Reconstruction. Reasoning traces are generated by Qwen3.8-Max and filtered against ground truth. This tests whether spatial supervision transfers to broader capabilities.

---

# 5. Experimental Setup

## 5.1. Datasets

`RECONSPATIAL` draws from established real-world datasets across three domains:

### Indoor Scenes
* **ScanNet** (Dai et al., 2017): Richly-annotated 3D reconstructions of indoor scenes with RGB-D data, camera poses, and object-level annotations
* **CA-1M** (Lazarow et al., 2025): Cubify Anything dataset for scaling indoor 3D object detection
* **EmbodiedScan** annotations (Wang et al., 2024a): Oriented 3D box annotations for ScanNet

### Tabletop Scenes
* **YCB-Video** (Xiang et al., 2018): Video dataset of YCB objects for 6D pose estimation
* **T-LESS** (Hodaň et al., 2017): RGB-D dataset for 6D pose of texture-less objects
* **HomebrewedDB** (Kaskman et al., 2019): RGB-D dataset for 6D pose estimation
* **NOCS** (Wang et al., 2019): Normalized Object Coordinate Space dataset

### Outdoor Scenes
* **nuScenes** (Caesar et al., 2020): A multimodal autonomous driving dataset with 6 surround cameras

### Navigation
* **ScanNet** images and camera trajectories, with obstacle maps from EmbodiedScan

  The following figure (Figure 1(b) from the original paper) shows the task distribution across the four evaluation levels:

  ![该图像是RECONSPATIAL基准测试的层级结构图，展示了2,574个样本实例。图表将评估分为几何感知、空间关系、导航和重建四大类，并细分为具体任务（如碰撞避免导航、相机锚定关系等）。扇区大小代表评估权重，标签显示各类别的具体样本数量。](images/2.jpg)
  *该图像是RECONSPATIAL基准测试的层级结构图，展示了2,574个样本实例。图表将评估分为几何感知、空间关系、导航和重建四大类，并细分为具体任务（如碰撞避免导航、相机锚定关系等）。扇区大小代表评估权重，标签显示各类别的具体样本数量。*

### Data Composition

The following are the results from Table 5 of the original paper:

| Task | Domain | Instances | Views | Chance (%) |
|------|--------|-----------|-------|------------|
| **L1: Geometric Perception** | | | | |
| Pixel correspondence | Indoor | 56 | 2 | 16.8 |
| | Tabletop | 118 | | |
| | Outdoor | 42 | | |
| Camera pose | Indoor, outdoor | 361 | 2 | 15.6 |
| Depth ordering | Indoor | 55 | 2 | 12.5 |
| Metric depth | Indoor | 107 | 2 | 31.2 |
| **L2: Spatial Relations** | | | | |
| Camera-anchored relation | Indoor | 227 | 2 | 12.5 |
| Object-anchored relation | Indoor | 63 | 2 | 12.5 |
| Distance ranking | Indoor | 197 | 2 | 16.7 |
| Object correspondence | Indoor | 66 | 2–6 | 20.7 |
| Nearest object | Indoor | 96 | 3 | 25.0 |
| **L3: Scene Reconstruction** | | | | |
| Oriented-box reconstruction | Indoor | 475 | 2/8 | — |
| | Tabletop | 89 | 2 | — |
| | Outdoor | 276 | 6 | — |
| **L4: Navigation** | | | | |
| Offline path prediction | Indoor | 346 | 11–23 | — |

## 5.2. Evaluation Metrics

### Structure Score
- **Conceptual Definition:** Measures whether the model recovers the correct relative spatial organization of objects—neighbors, arrangement shape, and ordering along axes—regardless of absolute position, orientation, or scale.
- **Formula:** $S_{\text{str}} = \frac{1}{3}(S_{\text{adj}} + S_{\text{shape}} + S_{\text{ord}})$ (detailed in Section 4.3 above)
- **Range:** [0, 1], higher is better

### Metric Score
- **Conceptual Definition:** Measures whether the model recovers correct physical scale, absolute camera-anchored positions, and box extents. Unlike Structure, it is NOT invariant to scale or translation.
- **Formula:** $S_{\text{met}} = \frac{1}{3}(S_{\text{pos}} + S_{\text{viewIoU}} + S_{\text{scale}})$ (detailed in Section 4.3 above)
- **Range:** [0, 1], higher is better

### Atomic Task Accuracy
- **Conceptual Definition:** Exact multiple-choice accuracy for each of the nine atomic spatial tasks.
- **Formula:** $\text{Accuracy} = \frac{\text{Number of correct answers}}{\text{Total number of questions}}$
- **Range:** [0, 1]

### Navigation Success
- **Conceptual Definition:** The fraction of episodes where the predicted path both arrives within 1 meter of the target AND avoids all obstacles.
- **Formula:** $\text{Success} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{1}[\text{arrival}_t] \cdot \mathbf{1}[\text{no collision}_t]$
- **Range:** [0, 1]

### Overall Score
- **Conceptual Definition:** Equally weights the four capability levels: $\text{Overall} = \frac{1}{4}(\text{GP} + \text{SR} + \text{Recon} + \text{Nav})$
- Reconstruction itself equally averages Structure and Metric across the three domains.

## 5.3. Baselines (Evaluated Models)

The paper evaluates **18 frontier LVLMs**, representing the current state of the art:

* **OpenAI:** GPT-6-Astra, GPT-5.6-Sol, GPT-5.5
* **Google DeepMind:** Gemini-3.1-Pro, Gemini-3.5-Flash, Gemini-3.7-Flash, Gemini-3.8-Flash
* **Anthropic:** Claude-Opus-4.7, Claude-Opus-4.8, Claude-Opus-5, Claude-Fable-5
* **Alibaba (Qwen):** Qwen3.7-Plus, Qwen3.8-Max
* **Moonshot AI:** Kimi-K3
* **ByteDance:** Doubao-Seed-2.1-Pro
* **xAI:** Grok-4.6
* **Zhipu AI:** GLM-5.3-Flash
* **MiniMax:** MiniMax-M3

  All models use the same task definitions, parser, and scoring protocol, ensuring fair comparison.

---

# 6. Results & Analysis

## 6.1. Core Results Analysis

### Main Benchmark Landscape

The following are the complete results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="5">Geometric Perception</th>
<th colspan="5">Spatial Relations</th>
<th colspan="3">Reconstruction</th>
<th rowspan="2">Nav.</th>
<th rowspan="2">Overall</th>
</tr>
<tr>
<th>PC</th>
<th>CP</th>
<th>DO</th>
<th>MD</th>
<th>Avg.</th>
<th>Rel</th>
<th>Allo</th>
<th>Dist</th>
<th>OC</th>
<th>Near</th>
<th>Avg.</th>
<th>S</th>
<th>M</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td><b>GPT-6-Astra</b></td>
<td><b>87.9</b></td>
<td><b>70.8</b></td>
<td><b>89.1</b></td>
<td><b>53.6</b></td>
<td><b>75.3</b></td>
<td><b>53.3</b></td>
<td>50.8</td>
<td><b>61.4</b></td>
<td>72.7</td>
<td>74.0</td>
<td><b>62.4</b></td>
<td><b>81.4</b></td>
<td><b>58.7</b></td>
<td><b>70.0</b></td>
<td><b>30.3</b></td>
<td><b>59.5</b></td>
</tr>
<tr>
<td>Qwen3.8-Max</td>
<td>74.0</td>
<td>56.2</td>
<td>83.3</td>
<td>47.1</td>
<td>65.2</td>
<td>50.2</td>
<td><b>60.3</b></td>
<td>54.3</td>
<td><b>67.7</b></td>
<td>61.5</td>
<td>58.8</td>
<td>68.5</td>
<td>36.7</td>
<td>52.6</td>
<td>17.1</td>
<td>48.4</td>
</tr>
<tr>
<td>Kimi-K3</td>
<td>63.3</td>
<td>50.6</td>
<td>72.7</td>
<td>48.0</td>
<td>58.6</td>
<td>36.1</td>
<td>42.9</td>
<td>49.2</td>
<td>65.2</td>
<td>52.1</td>
<td>49.1</td>
<td>68.9</td>
<td>32.7</td>
<td>50.8</td>
<td>21.7</td>
<td>45.1</td>
</tr>
<tr>
<td>Gemini-3.8-Flash</td>
<td>64.2</td>
<td>54.1</td>
<td>70.9</td>
<td>49.5</td>
<td>59.7</td>
<td>41.9</td>
<td>23.8</td>
<td>65.0</td>
<td>66.7</td>
<td>65.6</td>
<td>52.6</td>
<td>66.4</td>
<td>37.6</td>
<td>52.0</td>
<td>12.1</td>
<td>44.1</td>
</tr>
<tr>
<td>GPT-5.6-Sol</td>
<td>56.7</td>
<td>50.9</td>
<td>72.7</td>
<td>41.8</td>
<td>55.5</td>
<td>42.5</td>
<td>34.9</td>
<td>34.0</td>
<td>53.0</td>
<td>46.9</td>
<td>42.3</td>
<td>71.3</td>
<td>41.5</td>
<td>56.4</td>
<td>21.7</td>
<td>44.0</td>
</tr>
<tr>
<td>Claude-Opus-5</td>
<td>58.1</td>
<td>51.9</td>
<td>74.6</td>
<td>29.6</td>
<td>53.6</td>
<td>48.0</td>
<td>47.6</td>
<td>54.3</td>
<td>47.0</td>
<td>59.4</td>
<td>51.3</td>
<td>68.1</td>
<td>38.9</td>
<td>53.5</td>
<td>17.3</td>
<td>43.9</td>
</tr>
<tr>
<td>Claude-Fable-5</td>
<td>55.4</td>
<td>46.4</td>
<td>69.1</td>
<td>38.8</td>
<td>52.4</td>
<td>39.2</td>
<td>44.4</td>
<td>45.7</td>
<td>42.4</td>
<td>65.6</td>
<td>47.5</td>
<td>68.7</td>
<td>39.4</td>
<td>54.1</td>
<td>16.2</td>
<td>42.5</td>
</tr>
<tr>
<td>Gemini-3.7-Flash</td>
<td>63.7</td>
<td>52.7</td>
<td>58.2</td>
<td>46.6</td>
<td>55.3</td>
<td>42.3</td>
<td>25.4</td>
<td>53.3</td>
<td>69.7</td>
<td>55.2</td>
<td>49.2</td>
<td>53.7</td>
<td>33.6</td>
<td>43.6</td>
<td>16.2</td>
<td>41.1</td>
</tr>
<tr>
<td>GLM-5.3-Flash</td>
<td>44.6</td>
<td>45.9</td>
<td>74.6</td>
<td>49.2</td>
<td>53.6</td>
<td>31.7</td>
<td>23.8</td>
<td>50.8</td>
<td>47.0</td>
<td>50.0</td>
<td>40.7</td>
<td>68.3</td>
<td>37.2</td>
<td>52.8</td>
<td>15.6</td>
<td>40.7</td>
</tr>
<tr>
<td>GPT-5.5</td>
<td>40.9</td>
<td>45.8</td>
<td>74.6</td>
<td>46.1</td>
<td>51.9</td>
<td>34.4</td>
<td>41.3</td>
<td>40.6</td>
<td>51.5</td>
<td>45.8</td>
<td>42.7</td>
<td>65.0</td>
<td>28.6</td>
<td>46.8</td>
<td>17.9</td>
<td>39.8</td>
</tr>
<tr>
<td>Doubao-Seed-2.1-Pro</td>
<td>47.9</td>
<td>46.0</td>
<td>63.6</td>
<td>45.3</td>
<td>50.7</td>
<td>33.0</td>
<td>7.9</td>
<td>44.2</td>
<td>74.2</td>
<td>56.2</td>
<td>43.1</td>
<td>63.8</td>
<td>30.2</td>
<td>47.0</td>
<td>17.1</td>
<td>39.5</td>
</tr>
<tr>
<td>Grok-4.6</td>
<td>32.1</td>
<td>45.9</td>
<td>80.0</td>
<td>43.6</td>
<td>50.4</td>
<td>33.9</td>
<td>41.3</td>
<td>42.1</td>
<td>59.1</td>
<td>50.0</td>
<td>45.3</td>
<td>63.3</td>
<td>29.4</td>
<td>46.4</td>
<td>15.6</td>
<td>39.4</td>
</tr>
<tr>
<td>Gemini-3.1-Pro</td>
<td>44.6</td>
<td>43.6</td>
<td>60.0</td>
<td>36.3</td>
<td>46.1</td>
<td>28.2</td>
<td>38.1</td>
<td>26.9</td>
<td>43.9</td>
<td>36.5</td>
<td>34.7</td>
<td>62.3</td>
<td>29.6</td>
<td>45.9</td>
<td>11.8</td>
<td>34.6</td>
</tr>
<tr>
<td>Gemini-3.5-Flash</td>
<td>48.4</td>
<td>46.9</td>
<td>43.6</td>
<td>36.9</td>
<td>44.0</td>
<td>33.9</td>
<td>31.8</td>
<td>37.1</td>
<td>63.6</td>
<td>49.0</td>
<td>43.1</td>
<td>49.1</td>
<td>32.9</td>
<td>41.0</td>
<td>10.1</td>
<td>34.6</td>
</tr>
<tr>
<td>Qwen3.7-Plus</td>
<td>37.7</td>
<td>41.3</td>
<td>65.5</td>
<td>33.4</td>
<td>44.5</td>
<td>30.4</td>
<td>46.0</td>
<td>32.5</td>
<td>53.0</td>
<td>33.3</td>
<td>39.1</td>
<td>52.7</td>
<td>19.6</td>
<td>36.1</td>
<td>13.3</td>
<td>33.3</td>
</tr>
<tr>
<td>Claude-Opus-4.8</td>
<td>29.8</td>
<td>38.0</td>
<td>56.4</td>
<td>31.3</td>
<td>38.9</td>
<td>26.1</td>
<td>25.4</td>
<td>37.6</td>
<td>28.8</td>
<td>35.4</td>
<td>30.7</td>
<td>55.5</td>
<td>24.3</td>
<td>39.9</td>
<td>9.8</td>
<td>29.8</td>
</tr>
<tr>
<td>Claude-Opus-4.7</td>
<td>29.3</td>
<td>36.6</td>
<td>40.0</td>
<td>34.1</td>
<td>35.0</td>
<td>29.2</td>
<td>23.8</td>
<td>31.0</td>
<td>40.9</td>
<td>26.0</td>
<td>30.2</td>
<td>53.9</td>
<td>21.1</td>
<td>37.5</td>
<td>10.1</td>
<td>28.2</td>
</tr>
<tr>
<td>MiniMax-M3</td>
<td>30.7</td>
<td>37.5</td>
<td>50.9</td>
<td>40.5</td>
<td>39.9</td>
<td>25.6</td>
<td>11.1</td>
<td>26.4</td>
<td>18.2</td>
<td>28.1</td>
<td>21.9</td>
<td>50.7</td>
<td>18.2</td>
<td>34.4</td>
<td>9.2</td>
<td>26.4</td>
</tr>
</tbody>
</table>

### Key Observations from Table 2:

1. **GPT-6-Astra dominates** with 59.5 Overall, leading all four levels
2. **Navigation is universally difficult:** Even GPT-6-Astra succeeds in only 30.3% of episodes
3. **The Structure-Metric gap is pervasive:** Every model shows Structure >> Metric
4. **Close aggregate scores mask divergent competencies:** Claude-Fable-5 ranks 3rd in reconstruction (54.1) but drops to 7th Overall (42.5)

### The Structure–Metric Gap

The following figure (Figure 3 from the original paper) shows Structure–Metric gaps by domain across all 18 models:

![Figure 3: Structure–Metric gaps by domain across eighteen models, ordered as in Table 2. Bars show Structure minus Metric in percentage points. All 54 gaps are positive, with tabletop scenes showing the largest gap for every model.](images/5.jpg)
*该图像是图3，展示了18个大型视觉语言模型在室内、桌面和户外三种环境下的结构-度量差距。柱状图表示Structure与Metric得分的百分比差值，所有54组数据均为正值，且桌面场景对每个模型均显示出最大的差距。*

**Critical finding:** All **54 model–domain combinations** show a positive gap (Structure > Metric). The gap is largest on **tabletop scenes** for every model. This means:
- Models can understand "what goes where relative to what" (Structure)
- But fail at "how far apart they actually are in meters" (Metric)
- This failure is most severe when objects are small (tabletop), because a modest absolute scale error becomes a large relative error

## 6.2. Diagnostic Analysis Results

### Atomic Capabilities and Reconstruction (Partial Correlations)

The paper computes partial correlations controlling for the mean score on the other eight atomic tasks, isolating task-specific associations:

* **Camera pose ↔ View IoU:** partial $r = 0.62$ — understanding camera geometry directly supports box overlap accuracy
* **Depth ordering ↔ Front-back layout:** partial $r = 0.63$ — depth ordering ability tracks front-back consistency
* **Pixel correspondence ↔ Metric:** partial $r = 0.46$ but barely with adjacency $r = 0.01$ — detailed cross-view matching is more closely linked to metric geometry than to local neighbor relations

  This last finding is particularly insightful: it shows that the geometric demands of joint reconstruction are **task-specific**, not just a function of overall spatial ability.

### Geometric Information Injection

The following figure (Figure 4 from the original paper) shows the results:

![该图像是展示不同大视觉语言模型在结构（Structure）与度量（Metric）重建任务上性能变化的柱状图。图表对比了“度量深度线索”与“关系线索”对GPT-5、GPT-6、Qwen及Gemini等模型的影响，显示模型在结构感知上普遍提升，而在精确度量定位上表现参差不齐，部分模型在引入关系线索后性能反而下降。](images/6.jpg)

**Key findings from injection experiments:**
* Both cue types improve Structure (+7.3 to +20.1 points)
* **Metric depth cues** produce larger and more consistent Metric gains (+9.5 to +18.1) across all four models
* **Relational cues** change Metric by only -4.5 to +4.3, despite conveying scene scale through camera translation
* Supplying both true depth AND camera pose still leaves 0.28m mean position error (down from 0.65m)—lateral position, size, and orientation still require inference

  This demonstrates that **metric depth is the critical bottleneck** for physical-scale reconstruction.

### Layout Verification vs. Revision

The following are the results from Table 11(a) of the original paper:

<table>
<thead>
<tr>
<th>Model</th>
<th>With photos</th>
<th>Without photos</th>
</tr>
</thead>
<tbody>
<tr>
<td>GPT-5.6-Sol</td>
<td><b>95.0</b></td>
<td>72.5</td>
</tr>
<tr>
<td>Claude-Opus-4.8</td>
<td><b>97.5</b></td>
<td>60.0</td>
</tr>
<tr>
<td>Gemini-3.1-Pro</td>
<td><b>97.4</b></td>
<td>59.5</td>
</tr>
<tr>
<td>Gemini-3.5-Flash</td>
<td><b>97.2</b></td>
<td>54.1</td>
</tr>
</tbody>
</table>

And from Table 11(b):

| Condition | Structure | Metric |
|-----------|-----------|--------|
| Original | 65.5 | 43.5 |
| Text-only revision | 65.9 | 44.0 |
| Rendered revision | 65.8 | 43.7 |

**Critical insight:** Models can **verify** layouts with 95–97.5% accuracy (they can identify errors), but **revision** provides essentially no Metric improvement (+0.2 to +0.5 points). Adding a rendering of the estimate provides no additional gain (-0.3 points). This means **recognizing errors ≠ correcting them**—the revision task requires coordinated changes to positions, sizes, and orientations simultaneously.

### Navigation Map Injection

The following are the results from Table 3 of the original paper:

| Model | Images | Self-map | GT map | GT + target ID |
|-------|--------|----------|--------|----------------|
| GPT-5.6-Sol | 15.6 | 15.6 | 85.3 | 90.5 |
| GPT-6-Astra | 22.5 | 35.5 | 97.1 | 97.4 |
| Qwen3.8-Max | 9.5 | 11.0 | 66.2 | 78.6 |
| Gemini-3.8-Flash | 11.8 | 18.2 | 82.1 | 79.8 |

**Key findings:**
* Self-maps improve navigation in 3 of 4 models (GPT-5.6-Sol unchanged)
* GT maps boost success by **55.2 to 69.7 percentage points** over images alone
* With GT + target ID, arrival is nearly perfect (99–100%)—remaining failures are **collisions**
* This proves navigation failures stem primarily from **perceptual geometry** (wrong map), not **planning logic**

## 6.3. Scorer Robustness

The following are the results from Table 6 of the original paper (scorer controls):

| Control | Structure | Metric | Pos. | View IoU | Scale |
|---------|-----------|--------|------|----------|-------|
| GT copy | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Shuffled boxes | 8.7 | 23.2 | 12.8 | 8.2 | 48.6 |
| Depth flattened | 50.2 | 63.9 | 34.3 | 57.3 | 100.0 |
| Random scale | 100.0 | 76.9 | 100.0 | 100.0 | 30.6 |
| Shuffled + scale | 8.9 | 15.2 | 12.9 | 8.4 | 24.4 |

**Validation:** These controls confirm each score responds to its intended property:
- Random rescaling leaves Structure at 100.0 (invariant) but lowers Metric to 76.9
- Depth flattening lowers both (affects both relative and absolute geometry)
- A fully corrupted prediction scores lower on Structure (8.9) than Metric (15.2), proving the gap doesn't arise from Metric having a lower floor

## 6.4. Spatial Fine-Tuning Transfer

The following are the results from Table 4 of the original paper:

<table>
<thead>
<tr>
<th colspan="12">(a) Spatial benchmarks (%)</th>
</tr>
<tr>
<th>Variant</th>
<th>SITE</th>
<th>BLINK</th>
<th>View Spatial</th>
<th>ERQA</th>
<th>Omni Spatial</th>
<th>3DSR</th>
<th>MMSI</th>
<th>Emb Spatial</th>
<th>SITE Video</th>
<th>Ref Spatial</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td>Base</td>
<td>56.48</td>
<td>68.15</td>
<td>48.72</td>
<td>58.25</td>
<td>57.99</td>
<td>64.41</td>
<td>38.50</td>
<td>82.72</td>
<td>71.26</td>
<td>63.36</td>
<td>60.98</td>
</tr>
<tr>
<td>SFT 10k</td>
<td>63.12</td>
<td>73.82</td>
<td>52.92</td>
<td>59.75</td>
<td>62.95</td>
<td>67.09</td>
<td>39.82</td>
<td>83.74</td>
<td>72.12</td>
<td>65.46</td>
<td>64.08</td>
</tr>
<tr>
<td>SFT 20k</td>
<td><b>64.71</b></td>
<td><b>76.62</b></td>
<td>53.57</td>
<td>60.75</td>
<td>62.56</td>
<td><b>68.66</b></td>
<td><b>42.42</b></td>
<td>84.18</td>
<td><b>73.22</b></td>
<td>63.45</td>
<td>65.01</td>
</tr>
<tr>
<td>SFT 50k</td>
<td><b>65.54</b></td>
<td>75.42</td>
<td><b>54.20</b></td>
<td><b>62.75</b></td>
<td>62.30</td>
<td>68.53</td>
<td><b>42.50</b></td>
<td><b>84.56</b></td>
<td>72.84</td>
<td>62.64</td>
<td><b>65.13</b></td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th colspan="10">(b) General benchmarks (%)</th>
</tr>
<tr>
<th rowspan="2">Variant</th>
<th colspan="2">Multimodal knowledge</th>
<th colspan="2">Visual reasoning</th>
<th colspan="2">Charts and diagrams</th>
<th colspan="2">Scene/perceptual</th>
<th rowspan="2">Avg.</th>
</tr>
<tr>
<th>MMMU</th>
<th>MMBench CN</th>
<th>Visual Puzzles</th>
<th>Baby Vision</th>
<th>CharXiv</th>
<th>AI2D</th>
<th>Real WorldQA</th>
<th>Hallusion Bench</th>
</tr>
</thead>
<tbody>
<tr>
<td>Base</td>
<td>80.89</td>
<td>89.94</td>
<td>53.42</td>
<td>24.23</td>
<td>74.70</td>
<td>92.26</td>
<td>82.75</td>
<td>78.55</td>
<td>72.09</td>
</tr>
<tr>
<td>SFT 10k</td>
<td>81.56</td>
<td>90.79</td>
<td><b>63.36</b></td>
<td><b>30.67</b></td>
<td>76.30</td>
<td>92.55</td>
<td>82.88</td>
<td>76.34</td>
<td>74.30</td>
</tr>
<tr>
<td>SFT 20k</td>
<td>82.00</td>
<td>90.94</td>
<td>62.24</td>
<td>27.06</td>
<td><b>78.10</b></td>
<td><b>92.78</b></td>
<td>83.01</td>
<td>78.13</td>
<td>74.28</td>
</tr>
<tr>
<td>SFT 50k</td>
<td><b>82.56</b></td>
<td><b>91.56</b></td>
<td>61.30</td>
<td>27.84</td>
<td>77.00</td>
<td><b>92.78</b></td>
<td><b>83.66</b></td>
<td><b>79.92</b></td>
<td><b>74.58</b></td>
</tr>
</tbody>
</table>

And on RECONSPATIAL itself (Table 4c):

| Configuration | GP Avg. | SR Avg. | Recon S | Recon M | Recon Avg. | Nav. | Overall |
|---------------|---------|---------|---------|---------|------------|------|---------|
| Base | 38.44 | 20.03 | 42.52 | 19.48 | 31.00 | 8.10 | 24.39 |
| Spatial SFT (10k) | 49.29 | 35.91 | 50.11 | 26.48 | 38.29 | **11.80** | 33.82 |
| Spatial SFT (20k) | 50.43 | 40.87 | 52.70 | 26.33 | 39.52 | 8.40 | 34.80 |
| Spatial SFT (50k) | **54.22** | **43.37** | **54.74** | **26.60** | **40.67** | 10.40 | **37.17** |

**Key findings:**
* **9 of 10 spatial benchmarks** and **all 8 general benchmarks** improve
* Mean spatial score rises from 60.98 to 65.13 (+4.15 points)
* VisualPuzzles gains 7.9 points, BabyVision gains 3.6 points—demonstrating **broad transfer**
* Most external transfer gains are already present at **10k examples**
* On RECONSPATIAL: monotonic gains in GP, SR, and Reconstruction; navigation varies non-monotonically

## 6.5. Qualitative Analysis

The following figure (Figure 5 from the original paper) shows reconstruction examples across three domains:

![Figure 5: Reconstruction examples across three domains. Columns compare reference geometry and four models; each scene uses shared metric axes. All 8 indoor, 2 tabletop, and 6 outdoor input views are shown in order above the corresponding reconstructions. Upper and lower geometry views show 3D boxes and ground-plane footprints. Dashed footprints denote GT and triangles mark the reference origin. S/M denote Structure/Metric.](images/7.jpg)

**Critical observations:**
* **Indoor:** Qwen3.8-Max preserves recognizable object clusters (Structure: 75.7) but scores only 5.3 on Metric, with mean position error of 1.82m
* **Tabletop:** All four models recover plausible arrangements, but only GPT-6-Astra is markedly more accurate in metric placement
* **Outdoor:** Models preserve the barrier ordering but differ in absolute placement; Qwen3.8-Max has a mean position error of 9.02m despite Structure 86.1

  These examples vividly illustrate that **recognizable scene organization can coexist with large camera-relative errors**—the essence of the Structure-Metric gap.

---

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary

`RECONSPATIAL` establishes multi-view 3D scene reconstruction as a principled benchmark that bridges local spatial perception with holistic scene coherence and downstream planning. The key findings are:

1. **A persistent, universal Structure–Metric gap exists** across all 18 frontier LVLMs and all 54 model–domain combinations, with tabletop scenes showing the largest gap
2. **Relational consistency alone does not ensure metric accuracy**—knowing which objects are neighbors doesn't mean placing them at correct distances
3. **Metric depth is the primary bottleneck** for physical-scale reconstruction; injection experiments confirm this
4. **Navigation failures stem from perceptual geometry, not planning logic**—map substitution eliminates most failures
5. **Cross-view spatial fine-tuning confers broad transfer** to both spatial and general vision-language benchmarks, with most gains at 10k examples

## 7.2. Limitations & Future Work

The authors acknowledge three limitations:

1. **Representation granularity:** Physical objects are represented via oriented 3D bounding boxes, omitting fine-grained surface meshes, articulated parts, and continuous free-space occupancy. A sofa with complex curvature cannot be perfectly described by a single box.

2. **Navigation scope:** Evaluation focuses on offline, open-loop planning within single rooms to decouple execution noise, leaving **closed-loop recovery** and **multi-room exploration** unexamined. Real embodied agents must handle dynamic obstacles, partial observability, and multi-floor navigation.

3. **Fine-tuning generality:** Spatial fine-tuning was evaluated on a single model family (Qwen). Scaling these evaluations to **broader architectures** and **interactive physical environments** remains open.

## 7.3. Personal Insights & Critique

### Strengths of the Paper

* **Conceptual elegance:** The insight that reconstruction is the natural "joint" evaluation unit for spatial intelligence is both simple and powerful. It sidesteps the confounds of both static QA (too narrow) and embodied evaluation (too entangled).
* **Diagnostic depth:** The four-level hierarchy with partial correlations, information injection, verification/revision, and map substitution provides a truly multi-angle diagnosis rather than a single leaderboard number.
* **Honest reporting:** The paper shows that even the best model (GPT-6-Astra) fails at navigation (30.3%), and that models can detect errors (97% verification) but cannot fix them (revision ≈ no improvement). This is a sobering and scientifically honest finding.
* **Robustness:** Scorer controls, sensitivity analyses (Table 7 showing stable rankings under alternative weighting), and domain-balanced aggregation all strengthen the evaluation's validity.

### Potential Issues and Unverified Assumptions

1. **The "controlled detection" assumption:** By providing 2D bounding boxes, the paper claims to "control for open-set detection." However, this also removes the challenge of **instance disambiguation** in cluttered scenes, which is itself a spatial reasoning problem. In real applications, models must first find objects before placing them.

2. **Box representation limitation:** Oriented 3D boxes are a coarse abstraction. Two objects can have identical box parameters but vastly different spatial relationships (e.g., nested objects, objects with irregular shapes). The benchmark may underestimate the difficulty of true 3D scene understanding while simultaneously being too demanding in cases where boxes poorly represent objects.

3. **The Structure-Metric gap interpretation:** While the gap is real and well-documented, its causal interpretation requires care. The paper attributes it to "metric depth" being the bottleneck. However, an alternative explanation is that LVLMs are trained primarily on 2D data and simply lack a robust mechanism for metric scale calibration—this is a training data issue, not necessarily a "depth ordering" issue. The injection experiment partially addresses this but uses a small number of models and a single domain (ScanNet).

4. **Navigation evaluation design:** The offline, open-loop setting is appropriate for isolating planning from execution, but it may create an artificially easy problem. In closed-loop settings, models must handle their own path errors accumulating, which could reveal different failure modes. The 30.3% navigation success rate for GPT-6-Astra is alarming but may be partly attributable to the difficulty of free-form numerical path output rather than spatial reasoning per se.

5. **Fine-tuning transfer scope:** The spatial fine-tuning uses reasoning traces generated by Qwen3.8-Max, which is a model already near the top of the benchmark. The improvement may partly reflect distillation from a stronger model rather than emergent transfer. The non-monotonic navigation performance with data scale (8.1 → 11.8 → 8.4 → 10.4) suggests that spatial supervision alone is insufficient for planning.

### Broader Implications

This paper suggests a fundamental roadmap for embodied AI: **metric spatial perception is the bottleneck, not planning logic.** If models could reconstruct scenes at correct physical scale, navigation success would jump from 15–30% to 85–97% (as shown by GT map injection). This implies that future research should focus on:
- Training objectives that explicitly reward metric accuracy (not just relative structure)
- Architectural modifications that support scale-invariant geometric reasoning
- Integration of sensor fusion (depth cameras, IMU) to anchor metric predictions
- Curriculum learning that progresses from Structure to Metric tasks

  The paper's most important takeaway for the field: **spatial intelligence is not monolithic.** A model that "understands space" in terms of relative layout may still be fundamentally unable to navigate the physical world at correct scale. This decomposition (Structure vs.