# PhyEdit: Towards Real-World Object Manipulation via Physically-Grounded Image Editing

Ruihang Xu
Zhejiang University
Hangzhou, China
ruihangxu@zju.edu.cn Dewei Zhou
Zhejiang University
Hangzhou, China
zdw1999@zju.edu.cn Fan Ma
Zhejiang University
Hangzhou, China
mafan@zju.edu.cn Xiaolong Shen
Zhejiang University
Hangzhou, China
sxlongcs@zju.edu.cn Yi Yang
Zhejiang University
Hangzhou, China
yangyics@zju.edu.cn

![](images/1.jpg)  
Let the dexterous hand pick up the pen, move it to the bottom-left of the paper.

![](images/2.jpg)  
Have the man smile with his mouth open, thrust the GPU forward and tilt it slightly.

![](images/3.jpg)

![](images/4.jpg)

![](images/5.jpg)  
Use the specific LEGO blocks to form a pen at the specific position.

![](images/6.jpg)  
Inputs

![](images/7.jpg)

![](images/8.jpg)  
Ours

![](images/9.jpg)  
Nano Banana Pro  

Figure 1: Comparison of image editing results on three physical scenarios between our PhyEdit and Nano Banana Pro [10]

## Abstract

Achieving physically accurate object manipulation in image editing is essential for its potential applications in interactive world models. However, existing visual generative models often fail at precise spatial manipulation, resulting in incorrect scaling and positioning of objects. This limitation primarily stems from the lack of explicit mechanisms to incorporate 3D geometry and perspective projection. To achieve accurate manipulation, we develop PhyEdit, an image editing framework that leverages explicit geometric simulation as contextual 3D-aware visual guidance. By combining this plug-and-play 3D prior with joint 2D–3D supervision, our method effectively improves physical accuracy and manipulation consistency. To support this method and evaluate performance, we present a real-world dataset, RealManip-40K, for 3D-aware object manipulation featuring paired images and depth annotations. We also propose ManipEval, a benchmark with multi-dimensional metrics to evaluate 3D spatial control and geometric consistency. Extensive experiments show that our approach outperforms existing methods, including strong closed-source models, in both 3D geometric accuracy and manipulation consistency. Code is available at https://github.com/nenhang/PhyEdit.

## CCS Concepts

\- Computing methodologies $\rightarrow$ Image manipulation.

## Keywords image editing, physically-grounded editing, object manipulation

## 1 Introduction

Diffusion models have achieved impressive results in image generation and editing. Recent visual generative models $[5, 10, 26, 34, 40]$ perform seamless editing such as manipulating an object at the 2D level. These general models and those specialized for object manipulation $[22, 23, 46, 62, 64]$ execute precise spatial translation when the prompt contains detailed coordinate instructions (e.g., 'move the object to position $(x, y)$ ). However, 2D-level manipulation is often insufficient for emerging real-world applications. For instance, object-centric robotic manipulation guided by visual priors $[3, 37, 72]$ requires precise physical manipulation in 3D space. This demands models to act as interactive world models capable of rendering 3D-aware and geometrically consistent state transitions. Achieving such precise rendering remains a significant challenge.

The limitations of existing models in acting as reliable state renderers stem from two main aspects. (1) Lack of Explicit 3D and Physical Control. Recent large visual generative models attempt to learn world dynamics from visual data [4, 21, 25]. However, without explicit mechanisms to incorporate perspective projection laws, these models often produce physically implausible behaviors, such as incorrect scale variations during object movement and inconsistent trajectories. In practical applications, this limitation prevents precise object manipulation, restricting users to vague textual prompts like “further” or “closer”, or coarse scaling factors, making fine-grained geometric manipulation unattainable. (2) Lack of High-Quality Real-World Datasets and Benchmarks. Existing datasets for image editing [6, 46, 64] place little emphasis on 3D-aware spatial changes and real-world physical laws. Meanwhile, 3D asset datasets [11, 31, 62] are primarily synthesized using 3D engines. They contain few non-rigid real-world objects. This limits the generalization of trained models in simulating the real world. Furthermore, related benchmarks [23, 31, 47, 64] typically evaluate 2D metrics and overlook depth accuracy. To facilitate research in 3D image editing, both a high-quality real-world dataset and a benchmark with appropriate 3D evaluation metrics are required. To bridge this gap, we introduce PhyEdit, taking a step towards real-world object manipulation by framing 3D-aware editing as generative state rendering. Driven by explicit 3D movement instructions from either users or interactive systems, our DiT-based approach handles geometric displacement while naturally accounting for implicit physical effects such as deformations and occlusions. Specifically, our framework features a plug-and-play contextual 3D-aware visual guidance module to inject geometric priors, and a non-intrusive joint loss strategy utilizing both 2D and 3D supervision to improve spatial accuracy. Along with the framework, we propose RealManip-40K, a high-quality real-world dataset tailored for 3D-aware object manipulation. This dataset provides real-world image pairs demonstrating physical object manipulation in 3D space, along with detailed depth annotations. We also design a specialized benchmark, ManipEval, with representative metrics to evaluate spatial control accuracy. In summary, our key contributions are threefold: \- Method: We develop PhyEdit, a DiT-based framework designed for physically-accurate image editing. It utilizes a contextual 3D visual guidance module and 2D-3D joint supervision to improve manipulation accuracy. \- Dataset and Benchmark: We introduce RealManip-40K and ManipEval for training and evaluating real-world 3D-aware object manipulation. \- SOTA Performance: Our approach achieves superior performance on ManipEval compared to existing baselines in 3D manipulation precision. Ablation studies confirm the effectiveness of our design choices.

## 2 Related Work

## 2.1 Object Manipulation

In the context of interactive world models, manipulating the spatial arrangement of objects within an image can be viewed as rendering a state transition. 2D Object Manipulation. To achieve such transitions, existing approaches operating in the 2D plane generally fall into two categories: drag-based methods and explicit manipulation. Drag-based and point-conditioned methods $[28, 35, 47, 64, 67]$ allow users to shift visual content through specified control points, but they typically require time-consuming per-image optimization during inference. Alternatively, explicit manipulation and region-specific refinement pipelines $[12, 22, 23, 71]$ process target subjects or selected regions through translation, refinement, and background inpainting, yet they often struggle with complex occlusions and multi-object interactions. Although these paradigms effectively edit objects within the image plane, they lack a structural understanding of 3D scene geometry. 3D Object Manipulation. To address this limitation, another line of research tackles manipulation from a 3D perspective. Early methods recover explicit 3D geometry from images or videos $[9, 18, 45, 51, 65]$ before subsequent manipulation or rendering. In editing pipelines, final image quality depends heavily on the accuracy of the reconstructed geometry and lighting, and non-rigid deformations remain difficult. More recent works avoid heavy reconstruction by incorporating 3D spatial information or visual generative priors directly into the editing process. For instance, some methods apply 3D transformations within the latent space $[36, 44]$ , encode spatial or spatiotemporal information into tokens $[49, 59]$ , or use video generation to guide spatial movements $[43, 58, 62]$ . Our work follows this generative line of research but emphasizes physically-grounded simulation to achieve precise 3D object manipulation.

## 2.2 Datasets and Benchmarks for Object Manipulation

Current real-world image editing datasets $[6, 8, 53]$ mostly focus on motion or shape changes. They lack samples that clearly reflect physical laws, such as perspective-induced size variations caused by depth movements. On the other hand, 3D simulation datasets $[1, 31]$ offer limited visual diversity and typically focus on a single, isolated object. They cannot reflect the complex interactions among multiple objects during real-world state transitions. For evaluation, existing benchmarks $[23, 31, 35, 47]$ mostly measure image feature distances and general quality, rather than testing control accuracy in actual physical and geometric dimensions.

![](images/10.jpg)  

Figure 2: Overview of PhyEdit. User and target inputs are first processed via the 3D transformation module. The resulting conditions are then fed into the backbone for the training forward pass, followed by 2D and 3D level joint supervision.

## 3 Method

## 3.1 Preliminaries

Diffusion Transformer for Image Editing. Diffusion Transformer (DiT) models $[38]$ are widely used in image generation and editing because they support flexible multi-modal conditioning. For one denoising step, the DiT input token sequence is where $T_{text}$ is the text-prompt embedding, $T_{latent}$ is the noisy image latent token, and $T_{cond}$ denotes additional condition tokens. Here $[\cdot;\cdot]$ means concatenation.

$$
\mathbf {T} = \left[ \mathbf {T} _ {\mathrm{text}}; \mathbf {T} _ {\mathrm{latent}}; \mathbf {T} _ {\mathrm{cond}} \right],\tag{1}
$$

Given clean latent $z_{0}$ and noise $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ , flow matching defines a linear interpolation path parameterized by $t \in [0, 1]$ :

$$
\mathbf {z} _ {t} = (1 - t) \mathbf {z} _ {0} + t \boldsymbol {\epsilon}.\tag{2}
$$

The corresponding target velocity along this path is $v^{*} = \epsilon - z_{0}$ . The DiT is trained to predict this velocity:

$$
\mathcal {L} _ {\mathrm{flow}} = \mathbb {E} _ {t, \mathbf {z} _ {0}, \epsilon} \left[ \left\| v _ {\theta} (\mathbf {T}, t) - (\epsilon - \mathbf {z} _ {0}) \right\| _ {2} ^ {2} \right].\tag{3}
$$

Here $v_{\theta}$ is the predicted velocity, and the loss matches it to the target velocity $\mathbf{v}^*$ . Multi-View 3D Foundation Model. A multi-view 3D foundation model jointly predicts scene geometry and camera parameters from a set of input images. Recent methods such as VGGT [54], Pi3 [55], and Depth-Anything-3 [27] adopt a Transformer followed by some prediction heads [42]. Given N input images $\{I_{i}\}_{i=1}^{N}$ , each image is encoded and paired with a learnable camera token; the full sequence is processed jointly:

$$
\left[ \left\{z _ {\mathrm{cam}, i} \right\}; \left\{\mathbf {Z} _ {i} \right\} \right] = F \Big (\left[ \left\{x _ {\mathrm{cam}, i} \right\}; \left\{E (I _ {i}) \right\} \right] \Big), \quad i = 1, \ldots , N.\tag{4}
$$

$E(\cdot)$ is the shared image encoder, $x_{cam,i}$ is the learnable camera token for view i, and F is the cross-view transformer. It outputs per-view camera features $z_{cam,i}$ and visual tokens $Z_{i}$ . Prediction heads output depth and camera pose for each view:

$$
D _ {i} = H _ {d} (\mathbf {Z} _ {i}), \qquad (R _ {i}, t _ {i}) = H _ {\mathrm{cam}} (z _ {\mathrm{cam}, i}),\tag{5}
$$

where $H_{d}$ and $H_{cam}$ are shared prediction heads, $D_{i}$ is the depth map for view i, and $(R_{i}, t_{i})$ is its camera rotation and translation.

## 3.2 Model Architecture

Overall Architecture. To use 3D priors effectively for object manipulation, we combine a DiT editing backbone with a 3D foundation model (Fig. 2). The framework has three parts: (1) a 3D transformation module that generates a depth-aware preview, (2) the DiT denoising backbone, and (3) a joint training loss in 2D latent and 3D depth spaces. 3D Transformation Module. Given source image $I_{src}$ , object mask $M_{o}$ (manual or automatic), and transition vector $\Delta p_{o}$ , we first predict depth D and camera pose $(R, t)$ , then edit the object directly in 3D space:

$$
\mathbf {P} _ {o} = \operatorname{Unproj} (I _ {\mathrm{src}}, M _ {o}, D, R, t),\tag{6}
$$

$$
\mathbf {P} _ {o} ^ {\prime} = \mathbf {P} _ {o} + \Delta \mathbf {p} _ {o},\tag{7}
$$

$$
I _ {\mathrm{prev}} = \operatorname{Proj} (\mathbf {P} _ {o} ^ {\prime}, R, t).\tag{8}
$$

The preview image $I_{prev}$ is used as an additional condition for DiT; it does not replace the source image. The source remains the native visual input of the Qwen-Image-Edit backbone, while the preview supplies explicit geometric guidance. Inspired by previous work [60, 68–70], this design naturally supports multi-object manipulation without iterative editing.

![](images/11.jpg)  

Figure 3: Samples from RealManip-40K. The objects are annotated with red and orange boxes. The normalized 3D object coordinates $(x, y, z)$ follow an image-aligned coordinate system with the origin at the top-left-near corner.

Backbone Training Forward. During training, the DiT input combines text, noisy latent, source-image tokens, and preview tokens:

$$
\mathbf {T} = \left[ \mathbf {T} _ {\mathrm{text}}; \mathbf {T} _ {\mathrm{latent}}; \mathbf {T} _ {\mathrm{src}}; \mathbf {T} _ {\mathrm{prev}} \right],\tag{9}
$$

$$
v _ {\theta} (\mathbf {T}, t) = \mathrm{MM-DiT} (\mathbf {T}, t).\tag{10}
$$

Here $T_{src}$ and $T_{prev}$ denote the source-image and transformed-preview tokens, respectively. Joint Supervision. Latent-space flow-matching loss alone is often insufficient for 3D manipulation, because it emphasizes appearance reconstruction more than geometric correctness. We therefore add a depth-space supervision term. We first estimate the clean latent and decode the edited image:

$$
\hat {\mathbf {z}} _ {0} = \mathbf {z} _ {t} - t v _ {\theta} (\mathbf {T}, t),\tag{11}
$$

$$
\hat {I} _ {\mathrm{edit}} = \mathrm{Dec} (\hat {\mathbf {z}} _ {0}),\tag{12}
$$

$$
\mathcal {L} _ {\mathrm{depth}} = \mathrm{SI} \mathrm{Log} \left(D _ {\mathrm{edit}}, D _ {\mathrm{tgt}}\right),\tag{13}
$$

where $D_{edit}$ and $D_{tgt}$ are depth maps of the edited and target images. We then use the scale-invariant logarithmic loss [13]:

$$
\begin{array}{r} \mathrm{SILog} (D _ {\mathrm{pred}}, D _ {\mathrm{tgt}}) = \frac {1}{N} \sum_ {i = 1} ^ {N} \Delta_ {i} ^ {2} - \frac {1}{N ^ {2}} \left(\sum_ {i = 1} ^ {N} \Delta_ {i}\right) ^ {2}, \\ \Delta_ {i} = \log D _ {\mathrm{pred}} (i) - \log D _ {\mathrm{tgt}} (i), \end{array}\tag{14}
$$

where $N$ is the number of valid depth pixels. The final objective is where $\lambda_{d}$ balances latent and depth supervision.

$$
\mathcal {L} = \mathcal {L} _ {\text { flow }} + \lambda_ {d} \mathcal {L} _ {\text { depth }},\tag{15}
$$

Compared with methods that require heavy architecture changes to inject 3D priors [44, 59, 63], our approach only adds lightweight conditioning and training design. It can be plugged into different DiT-based editors with minimal modification.

## 3.3 Dataset Construction

Dataset Overview. As discussed in Sec. 2.2, existing datasets are not sufficient for 3D-aware object manipulation. We therefore build REALMANIP-40K, a real-world dataset of paired images ( $I_{src}$ , $I_{tgt}$ ) where one or more objects are manipulated in 3D space, especially along the depth axis. Each pair provides depth maps, object masks, and representative 3D object coordinates. As shown in Fig. 3, the dataset covers diverse scenes and object types. Several features make it suitable for 3D manipulation learning: (1) Each pair has an object with significant depth change. (2) The dataset includes samples with part of the object occluded, which emphasizes the near-far relationship within the scene. (3) The dataset contains pairs with multiple objects manipulated simultaneously, which encourages the model to learn complex spatial interactions. The construction pipeline is shown in Fig. 4. We detail the pipeline in the following parts. Data Source. Data quality is critical: low-quality sources can weaken the supervision signal and hurt generation quality. We collect videos from high-resolution and minimally overlapping datasets, including OpenVid-1M [33], VIDGEN-1M [50], and OpenUniDataset [19]. We also include object-tracking datasets (LaSOT [15], GoT-10K [20] and TrackingNet [32]) as supplements. All clips are filtered by video quality assessment (VQA) [57] and motion estimation [56]. Camera-Static Filtering. Reliable manipulation supervision requires near-static cameras in each pair. Instead of using optical flow [16] or hand-crafted feature matching [30], we use camera token clustering. The camera token $z_{cam}$ in Eq. (5) is predicted by 3D foundation models. We cluster these tokens with DBSCAN [14] and keep high-density clusters as camera-static clips:

![](images/12.jpg)  

Figure 4: Dataset Construction Pipeline. The workflow consists of four key stages: data source filtering, camera-static clip extraction, depth and mask processing, and depth-aware frame pair selection. At the bottom of the second column, the symbols and represent 3D viewing frustums, denoting that Cluster 1 and Cluster 2 have different camera viewpoints.

$$
\mathcal {C} = \mathrm{DBSCAN} \biggl (\{z _ {\mathrm{cam}} ^ {(k)} \} _ {k = 1} ^ {K}; \epsilon , N _ {\min} \biggr),\tag{16}
$$

where $\epsilon$ is the neighborhood radius and $N_{min}$ is the minimum number of samples per cluster. Depths & Masks Processing. For each selected cluster, we predict per-frame depth with the 3D foundation model, detect main objects on key frames with an open-world detector [24], and propagate masks through the clip using a video object tracker [7]. Depth-Aware Selection. To select pairs with clear 3D manipulation, we unproject each masked frame $(I^{(k)} * M^{(k)})$ into 3D using depth $D^{(k)}$ and camera pose $(R^{(k)}, t^{(k)})$ , then estimate an object representative coordinate with a coordinate-wise median:

$$
\mathbf {c} _ {o} ^ {(k)} = \text { Median } \left(\text { Unproj } (I ^ {(k)} * M _ {o} ^ {(k)}, D ^ {(k)}, R ^ {(k)}, t ^ {(k)})\right),\tag{17}
$$

$$
d _ {o} ^ {(i, j)} = \left\| \mathbf {c} _ {o} ^ {(i)} - \mathbf {c} _ {o} ^ {(j)} \right\| _ {2}.\tag{18}
$$

We choose the frame pair $(i,j)$ with the largest distance $d_{o}^{(i,j)}$ . For short clips, we use the first and last frames to reduce overhead. Finally, we apply depth-threshold filtering and VLM verification [41] to remove samples with incorrect masks or insufficient 3D displacement. Each pair is further annotated with expanded prompts that describe non-geometric appearance changes (e.g., color or background variation), facilitating better text-image alignment for subsequent training.

## 4 Experiments

## 4.1 Training Details

We use Qwen-Image-Edit $[39]$ as the DiT editing backbone and Depth-Anything-3 $[27]$ as the 3D foundation model. We fine-tune the DiT with LoRA $[17]$ (rank r = 128), mainly on self-attention layers. Training is conducted on 4× NVIDIA RTX PRO 6000 GPUs, with total batch size 64 for 10K steps. We use AdamW $[29]$ with learning rate $1 \times 10^{-4}$ and weight decay 0.01. The depth-loss weight is set to $\lambda_{d} = 0.1$ .

## 4.2 Benchmark and Metrics

Data. Since there is no widely accepted benchmark for this task, we build an evaluation set with 200 image pairs and about 320 individual objects. It covers diverse scenes, object categories, and object scales. Half of the pairs contain a single manipulated object, and the other half contain multiple manipulated objects. Each pair includes depth annotations and object-level labels.
Metrics. We report metrics from five aspects. 1. 2D Spatial Accuracy. \- DIoU [66]: Distance IoU between predicted and ground-truth boxes. \- Mask IoU: IoU between predicted and ground-truth masks. 2. Depth Accuracy. Given predicted depth $D^{pred}$ , target depth $D^{tgt}$ , and valid object pixels $\Omega$ :

Table 1: Quantitative comparison on ManipEval. All metrics are linearly normalized to [0, 100]. Methods are sorted by Chamfer distance in descending order. Proprietary commercial models are marked with †.

<table><tr><td>Method</td><td>DIoU↑</td><td>Mask IoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25} \uparrow$ </td><td>Chamfer↓</td><td>Centroid↓</td><td>RA-DINO↑</td><td>DeQA↑</td><td>Phys-VLM↑</td></tr><tr><td>GeoDiffuser</td><td>51.72</td><td>20.10</td><td>67.64</td><td>31.40</td><td>73.41</td><td>64.56</td><td>14.78</td><td>56.72</td><td>54.62</td></tr><tr><td>DiffusionHandles</td><td>56.22</td><td>18.88</td><td>57.36</td><td>31.73</td><td>73.00</td><td>59.65</td><td>17.08</td><td>61.83</td><td>46.90</td></tr><tr><td>Move-and-Act</td><td>46.89</td><td>10.97</td><td>68.47</td><td>29.30</td><td>64.59</td><td>63.62</td><td>13.01</td><td>60.79</td><td>60.85</td></tr><tr><td>OBJECT 3DIT</td><td>46.63</td><td>10.18</td><td>66.93</td><td>32.75</td><td>62.30</td><td>64.14</td><td>14.31</td><td>48.01</td><td>66.65</td></tr><tr><td>GoodDrag</td><td>51.07</td><td>13.29</td><td>69.60</td><td>34.19</td><td>51.27</td><td>58.39</td><td>20.85</td><td>74.08</td><td>85.08</td></tr><tr><td>PixelMan</td><td>49.48</td><td>11.49</td><td>66.46</td><td>35.10</td><td>50.18</td><td>57.13</td><td>21.17</td><td>72.79</td><td>73.60</td></tr><tr><td>Qwen-Image-Edit</td><td>53.28</td><td>13.80</td><td>64.63</td><td>40.61</td><td>46.31</td><td>52.48</td><td>26.09</td><td>75.67</td><td>90.55</td></tr><tr><td>LightningDrag</td><td>53.81</td><td>18.90</td><td>57.07</td><td>35.99</td><td>45.76</td><td>53.57</td><td>21.92</td><td>73.60</td><td>88.60</td></tr><tr><td>ChronoEdit</td><td>48.92</td><td>9.26</td><td>65.80</td><td>36.35</td><td>45.02</td><td>54.40</td><td>21.73</td><td>75.29</td><td>92.15</td></tr><tr><td>GPT-Image-1.5 $^{\dagger }$ </td><td>52.33</td><td>11.34</td><td>70.95</td><td>36.50</td><td>39.79</td><td>52.78</td><td>23.80</td><td>75.82</td><td>88.68</td></tr><tr><td>Qwen-Image-2.0-Pro $^{\dagger }$ </td><td>56.48</td><td>15.60</td><td>55.93</td><td>41.39</td><td>29.64</td><td>43.48</td><td>31.04</td><td>68.26</td><td>82.91</td></tr><tr><td>Nano Banana Pro $^{\dagger }$ </td><td>59.97</td><td>18.93</td><td>55.02</td><td>46.11</td><td>25.33</td><td>35.62</td><td>34.77</td><td>77.48</td><td>91.06</td></tr><tr><td>Ours</td><td>65.33</td><td>27.20</td><td>49.53</td><td>51.08</td><td>18.93</td><td>32.12</td><td>36.91</td><td>75.48</td><td>93.72</td></tr></table>

\- AbsRel [13]:

$$
\mathrm{AbsRel} = \frac {1}{| \Omega |} \sum_ {i \in \Omega} \frac {| D _ {i} ^ {\mathrm{pred}} - D _ {i} ^ {\mathrm{tgt}} |}{D _ {i} ^ {\mathrm{tgt}}}.\tag{19}
$$

\- $\delta_{1.25}$ [13]: ratio of pixels satisfying $\max\left(\frac{D_i^{\text{pred}}}{D_i^{\text{tgt}}}, \frac{D_i^{\text{tgt}}}{D_i^{\text{pred}}}\right) < 1.25$ . 3. 3D Manipulation Accuracy. We reconstruct object point clouds and compare them with the target: \- Chamfer Distance [2]:

$$
\begin{array}{l} \mathrm{CD} (P ^ {\text {pred}}, P ^ {\text {tgt}}) = \frac {1}{| P ^ {\text {pred}} |} \sum_ {p \in P ^ {\text {pred}}} \min _ {q \in P ^ {\text {tgt}}} \| p - q \| _ {2} \\ \qquad + \frac {1}{| P ^ {\text {tgt}} |} \sum_ {q \in P ^ {\text {tgt}}} \min _ {p \in P ^ {\text {pred}}} \| q - p \| _ {2}. \end{array}\tag{20}
$$

We normalize point clouds by the valid-scene diagonal to make scores comparable. \- Centroid Distance:

$$
\mathbf {c} ^ {\text {pred}} = \frac {1}{| P ^ {\text {pred}} |} \sum_ {p \in P ^ {\text {pred}}} p, \quad \mathbf {c} ^ {\text {tgt}} = \frac {1}{| P ^ {\text {tgt}} |} \sum_ {q \in P ^ {\text {tgt}}} q,\tag{21}
$$

$$
\operatorname{CentroidDist} \left(P ^ {\text {pred}}, P ^ {\text {tgt}}\right) = \left\| \mathbf {c} ^ {\text {pred}} - \mathbf {c} ^ {\text {tgt}} \right\| _ {2}.\tag{22}
$$

4. Image Quality and Consistency. \- Relocation-Aware DINO Similarity: DINO similarity [48] penalized by relocation-vector errors. Let $v^{pred}$ be decomposed into components parallel and orthogonal to $v^{tgt}$ :

$$
e _ {\parallel} = \frac {\| \mathbf {v} _ {\parallel} - \mathbf {v} ^ {\mathrm{tgt}} \| _ {2}}{\| \mathbf {v} ^ {\mathrm{tgt}} \| _ {2} + \varepsilon}, \qquad e _ {\perp} = \frac {\| \mathbf {v} _ {\perp} \| _ {2}}{\| \mathbf {v} ^ {\mathrm{tgt}} \| _ {2} + \varepsilon},\tag{23}
$$

$$
S _ {\text { RA - DINO }} = S _ {\text { DINO }} \cdot \exp \left(- \alpha e _ {\parallel} - \beta e _ {\perp}\right).\tag{24}
$$

We set $\alpha = 1$ and $\beta = 0.8$ . \- DeQA Score [61]: general perceptual quality metric. 5. VLM Physical Plausibility. \- Phys-VLM: VLM-based assessment of physical realism and global scene consistency (e.g., lighting/shadows, depth ordering, contacts/occlusions).

## 4.3 Baselines

We compare with five groups of baselines: (1) Drag-based: GoodDrag [64], LightningDrag [46]; (2) Explicit manipulation: Move-and-Act [23], PixelMan [22]; (3) 3D-aware editing: OBJECT 3DIT [31], GeoDiffuser [44], DiffusionHandles [36]; (4) Video-prior: ChronoEdit [58]; (5) Commercial models: Nano Banana Pro [10], GPT-Image-1.5 [34], Qwen-Image-2.0-Pro [40]. For commercial systems, we use the strongest publicly available reasoning version. Besides the methods supporting explicit 3D manipulation, we adjust the input for the other methods to perform a fairer comparison. Setting details are shown in the appendix.

## 4.4 Comparison

Quantitative results on ManipEval are shown in Tab. 1. A consistent pattern is that existing methods with explicit 2D/3D control still lag behind strong commercial models on final manipulation accuracy, with notably larger gaps on depth and 3D geometry than on 2D overlap. Our method substantially narrows this gap and achieves the best overall performance across manipulation-related metrics, while also obtaining the highest RA-DINO score and the strongest Phys-VLM among all baselines, including closed-source commercial systems—indicating better physical plausibility and scene-level consistency after the move, beyond what raw layout or depth scores alone capture. Comparison with Commercial Baselines. Against the strong commercial baseline, Nano Banana Pro, our method improves DIoU by 5.36 points (65.33 vs. 59.97), reduces Chamfer distance by 6.40 points (18.93 vs. 25.33), and improves RA-DINO by 2.14 points (36.91 vs. 34.77). Similar trends are also observed against other commercial systems, especially on geometry-sensitive metrics.

Source  
Target  
3D View  
ChronoEdit Qwen-Image-2.0-Pro GPT-Image-1.5 Nano Banana Pro  
Ours  
![](images/13.jpg)

Figure 5: Qualitative comparison on ManipEval. The top two rows highlight manipulation accuracy and geometric consistency; the middle two rows focus on preserving object identity and fine details; the last two rows show multi-object manipulation. In the first four rows, source and target positions are annotated with orange boxes. Objects that are misplaced or still left at the source are marked with red boxes, and correctly manipulated objects are indicated by green boxes.  
![](images/14.jpg)  

Figure 6: Continuous object manipulation along a trajectory. Given the initial image and a trajectory, PhyEdit performs continuous editing (solid borders). Intermediate frames are further interpolated by a video model (dashed borders). Notably, this robotic arm is out of our training distribution, demonstrating our strong generalization.

Multi-Object Manipulation. As detailed in the appendix, our lead over Nano Banana Pro grows from 5.19 to 6.58 in Chamfer distance and from 1.91 to 8.02 in $\delta_{1.25}$ from single- to multi-object scenarios. This demonstrates our superior capability to maintain precise 3D geometry in multi-object scenes. Image Quality Discussion. The DeQA score is close to our base model Qwen-Image-Edit (75.48 vs. 75.67), suggesting that the gains in controllable manipulation and geometric consistency are achieved without noticeable loss of image quality. Qualitative results are shown in Fig. 5. The first two rows focus on manipulation accuracy and consistency. The middle two rows focus on preserving object identity and fine details. The last two rows focus on multi-object editing. Manipulation accuracy and consistency. In the first two rows, our method places the toy train and the spatula at the correct 2D and depth locations. Most baselines either fail to move the object, leave a duplicate at the source location, or place the object at an incorrect depth. Our method also handles occlusions more effectively: the train remains partially occluded by the toy building, and the spatula is correctly inserted into the pitcher. Object identity and fine details. In the third row, the target metal bowl is small. Several baselines did not manipulate the correct object or change its color or texture. In the fourth row, the target mug is also small and partially occluded, and baseline methods struggle to preserve the kitty pattern. Multi-object editing. In the last two rows, baseline methods often fail to edit all requested objects. Even the strongest commercial baseline, Nano Banana Pro, handles only part of the targets, while our method edits all objects consistently. Continuous Object Manipulation. Beyond single-step editing, PhyEdit is capable of maintaining geometric consistency under continuous state transitions. As illustrated in Fig. 6, given the initial state and spatial trajectory (and optional instructions), our model sequentially renders physically accurate keyframes at specified target points. These sparse frames can then be processed by interpolation models $[52]$ to synthesize a continuous, physically consistent object manipulation video.

![](images/15.jpg)  

Figure 7: Architectures of different depth supervision methods. The core difference is highlighted by a red dashed box.

Table 2: Quantitative comparison of different depth supervision methods.

<table><tr><td>Method</td><td>DIoU↑</td><td>AbsRel↓</td><td>Chamfer↓</td><td>RA-DINO↑</td></tr><tr><td>w/o Supervision</td><td>62.37</td><td>50.92</td><td>24.52</td><td>33.53</td></tr><tr><td>Latent-to-Latent</td><td>60.48</td><td>49.78</td><td>28.61</td><td>32.29</td></tr><tr><td>Latent-to-Depth</td><td>64.19</td><td>49.73</td><td>20.87</td><td>35.93</td></tr><tr><td>Ours (pixel-level)</td><td>65.33</td><td>49.53</td><td>18.93</td><td>36.91</td></tr></table>

## 4.5 Ablation Studies

Depth Supervision Methods. We compare three depth supervision variants, illustrated in Fig. 7. (a) Latent-to-Latent Supervision: We train a latent-to-latent module with 8 DiT layers (similar parameter count to DA3 [27]) to predict the latent of the depth map from the image latent. (b) Latent-to-Depth Supervision: We add a DPT head [42] on top of the latent-to-latent module in (a). It takes hidden features from several DiT layers and predicts the depth map without decoding the edited image to pixels. (c) Pixel-level Supervision: We decode the denoised latent and supervise the depth map of the decoded image (pixel-level alignment with the 3D prior). Quantitative results are shown in Tab. 2. All depth-supervised variants improve AbsRel over the model without supervision. The gains are around 1 point. However, differences become larger on 2D and 3D metrics. We observe: 1. The Latent-to-Latent variant is weakest. It drops DIoU by 1.89 points relative to the no-supervision model, and also gives worse Chamfer and RA-DINO. This indicates that pure latent-level depth signals are not precise enough for accurate manipulation. 2. The Latent-to-Depth variant is stronger and improves all metrics over no supervision, but it is still below our pixel-level method (e.g., DIoU 64.19 vs. 65.33, Chamfer 20.87 vs. 18.93). Overall, the pixel-level strategy gives the best balance across 2D, depth, and 3D metrics.

![](images/16.jpg)

![](images/17.jpg)  

Figure 8: Qualitative comparison of methods with and without depth supervision.

Table 3: Quantitative comparison of the effects of reference image and reference-aware training.

<table><tr><td>Reference</td><td>Training</td><td>DIoU↑</td><td>AbsRel↓</td><td>Chamfer↓</td><td>RA-DINO↑</td></tr><tr><td>X</td><td>X</td><td>45.58</td><td>68.22</td><td>55.38</td><td>18.85</td></tr><tr><td>X</td><td>√</td><td>46.16</td><td>67.99</td><td>52.93</td><td>18.87</td></tr><tr><td>√</td><td>X</td><td>53.28</td><td>64.63</td><td>46.31</td><td>26.09</td></tr><tr><td>√</td><td>√</td><td>65.33</td><td>49.53</td><td>18.93</td><td>36.91</td></tr></table>

Qualitative results are shown in Fig. 8. In the second row, we compare no depth supervision and pixel-level depth supervision under the same random seed. The target object is very small (smaller than one patch). Without depth supervision, the model only leaves a blurry trace near the target location. With pixel-level depth supervision, the object is generated correctly. This example shows that pixel-level depth cues help the model localize and synthesize small objects more reliably. Ablation on the Reference Image. As described in Sec. 3.2, we feed a 3D-transformed reference image to the DiT backbone as a visual preview. We ablate both the reference image and the reference-aware training as shown in Tab. 3. We observe that the reference image is critical. With or without training, using a reference image consistently works better than removing it. The benefit of training is also much larger when the reference image is present. Without the reference image, training only reduces Chamfer from 55.38 to 52.93 (-2.45). With the reference image, training reduces Chamfer from 46.31 to 18.93 (-27.38). This ablation reflects the challenge of using text-only control for precise 3D manipulation in current open-source frameworks. While upgrading text encoders can improve spatial instruction understanding—as evidenced by the performance gap between Qwen-Image-2.0-Pro [40] and Qwen-Image-Edit [39]—fine-grained 3D intent remains difficult to accurately recover from language alone. In our setting, providing a reference image supplies explicit spatial context that text cannot reliably convey, leading to superior results. This text-to-spatial bottleneck is where open models still fall behind leading closed-source systems. Narrowing this gap is crucial for achieving better physical plausibility in complex scene manipulation.

## 5 Conclusion

In this paper, we develop a DiT-based image editing framework, PhyEdit, for 3D-aware object manipulation. The framework combines contextual 3D-aware visual guidance with joint 2D-3D supervision to improve physical consistency and spatial accuracy. To support this method and evaluate performance, we present a real-world dataset, RealManip-40K, with detailed object-level annotations, and build a benchmark, ManipEval, to evaluate the physical accuracy of object manipulation across multiple dimensions. Experiments show that PhyEdit outperforms existing methods, including strong commercial baselines, on manipulation-related metrics, and ablation studies validate the contribution of each key component. We believe that achieving physically-grounded image editing is a step towards the broader goal of building interactive world models.

## Acknowledgments

This work was supported by the Fundamental and Interdisciplinary Disciplines Breakthrough Plan of the Ministry of Education of China (JYB2025XDXM103).

## References

[1] Adel Ahmadyan, Liangkai Zhang, Jianing Wei, Artsiom Ablavatski, and Matthias Grundmann. 2020. Objectron: A Large Scale Dataset of Object-Centric Videos in the Wild with Pose Annotations. arXiv:2012.09988 [cs.CV] https://arxiv.org/abs/2012.09988 [2] Harry G. Barrow, Jay M. Tenenbaum, Robert C. Bolles, and Helen C. Wolf. 1977. Parametric Correspondence and Chamfer Matching: Two New Techniques for Image Matching. In International Joint Conference on Artificial Intelligence. [3] Kevin Black, Mitsuhiko Nakamoto, Pranav Atreya, Homer Rich Walke, Chelsea Finn, Aviral Kumar, and Sergey Levine. 2023. Zero-Shot Robotic Manipulation with Pretrained Image-Editing Diffusion Models. ArXiv abs/2310.10639 (2023). [4] Jake Bruce, Michael D Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, et al. 2024. Genie: Generative interactive environments. In Forty-first International Conference on Machine Learning. [5] ByteDance Seed Team. 2026. Deeper Thinking, More Accurate Generation | Introducing Seedream 5.0 Lite. https://seed.bytedance.com/en/blog/deeper-thinking-more-accurate-generation-introducing-seedream-5-0-lite [6] Mingdeng Cao, Xuaner Zhang, Yinqiang Zheng, and Zhihao Xia. 2024. Instruction-based Image Manipulation by Watching How Things Move. arXiv:2412.12087 [cs.CV] https://arxiv.org/abs/2412.12087

[7] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, Jie Lei, Tengyu Ma, Baishan Guo, Arpit Kalla, Markus Marks, Joseph Greer, Meng Wang, Peize Sun, Roman Rädle, Triantafyllos Afouras, Effrosyni Mavroudi, Katherine Xu, Tsung-Han Wu, Yu Zhou, Liliane Momeni, Rishi Hazra, Shuangrui Ding, Sagar Vaze, Francois Porcher, Feng Li, Siyuan Li, Aishwarya Kamath, Ho Kei Cheng, Piotr Dollár, Nikhila Ravi, Kate Saenko, Pengchuan Zhang, and Christoph Feichtenhofer. 2025. SAM 3: Segment Anything with Concepts. arXiv:2511.16719 [cs.CV] https://arxiv.org/abs/2511.16719 [8] Di Chang, Mingdeng Cao, Yichun Shi, Bo Liu, Shengqu Cai, Shijie Zhou, Weilin Huang, Gordon Wetzstein, Mohammad Soleymani, and Peng Wang. 2025. ByteMorph: Benchmarking Instruction-Guided Image Editing with Non-Rigid Motions. arXiv preprint arXiv:2506.03107 (2025). [9] Yiwen Chen, Zilong Chen, Chi Zhang, Feng Wang, Xiaofeng Yang, Yikai Wang, Zhongang Cai, Lei Yang, Huaping Liu, and Guosheng Lin. 2023. GaussianEditor: Swift and Controllable 3D Editing with Gaussian Splatting. arXiv:2311.14521 [cs.CV] [10] Google DeepMind. 2025. Gemini 3 Pro Image – Nano Banana Pro Model Card. https://deepmind.google/models/gemini-image/pro. Accessed: March 2026. [11] Matt Deitke, Ruoshi Liu, Matthew Wallingford, Huong Ngo, Oscar Michel, Aditya Kusupati, Alan Fan, Christian Laforte, Vikram Voleti, Samir Yitzhak Gadre, Eli Vanderbilt, Aniruddha Kembhavi, Carl Vondrick, Georgia Gkioxari, Kiana Ehsani, Ludwig Schmidt, and Ali Farhadi. 2023. Objaverse-XL: A Universe of 10M+ 3D Objects. arXiv preprint arXiv:2307.05663 (2023). [12] Zheng-Peng Duan, Jiawei Zhang, Siyu Liu, Zheng Lin, Chun-Le Guo, Dongqing Zou, Jimmy Ren, and Chongyi Li. 2025. A Diffusion-Based Framework for Occluded Object Movement. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 39. 2816–2824. doi:10.1609/aaaai.v39i3.32287 [13] David Eigen, Christian Puhrsch, and Rob Fergus. 2014. Depth Map Prediction from a Single Image using a Multi-Scale Deep Network. In Neural Information Processing Systems. [14] Martin Ester, Hans-Peter Kriegel, Jörg Sander, and Xiaowei Xu. 1996. A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. In Proceedings of the 2nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD'96). 373–382. [15] Heng Fan, Hexin Bai, Liting Lin, Fan Yang, Peng Chu, Ge Deng, Sijia Yu, Harshit, Mingzhen Huang, Juehuan Liu, Yong Xu, Chunyuan Liao, Lin Yuan, and Haibin Ling. 2020. LaSOT: A High-quality Large-scale Single Object Tracking Benchmark. arXiv:2009.03465 [cs.CV] https://arxiv.org/abs/2009.03465 [16] Gunnar Farnebäck. 2003. Two-Frame Motion Estimation Based on Polynomial Expansion. In Image Analysis, Josef Bigun and Tomas Gustavsson (Eds.). Springer Berlin Heidelberg, Berlin, Heidelberg, 363–370. [17] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations. https://openreview.net/forum?id=nZeVKeeFYf9 [18] Jiyuan Hu, Zechuan Zhang, Zongxin Yang, and Yi Yang. 2026. TRACE: High-Fidelity 3D Scene Editing via Tangible Reconstruction and Geometry-Aligned Contextual Video Masking. arXiv:2604.01207 [cs.CV] https://arxiv.org/abs/2604.01207 [19] Jiehui Huang, Yuechen Zhang, Xu He, Yuan Gao, Zhi Cen, Bin Xia, Yan Zhou, Xin Tao, Pengfei Wan, and Jiaya Jia. 2026. Unityvideo: Unified multi-modal multitask learning for enhancing world-aware video generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4471–4481. [20] Lianghua Huang, Xin Zhao, and Kaiqi Huang. 2021. GOT-10k: A Large High-Diversity Benchmark for Generic Object Tracking in the Wild. IEEE Transactions on Pattern Analysis and Machine Intelligence 43, 5 (2021), 1562–1577. doi:10.1109/TPAMI.2019.2957464 [21] Siqiao Huang, Jialong Wu, Qixing Zhou, Shangchen Miao, and Mingsheng Long. 2025. Vid2World: Crafting Video Diffusion Models to Interactive World Models. arXiv preprint arXiv:2505.14357 (2025). [22] Liyao Jiang, Negar Hassanpour, Mohammad Salameh, Mohammadreza Samadi, Jiao He, Fengyu Sun, and Di Niu. 2025. PixelMan: Consistent Object Editing with Diffusion Models via Pixel Manipulation and Generation. In Proceedings of the AAAI Conference on Artificial Intelligence. [23] Pengfei Jiang, Mingbao Lin, and Fei Chao. 2024. Move and Act: Enhanced Object Manipulation and Background Integrity for Image Editing. arXiv:2407.17847 [cs.CV] https://arxiv.org/abs/2407.17847 [24] Glenn Jocher and Jing Qiu. 2026. Ultralytics YOLO26. https://github.com/ultralytics/ultralytics [25] Bingyi Kang, Yang Yue, Rui Lu, Zhijie Lin, Yang Zhao, Kaixin Wang, Gao Huang, and Jiashi Feng. 2025. How Far Is Video Generation from World Model: A Physical Law Perspective. In International Conference on Machine Learning. PMLR, 28991–29017. [26] Black Forest Labs. 2025. FLUX.2: Frontier Visual Intelligence. https://bfl.ai/blog/flux-2. [27] Haotong Lin, Sili Chen, Jun Hao Liew, Donny Y. Chen, Zhenyu Li, Guang Shi, Jiashi Feng, and Bingyi Kang. 2025. Depth Anything 3: Recovering the visual space from any views. arXiv preprint arXiv:2511.10647 (2025). [28] Pengyang Ling, Lin Chen, Pan Zhang, Huaian Chen, Yi Jin, and Jinjin Zheng. 2024. Freedrag: Feature dragging for reliable point-based image editing. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 6860–6870. [29] Ilya Loshchilov and Frank Hutter. 2019. Decoupled Weight Decay Regularization. In International Conference on Learning Representations. https://openreview.net/forum?id=Bkg6RiCqY7 [30] David G. Lowe. 2004. Distinctive Image Features from Scale-Invariant Keypoints. International Journal of Computer Vision 60, 2 (2004), 91–110. doi:10.1023/B: VISI.0000029664.99615.94 [31] Oscar Michel, Anand Bhattad, Eli VanderBilt, Ranjay Krishna, Aniruddha Kembhavi, and Tanmay Gupta. 2023. OBJECT 3DIT: Language-guided 3D-aware Image Editing. arXiv:2307.11073 [cs.CV] https://arxiv.org/abs/2307.11073 [32] Matthias Müller, Adel Bibi, Silvio Giancola, Salman Al-Subaihi, and Bernard Ghanem. 2018. TrackingNet: A Large-Scale Dataset and Benchmark for Object Tracking in the Wild. arXiv:1803.10794 [cs.CV] https://arxiv.org/abs/1803.10794 [33] Kepan Nan, Rui Xie, Penghao Zhou, Tiehan Fan, Zhenheng Yang, Zhijie Chen, Xiang Li, Jian Yang, and Ying Tai. 2024. OpenVid-1M: A Large-Scale High-Quality Dataset for Text-to-video Generation. arXiv preprint arXiv:2407.02371 (2024). [34] OpenAI. 2025. The new ChatGPT Images is here. https://openai.com/index/new-chatgpt-images-is-here [35] Xingang Pan, Ayush Tewari, Thomas Leimkühler, Lingjie Liu, Abhimitra Meka, and Christian Theobalt. 2023. Drag Your GAN: Interactive Point-based Manipulation on the Generative Image Manifold. In ACM SIGGRAPH 2023 Conference Proceedings. [36] Karran Pandey, Paul Guerrero, Matheus Gadelha, Yannick Hold-Geoffroy, Karan Singh, and Niloy J. Mitra. 2024. Diffusion Handles: Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7695–7704. doi:10.1109/CVPR52733.2024.00735 [37] Ye Pang. 2025. Image Generation as a Visual Planner for Robotic Manipulation. arXiv:2512.00532 [cs.CV] https://arxiv.org/abs/2512.00532 [38] William Peebles and Saining Xie. 2022. Scalable Diffusion Models with Transformers. arXiv preprint arXiv:2212.09748 (2022). [39] Qwen Team. 2025. Qwen-Image-Edit-2511: Improve Consistency. https://qwen.ai/blog?id=qwen-image-edit-2511 [40] Qwen Team. 2026. Qwen-Image-2.0: Professional infographics, exquisite photorealism. https://qwen.ai/blog?id=qwen-image-2.0 [41] Qwen Team. 2026. Qwen3.5: Towards Native Multimodal Agents. https://qwen.ai/blog?id=qwen3.5 [42] René Ranftl, Alexey Bochkovskiy, and Vladlen Koltun. 2021. Vision Transformers for Dense Prediction. ArXiv preprint (2021). [43] Noam Rotstein, G. Yona, Daniel Silver, Roy Velich, David Bensaid, and Ron Kimmel. 2025. Pathways on the Image Manifold: Image Editing via Video Generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7857–7866. doi:10.1109/CVPR52734.2025.00736 [44] Rahul Sajnani, Jeroen Vanbaar, Jie Min, Kapil Katyal, and Srinath Sridhar. 2025. GeoDiffuser: Geometry-Based Image Editing with Diffusion Models. In IEEE/CVF Winter Conference on Applications of Computer Vision (WACV). [45] Xiaolong Shen, Zongxin Yang, Xiaohan Wang, Jianxin Ma, Chang Zhou, and Yi Yang. 2023. Global-to-local modeling for video-based 3d human pose and shape estimation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 8887–8896. [46] Yujun Shi, Jun Hao Liew, Hanshu Yan, Vincent YF Tan, and Jiashi Feng. 2024. LightningDrag: Lightning Fast and Accurate Drag-based Image Editing Emerging from Videos. arXiv preprint arXiv:2405.13722 (2024). [47] Yujun Shi, Chuhui Xue, Jiachun Pan, Wenqing Zhang, Vincent YF Tan, and Song Bai. 2023. DragDiffusion: Harnessing Diffusion Models for Interactive Point-based Image Editing. arXiv preprint arXiv:2306.14435 (2023). [48] Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, Francisco Massa, Daniel Haziza, Luca Wehrstedt, Jianyuan Wang, Timothée Darcet, Théo Moutakanni, Leonel Sentana, Claire Roberts, Andrea Vedaldi, Jamie Tolan, John Brandt, Camille Couprie, Julien Mairal, Hervé Jégou, Patrick Labatut, and Piotr Bojanowski. 2025. DINOv3. arXiv:2508.10104 [cs.CV] https://arxiv.org/abs/2508.10104 [49] Zhentao Tan, Ben Xue, Jian Jia, Junhao Wang, Wencai Ye, Shaoyun Shi, Mingjie Sun, Wenjin Wu, Quan Chen, and Peng Jiang. 2025. Sweettok: Semantic-aware spatial-temporal tokenizer for compact video discretization. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 23541–23550. [50] Zhiyu Tan, Xiaomeng Yang, Luozheng Qin, and Hao Li. 2024. VIDGEN-1M: A LARGE-SCALE DATASET FOR TEXT-TO-VIDEO GENERATION. arXiv preprint arXiv:2408.02629 (2024). [51] SAM 3D Team, Xingyu Chen, Fu-Jen Chu, Pierre Gleize, Kevin J Liang, Alexander Sax, Hao Tang, Weiyao Wang, Michelle Guo, Thibaut Hardin, Xiang Li, Aohan Lin, Jiawei Liu, Ziqi Ma, Anushka Sagar, Bowen Song, Xiaodong Wang, Jianing Yang, Bowen Zhang, Piotr Dollár, Georgia Gkioxari, Matt Feiszli, and Jitendra Malik. 2025. SAM 3D: 3Dfy Anything in Images. (2025). arXiv:2511.16624 [cs.CV] https://arxiv.org/abs/2511.16624 [52] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. 2025. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314 (2025). [53] Yixin Wan, Lei Ke, Wenhao Yu, Kai-Wei Chang, and Dong Yu. 2025. MotionEdit: Benchmarking and Learning Motion-Centric Image Editing. arXiv preprint arXiv:2512.10284 (2025). [54] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. 2025. VGGT: Visual Geometry Grounded Transformer. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. [55] Yifan Wang, Jianjun Zhou, Haoyi Zhu, Wenzheng Chang, Yang Zhou, Zizun Li, Junyi Chen, Jiangmiao Pang, Chunhua Shen, and Tong He. 2025. $\pi^3$ : Permutation-Equivariant Visual Geometry Learning. arXiv preprint arXiv:2507.13347 (2025). [56] Zihan Wang, Songlin Li, Lingyan Hao, Xinyu Hu, and Bowen Song. 2024. What You See Is What Matters: A Novel Visual and Physics-Based Metric for Evaluating Video Generation Quality. arXiv:2411.13609 [cs.CV] https://arxiv.org/abs/2411.13609 [57] Haoning Wu, Chaofeng Chen, Jingwen Hou, Liang Liao, Annan Wang, Wenxiu Sun, Qiong Yan, and Weisi Lin. 2022. FAST-VQA: Efficient End-to-End Video Quality Assessment with Fragment Sampling. In Computer Vision – ECCV 2022. Springer Nature Switzerland, 538–554. doi:10.1007/978-3-031-20068-7\_31 [58] Jay Zhangjie Wu, Xuanchi Ren, Tianchang Shen, Tianshi Cao, Kai He, Yifan Lu, Ruiyuan Gao, Enze Xie, Shiyi Lan, Jose M. Alvarez, Jun Gao, Sanja Fidler, Zian Wang, and Huan Ling. 2025. ChronoEdit: Towards Temporal Reasoning for Image Editing and World Simulation. arXiv preprint arXiv:2510.04290 (2025). [59] Ziyi Wu, Yulia Rubanova, Rishabh Kabra, Drew A. Hudson, Igor Gilitschenski, Yusuf Aytar, Sjoerd van Steenkiste, Kelsey Allen, and Thomas Kipf. 2024. Neural Assets: 3D-Aware Multi-Object Scene Synthesis with Image Diffusion Models. In Advances in Neural Information Processing Systems.

[60] Ruihang Xu, Dewei Zhou, Fan Ma, and Yi Yang. 2026. ContextGen: Contextual Layout Anchoring for Identity-Consistent Multi-Instance Generation. In International Conference on Learning Representations. 95978–96007. https://proceedings.iclr.cc/paper\_files/paper/2026/file/9b01b79449b54c24ead5725e14affa79-Paper-Conference.pdf [61] Zhiyuan You, Xin Cai, Jinjin Gu, Tianfan Xue, and Chao Dong. 2025. Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 14483–14494. [62] Xin Yu, Tianyu Wang, Soo Ye Kim, Paul Guerrero, Xi Chen, Qing Liu, Zhe Lin, and Xiaojuan Qi. 2025. ObjectMover: Generative Object Movement with Video Prior. arXiv:2503.08037 [cs.GR] https://arxiv.org/abs/2503.08037 [63] Qihang Zhang, Yinghao Xu, Chaoyang Wang, Hsin-Ying Lee, Gordon Wetzstein, Bolei Zhou, and Ceyuan Yang. 2025. 3 Dit Scene: Editing Any Scene via Language-guided Disentangled Gaussian Splatting. In The Thirteenth International Conference on Learning Representations. https://openreview.net/forum?id=iKDbLpVgQc [64] Zewei Zhang, Huan Liu, Jun Chen, and Xiangyu Xu. 2025. GoodDrag: Towards Good Practices for Drag Editing with Diffusion Models. In The Thirteenth International Conference on Learning Representations. [65] Ruisi Zhao, Zechuan Zhang, Zongxin Yang, and Yi Yang. 2025. 3D Object Manipulation in a Single Image using Generative Models. arXiv:2501.12935 [cs.CV] https://arxiv.org/abs/2501.12935 [66] Zhaohui Zheng, Ping Wang, Wei Liu, Jinze Li, Rongguang Ye, and Dongwei Ren. 2020. Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. Proceedings of the AAAI Conference on Artificial Intelligence 34, 07 (Apr. 2020), 12993–13000. doi:10.1609/aaai.v34i07.6999 [67] Dewei Zhou, Xinyu Huang, Xun Wang, Ji Xie, Yabo Zhang, Liang Li, Kunchang Li, Zongxin Yang, and Yi Yang. 2026. MetaPoint: Unlocking Precise Spatial Control in Agentic Visual Generation. arXiv preprint arXiv:2606.05031 (2026). [68] Dewei Zhou, Mingwei Li, Zongxin Yang, and Yi Yang. 2025. Dreamrenderer: Taming multi-instance attribute control in large-scale text-to-image models. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 16712-16722. [69] Dewei Zhou, You Li, Fan Ma, Zongxin Yang, and Yi Yang. 2024. Mige++: Advanced multi-instance generation controller for image synthesis. IEEE Transactions on Pattern Analysis and Machine Intelligence 47, 3 (2024), 1714–1728. [70] Dewei Zhou, You Li, Fan Ma, Xiaoting Zhang, and Yi Yang. 2024. Mige: Multi-instance generation controller for text-to-image synthesis. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 6818–6828. [71] Dewei Zhou, You Li, Zongxin Yang, and Yi Yang. 2026. Refineanything: Multimodal region-specific refinement for perfect local details. arXiv preprint arXiv:2604.06870 (2026). [72] Chaoran Zhu, Hengyi Wang, Yik Lung Pang, and Changjae Oh. 2025. LaVA-Man: Learning Visual Action Representations for Robot Manipulation. arXiv:2508.19391 [cs.RO] https://arxiv.org/abs/2508.19391

## A Experimental Details

## A.1 Training Details

This section adds training details that were omitted from the main paper for space. Base model and fine-tuning. We take Qwen-Image-Edit-2511 [39] as the backbone; it is a standard choice for image-editing fine-tuning. We add LoRA [17] with rank 128 mainly to the self-attention blocks of the DiT, and use a smaller rank on the remaining layers (e.g., MLPs). Prompt template. The prompt follows this template:
"Assume the image is in a 3D space where the origin is at the top-left-near corner of the image. The X-axis ranges from left (0) to right (1), the Y-axis ranges from top (0) to bottom (1), and the Z-axis (depth) ranges from near (0) to far (1). Move the <OBJECT\_NAME> at <SOURCE\_POSITION> to <TARGET\_POSITION>, and <OBJECT\_EDIT\_INSTRUCTIONS>. <ADDITIONAL\_INSTRUCTIONS>." Our pairs come from real videos, so edits are not limited to the object positions. We use an LLM [41] to compare the source and target images and generate the <OBJECT\_EDIT\_INSTRUCTIONS> and <ADDITIONAL\_INSTRUCTIONS> for changes beyond pure relocation. Depth estimation. Depth maps are produced with Depth-Anything-3 [27]. Single-view depth estimation is not reliable enough for our setting, so at training time we always feed the model an image pair from the same edit. The edited image is paired with the source to obtain $D_{edit}$ ; the target is paired with the source to obtain the target depth $D_{tgt}$ . In symbols, where $D_{edit}$ , $D_{src}$ , and $D_{tgt}$ are depth estimates for the edited, source, and target frames, and $I_{src}$ , $I_{edit}$ , $I_{tgt}$ are the corresponding RGB inputs. Depth supervision uses $D_{edit}$ against $D_{tgt}$ .

$$
\mathbf {D} _ {\mathrm{src}}, \mathbf {D} _ {\mathrm{edit}} = \mathrm{DA3} ([ \mathbf {I} _ {\mathrm{src}}, \mathbf {I} _ {\mathrm{edit}} ]),\tag{25}
$$

$$
\mathbf {D} _ {\mathrm{src}}, \mathbf {D} _ {\mathrm{tgt}} = \mathrm{DA3} \big (\left[ \mathbf {I} _ {\mathrm{src}}, \mathbf {I} _ {\mathrm{tgt}} \right] \big),\tag{26}
$$

Depth is predicted at roughly the source resolution. We use the same paired-input procedure at evaluation time.

## A.2 Experimental Settings for Baselines

We group baselines by how spatial control is given: (1) Explicit 2D manipulation. These methods expect explicit 2D cues. We supply masks, coordinates, and bounding boxes as required. This set includes GoodDrag [64], LightningDrag [46], OBJECT 3DIT [31], Move-and-Act [23], and PixelMan [22]. (2) Explicit 3D manipulation. These methods take 3D-style controls (e.g., 3D coordinates or camera pose). We provide the 3D inputs each implementation needs. This set includes GeoDiffuser [44] and DiffusionHandles [36]. (3) Implicit editing. These systems do not accept explicit spatial handles. We spell out 3D spatial information in text using the template in Sec. A.1, and we add source images marked with the object boxes and overlays for the target regions to guide the model to understand the editing context and perform the editing. This set includes ChronoEdit [58], GPT-Image-1.5 [34], Qwen-Image-2.0-Pro [40], and Nano Banana Pro [10]. Most explicit-control baselines do not accept an extra free-text prompt beyond spatial inputs. So we omit any additional instructions for all baselines. For a baseline that only supports manipulating one object at a time, we run it iteratively until all objects are handled. Overall, we tailor inputs for each baseline and tune its interface so it receives as complete spatial information as its API allows.

## A.3 Details on Metrics

Localizing manipulated objects. Locating the moved object in generated images is challenging. Feature-based matching $[47]$ is too coarse for grounding, and generic detectors $[7]$ can be unreliable on edited content. Some baselines may leave a copy at the source, which can confuse the detectors and lead to suboptimal object localization. We use a two-stage procedure: Qwen-3.5-Plus $[41]$ proposes coarse boxes with multimodal reasoning, and SAM3 $[7]$ refines them to masks. We pass the ground-truth boxes from the benchmark dataset into the prompt and ask Qwen-3.5-Plus to look for the manipulated object near the target region first, then outside it, and to return a short phrase that uniquely describes that object. SAM3 then refines the coarse box with that phrase to produce the mask. Penalizing missing objects. If the VLM cannot find the object or the mask is empty—sometimes happens when the edit removes the object or collapses to severe artifacts—we still count the sample instead of dropping it. Accuracy-style scores are set to zero for that case. Distance-style scores (Chamfer, centroid, etc.) use a data-driven penalty derived from the global distribution of successful localization:

$$
p = \max (q _ {0. 9 9}, 1. 2 \cdot q _ {0. 9 5}),\tag{27}
$$

where $q_{\tau}$ denotes the $\tau$ -quantile of the empirical metric distribution over successfully localized manipulated objects. Phys-VLM scoring. For each edited image, the VLM receives both the result and a copy annotated with manipulated-object boxes, and assigns a score from 1 to 5. It jointly considers lighting and material consistency, shadows and reflections, contact and edge blending, perspective and scale, depth ordering and occlusion, and global scene coherence. A score of 1 indicates severe artifacts or physical violations, 3 denotes an overall plausible result with noticeable inconsistencies, and 5 is reserved for highly realistic and physically coherent edits. We average the image-level scores for reporting.

## B Additional Analysis and Validation

## B.1 Robustness to the 3D Foundation Model

The 3D transformation module is not tied to a particular geometry backbone. We keep the editor checkpoint and the ManipEval evaluation protocol fixed, and replace only the off-the-shelf 3D model used to construct the preview. Neither the 3D backbones nor the editor are further fine-tuned for this comparison. As shown in Tab. 4, all tested variants retain a positive average geometric improvement over Nano Banana Pro, although the stronger DA3 prior gives the best overall result. This indicates that the method benefits from better geometry but does not rely exclusively on a single estimator. ChronoEdit Qwen-Image-2.0-Pro GPT-Image-1.5 Nano Banana Pro

Source  
Target  
3D View  
Ours  
![](images/18.jpg)  

Figure 9: More qualitative results on ManipEval. For baseline methods, misplaced objects and objects still left at the source are marked with red boxes, and correctly manipulated objects are indicated by green boxes.

Table 4: Robustness to different 3D foundation models. Scores are normalized to [0, 100]. Geo. $\Delta$ is the average signed improvement over Nano Banana Pro across the four geometry metrics after aligning metric directions.

<table><tr><td>Method</td><td>DIoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25}$ ↑</td><td>Chamfer↓</td><td>Geo.  $\Delta$ ↑</td></tr><tr><td>Nano Banana Pro</td><td>59.97</td><td>55.02</td><td>46.11</td><td>25.33</td><td>+0.00</td></tr><tr><td>Ours (DA2)</td><td>61.26</td><td>51.53</td><td>47.93</td><td>22.80</td><td>+2.28</td></tr><tr><td>Ours (MoGe)</td><td>60.68</td><td>49.81</td><td>51.14</td><td>21.82</td><td>+3.62</td></tr><tr><td>Ours (VGGT)</td><td>60.92</td><td>48.95</td><td>48.11</td><td>21.62</td><td>+3.18</td></tr><tr><td>Ours (Pi3X)</td><td>62.71</td><td>51.21</td><td>50.21</td><td>20.23</td><td>+3.94</td></tr><tr><td>Ours (DA3)</td><td>65.33</td><td>49.53</td><td>51.08</td><td>18.93</td><td>+5.55</td></tr></table>

## B.2 Preview Error Audit

The preview can inherit errors from depth, camera, or mask estimation and from sparse point projection. Fig. 10 illustrates common artifacts, including incomplete boundaries, missing regions under large depth changes, incorrect occlusion ordering, and fragmented surfaces. The final editor can often use the source image to restore appearance while following the coarse target geometry, but the preview remains an important condition rather than an error-free target. Severe geometry or segmentation failures can therefore propagate to the output, as discussed further in Sec. C.

## B.3 Blind Human Evaluation

ManipEval and the training data are disjoint; no evaluation example is used for training. We conduct a blind pairwise evaluation on a 50-case subset of ManipEval. Each case is compared against Nano Banana Pro and Qwen-Image-2.0-Pro, producing 100 anonymous A/B tasks. Ten annotators each evaluate 30 tasks, so every task receives three independent ratings and the study contains 300 task-level ratings. Method identity and left/right ordering are hidden. For each pair, annotators use a five-level choice (A clearly better, A slightly better, tie/uncertain, B slightly better, or B clearly better) on placement and scale, object identity, contact and occlusion, and overall plausibility. The preference rate in Tab. 5 is computed as $(N_{\mathrm{ours}} + 0.5N_{\mathrm{tie}})/N_{\mathrm{all}}$ . The “Overall” column is a separate overall-plausibility judgment, not an average of the other criteria. PhyEdit is preferred across all four criteria against both baselines, including a 78.0% overall preference against Nano Banana Pro.

![](images/19.jpg)  

Figure 10: Representative imperfect 3D-transformed previews and their corresponding final outputs. Red dashed boxes mark the manipulated regions. The examples cover boundary and mask errors, distortion under large depth changes, occlusion-order errors, and noisy or fragmented projected surfaces.

Table 5: Blind human preference. Entries are PhyEdit preference rates (%) over each baseline, with ties assigned half weight.

<table><tr><td>Baseline</td><td>Place/Scale</td><td>Identity</td><td>Contact</td><td>Overall</td></tr><tr><td>Nano Banana Pro</td><td>81.3</td><td>69.0</td><td>74.0</td><td>78.0</td></tr><tr><td>Qwen-Image-2.0-Pro</td><td>85.3</td><td>78.7</td><td>83.0</td><td>85.3</td></tr></table>

We additionally compare the direction of task-level automatic-score differences with the direction of annotator-averaged judgments. After excluding comparisons tied under either signal, Phys-VLM agrees with contact and occlusion judgments in 33/34 comparisons (97.1%). RA-DINO agrees with the mean of placement and identity judgments in 83/95 comparisons (87.4%). The Phys-VLM denominator is small because its discrete score ties on 66 of the 100 tasks. We therefore treat these results as directional sanity checks that complement the human preferences, not as a complete validation of either automatic metric.

## B.4 General Editing During Manipulation

PhyEdit is specialized for 3D object manipulation rather than unrestricted text editing. We nevertheless test whether the added manipulation conditioning suppresses the backbone's ability to follow local appearance instructions. The test contains 300 object-specific prompts over 200 ManipEval items, with two generations per prompt. It covers color or material changes, surface patterns or marks, and local additions. The PhyEdit output must satisfy the appearance edit and 3D relocation in the same generation. For Qwen-Image-Edit, edit success is measured in an editing-only run, while its 3D metrics come from a separate manipulation-only run; this makes the comparison an ability-retention stress test rather than a claim of identical task difficulty. As shown in Tab. 6, the overall edit-success difference is 1.3 points, while PhyEdit retains substantially better 3D accuracy in the joint setting. Qualitative examples are shown in Fig. 11. Fine-grained text, logos, and small patterns remain more difficult and are outside the main claim of this work.

## B.5 Efficiency and Adaptation Cost

We profile 200 ManipEval inputs on one GPU at $768 \times 432$ , with 28 denoising steps and batch size 1. The first five inputs are used for warm-up, and Tab. 7 reports mean compute time over the remaining 195 images; file I/O is excluded. DA3 depth and camera estimation plus preview projection require 0.152 seconds per image. The larger end-to-end difference comes primarily from processing the additional visual condition in the editor. Peak VRAM increases from 57.7 to 59.0 GB. The base model weights remain frozen during adaptation, and the LoRA modules contain 613.5M trainable parameters, or 2.92% of the transformer. In matched micro-batch measurements, adding decoded-image depth supervision increases training time from 3.23 to 4.03 seconds per micro-batch.

## B.6 More Qualitative Results on ManipEval

Additional qualitative comparisons are shown in Fig. 9. Manipulation accuracy and consistency. In the first two rows most baselines miss the correct placement. GPT-Image-1.5 (row 1) and Qwen-Image-2.0-Pro (row 2) sometimes move the object but mainly rescale it. The result of the manipulation looks like a 2D scale change rather than a true depth shift. Object identity and fine details. In rows 3–6 depth placement is often wrong. In rows 4–5 Nano Banana Pro is closer, yet lighting or scale can look slightly unrealistic. Multi-object editing. In the last two rows many baselines fail to handle part of the manipulation requests. Even Nano Banana Pro finishes only a subset of objects, whereas our method moves each target as requested consistently.

![](images/20.jpg)

Table 6: General-edit success (%) and 3D accuracy. Qwen-Image-Edit uses separate editing-only and manipulation-only runs; PhyEdit performs both in the same generation.

<table><tr><td rowspan="2">Method</td><td colspan="4">General-edit success (%)</td><td colspan="3">3D accuracy</td></tr><tr><td>Color↑</td><td>Pattern↑</td><td>Local↑</td><td>All↑</td><td>DIoU↑</td><td>AbsRel↓</td><td>Chamfer↓</td></tr><tr><td>Qwen-Image-Edit</td><td>89.9</td><td>88.6</td><td>86.8</td><td>88.8</td><td>53.28</td><td>64.63</td><td>46.31</td></tr><tr><td>Ours</td><td>88.6</td><td>86.4</td><td>86.1</td><td>87.5</td><td>63.68</td><td>47.79</td><td>20.97</td></tr></table>

Source Image  
3D Manipulate Only  
(Inset: zoomed box text, illustrating detail preservation.)  
3D manipulate with an Additional Edit  
Make the man give a thumbs-up Make the box shiny metallic silver  
Make the man hold a baseball bat while facing the camera  
Open the window blinds and brighten the kitchen

Figure 11: Examples of applying additional appearance or local editing instructions during 3D manipulation. The two added edits in each row are, from top to bottom: flipping the shoe and adding a swoosh; changing the man's gesture and the box material; adding a baseball bat and opening the window blinds. Faces are anonymized except where facial state is necessary to visualize the requested edit.  

Table 7: Single-GPU inference profile. Runtime is the mean compute time per image; memory is peak VRAM.

<table><tr><td>Component or setting</td><td>Runtime (s)</td><td>Peak VRAM (GB)</td></tr><tr><td>DA3 depth/camera</td><td>0.124</td><td>9.26</td></tr><tr><td>Preview projection</td><td>0.028</td><td>-</td></tr><tr><td>3D preprocessing total</td><td>0.152</td><td>-</td></tr><tr><td>Base Qwen-Image-Edit</td><td>7.67</td><td>57.7</td></tr><tr><td>PhyEdit end-to-end</td><td>11.78</td><td>59.0</td></tr></table>

## B.7 Results on ManipEval Split by Object Number

Multi-object scenes in ManipEval contain two to four edited objects. Compared to the single-object split, depth changes are not large for every object in a scene; however, at least one object has a clear depth shift, and the average depth change remains quite substantial. Quantitative results for each split are in Tabs. 8 and 9. The two splits are not directly comparable, but the tables suggest the gap versus strong baselines can shift with the number of objects. On the single-object split, our method leads on the manipulation metrics in Tab. 8; exact values are in the table. Relative to Nano Banana Pro, Chamfer distance improves by 5.19 points and Absolute Relative Error decreases by 2.50 points, with consistent gains also on DIoU, Mask IoU and Phys-VLM. On the multi-object split (Tab. 9), the ordering changes, and the same comparison against Nano Banana Pro shows slightly larger differences: Chamfer from 5.19 to 6.58, and $\delta_{1.25}$ from 1.91 to 8.02. This is consistent with the fact that multi-object scene edits require more precise depth and placement consistency. In this setting, our method maintains better physical accuracy and a clearer advantage. Leading closed-source models, especially Nano Banana Pro, can generate high-quality images. But as shown in the qualitative examples above, its results can still have unrealistic lighting or object scale after manipulation, which hurts physical realism. Phys-VLM shows a similar trend across the two splits.

Table 8: Quantitative comparison on ManipEval on single-object items, sorted by Chamfer distance in descending order.

<table><tr><td>Method</td><td>DIoU↑</td><td>Mask IoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25} \uparrow$ </td><td>Chamfer↓</td><td>Centroid↓</td><td>RA-DINO↑</td><td>DeQA↑</td><td>Phys-VLM↑</td></tr><tr><td>GeoDiffuser</td><td>51.36</td><td>18.70</td><td>85.67</td><td>24.72</td><td>93.34</td><td>73.95</td><td>15.40</td><td>60.23</td><td>66.08</td></tr><tr><td>Object 3DIT</td><td>45.34</td><td>10.03</td><td>87.47</td><td>26.78</td><td>91.11</td><td>77.96</td><td>14.64</td><td>48.70</td><td>69.70</td></tr><tr><td>Move-and-Act</td><td>50.54</td><td>12.65</td><td>83.88</td><td>26.76</td><td>73.83</td><td>68.99</td><td>15.32</td><td>64.20</td><td>66.70</td></tr><tr><td>LightningDrag</td><td>51.99</td><td>17.94</td><td>74.68</td><td>27.84</td><td>66.65</td><td>64.31</td><td>21.93</td><td>72.80</td><td>92.00</td></tr><tr><td>Qwen-Image-Edit</td><td>51.41</td><td>12.70</td><td>86.77</td><td>36.54</td><td>66.43</td><td>64.38</td><td>25.56</td><td>74.76</td><td>92.80</td></tr><tr><td>GoodDrag</td><td>51.05</td><td>13.65</td><td>88.85</td><td>31.55</td><td>65.55</td><td>67.10</td><td>22.69</td><td>74.20</td><td>91.50</td></tr><tr><td>DiffusionHandles</td><td>58.73</td><td>20.21</td><td>67.91</td><td>27.72</td><td>65.54</td><td>58.20</td><td>20.80</td><td>64.25</td><td>52.70</td></tr><tr><td>PixelMan</td><td>50.10</td><td>11.81</td><td>84.13</td><td>34.65</td><td>62.98</td><td>66.13</td><td>22.53</td><td>72.61</td><td>83.30</td></tr><tr><td>ChronoEdit</td><td>48.79</td><td>9.28</td><td>85.58</td><td>32.55</td><td>58.09</td><td>62.37</td><td>23.82</td><td>73.87</td><td>91.85</td></tr><tr><td>GPT-Image-1.5 $^{\dagger }$ </td><td>51.57</td><td>11.55</td><td>91.56</td><td>33.31</td><td>50.82</td><td>60.91</td><td>23.62</td><td>74.02</td><td>87.24</td></tr><tr><td>Qwen-Image-2.0-Pro $^{\dagger }$ </td><td>56.34</td><td>15.63</td><td>69.77</td><td>36.20</td><td>39.11</td><td>49.68</td><td>30.98</td><td>67.11</td><td>81.21</td></tr><tr><td>Nano Banana Pro $^{\dagger }$ </td><td>63.35</td><td>22.40</td><td>69.16</td><td>44.20</td><td>26.45</td><td>34.91</td><td>38.49</td><td>76.37</td><td>90.20</td></tr><tr><td>Ours</td><td>66.29</td><td>29.10</td><td>66.66</td><td>46.11</td><td>21.26</td><td>34.45</td><td>39.14</td><td>74.37</td><td>93.23</td></tr></table>

Table 9: Quantitative comparison on ManipEval on multi-object items, sorted by Chamfer distance in descending order.

<table><tr><td>Method</td><td>DIoU↑</td><td>Mask IoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25} \uparrow$ </td><td>Chamfer↓</td><td>Centroid↓</td><td>RA-DINO↑</td><td>DeQA↑</td><td>Phys-VLM↑</td></tr><tr><td>DiffusionHandles</td><td>53.72</td><td>17.55</td><td>46.81</td><td>35.74</td><td>79.35</td><td>59.70</td><td>13.35</td><td>59.42</td><td>41.10</td></tr><tr><td>GeoDiffuser</td><td>52.07</td><td>21.49</td><td>49.79</td><td>38.01</td><td>61.58</td><td>55.14</td><td>14.17</td><td>53.24</td><td>43.27</td></tr><tr><td>Move-and-Act</td><td>43.25</td><td>9.29</td><td>53.05</td><td>31.85</td><td>56.91</td><td>56.97</td><td>10.69</td><td>57.39</td><td>55.00</td></tr><tr><td>Object 3DIT</td><td>47.92</td><td>10.33</td><td>46.39</td><td>38.72</td><td>40.29</td><td>51.06</td><td>13.99</td><td>47.31</td><td>63.60</td></tr><tr><td>GoodDrag</td><td>51.08</td><td>12.92</td><td>50.16</td><td>36.85</td><td>37.65</td><td>49.17</td><td>18.98</td><td>73.96</td><td>78.59</td></tr><tr><td>PixelMan</td><td>48.87</td><td>11.17</td><td>48.79</td><td>35.55</td><td>37.62</td><td>47.63</td><td>19.81</td><td>72.96</td><td>63.90</td></tr><tr><td>ChronoEdit</td><td>49.05</td><td>9.24</td><td>46.02</td><td>40.16</td><td>32.62</td><td>46.39</td><td>19.65</td><td>76.71</td><td>92.45</td></tr><tr><td>LightningDrag</td><td>55.63</td><td>19.86</td><td>39.45</td><td>44.13</td><td>29.81</td><td>43.44</td><td>21.91</td><td>74.41</td><td>85.20</td></tr><tr><td>Qwen-Image-Edit</td><td>55.14</td><td>14.91</td><td>42.49</td><td>44.68</td><td>28.97</td><td>41.02</td><td>26.62</td><td>76.58</td><td>88.30</td></tr><tr><td>GPT-Image-1.5 $^{\dagger }$ </td><td>53.09</td><td>11.14</td><td>50.55</td><td>39.65</td><td>28.87</td><td>44.72</td><td>23.97</td><td>77.61</td><td>90.10</td></tr><tr><td>Nano Banana Pro $^{\dagger }$ </td><td>56.55</td><td>15.43</td><td>40.74</td><td>48.04</td><td>23.75</td><td>36.13</td><td>31.00</td><td>78.61</td><td>91.92</td></tr><tr><td>Qwen-Image-2.0-Pro $^{\dagger }$ </td><td>56.62</td><td>15.57</td><td>42.22</td><td>46.54</td><td>21.68</td><td>37.62</td><td>31.11</td><td>69.39</td><td>84.60</td></tr><tr><td>Ours</td><td>64.38</td><td>25.30</td><td>32.40</td><td>56.06</td><td>17.17</td><td>29.80</td><td>34.68</td><td>76.58</td><td>94.21</td></tr></table>

Overall, this split-by-object-number analysis shows that our method keeps an advantage on geometry-sensitive metrics in both settings, and that this advantage is more pronounced in the multi-object case.

## C Limitations

## Insufficient prompt control.

As discussed in Sec. A.1, changes in real-video image pairs are not always fully aligned with the additional prompt and the text may not cover all visible edits. In addition, our current training does not include dedicated optimization for the additional free-form text branch. As a result, prompt control from free-text additional instructions is still not that strong, especially for fine-grained constraints about where to edit and where to preserve content. Failure to handle extreme cases. Our method can still fail in difficult scenes. Artifacts are more likely when the request is highly complex, the scene is heavily cluttered, or the target motion is geometrically extreme (e.g., moving an object too close to the camera, where parts may fall behind the lens, or where projected geometry becomes too dense). Likewise, when an object is moved from far distance to near distance, appearance details may not be recovered reliably. Dependence on upstream geometry. Depth, camera, and mask errors directly affect the transformed preview. The backbone comparison and qualitative audit show some tolerance to imperfect previews, but severe errors, transparent or reflective objects, and texture-poor regions remain failure cases. The explicit module models rigid relocation, projection, scale, and depth ordering rather than forces, collisions, or dynamics; depth supervision likewise does not ensure complete geometric or physical correctness.