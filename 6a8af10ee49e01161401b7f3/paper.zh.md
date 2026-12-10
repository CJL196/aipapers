# PhyEdit：通过基于物理的图像编辑迈向真实世界物体操作

徐瑞航
浙江大学
中国杭州
ruihangxu@zju.edu.cn 周德伟
浙江大学
中国杭州
zdw1999@zju.edu.cn 马凡
浙江大学
中国杭州
mafan@zju.edu.cn 沈晓龙
浙江大学
中国杭州
sxlongcs@zju.edu.cn 杨毅
浙江大学
中国杭州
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

## 摘要

在图像编辑中实现符合物理规律的物体操控，对于其在交互式世界模型中的潜在应用至关重要。然而，现有的视觉生成模型往往难以实现精确的空间操控，导致物体的缩放和定位不正确。这一局限性主要源于缺乏融入 3D 几何和透视投影的显式机制。为了实现准确的操控，我们开发了 PhyEdit，这是一个图像编辑框架，利用显式几何模拟作为上下文 3D 感知的视觉引导。通过将这种即插即用的 3D 先验与联合 2D-3D 监督相结合，我们的方法有效提高了物理准确性和操控一致性。为了支持该方法并评估性能，我们提出了一个真实世界数据集 RealManip-40K，用于 3D 感知物体操控，包含配对图像和深度标注。我们还提出了 ManipEval，这是一个具有多维指标的基准，用于评估 3D 空间控制和几何一致性。大量实验表明，我们的方法在 3D 几何准确性和操控一致性方面均优于现有方法，包括强大的闭源模型。代码开源地址：https://github.com/nenhang/PhyEdit.

## 计算分类系统概念

\- 计算方法论 $\rightarrow$ 图像操作。

## 关键词 图像编辑，基于物理的编辑，物体操纵

## 1 引言

扩散模型在图像生成和编辑方面取得了令人瞩目的成果。最近的视觉生成模型 $[5, 10, 26, 34, 40]$ 能够进行无缝编辑，例如在二维层面操作物体。这些通用模型以及专用于物体操作的模型 $[22, 23, 46, 62, 64]$ 在提示词包含详细坐标指令（例如“将物体移动到位置 $(x, y)$"）时，能够执行精确的空间平移。然而，对于新兴的现实世界应用而言，二维层面的操作往往不足。例如，由视觉先验引导的以物体为中心的机器人操作 $[3, 37, 72]$ 需要在三维空间中进行精确的物理操作。这要求模型充当交互式世界模型，能够渲染具备三维感知能力且几何一致的状态转移。实现如此精确的渲染仍然是一个重大挑战。

现有模型在充当可靠状态渲染器方面的局限性主要源于两个方面。(1) 缺乏显式的 3D 与物理控制。近期的大型视觉生成模型试图从视觉数据中学习世界动态规律 [4, 21, 25]。然而，由于缺乏融入透视投影规律的显式机制，这些模型往往产出不符合物理规律的行为，例如物体运动过程中错误的尺度变化和不一致的轨迹。在实际应用中，这一局限性阻碍了精确的物体操控，迫使用户只能使用模糊的文本提示（如“更远”或“更近”）或粗略的缩放因子，导致细粒度几何操控无法实现。(2) 缺乏高质量的真实世界数据集与基准测试。现有的图像编辑数据集 [6, 46, 64] 很少关注具备 3D 感知的空间变化和真实世界的物理规律。同时，3D 资产数据集 [11, 31, 62] 主要利用 3D 引擎合成。其中包含的非刚性真实世界物体很少。这限制了训练模型在模拟真实世界时的泛化能力。此外，相关基准测试 [23, 31, 47, 64] 通常仅评估 2D 指标而忽视深度准确性。为了促进 3D 图像编辑的研究，需要一个高质量的真实世界数据集以及一个具备适当 3D 评估指标的基准测试。为了弥合这一差距，我们提出了 PhyEdit，通过将 3D 感知编辑构建为生成式状态渲染，向真实世界物体操控迈出了一步。在来自用户或交互系统的显式 3D 移动指令驱动下，我们基于 DiT 的方法在处理几何位移的同时，自然地兼顾了变形和遮挡等隐式物理效应。具体而言，我们的框架包含一个即插即用的上下文 3D 感知视觉引导模块以注入几何先验，以及一种利用 2D 和 3D 监督来提高空间准确性的非侵入式联合损失策略。伴随该框架，我们提出了 RealManip-40K，这是一个专为 3D 感知物体操控定制的高质量真实世界数据集。该数据集提供了展示 3D 空间中物理物体操控的真实世界图像对，以及详细的深度标注。我们还设计了一个专用基准测试 ManipEval，包含代表性指标以评估空间控制准确性。总之，我们的主要贡献有三方面：
- 方法：我们开发了 PhyEdit，这是一个专为物理精确图像编辑设计的基于 DiT 的框架。它利用上下文 3D 视觉引导模块和 2D-3D 联合监督来提高操控准确性。
- 数据集与基准测试：我们引入了 RealManip-40K 和 ManipEval，用于训练和评估真实世界的 3D 感知物体操控。
- 最先进的性能：与现有基线相比，我们的方法在 ManipEval 上的 3D 操控精度方面取得了更优越的性能。消融实验证实了我们设计选择的有效性。

## 2 相关工作

## 2.1 物体操纵

在交互式世界模型的语境下，操纵图像内物体的空间排列可被视为渲染状态转移。2D 物体操纵。为了实现此类转移，现有作用于 2D 平面的方法通常分为两类：基于拖拽的方法和显式操纵。基于拖拽和点条件的方法 $[28, 35, 47, 64, 67]$ 允许用户通过指定控制点移动视觉内容，但它们通常需要在推理期间进行耗时的逐图像优化。或者，显式操纵和针对特定区域的细化流程 $[12, 22, 23, 71]$ 通过平移、细化和背景修复来处理目标主体或选定区域，然而它们往往难以处理复杂遮挡和多物体交互。尽管这些范式有效地编辑了图像平面内的物体，但它们缺乏对 3D 场景几何结构的结构化理解。3D 物体操纵。为了解决这一局限性，另一条研究路线从 3D 视角处理操纵问题。早期方法先从图像或视频中恢复显式 3D 几何 $[9, 18, 45, 51, 65]$，然后再进行后续操纵或渲染。在编辑流程中，最终图像质量很大程度上取决于重建几何和光照的准确性，且非刚性形变仍然困难。更近的工作通过将 3D 空间信息或视觉生成先验直接纳入编辑过程，避免了繁重的重建。例如，一些方法在潜空间内应用 3D 变换 $[36, 44]$，将空间或时空信息编码为词元 $[49, 59]$，或使用视频生成来引导空间移动 $[43, 58, 62]$。我们的工作遵循这条生成式研究路线，但强调基于物理的仿真以实现精确的 3D 物体操纵。

## 2.2 物体操作的数据集与基准

当前真实世界图像编辑数据集 $[6, 8, 53]$ 主要关注运动或形状变化。它们缺乏清晰反映物理规律的样本，例如由深度移动引起的透视尺寸变化。另一方面，3D 模拟数据集 $[1, 31]$ 视觉多样性有限，且通常专注于单个孤立物体。它们无法反映真实世界状态转换过程中多个物体间的复杂交互。在评估方面，现有基准 $[23, 31, 35, 47]$ 主要衡量图像特征距离和整体质量，而非测试实际物理与几何维度上的控制精度。

![](images/10.jpg)  

Figure 2: Overview of PhyEdit. User and target inputs are first processed via the 3D transformation module. The resulting conditions are then fed into the backbone for the training forward pass, followed by 2D and 3D level joint supervision.

## 3 方法

## 3.1 预备知识

用于图像编辑的扩散 Transformer。扩散 Transformer (DiT) 模型 $[38]$ 广泛应用于图像生成与编辑，因为它们支持灵活的多模态条件控制。对于单个去噪步骤，DiT 输入词元序列为，其中 $T_{text}$ 为文本提示嵌入，$T_{latent}$ 为噪声图像潜在词元，$T_{cond}$ 表示额外条件词元。此处 $[\cdot;\cdot]$ 表示拼接。

$$
\mathbf {T} = \left[ \mathbf {T} _ {\mathrm{text}}; \mathbf {T} _ {\mathrm{latent}}; \mathbf {T} _ {\mathrm{cond}} \right],\tag{1}
$$

给定干净潜变量 $z_{0}$ 和噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$，流匹配定义了一条由 $t \in [0, 1]$ 参数化的线性插值路径：

$$
\mathbf {z} _ {t} = (1 - t) \mathbf {z} _ {0} + t \boldsymbol {\epsilon}.\tag{2}
$$

沿此路径的对应目标速度为 $v^{*} = \epsilon - z_{0}$ 。DiT 模型被训练用于预测该速度：

$$
\mathcal {L} _ {\mathrm{flow}} = \mathbb {E} _ {t, \mathbf {z} _ {0}, \epsilon} \left[ \left\| v _ {\theta} (\mathbf {T}, t) - (\epsilon - \mathbf {z} _ {0}) \right\| _ {2} ^ {2} \right].\tag{3}
$$

此处 $v_{\theta}$ 为预测速度，损失函数使其与目标速度 $\mathbf{v}^*$ 相匹配。多视角三维基础模型。多视角三维基础模型从一组输入图像中联合预测场景几何和相机参数。近期方法如 VGGT [54]、Pi3 [55] 和 Depth-Anything-3 [27] 采用 Transformer 后接若干预测头 [42]。给定 N 张输入图像 $\{I_{i}\}_{i=1}^{N}$，每张图像被编码并与一个可学习相机词元配对；整个序列被联合处理：

$$
\left[ \left\{z _ {\mathrm{cam}, i} \right\}; \left\{\mathbf {Z} _ {i} \right\} \right] = F \Big (\left[ \left\{x _ {\mathrm{cam}, i} \right\}; \left\{E (I _ {i}) \right\} \right] \Big), \quad i = 1, \ldots , N.\tag{4}
$$

$E(\cdot)$ 是共享图像编码器，$x_{cam,i}$ 是用于视图 i 的可学习相机词元，F 是跨视图变换器。它输出每视图相机特征 $z_{cam,i}$ 和视觉词元 $Z_{i}$。预测头输出每个视图的深度和相机位姿：

$$
D _ {i} = H _ {d} (\mathbf {Z} _ {i}), \qquad (R _ {i}, t _ {i}) = H _ {\mathrm{cam}} (z _ {\mathrm{cam}, i}),\tag{5}
$$

其中 $H_{d}$ 和 $H_{cam}$ 为共享预测头，$D_{i}$ 为视图 i 的深度图，$(R_{i}, t_{i})$ 为其相机旋转和平移。

## 3.2 模型架构

整体架构。为了有效地利用 3D 先验进行物体操控，我们将 DiT 编辑主干网络与 3D 基础模型相结合（图 2）。该框架包含三个部分：(1) 一个生成深度感知预览的 3D 变换模块，(2) DiT 去噪主干网络，以及 (3) 2D 潜在空间和 3D 深度空间中的联合训练损失。3D 变换模块。给定源图像 $I_{src}$ 、物体掩码 $M_{o}$ （手动或自动）以及变换向量 $\Delta p_{o}$ ，我们首先预测深度 D 和相机姿态 $(R, t)$ ，然后在 3D 空间中直接编辑物体：

$$
\mathbf {P} _ {o} = \operatorname{Unproj} (I _ {\mathrm{src}}, M _ {o}, D, R, t),\tag{6}
$$

$$
\mathbf {P} _ {o} ^ {\prime} = \mathbf {P} _ {o} + \Delta \mathbf {p} _ {o},\tag{7}
$$

$$
I _ {\mathrm{prev}} = \operatorname{Proj} (\mathbf {P} _ {o} ^ {\prime}, R, t).\tag{8}
$$

预览图像 $I_{prev}$ 作为 DiT 的附加条件使用；它并不替换源图像。源图像仍然是 Qwen-Image-Edit 主干网络的原生视觉输入，而预览图则提供显式几何引导。受先前工作 [60, 68–70] 启发，该设计天然支持无需迭代编辑的多物体操控。

![](images/11.jpg)  

Figure 3: Samples from RealManip-40K. The objects are annotated with red and orange boxes. The normalized 3D object coordinates $(x, y, z)$ follow an image-aligned coordinate system with the origin at the top-left-near corner.

主干网络训练前向传播。训练期间，DiT 输入融合了文本、噪声潜变量、源图像词元和预览词元：

$$
\mathbf {T} = \left[ \mathbf {T} _ {\mathrm{text}}; \mathbf {T} _ {\mathrm{latent}}; \mathbf {T} _ {\mathrm{src}}; \mathbf {T} _ {\mathrm{prev}} \right],\tag{9}
$$

$$
v _ {\theta} (\mathbf {T}, t) = \mathrm{MM-DiT} (\mathbf {T}, t).\tag{10}
$$

此处 $T_{src}$ 和 $T_{prev}$ 分别表示源图像词元和变换预览词元。联合监督。单独使用潜在空间流匹配损失通常不足以实现 3D 操纵，因为它侧重于外观重建而非几何正确性。因此，我们引入了一项深度空间监督项。我们首先估计纯净潜在变量，并解码得到编辑后的图像：

$$
\hat {\mathbf {z}} _ {0} = \mathbf {z} _ {t} - t v _ {\theta} (\mathbf {T}, t),\tag{11}
$$

$$
\hat {I} _ {\mathrm{edit}} = \mathrm{Dec} (\hat {\mathbf {z}} _ {0}),\tag{12}
$$

$$
\mathcal {L} _ {\mathrm{depth}} = \mathrm{SI} \mathrm{Log} \left(D _ {\mathrm{edit}}, D _ {\mathrm{tgt}}\right),\tag{13}
$$

其中 $D_{edit}$ 和 $D_{tgt}$ 分别为编辑后图像和目标图像的深度图。随后我们采用尺度不变对数损失 [13]：

$$
\begin{array}{r} \mathrm{SILog} (D _ {\mathrm{pred}}, D _ {\mathrm{tgt}}) = \frac {1}{N} \sum_ {i = 1} ^ {N} \Delta_ {i} ^ {2} - \frac {1}{N ^ {2}} \left(\sum_ {i = 1} ^ {N} \Delta_ {i}\right) ^ {2}, \\ \Delta_ {i} = \log D _ {\mathrm{pred}} (i) - \log D _ {\mathrm{tgt}} (i), \end{array}\tag{14}
$$

其中 $N$ 为有效深度像素的数量。最终目标函数为，其中 $\lambda_{d}$ 平衡潜在监督与深度监督。

$$
\mathcal {L} = \mathcal {L} _ {\text { flow }} + \lambda_ {d} \mathcal {L} _ {\text { depth }},\tag{15}
$$

与需要大幅架构改动以注入 3D 先验的方法 [44, 59, 63] 相比，我们的方法仅引入了轻量级的条件机制与训练设计。该方法可嵌入到不同的基于 DiT 的编辑模型中，且只需极少修改。

## 3.3 数据集构建

数据集概述。正如第 2.2 节所讨论，现有数据集不足以支持 3D 感知物体操控。因此，我们构建了 REALMANIP-40K，这是一个真实世界的配对图像数据集（$I_{src}$，$I_{tgt}$），其中一个或多个物体在 3D 空间中被操控，尤其是沿深度轴方向。每个配对提供深度图、物体掩码和代表性 3D 物体坐标。如图 3 所示，该数据集涵盖了多样的场景和物体类型。几个特征使其适用于 3D 操控学习：(1) 每个配对包含一个具有显著深度变化的物体。(2) 数据集包含物体部分被遮挡的样本，这强调了场景内的远近关系。(3) 数据集包含多个物体同时被操控的配对，这促使模型学习复杂的空间交互。构建流程如图 4 所示。我们在以下部分详细说明该流程。数据来源。数据质量至关重要：低质量来源会削弱监督信号并损害生成质量。我们从高分辨率且最小重叠的数据集中收集视频，包括 OpenVid-1M [33]、VIDGEN-1M [50] 和 OpenUniDataset [19]。我们还纳入物体跟踪数据集（LaSOT [15]、GoT-10K [20] 和 TrackingNet [32]）作为补充。所有片段均经过视频质量评估 (VQA) [57] 和运动估计 [56] 筛选。相机静态筛选。可靠的操控监督要求每个配对中的相机近似静态。我们使用相机词元聚类，而非光流 [16] 或手工特征匹配 [30]。公式 (5) 中的相机词元 $z_{cam}$ 由 3D 基础模型预测。我们使用 DBSCAN [14] 对这些词元进行聚类，并保留高密度簇作为相机静态片段：

![](images/12.jpg)  

Figure 4: Dataset Construction Pipeline. The workflow consists of four key stages: data source filtering, camera-static clip extraction, depth and mask processing, and depth-aware frame pair selection. At the bottom of the second column, the symbols and represent 3D viewing frustums, denoting that Cluster 1 and Cluster 2 have different camera viewpoints.

$$
\mathcal {C} = \mathrm{DBSCAN} \biggl (\{z _ {\mathrm{cam}} ^ {(k)} \} _ {k = 1} ^ {K}; \epsilon , N _ {\min} \biggr),\tag{16}
$$

其中 $\epsilon$ 为邻域半径，$N_{min}$ 为每个簇的最小样本数。深度与掩码处理。对于每个选定的簇，我们使用 3D 基础模型预测逐帧深度，利用开放世界检测器 [24] 检测关键帧上的主要物体，并使用视频目标跟踪器 [7] 在整个片段中传播掩码。深度感知选择。为了选择具有清晰 3D 操作的样本对，我们利用深度 $D^{(k)}$ 和相机位姿 $(R^{(k)}, t^{(k)})$ 将每个掩码帧 $(I^{(k)} * M^{(k)})$ 反投影到 3D 空间，然后通过逐坐标中位数估计物体代表性坐标：

$$
\mathbf {c} _ {o} ^ {(k)} = \text { Median } \left(\text { Unproj } (I ^ {(k)} * M _ {o} ^ {(k)}, D ^ {(k)}, R ^ {(k)}, t ^ {(k)})\right),\tag{17}
$$

$$
d _ {o} ^ {(i, j)} = \left\| \mathbf {c} _ {o} ^ {(i)} - \mathbf {c} _ {o} ^ {(j)} \right\| _ {2}.\tag{18}
$$

我们选取距离 $d_{o}^{(i,j)}$ 最大的帧对 $(i,j)$。对于短视频片段，我们采用首尾帧以降低开销。最后，我们应用深度阈值过滤和 VLM 验证 [41]，剔除掩码错误或 3D 位移不足的样本。每个帧对还使用扩展提示词进行标注，以描述非几何外观变化（例如颜色或背景变化），从而促进更好的图文对齐，用于后续训练。

## 4 实验

## 4.1 训练细节

我们采用 Qwen-Image-Edit $[39]$ 作为 DiT 编辑主干网络，Depth-Anything-3 $[27]$ 作为 3D 基础模型。我们使用 LoRA $[17]$（秩 r = 128）对 DiT 进行微调，主要针对自注意力层。训练在 4 张 NVIDIA RTX PRO 6000 GPU 上进行，总批次大小为 64，训练 10K 步。我们使用 AdamW $[29]$，学习率为 $1 \times 10^{-4}$，权重衰减为 0.01。深度损失权重设为 $\lambda_{d} = 0.1$ 。

## 4.2 基准与指标

数据。由于该任务尚无广泛认可的基准，我们构建了一个包含 200 个图像对和约 320 个独立物体的评估集。该评估集涵盖了多样的场景、物体类别和物体尺度。其中一半图像对包含单个被编辑物体，另一半包含多个被编辑物体。每个图像对均包含深度标注和物体级标签。 指标。我们从五个方面报告指标。1. 2D 空间准确性。\- DIoU [66]：预测框与真实框之间的距离 IoU。\- 掩码 IoU：预测掩码与真实掩码之间的 IoU。2. 深度准确性。给定预测深度 $D^{pred}$、目标深度 $D^{tgt}$ 和有效物体像素 $\Omega$：

Table 1: Quantitative comparison on ManipEval. All metrics are linearly normalized to [0, 100]. Methods are sorted by Chamfer distance in descending order. Proprietary commercial models are marked with †.

<table><tr><td>Method</td><td>DIoU↑</td><td>Mask IoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25} \uparrow$ </td><td>Chamfer↓</td><td>Centroid↓</td><td>RA-DINO↑</td><td>DeQA↑</td><td>Phys-VLM↑</td></tr><tr><td>GeoDiffuser</td><td>51.72</td><td>20.10</td><td>67.64</td><td>31.40</td><td>73.41</td><td>64.56</td><td>14.78</td><td>56.72</td><td>54.62</td></tr><tr><td>DiffusionHandles</td><td>56.22</td><td>18.88</td><td>57.36</td><td>31.73</td><td>73.00</td><td>59.65</td><td>17.08</td><td>61.83</td><td>46.90</td></tr><tr><td>Move-and-Act</td><td>46.89</td><td>10.97</td><td>68.47</td><td>29.30</td><td>64.59</td><td>63.62</td><td>13.01</td><td>60.79</td><td>60.85</td></tr><tr><td>OBJECT 3DIT</td><td>46.63</td><td>10.18</td><td>66.93</td><td>32.75</td><td>62.30</td><td>64.14</td><td>14.31</td><td>48.01</td><td>66.65</td></tr><tr><td>GoodDrag</td><td>51.07</td><td>13.29</td><td>69.60</td><td>34.19</td><td>51.27</td><td>58.39</td><td>20.85</td><td>74.08</td><td>85.08</td></tr><tr><td>PixelMan</td><td>49.48</td><td>11.49</td><td>66.46</td><td>35.10</td><td>50.18</td><td>57.13</td><td>21.17</td><td>72.79</td><td>73.60</td></tr><tr><td>Qwen-Image-Edit</td><td>53.28</td><td>13.80</td><td>64.63</td><td>40.61</td><td>46.31</td><td>52.48</td><td>26.09</td><td>75.67</td><td>90.55</td></tr><tr><td>LightningDrag</td><td>53.81</td><td>18.90</td><td>57.07</td><td>35.99</td><td>45.76</td><td>53.57</td><td>21.92</td><td>73.60</td><td>88.60</td></tr><tr><td>ChronoEdit</td><td>48.92</td><td>9.26</td><td>65.80</td><td>36.35</td><td>45.02</td><td>54.40</td><td>21.73</td><td>75.29</td><td>92.15</td></tr><tr><td>GPT-Image-1.5 $^{\dagger }$ </td><td>52.33</td><td>11.34</td><td>70.95</td><td>36.50</td><td>39.79</td><td>52.78</td><td>23.80</td><td>75.82</td><td>88.68</td></tr><tr><td>Qwen-Image-2.0-Pro $^{\dagger }$ </td><td>56.48</td><td>15.60</td><td>55.93</td><td>41.39</td><td>29.64</td><td>43.48</td><td>31.04</td><td>68.26</td><td>82.91</td></tr><tr><td>Nano Banana Pro $^{\dagger }$ </td><td>59.97</td><td>18.93</td><td>55.02</td><td>46.11</td><td>25.33</td><td>35.62</td><td>34.77</td><td>77.48</td><td>91.06</td></tr><tr><td>Ours</td><td>65.33</td><td>27.20</td><td>49.53</td><td>51.08</td><td>18.93</td><td>32.12</td><td>36.91</td><td>75.48</td><td>93.72</td></tr></table>

\- 绝对相对误差 [13]:

$$
\mathrm{AbsRel} = \frac {1}{| \Omega |} \sum_ {i \in \Omega} \frac {| D _ {i} ^ {\mathrm{pred}} - D _ {i} ^ {\mathrm{tgt}} |}{D _ {i} ^ {\mathrm{tgt}}}.\tag{19}
$$

- $\delta_{1.25}$ [13]: 满足 $\max\left(\frac{D_i^{\text{pred}}}{D_i^{\text{tgt}}}, \frac{D_i^{\text{tgt}}}{D_i^{\text{pred}}}\right) < 1.25$ 的像素比例。3. 3D 操控准确率。我们重建物体点云并将其与目标进行比较：- 倒角距离 [2]:

$$
\begin{array}{l} \mathrm{CD} (P ^ {\text {pred}}, P ^ {\text {tgt}}) = \frac {1}{| P ^ {\text {pred}} |} \sum_ {p \in P ^ {\text {pred}}} \min _ {q \in P ^ {\text {tgt}}} \| p - q \| _ {2} \\ \qquad + \frac {1}{| P ^ {\text {tgt}} |} \sum_ {q \in P ^ {\text {tgt}}} \min _ {p \in P ^ {\text {pred}}} \| q - p \| _ {2}. \end{array}\tag{20}
$$

我们根据有效场景对角线对点云进行归一化，以使得分具有可比性。
- 质心距离：

$$
\mathbf {c} ^ {\text {pred}} = \frac {1}{| P ^ {\text {pred}} |} \sum_ {p \in P ^ {\text {pred}}} p, \quad \mathbf {c} ^ {\text {tgt}} = \frac {1}{| P ^ {\text {tgt}} |} \sum_ {q \in P ^ {\text {tgt}}} q,\tag{21}
$$

$$
\operatorname{CentroidDist} \left(P ^ {\text {pred}}, P ^ {\text {tgt}}\right) = \left\| \mathbf {c} ^ {\text {pred}} - \mathbf {c} ^ {\text {tgt}} \right\| _ {2}.\tag{22}
$$

4. 图像质量与一致性。 \- 重定位感知 DINO 相似度：受重定位向量误差惩罚的 DINO 相似度 [48]。设 $v^{pred}$ 分解为与 $v^{tgt}$ 平行和正交的分量：

$$
e _ {\parallel} = \frac {\| \mathbf {v} _ {\parallel} - \mathbf {v} ^ {\mathrm{tgt}} \| _ {2}}{\| \mathbf {v} ^ {\mathrm{tgt}} \| _ {2} + \varepsilon}, \qquad e _ {\perp} = \frac {\| \mathbf {v} _ {\perp} \| _ {2}}{\| \mathbf {v} ^ {\mathrm{tgt}} \| _ {2} + \varepsilon},\tag{23}
$$

$$
S _ {\text { RA - DINO }} = S _ {\text { DINO }} \cdot \exp \left(- \alpha e _ {\parallel} - \beta e _ {\perp}\right).\tag{24}
$$

我们设定 $\alpha = 1$ 且 $\beta = 0.8$。
\- DeQA Score [61]：通用感知质量指标。
5. VLM 物理合理性。
\- Phys-VLM：基于 VLM 的物理真实感与全局场景一致性评估（例如光照/阴影、深度顺序、接触/遮挡）。

## 4.3 基线

我们与五组基线方法进行了比较：(1) 基于拖拽的：GoodDrag [64]、LightningDrag [46]；(2) 显式操控：Move-and-Act [23]、PixelMan [22]；(3) 3D 感知编辑：OBJECT 3DIT [31]、GeoDiffuser [44]、DiffusionHandles [36]；(4) 视频先验：ChronoEdit [58]；(5) 商业模型：Nano Banana Pro [10]、GPT-Image-1.5 [34]、Qwen-Image-2.0-Pro [40]。对于商业系统，我们使用了公开可用的最强推理版本。除支持显式 3D 操控的方法外，我们调整了其他方法的输入以进行更公平的比较。设置细节见附录。

## 4.4 对比

表 1 展示了 ManipEval 上的定量结果。一个一致的规律是，现有的具有显式 2D/3D 控制的方法在最终操作精度上仍落后于强大的商业模型，且在深度和 3D 几何方面的差距明显大于 2D 重叠方面的差距。我们的方法显著缩小了这一差距，并在各类操作相关指标上实现了最佳整体性能；同时在所有基线（包括闭源商业系统）中取得了最高的 RA-DINO 分数和最强的 Phys-VLM 表现——这表明移动后具有更好的物理合理性和场景级一致性，超越了仅靠原始布局或深度分数所能捕捉的范围。与商业基线的比较。针对强大的商业基线 Nano Banana Pro，我们的方法将 DIoU 提升了 5.36 个点（65.33 对 59.97），将 Chamfer 距离降低了 6.40 个点（18.93 对 25.33），并将 RA-DINO 提升了 2.14 个点（36.91 对 34.77）。针对其他商业系统也观察到了类似的趋势，尤其是在对几何敏感的指标上。

Source  
Target  
3D View  
ChronoEdit Qwen-Image-2.0-Pro GPT-Image-1.5 Nano Banana Pro  
Ours  
![](images/13.jpg)

Figure 5: Qualitative comparison on ManipEval. The top two rows highlight manipulation accuracy and geometric consistency; the middle two rows focus on preserving object identity and fine details; the last two rows show multi-object manipulation. In the first four rows, source and target positions are annotated with orange boxes. Objects that are misplaced or still left at the source are marked with red boxes, and correctly manipulated objects are indicated by green boxes.  
![](images/14.jpg)  

Figure 6: Continuous object manipulation along a trajectory. Given the initial image and a trajectory, PhyEdit performs continuous editing (solid borders). Intermediate frames are further interpolated by a video model (dashed borders). Notably, this robotic arm is out of our training distribution, demonstrating our strong generalization.

多物体操控。如附录详述，从单物体到多物体场景，我们在 Chamfer 距离上领先 Nano Banana Pro 的优势从 5.19 增长到 6.58，在 $\delta_{1.25}$ 上从 1.91 增长到 8.02。这证明了我们在多物体场景中保持精确 3D 几何结构的卓越能力。图像质量讨论。DeQA 分数与我们的基座模型 Qwen-Image-Edit 接近（75.48 对比 75.67），表明可控操控和几何一致性的提升是在没有明显图像质量损失的情况下实现的。定性结果见图 5。前两行专注于操控准确性和一致性。中间两行专注于保持物体身份和精细细节。最后两行专注于多物体编辑。操控准确性和一致性。在前两行中，我们的方法将玩具火车和刮刀放置在正确的 2D 和深度位置。大多数基线方法要么未能移动物体，要么在源位置留下副本，要么将物体放置在错误的深度。我们的方法还能更有效地处理遮挡：火车保持被玩具建筑部分遮挡的状态，刮刀被正确插入水罐中。物体身份和精细细节。在第三行中，目标金属碗很小。几个基线方法没有操控正确的物体，或者改变了其颜色或纹理。在第四行中，目标马克杯也很小且部分被遮挡，基线方法难以保持猫咪图案。多物体编辑。在最后两行中，基线方法常常未能编辑所有请求的物体。即使是最强的商业基线模型 Nano Banana Pro 也只处理了部分目标，而我们的方法一致地编辑了所有物体。连续物体操控。除了单步编辑外，PhyEdit 能够在连续状态转换下保持几何一致性。如图 6 所示，给定初始状态和空间轨迹（及可选指令），我们的模型在指定目标点顺序渲染物理准确的关键帧。这些稀疏帧随后可由插值模型 $[52]$ 处理，以合成连续且物理一致的物体操控视频。

![](images/15.jpg)  

Figure 7: Architectures of different depth supervision methods. The core difference is highlighted by a red dashed box.

Table 2: Quantitative comparison of different depth supervision methods.

<table><tr><td>Method</td><td>DIoU↑</td><td>AbsRel↓</td><td>Chamfer↓</td><td>RA-DINO↑</td></tr><tr><td>w/o Supervision</td><td>62.37</td><td>50.92</td><td>24.52</td><td>33.53</td></tr><tr><td>Latent-to-Latent</td><td>60.48</td><td>49.78</td><td>28.61</td><td>32.29</td></tr><tr><td>Latent-to-Depth</td><td>64.19</td><td>49.73</td><td>20.87</td><td>35.93</td></tr><tr><td>Ours (pixel-level)</td><td>65.33</td><td>49.53</td><td>18.93</td><td>36.91</td></tr></table>

## 4.5 消融实验

深度监督方法。我们比较了三种深度监督变体，如图 7 所示。(a) 潜变量至潜变量监督：我们训练了一个包含 8 个 DiT 层的潜变量至潜变量模块（参数量与 DA3 [27] 相近），用于从图像潜变量预测深度图的潜变量。(b) 潜变量至深度监督：我们在 (a) 中的潜变量至潜变量模块顶部添加了一个 DPT 头 [42]。它提取多个 DiT 层的隐藏特征并预测深度图，无需将编辑后的图像解码为像素。(c) 像素级监督：我们解码去噪后的潜变量，并对解码后图像的深度图进行监督（与 3D 先验进行像素级对齐）。定量结果见表 2。所有深度监督变体相较于无监督模型均提升了 AbsRel。提升幅度约为 1 个点。然而，在 2D 和 3D 指标上的差异更为显著。我们观察到：1. 潜变量至潜变量变体表现最弱。相较于无监督模型，其 DIoU 下降了 1.89 个点，Chamfer 和 RA-DINO 指标也更差。这表明纯潜变量层面的深度信号精度不足以支持精确编辑。2. 潜变量至深度变体表现更强，所有指标均优于无监督，但仍低于我们的像素级方法（例如，DIoU 64.19 对比 65.33，Chamfer 20.87 对比 18.93）。总体而言，像素级策略在 2D、深度和 3D 指标之间取得了最佳平衡。

![](images/16.jpg)

![](images/17.jpg)  

Figure 8: Qualitative comparison of methods with and without depth supervision.

Table 3: Quantitative comparison of the effects of reference image and reference-aware training.

<table><tr><td>Reference</td><td>Training</td><td>DIoU↑</td><td>AbsRel↓</td><td>Chamfer↓</td><td>RA-DINO↑</td></tr><tr><td>X</td><td>X</td><td>45.58</td><td>68.22</td><td>55.38</td><td>18.85</td></tr><tr><td>X</td><td>√</td><td>46.16</td><td>67.99</td><td>52.93</td><td>18.87</td></tr><tr><td>√</td><td>X</td><td>53.28</td><td>64.63</td><td>46.31</td><td>26.09</td></tr><tr><td>√</td><td>√</td><td>65.33</td><td>49.53</td><td>18.93</td><td>36.91</td></tr></table>

定性结果如图 8 所示。在第二行中，我们在相同的随机种子下比较了无深度监督和像素级深度监督。目标物体非常小（小于一个图块）。如果没有深度监督，模型只在目标位置附近留下模糊的痕迹。有了像素级深度监督，物体被正确生成。这个例子表明，像素级深度线索帮助模型更可靠地定位和合成小物体。参考图像消融实验。如 3.2 节所述，我们将经过 3D 变换的参考图像作为视觉预览输入到 DiT 主干网络中。如表 3 所示，我们对参考图像和参考感知训练进行了消融实验。我们观察到参考图像至关重要。无论是否经过训练，使用参考图像的效果始终优于不使用参考图像。当存在参考图像时，训练带来的收益也大得多。如果没有参考图像，训练仅将 Chamfer 距离从 55.38 降低到 52.93（-2.45）。有了参考图像，训练将 Chamfer 距离从 46.31 降低到 18.93（-27.38）。这一消融实验反映了当前开源框架中仅使用文本控制进行精确 3D 操纵所面临的挑战。虽然升级文本编码器可以改善空间指令理解——正如 Qwen-Image-2.0-Pro [40] 和 Qwen-Image-Edit [39] 之间的性能差距所证明的那样——但仅凭语言准确恢复细粒度的 3D 意图仍然困难。在我们的设置中，提供参考图像提供了文本无法可靠传达的显式空间上下文，从而产生了更优越的结果。这种文本到空间的瓶颈是开源模型仍然落后于领先闭源系统的地方。缩小这一差距对于在复杂场景操纵中实现更好的物理合理性至关重要。

## 5 结论

本文提出了一个基于 DiT 的图像编辑框架 PhyEdit，用于 3D 感知物体操控。该框架结合了上下文 3D 感知视觉引导与联合 2D-3D 监督，以提升物理一致性和空间准确性。为支持该方法并评估性能，我们发布了一个包含详细物体级标注的真实世界数据集 RealManip-40K，并构建了基准 ManipEval，以从多个维度评估物体操控的物理准确性。实验表明，PhyEdit 在操控相关指标上优于现有方法，包括强大的商业基线模型，且消融实验验证了每个关键组件的作用。我们认为，实现基于物理规律的图像编辑是迈向构建交互式世界模型这一更广泛目标的一步。

## 致谢

本工作得到中国教育部基础与交叉学科突破计划资助（JYB2025XDXM103）。

## References

[1] Adel Ahmadyan, Liangkai Zhang, Jianing Wei, Artsiom Ablavatski, and Matthias Grundmann. 2020. Objectron: A Large Scale Dataset of Object-Centric Videos in the Wild with Pose Annotations. arXiv:2012.09988 [cs.CV] https://arxiv.org/abs/2012.09988

[2] Harry G. Barrow, Jay M. Tenenbaum, Robert C. Bolles, and Helen C. Wolf. 1977. Parametric Correspondence and Chamfer Matching: Two New Techniques for Image Matching. In International Joint Conference on Artificial Intelligence.

[3] Kevin Black, Mitsuhiko Nakamoto, Pranav Atreya, Homer Rich Walke, Chelsea Finn, Aviral Kumar, and Sergey Levine. 2023. Zero-Shot Robotic Manipulation with Pretrained Image-Editing Diffusion Models. ArXiv abs/2310.10639 (2023).

[4] Jake Bruce, Michael D Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, et al. 2024. Genie: Generative interactive environments. In Forty-first International Conference on Machine Learning.

[5] ByteDance Seed Team. 2026. Deeper Thinking, More Accurate Generation | Introducing Seedream 5.0 Lite. https://seed.bytedance.com/en/blog/deeper-thinking-more-accurate-generation-introducing-seedream-5-0-lite

[6] Mingdeng Cao, Xuaner Zhang, Yinqiang Zheng, and Zhihao Xia. 2024. Instruction-based Image Manipulation by Watching How Things Move. arXiv:2412.12087 [cs.CV] https://arxiv.org/abs/2412.12087

[7] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, Jie Lei, Tengyu Ma, Baishan Guo, Arpit Kalla, Markus Marks, Joseph Greer, Meng Wang, Peize Sun, Roman Rädle, Triantafyllos Afouras, Effrosyni Mavroudi, Katherine Xu, Tsung-Han Wu, Yu Zhou, Liliane Momeni, Rishi Hazra, Shuangrui Ding, Sagar Vaze, Francois Porcher, Feng Li, Siyuan Li, Aishwarya Kamath, Ho Kei Cheng, Piotr Dollár, Nikhila Ravi, Kate Saenko, Pengchuan Zhang, and Christoph Feichtenhofer. 2025. SAM 3: Segment Anything with Concepts. arXiv:2511.16719 [cs.CV] https://arxiv.org/abs/2511.16719

[8] Di Chang, Mingdeng Cao, Yichun Shi, Bo Liu, Shengqu Cai, Shijie Zhou, Weilin Huang, Gordon Wetzstein, Mohammad Soleymani, and Peng Wang. 2025. ByteMorph: Benchmarking Instruction-Guided Image Editing with Non-Rigid Motions. arXiv preprint arXiv:2506.03107 (2025).

[9] Yiwen Chen, Zilong Chen, Chi Zhang, Feng Wang, Xiaofeng Yang, Yikai Wang, Zhongang Cai, Lei Yang, Huaping Liu, and Guosheng Lin. 2023. GaussianEditor: Swift and Controllable 3D Editing with Gaussian Splatting. arXiv:2311.14521 [cs.CV]

[10] Google DeepMind. 2025. Gemini 3 Pro Image – Nano Banana Pro Model Card. https://deepmind.google/models/gemini-image/pro. Accessed: March 2026.

[11] Matt Deitke, Ruoshi Liu, Matthew Wallingford, Huong Ngo, Oscar Michel, Aditya Kusupati, Alan Fan, Christian Laforte, Vikram Voleti, Samir Yitzhak Gadre, Eli Vanderbilt, Aniruddha Kembhavi, Carl Vondrick, Georgia Gkioxari, Kiana Ehsani, Ludwig Schmidt, and Ali Farhadi. 2023. Objaverse-XL: A Universe of 10M+ 3D Objects. arXiv preprint arXiv:2307.05663 (2023).

[12] Zheng-Peng Duan, Jiawei Zhang, Siyu Liu, Zheng Lin, Chun-Le Guo, Dongqing Zou, Jimmy Ren, and Chongyi Li. 2025. A Diffusion-Based Framework for Occluded Object Movement. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 39. 2816–2824. doi:10.1609/aaaai.v39i3.32287

[13] David Eigen, Christian Puhrsch, and Rob Fergus. 2014. Depth Map Prediction from a Single Image using a Multi-Scale Deep Network. In Neural Information Processing Systems.

[14] Martin Ester, Hans-Peter Kriegel, Jörg Sander, and Xiaowei Xu. 1996. A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. In Proceedings of the 2nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD'96). 373–382.

[15] Heng Fan, Hexin Bai, Liting Lin, Fan Yang, Peng Chu, Ge Deng, Sijia Yu, Harshit, Mingzhen Huang, Juehuan Liu, Yong Xu, Chunyuan Liao, Lin Yuan, and Haibin Ling. 2020. LaSOT: A High-quality Large-scale Single Object Tracking Benchmark. arXiv:2009.03465 [cs.CV] https://arxiv.org/abs/2009.03465

[16] Gunnar Farnebäck. 2003. Two-Frame Motion Estimation Based on Polynomial Expansion. In Image Analysis, Josef Bigun and Tomas Gustavsson (Eds.). Springer Berlin Heidelberg, Berlin, Heidelberg, 363–370.

[17] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations. https://openreview.net/forum?id=nZeVKeeFYf9

[18] Jiyuan Hu, Zechuan Zhang, Zongxin Yang, and Yi Yang. 2026. TRACE: High-Fidelity 3D Scene Editing via Tangible Reconstruction and Geometry-Aligned Contextual Video Masking. arXiv:2604.01207 [cs.CV] https://arxiv.org/abs/2604.01207

[19] Jiehui Huang, Yuechen Zhang, Xu He, Yuan Gao, Zhi Cen, Bin Xia, Yan Zhou, Xin Tao, Pengfei Wan, and Jiaya Jia. 2026. Unityvideo: Unified multi-modal multitask learning for enhancing world-aware video generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4471–4481.

[20] Lianghua Huang, Xin Zhao, and Kaiqi Huang. 2021. GOT-10k: A Large High-Diversity Benchmark for Generic Object Tracking in the Wild. IEEE Transactions on Pattern Analysis and Machine Intelligence 43, 5 (2021), 1562–1577. doi:10.1109/TPAMI.2019.2957464

[21] Siqiao Huang, Jialong Wu, Qixing Zhou, Shangchen Miao, and Mingsheng Long. 2025. Vid2World: Crafting Video Diffusion Models to Interactive World Models. arXiv preprint arXiv:2505.14357 (2025).

[22] Liyao Jiang, Negar Hassanpour, Mohammad Salameh, Mohammadreza Samadi, Jiao He, Fengyu Sun, and Di Niu. 2025. PixelMan: Consistent Object Editing with Diffusion Models via Pixel Manipulation and Generation. In Proceedings of the AAAI Conference on Artificial Intelligence.

[23] Pengfei Jiang, Mingbao Lin, and Fei Chao. 2024. Move and Act: Enhanced Object Manipulation and Background Integrity for Image Editing. arXiv:2407.17847 [cs.CV] https://arxiv.org/abs/2407.17847

[24] Glenn Jocher and Jing Qiu. 2026. Ultralytics YOLO26. https://github.com/ultralytics/ultralytics

[25] Bingyi Kang, Yang Yue, Rui Lu, Zhijie Lin, Yang Zhao, Kaixin Wang, Gao Huang, and Jiashi Feng. 2025. How Far Is Video Generation from World Model: A Physical Law Perspective. In International Conference on Machine Learning. PMLR, 28991–29017.

[26] Black Forest Labs. 2025. FLUX.2: Frontier Visual Intelligence. https://bfl.ai/blog/flux-2.

[27] Haotong Lin, Sili Chen, Jun Hao Liew, Donny Y. Chen, Zhenyu Li, Guang Shi, Jiashi Feng, and Bingyi Kang. 2025. Depth Anything 3: Recovering the visual space from any views. arXiv preprint arXiv:2511.10647 (2025).

[28] Pengyang Ling, Lin Chen, Pan Zhang, Huaian Chen, Yi Jin, and Jinjin Zheng. 2024. Freedrag: Feature dragging for reliable point-based image editing. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 6860–6870.

[29] Ilya Loshchilov and Frank Hutter. 2019. Decoupled Weight Decay Regularization. In International Conference on Learning Representations. https://openreview.net/forum?id=Bkg6RiCqY7

[30] David G. Lowe. 2004. Distinctive Image Features from Scale-Invariant Keypoints. International Journal of Computer Vision 60, 2 (2004), 91–110. doi:10.1023/B: VISI.0000029664.99615.94

[31] Oscar Michel, Anand Bhattad, Eli VanderBilt, Ranjay Krishna, Aniruddha Kembhavi, and Tanmay Gupta. 2023. OBJECT 3DIT: Language-guided 3D-aware Image Editing. arXiv:2307.11073 [cs.CV] https://arxiv.org/abs/2307.11073

[32] Matthias Müller, Adel Bibi, Silvio Giancola, Salman Al-Subaihi, and Bernard Ghanem. 2018. TrackingNet: A Large-Scale Dataset and Benchmark for Object Tracking in the Wild. arXiv:1803.10794 [cs.CV] https://arxiv.org/abs/1803.10794

[33] Kepan Nan, Rui Xie, Penghao Zhou, Tiehan Fan, Zhenheng Yang, Zhijie Chen, Xiang Li, Jian Yang, and Ying Tai. 2024. OpenVid-1M: A Large-Scale High-Quality Dataset for Text-to-video Generation. arXiv preprint arXiv:2407.02371 (2024).

[34] OpenAI. 2025. The new ChatGPT Images is here. https://openai.com/index/new-chatgpt-images-is-here

[35] Xingang Pan, Ayush Tewari, Thomas Leimkühler, Lingjie Liu, Abhimitra Meka, and Christian Theobalt. 2023. Drag Your GAN: Interactive Point-based Manipulation on the Generative Image Manifold. In ACM SIGGRAPH 2023 Conference Proceedings.

[36] Karran Pandey, Paul Guerrero, Matheus Gadelha, Yannick Hold-Geoffroy, Karan Singh, and Niloy J. Mitra. 2024. Diffusion Handles: Enabling 3D Edits for Diffusion

Models by Lifting Activations to 3D. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7695–7704. doi:10.1109/CVPR52733.2024.00735

[37] Ye Pang. 2025. Image Generation as a Visual Planner for Robotic Manipulation. arXiv:2512.00532 [cs.CV] https://arxiv.org/abs/2512.00532

[38] William Peebles and Saining Xie. 2022. Scalable Diffusion Models with Transformers. arXiv preprint arXiv:2212.09748 (2022).

[39] Qwen Team. 2025. Qwen-Image-Edit-2511: Improve Consistency. https://qwen.ai/blog?id=qwen-image-edit-2511

[40] Qwen Team. 2026. Qwen-Image-2.0: Professional infographics, exquisite photorealism. https://qwen.ai/blog?id=qwen-image-2.0

[41] Qwen Team. 2026. Qwen3.5: Towards Native Multimodal Agents. https://qwen.ai/blog?id=qwen3.5

[42] René Ranftl, Alexey Bochkovskiy, and Vladlen Koltun. 2021. Vision Transformers for Dense Prediction. ArXiv preprint (2021).

[43] Noam Rotstein, G. Yona, Daniel Silver, Roy Velich, David Bensaid, and Ron Kimmel. 2025. Pathways on the Image Manifold: Image Editing via Video Generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7857–7866. doi:10.1109/CVPR52734.2025.00736

[44] Rahul Sajnani, Jeroen Vanbaar, Jie Min, Kapil Katyal, and Srinath Sridhar. 2025. GeoDiffuser: Geometry-Based Image Editing with Diffusion Models. In IEEE/CVF Winter Conference on Applications of Computer Vision (WACV).

[45] Xiaolong Shen, Zongxin Yang, Xiaohan Wang, Jianxin Ma, Chang Zhou, and Yi Yang. 2023. Global-to-local modeling for video-based 3d human pose and shape estimation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 8887–8896.

[46] Yujun Shi, Jun Hao Liew, Hanshu Yan, Vincent YF Tan, and Jiashi Feng. 2024. LightningDrag: Lightning Fast and Accurate Drag-based Image Editing Emerging from Videos. arXiv preprint arXiv:2405.13722 (2024).

[47] Yujun Shi, Chuhui Xue, Jiachun Pan, Wenqing Zhang, Vincent YF Tan, and Song Bai. 2023. DragDiffusion: Harnessing Diffusion Models for Interactive Point-based Image Editing. arXiv preprint arXiv:2306.14435 (2023).

[48] Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, Francisco Massa, Daniel Haziza, Luca Wehrstedt, Jianyuan Wang, Timothée Darcet, Théo Moutakanni, Leonel Sentana, Claire Roberts, Andrea Vedaldi, Jamie Tolan, John Brandt, Camille Couprie, Julien Mairal, Hervé Jégou, Patrick Labatut, and Piotr Bojanowski. 2025. DINOv3. arXiv:2508.10104 [cs.CV] https://arxiv.org/abs/2508.10104

[49] Zhentao Tan, Ben Xue, Jian Jia, Junhao Wang, Wencai Ye, Shaoyun Shi, Mingjie Sun, Wenjin Wu, Quan Chen, and Peng Jiang. 2025. Sweettok: Semantic-aware spatial-temporal tokenizer for compact video discretization. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 23541–23550.

[50] Zhiyu Tan, Xiaomeng Yang, Luozheng Qin, and Hao Li. 2024. VIDGEN-1M: A LARGE-SCALE DATASET FOR TEXT-TO-VIDEO GENERATION. arXiv preprint arXiv:2408.02629 (2024).

[51] SAM 3D Team, Xingyu Chen, Fu-Jen Chu, Pierre Gleize, Kevin J Liang, Alexander Sax, Hao Tang, Weiyao Wang, Michelle Guo, Thibaut Hardin, Xiang Li, Aohan Lin, Jiawei Liu, Ziqi Ma, Anushka Sagar, Bowen Song, Xiaodong Wang, Jianing Yang, Bowen Zhang, Piotr Dollár, Georgia Gkioxari, Matt Feiszli, and Jitendra Malik. 2025. SAM 3D: 3Dfy Anything in Images. (2025). arXiv:2511.16624 [cs.CV] https://arxiv.org/abs/2511.16624

[52] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. 2025. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314 (2025).

[53] Yixin Wan, Lei Ke, Wenhao Yu, Kai-Wei Chang, and Dong Yu. 2025. MotionEdit: Benchmarking and Learning Motion-Centric Image Editing. arXiv preprint arXiv:2512.10284 (2025).

[54] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. 2025. VGGT: Visual Geometry Grounded Transformer. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition.

[55] Yifan Wang, Jianjun Zhou, Haoyi Zhu, Wenzheng Chang, Yang Zhou, Zizun Li, Junyi Chen, Jiangmiao Pang, Chunhua Shen, and Tong He. 2025. $\pi^3$ : Permutation-Equivariant Visual Geometry Learning. arXiv preprint arXiv:2507.13347 (2025).

[56] Zihan Wang, Songlin Li, Lingyan Hao, Xinyu Hu, and Bowen Song. 2024. What You See Is What Matters: A Novel Visual and Physics-Based Metric for Evaluating Video Generation Quality. arXiv:2411.13609 [cs.CV] https://arxiv.org/abs/2411.13609

[57] Haoning Wu, Chaofeng Chen, Jingwen Hou, Liang Liao, Annan Wang, Wenxiu Sun, Qiong Yan, and Weisi Lin. 2022. FAST-VQA: Efficient End-to-End Video Quality Assessment with Fragment Sampling. In Computer Vision – ECCV 2022. Springer Nature Switzerland, 538–554. doi:10.1007/978-3-031-20068-7\_31

[58] Jay Zhangjie Wu, Xuanchi Ren, Tianchang Shen, Tianshi Cao, Kai He, Yifan Lu, Ruiyuan Gao, Enze Xie, Shiyi Lan, Jose M. Alvarez, Jun Gao, Sanja Fidler, Zian Wang, and Huan Ling. 2025. ChronoEdit: Towards Temporal Reasoning for Image Editing and World Simulation. arXiv preprint arXiv:2510.04290 (2025).

[59] Ziyi Wu, Yulia Rubanova, Rishabh Kabra, Drew A. Hudson, Igor Gilitschenski, Yusuf Aytar, Sjoerd van Steenkiste, Kelsey Allen, and Thomas Kipf. 2024. Neural Assets: 3D-Aware Multi-Object Scene Synthesis with Image Diffusion Models. In Advances in Neural Information Processing Systems.

[60] Ruihang Xu, Dewei Zhou, Fan Ma, and Yi Yang. 2026. ContextGen: Contextual Layout Anchoring for Identity-Consistent Multi-Instance Generation. In International Conference on Learning Representations. 95978–96007. https://proceedings.iclr.cc/paper\_files/paper/2026/file/9b01b79449b54c24ead5725e14affa79-Paper-Conference.pdf

[61] Zhiyuan You, Xin Cai, Jinjin Gu, Tianfan Xue, and Chao Dong. 2025. Teaching Large Language Models to Regress Accurate Image Quality Scores using Score Distribution. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 14483–14494.

[62] Xin Yu, Tianyu Wang, Soo Ye Kim, Paul Guerrero, Xi Chen, Qing Liu, Zhe Lin, and Xiaojuan Qi. 2025. ObjectMover: Generative Object Movement with Video Prior. arXiv:2503.08037 [cs.GR] https://arxiv.org/abs/2503.08037

[63] Qihang Zhang, Yinghao Xu, Chaoyang Wang, Hsin-Ying Lee, Gordon Wetzstein, Bolei Zhou, and Ceyuan Yang. 2025. 3 Dit Scene: Editing Any Scene via Language-guided Disentangled Gaussian Splatting. In The Thirteenth International Conference on Learning Representations. https://openreview.net/forum?id=iKDbLpVgQc

[64] Zewei Zhang, Huan Liu, Jun Chen, and Xiangyu Xu. 2025. GoodDrag: Towards Good Practices for Drag Editing with Diffusion Models. In The Thirteenth International Conference on Learning Representations.

[65] Ruisi Zhao, Zechuan Zhang, Zongxin Yang, and Yi Yang. 2025. 3D Object Manipulation in a Single Image using Generative Models. arXiv:2501.12935 [cs.CV] https://arxiv.org/abs/2501.12935

[66] Zhaohui Zheng, Ping Wang, Wei Liu, Jinze Li, Rongguang Ye, and Dongwei Ren. 2020. Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. Proceedings of the AAAI Conference on Artificial Intelligence 34, 07 (Apr. 2020), 12993–13000. doi:10.1609/aaai.v34i07.6999

[67] Dewei Zhou, Xinyu Huang, Xun Wang, Ji Xie, Yabo Zhang, Liang Li, Kunchang Li, Zongxin Yang, and Yi Yang. 2026. MetaPoint: Unlocking Precise Spatial Control in Agentic Visual Generation. arXiv preprint arXiv:2606.05031 (2026).

[68] Dewei Zhou, Mingwei Li, Zongxin Yang, and Yi Yang. 2025. Dreamrenderer: Taming multi-instance attribute control in large-scale text-to-image models. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 16712-16722.

[69] Dewei Zhou, You Li, Fan Ma, Zongxin Yang, and Yi Yang. 2024. Mige++: Advanced multi-instance generation controller for image synthesis. IEEE Transactions on Pattern Analysis and Machine Intelligence 47, 3 (2024), 1714–1728.

[70] Dewei Zhou, You Li, Fan Ma, Xiaoting Zhang, and Yi Yang. 2024. Mige: Multi-instance generation controller for text-to-image synthesis. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 6818–6828.

[71] Dewei Zhou, You Li, Zongxin Yang, and Yi Yang. 2026. Refineanything: Multimodal region-specific refinement for perfect local details. arXiv preprint arXiv:2604.06870 (2026).

[72] Chaoran Zhu, Hengyi Wang, Yik Lung Pang, and Changjae Oh. 2025. LaVA-Man: Learning Visual Action Representations for Robot Manipulation. arXiv:2508.19391 [cs.RO] https://arxiv.org/abs/2508.19391

## A Experimental Details

## A.1 Training Details

This section adds training details that were omitted from the main paper for space.

Base model and fine-tuning. We take Qwen-Image-Edit-2511 [39] as the backbone; it is a standard choice for image-editing fine-tuning. We add LoRA [17] with rank 128 mainly to the self-attention blocks of the DiT, and use a smaller rank on the remaining layers (e.g., MLPs).

Prompt template. The prompt follows this template:
"Assume the image is in a 3D space where the origin is at the top-left-near corner of the image. The X-axis ranges from left (0) to right (1), the Y-axis ranges from top (0) to bottom (1), and the Z-axis (depth) ranges from near (0) to far (1). Move the <OBJECT\_NAME> at <SOURCE\_POSITION> to <TARGET\_POSITION>, and <OBJECT\_EDIT\_INSTRUCTIONS>. <ADDITIONAL\_INSTRUCTIONS>."

Our pairs come from real videos, so edits are not limited to the object positions. We use an LLM [41] to compare the source and target images and generate the <OBJECT\_EDIT\_INSTRUCTIONS> and <ADDITIONAL\_INSTRUCTIONS> for changes beyond pure relocation.

Depth estimation.

Depth maps are produced with Depth-Anything-3 [27]. Single-view depth estimation is not reliable enough for our setting, so at training time we always feed the model an image pair from the same edit. The edited image is paired with the source to obtain $D_{edit}$ ; the target is paired with the source to obtain the target depth $D_{tgt}$ . In symbols,

$$
\mathbf {D} _ {\mathrm{src}}, \mathbf {D} _ {\mathrm{edit}} = \mathrm{DA3} ([ \mathbf {I} _ {\mathrm{src}}, \mathbf {I} _ {\mathrm{edit}} ]),\tag{25}
$$

$$
\mathbf {D} _ {\mathrm{src}}, \mathbf {D} _ {\mathrm{tgt}} = \mathrm{DA3} \big (\left[ \mathbf {I} _ {\mathrm{src}}, \mathbf {I} _ {\mathrm{tgt}} \right] \big),\tag{26}
$$

where $D_{edit}$ , $D_{src}$ , and $D_{tgt}$ are depth estimates for the edited, source, and target frames, and $I_{src}$ , $I_{edit}$ , $I_{tgt}$ are the corresponding RGB inputs. Depth supervision uses $D_{edit}$ against $D_{tgt}$ .

Depth is predicted at roughly the source resolution. We use the same paired-input procedure at evaluation time.

## A.2 Experimental Settings for Baselines

We group baselines by how spatial control is given:

(1) Explicit 2D manipulation. These methods expect explicit 2D cues. We supply masks, coordinates, and bounding boxes as required. This set includes GoodDrag [64], LightningDrag [46], OBJECT 3DIT [31], Move-and-Act [23], and PixelMan [22].

(2) Explicit 3D manipulation. These methods take 3D-style controls (e.g., 3D coordinates or camera pose). We provide the 3D inputs each implementation needs. This set includes GeoDiffuser [44] and DiffusionHandles [36].

(3) Implicit editing. These systems do not accept explicit spatial handles. We spell out 3D spatial information in text using the template in Sec. A.1, and we add source images marked with the object boxes and overlays for the target regions to guide the model to understand the editing context and perform the editing. This set includes ChronoEdit [58], GPT-Image-1.5 [34], Qwen-Image-2.0-Pro [40], and Nano Banana Pro [10].

Most explicit-control baselines do not accept an extra free-text prompt beyond spatial inputs. So we omit any additional instructions for all baselines. For a baseline that only supports manipulating one object at a time, we run it iteratively until all objects are handled. Overall, we tailor inputs for each baseline and tune its interface so it receives as complete spatial information as its API allows.

## A.3 Details on Metrics

Localizing manipulated objects. Locating the moved object in generated images is challenging. Feature-based matching $[47]$ is too coarse for grounding, and generic detectors $[7]$ can be unreliable on edited content. Some baselines may leave a copy at the source, which can confuse the detectors and lead to suboptimal object localization. We use a two-stage procedure: Qwen-3.5-Plus $[41]$ proposes coarse boxes with multimodal reasoning, and SAM3 $[7]$ refines them to masks.

We pass the ground-truth boxes from the benchmark dataset into the prompt and ask Qwen-3.5-Plus to look for the manipulated object near the target region first, then outside it, and to return a short phrase that uniquely describes that object. SAM3 then refines the coarse box with that phrase to produce the mask.

Penalizing missing objects. If the VLM cannot find the object or the mask is empty—sometimes happens when the edit removes the object or collapses to severe artifacts—we still count the sample instead of dropping it. Accuracy-style scores are set to zero for that case. Distance-style scores (Chamfer, centroid, etc.) use a data-driven penalty derived from the global distribution of successful localization:

$$
p = \max (q _ {0. 9 9}, 1. 2 \cdot q _ {0. 9 5}),\tag{27}
$$

where $q_{\tau}$ denotes the $\tau$ -quantile of the empirical metric distribution over successfully localized manipulated objects.

Phys-VLM scoring. For each edited image, the VLM receives both the result and a copy annotated with manipulated-object boxes, and assigns a score from 1 to 5. It jointly considers lighting and material consistency, shadows and reflections, contact and edge blending, perspective and scale, depth ordering and occlusion, and global scene coherence. A score of 1 indicates severe artifacts or physical violations, 3 denotes an overall plausible result with noticeable inconsistencies, and 5 is reserved for highly realistic and physically coherent edits. We average the image-level scores for reporting.

## B Additional Analysis and Validation

## B.1 Robustness to the 3D Foundation Model

The 3D transformation module is not tied to a particular geometry backbone. We keep the editor checkpoint and the ManipEval evaluation protocol fixed, and replace only the off-the-shelf 3D model used to construct the preview. Neither the 3D backbones nor the editor are further fine-tuned for this comparison. As shown in Tab. 4, all tested variants retain a positive average geometric improvement over Nano Banana Pro, although the stronger DA3 prior gives the best overall result. This indicates that the method benefits from better geometry but does not rely exclusively on a single estimator.

ChronoEdit Qwen-Image-2.0-Pro GPT-Image-1.5 Nano Banana Pro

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

ManipEval and the training data are disjoint; no evaluation example is used for training.

We conduct a blind pairwise evaluation on a 50-case subset of ManipEval. Each case is compared against Nano Banana Pro and Qwen-Image-2.0-Pro, producing 100 anonymous A/B tasks. Ten annotators each evaluate 30 tasks, so every task receives three independent ratings and the study contains 300 task-level ratings. Method identity and left/right ordering are hidden. For each pair, annotators use a five-level choice (A clearly better, A slightly better, tie/uncertain, B slightly better, or B clearly better) on placement and scale, object identity, contact and occlusion, and overall plausibility.

The preference rate in Tab. 5 is computed as $(N_{\mathrm{ours}} + 0.5N_{\mathrm{tie}})/N_{\mathrm{all}}$ . The “Overall” column is a separate overall-plausibility judgment, not an average of the other criteria. PhyEdit is preferred across all four criteria against both baselines, including a 78.0% overall preference against Nano Banana Pro.

![](images/19.jpg)  
Figure 10: Representative imperfect 3D-transformed previews and their corresponding final outputs. Red dashed boxes mark the manipulated regions. The examples cover boundary and mask errors, distortion under large depth changes, occlusion-order errors, and noisy or fragmented projected surfaces.

Table 5: Blind human preference. Entries are PhyEdit preference rates (%) over each baseline, with ties assigned half weight.

<table><tr><td>Baseline</td><td>Place/Scale</td><td>Identity</td><td>Contact</td><td>Overall</td></tr><tr><td>Nano Banana Pro</td><td>81.3</td><td>69.0</td><td>74.0</td><td>78.0</td></tr><tr><td>Qwen-Image-2.0-Pro</td><td>85.3</td><td>78.7</td><td>83.0</td><td>85.3</td></tr></table>

We additionally compare the direction of task-level automatic-score differences with the direction of annotator-averaged judgments. After excluding comparisons tied under either signal, Phys-VLM agrees with contact and occlusion judgments in 33/34 comparisons (97.1%). RA-DINO agrees with the mean of placement and identity judgments in 83/95 comparisons (87.4%). The Phys-VLM denominator is small because its discrete score ties on 66 of the 100 tasks. We therefore treat these results as directional sanity checks that complement the human preferences, not as a complete validation of either automatic metric.

## B.4 General Editing During Manipulation

PhyEdit is specialized for 3D object manipulation rather than unrestricted text editing. We nevertheless test whether the added manipulation conditioning suppresses the backbone's ability to follow local appearance instructions. The test contains 300 object-specific prompts over 200 ManipEval items, with two generations per prompt. It covers color or material changes, surface patterns or marks, and local additions. The PhyEdit output must satisfy the appearance edit and 3D relocation in the same generation. For Qwen-Image-Edit, edit success is measured in an editing-only run, while its 3D metrics come from a separate manipulation-only run; this makes the comparison an ability-retention stress test rather than a claim of identical task difficulty.

As shown in Tab. 6, the overall edit-success difference is 1.3 points, while PhyEdit retains substantially better 3D accuracy in the joint setting. Qualitative examples are shown in Fig. 11. Fine-grained text, logos, and small patterns remain more difficult and are outside the main claim of this work.

## B.5 Efficiency and Adaptation Cost

We profile 200 ManipEval inputs on one GPU at $768 \times 432$ , with 28 denoising steps and batch size 1. The first five inputs are used for warm-up, and Tab. 7 reports mean compute time over the remaining 195 images; file I/O is excluded. DA3 depth and camera estimation plus preview projection require 0.152 seconds per image. The larger end-to-end difference comes primarily from processing the additional visual condition in the editor. Peak VRAM increases from 57.7 to 59.0 GB.

The base model weights remain frozen during adaptation, and the LoRA modules contain 613.5M trainable parameters, or 2.92% of the transformer. In matched micro-batch measurements, adding decoded-image depth supervision increases training time from 3.23 to 4.03 seconds per micro-batch.

## B.6 More Qualitative Results on ManipEval

Additional qualitative comparisons are shown in Fig. 9.

Manipulation accuracy and consistency. In the first two rows most baselines miss the correct placement. GPT-Image-1.5 (row 1) and Qwen-Image-2.0-Pro (row 2) sometimes move the object but mainly rescale it. The result of the manipulation looks like a 2D scale change rather than a true depth shift.

Object identity and fine details. In rows 3–6 depth placement is often wrong. In rows 4–5 Nano Banana Pro is closer, yet lighting or scale can look slightly unrealistic.

Multi-object editing. In the last two rows many baselines fail to handle part of the manipulation requests. Even Nano Banana Pro finishes only a subset of objects, whereas our method moves each target as requested consistently.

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

Multi-object scenes in ManipEval contain two to four edited objects. Compared to the single-object split, depth changes are not large for every object in a scene; however, at least one object has a clear depth shift, and the average depth change remains quite substantial.

Quantitative results for each split are in Tabs. 8 and 9. The two splits are not directly comparable, but the tables suggest the gap versus strong baselines can shift with the number of objects.

On the single-object split, our method leads on the manipulation metrics in Tab. 8; exact values are in the table. Relative to Nano Banana Pro, Chamfer distance improves by 5.19 points and Absolute Relative Error decreases by 2.50 points, with consistent gains also on DIoU, Mask IoU and Phys-VLM.

On the multi-object split (Tab. 9), the ordering changes, and the same comparison against Nano Banana Pro shows slightly larger differences: Chamfer from 5.19 to 6.58, and $\delta_{1.25}$ from 1.91 to 8.02. This is consistent with the fact that multi-object scene edits require more precise depth and placement consistency. In this setting, our method maintains better physical accuracy and a clearer advantage.

Leading closed-source models, especially Nano Banana Pro, can generate high-quality images. But as shown in the qualitative examples above, its results can still have unrealistic lighting or object scale after manipulation, which hurts physical realism. Phys-VLM shows a similar trend across the two splits.

Table 8: Quantitative comparison on ManipEval on single-object items, sorted by Chamfer distance in descending order.

<table><tr><td>Method</td><td>DIoU↑</td><td>Mask IoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25} \uparrow$ </td><td>Chamfer↓</td><td>Centroid↓</td><td>RA-DINO↑</td><td>DeQA↑</td><td>Phys-VLM↑</td></tr><tr><td>GeoDiffuser</td><td>51.36</td><td>18.70</td><td>85.67</td><td>24.72</td><td>93.34</td><td>73.95</td><td>15.40</td><td>60.23</td><td>66.08</td></tr><tr><td>Object 3DIT</td><td>45.34</td><td>10.03</td><td>87.47</td><td>26.78</td><td>91.11</td><td>77.96</td><td>14.64</td><td>48.70</td><td>69.70</td></tr><tr><td>Move-and-Act</td><td>50.54</td><td>12.65</td><td>83.88</td><td>26.76</td><td>73.83</td><td>68.99</td><td>15.32</td><td>64.20</td><td>66.70</td></tr><tr><td>LightningDrag</td><td>51.99</td><td>17.94</td><td>74.68</td><td>27.84</td><td>66.65</td><td>64.31</td><td>21.93</td><td>72.80</td><td>92.00</td></tr><tr><td>Qwen-Image-Edit</td><td>51.41</td><td>12.70</td><td>86.77</td><td>36.54</td><td>66.43</td><td>64.38</td><td>25.56</td><td>74.76</td><td>92.80</td></tr><tr><td>GoodDrag</td><td>51.05</td><td>13.65</td><td>88.85</td><td>31.55</td><td>65.55</td><td>67.10</td><td>22.69</td><td>74.20</td><td>91.50</td></tr><tr><td>DiffusionHandles</td><td>58.73</td><td>20.21</td><td>67.91</td><td>27.72</td><td>65.54</td><td>58.20</td><td>20.80</td><td>64.25</td><td>52.70</td></tr><tr><td>PixelMan</td><td>50.10</td><td>11.81</td><td>84.13</td><td>34.65</td><td>62.98</td><td>66.13</td><td>22.53</td><td>72.61</td><td>83.30</td></tr><tr><td>ChronoEdit</td><td>48.79</td><td>9.28</td><td>85.58</td><td>32.55</td><td>58.09</td><td>62.37</td><td>23.82</td><td>73.87</td><td>91.85</td></tr><tr><td>GPT-Image-1.5 $^{\dagger }$ </td><td>51.57</td><td>11.55</td><td>91.56</td><td>33.31</td><td>50.82</td><td>60.91</td><td>23.62</td><td>74.02</td><td>87.24</td></tr><tr><td>Qwen-Image-2.0-Pro $^{\dagger }$ </td><td>56.34</td><td>15.63</td><td>69.77</td><td>36.20</td><td>39.11</td><td>49.68</td><td>30.98</td><td>67.11</td><td>81.21</td></tr><tr><td>Nano Banana Pro $^{\dagger }$ </td><td>63.35</td><td>22.40</td><td>69.16</td><td>44.20</td><td>26.45</td><td>34.91</td><td>38.49</td><td>76.37</td><td>90.20</td></tr><tr><td>Ours</td><td>66.29</td><td>29.10</td><td>66.66</td><td>46.11</td><td>21.26</td><td>34.45</td><td>39.14</td><td>74.37</td><td>93.23</td></tr></table>

Table 9: Quantitative comparison on ManipEval on multi-object items, sorted by Chamfer distance in descending order.

<table><tr><td>Method</td><td>DIoU↑</td><td>Mask IoU↑</td><td>AbsRel↓</td><td> $\delta_{1.25} \uparrow$ </td><td>Chamfer↓</td><td>Centroid↓</td><td>RA-DINO↑</td><td>DeQA↑</td><td>Phys-VLM↑</td></tr><tr><td>DiffusionHandles</td><td>53.72</td><td>17.55</td><td>46.81</td><td>35.74</td><td>79.35</td><td>59.70</td><td>13.35</td><td>59.42</td><td>41.10</td></tr><tr><td>GeoDiffuser</td><td>52.07</td><td>21.49</td><td>49.79</td><td>38.01</td><td>61.58</td><td>55.14</td><td>14.17</td><td>53.24</td><td>43.27</td></tr><tr><td>Move-and-Act</td><td>43.25</td><td>9.29</td><td>53.05</td><td>31.85</td><td>56.91</td><td>56.97</td><td>10.69</td><td>57.39</td><td>55.00</td></tr><tr><td>Object 3DIT</td><td>47.92</td><td>10.33</td><td>46.39</td><td>38.72</td><td>40.29</td><td>51.06</td><td>13.99</td><td>47.31</td><td>63.60</td></tr><tr><td>GoodDrag</td><td>51.08</td><td>12.92</td><td>50.16</td><td>36.85</td><td>37.65</td><td>49.17</td><td>18.98</td><td>73.96</td><td>78.59</td></tr><tr><td>PixelMan</td><td>48.87</td><td>11.17</td><td>48.79</td><td>35.55</td><td>37.62</td><td>47.63</td><td>19.81</td><td>72.96</td><td>63.90</td></tr><tr><td>ChronoEdit</td><td>49.05</td><td>9.24</td><td>46.02</td><td>40.16</td><td>32.62</td><td>46.39</td><td>19.65</td><td>76.71</td><td>92.45</td></tr><tr><td>LightningDrag</td><td>55.63</td><td>19.86</td><td>39.45</td><td>44.13</td><td>29.81</td><td>43.44</td><td>21.91</td><td>74.41</td><td>85.20</td></tr><tr><td>Qwen-Image-Edit</td><td>55.14</td><td>14.91</td><td>42.49</td><td>44.68</td><td>28.97</td><td>41.02</td><td>26.62</td><td>76.58</td><td>88.30</td></tr><tr><td>GPT-Image-1.5 $^{\dagger }$ </td><td>53.09</td><td>11.14</td><td>50.55</td><td>39.65</td><td>28.87</td><td>44.72</td><td>23.97</td><td>77.61</td><td>90.10</td></tr><tr><td>Nano Banana Pro $^{\dagger }$ </td><td>56.55</td><td>15.43</td><td>40.74</td><td>48.04</td><td>23.75</td><td>36.13</td><td>31.00</td><td>78.61</td><td>91.92</td></tr><tr><td>Qwen-Image-2.0-Pro $^{\dagger }$ </td><td>56.62</td><td>15.57</td><td>42.22</td><td>46.54</td><td>21.68</td><td>37.62</td><td>31.11</td><td>69.39</td><td>84.60</td></tr><tr><td>Ours</td><td>64.38</td><td>25.30</td><td>32.40</td><td>56.06</td><td>17.17</td><td>29.80</td><td>34.68</td><td>76.58</td><td>94.21</td></tr></table>

Overall, this split-by-object-number analysis shows that our method keeps an advantage on geometry-sensitive metrics in both settings, and that this advantage is more pronounced in the multi-object case.

## C Limitations

## Insufficient prompt control.

As discussed in Sec. A.1, changes in real-video image pairs are not always fully aligned with the additional prompt and the text may not cover all visible edits. In addition, our current training does not include dedicated optimization for the additional free-form text branch. As a result, prompt control from free-text additional instructions is still not that strong, especially for fine-grained constraints about where to edit and where to preserve content.

Failure to handle extreme cases. Our method can still fail in difficult scenes. Artifacts are more likely when the request is highly complex, the scene is heavily cluttered, or the target motion is geometrically extreme (e.g., moving an object too close to the camera, where parts may fall behind the lens, or where projected geometry becomes too dense). Likewise, when an object is moved from far distance to near distance, appearance details may not be recovered reliably.

Dependence on upstream geometry. Depth, camera, and mask errors directly affect the transformed preview. The backbone comparison and qualitative audit show some tolerance to imperfect previews, but severe errors, transparent or reflective objects, and texture-poor regions remain failure cases. The explicit module models rigid relocation, projection, scale, and depth ordering rather than forces, collisions, or dynamics; depth supervision likewise does not ensure complete geometric or physical correctness.