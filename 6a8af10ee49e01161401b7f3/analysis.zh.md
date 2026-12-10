# 1. 论文基本信息

## 1.1. 标题

**论文标题：** PhyEdit: Towards Real-World Object Manipulation via Physically-Grounded Image Editing

**中文翻译：** PhyEdit：通过物理感知的图像编辑迈向真实世界物体操作

标题中包含了三个关键信息：

*   **PhyEdit** 是作者为本方法命名的专有名称，其前缀 `Phy` 源自 `Physically`，强调“物理层面”或“物理感知”。
*   **Real-World Object Manipulation** 表明任务目标不是简单的 2D 贴图式移动，而是面向真实世界场景中的物体操作。这里的“真实世界”强调物理规律，例如透视投影、近大远小、遮挡关系、尺度随深度变化等。
*   **Physically-Grounded Image Editing** 表明核心手段是让图像编辑过程“扎根于物理事实”。也就是说，模型不能仅凭文本提示去猜测物体应该如何移动，而需要显式利用三维几何信息（如深度、相机位姿）来约束编辑结果。

## 1.2. 作者

作者信息如下：

*   **Ruihang Xu**：浙江大学，杭州，中国。邮箱：`ruihangxu@zju.edu.cn`
*   **Dewei Zhou**：浙江大学，杭州，中国。邮箱：`zdw1999@zju.edu.cn`
*   **Fan Ma**：浙江大学，杭州，中国。邮箱：`mafan@zju.edu.cn`
*   **Xiaolong Shen**：浙江大学，杭州，中国。邮箱：`sxlongcs@zju.edu.cn`
*   **Yi Yang**：浙江大学，杭州，中国。邮箱：`yangyics@zju.edu.cn`

    所有作者均来自 **浙江大学**。从作者列表中可以看出，这是一个同一研究团队的合作工作。Yi Yang 教授在计算机视觉、多模态学习、生成模型等领域有长期积累；Dewei Zhou、Fan Ma、Xiaolong Shen、Ruihang Xu 等作者的研究方向也多集中在生成模型、图像编辑、多实例生成、三维视觉等方向。该团队在多实例布局控制、图像编辑和视觉生成方面有系列工作，例如 ContextGen、MiGe、DreamRenderer 等，在论文参考文献中也有所体现。

## 1.3. 发表期刊/会议

论文原文链接是 arXiv 预印本，编号为 `arXiv:2604.07230`，PDF 版本为 $v3$。论文在原文中没有明确标注已被某个学术会议或期刊接收。

从论文的 CCS Concepts 和 Keywords 来看，其主题属于：

*   **CCS Concepts:** `Computing methodologies → Image manipulation`
*   **Keywords:** `image editing`, `physically-grounded editing`, `object manipulation`

    因此可以判断，这是一篇以计算机视觉、图像编辑和生成模型为核心的论文。arXiv 版本发表于 2026 年 4 月，处于预印本状态。该论文是否后续被 CVPR、ICCV、NeurIPS、ICML 等会议接收，在本文本中无法确认。

## 1.4. 发表年份

论文的 arXiv 发布时间为 **2026 年 4 月 8 日**（UTC）。PDF 版本为 v3，说明作者在初版之后进行过多次修订。我们在分析中以该时间节点作为论文的发表年份。

## 1.5. 摘要

原文摘要如下：

> Achieving physically accurate object manipulation in image editing is essential for its potential applications in interactive world models. However, existing visual generative models often fail at precise spatial manipulation, resulting in incorrect scaling and positioning of objects. This limitation primarily stems from the lack of explicit mechanisms to incorporate 3D geometry and perspective projection. To achieve accurate manipulation, we develop PhyEdit, an image editing framework that leverages explicit geometric simulation as contextual 3D-aware visual guidance. By combining this plug-and-play 3D prior with joint 2D–3D supervision, our method effectively improves physical accuracy and manipulation consistency. To support this method and evaluate performance, we present a real-world dataset, RealManip-40K, for 3D-aware object manipulation featuring paired images and depth annotations. We also propose ManipEval, a benchmark with multi-dimensional metrics to evaluate 3D spatial control and geometric consistency. Extensive experiments show that our approach outperforms existing methods, including strong closed-source models, in both 3D geometric accuracy and manipulation consistency.

**摘要概括：**

*   **研究目的：** 实现图像编辑中物理精确的物体操作，服务于交互式世界模型。
*   **现存问题：** 现有视觉生成模型在精确空间操作方面表现不佳，经常出现错误的物体缩放和定位。其核心原因在于缺少将 3D 几何和透视投影显式结合进生成过程的机制。
*   **提出方法：** PhyEdit 框架，利用显式几何模拟作为上下文 3D 感知视觉引导，并联合 2D–3D 监督来提高物理准确性和操作一致性。
*   **数据与基准：** 提出真实世界数据集 **RealManip-40K**，包含配对图像和深度标注；提出评估基准 **ManipEval**，从多维度评估 3D 空间控制和几何一致性。
*   **主要结果：** PhyEdit 在 3D 几何精度和操作一致性上优于现有方法，包括强闭源模型。

## 1.6. 原文链接

*   **原文链接：** [https://arxiv.org/abs/2604.07230](https://arxiv.org/abs/2604.07230)
*   **PDF 链接：** [https://arxiv.org/pdf/2604.07230v3](https://arxiv.org/pdf/2604.07230v3)

    **发布状态：** 预印本（arXiv v3）。论文代码地址在原文中标注为：`https://github.com/nenhang/PhyEdit`。

---

# 2. 整体概括

## 2.1. 研究背景与动机

### 2.1.1. 论文试图解决的核心问题

论文试图解决的核心问题是：**如何在图像编辑中对物体进行物理精确的 3D 级操作**。

具体来说，用户可能希望下达这样的指令：

*   “把笔从近处移到纸的左下方，同时保持正确的近大远小关系。”
*   “让这个人微笑，同时把显卡向前推并稍微倾斜。”
*   “用特定乐高积木在指定位置拼出一支笔。”

    这些操作不仅涉及 2D 屏幕坐标上的平移，还涉及深度方向上的移动、透视投影下的尺度变化、物体之间的遮挡关系变化，以及由 3D 几何变化引起的隐式物理效应（如形变、接触、阴影变化等）。

### 2.1.2. 为什么这个问题重要

在传统的图像编辑中，用户通常只能进行 2D 层面的操作。例如：

*   拖拽式编辑让用户通过控制点移动画面中的像素；
*   区域精修让用户选择某个对象并改变其颜色、纹理或位置。

    但在真实世界的应用中，特别是在 **交互式世界模型**、**机器人视觉规划**、**具身智能** 等领域，图像编辑需要承担“状态渲染器”的角色。例如：

*   机器人需要预测：“如果我把这个物体从 A 位置移动到 B 位置，从当前相机视角看到的图像应该是什么样？”
*   世界模型需要根据动作指令生成物理一致的未来状态图像。

    如果模型只理解 2D 坐标，它很难正确推断物体在深度方向上移动时的真实尺度变化。例如，一个物体靠近相机时，它在图像中应该变大；远离相机时，则应该变小。如果缺乏 3D 几何约束，模型往往会随意缩放物体，导致物理上不合理的结果。

因此，**实现物理精确的 3D 物体操作**，是从“图像编辑工具”迈向“交互式世界模型”的关键一步。

### 2.1.3. 现有研究存在的具体挑战或空白

论文明确指出，现有方法主要存在两个方面的不足：

#### 挑战一：缺乏显式的 3D 与物理控制

近期的大型视觉生成模型尝试从大规模视觉数据中隐式学习世界动态，例如 Genie、Vid2World 等。然而，这些方法往往只是在数据层面学习统计规律，并没有显式地将 **透视投影定律**、**3D 几何约束** 等物理先验注入生成过程。

其结果是：

*   物体移动时，尺度变化可能不正确；
*   运动轨迹可能不符合真实 3D 空间关系；
*   用户只能使用“further”“closer”等模糊文本提示，或者粗糙的缩放因子，无法进行精细的几何操作。

    换句话说，模型并没有真正“理解”3D 空间，而只是在做 2D 图像上的模式匹配。

#### 挑战二：缺乏高质量的基于真实世界的 3D 编辑数据集与基准

现有图像编辑数据集，如 InstructPix2Pix 类数据、ByteMorph、MotionEdit 等，主要关注 2D 层面的运动或形状变化，缺少：

*   能清晰反映物理规律的样本，例如由深度变化引起的近大远小效应；
*   多物体交互、遮挡关系变化的样本；
*   非刚性物体的真实世界编辑样本。

    同时，3D 资产数据集如 Objaverse-XL、Objectron 等，大多由 3D 引擎合成，视觉多样性有限，通常只包含单个孤立物体，难以反映真实世界中多个物体之间的复杂空间交互。

此外，现有评估基准侧重于 2D 指标（如特征距离、图像质量），而忽略了深度精度、3D 几何一致性等关键维度。因此，领域缺乏一个能真正评估“物理精确 3D 操作”的基准。

### 2.1.4. 论文的切入点或创新思路

论文的切入点可以总结为：**将 3D 感知的图像编辑问题重新形式化为生成式状态渲染任务**。

其核心创新思路是：

1.  **不直接训练一个端到端模型去隐式学习物理规律**，而是利用一个现成的 3D 基础模型显式计算几何变换，得到一个“深度感知预览图”。
2.  将这个预览图作为视觉条件输入到 Diffusion Transformer 编辑主干中。这样，主干模型既保留了源图像的纹理和身份信息，又获得了明确的 3D 几何引导。
3.  在训练时，不仅使用常规的流匹配损失，还加入了一个 **3D 深度空间监督项**，让模型在像素级层面学习正确的深度变化。

    这种设计的一个重要优势是：**3D 先验模块是即插即用的**。研究者不需要大幅修改已有的 DiT 编辑模型结构，只需增加轻量级的条件输入和训练设计即可。这大幅降低了将 3D 先验引入现有生成式编辑模型的门槛。

## 2.2. 核心贡献/主要发现

论文明确列出了三个核心贡献：

### 贡献一：方法——PhyEdit 框架

论文开发了一种基于 DiT 的图像编辑框架 PhyEdit，专门用于物理精确的 3D 物体操作。该框架包括：

*   **3D 变换模块**：将源图像、物体掩码和 3D 位移向量转换为深度感知预览图；
*   **联合 2D–3D 监督**：在 2D 潜空间中使用流匹配损失，同时在 3D 深度空间中施加尺度不变对数损失；
*   **即插即用设计**：只增加轻量级条件输入和训练设计，可适应不同 DiT 主干。

### 贡献二：数据集与基准——RealManip-40K 与 ManipEval

论文构建了：

*   **RealManip-40K**：一个真实世界数据集，包含约 4 万组用于 3D 感知物体操作的配对图像，配备深度图、物体掩码和代表性 3D 物体坐标。
*   **ManipEval**：一个多维度评估基准，包含 200 组图像对和约 320 个物体，从 2D 空间精度、深度精度、3D 操作精度、图像质量与一致性以及物理合理性等多个维度进行评估。

### 贡献三：最先进性能表现

在 ManipEval 基准上，PhyEdit 在 3D 操作精度方面超过了所有对比基线，包括强闭源商业模型。论文特别强调：

*   相比强商业模型 **Nano Banana Pro**，PhyEdit 在 DIoU 上提升 5.36 分；
*   在 Chamfer Distance 上降低 6.40 分；
*   在 RA-DINO 上提升 2.14 分；
*   在 Phys-VLM 上取得最高的物理合理性得分。

### 关键结论

论文得出以下核心结论：

1.  **显式 3D 几何先验确实能改善编辑质量**。使用由 3D 基础模型生成的预览图作为条件，比仅依赖文本提示提供 3D 信息更可靠。
2.  **像素级深度监督比潜空间深度监督更有效**。深度监督应该施加在解码后的像素级深度图上，而不是只预测潜空间中的深度表示。
3.  **物理精确的编辑不一定以牺牲图像质量为代价**。PhyEdit 在 DeQA 感知质量分数上与基础模型接近，说明其控制力提升并未显著降低生成质量。
4.  **多物体场景中，显式 3D 先验的优势更显著**。随着场景物体数量增加，PhyEdit 在几何指标上的领先优势扩大。

    ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

在深入理解 PhyEdit 之前，需要对以下基础概念有清晰的了解。

### 3.1.1. 扩散模型与去噪扩散概率模型

扩散模型是一类生成模型，其核心思想是通过两个过程来建模数据分布：

1.  **前向过程**：逐步向真实数据中加入高斯噪声，最终将其变成纯噪声；
2.  **反向过程**：训练一个神经网络，从纯噪声开始逐步去噪，恢复出清晰的数据样本。

    在图像编辑中，扩散模型可以以文本、图像或其他条件为输入，引导去噪过程生成符合用户意图的图像。

### 3.1.2. Diffusion Transformer

传统的扩散模型通常使用 U-Net 作为去噪网络。Diffusion Transformer 则用 **Transformer 结构**替代 U-Net，特别适合处理图像与文本的联合建模。

DiT 将图像划分为若干 `patch`，每个 `patch` 被编码为一个词元。这些图像词元与文本词元、条件词元拼接在一起，输入 Transformer 进行自注意力计算，从而实现对多模态信息的联合建模。

Transformer 的核心自注意力机制可以形式化为：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

其中：

*   $Q$ 是查询矩阵，表示当前词元希望从其他词元获取什么信息；
*   $K$ 是键矩阵，表示每个词元可以提供什么信息；
*   $V$ 是值矩阵，表示每个词元实际存储的内容；
*   $d_k$ 是键向量的维度，除以 $\sqrt{d_k}$ 是为了稳定梯度。

    在 DiT 中，这种自注意力机制被用于所有词元之间的交互，使模型能够综合考虑文本、源图像、条件图像等不同模态的信息。

### 3.1.3. 流匹配

流匹配是一种训练连续归一化流的生成模型框架。与扩散模型不同，流匹配直接在数据与噪声之间定义速度场。

给定干净潜变量 $z_0$ 和噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$，线性插值路径可以定义为：

$$
\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\boldsymbol{\epsilon}
$$

其中 $t \in [0, 1]$。当 $t=0$ 时，$\mathbf{z}_t$ 是干净数据；当 $t=1$ 时，$\mathbf{z}_t$ 是纯噪声。

沿这条路径的目标速度是：

$v^\* = \epsilon - \mathbf{z}_0$

模型 $v_\theta$ 通过学习预测该速度，从而在推理时从噪声逐步演化到数据。

### 3.1.4. 深度估计与相机几何

**深度图**是一张与 RGB 图像尺寸相同的图，其中每个像素值表示该像素对应的真实世界表面到相机的距离。深度图是 3D 视觉中的基础表示之一。

**针孔相机模型**是常用的相机模型。给定图像中的一个像素坐标 `(u, v)` 和该像素对应的深度值 $d$，将其反投影到三维空间中的 3D 点 $P$ 需要知道：

*   相机内参矩阵，包括焦距 $f_x$、$f_y$ 和主点坐标 $c_x$、$c_y$；
*   相机外参，即旋转矩阵 $R$ 和平移向量 $t$。

    反投影和投影的过程可以抽象为：

$$
\mathbf{P} = \operatorname{Unproj}(I, D, R, t)
$$

$$
I = \operatorname{Proj}(\mathbf{P}, R, t)
$$

这些操作允许我们在 2D 图像像素和 3D 空间点之间建立联系。

### 3.1.5. 多视图 3D 基础模型

近年来，出现了一系列能够从多张图像中联合预测深度图、相机位姿等几何信息的 3D 基础模型，例如 VGGT、Depth-Anything-3 等。这些模型通常由 Transformer 和多个预测头构成。它们以一组图像为输入，输出：

*   每张图像对应的深度图；
*   每张图像对应的相机位姿（旋转和平移）。

    PhyEdit 利用这些模型来处理源图像和目标图像，获得编辑前后的深度和相机位姿，从而为 3D 变换模块提供必要的几何信息。

### 3.1.6. LoRA

LoRA 是一种参数高效的微调技术。在大型模型上进行全参数微调非常昂贵，LoRA 的核心思想是在预训练权重矩阵旁边引入低秩可学习的增量矩阵：

$$
W' = W + \Delta W, \quad \Delta W = BA
$$

其中 $W$ 是原始权重，$B \in \mathbb{R}^{d \times r}$，$A \in \mathbb{R}^{r \times d}$，且秩 $r$ 远小于原始维度。这样只需训练很小的参数量即可适配新任务。在 PhyEdit 中，作者使用 LoRA 对 Qwen-Image-Edit 进行微调，秩设为 128。

## 3.2. 前人工作

### 3.2.1. 2D 物体操作

在 2D 层面的物体操作中，有两类主要方法：

**第一类：基于拖拽的方法**

这类方法让用户指定若干控制点，将图像中的某些区域从源位置“拖拽”到目标位置。代表方法包括：

*   **DragGAN**：在 GAN 的潜空间中进行点级交互；
*   **DragDiffusion**：将拖拽思想引入扩散模型；
*   **GoodDrag**：对拖拽编辑的实践和训练流程进行改进；
*   **LightningDrag**：大幅提升了拖拽编辑的速度和精度。

    这类方法的优点是用户可以直接通过拖拽指定空间变化。缺点是它们实质上仍是在 2D 图像平面中移动视觉内容，缺乏对 3D 场景几何结构的内在理解。此外，许多拖拽类方法在推理时需要进行逐张图像的优化，耗时较长。

**第二类：显式操作与区域级精修**

这类方法对目标物体或区域进行平移、替换或精细化编辑。代表方法包括：

*   **Move-and-Act**：提出对目标物体进行移动并保持背景完整性；
*   **PixelMan**：通过像素级操作实现一致的物体编辑；
*   **Region-specific refinement**：对指定区域进行局部细节优化。

    这类方法通常需要提供目标物体的掩码或边界框，在处理复杂遮挡、多物体交互时容易失效，因为本质上仍停留在 2D 层面。

### 3.2.2. 3D 物体操作

随着对 2D 操作局限性的认识，研究者开始从 3D 视角处理物体操作。

**早期方法：显式重建后再编辑**

这些方法首先从图像或视频中恢复显式的 3D 几何结构，例如点云、网格、3D 高斯泼溅、神经辐射场等，然后在 3D 空间中进行编辑或重新渲染。

代表工作包括：

*   **GaussianEditor**：基于 3D 高斯泼溅进行场景编辑；
*   **TRACE**：通过重建和上下文视频掩码进行高保真 3D 场景编辑；
*   **SAM 3D**：将 SAM 扩展到 3D；
*   **3D Gaussian Splatting 相关方法**。

    这类方法的问题是：最终编辑质量高度依赖重建精度。对于非刚性物体形变、复杂遮挡和光照变化，重建往往会失败或产生伪影。同时，完整重建的计算开销也较大。

**近期方法：将 3D 信息或生成先验直接引入编辑过程**

为了避免重重建，最新的一些工作尝试更轻量地注入 3D 信息：

*   **GeoDiffuser**：在扩散模型的潜空间中进行几何感知编辑；
*   **DiffusionHandles**：将激活提升到 3D，实现 3D 编辑；
*   **Neural Assets**：利用图像扩散模型进行 3D 感知的多物体场景合成；
*   **ObjectMover**：利用视频先验生成物体运动。

    PhyEdit 也属于这一条生成式路线，但它特别强调“物理感知模拟”，即通过显式 3D 几何变换生成预览图，并施加 2D–3D 联合监督。

### 3.2.3. 数据集与基准

现有数据集和基准的状况如下：

*   **真实世界图像编辑数据集**，如 InstructPix2Pix、ByteMorph、MotionEdit 等，主要关注运动或形状变化，缺乏反映深度变化、透视尺度和多物体物理交互的样本。
*   **3D 仿真数据集**，如 Objectron、Objaverse-XL 等，虽然包含 3D 标注，但大多来自 3D 引擎或合成环境，视觉多样性不足，难以覆盖真实世界中的复杂交互。
*   **现有评估基准**大多采用 2D 特征距离和通用图像质量分数，未能评估真实物理维度上的操作精度。

    因此，PhyEdit 的作者提出了 RealManip-40K 数据集和 ManipEval 基准，以填补这一空白。

## 3.3. 技术演进

从技术发展的脉络来看，物体操作在图像编辑领域的演进可以分为几个阶段：

1.  **2D 图像层面操作**：从早期基于像素/区域的复制粘贴，到基于扩散模型的拖拽编辑，再到显式区域精修。这一阶段的核心是 2D 平面移位和局部重建，缺乏真实 3D 几何理解。

2.  **显式 3D 重建与渲染**：为了获得真实的 3D 控制，研究者从图像恢复 3D 场景，再在 3D 空间中进行编辑并渲染回 2D。这个方法理论上最精确，但重建和渲染流程复杂，且对非刚性物体、复杂光照、动态场景较为脆弱。

3.  **生成式 3D 先验注入**：为了避免完整重建的复杂性，研究者开始将 3D 信息以条件、潜空间变换、视频先验等形式注入生成模型。PhyEdit 属于这一阶段。

4.  **PhyEdit 的定位**：PhyEdit 结合了显式几何模拟和生成式编辑的优点。它并不要求完美重建整个场景，而是使用 3D 基础模型生成一个粗略的 3D 感知预览图，然后让 DiT 主干网络根据该预览图和源图像生成高质量结果。这样既利用了显式几何信息，又保留了扩散模型的生成能力。

## 3.4. 差异化分析

与现有主要方法相比，PhyEdit 的关键区别和创新点在于：

| 方法 | 控制方式 | 3D 几何处理 | 核心问题 |
| :--- | :--- | :--- | :--- |
| 拖拽类方法 | 2D 控制点 | 无 | 2D 平面移动，缺乏 3D 理解 |
| 重建后编辑 | 3D 场景编辑 | 显式重建 | 重建误差传播，非刚性物体难处理 |
| 潜空间 3D 编辑 | 3D 坐标/位姿 | 在潜空间中施加变换 | 潜空间几何语义与真实 3D 可能不一致 |
| 视频先验方法 | 视频生成引导 | 隐式时序先验 | 缺少精确的 3D 几何约束 |
| **PhyEdit** | **3D 预览图 + 文本** | **显式几何模拟 + 轻量条件注入** | **像素级深度监督，确保 3D 精度** |

PhyEdit 的独特之处是：

1.  **不修改主干网络结构**：只增加一个额外的视觉条件词元序列，因此是即插即用的；
2.  **在像素级施加深度监督**：深度损失直接施加在解码后的干净图像上，而不是潜空间中的抽象深度表示；
3.  **同时对 2D 和 3D 进行联合优化**：既保留 2D 潜空间流匹配的外观重建能力，又通过 3D 深度损失增强几何精度。

    ---

# 4. 方法论

## 4.1. 方法原理

PhyEdit 的核心思想可以概括为：

> **借助显式 3D 几何变换，将用户给定的 3D 位移转换为一个“深度感知预览图”，然后将该预览图作为条件输入到 DiT 编辑主干中，并在 2D 潜空间和 3D 深度空间中同时进行监督。**

这一思想基于一个直觉：**生成模型擅长恢复外观和细节，但对显式的 3D 位移、透视投影、尺寸变化等几何关系理解不足。因此，与其让生成模型从文本中猜测 3D 信息，不如预先用 3D 基础模型显式地计算出物体在新位置上的大致外观，再将这个“几何粗糙但物理合理”的预览交给生成模型进行精细恢复。**

这个预览图的作用类似于一个空间参考。它提供了物体移动后的大致位置、尺度、遮挡和投影信息，从而大幅降低了主干模型的推理难度。

## 4.2. 核心方法详解（逐层深入）

### 4.2.1. 问题形式化与 DiT 流匹配基础

PhyEdit 构建在 Diffusion Transformer 编辑模型之上。对于一次去噪步骤，DiT 的输入词元序列被定义为：

$$
\mathbf{T} = \left[ \mathbf{T}_{\mathrm{text}}; \mathbf{T}_{\mathrm{latent}}; \mathbf{T}_{\mathrm{cond}} \right],
$$

其中：

*   $\mathbf{T}_{\mathrm{text}}$ 是文本提示经过编码后得到的文本词元；
*   $\mathbf{T}_{\mathrm{latent}}$ 是当前时刻含噪图像潜变量对应的词元；
*   $\mathbf{T}_{\mathrm{cond}}$ 是额外的条件词元，例如源图像、视觉预览等；
*   $[\ \cdot\ ;\ \cdot\ ]$ 表示沿序列维度的拼接操作。

    在流匹配的损失框架下，给出干净潜变量 $\mathbf{z}_0$ 和噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$，线性插值路径定义为：

$$
\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\boldsymbol{\epsilon},
$$

其中 $t \in [0, 1]$ 表示时间步。

沿这条路径的目标速度为：

$$
v^\* = \epsilon - \mathbf{z}_0.
$$

DiT 的输出 $v_\theta(\mathbf{T}, t)$ 需要逼近该目标速度。训练所使用的流匹配损失是：

$$
\mathcal{L}_{\mathrm{flow}} = \mathbb{E}_{t, \mathbf{z}_0, \epsilon} \left[ \left\| v_\theta(\mathbf{T}, t) - (\epsilon - \mathbf{z}_0) \right\|_2^2 \right].
$$

其中：

*   $\mathbb{E}_{t, \mathbf{z}_0, \epsilon}$ 表示对时间步、干净潜变量和噪声取期望；
*   $\|\cdot\|_2^2$ 表示 L2 平方误差；
*   $v_\theta(\mathbf{T}, t)$ 是模型预测的速度。

    这个损失的目标是让模型学会在任意时间步 $t$ 下，根据当前含噪潜变量和条件，准确预测“从噪声到干净数据”这一路径上的速度向量。

### 4.2.2. 多视图 3D 基础模型的前置能力

PhyEdit 使用了现成的多视图 3D 基础模型，如 VGGT、Depth-Anything-3 等。这些模型通常采用 Transformer 和多个预测头。

给定 $N$ 张输入图像 $\{I_i\}_{i=1}^N$，模型首先对每张图像进行编码，并与一个可学习的相机词元配对：

$$
\left[ \left\{z_{\mathrm{cam}, i}\right\}; \left\{\mathbf{Z}_i\right\} \right] = F\left( \left[ \left\{x_{\mathrm{cam}, i}\right\}; \left\{E(I_i)\right\} \right] \right), \quad i = 1, \ldots, N.
$$

其中：

*   $E(\cdot)$ 是共享的图像编码器；
*   $x_{\mathrm{cam}, i}$ 是第 $i$ 张图像对应的可学习相机词元；
*   $F$ 是跨视图 Transformer；
*   $z_{\mathrm{cam}, i}$ 是输出的相机特征；
*   $\mathbf{Z}_i$ 是输出的视觉词元。

    随后，预测头输出每张图的深度和相机位姿：

$$
D_i = H_d(\mathbf{Z}_i), \qquad (R_i, t_i) = H_{\mathrm{cam}}(z_{\mathrm{cam}, i}),
$$

其中：

*   $H_d$ 是深度预测头；
*   $H_{\mathrm{cam}}$ 是相机位姿预测头；
*   $D_i$ 是第 $i$ 张图对应的深度图；
*   $(R_i, t_i)$ 是第 $i$ 张图的旋转矩阵和平移向量。

    PhyEdit 在训练和评估阶段都会使用这种多视图基础模型来估计源图像、编辑图像和目标图像之间的深度和相机位姿。

### 4.2.3. PhyEdit 的整体架构与数据流

下图为原论文中的整体架构图：

下图（原文 Figure 2）展示了 PhyEdit 的完整流程，包括用户输入、3D 变换模块、主干网络以及 2D–3D 联合监督：

![Figure 2: Overview of PhyEdit. User and target inputs are first processed via the 3D transformation module. The resulting conditions are then fed into the backbone for the training forward pass, followed by 2D and 3D level joint supervision.](images/10.jpg)
*该图像是 PhyEdit 框架的流程示意图（Figure 2），展示了从用户输入到 3D 变换模块处理，再经骨干网络训练前向传播，最终通过 2D 和 3D 级联合监督进行优化的完整过程。*

从图中可以看出，PhyEdit 包含三个关键模块：

1.  **3D 变换模块**：接收源图像、物体掩码和 3D 位移向量，生成深度感知预览图；
2.  **DiT 去噪主干**：接收文本条件、含噪潜变量、源图像词元和预览图词元，进行速度预测；
3.  **联合训练损失**：同时施加 2D 潜空间流匹配损失和 3D 深度空间损失。

### 4.2.4. 3D 变换模块：从显式几何到深度感知预览

给定源图像 $I_{\mathrm{src}}$、物体掩码 $M_o$（可由人工提供或自动分割获得）以及 3D 位移向量 $\Delta \mathbf{p}_o$，PhyEdit 首先使用 3D 基础模型预测源图像的深度图 $D$ 和相机位姿 `(R, t)`。

然后，它直接在 3D 空间中对物体进行编辑：

$$
\mathbf{P}_o = \operatorname{Unproj}(I_{\mathrm{src}}, M_o, D, R, t),
$$

这是 **反投影** 操作，将源图像中被掩码选择的物体像素从 2D 图像平面反投影到 3D 空间，得到物体的点云 $\mathbf{P}_o$。

接着，应用用户或交互系统给定的 3D 位移向量：

$$
\mathbf{P}_o' = \mathbf{P}_o + \Delta \mathbf{p}_o,
$$

其中 $\Delta \mathbf{p}_o$ 是一个三维向量，表示物体在 $x$、$y$、$z$ 三个方向上的位移量。

最后，将移动后的 3D 点云重新投影回图像平面：

$$
I_{\mathrm{prev}} = \operatorname{Proj}(\mathbf{P}_o', R, t).
$$

得到的 $I_{\mathrm{prev}}$ 就是 **深度感知预览图**。该预览图并不是直接用于替换源图像的最终结果，而是作为主干网络的额外条件提供显式的几何引导。

这种设计的优点在于：

*   **不依赖完整场景重建**：仅对目标物体进行反投影和投影，不需要恢复整个场景的 3D 结构；
*   **支持多物体编辑**：可以对多个物体分别进行 3D 变换，然后将它们投影到同一预览图中；
*   **保留源图像的视觉信息**：源图像仍然是 DiT 的原始视觉输入，预览图只是补充几何信息。

### 4.2.5. 主干训练前向过程

在训练前向过程中，DiT 的输入由四部分组成：

$$
\mathbf{T} = \left[ \mathbf{T}_{\mathrm{text}}; \mathbf{T}_{\mathrm{latent}}; \mathbf{T}_{\mathrm{src}}; \mathbf{T}_{\mathrm{prev}} \right],
$$

其中：

*   $\mathbf{T}_{\mathrm{text}}$ 是文本提示词元；
*   $\mathbf{T}_{\mathrm{latent}}$ 是含噪潜变量词元；
*   $\mathbf{T}_{\mathrm{src}}$ 是源图像词元；
*   $\mathbf{T}_{\mathrm{prev}}$ 是由 3D 变换模块生成的预览图词元。

    这些词元输入到多模态 DiT 中进行联合建模：

$$
v_\theta(\mathbf{T}, t) = \mathrm{MM\text{-}DiT}(\mathbf{T}, t).
$$

模型预测的输出是速度 $v_\theta$，用于当前时间步 $t$ 下的去噪或流匹配步骤。

这里需要注意：**预览图并不直接作为生成目标**。最终输出仍会经过解码器恢复成 RGB 图像；预览图只在训练和推理过程中提供几何参考。

### 4.2.6. 联合 2D–3D 监督

PhyEdit 的训练目标分为两部分：2D 流匹配损失和 3D 深度监督损失。

#### 4.2.6.1. 2D 流匹配损失

该部分已经在 4.2.1 中介绍，其形式为：

$$
\mathcal{L}_{\mathrm{flow}} = \mathbb{E}_{t, \mathbf{z}_0, \epsilon} \left[ \left\| v_\theta(\mathbf{T}, t) - (\epsilon - \mathbf{z}_0) \right\|_2^2 \right].
$$

该损失主要保证生成图像的外观重建、编辑一致性和图像质量。

#### 4.2.6.2. 3D 深度监督损失

仅靠潜空间流匹配损失往往不足以确保 3D 操作的精确性，因为它更关注外观重建而非几何正确性。因此，PhyEdit 增加了一个在深度空间中施加的监督项。

首先，从当前含噪潜变量 $\mathbf{z}_t$ 和预测速度 $v_\theta(\mathbf{T}, t)$ 中估计干净潜变量：

$$
\hat{\mathbf{z}}_0 = \mathbf{z}_t - t v_\theta(\mathbf{T}, t).
$$

这个公式来自流匹配的线性插值路径。根据定义：

$$
\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\epsilon,
$$

而目标速度 $v^\* = \epsilon - \mathbf{z}_0$。因此，当模型预测 $v_\theta$ 时，可以反推出：

$$
\hat{\mathbf{z}}_0 = \mathbf{z}_t - t v_\theta(\mathbf{T}, t).
$$

接着，将估计的干净潜变量解码为编辑后的 RGB 图像：

$$
\hat{I}_{\mathrm{edit}} = \mathrm{Dec}(\hat{\mathbf{z}}_0),
$$

其中 $\mathrm{Dec}$ 是解码器。

然后，使用两个深度图之间的尺度不变对数损失进行监督：

$$
\mathcal{L}_{\mathrm{depth}} = \mathrm{SILog}(D_{\mathrm{edit}}, D_{\mathrm{tgt}}),
$$

其中 $D_{\mathrm{edit}}$ 是编辑图像的深度图，$D_{\mathrm{tgt}}$ 是目标图像的深度图。

尺度不变对数损失的完整表达式为：

$$
\begin{array}{r}
\mathrm{SILog}(D_{\mathrm{pred}}, D_{\mathrm{tgt}}) = \frac{1}{N}\sum_{i=1}^{N} \Delta_i^2 - \frac{1}{N^2}\left(\sum_{i=1}^{N} \Delta_i\right)^2, \\
\Delta_i = \log D_{\mathrm{pred}}(i) - \log D_{\mathrm{tgt}}(i),
\end{array}
$$

其中：

*   $N$ 是有效深度像素的数量；
*   $D_{\mathrm{pred}}(i)$ 是预测深度图中第 $i$ 个像素的深度值；
*   $D_{\mathrm{tgt}}(i)$ 是目标深度图中第 $i$ 个像素的深度值；
*   $\Delta_i$ 是对数深度误差。

    这个损失的第一个二次项惩罚逐像素对数误差的平方，而第二个平方项减去平均对数误差的平方，等价于先移除全局尺度差异再进行监督，因此对绝对深度尺度不敏感。这种设计适合单目或多视图深度估计中常见的全局尺度不确定性问题。

#### 4.2.6.3. 最终总损失

将 2D 流匹配损失和 3D 深度损失进行加权结合：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{flow}} + \lambda_d \mathcal{L}_{\mathrm{depth}},
$$

其中 $\lambda_d$ 是平衡两个损失项权重的超参数。在实验中，PhyEdit 将 $\lambda_d$ 设置为 `0.1`。

这种联合监督的重要性在于：2D 流匹配损失确保外观重建，3D 深度损失保证几何正确。两者相结合，才能实现物理准确且外观一致的编辑。

### 4.2.7. RealManip-40K 数据集构建管线

为了训练 PhyEdit，作者构建了一个专门的真实世界数据集 RealManip-40K。下图（原文 Figure 4）展示了该数据集的完整构建流程：

![Figure 4: Dataset Construction Pipeline. The workflow consists of four key stages: data source filtering, camera-static clip extraction, depth and mask processing, and depth-aware frame pair selection. At the bottom of the second column, the symbols and represent 3D viewing frustums, denoting that Cluster 1 and Cluster 2 have different camera viewpoints.](images/12.jpg)
*该图像是论文 Figure 4 所示的数据集构建流程示意图。流程包含四个阶段：数据源筛选、相机静态片段提取、深度与掩码处理以及深度感知帧对选择。图中展示了从视频过滤到最终生成合格图像对的完整流水线，底部符号代表具有不同视角的 3D 视锥。*

整个构建流程分为四个关键阶段：

1.  **数据源过滤**：从多个大规模视频数据集中收集高质量视频，进行视觉质量评估和运动估计筛选；
2.  **相机静态片段提取**：通过 3D 基础模型估计每帧的相机特征，并使用 DBSCAN 聚类提取相机保持静态的视频片段；
3.  **深度与掩码处理**：对每帧预测深度，检测关键帧中的主要物体，并通过视频目标跟踪器传播掩码；
4.  **深度感知帧对选择**：在静态相机片段中选择物体 3D 位移最大的帧对，并进行深度阈值过滤和 VLM 验证，最终生成合格的源–目标图像对。

#### 4.2.7.1. 相机静态过滤

可靠的物体操作监督要求每对图像中相机保持几乎静止。否则，图像差异可能来自相机运动而非物体操作。

为了过滤相机运动，作者使用 3D 基础模型输出的相机词元 $z_{\mathrm{cam}}$ 进行聚类，而不是使用光流或手工特征匹配。相机词元已经编码了相机的视角信息，因此对相机位姿变化敏感。

聚类使用 DBSCAN：

$$
\mathcal{C} = \mathrm{DBSCAN}\left( \{z_{\mathrm{cam}}^{(k)}\}_{k=1}^{K}; \epsilon, N_{\min} \right),
$$

其中：

*   $\{z_{\mathrm{cam}}^{(k)}\}_{k=1}^{K}$ 是视频片段中 $K$ 帧的相机词元集合；
*   $\epsilon$ 是邻域半径参数；
*   $N_{\min}$ 是形成一个簇所需的最小样本数；
*   $\mathcal{C}$ 是聚类结果，稠密簇表示相机接近静止的片段。

#### 4.2.7.2. 深度感知帧对选择

对每个选定的相机静态簇，作者对每帧预测深度，并使用开放世界检测器检测关键帧中的主要物体，再使用视频目标跟踪器传播掩码。

随后，对于每一对帧 `(i, j)`，将掩码区域的像素反投影到 3D 空间，并估计物体在 3D 空间中的代表性坐标。使用坐标维度的中位数来避免离群点影响：

$$
\mathbf{c}_o^{(k)} = \text{Median}\left( \operatorname{Unproj}(I^{(k)} * M_o^{(k)}, D^{(k)}, R^{(k)}, t^{(k)}) \right),
$$

其中：

*   $I^{(k)} * M_o^{(k)}$ 表示第 $k$ 帧中被物体掩码遮蔽的图像区域；
*   $D^{(k)}$、$R^{(k)}$、$t^{(k)}$ 分别是第 $k$ 帧的深度图和相机位姿；
*   $\operatorname{Unproj}$ 是反投影操作；
*   $\text{Median}$ 表示对 3D 坐标进行分量级中位数操作；
*   $\mathbf{c}_o^{(k)}$ 是第 $k$ 帧中物体在 3D 空间中的代表性坐标。

    然后，计算任意两帧之间物体的 3D 欧氏距离：

$$
d_o^{(i, j)} = \left\| \mathbf{c}_o^{(i)} - \mathbf{c}_o^{(j)} \right\|_2.
$$

作者选择具有最大 $d_o^{(i,j)}$ 的帧对 `(i, j)`，作为该视频片段中 3D 位移最明显的源–目标图像对。

为了控制计算成本，在短片段中直接使用第一帧和最后一帧。选出候选对后，还需要通过深度阈值过滤和 VLM 验证来剔除掩码错误或 3D 位移不足的样本。

### 4.2.8. 训练细节中的联合深度估计

在训练阶段，PhyEdit 的深度监督采用成对输入方式。这是因为单张图像的深度估计往往不够可靠，尤其是在尺度不确定的情况下。于是，作者让 Depth-Anything-3 接收图像对，从而得到尺度更一致的深度图。

具体来说：

$$
\mathbf{D}_{\mathrm{src}}, \mathbf{D}_{\mathrm{edit}} = \mathrm{DA3}([ \mathbf{I}_{\mathrm{src}}, \mathbf{I}_{\mathrm{edit}} ]),
$$

$$
\mathbf{D}_{\mathrm{src}}, \mathbf{D}_{\mathrm{tgt}} = \mathrm{DA3}([ \mathbf{I}_{\mathrm{src}}, \mathbf{I}_{\mathrm{tgt}} ]),
$$

其中：

*   $\mathbf{I}_{\mathrm{src}}$ 是源图像；
*   $\mathbf{I}_{\mathrm{edit}}$ 是模型生成的编辑图像；
*   $\mathbf{I}_{\mathrm{tgt}}$ 是目标图像；
*   $\mathrm{DA3}$ 是 Depth-Anything-3 多视图深度估计模型；
*   $\mathbf{D}_{\mathrm{src}}$ 是源图像深度图；
*   $\mathbf{D}_{\mathrm{edit}}$ 是编辑图像深度图；
*   $\mathbf{D}_{\mathrm{tgt}}$ 是目标图像深度图。

    深度监督的目标是让 $\mathbf{D}_{\mathrm{edit}}$ 逼近 $\mathbf{D}_{\mathrm{tgt}}$。这种成对深度估计能够缓解单目深度估计中尺度不一致的问题。

---

# 5. 实验设置

## 5.1. 数据集

### 5.1.1. RealManip-40K 训练集

RealManip-40K 是论文提出的真实世界数据集，专门用于训练 3D 感知的物体操作模型。其关键特征如下：

*   **规模**：约 40,000 组配对图像；
*   **数据来源**：从多个高质量视频数据集中收集，包括：
    *   OpenVid-1M
    *   VIDGEN-1M
    *   OpenUniDataset
    *   LaSOT
    *   GoT-10K
    *   TrackingNet
*   **过滤流程**：
    *   视频质量评估；
    *   运动估计；
    *   相机静态片段提取；
    *   深度预测与掩码处理；
    *   深度感知帧对选择；
    *   VLM 验证；
*   **标注信息**：每对图像配备深度图、物体掩码和代表性 3D 物体坐标。

    下图（原文 Figure 3）展示了 RealManip-40K 中的样本，覆盖显著深度变化、遮挡场景和多物体同时操作：

    ![Figure 3: Samples from RealManip-40K. The objects are annotated with red and orange boxes. The normalized 3D object coordinates `(x, y, z)` follow an image-aligned coordinate system with the origin at the top-left-near corner.](images/11.jpg)
    *该图像是图3，展示了RealManip-40K数据集中的样本。图像分为三行，分别展示了具有显著深度变化的多类物体、不同遮挡水平下的源/目标物体以及涉及多物体重定位的复杂场景。物体由红色和橙色框标注，并给出了归一化3D坐标 `(x, y, z)` 的变化。*

从样本中可以看到，数据集强调了物体在深度方向上的变化，例如物体从近处移动到远处或反之。同时，部分样本包含遮挡，迫使模型学习复杂的前后景关系。

### 5.1.2. ManipEval 评估集

由于当时缺乏广泛认可的 3D 物体操作基准，作者构建了 ManipEval 用于评估。

*   **规模**：200 组图像对，约 320 个独立物体；
*   **覆盖范围**：多样化的场景、物体类别和物体尺度；
*   **组成**：100 组单物体操作，100 组多物体操作；
*   **标注**：深度标注和物体级标签。

    ManipEval 能够从多个维度（2D 空间精度、深度精度、3D 操作精度、图像质量与一致性、物理合理性）评估模型的物理操作能力。

## 5.2. 评估指标

实验中使用了一系列评估指标，可以从五个方面进行划分。

### 5.2.1. 2D 空间精度

#### DIoU

**概念定义：** DIoU 衡量预测边界框与真实边界框之间的交并比以及中心点距离。与标准 IoU 只考虑面积重叠不同，DIoU 还惩罚框中心不一致的情况，从而更全面地反映定位精度。

**数学公式：**

$$
\mathrm{DIoU} = \mathrm{IoU} - \frac{\rho^2(b, b^{\mathrm{gt}})}{c^2}
$$

其中 $\rho$ 是预测框中心点和真实框中心点之间的欧氏距离，$c$ 是覆盖两个框的最小闭包区域的对角线长度。

**符号解释：**

*   $b$ 是预测边界框的中心点；
*   $b^{\mathrm{gt}}$ 是真实边界框的中心点；
*   $\rho(\cdot, \cdot)$ 表示两点之间的欧氏距离；
*   $c$ 是覆盖预测框与真实框的最小外接框的对角线长度；
*   $\mathrm{IoU}$ 是预测框与真实框的交并比。

    在论文中，所有指标被线性归一化到 `[0, 100]` 区间，便于不同指标之间的比较。

#### Mask IoU

**概念定义：** Mask IoU 用于衡量预测的物体掩码与真实掩码之间的重合程度。该指标反映了模型能否准确定位物体在像素级上的实际范围。

**数学公式：**

$$
\mathrm{Mask\ IoU} = \frac{|A \cap B|}{|A \cup B|}
$$

其中 $A$ 和 $B$ 是两个二值掩码区域。

**符号解释：**

*   $A$ 是预测的物体掩码区域；
*   $B$ 是真实的物体掩码区域；
*   $|A \cap B|$ 是两个区域交集的大小；
*   $|A \cup B|$ 是两个区域并集的大小。

### 5.2.2. 深度精度

#### AbsRel

**概念定义：** AbsRel 衡量预测深度图与真实深度图之间逐像素的相对误差。它对不同深度尺度具有鲁棒性，因为误差被真实深度归一化。

**数学公式：**

$$
\mathrm{AbsRel} = \frac{1}{|\Omega|}\sum_{i \in \Omega} \frac{|D_i^{\mathrm{pred}} - D_i^{\mathrm{tgt}}|}{D_i^{\mathrm{tgt}}}.
$$

**符号解释：**

*   $\Omega$ 是有效物体像素的集合；
*   $|\Omega|$ 是有效像素的数量；
*   $D_i^{\mathrm{pred}}$ 是预测深度图中第 $i$ 个像素的深度值；
*   $D_i^{\mathrm{tgt}}$ 是目标深度图中第 $i$ 个像素的深度值。

#### δ₁.₂₅

**概念定义：** δ₁.₂₅ 衡量深度预测中“相对正确”像素的比例。具体而言，它统计预测深度与真实深度的最大比值小于 1.25 的像素比例。这个阈值表示相对误差不超过 25%，是一种严格但常用的深度评估指标。

**数学公式：**

$$
\delta_{1.25} = \frac{1}{|\Omega|}\sum_{i \in \Omega} \mathbf{1}\left[ \max\left( \frac{D_i^{\mathrm{pred}}}{D_i^{\mathrm{tgt}}}, \frac{D_i^{\mathrm{tgt}}}{D_i^{\mathrm{pred}}} \right) < 1.25 \right]
$$

其中 $\mathbf{1}[\cdot]$ 是指示函数，当条件为真时取 1，否则取 0。

**符号解释：**

*   $\Omega$ 是有效像素的集合；
*   $|\Omega|$ 是有效像素的数量；
*   $D_i^{\mathrm{pred}}$ 和 $D_i^{\mathrm{tgt}}$ 分别是预测深度和目标深度；
*   $\max(\cdot,\cdot)$ 返回两个比值中较大的一个；
*   `1.25` 是阈值，表示深度预测相对误差不超过 25%。

### 5.2.3. 3D 操作精度

#### Chamfer Distance

**概念定义：** Chamfer Distance 是衡量两个点云相似度的常用指标。它计算预测点云中的每个点到目标点云中最近点的平均距离，加上目标点云中的每个点到预测点云中最近点的平均距离。该指标越小，表示两个点云越接近。

**数学公式：**

$$
\mathrm{CD}(P^{\mathrm{pred}}, P^{\mathrm{tgt}}) = \frac{1}{|P^{\mathrm{pred}}|}\sum_{p \in P^{\mathrm{pred}}} \min_{q \in P^{\mathrm{tgt}}} \| p - q \|_2 + \frac{1}{|P^{\mathrm{tgt}}|}\sum_{q \in P^{\mathrm{tgt}}} \min_{p \in P^{\mathrm{pred}}} \| q - p \|_2.
$$

**符号解释：**

*   $P^{\mathrm{pred}}$ 是预测点云；
*   $P^{\mathrm{tgt}}$ 是目标点云；
*   $|P^{\mathrm{pred}}|$ 是预测点云中的点数；
*   $|P^{\mathrm{tgt}}|$ 是目标点云中的点数；
*   $\min_{q \in P^{\mathrm{tgt}}}\|p - q\|_2$ 表示点 $p$ 到目标点云中所有点的欧氏距离的最小值；
*   $\min_{p \in P^{\mathrm{pred}}}\|q - p\|_2$ 表示点 $q$ 到预测点云中所有点的欧氏距离的最小值。

    为了消除场景尺度的影响，点云在计算前会按有效场景对角线进行归一化。

#### Centroid Distance

**概念定义：** Centroid Distance 衡量两个点云质心之间的欧氏距离。它反映整体上物体在 3D 空间中的位移误差。

**数学公式：**

$$
\mathbf{c}^{\mathrm{pred}} = \frac{1}{|P^{\mathrm{pred}}|}\sum_{p \in P^{\mathrm{pred}}} p, \quad \mathbf{c}^{\mathrm{tgt}} = \frac{1}{|P^{\mathrm{tgt}}|}\sum_{q \in P^{\mathrm{tgt}}} q,
$$

$$
\operatorname{CentroidDist}(P^{\mathrm{pred}}, P^{\mathrm{tgt}}) = \left\| \mathbf{c}^{\mathrm{pred}} - \mathbf{c}^{\mathrm{tgt}} \right\|_2.
$$

**符号解释：**

*   $\mathbf{c}^{\mathrm{pred}}$ 是预测点云的质心坐标；
*   $\mathbf{c}^{\mathrm{tgt}}$ 是目标点云的质心坐标；
*   $P^{\mathrm{pred}}$ 和 $P^{\mathrm{tgt}}$ 分别是预测点云和目标点云；
*   $|P^{\mathrm{pred}}|$ 和 $|P^{\mathrm{tgt}}|$ 是各自点云的点数；
*   $\|\cdot\|_2$ 表示欧氏距离。

### 5.2.4. 图像质量与一致性

#### RA-DINO

**概念定义：** RA-DINO 是基于 DINO 特征相似度与位移向量误差的综合指标。它在普通 DINO 相似度的基础上，加入了对物体实际位移方向的惩罚，以评估编辑结果在保留物体内容与准确定位方面的综合性能。

**数学公式：**

首先，将预测位移向量 $\mathbf{v}^{\mathrm{pred}}$ 分解为平行于目标向量 $\mathbf{v}^{\mathrm{tgt}}$ 的分量 $\mathbf{v}_{\parallel}$ 和正交分量 $\mathbf{v}_{\perp}$：

$$
e_{\parallel} = \frac{\|\mathbf{v}_{\parallel} - \mathbf{v}^{\mathrm{tgt}}\|_2}{\|\mathbf{v}^{\mathrm{tgt}}\|_2 + \varepsilon}, \qquad e_{\perp} = \frac{\|\mathbf{v}_{\perp}\|_2}{\|\mathbf{v}^{\mathrm{tgt}}\|_2 + \varepsilon},
$$

然后，对 DINO 相似度进行指数惩罚：

$$
S_{\mathrm{RA\text{-}DINO}} = S_{\mathrm{DINO}} \cdot \exp\left(-\alpha e_{\parallel} - \beta e_{\perp}\right).
$$

**符号解释：**

*   $\mathbf{v}^{\mathrm{pred}}$ 是模型预测的位移向量；
*   $\mathbf{v}^{\mathrm{tgt}}$ 是目标位移向量；
*   $\mathbf{v}_{\parallel}$ 是 $\mathbf{v}^{\mathrm{pred}}$ 在 $\mathbf{v}^{\mathrm{tgt}}$ 方向上的平行分量；
*   $\mathbf{v}_{\perp}$ 是 $\mathbf{v}^{\mathrm{pred}}$ 正交于 $\mathbf{v}^{\mathrm{tgt}}$ 的分量；
*   $e_{\parallel}$ 是平行方向上的归一化误差；
*   $e_{\perp}$ 是正交方向上的归一化误差；
*   $S_{\mathrm{DINO}}$ 是基础 DINO 特征相似度；
*   $\alpha$ 和 $\beta$ 是惩罚系数，论文中设置 $\alpha=1$，$\beta=0.8$；
*   $\varepsilon$ 是一个小常数，用于避免除以零。

#### DeQA Score

**概念定义：** DeQA 是一种基于大语言模型回归的图像质量分数。其核心思想是让大语言模型预测质量分数的概率分布，而不是直接输出一个标量，以提高质量评估的置信度和可解释性。

由于原论文没有展开 DeQA 的完整公式，这里依据其设计思想给出通用的形式化：

$$
\mathrm{DeQA} = \sum_{k=1}^{K} s_k \, p_\theta(s_k | I),
$$

其中 $K$ 是质量分数分箱的数量，$s_k$ 是第 $k$ 个质量分数箱的中心值，$p_\theta(s_k | I)$ 是模型对图像 $I$ 预测的分数落在第 $k$ 个箱中的概率。

**符号解释：**

*   $K$ 是质量分数离散化后的分箱数量；
*   $s_k$ 是第 $k$ 个分箱对应的质量分数值；
*   $p_\theta(s_k | I)$ 是模型以图像 $I$ 为输入时预测的概率；
*   $\mathrm{DeQA}$ 是最终的质量得分。

    在论文中，DeQA 用于评估生成图像的感知质量，数值越高表示图像质量越好。

### 5.2.5. VLM 物理合理性

#### Phys-VLM

**概念定义：** Phys-VLM 是通过 VLM 对编辑结果的物理合理性进行打分的指标。它不是固定公式，而是一个基于多模态大模型评估的过程。

在论文中，评估器接收编辑结果和带物体框标注的图像，然后从 1 到 5 打分，综合考虑：

*   光照和材质一致性；
*   阴影和反射；
*   接触和边缘融合；
*   透视和尺度；
*   深度排序和遮挡；
*   全局场景连贯性。

    在每个编辑图像上给出的分数 $s_j$ 经过平均得到最终指标：

$$
\mathrm{Phys\text{-}VLM} = \frac{1}{M}\sum_{j=1}^{M} s_j,
$$

其中 $M$ 是评估图像数量，$s_j$ 是第 $j$ 张图像的 VLM 分数。分数越高，表示物理合理性越好。

## 5.3. 对比基线

论文将对比方法分为五组：

### 5.3.1. 拖拽类方法

*   **GoodDrag**：2025 年提出的拖拽编辑方法，强调良好的拖拽编辑实践；
*   **LightningDrag**：2024 年提出的快速拖拽编辑方法，从视频中学习编辑模式。

    这些方法主要接受 2D 控制点，因此论文在评估时为其提供所需的 2D 掩码和点坐标。

### 5.3.2. 显式操作类方法

*   **Move-and-Act**：增强的物体操作和背景完整性方法；
*   **PixelMan**：通过像素级操作和生成实现一致物体编辑。

    这些方法接收显式的 2D 区域、掩码或边界框。

### 5.3.3. 3D 感知编辑方法

*   **OBJECT 3DIT**：语言引导的 3D 感知图像编辑；
*   **GeoDiffuser**：基于几何的扩散模型图像编辑；
*   **DiffusionHandles**：将扩散模型激活提升到 3D 进行编辑。

    这些方法接收 3D 风格的控制信息，如 3D 坐标或相机位姿。

### 5.3.4. 视频先验方法

*   **ChronoEdit**：利用时序推理进行图像编辑和世界模拟。

### 5.3.5. 商业模型

*   **Nano Banana Pro**：Google DeepMind 的 Gemini 3 Pro Image 模型；
*   **GPT-Image-1.5**：OpenAI 的 ChatGPT Images 模型；
*   **Qwen-Image-2.0-Pro**：阿里 Qwen 的最新图像生成模型。

    对于不支持显式空间输入的商业模型，论文将它们归入隐式编辑类别，通过文本模板提供完整的 3D 空间信息，并在源图像上标注物体框和目标区域，以帮助模型理解编辑上下文。

---

# 6. 实验结果与分析

## 6.1. 核心结果分析

主实验结果在 ManipEval 基准上对 12 种方法进行了全面对比，涵盖了 2D 空间精度、深度精度、3D 操作精度、图像质量与一致性以及物理合理性等九项指标。

以下是原文 Table 1 的结果：

| Method | DIoU↑ | Mask IoU↑ | AbsRel↓ | $\delta_{1.25}\uparrow$ | Chamfer↓ | Centroid↓ | RA-DINO↑ | DeQA↑ | Phys-VLM↑ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GeoDiffuser | 51.72 | 20.10 | 67.64 | 31.40 | 73.41 | 64.56 | 14.78 | 56.72 | 54.62 |
| DiffusionHandles | 56.22 | 18.88 | 57.36 | 31.73 | 73.00 | 59.65 | 17.08 | 61.83 | 46.90 |
| Move-and-Act | 46.89 | 10.97 | 68.47 | 29.30 | 64.59 | 63.62 | 13.01 | 60.79 | 60.85 |
| OBJECT 3DIT | 46.63 | 10.18 | 66.93 | 32.75 | 62.30 | 64.14 | 14.31 | 48.01 | 66.65 |
| GoodDrag | 51.07 | 13.29 | 69.60 | 34.19 | 51.27 | 58.39 | 20.85 | 74.08 | 85.08 |
| PixelMan | 49.48 | 11.49 | 66.46 | 35.10 | 50.18 | 57.13 | 21.17 | 72.79 | 73.60 |
| Qwen-Image-Edit | 53.28 | 13.80 | 64.63 | 40.61 | 46.31 | 52.48 | 26.09 | 75.67 | 90.55 |
| LightningDrag | 53.81 | 18.90 | 57.07 | 35.99 | 45.76 | 53.57 | 21.92 | 73.60 | 88.60 |
| ChronoEdit | 48.92 | 9.26 | 65.80 | 36.35 | 45.02 | 54.40 | 21.73 | 75.29 | 92.15 |
| GPT-Image-1.5† | 52.33 | 11.34 | 70.95 | 36.50 | 39.79 | 52.78 | 23.80 | 75.82 | 88.68 |
| Qwen-Image-2.0-Pro† | 56.48 | 15.60 | 55.93 | 41.39 | 29.64 | 43.48 | 31.04 | 68.26 | 82.91 |
| Nano Banana Pro† | 59.97 | 18.93 | 55.02 | 46.11 | 25.33 | 35.62 | 34.77 | 77.48 | 91.06 |
| **Ours** | **65.33** | **27.20** | **49.53** | **51.08** | **18.93** | **32.12** | **36.91** | **75.48** | **93.72** |

表中 `↑` 表示越高越好，`↓` 表示越低越好。`†` 标记为专有商业模型。

### 6.1.1. 总体性能分析

从 Table 1 中可以得到以下关键观察：

1.  **PhyEdit 在操作精度指标上全面领先**：
    *   DIoU 达到 65.33，比最强的商业模型 Nano Banana Pro 高出 5.36 分。
    *   Mask IoU 达到 27.20，比 Nano Banana Pro 高出 8.27 分。
    *   Chamfer 距离降低至 18.93，比 Nano Banana Pro 低 6.40 分。
    *   Centroid 距离降低至 32.12，比 Nano Banana Pro 低 3.50 分。

2.  **深度指标也明显改善**：
    *   AbsRel 降至 49.53，优于所有基线（除 Qwen-Image-2.0-Pro 的 55.93 和 Nano Banana Pro 的 55.02 外，PhyEdit 仍然更低）。
    *   $\delta_{1.25}$ 达到 51.08，显著高于 Nano Banana Pro 的 46.11。

3.  **图像质量没有明显下降**：
    *   DeQA 为 75.48，非常接近基础模型 Qwen-Image-Edit 的 75.67。这说明 PhyEdit 在增强控制能力的同时，几乎未损失图像感知质量。

4.  **物理合理性最高**：
    *   Phys-VLM 达到 93.72，高于所有基线，包括商业闭源模型。这表示编辑结果在光照、阴影、接触、遮挡等方面更加合理。

### 6.1.2. 定性结果

下图（原文 Figure 5）展示了 PhyEdit 与多个基线在 ManipEval 上的定性对比：

![该图像是 PhyEdit 论文中的定性结果对比图。图中展示了多组真实场景下的物体编辑任务，左侧为输入图像及掩码，右侧为本文方法与其他基线方法的生成结果对比，旨在直观展示该方法在物体缩放、位置调整及几何一致性方面的优越性能。](images/13.jpg)
*该图像是 PhyEdit 论文中的定性结果对比图。图中展示了多组真实场景下的物体编辑任务，左侧为输入图像及掩码，右侧为本文方法与其他基线方法的生成结果对比，旨在直观展示该方法在物体缩放、位置调整及几何一致性方面的优越性能。*

图中六行分别关注不同类型的操作：

*   **前两行**：操作精度和几何一致性。PhyEdit 将玩具火车和铲子放置在正确的 2D 和深度位置。大多数基线要么未移动物体，要么在源位置留下重复物，要么在错误深度生成物体。PhyEdit 还能正确处理遮挡关系，例如火车仍被建筑部分遮挡，铲子正确插入水罐中。
*   **中间两行**：物体身份和细节保持。目标金属碗和带小猫图案的马克杯尺寸较小，多个基线或未能编辑正确物体，或改变了颜色和纹理。PhyEdit 则保持了身份和细节。
*   **最后两行**：多物体编辑。基线方法往往只完成部分物体编辑。即使是强商业模型 Nano Banana Pro 也只处理了部分目标，而 PhyEdit 一致地编辑了所有请求物体。

## 6.2. 消融实验

### 6.2.1. 深度监督方法消融

论文比较了三种不同的深度监督变体，其架构差异如下图所示（原文 Figure 7）：

![Figure 7: Architectures of different depth supervision methods. The core difference is highlighted by a red dashed box.](images/15.jpg)
*该图像是示意图，展示了图7中三种不同的深度监督方法架构(a)、(b)和(c)。红色虚线框突出了核心差异，包括在潜空间或像素空间预测深度，以及使用MSELoss或SILogLoss进行监督。*

三种变体分别为：

*   **Latent-to-Latent Supervision**：训练一个潜空间到潜空间的模块，使用与 DA3 类似数量的 DiT 层来预测深度图的潜表示；
*   **Latent-to-Depth Supervision**：在潜空间到潜空间模块上增加一个 DPT 头，从若干 DiT 层提取的隐藏特征直接预测深度图，而不解码编辑图像到像素；
*   **Pixel-level Supervision**：将去噪后的潜变量解码为 RGB 图像，然后对解码图像的深度图进行像素级监督，这是 PhyEdit 最终采用的方法。

    以下是原文 Table 2 的结果：

    | Method | DIoU↑ | AbsRel↓ | Chamfer↓ | RA-DINO↑ |
    | :--- | :--- | :--- | :--- | :--- |
    | w/o Supervision | 62.37 | 50.92 | 24.52 | 33.53 |
    | Latent-to-Latent | 60.48 | 49.78 | 28.61 | 32.29 |
    | Latent-to-Depth | 64.19 | 49.73 | 20.87 | 35.93 |
    | Ours (pixel-level) | 65.33 | 49.53 | 18.93 | 36.91 |

**分析：**

*   所有带深度监督的变体在 AbsRel 上都优于无监督基线，但绝对收益只有约 1 分。
*   在 DIoU、Chamfer 和 RA-DINO 上，不同变体差异明显：
    *   **Latent-to-Latent 最弱**：DIoU 比无监督下降 1.89 分，Chamfer 反而恶化，说明纯潜空间深度信号不够精确。
    *   **Latent-to-Depth 较强**：在所有指标上都优于无监督，但仍低于像素级方法。
    *   **像素级策略最优**：在 DIoU（65.33 vs 64.19）、Chamfer（18.93 vs 20.87）和 RA-DINO（36.91 vs 35.93）上全部最佳。

        这说明，**将深度监督施加在解码后的像素深度图上，而不是施加在潜空间深度表示上，能够提供更精确的监督信号**。

下图（原文 Figure 8）展示了有无深度监督的定性对比：

![该图像是示意图，展示了 PhyEdit 框架在真实场景物体编辑中的效果对比。上方为源图像，下方为无监督方法（w/o Supervision）的编辑结果，红色框标示了操作区域，直观体现了缺乏 3D 感知导致的物体形变与位置错误。](images/16.jpg)
*该图像是示意图，展示了 PhyEdit 框架在真实场景物体编辑中的效果对比。上方为源图像，下方为无监督方法（w/o Supervision）的编辑结果，红色框标示了操作区域，直观体现了缺乏 3D 感知导致的物体形变与位置错误。*

![Figure 8: Qualitative comparison of methods with and without depth supervision.](images/17.jpg)
*该图像是 Figure 8 的定性对比插图，展示了有无深度监督（depth supervision）对物体编辑效果的影响。上半部分为无监督的目标图像，下半部分为有监督的结果。红色框线突出显示了在引入深度监督后，物体在空间位置和尺度上的物理准确性得到了显著改善。*

在第二行中，目标物体非常小，甚至小于一个 `patch`。没有深度监督时，模型只会在目标位置留下模糊痕迹；而加入像素级深度监督后，模型能够正确生成该小物体。这表明像素级深度线索对于定位和生成小物体尤为重要。

### 6.2.2. 参考图像消融

PhyEdit 使用 3D 变换后的参考图像作为视觉预览输入到 DiT 主干。为了验证这一设计的必要性，论文消融了“参考图像”和“参考感知训练”两个因素。

以下是原文 Table 3 的结果：

| Reference | Training | DIoU↑ | AbsRel↓ | Chamfer↓ | RA-DINO↑ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| X | X | 45.58 | 68.22 | 55.38 | 18.85 |
| X | √ | 46.16 | 67.99 | 52.93 | 18.87 |
| √ | X | 53.28 | 64.63 | 46.31 | 26.09 |
| √ | √ | 65.33 | 49.53 | 18.93 | 36.91 |

**分析：**

*   参考图像至关重要：无论是否训练，加入参考图像都能显著改善所有指标。
*   训练收益在有参考图像时更大：没有参考图像时，训练只能将 Chamfer 从 55.38 降至 52.93（-2.45）；有参考图像时，训练能将 Chamfer 从 46.31 降至 18.93（-27.38）。

    这说明：**在当前的开放源代码框架中，仅依赖文本提示进行精确的 3D 操作仍然非常困难**。参考图像提供了一种文本难以传达的显式空间上下文。这种“文本到空间”的理解瓶颈，也是开放模型与领先闭源系统之间的重要差距之一。

## 6.3. 对 3D 基础模型的鲁棒性

PhyEdit 的 3D 变换模块不依赖于某个特定的 3D 基础模型。作者在保持编辑模型不变的情况下，使用不同 3D 基础模型生成预览图，并评估结果。

以下是原文 Table 4 的结果：

| Method | DIoU↑ | AbsRel↓ | $\delta_{1.25}\uparrow$ | Chamfer↓ | Geo. Δ↑ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Nano Banana Pro | 59.97 | 55.02 | 46.11 | 25.33 | +0.00 |
| Ours (DA2) | 61.26 | 51.53 | 47.93 | 22.80 | +2.28 |
| Ours (MoGe) | 60.68 | 49.81 | 51.14 | 21.82 | +3.62 |
| Ours (VGGT) | 60.92 | 48.95 | 48.11 | 21.62 | +3.18 |
| Ours (Pi3X) | 62.71 | 51.21 | 50.21 | 20.23 | +3.94 |
| Ours (DA3) | 65.33 | 49.53 | 51.08 | 18.93 | +5.55 |

其中 $Geo. Δ$ 是四个几何指标相对 Nano Banana Pro 的平均提升幅度。

**分析：**

*   所有使用不同 3D 基础模型的 PhyEdit 变体都取得了正的平均几何提升。
*   DA3 效果最好，但即使使用较弱的 DA2 或 MoGe，PhyEdit 仍能获得优于 Nano Banana Pro 的几何精度。
*   这说明 PhyEdit 方法受益于更好的 3D 估计，但并非只依赖某个特定的 3D 估计器。

## 6.4. 盲评人类评估

为了进一步验证主观效果，作者进行了盲评人类评估。

以下是原文 Table 5 的结果：

| Baseline | Place/Scale | Identity | Contact | Overall |
| :--- | :--- | :--- | :--- | :--- |
| Nano Banana Pro | 81.3 | 69.0 | 74.0 | 78.0 |
| Qwen-Image-2.0-Pro | 85.3 | 78.7 | 83.0 | 85.3 |

表中数值表示 PhyEdit 在成对比较中被偏好的比例（平局得 0.5 权重）。

**分析：**

*   在放置/尺度、物体身份、接触/遮挡和整体合理性四个方面，PhyEdit 均优于两个强商业基线。
*   相比 Nano Banana Pro，PhyEdit 在“放置/尺度”上获得 81.3% 偏好率，在“整体合理性”上获得 78.0% 偏好率。
*   相比 Qwen-Image-2.0-Pro，优势更大，整体偏好率达到 85.3%。

    此外，论文还报告了两个自动指标与人类判断的一致率检查：

*   Phys-VLM 与接触/遮挡判断在 33/34 个可比任务中一致（97.1%）；
*   RA-DINO 与放置和身份判断的平均结果在 83/95 个可比任务中一致（87.4%）。

    这些一致率被视为自动指标的方向性合理性支持。

## 6.5. 多物体与单物体场景对比

论文还在 ManipEval 的单物体和多物体子集上分别进行了对比。

### 6.5.1. 单物体子集

以下是原文 Table 8 的结果：

| Method | DIoU↑ | Mask IoU↑ | AbsRel↓ | $\delta_{1.25}\uparrow$ | Chamfer↓ | Centroid↓ | RA-DINO↑ | DeQA↑ | Phys-VLM↑ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GeoDiffuser | 51.36 | 18.70 | 85.67 | 24.72 | 93.34 | 73.95 | 15.40 | 60.23 | 66.08 |
| Object 3DIT | 45.34 | 10.03 | 87.47 | 26.78 | 91.11 | 77.96 | 14.64 | 48.70 | 69.70 |
| Move-and-Act | 50.54 | 12.65 | 83.88 | 26.76 | 73.83 | 68.99 | 15.32 | 64.20 | 66.70 |
| LightningDrag | 51.99 | 17.94 | 74.68 | 27.84 | 66.65 | 64.31 | 21.93 | 72.80 | 92.00 |
| Qwen-Image-Edit | 51.41 | 12.70 | 86.77 | 36.54 | 66.43 | 64.38 | 25.56 | 74.76 | 92.80 |
| GoodDrag | 51.05 | 13.65 | 88.85 | 31.55 | 65.55 | 67.10 | 22.69 | 74.20 | 91.50 |
| DiffusionHandles | 58.73 | 20.21 | 67.91 | 27.72 | 65.54 | 58.20 | 20.80 | 64.25 | 52.70 |
| PixelMan | 50.10 | 11.81 | 84.13 | 34.65 | 62.98 | 66.13 | 22.53 | 72.61 | 83.30 |
| ChronoEdit | 48.79 | 9.28 | 85.58 | 32.55 | 58.09 | 62.37 | 23.82 | 73.87 | 91.85 |
| GPT-Image-1.5† | 51.57 | 11.55 | 91.56 | 33.31 | 50.82 | 60.91 | 23.62 | 74.02 | 87.24 |
| Qwen-Image-2.0-Pro† | 56.34 | 15.63 | 69.77 | 36.20 | 39.11 | 49.68 | 30.98 | 67.11 | 81.21 |
| Nano Banana Pro† | 63.35 | 22.40 | 69.16 | 44.20 | 26.45 | 34.91 | 38.49 | 76.37 | 90.20 |
| **Ours** | **66.29** | **29.10** | **66.66** | **46.11** | **21.26** | **34.45** | **39.14** | **74.37** | **93.23** |

**单物体子集分析：**

*   在单物体场景中，PhyEdit 仍然在 DIoU、Mask IoU、AbsRel、Chamfer、Centroid、RA-DINO 和 Phys-VLM 上取得最佳。
*   相对 Nano Banana Pro，Chamfer 降低 5.19 分，AbsRel 降低 2.50 分。
*   在 $\delta_{1.25}$ 上，PhyEdit 为 46.11，Nano Banana Pro 为 44.20，差距较小。

### 6.5.2. 多物体子集

以下是原文 Table 9 的结果：

| Method | DIoU↑ | Mask IoU↑ | AbsRel↓ | $\delta_{1.25}\uparrow$ | Chamfer↓ | Centroid↓ | RA-DINO↑ | DeQA↑ | Phys-VLM↑ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DiffusionHandles | 53.72 | 17.55 | 46.81 | 35.74 | 79.35 | 59.70 | 13.35 | 59.42 | 41.10 |
| GeoDiffuser | 52.07 | 21.49 | 49.79 | 38.01 | 61.58 | 55.14 | 14.17 | 53.24 | 43.27 |
| Move-and-Act | 43.25 | 9.29 | 53.05 | 31.85 | 56.91 | 56.97 | 10.69 | 57.39 | 55.00 |
| Object 3DIT | 47.92 | 10.33 | 46.39 | 38.72 | 40.29 | 51.06 | 13.99 | 47.31 | 63.60 |
| GoodDrag | 51.08 | 12.92 | 50.16 | 36.85 | 37.65 | 49.17 | 18.98 | 73.96 | 78.59 |
| PixelMan | 48.87 | 11.17 | 48.79 | 35.55 | 37.62 | 47.63 | 19.81 | 72.96 | 63.90 |
| ChronoEdit | 49.05 | 9.24 | 46.02 | 40.16 | 32.62 | 46.39 | 19.65 | 76.71 | 92.45 |
| LightningDrag | 55.63 | 19.86 | 39.45 | 44.13 | 29.81 | 43.44 | 21.91 | 74.41 | 85.20 |
| Qwen-Image-Edit | 55.14 | 14.91 | 42.49 | 44.68 | 28.97 | 41.02 | 26.62 | 76.58 | 88.30 |
| GPT-Image-1.5† | 53.09 | 11.14 | 50.55 | 39.65 | 28.87 | 44.72 | 23.97 | 77.61 | 90.10 |
| Nano Banana Pro† | 56.55 | 15.43 | 40.74 | 48.04 | 23.75 | 36.13 | 31.00 | 78.61 | 91.92 |
| Qwen-Image-2.0-Pro† | 56.62 | 15.57 | 42.22 | 46.54 | 21.68 | 37.62 | 31.11 | 69.39 | 84.60 |
| **Ours** | **64.38** | **25.30** | **32.40** | **56.06** | **17.17** | **29.80** | **34.68** | **76.58** | **94.21** |

**多物体子集分析：**

*   在多物体场景中，PhyEdit 的优势更加显著：
    *   $\delta_{1.25}$ 达到 56.06，比 Nano Banana Pro 高出 8.02 分；
    *   Chamfer 距离为 17.17，比 Nano Banana Pro 低 6.58 分；
    *   AbsRel 降至 32.40，比 Nano Banana Pro 低 8.34 分。
*   这表明，场景越复杂，显式 3D 先验和深度监督带来的收益越大。多物体编辑要求更精确的深度和位置一致性，而这正是 PhyEdit 的优势所在。

## 6.6. 通用编辑能力保留

PhyEdit 是专为 3D 物体操作设计的，但论文也测试了它在操作过程中同时执行外观编辑的能力，以验证新增的操作条件是否抑制了主干原本的通用编辑能力。

以下是原文 Table 6 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="4">General-edit success (%)</th>
<th colspan="3">3D accuracy</th>
</tr>
<tr>
<th>Color↑</th>
<th>Pattern↑</th>
<th>Local↑</th>
<th>All↑</th>
<th>DIoU↑</th>
<th>AbsRel↓</th>
<th>Chamfer↓</th>
</tr>
</thead>
<tbody>
<tr>
<td>Qwen-Image-Edit</td>
<td>89.9</td>
<td>88.6</td>
<td>86.8</td>
<td>88.8</td>
<td>53.28</td>
<td>64.63</td>
<td>46.31</td>
</tr>
<tr>
<td>Ours</td>
<td>88.6</td>
<td>86.4</td>
<td>86.1</td>
<td>87.5</td>
<td>63.68</td>
<td>47.79</td>
<td>20.97</td>
</tr>
</tbody>
</table>

**分析：**

*   Qwen-Image-Edit 的 3D 指标来自单独的操作任务，而通用编辑成功率来自单独的编辑任务；PhyEdit 则在同一次生成中同时完成外观编辑和 3D 移动。
*   在这一苛刻设定下，PhyEdit 的总体编辑成功率为 87.5%，仅比 Qwen-Image-Edit 独立编辑运行低 1.3 分。
*   与此同时，PhyEdit 在 3D 精度上仍然显著领先（DIoU 63.68 vs 53.28，Chamfer 20.97 vs 46.31）。

    这说明 PhyEdit 在赋予模型 3D 操作能力的同时，基本保留了基础的通用编辑能力。

下图（原文 Figure 11）展示了在 3D 操作期间同时施加外观编辑的示例，例如翻转鞋子、改变人物手势、添加物体等：

![该图像是展示 PhyEdit 方法效果的对比插图。图中通过多组真实场景（如鞋子、人物、厨房）的源图像与编辑后图像对比，演示了模型在三维空间操作（如翻转、缩放）及局部细节编辑（如添加图案、改变材质）方面的能力，并标注了操作区域框。](images/20.jpg)
*该图像是展示 PhyEdit 方法效果的对比插图。图中通过多组真实场景（如鞋子、人物、厨房）的源图像与编辑后图像对比，演示了模型在三维空间操作（如翻转、缩放）及局部细节编辑（如添加图案、改变材质）方面的能力，并标注了操作区域框。*

## 6.7. 连续物体操作

PhyEdit 不仅能进行单步编辑，还能沿轨迹执行连续的物体操作。下图（原文 Figure 6）展示了这一能力：

![Figure 6: Continuous object manipulation along a trajectory. Given the initial image and a trajectory, PhyEdit performs continuous editing (solid borders). Intermediate frames are further interpolated by a video model (dashed borders). Notably, this robotic arm is out of our training distribution, demonstrating our strong generalization.](images/14.jpg)
*该图像是展示 PhyEdit 框架进行连续物体操作的示意图（图 6）。左侧为初始图像及带红色轨迹的 3D 模拟，右侧序列显示机械臂沿轨迹移动的编辑结果，实线框为 PhyEdit 生成，虚线框为视频模型插值，体现了对训练分布外物体的泛化能力。*

给定初始图像和空间轨迹，PhyEdit 依次生成位于指定目标点的物理一致关键帧。这些稀疏帧随后可由视频插值模型处理，合成连续的物理一致物体操作视频。

值得注意的是，图中展示的机器人手臂不在训练分布中，这体现了 PhyEdit 较强的泛化能力。

## 6.8. 推理效率与适配成本

以下是原文 Table 7 的结果：

| Component or setting | Runtime (s) | Peak VRAM (GB) |
| :--- | :--- | :--- |
| DA3 depth/camera | 0.124 | 9.26 |
| Preview projection | 0.028 | - |
| 3D preprocessing total | 0.152 | - |
| Base Qwen-Image-Edit | 7.67 | 57.7 |
| PhyEdit end-to-end | 11.78 | 59.0 |

**分析：**

*   DA3 深度与相机估计加预览投影仅需 0.152 秒，非常高效；
*   端到端耗时为 11.78 秒，高于基础 Qwen-Image-Edit 的 7.67 秒，但主因是主干需要处理额外的视觉条件词元；
*   峰值显存从 57.7 GB 增至 59.0 GB，仅增加 1.3 GB；
*   LoRA 参数量为 613.5M，仅占 Transformer 的 2.92%，因此适配成本较低。

## 6.9. 预览误差审计

由于预览图由 3D 基础模型、深度、相机和掩码估计共同决定，其本身可能存在误差。下图（原文 Figure 10）展示了不完美 3D 变换预览及对应的最终输出：

![Figure 10: Representative imperfect 3D-transformed previews and their corresponding final outputs. Red dashed boxes mark the manipulated regions. The examples cover boundary and mask errors, distortion under large depth changes, occlusion-order errors, and noisy or fragmented projected surfaces.](images/19.jpg)
*该图像是论文 Figure 10 的插图，展示了 PhyEdit 方法中代表性不完美的 3D 变换预览及其对应的最终生成结果。红色虚线框标出编辑区域，示例涵盖边界与掩膜错误、大深度变化下的形变、遮挡顺序错误以及投影表面噪声或碎片化问题。*

常见误差包括：

*   边界和掩码错误；
*   大深度变化下的形变；
*   遮挡顺序错误；
*   投影表面碎片化或噪声。

    论文指出，最终编辑器通常能利用源图像恢复外观，同时遵循预览中的粗略目标几何结构。然而，严重的几何或分割错误仍有可能传播到最终输出，这是 PhyEdit 的一个潜在脆弱点。

## 6.10. 更多定性结果

下图（原文 Figure 9）展示了更多 ManipEval 上的定性对比：

![Figure 9: More qualitative results on ManipEval. For baseline methods, misplaced objects and objects still left at the source are marked with red boxes, and correctly manipulated objects are indicated by green boxes.](images/18.jpg)
*该图像是论文图9，展示了在ManipEval基准上的定性对比结果。图中通过多组源图像与目标图像，对比了不同方法在物体操纵任务中的表现。红色框标记基线方法中位置错误或未移动的物体，绿色框表示本文方法正确操纵的物体，体现其在3D几何一致性与空间控制上的优势。*

从定性角度可以看到：

*   在前两行中，多数基线未能正确放置物体；GPT-Image-1.5 和 Qwen-Image-2.0-Pro 有时移动了物体，但更像是 2D 缩放而不像真实深度变化。
*   在中间行中，深度放置经常错误，Nano Banana Pro 在部分场景中光照或尺度略微不自然。
*   在最后两行的多物体编辑中，许多基线未能完成全部请求，而 PhyEdit 能够一致地移动每个目标物体。

    ---

# 7. 总结与思考

## 7.1. 结论总结

PhyEdit 通过将显式 3D 几何模拟与 DiT 图像编辑相结合，在真实世界物体操作的物理精度上迈出了重要一步。论文的主要贡献可以总结如下：

1.  **提出 PhyEdit 框架**：该框架利用 3D 变换模块生成深度感知预览图，将其作为视觉条件输入到 DiT 主干中，并联合 2D 潜空间流匹配损失和 3D 深度空间损失进行训练。

2.  **构建 RealManip-40K 数据集和 ManipEval 基准**：前者为 3D 感知物体操作提供了丰富、高质量的真实世界训练数据；后者从 2D 空间精度、深度精度、3D 操作精度、图像质量与一致性、物理合理性等多个维度全面评估 3D 编辑能力。

3.  **实现 SOTA 性能**：在 ManipEval 上，PhyEdit 在 DIoU、Mask IoU、Chamfer、Centroid、RA-DINO、Phys-VLM 等多个关键指标上超过了包括 Nano Banana Pro、GPT-Image-1.5、Qwen-Image-2.0-Pro 在内的强商业模型，并在单物体和多物体场景下均展现了显著优势。

4.  **验证关键设计选择**：消融实验表明，像素级深度监督比潜空间深度监督更有效；3D 预览图条件对精确操作至关重要；该框架对 3D 基础模型的选择具有一定的鲁棒性。

## 7.2. 局限性与未来工作

### 7.2.1. 文本提示控制不足

论文明确指出，当前 PhyEdit 的额外自由文本分支并未进行专门优化，因此对于非几何变化（如精细的区域编辑、内容保持等）的控制仍不够强。这主要是因为真实视频图像对中的变化并不能完全与附加提示对齐。在未来的工作中，可以考虑对自由文本分支进行专门训练，以提升更细粒度的指令遵循能力。

### 7.2.2. 极端场景处理困难

当编辑请求高度复杂、场景高度杂乱或目标运动非常极端时，PhyEdit 仍可能失败。例如：

*   将物体移动得太靠近相机，导致部分物体落到相机后方；
*   投影几何过于稠密，产生重叠或碎片化；
*   从远距离移动到近距离时，外观细节可能无法可靠恢复。

### 7.2.3. 依赖上游几何估计

深度、相机和掩码估计的误差会直接传导到预览图。虽然 PhyEdit 对比实验显示对不完美的预览有一定容忍度，但严重误差、透明或反射物体、纹理贫乏区域仍然是失败案例。

此外，当前显式几何模块仅建模了刚体位移、投影、尺度和深度排序，并未显式建模力、碰撞、动力学等现象。深度监督也不足以保证完全几何正确或物理正确。因此，未来的方向之一是将轻量级物理先验集成到训练中，或者加入碰撞检测、重力约束等模块。

## 7.3. 个人启发与批判

### 7.3.1. 方法启发

PhyEdit 给出了一个很好的示范：**当生成模型缺乏某种结构化知识时，不必强行让生成模型从数据中隐式学习，而可以通过外部模块显式注入先验，再用监督信号约束生成过程。** 这种“显式先验 + 生成微调”的范式可以推广到很多领域。

例如：

*   在视频生成中注入相机运动或场景图的先验；
*   在文本到图像生成中注入 2D 布局、关键点或 3D 骨架信息；
*   在机器人操控中注入抓取姿态或物理仿真结果。

### 7.3.2. 潜在问题与未经验证的假设

尽管 PhyEdit 表现优异，但仍存在一些值得思考的问题：

1.  **预览图是否过分限制了模型的创造性？**  
    3D 预览图确实提供了精确几何引导，但如果预览图本身有误差，模型是否能对其进行纠正？论文通过像素级深度监督和源图像输入展示了一定的纠错能力，但在极端误差下，这种纠错能力是否仍然足够，尚未被充分验证。

2.  **深度监督的尺度和模态不一致性问题**  
    深度监督依赖于深度估计模型（如 Depth-Anything-3）。如果这个模型对某些场景的深度估计本身存在系统性偏差，例如玻璃、水面、强反射表面，那么深度损失可能会向错误方向优化生成结果。如何设计对深度估计误差鲁棒的监督，是一个值得深思的问题。

3.  **评估指标是否真正反映“物理正确性”？**  
    Phys-VLM 由大语言模型打分，虽然论文给出了一致率检验，但 LLM 评估本身可能受到提示设计、图像内容、先验偏好的影响。RA-DINO 综合了 DINO 相似度和位移误差，但其对位移的惩罚方式依赖超参数 $\alpha$ 和 $\beta$ 的选择。因此，这些指标仍不能完全替代真实世界物理仿真验证。

4.  **数据集的真实性与多样性**  
    RealManip-40K 从视频数据中构建，虽然经过深度过滤和 VLM 验证，但视频来源的局限可能导致数据集在物体类别、场景分布和运动模式上存在偏差。此外，真实视频中的编辑变化可能由多种因素驱动（如光照、相机微动、物体自身的非刚性形变），这些混杂因素对模型学习的影响尚未被完全分析。

### 7.3.3. 对未来的启发

PhyEdit 的一个重要启示是：**让生成模型“看见”几何变换，比让它从文本中“猜”更可靠。** 未来的工作可以进一步探讨：

*   如何将物理引擎的碰撞检测、刚体动力学、光照模拟等作为即插即用先验；
*   如何将这种思路与更通用的交互式世界模型结合；
*   如何设计更鲁棒的 3D 监督，避免对上游深度估计模型的过度依赖。

    总体而言，PhyEdit 为物理感知的图像编辑提供了一个清晰、有效且可扩展的框架，是生成模型与 3D 几何理解相结合的一次有益尝试。