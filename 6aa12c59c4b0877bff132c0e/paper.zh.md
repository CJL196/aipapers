# DragAPart：面向铰接物体的部件级运动先验学习

Ruining Li, Chuanxia Zheng, Christian Rupprecht 与 Andrea Vedaldi
牛津大学视觉几何组
{ruining, cxzheng, chrisr, vedaldi}@robots.ox.ac.uk
dragapart.github.io

![](images/1.jpg)  
Fig. 1: Examples of our DragAPart. Each drag in DragAPart represents a part-level interaction, resulting in a physically plausible deformation of the object shape. DragAPart is trained on a new synthetic dataset, Drag-a-Move, for this task, and generalizes well to real data and even unseen categories. The trained model also can be used for segmenting movable parts and analyzing motion prompted by a drag.

摘要。本文提出 DragAPart，该方法以图像和一组拖拽操作为输入，生成响应拖拽动作的同一物体新图像。区别于以往侧重于整体重定位的研究，DragAPart 能够预测部件级交互（例如柜门的开合）。我们将该问题视为学习通用运动模型的代理任务，以突破对特定运动学结构或物体类别的局限。我们以预训练的图像生成器为基础，在本文构建的全新合成数据集 Drag-a-Move 上进行微调。结合针对拖拽操作的新型特征编码与数据集随机化策略，该模型能够良好地泛化至真实图像与不同物体类别。与以往的基于运动控制的生成方法相比，本方法展现出显著更优的部件级运动理解能力。

## 1 引言

我们考虑学习一种交互式图像生成器的问题，该生成器允许通过拖拽操作移动物体的局部部件$[43,61]$，而非将整个物体作为整体进行重定位。例如，拖拽柜门应生成同一柜体的图像，仅柜门呈现开启状态（图1）。

除可控图像生成应用外，我们还将拖拽作为一种学习与探测通用运动模型的手段。对可变形物体的建模往往依赖于针对各类物体量身定制的专用模型。例如，SMPL $[38]$ 仅用于表征人体，而 SMAL $[75]$ 则仅适用于部分哺乳动物。部分研究 $[24,33,68,69]$ 提出从原始网络图像中自动训练此类模型，但仍假设所有物体共享同一套运动学结构（即骨架），这一假设严重限制了模型的泛化能力。与之形成鲜明对比的是，CLIP $[48]$、GPT-4 $[41]$、DALL-E $[49]$ 以及 Stable Diffusion (SD) $[51]$ 等基础模型采取了泛化范式。它们不对图像或文本的内容类型施加任何限制。同理，运动基础模型应能理解任意物体的运动，无论其是人、水母、毛巾还是家具。然而，并不存在一种通用的可变形模板能以统一的方式表征所有物体的姿态与形变——例如，人体的姿态显然难以与柜体的姿态直接类比。我们假定，运动建模无需依赖预设模板；只需模型掌握物体的潜在物理构型及其状态转移规律即可。拖拽操作为探测此类模型提供了一条无需模板的可行路径。单次拖拽仅指定物体上某个物理点的位移轨迹，其余细节交由模型“补全”，即通过预测该物体各部件的合理运动来完成整体变换。例如，拖拽柜子上的单个抽屉时，不应引发其他抽屉同步移动，因为其运动彼此独立；而拖拽微波炉门把手时，则应带动门体一同开启，因为在此情境下两者的运动紧密关联（图 1）。此外，得益于近期生成模型 $[18, 49, 51, 58]$ 的优势，该方法非常适合进行大规模训练，理论上可直接利用数百万张网络图像与视频数据。事实上，不禁引人深思：现有现成的图像生成模型 $[49, 51]$ 是否已内隐地掌握了拖拽机制乃至运动规律？与其他研究 $[16, 40, 57, 61]$ 的发现一致，我们观察到这些模型虽能对拖拽指令产生响应，却仅表现为整体平移，而无法捕获更为细腻的局部形变效应。因此，核心挑战在于如何促使生成模型输出细粒度且富含信息量的拖拽结果。

我们的第一项贡献是构建 Drag-a-Move 数据集，用于将图像生成器与部件级拖拽对齐。既往研究 $[31,37,56,74]$ 提出使用合成三维物体 $[13,14]$ 微调预训练的生成模型，以实现新视角合成（NVS）。由于基础模型在数十亿张图像上完成了训练，仅需相对较少的此类物体（百万量级）即可训练出具备泛化能力的新视角合成模型。因此，我们沿用这一思路，提供了基于带有丰富部件级标注的现有三维数据集 $[17]$ 渲染生成的数据。结合拖拽标注后，该数据可用于微调生成器，使其学习到非平凡的拖拽响应。尽管如此，我们的合成数据在规模上仍远不及用于新视角合成的数据（后者包含数百万个物体 $[13,14]$ ）。受限于部件与运动学标注的高昂成本，我们的数据集仅涵盖数百种不同的合成三维物体。尽管物体数量有限，但我们证明，纹理随机化能显著提升模型在域外情况下的泛化能力，包括测试阶段的真实数据与未见类别。随后，我们利用该数据集训练了一款名为 DragAPart 的新模型，用于执行面向部件的拖拽控制任务。DragAPart 设计的关键在于如何对拖拽指令进行编码。与处理类似任务的既往工作相比，我们提出了一种全新的拖拽编码方法，该方法的优势独立于底层模型架构。针对该任务，我们探索了不同的网络架构：从头训练的、搭载 Transformer $[64]$ 主干网络的 DiT $[44]$，以及在数十亿张图像上预训练的、搭载 U-Net $[52]$ 主干网络的潜在扩散架构 $[51]$，并在合成数据与真实数据上研究了它们的性能表现。最后，我们还探讨了 DragAPart 的一些下游应用。首先，我们展示该方法可用于优化给定可动三维物体的运动参数，以预测其活动部件在受到拖拽时可能的运动方式。其次，我们表明可利用该模型隐式的部件级理解能力，对由拖拽提示引导的图像中的运动部件进行分割。

## 2 相关工作

生成建模。生成模型，例如扩散模型 $[21, 59, 60]$，能够生成高质量的图像 $[49, 51, 54]$、视频 $[4, 20]$ 与3D资产 $[30, 35, 62]$。条件引导在调控生成内容及其质量方面发挥着关键作用。例如，DALL-E 3 $[3]$ 强调了训练所用高质量文本提示词的重要性。ControlNet $[73]$ 阐明了如何在预训练扩散模型中引入新型控制条件，并由此奠定了新一代模型库 $[46]$ 的基础，被广泛应用于文生图/视频/3D $[19, 47, 53]$ 与图生图/视频/3D $[22, 24, 66, 74]$ 等场景。

拖拽条件引导的图像与视频生成。已有工作探讨了通过拖拽操作控制图像与视频生成的方法。免训练方法通过迭代更新源图像以适应用户指定的拖拽目标。其中，DragGAN $[43]$ 优化 StyleGAN $[28]$ 中图像的潜在表示以匹配用户设定的拖拽位置；DragDiffusion $[57]$ 将该思路迁移至 SD $[51]$ 模型；DragonDiffusion $[40]$ 和 Motion Guidance $[16]$ 则结合 SD 与用于捕捉特征对应关系的引导项及光流损失。另一方面，基于训练的方法利用专为该任务构建的数据来学习拖拽控制能力。例如，iPoke $[5]$ 训练变分自编码器（VAE）以合成包含运动物体的视频；MCDiff $[10]$ 和 YODA $[12]$ 分别采用去噪扩散概率模型（DDPM）和流匹配算法训练扩散模型；Li 等人 $[32]$ 采用基于傅里叶的运动表示，该表示契合树木与蜡烛等物体固有的自然振荡动力学特性，并结合扩散模型生成运动轨迹；DragNUWA $[72]$ 和 MotionCtrl $[65]$ 进一步为文生视频生成器引入了拖拽控制机制。尽管上述多数方法在实现场景内物体的整体重定位方面成效显著，但无法支持针对物体局部层面的精细运动控制。为此，本文通过引入一个新的合成数据集及一种新型拖拽编码技术来攻克这一难题。

## 3 方法

我们开发了DragAPart，这是一种交互式生成模型。以单张以物体为中心的RGB图像$y$及一次或多次拖拽操作$\mathcal{D}$为输入，该模型合成满足分布$x \sim \mathbb{P}(x|y, \mathcal{D})$的第二幅图像，以体现拖拽操作的效果。首先，我们在第3.1节中对问题进行了形式化定义，并探讨了为可动对象学习此类运动先验所面临的挑战。为克服这些挑战，我们在第3.2节中引入了一种新颖的机制来编码拖拽操作$\mathcal{D}$（即稀疏运动条件），从而实现更高效的信息传递。由于本模型仅在合成渲染数据上训练，因此我们在第3.3节提出了一种简单有效的途径来缓解Sim-to-Real鸿沟。最后，在第3.4节中，我们介绍了DragAPart的下游应用场景。

## 3.1 预备知识

我们将图像 $x, y \in \mathbb{R}^{3 \times \Omega}$ 视为定义在空间网格 $\Omega = \{1, \ldots, H\} \times \{1, \ldots, W\}$ 上的张量。一个拖拽操作 $d$ 是 $\Omega \times \mathbb{Z}^2$ 中的一个点对 $(u, v)$。给定图像 $y$ 及一个或多个拖拽操作 $\mathcal{D} \subset \Omega \times \mathbb{Z}^2$，目标是从条件分布 $\mathbb{P}(x|y, \mathcal{D})$ 中进行采样。拖拽操作的起点 $u$ 始终位于图像 $y$ 的定义域 $\Omega$ 内，而终点 $v$ 可能不在其中，因为所选点可能会移出相机的视场范围。

分布 $\mathbb{P}(x|y,\mathcal{D})$ 由拖拽操作的期望效应定义。每张图像均包含某一特定物体（如橱柜或微波炉），而每次拖拽操作的作用在于与该物体的对应部位发生交互。形式化地，令 $M\subset \mathbb{R}^3$ 表示图像中三维物体的（未知）表面，并设一次拖拽操作为 $(u,v)\in \Omega \times \mathbb{Z}^2$。令 $p\in M$ 为与拖拽起始点 $u$ 相对应的物体实体点。此时，该拖拽操作 $(u,v)$ 会引发物体形变，使得点 $p$ 移动至新位置 $q\in \mathbb{R}^3$；该位置需在重投影后尽可能接近拖拽终点 $v$，且形变过程必须遵循支配物体变形的物理规律。施加多次拖拽的作用在于设定多个此类约束条件，且这些条件必须被同时满足。由于图像中并未提供关于该物体三维几何形状或运动学特性的显式模型，模型必须通过隐式方式学习这些属性。需要注意的是，并非所有拖拽操作都具有物理合理性，尤其是当拖拽指令由用户手动给出时，其轨迹可能无法与底层三维物体的几何结构保持严格的物理一致性。因此，模型必须在保障物理合理性的前提下，尽可能精确地模拟与拖拽操作相契合的物体运动。另一方面，拖拽操作往往对物体运动的描述存在欠约束问题，这也正是采用随机预测模型而非确定性预测模型的依据。具体而言，仅通过对物体进行整体平移，便能在物理合理的层面上满足单次拖拽的要求。然而该解法对于揭示物体的动力学特性所提供的信息十分有限。相反，我们的研究重点在于在物体局部部件层面建立精细化的物理交互模型。

此类精细交互在自然数据中十分普遍——例如，拖拽抽屉把手通常会打开抽屉，而非平移整个柜体——因此原则上应能自动从原始互联网数据等来源进行学习。然而令人意外的是，我们发现实际情况并非如此。借鉴既往运动条件图像生成模型 $[16, 40, 43, 57]$ 的研究思路，最直接的途径是依托 Stable Diffusion $[51]$ 等预训练基础模型，进而修改其对图像 y 的内部表征以响应拖拽操作。该方案的优势在于，基础模型已在数十亿互联网图像上完成训练，理应具备对各类物体及其构型的充分理解能力。然而我们发现，此类方法至多仅能实现物体的整体位移，这对于我们而言缺乏实用价值。我们推测，其根本原因在于基础模型的训练数据虽然体量庞大，却不可避免地耦合了相机视角、多物体交互等多种因素，导致模型难以准确掌握不同部件级的物体构型。

## 3.2 DragAPart：架构与拖拽编码

针对第3.1节指出的挑战，我们现在介绍DragAPart，该模型利用预训练的图像生成器学习关节物体的运动先验。本模型的核心在于：在三元组 $(x,y,\mathcal{D})$ 构成的合成数据集上对运动生成器进行微调，以建模分布 $\mathbb{P}(x|y,\mathcal{D})$ 。该数据集的具体构建将于第4节详述。考虑到该数据规模远小于训练常规图像生成器所用的数据集，除数据本身外，我们还必须重点攻克泛化性难题。本节剩余部分将阐述我们的架构设计决策，旨在提升模型的泛化能力，使其既能跨越域适应真实世界图像，也能跨类别处理数据集中未包含的类别。潜在扩散架构。我们以面向图像生成的超大规模预训练扩散模型（如 Stable Diffusion (SD) [51]）为基座搭建本模型。此类模型在海量自然图像数据集（如 LAION [55]）上训练而成，具备高度的开放性。然而，此类模型的生成过程通常受文本提示词控制，而本模型的条件输入则由参考图像 $y$ 与一组拖拽操作 $\mathcal{D}$ 构成。因此，我们的目标是对该模型进行修改，使其能够以 $(y, \mathcal{D})$ 作为控制条件。

具体而言，DragAPart 采用潜在扩散模型（LDM）架构，配备由神经网络实现的编码器 $E$、解码器 $D$ 与去噪器 $\Phi$。在训练过程中，图像 $x$ 首先被映射为潜码 $z = E(x)$，并向其添加高斯噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ 以得到 $z_t = \sqrt{1 - \sigma_t^2}z + \sigma_t\epsilon$，其中 $\sigma_0, \ldots, \sigma_T$ 是从 0 单调递增至 1 的噪声调度序列。出于效率考量，潜码 $z \in R^{4 \times h \times w}$ 的分辨率 $(h, w)$ 较原图分辨率 $(H, W)$ 进行了降低。去噪模型 $\Phi$ 通过优化目标函数进行训练

$$
\min _ {\varPhi} \mathbb {E} _ {(x, y, \mathcal {D}), t, \epsilon \sim \mathcal {N} (0, 1)} \left[ \| \epsilon - \varPhi (z _ {t}, t, y, \mathcal {D}) \| _ {2} ^ {2} \right].\tag{1}
$$

![](images/2.jpg)  
Fig. 2: The Overall Pipeline of DragAPart. (a) Our model takes as input a single RGB image y and one or more drags D, and generates a second image x that reflects the effect of the drags (Sec. 3.1). (b) We propose a novel flow encoder (Sec. 3.2), which enables us to inject the motion control into the latent diffusion model at different resolutions more efficiently (The resolutions 4 and 2 are for illustrative purposes. Our model generates $256 \times 256$ images, and the first two latent blocks have resolutions 32 and 16.). (c) At inference time, our model generalizes to real data, synthesizing physically-plausible part-level dynamics.

针对网络 $\Phi$，我们采用两种扩散架构进行实验：SD 与 DiT。SD 模型为一种 UNet，其包含若干运行于不同空间分辨率（$h_{l}, w_{l}$）上的 Transformer 模块（$l = 1, 2, \ldots, L$）。该模型以经 CLIP [48] 编码的文本提示词为条件。在每个 UNet 模块 $l$ 中，自注意力层会于分辨率（$h_{l}, w_{l}$）下生成空间查询、键和值 $Q_{l}, K_{l}, V_{l} \in R^{C_{l} \times h_{l} \times w_{l}}$。为将源图像 $y$ 作为条件注入，我们遵循文献 [8, 67] 的做法，将 $y$（不添加任何噪声）输入至同一网络 $\Phi$ 中。随后，源自图像 $y$ 的键和值 $K_{l}^{y}, V_{l}^{y}$ 被用于替换待生成图像 $x$ 对应的键和值 $K_{l}, V_{l}$，从而将自注意力机制转化为加噪图像与干净参考图像 $y$ 之间的交叉注意力。为对拖拽操作集合 $\mathcal{D}$ 进行编码，我们引入拖拽编码器 $F_{l}(\mathcal{D}) \in \mathcal{R}^{C_{l} \times h_{l} \times w_{l}}$，其输出与 Transformer 模块 $l$ 分辨率相匹配的拖拽特征表示。这些特征将沿通道维度拼接至各 Transformer 模块的输入端。我们对 Transformer 层进行了修改以适配新增的输入通道，并将对应模块的模型权重进行零初始化。DiT 模型在统一的潜在分辨率下配置了多个注意力模块。针对每个模块，我们参考文献 [44]，通过逐词元 adaLN-zero 模块 [45] 注入（词元化的）拖拽编码。相关细节详见补充材料中的“拖拽编码”部分。接下来，我们对拖拽的编码 $F_{l}(\mathcal{D})$ 进行具体定义。现有研究 [65, 72] 将 $\mathcal{D}$ 表示为一张稀疏光流图像 $F(\mathcal{D}) \in \mathbb{R}^{2 \times \Omega}$，该图像除特定位置外全为零；具体而言，对于每一组拖拽操作 $(u, v) \in \mathcal{D}$，起始位置 $u$ 处存储的位移量为 $v - u$。该机制存在两方面局限。首先，Transformer 能够有效捕捉经空间编码的拖拽起点 $u$，却无法同等程度地感知终点 $v$。其次，由于所有拖拽操作均由单张光流图像共同编码，且该图像在注入 LDM Transformer 模块 $l$ 前须降采样至分辨率 $(h_{l}, w_{l})$，导致不同的拖拽信息可能发生空间重叠。例如，文献 [65, 72] 首先使用高斯滤波器对稀疏光流图像 $F$ 进行模糊处理，随后通过额外的卷积层进一步处理，最后才将信息注入至 LDM 中。正如第 5 节所述，此类设计容易导致不同拖拽信息相互混淆，并使单次拖拽效应过度扩散，进而影响超出预期范围的区域（图 5 左侧）。

为缓解这些弊端，我们引入了一种针对拖拽操作的新编码 $F_{l}$，如图2所示。首先，假设拖拽操作的最大数量为 $|D| \leq N$，并为不同的拖拽分配独立的通道，以确保它们在编码过程中互不干扰。其次，我们使用独立的通道分别对拖拽起点 $u$ 与终点 $v$ 进行编码。具体而言，对于单个拖拽 $d = (u, v)$（其中 $u = (u_{h}, u_{w})$），令 $F_{l}(u, v) \in \mathbb{R}^{2 \times h_{l} \times w_{l}}$ 为一个全为 $-1$ 的张量 $^{1}$，仅在其对应的网格坐标 $\left(\left\lfloor \frac{u_{h} \cdot h_{l}}{H} \right\rfloor, \left\lfloor \frac{u_{w} \cdot w_{l}}{W} \right\rfloor\right)$ 处赋值为：$\left(\frac{u_{h} \cdot h_{l}}{H} - \left\lfloor \frac{u_{h} \cdot h_{l}}{H} \right\rfloor, \frac{u_{w} \cdot w_{l}}{W} - \left\lfloor \frac{u_{w} \cdot w_{l}}{W} \right\rfloor\right) \in [0, 1]^{2}$ 。随后，我们将集合 $\mathcal{D}$ 中所有拖拽的编码沿通道维度进行拼接，定义为 $F_{l}(\mathcal{D}) = \bigoplus_{(u, v) \in \mathcal{D}} F_{l}(u, v) \oplus F_{l}(v, u) \in \mathbb{R}^{4N \times h \times w}$。请注意，此处我们对每个拖拽进行了两次编码，分别交换其起点与终点的顺序。$^{2}$ 若实际拖拽数量不足 $N$ 个，则直接使用 $-1$ 对该张量进行填充。第5节的实验表明，本文提出的多分辨率拖拽编码技术能够有效提升 U-Net 及基于注意力机制的潜在扩散模型（LDM）的生成质量。

## 基于域随机化的真实数据泛化

我们用于构建模型训练数据集的GAPartNet [17]（见第4节）中的大部分对象均带有合成纹理，难以有效表征真实世界物体。由于此类纹理通常在颜色维度上缺乏变化，基于这些渲染图训练的模型可能会采取“走捷径”的策略：无需隐式掌握各像素在原始图像 y 中的对应来源，便能在任意位置直接生成相同的像素值。经验表明，将如图1与图3（右）所示、为各对象部件赋予随机颜色的渲染变体纳入联合训练（该方法常被称为域随机化 [?]），可显著提升模型在真实世界图像上的性能。该训练策略的有效性已在第5节中得到验证。

## 3.4 下游应用

尽管我们的首要目标是证明图像生成器能够以部件级方式学习铰接物体的运动先验，但我们同样探讨了 DragAPart 在多项下游应用中的潜力。通过在物体部件层面进行操作，我们的方法与专注于重定位任务的已有研究 $[65, 72]$ 形成互补，能够处理与其不同的应用场景。运动部件分割。首先，DragAPart 可用于分割物体的运动部件。多项现有工作 $[2,27,63,71]$ 已利用预训练生成器进行二维分割，但其侧重点在于部件语义而非部件的可动性。我们指出，作为一种运动先验，DragAPart 可用于分割对拖拽指令产生响应的运动部件（例如，有助于预测物体的可供性）。为实现运动部件分割，我们借鉴文献 [2] 的做法，从去噪器 $\varPhi$ 的前向传播中提取内部特征。然而，文献 [2] 关注的是语义信息，仅从输入图像中提取单组特征。鉴于我们的目标是通过拖拽提示来获取发生运动部件的分割结果，我们将前向传播执行两次：一次加入拖拽条件，另一次不加入，随后计算所得特征之间的差异。该差异体现了拖拽操作在扩散模型内部表征中产生的影响。铰接物体的运动分析。接下来，我们探讨运动分析问题，即理解物体各部件运动规律的问题 $[1,15,17,25,34,39]$。为此，我们提出了一种利用 DragAPart 进行运动分析的方法。给定一个包含已预分割运动部件的三维网格 $M = M_{static} \cup M_{moving}$ 以及作用于网格 M 的三维拖拽操作，该方法的目标是输出运动类型 t 及参数 $p_{motion}^{3}$。

为使用 DragA-Part 估计部件的运动类型与参数，我们首先从随机相机 $C_k$ 渲染物体 $\mathcal{M}$ 的 $K$ 张图像 $y_{k}$。同时，将三维拖拽向量投影至像素空间 $d_{\mathrm{pixel}}^{k} \in \Omega \times \mathbb{Z}^{2}$。随后，利用 DragAPart 生成相机 $C_k$ 视角下被拖拽物体的图像 $x_{k} \sim \mathbb{P}(x_{k}|y_{k}, \{d_{\mathrm{pixel}}^{k}\})$。参照文献 [34] 的做法，我们利用生成的图像，通过最小化目标函数来估计运动参数 $(t, p_{\mathrm{motion}})$；该函数中，R 为渲染函数，T 表示依据运动估计结果对运动部件实施的变换。尽管文献 [34] 采用反向传播求解式 (2)，但我们发现基于梯度的优化易陷入局部最优，导致次优估计。鉴于搜索空间维度相对较低$^{4}$，我们直接采用网格搜索法对式 (2) 进行优化。

$$
\underset {t, p _ {\text {motion}}} {\operatorname{argmin}} \frac {1}{K} \sum_ {k = 1} ^ {K} \| R (\mathcal {M} _ {\text {static}} \cup T (\mathcal {M} _ {\text {moving}}; t, p _ {\text {motion}}), C _ {k}) - x _ {k} \| _ {2} ^ {2}\tag{2}
$$

## 4 Drag-a-Move 数据集

训练本模型的关键在于一个包含拖拽标注的合适数据集。因此，该数据集须包含一组三元组$(x,y,\mathcal{D})$，其中图像$y$表示物体的初始状态，$\mathcal{D}$为施加于$y$的拖拽操作集合，图像$x$则表示在拖拽作用下处于新状态的同一物体。此外，我们期望状态变化尽可能小，即每次拖拽仅影响物体部件的最小子集，且仍能形成物理合理的状态。

![](images/3.jpg)  
Fig. 3: Animations from the Drag-a-Move dataset. We visualize two objects with diverse articulation states: the left is rendered with the original texture and the right with each part in a single random color.

若基于真实图像构建此类数据集，则需精细拍摄处于两种不同关节状态的可动物体，并确保各次拍摄的相机位姿、光照条件与背景高度一致，随后还需手动标注或重建拖拽轨迹。幸运的是，近期关于新视角合成的研究指出，仅使用合成数据即可对生成模型进行高效微调。因此，我们选择构建合成数据集。此举使我们能够精确控制物体的关节运动与光照条件，并直接从三维模型中获取拖拽轨迹的真值标注。本数据集基于已有的三维合成数据集 GAPartNet [17]构建，该数据集在原数据集 [36,70] 的基础上引入了丰富的部件级标注信息。通过在不同关节构型下渲染这些三维资产，我们能够按需生成具备特定属性的合成数据，具体步骤如下述所示。从 GAPartNet 的全部物体中，我们筛选出至少包含一个被标注为“铰链把手（Hinge Handle）”、“滑轨抽屉（Slider Drawer）”、“铰链盖（Hinge Lid）”或“铰链门（Hinge Door）”的部件的对象，最终共选出涵盖 16 个类别的 763 个候选三维模型。详细信息请参见补充材料。
动画生成。每个物体的标注均包含其运动学树结构，其中节点表示刚体部件，边表示关节（固定或非固定）。我们的目标是针对不同部件的起始与终止状态（即拖拽操作的前后状态）进行多样化采样，其中包括仅涉及部分部件运动的场景。我们以等概率方式生成两类动画序列。第一类动画中，部分关节被固定并锁定在“闭合”或“静止”状态，其余关节则于两个极限状态间进行连续平滑过渡（例如，抽屉从完全闭合至完全拉开，见图3右侧）。第二类动画与此类似，但其固定关节被随机分配至某一状态，而活动关节则在两个随机选定的状态间进行过渡（见图3左侧）。相关细节详见补充材料。

生成拖拽数据。由于我们拥有带有关节标注的真实3D数据，可将移动部件上任意可见3D点的运动 $(p,q)\in\mathbb{R}^{3}\times\mathbb{R}^{3}$ 反投影至像素空间，从而获得拖拽向量 $(u,v)$ 。然而，这将产生类似光流场的密集拖拽集合，而我们的目标是为每个部件仅选取一个拖拽向量。为生成稀疏的拖拽子集，对于每个活动关节，我们首先在全局运动学结构中、以该关节为根节点的子树里均匀随机采样一个部件。接着，在该部件的可见表面上采样一点，采样概率与该点因父关节运动所产生的位移成正比。我们将该点的轨迹作为该活动部件的拖拽数据。该流程计算高效，使我们能够在训练过程中实时生成多样化的拖拽组合，以进一步进行数据增强。渲染。针对每个3D模型资产，我们利用SAPIEN渲染器[70]，在随机光照条件与相机视角下渲染48段关节动画，每段包含36帧。此举共计生成4000万组用于训练的独立图像对 $(x,y)$。我们还渲染了数据集的一个变体版本，其中3D模型的每个部件均被赋予随机的单色纹理（图3右侧），我们发现这对提升模型的泛化能力大有裨益（第3.3节）。

## 5 实验

我们表明，本文方法在定量与定性方面均优于现有工作，并通过消融实验验证了各项设计选择的合理性。

## 5.1 数据集与实现细节

**可动物体。** 我们在 Drag-a-Move 数据集（第 4 节）的测试集划分上评估 DragAPart，该划分包含来自 23 个训练期未见物体的 150 对图像，涵盖 10 个类别。此外，我们还在源自 Common Object in 3D (CO3D) 数据集 [50] 和 Amazon Berkeley Objects (ABO) 数据集 [11] 的真实图像上开展评估。针对此类图像，我们使用 SAM [29] 进行物体分割，并手动定义合理的拖拽操作。鉴于缺乏用于测试泛化能力的真实图像数据集，我们使用 Blender 生成了该测试集划分的第二版，并利用现成点跟踪器 $[26]$ 提取拖拽轨迹。该版本更贴近真实世界数据，因为 Blender 能生成更具真实感的图像；且相较于直接利用真值 3D 信息，跟踪器的固有误差所产生的轨迹更能代表用户的自定义拖拽操作。我们将此版本的测试集称为分布外（Out-of-Distribution, O.O.D.），原版本则称为分布内（In-Distribution, I.D.）。 **人体。** 我们在 Human3.6M 数据集 $[23]$ 上为人体任务单独训练了一个模型。参照既有研究 $[5,10]$ ，我们选用序列 S1、S5、S6、S7 和 S8 进行训练，S9 和 S11 进行测试。我们在视频序列中随机采样两帧，分别作为条件输入图像与目标图像。相应的拖拽操作通过位移显著的关键点标注路径推导得出。 **实现细节。** 本文将 SD $[51]$ 与 DiT $[44]$ 作为潜在扩散模型（LDM）架构进行评估。实现中对原始架构仅做最小幅度修改，以确保两种架构的能力对比更为准确。具体架构修改细节与训练策略详见补充材料（sup. mat.）。两者在训练方式上的一个显著差异在于：基于现有的预训练检查点 SD v1.5 $[51]$，我们对 U-Net 结构的 LDM 进行微调；而对于 DiT $[44]$，由于缺乏在互联网规模数据上训练公开的检查点，我们采用从零训练的方式。两种架构在 I.D. Drag-a-Move 数据集上的性能对比详见表 2。需要指出的是，条件式 DiT 未经预训练，这在一定程度上限制了其向真实场景的泛化能力。本节后续内容中，除非另有说明，所有结果均基于微调后的 U-Net LDM 检查点得出。

<table><tr><td rowspan="2">Method</td><td colspan="3">I.D. Drag-a-Move</td><td colspan="3">Human3.6M [23]</td></tr><tr><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td></tr><tr><td>iPoke [5]</td><td>16.79</td><td>0.883</td><td>0.150</td><td>21.43</td><td>0.856</td><td>0.258</td></tr><tr><td>DragDiffusion [57]</td><td>15.30</td><td>0.773</td><td>0.226</td><td>18.06</td><td>0.707</td><td>0.280</td></tr><tr><td>DragonDiffusion [40]</td><td>17.63</td><td>0.852</td><td>0.162</td><td>19.45</td><td>0.765</td><td>0.258</td></tr><tr><td>DragNUWA [72]</td><td>13.58</td><td>0.765</td><td>0.277</td><td>15.16</td><td>0.668</td><td>0.292</td></tr><tr><td>DragAPart (Ours)</td><td>21.38</td><td>0.925</td><td>0.066</td><td>23.82</td><td>0.870</td><td>0.091</td></tr></table>

Table 1: Quantitative Comparisons on our Drag-a-Move and Human3.6M [23].

## 5.2 与先前工作的比较

基线模型。我们将DragAPart与适用于该任务的最先进生成模型进行了全面对比：iPoke [5]、DragDiffusion [57]、DragonDiffusion [40]、DragNUWA [72] 以及 Motion Guidance [16]。针对无需训练的模型（DragDiffusion、DragonDiffusion和Motion Guidance），我们直接采用其官方代码实现。鉴于Motion Guidance专为稠密运动编辑设计，我们在对比中引入了两个版本：一个以稠密运动场作为输入，另一个则适配为仅支持稀疏拖拽操作。对于iPoke，我们使用其公开代码在Drag-a-Move数据集上进行训练，并采用了其在Human3.6M [23]数据集上发布的基础预训练权重。对于Drag-NUWA，我们直接使用其官方发布的模型权重。由于其定位为大规模开放域视频生成器，我们并未使用本数据集对其进行微调。iPoke和DragNUWA的输出为视频序列，我们在对比时统一截取其最后一帧进行评测。此外，我们还对比了一种基础基线方法InstructPix2Pix [6]。该方法在成对图像及其对应文本编辑指令的数据集上对SD [51] 进行了微调，其中文本指令由大型语言模型 [7] 生成。鉴于该方法依赖文本指令控制，我们手工设计了提示词以准确传达具体的拖拽操控意图。定量对比结果如表1所示，评测基于I.D. Drag-a-Move与Human3.6M数据集的测试集划分。在所有标准指标上（包括像素级PSNR、块级SSIM及特征级LPIPS），DragAPart均显著优于现有最先进方法。这些对比对象涵盖iPoke [5]（其与DragAPart采用了完全一致的实验设置进行训练）以及DragNUWA。后者虽为具备运动控制能力的大型预训练生成模型，但其核心侧重于物体的整体移动，难以模拟由局部部件交互所引发的形变与运动。定量对比中排除了InstructPix2Pix与Motion Guidance。前者因需为测试集中每幅图像单独定制文本指令而不可行；后者因单样本推理耗时约一小时，无法在全量测试集上高效运行。

![](images/4.jpg)  
Fig. 4: Qualitative Comparisons on real images from the ABO [11] dataset with manually defined drags (a-c) and the Human3.6M [23] dataset (d) and a rendered image from our Drag-a-Move test split (e). The images generated by our model are more realistic and capture nuanced part-level dynamics.

图4展示了定性比较结果。尽管我们已尽力尝试，InstructPix2Pix 始终无法使物体发生显著形变，这也促使我们转向使用拖拽操作而非语言文本作为条件控制。基于稳定扩散（Stable Diffusion）[51]隐空间特征构建的方法（DragDiffusion、DragonDiffusion、Motion Guidance）倾向于将控制点的表观特征直接复制到目标点，而无法带动整个部件同步移动（a-d3, e4）。对于 DragDiffusion 和 DragNUWA，物体仅是被重新缩放（a2, b2, c4）或重新定位（a4, c2），而非执行部件级运动。对于 Motion Guidance，即使输入了稠密运动场（e4），其仍难以较好地保持主体的身份特征（a-b5, e4）。相比之下，得益于数据驱动的学习范式，本模型能够生成既忠实保留主体特征、又呈现符合物理规律运动的图像。应用于人体场景（d）时，与 iPoke（d1）不同，本方法生成的结果最贴近真实参考图像，且未改变人物身份特征。真实数据的定性结果。图6展示了由本模型生成的真实图像示例，该模型能够（a）保留细粒度纹理细节，（b）生成合理的阴影效果，（c）处理纤细结构，（d）组合多部件运动，（e）“想象”出物体的内部结构，以及（f）对训练阶段未见过的类别实现泛化。更多结果详见补充材料。

<table><tr><td rowspan="2">Flow Encoding</td><td colspan="3">DiT [44]</td><td colspan="3">SD [51, 52]</td></tr><tr><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td></tr><tr><td>Conv. Input Only</td><td>19.56</td><td>0.910</td><td>0.095</td><td>19.97</td><td>0.914</td><td>0.077</td></tr><tr><td>Conv. Every Block</td><td>20.58</td><td>0.922</td><td>0.078</td><td>21.10</td><td>0.925</td><td>0.067</td></tr><tr><td>Multi-Res. Enc. Every Block</td><td>21.11</td><td>0.925</td><td>0.074</td><td>21.38</td><td>0.925</td><td>0.066</td></tr></table>

Table 2: Ablations on Architecture and Flow Encoding. The flow encoding we proposed in Sec. 3.2, when injected into every LDM block at different resolutions, enhances the model's performance, regardless of the underlying LDM architecture.

<table><tr><td rowspan="2">Training Data</td><td colspan="3">I.D. Drag-a-Move</td><td colspan="3">O.O.D. Drag-a-Move</td></tr><tr><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td></tr><tr><td>w/o Domain Random.</td><td>21.38</td><td>0.925</td><td>0.066</td><td>18.03</td><td>0.897</td><td>0.104</td></tr><tr><td>w/ Domain Random.</td><td>21.82</td><td>0.928</td><td>0.066</td><td>19.74</td><td>0.920</td><td>0.083</td></tr></table>

Table 3: Ablations on Domain Randomization. Training jointly on the random texture renderings (Sec. 3.3) bridges the gap between in-domain performance and out-of-distribution robustness.

![](images/5.jpg)  
Fig. 5: Qualitative Ablations. The visual results are consistent with the numerical ones in Tabs. 2 and 3 and validate our design choices.

## 5.3 消融分析与局限性

本文针对DragAPart的两个核心组件开展了消融实验，分别探讨多分辨率流编码（Sec. 3.2）与基于随机纹理的训练策略（Sec. 3.3）。如Tab. 2所示，仅通过输入层注入拖拽条件控制是不足的（见Tab. 2中“Input Only”设置）。正如既往工作[65,72]所指出的，在每一个LDM模块中注入此类运动条件控制至关重要。与采用卷积网络相比，本文的多分辨率拖拽编码能更有效地强化不同部件运动间的解耦（Fig. 5 left）。该方法在性能上超越现有基线，且该提升可泛化至两种LDM架构（Tab. 2）。同时需指出，我们的域随机化策略（Sec. 3.3）同样不可或缺。若未在随机纹理渲染数据上进行训练，模型在分布外数据上的性能将显著下滑（Tab. 3），且对未见类别的泛化能力也会大幅减弱（Fig. 5 right）。局限性。当前方法尚未显式约束同一物体在不同视角及拖拽操作下生成结果的一致性。此外，我们为日常物品与人像分别训练了独立模型。未来若能构建单一模型以覆盖所有动态目标，将有助于我们获取通用的运动先验表示。

![](images/6.jpg)

![](images/7.jpg)

![](images/8.jpg)  
Fig. 6: Qualitative Results on Real Data. Trained only on synthetic renderings, DragAPart shows excellent generalizability to both real images and novel categories.

![](images/9.jpg)  
Fig. 7: DragAPart provides a useful motion model for applications, including motion analysis for articulated objects (left) and moving part segmentation (right).

## 5.4 应用结果

图7（左）展示了两项运动分析结果，在此我们准确还原了由拖拽操作所设定的运动类型与参数。这也表明我们的DragAPart模型在不同视角下具有相对稳定的一致性。图7（右）展示了DragAPart的隐式部件级理解能力可用于生成运动部件的粗略分割。值得注意的是，该分割结果忠实地反映了输入的拖拽指令。在补充材料中，我们在I.D. Drag-a-Move数据集（已提供真实标注掩码）上，将本方法与基于CLIP [48]、DINO [9,42] 及SD [51] 的基线方法就分割质量进行了定量对比。

## 6 结论

本文提出了 DragAPart，一种以拖拽操作为部件级动态交互接口的图像生成模型。借助我们提供的少量合成数据及域随机化技术，DragAPart 能够将拖拽指令解析为与底层物体的细粒度部件级交互，并据此作出响应。得益于全新的拖拽编码器，我们在该任务上取得了优于现有方法的性能。该模型在真实场景图像与新类别数据上均表现出优异的泛化能力。此外，我们还展示了 DragAPart 所提供的运动先验的若干应用场景。致谢：感谢 Minghao Chen、Junyu Xie 和 Laurynas Karazija 富有启发性的讨论，以及东芝公司、ERC-CoG UNION 101001212 和 EPSRC SYN3D EP/Z001811/1 等资助方的支持。

## References

1. Abbatematteo, B., Tellex, S., Konidaris, G.D.: Learning to generalize kinematic models to novel objects. In: CoRL (2019)

2. Baranchuk, D., Voynov, A., Rubachev, I., Khrulkov, V., Babenko, A.: Label-efficient semantic segmentation with diffusion models. In: ICLR (2021)

3. Betker, J., Goh, G., Jing, L., Brooks, T., Wang, J., Li, L., Ouyang, L., Zhuang, J., Lee, J., Guo, Y., et al.: Improving image generation with better captions. Tech. rep., OpenAI (2023), https://cdn.openai.com/papers/dall-e-3.pdf

4. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., Levi, Y., English, Z., Voleti, V., Letts, A., et al.: Stable video diffusion: Scaling latent video diffusion models to large datasets. arXiv preprint arXiv:2311.15127 (2023)

5. Blattmann, A., Milbich, T., Dorkenwald, M., Ommer, B.: iPOKE: Poking a still image for controlled stochastic video synthesis. In: ICCV (2021)

6. Brooks, T., Holynski, A., Efros, A.A.: Instructpix2pix: Learning to follow image editing instructions. In: CVPR (2023)

7. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J.D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al.: Language models are few-shot learners. In: NeurIPS (2020)

8. Cao, M., Wang, X., Qi, Z., Shan, Y., Qie, X., Zheng, Y.: Masactrl: Tuning-free mutual self-attention control for consistent image synthesis and editing. In: ICCV (2023)

9. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., Joulin, A.: Emerging properties in self-supervised vision transformers. In: ICCV (2021)

10. Chen, T.S., Lin, C.H., Tseng, H.Y., Lin, T.Y., Yang, M.H.: Motion-conditioned diffusion model for controllable video synthesis. arXiv preprint arXiv:2304.14404 (2023)

11. Collins, J., Goel, S., Deng, K., Luthra, A., Xu, L., Gundogdu, E., Zhang, X., Yago Vicente, T.F., Dideriksen, T., Arora, H., Guillaumin, M., Malik, J.: Abo: Dataset and benchmarks for real-world 3d object understanding. In: CVPR (2022)

12. Davtyan, A., Favaro, P.: Learn the force we can: Enabling sparse motion control in multi-object video generation. In: AAAI (2024)

13. Deitke, M., Liu, R., Wallingford, M., Ngo, H., Michel, O., Kusupati, A., Fan, A., Laforte, C., Voleti, V., Gadre, S.Y., VanderBilt, E., Kembhavi, A., Vondrick, C., Gkioxari, G., Ehsani, K., Schmidt, L., Farhadi, A.: Objaverse-XL: A universe of 10M+ 3D objects. In: NeurIPS (2023)

14. Deitke, M., Schwenk, D., Salvador, J., Weihs, L., Michel, O., VanderBilt, E., Schmidt, L., Ehsani, K., Kembhavi, A., Farhadi, A.: Objaverse: A universe of annotated 3d objects. In: CVPR (2023)

15. Gadre, S.Y., Ehsani, K., Song, S.: Act the part: Learning interaction strategies for articulated object part discovery. In: ICCV (2021)

16. Geng, D., Owens, A.: Motion guidance: Diffusion-based image editing with differentiable motion estimators. In: ICLR (2024)

17. Geng, H., Xu, H., Zhao, C., Xu, C., Yi, L., Huang, S., Wang, H.: Gapartnet: Cross-category domain-generalizable object perception and manipulation via generalizable and actionable parts. In: CVPR (2023)

18. Girdhar, R., Singh, M., Brown, A., Duval, Q., Azadi, S., Rambhatla, S.S., Shah, A., Yin, X., Parikh, D., Misra, I.: Emu video: Factorizing text-to-video generation by explicit image conditioning. arXiv preprint arXiv:2311.10709 (2023)

19. Guo, Y., Yang, C., Rao, A., Liang, Z., Wang, Y., Qiao, Y., Agrawala, M., Lin, D., Dai, B.: Animatediff: Animate your personalized text-to-image diffusion models without specific tuning. In: ICLR (2024)

20. Ho, J., Chan, W., Saharia, C., Whang, J., Gao, R., Gritsenko, A., Kingma, D.P., Poole, B., Norouzi, M., Fleet, D.J., et al.: Imagen video: High definition video generation with diffusion models. arXiv preprint arXiv:2210.02303 (2022)

21. Ho, J., Jain, A., Abbeel, P.: Denoising diffusion probabilistic models. In: NeurIPS (2020)

22. Hu, M., Zheng, J., Liu, D., Zheng, C., Wang, C., Tao, D., Cham, T.J.: Cocktail: Mixing multi-modality control for text-conditional image generation. In: NeurIPS (2023)

23. Ionescu, C., Papava, D., Olaru, V., Sminchisescu, C.: Human3.6m: Large scale datasets and predictive methods for 3d human sensing in natural environments. PAMI (2014)

24. Jakab, T., Li, R., Wu, S., Rupprecht, C., Vedaldi, A.: Farm3D: Learning articulated 3d animals by distilling 2d diffusion. In: 3DV (2024)

25. Jiang, Z., Hsu, C.C., Zhu, Y.: Ditto: Building digital twins of articulated objects from interaction. In: CVPR (2022)

26. Karaev, N., Rocco, I., Graham, B., Neverova, N., Vedaldi, A., Rupprecht, C.: Cotracker: It is better to track together. arXiv preprint arXiv:2307.07635 (2023)

27. Karazija, L., Laina, I., Vedaldi, A., Rupprecht, C.: Diffusion models for zero-shot open-vocabulary segmentation. arXiv preprint arXiv:2306.09316 (2023)

28. Karras, T., Laine, S., Aila, T.: A style-based generator architecture for generative adversarial networks. In: CVPR (2019)

29. Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., Xiao, T., Whitehead, S., Berg, A.C., Lo, W.Y., Dollar, P., Girshick, R.: Segment anything. In: ICCV (2023)

30. Lei, J., Deng, C., Shen, B., Guibas, L., Daniilidis, K.: Nap: Neural 3d articulation prior. In: NeurIPS (2023)

31. Li, J., Tan, H., Zhang, K., Xu, Z., Luan, F., Xu, Y., Hong, Y., Sunkavalli, K., Shakhnarovich, G., Bi, S.: Instant3D: Fast text-to-3D with sparse-view generation and large reconstruction model. In: ICLR (2024)

32. Li, Z., Tucker, R., Snavely, N., Holynski, A.: Generative image dynamics. arXiv preprint arXiv:2309.07906 (2023)

33. Li, Z., Litvak, D., Li, R., Zhang, Y., Jakab, T., Rupprecht, C., Wu, S., Vedaldi, A., Wu, J.: Learning the 3d fauna of the web. In: CVPR (2024)

34. Liu, J., Mahdavi-Amiri, A., Savva, M.: Paris: Part-level reconstruction and motion analysis for articulated objects. In: ICCV (2023)

35. Liu, J., Tam, H.I.I., Mahdavi-Amiri, A., Savva, M.: CAGE: controllable articulation generation. In: CVPR (2024)

36. Liu, L., Xu, W., Fu, H., Qian, S., Yu, Q., Han, Y., Lu, C.: AKB-48: A real-world articulated object knowledge base. In: CVPR (2022)

37. Liu, R., Wu, R., Hoorick, B.V., Tokmakov, P., Zakharov, S., Vondrick, C.: Zero-1-to-3: Zero-shot one image to 3d object. In: ICCV (2023)

38. Loper, M., Mahmood, N., Romero, J., Pons-Moll, G., Black, M.J.: SMPL: a skinned multi-person linear model. In: ACM TOG (2015)

39. Mo, K., Guibas, L.J., Mukadam, M., Gupta, A.K., Tulsiani, S.: Where2act: From pixels to actions for articulated 3d objects. In: ICCV (2021)

40. Mou, C., Wang, X., Song, J., Shan, Y., Zhang, J.: Dragondiffusion: Enabling drag-style manipulation on diffusion models. In: ICLR (2024)

41. OpenAI: Gpt-4 technical report. arXiv preprint arXiv:2303.08774 (2023)

42. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., et al.: Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193 (2023)

43. Pan, X., Tewari, A., Leimkühler, T., Liu, L., Meka, A., Theobalt, C.: Drag your gan: Interactive point-based manipulation on the generative image manifold. In: ACM SIGGRAPH (2023)

44. Peebles, W., Xie, S.: Scalable diffusion models with transformers. In: ICCV (2023)

45. Perez, E., Strub, F., De Vries, H., Dumoulin, V., Courville, A.: Film: Visual reasoning with a general conditioning layer. In: AAAI (2018)

46. von Platen, P., Patil, S., Lozhkov, A., Cuenca, P., Lambert, N., Rasul, K., Davaadorj, M., Wolf, T.: Diffusers: State-of-the-art diffusion models. https://github.com/huggingface/diffusers (2022)

47. Poole, B., Jain, A., Barron, J.T., Mildenhall, B.: DreamFusion: Text-to-3d using 2d diffusion. In: ICLR (2023)

48. Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models from natural language supervision. In: ICML (2021)

49. Ramesh, A., Pavlov, M., Goh, G., Gray, S., Voss, C., Radford, A., Chen, M., Sutskever, I.: Zero-shot text-to-image generation. In: ICML (2021)

50. Reizenstein, J., Shapovalov, R., Henzler, P., Sbordone, L., Labatut, P., Novotny, D.: Common objects in 3d: Large-scale learning and evaluation of real-life 3d category reconstruction. In: ICCV (2021)

51. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B.: High-resolution image synthesis with latent diffusion models. In: CVPR (2022)

52. Ronneberger, O., Fischer, P., Brox, T.: U-net: Convolutional networks for biomedical image segmentation. In: MICCAI (2015)

53. Ruiz, N., Li, Y., Jampani, V., Pritch, Y., Rubinstein, M., Aberman, K.: Dreambooth: Fine tuning text-to-image diffusion models for subject-driven generation. In: CVPR (2023)

54. Saharia, C., Chan, W., Saxena, S., Li, L., Whang, J., Denton, E.L., Ghasemipour, K., Gontijo Lopes, R., Karagol Ayan, B., Salimans, T., et al.: Photorealistic text-to-image diffusion models with deep language understanding. In: NeurIPS (2022)

55. Schuhmann, C., Beaumont, R., Vencu, R., Gordon, C., Wightman, R., Cherti, M., Coombes, T., Katta, A., Mullis, C., Wortsman, M., et al.: Laion-5b: An open large-scale dataset for training next generation image-text models. In: NeurIPS (2022)

56. Shi, Y., Wang, P., Ye, J., Long, M., Li, K., Yang, X.: MVDream: Multi-view diffusion for 3D generation. In: ICLR (2024)

57. Shi, Y., Xue, C., Pan, J., Zhang, W., Tan, V.Y., Bai, S.: Dragdiffusion: Harnessing diffusion models for interactive point-based image editing. In: CVPR (2024)

58. Singer, U., Polyak, A., Hayes, T., Yin, X., An, J., Zhang, S., Hu, Q., Yang, H., Ashual, O., Gafni, O., Parikh, D., Gupta, S., Taigman, Y.: Make-a-video: Text-to-video generation without text-video data. In: ICLR (2022)

59. Song, Y., Ermon, S.: Generative modeling by estimating gradients of the data distribution. In: NeurIPS (2019)

60. Song, Y., Sohl-Dickstein, J., Kingma, D.P., Kumar, A., Ermon, S., Poole, B.: Score-based generative modeling through stochastic differential equations. In: ICLR (2021)

61. Teng, Y., Xie, E., Wu, Y., Han, H., Li, Z., Liu, X.: Drag-a-video: Non-rigid video editing with point-based interaction. arXiv preprint arXiv:2312.02936 (2023)

62. Tevet, G., Raab, S., Gordon, B., Shafir, Y., Cohen-or, D., Bermano, A.H.: Human motion diffusion model. In: ICLR (2022)

63. Tian, J., Aggarwal, L., Colaco, A., Kira, Z., Gonzalez-Franco, M.: Diffuse, attend, and segment: Unsupervised zero-shot segmentation using stable diffusion. arXiv preprint arXiv:2308.12469 (2023)

64. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł., Polosukhin, I.: Attention is all you need. In: NeurIPS (2017)

65. Wang, Z., Yuan, Z., Wang, X., Chen, T., Xia, M., Luo, P., Shan, Y.: Motionctrl: A unified and flexible motion controller for video generation. arXiv preprint arXiv:2312.03641 (2023)

66. Watson, D., Chan, W., Brualla, R.M., Ho, J., Tagliasacchi, A., Norouzi, M.: Novel view synthesis with diffusion models. In: ICLR (2023)

67. Weng, H., Yang, T., Wang, J., Li, Y., Zhang, T., Chen, C., Zhang, L.: Consistent123: Improve consistency for one image to 3d object synthesis. arXiv preprint arXiv:2310.08092 (2023)

68. Wu, S., Jakab, T., Rupprecht, C., Vedaldi, A.: DOVE: Learning deformable 3d objects by watching videos. IJCV (2023)

69. Wu, S., Li, R., Jakab, T., Rupprecht, C., Vedaldi, A.: Magicpony: Learning articulated 3d animals in the wild. In: CVPR (2023)

70. Xiang, F., Qin, Y., Mo, K., Xia, Y., Zhu, H., Liu, F., Liu, M., Jiang, H., Yuan, Y., Wang, H., Yi, L., Chang, A.X., Guibas, L.J., Su, H.: SAPIEN: A simulated part-based interactive environment. In: CVPR (2020)

71. Xu, J., Liu, S., Vahdat, A., Byeon, W., Wang, X., De Mello, S.: Open-vocabulary panoptic segmentation with text-to-image diffusion models. In: CVPR (2023)

72. Yin, S., Wu, C., Liang, J., Shi, J., Li, H., Ming, G., Duan, N.: Dragnuwa: Fine-grained control in video generation by integrating text, image, and trajectory. arXiv preprint arXiv:2308.08089 (2023)

73. Zhang, L., Rao, A., Agrawala, M.: Adding conditional control to text-to-image diffusion models. In: ICCV (2023)

74. Zheng, C., Vedaldi, A.: Free3d: Consistent novel view synthesis without 3d representation. In: CVPR (2024)

75. Zuffi, S., Kanazawa, A., Jacobs, D.W., Black, M.J.: 3D menagerie: Modeling the 3D shape and pose of animals. In: CVPR (2017)

## A Additional Details

## A.1 Implementation Details

Here, we provide further architectural components in our implementation. This is an extension of Sec. 3.2.

Injecting the Drag Encoding into DiT. Recall that our flow encoder $F_{l}$ produces an encoding of the drags D at the latent resolution of DiT, i.e., $F_{l}(\mathcal{D}) \in \mathbb{R}^{C_{l} \times h \times w}$ . To inject this encoding to each DiT layer, the first step is to patchify $F_{l}(\mathcal{D})$ into a sequence of tokens, in line with how the noised latent is patchified. Then, we regress another set of token-wise scale and shift parameters $\alpha, \gamma$ , and $\beta$ to add on top of those regressed from the diffusion time step.

Injecting Global Image Control. Following the text-to-image diffusion model, we also inject additional image control into the network by using the CLIP encoding of the input image y, which provides global information. Specifically, we leverage a pre-trained CLIP ViT/L-14 model to extract [CLS] tokens from every layer (25 in total) and train 25 separate linear layers on top of the features. The transformed features are then aggregated with average pooling and passed into another linear layer that produces the final image features. These features are subsequently injected into the SD UNet by replacing the CLIP textual encoding, or into DiT by replacing the class label (as in our case there are neither text prompts nor class labels).

## A.2 Experiment Details

Training Details. Our model was trained on $4 \times$ NVIDIA A40 GPUs with batch size $4 \times 32$ and learning rate $10^{-5}$ for 150,000 iterations using AdamW optimizer. For the last 50,000 iterations, we sample with probability 20% random texture renderings and 80% regular renderings in a batch. For each batch item, we also zero out the drags D 10% of the time to enable classifier-free guidance.

Inference Details. All our samples are generated using 50 denoising steps with classifier-free guidance weight 5. Generating an image roughly takes 2 seconds on a single NVIDIA A40 GPU.

Evaluation Details. For quantitative evaluations, we compute all metrics (PSNR, SSIM and LPIPS) at resolution $256 \times 256$ . However, DragNUWA operates on a different aspect ratio (i.e., $576 \times 320$ ). For a fair comparison, we first pad the square input image y along the horizontal axis to the correct aspect ratio and resize it to $576 \times 320$ , and then remove the padding of the generated last frame and resize it to $256 \times 256$ for evaluation. For methods that require a textual prompt (DragDiffusion, DragonDiffusion), we used “a rendering of a [category]” wherein [category] is obtained from GAPartNet’s categorization. For InstructPix2Pix, we generated the best possible results with the following prompts: “pull the two drawers fully open” (Fig. 4a1), “turn the bucket handle down to the left” (Fig. 4b1), “pull the drawer directly beneath the table surface outward" (Fig. 4c1), and "make every movable component articulate to its open position" (Fig. 4e1).

## A.3 Drag-a-Move Dataset Details

Here, we provide further details on the construction of our Drag-a-Move dataset. This is an extension of Sec. 4.

Motivation Behind the Selection Criteria for 3D Models. In GAPartNet [17], some object components exhibit minimal or no movement, such as the keys on a remote or the handle on a teapot, which are not useful for our objectives. Heuristically, we find parts that are annotated with “Hinge Handle”, “Slider Drawer”, “Hinge Lid” or “Hinge Door” display substantial motion. Hence, we discard objects that lack a minimum of one part annotated with these four kinematic types.

Formulation of Asset Animation. For each part i, we define an articulation state $A \in [0,1]$ , where A = 0 means fully closed and A = 1 means fully open. Because parts are essentially independent $^{5}$ , we can sample any combination of states for the parts. We construct the data by creating short “animations” consisting of $N + 1 = 36$ frames. For each animation, we start by first sampling a random subset s of parts that move during the animation, whereas the rest are stationary. Then, we generate two types of animations, selected with probability p = 0.5. For the first kind, the stationary parts $\bar{s}$ are fully closed, whereas the moving parts s transition from fully closed to fully open, linearly. For the second kind, each stationary part $i \in \bar{s}$ is set to a randomly sampled state $c_{i}$ , whereas each moving part $i \in s$ transitions from a random starting state $a_{i}$ to a random ending state $b_{i}$ . Formally, the articulation state $A_{in}$ of moving part i at time $n \in \{0, \ldots, N\}$ is given by:

$$
A _ {i n} = \left\{ \begin{array}{l l} \frac {n}{N} \mathbb {1} _ {\{i \in s \}} & \text {if the animation is of type 1} \\ c _ {i} \mathbb {1} _ {\{i \notin s \}} + \frac {(N - n) a _ {i} + n b _ {i}}{N} \mathbb {1} _ {\{i \in s \}} & \text {if the animation is of type 2} \end{array} \right.\tag{3}
$$

where $a_{i}\sim U(0,\frac{1}{4}),b_{i}\sim U(\frac{3}{4},1)$ and $c_{i}\sim U(0,1)$ .

While in this formulation, each animation only contains parts opening, during training we randomly sample two frames, one as the reference image and the other as the ground truth image to be noised, irrespective of the order.

## A.4 Details on Drag-Driven Moving Part Segmentation

Feature Extraction. Following existing works on semantic segmentation using image generative models, the first step is to extract the diffusion model's internal features. Recall that at inference time, the model takes an image y (to be segmented) and drags D as input and generates another image $x \sim \mathbb{P}(x|y, \mathcal{D})$

from pure Gaussian noise. Formally, given an input image-drags pair $(y, \mathcal{D})$ , we first sample a noisy latent $z_{t}$ at time step t as:

$$
z _ {t} = \sqrt {1 - \sigma_ {t} ^ {2}} z + \sigma_ {t} \epsilon\tag{4}
$$

where $z = E(y)$ is the latent code of y and $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ is the added noise. We encode D using our proposed flow encoder $F_{l}$ and extract the diffusion internal features $f_{l}$ for the pair $(y, \mathcal{D})$ by feeding it into the UNet at block l:

$$
f _ {l} = \mathrm{UNet} (z _ {t}, F _ {l} (\mathcal {D})) - \mathrm{UNet} (z _ {t}, F _ {l} (\phi)).\tag{5}
$$

where $\phi$ represents no drags. Note we compute the feature difference here to better reflect the effect of the drags.

In our implementation, the drag conditions are injected into the self-attention layer of each UNet block. Empirically, we find using the output of the self-attention layer instead of the whole UNet block, provides better segmentation results. Following previous works $[2,71]$ , we resize the features at each block l to the image resolution and concatenate them to create a feature pyramid.

Clustering. We perform K-means clustering on the feature pyramid to group the object's foreground pixels. We then obtain the segmentation by using the clusters to which the drag tails are associated.

We treat the time step t used for feature extraction and the number of clusters $N_{c}$ as hyperparameters. An analysis of their effect is given in Appendix B.3.

## B Additional Results

## B.1 Additional Qualitative Results

Additional results on a variety of categories can be found in Fig. C. In instances where the conditional image features a complex, real-world background, the model adeptly “fills in” the occluded background details. This is notable given that its training exclusively utilizes images with white backgrounds. This capability is largely thanks to the strong priors of the pre-trained SD model.

## B.2 Failure Cases

We show typical failure cases of our model in Fig. A. Notably, the model's limitations, potentially attributed to the limited scale of the training data, manifest in several ways: it may i) incorrectly recognize different motion parts of an object (left); ii) unrealistically distort an object from an unseen category (middle); or iii) occasionally create images that lack physical plausibility (right).

![](images/10.jpg)  
Fig. A: Failure Cases. While our model is capable of generating images of complex part-level dynamics, it occasionally produces physically implausible samples.

<table><tr><td rowspan="2"># of Clusters $N_c$ </td><td colspan="5">DragAPart Features</td><td colspan="3">Baseline Features</td></tr><tr><td>t=0</td><td>t=200</td><td>t=500</td><td>t=800</td><td>t=999</td><td>CLIP</td><td>DINO</td><td>SD</td></tr><tr><td>2</td><td>22.79</td><td>22.71</td><td>21.72</td><td>23.32</td><td>23.39</td><td>13.89</td><td>21.24</td><td>14.47</td></tr><tr><td>3</td><td>26.84</td><td>27.22</td><td>26.94</td><td>26.42</td><td>25.81</td><td>14.00</td><td>24.13</td><td>14.38</td></tr><tr><td>4</td><td>26.06</td><td>27.29</td><td>26.45</td><td>26.62</td><td>26.40</td><td>14.49</td><td>24.16</td><td>14.68</td></tr><tr><td>5</td><td>25.73</td><td>25.48</td><td>25.21</td><td>26.02</td><td>26.10</td><td>13.55</td><td>24.58</td><td>14.62</td></tr></table>

Table A: Quantitative Evaluation of Drag-Driven Moving Part Segmentation. Clustering of our DragAPart features yields the best (i.e., highest) mIoU, and is relatively robust across different hyperparameter settings.

![](images/11.jpg)  
Fig. B: Visualization of Image Features. Notably, the features extracted through our DragAPart are smooth and exhibit part-level information.

## B.3 Quantitative Comparisons of Moving Part Segmentation

We assess our proposed moving part segmentation approach on the test split of Drag-a-Move, where part-level segmentation is annotated so the ground-truth masks are available. In Tab. A, we provide the average mask Intersection over Union (mIoU) obtained using our method and baselines of clustering alternative CLIP [48], DINO [9,42] and SD $^{6}$ [51] features. We also visualize the corresponding features (transformed through principal component analysis on foreground pixels to 3 channels as RGB values) in Fig. B. The results underscore that the features extracted through our DragAPart demonstrate better part-level information.

![](images/12.jpg)  
Fig. C: Additional Qualitative Results.