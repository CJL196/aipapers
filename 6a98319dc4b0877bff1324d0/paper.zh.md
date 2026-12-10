# BoxCtrl：面向几何图像编辑的三维感知视觉提示

FEIFEI WANG，中国香港城市大学；SHIYUAN YANG，中国香港城市大学；XIAOYU LI，中国腾讯公司；JING LIAO$^{*}$，中国香港城市大学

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

随着基于指令的编辑模型与多模态大语言模型的不断演进，多样化的图像编辑任务已成为可能。然而，实现精确且一致的几何图像编辑（如在三维空间中进行平移、缩放与旋转）仍是一项重大挑战。本文提出BoxCtrl，一种三维感知视觉提示框架。与纯文本或粗粒度二维引导方法不同，该方法将投影至二维图像上的高信息量RGB三维边界框作为视觉提示输入。每个边界框的三个正交面分别涂刷不同的RGB颜色，从而同步编码位置、尺寸与朝向信息，提供紧凑直观的上下文内视觉示例。BoxCtrl的成功关键在于此类精心设计的边界框，其有效实现了几何控制与外观控制的解耦。该设计使模型能够在潜在空间中学到同色面片之间的一致性对应关系，进而精准把握几何变换意图，生成高精度的编辑结果。我们采用两阶段训练范式：先进行监督微调（SFT），随后开展强化学习（RL）。为缓解配对数据稀缺问题，我们构建了大规模合成数据集用于SFT阶段，赋予模型基础的图像编辑能力。为弥合合成域到真实域的域偏移，我们引入基于无配对真实数据驱动的在线强化学习阶段。在综合评估几何精度与视觉保真度的奖励函数引导下，SFT-RL策略在保持照片级真实感的同时，大幅提升了几何变换的精确度。大量实验表明，BoxCtrl在平移、旋转、缩放与复合编辑任务上均展现出最先进的性能。开源代码已发布在：https://github.com/beaglew/BoxCtrl。CCS概念：• 计算方法 → 图像操作。附加关键词：可控图像生成，图像编辑

## 1 引言

随着基于指令的图像编辑模型与多模态大语言模型的快速发展，利用文本提示控制图像编辑的方法已得到充分探索。然而，文本描述固有的模糊性使其更适用于粗粒度编辑任务。对于需要精确空间控制的几何编辑任务（如目标平移、缩放或旋转），仅依靠文本引导往往难以实现精确操控；即便是使用FLUX.1 Kontext [Labs et al. 2025]或Qwen-Image-Edit [Wu et al. 2025]等最先进的模型，亦难以克服这一局限。

与文本条件相比，视觉条件更加直观，并能实现更精细的控制。因此，涌现出大量探索用于几何图像编辑的视觉提示的工作[Alzayer et al. 2025; Chen et al. 2025; Cheng et al. 2025; Li et al. 2025; Yenphraphai et al. 2024; Zhu et al. 2025]。根据视觉引导类型的不同，我们将这些方法分为2D引导方法与3D引导方法。2D引导方法[Alzayer et al. 2025; Li et al. 2025; Pandey et al. 2024; Sajnani et al. 2025; Zhu et al. 2025]通常采用控制点、边界框或斑点等表示形式作为条件。2D引导方式更为直接且用户友好，但在编辑能力上存在先天局限。当处理3D空间中的大幅几何变换（例如显著的3D旋转）时，此类方法往往难以维持结构一致性，从而导致扭曲或不合理的编辑结果。另一方面，3D引导方法[Chen et al. 2025; Cheng et al. 2025; Yenphraphai et al. 2024]以3D模型作为编辑代理。它们通常需先重建物体的3D模型，在3D空间中进行编辑，再将结果投影回2D平面作为图像生成的条件。尽管该方法能支持多样化的几何编辑，但获取高精度3D模型极具挑战。此外，直接操作3D资产要求极高的专业技能，这种对3D软件先验知识的依赖为非专业用户构筑了显著的入门壁垒。为突破现有方法的局限，我们提出一种统一框架下的3D感知视觉提示方法，以实现精确高效的几何图像编辑。我们以3D边界框作为基础表示，因其能自然地表征物体在3D空间中的位置与尺度。然而，传统的3D边界框多以线条勾勒或单色填充，仅蕴含位置与尺度信息，无法表达朝向。为此，我们提出RGB 3D边界框表示法，将立方体的三个正交面分别赋予不同颜色，从而清晰指示物体的位置、尺度与朝向（如图1所示）。我们选用FLUX.1-Kontext-dev作为基础模型，归功于其卓越的生成能力。然而，现有图像扩散模型在3D空间中的精确可控性尚显不足。此外，针对几何图像编辑的带有准确标注的配对数据集也极度匮乏。针对此问题，我们构建了一个涵盖多样化场景、物体类别及几何变换参数的大规模合成数据集。对于每一组训练配对样本，背景与相机视角均保持固定，前景物体则进行随机的平移、旋转或缩放操作。渲染过程中会同步记录精确的几何编辑参数。该数据集便于规模化扩展，可支撑广泛的训练场景，有效弥补了现有资源在精确监督式几何编辑训练方面的空白。依托我们提出的视觉提示机制与精心构建的大规模配对合成数据集，我们可顺利执行监督微调（SFT），赋予模型基础的几何编辑能力。然而，仅依赖SFT会导致泛化能力受限，原因在于合成训练数据与现实图像之间固有的域差异。

为弥补这一不足，我们采用在线强化学习（RL）方法 DiffusionNFT [Zheng et al. 2026]，显式优化模型以显著提升其几何精度。该策略使我们能够融入真实场景的训练数据，且无需依赖成对的真实标注数据。强化学习的成功高度依赖于鲁棒奖励函数的设计，该函数作为掌控模型最终性能的关键信号。实现高效的几何编辑需兼顾双重目标：既要精确遵循指定编辑指令，又要保持图像的视觉保真度。为平衡上述目标，我们设计了综合性的联合几何奖励函数，高效引导模型向高编辑精度优化。具体而言，我们借助 Grounding DINO [Liu et al. 2024] 检测编辑对象的位置与尺寸以评估平移和缩放精度，采用 OrientAnything V2 [Wang et al. 2025] 度量编辑对象的旋转精度，并引入 CLIP-I [Radford et al. 2021] 保障全局视觉保真度。通过将精心设计的奖励函数应用于扩散采样过程进行优化，我们显著提升了模型对几何指令的遵循程度，在维持高图像质量的同时实现了更优的控制精度。为验证所提方法的有效性，我们构建了涵盖合成与现实场景的测试集，并制定了综合评估指标以量化几何编辑精度。实验结果表明，该方法具备优异的泛化能力，在图像质量、物体保真度及编辑精度各项指标上均达到最优水平。本文的主要贡献总结如下：\
\- 提出了一种统一框架，通过新颖的3D感知视觉提示实现精确的几何图像编辑。\
\- 引入“先监督微调（SFT）后强化学习（RL）”的两阶段训练策略，并设计了综合性联合奖励函数。强化学习有效提升了SFT模型在真实数据上的泛化性能。\
\- 构建了一个标注详尽的大规模合成数据集，赋能仿真到现实（Sim-to-Real）的几何编辑任务，广泛覆盖各类编辑场景下的对象平移、缩放、旋转及组合编辑操作。

## 相关工作

## 2.1 语义提示

基于语义提示的 3D 感知图像编辑方法通常将变换参数作为条件信号。例如，Object3DIT [Michel et al. 2023] 将编码后的参数与参考图像嵌入进行融合，而 Neural Assets [Wu et al. 2024] 则将目标 3D 姿态词元与外观特征进行拼接。然而，受限于固有的“语义至视觉”鸿沟，此类抽象的语义条件往往制约了编辑精度。为弥合该鸿沟，本方法引入了直观的 3D 感知视觉提示：RGB 3D 边界框。借助预训练扩散 Transformer（DiTs）中所蕴含的隐式视觉先验，该设计可实现更为精确且具备空间感知能力的几何控制。

## 2.2 视觉提示

2D引导。现有的2D引导方法主要依赖手工设计的先验。例如，Diffusion Handles [Pandey et al. 2024] 基于估计的深度图变换来调控模型激活值，而Magic Fixup [Alzayer et al. 2025] 与 FreeFine [Zhu et al. 2025] 则利用扩散模型对粗粒度的裁剪粘贴式2D编辑进行细化。然而，由于依赖2D形变，此类方法在处理复杂3D变换时本质上存在局限。相比之下，我们的方法以源与目标的3D边界框为条件对扩散过程进行引导，从而显式编码了对象在3D空间中的位置、尺度与朝向。 3D引导。Image Sculpting [Yenphraphai et al. 2024]、BlenderFusion [Chen et al. 2025] 以及 3D Fixup [Cheng et al. 2025] 等方法利用单视图重建技术，将物体提升至3D空间并进行操作。然而，此类流程往往较为繁琐，且高度依赖于重建精度。为提升效率与鲁棒性，我们的方法直接在隐空间中端到端地执行几何编辑。通过将RGB 3D边界框作为专用的空间条件，本框架有效实现了空间操作与外观建模的解耦，从而避免了显式的3D网格重建。

## 2.3 三维感知图像生成

尽管近期的三维感知生成方法[Bhat et al. 2024; Eldesokey and Wonka 2025; Koo et al. 2025; Kumari et al. 2024; Min et al. 2025; Omran et al. 2025; Parihar et al. 2025a,b]已取得显著进展，但往往受限于严格的输入要求或特定的任务设定。具体而言，部分方法[Kumari et al. 2024; Parihar et al. 2025a]需依赖多视图输入以实现个性化，而Omran等[Omran et al. 2025]则聚焦于面向新物体放置的生成式图像修复任务。与本研究最为相关的工作是LooseControl[Bhat et al. 2024]和Build-A-Scene[Eldesokey and Wonka 2025]，二者均支持对已有物体进行旋转编辑。然而，受限于仅含深度信息的包围盒，LooseControl缺乏精准的朝向控制能力；Build-A-Scene则常因扭曲的潜在引导而引入伪影。相比之下，本文方法仅需单张图像即可实现精确且照片级逼真的几何编辑。

## 3 方法

## 3.1 概述

BoxCtrl的整体架构如图3所示。基于DiT主干网络，本模型将源框与目标框对作为上下文视觉提示，在单一的端到端框架内实现了对平移、旋转、缩放及复合编辑的一致且精确的控制。在接下来的章节中，我们首先详细阐述任务定义与三维感知视觉提示机制的设计。随后介绍监督微调（SFT）与强化学习（RL）的训练细节。最后，我们介绍用于监督微调与强化学习训练数据集的构建流程，该流程为未来的大规模训练提供了一种可扩展的解决方案。 **任务定义**。给定一张源图像 $I_{s}$ 、一对表示源物体与目标物体位姿的RGB 3D边界框（记为 $B_{s}$ 和 $B_{t}$ ），以及描述期望编辑操作的文本指令 $T$ ，我们的目标是合成一张编辑后的图像 $I_{t}$ ，使其体现由 $(B_{s}, B_{t}, T)$ 所指定的变换，同时保持 $I_{s}$ 中的其余所有元素保持不变。该生成过程可形式化为：

$$
I _ {t} = f _ {\theta} (z _ {0} \mid I _ {s}, B _ {s}, B _ {t}, T),\tag{1}
$$

其中，$z_{0} \sim \mathcal{N}(0, I)$ 表示采样的噪声潜变量，而 $f_{\theta}$ 表示扩散 Transformer。

## 3.2 视觉提示

朝向感知三维包围盒。视觉提示为几何编辑提供了直观且有效的引导。如图2所示，现有工作可分为两类：详细视觉提示[Alzayer et al. 2025; Chen et al. 2025; Cheng et al. 2025; Yenphraphai et al. 2024; Zhang et al. 2025a; Zhu et al. 2025]和抽象视觉提示[Chen et al. 2024; Li et al. 2025]。详细视觉提示通过二维扭曲[Alzayer et al. 2025; Zhu et al. 2025]或三维网格重建与渲染[Chen et al. 2025; Cheng et al. 2025; Yenphraphai et al. 2024; Zhang et al. 2025a]获取几何变换后对象的参考图像，以此引导编辑图像的生成。然而，此类像素级引导较为脆弱：在大幅旋转下，二维扭曲极易导致对象几何结构失真，而基于三维网格的提示则易受重建误差的影响。抽象视觉提示虽然更为鲁棒，但其现有形式在表征三维变换时存在局限。例如，二维边界框[Chen et al. 2024]无法表达三维变换，而三维灰色包围盒虽能描述对象的位置与尺度，但在表征朝向时仍存在歧义。我们的目标是将位置、尺度和朝向集成至单一视觉提示中，无需引入冗余参数，同时确保该提示在不同编辑配置下均具备充分的判别性。为此，我们通过为包围盒表面着色来编码对象朝向。当模型观测到颜色一致表面的旋转状态时，即可推断出预期的朝向变化，并将相应的旋转变换应用于源图像中的对象。该机制成功实现了椅子的旋转效果。基于所提视觉提示机制，我们构建了一个两阶段训练框架。首先利用配对的合成数据集进行监督微调（SFT），随后在未经配对的真实数据上进行在线强化学习（RL）阶段训练。

## 3.3 监督微调

我们执行监督微调（SFT）以使模型适配几何编辑任务。为实现参数高效微调，我们将低秩自适应（LoRA）[Hu et al. 2022] 权重注入到 DiT 块内的注意力投影层和线性层中。在训练过程中，模型接收由源图像、源边界框、目标边界框及文本编辑指令组成的元组输入。网络采用流匹配损失 [Lipman et al. 2023] 进行优化。

![](images/5.jpg)  
Fig. 2. Comparison of visual prompting for geometric editing. We contrast 2D warping-based prompting and 3D mesh prompting with abstract visual prompting, including 2D bounding boxes, 3D gray bounding boxes, and our RGB 3D bounding boxes. The proposed RGB 3D bounding boxes produce notably more accurate geometric edits. Source Image and the 3D Mesh column (both prompting and result) are from Image Sculpting [Yenphraphai et al. 2024].

## 3.4 强化学习

为提升模型对真实数据的泛化能力，我们借鉴 DiffusionNFT [Zheng et al. 2026] 引入了强化学习阶段。训练遵循迭代的轨迹生成-更新循环：策略模型负责生成采样轨迹，接收奖励模型的反馈，并更新参数以最大化期望奖励。DiffusionNFT 简介。DiffusionNFT 是一种专为优化扩散模型生成过程而设计的后训练强化学习框架。直观而言，扩散过程负责将轨迹从噪声逐步“引导”至清晰图像，而 DiffusionNFT 则通过使模型趋近高奖励轨迹、远离低奖励轨迹的方式来优化这一导向速度场。在微调阶段，当前策略 $\theta$（如 DiT）首先生成上下文条件样本 $\{x_{0}^{k}\}_{k=1}^{K}$ 以获取归一化奖励 $r \in [0, 1]$ 。通过对 $x_{0}$ 添加前向噪声构建出中间状态 $x_{t}$ 后，DiffusionNFT 在每个状态 $x_{t}$ 处优化以下加权流匹配损失，以促使 $v_{\theta}$ 跟踪高奖励路径，同时对低奖励路径施加惩罚：

$$
\mathbb {E} _ {\boldsymbol {c}, \pi^ {\text { old }} (\boldsymbol {x} _ {0} | \boldsymbol {c}), t} \left[ r \| \boldsymbol {v} _ {\theta} ^ {+} (\boldsymbol {x} _ {t}, \boldsymbol {c}, t) - \boldsymbol {v} \| _ {2} ^ {2} + (1 - r) \| \boldsymbol {v} _ {\theta} ^ {-} (\boldsymbol {x} _ {t}, \boldsymbol {c}, t) - \boldsymbol {v} \| _ {2} ^ {2} \right],\tag{2}
$$

$$
\begin{array}{r l} & {\pmb {v} _ {\theta} ^ {+} (\pmb {x} _ {t}, \pmb {c}, t) := (1 - \beta) \pmb {v} ^ {\mathrm{old}} (\pmb {x} _ {t}, \pmb {c}, t) + \beta \pmb {v} _ {\theta} (\pmb {x} _ {t}, \pmb {c}, t),} \\ & {\pmb {v} _ {\theta} ^ {-} (\pmb {x} _ {t}, \pmb {c}, t) := (1 + \beta) \pmb {v} ^ {\mathrm{old}} (\pmb {x} _ {t}, \pmb {c}, t) - \beta \pmb {v} _ {\theta} (\pmb {x} _ {t}, \pmb {c}, t),} \end{array}
$$

其中 $v^{old}$ 表示旧策略，$v_{\theta}^{\pm}$ 为隐式正向与负向策略，$v$ 为指向生成样本 $x_{0}$ 的目标速度，$\beta$ 控制强化强度。我们的奖励函数经过精心设计，旨在平衡几何精度与视觉质量，包含三个核心部分：(1) 针对平移与缩放的空间对齐，(2) 针对旋转的方向对齐，以及 (3) 用于保留视觉细节的图像保真度。平移与缩放奖励。该奖励采用交并比（IoU）进行定义，能够同时捕捉编辑对象的位置与尺寸信息。随后，我们利用 GroundingDINO [Liu et al. 2024] 检测编辑图像中目标的边界框，并将其记为 $B_{pred}$。奖励值计算为预测边界框与目标边界框之间的交并比（IoU）：

$$
r _ {\text { trans\_scale }} = \operatorname{IoU} (B _ {\text { pred }}, B _ {\text { tgt }}) = \frac {\operatorname{Area} (B _ {\text { pred }} \cap B _ {\text { tgt }})}{\operatorname{Area} (B _ {\text { pred }} \cup B _ {\text { tgt }})}.\tag{3}
$$

旋转奖励。旋转奖励 $r_{rot}$ 旨在确保旋转角度精度。令 $\theta_{tgt}$ 表示编辑指令指定的目标旋转角度。我们采用 OrientAnything-v2 [Wang et al. 2025] 估计输入图像与编辑后图像中物体的预测旋转角度，记为 $\theta_{pred} \in [0^{\circ}, 360^{\circ}]$。该奖励计算公式为：

$$
r _ {\mathrm{rot}} = 0. 5 + 0. 5 \cos (\theta_ {\mathrm{pred}} - \theta_ {\mathrm{tgt}}).\tag{4}
$$

联合奖励构建。为兼顾几何精度与视觉保真度，该联合奖励通过各项具体目标的加权求和计算得出：

$$
\begin{array}{r l} r (I _ {\text {pred}}, I _ {\text {src}}, T) & = \lambda_ {\text {sim}} r _ {\text {sim}} (I _ {\text {pred}}, I _ {\text {src}}) \\ & + \lambda_ {\text {ts}} r _ {\text {trans\_scale}} (I _ {\text {pred}}) \\ & + \lambda_ {\text {rot}} r _ {\text {rot}} (I _ {\text {pred}}), \end{array}\tag{5}
$$

其中，$I_{src}$ 为输入图像，$I_{pred}$ 为编辑后的图像，$\lambda_{sim}$、$\lambda_{ts}$ 和 $\lambda_{rot}$ 为各项奖励分量的权重系数。项 $r_{sim}$ 表示图像相似度奖励，通过 CLIP 图像相似度计算得到 [Radford et al. 2021]。为确保强化学习优化的稳定性，我们引入了零奖励回退策略以应对检测失败问题。具体而言，未达到预设置信度阈值的生成样本被视为无效，并严格赋予零奖励以对该策略进行惩罚。我们将阈值经验性地设定为 GroundingDINO 的 0.25 和 OrientAnythingV2 的 0.5，从而将相应失败率分别控制在约 1% 和 8%。

## 3.5 数据集构建

我们分别在监督微调（SFT）与强化学习（RL）阶段，采用分别由合成数据与真实数据构成的混合数据集。本方法的一个关键优势在于，两个阶段的数据采集流水线均具备极高的可扩展性。SFT数据集构建。如表1所示，现有几何类数据集极少同时具备固定的相机与场景设置、精确的三维变换参数 $P$、高精度的三维边界框标注以及详细的编辑指令。基于视频的数据集往往不适用，因其固有特性会将相机运动与物体运动耦合，导致难以获取高质量样本——即背景与相机保持静止，仅改变物体的空间位置、尺度或朝向的场景。为解决该问题，我们基于开源的Kubric引擎[Greff et al. 2022]（该引擎依托Blender平台及3D扫描物体数据集GSO[Downs et al. 2022]构建），打造了包含235种目标物体共计23,976个样本的数据集，并附有精确的变换标注。具体而言，我们从GSO数据集中筛选出235个视觉纯净且类别多样的目标物体。针对每个目标物体，我们固定相机视角，随机选用HDRI环境作为背景，并将物体置入场景中。随后施加随机变换，包括平移（范围 $[-0.5, 0.5]$）、缩放（范围 $[0.3, 3.0]$）及绕Y轴旋转（范围 $[-180, 180]$），并在变换过程中动态调整物体位置，以避免出现不自然的物体与地面穿透现象。每一次变换均可生成对应的图像对及其匹配的边界框图像。

![](images/6.jpg)  
Fig. 3. Pipeline Overview. Our method processes instructions, source images, and box pairs into conditional tokens for geometric image editing. The model is trained via SFT followed by RL, utilizing a DiT-based policy optimized using GroundingDINO, OrientAnythingV2, and CLIP as geometry reward models. Key components include: (1) Visual Prompting: 2D-projected 3D boxes with RGB faces; (2) Tokenization: Concatenated sequence of text tokens [B, L, D] and visual tokens [B, 4N, D]; (3) Box Injection LoRA: Parallel LoRA integrated into QKV, output, and FFN layers; (4) Channel-biased PE: Modality-specific offsets to differentiate noise latent, image condition, source box and target box tokens.

为确保多样性与效率，我们对每个物体以 $30^{\circ}$ 为步长均匀采样旋转角度，并构成源图像与目标图像的有序对。在数据集构建过程中，我们控制各旋转角度的样本数量以维持均匀分布。最后，我们调用 Gemini-2.5-Flash [Comanici et al. 2025] 为每个物体生成文本描述，最终得到一个包含源图像、源边界框、目标图像、目标边界框及对应编辑指令提示词的完整配对数据集。 强化学习数据集构建。本研究采用的强化学习数据集共包含 1,164 个未配对的编辑样本。基础图像来源于 PIE-Bench [Ju et al. 2024] 与 Subjects200k [Tan et al. 2025]，涵盖多样化类别：人物（20%）、动物（40%）和场景（40%）。我们通过程序自动生成涵盖平移、旋转、缩放及复合变换的编辑指令。具体而言，我们利用 DetAny3D [Zhang et al. 2025b] 估计场景中目标的初始三维边界框。通过将指令指定的变换施加于这些初始位姿，我们推导出目标三维边界框。这两组边界框共同作为模型的几何条件。尤为关键的是，该流程摆脱了对真实标注编辑图像的依赖，从而使得在强化学习训练阶段能够有效利用未配对的真实世界数据。

Table 1. Comparison of geometric editing datasets. Our dataset is the most comprehensive geometric editing dataset to date, containing high-quality pairs with accurate 3D transformation parameters P, precise 3D bounding box annotations, and detailed editing instructions.

<table><tr><td>Dataset</td><td>Accurate P</td><td>3D Bboxes</td><td>Edit instruction</td></tr><tr><td>Obj3DIT [Michel et al. 2023]</td><td>√</td><td>✗</td><td>√</td></tr><tr><td>Magic Fixup [Alzayer et al. 2025]</td><td>✗</td><td>✗</td><td>✗</td></tr><tr><td>3D Fixup [Cheng et al. 2025]</td><td>✗</td><td>✗</td><td>✗</td></tr><tr><td>Nerual Assets [Wu et al. 2024]</td><td>√</td><td>√</td><td>✗</td></tr><tr><td>Blenderfusion [Chen et al. 2025]</td><td>√</td><td>√</td><td>✗</td></tr><tr><td>Ours</td><td>√</td><td>√</td><td>√</td></tr></table>

## 4 实验

## 4.1 实现细节

本模型采用 FLUX.1-Kontext-dev [Labs et al. 2025] 作为初始权重，在 $512 \times 512$ 图像上进行训练。首先，我们以 LoRA 秩 128 和学习率 $lr = 1 \times 10^{-4}$ 执行 26K 步监督微调（SFT）；随后切换至 LoRA 秩 32 和学习率 $lr = 3 \times 10^{-4}$ 进行 60 轮强化学习（RL）。在推理阶段，通过 DetAnything3D [Zhang et al. 2025b] 检测源区域框，目标区域框则利用随机平移、缩放、旋转或其组合方式合成。针对合成评估，我们借助第 3.5 节的工具精心筛选了 100 个未见样本。针对真实场景验证，我们从公开数据集 [Ju et al. 2024; Tan et al. 2025; Yu et al. 2025] 中分别抽取约 100 个样本用于各项编辑任务的测试。基线。我们将所提方法与三大范式中最先进的开源模型进行对比：基于指令的编辑（FLUX.1-Kontext-dev [Labs et al. 2025], Qwen-Image-Edit [Wu et al. 2025]）、基于视觉提示的编辑（Magic Fixup [Alzayer et al. 2025], FreeFine [Zhu et al. 2025]）以及 3D 感知生成（LooseControl [Bhat et al. 2024], Build-A-Scene [Eldesokey and Wonka 2025]）。

## 4.2 评估指标

针对包含真值标注与对应图像的合成数据集，我们从以下三个方面评估几何编辑性能：
- 图像质量。采用标准图像质量指标，包括 PSNR、SSIM [Wang et al. 2004] 和 LPIPS [Zhang et al. 2018]，以评估整体图像质量。
- 主体身份保持。使用 DINO-I [Caron et al. 2021] 和 CLIP-I [Radford et al. 2021] 衡量编辑对象与真值之间的高层语义相似度，量化几何变换下的对象身份保持程度。
- 几何精度。利用 Grounding-SAM [Ren et al. 2024] 从编辑图像与真值图像中提取 2D 掩膜，并计算二者间的交并比（IoU）以反映空间对齐情况；同时借助 OrientAnything-V2 [Wang et al. 2025] 计算生成朝向相对于目标朝向的旋转精度（RotAcc）。
针对真实场景数据的评估，我们考察几何精度，通过 Grounding-DINO [Liu et al. 2024] 计算边界框交并比（IoU）以评估平移与缩放性能，利用 OrientAnything-V2 [Wang et al. 2025] 计算生成朝向与目标朝向的旋转精度，并通过 CLIP-I 和 DINO-I 评估视觉保真度。此外，我们还开展了人工评测，详细信息详见补充材料 S4。

## 4.3 定量评估

如表2所示，FLUX-Kontext 通过简单地重建输入图像获得较高的相似度得分，但实质上严重忽略了几何指令。Qwen-Image-Edit 受文本歧义影响，存在空间映射不准确的问题。尽管 FreeFine 和 Magic Fixup 在平移与缩放任务上展现出具备竞争力的性能，但在处理复杂旋转与复合任务时仍面临显著困难。具体而言，LooseControl 因仅采用基于深度的边界框而缺乏精确的方向控制能力。与此同时，Build-A-Scene 通过扭曲的隐空间引导引入了明显的伪影。此外，这两种方法均需对真实图像进行反演处理，从而导致可编辑性与保真度之间存在固有权衡。相比之下，得益于我们提出的 3D 感知视觉提示以显式表征几何意图，本方法能够在统一框架下实现精确的平移、缩放、旋转与复合编辑。

## 4.4 定性评估

图4展示了四种几何编辑任务的定性对比。本方法在所有编辑任务中均展现出优越的性能。具体而言，在平移任务中，FLUX-Kontext、Qwen-Image-Edit和LooseControl产生的物体位移极为有限。Magic Fixup因不当注入参考图像特征而导致编辑结果不够协调。FreeFine因前景与背景独立处理致使图像模糊，Build-A-Scene则引入了明显伪影。相比之下，本方法在实现精准平移的同时保持了自然的光照与阴影，从而生成视觉上高度逼真的结果。在缩放任务中，FLUX-Kontext、Qwen-Image-Edit和LooseControl对尺寸变化的敏感度有限，导致放大效果不足。尽管Magic Fixup、FreeFine和Build-A-Scene能够满足粗粒度编辑需求，但其生成的背景往往显得不够真实。相比之下，本方法在实现精准缩放的同时保持了最自然的物体布局。在旋转任务中，FLUX-Kontext和LooseControl常出现物体旋转角度不足的情况，而Qwen-Image-Edit会改变周边环境，引发空间不一致。Magic Fixup、FreeFine和Build-A-Scene则因形变操作引入了明显的畸变与伪影。本方法能够执行精确的旋转且不产生失真的形变。最后，在组合编辑任务中，仅有本方法（BoxCtrl）能够同时控制物体的位置、尺度与朝向。FLUX-Kontext、Qwen-Image-Edit和LooseControl难以准确遵循编辑指令，而Magic Fixup、FreeFine和Build-A-Scene则受限于形变能力的不足，无法有效保持物体的结构完整性。

## 4.5 消融实验

条件类型的消融实验。我们对三种条件进行了消融分析：（1）仅文本，（2）仅RGB三维边界框，以及（3）RGB三维边界框+文本（本文方法）。如表3和图5所示，仅文本输入受语言歧义限制，缺乏精确的空间控制能力，而RGB三维边界框则能实现稳健的操控。加入或剔除文本在性能上结果相近，证实了我们的RGB三维边界框视觉提示在生成过程中起主导作用。 视觉提示的消融实验。我们通过对比三种配置对视觉提示的设计进行了消融研究：（1）灰度源与目标边界框，（2）仅目标RGB边界框，以及（3）RGB源与目标边界框（最终设计）。如表4和图6所示，相较于灰度边界框，RGB边界框能帮助模型更有效地捕捉面部对应关系并区分空间朝向，从而减少编辑过程中的歧义。此外，将源与目标边界框同时作为上下文内的视觉示例提供，相较于仅使用目标边界框，显著提升了编辑精度。该提升归因于模型对相对变换的学习能力更强，使其能够将通过边界框定义的几何变化泛化至真实图像。 强化学习的消融实验。为验证强化学习的有效性，我们在合成数据集与真实数据集上均开展了全面的消融研究。如表5、图7和图8所示，仅依赖SFT即可满足合成数据集的需求；而在真实数据集中，仅使用SFT的模型其几何精度出现显著下降。在此情境下，引入RL有效弥合了仿真至真实域的鸿沟，取得了更优的几何编辑精度。

Table 2. Comprehensive comparison on our benchmark. We evaluate our method against state-of-the-art image editing methods across four tasks. $\uparrow$ indicates higher is better. Bold and underline highlight the best and second-best results.

<table><tr><td rowspan="2">Method</td><td colspan="3">Translation</td><td colspan="3">Scaling</td><td colspan="3">Rotation</td><td colspan="4">Composite</td></tr><tr><td>IoU↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td><td>IoU↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td><td>Rot Acc ↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td><td>IoU↑</td><td>Rot Acc ↑</td><td>CLIP-I↑</td><td>DINO-I ↑</td></tr><tr><td>FLUX-Kontext</td><td>0.413</td><td>0.977</td><td>0.975</td><td>0.513</td><td>0.978</td><td>0.974</td><td>0.515</td><td>0.980</td><td>0.974</td><td>0.456</td><td>0.554</td><td>0.968</td><td>0.967</td></tr><tr><td>Qwen-Image-Edit</td><td>0.339</td><td>0.948</td><td>0.948</td><td>0.492</td><td>0.937</td><td>0.897</td><td>0.695</td><td>0.910</td><td>0.857</td><td>0.352</td><td>0.634</td><td>0.931</td><td>0.927</td></tr><tr><td>Magic Fixup</td><td>0.882</td><td>0.940</td><td>0.936</td><td>0.810</td><td>0.935</td><td>0.909</td><td>0.511</td><td>0.844</td><td>0.650</td><td>0.509</td><td>0.626</td><td>0.822</td><td>0.616</td></tr><tr><td>FreeFine</td><td>0.912</td><td>0.944</td><td>0.944</td><td>0.820</td><td>0.938</td><td>0.907</td><td>0.585</td><td>0.830</td><td>0.591</td><td>0.458</td><td>0.572</td><td>0.812</td><td>0.571</td></tr><tr><td>LooseControl</td><td>0.407</td><td>0.945</td><td>0.931</td><td>0.486</td><td>0.951</td><td>0.935</td><td>0.505</td><td>0.956</td><td>0.942</td><td>0.444</td><td>0.549</td><td>0.945</td><td>0.928</td></tr><tr><td>Build-A-Scene</td><td>0.821</td><td>0.867</td><td>0.822</td><td>0.774</td><td>0.846</td><td>0.727</td><td>0.614</td><td>0.755</td><td>0.471</td><td>0.534</td><td>0.641</td><td>0.731</td><td>0.448</td></tr><tr><td>Ours</td><td>0.889</td><td>0.957</td><td>0.970</td><td>0.816</td><td>0.957</td><td>0.951</td><td>0.899</td><td>0.901</td><td>0.815</td><td>0.682</td><td>0.841</td><td>0.894</td><td>0.814</td></tr></table>

Table 3. Ablation of different condition types on the synthetic dataset.

<table><tr><td>Setting</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>IoU↑</td><td>RotAcc↑</td><td>CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>text</td><td>22.588</td><td>0.901</td><td>0.148</td><td>0.30</td><td>0.641</td><td>0.913</td><td>0.924</td></tr><tr><td>bbox</td><td>26.379</td><td>0.921</td><td>0.087</td><td>0.88</td><td>0.861</td><td>0.941</td><td>0.956</td></tr><tr><td>bbox + text</td><td>26.317</td><td>0.920</td><td>0.087</td><td>0.88</td><td>0.879</td><td>0.944</td><td>0.956</td></tr></table>

Table 4. Ablation on visual prompting on the synthetic dataset.

<table><tr><td>Setting</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>IoU↑</td><td>RotAcc↑</td><td>CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>dual gray bboxes</td><td>25.139</td><td>0.914</td><td>0.103</td><td>0.80</td><td>0.624</td><td>0.928</td><td>0.947</td></tr><tr><td>single RGB bbox</td><td>25.859</td><td>0.917</td><td>0.097</td><td>0.84</td><td>0.752</td><td>0.935</td><td>0.952</td></tr><tr><td>dual RGB bboxes</td><td>26.317</td><td>0.920</td><td>0.087</td><td>0.88</td><td>0.879</td><td>0.944</td><td>0.956</td></tr></table>

Table 5. Ablation of RL on the synthetic and real datasets.

<table><tr><td colspan="8">Synthetic Dataset</td></tr><tr><td>Setting</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td>IoU↑</td><td>RotAcc↑</td><td>CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>SFT</td><td>26.317</td><td>0.920</td><td>0.087</td><td>0.88</td><td>0.879</td><td>0.944</td><td>0.956</td></tr><tr><td>SFT+RL</td><td>25.881</td><td>0.918</td><td>0.099</td><td>0.87</td><td>0.850</td><td>0.942</td><td>0.952</td></tr><tr><td colspan="8">Real Dataset</td></tr><tr><td>Setting</td><td colspan="2">IoU↑</td><td colspan="2">RotAcc↑</td><td colspan="2">CLIP-I↑</td><td>DINO-I↑</td></tr><tr><td>SFT</td><td colspan="2">0.618</td><td colspan="2">0.752</td><td colspan="2">0.924</td><td>0.866</td></tr><tr><td>SFT+RL</td><td colspan="2">0.682</td><td colspan="2">0.841</td><td colspan="2">0.894</td><td>0.814</td></tr></table>

奖励函数各组件的消融实验。为验证奖励设计中各组件的有效性，我们在五种设定下开展了消融研究：（1）仅SFT；（2）无旋转奖励；（3）无平移/缩放奖励；（4）无图像相似度奖励；以及（5）完整联合奖励。定量结果（表6）与定性结果（图8）均表明，基于强化学习的微调稳定优于SFT基线，尤其在真实场景泛化能力方面优势显著。单独剔除某项几何奖励会导致对应几何指标性能次优，而联合奖励策略则能全面提升各几何维度上的精度。此外，图像相似度奖励对于维持高视觉保真度及保留细粒度细节至关重要。

Table 6. Ablation of reward function component on the real dataset.

<table><tr><td>Setting</td><td>IoU ↑</td><td>Rot Acc ↑</td><td>CLIP-I ↑</td><td>DINO-I ↑</td></tr><tr><td>SFT</td><td>0.618</td><td>0.752</td><td>0.924</td><td>0.866</td></tr><tr><td>w/o  $r_{\text{rot}}$ </td><td>0.803</td><td>0.605</td><td>0.924</td><td>0.882</td></tr><tr><td>w/o  $r_{\text{trans\_scale}}$ </td><td>0.609</td><td>0.881</td><td>0.884</td><td>0.778</td></tr><tr><td>w/o  $r_{\text{sim}}$ </td><td>0.696</td><td>0.917</td><td>0.879</td><td>0.752</td></tr><tr><td>Ours</td><td>0.682</td><td>0.841</td><td>0.894</td><td>0.814</td></tr></table>

## 4.6 挑战性场景

如图9所示，所提方法在多种挑战性场景中均展现出较强的鲁棒性。该方法能够成功保持视觉一致性，不仅适用于(a) 大幅度几何变换、(b) 反射表面、(c) 复杂光照环境，还能在(d) 拥挤场景结构中精准编辑指定物体。此外，模型通过维持符合物理规律的深度排序并合成隐藏区域，自然地处理了(e) 遮挡问题。值得注意的是，该方法实现了对未见过的(f) 俯仰与横滚旋转的零样本泛化，并借助多轮迭代流程无缝支持了(g) 多对象编辑。

## 结论

本文提出了一种新颖的3D感知视觉提示机制，利用RGB 3D边界框进行构建。该设计将几何变换统一于单一框架中，有效实现了空间控制与视觉外观的解耦。基于此机制，我们设计了两阶段训练范式：首先，针对数据稀缺问题，我们构建了面向监督微调的可扩展合成流水线，以确立基础编辑能力；随后，在未配对的真实世界数据上，依托综合联合奖励函数的引导开展在线强化学习，从而弥合成域与实域之间的鸿沟。广泛实验表明，所提框架性能优异，成功兼顾了精准的几何控制与高保真的视觉保留。

## 致谢

本研究主要获香港特别行政区政府创新及科技署创新及科技发展基金（ITF）资助[项目编号：ITS/269/24FP]。

## References

Hadi Alzayer, Zhihao Xia, Xuaner (Cecilia) Zhang, Eli Shechtman, Jia-Bin Huang, and Michael Gharbi. 2025. Magic Fixup: Streamlining Photo Editing by Watching Dynamic Videos. ACM Transactions on Graphics 44, 5, 1–25.

Shariq Farooq Bhat, Niloy J. Mitra, and Peter Wonka. 2024. LOOSECONTROL: Lifting ControlNet for Generalized Depth Conditioning. In ACM Special Interest Group on Computer Graphics and Interactive Techniques. 1–11.

Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, and Armand Joulin. 2021. Emerging Properties in Self-Supervised Vision Transformers. In IEEE/CVF International Conference on Computer Vision. 9650–9660.

Jiacheng Chen, Ramin Mehran, Xuhui Jia, Saining Xie, and Sanghyun Woo. 2025. BlenderFusion: 3D-Grounded Visual Editing and Generative Compositing. In arXiv preprint arXiv:2506.17450.

Xi Chen, Lianghua Huang, Yu Liu, Yujun Shen, Deli Zhao, and Hengshuang Zhao. 2024. AnyDoor: Zero-shot Object-level Image Customization. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 6593–6602.

Yen-Chi Cheng, Krishna Kumar Singh, Jae Shin Yoon, Alexander Schwing, Liang-Yan Gui, Matheus Gadelha, Paul Guerrero, and Nanxuan Zhao. 2025. 3D-Fixup: Advancing Photo Editing with 3D Priors. In ACM Special Interest Group on Computer Graphics and Interactive Techniques. 1–10.

Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. 2025. Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities. In arXiv preprint arXiv:2507.06261.

Laura Downs, Anthony Francis, Nate Koenig, Brandon Kinman, Ryan Hickman, Krista Reymann, Thomas B. McHugh, and Vincent Vanhoucke. 2022. Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items. In IEEE International Conference on Robotics and Automation. 2553–2560.

Abdelrahman Eldesokey and Peter Wonka. 2025. Build-A-Scene: Interactive 3D Layout Control for Diffusion-Based Image Generation. In International Conference on Learning Representations. 1–18.

Klaus Greff, Francois Belletti, Lucas Beyer, Carl Doersch, Yilun Du, Daniel Duckworth, David J. Fleet, Dan Gnanapragasam, Florian Golemo, Charles Herrmann, Thomas Kipf, Abhijit Kundu, Dmitry Lagun, Issam Laradji, Hsueh-Ti (Derek) Liu, Henning Meyer, Yishu Miao, Derek Nowrouzezahrai, Cengiz Oztireli, Etienne Pot, Noha Radwan, Daniel Rebain, Sara Sabour, Mehdi S. M. Sajjadi, Matan Sela, Vincent Sitzmann, Austin Stone, Deqing Sun, Suhani Vora, Ziyu Wang, Tianhao Wu, Kwang Moo Yi, Fangcheng Zhong, and Andrea Tagliasacchi. 2022. Kubric: A Scalable Dataset Generator. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 3749–3761.

Edward J Hu, yelong shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations. 1–13.

Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and Qiang Xu. 2024. PnP Inversion: Boosting Diffusion-based Editing with 3 Lines of Code. In International Conference on Learning Representations. 1–28.

Juil Koo, Paul Guerrero, Chun-Hao P. Huang, Duygu Ceylan, and Minhyuk Sung. 2025. VideoHandles: Editing 3D Object Compositions in Videos Using Video Generative Priors. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 17692–17701.

Nupur Kumari, Grace Su, Richard Zhang, Taesung Park, Eli Shechtman, and Jun-Yan Zhu. 2024. Customizing Text-to-Image Diffusion with Object Viewpoint Control. In ACM Special Interest Group on Computer Graphics and Interactive Techniques Asia. 1–13.

Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, Sumith Kulal, Kyle Lacey, Yam Levi, Cheng Li, Dominik Lorenz, Jonas Müller, Dustin Podell, Robin Rombach, Harry Saini, Axel Sauer, and Luke Smith. 2025. FLUX. 1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space. In arXiv preprint arXiv:2506.15742.

Yaowei Li, Lingen Li, Zhaoyang Zhang, Xiaoyu Li, Guangzhi Wang, Hongxiang Li, Xiaodong Cun, Ying Shan, and Yuexian Zou. 2025. BlobCtrl: Taming Controllable Blob for Element-level Image Editing. In ACM Special Interest Group on Computer Graphics and Interactive Techniques Asia. 1–12.

Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. 2023. Flow Matching for Generative Modeling. In International Conference on Learning Representations. 1–28.

Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Qing Jiang, Chunyuan Li, Jianwei Yang, Hang Su, Jun Zhu, and Lei Zhang. 2024. Grounding DINO: Marrying DINO with Grounded Pre-training for Open-Set Object Detection. In European conference on computer vision. 38–55.

Oscar Michel, Anand Bhattad, Eli VanderBilt, Ranjay Krishna, Aniruddha Kembhavi, and Tanmay Gupta. 2023. OBJECT 3DIT: Language-guided 3D-aware Image Editing. In Advances in Neural Information Processing Systems. 3497–3516.

Yunhong Min, Daehyeon Choi, Kyeongmin Yeo, Jihyun Lee, and Minhyuk Sung. 2025. ORIGEN: Zero-Shot 3D Orientation Grounding in Text-to-Image Generation. In

Advances in Neural Information Processing Systems. 151684-151717.

Mohamed Omran, Dimitris Kalatzis, Jens Petersen, Amirhossein Habibian, and Auke Wiggers. 2025. Controllable 3D Placement of Objects with Scene-Aware Diffusion Models. In arXiv preprint arXiv:2506.21446.

Karran Pandey, Paul Guerrero, Matheus Gadelha, Yannick Hold-Geoffroy, Karan Singh, and Niloy J. Mitra. 2024. Diffusion Handles Enabling 3D Edits for Diffusion Models by Lifting Activations to 3D. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7695–7704.

Rishubh Parihar, Vaibhav Agrawal, Sachidanand VS, and Venkatesh Babu Radhakrishnan. 2025a. Compass Control: Multi Object Orientation Control for Text-to-Image Generation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2791–2801.

Rishubh Parihar, Sachidanand VS, and R. Venkatesh Babu. 2025b. Zero-Shot Depth Aware Image Editing with Diffusion Models. In IEEE/CVF International Conference on Computer Vision. 15748–15759.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. 2021. Learning Transferable Visual Models From Natural Language Supervision. In International Conference on Machine Learning. 8748–8763.

Tianhe Ren, Shilong Liu, Ailing Zeng, Jing Lin, Kunchang Li, He Cao, Jiayu Chen, Xinyu Huang, Yukang Chen, Feng Yan, Zhaoyang Zeng, Hao Zhang, Feng Li, Jie Yang, Hongyang Li, Qing Jiang, and Lei Zhang. 2024. Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks. In arXiv preprint arXiv:2401.14159.

Rahul Sajnani, Jeroen Vanbaar, Jie Min, Kapil D Katyal, and Srinath Sridhar. 2025. GeoDiffuser: Geometry-Based Image Editing with Diffusion Models. In IEEE/CVF Winter Conference on Applications of Computer Vision. 15748–15759.

Zhenxiong Tan, Songhua Liu, Xingyi Yang, Qiaochu Xue, and Xinchao Wang. 2025. OminiControl: Minimal and Universal Control for Diffusion Transformer. In IEEE/CVF International Conference on Computer Vision. 14940–14950.

Zhou Wang, A.C. Bovik, H.R. Sheikh, and E.P. Simoncelli. 2004. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing 13, 4 (2004), 600–612.

Zehan Wang, Ziang Zhang, Jiayang Xu, Jialei Wang, Tianyu Pang, Chao Du, Hengshuang Zhao, and Zhou Zhao. 2025. Orient Anything V2: Unifying Orientation and Rotation Understanding. In Advances in Neural Information Processing Systems. 52622–52645.

Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, Yuxiang Chen, Zecheng Tang, Zekai Zhang, Zhengyi Wang, An Yang, Bowen Yu, Chen Cheng, Dayiheng Liu, Deqing Li, Hang Zhang, Hao Meng, Hu Wei, Jingyuan Ni, Kai Chen, Kuan Cao, Liang Peng, Lin Qu, Minggang Wu, Peng Wang, Shuting Yu, Tingkun Wen, Wensen Feng, Xiaoxiao Xu, Yi Wang, Yichang Zhang, Yongqiang Zhu, Yujia Wu, Yuxuan Cai, and Zenan Liu. 2025. Qwen-Image Technical Report. In arXiv preprint arXiv:2508.02324.

Ziyi Wu, Ÿulia Rubanova, Rishabh Kabra, Drew A. Hudson, Igor Gilitschenski, Yusuf Aytar, Sjoerd van Steenkiste, Kelsey R. Allen, and Thomas Kipf. 2024. Neural Assets: 3D-Aware Multi-Object Scene Synthesis with Image Diffusion Models. In Advances in Neural Information Processing Systems. 76289–76318.

Jiraphon Yenphraphai, Xichen Pan, Sainan Liu, Daniele Panozzo, and Saining Xie. 2024. Image Sculpting: Precise Object Editing with 3D Geometry Control. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 4241–4251.

Xin Yu, Tianyu Wang, Soo Ye Kim, Paul Guerrero, Xi Chen, Qing Liu, Zhe Lin, and Xiaojuan Qi. 2025. ObjectMover: Generative Object Movement with Video Prior. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 17682–17691.

Hanxue Zhang, Haoran Jiang, Qingsong Yao, Yanan Sun, Renrui Zhang, Hao Zhao, Hongyang Li, Hongzi Zhu, and Zetong Yang. 2025b. Detect Anything 3D in the Wild. In IEEE/CVF International Conference on Computer Vision. 5048–5059.

Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. 2018. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. In IEEE/CVF Conference on Computer Vision and Pattern Recognition. 586–595.

Zhiyuan Zhang, Dongdong Chen, and Jing Liao. 2025a. I2V3D: Controllable Image-to-video Generation with 3D Guidance. In IEEE/CVF International Conference on Computer Vision. 13360–13371.

Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, and Ming-Yu Liu. 2026. DiffusionNFT: Online Diffusion Reinforcement with Forward Process. In International Conference on Learning Representations. 1–22.

Hanshen Zhu, Zhen Zhu, Kaile Zhang, Yiming Gong, Yuliang Liu, and Xiang Bai. 2025. Training-free Geometric Image Editing on Diffusion Models. In IEEE/CVF International Conference on Computer Vision. 19130–19140.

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