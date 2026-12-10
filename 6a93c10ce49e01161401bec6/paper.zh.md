# 地理空间先验引导的三维语义场景补全

王孟、张守高、何文哲、李瑞辉、胡楠、汤卓、李开利 湖南大学计算机科学与电子工程学院，中国湖南 {willem, zhangshougao, hewenzhe, liruihui, hunan5, ztang, lkl}@hnu.edu.cn

## 摘要

基于车载图像推断完整的三维几何与语义仍具挑战性，受限于遮挡与受限的视野，场景中大量区域处于约束不足的状态。尽管卫星影像能够提供广域上下文信息，但仅依赖外观线索所给出的结构指引十分有限，且易因时空差异而变得不可靠。本文提出GeoScene框架，该框架以地理空间信息为引导，联合利用卫星影像与结构化的OpenStreetMap线索，将其作为三维语义场景补全任务的软先验。GeoScene能够学习针对车载观测与地理空间引导的互补性体素级可靠性权重，并借此调控已观测与未观测区域内特征的细化过程。该设计在有效保留局部视觉证据的同时，充分挖掘了车载可视范围之外的大尺度道路与建筑布局。在SemanticKITTI与SSCBench-KITTI-360数据集上的实验表明，在引入地理空间先验辅助的条件下，GeoScene持续提升了模型在几何与语义补全上的性能，其增益在大尺度静态目标及具备强地理空间结构的类别上尤为显著。

## 引言

理解复杂室外环境的完整三维几何结构与语义是自主感知领域一项长期挑战。在运动规划、自主导航与大尺度场景理解等应用中，超越可见视场的推理尤为重要，因为安全决策需同时结合已观测与未观测区域的信息。为支持此类推理，三维语义场景补全（SSC）(Song et al. 2017; Roldao, de Charette, and Verroust-Blondet 2020; Fu et al. 2025)方法能够从部分三维观测中联合预测体素占据状态与语义标签，从而还原出周围环境的全局表征。

近期研究表明，可直接从单目RGB图像中推断出稠密的三维语义表示（Cao and de Charette 2022; Zhang, Zhu, and Du 2023; Huang et al. 2023; Jiang et al. 2024; Li et al. 2023c, 2024; Mei et al. 2024; Wang et al. 2024a），从而降低了对昂贵激光雷达传感器的依赖。除基于体素与Transformer的上下文聚合方法外，以对象为中心的特征学习通过显式围绕场景实体组织特征表征，进一步增强了局部几何结构与语义推理能力（Wang et al. 2026）。尽管取得上述进展，基于相机的语义场景补全（SSC）仍本质上受限于视场范围狭窄、遮挡以及视角依赖的模糊性问题。位于建筑物后方、超出相机视锥范围或遭前景物体严重遮挡的区域往往缺乏直接的观测依据，进而常导致几何结构残缺与语义预测不稳。鉴于此类方法所依赖的上下文主要源自车载观测数据，仅凭更强的局部或目标级推理机制，无法为超出感知范围的区域提供大尺度的结构约束。为此，近期研究（Guo et al. 2025; Chen et al. 2025）开始探索引入俯视影像或卫星图像，作为三维感知的补充上下文信息。尽管上述方法已验证了俯视外观线索的价值，但如何协同利用卫星影像与结构化地图级语义仍鲜有深入探讨。诸如开放街道地图（OpenStreetMap, OSM）等结构化数据源蕴含了易于人类理解的空间布局（如道路网络与建筑基底轮廓），能够有效弥补卫星影像所提供视觉线索的不足。由此引出一个核心问题：我们能否借助地理空间先验，来引导超出车载可见范围的三维语义场景补全？地理空间信息能够为三维感知提供一种与车载视觉观测相补充的上下文形式。车载摄像头捕捉的是局部且受视角影响的观测信息，而卫星影像与地图抽象表达则刻画了广域且具备拓扑感知能力的结构，其形态在不同视角及短期外观变化下具有较高的稳定性。此类先验对道路、建筑与地形等静态要素尤为关键——这些结构虽难以仅凭有限视角进行推断，却是实现全局连贯补全的必要基础。在合理融合的前提下，它们可为被遮挡或尚未观测到的区域提供柔和的空间定位与语义引导。然而，将地理空间信息直接嵌入SSC任务却极具挑战性。此类先验常面临数据缺失、含噪、空间配准偏差或时效性滞后等问题，且其在不同地理位置与语义类别下的可靠性存在显著差异。若将其强行作为硬约束，极易导致错误几何结构的扩散，尤其在动态目标与细粒度语义类别中更为明显。因此，有效的融合策略需依据各区域的局部可靠性，动态权衡车载观测证据与地理空间引导的贡献权重。在本研究中，我们提出 GeoScene：基于地理空间先验的……

![](images/1.jpg)  

Figure 1: GeoScene integrates geospatial priors to guide 3D semantic scene completion. Compared with previous SSC methods, GeoScene produces geometrically complete and semantically consistent reconstructions by leveraging both observation and geospatial priors.

面向三维语义场景补全的引导方案，该框架将外部地理空间线索作为软辅助先验，而非依赖真实标注进行监督。GeoScene协同融合卫星影像与结构化的OSM线索，以提升车载可视范围外大规模静态结构的重建质量。GeoScene的核心是双先验加权分类器，该模块学习两类互补的体素级软可靠性权重：(i) 表征图像派生特征可靠性的观测权重；(ii) 调控外部地理空间引导贡献度的地理空间权重。上述权重在权重引导体素细化模块中调节特征融合过程，实现局部观测与全局结构线索的自适应融合，同时抑制不可靠的外部引导。我们在两个极具挑战性的三维语义场景补全（SSC）基准数据集SemanticKITTI (Behley et al. 2019) 与SSCBench-KITTI-360 (Liao, Xie, and Geiger 2022; Li et al. 2023b) 上对GeoScene进行评估。广泛的实验表明，在引入地理空间先验辅助的设置下，该方法均能取得稳定的性能提升，且对大型静态目标及具有显著地理空间结构的类别收益最为显著。本文的主要贡献总结如下：
\- 提出GeoScene框架，协同引入卫星影像与结构化OSM线索作为软先验，以实现车载视域外大规模静态结构的补全。
\- 设计双先验加权分类器，学习互补的观测与地理空间软可靠性权重，并配合权重引导体素细化模块，实现自适应的体素级特征融合。
\- 在SemanticKITTI与SSCBench-KITTI-360基准上的实验表明，本方法在地理空间先验辅助设置下达到最先进水平，其中对静态及具备地理空间结构属性的类别增益最大。

## 相关工作

三维语义场景补全。语义场景补全（SSC）从局部观测中重建密集的三维空间占用与语义信息。单目方法已从直接的体积预测（Cao and de Charette 2022）演进至三平面与体素Transformer表征（Huang et al. 2023; Zhang, Zhu, and Du 2023; Li et al. 2023c; Wei et al. 2023）。后续研究通过交叉注意力机制、实例级推理、多视图重建及自蒸馏技术优化了特征聚合（Zheng et al. 2024; Jiang et al. 2024; Wang and Tong 2024; Wang et al. 2024a）。以物体为中心的特征学习进一步围绕场景实体组织体素表征，以提升具备实例感知的几何与语义推理能力（Wang et al. 2026）。立体视觉、深度、运动与语义先验亦能有效降低几何歧义（Li et al. 2023a; Wang et al. 2025a; Yu et al. 2024; Wang et al. 2025b; Bae, Ha, and Kim 2025; Xiao et al. 2026）。然而，此类表征仍主要源自车载观测数据，未能直接编码可视范围外的大规模道路与建筑结构信息。 地理空间感知。地理空间感知为地面视角观测补充了广域的结构上下文。早期工作建立了用于检索与定位的跨视图对应关系（Hu et al. 2018），随后涌现出旨在实现更精细几何对齐的位姿感知方法（Shi et al. 2022; Xia, Booij, and Kooij 2023; Wang et al. 2024b）。随后，基于鸟瞰图（BEV）的方法为支持分割与地图重建的卫星-街景密集推理提供了支撑（Ye et al. 2024b,a; Sarlin et al. 2024）。近期的占用预测方法将卫星特征融入三维预测任务中（Chen et al. 2025; Guo et al. 2025），但仅凭卫星外观可能提供不确定的结构引导。相反，GeoScene 将卫星影像与结构化的OSM（开放街道地图）先验相融合，并在体素精修阶段自适应地加权两者的贡献。

## 方法

问题设定。给定车载RGB图像 $I$ 、与其空间对齐的卫星图像 $I_{sat}$ 以及从 OpenStreetMap 导出的结构化语义地图 $S_{osm}$ ，GeoScene 旨在恢复周围环境的完整三维几何与语义信息。我们将目标空间离散化为尺寸为 $N_{X} \times N_{Y} \times N_{Z}$ 的体素网格，并定义标签集为 $C = \{C_{0}, C_{1}, \ldots, C_{M}\}$ ，其中 $C_{0}$ 表示未占用空间，$C_{1}, \ldots, C_{M}$ 表示 $M$ 个语义类别。真实标注场景由 $\hat{Y} \in C^{N_{X} \times N_{Y} \times N_{Z}}$ 表示。我们的目标是学习一个参数化映射 $Y = f_{\theta}(I, I_{\mathrm{sat}}, S_{\mathrm{osm}})$ ，其中 $Y$ 包含所有体素的预测类别得分。最终的语义占据网格通过逐个体素选取得分最高的标签生成，模型参数 $\theta$ 经优化以匹配真实标注网格 $\hat{Y}$ 。

![](images/2.jpg)  

Figure 2: The GeoScene framework for geospatially guided 3D semantic scene completion.

概述。如图2所示，GeoScene的整体工作流程如下。首先，将相机图像输入图像特征提取器（Wang et al. 2023; Lin et al. 2017）以获取2D观测特征 $F_{\mathrm{obs}}$。同时，利用地理空间编码器（He et al. 2016; Lin et al. 2017）处理卫星影像与结构化语义掩码，生成2D地理空间特征 $F_{\mathrm{geo}}$。借助现成深度估计器（Shamsafar et al. 2022; Bhat, Alhashim, and Wonka 2021）从行车图像中预测深度图 $D$，并识别可见表面体素，以此作为查询提议 $\mathcal{P}$（Li et al. 2023c）。随后，将 $F_{\mathrm{obs}}$、$F_{\mathrm{geo}}$、$D$ 与 $\mathcal{P}$ 进行融合，并通过地理感知视图变换模块转化为3D体素特征 $V_{\mathrm{obs}}$。所得特征随后送入稀疏编码器（Wang et al. 2025b）处理，以高效应对非空体素。完成几何对齐后，2D地理空间特征被提升至BEV空间并扩展至3D，从而获得地理空间体素特征 $V_{\mathrm{geo}}$。接着，将查询提议 $\mathcal{P}$ 与结构化先验地图 $S_{\mathrm{osm}}$ 输入双先验加权分类器，该模块分别针对车载观测与地理空间引导估算出两个互补的软可靠性场 $W_{\mathrm{obs}}$ 与 $W_{\mathrm{geo}}$。这些权重连同来自双视角的体素特征一并交由权重引导体素精修器，以执行自适应特征融合与精修。最后，对精修后的特征 $V_{\mathrm{fine}}$ 进行上采样与线性投影，以生成密集的语义体素预测结果 $Y$。三个模块的详细示意图见附录图4。

## 视图变换

在现有视图变换方法（Li et al. 2023a; Yu et al. 2024）的基础上，我们引入地理空间线索以构建观测体素张量 $V_{obs} \in R^{X \times Y \times Z \times C}$，其中 X、Y 和 Z 为空间维度，C 为特征维度。给定观测特征 $F_{obs}$、地理空间特征 $F_{geo}$、深度图 D 以及查询提案 P，我们首先参考 LSS 方法（Philion and Fidler 2020）估计深度分布。该深度分布与 $F_{obs}$ 相结合以构建三维特征 $F_{3d}$，随后将其投影至体素网格得到 $V_{obs}$。接着，我们以 P 作为查询向量，在 $F_{geo}$ 上执行可变形交叉注意力机制，使 $V_{obs}$ 能够有效融合地理空间上下文信息。最后，将 $V_{obs}$ 输入稀疏编码器（Wang et al. 2025b），以高效编码非空体素。

## 双先验加权分类器

双先验加权分类器从体素提议 $P \in R^{X \times Y \times Z}$ 与二维语义先验 $S_{osm}$ 中估计出两个互补的体积权重场，即观测权重 $W_{obs}$ 与地理空间权重 $W_{geo}$。观测权重表征了各体素处观测证据的强度，而地理空间权重则调控结构化空间线索的贡献程度。二者协同实现了空间自适应的体素级融合。 观测权重：观测分支基于 $P$ 中编码的局部空间线索，推导出逐个体素的可靠性度量。一个轻量级 3D CNN 用于预测对应的软权重：

$$
W _ {\mathrm{obs}} = \sigma (\phi (\mathcal {P})),\tag{1}
$$

其中，$\phi(\cdot)$ 表示卷积投影，$\sigma(\cdot)$ 为 Sigmoid 函数。生成的特征图反映了各体素处可见几何线索的相对强度。地理空间权重 地理空间分支将局部占据密度与结构化先验相结合，用于估计未观测或弱观测区域的软权重。局部密度首先按下式计算：

$$
\text { Density } = \text { AvgConv3D } (\mathcal {P}).\tag{2}
$$

OSM地图$S_{osm}$经编码并提升至三维，以提供道路与建筑布局等静态线索。记$E_{osm}$为提升后的OSM特征。密度、$E_{osm}$与$W_{obs}$通过可学习投影$\psi(\cdot)$进行融合，以预测。

$$
U _ {\mathrm{base}} = \sigma (\psi ([ \mathrm{Density}, E _ {\mathrm{osm}}, W _ {\mathrm{obs}} ])).\tag{3}
$$

未观测区域因子 $U_{factor} = 1 - W_{obs}$ 用于抑制已充分观测区域的冗余引导，而类别感知缩放则强化富含地理空间信息的类别：

$$
\widetilde {W} _ {\mathrm{geo}} = U _ {\text { factor }} \odot U _ {\text { base }} \odot (r   M _ {\mathrm{rb}} + o   M _ {\text { oth }}),\tag{4}
$$

其中，$M_{rb}$ 为由 $S_{osm}$ 导出的道路与建筑网格单元的二值掩码，$M_{oth} = 1 - M_{rb}$ 为其互补掩码，r 和 o 为对应的缩放系数。因此，初步权重 $\widetilde{W}_{geo}$ 侧重于凸显那些车载观测证据有限且结构合理的区域。互补对齐 为平衡两个权重场，我们在其各自的空间域内对其进行归一化与对齐。我们首先定义二值掩码

$$
M _ {\mathrm{obs}} = \mathbb {I} [ \mathcal {P} > 0 ], \qquad M _ {\mathrm{geo}} = \mathbf {1} - M _ {\mathrm{obs}}.\tag{5}
$$

该对齐操作（i）匹配 $M_{obs}$ 内的 $W_{obs}$ 与 $M_{geo}$ 内的 $\widetilde{W}_{geo}$ 的峰值幅度，（ii）将其联合统计量调整至目标均值，并（iii）将所得值钳位至 [0, 1]：

$$
(W _ {\mathrm{obs}}, W _ {\mathrm{geo}}) \leftarrow \operatorname{Align} (W _ {\mathrm{obs}}, \widetilde {W} _ {\mathrm{geo}}; M _ {\mathrm{obs}}, M _ {\mathrm{geo}}).\tag{6}
$$

该对齐机制促使两类权重形成互补分配：在观测充分的体素中，车载观测证据占主导地位；而在未观测或遮挡区域，则由地理空间引导予以支持。因此，$W_{obs}$ 保留了可靠的车载观测证据，而 $W_{geo}$ 在弱观测区域中对卫星与 OSM 线索起到软门控作用。这些学习得到的权重表征的是相对可靠性而非校准概率，从而使得后续的体素细化模块能够降低与局部观测相冲突的地理空间引导带来的影响。

## 权重引导的体素细化模块

权重引导体素精炼器利用两个互补的软权重场自适应地细化体素特征。该模块包含一个观测导向分支，用于保留车载观测证据；以及一个地理空间导向分支，用于向观测薄弱或发生遮挡的区域引入结构上下文信息。两者的输出经权重引导融合进行整合，随后送入全局三维协调阶段进行处理，以提升空间与语义的一致性。首先，将卫星特征图沿垂直 $(Z)$ 维度进行广播，构建地理空间体素表示 $V_{geo}$ 。随后，精炼器接收 $V_{obs}$ 、$V_{geo}$ 及其对应的权重 $W_{obs}$ 与 $W_{geo}$ 。观测导向分支使用两个堆叠的 $3 \times 3 \times 3$ 卷积块对 $V_{obs}$ 进行处理，记为 $\mathrm{P}_{\mathrm{obs}}(\cdot)$ ：

$$
\overline {{V}} _ {\mathrm{obs}} = \mathrm{P} _ {\mathrm{obs}} (V _ {\mathrm{obs}}),\tag{7}
$$

其中，$\overline{V}_{obs}$ 保留了源自街景的细粒度几何证据。与之并行的地理空间导向分支对街景与卫星特征进行聚合。该分支采用 $5 \times 5 \times 5$ 与 $3 \times 3 \times 3$ 卷积模块，统一记为 $\mathrm{P}_{\mathrm{geo}}(\cdot)$，以捕获更广泛的结构上下文：

$$
\overline {{V}} _ {\text { geo }} = \mathrm{P} _ {\text { geo }} \big ([ V _ {\text { geo }}, V _ {\text { obs }} ] \big),\tag{8}
$$

其中，$\overline{V}_{geo}$ 提供地理空间增强表示，以改善未观测区域的空间连续性。随后，两个分支将依据其学习得到的软可靠性权重进行融合：

$$
V _ {\mathrm{w}} = W _ {\mathrm{obs}} \odot \overline {{V}} _ {\mathrm{obs}} + W _ {\mathrm{geo}} \odot \overline {{V}} _ {\mathrm{geo}},\tag{9}
$$

其中 $\odot$ 表示逐元素乘法。一个轻量级三维融合模块进一步细化 $V_{w}$，以统一两种特征来源。为缓解两个权重之间的尺度不平衡，我们额外计算一种归一化融合：

$$
\begin{array}{l} W _ {\mathrm{sum}} = W _ {\mathrm{obs}} + W _ {\mathrm{geo}}, \\ \overline {{W}} _ {\mathrm{obs}} = \frac {W _ {\mathrm{obs}}}{W _ {\mathrm{sum}}}, \qquad \overline {{W}} _ {\mathrm{geo}} = \frac {W _ {\mathrm{geo}}}{W _ {\mathrm{sum}}}. \end{array}\tag{10}
$$

归一化混合为

$$
V _ {\mathrm{norm}} = \overline {{W}} _ {\mathrm{obs}} \odot V _ {\mathrm{obs}} + \overline {{W}} _ {\mathrm{geo}} \odot V _ {\mathrm{geo}}.\tag{11}
$$

最后，两个融合输出通过固定系数 $\alpha$ 进行组合，随后送入全局三维协调器 $t(\cdot)$，以提升空间与语义的一致性：

$$
V _ {\mathrm{fine}} = t (\alpha V _ {\mathrm{w}} + (1 - \alpha) V _ {\mathrm{norm}}).\tag{12}
$$

## 地理空间BEV投影

为提供稳定且具备地理空间一致性的监督，我们基于三维占用标签$\hat{Y} \in \mathcal{C}^{X \times Y \times Z}$构建鸟瞰图（BEV）语义地图。由于静态结构相较于瞬态目标能提供更可靠的俯视线索，我们在投影时抑制动态类别，并着重保留地理空间上稳定的几何特征。具体而言，通过对有效高度范围内的每一个垂直列$(x, y)$进行扫描，并选取优先级最高的静态类别，构建出BEV目标$\hat{\mathrm{B}} \in \mathcal{C}^{X \times Y}$。我们采用面向特定数据集的优先级顺序：(i) 高层结构，涵盖建筑、植被与树干；(ii) 中层要素，涵盖栅栏、立柱与标识牌；(iii) 地面层级类别，涵盖道路、人行道及地表地形。该基于优先级的投影方法能够生成时间维度上稳定的目标，且在语义层面与卫星影像保持兼容。一个轻量级BEV任务头根据地理空间特征$F_{\mathrm{geo}}$预测语义地图$B$，并利用交叉熵损失以$\hat{\mathrm{B}}$为监督信号进行约束：

$$
\mathcal {L} _ {\mathrm{bev}} = \mathrm{CE} (\mathrm{B}, \hat {\mathrm{B}}).\tag{13}
$$

![](images/3.jpg)  

Figure 3: Qualitative comparisons on the SemanticKITTI validation set.

该辅助目标旨在促进三维体素推理与地理空间语义之间的空间一致性。OSM先验仅用于刻画静态场景结构，因为时不变的地图信息无法可靠表征动态物体。对动态类别的抑制操作仅限于地理空间分支，不会影响主街景预测流；因此，动态类别的推断仍完全基于车载观测数据。

## 训练损失

在GeoScene框架中，我们采用MonoScene（Cao and de Charette 2022）中的场景类别亲和损失，以同时优化精确率、召回率和特异度。语义场景补全损失如下：

$$
\mathcal {L} _ {s s c} = \lambda_ {s} \mathcal {L} _ {s c a l} ^ {s e m} + \lambda_ {g} \mathcal {L} _ {s c a l} ^ {g e o} + \lambda_ {c e} \mathcal {L} _ {c e} + \lambda_ {d} \mathcal {L} _ {d}.\tag{14}
$$

经过初步实验，我们分别设置 $\lambda_{s}=1$ , $\lambda_{g}=1$ , $\lambda_{ce}=3$ 与 $\lambda_{d}=1$ 。总体训练损失函数如下所示：

$$
\mathcal {L} = \mathcal {L} _ {s s c} + \lambda_ {b e v} \mathcal {L} _ {b e v},\tag{15}
$$

其中 $\lambda_{bev}$ 设为 1.5。

## 实验

我们在两项室外语义场景补全（SSC）基准上对 GeoScene 进行评估：SemanticKITTI (Behley et al. 2019; Geiger, Lenz, and Urtasun 2012) 与 SSCBench-KITTI-360 (Li et al. 2023b; Liao, Xie, and Geiger 2022)。为保障可复现性，补充材料详细提供了基准数据与地理空间先验的来源、预处理流程、坐标对齐方式及类别映射关系，并附上了实现配置、超参数设置，以及额外的消融、鲁棒性与定性实验。

## 数据集

SemanticKITTI 包含 20 个语义类别，划分为 10 个训练序列、1 个验证序列和 11 个测试序列。由于官方测试划分未提供 GPS 信息，我们仅在具备 GPS 信息的序列上进行训练（排除第 03 号序列），并在验证集上报告结果。SSCI Bench-KITTI-360 包含 19 个语义类别，划分为 7 个训练序列、1 个验证序列和 1 个测试序列。我们遵循其官方划分，并在测试集上报告结果。这两个基准数据集均采用下文所述的相同地理空间数据采集与配准流程。

地理空间数据与对齐。我们于2026年1月27日通过Mapbox服务获取卫星影像，并通过Overpass接口查询OSM矢量要素（Olbricht 2015; OpenStreetMap contributors 2017）。访问Mapbox影像仅需借助注册免费账户所获的常规访问令牌；无需调用特定项目或特权数据服务。针对每一帧，基准数据集的GPS/IMU位姿划定了一个以自车为中心的$51.2 \, m \times 51.2 \, m$区域。将卫星图像切片与栅格化OSM地图缩放至$512 \times 512$像素，使处理后的地面平面分辨率为0.1米/像素，而非数据提供商原生的地面采样距离。GPS坐标被转换至统一的度量坐标系中，相对于自车位置进行平移，并依据记录的航向角进行旋转，从而生成与车辆朝向对齐的输入数据。为确保结果可复现，补充材料提供了代表性卫星图像切片及其对应的栅格化OSM地图、用于对齐的坐标变换脚本，以及详细的检索记录与服务版本元数据。

## 定性结果

图3基于SemanticKITTI验证集中的典型场景，对GeoScene与CGFormer及SGFormer进行了定性比较。各行依次展示行车图像、卫星图像裁剪、栅格化OSM先验、各对比方法的预测结果、本文结果以及真实标注。黄色圆圈标示了CGFormer出现目标缺失、结构碎片化或空间结构不连贯的区域，红色圆圈则指出SGFormer对应的失效区域；GeoScene结果中的同色圆圈标记了用于直接对比的位置。综合上述示例，GeoScene恢复了更为连续的道路与人行道布局，更好地保留了大型静态区域的边界，并有效减少了孤立或碎片化的预测。差异在道路边界、交叉口以及被遮挡或仅从车载视角弱观测的区域尤为明显。这些示例表明，卫星影像外观与结构化OSM信息能够为相机视野之外的大型静态结构补全提供互补的上下文线索。视觉上的提升与表1中的各类别结果一致，尤其在道路、人行道、建筑物、植被与地形方面表现显著。

<table><tr><td>Methods</td><td>IoU</td><td>mIoU</td><td>Geo-mIoU</td><td>road†</td><td>sidewalk†</td><td>parking†</td><td>other-grnd†</td><td>building†</td><td>car</td><td>truck</td><td>bicycle</td><td>motorcycle</td><td>other-vehicle</td><td>vegetation†</td><td>trunk</td><td>terrain†</td><td>person</td><td>bicyclist</td><td>motorcyclist</td><td>fence</td><td>pole</td><td>traf.-sign</td></tr><tr><td>MonoScene[CVPR&#x27;22]</td><td>36.86</td><td>11.08</td><td>22.80</td><td>56.5</td><td>26.7</td><td>14.3</td><td>0.5</td><td>14.1</td><td>23.3</td><td>7.0</td><td>0.6</td><td>0.5</td><td>1.5</td><td>17.9</td><td>2.8</td><td>29.6</td><td>1.9</td><td>1.2</td><td>0.0</td><td>5.8</td><td>4.1</td><td>2.3</td></tr><tr><td>VoxFormer[CVPR&#x27;23]</td><td>44.15</td><td>13.35</td><td>25.56</td><td>53.6</td><td>26.5</td><td>19.7</td><td>0.4</td><td>19.5</td><td>26.5</td><td>7.3</td><td>1.3</td><td>0.6</td><td>7.8</td><td>26.1</td><td>6.1</td><td>33.1</td><td>1.9</td><td>2.0</td><td>0.0</td><td>7.3</td><td>9.2</td><td>4.9</td></tr><tr><td>Symphonize[CVPR&#x27;24]</td><td>41.92</td><td>14.89</td><td>25.49</td><td>56.4</td><td>27.6</td><td>15.3</td><td>1.0</td><td>21.6</td><td>28.7</td><td>20.4</td><td>2.5</td><td>2.8</td><td>13.9</td><td>25.7</td><td>6.6</td><td>30.9</td><td>3.5</td><td>2.2</td><td>0.0</td><td>8.4</td><td>9.6</td><td>5.8</td></tr><tr><td>H2GFormer[AAAI&#x27;24]</td><td>44.69</td><td>14.29</td><td>27.52</td><td>57.0</td><td>29.4</td><td>21.7</td><td>0.3</td><td>20.5</td><td>28.2</td><td>6.8</td><td>1.0</td><td>0.9</td><td>9.3</td><td>27.4</td><td>7.8</td><td>36.3</td><td>1.2</td><td>0.1</td><td>0.0</td><td>8.0</td><td>9.9</td><td>5.8</td></tr><tr><td>CGFormer[NIPS&#x27;24]</td><td>45.99</td><td>16.87</td><td>29.83</td><td>65.5</td><td>32.3</td><td>20.8</td><td>0.2</td><td>23.5</td><td>34.3</td><td>19.4</td><td>4.6</td><td>2.7</td><td>7.7</td><td>26.9</td><td>8.8</td><td>39.5</td><td>2.4</td><td>4.1</td><td>0.0</td><td>9.2</td><td>10.7</td><td>7.8</td></tr><tr><td>VLScene[AAAI&#x27;25]</td><td>44.69</td><td>17.83</td><td>29.29</td><td>63.1</td><td>31.1</td><td>24.4</td><td>0.2</td><td>24.9</td><td>33.4</td><td>30.7</td><td>1.8</td><td>3.6</td><td>18.3</td><td>26.0</td><td>8.1</td><td>35.3</td><td>4.3</td><td>2.6</td><td>0.0</td><td>12.1</td><td>11.9</td><td>6.3</td></tr><tr><td>SGFormer[CVPR&#x27;25]</td><td>45.01</td><td>16.68</td><td>29.35</td><td>60.9</td><td>31.5</td><td>19.3</td><td>2.1</td><td>26.1</td><td>32.2</td><td>20.3</td><td>3.0</td><td>3.1</td><td>11.6</td><td>27.1</td><td>8.3</td><td>38.5</td><td>3.7</td><td>1.5</td><td>0.0</td><td>9.3</td><td>11.6</td><td>7.2</td></tr><tr><td>Ocean[AAAI&#x27;26]</td><td>46.40</td><td>17.39</td><td>30.56</td><td>66.1</td><td>34.3</td><td>21.9</td><td>0.1</td><td>23.4</td><td>34.0</td><td>19.3</td><td>3.2</td><td>2.0</td><td>15.3</td><td>28.1</td><td>8.9</td><td>40.0</td><td>3.7</td><td>1.2</td><td>0.0</td><td>10.3</td><td>10.8</td><td>7.8</td></tr><tr><td>GeoScene</td><td>46.58</td><td>18.76</td><td>32.56</td><td>66.7</td><td>36.2</td><td>22.3</td><td>1.8</td><td>30.1</td><td>34.0</td><td>32.3</td><td>1.1</td><td>2.9</td><td>13.9</td><td>30.3</td><td>9.1</td><td>40.5</td><td>2.7</td><td>2.1</td><td>0.0</td><td>10.8</td><td>11.8</td><td>7.9</td></tr></table>

Table 1: Quantitative results on the SemanticKITTI validation set. The best and second-best results are shown in bold and underlined, respectively. $\dagger$ represents the geospatial category selection used by SGFormer.

<table><tr><td>Methods</td><td>IoU</td><td>mIoU</td><td>Geo-mIoU</td><td>car</td><td>bicycle</td><td>motocycle</td><td>truck</td><td>other-vehicle</td><td>person</td><td>road†</td><td>parking†</td><td>sidewalk†</td><td>other-grnd†</td><td>building†</td><td>fence</td><td>vegetation†</td><td>terrain†</td><td>pole</td><td>traf.-sign</td><td>other-struct.†</td><td>other-obj.</td></tr><tr><td>MonoScene[CVPR&#x27;22]</td><td>37.87</td><td>12.31</td><td>21.40</td><td>19.3</td><td>0.4</td><td>0.6</td><td>8.0</td><td>2.0</td><td>0.9</td><td>48.4</td><td>11.4</td><td>28.1</td><td>3.3</td><td>32.9</td><td>3.5</td><td>26.2</td><td>16.8</td><td>6.9</td><td>5.7</td><td>4.2</td><td>3.1</td></tr><tr><td>VoxFormer[CVPR&#x27;23]</td><td>38.76</td><td>11.91</td><td>20.68</td><td>17.8</td><td>1.2</td><td>0.9</td><td>4.6</td><td>2.1</td><td>1.6</td><td>47.0</td><td>9.7</td><td>27.2</td><td>2.9</td><td>31.2</td><td>5.0</td><td>29.0</td><td>14.7</td><td>6.5</td><td>6.9</td><td>3.8</td><td>2.4</td></tr><tr><td>OccFormer[ICCV&#x27;23]</td><td>40.27</td><td>13.81</td><td>24.59</td><td>22.6</td><td>0.7</td><td>0.3</td><td>9.9</td><td>3.8</td><td>2.8</td><td>54.3</td><td>13.4</td><td>31.5</td><td>3.6</td><td>36.4</td><td>4.8</td><td>31.0</td><td>19.5</td><td>7.8</td><td>8.5</td><td>7.0</td><td>4.6</td></tr><tr><td>Symphonies[CVPR&#x27;24]</td><td>44.12</td><td>18.58</td><td>25.98</td><td>30.0</td><td>1.9</td><td>5.9</td><td>25.1</td><td>12.1</td><td>8.2</td><td>54.9</td><td>13.8</td><td>32.8</td><td>6.9</td><td>35.1</td><td>8.6</td><td>38.3</td><td>11.5</td><td>14.0</td><td>9.6</td><td>14.4</td><td>11.3</td></tr><tr><td>CGFormer[NIPS&#x27;24]</td><td>48.07</td><td>20.05</td><td>30.49</td><td>29.9</td><td>3.4</td><td>4.0</td><td>17.6</td><td>6.8</td><td>6.6</td><td>63.9</td><td>17.2</td><td>40.7</td><td>5.5</td><td>42.7</td><td>8.2</td><td>38.8</td><td>24.9</td><td>16.2</td><td>17.5</td><td>10.2</td><td>6.8</td></tr><tr><td>VLScene[AAAI&#x27;25]</td><td>46.08</td><td>19.10</td><td>32.27</td><td>29.0</td><td>4.7</td><td>7.7</td><td>18.3</td><td>7.6</td><td>7.4</td><td>60.1</td><td>17.4</td><td>39.0</td><td>6.0</td><td>42.1</td><td>9.6</td><td>36.5</td><td>24.8</td><td>17.0</td><td>18.8</td><td>10.5</td><td>6.5</td></tr><tr><td>SGFormer[CVPR&#x27;25]</td><td>46.35</td><td>18.30</td><td>29.01</td><td>27.8</td><td>0.9</td><td>2.6</td><td>10.7</td><td>5.7</td><td>4.3</td><td>61.0</td><td>13.2</td><td>37.0</td><td>5.1</td><td>43.1</td><td>7.5</td><td>39.0</td><td>24.9</td><td>15.8</td><td>16.9</td><td>8.9</td><td>5.3</td></tr><tr><td>EGS[TIP&#x27;26]</td><td>48.61</td><td>19.74</td><td>29.89</td><td>30.4</td><td>2.0</td><td>3.6</td><td>12.6</td><td>9.5</td><td>14.3</td><td>63.4</td><td>34.3</td><td>37.6</td><td>5.1</td><td>34.4</td><td>9.8</td><td>32.1</td><td>20.4</td><td>17.0</td><td>9.7</td><td>11.8</td><td>7.3</td></tr><tr><td>Ocean[AAAI&#x27;26]</td><td>48.19</td><td>20.28</td><td>33.46</td><td>29.3</td><td>3.7</td><td>4.6</td><td>15.1</td><td>7.7</td><td>6.8</td><td>63.7</td><td>17.0</td><td>40.9</td><td>5.0</td><td>43.7</td><td>8.9</td><td>39.2</td><td>24.7</td><td>16.7</td><td>19.2</td><td>10.8</td><td>8.3</td></tr><tr><td>GeoScene</td><td>49.46</td><td>21.59</td><td>34.89</td><td>29.7</td><td>5.1</td><td>3.6</td><td>22.4</td><td>8.8</td><td>8.3</td><td>64.9</td><td>17.5</td><td>39.9</td><td>7.2</td><td>47.9</td><td>10.0</td><td>41.5</td><td>25.3</td><td>16.7</td><td>18.4</td><td>13.5</td><td>7.9</td></tr></table>

Table 2: Quantitative results on the SSCBench-KITTI-360 test set. The best and second-best results are shown in bold and underlined, respectively. $\dagger$ represents the geospatial category selection used by SGFormer.

<table><tr><td>Method</td><td>mIoU</td><td>Geo-mIoU</td><td>Time (s)</td><td>Params (M)</td></tr><tr><td>MonoScene*</td><td>12.22</td><td>23.12</td><td>0.291</td><td>136.2</td></tr><tr><td>VoxFormer*</td><td>13.88</td><td>25.84</td><td>0.278</td><td>61.7</td></tr><tr><td>BRGScene*</td><td>16.37</td><td>28.53</td><td>0.306</td><td>165.2</td></tr><tr><td>CGFormer*</td><td>17.12</td><td>29.61</td><td>0.225</td><td>125.8</td></tr><tr><td>VLScene*</td><td>17.63</td><td>30.13</td><td>0.235</td><td>51.2</td></tr><tr><td>SGFormer</td><td>16.68</td><td>29.35</td><td>-</td><td>126.9</td></tr><tr><td>GeoScene</td><td>18.76</td><td>32.56</td><td>0.186</td><td>82.0</td></tr></table>

Table 3: Comparison of accuracy and computational efficiency. \* denotes existing methods augmented with the same geospatial priors for a fair comparison.

<table><tr><td rowspan="2">Variant</td><td rowspan="2">Sat.</td><td rowspan="2">OSM</td><td colspan="2">DPWC</td><td rowspan="2">WGVR</td><td rowspan="2">IoU</td><td rowspan="2">mIoU</td></tr><tr><td> $W_{\text{Obs}}$ </td><td> $W_{\text{Geo}}$ </td></tr><tr><td>Base</td><td></td><td></td><td></td><td></td><td></td><td>44.13</td><td>15.98</td></tr><tr><td>1</td><td>√</td><td></td><td></td><td></td><td></td><td>44.35</td><td>16.32</td></tr><tr><td>2</td><td>√</td><td>√</td><td></td><td></td><td></td><td>44.26</td><td>16.67</td></tr><tr><td>3</td><td>√</td><td>√</td><td>√</td><td></td><td></td><td>44.58</td><td>17.21</td></tr><tr><td>4</td><td>√</td><td>√</td><td></td><td>√</td><td></td><td>44.13</td><td>17.48</td></tr><tr><td>5</td><td>√</td><td>√</td><td>√</td><td>√</td><td></td><td>45.32</td><td>17.87</td></tr><tr><td>6</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td><td>46.58</td><td>18.76</td></tr></table>

Table 4: Ablation study of the architecture components.

<table><tr><td>Building</td><td>Road</td><td>Geo-mIoU</td><td>mIoU</td><td>IoU</td></tr><tr><td>√</td><td>✕</td><td>30.93</td><td>17.13</td><td>45.05</td></tr><tr><td>✕</td><td>√</td><td>31.46</td><td>17.97</td><td>45.47</td></tr><tr><td>√</td><td>√</td><td>32.56</td><td>18.76</td><td>46.58</td></tr></table>

Table 5: Ablation of OSM categories.

<table><tr><td>Shift</td><td>Geo-mIoU</td><td>mIoU</td><td>IoU</td></tr><tr><td>0 m</td><td>32.56</td><td>18.76</td><td>46.58</td></tr><tr><td>0.5 m</td><td>31.31</td><td>18.23</td><td>45.99</td></tr><tr><td>1 m</td><td>30.71</td><td>17.99</td><td>45.64</td></tr><tr><td>2 m</td><td>28.96</td><td>17.31</td><td>44.74</td></tr><tr><td>5 m</td><td>26.32</td><td>16.17</td><td>42.15</td></tr></table>

Table 6: Satellite translation error.

<table><tr><td>Angle</td><td>Geo-mIoU</td><td>mIoU</td><td>IoU</td></tr><tr><td> $0^{\circ}$ </td><td>32.56</td><td>18.76</td><td>46.58</td></tr><tr><td> $1^{\circ}$ </td><td>31.24</td><td>18.22</td><td>45.98</td></tr><tr><td> $2^{\circ}$ </td><td>30.35</td><td>17.85</td><td>45.57</td></tr><tr><td> $5^{\circ}$ </td><td>27.08</td><td>16.54</td><td>43.90</td></tr><tr><td> $10^{\circ}$ </td><td>25.14</td><td>15.12</td><td>41.30</td></tr></table>

Table 7: Satellite heading error.

## 定量结果

表1在SemanticKITTI验证集上对比了GeoScene与现有方法。GeoScene取得了最佳的整体性能，IoU为46.58%，mIoU为18.76%，Geo-mIoU为32.56%。与各指标已有最优结果相比，GeoScene的IoU、mIoU和Geo-mIoU分别提升了0.18、0.93和2.00个百分点。此类提升在大尺度静态类别中尤为显著，GeoScene在道路、人行道、建筑、植被和地形上均取得了最高IoU。值得注意的是，其建筑类别IoU达30.1%，较此前最优结果高出4.0个百分点。上述结果印证了地理空间先验在提升整体场景补全与空间持久结构重建方面的有效性。表2汇报了SSCBench-KITTI-360测试集的结果。GeoScene再次夺得最佳综合性能，各项指标分别达到49.46%（IoU）、21.59%（mIoU）与34.89%（Geo-mIoU）。这些成绩分别领先于已有最强结果1.27、1.31和1.43个百分点。GeoScene同样持续优化了大型静态区域的重建质量，覆盖道路、建筑、围栏、植被及地形。其中，建筑类IoU由原先最优的43.7%跃升至47.9%。双基准数据集上一致性的性能跨越证实了GeoScene的优势具备跨数据集泛化能力。表3展示了与经地理空间增强的基线方法的对照实验。对于标注\*的各类方法，我们在完整保留原始基线架构的前提下，引入统一的卫星影像与OSM先验，并借助轻量级特征融合层完成交互。所有变体均基于相同的数据划分、地理空间预处理步骤与训练协议重训。在该配置下，GeoScene斩获最优性能，mIoU与Geo-mIoU分别录得18.76%与32.56%，充分彰显其在深度挖掘地理空间先验方面的显著优势。

## 消融实验

架构组件消融实验。如表4所示，引入卫星影像使mIoU从15.98%提升至16.32%，验证了互补的俯视外观线索的有效性。添加结构化的OSM先验后，mIoU进一步增至16.67%；尽管IoU基本未变，这表明OSM主要在自适应融合前增强了语义识别能力。当同时提供两种地理空间输入时，单独启用观测分支与地理空间加权分支可分别取得17.21%和17.48%的mIoU。地理空间分支带来的更大语义增益体现了结构化先验在弱观测区域中的价值，而观测分支则有助于保留平台搭载视角的观测证据。联合两种权重可使结果提升至17.87%的mIoU和45.32%的IoU，优于单一分支，证实了二者的互补作用。最后，WGVR模块额外带来mIoU提升0.89、IoU提升1.26，最终达到18.76%的mIoU和46.58%的IoU。总体而言，完整模型较基线提升了2.78个mIoU点和2.45个IoU点，表明地理空间输入、双先验加权以及体素细化均发挥了递进式贡献，其中WGVR在几何补全方面带来的增益最为显著。

消融与鲁棒性分析。如表5至表7所示，融合道路与建筑先验取得了最优性能，分别达到32.56 Geo-mIoU、18.76 mIoU和46.58 IoU。仅依赖道路的配置始终优于仅依赖建筑的配置，而两者的组合在三项指标上均带来进一步增益，证实了道路拓扑结构与建筑几何形态能够提供互补的结构线索。扰动实验进一步表明，当GPS/IMU精度下降时，GeoScene模型的性能呈渐进式衰减而非灾难性崩溃。在0.5 m或1°的轻微误差下，mIoU仅分别下降0.53与0.54个点；即便施加5 m或10°的严重扰动，模型仍能维持16.17与15.12的mIoU，以及42.15与41.30的IoU。上述结果表明，地理空间对齐精度的降低会逐步削弱外部先验的效用，而平台自身观测通路则提供了一种后备补偿机制，有效避免了模型在定位性能降级时发生突发性失效。

## 结论

本文提出了GeoScene，一种用于超出车载视场范围的三维语义场景补全的地理先验引导框架。与将外部信息视为硬约束的做法不同，GeoScene通过引入经学习的体素级软可靠性权重，将卫星影像与结构化的OpenStreetMap线索相融合。双先验加权分类器负责评估车载观测与地理先验指引之间的互补可靠性，权重引导体素细化模块则依据这些权重自适应地整合两种特征源。在SemanticKITTI与SSCBench-KITTI-360数据集上的实验表明，该方法在地理先验辅助设定下取得了最先进的性能。

## References

Bae, J.; Ha, J.; and Kim, H. Y. 2025. Three Cars Approaching within 100m! Enhancing Distant Geometry by Tri-Axis Voxel Scanning for Camera-based Semantic Scene Completion. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 11939–11948.

Behley, J.; Garbade, M.; Milioto, A.; Quenzel, J.; Behnke, S.; Stachniss, C.; and Gall, J. 2019. Semantickitti: A dataset for semantic scene understanding of lidar sequences. In ICCV, 9297–9307.

Bhat, S. F.; Alhashim, I.; and Wonka, P. 2021. Adabins: Depth estimation using adaptive bins. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, 4009–4018.

Cao, A.-Q.; and de Charette, R. 2022. MonoScene: Monocular 3D Semantic Scene Completion. In CVPR.

Chen, C.; Wang, Z.; Sheng, T.; Jiang, Y.; Li, Y.; Cheng, P.; Zhang, L.; Chen, K.; Hu, Y.; Yang, X.; et al. 2025. SA-Occ: Satellite-Assisted 3D Occupancy Prediction in Real World. arXiv preprint arXiv:2503.16399.

Fu, Z.; Guo, Y.; Chen, M.; Hu, Q.; Laga, H.; Boussaid, F.; and Bennamoun, M. 2025. WSSIC-Net: Weakly-Supervised Semantic Instance Completion of 3D Point Cloud Scenes. IEEE Transactions on Image Processing, 34: 2008–2019.

Geiger, A.; Lenz, P.; and Urtasun, R. 2012. Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite. In CVPR.

Guo, X.; Hu, J.; Hu, J.; Bao, H.; and Zhang, G. 2025. SG-Former: Satellite-Ground Fusion for 3D Semantic Scene Completion. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 11929–11938.

He, K.; Zhang, X.; Ren, S.; and Sun, J. 2016. Deep residual learning for image recognition. In CVPR, 770–778.

Hu, S.; Feng, M.; Nguyen, R. M.; and Lee, G. H. 2018. Cvmnet: Cross-view matching network for image-based ground-to-aerial geo-localization. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 7258–7267.

Huang, Y.; Zheng, W.; Zhang, Y.; Zhou, J.; and Lu, J. 2023. Tri-perspective view for vision-based 3d semantic occupancy prediction. In CVPR, 9223–9232.

Jiang, H.; Cheng, T.; Gao, N.; Zhang, H.; Lin, T.; Liu, W.; and Wang, X. 2024. Symphonize 3d semantic scene completion with contextual instance queries. In CVPR, 20258–20267.

Li, B.; Deng, J.; Zhang, W.; Liang, Z.; Du, D.; Jin, X.; and Zeng, W. 2024. Hierarchical temporal context learning for camera-based semantic scene completion. In European Conference on Computer Vision, 131–148. Springer.

Li, B.; Sun, Y.; Jin, X.; Zeng, W.; Zhu, Z.; Wang, X.; Zhang, Y.; Okae, J.; Xiao, H.; and Du, D. 2023a. Stereocene: Bev-assisted stereo matching empowers 3d semantic scene completion. arXiv preprint arXiv:2303.13959.

Li, Y.; Li, S.; Liu, X.; Gong, M.; Li, K.; Chen, N.; Wang, Z.; Li, Z.; Jiang, T.; Yu, F.; Wang, Y.; Zhao, H.; Yu, Z.; and Feng, C. 2023b. SSCBench: Monocular 3D Semantic Scene Completion Benchmark in Street Views. arXiv preprint arXiv:2306.09001.

Li, Y.; Yu, Z.; Choy, C.; Xiao, C.; Alvarez, J. M.; Fidler, S.; Feng, C.; and Anandkumar, A. 2023c. VoxFormer: Sparse Voxel Transformer for Camera-based 3D Semantic Scene Completion. In CVPR.

Liao, Y.; Xie, J.; and Geiger, A. 2022. KITTI-360: A Novel Dataset and Benchmarks for Urban Scene Understanding in 2D and 3D. TPAMI.

Lin, T.-Y.; Dollár, P.; Girshick, R.; He, K.; Hariharan, B.; and Belongie, S. 2017. Feature pyramid networks for object detection. In CVPR, 2117–2125.

Mapbox. 2024. Mapbox GL JS: JavaScript library for interactive maps. Version 3.16.

Mei, J.; Yang, Y.; Wang, M.; Zhu, J.; Ra, J.; Ma, Y.; Li, L.; and Liu, Y. 2024. Camera-based 3d semantic scene completion with sparse guidance network. IEEE Transactions on Image Processing.

Olbricht, R. M. 2015. Data Retrieval for Small Spatial Regions in OpenStreetMap. In Jokar Arsanjani, J.; Zipf, A.; Mooney, P.; and Helbich, M., eds., OpenStreetMap in GI-Science: Experiences, Research, and Applications, Lecture Notes in Geoinformation and Cartography, 101–122. Cham: Springer. ISBN 978-3-319-14280-7.

OpenStreetMap contributors. 2017. Planet dump retrieved from https://planet.osm.org. https://www.openstreetmap.org.

Philion, J.; and Fidler, S. 2020. Lift, splat, shoot: Encoding images from arbitrary camera rigs by implicitly unprojecting to 3d. In ECCV, 194–210. Springer.

Roldao, L.; de Charette, R.; and Verroust-Blondet, A. 2020. Lmscnet: Lightweight multiscale 3d semantic completion. In 3DV, 111–119. IEEE.

Sarlin, P.-E.; Trulls, E.; Pollefeys, M.; Hosang, J.; and Lynen, S. 2024. Snap: Self-supervised neural maps for visual positioning and semantic understanding. Advances in Neural Information Processing Systems, 36.

Shamsafar, F.; Woerz, S.; Rahim, R.; and Zell, A. 2022. Mobilestereonet: Towards lightweight deep networks for stereo matching. In Proceedings of the ieee/cvf winter conference on applications of computer vision, 2417–2426.

Shi, Y.; Yu, X.; Liu, L.; Campbell, D.; Koniusz, P.; and Li, H. 2022. Accurate 3-DoF camera geo-localization via ground-to-satellite image matching. IEEE transactions on pattern analysis and machine intelligence, 45(3): 2682–2697.

Song, S.; Yu, F.; Zeng, A.; Chang, A. X.; Savva, M.; and Funkhouser, T. 2017. Semantic scene completion from a single depth image. In CVPR, 1746–1754.

Wang, A.; Chen, H.; Lin, Z.; Han, J.; and Ding, G. 2023. RepViT: Revisiting Mobile CNN From ViT Perspective. arXiv:2307.09283.

Wang, M.; Ding, Y.; Liu, Y.; Qin, Y.; Li, R.; and Tang, Z. 2025a. MixSSC: Forward-Backward Mixture for Vision-based 3D Semantic Scene Completion. IEEE Transactions on Circuits and Systems for Video Technology.

Zhu, X.; Su, W.; Lu, L.; Li, B.; Wang, X.; and Dai, J. 2020. Deformable DETR: Deformable Transformers for End-to-End Object Detection. In ICLR.

Wang, M.; Pi, H.; Li, R.; Qin, Y.; Tang, Z.; and Li, K. 2025b. VLScene: Vision-Language Guidance Distillation for Camera-Based 3D Semantic Scene Completion. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, 7808–7816.

Wang, S.; Yu, J.; Li, W.; Liu, W.; Liu, X.; Chen, J.; and Zhu, J. 2024a. Not all voxels are equal: Hardness-aware semantic scene completion with self-distillation. In CVPR, 14792–14801.

Wang, W.; Cui, Y.; Lin, X.; Li, Z.; and Fang, Z. 2026. Towards 3D object-centric feature learning for semantic scene completion. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, 10136–10144.

Wang, X.; Xu, R.; Cui, Z.; Wan, Z.; and Zhang, Y. 2024b. Fine-grained cross-view geo-localization using a correlation-aware homography estimator. Advances in Neural Information Processing Systems, 36.

Wang, Y.; and Tong, C. 2024. H2gformer: Horizontal-to-global voxel transformer for 3d semantic scene completion. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, 5722–5730.

Wei, Y.; Zhao, L.; Zheng, W.; Zhu, Z.; Zhou, J.; and Lu, J. 2023. Surroundocc: Multi-camera 3d occupancy prediction for autonomous driving. In ICCV, 21729–21740.

Xia, Z.; Booij, O.; and Kooij, J. F. 2023. Convolutional cross-view pose estimation. IEEE Transactions on Pattern Analysis and Machine Intelligence.

Xiao, H.; Kang, W.; Guo, Y.; Liu, H.; and He, Y. 2026. Enhanced Geometry and Semantics for Camera-Based 3D Semantic Scene Completion. IEEE Transactions on Image Processing, 35: 1–13.

Ye, J.; Luo, Q.; Yu, J.; Zhong, H.; Zheng, Z.; He, C.; and Li, W. 2024a. SG-BEV: Satellite-Guided BEV Fusion for Cross-View Semantic Segmentation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 27748–27757.

Ye, J.; Lv, Z.; Li, W.; Yu, J.; Yang, H.; Zhong, H.; and He, C. 2024b. Cross-view image geo-localization with Panorama-BEV Co-Retrieval Network. In European Conference on Computer Vision, 74–90. Springer.

Yu, Z.; Zhang, R.; Ying, J.; Yu, J.; Hu, X.; Luo, L.; Cao, S.-Y.; and Shen, H.-L. 2024. Context and Geometry Aware Voxel Transformer for Semantic Scene Completion. In Advances in Neural Information Processing Systems.

Zhang, Y.; Zhu, Z.; and Du, D. 2023. OccFormer: Dual-path Transformer for Vision-based 3D Semantic Occupancy Prediction. arXiv preprint arXiv:2304.05316.

Zheng, Y.; Li, X.; Li, P.; Zheng, Y.; Jin, B.; Zhong, C.; Long, X.; Zhao, H.; and Zhang, Q. 2024. Monoocc: Digging into monocular semantic occupancy prediction. arXiv preprint arXiv:2403.08766.

## Additional Implementation and Experimental Details

This appendix provides implementation details and supporting analyses omitted from the main paper because of space constraints. It covers geospatial preprocessing, module-level ablations, robustness tests, additional qualitative results, and representative failure cases. Benchmark descriptions and aggregate results reported in the main text are not repeated.

## Geospatial Data Preparation

Sources and temporal metadata. We retrieved the satellite crops from the Mapbox satellite imagery service and queried OpenStreetMap (OSM) vectors through the Overpass interface at 2026-01-27T00:00:00Z (27 January 2026, UTC). Access to Mapbox used a standard token obtained by registering a free Mapbox account; the token itself is a private credential and is therefore not included in the supplementary material. The satellite crops correspond to the imagery served by Mapbox at retrieval time, because the interface does not expose acquisition timestamps for individual source images or a fixed native-imagery version. Likewise, the OSM data represent the database state returned by Overpass at the recorded retrieval time rather than a separately named snapshot. We provide the retrieval timestamp and applicable service metadata so that the provenance and temporal scope of the geospatial inputs are explicit.

Crop scale and processed resolution. For each frame, the benchmark GPS/IMU pose defines an ego-centred region of $51.2 \, m \times 51.2 \, m$ . We resize both the satellite crop and the rasterized OSM map to $512 \times 512$ pixels. The resulting ground-plane resolution is 0.1 m per pixel. This value describes the processed input rather than the native ground sampling distance of the Mapbox imagery. Both benchmarks use the same crop extent and output resolution.

GPS/IMU-to-map alignment. Let $p_{map}$ denote a satellite pixel or OSM primitive in a common metric map coordinate system. The vehicle position and heading from the benchmark GPS/IMU record are denoted by $p_{ego}$ and $\theta_{ego}$ , respectively. We transform map coordinates into the vehicle-aligned ground plane as

$$
\mathbf {p} _ {\mathrm{veh}} = \mathbf {R} (- \theta_ {\mathrm{ego}}) (\mathbf {p} _ {\mathrm{map}} - \mathbf {p} _ {\mathrm{ego}}),\tag{16}
$$

where $\mathbf{R}(\cdot)$ denotes a two-dimensional rotation matrix. We then crop both geospatial sources around the vehicle and rasterize them on the SSC grid.

OSM mapping and missing coverage. Following the procedural parsing strategy, we assign road-related primitives to road and closed building footprints to building. Unsupported or unmapped locations are assigned to others. These coarse categories serve only as soft auxiliary priors. An all-zero map represents a crop with no valid road or building primitive, whereas partially covered crops retain the available primitives. We do not use ground-truth semantic labels to fill missing map regions. Predictions in these regions therefore rely primarily on onboard observations.

<table><tr><td colspan="3">Cam. Sat. OSM</td><td>Geo-mIoU(‰)</td><td>mIoU(‰)</td><td>IoU(‰)</td></tr><tr><td>√</td><td></td><td></td><td>23.46</td><td>15.98</td><td>44.13</td></tr><tr><td>√</td><td>√</td><td></td><td>25.34 (+1.88)</td><td>16.32 (+0.34)</td><td>44.35 (+0.22)</td></tr><tr><td>√</td><td></td><td>√</td><td>28.44 (+4.98)</td><td>17.12 (+1.14)</td><td>44.98 (+0.85)</td></tr><tr><td>√</td><td>√</td><td>√</td><td>32.56 (+9.10)</td><td>18.76 (+2.78)</td><td>46.58 (+2.45)</td></tr></table>

Table 8: Ablation of view transformation.

Geo-mIoU class definition. Geo-mIoU evaluates semantic completion over large-scale static classes that can be meaningfully associated with geospatial structure. Following the class selection used by SGFormer, the SemanticKITTI subset is road,sidewalk,parking,otherground,building,vegetation,terrain,

whereas the SSCBench-KITTI-360 sub-set is road, parking, sidewalk, other-ground, building, vegetation, terrain, other-structure.

For each benchmark, Geo-mIoU is the unweighted mean of the class-wise IoU values over the corresponding subset. This evaluation subset is distinct from the three-category OSM input representation, which contains only {road, building, others}.

## Training Configuration

We optimize GeoScene with AdamW using an initial learning rate of $10^{-4}$ and a weight decay of 0.01. A multi-step schedule controls the learning rate. Training proceeds for 24 epochs with a batch size of 4 on two NVIDIA A100 GPUs with 80 GB memory. The SSC volume spans $51.2 \, m \times 51.2 \, m \times 6.4 \, m$ and contains $256 \times 256 \times 32$ voxels. SemanticKITTI and SSCBench-KITTI-360 use 20 and 19 output classes, respectively. Unless stated otherwise, we set r = 1.5 and o = 1.0 in the class-aware geospatial scaling term of Eq. (4). This setting assigns greater weight to road and building priors than to other regions. We set the fusion coefficient in Eq. (12) to $\alpha = 0.7$ , thereby placing greater emphasis on the directly weighted fusion $V_{w}$ than on the normalized fusion $V_{norm}$ . We additionally set $\lambda_{bev} = 1.5$ and evaluate its sensitivity below.

## Detailed Module Architecture

Figure 4 complements the overview in Figure 2 by detailing the information flow within each module. The observation stream preserves geometry supported by onboard evidence. The geospatial stream provides satellite and OSM cues for weakly observed regions. DPWC estimates the soft reliability fields that control the voxel-wise contributions of both streams in WGVR.

## Additional Ablation Studies

Complementarity of geospatial sources. Table 8 isolates the contribution of each geospatial source. Adding satellite imagery to the camera-only model increases Geo-mIoU by 1.88 points. Adding OSM alone yields a larger gain of 4.98 points. Combining both sources achieves 32.56% Geo-mIoU, 18.76% mIoU, and 46.58% IoU. These results show that satellite appearance and structured map semantics provide complementary cues.

![](images/4.jpg)  
Figure 4: Detailed architecture of GeoScene. (a) Geo-Aware View Transformation projects observation and geospatial features into the voxel representation. (b) The Dual-Priors Weighted Classifier learns separate soft reliability fields for observation and geospatial cues. (c) The Weights-Guided Voxel Refiner uses these fields to refine and fuse the two feature streams.

<table><tr><td> $\lambda_{\text{bev}}$ </td><td>Geo-mIoU (%)</td><td>mIoU (%)</td><td>IoU (%)</td></tr><tr><td>0</td><td>30.96</td><td>17.45</td><td>45.44</td></tr><tr><td>0.5</td><td>30.36</td><td>17.78</td><td>45.96</td></tr><tr><td>1.0</td><td>30.98</td><td>18.15</td><td>45.87</td></tr><tr><td>1.5</td><td>32.56</td><td>18.76</td><td>46.58</td></tr><tr><td>2.0</td><td>31.43</td><td>18.09</td><td>46.06</td></tr><tr><td>2.5</td><td>30.98</td><td>17.87</td><td>45.38</td></tr></table>

Table 9: Sensitivity to the BEV loss weight $\lambda_{bev}$ .

Figure 6 shows the corresponding qualitative differences. Satellite-only predictions recover the broad scene layout but retain ambiguous boundaries. OSM-only predictions better preserve roads and buildings but lack appearance context. Combining both sources improves the continuity of large static structures and their agreement with the reference layout.

BEV supervision strength. Table 9 examines the strength of BEV supervision. Performance peaks at $\lambda_{bev} = 1.5$ and decreases slightly at larger values. Excessive BEV supervision may therefore compete with voxel-level SSC supervision.

Class-aware scaling coefficients. Table 10 evaluates the coefficients r and o, which control the relative contribution of road/building priors and other regions. Assigning a larger weight to road and building regions consistently improves performance over the reversed setting $(r, o) = (0.5, 2.0)$ . The default setting $(1.5, 1.0)$ achieves the best results, reaching 32.56% Geo-mIoU, 18.76% mIoU, and 46.58% IoU. Increasing r further to 3.0 reduces the three metrics by 0.24, 0.53, and 0.35 points, respectively. These results suggest that emphasizing structured static categories is beneficial, whereas excessive scaling can suppress complementary information from other regions.

<table><tr><td>r</td><td>o</td><td>Geo-mIoU (%)</td><td>mIoU (%)</td><td>IoU (%)</td></tr><tr><td>0.5</td><td>2.0</td><td>30.98</td><td>18.09</td><td>45.98</td></tr><tr><td>1.0</td><td>1.5</td><td>32.12</td><td>18.53</td><td>46.36</td></tr><tr><td>1.5</td><td>1.0</td><td>32.56</td><td>18.76</td><td>46.58</td></tr><tr><td>3.0</td><td>0.5</td><td>32.32</td><td>18.23</td><td>46.23</td></tr></table>

Table 10: Sensitivity to the class-aware scaling coefficients r and o in Eq. (4). The default setting is highlighted in bold.

<table><tr><td>α</td><td>Geo-mIoU (‰)</td><td>mIoU (‰)</td><td>IoU (‰)</td></tr><tr><td>0.3</td><td>31.33</td><td>17.99</td><td>46.03</td></tr><tr><td>0.5</td><td>31.64</td><td>18.25</td><td>46.15</td></tr><tr><td>0.7</td><td>32.56</td><td>18.76</td><td>46.58</td></tr><tr><td>0.9</td><td>32.18</td><td>18.30</td><td>46.32</td></tr></table>

Table 11: Sensitivity to the fusion coefficient $\alpha$ in Eq. (12). The default setting is highlighted in bold.

![](images/5.jpg)  
Geospatial BEV Projection

![](images/6.jpg)  
Heighest BEV Projection

![](images/7.jpg)  
Majority BEV Projection

Figure 5: Qualitative comparison of BEV target projection strategies. The geospatial-priority strategy retains stable static structures while suppressing time-inconsistent labels.

<table><tr><td>Setting</td><td>Geo-mIoU (‰)</td><td>mIoU (‰)</td><td>IoU (‰)</td></tr><tr><td>Hard weights</td><td>29.32</td><td>17.32</td><td>44.79</td></tr><tr><td>Soft weights</td><td>30.21</td><td>17.54</td><td>44.85</td></tr><tr><td>DPWC (ours)</td><td>32.56</td><td>18.76</td><td>46.58</td></tr></table>

Table 12: Ablation of soft reliability weighting strategies.

<table><tr><td>Setting</td><td>Geo-mIoU (‰)</td><td>mIoU (‰)</td><td>IoU (‰)</td></tr><tr><td>Concatenation</td><td>29.76</td><td>17.12</td><td>44.79</td></tr><tr><td>Addition</td><td>29.98</td><td>17.65</td><td>44.43</td></tr><tr><td>Attention</td><td>30.45</td><td>17.87</td><td>45.32</td></tr><tr><td>WGVR (ours)</td><td>32.56</td><td>18.76</td><td>46.58</td></tr></table>

Table 13: Ablation of voxel-level fusion and refinement strategies.

Fusion coefficient. Table 11 examines the balance between the directly weighted fusion $V_{w}$ and the normalized fusion $V_{norm}$ . Performance improves as $\alpha$ increases from 0.3 to 0.7, with Geo-mIoU, mIoU, and IoU increasing by 1.23, 0.77, and 0.55 points, respectively. The default value $\alpha = 0.7$ achieves the best performance across all three metrics. Increasing $\alpha$ to 0.9 causes a moderate decline, indicating that retaining a contribution from the normalized fusion is important for balancing the two feature streams.

Soft reliability modeling. Table 12 compares hard gating, generic soft weighting, and the proposed Dual-Priors Weighted Classifier (DPWC). Hard gating restricts adaptive feature modulation. Generic soft weighting does not distinguish observation reliability from geospatial guidance. DPWC performs best by learning a separate soft reliability field for each source.

<table><tr><td>Setting</td><td>Geo-mIoU (‰)</td><td>mIoU (‰)</td><td>IoU (‰)</td></tr><tr><td>Highest-point</td><td>31.02</td><td>17.54</td><td>46.01</td></tr><tr><td>Majority</td><td>31.43</td><td>17.31</td><td>45.92</td></tr><tr><td>Geospatial-priority</td><td>32.56</td><td>18.76</td><td>46.58</td></tr></table>

Table 14: Ablation of BEV target projection strategies.

Voxel refinement. Table 13 compares WGVR with concatenation, addition, and attention-based fusion. WGVR achieves the highest scores across the three metrics. This result supports weight-guided dual-branch refinement over a single generic fusion operator.

BEV target construction. Table 14 compares highest-point, majority, and geospatial-priority projections. The proposed strategy prioritizes stable static structures and suppresses time-inconsistent dynamic labels. It consequently produces BEV targets that are more compatible with overhead geospatial inputs. Figure 5 illustrates the differences among the three strategies.

## Robustness and Class-wise Analysis

Spatial misalignment. Tables 6 and 7 assess sensitivity to translation and heading errors. Performance declines progressively as either perturbation increases. Errors of 0.5 m or 1° have a limited effect, whereas larger perturbations reduce Geo-mIoU more markedly. GeoScene therefore tolerates mild localization noise but remains sensitive to severe map–vehicle misalignment.

Inference-time geospatial dropout. We further assess missing geospatial inputs without retraining. At inference time, satellite and OSM inputs are randomly replaced with zeros. As shown in Table 15, mIoU decreases from 18.76 at 0% dropout to 18.37, 18.04, and 17.51 at dropout ratios of 10%, 20%, and 40%, respectively. This gradual decline suggests that the observation branch provides a fallback when external priors are intermittently unavailable. The experiment uses a separate robustness checkpoint and is reported independently of the final full-model results.

<table><tr><td>Drop ratio</td><td>0%</td><td>10%</td><td>20%</td><td>40%</td><td>SGFormer</td><td>CGFormer</td></tr><tr><td>mIoU (%)</td><td>18.76</td><td>18.37</td><td>18.04</td><td>17.51</td><td>16.68</td><td>16.87</td></tr></table>

Table 15: Inference-time geospatial dropout without retraining, with SGFormer and CGFormer included as reference baselines.

![](images/8.jpg)

![](images/9.jpg)

![](images/10.jpg)  
with Satellite+Osm  
w/o Satellite+Osm  
Figure 6: Qualitative ablation of geospatial inputs. Satellite imagery provides coarse appearance and layout cues, whereas OSM specifies road and building structure. Combining both priors improves completion in occluded and weakly observed regions.

Dynamic classes. Static geospatial priors are confined to the auxiliary geospatial branch and do not replace observation-driven predictions for dynamic objects. On SemanticKITTI, GeoScene increases the IoU of car, truck, other-vehicle, and bicyclist from 32.2, 20.3, 11.6, and 1.5 with SGFormer to 34.0, 32.3, 13.9, and 2.1, respectively. These results suggest that stronger static-scene completion does not suppress dynamic visual evidence in the observation branch.

## Additional Qualitative Results and Limitations

Figure 8 presents additional comparisons in challenging outdoor scenes. Compared with CGFormer and SGFormer, GeoScene generally reconstructs more continuous roads, clearer building extents, and fewer fragmented static regions. These differences are most evident outside the camera-observed region and for large, spatially persistent structures. Fine and dynamic objects remain primarily determined by onboard visual evidence.

Failure under missing map coverage. Figure 7 shows a sequence with incomplete OSM coverage. Available neighbouring map primitives provide partial guidance for roads and buildings. When the OSM crop becomes empty, the model relies on onboard observations, and distant roads become more fragmented. Building boundaries also become less stable. Structural coherence improves when valid map information reappears. Thus, soft reliability weighting reduces dependence on unreliable priors but cannot replace global structure absent from both the map and onboard view.

![](images/11.jpg)  
T-1

![](images/12.jpg)  
T

![](images/13.jpg)  
T+1  
Figure 7: Failure case under missing OSM coverage. Highlighted regions show fragmented roads and unstable distant building boundaries when structured map guidance is unavailable.

Limitations. GeoScene depends on external geospatial resources whose coverage, temporal consistency, and image quality vary across regions. Satellite imagery may differ from the driving scene because of seasonal change, illumination, or construction. OSM may likewise be incomplete or outdated. The method primarily models static structure and does not explicitly represent temporary road closures or other dynamic map changes. The dual-weighting and voxel-refinement modules also add computation relative to purely image-based SSC models. Future work could incorporate timestamped geospatial snapshots, explicit map-change detection, and fallback training with missing or corrupted priors.

![](images/14.jpg)  
CGFormer[NIPS'2024]  
SGFormer[CVPR'2025]  
Ours  
Figure 8: Additional qualitative comparisons on the SemanticKITTI validation set. GeoScene produces more continuous large-scale static structures, particularly beyond the directly observed camera region.