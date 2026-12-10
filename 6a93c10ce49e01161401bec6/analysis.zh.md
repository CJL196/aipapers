# 1. 论文基本信息

## 1.1. 标题

论文标题为 **Geospatial-Prior Guidance for 3D Semantic Scene Completion**，中文可译为 **面向 3D 语义场景补全的地理空间先验引导方法**。其核心主题是：在仅依赖车载图像时，3D 语义场景补全（3D Semantic Scene Completion，SSC）容易受到遮挡和视野受限影响；本文尝试引入外部地理空间信息，包括卫星影像和 OpenStreetMap（OSM）结构化地图，作为“软先验”来引导模型补全车载视野之外的道路、建筑等大范围静态结构。

## 1.2. 作者与机构

作者为 Meng Wang、Shougao Zhang、Wenzhe He、Ruihui Li、Nan Hu、Zhuo Tang、Kenli Li。作者单位是湖南大学计算机科学与电子工程学院（College of Computer Science and Electronic Engineering, Hunan University）。

从作者列表和论文主题看，该研究属于计算机视觉、自动驾驶感知、三维场景理解方向，重点涉及：

- 单目或车载图像 3D 感知；
- 语义场景补全；
- 卫星影像与地图先验融合；
- 体素级特征融合与可靠性加权；
- 自动驾驶基准上的三维重建与语义预测。

## 1.3. 发表期刊/会议、发表时间与发布状态

根据题目给定信息：

- 发表/上传时间（UTC）：2026-08-04T13:08:14.000Z
- 原文链接：https://arxiv.org/abs/2608.03618
- PDF 链接：https://arxiv.org/pdf/2608.03618v1

  从链接形式看，这是一篇 arXiv 预印本 v1 版本。论文正文包含类似 AAAI 风格的排版和参考文献格式，但题目给定信息并未明确说明其已被某正式会议或期刊录用。因此，更严谨的判断是：当前发布状态为 arXiv 预印本，正式发表状态未知；若后续有会议或期刊录用信息，应以官方数据库为准。

## 1.4. 摘要概述

论文摘要指出，从车载图像推断完整 3D 几何和语义具有挑战，因为遮挡和受限视野会使大量场景区域缺乏直接观测证据。卫星影像能够提供大范围上下文，但仅依赖外观线索往往缺乏足够结构引导，并且可能因为空间或时间差异而不可靠。

作者提出 **GeoScene**，一个利用地理空间先验引导 3D 语义场景补全的框架。GeoScene 同时使用：

- 卫星影像：提供大范围外观和上下文；
- OpenStreetMap 结构化语义线索：提供道路网络、建筑轮廓等拓扑与几何结构；
- 车载图像：提供局部视觉证据和动态物体信息。

  其核心设计是学习体素级互补可靠性权重，分别衡量车载观测证据和地理空间引导的可信程度，并在观测区域与未观测区域进行不同方式特征精修。实验在 SemanticKITTI 和 SSCBench-KITTI-360 上表明，GeoScene 在地理空间先验辅助设置下能够提升几何与语义补全性能，尤其在道路、建筑等大尺度静态且具地理结构性的类别上收益明显。

---

# 2. 整体概括

## 2.1. 研究背景与动机

### 2.1.1. 核心问题

论文关注的问题是：在自动驾驶或移动机器人场景中，如何从车载图像预测完整 3D 几何和语义，而不只是预测相机可见区域。该任务通常被称为 3D 语义场景补全（3D Semantic Scene Completion，SSC）。其输出不是稀疏点云，而是稠密体素网格，每个体素同时包含：

- 是否被占据；
- 被占据时属于什么语义类别，例如道路、建筑、车辆、行人、植被等。

  形式上，给定车载 RGB 图像 $I$、卫星图像 $I_{\mathrm{sat}}$ 和 OpenStreetMap 结构化语义图 $S_{\mathrm{osm}}$，GeoScene 希望恢复一个完整三维语义占据栅格：

$$
Y = f_{\theta}(I, I_{\mathrm{sat}}, S_{\mathrm{osm}})
$$

其中：

- $Y$ 是预测的体素语义分数或最终语义占据网格；
- $f_{\theta}$ 是参数化神经网络；
- $\theta$ 是模型参数；
- $I$ 是车载图像；
- $I_{\mathrm{sat}}$ 是与该帧空间对应的卫星图像；
- $S_{\mathrm{osm}}$ 是 OSM 语义图。

### 2.1.2. 为什么这个问题重要

自动驾驶系统不能只理解当前相机看到的内容。规划、避障、导航和场景级理解需要预测被建筑遮挡、位于视野之外或短期不可见的区域。例如，一个道路在建筑后方继续延伸，但车载相机无法直接看到；如果模型不能利用外部地图和卫星结构线索，就可能把道路补全得碎片化。

3D 语义场景补全因此是比语义分割和占用预测更综合的任务。它同时要求：

- 几何完整：补全被遮挡或视野外空间；
- 语义一致：预测类别不能与几何结构和真实世界布局矛盾；
- 体积化表示：输出三维体素而非二维像素；
- 大范围上下文：不仅关注局部物体，还关注道路、建筑、地形等静态结构。

### 2.1.3. 现有挑战与研究空白

传统车载视觉 SSC 方法主要依赖单目或多目图像。其问题在于：

- 相机视野有限，建筑后方、远端道路和遮挡区域缺少直接证据；
- 单目深度估计存在尺度歧义和几何不确定性；
- 仅增强局部特征或物体中心推理无法提供超出传感器范围的大尺度结构约束；
- 动态物体和细粒度类别对错误外部先验敏感，若把地图当作硬约束，可能传播错误。

  近期一些方法开始引入卫星图像，例如 SA-Occ、SG-Former 等。它们证明俯视图或卫星外观可以辅助三维感知。但论文认为仍有空白：

- 卫星影像只提供外观，不一定提供足够结构；
- 卫星影像可能因季节、光照、施工、时间差而失真；
- OSM 提供道路、建筑等结构化地图语义，但过去较少与卫星影像联合用于 3D SSC；
- 外部先验不能简单作为真值使用，必须根据位置、类别和观测可靠性进行软性调制。

### 2.1.4. 本文切入点

本文的切入点是：卫星影像和 OSM 地图都不是绝对可信的“硬约束”，而应作为“软先验”参与推理。具体地说：

- 在观测充分的区域，优先信任车载图像证据；
- 在未观测或遮挡区域，允许卫星和 OSM 提供结构引导；
- 对道路、建筑等静态且地图化强的类别，增大地理空间先验权重；
- 对动态物体和细粒度类别，抑制地图先验，避免错误引导。

  下图（原文 Figure 1）展示了 GeoScene 与以往 SSC 方法在语义场景补全上的直观差异：相比传统方法，GeoScene 通过同时利用观测信息和地理空间先验，得到几何更完整、语义更一致的重建。

  ![Figure 1: GeoScene integrates geospatial priors to guide 3D semantic scene completion. Compared with previous SSC methods, GeoScene produces geometrically complete and semantically consistent reconstructions by leveraging both observation and geospatial priors.](images/1.jpg)
  *该图像是图1，展示了GeoScene框架在3D语义场景补全中的效果对比。左侧为雷达图，显示GeoScene（Ours）在SemanticKITTI和KITTI-360数据集各类别上的mIoU表现优于OccFormer、CGFormer和SGFormer。右侧通过卫星图、OSM地图与不同方法（GeoFormer, CGFormer, GeoScene, Ground Truth）的语义分割结果进行直观对比，证明GeoScene能生成几何完整且语义一致的重建。*

## 2.2. 核心贡献/主要发现

论文总结的贡献主要有三点。

### 2.2.1. 提出地理空间先验引导框架 GeoScene

GeoScene 同时引入卫星影像和结构化 OSM 线索，用于补全车载视野之外的大尺度静态结构，如道路和建筑。它不是把地理空间数据作为真实标注监督，而是作为软辅助先验。

### 2.2.2. 提出双先验加权分类器 Dual-Priors Weighted Classifier

该模块学习两个互补体素权重：

- 观测权重 $W_{\mathrm{obs}}$：衡量车载图像观测证据的可靠性；
- 地理空间权重 $W_{\mathrm{geo}}$：衡量卫星和 OSM 引导在弱观测区域的贡献。

  这两个权重在空间上互补：观测区域主要由车载证据主导，未观测区域更多依赖地理空间先验。

### 2.2.3. 提出权重引导体素精修器 Weights-Guided Voxel Refiner

WGVR 根据上述权重对观测流和地理空间流特征进行自适应融合，并通过全局 3D 协调器提升空间和语义一致性。

### 2.2.4. 实验发现

论文在 SemanticKITTI 验证集和 SSCBench-KITTI-360 测试集上报告了最先进性能。关键发现包括：

- GeoScene 在整体 IoU、mIoU 和 Geo-mIoU 上均优于基线；
- 收益主要集中在道路、建筑、植被、地形等大尺度静态类别；
- 卫星影像和 OSM 先验具有互补性；
- 地理空间先验引入后，对 GPS/IMU 错位具有一定渐进退化，而非灾难性失效；
- 在推理时随机丢弃地理空间输入，模型性能逐渐下降但仍有车载观测分支兜底。

  ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

### 3.1.1. 3D 语义场景补全

3D 语义场景补全（3D Semantic Scene Completion，SSC）是指从部分观测中恢复完整三维体素表示，每个体素对应一个语义类别。与单纯 3D 点云分割不同，SSC 要预测“看不见”的空间区域。

在本文设定中，目标空间被离散化为体素网格：

$N_X \times N_Y \times N_Z$

标签集合为：

$C = \{C_0, C_1, \ldots, C_M\}$

其中：

- $C_0$ 表示空区域；
- $C_1,\ldots,C_M$ 表示 $M$ 个非空语义类别；
- 真值场景表示为 $\hat{Y} \in C^{N_X \times N_Y \times N_Z}$。

### 3.1.2. 体素占据与语义标签

“占据”（occupancy）指某个体素是否包含物质；“语义”指该体素代表什么类别。例如：

- 道路体素：占据且类别为 road；
- 建筑体素：占据且类别为 building；
- 空体素：未占据，类别为 empty。

  SSC 同时处理占据和语义，因此既要求空间位置正确，也要求类别预测正确。

### 3.1.3. 车载观测

车载观测指自动驾驶车辆自身相机、LiDAR、雷达等传感器直接采集到的数据。本文主要使用车载 RGB 图像。其优势是实时、贴近真实行驶视角；劣势是视野有限、遮挡严重，难以看到建筑后方和远处道路。

### 3.1.4. 卫星影像

卫星影像指从高空或轨道拍摄的地球表面图像。它提供大范围俯视视角，可以看到道路网络、建筑轮廓、植被分布等。论文中使用 Mapbox 卫星影像服务。

卫星影像的优点：

- 范围广；
- 能看到车载相机看不到的区域；
- 对静态结构有辅助作用。

  缺点：

- 外观与地面视角差异大；
- 时间可能与采集街景时不一致；
- 分辨率、遮挡、阴影、季节变化会影响结构推断；
- 单纯外观不一定能准确映射到三维语义。

### 3.1.5. OpenStreetMap 结构化线索

OpenStreetMap（OSM）是众包地图数据库，包含道路、建筑轮廓等矢量几何和语义信息。论文将 OSM 矢量数据光栅化为与车载坐标系对齐的语义图 $S_{\mathrm{osm}}$。

OSM 的优点：

- 提供拓扑结构；
- 道路、建筑轮廓稳定；
- 易于模型理解。

  缺点：

- 可能缺失、过期或错误；
- 对动态物体和临时变化不敏感；
- 细粒度类别有限。

  论文中 OSM 输入仅使用较粗类别：road、building、others。这与评测中的 Geo-mIoU 类别集合并不完全相同。

### 3.1.6. 软先验与硬约束

“硬约束”指模型必须完全遵守外部信息，例如认为地图上的道路一定是道路，建筑一定存在。若地图错误，就会传播错误。

“软先验”指外部信息只作为参考，模型可以学习其可靠性。在观测强区域，车载证据主导；在观测弱区域，地理空间先验才增强。

### 3.1.7. 体素级可靠性权重

体素级权重是指对每个三维体素学习一个标量或通道权重，用于控制不同信息源进入后续特征精修的程度。本文有两个权重：

- $W_{\mathrm{obs}}$：观测可靠性；
- $W_{\mathrm{geo}}$：地理空间引导可靠性。

### 3.1.8. BEV 与三维体素

BEV 是 bird's-eye-view，即鸟瞰图。它将三维场景投影到俯视二维平面，常用于自动驾驶感知。本文的地理空间数据先以 2D BEV 形式处理，再沿高度维扩展为 3D 体素特征。

## 3.2. 前人工作

### 3.2.1. 3D 语义场景补全方法

论文回顾了从单目深度图像到稠密体素预测的发展：

1. **直接体素预测**：如 MonoScene。它从单目 RGB 直接预测 3D 语义占据网格。MonoScene 提出了场景类别亲和损失（scene-class affinity loss），用于同时优化精确率、召回率和特异性。
2. **三平面与体素 Transformer**：如 VoxFormer、OccFormer、Tri-Perspective View 等，通过体素或三平面结构提升三维上下文。
3. **上下文聚合与实例推理**：如 Symphonize、H2GFormer、VLScene 等，引入交叉注意力、实例查询、多视角重建、自蒸馏等。
4. **物体中心特征学习**：如论文提到的 object-centric feature learning，将表示围绕场景实体组织，增强局部几何和语义推理。
5. **几何与语义先验**：包括立体、深度、运动、语义先验等，用于降低几何歧义。

   这些方法的主要局限是：上下文主要来自车载观测，无法显式编码视野外的大规模道路和建筑结构。

### 3.2.2. 地理空间感知

地理空间感知（Geospatial Perception）用空天或地图数据补充地面观测：

- 早期跨视角匹配用于检索和定位；
- 位姿感知方法用于更精细对齐；
- BEV 方法支持卫星与街景的密集语义推理；
- 最近 occupancy 方法开始引入卫星特征，如 SA-Occ、SG-Former。

  GeoScene 与这些工作的关键区别是：不仅使用卫星外观，还联合使用结构化 OSM，并在学习权重控制下将其作为软先验。

## 3.3. 技术演进

该领域技术演进可概括为：

1. **从 2D 语义分割到 3D 几何理解**  
   早期自动驾驶感知侧重二维图像分割，后来需要三维空间推理，发展出深度估计、占用预测和场景补全。

2. **从 LiDAR 主导到相机主导**  
   LiDAR 提供直接几何，但成本高。单目相机方法试图用 RGB 图像恢复稠密三维语义，例如 MonoScene、VoxFormer、OccFormer 等。

3. **从局部观测到外部上下文**  
   相机方法受视野限制。研究者开始利用卫星、俯视图、高精地图或 OSM 提供全局结构。

4. **从硬融合到可靠性加权融合**  
   早期融合可能简单拼接或直接相加。GeoScene 强调外部先验不可靠性，学习观测和地理空间双权重，实现空间自适应融合。

5. **从单一卫星外观到多源地理空间先验**  
   卫星图像提供外观，OSM 提供结构化拓扑。GeoScene 将二者联合，并用于静态大范围结构补全。

## 3.4. 差异化分析

与 MonoScene、VoxFormer、CGFormer、SGFormer、VLScene、Ocean 等相比，GeoScene 的差异在于：

- 输入模态：加入卫星影像和 OSM 地图；
- 融合机制：不是简单特征拼接，而是双权重体素融合；
- 先验角色：地理空间信息是软先验，不是真实标签；
- 优化目标：加入 BEV 辅助监督，增强与俯视语义的一致性；
- 适用设置：论文明确称为 “geospatial-prior-assisted setting”，即在外部地理空间数据可用条件下比较；
- 性能侧重：对道路、建筑等大尺度静态结构提升明显。

  ---

# 4. 方法论

## 4.1. 方法原理与核心直觉

GeoScene 的核心直觉是：车载图像与地理空间数据具有互补性。车载图像擅长提供实时、局部、动态的观测证据；卫星影像和 OSM 擅长提供大范围、稳定、结构化的静态布局。但地理空间数据有噪声、时间差异和空间错位，因此不能直接作为真实监督，而必须根据每个体素的观测情况决定其贡献。

因此，GeoScene 将问题分解为三个关键步骤：

1. **多源特征构建**  
   将车载图像、卫星图像和 OSM 地图转换为 3D 体素特征。

2. **可靠性估计**  
   对每个体素估计观测权重和地理空间权重。

3. **权重引导精修**  
   在观测充分的区域保留车载证据，在未观测或遮挡区域引入地理空间结构。

下图（原文 Figure 2）展示了 GeoScene 的总体框架：车载图像和深度估计提供观测流，卫星与 OSM 提供地理空间流，二者经视图变换、双先验加权分类器和权重引导体素精修器融合，最终输出 3D 语义体素预测。

![Figure 2: The GeoScene framework for geospatially guided 3D semantic scene completion.](images/2.jpg)
*该图像是Figure 2，展示了GeoScene框架的示意图，用于地理空间引导的3D语义场景补全。框架结合了车载相机图像、深度图、GPS&IMU数据以及OpenStreetMap和卫星图像，通过图像编码器、Geo编码器和双先验加权分类器等模块，利用观测先验和地理空间先验生成3D特征，最终通过SSC和BEV头进行补全。*

## 4.2. 问题形式化

论文的问题设定如下：

给定：

- 车载 RGB 图像 $I$；
- 空间对应卫星图像 $I_{\mathrm{sat}}$；
- 来自 OpenStreetMap 的结构化语义图 $S_{\mathrm{osm}}$。

  目标：恢复周围环境完整 3D 几何和语义。

将目标空间离散化为体素网格：

$N_X \times N_Y \times N_Z$

标签集合：

$C = \{C_0, C_1, \ldots, C_M\}$

其中 $C_0$ 为空，$C_1,\ldots,C_M$ 为语义类别。真值网格为：

$$
\hat{Y} \in C^{N_X \times N_Y \times N_Z}
$$

学习映射：

$$
Y = f_{\theta}(I, I_{\mathrm{sat}}, S_{\mathrm{osm}})
$$

最终每个体素选择最高分标签，得到语义占据网格。参数 $\theta$ 通过匹配真值网格优化。

## 4.3. 总体架构与数据流

GeoScene 的数据流可以拆解为以下模块。

### 4.3.1. 图像特征提取

车载图像 $I$ 输入图像特征提取器，得到 2D 观测特征：

$F_{\mathrm{obs}}$

论文引用了 RepViT 和 FPN 等结构作为特征提取组件。这里的关键是：$F_{\mathrm{obs}}$ 保留了街景图像中的局部几何、纹理和语义线索。

### 4.3.2. 地理空间特征提取

卫星图像 $I_{\mathrm{sat}}$ 与 OSM 语义图 $S_{\mathrm{osm}}$ 输入地理空间编码器，得到 2D 地理空间特征：

$F_{\mathrm{geo}}$

论文引用了 ResNet 和 FPN 等结构。该模块负责从俯视外观和地图结构中抽取大范围上下文。

### 4.3.3. 深度估计与可见体素提议

使用现成深度估计器从街景图像预测深度图 $D$。深度图帮助识别可见表面体素，这些体素作为查询候选 $\mathcal{P}$。

直觉上，$\mathcal{P}$ 描述“哪些体素是车载图像直接能看到或较有把握的”。它既用于几何视图变换，也用于观测权重估计。

### 4.3.4. Geo-Aware View Transformation

将 $F_{\mathrm{obs}}$、$F_{\mathrm{geo}}$、深度图 $D$ 和查询候选 $\mathcal{P}$ 融合，转换为 3D 体素特征：

$V_{\mathrm{obs}}$

随后使用稀疏编码器对非空体素高效编码。

### 4.3.5. 地理空间特征提升到 3D

2D 地理空间特征 $F_{\mathrm{geo}}$ 经几何对齐后提升为 BEV，再沿高度维扩展为 3D 地理空间体素特征：

$V_{\mathrm{geo}}$

### 4.3.6. Dual-Priors Weighted Classifier

输入查询候选 $\mathcal{P}$ 和 OSM 语义先验 $S_{\mathrm{osm}}$，输出两个体素权重：

$$
W_{\mathrm{obs}}, \quad W_{\mathrm{geo}}
$$

它们控制观测流和地理空间流的贡献。

### 4.3.7. Weights-Guided Voxel Refiner

使用 $V_{\mathrm{obs}}$、$V_{\mathrm{geo}}$、$W_{\mathrm{obs}}$、$W_{\mathrm{geo}}$ 进行自适应融合和精修，得到：

$V_{\mathrm{fine}}$

最后上采样并线性投影，生成密集语义体素预测 $Y$。

下图（原文 Figure 4）进一步展示了三个核心模块：Geo-Aware View Transformation、Dual-Priors Weighted Classifier 和 Weights-Guided Voxel Refiner 的信息流。

![Figure 4: Detailed architecture of GeoScene. (a) Geo-Aware View Transformation projects observation and geospatial features into the voxel representation. (b) The Dual-Priors Weighted Classifier learns separate soft reliability fields for observation and geospatial cues. (c) The Weights-Guided Voxel Refiner uses these fields to refine and fuse the two feature streams.](images/4.jpg)
*该图像是GeoScene模型的详细架构示意图（图4）。包含三个主要部分：(a) Geo-Aware View Transformation，将观察和地理空间特征投影为体素表示；(b) Dual-Priors Weighted Classifier，为观察和地理空间线索学习独立的软可靠性场；(c) Weights-Guided Voxel Refiner，利用这些场来优化和融合两个特征流，最终输出精细化的3D体素。*

## 4.4. Geo-Aware View Transformation：地理感知视图变换

### 4.4.1. 目标

该模块的目标是把 2D 图像特征和地理空间特征转换为 3D 体素特征，并构造观测体素特征：

$$
V_{\mathrm{obs}} \in \mathbb{R}^{X \times Y \times Z \times C}
$$

其中：

- `X, Y, Z`：三维体素网格空间尺寸；
- $C$：特征通道维度。

### 4.4.2. 基于 LSS 的深度提升

论文说明其遵循 LSS（Lift, Splat, Shoot）的思想：给定观测特征 $F_{\mathrm{obs}}$，估计深度分布，并将图像特征“提升”到三维空间。LSS 的核心直觉是：

$$
\text{2D 像素特征} \times \text{深度分布} \rightarrow \text{3D 体素特征}
$$

本文未给出完整深度提升公式，因此这里不擅自替换。其描述是：给定 $F_{\mathrm{obs}}$、$F_{\mathrm{geo}}$、深度图 $D$ 和查询候选 $\mathcal{P}$，先估计深度分布，再与 $F_{\mathrm{obs}}$ 构造 $F_{3d}$，然后投影到体素网格得到 $V_{\mathrm{obs}}$。

### 4.4.3. 地理空间可变形交叉注意力

论文进一步使用 $\mathcal{P}$ 作为查询，在 $F_{\mathrm{geo}}$ 上执行可变形交叉注意力，使观测体素特征吸收地理空间上下文。

可变形交叉注意力（Deformable Cross-Attention）的一般直觉是：查询点不固定扫描所有键值点，而是在每个查询周围学习少量关键采样位置，从而降低计算成本并聚焦相关区域。该思想来自 Deformable DETR。

在本模块中：

- 查询：观测体素候选 $\mathcal{P}$；
- 键值来源：地理空间特征 $F_{\mathrm{geo}}$；
- 输出：含有地理空间上下文的 $V_{\mathrm{obs}}$。

  这一步使车载观测体素不只是由街景图像构建，也开始接触卫星和地图信息。

### 4.4.4. 稀疏编码器

$V_{\mathrm{obs}}$ 随后由 Sparse Encoder 处理。稀疏编码器只处理非空或有效体素，避免在大量空体素上浪费计算。论文引用 VLScene 中的相关结构。

## 4.5. Dual-Priors Weighted Classifier：双先验加权分类器

该模块是本文方法的核心之一。它从查询候选 $\mathcal{P}$ 和 OSM 语义先验 $S_{\mathrm{osm}}$ 估计两个软权重：

$$
W_{\mathrm{obs}} \quad \text{和} \quad W_{\mathrm{geo}}
$$

其中：

- $W_{\mathrm{obs}}$：每个体素上车载观测证据的强度；
- $W_{\mathrm{geo}}$：每个体素上地理空间引导的贡献强度。

  下图（原文 Figure 4 的中间部分）也展示了 Dual-Priors Weighted Classifier 的结构：观测分支与地理空间分支分别产生软可靠性场。

  ![Figure 4: Detailed architecture of GeoScene. (a) Geo-Aware View Transformation projects observation and geospatial features into the voxel representation. (b) The Dual-Priors Weighted Classifier learns separate soft reliability fields for observation and geospatial cues. (c) The Weights-Guided Voxel Refiner uses these fields to refine and fuse the two feature streams.](images/4.jpg)
  *该图像是GeoScene模型的详细架构示意图（图4）。包含三个主要部分：(a) Geo-Aware View Transformation，将观察和地理空间特征投影为体素表示；(b) Dual-Priors Weighted Classifier，为观察和地理空间线索学习独立的软可靠性场；(c) Weights-Guided Voxel Refiner，利用这些场来优化和融合两个特征流，最终输出精细化的3D体素。*

### 4.5.1. 观测权重

观测权重由轻量 3D CNN 从 $\mathcal{P}$ 预测：

$$
W_{\mathrm{obs}} = \sigma(\phi(\mathcal{P}))
$$

符号解释：

- $\mathcal{P}$：查询候选体素，反映可见表面或有效观测区域；
- $\phi(\cdot)$：卷积投影，将候选体素空间特征映射为权重特征；
- $\sigma(\cdot)$：Sigmoid 函数，将输出压缩到 `[0,1]`；
- $W_{\mathrm{obs}}$：体素观测可靠性权重。

  直觉：如果某个体素位于深度可靠、观测充分的可见表面上，$W_{\mathrm{obs}}$ 较高；如果体素处于深度不可靠或遮挡区域，$W_{\mathrm{obs}}$ 较低。

### 4.5.2. 地理空间权重：局部密度

地理空间分支首先计算局部密度：

$$
\text{Density} = \text{AvgConv3D}(\mathcal{P})
$$

符号解释：

- $\text{AvgConv3D}(\cdot)$：三维平均卷积操作，用于估计候选体素的局部密度；
- $\text{Density}$：局部占据密度，反映该区域周围有效观测体的聚集程度。

  这一步帮助模型判断哪些区域观测较充分，哪些区域稀疏。

### 4.5.3. 地理空间权重：OSM 特征融合

OSM 图 $S_{\mathrm{osm}}$ 被编码并提升到 3D，得到静态先验特征：

$E_{\mathrm{osm}}$

该特征包含道路、建筑等静态布局线索。

随后将 Density、$E_{\mathrm{osm}}$ 和 $W_{\mathrm{obs}}$ 融合，通过可学习投影 $\psi(\cdot)$ 预测基础地理权重：

$$
U_{\mathrm{base}} = \sigma(\psi([\text{Density}, E_{\mathrm{osm}}, W_{\mathrm{obs}}]))
$$

符号解释：

- $[\cdot]$：特征拼接；
- $\psi(\cdot)$：可学习投影，融合局部密度、OSM 特征和观测权重；
- $U_{\mathrm{base}}$：初步地理空间权重，范围在 `[0,1]`。

### 4.5.4. 未观测区域抑制与类别感知缩放

论文定义未观测区域因子：

$$
U_{\mathrm{factor}} = 1 - W_{\mathrm{obs}}
$$

其含义是：观测越强的区域，地理空间先验应越少；观测越弱的区域，地理空间先验可以更多。

同时，定义道路和建筑二值掩码：

$M_{\mathrm{rb}}$

以及其他类别掩码：

$$
M_{\mathrm{oth}} = 1 - M_{\mathrm{rb}}
$$

然后进行类别感知缩放：

$$
\widetilde{W}_{\mathrm{geo}} = U_{\mathrm{factor}} \odot U_{\mathrm{base}} \odot (r M_{\mathrm{rb}} + o M_{\mathrm{oth}})
$$

符号解释：

- $\widetilde{W}_{\mathrm{geo}}$：初步地理空间权重；
- $\odot$：逐元素乘法；
- $M_{\mathrm{rb}}$：来自 $S_{\mathrm{osm}}$ 的道路和建筑区域二值掩码；
- $M_{\mathrm{oth}}$：非道路/建筑区域掩码；
- $r$：道路和建筑区域缩放系数；
- $o$：其他区域缩放系数。

  论文默认设置：

$r = 1.5, \quad o = 1.0$

这意味着道路和建筑区域会获得更强的地理空间先验权重。其动机是这些类别具有较稳定、较大尺度、较容易从地图获取的几何结构。

### 4.5.5. 互补对齐

为了让两个权重互补，论文定义观测掩码和地理空间掩码：

$$
M_{\mathrm{obs}} = \mathbb{I}[\mathcal{P} > 0], \qquad M_{\mathrm{geo}} = \mathbf{1} - M_{\mathrm{obs}}
$$

符号解释：

- $\mathbb{I}[\mathcal{P} > 0]$：指示函数，若查询候选大于 0，则为 1；否则为 0；
- $M_{\mathrm{obs}}$：观测区域掩码；
- $\mathbf{1}$：全 1 掩码；
- $M_{\mathrm{geo}}$：未观测或地理空间主导区域掩码。

  对齐操作记为：

$$
(W_{\mathrm{obs}}, W_{\mathrm{geo}}) \leftarrow \operatorname{Align}(W_{\mathrm{obs}}, \widetilde{W}_{\mathrm{geo}}; M_{\mathrm{obs}}, M_{\mathrm{geo}})
$$

论文说明 Align 包括：

1. 匹配 $W_{\mathrm{obs}}$ 在 $M_{\mathrm{obs}}$ 内的峰值与 $\widetilde{W}_{\mathrm{geo}}$ 在 $M_{\mathrm{geo}}$ 内的峰值；
2. 调整联合统计量到目标均值；
3. 将结果限制在 `[0,1]`。

   这个设计的目的是形成互补分配：

- 观测好的体素：$W_{\mathrm{obs}}$ 高、$W_{\mathrm{geo}}$ 低；
- 观测差的体素：$W_{\mathrm{geo}}$ 可以升高；
- 两者不会在同一区域同时以同样强度主导。

  论文也强调，这两个权重不是校准概率，而是相对可靠性。这有助于后续模块在地理先验与局部证据冲突时降低外部引导影响。

## 4.6. Weights-Guided Voxel Refiner：权重引导体素精修器

WGVR 使用 $W_{\mathrm{obs}}$ 和 $W_{\mathrm{geo}}$ 对体素特征进行融合和精修。

输入包括：

- $V_{\mathrm{obs}}$：观测体素特征；
- $V_{\mathrm{geo}}$：地理空间体素特征；
- $W_{\mathrm{obs}}$：观测权重；
- $W_{\mathrm{geo}}$：地理空间权重。

  其中，卫星特征图沿高度维 $Z$ 广播，形成 3D 地理空间体素表示 $V_{\mathrm{geo}}$。

### 4.6.1. 观测导向分支

观测分支处理 $V_{\mathrm{obs}}$：

$$
\overline{V}_{\mathrm{obs}} = \mathrm{P}_{\mathrm{obs}}(V_{\mathrm{obs}})
$$

符号解释：

- $\mathrm{P}_{\mathrm{obs}}(\cdot)$：由两个堆叠的 $3 \times 3 \times 3$ 卷积块组成的观测分支；
- $\overline{V}_{\mathrm{obs}}$：保留街景细粒度几何证据的精修特征。

  该分支的目标是保持车载观测中的局部准确结构。

### 4.6.2. 地理空间导向分支

地理空间分支同时聚合街景和卫星特征：

$$
\overline{V}_{\mathrm{geo}} = \mathrm{P}_{\mathrm{geo}}([V_{\mathrm{geo}}, V_{\mathrm{obs}}])
$$

符号解释：

- $[V_{\mathrm{geo}}, V_{\mathrm{geo}}]$ 原文为拼接 $[V_{\mathrm{geo}}, V_{\mathrm{obs}}]$；
- $\mathrm{P}_{\mathrm{geo}}(\cdot)$：包含 $5 \times 5 \times 5$ 和 $3 \times 3 \times 3$ 卷积块的地理空间分支；
- $\overline{V}_{\mathrm{geo}}$：具有更广泛结构上下文的地理空间增强特征。

  较大的 $5 \times 5 \times 5$ 卷积核用于捕获更大感受野，适合道路、建筑等大范围结构。

### 4.6.3. 直接权重融合

两个分支按软权重融合：

$$
V_{\mathrm{w}} = W_{\mathrm{obs}} \odot \overline{V}_{\mathrm{obs}} + W_{\mathrm{geo}} \odot \overline{V}_{\mathrm{geo}}
$$

符号解释：

- $V_{\mathrm{w}}$：直接加权融合特征；
- $W_{\mathrm{obs}} \odot \overline{V}_{\mathrm{obs}}$：观测证据贡献；
- $W_{\mathrm{geo}} \odot \overline{V}_{\mathrm{geo}}$：地理空间证据贡献。

  这一公式直接体现“哪里可信就用哪里”。

### 4.6.4. 归一化融合

为减少两个权重尺度的不均衡，论文计算：

$$
W_{\mathrm{sum}} = W_{\mathrm{obs}} + W_{\mathrm{geo}}
$$

$$
\overline{W}_{\mathrm{obs}} = \frac{W_{\mathrm{obs}}}{W_{\mathrm{sum}}}, \qquad \overline{W}_{\mathrm{geo}} = \frac{W_{\mathrm{geo}}}{W_{\mathrm{sum}}}
$$

然后得到归一化融合：

$$
V_{\mathrm{norm}} = \overline{W}_{\mathrm{obs}} \odot V_{\mathrm{obs}} + \overline{W}_{\mathrm{geo}} \odot V_{\mathrm{geo}}
$$

符号解释：

- $W_{\mathrm{sum}}$：权重总和；
- $\overline{W}_{\mathrm{obs}}$、$\overline{W}_{\mathrm{geo}}$：归一化权重；
- $V_{\mathrm{norm}}$：归一化混合特征。

  注意：直接加权融合 $V_{\mathrm{w}}$ 使用精修后的 $\overline{V}_{\mathrm{obs}}$、$\overline{V}_{\mathrm{geo}}$，归一化融合 $V_{\mathrm{norm}}$ 使用原始 $V_{\mathrm{obs}}$、$V_{\mathrm{geo}}$。这使模型同时考虑精修后的局部表达和归一化后的稳定融合。

### 4.6.5. 最终精修

最后，两种融合以固定系数 $\alpha$ 组合：

$$
V_{\mathrm{fine}} = t(\alpha V_{\mathrm{w}} + (1 - \alpha) V_{\mathrm{norm}})
$$

符号解释：

- $\alpha$：融合系数，论文默认 $\alpha = 0.7$；
- $t(\cdot)$：全局 3D 协调器，用于提升空间和语义一致性；
- $V_{\mathrm{fine}}$：最终精修体素特征。

  默认 $\alpha = 0.7$ 说明模型更重视直接加权融合，但仍保留 30% 的归一化融合，以平衡两个特征流。

## 4.7. Geospatial BEV Projection：地理空间 BEV 投影监督

为了让 3D 体素推理与地理空间语义一致，GeoScene 从真值 3D 占据标签 $\hat{Y}$ 构造 BEV 语义目标 $\hat{B}$。

真值 3D 占据标签为：

$$
\hat{Y} \in \mathcal{C}^{X \times Y \times Z}
$$

BEV 目标为：

$$
\hat{B} \in \mathcal{C}^{X \times Y}
$$

构造方式是：对每个二维列 `(x,y)` 在有效高度范围内扫描，选择优先级最高的静态类别。

论文定义类别优先级：

1. 高结构：建筑、植被、树干；
2. 中层元素：围栏、杆、标志；
3. 地面类：道路、人行道、地形。

   这样做的目的是抑制动态类别，保留俯视视角下更稳定的静态结构。

一个轻量 BEV head 从地理空间特征 $F_{\mathrm{geo}}$ 预测 BEV 语义图 $B$，并用交叉熵损失监督：

$$
\mathcal{L}_{\mathrm{bev}} = \mathrm{CE}(B, \hat{B})
$$

符号解释：

- $B$：模型预测的 BEV 语义图；
- $\hat{B}$：从 3D 真值投影得到的 BEV 语义目标；
- $\mathrm{CE}(\cdot,\cdot)$：交叉熵损失。

  交叉熵的通用形式为：

$$
\mathrm{CE}(B, \hat{B}) = -\frac{1}{N}\sum_{n=1}^{N}\sum_{c=1}^{C'} \hat{B}_{n,c}\log(B_{n,c})
$$

其中：

- $N = X \times Y$：BEV 像素数；
- $C'$：参与 BEV 预测的类别数；
- $\hat{B}_{n,c}$：第 $n$ 个 BEV 像素属于类别 $c$ 的真值 one-hot 标签；
- $B_{n,c}$：模型预测类别 $c$ 的概率。

  该辅助目标鼓励地理空间特征不仅服务于体素融合，还要在俯视语义上保持一致。

论文还强调：OSM 先验只用于静态结构，动态类别不会由 OSM 强制预测；动态类别仍主要由车载观测推断。

下图（原文 Figure 5）展示了地理空间 BEV 投影策略的可视化示例。道路、植被、建筑等稳定结构被保留，时间不一致的动态标签被抑制。

![该图像是论文 GeoScene 中的地理空间鸟瞰图（BEV）投影示意图。图中洋红色区域代表道路网络（呈十字路口状），绿色区域代表植被，深紫色及块状区域代表建筑物。这是利用 OpenStreetMap 等地理先验信息生成的语义地图，旨在为 3D 语义场景补全提供大范围的结构与语义指导。](images/5.jpg)
*该图像是论文 GeoScene 中的地理空间鸟瞰图（BEV）投影示意图。图中洋红色区域代表道路网络（呈十字路口状），绿色区域代表植被，深紫色及块状区域代表建筑物。这是利用 OpenStreetMap 等地理先验信息生成的语义地图，旨在为 3D 语义场景补全提供大范围的结构与语义指导。*

## 4.8. OSM 对齐与地理空间数据处理

论文使用 Mapbox 卫星影像和 Overpass API 查询 OSM 矢量数据。对于每一帧，基准 GPS/IMU 位姿定义一个自车中心区域：

$$
51.2\,\mathrm{m} \times 51.2\,\mathrm{m}
$$

卫星图像和光栅化 OSM 图均调整为：

$512 \times 512$

得到处理后的地面分辨率为：

$0.1\,\mathrm{m/pixel}$

坐标转换公式为：

$$
\mathbf{p}_{\mathrm{veh}} = \mathbf{R}(-\theta_{\mathrm{ego}})(\mathbf{p}_{\mathrm{map}} - \mathbf{p}_{\mathrm{ego}})
$$

符号解释：

- $\mathbf{p}_{\mathrm{map}}$：地图坐标系中的卫星像素或 OSM 几何点；
- $\mathbf{p}_{\mathrm{ego}}$：自车 GPS/IMU 位置；
- $\theta_{\mathrm{ego}}$：自车航向角；
- $\mathbf{R}(-\theta_{\mathrm{ego}})$：二维旋转矩阵，用于将地图坐标转到车辆朝向对齐的坐标系；
- $\mathbf{p}_{\mathrm{veh}}$：车辆对齐坐标系中的点。

  这一步保证卫星和 OSM 输入与车载坐标一致。

## 4.9. 训练损失

GeoScene 采用 MonoScene 的场景类别亲和损失来同时优化精确率、召回率和特异性。论文给出 SSC 主损失：

$$
\mathcal{L}_{ssc} = \lambda_s \mathcal{L}_{scai}^{sem} + \lambda_g \mathcal{L}_{scai}^{geo} + \lambda_{ce}\mathcal{L}_{ce} + \lambda_d \mathcal{L}_d
$$

符号解释：

- $\mathcal{L}_{ssc}$：3D 语义场景补全总损失；
- $\mathcal{L}_{scai}^{sem}$：语义场景类别亲和损失；
- $\mathcal{L}_{scai}^{geo}$：几何场景类别亲和损失；
- $\mathcal{L}_{ce}$：交叉熵损失；
- $\mathcal{L}_d$：MonoScene 原论文中的辅助损失项，本文未给出展开形式；
- $\lambda_s, \lambda_g, \lambda_{ce}, \lambda_d$：权重系数。

  论文默认：

$$
\lambda_s = 1,\quad \lambda_g = 1,\quad \lambda_{ce} = 3,\quad \lambda_d = 1
$$

总训练损失为：

$$
\mathcal{L} = \mathcal{L}_{ssc} + \lambda_{bev}\mathcal{L}_{bev}
$$

其中：

$\lambda_{bev} = 1.5$

符号解释：

- $\mathcal{L}_{bev}$：BEV 辅助监督损失；
- $\lambda_{bev}$：BEV 损失权重。

  附录实验显示 $\lambda_{bev}=1.5$ 最优，过大或过小都会降低性能。

## 4.10. 推理与实现细节

论文说明训练与推理主要依赖体素预测头输出最终语义占据网格。对于每个体素，选择最高分标签。

附录给出的训练配置包括：

- 优化器：AdamW；
- 初始学习率：$10^{-4}$；
- 权重衰减：0.01；
- 学习率策略：多步衰减；
- 训练轮数：24 epochs；
- batch size：4；
- GPU：2 张 NVIDIA A100 80GB；
- SSC 体积：$51.2\,\mathrm{m} \times 51.2\,\mathrm{m} \times 6.4\,\mathrm{m}$；
- 体素网格：$256 \times 256 \times 32$；
- SemanticKITTI：20 类；
- SSCBench-KITTI-360：19 类；
- $r=1.5$、$o=1.0$；
- $\alpha=0.7$；
- $\lambda_{bev}=1.5$。

  ---

# 5. 实验设置

## 5.1. 数据集

### 5.1.1. SemanticKITTI

SemanticKITTI 是基于 KITTI 的 3D 语义理解基准，包含 20 个语义类别。论文说明其提供：

- 10 个训练序列；
- 1 个验证序列；
- 11 个测试序列。

  由于官方测试划分缺少 GPS 信息，作者无法为所有测试帧获取对应卫星和 OSM 区域，因此使用有 GPS 的训练序列并排除 sequence 03 进行训练，在验证集上报告结果。

选择 SemanticKITTI 的原因是：

- 它是自动驾驶 3D SSC 常用基准；
- 有密集语义标注；
- 场景为城市道路，适合道路、建筑等大尺度静态结构分析；
- 验证集可用 GPS/IMU 位姿与地理空间数据对齐。

### 5.1.2. SSCBench-KITTI-360

SSCBench-KITTI-360 基于 KITTI-360，包含 19 个语义类别。论文说明其提供：

- 7 个训练序列；
- 1 个验证序列；
- 1 个测试序列。

  作者遵循官方划分，在测试集上报告结果。

选择 SSCBench-KITTI-360 的原因是：

- 它是更具挑战性的街景 SSC 基准；
- 包含更多动态对象和复杂城市结构；
- 可验证方法是否跨数据集泛化。

### 5.1.3. 地理空间数据获取

论文从 Mapbox 获取卫星影像，从 Overpass API 获取 OSM 矢量数据。检索时间为 2026-01-27T00:00:00Z。Mapbox 使用免费账户标准 token；作者说明 token 是私有凭据，不包含在补充材料中。

对每一帧：

- 使用 benchmark GPS/IMU 位姿定义自车中心 $51.2\,\mathrm{m} \times 51.2\,\mathrm{m}$ 区域；
- 卫星裁剪和 OSM 光栅图均 resize 到 $512 \times 512$；
- 处理后地面分辨率为 $0.1\,\mathrm{m/pixel}$；
- GPS 坐标转换到公共 metric map frame；
- 相对自车平移；
- 按记录航向旋转，得到车辆对齐输入。

  论文说明补充材料提供了代表性卫星裁剪、OSM 光栅图、坐标转换脚本和服务版本元数据。

下图（原文输入先验示例）展示了卫星图像和 OSM 结构化数据如何共同构成地理空间先验输入。

![该图像是示意图，展示了论文GeoScene中使用的两种地理空间先验输入。上方为卫星图像（Satellite），显示了街道、车辆和建筑物的俯视视角；下方为OpenStreetMap（OSM）结构化数据，用不同颜色块（如红色代表道路，橄榄色代表建筑）表示场景的几何与语义结构。](images/8.jpg)
*该图像是示意图，展示了论文GeoScene中使用的两种地理空间先验输入。上方为卫星图像（Satellite），显示了街道、车辆和建筑物的俯视视角；下方为OpenStreetMap（OSM）结构化数据，用不同颜色块（如红色代表道路，橄榄色代表建筑）表示场景的几何与语义结构。*

## 5.2. 评估指标

### 5.2.1. IoU 的概念定义

IoU 是 intersection over union，即交并比。它衡量预测集合与真值集合的重叠程度。在 SSC 中，IoU 可以有两个层面：

- 类别 IoU：某个语义类别的预测体素与真值体素的重叠程度；
- 整体 IoU：通常指场景占据区域或整体补全区域的交并比。

  论文表格中同时报告 IoU、mIoU 和 Geo-mIoU。结合表格数值和 SSC 常用约定，表中的 IoU 更可能指场景级整体补全交并比，而 mIoU 指逐类交并比的平均。

### 5.2.2. 类别 IoU 公式

对类别 $c$，其 IoU 定义为：

$$
\mathrm{IoU}_c = \frac{|P_c \cap G_c|}{|P_c \cup G_c|}
$$

符号解释：

- $P_c$：模型预测为类别 $c$ 的体素集合；
- $G_c$：真实标注中类别 $c$ 的体素集合；
- $\cap$：集合交集；
- $\cup$：集合并集；
- $|\cdot|$：集合中体素数量。

### 5.2.3. 整体场景 IoU 公式

若 IoU 表示场景占据区域，则可写为：

$$
\mathrm{IoU}_{\mathrm{occ}} = \frac{|P_{\mathrm{occ}} \cap G_{\mathrm{occ}}|}{|P_{\mathrm{occ}} \cup G_{\mathrm{occ}}|}
$$

符号解释：

- $P_{\mathrm{occ}}$：预测非空体素集合；
- $G_{\mathrm{occ}}$：真值非空体素集合。

### 5.2.4. mIoU 公式

mIoU 是 mean intersection over union，即平均类别 IoU：

$$
\mathrm{mIoU} = \frac{1}{C'}\sum_{c=1}^{C'} \mathrm{IoU}_c
$$

符号解释：

- $C'$：参与平均的非空语义类别数量；
- $\mathrm{IoU}_c$：第 $c$ 类 IoU。

  在 SemanticKITTI 表中，mIoU 为 19 个非空类别 IoU 的平均。

### 5.2.5. Geo-mIoU 公式

Geo-mIoU 是论文采用的地理结构类别子集平均 IoU。其定义为：

$$
\mathrm{Geo\text{-}mIoU} = \frac{1}{|\mathcal{G}|}\sum_{c \in \mathcal{G}} \mathrm{IoU}_c
$$

符号解释：

- $\mathcal{G}$：地理空间相关静态类别集合；
- $|\mathcal{G}|$：集合类别数。

  SemanticKITTI 的 Geo-mIoU 子集为：

- road
- sidewalk
- parking
- other-ground
- building
- vegetation
- terrain

  SSCBench-KITTI-360 的 Geo-mIoU 子集为：

- road
- parking
- sidewalk
- other-ground
- building
- vegetation
- terrain
- other-structure

### 5.2.6. 交叉熵损失公式

对于语义分类，标准交叉熵为：

$$
\mathcal{L}_{ce} = -\frac{1}{N}\sum_{n=1}^{N}\sum_{c=1}^{C} y_{n,c}\log(p_{n,c})
$$

符号解释：

- $N$：体素总数；
- $C$：类别数；
- $y_{n,c}$：第 $n$ 个体素在类别 $c$ 上的真值 one-hot 标签；
- $p_{n,c}$：模型预测第 $n$ 个体素属于类别 $c$ 的概率。

## 5.3. 对比基线

论文比较了多个代表性方法。

### 5.3.1. 单目 SSC 基线

- MonoScene：单目 3D SSC 早期代表；
- VoxFormer：稀疏体素 Transformer；
- OccFormer：双路径 Transformer；
- Symphonize：上下文实例查询；
- H2GFormer：水平到全局体素 Transformer；
- CGFormer：强基线，使用上下文或几何引导；
- VLScene：视觉语言引导蒸馏；
- SGFormer：卫星-地面融合；
- Ocean：近期强方法；
- EGS：增强几何和语义的相机 SSC。

  这些方法代表了从直接体素预测、Transformer、多视角、实例查询到地理空间辅助的多个技术方向。

### 5.3.2. 地理空间增强基线

在 Table 3 中，作者将 MonoScene、VoxFormer、BRGScene、CGFormer、VLScene 标记为带星号方法，表示这些原有方法被加入相同卫星影像和 OSM 先验，并用轻量特征融合层重新训练。这样可以比较：GeoScene 是否比“简单加入地理先验”更有效。

---

# 6. 实验结果与分析

## 6.1. SemanticKITTI 验证集主结果

以下是原文 Table 1 的结果：

<table>
<thead>
<tr>
<th>Methods</th>
<th>IoU</th>
<th>mIoU</th>
<th>Geo-mIoU</th>
<th>road†</th>
<th>sidewalk†</th>
<th>parking†</th>
<th>other-grnd†</th>
<th>building†</th>
<th>car</th>
<th>truck</th>
<th>bicycle</th>
<th>motorcycle</th>
<th>other-vehicle</th>
<th>vegetation†</th>
<th>trunk</th>
<th>terrain†</th>
<th>person</th>
<th>bicyclist</th>
<th>motorcyclist</th>
<th>fence</th>
<th>pole</th>
<th>traf.-sign</th>
</tr>
</thead>
<tbody>
<tr>
<td>MonoScene[CVPR&#x27;22]</td>
<td>36.86</td>
<td>11.08</td>
<td>22.80</td>
<td>56.5</td>
<td>26.7</td>
<td>14.3</td>
<td>0.5</td>
<td>14.1</td>
<td>23.3</td>
<td>7.0</td>
<td>0.6</td>
<td>0.5</td>
<td>1.5</td>
<td>17.9</td>
<td>2.8</td>
<td>29.6</td>
<td>1.9</td>
<td>1.2</td>
<td>0.0</td>
<td>5.8</td>
<td>4.1</td>
<td>2.3</td>
</tr>
<tr>
<td>VoxFormer[CVPR&#x27;23]</td>
<td>44.15</td>
<td>13.35</td>
<td>25.56</td>
<td>53.6</td>
<td>26.5</td>
<td>19.7</td>
<td>0.4</td>
<td>19.5</td>
<td>26.5</td>
<td>7.3</td>
<td>1.3</td>
<td>0.6</td>
<td>7.8</td>
<td>26.1</td>
<td>6.1</td>
<td>33.1</td>
<td>1.9</td>
<td>2.0</td>
<td>0.0</td>
<td>7.3</td>
<td>9.2</td>
<td>4.9</td>
</tr>
<tr>
<td>Symphonize[CVPR&#x27;24]</td>
<td>41.92</td>
<td>14.89</td>
<td>25.49</td>
<td>56.4</td>
<td>27.6</td>
<td>15.3</td>
<td>1.0</td>
<td>21.6</td>
<td>28.7</td>
<td>20.4</td>
<td>2.5</td>
<td>2.8</td>
<td>13.9</td>
<td>25.7</td>
<td>6.6</td>
<td>30.9</td>
<td>3.5</td>
<td>2.2</td>
<td>0.0</td>
<td>8.4</td>
<td>9.6</td>
<td>5.8</td>
</tr>
<tr>
<td>H2GFormer[AAAI&#x27;24]</td>
<td>44.69</td>
<td>14.29</td>
<td>27.52</td>
<td>57.0</td>
<td>29.4</td>
<td>21.7</td>
<td>0.3</td>
<td>20.5</td>
<td>28.2</td>
<td>6.8</td>
<td>1.0</td>
<td>0.9</td>
<td>9.3</td>
<td>27.4</td>
<td>7.8</td>
<td>36.3</td>
<td>1.2</td>
<td>0.1</td>
<td>0.0</td>
<td>8.0</td>
<td>9.9</td>
<td>5.8</td>
</tr>
<tr>
<td>CGFormer[NIPS&#x27;24]</td>
<td>45.99</td>
<td>16.87</td>
<td>29.83</td>
<td>65.5</td>
<td>32.3</td>
<td>20.8</td>
<td>0.2</td>
<td>23.5</td>
<td>34.3</td>
<td>19.4</td>
<td>4.6</td>
<td>2.7</td>
<td>7.7</td>
<td>26.9</td>
<td>8.8</td>
<td>39.5</td>
<td>2.4</td>
<td>4.1</td>
<td>0.0</td>
<td>9.2</td>
<td>10.7</td>
<td>7.8</td>
</tr>
<tr>
<td>VLScene[AAAI&#x27;25]</td>
<td>44.69</td>
<td>17.83</td>
<td>29.29</td>
<td>63.1</td>
<td>31.1</td>
<td>24.4</td>
<td>0.2</td>
<td>24.9</td>
<td>33.4</td>
<td>30.7</td>
<td>1.8</td>
<td>3.6</td>
<td>18.3</td>
<td>26.0</td>
<td>8.1</td>
<td>35.3</td>
<td>4.3</td>
<td>2.6</td>
<td>0.0</td>
<td>12.1</td>
<td>11.9</td>
<td>6.3</td>
</tr>
<tr>
<td>SGFormer[CVPR&#x27;25]</td>
<td>45.01</td>
<td>16.68</td>
<td>29.35</td>
<td>60.9</td>
<td>31.5</td>
<td>19.3</td>
<td>2.1</td>
<td>26.1</td>
<td>32.2</td>
<td>20.3</td>
<td>3.0</td>
<td>3.1</td>
<td>11.6</td>
<td>27.1</td>
<td>8.3</td>
<td>38.5</td>
<td>3.7</td>
<td>1.5</td>
<td>0.0</td>
<td>9.3</td>
<td>11.6</td>
<td>7.2</td>
</tr>
<tr>
<td>Ocean[AAAI&#x27;26]</td>
<td>46.40</td>
<td>17.39</td>
<td>30.56</td>
<td>66.1</td>
<td>34.3</td>
<td>21.9</td>
<td>0.1</td>
<td>23.4</td>
<td>34.0</td>
<td>19.3</td>
<td>3.2</td>
<td>2.0</td>
<td>15.3</td>
<td>28.1</td>
<td>8.9</td>
<td>40.0</td>
<td>3.7</td>
<td>1.2</td>
<td>0.0</td>
<td>10.3</td>
<td>10.8</td>
<td>7.8</td>
</tr>
<tr>
<td>GeoScene</td>
<td>46.58</td>
<td>18.76</td>
<td>32.56</td>
<td>66.7</td>
<td>36.2</td>
<td>22.3</td>
<td>1.8</td>
<td>30.1</td>
<td>34.0</td>
<td>32.3</td>
<td>1.1</td>
<td>2.9</td>
<td>13.9</td>
<td>30.3</td>
<td>9.1</td>
<td>40.5</td>
<td>2.7</td>
<td>2.1</td>
<td>0.0</td>
<td>10.8</td>
<td>11.8</td>
<td>7.9</td>
</tr>
</tbody>
</table>

从 Table 1 可以看出：

- GeoScene 达到 46.58% IoU、18.76% mIoU、32.56% Geo-mIoU；
- 相比此前每个指标最强结果，分别提升 0.18、0.93、2.00 个百分点；
- 在 road、sidewalk、building、vegetation、terrain 等地理结构类上表现突出；
- building IoU 达到 30.1%，比此前最佳高 4.0 个百分点；
- 对车辆类，car 为 34.0%，truck 为 32.3%，也较高，说明外部先验没有破坏动态类观测。

  需要注意的是，SemanticKITTI 的 motorcyclist 为 0.0，这在该基准中并不意外，因为类别极其稀疏且遮挡严重。

## 6.2. SSCBench-KITTI-360 测试集主结果

以下是原文 Table 2 的结果：

<table>
<thead>
<tr>
<th>Methods</th>
<th>IoU</th>
<th>mIoU</th>
<th>Geo-mIoU</th>
<th>car</th>
<th>bicycle</th>
<th>motocycle</th>
<th>truck</th>
<th>other-vehicle</th>
<th>person</th>
<th>road†</th>
<th>parking†</th>
<th>sidewalk†</th>
<th>other-grnd†</th>
<th>building†</th>
<th>fence</th>
<th>vegetation†</th>
<th>terrain†</th>
<th>pole</th>
<th>traf.-sign</th>
<th>other-struct.†</th>
<th>other-obj.</th>
</tr>
</thead>
<tbody>
<tr>
<td>MonoScene[CVPR&#x27;22]</td>
<td>37.87</td>
<td>12.31</td>
<td>21.40</td>
<td>19.3</td>
<td>0.4</td>
<td>0.6</td>
<td>8.0</td>
<td>2.0</td>
<td>0.9</td>
<td>48.4</td>
<td>11.4</td>
<td>28.1</td>
<td>3.3</td>
<td>32.9</td>
<td>3.5</td>
<td>26.2</td>
<td>16.8</td>
<td>6.9</td>
<td>5.7</td>
<td>4.2</td>
<td>3.1</td>
</tr>
<tr>
<td>VoxFormer[CVPR&#x27;23]</td>
<td>38.76</td>
<td>11.91</td>
<td>20.68</td>
<td>17.8</td>
<td>1.2</td>
<td>0.9</td>
<td>4.6</td>
<td>2.1</td>
<td>1.6</td>
<td>47.0</td>
<td>9.7</td>
<td>27.2</td>
<td>2.9</td>
<td>31.2</td>
<td>5.0</td>
<td>29.0</td>
<td>14.7</td>
<td>6.5</td>
<td>6.9</td>
<td>3.8</td>
<td>2.4</td>
</tr>
<tr>
<td>OccFormer[ICCV&#x27;23]</td>
<td>40.27</td>
<td>13.81</td>
<td>24.59</td>
<td>22.6</td>
<td>0.7</td>
<td>0.3</td>
<td>9.9</td>
<td>3.8</td>
<td>2.8</td>
<td>54.3</td>
<td>13.4</td>
<td>31.5</td>
<td>3.6</td>
<td>36.4</td>
<td>4.8</td>
<td>31.0</td>
<td>19.5</td>
<td>7.8</td>
<td>8.5</td>
<td>7.0</td>
<td>4.6</td>
</tr>
<tr>
<td>Symphonies[CVPR&#x27;24]</td>
<td>44.12</td>
<td>18.58</td>
<td>25.98</td>
<td>30.0</td>
<td>1.9</td>
<td>5.9</td>
<td>25.1</td>
<td>12.1</td>
<td>8.2</td>
<td>54.9</td>
<td>13.8</td>
<td>32.8</td>
<td>6.9</td>
<td>35.1</td>
<td>8.6</td>
<td>38.3</td>
<td>11.5</td>
<td>14.0</td>
<td>9.6</td>
<td>14.4</td>
<td>11.3</td>
</tr>
<tr>
<td>CGFormer[NIPS&#x27;24]</td>
<td>48.07</td>
<td>20.05</td>
<td>30.49</td>
<td>29.9</td>
<td>3.4</td>
<td>4.0</td>
<td>17.6</td>
<td>6.8</td>
<td>6.6</td>
<td>63.9</td>
<td>17.2</td>
<td>40.7</td>
<td>5.5</td>
<td>42.7</td>
<td>8.2</td>
<td>38.8</td>
<td>24.9</td>
<td>16.2</td>
<td>17.5</td>
<td>10.2</td>
<td>6.8</td>
</tr>
<tr>
<td>VLScene[AAAI&#x27;25]</td>
<td>46.08</td>
<td>19.10</td>
<td>32.27</td>
<td>29.0</td>
<td>4.7</td>
<td>7.7</td>
<td>18.3</td>
<td>7.6</td>
<td>7.4</td>
<td>60.1</td>
<td>17.4</td>
<td>39.0</td>
<td>6.0</td>
<td>42.1</td>
<td>9.6</td>
<td>36.5</td>
<td>24.8</td>
<td>17.0</td>
<td>18.8</td>
<td>10.5</td>
<td>6.5</td>
</tr>
<tr>
<td>SGFormer[CVPR&#x27;25]</td>
<td>46.35</td>
<td>18.30</td>
<td>29.01</td>
<td>27.8</td>
<td>0.9</td>
<td>2.6</td>
<td>10.7</td>
<td>5.7</td>
<td>4.3</td>
<td>61.0</td>
<td>13.2</td>
<td>37.0</td>
<td>5.1</td>
<td>43.1</td>
<td>7.5</td>
<td>39.0</td>
<td>24.9</td>
<td>15.8</td>
<td>16.9</td>
<td>8.9</td>
<td>5.3</td>
</tr>
<tr>
<td>EGS[TIP&#x27;26]</td>
<td>48.61</td>
<td>19.74</td>
<td>29.89</td>
<td>30.4</td>
<td>2.0</td>
<td>3.6</td>
<td>12.6</td>
<td>9.5</td>
<td>14.3</td>
<td>63.4</td>
<td>34.3</td>
<td>37.6</td>
<td>5.1</td>
<td>34.4</td>
<td>9.8</td>
<td>32.1</td>
<td>20.4</td>
<td>17.0</td>
<td>9.7</td>
<td>11.8</td>
<td>7.3</td>
</tr>
<tr>
<td>Ocean[AAAI&#x27;26]</td>
<td>48.19</td>
<td>20.28</td>
<td>33.46</td>
<td>29.3</td>
<td>3.7</td>
<td>4.6</td>
<td>15.1</td>
<td>7.7</td>
<td>6.8</td>
<td>63.7</td>
<td>17.0</td>
<td>40.9</td>
<td>5.0</td>
<td>43.7</td>
<td>8.9</td>
<td>39.2</td>
<td>24.7</td>
<td>16.7</td>
<td>19.2</td>
<td>10.8</td>
<td>8.3</td>
</tr>
<tr>
<td>GeoScene</td>
<td>49.46</td>
<td>21.59</td>
<td>34.89</td>
<td>29.7</td>
<td>5.1</td>
<td>3.6</td>
<td>22.4</td>
<td>8.8</td>
<td>8.3</td>
<td>64.9</td>
<td>17.5</td>
<td>39.9</td>
<td>7.2</td>
<td>47.9</td>
<td>10.0</td>
<td>41.5</td>
<td>25.3</td>
<td>16.7</td>
<td>18.4</td>
<td>13.5</td>
<td>7.9</td>
</tr>
</tbody>
</table>

Table 2 表明 GeoScene 在 KITTI-360 测试集上也取得最佳总体性能：

- IoU：49.46%，比此前最强提升 1.27 个百分点；
- mIoU：21.59%，提升 1.31 个百分点；
- Geo-mIoU：34.89%，提升 1.43 个百分点；
- building 从此前最佳 43.7% 提升到 47.9%；
- road、vegetation、terrain、fence 等静态结构类也有稳定收益。

  这说明 GeoScene 的收益不是单一数据集偶然现象，而是在两个不同基准上都可复现。

## 6.3. 与地理空间增强基线的公平比较

以下是原文 Table 3 的结果：

<table>
<thead>
<tr>
<th>Method</th>
<th>mIoU</th>
<th>Geo-mIoU</th>
<th>Time (s)</th>
<th>Params (M)</th>
</tr>
</thead>
<tbody>
<tr>
<td>MonoScene*</td>
<td>12.22</td>
<td>23.12</td>
<td>0.291</td>
<td>136.2</td>
</tr>
<tr>
<td>VoxFormer*</td>
<td>13.88</td>
<td>25.84</td>
<td>0.278</td>
<td>61.7</td>
</tr>
<tr>
<td>BRGScene*</td>
<td>16.37</td>
<td>28.53</td>
<td>0.306</td>
<td>165.2</td>
</tr>
<tr>
<td>CGFormer*</td>
<td>17.12</td>
<td>29.61</td>
<td>0.225</td>
<td>125.8</td>
</tr>
<tr>
<td>VLScene*</td>
<td>17.63</td>
<td>30.13</td>
<td>0.235</td>
<td>51.2</td>
</tr>
<tr>
<td>SGFormer</td>
<td>16.68</td>
<td>29.35</td>
<td>-</td>
<td>126.9</td>
</tr>
<tr>
<td>GeoScene</td>
<td>18.76</td>
<td>32.56</td>
<td>0.186</td>
<td>82.0</td>
</tr>
</tbody>
</table>

表中星号表示这些方法被加入相同卫星影像和 OSM 先验，并通过轻量特征融合层增强。这个比较很重要，因为它排除了一种质疑：GeoScene 是否只是“多了输入数据”才赢。

结果说明：

- 即使基线也加入地理空间先验，GeoScene 仍取得更高 mIoU 和 Geo-mIoU；
- GeoScene 的 0.186 秒时间和 82.0M 参数也相对有竞争力；
- 相比 CGFormer*，GeoScene mIoU 高 1.64，Geo-mIoU 高 2.95；
- 相比 VLScene*，GeoScene mIoU 高 1.13，Geo-mIoU 高 2.43；
- SGFormer 没有报告 Time，参数 126.9M，高于 GeoScene。

  这支持了论文主张：地理空间先验需要自适应权重和体素精修，而非简单融合。

## 6.4. 架构组件消融

以下是原文 Table 4 的结果：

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
<th>W_obs</th>
<th>W_geo</th>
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

分析：

- Base 为无卫星、无 OSM 的基线，mIoU 15.98；
- 加入卫星后 mIoU 到 16.32，说明俯视外观有效；
- 加入 OSM 后 mIoU 到 16.67，但 IoU 没明显提升，说明 OSM 更利于语义识别，而非单独几何；
- 单独 $W_{\mathrm{obs}}$ 提升到 17.21；
- 单独 $W_{\mathrm{geo}}$ 提升到 17.48，说明地理空间权重在弱观测区域收益大；
- 双权重共同使用时 17.87，超过任一单独分支；
- 加入 WGVR 后达到 18.76，完整模型比 Base 提升 2.78 mIoU 和 2.45 IoU。

  该消融说明：GeoScene 的增益不是来自单一输入，而是来自多源输入、双权重和精修器的逐步叠加。

## 6.5. OSM 类别消融

以下是原文 Table 5 的结果：

| Building | Road | Geo-mIoU | mIoU | IoU |
|---|---:|---:|---:|---:|
| √ | ✕ | 30.93 | 17.13 | 45.05 |
| ✕ | √ | 31.46 | 17.97 | 45.47 |
| √ | √ | 32.56 | 18.76 | 46.58 |

分析：

- 仅 building 不如仅 road；
- 仅 road 已能显著改善道路、人行道、停车场等地表结构；
- road + building 最佳，说明建筑轮廓和道路拓扑互补。

  这符合直觉：道路提供连通性和地面平面结构，建筑提供遮挡关系和垂直体块结构。

## 6.6. 空间错位鲁棒性

以下是原文 Table 6 的结果：

| Shift | Geo-mIoU | mIoU | IoU |
|---:|---:|---:|---:|
| 0 m | 32.56 | 18.76 | 46.58 |
| 0.5 m | 31.31 | 18.23 | 45.99 |
| 1 m | 30.71 | 17.99 | 45.64 |
| 2 m | 28.96 | 17.31 | 44.74 |
| 5 m | 26.32 | 16.17 | 42.15 |

以下是原文 Table 7 的结果：

| Angle | Geo-mIoU | mIoU | IoU |
|---:|---:|---:|---:|
| $0^{\circ}$ | 32.56 | 18.76 | 46.58 |
| $1^{\circ}$ | 31.24 | 18.22 | 45.98 |
| $2^{\circ}$ | 30.35 | 17.85 | 45.57 |
| $5^{\circ}$ | 27.08 | 16.54 | 43.90 |
| $10^{\circ}$ | 25.14 | 15.12 | 41.30 |

分析：

- 0.5 m 或 1° 轻微错位下，mIoU 只下降约 0.53/0.54 点；
- 5 m 或 10° 严重错位下，性能明显下降，但仍保持一定能力；
- 这说明模型对轻度定位误差有容错性，但地理空间先验对对齐敏感。

  这也暴露了实际部署挑战：GPS/IMU 漂移、地图坐标误差和航向误差会削弱外部先验。

## 6.7. 视角转换与地理空间输入互补性

以下是原文 Table 8 的结果：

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

原文表头中 “(‰)” 从上下文看应理解为百分比指标。

分析：

- 仅相机：Geo-mIoU 23.46；
- 相机 + 卫星：提升 1.88；
- 相机 + OSM：提升 4.98；
- 相机 + 卫星 + OSM：提升 9.10。

  OSM 对地理结构类收益最大，说明结构化道路和建筑轮廓比单纯卫星外观更能提供稳定语义布局。卫星影像与 OSM 联合则进一步互补。

下图（原文 Figure 6 相关输入对比）中，卫星提供粗外观和布局，OSM 明确道路与建筑结构；二者结合改善遮挡和弱观测区域。

![该图像是示意图，展示了仅使用卫星图像（Satellite only）进行3D语义场景补全的结果。图中通过不同颜色（如粉色代表道路，绿色代表植被，黄色代表建筑）区分语义类别。红框标出了局部细节区域，用于对比展示补全效果。](images/9.jpg)
*该图像是示意图，展示了仅使用卫星图像（Satellite only）进行3D语义场景补全的结果。图中通过不同颜色（如粉色代表道路，绿色代表植被，黄色代表建筑）区分语义类别。红框标出了局部细节区域，用于对比展示补全效果。*

## 6.8. BEV 监督强度消融

以下是原文 Table 9 的结果：

| $\lambda_{\text{bev}}$ | Geo-mIoU (%) | mIoU (%) | IoU (%) |
|---:|---:|---:|---:|
| 0 | 30.96 | 17.45 | 45.44 |
| 0.5 | 30.36 | 17.78 | 45.96 |
| 1.0 | 30.98 | 18.15 | 45.87 |
| 1.5 | 32.56 | 18.76 | 46.58 |
| 2.0 | 31.43 | 18.09 | 46.06 |
| 2.5 | 30.98 | 17.87 | 45.38 |

分析：

- $\lambda_{bev}=0$ 时 Geo-mIoU 为 30.96，说明 BEV 辅助监督有效；
- 最优为 1.5；
- 过大会使 BEV 监督与体素 SSC 监督竞争，性能下降。

  这说明外部俯视语义目标能增强空间一致性，但必须控制强度。

## 6.9. 类别感知缩放系数消融

以下是原文 Table 10 的结果：

| r | o | Geo-mIoU (%) | mIoU (%) | IoU (%) |
|---:|---:|---:|---:|---:|
| 0.5 | 2.0 | 30.98 | 18.09 | 45.98 |
| 1.0 | 1.5 | 32.12 | 18.53 | 46.36 |
| 1.5 | 1.0 | 32.56 | 18.76 | 46.58 |
| 3.0 | 0.5 | 32.32 | 18.23 | 46.23 |

分析：

- $r=1.5$、$o=1.0$ 最优；
- 道路和建筑区域适度增强有效；
- $r=3.0$ 时反而下降，说明过度强调道路和建筑会抑制其他区域互补信息。

  这符合软先验思想：外部结构应“增强”而非“压制”。

## 6.10. 融合系数消融

以下是原文 Table 11 的结果：

| $\alpha$ | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---:|---:|---:|---:|
| 0.3 | 31.33 | 17.99 | 46.03 |
| 0.5 | 31.64 | 18.25 | 46.15 |
| 0.7 | 32.56 | 18.76 | 46.58 |
| 0.9 | 32.18 | 18.30 | 46.32 |

分析：

- $\alpha=0.7$ 最佳；
- 完全依赖 $V_{\mathrm{w}}$ 或 $V_{\mathrm{norm}}$ 都不是最好；
- 保留归一化融合有助于平衡两个特征流。

## 6.11. 软可靠性建模消融

以下是原文 Table 12 的结果：

| Setting | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---|---:|---:|---:|
| Hard weights | 29.32 | 17.32 | 44.79 |
| Soft weights | 30.21 | 17.54 | 44.85 |
| DPWC (ours) | 32.56 | 18.76 | 46.58 |

分析：

- 硬权重明显较差，说明地理先验不能强制生效；
- 普通软权重有提升，但没有区分观测与地理空间来源；
- DPWC 通过分别建模观测和地理空间可靠性，获得最佳结果。

## 6.12. 体素融合与精修策略消融

以下是原文 Table 13 的结果：

| Setting | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---|---:|---:|---:|
| Concatenation | 29.76 | 17.12 | 44.79 |
| Addition | 29.98 | 17.65 | 44.43 |
| Attention | 30.45 | 17.87 | 45.32 |
| WGVR (ours) | 32.56 | 18.76 | 46.58 |

分析：

- 普通拼接、加法、注意力都不如 WGVR；
- WGVR 的优势不仅在于融合，还在于双分支精修、直接权重融合、归一化融合和全局协调。

## 6.13. BEV 目标构造策略消融

以下是原文 Table 14 的结果：

| Setting | Geo-mIoU (‰) | mIoU (‰) | IoU (‰) |
|---|---:|---:|---:|
| Highest-point | 31.02 | 17.54 | 46.01 |
| Majority | 31.43 | 17.31 | 45.92 |
| Geospatial-priority | 32.56 | 18.76 | 46.58 |

分析：

- Highest-point：取每列最高点，容易受噪声和细长物体影响；
- Majority：按多数投票，可能保留不稳定标签；
- Geospatial-priority：优先稳定静态结构，与卫星和 OSM 更兼容。

  下图（原文 Figure 5 对比）展示了 geospatial-priority 相比 highest 和 majority 更能保留稳定静态结构。

  ![该图像是一张示意图，展示了最高BEV（鸟瞰图）投影的语义分割结果。图中使用了多种颜色来区分不同的语义类别，例如粉色代表道路，绿色代表植被或树木，深紫色代表建筑物或其他结构，蓝色代表其他道路或相关元素。底部的文字标注为“Highest BEV Projection”。](images/6.jpg)
  *该图像是一张示意图，展示了最高BEV（鸟瞰图）投影的语义分割结果。图中使用了多种颜色来区分不同的语义类别，例如粉色代表道路，绿色代表植被或树木，深紫色代表建筑物或其他结构，蓝色代表其他道路或相关元素。底部的文字标注为“Highest BEV Projection”。*

## 6.14. 推理时地理空间 dropout

以下是原文 Table 15 的结果：

| Drop ratio | 0% | 10% | 20% | 40% | SGFormer | CGFormer |
|---|---:|---:|---:|---:|---:|---:|
| mIoU (%) | 18.76 | 18.37 | 18.04 | 17.51 | 16.68 | 16.87 |

分析：

- 随机将卫星和 OSM 输入替换为零时，mIoU 逐渐下降；
- 40% dropout 下仍为 17.51，高于 SGFormer 和 CGFormer；
- 说明观测分支提供 fallback，但完全失去外部先验时性能仍会下降。

  该实验对鲁棒性很有价值，因为它说明模型不是完全“外挂地图才能工作”。

## 6.15. 定性结果分析

以下是原文 Figure 3 的定性比较。图展示了驾驶图像、卫星裁剪、OSM 分割图、CGFormer、SGFormer、GeoScene 和真值。黄色圆圈标出 CGFormer 缺失或碎片化区域，红色圆圈标出 SGFormer 对应失败区域。

![Figure 3: Qualitative comparisons on the SemanticKITTI validation set.](images/3.jpg)
*该图像是图3，展示了在SemanticKITTI验证集上的定性比较结果。图像包含三行数据，每行从左至右依次为驾驶图像（Driving Image）、卫星图像（Satellite）、OSM分割图（OSM Seg），以及CGFormer、SGFormer、本文方法（Ours）和真值（GT）的3D语义场景补全可视化结果。红色圆圈标出了不同方法在遮挡或视野受限区域的补全差异。*

从可视化看：

- GeoScene 恢复更连续的道路和人行道；
- 建筑边界更稳定；
- 路口、遮挡区域和相机视野外结构更完整；
- 孤立碎片预测减少。

  这与 Table 1 的 road、sidewalk、building、vegetation、terrain 提升一致。

下图（原文 Figure 8）展示了更复杂场景中的额外比较。相比 CGFormer 和 SGFormer，GeoScene 在道路连续性和建筑范围方面更接近真值，尤其是相机直接观察不到的区域。

![该图像是一张3D语义场景补全方法的可视化对比图。图中展示了CGFormer、SGFormer、本文方法（Ours）以及真实标签（GT）在不同场景下的体素化语义分割结果。通过多行多列的网格布局，直观地比较了各方法在道路、植被和建筑物等几何与语义结构上的补全效果，本文方法在细节和完整性上更接近期望的GT结果。](images/14.jpg)
*该图像是一张3D语义场景补全方法的可视化对比图。图中展示了CGFormer、SGFormer、本文方法（Ours）以及真实标签（GT）在不同场景下的体素化语义分割结果。通过多行多列的网格布局，直观地比较了各方法在道路、植被和建筑物等几何与语义结构上的补全效果，本文方法在细节和完整性上更接近期望的GT结果。*

## 6.16. 失败案例与边界条件

论文给出缺失 OSM 覆盖的失败案例。当 OSM crop 为空时，模型主要依赖车载观测，远处道路更容易碎片化，建筑边界也更不稳定。下图（原文 Figure 7）中缺失 OSM 数据时，高亮区域显示道路破碎和远处建筑边界不稳定。

![该图像是示意图，展示了缺失OpenStreetMap (OSM) 数据的情况。上半部分灰色区域标注为“Missing OSM Data”，下半部分显示了一个3D语义场景，包含绿色植被、粉色道路和树木，其中红色和黄色圆圈标记了特定区域，暗示了数据缺失或需要补充的部分。](images/12.jpg)
*该图像是示意图，展示了缺失OpenStreetMap (OSM) 数据的情况。上半部分灰色区域标注为“Missing OSM Data”，下半部分显示了一个3D语义场景，包含绿色植被、粉色道路和树木，其中红色和黄色圆圈标记了特定区域，暗示了数据缺失或需要补充的部分。*

这说明：

- 软权重能降低不可靠先验影响；
- 但它不能凭空创造既不在车载视野、也不在地图中的结构；
- 外部先验的覆盖质量仍然决定性能上限。

## 6.17. 动态类别影响分析

论文强调动态物体仍由车载观测推断。与 SGFormer 相比，GeoScene 在 SemanticKITTI 上：

- car：32.2 提升到 34.0；
- truck：20.3 提升到 32.3；
- other-vehicle：11.6 提升到 13.9；
- bicyclist：1.5 提升到 2.1。

  这说明更强的静态结构补全没有压制动态视觉证据。不过 bicycle 从 SGFormer 的 3.0 降到 1.1，说明某些稀疏动态类仍不稳定。

## 6.18. 效率分析

根据 Table 3：

- GeoScene 推理时间为 0.186 秒，低于 MonoScene*、VoxFormer*、BRGScene*、CGFormer*、VLScene*；
- 参数 82.0M，低于 MonoScene*、BRGScene*、CGFormer*、SGFormer，但高于 VoxFormer* 和 VLScene*；
- 相比纯车载方法，它增加了地理空间编码、双权重估计和体素精修的计算成本；
- 但在地理空间辅助设置中，其效率与精度折中较好。

  ---

# 7. 总结与思考

## 7.1. 结论总结

GeoScene 的主要贡献在于系统性地探索了“地理空间先验如何用于 3D 语义场景补全”。它没有把卫星和 OSM 当作真值，而是作为可学习的软引导。通过 Dual-Priors Weighted Classifier 和 Weights-Guided Voxel Refiner，模型能够在不同区域自适应选择车载观测和外部地图/卫星信息。

论文的核心结论是：

1. 卫星影像和 OSM 地图对大范围静态结构补全有明显帮助；
2. 道路和建筑先验具有互补性；
3. 体素级可靠性权重比简单融合或硬约束更有效；
4. BEV 辅助监督能增强俯视语义与三维体素语义的一致性；
5. 方法在 SemanticKITTI 和 SSCBench-KITTI-360 上均验证了有效性。

## 7.2. 论文指出的局限性

作者明确指出 GeoScene 的局限包括：

- 依赖外部地理空间资源，其覆盖、时间一致性和图像质量因地区而异；
- 卫星影像可能因季节、光照、施工变化而与街景不一致；
- OSM 可能不完整或过期；
- 方法主要建模静态结构，不能显式表示临时道路封闭或其他动态地图变化；
- 双权重和体素精修模块相比纯图像 SSC 增加计算；
- 严重 GPS/IMU 错位会明显降低收益。

## 7.3. 未来工作方向

论文提出未来可探索：

- 带时间戳的地理空间快照；
- 显式地图变化检测；
- 缺失或损坏先验下的 fallback 训练；
- 更鲁棒的对齐机制；
- 动态地图信息融合。

  结合本文分析，还可以拓展以下方向：

1. **不确定性校准**  
   当前 $W_{\mathrm{obs}}$ 和 $W_{\mathrm{geo}}$ 是相对可靠性，不是校准概率。未来可引入贝叶斯或分布预测，使模型明确表达“我不确定这里地图是否可靠”。

2. **多时间尺度融合**  
   街景采集时间、卫星影像时间、OSM 编辑时间可能不同。可建模时间衰减权重，越接近街景采集时刻的地图/影像权重越高。

3. **端到端空间对齐**  
   目前依赖 GPS/IMU 和坐标转换。未来可将跨视角匹配、位姿优化和 SSC 联合训练，降低对定位精度的依赖。

4. **真实部署鲁棒性**  
   论文实验主要基于两个数据集的验证/测试设置。实际道路场景中的地图缺失、施工、天气、夜间光照和 Mapbox 服务可用性需要进一步验证。

5. **扩展到高精地图或动态地图**  
   OSM 是粗粒度公开地图。若能结合高精地图、交通状态、施工信息、POI 语义等，可能进一步提升细粒度类别和规划相关结构。

## 7.4. 个人启发与批判

### 7.4.1. 启发

这篇论文最重要的启发是：外部先验不应被视为额外真值，而应被建模为“有噪声、有适用范围、有时间差异的上下文”。尤其在三维感知中，车载传感器负责实时局部证据，地图和卫星负责大范围结构先验，二者通过可靠性学习结合，是较合理的架构。

另一个启发是，地理空间先验对“大尺度静态结构”特别有效，但对动态物体和细粒度类别效果有限。这说明未来自动驾驶感知系统需要区分：

- 适合由地图/卫星强化的对象：道路、建筑、人行道、停车场、地形；
- 不适合由地图强约束的对象：车辆、行人、骑行者、临时障碍。

### 7.4.2. 潜在问题

第一，评测设置是 “geospatial-prior-assisted setting”，即允许外部地图和卫星数据参与。这与纯车载图像方法不是完全同条件。虽然 Table 3 对基线也加入地理空间先验，但 GeoScene 的架构优势仍部分来自专门设计的融合模块。读者在解读 SOTA 时应注意：它是在地理空间辅助赛道上的 SOTA，而不是说所有真实部署环境都能轻松获得稳定卫星和 OSM。

第二，Geo-mIoU 是一个偏向地理结构类的指标。它有利于展示道路、建筑等类别收益，但可能掩盖对细粒度动态类的提升有限。论文同时报告 mIoU 和逐类结果，部分缓解这个问题，但实际部署仍需关注关键障碍物、可行驶区域和动态交通参与者。

第三，时间差异问题可能比表格实验呈现得更严重。卫星数据和 OSM 检索时间为 2026 年 1 月，而 SemanticKITTI/KITTI-360 原始场景采集更早。建筑、道路和植被可能变化。论文通过扰动实验模拟错位，但没有完整模拟长期地图变化，例如新建建筑、道路改造、施工围挡。

第四，OSM 仅使用 road、building、others 三类，而 Geo-mIoU 包含 sidewalk、parking、terrain、vegetation、other-structure 等。这意味着 OSM 不能直接监督这些更细类别。GeoScene 可能主要借助道路和建筑布局间接推断人行道、停车场等区域。这个机制有效，但也解释为什么收益集中于静态结构。

第五，双权重虽然称为软可靠性，但其具体 Align 操作在正文中描述较抽象，例如 peak matching 和 target mean。论文没有给出完整伪代码或理论保证。这使读者难以判断权重是否真的在物理意义上表达可靠性，还是仅仅是一种可学习门控。

### 7.4.3. 可迁移性

GeoScene 的思想可以迁移到：

- 3D occupancy prediction；
- 高精地图更新；
- 自动驾驶可行驶区域预测；
- 无人机导航；
- 城市三维重建；
- 街景语义分割；
- 室内外过渡场景理解；
- 机器人长程规划。

  其核心可迁移模块包括：

- 多源观测可靠性估计；
- 体素级软权重融合；
- 俯视辅助监督；
- 静态与动态类别分支隔离。

### 7.4.4. 总体评价

GeoScene 是一篇问题意识清晰、实验较充分的论文。它的优势不在“发明一种全新感知任务”，而在于准确识别了单目 SSC 的结构性瓶颈：车载证据不足时，外部地理空间信息可以补充，但必须被软性、自适应地使用。

方法层面，Dual-Priors Weighted Classifier 和 Weights-Guided Voxel Refiner 将“可靠性”显式建模为体素权重，这是较有价值的贡献。实验层面，两个基准、多组消融、鲁棒性测试和定性比较共同支持了结论。

但论文仍有边界：它依赖外部数据质量，严重依赖 GPS/IMU 对齐，收益主要集中在静态地理结构，动态物体和真实地图长期变化仍需更深入处理。总体而言，这篇论文为自动驾驶感知中“车载观测 + 外部地图/卫星先验”的融合提供了一条清晰且可复现的研究路径。