# 以重建作为空间评估：诊断大型视觉-语言模型中的跨视角空间智能

吴俊飞$^{1,2*}$，王秋月$^{2}$，黄旭红$^{2,3*}$，彭启航$^{2,4*}$，李明生$^{2}$，关健$^{2}$，刘强$^{1}$，吴曙$^{1}$，王亮$^{1}$，白帅$^{2}$，谈天倪$^{1,5}$ $^{1}$ 中国科学院自动化研究所模式识别国家重点实验室、复杂系统管理与控制国家重点实验室 $^{2}$ 阿里巴巴集团 Token Hub $^{3}$ 香港大学 $^{4}$ 香港中文大学 $^{5}$ 南京大学

## 摘要

大视觉语言模型（LVLMs）的空间智能要求将局部视觉观测融合为对物理世界的几何一致表征。许多静态基准测试仅评估孤立的空间判断，如相对方向或距离，而交互式具身评估则将感知与探索、规划、控制及模拟器特定执行相结合。为弥补这一差距，我们提出 RECONSPATIAL $^{1}$，这是一个以跨室内、桌面和室外环境的多视图 3D 场景重建为核心的基准测试。给定真实多视图图像和目标物体查询，LVLMs 需要在共享的相机锚定度量坐标系中联合预测有向 3D 边界框。重建效果沿两个互补维度进行评估：结构（Structure）用于评估相对布局，度量（Metric）用于评估物理尺度和相机锚定的位置。九个原子空间问答任务被归类为几何感知和空间关系，旨在探测参与联合重建的空间能力。离线导航将评估扩展至路径规划。对 18 种前沿 LVLMs 的评估揭示了相对场景结构与度量重建之间的一致差距；即使 GPT-6-Astra 在结构任务上得分高达 81.4%，但在度量任务上仅为 58.7%。通过追踪这一差距，诊断分析将原子空间能力与重建质量联系起来，表明仅靠关系一致性并不能保证度量准确性。结合 3D 地图注入的实验进一步分离了场景构建与路径规划，揭示了这些几何误差如何限制导航成功率。最后，空间微调在空间任务和通用视觉语言基准测试中均实现了广泛的迁移性能。

## 1 引言

大型视觉-语言模型（LVLMs）空间推理的核心要求是，能够将部分且依赖于视角的观察结果整合为对三维空间的连贯理解。尽管当代 LVLM 在视觉语义理解方面取得了显著进展（Bai et al., 2025; Comanici et al., 2025; Achiam et al., 2023; Fu et al., 2025; 2026），但其空间智能仍然受到严重限制，特别是在理解复杂三维环境方面（Yang et al., 2025; 2026a; Liu et al., 2025a）。当前的空间基准测试主要可分为两大类范式。静态基准测试评估单个空间判断能力，例如相对方向和距离（Yang et al., 2025; 2026a; Wang et al., 2025; Jia et al., 2026; Li et al., 2025a）。然而，孤立的查询无法检验模型是否能够联合恢复出连贯的场景：例如，知道哪个物体更近，并不能确定它们的三维位置和范围是否构成了有效的布局。相反，具身基准测试通过在模拟环境中进行交互来评估空间理解能力（Majumdar et al., 2024; Hong et al., 2026），其结果同时取决于感知、探索、规划、控制以及模拟器特定的执行过程。这留下了一个未被满足的需求：评估 LVLM 能否跨视角联合推理物体的几何结构，而不受交互式执行的干扰。

(b) Task distribution  
(a) Spatial QA vs. Joint Scene Reconstruction  
![](images/1.jpg)

![](images/2.jpg)

![](images/3.jpg)  

Figure 1: From spatial QA to joint 3D box prediction for evaluating LVLM spatial reasoning. (a) Static and interactive embodied QA compared with reconstruction from multi-view object queries via structured 3D boxes, visualized as a joint scene; reference geometry illustrates the target output. (b) Task distribution across four evaluation levels. (c) Eighteen models ranked by Overall, alongside their reconstruction score.

为弥补这一评估差距，我们引入了 RECONSPATIAL，这是一个针对大型视觉语言模型（LVLMs）跨视角空间推理能力的基准测试，通过联合预测物体级 3D 边界框来进行评估。给定多视角观测数据和目标物体查询，LVLM 的任务是在共享的、以相机为锚点的度量坐标系中预测有向 3D 边界框。这一联合目标要求模型同时关联不同视角下的物体、解析相对相机几何结构并估计度量尺度。提供查询的 2D 区域控制了开放集检测变量，从而将空间推理作为主要的评估点。我们从两个互补维度对每次重建进行评估：结构（Structure），评估相对布局和拓扑排列；以及度量（Metric），测量物理尺度和基于相机的 3D 定位，涵盖室内、桌面和室外场景。RECONSPATIAL 将评估分为四个层级：几何感知、空间关系、重建和导航（图 1）。前两个层级包含九个空间问答任务，用于探测个体的空间能力，包括跨视角对应、相机位姿估计和相对距离判断。这些任务的得分帮助我们考察这些能力与联合重建性能之间的关系。导航独立评估路径规划：给定多视角观测数据、起始视角和视觉目标，模型预测一条到达目标且避开障碍物的路径。对 18 个前沿 LVLM 的评估揭示出相对场景结构与度量重建之间存在一致的差距；即使表现最佳的 GPT-6-Astra 在结构得分上达到 81.4%，但在度量得分上仅为 58.7%。诊断分析将个体空间能力与重建质量联系起来，表明仅靠关系一致性并不能保证度量准确性。使用 3D 地图注入的实验显示，用真实几何结构替换自生成地图可使导航成功率提升 55.2 至 69.7 个百分点。这一差距表明，下游导航主要受限于感知精度而非规划能力。最后，空间微调在空间和通用视觉语言基准测试中均带来了广泛的性能提升。本工作的贡献总结如下： - **用于空间评估的联合 3D 重建。** 我们引入了 RECONSPATIAL，确立了一种新的评估范式，即在真实的多视角观测基础上，对 LVLMs 联合恢复物体级 3D 边界框进行基准测试。互补的结构和度量得分区分了相对场景一致性与物理尺度和定位。
- **跨多样领域的分层诊断套件。** RECONSPATIAL 涵盖室内、桌面和室外场景，统一了 1,388 个原子项、840 个重建实例和 346 个离线导航片段，以评估局部空间能力、联合场景重建和导航。
- **诊断见解与可迁移的监督信号。** 对十八个前沿模型的评估揭示了普遍存在的“结构–度量”差异。受控干预实验表明，物体级的度量深度比关系线索能带来更大的度量得分提升。下游地图替换解耦了空间感知与规划能力，而空间微调证实了推理能力的可迁移性。

## 2 相关工作

空间推理基准测试。现有的空间推理基准主要聚焦于局部几何查询（Yang et al., 2025; Ma et al., 2025; Wang et al., 2025; Jia et al., 2026; Li et al., 2025a; Yang et al., 2026a）或具身任务执行（Majumdar et al., 2024; Hong et al., 2026; Zhao et al., 2026b）。近期的工作还探索了三维房间生成（Yang et al., 2026b）、IR3D-Bench中合成单图像场景的逆渲染（Liu et al., 2025a）、Video2Layout中的自上而下度量布局（Huang et al., 2025），以及Blueprint-Bench中从公寓照片生成的二维平面图（Petersson et al., 2025）。相比之下，RECONSPATIAL评估基于真实世界多视角观测的联合物体几何结构，通过将预测的三维边界框与标注的真实标注数据（Ground Truth）进行直接比对来评分。其互补的结构得分和度量得分明确地将相对场景布局与物理尺度及相机锚定位置解耦。

用于推理与规划的空间表示。显式空间表示在感知与行动之间提供了至关重要的中间抽象层。近期的智能体方法通过代码执行、工具调用或视觉草图获取的中间信息来支持空间推理（Marsili 等，2025；Wu 等，2025a；Chen 等，2026b；Dai 等，2026；Cho 等，2026），而认知映射方法则研究支撑心理导航的结构化表示（Yang 等，2025；Zhu 等，2026）。互补性工作考察了用于空间推理的数据和训练策略（Ouyang 等，2025；Zhao 等，2026a；Chen 等，2024；Li 等，2026；2025b）。我们在此基础上，将重建的 3D 边界框地图视为一种显式的空间推理表示，直接探究其几何保真度如何支持路径规划。

## 3 以空间评估为目标的重建

RECONSPATIAL 通过要求大视觉语言模型（LVLMs）联合利用多视图图像和对象查询来预测带方向的三维边界框，从而评估其在跨视图空间推理方面的能力。空间问答任务提供了对个体空间能力的互补性测量，而独立的导航任务则用于评估路径规划能力（图2）。

![](images/4.jpg)  

Figure 2: Examples across the four levels of RECONSPATIAL, with reconstruction scoring schematics and navigation annotations on the shown scene. Bold green options mark reference answers. Prompts are abbreviated; complete examples appear in Appendix A.5.

## 3.1 问题表述

设 $\mathcal{V} = (I_1, \ldots, I_N)$ 表示多视角观测的有序序列，其中 $I_1$ 作为参考视角。设 $\mathcal{Q} = \{q_k\}_{k=1}^K$ 表示目标对象查询集合，其中每个查询指定一个对象标识符 $u_{k}$、指定视角 $I_{j_{k}}$、该视角下的二维边界框 $b_{k}$ 以及类别标签 $\ell_{k}$。给定 $\mathcal{V}$ 和 $\mathcal{Q}$，待评估的大视觉语言模型（LVLM）$\mathcal{F}$ 需为每个查询对象输出一个三维定向边界框：

$$
q _ {k} = (u _ {k}, j _ {k}, \mathbf {b} _ {k}, \ell_ {k})
$$

$$
\widehat {\mathcal {S}} = F (\mathcal {V}, \mathcal {Q}) = \{(u _ {k}, \hat {\mathbf {c}} _ {k}, \hat {\mathbf {s}} _ {k}, \hat {\psi} _ {k}) \} _ {k = 1} ^ {K},\tag{1}
$$

其中，$\hat{c}_{k} \in R^{3}$ 和 $\hat{s}_{k} \in R_{+}^{3}$ 分别表示预测的三维边界框的中心和边长，$\hat{\psi}_{k}$ 表示其关于重力轴的偏航角。所有量均以米为单位，表达于一个与重力对齐的坐标系中，该坐标系的水平方向锚定于 $I_{1}$。其原点为参考相机中心在支撑表面上的垂直投影。提供对象标识符、类别标签以及用于开放集检测的图像区域控制信号，同时保持跨视图目标关联及预测相互兼容场景的需求。大型视觉语言模型（LVLM）以结构化的数值输出形式报告对象 ID、中心点、尺寸和偏航角，这些输出经过解析并与参考标注进行评分比对。定向三维边界框使得推断出的几何结构可直接测量，而无需假设模型内部以相同形式表征场景。在附录 A.3 所述的固定解析规则与缺失输出协议下，通过标识符将预测结果与查询对象进行匹配。

Table 1: Anatomy of the reconstruction scores. Metric separates scale-corrected geometry from the size of the required scale correction.

<table><tr><td>Score</td><td>Component</td><td>Quantity tested</td></tr><tr><td>Structure</td><td>Adjacency ShapeAxis order</td><td>Jaccard agreement of local neighbor graphsResidual after planar similarity alignmentChance-corrected Kendall order on three axes</td></tr><tr><td>Metric</td><td>Position View IoU Scale</td><td>AP over normalized localization thresholdsMean top-down and front-view box overlapPenalty for the fitted global scale correction</td></tr></table>

## 3.2 空间保真度的互补维度

一种重建方法可能在保持场景相对组织关系的同时，在物理尺度和以相机为锚点的定位方面存在不准确之处。因此，我们分别对结构性和度量性进行评估：

$$
S _ {\mathrm{ord}} = \frac {1}{3} (S _ {\mathrm{lr}} + S _ {\mathrm{fb}} + S _ {\mathrm{up}}),\tag{2}
$$

$$
S _ {\mathrm{str}} = \frac {1}{3} (S _ {\mathrm{adj}} + S _ {\mathrm{shape}} + S _ {\mathrm{ord}}),\tag{3}
$$

$$
S _ {\mathrm{met}} = \frac {1}{3} (S _ {\mathrm{pos}} + S _ {\mathrm{viewIoU}} + S _ {\mathrm{scale}}).\tag{4}
$$

所有分量得分均位于 $[0, 1]$ 区间内，数值越高表示一致性越好。表 1 总结了各分量所测试的内容；图 2 展示了这六个量。相对布局与方向一致性。设 $g_{i}, p_{i} \in R^{2}$ 为 $n$ 个匹配的真实标注对象和预测对象的水平 $(x, z)$ 中心。对于其无向 k-最近邻边集 $E_{G}, E_{P}$ ，其中 $k = \min(3, n - 1)$ ，定义

$$
r _ {\mathrm{adj}} = \frac {| E _ {G} \cap E _ {P} |}{| E _ {G} \cup E _ {P} |},\tag{5}
$$

$$
r _ {\text { shape }} = \max \left\{0, 1 - \frac {\sum_ {i = 1} ^ {n} \| g _ {i} - \phi (p _ {i}) \| _ {2}}{n (D / 2 + \epsilon)} \right\}.\tag{6}
$$

其中，$D$ 为真实标注中心轴对齐边界框的对角线长度，$\phi(p) = aRp + t$（其中 $R \in \mathrm{SO}(2)$）是基于固定目标 ID 对应关系的最小二乘平面相似变换拟合。邻接性和形状在平面平移、旋转和均匀缩放下保持不变。方向排序保留了该拟合所消除的以相机为锚点的坐标系中的约束。在左–右、前–后和垂直轴上，我们使用肯德尔等级相关系数（Kendall's tie-adjusted correlation）：

$$
r _ {\mathrm{axis}} = \tau_ {b} = \frac {N _ {c} - N _ {d}}{\sqrt {(N _ {c} + N _ {d} + T _ {G}) (N _ {c} + N _ {d} + T _ {P})}}.\tag{7}
$$

$N_{c}$ 和 $N_{d}$ 分别统计一致对与不一致对的数量，$T_{G}$ 和 $T_{P}$ 分别统计仅在真实标注排序或预测排序中并列的对数。恒定或无序的排序得分为原始零分。其一致性高于随机布局。每个原始的相似度得分 $r_j$ 均针对经验性的随机布局参考基准 $b_j$ 进行校正：

$$
S _ {j} = \mathrm{clip} _ {[ 0, 1 ]} \left(\frac {r _ {j} - b _ {j}}{1 - b _ {j} + \epsilon}\right), \qquad \epsilon = 1 / 1 0 ^ {9}.\tag{8}
$$

参考指标对真实边界框内的 n 个水平点或垂直范围内的 n 个高度进行 20 次抽样的平均值。因此，结构度量衡量的是超出偶然机会的一致性，而非奖励在任意布局中产生的关系。对于信息量不足的通道（如 $r_{j} = b_{j} = 1$），例如必然完整的邻接图，其得分为零。每个实例的种子值和数值细节见附录 A.3。以相机为锚点的放置与物理尺度。设 $G_{i}, P_{i} \in R^{3}$ 表示匹配后的 3D 中心。度量方法采用仅含单一尺度的最小二乘拟合，不包含旋转或平移的拟合。位置精度计算的是在四个阈值内成功定位的匹配对象所占比例的平均值：

$$
s = \frac {\sum_ {i} \langle G _ {i} , P _ {i} \rangle}{\sum_ {i} \| P _ {i} \| _ {2} ^ {2} + \epsilon},\tag{9}
$$

$$
S _ {\text { pos }} = \frac {1}{4 n} \sum_ {t \in \{0. 1, 0. 2, 0. 4, 0. 8 \}} \sum_ {i = 1} ^ {n} \mathbf {1} [ \| G _ {i} - s P _ {i} \| _ {2} <   t R _ {g} ],\tag{10}
$$

其中 $R_{g} = \sqrt{\frac{1}{n}} \sum_{i} \|G_{i} - \bar{G}\|_{2}^{2} + \epsilon$ 为真实标注的旋转半径（radius of gyration）。相同的拟合缩放比例被应用于预测的中心点和边界框尺度，用于计算视图交并比（View IoU），该指标对地平面 $(x, z)$ 和正面 $(x, y)$ 投影中的逐对象多边形重叠度进行平均。它综合反映了位置、尺度和朝向方面的误差。第三个分量则对尺度校正本身施加惩罚：

$$
S _ {\mathrm{scale}} = \max \left\{0, 1 - \frac {| \log \max (s , 1 / 1 0 ^ {6}) |}{\log 2} \right\}.\tag{11}
$$

该指标结合了经尺度校正的定位与重叠度，并引入显式的尺度惩罚。绝对位置、尺寸和偏航角误差则作为额外的诊断信息予以保留。

## 3.3 诊断层级与评估域

任务设计与诊断层级。基准任务的设计旨在将相关的空间证据分散至多个视角，要求大型视觉语言模型（LVLMs）比较观测结果并在共享参考系中进行几何推理。由于聚合的重建分数无法隔离各组成部分的故障模式，RECONSPATIAL 在全局重建评估之外，还补充了九个原子级空间问答诊断项，这些诊断项被组织为两个任务族（图 2）。几何感知（Geometric Perception）考察跨视角对应关系、相机位姿、深度顺序及度量深度；空间关系（Spatial Relations）评估以相机和物体为锚点的方向、距离排序、物体对应关系及邻近性。总体而言，RECONSPATIAL 包含 840 个联合重建实例、1,388 个原子级空间问答项目以及 346 个独立的离线导航片段（图 1(b)）。计数指的是任务实例而非不同的物理场景。详细的任务公式化描述见附录 A。 评估领域。室内场景的重建数据源自 ScanNet 和 CA-1M (Dai et al., 2017; Lazarow et al., 2025)；桌面场景的重建数据源自 YCB-Video、T-LESS、HomebrewedDB 和 NOCS (Xiang et al., 2018; Hodaň et al., 2017; Kaskman et al., 2019; Wang et al., 2019)；室外场景的重建数据源自 nuScenes (Caesar et al., 2020)。重建分数首先在每个领域内取平均，然后在三个领域均值之间进行等权平均，以防止较大领域的样本量主导聚合分数。数据构成与构建细节见附录 A 和表 5。

## 3.4 离线导航与成功标准

导航任务独立于重建任务，专门评估大型视觉语言模型（LVLMs）的路径规划能力。每个单房间 episode 提供多视角观测数据、起始视点以及视觉目标。LVLM 需预测相对于起始视点的平面自走路径 $\widehat{P} = \{\widehat{p}_{t}\}_{t=1}^{T}$。到达与避障：对于评估路径 $\mathcal{Q} = \{\mathbf{q}_t\}_{t=1}^T$ 和目标区域 $\mathcal{G}$，成功判定为

$$
\operatorname{Success} (\mathcal {Q}) = \mathbf {1} [ d (\mathbf {q} _ {T}, \mathcal {G}) \leq 1 \mathrm{m} ] \mathbf {1} [ C _ {\text {coll}} (\mathcal {Q}) = 1 ].\tag{12}
$$

其中，$C_{coll}$ 是一种避免性感知碰撞检测机制，利用标注的地平面障碍物进行判断。当在垂直于行进方向 0.2 米范围内存在可通行地板时，该机制允许一定的横向误差；但对于不可避免的障碍穿越以及所有房间边界穿越则予以拒绝。目标对象被排除在碰撞检测之外。报告的评分为满足到达条件和碰撞条件的剧集比例；任何有效路径均被接受，无法解析的路径得分为零。坐标约定及碰撞检测细节见附录 A.4。

Table 2: Main results for eighteen frontier LVLMs. Atomic-task abbreviations are defined in Figure 2; Reconstruction reports three-domain Structure (S), Metric (M), and their mean. Scores are percentages; Navigation uses scale-normalized paths and Overall equally averages the four levels. Best and second-best values are bold and underlined, respectively.

<table><tr><td rowspan="2">Model</td><td colspan="5">Geometric Perception</td><td colspan="5">Spatial Relations</td><td colspan="3">Reconstruction</td><td>Navigation</td><td>Overall</td></tr><tr><td>PC</td><td>CP</td><td>DO</td><td>MD</td><td>Avg.</td><td>Rel</td><td>Allo</td><td>Dist</td><td>OC</td><td>Near</td><td>Avg.</td><td>S</td><td>M</td><td>Avg.</td><td>Avg.</td></tr><tr><td>GPT-6-Astra</td><td>87.9</td><td>70.8</td><td>89.1</td><td>53.6</td><td>75.3</td><td>53.3</td><td>50.8</td><td>61.4</td><td>72.7</td><td>74.0</td><td>62.4</td><td>81.4</td><td>58.7</td><td>70.0</td><td>30.3</td></tr><tr><td>Qwen3.8-Max</td><td>74.0</td><td>56.2</td><td>83.3</td><td>47.1</td><td>65.2</td><td>50.2</td><td>60.3</td><td>54.3</td><td>67.7</td><td>61.5</td><td>58.8</td><td>68.5</td><td>36.7</td><td>52.6</td><td>17.1</td></tr><tr><td>K Kimi-K3</td><td>63.3</td><td>50.6</td><td>72.7</td><td>48.0</td><td>58.6</td><td>36.1</td><td>42.9</td><td>49.2</td><td>65.2</td><td>52.1</td><td>49.1</td><td>68.9</td><td>32.7</td><td>50.8</td><td>21.7</td></tr><tr><td>Gemini-3.8-Flash</td><td>64.2</td><td>54.1</td><td>70.9</td><td>49.5</td><td>59.7</td><td>41.9</td><td>23.8</td><td>65.0</td><td>66.7</td><td>65.6</td><td>52.6</td><td>66.4</td><td>37.6</td><td>52.0</td><td>12.1</td></tr><tr><td>GPT-5.6-Sol</td><td>56.7</td><td>50.9</td><td>72.7</td><td>41.8</td><td>55.5</td><td>42.5</td><td>34.9</td><td>34.0</td><td>53.0</td><td>46.9</td><td>42.3</td><td>71.3</td><td>41.5</td><td>56.4</td><td>21.7</td></tr><tr><td>Claude-Opus-5</td><td>58.1</td><td>51.9</td><td>74.6</td><td>29.6</td><td>53.6</td><td>48.0</td><td>47.6</td><td>54.3</td><td>47.0</td><td>59.4</td><td>51.3</td><td>68.1</td><td>38.9</td><td>53.5</td><td>17.3</td></tr><tr><td>Claude-Fable-5</td><td>55.4</td><td>46.4</td><td>69.1</td><td>38.8</td><td>52.4</td><td>39.2</td><td>44.4</td><td>45.7</td><td>42.4</td><td>65.6</td><td>47.5</td><td>68.7</td><td>39.4</td><td>54.1</td><td>16.2</td></tr><tr><td>Gemini-3.7-Flash</td><td>63.7</td><td>52.7</td><td>58.2</td><td>46.6</td><td>55.3</td><td>42.3</td><td>25.4</td><td>53.3</td><td>69.7</td><td>55.2</td><td>49.2</td><td>53.7</td><td>33.6</td><td>43.6</td><td>16.2</td></tr><tr><td>Z GLM-5.3-Flash</td><td>44.6</td><td>45.9</td><td>74.6</td><td>49.2</td><td>53.6</td><td>31.7</td><td>23.8</td><td>50.8</td><td>47.0</td><td>50.0</td><td>40.7</td><td>68.3</td><td>37.2</td><td>52.8</td><td>15.6</td></tr><tr><td>GPT-5.5</td><td>40.9</td><td>45.8</td><td>74.6</td><td>46.1</td><td>51.9</td><td>34.4</td><td>41.3</td><td>40.6</td><td>51.5</td><td>45.8</td><td>42.7</td><td>65.0</td><td>28.6</td><td>46.8</td><td>17.9</td></tr><tr><td>Doubao-Seed-2.1-Pro</td><td>47.9</td><td>46.0</td><td>63.6</td><td>45.3</td><td>50.7</td><td>33.0</td><td>7.9</td><td>44.2</td><td>74.2</td><td>56.2</td><td>43.1</td><td>63.8</td><td>30.2</td><td>47.0</td><td>17.1</td></tr><tr><td>Grok-4.6</td><td>32.1</td><td>45.9</td><td>80.0</td><td>43.6</td><td>50.4</td><td>33.9</td><td>41.3</td><td>42.1</td><td>59.1</td><td>50.0</td><td>45.3</td><td>63.3</td><td>29.4</td><td>46.4</td><td>15.6</td></tr><tr><td>Gemini-3.1-Pro</td><td>44.6</td><td>43.6</td><td>60.0</td><td>36.3</td><td>46.1</td><td>28.2</td><td>38.1</td><td>26.9</td><td>43.9</td><td>36.5</td><td>34.7</td><td>62.3</td><td>29.6</td><td>45.9</td><td>11.8</td></tr><tr><td>Gemini-3.5-Flash</td><td>48.4</td><td>46.9</td><td>43.6</td><td>36.9</td><td>44.0</td><td>33.9</td><td>31.8</td><td>37.1</td><td>63.6</td><td>49.0</td><td>43.1</td><td>49.1</td><td>32.9</td><td>41.0</td><td>10.1</td></tr><tr><td>Qwen3.7-Plus</td><td>37.7</td><td>41.3</td><td>65.5</td><td>33.4</td><td>44.5</td><td>30.4</td><td>46.0</td><td>32.5</td><td>53.0</td><td>33.3</td><td>39.1</td><td>52.7</td><td>19.6</td><td>36.1</td><td>13.3</td></tr><tr><td>Claude-Opus-4.8</td><td>29.8</td><td>38.0</td><td>56.4</td><td>31.3</td><td>38.9</td><td>26.1</td><td>25.4</td><td>37.6</td><td>28.8</td><td>35.4</td><td>30.7</td><td>55.5</td><td>24.3</td><td>39.9</td><td>9.8</td></tr><tr><td>Claude-Opus-4.7</td><td>29.3</td><td>36.6</td><td>40.0</td><td>34.1</td><td>35.0</td><td>29.2</td><td>23.8</td><td>31.0</td><td>40.9</td><td>26.0</td><td>30.2</td><td>53.9</td><td>21.1</td><td>37.5</td><td>10.1</td></tr><tr><td>MiniMax-M3</td><td>30.7</td><td>37.5</td><td>50.9</td><td>40.5</td><td>39.9</td><td>25.6</td><td>11.1</td><td>26.4</td><td>18.2</td><td>28.1</td><td>21.9</td><td>50.7</td><td>18.2</td><td>34.4</td><td>9.2</td></tr></table>

尺度归一化评估。导航排行榜评估的是经过尺度归一化的路径。对于非零的预测终点，通过一个标量将其到原点的距离与参考终点的距离对齐：

$$
s _ {\mathrm{nav}} = \frac {\| \mathbf {p} _ {T} ^ {*} \| _ {2}}{\| \widehat {\mathbf {p}} _ {T} \| _ {2}}, \qquad \mathbf {q} _ {t} = s _ {\mathrm{nav}} \widehat {\mathbf {p}} _ {t}.\tag{13}
$$

此处 $p_{T}^{*}$ 表示参考路径的终点。到达与碰撞检测均在该变换后的路径上进行。第 4.3 节的地图注入实验则评估未经尺度归一化的路径，协议细节见附录 B.5。

## 4 实验与分析

在本节中，我们在 RECONSPATIAL 的四个层级上评估了 18 款前沿的大型视觉语言模型（LVLMs）。我们考察了整体基准测试格局、结构保真度与度量保真度之间的差异，以及原子能力与联合场景重建之间的差距。此外，我们通过信息注入、验证探针和定性示例深入探究这些发现，并考察跨视图空间监督是否能够迁移至更广泛的 multimodal 任务。

## 4.1 评估设置

该队列包括 GPT-6-Astra（OpenAI，2026）、GPT-5.6-Sol 和 GPT-5.5；Gemini-3.1-Pro（Comanici 等，2025）、Gemini-3.5-Flash（Google，2026）、Gemini-3.7-Flash 和 Gemini-3.8-Flash；Claude-Opus-4.7、Claude-Opus-4.8、Claude-Opus-5 和 Claude-Fable-5；Qwen3.7-Plus（Bai 等，2025）和 Qwen3.8-Max（Qwen Team，2026）；Kimi-K3（Team 等，2026）；Doubao-Seed-2.1-Pro（ByteDance Seed，2026）；MiniMax-M3（MiniMax，2026）；Grok-4.6；以及 GLM-5.3-Flash（Z.ai，2026）。所有模型均采用相同的任务定义、解析器和评分协议。输出格式与可复现性细节见附录 A.3。总体得分对四项能力层级——几何感知、空间关系、重建与导航——赋予相等权重，且“重建”得分在三个物理域内对结构与度量指标取等平均，从而防止划分规模偏差影响聚合结果。

![](images/5.jpg)  

Figure 3: Structure–Metric gaps by domain across eighteen models, ordered as in Table 2. Bars show Structure minus Metric in percentage points. All 54 gaps are positive, with tabletop scenes showing the largest gap for every model.

## 4.2 主要结果

表2展示了整体基准测试的全貌。GPT-6-Astra 确立了性能前沿，以 59.5 的综合得分在四个层级中均位列第一，其次是 Qwen3.8-Max（48.4）。在各能力层级中，次席排名各不相同：Qwen3.8-Max 在两个原子层级中均排名第二，而 GPT-5.6-Sol 在重建任务中排名第二，并与 Kimi-K3 并列导航任务第二。在排行榜更靠后的位置，Claude-Fable-5 在重建任务中排名第三（54.1），但综合排名降至第七（42.5）。因此，相近的综合得分往往掩盖了模型在局部几何推理、场景重建和规划方面的能力差异。在所有模型中，导航任务普遍具有挑战性：即使在尺度归一化评估下，最强的 GPT-6-Astra 仅在 30.3% 的 episode 中取得成功，这促使我们在第 4.3 节通过地图注入实验来探究规划失败的根源。表2显示，即使是表现最强的模型，相对布局恢复与度量重建之间也存在持续存在的差距。图3表明，这种差异在所有 54 个“模型–领域”组合中均存在，且在每个模型的桌面场景中最为显著。室内场景下的差距在不同模型间相对均匀，而桌面和户外场景下的差距则表现出更大的波动性。因此，恢复可识别的对象关系并不能保证用于距离敏感型规划的精确几何结构。各领域的详细结果及评分器鲁棒性检查见附录 B.1 和 A.3。

## 4.3 诊断分析

原子能力与重建。为了考察十八种大型视觉语言模型（LVLMs）在不同任务上的特异性关联，我们在控制其他八个原子任务平均得分的条件下计算偏相关系数。相机位姿与投影框重叠度的相关性为 $r = 0.62$，而深度顺序则反映了前后布局的一致性，相关性为 $r = 0.63$。像素对应关系与度量几何的相关性为 $r = 0.46$，但与邻接关系的相关性极低，仅为 $r = 0.01$，这表明细致的跨视图匹配更紧密地关联于度量几何而非局部邻居关系。这些模式揭示了联合重建中超越整体空间评分的几何需求差异。完整的 correlation matrix 及稳定性分析见附录 B.2。基于此分析，我们利用信息注入实验来考察提供的几何信息如何影响重建和导航过程。几何信息注入。使用 ScanNet 双视图重建数据集，我们为 GPT-5.6-Sol、GPT-6-Astra、Qwen3.8-Max 和 Gemini-3.8-Flash 的提示词补充了真实标注的度量深度线索或关系线索。度量深度线索指定了沿参考相机视轴方向的物体深度（以米为单位）；关系线索描述了深度顺序、成对方向、距离排名以及相机运动。与未添加任何线索的相同提示词相比，两种类型的线索均提升了结构指标（Structure），且度量深度线索在所有四种模型上带来了更大且更一致的度量指标（Metric）增益（图 4）。对于 GPT-5.6-Sol，仅加入深度线索即可使 Metric 提升 18.1 个百分点。度量深度线索 关系线索

![](images/6.jpg)  
(b) Metric

Figure 4: Geometric information injection for reconstruction. Changes are relative to the same prompts without added cues.

另一项条件同时提供了真实深度和相机位姿，但仍遗留 0.28 米的平均物体位置误差，相较于未添加额外线索时的 0.65 米有所降低。深度线索固定了沿相机轴向的位置，但横向位置、尺寸和方向仍需推断。附录 B.3 详细说明了各项条件及对比结果。布局验证与修订。我们研究视觉反馈是否有助于模型评估候选布局并改进其自身重建效果。在验证任务中，GPT-5.6-Sol、Claude-Opus-4.8、Gemini-3.1-Pro 和 Gemini-3.5-Flash 在两种渲染布局之间进行选择：一种保留参考几何结构，另一种扰动物体排列。提供场景照片后，四个模型的选择准确率提升至 95.0–97.5%，表明它们能够利用图像证据判断候选布局的合理性。随后，我们考察渲染反馈是否也有助于模型生成更优的重建结果。GPT-5.6-Sol 重新审视其在未添加额外线索情况下生成的预测结果，使用原始照片及其先前的场景估计；其中一种条件额外提供了该估计的渲染图。两种修订条件下，Metric（指标）相对于原始预测基本保持不变，且相较于仅基于文本的修订，添加渲染图并未带来额外增益，差异仅为 -0.3 个百分点。修订需要对物体的位置、尺寸和方向进行协调调整，而验证仅提供两个固定的备选方案。渲染使得当前估计可见，但未引入外部几何测量数据。因此，仅凭高验证准确率并不能证明渲染反馈足以实现有效的度量校正。

用于导航的场景表示

我们通过比较仅基于图像的规划（Images）、基于模型生成的3D方框地图的规划（Self-map）以及基于参考地图的规划（GT map），来评估显式场景表示在路径规划中的作用。在四种模型中，Self-map 提升了其中三种模型的导航成功率；GPT-5.6-Sol 是例外情况，其成功率保持不变（见表3）。因此，将预测的场景表示显式化已在大多数被评估的模型中带来导航性能的提升。用参考几何结构替换这些预测结果可进一步带来 55.2–69.7 个百分点的性能增益，凸显了场景表示质量对导航的主要制约作用。通过显式指定目标地图入口 $(GT + \text{target ID})$，目标到达率几乎达到完美，而其余失败案例主要涉及碰撞。因此，残余的难度在于：即使已提供目标入口，如何在给定的场景中规划出可行的路线。详细的协议及各组件结果见附录 B.5。

Table 3: Navigation success (%) with 3D box maps, without path rescaling.

<table><tr><td>Model</td><td>Images</td><td>Self-map</td><td>GT map</td><td>GT + target ID</td></tr><tr><td>GPT-5.6-Sol</td><td>15.6</td><td>15.6</td><td>85.3</td><td>90.5</td></tr><tr><td>GPT-6-Astra</td><td>22.5</td><td>35.5</td><td>97.1</td><td>97.4</td></tr><tr><td>Qwen3.8-Max</td><td>9.5</td><td>11.0</td><td>66.2</td><td>78.6</td></tr><tr><td>Gemini-3.8-Flash</td><td>11.8</td><td>18.2</td><td>82.1</td><td>79.8</td></tr></table>

## 4.4 定性分析

图5在每种场景内使用通用的度量轴，未进行逐模型对齐或缩放，对比了室内、桌面和室外的重建结果。在室内场景中，Qwen3.8-Max保留了可识别的物体集群（结构得分：75.7），但度量得分仅为5.3，平均位置误差为1.82米。在桌面场景中，所有四个模型均呈现出合理的布局，而GPT-6-Astra在度量定位方面显著更准确。在室外场景中，各模型保留了障碍物的顺序，但在绝对定位上存在差异；Qwen3.8-Max的平均位置误差为9.02米。这些示例表明，在不同环境中，可识别的场景组织可以与较大的相机相对误差共存。更大视角及更多案例详见附录C。

![](images/7.jpg)  

Figure 5: Reconstruction examples across three domains. Columns compare reference geometry and four models; each scene uses shared metric axes. All 8 indoor, 2 tabletop, and 6 outdoor input views are shown in order above the corresponding reconstructions. Upper and lower geometry views show 3D boxes and ground-plane footprints. Dashed footprints denote GT and triangles mark the reference origin. S/M denote Structure/Metric.

## 4.5 空间监督与迁移

为评估我们空间监督的有效性与迁移能力，我们在不含通用领域训练数据的情况下，使用由 Qwen3.8-Max 生成并经真实标注数据（Ground Truth）过滤的推理轨迹，在涵盖几何感知、空间关系和重建任务的多达 50k 个样本上对 Qwen3.6-35B-A3B $^{2}$ 进行微调。在外部评估中，50k 模型在十个空间基准中的九个以及所有八个通用基准上均取得提升（表 4）。在包括 SITE-Bench (Wang et al., 2025)、BLINK (Fu et al., 2024)、ViewSpatial-Bench (Li et al., 2025a) 和 ERQA (Gemini Robotics Team, 2025) 在内的十个公开空间基准上，平均分从 60.98 提升至 65.13。通用基准的提升包括 VisualPuzzles (Song et al., 2025) 提高 7.9 分，BabyVision (Chen et al., 2026a) 提高 3.6 分。大多数外部迁移增益在 10k 样本时已现端倪，进一步增加数据规模带来的增益较小。完整的基准列表及评估设置见附录 B.6。在 RECONSPATIAL 上，性能随训练规模稳步提升，从 24.39 增至 37.17，整体几何感知、空间关系和重建得分呈现单调增长。导航成功率从 8.1% 的基线最高提升至 11.8%，且随数据规模呈非单调变化。因此，跨视角空间监督带来了广泛的外部迁移能力，并在 RECONSPATIAL 上实现了感知与重建的稳定提升，但将这些增益转化为可靠的规划仍是一个开放挑战。

Table 4: Spatial supervised fine-tuning (SFT) of Qwen3.6-35B-A3B on (a) spatial, (b) general, and (c) RECONSPATIAL evaluations. The external and RECONSPATIAL panels report all three spatial-data doses and their starting-checkpoint reference. Scores are percentages and column-best values are bold; GP/SR and S/M denote Geometric Perception/Spatial Relations and Structure/Metric.

<table><tr><td colspan="12">(a) Spatial benchmarks</td></tr><tr><td>Variant</td><td>SITE</td><td>BLINK</td><td>View Spatial</td><td>ERQA</td><td>Omni Spatial</td><td>3DSR</td><td>MMSI</td><td>Emb Spatial</td><td>SITE Video</td><td>Ref Spatial</td><td>Avg.</td></tr><tr><td>Base</td><td>56.48</td><td>68.15</td><td>48.72</td><td>58.25</td><td>57.99</td><td>64.41</td><td>38.50</td><td>82.72</td><td>71.26</td><td>63.36</td><td>60.98</td></tr><tr><td>SFT 10k</td><td>63.12</td><td>73.82</td><td>52.92</td><td>59.75</td><td>62.95</td><td>67.09</td><td>39.82</td><td>83.74</td><td>72.12</td><td>65.46</td><td>64.08</td></tr><tr><td>SFT 20k</td><td>64.71</td><td>76.62</td><td>53.57</td><td>60.75</td><td>62.56</td><td>68.66</td><td>42.42</td><td>84.18</td><td>73.22</td><td>63.45</td><td>65.01</td></tr><tr><td>SFT 50k</td><td>65.54</td><td>75.42</td><td>54.20</td><td>62.75</td><td>62.30</td><td>68.53</td><td>42.50</td><td>84.56</td><td>72.84</td><td>62.64</td><td>65.13</td></tr></table>

<table><tr><td colspan="10">(b) General benchmarks</td></tr><tr><td rowspan="2">Variant</td><td colspan="2">Multimodal knowledge</td><td colspan="2">Visual reasoning</td><td colspan="2">Charts and diagrams</td><td colspan="2">Scene / perceptual reliability</td><td rowspan="2">Avg.</td></tr><tr><td>MMMU</td><td>MMBench CN</td><td>Visual Puzzles</td><td>Baby Vision</td><td>CharXiv</td><td>AI2D</td><td>Real WorldQA</td><td>Hallusion Bench</td></tr><tr><td>Base</td><td>80.89</td><td>89.94</td><td>53.42</td><td>24.23</td><td>74.70</td><td>92.26</td><td>82.75</td><td>78.55</td><td>72.09</td></tr><tr><td>SFT 10k</td><td>81.56</td><td>90.79</td><td>63.36</td><td>30.67</td><td>76.30</td><td>92.55</td><td>82.88</td><td>76.34</td><td>74.30</td></tr><tr><td>SFT 20k</td><td>82.00</td><td>90.94</td><td>62.24</td><td>27.06</td><td>78.10</td><td>92.78</td><td>83.01</td><td>78.13</td><td>74.28</td></tr><tr><td>SFT 50k</td><td>82.56</td><td>91.56</td><td>61.30</td><td>27.84</td><td>77.00</td><td>92.78</td><td>83.66</td><td>79.92</td><td>74.58</td></tr></table>

<table><tr><td colspan="8">(c) RECONSPATIAL</td></tr><tr><td rowspan="2">Configuration</td><td>GP</td><td>SR</td><td colspan="3">Reconstruction</td><td rowspan="2">Nav.</td><td rowspan="2">Overall</td></tr><tr><td>Avg.</td><td>Avg.</td><td>S</td><td>M</td><td>Avg.</td></tr><tr><td>Base (reference)</td><td>38.44</td><td>20.03</td><td>42.52</td><td>19.48</td><td>31.00</td><td>8.10</td><td>24.39</td></tr><tr><td>Spatial SFT (10k)</td><td>49.29</td><td>35.91</td><td>50.11</td><td>26.48</td><td>38.29</td><td>11.80</td><td>33.82</td></tr><tr><td>Spatial SFT (20k)</td><td>50.43</td><td>40.87</td><td>52.70</td><td>26.33</td><td>39.52</td><td>8.40</td><td>34.80</td></tr><tr><td>Spatial SFT (50k)</td><td>54.22</td><td>43.37</td><td>54.74</td><td>26.60</td><td>40.67</td><td>10.40</td><td>37.17</td></tr></table>

## 5 结论与局限性

在本研究中，RECONSPATIAL 将多视角三维场景重建确立为一个原则性基准，旨在连接局部空间感知与整体场景一致性以及下游规划任务。针对 18 种前沿的大型视觉语言模型（LVLMs），我们的评估揭示了相对场景结构与度量重建之间持续存在的差距。诊断分析表明，仅凭关系一致性无法保证度量精度；而下游地图替换实验则证明，导航失败主要源于感知几何结构的缺陷，而非规划逻辑的问题。此外，跨视图空间微调为空间及通用视觉-语言基准测试带来了广泛的迁移能力。局限性与未来工作：若干局限性指明了未来的研究方向。首先，物理对象通过带方向的三维边界框表示，省略了细粒度表面网格、可动部件以及连续自由空间的占用情况。其次，我们的导航评估聚焦于单房间内的离线开环规划，以解耦执行噪声，但未考察闭环恢复和多房间探索。最后，空间微调仅在单一模型族上进行了评估。将这些评估扩展至更广泛的架构和交互式物理环境，是构建可靠具身空间智能的关键前沿领域。

## 伦理声明

数据获取与隐私保护。RECONSPATIAL 基于现有的公开研究数据集和内部机器人录制数据（附录 A）。所有资产的制作与再分发均严格遵守原始许可协议及允许使用政策。为保护隐私，所有真实场景均已经过筛选，确保不包含任何个人身份信息。更广泛的影响与安全。本基准旨在推动基础三维空间感知与推理的发展。所有导航任务均使用预录制的观测数据和地图进行离线评估，不涉及实体机器人的实际操作或安全风险。虽然提高指标精度对于构建更可靠的具身智能体至关重要，但在现实世界中的部署仍需独立的、严格的安全验证与故障安全机制。

## AI使用声明

我们使用大语言模型协助进行稿件编辑、代码开发和图表制作。此外，采用 Qwen3.8-Max 生成推理轨迹和目标响应，用于空间微调（附录 B.6）。所有 AI 辅助生成的输出、代码及合成数据均经作者人工核查，作者对本文所呈现的所有方法、结果与主张承担全部责任。

## REFERENCES

Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

AgiBot-World-Contributors, Qingwen Bu, Jisong Cai, et al. AgiBot World Colosseo: A Large-scale Manipulation Platform for Scalable and Intelligent Embodied Systems. arXiv preprint arXiv:2503.06669, 2025. URL https://arxiv.org/abs/2503.06669.

Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025.

ByteDance Seed. Seed 2.1 Pro, 2026. URL https://seed.bytedance.com/en/seed2\_1.

Holger Caesar, Varun Bankiti, Alex H. Lang, Sourabh Vora, Venice Erin Liong, Qiang Xu, Anush Krishnan, Yu Pan, Giancarlo Baldan, and Oscar Beijbom. nuScenes: A multimodal dataset for autonomous driving. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020. URL https://arxiv.org/abs/1903.11027.

Boyuan Chen, Zhuo Xu, Sean Kirmani, Brian Ichter, Danny Driess, Pete Florence, Dorsa Sadigh, Leonidas Guibas, and Fei Xia. SpatialVLM: Endowing vision-language models with spatial reasoning capabilities, 2024. URL https://arxiv.org/abs/2401.12168.

Liang Chen, Weichu Xie, Yiyan Liang, et al. BabyVision: Visual Reasoning Beyond Language. arXiv preprint arXiv:2601.06521, 2026a. URL https://arxiv.org/abs/2601.06521.

Siyi Chen, Mikaela Angelina Uy, Chan Hee Song, Faisal Ladhak, Adithyavairavan Murali, Qing Qu, Stan Birchfield, Valts Blukis, and Jonathan Tremblay. Spacetools: Tool-augmented spatial reasoning via double interactive RL. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 37109–37120, 2026b.

Seokju Cho, Ryo Hachiuma, Abhishek Badki, Hang Su, Byung-Kwan Lee, Chan Hee Song, Sifei Liu, Subhashree Radhakrishnan, Seungryong Kim, Yu-Chiang Frank Wang, and Min-Hung Chen. SpatialClaw: Rethinking action interface for agentic spatial reasoning. arXiv preprint, 2026.

Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

Angela Dai, Angel X. Chang, Manolis Savva, Maciej Halber, Thomas Funkhouser, and Matthias Nießner. ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2432–2443, 2017. URL https://arxiv.org/abs/1702.04405.

Yalun Dai, Hao Li, Shulin Tian, Runmao Yao, Yuhao Dong, Fangzhou Hong, Zhaoxi Chen, Fangfu Liu, Tao Wang, Kim-Hui Yap, and Ziwei Liu. S-Agent: Spatial tool-use elicits reasoning for spatial intelligence, 2026. URL https://arxiv.org/abs/2606.20515.

Mengfei Du, Binhao Wu, Zejun Li, Xuanjing Huang, and Zhongyu Wei. EmbSpatial-Bench: Benchmarking Spatial Understanding for Embodied Tasks with Large Vision-Language Models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), 2024. URL https://arxiv.org/abs/2406.05756.

Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-MME: The first-ever comprehensive evaluation benchmark of multi-modal LLMs in video analysis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 24108–24118, 2025.

Chaoyou Fu, Haozhi Yuan, Yuhao Dong, Yi-Fan Zhang, Yunhang Shen, Xiaoxing Hu, Xueying Li, Jinsen Su, Chengwu Long, Xiaoyao Xie, Yongkang Xie, Xiawu Zheng, Xue Yang, Haoyu Cao, Yunsheng Wu, Ziwei Liu, Xing Sun, Caifeng Shan, and Ran He. Video-mme-v2: Towards the next stage in benchmarks for comprehensive video understanding, 2026. URL https://arxiv.org/abs/2604.05015.

Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A. Smith, Wei-Chiu Ma, and Ranjay Krishna. BLINK: Multimodal Large Language Models Can See but Not Perceive. In European Conference on Computer Vision (ECCV), 2024. URL https://arxiv.org/abs/2404.12390.

Gemini Robotics Team. Gemini Robotics: Bringing AI into the Physical World. arXiv preprint arXiv:2503.20020, 2025. URL https://arxiv.org/abs/2503.20020. Source of the ERQA (Embodied Reasoning Question Answering) benchmark.

Google. Gemini 3.5 Flash, 2026. URL https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-5/.

Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024. URL https://arxiv.org/abs/2310.14566.

Tomáš Hodaň, Pavel Haluza, Štěpán Obdržálek, Jiří Matas, Manolis Lourakis, and Xenophon Zabulis. T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects. In IEEE Winter Conference on Applications of Computer Vision (WACV), pp. 880–888, 2017.

Yining Hong, Jiageng Liu, Han Yin, Manling Li, Leonidas Guibas, Fei-Fei Li, Jiajun Wu, and Yejin Choi. ESI-Bench: Towards embodied spatial intelligence that closes the perception-action loop. arXiv preprint arXiv:2605.18746, 2026.

Yibin Huang, Wang Xu, Wanyue Zhang, Helu Zhi, Jingjing Huang, Yangbin Xu, Yangang Sun, Conghui Zhu, and Tiejun Zhao. Video2Layout: Recall and reconstruct metric-grounded cognitive map for spatial reasoning. arXiv preprint arXiv:2511.16160, 2025.

Mengdi Jia, Zekun Qi, Shaochen Zhang, Wenyao Zhang, Xinqiang Yu, Jiawei He, He Wang, and Li Yi. OmniSpatial: Towards comprehensive spatial reasoning benchmark for vision language models. In International Conference on Learning Representations, 2026.

Tao Jiang, Tianyuan Yuan, Yicheng Liu, Chenhao Lu, Jianning Cui, Xiao Liu, Shuiqi Cheng, Jiyang Gao, Huazhe Xu, and Hang Zhao. Galaxea Open-World Dataset and G0 Dual-System VLA Model. arXiv preprint arXiv:2509.00576, 2025. URL https://arxiv.org/abs/2509.00576.

Roman Kaskman, Sergey Zakharov, Ivan Shugurov, and Slobodan Ilic. HomebrewedDB: RGB-D Dataset for 6D Pose Estimation of 3D Objects. In Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW), 2019.

Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A Diagram Is Worth A Dozen Images. In European Conference on Computer Vision (ECCV), pp. 235–251, 2016. URL https://arxiv.org/abs/1603.07396.

Justin Lazarow, David Griffiths, Gefen Kohavi, Francisco Crespo, and Afshin Dehghan. Cubify Anything: Scaling Indoor 3D Object Detection. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 22225–22233, 2025. URL https://openaccess.thecvf.com/content/CVPR2025/html/Lazarow\_Cubify\_Anything\_Scaling\_Indoor\_3D\_Object\_Detection\_CVPR\_2025\_paper.html.

Vincent Leroy, Yohann Cabon, and Jérôme Revaud. Grounding image matching in 3d with mast3r. In European conference on computer vision, pp. 71–91. Springer, 2024.

Dinging Li, Yingxiu Zhao, Xinrui Cheng, Kangheng Lin, Hongbo Peng, Hongxing Li, Zixuan Wang, Yuhong Dai, Haodong Li, Jia Wang, Yukang Shi, Liang Zhao, Jianjian Sun, Zheng Ge, Xiangyu Zhang, Weiming Lu, Jun Xiao, Yueting Zhuang, and Yongliang Shen. SpatialEvo: Self-evolving spatial intelligence via deterministic geometric environments, 2026. URL https://arxiv.org/abs/2604.14144.

Dingming Li, Hongxing Li, Zixuan Wang, Yuchen Yan, Hang Zhang, Siqi Chen, Guiyang Hou, Shengpei Jiang, Wenqi Zhang, Yongliang Shen, et al. ViewSpatial-Bench: Evaluating multi-perspective spatial localization in vision-language models. arXiv preprint arXiv:2505.21500, 2025a.

Hongxing Li, Dingming Li, Zixuan Wang, Yuchen Yan, Hang Wu, Wenqi Zhang, Yongliang Shen, Weiming Lu, Jun Xiao, and Yueting Zhuang. SpatialLadder: Progressive training for spatial reasoning in vision-language models, 2025b. URL https://arxiv.org/abs/2510.08531.

Zhen Li, Chuanhao Li, Xiaofeng Mao, Shaoheng Lin, Ming Li, Shitian Zhao, Zhaopan Xu, Xinyue Li, Yukang Feng, Jianwen Sun, Zizhen Li, Fanrui Zhang, Jiaxin Ai, Zhixiang Wang, Yuwei Wu, Tong He, Jiangmiao Pang, Yu Qiao, Yunde Jia, and Kaipeng Zhang. Sekai: A Video Dataset towards World Exploration. arXiv preprint arXiv:2506.15675, 2025c. URL https://arxiv.org/abs/2506.15675.

Parker Liu, Chenxin Li, Zhengxin Li, Yipeng Wu, Wuyang Li, Zhiqin Yang, Zhenyuan Zhang, Yunlong Lin, Sirui Han, and Brandon Y. Feng. IR3D-Bench: Evaluating vision-language model scene understanding as agentic inverse rendering. arXiv preprint arXiv:2506.23329, 2025a.

Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. RDT-1B: a diffusion foundation model for bimanual manipulation. In International Conference on Learning Representations, volume 2025, pp. 29982–30009, 2025b.

Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, Kai Chen, and Dahua Lin. MMBench: Is Your Multi-modal Model an All-around Player? In European Conference on Computer Vision (ECCV), 2024. URL https://arxiv.org/abs/2307.06281.

Wufei Ma, Haoyu Chen, Guofeng Zhang, Yu-Cheng Chou, Jieneng Chen, Celso De Melo, and Alan Yuille. 3DSRBench: A comprehensive 3D spatial reasoning benchmark. In 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pp. 6924–6934. IEEE, 2025.

Arjun Majumdar, Anurag Ajay, Xiaohan Zhang, Pranav Putta, Sriram Yenamandra, Mikael Henaff, Sneha Silwal, Paul Mcvay, Oleksandr Maksymets, Sergio Arnaud, et al. OpenEQA: Embodied question answering in the era of foundation models. In 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 16488–16498. IEEE, 2024.

Damiano Marsili, Rohun Agrawal, Yisong Yue, and Georgia Gkioxari. Visual agentic AI for spatial reasoning with a dynamic API, 2025. URL https://arxiv.org/abs/2502.06787.

MiniMax. MiniMax-M3, 2026. URL https://www.minimax.io/models/text/m3.

OpenAI. GPT-6 Astra: A new generation of intelligence, September 2026. URL https://openai.com/index/gpt-6-astra/.

Kun Ouyang, Yuanxin Liu, Haoning Wu, Yi Liu, Hao Zhou, Jie Zhou, Fandong Meng, and Xu Sun. SpaceR: Reinforcing MLLMs in video spatial reasoning. arXiv preprint arXiv:2504.01805, 2025.

Lukas Petersson, Axel Backlund, Axel Wennström, Hanna Petersson, Callum Sharrock, and Arash Dabiri. Blueprint-Bench: Comparing spatial intelligence of LLMs, agents and image models, 2025. URL https://arxiv.org/abs/2509.25229.

Qwen Team. Qwen3.8-Max: A New Bar for Coding and Cowork, 2026. URL https://qwen.ai/blog?id=qwen3.8.

Thomas Sch"ops, Johannes L. Sch"onberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, and Andreas Geiger. A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3260–3269, 2017. URL https://openaccess.thecvf.com/content\_cvpr\_2017/html/Schops\_A\_Multi-View\_Stereo\_CVPR\_2017\_paper.html.

Yueqi Song, Tianyue Ou, Yibo Kong, Zecheng Li, Graham Neubig, and Xiang Yue. VisualPuzzles: Decoupling Multimodal Reasoning Evaluation from Domain Knowledge. arXiv preprint arXiv:2504.10342, 2025. URL https://arxiv.org/abs/2504.10342.

Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, Jianfeng Cai, Xinyuan Cai, Peizhou Cao, Yuxuan Cao, Ziwei Chai, Y Charles, et al. Kimi K3: Open frontier intelligence. arXiv preprint arXiv:2607.24653, 2026.

Homer Walke, Kevin Black, Abraham Lee, Moo Jin Kim, Max Du, Chongyi Zheng, Tony Zhao, Philippe Hansen-Estruch, Quan Vuong, Andre He, Vivek Myers, Kuan Fang, Chelsea Finn, and Sergey Levine. BridgeData V2: A Dataset for Robot Learning at Scale. In Proceedings of the 7th Conference on Robot Learning (CoRL), 2023. URL https://arxiv.org/abs/2308.12952.

He Wang, Srinath Sridhar, Jingwei Huang, Julien Valentin, Shuran Song, and Leonidas J. Guibas. Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2642–2651, 2019. URL https://arxiv.org/abs/1901.02970.

Tai Wang, Xiaohan Mao, Chenming Zhu, Runsen Xu, Ruiyuan Lyu, Peisen Li, Xiao Chen, Wenwei Zhang, Kai Chen, Tianfan Xue, Xihui Liu, Cewu Lu, Dahua Lin, and Jiangmiao Pang. EmbodiedScan: A Holistic Multi-Modal 3D Perception Suite Towards Embodied AI. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024a. URL https://arxiv.org/abs/2312.16170.

Wenqi Wang, Reuben Tan, Pengyue Zhu, Jianwei Yang, Zhengyuan Yang, Lijuan Wang, Andrey Kolobov, Jianfeng Gao, and Boqing Gong. SITE: Towards spatial intelligence thorough evaluation. In 2025 IEEE/CVF International Conference on Computer Vision (ICCV), pp. 9058–9069. IEEE, 2025.

Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, Alexis Chevalier, Sanjeev Arora, and Danqi Chen. CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs. In Advances in Neural Information Processing Systems (NeurIPS), volume 37, pp. 113569–113697, 2024b. URL https://arxiv.org/abs/2406.18521.

Junfei Wu, Jian Guan, Kaituo Feng, Qiang Liu, Shu Wu, Liang Wang, Wei Wu, and Tieniu Tan. Reinforcing spatial reasoning in vision-language models with interwoven thinking and visual drawing. In Advances in Neural Information Processing Systems, 2025a.

Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, Shichao Fan, Xinhua Wang, Fei Liao, Zhen Zhao, Guangyu Li, Zhao Jin, Lecheng Wang, Jilei Mao, Ning Liu, Pei Ren, Qiang Zhang, Yaoxu Lyu, Mengzhen Liu, Jingyang He, Yulin Luo, Zeyu Gao, Chenxuan Li, Chenyang Gu, Yankai Fu, Di Wu, Xingyu Wang, Sixiang Chen, Zhenyu Wang, Pengju An, Siyuan Qian, Shanghang Zhang, and Jian Tang. RoboMIND: Benchmark on Multi-embodiment Intelligence Normative Data for Robot Manipulation. In Robotics: Science and Systems (RSS), 2025b. doi: 10.15607/RSS.2025.XXI.152. URL https://arxiv.org/abs/2412.13877.

xAI. RealWorldQA. https://huggingface.co/datasets/xai-org/RealworldQA, 2024. Real-world spatial-understanding QA benchmark released by xAI with Grok-1.5V; CC BY-ND 4.0.

Yu Xiang, Tanner Schmidt, Venkatraman Narayanan, and Dieter Fox. PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes. In Robotics: Science and Systems (RSS), 2018. URL https://arxiv.org/abs/1711.00199.

Jihan Yang, Shusheng Yang, Anjali W. Gupta, Rilyn Han, Fei-Fei Li, and Saining Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10632–10643. IEEE, 2025.

Sihan Yang, Runsen Xu, Yiman Xie, Sizhe Yang, Mo Li, Jingli Lin, Chenming Zhu, Xiaochen Chen, Haodong Duan, Xiangyu Yue, Dahua Lin, Tai Wang, and Jiangmiao Pang. MMSI-Bench: A benchmark for multi-image spatial intelligence. In International Conference on Learning Representations, 2026a.

Yixuan Yang, Zhen Luo, Wanshui Gan, Jinkun Hao, Junru Lu, Jinghao Yan, Zhaoyang Lyu, and Xudong Xu. Code-as-Room: Generating 3D Rooms from Top-Down View Images via Agentic Code Synthesis. arXiv preprint arXiv:2605.18451, 2026b. URL https://arxiv.org/abs/2605.18451.

Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner, and Angela Dai. ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2023. URL https://arxiv.org/abs/2308.11417.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024. URL https://arxiv.org/abs/2311.16502.

Z.ai. GLM-5.3-Flash, 2026. URL https://z.ai/blog/glm-5.3-flash.

Enhan Zhao, Wei Wu, Yuanrui Zhang, Xueliang Zhao, and Di He. Ouroboros-Spatial: Closing the data-model loop for spatial reasoning, 2026a. URL https://arxiv.org/abs/2606.11719.

Yanpeng Zhao, Wentao Ding, Hongtao Li, Baoxiong Jia, and Zilong Zheng. ESPIRE: A diagnostic benchmark for embodied spatial reasoning of vision-language models, 2026b. URL https://arxiv.org/abs/2603.13033.

Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, and Shanghang Zhang. RoboRefer: Towards Spatial Referring with Reasoning in Vision-Language Models for Robotics. In Advances in Neural Information Processing Systems (NeurIPS), 2025. URL https://arxiv.org/abs/2506.04308.

Qihui Zhu, Shouwei Ruan, Xiao Yang, Hao Jiang, Yao Huang, Shiji Zhao, Hanwei Fan, Hang Su, and Xingxing Wei. Mind over space: Can multimodal large language models mentally navigate? arXiv preprint arXiv:2603.21577, 2026.

## A TASK CONSTRUCTION, EVALUATION, AND EXAMPLES

RECONSPATIAL is constructed around cross-view scenes: answering a query requires combining observations from multiple viewpoints, since no single view provides the complete task evidence. We organize each source into scene records linking images, camera geometry, and available point-or object-level annotations, from which we derive task-specific questions and reference answers; all scores are computed analytically from these annotations. For each task, we describe its inputs, reference frame, answer space, and construction; for reconstruction and navigation, we also give the evaluation protocol. Table 5 reports task-level domains, counts, and input views, and Section A.5 gives complete examples with visual inputs, prompts, and reference answers.

Table 5: Data composition of RECONSPATIAL across L1–L4.

<table><tr><td>Task</td><td>Domain</td><td>Instances</td><td>Views</td><td>Chance (%)</td></tr><tr><td colspan="5">L1: Geometric Perception</td></tr><tr><td></td><td>Indoor</td><td>56</td><td></td><td></td></tr><tr><td>Pixel correspondence</td><td>Tabletop</td><td>118</td><td>2</td><td>16.8</td></tr><tr><td></td><td>Outdoor</td><td>42</td><td></td><td></td></tr><tr><td>Camera pose</td><td>Indoor, outdoor</td><td>361</td><td>2</td><td>15.6</td></tr><tr><td>Depth ordering</td><td>Indoor</td><td>55</td><td>2</td><td>12.5</td></tr><tr><td>Metric depth</td><td>Indoor</td><td>107</td><td>2</td><td>31.2</td></tr><tr><td colspan="5">L2: Spatial Relations</td></tr><tr><td>Camera-anchored relation</td><td>Indoor</td><td>227</td><td>2</td><td>12.5</td></tr><tr><td>Object-anchored relation</td><td>Indoor</td><td>63</td><td>2</td><td>12.5</td></tr><tr><td>Distance ranking</td><td>Indoor</td><td>197</td><td>2</td><td>16.7</td></tr><tr><td>Object correspondence</td><td>Indoor</td><td>66</td><td>2–6</td><td>20.7</td></tr><tr><td>Nearest object</td><td>Indoor</td><td>96</td><td>3</td><td>25.0</td></tr><tr><td colspan="5">L3: Scene Reconstruction</td></tr><tr><td></td><td>Indoor</td><td>475</td><td>2 / 8</td><td></td></tr><tr><td>Oriented-box reconstruction</td><td>Tabletop</td><td>89</td><td>2</td><td>-</td></tr><tr><td></td><td>Outdoor</td><td>276</td><td>6</td><td></td></tr><tr><td colspan="5">L4: Navigation</td></tr><tr><td>Offline path prediction</td><td>Indoor</td><td>346</td><td>11–23</td><td>-</td></tr></table>

Note. Counts are task instances, not distinct physical scenes; views denote input frames. Chance (%) is the mean inverse number of options per item; for metric depth, it is the score of a constant-depth prediction.

## A.1 GEOMETRIC PERCEPTION

Pixel correspondence. The input contains two views and a query marker in the first. The second view contains five to eight colored candidate markers, and the model selects the marker corresponding to the same physical surface point. Candidate locations are sampled around the projected correspondence so that image proximity alone does not identify the answer. Items are scored by exact multiple-choice accuracy. The data cover indoor scenes from ScanNet (Dai et al., 2017), outdoor scenes from Sekai (Li et al., 2025c), and robot observations from AgiBot World (AgiBot-World-Contributors et al., 2025), BridgeData V2 (Walke et al., 2023), RoboMIND (Wu et al., 2025b), Galaxea Open-World (Jiang et al., 2025), RDT-1B-associated recordings (Liu et al., 2025b), and in-house data. Robot examples pair distinct viewpoints from head-mounted, wrist-mounted, and external third-person cameras, according to the cameras available in each source. Existing correspondence annotations are used where available. For robot observations, we detect target regions and use MASt3R (Leroy et al., 2024) to obtain cross-view matches and 3D point maps, retaining candidate matches whose associated 3D points agree spatially.

Camera pose. Two views are presented without intrinsics or field of view. Translation is quantized into eight egocentric directions relative to the first camera; rotation is represented by its sense and magnitude. The reported score is the mean of translation and rotation accuracy. This discrete formulation avoids conflating geometric understanding with unstable free-form numeric formatting, and querying translation as a direction accommodates sources with poses defined only up to scale. View pairs and their relative camera transformations come from ScanNet (Dai et al., 2017), ScanNet++ (Yeshwanth et al., 2023), ETH3D (Sch'ops et al., 2017), and Sekai (Li et al., 2025c).

Depth ordering and metric depth. Both tasks use ScanNet scenes with EmbodiedScan annotations (Dai et al., 2017; Wang et al., 2024a) and CA-1M (Lazarow et al., 2025). Target objects are selected across views, and their annotated 3D centres are transformed into a designated reference camera frame; their coordinates along its viewing axis define the reference depths. In depth ordering, four objects are designated by boxes across two views, and the model orders their centres by depth along the second camera's viewing axis. The output is one of eight candidate permutations and is scored by exact accuracy; every adjacent pair in the sorted sequence differs by at least $0.3\mathrm{m}$ to avoid ambiguous orderings. In metric depth, the model receives two views with four named, boxed objects and predicts each object's depth in metres along a designated reference camera axis, as a JSON mapping from object identifiers to real-valued depths. At least one object is marked in the other view, requiring its depth to be expressed in the reference camera frame. We report the mean accuracy at relative-error thresholds $\{5, 10, 20, 40\}\%$ ; the ordering-specific separation criterion is not imposed.

## A.2 SPATIAL RELATIONS

Spatial relation tasks draw on object-level geometry from ScanNet images (Dai et al., 2017) with EmbodiedScan oriented-box annotations (Wang et al., 2024a), and from CA-1M (Lazarow et al., 2025). Scene records associate object centres, orientations, instance identities, and visibility across views, and each query distributes the required object evidence across views.

Camera-anchored relation. Two objects are selected from different views so that neither view contains both. The model adopts the first camera's orientation and classifies the direction of one object relative to the other into eight horizontal sectors; the reference answer maps their relative displacement in that frame to a sector. The reference-frame requirement distinguishes cross-view perspective taking from a comparison of image-plane positions.

Object-anchored relation. The reference frame is defined by an anchor object's own front direction rather than by a camera. The position of a target observed in another view is transformed into this frame to determine its direction relative to the anchor, using the same eight-direction output space as the camera-anchored task. Anchors are restricted to ScanNet categories with a meaningful front, and candidate examples are manually checked for orientation ambiguity.

Distance ranking. Each item specifies three object pairs whose members may occur in different views. The model ranks the pairs by the Euclidean 3D distance between their centres, and the six possible permutations form the answer space. This task measures inter-object metric structure and differs from depth ordering, which is defined along a camera axis.

Object correspondence (OC). This task uses same-category, size-similar instances that cannot be reliably distinguished by their names; instance identities and per-view visibility determine the answer. In the matching variant, the first image marks a target with a red box and the query view marks candidates with distinct colors; the model selects the same instance or reports that it is not visible. In the missing-instance variant, context views assign colors to several instances and the model identifies which one is absent from the query view. The two variants are micro-averaged into one score.

Nearest object. A reference object and four candidates are distributed across three views. The model selects the candidate whose annotated 3D centre is closest to the reference, scored by four-way accuracy. Construction records the true distance margin and screens simple image-space cues such as box area and image centre.

## A.3 SCENE RECONSTRUCTION

Construction. Indoor scenes come from ScanNet images (Dai et al., 2017) with EmbodiedScan oriented-box annotations (Wang et al., 2024a), and from CA-1M (Lazarow et al., 2025) with its own box annotations; tabletop scenes from YCB-Video (Xiang et al., 2018), T-LESS (Hodaň et al., 2017), HomebrewedDB (Kaskman et al., 2019), and NOCS (Wang et al., 2019); and outdoor scenes from nuScenes (Caesar et al., 2020). We transform the object annotations into a gravity-aligned frame anchored to the reference camera, using the ground or tabletop as the height reference. Selected views provide complementary observations of the scene, and projection associates the queried 3D boxes with image regions. Each instance pairs these multi-view observations and object queries with oriented-box annotations in the shared frame, requiring the partial observations to be combined into a joint layout.

Table 6: Reconstruction scorer controls on all 840 instances, scored with the official per-instance seeds and equal domain weights. Each control alters the ground truth: shuffled boxes permute object centres, depth flattening sets all depths to the scene mean, and random scale applies one log-uniform factor in $[1/3, 3]$ . Stochastic controls average eight construction seeds.

<table><tr><td>Control</td><td>Structure</td><td>Metric</td><td>Pos.</td><td>View IoU</td><td>Scale</td></tr><tr><td>GT copy</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td></tr><tr><td>Shuffled boxes</td><td>8.7</td><td>23.2</td><td>12.8</td><td>8.2</td><td>48.6</td></tr><tr><td>Depth flattened</td><td>50.2</td><td>63.9</td><td>34.3</td><td>57.3</td><td>100.0</td></tr><tr><td>Random scale</td><td>100.0</td><td>76.9</td><td>100.0</td><td>100.0</td><td>30.6</td></tr><tr><td>Shuffled + scale</td><td>8.9</td><td>15.2</td><td>12.9</td><td>8.4</td><td>24.4</td></tr></table>

Output format and reproducibility. Reconstruction instances query an average of 6.73, 5.64, and 8.62 objects in indoor, tabletop, and outdoor scenes. Centres and extents are in metres, with +x to the right, +y upward, and -z along the reference camera's horizontal viewing direction; the origin lies below the reference camera on the floor, ground, or table surface, and the front camera serves as the reference view for nuScenes. Responses must be a JSON object listing each queried object's identifier, category, centre, size, and yaw; the parser performs no generative repair.

Predicted boxes are matched by queried object ID. Instances with fewer than three matched objects receive zero on both headline scores; otherwise the geometric components use the matched subset. Coverage is reported separately and does not enter Structure or Metric. Saved empty or unparseable outputs receive zero on both headline scores. The random-layout reference in Structure uses a fixed per-instance seed, so all scores are deterministic.

Scorer controls. Controls built from the ground truth (Table 6) confirm that each score responds to its intended property: random rescaling leaves Structure at 100.0 but lowers Metric to 76.9, depth flattening lowers both, and shuffled assignments reduce both to near their floors. A fully corrupted prediction, with shuffled assignments and a random scale, scores lower on Structure (8.9) than on Metric (15.2), so the Structure–Metric gap does not arise from Metric having a lower floor.

Sensitivity to scoring choices. Model rankings remain stable under alternative component weights and scale tolerances, as shown in Table 7. All variants use the same 840-instance scores, retain failed outputs as zero, and weight the three domains equally. Removing the scale term changes the headline ranking most: position and overlap already allow a fitted scale, so removing its penalty also removes the requirement for physical calibration.

As a completeness check, we multiply each instance's Structure and Metric by the fraction of queried objects matched, retaining the same domain aggregation. Rankings on both scores and their reconstruction average remain unchanged; the average decreases by at most 0.17 percentage points, and Structure exceeds Metric in every model–domain combination.

## A.4 NAVIGATION

Offline path prediction. Navigation episodes use first-person images and camera trajectories from ScanNet (Dai et al., 2017), with obstacle maps derived from EmbodiedScan object geometry (Wang et al., 2024a). We organize the observations into a numbered tour sequence and select a starting viewpoint and a target object. The start is specified by an image frame, with a centred scene object indicating the initial heading; the goal is specified by its object name, frame index, and image bounding box. Its metric coordinates must be inferred from the observations.

Table 7: Spearman correlation between the eighteen-model ranking under each alternative scoring convention and the headline Structure or Metric ranking on the full reconstruction suite. Default scoring weights each Structure component and each Metric component (Pos. / View IoU / Scale) equally, with a $2 \times$ scale tolerance in Eq. (11).

<table><tr><td>Alternative scoring convention</td><td>Ranking</td><td>Spearman ρ</td></tr><tr><td>Structure: five channels weighted equally</td><td>Structure</td><td>1.000</td></tr><tr><td>Metric: weights 0.4 / 0.2 / 0.4</td><td>Metric</td><td>1.000</td></tr><tr><td>Metric: weights 0.25 / 0.25 / 0.5</td><td>Metric</td><td>0.994</td></tr><tr><td>Metric: weights 0.5 / 0.5 / 0 (no scale term)</td><td>Metric</td><td>0.953</td></tr><tr><td>Scale tolerance 1.5×</td><td>Metric</td><td>0.996</td></tr><tr><td>Scale tolerance 2× (default)</td><td>Metric</td><td>1.000</td></tr><tr><td>Scale tolerance 3×</td><td>Metric</td><td>0.988</td></tr></table>

The task is to predict a path that avoids furniture and obstacles and reaches the target's vicinity. The output is an ordered sequence of ground-plane waypoints in metres, with the origin at the start, x pointing right, and y forward (with +z upward for 3D box maps, unlike the y-up reconstruction convention), serialized as

$$
\begin{array}{l} \text { <  bev\_task\_pred coords = "0 x1 y1; 0 x2 y2; ... 0 xn yn" > } \\ \text { < /bev\_task\_pred>} \end{array}
$$

Here, 0 is the fixed track identifier of the moving agent. Reference routes are obtained from recorded camera-trajectory segments or planned on the obstacle map and expressed in the same start-centred frame. Evaluation assesses target arrival and collision avoidance, allowing alternative feasible routes.

Collision checking. The avoidability-aware check uses annotated ground-plane obstacle footprints. At a sampled path point inside an obstacle, a shallow graze is tolerated if free floor exists within 0.2 metres on either side, perpendicular to the direction of travel. A crossing fails when neither side offers such an escape. Room-boundary crossings are always failures, and the target object is excluded from collision checking. This tolerance accounts for small lateral errors; it is not a requirement for a 0.2-metre empty buffer around the path. Any path satisfying both arrival and collision conditions is accepted, without requiring agreement with a particular reference traversal. Unparseable paths score zero for all models, without model-specific parser relaxation.

## A.5 TASK EXAMPLES

Each example groups its visual input, prompt, and reference answer.

## 01 Pixel correspondence

![](images/8.jpg)

GEOMETRIC PERCEPTION

![](images/9.jpg)

## PROMPT

The Cyan triangle in the first image marks a specific location. Which colored marker in the second image shows the same physical point?
A. Lime    B. Magenta    C. White    D. Purple
E. Green    F. Yellow    G. Pink    H. Orange √

Please answer with the correct option.

REFERENCE ANSWER

H. Orange

## 02 Camera pose

![](images/10.jpg)

GEOMETRIC PERCEPTION

![](images/11.jpg)

## PROMPT

These two images were captured by a moving camera: the first image is viewpoint 1 and the second image is viewpoint 2 of the same scene. Relative to the FIRST camera (looking along its own forward direction), in which direction did the camera MOVE from viewpoint 1 to viewpoint 2?

A. Forward √ B. Backward-left C. Left D. Forward-left
E. Backward F. Right G. Backward-right H. Forward-right

Please answer directly with only the letter of the correct option and nothing else.

REFERENCE ANSWER

A. Forward

## 03 Depth ordering

![](images/12.jpg)

GEOMETRIC PERCEPTION

![](images/13.jpg)

## PROMPT

Two photos show the same room from different viewpoints. Consider these 4 objects: object 1 = the doorframe (box [869, 192, 949, 537] in image 2); object 2 = the table (box [404, 562, 977, 972] in image 2); object 3 = the refrigerator (box [19, 118, 221, 978] in image 1); object 4 = the cabinet (box [32, 42, 449, 264] in image 2). Order them by DEPTH along IMAGE 2's viewing direction, from NEAREST (closest to the image-2 camera) to FARTHEST. Each option lists object numbers nearest-first.

A. (4, 3, 1, 2) B. (3, 2, 4, 1)

E. (1, 2, 3, 4) F. (1, 4, 3, 2)

C. $(3, 4, 1, 2)$

D. $(1, 2, 4, 3)$

Answer with a single option letter.

G. $(2, 3, 4, 1)$ √

H. $(4, 3, 2, 1)$

REFERENCE ANSWER

G. $(2, 3, 4, 1)$

## 04 Metric depth

![](images/14.jpg)

GEOMETRIC PERCEPTION

![](images/15.jpg)

## PROMPT

Two photos show the same room from different viewpoints. Consider these 4 objects: object 1 = the chair (box [400, 173, 826, 793] in image 1); object 2 = the table (box [901, 696, 985, 983] in image 1); object 3 = the chair (box [589, 185, 898, 537] in image 2); object 4 = the table (box [675, 397, 985, 793] in image 2). Boxes are [x0, y0, x1, y1] in pixel coordinates normalized to 0-1000 (origin at the top-left, x rightward, y downward).

For EACH object, estimate its DEPTH along IMAGE 1's viewing direction: how far in metres the object's centre is in front of the IMAGE-1 camera, measured along that camera's viewing direction (i.e. its depth, NOT the straight-line distance to the camera).

Answer with real metric values in metres, to two decimals. Do not answer with ranges or words.

Output ONE JSON object and NOTHING else:

{"depth\_m": {"1": <number>, "2": <number>, "3": <number>, "4": <number>}}

REFERENCE ANSWER

{"depth\_m": {"1": 2.0, "2": 1.25, "3": 4.03, "4": 3.46}}

## 05 Camera-anchored relation

![](images/16.jpg)

SPATIAL RELATIONS

![](images/17.jpg)

## PROMPT

The two pictures are two camera views of the same room, taken from different spots but sharing some overlapping content. Each object below shows up in only ONE of the pictures and is marked by a bounding box $[x0, y0, x1, y1]$ (normalized 0-1000; origin top-left, x to the right, y downward).

\- Object 1 = the oven, box [123, 564, 265, 733] in the FIRST picture.

\- Object 2 = the plant, box [300, 659, 440, 948] in the SECOND picture.

Put yourself in the shoes of whoever took the FIRST picture, facing the way that picture points. Relative to Object 2, which way is Object 1? (front = further from you into the scene, back = closer to you, left / right = your own left / right.)  
A. front √ B. front-right C. right D. back-right  
E. back F. back-left G. left H. front-left

Reply with a single letter.

REFERENCE ANSWER

## A. front

## 06 Object-anchored relation

![](images/18.jpg)

SPATIAL RELATIONS

## PROMPT

These two images show the same room from different angles.

Object 1 (Image 1): couch, box [779, 828, 928, 982]

Object 2 (Image 2): cushion, box [664, 129, 785, 258]

Boxes are [x1, y1, x2, y2], normalized to 0-1000.

From the perspective of Object 1 (facing its own front), which relative direction is Object 2?
A. front √ B. front-right C. right D. back-right
E. back F. back-left G. left H. front-left

Reply with a single letter.

A. front

## REFERENCE ANSWER

## 07 Distance ranking

![](images/19.jpg)

SPATIAL RELATIONS

![](images/20.jpg)

## PROMPT

These two images are different viewpoints of the same room. Boxes are [x0, y0, x1, y1] in pixel coordinates normalized to 0-1000 (origin at the top-left, x rightward, y downward). Consider these three object pairs: - Pair 1: the blackboard in image 1 (at box [671, 43, 944, 238]) and the computer in image 2 (at box [712, 293, 767, 456])

\- Pair 2: the monitor in image 1 (at box [666, 260, 907, 504]) and the pipe in image 2 (at box [248, 176, 353, 281])
- Pair 3: the book in image 1 (at box [235, 451, 359, 530]) and the monitor in image 2 (at box [901, 61, 981, 169])
Rank the pairs from CLOSEST to FARTHEST by the real-world 3D distance between the two objects in each pair (each option lists pair numbers closest-first).

A. (2, 3, 1) B. (1, 2, 3) C. (3, 1, 2) √ D. (3, 2, 1)
E. (2, 1, 3) F. (1, 3, 2)

Answer with the option letter only.

REFERENCE ANSWER

C. $(3, 1, 2)$

## 08 Nearest object

![](images/21.jpg)

![](images/22.jpg)

SPATIAL RELATIONS

## PROMPT

![](images/23.jpg)

These 3 images are different viewpoints of the same room. Boxes are [x0, y0, x1, y1] in pixel coordinates normalized to 0-1000 (origin at the top-left, x rightward, y downward).

Reference object: the monitor in image 1 (at box [778, 106, 962, 181]).

Candidates:

\- A. the desk in image 3 (at box [46, 652, 132, 886])

\- B. the blackboard in image 2 (at box [235, 77, 917, 419])

\- C. the chair in image 3 (at box [62, 126, 233, 614])

\- D. the bin in image 2 (at box [847, 772, 972, 963])

Which candidate is CLOSEST to the monitor in the real 3D room? Each object appears in only one of the images, so you must relate the viewpoints to each other. Answer with the option letter only.

## REFERENCE ANSWER

## B. the blackboard in image 2

## 09 Object correspondence: matching

![](images/24.jpg)

SPATIAL RELATIONS

![](images/25.jpg)

## PROMPT

The first image marks one target chair with a red box. In the last image, several chairs are each marked with a colored box. Which colored chair is the same object as the red-boxed target?
A. green    B. orange    C. purple    D. Not visible

Please answer directly with only the letter of the correct option and nothing else.

REFERENCE ANSWER

E. blue

## 10 Object correspondence: missing instance

![](images/26.jpg)

![](images/27.jpg)

SPATIAL RELATIONS

![](images/28.jpg)

PROMPT

The first 2 image(s) mark 4 different bar stools, each with a colored box. The last image shows the same room from another viewpoint. Which colored bar stool is missing from the last image?
A. red
B. green
C. blue √
D. orange

Please answer directly with only the letter of the correct option and nothing else.

REFERENCE ANSWER

C. blue

## 11 Joint scene reconstruction

![](images/29.jpg)

![](images/30.jpg)

## PROMPT

```txt
You are given two photographs of the same indoor room, taken from two nearby viewpoints with overlapping fields of view. Reconstruct the 3D layout of the listed objects as a structured scene.

COORDINATE SYSTEM (right-handed, three.js/glTF, units = METERS):
- +Y is up (against gravity); y = 0 is the FLOOR; an object's y is the height of its box CENTER above the floor.
- The horizontal origin (x=0, z=0) is directly below the camera of IMAGE 1.
- -Z is the direction IMAGE-1's camera looks (forward); +X is its right.

OBJECTS TO PLACE (each is marked by a 2D box in ONE image; box is normalized 0-1000, origin top-left, x->right, y->down). Place every listed object:
    1 id "dishwasher_1" | dishwasher | IMAGE 1 | box [28, 535, 412, 979]
    2 id "refrigerator_1" | refrigerator | IMAGE 2 | box [767, 301, 982, 969]
    3 id "cabinet_1" | cabinet | IMAGE 2 | box [559, 299, 827, 777]
    4 id "sink_1" | sink | IMAGE 1 | box [371, 400, 713, 663]
    5 id "counter_1" | counter | IMAGE 1 | box [17, 424, 364, 654]

FOR EACH listed object output its 3D oriented bounding box:
- center [x, y, z] (meters; y = box-center height above the floor)
- size [w, h, d] (meters, in the object's OWN axes: w = width along its local X, h = height along Y/up, d = depth along its local Z/front-back)
- yaw_deg (rotation about +Y; 0 = object's front (+local Z) faces -Z; positive = counter-clockwise seen from above)

GUIDANCE:
- Use the two OVERLAPPING views to triangulate depth and relative position.
- Estimate REAL metric sizes from commonsense (a dining chair seat ~0.45 m, an interior door ~2 m). The whole scene must be self-consistent and at real scale.
- Put objects at plausible heights (on the floor, on a table, wall-mounted...).

You may reason first. Then output ONE JSON object and NOTHING after it, using the exact ids given above:

```json
{"objects": [{"id":"<id>", "category":"<cat>", "center":[x,y,z], "size":[w,h,d], "yaw_deg":a]}
```

## REFERENCE ANSWER

<table><tr><td>Object</td><td>center (m)</td><td>size [w, h, d] (m)</td><td>yaw_deg</td></tr><tr><td>1 dishwasher_1</td><td>[-0.502, 0.448, -1.374]</td><td>[0.680, 0.892, 0.114]</td><td>-158.490</td></tr><tr><td>2 refrigerator_1</td><td>[0.869, 0.841, -1.677]</td><td>[0.809, 1.661, 0.281]</td><td>-158.490</td></tr><tr><td>3 cabinet_1</td><td>[0.159, 0.435, -1.603]</td><td>[0.810, 0.869, 0.245]</td><td>-158.490</td></tr><tr><td>4 sink_1</td><td>[0.067, 0.789, -1.829]</td><td>[0.729, 0.243, 0.573]</td><td>-158.490</td></tr><tr><td>5 counter_1</td><td>[-0.845, 0.868, -1.501]</td><td>[1.234, 0.132, 0.580]</td><td>-158.490</td></tr></table>

## 12 Offline navigation

## NAVIGATION

![](images/31.jpg)

## PROMPT

You are given 19 discrete first-person frames (numbered 1-19) of an indoor tour.

Starting Position: You are at the viewpoint of Frame #19, facing the couch centered in the image.

Coordinate System: Origin (0.00, 0.00) is your current position. +y is straight ahead, +x is to your right (in meters). Each waypoint is a coordinate (x, y) in this local frame.

Navigation Goal: Walk to the mat shown in Frame #11 (bounding box [33, 484, 365, 662], normalized pixels 0-1000).

No numeric goal coordinate is provided — estimate the distances yourself from the tour images. Report the path in meters as best you can (only its overall direction and shape are scored).

Task: Plan a collision-free path to the goal, routing around furniture and obstacles rather than heading straight for it (a direct line is often blocked).

Output Format: Output ONLY the planned path XML tag. Use the prefix 0 (a fixed track id for you, the mover) before each waypoint:

<bev\_task\_pred coords="0 x1 y1; 0 x2 y2; ... 0 xn yn"></bev\_task\_pred> (Each x, y in meters to 2 decimal places. The first waypoint should be near 0.00 0.00, and the last should be close to the goal.)

## REFERENCE ANSWER

<bev\_task\_pred coords="0 0.00 0.00; 0 -0.38 0.68; 0 -1.06 2.77; 0 -2.10 2.70"></bev\_task\_pred>

Table 8: Structure (S) and Metric (M) reconstruction scores across indoor, tabletop, and outdoor scenes. Scores are percentages.

<table><tr><td rowspan="2">Model</td><td colspan="2">Indoor</td><td colspan="2">Tabletop</td><td colspan="2">Outdoor</td></tr><tr><td>S</td><td>M</td><td>S</td><td>M</td><td>S</td><td>M</td></tr><tr><td>GPT-6-Astra</td><td>72.5</td><td>50.9</td><td>87.4</td><td>55.8</td><td>84.1</td><td>69.4</td></tr><tr><td>GPT-5.6-Sol</td><td>56.8</td><td>34.9</td><td>82.2</td><td>41.1</td><td>74.8</td><td>48.4</td></tr><tr><td>Claude-Fable-5</td><td>54.8</td><td>29.8</td><td>74.5</td><td>39.4</td><td>76.8</td><td>49.1</td></tr><tr><td>Claude-Opus-5</td><td>53.9</td><td>28.4</td><td>76.8</td><td>38.3</td><td>73.7</td><td>50.0</td></tr><tr><td>GLM-5.3-Flash</td><td>56.5</td><td>32.6</td><td>74.6</td><td>34.8</td><td>73.9</td><td>44.3</td></tr><tr><td>Qwen3.8-Max</td><td>56.3</td><td>34.2</td><td>77.0</td><td>28.5</td><td>72.1</td><td>47.4</td></tr><tr><td>Gemini-3.8-Flash</td><td>55.0</td><td>33.5</td><td>74.7</td><td>34.8</td><td>69.4</td><td>44.6</td></tr><tr><td>Kimi-K3</td><td>54.9</td><td>33.6</td><td>77.9</td><td>19.8</td><td>73.7</td><td>44.6</td></tr><tr><td>Doubao-Seed-2.1-Pro</td><td>54.9</td><td>33.8</td><td>76.4</td><td>24.6</td><td>59.9</td><td>32.3</td></tr><tr><td>GPT-5.5</td><td>54.4</td><td>32.1</td><td>73.6</td><td>22.5</td><td>67.0</td><td>31.2</td></tr><tr><td>Grok-4.6</td><td>50.5</td><td>30.4</td><td>71.6</td><td>19.2</td><td>67.9</td><td>38.6</td></tr><tr><td>Gemini-3.1-Pro</td><td>53.8</td><td>30.1</td><td>69.6</td><td>20.4</td><td>63.5</td><td>38.1</td></tr><tr><td>Gemini-3.7-Flash</td><td>45.1</td><td>28.9</td><td>58.2</td><td>28.6</td><td>57.7</td><td>43.3</td></tr><tr><td>Gemini-3.5-Flash</td><td>36.2</td><td>25.4</td><td>58.1</td><td>37.5</td><td>53.0</td><td>35.9</td></tr><tr><td>Claude-Opus-4.8</td><td>40.8</td><td>19.2</td><td>60.0</td><td>16.9</td><td>65.6</td><td>36.7</td></tr><tr><td>Claude-Opus-4.7</td><td>41.4</td><td>22.0</td><td>61.5</td><td>10.4</td><td>58.7</td><td>30.8</td></tr><tr><td>Qwen3.7-Plus</td><td>43.2</td><td>15.6</td><td>72.3</td><td>14.1</td><td>42.6</td><td>29.1</td></tr><tr><td>MiniMax-M3</td><td>38.6</td><td>20.9</td><td>54.8</td><td>12.8</td><td>58.9</td><td>20.8</td></tr></table>

## B ADDITIONAL ANALYSES

This appendix details the analyses in Section 4, in the order they appear in the main text.

## B.1 PER-DOMAIN RESULTS

Table 8 decomposes reconstruction by domain. Structure exceeds Metric for every model in every domain, but the size of the gap depends on the domain. It is largest on tabletop scenes (20.6–58.2 points), where Structure is highest but Metric often collapses: with small objects, a modest scale error becomes a large relative error. Indoor scenes yield the lowest Structure for all but one model, and outdoor scenes the highest Metric for most models. Rankings also shift across domains; for example, Gemini-3.5-Flash ranks fifth on tabletop Metric despite a low overall reconstruction score. ScanNet and CA-1M are pooled into one indoor average.

## B.2 CROSS-LEVEL ASSOCIATIONS

Raw task-score correlations combine differences in overall model performance with task-specific associations. For each atomic score x and reconstruction component y, let z be the mean of the other eight atomic scores across the same eighteen models. We regress x and y separately on an intercept and z, then correlate the residuals:

$$
r _ {\text { partial }} = \operatorname{corr} \bigl (x - \widehat {x} (z), y - \widehat {y} (z) \bigr).\tag{14}
$$

Figure 6 reports the full matrix, and Table 9 compares selected raw and partial correlations. Raw correlations are uniformly high, but most fall sharply after adjustment, indicating that they largely reflect overall model strength. Depth ordering and front-back order remain the most stable pair (partial r = 0.63, robust to removing any single model), whereas atomic metric depth falls from r = 0.53 to 0.04. These associations are descriptive rather than causal.

## B.3 GEOMETRIC INFORMATION INJECTION

The experiment covers the complete ScanNet two-view reconstruction set: 159 instances from 60 distinct scenes. GPT-5.6-Sol, GPT-6-Astra, Qwen3.8-Max, and Gemini-3.8-Flash receive metric depth cues or relational cues appended to the reconstruction prompt. Relational cues contain object

Table 9: Selected cross-level associations over eighteen models. Partial correlation controls for the mean of the other eight atomic tasks; LOO gives the range after leaving out each model. Task abbreviations follow Table 2.

<table><tr><td>Atomic unit</td><td>Reconstruction axis</td><td>Pearson</td><td>Spearman</td><td>Partial</td><td>LOO range</td></tr><tr><td>PC</td><td>metric</td><td>+0.86</td><td>+0.81</td><td>+0.46</td><td>[+0.38, +0.53]</td></tr><tr><td>PC</td><td>posAP</td><td>+0.78</td><td>+0.77</td><td>+0.34</td><td>[+0.24, +0.42]</td></tr><tr><td>CP</td><td>vIoU</td><td>+0.88</td><td>+0.80</td><td>+0.62</td><td>[+0.29, +0.72]</td></tr><tr><td>DO</td><td>FB</td><td>+0.78</td><td>+0.75</td><td>+0.63</td><td>[+0.51, +0.75]</td></tr><tr><td>MD</td><td>metric</td><td>+0.53</td><td>+0.43</td><td>+0.04</td><td>[-0.10, +0.09]</td></tr><tr><td>Rel</td><td>LR</td><td>+0.63</td><td>+0.58</td><td>-0.04</td><td>[-0.19, +0.07]</td></tr><tr><td>Rel</td><td>posAP</td><td>+0.79</td><td>+0.86</td><td>+0.34</td><td>[+0.23, +0.49]</td></tr><tr><td>Dist</td><td>structure</td><td>+0.60</td><td>+0.58</td><td>-0.06</td><td>[-0.18, +0.09]</td></tr><tr><td>Near</td><td>posAP</td><td>+0.82</td><td>+0.79</td><td>+0.45</td><td>[+0.32, +0.56]</td></tr></table>

Cross-task associations with reconstruction

<table><tr><td>Pixel correspondence</td><td>+0.00</td><td>+0.46</td><td>+0.01</td><td>-0.05</td><td>+0.00</td><td>+0.04</td><td>+0.14</td><td>+0.34</td><td>+0.32</td></tr><tr><td>Camera pose</td><td>+0.07</td><td>+0.64</td><td>+0.14</td><td>+0.04</td><td>+0.02</td><td>+0.11</td><td>-0.05</td><td>+0.52</td><td>+0.62</td></tr><tr><td>Depth ordering</td><td>+0.69</td><td>+0.11</td><td>+0.71</td><td>+0.69</td><td>+0.67</td><td>+0.63</td><td>+0.45</td><td>+0.25</td><td>+0.28</td></tr><tr><td>Metric depth</td><td>+0.17</td><td>+0.04</td><td>+0.18</td><td>+0.07</td><td>+0.17</td><td>+0.12</td><td>+0.29</td><td>-0.01</td><td>+0.05</td></tr><tr><td>Camera-anchored relation</td><td>-0.01</td><td>+0.33</td><td>+0.06</td><td>+0.04</td><td>-0.04</td><td>+0.05</td><td>-0.29</td><td>+0.34</td><td>+0.30</td></tr><tr><td>Object-anchored relation</td><td>+0.22</td><td>+0.06</td><td>+0.24</td><td>+0.27</td><td>+0.10</td><td>+0.18</td><td>-0.02</td><td>+0.06</td><td>+0.09</td></tr><tr><td>Distance ranking</td><td>-0.06</td><td>+0.06</td><td>-0.02</td><td>-0.06</td><td>+0.04</td><td>-0.10</td><td>+0.09</td><td>+0.16</td><td>+0.05</td></tr><tr><td>Object correspondence</td><td>-0.36</td><td>-0.15</td><td>-0.34</td><td>-0.40</td><td>-0.34</td><td>-0.47</td><td>+0.23</td><td>-0.40</td><td>-0.29</td></tr><tr><td>Nearest object</td><td>+0.15</td><td>+0.46</td><td>+0.16</td><td>+0.11</td><td>+0.20</td><td>+0.16</td><td>+0.26</td><td>+0.45</td><td>+0.37</td></tr></table>

18 models · Controlling for the mean score on the other eight atomic tasks.

Figure 6: Cross-level partial correlations across eighteen models on the full reconstruction suite with three-domain aggregation. Each cell controls for the mean score on the other eight atomic tasks.

depth order, pairwise directions, and distance ranks, plus the camera motion with its translation in metres. The baseline is the same prompt without added cues, taken from the leaderboard predictions.

Table 10 reports the resulting changes. Both cue types raise Structure (+7.3 to +20.1 points), while metric depth cues raise Metric consistently across all four models (+9.5 to +18.1); relational cues change Metric by only -4.5 to +4.3, even though the camera translation conveys the scene scale.

Depth and camera pose. Supplying both true depth and the second camera's pose to GPT-5.6-Sol raises Metric to 63.6 and reduces mean object-position error from $0.65\mathrm{m}$ to $0.28\mathrm{m}$ . Lateral placement, extent, orientation, and cross-object consistency still require inference.

## B.4 LAYOUT VERIFICATION AND REVISION

The layout probe evaluates GPT-5.6-Sol, Claude-Opus-4.8, Gemini-3.1-Pro, and Gemini-3.5-Flash. Models select which of two renderings matches the photographs: one retains the reference geometry; the other changes object arrangement while preserving sizes. Object names link photographs to rendered boxes, and perturbations causing interpenetration or unsupported floating are excluded. Table 11(a) compares selection accuracy with and without photographs; image evidence improves layout discrimination across all four models.

Table 10: Score changes from geometric information injection relative to the same prompts without added cues, in percentage points.

<table><tr><td>Model</td><td>Supplied information</td><td>ΔStructure</td><td>ΔMetric</td></tr><tr><td rowspan="2">GPT-5.6-Sol</td><td>Metric depth cues</td><td>+14.7</td><td>+18.1</td></tr><tr><td>Relational cues</td><td>+20.1</td><td>-4.5</td></tr><tr><td rowspan="2">GPT-6-Astra</td><td>Metric depth cues</td><td>+7.3</td><td>+9.5</td></tr><tr><td>Relational cues</td><td>+11.4</td><td>-2.1</td></tr><tr><td rowspan="2">Qwen3.8-Max</td><td>Metric depth cues</td><td>+9.5</td><td>+13.9</td></tr><tr><td>Relational cues</td><td>+9.9</td><td>-2.9</td></tr><tr><td rowspan="2">Gemini-3.8-Flash</td><td>Metric depth cues</td><td>+11.7</td><td>+16.8</td></tr><tr><td>Relational cues</td><td>+17.3</td><td>+4.3</td></tr></table>

Table 11: Layout verification and reconstruction revision. (a) Accuracy in selecting the rendered layout that matches the scene, with and without the photographs. (b) Scores of the original and revised reconstructions.

(a) Layout selection accuracy (%)

<table><tr><td>Model</td><td>With photos</td><td>Without photos</td></tr><tr><td>GPT-5.6-Sol</td><td>95.0</td><td>72.5</td></tr><tr><td>Claude-Opus-4.8</td><td>97.5</td><td>60.0</td></tr><tr><td>Gemini-3.1-Pro</td><td>97.4</td><td>59.5</td></tr><tr><td>Gemini-3.5-Flash</td><td>97.2</td><td>54.1</td></tr></table>

(b) Revision, GPT-5.6-Sol

<table><tr><td>Condition</td><td>Structure</td><td>Metric</td></tr><tr><td>Original</td><td>65.5</td><td>43.5</td></tr><tr><td>Text-only revision</td><td>65.9</td><td>44.0</td></tr><tr><td>Rendered revision</td><td>65.8</td><td>43.7</td></tr></table>

For revision, GPT-5.6-Sol receives the original photographs and its predicted scene JSON and is asked to correct the reconstruction; one condition additionally provides a rendering of that JSON. Metric changes only slightly from the original prediction (+0.4 points for text-only and +0.2 for rendered revision), and adding the rendering changes Metric by only -0.3 points (Table 11(b)). Layout selection and revision are separate tasks, testing error recognition and correction of the model's own geometry, respectively.

## B.5 NAVIGATION MAP INJECTION

The study in Section 4.3 evaluates GPT-5.6-Sol, GPT-6-Astra, Qwen3.8-Max, and Gemini-3.8-Flash on all 346 episodes, each model serving as its own planner. Maps use the reconstruction task's object-centric parameterization: IDs, categories, centres, dimensions, and yaw measured counterclockwise from +x to the width axis. In the self-map condition, the model first selects navigation-relevant objects and predicts their boxes from the episode observations, then plans from those boxes; GT boxes come from EmbodiedScan (Wang et al., 2024a) annotations, with synthetic room-boundary boxes of nominal height 2.5 m. The GT map leaves the model to associate the visual target with a map entry, whereas GT + target ID identifies that entry. Paths are evaluated without endpoint rescaling, $q_{t} = \widehat{p}_{t}$ , so the supplied metric geometry must support planning directly; for GPT-5.6-Sol, image-only success is 21.7% under the scale-normalized leaderboard protocol and 15.6% here.

Table 12 reports success and its components by episode tier. GT maps improve success over self-generated maps for all four models. Self-generated maps increase success for GPT-6-Astra, Qwen3.8-Max, and Gemini-3.8-Flash, while GPT-5.6-Sol remains unchanged. Explicit target identification raises success for GPT-5.6-Sol and Qwen3.8-Max, changes GPT-6-Astra little, and lowers success for Gemini-3.8-Flash.

The outcome components show how the maps help. With images alone, failures stem mainly from collisions: paths reach the target in 31–62% of episodes but are collision-free in only 16–29%. GT maps raise both components above 85% for three of the four models, whereas self-generated maps leave GPT-5.6-Sol's success unchanged at 15.6%. Target identification lifts reach to 99–100% for all models, so the remaining failures are collisions, which explains the slight drop for Gemini-3.8-Flash. Detour episodes (Tier 2) are not harder than human-traversal episodes once GT maps are supplied.

Table 12: Detailed 3D box map results on 346 offline navigation episodes per model, using unscaled metric paths. Tier 1 uses human traversals; Tier 2 requires algorithmically generated detours. Human/solver reference success is 97.7%; a straight-to-goal path succeeds on 14.2%. Scores are percentages; each model serves as its own planner in all four conditions.

<table><tr><td>Model</td><td>Input</td><td>Success</td><td>Reach</td><td>Collision-free</td><td>Tier 1</td><td>Tier 2</td></tr><tr><td rowspan="4">GPT-5.6-Sol</td><td>Images</td><td>15.6</td><td>41.3</td><td>27.7</td><td>18.7</td><td>11.8</td></tr><tr><td>Self-map</td><td>15.6</td><td>43.1</td><td>27.7</td><td>15.5</td><td>15.7</td></tr><tr><td>GT map</td><td>85.3</td><td>92.5</td><td>92.5</td><td>82.4</td><td>88.9</td></tr><tr><td>GT + target ID</td><td>90.5</td><td>100.0</td><td>90.5</td><td>85.5</td><td>96.7</td></tr><tr><td rowspan="4">GPT-6-Astra</td><td>Images</td><td>22.5</td><td>61.8</td><td>29.2</td><td>21.8</td><td>23.5</td></tr><tr><td>Self-map</td><td>35.5</td><td>66.2</td><td>49.4</td><td>37.8</td><td>32.7</td></tr><tr><td>GT map</td><td>97.1</td><td>99.4</td><td>97.4</td><td>95.3</td><td>99.3</td></tr><tr><td>GT + target ID</td><td>97.4</td><td>99.7</td><td>97.7</td><td>95.3</td><td>100.0</td></tr><tr><td rowspan="4">Qwen3.8-Max</td><td>Images</td><td>9.5</td><td>31.2</td><td>16.2</td><td>9.8</td><td>9.2</td></tr><tr><td>Self-map</td><td>11.0</td><td>34.1</td><td>21.4</td><td>12.4</td><td>9.2</td></tr><tr><td>GT map</td><td>66.2</td><td>94.2</td><td>68.8</td><td>59.1</td><td>75.2</td></tr><tr><td>GT + target ID</td><td>78.6</td><td>100.0</td><td>78.6</td><td>75.1</td><td>83.0</td></tr><tr><td rowspan="4">Gemini-3.8-Flash</td><td>Images</td><td>11.8</td><td>38.4</td><td>21.7</td><td>11.9</td><td>11.8</td></tr><tr><td>Self-map</td><td>18.2</td><td>43.9</td><td>28.6</td><td>18.1</td><td>18.3</td></tr><tr><td>GT map</td><td>82.1</td><td>94.8</td><td>85.3</td><td>77.7</td><td>87.6</td></tr><tr><td>GT + target ID</td><td>79.8</td><td>99.1</td><td>80.1</td><td>71.5</td><td>90.2</td></tr></table>

## B.6 SPATIAL FINE-TUNING SETTINGS

We fine-tune Qwen3.6-35B-A3B separately on 10k, 20k, and 50k examples spanning Geometric Perception, Spatial Relations, and scene reconstruction, without general training data. Reasoning traces and answers are generated by Qwen3.8-Max. Multiple-choice examples are selected by answer correctness, while reconstruction examples are selected by ranking their reconstruction scores. Each run starts from the same checkpoint and trains for one epoch with a global batch size of 512, a learning rate of $7 \times 10^{-6}$ with cosine decay; the three runs share the same data recipe and differ only in the number of examples. We follow source-level training/evaluation splits. All variants share decoding settings (temperature 0.6 and top- $p$ 0.95) and a common local inference pipeline.

Spatial evaluations include SITE-Bench and SITE-Bench-Video (Wang et al., 2025), BLINK (Fu et al., 2024), ViewSpatial-Bench (Li et al., 2025a), ERQA (Gemini Robotics Team, 2025), OmniSpatial (Jia et al., 2026), 3DSRBench (Ma et al., 2025), MMSI-Bench (Yang et al., 2026a), EmbSpatialBench (Du et al., 2024), and RefSpatialBench (Zhou et al., 2025).

General evaluations cover the MMMU validation split (Yue et al., 2024), MMBench-CN v1.1 (Liu et al., 2024), VisualPuzzles with direct answers (Song et al., 2025), BabyVision (Chen et al., 2026a), the CharXiv reasoning task (Wang et al., 2024b), AI2D (Kembhavi et al., 2016), RealWorldQA (xAI, 2024), and HallusionBench (Guan et al., 2024).

## C QUALITATIVE CASE STUDIES

We show individual predictions to illustrate the patterns behind the aggregate scores. The cases were chosen as illustrations, including failures of the strongest model, and do not estimate how often each error occurs. All reconstructions are plotted in their raw metric coordinates with shared axes. Section 4.4 compares the three reconstruction domains; the figures below provide larger versions of these examples. Table 13 lists the instance identifiers of all cases.

Table 13: Case identifiers.

<table><tr><td>Case</td><td>Instance identifier</td></tr><tr><td>Indoor (Fig. 7)</td><td>scannet8f/scene0628_02_tour8</td></tr><tr><td>Tabletop (Fig. 8)</td><td>tabletop/tless_000016_356_486</td></tr><tr><td>Outdoor (Fig. 9)</td><td>nusc_c_far8/3a064c48e47b489a8b442b8081f877b6</td></tr><tr><td>Tabletop failure (Fig. 10)</td><td>tabletop/tless_000019_1_115</td></tr><tr><td>Navigation (Fig. 11)</td><td>scene0047_00_ns_t2_8_01160_a1_s2</td></tr><tr><td>Navigation: lounge (Fig. 12a)</td><td>scene0281_00_ns_t2_15_01760_a2_s2</td></tr><tr><td>Navigation: conference room (Fig. 12b)</td><td>scene0291_02_ns_t1_1_00060_s2</td></tr></table>

Indoor. The eight-view indoor example compares the full input sequence with the reference geometry and each model's reconstruction. Shared metric axes expose global displacement that can be obscured by individually aligned visualizations.

![](images/32.jpg)  
Figure 7: Indoor case with all eight input views. Object colors and identifiers match across photographs, 3D boxes, and ground-plane footprints; dashed outlines show the ground truth.

Tabletop. An elevated and a near-horizontal view show eight industrial objects. All four models recover a plausible arrangement (Structure 65.3–79.6), but only GPT-6-Astra also places the objects near their true positions (Metric 69.3); the other three models fall to 15.7–26.9 on Metric.

Outdoor. Six surround cameras observe a row of distant barriers. The models keep the barriers in the right order, but their absolute positions are off by metres: Qwen3.8-Max scores 86.1 on Structure yet only 24.9 on Metric, with a mean position error of 9.02 m.

A failure of the strongest model. In a second tabletop scene, GPT-6-Astra arranges all seven objects correctly relative to one another (Structure 85.8) but places the whole group too far from the camera (Metric 3.8), whereas GPT-5.6-Sol places them much closer to their true positions (Figure 10).

Navigation. In this episode the counter can only be reached by detouring around a central cluster of tables (Figure 11). GPT-6-Astra takes the detour and arrives without collision, whereas the other three models cut through the furniture and stop well short of the counter.

Tabletop scene reconstruction  
![](images/33.jpg)  
Common metric axes. Dashed footprints: ground truth. Triangle: reference origin.  
Figure 8: Tabletop case: eight T-LESS objects seen from an elevated and a near-horizontal camera. Numbers mark the same objects in the inputs and reconstructions; dashed outlines show the ground truth.

Outdoor scene reconstruction  
![](images/34.jpg)  
1 barrier 0 2 car 0 3 barrier 1 4 barrier 2 5 trailer 0 6 barrier 3 7 barrier 4 8 barrier 5 Common metric axes. Dashed footprints: ground truth. Triangle: reference origin.  
Figure 9: Outdoor case with all six surround-camera inputs. The barriers keep a recognizable order across models, while their absolute positions differ.

A failure of metric placement  
![](images/35.jpg)  
Common metric axes. Dashed footprints: ground truth. Triangle: reference origin.  
Visual input: 20-frame tour. Goal: walk to the counter shown in frame 11, starting from frame 20.

Figure 10: Tabletop failure case. GPT-6-Astra keeps the relative layout but shifts the whole group away from the camera; GPT-5.6-Sol stays close to the ground truth.

![](images/36.jpg)  
Scale-normalized paths as scored on the leaderboard. Gray: obstacles; green: target; dotted: reference route; triangle: start; star: endpoint.  
Figure 11: Navigation case requiring a detour. Top: the 20-frame visual input, with the start and target frames outlined. Bottom: a valid reference route and the paths of four models as scored on the leaderboard. Gray polygons are obstacles and the green polygon is the target.

![](images/37.jpg)

Longer routes. Two longer traversals expose complementary errors (Figure 12). In the lounge, Qwen3.8-Max reaches the stool without collision, while the other models miss the target and intersect obstacles. This reverses the outcome of the shorter counter case, illustrating that reliable target grounding remains scene-dependent. In the conference room, GPT-6-Astra and Claude-Opus-5 follow the aisle around the central table. GPT-5.6-Sol reaches the blackboard's vicinity but crosses the furniture, whereas Qwen3.8-Max both crosses the furniture and misses the goal. The latter example shows why arrival and collision avoidance must be assessed together: a plausible endpoint can conceal an infeasible route. Across the longer traversals, models must preserve both the target location and the obstacle layout over the full path.

![](images/38.jpg)  
Scale-normalized paths as scored on the leaderboard. Gray: obstacles; green: target; dotted: reference route; triangle: start; star: endpoint.

(a) Lounge: 6.81 m reference route and 6.37 m start-to-end displacement.  
Visual input: 16-frame tour. Goal: walk to the blackboard shown in frame 7, starting from frame 2.  
![](images/39.jpg)  
(b) Conference room: 7.15 m reference route and 5.20 m start-to-end displacement.

Figure 12: Longer navigation cases, with all 20 input frames in (a) and all 16 in (b). Trajectories use the same scale normalization and scoring as the leaderboard. Gray polygons denote obstacles, green polygons denote the target, and dotted lines show a valid reference route.