# 1. 论文基本信息

## 1.1. 标题

论文标题为 **Reconstruction as Spatial Evaluation: Diagnosing Cross-View Spatial Intelligence in Large Vision-Language Models**（重建作为空间评估：诊断大型视觉语言模型的跨视图空间智能）。标题的核心思想是将"3D场景重建"这一任务本身作为评估手段，而非仅仅作为一个下游应用目标。

## 1.2. 作者

作者团队来自多个机构：

| 机构 | 代表作者 | 研究背景 |
|------|----------|----------|
| 中国科学院自动化研究所 (NLPR, MAIS) | Junfei Wu, Qiang Liu, Shu Wu, Liang Wang, Tieniu Tan | 模式识别与计算机视觉 |
| 阿里巴巴 Token Hub | Qiuyue Wang, Xuhong Huang, Qihang Peng, Mingsheng Li, Jian Guan, Shuai Bai | 大模型研发 |
| 香港大学 | Xuhong Huang | 计算机视觉 |
| 香港中文大学 | Qihang Peng | 多模态学习 |
| 南京大学 | Tieniu Tan | 智能感知与系统 |

该团队兼具学术研究的严谨性和工业界大模型开发的实践经验，这为构建一个既有理论深度又有实际评估价值的基准提供了双重保障。

## 1.3. 发表期刊/会议

论文以预印本形式发布于 arXiv（2025年11月1日），编号为 2611.02026v1。从内容质量和实验规模（18个前沿模型、三个域、四个评估层级）来看，该工作目标投稿于顶级会议（如 NeurIPS、ICLR 或 CVPR）。

## 1.4. 发表年份

2025年11月。

## 1.5. 摘要

本文提出 RECONSPATIAL 基准，核心方法是要求大型视觉语言模型（LVLM）根据真实多视图图像和目标物体查询，联合预测有向3D边界框，并在统一的相机锚定度量坐标系中进行评估。评估分为 Structure（相对布局）和 Metric（物理尺度与位置）两个互补维度。论文发现所有18个前沿模型在 Structure 和 Metric 之间存在持续且显著的差距，并通过诊断分析揭示了这一差距的根源：关系一致性无法保证度量精度，而度量几何误差是下游导航失败的主要原因。

## 1.6. 原文链接

- arXiv 页面：https://arxiv.org/abs/2611.02026v1
- PDF 链接：https://arxiv.org/pdf/2611.02026v1
- 发布状态：预印本（v1）

  ---

# 2. 整体概括

## 2.1. 研究背景与动机

### 核心问题

大型视觉语言模型（LVLMs）的空间智能（spatial intelligence）仍然严重受限。具体而言，模型难以将分散在不同视角中的局部视觉观测整合为一个几何一致的三维世界表示。

### 现有方法的局限

论文精准地识别了当前空间评估的两大范式及其各自的缺陷：

* <strong>静态基准 (Static Benchmarks)</strong>：评估孤立的、单点式的空间判断，例如"A 在 B 的左边吗？""哪个物体距离相机更近？"。问题在于，即使模型能正确回答每一个独立问题，也无法保证它能将这些信息整合成一个自洽的三维场景。论文用了一个非常直观的类比：知道哪个物体更近，并不能确定它们的三维位置和尺寸是否构成一个有效的布局。

* <strong>具身交互基准 (Embodied Benchmarks)</strong>：在模拟环境中通过交互任务（如导航、操作）评估空间理解。问题在于，最终结果同时取决于感知、探索、规划、控制和模拟器特定执行等多个因素，无法隔离评估纯粹的空间推理能力。

### 创新切入点

论文的核心洞察是：**联合3D场景重建**恰好处于静态QA和具身交互之间，是一个理想的评估中间地带。它要求模型同时完成跨视图物体关联、相对相机几何推断和度量尺寸估计，但又不涉及交互式执行或模拟器噪声。

## 2.2. 核心贡献/主要发现

论文的三大贡献：

1. **评估范式的创新**：提出 RECONSPATIAL，将联合3D边界框预测作为空间评估的新范式，并通过 Structure 和 Metric 两个互补维度将"相对布局一致性"与"物理尺度精度"解耦评估。

2. **系统性诊断发现**：
   - 所有18个模型在所有54个模型-域组合中都存在 Structure > Metric 的差距（图3）
   - 关系一致性（如知道A在B左边）不能保证度量精度（如A和B的绝对距离是否正确）
   - 导航失败主要源于感知几何误差，而非规划逻辑缺陷

3. **可迁移的训练信号**：空间微调不仅提升空间任务，还向一般视觉-语言基准产生广泛的正向迁移。

   ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

### 大型视觉语言模型 (Large Vision-Language Model, LVLM)

LVLM 是将视觉编码器（如 ViT）与大语言模型（如 GPT、LLaMA）结合的架构，能够同时理解图像和文本输入，并以文本形式输出回答。本文评估的对象正是这类模型。

### 有向3D边界框 (Oriented 3D Bounding Box)

* **普通3D边界框**：一个轴对齐（axis-aligned）的长方体，由中心点 `(x, y, z)` 和三个边长 `(w, h, d)` 定义，其边平行于坐标轴。
* **有向3D边界框**：在普通3D边界框的基础上增加一个偏航角（yaw angle）$\psi$，允许长方体绕重力轴旋转。这能更准确地表示实际物体的朝向。

  在本文的坐标系中：
* $+X$：参考相机视角的右方
* $+Y$：向上（反重力方向）
* `-Z`：参考相机视角的前方（即相机光轴方向）
* 原点：参考相机中心在支撑面（地面或桌面）上的垂直投影

### 相机锚定度量坐标系 (Camera-Anchored Metric Coordinate Frame)

这是一种以参考相机（通常是第一个视角的相机）为原点和方向基准的三维坐标系。"度量"（metric）意味着坐标单位为米，"相机锚定"意味着水平朝向由参考相机决定。这种坐标系将不同视角的观测统一到同一参考框架下，是评估跨视图空间推理的基础。

### 多视图观测 (Multi-View Observations)

指对同一场景从不同位置/角度拍摄的多张图像。模型需要综合这些信息来推断场景中物体的三维布局。

### 具身AI (Embodied AI)

具身AI 研究的是智能体（如机器人）如何在物理或模拟环境中感知、推理和行动。本文的导航评估借鉴了具身AI的设定，但将其限定为离线（offline）模式，即模型只需根据预录的多视图图像规划路径，不涉及实时交互。

## 3.2. 前人工作

### 静态空间基准

* **SpatialVLM** (Chen et al., 2024)：较早探索LVLM空间推理的工作。
* **SITE-Bench** (Wang et al., 2025)：全面评估空间智能的基准。
* **OmniSpatial** (Jia et al., 2026)：面向LVLM的综合空间推理基准。
* **ViewSpatial-Bench** (Li et al., 2025a)：评估多视角空间定位。
* **MMSI-Bench** (Yang et al., 2026a)：多图空间智能基准。
* **3DSRBench** (Ma et al., 2025)：综合3D空间推理基准。

  这些工作共同的特点是评估**独立的**空间判断，不要求模型联合构建场景。

### 具身评估

* **OpenEQA** (Majumdar et al., 2024)：在具身环境中评估问答能力。
* **ESI-Bench** (Hong et al., 2026)：面向具身空间智能的闭环评估。
* **ESPIRE** (Zhao et al., 2026b)：具身空间推理的诊断基准。

  这些工作的评估结果混合了感知、规划、控制和模拟器执行的影响。

### 与本文最相关的重建类工作

* **IR3D-Bench** (Liu et al., 2025a)：评估合成单图场景的逆渲染。
* **Video2Layout** (Huang et al., 2025)：从视频回忆度量布局。
* **Blueprint-Bench** (Petersson et al., 2025)：从公寓照片生成2D平面图。

  与这些工作相比，RECONSPATIAL 的独特之处在于：(1) 使用真实多视图图像而非合成数据；(2) 评估物体级别的有向3D边界框而非2D布局；(3) 显式区分 Structure 和 Metric 两个互补维度。

## 3.3. 技术演进

空间智能评估的演进可分为三个阶段：

1. <strong>早期（2024年前后）</strong>：以单视图空间问答为主，如"图中有几个物体？""A在B的哪边？"
2. <strong>中期（2025年）</strong>：引入多视图、多图空间问答，但仍以独立查询为主；同时具身基准开始兴起。
3. <strong>当前（2026年）</strong>：本文代表的趋势——从孤立判断走向联合场景重建，将空间评估从"点"推向"面"，并在感知与规划之间建立可诊断的桥梁。

## 3.4. 差异化分析

| 维度 | 静态QA基准 | 具身基准 | RECONSPATIAL |
|------|-----------|---------|-------------|
| 输入 | 单图/少图 | 交互式环境 | 多视图图像+物体查询 |
| 输出 | 分类/排序答案 | 动作序列 | 有向3D边界框集合 |
| 评估对象 | 孤立的局部判断 | 综合任务成功率 | 联合场景几何（Structure + Metric） |
| 是否隔离感知与规划 | 是（但无法评估联合推理） | 否（混合多因素） | 是（独立评估重建与导航） |

---

# 4. 方法论

## 4.1. 方法原理

RECONSPATIAL 的核心思想可以用一句话概括：**如果你能正确重建一个3D场景，你就拥有了正确的空间理解。**

直觉上，联合重建比独立问答困难得多，因为它要求模型同时满足多个几何约束：
* 跨视图的物体对应关系必须一致（同一个物体在不同视角中的投影必须对应同一个3D位置）
* 物体之间的相对位置必须合理（不能出现穿透或悬浮）
* 物体的绝对尺寸必须接近真实世界（不能把椅子预测成桌子大小）
* 所有物体必须在同一个相机锚定坐标系中表达

  论文通过提供已知的2D边界框（而非让模型自行检测）来控制开放集检测的干扰，从而将评估焦点精确锁定在空间推理能力上。

## 4.2. 问题形式化

### 输入定义

设 $\mathcal{V} = (I_1, \ldots, I_N)$ 为有序的多视图观测序列，其中 $I_1$ 为参考视图。

设 $\mathcal{Q} = \{q_k\}_{k=1}^K$ 为目标物体查询集合，其中每个查询为：

$$
q_k = (u_k, j_k, \mathbf{b}_k, \ell_k)
$$

**符号解释：**
* $u_k$：物体标识符（如 $"chair_1"$）
* $j_k$：该物体被标注的视图索引（即在第几个视图中可见）
* $\mathbf{b}_k$：该物体在视图 $I_{j_k}$ 中的2D边界框 $[x_0, y_0, x_1, y_1]$（归一化到 0-1000）
* $\ell_k$：类别标签（如 `"chair"`）

### 输出定义

给定 $\mathcal{V}$ 和 $\mathcal{Q}$，LVLM $F$ 需要为每个查询物体输出一个有向3D边界框：

$$
\widehat{\mathcal{S}} = F(\mathcal{V}, \mathcal{Q}) = \{(u_k, \hat{\mathbf{c}}_k, \hat{\mathbf{s}}_k, \hat{\psi}_k)\}_{k=1}^K
$$

**符号解释：**
* $\hat{\mathbf{c}}_k \in \mathbb{R}^3$：预测的3D边界框中心 `(x, y, z)`，单位为米
* $\hat{\mathbf{s}}_k \in \mathbb{R}_+^3$：预测的边长 `(w, h, d)`，单位为米
* $\hat{\psi}_k$：绕重力轴（$Y$轴）的偏航角，单位为度

  所有量均以米为单位，在重力对齐的坐标系中表达，水平朝向锚定到参考视图 $I_1$。原点为参考相机中心在支撑面上的垂直投影。

### 匹配协议

预测通过物体ID与查询匹配。少于三个匹配物体的实例在两个主要得分上均记为零。

## 4.3. 评估维度详解

RECONSPATIAL 沿两个互补维度评估重建质量：**Structure**（结构）和 **Metric**（度量）。

### Structure 维度（相对布局）

Structure 评估场景中物体之间的相对关系，包括邻接性、形状一致性和方向排序。

**总分公式：**

$$
S_{\text{str}} = \frac{1}{3}(S_{\text{adj}} + S_{\text{shape}} + S_{\text{ord}})
$$

其中 $S_{\text{ord}}$ 本身由三个轴的方向排序平均得到：

$$
S_{\text{ord}} = \frac{1}{3}(S_{\text{lr}} + S_{\text{fb}} + S_{\text{up}})
$$

#### (1) 邻接性 (Adjacency) $S_{\text{adj}}$

**直觉：** 如果两个物体在真实场景中是"邻居"（空间上接近），那么模型预测中它们也应该是邻居。

**计算方法：** 设 $g_i, p_i \in \mathbb{R}^2$ 为第 $i$ 个匹配物体的真值和预测的 `(x, z)` 水平中心。构建各自的 $k$-最近邻（$k$-NN）无向图边集 $E_G$（真值）和 $E_P$（预测），其中 `k = \min(3, n-1)`。

邻接性原始分数为两个边集的 Jaccard 相似度：

$$
r_{\text{adj}} = \frac{|E_G \cap E_P|}{|E_G \cup E_P|}
$$

**符号解释：**
* $E_G \cap E_P$：在真值和预测中都存在的边（正确识别的邻居关系）
* $E_G \cup E_P$：在真值或预测中至少一方存在的边（所有需要关注的邻居关系）

  这个分数对平移、旋转和均匀缩放不变，因为它只看"谁是谁的邻居"，不看具体位置。

#### (2) 形状一致性 (Shape) $S_{\text{shape}}$

**直觉：** 如果模型预测的布局在形状上与真值相似（即经过一个平面相似变换后能很好地对齐），则形状得分为高。

**计算方法：** 使用物体ID对应关系，通过最小二乘拟合一个平面相似变换 $\phi(p) = aRp + t$，其中 $R \in \mathrm{SO}(2)$ 为旋转矩阵，$a$ 为缩放因子，$t$ 为平移向量。

$$
r_{\text{shape}} = \max\left\{0, 1 - \frac{\sum_{i=1}^n \|g_i - \phi(p_i)\|_2}{n(D/2 + \epsilon)}\right\}
$$

**符号解释：**
* $\|g_i - \phi(p_i)\|_2$：第 $i$ 个物体真值水平中心与变换后预测中心的欧氏距离
* $D$：真值物体中心的轴对齐包围盒的对角线长度（用于归一化）
* $\epsilon = 10^{-9}$：防止除零的小常数

  **注意：** 形状分数对平移、旋转和均匀缩放完全不变。它只关心"布局的形状"是否匹配，不关心绝对大小或朝向。

#### (3) 方向排序 (ShapeAxis Order) $S_{\text{ord}}$

**直觉：** 即使布局形状相似，物体在相机锚定坐标系中的左右、前后、上下排序也必须正确。例如，在真值中 A 在 B 的左边，在预测中也必须如此。

**计算方法：** 在左右（left-right）、前后（front-back）和上下（up）三个轴上，分别计算 Kendall's $\tau_b$ 相关系数（处理平局）：

$$
r_{\text{axis}} = \tau_b = \frac{N_c - N_d}{\sqrt{(N_c + N_d + T_G)(N_c + N_d + T_P)}}
$$

**符号解释：**
* $N_c$：一致对数（concordant pairs）——在真值和预测中排序关系一致的物体对
* $N_d$：不一致对数（discordant pairs）——排序关系相反的物体对
* $T_G$：仅在真值中平局的对数（tied in ground truth）
* $T_P$：仅在预测中平局的对数（tied in prediction）

  常数或无定义的排序（如所有物体在同一轴上位置相同）的原始分数为零。

#### (4) 超越随机布局的校正

**关键设计：** 原始相似度 $r_j$ 需要与"随机布局"的参考基线 $b_j$ 比较，以排除"碰巧正确"的情况：

$$
S_j = \text{clip}_{[0,1]}\left(\frac{r_j - b_j}{1 - b_j + \epsilon}\right), \quad \epsilon = 10^{-9}
$$

**符号解释：**
* $b_j$：经验随机布局参考分数，通过对真值包围盒内的 $n$ 个随机水平点（或随机高度）取20次平均得到
* $\text{clip}_{[0,1]}$：将结果截断到 `[0, 1]` 范围

  **设计意义：** 这个校正确保 Structure 衡量的是"超越随机猜测的一致性"，而非"在任何布局下都成立的平凡关系"。

### Metric 维度（物理尺度与位置）

Metric 评估物体在相机锚定度量坐标系中的绝对位置、尺寸和朝向。

**总分公式：**

$$
S_{\text{met}} = \frac{1}{3}(S_{\text{pos}} + S_{\text{viewIoU}} + S_{\text{scale}})
$$

#### (1) 位置精度 (Position) $S_{\text{pos}}$

**直觉：** 模型预测的3D物体中心是否足够接近真值位置？

**计算方法：** 首先，对预测中心进行仅缩放的最小二乘拟合（不拟合旋转或平移），得到缩放因子 $s$：

$$
s = \frac{\sum_i \langle G_i, P_i \rangle}{\sum_i \|P_i\|_2^2 + \epsilon}
$$

**符号解释：**
* $G_i \in \mathbb{R}^3$：第 $i$ 个物体的真值3D中心
* $P_i \in \mathbb{R}^3$：第 $i$ 个物体的预测3D中心
* $\langle G_i, P_i \rangle$：内积
* $\epsilon = 10^{-9}$：小常数

  然后，对四个距离阈值 $\{0.1, 0.2, 0.4, 0.8\}$ 米，计算缩放后预测中心与真值中心的距离是否低于阈值：

$$
S_{\text{pos}} = \frac{1}{4n} \sum_{t \in \{0.1, 0.2, 0.4, 0.8\}} \sum_{i=1}^n \mathbf{1}[\|G_i - sP_i\|_2 < t R_g]
$$

**符号解释：**
* $\mathbf{1}[\cdot]$：指示函数，条件成立为1，否则为0
* $R_g = \sqrt{\frac{1}{n}\sum_i \|G_i - \bar{G}\|_2^2} + \epsilon$：真值物体的回转半径（radius of gyration），用于归一化阈值，使得在不同尺度的场景中评分可比

  **注意：** 这里使用了拟合的缩放因子 $s$，意味着 Metric 中的位置得分允许一定的整体缩放误差。但缩放惩罚通过 $S_{\text{scale}}$ 单独评估。

#### (2) 视图重叠 (View IoU) $S_{\text{viewIoU}}$

**直觉：** 将预测和真值的3D边界框投影到水平面（$x$-$z$ 平面）和正面（$x$-$y$ 平面），投影多边形的重叠程度如何？

**计算方法：** 对每个匹配物体，计算在两个投影面上的 IoU（Intersection over Union，交并比），然后对所有物体取平均。

**设计意义：** View IoU 综合反映了位置误差、尺寸误差和朝向误差。一个物体即使中心对了，如果尺寸或朝向错误，投影也会不匹配。

#### (3) 缩放惩罚 (Scale) $S_{\text{scale}}$

**直觉：** 需要多大的缩放修正才能让预测和真值对齐？修正越大，说明模型的度量估计越差。

$$
S_{\text{scale}} = \max\left\{0, 1 - \frac{|\log \max(s, 10^{-6})|}{\log 2}\right\}
$$

**符号解释：**
* $s$：上面计算得到的最优缩放因子
* $\log$：自然对数
* $\max(s, 10^{-6})$：防止对数下溢出

  **设计意义：** 当 $s = 1$ 时（预测不需要缩放修正），$S_{\text{scale}} = 1$（满分）。当 $s = 2$ 或 $s = 0.5$ 时（预测整体放大或缩小了2倍），$S_{\text{scale}} = 0$。这给出了一个以"2倍缩放"为全失分阈值的线性惩罚。

### 两个维度的互补性

Structure 和 Metric 的关系可以这样理解：
* **Structure** 回答："物体之间的相对关系对不对？"（对平移、旋转、缩放不变）
* **Metric** 回答："物体在相机坐标系中的绝对几何对不对？"（对缩放敏感）

  一个模型可能知道"椅子在桌子旁边"（Structure好），但不知道它们离相机有多远（Metric差）。这正是论文发现的核心问题。

## 4.4. 诊断层级设计

RECONSPATIAL 组织为四个递进层级：

### L1: 几何感知 (Geometric Perception) — 4个原子任务

| 任务 | 缩写 | 描述 | 输入 | 输出 |
|------|------|------|------|------|
| 像素对应 | PC | 在两视图间识别同一物理表面点 | 2张图 + 标记 | 选择题（5-8选项） |
| 相机位姿 | CP | 估计从第一相机到第二相机的平移方向和旋转 | 2张图 | 8方向分类 + 旋转 |
| 深度排序 | DO | 沿第二相机视角轴对4个物体按深度排序 | 2张图 + 4个标注框 | 8种排列之一 |
| 度量深度 | MD | 预测每个物体沿参考相机视角轴的距离（米） | 2张图 + 4个标注框 | JSON映射：ID→深度值 |

### L2: 空间关系 (Spatial Relations) — 5个原子任务

| 任务 | 缩写 | 描述 | 输入 | 输出 |
|------|------|------|------|------|
| 相机锚定关系 | Rel | 从第一相机视角判断物体A相对于物体B的8方向 | 2张图 + 标注框 | 8方向选择 |
| 物体锚定关系 | Allo | 从锚定物体的自身朝向判断目标物体的方向 | 2张图 + 标注框 | 8方向选择 |
| 距离排序 | Dist | 对三对物体按3D欧氏距离排序 | 2张图 + 标注框 | 6种排列之一 |
| 物体对应 | OC | 跨视图匹配同一实例（匹配/缺失变体） | 2-6张图 + 标注框 | 选择题或"不可见" |
| 最近物体 | Near | 从4个候选中选择距离参考物体最近的 | 3张图 + 标注框 | 4选1 |

### L3: 场景重建 (Reconstruction)

如前所述，要求联合输出所有查询物体的有向3D边界框。

### L4: 导航 (Navigation)

给定多视图轨迹图像、起始视角和视觉目标，预测一条从起点到目标且避障的地面路径。

## 4.5. 导航评估协议

### 成功标准

$$
\text{Success}(\mathcal{Q}) = \mathbf{1}[d(\mathbf{q}_T, \mathcal{G}) \leq 1\text{m}] \cdot \mathbf{1}[C_{\text{coll}}(\mathcal{Q}) = 1]
$$

**符号解释：**
* $\mathcal{Q} = \{\mathbf{q}_t\}_{t=1}^T$：预测路径上的采样点序列
* $\mathbf{q}_T$：路径终点
* $\mathcal{G}$：目标物体的地面投影区域（footprint）
* $d(\mathbf{q}_T, \mathcal{G})$：终点到目标区域的距离
* $C_{\text{coll}}(\mathcal{Q})$：碰撞检查结果（1=无碰撞，0=有碰撞）

### 碰撞检查

使用"可避免性感知的"（avoidability-aware）碰撞检查：
* 如果路径某点落入障碍物，但沿垂直于行进方向在0.2米内有自由地面，则视为浅擦（tolerated）
* 如果两侧都没有0.2米的逃逸空间，则判定为碰撞失败
* 房间边界穿越始终为失败
* 目标物体本身不参与碰撞检查

### 尺度归一化

在排行榜评估中，对非零预测端点施加一个缩放因子，使其距离与参考端点距离对齐：

$$
s_{\text{nav}} = \frac{\|\mathbf{p}_T^*\|_2}{\|\widehat{\mathbf{p}}_T\|_2}, \quad \mathbf{q}_t = s_{\text{nav}} \widehat{\mathbf{p}}_t
$$

这允许评估路径的方向和形状正确性，而不完全惩罚尺度误差。但地图注入实验（4.3节）不使用尺度归一化，以真实评估度量几何对导航的影响。

## 4.6. 数据域覆盖

| 域 | 数据集 | 场景类型 | 重建实例数 | 视图数 |
|----|--------|----------|-----------|--------|
| 室内 (Indoor) | ScanNet, CA-1M | 房间 | 475 | 2或8 |
| 桌面 (Tabletop) | YCB-Video, T-LESS, HomebrewedDB, NOCS | 工业/日常物体 | 89 | 2 |
| 户外 (Outdoor) | nuScenes | 驾驶场景 | 276 | 6 |

每个域的重建得分先取域内平均，然后三个域均值再取平均，防止较大数据集主导总分。

---

# 5. 实验设置

## 5.1. 数据集

### 数据来源总览

RECONSPATIAL 构建于多个已有的公开研究数据集和内部机器人录制数据之上：

* **ScanNet** (Dai et al., 2017)：大规模室内3D场景数据集，包含丰富的物体级标注（3D边界框、类别、语义分割），是本文室内评估的主要数据源。
* **CA-1M** (Lazarow et al., 2025)：Cubify Anything 项目的大规模室内3D检测数据集。
* **nuScenes** (Caesar et al., 2020)：自动驾驶多传感器数据集，提供6个环视相机图像和物体3D标注。
* **YCB-Video** (Xiang et al., 2018)、**T-LESS** (Hodaň et al., 2017)、**HomebrewedDB** (Kaskman et al., 2019)、**NOCS** (Wang et al., 2019)：桌面物体数据集，用于物体级6D姿态估计。
* **EmbodiedScan** (Wang et al., 2024a)：在 ScanNet 之上提供的全模态3D感知标注套件，本文使用其有向边界框标注。

### 数据规模

以下是原文 Table 5 的结果：

<table>
<thead>
<tr>
<th>Task</th>
<th>Domain</th>
<th>Instances</th>
<th>Views</th>
<th>Chance (%)</th>
</tr>
</thead>
<tbody>
<tr><td colspan="5"><b>L1: Geometric Perception</b></td></tr>
<tr><td rowspan="3">Pixel correspondence</td><td>Indoor</td><td>56</td><td rowspan="3">2</td><td rowspan="3">16.8</td></tr>
<tr><td>Tabletop</td><td>118</td></tr>
<tr><td>Outdoor</td><td>42</td></tr>
<tr><td>Camera pose</td><td>Indoor, outdoor</td><td>361</td><td>2</td><td>15.6</td></tr>
<tr><td>Depth ordering</td><td>Indoor</td><td>55</td><td>2</td><td>12.5</td></tr>
<tr><td>Metric depth</td><td>Indoor</td><td>107</td><td>2</td><td>31.2</td></tr>
<tr><td colspan="5"><b>L2: Spatial Relations</b></td></tr>
<tr><td>Camera-anchored relation</td><td>Indoor</td><td>227</td><td>2</td><td>12.5</td></tr>
<tr><td>Object-anchored relation</td><td>Indoor</td><td>63</td><td>2</td><td>12.5</td></tr>
<tr><td>Distance ranking</td><td>Indoor</td><td>197</td><td>2</td><td>16.7</td></tr>
<tr><td>Object correspondence</td><td>Indoor</td><td>66</td><td>2–6</td><td>20.7</td></tr>
<tr><td>Nearest object</td><td>Indoor</td><td>96</td><td>3</td><td>25.0</td></tr>
<tr><td colspan="5"><b>L3: Scene Reconstruction</b></td></tr>
<tr><td rowspan="3">Oriented-box reconstruction</td><td>Indoor</td><td>475</td><td>2 / 8</td><td></td></tr>
<tr><td>Tabletop</td><td>89</td><td>2</td><td></td></tr>
<tr><td>Outdoor</td><td>276</td><td>6</td><td></td></tr>
<tr><td colspan="5"><b>L4: Navigation</b></td></tr>
<tr><td>Offline path prediction</td><td>Indoor</td><td>346</td><td>11–23</td><td></td></tr>
</tbody>
</table>

### 数据示例

下图（原文 Figure 2）展示了四个层级的任务示例，包含具体的视觉输入和参考答案格式：

![Figure 2: Examples across the four levels of RECONSPATIAL, with reconstruction scoring schematics and navigation annotations on the shown scene. Bold green options mark reference answers. Prompts are abbreviated; complete examples appear in Appendix A.5.](images/4.jpg)
*该图像是RECONSPATIAL基准测试的示意图，展示了四个层级的空间智能评估任务。L1和L2涵盖几何感知与空间关系等原子级问答；L3展示多视图输入到带结构及度量评分的3D重建输出；L4演示基于地图导航路径规划及碰撞检测。图中包含具体场景示例、参考答案选项及评估指标定义。*

### 任务构造的关键设计原则

所有任务的设计遵循一个核心原则：**所需信息必须分布在多个视图中，没有任何单一视图能提供完整答案。** 这确保了模型必须进行真正的跨视图推理。

例如，在"相机锚定关系"任务中：
* 物体A只在第一张图中可见
* 物体B只在第二张图中可见
* 模型需要将两个不同视角中的物体位置统一到第一相机的坐标系中，才能判断A相对于B的方向

## 5.2. 评估指标

### 指标总览

| 指标 | 层级 | 范围 | 含义 |
|------|------|------|------|
| Structure (S) | 重建 | [0, 1] | 相对布局一致性（对平移/旋转/缩放不变） |
| Metric (M) | 重建 | [0, 1] | 物理尺度与相机锚定位置精度 |
| Reconstruction Avg. | 重建 | [0, 1] | $(S + M) / 2$ |
| 各原子任务准确率 | L1/L2 | [0, 1] | 多选题准确率或回归任务在阈值内的准确率 |
| Navigation Success | L4 | [0, 1] | 同时满足到达和避障的episode比例 |
| Overall | 全部 | [0, 1] | 四个层级的等权平均 |

### Structure 综合指标

**概念定义：** Structure 量化模型对场景中物体间相对空间关系的理解能力，包括邻接拓扑、几何形状和方向排序。它不关心绝对坐标是否正确，只关心"物体之间的相互关系是否自洽"。

**数学公式：**

$$
S_{\text{str}} = \frac{1}{3}(S_{\text{adj}} + S_{\text{shape}} + S_{\text{ord}})
$$

**符号解释：**
* $S_{\text{adj}}$：邻接一致性（Jaccard相似度，经随机基线校正）
* $S_{\text{shape}}$：形状一致性（平面相似变换残差，经随机基线校正）
* $S_{\text{ord}}$：方向排序一致性（三轴Kendall $\tau_b$ 均值，经随机基线校正）

### Metric 综合指标

**概念定义：** Metric 量化模型预测的三维几何在物理尺度和相机锚定位置上的绝对精度。它要求模型不仅知道物体之间的相对关系，还要知道它们相对于相机的真实距离和尺寸。

**数学公式：**

$$
S_{\text{met}} = \frac{1}{3}(S_{\text{pos}} + S_{\text{viewIoU}} + S_{\text{scale}})
$$

**符号解释：**
* $S_{\text{pos}}$：位置精度（四阈值AP，允许缩放修正）
* $S_{\text{viewIoU}}$：视图重叠（水平和正面投影的平均IoU）
* $S_{\text{scale}}$：缩放惩罚（最优缩放因子的对数偏离度）

### Overall 综合指标

**概念定义：** 四个评估层级的等权平均，防止任何单一层级的数据量偏差影响总分。

**数学公式：**

$$
\text{Overall} = \frac{1}{4}(\text{GP Avg.} + \text{SR Avg.} + \text{Recon Avg.} + \text{Nav Avg.})
$$

其中 $\text{Recon Avg.} = \frac{1}{3}\sum_{d \in \{\text{indoor, tabletop, outdoor}\}} \frac{S_d + M_d}{2}$

## 5.3. 对比基线

论文评估了 **18个前沿LVLM**，涵盖当前主流大模型：

| 模型系列 | 具体模型 | 备注 |
|----------|----------|------|
| GPT系列 | GPT-6-Astra, GPT-5.6-Sol, GPT-5.5 | OpenAI 2025-2026 |
| Gemini系列 | Gemini-3.1-Pro, 3.5-Flash, 3.7-Flash, 3.8-Flash | Google |
| Claude系列 | Claude-Opus-4.7, 4.8, Opus-5, Fable-5 | Anthropic |
| Qwen系列 | Qwen3.7-Plus, Qwen3.8-Max | 阿里巴巴 |
| Kimi系列 | Kimi-K3 | Moonshot AI |
| 其他 | Doubao-Seed-2.1-Pro (字节跳动), MiniMax-M3, Grok-4.6 (xAI), GLM-5.3-Flash (智谱) |

所有模型使用相同的任务定义、解析器和评分协议，确保公平比较。

---

# 6. 实验结果与分析

## 6.1. 核心结果分析

### 排行榜全景

以下是原文 Table 2 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th colspan="5">Geometric Perception</th>
<th colspan="5">Spatial Relations</th>
<th colspan="3">Reconstruction</th>
<th rowspan="2">Navigation</th>
<th rowspan="2">Overall</th>
</tr>
<tr>
<th>PC</th><th>CP</th><th>DO</th><th>MD</th><th>Avg.</th>
<th>Rel</th><th>Allo</th><th>Dist</th><th>OC</th><th>Near</th><th>Avg.</th>
<th>S</th><th>M</th><th>Avg.</th>
</tr>
</thead>
<tbody>
<tr><td>GPT-6-Astra</td><td>87.9</td><td>70.8</td><td>89.1</td><td>53.6</td><td>75.3</td><td>53.3</td><td>50.8</td><td>61.4</td><td>72.7</td><td>74.0</td><td>62.4</td><td>81.4</td><td>58.7</td><td>70.0</td><td>30.3</td><td>59.5</td></tr>
<tr><td>Qwen3.8-Max</td><td>74.0</td><td>56.2</td><td>83.3</td><td>47.1</td><td>65.2</td><td>50.2</td><td>60.3</td><td>54.3</td><td>67.7</td><td>61.5</td><td>58.8</td><td>68.5</td><td>36.7</td><td>52.6</td><td>17.1</td><td>48.4</td></tr>
<tr><td>Kimi-K3</td><td>63.3</td><td>50.6</td><td>72.7</td><td>48.0</td><td>58.6</td><td>36.1</td><td>42.9</td><td>49.2</td><td>65.2</td><td>52.1</td><td>49.1</td><td>68.9</td><td>32.7</td><td>50.8</td><td>21.7</td><td>44.9</td></tr>
<tr><td>Gemini-3.8-Flash</td><td>64.2</td><td>54.1</td><td>70.9</td><td>49.5</td><td>59.7</td><td>41.9</td><td>23.8</td><td>65.0</td><td>66.7</td><td>65.6</td><td>52.6</td><td>66.4</td><td>37.6</td><td>52.0</td><td>12.1</td><td>44.1</td></tr>
<tr><td>GPT-5.6-Sol</td><td>56.7</td><td>50.9</td><td>72.7</td><td>41.8</td><td>55.5</td><td>42.5</td><td>34.9</td><td>34.0</td><td>53.0</td><td>46.9</td><td>42.3</td><td>71.3</td><td>41.5</td><td>56.4</td><td>21.7</td><td>44.0</td></tr>
<tr><td>Claude-Opus-5</td><td>58.1</td><td>51.9</td><td>74.6</td><td>29.6</td><td>53.6</td><td>48.0</td><td>47.6</td><td>54.3</td><td>47.0</td><td>59.4</td><td>51.3</td><td>68.1</td><td>38.9</td><td>53.5</td><td>17.3</td><td>44.0</td></tr>
<tr><td>Claude-Fable-5</td><td>55.4</td><td>46.4</td><td>69.1</td><td>38.8</td><td>52.4</td><td>39.2</td><td>44.4</td><td>45.7</td><td>42.4</td><td>65.6</td><td>47.5</td><td>68.7</td><td>39.4</td><td>54.1</td><td>16.2</td><td>42.5</td></tr>
<tr><td>Gemini-3.7-Flash</td><td>63.7</td><td>52.7</td><td>58.2</td><td>46.6</td><td>55.3</td><td>42.3</td><td>25.4</td><td>53.3</td><td>69.7</td><td>55.2</td><td>49.2</td><td>53.7</td><td>33.6</td><td>43.6</td><td>16.2</td><td>41.1</td></tr>
<tr><td>GLM-5.3-Flash</td><td>44.6</td><td>45.9</td><td>74.6</td><td>49.2</td><td>53.6</td><td>31.7</td><td>23.8</td><td>50.8</td><td>47.0</td><td>50.0</td><td>40.7</td><td>68.3</td><td>37.2</td><td>52.8</td><td>15.6</td><td>40.7</td></tr>
<tr><td>GPT-5.5</td><td>40.9</td><td>45.8</td><td>74.6</td><td>46.1</td><td>51.9</td><td>34.4</td><td>41.3</td><td>40.6</td><td>51.5</td><td>45.8</td><td>42.7</td><td>65.0</td><td>28.6</td><td>46.8</td><td>17.9</td><td>39.8</td></tr>
<tr><td>Doubao-Seed-2.1-Pro</td><td>47.9</td><td>46.0</td><td>63.6</td><td>45.3</td><td>50.7</td><td>33.0</td><td>7.9</td><td>44.2</td><td>74.2</td><td>56.2</td><td>43.1</td><td>63.8</td><td>30.2</td><td>47.0</td><td>17.1</td><td>39.5</td></tr>
<tr><td>Grok-4.6</td><td>32.1</td><td>45.9</td><td>80.0</td><td>43.6</td><td>50.4</td><td>33.9</td><td>41.3</td><td>42.1</td><td>59.1</td><td>50.0</td><td>45.3</td><td>63.3</td><td>29.4</td><td>46.4</td><td>15.6</td><td>39.4</td></tr>
<tr><td>Gemini-3.1-Pro</td><td>44.6</td><td>43.6</td><td>60.0</td><td>36.3</td><td>46.1</td><td>28.2</td><td>38.1</td><td>26.9</td><td>43.9</td><td>36.5</td><td>34.7</td><td>62.3</td><td>29.6</td><td>45.9</td><td>11.8</td><td>34.7</td></tr>
<tr><td>Gemini-3.5-Flash</td><td>48.4</td><td>46.9</td><td>43.6</td><td>36.9</td><td>44.0</td><td>33.9</td><td>31.8</td><td>37.1</td><td>63.6</td><td>49.0</td><td>43.1</td><td>49.1</td><td>32.9</td><td>41.0</td><td>10.1</td><td>34.6</td></tr>
<tr><td>Qwen3.7-Plus</td><td>37.7</td><td>41.3</td><td>65.5</td><td>33.4</td><td>44.5</td><td>30.4</td><td>46.0</td><td>32.5</td><td>53.0</td><td>33.3</td><td>39.1</td><td>52.7</td><td>19.6</td><td>36.1</td><td>13.3</td><td>33.3</td></tr>
<tr><td>Claude-Opus-4.8</td><td>29.8</td><td>38.0</td><td>56.4</td><td>31.3</td><td>38.9</td><td>26.1</td><td>25.4</td><td>37.6</td><td>28.8</td><td>35.4</td><td>30.7</td><td>55.5</td><td>24.3</td><td>39.9</td><td>9.8</td><td>29.8</td></tr>
<tr><td>Claude-Opus-4.7</td><td>29.3</td><td>36.6</td><td>40.0</td><td>34.1</td><td>35.0</td><td>29.2</td><td>23.8</td><td>31.0</td><td>40.9</td><td>26.0</td><td>30.2</td><td>53.9</td><td>21.1</td><td>37.5</td><td>10.1</td><td>28.2</td></tr>
<tr><td>MiniMax-M3</td><td>30.7</td><td>37.5</td><td>50.9</td><td>40.5</td><td>39.9</td><td>25.6</td><td>11.1</td><td>26.4</td><td>18.2</td><td>28.1</td><td>21.9</td><td>50.7</td><td>18.2</td><td>34.4</td><td>9.2</td><td>26.4</td></tr>
</tbody>
</table>

### 关键发现分析

#### 发现1：Structure-Metric 差距普遍存在

下图（原文 Figure 3）展示了18个模型在三个域上的 Structure 与 Metric 差距：

![Figure 3: Structure–Metric gaps by domain across eighteen models, ordered as in Table 2. Bars show Structure minus Metric in percentage points. All 54 gaps are positive, with tabletop scenes showing the largest gap for every model.](images/5.jpg)

**核心观察：**
* 所有54个模型-域组合（18个模型 × 3个域）的差距均为正值
* 桌面场景（tabletop）对每个模型都显示出最大的差距——这符合直觉，因为小物体的微小尺度误差在相对意义上被放大
* 室内场景的差距在各模型间比较均匀，而桌面和户外场景的差距变化更大
* GPT-6-Astra 在 Structure 上达到 81.4%，但 Metric 仅为 58.7%——这意味着即使是当前最强模型，其绝对三维几何估计仍有显著误差

#### 发现2：导航是普遍瓶颈

即使 GPT-6-Astra 在结构层面表现优秀，其导航成功率仅 30.3%（尺度归一化评估）。其他模型更低（最低仅 9.2%）。这提示空间智能在下游任务中仍有巨大提升空间。

#### 发现3：排名差异揭示能力异质性

Claude-Fable-5 在重建上排名第3（54.1），但 Overall 排名第7（42.5）。这说明某些模型可能特别擅长三维几何推理，但在其他空间维度上较弱。综合分数可能掩盖了能力分布的差异。

## 6.2. 诊断分析

### 原子能力与重建的关联

论文使用**偏相关**（partial correlation）控制总体模型能力后，分析各原子任务与重建组件的关系。

**方法：** 对于每个原子分数 $x$ 和重建组件 $y$，令 $z$ 为其他八个原子任务在18个模型上的均值，分别回归 $x$ 和 $y$ 到 $z$，然后计算残差的相关系数：

$$
r_{\text{partial}} = \text{corr}(x - \hat{x}(z), y - \hat{y}(z))
$$

<strong>关键结果（原文 Table 9）：</strong>

| 原子任务 | 重建轴 | 偏相关 | 解读 |
|----------|--------|--------|------|
| 相机位姿 (CP) | 视图IoU (vIoU) | +0.62 | 相机几何理解直接支撑投影一致性 |
| 深度排序 (DO) | 前后排序 (FB) | +0.63 | 深度序贯能力与布局的前后关系强相关 |
| 像素对应 (PC) | Metric | +0.46 | 跨视图匹配更关联于度量精度 |
| 像素对应 (PC) | 邻接 (Adj) | +0.01 | 跨视图匹配与邻居关系几乎无关 |
| 度量深度 (MD) | Metric | +0.04 | 单点深度预测对整体度量贡献有限 |

**核心洞察：** 关系一致性（如知道谁在谁旁边）不能保证度量精度（如知道绝对距离）。度量能力需要的是更底层的几何感知（如跨视图对应），而非高层的关系推理。

### 几何信息注入实验

下图（原文 Figure 4）展示了注入度量深度线索与关系线索对重建分数的影响：

![该图像是展示不同大视觉语言模型在结构（Structure）与度量（Metric）重建任务上性能变化的柱状图。图表对比了“度量深度线索”与“关系线索”对GPT-5、GPT-6、Qwen及Gemini等模型的影响，显示模型在结构感知上普遍提升，而在精确度量定位上表现参差不齐，部分模型在引入关系线索后性能反而下降。](images/6.jpg)
*该图像是展示不同大视觉语言模型在结构（Structure）与度量（Metric）重建任务上性能变化的柱状图。图表对比了“度量深度线索”与“关系线索”对GPT-5、GPT-6、Qwen及Gemini等模型的影响，显示模型在结构感知上普遍提升，而在精确度量定位上表现参差不齐，部分模型在引入关系线索后性能反而下降。*

**实验设计：** 在 ScanNet 双视图重建集（159个实例）上，向四个模型的 prompt 中追加：
* **度量深度线索：** 每个物体沿参考相机视角轴的距离（米）
* **关系线索：** 深度排序、成对方向、距离排名和相机运动（含平移距离）

**关键发现：**
* 两种线索都能提升 Structure（+7.3 到 +20.1 百分点）
* 但**只有度量深度线索能一致地提升 Metric**（+9.5 到 +18.1），关系线索对 Metric 的影响微小甚至为负
* 同时提供真实深度和相机位姿后，平均物体位置误差从 0.65m 降至 0.28m，但仍有显著残余误差——说明横向位置、尺寸和朝向仍需独立推断

  **解读：** 这证实了"知道关系不等于知道度量"。关系线索提供的是比较信息（A比B远），而度量线索提供的是绝对锚定（A在2.0m处）。对于需要精确物理坐标的重建任务，绝对度量信息是不可替代的。

### 布局验证与修订实验

**验证任务：** 给模型看两张渲染图（一张正确，一张有扰动），要求选择与照片匹配的那张。
* 提供照片后，四个模型的选择准确率达 95.0-97.5%（无照片时仅 54.1-72.5%）
* 说明模型**能识别**布局错误

  **修订任务：** 让 GPT-5.6-Sol 修正自己之前的重建预测。
* 纯文本修订：Metric 从 43.5 → 44.0（+0.5）
* 添加渲染反馈：Metric 从 43.5 → 43.7（+0.2）

  **解读：** 虽然模型能识别错误（验证准确率高），但无法有效修正错误（Metric 几乎不变）。验证只需在两个固定选项中选择，而修正需要对位置、尺寸和朝向进行协调一致的修改——这是截然不同的能力。

## 6.3. 地图注入与导航分析

以下是原文 Table 3 的结果（无尺度归一化的导航成功率）：

<table>
<thead>
<tr><th>Model</th><th>Images</th><th>Self-map</th><th>GT map</th><th>GT + target ID</th></tr>
</thead>
<tbody>
<tr><td>GPT-5.6-Sol</td><td>15.6</td><td>15.6</td><td>85.3</td><td>90.5</td></tr>
<tr><td>GPT-6-Astra</td><td>22.5</td><td>35.5</td><td>97.1</td><td>97.4</td></tr>
<tr><td>Qwen3.8-Max</td><td>9.5</td><td>11.0</td><td>66.2</td><td>78.6</td></tr>
<tr><td>Gemini-3.8-Flash</td><td>11.8</td><td>18.2</td><td>82.1</td><td>79.8</td></tr>
</tbody>
</table>

**关键发现：**
1. **自生成地图有帮助但有限：** 将模型自己预测的3D地图作为规划输入，GPT-6-Astra 从 22.5% 提升到 35.5%。但 GPT-5.6-Sol 完全没有提升（15.6% → 15.6%），说明其地图质量太差，无法帮助规划。
2. **真实地图带来巨大提升：** 使用真值地图后，成功率跃升至 66.2-97.1%，提升 55.2-69.7 百分点。这明确表明：<strong>导航瓶颈主要在感知（地图质量），而非规划（路径搜索）。</strong>
3. **目标识别进一步消除残余误差：** GT + target ID 使到达率接近100%，残余失败主要是碰撞——说明即使地图完美，规划可行路径仍需额外能力。

## 6.4. 定性分析

下图（原文 Figure 5）展示了三个域的重建对比示例：

![Figure 5: Reconstruction examples across three domains. Columns compare reference geometry and four models; each scene uses shared metric axes. All 8 indoor, 2 tabletop, and 6 outdoor input views are shown in order above the corresponding reconstructions. Upper and lower geometry views show 3D boxes and ground-plane footprints. Dashed footprints denote GT and triangles mark the reference origin. S/M denote Structure/Metric.](images/7.jpg)

**关键观察：**
* 室内案例：Qwen3.8-Max 保持了可识别的物体簇（Structure: 75.7），但 Metric 仅 5.3，平均位置误差 1.82m——整个场景被"推远"或"拉偏"了。
* 桌面案例：所有模型都恢复了合理的排列，但只有 GPT-6-Astra 的绝对位置接近正确。
* 户外案例：模型保持了障碍物的排列顺序，但绝对位置偏差达数米（Qwen3.8-Max 平均位置误差 9.02m）。

  这些案例生动展示了 Structure-Metric 差距的具象表现：<strong>模型能理解"什么在哪里旁边"，但不知道"什么在哪里（绝对位置）"。</strong>

## 6.5. 空间微调与迁移

以下是原文 Table 4 的结果：

### (a) 空间基准迁移

<table>
<thead>
<tr><th>Variant</th><th>SITE</th><th>BLINK</th><th>View Spatial</th><th>ERQA</th><th>Omni Spatial</th><th>3DSR</th><th>MMSI</th><th>Emb Spatial</th><th>SITE Video</th><th>Ref Spatial</th><th>Avg.</th></tr>
</thead>
<tbody>
<tr><td>Base</td><td>56.48</td><td>68.15</td><td>48.72</td><td>58.25</td><td>57.99</td><td>64.41</td><td>38.50</td><td>82.72</td><td>71.26</td><td>63.36</td><td>60.98</td></tr>
<tr><td>SFT 10k</td><td>63.12</td><td>73.82</td><td>52.92</td><td>59.75</td><td>62.95</td><td>67.09</td><td>39.82</td><td>83.74</td><td>72.12</td><td>65.46</td><td>64.08</td></tr>
<tr><td>SFT 20k</td><td>64.71</td><td>76.62</td><td>53.57</td><td>60.75</td><td>62.56</td><td>68.66</td><td>42.42</td><td>84.18</td><td>73.22</td><td>63.45</td><td>65.01</td></tr>
<tr><td>SFT 50k</td><td>65.54</td><td>75.42</td><td>54.20</td><td>62.75</td><td>62.30</td><td>68.53</td><td>42.50</td><td>84.56</td><td>72.84</td><td>62.64</td><td>65.13</td></tr>
</tbody>
</table>

### (b) 一般基准迁移

<table>
<thead>
<tr><th rowspan="2">Variant</th><th colspan="2">Multimodal knowledge</th><th colspan="2">Visual reasoning</th><th colspan="2">Charts and diagrams</th><th colspan="2">Scene / perceptual reliability</th><th rowspan="2">Avg.</th></tr>
<tr><th>MMMU</th><th>MMBench CN</th><th>Visual Puzzles</th><th>Baby Vision</th><th>CharXiv</th><th>AI2D</th><th>Real WorldQA</th><th>Hallusion Bench</th></tr>
</thead>
<tbody>
<tr><td>Base</td><td>80.89</td><td>89.94</td><td>53.42</td><td>24.23</td><td>74.70</td><td>92.26</td><td>82.75</td><td>78.55</td><td>72.09</td></tr>
<tr><td>SFT 10k</td><td>81.56</td><td>90.79</td><td>63.36</td><td>30.67</td><td>76.30</td><td>92.55</td><td>82.88</td><td>76.34</td><td>74.30</td></tr>
<tr><td>SFT 20k</td><td>82.00</td><td>90.94</td><td>62.24</td><td>27.06</td><td>78.10</td><td>92.78</td><td>83.01</td><td>78.13</td><td>74.28</td></tr>
<tr><td>SFT 50k</td><td>82.56</td><td>91.56</td><td>61.30</td><td>27.84</td><td>77.00</td><td>92.78</td><td>83.66</td><td>79.92</td><td>74.58</td></tr>
</tbody>
</table>

### (c) RECONSPATIAL 上的提升

<table>
<thead>
<tr><th rowspan="2">Configuration</th><th>GP Avg.</th><th>SR Avg.</th><th colspan="3">Reconstruction</th><th rowspan="2">Nav.</th><th rowspan="2">Overall</th></tr>
<tr><th></th><th></th><th>S</th><th>M</th><th>Avg.</th><th></th><th></th></tr>
</thead>
<tbody>
<tr><td>Base (reference)</td><td>38.44</td><td>20.03</td><td>42.52</td><td>19.48</td><td>31.00</td><td>8.10</td><td>24.39</td></tr>
<tr><td>Spatial SFT (10k)</td><td>49.29</td><td>35.91</td><td>50.11</td><td>26.48</td><td>38.29</td><td>11.80</td><td>33.82</td></tr>
<tr><td>Spatial SFT (20k)</td><td>50.43</td><td>40.87</td><td>52.70</td><td>26.33</td><td>39.52</td><td>8.40</td><td>34.80</td></tr>
<tr><td>Spatial SFT (50k)</td><td>54.22</td><td>43.37</td><td>54.74</td><td>26.60</td><td>40.67</td><td>10.40</td><td>37.17</td></tr>
</tbody>
</table>

**关键发现：**
* 空间微调仅使用空间数据（无一般域训练），却能在10个空间基准中的9个和所有8个一般基准上取得提升
* 大部分外部迁移增益在10k样本时已经出现，更多数据带来递减收益
* 在 RECONSPATIAL 上，Metric 从 19.48 提升到 26.60（+7.1），但 Structure 提升更大（42.52 → 54.74, +12.2）——微调对相对布局的改善比对绝对尺度的改善更显著
* 导航成功率在 8.1% 到 11.8% 之间波动，未随数据量单调提升——说明将感知改善转化为可靠规划仍是开放问题

## 6.6. 评分器鲁棒性验证

以下是原文 Table 6 的结果（评分器控制实验）：

<table>
<thead>
<tr><th>Control</th><th>Structure</th><th>Metric</th><th>Pos.</th><th>View IoU</th><th>Scale</th></tr>
</thead>
<tbody>
<tr><td>GT copy</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td><td>100.0</td></tr>
<tr><td>Shuffled boxes</td><td>8.7</td><td>23.2</td><td>12.8</td><td>8.2</td><td>48.6</td></tr>
<tr><td>Depth flattened</td><td>50.2</td><td>63.9</td><td>34.3</td><td>57.3</td><td>100.0</td></tr>
<tr><td>Random scale</td><td>100.0</td><td>76.9</td><td>100.0</td><td>100.0</td><td>30.6</td></tr>
<tr><td>Shuffled + scale</td><td>8.9</td><td>15.2</td><td>12.9</td><td>8.4</td><td>24.4</td></tr>
</tbody>
</table>

**解读：**
* **随机缩放**（将真值整体乘以一个随机因子）使 Structure 保持 100.0（因为它对缩放不变），但 Metric 降至 76.9——证明 Metric 确实度量了绝对尺度
* **深度压平**（将所有深度设为场景均值）同时降低 Structure 和 Metric——证明两个维度都依赖深度信息
* **完全破坏**（打乱+随机缩放）使 Structure（8.9）低于 Metric（15.2）——证明 Structure-Metric 差距不是 Metric 有更低"地板"造成的

  ---

# 7. 总结与思考

## 7.1. 结论总结

本文通过 RECONSPATIAL 基准建立了三个重要结论：

1. **联合重建是空间评估的有效范式**：它能在静态QA和具身交互之间提供一个受控的、可诊断的中间评估层，且通过 Structure/Metric 分解能精确定位失败模式。

2. **LVLM 存在系统性的度量盲区**：所有18个前沿模型在所有域上都表现出 Structure >> Metric 的差距。模型能理解"什么在哪里旁边"，但在"什么在哪里（绝对位置）"上严重不足。这一差距的根源在于度量深度估计能力不足，而非关系推理缺陷。

3. **感知是具身智能的瓶颈**：地图注入实验证明，提供完美几何后导航成功率从 9-22% 跃升至 66-97%，说明当前 LVLM 的导航失败主要源于3D感知误差，而非规划逻辑缺陷。

4. **空间监督具有广泛迁移性**：仅用空间数据进行微调，即可同时提升空间和非空间基准，且10k样本就能获得大部分迁移收益。

## 7.2. 局限性与未来工作

作者明确指出了三个局限：

1. **表示粒度有限：** 使用有向3D边界框无法捕捉精细表面网格、关节部件和连续自由空间占据。这意味着模型无法评估对复杂形状（如L形沙发）的理解。

2. **导航评估范围窄：** 限定为单房间离线开环规划，未涉及闭环恢复（遇到意外后调整路径）和多房间探索（需要记忆和空间推理的长距离导航）。

3. **微调验证范围有限：** 仅在单一模型家族（Qwen3.6-35B-A3B）上验证了空间微调的迁移效果，未在其他架构上确认。

## 7.3. 个人启发与批判

### 启发

* **"评估即任务"的设计哲学：** 本文的核心洞察——将重建本身作为评估——是一种优雅的元设计策略。它避免了为每种空间能力单独设计QA对的需要，同时提供了一个统一的、有物理意义的度量框架。

* **Structure/Metric 分解的启