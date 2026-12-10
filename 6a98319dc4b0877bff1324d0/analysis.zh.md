# 1. 论文基本信息

## 1.1. 标题

论文标题为 **BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing**，中文可理解为：**BoxCtrl：面向几何图像编辑的 3D 感知视觉提示方法**。

该标题包含三个关键词：

- **BoxCtrl**：论文提出的模型名称，强调其核心控制信号来自 `bounding box`（边界框）。
- **3D-Aware**：表示该方法显式感知三维空间中的物体姿态，包括位置、尺寸和朝向。
- **Visual Prompting for Geometric Image Editing**：表示论文使用视觉提示，而非仅使用文本提示，来完成物体的平移、缩放、旋转及其组合等几何编辑任务。

## 1.2. 作者与机构

论文作者包括：

- Feifei Wang，City University of Hong Kong, China
- Shiyuan Yang，City University of Hong Kong, China
- Xiaoyu Li，Tencent, China
- Jing Liao，City University of Hong Kong, China

  从作者机构可以看出，该工作具有明显的工业界与学术界联合研究特征：City University of Hong Kong 在计算机视觉、图形学和生成模型方向具有较强研究基础；Tencent 的参与也说明该工作可能面向实际图像生成与编辑系统落地。

## 1.3. 发表状态与来源

论文链接如下：

- 原文页面：images/1.jpg)
  *该图像是论文《BoxCtrl: 3D-Aware Visual Prompting for Geometric Image Editing》中的实验结果对比图。图中展示了利用3D边界框作为视觉提示进行几何图像编辑的效果，包括餐桌场景的平移和钢琴场景的旋转。上方和下方分别显示了原始图像、编辑后的图像以及带有彩色3D边界框（红色、绿色、蓝色面）的可视化结果，证明了模型在保持视觉保真度的同时实现了精确的几何控制。*

### 2.1.2 现有方法缺口

论文指出现有方法存在两类明显不足。

第一类是 **文本驱动编辑模型**。FLUX.1 Kontext、Qwen-Image-Edit 等模型虽然能理解指令，但自然语言本身存在歧义。例如，“把杯子稍微往左移一点”中的“稍微”没有明确坐标，模型难以稳定执行精确位移。对于旋转角度、缩放倍率等连续几何量，文本更难以提供高精度控制。

第二类是 **视觉提示方法**，又可分为 2D 引导和 3D 引导。

- **2D 引导方法**：使用二维点、框、blob 或裁剪结果作为条件。优点是用户友好，缺点是难以表达三维旋转，尤其在大角度旋转时容易出现结构扭曲或背景不一致。
- **3D 引导方法**：使用三维网格、三维重建或渲染结果作为条件。优点是可表达三维姿态，缺点是需要重建三维物体，流程复杂，且对非专业用户不友好。

  此外，许多方法还面临训练数据问题：真实图像中通常没有成对的源图像和目标图像，也没有精确的三维变换标注，因此很难进行监督训练。

### 2.1.3 本文切入点

BoxCtrl 的切入点是：**使用一种既能表达三维几何、又能在二维图像中直观呈现的视觉提示。**

这种提示不是文本，也不是完整 3D 网格，而是 **RGB 3D bounding boxes**。它通过投影到二维图像上，作为扩散模型的条件输入。三个正交面使用不同颜色，使模型可以通过颜色对应推断物体朝向变化；框的大小和位置则提供平移与缩放信息。

其关键思想是：

> 用 3D 几何提示控制空间变换，用扩散模型保留物体外观和场景真实感。

---

## 2.2. 核心贡献与主要发现

### 2.2.1 方法贡献

论文提出的方法贡献包括：

1. **RGB 3D bounding box 视觉提示**
   - 将位置、尺寸和朝向统一编码到二维投影的彩色边界框中。
   - 比灰色 3D bounding box 更适合表达方向。
   - 比文本提示更精确。
   - 比 2D 网格或裁剪提示更能支持三维变换。

2. **几何控制与外观控制解耦**
   - 边界框只负责几何意图，不负责物体外观。
   - 模型学习的是“颜色面之间的对应关系”，而不是复制提示图像。
   - 这有助于保持物体身份、光照和场景一致性。

3. **统一框架支持多种几何编辑**
   - 同一模型可处理 translation、scaling、rotation 和 composite editing。
   - 不需要为每种编辑任务设计独立控制器。

### 2.2.2 数据与训练贡献

论文在训练策略上也提出了重要贡献：

1. **大规模合成 SFT 数据集**
   - 使用 Kubric 和 Google Scanned Objects 构建包含精确 3D 变换参数的配对数据。
   - 数据规模约为 23,976 个样本，覆盖 235 个物体。
   - 固定相机与背景，只改变前景物体，避免视频中相机运动与物体运动耦合的问题。

2. **SFT + RL 两阶段训练**
   - SFT 使用合成配对数据建立基础能力。
   - RL 使用真实世界非配对数据提升 sim-to-real 泛化。

3. **联合几何奖励函数**
   - 使用 Grounding DINO 评估位置和大小。
   - 使用 OrientAnything V2 评估旋转角度。
   - 使用 CLIP-I 保持视觉保真度。
   - 通过加权奖励平衡几何精度与图像质量。

### 2.2.3 实验结论

论文的主要实验结论包括：

- RGB 3D bounding box 视觉提示显著优于纯文本提示和灰色边界框。
- 同时使用源框和目标框比只使用目标框更准确，因为它提供 in-context 的几何变化示例。
- SFT 在合成数据上已经很强，但在真实图像上泛化不足。
- RL 在真实数据上显著提升几何精度，例如 translation/scaling IoU 从 0.618 提升到 0.682，rotation accuracy 从 0.752 提升到 0.841。
- 奖励函数中每个分量都不可缺：去掉 rotation reward 会显著降低旋转精度；去掉 translation/scaling reward 会破坏位置大小控制；去掉 image similarity reward 会降低视觉保真度。

  ---

# 3. 预备知识与相关工作

## 3.1. 基础概念

### 3.1.1 扩散模型、DiT 与 `flow matching`

BoxCtrl 基于 FLUX.1-Kontext-dev，其主干网络可理解为 **Diffusion Transformer，DiT**。

扩散模型是一类生成模型，其基本思想是从噪声出发，逐步去除噪声，最终生成清晰图像。传统扩散模型通常学习一个反向去噪过程；而 `flow matching` 更强调学习一个连续的速度场，把噪声分布平滑地映射到图像分布。

理解 DiT 时，一个关键组件是 `self-attention`。虽然论文没有重新写出注意力公式，但 DiT 的核心机制依赖注意力来融合文本、图像、边界框等条件信息。常见公式如下：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

符号解释：

- $Q$：Query，词元或图像 patch 发出的查询。
- $K$：Key，其他词元或 patch 提供的匹配信息。
- $V$：Value，被聚合的实际内容表示。
- $d_k$：Key 的特征维度，用于缩放，避免点积过大。
- $\mathrm{softmax}$：将注意力分数归一化为权重。

  在图像编辑任务中，模型通常同时接收源图像、条件图像、文本和边界框。DiT 通过注意力机制在这些条件之间建立对应关系。BoxCtrl 的 RGB 3D bounding box 正是利用这种对应关系：模型看到源框和目标框中相同颜色的面，就能推断出几何变换。

### 3.1.2 图像编辑中的条件控制：文本、2D、3D

图像编辑模型通常需要一种条件信号来告诉模型“要编辑成什么”。

常见条件包括：

- **文本条件**：例如“把椅子向左移动”。优点是自然语言友好，缺点是空间精度低。
- **2D 条件**：例如二维边界框、点、mask、裁剪图。优点是直观，缺点是无法完整表达三维朝向。
- **3D 条件**：例如 3D mesh、3D pose、3D bounding box。优点是几何信息完整，缺点是需要三维资产、重建或专业工具。

  BoxCtrl 使用的是 3D bounding box，但将其投影为二维图像视觉提示。这样既保留 3D 几何信息，又不要求用户操作复杂 3D 软件。

### 3.1.3 3D bounding box 投影与 RGB 面

3D bounding box 是包围物体的三维长方体，通常由中心位置、尺寸和旋转姿态定义。将它投影到相机图像平面后，可以得到二维图像上的框和可见面。

传统 3D bounding box 通常用线条或单一颜色表示，这可以表达位置和尺寸，但难以表达朝向。因为同一个灰色长方体旋转后，投影轮廓可能看起来相似，模型无法明确知道哪个面转到了哪里。

BoxCtrl 的关键改进是：

> 给 3D bounding box 的三个正交面涂上不同的 RGB 颜色。

例如：

- 一个面涂红色。
- 一个面涂绿色。
- 一个面涂蓝色。

  当物体旋转时，不同颜色面的相对位置和大小会发生变化。模型可以通过源框和目标框之间颜色面的对应关系，推断旋转方向和角度。

下图（原文 Figure 2）对比了 2D warping、3D mesh、2D box、gray 3D box 和本文提出的 RGB 3D box。可以看到，RGB 3D box 能更准确地表达旋转编辑意图。

![Fig. 2. Comparison of visual prompting for geometric editing. We contrast 2D warping-based prompting and 3D mesh prompting with abstract visual prompting, including 2D bounding boxes, 3D gray bounding boxes, and our RGB 3D bounding boxes. The proposed RGB 3D bounding boxes produce notably more accurate geometric edits. Source Image and the 3D Mesh column (both prompting and result) are from Image Sculpting \[Yenphraphai et al. 2024\].](images/5.jpg)
*该图像是图2，展示了用于几何编辑的视觉提示对比。图表分为两行：上行为视觉提示（Source Image, 2D Warp, 3D Mesh, 2D Bbox, Gray 3D Bbox, RGB 3D Bbox），下行为对应的旋转72度编辑结果。对比了基于2D形变、3D网格以及不同边界框（2D、灰色3D、RGB 3D）的提示方法，表明提出的RGB 3D边界框能产生最准确的几何编辑效果。*

### 3.1.4 强化学习、reward、rollout、policy

论文后半部分使用强化学习，因此需要理解以下术语：

- **policy，策略**：在本论文中，策略就是当前的扩散生成模型。它根据条件生成编辑图像。
- **rollout，推演 / 生成轨迹**：策略模型在给定条件下采样生成一张或多张编辑图像的过程。不能误译为“部署”。
- **reward，奖励**：对生成结果好坏的分数。例如物体位置是否接近目标框、旋转角度是否正确、图像是否保持源物体外观。
- **online RL，在线强化学习**：模型在训练过程中不断生成新样本，由奖励模型打分，再更新策略。

  在扩散模型中，RL 的目标不是让模型只生成高分样本，而是让模型在生成轨迹中更倾向于高奖励路径，同时避免低奖励路径。

---

## 3.2. 前人工作

### 3.2.1 语义提示

语义提示方法通常把变换参数编码成抽象 token，再送入模型。例如 Object3DIT 将变换参数与参考图像特征结合；Neural Assets 将目标 3D pose token 与外观特征拼接。

这类方法的优点是紧凑，缺点是从抽象语义参数到具体视觉结果之间存在 gap。模型需要额外学习参数含义，且用户难以直观验证编辑意图。

### 3.2.2 2D 视觉提示

2D 视觉提示包括 control points、bounding boxes、blobs、crop-and-paste 等。代表工作有 Diffusion Handles、Magic Fixup、FreeFine、GeoDiffuser 等。

它们通常通过二维变形或局部粘贴给出编辑参考。问题在于：

- 二维 warping 无法准确表达真实三维旋转。
- 大角度旋转时物体结构容易扭曲。
- 前景和背景分别处理时容易出现模糊或光照不一致。

### 3.2.3 3D 视觉提示

3D 视觉提示包括 Image Sculpting、BlenderFusion、3D-Fixup 等。它们通常先重建 3D 资产，在 3D 空间编辑，再渲染回 2D 作为条件。

优点是几何表达能力强，缺点是：

- 需要 3D 重建或专业软件。
- 重建误差会传播到生成结果。
- 用户门槛高。

  BoxCtrl 的目标是在不要求显式 3D mesh 的情况下，实现端到端 3D-aware editing。

### 3.2.4 3D-aware image generation

3D-aware image generation 包括 LooseControl、Build-A-Scene、Compass Control 等。LooseControl 支持深度条件，但其 depth-only bounding box 对朝向控制不够精确；Build-A-Scene 支持布局控制，但 warped latent guidance 可能引入伪影。

BoxCtrl 与这些工作的关系是：同样面向 3D-aware generation，但更专注于物体几何编辑，而不是通用场景生成。

---

## 3.3. 技术演进

该领域大致经历了以下演进：

1. **文本驱动图像编辑**
   - 用户写一句 prompt，模型进行语义编辑。
   - 适合风格、属性、内容替换，不适合精确几何控制。

2. **2D 视觉引导编辑**
   - 使用点、框、mask 或裁剪图控制对象位置和范围。
   - 适合移动、局部替换，但难以处理三维旋转。

3. **3D 资产或 mesh 引导编辑**
   - 使用三维模型或重建结果作为几何控制。
   - 能力更强，但流程和工具更复杂。

4. **3D-aware visual prompting**
   - 把 3D 几何信息转换成二维可视提示。
   - 既保留几何精度，又降低交互门槛。

     BoxCtrl 属于第 4 类，是当前视觉控制从 2D 向 3D-aware 过渡的代表性工作。

---

## 3.4. 差异化分析

| 方法类型 | 控制信号 | 主要优点 | 主要问题 | BoxCtrl 改进 |
|---|---|---|---|---|
| 文本编辑 | Prompt | 易用 | 空间歧义 | 用 RGB 3D box 替代或补充文本 |
| 2D 视觉提示 | 2D box / point / crop | 直观 | 3D 旋转差 | 用 3D box 投影表达姿态 |
| 3D mesh 提示 | Mesh / rendered image | 几何完整 | 需要重建 | 不需要显式 mesh |
| 灰色 3D box | 3D box | 表达位置尺寸 | 朝向模糊 | RGB face 编码朝向 |
| BoxCtrl | RGB source/target boxes | 统一、精确、低门槛 | 依赖检测器与合成数据 | 提出新提示与 SFT-RL 训练 |

核心区别在于：**BoxCtrl 不要求用户拥有三维资产，也不要求模型显式预测三维网格，而是通过彩色 3D 框的二维投影，让扩散模型在 latent space 中学习几何对应关系。**

---

# 4. 方法论

## 4.1. 方法原理

BoxCtrl 的基本原理是：

> 将 3D 几何编辑问题转化为扩散模型的条件生成问题，条件由源图像、源 RGB 3D bounding box、目标 RGB 3D bounding box 和文本指令共同构成。

模型需要完成两个解耦：

1. **几何解耦**  
   边界框负责位置、尺寸、朝向；物体纹理、颜色、光照由模型生成。

2. **外观保持**  
   模型不能简单复制目标框图像，而应把源物体按照目标几何变换重新渲染到场景中。

这种设计背后的直觉是：源框和目标框之间构成一个“几何示例”。模型通过比较源框与目标框中红、绿、蓝等颜色面的变化，推断出物体应当如何移动、缩放或旋转。

---

## 4.2. 核心方法详解

### 4.2.1 任务形式化与总流程

论文将任务定义为：给定源图像 $I_s$、源 RGB 3D bounding box $B_s$、目标 RGB 3D bounding box $B_t$ 和文本指令 $T$，生成编辑图像 $I_t$。

原文给出的生成公式为：

$$
I _ {t} = f _ {\theta} (z _ {0} \mid I _ {s}, B _ {s}, B _ {t}, T),\tag{1}
$$

符号解释：

- $I_t$：最终生成的编辑图像。
- $I_s$：输入源图像。
- $B_s$：源 3D bounding box 投影后的视觉提示图像。
- $B_t$：目标 3D bounding box 投影后的视觉提示图像。
- $T$：文本编辑指令。
- $z_0 \sim \mathcal{N}(0, I)$：从标准高斯噪声分布中采样的噪声 latent。
- $f_\theta$：参数为 $\theta$ 的 diffusion transformer 生成模型。
- $\mid$：表示条件生成，即 $z_0$ 的生成过程受 $I_s, B_s, B_t, T$ 条件约束。

  这个公式表达的是：模型不是简单图像变换器，而是条件生成模型。它从噪声 latent 出发，在源图像、两个边界框和文本指令的条件下，生成新的目标图像。

整个流程可概括为：

1. 输入源图像 $I_s$。
2. 检测或指定源物体的 RGB 3D bounding box $B_s$。
3. 根据编辑指令构造目标 RGB 3D bounding box $B_t$。
4. 将 $I_s$、$B_s$、$B_t$ 和 $T$ 编码成条件 token。
5. 使用 DiT 扩散模型生成 $I_t$。

   下图（原文 Figure 3）展示了 BoxCtrl 的整体 pipeline，包括 visual prompting、tokenization、Box Injection LoRA、channel-biased PE、SFT 与 RL 训练。

   ![Fig. 3. Pipeline Overview. Our method processes instructions, source images, and box pairs into conditional tokens for geometric image editing. The model is trained via SFT followed by RL, utilizing a DiT-based policy optimized using GroundingDINO, OrientAnythingV2, and CLIP as geometry reward models. Key components include: (1) Visual Prompting: 2D-projected 3D boxes with RGB faces; (2) Tokenization: Concatenated sequence of text tokens \[B, L, D\] and visual tokens \[B, 4N, D\]; (3) Box Injection LoRA: Parallel LoRA integrated into QKV, output, and FFN layers; (4) Channel-biased PE: Modality-specific offsets to differentiate noise latent, image condition, source box and target box tokens.](images/6.jpg)
   *该图像是BoxCtrl训练范式的流程图（Fig. 3）。展示了通过SFT和RL两阶段训练，利用DiT Blocks和Box Injection LoRA处理文本、噪声及条件分支（源图像与目标框）的流水线，并包含几何奖励模型优化策略。*

### 4.2.2 RGB 3D bounding boxes 视觉提示

BoxCtrl 的视觉提示不是普通二维框，而是投影后的 3D 彩色框。

每个 3D bounding box 包含：

- **中心坐标**：控制物体位置。
- **长宽高**：控制物体尺寸。
- **三维旋转姿态**：控制物体朝向。

  为了表达朝向，论文将三个正交面涂成不同颜色。这样，模型在源框和目标框中可以看到同一颜色面的变化。例如，红色面原本朝向左侧，在目标框中朝向右侧，模型可以推断发生了某种旋转。

这种设计相比灰色 3D box 的优势是：

- 灰色 box 可能只改变轮廓，无法明确表达哪个面对应哪个方向。
- RGB box 把朝向变成颜色对应关系，更便于扩散模型学习。

  相比详细视觉提示，例如 2D warp 图像或 3D mesh 渲染图像，RGB 3D box 的优势是：

- 不包含物体外观，因此不会把低质量 warp 或错误 mesh 的外观误差传入模型。
- 更紧凑、更抽象，适合充当几何控制。
- 用户无需掌握三维建模软件。

### 4.2.3 模型条件注入与 LoRA 架构

论文以 FLUX.1-Kontext-dev 作为 base model。这是一个 DiT-based 图像生成/编辑模型，具有较强图像质量能力，但本身缺乏精确 3D 几何控制。

BoxCtrl 的架构关键点包括：

#### 1. Tokenization

模型把不同模态转换成 token 序列：

- 文本 token：形状为 `[B, L, D]`
- 视觉 token：形状为 `[B, 4N, D]`

  符号解释：

- $B$：batch size，批量大小。
- $L$：文本 token 长度。
- $N$：单张图像或单个条件图被编码后的视觉 token 数量。
- `4N`：表示同时包含多张视觉条件，例如噪声 latent、源图像、源框、目标框等。
- $D$：隐藏特征维度。

#### 2. Box Injection LoRA

论文使用 LoRA 进行参数高效微调。LoRA 的核心思想是冻结原模型主干权重，只在某些层中注入低秩可训练矩阵。

BoxCtrl 将 LoRA 注入 DiT blocks 的 attention projection layers 和 linear layers。Fig. 3 中称为 Box Injection LoRA，说明它专门用于让边界框条件更好地影响主干网络。

#### 3. Channel-biased PE

论文提到 `Channel-biased PE`，即通道偏置位置编码。其作用是区分不同模态或不同条件的 token，例如：

- noise latent
- source image
- source box
- target box

  如果没有这种区分，模型可能难以知道哪些视觉 token 来自源图像，哪些来自源框，哪些来自目标框。channel-biased PE 为不同条件类型提供可识别的偏移。

### 4.2.4 SFT 阶段

SFT 阶段使用监督学习，目标是让模型学会基本的几何编辑能力。

具体做法：

1. 构造大量合成配对数据。
2. 每个样本包含：
   - 源图像 $I_s$
   - 源 RGB 3D box $B_s$
   - 目标图像 $I_t$
   - 目标 RGB 3D box $B_t$
   - 文本指令 $T$
3. 使用 flow matching loss 训练 DiT。
4. 使用 LoRA rank 128、学习率 $1 \times 10^{-4}$，训练 26K steps。

   SFT 的意义是：让模型初步学会“看到源框和目标框，就能把源物体变换到目标几何状态”。

但 SFT 的问题是：训练数据是合成的，真实图像在纹理、光照、噪声、遮挡和背景复杂度上存在 domain gap。因此，仅 SFT 在真实图像上会退化。

### 4.2.5 RL 阶段：DiffusionNFT 目标

为缩小 sim-to-real gap，论文引入在线 RL。RL 使用 DiffusionNFT。

DiffusionNFT 的基本思想是：扩散生成过程可以看作从噪声到图像的一条轨迹。RL 的目标是让模型更倾向于生成高奖励轨迹，同时远离低奖励轨迹。

训练流程是：

1. 当前策略模型 $\theta$ 根据条件 $c$ 生成多个 rollout 样本 $\{x_0^k\}_{k=1}^K$。
2. 每个样本得到归一化奖励 $r \in [0,1]$。
3. 对生成的 $x_0$ 添加前向噪声，得到中间状态 $x_t$。
4. 在 $x_t$ 上优化加权 flow matching loss。

   原文给出的 RL 目标为：

$$
\mathbb {E} _ {\boldsymbol {c}, \pi^ {\text { old }} (\boldsymbol {x} _ {0} | \boldsymbol {c}), t} \left[ r \| \boldsymbol {v} _ {\theta} ^ {+} (\boldsymbol {x} _ {t}, \boldsymbol {c}, t) - \boldsymbol {v} \| _ {2} ^ {2} + (1 - r) \| \boldsymbol {v} _ {\theta} ^ {-} (\boldsymbol {x} _ {t}, \boldsymbol {c}, t) - \boldsymbol {v} \| _ {2} ^ {2} \right],\tag{2}
$$

其中：

- $\mathbb{E}$：期望，表示在条件、旧策略和噪声时间步上平均。
- $\boldsymbol{c}$：条件变量，包含源图像、源框、目标框和文本指令等。
- $\pi^{\text{old}}(\boldsymbol{x}_0 | \boldsymbol{c})$：旧策略在条件 $\boldsymbol{c}$ 下生成样本 $\boldsymbol{x}_0$ 的分布。
- $t$：扩散时间步。
- $r$：样本的归一化奖励，范围为 `[0,1]`。
- $\boldsymbol{v}$：目标速度，指向生成的样本 $\boldsymbol{x}_0$。
- $\boldsymbol{v}_{\theta}^{+}$：隐式正策略。
- $\boldsymbol{v}_{\theta}^{-}$：隐式负策略。

  正负策略的定义为：

$$
\begin{array}{r l} & {\pmb {v} _ {\theta} ^ {+} (\pmb {x} _ {t}, \pmb {c}, t) := (1 - \beta) \pmb {v} ^ {\mathrm{old}} (\pmb {x} _ {t}, \pmb {c}, t) + \beta \pmb {v} _ {\theta} (\pmb {x} _ {t}, \pmb {c}, t),} \\ & {\pmb {v} _ {\theta} ^ {-} (\pmb {x} _ {t}, \pmb {c}, t) := (1 + \beta) \pmb {v} ^ {\mathrm{old}} (\pmb {x} _ {t}, \pmb {c}, t) - \beta \pmb {v} _ {\theta} (\pmb {x} _ {t}, \pmb {c}, t),} \end{array}
$$

符号解释：

- $\pmb{v}^{\mathrm{old}}$：旧策略预测的速度场。
- $\pmb{v}_{\theta}$：当前策略预测的速度场。
- $\beta$：强化强度，控制新策略偏离旧策略的幅度。
- $\pmb{v}_{\theta}^{+}$：正策略，用于高奖励样本。当前策略与旧策略进行混合，使模型更靠近高奖励生成方向。
- $\pmb{v}_{\theta}^{-}$：负策略，用于低奖励样本。当前策略与旧策略相减，使模型远离低奖励生成方向。

  直观理解：

- 如果 $r$ 接近 1，目标函数主要优化 $\| \boldsymbol{v}_{\theta}^{+} - \boldsymbol{v} \|^2$，让模型靠近高奖励样本。
- 如果 $r$ 接近 0，目标函数主要优化 $\| \boldsymbol{v}_{\theta}^{-} - \boldsymbol{v} \|^2$，让模型远离低奖励样本。
- 如果 $r$ 在中间，模型同时受到正负轨迹影响，从而平衡控制与生成质量。

### 4.2.6 奖励函数设计

奖励函数是 RL 成功的关键。论文设计了三个部分：

1. 位置和大小奖励。
2. 旋转奖励。
3. 图像保真度奖励。

#### 4.2.6.1 Translation 和 Scaling Reward

对于 translation 和 scaling，论文使用目标检测器得到编辑图像中物体的二维 bounding box $B_{pred}$，再与目标 bounding box $B_{tgt}$ 计算 IoU。

原文公式为：

$$
r _ {\text { trans\_scale }} = \operatorname{IoU} (B _ {\text { pred }}, B _ {\text { tgt }}) = \frac {\operatorname{Area} (B _ {\text { pred }} \cap B _ {\text { tgt }})}{\operatorname{Area} (B _ {\text { pred }} \cup B _ {\text { tgt }})}.\tag{3}
$$

符号解释：

- $r_{\text{trans\_scale}}$：平移与缩放奖励。
- $B_{\text{pred}}$：Grounding DINO 在生成图像中检测到的物体 bounding box。
- $B_{\text{tgt}}$：目标 bounding box。
- $\operatorname{Area}(B_{\text{pred}} \cap B_{\text{tgt}})$：两个框交集面积。
- $\operatorname{Area}(B_{\text{pred}} \cup B_{\text{tgt}})$：两个框并集面积。
- $\operatorname{IoU}$：Intersection over Union，交并比。

  IoU 同时包含位置和大小信息：

- 中心偏移大，IoU 下降。
- 尺寸不匹配，IoU 下降。
- 完全匹配时 IoU 接近 1。

#### 4.2.6.2 Rotation Reward

对于旋转，论文使用 OrientAnything V2 估计物体朝向角。目标角度为 $\theta_{tgt}$，预测角度为 $\theta_{pred}$。

原文公式为：

$$
r _ {\mathrm{rot}} = 0. 5 + 0. 5 \cos (\theta_ {\mathrm{pred}} - \theta_ {\mathrm{tgt}}).\tag{4}
$$

符号解释：

- $r_{\mathrm{rot}}$：旋转奖励。
- $\theta_{\mathrm{pred}}$：模型生成图像中物体朝向的角度估计。
- $\theta_{\mathrm{tgt}}$：目标编辑指令指定的角度。
- $\cos(\theta_{\mathrm{pred}} - \theta_{\mathrm{tgt}})$：角度差的余弦。

  这个奖励的优点是：

- 当角度完全一致时，$\cos(0)=1$，$r_{\mathrm{rot}}=1$。
- 当角度相差 $180^\circ$ 时，$\cos(\pi)=-1$，$r_{\mathrm{rot}}=0$。
- 使用余弦可以平滑地评价角度误差，而不是硬阈值。

  不过，它对对称物体可能不够敏感。例如杯子旋转一定角度后外观相似，角度估计器和真实人类感知可能有差异。

#### 4.2.6.3 Image Similarity Reward

为了保持视觉保真度，论文使用 CLIP image similarity 作为 $r_{sim}$。

它衡量生成图像与源图像在高层语义和视觉特征上的相似度。具体而言，CLIP image encoder 会分别提取两张图像的特征向量，然后计算余弦相似度。

#### 4.2.6.4 Joint Reward

最终联合奖励为：

$$
\begin{array}{r l} r (I _ {\text {pred}}, I _ {\text {src}}, T) & = \lambda_ {\text {sim}} r _ {\text {sim}} (I _ {\text {pred}}, I _ {\text {src}}) \\ & + \lambda_ {\text {ts}} r _ {\text {trans\_scale}} (I _ {\text {pred}}) \\ & + \lambda_ {\text {rot}} r _ {\text {rot}} (I _ {\text {pred}}), \end{array}\tag{5}
$$

符号解释：

- $I_{\text{pred}}$：模型生成的编辑图像。
- $I_{\text{src}}$：源图像。
- $T$：文本指令。
- $r_{\text{sim}}$：图像相似度奖励。
- $r_{\text{trans\_scale}}$：translation/scaling 奖励。
- $r_{\text{rot}}$：rotation 奖励。
- $\lambda_{\text{sim}}$：图像相似度奖励权重。
- $\lambda_{\text{ts}}$：translation/scaling 奖励权重。
- $\lambda_{\text{rot}}$：rotation 奖励权重。

  论文还使用 zero-reward fallback：

- Grounding DINO 检测置信度低于 0.25 的样本视为无效，奖励为 0。
- OrientAnything V2 置信度低于 0.5 的样本视为无效，奖励为 0。

  其作用是避免低置信度检测带来噪声奖励，提高 RL 稳定性。

### 4.2.7 数据集构建

论文的数据集分为 SFT 数据集和 RL 数据集。

#### SFT 数据集

SFT 数据来自 Kubric，Kubric 基于 Blender 构建，并使用 Google Scanned Objects，即 GSO 中的 3D 扫描物体。

规模：

- 约 23,976 个样本。
- 覆盖约 235 个视觉干净、类别多样的物体。

  构建流程：

1. 固定相机视角。
2. 随机选择 HDRI 背景。
3. 将物体放入场景。
4. 对前景物体随机施加：
   - translation：范围 $[-0.5, 0.5]$
   - scaling：范围 `[0.3, 3.0]`
   - y-axis rotation：范围 $[-180, 180]$
5. 调整物体以避免不自然的物体-地面穿透。
6. 渲染得到源图像、目标图像、源框图像、目标框图像和精确变换参数。
7. 对每个物体按 $30^\circ$ 均匀采样旋转。
8. 使用 Gemini-2.5-Flash 生成文本指令。

   这个数据集的关键是：**相机和背景固定，只有前景物体发生几何变化**。这使它适合训练纯粹的物体几何编辑模型。

#### RL 数据集

RL 数据来自真实图像：

- PIE-Bench
- Subjects200k

  规模：

- 1,164 个非配对编辑样本。

  类别分布：

- humans：20%
- animals：40%
- scenes：40%

  构建流程：

1. 使用 DetAny3D 估计真实图像中物体的初始 3D bounding box。
2. 根据编辑指令施加 translation、scaling、rotation 或组合变换。
3. 得到目标 3D bounding box。
4. 将源图像、源框、目标框和文本指令送入模型。
5. 不需要真实目标图像。

   这使得 RL 可以利用未配对的真实图像数据，专门解决 SFT 合成数据与真实图像之间的 domain gap。

### 4.2.8 推理流程

推理时：

1. 输入源图像。
2. 使用 DetAny3D 检测源物体的 3D bounding box。
3. 根据用户指定或随机选择的 translation、scaling、rotation 参数生成目标 3D bounding box。
4. 将源框和目标框投影为 RGB 3D box 视觉提示。
5. FLUX.1-Kontext-dev + LoRA 生成编辑图像。

   ---

# 5. 实验设置

## 5.1. 实现细节

论文使用 FLUX.1-Kontext-dev 作为初始化模型，在 $512 \times 512$ 图像上训练。

SFT 阶段：

- LoRA rank：128
- 学习率：$1 \times 10^{-4}$
- 训练步数：26K steps
- 损失：flow matching loss

  RL 阶段：

- 训练 epoch：60
- LoRA rank：32
- 学习率：$3 \times 10^{-4}$
- 方法：DiffusionNFT online RL
- 奖励模型：Grounding DINO、OrientAnything V2、CLIP

  推理阶段：

- 源框检测：DetAny3D
- 目标框：由编辑参数合成
- 编辑任务：translation、scaling、rotation、composite editing

  评测数据：

- 合成测试集：100 个未见样本。
- 真实测试集：每个编辑任务约 100 个样本，来自公开数据集。

  ---

## 5.2. 数据集

论文构建了用于 SFT 的几何编辑数据集，并比较了其他数据集是否包含准确 3D 变换参数、3D bounding box 和编辑指令。

以下是原文 [Table 1] 的结果：

| Dataset | Accurate P | 3D Bboxes | Edit instruction |
|---|---:|---:|---:|
| Obj3DIT [Michel et al. 2023] | √ | ✗ | √ |
| Magic Fixup [Alzayer et al. 2025] | ✗ | ✗ | ✗ |
| 3D Fixup [Cheng et al. 2025] | ✗ | ✗ | ✗ |
| Nerual Assets [Wu et al. 2024] | √ | √ | ✗ |
| Blenderfusion [Chen et al. 2025] | √ | √ | ✗ |
| Ours | √ | √ | √ |

从 Table 1 可以看出，本文数据集在三个维度上更全面：

- `Accurate P`：包含精确 3D 变换参数。
- `3D Bboxes`：包含 3D bounding box。
- `Edit instruction`：包含编辑指令。

  这为监督几何编辑提供了更完整的数据基础。

---

## 5.3. 评估指标

论文使用了多类指标，包括图像质量、身份保持、几何精度和旋转精度。下面逐一解释。

### 5.3.1 PSNR

#### 概念定义

PSNR，Peak Signal-to-Noise Ratio，峰值信噪比，用于衡量两幅图像在像素级上的接近程度。它常用于合成图像与真实标注图像之间的像素重建质量评估。PSNR 越高，通常表示图像差异越小。

在 BoxCtrl 的合成数据实验中，PSNR 用于衡量生成图像与 ground-truth 图像之间的像素级接近程度。

#### 数学公式

首先定义均方误差：

$$
\mathrm{MSE} = \frac{1}{HW} \sum_{x=1}^{H} \sum_{y=1}^{W} \left( I(x,y) - J(x,y) \right)^2
$$

然后计算 PSNR：

$$
\mathrm{PSNR} = 10 \log_{10} \left( \frac{MAX_I^2}{\mathrm{MSE}} \right)
$$

#### 符号解释

- $H$：图像高度。
- $W$：图像宽度。
- `I(x,y)`：第一张图像在坐标 `(x,y)` 处的像素值。
- `J(x,y)`：第二张图像在坐标 `(x,y)` 处的像素值。
- $MAX_I$：图像像素最大值，例如 8-bit 图像中通常为 255。
- $\mathrm{MSE}$：均方误差。
- $\mathrm{PSNR}$：峰值信噪比。

### 5.3.2 SSIM

#### 概念定义

SSIM，Structural Similarity Index，结构相似性指标，用于衡量两幅图像在亮度、对比度和结构上的相似程度。相比 PSNR，SSIM 更符合人类视觉感知。

#### 数学公式

常见局部 SSIM 公式为：

$$
\mathrm{SSIM}(x,y)=
\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}
{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}
$$

#### 符号解释

- $x$：第一张图像或图像 patch。
- $y$：第二张图像或图像 patch。
- $\mu_x$：$x$ 的局部均值。
- $\mu_y$：$y$ 的局部均值。
- $\sigma_x^2$：$x$ 的局部方差。
- $\sigma_y^2$：$y$ 的局部方差。
- $\sigma_{xy}$：$x$ 和 $y$ 的局部协方差。
- $C_1, C_2$：防止分母为零的稳定常数。

  实际图像级 SSIM 通常对多个局部窗口的 SSIM 取平均。

### 5.3.3 LPIPS

#### 概念定义

LPIPS，Learned Perceptual Image Patch Similarity，学习型感知图像 patch 相似度，用于衡量两张图像在深层特征空间中的感知差异。LPIPS 越低，表示感知上越接近。

#### 数学公式

常见形式为：

$$
\mathrm{LPIPS}(x,y)
=
\sum_{l=1}^{L}
w_l
\frac{1}{H_l W_l}
\sum_{h=1}^{H_l}
\sum_{w=1}^{W_l}
\left\|
f_l^x(h,w) - f_l^y(h,w)
\right\|_2^2
$$

#### 符号解释

- $x$：输入图像。
- $y$：参考图像。
- $L$：所选预训练网络层数。
- $w_l$：第 $l$ 层可学习权重。
- $f_l^x(h,w)$：图像 $x$ 在第 $l$ 层特征图中位置 `(h,w)` 的归一化特征。
- $f_l^y(h,w)$：图像 $y$ 在第 $l$ 层特征图中位置 `(h,w)` 的归一化特征。
- $\|\cdot\|_2^2$：欧氏距离平方。

### 5.3.4 DINO-I

#### 概念定义

DINO-I 使用 DINO 自监督视觉特征衡量编辑图像与参考图像之间的高层语义相似度。它关注物体身份是否保持，而不是像素是否完全一致。

#### 数学公式

常见余弦相似度形式为：

$$
\mathrm{DINO\text{-}I}
=
\frac{
\mathbf{f}_{\mathrm{DINO}}(I_{\text{pred}})
\cdot
\mathbf{f}_{\mathrm{DINO}}(I_{\text{ref}})
}{
\left\|
\mathbf{f}_{\mathrm{DINO}}(I_{\text{pred}})
\right\|_2
\left\|
\mathbf{f}_{\mathrm{DINO}}(I_{\text{ref}})
\right\|_2
}
$$

#### 符号解释

- $\mathbf{f}_{\mathrm{DINO}}(\cdot)$：DINO 模型提取的图像特征向量。
- $I_{\text{pred}}$：生成或编辑后的图像。
- $I_{\text{ref}}$：参考图像。
- $\cdot$：向量点积。
- $\|\cdot\|_2$：向量 L2 范数。

### 5.3.5 CLIP-I

#### 概念定义

CLIP-I 使用 CLIP image encoder 提取图像特征，并衡量编辑图像与参考图像在视觉语义上的相似度。它在 BoxCtrl 中既用于奖励函数，也用于评测指标。

#### 数学公式

$$
\mathrm{CLIP\text{-}I}
=
\frac{
\mathbf{f}_{\mathrm{CLIP}}(I_{\text{pred}})
\cdot
\mathbf{f}_{\mathrm{CLIP}}(I_{\text{ref}})
}{
\left\|
\mathbf{f}_{\mathrm{CLIP}}(I_{\text{pred}})
\right\|_2
\left\|
\mathbf{f}_{\mathrm{CLIP}}(I_{\text{ref}})
\right\|_2
}
$$

#### 符号解释

- $\mathbf{f}_{\mathrm{CLIP}}(\cdot)$：CLIP 图像编码器提取的特征向量。
- $I_{\text{pred}}$：生成图像。
- $I_{\text{ref}}$：参考图像。
- $\cdot$：点积。
- $\|\cdot\|_2$：L2 范数。

### 5.3.6 IoU

#### 概念定义

IoU，Intersection over Union，交并比，用于衡量两个区域重叠程度。在 BoxCtrl 中，IoU 用于评估生成物体位置和大小是否与目标框一致。

#### 数学公式

论文给出：

$$
\mathrm{IoU} (B _ {\text { pred }}, B _ {\text { tgt }}) = \frac {\operatorname{Area} (B _ {\text { pred }} \cap B _ {\text { tgt }})}{\operatorname{Area} (B _ {\text { pred }} \cup B _ {\text { tgt }})}
$$

#### 符号解释

- $B_{\text{pred}}$：生成图像中检测到或分割出的目标区域。
- $B_{\text{tgt}}$：目标参考区域，例如目标 bounding box 或 ground-truth mask。
- $\cap$：交集。
- $\cup$：并集。
- $\operatorname{Area}(\cdot)$：区域面积。

### 5.3.7 RotAcc

#### 概念定义

RotAcc，Rotation Accuracy，旋转精度，用于衡量生成物体朝向是否与目标朝向一致。论文使用 OrientAnything V2 估计角度，再计算旋转精度。

论文正文没有给出 RotAcc 的完整公式。依据其旋转奖励和评测描述，常见权威实现可采用容差判定：

$$
\mathrm{RotAcc}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}
\left(

|\Delta \theta_i| \le \tau

\right)
$$

其中：

$$
\Delta \theta_i = \theta_{\text{pred},i} - \theta_{\text{tgt},i}
$$

#### 符号解释

- $N$：测试样本数量。
- $\theta_{\text{pred},i}$：第 $i$ 个生成图像中物体朝向估计角度。
- $\theta_{\text{tgt},i}$：第 $i$ 个目标朝向角度。
- $\Delta \theta_i$：角度误差。
- $\tau$：允许误差阈值。
- $\mathbf{1}(\cdot)$：指示函数，条件成立时为 1，否则为 0。

  如果采用连续形式，也可能使用：

$$
\mathrm{RotAcc}
=
1 -
\frac{1}{N}
\sum_{i=1}^{N}
\min\left(
1,
\frac{|\Delta \theta_i|}{\tau}
\right)
$$

无论采用离散容差还是连续误差，核心目标都是衡量生成朝向与目标朝向的一致性。

---

## 5.4. 对比基线

论文比较了三类基线：

### 5.4.1 指令驱动编辑模型

- FLUX.1-Kontext-dev
- Qwen-Image-Edit

  这类模型代表当前较强的文本/指令驱动编辑能力，但空间控制精度有限。

### 5.4.2 视觉提示编辑模型

- Magic Fixup
- FreeFine

  这类模型使用 2D 视觉引导，例如 crop、warp、局部修复等，在简单平移和缩放中表现较好，但复杂 3D 旋转较弱。

### 5.4.3 3D-aware 生成模型

- LooseControl
- Build-A-Scene

  这类模型尝试引入 3D 或深度信息，但往往存在控制不精确、伪影或需要 inversion 的问题。

这些基线具有代表性，因为它们覆盖了当前图像编辑的主要技术路线。

---

# 6. 实验结果与分析

## 6.1. 核心结果分析

论文的主结果如 Table 2 所示。

以下是原文 [Table 2] 的结果：

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="3">Translation</th>
<th colspan="3">Scaling</th>
<th colspan="3">Rotation</th>
<th colspan="4">Composite</th>
</tr>
<tr>
<th>IoU↑</th>
<th>CLIP-I↑</th>
<th>DINO-I↑</th>
<th>IoU↑</th>
<th>CLIP-I↑</th>
<th>DINO-I↑</th>
<th>Rot Acc↑</th>
<th>CLIP-I↑</th>
<th>DINO-I↑</th>
<th>IoU↑</th>
<th>Rot Acc↑</th>
<th>CLIP-I↑</th>
<th>DINO-I↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>FLUX-Kontext</td>
<td>0.413</td>
<td>0.977</td>
<td>0.975</td>
<td>0.513</td>
<td>0.978</td>
<td>0.974</td>
<td>0.515</td>
<td>0.980</td>
<td>0.974</td>
<td>0.456</td>
<td>0.554</td>
<td>0.968</td>
<td>0.967</td>
</tr>
<tr>
<td>Qwen-Image-Edit</td>
<td>0.339</td>
<td>0.948</td>
<td>0.948</td>
<td>0.492</td>
<td>0.937</td>
<td>0.897</td>
<td>0.695</td>
<td>0.910</td>
<td>0.857</td>
<td>0.352</td>
<td>0.634</td>
<td>0.931</td>
<td>0.927</td>
</tr>
<tr>
<td>Magic Fixup</td>
<td>0.882</td>
<td>0.940</td>
<td>0.936</td>
<td>0.810</td>
<td>0.935</td>
<td>0.909</td>
<td>0.511</td>
<td>0.844</td>
<td>0.650</td>
<td>0.509</td>
<td>0.626</td>
<td>0.822</td>
<td>0.616</td>
</tr>
<tr>
<td>FreeFine</td>
<td>0.912</td>
<td>0.944</td>
<td>0.944</td>
<td>0.820</td>
<td>0.938</td>
<td>0.907</td>
<td>0.585</td>
<td>0.830</td>
<td>0.591</td>
<td>0.458</td>
<td>0.572</td>
<td>0.812</td>
<td>0.571</td>
</tr>
<tr>
<td>LooseControl</td>
<td>0.407</td>
<td>0.945</td>
<td>0.931</td>
<td>0.486</td>
<td>0.951</td>
<td>0.935</td>
<td>0.505</td>
<td>0.956</td>
<td>0.942</td>
<td>0.444</td>
<td>0.549</td>
<td>0.945</td>
<td>0.928</td>
</tr>
<tr>
<td>Build-A-Scene</td>
<td>0.821</td>
<td>0.867</td>
<td>0.822</td>
<td>0.774</td>
<td>0.846</td>
<td>0.727</td>
<td>0.614</td>
<td>0.755</td>
<td>0.471</td>
<td>0.534</td>
<td>0.641</td>
<td>0.731</td>
<td>0.448</td>
</tr>
<tr>
<td>Ours</td>
<td>0.889</td>
<td>0.957</td>
<td>0.970</td>
<td>0.816</td>
<td>0.957</td>
<td>0.951</td>
<td>0.899</td>
<td>0.901</td>
<td>0.815</td>
<td>0.682</td>
<td>0.841</td>
<td>0.894</td>
<td>0.814</td>
</tr>
</tbody>
</table>

从 Table 2 可以得到几个关键判断。

### 6.1.1 几何精度优势

BoxCtrl 在 rotation 和 composite editing 上优势最明显。

- Rotation 任务中，Ours 的 RotAcc 为 0.899，远高于 FLUX-Kontext 的 0.515、Magic Fixup 的 0.511、FreeFine 的 0.585、LooseControl 的 0.505、Build-A-Scene 的 0.614。
- Composite 任务中，Ours 的 IoU 为 0.682，高于第二好的 Build-A-Scene 0.534；RotAcc 为 0.841，也显著高于其他基线。

  这说明 RGB 3D box 确实能够统一表达多类几何变换，而不是只对简单移动有效。

### 6.1.2 身份保持与视觉质量

在 translation 和 scaling 中，Ours 的 CLIP-I 和 DINO-I 通常高于 2D 视觉提示方法。

例如：

- Translation DINO-I：Ours 0.970，高于 Magic Fixup 0.936、FreeFine 0.944。
- Scaling DINO-I：Ours 0.951，高于 Magic Fixup 0.909、FreeFine 0.907、LooseControl 0.935。

  这支持论文的核心论点：几何控制与外观控制解耦后，模型能保持物体身份。

### 6.1.3 与基线之间的 trade-off

需要注意，Ours 并不在所有指标上都最高。

例如：

- Translation IoU：FreeFine 0.912，Ours 0.889。
- Scaling IoU：FreeFine 0.820，Ours 0.816。
- Rotation CLIP-I：FLUX-Kontext 0.980，Ours 0.901。
- Composite CLIP-I / DINO-I：FLUX-Kontext 和 LooseControl 高于 Ours。

  原因并不矛盾：

- FLUX-Kontext 等指令模型高相似度，部分原因是它几乎没有真正完成几何编辑，只是保留原图。
- 2D 方法在简单平移和缩放上 IoU 较高，但 rotation 和 composite 上明显失败。
- Ours 更积极地执行几何变换，因此在纯像素或 CLIP 相似度上可能下降，但几何控制显著增强。

  因此，BoxCtrl 的优势不是单一指标最高，而是 **在统一框架下同时实现 translation、scaling、rotation 和 composite 的精确几何编辑**。

---

## 6.2. 定性结果分析

下图（原文 Figure 4）展示了 BoxCtrl 与多种基线在四类任务上的定性比较。

![Fig. 4. Qualitative comparison with state-of-the-art image editing methods. We evaluate our approach against instruction-based baselines (FLUX-Kontext, Qwen-Image-Edit), visual prompting-based methods (FreeFine, Magic Fixup), and 3D-aware image generation methods (LooseControl, Build-A-Scene). The results span four categories: translation (Rows 1-2), scaling (Rows 3-4), rotation (Rows 5-6), and composite editing (Rows 7-8). Compared to baselines, our method demonstrates superior geometric precision and visual fidelity, particularly in complex scenarios. Source images are from the ObjectMover Benchmark \[Yu et al. 2025\].](images/7.jpg)
*该图像是图4，展示了与最先进的图像编辑方法的定性比较。结果涵盖平移（第1-2行）、缩放（第3-4行）、旋转（第5-6行）和复合编辑（第7-8行）四类任务。对比了FLUX-Kontext、Qwen-Image-Edit、FreeFine、Magic Fixup、LooseControl和Build-A-Scene等方法。我们的方法在几何精度和视觉保真度上表现优异，特别是在复杂场景中。源图像来自ObjectMover Benchmark。*

从 Figure 4 可以看到：

### 6.2.1 Translation

- FLUX-Kontext、Qwen-Image-Edit、LooseControl 对移动指令响应不足。
- Magic Fixup 可能因为参考图特征注入不当导致不协调。
- FreeFine 由于前景和背景分开处理，出现模糊。
- Build-A-Scene 有伪影。
- BoxCtrl 能较精确移动物体，同时保持自然光照和阴影。

### 6.2.2 Scaling

- 指令模型和 LooseControl 对缩放变化不敏感。
- Magic Fixup、FreeFine、Build-A-Scene 能粗略缩放，但背景或不自然。
- BoxCtrl 能保持物体结构并给出更自然放置。

### 6.2.3 Rotation

- FLUX-Kontext、LooseControl 常出现旋转不足。
- Qwen-Image-Edit 可能改变周围场景。
- 2D warp 类方法容易扭曲。
- BoxCtrl 能较准确旋转物体而不产生不真实形变。

### 6.2.4 Composite Editing

- 多数基线无法同时控制位置、大小和朝向。
- BoxCtrl 是唯一在复合编辑中明显成功的模型。

  这说明 RGB 3D box 的核心价值在于统一几何表示，而不是简单图像变形。

---

## 6.3. 消融实验与参数分析

论文进行了多组消融实验，验证每个组件的贡献。

### 6.3.1 条件类型消融：text、bbox、bbox + text

以下是原文 [Table 3] 的结果：

| Setting | PSNR↑ | SSIM↑ | LPIPS↓ | IoU↑ | RotAcc↑ | CLIP-I↑ | DINO-I↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 22.588 | 0.901 | 0.148 | 0.30 | 0.641 | 0.913 | 0.924 |
| bbox | 26.379 | 0.921 | 0.087 | 0.88 | 0.861 | 0.941 | 0.956 |
| bbox + text | 26.317 | 0.920 | 0.087 | 0.88 | 0.879 | 0.944 | 0.956 |

结果解释：

- 纯文本的 IoU 仅 0.30，说明文本难以提供精确空间控制。
- 仅用 bbox 就能将 IoU 提升到 0.88，说明视觉提示是几何控制的核心。
- bbox + text 与 bbox 在 IoU 上接近，RotAcc 和 CLIP-I 略高，说明文本有一定辅助作用，但不是决定性因素。

  这一实验强有力地支持论文主张：BoxCtrl 的成功主要来自 RGB 3D bounding boxes，而不是文本指令。

### 6.3.2 视觉提示设计消融：gray、single RGB、dual RGB

以下是原文 [Table 4] 的结果：

| Setting | PSNR↑ | SSIM↑ | LPIPS↓ | IoU↑ | RotAcc↑ | CLIP-I↑ | DINO-I↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| dual gray bboxes | 25.139 | 0.914 | 0.103 | 0.80 | 0.624 | 0.928 | 0.947 |
| single RGB bbox | 25.859 | 0.917 | 0.097 | 0.84 | 0.752 | 0.935 | 0.952 |
| dual RGB bboxes | 26.317 | 0.920 | 0.087 | 0.88 | 0.879 | 0.944 | 0.956 |

结果解释：

- dual gray bboxes 的 RotAcc 仅 0.624，说明灰色框方向表达不足。
- single RGB bbox 提升到 0.752，说明颜色有助于方向理解，但缺少源框示例。
- dual RGB bboxes 最优，IoU 0.88，RotAcc 0.879。

  这说明：

> RGB 解决方向歧义，source + target 双框解决相对变换学习。

因此，RGB 3D box 不是单独使用，而是作为源-目标 in-context visual example 使用。

### 6.3.3 RL 消融

以下是原文 [Table 5] 的结果：

<table>
<thead>
<tr>
<th colspan="8">Synthetic Dataset</th>
</tr>
<tr>
<th>Setting</th>
<th>PSNR↑</th>
<th>SSIM↑</th>
<th>LPIPS↓</th>
<th>IoU↑</th>
<th>RotAcc↑</th>
<th>CLIP-I↑</th>
<th>DINO-I↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>SFT</td>
<td>26.317</td>
<td>0.920</td>
<td>0.087</td>
<td>0.88</td>
<td>0.879</td>
<td>0.944</td>
<td>0.956</td>
</tr>
<tr>
<td>SFT+RL</td>
<td>25.881</td>
<td>0.918</td>
<td>0.099</td>
<td>0.87</td>
<td>0.850</td>
<td>0.942</td>
<td>0.952</td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th colspan="8">Real Dataset</th>
</tr>
<tr>
<th>Setting</th>
<th colspan="2">IoU↑</th>
<th colspan="2">RotAcc↑</th>
<th colspan="2">CLIP-I↑</th>
<th>DINO-I↑</th>
</tr>
</thead>
<tbody>
<tr>
<td>SFT</td>
<td colspan="2">0.618</td>
<td colspan="2">0.752</td>
<td colspan="2">0.924</td>
<td>0.866</td>
</tr>
<tr>
<td>SFT+RL</td>
<td colspan="2">0.682</td>
<td colspan="2">0.841</td>
<td colspan="2">0.894</td>
<td>0.814</td>
</tr>
</tbody>
</table>

这个结果非常关键。

在 synthetic dataset 上：

- SFT-only 的 IoU 0.88、RotAcc 0.879。
- SFT+RL 后略降为 IoU 0.87、RotAcc 0.850。

  在 real dataset 上：

- SFT-only IoU 0.618，RotAcc 0.752。
- SFT+RL 提升到 IoU 0.682，RotAcc 0.841。

  这说明 RL 的主要价值不是提升合成数据表现，而是提升真实图像泛化。由于 RL 使用真实图像奖励，它会让模型更适应真实纹理、光照、背景和检测器反馈。

下图（原文 Figure 7）展示了 SFT 与 SFT+RL 在合成数据上的定性比较：

![Fig. 7. Qualitative comparison of SFT and SFT+RL on synthetic data. Left to right: source image, ground truth, SFT, and SFT+RL.](images/25.jpg)
*该图像是论文Fig. 7的插图，展示了在合成数据上SFT和SFT+RL方法的定性比较。图中从左至右依次为源图像、真实值（Ground Truth）、SFT结果以及SFT+RL结果，主要呈现了一只靴子在城市广场背景下的3D几何编辑效果。*

### 6.3.4 奖励函数组件消融

以下是原文 [Table 6] 的结果：

| Setting | IoU ↑ | Rot Acc ↑ | CLIP-I ↑ | DINO-I ↑ |
|---|---:|---:|---:|---:|
| SFT | 0.618 | 0.752 | 0.924 | 0.866 |
| w/o  $r_{\text{rot}}$  | 0.803 | 0.605 | 0.924 | 0.882 |
| w/o  $r_{\text{trans\_scale}}$  | 0.609 | 0.881 | 0.884 | 0.778 |
| w/o  $r_{\text{sim}}$  | 0.696 | 0.917 | 0.879 | 0.752 |
| Ours | 0.682 | 0.841 | 0.894 | 0.814 |

结果解释：

- 去掉 rotation reward 后，RotAcc 从 0.841 降到 0.605，说明旋转奖励是旋转精度的关键。
- 去掉 translation/scaling reward 后，IoU 从 0.682 降到 0.609，说明该奖励对位置大小控制至关重要。
- 去掉 image similarity reward 后，CLIP-I 和 DINO-I 明显下降，说明保真度奖励防止模型过度追求几何而破坏外观。
- 完整 joint reward 不一定在某个单项上最高，但能平衡 IoU、RotAcc 和视觉质量。

  例如，w/o $r_{\text{rot}}$ 的 IoU 为 0.803，高于 full reward 的 0.682。这看似奇怪，但实际上说明模型在缺少旋转惩罚时，可能更容易通过保持或简化姿态来满足位置和大小奖励。加入 rotation reward 后，几何控制更全面。

---

## 6.4. 挑战场景分析

论文还展示了复杂场景下的结果，包括：

- large geometric transformations
- reflective surfaces
- complex illumination
- crowded scene structures
- occlusion
- pitch and roll
- multi-object editing

  这说明 BoxCtrl 不仅适合简单单物体合成场景，也能处理真实图像中的复杂干扰。

论文特别指出：

- 遮挡情况下能保持物理合理的 depth ordering，并补全隐藏区域。
- 对 unseen pitch 和 roll rotations 有 zero-shot generalization。
- 多物体编辑可以通过 iterative multi-round 完成。

  这些结果增强了方法的实用性。

---

# 7. 总结与思考

## 7.1. 结论总结

BoxCtrl 的核心贡献可以概括为：

1. **提出 RGB 3D bounding box 视觉提示**
   - 将 3D 位置、尺寸、朝向编码为二维彩色边界框。
   - 使扩散模型能够直接学习几何对应关系。

2. **实现统一几何编辑框架**
   - 同一模型处理 translation、scaling、rotation 和 composite editing。
   - 避免为不同编辑类型设计不同控制路径。

3. **构建高质量合成数据集**
   - 固定相机和背景，只改变物体几何状态。
   - 提供精确 3D 变换、3D box 和编辑指令。

4. **设计 SFT + RL 两阶段训练**
   - SFT 建立基础能力。
   - RL 利用真实非配对数据提升 sim-to-real 泛化。

5. **设计联合奖励函数**
   - 使用 Grounding DINO、OrientAnything V2、CLIP 共同约束几何精度与视觉保真度。

     最终，论文证明了：**3D-aware visual prompting 可以显著提升几何图像编辑精度，而 RGB 3D bounding box 是一种紧凑、直观且有效的控制表示。**

## 7.2. 局限性与未来工作

论文作者没有单独列出非常明确的 limitation 小节，但从方法和实验中可以推断若干局限。

### 7.2.1 依赖外部几何工具

BoxCtrl 在推理中依赖 DetAny3D 估计源 3D bounding box，在 RL 中依赖 Grounding DINO 和 OrientAnything V2 计算奖励。

这带来两个问题：

- 如果源物体检测失败或 3D 姿态估计不准，目标框会错误。
- 奖励模型本身可能引入 bias，RL 会过度优化这些外部模型的偏好。

### 7.2.2 RGB box 可能受遮挡影响

论文方法依赖颜色面的对应关系。如果物体发生严重遮挡，某些 RGB 面不可见，模型可能难以准确推断朝向。

虽然论文展示了遮挡场景下的鲁棒性，但严重遮挡、极端视角或低纹理背景仍可能增加歧义。

### 7.2.3 对称物体与旋转奖励

Rotation reward 使用角度估计。对于对称物体，例如球体、圆柱体或某些家具，多个角度可能视觉上几乎相同。奖励函数可能无法区分“几何上不同但视觉上等价”的状态。

未来可以引入：

- object symmetry-aware reward
- 3D pose consistency loss
- video-based temporal reward
- 用户交互式反馈

### 7.2.4 训练数据主要覆盖 y-axis rotation

SFT 数据集中旋转范围主要是 y-axis rotation，范围为 $[-180, 180]$。论文虽然展示了 pitch 和 roll 的 zero-shot generalization，但这些能力可能来自 RGB box 的几何归纳偏置，而非显式训练数据覆盖。

这意味着 pitch/roll 的可靠性可能不如 yaw rotation，未来需要更多真实或合成多轴旋转数据。

### 7.2.5 真实评测指标缺乏完整 ground truth

在真实数据上，论文没有真实编辑后的目标图像，只能依赖目标框、角度估计和 CLIP/DINO 相似度。

这类指标与人类感知之间可能存在 gap。例如：

- IoU 高但阴影不自然。
- CLIP-I 高但物体结构轻微错误。
- OrientAnything 角度正确但物体形变明显。

  未来可加入更多人类偏好评估和细粒度几何一致性指标。

---

## 7.3. 个人启发与批判

### 7.3.1 方法启示

BoxCtrl 最重要的启发不是某个具体网络结构，而是它的 **表示设计思想**：

> 对于扩散模型，控制信号不一定要是用户容易操作的空间，也不一定必须是显式 3D 模型。关键是构造一种模型能学习、人类能理解、任务能表达的视觉提示。

RGB 3D bounding box 正是这种中间表示：

- 对用户：可见、直观，不需要操作 3D 软件。
- 对模型：二维图像条件，可直接输入 DiT。
- 对任务：同时编码 position、scale、orientation。

  这种“抽象但可视化”的提示方式，可以迁移到其他任务，例如：

- 视频物体运动编辑
- 多物体布局控制
- 建筑或室内设计重排
- 机器人操作目标姿态生成
- 3D-aware inpainting

### 7.3.2 与 SFT + RL 的关系

论文还表明，对于生成模型，SFT 和 RL 的角色不同：

- SFT 擅长提供明确监督，适合合成数据。
- RL 擅长利用奖励模型优化真实数据，即使没有成对目标图像。

  这对于当前扩散模型后训练非常有价值。因为高质量配对数据往往昂贵，而真实数据虽然缺乏 ground truth，但可以通过奖励模型提供弱监督。

### 7.3.3 潜在风险：Goodharting to reward models

BoxCtrl 的 RL 阶段依赖 Grounding DINO、OrientAnything V2 和 CLIP。模型可能学会讨好这些奖励模型，而不是真正产生人类认为合理的编辑结果。

例如：

- 生成物体轮廓使 IoU 高，但内部纹理不符合目标朝向。
- 角度估计接近目标，但透视不合理。
- CLIP-I 高，但物体身份细节被破坏。

  未来需要更强奖励：

- 使用多个检测器交叉验证。
- 引入 3D 一致性损失。
- 使用视频模型检查物理合理性。
- 引入人类偏好或真实标注测试集。

### 7.3.4 对几何编辑未来的判断

BoxCtrl 代表了一个清晰趋势：几何图像编辑正在从“文本指令”走向“可学习的视觉控制表示”。

但它没有完全解决三维一致性。长期来看，更理想的方法可能是：

- 显式 3D latent 或 scene graph
- NeRF / 3D Gaussian Splatting 与 diffusion 的结合
- 多视图一致性奖励
- 物理约束生成

  BoxCtrl 的价值在于证明：**即使是二维投影的 RGB 3D bounding box，也足以在 DiT latent space 中引导较稳定的 3D-aware editing。** 这是一种工程上可行、交互上友好的折中方案。