# 注意力残差的技术报告

# Kimi团队 https://github.com/MoonshotAI/Attention-Residuals

# 摘要

残差连接 [12] 结合 PreNorm [60] 是现代大语言模型中的标准做法，但它们使用固定单位权重累积所有层的输出。这种统一聚合导致隐状态随着深度的增加而失控增长，逐渐稀释每一层的贡献 [27]。我们提出了注意力残差 (AttnRes)，该方法用对前一层输出的 softmax 注意力替代了固定的累积，使每一层能够选择性地根据学习到的、依赖于输入的权重聚合早期表示。为了应对在大规模模型训练中对所有前置层输出进行注意所带来的内存和通信开销，我们引入了块级 AttnRes，它将层划分为块，并对块级表示进行注意，从而减少内存占用，同时保留大部分全 AttnRes 的收益。结合基于缓存的流水线通信和双阶段计算策略，块级 AttnRes 成为标准残差连接的实际替代方案，开销最小。扩展法实验确认了改进在不同模型规模上的一致性，而消融实验验证了内容依赖的深度选择的好处。我们进一步将 AttnRes 集成到 Kimi Linear 架构 [69]（总计 48B / 激活参数 3B）中，并在 1.4T 词元上进行了预训练，其中 AttnRes 缓解了 PreNorm 稀释，导致各层输出幅度和梯度分布更均匀，并提升了选定任务的下游性能。

![](images/1.jpg)  
are grouped into blocks, reducing memory from $O ( L d )$ to $O ( N d )$ .

# 1 介绍

标准残差连接是现代大语言模型的事实标准构建块。更新公式 $h _ { l } = h _ { l - 1 } + f _ { l - 1 } ( h _ { l - 1 } )$ 被广泛理解为允许梯度通过恒等映射绕过变换的梯度高速公路；残差定义了信息如何在深度上进行聚合。与序列混合和专家路由不同，后者具有输入相关的加权机制，这种深度级别的聚合则由权重主导，没有选择性强调或抑制单个层贡献的机制。在实践中，PreNorm 已成为主导范式，但这种无权重的累积导致隐状态的幅度随深度以 $O ( L )$ 增长，逐渐稀释了每一层的相对贡献。早期层的混合引入了一些挑战，准确的神经网络面临过拟合的困扰，而增强机制提供了一个替代方案。

我们观察到深度累积与递归神经网络中的顺序递归之间的形式对偶。基于这一对偶，我们提出了注意力残差（Attention Residuals，AttnRes），将固定累积$\begin{array}{r}{\mathbf{{h}}_{l} = \sum_{i} \mathbf{\bar{v}}_{i}}\end{array}$替换为$\begin{array}{r}{\pmb{h}_{l} = \sum_{i} \alpha_{il} \mathbf{\bar{\alpha}} \cdot \mathbf{v}_{i}}\end{array}$，其中$\alpha_{i \to l}$是从每层学习到的单一伪查询$\boldsymbol{w}_{l} \in \mathbb{R}^{d}$计算的softmax注意力权重。该轻量级机制使得以深度为基础的选择性、内容感知检索成为可能，仅需一个$d$的乘法因子。我们向AttnRes展示深度到注意力的线性到softmax的转换，这一过程在序列上证明了其变革性（§6.2，\$6.1）。我们在这一机制中保持了高效性：将层划分为$N$个块，每个块通过标准残差被简化为单一表示，跨块注意力仅在这$N$个块级摘要上应用。这将内存和通信的复杂度降至$O(Nd)$，结合基础设施优化（§4），块状AttnRes作为一种有效的替代方案，减少了训练成本。扩展法实验确认AttnRes在所有计算预算中始终优于基线，而块状AttnRes的损失与使用$1.25 \times$更多计算的基线相匹配。我们进一步将AttnRes整合到Kimi Linear架构中[69]（总计48B/激活参数3B），并在$1.4\mathrm{T}$个token上进行预训练。对训练动态的分析表明，AttnRes缓解了reNorm稀释，输出幅度在深度上保持稳定，而梯度范数的分布在层间更加均匀。在下游基准测试中，最终模型在所有评估任务上均优于基线。

# 贡献

• 注意残差。我们提出了 AttnRes，它用深度的学习软最大注意力替代了固定的残差累积，且其可扩展变种 Block AttnRes 将内存和通信的复杂度从 $O ( L d )$ 减少到 $O ( N d )$。通过统一的结构矩阵分析，我们展示了标准残差和基于递归的先前变种对应于深度线性注意力，而 AttnRes 执行的是深度软最大注意力。推理延迟开销在典型的推理工作负载下低于 $2 \%$。• 综合评估与分析。我们通过规模法实验、组件消融和下游基准对在 1.4T 词元上预训练的 48B 参数模型验证了 AttnRes，证明其在令牌传递过程中产生了更稳定的状态幅度和更加均匀的梯度分布。

# 2 动机

符号说明。考虑一个形状为 $B \times T \times d$ 的输入序列批次，其中 $B$ 是批次大小，$T$ 是序列长度，而 $d$ 是隐藏维度。为清晰起见，我们为单个词元写出公式：$\boldsymbol { h } _ { l } \in \mathbb { R } ^ { d }$ 表示进入第 $l$ 层的隐藏状态，其中 $l \in \{ 1 , \ldots , L \}$ 是层的索引，$L$ 是层的总数。词元嵌入为 $\pmb { h } _ { 1 }$。函数 $f _ { l }$ 表示第 $l$ 层应用的变换。在 Transformer 模型中，我们将每个自注意力层或多层感知器视为一个单独的层。

# 2.1 通过残差训练深度网络

每一层根据以下公式更新隐状态：

$$
\pmb { h } _ { l } = \pmb { h } _ { l - 1 } + f _ { l - 1 } ( \pmb { h } _ { l - 1 } )
$$

展开这个递归，层 $l$ 的隐藏状态是嵌入和所有前面层输出的总和：$\begin{array} { r } { \pmb { h } _ { l } = \pmb { h } _ { 1 } + \sum _ { i = 1 } ^ { l - 1 } f _ { i } ( \pmb { h } _ { i } ) } \end{array}$ 反向传播时，中间隐藏状态是：

$$
{ \frac { \partial { \mathcal { L } } } { \partial \pmb { h } _ { l } } } = { \frac { \partial { \mathcal { L } } } { \partial \pmb { h } _ { L } } } \cdot \prod _ { j = l } ^ { L - 1 } \left( \mathbf { I } + { \frac { \partial f _ { j } } { \partial \pmb { h } _ { j } } } \right)
$$

扩展该产品会得到 I 以及涉及层雅可比 $\partial f _ { j } / \partial h _ { j }$ 的高阶项。恒等项始终保持不变，为损失到任意层提供了直接的梯度路径，无论其深度如何。GaliziRealWhe 统一计算的方式在这里提供了不允许自适应深度混合的机制。高速网络通过引入学习的逐元素门控机制来放宽这一限制：

$$
\pmb { h } _ { l } = ( 1 - \pmb { g } _ { l } ) \odot \pmb { h } _ { l - 1 } + \pmb { g } _ { l } \odot f _ { l - 1 } ( \pmb { h } _ { l - 1 } )
$$

其中 $\mathbf { { g } } _ { l } \in [ 0 , 1 ] ^ { d }$ 在变换路径和恒等路径之间进行插值。更一般地说，这两者都是加权递归的实例，形式为 $\pmb { h } _ { l } = \alpha _ { l } \cdot \pmb { h } _ { l - 1 } + \beta _ { l } \cdot \pmb { f } _ { l - 1 } ( \pmb { h } _ { l - 1 } )$ ，其中残差设置为 $\alpha _ { l } = \beta _ { l } = 1$ ，高速公路设置为 $\alpha _ { l } = 1 - g _ { l }$ ，$\beta _ { l } = g _ { l }$ 。限制。无论是固定还是门控，这两种方法都有一个基本约束：每一层只能访问其直接输入 $\boldsymbol { h } _ { l - 1 }$，这是一个压缩状态，只融合了所有早期层的输出，而不是单独的个体输出。

# 3 注意力残差：时间与深度的统一视角

Thebovenbottenekode 获取了深度维度的相似解决方案。深度时间的双重性。与时间上的递归神经网络（RNN）一样，递归连接在深度方向上将所有先前信息整合到单一状态 $\boldsymbol { h } _ { l }$ 中。为了序列建模，Transformer 在 RNN 的基础上进行改进，通过用一个 [,2] p ee pre i datent wes 取代了递归。我们提出相同的方法论用于深度：

$$
\pmb { h } _ { l } = \alpha _ { 0  l } \cdot \pmb { h } _ { 1 } + \sum _ { i = 1 } ^ { l - 1 } \alpha _ { i  l } \cdot f _ { i } ( \pmb { h } _ { i } )
$$

其中 $\alpha _ { i \to l }$ 使得 $\sum _ { i = 0 } ^ { l - 1 } \alpha _ { i \to l } = 1$。在百万级的词元数量下，网络的深度通常适中 $L < 1000 \AA$，这使得 $O ( L ^ { 2 } )$ 的深度注意力计算在可接受的范围内。我们将这种方法称为注意力残差，简称为 AttnRes。

# 3.1 完全注意力残差

注意力权重可以写作 $\alpha _ { i \to l } = \phi ( { \pmb q } _ { l } , { \pmb k } _ { i } )$，其中 $\phi \colon \mathbb { R } ^ { d } \times \mathbb { R } ^ { d } \to \mathbb { R } _ { \geq 0 }$ 是一个核函数，而 $\pmb q _ { l }$ 和 $k _ { i }$ 是查询和键向量 [23, 70]。不同的 $\phi$ 选择恢复不同的残差变体 (§6.2)；我们采用 $\dot { \phi ( \mathbf { q } , \pmb { k } ) } \dot { = } \dot { \mathrm { e x p } } \left( \pmb { q } ^ { \top } \dot { \mathrm { R M S N o r m } ( \pmb { k } ) } \right)$ [66] 并进行归一化，从而在深度上实现 softmax 注意力：

$$
\alpha _ { i  l } = \frac { \phi ( \pmb q _ { l } , \pmb k _ { i } ) } { \sum _ { j = 0 } ^ { l - 1 } \phi ( \pmb q _ { l } , \pmb k _ { j } ) }
$$

对于每一层 $l$，我们定义：

$$
\begin{array} { r } { \pmb { q } _ { l } = \pmb { w } _ { l } , \qquad \pmb { k } _ { i } = \pmb { v } _ { i } = \pmb { \{ { h } _ { 1 } } \atop { f _ { i } ( \pmb { h } _ { i } ) }  } \quad i = 0  \\ { \qquad \pmb { k } _ { i } = \pmb { v } _ { i } = \pmb { \{ { h } _ { 1 } } \atop { f _ { i } ( \pmb { h } _ { i } ) }  } \quad i \leq i \leq l - 1  \end{array}
$$

查询 $q _ { l } = w _ { l }$ 是一个位于 $\mathbb { R } ^ { d }$ 中的层特定可学习向量。$\phi$ 内部的 RMSNorm 防止大幅度输出的层在注意力权重中占主导地位。层 $l$ 的输入为：

$$
h _ { l } = \sum _ { i = 0 } ^ { l - 1 } \alpha _ { i  l } \cdot v _ { i }
$$

我们称这种形式为全注意力残差。对于每个词元，Full AttnRes 需要 $O ( L ^ { 2 } d )$ 的算术运算和 $O ( L d )$ 的内存来存储层输出。由于深度远小于序列长度，算术成本适中。开销。$O ( L d )$ 的内存与已经为反向传播保留的激活完全重叠，因此 Full AttnRes 的内存和通信开销也随着 $O ( L d )$ 增长。

块优化。在 Full AttnRes 中，一个经过深思熟虑的设计选择是伪查询 ${ \pmb w } _ { l }$ 是一个独立于层前向计算的学习参数。这种独立性意味着可以将 $L$ 层的注意力权重划分为 $N$ 个块，每个块包含 $S$ 层，并在每个块内批量计算注意力，从而将每层的内存 I/O 从 $O ( L d )$ 降低到 $\operatorname { \dot { O } } ( ( S + N ) d )$（我们将详细的两阶段策略推迟到 $\ S 4$）。然而，在当前的分布式训练过程中，主导成本不是本地内存带宽，而是流水线并行下的跨阶段通信：每层输出仍必须在阶段之间传输，这一 $O ( L d )$ 的通信开销无法通过本地批处理来缓解。这推动了下面引入的 BlocAttnRes 变体，其将跨阶段表示的数量从 $L$ 减少到 $N$。我们预计未来的互连改进将使完整的 $O ( L d )$ 通信变得可行，从而充分实现 Full AttnRes 的潜力。

# 3.2 块注意力残差

我们提出了块注意力残差，将$L$层划分为$N$个块：在每个块内，通过求和将层输出减少为单个表示，而在块之间，我们仅对$N$个块级表示和令牌嵌入应用全注意力。这将内存和通信开销从$O(L d )$减少到$\bar{O(N d )}$。块内累积。具体来说，我们将$L$层划分为$N$个块，每个块包含$S = L / N$层，假设$L$能够被$N$整除；否则，最后一个块包含剩余的$L$ mod $N$层。令$B_{n}$表示块$n$中的层索引集合$(n = 1, \ldots, N)$。为了形成一个块，我们对其所有层输出进行求和：

$$
b _ { n } = \sum _ { j \in B _ { n } } f _ { j } ( h _ { j } )
$$

我们进一步将 $b _ { n } ^ { i }$ 表示为 $B _ { n }$ 中前 $i$ 层的部分和，因此 $\boldsymbol { b _ { n } } = \boldsymbol { b } _ { n } ^ { S }$。当 $L$ 不能被 $N$ 整除时，最后的部分和取为最后一个块的表示。与 Full AttnRes 中相同，$\phi$ 里的 RMSNorm 防止完整块和部分和之间的幅度差异影响注意力权重。

![](images/2.jpg)  
Foyl lcAttev representations using a learned pseudo-query ${ \pmb w } _ { l }$ ; forward is a single-layer pass that maintains partial_block ( ${ \mathbf B } _ { n } ^ { i }$ , intra-block residual) and blocks $( [ b _ { 0 } , \ldots , b _ { n - 1 } ]$ , inter-block history).

块间注意力。在完整的AttnRes中，第$l$层的输入是通过对$f_{l-1}(h_{l-1})$的所有输出进行注意力计算得出的。块级变体将这些单个输出替换为块表示，定义$\pmb{b}_{0} = \pmb{h}_{1}$，因此令词嵌入始终作为一个来源包含在内。在第$n$块的第$i$层中，值矩阵为：

$$
\mathbf { V } = \left\{ { \begin{array} { l l } { [ b _ { 0 } , b _ { 1 } , \dots , b _ { n - 1 } ] ^ { \top } } & { { \mathrm { i f ~ } } i = 1 { \mathrm { ~ ( f i r s t ~ l a y e r ~ o f ~ b l o c k ~ } } n { ) } } \\ { [ b _ { 0 } , b _ { 1 } , \dots , b _ { n - 1 } , b _ { n } ^ { i - 1 } ] ^ { \top } } & { { \mathrm { i f ~ } } i \geq 2 { \mathrm { ~ ( s u b s e q u e n t ~ l a y e r s ) } } } \end{array} } \right.
$$

根据第3式和第4式，网络的第一层输入是词元嵌入，即 $\pmb { b } _ { 0 } = \pmb { h } _ { 1 }$ 。在每个模块中，第一层接收前一个模块的表示以及 $N$ 个模块的词元 $b _ { n } ^ { i - 1 }$ 表示。图2提供了基于PyTorch风格的Block AttnRes伪代码。效率方面，由于每层现在关注于 $N$ 个模块的表示，而不是 $L$ 个单独的输出，内存需求从 $O ( L )$ 减少到 $O ( N )$，计算复杂度从 $O ( L ^ { 2 } )$ 降低到 $O ( N ^ { 2 } )$。模块数 $N$ 在两个极端之间插值：$N = L$ 恢复完整的AttnRes，而 $N = 1$ 则减少为标准的残差连接，嵌入独立为 $b _ { 0 }$。经验表明，$N \approx { 8 }$ 能够在大多数模型规模中恢复大部分收益，每个词元仅需存储八个隐藏状态（见 $S 5$）。除了内存和计算外，模块结构还受益于推理延迟：模块边界定义了在 $S 3$ 中描述的模块优化的调度粒度，固定的模块数 $N$ 限制了KV缓存的大小，保持了精确的等价性（§4）。

# 4 基础设施设计

BlockAttnRes 引入了额外的系统挑战，相较于标准的残差连接。对于大规模的 mel 训练，块表示必须在流水线阶段之间传播，这导致了高昂的通信开销。此外，重复访问以累积块表示会增加延迟，同时低延迟前馈加速了推理过程。

![](images/3.jpg)  
only transmit incremental blocks $( + [ b _ { 1 } , b _ { 2 } ] )$ instead of the full history.

# 4.1 训练

对于小规模训练，AttnRes增加了较小的计算开销且不需要额外的内存使用，因为激活是AttnRes的主要基础设施挑战。完整的AttnRes要求在各个阶段间传输所有$L$层的输出；而Block AttnRes则将此减少为$N$个块表示，下面的优化进一步最小化剩余的开销。考虑一个交错的流水线调度[33]，其中每个物理阶段有$P$个物理阶段，每个物理阶段有$V$个虚拟阶段。为简化起见，假设每个物理阶段平均生成$N_{p}$个维度为$d$的块表示。总共有$C = PV$个块（每个虚拟阶段中的每个物理阶段），第$j$个块累积了$j N_{p}$个块。简单地在每个过渡时传输所有累积的块会导致每个令牌的通信成本：

$$
{ \mathrm { C o m m } } _ { \mathrm { n a i v e } } = \sum _ { j = 1 } ^ { C - 1 } j N _ { p } \cdot d = { \frac { C ( C - 1 ) } { 2 } } N _ { p } d .
$$

h l uil n th n chibo rrr 不需要重新传输。第一个虚拟阶段 $v = 1$ 没有缓存，正常累积；对于 $v \geq 2$ ，每次过渡仅传输自接收方在上一个虚拟阶段对应块以来累积的 ${ \sim } P N _ { p }$ 增量块。总通信量减少为：

$$
\mathrm { C o m m } _ { \mathrm { c a c h e d } } = \underbrace { \frac { P ( P - 1 ) } { 2 } N _ { p } d } _ { \mathrm { f i r s t ~ v i r t u a l ~ s t a g e } } + \underbrace { ( V - 1 ) P ^ { 2 } N _ { p } d } _ { \mathrm { s u b s e q u e n t ~ v i r t u a l ~ s t a g e s } } .
$$

缓存将每次转换的峰值成本从 $O ( C )$ 降低到 $O ( P )$，实现了 $V \times$ 的改进，使得在稳态期间可以完全重叠与计算。反向传递也受益于相同的方案。图中展示了当 $P { = } 4$ 和 $V { = } 2$ 时的优化：对于第二个虚拟阶段，缓存消除了 6 次冗余块传输。算法 1：块 $n$ 的两阶段计算

<table><tr><td>Input: Pseudo queries {wl}lBn , block representations {b0, . . . , bn−1}</td></tr><tr><td>/* Phase 1: Parallel inter-block attention</td></tr><tr><td>*/ 1 Q ← [wl]Bn 1/ [S, d]</td></tr><tr><td>2 K, V ← [b0; . . .; bn−1] // [n, d] 3 {0(1), m(1), e(1)}lBn ← ATTNWITHSTATs(Q, K, V)</td></tr><tr><td>// Return LSE 4</td></tr><tr><td>/* Phase 2: Sequential intra-block attention + Online softmax merge */</td></tr><tr><td>5 i←0 6 for l  Bn do</td></tr><tr><td>7 if i = 0 then</td></tr><tr><td>hl ← o(1)/e(1) // Inter-block only 8</td></tr><tr><td>9 else o(2), m(2), (2) ← ATTNWITHSTATS(wl, bn, bi) 10 // Intra-block</td></tr><tr><td>ml ← max(m(1, m(2) 11</td></tr><tr><td>em(1) +em{2 hl ← // Online softmax merge</td></tr><tr><td>12 eml1)−ml e(1) ) + em(2)−ml (2)</td></tr><tr><td>13 i ← i + 1</td></tr><tr><td>bn ← bi−1 + ft(hl) 14 // Update partial sum; b0 :=0</td></tr></table>

内存开销。通过跨阶段缓存，每个块在所有 $V$ 个虚拟阶段中仅存储一次，这样检查点输入 ${ \mathbf { } } p _ { l }$ 的大小恰好与其替代的隐藏状态 $h _ { l }$ 的内存大小匹配。在流水线并行中，测得的端到端开销低于 $4 \%$。

# 4.2 推理

下面的 w-phacu ratyece 将 nBlocAttRetr 按块大小 $S$ 分组，第一阶段处理块间查询，第二阶段处理顺序块内回顾。对于 Full AttnRes，这将每层的 I/O 从 $O ( L d )$ 减少到 $O ( ( S { + } N ) d )$（详细推导见附录 B）；Block AttnRes 进一步将存储表示从 $L$ 减少到 $N$，因为每个块采用序列分片预填充方案进行压缩以适应长上下文输入。 双阶段计算保持层的注意力计算，BlocAttRes 类似于自回归解码，其中块表示作为共享 KV 缓存在各层之间重复使用。一个简单的实现计算每层的注意力，每层需要在重复块上进行 $O ( L \cdot N )$ 的内存访问。由于伪查询向量与前向计算解耦（§3），块内的所有 $S = L / N$ 查询可以批处理成一次矩阵乘法，将内存访问从 $S$ 次减少到 1 次。算法 1 实现了一种利用这一特性的双阶段计算策略。第一阶段通过针对缓存块表示的单个批量查询同时计算所有 $S$ 层的块间注意力，返回输出和状态统计（最大值和对数和）。这降低了内存访问成本，将读取次数从 $S$ 次减少到每个块仅一次。 这里的操作还允许与周围操作的内核融合，进一步减少 I/O 开销。当以批处理方式遍历块中的所有层时，每层的总内存访问成本仍然只有 $( \frac { N } { S } + 3 ) d$ 次读取和 $2 d$ 次写入。该策略还通过 $( \mathrm { m } ) \mathrm { H C }$ 进一步减少了其延迟影响。因此，整体推理延迟开销在典型推理工作负载下少于 $2 \%$。 表中列出了每个令牌每层的内存访问成本，由残差机制使用的 $ _ { \mathrm { I / O } }$ 层函数 $f _ { l }$ 的 amortized 成本平均分布在块内的 $N$ 层。典型值：$L { = } 128$，$N { = } 8$，$S { = } L / N { = } 16$，$m { = } 4$。

<table><tr><td rowspan="2"></td><td rowspan="2">Operation</td><td rowspan="2">Read</td><td rowspan="2">Write</td><td colspan="2">Total I/O</td></tr><tr><td>Symbolic</td><td>Typical</td></tr><tr><td>Standard Residuals</td><td>Residual Merge</td><td>2d</td><td>d</td><td>3d</td><td>3d</td></tr><tr><td rowspan="5">mHC (m streams)</td><td>Compute αl, βl, Al</td><td>md</td><td>m2+2m</td><td></td><td></td></tr><tr><td>Apply α</td><td>md+m</td><td>d</td><td rowspan="3">(8m+2)d+2m2+4m</td><td rowspan="3">34d</td></tr><tr><td>Apply β</td><td>d+m</td><td>md</td></tr><tr><td>Apply Al</td><td>md+m2</td><td>md</td></tr><tr><td>Residual Merge</td><td>2md</td><td>md</td><td></td></tr><tr><td rowspan="4">AttnRes</td><td>Full</td><td>Phase 1 (amortized)</td><td>(N −1)d</td><td>d</td><td rowspan="2">(S+N)d 24d</td></tr><tr><td rowspan="2"></td><td>Phase 2</td><td>(S−1)d</td><td>d</td></tr><tr><td>Phase 1 (amortized)</td><td></td><td>d</td><td rowspan="2">(N +5) d 5.5d</td></tr><tr><td>Block</td><td>Phase 2</td><td>$\rac$</td><td>d</td></tr></table>

内存高效预填充。在预填充过程中存储块表示需要 $N \cdot T \cdot d$ 个元素，对于一个具有 8 个块的 128K 词元序列，这会消耗 $1 5 \mathrm { G B }$ 的内存。我们通过在 $P$ 个张量并行设备上沿序列维度对这些表示进行分片来缓解这一问题，从而允许第一阶段在本地序列上独立执行。此方法最大限度地减少了每个设备的内存占用，将 128K 上下文示例的内存从 15 GB 降低到大约 $1 . 9 \mathrm { G B }$。结合分块预填充（例如，16K 块大小），每个设备的额外开销进一步减少到 $0 . 3 \mathrm { G B }$ 以内。

# 5 实验

Aricue 详细信息。我们的架构与 Kimi 线性 [69] 相关，混合专家 (Mo) 转换遵循 Moonlight [28] / DeepSeek-V3 [9] 设计，交错了 Kimi Delta 注意力 (KDA) 和多头线性层：olbyMeye。AR 的实例和 MLP 结构保持不变。AttnRes 仅引入一个 RMSNorm 和一个伪查询向量 ${ \pmb w } _ { l } \in \mathbb { R } ^ { d }$，初始化为零。这确保初始注意力权重 $\alpha _ { i \to l }$ 在源层之间是均匀的，从而减少了 At。

# 5.1 扩展规律

Weefiveoel 是 Tableand tra treevrnts 每个 izPreor basle ulAttR,anB AttnRes，约有 8 个模块。它们使用 8192 词元的上下文窗口和余弦学习率调度进行训练。根据标准实践，我们拟合形式为 ${ \mathcal { L } } = A \times C ^ { - \alpha }$ 的幂律曲线 [22, 15]，其中 $\mathcal { L }$ 是验证损失，$C$ 是以 PFLOP/s-天为单位的计算量。轻微调试。4 的 Bai 表示 $\mathcal { L } = 1 . 8 9 1 \times C ^ { - 0 . 0 5 7 }$，而 Block AtnRes 拟合为 $\mathcal { L } = 1 . 8 7 \bar { 0 } \times \bar { C } ^ { - 0 . 0 5 8 }$，Full AttnRes 拟合为 $\mathcal { L } = 1 . 8 6 5 \times C ^ { - 0 . 0 5 7 }$。

Table 2: Baseline vs Block AttnRes ( $N = 8$ ) vs Full AttnRes vs mHC(-lite) [64]: Model configurations, Hyperparameters, and Validation Loss.   

<table><tr><td rowspan="2"># Act. Params†</td><td rowspan="2">Tokens</td><td rowspan="2">Lb</td><td rowspan="2">H</td><td rowspan="2">dmodel</td><td rowspan="2">dff</td><td rowspan="2">br</td><td rowspan="2">batch size‡</td><td colspan="4">Val. Loss</td></tr><tr><td>Baseline</td><td>Block AttnRes</td><td>Full AttnRes</td><td>mHC(-lite)</td></tr><tr><td>194M</td><td>38.7B</td><td>12</td><td>12</td><td>896</td><td>400</td><td>2.99 × 10−3</td><td>192</td><td>1.931</td><td>1.909</td><td>1.899</td><td>1.906</td></tr><tr><td>241M</td><td>45.4B</td><td>13</td><td>13</td><td>960</td><td>432</td><td>2.80 × 10−3</td><td>256</td><td>1.895</td><td>1.875</td><td>1.874</td><td>1.869</td></tr><tr><td>296M</td><td>62.1B</td><td>14</td><td>14</td><td>1024</td><td>464</td><td>2.50 × 10-3</td><td>320</td><td>1.829</td><td>1.809</td><td>1.804</td><td>1.807</td></tr><tr><td>436M</td><td>87.9B</td><td>16</td><td>16</td><td>1168</td><td>528</td><td>2.20 × 10-3</td><td>384</td><td>1.766</td><td>1.746</td><td>1.737</td><td>1.747</td></tr><tr><td>528M</td><td>119.0B</td><td>17</td><td>17</td><td>1264</td><td>560</td><td>2.02 × 10−3</td><td>432</td><td>1.719</td><td>1.693</td><td>1.692</td><td>1.694</td></tr></table>

† 表示我们 MoE 模型中激活参数的数量，不包括嵌入层。‡ 所有模型均以 8192 的上下文长度进行训练。∗ $L _ { b } = L / 2$ 表示 Transformer 块的数量。

![](images/4.jpg)  
scales. Block AttnRes closely tracks Full AttnRes, recovering most of the gain at the largest scale.

PFLOP/s-天，Block AttnRes达到1.692，而基线为1.714，相当于$1.25 \times$的计算优势。T u Blt .00 W mH(-lite) [64]在表中或参考文献中。Full AttnRes的性能优于mHC，而Block AttnRes在每层的内存I/O方面与之相当：$5.5 d$对$mHC$的$34 d$，其中$m{= }4$个流（表1）。

# 5.2 主要结果

Trairci模型使用了Kimi Liner架构：该模型基于Block Attention Res结构，每个块有6层，生成锁定和词元嵌入，总深度达到10个深度可分离卷积源。我们使用一个4-token上下文窗口，采用Muon优化器，并使用WSD（Warmup Stable Decay）学习率调度，基于1万亿个词元进行训练，然后进入一个中期训练阶段，使用约400亿个高质量词元，遵循Moonlight的退火方案。同时，我们探讨了混合KDA/MLA注意力机制，其中MLA在没有位置编码（NoPE）的情况下运行，扩展上下文不需要像YaRN或注意力温度重标定等修改。

![](images/5.jpg)  
magnitude at the end of training. (c) Each transformer block's gradient magnitude.

训练动态。我们在图5中比较了我们的最终基线模型和块注意力模型的训练动态，使用了超过1万亿个标记。验证损失方面，AtRes在整个训练过程中始终实现了较低的验证损失，并且在衰减阶段的差距逐渐缩小，最终收益显著较低的损失。 输出幅度：基线模型受到预归一化稀释问题的影响，当隐藏状态幅度随着深度单调增长时，更深的层被迫学习更大的输出。而固定尺度的归一化在块边界处重置了累积，产生了有限的周期性模式。梯度幅度：当所有残差权重固定为1时，基线模型无法调节梯度幅度，导致均匀的梯度分布。

<table><tr><td colspan="2"></td><td>Baseline</td><td>AttnRes</td></tr><tr><td rowspan="7">General</td><td>MMLU</td><td>73.5</td><td>74.6</td></tr><tr><td>MMLU-Pro</td><td>52.2</td><td>52.2</td></tr><tr><td>GPQA-Diamond</td><td>36.9</td><td>44.4</td></tr><tr><td>BBH</td><td>76.3</td><td>78.0</td></tr><tr><td>ARC-Challenge</td><td>64.6</td><td>65.7</td></tr><tr><td>HellaSwag</td><td>83.2</td><td>83.4</td></tr><tr><td>TriviaQA</td><td>69.9</td><td>71.8</td></tr><tr><td rowspan="6">Math &amp; Code</td><td>GSM8K</td><td>81.7</td><td>82.4</td></tr><tr><td>MGSM</td><td>64.9</td><td>66.1</td></tr><tr><td>Math</td><td>53.5</td><td>57.1</td></tr><tr><td>CMath</td><td>84.7</td><td>85.1</td></tr><tr><td>HumanEval</td><td>59.1</td><td>62.2</td></tr><tr><td>MBPP</td><td>72.0</td><td>73.9</td></tr><tr><td rowspan="2">Chinese</td><td>CMMLU</td><td>82.0</td><td>82.9</td></tr><tr><td>C-Eval</td><td>79.6</td><td>82.5</td></tr></table>

下游性能。根据 Kimi Linear [69] 的评估协议，我们对两个模型在三个领域进行了评估（表 3）：

Table 4: Ablation on key components of AttnRes (16-layer model).   

<table><tr><td>Variant</td><td>Loss</td></tr><tr><td>Baseline (PreNorm)</td><td>1.766</td></tr><tr><td>DenseFormer [36]</td><td>1.767</td></tr><tr><td>mHC [59]</td><td>1.747</td></tr><tr><td>AttnRes Full</td><td>1.737</td></tr><tr><td>w/ input-dependent query</td><td>1.731</td></tr><tr><td>w/ input-independent mixing</td><td>1.749</td></tr><tr><td>w/ sigmoid</td><td>1.741</td></tr><tr><td>w/o RMSNorm</td><td>1.743</td></tr><tr><td>SWA (W = 1 + 8)</td><td>1.764</td></tr><tr><td>Block (S = 4)</td><td>1.746</td></tr><tr><td>w/ multihead (H = 16)</td><td>1.752</td></tr><tr><td>w/o RMSNorm</td><td>1.750</td></tr></table>

![](images/6.jpg)  

Figure 6: Effect of block size on validation loss (16-layer model).

• 语言理解与推理：MMLU [13]，MMLU-Pro Hard [55]，GPQA-Diamond [41]，BBH [48]，ARC-Challenge [6]，HellaSwag [65]，和TriviaQA [21]。推理（代码和数学）：GSM8K [7]，MGSM [4]，Math [25]，CMath [14]，HumanEval [5]，和MBPP [1]。• 中文语言理解：CMMLU [26] 和 C-Eval [19]。如表所示，Block AttRes 在所有基准测试中匹配或超过了基线。在多步骤推理任务中表现特别明显，例如 GPQA-Diamond $( + 7 . 5 )$ 和 Minerva Math $( + 3 . 6 )$，以及代码生成任务如 HumanEval $( + 3 . 1 )$，同时以知识为导向的基准测试如 MMLU $( + 1 . 1 )$ 和 TriviaQA $( + 1 . 9 )$ 也显示出稳固的提升。这一模式与假设一致，即改进深度信息流有利于组合任务，其中后续层能够选择性地检索并构建更精确的表示。

# 5.3 消融研究 对表中的16头模型进行消融研究，以验证关键设计选择。所有模型共享相同的超参数和计算预算。

与之前的方法进行比较。我们将 AttnRes 与 PreNorm 基准（损失 1.766）以及两种代表性的方法进行比较，这些方法泛化了残差连接。DenseFormer [36] 使每一层都能访问所有先前的层，突显了输入依赖加权的重要性。mHC [59] 通过 $m$ 个并行系列引入输入依赖。AttnRes 通过软最大注意力选择信息：Full AttRes 达到 1.737，BlockAttnRes 达到 1.746，均优于这两种方法，同时每层仅使用一个查询向量。跨层访问。我们评估三种不同的跨层访问方法。全局注意力允许在时间-深度对偶 $(S = 3)$ 的基础上，针对所有先前层应用注意力，并实现最低损失（1.737）。降低其内存成本的一种简单方法是滑动窗口聚合（SWA），该方法仅保留最近的 $W = 8$ 层，表明有选择地访问较远层比关注许多近层更为重要。Block AttnRes 提供了更好的权衡：在块大小 $S = 4$ 的情况下，损失达到 1.746，同时保持每层的内存开销恒定。图 6 显示了 $S$ 在从 $S = 1$（即 Full AttnRes）到日益粗糙的分组的整个范围内的变化。随着 $S$ 的增加，损失优雅下降，$S = 2, 4, 8$ 的损失均接近 1.746，而更大的块（$S = 16, 32$）则逐渐接近基线。在实际操作中，我们将块的数量固定为约 8 以提高基础设施效率 $(S = 4)$。随着未来硬件的改进，性能有望得到改善。

![](images/7.jpg)  
gureArchitecture sweep under fixed coute $( \approx 6 . 5 \times 1 0 ^ { 1 9 } \ \mathrm { F L O P s , \approx 2 . 3 \times 1 0 ^ { 8 } }$ active parameters). Each cell reports validation loss for a $( d _ { \mathrm { m o d e l } } / L _ { b }$ , $H / L _ { b } )$ configuration, where $L _ { b } = L / 2$ is the number of Transformer blocks; the star marks the optimum.

组件设计。我们进一步剥离了注意力机制的各个组件：即 tk qn 隐藏状态。这进一步将损失降低到1.731，但在每层引入了 $d \times d$ 的投影，并在解码过程中需要顺序内存访问，因此我们默认使用学习到的查询。• 输入无关混合。我们移除了查询和键，取而代之的是可学习的、输入无关的标量，用于权衡先前的层，这导致性能下降（1.749 对比 1.737）。Repli Wtho 竞争归一化，强迫在源之间进行更敏锐的选择。• 多头注意力。我们在 Block AttnRes 上测试每头深度聚合 $H { = } 1 6$，允许不同的通道 s 和 t 的差异化。这降低了性能（0.1.4），但该头深度在键上应用了 RMSNorm。移除 RMSNorm 会导致 Full AttnRes（1.743）和 Block AttnRes（1.750）的性能下降。对于 Ful R ly，较大的幅度差异；RMSNorm 防止这些差异影响注意力权重。

# 5.4 分析

# 5.4.1 最优架构

为了理解 AtnRes 如何重新塑造最优架构扩展，我们在固定的计算和参数预算下进行了一项受控的容量重新分配研究。我们主要的问题是 AttRes 是否改变了所需的深度调节。基于内部经验观察，我们固定了每个专家的 MLP 扩展比率 $( d _ { \mathrm { f f } } / d _ { \mathrm { m o d e l } } \overset { \cdot } { \approx } \overset { \cdot } { 0 . 4 5 } )$。我们进一步固定总的训练计算量 $( \mathrm { F L O P s \approx 6 . 5 \times 1 0 ^ { 1 9 } } )$ 和活跃参数 $( \approx 2 . 3 \times 1 0 ^ { 8 } )$，确保在这个约束预算下，任何分配的纯结构都会保持可行。在此限制预算下，我们在一个 $5 \times 5$ 网格上枚举了 25 种配置，覆盖 $d _ { \mathrm { m o d e l } } / L _ { b } \stackrel { \cdot } { \in } \{ 1 5 , 3 0 , 4 5 , 6 0 , 7 5 \}$ 和 $H / L _ { b } \in \{ 0 . 3 , 0 . 4 , 0 . \bar { 5 } , 0 . 6 , 0 . 7 \}$，其中 $L _ { b } = L / 2$ 是 Transformer 层的数量，$H$ 是注意力头的数量。结果如图 7 所示。

这两个热图展示了一个共同的模式：随着 $d_{ \mathrm{model} } / L_{ b }$ 的增大和 $H / L_{ b }$ 的减小，损失降低，并且两种方法在 $H / L_{ b } \approx 0.3$ 时达到了最优解。尽管存在这一共同趋势，AttnRes 在每个 $0$ 中实现的损失均低于基线，其中其最低损失出现在 $d_{ \mathrm{model} } / L_{ b } \approx 60$ （1.847），而 AttnRes 将其转移至 $d_{ \mathrm{model} } / L_{ b } \approx 45$ （1.802）。在固定参数预算下，较低的 $d_{ \mathrm{model} } / L_{ b }$ 对应于一个更深、更窄的网络，这表明 AttnRes 可以有效利用该架构进行补偿，这与深层模型的增加高效性相辅相成，从而使得参考文献 [39] 的量化状态纳入架构选择中，考虑推理成本。

![](images/8.jpg)  
, attention $N = 8$ recovers the essential structure with sharper, more decisive weight distributions.

# 5.4.2 分析学习到的注意力残差模式

我们在图8中可视化了16头模型（见表2）中学习到的权重 $\alpha _ { i \to l }$，包括全连接和块状 $\scriptstyle \mathbf { N } = 8 $ 的AttRe。每层的注意力模式显示了在MLP层的行列（列），并单独展示了预注意力层和预MLP层。我们强调了三个关键观察点： • 保持局部性。每一层对其直接前驱的关注最为强烈，但在非对角线的选择性连接中，第四层注意到早期的输入，表明学习到的跳跃连接超越了标准的残差路径。 • 层的专业化。嵌入 $h _ { 1 }$ 在整个过程中保持了显著的权重，特别是在预注意力层中。注意力路由信息的一致性与跨层和局部操作的MLP中具有合理的感受野相吻合。 • 块状AttnRes保持结构。对角主导性、嵌入持续性和层专业化都表明块状结构在保持关键信息通道的同时降低了复杂性。T（经过训练后固定）或依赖输入的（动态）。来源：早期表示层 $l$ 可以访问的信息。为了清晰起见，大多数公式省略了归一化。

<table><tr><td>Method</td><td>Update rule</td><td>Weight</td><td>Source</td></tr><tr><td colspan="4">Single-state recurrence: layer l receives only hl−1</td></tr><tr><td>Residual [12]</td><td>hl = hl−1 + fl−1(hl−1)</td><td>Fixed</td><td>hl-1</td></tr><tr><td>ReZero [2]</td><td>hl = hl−1 + αl · fl−1(hl−1)</td><td>Static</td><td>hl-1</td></tr><tr><td>LayerScale [50]</td><td>hl = hl−1 + diag(λl) · fl−1(hl−1)</td><td>Static</td><td>hl-1</td></tr><tr><td>Highway [45]</td><td>hl = (1−gl)  hl−1 + gl  fl−1(hl−1)</td><td>Dynamic</td><td>hl-1</td></tr><tr><td>DeepNorm [54]</td><td>hl = Norm(α hl−1 + fl−1(hl−1))</td><td>Fixed</td><td>hl-1</td></tr><tr><td>KEEL [4]</td><td>hl = Norm(α hl−1 + fl−1(Norm(hl−1)))</td><td>Fixed</td><td>hl-1</td></tr><tr><td colspan="4">Multi-state recurrence: layer l receives m streams</td></tr><tr><td>SiameseNorm [27]</td><td>h1=Norm(h1−1+yl−1); h2=h−1+yl−1</td><td>Fixed</td><td>2 streams</td></tr><tr><td>HC/mHC [72, 59]</td><td>Hl = Hl−1Al + fl−1(Hl−1αl−1) βT−1</td><td>Dynamic</td><td>m streams</td></tr><tr><td>DDL [67]</td><td>Hl = (I−βlklkT )Hl−1 + βlklvτ</td><td>Dynamic</td><td>dv streams</td></tr><tr><td colspan="4">Cross-layer access: layer l can access individual earlier-layer outputs</td></tr><tr><td>DenseNet [17]</td><td>hl = ConvPool([h1; f1(h1); . . .; fl−1(hl−1)])</td><td>Static</td><td>[h1, . . . , hhl−1]</td></tr><tr><td>DenseFormer [36]</td><td>hl = α0→l h1 + ∑i=1 αi→ fi(hi)</td><td>Static</td><td>[h1, . . . , hl−1]</td></tr><tr><td>MRLA [10]</td><td>hl = ∑ i=1 σ(ConvPool(f−1(hl−1))T σ(ConvPool(fi(hi)) Conv(fi(hi))</td><td>Dynamic</td><td>[h1, . . . hl−1]</td></tr><tr><td>AttnRes (ours)</td><td>Full2 hl ∝ ∑=0 φ(wl, ki) vi</td><td></td><td>Dynamic</td></tr><tr><td>Block3</td><td>hl ∝ ∑ n−1 φ(wl, ki) vi + φ(ωl, kn) vj</td><td>Dynamic</td><td>[h1,...,hl−1] [bo, . . . , bn−1, bn]</td></tr></table>

1ConvPool：先进行池化操作再进行卷积（通道投影）。$^ { 2 } \phi ( { \pmb q } , { \pmb k } ) = \overset { \cdot } { \exp } \left( { \pmb q } ^ { \top } \mathrm { \hat { R M S N o r m } } ( { \pmb k } ) \right)$；$\mathbf { k } _ { i } = \mathbf { v } _ { i }$ ${ \pmb v } _ { 0 } = { \pmb h } _ { 1 }$ , ${ \pmb v } _ { i \geq 1 } = f _ { i } ( { \pmb h } _ { i } )$ 对所有来源进行联合归一化的 softmax。3 同样的 $\phi$ 和正规化与完整情况相同；$\pmb { v } _ { i } = \pmb { b } _ { i } , \ \pmb { v } _ { n } ^ { j } = \pmb { b } _ { n } ^ { j }$。

# 6 讨论

# 6.1 序列-深度二重性

残差连接通过固定递归在深度上传播信息，形式为 $h _ { l } = h _ { l - 1 } + f _ { l - 1 } ( h _ { l - 1 } )$，类似于 RNNs 将每一个递归步骤视为梯度下降中的自我监督学习。

$$
\mathbf { W } _ { t } = \mathbf { W } _ { t - 1 } - \eta \nabla \ell \big ( \mathbf { W } _ { t - 1 } ; \mathbf { \em x } _ { t } \big ) ,
$$

在慢速网络中，参数化 $\ell$，状态 $W$ 每个词元更新一次。当 $f$ 是线性的，这简化为传统线性注意力 $\begin{array} { r } { \bar { \mathbf { S } } _ { t } = \mathbf { S } _ { t - 1 } + k _ { t } \pmb { v } _ { t } ^ { \top } } \end{array}$。标准残差在深度上展现出相同的加法形式，其中 $h _ { l }$ 作为状态，每一层 $f _ { l }$ 作为一个“梯度步骤”。Ase y []，thiali 扩展 rihevrnts Tab.Datependet 与快捷网络 [45] 对应于深度方面；delta 规则 [42, 62, 69] 对应于 DDL [67]；而 MRLA [10] 与 GA' [63] 的注意力机制相结合。该方法能够在更新过程中保持稳定性，尽管在实际应用中会遇到挑战。

# 6.2 残差连接作为结构化矩阵

上述残差变体可以视为对前一层输出的加权聚合。我们通过深度混合矩阵 $\mathbf{M} \in \mathbb{R}^{L \times L}$ 正式化这一点，其中 $\mathbf{M}_{il}$ 是层 $l$ 分配给层 $i$ 输出的权重。这些变体在这些权重的产生方式上有所不同（固定、学习或输入依赖），以及 $\mathbf{M}$ 是受限于低秩还是允许稠密。$\mathbf{M}$ 的半可分秩 [8] 为比较它们提供了统一的视角。具体而言，层 $l$ 的输出为 $\begin{array}{r} \pmb{h}_{l} = \sum_{i=0}^{l-1} \mathbf{M}_{il} \pmb{v}_{i} \end{array}$，其中 $\pmb{v}_{0} = \pmb{h}_{1}$（嵌入），并且对于 $i \geq 1$，有 $\pmb{v}_{i} = f_{i}(\pmb{h}_{i})$。图示化 $\mathbf{M}$ 代表了各方法的不同，我们将在下文中逐一推导。 (m)HC

![](images/9.jpg)  
Highway

块级注意力残差网络

![](images/10.jpg)  

Figure 9: Depth mixing matrices $\mathbf { M }$ for four residual variants ( $L { = } 4$ ; Block AttnRes uses block size $S { = } 2$ . Highway is shown with scalar gates for clarity. AttnRes panels show unnormalized $\phi$ scores; background colors group entries that share the same source (Full AttnRes) or the same source block (Block AttnRes).

标准残差 [12]，$h _ { l } = h _ { l - 1 } + f _ { l - 1 } ( h _ { l - 1 } )$ 展开得到 $\begin{array} { r } { \pmb { h } _ { l } = \sum _ { i = 0 } ^ { l - 1 } \pmb { v } _ { i } } \end{array}$，因此 $\mathbf { M } _ { i \to l } = 1$ 对于所有 $i < l$，且 $M$ 是一个全为1的下三角矩阵：

$$
{ \left[ \begin{array} { l } { h _ { 1 } } \\ { h _ { 2 } } \\ { \vdots } \\ { h _ { L } } \end{array} \right] } = { \left[ \begin{array} { l l l l } { 1 } & { } & { } & { } \\ { 1 } & { 1 } & { } & { } \\ { \vdots } & { \vdots } & { \ddots } & { } \\ { 1 } & { 1 } & { \cdots } & { 1 } \end{array} \right] } { \left[ \begin{array} { l } { v _ { 0 } } \\ { v _ { 1 } } \\ { \vdots } \\ { v _ { L - 1 } } \end{array} \right] }
$$

高速通道 [45]，${ \pmb h } _ { l } = ( 1 { - } g _ { l } ) { \pmb h } _ { l - 1 } + g _ { l } f _ { l - 1 } ( { \pmb h } _ { l - 1 } )$（为清晰起见，此处使用标量门；逐元素的 $\begin{array} { r } { \gamma _ { i l } ^ { \times } : = \prod _ { j = i + 1 } ^ { l } ( 1 - g _ { j } ) } \end{array}$，权重为 $\mathbf { M } _ { 0 l } = \gamma _ { 1 l } ^ { \times }$ 用于嵌入，$\mathbf { M } _ { i l } = g _ { i + 1 } \gamma _ { i + 1 l } ^ { \times }$ 对于 $i \geq 1$ 稀疏。通过构造使高速通道成为一种无软最大函数的深度逐层分裂注意力实例 [49]。

(m)HC [72, 59] 维护 $m$ 个并行流 $\mathbf { H } _ { l } \in \mathbb { R } ^ { d \times m }$，通过以下方式进行更新，其中 $\mathbf { A } _ { l } \in \mathbb { R } ^ { m \times m }$ 是一个学习的转移矩阵，$\pmb { \alpha } _ { l - 1 } \in \mathbb { R } ^ { m }$ 将混合项融入到单一的 $f _ { l - 1 }$，而 $\beta _ { l - 1 } \in \mathbb { R } ^ { m }$ 则将输出重新分配回各个流。展开递归关系可得有效权重，其中 $\begin{array} { r } { \mathbf { A } _ { i j } ^ { \times } : = \prod _ { k = i + 1 } ^ { j } \mathbf { A } _ { k } } \end{array}$。$m \times m$ 的转移使得每个 ${ \bf A } _ { l }$ 成为双重随机的，从而稳定了跨深度的累积乘积。

$$
\mathbf { H } _ { l } = \mathbf { H } _ { l - 1 } \mathbf { A } _ { l } + f _ { l - 1 } \big ( \mathbf { H } _ { l - 1 } \pmb { \alpha } _ { l - 1 } \big ) \beta _ { l - 1 } ^ { \top } ,
$$

$$
\mathbf { M } _ { i  l } = \beta _ { i } ^ { \top } \mathbf { A } _ { i + 1  l } ^ { \times } \mathbf { \alpha } \mathbf { \alpha } \mathbf { \alpha } _ { l } ,
$$

Full AttnRes 通过 $\phi ( \pmb { w } _ { l } , \pmb { k } _ { i } ) = \mathrm { e x p } \left( \pmb { w } _ { l } ^ { \top } \mathrm { R M S N o r m } ( \pmb { k } _ { i } ) \right)$ 计算 $\mathbf { M } _ { i l } = \alpha _ { i l }$ 并进行归一化，其中 $k _ { i } = v _ { i }$ 是输入依赖的层输出，产生一个稠密的，秩为 $L$ 的矩阵 $M$ 。Block AttnRes 将层划分为 $N$ 个块 $\boldsymbol { B } _ { 1 } , \dots , \boldsymbol { B } _ { N }$ 。对于在先前块 $B _ { n }$ 中完成的源 $i$，都共享块级的键/值 $b _ { n }$，因此对每个 $i \in \boldsymbol { B } _ { n }$ 有 $\mathbf { M } _ { i l } = \alpha _ { n l }$ 。在当前块内，每层额外的 $b _ { n } ^ { i - 1 }$ 的秩因此介于 $N$ 和 $N + S$ 之间（其中 $S$ 是块大小），在标准残差 $N { = } 1 $ 和 Full AttnRes ($N = L$) 之间进行插值。其次，它通过揭示内核 $\phi$ 的哪些属性重要，提供新的设计启示。例如，当 $\phi$ 分解为 $\phi ( \pmb q , \pmb k ) = \varphi ( \pmb q ) ^ { \top } \varphi ( \pmb k )$ 时，对某个特征映射 $\varphi$ 来说，深度注意力会崩溃为一个递归，正是上述 MRLA-GLA 和 DDL-DeltaNet 之间对应关系的结构基础。

例如，展开的 $\mathrm { ( m ) H C }$ 权重 $\mathbf { M } _ { i l } = \beta _ { i } ^ { \top } \mathbf { A } _ { i + 1 l } ^ { \times } \pmb { \alpha } _ { l }$，其中 $\alpha _ { l }$ 充当第 $l$ 层发出的查询，$\beta _ { i }$ 作为总结第 $i$ 层贡献的键，累积转换 $\mathbf { A } _ { i + 1 l } ^ { \times }$ 穿过中间层。值得注意的是，$m$ 个并行流对应于沿深度轴的状态扩展 [40, 29]，扩展 $\mathbf { \bar { A } } _ { i + 1 l } ^ { \times }$ 以实现状态 f $d$ $d \times m$ 的目标，$( \mathrm { m } ) \mathrm { H C }$ 作为深度方向的软最大注意力机制。

# 7 相关工作

归一化、缩放与深度稳定性。标准残差更新 $\pmb { h } _ { l + 1 } = \pmb { h } _ { l } + f _ { l } ( \pmb { h } _ { l } )$ [12] 在归一化位置与梯度传播之间存在根本的矛盾。PostNorm [52] 维持了有界的深度 [60]。PreNorm [34, 60] 恢复了干净的恒等路径，但引入了无界的幅度增长：由于 $\| \bar { \boldsymbol { h } } _ { l } \|$ 以 $O ( L )$ 增长，每一层的相对贡献在缩小，迫使更深层的输出产生越来越大的结果。评估深度 [7] 既包含了理想路径的累积幅度增长 [4]，也涉及归一化 [ ]、比例不变性 [ ]、或重复的规模收缩 [5]。表格展示了 PreNorm 的累积幅度增长与 PostNorm 的重复缩放收缩。

多状态复发。上述所有单状态方法仅在条件层 $l$ 上依赖于 $\boldsymbol{h}_{l-1}$，从中将各个单独的层输出扩展到多个并行流：超连接 [72] 及其稳定变种 mHC [59] 维护 $m$ 个流，并学习混合矩阵；DDL [67] 维护一个通过增量规则更新的矩阵状态，该规则采用擦除和写入机制；思源归一化 [27] 维护两个共享参数的流——一个是前归一化 (PreNorm)，一个是后归一化 (PostNorm)，以保持身份梯度和界定表示。虽然这些方法减轻了信息压缩，但它们仍然会编码中间前驱的状态；而 AttRes 是正交的，它提供了对各个早期层输出的选择性访问，同时与任何归一化或门控机制保持兼容。我们在 $\ S 6 . 2$ 中讨论了与超连接的正式联系。

CssLayr结构通过每个层的不同输出生成工作流程。该论文使用静态的DenseNet生成前序特征图；ELMo计算带有学习得到的标量权重的层表示的软最大加权和；DenseFormer和ANCRe在训练结束后为每层分配固定的学习标量系数。对于输入依赖的聚合，MUDDFormer通过一个小型多层感知机在四个解耦流中生成位置依赖的权重；MRLA对所有先前层应用逐元素的Sigmoid门控，尽管其可分离的q设计针对多目标进行了更好的优化；Valu Residual Learning仅在单一层上引入残差；LAuReL通过对前$k$个激活的低秩投影引入残差；Dreamer结合了序列注意力与深度注意力及稀疏专家。AttnRes结合了软最大归一化的输入依赖权重，并通过每层的单个$d$维伪查询选择性地访问所有先前层，同时引入了一种块结构，将成本从$\check { O (} L ^ { \frac { 5 } { 2 } } )$降低到$O ( L N )$。基于缓存的管道通信和两阶段计算策略使得Block AttnRes在规模上具有可行性且几乎没有开销。

# 结论

受到序列与深度之间对偶性的启发，我们引入了 AttnRes，它在每层将固定的均匀残差替换为层输出，跨层聚合的内存占用随着 $O ( L d )$ 增长，这在当前硬件上对大规模模型来说是不可接受的。因此，我们引入了 Block AttnRes，它将层划分为 $N$ 个 AtRhcT chBR，以降低训练开销和最小化推理开销。

# References

[1] Jacob Austin et al. Program Synthesis with Large Language Models. 2021. arXiv: 2108.07732 [cs.PL]URL: https://arxiv.org/abs/2108.07732.   
[2] Thomas Bachlechner et al. ReZero is All You Need: Fast Convergence at Large Depth. 2020. arXiv: 2003. 04887 [cs.LG].URL: https://arxiv.org/abs/2003.04887.   
[3] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. 2016. arXiv: 1409.0473 [cs .CL]. URL: https://arxiv.org/abs/1409. 0473.   
[4] Chen Chen and Lai Wei. Post-LayerNorm Is Back: Stable, ExpressivE, and Deep. 2026. arXiv: 2601. 19895 [cs.LG].URL: https://arxiv.org/abs/2601.19895.   
[5] Mark Chen et al. Evaluating Large Language Models Trained on Code. 2021. arXiv: 2107. 03374 [cs.LG]. URL: https://arxiv.org/abs/2107.03374.   
[6] Peter Clark et al. "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge". In: arXiv:1803.05457v1 (2018).   
[7] Kar Cobbe et al. Training Verifiers to Solve Math Word Problems. 2021. arXiv: 2110. 14168 [cs.LG]. URL: https://arxiv.org/abs/2110.14168.   
[8] Tri Dao and Albert Gu. "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality". In: CoRR abs/2405.21060 (2024). D0I: 10. 48550/ARXIV.2405. 21060. arXiv: 2405.21060.URL: https://doi.org/10.48550/arXiv.2405.21060.   
[9] DeepSeek-AI et al. DeepSeek-V3 Technical Report. 2025.arXiv: 2412.19437 [cs.CL]. URL: https: //arxiv. org/abs/2412.19437.   
[10] Yanwen Fang et al. Cross-Layer Retrospective Retrieving via Layer Attention. 2023. arXiv: 2302 . 03985 [cs.CV].URL: https://arxiv.org/abs/2302.03985.   
[11] Andrey Gromov et al. The Unreasonable Ineffectiveness of the Deeper Layers. 2025. arXiv: 2403 . 17887 [cs.CL].URL: https://arxiv.org/abs/2403.17887.   
[12] Kaiming He et al. Deep Residual Learning for Image Recognition. 2015. arXiv: 1512. 03385 [cs. CV]. URL: https://arxiv.org/abs/1512.03385.   
[13] Dan Hendrycks et al. Measuring Massive Multitask Language Understanding. 2021. arXiv: 2009 . 03300 [cs.CY].URL: https://arxiv.org/abs/2009.03300.   
[14] Dan Hendrycks et al. Measuring Mathematical Problem Solving With the MATH Dataset. 2021. arXiv: 2103. 03874 [cs.LG]. URL: https://arxiv.org/abs/2103.03874.   
[15] Jordan Hoffmann et al. Training Compute-Optimal Large Language Models. 2022. arXiv: 2203. 15556 [cs.CL]. URL: https://arxiv.org/abs/2203.15556.   
[16] Shendin Hu al MiniC:Unveilig thePotenial o Small Language Models with Scalable raii Strategies. 2024. arXiv: 2404.06395 [cs.CL]. URL: https://arxiv.org/abs/2404.06395.   
[17] Gao Huang et al. Densely Connected Convolutional Networks. 2018. arXiv: 1608 . 06993 [cs. CV]. URL: https://arxiv.org/abs/1608.06993.   
[18] Yanping Huang et al. "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallism". In: Advances in NeurIPS. 2019.   
[19] YuzHuang alevalmultivel mulisciplihineeevaluai suitorfndatn ode" In Advances in NeurIPS 36 (2023), pp. 6299163010.   
[20] Robert A. Jacobs et al. "Adaptive Mixtures of Local Experts". In: Neural Computation 3.1 (1991), pp. 7987. DOI: 10.1162/neco.1991.3.1.79.   
[21] Manar Joshi al. TriviaqaA large scale distanty supervisechalleng dataset or readingcomprehension" In: arXiv preprint arXiv:1705.03551 (2017).   
[22] Jared Kaplan et al. Scaling Laws for Neural Language Models. 2020. arXiv: 2001 . 08361 [cs.LG]. URL: https://arxiv.org/abs/2001.08361.   
[23] Angelos Katharopoulos et al.Transformers are RNNs:Fast Autoregressive Transformers with LinearAttention" In: Proceedings of ICML. Ed. by Hal Daumé II and Aarti Singh. PMLR, 2020, pp. 51565165. URL: https : //proceedings.mlr.press/v119/katharopoulos20a.html.   
[24] Jonas Knupp et al. Depth-Recurrent Attention Mixtures: Giving Latent Reasoning the Attention it Deserves. 026. arXiv: 2601.21582 [cs.AI].URL: https://arxiv.org/abs/2601.21582.   
[25] Aitor Lewkowycz et al. Solving Quantitative Reasoning Problems with Language Models. 2022. arXiv: 2206. 14858 [cs.CL]. URL: https://arxiv.org/abs/2206.14858. of the Association for Computational Linguistics: ACL 2024. Ed. by Lun-Wei Ku, Andre Martins, and Vivek Srikumar. Bangkok, Thailand: Association for Computational Linguistics, Aug. 2024, pp. 1126011285. DOI: 10.18653/v1/2024.findings-acl.671. URL: https://aclanthology. org/2024.findings acl.671/.   
[27] Tianyu Li et al. SiameseNorm: Breaking the Barrier to Reconciling Pre/Post-Norm. 2026. arXiv: 2602.08064 [cs.LG].URL: https://arxiv.org/abs/2602.08064.   
[28] Jingyuan Liu et al. Muon is Scalable for LLM Training. 2025. arXiv: 2502 . 16982 [cs.LG]. URL: https : //arxiv.org/abs/2502.16982.   
[29] Brian Mak and Jeffrey Flanigan. Residual Matrix Transformers: Scaling the Size of the Residual Stream. 2025. arXiv: 2506.22696 [cs.LG]. URL: https://arxiv.org/abs/2506.22696.   
[30] Gaurav Menghani, Ravi Kumar, and Sanjiv Kumar. LAuReL: Learned Augmented Residual Layer. 2025. arXiv: 2411.07501 [cs.LG].URL: https://arxiv.org/abs/2411.07501.   
[31] Maxim Milakov and Natalia Gimelshein. Online normalizer calculation for softmax. 2018. arXiv: 1805 .02867 [cs.PF].URL: https://arxiv.org/abs/1805.02867.   
[32] Tsendsuren Munkhdalai et al. "Metalearned Neural Memory". In: ArXiv abs/1907.09720 (2019). URL: https: //api.semanticscholar.org/CorpusID:198179407.   
[33] Deepak Narayanan et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. 2021. arXiv: 2104.04473 [cs. CL].URL: https://arxiv.org/abs/2104.04473.   
[34] Toan Q. Nguyen and Julian Salazar. Transformers without Tears: Improving the Normalization of Self-Attenton". In: Proceedings of IWSLT. Ed. by Jan Niehues et al. 2019. URL: https : / /aclanthoogy . org/2019.iwslt-1.17/.   
[35] OpenAI et al. GPT-4 Technical Report. 2024. arXiv: 2303.08774 [cs.CL]. URL: https://arxiv. org/abs/ 2303.08774.   
[36] Matteo Pagliardini et al. DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging. 2024. arXiv: 2402.02622 [cs.CL]. URL: https://arxiv.org/abs/2402.02622.   
[37] Bow Peng et al. "Yar: Efficient context window extension of large language models". In: arXiv prerint arXiv:2309.00071 (2023).   
[38] Matthew E. Peters et al. "Deep Contextualized Word Representations". In: Proceedings of NAACL. 2018, pp. 2227-2237. URL: https://aclanthology.org/N18-1202/.   
[39] Reiner Pope et al. Efficiently Scaling Transformer Inference. 2022. arXiv: 2211 . 05102 [cs .LG].   
[40] Zhen Qin et al. HGRN2: Gated Linear RNNs with State Expansion. 2024. arXiv: 2404 . 07904 [cs . CL].   
[41] David Rein et al. "Gpqa: A graduate-level google-proof q&a benchmark". In: First Conference on Language Modeling. 2024.   
[42] Imanol Schlag, Kazuki Irie, and Jürgen Schmihuber "Linear Tranormers Are Secretly Fast Weight Programmers". In: Proceedings of ICML. Ed. by Marina Meila and Tong Zhang. PMLR, 2021, p. 93559366. URL: https://proceedings.mlr.press/v139/schlag21a.html.   
[43] Jürge Schmidhuber. "Learning to control ast-weight memoriesAn alternative to dynami recurent networks" In: Neural Computation 4.1 (1992), pp. 131139.   
[44] Freda Shi et al. Language Models are Multilingual Chain-of-Thought Reasoners. 2022. arXiv: 2210 . 03057 [cs.CL].URL: https://arxiv.org/abs/2210.03057.   
[45] Rupesh Kumar Srivastava, Klaus Greff, and Jürgen Schmidhuber. Highway Networks. 2015. arXiv: 1505.00387 [cs.LG].URL: https://arxiv.org/abs/1505.00387.   
[46] Yu Sun et al. Learnig o (Learn at Test Time:RNNs with Expressive Hidden States". In:ArXiv abs/2407.04620 (2024).URL: https://api.semanticscholar.org/CorpusID:271039606.   
[47] Yutao Sun et al. Retentive Network: A Successor to Transformer for Large Language Models. 2023. arXiv: 2307.08621 [cs.CL].   
[48] Mirac Suzgun et al. "Challenging big-bench tasks and whether chain-of-thought can solve them. In:arXiv preprint arXiv:2210.09261 (2022).   
[49] Shawn Tan et al. "Scaling Stick-Breaking Attention:An Effcient Implementation and In-depth Study" In: Proceedings of ICLR. 2025.   
[50] Hugo Touvron et al. Going deeper with Image Transformers. 2021. arXiv: 2103. 17239 [cs.CV]. URL: https: //arxiv.org/abs/2103.17239.   
[51] Hugo Touvron et al. LLaMA: Open and Efficient Foundation Language Models. 2023. arXiv: 2302 . 13971 [cs.CL].   
[2 shis Vaswani et l. "Atteti s All you Need". In: Adva n Neur.d. y I. Guyon et l.ur Associates, Inc., 2017. URL: https://proceedings.neurips. cc/paper_files/paper/2017/file/ 3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf.   
[53] Ashish Vaswani et al. Attention is All you Need". In: Advances in NeurIPS. Ed. by I. Guyon et al.Vol. 30. Curran Associates, Inc., 2017. URL: https://proceedings.neurips. cc/paper_files/paper/2017/ file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf.   
[54] Hongyu Wang et al. DeepNet: Scaling Transformers to 1,000 Layers. 2022. arXiv: 2203.00555 [cs . CL]. URL: https://arxiv.org/abs/2203.00555.   
[55] YuoWang et al."Mmlu-proA more robust and challenging multi-ask language understanding benchmark". In: Advances in NeurIPS 37 (2024), pp. 9526695290.   
[56] Da Xiao et al. "MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections". In: Proceedings of ICML. 2025.   
[57] Guangxuan Xiao et al. "Efficient streaming language models with attention sinks". In: arXiv preprint arXiv:2309.17453 (2023).   
[58] Tian Xie. Your DeepSeek mHC Might Not Need the "m". Zhihu blog post. 2026. URL: https : / /zhuanlan. zhihu.com/p/2010852389670908320.   
[59] Zhenda Xie et al. mHC: Manifold-Constrained Hyper-Connections. 2026. arXiv: 2512.24880 [cs. CL]. URL: https://arxiv.org/abs/2512.24880.   
[60] Ruibin Xiong et al.On Layer Normalization in the TransformerArchitecture.2020.arXiv:2002.4745 [cs.LG]. URL: https://arxiv.org/abs/2002.04745.   
[61] Bowen Yang et al. Rope to Nope and Back Again: A New Hybrid Attention Strategy. 2025. arXiv: 2501.18795 [cs.CL].URL: https://arxiv.org/abs/2501.18795.   
[62] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. "Gated Delta Networks: Improving Mamba2 with Delta Rule" In: Proceedings of ICLR. 2025. URL: https://openreview.net/forum?id=r8H7xhYPwz.   
[63] Sogn Yang al. Gated Linear Attention Transormers with HardwareEfficient Trainng". I: Proceding ICML. PMLR, 2024.   
[64] Yongyi Yang and Jianyang Gao. mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations. 2026. arXiv: 2601. 05732 [cs.LG]. URL: https://arxiv.org/abs/2601.05732.   
[65] Rowan Zellers et al. "HellaSwag: Can a Machine Really Finish Your Sentence?" In: Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics. 2019.   
[66] Biao Zhang and Rico Sennrich. "Root mean square layer normalization". In: Advances in NeurIPS 32 (2019).   
[67] Yifan Zhang et al. Deep Delta Learning. 2026. arXiv: 2601. 00417 [cs.LG]. URL: https : //arxiv . org/ abs/2601.00417.   
[68] Yilang Zhang et al. ANCRe: Adaptive Neural Connection Reassignment for Efficient Depth Scaling. 2026. arXiv: 2602.09009 [cs.LG]. URL: https://arxiv.org/abs/2602.09009.   
[69] Yu Zhang et al. Kimi Linear: An Expressive, Eicient Attention Architecture. 2025.arXiv: 2510.26692 [cs.CL].   
[70] Shu Zhong et al. Understanding Transformer from the Perspective of Associative Memory. 2025. arXiv: 2505. 19488 [cs.LG]. URL: https://arxiv.org/abs/2505.19488.   
[71] Zhaco Zhou et al. "Valu Residual Learnig". In: Procdings f ACL. Ed. by Wanxiang Che et al. Vienna, Austria, 2025, pp. 2834128356. URL: https://aclanthology.org/2025.ac1-1ong. 1375/.   
[72] Defa Zhu et al. Hyper-Connections. 2025. arXiv: 2409. 19606 [cs.LG]. URL: https: //arxiv . org/abs/ 2409.19606.   
[73] Zhijian Zhuo et al. HybridNorm: Towards Stable and Efficient Transformer Training via Hybrid Normalization. 2025. arXiv: 2503.04598 [cs.CL]. URL: https://arxiv.org/abs/2503.04598.

# A Contributions

T last.

Guangyu Chen\*   
Yu Zhang\*   
Jianlin $\boldsymbol { \mathrm { S u } } ^ { * }$   
Weixin Xu   
Siyuan Pan   
Yaoyu Wang   
Yucheng Wang   
Guanduo Chen   
Bohong Yin   
Yutian Chen   
Junjie Yan   
Ming Wei   
Y. Zhang   
Fanqing Meng   
Chao Hong   
Xiaotong Xie   
Shaowei Liu   
Enzhe Lu   
Yunpeng Tai   
Yanru Chen   
Xin Men   
Haiqing Guo   
Y. Charles   
Haoyu Lu   
Lin Sui   
Jinguo Zhu   
Zaida Zhou   
Weiran He   
Weixiao Huang   
Xinran Xu   
Yuzhi Wang   
Guokun Lai   
Yulun Du   
Yuxin Wu   
Zhilin Yang   
Xinyu Zhou

# B Optimized Inference I/O for Full Attention Residuals

A nave plementaton FulAttRes scans all preceding layer utputs a every layer,  emory raales linearly with depth. As noted in $\ S 4 . 2$ , however, the pseudo-query ${ \pmb w } _ { l }$ is a learned parameter independent of both the total I/O well below the naïve bound.

Noae B the mdelrchitectuenchange and de ot replac per-ayer urs wit blocsuaris; it simply makehe amortization argument concrete.

Setup Let the model have $L$ layers and hidden dimension $d$ , partitioned into $N$ contiguous blocks of size $S = L / N$ . Inference proceeds one block at a time: Phase 1 jointly computes inter-block attention for all $S$ layers in the block against all preceding blocks, and Phase 2 walks through intra-block dependencies sequentially.

# Phase 1: Batched Inter-block Attention

Consider block $n$ with its $S$ layers. The queries $\{ w _ { l } \} _ { l \in B _ { n } }$ are all known before execution begins, so the $( n { - } 1 ) S$ preceding key-value pairs need only be read once from HBM and reused across all $S$ queries. The read cost for block $n$ is therefore

$$
\mathrm { R e a d } _ { \mathrm { i n t e r } } ^ { ( n ) } = 2 ( n - 1 ) S d ,
$$

where the factor of 2 accounts for both keys and values. Summing over all $N$ blocks and using $S N = L$ :

$$
{ \mathrm { R e a d } } _ { \mathrm { i n t e r } } = \sum _ { n = 1 } ^ { N } 2 ( n - 1 ) S d = 2 S d \cdot { \frac { N ( N - 1 ) } { 2 } } = d L ( N - 1 ) .
$$

Phase 1 also wites one $d$ $\mathrm { W r i t e } _ { \mathrm { i n t e r } } ^ { ( n ) } = S d$ per block and

$$
{ \mathrm { W r i t e } } _ { \mathrm { i n t e r } } = L d
$$

in total.

# Phase 2: Sequential Intra-block Attention

so these must be handled in order. Layer $t$ $1 \leq t \leq S$ reads $t { - } 1$ intra-block key-value pairs at a cost of $2 ( t { - } 1 ) d$ . Summing over one block:

$$
{ \mathrm { R e a d } } _ { \mathrm { i n t r a } } ^ { ( n ) } = \sum _ { t = 1 } ^ { S } 2 ( t - 1 ) d = S ( S - 1 ) d .
$$

$\mathrm { W r i t e } _ { \mathrm { i n t r a } } ^ { ( n ) } = S d$

# Total Amortized I/O per Layer

Summing both phases over all $N$ blocks:

$$
\mathrm { R e a d } _ { \mathrm { t o t a l } } = d L ( N - 1 ) + N \cdot S ( S - 1 ) d , \qquad \mathrm { W r i t e } _ { \mathrm { t o t a l } } = 2 L d .
$$

Dividing by $L$ and using $S N = L$ :

$$
\begin{array} { r l } { \mathrm { { a r } } = ( N - 1 ) d + ( S - 1 ) d = ( S + N - 2 ) d , } & { \quad \mathrm { { W r i t e ~ p e r ~ l a y e r } } = 2 d , } \\ { \quad } & { \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad } \\ & { \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad } \end{array}
$$

Batching inter-block reads thus brings per-layer I/O from $\mathcal O ( L )$ down to $\mathcal { O } ( S { + } N )$ . The schedule follows the same stays local within each block.