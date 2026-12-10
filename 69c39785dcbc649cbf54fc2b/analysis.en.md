# 1. Bibliographic Information
## 1.1. Title
The paper is titled *Attention Residuals*. Its central topic is replacing standard fixed-weight residual connections in large language models (LLMs) with attention-based dynamic aggregation of preceding layer outputs, alongside a scalable block-based variant and supporting infrastructure optimizations for practical large-scale training and inference.
## 1.2. Authors
The work is produced by the **Kimi Team (Moonshot AI)**, the industrial research group behind the Kimi LLM product line, with extensive expertise in large-scale LLM architecture design, training optimization, and deployment. The full author list (included in Appendix A of the paper) consists of researchers and engineers across Moonshot AI's model development, systems, and evaluation teams.
## 1.3. Journal/Conference
As of the provided publication date, the paper is released as a preprint on arXiv, and has not yet been formally published in a peer-reviewed conference or journal.
## 1.4. Publication Year
The paper was published on March 16, 2026 (UTC).
## 1.5. Abstract
The paper addresses the PreNorm residual dilution problem: standard PreNorm residual connections in LLMs use fixed unit weights to accumulate all prior layer outputs, leading to linear growth of hidden state magnitudes with depth and progressive dilution of individual layer contributions. The core proposed method is **Attention Residuals (AttnRes)**, which replaces fixed accumulation with softmax attention over preceding layer outputs, enabling each layer to selectively aggregate earlier representations with learned, input-dependent weights. To reduce prohibitive memory and communication overhead for large models, the authors introduce **Block AttnRes**, which partitions layers into blocks and applies attention only over block-level representations, cutting memory footprint from $O(Ld)$ to $O(Nd)$ (where $L$ is total layers, $N$ is number of blocks) while preserving most performance gains of full AttnRes. Combined with cache-based pipeline communication for training and a two-phase computation strategy for inference, Block AttnRes is a practical drop-in replacement for standard residuals with <4% training overhead and <2% inference latency overhead. Scaling law experiments confirm consistent improvements across model sizes, with Block AttnRes delivering equivalent performance to a baseline trained with 1.25x more compute. When integrated into the 48B/3B activated Kimi Linear MoE architecture pre-trained on 1.4T tokens, AttnRes mitigates PreNorm dilution, produces more uniform hidden state magnitudes and gradient distributions across depth, and improves performance across all evaluated downstream tasks.
## 1.6. Original Source Link
- Abstract page: https://arxiv.org/abs/2603.15031
- PDF link: https://arxiv.org/pdf/2603.15031v1
- Publication status: Preprint

# 2. Executive Summary
## 2.1. Background & Motivation
### Core Problem
The standard PreNorm residual connection, the de facto building block of modern LLMs, suffers from two critical limitations:
1. **PreNorm Dilution**: Fixed uniform summation of all prior layer outputs causes hidden state magnitudes to grow linearly with depth $O(L)$, so the relative contribution of each individual layer shrinks progressively, making deep layers redundant and hurting model performance.
2. **Information Compression**: Prior residual variants (including Highway networks, DeepNorm, and mHC) only condition on the immediate previous hidden state, which compresses all earlier layer outputs into a single vector, eliminating the ability to selectively retrieve information from distant earlier layers.

### Importance of the Problem
As LLMs scale to greater depths to increase capacity, PreNorm dilution becomes a major bottleneck, especially for compositional reasoning tasks that require preserving and accessing early input information across many layers. Prior solutions only partially mitigate magnitude growth without enabling flexible cross-layer information retrieval.

### Innovative Idea
The authors identify a formal duality between the sequence dimension (where RNNs were replaced by attention to enable direct access to all prior tokens) and the depth dimension (where residual connections act like RNN recurrence compressing all prior layer outputs into a single state). They propose applying softmax attention over the depth dimension to let each layer directly attend to all preceding layer outputs with input-dependent weights, solving both dilution and compression problems.
## 2.2. Main Contributions / Findings
The paper makes three core contributions:
1. **Novel Residual Mechanism**: Propose Full Attention Residuals (AttnRes) and its scalable variant Block AttnRes. Through structured matrix analysis, the authors show standard residuals correspond to depth-wise linear attention, while AttnRes implements depth-wise softmax attention. Block AttnRes reduces memory/communication overhead from $O(Ld)$ to $O(Nd)$ while retaining ~95% of Full AttnRes performance.
2. **Practical Infrastructure Optimizations**: Develop cache-based pipeline communication for distributed training and a two-phase computation strategy for inference, making Block AttnRes a drop-in replacement for standard residuals with <4% end-to-end training overhead and <2% inference latency overhead on typical workloads.
3. **Comprehensive Empirical Validation**: Scaling law experiments across 5 model sizes show consistent performance gains, with Block AttnRes delivering equivalent performance to a baseline with 1.25x more compute. When integrated into a 48B-parameter Kimi Linear MoE model pre-trained on 1.4T tokens, Block AttnRes improves performance across all 15 evaluated downstream benchmarks, with especially large gains on multi-step reasoning tasks (e.g., +7.5 points on GPQA-Diamond, +3.6 points on MATH). AttnRes also mitigates PreNorm dilution, producing bounded hidden state magnitudes and more uniform gradient distributions across layers.

# 3. Prerequisite Knowledge & Related Work
## 3.1. Foundational Concepts
We explain all core concepts required to understand the paper for beginners:
1. **Residual Connection**: Introduced for deep computer vision models in 2015, residual connections add the input of a layer directly to its output to create a "gradient highway" that prevents gradient vanishing in deep networks. The standard update rule is:
   $$
   \boldsymbol{h}_l = \boldsymbol{h}_{l-1} + f_{l-1}(\boldsymbol{h}_{l-1})
   $$
   Where $\boldsymbol{h}_{l-1}$ is the input to layer `l-1`, $f$ is the layer transformation (self-attention or MLP in LLMs), and $\boldsymbol{h}_l$ is the input to the next layer.
2. **PreNorm vs PostNorm**: These are two common normalization placement strategies for Transformer layers:
   - **PreNorm**: Applies layer normalization *before* the layer transformation: $\boldsymbol{h}_l = \boldsymbol{h}_{l-1} + f(\text{Norm}(\boldsymbol{h}_{l-1}))$. It is the standard in modern LLMs because it stabilizes training of large models, but causes hidden state magnitudes to grow linearly with depth, leading to PreNorm dilution.
   - **PostNorm**: Applies normalization *after* the residual sum: `\boldsymbol{h}_l = \text{Norm}(\boldsymbol{h}_{l-1} + f(\boldsymbol{h}_{l-1}))`. It keeps hidden states bounded but degrades gradient flow for very deep networks.
3. **Softmax Attention**: The core mechanism of Transformers, which computes a weighted sum of value vectors based on similarity between a query and key vectors:
   $$
   \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
   $$
   Where $Q \in \mathbb{R}^{n \times d_k}$ is the query matrix, $K \in \mathbb{R}^{m \times d_k}$ is the key matrix, $V \in \mathbb{R}^{m \times d_v}$ is the value matrix, and $d_k$ is the dimension of keys. The softmax function normalizes similarity scores to weights that sum to 1.
4. **Pipeline Parallelism**: A distributed training technique for large LLMs where layers are split across multiple GPU stages. Each stage processes a chunk of the input sequence, and intermediate activations are passed between stages. It reduces per-GPU memory usage, enabling training of models with hundreds of billions of parameters.
5. **Mixture of Experts (MoE)**: A model architecture where each layer contains multiple independent "expert" sub-modules, and only a small subset of experts are activated for each input token. MoE models support very large total parameter counts with low per-token compute cost. The Kimi Linear model used in experiments is an MoE model with 48B total parameters and 3B activated parameters per token.
## 3.2. Previous Works
The paper builds on a long line of research on residual connections and deep Transformer optimization:
1. **Highway Networks (2015)**: Add learnable element-wise gates to residual connections to interpolate between the identity path and layer transformation:
   $$
   \boldsymbol{h}_l = (1 - \boldsymbol{g}_l) \odot \boldsymbol{h}_{l-1} + \boldsymbol{g}_l \odot f_{l-1}(\boldsymbol{h}_{l-1})
   $$
   Where $\boldsymbol{g}_l \in [0,1]^d$ is the learned gate vector, and $\odot$ is element-wise multiplication. However, Highway networks still only access the immediate previous hidden state, not individual earlier layer outputs.
2. **DeepNorm (2022)**: Scales the residual path by a fixed constant and uses modified normalization to enable training of Transformers up to 1000 layers. It still uses fixed weight accumulation and does not enable selective cross-layer access.
3. **Hyper-Connections (HC) / mHC (2025-2026)**: Maintain $m$ parallel hidden state streams, with learned mixing matrices to update streams and distribute layer outputs across streams. It alleviates information compression but still only conditions on the immediate previous state, not individual earlier layer outputs, and has much higher memory I/O cost than Block AttnRes.
4. **DenseFormer (2024)**: Assigns fixed learned scalar weights to each prior layer output, enabling cross-layer access but using static weights that do not adapt to different inputs.
5. **MRLA (2023)**: Applies element-wise sigmoid gating over all prior layer outputs for input-dependent aggregation, but lacks softmax normalization leading to unbounded hidden state growth, and has higher I/O overhead than AttnRes.
## 3.3. Technological Evolution
The evolution of residual connections for LLMs follows a clear trajectory:
- 2015: Residual connections are invented for computer vision, quickly adopted for NLP and Transformers to enable training of deep models.
- 2019: PreNorm becomes the standard for Transformer training as it stabilizes training of large language models.
- Early 2020s: As LLMs scale to 100+ layers, the PreNorm dilution problem is widely observed: hidden states grow linearly with depth, later layers have negligible contribution, and many deep layers are redundant.
- 2024-2025: Solutions including mHC, SiameseNorm, and DeepNorm are proposed to mitigate magnitude growth and gradient imbalance, but none enable flexible input-dependent access to individual earlier layer outputs.
- 2026: This paper proposes AttnRes, extending the attention revolution that transformed sequence modeling to the depth dimension.
## 3.4. Differentiation Analysis
Compared to prior residual mechanisms, AttnRes has three core unique advantages:
1. **Direct cross-layer access**: Unlike standard residuals, Highway, DeepNorm, and mHC which only access the immediate previous compressed hidden state, AttnRes lets each layer directly access and weight individual earlier layer outputs.
2. **Input-dependent weighting**: Unlike DenseFormer which uses fixed static weights for cross-layer aggregation, AttnRes computes input-dependent attention weights, enabling adaptive aggregation for different inputs.
3. **Practical efficiency**: Block AttnRes achieves near-Full AttnRes performance with minimal overhead (<4% training, <2% inference), making it a drop-in replacement for standard residuals in existing LLM training pipelines, unlike prior cross-layer access methods which have prohibitive cost for large-scale models.

# 4. Methodology
## 4.1. Principles
The core theoretical intuition of AttnRes is the **sequence-depth duality**:
- In sequence modeling, RNNs compress all prior token information into a single hidden state, limiting long-range information retrieval. Attention replaced RNN recurrence by letting each token directly attend to all prior tokens with dynamic weights, dramatically improving long-sequence performance.
- In depth dimension, standard residual connections compress all prior layer outputs into a single hidden state $\boldsymbol{h}_{l-1}$ for layer $l$, limiting cross-layer information retrieval. AttnRes applies the same attention paradigm over the depth dimension, letting each layer directly attend to all preceding layer outputs with input-dependent weights.
  This design solves the PreNorm dilution problem because softmax attention weights sum to 1, keeping hidden state magnitudes bounded, and enables layers to selectively retrieve useful information from earlier layers instead of summing all outputs equally.
## 4.2. Core Methodology In-depth
We follow the paper's notation strictly: for a single input token, $\boldsymbol{h}_l \in \mathbb{R}^d$ is the hidden state entering layer $l$, $l \in \{1, ..., L\}$ where $L$ is total number of layers. The token embedding is $\boldsymbol{h}_1$, and $f_l$ is the transformation (self-attention or MLP) applied by layer $l$.
### 4.2.1 Full Attention Residuals (Full AttnRes)
Instead of fixed uniform summation of prior layer outputs, Full AttnRes computes a weighted sum of all preceding outputs for each layer $l$:
$$
\boldsymbol{h}_l = \alpha_{0 \to l} \cdot \boldsymbol{h}_1 + \sum_{i=1}^{l-1} \alpha_{i \to l} \cdot f_i(\boldsymbol{h}_i)
$$
Where weights $\alpha_{i \to l}$ are normalized so $\sum_{i=0}^{l-1} \alpha_{i \to l} = 1$ to prevent hidden state growth.
Weights are computed via softmax attention using a kernel function $\phi: \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}_{\geq 0}$:
$$
\alpha_{i \to l} = \frac{\phi(\boldsymbol{q}_l, \boldsymbol{k}_i)}{\sum_{j=0}^{l-1} \phi(\boldsymbol{q}_l, \boldsymbol{k}_j)}
$$
The paper uses the following kernel with RMSNorm on keys to prevent large-magnitude layer outputs from dominating attention:
$$
\phi(\boldsymbol{q}, \boldsymbol{k}) = \exp\left(\boldsymbol{q}^\top \mathrm{RMSNorm}(\boldsymbol{k})\right)
$$
Where $\mathrm{RMSNorm}(\boldsymbol{x}) = \frac{\boldsymbol{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}}$ normalizes the input vector by its root mean square magnitude.
For each layer $l$:
- Query $\boldsymbol{q}_l = \boldsymbol{w}_l$, where $\boldsymbol{w}_l \in \mathbb{R}^d$ is a layer-specific learnable pseudo-query vector, independent of the input hidden state (this design enables later batching optimizations for inference).
- Key and value pairs for source $i$: `\boldsymbol{k}_i = \boldsymbol{v}_i = \begin{cases} \boldsymbol{h}_1 & i = 0 \\ f_i(\boldsymbol{h}_i) & 1 \leq i \leq l-1 \end{cases}`
  The final input to layer $l$ is:
$$
\boldsymbol{h}_l = \sum_{i=0}^{l-1} \alpha_{i \to l} \cdot \boldsymbol{v}_i
$$
**Overhead**: For each token, Full AttnRes has $O(L^2d)$ arithmetic cost and $O(Ld)$ memory cost to store prior layer outputs. Since LLM depth is typically <128 (far smaller than common sequence lengths of 8k+), this cost is modest for small models, but the $O(Ld)$ cross-stage communication cost under pipeline parallelism is prohibitive for large-scale models.
### 4.2.2 Block Attention Residuals (Block AttnRes)
To reduce overhead, Block AttnRes partitions $L$ layers into $N$ blocks of size $S = L/N$ (if $L$ is not divisible by $N$, the last block contains remaining layers). Layers use standard residual summation within blocks to produce a single block-level representation, and attention is applied only over the $N$ block-level representations instead of $L$ individual layer outputs, cutting memory/communication cost to $O(Nd)$.
#### Intra-Block Accumulation
Let $B_n$ be the set of layer indices in block $n$ ($n = 1, ..., N$). The block representation for block $n$ is the sum of all layer outputs in the block:
$$
\boldsymbol{b}_n = \sum_{j \in B_n} f_j(\boldsymbol{h}_j)
$$
We define $\boldsymbol{b}_n^i$ as the partial sum over the first $i$ layers in block $n$, so $\boldsymbol{b}_n = \boldsymbol{b}_n^S$. The token embedding is added as a special base block representation $\boldsymbol{b}_0 = \boldsymbol{h}_1$.
#### Inter-Block Attention
For the $i$-th layer in block $n$, the set of value vectors to attend over is:
$$
\mathbf{V} = \begin{cases} [\boldsymbol{b}_0, \boldsymbol{b}_1, ..., \boldsymbol{b}_{n-1}]^\top & i = 1 \text{ (first layer of block n)} \\ [\boldsymbol{b}_0, \boldsymbol{b}_1, ..., \boldsymbol{b}_{n-1}, \boldsymbol{b}_n^{i-1}]^\top & i \geq 2 \text{ (subsequent layers in block n)} \end{cases}
$$
Attention weights are computed using the same kernel and layer pseudo-query as Full AttnRes, with RMSNorm applied to block-level keys.
**Efficiency**: Each layer now attends over $N$ representations instead of $L$, so memory cost reduces to $O(Nd)$ and computation reduces to $O(N^2d)$. The number of blocks $N$ interpolates between two extremes: $N=L$ recovers Full AttnRes, while $N=1$ recovers standard residual connections. Empirically, $N \approx 8$ recovers ~95% of Full AttnRes performance across model scales.
The following figure illustrates the structural difference between standard residuals, Full AttnRes, and Block AttnRes:

![该图像是示意图，展示了标准残差（Standard Residuals）、完整注意力残差（Full Attention Residuals）和块级注意力残差（Block Attention Residuals）之间的结构差异。每种方法的输出处理方式不同，$AttnRes ext{ Op}( ext{α})$ 表示注意力机制的应用。](images/1.jpg)
*该图像是示意图，展示了标准残差（Standard Residuals）、完整注意力残差（Full Attention Residuals）和块级注意力残差（Block Attention Residuals）之间的结构差异。每种方法的输出处理方式不同，$AttnRes ext{ Op}( ext{α})$ 表示注意力机制的应用。*

### 4.2.3 Infrastructure Optimizations
The authors develop two key optimizations to make Block AttnRes practical for large-scale training and inference.
#### Training Optimization: Cache-Based Pipeline Communication
Under pipeline parallelism, naively transmitting all accumulated block representations at every stage transition incurs very high communication cost. The authors introduce a caching scheme:
- Each pipeline stage caches block representations from previous virtual stages, so only incremental blocks accumulated since the last transition are transmitted, not the full history of blocks.
- For an interleaved pipeline with $P$ physical stages and $V$ virtual stages, total communication cost reduces from $O((PV)^2 N_p d)$ (naive) to $O(P^2 V N_p d)$, a $V\times$ improvement that can be fully overlapped with computation during steady-state training. The backward pass uses the same caching scheme.
  This optimization reduces end-to-end training overhead to <4% compared to standard residuals. The following figure illustrates the caching mechanism:

  ![该图像是示意图，展示了多层网络中的 Attention Residuals 机制。它通过层级的表示选择性地进行聚合，相比固定加权的残差连接，采用了基于 softmax 的聚合策略以应对隐藏状态的增长。此外，图中显示了不同层级的输入及其组合方式，具体表达为 $\[b_0\] ightarrow \[b_1\] ightarrow \[b_2\] ightarrow \[b_3\]$。](images/3.jpg)
  *该图像是示意图，展示了多层网络中的 Attention Residuals 机制。它通过层级的表示选择性地进行聚合，相比固定加权的残差连接，采用了基于 softmax 的聚合策略以应对隐藏状态的增长。此外，图中显示了不同层级的输入及其组合方式，具体表达为 $[b_0] ightarrow [b_1] ightarrow [b_2] ightarrow [b_3]$。*

#### Inference Optimization: Two-Phase Computation
Since pseudo-queries are fixed learned parameters independent of input, they can be batched across layers in a block to reduce memory I/O overhead. The two-phase algorithm for block $n$ is as follows:
```
Algorithm 1: Two-phase computation for block n
Input: Pseudo queries {w_l} for l in B_n, prior block representations {b_0, ..., b_{n-1}}
/* Phase 1: Parallel inter-block attention */
1. Q ← stack of {w_l} for all l in B_n          # Shape [S, d], S = layers per block
2. K, V ← stack of {b_0, ..., b_{n-1}}          # Shape [n, d]
3. {o_l^(1), m_l^(1), e_l^(1)} for l in B_n ← ATTNWITHSTATS(Q, K, V)
   # Compute attention for all queries in parallel, return outputs, softmax max, log-sum-exp stats
/* Phase 2: Sequential intra-block attention + Online softmax merge */
4. i ← 0
5. for each layer l in B_n:
6.   if i == 0:
7.     h_l ← o_l^(1) / e_l^(1)  # Only inter-block attention for first layer in block
8.   else:
9.     o_l^(2), m_l^(2), e_l^(2) ← ATTNWITHSTATS(w_l, b_n^(i-1), b_n^(i-1))
       # Attention over intra-block partial sum
10.    m_l ← max(m_l^(1), m_l^(2))
11.    h_l ← [e^(m_l^(1)-m_l) * e_l^(1) * o_l^(1) + e^(m_l^(2)-m_l) * e_l^(2) * o_l^(2)] 
       / [e^(m_l^(1)-m_l) * e_l^(1) + e^(m_l^(2)-m_l) * e_l^(2)]
       # Merge inter and intra attention results using online softmax
12.  end if
13.  i ← i + 1
14.  b_n^i ← b_n^(i-1) + f_l(h_l)  # Update intra-block partial sum, initialized to 0
     end for
```
This strategy amortizes memory access: Phase 1 reads prior block representations once for all $S$ layers in the block, instead of $S$ separate reads. End-to-end inference latency overhead is <2% on typical workloads.
The following figure shows PyTorch-style pseudocode for Block AttnRes implementation:

![该图像是代码示例，展示了 Block Attention Residuals 的实现方法。代码中定义了两个函数，分别用于进行块之间的注意力聚合和前向传播，涉及对输入张量的处理和残差连接的计算。过程中的主要操作包括规范化和软注意力聚合。](images/2.jpg)
*该图像是代码示例，展示了 Block Attention Residuals 的实现方法。代码中定义了两个函数，分别用于进行块之间的注意力聚合和前向传播，涉及对输入张量的处理和残差连接的计算。过程中的主要操作包括规范化和软注意力聚合。*

# 5. Experimental Setup
## 5.1. Datasets
The paper conducts two sets of experiments:
1. **Scaling Law Experiments**: 5 MoE model sizes are trained on standard large-scale general text pre-training corpora, with token counts ranging from 38.7B (smallest model) to 119B (largest model). All models use an 8192-token context window.
2. **Large-Scale Kimi Linear Experiment**: A 48B total / 3B activated parameter Kimi Linear MoE model is pre-trained on 1.4T tokens: 1T tokens of general text corpus, followed by 400B tokens of high-quality curated data. Downstream evaluation uses 15 standard widely adopted LLM benchmarks:
   - General reasoning: MMLU, MMLU-Pro, GPQA-Diamond, BBH, ARC-Challenge, HellaSwag, TriviaQA
   - Math & code: GSM8K, MGSM, MATH, CMath, HumanEval, MBPP
   - Chinese language: CMMLU, C-Eval
     All datasets are standard benchmarks with established evaluation protocols, making them valid for comparing model performance across different residual mechanisms.
## 5.2. Evaluation Metrics
The paper uses two core evaluation metrics:
### Pre-Training Validation Loss
This is the standard next-token prediction cross-entropy loss, measuring how well the model predicts the next token in a held-out validation set.
- **Conceptual Definition**: Lower loss indicates the model has learned better patterns from pre-training data, and generally correlates with better downstream performance.
- **Formula**:
  $$
  \mathcal{L} = -\frac{1}{N} \sum_{i=1}^N \log p(y_i | x_{<i})
  $$
- **Symbol Explanation**: $N$ is the total number of tokens in the validation set, $y_i$ is the i-th ground truth token, $x_{<i}$ is the preceding context of the i-th token, $p(y_i | x_{<i})$ is the model's predicted probability of the ground truth token.
### Downstream Benchmark Accuracy
For all downstream benchmarks, accuracy is the percentage of correctly answered samples (for multiple-choice tasks) or correct generations (for code/math generation tasks, pass@1 accuracy is used).
- **Conceptual Definition**: Higher accuracy indicates better task performance.
- **Formula**:
  $$
  \text{Accuracy} = \frac{\text{Number of correct predictions}}{\text{Total number of samples}} \times 100
  $$
- **Symbol Explanation**: Correct predictions are outputs that match the ground truth answer (for multiple choice) or pass all test cases (for code/math generation).
## 5.3. Baselines
All experiments use fair comparison with identical model architecture, hyperparameters, compute budget, and training data across all methods. The baselines are:
1. **PreNorm Baseline**: Standard LLM with fixed residual connections, the de facto standard for modern LLMs.
2. **DenseFormer**: Prior work with fixed static cross-layer weights, representing the state of the art in static cross-layer aggregation.
3. **mHC(-lite)**: Prior state-of-the-art residual variant with parallel hidden streams, representing the state of the art in dynamic residual mechanisms before this work.
4. **Full AttnRes**: The full version of the proposed method, serving as an upper bound for Block AttnRes performance.

# 6. Results & Analysis
## 6.1. Core Results Analysis
### Scaling Law Results
The following figure shows scaling curves of validation loss vs compute (measured in PFLOP/s-days) across model sizes:

![该图像是图表，展示了不同模型配置下的损失（Loss）与计算负载（PFLOP/s-days）的关系。图中包含三条曲线，分别代表基线（Baseline）、全注意力残差（Full AttnRes）和块注意力残差（Block AttnRes）的损失函数。其中，基线损失为 $1.891 \\times C^{-0.057}$，全注意力残差为 $1.865 \\times C^{-0.057}$，块注意力残差为 $1.870 \\times C^{-0.058}$。图中还标注了相应的损失值和标尺。](images/4.jpg)
*该图像是图表，展示了不同模型配置下的损失（Loss）与计算负载（PFLOP/s-days）的关系。图中包含三条曲线，分别代表基线（Baseline）、全注意力残差（Full AttnRes）和块注意力残差（Block AttnRes）的损失函数。其中，基线损失为 $1.891 \times C^{-0.057}$，全注意力残差为 $1.865 \times C^{-0.057}$，块注意力残差为 $1.870 \times C^{-0.058}$。图中还标注了相应的损失值和标尺。*

The baseline fits the power law $\mathcal{L} = 1.891 \times C^{-0.057}$, Block AttnRes fits $\mathcal{L} = 1.870 \times C^{-0.058}$, and Full AttnRes fits $\mathcal{L} = 1.865 \times C^{-0.057}$. At the largest compute scale (~1.8 PFLOP/s-days), Block AttnRes reaches validation loss 1.692 compared to the baseline's 1.714, equivalent to a **1.25x compute advantage**: Block AttnRes achieves the same loss as the baseline with 25% less compute. Full AttnRes performs slightly better than Block AttnRes, as expected.
The full scaling law results for all 5 model sizes are shown below:
The following are the results from Table 2 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2"># Act. Params†</th>
<th rowspan="2">Tokens</th>
<th rowspan="2">$L_b$</th>
<th rowspan="2">H</th>
<th rowspan="2">$d_{model}$</th>
<th rowspan="2">$d_{ff}$</th>
<th rowspan="2">$b_r$</th>
<th rowspan="2">batch size‡</th>
<th colspan="4">Val. Loss</th>
</tr>
<tr>
<th>Baseline</th>
<th>Block AttnRes</th>
<th>Full AttnRes</th>
<th>mHC(-lite)</th>
</tr>
</thead>
<tbody>
<tr>
<td>194M</td>
<td>38.7B</td>
<td>12</td>
<td>12</td>
<td>896</td>
<td>400</td>
<td>$2.99 \times 10^{-3}$</td>
<td>192</td>
<td>1.931</td>
<td>1.909</td>
<td>1.899</td>
<td>1.906</td>
</tr>
<tr>
<td>241M</td>
<td>45.4B</td>
<td>13</td>
<td>13</td>
<td>960</td>
<td>432</td>
<td>$2.80 \times 10^{-3}$</td>
<td>256</td>
<td>1.895</td>
<td>1.875</td>
<td>1.874</td>
<td>1.869</td>
</tr>
<tr>
<td>296M</td>
<td>62.1B</td>
<td>14</td>
<td>14</td>
<td>1024</td>
<td>464</td>
<td>$2.50 \times 10^{-3}$</td>
<td>320</td>
<td>1.829</td>
<td>1.809</td>
<td>1.804</td>
<td>1.807</td>
</tr>
<tr>
<td>436M</td>
<td>87.9B</td>
<td>16</td>
<td>16</td>
<td>1168</td>
<td>528</td>
<td>$2.20 \times 10^{-3}$</td>
<td>384</td>
<td>1.766</td>
<td>1.746</td>
<td>1.737</td>
<td>1.747</td>
</tr>
<tr>
<td>528M</td>
<td>119.0B</td>
<td>17</td>
<td>17</td>
<td>1264</td>
<td>560</td>
<td>$2.02 \times 10^{-3}$</td>
<td>432</td>
<td>1.719</td>
<td>1.693</td>
<td>1.692</td>
<td>1.694</td>
</tr>
</tbody>
</table>

† Activated parameters in MoE models, excluding embeddings. ‡ All models trained with 8192 context length. $L_b = L/2$ is number of Transformer blocks.
Block AttnRes outperforms the baseline across all model sizes, and matches or outperforms mHC(-lite) at all scales, with much lower memory I/O cost (5.5d per layer for Block AttnRes vs 34d per layer for mHC with m=4 streams).
### Large-Scale Kimi Linear 48B Results
The following figure shows training dynamics for the baseline and Block AttnRes models:

![该图像是一个图表，其中包含三个子图：(a) 验证损失，(b) 输出大小，(c) 梯度大小。图(a)展示了Baseline与Block AttnRes 方法的验证损失随步骤变化的趋势，Block AttnRes 显示出更优的表现。图(b)和图(c)分别展示了不同Transformer块索引下的输出大小和梯度大小，Block AttnRes在这两个指标上也表现较好，显示出更加稳定的特征。](images/5.jpg)
*该图像是一个图表，其中包含三个子图：(a) 验证损失，(b) 输出大小，(c) 梯度大小。图(a)展示了Baseline与Block AttnRes 方法的验证损失随步骤变化的趋势，Block AttnRes 显示出更优的表现。图(b)和图(c)分别展示了不同Transformer块索引下的输出大小和梯度大小，Block AttnRes在这两个指标上也表现较好，显示出更加稳定的特征。*

1. **Validation Loss**: Block AttnRes consistently achieves lower validation loss throughout training, with the performance gap widening during the learning rate decay phase, leading to a significantly lower final loss.
2. **Output Magnitude**: The baseline suffers from PreNorm dilution, with hidden state magnitudes growing monotonically with depth. Block AttnRes outputs have bounded periodic magnitude with no growth across depth, eliminating dilution.
3. **Gradient Magnitude**: The baseline has highly uneven gradient magnitudes across layers, while Block AttnRes has much more uniform gradient distribution across all layers, improving training stability.
   Downstream performance results are shown below:
The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th colspan="2">Task Category</th>
<th>Baseline</th>
<th>AttnRes</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="7">General</td>
<td>MMLU</td>
<td>73.5</td>
<td>74.6</td>
</tr>
<tr>
<td>MMLU-Pro</td>
<td>52.2</td>
<td>52.2</td>
</tr>
<tr>
<td>GPQA-Diamond</td>
<td>36.9</td>
<td>44.4</td>
</tr>
<tr>
<td>BBH</td>
<td>76.3</td>
<td>78.0</td>
</tr>
<tr>
<td>ARC-Challenge</td>
<td>64.6</td>
<td>65.7</td>
</tr>
<tr>
<td>HellaSwag</td>
<td>83.2</td>
<td>83.4</td>
</tr>
<tr>
<td>TriviaQA</td>
<td>69.9</td>
<td>71.8</td>
</tr>
<tr>
<td rowspan="6">Math & Code</td>
<td>GSM8K</td>
<td>81.7</td>
<td>82.4</td>
</tr>
<tr>
<td>MGSM</td>
<td>64.9</td>
<td>66.1</td>
</tr>
<tr>
<td>Math</td>
<td>53.5</td>
<td>57.1</td>
</tr>
<tr>
<td>CMath</td>
<td>84.7</td>
<td>85.1</td>
</tr>
<tr>
<td>HumanEval</td>
<td>59.1</td>
<td>62.2</td>
</tr>
<tr>
<td>MBPP</td>
<td>72.0</td>
<td>73.9</td>
</tr>
<tr>
<td rowspan="2">Chinese</td>
<td>CMMLU</td>
<td>82.0</td>
<td>82.9</td>
</tr>
<tr>
<td>C-Eval</td>
<td>79.6</td>
<td>82.5</td>
</tr>
</tbody>
</table>

Block AttnRes matches or outperforms the baseline on all 15 evaluated benchmarks. Gains are largest on multi-step reasoning tasks: +7.5 points on GPQA-Diamond, +3.6 points on MATH, +3.1 points on HumanEval, and +2.9 points on C-Eval, confirming that selective cross-layer information access benefits compositional reasoning tasks that require building on early input information.
## 6.2. Ablation Studies / Parameter Analysis
The paper conducts ablation studies on the 16-layer model to validate the effectiveness of individual components of AttnRes:
The following are the results from Table 4 of the original paper:

| Variant | Loss |
| --- | --- |
| Baseline (PreNorm) | 1.766 |
| DenseFormer [36] | 1.767 |
| mHC [59] | 1.747 |
| AttnRes Full | 1.737 |
| w/ input-dependent query | 1.731 |
| w/ input-independent mixing | 1.749 |
| w/ sigmoid | 1.741 |
| w/o RMSNorm | 1.743 |
| SWA (W = 1 + 8) | 1.764 |
| Block (S = 4) | 1.746 |
| w/ multihead (H = 16) | 1.752 |
| w/o RMSNorm (Block) | 1.750 |

Key ablation findings:
1. **Input-dependent weighting is critical**: Replacing attention with fixed input-independent mixing increases loss to 1.749, close to mHC performance, showing adaptive per-input weighting is a key source of AttnRes gains.
2. **Softmax outperforms sigmoid**: Using sigmoid instead of softmax increases loss to 1.741, as softmax normalization ensures weights sum to 1, preventing hidden state growth and stabilizing training.
3. **RMSNorm on keys is necessary**: Removing RMSNorm increases loss to 1.743 for Full AttnRes and 1.750 for Block AttnRes, as it prevents large-magnitude layer outputs from dominating attention weights.
4. **Distant layer access is important**: Sliding window aggregation (only attending to the last 8 layers) performs poorly (loss 1.764, almost baseline), showing that accessing distant earlier layers is more valuable than accessing many recent layers.
5. **Multi-head depth attention is unnecessary**: Using multi-head attention over depth increases loss to 1.752, showing a single attention head per layer is sufficient for depth-wise aggregation.
6. **Input-dependent queries improve performance**: Using a query computed from the input hidden state instead of a fixed pseudo-query reduces loss further to 1.731, but adds inference overhead, so the paper uses fixed pseudo-queries as the default for practicality.
### Block Size Ablation
The following figure shows the effect of block size $S$ on validation loss:

![Figure 6: Effect of block size on validation loss (16-layer model).](images/6.jpg)
*该图像是一个图表，展示了不同块大小 (Block size $S$) 对验证损失的影响。随着块大小的减小，Block AttnRes的验证损失逐渐降低，且在块大小为2时稳定在1.746，低于基准线（1.766）和全AttnRes（1.737）的表现。*

Loss degrades gracefully as block size increases. Block sizes of 2, 4, and 8 all achieve loss ~1.746, close to Full AttnRes performance. Larger blocks (16, 32) move towards baseline performance. The paper uses $N \approx 8$ blocks ($S = L/8$) for the best balance of performance and efficiency.
### Learned Attention Pattern Analysis
The following heatmaps show learned attention weights for Full and Block AttnRes:

![该图像是四个热力图，展示了不同层之间的权重分布。左上角是"Full AttnRes, Pre-Attn"，右上角是"Full AttnRes, Pre-MLP"；左下角是"Block AttnRes, Pre-Attn"，右下角是"Block AttnRes, Pre-MLP"。这些热力图突出了各层与来源索引或区块索引之间的关系。](images/8.jpg)
*该图像是四个热力图，展示了不同层之间的权重分布。左上角是"Full AttnRes, Pre-Attn"，右上角是"Full AttnRes, Pre-MLP"；左下角是"Block AttnRes, Pre-Attn"，右下角是"Block AttnRes, Pre-MLP"。这些热力图突出了各层与来源索引或区块索引之间的关系。*

Key observations:
1. **Preserved locality**: Each layer attends most strongly to its immediate predecessor, but also learns skip connections to distant earlier layers (e.g., layer 14 attends back to layer 2).
2. **Layer specialization**: The token embedding retains non-trivial weight across all layers, especially in pre-attention layers.
3. **Block AttnRes preserves full patterns**: The attention weight distribution of Block AttnRes is nearly identical to Full AttnRes, showing that block-level aggregation does not lose important information pathways.

# 7. Conclusion & Reflections
## 7.1. Conclusion Summary
This paper introduces Attention Residuals (AttnRes), a novel residual mechanism that replaces fixed uniform residual summation with softmax attention over the depth dimension, solving the PreNorm dilution problem by enabling input-dependent selective aggregation of earlier layer representations. The practical Block AttnRes variant reduces memory and communication overhead to $O(Nd)$ with minimal performance loss, and supporting infrastructure optimizations make it a drop-in replacement for standard residuals with <4% training overhead and <2% inference latency overhead. Experiments across model sizes show consistent performance gains equivalent to a 1.25x compute advantage, and integration into a 48B Kimi Linear MoE model improves performance across all downstream tasks, especially multi-step reasoning benchmarks, while providing more stable training dynamics with bounded hidden states and uniform gradient distributions.
## 7.2. Limitations & Future Work
The authors note the following limitations and future directions:
1. **Full AttnRes Practicality**: Full AttnRes has slightly better performance than Block AttnRes, but current distributed training infrastructure makes its $O(Ld)$ communication overhead prohibitive for very large models. Future work can explore further optimizations as interconnect bandwidth improves to make Full AttnRes practical.
2. **Input-Dependent Queries**: Input-dependent queries provide additional performance gains but add inference overhead. Future work can explore optimized implementations of input-dependent queries to unlock these gains without excessive latency.
3. **Extreme Depth Scaling**: AttnRes could enable training of much deeper models (1000+ layers) without performance degradation from PreNorm dilution, which is an important direction for future exploration.
4. **Combination with Other Residual Improvements**: AttnRes is orthogonal to other residual optimizations like mHC or SiameseNorm, and combining these methods could deliver further performance gains.
## 7.3. Personal Insights & Critique
This paper is a highly impactful work that draws a brilliant, natural parallel between the sequence and depth dimensions, extending the attention revolution that transformed sequence modeling to the depth axis. The Block AttnRes design is particularly well-engineered for industrial adoption, delivering significant performance gains with minimal practical overhead, making it immediately deployable in existing LLM training pipelines.
The large gains on multi-step reasoning tasks are especially promising, as they suggest AttnRes helps models better preserve and retrieve early input information required for complex compositional reasoning, a long-standing limitation of standard LLMs.
Potential areas for further exploration:
1. **Generalization Validation**: The paper only tests on MoE models based on the Kimi Linear architecture. Future work should validate AttnRes on standard dense Transformer architectures (e.g., LLaMA-style) to confirm its generality.
2. **Long-Context Performance**: It would be valuable to evaluate AttnRes on long-context tasks, as selective cross-layer access could improve preservation of early context information across deep layers for long sequences.
3. **Attention Pattern Interpretability**: The learned skip connections in AttnRes could be used to interpret how LLMs process information across layers, enabling better model debugging and optimization.
   Overall, this work is likely to be widely adopted in future LLM architectures, as it provides significant performance improvements with minimal cost and disruption to existing training and deployment pipelines.