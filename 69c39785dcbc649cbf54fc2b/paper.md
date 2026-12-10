# Technical Report Of ATtention Residuals

# Kimi Team https://github.com/MoonshotAI/Attention-Residuals

# ABSTRACT

Residual connections [12] with PreNorm [60] are standard in modern LLMs, yet they accumulate all layer outputs with fixed unit weights. This uniform aggregation causes uncontrolled hidden-state growth with depth, progressively diluting each layer's contribution [27]. We propose Attention Residuals (AttnRes), which replaces this fixed accumulation with softmax attention over preceding layer outputs, allowing each layer to selectively aggregate earlier representations with learned, inputdependent weights. To address the memory and communication overhead of attending over all preceding layer outputs for large-scale model training, we introduce Block AttnRes, which partitions layers into blocks and attends over block-level representations, reducing the memory footprint while preserving most of the gains of full AttnRes. Combined with cache-based pipeline communication and a two-phase computation strategy, Block AttnRes becomes a practical drop-in replacement for standard residual connections with minimal overhead. Scaling law experiments confirm that the improvement is consistent across model sizes, and ablations validate the benefit of content-dependent depth-wise selection. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on 1.4T tokens, where AttnRes mitigates PreNorm dilution, yielding more uniform output magnitudes and gradient distribution across depth, and improves downstream performance across all evaluated tasks.

![](images/1.jpg)  
are grouped into blocks, reducing memory from $O ( L d )$ to $O ( N d )$ .

# 1 Introduction

Standard residual connections [12] are the de facto building block of modern LLMs [35, 51, 9]. The update $h _ { l } =$ $h _ { l - 1 } + f _ { l - 1 } ( h _ { l - 1 } )$ is widely understood as a gradient highway that lets gradients bypass transformations via identity ma e pyoa i Uowha     p y; residuals define howinormation aggregates across depth. Unlik sequence mixing and expert routing, whic now ely lerable iput-dependent weghting [3, 0, 9, thisdepth-wis agreti mai overned by weights, with no mechanism to selectively emphasize or suppress individual layer contributions. In practice, PreNorm [60] has becoe the ominant paradigm, yet it unweighted accumulation causes hiden-state magnitudes to grow as $O ( L )$ with depth, progressively diluting each layer's relative contribution [27]. Early-layer ml  [1. Rr   al ahs [4]ul  [72] t uT paralle the hallengs thatecuret neuralnetworks (RNs)ace over he equecmenson befoett mechanism provided an alternative.

Weobserv  formal duality betwe depth-wiaccuulation and the sequential recurrence n RNNs.Bildi on this duality, we propose Attention Residuals (AttnRes), which replaces the fixed accumulation $\begin{array} { r } { \mathbf {  { h } } _ { l } = \sum _ { i } \mathbf { \bar { v } } _ { i } } \end{array}$ with $\begin{array} { r } { \pmb { h } _ { l } = \sum _ { i } \alpha _ { i  l } \mathbf { \bar { \alpha } } \pmb { \cdot v } _ { i } } \end{array}$ , where $\alpha _ { i \to l }$ are softmax attention weights computed from a single learned pseudo-query $\boldsymbol { w } _ { l } \in \mathbb { R } ^ { d }$ per layer. This lightweight mechanism enables selective, content-aware retrieval across depth with only one $d$ mal ctor peaye Inde nrins nd riebasvat a shown peorm pt- inttention;AtRe alizhemdept-otattentonc for depth the same linear-to-softmax transition that proved transformative over sequences (§6.2, \$6.1). Iu i avsut ow e el rervn o peaWeuclocAtR maintain efficiency in this regime: layers are partitioned into $N$ blocks, each reduced to a single representation via standard residuals, with cross-block attention applied only over the $N$ block-level summaries. This brings both memory and communication down to $O ( N d )$ , and together with infrastructure optimizations (§4), Block AttnRes serves as a drop-n eplent r anr eial cons i arial trai ost n lblee overhead. Scaling law experments confirm that AttnRes consistently outperforms the baseline across compute budgets, with Block AttnRes matching the loss of a baseline trained with $1 . 2 5 \times$ more compute. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on $1 . 4 \mathrm { T }$ tokens. Analysis of the reulti trainngdynamic reveals that AttRes miigates reNorm dilution, with output magnitudes emaig boundacross dept and grdient norms distrbuti moreniformly ross layers.On downstrem benchmarks, u final model improves over the baseline across all evaluated tasks.

# Contributions

•Attention Residuals. We propose AttnRes, which replaces fixed residual accumulation with learned softmax attention over depth, and its scalable variant Block AttnRes that reduces memory and communication from $O ( L d )$ to $O ( N d )$ .Through a unified structured-matrix analysis, we show that standard residuals and prior recurrence-based variants correspond to depth-wise linear attention, while AttnRes performs depth-wise softmax attention. Iruu r lWedeve s at ak BlAttR aln e  l ha n la statartco-blottn [. Theeutaveea, and the inference latency overhead is less than $2 \%$ on typical inference workloads. •Comprehensive evaluation and analysis. We validate AttnRes through scaling law experiments, component ablations, and downstream benchmarks on a 48B-parameter model pre-trained on 1.4T tokens, demonstrating conisentrveentsvandreidaleiosTraiyninaly rtevlhaAttRe migats PreNordilution yieldigbounde hiden-statemagnitudes andmoreuniform radient distrbuti coss depth.

# 2 Motivation

Notation. Consider a batch of input sequences with shape $B \times T \times d$ where $B$ is the batch size, $T$ is the sequence length, and $d$ is the hidden dimension. For clarity, we write formulas for a single token: $\boldsymbol { h } _ { l } \in \mathbb { R } ^ { d }$ denotes the hidden state entering layer $l$ , where $l \in \{ 1 , \ldots , L \}$ is the layer index and $L$ is the total number of layers. The token embedding is $\pmb { h } _ { 1 }$ The function $f _ { l }$ represents the transformation applied by layer $l$ . In Transformer models, we treat each self-attention or MLP as an individual layer.

# 2.1 Training Deep Networks via Residuals

Reual LeRal ar [12] pv  ecal   dee k s gradients to bypass transformations. Specifically, each layer updates the hidden state as:

$$
\pmb { h } _ { l } = \pmb { h } _ { l - 1 } + f _ { l - 1 } ( \pmb { h } _ { l - 1 } )
$$

Expanding this recurence, thehide sate at ayer $l$ is the sum of the embedding and all preceding layer outputs: $\begin{array} { r } { \pmb { h } _ { l } = \pmb { h } _ { 1 } + \sum _ { i = 1 } ^ { l - 1 } f _ { i } ( \pmb { h } _ { i } ) } \end{array}$   
pat o ooanaditowcan Dur back-proatnhead  epe intermediate hidden state is:

$$
{ \frac { \partial { \mathcal { L } } } { \partial \pmb { h } _ { l } } } = { \frac { \partial { \mathcal { L } } } { \partial \pmb { h } _ { L } } } \cdot \prod _ { j = l } ^ { L - 1 } \left( \mathbf { I } + { \frac { \partial f _ { j } } { \partial \pmb { h } _ { j } } } \right)
$$

Expanding this product yields I plus higher-order terms involving the layer Jacobians $\partial f _ { j } / \partial h _ { j }$ . The identity term is always preserved, providing a direct gradient path from the loss to any layer regardless of depth. GaliziRealWh efe theuni cnt he ualupte a y ye tributnuniformly, offering no mechanism toadapt the mixing across depth. Highway networks [45] relax this by introducing learned element-wise gates:

$$
\pmb { h } _ { l } = ( 1 - \pmb { g } _ { l } ) \odot \pmb { h } _ { l - 1 } + \pmb { g } _ { l } \odot f _ { l - 1 } ( \pmb { h } _ { l - 1 } )
$$

where $\mathbf {  { g } } _ { l } \in [ 0 , 1 ] ^ { d }$ interpolates between the transformation and the identity path. More generally, both are instances of a weighted recurrence $\pmb { h } _ { l } = \alpha _ { l } \cdot \pmb { h } _ { l - 1 } + \beta _ { l } \cdot \pmb { f } _ { l - 1 } ( \pmb { h } _ { l - 1 } )$ , with residual setting $\alpha _ { l } = \beta _ { l } = 1$ and Highway setting $\alpha _ { l } { = } 1 { - } g _ { l }$ , $\beta _ { l } { = } g _ { l }$ . Limitatons.Whether fixe or gate both approaches shar  fundamental constraint:eac layer can onlyacces its immediate input $\boldsymbol { h } _ { l - 1 }$ , a single compressed state that conflates all earlier layer outputs, rather than the individual i MLPh a ly i s roatao leiyverdeeeayer;nd ow Thes otivan ha ye eeaom in.

# 3 Attention Residuals: A Unified View of Time and Depth

Thebovenbottenekode getiat similar solutions for the depth dimension. The Dualiy o Time n Deth.Like RNNs over tme, reiual coneions coress all prio inormaon i a single state $\boldsymbol { h } _ { l }$ over depth. For sequence modeling, the Transformer improved upon RNNs by replacing recurrence with an [,2] p ee  pre  i datent wes. W propose the same methodology for depth:

$$
\pmb { h } _ { l } = \alpha _ { 0  l } \cdot \pmb { h } _ { 1 } + \sum _ { i = 1 } ^ { l - 1 } \alpha _ { i  l } \cdot f _ { i } ( \pmb { h } _ { i } )
$$

where $\alpha _ { i \to l }$ $\begin{array} { r } { \sum _ { i = 0 } ^ { l - 1 } \alpha _ { i \to l } = 1 } \end{array}$ Un millions of tokens), network depth is typically modest $L < 1 0 0 0 \AA$ , making $O ( L ^ { 2 } )$ attention over depth computationally feasible. We call this approach Attention Residuals, abbreviated as AttnRes.

# 3.1 Full Attention Residuals

The attention weights can be written as $\alpha _ { i \to l } = \phi ( { \pmb q } _ { l } , { \pmb k } _ { i } )$ for a kernel function $\phi \colon \mathbb { R } ^ { d } \times \mathbb { R } ^ { d } \to \mathbb { R } _ { \geq 0 } .$ where $\pmb q _ { l }$ and $k _ { i }$ are query and key vectors [23, 70]. Different choices of $\phi$ recover different residual variants (§6.2); we adopt $\dot { \phi ( \mathbf { q } , \pmb { k } ) } \dot { = } \dot { \mathrm { e x p } } \left( \pmb { q } ^ { \top } \dot { \mathrm { R M S N o r m } ( \pmb { k } ) } \right)$ [66] with normalization, yielding softmax attention over depth:

$$
\alpha _ { i  l } = \frac { \phi ( \pmb q _ { l } , \pmb k _ { i } ) } { \sum _ { j = 0 } ^ { l - 1 } \phi ( \pmb q _ { l } , \pmb k _ { j } ) }
$$

For each layer $l$ , we define:

$$
\begin{array} { r } { \pmb { q } _ { l } = \pmb { w } _ { l } , \qquad \pmb { k } _ { i } = \pmb { v } _ { i } = \pmb { \{ { h } _ { 1 } } \atop { f _ { i } ( \pmb { h } _ { i } ) }  } \quad i = 0  \\ { \qquad \pmb { k } _ { i } = \pmb { v } _ { i } = \pmb { \{ { h } _ { 1 } } \atop { f _ { i } ( \pmb { h } _ { i } ) }  } \quad i \leq i \leq l - 1  \end{array}
$$

where the query $q _ { l } = w _ { l }$ is a layer-specific learnable vector in $\mathbb { R } ^ { d }$ . The RMSNorm inside $\phi$ prevents layers with large-magnitude outputs from dominating the attention weights. The input to layer $l$ is then:

$$
h _ { l } = \sum _ { i = 0 } ^ { l - 1 } \alpha _ { i  l } \cdot v _ { i }
$$

We call this form fullattention residuals. For each token, Full AttnRes rquires $O ( L ^ { 2 } d )$ arithmetic and $O ( L d )$ memory to store layer outputs. Since depth is far smaller than sequence length, the arithmetic cost is modest. Overhead. The $O ( L d )$ memory overlaps entirely with the activations already retained for backpropagation, so Full At e . Both the memory and communication overhead then grow as $O ( L d )$ .

Blockwise optimization. A deliberate design choice in Full AttnRes is that the pseudo-query ${ \pmb w } _ { l }$ is a learned parameter decupled omhe layer's forward computation This independence means that ttention weghts or any go $L$ layers into $N$ blocks of $S$ layers each and batching the attention computation within each block, reducing per-layer memory I/O from $O ( L d )$ to $\operatorname { \dot { O } } ( ( S + N ) d )$ (we defer the detailed two-phase strategy to $\ S 4$ . Under current distributed training regimes, however, the dominant cost is not local memory bandwidth but cross-stage communicationunder pipeline parallelism: every layer output must still be transmitted between stages, and this $O ( L d )$ communication oread cannot bealleviated by local batchingThismotivates theBlocAttnResvariant introducd belowwhic reduces the number of cross-stage representations from $L$ to $N$ We anticipate that future interconnect improvements will make the full $O ( L d )$ communication practical, fully realizing the potential of Full AttnRes.

# 3.2 Block Attention Residuals

We propose Block Attention Residuals, which partitions the $L$ layers into $N$ blocks: within each block, the layer outputs are reduced to a single representation via summation, and across blocks, we apply full attention over only $N$ block-level representations and the token embedding. This reduces both memory and communication overhead from $O ( L d )$ to $\bar { O ( N d ) }$ . Intra-Block Accumulation. Specifically, we divie the $L$ layers into $N$ blocks of $S = L / N$ layers each, assuming $L$ is divisible by $N$ ; otherwise, the last block contains the remaining $L$ mod $N$ layers. Let $B _ { n }$ denote the set of layer indices in block $n$ $( n = 1 , \ldots , N )$ .To form a block, we sum all of its layer outputs:

$$
b _ { n } = \sum _ { j \in B _ { n } } f _ { j } ( h _ { j } )
$$

We further denote $b _ { n } ^ { i }$ as the partial sum over the first $i$ layers in $B _ { n }$ , so that $\boldsymbol { b _ { n } } = \boldsymbol { b } _ { n } ^ { S }$ When $L$ is not divisible by $N$ , the final partial sum is taken as the last block's representation. As in Full AttnRes, the RMSNorm inside $\phi$ prevents magnitude differences between complete blocks and partial sums from biasing the attention weights.

![](images/2.jpg)  
Foyl lcAttev representations using a learned pseudo-query ${ \pmb w } _ { l }$ ; forward is a single-layer pass that maintains partial_block ( ${ \mathbf B } _ { n } ^ { i }$ , intra-block residual) and blocks $( [ b _ { 0 } , \ldots , b _ { n - 1 } ]$ , inter-block history).

Inte-Block Atteion. In Full AttnRes, the input to lyer $l$ is cputed by attending over allutputs u o $f _ { l - 1 } ( h _ { l - 1 } )$ . The block-wise variant replaces these individual outputs with block representations, defining $\pmb { b } _ { 0 } = \pmb { h } _ { 1 }$ so that the token embedding is always included as a source. For the $i$ -th layer in block $n$ , the value matrix is:

$$
\mathbf { V } = \left\{ { \begin{array} { l l } { [ b _ { 0 } , b _ { 1 } , \dots , b _ { n - 1 } ] ^ { \top } } & { { \mathrm { i f ~ } } i = 1 { \mathrm { ~ ( f i r s t ~ l a y e r ~ o f ~ b l o c k ~ } } n { ) } } \\ { [ b _ { 0 } , b _ { 1 } , \dots , b _ { n - 1 } , b _ { n } ^ { i - 1 } ] ^ { \top } } & { { \mathrm { i f ~ } } i \geq 2 { \mathrm { ~ ( s u b s e q u e n t ~ l a y e r s ) } } } \end{array} } \right.
$$

Ke and attenin weits foow Eq. 3 and Eq. The iput  the veyrst lyer  the netor is the tkn embeddings, i.e. $\pmb { b } _ { 0 } = \pmb { h } _ { 1 }$ . In each block, the first layer receives the previous block representations and the token $b _ { n } ^ { i - 1 }$ $N$ block representations. Fig. 2 provides PyTorch-style pseudocode for Block AttnRes. Efficiency. Since each layer now attends over $N$ block representations rather than $L$ individual outputs, memory reduces from $O ( L )$ to $O ( N )$ and computation from $O ( L ^ { 2 } )$ to $O ( N ^ { 2 } )$ .The block count $N$ interpolates between two extremes: $N = L$ recovers Full AttnRes, while $N = 1$ reduces to standard residual connections with the embedding isolated as $b _ { 0 }$ . Empirically, we find that $N \approx { 8 }$ recovers most of the benefit across model scales, requiring only eight stored hidden states per token (see $\ S 5$ ). Beyonmemory and coputation, the block structure alsobenefts iferenc latency:lock boundari dee the dispatch granularity for the blockwise optimization described in $\ S 3$ , and the fixed block count $N$ bounds the KV cache Ter  [, preserving exact equivalence (§4).

# 4 Infrastructure Design

BlockAttnRes introduces additional system challenges compared to standard residual conections. For large-cale mel tainng, block representatins must be propagatacross pipeline stages, cusi heavy comuniati i navplmentation. Duriiference, repeatccess taccumulate bloc representations increases latenc whi lo-cnte prefpleeos acleratsWe healen c scheme in inference.

![](images/3.jpg)  
only transmit incremental blocks $( + [ b _ { 1 } , b _ { 2 } ] )$ instead of the full history.

# 4.1 Training

For mall-scal training AttnRes ads a tiy computation overhead and no extra memory usage as the activations v r primary infrastructure challenge for AttnRes. Full AttnRes requires all $L$ layer outputs to be transmitted across stages; Block AttnRes reduces this to $N$ block representations, and the optimizations below further minimize the remaining overhead. P cioW sanar elcnspie parallelim [] tansereize sat aindeede ieetBlocRu l loce-communication. Consider an interleaved pipeline schedule [33] with $P$ physical stages and $V$ virtual stages per physical stage. For simplicity, assume each physical stage produces on average $N _ { p }$ block representations of dimension $d$ per token.1With $C = P V$ total chunks (each physical stage in each virtual stage), the $j$ -th chunk accumulates $j N _ { p }$ blocks. Naïvely transmitting all accumulated blocks at every transition incurs per-token communication cost:

$$
{ \mathrm { C o m m } } _ { \mathrm { n a i v e } } = \sum _ { j = 1 } ^ { C - 1 } j N _ { p } \cdot d = { \frac { C ( C - 1 ) } { 2 } } N _ { p } d .
$$

h  l uil  n th n chibo rrr le need not be re-transmitted. The first virtual stage $v = 1$ ) has no cache and accumulates normally; for $v \geq 2$ , each transition conveys only the ${ \sim } P N _ { p }$ incremental blocks accumulated since the receiver's corresponding chunk in the previous virtual stage. Total communication reduces to:

$$
\mathrm { C o m m } _ { \mathrm { c a c h e d } } = \underbrace { \frac { P ( P - 1 ) } { 2 } N _ { p } d } _ { \mathrm { f i r s t ~ v i r t u a l ~ s t a g e } } + \underbrace { ( V - 1 ) P ^ { 2 } N _ { p } d } _ { \mathrm { s u b s e q u e n t ~ v i r t u a l ~ s t a g e s } } .
$$

Caching reduces peak per-transition cost from $O ( C )$ to $O ( P )$ ,a $V \times$ improvement that enables full overlap with coutaion durin seady-state1.The backward pass benefits rom the ame scheme.Fig.iustrateshi optimization with $P { = } 4$ and $V { = } 2$ : for the second virtual stage, caching eliminates 6 redundant block transmissions. Algorithm 1: Two-phase computation for block $n$   

<table><tr><td>Input: Pseudo queries {wl}lBn , block representations {b0, . . . , bn−1}</td></tr><tr><td>/* Phase 1: Parallel inter-block attention</td></tr><tr><td>*/ 1 Q ← [wl]Bn 1/ [S, d]</td></tr><tr><td>2 K, V ← [b0; . . .; bn−1] // [n, d] 3 {0(1), m(1), e(1)}lBn ← ATTNWITHSTATs(Q, K, V)</td></tr><tr><td>// Return LSE 4</td></tr><tr><td>/* Phase 2: Sequential intra-block attention + Online softmax merge */</td></tr><tr><td>5 i←0 6 for l  Bn do</td></tr><tr><td>7 if i = 0 then</td></tr><tr><td>hl ← o(1)/e(1) // Inter-block only 8</td></tr><tr><td>9 else o(2), m(2), (2) ← ATTNWITHSTATS(wl, bn, bi) 10 // Intra-block</td></tr><tr><td>ml ← max(m(1, m(2) 11</td></tr><tr><td>em(1) +em{2 hl ← // Online softmax merge</td></tr><tr><td>12 eml1)−ml e(1) ) + em(2)−ml (2)</td></tr><tr><td>13 i ← i + 1</td></tr><tr><td>bn ← bi−1 + ft(hl) 14 // Update partial sum; b0 :=0</td></tr></table>

Memory overhead. With cross-stage caching, each block is stored exactly once across all $V$ virtual stages, which y checkpointed input ${ \mathbf { } } p _ { l }$ matches the memory size of the hidden state $h _ { l }$ it replaces. In t waloce BlocARe  egliaivehe ipei pralleliso;   
under pipeline parallelism, the measured end-to-end overhead is less than $4 \%$ .

# 4.2 Inference

The w-phacu ratyece belowpl boFul nBlocAttRetr sey grouped into blocks of size $S$ , with Phase 1 batching the inter-block queries and Phase 2 handling sequential intra-block lookback. For Full AttnRes, this reduces per-layer I/O from $O ( L d )$ to $O ( ( S { + } N ) d )$ (detailed derivation shown in Appendix B); Block AttnRes further reduces the stored representations from $L$ to $N$ , since each block is compressed with a sequence-sharded prefilling scheme for long-context inputs. Tw-hase compuation stay.The laye-is attenion couatio BlocAttRes rembles utogreive decoding, where block representations serve as a shared KV cache reused across layers. A naïve implementation coputes teatentin idual  eveyayer, eac reuirng ul pa over reein blocks, reuin $O ( L \cdot N )$ memory accesses. Since the pseudo-query vectors are decoupled from the forward computation (§3), all $S = L / N$ queries within a block can be batched into a single matrix multiplication, amortizing memory access from $S$ reads to 1. Algorithm 1 instantiates a two-phase computation strategy exploiting this property. Phase 1 computes inter-block attention for all $S$ layers simultaneously via a single batched query against the cached bl repreentatis, returg bot outputs an sotma statiti (max nd og-su-exp.This mortiz the memory access cost, reducing reads from $S$ times to just once per block.   
t  op P r [.Be  h ay admits kernel fusion with surrounding operations, further reducing I/O overhead. Wha all layers in a block through batching, the total per-layer memory access cost remains only $( \frac { N } { S } + 3 ) d$ reads and $2 d$ w aThi stnt thahesrem p idalalizais $( \mathrm { m } ) \mathrm { H C }$ further reducing its wall-clock impact. As a result, the end-to-end inference latency overhead is less than $2 \%$ on typical inference workloads. Tabl Memoy ces cost per token peraye cured by the resiual mehani under achemeThel $_ { \mathrm { I / O } }$ of the layer function $f _ { l }$ is euorAttR, oth ulnd Blocvts se ophaseheu b amortized costs are averaged over $N$ layers within a block. Typical values: $L { = } 1 2 8$ , $N { = } 8 .$ $S { = } L / N { = } 1 6$ , $m { = } 4$ .   

<table><tr><td rowspan="2"></td><td rowspan="2">Operation</td><td rowspan="2">Read</td><td rowspan="2">Write</td><td colspan="2">Total I/O</td></tr><tr><td>Symbolic</td><td>Typical</td></tr><tr><td>Standard Residuals</td><td>Residual Merge</td><td>2d</td><td>d</td><td>3d</td><td>3d</td></tr><tr><td rowspan="5">mHC (m streams)</td><td>Compute αl, βl, Al</td><td>md</td><td>m2+2m</td><td></td><td></td></tr><tr><td>Apply α</td><td>md+m</td><td>d</td><td rowspan="3">(8m+2)d+2m2+4m</td><td rowspan="3">34d</td></tr><tr><td>Apply β</td><td>d+m</td><td>md</td></tr><tr><td>Apply Al</td><td>md+m2</td><td>md</td></tr><tr><td>Residual Merge</td><td>2md</td><td>md</td><td></td></tr><tr><td rowspan="4">AttnRes</td><td>Full</td><td>Phase 1 (amortized)</td><td>(N −1)d</td><td>d</td><td rowspan="2">(S+N)d 24d</td></tr><tr><td rowspan="2"></td><td>Phase 2</td><td>(S−1)d</td><td>d</td></tr><tr><td>Phase 1 (amortized)</td><td></td><td>d</td><td rowspan="2">(N +5) d 5.5d</td></tr><tr><td>Block</td><td>Phase 2</td><td>$\rac$</td><td>d</td></tr></table>

Memory-efficient prefilling. Storing block representations during prefilling requires $N \cdot T \cdot d$ elements, which incurs $1 5 \mathrm { G B }$ of meory for a 128K-token sequence with 8 blocks. We mitigate this by sharding thee representations alon the sequence dimension across $P$ tensor-parallel devices, allowing Phase 1 to execute independently on local sequence sars.Th haslotmax mer henterate inte andrd lleuiation pae a alyt operations like RMSNorm. This reduces the per-device memory footprint to $N \cdot ( T / P ) \cdot d$ —lowering the 128K-context example from 15 GB to roughly $1 . 9 \mathrm { G B }$ per device. Combined with chunked prefill (e.g., 16K chunk size), the overhead further reduces to under $0 . 3 \mathrm { G B }$ per device.

# 5 Experiments

Aricue Details.Our rchtecur s ienical to Kimi Linear [69],  Mixture-o-xperts (Mo) Tran following the Moonlight [28] / DeepSeek-V3 [9] design, which interleaves Kimi Delta Attention (KDA) and Muli-Head LatetMLer: olbyMeyeThe AR l nst e es and MLP structure) remain unchanged. AttnRes introduces only one RMSNorm and one pseudo-query vector ${ \pmb w } _ { l } \in \mathbb { R } ^ { d }$ p initialized to zero. This ensures that the initial attention weights $\alpha _ { i \to l }$ are uniform across source layers, which reduces At

# 5.1 Scaling Laws

Weefiveoel izs Tableand tra treevrnts per izPreor basle ulAttR,anB AttnRes with $\approx 8$ blocks. They are trained with an 8192-token context window and a cosine learning rate schedule. W h sakaio standard practice, we fit power-law curves of the form ${ \mathcal { L } } = A \times C ^ { - \alpha }$ [22, 15], where $\mathcal { L }$ is validation loss and $C$ is compute measured in PFLOP/s-days. Slig Bevir.4  t sa cr The Bai $\mathcal { L } = 1 . 8 9 1 \times C ^ { - 0 . 0 5 7 }$ , while Block AtnRes fits $\mathcal { L } = 1 . 8 7 \bar { 0 } \times \bar { C } ^ { - 0 . 0 5 8 }$ , and Full AttnRes fits $\mathcal { L } = 1 . 8 6 5 \times C ^ { - 0 . 0 5 7 }$ soe u B.

Table 2: Baseline vs Block AttnRes ( $N = 8$ ) vs Full AttnRes vs mHC(-lite) [64]: Model configurations, Hyperparameters, and Validation Loss.   

<table><tr><td rowspan="2"># Act. Params†</td><td rowspan="2">Tokens</td><td rowspan="2">Lb</td><td rowspan="2">H</td><td rowspan="2">dmodel</td><td rowspan="2">dff</td><td rowspan="2">br</td><td rowspan="2">batch size‡</td><td colspan="4">Val. Loss</td></tr><tr><td>Baseline</td><td>Block AttnRes</td><td>Full AttnRes</td><td>mHC(-lite)</td></tr><tr><td>194M</td><td>38.7B</td><td>12</td><td>12</td><td>896</td><td>400</td><td>2.99 × 10−3</td><td>192</td><td>1.931</td><td>1.909</td><td>1.899</td><td>1.906</td></tr><tr><td>241M</td><td>45.4B</td><td>13</td><td>13</td><td>960</td><td>432</td><td>2.80 × 10−3</td><td>256</td><td>1.895</td><td>1.875</td><td>1.874</td><td>1.869</td></tr><tr><td>296M</td><td>62.1B</td><td>14</td><td>14</td><td>1024</td><td>464</td><td>2.50 × 10-3</td><td>320</td><td>1.829</td><td>1.809</td><td>1.804</td><td>1.807</td></tr><tr><td>436M</td><td>87.9B</td><td>16</td><td>16</td><td>1168</td><td>528</td><td>2.20 × 10-3</td><td>384</td><td>1.766</td><td>1.746</td><td>1.737</td><td>1.747</td></tr><tr><td>528M</td><td>119.0B</td><td>17</td><td>17</td><td>1264</td><td>560</td><td>2.02 × 10−3</td><td>432</td><td>1.719</td><td>1.693</td><td>1.692</td><td>1.694</td></tr></table>

† Denotes the number of activated parameters in our MoE models, excluding embeddings. ‡All models were trained with a context length of 8192. \* $L _ { b } = L / 2$ denotes the number of Transformer blocks.

![](images/4.jpg)  
scales. Block AttnRes closely tracks Full AttnRes, recovering most of the gain at the largest scale.

PFLOP/s-days, Block AttnRes reaches 1.692 versus the Baseline's 1.714, equivalent to a $1 . 2 5 \times$ compute advantage. T  u Blt    .00  W mH(-lite) [64] in Table  or referenc. Full AttnRes outperforms mHC, while Block AttnRes matches it t lwer memory I/O per layer: $5 . 5 d$ versus $3 4 d$ for mHC with $m { = } 4$ streams (Table 1).

# 5.2 Main Results

TrairciThe rte weuy ebas  e ull Kimi Liner  cgua: Tan b lae wi  expets pluexpe ld8 total an ia p. Thismode appl Block AttRes wit 6layers per block proucin locks plushe token bedingortal 10 depth-wise sources. Wt e i-s [e e-4-token context window,he Muon otimizer [28], and a WSD (WarupStableDecay learnig rate chedule [16], lba on 1T tokens, followed by (ii) a mid-training phase on $\approx 4 0 0 \mathrm { B }$ high-quality tokens, following the annealing recipe of Moonlight [28]. Aai  sk uss hybrid KDA/MLA attention [69], where MLAoperates without positional ecodings (NoPE) [61], contextextension requires no modifications such as YaRN [37] or attention temperature rescaling.

![](images/5.jpg)  
magnitude at the end of training. (c) Each transformer block's gradient magnitude.

Trainig dynamics. We compare the training dynamics o our fnal Baseline and Block AttnRes models over 1T tokens in Fig. 5. Validation lossAtRes achieves consistenty lower validation loss throughout training with the gap wieni during the decay phase and resulting in a notably lower final loss.   
Ouut magnitude:The Baseline sur from he PreNorm dilution problem [60, ] as hidden-state magiudes grow monotonically with depth, deeper layers are compelled to learn increasingly large outputs rom fixe-cale noaliz AtR at block boundaries resets the accumulation, yielding a bounded periodic pattern. Gradient magnitude: With all residual weights fixed to 1, the Baseline provides no means of regulating gradient ae ntr ehe y uniform gradient distribution. bolded.   

<table><tr><td colspan="2"></td><td>Baseline</td><td>AttnRes</td></tr><tr><td rowspan="7">General</td><td>MMLU</td><td>73.5</td><td>74.6</td></tr><tr><td>MMLU-Pro</td><td>52.2</td><td>52.2</td></tr><tr><td>GPQA-Diamond</td><td>36.9</td><td>44.4</td></tr><tr><td>BBH</td><td>76.3</td><td>78.0</td></tr><tr><td>ARC-Challenge</td><td>64.6</td><td>65.7</td></tr><tr><td>HellaSwag</td><td>83.2</td><td>83.4</td></tr><tr><td>TriviaQA</td><td>69.9</td><td>71.8</td></tr><tr><td rowspan="6">Math &amp; Code</td><td>GSM8K</td><td>81.7</td><td>82.4</td></tr><tr><td>MGSM</td><td>64.9</td><td>66.1</td></tr><tr><td>Math</td><td>53.5</td><td>57.1</td></tr><tr><td>CMath</td><td>84.7</td><td>85.1</td></tr><tr><td>HumanEval</td><td>59.1</td><td>62.2</td></tr><tr><td>MBPP</td><td>72.0</td><td>73.9</td></tr><tr><td rowspan="2">Chinese</td><td>CMMLU</td><td>82.0</td><td>82.9</td></tr><tr><td>C-Eval</td><td>79.6</td><td>82.5</td></tr></table>

Downstream perormance. Following the evaluation protocol of Kimi Linear [69], we assess both models acrs three areas (Table 3):

Table 4: Ablation on key components of AttnRes (16-layer model).   

<table><tr><td>Variant</td><td>Loss</td></tr><tr><td>Baseline (PreNorm)</td><td>1.766</td></tr><tr><td>DenseFormer [36]</td><td>1.767</td></tr><tr><td>mHC [59]</td><td>1.747</td></tr><tr><td>AttnRes Full</td><td>1.737</td></tr><tr><td>w/ input-dependent query</td><td>1.731</td></tr><tr><td>w/ input-independent mixing</td><td>1.749</td></tr><tr><td>w/ sigmoid</td><td>1.741</td></tr><tr><td>w/o RMSNorm</td><td>1.743</td></tr><tr><td>SWA (W = 1 + 8)</td><td>1.764</td></tr><tr><td>Block (S = 4)</td><td>1.746</td></tr><tr><td>w/ multihead (H = 16)</td><td>1.752</td></tr><tr><td>w/o RMSNorm</td><td>1.750</td></tr></table>

![](images/6.jpg)  

Figure 6: Effect of block size on validation loss (16-layer model).

• Language understanding and reasoning: MMLU [13], MMLU-Pro Hard [55], GPQA-Diamond [41], BBH [48], ARC-Challenge [6], HellaSwag [65], and TriviaQA [21]. Reasoning (Code and Math): GSM8K [7], MGSM [4], Math [25], CMath [14], HumanEval [5], and MBPP [1] • Chinese language understanding: CMMLU [26] and C-Eval [19]. As shown  Table , Block AttRes matches or outperforms the baseline on all benchmarks. The provements particularly pronounced on multi-step reasoning tasks such as GPQA-Diamond $( + 7 . 5 )$ and Minerva Math $( + 3 . 6 )$ , as well as code generation such as HumanEval $( + 3 . 1 )$ , while knowledge-oriented benchmarks such as MMLU $( + 1 . 1 )$ and TriviaQA $( + 1 . 9 )$ also show solid gains. This pattern is consistent with the hypothesis that improved depth-wise inormation fow benefits compositional tasks, where later layers can selectively retrieve and build uponearer representations.

# 5.3 Ablation Study cnu blati sudies n the 16-head model from Table tovalidate key desgchoices iAtRe TableAl nodels share identical hyperparameters and compute budget.

Comparison with prior methods. We compare AttnRes against the PreNorm baseline (loss 1.766) and two repreentative methods that eneraliz residual cnections. DenseFormer [36] grants each layer access to al prevous highlighting the importance of input-dependent weighting. mHC [59] introduces input dependence through $m$ parallel se iariai7AttRe akehur wexplne selection via softmax attention:Full AttRes achieves 1.737 and BlockAttnRes 1.746, outperforming both methods with only a single query vector per layer. Cross-ayeracss.We par hree ranuris  css-ayer ccss.ulttRs llows irely  he time-depth duality $( \ S 3 )$ , applying attention over all previous layers, and achieves the lowest loss (1.737). A simple way to reduce its memory cost is sliding-window aggregation (SWA), which retains only the most recent $W { = } 8$ layer suggesting that selectively accessing distant layers matters more than attending to many nearby ones. Block AttnRes offers a better trade-off: with block size $S { = } 4$ it reaches 1.746 while keeping memory overhead constant per layer. Fig. 6 sweeps $S$ across the full spectrum from $S { = } 1$ (i.e. Full AttnRes) to increasingly coarse groupings. Loss degrades gracefully as $S$ grows, with $S { = } 2 , 4 , 8$ all landing near 1.746 while larger blocks ( $S { = } 1 6 , 3 2$ move toward baseline. In practice, we fix the number of blocks to $\approx 8$ for infrastructure efficiency $( \ S 4 )$ . As future hardware alleviates maioloFu improve performance.

![](images/7.jpg)  
gureArchitecture sweep under fixed coute $( \approx 6 . 5 \times 1 0 ^ { 1 9 } \ \mathrm { F L O P s , \approx 2 . 3 \times 1 0 ^ { 8 } }$ active parameters). Each cell reports validation loss for a $( d _ { \mathrm { m o d e l } } / L _ { b }$ , $H / L _ { b } )$ configuration, where $L _ { b } = L / 2$ is the number of Transformer blocks; the star marks the optimum.

Component design. We further ablate individual components of the attention mechanism: Ie tk qn hidden state. This further lowers loss to 1.731, but introduces a $d \times d$ projection per layer and requires sequential memory access during decoding, so we default to the learned query. •Inpu-independent mixing. We removed the query and key and replaced them with learnable, input-independent scalars to weigh previous layers, which hurts performance (1.749 vs. 1.737). Repli  Wtho competitive normalization, which forces sharper selection among sources. •Multihead attention. We test per-head depth aggregation $H { = } 1 6$ on Block AttnRes, allowing different channel s and t diff uayeThis hurt pe (.1.4, iit that hea deptaheyuu  a RMSNorm on keys. Removing RMSNorm degrades both Full AttnRes (1.743) and Block AttnRes (1.750). For Ful R ly  h B y large magnitude differences; RMSNorm prevents these from biasing the attention weights.

# 5.4 Analysis

# 5.4.1 Optimal Architecture

Tounderstand how AtnRes reshapes optimal architectural scalng, we perform a controlled capacity reallocaton study under a fixed compute and parameter budget.Our central question is whether AttRes alters the preferred det  he depmode cparecvetiaTranormedeeurisisolaucuractorry to depth, we fix the per-expert MLP expansion ratio based on internal empirical observations $( d _ { \mathrm { f f } } / d _ { \mathrm { m o d e l } } \overset { \cdot } { \approx } \overset { \cdot } { 0 . 4 5 } )$ . We further fix total training compute $( \mathrm { F L O P s \approx 6 . 5 \times 1 0 ^ { 1 9 } } )$ and active parameters $( \approx 2 . 3 \times 1 0 ^ { 8 } )$ , ensuring that any perovtri pureoiteuraleallatathehaover pacyencUnd this constrained budget, we enumerate 25 configurations on a $5 \times 5$ grid over $d _ { \mathrm { m o d e l } } / L _ { b } \stackrel { \cdot } { \in } \{ 1 5 , 3 0 , 4 5 , 6 0 , 7 5 \}$ and $H / L _ { b } \in \{ 0 . 3 , 0 . 4 , 0 . \bar { 5 } , 0 . 6 , 0 . 7 \}$ , where $L _ { b } = L / 2$ is the number of Transformer blocks and $H$ the number of attention heads. The results are shown in Fig. 7.

Both heatmaps exhibit a shared pattern: loss decreases with growing $d _ { \mathrm { m o d e l } } / L _ { b }$ and shrinking $H / L _ { b }$ , and both methods reach their optima at $H / L _ { b } \approx 0 . 3$ . Despite this shared trend, AttnRes achieves a lower loss than the baseline in each of 0 achieves its lowest loss at $d _ { \mathrm { m o d e l } } / L _ { b } \approx 6 0$ (1.847), whereas AttnRes shifts it to $d _ { \mathrm { m o d e l } } / L _ { b } \approx 4 5$ (1.802). Under a fixed parameter budget, a lower $d _ { \mathrm { m o d e l } } / L _ { b }$ corresponds to a deeper, narrower network, suggesting that AttnRes can exploit anal dept oreciveyWeotehathis preenordept  otrensatedel redation, as deepemodes nerancurhigheerenctencue thequntal utat [39] Rathhie rv hatev wheAtR eet stnd th  pe factored into the architecture selection alongside inference cost.

![](images/8.jpg)  
, attention $N = 8$ recovers the essential structure with sharper, more decisive weight distributions.

# 5.4.2 Analyzing Learned AttnRes Patterns

We visualize the learned weights $\alpha _ { i \to l }$ in Fig. 8 for the 16-head model (from Table 2) with both full and block $\scriptstyle \mathbf { N } = 8 )$ AttRe.ace hows owhe tt ML yer rowate  ver eus (columns), with pre-attention and pre-MLP layers shown separately. We highlight three key observations: Preserved locality.ach layeratends most strongly totsimediate predecessor, yet selectiveoff-dgonal coras merg  layer4attendingt early urs, lye 156 chin bacunder he bloc st, indicating learned skip connections beyond the standard residual path. • Layer specialization. The embedding $h _ { 1 }$ retains non-trivial weight throughout, especially in pre-attention layers. PL o  ht receptive fields, consistent with attention routing information across layers and MLPs operating locally. •Block AttnRes preserves structure. Diagonal dominance, embedding persistence, and layer specialization all tanou helva hat bloc-e ct p u while preserving the essential information pathways. T (fixed after training), or input-dependent (dynamic). Source: which earlier representations layer $l$ can access. Normalization is omitted from most formulas for clarity.   

<table><tr><td>Method</td><td>Update rule</td><td>Weight</td><td>Source</td></tr><tr><td colspan="4">Single-state recurrence: layer l receives only hl−1</td></tr><tr><td>Residual [12]</td><td>hl = hl−1 + fl−1(hl−1)</td><td>Fixed</td><td>hl-1</td></tr><tr><td>ReZero [2]</td><td>hl = hl−1 + αl · fl−1(hl−1)</td><td>Static</td><td>hl-1</td></tr><tr><td>LayerScale [50]</td><td>hl = hl−1 + diag(λl) · fl−1(hl−1)</td><td>Static</td><td>hl-1</td></tr><tr><td>Highway [45]</td><td>hl = (1−gl)  hl−1 + gl  fl−1(hl−1)</td><td>Dynamic</td><td>hl-1</td></tr><tr><td>DeepNorm [54]</td><td>hl = Norm(α hl−1 + fl−1(hl−1))</td><td>Fixed</td><td>hl-1</td></tr><tr><td>KEEL [4]</td><td>hl = Norm(α hl−1 + fl−1(Norm(hl−1)))</td><td>Fixed</td><td>hl-1</td></tr><tr><td colspan="4">Multi-state recurrence: layer l receives m streams</td></tr><tr><td>SiameseNorm [27]</td><td>h1=Norm(h1−1+yl−1); h2=h−1+yl−1</td><td>Fixed</td><td>2 streams</td></tr><tr><td>HC/mHC [72, 59]</td><td>Hl = Hl−1Al + fl−1(Hl−1αl−1) βT−1</td><td>Dynamic</td><td>m streams</td></tr><tr><td>DDL [67]</td><td>Hl = (I−βlklkT )Hl−1 + βlklvτ</td><td>Dynamic</td><td>dv streams</td></tr><tr><td colspan="4">Cross-layer access: layer l can access individual earlier-layer outputs</td></tr><tr><td>DenseNet [17]</td><td>hl = ConvPool([h1; f1(h1); . . .; fl−1(hl−1)])</td><td>Static</td><td>[h1, . . . , hhl−1]</td></tr><tr><td>DenseFormer [36]</td><td>hl = α0→l h1 + ∑i=1 αi→ fi(hi)</td><td>Static</td><td>[h1, . . . , hl−1]</td></tr><tr><td>MRLA [10]</td><td>hl = ∑ i=1 σ(ConvPool(f−1(hl−1))T σ(ConvPool(fi(hi)) Conv(fi(hi))</td><td>Dynamic</td><td>[h1, . . . hl−1]</td></tr><tr><td>AttnRes (ours)</td><td>Full2 hl ∝ ∑=0 φ(wl, ki) vi</td><td></td><td>Dynamic</td></tr><tr><td>Block3</td><td>hl ∝ ∑ n−1 φ(wl, ki) vi + φ(ωl, kn) vj</td><td>Dynamic</td><td>[h1,...,hl−1] [bo, . . . , bn−1, bn]</td></tr></table>

1ConvPool: pooling operation followed by convolution (channel projection). $^ { 2 } \phi ( { \pmb q } , { \pmb k } ) = \overset { \cdot } { \exp } \left( { \pmb q } ^ { \top } \mathrm { \hat { R M S N o r m } } ( { \pmb k } ) \right)$ ; $\mathbf { k } _ { i } = \mathbf { v } _ { i }$ ${ \pmb v } _ { 0 } = { \pmb h } _ { 1 }$ , ${ \pmb v } _ { i \geq 1 } = f _ { i } ( { \pmb h } _ { i } )$ softmax jointly normalized overll sources. 3 Same $\phi$ and normalization as Full; $\pmb { v } _ { i } = \pmb { b } _ { i } , \ \pmb { v } _ { n } ^ { j } = \pmb { b } _ { n } ^ { j }$ .

# 6 Discussions

# 6.1 Sequence-Depth Duality

Residual connections propagate information over depth via a fixed recurrence $h _ { l } = h _ { l - 1 } + f _ { l - 1 } ( h _ { l - 1 } )$ , much as RNNs veTTa  zhal Weht roammers [43, 3], castng eac recurent step s gadient decent n  sel-pervise lo:

$$
\mathbf { W } _ { t } = \mathbf { W } _ { t - 1 } - \eta \nabla \ell \big ( \mathbf { W } _ { t - 1 } ; \mathbf { \em x } _ { t } \big ) ,
$$

where a slow network parameterizes $\ell$ and the state W is updated once per token. When $f$ is linear, this reduces to vanilla linear attention $\begin{array} { r } { \bar { \mathbf { S } } _ { t } = \mathbf { S } _ { t - 1 } + k _ { t } \pmb { v } _ { t } ^ { \top } } \end{array}$ . The standard residual exhibits the same additive form along depth, with $h _ { l }$ serving as the state and each layer $f _ { l }$ acting as one "gradient step." Ase y [], thiali xtend rihevrnts Tab.Datependet ate  the quid [, correspond to Highway networks [45] on the depth side; the delta rule [42, 62, 69] corresponds to DDL [67]; and MRLA [10] mirs GA' [63] gat  atenton. Themethod a ee he ue udat whil w e arteuas we whe pracl eottenieot vnilep-tt I work.

# 6.2 Residual Connections as Structured Matrices

The residual varint discsse above can be viwe a weighteaggregations over previous ayerutputs. We formalize this with adepth mixing matix $\mathbf { M } \in \mathbb { R } ^ { L \times L }$ , where $\mathbf { M } _ { i  l }$ is the weight that layer $l$ assigns to the output of layer $i$ . The variants differ in how these weights arise (fixed, learned, or input-dependent) and whether $\mathbf { M }$ is constrained to low rank or allowed to be dense. The semiseparable rank of $\mathbf { M }$ [8] offers a unified lens for comparing them. Concretely, thut to $l$ is $\begin{array} { r } { \pmb { h } _ { l } = \sum _ { i = 0 } ^ { l - 1 } \mathbf { M } _ { i  l } \pmb { v } _ { i } } \end{array}$ where ${ \pmb v } _ { 0 } = { \pmb h } _ { 1 }$ (embedding) and ${ \pmb v } _ { i } = f _ { i } ( { \pmb h } _ { i } )$ for $i \geq 1$ Fig.   
visualizes $\mathbf { M }$ for representative methods; we derive each below. (m)HC

![](images/9.jpg)  
Highway

Block AttnRes

![](images/10.jpg)  

Figure 9: Depth mixing matrices $\mathbf { M }$ for four residual variants ( $L { = } 4$ ; Block AttnRes uses block size $S { = } 2$ . Highway is shown with scalar gates for clarity. AttnRes panels show unnormalized $\phi$ scores; background colors group entries that share the same source (Full AttnRes) or the same source block (Block AttnRes).

Standard residual [12], $h _ { l } = h _ { l - 1 } + f _ { l - 1 } ( h _ { l - 1 } )$ Expanding gives $\begin{array} { r } { \pmb { h } _ { l } = \sum _ { i = 0 } ^ { l - 1 } \pmb { v } _ { i } } \end{array}$ ,so $\mathbf { M } _ { i \to l } = 1$ for all $i < l$ and M is an all-ones lower-triangular matrix:

$$
{ \left[ \begin{array} { l } { h _ { 1 } } \\ { h _ { 2 } } \\ { \vdots } \\ { h _ { L } } \end{array} \right] } = { \left[ \begin{array} { l l l l } { 1 } & { } & { } & { } \\ { 1 } & { 1 } & { } & { } \\ { \vdots } & { \vdots } & { \ddots } & { } \\ { 1 } & { 1 } & { \cdots } & { 1 } \end{array} \right] } { \left[ \begin{array} { l } { v _ { 0 } } \\ { v _ { 1 } } \\ { \vdots } \\ { v _ { L - 1 } } \end{array} \right] }
$$

Highway [45], ${ \pmb h } _ { l } = ( 1 { - } g _ { l } ) { \pmb h } _ { l - 1 } + g _ { l } f _ { l - 1 } ( { \pmb h } _ { l - 1 } )$ (written here with scalar gates for clarity; the element-wise $\begin{array} { r } { \gamma _ { i  l } ^ { \times } : = \prod _ { j = i + 1 } ^ { l } ( 1 - g _ { j } ) } \end{array}$ , the weights are $\mathbf { M } _ { 0  l } = \gamma _ { 1  l } ^ { \times }$ for the embedding and $\mathbf { M } _ { i  l } = g _ { i + 1 } \gamma _ { i + 1  l } ^ { \times }$ for $i \geq 1$ spar [   hnriualu ut eTh e one by construction, making Highway a softmax-free depth-wise instance of stick-breaking attention [49].

(m)HC [72, 59] maintain $m$ parallel streams $\mathbf { H } _ { l } \in \mathbb { R } ^ { d \times m }$ , updated via where $\mathbf { A } _ { l } \in \mathbb { R } ^ { m \times m }$ is a learned transition matri, $\pmb { \alpha } _ { l - 1 } \in \mathbb { R } ^ { m }$ mixe rems into sigleint or $f _ { l - 1 }$ , and $\beta _ { l - 1 } \in \mathbb { R } ^ { m }$ distributes the output back across streams. Unrolling the recurrence gives the effective weight where $\begin{array} { r } { \mathbf { A } _ { i  j } ^ { \times } : = \prod _ { k = i + 1 } ^ { j } \mathbf { A } _ { k } } \end{array}$ The $m \times m$ transitions render ${ \bf M } m$ C each ${ \bf A } _ { l }$ to be doubly stochastic, stabilizing the cumulative products across depth.

$$
\mathbf { H } _ { l } = \mathbf { H } _ { l - 1 } \mathbf { A } _ { l } + f _ { l - 1 } \big ( \mathbf { H } _ { l - 1 } \pmb { \alpha } _ { l - 1 } \big ) \beta _ { l - 1 } ^ { \top } ,
$$

$$
\mathbf { M } _ { i  l } = \beta _ { i } ^ { \top } \mathbf { A } _ { i + 1  l } ^ { \times } \mathbf { \alpha } \mathbf { \alpha } \mathbf { \alpha } _ { l } ,
$$

Full AttnRes computes $\mathbf { M } _ { i  l } = \alpha _ { i  l }$ via $\phi ( \pmb { w } _ { l } , \pmb { k } _ { i } ) = \mathrm { e x p } \left( \pmb { w } _ { l } ^ { \top } \mathrm { R M S N o r m } ( \pmb { k } _ { i } ) \right)$ with normalization, where $k _ { i } = v _ { i }$ are input-dependent layer outputs, yielding a dense, rank- $L$ M. Block AttnRes partitions layers into $N$ blocks $\boldsymbol { B } _ { 1 } , \dots , \boldsymbol { B } _ { N }$ .For sources $i$ in a completed earlier block $B _ { n }$ , all share the block-level key/value $b _ { n }$ , so $\mathbf { M } _ { i  l } = \alpha _ { n  l }$ for every $i \in \boldsymbol { B } _ { n }$ Within the current block, each layer additinally $b _ { n } ^ { i - 1 }$ rank of M therefore lies between $N$ and $N + S$ (where $S$ is the block size), interpolating between standard residual $N { = } 1 $ and Full AttnRes $\scriptstyle { N = L } )$ . in sequence-wise attention [57]. Second, it informs new designs by exposing which properties of the kernel $\phi$ matter. For example, when $\phi$ decomposes as $\phi ( \pmb q , \pmb k ) = \varphi ( \pmb q ) ^ { \top } \varphi ( \pmb k )$ for some feature map $\varphi$ [23], depth-wise attention collapses into a recurrence—precisely the structure underlying the MRLA-GLA and DDL-DeltaNet correspondences noted above.

l    iu deptl For example, the unrolled $\mathrm { ( m ) H C }$ weight $\mathbf { M } _ { i  l } = \beta _ { i } ^ { \top } \mathbf { A } _ { i + 1  l } ^ { \times } \pmb { \alpha } _ { l }$   
which $\alpha _ { l }$ plays the role of a query issued by layer $l$ , $\beta _ { i }$ serves as a key summarizing the contribution of layer $i$ ,and the cumulative transition $\mathbf { A } _ { i + 1  l } ^ { \times }$   
across intervening layers. Notably, the $m$ parallel streams correspond to state expansion [40, 29] along the depth axis, expinding $\mathbf { \bar { A } } _ { i + 1  l } ^ { \times }$ uricet state f $d$ $d \times m$   
$( \mathrm { m } ) \mathrm { H C }$   
acts as depth-wise softmax attention.

# 7 Related Work

Normalization, Scaling, and Depth Stability. The standard residual update $\pmb { h } _ { l + 1 } = \pmb { h } _ { l } + f _ { l } ( \pmb { h } _ { l } )$ [12] presents a fundamental tension between normalization placement and gradient propagation. PostNorm [52] maintains bounded mi usat depth [60]. PreNorm [34, 60] restores a clean identity path yet introduces unbounded magnitude growth: since $\| \bar { \boldsymbol { h } } _ { l } \|$ grows as $O ( L )$ , each layer's relative contribution shrinks, compelling deeper layers to produce ever-larger outputs adiitecvedepth [7] Subsunt wor eoncis both deiderat cale eidal paths [4], d noralzaton [], pli skicios [], orar eemwis gates [5] ee TablAttRes both the cumulative magnitude growth of PreNorm and the repeated scale contraction of PostNorm.

Multi-State Recurrence. All single-state methods above condition layer $l$ only on $\boldsymbol { h } _ { l - 1 }$ , from which individual eyenot elctveeriveSevealmetho reh yidenhe to multiple parallel streams: Hyper-Connections [72] and its stabilized variant mHC [59] maintain $m$ streams with leared mixig matrices; DDL [67] mainains a matrix stateupdated vi a delta-ruleerase-and-write mechanim; SiameseNorm [27] maintains two parameter-shared streams—one PreNorm and one PostNorm—to preserve identity gradients and bounde representationsWhil these methods alleviateinormation compression, theyill codit othemediate predecessor' tate;AttRes is rthogonal, providinelectivccess individual earlayer ouputs while remaining compatible with any normalization or gating cheme We discuss the formal connecin to Hyper-Connections in $\ S 6 . 2$ .

CssLayr oiviy sep  workyps he gleatebottlcby vi eac lye diviul erayutputs.The pepr uses satic weiDensNet [] cteal precedingfeature maps; ELMo [38] computes a softmax-weighte sumof layer representations with learned scalar weights; DenseFormer [36] and ANCRe [68] assign learned per-layer scalar coeficients fixed after training. For input-dependent aggregation, MUDDFormer [56] generates position-dependent weights via a small MLP across four decouped sreams; MRLA [10] applies element-wise sigmoid gating overll previous layers, thoug its separable q for moreargetdesigsValu Resiual Learnng [71]ce only  sigl arleryer; LAuReL [0] ents the residual with low-rank projections over the previous $k$ activations; Dreamer [24] combines sequence attention with dept attention and sparse experts.AttnRes combines softmax-normalized, input-dependent weights with selective access to all preceding layers through a single $d$ -dimensional pseudo-query per layer, and introduces a block structure reducing cost from $\check { O (} L ^ { \frac { 5 } { 2 } } )$ to $O ( L N )$ . Cache-based pipeline communication and a two-phase computation strategy (§ 4) make Block AttnRes practical at scale with negligible overhead.

# Conclusion

Inspire by theduality between sequence and depth, we introduceAttnRes, which replaces fixed, uniform resiual e tla ha   u layer outputs at every layer, the memory footprint of cross-layer aggregation grows as $O ( L d )$ , which is prohibitive for large-scale models on current hardware. We thereforeintroduce Block AttnRes, which partitions layers into $N$ AtRhcT chBR training overhead and minimal inference overhead.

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

T last. Guangyu Chen\*   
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

A nave plementaton FulAttRes scans all preceding layer utputs a every layer,  emory raales linearly with depth. As noted in $\ S 4 . 2$ , however, the pseudo-query ${ \pmb w } _ { l }$ is a learned parameter independent of both the total I/O well below the naïve bound. Noae B the mdelrchitectuenchange and de ot replac per-ayer urs wit blocsuaris; it simply makehe amortization argument concrete. Setup Let the model have $L$ layers and hidden dimension $d$ , partitioned into $N$ contiguous blocks of size $S = L / N$ . Inference proceeds one block at a time: Phase 1 jointly computes inter-block attention for all $S$ layers in the block against all preceding blocks, and Phase 2 walks through intra-block dependencies sequentially.

# Phase 1: Batched Inter-block Attention

Consider block $n$ with its $S$ layers. The queries $\{ w _ { l } \} _ { l \in B _ { n } }$ are all known before execution begins, so the $( n { - } 1 ) S$ preceding key-value pairs need only be read once from HBM and reused across all $S$ queries. The read cost for block $n$ is therefore where the factor of 2 accounts for both keys and values. Summing over all $N$ blocks and using $S N = L$ :

$$
\mathrm { R e a d } _ { \mathrm { i n t e r } } ^ { ( n ) } = 2 ( n - 1 ) S d ,
$$

$$
{ \mathrm { R e a d } } _ { \mathrm { i n t e r } } = \sum _ { n = 1 } ^ { N } 2 ( n - 1 ) S d = 2 S d \cdot { \frac { N ( N - 1 ) } { 2 } } = d L ( N - 1 ) .
$$

Phase 1 also wites one $d$ $\mathrm { W r i t e } _ { \mathrm { i n t e r } } ^ { ( n ) } = S d$ per block and in total.

$$
{ \mathrm { W r i t e } } _ { \mathrm { i n t e r } } = L d
$$

# Phase 2: Sequential Intra-block Attention so these must be handled in order. Layer $t$ $1 \leq t \leq S$ reads $t { - } 1$ intra-block key-value pairs at a cost of $2 ( t { - } 1 ) d$ . Summing over one block:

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