# DAPO: An Open-Source LLM Reinforcement Learning System at Scale

1ByteDanc ee Insiu or Al Idusty Rsarch (AI), Tinghua Unity 3The University of Hong Kong 4SIA-Lab of Tsinghua AIR and ByteDance Seed

Full author list in Contributions

# Abstract

Inference scaling empowers LLMs with unprecedented reasoning ability, with reinforcement learning as the core technique to elicit complex reasoning. However, key technical details of state-of-the-art reasoning LLMs are concealed (such as in OpenAI o1 blog and DeepSeek R1 technical report), thus the community still struggles to reproduce their RL training results. We propose the Decoupled Clip and Dynamic sAmpling Policy Optimization (DAPo) algorithm, and fully open-source a state-of-the-art large-scale RL system that achieves 50 points on AIME 2024 using Qwen2.5-32B base model. Unlike previous works that withhold training details, we introduce four key techniques of our algorithm that make large-scale LLM RL a success. In addition, we open-source our training code, which is built on the verl framework a, along with a carefully curated and processed dataset. These components of our open-source system enhance reproducibility and support future research in large-scale LLM RL.

Date: March 17, 2025

Correspondence: zhouhao@air.tsinghua.edu.cn, wangmingxuan.89@bytedance.com Project Page: https://dapo-sia.github.io/

![](images/1.jpg)  
Figure 1 AIME 2024 scores of DAPO on the Qwen2.5-32B base model, outperforming the previous SoTA DeepSeekR1-Zero-Qwen-32B using $5 0 \%$ training steps. The x-axis represents the gradient update steps.

# 1 Introduction

Test-time scaling such as OpenAI's o1 [1] and DeepSeek's R1 [2] brings a profound paradigm shift to Large Language Models (LLMs) [37]. Test-time scaling enables longer Chain-of-Thought thinking and induces sophisticated reasoning behaviors, which makes the models superior in competitive math and coding tasks like AIME and Codeforces.

The central technique driving the revolution is large-scale Reinforcement Learning (RL), which elicits complex reasoning behaviors such as self-verification and iterative refinement. However, the actual algorithm and key recipe for scalable RL training remains a myth, hidden from technical reports of existing reasoning models [1, 2, 811]. In this paper, we reveal significant obstacles in large-scale RL training and open-sourc a scalable RL system with fully open-sourced algorithm, training code and dataset that provides democratized solutions with industry-level RL results.

We experiment over Qwen2.5-32B [12] as the pretrained model for RL. In our initial GRPO run, we achieved only 30 points on AIME — a performance significantly below DeepSeek's RL (47 points). A thorough analysis reveals that the naive GRPO baseline suffers from several key issues such as entropy collapse, reward noise, and training instability. The broader community has encountered similar challenges in reproducing DeepSeek's results [1319] suggesting that critical training details may have been omitted in the R1 paper that are required to develop an industry-level, large-scale, and reproducible RL system.

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using $5 0 \%$ training steps (Figure 1). We propose the Decoupled Clip and Dynamic sAmpling Policy Optimization (DAPO) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. Clip-Higher, which promotes the diversity of the system and avoids entropy collapse;   

2. Dynamic Sampling, which improves training efficiency and stability;   

3. Token-Level Policy Gradient Loss, which is critical in long-CoT RL scenarios;   

4. Overlong Reward Shaping, which reduces reward noise and stabilizes training.

Ourimplementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

# 2 Preliminary

# 2.1 Proximal Policy Optimization (PPO)

PPO [21] introduces a clipped surrogate objective for policy optimization. By constraining the policy updates within a proximal region of the previous policy using clip, PPO stabilizes training and improves sample efficiency. Specifically, PPO updates the policy by maximizing the following objective:

$$
\begin{array} { r } { \ \gamma _ { 0 } ( \theta ) = \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \varrho _ { \le t } \sim \pi _ { \theta , \mathrm { d d } } ( \cdot | q ) } \left[ \operatorname* { m i n } \left( \frac { \pi _ { \theta } \big ( o _ { t } \big | q , o _ { < t } \big ) } { \pi _ { \theta _ { \mathrm { o l d } } } \big ( o _ { t } \big | q , o _ { < t } \big ) } \hat { A } _ { t } , \ \mathrm { c l i p } \left( \frac { \pi _ { \theta } \big ( o _ { t } \big | q , o _ { < t } \big ) } { \pi _ { \theta _ { \mathrm { o l d } } } \big ( o _ { t } \big | q , o _ { < t } \big ) } , 1 - \varepsilon , 1 + \varepsilon \right) \hat { A } _ { t } \right) \right] . } \end{array}
$$

where $( q , a )$ is a question-answer pair from the data distribution $\mathcal { D }$ , $\varepsilon$ is the clipping range of importance sampling ratio, and ${ \hat { A } } _ { t }$ is an estimator of the advantage at time step $t$ . Given the value function $V$ and the reward function $R$ , ${ \hat { A } } _ { t }$ is computed using the Generalized Advantage Estimation (GAE) [22]:

$$
\hat { A } _ { t } ^ { \mathrm { G A E } ( \gamma , \lambda ) } = \sum _ { l = 0 } ^ { \infty } ( \gamma \lambda ) ^ { l } \delta _ { t + l } ,
$$

where

$$
\delta _ { l } = R _ { l } + \gamma V ( s _ { l + 1 } ) - V ( s _ { l } ) , \quad 0 \leq \gamma , \lambda \leq 1 .
$$

![](images/2.jpg)  
FguThecrah E   n thenroy  theacormode erat poabilhe RL training process, both before and after applying Clip-Higher strategy.

# 2.2 Group Relative Policy Optimization (GRPO)

Compared to PPO, GRPO eliminates the value function and estimates the advantage in a group-relative manner. For a specific question-answer pair $( q , a )$ , the behavior policy $\pi _ { \theta _ { \mathrm { o l d } } }$ samples a group of $G$ individual responses $\{ o _ { i } \} _ { i = 1 } ^ { G }$ Then, the advantage of the $i$ on   l e rewards $\{ R _ { i } \} _ { i = 1 } ^ { G }$ 1..

$$
\hat { A } _ { i , t } = \frac { r _ { i } - \mathrm { m e a n } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } { \mathrm { s t d } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } .
$$

Similar to PPO, GRPO adopts a clipped objective, together with a directly imposed KL penalty term:

$$
\begin{array} { l } { \mathcal { I } _ { \mathrm { G R P O } } ( \theta ) = \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ \sigma _ { i } \} _ { i = 1 } ^ { G } \sim \pi ^ { _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } } \\ { \displaystyle \left[ \frac { 1 } { G } \sum _ { i = 1 } ^ { G } \frac { 1 } { | \sigma _ { i } | } \sum _ { t = 1 } ^ { | \sigma _ { i } | } \left( \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \mathrm { c l i p } \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon , 1 + \varepsilon \Bigr ) \hat { A } _ { i , t } \right) - \beta D _ { \mathrm { K L } } ( \pi _ { \theta } | | \pi _ { \mathrm { r e f } } ) \right) \right] , } \end{array}
$$

where

$$
r _ { i , t } ( \theta ) = \frac { \pi _ { \theta } \big ( o _ { i , t } \mid q , o _ { i , < t } \big ) } { \pi _ { \theta _ { \mathrm { o l d } } } \big ( o _ { i , t } \mid q , o _ { i , < t } \big ) } .
$$

It is also worth noting that GRPO computes the objective at the sample-level. To be exact, GRPO first calculates the mean loss within each generated sequence, before averaging the loss of different samples. As we will be discussing in Section 3.3, such difference may have an impact on the performance of the algorithm.

# 2.3 Removing KL Divergence

The KL penalty term is used to regulate the divergence between the online policy and the frozen reference policy. In the RLHF scenario [23], the goal of RL is to align the model behavior without diverging too far from the initial model. However, during training the long-CoT reasoning model, the model distribution can diverge significantly from the initial model, thus this restriction is not necessary. Therefore, we will excude the KL term from our proposed algorithm.

# 2.4 Rule-based Reward Modeling

The use of reward model usually suffers from the reward hacking problem [2429]. Instead, we directly use the final accuracy of a verifiable task as the outcome reward, computed using the following rule:

$$
R ( \hat { y } , y ) = \left\{ \begin{array} { l l } { 1 , } & { \mathrm { i s \_ e q u i v a l e n t } ( \hat { y } , y ) } \\ { - 1 , } & { \mathrm { o t h e r w i s e } } \end{array} \right.
$$

where $y$ is the ground-truth answer and $\hat { y }$ is the predicted answer. This is proved to be an effective approach to activating the base model's reasoning capability, as shown in multiple domains such as automated theorem proving [3033], computer programming [3437], and mathematics competition [2].

# 3 DAPO

We propose the Decouple Clip and Dynamic sAmpling Policy Optimization (DAPO) algorithm. DAPO samples a group of outputs $\{ o _ { i } \} _ { i = 1 } ^ { G }$ for each question $q$ paired with the answer $a$ , and optimizes the policy via the following objective:

$$
\begin{array} { r l } { \mathcal { I } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ \sigma _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | \sigma _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \infty _ { i } } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \exp \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] } \\ { \mathrm { s . t . } \ } & { 0 < \left| \{ o _ { i } \mid \mathsf { i } \mathsf { s } _ { - } \mathsf { e q u i v a l e n t } ( a , o _ { i } ) \} \right| < G , } \end{array}
$$

where

$$
r _ { i , t } ( \theta ) = \frac { \pi _ { \theta } ( o _ { i , t } \mid q , o _ { i , < t } ) } { \pi _ { \theta _ { \mathrm { o l d } } } ( o _ { i , t } \mid q , o _ { i , < t } ) } , \quad \hat { A } _ { i , t } = \frac { R _ { i } - \mathrm { m e a n } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } { \mathrm { s t d } ( \{ R _ { i } \} _ { i = 1 } ^ { G } ) } .
$$

The ful agorim can be found in Algorithm. In this section we wiltroduc the key teniques asd with DAPO.

# 3.1 Raise the Ceiling: Clip-Higher

In our initial experiments using naive PPO [21] or GRPO [38], we observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses (Figure 2b). The sampled responses of certain groups tend to be nearly identical. This indicates limited exploration and early deterministic policy, which can hinder the scaling process.

We propose the Clip-Higher strategy to address this issue. Clipping over the importance sampling ratio is introduced in Clipped Proximal Policy Optimization (PPO-Clip) [21] to restrict the trust region and enhance thb Wn      epa  o h an exploitation'token more probable is much easier yet the probabilityof an unlikey exploration'token is too tightly bounded to be uplifted.

Concretely, when $\varepsilon = 0 . 2$ (the default value of most algorithms) and $\hat { A } _ { i , t } > 0$ (the system tries to increase the probability), consider two actions with probabilities $\pi _ { \theta _ { \mathrm { o l d } } } ( o _ { i } \ | \ q ) = 0 . 0 1$ and 0.9. The upper bounds of the increased probabilities $\pi _ { \boldsymbol { \theta } } ( o _ { i } \mid q )$ are 0.012 and 1.08, respectively $( \pi _ { \theta _ { \mathrm { o l d } } } \cdot ( 1 + \epsilon ) )$ . This implies that 'exploitation'tokens with a higher probability (e.g., 0.9) are not constrained to get even extremely larger probabilities ke0.99Conversely, forlow-probabilityexploration'tokens, achieving a non-trivialincreas in probability is considerably more challenging. Empiricaly, we also observe that the mean probability of up-clipped tokens is low: $\pi _ { \theta } ( o _ { i } \mid q ) < 0 . 2$ (Figure 3a). This finding supports our intuition that the upper clipping threshold indeed restricts the probability increase of low-probability 'explorationtokens, thereby potentially constraining the exploration of the system.

![](images/3.jpg)  
Figure 3 The mean up-clipped probability as well as the ratio of prompts with accuracy=1.

Adhering to the Clip-Higher strategy, we decouple the lower and higher clipping range as $\varepsilon _ { \mathrm { l o w } }$ and $\mathrm { \bar { c } h i g h }$ , as highlighted in Equation 10:

$$
\begin{array} { r l } { \mathcal { I } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ \sigma _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | \sigma _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \lfloor \sigma _ { i } \rfloor } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \exp \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] } \\ { \mathrm { s . t . } } & { 0 < \left| \{ o _ { i } \mid \mathbf { i s } _ { - } \mathbf { e q u i v a l e n t } ( a , o _ { i } ) \} \right| < G . } \end{array}
$$

We increase the value of $\varepsilon _ { \mathrm { h i g h } }$ to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy's entropy and facilitates the generation of more diverse samples. We keep $\varepsilon _ { \mathrm { l o w } }$ as it is, because increasing it will suppress the probability of these tokens to $0$ resulting in the collapse of the sampling space.

# 3.2 The More the Merrier: Dynamic Sampling

Existing RL algorithm suffers from the gradient-decreasing problem when some prompts have accuracy equal $\{ o _ { i } \} _ { i = 1 } ^ { G }$ reward, the resulting advantage for this group is zero. A zero advantage results in zero policy gradients, shrinking the magnitude and increasing the noise sensitivity of the batc gradient, thereby degrading sample efficiency. Empirically, the number of samples with accuracy equal to 1 continues to increase, as shown in Figure 3b. This means that the efective number of prompts in each batch keeps decreasing, which can lead to larger variance in gradient and dampens the gradient signals for model training.

T p  i l in Equation 11, leaving all prompts in the batch with effective gradients and keeping a consistent number of prompts. The sampling cost for each batch is dynamic. Before training, we keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1.

$$
\begin{array} { r l } { \mathcal { I } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \{ o _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | o _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \infty _ { i } } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , \ \exp \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] } \\ { \mathrm { s . t . } \ } & { 0 < \left| \{ o _ { i } \mid \mathrm { i s } _ { - } \mathrm { e q u i v a l e n t } ( a , o _ { i } ) \} \right| < G . } \end{array}
$$

![](images/4.jpg)  
(a) Entropy of actor model's generation probabilities.   
(b) Average length of actor model-generated responses   
FgrThe roy he robabil struio  hecomode as w s he hange resh.

Notethat this strategy dos not necessarily mpedetrainin effciency, because the generation time istypically dominated by the generation of long-tail samples if the RL system is synchronized and the generation stage is not pipelined. Besides, we find that with dynamic sampling the experiment achieves the same performance faster as shown in Figure 6.

# 3.3 Rebalancing Act: Token-Level Policy Gradient Loss

The original GRPO algorithm employs a sample-level loss calculation, which involves first averaging thelosses by token within each sample and then aggregating the losses across samples. In this approach, each sample is assigned an equal weight in the final loss computation. However, we find that this method of loss reduction introduces several challenges in the context of long-CoT RL scenarios.

Sinceal samples are assigned the same weight in the loss calculation, tokens within longer responses (which contain more tokens) may have a disproportionately lower contribution to the overall loss, which can lead to two adverse effects. First, for high-quality long samples, this effect can impede the model's ability to learn reasoning-relevant patterns within them. Second, we observe that excessively long samples often exhibit low-quality patterns such as gibberish and repetitive words.Thus, sample-level loss calculation, duetoits inability toefectively penaliz thoseundesirable patterns in long samples, leads toan healthy icrs entropy and response length, as shown in Figure 4a and Figure 4b.

Weintroduce aToken-level Policy Gradient Loss nthe long-CoT RL scenario toadress he abovemitations

$$
\begin{array} { r l } { \mathcal { T } _ { \mathrm { D A P O } } ( \theta ) = } & { \mathbb { E } _ { ( q , a ) \sim \mathcal { D } , \left\{ \boldsymbol { o } _ { i } \right\} _ { i = 1 } ^ { G } \sim \pi _ { \boldsymbol { \theta } _ { \mathrm { o d d } } } ( \cdot | \boldsymbol { q } ) } } \\ & { \left[ \frac { 1 } { \sum _ { i = 1 } ^ { G } | \boldsymbol { o } _ { i } | } \displaystyle \sum _ { i = 1 } ^ { G } \sum _ { t = 1 } ^ { \left. \boldsymbol { o } _ { i } \right. } \operatorname* { m i n } \left( r _ { i , t } ( \theta ) \hat { A } _ { i , t } , ~ \mathrm { c l i p } \Bigl ( r _ { i , t } ( \theta ) , 1 - \varepsilon _ { \mathrm { l o w } } , 1 + \varepsilon _ { \mathrm { h i g h } } \Bigr ) \hat { A } _ { i , t } \right) \right] , } \\ { \mathrm { s . t . } } & { 0 < \left| \left\{ O _ { i } ~ \mid \mathbf { i s } _ { - } \mathbf { e q u i v a l e n t } ( a , o _ { i } ) \right\} \right| < G . } \end{array}
$$

In this setting, longer sequences can have more infuence on the overall gradient update compared to shorter sequences. Moreover, from the perspectiveof individual tokens, ifa particulargeneration pattern can led to an increase or decrease in reward, it will be equally prompted or suppressed, regardless of the length of the response in which it appears.

# 3.4 Hide and Seek: Overlong Reward Shaping

In RL training, we typically set a maximum length for generation, with overlong samples truncated accordingly. We find that improper reward shaping for truncated samples can introduce reward noise and significantly disrupt the training process.

![](images/5.jpg)  
FuTheay  theacor mod AMEanhe ry   probil, o be after applying Overlong Reward Shaping strategy.

By default, we assign a punitive reward to truncated samples. This approach may introduce noise into the training process, as a sound reasoning process can be penalized solely due to its excessive length. Such penalties can potentially confuse the model regarding the validity of its reasoning process.

Toinvestigate the impact of this reward noise, we first apply an Overlong Filtering strategy which masks the loss of truncated samples. We find that this approach significantly stabilizes training and enhances performance, as demonstrated in Figure 5.

Input initial policy model $\pi _ { \theta }$ ; reawrd model $R$ ; task prompts $\mathcal { D }$ ; hyperparameters $\varepsilon _ { 1 \circ w } , \varepsilon _ { \mathrm { h i g h } }$ EPY   
1: for $\mathrm { s t e p } = 1 , . . . , \mathrm { M }$ do   
2: Sample a batch $\mathcal { D } _ { b }$ from $\mathcal { D }$   
3: Update the old policy model $\pi _ { \theta _ { o l d } }  \pi _ { \theta }$   
4: Sample $G$ outputs $\{ o _ { i } \} _ { i = 1 } ^ { G } \sim \pi _ { \theta _ { \mathrm { o l d } } } ( \cdot | q )$ for each question $q \in \mathcal { D } _ { b }$   
5: Compute rewards $\{ r _ { i } \} _ { i = 1 } ^ { G }$ for each sampled output $o _ { i }$ by running $R$   
6: Filter out $o _ { i }$ and add the remaining to the dynamic sampling buffer (Dynamic Sampling Equation (11))   
7: if buffer size $n _ { b } < N$ :   
8: continue   
9: For each $o _ { i }$ in the buffer, compute $\hat { A } _ { i , t }$ for the $t$ -th token of $o _ { i }$ (Equation (9))   
10: for iteration $= 1$ , …, $\mu$ do   
11: Update the policy model $\pi _ { \theta }$ by maximizing the DAPO objective (Equation (8))   
Output $\pi _ { \theta }$

Furthermore, we propose Soft Overlong Punishment (Equation 13), a length-aware penalty mechanism designed to shape the reward for truncated samples. Specifically, when the response length exceeds the predefined maxiu value, we efne pumen intervalWithin thisnterval, the longer he response,he reat the punishment it receives.This penalty is added to the original rule-based correctness reward therebysialing to the model to avoid excessively long responses.

$$
R _ { \mathrm { l e n g t h } } ( y ) = \left\{ \begin{array} { l l } { 0 , } & { | y | \leq L _ { \mathrm { m a x } } - L _ { \mathrm { c a c h e } } } \\ { \frac { \left( L _ { \mathrm { m a x } } - L _ { \mathrm { c a c h e } } \right) - | y | } { L _ { \mathrm { c a c h e } } } , } & { L _ { \mathrm { m a x } } - L _ { \mathrm { c a c h e } } < | y | \leq L _ { \mathrm { m a x } } } \\ { - 1 , } & { L _ { \mathrm { m a x } } < | y | } \end{array} \right.
$$

![](images/6.jpg)  
Figure 6 The training progress before and after applying dynamic sampling on a baseline setting.

# 3.5 Dataset Transformation

Our dataset is sourced from the web and official competition homepages through a combination of web scraping and manual annotation. The answers of math dataset typically come in a variety of formats, such as expression, formula and number, which makes it challenging to design comprehensive rules to parse them. To provide accurate reward signals using rules and minimize errors introduced by formula parsers, inspired by AIME, we select and transform the answers into integers, which are easy to parse. For example, if the original answer is expressed in the form of $\frac { a + { \sqrt { b } } } { c }$ , we instruct the LLM to modify the question so that the expected answer becomes $a + b + c$ . After selection and transformation, we obtained the DAPO-Math-17K dataset, which consists of 17K prompts, each paired with an integer as the answer.

# 4 Experiments

# 4.1 Training Details

In this work, we focus specifically on mathematical tasks to evaluate our algorithm, which can be readily transferred to other tasks. We adopt the verl framework [20] for training. We use naive GRPO [38] as our baseline algorithm and estimate advantages using group reward normalization.

For hyper-parameters, we utilize the AdamW [39] optimizer with a constant learning rate of $1 \times 1 0 ^ { - 6 }$ incorporating a lnear war-up over 20 rollout steps.For rollout, the prompt batch size is 512 and we sample 16 responses for each prompt. For training, the mini-batch size is set to 512, i.e., 16 gradient updates for each rollout step. For Overlong Reward Shaping, we set the expected maximum length as 16,384 tokens and allocate additional 4,096 tokens as the soft punish cache. Therefore, the maximum number of tokens for generation is set to 20,480 tokens. As for the Clip-Higher mechanism, we set the clipping parameter $\varepsilon _ { \mathrm { l o w } }$ to 0.2 and $\varepsilon _ { \mathrm { h i g h } }$ to 0.28, which effectively balance the trade-off between exploration and exploitation. For evaluation on AIME, we repeat the evaluation set for 32 times and report avg@32 for results stability. The inference hyperparameters of evaluation are set to temperature 1.0 and topp 0.7.

# 4.2 Main Results

Experiments on AIME 2024 demonstrate that DAPO has successfully trained the Qwen-32B Base model into a powerful reasoning model, achieving performance superior to DeepSeek's experiments on Qwen2.5-32B using the R1 approach. In Figure 1, we observe a substantial improvement of performance on AIME 2024, with accuracy increasing from near $0 \%$ to $5 0 \%$ . Notably, this improvement is achieved with only $5 0 \%$ of the training steps required by DeepSeek-R1-Zero-Qwen-32B.

We analyze the contributions of each training technique in our methodology, as detailed in Table 1. The observed improvements demonstrate the effectiveness of these techniques in RL training, each contributing several accuracy points in AIME 2024. Notably, given the vanilla GRPO setting, only $3 0 \%$ accuracy can be reached by training from a Qwen2.5-32B base model.

Table 1 Main results of progressive techniques applied to DAPO   

<table><tr><td>Model</td><td>AIME24avg@32</td></tr><tr><td>DeepSeek-R1-Zero-Qwen-32B</td><td>47</td></tr><tr><td>Naive GRPO</td><td>30</td></tr><tr><td>+ Overlong Filtering</td><td>36</td></tr><tr><td>+ Clip-Higher</td><td>38</td></tr><tr><td>+ Soft Overlong Punishment</td><td>41</td></tr><tr><td>+ Token-level Loss</td><td>42</td></tr><tr><td>+ Dynamic Sampling (DAPO)</td><td>50</td></tr></table>

For token-level loss, although it brings less performance improvement, we fnd it enhances training stablity and makes the length increase more healthily.

When applying Dynamic Sampling, although more data needs to be sampled due to the filtering out of zero-gradient data, the overall training time is not signifcantly affected.As shown in Figure 6, although the number f sampling instances increases, the model's convergence time is even reduced, due to fewer training steps required.

# 4.3 Training Dynamics

Reinforcement learning on large language models is not only a cutting-edge research direction but also an intrinsically complex systems engineering challenge, characterized by the interdependence of its various subsystems. Modifications to any single subsystem can propagate through the system, leading to unforeseen consequences due to the intricate interplay among these components. Even seemingly minor changes in initial conditions, such as variations in data and hyperparameters, can amplify through iterative reinforcement learning processes, yielding substantial deviations in outcomes. This complexity often confronts researchers with a dilemma: even after meticulous analysis and wel-foundedexpectations that a modification wll enhance spespects the traini process,the actual esults frequent diverge rom thentipated trajey. Therefore, monitoring of key intermediate results during experimentation is essential for swiftly identifying the sources of discrepancies and, ultimately, for refining the system.

The Length of Generated Responses is a metric closely related to training stability and performance, as shown in Figure 7a. The increase in length provides the model with a larger space for exploration, allowing more complex reasoning behaviors to be sampled and gradually reinforced through training. However, it is important to note that length does not always maintain a continuous upward trend during training. In some considerable periods, it can exhibit a trend of stagnation or even decline, which has also been demonstrated in [2]. We typically use length in conjunction with validation accuracy as indicators to assess whether an experiment is deteriorating.

•The Dynamics of Reward during training has always been one of the crucial monitoring indicators in reinforcement learning, as shown in Figure 7b. In the majority of our experiments, the trend of reward increase is relatively stable and does not fuctuate or decline significantly due to adjustments in experimental settings. This indicates that, given a reliable reward signal, language models can robustly fit the distribution of training set. However, we find that the final reward on the training set often exhibits little correlation with the accuracy on the validation set, which indicates overfitting to the training set.

•The Entropy of the Actor Model and Generation Probability are related to the model's exploration capability and are key metrics that we closely monitor in our experiments. Intuitively, the model's entropy needs to be maintained within an appropriate range. An excessively low entropy indicates that the probability distribution is overly sharp, leading to a loss of exploration capability. Conversely, an excessively high entropy is often associated withssues of over-exploration such as gibberish and repetitive generation. For the generation probability, the situation is exactly the opposite. As demonstrated in Section 3.1, by applying the Clip-Higher strategy, we effectively addressed the issue of entropy collapse. In subsequent experiments, we find that maintaining a slow upward trend in entropy is conducive to the improvement of model performance, shown in Figure 7c and Figure 7d.

![](images/7.jpg)  
FuThe merurve response engh, rewar scoregnerati entropy an the mean probabily  DAPO, which show the dynamic of RL training and serveas esential monitoring indicators toidentiy potentialissues.

# 4.4 Case Study

During the RL training process, we observe an interesting phenomenon: the reasoning patterns of the actor mode evolve dynamically over time. Specifically, the algorithm not only reinforces existing reasoning patterns that facilitate corect problem-solving but also gradually gives rise to entirely new modes of reasoning that were initially absent. This finding reveals the adaptability and exploration capability of RL algorithms and offers new insights into the learning mechanisms of the model.

For examplein the arl agemoel trainithere wa irtually rec  eckng and i onprevious reasoning steps.However, as raining progresses, the modelexhibits distinct behaviors f retin and backtracking, as shown in Table . This observation sheds light on further exploration into interpreting the emergence of reasoning abilities during RL, which we leave for future research.

# 5 Conclusion

In this paper, we release a fully open-sourced system for large-scale LLM RL, including algorithm, code infrastructure, and dataset. The system achieves state-of-the-art large-scale LLM RL performance (AIME 50 using Qwen-32B pretrained model). We propose the Decoupled Clip and Dynamic sAmpling Policy

# Question:

Given that the base $A B C$ of the tetrahedron $S - A B C$ is an equilateral triangle, the projection $H$ EY of point $A$ on the face $S B C$ is the orthocenter of $\triangle S B C$ , the dihedral angle $H - A B - C$ is $3 0 ^ { \circ }$ , and $S A = 2$ , find the volume of the tetrahedron. The answer is in the form m , so give the value of $k + m$ .

# Response:

Let us consider the given problem: We need to determine .….

Next, let $S$ have coordinates $( x _ { 0 } , y _ { 0 } , z _ { 0 } )$ . Since $S A \ = \ 2$ , the distance formula gives us $\sqrt { ( x _ { 0 } ) ^ { 2 } + ( y _ { 0 } ) ^ { 2 } + ( z _ { 0 } ) ^ { 2 } } = 2$ , so we can write $x _ { 0 } ^ { 2 } + y _ { 0 } ^ { 2 } + z _ { 0 } ^ { 2 } = 4$ . Now, remember that $H$ is the orthogonal projection of

However, wait a moment, let's rethink about the dihedral angle involving planes in a more thoughtful geometric way. Consider the plane $\alpha _ { 1 } = A B C$ , which lies entirely on the xy coordinate plane (as $z = 0$ ). Let the plane $\alpha _ { 2 } = S B C$ . The point $A$ projected perpendicularly to plane $\alpha _ { 2 }$ lands on $H$ . The line $l = A B$ …

Table 2 Emergence of Reflective Behavior in Reinforcement Learning

Optimization (DAPo) algorithm, and introduce 4 key techniques to make RL powerfully effective and efficient in the long-CoT RL scenario. Additionally, by open-sourcing the training code and dataset, we provide the broader research community and society with practical access to a scalable reinforcement learning solution, enabling all to benefit from these advancements.

# Contributions

# Project Lead

Qiying Yu1,2,4

# Algorithm

Qiying $\mathrm { Y u ^ { 1 , 2 , 4 } }$ , Zheng Zhang1, Ruofei Zhu $^ { 1 }$ , Yufeng Yuan $^ { 1 }$ , Xiaochen Zuo $^ { 1 }$ , Yu Yue $^ { 1 }$

# Infrastructure\*

Weinan D $^ { 1 , 2 , 4 }$ , Tiantian Fan $^ { 1 }$ , Gaohong Liu $^ { 1 }$ , Juncai Liu $\bot$ , Lingjun Liu $^ { - 1 }$ , Xin Liu $\bot$ , Haibin Lin $^ { 1 }$ , Zhiqi Lin $^ { - 1 }$ Bole $\mathrm { M a ^ { 1 } }$ , Guangming Sheng $^ { 1 , 3 }$ , Yuxuan Tong $^ { 1 , 2 , 4 }$ , Qiying Yu $^ { 1 , 2 , 4 }$ , Chi Zhang1, Mofan Zhang $^ { 1 }$ , Ru Zhang1, Wang Zhang1, Hang Zhu1, Jinhua Zhu1

\*Last-Name in Alphabetical Order

# Dataset

Jaze Chen1, Jiangjie Chen $^ { 1 , 4 }$ , Chengyi Wang $^ { 1 }$ , Hongli Yu $^ { 1 , 2 , 4 }$ , Yuxuan Song $^ { 1 , 2 , 4 }$ , Xiangpeng Wei $^ { 1 }$ , Qiying $\mathrm { Y u ^ { 1 , 2 , 4 } }$

# Supervision

Hao Zhou2,4, Jingjing Liu $^ { 2 , 4 }$ , Wei-Ying Ma $^ { 2 , 4 }$ , Ya-Qin Zhang $^ { 2 , 4 }$ , Lin Yan $^ { 1 , 4 }$ , Mu Qiao $^ { 1 , 4 }$ , Yonghui Wu $^ { 1 }$ , Mingxuan Wang1,4

# Affiliation

1ByteDance Seed   
2Institute for AI Industry Research (AIR), Tsinghua University   
$^ 3$ The University of Hong Kong   
4SIA-Lab of Tsinghua AIR and ByteDance Seed

# Acknowledgments

We thank Zhengyin Du, Shengding Hu, Kai Shen, Tianyang Zhan, Zhen Xiao, Renjie Zheng, Li Han, Kaihua Jiang as well as other colleagues at ByteDance for their support for the DAPo project.