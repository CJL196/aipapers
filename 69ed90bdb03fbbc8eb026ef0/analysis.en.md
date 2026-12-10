# 1. Bibliographic Information

## 1.1. Title
The title of the paper is "VQ-Insight: Teaching VLMs for AI-Generated Video Quality Understanding via Progressive Visual Reinforcement Learning". This indicates the central topic is developing a method to teach Vision-Language Models (VLMs) how to understand and assess the quality of AI-generated videos using a specific training strategy called Progressive Visual Reinforcement Learning.

## 1.2. Authors
The authors are Xuanyu Zhang, Weiqi Li, and Junhang Ji. They are affiliated with the School of Electronic and Computer Engineering, Peking University, and ByteDance Inc. This suggests a collaboration between academia and industry, likely leveraging ByteDance's resources in video generation and Peking University's academic rigor.

## 1.3. Journal/Conference
The paper is currently available as a preprint on arXiv (arXiv:2506.18564). The "Published at (UTC)" timestamp is 2025-06-23T12:20:14.000Z. Since it is a recent arXiv submission, it has not yet been officially published in a journal or conference at the time of this analysis, but it is in the field of Computer Vision and Machine Learning.

## 1.4. Publication Year
The publication year is 2025.

## 1.5. Abstract
The paper addresses the challenge of evaluating the quality of AI-generated content (AIGC) videos. Existing methods often rely on supervised finetuning of VLMs, which requires large-scale annotated datasets and decouples understanding from generation. The authors propose VQ-Insight, a reasoning-style VLM framework. Its core methodology involves a progressive video quality learning scheme (combining image quality warm-up, task-specific temporal learning, and joint optimization with the video generation model) and the design of multi-dimension scoring rewards, preference comparison rewards, and temporal modeling rewards. The main results show that VQ-Insight outperforms state-of-the-art baselines in preference comparison, multi-dimension scoring, and natural video scoring, and improves video generation tasks.

## 1.6. Original Source Link
The paper is available on arXiv. The status is "preprint".
Link: https://arxiv.org/abs/2506.18564
PDF Link: https://arxiv.org/pdf/2506.18564v1

# 2. Executive Summary

## 2.1. Background & Motivation
The core problem is the reliable evaluation of AI-generated video quality. As text-to-video models (like Sora, Runway Gen-2) become powerful, the videos they produce often suffer from unnaturalness, consistency errors, and poor alignment with human preferences. Reliable evaluation is crucial for fine-grained manipulation and for Reinforcement Learning with Human Feedback (RLHF) to guide generation models.

Prior research has limitations:
1.  **Limited Generalization:** Existing methods often rely on supervised finetuning (SFT), which forces the model to regress scores or judge preferences based on massive, static datasets. This diminishes the model's general reasoning ability.
2.  **Data Scarcity:** Constructing large-scale annotated benchmarks (e.g., 182k samples in) is resource-intensive and hard to keep up with the rapid evolution of generation models.
3.  **Decoupling:** There is a lack of effective interaction between the quality assessment model (the "critic") and the video generation model (the "actor"). They are trained separately, so the critic doesn't dynamically improve as the generator gets better.

    The paper's entry point is to use Group Relative Policy Optimization (GRPO), a reinforcement learning method that eliminates the need for a separate critic model and explicit reasoning processes during training. This allows for efficient learning with less data and better generalization.

## 2.2. Main Contributions / Findings
The primary contributions are:
1.  **VQ-Insight Framework:** A reasoning-style VLM for AIGC video quality understanding that can simulate human preferences and perform multi-dimension scoring with limited data.
2.  **Progressive Learning Scheme:** A three-stage training pipeline:
    *   **Image Scoring Warm-up:** Teaches the model basic spatial understanding and response formats.
    *   **General Task-Specific Temporal Learning:** Introduces temporal modeling and specific tasks (natural video scoring, AIGC multi-dimension scoring, preference comparison).
    *   **United Finetuning:** Jointly optimizes the generation model and the understanding model, allowing them to improve each other.
3.  **Reward Design:** Specific rewards for multi-dimension scoring, preference comparison, temporal modeling, and length control to enhance generalization and specialization.
4.  **Superior Performance:** Extensive experiments show VQ-Insight outperforms SOTA methods in preference comparison, multi-dimension scoring, and natural video scoring. It also effectively improves video generation models when used for alignment.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp several key concepts:

*   **AI-Generated Content (AIGC):** Refers to content like images, videos, and text created by artificial intelligence models, specifically generative models like Diffusion Models or Transformers.
*   **Vision-Language Models (VLMs):** Deep learning models that can process and understand both visual information (images/videos) and textual language simultaneously. They combine the visual perception of computer vision models with the reasoning capabilities of Large Language Models (LLMs). Examples include GPT-4V, CLIP, or Qwen-VL.
*   **Reinforcement Learning (RL):** A machine learning paradigm where an agent learns to make decisions by performing actions in an environment and receiving feedback in the form of rewards or penalties. The goal is to maximize cumulative reward.
*   **Group Relative Policy Optimization (GRPO):** A specific RL algorithm designed for LLMs/VLMs. Unlike PPO (Proximal Policy Optimization), which requires a separate "critic" model to estimate value, GRPO estimates the advantage by comparing the rewards of a group of candidate outputs generated by the model itself. This makes it more efficient and easier to implement as it doesn't require training a separate value network.
*   **Direct Preference Optimization (DPO):** An algorithm for aligning generative models with human preferences. It directly optimizes the policy to increase the probability of generating preferred outputs over non-preferred ones without explicitly learning a separate reward model. It is often used in the context of RLHF.
*   **Chain-of-Thought (CoT):** A prompting technique where the model is encouraged to generate intermediate reasoning steps before arriving at a final answer. This helps improve performance on complex tasks.
*   **Supervised Fine-Tuning (SFT):** The process of taking a pre-trained model and training it further on a specific labeled dataset to adapt it to a particular task (e.g., training a general VLM to output video quality scores).

## 3.2. Previous Works
The paper discusses several key areas of prior work:

*   **VLM-based Video Quality Understanding:** Methods like `VideoScore` (He et al. 2024) and `VisionReward` (Xu et al. 2024a) have successfully used VLMs for video quality assessment. `VideoScore` finetunes VLMs on a large dataset (VideoFeedback) to output scores. `VisionReward` uses a hierarchical framework to capture fine-grained preferences. These methods rely heavily on SFT and large datasets.
*   **Preference Learning in Generative Models:** Methods like `VideoDPO` (Liu et al. 2025c) and `VideoAlign` (Liu et al. 2025b) use preference data to align video generation models. `VideoAlign` constructed a massive 182k dataset. These methods often depend on the accuracy of a separate reward model.

**Critical Formula from Related Work (DPO):**
The paper mentions using the approach of `DiffusionDPO` (Wallace et al. 2024) for the "United Finetuning" stage. The core idea of DPO is to maximize the likelihood of the preferred output relative to the dispreferred output. The standard DPO objective for language models is:
\$
\mathcal{L}_{DPO}(\pi_\theta; \pi_{ref}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \left( \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right) \right]
\$
where $\pi_\theta$ is the trainable policy, $\pi_{ref}$ is the reference model, $y_w$ is the preferred output, $y_l$ is the dispreferred output, and $\beta$ is a temperature parameter. This formula is crucial because the paper adapts this logic for diffusion models in its "United Finetuning" stage.

## 3.3. Technological Evolution
The field has evolved from simple, non-learnable metrics (like PSNR or SSIM) to deep learning-based metrics, and now to VLM-based metrics. The shift is moving from:
1.  **Traditional Metrics:** Focused on pixel-level differences (PSNR) or structural similarity (SSIM), which often don't correlate well with human perception for AIGC.
2.  **Deep Learning Metrics:** Using CNNs to predict quality scores (e.g., IQA methods).
3.  **VLM-based SFT:** Using powerful VLMs finetuned on labeled datasets to provide scores or rankings. This improved interpretability but required massive data and hurt generalization.
4.  **RL-based VLMs (Current State):** Using reinforcement learning (like GRPO) to teach VLMs quality assessment. This allows learning with less data, preserves general reasoning, and enables dynamic interaction with generators. This paper sits at the forefront of this latest shift.

## 3.4. Differentiation Analysis
Compared to previous works, VQ-Insight differentiates itself in three main ways:
1.  **Training Paradigm:** Instead of SFT (regressing scores), it uses GRPO (learning via rewards). This is a key distinction. SFT forces the model to memorize scores, while GRPO encourages the model to "discover" how to evaluate quality to maximize rewards, preserving its general capabilities.
2.  **Progressive Learning:** It doesn't just train on video data from the start. It uses a curriculum: Image Warm-up -> Video Temporal Learning -> Joint Optimization. This addresses the instability of training directly on complex video tasks.
3.  **Coupled Optimization:** Unlike methods that train a static reward model, VQ-Insight performs "United Finetuning." It alternates between improving the video generator (using the VLM as a judge) and improving the VLM judge (using the generator's new outputs). This creates a feedback loop where both models improve together.

# 4. Methodology

## 4.1. Principles
The core principle of VQ-Insight is to treat video quality assessment as a reasoning task that can be learned via reinforcement learning. The authors hypothesize that "reinforcement learning can be employed throughout the entire optimization process" as a heuristic and self-discovery training approach. Instead of telling the model "this video has a score of 8/10" (SFT), the model is encouraged to generate a score and reasoning. If the score is close to the ground truth (or the preference is correct), it receives a reward. The model then adjusts its policy to get more rewards.

The theoretical basis relies on **Group Relative Policy Optimization (GRPO)**. GRPO is chosen because it is an "outcome-driven" method. It doesn't need an explicit critic model to estimate the value of a state. Instead, it samples a group of outputs for the same input and compares their rewards relative to the group mean. This is particularly suitable for VLMs where training a separate value head is computationally expensive and complex.

## 4.2. Core Methodology In-depth (Layer by Layer)

The methodology is structured into three distinct stages, forming a progressive learning curriculum.

### Stage 1: Image Scoring Warm-up
The goal of this stage is to prepare the VLM for the more complex video tasks. Videos are essentially sequences of images, so understanding image quality is a prerequisite. This stage helps the model learn the required response format (reasoning inside $<think>$ tags, score inside $<answer>$ tags) and shifts its focus from high-level semantics (e.g., "a dog playing") to low-level visual details (e.g., "blur, noise").

**Process:**
1.  **Input:** An image $I$ and a prompt asking for a quality score.
2.  **Output:** The VLM generates a response containing reasoning and a predicted score $s_i^{pred}$.
3.  **Reward Calculation:** Two rewards are computed.
    *   **Format Reward:** Checks if the output follows the required XML-like tag structure.
    *   **Image Scoring Reward:** This is the core reward for learning quality. It is calculated using the $\ell_1$-norm (Manhattan distance) between the predicted score and the ground truth score $s^{gt}$.

        The formula for the image scoring reward $r_i^{score}$ is:
    \$
    r_i^{score} = 1 - \| s_i^{pred} - s^{gt} \|_1
    \$
    Here, $\| \cdot \|_1$ represents the absolute difference. If the prediction is perfect, the reward is 1. If the difference is 1 (e.g., predicting 7 when it's 8), the reward is 0. If the difference is larger, the reward becomes negative, penalizing the model.

4.  **Optimization:** The GRPO algorithm uses these rewards to update the VLM's policy. The model learns that producing accurate scores (and correct formatting) leads to higher rewards.

### Stage 2: General Task-Specific Temporal Learning
Once the model understands image quality, it moves to video tasks. This stage introduces the temporal dimension (motion, consistency) and handles specific tasks: natural video quality assessment, AIGC multi-dimension scoring, and AIGC preference comparison.

**Temporal Modeling Reward:**
To ensure the model actually "sees" the temporal order of frames and isn't just judging based on static appearance, a unique reward is designed.
1.  **Input:** A video $V$ with frames in sequential order $F_{seq}$.
2.  **Shuffling:** The frames are randomly shuffled to create a corrupted video $F_{rand}$.
3.  **Comparison:** The model is asked to answer a question (e.g., "What is the quality score?") for both the sequential video and the shuffled video.
4.  **Reward Calculation:** The model should answer correctly for the sequential video but fail for the shuffled one (since the motion is broken). Let $w_i^{seq}$ be the probability of the correct answer for the sequential video and $w_i^{rand}$ for the shuffled one.

    The temporal reward $r_i^{temp}$ is given as:
    \$
    r_i^{temp} = \alpha \ \text{if } w_i^{seq} > \mu \cdot w_i^{rand}, \text{ else } 0
    \$
    Here, $\alpha$ is a reward value (set to 0.3) and $\mu$ is a threshold (set to 0.8). If the model is significantly more confident in the correct answer for the sequential video compared to the shuffled one, it gets a reward. This forces the model to pay attention to temporal coherence.

**Length Control Reward:**
To prevent the model from generating excessively long or short reasoning (which can be inefficient or lack detail), a length control reward is introduced.
\$
r_i^{len} = \gamma \text{ if } l_{min} < \text{len}(o_i) < l_{max}, \text{ else } 0
\$
Where $\gamma$ is the reward value (0.1), and $l_{min}, l_{max}$ are the acceptable length bounds (320 and 512 tokens). The authors note this led to an "aha moment" where the model started paying more attention to temporal modeling.

**Multi-Dimension Scoring Reward:**
For AIGC videos, quality is multi-faceted. The model is trained to score three dimensions: Spatial Quality, Temporal Quality, and Text-Video Alignment.
1.  **Input:** A video and a text prompt.
2.  **Output:** A set of $M$ predicted scores $\{v_{i,j}^{pred}\}_{j=1}^M$.
3.  **Reward Calculation:** Similar to the image stage, the reward is based on the $\ell_1$-norm difference from the ground truth scores $\{v_j^{gt}\}$ for each dimension.

    \$
    r_i^{multd} = 1 - \sum_{j=1}^M \lambda_j \| v_{i,j}^{pred} - v_j^{gt} \|_1
    \$
    $\lambda_j$ is a weight for each dimension. This encourages the model to accurately assess all aspects of the video.

**Preference Comparison Reward:**
Instead of absolute scores, the model is often asked to compare two videos, A and B, and choose which one is better.
1.  **Input:** Two videos (Video A, Video B) and a prompt asking "Which video is better?".
2.  **Output:** The model predicts a choice $c_i^{pred}$ (e.g., "Video A").
3.  **Reward Calculation:** A simple binary reward is used.

    \$
    r_i^{comp} = 1 \text{ if } c_i^{pred} = c^{gt}, \text{ else } 0
    \$
    Where $c^{gt}$ is the ground truth preference. This is also used for auxiliary VQA tasks (answering yes/no questions about the video).

### Stage 3: United Finetuning of Generation and Understanding
This is the most innovative stage. It couples the VLM (the judge, $\mathcal{D}_\theta$) with a video generation model (the actor, $\mathcal{G}_\theta$). The goal is to improve both simultaneously.

**Process:**
1.  **Generation:** The video generator $\mathcal{G}_\theta$ produces $N$ candidate videos $\mathcal{X} = \{\hat{x}_1, \hat{x}_2, \dots, \hat{x}_N\}$ for a given prompt.
2.  **Evaluation & Pairing:** The VLM judge $\mathcal{D}_\theta$ (from Stage 2) compares all pairs of these videos to determine preferences. It identifies the "winner" ($x^w$) and "loser" ($x^l$) for each pair, forming a preference set $\mathcal{C} = \{(x^w, x^l)_k\}_{k=1}^K$.
3.  **Generator Optimization (DPO):** The generator $\mathcal{G}_\theta$ is updated using Direct Preference Optimization (DPO). The loss function for the diffusion model is adapted from `DiffusionDPO`.

    The loss function $\ell_{dpo}$ is defined as:
    \$
    \begin{array}{r l r}
    & & { \ell _ { d p o } = - \mathbb { E } _ { ( \pmb { x } ^ { w } , \pmb { x } ^ { l } ) \in \mathcal { C } , \pmb { x } _ { t } ^ { w } , \pmb { x } _ { t } ^ { l } , t \sim \mathcal { U } ( 0 , T ) } \log \sigma ( - \Gamma ( \lambda _ { t } ) ( } \\
    & & { \| \epsilon ^ { w } - \mathcal { G } _ { \theta } ( \pmb { x } _ { t } ^ { w } , t ) \| _ { 2 } ^ { 2 } - \| \epsilon ^ { w } - \mathcal { G } _ { r e f } ( \pmb { x } _ { t } ^ { w } , t ) \| _ { 2 } ^ { 2 } } \\
    & & { - ( \| \epsilon ^ { l } - \mathcal { G } _ { \theta } ( \pmb { x } _ { t } ^ { l } , t ) \| _ { 2 } ^ { 2 } - \| \epsilon ^ { l } - \mathcal { G } _ { r e f } ( \pmb { x } _ { t } ^ { l } , t ) \| _ { 2 } ^ { 2 } ) ) ) , }
    \end{array}
    \$
    This formula compares the noise prediction error of the current model $\mathcal{G}_\theta$ versus a reference model $\mathcal{G}_{ref}$ for the winner ($x^w$) and loser ($x^l$). The goal is to make the model predict noise more accurately (lower error) for the winner than the loser, effectively learning to generate videos that the VLM judge prefers. $\epsilon$ is the noise, $t$ is the timestep, and $\sigma$ is the logistic sigmoid function.

4.  **Judge Update:** After the generator improves, it generates new samples. The VLM judge $\mathcal{D}_\theta$ is then finetuned (using the strategy from Stage 2) on these new, higher-quality samples. This updates the judge to $\mathcal{D}_\theta'$, making it a more specialized critic for the improved generator.
5.  **Iteration:** This process repeats, creating a virtuous cycle where the generator produces better videos, and the judge becomes better at discerning quality.

    The following figure (Figure 2 from the original paper) illustrates the three stages of the VQ-Insight framework:

    ![该图像是一个示意图，展示了VQ-Insight框架中的三个步骤：初始策略模型、任务特定数据和奖励设计，以及视频生成模型。其中，步骤涉及图像评分引导、任务特定学习和生成理解的统一微调。图中展示了不同奖励机制的构建和评估流程。](images/2.jpg)
    *该图像是一个示意图，展示了VQ-Insight框架中的三个步骤：初始策略模型、任务特定数据和奖励设计，以及视频生成模型。其中，步骤涉及图像评分引导、任务特定学习和生成理解的统一微调。图中展示了不同奖励机制的构建和评估流程。*

# 5. Experimental Setup

## 5.1. Datasets
The experiments utilize a variety of datasets to cover different aspects of video quality assessment.

*   **KonIQ (7k images):** Used in Stage 1 for image scoring warm-up. It is a dataset for blind image quality assessment, providing MOS (Mean Opinion Score) labels.
*   **Preference Comparison Data (2k videos + 1k VQA):** Used in Stage 2 for the preference comparison task. This includes 2k comparison videos and 1k Visual Question Answering data from the VisionReward paper (Xu et al. 2024a).
*   **LGVQ:** Used for AIGC multi-dimension scoring. It provides labels for spatial quality, temporal quality, and text-video alignment.
*   **LSVQ:** Used for natural video scoring. It's a large-scale video quality database with MOS labels.
*   **VidProm (5k prompts):** Used in Stage 3 for united finetuning. It provides text prompts for the video generation model.
*   **Evaluation Datasets:**
    *   **GenAI & MonetBench:** Used to evaluate preference comparison.
    *   **LIVE-VQC, KonViD-1k:** Used to evaluate natural video scoring.

**Data Example:**
The paper provides an example of a preference comparison task (Figure 3). The input is two videos (Video A and Video B) and a prompt. The model's output includes reasoning (e.g., "Video A seems slightly more polished...") and a final choice ($<answer> Video A </answer>$).

The following figure (Figure 3 from the original paper) shows an example of the model performing a preference comparison task:

![该图像是示意图，展示了两组不同环境下的花朵生长过程。左侧为在阳光明媚的环境中，右侧为在混凝土间隙中的花朵生长，反映了植物生存能力的对比。](images/3.jpg)
*该图像是示意图，展示了两组不同环境下的花朵生长过程。左侧为在阳光明媚的环境中，右侧为在混凝土间隙中的花朵生长，反映了植物生存能力的对比。*

## 5.2. Evaluation Metrics
The paper uses several standard metrics for evaluation.

1.  **Preference Selection Accuracy:**
    *   **Conceptual Definition:** This metric measures how often the model's choice in a pairwise comparison matches the ground truth human preference. It is the primary metric for evaluating preference comparison tasks.
    *   **Mathematical Formula:**
        \$
        \text{Accuracy} = \frac{\text{Number of Correct Predictions}}{\text{Total Number of Comparisons}}
        \$
    *   **Symbol Explanation:** The numerator counts the instances where the model's predicted preference (e.g., "Video A") matches the ground truth label. The denominator is the total number of video pairs evaluated.

2.  **Pearson Linear Correlation Coefficient (PLCC):**
    *   **Conceptual Definition:** PLCC measures the linear correlation between the predicted scores and the ground truth MOS scores. It evaluates the accuracy of the score predictions.
    *   **Mathematical Formula:**
        \$
        r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}
        \$
    *   **Symbol Explanation:** $x_i$ and $y_i$ are the predicted and ground truth scores for the $i$-th sample. $\bar{x}$ and $\bar{y}$ are the means of the predicted and ground truth scores, respectively.

3.  **Spearman Rank-order Correlation Coefficient (SRCC):**
    *   **Conceptual Definition:** SRCC measures the monotonic relationship between the predicted scores and ground truth scores. It assesses how well the model ranks the videos in the same order as humans, regardless of the exact score values.
    *   **Mathematical Formula:**
        \$
        \rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}
        \$
    *   **Symbol Explanation:** $d_i$ is the difference between the ranks of the $i$-th sample in the two sets of scores. $n$ is the number of samples.

4.  **Kendall Rank-order Correlation Coefficient (KRCC):**
    *   **Conceptual Definition:** KRCC measures the ordinal association between two measured quantities. It is another rank-based metric that counts concordant and discordant pairs.
    *   **Mathematical Formula:**
        \$
        \tau = \frac{(\text{number of concordant pairs}) - (\text{number of discordant pairs})}{\binom{n}{2}}
        \$
    *   **Symbol Explanation:** $n$ is the number of samples. A pair is concordant if the ranks for both elements agree in order; otherwise, it is discordant.

## 5.3. Baselines
The paper compares VQ-Insight against several strong baselines:
*   **VQAScore, VideoScore, VisionReward, VideoReward:** SOTA VLM-based methods for video quality assessment.
*   **Qwen-SFT:** A baseline using the same base model (Qwen) but trained with standard Supervised Fine-Tuning (SFT) instead of GRPO. This is a crucial baseline to prove the effectiveness of the RL approach.
*   **Q-Insight:** A reasoning-based image scoring model (Li et al. 2025), extended to video for comparison.
*   **UnifiedReward-Think:** Another RL-based VLM method.
*   **Traditional Metrics:** CLIP-IQA, Fast-VQA, etc., for specific dimensions.

# 6. Results & Analysis

## 6.1. Core Results Analysis
The main results demonstrate that VQ-Insight consistently outperforms state-of-the-art baselines across all tasks.

*   **Preference Comparison:** VQ-Insight achieves the highest "tau" and "diff" scores on both GenAI and MonetBench datasets. This indicates its preference judgments align best with human labels. The improvement over `VisionReward` (a strong SFT baseline) is significant, suggesting that the GRPO-based approach is better at capturing nuanced human preferences than simple score regression.
*   **Multi-Dimension Scoring:** On the LGVQ dataset, VQ-Insight significantly outperforms `UGVQ` and `Qwen-SFT` in all three dimensions (Spatial, Temporal, Alignment). The large gap in "Text-Video Alignment" (up to 0.2 improvement) is particularly notable, showing that the progressive learning strategy effectively preserves the VLM's language understanding capabilities.
*   **Natural Video Scoring:** VQ-Insight achieves best or near-best results on LSVQ, LIVE-VQC, and KonViD-1k. This proves its strong generalization ability—it wasn't just overfitted to AIGC videos but learned general quality principles applicable to natural videos too.
*   **Video Generation Application:** When used to finetune a T2V-Turbo generator, VQ-Insight leads to higher VBench scores (Overall, Quality, Semantic) compared to the baseline and `VideoDPO`. This validates the "United Finetuning" strategy; the improved judge effectively guides the generator to produce better videos.

## 6.2. Data Presentation (Tables)

The following are the results from Table 1 of the original paper, showing the performance on preference comparison tasks:

<table>
<thead>
<tr>
<th rowspan="2">Dataset</th>
<th colspan="2">GenAI</th>
<th colspan="2">MonetBench</th>
</tr>
<tr>
<th>tau</th>
<th>diff</th>
<th>tau</th>
<th>diff</th>
</tr>
</thead>
<tbody>
<tr>
<td>VQAScore (Lin et al. 2024)</td>
<td>46.96</td>
<td>69.14</td>
<td>54.00</td>
<td>59.39</td>
</tr>
<tr>
<td>VideoScore (He et al. 2024)</td>
<td>47.43</td>
<td>70.50</td>
<td>49.10</td>
<td>54.90</td>
</tr>
<tr>
<td>VisionReward (Xu et al. 2024a)</td>
<td>46.68</td>
<td>68.86</td>
<td>59.40</td>
<td>72.44</td>
</tr>
<tr>
<td>VideoReward (Liu et al. 2025b)</td>
<td>45.84</td>
<td>69.00</td>
<td>53.60</td>
<td>59.88</td>
</tr>
<tr>
<td>Qwen-SFT (Bai et al. 2025)</td>
<td>40.69</td>
<td>59.43</td>
<td>59.20</td>
<td>72.07</td>
</tr>
<tr>
<td>Q-Insight (Li et al. 2025)</td>
<td>47.52</td>
<td>70.43</td>
<td>49.60</td>
<td>60.37</td>
</tr>
<tr>
<td>UnifiedReward (Wang et al. 2025a)</td>
<td>49.67</td>
<td>74.42</td>
<td>52.10</td>
<td>62.56</td>
</tr>
<tr>
<td>VQ-Insight</td>
<td>50.80</td>
<td>75.71</td>
<td>61.20</td>
<td>74.51</td>
</tr>
</tbody>
</table>

The following are the results from Table 2 of the original paper, showing the performance on AIGC multi-dimension scoring tasks:

<table>
<thead>
<tr>
<th rowspan="2">Method</th>
<th colspan="3">Spatial Quality</th>
<th colspan="3">Temporal Quality</th>
<th colspan="3">Text-Video Alignment</th>
</tr>
<tr>
<th>SRCC</th>
<th>KRCC</th>
<th>PLCC</th>
<th>SRCC</th>
<th>KRCC</th>
<th>PLCC</th>
<th>SRCC</th>
<th>KRCC</th>
<th>PLCC</th>
</tr>
</thead>
<tbody>
<tr>
<td>CLIP-IQA (Wang, Chan, and Loy 2023)</td>
<td>0.684</td>
<td>0.502</td>
<td>0.709</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>FastVQA (Wu et al. 2022)</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>0.849</td>
<td>0.672</td>
<td>0.878</td>
<td>-</td>
<td>-</td>
<td>-</td>
</tr>
<tr>
<td>CLIPScore (Hessel et al. 2021)</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>0.446</td>
<td>0.301</td>
<td>0.453</td>
</tr>
<tr>
<td>UGVQ (Zhang et al. 2024)</td>
<td>0.764</td>
<td>0.571</td>
<td>0.793</td>
<td>0.894</td>
<td>0.703</td>
<td>0.910</td>
<td>0.545</td>
<td>0.391</td>
<td>0.569</td>
</tr>
<tr>
<td>UnifiedReward (Wang et al. 2025a)</td>
<td>0.580</td>
<td>0.432</td>
<td>0.594</td>
<td>0.466</td>
<td>0.330</td>
<td>0.500</td>
<td>0.589</td>
<td>0.433</td>
<td>0.589</td>
</tr>
<tr>
<td>Qwen-SFT (Bai et al. 2025)</td>
<td>0.687</td>
<td>0.520</td>
<td>0.735</td>
<td>0.723</td>
<td>0.539</td>
<td>0.750</td>
<td>0.605</td>
<td>0.462</td>
<td>0.660</td>
</tr>
<tr>
<td>VQ-Insight (Ours)</td>
<td>0.823</td>
<td>0.640</td>
<td>0.844</td>
<td>0.911</td>
<td>0.744</td>
<td>0.927</td>
<td>0.825</td>
<td>0.652</td>
<td>0.836</td>
</tr>
</tbody>
</table>

The following are the results from Table 3 of the original paper, showing the performance on natural video scoring tasks:

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Metric</th>
<th>LSVQ -Test</th>
<th>LSVQ -1080p</th>
<th>LIVE -VQC</th>
<th>KonViD -1k</th>
</tr>
</thead>
<tbody>
<tr>
<td>Fast-VQA (Wu et al. 2022)</td>
<td>PLCC</td>
<td>0.878</td>
<td>0.810</td>
<td>0.815</td>
<td>0.857</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.874</td>
<td>0.765</td>
<td>0.769</td>
<td>0.859</td>
</tr>
<tr>
<td>Minimalist-VQA (Sun et al. 2024)</td>
<td>PLCC</td>
<td>0.872</td>
<td>0.818</td>
<td>0.812</td>
<td>0.861</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.880</td>
<td>0.769</td>
<td>0.765</td>
<td>0.8519</td>
</tr>
<tr>
<td>mPLUG-owl-2 (Ye et al. 2024)</td>
<td>PLCC</td>
<td>0.434</td>
<td>0.422</td>
<td>0.459</td>
<td>0.532</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.422</td>
<td>0.398</td>
<td>0.450</td>
<td>0.532</td>
</tr>
<tr>
<td>Q-Align (Wu et al. 2024b)</td>
<td>PLCC</td>
<td>0.882</td>
<td>0.833</td>
<td>0.813</td>
<td>0.876</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.883</td>
<td>0.758</td>
<td>0.777</td>
<td>0.865</td>
</tr>
<tr>
<td>Q-Instruct (Wu et al. 2024a)</td>
<td>PLCC</td>
<td>0.580</td>
<td>0.640</td>
<td>0.673</td>
<td>0.520</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.602</td>
<td>0.644</td>
<td>0.660</td>
<td>0.492</td>
</tr>
<tr>
<td>VQA2 (Jia et al. 2024)</td>
<td>PLCC</td>
<td>0.856</td>
<td>0.819</td>
<td>0.823</td>
<td>0.844</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.882</td>
<td>0.760</td>
<td>0.776</td>
<td>0.833</td>
</tr>
<tr>
<td>Q-Insight (Li et al. 2025)</td>
<td>PLCC</td>
<td>0.639</td>
<td>0.648</td>
<td>0.708</td>
<td>0.753</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.644</td>
<td>0.601</td>
<td>0.624</td>
<td>0.751</td>
</tr>
<tr>
<td>VQ-Insight (Ours)</td>
<td>PLCC</td>
<td>0.876</td>
<td>0.823</td>
<td>0.835</td>
<td>0.884</td>
</tr>
<tr>
<td></td>
<td>SRCC</td>
<td>0.875</td>
<td>0.786</td>
<td>0.790</td>
<td>0.875</td>
</tr>
</tbody>
</table>

The following are the results from Table 4 of the original paper, showing the ablation study on different components for the AIGC multi-dimension scoring tasks:

<table>
<thead>
<tr>
<th>Case</th>
<th>Warm-up</th>
<th>TMR</th>
<th>LCR</th>
<th>PLCC</th>
<th>KRCC</th>
<th>SRCC</th>
</tr>
</thead>
<tbody>
<tr>
<td>(a)</td>
<td>X</td>
<td>✓</td>
<td>✓</td>
<td>0.716</td>
<td>0.518</td>
<td>0.690</td>
</tr>
<tr>
<td>(b)</td>
<td>✓</td>
<td>X</td>
<td>✓</td>
<td>0.787</td>
<td>0.590</td>
<td>0.761</td>
</tr>
<tr>
<td>(c)</td>
<td>✓</td>
<td>✓</td>
<td>X</td>
<td>0.819</td>
<td>0.614</td>
<td>0.791</td>
</tr>
<tr>
<td>(d)</td>
<td>✓</td>
<td>✓</td>
<td>✓</td>
<td>0.869</td>
<td>0.679</td>
<td>0.853</td>
</tr>
</tbody>
</table>

The following are the results from Table 5 of the original paper, showing the ablation study on different components for the AIGC preference comparison tasks:

<table>
<thead>
<tr>
<th rowspan="2">Case</th>
<th rowspan="2">LCR</th>
<th rowspan="2">UF</th>
<th colspan="2">GenAI</th>
<th colspan="2">MonetBench</th>
</tr>
<tr>
<th>tau</th>
<th>diff</th>
<th>tau</th>
<th>diff</th>
</tr>
</thead>
<tbody>
<tr>
<td>(e)</td>
<td>×</td>
<td>✓</td>
<td>45.74</td>
<td>68.14</td>
<td>60.00</td>
<td>73.05</td>
</tr>
<tr>
<td>(f)</td>
<td>✓</td>
<td>×</td>
<td>50.14</td>
<td>75.14</td>
<td>60.20</td>
<td>73.29</td>
</tr>
<tr>
<td>(g)</td>
<td>✓</td>
<td>✓</td>
<td>50.80</td>
<td>75.71</td>
<td>61.20</td>
<td>74.51</td>
</tr>
</tbody>
</table>

The following are the results from Table 6 of the original paper, showing the VBench Score Comparison between different methods:

<table>
<thead>
<tr>
<th>Method</th>
<th>Overall Score</th>
<th>Quality Score</th>
<th>Semantic Score</th>
</tr>
</thead>
<tbody>
<tr>
<td>T2V-Turbo</td>
<td>0.8095</td>
<td>0.8271</td>
<td>0.7393</td>
</tr>
<tr>
<td>VideoDPO</td>
<td>0.8167</td>
<td>0.8367</td>
<td>0.7365</td>
</tr>
<tr>
<td>Ours-w/o UF</td>
<td>0.8149</td>
<td>0.8325</td>
<td>0.7444</td>
</tr>
<tr>
<td>Ours</td>
<td>0.8185</td>
<td>0.8368</td>
<td>0.7450</td>
</tr>
</tbody>
</table>

## 6.3. Ablation Studies / Parameter Analysis
The authors conducted ablation studies to verify the contribution of each component.

*   **Warm-up:** Skipping the image scoring warm-up (Case a in Table 4) caused a noticeable degradation in performance. This confirms that starting with image quality helps the model learn basic visual perception and response formats before tackling complex video tasks.
*   **Temporal Modeling Reward (TMR):** Removing TMR (Case b in Table 4) led to a significant drop in PLCC (0.082) for multi-dimension scoring. This proves that the temporal shuffle mechanism is effective in forcing the model to learn temporal consistency.
*   **Length Control Reward (LCR):** Removing LCR (Case c in Table 4) decreased performance, indicating that controlling the reasoning length helps the model focus and produce better quality assessments.
*   **United Finetuning (UF):** Removing the joint optimization with the generator (Case f in Table 5) decreased preference accuracy on GenAI and MonetBench. Furthermore, as seen in Table 6 ("Ours-w/o UF"), the performance of the video generation model itself degraded. This strongly validates the "United Finetuning" strategy, showing that the coupled optimization benefits both the judge and the generator.

    The following figure (Figure 4 from the original paper) shows a qualitative comparison of video generation results:

    ![该图像是图表，展示了视频质量评估的多个维度，包括视觉质量、时间一致性、动态程度和真实性的比较。通过对视频 A 和视频 B 在这些方面的分析，指出视频 B 在真实性上更具吸引力，适合强调自然之美与韧性的目标。整体来说，该框架有助于提升视频生成任务的效果。](images/4.jpg)
    *该图像是图表，展示了视频质量评估的多个维度，包括视觉质量、时间一致性、动态程度和真实性的比较。通过对视频 A 和视频 B 在这些方面的分析，指出视频 B 在真实性上更具吸引力，适合强调自然之美与韧性的目标。整体来说，该框架有助于提升视频生成任务的效果。*

The following figure (Figure 5 from the original paper) shows another qualitative comparison of video generation results:

![该图像是对比不同方法生成的同一飞鸟视频帧的示意图，包括 T2V-Turbo、VideoDPO 和我们的方法，展示了在视频质量评估中的效果差异。](images/5.jpg)
*该图像是对比不同方法生成的同一飞鸟视频帧的示意图，包括 T2V-Turbo、VideoDPO 和我们的方法，展示了在视频质量评估中的效果差异。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper successfully presents VQ-Insight, a novel framework for evaluating AI-generated video quality. By shifting from supervised fine-tuning to a progressive reinforcement learning approach (GRPO), the authors addressed key limitations of prior work: data inefficiency, loss of generalization, and decoupling from generators. The three-stage curriculum (Image Warm-up -> Temporal Learning -> United Finetuning) proved highly effective. The results show state-of-the-art performance in preference comparison, multi-dimension scoring, and natural video scoring, as well as successful application in improving video generation models.

## 7.2. Limitations & Future Work
The authors acknowledge two main limitations:
1.  **Dependence on Baseline Generator:** The effectiveness of the united finetuning (Stage 3) depends on the capability of the baseline video generation model. If the generator is very weak, the judge may not have good samples to learn from, and vice versa.
2.  **Fixed Length Control:** The current method uses a fixed completion length for all cases. Future work could introduce more flexible, dynamic length control based on video difficulty.

## 7.3. Personal Insights & Critique
*   **Inspirations:** The idea of using GRPO for quality assessment is very compelling. It moves away from the "memorization" of SFT towards "reasoning" via RL. The progressive curriculum is a practical and sound engineering solution to the complexity of video understanding. The "United Finetuning" stage is a brilliant contribution, effectively creating a self-improving loop for both the critic and the actor, which is a significant step towards autonomous model improvement.
*   **Transferability:** The methodology is highly transferable. It could be applied to other domains where quality assessment is hard, such as 3D generation, audio generation, or even text generation (beyond standard RLHF). The concept of a "progressive RL curriculum" is a general training paradigm that could be widely adopted.
*   **Potential Issues:**
    *   **Complexity:** The three-stage training process is complex and requires careful orchestration of data and rewards. This might make it harder to reproduce or adopt compared to a simple SFT baseline.
    *   **Reward Design:** The performance relies heavily on the design of the rewards (temporal, length, scoring). If these rewards are poorly designed or have bugs, the RL training can become unstable or converge to a local optimum.
    *   **Computational Cost:** While GRPO removes the need for a critic model, the iterative process of generating multiple candidates per prompt and the "United Finetuning" loop (training generator, then judge, then generator) is likely computationally expensive compared to one-off SFT.
    *   **Metric Validity:** The paper uses standard metrics (PLCC, SRCC) which are good, but for AIGC, human preference is the ultimate ground truth. While the paper uses preference datasets, the "multi-dimension scoring" relies on datasets like LGVQ which might have their own annotation biases.

        Overall, VQ-Insight represents a significant and rigorous advancement in the field of AI-generated content evaluation, effectively bridging the gap between understanding and generation.