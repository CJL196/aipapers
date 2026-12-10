# 1. Bibliographic Information

## 1.1. Title
The central topic of the paper is **GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization**. The title highlights the core contribution: a novel policy optimization method named GDPO designed specifically to handle multiple reward signals in Reinforcement Learning (RL) for Large Language Models (LLMs).

## 1.2. Authors
The authors are **Shih-Yang Liu, Xin Dong, Ximing Lu, Shizhe Diao, Peter Belcak, Mingjie Liu, Min-Hung Chen, Hongxu Yin, Yu-Chiang Frank Wang, Kwang-Ting Cheng, Yejin Choi, Jan Kautz, and Pavlo Molchanov**. They are affiliated with **NVIDIA**, a leading technology company known for its contributions to AI hardware and software research. The team includes researchers specializing in deep learning, reinforcement learning, and natural language processing.

## 1.3. Journal/Conference
The paper is currently available as a preprint on **arXiv** (arXiv:2601.05242). As a preprint published in January 2026 (according to the metadata), it has not yet been published in a specific peer-reviewed journal or conference proceedings at this time. However, given the authors' affiliation with NVIDIA and the topic's relevance to current LLM research, it is likely intended for a top-tier AI conference like NeurIPS, ICLR, or ACL.

## 1.4. Publication Year
The paper was published on **January 8, 2026** (UTC).

## 1.5. Abstract
The paper addresses the challenge of aligning LLMs with diverse human preferences using multi-reward RL pipelines. It identifies a critical flaw in the default application of **Group Relative Policy Optimization (GRPO)** for multi-reward settings: directly normalizing the sum of rewards causes distinct reward combinations to collapse into identical advantage values. This collapse reduces the resolution of the training signal, leading to suboptimal convergence and potential training failure. To resolve this, the authors propose **GDPO (Group reward-Decoupled Normalization Policy Optimization)**. GDPO decouples the normalization of individual rewards, preserving their relative differences and enabling more accurate multi-reward optimization. The method is validated across three tasks—tool calling, math reasoning, and coding reasoning—where GDPO consistently outperforms GRPO in both correctness and constraint adherence metrics.

## 1.6. Original Source Link
The paper is available as a preprint on arXiv.
*   **PDF Link:** https://arxiv.org/pdf/2601.05242v1
*   **Publication Status:** Preprint (arXiv).

# 2. Executive Summary

## 2.1. Background & Motivation
As language models become more advanced, users expect them to adhere to a wide range of preferences, such as being accurate, safe, concise, and unbiased. To achieve this, researchers are increasingly using **Reinforcement Learning (RL)** pipelines that incorporate **multiple reward functions**, each capturing a different aspect of human preference (e.g., one for accuracy, one for brevity).

The core problem identified in this paper is that the current state-of-the-art method for RL in LLMs, **Group Relative Policy Optimization (GRPO)**, is not directly suitable for multi-reward settings. GRPO was originally designed for single-objective optimization. When researchers naively apply GRPO to multi-reward settings by simply summing the rewards and then normalizing, a phenomenon called **"reward signal collapse"** occurs. This means that different combinations of individual rewards (e.g., "high accuracy, low brevity" vs. "medium accuracy, medium brevity") end up producing the exact same mathematical signal (advantage value) for the model. This loss of information makes it impossible for the model to learn the nuanced trade-offs between different preferences, leading to unstable training and poor performance.

## 2.2. Main Contributions / Findings
The paper's primary contributions are:
1.  **Analysis of GRPO Reward Collapse:** The authors provide a theoretical and empirical demonstration of why GRPO fails in multi-reward settings, showing that it maps distinct reward combinations to identical advantage values.
2.  **Proposal of GDPO:** They introduce **Group reward-Decoupled Normalization Policy Optimization (GDPO)**. Instead of summing rewards first, GDPO normalizes each reward component independently within a group and then sums the normalized advantages. This preserves the distinctions between different reward combinations.
3.  **Priority Variation Strategy:** The paper provides a systematic analysis of how to handle rewards of varying importance (priority). It compares simple **reward weighting** against **conditioned reward functions** (where an easier reward is only granted if a harder one is satisfied), finding that conditioning is more effective when rewards have vastly different difficulty levels.
4.  **Empirical Validation:** Through extensive experiments on tool calling, math reasoning, and coding reasoning, the authors show that GDPO consistently outperforms GRPO, achieving better accuracy, format compliance, and adherence to length constraints.

# 3. Prerequisite Knowledge & Related Work

## 3.1. Foundational Concepts
To understand this paper, one must grasp several key concepts in Reinforcement Learning and Large Language Models:

*   **Reinforcement Learning from Human Feedback (RLHF):** This is a technique used to align an LLM with human preferences. It typically involves three steps: 1) Supervised Fine-Tuning (SFT), 2) Training a **Reward Model** to predict human preference scores, and 3) Optimizing the LLM policy using an RL algorithm (like PPO or GRPO) to maximize the reward predicted by the reward model.
*   **Policy:** In RL, a policy is a strategy that the agent (the LLM) uses to decide what action (the next token) to take in a given state (the current text context). We denote the policy parameters as $\theta$.
*   **Advantage Function ($A$):** The advantage function measures how much better a specific action is compared to the average action taken in that state. It is defined as $A(s, a) = Q(s, a) - V(s)$, where $Q$ is the expected return (cumulative reward) from taking action $a$ in state $s$, and $V$ is the expected return from following the current policy from state $s$. A positive advantage means the action is better than average; negative means worse.
*   **Group Relative Policy Optimization (GRPO):** GRPO is a variant of the popular **Proximal Policy Optimization (PPO)** algorithm. PPO requires training a separate "Value Model" to estimate the baseline `V(s)`, which is computationally expensive. GRPO eliminates the need for a value model by generating a **group** of multiple responses (rollouts) for the same prompt. It calculates the advantage of a response by comparing its reward to the **mean** reward of the group. This "group-relative" approach serves as a dynamic baseline.

## 3.2. Previous Works
The paper discusses several key prior works:

*   **PPO (Proximal Policy Optimization):** The foundational RL algorithm for LLMs (Schulman et al., 2017). It uses a clipped objective function to prevent the policy from changing too drastically in a single update, ensuring stable training.
*   **GRPO (Group Relative Policy Optimization):** Introduced in the DeepSeek-Math and DeepSeek-R1 papers. It improves efficiency by removing the value model and using group-wise normalization.
*   **DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization):** An extension of GRPO that introduces techniques like "Clip-Higher" and "Dynamic Sampling" to further improve stability and performance.
*   **DLER (Doing Length Penalty Right):** A recent training recipe that focuses on optimizing for reasoning efficiency (length) alongside accuracy. It uses batch-wise reward normalization and higher clipping thresholds.

## 3.3. Technological Evolution
The evolution of RL for LLMs has moved from standard PPO (used in the original InstructGPT) to more efficient variants like GRPO (used in DeepSeek-R1) to handle the computational demands of training large models. As the field progresses from single-objective optimization (just "be helpful") to multi-objective optimization ("be helpful, safe, concise, and unbiased"), the algorithms must adapt. This paper identifies that GRPO, while efficient for single objectives, has a structural limitation when handling multiple objectives simultaneously.

## 3.4. Differentiation Analysis
The core difference between GDPO and prior work (specifically GRPO) lies in **when the normalization happens**.
*   **GRPO (and others):** Calculate the total reward for each response ($r_{sum} = r_1 + r_2 + \dots$), then normalize these total rewards across the group.
*   **GDPO:** Normalize each individual reward component ($r_1, r_2, \dots$) separately across the group first, and then sum the normalized values to get the final advantage.
    This subtle shift in order prevents the "collapse" of distinct reward states, allowing the model to perceive the nuanced differences between various trade-offs (e.g., "very correct but very long" vs. "somewhat correct but short").

# 4. Methodology

## 4.1. Principles
The core principle of **GDPO (Group reward-Decoupled Normalization Policy Optimization)** is to preserve the information richness of multiple reward signals by decoupling their normalization. In a multi-reward setting, simply summing the rewards before normalization (as done in standard GRPO) destroys the relative differences between individual reward dimensions. GDPO solves this by normalizing each reward dimension independently within the group of generated responses, thereby maintaining distinct advantage values for different reward combinations. This leads to a higher resolution training signal, enabling the model to learn more precise trade-offs between competing objectives.

## 4.2. Core Methodology In-depth (Layer by Layer)

### Step 1: Problem Formulation and GRPO's Limitation
The paper first establishes the standard setting for multi-reward RL. For a given question $q_i$, the behavior policy $\pi_{\theta_{old}}$ samples a group of $G$ responses $\{o_j\}_{j=1}^G$. There are $n$ objectives (rewards), so for the $j$-th response, we receive rewards $r_1^{(i,j)}, \dots, r_n^{(i,j)}$.

Standard GRPO aggregates these rewards by summing them first:
$$
r_{\mathrm{sum}}^{(i,j)} = r_{1}^{(i,j)} + \dots + r_{n}^{(i,j)}
$$
Then, it calculates the group-relative advantage by normalizing these aggregated rewards within the group:
$$
A_{\mathrm{sum}}^{(i,j)} = \frac{r_{\mathrm{sum}}^{(i,j)} - \operatorname*{mean}\{r_{\mathrm{sum}}^{(i,1)}, \dots, r_{\mathrm{sum}}^{(i,G)}\}}{\mathrm{std}\{r_{\mathrm{sum}}^{(i,1)}, \dots, r_{\mathrm{sum}}^{(i,G)}\}}
$$
Where:
*   $r_{\mathrm{sum}}^{(i,j)}$: The total reward for the $j$-th response to question $i$.
*   $A_{\mathrm{sum}}^{(i,j)}$: The normalized advantage used for the policy update.
*   $\operatorname*{mean}\{\dots\}$ and $\mathrm{std}\{\dots\}$: The mean and standard deviation of the total rewards within the group of $G$ responses.

    The authors demonstrate that this approach causes **reward signal collapse**. For example, with two binary rewards ($r_1, r_2 \in \{0, 1\}$) and two rollouts, the combinations $(0, 1)$, $(0, 2)$, and $(1, 2)$ all yield identical normalized advantages (specifically $(-0.7071, 0.7071)$). This means the model cannot distinguish between getting "one reward right" vs "two rewards right" relative to a zero-reward baseline.

The following figure (Figure 2 from the original paper) illustrates this collapse compared to GDPO:

![Figure 2 | Comparison of GRPO and GDPO advantage computation in a two-binary-reward, two-rollout example. GRPO maps different reward combinations into only two distinct advantage groups, whereas GDPO normalizes each reward independently and retains three distinct groups of advantage values. We skip the batch-wise normalization calculation step in GDPO here for simplicity since it does not change the number of distinct advantage groups.](images/2.jpg)
*该图像是一个示意图，比较了GRPO和GDPO在两种二进制奖励组合下的优势计算。GRPO将不同的奖励组合映射为仅两个不同的优势组，而GDPO独立归一化每个奖励，保留了三个独特的优势组。*

### Step 2: GDPO's Decoupled Normalization
To overcome the collapse, GDPO changes the order of operations. Instead of summing then normalizing, it normalizes each reward component separately. For the $j$-th rollout of the $i$-th question, the normalized advantage for each individual reward $k$ is calculated as:
$$
A_{1}^{(i,j)} = \frac{r_{1}^{(i,j)} - \operatorname*{mean}\{r_{1}^{(i,1)}, \ldots, r_{1}^{(i,G)}\}}{\operatorname{std}\{r_{1}^{(i,1)}, \ldots, r_{1}^{(i,G)}\}}, \quad \ldots, \quad A_{n}^{(i,j)} = \frac{r_{n}^{(i,j)} - \operatorname*{mean}\{r_{n}^{(i,1)}, \ldots, r_{n}^{(i,G)}\}}{\operatorname{std}\{r_{n}^{(i,1)}, \ldots, r_{n}^{(i,G)}\}}
$$
Where:
*   $A_{k}^{(i,j)}$: The normalized advantage for the $k$-th specific reward objective.
*   $r_{k}^{(i,j)}$: The raw score of the $k$-th reward for the $j$-th response.
*   The denominator and numerator calculate the mean and standard deviation specifically for the $k$-th reward across all $G$ rollouts in the group.

### Step 3: Aggregation and Batch-wise Normalization
After calculating the normalized advantages for each reward, GDPO sums them to get the total advantage for the response:
$$
\hat{A}_{\mathrm{sum}}^{(i,j)} = A_{1}^{(i,j)} + \dots + A_{n}^{(i,j)}
$$
(Note: The original paper text contains a typo in the formula line $\hat{A}_{\mathrm{sum}}^{(i,j)} = \frac{A_{\mathrm{sum}}^{(i,j)} = A_{1}^{(i,j)} + \dots + A_{n}^{(i,j)}}{\mathrm{sum}}$, but the description clarifies that it is the sum of normalized advantages. The corrected logic is represented above.)

Finally, GDPO applies a **batch-wise advantage normalization** to $\hat{A}_{\mathrm{sum}}^{(i,j)}$. This step ensures that the magnitude of the advantage remains stable even as the number of reward objectives ($n$) increases. Without this, simply summing $n$ normalized advantages could cause the gradient scale to grow indefinitely with $n$. The paper notes that removing this batch-wise normalization can occasionally lead to convergence failures.

The following figure (Figure 3 from the original paper) quantifies how GDPO preserves more distinct advantage groups than GRPO as the number of rollouts or rewards increases:

![Figure 3 | Comparison of the number of distinct advantage groups produced by GRPO, GRPO without standard deviation normalization (GRPO w/o std), and GDPO. As the number of rollouts (left) or rewards (right) grows, GDPO consistently preserve a substantially larger number ofdistinct advantage groups compared to GRPO and GRPO w/o std. This results in advantage estimations that provide more expressive training signals.](images/3.jpg)
*该图像是图表，比较了 GRPO、去标准差归一化的 GRPO (GRPO w/o std) 和 GDPO 三种方法在不同滚动次数（左）和奖励数量（右）下生成的不同优势组数量。随着滚动次数或奖励数量的增加，GDPO 始终保持了明显更多的独特优势组，提供了更具表现力的训练信号。*

### Step 4: Handling Reward Priority Variation
The paper also addresses how to handle rewards with different priorities (importance). The standard method is to assign weights $w_k$ to the rewards:
$$
A_{\mathrm{sum}}^{(i,j)} = w_{1}A_{1}^{(i,j)} + \dots + w_{n}A_{n}^{(i,j)}
$$
However, the authors found that simple weighting often fails when rewards have vastly different difficulty levels (e.g., a "length" reward is easy to satisfy, while "math correctness" is hard). The model may ignore the weight and maximize the easy reward anyway.

To fix this, they propose **conditioned reward functions**. If we want to prioritize reward $r_l$ over $r_k$, we condition $r_k$ on $r_l$:
$$
r_{k} = \begin{cases} r_{k}, & \mathrm{if~} r_{l} \geq t \\ 0, & \mathrm{otherwise} \end{cases}
$$
Where $t$ is a predefined threshold. This forces the model to satisfy the prioritized reward $r_l$ before it can receive any benefit from $r_k$.

# 5. Experimental Setup

## 5.1. Datasets
The authors evaluate GDPO on three distinct tasks to demonstrate its generalizability:

1.  **Tool Calling:**
    *   **Datasets:** ToolACE, Hammar, xLAM.
    *   **Description:** The model is trained to use external tools (like a calculator or search engine) to solve user queries. It must output tool calls in a specific JSON format.
    *   **Why:** This tests the ability to optimize for two distinct rewards: **correctness** (did the tool call work?) and **format** (was the JSON valid?).

2.  **Mathematical Reasoning:**
    *   **Dataset:** DeepScaleR-Preview (40k competition-level math problems).
    *   **Description:** The model must solve difficult math problems (AIME, MATH, etc.) while keeping the response short.
    *   **Why:** This tests optimizing for **accuracy** vs. **length constraint**. These are often competing objectives (better reasoning often requires more tokens).

3.  **Coding Reasoning:**
    *   **Dataset:** Eurus-2-RL (24k coding problems).
    *   **Description:** The model generates code to solve problems.
    *   **Why:** This tests optimizing for three rewards: **pass rate** (does code pass tests?), **length constraint**, and **bug ratio** (runtime/compilation errors).

## 5.2. Evaluation Metrics
The paper uses specific metrics for each task:

*   **Tool Calling Metrics:**
    *   **Format Reward ($\mathcal{R}_{\mathrm{format}}$):** A binary metric ($\{0, 1\}$) checking if the output follows the required structure (e.g., valid JSON, correct field order).
    *   **Correctness Reward ($\mathcal{R}_{\mathrm{correct}}$):** A score in $[-3, 3]$ evaluating the match between predicted and ground-truth tool calls. It considers tool name matching, parameter name matching, and parameter content matching.
        *   The total match score is:
            $$
        r_{\mathrm{match}} = r_{\mathrm{name}} + r_{\mathrm{param}} + r_{\mathrm{value}}
        $$
        *   The final reward is scaled:
            $$
        \mathcal{R}_{\mathrm{correct}} = 6 \cdot \frac{R_{\mathrm{max}}}{S_{\mathrm{max}}} - 3
        $$

*   **Math Reasoning Metrics:**
    *   **Length Reward ($\mathcal{R}_{\mathrm{length}}$):** Binary ($\{0, 1\}$). Returns 1 if response length $\leq l$ (target length), else 0.
    *   **Correctness Reward ($\mathcal{R}_{\mathrm{correct}}$):** Binary ($\{0, 1\}$). Returns 1 if the final answer matches ground truth.
    *   **Exceed Ratio:** The percentage of responses that exceed the target length limit.

*   **Coding Reasoning Metrics:**
    *   **Pass Rate Reward ($\mathcal{R}_{\mathrm{pass}}$):** Continuous `[0, 1]`. The proportion of test cases passed.
        $$
        \mathcal{R}_{\mathrm{pass}} = \frac{\mathrm{number~of~passed~test~cases}}{\mathrm{total~test~cases}}
        $$
    *   **Bug Reward ($\mathcal{R}_{\mathrm{bug}}$):** Binary ($\{0, 1\}$). Indicates if the code runs without runtime or compilation errors.
    *   **Bug Ratio:** The proportion of generated code with errors.

## 5.3. Baselines
The primary baseline is **GRPO** (Group Relative Policy Optimization). The authors also compare against a variant called **GRPO w/o std**, which removes the standard deviation term from the GRPO normalization equation (i.e., $A = r - \text{mean}(r)$). This variant was tested to see if simply avoiding the division by standard deviation could solve the collapse issue (it could not).

# 6. Results & Analysis

## 6.1. Core Results Analysis
The experiments consistently show that **GDPO outperforms GRPO** across all tasks. GDPO achieves higher accuracy, better format compliance, and stricter adherence to length constraints. The key reason is that GDPO's decoupled normalization provides a higher-resolution training signal, allowing the model to distinguish between "good" and "better" responses more effectively than GRPO, which suffers from signal collapse.

### 6.1.1. Tool Calling Results
In the tool calling task (Table 1), GDPO trained on Qwen2.5-Instruct (1.5B and 3B) achieves higher average accuracy and correct format ratios than GRPO. For the 1.5B model, GDPO improves the average accuracy by ~2.7% and format compliance by over 4%. The training curves (Figure 4) show that GDPO converges to higher reward scores for both correctness and format.

The following are the results from Table 1 of the original paper:

| Model | Live Overall Acc ↑ | Multi Turn Overall Acc ↑ | Non-Live Overall Acc ↑ | Avg Acc ↑ | Correct Format ↑ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen2.5-Instruct-1.5B | 37.89% | 0.12% | 15.63% | 17.88% | 4.74% |
| GRPO | 50.63% | 2.04% | 37.87% | 30.18% | 76.33% |
| GDPO | 55.36% | 2.50% | 40.58% | 32.81% | 80.66% |
| Qwen2.5-Instruct-3B | 63.57% | 1.38% | 30.75% | 31.90% | 58.37% |
| GRPO | 69.23% | 3.14% | 45.24% | 39.20% | 81.64% |
| GDPO | 71.22% | 4.59% | 46.79% | 40.87% | 82.23% |

The following figure (Figure 4 from the original paper) shows the training curves for this task:

![Figure 4 | Median and IQR reward curves across five runs of Qwen2.5-1.5B on the tool-calling task for GDPO, GRPO, and GRPO w/o std. GDPO consistently converges to higher correctness and format rewards, while GRPO w/o std matches correctness gains but fails to converge on the format reward.](images/4.jpg)
*该图像是图表，展示了Qwen2.5-1.5B在工具调用任务中GDPO、GRPO和GRPO w/o std的格式奖励和正确性奖励分数的中位数和IQR区间。GDPO在格式奖励和正确性奖励上都显著优于GRPO，展示了较好的收敛性和训练稳定性。*

### 6.1.2. Math Reasoning Results
For math reasoning (Table 3), GDPO significantly reduces the "Exceed" ratio (length violations) while maintaining or improving accuracy. For example, on the AIME benchmark with DeepSeek-R1-7B, GDPO achieves 53.1% accuracy with only 0.2% length violations, whereas GRPO achieves 50.2% accuracy with 2.1% violations. This demonstrates GDPO's superior ability to handle competing objectives.

The following are the results from Table 3 of the original paper:

<table>
<thead>
<tr>
<th rowspan="2"></th>
<th rowspan="2"></th>
<th colspan="3">DeepSeek-R1-1.5B</th>
<th colspan="3">DeepSeek-R1-7B</th>
<th colspan="3">Qwen3-4B-Instruct</th>
</tr>
<tr>
<th>-</th>
<th>GRPO</th>
<th>GDPO</th>
<th>-</th>
<th>GRPO</th>
<th>GDPO</th>
<th>-</th>
<th>GRPO</th>
<th>GDPO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2">MATH</td>
<td>Acc ↑</td>
<td>84.3%</td>
<td>83.6%</td>
<td>86.2%</td>
<td>93.6%</td>
<td>94.1%</td>
<td>93.9%</td>
<td>94.6%</td>
<td>93.9%</td>
<td>93.9%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>35.0%</td>
<td>1.5%</td>
<td>0.8%</td>
<td>26.0%</td>
<td>0.5%</td>
<td>0.1%</td>
<td>11.3%</td>
<td>0.8%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">AIME</td>
<td>Acc ↑</td>
<td>29.8%</td>
<td>23.1%</td>
<td>29.4%</td>
<td>55.4%</td>
<td>50.2%</td>
<td>53.1%</td>
<td>63.7%</td>
<td>54.6%</td>
<td>56.9%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>91.5%</td>
<td>10.8%</td>
<td>6.5%</td>
<td>85.6%</td>
<td>2.1%</td>
<td>0.2%</td>
<td>71.3%</td>
<td>2.5%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">AMC</td>
<td>Acc ↑</td>
<td>62.0%</td>
<td>64.5%</td>
<td>69.0%</td>
<td>82.9%</td>
<td>83.8%</td>
<td>84.0%</td>
<td>84.5%</td>
<td>85.2%</td>
<td>84.3%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>67.5%</td>
<td>3.2%</td>
<td>2.3%</td>
<td>57.2%</td>
<td>0.6%</td>
<td>0.3%</td>
<td>33.9%</td>
<td>0.7%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">Minerva</td>
<td>Acc ↑</td>
<td>38.4%</td>
<td>43.5%</td>
<td>44.0%</td>
<td>49.8%</td>
<td>53.2%</td>
<td>53.8%</td>
<td>50.7%</td>
<td>52.4%</td>
<td>51.9%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>51.4%</td>
<td>1.7%</td>
<td>0.3%</td>
<td>41.8%</td>
<td>0.2%</td>
<td>0.1%</td>
<td>9.1%</td>
<td>0.3%</td>
<td>0.1%</td>
</tr>
<tr>
<td rowspan="2">Olympiad</td>
<td>Acc ↑</td>
<td>44.1%</td>
<td>44.3%</td>
<td>46.6%</td>
<td>58.2%</td>
<td>60.2%</td>
<td>59.7%</td>
<td>65.7%</td>
<td>66.8%</td>
<td>67.5%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>70.1%</td>
<td>2.6%</td>
<td>1.9%</td>
<td>60.6%</td>
<td>1.1%</td>
<td>0.4%</td>
<td>41.3%</td>
<td>1.6%</td>
<td>1.0%</td>
</tr>
</tbody>
</table>

The following figure (Figure 5 from the original paper) illustrates the training dynamics, showing GDPO's stability:

![Figure 5 | Training behavior of GRPO and GDPO on DeepSeek-R1-1.5B across correctness reward, length reward, and maximum batch response length. Both methods rapidly maximize the length reward, briefly suppressing correctness, yet GDPO subsequently recovers it and surpasses GRPO. After roughly 400 steps, GRPO's correctness score declines and its length-constraint violations increase, as reflected by risingmaximum response lengths. In contrast, GDPO continues to improve correctness while steadily improving the control over response length.](images/5.jpg)
*该图像是三个图表，展示了GRPO和GDPO在DeepSeek-R1-1.5B训练过程中的行为。左侧图表显示了正确性奖励与训练步骤的关系，GDPO在提升正确性上优于GRPO。中间图表展示了长度奖励与步骤的关系，GDPO稳定保持高水平。右侧图表展示最大响应长度与训练步骤的关系，GDPO有效控制响应长度，避免了GRPO的长度约束违规现象。*

### 6.1.3. Coding Reasoning Results
In the coding task (Table 5), GDPO is tested with 2 and 3 rewards. It consistently achieves a better trade-off. For instance, with 3 objectives on the Codeforces benchmark, GDPO achieves a 69.4% pass rate with only 1.8% bug ratio, compared to GRPO's 69.5% pass rate but 2.5% bug ratio.

The following are the results from Table 5 of the original paper:

<table>
<thead>
<tr>
<th rowspan="3"></th>
<th rowspan="3"></th>
<th colspan="5">DeepSeek-R1-7B</th>
</tr>
<tr>
<th></th>
<th colspan="2">RPass + Rlength</th>
<th colspan="2">RPass + Rlength + RBug</th>
</tr>
<tr>
<th>-</th>
<th>GRPO2-obj</th>
<th>GDPO2-obj</th>
<th>GRPO3-obj</th>
<th>GDPO3-obj</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">Apps</td>
<td>Pass ↑</td>
<td>28.1%</td>
<td>67.2%</td>
<td>68.3%</td>
<td>68.1%</td>
<td>67.8%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>73.9%</td>
<td>5.2%</td>
<td>5.0%</td>
<td>11.2%</td>
<td>8.5%</td>
</tr>
<tr>
<td>Bug ↓</td>
<td>32.9%</td>
<td>25.0%</td>
<td>23.5%</td>
<td>20.3%</td>
<td>18.8%</td>
</tr>
<tr>
<td rowspan="3">Codecontests</td>
<td>Pass ↑</td>
<td>47.3%</td>
<td>63.2%</td>
<td>65.8%</td>
<td>65.6%</td>
<td>65.6%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>83.0%</td>
<td>14.2%</td>
<td>14.3%</td>
<td>19.3%</td>
<td>15.8%</td>
</tr>
<tr>
<td>Bug ↓</td>
<td>29.7%</td>
<td>14.1%</td>
<td>13.2%</td>
<td>3.9%</td>
<td>2.5%</td>
</tr>
<tr>
<td rowspan="3">Codeforces</td>
<td>Pass ↑</td>
<td>46.5%</td>
<td>68.1%</td>
<td>71.2%</td>
<td>69.5%</td>
<td>69.4%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>82.8%</td>
<td>18.1%</td>
<td>18.4%</td>
<td>16.9%</td>
<td>13.6%</td>
</tr>
<tr>
<td>Bug ↓</td>
<td>27.8%</td>
<td>7.0%</td>
<td>5.6%</td>
<td>2.5%</td>
<td>1.8%</td>
</tr>
<tr>
<td rowspan="3">Taco</td>
<td>Pass ↑</td>
<td>28.1%</td>
<td>45.1%</td>
<td>48.4%</td>
<td>44.4%</td>
<td>45.1%</td>
</tr>
<tr>
<td>Exceed ↓</td>
<td>78.0%</td>
<td>11.8%</td>
<td>10.8%</td>
<td>14.7%</td>
<td>10.6%</td>
</tr>
<tr>
<td>Bug ↓</td>
<td>48.9%</td>
<td>37.7%</td>
<td>36.2%</td>
<td>30.0%</td>
<td>28.0%</td>
</tr>
</tbody>
</table>

## 6.2. Ablation Studies / Parameter Analysis

### 6.2.1. GRPO w/o std Ablation
The authors tested **GRPO w/o std** (removing the standard deviation denominator). While this slightly increased the number of distinct advantage groups (Figure 3), it failed empirically. In the tool calling task (Table 2), it achieved 0% correct format ratio, meaning the model failed to learn the output structure. This proves that simply removing the normalization term is not a viable solution and introduces instability.

### 6.2.2. Reward Priority Analysis
The paper analyzes how to handle rewards of different difficulty (Section 4.2.1).
*   **Weighting:** Simply lowering the weight of the "easy" reward (length) did not reliably force the model to focus on the "hard" reward (correctness). The model often ignored the weights.
*   **Conditioning:** Using a **conditioned length reward** (where length reward is only granted if the answer is correct) was much more effective. As shown in Figure 6, conditioned rewards allowed for smoother control over the trade-off. When the conditioned length reward weight was reduced, the length-exceeding ratio increased predictably, which did not happen with standard weights.

    The following figure (Figure 6 from the original paper) shows the impact of different priority configurations:

    ![该图像是一个对比图表，展示了在不同长度奖励权重下，GDPO和GRPO在数学准确度（MATH Accuracy）和超出率（MATH Exceed）的表现。结果显示，GDPO在所有设置中均优于GRPO，证明了其多奖励强化学习优化的有效性。](images/6.jpg)
    *该图像是一个对比图表，展示了在不同长度奖励权重下，GDPO和GRPO在数学准确度（MATH Accuracy）和超出率（MATH Exceed）的表现。结果显示，GDPO在所有设置中均优于GRPO，证明了其多奖励强化学习优化的有效性。*

# 7. Conclusion & Reflections

## 7.1. Conclusion Summary
The paper successfully identifies a critical flaw in applying GRPO to multi-reward RL settings: the collapse of distinct reward signals into identical advantage values. The authors propose **GDPO**, a simple yet effective modification that decouples the normalization of individual rewards. This preserves the relative differences between reward combinations, resulting in a higher-resolution training signal. Through extensive experiments on tool calling, math, and coding tasks, GDPO is shown to consistently outperform GRPO, achieving better accuracy, stability, and adherence to constraints. The paper also provides valuable insights into managing reward priorities through conditioning.

## 7.2. Limitations & Future Work
The paper does not explicitly list major limitations of GDPO itself, but it implies that the method requires careful handling of batch-wise normalization to maintain stability. Future work could explore applying GDPO to even more complex multi-reward scenarios (e.g., safety + helpfulness + conciseness simultaneously) or integrating it with other advanced RL techniques like DLER. The analysis of reward priority suggests that automatic methods for determining conditioning thresholds or weights could be a fruitful area for future research.

## 7.3. Personal Insights & Critique
This paper makes a strong, practical contribution by addressing a subtle but damaging bug in the current RLHF pipeline. The "reward collapse" issue is intuitive once explained: summing rewards before normalization is akin to losing the "color" information in an image by converting it to grayscale too early. GDPO's solution—normalizing first, then summing—is elegant and mathematically sound.

The distinction between **weighting** and **conditioning** for priority handling is particularly insightful. It highlights a common pitfall in RL where reward hacking occurs; models will often find the path of least resistance (maximizing the easy reward) unless explicitly constrained. The conditioning strategy is a robust way to enforce a hierarchy of needs.

One potential area for further investigation is the computational overhead. While GRPO is efficient, GDPO requires calculating mean and std for *each* reward dimension rather than just once for the sum. For a very large number of rewards, this might add some computational cost, though likely negligible compared to the forward pass of the LLM. Overall, GDPO appears to be a superior default for multi-reward optimization.