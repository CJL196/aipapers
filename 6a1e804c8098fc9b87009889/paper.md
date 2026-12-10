# VIDEOTREE: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos

Ziyang Wang* Shoubin Yu* Elias Stengel-Eskin*
Jaehong Yoon Feng Cheng Gedas Bertasius Mohit Bansal
UNC Chapel Hill https://videotree2024.github.io/

# Abstract

Long-form video understanding is complicated by the high redundancy of video data and the abundance of query-irrelevant information. To tackle these challenges, we propose VIDEOTREE, a training-free framework which builds a query-adaptive and hierarchical video representation for LLM reasoning over long-form videos. First, VIDEOTREE extracts query-relevant information from the input video through an iterative process, progressively refining the selection of keyframes based on their relevance to the query. Furthermore, VIDEOTREE leverages the inherent hierarchical structure of long video data, which is often overlooked by existing LLM-based methods. Specifically, we incorporate multi-granularity information into a tree-based representation, allowing VIDEOTREE to extract query-relevant details from long videos in a coarse-to-fine manner. This enables the model to effectively handle a wide range of video queries with varying levels of detail. Finally, VIDEOTREE aggregates the hierarchical query-relevant information within the tree structure and feeds it into an LLM reasoning model to answer the query. Our experiments show that our method improves both reasoning accuracy and efficiency. Specifically, VIDEOTREE outperforms existing training-free approaches on EgoSchema and NExT-QA with less inference time, achieving  $61.1\%$  and  $75.6\%$  accuracy on the test set without additional video-specific training. Moreover, on the long split of Video-MME (average 44 minutes), VIDEOTREE achieves better performance than GPT-4V and many other MLLMs that were extensively trained on video data.

# 1. Introduction

With the surge in accessible long video content and the growing importance of applications such as long-form human behavior analysis and movie analysis, developing models capable of reasoning over and answering questions about long-form videos has become increasingly crucial. Recently, several approaches [19, 72, 89] have emerged that leverage the long-sequence reasoning capabilities of Large Language Models (LLMs) to tackle the challenge in long-form video understanding in a training-free manner. Typically, these approaches leverage vision-language models (VLM) to caption densely sampled frames, thus representing the video in text format. This text representation is then subsequently fed into an LLM, which reasons over the video and responds to the provided query. Although this strategy has demonstrated great potentials on long-form video understanding benchmarks, it still faces two major limitations:

![img-0.jpeg](images/1.jpeg)
Figure 1. Overview of VIDEOTREE for LLM reasoning on long videos. Given the long video input, we first apply adaptive breadth expansion to identify the first-level keyframes for VIDEOTREE. Next, we use relevance-guided depth expansion to explore the inherent hierarchical structure of the video, forming a tree-based representation. Finally, the coarse-to-fine information extracted by VIDEOTREE is fed into the LLM reasoner to answer the query.

1) Informational Overload: Long videos inherently contain high levels of information redundancy, and current approaches [7, 89] lack a principled method to effectively address this challenge. A deluge of redundant and irrelevant information can overwhelm the LLM, leading to mistakes in long-form video reasoning and reduced efficiency. 2) Inability to Capture the Coarse-to-Fine Video Structure: Existing approaches *[67, 89]* often simplify video content into a list of captions without any structure, failing to account for the hierarchical nature of video information. Especially in long videos, some regions are information-dense – requiring fine-grained temporal understanding – while others are irrelevant to the query, or information-sparse. Because of this, existing approaches not only suffer from overload problems, as mentioned above, but also omit key information from the captions, leading to missed details. These limitations underscore the pressing need for a new long-form video understanding method. To this end, we introduce VideoTree, a training-free framework for long-form video understanding. VideoTree dynamically extracts query-relevant keyframes from the video input in a coarse-to-fine manner and organizes them within a tree structure, with child nodes representing more fine-grained information. VideoTree is *adaptive*, meaning that our method allocates more frames to relevant video regions and fewer frames to irrelevant ones based on the given query. VideoTree is also *hierarchical*. Unlike existing approaches *[67, 89]*, which treat video as a list of frames, we explore the inherent structure within the video data (e.g., events, scenes) to extract fine-grained information relevant to the query.

VideoTree relies on three crucial steps: adaptive breadth expansion (Fig. 1a), relevance-guided depth expansion (Fig. 1b), and LLM-based reasoning (Fig. 1c). To address redundancy in long videos, VideoTree first leverages an adaptive breadth expansion module to extract query-relevant information, forming the initial level of representation. We utilize an iterative process of visual clustering, keyframe captioning, and relevance scoring until sufficient query-relevant information is gathered. Compared to existing approaches *[19, 89]* that rely on dense frame captions, VideoTree selects only sparse keyframes for captioning, which significantly improves inference efficiency and helps avoid irrelevant information that could interfere with accurate video reasoning. To capture more fine-grained information, we introduce a relevance-guided depth expansion step that adds finer, query-specific details in a hierarchical structure, forming a tree-based representation. Finally, we generate video descriptions from the structured representation using a captioner and provide them, along with the query, to the LLM for long video reasoning.

We demonstrate the effectiveness and efficiency of VideoTree by evaluating it on two mainstream long video question answering (LVQA) datasets, EgoSchema *[42]*and NExT-QA *[81]*. Compared existing training-free approaches, VideoTree achieves $2.1\%$ and $4.3\%$ improvements on EgoSchema(subset) and NExT-QA validation set with less inference time or LLM calls. To further validate VideoTree effectiveness on very long videos, we test our method on the long split of the recent Video-MME benchmark *[10]* and VideoTree achieves better performance than the strong proprietary GPT-4V model. Our ablation studies show that VideoTree outperforms the the same category methods (VideoAgent *[67]* and LLoVi *[89]*) under all number of captions and observes better efficiency-effectiveness trade-off. We further provide addition results on open-source LLM, where VideoTree shows strong generalization ability across different language backbone models and achieves $4.8\%$ improvements against the LangRepo approach *[19]*.

## 2 Related Work

Structural Video Representation. Video understanding *[26, 30, 32, 34, 35, 39, 52, 56, 61, 64, 74, 76, 78, 83]* has shown impressive advancement in both views of comprehension and efficiency. Recently, several video-language methods *[1, 15, 28, 38, 50, 53, 77, 80, 84, 85, 87, 88]* have further introduced a structured understanding of video frames to allow compact and efficient recognition of scene contexts. For example, HierVL *[1]* proposes a *bottom-up* hierarchical video-language embedding that capture video representations across short and long time periods. VideoReCap *[15]* introduces a progressive video captioning approach that generates short clip-level captions and summarizes them into longer segments. These methods process long videos by progressively building high-level knowledge from local temporal information, i.e. in a bottom-up fashion that first captures all low-level details and then aggregates. This results in significant computational and time overhead. In contrast, inspired by the existing coarse-to-fine video understanding works *[73, 79]*, VideoTree proposes a novel top-down approach with a tree structure, enabling efficient and effective long video understanding by dynamically extracting query-relevant keyframes for LLM reasoning.

Video Understanding with LLMs. Inspired by the powerful reasoning capabilities of LLMs, recent works have explored using LLMs to address complex video-related tasks. Since LLMs primarily process text, various methods *[2, 12, 18, 22, 25, 27, 29, 31, 40, 44, 59, 71, 75, 90]* have been developed to efficiently train multimodal projectors to connect the visual encoder and LLMs or leverage caption-centric information. Past works *[6, 9, 19, 21, 58, 60, 65, 67, 72]* has investigated training-free combinations of captioners and LLMs for video understanding. Specifically, LLoVi *[89]* proposes a simple language-guided video understanding method. First, it extracts short-term video descriptions with a captioning model, and then an LLM summarizes these dense captions and responds to the given prompt. VideoAgent *[67]* introduces a multi-round frame search strategy using an LLM agent. Unlike existing approaches, we propose a novel method to extract the key information from videos in an adaptive and coarse-to-fine manner with the agent, improving both efficiency and performance on long video understanding tasks. Moreover, VideoTree improves interpretability by highlighting key visual clues for LLM reasoning via its human-readable tree structure.

## 3 VideoTree Method

We present VideoTree, a framework for constructing a query-adaptive, hierarchical video representation for efficient LLM reasoning over long videos. As illustrated in Fig. 2, the VideoTree framework consists of three main steps: adaptive breadth expansion, relevance-guided depth expansion, and LLM video reasoning. Given the highly redundant nature of long videos, VideoTree first leverages an adaptive breadth expansion module to extract query-relevant information from the video, forming the initial level of representation (Sec. 3.1). To capture finer-grained details, we propose a relevance-guided depth expansion module that progressively adds finer-grained, query-specific details to in a hierarchical manner, forming a tree-based representation (Sec. 3.2). Finally, we extract the video description from the constructed tree representation by using a captioner to caption selected frames. We feed it, along with the query, into the LLM for long video reasoning (Sec. 3.3).

### 3.1 Adaptive Breadth Expansion

Video data is often highly redundant, and long videos can contain substantial amounts of irrelevant information relative to the given video query. Addressing this redundancy and filtering out irrelevant content is crucial for efficient and effective long video understanding. Existing approaches *[66, 86]* select a fixed number of keyframes as the key information. However, as discussed in Sec. 1, this fixed keyframe selection is sub-optimal for a general long video-language understanding framework, since the information density varies across videos—some contain numerous scene changes, while others remain largely static. To address this, we propose an adaptive breadth expansion module that constructs the first level of the tree representation by dynamically identifying keyframes that are relevant to the given query. Specifically, as shown in the left of Fig. 2 (Step 1), given the video and a query about it, we build the first level of the tree by iterating three operations: visual clustering, cluster captioning, and relevance scoring. These operations first group similar frames together, then generate captions for each cluster, and use the LLM to determine how relevant each cluster is to the query. VideoTree iterate these operations until getting enough query-relevant information from long videos in an adaptive manner. In the following paragraphs, we provide a detailed motivation and introduction for each operation.

#### Visual Clustering.

To reduce the redundancy, we first propose a visual clustering operation that groups the video frames based on semantic similarity, allowing the model to focus on representative frames from each cluster while discarding repetitive or irrelevant content. Specifically, given a video sequence $V=(F_{1},F_{2}...,F_{n})$, where $F_{i}$ is the frame at the time step $i$ and $n$ is the length of the video, we extract visual features for each frame with the pre-trained visual encoder *[57]* $E$, such that $f_{i}=E(F_{i})$, where $f_{i}\in\mathbb{R}^{d}$ is the visual features extracted by the frame $F_{i}$. These features serve as a compact representation of each frame’s visual content, capturing diverse semantics of each frame, such as scenes and objects. We then use K-Means clustering *[41]* to group frame features into $k$ distinct clusters based on their similarity, which we denote as: $(C_{1},\ldots,C_{k}),\,(c_{1},\ldots,c_{k})=\text{K-Means}((f_{1},\ldots,f_{n}),k)$ (1) where, $C_{i}$ is the $i$th cluster that groups multiple frames, $c_{i}$ is the centroid vector for the $i$th cluster and $k$ is the number of clusters. This clustering process reduces the redundancy within the video by converting the input from $n$ frames into $k$ clusters of similar frames (where $n\gg k$), effectively summarizing the video into $k$ keyframes (cluster center frame) that capture the essential semantics.

#### Cluster Captioning.

To better extract the key semantics from each cluster, we leverage a captioner to convert the keyframe information (a single frame or short clip around the keyframe) from each cluster to a textual description. Specifically, for the cluster $C_{i}$, we find the keyframe $F_{i}$ that is closest to the centroid vector $c_{i}$ and consider it as the keyframe of the $i$th cluster. We then feed the extracted keyframe (or the key clip) into the VLM-based captioner $Cap(\cdot)$ *[36, 93]* and obtain a text caption $t_{i}=Cap(F_{i})$ for each cluster. These text captions serve as detailed descriptions of the key semantics from the corresponding clusters.

#### Relevance Scoring.

To encourage the model to extract query-relevant information, after obtaining the cluster captions $t$, we leverage the reasoning capability of the LLM to assess whether the extracted information are sufficient for answering the given query. To this end, we first feed all cluster captions $\{t_{i}\;\forall i\in[1,\ldots,k]\}$ from the last operation and the video query $Q$ into the LLM and output a set of relevance scores $\{r_{i}\;\forall i\in[1,\ldots,k]\}$ for each cluster, where $r_{i}$ is the relevance of the $i_{th}$ cluster. Specifically, to obtain each $r_{i}$, we prompt the LLM with the captions and the query, asking it to assign a relevance score to each caption, with three levels: 1 (not relevant), 2 (somewhat relevant), and 3 (highly relevant). See Tab. 16 for all detailed prompts.

Then, we adaptively extract the query-relevant information within the video by iterating the clustering, captioning, and relevance scoring operation. Specifically, given the list of relevance scores for each cluster, we set a threshold of the number of highly relevant clusters  $rele\_num\_thresh$  to decide the stop of the adaptive process. We also set a maximum value for the number of clusters (max_breadth) to avoid infinite loops. If the number of highly relevant clusters is below the requirement, that indicates the information extracted from the current cluster assignment is insufficient for the LLM to answer the video query. In that case, we increase the number of clusters  $k$  by double the original number and repeat the clustering, captioning, and relevance scoring operations. If the number of high-relevance clusters meets the threshold  $rele\_num\_thresh$  or the number of clusters reaches max_breadth, we append the extracted clusters with their keyframes to the tree's first layer and continue to the next step (Algorithm 1, lines 2-11 for details).

![img-1.jpeg](images/2.jpeg)
Figure 2. A detailed view of VIDEOTREE. To construct the tree structure, we begin with Adaptive Breadth Expansion (Step 1), which dynamically extracts query-relevant key information, considering both video and question inputs. Then, starting from the highly relevant root nodes, we explore deeper into the tree branches with Relevance-guided Depth Expansion (Step 2), re-clustering at each level to capture finer visual cues. Finally, we gather the selected nodes (keyframes), caption them, and arrange them in temporal order for LLM reasoning (Step 3).

# 3.2. Relevance-Guided Depth Expansion

After obtaining the first-level clusters and their keyframes, VIDEOTREE captures high-level query-relevant information from the video input. However, some video regions are information-dense and critical for answering the query, requiring a more detailed selection of keyframes. Existing approaches, such as SeViLA [86] and VideoAgent [67], typically treat the selected frames as an unstructured list, overlooking the potential internal structure within the video data. To address this, as shown in Step 2 of Fig. 2, we construct a hierarchical video representation on top of the clusters from the previous breadth expansion step, allowing us to efficiently extract query-relevant details by leveraging the semantic relationships within the video data. Specifically, we expand the depth of the tree by sub-clustering the clusters with higher relevance scores from the first step. The intuition is that for high-relevance clusters, the LLM requires more detailed, granular information, while for low-relevance clusters, more information could actually lead to irrelevant details being included and could thus overwhelm the LLM, leading to incorrect reasoning.

To build the hierarchical structure, we use the relevance of a top-level cluster to determine how many levels of more granular information will be extracted from it. Since the relevance score  $r$  falls into one of three levels, we handle each first-level cluster differently based on its assigned relevance level. For "somewhat relevant" clusters, we re-cluster the first-level cluster into  $w$  sub-clusters, where  $w$  represents the tree's branch width, ensuring that more keyframes are allocated to these moderately relevant clusters. For "highly relevant" clusters, we re-cluster into a two-level tree with a branch width of  $w$  using hierarchical clustering while keeping the 1st-level cluster information from the previous K-Means step. This coarse-to-fine exploration strategy allows for the detailed extraction of relevant information, supporting comprehensive video analysis for complex queries. We repeat this process for all first-level medium- and highly-relevant clusters and build the hierarchical structure of VideoTree (lines 12-15 in Algorithm 1). After the breadth and depth expansion steps, we obtain the tree-based video representation for LLM reasoning over the long video.

### 3.3 LLM Video Reasoning

Finally, in order to use the LLM’s ability on video reasoning, we need to present the LLM with a text-based video description. To this end, we traverse the nodes of the tree starting at the roots and expanding to the leaves, extracting keyframes from the tree’s clusters at all levels and passing them into the captioner to obtain keyframe (short clip) captions. We then sort these keyframe (short clip) captions in temporal order and concatenate them into a textual description of the video. Finally, we pass this description and the input query to the LLM and output the final answer (see line 16-18 in Algorithm 1). Our full prompt is in Tab. 17.

## 4 Experimental Setup

#### Tasks & Datasets.

We test VideoTree on three diverse long-form video question-answering benchmarks: (1) EgoSchema *[42]*, a long-range video question-answering benchmark consisting of 5K multiple choice question-answer pairs spanning 250 hours of video and covering a wide range of human activities. Our ablation studies are conducted on the official validation set of EgoSchema which contains 500 questions (referred to as the EgoSchema Subset). The videos are 180 seconds long on average. (2) NExT-QA *[81]*, a video question-answering benchmark for causal and temporal reasoning. It contains 5440 videos with an average length of 44s and approximately 52K questions. NExT-QA contains 3 different question types: Temporal (Tem.), Causal (Cau.), and Descriptive (Des.). (3) Video-MME *[10]* is a recent-proposed comprehensive evaluation benchmark for video analysis. We test VideoTree on the “long-term videos” split of the dataset (long split), whose average video length is 44 minutes, ranging from 30-60 minutes.

#### Implementation Details.

We adopt GPT-4 *[46]* as our LLM for all the main results. We also provide the results with open-source LLM (Sec. 5.2) and other proprietary LLMs (Sec. 9). Following VideoAgent *[67]*, we leverage EVA-CLIP-8B *[57]* as our visual encoder and also provide experimental analysis with smaller visual encoder in Sec. 5.2. Following VideoAgent *[67]*, we leverage CogAgent *[13]* as the captioner for NExT-QA benchmark and use LaViLa *[93]* as our captioner for the EgoSchema benchmark due to its ego-centric video pretraining (we also show results in Tab. 14 using a unified captioner (LLaVA1.6-7B *[36]*) for all benchmarks). For Video-MME, we directly use the default unified LLaVA1.6-7B captioner. We preprocess videos by simply sampling the original frames at 1FPS for EgoSchema and NExT-QA benchmark and 0.125 FPS for Video-MME. The best-performing average number of captions for EgoSchema subset, Next-QA and Video-MME is $62.4$, $12.6$ and $128$, respectively. We ablate our hyper-parameter choices in Sec. 9.

#### Evaluation Metrics.

We evaluate VideoTree on all datasets under the multiple-choice QA setting. We utilize standard accuracy metrics for all experiments.

## 5 Results

### 5.1 Comparison with Existing Approaches

#### Comparison with training-free methods.

Sec. 5.1 shows a comparison of the existing training-free works and VideoTree on EgoSchema and NExT-QA benchmarks. We compare our methods with three types of systems: those using all open-source LLMs *[19, 51, 54]*, those with proprietary MLLMs *[20, 49]*, and the most similar class to ours, which consists of methods with open-source captioners and proprietary LLMs *[6, 9, 43, 65, 67, 72, 89]*. Specifically, compared with the methods that leverage the same VLM (captioner) and LLM *[67, 72, 89]*, VideoTree significantly outperforms these methods on both EgoSchema and NExT-QA benchmarks. Comparing with VideoAgent *[9]* which also uses video-specific models (Video-LLaVA *[30]*, Vi-CLIP from InternVid *[69]*) which were trained on extensive video data, VideoTree still performs better on EgoSchema. Moreover, comparing with the methods that utilize strong multimodal LLMs, VideoTree significantly outperforms IG-VLM *[20]* (based on GPT-4V*[45]*) on both EgoSchema and NExT-QA benchmarks and obtains comparable results on the EgoSchema full test set compared to the recent LVNet *[49]* (which uses the more powerful GPT-4o for both captioner and LLM) while outperforming LVNet on NExT-QA benchmarks. Additionally, we observe a significant gap between VideoTree and the open-source LLM-based approaches, highlighting the need of strong LLM reasoning module in our method. For the sake of making a fair comparison, we also show VideoTree’s ability using open-source LLM in Tab. 4, where we obtain an $4.8\%$ improvement on the EgoSchema subset. These results showcase the effectiveness of VideoTree compared with existing training-free methods. Moreover, VideoTree is also more efficient: we show analyses measuring the number of captions in Fig. 3 and inference time in Tab. 3, where VideoTree is more efficient than relevant baselines.

|  Model | (M)LLM | EgoSchema |   | NExT-QA  |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |  Sub. | Full | Tem. | Cau. | Des. | Avg.  |
|  Based on Open-source Captioners and LLMs  |   |   |   |   |   |   |   |
|  MVU [51] | Mistral-13B | 60.3 | 37.6 | 55.4 | 48.1 | 64.1 | 55.2  |
|  LangRepo [19] | Mixtral-8×7B | 66.2† | 41.2 | 51.4 | 64.4 | 69.1 | 60.9  |
|  Video-LLaVA+INTP [54] | Vicuna-7B v1.5 | - | 38.6 | 58.6 | 61.9 | 72.2 | 62.7  |
|  Based on Proprietary MLLMs  |   |   |   |   |   |   |   |
|  IG-VLM [20] | GPT-4V | 59.8 | - | 63.6 | 69.8 | 74.7 | 68.6  |
|  LVNet [49]2 | GPT-4o | 68.2 | 61.1 | 65.5 | 75.0 | 81.5 | 72.9  |
|  Based on Open-source Captioners and Proprietary LLMs  |   |   |   |   |   |   |   |
|  ProViQ [6] | GPT-3.5 | 57.1 | - | - | - | - | 64.6  |
|  LLoVi [89] | GPT-3.5 | 57.6 | 50.3 | - | - | - | -  |
|  MoReVQA [43] | PaLM-2 | - | 51.7 | 64.6 | 70.2 | - | 69.2  |
|  Vamos [65] | GPT-4 | 51.2 | 48.3 | - | - | - | -  |
|  LLoVi [89] | GPT-4 | 61.2 | - | 61.0 | 69.5 | 75.6 | 67.7  |
|  VideoAgent [67] | GPT-4 | 60.2 | 54.1 | 64.5 | 72.7 | 81.1 | 71.3  |
|  VideoAgent [9] | GPT-4 | 62.8 | 60.2 | - | - | - | -  |
|  LifelongMemory [72]3 | GPT-4 | 64.1 | 58.6 | - | - | - | -  |
|  VIDEOTREE (Ours) | GPT-4 | 66.2 | 61.1 | 70.6 | 76.5 | 83.9 | 75.6  |

Table 1. Comparison with other training-free methods on EgoSchema and NExT-QA. VIDEOTREE outperforms the existing approaches on all evaluation metrics.

|  Method | Acc  |
| --- | --- |
|  Proprietary MLLM  |   |
|  GPT-4V | 53.5  |
|  GPT-4o | 65.3  |
|  Gemini 1.5 Pro | 67.4  |
|  Open-Source MLLM  |   |
|  LongVA | 46.2  |
|  VITA | 48.6  |
|  InternVL2-34B | 52.6  |
|  VILA-1.5-40B | 53.8  |
|  Oryx-1.5-34B | 59.3  |
|  LLaVA-NeXT-Video-72B | 61.5  |
|  Qwen2-VL-72B | 62.2  |
|  Training-free Approach  |   |
|  LLoVi | 48.8  |
|  VIDEOTREE (Ours) | 54.2  |

Table 2. Video-MME long split results. VIDEOTREE outperforms the strong proprietary GPT-4V model and many other specially-trained open-source video MLLMs (e.g. InternVL2-34B, VILA-1.5-40B) despite being training-free.

Evaluating on Very Long Videos. To further highlight the strength of our approach on longer videos, we include results on Video-MME [10]'s long split, which contains a diverse set of very long videos (up to 1 hour, with an average of 44 minutes). We compare our training-free method with three types of models, including proprietary MLLMs [8, 45, 47] and open-source MLLM [3, 4, 11, 37, 63, 66, 91, 92], both of which are trained on large-scale video(image) data, and training-free baseline LLoVi [89]. As shown in Sec. 5.1, compared to the training-free baseline, LLoVi, VIDEOTREE achieves a substantial  $5.4\%$  improvement on the long split of the Video-MME benchmark, demonstrating its effectiveness in understanding videos across long time-scales. Compared to proprietary MLLMs, VIDEOTREE outperforms the strong GPT-4V [45] model by  $0.7\%$ . However, there is still a gap between VIDEOTREE and powerful long-context proprietary MLLMs (GPT-4o [47], Gemini 1.5 Pro [8]). When comparing to open-source MLLMs that were extensively trained on video data, our training-free VIDEOTREE method outperforms a number of these strong MLLMs including ViLA-1.5-40B [33] and Intern-VL2 [4]. VIDEOTREE achieves strong performance without additional training on long video data.

# 5.2. Analysis

Below, we provide a detailed analysis of VIDEOTREE framework. All quantitative analyses are conducted on the validation tion subset of the EgoSchema dataset. First, we analyze the trade-off between efficiency and effectiveness, showing that our method has better efficiency and performance across all settings compared to existing methods. We then provide an comprehensive ablation study for different design choice of VIDEOTREE. Finally, we visualize the tree from VIDEOTREE and show the clusters VIDEOTREE chooses to expand, qualitatively supporting its quantitative gains.

# 5.2.1. Efficiency-Effectiveness Analysis

In Tab. 3, we show the efficiency-effectiveness trade-off of our approach compared to existing methods. Specifically, we compare VIDEOTREE with LLoVi [89] using the same GPT-4 model as LLM (and same captioner). Comparing to the best model, LLoVi, VIDEOTREE-fast (which uses fewer frames by changing the hyper-parameters) achieves a  $2.4\%$  improvement on the EgoSchema subset with only  $33\%$  the time cost. Moreover, our best model obtains a  $5.0\%$  improvement with less overall inference time compared to both LLoVi models. Profiling the inference time spent in different modules (including frame captioning, extracting keyframes/caption summarization, performing QA), we find that our hierarchical keyframe selection consumes a reasonable amount of time while significantly reducing the time cost in the captioning stage and boosting long video understanding performance. We also provide an ablation of average LLM calls and compared with VideoAgent [67] in Tab. 9 showing that VIDEOTREE requires fewer LLM calls while having better performance. These results show that

|  Method | Captions | Captioner (s) | Keyfr. (s) | QA (s) | Overall (s) | Acc.  |
| --- | --- | --- | --- | --- | --- | --- |
|  LLoVi-fast | 16 | 2.0 | 0 | 1.9 | 3.9 | 57.8  |
|  LLoVi-best | 180 | 22.4 | 0 | 2.4 | 24.8 | 61.2  |
|  VIDEOTREE-fast | 13.6 | 1.6 | 4.4 | 1.8 | 7.8 | 63.6  |
|  VIDEOTREE-best | 62.4 | 7.8 | 10.2 | 2.1 | 20.1 | 66.2  |

Table 3. Efficiency-Effectiveness comparison between LLoVi and our approach. We benchmark the time cost of VIDEOTREE and LLoVi [89], split into seconds spend in frame captioning, extracting keyframes, performing QA, and also report overall time. Using only  $33\%$  inference time, VIDEOTREE(fast) already achieves both better performance compared to LLoVi(best).

|  Method | # Caption | Acc. | Inf Time (s)  |
| --- | --- | --- | --- |
|  Based on Mistral-7B  |   |   |   |
|  LLoVi | 180 | 50.8 | -  |
|  LangRepo | 180 | 60.8 | 87.2  |
|  VIDEOTREE (ours) | 32 | 63.0 | 24.3  |
|  Based on Mistral-8×7B (12B)  |   |   |   |
|  LangRepo | 180 | 66.2 | 162.1  |
|  VIDEOTREE (ours) | 32 | 71.0 | 50.3  |

Table 4. Accuracy on the EgoSchema subset when using open-source LLM Reasoners and log-likelihood classifier. VIDEOTREE obtains better performance with less inference time on both 7B and 12B LLMs comparing to the LangRepo baseline [19].

|  Module | ES Acc.  |
| --- | --- |
|  VIDEOTREE | 66.2  |
|  - Depth Expansion | 64.4  |
|  - Adaptive Breadth Expansion | 61.2  |

Table 5. Effect of different VIDEOTREE components. Both Adaptive Breadth Expansion and Depth Expansion modules contribute significantly to the effectiveness of VIDEOTREE.

VIDEOTREE has better effectiveness and efficiency compared to the existing method.

# 5.2.2. Ablation Study

In this section, we conduct ablating different parts of VIDEOTREE on the EgoSchema subset. We ablate three features: Number of captions, applying open-source LLM and different VIDEOTREE components. We include more extensive ablations (including hyper-parameters and the design of captioner/LLM/vision encoder) in Appendix Sec. 9. Number of Captions. In Fig. 3, we compare VIDEOTREE with existing methods under different caption settings. Under similar average frame caption settings (7, 9, 11), VIDEOTREE outperforms LLoVi [89] and VideoAgent [67] by  $6.5\%$  and  $2.0\%$  on average accuracy across all three settings. Moreover, unlike the non-hierarchical VideoAgent baseline, which suffers from performance degradation after 11 frame captions (performing worse with 14 frame captions), our method continues improving, generalizing to 62.4 frame captions and achieving  $6\%$  boost at its peak. It high lights the importance of VIDEOTREE's hierarchical nature.

![img-2.jpeg](images/3.jpeg)
Figure 3. Ablating the number of captions. Given approximately the same number of frames, VIDEOTREE substantially outperforms LLoVi and VideoAgent. Our hierarchical nature also allows it to generalize better to more frames and perform better overall.

Open-source LLM Reasoner. To validate the effectiveness of VIDEOTREE with open-source LLM reasoners (rather than GPT4), in Tab. 4, we report the performance of VIDEOTREE using 7B and 12B versions of the Mistral model [16, 17] as the LLM reasoner. We compare with LLoVi [89] and LangRepo [19]. For a maximally fair comparison, we follow LangRepo's evaluation pipeline, using a log-likelihood classifier that scores all options and takes the highest-scoring one. VIDEOTREE substantially outperforms the baseline approaches on both 7B and 12B Mistral models while only requiring  $20\%$  of the frame captions. Specifically, compared to LangRepo, which uses complex textual summarization modules, VIDEOTREE achieves  $2.2\%$  and  $4.8\%$  better EgoSchema subset performance while using about  $72.5\%$  and  $69.0\%$  less inference time on Mistral 7B and 12B LLM, respectively. These results confirm that VIDEOTREE's effectiveness and efficiency transfer to open-source models. VIDEOTREE Components. In Tab. 5, we report the effectiveness of the different components in VIDEOTREE. Specifically, removing the depth expansion module brings a  $1.8\%$ drop in performance, showing the importance of the hierarchical design of VIDEOTREE. Removing the adaptive breadth expansion brings another  $3.2\%$  decrease, verifying the effectiveness of the adaptive nature of VIDEOTREE.

![img-3.jpeg](images/4.jpeg)
Figure 4. Qualitative examples of VIDEOTREE. Red options are answered wrongly with uniformly sampled 32 frames. Green options are answered correctly with VIDEOTREE. Best viewed in color.

# 5.2.3. Qualitative Analysis

In Figure 4, we visualize qualitative results from VIDEOTREE. Specifically, we show the keyframes and their captions extracted by our adaptive tree representation given a video query. This example is drawn from EgoSchema, and shows the query format, which consists of a query and multiple-choice answers. With the proposed VIDEOTREE strategy, we split a complex multi-scene video (e.g. cleaning house across rooms) into several key scenes via visual clustering and determine the most query-relevant scene via the relevance score. We then obtain more fine-grained visual cues by descending into each relevant cluster (Levels 2 and 3 in Figure 4). For example "C opens a washing machine" is deemed highly relevant to the question, which asks about the sequence of events. At the same time, frames like "C moves around" are deemed irrelevant to the query and not expanded. In the end, VIDEOTREE shows a dynamic ability to select relevant segments and answer the given question correctly with only  $50\%$  of the baseline's 32 input captions. The LLoVi (fixed uniformly sampling) fails to correctly answer the question, sampling a large number of redundant and irrelevant frames. We also provide additional qualitative results in supplementary materials Sec. 12.

# 6. Conclusion

In this work, we proposed VIDEOTREE, an adaptive and hierarchical framework for LLM reasoning over long-form videos. VIDEOTREE adaptively extracts query-relevant keyframes from the video input in a coarse-to-fine manner and organizes them into a hierarchical representation, enabling the LLM to effectively handle complex queries. VIDEOTREE resulted in strong performance on three popular datasets (EgoSchema, NExT-QA, and Video-MME), while also improving efficiency by reducing the inference time and LLM calls. In our qualitative analysis, we showed that given a complex multi-scene video and its query, VIDEOTREE is capable of extracting key scenes and zooming into more detailed information that is highly related to the query. In the future, as more advanced captioners and stronger LLMs become available, the modular design of VIDEOTREE holds the potential for even greater performance and adaptability. Acknowledgments We thank Ce Zhang, David Wan, and Jialu Li for their helpful discussions, and the reviewers for their feedback. This work was supported by DARPA ECOLE Program No. HR00112390060, NSF-AI Engage Institute DRL-2112635, DARPA Machine Commonsense (MCS) Grant N66001-19-2-4031, ARO Award W911NF2110220, ONR Grant N00014-23-1-2356, Sony Faculty Innovation award, Laboratory for Analytic Sciences via NC State University, and Accelerate Foundation Models Research program. The views contained in this article are those of the authors and not of the funding agency.

## References

- [1] Kumar Ashutosh, Rohit Girdhar, Lorenzo Torresani, and Kristen Grauman. Hiervl: Learning hierarchical video-language embeddings. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 23066–23078, 2023. - [2] Jun Chen, Deyao Zhu, Kilichbek Haydarov, Xiang Li, and Mohamed Elhoseiny. Video ChatCaptioner: Towards enriched spatiotemporal descriptions, 2023. - [3] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, Bin Li, Ping Luo, Tong Lu, Yu Qiao, and Jifeng Dai. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. arXiv preprint arXiv:2312.14238, 2023. - [4] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to gpt-4v? closing the gap to commercial multimodal models with open-source suites. arXiv preprint arXiv:2404.16821, 2024. - [5] Zesen Cheng, Sicong Leng, Hang Zhang, Yifei Xin, Xin Li, Guanzheng Chen, Yongxin Zhu, Wenqi Zhang, Ziyang Luo, Deli Zhao, and Lidong Bing. Videollama 2: Advancing spatial-temporal modeling and audio understanding in video-llms. arXiv preprint arXiv:2406.07476, 2024. - [6] Rohan Choudhury, Koichiro Niinuma, Kris M. Kitani, and Laszlo A. Jeni. Zero-shot video question answering with procedural programs. arXiv preprint arXiv:2312.00937, 2023. - [7] Jiwan Chung and Youngjae Yu. Long Story Short: a summarize-then-search method for long video question answering, 2023. - [8] Machel Reid et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. ArXiv, abs/2403.05530, 2024. - [9] Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. arXiv preprint arXiv:2403.11481, 2024. - [10] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. arXiv preprint arXiv:2405.21075, 2024. - [11] Chaoyou Fu, Haojia Lin, Zuwei Long, Yunhang Shen, Meng Zhao, Yifan Zhang, Shaoqi Dong, Xiong Wang, Di Yin, Long Ma, Xiawu Zheng, Ran He, Rongrong Ji, Yunsheng Wu, Caifeng Shan, and Xing Sun. Vita: Towards open-source interactive omni multimodal llm, 2024. - [12] Bo He, Hengduo Li, Young Kyun Jang, Menglin Jia, Xuefei Cao, Ashish Shah, Abhinav Shrivastava, and Ser-Nam Lim. Ma-lmm: Memory-augmented large multimodal model for long-term video understanding, 2024. - [13] Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxuan Zhang, Juanzi Li, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. CogAgent: A visual language model for GUI agents, 2023. - [14] Gabriel Ilharco, Mitchell Wortsman, Ross Wightman, Cade Gordon, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, Hongseok Namkoong, John Miller, Hannaneh Hajishirzi, Ali Farhadi, and Ludwig Schmidt. Openclip, 2021. If you use this software, please cite it as below. - [15] Md Mohaiminul Islam, Ngan Ho, Xitong Yang, Tushar Nagarajan, Lorenzo Torresani, and Gedas Bertasius. Video ReCap: Recursive captioning of hour-long videos. arXiv preprint arXiv:2402.13250, 2024. - [16] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7b, 2023. - [17] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, Gianna Lengyel, Guillaume Bour, Guillaume Lample, Lélio Renard Lavaud, Lucile Saulnier, Marie-Anne Lachaux, Pierre Stock, Sandeep Subramanian, Sophia Yang, Szymon Antoniak, Teven Le Scao, Théophile Gervet, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mixtral of experts, 2024. - [18] Peng Jin, Ryuichi Takanobu, Wancai Zhang, Xiaochun Cao, and Li Yuan. Chat-UniVi: Unified visual representation empowers large language models with image and video understanding, 2024. - [19] Kumara Kahatapitiya, Kanchana Ranasinghe, Jongwoo Park, and Michael S Ryoo. Language repository for long video understanding. arXiv preprint arXiv:2403.14622, 2024. - [20] Wonkyun Kim, Changin Choi, Wonseok Lee, and Wonjong Rhee. An image grid can be worth a video: Zero-shot video question answering using a vlm. arXiv preprint arXiv:2403.18406, 2024. - [21] Dohwan Ko, Ji Soo Lee, Wooyoung Kang, Byungseok Roh, and Hyunwoo J. Kim. Large language models are temporal and causal reasoners for video question answering, 2023. - [22] Bruno Korbar, Yongqin Xian, Alessio Tonioni, Andrew Zisserman, and Federico Tombari. Text-conditioned resampler for long form video understanding, 2024. [23] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer, 2024. - [24] Jiapeng Li, Ping Wei, Wenjuan Han, and Lifeng Fan. Intentqa: Context-aware video intent reasoning. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11963–11974, 2023. - [25] KunChang Li, Yinan He, Yi Wang, Yizhuo Li, Wenhai Wang, Ping Luo, Yali Wang, Limin Wang, and Yu Qiao. VideoChat: Chat-centric video understanding, 2024. - [26] Kunchang Li, Xinhao Li, Yi Wang, Yinan He, Yali Wang, Limin Wang, and Yu Qiao. Videomamba: State space model for efficient video understanding. arXiv preprint arXiv:2403.06977, 2024. - [27] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, Limin Wang, and Yu Qiao. MVBench: A comprehensive multi-modal video understanding benchmark, 2024. - [28] Linjie Li, Yen-Chun Chen, Yu Cheng, Zhe Gan, Licheng Yu, and Jingjing Liu. HERO: Hierarchical encoder for video+language omni-representation pre-training, 2020. - [29] Yunxin Li, Xinyu Chen, Baotain Hu, and Min Zhang. LLMs meet long video: Advancing long video comprehension with an interactive visual adapter in LLMs, 2024. - [30] Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection, 2023. - [31] Bin Lin, Bin Zhu, Yang Ye, Munan Ning, Peng Jin, and Li Yuan. Video-llava: Learning united visual representation by alignment before projection. arXiv preprint arXiv:2311.10122, 2023. - [32] Ji Lin, Chuang Gan, and Song Han. Tsm: Temporal shift module for efficient video understanding. In Proceedings of the IEEE/CVF international conference on computer vision, pages 7083–7093, 2019. - [33] Ji Lin, Hongxu Yin, Wei Ping, Yao Lu, Pavlo Molchanov, Andrew Tao, Huizi Mao, Jan Kautz, Mohammad Shoeybi, and Song Han. Vila: On pre-training for visual language models, 2023. - [34] Kevin Lin, Faisal Ahmed, Linjie Li, Chung-Ching Lin, Ehsan Azarnasab, Zhengyuan Yang, Jianfeng Wang, Lin Liang, Zicheng Liu, Yumao Lu, Ce Liu, and Lijuan Wang. MMVID: Advancing video understanding with GPT-4V(ision), 2023. - [35] Daizong Liu, Xiaoye Qu, Yinzhen Wang, Xing Di, Kai Zou, Yu Cheng, Zichuan Xu, and Pan Zhou. Unsupervised temporal video grounding with deep semantic clustering, 2022. - [36] Haotian Liu, Chunyuan Li, Yuheng Li, Bo Li, Yuanhan Zhang, Sheng Shen, and Yong Jae Lee. Llava-next: Improved reasoning, ocr, and world knowledge, 2024. - [37] Zuyan Liu, Yuhao Dong, Ziwei Liu, Winston Hu, Jiwen Lu, and Yongming Rao. Oryx mllm: On-demand spatial-temporal understanding at arbitrary resolution. arXiv preprint arXiv:2409.12961, 2024. - [38] Haoyu Lu, Mingyu Ding, Nanyi Fei, Yuqi Huo, and Zhiwu Lu. Lgdn: Language-guided denoising network for video-language modeling, 2022. - [39] Fan Ma, Xiaojie Jin, Heng Wang, Yuchen Xian, Jiashi Feng, and Yi Yang. Vista-LLaMA: Reliable video narrator via equal distance to visual tokens, 2023. - [40] Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Shahbaz Khan. Video-ChatGPT: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024), 2024. - [41] James MacQueen et al. Some methods for classification and analysis of multivariate observations. In Proceedings of the fifth Berkeley symposium on mathematical statistics and probability, pages 281–297. Oakland, CA, USA, 1967. - [42] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very long-form video language understanding. Advances in Neural Information Processing Systems, 36, 2024. - [43] Juhong Min, Shyamal Buch, Arsha Nagrani, Minsu Cho, and Cordelia Schmid. MoReVQA: Exploring modular reasoning models for video question answering. arXiv preprint arXiv:2404.06511, 2024. - [44] Shehan Munasinghe, Rusiru Thushara, Muhammad Maaz, Hanoona Abdul Rasheed, Salman Khan, Mubarak Shah, and Fahad Khan. Pg-video-llava: Pixel grounding large video-language models. arXiv preprint arXiv:2311.13435, 2023. - [45] OpenAI. Gpt-4v(ision) system card, 2023. - [46] OpenAI. GPT-4 technical report, 2023. - [47] OpenAI. GPT-4o blog, 2024. - [48] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski. Dinov2: Learning robust visual features without supervision, 2024. - [49] Jongwoo Park, Kanchana Ranasinghe, Kumara Kahatapitiya, Wonjeong Ryoo, Donghyun Kim, and Michael S. Ryoo. Too many frames, not all useful:efficient strategies for long-form video qa, 2024. - [50] Zhiwu Qing, Shiwei Zhang, Ziyuan Huang, Yi Xu, Xiang Wang, Mingqian Tang, Changxin Gao, Rong Jin, and Nong Sang. Learning from untrimmed videos: Self-supervised video representation learning with hierarchical consistency, 2022. - [51] Kanchana Ranasinghe, Xiang Li, Kumara Kahatapitiya, and Michael S. Ryoo. Understanding long videos in one multi-modal language model pass, 2024. - [52] Shuhuai Ren, Linli Yao, Shicheng Li, Xu Sun, and Lu Hou. TimeChat: A time-sensitive multimodal large language model for long video understanding, 2024. - [53] Kate Sanders, Nathaniel Weir, and Benjamin Van Durme. TV-TREES: Multimodal entailment trees for neuro-symbolic video reasoning, 2024. [54] Yuzhang Shang, Bingxin Xu, Weitai Kang, Mu Cai, Yuheng Li, Zehao Wen, Zhen Dong, Kurt Keutzer, Yong Jae Lee, and Yan Yan. Interpolating video-llms: Toward longer-sequence lmms in a training-free manner, 2024. - [55] Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, Zhuang Liu, Hu Xu, Hyunwoo J. Kim, Bilge Soran, Raghuraman Krishnamoorthi, Mohamed Elhoseiny, and Vikas Chandra. Longvu: Spatiotemporal adaptive compression for long video-language understanding, 2024. - [56] Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu, Haozhe Chi, Xun Guo, Tian Ye, Yanting Zhang, Yan Lu, Jenq-Neng Hwang, and Gaoang Wang. Moviechat: From dense token to sparse memory for long video understanding, 2024. - [57] Quan Sun, Jinsheng Wang, Qiying Yu, Yufeng Cui, Fan Zhang, Xiaosong Zhang, and Xinlong Wang. EVA-CLIP-18B: Scaling clip to 18 billion parameters. arXiv preprint arXiv:2402.04252, 2024. - [58] Dídac Surís, Sachit Menon, and Carl Vondrick. Vipergpt: Visual inference via python execution for reasoning. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11888–11898, 2023. - [59] Reuben Tan, Ximeng Sun, Ping Hu, Jui hsien Wang, Hanieh Deilamsalehy, Bryan A. Plummer, Bryan Russell, and Kate Saenko. Koala: Key frame-conditioned long video-LLM, 2024. - [60] Jue Wang, Gedas Bertasius, Du Tran, and Lorenzo Torresani. Long-short temporal contrastive learning of video transformers, 2022. - [61] Junke Wang, Dongdong Chen, Chong Luo, Xiyang Dai, Lu Yuan, Zuxuan Wu, and Yu-Gang Jiang. ChatVideo: A tracklet-centric multimodal and versatile video understanding system, 2023. - [62] Jiawei Wang, Liping Yuan, Yuchen Zhang, and Haomiao Sun. Tarsier: Recipes for training and evaluating large video description models, 2024.

- [63] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024. - [64] Rui Wang, Dongdong Chen, Zuxuan Wu, Yinpeng Chen, Xiyang Dai, Mengchen Liu, Lu Yuan, and Yu-Gang Jiang. Masked video distillation: Rethinking masked feature modeling for self-supervised video representation learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6312–6322, 2023. - [65] Shijie Wang, Qi Zhao, Minh Quan Do, Nakul Agarwal, Kwonjoon Lee, and Chen Sun. Vamos: Versatile action models for video understanding, 2023. - [66] Xijun Wang, Junbang Liang, Chun-Kai Wang, Kenan Deng, Yu Lou, Ming Lin, and Shan Yang. Vila: Efficient video-language alignment for video question answering, 2024. - [67] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. VideoAgent: Long-form video understanding with large language model as agent. arXiv preprint arXiv:2403.10517, 2024. - [68] Yi Wang, Kunchang Li, Yizhuo Li, Yinan He, Bingkun Huang, Zhiyu Zhao, Hongjie Zhang, Jilan Xu, Yi Liu, Zun Wang, et al. Internvideo: General video foundation models via generative and discriminative learning. arXiv preprint arXiv:2212.03191, 2022. - [69] Yi Wang, Yinan He, Yizhuo Li, Kunchang Li, Jiashuo Yu, Xin Ma, Xinhao Li, Guo Chen, Xinyuan Chen, Yaohui Wang, Conghui He, Ping Luo, Ziwei Liu, Yali Wang, Limin Wang, and Yu Qiao. Internvid: A large-scale video-text dataset for multimodal understanding and generation, 2024. - [70] Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Guo Chen, Baoqi Pei, Rongkun Zheng, Jilan Xu, Zun Wang, et al. Internvideo2: Scaling video foundation models for multimodal video understanding. arXiv preprint arXiv:2403.15377, 2024. - [71] Yuxuan Wang, Yueqian Wang, Pengfei Wu, Jianxin Liang, Dongyan Zhao, and Zilong Zheng. LSTP: Language-guided spatial-temporal prompt learning for long-form video-text understanding, 2024. - [72] Ying Wang, Yanlai Yang, and Mengye Ren. LifelongMemory: Leveraging LLMs for answering queries in long-form egocentric videos, 2024. - [73] Ziyang Wang, Yi-Lin Sung, Feng Cheng, Gedas Bertasius, and Mohit Bansal. Unified coarse-to-fine alignment for video-text retrieval. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 2816–2827, 2023. - [74] Zhanyu Wang, Longyue Wang, Zhen Zhao, Minghao Wu, Chenyang Lyu, Huayang Li, Deng Cai, Luping Zhou, Shuming Shi, and Zhaopeng Tu. Gpt4Video: A unified multimodal large language model for lnstruction-followed understanding and safety-aware generation, 2023. - [75] Yuetian Weng, Mingfei Han, Haoyu He, Xiaojun Chang, and Bohan Zhuang. Longvlm: Efficient long video understanding via large language models, 2024. - [76] Chao-Yuan Wu, Yanghao Li, Karttikeya Mangalam, Haoqi Fan, Bo Xiong, Jitendra Malik, and Christoph Feichtenhofer. MeMViT: Memory-augmented multiscale vision transformer for efficient long-term video recognition, 2022. - [77] Rujie Wu, Xiaojian Ma, Hai Ci, Yue Fan, Yuxuan Wang, Haozhe Zhao, Qing Li, and Yizhou Wang. Longvitu: Instruction tuning for long-form video understanding, 2025. - [78] Wenhao Wu. Freeva: Offline mllm as training-free video assistant, 2024. - [79] Zuxuan Wu, Caiming Xiong, Yu-Gang Jiang, and Larry S. Davis. Liteeval: A coarse-to-fine framework for resource efficient video recognition, 2019. - [80] Fanyi Xiao, Kaustav Kundu, Joseph Tighe, and Davide Modolo. Hierarchical self-supervised representation learning for movie understanding, 2022. - [81] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9777–9786, 2021. - [82] Junbin Xiao, Pan Zhou, Tat-Seng Chua, and Shuicheng Yan. Video graph transformer for video question answering, 2022. - [83] Jiaqi Xu, Cuiling Lan, Wenxuan Xie, Xuejin Chen, and Yan Lu. Retrieval-based video language model for efficient long video question answering. arXiv preprint arXiv:2312.04931, 2023. - [84] Mingze Xu, Mingfei Gao, Zhe Gan, Hong-You Chen, Zhengfeng Lai, Haiming Gang, Kai Kang, and Afshin Dehghan. Slowfast-llava: A strong training-free baseline for video large language models, 2024. - [85] Zongxin Yang, Guikun Chen, Xiaodi Li, Wenguan Wang, and Yi Yang. DoraemonGPT: Toward understanding dynamic scenes with large language models (exemplified as a video agent), 2024. - [86] Shoubin Yu, Jaemin Cho, Prateek Yadav, and Mohit Bansal. Self-chained image-language model for video localization and question answering. Advances in Neural Information Processing Systems, 36, 2024. - [87] Abhay Zala, Jaemin Cho, Satwik Kottur, Xilun Chen, Barlas Oguz, Yashar Mehdad, and Mohit Bansal. Hierarchical video-moment retrieval and step-captioning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 23056–23065, 2023. - [88] Bowen Zhang, Hexiang Hu, and Fei Sha. Cross-modal and hierarchical modeling of video and text. In Proceedings of the european conference on computer vision (ECCV), pages 374–390, 2018. - [89] Ce Zhang, Taixi Lu, Md Mohaiminul Islam, Ziyang Wang, Shoubin Yu, Mohit Bansal, and Gedas Bertasius. A simple LLM framework for long-range video question-answering. arXiv preprint arXiv:2312.17235, 2023. - [90] Hang Zhang, Xin Li, and Lidong Bing. Video-llama: An instruction-tuned audio-visual language model for video understanding, 2023. - [91] Peiyuan Zhang, Kaichen Zhang, Bo Li, Guangtao Zeng, Jingkang Yang, Yuanhan Zhang, Ziyue Wang, Haoran Tan, Chunyuan Li, and Ziwei Liu. Long context transfer from language to vision. arXiv preprint arXiv:2406.16852, 2024. - [92] Yuanhan Zhang, Bo Li, haotian Liu, Yong jae Lee, Liangke Gui, Di Fu, Jiashi Feng, Ziwei Liu, and Chunyuan Li. Llavanext: A strong zero-shot video understanding model, 2024. - [93] Yue Zhao, Ishan Misra, Philipp Krähenbühl, and Rohit Girdhar. Learning video representations from large language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6586–6597, 2023.

# VIDEOTREE: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos

Supplementary Material In this supplementary materials, we present the following: limitations (Sec. 7), additional quantitative results (Sec. 8), additional ablation study for VIDEOTREE framework (Sec. 9), the detailed algorithm for VIDEOTREE (Sec. 10), additional implementation details (Sec. 11), additional qualitative analysis (Sec. 12).

# 7. Limitations

Like all LLM-based video-reasoning systems (including dense sampling) our method is limited by the ability of the captioner to accurately capture the contents of sampled frames. However, our method's modular nature means that as captioners improve, we can easily include them into the VIDEOTREE framework; similarly, we can use increasingly strong LLMs as the reasoning backbone of VIDEOTREE. While VIDEOTREE is training-free, it includes a small number of hyperparameters. In Sec. 9, we ablate these hyperparameters, showing that VIDEOTREE outperforms the uniform-sampling baseline regardless of the choice of max depth and branch width. Thus, while better hyperparameters can benefit the method, even with sub-optimal settings VIDEOTREE outperforms the uniform baseline.

# 8. Additional Quantitative Results

# 8.1. Comparison with advanced VideoLLMs on EgoSchema and NExT-QA.

In Tab. 6, we compare VIDEOTREE with advanced VideoLLMs [5, 23, 55, 62, 68, 70] on EgoSchema and NExTQA benchmarks. Without any video-specific training, VIDEOTREE gets comparable performance on EgoSchema fullset and slightly worse results on NExT-QA results, comparison with the methods was trained on large-scale video data and massive GPU hours.

# 8.2. Additional evaluation benchmarks.

IntentQA Results. We report the IntentQA [24] results of VIDEOTREE and compare with existing methods. We first introduce IntentQA [24], which contains 4,303 videos and 16K multiple-choice question-answer pairs focused on reasoning about people's intent in the video. We perform a zero-shot evaluation on the test set containing 2K questions. The videos are more than 44s in average length. We compare our methods with both training-free [19, 20, 86, 89] and finetuned baseline [65, 82]. As shown in Tab. 7, our training-free VIDEOTREE approach achieves  $66.9\%$  zero-shot accuracy on the test set, surpassing the existing training-free approaches LLoVi [89] with  $2.7\%$  improvements and even closing the gap with finetuned method Vamos [65]. This result shows that VIDEOTREE improves performance in answering questions about intent, which is challenging since intent understanding [24] requires the model to understand the various video contexts, including the immediate communicative context, the shared experience, and the commonsense.

|  Method | ES | NExT-QA  |
| --- | --- | --- |
|  InternVideo | 32.1 | -  |
|  Tarsier-34B | 61.7 | 79.2  |
|  VideoChat2 | 60.2 | 61.7  |
|  VideoLLaMA 2 | 63.9 | -  |
|  LLaVA-OV-72B | 62.0 | -  |
|  LongVU | 67.6 | -  |
|  Training-free Methods  |   |   |
|  VIDEOTREE (ours) | 61.1 | 75.6  |

Table 6. Comparison with advanced VideoLLMs on EgoSchema and NExT-QA benchmarks.

|  Method | Accuracy  |
| --- | --- |
|  Fine-tuned Method  |   |
|  VGT | 51.3  |
|  Vamos | 68.5  |
|  Training-free Methods  |   |
|  LangRepo | 59.1  |
|  SeViLA | 60.9  |
|  LLoVi | 64.0  |
|  IG-VLM | 64.2  |
|  VIDEOTREE (ours) | 66.9  |

Table 7. IntentQA Results

Video-MME Short and Medium Split Results. In Tab. 8, we test VIDEOTREE on the short and medium splits of Video-MME benchmark as well. We apply the recent LLaVA-OV-7B model [23] as the frame captioner. Specifically, VIDEOTREE achieves  $67.8\%$  and  $59.9\%$  on Video-MME short and medium split, a more than  $5.7\%$  and  $6.7\%$  improvement compared to LLoVi [89] and LongVA [91].

|  Model | V-MME Short/Med | MLVU-Avg  |
| --- | --- | --- |
|  LLoVi | 62.1/53.2 | 55.1  |
|  LongVA | 61.4/50.9 | 56.3  |
|  VIDEOTREE | 67.8/59.9 | 60.4  |

Table 8. Results on Video-MME (short and medium splits) and MLVU with LlaVA-OV-7B as captioner.

|  Caption Number | Avg LLM Calls | ES Subset Acc  |
| --- | --- | --- |
|  VideoAgent  |   |   |
|  6.4 | 10.2 | 58.4  |
|  8.4 | 10.2 | 60.2  |
|  11.0 | 9.0 | 57.4  |
|  VIDEOTREE (ours)  |   |   |
|  7.1 | 2.3 | 61.0  |
|  9.7 | 2.5 | 61.6  |
|  11.3 | 2.8 | 62.2  |

MLVU Results. In Tab. 8, we test VIDEOTREE on the MLVU validation set. We again use LLaVA-OV-7B [23] as the frame captioner. Results show that VIDEOTREE achieves a  $5.3\%$  and  $4.1\%$  gain over LLoVi [89] and LongVA [91], respectively.

# 9. Additional Ablation Study

In this section, we report additional ablation studies for VIDEOTREE framework. First, we ablate the LLM calls and vision encoder size for our method. Then, we show the effect of the different hyperparameter settings for VIDEOTREE. Finally, we analyze the effect of different VLM/LLM designs for VIDEOTREE. LLM Calls. In Tab. 9, we report the number of average LLM calls of VIDEOTREE and compare with VideoAgent [67]. VIDEOTREE achieves better results on much less LLM calls under similar caption numbers (only about  $30\%$  LLM calls are needed). This is due to the adaptive and hierarchical structure of VIDEOTREE which could extracts more keyframes faster instead of searching one frame a time. This results highlight the advantage of the hierarchical nature of VIDEOTREE in both efficiency and effectiveness, comparing to the non-hierarchical approaches.

Visual Encoder. In Tab. 10, we study the effect of the visual encoder used in the visual clustering operation. We report the results of VIDEOTREE on three different scales of visual encoder: OpenCLIP-B, OpenCLIP-G [14] and EVA-CLIP-8B [57] and compare to VideoAgent [67]  $^{2}$ . VIDEOTREE outperforms VideoAgent by an average of  $6.9\%$  across both encoders. Comparing different visual encoders ranging from 88M to 8B parameters, we see only a marginal drop in performance for VIDEOTREE as the visual encoders decrease in size, indicating that our approach generalizes well to much smaller vision encoders (i.e. only a  $0.2\%$  drop when going from 8B to 88M), making the model more efficient while maintaining strong performance. Additionally, we test the performance of a self-supervised vision encoder for VIDEOTREE. Specifically, we apply DINOv2-base [48] to VIDEOTREE and get  $64.2\%$  on EgoSchema subset, which is  $1.8\%$  lower than the same size of CLIP model.

Table 9. The comparison of average LLM calls for VIDEOTREE and VideoAgent [67] (estimated) under similar frame settings on EgoSchema subset. Results show that VIDEOTREE achieves better results on much less LLM calls.

|  Visual Encoder | Params | Method | Acc.  |
| --- | --- | --- | --- |
|  OpenCLIP-ViT-B | 88M | VideoAgent | -  |
|   |   |  VIDEOTREE | 66.0  |
|  OpenCLIP-ViT-G | 1B | VideoAgent | 59.2  |
|   |   |  VIDEOTREE | 66.2  |
|  EVA-CLIP-8B | 8B | VideoAgent | 59.4  |
|   |   |  VIDEOTREE | 66.2  |

Table 10. Testing different visual encoder design choices in VIDEOTREE. We also compare with VideoAgent[67] to show the effectiveness of our method.

|  Branch Width | ES Acc↑ | #Frame↓  |
| --- | --- | --- |
|  2 | 64.4 | 43.5  |
|  3 | 65.0 | 54.6  |
|  4 | 66.2 | 62.4  |
|  5 | 64.2 | 72.5  |
|  Uniform Baseline | 61.2 | 180  |

Table 11. The effect of different settings for branch width of VIDEOTREE. When the branch width is set to 4, VIDEOTREE achieves the best performance on the EgoSchema subset. Reducing the branch width makes the model more efficient while retaining performance, outperforming all existing approaches.

Hyperparameter Analysis. In Tab. 11, we study the effect of the branch width of the tree-based representation for the VIDEOTREE. The best performance is obtained when the branch width is set to 4. As with depth, excessive branch width reduces the VIDEOTREE performance due to the information overwhelming to the LLM; however, even with the worst branch width setting, VIDEOTREE still outperforms the baseline. In Tab. 12, we study the effect of the max breadth of the adaptive tree-based representation. The results indicate that even with a smaller max tree breadth, VIDEOTREE achieves good performance while using much fewer frames. Increasing the breadth generally increases performance, with the best performance when the max breadth is set to 32. However, having an excessive max breadth leads to worse results, suggesting that incorporating too much information in the adaptive tree-based representation limits the LLM reasoning ability. This links back to the intuition of having an efficient representation for the LLM reasoning over long videos. In Tab. 13, we study the effect of the threshold on the number of highly relevant clusters, which controls the iterative process of the adaptive breadth expansion process. The best performance is obtained when the branch threshold is set to 4. Reducing the threshold improves the efficiency while retaining strong performance compared to the baseline results.

|  Max Breadth | ES Acc | #Frame  |
| --- | --- | --- |
|  8 | 63.0 | 26.9  |
|  16 | 64.0 | 49.0  |
|  32 | 66.2 | 62.4  |
|  64 | 63.2 | 94.6  |
|  Uniform Baseline | 61.2 | 180  |

Table 12. The effect of different settings for the max breadth of the first level of the tree. Results show that when the max breadth is set to 32, VIDEOTREE obtains the best performance. Reducing the max breadth improves efficiency while retaining performance.

|  Threshold | ES Acc | #Frame  |
| --- | --- | --- |
|  2 | 63.6 | 13.9  |
|  3 | 64.4 | 32.2  |
|  4 | 66.2 | 62.4  |
|  5 | 64.8 | 79.2  |
|  Uniform Baseline | 61.2 | 180  |

VLM Captioner. In Tab. 14, we compares the performance of the best captioner (LaViLA for EgoSchema and CogAgent for NExT-QA) with using a LLaVA-1.6-7B [36] captioner everywhere. We observe a comparable performance on NExT-QA compared with the best captioner, while still outperforming all other existing methods in Sec. 5.1. We also observe a drop in performance on the EgoSchema subset while using LLaVA-1.6 captioner, this is likely due to a lack of egocentric data during LLaVA training, which is needed for strong performance on EgoSchema. In the future, we would like to see strong unified captioner that operate well across datasets; these would fit seamlessly into the VIDEOTREE framework, further boosting the performance. Additionally, we test the performance of the question-prompted captioner by adding the video query into the prompt of the LLaVA-1.6 captioner. The results show that on EgoSchema subset, VIDEOTREE with a question-prompted captioner achieves  $63.2\%$  accuracy,  $3.0\%$  lower than the direct captioner.

Table 13. The effect of different settings for the threshold on the number of highly relevant clusters. Results show that when the threshold is set to 4, VIDEOTREE obtains the best performance. Reducing the threshold improves efficiency while retaining performance.

|  Captioner | EgoSchema Sub | NExT-QA  |
| --- | --- | --- |
|  LLaVA-1.6-7B | 59.2 | 73.6  |
|  Best Model | 66.2 | 75.6  |

Table 14. Comparing accuracy with VIDEOTREE using the same captioner throughout (LLaVA1.6-7B) and best captioner for each benchmarks.

LLM Reasoner. We ablate the design choice of captioner and LLM for the VIDEOTREE framework in Tab. 15. With a better LLM, VIDEOTREE can achieve better performance on long video understanding tasks, indicating the potential VIDEOTREE to improve as its modules become more advanced. Notably, our GPT-3.5 variant substantially outperforms existing methods with the same LLM and standard QA prompts (VideoAgent [67]  $48.8\%$ , LLoVi [89]  $51.8\%$ ), achieving  $57.6\%$  accuracy on EgoSchema subset. Tree structure. We first note that our ablation (Tab. 5,  $1.8\%$  improvements) highlights the importance of the tree structure to keyframe selection. To test its utility as a representation for the reasoner LLM, we conducted additional ablations, giving the reasoner a version of the tree's caption linearized in a top-down left-right traversal. On EgoSchema subset, this new version scores  $64.8\%$  while the temporal ordering one scores  $66.2\%$ ; thus, while the tree is key to keyframe selection, the reasoner benefits from temporal order in video tasks.

# 10. Detailed Algorithm

In Algorithm 1, we present the algorithm behind VIDEOTREE.

# Algorithm 1VIDEOTREE

Require: Video frames  $V$ , query  $Q$ , number of clusters  $k$ , threshold for the number of high-relevance cluster  $rele\_num\_thresh$ , maximum number of clusters allowed  $max\_breadth$ , branch width  $w$ , visual encoder  $E$ , LLM  $F_{llm}$ , captioner  $F_{vlm}$ , cluster information  $C$ , relevance score  $R$ , tree-based video representation  $Tree$ 1:  $k\gets k\_init$
2: while  $k \leq \max\_breadth$  do
3:  $C\gets$  VisualClustering  $(E,V,k)$
4:  $Cap \gets$  ClusterCaptioning  $(F_{vlm}, V, C)$
5:  $R\gets$  RelevanceScoring  $(F_{llm},C,Q,Cap)$
6: if count  $(r\in R\mid r = high)\geq$  rele_num_thresh then
7: Tree  $\leftarrow$  Tree.append(C)
8: break
9: end if
10:  $k\gets k*2$
11: end while
12: for  $C_i \in C$  do
13:  $\hat{C}_i\gets$  DepthExpansion  $(E,C_i,R_i,w)$
14: Tree  $\leftarrow$  Tree.append  $(C_i)$
15: end for
16: Cap  $\leftarrow$  GetCaptions  $(F_{vlm}, V, Tree)$
17: pred_answer  $\leftarrow$  LLMReasoning  $(F_{llm}, Cap, Q)$
18: return pred_answer $\triangleright$  Adaptive breadth expansion
$\triangleright$  First level of VIDEOTREE
$\triangleright$  Relevance-guided depth expansion
$\triangleright$  Adding hierarchy of VIDEOTREE
$\triangleright$  LLM Reasoning

|  Method | LLM | ES Acc  |
| --- | --- | --- |
|  LLoVi | GPT-3.5 | 51.2  |
|  VideoAgent | GPT-3.5 | 48.8  |
|  VIDEOTREE (Ours) | GPT-3.5 | 57.6  |
|  LLoVi | GPT-4 | 61.2  |
|  VideoAgent | GPT-4 | 60.2  |
|  VIDEOTREE (Ours) | GPT-4 | 66.2  |

Table 15. The effect of different design choices of the LLM Reasoner for VIDEOTREE.

# 11. Additional Implementation Details

Additional VIDEOTREE Implementation Details. For clustering, we use the kmeans_pytorch library. The hyper-parameter setting for max_breadth, max_depth, branch_width and rele_num_thresh on the EgoSchema and Video-MME benchmark is 32, 3, 4 and 4 and for NExTQA, we set the hyper-parameter as 8, 3, 2, and 3. The initial  $k$  depends on the average video length, and is set to 4 for NExT-QA and 8 for EgoSchema and VideoMME.

Lifelong Memory Reproduce Details. In Sec. 5.1, we report the main results of LifelongMemory [72] which is lower than the number than they reported in their paper. Here, we introduce our reproduce process in detail. For captions, since LifelongMemory authors do not provide the exact caption data/path, we directly utilize the same cap tioner from VIDEOTREE method and all other existing works (LaViLA) and extract the captions by 0.5FPS according to LifelongMemory paper. We then use their code to run the experiments on EgoSchema, however, the results are low and we observed a low success rate of the QA process (only about  $80\%$  success samples). We then update their output format/process code, which boost performance by about  $10\%$  and get the results in Sec. 5.1, but still lower than their paper results. Thus, for fair comparison, we directly reported the reproduced results. Prompt Details. We provide detailed prompts for the relevance scoring prompt in Tab. 16 and LLM reasoning prompt in Tab. 17 on the EgoSchema benchmark. Experiments Compute Resources. All experiments are conducted on 4 (or less) NVIDIA-A6000 GPU and Azure Cloud APIs (for OpenAI models). The minimal GPU memory requirement is 24GB.

# 12. Additional Qualitative Analysis

Additional Visualization. In Fig. 5 we show another visualization from VIDEOTREE. Here, VIDEOTREE localizes a single key activity (embroidering a cloth) taking place in the video and dynamically expands its constituent frames to answer the question correctly using a minimal number of frames. As shown in Figs. 4 and 5, the chosen keyframe distribution depends on the query: general queries yield sparser keyframes that extend to distant parts of the video. Queries with detailed actions/objects yield more concen trated keyframes.

![img-4.jpeg](images/5.jpeg)
Figure 5. Qualitative examples of VIDEOTREE keyframes and captions selection. Red options are answered wrongly with uniformly sampled frames. Green options are answered correctly by VIDEOTREE. Best viewed in color.

Failure Case. We provide the qualitative visualization of a failure case in Fig. 6. Here, we find that the failure was due to the following factors: A) The video had little scene change and multiple similar repeated actions (washing dishes). B) As a result, when VIDEOTREE expands down to more fine-grained details, the captioners give detailed description that contain some hallucinations. These captions miss the correct higher-level keyword (dish) in the selected captions. With stronger captioners, this failure case could potentially be resolved. Human study. We conduct a human study on the accuracy of the keyframe scoring module to measure the quality of the LLM-based keyframe selection. Specifically, we ask a human annotator to judge the relevance of all 1st-level keyframes to the query, and we compare these decisions to the GPT4-based score used to evaluate this feature in VIDEOTREE. On 345 keyframes from 20 EgoSchema videos, results show that the GPT4-based keyframe scoring achieves  $90.7\%$  agreement with our human annotator, suggesting it captures human preferences well.

Table 16. VIDEOTREE with relevance scoring prompt on EgoSchema.

|  User You are presented with a textual description of a first view video clip, it consists of about caption_number frame captions sparsely sampled from the video (#C means the first person view, and #O indicates another). The ultimate goal is to answer a question related to this video, choosing the correct option out of five possible answers. It is crucial that you imagine the visual scene as vividly as possible to enhance the accuracy of your response. After selecting your answer, rate your confidence level in this choice on a scale from 1 to 100, where 1 indicates low confidence and 100 signifies high confidence. Please provide a concise one-sentence explanation for your chosen answer. If you are uncertain about the correct option, select the one that seems closest to being correct. Meanwhile, could you provide a relevance score for each frame caption to evaluate their relevance with the query-answering process. The score is between 1,2,3, where 1 indicates low relevance and 3 signifies high relevance. Please return the relevance score in the format of a list of caption_number scores. Examples: Examples Description: Captions Question: Question Options: A: Option-A. B: Option-B. C: Option-C. D: Option-D. E: Option-E. The prediction, explanation, confidence and frame relevance are (please response in the format of 'prediction:, explanation:, confidence:, frame relevance:')  |
| --- |
|  Assistant prediction, explanation, confidence, frame relevance  |

# User

You are presented with a textual description of a first view video clip, it consists of frame captions sparsely sampled from the video (#C means the first person view, and #O indicates another). The ultimate goal is to answer a question related to this video, choosing the correct option out of five possible answers. It is crucial that you imagine the visual scene as vividly as possible to enhance the accuracy of your response. After selecting your answer, rate your confidence level in this choice on a scale from 1 to 100, where 1 indicates low confidence and 100 signifies high confidence. Please provide a concise one-sentence explanation for your chosen answer. If you are uncertain about the correct option, select the one that seems closest to being correct. Examples: Examples Description: Captions Question: Question Options: A: Option-A. B: Option-B. C: Option-C. D: Option-D. E: Option-E. The prediction, explanation, and confidence is (please response in the format of 'prediction:, explanation: ,confidence:')

# Assistant prediction, explanation, confidence

![img-5.jpeg](images/6.jpeg)
Figure 6. Failure case of VIDEOTREE.