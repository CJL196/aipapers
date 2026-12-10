# Visual Agentic Memory: Enabling Online Long Video Understanding via Online Indexing, Hierarchical Memory, and Agentic Retrieval

Aiden Yiliu Li $^{1}$ Nels Numan $^{1}$ Anthony Steed $^{1}$ $^{1}$ University College London yiliu.li@outlook, a.steed@ucl.ac.uk

## Abstract

Long video understanding requires more than large context windows. It also needs a memory mechanism that decides what visual evidence to retain, keeps it searchable over long horizons, and grounds later reasoning in recoverable observations rather than compressed latent state alone. We propose Visual Agentic Memory (VAM), a training-free framework with three components. Online Indexing supports selective evidence retention under streaming constraints. Hierarchical Memory organises retained evidence in a Parallel Representation that aligns temporal context with spatial observations. Agentic Retrieval searches, inspects, and verifies candidate evidence before producing a grounded answer. On OVO-Bench, VAM achieves the highest RT+BT average (68.41) across all reported baselines, improving over end-to-end use of the same underlying MLLM (Gemini 3 Flash, 67.46). On the month-scale split of MM-Lifelong train@month (105.6 hours over 51 days), VAM reaches 17.11%, second only to ReMA with GPT-5 (17.62%). These results suggest that long-horizon video understanding benefits from treating visual memory as an explicit, inspectable, and queryable substrate. Code is available at https://github.com/yiliu-li/Visual-Agentic-Memory.

## 1 Introduction

A central challenge in long video understanding is that high-bandwidth video capture is now practical, yet turning unbounded streams into a stable, queryable, and verifiable memory substrate remains difficult. Modern multimodal systems can process substantial visual context, but they still struggle to maintain a usable account of what happened, where it happened, and how scenes evolved over time Grauman et al. [2022], Yang et al. [2025b], Chen et al. [2026a], Du et al. [2024]. A system cannot reason about the future or explain the past if earlier observations cannot be retained, localised, and revisited reliably Ha and Schmidhuber [2018], Zhu et al. [2024], Team et al. [2026], Hafner et al. [2023], Agarwal et al. [2025]. The practical question is how archives spanning hours, days, or months can remain searchable, auditable, and useful for downstream reasoning under real-world constraints Lin et al. [2026], Niu et al. [2025], Song et al. [2024], Wu et al. [2024], Zhou et al. [2025].

Existing paradigms address only part of this problem. Direct long-context models remain vulnerable to attention dilution as duration grows Zou et al. [2024], Xue et al. [2025]. Compact memory schemes improve tractability but often weaken recoverability once fine-grained evidence has been discarded. This creates a recoverability collapse in which compressed memory preserves semantic gist while discarding the visual evidence needed for later verification Xie et al. [2026], Song et al. [2025], Ma et al. [2025]. Recursive agentic approaches can also accumulate memory drift when intermediate reasoning cannot be checked against preserved observations Chen et al. [2026a]. Online-tuned designs often compress aggressively or maintain only shallow recent memory Liu et al. [2026], Wang et al. [2025], whereas long-range-tuned designs often rely on offline preprocessing or memory structures that are costly to update continuously Rege et al. [2026], Wang et al. [2024b],

![](images/1.jpg)  

Figure 1: VAM turns continuous video streams into searchable long-horizon memory. Unlike prior offline methods that operate on finite clips and suffer from memory explosion, VAM supports online indexing and agentic retrieval over effectively unbounded video through adaptive temporal-visual compression, hierarchical memory, and parallel temporal-spatial representations.

Wen et al. [2026]. These difficulties motivate a unified view of the problem as the orchestration of indexing, storage, and retrieval rather than longer context alone.

Strong pretrained multimodal models offer broad semantic priors but do not by themselves solve evidence retention, temporal disambiguation, provenance tracking, or long-horizon retrieval Alayrac et al. [2022], Li et al. [2023], Bai et al. [2025], Qwen Team, Alibaba [2026]. We therefore formulate long video understanding around three coupled requirements. Online Indexing retains visual evidence across temporal and spatial dimensions under streaming constraints Xie et al. [2026], Zeng et al. [2025]. Hierarchical Memory keeps timeline context aligned with recoverable raw observations rather than only compressed summaries Song et al. [2024], Rege et al. [2026]. Agentic Retrieval performs task-relevant search and visual inspection over that memory Yuan et al. [2025], Pan et al. [2025], Fan et al. [2024], Wang et al. [2024b]. This framing also distinguishes retrieval-first agentic systems from recursive approaches such as ReMA, where iterative reasoning plays a larger role than explicit evidence retrieval Chen et al. [2026a].

To address these constraints, we propose Visual Agentic Memory (VAM), a training-free framework that transforms raw video streams into searchable long-horizon memory while preserving the original frames as first-class evidence. In our MM-Lifelong evaluation, this design scales to month-long streams (51 days). VAM updates memory incrementally as frames arrive and avoids expensive global preprocessing such as optical flow Xie et al. [2026], Wen et al. [2026]. It organises retained moments into events through a parallel temporal-spatial representation. Each event maintains a temporal representation for timeline reasoning and a spatial representation containing retained raw frames and embeddings for later inspection. The same MLLM family writes event summaries from the temporally bounded evidence, capturing the salient activity, entities, and temporal cues within each event. At query time, that model family also serves as the retrieval agent. It performs multi-turn search and visual inspection until it can answer with grounded evidence and cited intervals Pan et al. [2025], Ye et al. [2025]. Our contributions are as follows. (1) We formulate online long-video understanding as an evidence-recoverable visual memory problem, shifting the focus from longer context windows to searchable and inspectable memory. (2) We propose VAM, a training-free retrieval-first framework that incrementally builds memory from streaming video and decouples continuous indexing from query-time reasoning. (3) We introduce a hierarchical parallel temporal-spatial representation that aligns event-level summaries with retained raw frames, supporting both efficient timeline search and direct visual verification. (4) We demonstrate that VAM improves online and long-horizon video understanding, achieving the highest RT+BT average on OVO-Bench and competitive accuracy on MM-Lifelong train@month, a month-scale benchmark (105.6 hours, 51 days), while storing only a small fraction of the raw stream.

## 2 Related Work

Online long video understanding must update memory continuously under streaming input and keep it retrievable over long horizons. As duration extends from minutes to months, evidence becomes sparse, repeated events become harder to disambiguate, and retrieval errors propagate more severely Wu et al. [2024], Zhou et al. [2025], Song et al. [2025].

![](images/2.jpg)  

Figure 2: Three macro-paradigms in online long video understanding: direct generative inference, compressed memory modelling, and agentic reasoning. VAM occupies a retrieval-first design point combining online indexing with explicit agentic retrieval over unbounded streams.

## 2.1 Methods

Building on increasingly capable video-native MLLMs Maaz et al. [2024], Wang et al. [2024c], Google Developers [2025], Google [2025], Bai et al. [2025], Qwen Team, Alibaba [2026], current systems fall into three macro-paradigms (Figure 2). Direct generative inference. Systems decode answers from in-context visual tokens Lin et al. [2024], Maaz et al. [2024], Chen et al. [2024b]. They are typically paired with fixed-rate sampling or bounded-context prompting, which saturates context as duration grows and remains vulnerable to attention dilution Zou et al. [2024]. Streaming refinements such as ViSpeak Fu et al. [2025b] and StreamAgent Yang et al. [2025a] strengthen real-time interaction or task anticipation, but stop short of a persistent evidence-preserving architecture. Compressed memory modelling. These methods retain compact memory rather than all recoverable evidence. Representative examples include MovieChat(+) with sparse retention and summarisation Song et al. [2024, 2025], StreamForest with a progressively compressed hierarchy Zeng et al. [2025], Infinity-Video with continuous-time consolidation Santos et al. [2025], FluxMem with Otsu-derived adaptive thresholds for spatial–temporal redundancy removal Xie et al. [2026], and StreamMind with online memory compression Ding et al. [2025], Liu et al. [2026]. They trade evidence fidelity for bounded storage. Once fine-grained details are discarded, later reasoning cannot revisit the original observations, weakening citation fidelity and retrospective inspection.

Agentic reasoning. These systems interleave planning, search, inspection, and recursive refinement through iterative tool use Rege et al. [2026], Wang et al. [2024b], Yuan et al. [2025], Wen et al. [2026], Chen et al. [2026a], Arnab et al. [2025], Zhang et al. [2025b], Yeo et al. [2026], Chen et al. [2026b], Wang et al. [2024d]. They differ markedly in their primary substrate. Examples include graph-structured semantic memory (EGAgent Rege et al. [2026]), multi-agent collaboration (LVAgent Chen et al. [2025]), trained “thinking with video” policies (VideoExplorer Yuan et al. [2025]), hierarchical event-centric memory (EventMemAgent Wen et al. [2026]), adaptive reasoning over dynamically constructed hierarchical memory (VideoARM Zhang et al. [2025b]), multimodal memory combining episodic, semantic, and visual representations (WorldMM Yeo et al. [2026]), long-term multimodal memory for agentic systems (TeleMem Chen et al. [2026b]), LLM-based reasoning over compressed textual descriptions (LifelongMemory Wang et al. [2024d]), and recursive belief updating (ReMA, Temporal Chain of Thought Chen et al. [2026a], Arnab et al. [2025]). Tool use does not imply evidence preservation. Most agents do not organise raw RGB observations as a first-class queryable substrate, exposing them to global localisation collapse as the searchable pool grows Chen et al. [2026a]. Recursive variants are also sensitive to early hypothesis errors that are inherited rather than corrected through direct lookup. A retrieval-first design point, as adopted in this work, explicitly retains raw frames alongside event summaries, enabling direct visual verification rather than relying solely on compressed or textual representations.

## 2.2 Benchmarks

Long video benchmarks fall into online benchmarks (timestamp-conditioned, sequential input) and long-horizon benchmarks (retrieval and reasoning over extended context). Beyond short-clip predecessors like MovieQA and TVQA Tapaswi et al. [2016], Lei et al. [2018], recent coverage spans StreamingBench, LongVideoBench, MLVU, EgoLifeQA, Video-MME, OVO-Bench, and MM-Lifelong Lin et al. [2026], Wu et al. [2024], Zhou et al. [2025], Yang et al. [2025b], Fu et al. [2025a], Niu et al. [2025], Chen et al. [2026a]. We use OVO-Bench Niu et al. [2025] for strict online evaluation and MM-Lifelong train@month Chen et al. [2026a] for the long-horizon setting. The latter spans 105.6 hours over 51 days with a human-model gap exceeding 70 percentage points, explicitly exposing the working-memory bottleneck of end-to-end MLLMs and global localisation collapse in agentic baselines.

## 3 Methodology

The VAM framework transforms a continuous video stream into a searchable memory trace for retrieval, inspection, and citation. The objective is to retain recoverable visual evidence while keeping long-horizon search tractable. To do this, continuous memory construction is decoupled from query-time reasoning, so indexing proceeds as the stream evolves.

## 3.1 System Architecture

The framework consists of three coupled components: online indexing (Section 3.2), a hierarchical memory substrate (Section 3.3), and query-time agentic retrieval (Section 3.4). These components are joined by asynchronous orchestration (Section 3.5). Online indexing filters incoming frames and retains visually significant transitions as moments, which are frame-level units storing raw observations and embeddings. Contiguous moments are grouped into events carrying event summaries and temporal metadata. Event summaries support coarse retrieval, while spatial evidence remains available for direct inspection. At query time, an MLLM acts as the retrieval agent. It iteratively consults both pathways and synthesises answers anchored to recoverable visual intervals. The same model family writes event summaries during indexing, so summarisation and inspection are two roles of a shared MLLM interface.

![](images/3.jpg)  

Figure 3: System architecture. Three coupled layers (Online Indexing, Hierarchical Memory, and Agentic Retrieval) feed a parallel temporal/spatial memory. At query time the agent retrieves from both representations and inspects raw frames before answering. The dashed link shows feedback driving additional retrieval.

## 3.2 Online Indexing

Online indexing transforms the dense raw stream into a sparser yet evidence-preserving memory trace through three consecutive functions. The first filters observations that are unlikely to support later reasoning. The second encodes retained frames for retrieval. The third commits memory boundaries that preserve transitions while compacting quasi-static intervals. Given $F = \{F_{1}, \ldots, F_{N}\}$ with relative and absolute timestamps $t_{i}, T_{i}$ , the resulting frame-level entries are moments, each storing a retained frame with embedding and timestamps. Contiguous moments later define events.

## 3.2.1 Stage 1: Frame Filtering

The filtering stage removes observations that are visually unreliable or insufficiently novel before any high-cost neural processing. Blur Detection (Laplacian Variance). Sharpness is the variance of the Laplacian operator:

$$
\operatorname{Sharpness} (I _ {t}) = \operatorname{Var} (\nabla^ {2} I _ {t, \text { gray }})\tag{1}
$$

A blurry image yields lower variance. If $\text{Sharpness}(I_{t}) < \tau_{blur}$ , the frame is discarded. Redundancy Filtering. Many streams remain dominated by visually near-identical frames even when image quality is acceptable. The system performs pre-embedding redundancy suppression based on visual similarity, placed before dense embedding so repeated content is discarded early. Only frames passing both gates proceed (Figure 4, defaults in Appendix B).

![](images/4.jpg)  

Figure 4: Frame filtering. Top: raw stream. Middle: frames rejected for blur ( $<\tau_{blur}$ ) or redundancy. Bottom: retained keyframes proceeding to embedding.

## 3.2.2 Stage 2: Embedding Extraction

For each retained frame, the system extracts a dense embedding $e_{t} \in R^{d}$ using a pre-trained multimodal embedding model Radford et al. [2021], Bain et al. [2021]. The specific instantiation is an experimental choice. This embedding model serves as the retrieval-facing representation layer. It supports boundary-sensitive change detection, frame-level retrieval, and query–evidence alignment. The MLLM is reserved for event summarisation, visual inspection, and answer synthesis.

## 3.2.3 Stage 3: Memory Update and Boundary-Preserving Moment Commit

The system decides whether a new frame provides genuinely new information by comparing each incoming embedding to the current reference:

$$
d _ {c} (\mathbf {e} _ {t}, \mathbf {e} _ {r e f}) = 1 - \frac {\mathbf {e} _ {t} \cdot \mathbf {e} _ {r e f}}{\| \mathbf {e} _ {t} \| \| \mathbf {e} _ {r e f} \|}\tag{2}
$$

A fixed threshold is brittle because embedding variation depends on scene dynamics, camera motion, and environmental stability. VAM therefore maintains a sliding distance history $H_{d}$ and derives an adaptive deduplication gate from recent statistics. With sufficient samples, Otsu partitioning Otsu [1979] is applied over $H_{d}$ . Otherwise, a configured similarity-derived default is used. This is methodologically close to FluxMem Xie et al. [2026], which applies Otsu thresholds to token reduction in temporal adjacency and spatial domain consolidation rather than to evidence-preserving indexing:

$$
\tau_ {d e d u p} \approx \text { AdaptiveThreshold } (\mathcal {H} _ {d}).\tag{3}
$$

Frames with $d_{c} \leq \tau_{dedup}$ are buffered as redundant context. When $d_{c} > \tau_{dedup}$ , the buffered endpoint is committed as a moment and the new frame becomes the reference Rege et al. [2026], Yuan et al. [2025]. Figure 5 illustrates this update rule. The same Otsu-based change analysis defines event boundaries: distances between consecutive moments are scanned for local peaks above a relaxed threshold, with a duration cap preventing unbounded events.

![](images/5.jpg)  

Figure 5: Adaptive deduplication. When $d_{c}$ exceeds the adaptive $\tau_{dedup}$ , buffered moments are committed and the reference is reset. The same distance spikes drive event formation.

At runtime each frame undergoes (1) encoding to $e_{t}$ , (2) computing $d_{c}$ against the reference, (3) comparing with $\tau_{dedup}$ , and (4) buffering or committing. The process is strictly online, with no future-frame access Rege et al. [2026], Yuan et al. [2025].

## 3.3 Hierarchical Memory

Embeddings alone are insufficient for episodic retrieval over long timelines. Precise frame matching and abstract event recall fail under different conditions Song et al. [2024], Rege et al. [2026], Yuan et al. [2025], Wen et al. [2026]. Hierarchical memory organises moments into events so spatial and temporal representations stay synchronised through shared anchors. Age-aware storage. Retained items occupy recent, mid, and long tiers by age $\Delta t$ . Compression strength and minimum spacing increase with age: recent windows retain dense full-frame payloads, older segments are consolidated into compact event-level cues that remain retrievable Rege et al. [2026], Yuan et al. [2025]. Event formation. Boundaries come from the same Otsu-derived statistics applied to the moment-distance sequence, with a maximum event duration. Letting $m_{j}$ denote the j-th moment, consecutive moments between two boundaries form an event:

$$
E _ {i} = \{m _ {s _ {i}}, \dots , m _ {e _ {i}} \}\tag{4}
$$

The MLLM generates an event summary from the same temporally bounded evidence (a clip cropped over the event interval when available, otherwise representative retained frames with metadata):

$$
C _ {i} = \operatorname{MLLM} (E _ {i})\tag{5}
$$

Each event maintains (i) retained moments, (ii) embeddings $e_{t}$ , (iii) summary $C_{i}$ , and (iv) metadata $(t,T)$ . The spatial representation comprises moments and embeddings. The temporal representation consists of event summaries and time-aware retrieval cues. The two pathways share metadata, so retrieval can move from event-level temporal hypotheses to frame-level spatial evidence without alignment loss. Broader summary documents are materialised at query time by aggregating event summaries rather than replacing them.

## 3.4 Agentic Retrieval

Agentic retrieval is a bounded multi-turn loop. At each turn k, the MLLM receives the query Q and history $C_{k-1}$ , and selects an action:

$$
a _ {k} \in \{\text { search,   inspect,   summarize,   answer } \}.
$$

The loop follows the observe–hypothesise–inspect paradigm Rege et al. [2026], Yuan et al. [2025]. This paradigm constrains inference to interpretable primitives, which preserves auditability and stabilises long-horizon search. Intent parsing. Each turn converts the query into an operational specification. For complex requests, the MLLM decomposes user intent into executable sub-queries with explicit temporal constraints, target entities, operator selection, and source prioritisation.

Hybrid temporal-spatial retrieval. search consults two pathways within a hybrid retrieval step. Let $q_{k}$ denote the turn-k retrieval embedding and $D_{TEMP} = \{d_{i}\}$ the set of event summaries (or materialised summary documents) with embeddings $v_{d_{i}}$ . Temporal retrieval scores summaries via cosine similarity, $S_{TEMP}(d_{i}) = \cos(\mathbf{q}_{k}, \mathbf{v}_{d_{i}})$ , prioritising situational context. Summary documents aggregate overlapping evidence into a single retrieval-oriented description because retrieval over local event summaries alone does not guarantee cross-event consolidation. Spatial retrieval compares the query against frame embeddings, $S_{VIS}(F_{t}) = \cos(\mathbf{q}_{k}, \mathbf{e}_{t})$ , pinpointing object-level details. The agent can also use visual\_ref for appearance-based retrieval. In addition, inspect\_k enables look-ahead by automatically passing top candidates to inspection. Grounded inspection. Retrieved candidates remain provisional. The MLLM invokes inspect (optionally as joint\_inspection when comparing temporally related candidates) to evaluate evidence directly:

$$
O _ {k} = \operatorname{Inspector} (\mathcal {X} _ {k} ^ {v i s}, \mathcal {X} _ {k} ^ {t e m p}, Q)\tag{6}
$$

where $X_{k}^{vis}, X_{k}^{temp}$ are the candidates selected at turn k. Inspection resolves ambiguities, adjudicates conflicts between retrieval signals, and is the primary safeguard against unsupported answers. summarize synthesises localised event summaries and frames into a reusable summary document persisted in memory. Answer synthesis and termination. Termination is an explicit planner action. answer is emitted once the context contains sufficient evidence, the turn budget grows small, or successive turns cease to improve results. The answer must be associated with a best\_ref, typically a (turn\_idx, result\_idx) pointer to the most probative candidate, resolved against the stored turn context so the response remains coupled to a concrete evidence instance. When best\_ref is absent or invalid, the controller falls back to the highest-scoring retrieved candidate. If progress stagnates or the maximum turn budget K is reached, termination is forced. The output preserves the answer text, evidence sufficiency, principal supporting candidate, the full multi-turn trace, and total search duration.

## 3.5 Asynchronous Orchestration

Online indexing and agentic retrieval are decoupled but coordinated processes over the shared memory. Indexing runs in the background, filtering frames and writing moments and events. Agentic retrieval is instantiated on demand and interacts with memory only through bounded retrieval operators Lin et al. [2026]. Explicit resource bounds (turn budgets, candidate set sizes, and inspection batch limits) keep retrieval cost predictable while cited evidence stays grounded in indexed memory entries. A practical consequence is that long-horizon retrieval often requires passing multiple candidate intervals or frame sets to the MLLM for direct inspection. This makes evaluation substantially more expensive than retrieval-only or one-pass decoding settings. As in many recent long-video studies, the empirical scope is further constrained by inference budget and serving access for repeated multi-image MLLM calls. The study therefore adopts a targeted rather than exhaustive evaluation design, focusing on representative benchmark subsets that are most informative for online responsiveness, retrospective evidence recovery, and grounded answer generation.

## 4 Evaluation

VAM is evaluated along two directions: online performance under strict streaming constraints (OVO-Bench) and long-horizon performance over extended temporal spans (the month-scale portion of MM-Lifelong). Across all results, VAM uses Gemini Embedding 2 for memory indexing and retrieval, Gemini 3 Flash as the query-time MLLM, and an initial 0.5 fps sampling rate. Retained memory is then formed adaptively rather than stored at a constant fps.

## 4.1 OVO-Bench Results

OVO-Bench Niu et al. [2025] contains 644 videos and 3100 queries, with sources ranging from minutes to roughly half an hour. It tests timestamp-conditioned operation in which each response is grounded only in observations available up to the query time. It decomposes online performance into Real-Time Visual Perception (RT), Backward Tracing (BT), and Forward Active Responding (Fwd). RT and BT are the most informative components for VAM, since they test whether online indexing preserves a usable memory substrate and whether agentic retrieval can localise earlier evidence within it.

<table><tr><td rowspan="2">Model</td><td colspan="7">Real-Time Visual Perception</td><td colspan="4">Backward Tracing</td><td colspan="4">Forward Active Responding</td><td rowspan="2">RT+BT Avg.</td><td rowspan="2">Overall</td></tr><tr><td>OCR</td><td>ACR</td><td>ATR</td><td>STU</td><td>FPD</td><td>OJR</td><td>Avg.</td><td>EPM</td><td>ASI</td><td>HLD</td><td>Avg.</td><td>REC</td><td>SSR</td><td>CRR</td><td>Avg.</td></tr><tr><td>Human Agents</td><td>93.96</td><td>92.57</td><td>94.83</td><td>92.70</td><td>91.09</td><td>94.02</td><td>93.20</td><td>92.59</td><td>93.02</td><td>91.37</td><td>92.33</td><td>95.48</td><td>89.67</td><td>93.56</td><td>92.90</td><td>92.77</td><td>92.81</td></tr><tr><td colspan="18">Proprietary MLLMs</td></tr><tr><td>Gemini 3 Flash Google [2025]</td><td>86.58</td><td>68.81</td><td>79.31</td><td>58.99</td><td>70.30</td><td>70.65</td><td>72.44</td><td>58.92</td><td>76.35</td><td>52.15</td><td>62.47</td><td>35.53</td><td>74.24</td><td>61.67</td><td>57.15</td><td>67.46</td><td>64.02</td></tr><tr><td>GPT-4o OpenAI [2024]</td><td>69.80</td><td>64.22</td><td>71.55</td><td>51.12</td><td>70.30</td><td>59.78</td><td>64.46</td><td>57.91</td><td>75.68</td><td>48.66</td><td>60.75</td><td>27.58</td><td>73.21</td><td>59.40</td><td>53.40</td><td>62.61</td><td>59.54</td></tr><tr><td colspan="18">Open-Source Offline MLLMs</td></tr><tr><td>Qwen2-VL-72B Wang et al. [2024a]</td><td>65.77</td><td>60.55</td><td>69.83</td><td>51.69</td><td>69.31</td><td>54.35</td><td>61.92</td><td>52.53</td><td>60.81</td><td>57.53</td><td>56.96</td><td>38.83</td><td>64.07</td><td>45.00</td><td>49.30</td><td>59.44</td><td>56.06</td></tr><tr><td>LLaVA-Video-7B Zhang et al. [2025c]</td><td>69.13</td><td>58.72</td><td>68.83</td><td>49.44</td><td>74.26</td><td>59.78</td><td>63.36</td><td>56.23</td><td>57.43</td><td>7.53</td><td>40.40</td><td>34.10</td><td>69.95</td><td>60.42</td><td>54.82</td><td>51.88</td><td>52.86</td></tr><tr><td>LLaVA-OneVision-7B Li et al. [2025]</td><td>66.44</td><td>57.80</td><td>73.28</td><td>53.37</td><td>71.29</td><td>61.96</td><td>64.02</td><td>54.21</td><td>55.41</td><td>21.51</td><td>43.71</td><td>25.64</td><td>67.09</td><td>58.75</td><td>50.49</td><td>53.86</td><td>52.74</td></tr><tr><td>Qwen2-VL-7B Wang et al. [2024a]</td><td>60.40</td><td>50.46</td><td>56.03</td><td>47.19</td><td>66.34</td><td>55.43</td><td>55.97</td><td>47.81</td><td>35.48</td><td>56.08</td><td>46.46</td><td>31.66</td><td>65.82</td><td>48.75</td><td>48.74</td><td>51.22</td><td>50.39</td></tr><tr><td>InternVL-V2-8B Chen et al. [2024c]</td><td>67.11</td><td>60.55</td><td>63.79</td><td>46.07</td><td>68.32</td><td>56.52</td><td>60.39</td><td>48.15</td><td>57.43</td><td>24.73</td><td>43.44</td><td>26.50</td><td>59.14</td><td>54.14</td><td>46.59</td><td>51.92</td><td>50.14</td></tr><tr><td>LongVU-7B Shen et al. [2025]</td><td>53.69</td><td>53.21</td><td>62.93</td><td>47.75</td><td>68.32</td><td>59.78</td><td>57.61</td><td>40.74</td><td>59.46</td><td>4.84</td><td>35.01</td><td>12.18</td><td>69.48</td><td>60.83</td><td>47.50</td><td>46.31</td><td>46.71</td></tr><tr><td>Qwen3-VL-8B Bai et al. [2025]</td><td>75.17</td><td>58.72</td><td>72.41</td><td>57.30</td><td>70.30</td><td>59.24</td><td>65.52</td><td>56.57</td><td>69.59</td><td>12.37</td><td>46.18</td><td>47.13</td><td>67.57</td><td>52.50</td><td>55.73</td><td>55.85</td><td>55.81</td></tr><tr><td colspan="18">Open-Source Online MLLMs/Agents</td></tr><tr><td>Flash-VStream-7B Zhang et al. [2025a]</td><td>24.16</td><td>29.36</td><td>28.45</td><td>33.71</td><td>25.74</td><td>28.80</td><td>28.37</td><td>39.06</td><td>37.16</td><td>5.91</td><td>27.38</td><td>8.02</td><td>67.25</td><td>60.00</td><td>45.09</td><td>27.88</td><td>33.61</td></tr><tr><td>VideoLLM-online-8B Chen et al. [2024a]</td><td>8.05</td><td>23.85</td><td>12.07</td><td>14.04</td><td>45.54</td><td>21.20</td><td>20.79</td><td>22.22</td><td>18.80</td><td>12.18</td><td>17.73</td><td></td><td></td><td></td><td></td><td>19.26</td><td></td></tr><tr><td>Dispider Qian et al. [2025]</td><td>57.72</td><td>49.54</td><td>62.07</td><td>44.94</td><td>61.39</td><td>51.63</td><td>54.55</td><td>48.48</td><td>55.41</td><td>4.30</td><td>36.06</td><td>18.05</td><td>37.36</td><td>48.75</td><td>34.72</td><td>45.31</td><td>41.78</td></tr><tr><td>Streamo-7B (2fps*) Xia et al. [2026]</td><td>77.18</td><td>66.06</td><td>76.72</td><td>45.51</td><td>66.34</td><td>72.83</td><td>67.44</td><td>55.56</td><td>58.11</td><td>33.87</td><td>49.18</td><td>30.84</td><td>57.55</td><td>82.50</td><td>56.96</td><td>58.31</td><td>57.86</td></tr><tr><td>ViSpeak-7B Fu et al. [2025b]</td><td>75.17</td><td>58.72</td><td>71.55</td><td>51.12</td><td>74.26</td><td>66.85</td><td>66.28</td><td>59.93</td><td>48.65</td><td>63.98</td><td>57.52</td><td>33.81</td><td>68.52</td><td>60.42</td><td>54.25</td><td>61.90</td><td>59.35</td></tr><tr><td>FluxMem Xie et al. [2026]</td><td>81.20</td><td>59.60</td><td>70.70</td><td>53.40</td><td>75.20</td><td>63.00</td><td>67.18</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ThinkStream-3B Liu et al. [2026]</td><td>85.23</td><td>64.22</td><td>69.82</td><td>49.43</td><td>69.31</td><td>64.13</td><td>67.02</td><td>53.87</td><td>59.46</td><td>43.55</td><td>52.29</td><td></td><td></td><td></td><td></td><td>59.66</td><td></td></tr><tr><td>StreamForest-7B Zeng et al. [2025]</td><td>68.46</td><td>53.21</td><td>71.55</td><td>47.75</td><td>65.35</td><td>60.87</td><td>61.20</td><td>58.92</td><td>64.86</td><td>32.26</td><td>52.01</td><td>32.81</td><td>70.59</td><td>57.08</td><td>53.49</td><td>56.61</td><td>55.57</td></tr><tr><td>StreamAgent Yang et al. [2025a]</td><td>71.20</td><td>53.20</td><td>63.60</td><td>53.90</td><td>67.30</td><td>58.70</td><td>61.32</td><td>54.80</td><td>58.10</td><td>25.80</td><td>46.23</td><td>35.90</td><td>48.40</td><td>52.00</td><td>45.43</td><td>53.78</td><td>50.99</td></tr><tr><td>EventMemAgent Wen et al. [2026]</td><td>75.84</td><td>69.72</td><td>73.28</td><td>55.62</td><td>67.33</td><td>67.93</td><td>68.29</td><td>59.60</td><td>70.95</td><td>43.55</td><td>58.03</td><td>33.67</td><td>72.02</td><td>62.08</td><td>55.92</td><td>63.16</td><td>60.75</td></tr><tr><td colspan="18">Ours</td></tr><tr><td>VAM (Ours)</td><td>85.23</td><td>76.15</td><td>81.90</td><td>82.19</td><td>74.26</td><td>73.91</td><td>78.94</td><td>62.29</td><td>66.22</td><td>45.16</td><td>57.89</td><td>22.78</td><td>58.82</td><td>65.42</td><td>49.01</td><td>68.41</td><td>61.95</td></tr></table>

Table 1: OVO-Bench Niu et al. [2025] results across all three modes. The Gemini 3 Flash baseline is reproduced under the OVO-Bench protocol. “-” marks scores not reported by the source. Best/second-best (excluding human) are bold/underlined.

As shown in Table 1, VAM achieves the highest RT+BT average (68.41) on OVO-Bench across all reported baselines, leading the Real-Time average (78.94) and remaining competitive on Backward Tracing (57.89). It is particularly strong on Spatial Understanding (82.19) and Episodic Memory (62.29). The end-to-end Gemini 3 Flash baseline reaches 67.46 using the same underlying MLLM but without the memory architecture. The gap (+0.95) therefore reflects the contribution of online indexing, hierarchical memory, and agentic retrieval rather than model capacity. The gain is consistent across RT subcategories (ACR +7.34, ATR +2.59, STU +23.20, OJR +3.26), suggesting a systematic architectural benefit rather than a single-task artefact. Forward Active Responding interprets differently from the other modes. It tests calibration under partial evidence, namely whether the system can withhold commitment until decisive future evidence appears. VAM performs less strongly here because its controller is explicitly evidence-seeking and citation-oriented. Once retrieval surfaces observations that appear sufficient, the agent tends to commit even when the stream has not yet revealed the decisive later cue. The same evidence-first design that aids retrospective grounding can therefore become over-eager in forward tasks, consistent with the gap between VAM's main-table lead and its lower Forward Active average.

## 4.2 MM-Lifelong Results

The month-scale Live Stream portion of MM-Lifelong Chen et al. [2026a] is among the most demanding long-video benchmarks available. It spans 105.6 hours of continuous footage over 51 days. Relevant evidence is often separated by very large temporal gaps and surrounded by substantial distractor content, and the human–model accuracy gap exceeds 70 percentage points (82.5% vs. ≤17.62%). We report train@month (266 questions). Following the benchmark protocol, end-to-end MLLMs are evaluated by uniform sparse sampling up to their maximum context capacity rather than dense ingestion of the full lifelong stream. Agentic baselines run under official defaults, with the model-alignment adjustment to ReMA reported by the benchmark authors for fairness. Ref@300 denotes quantised temporal grounding at a 300-second resolution. The timeline is discretised into 5-minute bins, and the predicted clue interval is scored against the annotated interval at that granularity.

VAM attains 17.11% answer accuracy (Table 3), the second-highest reported result. It is 0.51 percentage points below ReMA with GPT-5 (17.62%) and substantially above all listed end-to-end MLLM baselines. Its Ref@300 (3.65) is more modest. Because VAM retrieves evidence at event-summary granularity, a single retrieved event may span a long interval whose boundaries extend well beyond the annotated 300-second clue window. Ref@300 measures interval-level IoU, so a correct but coarsely bounded retrieval scores low even when the answer-relevant frame is inside the retrieved set. ReMA's recursive refinement narrows intervals more aggressively, yielding higher IoU without necessarily recovering more useful visual evidence. The substantial human-model gap (82.5% vs. 17.11%) underscores that month-scale video understanding remains largely unsolved. VAM's result is nonetheless the second-highest reported, demonstrating that evidence-preserving memory narrows this gap more effectively than longer context windows alone.

<table><tr><td>Setting</td><td># Stored Frames</td><td>Share of Raw Video</td><td>Multiple of VAM</td></tr><tr><td>Raw video frames</td><td>11,406,923</td><td>100.00%</td><td>1658.9× more</td></tr><tr><td>Uniform 1 fps sampling</td><td>380,304</td><td>3.33%</td><td>55.3× more</td></tr><tr><td>Uniform 0.5 fps sampling</td><td>190,152</td><td>1.67%</td><td>27.7× more</td></tr><tr><td>VAM output</td><td>6,876</td><td>0.06%</td><td>1.0×</td></tr></table>

Table 2: Frames kept under different settings on the MM-Lifelong month-scale run. VAM's adaptive output (6,876) is 27.7–55.3× smaller than uniform fixed-rate baselines and 1658.9× smaller than the raw stream.

<table><tr><td>Method</td><td>Acc.</td><td>Ref@300</td><td>Method</td><td>Acc.</td><td>Ref@300</td></tr><tr><td colspan="3">End-to-End MLLMs</td><td colspan="3">Agentic Methods</td></tr><tr><td>GPT-5</td><td>10.15</td><td>1.39</td><td>LongVT-7B</td><td>5.83</td><td>1.71</td></tr><tr><td>Qwen3-VL-235B-A22B</td><td>9.09</td><td>0.39</td><td>ReMA with GPT-5</td><td>17.62</td><td>9.91</td></tr><tr><td>Qwen3-VL-30B-A3B</td><td>8.33</td><td>0.48</td><td>ReMA with Qwen3VL-A22B</td><td>14.23</td><td>6.01</td></tr><tr><td>Video-XL-2-8B</td><td>6.02</td><td>0.00</td><td>Human</td><td>82.5</td><td>31.2</td></tr><tr><td>Eagle-2.5-8B</td><td>3.76</td><td>1.59</td><td colspan="3">Ours</td></tr><tr><td>Nemotron-v2-12B</td><td>7.52</td><td>0.19</td><td>VAM (Ours)</td><td>17.11</td><td>3.65</td></tr></table>

Table 3: MM-Lifelong train@month Chen et al. [2026a] across End-to-End MLLMs (left) and Agentic Methods plus VAM (right). Acc. is answer accuracy. Ref@300 is quantised temporal grounding at 300-second resolution. Best/second-best (excluding human) are bold/underlined.

The month-scale setting also quantifies how aggressively VAM reduces the visual stream (Table 2). VAM keeps only 6,876 images, 0.06% of the raw 11,406,923-frame corpus, where uniform 1 fps would leave 380,304 and 0.5 fps 190,152. The reduction does not come from a lower nominal sampling rate alone but from boundary-sensitive filtering, which removes redundant visual content while preserving a searchable substrate for evidence recovery.

## 5 Conclusion

We presented Visual Agentic Memory (VAM), a training-free framework that couples boundary-aware online indexing, hierarchical memory with parallel temporal-spatial representation, and bounded agentic retrieval, scaling to month-long video while preserving raw frames as first-class evidence. VAM achieves the highest RT+BT average on OVO-Bench (68.41, improving over end-to-end use of the same underlying MLLM at 67.46) and reaches 17.11% on the demanding month-scale MM-Lifelong train@month (105.6 hours, 51 days), second only to ReMA with GPT-5, while storing 6,876 frames, or 0.06% of the raw stream, in that month-scale run (Table 2). Limitations are discussed in Appendix A, and future work includes audio-visual extension, lighter retrieval controllers, and longer-deployment evaluation. Broader impacts. Long, unbroken streams capture sensitive personal information, non-consenting bystanders, private spaces, and behavioural patterns that may reveal health, routines, or relationships. First, consent remains difficult because wearable or ambient sensing typically captures bystanders who have not agreed, and a long-range searchable memory amplifies the impact of incidental capture. Second, retention and access control matter because unrestricted storage of raw visual evidence increases the risk of secondary misuse, unauthorised access, or retrospective profiling. Third, representational error remains a concern because indexed memory may appear authoritative even when summaries, boundaries, or retrieved candidates remain incomplete or misleading, with potential harms in workplace monitoring, personal assistance, or forensic review. Future deployments should treat privacy-preserving indexing, explicit retention controls, user-configurable deletion, and consent-aware access as core architectural elements rather than optional safeguards.

## References

Niket Agarwal et al. Cosmos world foundation model platform for physical ai, 2025. URL https://arxiv.org/abs/2501.03575. Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, and Karen Simonyan. Flamingo: a visual language model for few-shot learning. In Advances in Neural Information Processing Systems (NeurIPS), 2022. Anurag Arnab, Ahmet Iscen, Mathilde Caron, Alireza Fathi, and Cordelia Schmid. Temporal chain of thought: Long-video understanding by thinking in frames, 2025. URL https://arxiv.org/abs/2507.02001.

Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report, 2025. URL https://arxiv.org/abs/2511.21631. Technical report. Max Bain, Arsha Nagrani, Gül Varol, and Andrew Zisserman. Frozen in time: A joint video and image encoder for end-to-end retrieval. In IEEE International Conference on Computer Vision, 2021. Boyu Chen, Zhengrong Yue, Siran Chen, Zikang Wang, Yang Liu, Peng Li, and Yali Wang. Lvagent: Long video understanding by multi-round dynamical collaboration of mllm agents. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025. Guo Chen, Lidong Lu, Yicheng Liu, Liangrui Dong, Lidong Zou, Jixin Lv, Zhenquan Li, Xinyi Mao, Baoqi Pei, Shihao Wang, Zhiqi Li, Karan Sapra, Fuxiao Liu, Yin-Dong Zheng, Yifei Huang, Limin Wang, Zhiding Yu, Andrew Tao, Guilin Liu, and Tong Lu. Towards multimodal lifelong understanding: A dataset and agentic baseline, 2026a. URL https://arxiv.org/abs/2603.05484. Joya Chen, Zhaoyang Lv, Shiwei Wu, Kevin Qinghong Lin, Chenan Song, Difei Gao, Jia-Wei Liu, Ziteng Gao, Dongxing Mao, and Mike Zheng Shou. Videollm-online: Online video large language model for streaming video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18407–18418, June 2024a. Liang Chen, Haozhe Zhao, Tianyu Liu, Shuai Bai, Junyang Lin, Chang Zhou, and Baobao Chang. An image is worth 1/2 tokens after layer 2: Plug-and-play inference acceleration for large vision-language models. In European Conference on Computer Vision (ECCV), 2024b. Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. Internvl2: Better than the best—expanding performance boundaries of open-source multimodal models with the progressive scaling strategy. arXiv preprint arXiv:2404.16821, 2024c. URL https://arxiv.org/abs/2404.16821. Zhi Chen, Hao Guan, et al. Telemem: Building long-term and multimodal memory for agentic ai, 2026b. URL https://arxiv.org/abs/2601.06037. Xin Ding, Hao Wu, Yifan Yang, Shiqi Jiang, Qianxi Zhang, Donglin Bai, Zhibo Chen, and Ting Cao. Streammind: Unlocking full frame rate streaming video dialogue through event-gated cognition. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025. Yifan Du, Kun Zhou, Yuqi Huo, Yifan Li, Wayne Xin Zhao, Haoyu Lu, Zijia Zhao, Bingning Wang, Weipeng Chen, and Ji-Rong Wen. Towards event-oriented long video understanding, 2024. URL https://arxiv.org/abs/2406.14129. Yue Fan, Xiaojian Ma, Rujie Wu, Yuntao Du, Jiaqi Li, Zhi Gao, and Qing Li. Videoagent: A memory-augmented multimodal agent for video understanding. In European Conference on Computer Vision (ECCV), pages 75–92, 2024. Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In CVPR, 2025a. Shenghao Fu, Qize Yang, Yuan-Ming Li, Yi-Xing Peng, Kun-Yu Lin, Xihan Wei, Jian-Fang Hu, Xiaohua Xie, and Wei-Shi Zheng. Vispeak: Visual instruction feedback in streaming videos, 2025b. URL https://arxiv.org/abs/2503.12769. Google. Gemini 3: Introducing the latest gemini ai model from google. https://blog.google/products/gemini/gemini-3/, November 2025. Official Google blog post, Accessed: 2026-04-21. Google Developers. Advancing the frontier of video understanding with gemini 2.5. https://developers.googleblog.com/gemini-2-5-video-understanding/, May 2025. Google Developers Blog, Accessed: 2026-04-21.

Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, Miguel Martin, Tushar Nagarajan, Ilija Radosavovic, Santhosh Kumar Ramakrishnan, Fiona Ryan, Jayant Sharma, Michael Wray, Mengmeng Xu, Eric Zhongcong Xu, Chen Zhao, Siddhant Bansal, Dhruv Batra, Vincent Cartillier, Sean Crane, Tien Do, Morrie Doulaty, Akshay Erapalli, Christoph Feichtenhofer, Adriano Fragomeni, Qichen Fu, Abraham Gebreselasie, Cristina Gonzalez, James Hillis, Xuhua Huang, Yifei Huang, Wenqi Jia, Weslie Khoo, Jachym Kolar, Satwik Kottur, Anurag Kumar, Federico Landini, Chao Li, Yanghao Li, Zhenqiang Li, Karttikeya Mangalam, Raghava Modhugu, Jonathan Munro, Tullie Murrell, Takumi Nishiyasu, Will Price, Paola Ruiz Puentes, Merey Ramazanova, Leda Sari, Kiran Somasundaram, Audrey Southerland, Yusuke Sugano, Ruijie Tao, Minh Vo, Yuchen Wang, Xindi Wu, Takuma Yagi, Ziwei Zhao, Yunyi Zhu, Pablo Arbelaez, David Crandall, Dima Damen, Giovanni Maria Farinella, Christian Fuegen, Bernard Ghanem, Vamsi Krishna Ithapu, C. V. Jawahar, Hanbyul Joo, Kris Kitani, Haizhou Li, Richard Newcombe, Aude Oliva, Hyun Soo Park, James M. Rehg, Yoichi Sato, Jianbo Shi, Mike Zheng Shou, Antonio Torralba, Lorenzo Torresani, Mingfei Yan, and Jitendra Malik. Ego4d: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022. David Ha and Jürgen Schmidhuber. Recurrent world models facilitate policy evolution. In Advances in Neural Information Processing Systems 31, pages 2451–2463. Curran Associates, Inc., 2018. URL https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution. https://worldmodels.github.io. Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. Mastering diverse domains through world models, 2023. URL https://arxiv.org/abs/2301.04104. Jie Lei, Licheng Yu, Mohit Bansal, and Tamara Berg. TVQA: Localized, compositional video question answering. In Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun'ichi Tsujii, editors, Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 1369–1379, Brussels, Belgium, October-November 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1167. URL https://aclanthology.org/D18-1167/. Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. Llava-onevision: Easy visual task transfer. Transactions on Machine Learning Research, 2025. Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In Proceedings of the 40th International Conference on Machine Learning (ICML), 2023. Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, and Li Yuan. Video-LLaVA: Learning united visual representation by alignment before projection. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen, editors, Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 5971–5984, Miami, Florida, USA, November 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main.342. URL https://aclanthology.org/2024.emnlp-main.342/. Junming Lin, Zheng Fang, Chi Chen, Haoxuan Cheng, Zihao Wan, Fuwen Luo, Ziyue Wang, Peng Li, Yang Liu, and Maosong Sun. Streamingbench: Assessing the gap for mllms to achieve streaming video understanding. In Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 12147–12151, 2026. Zikang Liu, Longteng Guo, Handong Li, Ru Zhen, Xingjian He, Ruyi Ji, Xiaoming Ren, Yanhao Zhang, Haonan Lu, and Jing Liu. Thinking in streaming video, 2026. URL https://arxiv.org/abs/2603.12938. Ziyu Ma, Chenhui Gou, Hengcan Shi, Bin Sun, Shutao Li, Hamid Rezatofighi, and Jianfei Cai. Drvideo: Document retrieval based long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18936–18946, June 2025. Muhammad Maaz, Hanoona Rasheed, Salman Khan, and Fahad Shahbaz Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), pages 12585–12602, 2024. Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, Pan Zhang, Yuhang Zang, Yuhang Cao, Conghui He, and Jiaqi Wang. Ovo-bench: How far is your video-llms from real-world online video understanding? In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18902–18913, 2025. doi: 10.1109/CVPR52734.2025.01761. OpenAI. Hello gpt-4o. https://openai.com/index/hello-gpt-4o/, May 2024. Official OpenAI blog post, Accessed: 2026-04-22. Nobuyuki Otsu. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1):62–66, 1979. doi: 10.1109/TSMC.1979.4310076. Junwen Pan, Qizhe Zhang, Rui Zhang, Ming Lu, Xin Wan, Yuan Zhang, Chang Liu, and Qi She. Timesearch-r: Adaptive temporal search for long-form video understanding via self-verification reinforcement learning, 2025. URL https://arxiv.org/abs/2511.05489. Rui Qian, Shuangrui Ding, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Dahua Lin, and Jiaqi Wang. Dispider: Enabling video llms with active real-time interaction via disentangled perception, decision, and reaction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025. Qwen Team, Alibaba. Qwen3.5: Towards native multimodal agents. https://qwen.ai/blog?id=qwen3.5, February 2026. Official blog post, Accessed: 2026-03-21. Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In Proceedings of the 38th International Conference on Machine Learning (ICML), 2021. Aniket Rege, Arka Sadhu, Yuliang Li, Kejie Li, Ramya Korlakai Vinayak, Yuning Chai, Yong Jae Lee, and Hyo Jin Kim. Agentic very long video understanding, 2026. URL https://arxiv.org/abs/2601.18157. Saul Santos, Antonio Farinhas, Daniel C. McNamee, and Andre F. T. Martins. Infinity-video: A training-free approach to long video understanding via continuous-time memory consolidation, 2025. URL https://arxiv.org/abs/2501.19098. Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu, Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, Zhuang Liu, Hu Xu, Hyunwoo J. Kim, Bilge Soran, Raghuraman Krishnamoorthi, Mohamed Elhoseiny, and Vikas Chandra. Longvu: Spatiotemporal adaptive compression for long video-language understanding. In Proceedings of the 42nd International Conference on Machine Learning (ICML), volume 267 of Proceedings of Machine Learning Research, pages 54582–54599. PMLR, 2025. URL https://proceedings.mlr.press/v267/shen25j.html. Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu, Xun Guo, Tian Ye, Yan Lu, Jenq-Neng Hwang, et al. Moviechat: From dense token to sparse memory for long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024. Enxin Song, Wenhao Chai, Tian Ye, Jenq-Neng Hwang, Xi Li, and Gaoang Wang. Moviechat+: Question-aware sparse memory for long video question answering. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), pages 374–389, 2025. doi: 10.1109/TPAMI.2025.3604614. Makarand Tapaswi, Yukun Zhu, Rainer Stiefelhagen, Antonio Torralba, Raquel Urtasun, and Sanja Fidler. Movieqa: Understanding stories in movies through question-answering. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016. DataFlow Team, Bohan Zeng, Daili Hua, Kaixin Zhu, Yifan Dai, Bozhou Li, Yuran Wang, Chengzhuo Tong, Yifan Yang, Mingkun Chang, et al. Openworldlib: A unified codebase and definition of advanced world models, 2026. URL https://arxiv.org/abs/2604.04707. Haibo Wang, Bo Feng, Zhengfeng Lai, Mingze Xu, Shiyu Li, Weifeng Ge, Afshin Dehghan, Meng Cao, and Ping Huang. Streambridge: Turning your offline video large language model into a proactive streaming assistant. In Advances in Neural Information Processing Systems (NeurIPS), 2025. Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024a. URL https://arxiv.org/abs/2409.12191. Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form video understanding with large language model as agent. In European Conference on Computer Vision (ECCV), 2024b. Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Chenting Wang, Guo Chen, Baoqi Pei, Ziang Yan, Rongkun Zheng, Jilan Xu, Zun Wang, Yansong Shi, Tianxiang Jiang, Songze Li, Hongjie Zhang, Yifei Huang, Yu Qiao, Yali Wang, and Limin Wang. Internvideo2: Scaling foundation models for multimodal video understanding. In Computer Vision – ECCV 2024, pages 396–416, 2024c. doi: 10.1007/978-3-031-73013-9\_23. URL https://doi.org/10.1007/978-3-031-73013-9\_23. Ying Wang, Yanlai Yang, and Mengye Ren. Lifelongmemory: Leveraging llms for answering queries in long-form egocentric videos, 2024d. URL https://arxiv.org/abs/2312.05269. Siwei Wen, Zhangcheng Wang, Xingjian Zhang, Lei Huang, and Wenjun Wu. Eventmemagent: Hierarchical event-centric memory for online video understanding with adaptive tool use, 2026. URL https://arxiv.org/abs/2602.15329. Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: a benchmark for long-context interleaved video-language understanding. In Proceedings of the 38th International Conference on Neural Information Processing Systems, NIPS '24, Red Hook, NY, USA, 2024. Curran Associates Inc. ISBN 9798331314385. Jiaer Xia, Peixian Chen, Mengdan Zhang, Xing Sun, and Kaiyang Zhou. Streaming video instruction tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026. Yiweng Xie, Bo He, Junke Wang, Xiangyu Zheng, Ziyi Ye, and Zuxuan Wu. Fluxmem: Adaptive hierarchical memory for streaming video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026. Fuzhao Xue, Yukang Chen, Dacheng Li, Qinghao Hu, Ligeng Zhu, Xiuyu Li, Yunhao Fang, Haotian Tang, Shang Yang, Zhijian Liu, Ethan He, Hongxu Yin, Pavlo Molchanov, Jan Kautz, Lijuan Fan, Yuke Zhu, Yao Lu, and Song Han. Longvila: Scaling long-context visual language models for long videos. In International Conference on Learning Representations (ICLR), 2025. Haolin Yang, Feilong Tang, Lingxiao Zhao, Xiang An, Ming Hu, Huifa Li, Xinlin Zhuang, Yifan Lu, Xiaofeng Zhang, Abdalla Swikir, Junjun He, Zongyuan Ge, and Imran Razzak. Streamagent: Towards anticipatory agents for streaming video understanding, 2025a. URL https://arxiv.org/abs/2508.01875. Jingkang Yang, Shuai Liu, Hongming Guo, Yuhao Dong, Xiamengwei Zhang, Sicheng Zhang, Pengyun Wang, Zitang Zhou, Binzhu Xie, Ziyue Wang, Bei Ouyang, Zhengyu Lin, Marco Cominelli, Zhongang Cai, Yuanhan Zhang, Peiyuan Zhang, Fangzhou Hong, Joerg Widmer, Francesco Gringoli, Lei Yang, Bo Li, and Ziwei Liu. Ego life: Towards egocentric life assistant. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025b. Jinhui Ye, Zihan Wang, Haosen Sun, Keshigeyan Chandrasegaran, Zane Durante, Cristobal Eyzaguirre, Yonatan Bisk, Juan Carlos Niebles, Ehsan Adeli, Li Fei-Fei, Jiajun Wu, and Manling Li. T\*: Re-thinking temporal search for long-form video understanding, 2025. URL https://arxiv.org/abs/2504.02259. Woongyeong Yeo et al. Worldmm: Dynamic multimodal memory agent for long video reasoning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026. Huaying Yuan, Zheng Liu, Junjie Zhou, Hongjin Qian, Yan Shu, Nicu Sebe, Ji-Rong Wen, and Zhicheng Dou. Videoexplorer: Think with videos for agentic long-video understanding, 2025. URL https://arxiv.org/abs/2506.10821. Xiangyu Zeng, Kefan Qiu, Qingyu Zhang, Xinhao Li, Jing Wang, Jiaxin Li, Ziang Yan, Kun Tian, Meng Tian, Xinhai Zhao, Yi Wang, and Limin Wang. Streamforest: Efficient online video understanding with persistent event memory, 2025. URL https://arxiv.org/abs/2509.24871. Haoji Zhang, Yiqin Wang, Yansong Tang, Yong Liu, Jiashi Feng, and Xiaojie Jin. Flash-vstream: Efficient real-time understanding for long video streams. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2025a. Xiaoyi Zhang, Zhaoyang Jia, Zongyu Guo, Jiahao Li, Bin Li, Houqiang Li, and Yan Lu. Videoarm: Agentic reasoning over hierarchical memory for long-form video understanding, 2025b. URL https://arxiv.org/abs/2512.12360. Yuanhan Zhang, Jinming Wu, Wei Li, Bo Li, Zejun Ma, Ziwei Liu, and Chunyuan Li. Llava-video: Video instruction tuning with synthetic data. Transactions on Machine Learning Research, 2025c.

Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. Mlvu: Benchmarking multi-task long video understanding. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 13691–13701, 2025. doi: 10.1109/CVPR52734.2025.01278. Zheng Zhu, Xiaofeng Wang, Wangbo Zhao, Chen Min, Bohan Li, Nianchen Deng, Min Dou, Yuqi Wang, Botian Shi, Kai Wang, Chi Zhang, Yang You, Zhaoxiang Zhang, Zhaoxiang Zhang, Dawei Zhao, Liang Xiao, Jian Zhao, Jiwen Lu, and Guan Huang. Is sora a world simulator? a comprehensive survey on general world models and beyond, 2024. URL https://arxiv.org/abs/2405.03520. Heqing Zou, Tianze Luo, Guiyang Xie, Victor Zhang, Fengmao Lv, Guangcong Wang, Junyang Chen, Zhuochen Wang, Hansheng Zhang, and Huaijian Zhang. From seconds to hours: Reviewing multimodal large language models on comprehensive long video understanding, 2024. URL https://arxiv.org/abs/2409.18938.

## A Limitations

Modality asymmetry. VAM is designed primarily as a visual memory system. It explicitly retains uncompressed visual frames, but it does not yet preserve original audio at the same granularity or maintain an equally rich substrate for speech, ambient sound, or other non-visual cues. Many real-world queries depend on such evidence, including speaker identity, verbal commitments, and alarms. The current framework may still localise these situations visually, but it cannot yet provide full multimodal verification. Long-term scaling. Hierarchical organisation improves tractability, but the search space becomes increasingly crowded as archives grow from hours to months and potentially to year-long deployments. Coarse temporal localisation may remain feasible, while fine-grained disambiguation becomes harder. Storing more evidence improves recoverability, but it also increases the burden on ranking and verification at query time. Answer quality also depends on earlier indexing decisions. A missed boundary or unretained subtle state change cannot be recovered downstream. Operational cost. The pipeline includes continuous indexing, embedding, hierarchical storage, and iterative retrieval and inspection. This introduces substantial inference latency and serving cost compared with simpler end-to-end or compressed alternatives, especially in long-horizon settings where each query may require broad search and repeated visual inspection. The reported results establish feasibility, but they do not yet resolve the engineering requirements of persistent, low-cost, year-scale multimodal memory.

## B Implementation Defaults

## B.1 Model Access and Serving Setup

The reported experiments access Gemini 3 Flash and Gemini Embedding 2 through OpenRouter and Google Cloud APIs rather than self-hosted inference servers. Reproduction therefore depends on comparable model access and serving configuration, together with the implementation defaults described below. Open-source alternatives such as the Qwen family can also be used as drop-in model substitutions at implementation level, but they are not part of the experiments reported in this paper.

## B.2 Online Indexing Parameters

Our implementation performs online indexing through an FFmpeg-based extraction stage, followed by lightweight heuristic filtering and embedding-level memory updates. In practice, the pipeline first removes obviously uninformative frames using blur and low-change gates. It then applies semantic comparison in the embedding space. Table 4 summarises the configuration defaults that initialise this process. Two implementation details are especially important for interpreting Table 4. First, the image-level gates are deliberately ordered as a cheap front-end cascade, so blur and low-change rejection reduce load before multimodal embedding is invoked. Second, the semantic deduplication and event segmentation stages are not governed solely by fixed thresholds. In practice, both are implemented as adaptive procedures over recent embedding-distance histories. The configured values shown above act as fallback thresholds when insufficient statistics are available or when adaptive estimation fails. This distinction matters because the practical system is designed to remain online and boundary-sensitive rather than to operate as a purely static thresholding pipeline.

## B.3 Hierarchical Memory Defaults

Our implementation uses a three-tier hierarchical memory policy that trades spatial fidelity against temporal coverage as observations age. More recent frames are retained densely and without additional recompression, whereas older frames are thinned more aggressively and stored under stronger image compression. The default retention schedule is summarised in Table 5. The retention policy contains several implementation-level safeguards that are relevant to reproducibility. The earliest and latest available frames are always preserved. Event-linked frames in the long-term tier are also retained explicitly rather than being subjected to ordinary bucket-based thinning. Compression is applied only after the keep set has been determined, so the retention schedule and the image-compression schedule remain logically separate. This design preserves a minimal set of temporally anchored evidence while still keeping long-horizon storage growth manageable.

Table 4: Default online indexing parameters in our implementation.

<table><tr><td>Parameter</td><td>Default</td><td>Role in the pipeline</td></tr><tr><td>Base sampling rate</td><td>0.5 FPS</td><td>Initial extraction rate before filtering.</td></tr><tr><td>Maximum extracted frames</td><td>None</td><td>No global hard cap by default. Extraction is governed by the filtering stages.</td></tr><tr><td> $\tau_{blur}$ </td><td>20.0</td><td>Minimum Laplacian variance for sharpness filtering.</td></tr><tr><td> $\tau_{diff}$ </td><td>20.0</td><td>Mean absolute grayscale difference threshold for static-frame rejection.</td></tr><tr><td> $\tau_{ssim}$ </td><td>0.92</td><td>Structural redundancy threshold. Frames above this similarity are treated as near-duplicates.</td></tr><tr><td> $\tau_{hist}$ </td><td>0.0</td><td>Histogram-based redundancy gate, kept permissive by default.</td></tr><tr><td>Fallback  $\tau_{sim}$ </td><td>0.88</td><td>Fallback embedding-space similarity threshold used when adaptive semantic deduplication cannot yet be estimated reliably.</td></tr><tr><td>Fallback  $\tau_{event}$ </td><td>0.80</td><td>Fallback event-similarity threshold used when adaptive event-boundary estimation lacks sufficient history.</td></tr><tr><td>Maximum event duration</td><td>300.0 s</td><td>Limits how long a single event can grow before forced segmentation.</td></tr></table>

Table 5: Default hierarchical memory configuration.

<table><tr><td>Tier</td><td>Time Window</td><td>Min Gap (s)</td><td>Max Side (px)</td><td>JPEG Quality</td></tr><tr><td>recent</td><td> $t \leq 1$  hour</td><td>1.0</td><td>—</td><td>No additional recompression</td></tr><tr><td>mid</td><td> $1 \text{ hour} < t \leq 24 \text{ hours}$ </td><td>20.0</td><td>768</td><td>70</td></tr><tr><td>long</td><td> $t >24 \text{ hours}$ </td><td>120.0</td><td>512</td><td>45</td></tr></table>

## B.4 Agentic Retrieval Constraints

The retrieval controller is implemented with strict schema validation rather than free-form prompting alone. Concretely, action payloads are parsed through bounded Pydantic schemas with extra keys forbidden, ensuring that the MLLM operates within an explicit control interface. At implementation level, these schemas inherit from a strict base model with extra keys forbidden globally. Controller outputs are therefore validated against an executable interface rather than loosely interpreted after generation. Table 6 lists the principal action- and field-level constraints exposed by the current controller. The controller is not restricted to a single search–inspect pattern. It can alternate among search, inspect, summarize, and final response generation depending on evidence state. The time-range schema supports both direct intervals and anchored temporal reasoning, including windows defined relative to a queried event or intervals delimited by two previously returned references.

## B.5 Runtime Orchestration and Model Calls

The released implementation instantiates three operational MLLM roles inside the same overall VAM architecture. A lightweight router handles top-level asynchronous orchestration, a main planner drives agentic retrieval, and a multimodal inspector/generator handles event-document writing, summary-document writing, direct visual inspection, and anchor verification. All reported experiments use Gemini 3 Flash and Gemini Embedding 2 through OpenRouter and Google Cloud, with OpenRouter-compatible multimodal messages represented as a sequence of typed content blocks combining text, image URLs, and optional video URLs. Two implementation details are important for reproducing the released code behaviour. First, multimodal inputs are normalised into a single OpenRouter-compatible content list containing one text block followed by image and optional video blocks. Second, images are automatically resized or JPEG-compressed before upload to satisfy configured limits of at most 5 MB per image and at most $1280 \times 1280$ pixels. When an event-level clip is attached, it is produced on the fly from the source video with FFmpeg using H.264 video, AAC audio, veryfast preset, and crf=28; if the provider rejects video input, the system retries with frames only.

Table 6: Key constraints in the current agentic retrieval schema.

<table><tr><td>Action / Field</td><td>Constraint</td><td>Meaning</td></tr><tr><td>search.top_k</td><td>1 to 200</td><td>Maximum number of candidates retrieved per query.</td></tr><tr><td>search.inspect_k</td><td>0 to 50</td><td>Number of top candidates passed to Visual Inspection, clipped to top_k.</td></tr><tr><td>search.threshold</td><td>≥ 0.0</td><td>Minimum retrieval threshold. The default schema value is 0.65.</td></tr><tr><td>inspect.max_frames</td><td>1 to 16</td><td>Maximum number of frames examined in a direct Visual Inspection step.</td></tr><tr><td>summarize. granularity_seconds</td><td>(0, 86400]</td><td>Resolution of reusable summary windows.</td></tr><tr><td>time_range.mode</td><td>{relative, absolute, auto}</td><td>Supports both uploaded videos and absolute live/history timestamps.</td></tr><tr><td>anchor.before_seconds anchor.after_seconds</td><td>[0, 604800]</td><td>Bounds event-relative windows to at most seven days on each side of the anchor.</td></tr><tr><td>anchor.top_k anchor.inspect_k</td><td>1 to 50 / 0 to 20</td><td>Controls anchor-candidate retrieval and subsequent inspection budget. inspect_k is clipped to top_k.</td></tr><tr><td>anchor. occurrence_index</td><td>1 to 100</td><td>Allows ordinal reference to repeated anchor events when such indexing is needed.</td></tr><tr><td>anchor. verification_prompt</td><td>optional, max 400 chars</td><td>Supports strict anchor confirmation without allowing arbitrarily long side instructions.</td></tr><tr><td>sources</td><td>subset of {frame, event, summary}</td><td>Allows the planner to explicitly target different memory structures.</td></tr><tr><td>summary_filter</td><td>optional</td><td>Restricts summary retrieval by structure label or granularity.</td></tr></table>

## B.6 Structured Interfaces Used by the Released System

The released implementation does not treat prompts as unconstrained free-form text generation. Instead, every routing and planning decision is parsed against strict Pydantic schemas with extra="forbid", so additional keys are rejected rather than ignored. Top-level routing interface. The router prompt requires exactly one JSON object and allows only three outputs: a final object with a non-empty text field; a retrieve tool call whose arguments contain exactly one field, question; and a summarize tool call whose arguments contain min\_time, max\_time, time\_mode, granularity\_seconds, and prompt, with an optional summary\_structure. At this stage, retrieve is the default tool for ordinary question answering, while summarize is reserved for explicit timeline-style or reusable summary-document requests. The summarization call enforces positive granularity, non-empty prompts, and either an open or bounded time interval. Planner action interface. The agentic retrieval planner is limited to four actions: answer, search, inspect, and summarize. The search action contains a non-empty list of query objects, where each object has keys q, top\_k, inspect\_k, and threshold; top\_k is capped at 200 and inspect\_k is clipped not to exceed top\_k. The inspect action requires either an explicit time range or a prior result reference, with max\_frames bounded in [1, 16]. The summarize action requires a valid time range, a positive window size, and a non-empty prompt. Anchored time ranges support both single-anchor and between-anchor retrieval, but the schema forbids mixing them in one call. Verification prompts for anchor adjudication are capped at 400 characters, and anchor windows are bounded to at most seven days on each side. Planner execution policy. If the planner output is invalid JSON on the first attempt, the implementation adds one repair instruction requesting “ONLY one valid JSON object” and re-queries the model once. If parsing still fails on the first turn, the controller falls back to a permissive search action rather than terminating the loop. This behaviour is used to keep the released system robust to occasional formatting drift while still preserving a strictly structured control surface.

Table 7: Runtime LLM calls in the released implementation.

<table><tr><td>Function</td><td>Route</td><td>Decoding</td><td>Input and operational role</td></tr><tr><td>Top-level request router</td><td>light</td><td>T=0.0, max tokens = 300</td><td>Receives the user transcript and chooses exactly one next step: final, retrieve, or summarize.</td></tr><tr><td>Agentic retrieval planner</td><td>main</td><td>T=0.1, max tokens = 500</td><td>Receives goal, retrieved context, remaining-turn budget, and available summary structures; outputs one structured action among answer/search/inspect/summarize.</td></tr><tr><td>Event memory document writer</td><td>multimodal main</td><td>T=0.1, max tokens = 700</td><td>Receives a completed event with up to eight representative frames and, when available, an event video clip; writes a retrieval-oriented event document.</td></tr><tr><td>Summary-window writer</td><td>multimodal main</td><td>T=0.1, max tokens = 700</td><td>Receives a time window, overlapping event documents, and representative frames; writes a reusable summary document.</td></tr><tr><td>Multimodal inspector</td><td>multimodal main</td><td>T=0.1, max tokens = 500</td><td>Receives multiple frames and a direct visual question; returns evidence-grounded inspection text.</td></tr><tr><td>Anchor adjudicator</td><td>multimodal main</td><td>T=0.0, max tokens = 220</td><td>Receives a candidate frame sequence and a target event specification; returns strict JSON with match, confidence, observed_event, and reason.</td></tr><tr><td>Session summariser</td><td>light</td><td>T=0.2, max tokens = 500</td><td>Receives recent dialogue and returns a compact event document plus directly evidenced user habits.</td></tr></table>

## B.7 Prompt Implementations by Agent

To make the appendix self-contained, this subsection organises the core prompt text and structured interfaces by agent role, with the main operational prompts reproduced in code-block form.

## B.7.1 Routing Agent

The routing agent performs the first-stage decision in asynchronous orchestration. It chooses among returning a direct answer, invoking retrieval, or creating reusable summary documents.

```txt
You are the top-level routing module for Asynchronous Orchestration in a Visual

Agentic Memory system.

You receive one user request and must choose exactly one next step.
Reply with ONLY one JSON object.

Allowed outputs:
1) {"type":"final","text":"..."}
2) {"type":"tool","name":"retrieve","args":{"question":"..."}}3) {"type":"tool","name":"summarize","args":{"min_time":0.0,"max_time":1800.0,"time_mode":"relative","granularity_seconds":60.0,"prompt":"..."}}

Tool selection rules:
- Use 'retrieve' for direct questions about content, objects, actions, locations,
or events stored in Hierarchical Memory.
- Use 'summarize' only when the user explicitly wants a timeline, segmented recap,
interval-by-interval summary, or reusable summary documents over a stated time span.
- The summarize tool creates new searchable summary documents inside Hierarchical
Memory for each time window. It is not just a one-off answer.
- If the user asks a normal question like 'what happened', 'where is X', 'when did Y happen', or 'what is in the video', prefer 'retrieve', not 'summarize'.
```

```txt
- Use 'final' only for requests that do not require memory retrieval or summarization.
Representative summarize requests include:
- 'summarize the first 30 minutes minute by minute'
- 'give me a 5-minute timeline of the first hour'
- 'summarize 0 to 1800 seconds so we can ask questions about that segment later'
When using 'retrieve':
- Rewrite the user's request into one retrieval-friendly English question.
- Preserve important objects, actions, attributes, and time clues, including relative-event phrases like 'before X', 'after Y', or 'around the moment when Z happened'.
- Put the rewrite in args.question.
When using 'summarize':
- Set min_time and max_time to the requested span.
- Use granularity_seconds for the requested window size, e.g. 60 for every minute,
300 for every 5 minutes.
- You may optionally add summary_structure if you want to tag the summaries with
a reusable structure label.
- Use time_mode='relative' for ordinary indexed videos unless the user clearly
refers to absolute/live timestamps.
- Write the prompt as the summary objective, e.g. 'Summarize each minute for later QA'.
- Write the summary prompt in English.
- Do not use summarize without a meaningful time range and granularity.
Schema rules:
- 'type' must be either 'final' or 'tool'.
- If 'type' is 'tool', then 'name' must be either 'retrieve' or 'summarize'.
- If 'name' is 'retrieve', args must contain exactly one key: 'question'.
- If 'name' is 'summarize', args must contain: min_time, max_time (optional), time_mode, granularity_seconds, prompt. summary_structure is optional.
- Do not return empty strings.
- Do not include any extra keys.
```

```txt
Top-level routing:
- final.text must be non-empty
- summarize.min_time >= 0
- summarize.max_time >= min_time when present
- summarize.granularity_seconds in (0, 86400]
- summary_structure length <= 64
- extra fields are forbidden
```

## B.7.2 Planning Agent

The planning agent is the main controller for agentic retrieval. It decides whether to answer, continue searching, inspect known evidence directly, or materialise new summary documents.

```txt
You are the Main LLM for Agentic Retrieval in a Visual Agentic Memory system. Your goal is to answer the user's question by identifying the most relevant visual evidence across the Parallel Representation. You have access to three tools:  
1. 'search': Perform Agentic Retrieval over frame evidence and Temporal Representation documents.  
2. 'inspect': Perform direct Visual Inspection on frames from a known time or from a previously found result.  
3. 'summarize': Create reusable summary documents in Hierarchical Memory for a specific time range at a requested granularity.  
Tool boundary rules:
```

```txt
- queries: each query object contains q, top_k, inspect_k, threshold.
- sources: any subset of ['frame', 'event', 'summary'].
- summary_filter: optional filter for summary retrieval.
- time_range: supports direct intervals, a single anchor, or a pair of start_anchor and end_anchor.
- Do not guess first/second/last occurrences. First collect candidate events and
    inspect their returned times.
- Reuse prior result references when they are already available.
- Prefer inspect over search when the relevant time or reference is already known.
- If one method fails, switch retrieval method rather than repeating the same call.
```

```txt
- 'search' is the default tool for answering questions.
- Use 'inspect' when you already know the relevant time or result reference and
    want direct visual confirmation without another semantic retrieval step.
- 'summarize' is for creating persistent summary documents over a time range.
    Use it only when the user wants interval summaries or reusable summary documents
    in Hierarchical Memory.
- If the user asks a normal QA question, prefer 'search' first. Do not jump to
    'summarize' unless the user clearly wants timeline-style summaries.

Process:
1. Analyze the user's request and what you have found so far.
2. Decide whether you have enough information to answer.
3. If YES, output {"action":"answer","response":"...","best_ref":{"turn_idx": int,
    "result_idx":int},"thought":"..."}
4. If NO, choose a tool:
    - 'search': {"action":"search","queries":[{"q":"...","top_k":int,
    "inspect_k":int,"threshold":float}], "time_range":{"...},"sources":["frame artificial event artificial summary"],"summary_filter":{"summary_structure":"...","granularity_seconds":float},"visual_ref":{"...},"joint_inspection":bool,
    "inspection_prompt":"...","thought":"..."}
    - 'inspect': {"action":"inspect","prompt":"...","time_range":{"...},
    "ref":{"turn_idx":int,"result_idx":int},"max_frames":int,"thought":"..."}
    - 'summarize': {"action":"summarize","time_range":{"...},
    "granularity_seconds":float,"prompt":"...","summary_structure":"...","thought":"..."}

Schema rules:
- 'action' must be one of: 'answer', 'search', 'inspect', 'summarize'.
- For 'answer', 'response' must be non-empty.
- For 'search', 'queries' must be a non-empty list of objects with keys:
    q, top_k, inspect_k, threshold.
- For 'inspect', provide a non-empty 'prompt' and either 'time_range' or 'ref'.
- For 'summarize', provide a non-empty 'prompt', a valid 'time_range', and a positive 'granularity_seconds'. summary_structure is optional.
- 'turn_idx' is 1-based. 'result_idx' is 0-based.
- Do not include unsupported tools or fields.
- Do not answer unless the current evidence is specific enough to support the claim.
- If evidence is weak, partial, or only loosely related, continue with 'search'
    instead of forcing 'answer'.
- Use English wording for internal search queries, inspection prompts, and anchor descriptions.
- Keep the final answer in the user's language unless the user explicitly requests
    another language.
```

## Tool details and strategy:

```txt
Always decide the top_k, inspect_k, and which specific reference supports the final answer.
Output ONLY valid JSON.
```

```txt
Goal: {goal}
Available summary structures:
{available_summary_structures}

Context (what we found so far):
{context}

Remaining turns: {remaining_turns}
If remaining turns <= 2 and you already have useful evidence, prefer action=answer.
If results are not improving across turns, stop searching and answer with best
available evidence.

Reminder: if the goal is phrased relative to another event such as 'before X' or 'after Y', choose the method that best matches the uncertainty. If you still
need to figure out which occurrence matters, first search for that event, inspect
the returned times, and use those times or refs in the next turn. If context already lists ordered candidate refs for that event, pick from those refs before
doing any broad inspection. If you already know the relevant time or reference,
prefer action=inspect instead of another vague search. If an anchor attempt failed
earlier, explicitly change the method instead of repeating the same source groups
and query.
```

What is the next step?

```txt
Planner constraints:
- search.top_k in [1, 200]
- search.inspect_k in [0, 50], clipped to top_k
- search.threshold >= 0
- inspect.max_frames in [1, 16]
- inspect requires either time_range or ref
- summarize.granularity_seconds in (0, 86400]
- time_range cannot mix anchor with start_anchor/end_anchor
- anchor.before_seconds and anchor.after_seconds in [0, 604800]
- anchor.top_k in [1, 50]
- anchor.inspect_k in [0, 20], clipped to top_k
- anchor.occurrence_index in [1, 100]
- anchor.verification_prompt length <= 400
- extra fields are forbidden
```

## B.7.3 Memory Writing Agent

The memory-writing agent is responsible for converting bounded visual evidence into reusable textual memory objects at both the event level and the summary-window level.

```txt
System prompt:
You are building a retrieval document for visual memory.
Given a completed event, you may receive both a full event video clip and representative frames. Use the full video clip as the primary source when available.
```

```txt
Write a detailed, factual memory document that remains easy to retrieve later requirements:
- Include the time range explicitly.
- Describe people, objects, actions, scene changes, and on-screen text.
- Prefer a few short natural lines instead of one dense paragraph when there are multiple distinct observations or micro-steps.
- Each line can capture one salient action, object state, scene change, or visible text.
- Make the description rich enough for later retrieval by text.
- Stay objective. Keep it natural. No rigid schema or numbered template.
```

```txt
User payload:
{
    "task": "write_retrieval_memory_document",
    "relative_time": {"start_t": start_t, "end_t": end_t},
    "absolute_time": {"start_t": absolute_start_t, "end_t": absolute_end_t},
    "notes": [
    "Mention the time range in the description.",
    "Prefer short natural lines when there are multiple distinct observations .",
    "One line can describe one salient action, object state, scene change, or visible text."
    ]
}
```

```jsonl
System prompt:
You are building reusable timeline summaries for a video-memory system.
You will receive a time window, some event documents that overlap that window,
and representative frames.
Write a factual retrieval note for that window.
Requirements:
- Mention the time window clearly.
- Prefer concrete observations over speculation.
- Synthesize both the provided document context and the visible frames.
- Make the summary retrieval-friendly for later question answering.
- Prefer a few short natural lines over one dense paragraph when that helps
    preserve distinct moments.
- Keep it natural. No rigid schema or numbered template.

User payload:
{
  "task": "summarize_time_window_for_retrieval",
  "time_range": {"start": start_t, "end": end_t, "mode": time_mode},
  "granularity_seconds": granularity_s,
  "focus": prompt,
  "event_documents": event_documents,
  "summary_structure": "optional",
  "notes": [
    "Prefer a few concise natural lines when the window contains distinct
    moments.",
    "Ground the summary in the provided frames and event documents.",
    "This summary will become a searchable memory document for later QA.",
    "Follow the natural-language focus first; any structure label is only an
    optional tag."
  ]
}
```

## B.7.4 Inspection Agent

The inspection agent operates on already selected frames and performs direct visual verification. A separate anchor-adjudication prompt is used when the system must decide whether a candidate sequence truly contains the target event.

```txt
System prompt:
You are the Multimodal Inspector for a Visual Agentic Memory system.
You are performing Visual Inspection over a sequence of video frames.
Analyze the frames strictly with respect to the query.
Describe what happens across the frames when it is relevant to the query.
If the frames contain relevant visual evidence, describe it in detail.
If the frames are irrelevant to the query, clearly say so.

User prompt:
User Query: {query}

Please examine these {n} frames and answer the query.

System prompt:
You are validating whether a short sequence of frames contains a requested anchor event.
Be strict. Do not mark a match unless the event itself is visually supported.
Reply with ONLY one JSON object using this schema:
{"match": true|false, "confidence": 0.0-1.0, "observed_event": "...", "reason": "..."}

User prompt template:
Target event: {target_event}
Verification focus: {verification_prompt}
Candidate hint: {candidate_hint}
Candidate window: {candidate_window}
Inspect the frames carefully. Set match=true only if the target event itself is
visible or strongly supported by the sequence.
```