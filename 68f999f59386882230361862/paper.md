# SAM 2: Segment Anything in Images and Videos

Nikhila Ravi $^ { \ast , \dagger }$ ,Valentin Gabeur,YuanT $\boldsymbol { \mathsf { H } } \boldsymbol { \mathsf { u } } ^ { * }$ , Ronghang $\boldsymbol { \mathsf { H } } \boldsymbol { \mathsf { u } } ^ { * }$ , Chaitanya Ryali, Tengyu $\boldsymbol { \mathsf { M } } \boldsymbol { \mathsf { a } } ^ { * }$ Haitham KhedrRoman RädleChloe Rolland, Laura Gustafson Eric Mintun, Junting an Kalyan Vasudev Alwala,Nicolas Carion,Chao-Yuan WuRoss Girshick,Piotr DollárChristoph Feichtenhofe

Meta FAIR \*core contributor, \*project lead

We present Segment Anything Model 2 (SAM 2), a foundation model towards solving promptable visual segmentation in images and videos. We build a data engine, which improves model and data via user interaction, to collect the largest video segmentation dataset to date. Our model is a simple transformer architecture with streaming memory for real-time video processing. SAM 2 trained on our data provides strong performance across a wide range of tasks. In video segmentation, we observe better accuracy, using 3 $\times$ fewer interactions than prior approaches. In image segmentation, our model is more accurate and $6 \times$ faster than the Segment Anything Model (SAM). We believe that our data, model, and insights wl serve as a significant milestone for video segmentation and related perception tasks. We are releasing our main model, dataset, as well as code for model training and our demo.

Demo: https://sam2.metademolab.com Code: https://github.com/facebookresearch/sam2 Website: https://ai.meta.com/sam2

$\infty$ Meta

# 1 Introduction

Segment Anything (SA) introduced a foundation model for promptable segmentation in images (Kirillov et al, 2023). However an image is only a static snapshot of the real world in which visual segments can exhibit complex motion, and with the rapid growth of multimedia content, a significant portion is now recorded with a temporal dimension, particularly in video data. Many important applications in AR/VR, robotics, autonomous vehicles, and video editing require temporal localization beyond image-level segmentation. We believe a universal visual segmentation system should be applicable to both images and videos.

Segmentation in video aims to determine the spatio-temporal extent of entities, which presents unique challenges beyond those in images. Entities can undergo significant changes in appearance due to motion, deformation, occlusion, lighting changes, and other factors. Videos often have lower quality than imagesdue to camera motion, blur, and lower resolution. Further, efficient processing of a large number of frames is a key challenge. While SA successfully addresses segmentation in images, existing video segmentation models and datasets fall short in providing a comparable capability to "segment anything in videos".

We introduce the Segment Anything Model 2 (SAM 2), a unified model for video and image segmentation (we consider an image as a single-frame video). Our work includes a task, model, and dataset (see Fig. 1).

We focus on the Promptable Visual Segmentation (PVS) task that generalizes image segmentation to the videodomain. The task takes as input points, boxes, or masks on any frameof thevideo to definea segmento interest for which the spatio-temporal mask (i.., aasklet is to be predictedOncea masklet is predice, it can be iteratively refined by providing prompts in additional frames.

Our model (§4) produces segmentation masks of the object of interest, in single images and across video frames. SAM 2 is equipped with a memory that stores information about the object and previous interactions, which allows it to generate masklet predictions throughout the video, and also effectively correct these based on the stored memory context of the object from previously observed frames. Our streaming architecture is a natural generalization of SAM to the video domain, processing video frames one at a time, equipped with a memory attention module to attend to the previous memories of the target object. When applied to images, the memory is empty and the model behaves like SAM.

![](images/1.jpg)  
Taskprotablevisal sgmeta Model:Segment Anything Moel (c)Data:data engine andda   
Figure1 We introduce the Segment Anything Model 2 (SAM 2), towards solving the promptable visual segmentation task ()elal. SAM s capable  interactivel smenting regions throu prompts (clicks, boxe masks) nerultpl video frames by utilizing a streaming memory that stores previous prompts and predictions.

We employ a data engine (§5) to generate training data by using our model in the loop with annotators to interactively annotate new and challenging data. Different from most existing video segmentation datasets, ourdata engine is not restricted to objects of speciic categories, but instead targeted to provide trai data for segmenting any object with a valid boundary, including parts and subparts. Compared to existing model-assisted approaches, our data engine with SAM 2 in the loop is $8 . 4 \times$ faster at comparable quality. Our final Segment Anything Video (SA-V) dataset (§5.2) consists of 35.5M masks across 50.9K videos, $5 3 \times$ more masks than any existing video segmentation dataset. SA-V is challenging with small objects and parts that get occluded and re-appear throughout the video. Our SA-V dataset is geographically diverse, and a fairness evaluation of SAM 2 indicates minimal performance discrepancy in video segmentation based on perceived gender, and little variance among the three perceived age groups we evaluated.

Our experiments (§6) show that SAM 2 delivers a step-change in the video segmentation experience. SAM 2 can produce better segmentation accuracy while using 3 $\times$ fewer interactions than prior approaches. Further, SAM 2 outperforms prior work in established video object segmentation benchmarks, under multiple evaluation settings, and delivers better performance compared to SAM on image segmentation benchmarks, while being $6 \times$ faster. SAM 2 is shown to be effective across a variety of video and image distributions as observed through numerous zero-shot benchmarks including 17 for video segmentation and 37 for single-image segmentation.

We are releasing our work under permissive open licences, including the SA-V dataset (CC by 4.0), the SAM 2 model checkpoints1, training code (Apache 2.0), and code for our interactive online demo (Apache 2.0).

# 2 Related work

Image segmentation. Segment Anything (Kirillov et al., 2023) introduces a promptable image segmentation task where the goal is to output a valid segmentation mask given an input prompt such as a bounding box or a point that refers to the object of interest. SAM trained on the SA-1B dataset allows for zero-shot segmentation which enabled its adoption to a wide range of applications. Recent work has extended SAM, e. by introducing a High-Qualityoutput token to train on fine-grained masks (Ke et al, 2024), orimprove SAM's eficiency (Xiong et al., 2023; Zhang et al., 2023a; Zhao et al., 2023). More broadly, SAM is used in a wide range of applications, including medical imaging (Ma et al., 2024; Deng et al., 2023; Mazurowskit al, 2023; Wu et al., 2023a), remote sensing (Chen et al., 2024; Ren et al., 2024), motion segmentation (Xiee al, 2024), and camouflaged object detection (Tang et al., 2023).

Interactive Video Object Segmentation(ivos). Interactive video object segmentation has emerged as a crucial task toeiciently obtain object segmentations in videos (masklets) with user guidance, often in the form of scribbles, clicks, or bounding boxes. A few early approaches (Wang et al., 2005; Bai & Sapiro, 2007; Fan et al., 2015) deploy graph-based optimization to guide the segmentation annotation process. More recent approaches (Heo et al., 2020; Cheng et al., 2021b; Delatolas et al., 2024) often adopt a modular design, converting user inputs into a mask representation on a single frame and then propagating it to other frames.

Click-based input is easier to collect (Homayounfar et al., 2021) for interactive video segmentation. Recent works have used a combination of SAM on images with video trackers based on masks (Cheng et al., 2023b; Yang et al., 2023; Cheng et al., 2023c) or points (Raji et al., 2023). However, these approaches have limitations: the tracker may not work for all objects, SAM may not perform well on video frames, and there is no mechanism to interactively refine a model's mistakes, other than re-annotating using SAM in each frame and restarting the tracking from there.

Our work shares a similar goal to these works to segment objects across videos interactively, and we build a strong unified model that directly takes prompts for interactive video segmentation, along with a large and diverse dataset in pursuit of solving this goal.

Video Object Segmentation (vos). The VOS task begins with an object mask as input in the first frame, which must be accurately tracked throughout the video (Pont-Tuset et al., 2017). The task is referred to as se-supervised VO" since the input mask can be seen as supervision signal of the object which is available oy i therst rameThis taskhas raw ifianattentionue tots relevanc  plcations ic video editing or robotics.

Earlydeep leari baseapes have ten uselne ne-tunng n therst viderameCael, 1Perazzi e al 2016;Yoo  al 2017;Man et l 017; Hu etal 2018a; Bhat e al 2020;Robi et al, 2020) or on all frames (Voigtlaender & Leibe, 2017) to adapt the model to the target object. Faster inference has been achieved with offline-trained models, conditioned either only on the first frame (Huet al, 2018; Chen et al., 2018), or also integrating the previous frame (Oh et al., 2018; Yang et al., 2018, 2020). This multi-conditioning has been extended to all frames with RNNs (Xu et al., 2018a) and transformers (Oh et al 2019; Cheng et al, 2021a; Li et al, 2022a; Yang et al., 2021b, 2024; Cheng & Schwing, 2022; Yang & Yang, 2022; Wang et al 2022;Chenget al., 2023a; Goyal et al 203; Zhang et al 2023b; Wu et al 203b).

Semi-supervised VOS can be seen as a special case of our Promptable Visual Segmentation (PVS) task, with only a mask prompt in the frst video frame. Notably, annotating the required high-quality object mask in the first frame in VOS is practically challenging and time-consuming for inference.

Video segmentation datasets. Many datasets have been proposed to support the VOS task. Early VOS datasets (Prest et al., 2012; Li et al., 2013; Ochs et al, 2014; Fan et al, 2015), such as DAVIS (Pont-Tuset e al 2017; Calles et al 2019), include high-qualityannotations but their size limits deep-learning based approaches. YouTube-VOS (Xu et al., 2018b) is the first large-scale dataset for VOS. As algorithms became better and benchmark performance started to saturate, researchers have looked at increasing the difficulty of the VOS task by specifically focusing on occlusions (Qi et al., 2022; Ding et al., 2023), long videos (Hong et al, 2023, 2024), extreme transformations (Tokmakov et al., 2022), object diversity (Wang et al., 2021b, 2023) or scene diversity (Athar et al., 2022).

Wefindthatcurrntvisementationdatass lacksuffcint covergeachievehe capabilyseei athi i videosTheanotations typically coverentireobjects (not parts)anddatasets areoten centered around specific object classes, such as people, vehicles, and animals. In comparison to these datasets, our released SA-V dataset not only focuses on whole objects but also extensively covers object parts and contains over an order of magnitude more masks.

# 3 Task: promptable visual segmentation

Our PVS task allows providing prompts to the model on any frame of a video Prompts can be positive/negative clicks, boxes, or masks, either to define an object to segment or to refine a model-predicted one. To provide aninteractive experience, upon receiving a prompt on a specic frame, the model should immediately respond with a valid segmentation mask of the object on this frame. After receiving initial prompts (either on the same frame or different frames), the model should propagate these prompts to obtain the masklet of the object across the entirevideo, localizing the segmentation mask o the target on every vide frame.Additional prompts can be provided to the model on any frame to refine the segment throughout the video (example in Fig. 2). For details on the task, see §B.

![](images/2.jpg)  

Fiur Interactive segentation with SAM Step 1 (election): we prompt SAM 2in rame 1 to obtain the snt otarejc hetonu.Gre/ot dict osii/aiv ros ecivelytly th w an core he maske  providng  dital proptwame (rearowSte (reent): a s e SAM $^ +$ video tracker approach would require several clicks in frame 3 (as in frame 1) to correctly re-annotate the objeas the segmentation is restarted from scratch.With SAM s memory, a single click can recover the tonue.

SAM 2 (§4) is applied as a data collection tool to the PVS task for building our SA-V dataset (§5). We evaluate the model (§6) by simulating interactive video segmentation scenarios across multiple frames, in the conventional semi-supervised VOS setting where annotations are limited to the first frame, and for image segmentation on the SA benchmarks.

# 4 Model

SAM 2 (Fig. 3) can be seen as a generalization of SAM to the video (and image) domain, taking point, box, and mask prompts on individual frames to define the spatial extent of the object to be segmented spatio-temporally. Spatially, the model behaves similarly to SAM. A promptable and light-weight mask decoder takes an image embedding and prompts (if any) and outputs a segmentation mask for the frame. Prompts can be iteratively added on a frame in order to refine the masks.

The frame embedding used by the SAM 2 decoder is not directly from an image encoder and is instead conditioned on memories of past predictions and prompted frames. It is possible for prompted frames to also come rom the future" relative to the current frame. Memories of frames are created by the memory encoder based on the current prediction and placed in a memory bank for use in subsequent frames. The memory attention operation takes the per-frame embeding from the image encoder and conditions it on the memory bank, before the mask decoder ingests it to form a prediction.

We describe individual components and training below and provide more details in Appendix D.

Imageencoder. For real-time processing of arbitrarily long videos, we take a streaming approach, consuming video frames as they become available. The image encoder is only run once for the entire interaction and its role is to provide unconditioned tokens (feature embeddings) representing each frame. We use an MAE (He et al 2022) pre-trained Hiera (Ryali et al., 2023; Bolya et al., 2023) image encoder, which is hierarchical, allowing us to use multiscale features during decoding.

![](images/3.jpg)  
FTheM rhicurer ivame he eai peici ne u ao previusl servmeors.Vids e processereashi wirame b cnsu atim yhe ncten he areom re msThe de halk  ei ashamaly eor e rein nncei ohowhoru.

Memory attention. The role of memory attention is to condition the current frame features on the past frames features and predictions as well as on any new prompts. We stack $L$ transformer blocks, the first one taking the image encoding from the current frame as input. Each block performs sel-attention, followed by cross-attention to memories of (prompted/unprompted) frames and object pointers (see below), stored in a memory bank (ee below), followed by an MLP.We usevanaattentionoperations for selandcross-attentin, allowing us to benefit from recent developments in efficient attention kernels (Dao, 2023).

Promptencoder and mask decoder. Our prompt encoder is identical to SAM's and can be prompted by clicks (positive or negative), boxes, or masks to define the extent f the object in a given frame.Sparse prompts are represented by positional encodings summed with learned embedings for each prompt type, while masks are embedded using convolutions and summed with the frame embedding.

Our decoder design largely follows SAM. We stack "two-way" transformer blocks that update prompt and frame embeddings. As in SAM, for ambiguous prompts (i.e., a single click) where there may be multiple compatible target masks, we predict multiple masks. This design is important to ensure that the model outputs valid masks. In video, where ambiguity can extend across video frames, the model predicts multiple masks on each frame. If no follow-up prompts resolve the ambiguity, the model only propagates the mask with the highest predicted IoU for the current frame.

Unlike SAM where there is always a valid object to segment given a positive prompt, in the PVS task it is possible for no valid object to exist on some frames (e.g. due to occlusion). To support this new output mode, we add anadditional head that predicts whether the objectof interest is present on the current fram. Another novelty are skip connections from our hierarchical image encoder (bypassing the memory attention) to incorporate high-resolution embeddings for mask decoding (see §D).

Memory encoder. The memory encoder generates a memory by downsampling the output mask using a convolutional module and summing it element-wise with the unconditioned frame embedding from the image-encoder (not shown in Fig. 3), followed by light-weight convolutional layers to fuse the information.

Memory bank. The memory bank retains information about past predictions for the target object in the video by maintaining a FIFO queue of memories of up to $N$ recent frames and stores information from prompts in a FIFO queue of up to $M$ prompted frames. For instance, in the VOS task where the initial mask is the only prompt, the memory bank consistently retains the first frame's memory along with memories of up to $N$ recent (unprompted) frames. Both sets of memories are stored as spatial feature maps.

In addition to the spatial memory, we store a list of object pointers as lightweight vectors for high-level semantic information of the object to segment, based on mask decoder output tokens of each frame. Our memory attention cross-attends to both spatial memory features and these object pointers.

We embed temporal position information into the memories of $N$ recent frames, allowing the model to represent short-term object motion, but not into those of prompted frames, because the training signal from prompted frames is sparser and it is more difficult to generalize to the inference setting where prompted frames may come from a very different temporal range than seen during training.

TraigThemodelstraine jinton mageand video dataSimilar to previus work (Kirllot al 2023; Sofiuk et al., 2022), we simulate interactive prompting of the model. We sample sequences of 8 frames and randomly select up to 2 frames to prompt and probabilistically receive corective clicks which are sampled using the ground-truth masklet and model predictions during training. The training task is to sequentially (and nteractivey" predict the roud-truth masklet. Initial prompts to the model can be the groun-truth mask with probability 0.5, a positive click sampled from the ground-truth mask with probability 0.25, or a bounding box input with probability 0.25. See §D for more details.

# 5 Data

Todevelop the capabily oegmen anythingivido webuiladataengine  collctalarge anddivers video segmentation dataset. We employ an interactive model in the loop setup with human annotators. Similar to Kirillov et al. (2023), w do not impose semantic constraints on the annotated masklets, and focus on both whole objects (e.g., a person) and parts (e.g., a person's hat). Our data engine went through three phases, each categorized based on the level of model assistance provided to annotators. Next, we describe each data engine phase and our SA-V dataset.

# 5.1 Data engine

Pas:SAM perframeThenitial phase used the agebasinteractive SAM (Kirlloval. 023) tassist human annotation. Annotators are tasked with annotating the mask of a target object in every frame of the video at 6 frames per second (FPS) using SAM, and pixel-precise manual editing tools such as a "brush" and raerThere o tracking modelnvolve o assi wit thetemoral propagationmask totherme. As this is a per-frame method, and allframes require mask annotation from scratch, the process is slow, with an average annotation time of 37.8 seconds per frame in our experiment. However, this yields high-quality spatial annotations per frame. In this phase, we collected 16K masklets across 1.4K videos. We further use this approach to annotate our SA-V val and test sets to mitigate potential biases of SAM 2 during evaluation.

Phase 2: SAM $^ +$ SAM 2 Mask. The second phase added SAM 2 into the loop, where SAM 2 only accepted masks as prompts. We refer to this version as SAM 2 Mask. Annotators used SAM and other tools as in Phase 1 to generate spatial masks in the first frame, and then use SAM 2 Mask to temporally propagate the annotated mask to other frames to get the ful spatio-temporal masklets. At any subsequent video frame, annotators can spatially modify the predictions made by SAM 2 Mask by annotating a mask from scratch with SAM, a "brush" and/or "eraser", and re-propagate with SAM 2 Mask, repeating this process until the masklet is correct. SAM 2 Mask was initially trained on the Phase 1 data and publicy available datasets. During Phase 2, we re-trained and updated SAM 2 Mask in the annotation loop twice using the collected data. In Phase 2, we collected 63.5K masklets. The annotation time went down to 7.4 s/frame, a $\sim 5 . 1 \times$ speed up over Phase 1.

Despite an improvement in annotation time, this approach requires annotating masks in intermediate frames from scratch without previous memory. We then advanced to develop the fully-featured SAM 2, capable of both interactive segmentation and mask propagation in a unified model.

Phase 3: SAM 2. In the final phase, we utilize the fully-featured SAM 2, which accepts various types of prompts, including points and masks. SAM 2 benefits from memories of objects across the temporal dimension to generate mask predictions. This means annotators only need to provide ocasional refinement clicks to SAM 2 to edit the predicted masklets in intermediate frames, as opposed to annotating from scratch with a spatial SAM which has no such memory context. During Phase 3, we re-trained and updated SAM 2 using the collected annotations five times. With SAM 2 in the loop, the annotation time per frame went down to 4.5 seconds, a $\sim 8 . 4 \times$ speed up over Phase 1. In Phase 3, we collected 197.0K masklets.

Qualityverification.To uphold a high standard for annotation, we introduce a verifcation step. A separate of annotators are tasked with verifying the qualityof each annotatedmasklet as "satisfactory" (correctly and conistently tracking the targe jec across alfame) or "unsatiactory" arget bjecis welefinwih a clear boundary but the masklet is not correct or consistent). Unsatisfactory masklets were sent back to the annotation pipeline for refinement. Any masklets tracking not well defined objects were rejected entirely.

<table><tr><td rowspan="2"></td><td rowspan="2">Model in the Loop</td><td rowspan="2">Time per Frame</td><td rowspan="2">Edited Frames</td><td rowspan="2">Clicks per Clicked Frame</td><td colspan="4">Phase 1 Mask Alignment Score (IoU&gt;0.75)</td></tr><tr><td>All</td><td>Small</td><td>Medium</td><td>Large</td></tr><tr><td>Phase 1</td><td>SAM only</td><td>37.8 s</td><td>100.00 %</td><td>4.80</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>Phase 2</td><td>SAM + SAM 2 Mask</td><td>7.4 s</td><td>23.25 %</td><td>3.61</td><td>86.4 %</td><td>71.3 %</td><td>80.4 %</td><td>97.9 %</td></tr><tr><td>Phase 3</td><td>SAM 2</td><td>4.5 s</td><td>19.04 %</td><td>2.68</td><td>89.1 %</td><td>72.8 %</td><td>81.8 %</td><td>100.0 %</td></tr></table>

Taboltg a howeveanm ver e frames per masklet, the number of manual clicks per clicked frame, and Mask Alignment to Phase 1 by mask size.

Automaskletgeneration. Ensuring diversity in annotation is important to enable the anything capability of our model. As human annotators might typically focus more on salient objects, we augment the annotations with automatically generated masklets (referred to as "Auto"). This serves a dual purpose of increasing the coverage of annotations and helping identify model failure cases. To generate auto masklets, we prompt SAM 2 with a regular grid of points in the first frame and generate candidate masklets. These are then sent to the masklet verification step for fltering. Automatic masklets tagged as "satisfactory" are added to the SA-V dataset.Masklets identifed as "unsatisfactory" ie., model failure cases) are sampled and presented to annotators to refine with SAM 2 in the loop (Phase 3 of the data engine). These automatic masklets cover large salient central objects but also objects of varying sizes and positions in the background.

Analyis.Table1 shows a comparison of the annotation protocolin each data engine phase throug a controlle experiment (details in §E.2.2). We compare the average annotation time per frame, the average percentage of manually edited frames per masklet, and the average number of clicks per clicked frame. For quality evaluation, we define the Phase 1 Mask Alignment Score as the percentage of masks whose IoU compared to the corresponding masks in Phase 1 exceeds 0.75. Phase 1 data is chosen as a reference as it has per-frame high quality manual annotations. Phase 3 with SAM 2 in the loop leads to increased effciency and comparable quality: it is $8 . 4 \times$ faster than Phase 1, has the lowest edited frame percentage and clicks per frame, and results in better alignment.

In Table 2, we show the performance comparison of SAM 2 trained on the available data at the end of each phase keeping the number of iterations fixed, therefore measuring solely the impact of the additional data. We evaluate on our own SA-V val set and also on 9 zero-shot benchmarks (see §F.1 for details) using the standard $\mathcal { I } \& \mathcal { F }$ accuracy metric (the higher the better) when prompting with 3-clicks on the first frame. We note a consistent improvement after iteratively including the data from each phase, not only on the in-domain SA-V val set, but also on the 9 zero-shot benchmarks.

Table 2 Segmentation accuracy ( $\mathcal { I } \& \mathcal { F }$ metric) improvement from adding data from each data engine phase. "VOS" is a set of video object segmentation datasets. Details are in §F.   

<table><tr><td rowspan=1 colspan=1>Training data</td><td rowspan=1 colspan=2>SA-V val 9 zero-shot</td></tr><tr><td rowspan=1 colspan=1>VOS + SA-1B</td><td rowspan=1 colspan=1>50.0</td><td rowspan=1 colspan=1>62.5</td></tr><tr><td rowspan=1 colspan=1>+ Phase 1</td><td rowspan=1 colspan=1>53.0</td><td rowspan=1 colspan=1>66.9</td></tr><tr><td rowspan=1 colspan=1>+ Phase 2</td><td rowspan=1 colspan=1>58.8</td><td rowspan=1 colspan=1>70.9</td></tr><tr><td rowspan=2 colspan=1>+ Phase 3+ Auto</td><td rowspan=1 colspan=1>62.5</td><td rowspan=1 colspan=1>71.2</td></tr><tr><td rowspan=1 colspan=1>63.2</td><td rowspan=1 colspan=1>71.5</td></tr></table>

# 5.2 SA-V dataset

The SA-V dataset collected with our data engine comprises 50.9K videos with 642.6K masklets. In Table 3 we compare the SA-V composition to common VOS datasets across the number of videos, masklets, and masks. Notably, the number of annotated masks is $5 3 \times$ $1 5 \times$ without auto) larger than any existing VOS dataset, providing a substantial resource for future work. We are releasing SA-V under a permissive license.

Videos. We collected a new set of 50.9K videos captured by crowdworkers. Videos comprise $5 4 \%$ indoor and $4 6 \%$ outdoor scenes with an average durationof 14 seconds.Videos featurein-the-wild"diverse environments, and cover various everyday scenarios.

Masklets. The annotations comprise 190.9K manual masklet annotations and 451.7K automatic masklets collected using our data engine. Example videos with masklets overlaid (manual and automatic) are shown in Fig. 4. SA-V has $5 3 \times$ $1 5 \times$ without auto annotations) more masks than the largest VOS dataset. The disappearance rate (Ding et al., 2023) in SA-V Manual (the percentage of annotated masklets that disappear in at least one frame and then re-appear) is $4 2 . 5 \%$ , competitive among existing datasets.

![](images/4.jpg)  
Fiure4 Example vidos from the SA- dataset with masklets overlaid (manual and automatic). Each masklet has a unique color, and each row represents frames from one video, with 1 second between them.

<table><tr><td></td><td>#Videos</td><td>Duration</td><td>#Masklets</td><td>#Masks</td><td>#Frames</td><td>Disapp. Rate</td></tr><tr><td>DAVIS 2017 (Pont-Tuset et al., 2017)</td><td>0.2K</td><td>0.1 hr</td><td>0.4K</td><td>27.1K</td><td>10.7K</td><td>16.1 %</td></tr><tr><td>YouTube-VOS (Xu et al., 2018b)</td><td>4.5K</td><td>5.6 hr</td><td>8.6K</td><td>197.3K</td><td>123.3K</td><td>13.0 %</td></tr><tr><td>UVO-dense (Wang et al., 2021b)</td><td>1.0K</td><td>0.9 hr</td><td>10.2K</td><td>667.1K</td><td>68.3K</td><td>9.2 %</td></tr><tr><td>VOST (Tokmakov et al., 2022)</td><td>0.7K</td><td>4.2 hr</td><td>1.5K</td><td>175.0K</td><td>75.5K</td><td>41.7 %</td></tr><tr><td>BURST (Athar et al., 2022)</td><td>2.9K</td><td>28.9 hr</td><td>16.1K</td><td>600.2K</td><td>195.7K</td><td>37.7 %</td></tr><tr><td>MOSE (Ding et al., 2023)</td><td>2.1K</td><td>7.4 hr</td><td>5.2K</td><td>431.7K</td><td>638.8K</td><td>41.5 %</td></tr><tr><td>Internal</td><td>62.9K</td><td>281.8 hr</td><td>69.6K</td><td>5.4M</td><td>6.0M</td><td>36.4 %</td></tr><tr><td>SA-V Manual</td><td>50.9K</td><td>196.0 hr</td><td>190.9K</td><td>10.0M</td><td>4.2M</td><td>42.5 %</td></tr><tr><td>SA-V Manual+Auto</td><td>50.9K</td><td>196.0 hr</td><td>642.6K</td><td>35.5M</td><td>4.2M</td><td>27.7 %</td></tr></table>

TableCmparison urdatasts wiopen sourc  atasts  tersnuber vios,uratin, nuer of masklets, masks, frames, and disappearance rate. SA-V Manual contains ony manually annotated labels. SA-V Manual+Auto combines manually annotated labels with automatically generated masklets.

SA-V training, validation and test splits. We split SA-V based on the video authors (and their geographic locations) to ensure minimal overlap of similar objects. To create SA-V val and SA-V test sets, we focus on challenging scenarios in selecting videos, and ask annotators to identify challenging targets that are fast-moving, have complex oclusions by other objects as well as disappearance/re-appearance patterns. These targets were annotated at 6 FPS using the data engine Phase 1 setup in §5.1. There are 293 masklets and 155 videos in the SA-V val split, and 278 masklets and 150 videos in the SA-V test split.

Intenaldataset.We also used internally available licensed vido data to furtheraugment ourtraining set. Our internal dataset is comprised of 62.9K videos and 69.6K masklets annotated in Phase 2 and Phase 3 (see §5.1) for training, and 96 videos and 189 masklets annotated using Phase 1 for testing (Internal-test).

See Appendix $\mathrm { E }$ for more details on the data engine and SA-V dataset, including a fairness evaluation

# 6 Zero-shot experiments

Here, we compare SAM 2 with previous work on zero-shot video and image tasks. We report the standard $\mathcal { I } \& \mathcal { F }$ metric (Pont-Tuset et al., 2017) for video and mIoU metric for image tasks. Unless otherwise mentioned, the results in this section follow our default setup using Hiera-B+ image encoder with a resolution of 1024 and trainedon the full combination of datasets, i.e., SAM 2 (Hiera-B+) in Table 6 (see also D.2 for details).

# 6.1 Promptable video segmentation

We first evaluate promptable video segmentation, which involves simulating an interactive setting that resembles the user experience. We have two settings, offine evaluation, where multiple passes are made through a video to select frames to interact with based on the largest model error, and online evaluation, where the frames are annotated in a single forward pass throug the video. These evaluations are conducted on 9 densely annotated zero-shot video datasets using $N _ { \mathrm { c l i c k } } = 3$ clicks per frame (see §F.1 for details).

We create two strong baselines, SAM+XMem++ and SAM+Cutie, based on two state-of-the-art models for video object segmentation, XMem++ (Bekuzarov et al., 2023) and Cutie (Cheng et al., 2023a).

![](images/5.jpg)  
Figure 5 Zero-shot accuracy over 9 datasets in interactive offline and online evaluation settings.

We use XMem++ to generate a video segmentation based on mask inputs on one or multiple frames. SAM is used to provide aninitial mask or to refne an output (by feeding the current sementation as a mask prompt to SAM). For the SAM+Cutie baseline, we modify Cutie to allow taking mask inputs on multiple frames.

In Fig. 5, we report the average $\mathcal { T } \& \mathcal { F }$ accuracy over $N _ { \mathrm { f r a m e } } = 1 , \ldots , 8$ interacted frames. SAM 2 outperforms SAM+XMem $^ { + + }$ and SAM+Cutie for both offline and online evaluation settings. Across all 9 datasets (see per-dataset results in §F.1), SAM 2 dominates both methods, generating high-quality video segmentation from a few clicks while allowing continued refinement with prompts. Overall, SAM 2 can generate better segmentation accuracy, with ${ > } 3 \times$ fewer interactions.

6.2 Semi-supervised video object segmentation   

<table><tr><td>Method</td><td>1-click</td><td>3-click</td><td>5-click</td><td>bounding box</td><td>ground-truth mask‡</td></tr><tr><td>SAM+XMem++</td><td>56.9</td><td>68.4</td><td>70.6</td><td>67.6</td><td>72.7</td></tr><tr><td>SAM+Cutie</td><td>56.7</td><td>70.1</td><td>72.2</td><td>69.4</td><td>74.1</td></tr><tr><td>SAM 2</td><td>64.7</td><td>75.3</td><td>77.6</td><td>74.4</td><td>79.3</td></tr></table>

Tab Zerhoc iata usit pots.Weeorvaca e of prompt (1, 3 or 5 clicks, bounding boxes, or ground-truth masks) in the first video frame ( $^ \ddag$ : this case directly uses masks as inputs into XMem++ or Cutie without SAM).

We evaluate the semi-supervised video object segmentation (OS) setting (Pont-Tuset etal., 2017) wit click, box, or mask prompts only on the first frame of the video. When using click prompts, we interactively sample either 1, 3 or 5 clicks on the first video frame.

Similar to the interactive setting in §6.1, we compare to XMem++ and Cutie, using SAM for click and box prompts, and in their default setting when using mask prompts. We report the standard $\mathcal { I } \& \mathcal { F }$ accuracy (Pont-Tuset et al., 2017), except for on VOST (Tokmakov et al., 2022), where we report the $\mathcal { I }$ metric following its protocol. The results are in Table 4. SAM 2 outperforms both methods on the 17 datasets. The results underline that SAM 2 also excels at the conventional, non-interactive VOS task with mask input, for which these other works are specifically designed. Details are in §F.1.3.

# 6.3 Image segmentation

We evaluate SAM 2 on the Segment Anything task across 37 zero-shot datasets, including 23 datasets previously used by SAM for evaluation. 1-click and 5-click mIoUs are reported in Table 5 and we show the average mIoU by dataset domain and model speed in frames per second (FPS) on a single A100 GPU.

The first column (SA-23 All) shows accuracy on the 23 datasets from SAM. SAM 2 achieves higher accuracy (58.9 mIoU with 1 click) than SAM (58.1 mIoU with 1 click), without using any extra data and while being $6 \times$ faster. This can be mainly attributed to the smaller but more effective Hiera image encoder in SAM 2.

The bottom row shows how training on our SA-1B and video data mix can further improve accuracy to 61.4% on average on the 23 datasets. We also see exceptional gains on the video benchmarks from SA-23 (video datasets are evaluated as images, identical to Kirillov et al. (2023), and the 14 new videodatasets we added. More detailed results including a breakdown by dataset are in §F.3.

# 7 Comparison to state-of-the-art in semi-supervised VOS

Our primary focus is on the general, interactive PVS task, but we also address the specific semi-supervised VOS setting (where the prompt is a ground-truth mask on the first frame), as it is a historically common protocol. We evaluate two versions of SAM 2 with varying image encoder sizes (Hiera-B+/-L) with different speed-vs-accuracy tradeoffs. We measure frames per second (FPS) on a single A100 GPU using a batch-size of one. SAM 2 based on Hiera-B+ and Hiera-L runs at real-time speeds of 43.8 and 30.2 FPS, respectively.

We presen a comparison wit existin state-the-art in Table6, reportingaccuracy using standard protcols. SAM 2 shows significant improvement over the best existing methods. We observe that using a larger image encoder brings significant accuracy gains across the board.

1 (5) click mIoU   

<table><tr><td>Model</td><td>Data</td><td>SA-23 All</td><td>SA-23 Image</td><td>SA-23 Video</td><td>14 new Video</td><td>FPS</td></tr><tr><td>SAM</td><td>SA-1B</td><td>58.1 (81.3)</td><td>60.8 (82.1)</td><td>54.5 (80.3)</td><td>59.1 (83.4)</td><td>21.7</td></tr><tr><td>SAM 2</td><td>SA-1B</td><td>58.9 (81.7)</td><td>60.8 (82.1)</td><td>56.4 (81.2)</td><td>56.6 (83.7)</td><td>130.1</td></tr><tr><td>SAM 2</td><td>our mix</td><td>61.9 (83.5)</td><td>63.3 (83.8)</td><td>60.1 (83.2)</td><td>69.6 (85.8)</td><td>130.1</td></tr></table>

Table5 Zero-shot accuracy on the Segment Anything (SA) task across 37 datasets. The table shows the average - and 5-click mIOU of SAM 2 compared to SAM by domains (image/video). We report the average metrics on the 23 datasets used by SAM (SA-23) and the average across 14 additional zero-shot video datasets (as detailed in F.3).   

<table><tr><td rowspan="2">Method</td><td colspan="5">J&amp;F</td><td>G</td></tr><tr><td>MOSE val</td><td>DAVIS 2017 val</td><td>LVOS val</td><td>SA-V val</td><td>SA-V test</td><td>YTVOS 2019 val</td></tr><tr><td>STCN (Cheng et al., 2021a)</td><td>52.5</td><td>85.4</td><td></td><td>61.0</td><td>62.5</td><td>82.7</td></tr><tr><td>SwinB-AOT (Yang et al., 2021b)</td><td>59.4</td><td>85.4</td><td></td><td>51.1</td><td>50.3</td><td>84.5</td></tr><tr><td>SwinB-DeAOT (Yang &amp; Yang, 2022)</td><td>59.9</td><td>86.2</td><td></td><td>61.4</td><td>61.8</td><td>86.1</td></tr><tr><td>RDE (Li et al., 2022a)</td><td>46.8</td><td>84.2</td><td></td><td>51.8</td><td>53.9</td><td>81.9</td></tr><tr><td>XMem (Cheng &amp; Schwing, 2022)</td><td>59.6</td><td>86.0</td><td></td><td>60.1</td><td>62.3</td><td>85.6</td></tr><tr><td>SimVOS-B (Wu et al., 2023b)</td><td></td><td>88.0</td><td></td><td>44.2</td><td>44.1</td><td>84.2</td></tr><tr><td>JointFormer (Zhang et al., 2023b)</td><td></td><td>90.1</td><td></td><td>-</td><td>-</td><td>87.4</td></tr><tr><td>ISVOS (Wang et al., 2022)</td><td></td><td>88.2</td><td></td><td>-</td><td>-</td><td>86.3</td></tr><tr><td>DEVA (Cheng et al., 2023b)</td><td>66.0</td><td>87.0</td><td>55.9</td><td>55.4</td><td>56.2</td><td>85.4</td></tr><tr><td>Cutie-base (Cheng et al., 2023a)</td><td>69.9</td><td>87.9</td><td>66.0</td><td>60.7</td><td>62.7</td><td>87.0</td></tr><tr><td>Cutie-base+ (Cheng et al., 2023a)</td><td>71.7</td><td>88.1</td><td>-</td><td>61.3</td><td>62.8</td><td>87.5</td></tr><tr><td>SAM 2 (Hiera-B+)</td><td>76.6</td><td>90.2</td><td>78.0</td><td>76.8</td><td>77.0</td><td>88.6</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>77.9</td><td>90.7</td><td>78.0</td><td>77.9</td><td>78.4</td><td>89.3</td></tr></table>

Table 6 VOS comparison to prior work. SAM 2 performs well in accuracy $( \mathcal { I } \& \mathcal { F } , \mathcal { G } )$ for video segmentation based on first-frame ground-truth mask prompts. SAM 2 performs significantly better on SA-V val/test.

We also evaluate existing work on the SA-V val and test sets which measure performance for open-world segments of "any" object class. When comparing on this benchmark, we see that most previous methods peak at around the same accuracy. The best performance on SA-V val and SA-V test for prior work is significantly lower demonstrating the gap to a "segment anything in videos" capability. Finally, we see that SAM 2 also brings notable gains in long-term video object segmentation as observed in the LVOS benchmark result. For data and model ablations, see §A.

# 8 Conclusion

We present a natural evolution of Segment Anything into the video domain, based on three key aspects: (i) extending the promptable segmentation task to video, (i) equipping the SAM architecture to use memory when applied to video, and (ii) the diverse SA-V dataset for training and benchmarking video segmentation. We believe SAM 2 marks a significant advancement in visual perception, positioning our contributions as milestones that will propel further research and applications.

Acknowledgements. We thank Alexander Kirillov and Jitendra Malik for discussions on project direction. Thanks to Andrew Huang, Sahir Gomez, Miguel Martin, Devansh Kukreja, and Somya Jain for work on the demo, and to Aohan Lin and Meng Wang for creating the dataset visualizer. We thank Shoubhik Debnath and Sagar Vaze for their work on dataset preparation. Thanks also to William Ngan and Sasha Mitts for their design expertise and to Grant Gardner and George Orlin for leading product management. We are grateful to Joelle Pineau, Daniel Bolya, Kate Saenko, Pengchuan Zhang, and Christopher Chedeau, for valuable discussions. Thanks to Rene Martinez Doehner and Baishan Guo for data support, and to our annotation engineering and management partners: Robert Kuo, Rishi Godugu, Bob Kamma, Ida Cheng, Claudette Ward, Kai Brown, Jake Kinney, Jenny Truong, and Karen Bergan. Thanks to Vispi Cassod, Parth Malani, Shiva Koduvayur, Alexander Miller, and Caleb Ho for their support with compute and infra. Finally, we thank Azita Shokrpour, Mallika Malhotra, Rodrick Shepard, Jonathan Torres, Luc Dahlin, David Soofian, Alex Bosenberg, and Amanda Kallet for project-level support.

# Appendix

# Table of content:

• §A: Data and Model Ablations   

• §B: Task Details   

• §C: Limitations   

• §D: Model Details   

• §E: Dataset Details   

• §E.2.1: Annotation Guidelines   

• §F: Zero-shot Experiments Details   

• §H: Dataset, Annotation, and Model Cards

# A Data and model ablations

This section presents ablations that informed the design decisions for SAM 2. We evaluate on SA-V val, Internal-test, our MOSE development set ("MOSE dev") which contains 200 randomly-sampled videos from the MOE training split, excluded from our training data and the average over 9 zero-shot videodatasets. As the metric for comparison, we report $\mathcal { I } \& \mathcal { F }$ under 3-click input on the first frame as a balance between the 1-click regime and the VOS-style mask prompts. Additionally, we report the average 1-click mIoU on the 23-dataset benchmark used by SAM for the SA task on images. Unless otherwise specified, we perform our ablations at $5 1 2 ^ { 2 }$ spatial resolution, trained with SA-V manual and a $1 0 \%$ subset of SA-1B. Additional details are in §D.2.

# A.1 Data ablations

<table><tr><td colspan="5">Training data</td><td colspan="4">J&amp;F</td><td>mIoU</td></tr><tr><td></td><td>VOS</td><td>Internal SA-V</td><td></td><td>SA-1B</td><td>SA-V val</td><td></td><td>Internal-test MOSE dev 9 zero-shot</td><td></td><td>SA-23</td></tr><tr><td>1</td><td>✓</td><td></td><td></td><td></td><td>48.1</td><td>60.2</td><td>76.9</td><td>59.7</td><td>45.4</td></tr><tr><td>2</td><td></td><td>✓</td><td></td><td></td><td>57.0</td><td>72.2</td><td>70.6</td><td>70.0</td><td>54.4</td></tr><tr><td>3</td><td></td><td></td><td>✓</td><td></td><td>63.0</td><td>72.6</td><td>72.8</td><td>69.7</td><td>53.0</td></tr><tr><td>4</td><td></td><td></td><td>V</td><td>√</td><td>62.9</td><td>73.2</td><td>73.6</td><td>69.7</td><td>58.6</td></tr><tr><td>5</td><td></td><td>V</td><td>✓</td><td></td><td>63.0</td><td>73.2</td><td>73.3</td><td>70.9</td><td>55.8</td></tr><tr><td>6</td><td></td><td>V</td><td>√</td><td>✓</td><td>63.6</td><td>75.0</td><td>74.4</td><td>71.6</td><td>58.6</td></tr><tr><td>7</td><td>✓</td><td></td><td></td><td>✓</td><td>50.0</td><td>63.2</td><td>77.6</td><td>62.5</td><td>54.8</td></tr><tr><td>8</td><td>✓</td><td></td><td></td><td></td><td>54.9</td><td>71.5</td><td>77.9</td><td>70.6</td><td>55.1</td></tr><tr><td>9</td><td>✓</td><td></td><td></td><td></td><td>61.6</td><td>72.8</td><td>78.3</td><td>69.9</td><td>51.0</td></tr><tr><td>10</td><td>✓</td><td></td><td></td><td></td><td>62.2</td><td>74.1</td><td>78.5</td><td>70.3</td><td>57.3</td></tr><tr><td>11</td><td>√</td><td></td><td></td><td></td><td>61.8</td><td>74.4</td><td>78.5</td><td>71.8</td><td>55.7</td></tr><tr><td>12</td><td>✓</td><td></td><td>✓</td><td></td><td>63.1</td><td>73.7</td><td>79.0</td><td>71.6</td><td>58.9</td></tr></table>

Table7 We train our model on different data mixtures including VOS (DAVIS, MOSE, YouTubeVOS), and subsets of Internal-train, SA-V, and SA-1B. We report the $\mathcal { I } \& \mathcal { F }$ accuracy when prompted with 3 clicks in the first frame on SA-V val and Internal-test, MOSE, and 9 zero-shot datasets, and the average 1-click mIoU on SA-23 datasets.

Data mix ablation. In Table 7, we compare the accuracy of SAM 2 when trained on different data mixtures. We pre-train on SA-1B and then train a separate model for each setting. We fix the number of iterations (200k) and batch size (128) with only the training data changing between experiments. We report accuracy on our SA-V val and Internal set, MOSE, 9 zero-shot video benchmarks, and the SA-23 tasks (§6.3).

Row 1 shows that a model purely trained on existing VOS datasets (DAVIS, MOSE, YouTubeVOS) performs well on the in-domain MOSE dev, but poorly on all the others including the 9 zero-shot VOS datasets $( 5 9 . 7 ~ \mathcal { I } \& \mathcal { F } )$ . We observe tremendous benefit from adding our data engine data into the training mix, including $+ 1 2 . 1 \%$ average performance improvement on 9 zero-shot datasets (row 11 vs 1). This can be attributed to the limited coverage and size of VOS datasets. Adding SA-1B images improves the performance on the image segmentation task (rows 3 vs 4, 5 vs 6, 9 vs 10, 11 vs 12) without degrading the VOS capability. Training only on SA-V and SA-1B (row 4) is enough to obtain strong performance on all benchmarks except for MOSE (specific object categories). Overal, we obtain the best results when mixing all datasets: VOS, SA-1B, and our data engine data (row 12).

Data quantity ablation. Next, we study the effect of scaling training data. SAM 2 is pre-trained on SA-1B before training on varying sizes of SA-V. We report average $\mathcal { T } \& \mathcal { F }$ score (when prompted with 3 clicks in the first frame) over 3 benchmarks: SA-V val, zero-shot, and MOSE dev. Fig. 6 shows a consistent power law relationship between the quantity of training data and the video segmentation accuracy on all benchmarks.

![](images/6.jpg)  
Figure 6 SAM 2 accuracy as a function of the SA-V quantity. We report $\mathcal { I } \& \mathcal { F }$ accuracy for 3-click prompts in the first frame on SA-V val (left), 9 zero-shot datasets (center), and MOSE dev (right).

Data quality ablation. In Table 8, we experiment with filtering strategies for quality. We subsample 50k masklets from SA-V, either randomly or by taking the masklets that have been edited the most by annotators. Filtering based on the number of edited frames leads to strong performance using just 25% of the data, and outperforms random sampling, but is worse than using all 190k SA-V masklets.

<table><tr><td rowspan="2">Setting</td><td colspan="4">J&amp;F</td><td>mIoU</td></tr><tr><td>SA-V val</td><td>Internal-test</td><td>MOSE dev</td><td>9 zero-shot</td><td>SA-23</td></tr><tr><td>SA-1B + SA-V 50k random</td><td>63.7</td><td>70.3</td><td>72.3</td><td>68.7</td><td>59.1</td></tr><tr><td>SA-1B + SA-V 50k most edited</td><td>66.2</td><td>73.0</td><td>72.5</td><td>69.2</td><td>58.6</td></tr><tr><td>SA-1B + SA-V</td><td>69.9</td><td>73.8</td><td>73.9</td><td>70.8</td><td>59.8</td></tr></table>

Table 8 We train our model on different subsets of our SA-V Manual data: 50k randomly sampled masklets, 50k masklets with the most edited frames, and the full SA-V dataset (190k masklets).

# A.2 Model architecture ablations

In this section, we present model ablations that guided design decisions, conducted under a smaller model setup with 512 input resolution by default. For each ablation setting, we report segmentation accuracy for video $( \mathcal { I } \& \mathcal { F } )$ and image (mIoU) tasks, and its relative video segmentation speed (the maximum inference throughput relative to the ablation default setup in gray ). We find design choices for image and video components to be largely decoupled  this can be attributed to our modular design and training strategy.

# A.2.1 Capacity ablations

Input size. During training, we sample sequences of frames of fixed resolution and fixed length (here denoted by $\#$ frames). We ablate their impact in Tables 9a, 9b. A higher resolution leads to significant improvements across image and video tasks, and we use a spatial input resolution of $1 0 2 4 ^ { 2 }$ in our final model. Increasing the number of frames brings notable gains on video benchmarks and we use a default of 8 to balance speed and accuracy.

)Resolution.   

<table><tr><td rowspan="2"></td><td colspan="3">J&amp;F</td><td rowspan="2">speed</td><td>mIoU</td></tr><tr><td>res. MOSE dev</td><td>SA-V val</td><td>9 zero-shot</td><td>SA-23</td></tr><tr><td>512</td><td>73.0</td><td>68.3</td><td>70.7</td><td>1.00 ×</td><td>59.7</td></tr><tr><td>768</td><td>76.1</td><td>71.1</td><td>72.5</td><td>0.43×</td><td>61.0</td></tr><tr><td>1024</td><td>77.0</td><td>70.1</td><td>72.3</td><td>0.22×</td><td>61.5</td></tr></table>

<table><tr><td rowspan="2"></td><td colspan="3">J&amp;F</td><td rowspan="2">speed</td><td>mIoU</td></tr><tr><td>#frames</td><td>MOSE dev SA-V val</td><td>9 zero-shot</td><td>SA-23</td></tr><tr><td>4</td><td>71.1</td><td>60.0</td><td>67.7</td><td>1.00×</td><td>60.1</td></tr><tr><td>8</td><td>73.0</td><td>68.3</td><td>70.7</td><td>1.00×</td><td>59.7</td></tr><tr><td>10</td><td>74.5</td><td>68.1</td><td>71.1</td><td>1.00×</td><td>59.9</td></tr></table>

<table><tr><td rowspan="2"></td><td colspan="3">J&amp;F</td><td rowspan="2">speed</td><td rowspan="2">mIoU SA-23</td></tr><tr><td>#mem. MOSE</td><td>dev SA-V val</td><td>9 zero-shot</td></tr><tr><td>4</td><td>73.5</td><td>68.6</td><td>70.5</td><td>1.01×</td><td>59.9</td></tr><tr><td>6</td><td>73.0</td><td>68.3</td><td>70.7</td><td>1.00×</td><td>59.7</td></tr><tr><td>8</td><td>73.2</td><td>69.0</td><td>70.7</td><td>0.93×</td><td>59.9</td></tr></table>

(b) #Frames.   

<table><tr><td rowspan="2"></td><td colspan="3">J&amp;F</td><td rowspan="2">speed</td><td rowspan="2">mIoU SA-23</td></tr><tr><td>chan. dim. MOSE dev</td><td>SA-V val</td><td>9 zero-shot</td></tr><tr><td>64</td><td>73.0</td><td>68.3</td><td>70.7</td><td>1.00 ×</td><td>59.7</td></tr><tr><td>256</td><td>73.4</td><td>66.4</td><td>70.0</td><td>0.92×</td><td>60.0</td></tr></table>

c) #Memories.   

<table><tr><td rowspan="2"></td><td colspan="3">J&amp;F</td><td rowspan="2">speed</td><td>mIoU</td></tr><tr><td>(#sa, #ca) MOSE dev</td><td>SA-V val</td><td>9 zero-shot</td><td>SA-23</td></tr><tr><td>(2, 2)</td><td>73.3</td><td>67.3</td><td>70.2</td><td>1.13×</td><td>59.9</td></tr><tr><td>(3, 2)</td><td>72.7</td><td>64.1</td><td>69.5</td><td>1.08×</td><td>60.0</td></tr><tr><td>(4, 4)</td><td>73.0</td><td>68.3</td><td>70.7</td><td>1.00×</td><td>59.7</td></tr></table>

Memory channels.   

<table><tr><td rowspan="2"></td><td colspan="3">J&amp;F</td><td rowspan="2">speed</td><td>mIoU</td></tr><tr><td>enc. MOSE dev</td><td>SA-V val</td><td>9 zero-shot</td><td>SA-23</td></tr><tr><td>img. S</td><td>70.9</td><td>65.5</td><td>69.4</td><td>1.33×</td><td>57.8</td></tr><tr><td>B+</td><td>73.0</td><td>68.3</td><td>70.7</td><td>1.00×</td><td>59.7</td></tr><tr><td>L</td><td>75.0</td><td>66.3</td><td>71.9</td><td>0.60×</td><td>61.1</td></tr></table>

# Memory attention.

# Image encoder size.

TabWblatdepacyloput  rotin remeor ya dim) and model size (memory attention, image encoder). Ablation defaults in gray .

Memory size. Increasing the (maximum) number of memories, $N$ , generally helps the performance although there could be some variance, as in Table 9c.We use a default value of 6 past frames to strike a balance between temporal context length and computational cost. Using fewer channels for memories does not cause much performance regression as in Table 9d, while making the memory required for storage $4 \times$ smaller.

Model size. More capacity in the image encoder or memory-attention ( $\#$ self-/#cross-attention blocks) generally leads to improved results, as shown in Tables 9e, 9f. Scaling the image encoder brings gains on both image and video metrics, while scaling the memory-attention only improves video metrics. We default to using a $^ { \mathrm { B + } }$ image encoder, which provides a reasonable balance for speed and accuracy.

A.2.2 Relative positional encoding   
J&F   
mIoU   

<table><tr><td rowspan="2">RPB</td><td rowspan="2">2d-RoPE</td><td colspan="4">J &amp;F</td><td rowspan="2">speed</td><td rowspan="2">mloO SA-23</td></tr><tr><td>MOSE dev</td><td>SA-V val</td><td>LVOSv2 val</td><td>9 zero-shot</td></tr><tr><td></td><td></td><td>73.0</td><td>68.3</td><td>71.6</td><td>70.7</td><td>1.00×</td><td>59.7</td></tr><tr><td rowspan="2">√</td><td>✓</td><td>73.6</td><td>67.9</td><td>71.0</td><td>71.5</td><td>0.93×</td><td>60.0</td></tr><tr><td></td><td>72.8</td><td>67.1</td><td>70.3</td><td>70.3</td><td>1.04×</td><td>59.9</td></tr></table>

Table 10 We use 2d-RoPE positional encoding in memory attention while removing RPB from the image encoder by defal ray RemovingRPBalsoalowsustabl FlashAttention-2 (Dao 202 whigivsiant e boost at $( 1 0 2 4 ^ { 2 } )$ resolution. At such higher resolution , the speed gap between 2d-RoPE (1st row) and the no RoPE baseline (3rd row) becomes small (4 $4 \%$ ).

By default, wealways use absolute positional encoding in both the image encoder as well as memory attention. In Table 10, we study relative positional encoding design choices. Here we also evaluate on LVOSv2 (Hong et al., 2024) with 3 clicks on the 1st frame as a benchmark for long-term video object segmentation.

While SAM (Kirillov et al., 2023) follows Li et al. (2022b) in adding relative positional biases (RPB) to all image encoder layers, Bolya et al. (2023) improve upon this by removing RPB in all but the global attention layers whileadopting bsolute-wi" positional encoding which brings large speed gains.We improve upon this further by removing all RPB from the image encoder, with no performance regression on SA-23 and minimal regression on video benchmarks (see Table 10), while giving a significant speed boost at 1024 resolution. We also find it is beneficial to use 2d-RoPE (Su et al., 2021; Heo et al., 2024) in the memory attention.

# A.2.3 Memory architecture ablations

Recurrent memory. We investigate the effectiveness of feeding the memory features to a GRU before adding them to the memory bank. Similar to §A.2.2, we also evaluate on LVOSv2 as an additional benchmark for long-term object segmentation. While prior works have commonly employed GRU (Cho et al., 2014) states as a means of incorporating memory into the tracking process, our findings in Table 11 suggest that this approach does not provide an improvement (except slightly on LVOSv2). Instead, we find it suficient to directly store the memory features in the memory bank, which is both simpler and more efficient.

Objectpointers. We ablate the impact of cross-attending to the object pointer vectors from the mask decoder output in other frames (see §4). The results presented in Table 11 show that while cross-attending to object pointers does not enhance average performance across the 9 zero-shot datasets, it significantly boosts performance on SA-V val dataset as well as on the challenging LVOSv2 benchmark (validation split). Hence, we default to cross-attending to object pointers together with the memory bank embeddings from the memory encoder.

J&F   

<table><tr><td>Object Pointers</td><td>GRU</td><td>MOSE dev</td><td>SA-V val</td><td>LVOSv2 val</td><td>9 zero-shot</td><td>speed</td><td>SA-23</td></tr><tr><td></td><td></td><td>73.1</td><td>64.5</td><td>67.0</td><td>70.9</td><td>1.00 ×</td><td>59.9</td></tr><tr><td></td><td>✓</td><td>72.3</td><td>65.3</td><td>68.9</td><td>70.5</td><td>0.97×</td><td>60.0</td></tr><tr><td>√</td><td></td><td>73.0</td><td>68.3</td><td>71.6</td><td>70.7</td><td>1.00×</td><td>59.7</td></tr></table>

Table 1Ablations n memory desig.We use object pointers by default gray and also study recurrent GRU memory.

# B Details on the PVS Task

The Promptable Visual Segmentation (PVS) task can be seen as an extension of the Segment Anything (SA) task from static images to videos. In the PVS setting, given an input video, the model can be interactively prompted with diferent types of inputs (including clicks, boxes, or masks) on any frame in the video, with the goal of segmenting (and tracking) a valid object throughout the video. When interacting with a video, the model provides an instant response on the frame being prompted (similar to the interactive experience of SAM on images), and also returns the segmentation of the object throughout the entire video in near real-time. Similar to SAM the focus is on valid objects which have a clearly defined boundary, and we do not consider regions without visual boundaries (e.g. Bekuzarov et al. (2023)). Fig. 7 illustrates the task.

![](images/7.jpg)  
Fltratihe rotablVsualat sk V.revus u ask su sSt Anything (SA) and semi-supervised Video Object Segmentation (VOS) can be seen as special cases of the PVS task.

PVS is related to tasks in the image and video domains. For images, the SA task can be considered a subset o PVS with the videoreduced to asingleframe. Similarly, traditional semi-supervised and interactive VOS (Pont-Tuset et al., 2017) tasks are special cases of PVS, limited to mask prompts provided only on the first frame and scribbles on multiple frames to segment objects throughout a video, respectively. In PVS, prompts can either be clicks, masks, or boxes, and the focus is on enhancing the interactive experience, enabling refinement of a segmentation with minimal interaction.

# C Limitations

SAM 2 demonstrates strong performance in both staticimage and video domains, yet it encounters difficulties in certain scenarios. The model may fail to segment objects across shot changes and can lose track of or confuse objects in crowded scenes, after long occlusions or in extended videos. To alleviate this issue, we desned theability  propt SAM y rame: the mode loses thebjecmake error,eement clicks on additional frames can quickly recover the correct prediction in most cases. SAM 2 also struggles with accurately tracking objects with very thin or fine details especially when they are fast-moving. Another challenging scenario occurs when there are nearby objects with similar appearance (e.g., multiple identical juggling balls). Incorporating more explicit motion modeling into SAM 2 could mitigate errors in such cases.

While SAM 2 can track multiple objects in a video simultaneously, SAM 2 processes each object separately, utilizing only shared per-frame embeddings without inter-object communication. While this approach is simple, incorporating shared object-level contextual information could aid in improving efficiency.

Our data engine relies on human annotators to veriy masklet quality and select frames that require correction Future developments could include automating this process to enhance efficiency.

# D SAM 2 details

# D.1 Architecture

Here we discuss further architecture details, expanding on the model description in §4.

ncoder.We use feature pyramid network (Lin al. 2017) to fuse the stride 16 and 32 features from Stages 3 and 4 of the Hiera image encoder respectively to produce the image embeddings for each frame. In adition, the stride 4 and 8 features fom Stages 1 and 2 are not used in the memory atention but are aded to the upsampling layers in the mask decoder as shown in Figure 8, which helps produce high-resolution segmentation details. We follow Bolya et al. (2023) in using windowed absolute positional embeddings in the Hiera image encoder. In Bolya et al. (2023), RPB provided positional information spanning across windows in the image encoder, in lieu of which we adopt a simpler approach of interpolating the global positional embedding instead to span across windows. We do not use any relative positional encoding. We train models with varying image encoder sizes  T, S, B+ and L. We follow Li et al. (2022b) and use global attention in only a subset of the image encoder layers (see Table 12).

Memoryattention. In addition tosinusoidal absolute positional embeddings, we use 2d spatial Rotary Posiioal Embedding (RoPE) (Su et al., 2021; Heo et al., 2024) in self-attention and cross-attention layers. The bject pointer tokens are excluded from RoPE as they do not have specific spatial correspondence. By default, the memory attention uses $L = 4$ layers.

Prompt encoder and mask decoder. The prompt encoder design follows SAM, and we next discuss additional details on design changes in the mask decoder. We use the mask token corresponding to the output mask as the object pointer token for the frame, which is placed in the memory bank. As discussed in §4, we also introduce an occlusion prediction head. This is accomplished by including an additional token along with the mask and IoU output tokens. An additional MLP head is applied to this new token to produce a score inicathekehejete beisi the ame howu.In the memory bank, we also add a learned occlusion embedding to the memory features of those frames that are predicted to be occluded (invisible) by the occlusion prediction head.

SAM introduced the ability to output multiple valid masks when faced with ambiguity about the object being segmented in an image. For example, when a person clicks on the tire of a bike, the model can interpret this clic asrefeing tny the tir the entie bike andoutput multiple predictions.Invideos, this amy caxtencross vimes.Foreamleeamen thei svisbleic  the i reat to just the tireor as more the bikebecomes visible  subsequent frames, this click could have been intended for the entire bike. To handle this ambiguity, SAM 2 predicts multiple masks at each step of the video. If further prompts do not resolve the ambiguity, the model selects the mask with the highest predicted IoU for the current frame for further propagation in the video.

![](images/8.jpg)  
Fiu8 Mas decoder architecure. Thedeg largely olows SAM,and weaditnal include the stride 4 and 8 f ourWe stk he

Memory encoder and memory bank. Our memory encoder does not use an additional image encoder and instead reuses the image embeddings produced by the Hiera encoder, which are fused with the predicted mask information to produce memory features (as discussed in §4). This design allows the memory features to benefit from the strong representations produced by the image encoder (especially when we scale the image encoder to a larger size). Further, we project the memory features in our memory bank to a dimension of 64, and split the 256-dim object pointer into 4 tokens of 64-dim for cross-attention to the memory bank.

Handling multiple objects in a video. When applying SAM 2 to segment multiple objects in the same video (such as multi-object tracking in the semi-supervised VOS evaluation), we perform inference on each object independently. More specifically, we share the visual features rom the image encoder between all the objects in the video but run all the other model components (such as the memory bank and the mask decoder) separately for each object.

# D.2 Training

# D.2.1 Pre-training

We first pre-train SAM 2 on static images on the SA-1B dataset. Table 12a details the settings used during pre-training on SA-1B  other settings not mentioned here follow Kirillov et al. (2023). The image encoder is initialized from MAE pre-trained Hiera (Ryali et al., 2023). Similar to SAM, we filter masks covering more than $9 0 \%$ of the image and restricted training to 64 randomly sampled masks per image.

Unlike SAM, we found it beneficial to use an $\ell _ { 1 }$ loss to more aggressively supervise the IoU predictions and to apply a sigmoid activation to the IoU logits to restrict the output into the range between 0 and 1. For multi-mask predictions (on the first click), we supervise the IoU predictions of all masks to encourage better learning of when a mask might be bad, but only supervise the mask logits with the lowest segmentation loss (linear combination of focal and dice loss). In SAM, during iterative sampling of points, two iterations were inserted with no additional prompts (only feeding the previous mask logits)  we do not add such iterations during our training and use 7 correction clicks (instead of 8 in SAM). We also employ horizontal flip augmentation during training and resize the image to a square size of 1024 $\times$ 1024.

We use AdamW (Loshchilov $\&$ Hutter, 2019) and apply layer decay (Clark et al., 2020) on the image encoder andfollow a reciprocal square-root schedule Zhait al., 2022. See Table 12 (a) for the hyperparametersin our pre-training stage.

# D.2.2 Full training

After pre-training, we train SAM 2 on our introduced datasets SA-V $^ +$ Internal (section §5.2), a $1 0 \%$ subset of SA-1B, and a mixture of open-source video datasets including DAVIS (Pont-Tuset et al., 2017; Caelles et al, 2019), MOSE (Ding et al., 2023), and YouTubeVOS (Xu et al., 2018b). Our released model is trained on SA-V manual + Internal and SA-1B.

SAM 2 is designed for two tasks; the PVS task (on videos) and the SA task (on images). Training is done jointl on image and video data.To optimize our data usage and computational resources during training, we adopt an alternating training strategy between video data (multiple frames) and static images (one single framepecfically i actrain iration, ampleful bat eithrrom heagervidedats, with their sampling probabilities proportional to the size of each data source. This approach allows for a balanced exposure to both tasks and a different batch size for each data source to maximize compute utilization. Settings not explicitly mentioned here for the image task follow settings from the pre-training phase. See Table 12 (b) for the hyperparameters inour ul trainig stage.The trainig data mixture conssts of ${ \sim } 1 5 . 2 \%$ SA-1B, ${ \sim } 7 0 \%$ SA-V and ${ \sim } 1 4 . 8 \%$ Internal. The same settings are used when open-source datasets are included, with the change that the additional data is included ( ${ \sim } 1 . 3 \%$ DAVIS, ${ \sim } 9 . 4 \%$ MOSE, ${ \sim } 9 . 2 \%$ YouTubeVOS, ${ \sim } 1 5 . 5 \%$ SA-1B, ${ \sim } 4 9 . 5 \%$ SA-V, ${ \sim } 1 5 . 1 \%$ Internal). When training on SA-V and other video datasets, we only use those manually annotated masklets (without ading automatically generated ones), which are sufficient to achieve strong performance based on our analyses.

We apply a series of data augmentations to the training videos (detailed in Table 12), including random horizontal fips, random affinetransforms, random color jtterin, and random grayscale transforms, aslisted in Table 1 Wealso adopt a mosaic transform to simulate challenging scenarios with multiple similar-looking objects - with $1 0 \%$ probability, we tile the same training video into a 2 $\hphantom { 0 } : \times$ 2 grid and select a masklet from one of the 4 quadrants as the target object to segment. In this case, the model must focus on other cues like motion or temporal continuity to distinguish the target object from their identical-looking counterparts in other quadrants. In addition, the videos and objects in each quadrant are smaller in size (only hal the oral width anheiht)ater this mosictransfor, whic also facilitatelearnitosegmet smal jects.

We train by simulating an interactive seting, sampling 8-frame sequences and randomly selecting up to 2 frames (including the first) for corrective clicks. During training, we use ground-truth masklets and model predictions to sample prompts, with initial prompts being the ground-truth mask ( $5 0 \%$ probability), a positive click from the ground-truth mask $( 2 5 \% )$ ), or a bounding box input (25%).

We restrict the maximum number of masklets for each sequence of 8 frames to 3 randomly chosen ones. We reverse the temporal order with a probability of $5 0 \%$ to help generalization to bi-directional propagation. When we sample corrective clicks, with a small probability of $1 0 \%$ , we randomly sample clicks from the ground truth mask, irrespective of the model prediction, to allow additional flexibility in mask refinement.

Fine-tuning using 16-frame sequences. A potential shortcoming of the procedure above is that the model only sees sampled 8-frame sequences during training, which is relatively short compared to the full video length during inference To alleviate this issue andfurther boost the segmentation quality on longvideos, we introduce an extra fine-tuning stage where we sample 16-frame sequences on challenging videos (thosevideos with the highest number of edited frames, as described in E.2.1). More specifically, we sort our masklets by number of edited frames and only consider the top $5 0 \%$ most edited masklets for training, for both SA-V and Internal datasets. We still keep the complete versions of the OSS datasets (DAVIS, MOSE, and YouTubeVOS) in the training mix. We fine-tune for $5 0 \mathrm { k }$ iterations $1 / 3$ of the original schedule) using half of the original learning rate and freeze the image encoder to fit the 16-frame sequence into the 80 GB memory of A100 GPUs.

Losses andoptimization. We supervise the model's predictions using a linear combination of focal and dice losses for the mask prediction, mean-absolute-error (MAE) los for the IoU prediction, and cross-entropy loss for object prediction with a ratio of 20:1:1:1 respectively.As during pre-training, for multi-mask predictions, we only supervise the mask with the lowest segmentation loss. If the ground-truth des not contain a mask for a frame, we do not supervise any of the mask outputs (but always supervise the occlusion prediction head that predicts whether there should exist a mask in the frame).

(a) Pre-training   

<table><tr><td>config</td><td>value</td></tr><tr><td>data</td><td>SA-1B</td></tr><tr><td>steps</td><td>~90k</td></tr><tr><td>resolution</td><td>1024</td></tr><tr><td>precision</td><td>bfloat16</td></tr><tr><td>optimizer</td><td>AdamW</td></tr><tr><td>optimizer momentum</td><td>β1, β2=0.9, 0.999</td></tr><tr><td>gradient clipping</td><td>type: 2, max: 0.1</td></tr><tr><td>weight decay</td><td>0.1</td></tr><tr><td>learning rate (lr)</td><td>4e-4</td></tr><tr><td>lr schedule</td><td>reciprocal sqrt, timescale=1000</td></tr><tr><td>warmup</td><td>linear, 1k iters</td></tr><tr><td>cooldown</td><td>linear, 5k iters</td></tr><tr><td>layer-wise decay</td><td>0.8 (T, S), 0.9 (B+), 0.925 (L)</td></tr><tr><td>augmentation</td><td>hflip, resize to 1024 (square)</td></tr><tr><td>batch size</td><td>256</td></tr><tr><td>drop path</td><td>0.1 (T, S), 0.2 (B+), 0.3 (L)</td></tr><tr><td>mask losses (weight)</td><td>focal (20), dice (1)</td></tr><tr><td>IoU loss (weight) max # masks per image</td><td>l1(1)</td></tr><tr><td></td><td>64</td></tr><tr><td># correction points</td><td>7</td></tr><tr><td>global attn. blocks</td><td>5-7-9 (T), 7-10-13 (S), 12-16-20 (B+), 23-33-43 (L)</td></tr></table>

![](images/9.jpg)  
Table 12 Hyperparameters and details of SAM 2 pre-training and full training. Note that some settings vary wit image encoder size (T, S, $^ { \mathrm { B + } }$ ,L).

# D.3 Speed benchmarking

We conduct all benchmarking experiments on a single A100 GPU using PyTorch 2.3.1 and CUDA 12.1, under automatic mixed precision with bfloat16. We compile the image encoder with torch.compile for all SAM 2 models and do the same for SAM and HQ-SAM for direct comparison on the SA task (Tables 5 and 15). The FPS measurements for the SA task were conducted using a batch size of 10 images, which was found to yield the highest FP across all three model types. For video tasks, we use a batch size of 1 following the common protocol in video segmentation.

# E Data details

# E.1 SA-V dataset details

Videos. Resolutions range from 240p to 4K with 1,401 × 1,037 on average. Duration ranges from 4 seconds to 2.3 minutes, with an average of 13.8 seconds, totaling 4.2M frames and 196 hours.

Dataset diversity. As shown in Fig. 10, SA-V videos were recorded across 47 countries (Fig. 10b), by diverse participants (self-reported demographics in Fig. 10c). Fig. 10a shows a comparison of mask size distribution (normalized by video resolution) with DAVIS, MOSE, and YouTubeVOS. More than $8 8 \%$ of SA-V masks have a normalized mask area less than 0.1.

Automatic masklets. Similar to the approach described by Kirillov et al. (2023), automatic masklets are generated by prompting the model with regular grids. We prompt the model with a $3 2 \times 3 2$ grid on the first frame, and additionally we use a $1 6 \times 1 6$ grid on 4 zoomed image crops of the first frame (derived from a $2 \times 2$ overlapped window) and a $4 \times 4$ grid on 16 zoomed image crops of the first frame (derived from a $4 \times 4$ overlapped window). We apply two post-procesing steps across al frames. First, we remove tiny disconnected components with areas smaller than 200 pixels. Second, we fll in holes in segmentation masks if the area of the hole is less than 200 pixels. By combining these automatically generated masklets with manually created ones, we enhance the coverage of annotations in the SA-V dataset, as illustrated in Fig. 9.

![](images/10.jpg)  

Figure 9 Annotations overlaid on the first frame: (a) manual labels (ML) only, (b) with automatic labels (Auto). Automatic labels increase diversity and coverage.   
Table 13 Fairness evaluation of SAM 2 (under $\mathcal { I } \& \mathcal { F }$ metric) on protected demographic groups.

# E.1.1 Fairness evaluation

We evaluate SAM 2 for fairness across demographic groups. We collect annotations for the people category in the EgoExo4D (Grauman et al., 2023) dataset, which contains selfreported demographic information supplied by the subject of the video. We employ the same annotation setup as for SA-V val and test sets and apply this to 20-second clips from the third-person (exo) videos. We evaluate SAM 2 on this data using 1-, 3-clicks, and ground-truth mask on the first frame.

<table><tr><td></td><td>1-click</td><td>3-click</td><td>mask</td></tr><tr><td>gender</td><td></td><td></td><td></td></tr><tr><td>male</td><td>81.9</td><td>95.1</td><td>95.9</td></tr><tr><td>female</td><td>75.1</td><td>94.1</td><td>95.2</td></tr><tr><td>age</td><td></td><td></td><td></td></tr><tr><td>18-26</td><td>77.2</td><td>95.0</td><td>95.7</td></tr><tr><td>26-50</td><td>76.7</td><td>94.7</td><td>95.8</td></tr><tr><td>50+</td><td>81.4</td><td>95.1</td><td>96.2</td></tr></table>

Table 13 shows the comparison in $\mathcal { I } \& \mathcal { F }$ accuracy of SAM 2 for segmenting people across gender and age. At 3 clicks and with ground-truth mask prompts there is minimal discrepancy. We manually inspect 1 click predictions, and find the model frequently predicts the mask for a part instead of the person. When limiting the comparison to clips where the person is correctly segmented, the gap in 1 click shrinks substantially ( $\mathcal { T } \& \mathcal { F }$ EY male 94.3, female 92.7), suggesting the discrepancy can be partially attributed to ambiguity in the prompt.

In Appendix H, we provide model, data and annotation cards for SA-V.

![](images/11.jpg)  
Fasizo of the videos, and (c) self-reported demographics of the crowdworkers who recorded the videos.

# E.2 Data engine details

# E.2.1 Annotation protocol

![](images/12.jpg)  
F1Aoatin guidlieoverviThereare3 ma oationtasksmasket eection,masket rack a masklet verification. Each task has a different set of annotators working on it.

A diagram of the annotation protocol used in our data engine is shown in Fig. 1. The annotation task was separated into steps each carried out by a diferent annotator: Steps 1 and 2 focus on object selection, Steps 3 and 4 on masklet tracking, and Step 5 on quality verification. SAM 2 was deployed on GPU as an API and built into the annotation tool to enable interactive use.

Compared to image segmentation annotation, large-scale video segmentation annotation presents unique challenges which require innovations in the annotation task design and protocol. To improve our model's ability to "segment anything", it was important to focus annotation on challenging objects where SAM 2 struggled. We leveraged our online model in the loop setup to enable this, requesting annotators to use SAM 2 interactively to identify failure modes and then correct them.

We found the number of edited frames to be a proxy to the hallengingness" o an object s shown in Table . Therefore, we asked annotators to annotate objects that required at least 2 edited frames with SAM 2 in the loop. To focus annotation on less prominent and more challenging cases, annotators were presented with videos pre-flled with verified satisfactory automatic masklets and asked to find un-annotated challenging objects. We further decouple theobject selection task from the annotation task: in the selection task annotators fous on choosing the challenging objects inone frame, while in the annotation task annotators are presented with a challenging target object and requested to annotate the masklet consistently throughout the video.

# E.2.2 Data engine phase comparison

The comparison of data engine phases shown in Table 1 was conducted as a controlled experiment using 169 videos and 452 masklets. We ask three subsets of annotators to annotate the same set of objects with the annotation protocol from each phase. We categorize masklets into three buckets basedon the mask area in the first frame (small: 1 to $3 2 ^ { 2 }$ , medium: $3 2 ^ { 2 }$ to $9 6 ^ { 2 }$ , and large: equal or greater than $9 6 ^ { 2 }$ ). Phase 1 data is used as the quality reference, due to the high quality masks from frame-by-frame manual annotation with SAM.

# F Details on zero-shot transfer experiments

In this section, we describe further details of our zero-shot experiments (§6). Unless otherwise noted, the results reported in this section follow our default setup using Hiera-B+ image encoder with a resolution of 1024 and trained on the full combination of datasets, i.e., SAM 2 (Hiera-B+) in Table 6.

# F.1 Zero-shot video tasks

# F.1.1 Video dataset details

We evaluate SAM 2 on a diverse benchmark of 17 zero-shot datasets: EndoVis 2018 (Allan et al., 2020) contains medical surgery videos with robotic instruments. ESD (Huang et al., 2023) contains videos from a robot manipulator camera often with motion blur. LVOSv2 (Hong et al., 2024) is a benchmark for long-term video object segmentation. LV-VIS (Wang et al., 2023) contains videos from a diverse set of open-vocabulary object categories. UVO (Wang et al., 2021b) contains videos for open-world object segmentation, and VOST (Tokmakov et al., 2022) contains videos with objects undergoing large transformations such as egg broken or paper torn. PUMaVOS (Bekuzarov et al., 2023) contains videos with segments around object parts suc as a persons cheekVirtual KITTI  abon  al 2020 is a synthei videodataset wit drivie. VIPSeg (Miao et al., 2022) provides object segmentation in panoptic videos. Wildfires (Toulouse et al., 2017) contains wildfire videos under different conditions from the Corsican Fire Database. VISOR (Darkhalil et al, 2022) contains egocentric videos in kitchen scenes with segments around hands and active objects.FBMS (Brox et al, 2010) provides motion segmentation over moving objects in videos. Ego-Exo4D (Grauman et al., 2023) is a large dataset with egocentric videos around various human activities. Cityscapes (Cordts et al., 2016) contains videos for urban driving scenes. Lindenthal Camera (Haucke & Steinhage, 2021) contains videos in a wildlife park with segments around observed animals such as birds and mammals. HT1080WT Cells (Gómez-de Mariscal et al., 2021) contains microscopy videos with cell segments. Drosophila Heart (Fishman et al., 2023) contains microscopy videos for the heart of fruit flies.

Among these 17 zero-shot video datasets above, 9 of them (EndoVis, ESD, LVOSv2, LV-VIS, UVO, VOST, PUMaVOS, Virtual KITTI 2, and VIPSeg) have dense object segments annotated for every video frame. In the remaining 8 datasets (Wildfires, VISOR, FBMS, Ego-Ex04D, Cityscapes, Lindenthal Camera, HT1080WT Cells, and Drosophila Heart), the object segments are sparsely annotated over only a subset of video frames, and we compute the metrics on those frames where the ground-truth segmentation masks are available. In most evaluations of the paper, we only evaluate zero-shot performance on the 9 densely annotated datasets, while in our semi-supervised VOS evaluation (§6.2), we evaluate on allthese 17 datasets listed above.

# F.1.2 Interactive offline and online evaluation details

Offline evaluation involves multiple passes over the entire video. We start with click prompts on the first fram, sment the object throughout the entir video and then i the next pass, we select the rame wit the lowest segmentation IoU w.r.t. the ground-truth as the new frame for prompting. The model then segments the object again throughout the video based on all prompts received previously, until reaching a maximum of $N _ { \mathrm { f r a m e } }$ passes (with one new prompted frame in each pass).

Online evaluation involves only one pass over the entire video. We start with click prompts on the first frame and propagate the prompts across the video, pausing propagation when encountering a frame with a low-quality prediction (IoU $< 0 . 7 5$ with ground-truth). We then add additional click prompts on the paused frame to correct the segment on this frame and resume the propagation forward until reaching another low quality frame with IoU $< 0 . 7 5$ . This is repeated while the number of prompted frames is less than the maximum $N _ { \mathrm { f r a m e } }$ . Unlike the previous offline evaluation, in this setting, the new prompts only affect the frames after the current paused frame but not the frames before it.

In both settings, we evaluate on 9 densely annotated datasets in §F.1.1 (EndoVis, ESD, LVOSv2, LV-VIS, UVO, VOST, PUMaVOS, Virtual KITTI 2, and VIPSeg). If a video contains multiple objects to segment in its ground-truth annotations, we perform inference on each object independently. We simulate interactive video segmentation with $N _ { \mathrm { c l i c k } } = 3$ clicks per frame, assuming that the user would visually locate the object to label it (withinitial clicks) or to refine the current segmentation prediction of it (with correction clicks). Specifically, when starting the frst pass (where there are not any existing predictions yet), we place an iiial click on thefrst frame at the center o the object's groun-truth mask and then interactivelyad two more clicks based on the center of the error region (between the ground-truth mask and the predicted segments on the first frame). Then in subsequent passes (where there are already predicted segments), we interactively add three clicks based on the center of the error region (between the ground-truth mask and the predicted segments on the frame being prompted).

We report the average $\mathcal { I } \& \mathcal { F }$ metric over $N _ { \mathrm { f r a m e } } = 1 , \ldots , 8$ interacted frames and the $\mathcal { I } \& \mathcal { F }$ metrics under different annotation time on a video based on the following assumptions:

On each frame, it takes $T _ { \mathrm { l o c } } = 1$ sec for the annotator to visually locate an object in the frame, and EMP $T _ { \mathrm { c l i c k } } = 1 . 5$ sec to add each click, following Delatolas et al. (2024).   

• In offline mode, it takes $T _ { \mathrm { e x a m } } = 3 0$ sec on a 300-frame video to examine the results throughout the video in each round, including finding the frame with the worst segmentation quality to add corrections (and for longer or shorter videos, this time is proportional to the video length $L$ , assuming the annotator could examine the results at 10 FPS).   

• In online mode, it takes $T _ { \mathrm { e x a m } } = 3 0$ sec on a 300-frame video to follow the results throughout the video in total, including pausing at a frame with low quality for further corrections (and this time is proportional to the video length $L$ similar to the offline mode).   
The annotation time for an object is $T _ { \mathrm { e x a m } } \cdot ( L / 3 0 0 ) + T _ { \mathrm { l o c } } + T _ { \mathrm { c l i c k } } \cdot N _ { \mathrm { c l i c k } } ) \cdot N _ { \mathrm { f r a m e } }$ in offline mode and $T _ { \mathrm { e x a m } } \cdot ( L / 3 0 0 ) + ( T _ { \mathrm { l o c } } + T _ { \mathrm { c l i c k } } \cdot N _ { \mathrm { c l i c k } } ) \cdot N _ { \mathrm { f r a m e } }$ in online mode, where $L$ is the total frame number in the video, $N _ { \mathrm { f r a m e } } = 1 , \ldots , 8$ is the number of frames annotated (i.e., the number of interactive rounds), and $N _ { \mathrm { c l i c k } } = 3$ is the number of clicks per frame.3

We show per-dataset results of SAM 2 and the two baselines (SAM+XMem++ and SAM+Cutie, see their details below) for interactive offine and online evaluation in Fig.12 and Fig.13. SAM 2 outperforms both baselines with a notable margin on all datasets and settings.

# F.1.3 Semi-supervised VOS evaluation details

In §6.2, we also compare with previous video tracking methods under the semi-supervised vOS setting (Pont-Tuset et al., 2017), where prompts (which can be foreground/background clicks, bounding boxes, or ground-truth object masks) are provided only on the first frame of the video. When using click prompts, we interactively sample either1, 3 or 5 clicks on the first video frame, and then track the object basedon these clicks.Folin the lic-baevalatin  prr ork (Kirilov a 203;Soik e al 222 thel click is placed on the object center and subsequent clicks are obtained from the center of the error region.

![](images/13.jpg)  
(a) $\mathcal { I } \& \mathcal { F }$ performance on each dataset with different number of interacted frames (3-click)

<table><tr><td colspan="2">Method</td><td colspan="7">EndoVis ESD</td><td colspan="3">Virtual KITTI 2 VOST</td></tr><tr><td></td><td></td><td>2018</td><td></td><td>LVOSv2</td><td>LV-VIS</td><td>PUMaVOS</td><td>UVO</td><td>VIPSeg</td><td></td><td></td><td>(average)</td></tr><tr><td></td><td>SAM + XMem++</td><td>68.9</td><td>88.2</td><td>72.1</td><td>86.4</td><td>60.2</td><td>74.5</td><td>84.2</td><td>63.8</td><td>46.6</td><td>71.7</td></tr><tr><td>SAM 2</td><td>SAM + Cutie</td><td>71.8 77.0</td><td>87.6 90.2</td><td>82.1 87.9</td><td>87.1 90.3</td><td>59.4 68.5</td><td>75.2 79.2</td><td>84.4 88.3</td><td>70.3 74.1</td><td>54.3 67.5</td><td>74.7 80.3</td></tr></table>

(b) average J&F on each dataset over 8 interacted frames (3-click)

Figure 12 Zero-shot performance of SAM 2 vs baselines $\mathrm { ( S A M + X M e m + + }$ and SAM $^ +$ Cutie) under interactive offline evaluation with different numbers of interacted frames, using 3 clicks per interacted frame. See $\mathrm { \ S F . 1 . 2 }$ for details.

Similar to the interactive setting, here we also use SAM+XMem++ and SAM+Cutie as two baselines. For click or box prompts, SAM is first used to handle click or bounding box inputs, and its output mask is then used as input to XMem++ or Cutie. For mask prompts, the ground-truth object masks on the first frame are directly used as input to XMem $^ { + + }$ and Cutie  this is the standard semi-supervised VOS setting and evaluates XMem++ and Cutie without using SAM.

In this setting, we evaluate on all 17 zero-shot video datasets in §F.1.1. If a dataset does not follow the standard VOS format, we preprocess it into a format similar to MOSE (Ding et al., 2023). During processing, we ensure that all objects in each video have a valid non-empty segmentation mask on the first frame to be compatible with semi-supervised VOS evaluation. In case an object doesn't appear in the first frame, we create a separate video for it starting from the first frame where the object appears.

We report the standard $\mathcal { I } \& \mathcal { F }$ metric (Pont-Tuset et al., 2017) for this evaluation. If a dataset provides an official evaluation toolkit, we use it for evaluation (on the VOST dataset, we report the $\mathcal { I }$ metric instead, following its official protocol (Tokmakov et al., 2022)). The results are shown in Table 4, where SAM 2 performs better than both baselines on the majority of the 17 datasets across different types of prompts.

We show per-dataset results of SAM 2 and the two baselines (SAM+XMem+ + and SAM+Cutie, see their details below) for semi-supervised VOS evaluation in Fig. 14. SAM 2 outperforms both baselines on the majority of these datasets across different types of prompts.

![](images/14.jpg)  
(a) $\mathcal { T } \& \mathcal { F }$ performance on each dataset with different number of interacted frames (3-click)

![](images/15.jpg)  
(b) average J&F on each dataset over 8 interacted frames (3-click)

Figure 13 Zero-shot performance of SAM 2 vs baselines (SAM+XMem $^ { + + }$ and SAM+Cutie) under interactive online evaluatin wih differnt umbers  iteracterams, using 3 clicks pernteracte rame.See F.1. for els.

# F.1.4 SAM+XMem++ and SAM+Cutie baseline details

We adopt SAM+XMem++ and SAM+Cutie as two baselines for promptable video segmentation, where the click (or box) prompts are first processed by SAM to obtain an object mask, and then XMem++ / Cutie models track this SAM mask across the video to obtain the final masklet. In these two baselines, SAM can be used to provide both an initial object mask on the frst frame, or to correct an existing object mask output by XMem++ or Cutie. This is used for subsequent interacted frames during interactive offine and online evaluation, where new positive and negative clicks are provided as corrections over an existing mask.

When using SAM to apply a correction over an existing mask prediction in a given frame, we follow the strategy in EVA-VOS (Delatolas et al., 2024) to first initialize SAM with the XMem++ or Cutie output mask before incorporating the new correction clicks. Specifically, we first reconstruct the XMem++ or Cutie output mask in SAM by sampling clicks from them and feeding them as inputs to SAM until the reconstructed mask in SAM reaches IoU $> 0 . 8$ with the XMem $^ { + + }$ or Cutie output mask. Then, to incorporate new positive and negative clicks for correction, we concatenate these additional correction clicks with the initial clicks sampled during mask construction, and feed the joint concatenated list as input into SAM to obtain the final corrected masks. We find that this strategy works better than several alternatives (such as feeding the XMem++ or Cutie output mask as a mask prompt together with new correction clicks into SAM, or taking only the correction clicks as inputs to SAM while ignoring the XMem++ or Cutie output mask).

![](images/16.jpg)  
Figure 14 Zero-shot performance on 17 video datasets of SAM 2 vs two baselines (SAM+XMem++ and SAM+Cutie) unupervil usiifet rot (3r5cick dboxe rumak o the rs ide frame, wih the verage perormancacros ataset orac type promp shown  Tabei the main text. See §F.1.3 for details.

# F.2 DAVIS interactive benchmark

We also evaluate on the DAVIS interactive benchmark (Caelles et al., 2018), which resembles our interactive offline evaluation in §6.1, where in each round of interaction, the evaluation server would provide new annotations on frames with the worst segmentation performance. The official DAVIS eval toolkit provides scribble prompts during interactions, while other work such as CiVOS (Vujasinovi et al., 2022) has also extended this to cover click prompts.

Here we follow CivOS to use positive and negative clicks as input prompts and adopt the same strategy for click sampling. We report the $\mathcal { I } \& \mathcal { F } @ 6 0 \mathrm { s }$ and AUC- $\mathcal { I } \& \mathcal { F }$ metrics on this benchmark as provided by its evaluator, and compare to two baselines: MiVOS (Cheng et al., 2021b), which directly uses the provided scribbles via a scribble-to-mask module (and is also extended to click prompts in Vujasinoviet al. (2022)), and CiVOS, which samples click from the provided scribbles. The results are shown in Table 14, where SAM 2 (based on click inputs) outperforms both baselines under click inputs. We note that SAM 2 often tends to segment object parts (e.g. a person's arm) on the first click while the DAVIS dataset mainly contains whole objects (e.g. an entire person), which could penalize SAM 2's $\mathcal { T } \& \mathcal { F }$ performance on this benchmark.

Table Perormanc f SAM 2 and other models on he DAVIS interacive bencmark. For SAM 2, we use clicks as inputs following the click sampling strategy from CiVOS (Vujasinovi et al., 2022). See F.2 for details $^ \ddag$ : performance reported in Vujasinovi et al. (2022)).   

<table><tr><td>Method</td><td>input type</td><td>AUC-J&amp;F</td><td>J&amp;F@60s</td></tr><tr><td>MiVOS (Cheng et al., 2021b)</td><td>scribbles</td><td>0.87</td><td>0.88</td></tr><tr><td rowspan="3">MiVOS (Cheng et al., 2021b)‡ CiVOS (Vujasinovi et al., 2022) SAM 2</td><td>clicks</td><td>0.75</td><td>0.75</td></tr><tr><td>clicks</td><td>0.83</td><td>0.84</td></tr><tr><td>clicks</td><td>0.86</td><td>0.90</td></tr></table>

# F.3 Zero-shot image tasks

# F.3.1 Dataset details

For the interactive segmentation task, we evaluated SAM 2 on a comprehensive suite of 37 datasets. This suite includes the 23 datasets previously used by SAM for zero-shot evaluation. For completeness, we list the 23 datasets: LVIS (Gupta et al., 2019), ADE20K (Zhou et al., 2019), Hypersim (Roberts et al., 2021), Cityscapes (Cordts et al., 2016), BBBC038v1 (Caicedo et al., 2019), D0ORS (Pugliati & Topputo, 2022), DRAM (Cohen et al., 2022), EgoHOS (Zhang et al., 2022), GTEA (Fathi et al., 2011; Li et al., 2015), iShape (Yang et al., 2021a), NDD20 (Trotter et al., 2020), NDISPark (Ciampi et al., 2021, 2022), OVIS (Qi et al, 2022), PPDLS (Minervini et al., 2016), Plittersdorf (Haucke et al., 2022), STREETS (Snyder & Do, 2019), TimberSeg (Fortin et al., 2022), TrashCan (Hong et al., 2020), VISOR (Darkhalil et al., 2022; Damen et al, 2022), WoodScape (Yogamani et al., 2019), PIDRay (Wang et al., 2021a), ZeroWaste-f (Bashkirova et al., 2022), and IBD (Chen et al., 2022). For more detailed information about these datasets, we refer the reader to Kirillov et al. (2023). In addition to these 23 datasets, we evaluated on frames sampled from 14 video datasets to assess SAM 2's performance on images from the video domain. The video datasets used are listed as follows: Lindenthal Camera Traps (LCT) (Haucke & Steinhage, 2021), VOST (Tokmakov et al., 2022), LV-VIS (Wang et al., 2023), FBMS (Brox et al., 2010), Virtual KITTI 2 (Cabon et al., 2020), Corsican Fire Database (CFD) (Toulouse et al., 2017), VIPSeg (Miao et al., 2022), Drosophila Heart OCM (DH OCM) (Fishman et al., 2023), EndoVis 2018 (Allan et al., 2020), ESD (Huang et al., 2023), UVO (Wang et al., 2021b), Ego-Exo4d (Grauman et al., 2023), LVOSv2 (Hong et al., 2024), and HT1080WT (Gómez-de Mariscal e al 2021).Table 16 has a more detailed description of thesedatasets. (Some of these datasets areobtained from the same data source as the zero-shot video datasets in §F.1.1.)

# F.3.2 Detailed zero-shot experiments

In this section, we include a more detailed version of the experiments in §6.3. We compare SAM 2 to SAM and HQ-SAM with different model sizes in Table 15. The main metrics we use for evaluation are the 1- and 5-click mIoU and we categorize the results by the dataset domain.

Table 15 first shows a comparison of the models trained only on images (for the SA task) with different image encoder sizes on both the SA-23 benchmark as well as the 14 newly introduced video datasets. SAM 2 (Hiera-B $^ +$ ) trained only on SA-1B outperforms SAM (ViT-H) on 1-click accuracy, and both SAM (ViT-H) and HQ-SAM (ViT-H) on 5-click accuracy while being 6x faster. SAM 2 (Hiera-L) further improves the 1-click accuracy by 1 point on average, but trading off speed. Despite being slower than Hiera-B+, it is stil 3.4x faster than SAM (ViT-H) and 1.5x faster than SAM (ViT-B).

The last tworows n Table 1 illustrate the benets ftrainng with our mi  maeand vio datawhich boosts the average accuracy to $6 1 . 4 \%$ across the 23 datasets with the Hirea-B+ image encoder. Additionally, we observe substantial improvements on the video benchmarks of SA-23 as well as the 14 newly introduced video datasets. We note that we do not scale beyond Hiera-L, but expect better performance for a largel model.

1 (5) click mIoU   
Table5 Zero-shot performance on the Segment Anything (SA) task across a suite of 37 datasets. The table shows the average 1-and 5- click mIoU of SAM 2 compared to two baselines, categorized by dataset domain. We report the average metric n the 3 datasets used by AM o zero-shot evaluation, as wes theaverage across 4 newy introduced zero-shot video benchmarks.   

<table><tr><td>Model</td><td>Data</td><td>SA-23 All</td><td>SA-23 Image</td><td>SA-23 Video</td><td>14 new Video</td><td>FPS</td></tr><tr><td>SAM (ViT-B)</td><td>SA-1B</td><td>55.9 (80.9)</td><td>57.4 (81.3)</td><td>54.0 (80.4)</td><td>54.5 (82.6)</td><td>76.7</td></tr><tr><td>SAM (ViT-H)</td><td>SA-1B</td><td>58.1 (81.3)</td><td>60.8 (82.1)</td><td>54.5 (80.3)</td><td>59.1 (83.4)</td><td>21.7</td></tr><tr><td>HQ-SAM (ViT-B)</td><td>HQSEG-44k</td><td>53.9 (72.1)</td><td>56.3 (73.9)</td><td>50.7 (69.9)</td><td>54.5 (75.0)</td><td>73.5</td></tr><tr><td>HQ-SAM I (ViT-H)</td><td>HQSEG-44k</td><td>59.1 (79.8)</td><td>61.8 (80.5)</td><td>55.7 (78.9)</td><td>58.9 (81.6)</td><td>21.4</td></tr><tr><td>SAM 2 (Hiera-B+)</td><td>SA-1B</td><td>58.9 (81.7)</td><td>60.8 (82.1)</td><td>56.4 (81.2)</td><td>56.6 (83.7)</td><td>130.1</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>SA-1B</td><td>60.0 (81.8)</td><td>62.0 (82.2)</td><td>57.4 (81.2)</td><td>58.5 (83.8)</td><td>61.4</td></tr><tr><td>SAM 2 (Hiera-B+)</td><td>our mix</td><td>61.9 (83.5)</td><td>63.3 (83.8)</td><td>60.1 (83.2)</td><td>69.6 (85.8)</td><td>130.1</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>our mix</td><td>63.6 (83.5)</td><td>64.7 (83.7)</td><td>62.2 (83.2)</td><td>71.1 (85.7)</td><td>61.4</td></tr></table>

A breakdown of the acuracy across datasets is presented in Fig.15, where the per-dataset delta in -click mIoU relative to SAM is color-coded to indicate the data type (image or video). Notably, SAM 2 (Hiera-B+) surpasses SAM on 29 datasets $^ 4$ by up to 53.9 mIoU, despite using a smaller Hiera-B+ image encoder.

# G Details on comparison to state-of-the-art in semi-supervised VOS

We provide additional details on the comparison to the previous state-of-the-art in semi-supervised VS (7).   
We include results from SAM 2 trained only on SA-1B, SA-V and Internal data, for different encoder sizes.

Qualitative comparison: In Fig. 16, we show a comparison between our baseline (Cutie-base+, top row) and our model (SAM 2, bottom row) when prompted with a mask in the first frame. While the mask prompt in the irst rameony covers the shir the person, the masklet predicte by the baselne wrongully proaates to the whole person. Our model, however, is able to restrict the masklet to the target object.

Quantitative comparison: In Table 17, we compare the performance of our model to previous approaches on additional semi-supervised VOS metrics. SAM 2 outperforms prior work on all evaluated benchmarks, in all metrics. Note that unlike these previous approaches, SAM 2 is not specialized in the semi-supervised VOS task but is capable of more general promptable segmentation. SAM 2 is also not restricted to a specific set of object classes. The performance of our model on the SA-V benchmark (Table 17a) demonstrates its capability to segment anything in a video.

![](images/17.jpg)  
Fu Zero-shot peormancf SAM vsSAM  suite  37 atasets.The ue shows he center cimIU delta between SAM 2 and SAM. Datasets derived from video distribution are highlighted in red while those from image distribution are highlighted in blue.

![](images/18.jpg)  
Figure 16 Comparison between our baseline (Cutie-base $^ +$ , top row) and our model (SAM 2, bottom row) whel prompted with a mask in the first frame.

Table 16 Video segmentation datasets used for zero-shot evaluation.   

<table><tr><td>dataset</td><td>abbreviation &amp; link</td><td>video type</td><td>description</td><td>annotation type</td><td>source split</td><td># videos saampled</td><td># masklets sampled</td><td># frames sampled</td><td># masks sampled</td></tr><tr><td>LV-VIS (Wang et al., 2023)</td><td>LV-VIS</td><td>Open Vocabulary</td><td>Large scale open vocabulary video instance segmentation</td><td>Dense</td><td>Validation</td><td>690</td><td>2536</td><td>15,604</td><td>54,077</td></tr><tr><td>A Drosophila heart optical coherence microscopy database for automatic video segmentation (Fishman et al., 2023)</td><td>DH OCM</td><td>Microscopy; heart</td><td>Segmentation of a fruit fly heart in optical coherence microscopy videos</td><td>Sparse</td><td>All</td><td>213</td><td>213</td><td>608,000</td><td>607,158</td></tr><tr><td>Video Object Segmentation under Trans- formations (Tokmakov et al., 2022)</td><td>VOST</td><td>Deformation</td><td>Video object segmentation with emphasis on shape transformations</td><td>Dense</td><td>Validation</td><td>635</td><td>882</td><td>67,004</td><td>89,722</td></tr><tr><td>Cityscapes-VPS (Cordts et al., 2016; Kim et al., 2020)</td><td>Cityscapes-VPS</td><td>Driving</td><td>Panoptic segmentation for Cityscapes driving dataset</td><td>Sparse</td><td>Validation Instance</td><td>209</td><td>1372</td><td>4,259</td><td>4,579</td></tr><tr><td>Corsican Fire Database (Toulouse et al, 2017)</td><td>CFD</td><td>Wildfire</td><td>Segmentation of wildfires</td><td>Sparse</td><td>All</td><td></td><td></td><td>541</td><td>541</td></tr><tr><td>Partial and Unusual Masks for Video Object Segmentation (Bekuzarov et al., 2023)</td><td>PUMaVOS</td><td>Parts</td><td>Video object segmentation with a focus on parts and practical use cases</td><td>Dense</td><td>All</td><td></td><td></td><td>21,187</td><td>21,485</td></tr><tr><td>EPIC-KITCHENS VISOR (Darkhalil et al., 2022)</td><td>VISOR</td><td>Egocentric</td><td>Video object segmentation benchmark containing egocentric videos of cooking with an emphasis on segmenting active objects.</td><td>Sparse</td><td>Validation</td><td>921</td><td>921</td><td>736,030</td><td>4,426</td></tr><tr><td>HT1080WT cells embedded in 3D collagen type I matrices (Gómez-de Mariscal et al., 2021)</td><td>HT1080WT</td><td>Microscopy; cells</td><td>Timelapse videos of HT1080WT cell movement</td><td>Sparse</td><td>All</td><td></td><td>150</td><td>1,010</td><td>2,694</td></tr><tr><td>Freiburg-Berkeley Motion Segmentation Dataset (Brox et al., 2010)</td><td>FBMS</td><td>Moving Object</td><td>Precise segmentation of moving objects</td><td>Sparse</td><td>All</td><td>45</td><td></td><td>9734</td><td>755</td></tr><tr><td>Virtual KITTI 2 (Cabon et al., 2020)</td><td>Virtual KITTI 2</td><td>Synthetic; Driving</td><td>Synthetic driving videos generated by a game engine that recreate real world KITTI videos.</td><td>Dense</td><td>All from video angle Camera_0</td><td>996</td><td>1,638</td><td>109,368</td><td>162,708</td></tr><tr><td>EndoVis 2018 (Allan et al., 2020)</td><td>EndoVis 2018</td><td>Endoscopic video; surgery</td><td>Segmentation of medical tools in endoscopic videos</td><td>Dense</td><td>All</td><td>15</td><td>29</td><td>2,325</td><td>4,314</td></tr><tr><td>Lindenthal Camera Traps (Haucke &amp; enhage,,2021)</td><td>LCT</td><td>Stereo</td><td>Wildlife videos captured using stereo cameras.</td><td>Sparse</td><td>All</td><td>12</td><td>12</td><td>4,012</td><td>412</td></tr><tr><td>LVOSv2 (Hong et al., 2024)</td><td>LVOSv2</td><td>Long videos</td><td>Long-term video object segmentation benchmark, on average 1.14 minutes</td><td>Dense</td><td>Validation</td><td>136</td><td>225</td><td>64,523</td><td>91,510</td></tr><tr><td>UVO (Wang et al., 2021b)</td><td>UVO</td><td>Open World</td><td>Open World instance segmentation of all objects in a video</td><td>Dense</td><td>Validation</td><td>54</td><td>311</td><td>4,860</td><td>26,747</td></tr><tr><td>EgoExo4d (Grauman et al., 2023)</td><td>EgoExo4d</td><td>Egocentric</td><td>Egocentric videos of participants completing skilled activities.</td><td>Sparse</td><td>Validation videos on egocentric cameras</td><td>1185</td><td>1185</td><td>327,080</td><td>9,035</td></tr><tr><td>VIPSeg (Miao et al., 2022)</td><td>VIPSeg</td><td>Panoptic</td><td>Large scale and real world scenarios for video panoptic segmentation</td><td>Dense</td><td>Validation</td><td>152</td><td>1,457</td><td>3,416</td><td>30,408</td></tr><tr><td>Event-based Segmentation Dataset (Huang et al., 2023)</td><td>ESD</td><td>Clutter</td><td>Tabletop object segmentation in an indoor cluttered environment</td><td>Dense</td><td>All</td><td>135</td><td>814</td><td>13,325</td><td>78,243</td></tr></table>

<table><tr><td></td><td>SA-V val</td><td>SA-V test</td></tr><tr><td>Method</td><td>J&amp;F J F</td><td>J&amp;F J F</td></tr><tr><td>STCN (Cheng et al., 2021a)</td><td>61.0 57.4 64.5</td><td>62.5 59.0 66.0</td></tr><tr><td>SwinB-AOT-L (Yang et al., 2021b)</td><td>51.1 46.4 55.7</td><td>50.3 46.0 54.6</td></tr><tr><td>SwinB-DeAOT-L (Yang &amp; Yang, 2022)</td><td>61.4 56.666.2</td><td>61.8 57.2 66.3</td></tr><tr><td>RDE (Li et al., 2022a)</td><td>51.8 48.4 55.2</td><td>53.9 50.5 57.3</td></tr><tr><td>XMem (Cheng &amp; Schwing, 2022)</td><td>60.1 56.3 63.9</td><td>62.3 58.9 65.8</td></tr><tr><td>SimVOS-B (Wu et al., 2023b)</td><td>44.2 40.0 48.3</td><td>44.1 40.5 47.7</td></tr><tr><td>DEVA (Cheng et al., 2023b)</td><td>55.4 51.5 59.2</td><td>56.2 52.4 60.1</td></tr><tr><td>Cutie-base (Cheng et al., 2023a)</td><td>60.7 57.7 63.7</td><td>62.7 59.7 65.7</td></tr><tr><td>Cutie-base+ (Cheng et al., 2023a)</td><td>61.3 58.3 64.4</td><td>62.8 59.8 65.8</td></tr><tr><td>SAM 2 (Hiera-B+)</td><td>76.8 73.4 80.1</td><td>77.0 73.5 80.5</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>77.9 74.5 81.3</td><td>78.4 74.9 82.0</td></tr><tr><td>SAM 2 (Hiera-T)‡</td><td>75.2 71.7 78.7</td><td>76.5 72.9 80.1</td></tr><tr><td>SAM 2 (Hiera-S)‡ SAM 2 (Hiera-B+)‡</td><td>77.0 73.6 80.5</td><td>76.6 73.0 80.2</td></tr><tr><td></td><td>77.5 74.1 80.9</td><td>78.2 74.8 81.7</td></tr><tr><td>SAM 2 (Hiera-L)‡</td><td>78.6 75.3 82.0</td><td>79.5 76.0 83.0</td></tr></table>

(a) Comparisons between SAM 2 and previous work on our SA-V benchmark for the semi-supervised VOS task. We evaluated prior works on SA-V using their open-sourced code and checkpoints.

![](images/19.jpg)  
Figure 17 Examples from SAM 2 zero-shot video benchmark suite.

LVOS val   

<table><tr><td>Method</td><td>J&amp;F</td><td>J</td><td>F</td></tr><tr><td rowspan="2">DEVA (Cheng et al., 2023b) DDMemory (Hong et al., 2023)</td><td>55.9</td><td>51.1</td><td>60.7</td></tr><tr><td>60.7</td><td>55.066.3</td><td></td></tr><tr><td rowspan="2">Cutie-base (Cheng et al., 2023a) SAM 2 (Hiera-B+)</td><td>66.0</td><td>61.3</td><td>70.6</td></tr><tr><td>78.0</td><td>73.2</td><td>82.7</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>78.0</td><td>73.2</td><td>82.7</td></tr><tr><td>SAM 2 (Hiera-T)‡</td><td>77.5</td><td>73.0</td><td>82.1</td></tr><tr><td>SAM 2 (Hiera-S)‡</td><td>77.3</td><td>72.3</td><td>82.2</td></tr><tr><td>SAM 2 (Hiera-B+)‡</td><td>77.7</td><td>73.1</td><td>82.4</td></tr><tr><td>SAM 2 (Hiera-L)‡</td><td>80.1</td><td>75.4</td><td>84.9</td></tr></table>

LVOSv2 val   

<table><tr><td>Method</td><td>J&amp;F Js$</td><td>Fs</td><td>Ju Fu</td></tr><tr><td>STCN (Cheng et al., 2021a)</td><td>60.6 57.2</td><td>64.0</td><td>57.5 63.8</td></tr><tr><td>RDE (Li et al., 2022a)</td><td>62.2 56.7</td><td>64.1</td><td>60.8 67.2</td></tr><tr><td>SwinB-DeAOT-L (Yang &amp; Yang, 2022)</td><td>63.9 61.5</td><td>69.0</td><td>58.4 66.6</td></tr><tr><td>XMem (Cheng &amp; Schwing, 2022)</td><td>64.5 62.6</td><td>69.1</td><td>60.6 65.6</td></tr><tr><td>SAM 2 (Hiera-B+)</td><td>78.7 80.6</td><td>87.2</td><td>69.0 77.8</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>79.6 81.0</td><td>87.4</td><td>70.4 79.8</td></tr><tr><td>SAM 2 (Hiera-T)‡</td><td>77.3 79.9</td><td>86.9</td><td>67.1 75.4</td></tr><tr><td>SAM 2 (Hiera-S)‡</td><td>78.3 79.2</td><td>85.9</td><td>69.0 79.0</td></tr><tr><td>SAM 2 (Hiera-B+)‡</td><td>78.2 80.5</td><td>87.2</td><td>68.1 76.9</td></tr><tr><td>SAM 2 (Hiera-L)‡</td><td>80.6 81.7</td><td>88.2</td><td>71.4 81.0</td></tr></table>

(b) Comparisons between SAM 2 and previous work on the LVOS (Hong et al., 2023) benchmark.

(c) Comparisons between SAM 2 and previous work on the LVOSv2 (Hong et al., 2024) benchmark. We report the performance of prior works as evaluated by the LVOSv2 authors.

<table><tr><td rowspan="2">Method</td><td colspan="3">MOSE val J&amp;F J F</td><td colspan="3">DAVIS17 val</td><td colspan="3">DAVIS17 test</td><td colspan="5">YTVOS19 val</td></tr><tr><td></td><td></td><td></td><td></td><td>J&amp;F J</td><td></td><td></td><td></td><td>J&amp;F J F</td><td>G</td><td>$J$</td><td>Fs$</td><td>Ju</td><td>Fu</td></tr><tr><td>STCN (Cheng et al., 2021a)</td><td></td><td>52.5 48.5 56.6</td><td></td><td>85.4</td><td></td><td>82.288.6</td><td></td><td></td><td>76.1 72.7 79.6</td><td>82.7</td><td>81.1</td><td>85.4</td><td>78.2</td><td>85.9</td></tr><tr><td>SwinB-AOT-L (Yang et al., 2021b)</td><td></td><td>59.4 55.5 63.2</td><td></td><td>85.4</td><td></td><td>82.488.4</td><td></td><td></td><td>81.2 77.385.1</td><td></td><td></td><td>84.584.0 88.8</td><td></td><td>78.486.7</td></tr><tr><td>SwinB-DeAOT-L (Yang &amp; Yang, 2022)</td><td>59.9</td><td>55.7 64.0</td><td></td><td>86.2</td><td>83.1</td><td>89.2</td><td></td><td></td><td>82.8 78.986.7</td><td></td><td></td><td>86.1 85.390.2</td><td>80.4 88.6</td><td></td></tr><tr><td>RDE (Li et al., 2022a)</td><td></td><td>46.8 42.4 51.3</td><td></td><td>84.2</td><td>80.8 87.5</td><td></td><td></td><td></td><td>77.4 73.6 81.2</td><td></td><td></td><td>81.9 81.1 85.5</td><td>76.2 84.8</td><td></td></tr><tr><td>XMem (Cheng &amp; Schwing, 2022)</td><td></td><td>59.6 55.4 63.7</td><td></td><td>86.0</td><td></td><td>82.8 89.2</td><td>79.6</td><td>76.1</td><td>83.0</td><td></td><td></td><td></td><td>85.6 84.1 88.581.0 88.9</td><td></td></tr><tr><td>SimVOS-B (Wu et al., 2023b)</td><td>-</td><td>-</td><td>-</td><td>88.0</td><td>85.0</td><td>91.0</td><td>80.4</td><td>76.1</td><td>84.6</td><td>84.2</td><td>83.1</td><td>-</td><td>79.1</td><td>-</td></tr><tr><td>JointFormer (Zhang et al., 2023b)</td><td>-</td><td>-</td><td>-</td><td>90.1</td><td>87.0</td><td>93.2</td><td>88.1</td><td>84.7</td><td>91.6</td><td></td><td>87.486.5</td><td>90.9</td><td>82.0</td><td>90.3</td></tr><tr><td>ISVOs (Wang et al., 2022)</td><td>-</td><td>-</td><td></td><td>88.2</td><td>84.5</td><td>91.9</td><td>84.0</td><td>80.1</td><td>87.8</td><td>86.3</td><td>85.2</td><td>89.7</td><td>81.0</td><td>89.1</td></tr><tr><td>DEVA (Cheng et al., 2023b)</td><td></td><td>66.0 61.8 70.3</td><td></td><td>87.0</td><td></td><td>83.8 90.2</td><td>82.6</td><td></td><td>78.9 86.4</td><td></td><td>85.484.9</td><td>89.4</td><td>79.6</td><td>87.8</td></tr><tr><td>Cutie-base (Cheng et al., 2023a)</td><td>69.9</td><td>65.8</td><td>74.1</td><td>87.9</td><td>84.6</td><td>91.1</td><td>86.1</td><td>82.4</td><td>89.9</td><td>87.0</td><td>86.0</td><td>90.5</td><td>82.0</td><td>89.6</td></tr><tr><td>Cutie-base+ (Cheng et al., 2023a)</td><td>71.7</td><td>67.6 75.8</td><td></td><td>88.1</td><td>85.5</td><td>90.8</td><td>88.1</td><td>84.7</td><td>91.4</td><td>87.5</td><td>86.3</td><td>90.6</td><td>82.7</td><td>90.5</td></tr><tr><td>SAM 2 (Hiera-B+)</td><td>76.6</td><td>72.6</td><td>80.6</td><td>90.2</td><td>87.0</td><td>93.4</td><td>87.9</td><td>84.7</td><td>91.1</td><td>88.6</td><td>87.1</td><td>91.6</td><td>83.9</td><td>91.9</td></tr><tr><td>SAM 2 (Hiera-L)</td><td>77.9</td><td>73.9</td><td>81.9</td><td>90.7</td><td>87.5</td><td>94.0</td><td>87.7</td><td>84.6</td><td>90.9</td><td></td><td>89.3 87.5</td><td>92.0</td><td>84.8</td><td>92.8</td></tr><tr><td>SAM 2 (Hiera-T)‡</td><td>71.8</td><td>67.4</td><td>76.1</td><td>89.4</td><td>85.8</td><td>92.9</td><td>86.9</td><td>83.4</td><td>90.3</td><td>87.4</td><td>85.7</td><td>90.1</td><td>82.7</td><td>91.1</td></tr><tr><td>SAM 2 (Hiera-S)‡</td><td>73.5</td><td>69.2</td><td>77.7</td><td>89.6</td><td>86.3</td><td>92.9</td><td>87.6</td><td>84.1</td><td>91.1</td><td>88.0</td><td>85.9</td><td>90.2</td><td>83.9</td><td>91.9</td></tr><tr><td>SAM 2 (Hiera-B+)‡</td><td>73.8</td><td>69.7</td><td>77.9|</td><td>90.0</td><td>86.8</td><td>93.1</td><td>86.6</td><td>83.3</td><td>89.8</td><td></td><td>88.2 86.1</td><td>90.6</td><td>84.0</td><td>92.1</td></tr><tr><td>SAM 2 (Hiera-L)‡</td><td>74.6</td><td>70.6 78.6</td><td></td><td>90.2</td><td>86.9</td><td>93.4</td><td></td><td></td><td>88.9 85.3 92.5</td><td></td><td>88.886.5</td><td>91.0</td><td>84.7</td><td>92.8</td></tr></table>

(d) Comparisons between SAM 2 and previous work on the semi-supervised VOS task.

Table 17 Detailed comparisons between SAM 2 and previous work on various benchmarks ( $^ \ddag$ : a version of the model trained on SA-1B, SA-V, and our internal dataset as described in §5.2).

# H Model, data and annotation cards

# H.1 Model card

# Model Overview

Name Version Date   
Organization Mode type   
Architecture Repository License   
SAM 2 (Segment Anything Model 2)   
1.0   
2024   
Meta FAIR   
Promptable segmentation model   
See Section 4   
https://github.com/facebookresearch/sam2   
Apache 2.0

# Intended Use

SAM 2 was designed as a unified model for promptable video and image segmentation tasks. The model was primarily developed for research use cases. SAM 2 is released under an Apache 2.0 license.   
See Ethical considerations and license for restrictions.   
See Appendix $\mathrm { C }$ for limitations.

Out-of-scope use cases Caveats and recommendations

# Relevant Factors

Groups

Instrumentation and environment

SAM 2 is class agnostic and was designed for promptable image and video segmentation. It can segment and track any object.   
SAM 2 was evaluated across a variety of types of video and image data. The video benchmark suite included domains such as driving data, microscopy, egocentric video, robotic surgery. See Table 16 for descriptions of the benchmarks and Figure 17 for example frames. SAM 2 was evaluated on the same suite of image benchmarks as Kirillov et al. (2023), which covers domains including underwater images, paintings, fish-eye images.

# Metrics

We evaluate the performance of SAM 2 using the following metrics $\mathcal { I } \& \mathcal { F }$ : We evaluate performance using $\mathcal { T } \& \mathcal { F }$ (Pont-Tuset et al., 2017) for the promptable video segmentation and semi-supervised VOS tasks. $\mathcal { G }$ : We use $\mathcal { G }$ for evaluation on YTVOS 2019 for the semi-supervised VOS task. mIoU: We evaluate performance using mIoU for the promptable image segmentation task.

# Evaluation Data

Data sources | See Appendix F

# Training Data

SAM 2 was trained on the SA-V dataset alongside internally available licensed video data. See Section 5 of the main text for more details and Appendix H.2 for the SA-V dataset data card.

# Ethical Considerations

# H.2 Dataset card for SA-V dataset

# Motivation

publicly available, video segmentation dataset than its predecessors.

T    T  lh p.

3. Who funded the creation of the dataset? The dataset was funded by Meta FAIR.

4. Any other comments? No.

# Composition

sets of videos that were taken of the same subject matter.

2. How many instances are there in total (of each type, if appropriate)? There are 50.9K videos.

p . all possible instances, reviewers were advised to refuse to annotate content containing explicit imagery.

W a description. Each instance is a video.

FPS.T  .

I redacted text. No.

describe how these relationships are made explicit. No.

to generates them, model errors such as inconsistencies in the masklets may exist.

or other access points, as appropriate. The dataset is self contained.

content was present. (3)reports about vido(s)inthe dataset can be submittd to segment-anything@mta.com.

the dataset can be submitted to segment-anything@meta.com.

T segment-anything@meta.com.

# Collection Process

Ho . (1) SAM 2 assisted manual annotation (2) automatically generated by SAM 2 and verified by annotators. W h via a contracted third-party vendor. They are videos taken by crowdworkers with unknown equipment. probabilities)? N/A. the vendor. Ohe h    o  aa between April 2024 and July 2024. We contracted with third-party vendors to collect the videos and to generate or review annotations.   
W consent forms. representations regarding the collection of any notices and consents as required from individuals.   
I . any supporting documentation. See detail in E.1.1.   

12. Any other comments? No.

# Preprocessing / Cleaning / Labeling

SIFT skip the remaiig quesionsin this section.The videos were resampled to 24 s and converted to mprat. please provide a link or other access point to the "raw" data. No.

# Uses

evaluate SAM 2. the videos, the dataset can be used for the image segmentation task. I biases models may learn using this dataset.

can be found at https://ai.meta.com/datasets/segment-anything-video-downloads/. 5. Any other comments? No.

# Distribution

i Attribution 4.0 International Public License. (DOI)? The dataset is available at https://ai.meta.com/datasets/segment-anything-video/. 3. When will the dataset be distributed? The dataset will be distributed in July 2024. the dataset. t https://ai.meta.com/datasets/segment-anything-video-downloads/. / 7. Anu other comments? No.

# Maintenance

Woht os anything-video/ and maintained by Meta FAIR.   
Ho   

3. Is there an erratum? If so, please provide a link or other access point. No. pursuant to inbound received at segment-anything@meta.com. these limits and explain how they will be enforced. There are no limits on data retention. continue to be hosted. annotations for SA-V, but these wil not be validated/verified or supported/hosted/maintained by Meta.

8. Any other comments? No.

# H.3 Data annotation card

# Task Formulation

task, and annotators might differ in their decision to mask objects.   
W feedback on a regular basis. . annotators weekly for Q&A sessions.   
W Annotators were informed to reject objectionable videos.

5.Whatehe rec srins that we ovitors? Se detaoti t.

# Selecting Annotations

annotators with previous video annotation experience.   
u o   N   
W aimed to naturally incorporate diversity without imposing strict selection based on sociodemographic factors.   
b Aggregated socio-demographic statistics about the crowdworkers who collected the videos are presented in5.. dataset, as discussed in E.1.1.

# Platform and Infrastructure Choices

W Di thea  ? used an internal annotation platform.

W c ssatorrhn outt er.

3.Ho  nh were compensated with an hourly wage set by the vendor.

# Dataset Analysis and Evaluation

A aer the vendr  team the reear tem evithe wor nasses qualiy.On verae, annotators n $^ \textrm { \scriptsize 1 - 2 }$ weeks annotations daily, sharing feedback daily.

Hav h Q&A sessions.

and post processing from the individual annotator responses.

# Dataset Release and Maintenance

2. Are there any conditions or definitions that, if changed, could impact the utility of your dataset? No. is released under a permissive CC by 4.0 license. W I h