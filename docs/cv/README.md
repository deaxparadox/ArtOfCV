# Computer Vision: Table of Contents and Full Roadmap

## Contents at a glance

1. Math and Tooling Foundations for Vision
2. Image Fundamentals and Classical Computer Vision
3. Machine Learning Foundations for Vision
4. Convolutional Neural Networks
5. Core Computer Vision Tasks
6. Vision Transformers and Modern Architectures
7. Generative Models for Vision
8. Video Understanding
9. 3D Computer Vision
10. Multimodal and Vision-Language Models
11. Production, MLOps and Deployment for CV
12. Specialization Tracks
- Appendix A: Datasets and Benchmarks 
- Appendix B: Candidate Topics Awaiting Your Decision
- Sources

---

# Chapter 1: Math and Tooling Foundations for Vision

**What this chapter contains.** Vision systems are, underneath, arithmetic on grids of numbers. This chapter builds the mathematical language used by every later chapter: vectors and matrices for describing images and transformations, calculus for learning from errors, probability for dealing with uncertainty and loss functions, and the Python tools used to experiment. It is written for a reader with little math background, so each idea is tied to an image-related use before moving on. After the chapter, a reader can read a formula in a vision paper, understand what each symbol is doing, and write the matching NumPy or PyTorch code.

## 1.1 Linear Algebra

**Covers:** how images, filters, feature embeddings and camera transforms are all expressed as vectors and matrices, and which decompositions (eigen, SVD, PCA) are used to compress and analyze them.

- 1.1.1 Vectors, vector operations, norms (L1/L2), unit vectors
- 1.1.2 Dot product and cosine similarity, geometric meaning
- 1.1.3 Matrices, matrix multiplication, matrix-vector products
- 1.1.4 Transpose, identity matrix, matrix inverse
- 1.1.5 Determinants and their geometric meaning (area/volume scaling)
- 1.1.6 Rank and linear independence
- 1.1.7 Eigenvalues and eigenvectors
- 1.1.8 Eigendecomposition
- 1.1.9 Singular Value Decomposition (SVD)
- 1.1.10 PCA as an application of eigen/SVD
- 1.1.11 Orthogonality and orthogonal projections
- 1.1.12 Affine transforms: translation, rotation, scaling, shear
- 1.1.13 Homogeneous coordinates (why vision uses 3x3 and 4x4 transform matrices)

## 1.2 Calculus and Optimization

**Covers:** how a network measures its mistakes and adjusts millions of numbers to reduce them, from a single derivative up to the Adam optimizer and the problems that appear in deep networks.

- 1.2.1 Derivatives and partial derivatives
- 1.2.2 Gradients as vectors
- 1.2.3 Chain rule (single- and multivariable)
- 1.2.4 Jacobians and Hessians (conceptual, used in some CV optimization)
- 1.2.5 Convex vs. non-convex functions, and why it matters for training
- 1.2.6 Gradient descent: batch, stochastic, mini-batch
- 1.2.7 Momentum, RMSProp, Adam/AdamW: intuition behind each
- 1.2.8 Backpropagation: computational graphs and the actual mechanics
- 1.2.9 Vanishing and exploding gradients

## 1.3 Probability and Statistics

**Covers:** the probability ideas behind classification outputs, loss functions and generative models: random variables, common distributions, Bayes' theorem, maximum likelihood, entropy and KL divergence.

- 1.3.1 Random variables: discrete vs. continuous
- 1.3.2 Key distributions: Bernoulli, categorical, Gaussian
- 1.3.3 Expectation, variance, covariance
- 1.3.4 Joint, marginal, conditional probability
- 1.3.5 Bayes' theorem
- 1.3.6 Maximum likelihood estimation (MLE)
- 1.3.7 Entropy and cross-entropy (directly underlies classification loss)
- 1.3.8 KL divergence (needed later for VAEs and distillation)

## 1.4 Programming and Tooling

**Covers:** the working toolkit: arrays, image reading and writing, PyTorch tensors and automatic differentiation, a hand-written training loop, data loading, and plotting.

- 1.4.1 NumPy: arrays, broadcasting, vectorized ops, indexing and slicing
- 1.4.2 Image I/O with OpenCV and Pillow: read/write, resize, color conversion
- 1.4.3 PyTorch tensors: creation, operations, CPU/GPU movement
- 1.4.4 PyTorch autograd: how gradients are tracked automatically
- 1.4.5 Writing a training loop: forward pass, loss, backward, optimizer step
- 1.4.6 Dataset and DataLoader abstractions
- 1.4.7 Matplotlib for visualizing images, feature maps, and training curves

---

# Chapter 2: Image Fundamentals and Classical Computer Vision

[Chapter 2 introduction and topic map (2.0)](QA-2.0-image-fundamentals-and-classical-cv.md)

**What this chapter contains.** Before neural networks took over, vision was built from hand-designed steps: blur the image, find edges, locate corners, match them between photos, and recover geometry from the matches. This chapter teaches that toolbox in full. It matters for two reasons: many production systems still use these steps for preprocessing and calibration, and every deep-learning idea in later chapters (convolution, multi-scale features, keypoints, camera models) has its roots here. After the chapter, a reader can load an image, clean it, extract features, match two views, and calibrate a camera.

## 2.1 Digital Image Representation

**Covers:** what an image is as data: pixel grids, number ranges, color models, file formats, and what is lost when the real world is sampled and stored.

- [2.1.1 Pixels, resolution, aspect ratio](QA-2.1.1-pixels-resolution-aspect-ratio.md)
- [2.1.2 Bit depth and dynamic range](QA-2.1.2-bit-depth-and-dynamic-range.md)
- [2.1.3 Color spaces: RGB, grayscale, HSV, YCbCr and when each is used](QA-2.1.3-color-spaces.md)
- [2.1.4 Image formats and compression basics (lossy vs. lossless)](QA-2.1.4-image-formats-and-compression.md)
- [2.1.5 Sampling and quantization (Nyquist intuition)](QA-2.1.5-sampling-and-quantization.md)

## 2.2 Image Processing Operations

**Covers:** the basic operations that transform one image into another: sliding-window filters, noise removal, edge finding, shape cleanup, contrast fixes and multi-scale representations.

- [2.2.1 Convolution as a sliding-window operation](QA-2.2.1-convolution-sliding-window.md)
- [2.2.2 Common kernels: Gaussian/box blur, sharpen, edge](QA-2.2.2-common-kernels.md)
- [2.2.3 Noise types (Gaussian, salt-and-pepper) and denoising filters (median, bilateral)](QA-2.2.3-noise-and-denoising.md)
- [2.2.4 Edge detection: Sobel/Prewitt gradients, the Canny algorithm](QA-2.2.4-edge-detection.md)
- [2.2.5 Morphological operations: erosion, dilation, opening, closing](QA-2.2.5-morphological-operations.md)
- [2.2.6 Histogram equalization and contrast stretching](QA-2.2.6-histogram-equalization-contrast-stretching.md)
- [2.2.7 Image pyramids (Gaussian, Laplacian): multi-scale representation](QA-2.2.7-image-pyramids.md)

## 2.3 Feature Detection and Description

**Covers:** how to pick out stable, recognizable points in an image, describe them with numbers, match them across photos, and survive wrong matches.

- [2.3.1 Harris corner detector](QA-2.3.1-harris-corner-detector.md)
- [2.3.2 SIFT: keypoint detection and descriptor](QA-2.3.2-sift.md)
- [2.3.3 Faster alternatives: SURF, ORB, FAST](QA-2.3.3-surf-orb-fast.md)
- [2.3.4 Feature matching: brute-force and FLANN](QA-2.3.4-feature-matching.md)
- [2.3.5 RANSAC for robust outlier rejection](QA-2.3.5-ransac.md)

## 2.4 Geometric Vision

**Covers:** the geometry of how a 3D world becomes a 2D photo, and how to reverse that: camera models, calibration, homographies, epipolar geometry, stereo and structure from motion.

- [2.4.1 Pinhole camera model and projection equations](QA-2.4.1-pinhole-camera-model.md)
- [2.4.2 Intrinsic vs. extrinsic camera parameters](QA-2.4.2-intrinsic-and-extrinsic-parameters.md)
- [2.4.3 Lens distortion and camera calibration (checkerboard method)](QA-2.4.3-lens-distortion-and-calibration.md)
- [2.4.4 Homography estimation and image warping/stitching](QA-2.4.4-homography-warping-stitching.md)
- [2.4.5 Epipolar geometry: fundamental and essential matrices](QA-2.4.5-epipolar-geometry.md)
- [2.4.6 Stereo vision and disparity maps](QA-2.4.6-stereo-vision-and-disparity-maps.md)
- [2.4.7 Structure from Motion: feature tracking, pose, triangulation](QA-2.4.7-structure-from-motion.md)

---

# Chapter 3: Machine Learning Foundations for Vision

**What this chapter contains.** This is the bridge from hand-built vision to learned vision. It explains what it means for a program to learn from labeled examples, how to tell whether it learned something real or only memorized, and how success is measured. It then applies classical learners to images, so the limits of raw-pixel approaches are felt before neural networks appear, and ends with the smallest neural networks (perceptron, MLP) and the pieces they are built from. After the chapter, a reader can set up a fair experiment, read a confusion matrix, and explain why plain classifiers struggle on pictures.

## 3.1 Core ML Concepts

[Study unit index](QA-3.1-core-ml-concepts.md).

**Covers:** the vocabulary and discipline of machine learning: kinds of learning, data splits, overfitting, and the metrics used to judge results.

- [3.1.1 Supervised vs. unsupervised vs. self-supervised learning](QA-3.1.1-learning-paradigms.md)
- [3.1.2 Train/validation/test splits and cross-validation](QA-3.1.2-train-validation-test-and-cross-validation.md)
- [3.1.3 Overfitting, underfitting, regularization intuition](QA-3.1.3-overfitting-underfitting-and-regularization.md)
- [3.1.4 Bias-variance tradeoff](QA-3.1.4-bias-variance-trade-off.md)
- [3.1.5 Evaluation metrics: accuracy, precision, recall, F1, ROC-AUC](QA-3.1.5-evaluation-metrics.md)
- [3.1.6 Reading a confusion matrix](QA-3.1.6-reading-a-confusion-matrix.md)

## 3.2 Classical ML Applied to Images

[Study unit index](QA-3.2-classical-ml-applied-to-images.md).

**Covers:** pre-deep-learning classifiers working on pixels or hand-made features, including the bag-of-visual-words pipeline that dominated image recognition before 2012.

- [3.2.1 k-Nearest Neighbors on raw pixels/features](QA-3.2.1-k-nearest-neighbors.md)
- [3.2.2 Support Vector Machines: kernel trick intuition](QA-3.2.2-support-vector-machines.md)
- [3.2.3 Decision trees and random forests (brief, for context)](QA-3.2.3-decision-trees-and-random-forests.md)
- [3.2.4 Bag-of-visual-words pipeline: clustering descriptors into a histogram](QA-3.2.4-bag-of-visual-words.md)

## 3.3 Neural Network Basics

**Covers:** the building blocks of every neural network: a single neuron, layers of neurons, the nonlinear functions between layers, the losses that define "wrong", and how weights start out.

- 3.3.1 The perceptron and linear classifiers
- 3.3.2 Multilayer perceptrons (MLPs) and universal approximation
- 3.3.3 Activation functions: sigmoid, tanh, ReLU, Leaky ReLU, softmax
- 3.3.4 Loss functions: cross-entropy, MSE, hinge loss
- 3.3.5 Weight initialization strategies

---

# Chapter 4: Convolutional Neural Networks

**What this chapter contains.** The convolutional neural network (CNN) is the architecture that made deep learning the default approach to vision. The chapter starts with the convolution layer itself, including shapes, padding, stride and receptive fields, then walks through the landmark architectures in historical order, so that each design is seen as an answer to the previous design's weakness. It closes with the practical craft of training deep networks well. After the chapter, a reader can compute layer output sizes by hand, explain why ResNet's skip connections matter, and fine-tune a pretrained network on a new dataset.

## 4.1 The Convolution Operation in Neural Nets

**Covers:** how a learned filter slides over feature maps, how the output size is determined, how information is condensed by pooling, and the cheaper convolution variants used in efficient models.

- 4.1.1 Filters/kernels as learned feature detectors
- 4.1.2 Padding types (valid, same) and stride
- 4.1.3 Output size formula
- 4.1.4 Pooling: max, average, global
- 4.1.5 Receptive field growth across layers
- 4.1.6 1x1 convolutions and their role (channel-dimension change)
- 4.1.7 Depthwise separable convolutions (efficiency)

## 4.2 Landmark CNN Architectures

**Covers:** the main CNN designs in chronological order, what problem each one solved, and what it left unsolved.

- 4.2.1 LeNet: the original CNN
- 4.2.2 AlexNet: deep learning's breakout moment
- 4.2.3 VGG: depth via stacked small filters
- 4.2.4 GoogLeNet/Inception: multi-scale filters, 1x1 bottlenecks
- 4.2.5 ResNet: residual/skip connections, why depth became trainable
- 4.2.6 DenseNet: dense connections (brief)
- 4.2.7 MobileNet: efficient convolutions for mobile
- 4.2.8 EfficientNet: compound scaling

## 4.3 Training Deep Networks Well

**Covers:** the techniques that separate a network that trains from one that does not: normalization, regularization, augmentation, transfer learning, learning-rate schedules and optimizer choice.

- 4.3.1 Batch normalization: mechanics and why it helps
- 4.3.2 Dropout and other regularization (weight decay, label smoothing)
- 4.3.3 Data augmentation: flips, crops, color jitter, mixup/cutmix
- 4.3.4 Transfer learning: feature extraction vs. fine-tuning
- 4.3.5 Learning rate schedules: step decay, cosine annealing, warmup
- 4.3.6 Optimizers: SGD+momentum, RMSProp, Adam/AdamW

---

# Chapter 5: Core Computer Vision Tasks

**What this chapter contains.** Here the architectures of Chapter 4 are pointed at the standard jobs of vision: say what is in an image, say where each object is, label every pixel, find body joints, and follow objects through time. For each task the chapter gives the problem definition, the output format, the main model families in the order they were invented, the loss functions, and the evaluation metric. Detection is the longest section because it has changed the most, from region proposals, to anchor boxes, to set prediction with transformers, to the NMS-free real-time detectors of 2026. After the chapter, a reader can choose a model family for a task, build the training pipeline, and compute the metric honestly.

## 5.1 Image Classification

**Covers:** the end-to-end classification pipeline and the three situations that complicate it: several labels per image, very fine class differences, and unbalanced data.

- 5.1.1 End-to-end single-label classification pipeline
- 5.1.2 Multi-label classification (sigmoid + BCE loss)
- 5.1.3 Fine-grained classification challenges
- 5.1.4 Handling class imbalance: weighted loss, oversampling

## 5.2 Object Detection

**Covers:** locating and naming every object with a box, from the first region-proposal methods through one-stage detectors, transformer detectors, end-to-end designs that need no duplicate removal, and detectors that accept text prompts.

- 5.2.1 Sliding window and region proposal concepts
- 5.2.2 R-CNN, Fast R-CNN, Faster R-CNN evolution
- 5.2.3 Region Proposal Networks (RPN)
- 5.2.4 One-stage detectors: YOLO family, SSD
- 5.2.5 Anchor boxes vs. anchor-free detectors (FCOS, CenterNet)
- 5.2.6 IoU (Intersection over Union) as matching/eval metric
- 5.2.7 Non-max suppression (NMS) and soft-NMS
- 5.2.8 mAP (mean Average Precision): how it is actually computed
- 5.2.9  DETR: detection as end-to-end set prediction with transformers
- 5.2.10  Real-time DETR descendants: RT-DETR, D-FINE, DEIM, RF-DETR
- 5.2.11  NMS-free end-to-end detection: consistent dual assignments (YOLOv10) and YOLO26 (DFL removal, ProgLoss, small-target-aware label assignment, MuSGD optimizer)
- 5.2.12  Open-vocabulary and text-prompted detection: Grounding DINO, DINO-X, YOLOE-26

## 5.3 Segmentation

**Covers:** labeling at pixel level: class-per-pixel maps, separating individual objects, combining both, and the overlap-based losses used for training.

- 5.3.1 Semantic segmentation via Fully Convolutional Networks (FCN)
- 5.3.2 Encoder-decoder architectures: U-Net, SegNet
- 5.3.3 Dilated/atrous convolutions (DeepLab family)
- 5.3.4 Instance segmentation: Mask R-CNN
- 5.3.5 Panoptic segmentation: unifying semantic and instance
- 5.3.6 Segmentation losses: Dice loss, IoU loss
- 5.3.7  Concept-prompted segmentation: segmenting every instance matching a text or exemplar prompt (links to 6.4.6, SAM 3)

## 5.4 Pose Estimation

**Covers:** finding body keypoints, how to represent them, and the two ways to handle crowds.

- 5.4.1 Keypoint representation: heatmaps vs. coordinate regression
- 5.4.2 Top-down pose estimation pipelines
- 5.4.3 Bottom-up pose estimation (part affinity fields, OpenPose-style)
- 5.4.4 3D pose estimation (brief intro)

## 5.5 Object Tracking

**Covers:** following objects across video frames: single-object trackers, the tracking-by-detection paradigm, motion prediction and identity assignment.

- 5.5.1 Single Object Tracking: correlation filters, Siamese trackers
- 5.5.2 Multi-Object Tracking: tracking-by-detection paradigm
- 5.5.3 Kalman filter for motion prediction
- 5.5.4 Data association: the Hungarian algorithm
- 5.5.5 SORT and DeepSORT (motion + appearance cues)

## 5.6  Text Recognition and Document Vision

**Covers:** reading text from images, either with a two-stage pipeline (find text regions, then recognize characters) or with a single vision-language model that reads the page directly. This task appears on current model leaderboards as its own category, with dedicated models such as GLM-OCR, alongside general models such as Florence-2.

- 5.6.1  Text detection and text recognition as a two-stage OCR pipeline
- 5.6.2  End-to-end OCR with vision-language models (GLM-OCR as a current example)
- 5.6.3  Multi-task vision-language models that can also read text (Florence-2)

---

# Chapter 6: Vision Transformers and Modern Architectures

**What this chapter contains.** Transformers, built first for language, now sit under most state-of-the-art vision systems. The chapter first teaches attention from scratch, then shows how an image is chopped into patches and fed to a transformer (ViT), then covers the hybrids that bring back convolution's strengths, and finally the foundation models: large networks pretrained once, without labels or with weak labels, and reused for many tasks. The foundation-model section is where the field has moved fastest, so it includes the 2025 and 2026 releases. After the chapter, a reader can explain self-attention with matrices, say when a ViT beats a CNN and when it does not, and choose a pretrained backbone for a new project.

## 6.1 Attention Mechanism Fundamentals

**Covers:** queries, keys and values, how several attention heads work in parallel, how one encoder block is assembled, and how position is injected.

- 6.1.1 Self-attention: queries, keys, values, scaled dot-product
- 6.1.2 Multi-head attention
- 6.1.3 Transformer encoder block: attention + feedforward + residuals
- 6.1.4 Positional encoding schemes

## 6.2 Vision Transformer (ViT)

**Covers:** how an image becomes a token sequence and what that costs in data requirements compared with a CNN.

- 6.2.1 Patch embedding: turning an image into a token sequence
- 6.2.2 Class token and positional embeddings for images
- 6.2.3 ViT vs. CNN: data requirements and inductive-bias tradeoffs

## 6.3 Efficient and Hybrid Architectures

**Covers:** designs that make transformers cheaper on high-resolution images or borrow ideas back from CNNs.

- 6.3.1 Swin Transformer: shifted windowed attention, hierarchical features
- 6.3.2 ConvNeXt: modernizing CNN design with transformer-era choices
- 6.3.3 Hybrid CNN-transformer backbones

## 6.4 Self-Supervised and Foundation Models

**Covers:** learning visual representations without manual labels, aligning images with text, and promptable general-purpose segmentation. This section now includes DINOv3 and SAM 3.

- 6.4.1 Contrastive learning: SimCLR, MoCo (positive/negative pairs)
- 6.4.2 Masked image modeling: MAE
- 6.4.3 CLIP: contrastive image-text pretraining
- 6.4.4 DINO/DINOv2: self-distillation without labels
- 6.4.5 Segment Anything (SAM): promptable segmentation, architecture overview
- 6.4.6  SAM 3: promptable concept segmentation, open-vocabulary detection, segmentation and video tracking from text prompts
- 6.4.7  DINOv3: self-supervised learning at larger scale, dense feature quality, distilling a ViT-7B teacher into smaller ViT-B and ViT-L models, strong results with a frozen backbone
- 6.4.8  Frozen-backbone transfer: training only a light decoder on top of a foundation model for detection, segmentation, depth and 3D tasks

---

# Chapter 7: Generative Models for Vision

**What this chapter contains.** So far models have only described images. This chapter covers models that create them. It follows the historical order: autoencoders that compress, VAEs that make compression probabilistic, GANs that learn by adversarial competition, diffusion models that learn to remove noise step by step, and neural rendering methods that create new views of a scene. Each family is presented with its training objective, its failure modes and the reason the field moved on to the next one. After the chapter, a reader can derive the ELBO, explain why GAN training is unstable, and sketch how a text-to-image diffusion model is wired.

## 7.1 Autoencoders

**Covers:** compressing an image to a small code and rebuilding it, and the probabilistic version that can generate new samples.

- 7.1.1 Vanilla autoencoders: encoder/decoder/bottleneck
- 7.1.2 Variational Autoencoders (VAE): reparameterization trick, ELBO

## 7.2 GANs

**Covers:** the generator versus discriminator game, why it is hard to train, and the architectures that made it work for faces and image translation.

- 7.2.1 Generator/discriminator minimax game
- 7.2.2 Training instabilities: mode collapse, vanishing gradients
- 7.2.3 DCGAN: convolutional GAN architecture
- 7.2.4 StyleGAN: style-based generator, latent space manipulation
- 7.2.5 Conditional GANs: cGAN, pix2pix, CycleGAN

## 7.3 Diffusion Models

**Covers:** the noising process, the learned denoiser, guidance to follow a prompt, and the latent-space design behind Stable Diffusion-style systems.

- 7.3.1 Forward diffusion process (progressive noising)
- 7.3.2 Reverse process and denoising objective
- 7.3.3 U-Net denoiser architecture
- 7.3.4 Classifier-free guidance
- 7.3.5 Latent diffusion (Stable Diffusion-style architecture)
- 7.3.6 Text conditioning via cross-attention

## 7.4 Neural Rendering

**Covers:** representing a whole 3D scene as a learned function or as a cloud of primitives, then rendering it from new viewpoints.

- 7.4.1 NeRF: implicit volumetric scene representation, ray marching
- 7.4.2 3D-aware GANs (brief overview)
- 7.4.3 Gaussian Splatting: modern alternative to NeRF
- 7.4.4  Feed-forward novel view synthesis: predicting Gaussian parameters (opacity, rotation, scale, color) directly from images without per-scene optimization (links to 9.5)

---

# Chapter 8: Video Understanding

**What this chapter contains.** A video adds time to every problem in the earlier chapters. This chapter shows how motion is measured (optical flow), how networks reason over space and time together (3D convolutions, two-stream networks, video transformers), and how segmentation and tracking carry across frames. After the chapter, a reader can pick a frame-sampling strategy, explain why motion cues help action recognition, and describe how a mask is propagated from frame to frame.

## 8.1 Video Representation

**Covers:** how to turn a stream of frames into model input and how to measure pixel motion.

- 8.1.1 Frame sampling strategies
- 8.1.2 Optical flow: Lucas-Kanade and deep flow networks (e.g. RAFT)

## 8.2 Action Recognition

**Covers:** deciding what is happening in a clip, with three generations of architecture.

- 8.2.1 3D CNNs (C3D, I3D): spatiotemporal convolution
- 8.2.2 Two-stream networks: RGB + optical-flow streams
- 8.2.3 Video transformers: TimeSformer, ViViT

## 8.3 Video Object Segmentation and Tracking

**Covers:** following object masks through time.

- 8.3.1 Mask propagation across frames
- 8.3.2 Video instance segmentation
- 8.3.3  Text-prompted video tracking with a unified model (SAM 3, see 6.4.6)

---

# Chapter 9: 3D Computer Vision

**What this chapter contains.** This chapter is about recovering the three-dimensional world from flat pictures. It starts with how 3D data is stored (point clouds, meshes, voxels), moves through the classical reconstruction pipeline (structure from motion, SLAM, multi-view stereo), then covers depth estimation and deep learning on raw 3D points. A new final section covers the 2025 and 2026 shift to feed-forward models that predict geometry and camera poses in a single pass, replacing multi-stage optimization. After the chapter, a reader can explain each stage of a reconstruction pipeline, and can say what a modern feed-forward model replaces and what it does not.

## 9.1 3D Data Representations

**Covers:** the main ways to store a 3D shape and the trade-offs of each.

- 9.1.1 Point clouds: unordered, sparse, permutation issues
- 9.1.2 Meshes: vertices, edges, faces
- 9.1.3 Voxel grids: regular 3D representation and its memory cost
- 9.1.4  Other representations used in feed-forward 3D work: pointmaps, signed distance functions (SDF), occupancy

## 9.2 3D Reconstruction

**Covers:** the classical, optimization-based pipeline that builds a 3D model from many photos or a moving camera.

- 9.2.1 Structure from Motion (SfM): full pipeline
- 9.2.2 Visual SLAM: simultaneous localization and mapping
- 9.2.3 Multi-View Stereo (MVS): dense reconstruction

## 9.3 Depth Estimation

**Covers:** estimating distance per pixel from two views or from one image.

- 9.3.1 Stereo matching and disparity-to-depth conversion
- 9.3.2 Monocular depth estimation with deep learning
- 9.3.3  The Depth Anything family, up to Depth Anything 3: any-number-of-views depth and camera pose from a single plain transformer using a depth-ray representation, trained with a teacher-student scheme

## 9.4 Deep Learning on Point Clouds

**Covers:** networks that consume raw 3D points directly.

- 9.4.1 PointNet: permutation invariance via symmetric functions
- 9.4.2 PointNet++: hierarchical feature learning

## 9.5  Feed-Forward 3D Reconstruction

**Covers:** models that map images straight to 3D geometry in one forward pass, instead of solving an optimization for every new scene. The topic is organized in recent surveys by the 3D representation the network outputs.

- 9.5.1  Why feed-forward: speed and generalization vs. per-scene optimization (SfM, NeRF, 3DGS)
- 9.5.2  Pointmap models: DUSt3R, then VGGT and related models
- 9.5.3  Feed-forward 3D Gaussian Splatting (a Gaussian-parameter prediction head on top of a depth model)
- 9.5.4  Feed-forward models for mesh, SDF and occupancy outputs
- 9.5.5  Benchmarks for pose accuracy, reconstruction accuracy and feed-forward novel view synthesis

---

# Chapter 10: Multimodal and Vision-Language Models

**What this chapter contains.** Vision becomes much more useful when it can be connected to language. The chapter begins with the classic tasks of captioning and visual question answering, then shows how contrastive and encoder-decoder pretraining align images and text, and ends with the multimodal large language model pattern: a vision encoder, a projection layer, and a language model. The current generation of text-promptable vision models, which blur the line between a "vision model" and a "vision-language model", is covered in its own section. After the chapter, a reader can describe how an image reaches a language model's input and how such a system is tuned to follow instructions.

## 10.1 Image Captioning

**Covers:** generating a sentence about an image, from the first CNN-plus-RNN systems to attention-based ones.

- 10.1.1 CNN encoder + RNN/Transformer decoder pipeline
- 10.1.2 Attention-based captioning (Show, Attend and Tell)

## 10.2 Visual Question Answering

**Covers:** answering a free-form question about an image.

- 10.2.1 Fusing visual and textual features
- 10.2.2 Attention for grounding questions in image regions

## 10.3 Vision-Language Pretraining

**Covers:** two pretraining recipes for connecting pictures with words.

- 10.3.1 CLIP-style dual-encoder contrastive pretraining
- 10.3.2 BLIP-style encoder-decoder pretraining

## 10.4 Multimodal LLMs

**Covers:** attaching a vision encoder to a large language model and teaching it to follow instructions about images.

- 10.4.1 Vision encoder + projection layer + LLM pattern (LLaVA-style)
- 10.4.2 Instruction tuning for multimodal models
- 10.4.3  Current open multimodal model families: Qwen3-VL, InternVL3.5, Florence-2

## 10.5  Text-Promptable Vision Models

**Covers:** the merging of vision models and vision-language models. Detection, segmentation and tracking models now accept natural-language prompts directly.

- 10.5.1  Open-vocabulary detection and grounding (Grounding DINO, DINO-X)
- 10.5.2  Prompt-driven segmentation and tracking (SAM 3)
- 10.5.3  Real-time text-prompted detectors for edge devices (YOLOE-26)

---

# Chapter 11: Production, MLOps and Deployment for CV

**What this chapter contains.** A model that scores well in a notebook is only the first half of the work. This chapter covers shrinking models, converting them to portable formats, running them on GPUs, phones and embedded boards, serving them under latency limits, labeling new data, and noticing when accuracy decays after launch. After the chapter, a reader can take a trained detector, make it smaller and faster, deploy it, and watch it in production.

## 11.1 Model Optimization

**Covers:** the three standard ways to make a model smaller or faster.

- 11.1.1 Quantization: post-training vs. quantization-aware, int8
- 11.1.2 Pruning: structured vs. unstructured
- 11.1.3 Knowledge distillation

## 11.2 Edge and Mobile Deployment

**Covers:** exporting a model and running it on the target hardware.

- 11.2.1 ONNX as a model interchange format
- 11.2.2 TensorRT for GPU inference acceleration
- 11.2.3 Mobile inference runtimes (TFLite, Core ML equivalents)
- 11.2.4  Edge GPU boards (NVIDIA Jetson Nano and Orin) as benchmark and deployment targets
- 11.2.5  Why NMS-free, export-friendly detectors simplify edge deployment (quantization stability, no custom post-processing, predictable latency)

## 11.3 Serving, Monitoring and Data Pipelines

**Covers:** the operational side: how requests are served, how data is labeled, and how model quality is watched after release.

- 11.3.1 Model serving patterns: batching, latency/throughput tradeoffs
- 11.3.2 Data labeling and annotation tooling
- 11.3.3 Monitoring for data drift and model degradation in production
- 11.3.4  Foundation-model-assisted annotation (using promptable models such as SAM 3 to speed up dataset creation)

---

# Chapter 12: Specialization Tracks

**What this chapter contains.** Once the core is solid, the reader chooses a domain. Each track below is a separate area with its own data, constraints and models. It is a menu of directions, not a list of required chapters. Each entry is kept as it was in the earlier roadmap, and each can be expanded into its own detailed sub-roadmap on request.

- 12.1 Medical imaging (segmentation, classification under label scarcity)
- 12.2 Autonomous driving perception (multi-sensor fusion, real-time detection)
- 12.3 AR/VR and 3D vision (SLAM, neural rendering)
- 12.4 Surveillance and security (re-identification, anomaly detection)
- 12.5 Robotics vision (grasping, visual servoing)

---

# Appendix A: Datasets and Benchmarks 

**What this appendix contains.** The benchmarks that appear in current model comparisons, and what each one measures. Learn to read a leaderboard critically: some benchmarks are saturated, and real-world benchmarks often rank models differently from academic ones.

- A.1 ImageNet-1K for classification, and what it means that the benchmark is described as saturated, with attention moving to robustness variants
- A.2 COCO for detection, instance and panoptic segmentation, and keypoints
- A.3 LVIS for large-vocabulary and zero-shot detection
- A.4 RF100-VL as a real-world, multi-domain detection and segmentation benchmark
- A.5 ADE20K for semantic segmentation
- A.6 Benchmarks for multi-view geometry: pose accuracy, reconstruction accuracy, feed-forward novel view synthesis

---

# Appendix B: Candidate Topics Awaiting Your Decision

These were NOT researched in this session. They come from general knowledge of what vision courses and textbooks usually include, and none of them is in the chapters above. Tell me which to add and I will research each one before writing it in.

- Face detection, recognition and verification
- Image restoration: denoising, deblurring, super-resolution, inpainting
- Anomaly and defect detection as a dedicated topic (currently only named as an application in Chapter 12.4)
- Explainability for vision models (saliency maps, Grad-CAM)
- Adversarial robustness and distribution shift
- Active learning and data-efficient training (few-shot, semi-supervised)
- Fairness, privacy and ethics in vision systems
- Remote sensing and satellite imagery
- Hyperspectral, thermal, event-camera and LiDAR sensing
- Image retrieval and visual place recognition

---

## Sources

- Roboflow, "Best Computer Vision Models in 2026" and "10 Best Open Source Computer Vision Models in 2026" (model landscape: RF-DETR, YOLO26, SAM 3, DINOv3, Florence-2, Depth Anything 3, GLM-OCR)
- Meta AI and arXiv 2508.10104, "DINOv3" (frozen-backbone results, distillation of ViT-7B)
- arXiv 2606.03748 and arXiv 2601.12882, YOLO26 papers (NMS-free design, DFL removal, ProgLoss, STAL, MuSGD, YOLOE-26; released January 2026)
- arXiv 2511.10647, "Depth Anything 3: Recovering the Visual Space from Any Views" (ICLR 2026), and arXiv 2507.14501 and 2604.14025, surveys of feed-forward 3D reconstruction

Verified on: 2026-12-10