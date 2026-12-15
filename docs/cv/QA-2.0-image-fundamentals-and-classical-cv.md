# 2.0 Chapter 2: Image Fundamentals and Classical Computer Vision

A warehouse team photographs every parcel label with a phone. The photos are uploaded, shrunk to thumbnails, and a program tries to read the barcode and find the label's corners so it can be straightened. Within a week the team has three complaints: thumbnails look squashed, the barcode reader fails on photos taken in dim light, and the "crop the label" step cuts out the wrong region.

None of these needs a neural network. Each is a question about what an image actually *is* as data, what simple operations do to it, and how to find reliable structure in it. This chapter follows that parcel-label problem from the raw pixels to the camera geometry behind them.

Before neural networks took over, vision was assembled from hand-designed steps: blur the image, find edges, locate corners, match them between photos, and recover geometry from the matches. Many production systems still use these steps for preprocessing and calibration. Every deep-learning idea in later chapters (convolution, multi-scale features, keypoints, camera models) has its roots here.

By the end of the chapter you will be able to load an image, clean it, extract features, match two views, and calibrate a camera.

## The route through the chapter

```text
  2.1 What is an image?      grid of numbers, color, files
          |
          v
  2.2 Clean and reshape it   filters, edges, contrast
          |
          v
  2.3 Find stable points     corners, descriptors, matching
          |
          v
  2.4 Recover geometry       cameras, homography, stereo
```

Each stage answers the next stage's question. You cannot filter an image sensibly until you know what its numbers mean (2.1). You cannot detect corners until you can suppress noise and measure gradients (2.2). You cannot calibrate a camera until you can find the same point in two photos (2.3).

## 2.1 Digital Image Representation

What an image is as data: pixel grids, number ranges, color models, file formats, and what is lost when the real world is sampled and stored. The squashed thumbnails live here.

- 2.1.1 Pixels, resolution, aspect ratio
- 2.1.2 Bit depth and dynamic range
- 2.1.3 Color spaces: RGB, grayscale, HSV, YCbCr and when each is used
- 2.1.4 Image formats and compression basics (lossy vs. lossless)
- 2.1.5 Sampling and quantization (Nyquist intuition)

## 2.2 Image Processing Operations

The basic operations that transform one image into another: sliding-window filters, noise removal, edge finding, shape cleanup, contrast fixes and multi-scale representations. The dim-light barcode failures live here.

- 2.2.1 Convolution as a sliding-window operation
- 2.2.2 Common kernels: Gaussian/box blur, sharpen, edge
- 2.2.3 Noise types (Gaussian, salt-and-pepper) and denoising filters (median, bilateral)
- 2.2.4 Edge detection: Sobel/Prewitt gradients, the Canny algorithm
- 2.2.5 Morphological operations: erosion, dilation, opening, closing
- 2.2.6 Histogram equalization and contrast stretching
- 2.2.7 Image pyramids (Gaussian, Laplacian): multi-scale representation

## 2.3 Feature Detection and Description

How to pick out stable, recognizable points in an image, describe them with numbers, match them across photos, and survive wrong matches. Finding the label's corners lives here.

- 2.3.1 Harris corner detector
- 2.3.2 SIFT: keypoint detection and descriptor
- 2.3.3 Faster alternatives: SURF, ORB, FAST
- 2.3.4 Feature matching: brute-force and FLANN
- 2.3.5 RANSAC for robust outlier rejection

## 2.4 Geometric Vision

The geometry of how a 3D world becomes a 2D photo, and how to reverse that: camera models, calibration, homographies, epipolar geometry, stereo and structure from motion. Straightening a tilted label, and measuring how far away it is, live here.

- 2.4.1 Pinhole camera model and projection equations
- 2.4.2 Intrinsic vs. extrinsic camera parameters
- 2.4.3 Lens distortion and camera calibration (checkerboard method)
- 2.4.4 Homography estimation and image warping/stitching
- 2.4.5 Epipolar geometry: fundamental and essential matrices
- 2.4.6 Stereo vision and disparity maps
- 2.4.7 Structure from Motion: feature tracking, pose, triangulation

## Pages written so far

Each subtopic has its own page. Links appear here as the pages are written.

- [2.1.1 Pixels, resolution, aspect ratio](QA-2.1.1-pixels-resolution-aspect-ratio.md)
- [2.1.2 Bit depth and dynamic range](QA-2.1.2-bit-depth-and-dynamic-range.md)
- [2.1.3 Color spaces: RGB, grayscale, HSV, YCbCr and when each is used](QA-2.1.3-color-spaces.md)
- [2.1.4 Image formats and compression basics (lossy vs. lossless)](QA-2.1.4-image-formats-and-compression.md)
- [2.1.5 Sampling and quantization (Nyquist intuition)](QA-2.1.5-sampling-and-quantization.md)
- [2.2.1 Convolution as a sliding-window operation](QA-2.2.1-convolution-sliding-window.md)
- [2.2.2 Common kernels: Gaussian/box blur, sharpen, edge](QA-2.2.2-common-kernels.md)
- [2.2.3 Noise types (Gaussian, salt-and-pepper) and denoising filters (median, bilateral)](QA-2.2.3-noise-and-denoising.md)
- [2.2.4 Edge detection: Sobel/Prewitt gradients, the Canny algorithm](QA-2.2.4-edge-detection.md)
- [2.2.5 Morphological operations: erosion, dilation, opening, closing](QA-2.2.5-morphological-operations.md)
- [2.2.6 Histogram equalization and contrast stretching](QA-2.2.6-histogram-equalization-contrast-stretching.md)
- [2.2.7 Image pyramids (Gaussian, Laplacian): multi-scale representation](QA-2.2.7-image-pyramids.md)
- [2.3.1 Harris corner detector](QA-2.3.1-harris-corner-detector.md)
- [2.3.2 SIFT: keypoint detection and descriptor](QA-2.3.2-sift.md)
- [2.3.3 Faster alternatives: SURF, ORB, FAST](QA-2.3.3-surf-orb-fast.md)
- [2.3.4 Feature matching: brute-force and FLANN](QA-2.3.4-feature-matching.md)
- [2.3.5 RANSAC for robust outlier rejection](QA-2.3.5-ransac.md)
- [2.4.1 Pinhole camera model and projection equations](QA-2.4.1-pinhole-camera-model.md)
- [2.4.2 Intrinsic vs. extrinsic camera parameters](QA-2.4.2-intrinsic-and-extrinsic-parameters.md)
- [2.4.3 Lens distortion and camera calibration (checkerboard method)](QA-2.4.3-lens-distortion-and-calibration.md)
- [2.4.4 Homography estimation and image warping/stitching](QA-2.4.4-homography-warping-stitching.md)
- [2.4.5 Epipolar geometry: fundamental and essential matrices](QA-2.4.5-epipolar-geometry.md)
- [2.4.6 Stereo vision and disparity maps](QA-2.4.6-stereo-vision-and-disparity-maps.md)
- [2.4.7 Structure from Motion: feature tracking, pose, triangulation](QA-2.4.7-structure-from-motion.md)

Classical vision is a chain, not a menu: every step makes a promise about its output that the next step quietly depends on. Learning the chain in order is what lets you find the broken link when a photo goes wrong.
