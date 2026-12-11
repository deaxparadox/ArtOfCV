# 2.3.3 Faster Alternatives: SURF, ORB, FAST

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.3 Feature Detection and Description. It takes the SIFT pipeline of [2.3.2](QA-2.3.2-sift.md) as the benchmark to beat and reuses the corner idea of [2.3.1](QA-2.3.1-harris-corner-detector.md) and the pyramid of [2.2.7](QA-2.2.7-image-pyramids.md).

SIFT works, and the page before this one showed that. It is also expensive. The dock's handheld scanners must process a video stream, which at 30 frames a second leaves about 33 milliseconds for *everything* in a frame, and on the machine used for this page OpenCV's SIFT alone takes about 46 ms on a 640 x 480 image. Each descriptor is 128 floating-point numbers, 512 bytes, and the scanner has to keep thousands of them for every label it has seen. Where does the cost come from, and which parts can be changed without ruining the result?

There are four places. Detecting the keypoints (a full scale space of blurred images). Giving each a scale and orientation. Computing the 128-number descriptor. And comparing descriptors, which costs more the longer they are. Three methods, each famous for attacking some of these, are the subject of this page: FAST for detection, ORB for a cheap but rotation- and scale-aware description, and SURF for a different route to a fast scale space.

## 2.3.3.1 FAST: asking one cheap question about a ring of pixels

Harris (2.3.1) computes gradients, products and a Gaussian window for every pixel. Is there a quicker way to decide that a pixel looks like a corner? Think about what a corner looks like from the pixel's own point of view: stand at the pixel and look at a small ring around you. At a corner, a long unbroken stretch of that ring is clearly brighter than you are, or clearly darker, because you are standing at the tip of a wedge. On a straight edge, only half the ring differs; in a flat area, none.

That is the **FAST** detector (Features from Accelerated Segment Test) of Rosten and Drummond. Take the 16 pixels on a circle of radius 3 around the candidate `p`, numbered clockwise from the top:

```text
        .  .  16  1  2  .  .
        .  15  .  .  .  3  .
        14  .  .  .  .  .  4
        13  .  .  p  .  .  5
        12  .  .  .  .  .  6
        .  11  .  .  .  7  .
        .  .  10  9  8  .  .
```

Fix a threshold `t`. Pixel `p` is a corner if `n` contiguous ring pixels (counting around, so 16 is next to 1) are all brighter than `p + t`, or all darker than `p - t`. The paper uses `n = 12`; versions with `n = 9` are also common, and we use 9. The speed trick is that most pixels can be rejected by looking at just four ring pixels, those numbered 1, 5, 9 and 13, the compass points. Any `n` contiguous pixels of a 16-pixel ring contain at least `n // 4` of those four (they are four apart), so for `n = 12` a corner must have at least three compass pixels that are all brighter or all darker, and for `n = 9` at least two. Pixels that fail never reach the full check.

```python
CIRCLE = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
          (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]   # (dx, dy)

def fast_corners(img, t=20, n=9, nms=True, stats=None):
    H, W = img.shape
    c = img[3:H - 3, 3:W - 3]
    ring = np.stack([img[3 + dy:H - 3 + dy, 3 + dx:W - 3 + dx] for dx, dy in CIRCLE])
    bright, dark = ring > c + t, ring < c - t
    def has_arc(flags):
        return np.logical_and.reduce([np.roll(flags, -k, axis=0) for k in range(n)]).any(axis=0)
    corner = has_arc(bright) | has_arc(dark)
    score = np.maximum(np.where(bright, ring - c - t, 0).sum(0), np.where(dark, c - t - ring, 0).sum(0))
    score = np.where(corner, score, 0)
    if nms:
        p = np.pad(score, 1)
        peak = np.max([p[1 + dy:1 + dy + score.shape[0], 1 + dx:1 + dx + score.shape[1]]
                       for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
        corner &= score >= peak
    ys, xs = np.nonzero(corner)
    return np.stack([xs + 3, ys + 3, score[ys, xs]], axis=1)
```

(The `stats` argument, left out of the excerpt, counts how many pixels pass the compass test.) `ring` stacks the 16 shifted copies of the image, so `ring[k]` holds, for every pixel, the value of its k-th circle neighbor. `bright` and `dark` are boolean maps of which ring pixels pass the threshold. `np.roll(flags, -k, axis=0)` turns the ring around by `k` positions, and ANDing `n` of those turned copies is true exactly where `n` consecutive ring pixels are all set, starting from some position; `.any(axis=0)` asks whether such a start exists. This vectorized version does not skip work as the real compass test does, but computes the same answer. The `score` follows the paper's idea: a corner's strength is how far beyond the threshold the brighter (or darker) pixels exceed it, summed, and non-maximum suppression keeps a corner only if its score is at least that of its eight neighbors, as in 2.2.4.

On the 300 x 400 test scene (pixel values as 8-bit integers):

```text
FAST-12 quick compass test lets through 0.3% of pixels; 170 corners remain
FAST-9: 2135 raw corners, 533 after non-maximum suppression
```

The compass test discards 99.7% of the pixels before any ring comparison. That figure belongs to this scene, which is mostly flat gray with a few shapes; a busy natural photograph passes more. Without suppression, corners come in clumps of adjacent pixels (2,135 here); suppression thins them to 533. Compared with OpenCV's `FastFeatureDetector` (threshold 20, no suppression, the 9-of-16 type), the set of corners is identical: 2,135 each, with the same positions. The comparison matters only with 8-bit input; on floating-point pixel values with fractions, the two disagree at a few points because OpenCV works on the integer-truncated image, a detail to remember when comparing implementations.

How much faster is the real thing? In OpenCV on a 640 x 480 image, medians of 15 runs on this machine:

```text
640x480 image, median ms: FAST 0.3, Harris response 3.2, ORB 3.7, SIFT 45.6
```

FAST takes 0.3 ms, about a tenth of the time of `cv2.cornerHarris` (3.2 ms, which only computes the response map without even picking the corners), and a hundred and fifty times less than SIFT (these are one machine's numbers and will move with hardware and OpenCV version). FAST also has costs. It finds only positions: no scale, no orientation, no descriptor. And the threshold `t` is absolute, so noise or contrast changes shift what it finds.

## 2.3.3.2 BRIEF: a description made of yes-or-no questions

The next target is the descriptor. SIFT's 128 floats come from gradient histograms. Calonder and colleagues asked how much of that is needed, and answered with **BRIEF** (Binary Robust Independent Elementary Features): pick a fixed set of pairs of positions in the patch around the keypoint, and for each pair record one bit, whether the first pixel is darker than the second. The paper reports that as few as 256 bits, even 128, often suffice, and that the patch is smoothed first, since single pixels are noisy.

Which pairs? The same pairs are used for every keypoint, so descriptors are comparable. The paper tried several layouts and found that pairs drawn from an isotropic Gaussian centered on the patch, with a spread of one fifth of the patch size, did best; we use a 31 x 31 patch and draw 256 pairs that way, clipped to the patch.

```python
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
PAIRS = np.clip(np.random.default_rng(1).normal(0, 31 / 5, (256, 4)).round(), -15, 15).astype(int)

def brief(smooth, x, y, theta=0.0):
    c, s = np.cos(theta), np.sin(theta)
    x1 = x + np.rint(c * PAIRS[:, 0] - s * PAIRS[:, 1]).astype(int)
    y1 = y + np.rint(s * PAIRS[:, 0] + c * PAIRS[:, 1]).astype(int)
    x2 = x + np.rint(c * PAIRS[:, 2] - s * PAIRS[:, 3]).astype(int)
    y2 = y + np.rint(s * PAIRS[:, 2] + c * PAIRS[:, 3]).astype(int)
    return np.packbits(smooth[y1, x1] < smooth[y2, x2])
```

Each row of `PAIRS` is `(x1, y1, x2, y2)`, offsets of two sample points from the keypoint. With `theta = 0` the offsets are used as they are; the rotation terms are for the next section. `smooth` is the image blurred by a Gaussian (a spread of 2 here), and `smooth[y1, x1] < smooth[y2, x2]` makes all 256 comparisons at once. `np.packbits` squeezes 256 booleans into 32 bytes, one sixteenth of the 512 bytes of a SIFT descriptor.

Comparing two such descriptors needs no floating-point arithmetic. The distance is the **Hamming distance**, the number of bits in which they differ: XOR the two bit strings (the result has a 1 wherever they differ) and count the 1s. The count comes from a 256-entry table of bit counts, `POP`:

```python
def hamming_match(dA, dB, ratio=0.8):
    d = POP[dA[:, None, :] ^ dB[None, :, :]].sum(-1)
    idx = np.argsort(d, axis=1)[:, :2]
    return [(i, j) for i, (j, k) in enumerate(idx) if d[i, j] < ratio * d[i, k]]
```

`dA[:, None, :] ^ dB[None, :, :]` XORs every pair of 32-byte descriptors, `POP[...]` replaces each byte by its number of set bits, and `.sum(-1)` adds up the 32 bytes. The rest is the ratio test of 2.3.2. Does this make matching faster? In OpenCV's brute-force matcher, 1,000 against 1,000 descriptors took 1.8 ms with Hamming distance on 32 bytes and 3.2 ms with L2 on 128 floats: faster, but by less than two, since OpenCV's float path is itself heavily optimized. The larger gain is in memory, 16 times less, which matters when you store thousands of descriptors per label.

BRIEF has a weakness its authors state: it provides no rotation invariance. Matching FAST corners described by BRIEF on our scene, with the second view unrotated and then rotated by 25 degrees:

```text
scale 1.0, rotation  0 deg: FAST+BRIEF 221 matches, 221 correct | ORB-lite 1064 matches, 1064 correct
scale 1.0, rotation 25 deg: FAST+BRIEF  32 matches,   5 correct | ORB-lite 714 matches, 706 correct
scale 0.6, rotation 25 deg: FAST+BRIEF  33 matches,   7 correct | ORB-lite 459 matches, 420 correct
```

(The right-hand columns are the next section.) Without a view change BRIEF is perfect (221 of 221). With rotation, only a handful of matches survive and few of those are right. That is the same collapse we saw for raw patches in 2.3.2, for the same reason: the pairs stay fixed while the picture turns.

## 2.3.3.3 ORB: giving BRIEF a direction and a size

**ORB** (Oriented FAST and Rotated BRIEF) by Rublee and colleagues combines these two cheap parts and repairs their gaps. I could not retrieve the ORB paper for this page, so the recipe below follows the descriptions in OpenCV's documentation and the standard definitions; the orientation formula in particular is stated from memory of the paper [Unverified: the original text was not read]. Three additions:

**Scale** comes from a pyramid (2.2.7), not a scale space: FAST runs on each of several progressively smaller copies, with a ratio `scaleFactor` between levels, and a keypoint found at a coarse level is a larger feature. OpenCV exposes this as `scaleFactor` and `nlevels` and, per its documentation, ranks the features with the Harris score of 2.3.1 to keep the best `nfeatures`. Our version uses 6 levels with a ratio of 1.2.

**Orientation** comes from the **intensity centroid**. Compute the brightness-weighted average position of a circular patch, relative to its center: `m10 = sum of x * I` and `m01 = sum of y * I` over the patch. The angle `atan2(m01, m10)` points from the center toward the brighter side of the patch. When the image rotates, the bright side rotates with it, so the angle turns by the same amount, like the gradient-histogram peak of SIFT but far cheaper:

```python
def centroid_angle(img, x, y, radius=15):
    ys, xs = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    inside = xs ** 2 + ys ** 2 <= radius ** 2
    patch = img[y - radius:y + radius + 1, x - radius:x + radius + 1] * inside
    return np.arctan2((ys * patch).sum(), (xs * patch).sum())
```

**Steered BRIEF** applies that angle to the sampling pairs: the `theta` argument of `brief` above rotates every pair offset before sampling (`x1 = x + c*x_offset - s*y_offset`, and similarly for the other coordinates), so the 256 questions are asked in a frame attached to the keypoint, like SIFT's descriptor frame. The ORB authors also *learn* a better set of pairs, with less correlation between bits; we skip that and keep the random Gaussian pairs, so our version is called ORB-lite here. The assembly:

```python
def orb_lite(img, levels=6, factor=1.2, per_level=250, oriented=True):
    kps, descs = [], []
    base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    for lev in range(levels):
        f = factor ** lev
        size = (round(img.shape[1] / f), round(img.shape[0] / f))
        L = np.asarray(base.resize(size, Image.BILINEAR)).astype(float) if lev else img.astype(float)
        smooth = gaussian_blur(L, 2.0)
        pts = fast_corners(L)
        pts = pts[np.argsort(-pts[:, 2])][:per_level]
        for x, y, _ in pts.astype(int):
            if 23 <= x < L.shape[1] - 23 and 23 <= y < L.shape[0] - 23:
                th = centroid_angle(L, x, y) if oriented else 0.0
                kps.append((x * f, y * f, f, th))
                descs.append(brief(smooth, x, y, th))
    return np.array(kps), np.array(descs)
```

For each pyramid level, it shrinks the image by `f`, runs FAST, keeps the 250 strongest corners, measures each one's angle and describes it. The border test of 23 pixels leaves room for the 15-pixel pairs even after rotation (a pair at (15, 15) reaches 21 pixels from the center when turned). Coordinates are multiplied back by `f` to express them in the original image, and `f` is stored as the keypoint's scale. The results are the right-hand columns of the table above: with a 25-degree rotation, ORB-lite keeps 706 correct of 714 matches (99%), and with rotation plus shrinking to 60%, 420 of 459 (91.5%), where plain BRIEF had 5 of 32 and 7 of 33. "Correct" here means within 3 pixels or 3 times the keypoint's scale of the true position, a rule looser than SIFT's, so the counts on this page should not be compared directly with those of 2.3.2. As an outside reference, OpenCV's own ORB on the 60%-size rotated scene returns 220 matches of which 213 (97%) are correct.

The price of using the pyramid for scale is coarseness: levels differ by a factor of 1.2, so the scale is known to about that precision, and an object that falls between levels is matched only approximately. And a FAST corner is not a blob, so unlike SIFT, ORB has no notion of "the" characteristic scale of a feature beyond which pyramid level detected it most strongly.

## 2.3.3.4 SURF: making the scale space itself cheap

The other idea for speed attacks SIFT's most expensive step: blurring the image with large Gaussians. Bay, Tuytelaars and Van Gool's **SURF** (Speeded-Up Robust Features) rests on a data structure, the **integral image**. Each entry holds the sum of all pixels above and to the left of it. After one pass to build it, the sum of the pixels in *any* axis-aligned rectangle takes four lookups, whatever the rectangle's size. A 4 x 4 image makes it concrete:

```text
image:      integral image (with a zero row and column):
 1  2  3  4      0   0   0   0    0
 5  6  7  8      0   1   3   6   10
 9 10 11 12      0   6  14  24   36
13 14 15 16      0  15  33  54   78
                 0  28  60  96  136
```

The sum of the central 2 x 2 block (6, 7, 10, 11) is `ii[3,3] - ii[1,3] - ii[3,1] + ii[1,1] = 54 - 6 - 15 + 1 = 34`, the same as adding them directly. In code:

```python
def integral(img):
    ii = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    ii[1:, 1:] = img.cumsum(0).cumsum(1)
    return ii

def box_sum(ii, y0, x0, y1, x1):
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
```

The second idea is to replace the Gaussian second derivatives with box filters, so that every filtering step becomes a few box sums. The paper's 9 x 9 filters approximate Gaussian second derivatives with `sigma = 1.2`: for the horizontal direction, three side-by-side lobes of width 3 and height 5 with weights +1, -2, +1. The vertical one is its transpose, and the mixed one is four 3 x 3 lobes of alternating sign. The detector's response is the determinant of the approximate Hessian, `Dxx * Dyy - (0.9 * Dxy)^2`, where the factor 0.9 balances the approximation (a ratio the authors compute as 0.912). My implementation of the `Dxx` filter as the sum of three box sums:

```python
def box_dxx(ii, y, x, lobe):
    top, left = y - (lobe - 1), x - (3 * lobe) // 2
    return (box_sum(ii, top, left, top + 2 * lobe - 1, left + lobe)
            - 2 * box_sum(ii, top, left + lobe, top + 2 * lobe - 1, left + 2 * lobe)
            + box_sum(ii, top, left + 2 * lobe, top + 2 * lobe - 1, left + 3 * lobe))
```

It uses three box sums of four lookups each, 12 lookups, and the script verifies it equals the explicit 5 x 9 kernel applied directly. The consequence is the heart of SURF: a bigger filter costs the same as a smaller one. SURF builds its scale space by growing the filter (9 x 9, 15 x 15, 21 x 21, 27 x 27, ...) instead of shrinking the image, with no repeated blurring:

```text
lobe  filter   box lookups  multiply-adds for a dense kernel
   3   9x9      12           81
   5  15x15     12           225
   7  21x21     12           441
   9  27x27     12           729
```

How good an imitation is the box filter? Two measurements on our scene. As kernels, the 9 x 9 box filter and the sampled Gaussian second derivative have a cosine similarity of 0.71, rough. But what matters is the response to images, and filtering the test scene with both gives responses that correlate at 0.91:

```text
9x9 box filter vs Gaussian second derivative (sigma 1.2): kernel similarity 0.71
responses on the test scene, box versus Gaussian: correlation 0.91
```

The rest of SURF follows the same spirit. The orientation is found from Haar wavelet responses (differences of box sums) in a circular neighborhood of radius 6s, where s is the keypoint's scale, with the dominant direction taken from a sliding window covering an angle of pi/3. The descriptor splits a window of size 20s into 4 x 4 sub-regions, computes Haar responses at 5 x 5 points in each, and summarizes them in 64 numbers, half the length of SIFT's. I have not implemented the orientation and descriptor stages, so this page offers no timing or matching results for SURF. Nor can I run the library version here: asked to create a SURF detector, this build of OpenCV answers

```text
OpenCV SURF constructor says: This algorithm is patented and is excluded in this configuration
```

That message is OpenCV's own, and I report it as such, without verifying anything about the patent. If you need SURF you should check the licensing terms and the build options for your own situation.

## 2.3.3.5 Choosing

| Method | Detector | Descriptor | Handles rotation and scale | Measured here |
|---|---|---|---|---|
| FAST alone | ring test | none | no | 0.3 ms per 640 x 480 frame |
| ORB | FAST on a pyramid | 256 bits, 32 bytes | yes, scale to the level spacing | 3.7 ms |
| SIFT | extrema of a scale space | 128 floats, 512 bytes | yes, continuous scale | 45.6 ms |
| SURF | box-filter Hessian | 64 floats (per the paper) | yes | not run (see above) |

If throughput and memory dominate, as on the handheld scanner, ORB is the natural starting point, with about a twelfth of SIFT's detection-and-description time on this machine, descriptors 16 times smaller, and good matching on the test scene. If the viewpoint or scale change is large or the features are few and precious, SIFT's finer scale handling is worth its cost. A test on your own images, not this synthetic scene, is the right basis for the final decision.

## 2.3.3.6 The complete reference implementation

This script needs NumPy and Pillow; the OpenCV comparison lines run only if `cv2` is installed. It was run with Python 3.13.11, NumPy 2.3.5, Pillow 12.2.0 and OpenCV 4.10.0, and ended with `all checks passed`. The timing lines change from run to run and are not asserted.

```python
import time
import numpy as np
from PIL import Image

# ======================= test scene and transformed copy (as in 2.3.2) =======================
def make_scene(seed=5, H=300, W=400):
    rng = np.random.default_rng(seed)
    img = 120 + 40 * np.arange(W)[None, :] / W * np.ones((H, 1))
    for _ in range(90):
        h, w = rng.integers(10, 60, 2)
        y, x = rng.integers(0, H - h), rng.integers(0, W - w)
        img[y:y + h, x:x + w] = rng.integers(30, 231)
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(25):
        cy, cx, r = rng.integers(20, H - 20), rng.integers(20, W - 20), rng.integers(6, 25)
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = rng.integers(30, 231)
    return np.clip(img, 0, 255)

def transform(img, scale, deg, fill, noise=2.0, seed=0):
    """Shrink, rotate (canvas expands), add noise. Returns the image and a map from old (x, y) to new."""
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w = img.shape
    small = im.resize((round(w * scale), round(h * scale)), Image.BOX) if scale < 1 else im
    rot = small.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=int(fill))
    (sw, sh), (rw, rh), a = small.size, rot.size, np.radians(deg)
    def to_new(x, y):
        dx = x * scale + 0.5 * scale - 0.5 - (sw - 1) / 2
        dy = y * scale + 0.5 * scale - 0.5 - (sh - 1) / 2
        return dx * np.cos(a) + dy * np.sin(a) + (rw - 1) / 2, -dx * np.sin(a) + dy * np.cos(a) + (rh - 1) / 2
    return np.asarray(rot).astype(float) + np.random.default_rng(seed).normal(0, noise, (rh, rw)), to_new

def gaussian_blur(a, sigma):
    r = max(1, int(np.ceil(4 * sigma)))
    x = np.arange(-r, r + 1)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    H, W = a.shape
    p = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    a = sum(g[j] * p[:, j:j + W] for j in range(2 * r + 1))
    p = np.pad(a, ((r, r), (0, 0)), mode="reflect")
    return sum(g[i] * p[i:i + H, :] for i in range(2 * r + 1))

# ======================= FAST =======================
CIRCLE = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
          (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]   # (dx, dy), clockwise from the top

def fast_corners(img, t=20, n=9, nms=True, stats=None):
    """A pixel is a corner if n contiguous pixels of the 16-pixel circle are all brighter than
    centre + t or all darker than centre - t."""
    H, W = img.shape
    c = img[3:H - 3, 3:W - 3]
    ring = np.stack([img[3 + dy:H - 3 + dy, 3 + dx:W - 3 + dx] for dx, dy in CIRCLE])
    bright, dark = ring > c + t, ring < c - t
    if stats is not None:                                       # how many pixels survive the quick compass test
        compass = [0, 4, 8, 12]
        need = n // 4                                          # n contiguous circle pixels must cover this many compass points
        quick = (bright[compass].sum(0) >= need) | (dark[compass].sum(0) >= need)
        stats["quick"], stats["pixels"] = int(quick.sum()), quick.size
    def has_arc(flags):
        return np.logical_and.reduce([np.roll(flags, -k, axis=0) for k in range(n)]).any(axis=0)
    corner = has_arc(bright) | has_arc(dark)
    score = np.maximum(np.where(bright, ring - c - t, 0).sum(0), np.where(dark, c - t - ring, 0).sum(0))
    score = np.where(corner, score, 0)
    if nms:
        p = np.pad(score, 1)
        peak = np.max([p[1 + dy:1 + dy + score.shape[0], 1 + dx:1 + dx + score.shape[1]]
                       for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
        corner &= score >= peak
    ys, xs = np.nonzero(corner)
    return np.stack([xs + 3, ys + 3, score[ys, xs]], axis=1)    # x, y, strength

# ======================= BRIEF / ORB =======================
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
PAIRS = np.clip(np.random.default_rng(1).normal(0, 31 / 5, (256, 4)).round(), -15, 15).astype(int)   # x1, y1, x2, y2

def brief(smooth, x, y, theta=0.0):
    """256 bits: is the pixel at point 1 darker than at point 2? Pairs are turned by theta."""
    c, s = np.cos(theta), np.sin(theta)
    x1 = x + np.rint(c * PAIRS[:, 0] - s * PAIRS[:, 1]).astype(int)
    y1 = y + np.rint(s * PAIRS[:, 0] + c * PAIRS[:, 1]).astype(int)
    x2 = x + np.rint(c * PAIRS[:, 2] - s * PAIRS[:, 3]).astype(int)
    y2 = y + np.rint(s * PAIRS[:, 2] + c * PAIRS[:, 3]).astype(int)
    return np.packbits(smooth[y1, x1] < smooth[y2, x2])         # 32 bytes

def centroid_angle(img, x, y, radius=15):
    """Direction from the patch centre to its intensity centroid."""
    ys, xs = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    inside = xs ** 2 + ys ** 2 <= radius ** 2
    patch = img[y - radius:y + radius + 1, x - radius:x + radius + 1] * inside
    return np.arctan2((ys * patch).sum(), (xs * patch).sum())   # atan2(m01, m10)

def orb_lite(img, levels=6, factor=1.2, per_level=250, oriented=True):
    """FAST on an image pyramid, intensity-centroid orientation, steered BRIEF."""
    kps, descs = [], []
    base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    for lev in range(levels):
        f = factor ** lev
        size = (round(img.shape[1] / f), round(img.shape[0] / f))
        L = np.asarray(base.resize(size, Image.BILINEAR)).astype(float) if lev else img.astype(float)
        smooth = gaussian_blur(L, 2.0)
        pts = fast_corners(L)
        pts = pts[np.argsort(-pts[:, 2])][:per_level]
        for x, y, _ in pts.astype(int):
            if 23 <= x < L.shape[1] - 23 and 23 <= y < L.shape[0] - 23:     # room for the rotated pattern
                th = centroid_angle(L, x, y) if oriented else 0.0
                kps.append((x * f, y * f, f, th))
                descs.append(brief(smooth, x, y, th))
    return np.array(kps), np.array(descs)

def hamming_match(dA, dB, ratio=0.8):
    d = POP[dA[:, None, :] ^ dB[None, :, :]].sum(-1)
    idx = np.argsort(d, axis=1)[:, :2]
    return [(i, j) for i, (j, k) in enumerate(idx) if d[i, j] < ratio * d[i, k]]

def n_correct(m, kA, kB, to_new):
    return sum(np.hypot(kB[j, 0] - to_new(*kA[i, :2])[0], kB[j, 1] - to_new(*kA[i, :2])[1]) <= max(3, 3 * kB[j, 2])
               for i, j in m)

def inside(pts, to_new, shape):
    return np.array([0 <= to_new(x, y)[0] < shape[1] and 0 <= to_new(x, y)[1] < shape[0] for x, y in pts[:, :2]])

# ======================= the SURF idea: integral images and box filters =======================
def integral(img):
    ii = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    ii[1:, 1:] = img.cumsum(0).cumsum(1)
    return ii

def box_sum(ii, y0, x0, y1, x1):
    """Sum of img[y0:y1, x0:x1] from four lookups, whatever the box size."""
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]

def box_dxx_kernel(lobe):
    """Three side-by-side lobes (+1, -2, +1), each `lobe` wide and 2*lobe-1 tall (SURF's 9x9 filter has lobe = 3)."""
    k = np.zeros((2 * lobe - 1, 3 * lobe))
    k[:, :lobe], k[:, lobe:2 * lobe], k[:, 2 * lobe:] = 1, -2, 1
    return k

def box_dxx(ii, y, x, lobe):
    """The same filter evaluated with 12 lookups, centred on (y, x)."""
    h, top, left = lobe - 1, y - (lobe - 1), x - (3 * lobe) // 2
    return (box_sum(ii, top, left, top + 2 * lobe - 1, left + lobe)
            - 2 * box_sum(ii, top, left + lobe, top + 2 * lobe - 1, left + 2 * lobe)
            + box_sum(ii, top, left + 2 * lobe, top + 2 * lobe - 1, left + 3 * lobe))

def gaussian_dxx_kernel(sigma, size=9):
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    return (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * g

if __name__ == "__main__":
    A = np.clip(make_scene(), 0, 255).astype(np.uint8).astype(float)      # 8-bit pixel values, as a camera gives
    stats = {}
    corners = fast_corners(A, t=20, n=12, nms=False, stats=stats)
    print("FAST-12 quick compass test lets through %.1f%% of pixels; %d corners remain" %
          (100 * stats["quick"] / stats["pixels"], len(corners)))
    raw = fast_corners(A, t=20, n=9, nms=False)
    thin = fast_corners(A, t=20, n=9, nms=True)
    print("FAST-9: %d raw corners, %d after non-maximum suppression" % (len(raw), len(thin)))

    # integral image and box filters
    rng = np.random.default_rng(0)
    img = rng.random((60, 80))
    ii = integral(img)
    print("box sum from 4 lookups equals direct sum:", bool(np.isclose(box_sum(ii, 5, 7, 40, 70), img[5:40, 7:70].sum())))
    gk = gaussian_dxx_kernel(1.2)
    bk = box_dxx_kernel(3)
    pad = np.zeros_like(gk)
    pad[2:7, :] = bk
    corr = float((gk * pad).sum() / np.sqrt((gk ** 2).sum() * (pad ** 2).sum()))
    print("9x9 box filter vs Gaussian second derivative (sigma 1.2): kernel similarity %.2f" % corr)
    def sliding(image, kernel):
        kh, kw = kernel.shape
        p = np.pad(image, ((kh // 2,) * 2, (kw // 2,) * 2), mode="edge")
        return sum(kernel[i, j] * p[i:i + image.shape[0], j:j + image.shape[1]]
                   for i in range(kh) for j in range(kw))
    resp_corr = float(np.corrcoef(sliding(A, gk).ravel(), sliding(A, pad).ravel())[0, 1])
    print("responses on the test scene, box versus Gaussian: correlation %.2f" % resp_corr)
    print("lobe  filter   box lookups  multiply-adds for a dense kernel")
    for lobe in (3, 5, 7, 9):
        print("%4d  %2dx%-2d     12           %d" % (lobe, 3 * lobe, 3 * lobe, (3 * lobe) ** 2))
    y, x = 30, 40
    explicit = float((img[y - 2:y + 3, x - 4:x + 5] * box_dxx_kernel(3)).sum())
    print("box_dxx with 12 lookups equals the explicit kernel:", bool(np.isclose(box_dxx(ii, y, x, 3), explicit)))

    # binary descriptors under changing views
    print("descriptor sizes: SIFT 128 floats = %d bytes, BRIEF/ORB 256 bits = %d bytes" % (128 * 4, 256 // 8))
    rows = {}
    for scale, deg in ((1.0, 0), (1.0, 25), (0.6, 25)):
        B, to_new = transform(A, scale, deg, A.mean())
        res = []
        for oriented, levels in ((False, 1), (True, 6)):
            kA, dA = orb_lite(A, levels=levels, oriented=oriented)
            kB, dB = orb_lite(B, levels=levels, oriented=oriented)
            keep = inside(kA, to_new, B.shape)
            m = hamming_match(dA[keep], dB)
            res += [len(m), int(n_correct(m, kA[keep], kB, to_new))]
        rows[(scale, deg)] = res
        print("scale %.1f, rotation %2d deg: FAST+BRIEF %3d matches, %3d correct | ORB-lite %3d matches, %3d correct" %
              ((scale, deg) + tuple(res)))

    try:
        import cv2
        u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
        f = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=False,
                                           type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
        theirs = {(int(k.pt[0]), int(k.pt[1])) for k in f.detect(u8(A), None)}
        mine = {(int(x), int(y)) for x, y, _ in raw}
        print("OpenCV %s FAST-9 without suppression: %d corners, identical to mine: %s" %
              (cv2.__version__, len(theirs), theirs == mine))
        orb = cv2.ORB_create(nfeatures=600)
        B, to_new = transform(A, 0.6, 25, A.mean())
        cA, cdA = orb.detectAndCompute(u8(A), None)
        cB, cdB = orb.detectAndCompute(u8(B), None)
        pA = np.array([(k.pt[0], k.pt[1], 2 ** 0, 0) for k in cA])
        pB = np.array([(k.pt[0], k.pt[1], 1.2 ** k.octave, 0) for k in cB])
        keep = inside(pA, to_new, B.shape)
        m = hamming_match(cdA[keep], cdB)
        print("OpenCV ORB, scale 0.6 rotation 25: %d matches, %d correct" % (len(m), n_correct(m, pA[keep], pB, to_new)))

        big = np.asarray(Image.fromarray(u8(A)).resize((640, 480)))
        def ms(fn, reps=15):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
            return 1000 * float(np.median(ts))
        print("640x480 image, median ms: FAST %.1f, Harris response %.1f, ORB %.1f, SIFT %.1f" % (
            ms(lambda: f.detect(big, None)),
            ms(lambda: cv2.cornerHarris(big.astype(np.float32), 3, 3, 0.05)),
            ms(lambda: cv2.ORB_create(500).detectAndCompute(big, None)),
            ms(lambda: cv2.SIFT_create().detectAndCompute(big, None))))
        d_bin = np.random.default_rng(0).integers(0, 256, (1000, 32), dtype=np.uint8)
        d_flt = np.random.default_rng(0).random((1000, 128)).astype(np.float32)
        bf_h, bf_l = cv2.BFMatcher(cv2.NORM_HAMMING), cv2.BFMatcher(cv2.NORM_L2)
        print("1000 x 1000 brute-force matching, median ms: Hamming on 32 bytes %.1f, L2 on 128 floats %.1f" % (
            ms(lambda: bf_h.match(d_bin, d_bin)), ms(lambda: bf_l.match(d_flt, d_flt))))
        try:
            cv2.xfeatures2d.SURF_create(400)
            print("OpenCV SURF available")
        except Exception as e:
            print("OpenCV SURF constructor says:", str(e).split("not implemented) ")[-1].split(" in function")[0].split(";")[0])
    except ImportError:
        print("(OpenCV not installed: cross-checks skipped)")

    # --- checks
    assert 0 < stats["quick"] / stats["pixels"] < 0.2 and len(thin) < len(raw)
    assert abs(box_sum(ii, 5, 7, 40, 70) - img[5:40, 7:70].sum()) < 1e-9 and corr > 0.6 and resp_corr > 0.85
    assert abs(box_dxx(ii, y, x, 3) - explicit) < 1e-9
    assert rows[(1.0, 0)][0] > 100 and rows[(1.0, 25)][1] < 0.3 * rows[(1.0, 25)][0] and rows[(0.6, 25)][1] < 0.3 * rows[(0.6, 25)][0]
    assert rows[(1.0, 25)][3] > 50 and rows[(0.6, 25)][3] > 20
    print("all checks passed")
```

## 2.3.3.7 Try it yourself

1. Why does a corner for `n = 9` need at least two compass pixels to pass, and what does `n = 12` need?
2. Two 8-bit descriptors are `10110010` and `10011010`. What is their Hamming distance?
3. A warehouse stores 5,000 features for each of 100,000 label photos. How much memory is that for SIFT descriptors and for ORB descriptors?
4. In the 4 x 4 example above, check the sum of the 3 x 3 block in rows 2 to 4 and columns 2 to 4 (counting from 1) with the integral image. How many lookups does it take?

**Solutions.**

1. The four compass pixels (1, 5, 9, 13) sit four apart around the ring. Any 9 consecutive positions span at least two of them (9 divided by 4 is 2.25), and any 12 consecutive positions span at least three. So a candidate with fewer compass pixels than that cannot be a FAST-9 or FAST-12 corner, and it can be rejected from four comparisons.
2. XOR gives `00101000`, which has two 1s, so the Hamming distance is 2.
3. SIFT: 5,000 x 512 bytes = 2,560,000 bytes per photo, which is 256 GB for 100,000 photos. ORB: 5,000 x 32 = 160,000 bytes per photo, 16 GB in total, 16 times less.
4. The block holds 6, 7, 8, 10, 11, 12, 14, 15, 16, summing to 99. With the integral image, `ii[4,4] - ii[1,4] - ii[4,1] + ii[1,1] = 136 - 10 - 28 + 1 = 99`: four lookups, the same as for any other block size.

A detector can be cheap because it asks a question about a few pixels, a descriptor can be small because it stores only comparisons, and a scale space can be fast if its filters are rectangles; each saving gives up something that SIFT keeps, whether precision of scale, information per feature or fidelity to the Gaussian.

## Sources

- E. Rosten and T. Drummond, ["Machine Learning for High-Speed Corner Detection"](https://www.edwardrosten.com/work/rosten_2006_machine.pdf), ECCV 2006. Supports the 16-pixel ring test, the high-speed test on the four compass pixels, the use of `n = 12` and the score function used for non-maximum suppression. The paper's timing table includes `n = 9` and `n = 12` variants; its learned decision tree, which accelerates the ring test, is not implemented on this page.
- M. Calonder, V. Lepetit, C. Strecha and P. Fua, ["BRIEF: Binary Robust Independent Elementary Features"](https://www.cs.ubc.ca/~lowe/525/papers/calonder_eccv10.pdf), ECCV 2010. Supports the binary intensity-comparison test on a smoothed patch, the Hamming distance, 256 bits sufficing, the isotropic Gaussian sampling of pairs with variance `S^2 / 25`, and the lack of rotation invariance.
- H. Bay, T. Tuytelaars and L. Van Gool, ["SURF: Speeded Up Robust Features"](https://www.vision.ee.ethz.ch/~surf/eccv06.pdf), ECCV 2006. Supports integral images and four-lookup box sums, the 9 x 9 box filters approximating Gaussian second derivatives with `sigma = 1.2`, `det(H) = Dxx Dyy - (0.9 Dxy)^2`, the growth of filter size (9, 15, 21, 27) in place of image reduction, the Haar-response orientation within radius 6s and a sliding window of pi/3, and the 4 x 4 sub-region, 64-dimensional descriptor. The lobe geometry was read from the paper's Fig. 1.
- E. Rublee, V. Rabaud, K. Konolige and G. Bradski, ["ORB: An Efficient Alternative to SIFT or SURF"](https://doi.org/10.1109/ICCV.2011.6126544), ICCV 2011. Cited for the method's origin only; I could not retrieve the paper, so the orientation formula and the steering description are marked [Unverified] above and follow common definitions.
- OpenCV, `cv2.ORB_create`, `cv2.FastFeatureDetector_create` and `cv2.xfeatures2d.SURF_create`, run locally (OpenCV 4.10.0) with the shipped docstrings; the online documentation returned HTTP 403 to this tool. The docstring supports the pyramid parameters and Harris-score ranking of ORB.

The scene, the 25-degree and 60% transformations, noise, tolerances and all counts are illustrative, measured on one synthetic scene with fixed seeds. The millisecond figures are medians of repeated runs on one machine and will differ elsewhere. The ORB-lite here omits ORB's learned pair selection, so it is not the published algorithm.

Verified on: 2026-12-11
