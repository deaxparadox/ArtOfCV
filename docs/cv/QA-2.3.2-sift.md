# 2.3.2 SIFT: Keypoint Detection and Descriptor

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.3 Feature Detection and Description. It answers the scale problem left open at the end of [2.3.1](QA-2.3.1-harris-corner-detector.md), using the Gaussian blur of [2.2.2](QA-2.2.2-common-kernels.md) and the pyramid idea of [2.2.7](QA-2.2.7-image-pyramids.md).

By the end of 2.3.1 we could find good points: the corners of the label are located reliably in a single photo. Now two photos of the same label arrive, one taken closer and one from farther away and rotated, and the job is to say *which point in the second photo is the same physical spot as a point in the first*. Finding points is only half of that. Each point also has to carry a description of its surroundings that comes out the same in both photos, so that a program can pair them up without being told where to look.

The obvious description is the pixels themselves: cut a 16 x 16 patch around the point and compare patches by subtraction. That works exactly as long as nothing changes between photos. The experiment that frames this whole page uses the Harris corners of 2.3.1 with raw 16 x 16 patches, on a scene photographed three ways. The matching rule is a **ratio test**: for each patch, find its closest and second-closest candidates in the other image and keep the match only if the closest is clearly better. I will explain it fully in [2.3.4](QA-2.3.4-feature-matching.md); for now it is a filter for confident pairings. At the end of this page the table below will be reproduced by the script, and we will know why each row comes out as it does.

```text
scale 1.0, rotation  0 deg: Harris+patch 138 matches, 132 correct | SIFT 190 matches, 190 correct
scale 1.0, rotation 25 deg: Harris+patch   5 matches,   0 correct | SIFT 132 matches, 124 correct
scale 0.6, rotation 25 deg: Harris+patch  13 matches,   0 correct | SIFT 131 matches, 123 correct
```

With no change in the view, patches pair up well (132 correct of 138). Rotate the second photo by 25 degrees and the patch method collapses to 5 matches, none correct; shrink and rotate and it is no better. The method called SIFT, for scale-invariant feature transform, keeps working. It was introduced by David Lowe, and the figures and constants quoted below come from his 2004 paper, which I read for this page. This page builds a simplified version from scratch to see how each of its pieces earns its place.

## 2.3.2.1 Finding a feature's own size: scale space

A blob in a photo has a size, and the same blob in a closer photo is larger. To find it regardless of size we need to look at the image at many sizes and ask, for each place, at which size it stands out most. The tool is the Gaussian blur of 2.2.2 used as a controlled amount of "zooming out": blurring with a larger spread `sigma` erases finer detail. The family of progressively blurred copies is a **scale space**.

How should we measure "stands out at this size"? Subtract two neighboring blur levels. A flat region is the same in both, so the difference is zero; a blob about as large as the blur is darker or brighter in the sharper image than in the blurrier one, so the difference is large. This **difference of Gaussians** (DoG) is a cheap approximation of the scale-normalized Laplacian of the Gaussian: Lowe derives that for blur levels `sigma` and `k sigma`, D is about `(k - 1) sigma^2` times the Laplacian of the Gaussian, so that scale normalization comes for free when neighboring levels differ by a constant factor.

Does a blob really pick a size this way? A synthetic test: disks of radius 8 and 16, centered in an otherwise empty image, blurred at levels `sigma = 1.6 x 2^(i/3)`, and the DoG at the disk's center, which is the difference between neighboring blur levels, measured at every pair:

```text
disc radius  8: strongest difference-of-Gaussians response at sigma 5.1 (0.63 x radius)
disc radius 16: strongest difference-of-Gaussians response at sigma 10.2 (0.63 x radius)
```

Doubling the radius doubles the winning sigma, which is the behavior we want: the best scale tracks the object's size. (The printed `sigma` is the lower of the winning pair, whose geometric middle is about 12% higher, 5.7 for the radius-8 disk, or about 0.71 times the radius.)

Computing these levels naively at all sizes would be expensive, since large blurs mean large kernels. Lowe's organization is the pyramid of 2.2.7: group the levels into **octaves**, each covering a doubling of `sigma`, with `s` intervals per octave, so neighboring levels differ by the constant factor `k = 2^(1/s)`. For `s = 3` and a starting `sigma0 = 1.6`, one octave holds six Gaussian images (`s + 3`, so that extrema detection covers a full octave) at:

```text
sigmas in one octave: [1.6, 2.02, 2.54, 3.2, 4.03, 5.08]
```

The fourth image, at exactly `2 sigma0 = 3.2`, is kept every second pixel and becomes the base of the next octave, where it plays the role of `sigma0` again, so every octave repeats the same cheap-size blurs. The code builds the stack and the differences:

```python
def scale_space(img, octaves=3, s=3, sigma0=1.6, blur0=0.5):
    base = gaussian_blur(img, np.sqrt(sigma0 ** 2 - blur0 ** 2))
    gauss, dog = [], []
    for o in range(octaves):
        g = [base]
        for i in range(1, s + 3):
            sig_prev, sig = sigma0 * 2 ** ((i - 1) / s), sigma0 * 2 ** (i / s)
            g.append(gaussian_blur(g[-1], np.sqrt(sig ** 2 - sig_prev ** 2)))
        gauss.append(g)
        dog.append([g[i + 1] - g[i] for i in range(s + 2)])
        base = g[s][::2, ::2]
    return gauss, dog
```

Blurring a blurred image by `a` and then by `b` is the same as blurring once by `sqrt(a^2 + b^2)`, which is why each level only needs the incremental blur `sqrt(sig^2 - sig_prev^2)` of the previous one. The first line tops the photo's assumed own blur, `blur0` (Lowe assumes 0.5), up to `sigma0`. Lowe also doubles the image before building the first octave, to keep the finest detail; the script does this in `sift` and passes `blur0 = 1.0`, since doubling doubles the assumed blur.

## 2.3.2.2 Choosing keypoints

A candidate keypoint is a pixel whose DoG value is larger or smaller than all 26 neighbors: eight around it in the same level plus nine above and nine below in the adjacent levels. It must be an extremum in scale as well as in space, which is what attaches a size to the point.

Two filters remove poor candidates. The first is a contrast test: Lowe discards extrema with `|D|` below 0.03 on images scaled to the range [0, 1], since weak extrema are noise-sensitive. The second removes points on straight edges, where the DoG is large in one direction only. The tool is the one from 2.3.1: the ratio of the principal curvatures of `D`, read from its 2 x 2 Hessian matrix (the matrix of second derivatives). Of the curvatures, a blob has two similar ones and an edge one large and one tiny. Lowe avoids computing eigenvalues by testing `trace^2 / det < (r + 1)^2 / r` with `r = 10`, which keeps points whose larger curvature is less than 10 times the smaller.

```python
def find_extrema(dog_oct, thr=0.03, r=10, counts=None):
    out = []
    H, W = dog_oct[0].shape
    for i in range(1, len(dog_oct) - 1):
        cube = np.stack(dog_oct[i - 1:i + 2])
        c = cube[1, 1:-1, 1:-1]
        nb = np.stack([cube[k, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
                       for k in range(3) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        ext = ((c >= nb.max(axis=0)) | (c <= nb.min(axis=0))) & (np.abs(c) > thr)
        D = dog_oct[i]
        for y, x in zip(*np.nonzero(ext)):
            y, x = y + 1, x + 1
            dxx = D[y, x + 1] + D[y, x - 1] - 2 * D[y, x]
            dyy = D[y + 1, x] + D[y - 1, x] - 2 * D[y, x]
            dxy = (D[y + 1, x + 1] - D[y + 1, x - 1] - D[y - 1, x + 1] + D[y - 1, x - 1]) / 4
            det, tr = dxx * dyy - dxy ** 2, dxx + dyy
            if det > 0 and tr ** 2 * r < (r + 1) ** 2 * det:
                out.append((i, y, x))
    return out
```

(The `counts` argument, left out of the excerpt above, tallies how many survive each test.) `nb` stacks the 27 shifted copies of the three levels, so comparing `c` with their maximum and minimum tests all neighbors for every pixel at once. `dxx`, `dyy` and `dxy` are finite-difference second derivatives. On the test scene, 183 extrema pass the contrast test and 158 survive the edge test:

```text
extrema passing the contrast test: 183, after the edge test: 158, keypoints with orientation: 201 (descriptors (201, 128))
```

(The 201 keypoints are more than the 158 extrema because a location can receive several orientations, below.) Two simplifications are worth stating. Lowe fits a small quadratic to the DoG values to place the extremum between pixels and scales (the refinement of Brown and Lowe), and applies the contrast test to that refined value; this version uses the pixel positions and the raw DoG value. The cost is lower location accuracy, so evaluation below allows a tolerance proportional to the keypoint's scale, as Lowe's own repeatability measure does.

## 2.3.2.3 Orientation: making rotation not matter

A keypoint now has a position and a size. To survive rotation, it also needs a direction, and the direction must be something the image itself defines, so that when the photo rotates, the direction rotates with it. The natural choice is the dominant direction of the gradients (2.2.4) around the point. Collect the gradient directions in a window of radius about `4.5 sigma`, weight each by its magnitude and by a Gaussian of spread `1.5 sigma`, and add them to a histogram of 36 bins, 10 degrees each. The peak is the keypoint's orientation, refined by a parabola through the peak bin and its neighbors, and any other peak within 80% of the highest creates an additional keypoint at the same place with that orientation:

```python
def orientations(L, y, x, sigma):
    H, W = L.shape
    rad = int(round(3 * 1.5 * sigma))
    ys, xs = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    yy, xx = ys + y, xs + x
    ok = (yy >= 1) & (yy < H - 1) & (xx >= 1) & (xx < W - 1)
    yy, xx, ys, xs = yy[ok], xx[ok], ys[ok], xs[ok]
    gx, gy = L[yy, xx + 1] - L[yy, xx - 1], L[yy + 1, xx] - L[yy - 1, xx]
    mag = np.hypot(gx, gy) * np.exp(-(xs ** 2 + ys ** 2) / (2 * (1.5 * sigma) ** 2))
    ang = np.arctan2(gy, gx) % (2 * np.pi)
    hist = np.bincount((ang / (2 * np.pi) * 36).astype(int) % 36, weights=mag, minlength=36)
    for _ in range(2):
        hist = (np.roll(hist, 1) + 2 * hist + np.roll(hist, -1)) / 4
    out = []
    for b in range(36):
        left, mid, right = hist[b - 1], hist[b], hist[(b + 1) % 36]
        if mid > left and mid > right and mid >= 0.8 * hist.max():
            off = 0.5 * (left - right) / (left - 2 * mid + right)
            out.append(((b + 0.5 + off) / 36 * 2 * np.pi) % (2 * np.pi))
    return out
```

`np.mgrid` builds the grid of offsets around the keypoint, `np.bincount` with `weights` adds each pixel's weighted vote to its bin, and the two lines of `np.roll` smooth the histogram circularly so that a peak near bin 0 or 35 is handled correctly. When the second photo is rotated by 25 degrees counter-clockwise (and shrunk to 60%, with noise), the angle difference between matched keypoints should be 25 degrees. The measured median is -24.8 degrees; the sign is negative because image rows count downward, which flips the direction of rotation in the formulas. The detector has recovered the rotation without being told.

## 2.3.2.4 The descriptor: 128 numbers that survive

Now describe what surrounds the keypoint, in a frame that has been rotated to the keypoint's orientation and sized to its scale, so that two views of the same feature produce similar numbers. A 16 x 16 grid of sample points is laid out in that frame, divided into 4 x 4 cells (each 3 sigma wide). In each cell, the gradients of its samples are summed into an 8-bin histogram of direction relative to the keypoint's own orientation, weighted by magnitude. A cell therefore says "mostly edges pointing this way, about this strong", and the whole descriptor says that for 16 places, which is 4 x 4 x 8 = 128 numbers. Lowe's experiments, as he reports, found this layout to perform best among those he tried.

Three details matter. The samples are weighted by a Gaussian centered on the keypoint, so those near the middle count most and small position errors matter less. Each gradient's vote is spread over the two nearest cells in each spatial direction and the two nearest orientation bins with linear weights (**trilinear interpolation**), so that a sample drifting across a cell boundary changes the descriptor smoothly instead of jumping. And the final vector is normalized to unit length, limited so that no entry exceeds 0.2, and normalized again: unit length cancels contrast changes (doubling every brightness difference doubles every gradient), and clipping reduces the influence of a few very large gradients, such as a saturated highlight, that Lowe found to be unreliable between views.

```python
def descriptor(L, y, x, sigma, theta, d=4, n=8):
    H, W = L.shape
    cell = 3 * sigma
    rad = int(round(cell * np.sqrt(2) * (d + 1) / 2))
    ys, xs = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    c, s = np.cos(theta), np.sin(theta)
    rx, ry = (c * xs + s * ys) / cell, (-s * xs + c * ys) / cell
    yy, xx = ys + y, xs + x
    ok = (np.abs(rx) < d / 2) & (np.abs(ry) < d / 2) & (yy >= 1) & (yy < H - 1) & (xx >= 1) & (xx < W - 1)
    rx, ry, yy, xx = rx[ok], ry[ok], yy[ok], xx[ok]
    gx, gy = L[yy, xx + 1] - L[yy, xx - 1], L[yy + 1, xx] - L[yy - 1, xx]
    mag = np.hypot(gx, gy) * np.exp(-(rx ** 2 + ry ** 2) / (2 * (d / 2) ** 2))
    ang = (np.arctan2(gy, gx) - theta) % (2 * np.pi)
    fx, fy, fo = rx + d / 2 - 0.5, ry + d / 2 - 0.5, ang / (2 * np.pi) * n
    x0, y0, o0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fo).astype(int)
    wx, wy, wo = fx - x0, fy - y0, fo - o0
    hist = np.zeros((d + 2, d + 2, n))
    for dy_, wy_ in ((0, 1 - wy), (1, wy)):
        for dx_, wx_ in ((0, 1 - wx), (1, wx)):
            for do_, wo_ in ((0, 1 - wo), (1, wo)):
                np.add.at(hist, (y0 + dy_ + 1, x0 + dx_ + 1, (o0 + do_) % n), mag * wy_ * wx_ * wo_)
    v = hist[1:-1, 1:-1].ravel()
    v = v / (np.linalg.norm(v) + 1e-12)
    v = np.minimum(v, 0.2)
    return v / (np.linalg.norm(v) + 1e-12)
```

Read it in steps. `rx` and `ry` re-express every pixel offset from the keypoint in the rotated frame and in units of cells, so the 4 x 4 grid of cells spans -2 to 2 in each. The `ok` mask keeps pixels inside that grid and inside the image. `ang` subtracts the keypoint's own orientation `theta` from each gradient direction, which is what makes the description rotation-invariant: rotate the photo, and both the gradient directions and `theta` turn by the same amount, so the difference stays. `fx`, `fy` and `fo` are fractional bin coordinates, and the three nested loops give each vote to the eight surrounding bins with weights that sum to one. `np.add.at` accumulates correctly even when several samples hit the same bin (plain `+=` with repeated indices would drop votes). The padding of `d + 2` cells holds votes that fall just outside the grid and is cut off by `hist[1:-1, 1:-1]`.

A direct test of the brightness claim: compute a descriptor from a smoothed image, then again from the same image multiplied by 0.5 with 0.1 added:

```text
descriptor change after gain 0.5 and offset +0.1: 2.4e-14
```

The change is at the level of rounding error: the offset disappears in the difference of neighboring pixels, and the gain scales all gradients equally, which the unit-length step removes.

## 2.3.2.5 Putting it together and testing it

`sift` runs the scale space, extrema, orientation and descriptor stages over every octave, and returns each keypoint as `(x, y, sigma, angle)` in original-image pixels plus its descriptor. To evaluate it, we need a second photo of the same scene with a known geometric relationship: shrink the 300 x 400 test scene to 60%, rotate it by 25 degrees, and add noise. Because we know the transformation, we can say where each keypoint of the first image should appear in the second. **Repeatability** counts the keypoints of the first image that have a counterpart in the second at the expected place (within the keypoint's scale) and the expected size (within a factor of the square root of 2), the criteria Lowe uses. For matching, each descriptor of the first image is compared with all of the second, and a match is kept only if its nearest neighbor is at most 0.8 times as far as the second-nearest, which Lowe reports eliminates 90% of the false matches while discarding less than 5% of correct ones:

```python
def match(dA, dB, ratio=0.8):
    d = np.sqrt(((dA[:, None, :] - dB[None, :, :]) ** 2).sum(-1))
    idx = np.argsort(d, axis=1)[:, :2]
    return [(i, j) for i, (j, k) in enumerate(idx) if d[i, j] < ratio * d[i, k]]
```

`d` holds every pairwise distance between the two sets of 128-number vectors, `argsort` finds the two nearest candidates for each row, and the comparison implements the ratio test. A match counts as correct if the matched keypoint lies within `max(2, its own scale)` pixels of the transformed location.

```text
A 201 keypoints, B (60% size, rotated 25 deg, noise) 215 keypoints
repeatability: 0.68
ratio-test matches: 131, correct: 123; median orientation change -24.8 deg
rotated by 180 degrees: 201 keypoints in A, 155 matches, 147 correct
```

About two-thirds of the first image's keypoints reappear in the shrunken, rotated, noisy copy, and of the 131 pairs the ratio test accepts, 123 (94%) are right. Not all can be expected to repeat: a likely reason (not tested here) is that shrinking to 60% pushes the finest-scale features below what the second image can resolve. Rotation by exactly 180 degrees, which needs no interpolation at all, gives 155 matches of which 147 are correct, so even there, quantized orientations and the pixel grid cost a few. Back to the table from the start of the page: with a 25-degree rotation SIFT keeps 124 of 132 matches correct, and with rotation plus shrinking, 123 of 131, where the raw patches found none. The patches fail because they do not turn with the photo; the keypoint's orientation and scale are what let the descriptor be written in a frame that does.

The same test run through OpenCV's SIFT, as an outside reference, gives:

```text
OpenCV 4.10.0 SIFT, same test: 249 keypoints in A, repeatability 0.62, 152 matches, 141 correct
```

OpenCV finds more keypoints and a similar share of correct matches (141 of 152, 93%), so the from-scratch version is in the same range on this test. The repeatability numbers are not strictly comparable, since each implementation defines a keypoint's scale slightly differently (here OpenCV's `size / 2` is taken as the scale) and the exact figures depend on thresholds and on the test scene. The page does not claim that this version equals OpenCV's, only that the pieces described above are enough to reproduce the behavior.

## 2.3.2.6 The complete reference implementation

This script needs NumPy and Pillow, and uses OpenCV's SIFT only for the last comparison line, if available. It was run with Python 3.13.11, NumPy 2.3.5, Pillow 12.2.0 and OpenCV 4.10.0, in a few seconds, and ended with `all checks passed`. It is a simplified SIFT: no sub-pixel refinement, bilinear image doubling, and a raw contrast threshold.

```python
import numpy as np
from PIL import Image

# ---------- scale space ----------
def gaussian_blur(a, sigma):
    r = max(1, int(np.ceil(4 * sigma)))
    x = np.arange(-r, r + 1)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    H, W = a.shape
    p = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    a = sum(g[j] * p[:, j:j + W] for j in range(2 * r + 1))             # along rows
    p = np.pad(a, ((r, r), (0, 0)), mode="reflect")
    return sum(g[i] * p[i:i + H, :] for i in range(2 * r + 1))          # then along columns

def scale_space(img, octaves=3, s=3, sigma0=1.6, blur0=0.5):
    """Per octave: s+3 Gaussian images (sigma0 * 2^(i/s)) and the s+2 differences between neighbors."""
    base = gaussian_blur(img, np.sqrt(sigma0 ** 2 - blur0 ** 2))        # top up the photo's own blur to sigma0
    gauss, dog = [], []
    for o in range(octaves):
        g = [base]
        for i in range(1, s + 3):
            sig_prev, sig = sigma0 * 2 ** ((i - 1) / s), sigma0 * 2 ** (i / s)
            g.append(gaussian_blur(g[-1], np.sqrt(sig ** 2 - sig_prev ** 2)))
        gauss.append(g)
        dog.append([g[i + 1] - g[i] for i in range(s + 2)])
        base = g[s][::2, ::2]                                           # this image has sigma = 2*sigma0: next octave's base
    return gauss, dog

# ---------- keypoint detection ----------
def find_extrema(dog_oct, thr=0.03, r=10, counts=None):
    """Extrema over 3x3x3 neighbors (space and scale), kept if contrasty and not edge-like."""
    out = []
    H, W = dog_oct[0].shape
    for i in range(1, len(dog_oct) - 1):
        cube = np.stack(dog_oct[i - 1:i + 2])
        c = cube[1, 1:-1, 1:-1]
        nb = np.stack([cube[k, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
                       for k in range(3) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        ext = ((c >= nb.max(axis=0)) | (c <= nb.min(axis=0))) & (np.abs(c) > thr)
        D = dog_oct[i]
        for y, x in zip(*np.nonzero(ext)):
            y, x = y + 1, x + 1
            if counts is not None:
                counts["contrast"] += 1
            dxx = D[y, x + 1] + D[y, x - 1] - 2 * D[y, x]
            dyy = D[y + 1, x] + D[y - 1, x] - 2 * D[y, x]
            dxy = (D[y + 1, x + 1] - D[y + 1, x - 1] - D[y - 1, x + 1] + D[y - 1, x - 1]) / 4
            det, tr = dxx * dyy - dxy ** 2, dxx + dyy
            if det > 0 and tr ** 2 * r < (r + 1) ** 2 * det:             # ratio of curvatures below r
                out.append((i, y, x))
                if counts is not None:
                    counts["edge test"] += 1
    return out

def orientations(L, y, x, sigma):
    """Dominant gradient directions around (y, x): peaks of a 36-bin histogram."""
    H, W = L.shape
    rad = int(round(3 * 1.5 * sigma))
    ys, xs = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    yy, xx = ys + y, xs + x
    ok = (yy >= 1) & (yy < H - 1) & (xx >= 1) & (xx < W - 1)
    yy, xx, ys, xs = yy[ok], xx[ok], ys[ok], xs[ok]
    gx, gy = L[yy, xx + 1] - L[yy, xx - 1], L[yy + 1, xx] - L[yy - 1, xx]
    mag = np.hypot(gx, gy) * np.exp(-(xs ** 2 + ys ** 2) / (2 * (1.5 * sigma) ** 2))
    ang = np.arctan2(gy, gx) % (2 * np.pi)
    hist = np.bincount((ang / (2 * np.pi) * 36).astype(int) % 36, weights=mag, minlength=36)
    for _ in range(2):
        hist = (np.roll(hist, 1) + 2 * hist + np.roll(hist, -1)) / 4     # light circular smoothing
    out = []
    for b in range(36):
        left, mid, right = hist[b - 1], hist[b], hist[(b + 1) % 36]
        if mid > left and mid > right and mid >= 0.8 * hist.max():
            off = 0.5 * (left - right) / (left - 2 * mid + right)          # parabola through three bins
            out.append(((b + 0.5 + off) / 36 * 2 * np.pi) % (2 * np.pi))
    return out

# ---------- descriptor ----------
def descriptor(L, y, x, sigma, theta, d=4, n=8):
    """4x4 cells x 8 orientation bins, measured in a frame rotated by theta and sized by sigma."""
    H, W = L.shape
    cell = 3 * sigma                                                   # one cell is 3 sigma wide
    rad = int(round(cell * np.sqrt(2) * (d + 1) / 2))
    ys, xs = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    c, s = np.cos(theta), np.sin(theta)
    rx, ry = (c * xs + s * ys) / cell, (-s * xs + c * ys) / cell       # sample position in cells, keypoint frame
    yy, xx = ys + y, xs + x
    ok = (np.abs(rx) < d / 2) & (np.abs(ry) < d / 2) & (yy >= 1) & (yy < H - 1) & (xx >= 1) & (xx < W - 1)
    rx, ry, yy, xx = rx[ok], ry[ok], yy[ok], xx[ok]
    gx, gy = L[yy, xx + 1] - L[yy, xx - 1], L[yy + 1, xx] - L[yy - 1, xx]
    mag = np.hypot(gx, gy) * np.exp(-(rx ** 2 + ry ** 2) / (2 * (d / 2) ** 2))
    ang = (np.arctan2(gy, gx) - theta) % (2 * np.pi)                   # direction relative to the keypoint's
    fx, fy, fo = rx + d / 2 - 0.5, ry + d / 2 - 0.5, ang / (2 * np.pi) * n
    x0, y0, o0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fo).astype(int)
    wx, wy, wo = fx - x0, fy - y0, fo - o0
    hist = np.zeros((d + 2, d + 2, n))
    for dy_, wy_ in ((0, 1 - wy), (1, wy)):                            # trilinear: share each vote among
        for dx_, wx_ in ((0, 1 - wx), (1, wx)):                        # the two nearest cells and bins
            for do_, wo_ in ((0, 1 - wo), (1, wo)):
                np.add.at(hist, (y0 + dy_ + 1, x0 + dx_ + 1, (o0 + do_) % n), mag * wy_ * wx_ * wo_)
    v = hist[1:-1, 1:-1].ravel()
    v = v / (np.linalg.norm(v) + 1e-12)                                # unit length: contrast-proof
    v = np.minimum(v, 0.2)                                             # tame a few huge gradients
    return v / (np.linalg.norm(v) + 1e-12)

def sift(img, octaves=4, s=3, sigma0=1.6, thr=0.03, counts=None):
    """Returns keypoints (x, y, sigma, angle) in original-pixel units and their 128-number descriptors."""
    img = img.astype(float) / 255.0
    doubled = np.asarray(Image.fromarray(img.astype(np.float32), mode="F")
                         .resize((img.shape[1] * 2, img.shape[0] * 2), Image.BILINEAR)).astype(float)
    pix = 0.5                                                          # one working pixel = 0.5 original pixel
    gauss, dog = scale_space(doubled, octaves, s, sigma0, blur0=1.0)
    kps, descs = [], []
    for o in range(octaves):
        for i, y, x in find_extrema(dog[o], thr, counts=counts):
            sigma_o = sigma0 * 2 ** (i / s)                            # scale in this octave's pixels
            for theta in orientations(gauss[o][i], y, x, sigma_o):
                kps.append((x * 2 ** o * pix, y * 2 ** o * pix, sigma_o * 2 ** o * pix, theta))
                descs.append(descriptor(gauss[o][i], y, x, sigma_o, theta))
    return np.array(kps), np.array(descs)

# ---------- matching and evaluation ----------
def match(dA, dB, ratio=0.8):
    """Nearest neighbor in dB for each row of dA, kept only if clearly better than the runner-up."""
    d = np.sqrt(((dA[:, None, :] - dB[None, :, :]) ** 2).sum(-1))
    idx = np.argsort(d, axis=1)[:, :2]
    return [(i, j) for i, (j, k) in enumerate(idx) if d[i, j] < ratio * d[i, k]]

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
    """Shrink by `scale`, rotate by `deg` degrees (expanding the canvas), add noise.
    Returns the new image and a function mapping (x, y) in the old image to the new one."""
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w = img.shape
    small = im.resize((round(w * scale), round(h * scale)), Image.BOX) if scale < 1 else im
    rot = small.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=int(fill))
    (sw, sh), (rw, rh), a = small.size, rot.size, np.radians(deg)
    def to_new(x, y):
        dx = x * scale + 0.5 * scale - 0.5 - (sw - 1) / 2
        dy = y * scale + 0.5 * scale - 0.5 - (sh - 1) / 2
        return dx * np.cos(a) + dy * np.sin(a) + (rw - 1) / 2, -dx * np.sin(a) + dy * np.cos(a) + (rh - 1) / 2
    out = np.asarray(rot).astype(float) + np.random.default_rng(seed).normal(0, noise, (rh, rw))
    return out, to_new

def inside(pts, to_new, shape):
    return np.array([0 <= to_new(x, y)[0] < shape[1] and 0 <= to_new(x, y)[1] < shape[0] for x, y in pts[:, :2]])

def repeatability(kA, kB, to_new, scale):
    """Share of A's keypoints with a B keypoint at the expected place (within its scale) and scale (within sqrt 2)."""
    hits = 0
    for x, y, sg, _ in kA:
        px, py = to_new(x, y)
        es = sg * scale
        close = np.hypot(kB[:, 0] - px, kB[:, 1] - py) <= max(es, 2)
        ratio = kB[:, 2] / es
        hits += bool((close & (ratio > 2 ** -0.5) & (ratio < 2 ** 0.5)).any())
    return hits / len(kA)

def correct_matches(m, ptsA, ptsB, to_new, tol):
    return sum(np.hypot(*(ptsB[j] - np.array(to_new(*ptsA[i])))) <= tol(j) for i, j in m)

# ---------- Harris + raw patches, for comparison (2.3.1) ----------
def correlate(img, kernel, pad="edge"):
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * p[i:i + H, j:j + W]
    return out

def harris_points(img, sigma=1.5, k=0.05, rel=0.02):
    sx = np.outer([1, 2, 1], [-1, 0, 1]) / 8.0
    ix, iy = correlate(img, sx), correlate(img, sx.T)
    r = int(np.ceil(3 * sigma))
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    w = np.outer(g / g.sum(), g / g.sum())
    a, c, b = correlate(ix * ix, w), correlate(ix * iy, w), correlate(iy * iy, w)
    R = a * b - c * c - k * (a + b) ** 2
    H, W = R.shape
    p = np.pad(R, 2, constant_values=-np.inf)
    peak = np.max([p[2 + dy:2 + dy + H, 2 + dx:2 + dx + W] for dy in range(-2, 3) for dx in range(-2, 3)], axis=0)
    ys, xs = np.nonzero((R >= peak) & (R > rel * R.max()))
    return np.array(list(zip(xs, ys)), float)

def raw_patches(img, pts, half=8):
    out, keep = [], []
    for i, (x, y) in enumerate(pts):
        x, y = int(round(x)), int(round(y))
        if half <= x < img.shape[1] - half and half <= y < img.shape[0] - half:
            p = img[y - half:y + half, x - half:x + half].ravel()
            p = p - p.mean()
            out.append(p / (np.linalg.norm(p) + 1e-9))
            keep.append(i)
    return np.array(out), pts[keep]

if __name__ == "__main__":
    s, sigma0 = 3, 1.6
    print("sigmas in one octave:", [round(sigma0 * 2 ** (i / s), 2) for i in range(s + 3)])

    # a blob chooses its own scale: radius 8, 16 -> best sigma ~ 0.7 x radius
    for radius in (8, 16):
        yy, xx = np.mgrid[0:161, 0:161]
        disc = (((yy - 80) ** 2 + (xx - 80) ** 2) < radius ** 2).astype(float)
        sigmas = sigma0 * 2 ** (np.arange(0, 3 * 4) / 3.0)
        blurred = [gaussian_blur(disc, sg)[80, 80] for sg in sigmas]
        resp = [abs(blurred[i + 1] - blurred[i]) for i in range(len(sigmas) - 1)]
        print("disc radius %2d: strongest difference-of-Gaussians response at sigma %.1f (%.2f x radius)" %
              (radius, sigmas[int(np.argmax(resp))], sigmas[int(np.argmax(resp))] / radius))

    A = make_scene()
    counts = {"contrast": 0, "edge test": 0}
    kA, dA = sift(A, counts=counts)
    print("extrema passing the contrast test: %d, after the edge test: %d, keypoints with orientation: %d (descriptors %s)" %
          (counts["contrast"], counts["edge test"], len(kA), dA.shape))

    B, to_new = transform(A, 0.6, 25, A.mean())
    kB, dB = sift(B)
    ins = inside(kA, to_new, B.shape)
    print("A %d keypoints, B (60%% size, rotated 25 deg, noise) %d keypoints" % (len(kA), len(kB)))
    print("repeatability: %.2f" % repeatability(kA[ins], kB, to_new, 0.6))
    m = match(dA[ins], dB)
    good = correct_matches(m, kA[ins][:, :2], kB[:, :2], to_new, lambda j: max(2, kB[j, 2]))
    turn = np.degrees(np.median([((kB[j, 3] - kA[ins][i, 3] + np.pi) % (2 * np.pi)) - np.pi for i, j in m]))
    print("ratio-test matches: %d, correct: %d; median orientation change %.1f deg" % (len(m), good, turn))

    # descriptor invariance to brightness: gain 0.5 and offset +0.1 on the same smoothed image
    gauss, _ = scale_space(A / 255.0, 1)
    L = gauss[0][2]
    d1 = descriptor(L, 150, 200, 2.5, 0.7)
    d2 = descriptor(0.5 * L + 0.1, 150, 200, 2.5, 0.7)
    print("descriptor change after gain 0.5 and offset +0.1: %.1e" % np.abs(d1 - d2).max())

    flipped = A[::-1, ::-1]                                              # turned by exactly 180 degrees
    kF, dF = sift(flipped)
    to_flip = lambda x, y: (A.shape[1] - 1 - x, A.shape[0] - 1 - y)
    mf = match(dA, dF)
    gf = correct_matches(mf, kA[:, :2], kF[:, :2], to_flip, lambda j: max(2, kF[j, 2]))
    print("rotated by 180 degrees: %d keypoints in A, %d matches, %d correct" % (len(kA), len(mf), gf))

    print("--- Harris corners + raw 16x16 patches versus SIFT, same ratio test ---")
    rows = {}
    for scale, deg in ((1.0, 0), (1.0, 25), (0.6, 25)):
        Bt, to_new_t = transform(A, scale, deg, A.mean())
        hA, hB = harris_points(A), harris_points(Bt)
        pa, hA2 = raw_patches(A, hA)
        pb, hB2 = raw_patches(Bt, hB)
        keep = inside(hA2, to_new_t, Bt.shape)
        mh = match(pa[keep], pb)
        gh = correct_matches(mh, hA2[keep], hB2, to_new_t, lambda j: 3)
        kb, db = sift(Bt)
        keep_s = inside(kA, to_new_t, Bt.shape)
        ms = match(dA[keep_s], db)
        gs = correct_matches(ms, kA[keep_s][:, :2], kb[:, :2], to_new_t, lambda j: max(2, kb[j, 2]))
        rows[(scale, deg)] = (len(mh), int(gh), len(ms), int(gs))
        print("scale %.1f, rotation %2d deg: Harris+patch %3d matches, %3d correct | SIFT %3d matches, %3d correct" %
              ((scale, deg) + rows[(scale, deg)]))

    try:
        import cv2
        sf = cv2.SIFT_create()
        u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
        cA, cdA = sf.detectAndCompute(u8(A), None)
        cB, cdB = sf.detectAndCompute(u8(B), None)
        pA = np.array([(k.pt[0], k.pt[1], k.size / 2, 0) for k in cA])
        pB = np.array([(k.pt[0], k.pt[1], k.size / 2, 0) for k in cB])
        keep = inside(pA, to_new, B.shape)
        mc = match(cdA[keep], cdB)
        gc = correct_matches(mc, pA[keep][:, :2], pB[:, :2], to_new, lambda j: max(2, pB[j, 2]))
        print("OpenCV %s SIFT, same test: %d keypoints in A, repeatability %.2f, %d matches, %d correct" %
              (cv2.__version__, len(cA), repeatability(pA[keep], pB, to_new, 0.6), len(mc), gc))
    except (ImportError, AttributeError):
        print("(OpenCV SIFT not available: cross-check skipped)")

    # --- checks
    assert abs(sigma0 * 2 ** (s / s) - 3.2) < 1e-9
    assert counts["edge test"] < counts["contrast"] and 100 < len(kA) < 400
    assert repeatability(kA[ins], kB, to_new, 0.6) > 0.5 and good > 0.85 * len(m) and abs(turn + 25) < 5
    assert np.abs(d1 - d2).max() < 1e-6 and gf > 0.9 * len(mf) and len(mf) > 100
    assert rows[(1.0, 0)][1] > 100 and rows[(1.0, 25)][1] <= 3 and rows[(0.6, 25)][1] <= 3
    assert rows[(1.0, 25)][3] > 100 and rows[(0.6, 25)][3] > 100 and rows[(0.6, 25)][3] > 0.85 * rows[(0.6, 25)][2]
    print("all checks passed")
```

## 2.3.2.7 Try it yourself

1. For `s = 3` and `sigma0 = 1.6`, what is `sigma` of the fourth image of an octave, and why does the next octave start from it?
2. The edge test keeps a point if `trace^2 / det < (r + 1)^2 / r` with `r = 10`. What does a point whose two principal curvatures differ by a factor of 3 give, and one with a factor of 15? Which is kept?
3. How many numbers does a descriptor with a 2 x 2 grid of cells and 8 orientation bins hold, and what would you expect to lose or gain compared with 4 x 4?
4. An image is multiplied by 3 (and clipped nowhere). Reasoning it through, which parts of the pipeline change, and which do not?

**Solutions.**

1. The images are at `1.6 x 2^(i/3)`, so the fourth (index 3) is at `1.6 x 2 = 3.2`, twice `sigma0`. Keeping every second pixel halves the image width and height, which halves all lengths measured in pixels, so what was a blur of 3.2 now looks like a blur of 1.6 on the new grid. The next octave can therefore reuse the same incremental blurs. This is the saving of the pyramid in 2.2.7.
2. With curvature ratio `a` the test value is `(a + 1)^2 / a`: for 3 it is 16 / 3 = 5.33, below the threshold `(11)^2 / 10 = 12.1`, so the point is kept; for 15 it is 256 / 15 = 17.07, above it, so the point is rejected as edge-like. The threshold corresponds to a ratio of about 10.
3. 2 x 2 x 8 = 32 numbers. You gain speed and memory (a quarter of the size) and lose spatial detail: the descriptor can no longer tell apart patterns that differ only in where inside the patch the gradients sit. Lowe reports a 4 x 4 array with 8 orientations performed best among the layouts he tried.
4. The DoG values and gradient magnitudes triple. The contrast threshold of 0.03 is absolute, so more extrema pass it (a brighter-contrast image gets more keypoints), while the edge test (a ratio) and the orientations (peak positions) do not change. The descriptor, normalized to unit length, does not change. This is also why the page tested gain and offset on the descriptor alone, rather than on the full keypoint list.

A scale-invariant feature is two pieces of bookkeeping glued together: find each point's own size and direction from the image itself, then describe the neighborhood in a frame built from them. Everything else in SIFT is making those two pieces stable against noise and brightness.

## Sources

- D. G. Lowe, ["Distinctive Image Features from Scale-Invariant Keypoints"](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), International Journal of Computer Vision, 60(2), 2004. Supports `sigma = 1.6`, `s` intervals per octave with `k = 2^(1/s)` and `s + 3` blurred images, the difference-of-Gaussians approximation to `(k - 1) sigma^2` times the Laplacian of the Gaussian, the 3 x 3 x 3 extremum test, the contrast threshold of 0.03 and edge threshold `r = 10`, image doubling and the assumed blur of 0.5, the 36-bin orientation histogram with a Gaussian window of `1.5 sigma` and the 80% rule for extra keypoints, the parabola fit through the three histogram bins around each peak, the Gaussian weighting of the descriptor samples with `sigma` equal to half the descriptor window width, the 4 x 4 x 8 descriptor with trilinear interpolation, unit-length normalization with a clip at 0.2, and the ratio test at 0.8. The text was read from the author's PDF.
- OpenCV, `cv2.SIFT_create`, used only as an outside comparison, run locally (OpenCV 4.10.0). The online documentation returned HTTP 403 to this tool, so no OpenCV documentation is quoted.
- NumPy, [numpy.add.at](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html) and [numpy.bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html). Support the unbuffered accumulation and the weighted histogram counting used in the code.

The synthetic scene, the transformations (60% size, 25 degrees, noise of 2), the tolerances and all counts are illustrative, measured on one scene with fixed seeds. The comparison with Harris corners and raw patches tests that particular pairing, not corner detection in general. Repeatability and match counts depend on the image content and on thresholds.

Verified on: 2026-12-11
