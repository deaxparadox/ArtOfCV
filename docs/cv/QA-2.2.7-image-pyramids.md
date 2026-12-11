# 2.2.7 Image Pyramids (Gaussian, Laplacian): Multi-Scale Representation

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It rests on the shrink-without-aliasing lesson of [2.1.5](QA-2.1.5-sampling-and-quantization.md), the separable blur of [2.2.2](QA-2.2.2-common-kernels.md) and the shifted-copies loop of [2.2.1](QA-2.2.1-convolution-sliding-window.md).

Every tool in this section so far has had a hidden assumption about size. The 3 x 3 window of 2.2.1 sees structure about three pixels wide. The Gaussian of 2.2.2 smooths at one chosen scale. The morphology stamp of 2.2.5 deletes anything narrower than itself. Meanwhile the dock's phones are held at all distances, so the same label appears 100 pixels wide in one photo and 400 in the next, and we want to find the company logo on it with a 32 x 32 template.

Two problems follow. A template of one size matches the logo at only one scale. And searching a 12-megapixel photo for a template of 32 x 32 pixels means comparing 1,024 numbers at every one of about 12 million positions, over 12 billion multiplications. Both problems have the same remedy: stop looking at the photo at a single size. Keep a stack of copies at decreasing sizes and use whichever size suits the question. That stack is an image pyramid.

## 2.2.7.1 Building a Gaussian pyramid

The obvious way to make a half-size copy is to keep every second row and column. That is exactly the move that 2.1.5 showed is wrong: detail finer than the new grid turns into false patterns. Look again at the damage on a one-dimensional edge, a row of four 0s and four 255s. Skipping every other pixel gives `[0, 0, 255, 255]`, which has moved the edge by a pixel and says nothing about where inside the pair it was. First blurring and then skipping is the repair. The blur used for pyramids is a small bell-shaped kernel, five weights `[1, 4, 6, 4, 1] / 16` (they sum to 1, so brightness is preserved). At each position the output is the weighted average of five neighbors; on our row, with the ends mirrored, the blurred values are 0, 0, 15.9, 79.7, 175.3, 239.1, 255, 255, and keeping every second one gives

```text
blurred row: [0.0, 0.0, 15.9, 79.7, 175.3, 239.1, 255.0, 255.0]
pyramid step: [0.0, 15.9, 175.3, 255.0]  naive subsample: [0.0, 0.0, 255.0, 255.0]
```

The pyramid step keeps the gradual transition, with 15.9 and 175.3 recording that the edge lies between the second and third kept pixels, and the naive subsample throws that away. On the 2.1.5 stripes, a sine pattern repeating every 3.2 pixels, which is too fine for a half-size grid, the difference is large:

```text
stripes: naive subsample std 90.2, pyramid step std 9.3
```

Naive skipping leaves a strong false pattern (standard deviation 90.2), while the blurred version is nearly flat (9.3), which is the honest report that stripes this fine cannot exist at half size.

In two dimensions the blur is the separable construction of 2.2.2: the 5-tap kernel applied along rows and then along columns (the outer product of the kernel with itself gives the 5 x 5 version). Code:

```python
K5 = np.array([1, 4, 6, 4, 1]) / 16.0

def blur5(a):
    H, W = a.shape
    p = np.pad(a.astype(float), 2, mode="reflect")
    across = sum(K5[j] * p[:, j:j + W] for j in range(5))
    return sum(K5[i] * across[i:i + H, :] for i in range(5))

def reduce_(a):
    return blur5(a)[::2, ::2]

def gaussian_pyramid(a, levels):
    out = [a.astype(float)]
    for _ in range(levels):
        out.append(reduce_(out[-1]))
    return out
```

`np.pad(..., 2, mode="reflect")` extends each border by mirroring two pixels, `across` is the horizontal pass using shifted copies as in 2.2.1, and the second `sum` is the vertical pass over it. `[::2, ::2]` keeps every second row and column. `gaussian_pyramid` applies `reduce_` repeatedly, each level half the width and height of the one before. The name comes from the fact that the five-tap kernel is a close small-scale relative of the Gaussian of 2.2.2.

On the 240 x 320 test scene (60 random rectangles on a gentle gradient), four reductions give:

```text
level shapes: [(240, 320), (120, 160), (60, 80), (30, 40), (15, 20)]  pixels vs base: 1.332
```

The whole pyramid costs only 1.332 times the memory of the original. Each level has a quarter of the pixels of the one below, so the total is 1 + 1/4 + 1/16 + ..., which approaches 4/3.

## 2.2.7.2 Laplacian pyramid: storing only what each level adds

The Gaussian pyramid is redundant: level 1 is, by construction, a blurred version of level 0. What does level 0 contain that level 1 does not? Predict level 0 by enlarging level 1, then subtract the prediction from the real thing. The enlarging step, `expand`, is the reverse of `reduce_`: spread the values onto every second pixel with zeros between, then blur to fill the gaps. The inserted zeros dilute the brightness to a quarter, hence the factor 4.

```python
def expand(a, shape):
    up = np.zeros((2 * a.shape[0], 2 * a.shape[1]))
    up[::2, ::2] = a
    return (4 * blur5(up))[:shape[0], :shape[1]]

def laplacian_pyramid(a, levels):
    g = gaussian_pyramid(a, levels)
    return [g[i] - expand(g[i + 1], g[i].shape) for i in range(levels)] + [g[-1]]
```

Each detail layer `g[i] - expand(g[i + 1])` holds the fine structure that survived at one scale but is missing from the next, mostly edges, so it is mostly zero in flat regions. The last element is the small top-level Gaussian image, kept as-is. Rebuilding the image needs only additions:

```python
def collapse(lap):
    a = lap[-1]
    for detail in reversed(lap[:-1]):
        a = detail + expand(a, detail.shape)
    return a
```

```text
Laplacian reconstruction max error: 0.0e+00
share of detail values with |v| < 1, finest to coarsest: [0.73, 0.54, 0.34, 0.2]
```

The reconstruction is exact. That is not a numerical accident: each layer is defined as `g[i] - expand(g[i+1])`, so adding `expand(g[i+1])` back gives `g[i]` again, and this holds even if `expand` were a poor guesser. A better `expand` only makes the layers smaller. On this piecewise-flat scene, 73% of the finest layer's values are within 1 of zero. This sparsity is what makes the representation useful for compression, since near-zero values are cheap to store, and for blending two images smoothly, as in stitching (2.4.4). (Burt and Adelson introduced the Laplacian pyramid as a compact image code; the name is conventional, because each layer behaves like a band-pass version of the image, reminiscent of the Laplacian kernel of 2.2.2.)

## 2.2.7.3 Using it: searching coarse to fine

Back to the 12-billion-multiplication problem. **Template matching** slides the template over every position and scores each by the sum of squared differences (SSD) between the template and the window under it; the best position is the minimum. The loops follow the shifted-copies idea once more, one pass per template pixel:

```python
def ssd_map(img, tpl):
    H, W = img.shape
    h, w = tpl.shape
    out = np.zeros((H - h + 1, W - w + 1))
    for i in range(h):
        for j in range(w):
            out += (img[i:i + H - h + 1, j:j + W - w + 1] - tpl[i, j]) ** 2
    return out
```

The cost is (number of positions) x (template pixels). Shrink both image and template by 2 and the positions fall to a quarter and the template pixels to a quarter, so the cost falls to one sixteenth. At two levels down that is 256 times cheaper. The plan is then: search exhaustively at the coarsest level, where it is cheap; multiply the winning position by 2 to reach the next level; check only the few positions around it (here within 2 pixels), and repeat down to full resolution.

```python
def coarse_to_fine(img, tpl, levels=2, radius=2):
    gi, gt = gaussian_pyramid(img, levels), gaussian_pyramid(tpl, levels)
    m = ssd_map(gi[levels], gt[levels])
    pos = np.unravel_index(m.argmin(), m.shape)
    ops = m.size * gt[levels].size
    for lev in range(levels - 1, -1, -1):
        cy, cx = 2 * pos[0], 2 * pos[1]
        th, tw = gt[lev].shape
        ys, xs = max(0, cy - radius), max(0, cx - radius)
        ye = min(gi[lev].shape[0] - th, cy + radius)
        xe = min(gi[lev].shape[1] - tw, cx + radius)
        sub = gi[lev][ys:ye + th, xs:xe + tw]
        m = ssd_map(sub, gt[lev])
        q = np.unravel_index(m.argmin(), m.shape)
        ops += m.size * gt[lev].size
        pos = (ys + q[0], xs + q[1])
    return tuple(int(v) for v in pos), ops
```

`m.argmin()` finds the flat index of the smallest score and `np.unravel_index` converts it back to `(row, column)`. A position `(y, x)` at one level corresponds to `(2y, 2x)` at the next finer one, but the coarse position is only accurate to about a pixel at its own scale, hence the `radius` window of ±2 around the mapped position. `sub` is the piece of the finer image that can contain any template placement in that window, and `ops` counts multiply-adds. The test: a 32 x 32 template cut from the scene at row 96, column 144, searched in the scene with Gaussian noise of spread 10 added.

```text
full search:      found (96, 144), 61850624 multiply-adds, 0.053 s
coarse-to-fine:   found (96, 144), 279616 multiply-adds, 0.012 s
```

Both find the true position. The coarse-to-fine search does 221 times fewer multiply-adds, and about 4 times less wall-clock time in this run (0.053 s against 0.012 s; the gap is smaller than the operation count because NumPy's per-call overhead dominates at small sizes, and timings vary from run to run). This is the easy case: the template has strong structure at coarse scale. A pattern that exists only at fine detail, such as a fine texture, can vanish at the coarse level and send the search to the wrong place, and a coarse search is only as trustworthy as what survives the blur.

## 2.2.7.4 Using it: searching over scale

The same stack answers the first problem. Suppose a second photo shows the same scene from farther away, at half the size. Our 32-pixel template now matches nothing at its own size, because the logo is 16 pixels wide there. Since the template has a pyramid too, try each template level against the photo and keep the best score (the per-pixel mean of squared differences, so levels with different template sizes compare fairly).

```text
template level 0 (32, 32): best at (84, 73), mean squared difference 1021.8
template level 1 (16, 16): best at (48, 72), mean squared difference 113.8
template level 2 (8, 8): best at (93, 114), mean squared difference 264.0
```

Level 1 wins, at (48, 72), which is exactly half of the original position (96, 144): the search recovered both the scale (one halving) and the location. Its score of 113.8 is close to the floor set by the noise we added, a variance of 10 x 10 = 100, so the match is as good as noise allows; the other two levels give scores about two and nine times higher, at unrelated places. Real objects are not conveniently one half or one quarter of the template. The exercises below show what happens at one third.

## 2.2.7.5 Checking against OpenCV

OpenCV's `cv2.pyrDown` is documented to convolve the image with the 5 x 5 kernel (1/256) built from `[1, 4, 6, 4, 1]`, then downsample by rejecting even rows and columns (in the documentation's counting, which leaves the rows and columns we keep with `[::2]`), giving an output of size `(cols + 1) / 2` by `(rows + 1) / 2`. Our functions agree with it on float32 input:

```text
OpenCV 4.10.0: max |pyrDown - reduce_| 0.0e+00, max |pyrUp - expand| 1.5e-05
```

`pyrDown` matches exactly, and `pyrUp` to float32 rounding. Our `reduce_` and `expand` are the standard pyramid steps, not a variant.

## 2.2.7.6 The complete reference implementation

This script needs only NumPy; the OpenCV line runs only if `cv2` is installed. It was run with Python 3.13.11 and NumPy 2.3.5 (OpenCV 4.10.0 for the optional line) and ended with `all checks passed`. The two timings differ from run to run and are not asserted.

```python
import time
import numpy as np

K5 = np.array([1, 4, 6, 4, 1]) / 16.0                 # 5-tap smoothing kernel, weights sum to 1

def blur5(a):
    """Separable 5x5 blur (rows then columns), mirrored at the borders."""
    H, W = a.shape
    p = np.pad(a.astype(float), 2, mode="reflect")
    across = sum(K5[j] * p[:, j:j + W] for j in range(5))
    return sum(K5[i] * across[i:i + H, :] for i in range(5))

def reduce_(a):
    """One pyramid step down: blur, then keep every second row and column."""
    return blur5(a)[::2, ::2]

def expand(a, shape):
    """One step up: spread values onto every second pixel, blur to fill in.
    The factor 4 restores the brightness lost to the inserted zeros."""
    up = np.zeros((2 * a.shape[0], 2 * a.shape[1]))
    up[::2, ::2] = a
    return (4 * blur5(up))[:shape[0], :shape[1]]

def gaussian_pyramid(a, levels):
    out = [a.astype(float)]
    for _ in range(levels):
        out.append(reduce_(out[-1]))
    return out

def laplacian_pyramid(a, levels):
    g = gaussian_pyramid(a, levels)
    return [g[i] - expand(g[i + 1], g[i].shape) for i in range(levels)] + [g[-1]]

def collapse(lap):
    a = lap[-1]
    for detail in reversed(lap[:-1]):
        a = detail + expand(a, detail.shape)
    return a

def make_scene(seed=5, H=240, W=320):
    """Gray background with a slight gradient and 60 random rectangles."""
    rng = np.random.default_rng(seed)
    img = 100 + 20 * np.arange(W)[None, :] / W * np.ones((H, 1))
    for _ in range(60):
        h, w = rng.integers(8, 41, 2)
        y, x = rng.integers(0, H - h), rng.integers(0, W - w)
        img[y:y + h, x:x + w] = rng.integers(30, 231)
    return img

def ssd_map(img, tpl):
    """Sum of squared differences between tpl and every same-size window of img."""
    H, W = img.shape
    h, w = tpl.shape
    out = np.zeros((H - h + 1, W - w + 1))
    for i in range(h):
        for j in range(w):
            out += (img[i:i + H - h + 1, j:j + W - w + 1] - tpl[i, j]) ** 2
    return out

def coarse_to_fine(img, tpl, levels=2, radius=2):
    gi, gt = gaussian_pyramid(img, levels), gaussian_pyramid(tpl, levels)
    m = ssd_map(gi[levels], gt[levels])                      # exhaustive, but on the smallest level
    pos = np.unravel_index(m.argmin(), m.shape)
    ops = m.size * gt[levels].size
    for lev in range(levels - 1, -1, -1):                    # then refine a few pixels at each finer level
        cy, cx = 2 * pos[0], 2 * pos[1]
        th, tw = gt[lev].shape
        ys, xs = max(0, cy - radius), max(0, cx - radius)
        ye = min(gi[lev].shape[0] - th, cy + radius)
        xe = min(gi[lev].shape[1] - tw, cx + radius)
        sub = gi[lev][ys:ye + th, xs:xe + tw]
        m = ssd_map(sub, gt[lev])
        q = np.unravel_index(m.argmin(), m.shape)
        ops += m.size * gt[lev].size
        pos = (ys + q[0], xs + q[1])
    return tuple(int(v) for v in pos), ops

if __name__ == "__main__":
    row = np.array([0, 0, 0, 0, 255, 255, 255, 255.])
    p = np.pad(row, 2, mode="reflect")
    smooth = np.array([(K5 * p[i:i + 5]).sum() for i in range(8)])
    print("blurred row:", np.round(smooth, 1).tolist())
    print("pyramid step:", np.round(smooth[::2], 1).tolist(), " naive subsample:", row[::2].tolist())

    stripes = np.tile(127.5 + 127.5 * np.sin(2 * np.pi * np.arange(400) / 3.2), (8, 1))
    print("stripes: naive subsample std %.1f, pyramid step std %.1f" % (stripes[:, ::2].std(), reduce_(stripes).std()))

    scene = make_scene()
    gp = gaussian_pyramid(scene, 4)
    print("level shapes:", [g.shape for g in gp], " pixels vs base: %.3f" % (sum(g.size for g in gp) / scene.size))

    lap = laplacian_pyramid(scene, 4)
    err = float(np.abs(collapse(lap) - scene).max())
    print("Laplacian reconstruction max error: %.1e" % err)
    print("share of detail values with |v| < 1, finest to coarsest:",
          [round(float((np.abs(l) < 1).mean()), 2) for l in lap[:-1]])

    noisy = scene + np.random.default_rng(0).normal(0, 10, scene.shape)
    tpl = scene[96:128, 144:176]
    t0 = time.perf_counter(); m = ssd_map(noisy, tpl); t1 = time.perf_counter()
    found = tuple(int(v) for v in np.unravel_index(m.argmin(), m.shape))
    print("full search:      found %s, %d multiply-adds, %.3f s" % (found, m.size * tpl.size, t1 - t0))
    t0 = time.perf_counter(); pos, ops = coarse_to_fine(noisy, tpl); t1 = time.perf_counter()
    print("coarse-to-fine:   found %s, %d multiply-adds, %.3f s" % (pos, ops, t1 - t0))

    photo = reduce_(scene) + np.random.default_rng(1).normal(0, 10, (120, 160))   # same scene seen at half size
    tp = gaussian_pyramid(tpl, 2)
    scores = []
    for lev in range(3):
        mm = ssd_map(photo, tp[lev])
        q = tuple(int(v) for v in np.unravel_index(mm.argmin(), mm.shape))
        scores.append(mm.min() / tp[lev].size)
        print("template level %d %s: best at %s, mean squared difference %.1f" % (lev, tp[lev].shape, q, scores[-1]))

    try:
        import cv2
        a8 = scene.astype(np.float32)
        d = np.abs(cv2.pyrDown(a8) - reduce_(scene)).max()
        u = np.abs(cv2.pyrUp(cv2.pyrDown(a8)) - expand(reduce_(scene), scene.shape)).max()
        print("OpenCV %s: max |pyrDown - reduce_| %.1e, max |pyrUp - expand| %.1e" % (cv2.__version__, d, u))
    except ImportError:
        print("(OpenCV not installed: cross-check skipped)")

    # --- checks
    assert np.round(smooth[::2], 1).tolist() == [0.0, 15.9, 175.3, 255.0] and row[::2].tolist() == [0, 0, 255, 255]
    assert stripes[:, ::2].std() > 5 * reduce_(stripes).std()
    assert abs(sum(g.size for g in gp) / scene.size - 4 / 3) < 0.01
    assert err < 1e-9 and found == (96, 144) and pos == (96, 144)
    assert ops < m.size * tpl.size / 100
    assert int(np.argmin(scores)) == 1 and min(scores) < 0.2 * max(scores)
    print("all checks passed")
```

## 2.2.7.7 Try it yourself

1. A 3024 x 4032 phone photo is reduced until its short side is under 32 pixels (sizes round up when halved). How many reductions is that, and how many pixel values does the whole pyramid hold compared with the original?
2. Why does `collapse` reconstruct the image exactly even if `expand` is a poor enlargement?
3. Estimate the multiply-adds of a full-resolution search for a 64 x 64 template in that 3024 x 4032 photo, and of a coarse-to-fine search with three levels (the template is 8 x 8 at the top) and a refinement radius of 2.
4. The photo is taken at one third of the original scale. Predict which template level matches best and whether it matches as well as in the half-size case, then explain.

**Solutions.**

1. The sizes are 3024 x 4032, then 1512 x 2016, 756 x 1008, 378 x 504, 189 x 252, 95 x 126, 48 x 63, and 24 x 32, so seven reductions bring the short side under 32. The eight levels hold 16,256,910 pixel values, which is 1.3333 times the 12,192,768 of the original.
2. Each detail layer is defined as the level minus `expand` of the next level. Collapsing adds exactly that same `expand` result back, so every level returns to its original value regardless of what `expand` computed. Only the sparsity of the layers (how compressible they are) depends on the quality of `expand`.
3. Full search: there are (3024 - 63) x (4032 - 63) = 2,961 x 3,969 = 11,752,209 positions, times 4,096 taps, about 4.8 x 10^10. Coarse-to-fine: the top level image is 378 x 504, the template 8 x 8, so 371 x 497 = 184,387 positions times 64 taps is about 11.8 million, plus three refinements of 25 positions each with 256, 1,024 and 4,096 taps, about 134,000. The total is about 11.9 million, roughly 4,000 times fewer.
4. A third of the original size lies between template level 1 (half) and level 2 (quarter). Run on this scene, level 2 scored best with a mean squared difference of 184.8 at (33, 48), close to the true (32, 48), while level 1 scored 590.9 and level 0 1,154.6. Even the best match is worse than the 113.8 of the half-size case, which was near the noise floor of 100, because no level has the right scale: the residual is the scale mismatch. Pyramids with steps finer than a factor of 2 are what remove that, and this page does not build them.

An image pyramid trades one picture for a family of them, each answering a question at its own size: where, at the coarse levels, and exactly where, at the fine ones. Shrink only after blurring, or the small copies will report things that were never there.

## Sources

- OpenCV, `cv2.pyrDown` and `cv2.pyrUp`, as documented in the docstrings shipped with OpenCV 4.10.0 (read locally; the online documentation returned HTTP 403 to this tool). Support the 5 x 5 Gaussian-like kernel built from `[1, 4, 6, 4, 1]`, the output size `(cols + 1) / 2`, and the "blur then downsample" / "upsample then blur" structure.
- P. J. Burt and E. H. Adelson, ["The Laplacian Pyramid as a Compact Image Code"](https://doi.org/10.1109/TCOM.1983.1095851), IEEE Transactions on Communications, 31(4), 1983. The original description of the Laplacian pyramid. The publisher page was not readable here, so this page's description of the construction follows OpenCV's documentation and the experiments above, not a quotation from the paper.
- NumPy, [numpy.pad](https://numpy.org/doc/stable/reference/generated/numpy.pad.html) and [numpy.unravel_index](https://numpy.org/doc/stable/reference/generated/numpy.unravel_index.html). Support the mirrored padding and the position conversion used in the code.

The random-rectangle scene, noise level of 10, template position and sizes are illustrative, with fixed seeds. The operation counts are exact for these inputs, while the timings are single measurements and vary. The coarse-to-fine search succeeded on this scene; it does not guarantee success on textures that vanish at coarse scale.

Verified on: 2026-12-11
