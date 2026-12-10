# 2.2.2 Common Kernels: Gaussian/Box Blur, Sharpen, Edge

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It uses the sliding-window machinery from [2.2.1](QA-2.2.1-convolution-sliding-window.md): a kernel is a list of weights, and the output at each position is the weighted sum under the window.

Sliding a window gives us a machine with a single dial, the list of weights. This page asks which weights are worth knowing. The dock row supplies the question again. After the contrast stretch of [2.1.2](QA-2.1.2-bit-depth-and-dynamic-range.md), black bars sit near 16, white bars near 230, and the sensor noise has grown with the stretch to a spread of about 16 levels. We want to smooth that noise, then find the bar edges, and perhaps crisp the edges up afterwards. Three jobs, three kinds of kernel, and one property that tells you what each will do before you run it.

## 2.2.2.1 Box and Gaussian: two ways to smooth

We already have one smoother, the moving average, called a **box** kernel because its weights form a flat box: every neighbor counts equally. Its cost is a hard cutoff. A pixel just inside the window counts as much as the center; a pixel just outside counts for nothing. Does that abruptness matter?

To find out, we need a fair test. Two smoothers are comparable if they remove the same amount of noise. For independent noise, a kernel with weights w multiplies the noise's spread by the square root of the sum of the squared weights; call it the **noise gain**. A box of 5 has weights of 0.2, so its gain is the square root of 5 x 0.04, or 0.447. The alternative we are about to build matches this at a width parameter of 1.41, so the two remove equal noise:

```python
import numpy as np

def noise_gain(k):
    return float(np.sqrt((np.asarray(k) ** 2).sum()))
```

The alternative is the **Gaussian** kernel, whose weights follow the bell curve exp(-x^2 / (2 sigma^2)): large at the center and falling smoothly as the distance x grows. The Greek letter sigma, written `sigma` in code, sets the width. Larger sigma means a wider, flatter bell. The raw bell never reaches zero, so we cut it off at three sigma either side, which keeps about 99.7% of the weight, and rescale so the weights add to 1:

```python
def gaussian_1d(sigma, radius=None):
    r = radius or int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    w = np.exp(-x ** 2 / (2 * sigma ** 2))
    return w / w.sum()
```

`np.arange(-r, r + 1)` lists the offsets -r through r, `w` computes each offset's bell height, and dividing by `w.sum()` is what makes the weights add to exactly 1. That final step is not cosmetic: weights summing to 1 mean a flat region keeps its brightness, because a weighted average of equal numbers is that number. For sigma = 1 the radius is 3 and the seven weights are:

```text
gaussian sigma=1: [0.0044 0.054  0.242  0.3991 0.242  0.054  0.0044] sum 1.0
```

The center neighbor counts about 40%, the immediate neighbors about 24% each, and a pixel three steps away counts about 0.4%. Where the box has a cliff, the Gaussian has a slope.

Now the test. Feed each smoother a pure oscillation (a cosine) at a chosen frequency, in cycles per pixel as in [2.1.5](QA-2.1.5-sampling-and-quantization.md), and measure how much of its amplitude survives. A value of 1 means untouched, 0 means removed, and a negative value means the pattern comes out *upside down*:

```python
def gain_at(k, f, n=512):
    x = np.cos(2 * np.pi * f * np.arange(n))
    y = correlate_1d(x, k)
    mid = slice(50, n - 50)
    return float((y[mid] * x[mid]).sum() / (x[mid] ** 2).sum())
```

`correlate_1d` is the one-row version of the sliding sum from 2.2.1 (defined in the reference script below). The last line compares output with input over the middle of the signal, away from the padded ends, and returns how much of the input the output contains.

```text
noise gain: box5 0.447, gaussian(1.41) 0.447
f=0.05  box5 +0.904  gaussian +0.907
f=0.15  box5 +0.312  gaussian +0.414
f=0.30  box5 -0.247  gaussian +0.029
f=0.45  box5 +0.143  gaussian +0.000
```

Both smoothers remove the same amount of random noise, and both leave slow variation nearly alone (0.90 at f = 0.05). They differ on fast patterns. At 0.30 cycles per pixel, stripes about 3.3 pixels wide, the Gaussian leaves 3% of the pattern, but the box passes 25% of it *inverted*, so dark stripes turn faintly light. At 0.45 the box still passes 14% while the Gaussian passes none. The box's abrupt edges let some fast structure leak through and flip sign; the smooth slope of the Gaussian has no such leak. In a photo this shows up as faint ghost patterns around fine texture after a box blur, and it is the reason Gaussian smoothing is the default before edge detection.

## 2.2.2.2 The 2D Gaussian, and why it is cheap

In two dimensions the bell becomes a hill: weight(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)). Look at that exponent. Because exp(a + b) = exp(a) x exp(b), the hill factors into exp(-x^2 / 2 sigma^2) times exp(-y^2 / 2 sigma^2): a 1D bell in x times a 1D bell in y. The full kernel is the **outer product** of the 1D kernel with itself, every pair multiplied together. A kernel built that way is called **separable**, and it means one 2D smoothing equals two 1D smoothings, first along rows and then along columns.

```python
g = gaussian_1d(2.0)
k2 = np.outer(g, g)                                      # 13 x 13 kernel
full = correlate(img, k2)
sep = correlate(correlate(img, g[None, :]), g[:, None])
```

`np.outer(g, g)` builds the 13 x 13 grid of all products g[i] x g[j]. `g[None, :]` turns the list into a 1 x 13 row kernel and `g[:, None]` into a 13 x 1 column kernel, so the second line applies the row pass and then the column pass. `correlate` is the 2D shifted-slice function from 2.2.1.

```text
separable max difference: 2.8e-13, taps 169 vs 26
2-D 0.284 s, two 1-D passes 0.048 s
12 MP, 11x11: 1475324928 vs 268240896 multiply-adds
```

On a random test image the two routes agree to 3e-13, which is rounding error. The 2D kernel has 13 x 13 = 169 taps and the two passes need 13 + 13 = 26, so the work per pixel falls from the kernel's area to the sum of its two sides. That is the escape from quadratic cost hinted at in 2.2.1: an 11 x 11 smoothing of a 12-megapixel photo drops from about 1.48 billion multiply-adds to about 0.27 billion. The timing on the test image (one run, 600 x 800, on one machine) shows a sixfold gain, less than the tap ratio because each pass has fixed overhead; treat it as indicative.

You do not have to build this yourself in practice. Pillow provides `ImageFilter.GaussianBlur(radius)`, and its documentation says that `radius` is the *standard deviation* of the Gaussian, not a window half-width, and that it approximates the Gaussian with a sequence of extended box filters (the cited paper analyzes the accuracy). Compared with our exact version at sigma = 2, on an image of pure random noise (about the hardest test, since every pixel differs sharply from its neighbors), the mean difference is 0.53 gray levels and the largest is 2.59:

```text
vs Pillow GaussianBlur(2): mean abs diff 0.53, max 2.59
```

Close enough for photographs, and a reminder that a library's "Gaussian" is a design choice, not a definition. Note too that Pillow's `BoxBlur(radius)` uses radius 1 for a 3 x 3 window, a different convention again.

## 2.2.2.3 Sharpening: adding back what blurring removes

Blurring a photo removes fine detail. So the detail is what the blur took away: **detail = image - blurred image**. Adding some of that detail back on top of the original exaggerates edges, which the eye reads as sharpness. This is the **unsharp mask**, named for a darkroom technique that used a blurry negative. With an `amount` that sets how much to add back:

output = image + amount x (image - blurred image)

Every term is a kernel applied to the image, so the whole expression collapses into a single kernel. Let `ident` be the kernel with a 1 in the center and zeros elsewhere, which leaves an image unchanged. Then the sharpening kernel is `ident + amount * (ident - gaussian)`:

```python
def unsharp_kernel(sigma, amount, radius=6):
    ident = np.zeros(2 * radius + 1)
    ident[radius] = 1
    return ident + amount * (ident - gaussian_1d(sigma, radius))
```

The weights sum to 1 + amount x (1 - 1) = 1, so flat regions keep their brightness; the sharpening acts only where the image changes. Try it on a clean step from 12 to 38 that was blurred by sigma = 2, as if a soft lens had spread it, with sigma = 2 and amount = 2:

```text
sharpen kernel sum 1.0, noise gain 2.68
blurry 12.0..38.0 ramp 6 | sharpened 9.45..40.55 ramp 2
```

The "ramp" counts the samples strictly between 10% and 90% of the step, and it shrinks from 6 to 2: the edge is much crisper. But look at the extremes. The sharpened values run from 9.45 to 40.55, beyond the true 12 and 38 on either side. Those overshoots are the bright and dark **halos** you see beside strongly sharpened edges. On a `uint8` image any overshoot past 0 or 255 must be clipped, and as in 2.1.2, forgetting to do the arithmetic in floating point first wraps the values around instead.

The second number is a warning. The noise gain is 2.68, so sharpening multiplies independent noise by almost three. On the stretched dock row, with its noise of 16, that is a spread of about 43 levels. Sharpening and noise reduction pull against each other: smooth first, then sharpen only as much as the remaining noise allows.

## 2.2.2.4 Edge kernels: weights that sum to zero

Edge finders turn the smoothing idea inside out. A smoother must keep flat regions flat, so its weights sum to 1. An edge finder should output nothing on a flat region and something where brightness changes, so its weights sum to **zero**: on equal inputs, the positive and negative weights cancel exactly.

The simplest is the difference between the right and left neighbors, the kernel `[-1, 0, 1]`: an estimate of how fast brightness is changing at the center pixel. On the row `10 10 10 40 40` (with edge padding) it gives `[0, 0, 30, 30, 0]`: zero on the flat parts, and 30 at the two pixels straddling the step. A 2D relative, the **Laplacian**, adds a pixel's four neighbors and subtracts four times its own value: `[[0, 1, 0], [1, -4, 1], [0, 1, 0]]`. Its weights also sum to zero. Apply it to the patch from 2.2.1 where every row is `10 10 10 40 40`. At column 2 (value 10) the neighbors are 10 above, 10 below, 10 left and 40 right: 70 - 4 x 10 = 30. At column 3 (value 40) they are 40, 40, 10 and 40: 130 - 4 x 40 = -30.

```text
laplacian row 2: [0.0, 0.0, 30.0, -30.0, 0.0]  flat patch: 0.0
```

A positive value just before the edge, a negative one just after, and a zero crossing exactly at the transition. Where the first-derivative kernel peaks at an edge, the Laplacian flips sign across it.

Neither survives noise, and the stretched dock row shows why. Mark a pixel as an edge when `|[-1, 0, 1] response| > 40`, about a fifth of the true step height of 214. The row has 162 true bar edges. Smooth with a Gaussian of a chosen sigma first, then take the derivative:

```text
blur sigma 0: false edge samples 172, true edges found 162/162
blur sigma 1: false edge samples   0, true edges found 162/162
blur sigma 2: false edge samples   0, true edges found 162/162
blur sigma 3: false edge samples   0, true edges found 162/162
blur sigma 5: false edge samples   0, true edges found 0/162
```

"False edge samples" counts above-threshold positions more than 4 samples from any real edge. With no smoothing, noise of spread 16 produces a derivative noise of about 22, so the threshold of 40 is crossed 172 times by pure noise. A little smoothing (sigma 1 or 2) removes every false detection and still finds all 162 edges. Too much (sigma 5) flattens the steps so much that the derivative never reaches 40, and no edge is found. (A raised threshold of 60 at sigma 3 finds only 4 of 162, by the extra line the script prints: the same smoothing that was fine at threshold 40 is too much at 60.) This is the same trade as in 2.2.1: noise is bought off with sharpness, and there is a middle range where you win. Detecting edges as "derivative of a smoothed image" is the core of the Sobel and Canny operators in [2.2.4](QA-2.2.4-edge-detection.md).

The four kernels summarize into one rule of thumb:

| Kernel | Weights sum to | On a flat region | Use |
|---|---|---|---|
| Box | 1 | unchanged | quick smoothing |
| Gaussian | 1 | unchanged | smoothing without ghost patterns |
| Sharpen (unsharp) | 1 | unchanged | boost edges, amplifies noise |
| Derivative, Laplacian | 0 | zero | find change |

## 2.2.2.5 The complete reference implementation

This script needs NumPy and Pillow. It was run with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0, printed the numbers shown above, and ended with `all checks passed`. The 2D timing line varies between runs and is not asserted.

```python
import time
import numpy as np
from PIL import Image, ImageFilter

def correlate_1d(x, k):
    """Slide kernel k along x (edge-padded): out[i] = sum_j k[j] * x[i + j - r]."""
    r = len(k) // 2
    p = np.pad(x.astype(float), r, mode="edge")
    return sum(k[j] * p[j:j + len(x)] for j in range(len(k)))

def correlate(img, kernel, pad="edge"):
    """2-D version from 2.2.1: one shifted copy of the image per kernel tap."""
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * p[i:i + H, j:j + W]
    return out

def box_1d(k):
    return np.full(k, 1 / k)

def gaussian_1d(sigma, radius=None):
    r = radius or int(np.ceil(3 * sigma))                    # +-3 sigma holds ~99.7% of the weight
    x = np.arange(-r, r + 1)
    w = np.exp(-x ** 2 / (2 * sigma ** 2))
    return w / w.sum()                                       # weights sum to 1: brightness kept

def noise_gain(k):
    return float(np.sqrt((np.asarray(k) ** 2).sum()))        # factor on independent noise std

def gain_at(k, f, n=512):
    """How much of a cosine of frequency f (cycles/pixel) survives the kernel (signed)."""
    x = np.cos(2 * np.pi * f * np.arange(n))
    y = correlate_1d(x, k)
    mid = slice(50, n - 50)
    return float((y[mid] * x[mid]).sum() / (x[mid] ** 2).sum())

def unsharp_kernel(sigma, amount, radius=6):
    ident = np.zeros(2 * radius + 1)
    ident[radius] = 1
    return ident + amount * (ident - gaussian_1d(sigma, radius))

if __name__ == "__main__":
    g1 = gaussian_1d(1.0)
    print("gaussian sigma=1:", np.round(g1, 4), "sum %.1f" % g1.sum())

    b5, g14 = box_1d(5), gaussian_1d(1.41)
    print("noise gain: box5 %.3f, gaussian(1.41) %.3f" % (noise_gain(b5), noise_gain(g14)))
    for f in (0.05, 0.15, 0.30, 0.45):
        print("f=%.2f  box5 %+.3f  gaussian %+.3f" % (f, gain_at(b5, f), gain_at(g14, f)))

    rng = np.random.default_rng(0)
    g = gaussian_1d(2.0)
    k2 = np.outer(g, g)                                      # 2-D Gaussian = outer product
    img = rng.integers(0, 256, (200, 300))
    full = correlate(img, k2)
    sep = correlate(correlate(img, g[None, :]), g[:, None])
    print("separable max difference: %.1e, taps %d vs %d" % (np.abs(full - sep).max(), k2.size, 2 * len(g)))
    big = rng.integers(0, 256, (600, 800))
    t0 = time.perf_counter(); correlate(big, k2); t1 = time.perf_counter()
    correlate(correlate(big, g[None, :]), g[:, None]); t2 = time.perf_counter()
    print("2-D %.3f s, two 1-D passes %.3f s" % (t1 - t0, t2 - t1))
    print("12 MP, 11x11: %d vs %d multiply-adds" % (4032 * 3024 * 121, 4032 * 3024 * 22))
    pil = np.asarray(Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0))).astype(float)
    diff = np.abs(pil - full)[10:-10, 10:-10]
    print("vs Pillow GaussianBlur(2): mean abs diff %.2f, max %.2f" % (diff.mean(), diff.max()))

    step = np.r_[np.full(30, 12.0), np.full(30, 38.0)]
    blurry = correlate_1d(step, gaussian_1d(2.0))
    k_sharp = unsharp_kernel(2.0, 2.0)
    sharp = correlate_1d(blurry, k_sharp)
    ramp = lambda y: int(((y > 14.6) & (y < 35.4)).sum())
    print("sharpen kernel sum %.1f, noise gain %.2f" % (k_sharp.sum(), noise_gain(k_sharp)))
    print("blurry %.1f..%.1f ramp %d | sharpened %.2f..%.2f ramp %d" %
          (blurry.min(), blurry.max(), ramp(blurry), sharp.min(), sharp.max(), ramp(sharp)))

    patch = np.tile(np.array([10, 10, 10, 40, 40]), (5, 1))
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0.]])
    resp = correlate(patch, lap)
    print("laplacian row 2:", resp[2].tolist(), " flat patch:", correlate(np.full((5, 5), 7), lap)[2, 2])

    bars = np.repeat(rng.integers(0, 2, 300), 12)
    truth = np.where(bars == 1, 230.0, 16.0)
    row = truth + rng.normal(0, 16, bars.size)               # stretched dim row (2.1.2)
    edges = np.where(np.diff(bars) != 0)[0]
    far = np.abs(np.arange(bars.size)[:, None] - edges[None, :]).min(axis=1) > 4
    deriv = np.array([-1.0, 0.0, 1.0])
    results = {}
    for s in (0, 1, 2, 3, 5):
        y = row if s == 0 else correlate_1d(row, gaussian_1d(s))
        hit = np.abs(correlate_1d(y, deriv)) > 40
        found = sum(hit[max(0, e - 4):e + 5].any() for e in edges)
        results[s] = (int((hit & far).sum()), int(found))
        print("blur sigma %d: false edge samples %3d, true edges found %d/%d" % (s, *results[s], len(edges)))
    y3 = correlate_1d(row, gaussian_1d(3))
    hit60 = np.abs(correlate_1d(y3, deriv)) > 60
    found60 = sum(hit60[max(0, e - 4):e + 5].any() for e in edges)
    print("blur sigma 3, threshold 60: true edges found %d/%d" % (found60, len(edges)))

    # --- checks
    assert abs(g1.sum() - 1) < 1e-12 and abs(k_sharp.sum() - 1) < 1e-12 and abs(deriv.sum()) < 1e-12 and lap.sum() == 0
    assert abs(noise_gain(b5) - noise_gain(g14)) < 0.01
    assert gain_at(b5, 0.30) < -0.2 and 0 < gain_at(g14, 0.30) < 0.05
    assert np.abs(full - sep).max() < 1e-9 and diff.mean() < 1.0
    assert sharp.min() < 12 - 2 and sharp.max() > 38 + 2 and ramp(sharp) < ramp(blurry)
    assert resp[2, 2] == 30 and resp[2, 3] == -30 and correlate(np.full((5, 5), 7), lap)[2, 2] == 0
    assert results[0][0] > 100 and results[2] == (0, len(edges)) and results[5][1] == 0
    assert results[3] == (0, len(edges)) and found60 < len(edges) // 2
    print("all checks passed")
```

## 2.2.2.6 Try it yourself

1. A colleague builds a "box blur" from nine 1s, `np.ones((3, 3))`, and forgets to divide by 9. What happens to a flat gray image of value 100 on a `uint8` pipeline?
2. Which of these kernels is separable: the 3 x 3 box, the Laplacian `[[0,1,0],[1,-4,1],[0,1,0]]`? (A kernel is separable if it equals an outer product of one column and one row, which means every row is a multiple of the same row.)
3. A 31 x 31 Gaussian is separable. How many times fewer multiply-adds per pixel does the two-pass version need, and what do you expect to happen to the edge-detection experiment if sigma is raised to 3, with the same threshold of 40?

**Solutions.**

1. Each output is the sum of nine values of 100, which is 900. A `uint8` cannot hold that: with clipping the image saturates to 255 everywhere, without it the values wrap around to 900 mod 256 = 132. Either way the picture is destroyed. Kernels that smooth must sum to 1, and checking `kernel.sum()` is a one-line test worth running.
2. The box is separable: all three of its rows are identical, so it is the outer product of a row of 1/3s with a column of 1/3s. The Laplacian is not: its rows `[0,1,0]`, `[1,-4,1]` and `[0,1,0]` are not multiples of one another (its matrix rank is 2, where a separable kernel has rank 1). It can still be computed as a sum of two separable pieces, but not as a single pair of passes.
3. 31 x 31 = 961 taps against 31 + 31 = 62, which is 15.5 times fewer. At sigma = 3 the step response is spread wider and its peak is lower, but it still clears the threshold of 40: the script's sigma-3 line shows no false edges and all 162 found. Raise the threshold to 60 at the same sigma and only 4 of 162 survive. A threshold that works at one smoothing level does not carry over to another, so the two must be tuned together.

A kernel's behavior can be read straight off its weights: whether they sum to 1 or to 0 says whether it preserves brightness or looks for change, and how smoothly they fall away says whether it leaves ghosts. Almost every classical image operation is a choice of those numbers, plus a decision about how much noise and blur you can afford.

## Sources

- Pillow, [ImageFilter module: GaussianBlur, BoxBlur, UnsharpMask, Kernel](https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html). Supports `GaussianBlur(radius)` taking the Gaussian's standard deviation and approximating it with extended box filters, and the `BoxBlur` radius convention.
- P. Gwosdek, S. Grewenig, A. Bruhn, J. Weickert, [Theoretical Foundations of Gaussian Convolution by Extended Box Filtering](https://www.mia.uni-saarland.de/Publications/gwosdek-ssvm11.pdf), SSVM 2011. The paper Pillow's documentation points to for the accuracy of its box-filter approximation of the Gaussian.
- NumPy, [numpy.outer](https://numpy.org/doc/stable/reference/generated/numpy.outer.html). Supports the outer product used to build the 2D Gaussian from the 1D one.

The noise levels, bar colors and step heights are illustrative values continuing the dock scenario. The noise-gain formula, the cosine-response test and the separability argument are derived on the page rather than cited; the frequency responses were measured numerically with the script above.

Verified on: 2026-12-10
