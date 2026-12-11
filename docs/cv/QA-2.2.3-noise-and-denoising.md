# 2.2.3 Noise Types (Gaussian, Salt-and-Pepper) and Denoising Filters (Median, Bilateral)

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It uses the sliding window from [2.2.1](QA-2.2.1-convolution-sliding-window.md) and the Gaussian blur from [2.2.2](QA-2.2.2-common-kernels.md).

The dock photos are dirty in two different ways. In dim light the whole picture is grainy: every pixel is a little off, in a random direction. Separately, a few pixels in some photos are flat black or flat white regardless of the scene, like salt and pepper scattered on the label. The cause of the second kind can be stuck sensor pixels or damaged bytes during a poor upload, but the symptom is the same: an isolated pixel that has nothing to do with its neighbors.

In 2.2.2 we reached for the Gaussian blur, and it did calm the grain. This page starts by asking what it does to the speckles, and the answer is not kind. That failure motivates two smarter filters, and the same experiment will show that each one is right for one kind of dirt and wrong for the other.

## 2.2.3.1 Two kinds of dirt

**Gaussian noise** (more precisely, additive Gaussian noise) adds to every pixel a small random amount drawn from a bell curve: most pixels move a little, a few move more, and positive and negative errors are equally likely. Its single dial is the spread, the standard deviation `sigma`. Dim-light sensor grain is often modeled this way. It is an approximation: real sensor noise has several sources, and clipping at 0 and 255 bends the bell near the extremes, but the model is a good first description.

**Salt-and-pepper noise**, also called impulse noise, replaces a fraction `p` of the pixels with an extreme value: black (pepper) or white (salt). Most pixels are untouched; the corrupted ones carry no information about the scene at all.

To compare filters fairly we need a scene whose true values we know, and one number for how far a result is from the truth. Our scene is a stand-in for a dock photo: a dark background of 60, bright bars of 200 with random widths, and a bright disc. The measure is the **mean absolute error (MAE)**: the average of the absolute difference between the filtered and the clean pixel values.

```python
def gaussian_noise(img, sigma, rng):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255)

def salt_pepper(img, p, rng):
    out = img.copy()
    r = rng.random(img.shape)
    out[r < p / 2] = 0                      # pepper
    out[(r >= p / 2) & (r < p)] = 255       # salt
    return out

def mae(a, b):
    return float(np.abs(a - b).mean())
```

`rng.normal(0, sigma, shape)` draws one bell-curve value per pixel, and `np.clip` keeps the sum inside the legal range. In `salt_pepper`, `rng.random(shape)` draws one uniform number between 0 and 1 per pixel; pixels whose number falls in the lowest slice, half of `p`, become black, and those in the next half-of-`p` slice become white. We use `sigma = 15` for Gaussian noise and `p = 0.05` (5% of pixels) for salt-and-pepper, on an 80 x 240 test image. The script in 2.2.3.6 builds the scene, `make_clean`, which is not repeated here.

```text
noisy MAE: gaussian 11.96, salt-and-pepper 6.59
```

## 2.2.3.2 Why blurring is the wrong answer to speckles

Recall the exercise at the end of 2.2.1: a lone spike in `[5, 5, 50, 5, 5]`, averaged over a window of 3, became the plateau `[5, 20, 20, 20, 5]`. The average cannot tell an outlier from information, so it shares the outlier with every neighbor. With a Gaussian of sigma 1 the spike turns into `[7.4, 15.9, 23.0, 15.9, 7.4]`: lower, but smeared across five pixels.

The measurement on the test image is worse than the toy suggests. Running the Gaussian blur of 2.2.2 with sigma 1.5:

```text
gaussian 1.5   gaussian-noise  9.04  salt-pepper 11.62  damage to clean image  7.49
```

On Gaussian noise it helps, from 11.96 down to 9.04. On salt-and-pepper it makes things *worse*, from 6.59 up to 11.62, because each isolated outlier has become a gray smudge covering a whole neighborhood. And the last column is the quiet cost: even on an image with no noise at all, the blur moves the pixels by 7.49 on average, because it softens every bar edge. A good denoiser should leave a clean image alone.

## 2.2.3.3 The median: let the window vote

The trouble is that an outlier gets a vote proportional to its value. Suppose the window instead *sorts* its values and picks the one in the middle, the **median**. An extreme value, however extreme, sits at one end of the sorted list and is never the middle one unless the outliers are more than half the window. Trace the spike row with a window of 3 and edge padding. The first window is (5, 5, 5), median 5. The third is (5, 50, 5): sorted, 5, 5, 50, the middle is 5. Every window gives 5.

```text
median of spike row: [5.0, 5.0, 5.0, 5.0, 5.0]
```

The spike is gone, without a trace. The mean gave 20 here. And an edge fares well too. Take `[10, 10, 10, 40, 40, 40]`. The window around the third value is (10, 10, 40), whose median is 10, and around the fourth value (10, 40, 40), whose median is 40, so the step survives intact:

```text
median of step row:  [10.0, 10.0, 10.0, 40.0, 40.0, 40.0]
```

A window straddling an edge holds a majority from one side, and the median picks that side. Where averaging produces intermediate values that were never in the scene, the median only ever outputs values that are present in the window.

The median is not a kernel. Weighted sums obey a rule called linearity: filtering the sum of two signals gives the sum of the filtered signals. The median does not. Take `a = [1, 0, 0]` and `b = [0, 0, 1]`. Then `median(a + b)` is the median of `[1, 0, 1]`, which is 1, while `median(a) + median(b)` is 0 + 0 = 0. Since there is no list of weights that reproduces it, the kernel machinery of 2.2.1 and the separability trick of 2.2.2 do not apply. Implementation reuses only the window-gathering idea: build the `(2r+1)^2` shifted copies of the image, stack them, and take the median across the stack.

```python
def neighbors(img, r):
    H, W = img.shape
    p = np.pad(img.astype(float), r, mode="edge")
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yield dy, dx, p[r + dy:r + dy + H, r + dx:r + dx + W]

def median_filter(img, size=3):
    return np.median(np.stack([s for _, _, s in neighbors(img, size // 2)]), axis=0)
```

`neighbors` is a *generator*: a function that hands back one value at a time with `yield`, here one `(dy, dx, shifted image)` triple per offset in the window. `np.stack` piles the shifted images into one array with a new first axis of length 9 (for a 3 x 3 window), and `np.median(..., axis=0)` takes the median down that axis, which is the median of the nine window values at every pixel at once.

```text
median 3x3     gaussian-noise  5.69  salt-pepper  0.35  damage to clean image  0.23
median 5x5     gaussian-noise  4.85  salt-pepper  0.69  damage to clean image  0.70
```

On salt-and-pepper the 3 x 3 median cuts the error from 6.59 to 0.35. On Gaussian noise it also helps (11.96 to 5.69), better than the blur's 9.04, and it hardly harms a clean image (0.23, the rounded corners of bars and the disc). The 5 x 5 window removes more Gaussian noise but pays with more damage, 0.70. Pillow's `ImageFilter.MedianFilter(3)`, documented as picking the median pixel value in a window of the given size, agrees with our version exactly on this input (maximum difference 0.0, including the borders).

Two limits follow from the mechanism. A window has to be mostly clean for the vote to work. The chance that more than half of a window is corrupted is:

```text
window 9: P(majority corrupted) at 5%/20%/40% = 0.0000/0.0196/0.2666
window 25: P(majority corrupted) at 5%/20%/40% = 0.0000/0.0004/0.1538
```

At 5% noise a 3 x 3 median fails in about 3 windows per 100,000, at 20% in about 2 in 100, and at 40% in more than a quarter of windows. The second limit is the price of the vote: a bar must cover more than half of the window's width to win, which means at least (k + 1) / 2 pixels for a window k wide, and thinner features are outvoted by their background. The script checks a bar one pixel wide:

```text
median 3 of a 1-px bar: bar pixels left = 0
median 3 of a 2-px bar: bar pixels left = 2
```

A 3 x 3 median erases a barcode bar one pixel wide and keeps one two pixels wide. That matters for the thumbnails of 2.1.1 and 2.1.5, whose bars were already near that size. Running the same check with the script's `median_filter` on an image with full-height bars gives the same boundary for 5 x 5: widths 1 and 2 are erased and width 3 survives.

## 2.2.3.4 The bilateral filter: average only your lookalikes

For Gaussian grain the median works, but wastes information, since a window of nine noisy numbers carries more than its middle one. Averaging is the efficient way to remove independent noise, and averaging failed on the dock only because it mixed pixels across a bar edge. Can we keep the average but refuse to cross edges?

An edge is where neighboring values are very different. So give a neighbor a weight that depends on two things: how close it is in the image, and how close it is *in value* to the pixel being computed. Multiply the two:

weight = exp(-(distance^2) / (2 sigma_s^2)) x exp(-(value difference)^2 / (2 sigma_r^2))

The first factor is the Gaussian blur weight from 2.2.2, with spatial spread `sigma_s`. The second is new: it is 1 when the neighbor has the same value as the center pixel and falls toward 0 as the difference grows, at a rate set by `sigma_r`, the range spread. The weights are divided by their sum so the output is a weighted average. This is the **bilateral filter**, introduced by Tomasi and Manduchi as a simple scheme for edge-preserving smoothing.

Work out the numbers for our scene with `sigma_r = 30`. A neighbor that differs by 15, which is ordinary noise on a flat bar, gets a range factor of exp(-225/1800) = 0.882: it counts almost fully. A neighbor on the other side of an edge, differing by 140 (the step from 60 to 200), gets exp(-19600/1800) = 1.9e-5: it counts for nothing.

```text
bilateral range weights (sigma_r=30): diff 15 -> 0.882, diff 140 -> 1.9e-05
```

So inside a flat bar the filter averages with all its neighbors, and at an edge it averages only with the neighbors on its own side. The code adds one factor to the weighted sum of 2.2.2:

```python
def bilateral(img, r, sigma_s, sigma_r):
    f = img.astype(float)
    num, den = np.zeros_like(f), np.zeros_like(f)
    for dy, dx, s in neighbors(img, r):
        w_space = np.exp(-(dy * dy + dx * dx) / (2 * sigma_s ** 2))
        w_range = np.exp(-(s - f) ** 2 / (2 * sigma_r ** 2))
        num += w_space * w_range * s
        den += w_space * w_range
    return num / den
```

`f` is the original image, `s` the shifted copy for one neighbor offset, so `s - f` is every pixel's difference from that neighbor, computed for all pixels at once. `num` accumulates weight times value and `den` accumulates the weights, and dividing at the end normalizes. Because the weights depend on the pixel values, each pixel has its own kernel, which is why this is not a convolution and cannot be split into two passes.

```text
bilateral s30  gaussian-noise  3.47  salt-pepper  5.77  damage to clean image  0.00
bilateral s300 gaussian-noise  9.36  salt-pepper 11.35  damage to clean image  7.96
```

With `sigma_r = 30` (spatial radius 3, `sigma_s = 2`) the Gaussian-noise error falls from 11.96 to 3.47, the best of any filter here, and a clean image comes back with 0.00 damage because the edges are never averaged across. The second row shows the range dial. With `sigma_r = 300`, far above any difference in the image, the range factor is about 1 everywhere, and the filter turns back into an ordinary Gaussian blur: 9.36 against the blur's 9.04, and the same 7.96 damage. As a working rule (a heuristic, not a theorem), set `sigma_r` at about twice the noise spread, 30 for noise of 15, and well below the step heights you want to keep, 140 here. If the noise is as large as the steps, there is no setting that separates them.

## 2.2.3.5 Each filter has a blind spot

The bilateral row for salt-and-pepper deserves a second look: 5.77 against 6.59 before filtering. It hardly helped. The reason falls straight out of the weights. A pixel stuck at 255 in a region of 60 sees neighbors that all differ from it by 195, so their range weights are about zero, and the only neighbor it resembles is itself. It averages with itself and stays put. A filter that trusts similarity cannot repair a pixel that is unlike everything around it.

The reverse also holds: the median is a poor use of information on Gaussian noise, the Gaussian blur is poor at everything except plain grain on edgeless regions, and so on. The practical consequence is to find out what noise you have before choosing:

| Noise | Looks like | Reach for | Why |
|---|---|---|---|
| Gaussian grain | every pixel slightly off | bilateral (or Gaussian if edges don't matter) | averaging is the efficient estimate, bilateral avoids edge blur |
| Salt-and-pepper | isolated 0 or 255 pixels | median | outliers lose the vote |
| Both | grain plus speckles | median first, then bilateral | remove outliers before averaging can spread them |

The last row is a standard ordering argument rather than something tested on this page: averaging after the outliers are gone has nothing to smear. To diagnose, look at a flat patch: a bell-shaped histogram around the true value means grain, and spikes at exactly 0 and 255 mean impulses.

Cost is the other consideration. All three filters read every pixel of a `k x k` window, `k^2` values per output. The median also has to order them, and the bilateral filter evaluates an exponential per neighbor and cannot be split into two 1D passes. On the 80 x 240 test image, one run on the machine used for this page took about 0.0031 s for the 3 x 3 median and 0.0071 s for the 7 x 7 bilateral:

```text
80x240 image: median 3x3 0.0031 s, bilateral 7x7 0.0071 s
```

Those timings are indicative only; on a 12-megapixel photo the bilateral filter's cost per pixel is a real budget item, and production libraries use faster implementations that this page does not cover.

## 2.2.3.6 The complete reference implementation

This script needs NumPy and Pillow. It was run with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0, printed the numbers shown above, and ended with `all checks passed`. The timing line varies between runs and is not asserted.

```python
import time
from math import comb
import numpy as np
from PIL import Image, ImageFilter

def make_clean(seed=1, H=80, W=240):
    """Dark background (60), bright bars (200) of random widths, plus a bright disc."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 60.0)
    x = 6
    while x < 160:
        w = int(rng.integers(6, 16))
        img[8:48, x:x + w] = 200
        x += 2 * w
    yy, xx = np.mgrid[0:H, 0:W]
    img[(yy - 60) ** 2 + (xx - 200) ** 2 < 14 ** 2] = 200
    return img

def gaussian_noise(img, sigma, rng):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255)

def salt_pepper(img, p, rng):
    out = img.copy()
    r = rng.random(img.shape)
    out[r < p / 2] = 0                      # pepper: dead/black pixels
    out[(r >= p / 2) & (r < p)] = 255       # salt: hot/white pixels
    return out

def neighbors(img, r):
    """Yield (dy, dx, shifted copy) for every offset in a (2r+1)x(2r+1) window."""
    H, W = img.shape
    p = np.pad(img.astype(float), r, mode="edge")
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yield dy, dx, p[r + dy:r + dy + H, r + dx:r + dx + W]

def median_filter(img, size=3):
    return np.median(np.stack([s for _, _, s in neighbors(img, size // 2)]), axis=0)

def gaussian_blur(img, sigma):
    num, den = 0, 0
    for dy, dx, s in neighbors(img, int(np.ceil(3 * sigma))):
        w = np.exp(-(dy * dy + dx * dx) / (2 * sigma ** 2))
        num, den = num + w * s, den + w
    return num / den

def bilateral(img, r, sigma_s, sigma_r):
    f = img.astype(float)
    num, den = np.zeros_like(f), np.zeros_like(f)
    for dy, dx, s in neighbors(img, r):
        w_space = np.exp(-(dy * dy + dx * dx) / (2 * sigma_s ** 2))
        w_range = np.exp(-(s - f) ** 2 / (2 * sigma_r ** 2))     # small if s differs a lot from f
        num += w_space * w_range * s
        den += w_space * w_range
    return num / den

def mae(a, b):
    return float(np.abs(a - b).mean())

def majority_corrupt(n, p):
    """P(more than half of an n-pixel window is corrupted)."""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))

if __name__ == "__main__":
    x = np.array([5, 5, 50, 5, 5.]); p = np.pad(x, 1, mode="edge")
    print("median of spike row:", [float(np.median(p[i:i + 3])) for i in range(5)])
    x = np.array([10, 10, 10, 40, 40, 40.]); p = np.pad(x, 1, mode="edge")
    print("median of step row: ", [float(np.median(p[i:i + 3])) for i in range(6)])
    for width in (1, 2):                                   # a bar `width` pixels wide
        x = np.full(8, 60.0); x[3:3 + width] = 200
        p = np.pad(x, 1, mode="edge")
        y = [float(np.median(p[i:i + 3])) for i in range(8)]
        print("median 3 of a %d-px bar: bar pixels left = %d" % (width, sum(v == 200 for v in y)))
    a, b = np.array([1, 0, 0.]), np.array([0, 0, 1.])
    print("median(a+b) = %g, median(a)+median(b) = %g" % (np.median(a + b), np.median(a) + np.median(b)))
    print("bilateral range weights (sigma_r=30): diff 15 -> %.3f, diff 140 -> %.1e" %
          (np.exp(-15 ** 2 / 1800), np.exp(-140 ** 2 / 1800)))

    clean = make_clean()
    rng = np.random.default_rng(0)
    noisy_g = gaussian_noise(clean, 15, rng)
    noisy_sp = salt_pepper(clean, 0.05, rng)
    print("noisy MAE: gaussian %.2f, salt-and-pepper %.2f" % (mae(noisy_g, clean), mae(noisy_sp, clean)))
    filters = {
        "gaussian 1.5": lambda im: gaussian_blur(im, 1.5),
        "median 3x3": lambda im: median_filter(im, 3),
        "median 5x5": lambda im: median_filter(im, 5),
        "bilateral s30": lambda im: bilateral(im, 3, 2.0, 30.0),
        "bilateral s300": lambda im: bilateral(im, 3, 2.0, 300.0),
    }
    rows = {}
    for name, f in filters.items():
        rows[name] = (mae(f(noisy_g), clean), mae(f(noisy_sp), clean), mae(f(clean), clean))
        print("%-14s gaussian-noise %5.2f  salt-pepper %5.2f  damage to clean image %5.2f" % (name, *rows[name]))

    pil = np.asarray(Image.fromarray(noisy_sp.astype(np.uint8)).filter(ImageFilter.MedianFilter(3))).astype(float)
    print("max |Pillow MedianFilter(3) - mine|: %.1f" % np.abs(pil - median_filter(noisy_sp, 3)).max())
    t0 = time.perf_counter(); median_filter(noisy_g, 3); t1 = time.perf_counter()
    bilateral(noisy_g, 3, 2.0, 30.0); t2 = time.perf_counter()
    print("80x240 image: median 3x3 %.4f s, bilateral 7x7 %.4f s" % (t1 - t0, t2 - t1))
    for n in (9, 25):
        print("window %d: P(majority corrupted) at 5%%/20%%/40%% = %s" %
              (n, "/".join("%.4f" % majority_corrupt(n, q) for q in (0.05, 0.2, 0.4))))

    # --- checks
    assert np.median(a + b) != np.median(a) + np.median(b)
    assert median_filter(np.array([[60, 60, 200, 60, 60.]] * 3), 3)[1].max() == 60   # 1-px bar erased
    assert rows["median 3x3"][1] < 1.0 and rows["gaussian 1.5"][1] > mae(noisy_sp, clean)
    assert rows["bilateral s30"][0] < rows["median 3x3"][0] < rows["gaussian 1.5"][0] < mae(noisy_g, clean)
    assert rows["bilateral s30"][2] < 0.01 and rows["gaussian 1.5"][2] > 5
    assert rows["bilateral s30"][1] > 5 and abs(rows["bilateral s300"][0] - rows["gaussian 1.5"][0]) < 1
    assert np.abs(pil - median_filter(noisy_sp, 3)).max() == 0
    print("all checks passed")
```

## 2.2.3.7 Try it yourself

1. A window of 5 holds the values `12, 200, 15, 14, 13`. What are its median and its mean? Which would you trust as the true local brightness?
2. A barcode scanner needs bars as narrow as 2 pixels. Which of the three filters is risky for those bars at 3 x 3, and how much margin is there? What changes at 5 x 5?
3. Salt-and-pepper noise at 20% is hitting the dock photos, and your colleague wants a 3 x 3 median. Use the probabilities above to judge, and suggest a change.
4. For noise of spread 15 and a 140-level step, compute the range weight across the step for `sigma_r` of 30, 60 and 100. Which would you pick, and what happens if the noise doubles to 30?

**Solutions.**

1. Sorted, the values are 12, 13, 14, 15, 200, so the median is 14 and the mean is 254 / 5 = 50.8. The median 14 is the trustworthy one; the 200 is an outlier and drags the mean far above every other value.
2. A median of size k erases bars narrower than (k + 1) / 2 pixels. At 3 x 3 it keeps the 2-pixel bars, but with no margin: a thumbnail that shrinks them to 1.6 pixels (2.1.1) would lose them. At 5 x 5 the minimum is 3 pixels, so the 2-pixel bars are erased (the script's `median_filter` confirms widths 1 and 2 vanish and 3 survives). The Gaussian and bilateral filters never delete a bar, though the Gaussian softens it and lowers its contrast.
3. For 20% density, the chance that a 3 x 3 window is mostly corrupted is 0.0196, roughly one window in fifty, so about 2% of the output pixels can still be wrong. A 5 x 5 window drops that to 0.0004 (roughly 1 in 2,500), at the price of 25 reads per pixel instead of 9 and more damage to fine detail, 0.70 against 0.23 in our test. Another option is to run the 3 x 3 median twice, which removes survivors that were isolated by the first pass; test it before relying on it.
4. The range weight across the step is exp(-140^2 / (2 sigma_r^2)): about 1.9e-5 for 30, 0.066 for 60 and 0.375 for 100. At 100 each across-the-edge neighbor still counts for more than a third of an in-bar neighbor and the edge blurs; 30 is the choice, twice the noise spread. If the noise doubles to 30, the rule suggests `sigma_r` near 60, which leaks 6.6% of an across-the-edge neighbor's weight: still acceptable, but the margin between "same side" and "other side" has shrunk, and the filter will blur low-contrast edges. Noise that approaches the step height leaves no safe setting.

Noise is not one thing, and neither is its remedy. Averaging trusts every neighbor and so spreads outliers, voting ignores outliers but throws away detail, and similarity-weighted averaging keeps edges but is fooled by a pixel that resembles nothing. Look at the dirt before reaching for the filter.

## Sources

- C. Tomasi and R. Manduchi, [Bilateral Filtering for Gray and Color Images](https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/MANDUCHI1/Bilateral_Filtering.html), Proc. IEEE International Conference on Computer Vision, 1998 (web version hosted in the CVonline compendium). Supports the bilateral filter as a simple, non-iterative scheme for edge-preserving smoothing that combines closeness in the image domain with similarity in the range.
- Pillow, [ImageFilter.MedianFilter](https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html). Supports the median filter's definition (the median pixel value in a window of the given size) and the odd-size window convention used in the comparison.
- NumPy, [numpy.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html) and [numpy.random.Generator.normal](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html). Support the median-along-an-axis and Gaussian-sampling calls used in the code.

The scene (background 60, bars 200, disc), `sigma = 15`, the 5% impulse density and the filter settings are illustrative values chosen for this page, with fixed random seeds. The MAE values are measured on that one synthetic image and will differ on real photos. The "median first, then bilateral" recommendation is a conventional ordering, not tested here.

Verified on: 2026-12-11
