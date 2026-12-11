# 2.2.6 Histogram Equalization and Contrast Stretching

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It picks up the dim dock photo of [2.1.2](QA-2.1.2-bit-depth-and-dynamic-range.md), where we stretched the used range of brightness over the full scale, and keeps a promise made in its exercises: what happens to that stretch when a single pixel is wrong.

Our dim barcode photo has a new complication. The dock has a skylight, and the right-hand 30% of the frame is a patch of sunlight at about 230. The label, on the left in shadow, still has ink at 28 on paper at 40: a contrast of only 12 levels out of 255, with sensor noise of 2.5 on top. The stretch from 2.1.2 maps the darkest pixel to 0 and the brightest to 255. Applied to this photo, the brightest pixel is in the sunlight, so the label will hardly move. That is the question for this page: when brightness is crowded into one corner of the scale, what mapping spreads it out, and what does spreading cost?

## 2.2.6.1 Reading a histogram

To see how brightness is crowded, count it. A **histogram** lists, for each of the 256 levels, how many pixels have that level. NumPy computes it in one call: `np.bincount` counts how often each non-negative integer occurs in an array.

```python
def histogram(a, levels=256):
    return np.bincount(a.ravel(), minlength=levels)
```

`a.ravel()` flattens the image to a single list of values, and `minlength` makes sure that levels with no pixels still appear as zeros. For our scene the histogram has two humps: a tall narrow one between about 18 and 50 holding the shadowed 70% of the image (paper, ink and noise all packed into roughly 50 levels), and a second one near 230 holding the sunlit 30%. The range is 18 to 239, the 1st and 99th percentiles are 23 and 235, and the label's whole ink-versus-paper difference lives inside the first hump.

## 2.2.6.2 Contrast stretching, and what outliers do to it

The stretch from 2.1.2 is a straight-line mapping: choose a low value `lo` and a high value `hi`, send `lo` to 0 and `hi` to 255, and place everything between proportionally. Values outside are clipped to 0 or 255.

```python
def stretch(a, lo, hi):
    return np.clip(np.round((a.astype(float) - lo) * 255 / (hi - lo)), 0, 255).astype(np.uint8)

def percentile_stretch(a, pct=1):
    lo, hi = np.percentile(a, [pct, 100 - pct])
    return stretch(a, lo, hi)
```

`np.percentile(a, [1, 99])` returns the values below which 1% and 99% of the pixels lie. Using those as `lo` and `hi` instead of the minimum and maximum is the standard repair for outliers. First, try both on the sunlit scene. We measure the label's **contrast** (mean paper minus mean ink), the noise (spread of the paper values), and their ratio, restricted to the shadowed left part of the image where the label is.

```text
range 18..239, 1st/99th percentile 23/235
original         contrast  12.1  noise  2.51  contrast/noise 4.83  levels 50
min-max          contrast  14.0  noise  2.96  contrast/noise 4.72  levels 50
percentile 1-99  contrast  14.5  noise  3.04  contrast/noise 4.78  levels 41
```

Neither helps. Min-max lifts the contrast from 12.1 to 14.0, and the percentile version to 14.5. The percentile trick fails here for a clear reason: the sunlit region is 30% of the pixels, far more than the 1% that it clips, so the 99th percentile is still 235. The stretch is limited by an *abundant* bright region, not by outliers. Notice too that contrast and noise both grew by the same factor of about 1.16, so contrast-to-noise barely moved: a linear stretch rescales the signal and the noise together and cannot add information.

The case where the percentile does matter is the one 2.1.2 raised: a single wrong pixel. Take the same photo without the sunlit window (the label in shadow everywhere) and force one pixel to 255, as a hot sensor cell might.

```text
clean min-max        contrast  99.9  noise 20.62
hot-pixel min-max    contrast  13.1  noise  3.83
hot-pixel percentile contrast 134.2  noise 27.97
```

Clean min-max stretching gives the label a contrast of 99.9. One hot pixel drags `hi` to 255 and the same stretch gives only 13.1, as if no stretch had happened. The 1-99 percentile version gives 134.2, even more than the clean min-max, because clipping the top and bottom 1% of pixels makes `lo` and `hi` closer together, at the price of saturating those 2% of pixels: noise outliers are crushed to 0 or 255. Pillow's `ImageOps.autocontrast(img, cutoff=1)` does this percentile stretch, and the script confirms its output differs from ours by at most 1 level.

## 2.2.6.3 Equalization: let every level share the work

A linear stretch gives every level the same amount of room. But in our scene about 70% of the pixels are packed into roughly 50 levels around 40, while the 190 or so levels between 50 and 230 are nearly empty. Better to give each level room in proportion to the number of pixels that use it, so crowded stretches of the scale get widened and empty ones squeezed.

Here is the idea in plain terms. Pick a pixel with brightness `v`. The fraction of pixels that are at most as bright as `v` tells you how that pixel ranks among all pixels, a number between 0 and 1. If we set the pixel's new brightness to 255 times its rank fraction, the darkest pixels land near 0, the median pixel at 128, the brightest near 255, and equal shares of the pixels land in equal slices of the output scale. The running count of pixels at or below each level is the **cumulative distribution** (CDF), and the mapping is `new = 255 x CDF(old)`, adjusted so that the darkest level present maps to 0:

new level = round( (CDF(v) - CDF_min) x (L - 1) / (N - CDF_min) )

Here `N` is the number of pixels, `L` the number of levels (256), and `CDF_min` is the CDF value at the darkest level that occurs. A tiny example with 3-bit pixels (8 levels, 16 pixels) shows every step. Counts per level are 0, 5, 4, 3, 2, 1, 1, 0 for levels 0 to 7, so the running totals are 0, 5, 9, 12, 14, 15, 16, 16, and `CDF_min` is 5 (level 1 is the darkest present). For level 2 the mapping is (9 - 5) x 7 / (16 - 5) = 2.55, which rounds to 3. Level 3 gives (12 - 5) x 7 / 11 = 4.45, so 4; level 4 gives 5.73, so 6; level 5 gives 6.36, so 6; level 6 gives 7.

```text
counts per level: [0, 5, 4, 3, 2, 1, 1, 0]
cdf:              [0, 5, 9, 12, 14, 15, 16, 16]
level -> new:     [0, 0, 3, 4, 6, 6, 7, 7]
```

Levels 1 and 2 were adjacent and are now 3 apart: the crowded dark end spread out. But levels 4 and 5 both became 6, so two distinct inputs merged into one output. That is a first hint of what is lost, and we will measure it in a moment. The code is the formula, with the lookup table (`lut`) of new values applied to the image by indexing:

```python
def equalize_lut(a, levels=256):
    h = histogram(a, levels)
    cdf = np.cumsum(h)                              # pixels at or below each level
    cdf_min = cdf[h > 0][0]                         # count at the darkest level present
    return np.clip(np.round((cdf - cdf_min) * (levels - 1) / (a.size - cdf_min)), 0, levels - 1).astype(np.uint8)

def equalize(a, levels=256):
    return equalize_lut(a, levels)[a]
```

`np.cumsum` produces the running totals, `cdf[h > 0][0]` picks the first level that has any pixels, and `equalize_lut(a)[a]` uses every pixel value as an index into the table, converting the whole image in one step. On the sunlit scene:

```text
original         contrast  12.1  noise  2.51  contrast/noise 4.83  levels 50
equalized        contrast  90.9  noise 29.74  contrast/noise 3.06  levels 40
```

The label's contrast jumps from 12.1 to 90.9, about 7.5 times, which is what stretching could not do. But look at the other columns. Noise grew almost 12-fold, from 2.51 to 29.74, so contrast-to-noise *fell*, from 4.83 to 3.06, and the number of distinct levels in the image dropped from 50 to 40. Equalization is a monotone remapping, a one-to-one-or-merging relabeling of levels, so it cannot create information. Here it spent the output range on the crowded dark region, where its slope is steep, and that steep slope magnifies the noise even more than the signal.

Does the improved visibility help a machine? Count the pixels a simple reader gets wrong if it calls a pixel ink when its value is below a threshold, once with the fixed 128 of 2.1.2 and once with the best midpoint between the ink and paper means for that version of the image:

```text
original   wrong at fixed threshold 128:  59.0%   at the midpoint 34.0:  1.0%
min-max    wrong at fixed threshold 128:  59.0%   at the midpoint 18.5:  1.0%
equalized  wrong at fixed threshold 128:  23.8%   at the midpoint 87.5:  4.5%
```

With the fixed threshold of 128, the original is hopeless (59% wrong, as every pixel looks like ink) and equalization improves it to 23.8%, still poor, because the equalized paper sits at 133, right on the cutoff. But a reader that chooses its threshold from the image gets 1.0% wrong on the original and on the min-max stretch (the same error, since a linear map changes nothing about separability), and *4.5%* on the equalized image. Equalization makes the picture easier for a person or for a rule with a fixed cutoff, and it makes the per-pixel decision harder than it needed to be, because it amplified the noise.

Library cross-checks: OpenCV's `cv2.equalizeHist` is identical to the function above on this image. Pillow's `ImageOps.equalize` is not; it differs by up to 16 levels, which points to a different mapping formula. I did not trace it, so this page does not claim which choice is more standard.

## 2.2.6.4 Equalizing locally, with a brake

Global equalization uses one table for the whole image, and its steep slope in crowded regions is where the noise gets amplified. The standard refinement, **CLAHE** (contrast-limited adaptive histogram equalization), makes two changes. It splits the image into rectangular tiles and equalizes each with its own histogram, and it limits how steep each tile's mapping can become, which limits the noise amplification (the standard formulation clips each histogram bin at the limit before the CDF is formed). OpenCV's documentation describes `clipLimit` as the contrast-limiting threshold and `tileGridSize` as the size of the tile grid.

```text
CLAHE clipLimit  4.0 tiles (4, 4): contrast  50.0  noise 11.24  contrast/noise 4.45
CLAHE clipLimit 40.0 tiles (4, 4): contrast 118.2  noise 45.16  contrast/noise 2.62
```

With a limit of 4 the label's contrast rises from 12.1 to 50.0, noise only from 2.5 to 11.2, and contrast-to-noise stays at 4.45, much closer to the original's 4.83 than global equalization's 3.06. With a limit of 40, which barely limits anything, the contrast reaches 118 but noise reaches 45 and the ratio is the worst of all, 2.62. The clip limit is therefore a dial between visibility and noise. These are measurements on this one scene with OpenCV 4.10.0, and a good setting depends on the image.

## 2.2.6.5 Choosing

| Method | Mapping | Good for | Watch out for |
|---|---|---|---|
| Min-max stretch | linear, from the extremes | a clean image that uses a narrow range | one outlier pixel ruins it |
| Percentile stretch | linear, from percentiles | the same, with outliers | clips the tails; cannot help when a bright region is large |
| Equalization | nonlinear, from the CDF | making detail visible in a crowded range | amplifies noise, merges levels, changes what a pixel value means |
| CLAHE | local, with a slope limit | uneven lighting, where detail matters | tile and clip settings need tuning |

An equalized or CLAHE image is for looking at or for fixed-threshold rules; measurements that depend on absolute brightness (calibrated intensities, for example) lose their meaning after a nonlinear, image-dependent remapping. If a later step can adapt its own threshold, as the reader in 2.2.5 did with the black-hat, it may do better on the untouched image.

## 2.2.6.6 The complete reference implementation

This script needs NumPy and Pillow; the OpenCV lines run only if `cv2` is installed. It was run with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0 (OpenCV 4.10.0 for the optional lines) and ended with `all checks passed`.

```python
import numpy as np

def make_scene(seed=3, H=80, W=240):
    """Dim label (paper 40, ink 28, so contrast 12) on the left, sunlit window (230) on the right."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 40.0)
    ink = np.zeros((H, W), bool)
    x, is_bar = 6, True
    while x < 160:
        w = int(rng.integers(6, 16))
        if is_bar:
            ink[8:72, x:x + w] = True
        x, is_bar = x + w, not is_bar
    img[ink] = 28.0
    img[:, 168:] = 230.0
    img += np.random.default_rng(seed + 1).normal(0, 2.5, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8), ink

def histogram(a, levels=256):
    return np.bincount(a.ravel(), minlength=levels)

def stretch(a, lo, hi):
    """Linear map: lo -> 0, hi -> 255, values beyond are clipped."""
    return np.clip(np.round((a.astype(float) - lo) * 255 / (hi - lo)), 0, 255).astype(np.uint8)

def percentile_stretch(a, pct=1):
    lo, hi = np.percentile(a, [pct, 100 - pct])
    return stretch(a, lo, hi)

def equalize_lut(a, levels=256):
    h = histogram(a, levels)
    cdf = np.cumsum(h)                              # pixels at or below each level
    cdf_min = cdf[h > 0][0]                         # count at the darkest level present
    return np.clip(np.round((cdf - cdf_min) * (levels - 1) / (a.size - cdf_min)), 0, levels - 1).astype(np.uint8)

def equalize(a, levels=256):
    return equalize_lut(a, levels)[a]

def summary(a, ink, paper):
    a = a.astype(float)
    contrast, noise = a[paper].mean() - a[ink].mean(), a[paper].std()
    return contrast, noise, contrast / noise, len(np.unique(a))

if __name__ == "__main__":
    tiny = np.repeat(np.arange(8), [0, 5, 4, 3, 2, 1, 1, 0]).reshape(4, 4)      # 16 pixels, 3-bit levels
    print("counts per level:", histogram(tiny, 8).tolist())
    print("cdf:             ", np.cumsum(histogram(tiny, 8)).tolist())
    print("level -> new:    ", equalize_lut(tiny, 8).tolist())

    photo, ink = make_scene()
    paper = ~ink
    paper[:, 160:] = False
    ink = ink & (np.arange(photo.shape[1])[None, :] < 160)
    print("range %d..%d, 1st/99th percentile %.0f/%.0f" % (photo.min(), photo.max(), *np.percentile(photo, [1, 99])))
    results = {}
    for name, img in (("original", photo),
                      ("min-max", stretch(photo, photo.min(), photo.max())),
                      ("percentile 1-99", percentile_stretch(photo)),
                      ("equalized", equalize(photo))):
        results[name] = summary(img, ink, paper)
        print("%-16s contrast %5.1f  noise %5.2f  contrast/noise %.2f  levels %d" % ((name,) + results[name]))

    def error_rate(a, thr):
        """Share of ink/paper pixels a reader gets wrong if it calls (value < thr) ink."""
        a = a.astype(float)
        return ((a[ink] >= thr).sum() + (a[paper] < thr).sum()) / (ink.sum() + paper.sum())
    reader = {}
    for name, img in (("original", photo), ("min-max", stretch(photo, photo.min(), photo.max())), ("equalized", equalize(photo))):
        mid = (img[ink].mean() + img[paper].mean()) / 2
        reader[name] = (error_rate(img, 128), error_rate(img, mid))
        print("%-10s wrong at fixed threshold 128: %5.1f%%   at the midpoint %.1f: %4.1f%%" %
              (name, 100 * reader[name][0], mid, 100 * reader[name][1]))

    # a dim photo with no window, plus ONE hot pixel
    quiet = photo.copy()
    quiet[:, 168:] = np.clip(np.round(40 + np.random.default_rng(9).normal(0, 2.5, (80, 72))), 0, 255)
    hot = quiet.copy()
    hot[0, 0] = 255
    for name, img in (("clean min-max", stretch(quiet, quiet.min(), quiet.max())),
                      ("hot-pixel min-max", stretch(hot, hot.min(), hot.max())),
                      ("hot-pixel percentile", percentile_stretch(hot))):
        results[name] = summary(img, ink, paper)
        print("%-20s contrast %5.1f  noise %5.2f" % (name, *results[name][:2]))

    from PIL import Image, ImageOps
    pil_ac = np.asarray(ImageOps.autocontrast(Image.fromarray(photo), cutoff=1)).astype(int)
    pil_eq = np.asarray(ImageOps.equalize(Image.fromarray(photo))).astype(int)
    print("Pillow autocontrast(cutoff=1) vs percentile stretch: max diff %d" % np.abs(pil_ac - percentile_stretch(photo)).max())
    print("Pillow equalize vs mine: max diff %d" % np.abs(pil_eq - equalize(photo)).max())
    try:
        import cv2
        print("OpenCV %s equalizeHist identical to mine: %s" % (cv2.__version__, bool((cv2.equalizeHist(photo) == equalize(photo)).all())))
        for clip, grid in ((4.0, (4, 4)), (40.0, (4, 4))):
            out = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(photo)
            c, n, cn, lv = summary(out, ink, paper)
            print("CLAHE clipLimit %4.1f tiles %s: contrast %5.1f  noise %5.2f  contrast/noise %.2f" % (clip, grid, c, n, cn))
    except ImportError:
        print("(OpenCV not installed: equalizeHist/CLAHE cross-check skipped)")

    # --- checks
    assert equalize_lut(tiny, 8).tolist() == [0, 0, 3, 4, 6, 6, 7, 7]
    assert results["min-max"][0] < 1.3 * results["original"][0] and results["percentile 1-99"][0] < 1.3 * results["original"][0]
    assert results["equalized"][0] > 5 * results["original"][0] and results["equalized"][2] < results["original"][2]
    assert results["hot-pixel min-max"][0] < 0.2 * results["clean min-max"][0] and results["hot-pixel percentile"][0] > results["clean min-max"][0]
    assert np.abs(pil_ac - percentile_stretch(photo)).max() <= 1
    assert reader["original"][0] > 0.5 and reader["equalized"][0] < reader["original"][0]
    assert reader["equalized"][1] > 2 * reader["original"][1]
    print("all checks passed")
```

## 2.2.6.7 Try it yourself

1. With `lo = 23` and `hi = 235`, what do the ink (28) and paper (40) values become under the stretch? What contrast does that give?
2. A 3-bit image of 16 pixels has counts 3, 3, 2, 0, 0, 0, 4, 4 for levels 0 to 7. Compute the equalization table by hand. Which output levels are used?
3. Equalization turned our contrast of 12 into 91 but the noise-limited reader got worse. Explain in terms of what the mapping does to the ink and paper levels, and say what would help.
4. Why can equalizing the 8-bit dim photo of 2.1.2 not bring back the detail lost to the 14 distinct levels it had?

**Solutions.**

1. Ink: (28 - 23) x 255 / 212 = 6.0. Paper: (40 - 23) x 255 / 212 = 20.4. The contrast is about 14.4, only 1.2 times the original 12. The window is what keeps `hi` at 235, as the main text says.
2. Cumulative counts are 3, 6, 8, 8, 8, 8, 12, 16 and `CDF_min` is 3, so the factor is 7 / 13. Level 0 maps to 0, level 1 to round(3 x 7/13) = round(1.6) = 2, level 2 to round(5 x 7/13) = round(2.7) = 3, and level 6 to round(9 x 7/13) = round(4.8) = 5, level 7 to round(13 x 7/13) = 7. The table is `[0, 2, 3, 3, 3, 3, 5, 7]`; levels 3 to 5 are never used, so their entries are unimportant. Used output levels are 0, 2, 3, 5 and 7, so the output has gaps, since equalization spreads existing levels apart instead of creating new ones.
3. The mapping's slope is steepest where levels are most crowded, which is exactly where the ink, the paper and the noise all live. It stretches the noise by the same steep slope as the signal, and rounding and merging distort the shape of the distribution on top of that, so the separation per unit of noise went down (3.06 against 4.83). What would help is a limit on the slope, which is what CLAHE's clip limit does, or smoothing the noise first (2.2.2 and 2.2.3) so there is less to amplify.
4. A mapping gives every input level exactly one output level, so pixels that shared a level before still share one, and equalization can only move whole levels apart or merge them. The 14 distinct values it had stay 14 or fewer. The detail was already gone when the sensor rounded the brightness (2.1.5); only a better capture can bring it back.

Spreading brightness out is easy and nearly free; what it cannot do is create distinctions the camera never recorded, and it spends the noise budget as freely as the signal. Reach for it when a person or a fixed rule needs to see the structure, and leave the pixels alone when a later step can handle the original.

## Sources

- Pillow, [ImageOps: autocontrast and equalize](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html). Support the existence and purpose of the percentile-based `autocontrast` (with a `cutoff`) and of `equalize`. The agreement of `autocontrast(cutoff=1)` with the percentile stretch and the difference of `equalize` from this page's version were measured, not taken from the documentation.
- OpenCV, `cv2.equalizeHist` and `cv2.createCLAHE`, run locally (OpenCV 4.10.0); the CLAHE parameter descriptions come from its shipped docstring because the online documentation returned HTTP 403 to this tool. The bin-clipping mechanism is the standard CLAHE formulation and was not checked against OpenCV's source here.
- NumPy, [numpy.bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html), [numpy.cumsum](https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html) and [numpy.percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html). Support the histogram, running-total and percentile calls used here.

The scene (paper 40, ink 28, window 230, noise 2.5), the hot-pixel experiment and all contrast, noise and error figures are illustrative and come from one synthetic image with fixed random seeds. The statement that the dock's contrast-to-noise falls under equalization is a measurement on that image, not a general law, and the CLAHE settings shown are not recommendations.

Verified on: 2026-12-11
