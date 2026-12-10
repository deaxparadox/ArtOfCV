# 2.1.5 Sampling and Quantization (Nyquist Intuition)

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.1 Digital Image Representation. It continues the parcel-label scenario from [2.1.4](QA-2.1.4-image-formats-and-compression.md).

Two oddities keep showing up on the dashboard. The first is the one we have been circling since [2.1.1](QA-2.1.1-pixels-resolution-aspect-ratio.md): when a photo is shrunk to a thumbnail, the narrowest barcode bars shrink to about 1.6 pixels and the barcode becomes unreliable. The second is new. Photos of the striped safety tape on the warehouse floor sometimes show slow, wavy bands in the thumbnail that are not on the real tape at all.

The two oddities are one phenomenon seen from two sides. A photo is a *sample* of the scene, one number per grid position and per brightness level. Section 2.1.1 fixed what the grid is and 2.1.2 what the numbers can hold. This page asks how fine both must be, and what happens when they are not fine enough.

## 2.1.5.1 What a pixel records

A real sensor cell does not look at a mathematical point. It collects light over its small square, so the stored number is closer to an *average over the pixel's width* than to the brightness at one spot. Taking a continuous scene and recording it as a grid of such values is **sampling**. Rounding each value to one of 256 levels is **quantization**. They are separate steps with separate consequences, so we take them one at a time, starting with the grid.

Take one barcode bar that is *m* pixels wide and ask: what does the best-placed pixel record? If the bar happens to line up with a pixel, that pixel is fully covered and reads fully dark. If the bar straddles the boundary between two pixels, each is only partly covered and neither is fully dark. Which case occurs depends on where the bar starts, which is chance, because each bar in a barcode sits at a different offset. The function below measures this. A bar starts at position `start` pixels and has width `m`; pixel *k* spans from *k* to *k*+1; the overlap of two intervals is the smaller right end minus the larger left end:

```python
import numpy as np

def best_coverage(m, start):
    k = np.arange(-1, int(m) + 3)                     # pixel k spans [k, k+1]
    overlap = np.minimum(start + m, k + 1) - np.maximum(start, k)
    return max(0.0, overlap.max())

def coverage_stats(m, n=1000):
    cov = np.array([best_coverage(m, s) for s in np.arange(n) / n])
    return cov.min(), (cov > 0.999).mean()
```

`np.minimum` and `np.maximum` compare element by element across the array of candidate pixels `k`, and `overlap.max()` picks the best pixel. `coverage_stats` slides the bar across 1000 start positions inside one pixel and reports the worst best-pixel coverage and the share of positions where a pixel is fully covered.

```text
bar 0.80 px: worst best-pixel coverage 0.40, full in 0% of positions
bar 1.00 px: worst best-pixel coverage 0.50, full in 0% of positions
bar 1.57 px: worst best-pixel coverage 0.79, full in 57% of positions
bar 2.00 px: worst best-pixel coverage 1.00, full in 100% of positions
bar 3.00 px: worst best-pixel coverage 1.00, full in 100% of positions
```

The table has a simple geometry behind it. A one-pixel-wide window fits entirely inside a bar of width *m* at every offset only when *m* is at least 2, because the bar can start just past a pixel boundary and then needs a full pixel of room after the next boundary. At *m* = 1.57 a full pixel fits for 57% of offsets, which is *m* - 1, and in the other 43% the best pixel is only about 79% covered. At *m* = 1 a bar is at best half-covered at the worst offset, and below 1 no pixel can ever be fully covered.

That is the rule of thumb promised in 2.1.1, stated properly: two pixels per bar is the width at which the *best-placed pixel is guaranteed to be fully dark or fully light*. Below it, whether a given bar reads cleanly depends on where it happens to fall. Our 1.57-pixel thumbnail bars are in that gray zone: still visible in an ideal, noise-free image (worst case 0.79 dark), but a coin flip on whether they keep full contrast, and thin margins are exactly what sensor noise and a fixed threshold punish.

## 2.1.5.2 The Nyquist idea

Bars are one pattern; the general question is how fine a *repeating* pattern a grid can hold. Describe a repeating pattern by its **frequency**: how many full cycles of it fit in one pixel's width. Stripes that repeat every 4 pixels have a frequency of 1/4 = 0.25 cycles per pixel. For a barcode, one cycle is one bar plus one gap, so modules of width *m* give a period of 2*m* pixels and a frequency of 1/(2*m*).

The sampling theorem, stated by Shannon (Theorem 13 of his 1948 paper) for signals in time and applying to positions in an image in the same way, says that a signal containing no frequencies above W is completely determined by samples taken at a rate of 2W per unit. Turned around for a grid with one sample per pixel: the finest pattern it can represent has *fewer than* 0.5 cycles per pixel. That limit, 0.5 cycles per pixel, is the **Nyquist frequency**, and it is the intuition behind "you need more than two samples per cycle". Two samples per cycle exactly is the knife edge; our table at *m* = 1 (period 2 pixels, exactly 0.5 cycles per pixel) shows what happens there, with a bar's best pixel only half covered at the worst offset.

So the theory sets a floor at *m* > 1 pixel per module, and the practical analysis above sets the comfortable margin at *m* ≥ 2. They agree: the floor is what is theoretically representable, and the margin is what you want when each bar lands at an unknown offset and noise is present.

## 2.1.5.3 Aliasing: when the grid lies

What happens to a pattern *above* the limit? It does not vanish. It reappears as a lower-frequency pattern that was never in the scene. This is **aliasing**, and it is the wavy tape on the dashboard.

Start with a pure wave. The function below builds a sine wave of frequency `f` cycles per pixel sampled once per pixel, and finds the frequency that the data appear to contain, using the fast Fourier transform (`np.fft.rfft`, which measures how much of each frequency a signal contains; `np.fft.rfftfreq` gives the frequency each result slot stands for):

```python
def seen_frequency(f, n=256):
    s = np.sin(2 * np.pi * f * np.arange(n))              # one sample per pixel
    return np.fft.rfftfreq(n)[np.abs(np.fft.rfft(s)).argmax()]
```

```text
true 0.3 cycles/px, seen at 0.301
true 0.9 cycles/px, seen at 0.102
```

A 0.3 cycles-per-pixel wave is below the limit of 0.5 and is reported correctly (the 0.001 is the resolution of the frequency bins). A 0.9 wave, above the limit, is reported as about 0.1: samples spaced one pixel apart cannot tell 0.9 from 0.1 because the wave at 0.9 advances nearly a full cycle between samples and so looks like it barely moved. In general a frequency above the limit folds to its distance from the nearest whole number of cycles per sample.

Now the tape. Make stripes with a period of 3.9 pixels (a frequency of 1/3.9 = 0.256) and shrink them by 4 in two ways. Naive decimation keeps every fourth pixel. The new sampling has one sample per 4 original pixels, so the stripes sit at 0.256 x 4 = 1.026 cycles per new sample, just above one whole cycle, and fold to about 0.026 cycles per sample: a pattern repeating every 1/0.026, about 39 samples. A slow band appears.

```python
from PIL import Image

def stripes(width=4000, period=3.9):
    x = np.arange(width) + 0.5
    return ((np.floor(x / (period / 2)).astype(int) % 2 == 0) * 255).astype(np.uint8)

naive = stripes()[::4].astype(float)
spec = np.abs(np.fft.rfft(naive - naive.mean()))
print("naive period: %.1f samples" % (1 / np.fft.rfftfreq(len(naive))[spec.argmax()]))
```

`stripes()[::4]` is the slice that keeps every fourth element, and subtracting the mean before the transform removes the constant brightness so the peak found is the stripe pattern.

```text
naive period: 38.5 samples
```

The measured 38.5 matches the predicted 39. Nothing in the scene repeats every 38.5 samples; the grid invented it.

The cure follows from the cause. Detail finer than the new grid can hold must be removed *before* sampling, which means averaging each pixel over the area it will represent. Pillow offers different resampling filters, and its documentation includes a table comparing their downscaling quality, in which `NEAREST` has no downscaling rating and `LANCZOS` rates highly. Compare them on the same stripes shrunk from 4000 to 1000 pixels wide:

```python
img = Image.fromarray(np.tile(stripes(), (8, 1)))          # 3.9-px stripes
for name, rs in (("NEAREST", Image.NEAREST), ("BOX", Image.BOX), ("LANCZOS", Image.LANCZOS)):
    row = np.asarray(img.resize((1000, 8), rs))[0].astype(float)
    print("%-8s std %.1f  range %d..%d" % (name, row.std(), row.min(), row.max()))
```

`np.tile(stripes(), (8, 1))` stacks 8 identical rows, since Pillow wants a 2D image. `std` is the standard deviation, a measure of how much the values vary.

```text
NEAREST  std 127.5  range 0..255
BOX      std 14.0  range 128..191
LANCZOS  std 10.2  range 121..163
```

`NEAREST` just picks pixels, like our slicing: the result swings the full range 0 to 255 and is full of invented bands. `BOX` averages the covered pixels, and the result sits in a calm gray between 128 and 191, close to the true average brightness of the stripes. `LANCZOS` does something similar with a smoother weighting. Gray is the honest answer: at this size the stripes cannot be resolved, so the thumbnail shows their average rather than a fake pattern.

The resizes in 2.1.1 called `Image.resize` without naming a filter. `Image.resize` takes a `resample` argument, and when shrinking it is worth choosing explicitly a filter that averages rather than `NEAREST`. Even the best filter cannot recover a barcode whose bars are under about 2 pixels, so the real fix for the dock is to decode the barcode at full resolution (or from a crop) before thumbnailing.

## 2.1.5.4 Quantization: the cost of rounding

Now the other axis. Rounding a brightness to the nearest multiple of a step size can be off by at most half a step, and the error is, for smoothly varying data, spread evenly between -step/2 and +step/2. The standard deviation of an evenly spread error of width *step* is step divided by the square root of 12. Check this against random brightnesses:

```python
rng = np.random.default_rng(0)
v = rng.uniform(0, 255, 100000)
for step in (1, 16, 64):
    e = np.round(v / step) * step - v
    print("step %2d: error std %.2f, step/sqrt(12) %.2f" % (step, e.std(), step / 12 ** 0.5))
```

```text
step  1: error std 0.29, step/sqrt(12) 0.29
step 16: error std 4.63, step/sqrt(12) 4.62
step 64: error std 18.51, step/sqrt(12) 18.48
```

The measured error matches the formula. At 8 bits the step is 1 level, so the error is 0.29 levels: far below the sensor noise (3 levels) in our earlier synthetic photos, so 8 bits is rarely what limits a well-exposed photo. The dim dock photo from 2.1.2 is the exception: it used 14 distinct levels, which behaves like a coarse step on the scene's real brightness, and stretching it afterwards could not add levels back.

The visible symptom of coarse steps is **banding**: a smooth gradient turns into visible stripes of flat color. Quantize a smooth ramp to 8 and to 3 bits:

```python
grad = np.linspace(0, 255, 1024)
levels = {b: len(np.unique(np.round(grad / 255 * (2 ** b - 1)))) for b in (8, 3)}
print("gradient levels:", levels)
```

```text
gradient levels: {8: 256, 3: 8}
```

At 3 bits a gradient is only 8 distinct shades, each step 36 levels wide, which is why low-bit images show stripes in skies and walls. Sampling errors invent structure that is not there; quantization errors flatten structure that is.

## 2.1.5.5 The complete reference implementation

The script needs NumPy and Pillow. It was run with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0, printing the numbers shown above and then `all checks passed`.

```python
import numpy as np
from PIL import Image

def best_coverage(m, start):
    """A bar m pixels wide starts at position `start` (in pixels). Each pixel
    records the fraction of its 1-px width the bar covers. Return the largest."""
    k = np.arange(-1, int(m) + 3)                     # pixel k spans [k, k+1]
    overlap = np.minimum(start + m, k + 1) - np.maximum(start, k)
    return max(0.0, overlap.max())

def coverage_stats(m, n=1000):
    cov = np.array([best_coverage(m, s) for s in np.arange(n) / n])
    return cov.min(), (cov > 0.999).mean()

def seen_frequency(f, n=256):
    s = np.sin(2 * np.pi * f * np.arange(n))              # one sample per pixel
    return np.fft.rfftfreq(n)[np.abs(np.fft.rfft(s)).argmax()]

def stripes(width=4000, period=3.9):
    x = np.arange(width) + 0.5
    return ((np.floor(x / (period / 2)).astype(int) % 2 == 0) * 255).astype(np.uint8)

if __name__ == "__main__":
    for m in (0.8, 1.0, 1.57, 2.0, 3.0):
        worst, full = coverage_stats(m)
        print("bar %.2f px: worst best-pixel coverage %.2f, full in %.0f%% of positions" % (m, worst, 100 * full))

    for f in (0.3, 0.9):
        print("true %.1f cycles/px, seen at %.3f" % (f, seen_frequency(f)))

    img = Image.fromarray(np.tile(stripes(), (8, 1)))          # 3.9-px stripes
    for name, rs in (("NEAREST", Image.NEAREST), ("BOX", Image.BOX), ("LANCZOS", Image.LANCZOS)):
        row = np.asarray(img.resize((1000, 8), rs))[0].astype(float)
        print("%-8s std %.1f  range %d..%d" % (name, row.std(), row.min(), row.max()))

    naive = stripes()[::4].astype(float)
    spec = np.abs(np.fft.rfft(naive - naive.mean()))
    print("naive period: %.1f samples" % (1 / np.fft.rfftfreq(len(naive))[spec.argmax()]))

    rng = np.random.default_rng(0)
    v = rng.uniform(0, 255, 100000)
    for step in (1, 16, 64):
        e = np.round(v / step) * step - v
        print("step %2d: error std %.2f, step/sqrt(12) %.2f" % (step, e.std(), step / 12 ** 0.5))

    grad = np.linspace(0, 255, 1024)
    levels = {b: len(np.unique(np.round(grad / 255 * (2 ** b - 1)))) for b in (8, 3)}
    print("gradient levels:", levels)

    # checks
    assert coverage_stats(2.0) == (1.0, 1.0) and coverage_stats(3.0)[0] == 1.0
    assert abs(coverage_stats(1.57)[0] - 0.785) < 0.01 and abs(coverage_stats(1.57)[1] - 0.57) < 0.02
    assert coverage_stats(0.8)[1] == 0.0
    assert abs(seen_frequency(0.9) - 0.1) < 0.01 and abs(seen_frequency(0.3) - 0.3) < 0.01
    box = np.asarray(img.resize((1000, 8), Image.BOX))[0].astype(float)
    near = np.asarray(img.resize((1000, 8), Image.NEAREST))[0].astype(float)
    assert near.std() > 100 and box.std() < 20
    assert 35 < 1 / np.fft.rfftfreq(len(naive))[spec.argmax()] < 42
    assert levels == {8: 256, 3: 8}
    print("all checks passed")
```

The asserts cover the three claims of the page: a bar needs 2 pixels to be fully covered at every offset (and the 1.57 case gives 0.79 and 57%), a wave above the Nyquist frequency folds to a lower one, and averaging removes the fake bands that nearest-neighbor creates.

## 2.1.5.6 Try it yourself

1. The label is 10 cm wide across 3000 of the 4032 photo columns, and the narrowest bar is 0.33 mm, which is 9.9 pixels. What is the narrowest thumbnail width that keeps this bar at 2 pixels or more?
2. A stripe pattern has 0.62 cycles per pixel. At what frequency and period does a one-sample-per-pixel image show it? Is it a faithful picture of the pattern?
3. A 12-bit sensor value (0 to 4095) is reduced to 8 bits by dividing by 16 and rounding. What is the quantization error's standard deviation in 12-bit units and in 8-bit levels?

**Solutions.**

1. The bar must be at least 2 pixels wide, so the shrink factor can be at most 9.9 / 2 = 4.95. The photo can be reduced to 4032 / 4.95 = about 815 pixels wide; 820 pixels gives a bar of 2.01 pixels. The 640-pixel thumbnail, with its 1.57-pixel bar, falls short.
2. 0.62 is above 0.5, so it folds to 1 - 0.62 = 0.38 cycles per pixel, a period of about 2.6 pixels (the function `seen_frequency(0.62)` returns 0.379). The picture shows stripes that are coarser than the real ones. It is not faithful: the true pattern is finer than the grid can represent.
3. The step is 16 in 12-bit units, so the standard deviation is 16 / sqrt(12) = 4.6 units. In 8-bit levels the step is 1, so it is 0.29 levels. The two numbers describe the same rounding; they differ only because the 8-bit scale is 16 times coarser.

A camera is a pair of rulers laid over the world, one measuring position and one measuring brightness, and each can only report what its markings are fine enough to see. Anything finer is not discarded politely: the position ruler turns it into a pattern that was never there, and the brightness ruler flattens it into steps.

This closes section 2.1. Next comes [2.2 Image Processing Operations](QA-2.2.1-convolution-sliding-window.md), which starts with the operation that averages over a neighborhood, the same operation that rescued the thumbnail here, and makes it a general tool.

## Sources

- C. E. Shannon, [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), Bell System Technical Journal, vol. 27, 1948 (reprint with corrections). Theorem 13 is the sampling theorem used here: a function containing no frequencies over W is determined by its values at points spaced 1/(2W) apart. The paper treats signals in time; applying it to image position is the standard extension and is not stated in the paper.
- Pillow, [Concepts: Filters comparison table](https://pillow.readthedocs.io/en/stable/handbook/concepts.html). Supports the existence of a downscaling-quality comparison of resampling filters, in which NEAREST carries no downscaling rating and LANCZOS rates highly. Star counts per column were not reliably readable from the extracted page, so exact ratings are not quoted.
- NumPy, [numpy.fft.rfftfreq](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfftfreq.html). Supports the frequency-bin convention (cycles per unit of the sample spacing) used in `seen_frequency`.

The 3.9-pixel stripes, the 1.57-pixel bar and the sensor-noise figure are illustrative values for this scenario. The coverage numbers assume an ideal sensor that averages exactly over a square pixel, with no lens blur or noise, so they describe the best case that real cameras only approach. The step/sqrt(12) formula assumes the rounding error is spread evenly, which holds for smoothly varying data like the random test values and not for flat regions.

Verified on: 2026-12-10
