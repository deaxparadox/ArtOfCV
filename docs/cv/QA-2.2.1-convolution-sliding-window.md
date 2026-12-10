# 2.2.1 Convolution as a Sliding-Window Operation

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It builds on the dim, noisy barcode row from [2.1.2](QA-2.1.2-bit-depth-and-dynamic-range.md) and the averaging idea that rescued the thumbnail in [2.1.5](QA-2.1.5-sampling-and-quantization.md).

Back to the dim loading dock. We stretched the contrast in 2.1.2 and the barcode became readable, but the stretch also magnified the sensor noise. Along one scan row the white bars no longer sit at a clean 38: they wobble, say 36, 41, 37, 40, and the black bars wobble around 12. A reader that compares each pixel with a threshold will usually cope. A reader that looks at the *difference between neighboring pixels* to find bar edges will see a dozen false edges inside every bar.

Each pixel is an independent noisy measurement of a brightness that is really the same across the whole bar. If five neighboring pixels all measure the same underlying value with independent errors, averaging them should give a better estimate than trusting any one. That one sentence is the entire idea of this page. The rest is making it precise, generalizing it, and finding out what it costs.

## 2.2.1.1 Averaging a window of neighbors

Take the smallest possible example, a row with one clean step edge: `[10, 10, 10, 40, 40, 40]`. Replace each value by the mean of itself and its two neighbors, a window of 3. For the third value, the window holds 10, 10 and 40, so the result is (10 + 10 + 40) / 3 = 20. For the fourth value the window holds 10, 40, 40, giving 30. The first and last values have only one neighbor; we deal with that in a moment, and for now assume the row simply repeats its end value past the edge. The whole row becomes `[10, 10, 20, 30, 40, 40]`.

Look at what happened. Flat regions stayed flat, because the mean of equal numbers is that number. The sharp step from 10 to 40 became a ramp, 10, 20, 30, 40, spread across the window. Smoothing noise and smoothing edges are the same act, and that tension runs through the whole of image processing.

```python
import numpy as np

def moving_average(x, k, pad="edge"):
    padded = np.pad(x, k // 2, mode=pad)
    return np.array([padded[i:i + k].mean() for i in range(len(x))])

print(np.round(moving_average(np.array([10, 10, 10, 40, 40, 40.]), 3), 1))
```

`k` is the window length. `np.pad(x, k // 2, mode="edge")` adds `k // 2` copies of the end value on each side (the `//` is integer division, so for k = 3 that is 1), which is the "row repeats its end value" assumption made concrete. After padding, the window that belongs to output position `i` is `padded[i:i + k]`: a slice of k values starting at `i`. Because the padding shifted everything right by `k // 2`, that window is centerd on the original position `i`. `.mean()` averages it.

```text
[10. 10. 20. 30. 40. 40.]
```

That matches the hand calculation. Now ask whether the averaging does its job on the noisy bars from the dock. The scenario row is 300 random bars, each 12 pixels wide, with white at 38, black at 12, and sensor noise of spread 2 (the numbers from 2.1.2). To measure only the noise, we compare the filtered row with the clean truth, but only at positions more than 4 samples from any edge, where the window sees a single bar.

```text
k=1 noise std 1.97 (2/sqrt(k) = 2.00)
k=3 noise std 1.13 (2/sqrt(k) = 1.15)
k=5 noise std 0.89 (2/sqrt(k) = 0.89)
k=9 noise std 0.66 (2/sqrt(k) = 0.67)
```

The measured spread (standard deviation) follows 2 divided by the square root of the window size almost exactly. The reason is a standard fact: the average of k independent errors has a spread 1/sqrt(k) times as large as a single error, because errors in opposite directions partly cancel and errors in the same direction rarely line up. That assumes the noise is independent from pixel to pixel; correlated noise would shrink more slowly. Note the diminishing returns: going from 3 to 9 samples triples the work and only halves the remaining noise.

The price shows on a clean step from 12 to 38:

```text
k=3: 2 samples strictly between the two levels
k=5: 4 samples strictly between the two levels
k=9: 8 samples strictly between the two levels
```

A window of k blurs an edge across k - 1 intermediate samples. With 12-pixel bars, a 9-sample window leaves 8 of the 12 samples of a bar affected by an edge; the bar structure is still there, but its edges are no longer crisp. We chose to trade sharpness for noise, and the window size is the dial. Whether it is a good trade depends on bar width relative to window size, which is the same comparison 2.1.5 made.

## 2.2.1.2 Weights instead of plain averages

The moving average gives every neighbor the same say. Nothing forces that. We could let the center pixel count more than the far ones, or let a neighbor on the left count negatively. The general recipe is: pick a list of **weights**, place it over a window of the signal, multiply each pair, and add up. A moving average is the case where all k weights equal 1/k. The list of weights is called the **kernel** (also the filter, or mask), and the whole procedure, slide the window along, compute weighted sum at each stop, is **convolution** in the loose sense this chapter uses first. (The strict definition has one extra twist, covered in 2.2.1.5.)

Written as a formula, with kernel weights w, input x, and a window that is 3 wide:

output[i] = w[0] x x[i - 1] + w[1] x x[i] + w[2] x x[i + 1]

Here `x[i]` is the input at position `i` and `w[j]` is the weight for the neighbor `j` places along the window. Every operation in 2.2.2 (blurs, sharpening, edge finders) is this same formula with a different list of weights. That is why it is worth understanding the machinery once.

## 2.2.1.3 From a row to an image

An image has two directions, so the window becomes a small grid and the kernel a small matrix, usually 3 x 3 or 5 x 5, with an odd size so there is a center pixel. At each pixel, lay the kernel's center over it, multiply each kernel weight by the image value under it, add up the nine products, and store the sum at that pixel's position in a new image.

```text
          col:  0   1   2   3   4
  row 0        10  10  10  40  40
  row 1        10 [10  10  40] 40
  row 2        10 [10  10  40] 40   <- center pixel (2, 2)
  row 3        10 [10  10  40] 40
  row 4        10  10  10  40  40
```

Do one by hand on the image in the diagram, where every row is `10 10 10 40 40`, with the 3 x 3 box kernel (all nine weights 1/9) centered on row 2, column 2 (counting from 0). The nine pixels under the bracketed window are three rows of `10 10 40`, so the sum is 3 x (10 + 10 + 40) = 180, and 180 / 9 = 20. The same 20 appeared in the 1D example; the image is the same row stacked five times, and the vertical direction contributes nothing new.

Code for this, in its most direct form:

```python
def correlate_loops(img, kernel, pad="edge"):
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            out[y, x] = (p[y:y + kh, x:x + kw] * kernel).sum()
    return out
```

Three variables carry the idea. `p` is the padded image, so a window centerd on any original pixel is always fully inside `p`. `out` remembers the results, and it is a separate array on purpose: if we wrote results back into the image we were reading, later windows would see already-filtered values. The line inside the loops cuts the window out of `p` with `p[y:y + kh, x:x + kw]` (rows `y` to `y + kh - 1`, columns `x` to `x + kw - 1`), multiplies it by the kernel *element by element* with `*`, and `.sum()` adds the products. Note `*` here is not matrix multiplication; it multiplies matching positions.

The conversion `img.astype(float)` matters for the reason from 2.1.2: a `uint8` image would overflow or truncate in this arithmetic. Work in floats, then convert back (with clipping) once you are done.

Running it on this five-row patch (the script prints row 0 of the result) gives `[10. 10. 20. 30. 40.]`, the same as the 1D example with its last column dropped, which is the check that the image version reduces to the row version when nothing varies vertically.

## 2.2.1.4 What happens at the border

At the top-left pixel the window hangs off the image: five of the nine positions refer to pixels that do not exist. There are only a few things one can do, and each has a visible consequence. One option is to *skip* the border pixels, so the output shrinks: for an image of height H and a kernel of height kh, a window fits fully inside at H - kh + 1 vertical positions. A 3024 x 4032 photo with a 5 x 5 kernel would produce 3020 x 4028. The other options invent the missing pixels: fill with zeros, repeat the edge pixel, or mirror the image across its edge. Test them on the plainest possible image, a flat gray of 100, with the box kernel:

```text
constant corner 44.4  center 100.0
edge     corner 100.0  center 100.0
reflect  corner 100.0  center 100.0
```

`constant` is NumPy's name for padding with zeros (the default). At the corner only four of the nine window cells hold real pixels, and the other five contribute 0, so the result is 4 x 100 / 9 = 44.4: a flat gray picture gets a dark frame. That is exactly the artifact that makes bright photo borders look vignetted after blurring. Repeating the edge (`edge`) or mirroring (`reflect`) keeps flat regions flat, which is why this chapter pads with `edge`. Neither is correct, since the scene beyond the border is simply unknown; they are conventions chosen to do the least harm.

## 2.2.1.5 Correlation, convolution, and an inconvenient flip

Our loop slides the kernel over the image *without turning it over*: the kernel's top-left weight multiplies the image's top-left window cell. Mathematicians call that **correlation**. True **convolution** first flips the kernel, rotating it 180 degrees (left-right and top-bottom), then does the same sliding sum. For a symmetric kernel such as the box the flip changes nothing, which is why the difference is easy to miss. For an asymmetric kernel it matters.

An **impulse** (a single bright pixel in a black image) reveals which operation you have, because every window containing it picks out exactly one kernel weight. Use the kernel with weights 1 to 9 laid out in reading order:

```python
imp = np.zeros((5, 5)); imp[2, 2] = 1
k = np.arange(1.0, 10.0).reshape(3, 3)
print("correlate:", correlate(imp, k)[1:4, 1:4].tolist())
print("convolve: ", convolve(imp, k)[1:4, 1:4].tolist())
```

`np.arange(1.0, 10.0)` makes 1.0 through 9.0 and `.reshape(3, 3)` lays them out as rows. Here `correlate` is the fast version from 2.2.1.6 and `convolve` flips the kernel with `kernel[::-1, ::-1]` (a slice that reverses both axes) before calling it.

```text
correlate: [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]
convolve:  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
```

Convolution turns an impulse into a copy of the kernel, which is the property engineers want from "the system's response to a spike". Correlation turns it into the kernel rotated by 180 degrees. Neural-network libraries make a quiet choice here: PyTorch's documentation describes its `Conv2d` layer as computing the "valid 2D cross-correlation", with no flip. Since the weights are learned, a flipped kernel is just a different learned kernel, and nobody needs the flip. Chapter 4 will meet that.

Libraries for classical image processing disagree with each other, so test with an impulse when it matters. Pillow's `ImageFilter.Kernel` documents that the kernel is flipped vertically before being applied. Feeding it the same 1-to-9 kernel and an impulse of value 10 (small, so the result does not saturate at 255) gives:

```text
pillow:    [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0], [9.0, 8.0, 7.0]]
```

That is neither of the two answers above: it is the kernel mirrored left to right. (A vertical flip followed by a correlation, which rotates by 180 degrees, nets out to a horizontal mirror.) For symmetric kernels, the usual blur and Laplacian cases, nothing changes. For directional kernels such as the Sobel edge filters of 2.2.4, the sign of your gradient can flip depending on which library you called, and that is an easy bug to ship.

## 2.2.1.6 The cost of sliding, and a faster loop

How much work is this? Each output pixel needs kh x kw multiply-adds, so a whole grayscale 12-megapixel photo with a 3 x 3 kernel needs 4032 x 3024 x 9 = 109,734,912 of them, and an 11 x 11 kernel needs 1,475,324,928. Cost grows with the *area* of the kernel, so doubling a blur's width and height quadruples the work. A hint of the escape from that growth appears in 2.2.2.

Even for a small kernel, the Python double loop above is slow, since each pixel pays Python's interpreter overhead. Notice that for a fixed kernel position `(i, j)`, the term `kernel[i, j] * p[y + i, x + j]` has the same form for every output pixel `(y, x)`: it is the kernel weight times the padded image shifted by `(i, j)`. So instead of looping over pixels and summing the kernel, loop over the kernel's 9 weights and add one whole shifted array each time:

```python
def correlate(img, kernel, pad="edge"):
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * p[i:i + H, j:j + W]
    return out
```

`p[i:i + H, j:j + W]` is the padded image cut to the original size and shifted down by `i` and right by `j`; multiplying it by one scalar and accumulating with `+=` does all `H x W` windows' share of that one tap in a single NumPy operation. The two functions give the same answer (the script asserts it). On a random 100 x 100 image with the box kernel, one run on the machine used for this page took about 0.037 s for the pixel loops and about 0.00035 s for the shifted-slice version, roughly a hundredfold, though timings will vary with hardware and library versions. Libraries like OpenCV do much more than this, but the structure, one pass per kernel tap, is the core of it.

## 2.2.1.7 The complete reference implementation

This script needs NumPy and Pillow. It was run with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0, printed the numbers shown on this page, and ended with `all checks passed`. The timing line varies from run to run and is not asserted.

```python
import time
import numpy as np
from PIL import Image, ImageFilter

def moving_average(x, k, pad="edge"):
    """Slide a window of k samples along x; each output is the window's mean."""
    padded = np.pad(x, k // 2, mode=pad)
    return np.array([padded[i:i + k].mean() for i in range(len(x))])

def correlate_loops(img, kernel, pad="edge"):
    """Slide the kernel over every pixel (slow, direct version). Odd sizes only."""
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            out[y, x] = (p[y:y + kh, x:x + kw] * kernel).sum()
    return out

def correlate(img, kernel, pad="edge"):
    """Same result, but loop over the kernel's taps and shift the whole image."""
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * p[i:i + H, j:j + W]
    return out

def convolve(img, kernel, pad="edge"):
    """True convolution: flip the kernel in both directions, then correlate."""
    return correlate(img, kernel[::-1, ::-1], pad)

if __name__ == "__main__":
    # --- 1D: the noisy dim barcode row from 2.1.2, longer for stable statistics
    rng = np.random.default_rng(0)
    bars = np.repeat(rng.integers(0, 2, 300), 12)             # 300 bars, 12 px each
    truth = np.where(bars == 1, 38.0, 12.0)
    row = truth + rng.normal(0, 2, bars.size)
    edges = np.where(np.diff(bars) != 0)[0]
    far = np.abs(np.arange(bars.size)[:, None] - edges[None, :]).min(axis=1) > 4
    print(np.round(moving_average(np.array([10, 10, 10, 40, 40, 40.]), 3), 1))
    for k in (1, 3, 5, 9):
        y = moving_average(row, k)
        print("k=%d noise std %.2f (2/sqrt(k) = %.2f)" % (k, (y - truth)[far].std(), 2 / k ** 0.5))
    step = np.r_[np.full(20, 12.0), np.full(20, 38.0)]
    for k in (3, 5, 9):
        y = moving_average(step, k)
        print("k=%d: %d samples strictly between the two levels" % (k, ((y > 12.01) & (y < 37.99)).sum()))

    # --- 2D: trace, borders, correlation vs convolution
    patch = np.tile(np.array([10, 10, 10, 40, 40]), (5, 1))
    box = np.full((3, 3), 1 / 9)
    print(np.round(correlate(patch, box), 1)[0])
    const = np.full((6, 6), 100)
    for mode in ("constant", "edge", "reflect"):
        print("%-8s corner %.1f  center %.1f" % (mode, correlate(const, box, mode)[0, 0], correlate(const, box, mode)[3, 3]))

    imp = np.zeros((5, 5)); imp[2, 2] = 1
    k = np.arange(1.0, 10.0).reshape(3, 3)
    print("correlate:", correlate(imp, k)[1:4, 1:4].tolist())
    print("convolve: ", convolve(imp, k)[1:4, 1:4].tolist())
    pil = Image.fromarray((imp * 10).astype(np.uint8)).filter(
        ImageFilter.Kernel((3, 3), list(range(1, 10)), scale=1))
    print("pillow:   ", (np.asarray(pil)[1:4, 1:4] / 10).tolist())

    big = rng.integers(0, 256, (100, 100)); k3 = np.full((3, 3), 1 / 9)
    t0 = time.perf_counter(); a = correlate_loops(big, k3); t1 = time.perf_counter()
    b = correlate(big, k3); t2 = time.perf_counter()
    print("loops %.3f s, shifted slices %.5f s" % (t1 - t0, t2 - t1))
    print("12 MP gray, 3x3: %d multiply-adds; 11x11: %d" % (4032 * 3024 * 9, 4032 * 3024 * 121))

    # --- checks
    assert np.allclose(a, b)
    for k_ in (3, 5, 9):
        got = (moving_average(row, k_) - truth)[far].std()
        assert abs(got - 2 / k_ ** 0.5) < 0.1
    assert np.allclose(moving_average(np.array([10, 10, 10, 40, 40, 40.]), 3), [10, 10, 20, 30, 40, 40])
    assert correlate(const, box, "constant")[0, 0] < 45 and np.isclose(correlate(const, box, "edge")[0, 0], 100)
    assert (correlate(imp, k)[1:4, 1:4] == k[::-1, ::-1]).all() and (convolve(imp, k)[1:4, 1:4] == k).all()
    assert (np.asarray(pil)[1:4, 1:4] / 10 == k[:, ::-1]).all()    # Pillow mirrors left-right
    print("all checks passed")
```

The checks cover the hand-traced step row, the 2/sqrt(k) noise reduction, the border results, equality of the loop and shifted-slice versions, and the impulse responses of correlation, convolution and Pillow's `Kernel`.

## 2.2.1.8 Try it yourself

1. Compute by hand the window-3 moving average, with edge padding, of the row `[5, 5, 50, 5, 5]`. What did averaging do to the single bright spike?
2. A kernel with a single 1 in the right-hand middle cell (`[[0,0,0],[0,0,1],[0,0,0]]`) is applied to an image. Does `correlate` shift the picture left or right? What does `convolve` do?
3. The warehouse wants an 11 x 11 smoothing on a 12 MP image. Estimate the multiply-adds, and say what you would check before running it on every photo.

**Solutions.**

1. Padding by one on each side gives `[5, 5, 5, 50, 5, 5, 5]`. The windows are (5, 5, 5), (5, 5, 50), (5, 50, 5), (50, 5, 5) and (5, 5, 5), with means 5, 20, 20, 20 and 5, so the result is `[5, 20, 20, 20, 5]`. The spike of 50 has become a plateau of 20 three samples wide: its height dropped by a factor of 2.5 and its footprint tripled. Averaging reduced the spike but smeared it into its neighbors, a weakness that the median filter in 2.2.3 is designed to avoid.
2. The output at `(y, x)` is the image at `(y, x + 1)`, the right-hand neighbor, so correlation moves the picture one pixel to the *left*. Convolution flips the kernel first, so it picks the left neighbor and moves the picture one pixel to the *right*. Running `correlate` on a small array confirms the first: each output row is the input row shifted left, with the last value repeated by the edge padding.
3. 4032 x 3024 x 121 = about 1.475 billion multiply-adds, which is about 13 times the cost of the 3 x 3 case. Before running it everywhere, check whether a smaller kernel on a downscaled copy does the same job (the dock reader only needs noise suppression along a bar's width, not an 11-pixel blur in both directions), and look at the separable trick in 2.2.2, which turns the kernel's area cost into a sum of two lengths.

Sliding a window of weights over a signal is the one operation that blur, sharpen, edge detection and the first layer of a neural network all share; what changes between them is only the list of weights. The window size sets how far a pixel's neighborhood reaches, and every smoothing gain is paid for in sharpness, so choose it from the size of the structure you need to keep.

## Sources

- Pillow, [ImageFilter.Kernel](https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html). Supports the 3 x 3 and 5 x 5 limit and the documented vertical flip of the kernel. The left-right mirrored impulse response shown here was measured with Pillow 12.2.0, not taken from the documentation.
- NumPy, [numpy.pad](https://numpy.org/doc/stable/reference/generated/numpy.pad.html). Supports the padding modes `constant` (zeros, the default), `edge` and `reflect`.
- PyTorch, [torch.nn.Conv2d](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Conv2d.html). Supports the statement that the layer computes the valid 2D cross-correlation (checked against the 2.9 documentation).

The noise level, bar widths and the dock row are the same illustrative numbers as in 2.1.2, simulated with a fixed random seed. The `2/sqrt(k)` noise reduction assumes noise that is independent between pixels. The timing is a single measurement on one machine.

Verified on: 2026-12-10
