# 2.2.5 Morphological Operations: Erosion, Dilation, Opening, Closing

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It continues the dim, noisy barcode of [2.1.2](QA-2.1.2-bit-depth-and-dynamic-range.md) and the noise discussion of [2.2.3](QA-2.2.3-noise-and-denoising.md).

A barcode reader does not really want a gray photo. It wants an answer to a yes-or-no question at every pixel: is this ink or paper? The usual way to get one is a **threshold**: call a pixel foreground if its brightness is above some cutoff, background otherwise. That produces a **binary image**, a picture whose pixels are only 0 or 1, and the reader then counts bars along a scan line.

On the noisy dock photo the threshold is cruel. We simulate it with heavy noise (spread 45 on bars of 200 over paper of 60, cutoff 130). Out of 10,800 pixels, 647 end up on the wrong side of the line, and the scan row that should cross 9 bars crosses 20: specks of foreground in the gaps, pinholes inside bars, ragged edges. Blurring is meaningless on a picture that only has 0s and 1s, and averaging makes gray, which is what we just got rid of. The median of 2.2.3 would help, but there is a more direct family of tools that thinks in terms of *shapes* and *sizes*: morphological operations.

## 2.2.5.1 A shape instead of a kernel

The kernel of 2.2.1 was a list of weights. A morphological operation uses a **structuring element** (SE): a small shape, such as a 3 x 3 square, with no weights at all, only a pattern of which neighbors count. Think of it as a tiny stamp that we slide over the image and ask one of two questions at each position.

**Erosion** asks: does the stamp, centered here, fit entirely inside the foreground? The pixel stays on only if every cell of the stamp lands on foreground. **Dilation** asks: does the stamp touch the foreground at all? The pixel turns on if any cell of the stamp lands on foreground. Try the one-dimensional case with a stamp three cells wide. Take the row

```text
row:       [0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0]
```

Erosion keeps a pixel only if it and both neighbors are 1. In the run of three 1s only the middle one qualifies, in the run of five only the middle three do, and the lone 1 in position 5 has 0 neighbors on both sides, so it disappears:

```text
eroded:    [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
```

Erosion is a shrinking operation: every run loses one pixel from each end, and anything narrower than the stamp vanishes altogether. Dilation is its mirror image, growing every run by one on each side and closing gaps narrower than the stamp.

In code, both are the shifted-copies pattern from 2.2.1: for each cell of the stamp, look at the image shifted by that cell's offset, and combine the copies with AND (erosion) or OR (dilation). First, helpers to shift an array and to list the stamp's offsets:

```python
def shift(a, dy, dx, fill):
    H, W = a.shape
    out = np.full_like(a, fill)
    out[max(0, -dy):min(H, H - dy), max(0, -dx):min(W, W - dx)] = \
        a[max(0, dy):min(H, H + dy), max(0, dx):min(W, W + dx)]
    return out

def offsets(se):
    r0, c0 = se.shape[0] // 2, se.shape[1] // 2
    return [(i - r0, j - c0) for i in range(se.shape[0]) for j in range(se.shape[1]) if se[i, j]]
```

`shift(a, dy, dx, fill)` returns an array in which each position holds the value `dy` rows down and `dx` columns right of it, and positions whose source would fall outside the image get `fill`. `offsets` turns the stamp's True cells into `(dy, dx)` pairs measured from its center, so a full 3 x 3 square gives nine offsets from (-1, -1) to (1, 1). Then:

```python
def erode(mask, se):
    out = np.ones_like(mask)
    for dy, dx in offsets(se):
        out &= shift(mask, dy, dx, True)
    return out

def dilate(mask, se):
    out = np.zeros_like(mask)
    for dy, dx in offsets(se):
        out |= shift(mask, dy, dx, False)
    return out
```

`out` for erosion starts as all True and each stamp cell can only knock pixels out with `&=`; for dilation it starts as all False and each cell can only switch pixels on with `|=`. The `fill` values decide what the world beyond the image border looks like. Erosion treats it as foreground, so the border itself does not eat into objects that touch it; dilation treats it as background, so nothing grows in from outside. That is also OpenCV's default, and the script confirms that `cv2.erode` and `cv2.dilate` give identical output for a 5 x 5 square, including at the borders.

There is also a link back to 2.2.3. Erosion over a window is the *minimum* of the window's values and dilation is the *maximum*; the median we met there is the value in the middle of the same sorted list. They are rank filters, and Pillow's `ImageFilter.MinFilter` and `MaxFilter` (documented as picking the lowest and highest pixel value in a window of the given size) match our erosion and dilation on 0/255 images in the interior, as the script verifies.

## 2.2.5.2 Opening and closing

Erosion alone cleans the specks but also shaves everything else; dilation alone fills the pinholes but fattens the specks. The way out is to undo the damage that cannot be blamed on the noise. After eroding, the specks are gone for good while the real bars are merely thinner, so growing the result back with a dilation restores the bars and leaves the specks missing. That sequence, erode then dilate, is called **opening**. The reverse, dilate then erode, is **closing**: the dilation fills gaps and pinholes smaller than the stamp, and the erosion shrinks the shapes back to their original size, but the filled holes stay filled.

```python
def opening(mask, se):
    return dilate(erode(mask, se), se)

def closing(mask, se):
    return erode(dilate(mask, se), se)
```

On the row above, opening gives back the runs of 3 and 5 at their full size and the lone pixel is gone:

```text
opened:    [0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
```

And closing on a row with two gaps, one 1 pixel wide and one 3 wide, fills only the narrow one:

```text
gaps:      [1, 1, 0, 1, 1, 0, 0, 0, 1, 1]
closed:    [1, 1, 1, 1, 1, 0, 0, 0, 1, 1]
```

The size rule is the heart of it. Opening removes foreground features smaller than the stamp; closing removes background features (gaps, holes) smaller than the stamp; features at least as large survive at their original size. Both are also **idempotent**: running an opening a second time changes nothing, since everything that could not survive the first has already gone. The script confirms this on the noisy mask.

## 2.2.5.3 Cleaning the dock mask

Apply them to the thresholded dock photo with a 3 x 3 square stamp, and count wrong pixels against the known truth. Opening first and then closing, the usual order, leaves 302 wrong pixels instead of 647; the scan row crosses exactly 9 bars again.

```text
pixels: 10800  wrong after thresholding: 647  bars in row 28: truth 9, noisy 20
3x3  open  519  close  926  open->close  302  close->open  390  bars found 9
5x5  open 1505  close 2512  open->close 1329  close->open 1822  bars found 6
9x9  open 3380  close 6212  open->close 3380  close->open 6071  bars found 1
```

Several things deserve a close look. Opening alone (519) improves the mask, while closing alone (926) is worse than doing nothing (647). The dominant noise here is foreground specks, which a closing cannot remove, and specks that sit close to each other or to a bar get merged into it. The order matters: opening first and then closing (302) beats the reverse (390). The principle is to remove the kind of noise that the other operation would make worse, but that is an observation from this scene, not a theorem. Of the 302 pixels still wrong, 248 lie within two pixels of a true bar edge, where the noise decides which side of the threshold a pixel lands on; no stamp can repair a boundary that the data has genuinely blurred.

Now the size. Raising the stamp to 5 x 5 makes the result *worse*, 1,329 wrong and only 6 of the 9 bars found, and at 9 x 9 only one bar survives. The narrowest bar and the narrowest gap in this scene are 6 pixels wide, so the size rule says anything below 6 should be safe, yet 5 x 5 already fails. Noise explains why: a 5 x 5 stamp must fit entirely inside a 6-pixel bar, and a single pinhole anywhere in that window defeats the fit, so noisy narrow bars get eroded away before the dilation can restore them. A usable working rule (a heuristic from this experiment, not a guarantee) is a stamp well below the narrowest feature, here 3 against 6. This is the same size-versus-feature comparison we made for the median in 2.2.3 and for sampling in [2.1.5](QA-2.1.5-sampling-and-quantization.md): the narrowest bar sets the limit on every neighborhood operation.

A last practical note: for a square stamp the work separates, just as the Gaussian did in 2.2.2. A minimum over a k x k square equals a minimum over a 1 x k row followed by a minimum over a k x 1 column, which needs 2k taps instead of k squared. The script confirms that two such passes for k = 9 reproduce the 9 x 9 erosion exactly.

## 2.2.5.4 Gray images: min, max, and a lighting trick

Nothing in the definitions required 0s and 1s. On a gray image, erosion becomes the minimum over the window and dilation the maximum, and opening and closing are defined the same way. Closing a gray image with a stamp *bigger* than the dark bars removes them: the dilation (maximum) fills each dark bar from its bright surroundings, and the erosion cannot bring it back. What remains is an estimate of the paper's brightness, which suggests a use: subtract the original from that estimate and only the dark features are left, whatever the lighting. This is the **black-hat** transform:

```python
def gray_erode(a, k):                              # minimum over a k x k window
    r = k // 2
    p = np.pad(a, r, mode="edge")
    H, W = a.shape
    return np.min([p[r + dy:r + dy + H, r + dx:r + dx + W]
                   for dy in range(-r, r + 1) for dx in range(-r, r + 1)], axis=0)

def gray_dilate(a, k):                             # maximum over a k x k window
    return -gray_erode(-a, k)

def black_hat(a, k):
    return gray_erode(gray_dilate(a, k), k) - a
```

Maximum is the minimum of the negated values, which saves writing a second loop. The dock gives a good test: the loading dock has a shadow, and the paper's brightness falls from 220 at the left to 60 at the right, while the ink reflects 30% of the paper's light, so bars range from 66 (left) down to 18 (right) and the paper at the right (60) is darker than the bars at the left (66). No single cutoff can serve both ends. The best possible global threshold, picked by trying all 256 values, still gets 511 pixels wrong. The black-hat with a 21 x 21 stamp (bigger than the widest 15-pixel bar), thresholded at 30:

```text
best possible single global threshold: 511 wrong pixels
black-hat 21x21, threshold 15: 397 wrong pixels
black-hat 21x21, threshold 20: 44 wrong pixels
black-hat 21x21, threshold 30: 0 wrong pixels
black-hat inside a bar (x=9): 9x9 gives 5.4, 21x21 gives 144.7
```

At threshold 30 every pixel is right. The sensitivity at lower thresholds is the closing's noise bias: a maximum over 441 noisy values sits above the true paper level, so paper pixels get a small positive black-hat value, and 15 is too close to it. Anchor the threshold to the weakest signal instead: the faintest bars have a black-hat of about 0.7 x 60 = 42, and 30 is a little below that. The last line shows the stamp-size rule at work. With a 9 x 9 stamp, which is *smaller* than the 14-pixel bar, the closing does not remove the bar's interior, so the closing treats the bar as part of the scene rather than as a dark feature to remove, and the black-hat reads 5.4 inside it, which is noise level; with 21 x 21 it reads 144.7. Compared with the global threshold's 511, this one operation turns an impossible problem into an easy one, which is why morphology survives in pipelines that otherwise run neural networks.

## 2.2.5.5 The complete reference implementation

This script needs NumPy and Pillow; the OpenCV check runs only if `cv2` is installed. It was run with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0 (OpenCV 4.10.0 for the optional check) and ended with `all checks passed`.

```python
import numpy as np

def shift(a, dy, dx, fill):
    """out[y, x] = a[y + dy, x + dx]; positions outside the array take the value `fill`."""
    H, W = a.shape
    out = np.full_like(a, fill)
    out[max(0, -dy):min(H, H - dy), max(0, -dx):min(W, W - dx)] = \
        a[max(0, dy):min(H, H + dy), max(0, dx):min(W, W + dx)]
    return out

def offsets(se):
    """(dy, dx) of every True cell of the structuring element, relative to its center."""
    r0, c0 = se.shape[0] // 2, se.shape[1] // 2
    return [(i - r0, j - c0) for i in range(se.shape[0]) for j in range(se.shape[1]) if se[i, j]]

def erode(mask, se):
    out = np.ones_like(mask)
    for dy, dx in offsets(se):
        out &= shift(mask, dy, dx, True)          # keep only where EVERY neighbor in se is set
    return out

def dilate(mask, se):
    out = np.zeros_like(mask)
    for dy, dx in offsets(se):
        out |= shift(mask, dy, dx, False)         # set wherever ANY neighbor in se is set
    return out

def opening(mask, se):
    return dilate(erode(mask, se), se)

def closing(mask, se):
    return erode(dilate(mask, se), se)

def square(k):
    return np.ones((k, k), bool)

def bar_truth(seed=3, H=60, W=180):
    """Alternating bar / gap widths of 6..15 px; bars are True."""
    rng = np.random.default_rng(seed)
    m = np.zeros((H, W), bool)
    x, is_bar = 6, True
    while x < W - 14:
        w = int(rng.integers(6, 16))
        if is_bar:
            m[8:48, x:x + w] = True
        x, is_bar = x + w, not is_bar
    return m

def count_runs(mask, y=28):
    """Number of bars the scanner would see along row y."""
    row = mask[y].astype(int)
    return int((np.diff(row) == 1).sum() + row[0])

def gray_erode(a, k):                              # minimum over a k x k window
    r = k // 2
    p = np.pad(a, r, mode="edge")
    H, W = a.shape
    return np.min([p[r + dy:r + dy + H, r + dx:r + dx + W]
                   for dy in range(-r, r + 1) for dx in range(-r, r + 1)], axis=0)

def gray_dilate(a, k):                             # maximum over a k x k window
    return -gray_erode(-a, k)

def black_hat(a, k):
    """closing(a) - a: dark features narrower than k stand out, whatever the lighting."""
    return gray_erode(gray_dilate(a, k), k) - a

if __name__ == "__main__":
    row = np.array([[0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0]], bool)
    w3 = np.ones((1, 3), bool)
    print("row:      ", row.astype(int)[0].tolist())
    print("eroded:   ", erode(row, w3).astype(int)[0].tolist())
    print("opened:   ", opening(row, w3).astype(int)[0].tolist())
    gaps = np.array([[1, 1, 0, 1, 1, 0, 0, 0, 1, 1]], bool)
    print("gaps:     ", gaps.astype(int)[0].tolist())
    print("closed:   ", closing(gaps, w3).astype(int)[0].tolist())

    truth = bar_truth()
    rng = np.random.default_rng(0)
    gray = np.where(truth, 200.0, 60.0) + rng.normal(0, 45, truth.shape)   # heavy noise
    noisy = gray > 130                                                      # threshold -> binary
    err = lambda m: int((m != truth).sum())
    print("pixels:", truth.size, " wrong after thresholding:", err(noisy), " bars in row 28: truth %d, noisy %d" %
          (count_runs(truth), count_runs(noisy)))
    for k in (3, 5, 9):
        se = square(k)
        cleaned = closing(opening(noisy, se), se)
        print("%dx%d  open %4d  close %4d  open->close %4d  close->open %4d  bars found %d" %
              (k, k, err(opening(noisy, se)), err(closing(noisy, se)), err(cleaned),
               err(opening(closing(noisy, se), se)), count_runs(cleaned)))
    cleaned3 = closing(opening(noisy, square(3)), square(3))
    near_edge = dilate(truth, square(5)) & ~erode(truth, square(5))        # within 2 px of a true boundary
    wrong = cleaned3 != truth
    print("3x3 open->close: %d wrong pixels left, %d of them within 2 px of a true boundary" %
          (wrong.sum(), (wrong & near_edge).sum()))
    two_pass = erode(erode(noisy, np.ones((1, 9), bool)), np.ones((9, 1), bool))
    print("9x9 square erosion == a 1x9 pass then a 9x1 pass:", bool((two_pass == erode(noisy, square(9))).all()))
    o3 = opening(noisy, square(3))
    print("idempotent: opening twice == once:", bool((opening(o3, square(3)) == o3).all()))

    # grayscale: dark bars under lighting that fades from 220 to 60
    paper = 220 - 160 * np.arange(truth.shape[1])[None, :] / truth.shape[1]
    photo = np.where(truth, 0.3 * paper, paper) + np.random.default_rng(1).normal(0, 4, truth.shape)
    best = min(int(((photo < t) != truth).sum()) for t in range(256))
    print("best possible single global threshold: %d wrong pixels" % best)
    bh = black_hat(photo, 21)
    for t in (15, 20, 30):
        print("black-hat 21x21, threshold %d: %d wrong pixels" % (t, int(((bh > t) != truth).sum())))
    wide = np.where(np.diff(np.r_[0, truth[28].astype(int)]) == 1)[0][0]       # start of the first bar
    mid = wide + 3
    print("black-hat inside a bar (x=%d): 9x9 gives %.1f, 21x21 gives %.1f" % (mid, black_hat(photo, 9)[28, mid], bh[28, mid]))

    # cross-checks against libraries (Pillow always; OpenCV if installed)
    from PIL import Image, ImageFilter
    img8 = Image.fromarray(noisy.astype(np.uint8) * 255)
    mn = np.asarray(img8.filter(ImageFilter.MinFilter(3))) == 255
    mx = np.asarray(img8.filter(ImageFilter.MaxFilter(3))) == 255
    same = bool((mn == erode(noisy, square(3)))[1:-1, 1:-1].all() and (mx == dilate(noisy, square(3)))[1:-1, 1:-1].all())
    print("Pillow Min/MaxFilter(3) match erode/dilate in the interior:", same)
    try:
        import cv2
        u8 = noisy.astype(np.uint8)
        k5 = np.ones((5, 5), np.uint8)
        ok = ((cv2.erode(u8, k5) > 0) == erode(noisy, square(5))).all() and \
             ((cv2.dilate(u8, k5) > 0) == dilate(noisy, square(5))).all()
        print("OpenCV %s erode/dilate 5x5 identical incl. borders: %s" % (cv2.__version__, bool(ok)))
    except ImportError:
        print("(OpenCV not installed: cross-check skipped)")

    # --- checks
    assert erode(row, w3).astype(int)[0].tolist() == [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
    assert opening(row, w3).astype(int)[0].tolist() == [0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
    assert closing(gaps, w3).astype(int)[0].tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 1, 1]
    cleaned3 = closing(opening(noisy, square(3)), square(3))
    assert err(cleaned3) < err(noisy) / 2 and count_runs(cleaned3) == count_runs(truth) != count_runs(noisy)
    assert count_runs(closing(opening(noisy, square(9)), square(9))) < count_runs(truth)
    assert (opening(o3, square(3)) == o3).all() and same and bool((two_pass == erode(noisy, square(9))).all())
    assert (wrong & near_edge).sum() > 0.7 * wrong.sum()
    assert best > 400 and int(((bh > 30) != truth).sum()) == 0
    print("all checks passed")
```

## 2.2.5.6 Try it yourself

1. Erode, and then open, the row `[1, 1, 1, 0, 1, 0, 1, 1, 1, 1]` with a stamp three wide, treating the area beyond the ends as foreground for erosion and as background for dilation. Which runs survive?
2. Two bars are separated by a gap 4 pixels wide, and one bar is 5 pixels wide. For which stamp widths (odd numbers, 1D) does a closing merge the two bars, and for which does an opening delete the 5-pixel bar?
3. What does the black-hat of a bar look like if the stamp is smaller than the bar? Predict, then explain what the 9 x 9 reading in the output above shows.
4. A 21 x 21 square minimum filter is applied to a 12-megapixel photo. Count the comparisons per pixel as a direct filter and as two separable passes.

**Solutions.**

1. Erosion gives `[1, 1, 0, 0, 0, 0, 0, 1, 1, 1]`: the first run of three keeps its first two pixels (the pixel before the start counts as foreground), the lone 1 at position 4 vanishes, and the run of four keeps three pixels (the last pixel keeps its place because the beyond-the-end counts as foreground). Dilating that gives `[1, 1, 1, 0, 0, 0, 1, 1, 1, 1]`: the run of three is restored, the lone 1 is gone, and the run of four is back to full size. The script's functions give exactly these two rows.
2. A closing fills gaps narrower than the stamp, so a gap of 4 is filled when the stamp is wider than 4: widths 5, 7 and larger merge the bars, while 3 and 1 leave the gap. An opening removes bars narrower than the stamp, so the 5-pixel bar is deleted by widths 7 and larger; width 5 keeps it, since the stamp fits exactly. The stamp must be no wider than the narrowest gap and the narrowest bar, which is the rule from the dock experiment.
3. If the stamp is smaller than the bar, the closing leaves the bar alone: it only fills dark features narrower than the stamp, and a wide bar is not one of those. The black-hat is then about 0 across the whole bar, apart from noise. The 9 x 9 reading of 5.4 inside a bar that is 14 pixels wide is exactly that, noise level and not a bar signal. Use a stamp wider than the widest dark feature you want to detect.
4. Directly, 441 values per pixel are compared (440 comparisons). Separably, a 21-value pass in each direction needs 2 x 20 = 40 comparisons per pixel, about 11 times fewer. On 12 million pixels that is about 5.3 billion against 0.5 billion comparisons. The equality of the two routes for squares is what the script checks for k = 9.

Morphology reads an image as a landscape of shapes with sizes, so every operation is a question about which shapes are big enough to survive. Choose the stamp from the smallest thing you must keep, and the noise smaller than it disappears without touching the rest.

## Sources

- Pillow, [ImageFilter: MinFilter and MaxFilter](https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html). Support the definition of the minimum and maximum filters (the lowest and highest pixel value in a window of the given size) used for the rank-filter comparison.
- OpenCV, `cv2.erode` and `cv2.dilate`, checked by running them (OpenCV 4.10.0) rather than from the online documentation, which returned HTTP 403 to this tool. The check shows identical results to this page's functions for a 5 x 5 square, including borders; it does not establish OpenCV's documented default border value.
- NumPy, [numpy.pad](https://numpy.org/doc/stable/reference/generated/numpy.pad.html) and [numpy.min](https://numpy.org/doc/stable/reference/generated/numpy.amin.html). Support the edge padding and the minimum over an axis used in the gray-scale operations.

The scene, noise levels, paper brightness gradient, 30% ink reflectance and thresholds are illustrative choices for this page with fixed random seeds. All error counts are measured on that one synthetic image. The recommendation of a stamp "well below" the narrowest feature and the ordering "opening before closing" are heuristics drawn from this experiment.

Verified on: 2026-12-11
