# 2.2.4 Edge Detection: Sobel/Prewitt Gradients, the Canny Algorithm

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.2 Image Processing Operations. It builds on the derivative kernel and the smoothing-before-differencing experiment of [2.2.2](QA-2.2.2-common-kernels.md), and on the noisy test scene style of [2.2.3](QA-2.2.3-noise-and-denoising.md).

Two things on the parcel photo need outlines. The barcode reader wants the exact positions of the bar edges. And later, to straighten a tilted label, we will need the label's border and its corners. The border is the awkward one: the label is lit from one side, so its top edge is crisp at the lit end and fades almost into the shadow at the other, and the whole photo carries sensor grain on top.

In 2.2.2 we found edges along a single row by taking a difference between right and left neighbors after smoothing. A photo has two directions, edges run at any angle, and the thing we hand to the next stage should be a thin line, not a smear. This page grows the row-wise idea into a complete detector, adding one repair for each failure the dock scene produces, and ends up at the Canny algorithm.

## 2.2.4.1 From a derivative to a gradient

A difference across columns, as in 2.2.2, detects edges that run up and down. For edges running across, take the same difference across rows. At every pixel we then have two numbers: `gx`, how fast brightness changes going right, and `gy`, how fast it changes going down. Together they form the **gradient**, a little arrow pointing toward increasing brightness. Its length, the **magnitude**, is sqrt(gx^2 + gy^2): how sharp the edge is. Its direction, the angle whose tangent is gy / gx, says which way is "uphill". The edge itself runs perpendicular to the arrow. Because image rows count downward (2.1.1), an arrow with a positive `gy` points down the picture.

A single difference `[-1, 0, 1]` ignores its neighbors above and below, so it reads every bit of grain on its own row. Averaging the rows nearby first, and only then differencing, steadies the estimate, and that is exactly the idea of smoothing along the edge. The two classic kernels are the difference `[-1, 0, 1]` across the columns combined with a small smoothing column down the rows: weights `[1, 1, 1]` for **Prewitt**, `[1, 2, 1]` for **Sobel**, which counts the center row twice as much. Each is the outer product of the smoothing column and the difference row, the same separable construction as in 2.2.2:

```python
SOBEL_X = np.outer([1, 2, 1], [-1, 0, 1]) / 8.0
SOBEL_Y = SOBEL_X.T
PREWITT_X = np.outer([1, 1, 1], [-1, 0, 1]) / 6.0
PREWITT_Y = PREWITT_X.T
```

The `.T` transposes the kernel, turning a column-difference kernel into a row-difference one. The divisors normalize: the difference spans two pixels and the Sobel smoothing weights sum to 4, so dividing by 2 x 4 = 8 makes a brightness ramp of one level per pixel read 1 (for Prewitt, 2 x 3 = 6). Trace it on the patch from earlier pages, every row `10 10 10 40 40`, at the middle row. At column 2 the three rows each contribute (40 - 10) = 30 with weights 1, 2, 1, so the sum is 4 x 30 = 120, and 120 / 8 = 15. Column 3 sees the same jump, and columns 0, 1 and 4 see none.

```text
sobel gx row 2: [0.0, 0.0, 15.0, 15.0, 0.0]  gy max: 0.0
```

Magnitude 15, angle 0 degrees (the arrow points right, toward the bright side), and the edge appears two pixels wide: both pixels straddling the step see it. Keep that width in mind, since it comes back in 2.2.4.3.

Is Sobel's extra weight on the center row worth anything? The noise gain is almost the same (0.433 for Sobel, 0.408 for Prewitt, in the sense of 2.2.2), so the difference must be elsewhere. It is in direction. Make an anti-aliased straight edge at angles from 0 to 90 degrees in 5-degree steps, find the strongest pixel and compare its estimated direction with the true one:

```text
sobel   angle error on straight edges: mean 0.60 deg, max 1.31 deg
prewitt angle error on straight edges: mean 4.26 deg, max 7.58 deg
```

On this test Sobel's direction is about seven times more accurate on average. The effect is plausible from the weights, since the center-weighted smoothing approximates a bell shape better than a flat box, and a direction error matters here because the next stage walks along the gradient direction. (The test uses clean, anti-aliased edges; it measures the kernels' geometry, not their noise behavior.)

## 2.2.4.2 First attempt: threshold the magnitude

Mark every pixel whose magnitude passes a threshold. We need a way to judge the result, so the test scene has a known answer. It has bars and a disc with a contrast of 140 levels, and a label whose top-lit contrast fades from 140 to 28 across its length, with Gaussian noise of spread 15 added (the setup of 2.2.3, with the fading label as the new feature). The true boundary pixels are those whose 4-neighbors belong to a different object; there are 2,460 of them. Three measurements describe a detection map `det`:

- **Precision**: of the detected pixels, what fraction lie within one pixel of a true boundary. Low precision means noise is being marked as edges.
- **Recall**: of the true boundary pixels, what fraction have a detection within one pixel. Low recall means real edges were missed.
- **Thickness**: detected pixels per unit of boundary length. A one-pixel-wide line scores about 1.

```python
def score(det, gt):
    precision = (det & grow(gt)).sum() / max(det.sum(), 1)
    recall = (gt & grow(det)).sum() / gt.sum()
    return round(float(precision), 2), round(float(recall), 2), round(float(det.sum() / (gt.sum() / 2)), 2)
```

`grow` widens a mask by one pixel in every direction (defined in the script), which gives the one-pixel tolerance. The `gt.sum() / 2` is used because the truth set includes the pixel on each side of every boundary, so it is about twice the boundary length. The results on the noisy scene, the first with the raw image and the next with a Gaussian blur of sigma 1.5 applied first:

```text
raw Sobel, threshold  4:        (0.28, 1.0, 13.22)
raw Sobel, threshold 15:        (0.74, 1.0, 3.0)
raw Sobel, threshold 30:        (1.0, 0.94, 1.84)
smoothed Sobel, threshold  3:   (0.57, 1.0, 7.09)
smoothed Sobel, threshold  8:   (0.75, 0.99, 5.23)
smoothed Sobel, threshold 15:   (1.0, 0.92, 3.49)
```

Each row is (precision, recall, thickness). Three problems show up at once. First, a single threshold has to compromise: low settings catch every edge but also grain (precision 0.28), and high ones are clean but lose the faded end of the label (recall 0.94 and 0.92). Second, smoothing first does not remove the compromise. Precision 1.0 costs recall 0.94 on the raw image (threshold 30) and 0.92 on the smoothed one (threshold 15), and the smoothed response is wider. Third, and independent of the threshold, the edges are thick: about 2 to 13 pixels per boundary unit. The gradient response around a step is a bump, and every pixel on the bump passes. For anything that wants to follow a line, such as a corner finder, a bump is no good.

## 2.2.4.3 Thinning: keep only the ridge

The bump has one highest pixel in the direction the gradient points, across the edge. So walk across the edge, along the gradient direction, and keep a pixel only if its magnitude is at least that of both neighbors in that direction. This is **non-maximum suppression**. On a profile of magnitudes `[3, 12, 40, 41, 14, 4]` the only survivor is 41, since 40 loses to its right-hand neighbor:

```text
nms along a profile: [0.0, 0.0, 0.0, 41.0, 0.0, 0.0]
```

A real image has gradients at all angles, but the grid has only eight neighbors, so the direction is rounded to the nearest of four: 0 degrees (compare left and right), 45, 90 (up and down) and 135. Each sector names which neighbor lies "behind" the pixel, and the one opposite is "ahead":

```python
def nms(mag, ang):
    out = np.zeros_like(mag)
    behind = {0: (0, -1), 45: (-1, -1), 90: (-1, 0), 135: (-1, 1)}
    sector = (np.round(ang / 45.0).astype(int) % 4) * 45
    for s, (dy, dx) in behind.items():
        before, after = shift(mag, dy, dx), shift(mag, -dy, -dx)
        keep = (sector == s) & (mag >= before) & (mag > after)
        out[keep] = mag[keep]
    return out
```

`ang / 45` rounded and taken modulo 4 maps any angle to its sector, and `shift(a, dy, dx)` (in the script) returns the array moved so that each pixel sees the neighbor at that offset. The comparison is `>=` on one side and `>` on the other on purpose. A perfectly symmetric step produces two equal pixels at the top of the bump, as in the Sobel trace above where both pixels read 15. If both sides used `>`, neither pixel would beat its twin and the edge would vanish; if both used `>=`, both would stay and the line would be two pixels thick. The asymmetric rule keeps exactly one.

```text
thinned (NMS), threshold  3:    (0.8, 1.0, 1.26)
thinned (NMS), threshold  8:    (1.0, 0.99, 0.99)
thinned (NMS), threshold 15:    (1.0, 0.92, 0.92)
```

Thickness is now about 1 everywhere, and at threshold 8 the map is nearly perfect: precision 1.0, recall 0.99. But the compromise on the threshold is still there. Lower it to 3 and grain comes back (precision 0.8); raise it to 15 and the fading label loses its weak end (recall 0.92).

## 2.2.4.4 Hysteresis: let strong edges vouch for weak ones

Look at why 15 loses the label's right end. That edge is *weak but real*: it is the continuation of a strong edge, with lower contrast because of the shadow. Grain, by contrast, produces weak responses that are *isolated*. So use two thresholds. Pixels at or above `high` are certain; pixels between `low` and `high` are accepted only if a chain of such pixels connects them to a certain one. This is **hysteresis thresholding**. On a chain of magnitudes `[50, 18, 17, 16, 5, 0, 18, 17]` with `low = 10` and `high = 30`: the 50 is certain, the three weak neighbors after it (18, 17, 16) link up to it and are kept, the 5 is below `low` and ends the chain, and the weak pair 18, 17 at the far end has nothing certain to connect to, so it is dropped.

```text
hysteresis low=10 high=30: [1, 1, 1, 1, 0, 0, 0, 0]
```

The implementation grows the certain set outward one pixel at a time, restricted to the weak pixels, until it stops changing:

```python
def hysteresis(mag, low, high):
    weak = mag >= low
    edges = mag >= high
    while True:
        new = grow(edges) & weak
        if (new == edges).all():
            return edges
        edges = new
```

`edges` starts as the certain pixels. `grow(edges)` marks every pixel touching an edge pixel, including diagonally, and `& weak` discards the ones that are not even weak candidates. Because `edges` is contained in `weak`, `new` always includes the old `edges`; the loop stops when a pass adds nothing. With smoothing, gradient, thinning and hysteresis in a row we have the **Canny algorithm**:

```python
def canny(img, sigma, low, high):
    mag, ang = gradient(gaussian_blur(img, sigma))
    return hysteresis(nms(mag, ang), low, high)
```

```text
Canny low 3 high 15:             (1.0, 1.0, 1.01)
Canny low 4 high 15:             (1.0, 1.0, 1.01)
Canny low 5 high 15:             (1.0, 1.0, 1.01)
```

All three settings give precision 1.0, recall 1.0 and thickness 1.01: every true edge, including the faded end of the label, with no grain and one-pixel lines. Compare with the single-threshold rows above, where changing one number moved the result from noisy to incomplete. What changed is that `high` now only has to be above the noise and below the strong edges, and `low` only has to be above the noise floor: on a flat part of the smoothed scene the gradient magnitude averages about 1.7 with a spread of 0.9 (the script prints `mean 1.66, std 0.89`), so 3 to 5 clears it. That wide plateau of working settings is the practical benefit. (On this one scene a single well-chosen threshold, 8 on the thinned map, comes close with recall 0.99; hysteresis earns its keep by not needing that careful choice.)

Two parameters in this pipeline are tied to the image, not universal. The thresholds are in units of brightness change per pixel, so halving the exposure halves every gradient and silently invalidates them. And `sigma` trades noise against blur exactly as in 2.2.2: too small and grain survives the smoothing, too large and weak edges flatten below `low`.

## 2.2.4.5 Checking against a library

Because our functions are short, they can be compared with a library implementation. OpenCV's `cv2.Sobel` with a 3 x 3 kernel is unnormalized, so dividing by 8 should match ours, and `cv2.Canny` takes its thresholds on that unnormalized scale (our 4 and 15 become 32 and 120), with `L2gradient=True` for the sqrt(gx^2 + gy^2) magnitude we use. The OpenCV documentation describes the two thresholds as the larger one used to find initial strong edge segments and the smaller one used for linking. We smoothed the image ourselves before calling it:

```text
max |Sobel gx - cv2.Sobel/8|: 1.4e-14
Canny pixels: mine 1240, cv2 1240, Dice overlap 0.944 (cv2 4.10.0)
```

The Sobel derivatives agree to rounding error. The two Canny maps contain the same number of pixels and overlap by a Dice score of 0.944 (twice the shared pixels divided by the total of both), so about 6% of pixels differ in position: the implementations break ties in thinning and round angles in slightly different ways, and our version is not a drop-in clone. On the scene's own scoring both reach (1.0, 1.0, 1.01). The same check run in a separate environment with OpenCV 5.1.0 gave identical numbers.

## 2.2.4.6 The complete reference implementation

This script needs only NumPy; the OpenCV cross-check at the end runs only if `cv2` is installed. It was run with Python 3.13.11 and NumPy 2.3.5 and printed the numbers above, ending with `all checks passed`.

```python
import numpy as np

def make_scene(seed=1, H=80, W=240):
    """Bars and a disc (contrast 140), plus a label whose top-lit contrast fades 140 -> 28.
    Returns the clean image and an integer mask of which object each pixel belongs to."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 60.0)
    mask = np.zeros((H, W), int)
    x, k = 6, 1
    while x < 160:
        w = int(rng.integers(6, 16))
        img[8:48, x:x + w] = 200
        mask[8:48, x:x + w] = k
        k, x = k + 1, x + 2 * w
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (yy - 24) ** 2 + (xx - 205) ** 2 < 14 ** 2
    img[disc], mask[disc] = 200, k
    fade = 60 + 140 * (1 - 0.8 * (np.arange(W)[None, :] - 6) / 154.0)
    label = (yy >= 56) & (yy < 76) & (xx >= 6) & (xx < 160)
    img = np.where(label, np.broadcast_to(fade, (H, W)), img)
    mask[label] = k + 1
    return img, mask

def correlate(img, kernel, pad="edge"):
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * p[i:i + H, j:j + W]
    return out

def gaussian_blur(img, sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return correlate(img, np.outer(g, g))

SOBEL_X = np.outer([1, 2, 1], [-1, 0, 1]) / 8.0      # smooth down the column, difference across it
SOBEL_Y = SOBEL_X.T
PREWITT_X = np.outer([1, 1, 1], [-1, 0, 1]) / 6.0
PREWITT_Y = PREWITT_X.T

def gradient(img, kx=SOBEL_X, ky=SOBEL_Y):
    gx, gy = correlate(img, kx), correlate(img, ky)
    return np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx)) % 180   # y axis points down

def shift(a, dy, dx):
    """out[y, x] = a[y + dy, x + dx], with zeros where that falls outside the array."""
    H, W = a.shape
    out = np.zeros_like(a)
    out[max(0, -dy):min(H, H - dy), max(0, -dx):min(W, W - dx)] = \
        a[max(0, dy):min(H, H + dy), max(0, dx):min(W, W + dx)]
    return out

def nms(mag, ang):
    """Keep a pixel only if it is the local maximum along its gradient direction."""
    out = np.zeros_like(mag)
    behind = {0: (0, -1), 45: (-1, -1), 90: (-1, 0), 135: (-1, 1)}   # neighbour in -gradient direction
    sector = (np.round(ang / 45.0).astype(int) % 4) * 45
    for s, (dy, dx) in behind.items():
        before, after = shift(mag, dy, dx), shift(mag, -dy, -dx)
        keep = (sector == s) & (mag >= before) & (mag > after)       # >= on one side only: ties keep one pixel
        out[keep] = mag[keep]
    return out

def grow(mask):
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= shift(mask.astype(float), dy, dx).astype(bool)
    return out

def hysteresis(mag, low, high):
    """Keep strong pixels, plus weak pixels that are connected to them."""
    weak = mag >= low
    edges = mag >= high
    while True:
        new = grow(edges) & weak
        if (new == edges).all():
            return edges
        edges = new

def canny(img, sigma, low, high):
    mag, ang = gradient(gaussian_blur(img, sigma))
    return hysteresis(nms(mag, ang), low, high)

def boundary_truth(mask):
    pad = np.pad(mask, 1, mode="edge")
    H, W = mask.shape
    gt = np.zeros(mask.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        gt |= mask != pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    return gt

def score(det, gt):
    """(precision, recall, detected pixels per unit of boundary length), 1-px tolerance."""
    precision = (det & grow(gt)).sum() / max(det.sum(), 1)
    recall = (gt & grow(det)).sum() / gt.sum()
    return round(float(precision), 2), round(float(recall), 2), round(float(det.sum() / (gt.sum() / 2)), 2)

def edge_image(theta_deg, n=41, sub=8):
    """Anti-aliased straight step edge whose normal points at theta degrees."""
    th = np.radians(theta_deg)
    c = (np.arange(n * sub) + 0.5) / sub - n / 2
    X, Y = np.meshgrid(c, c)
    fine = ((X * np.cos(th) + Y * np.sin(th)) > 0.3).astype(float)
    return fine.reshape(n, sub, n, sub).mean(axis=(1, 3)) * 100

def angle_error(kx, ky):
    errs = []
    for th in range(0, 91, 5):
        im = edge_image(th)
        gx, gy = correlate(im, kx), correlate(im, ky)
        inner = np.hypot(gx, gy)[10:-10, 10:-10]
        y, x = np.unravel_index(inner.argmax(), inner.shape)
        errs.append(abs(np.degrees(np.arctan2(gy[y + 10, x + 10], gx[y + 10, x + 10])) - th))
    return float(np.mean(errs)), float(np.max(errs))

if __name__ == "__main__":
    patch = np.tile(np.array([10, 10, 10, 40, 40.]), (5, 1))
    print("sobel gx row 2:", correlate(patch, SOBEL_X)[2].tolist(), " gy max:", float(np.abs(correlate(patch, SOBEL_Y)).max()))
    for name, (kx, ky) in (("sobel", (SOBEL_X, SOBEL_Y)), ("prewitt", (PREWITT_X, PREWITT_Y))):
        print("%-7s angle error on straight edges: mean %.2f deg, max %.2f deg" % ((name,) + angle_error(kx, ky)))

    m = np.array([[3, 12, 40, 41, 14, 4.]])
    print("nms along a profile:", nms(m, np.zeros_like(m))[0].tolist())
    chain = np.array([[50, 18, 17, 16, 5, 0, 18, 17.]])
    print("hysteresis low=10 high=30:", hysteresis(chain, 10, 30)[0].astype(int).tolist())

    clean, mask = make_scene()
    gt = boundary_truth(mask)
    noisy = np.clip(clean + np.random.default_rng(0).normal(0, 15, clean.shape), 0, 255)
    print("true boundary pixels:", int(gt.sum()))
    raw_mag, _ = gradient(noisy)
    for t in (4, 15, 30):
        print("raw Sobel, threshold %2d:       " % t, score(raw_mag >= t, gt))
    mag, ang = gradient(gaussian_blur(noisy, 1.5))
    for t in (3, 8, 15):
        print("smoothed Sobel, threshold %2d:  " % t, score(mag >= t, gt))
    flat = mag[0:6, 200:236]                                   # a patch with no edges
    print("gradient magnitude on a flat patch: mean %.2f, std %.2f" % (flat.mean(), flat.std()))
    thin = nms(mag, ang)
    for t in (3, 8, 15):
        print("thinned (NMS), threshold %2d:   " % t, score(thin >= t, gt))
    for lo, hi in ((3, 15), (4, 15), (5, 15)):
        print("Canny low %d high %d:            " % (lo, hi), score(hysteresis(thin, lo, hi), gt))

    try:
        import cv2                                           # optional cross-check, not needed
        sm = gaussian_blur(noisy, 1.5)
        ref = cv2.Sobel(sm, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) / 8
        print("max |Sobel gx - cv2.Sobel/8|: %.1e" % np.abs(ref - correlate(sm, SOBEL_X)).max())
        mine = hysteresis(nms(*gradient(sm)), 4, 15)
        theirs = cv2.Canny(np.clip(np.round(sm), 0, 255).astype(np.uint8), 32, 120, apertureSize=3, L2gradient=True) > 0
        print("Canny pixels: mine %d, cv2 %d, Dice overlap %.3f (cv2 %s)" %
              (mine.sum(), theirs.sum(), 2 * (mine & theirs).sum() / (mine.sum() + theirs.sum()), cv2.__version__))
    except ImportError:
        print("(OpenCV not installed: cross-check skipped)")

    # --- checks
    assert correlate(patch, SOBEL_X)[2].tolist() == [0, 0, 15, 15, 0]
    assert angle_error(SOBEL_X, SOBEL_Y)[0] < 1.0 < angle_error(PREWITT_X, PREWITT_Y)[0]
    assert nms(m, np.zeros_like(m))[0].tolist() == [0, 0, 0, 41, 0, 0]
    assert hysteresis(chain, 10, 30)[0].astype(int).tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    p15, r15, t15 = score(raw_mag >= 15, gt)
    assert p15 < 0.8 and t15 > 2.5
    ps, rs, ts = score(thin >= 15, gt)
    pc, rc, tc = score(hysteresis(thin, 4, 15), gt)
    assert rs < 0.95 and pc >= 0.99 and rc >= 0.99 and 0.95 < tc < 1.1
    print("all checks passed")
```

## 2.2.4.7 Try it yourself

1. A patch has two rows of 10 on top and three rows of 40 below. What are the Sobel `gx`, `gy`, magnitude and angle at the first row of 40s, in the middle column? Which way does the arrow point?
2. A magnitude profile across an edge reads `[5, 20, 33, 33, 18, 6]`. Which pixel does non-maximum suppression keep, and why does the tie rule matter?
3. Using `low = 10` and `high = 30`, which pixels of the chain `[8, 25, 24, 35, 22, 9]` survive hysteresis? What changes if `low` is lowered to 8.5?
4. You halve the camera exposure so every brightness difference halves. With `low = 4` and `high = 15`, what happens, and how could the pipeline avoid depending on exposure?

**Solutions.**

1. Each of the three columns reading rows above and below sees a jump of 30, so gx = 0, and gy = (1 + 2 + 1) x 30 / 8 = 15. The magnitude is 15 and the angle is 90 degrees: the arrow points down, toward the brighter rows (the y axis counts down the image), and the edge runs horizontally. The script's `correlate` with `SOBEL_Y` gives exactly this.
2. Index 3 (the second 33) survives. Index 2 has a neighbor of equal value on its right, and the rule requires being strictly greater than the "ahead" neighbor, so it is dropped; index 3 is at least as large as the neighbor behind and strictly larger than the one ahead (18). If both comparisons were strict, the symmetric pair would both lose and the edge would disappear.
3. The strong pixel is 35 (index 3). The weak pixels 25, 24, 22 at indices 1, 2, 4 are at least 10 and connect to it, so the result is `[0, 1, 1, 1, 1, 0]`. The 8 and the 9 are below 10. With `low = 8.5` the 9 at the end becomes a weak pixel adjacent to the kept 22, so it is added: `[0, 1, 1, 1, 1, 1]`, while the 8 is still below 8.5. So `low` controls how far a strong edge's influence extends along a chain.
4. Gradients halve, so the strongest real edges now peak near 18 instead of 37 (still above `high = 15`), while the faded end of the label drops from about 7.5 to about 3.7, just below `low = 4`, and its end of the edge is lost. (These are estimates from halving the earlier peaks, not a rerun.) If the sensor noise stays the same, the grain also sits relatively closer to the thresholds. A fix is to make the thresholds relative to the image, for example taking `high` as a fixed percentile of the gradient magnitudes, or to normalize contrast first (section 2.2.6). Neither choice is tested here, and both need a representative set of photos to tune.

An edge detector is a stack of repairs, each answering a failure of the one before: smoothing for grain, a gradient for direction, thinning for thickness, two thresholds for edges whose strength varies along their length. When a Canny map looks wrong, the useful question is which of the four stages the picture is asking you to adjust.

## Sources

- OpenCV, `cv2.Canny` and `cv2.Sobel` documentation (the docstrings shipped with OpenCV 4.10.0, read locally because the online documentation returned HTTP 403 to this tool). Support the two-threshold behavior (the larger for initial strong segments, the smaller for linking), the `L2gradient` option and the unnormalized 3 x 3 Sobel kernel.
- J. Canny, ["A Computational Approach to Edge Detection"](https://doi.org/10.1109/TPAMI.1986.4767851), IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6), 1986. The origin of the algorithm. The publisher page was not readable here, so this page's description of the stages follows the OpenCV documentation and the experiments above rather than a quotation from the paper.
- NumPy, [numpy.arctan2](https://numpy.org/doc/stable/reference/generated/numpy.arctan2.html) and [numpy.hypot](https://numpy.org/doc/stable/reference/generated/numpy.hypot.html). Support the angle (with the quadrant chosen correctly) and magnitude computations used for the gradient.

The scene, noise level, thresholds and precision/recall tolerance are illustrative choices for this page, with fixed random seeds. All scores come from this one synthetic scene; real photos need their own tuning. The angle-accuracy comparison uses clean, anti-aliased test edges. The OpenCV overlap figures were measured with OpenCV 4.10.0 and, in a separate scratch environment, 5.1.0.

Verified on: 2026-12-11
