# 2.3.1 Harris Corner Detector

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.3 Feature Detection and Description. It builds on the gradients of [2.2.4](QA-2.2.4-edge-detection.md), the Gaussian window of [2.2.2](QA-2.2.2-common-kernels.md) and the local-maximum idea of non-maximum suppression.

A tilted label has to be straightened (2.4.4), and the same label has to be recognized in two photos taken a second apart. Both jobs need the same raw material: a handful of points on the label that we can find again, in the same place, whatever the noise or the camera position. The four corners of the label are the obvious candidates. We know how to find edges from 2.2.4, so why not use points along an edge?

Try it on paper. Put a small square window on a long straight edge and slide it along the edge: the window sees exactly the same thing at every position. Nothing in the picture says where along the edge you are, so no point on a straight edge can be located by looking at its neighborhood alone. Vision researchers call this the **aperture problem**: through a small aperture, only the motion or position perpendicular to an edge is visible. At a corner it is different, because no direction exists in which the window can slide without the picture changing. The Harris detector turns that observation into a number.

## 2.3.1.1 Measuring "what happens if I shift the window"

Pick a pixel, take a small window around it, and compare the window with the same-sized window shifted by one pixel. The comparison is the sum of squared differences, the SSD of 2.2.7: call it `E(dy, dx)` for a shift of `dy` rows and `dx` columns. Harris and Stephens, who introduced the detector in 1988 as a refinement of Moravec's earlier corner detector, used exactly this local auto-correlation as the starting point. A good corner should have a large `E` for *every* direction of shift.

Test it with the eight one-pixel shifts around a pixel, on a noise-free scene of rectangles (one of them rotated), with a 7 x 7 window:

```python
def shift_energy(img, y, x, half=3):
    win = img[y - half:y + half + 1, x - half:x + half + 1]
    out = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dy, dx) != (0, 0):
                moved = img[y - half + dy:y + half + 1 + dy, x - half + dx:x + half + 1 + dx]
                out[(dy, dx)] = float(((moved - win) ** 2).sum())
    return out
```

`win` is the window around `(y, x)` and `moved` is the window cut one pixel away, so their squared difference summed over the window is `E` for that shift. Run it at three places: a spot on flat background, a spot on the straight top edge of a rectangle, and a rectangle corner.

```text
flat   shifted-window change E: smallest       0, largest       0
edge   shifted-window change E: smallest       0, largest  137200
corner shifted-window change E: smallest   78400, largest  176400
```

The flat spot changes in no direction, the edge changes in all directions except along itself (smallest 0), and the corner changes by at least 78,400 in every one of the eight directions. A corner score could therefore be the *smallest* `E` over all shifts, which is close to Moravec's idea. Moravec checked only a handful of directions, though. Harris and Stephens replaced the search over directions with a formula that covers every small shift at once.

## 2.3.1.2 From shifts to a 2 x 2 matrix

For a small shift `(u, v)` (in x and y), the brightness change at a point is approximately the gradient times the shift: `I(x+u, y+v) - I(x, y)` is about `Ix u + Iy v`, where `Ix` and `Iy` are the gradients of 2.2.4. Square that, add it up over the window with weights `w` (a Gaussian, so that pixels near the center count most), and `E` becomes a quadratic expression in `u` and `v`:

E(u, v) is about A u^2 + 2 C u v + B v^2, with A = sum of w x Ix^2, B = sum of w x Iy^2, C = sum of w x Ix x Iy.

In matrix form E = [u v] M [u v]^T, where M is the symmetric 2 x 2 matrix with A and B on the diagonal and C in both off-diagonal places: the **structure tensor**, also called the second-moment matrix. Everything we need to know about how the window responds to shifts is stored in three numbers. Three sums per pixel, all of which we already know how to compute: gradient products, then a Gaussian blur as the weighted sum.

```python
def structure_tensor(img, sigma=1.5):
    ix, iy = correlate(img, SOBEL_X), correlate(img, SOBEL_X.T)
    w = gaussian_window(sigma)
    return correlate(ix * ix, w), correlate(ix * iy, w), correlate(iy * iy, w)
```

`ix * ix` multiplies the gradient image by itself pixel by pixel, and correlating with the Gaussian window `w` does the weighted sum over each pixel's neighborhood, so the function returns three images, `A`, `C`, `B`. To read M, use its two **eigenvalues**, `lambda1 >= lambda2`: the largest and smallest amounts by which E grows per unit shift, taken along the two perpendicular directions where that growth is extreme (the directions are the eigenvectors; numpy computes eigenvalues of a symmetric matrix with `np.linalg.eigvalsh`). Three situations arise, and the same three probe spots now show them as numbers:

- **Flat:** both small. The window barely changes in any direction.
- **Edge:** one large, one small. It changes fast across the edge and hardly along it.
- **Corner:** both large. It changes fast whichever way you move.

```text
flat   eigenvalues     14.1     10.7   R =      120.6
edge   eigenvalues   2226.8      9.1   R =  -229739.1
corner eigenvalues   1509.8    860.9   R =  1018765.8
```

(Here the image has Gaussian noise of spread 8 added, which is why the flat spot has small but nonzero values.) The pattern is clear: 14 and 11 for flat, 2227 and 9 for the edge, 1510 and 861 for the corner. Since only the eigenvalues matter and not the direction of the edge, the measure does not care how the corner is oriented.

The last column of the table is the **Harris response** `R`, a single number that is large and positive only when both eigenvalues are large. Harris and Stephens noticed that computing eigenvalues is unnecessary, because the determinant of M (the product `lambda1 x lambda2`, equal to `A B - C^2`) and its trace (the sum `lambda1 + lambda2`, equal to `A + B`) can be formed directly from the three sums:

R = det(M) - k x trace(M)^2

with `k` a small constant (values around 0.04 to 0.06 are common, here 0.05). Check it against the corner row: `lambda1 x lambda2 = 1509.8 x 860.9 = 1,299,800`, and `k x trace^2 = 0.05 x (2370.7)^2 = 281,000`, so R is about 1,018,800, matching the table. For the edge row, `lambda2` is almost zero, so the product is small (about 20,000) while `k x trace^2` is about 250,000, making R negative. For the flat row, both terms are tiny. So R is **positive at corners, negative along edges and near zero on flat areas**, as the original paper states.

```python
def harris(img, sigma=1.5, k=0.05):
    a, c, b = structure_tensor(img, sigma)
    return (a * b - c * c) - k * (a + b) ** 2
```

## 2.3.1.3 From a response map to a list of corners

`harris` gives a number at every pixel. A corner shows up as a hill of positive response, so the same trick as in 2.2.4 applies: keep a pixel only if it is the maximum within its neighborhood, and above a threshold. (The original paper nominates a corner pixel when its response is positive and an 8-way local maximum.) We use a 5 x 5 neighborhood, and a threshold expressed as a fraction of the largest response in the image:

```python
def local_max(r, size=5):
    h = size // 2
    H, W = r.shape
    p = np.pad(r, h, mode="constant", constant_values=-np.inf)
    peak = np.max([p[h + dy:h + dy + H, h + dx:h + dx + W]
                   for dy in range(-h, h + 1) for dx in range(-h, h + 1)], axis=0)
    return r >= peak

def corners(img, sigma=1.5, k=0.05, rel=0.05, size=5):
    r = harris(img, sigma, k)
    ys, xs = np.nonzero(local_max(r, size) & (r > rel * r.max()))
    return list(zip(ys.tolist(), xs.tolist())), r
```

`peak` is the maximum of `r` over each pixel's neighborhood (the same shifted-copies trick as the gray-scale dilation of 2.2.5, with `-inf` padding so the border never wins), `r >= peak` marks the pixels that equal their neighborhood maximum, and `np.nonzero` converts the resulting mask to row and column lists. The threshold is relative because R scales with the fourth power of the image contrast: doubling every brightness difference doubles `Ix` and `Iy`, multiplies M by 4, and R, which is quadratic in M, by 16. An absolute threshold would silently change meaning with exposure.

The scene has 16 true corners (four rectangles). We score a detection as correct if it lies within 3 pixels of a true corner, at two noise levels (spread 8 and 25) and three thresholds:

```text
noise  8, threshold 0.01 x max R: 16 points, 16 of 16 true corners recovered
noise  8, threshold 0.05 x max R: 16 points, 16 of 16 true corners recovered
noise  8, threshold 0.20 x max R: 16 points, 16 of 16 true corners recovered
noise 25, threshold 0.01 x max R: 219 points, 16 of 16 true corners recovered
noise 25, threshold 0.05 x max R: 43 points, 16 of 16 true corners recovered
noise 25, threshold 0.20 x max R: 16 points, 16 of 16 true corners recovered
```

All 16 corners are recovered every time, with the rotated label's corners found as readily as the axis-aligned ones. What the threshold controls is the number of spurious points: with heavy noise and a low threshold, 203 extra points appear, since noise creates tiny local peaks, and a threshold of 0.2 times the maximum removes them all. These contrasts are strong (140 levels); a low-contrast corner could fall under a threshold that suits the strong ones, which is why the best threshold depends on the scene.

## 2.3.1.4 What Harris does not do

**Rotation.** The eigenvalues do not depend on how the corner is oriented, so the response should not either. Rotating a square by 0, 15, 30, 45 and 60 degrees and taking the peak response gives:

```text
R at a square's corner when the square is rotated by 0/15/30/45/60 deg: [1139757, 833275, 744134, 723496, 744134]
```

The values are of the same order but not equal: the response at 0 degrees is about 1.6 times that at 45 degrees. The discrete Sobel gradients are slightly anisotropic, and the pixel grid renders a tilted edge differently from an axis-aligned one, so the invariance holds only approximately. All five values are far above the flat and edge values in the table above, so the detector still works, but thresholds should leave room for this variation.

**Scale.** The window has a fixed size, so what counts as a corner depends on how sharply the shape turns *relative to the window*. Take a rounded rectangle, whose corners have a radius of 0, 2, 8 and 15 pixels, and measure the peak response with a window spread of 1.5 and again with 5:

```text
corner radius  0 px: peak R  1139757 with sigma 1.5,  166691 with sigma 5
corner radius  2 px: peak R   790393 with sigma 1.5,  148980 with sigma 5
corner radius  8 px: peak R     1039 with sigma 1.5,   77525 with sigma 5
corner radius 15 px: peak R        0 with sigma 1.5,   23427 with sigma 5
```

With the small window, a corner of radius 8 is almost indistinguishable from an edge (response 1,039 against 1.1 million for the sharp corner), and one of radius 15 is invisible. With the larger window the same corners respond clearly, though the sharp corner's response is lower (166,691 against 1,139,757) and its position is blurred by the wider window. A single fixed window therefore finds only features of one size. This is the same problem as the template of 2.2.7, and the same remedy applies: look at several scales at once. The next page, [2.3.2](QA-2.3.2-sift.md), builds on exactly that.

## 2.3.1.5 Checking against OpenCV

OpenCV's `cv2.cornerHarris` is documented as computing, for each pixel, the gradient covariance matrix M over a `blockSize` x `blockSize` neighborhood and then `det(M) - k x tr(M)^2`. It uses a box window, so our Gaussian version differs by design, but a box-window variant of our code can be compared with it. Matching it exactly takes two facts that I found by experiment rather than from the documentation: the unnormalized Sobel derivatives need to be divided by `4 x blockSize` (for float input), and borders are mirrored. With that:

```text
OpenCV 4.10.0 cornerHarris vs box-window variant: max relative difference 2.0e-07
```

The agreement is to float32 rounding, which confirms that the response is what the documentation says it is, with the scale factor as an implementation detail that matters only if you compare absolute values.

## 2.3.1.6 The complete reference implementation

This script needs NumPy and Pillow (to draw anti-aliased polygons); the OpenCV line runs only if `cv2` is installed. It was run with Python 3.13.11, NumPy 2.3.5, Pillow 12.2.0 and, for the optional line, OpenCV 4.10.0, and ended with `all checks passed`.

```python
import numpy as np
from PIL import Image, ImageDraw

def correlate(img, kernel, pad="edge"):
    H, W = img.shape
    kh, kw = kernel.shape
    p = np.pad(img.astype(float), ((kh // 2,) * 2, (kw // 2,) * 2), mode=pad)
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * p[i:i + H, j:j + W]
    return out

def gaussian_window(sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)

SOBEL_X = np.outer([1, 2, 1], [-1, 0, 1]) / 8.0

def structure_tensor(img, sigma=1.5):
    """Windowed sums of Ix^2, Ix*Iy, Iy^2: the three distinct entries of the 2x2 matrix M."""
    ix, iy = correlate(img, SOBEL_X), correlate(img, SOBEL_X.T)
    w = gaussian_window(sigma)
    return correlate(ix * ix, w), correlate(ix * iy, w), correlate(iy * iy, w)

def harris(img, sigma=1.5, k=0.05):
    a, c, b = structure_tensor(img, sigma)
    return (a * b - c * c) - k * (a + b) ** 2                # det(M) - k * trace(M)^2

def local_max(r, size=5):
    h = size // 2
    H, W = r.shape
    p = np.pad(r, h, mode="constant", constant_values=-np.inf)
    peak = np.max([p[h + dy:h + dy + H, h + dx:h + dx + W]
                   for dy in range(-h, h + 1) for dx in range(-h, h + 1)], axis=0)
    return r >= peak

def corners(img, sigma=1.5, k=0.05, rel=0.05, size=5):
    r = harris(img, sigma, k)
    ys, xs = np.nonzero(local_max(r, size) & (r > rel * r.max()))
    return list(zip(ys.tolist(), xs.tolist())), r

def polygon_image(polys, H, W, sub=4, fill=200, bg=60):
    """Anti-aliased filled polygons: draw at sub-pixel resolution, then average down."""
    big = Image.new("L", (W * sub, H * sub), bg)
    d = ImageDraw.Draw(big)
    for pts in polys:
        d.polygon([(x * sub, y * sub) for x, y in pts], fill=fill)
    return np.asarray(big.resize((W, H), Image.BOX)).astype(float)

def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

def rotated_rect(cx, cy, w, h, deg):
    a = np.radians(deg)
    return [(cx + sx * w / 2 * np.cos(a) - sy * h / 2 * np.sin(a),
             cy + sx * w / 2 * np.sin(a) + sy * h / 2 * np.cos(a)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

def make_scene():
    polys = [rect(10, 12, 60, 50), rect(80, 10, 110, 40), rect(130, 20, 190, 45), rotated_rect(100, 85, 70, 35, 20)]
    truth = [(y, x) for p in polys for x, y in p]              # (row, col) of every true corner
    return polygon_image(polys, 120, 200), np.array(truth, float)

def score(found, truth, tol=3):
    """(found points near a true corner, points found, true corners recovered, true corners)."""
    P = np.array(found, float).reshape(-1, 2)
    good = sum(np.hypot(*(truth - p).T).min() <= tol for p in P)
    hit = sum(len(P) > 0 and np.hypot(*(P - t).T).min() <= tol for t in truth)
    return int(good), len(P), int(hit), len(truth)

def shift_energy(img, y, x, half=3):
    """E(u, v): squared difference between a window and the same window shifted by (dy, dx)."""
    win = img[y - half:y + half + 1, x - half:x + half + 1]
    out = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dy, dx) != (0, 0):
                moved = img[y - half + dy:y + half + 1 + dy, x - half + dx:x + half + 1 + dx]
                out[(dy, dx)] = float(((moved - win) ** 2).sum())
    return out

def harris_box(img, block=3, k=0.05):
    """Variant with a box window and OpenCV's scaling, for the cv2.cornerHarris cross-check."""
    sx = np.outer([1, 2, 1], [-1, 0, 1]).astype(float)
    s = 1.0 / (4 * block)
    ix, iy = correlate(img, sx, "reflect") * s, correlate(img, sx.T, "reflect") * s
    box = np.ones((block, block))
    a, b, c = (correlate(ix * ix, box, "reflect"), correlate(iy * iy, box, "reflect"), correlate(ix * iy, box, "reflect"))
    return a * b - c * c - k * (a + b) ** 2

if __name__ == "__main__":
    clean, truth = make_scene()
    probes = {"flat": (100, 30), "edge": (12, 35), "corner": (12, 10)}
    for name, (y, x) in probes.items():
        e = shift_energy(clean, y, x)
        print("%-6s shifted-window change E: smallest %7.0f, largest %7.0f" % (name, min(e.values()), max(e.values())))

    noisy = clean + np.random.default_rng(0).normal(0, 8, clean.shape)
    a, c, b = structure_tensor(noisy)
    r = harris(noisy)
    for name, (y, x) in probes.items():
        l1, l2 = np.linalg.eigvalsh([[a[y, x], c[y, x]], [c[y, x], b[y, x]]])[::-1]
        print("%-6s eigenvalues %8.1f %8.1f   R = %10.1f" % (name, l1, l2, r[y, x]))

    table = {}
    for noise in (8, 25):
        img = clean + np.random.default_rng(1).normal(0, noise, clean.shape)
        for rel in (0.01, 0.05, 0.2):
            found, _ = corners(img, rel=rel)
            table[(noise, rel)] = score(found, truth)
            print("noise %2d, threshold %.2f x max R: %d points, %d of %d true corners recovered" %
                  (noise, rel, table[(noise, rel)][1], table[(noise, rel)][2], table[(noise, rel)][3]))

    def corner_response(polys, sigma=1.5):
        return harris(polygon_image(polys, 80, 80), sigma).max()      # the square's four corners are equivalent
    print("R at a square's corner when the square is rotated by 0/15/30/45/60 deg:",
          [int(corner_response([rotated_rect(40, 40, 30, 30, d)])) for d in (0, 15, 30, 45, 60)])

    def rounded_corner_response(radius, sigma):
        big = Image.new("L", (400, 400), 60)
        ImageDraw.Draw(big).rounded_rectangle([80, 80, 320, 320], radius=radius * 4, fill=200)
        R = harris(np.asarray(big.resize((100, 100), Image.BOX)).astype(float), sigma)
        return int(R.max())
    rounded = {rad: (rounded_corner_response(rad, 1.5), rounded_corner_response(rad, 5)) for rad in (0, 2, 8, 15)}
    for rad, (s15, s5) in rounded.items():
        print("corner radius %2d px: peak R %8d with sigma 1.5, %7d with sigma 5" % (rad, s15, s5))

    try:
        import cv2
        ref = cv2.cornerHarris(noisy.astype(np.float32), 3, 3, 0.05)
        diff = np.abs(harris_box(noisy) - ref)[3:-3, 3:-3].max() / np.abs(ref).max()
        print("OpenCV %s cornerHarris vs box-window variant: max relative difference %.1e" % (cv2.__version__, diff))
    except ImportError:
        print("(OpenCV not installed: cross-check skipped)")

    # --- checks
    e_flat, e_edge, e_corner = (shift_energy(clean, *probes[n]) for n in ("flat", "edge", "corner"))
    assert max(e_flat.values()) == 0 and min(e_edge.values()) == 0 and max(e_edge.values()) > 1e4 and min(e_corner.values()) > 1e4
    assert r[probes["corner"]] > 1e5 > abs(r[probes["flat"]]) and r[probes["edge"]] < -1e5
    assert table[(8, 0.05)][:3] == (16, 16, 16) and table[(25, 0.2)][:3] == (16, 16, 16) and table[(25, 0.01)][1] > 100
    assert rounded[8][0] < rounded[0][0] / 100 and rounded[8][1] > 50 * rounded[8][0]
    print("all checks passed")
```

## 2.3.1.7 Try it yourself

1. Compute R with `k = 0.05` for eigenvalues (100, 100), (100, 1) and (1, 1). Classify each.
2. In a window, the gradient is `(Ix, Iy) = (10, 0)` at every one of 9 pixels with equal weights of 1. Build M and its eigenvalues. Then rotate the gradient to `(7.07, 7.07)` at every pixel. What changes?
3. The camera exposure is halved. What happens to R, and which part of the detector protects against it?
4. Using the scale table, which window spread would you pick if the labels' corners are rounded with a radius of up to 8 pixels, and what do you give up?

**Solutions.**

1. For (100, 100): det = 10,000 and trace = 200, so R = 10,000 - 0.05 x 40,000 = 8,000, positive, a corner. For (100, 1): det = 100 and trace = 101, so R = 100 - 0.05 x 10,201 = -410.05, negative, an edge. For (1, 1): det = 1 and trace = 2, so R = 1 - 0.2 = 0.8, a small value, flat.
2. With (10, 0) at 9 pixels, A = 9 x 100 = 900, B = 0, C = 0, so the eigenvalues are 900 and 0: an edge. With (7.07, 7.07), A = B = C = 9 x 50 = 450. The matrix is [[450, 450], [450, 450]], whose eigenvalues are 900 and 0. They are the same, because rotating an edge rotates the eigenvectors of M but leaves the eigenvalues unchanged. The same reasoning is why Harris responds to a corner in any orientation.
3. Gradients halve, so M is multiplied by 1/4 and R by 1/16. Choosing the threshold as a fraction of the largest response (the `rel` parameter) protects against it, since the whole map scales together. A fixed absolute threshold would suddenly reject most corners.
4. A spread of 5 is the choice, since at 1.5 a radius-8 corner responds with only 1,039. The cost is a lower response for sharp corners (166,691 against 1,139,757, still easily detected) and a position that is less precisely located, because the window averages over a wider area. If you needed both sharp-corner precision and round-corner detection, you would need several scales, which is the subject of 2.3.2.

A corner is nothing more mysterious than a place where a small window cannot be moved without the picture changing in every direction, and the structure tensor measures exactly that with three sums. Its main limitation is also its main idea: it asks the question at one window size, so it can only find features of the size it was built to see.

## Sources

- C. Harris and M. Stephens, ["A Combined Corner and Edge Detector"](https://bmva-archive.org.uk/bmvc/1988/avc-88-023.pdf), Proceedings of the Alvey Vision Conference, 1988. Supports the shifted-window auto-correlation, the discussion of Moravec's detector and its Gaussian-window refinement, the eigenvalue interpretation, the response `R = Det - k Tr^2` (positive in corner regions, negative in edge regions, small in flat regions) and the selection of 8-way local maxima. The value of `k` is not taken from the paper; the range 0.04 to 0.06 is common practice. The text was read from the archive's PDF, and its equation typography was partly garbled in extraction, so the formulas were checked by the experiments above.
- OpenCV, `cv2.cornerHarris`, as documented in the docstring shipped with OpenCV 4.10.0 (read locally; the online documentation returned HTTP 403 to this tool). Supports the definition of the response as `det(M) - k * tr(M)^2` over a `blockSize` neighborhood. The 1 / (4 x blockSize) scaling and mirrored borders used in the comparison were found empirically.
- NumPy, [numpy.linalg.eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html). Supports the eigenvalue computation for a symmetric matrix used in the probe table.

The scene, noise levels, thresholds and tolerance are illustrative with fixed random seeds, and all counts are measured on that one synthetic image. The rotation and scale tables come from single renderings of a square and a rounded rectangle.

Verified on: 2026-12-11
