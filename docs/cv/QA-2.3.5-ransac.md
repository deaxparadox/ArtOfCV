# 2.3.5 RANSAC for Robust Outlier Rejection

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.3 Feature Detection and Description. It takes the matches of [2.3.4](QA-2.3.4-feature-matching.md) and asks what the geometry between two photos is, in spite of the wrong matches that survive.

The label photographed on the dock and its stored copy are the same object seen twice, once shrunk, rotated and shifted. If we knew the transformation between them, we could straighten the new photo (2.4.4) and compare it with the stored one pixel by pixel. We do not know it, but we have matches, 152 of them after the 0.8 ratio test of 2.3.4. Each correct match says "this point of the first photo is that point of the second", and a handful of correct matches should pin the transformation down. The catch is the 11 wrong ones that remain. A ratio cutoff of 0.6 removes all of them, but also removes 10% of the right ones, and no cutoff guarantees zero. How badly can a few wrong matches hurt?

## 2.3.5.1 One wrong point is enough to ruin a fit

Start with the simplest geometry: points that should lie on a line. Suppose 40 measurements follow `y = 2x + 1` with a little noise, and 20 other points are garbage scattered at random. Fitting by **least squares**, the standard method that minimizes the sum of squared vertical distances to the line (`np.polyfit`), gives a line pulled toward the garbage:

```text
true line y = 2.00 x + 1.00
least squares   y = 1.60 x + 4.75
```

The slope is 20% off and the intercept almost five times too large. The reason is the squaring: a point 30 units from the line contributes 900 to the sum being minimized, which a cluster of good points 0.5 units away cannot outweigh. The fit's error is a compromise, and compromising with garbage gives garbage. The transformation between our two photos is fitted the same way, with the same weakness.

The fix is to stop letting every point vote. Choose a **minimal sample**, just enough points to determine a model exactly: two points for a line. Draw the line through them. Then ask the remaining points to *judge* the line: those within a distance `thr` of it are its **inliers**, the rest are **outliers**. A line through two good points will have many inliers (all the other good points). A line through a garbage point and anything else will have few. Repeat with different random samples, and keep the hypothesis with the most inliers. This is **RANSAC** (random sample consensus), proposed by Fischler and Bolles. Finally, refit by least squares using *only the inliers*, which removes the bias without losing the precision of averaging many points.

```python
def ransac_line(x, y, thr=1.5, iters=50, seed=1, show=0):
    rng = np.random.default_rng(seed)
    best = np.zeros(len(x), bool)
    for t in range(iters):
        i, j = rng.choice(len(x), 2, replace=False)
        if x[i] == x[j]:
            continue
        m = (y[j] - y[i]) / (x[j] - x[i])
        c = y[i] - m * x[i]
        inliers = np.abs(y - (m * x + c)) < thr
        if inliers.sum() > best.sum():
            best = inliers
    return np.polyfit(x[best], y[best], 1), int(best.sum())
```

(The `show` argument, left out here, prints the first few hypotheses.) `best` remembers the largest set of agreeing points so far, as a boolean mask over all 60 points. Each pass picks two distinct indices `i` and `j` with `rng.choice(..., replace=False)`, builds the slope `m` and intercept `c` of the line through them, and marks as inliers every point whose vertical distance to that line is below `thr`. The first four hypotheses of the run:

```text
  sample 1: points 27 and 30 give y = 2.27 x -1.01, 31 points agree
  sample 2: points  2 and 56 give y = 7.18 x -0.25,  6 points agree
  sample 3: points 56 and 48 give y = 3.10 x +18.12,  2 points agree
  sample 4: points 52 and 18 give y = 3.62 x -3.83,  9 points agree
```

The first sample happened to pick two good points (the line is close to the truth, and 31 points agree with it); the next three involve garbage and agree with 6, 2 and 9 points. Sample 1 wins this round, and after 50 samples the final refit on the inliers gives

```text
RANSAC          y = 1.98 x + 1.18  (41 of 60 points agree)
```

against the true 2 and 1. (The two points of the winning sample fix the line only as accurately as those two noisy points allow; refitting on all the inliers averages the noise out. That is why the winning sample is only a candidate and its inlier set drives the final fit.)

## 2.3.5.2 How many samples are enough?

RANSAC is random, so it needs a reason to believe that at least one sample was clean. Let `w` be the fraction of inliers among the data and `s` the sample size. A single random sample consists only of inliers with probability about `w^s` (each of its `s` points is an inlier with probability `w`, and the choices are close to independent when the data set is large). So a sample contains at least one outlier with probability `1 - w^s`, and all `N` samples do so with probability `(1 - w^s)^N`. We want that to be at most `1 - p` for a confidence `p`, say 0.99. Solving for `N`:

N >= log(1 - p) / log(1 - w^s)

```python
def n_iterations(w, s, p=0.99):
    return math.ceil(math.log(1 - p) / math.log(1 - w ** s))
```

```text
samples needed for p = 0.99:  inlier fraction 0.9  0.7  0.5  0.3
   sample size 2:                    3    7   17   49
   sample size 4:                    5   17   72  567
```

With two-point samples, even half-garbage data (`w = 0.5`) needs only 17 samples. The sample size matters a great deal: with four points, as a homography will need in 2.4.4, the same data needs 72, and at 30% inliers 567. The reason is the exponent. Each extra point in the sample is another chance to draw an outlier. This is why RANSAC prefers models with a small minimal sample, and why you should fit the simplest model that is adequate.

The inlier fraction `w` is unknown in practice, but it can be *estimated from the best hypothesis so far*, and `N` recomputed whenever a better one is found: **adaptive RANSAC**, which stops early on clean data. That is what the implementation below does.

## 2.3.5.3 Fitting the transformation between two photos

A shrink, a rotation and a shift form a **similarity transformation**, with four unknowns: the scale, the rotation angle, and the two components of the shift. A neat way to handle it is to write each point `(x, y)` as the complex number `z = x + iy`. Multiplying by a complex number `a` scales by `|a|` and rotates by the angle of `a`, and adding a complex `b` shifts. So the model is just `z' = a z + b`. A correct match gives one such equation, two real constraints (its `x` and `y`), and four unknowns need two matches: the minimal sample is `s = 2`, as for the line. From matches `i` and `j`,

a = (z'_j - z'_i) / (z_j - z_i),  b = z'_i - a z_i

For least squares over many matches, subtracting the means of the points removes `b`, and the best `a` has the closed form `a = sum(conj(zc) * wc) / sum(|zc|^2)`, where `zc` and `wc` are the first and second points with their means subtracted and `conj` is the complex conjugate:

```python
def fit_similarity(P, Q):
    z, w = P[:, 0] + 1j * P[:, 1], Q[:, 0] + 1j * Q[:, 1]
    zc, wc = z - z.mean(), w - w.mean()
    a = (np.conj(zc) * wc).sum() / (np.abs(zc) ** 2).sum()
    return a, w.mean() - a * z.mean()

def residuals(a, b, P, Q):
    return np.abs(a * (P[:, 0] + 1j * P[:, 1]) + b - (Q[:, 0] + 1j * Q[:, 1]))
```

`P` and `Q` hold the matched points, one row each, in the first and second photo. `residuals` is the distance in pixels between where the model sends each point of the first photo and where its match actually is. Now RANSAC with the adaptive iteration count:

```python
def ransac_similarity(P, Q, thr=3.0, p=0.99, max_iter=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P)
    z, w = P[:, 0] + 1j * P[:, 1], Q[:, 0] + 1j * Q[:, 1]
    best = np.zeros(n, bool)
    needed, tried = max_iter, 0
    while tried < needed:
        i, j = rng.choice(n, 2, replace=False)
        tried += 1
        if abs(z[i] - z[j]) < 10:
            continue
        a = (w[j] - w[i]) / (z[j] - z[i])
        b = w[i] - a * z[i]
        inliers = residuals(a, b, P, Q) < thr
        if inliers.sum() > best.sum():
            best = inliers
            frac = inliers.sum() / n
            needed = min(max_iter, n_iterations(frac, 2, p)) if frac < 1 else tried
    for _ in range(2):
        a, b = fit_similarity(P[best], Q[best])
        best = residuals(a, b, P, Q) < thr
    a, b = fit_similarity(P[best], Q[best])
    return a, b, best, tried
```

Every time a hypothesis beats the best, `needed` is recomputed from the new inlier fraction, so `needed` falls as the best model improves (and starts at `max_iter`). The check `abs(z[i] - z[j]) < 10` skips pairs of points less than 10 pixels apart: a transformation determined from two nearby points amplifies any error in them into a large error in scale and rotation. The last loop is the refit: fit on the current inliers, re-collect inliers under the refitted model, and repeat, so that the final answer uses the whole consensus set.

To judge the result we know the truth: scale 0.6, and a rotation of -25 degrees (negative because image rows count downward, as in 2.3.2). "Position error" is the average distance, over a grid of 63 points in the first image, between where the estimated transformation sends the point and where the true transformation does. Two match sets are tested: the 152 matches that pass the ratio test (7% wrong), and the harshest case, taking every keypoint's nearest neighbor with no filtering (249 matches, 42% wrong).

```text
true transformation: scale 0.600, rotation -25.0 deg (negative: image rows point down)
ratio test < 0.8: 152 matches, 7% wrong
  least squares            scale 0.582, rotation  -25.1 deg, position error  2.31 px
  RANSAC                   scale 0.600, rotation  -25.0 deg, position error  0.22 px
  RANSAC kept 139 matches after 3 samples; 139 of them are right
  OpenCV estimateAffinePartial2D: scale 0.600, rotation -25.0 deg, 139 inliers
all nearest neighbors: 249 matches, 42% wrong
  least squares            scale 0.358, rotation  -26.7 deg, position error 30.11 px
  RANSAC                   scale 0.600, rotation  -25.0 deg, position error  0.25 px
  RANSAC kept 144 matches after 11 samples; 143 of them are right
  OpenCV estimateAffinePartial2D: scale 0.600, rotation -24.9 deg, 146 inliers
```

Even the 7% of wrong matches that survive a good ratio test cost least squares a 2.3-pixel position error, a 3% error in scale. With every nearest neighbor included, least squares collapses: scale 0.358, 30 pixels off. RANSAC lands on the truth in both cases (0.22 and 0.25 pixels). It needs 3 samples in the first case (the inlier fraction is high, so the adaptive rule stops almost at once) and 11 in the second, matching the table above for `w` around 0.58. And its consensus set is almost entirely made of right matches (143 of 144). The result agrees with OpenCV's `estimateAffinePartial2D` with its RANSAC option, which fits the same four-parameter model.

The method has a practical limit, which we can find by making the data worse. Keep only 30 of the right matches and all of the wrong ones, giving 134 matches of which 78% are wrong:

```text
hard case: 134 matches, 78% wrong
  least squares            scale 0.207, rotation  -35.5 deg, position error 48.76 px
  RANSAC                   scale 0.598, rotation  -24.8 deg, position error  0.64 px
  RANSAC kept 31 matches after 84 samples
```

RANSAC still recovers the transformation from 78% garbage, with 84 samples. It needs many more here, and a much lower inlier fraction (say 10%) would need hundreds, and with four-point samples would be hopeless.

## 2.3.5.4 Choosing the threshold, and what can go wrong

The inlier threshold `thr` is the one number RANSAC does not choose for itself. It should reflect how accurately the keypoints are located. A rule of thumb: if each coordinate of a matched point has a random error of standard deviation `sigma`, the distance error follows a Rayleigh distribution, and about 99% of correct matches lie within 3 `sigma` (the chance of falling beyond `k sigma` is `exp(-k^2 / 2)`, which is 0.01 at `k = 3.03`). On this scene the threshold matters only mildly:

```text
threshold (all nearest neighbors):
  threshold  0.5 px: 112 matches kept, 112 of them right, position error 0.21 px
  threshold  1.0 px: 137 matches kept, 137 of them right, position error 0.22 px
  threshold  3.0 px: 144 matches kept, 143 of them right, position error 0.25 px
  threshold  6.0 px: 150 matches kept, 145 of them right, position error 0.32 px
  threshold 12.0 px: 151 matches kept, 145 of them right, position error 0.35 px
  threshold 30.0 px: 155 matches kept, 145 of them right, position error 0.41 px
```

A threshold that is too tight throws away good matches (112 kept at 0.5 px instead of 145), which is harmless here because few are enough. One that is too loose lets wrong matches in (10 wrong at 30 px), and the error creeps up. Randomness is the other worry: does the answer depend on the seed? Ten different seeds all kept 144 matches with a position error of 0.25 pixels, so on this data, no. With a much lower inlier fraction, results could differ from run to run, which is a reason to use a generous confidence `p` and to fix the seed when reproducibility matters.

Remember what RANSAC cannot do. It finds the best-supported instance of the model you give it: if the true relationship is not a similarity, it will find the most similarity-like subset of the matches and report that confidently. It also cannot find a model when too few matches are right for any sample to be clean, as the iteration table warned. And the final answer is only as precise as the inliers: the consensus set removes the bias of outliers, not the noise in the points themselves.

## 2.3.5.5 The complete reference implementation

This script needs OpenCV (4.4 or later, for SIFT in the main module), NumPy and Pillow. It was run with Python 3.13.11, NumPy 2.3.5, Pillow 12.2.0 and OpenCV 4.10.0 and ended with `all checks passed`.

```python
import math
import cv2
import numpy as np
from PIL import Image

# ---------------- test data: matches between a photo and a shrunk, rotated copy ----------------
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
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w = img.shape
    small = im.resize((round(w * scale), round(h * scale)), Image.BOX) if scale < 1 else im
    rot = small.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=int(fill))
    (sw, sh), (rw, rh), a = small.size, rot.size, np.radians(deg)
    def to_new(x, y):
        dx = x * scale + 0.5 * scale - 0.5 - (sw - 1) / 2
        dy = y * scale + 0.5 * scale - 0.5 - (sh - 1) / 2
        return dx * np.cos(a) + dy * np.sin(a) + (rw - 1) / 2, -dx * np.sin(a) + dy * np.cos(a) + (rh - 1) / 2
    return np.asarray(rot).astype(float) + np.random.default_rng(seed).normal(0, noise, (rh, rw)), to_new

SIFT = cv2.SIFT_create()

def features(img):
    kp, desc = SIFT.detectAndCompute(np.clip(img, 0, 255).astype(np.uint8), None)
    return np.array([(k.pt[0], k.pt[1], k.size / 2) for k in kp]), desc

def two_nearest(queries, database):
    sq = (queries ** 2).sum(1)[:, None] + (database ** 2).sum(1)[None, :] - 2 * queries @ database.T
    idx = np.argpartition(sq, 1, axis=1)[:, :2]
    rows = np.arange(len(queries))[:, None]
    idx = idx[rows, np.argsort(sq[rows, idx], axis=1)]
    return idx, np.sqrt(np.maximum(sq[rows, idx], 0))

# ---------------- RANSAC ----------------
def n_iterations(w, s, p=0.99):
    """Samples needed so that, with probability p, at least one of them has no outlier.
    One sample of s points is all inliers with probability w^s."""
    return math.ceil(math.log(1 - p) / math.log(1 - w ** s))

def ransac_line(x, y, thr=1.5, iters=50, seed=1, show=0):
    rng = np.random.default_rng(seed)
    best = np.zeros(len(x), bool)
    for t in range(iters):
        i, j = rng.choice(len(x), 2, replace=False)
        if x[i] == x[j]:
            continue
        m = (y[j] - y[i]) / (x[j] - x[i])
        c = y[i] - m * x[i]
        inliers = np.abs(y - (m * x + c)) < thr
        if t < show:
            print("  sample %d: points %2d and %2d give y = %.2f x %+.2f, %2d points agree" % (t + 1, i, j, m, c, inliers.sum()))
        if inliers.sum() > best.sum():
            best = inliers
    return np.polyfit(x[best], y[best], 1), int(best.sum())          # refit on all inliers

def fit_similarity(P, Q):
    """Least-squares z' = a z + b, with points as complex numbers z = x + iy.
    |a| is the scale, angle(a) the rotation, b the shift."""
    z, w = P[:, 0] + 1j * P[:, 1], Q[:, 0] + 1j * Q[:, 1]
    zc, wc = z - z.mean(), w - w.mean()
    a = (np.conj(zc) * wc).sum() / (np.abs(zc) ** 2).sum()
    return a, w.mean() - a * z.mean()

def residuals(a, b, P, Q):
    return np.abs(a * (P[:, 0] + 1j * P[:, 1]) + b - (Q[:, 0] + 1j * Q[:, 1]))

def ransac_similarity(P, Q, thr=3.0, p=0.99, max_iter=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P)
    z, w = P[:, 0] + 1j * P[:, 1], Q[:, 0] + 1j * Q[:, 1]
    best = np.zeros(n, bool)
    needed, tried = max_iter, 0
    while tried < needed:
        i, j = rng.choice(n, 2, replace=False)
        tried += 1
        if abs(z[i] - z[j]) < 10:                                   # two nearly identical points fix nothing
            continue
        a = (w[j] - w[i]) / (z[j] - z[i])                           # 2 pairs determine a similarity exactly
        b = w[i] - a * z[i]
        inliers = residuals(a, b, P, Q) < thr
        if inliers.sum() > best.sum():
            best = inliers
            frac = inliers.sum() / n
            needed = min(max_iter, n_iterations(frac, 2, p)) if frac < 1 else tried
    for _ in range(2):                                              # refit on the consensus set, re-collect it
        a, b = fit_similarity(P[best], Q[best])
        best = residuals(a, b, P, Q) < thr
    a, b = fit_similarity(P[best], Q[best])
    return a, b, best, tried

if __name__ == "__main__":
    # ---- a line with 20 outliers among 60 points ----
    rng = np.random.default_rng(0)
    x = np.r_[rng.uniform(0, 10, 40), rng.uniform(0, 10, 20)]
    y = np.r_[2 * x[:40] + 1 + rng.normal(0, 0.5, 40), rng.uniform(-10, 40, 20)]
    m_ls, c_ls = np.polyfit(x, y, 1)
    print("true line y = 2.00 x + 1.00")
    (m_r, c_r), n_in = ransac_line(x, y, show=4)
    print("least squares   y = %.2f x + %.2f" % (m_ls, c_ls))
    print("RANSAC          y = %.2f x + %.2f  (%d of 60 points agree)" % (m_r, c_r, n_in))
    print("samples needed for p = 0.99:  inlier fraction", "  ".join("%.1f" % w for w in (0.9, 0.7, 0.5, 0.3)))
    for s in (2, 4):
        print("   sample size %d:                 " % s, "  ".join("%3d" % n_iterations(w, s) for w in (0.9, 0.7, 0.5, 0.3)))

    # ---- matches between the photo and its shrunk, rotated, noisy copy ----
    A = make_scene()
    B, to_new = transform(A, 0.6, 25, A.mean())
    kA, dA = features(A)
    kB, dB = features(B)
    idx, dist = two_nearest(dA, dB)
    ratio = dist[:, 0] / dist[:, 1]
    P, Q = kA[:, :2], kB[idx[:, 0], :2]                              # every keypoint paired with its nearest neighbor
    truth = np.array([to_new(px, py) for px, py in P])
    right = np.hypot(*(Q - truth).T) <= np.maximum(kB[idx[:, 0], 2], 2)
    grid = np.array([(gx, gy) for gx in range(20, 380, 40) for gy in range(20, 280, 40)], float)
    true_grid = np.array([to_new(gx, gy) for gx, gy in grid])
    true_grid = true_grid[:, 0] + 1j * true_grid[:, 1]

    def report(label, a, b):
        err = np.abs(a * (grid[:, 0] + 1j * grid[:, 1]) + b - true_grid).mean()
        print("  %-24s scale %.3f, rotation %6.1f deg, position error %5.2f px" % (label, abs(a), np.degrees(np.angle(a)), err))
        return err

    print("true transformation: scale 0.600, rotation -25.0 deg (negative: image rows point down)")
    results = {}
    for name, sel in (("ratio test < 0.8", ratio < 0.8), ("all nearest neighbors", np.ones(len(P), bool))):
        Ps, Qs = P[sel], Q[sel]
        print("%s: %d matches, %.0f%% wrong" % (name, sel.sum(), 100 * (1 - right[sel].mean())))
        e_ls = report("least squares", *fit_similarity(Ps, Qs))
        a, b, inl, tried = ransac_similarity(Ps, Qs)
        e_r = report("RANSAC", a, b)
        print("  RANSAC kept %d matches after %d samples; %d of them are right" % (inl.sum(), tried, (inl & right[sel]).sum()))
        results[name] = (e_ls, e_r, int(inl.sum()), int((inl & right[sel]).sum()))
        M, mask = cv2.estimateAffinePartial2D(Ps.astype(np.float32), Qs.astype(np.float32),
                                              method=cv2.RANSAC, ransacReprojThreshold=3.0)
        ac = M[0, 0] + 1j * M[1, 0]
        print("  OpenCV estimateAffinePartial2D: scale %.3f, rotation %.1f deg, %d inliers" % (abs(ac), np.degrees(np.angle(ac)), mask.sum()))

    print("threshold (all nearest neighbors):")
    for thr in (0.5, 1, 3, 6, 12, 30):
        a, b, inl, _ = ransac_similarity(P, Q, thr=thr)
        err = np.abs(a * (grid[:, 0] + 1j * grid[:, 1]) + b - true_grid).mean()
        print("  threshold %4.1f px: %3d matches kept, %3d of them right, position error %.2f px" % (thr, inl.sum(), (inl & right).sum(), err))

    counts, errs = [], []
    for seed in range(10):
        a, b, inl, _ = ransac_similarity(P, Q, seed=seed)
        counts.append(int(inl.sum()))
        errs.append(np.abs(a * (grid[:, 0] + 1j * grid[:, 1]) + b - true_grid).mean())
    print("10 different random seeds: kept %d to %d matches, position error %.2f to %.2f px" % (min(counts), max(counts), min(errs), max(errs)))

    keep = np.r_[np.nonzero(right)[0][:30], np.nonzero(~right)[0]]     # 30 right matches buried in wrong ones
    Ph, Qh = P[keep], Q[keep]
    print("hard case: %d matches, %.0f%% wrong" % (len(keep), 100 * (~right[keep]).mean()))
    report("least squares", *fit_similarity(Ph, Qh))
    a, b, inl, tried = ransac_similarity(Ph, Qh)
    e_hard = report("RANSAC", a, b)
    print("  RANSAC kept %d matches after %d samples" % (inl.sum(), tried))

    # --- checks
    assert abs(c_ls - 1) > 2 and abs(m_ls - 2) > 0.3 and abs(m_r - 2) < 0.15 and abs(c_r - 1) < 0.5
    assert [n_iterations(w, 2) for w in (0.9, 0.7, 0.5, 0.3)] == [3, 7, 17, 49]
    assert [n_iterations(w, 4) for w in (0.9, 0.7, 0.5, 0.3)] == [5, 17, 72, 567]
    r1, r2 = results["ratio test < 0.8"], results["all nearest neighbors"]
    assert r1[1] < 1 < r1[0] and r2[1] < 1 and r2[0] > 20 and r2[3] > 0.95 * r2[2] and e_hard < 2
    assert max(errs) < 1.0
    print("all checks passed")
```

## 2.3.5.6 Try it yourself

1. How many samples do you need for a 99.9% chance of one clean sample, with `w = 0.5`, `s = 4`? And with `p = 0.999`, `w = 0.4`, `s = 2`?
2. Six points are (0,0), (1,1), (2,2), (3,3), (4,10) and (5,5). Which hypotheses are good, which line does RANSAC settle on, and what slope does least squares give?
3. With 80% outliers and two-point samples, how many samples for `p = 0.99`? With 90% outliers? With 80% outliers and four-point samples?
4. Your keypoint positions have an error of about 1.5 pixels in each coordinate. Where would you set the threshold, and why?

**Solutions.**

1. `log(0.001) / log(1 - 0.5^4) = -6.908 / -0.0645 = 107.1`, so 108 samples. For the second, `log(0.001) / log(1 - 0.16) = -6.908 / -0.1744 = 39.6`, so 40.
2. Any pair among (0,0), (1,1), (2,2), (3,3) and (5,5) gives the line `y = x`, with 5 inliers. Any pair that includes (4,10) gives a line with 2 inliers at best. RANSAC settles on `y = x`. Least squares on all six points gives a slope of 1.51 and an intercept of -0.29, pulled up by the one bad point.
3. With 80% outliers, `w = 0.2`: `log(0.01) / log(1 - 0.04) = 112.8`, so 113 samples. With 90% outliers, `w = 0.1`: `log(0.01) / log(1 - 0.01) = 458.2`, so 459. With four-point samples at 80% outliers: `w^4 = 0.0016` and 2,876 samples. The sample size dominates.
4. About 3 `sigma = 4.5` pixels. The distance between a point and its true position has a Rayleigh distribution, and 99% of correct matches fall within about 3.03 `sigma`. (In practice noise from the two photos adds, so values from 4 to 6 pixels are reasonable starting points.) A smaller value discards good matches and a larger one admits more bad ones, as the table of thresholds shows.

RANSAC replaces "fit everything and hope" with "propose, test, and let the data vote": a model with a few exact points as its proposal and the rest of the data as its jury. The price is a random search whose cost grows steeply with the sample size and with the share of garbage, so use the smallest model that tells the truth.

## Sources

- M. A. Fischler and R. C. Bolles, ["Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography"](https://doi.org/10.1145/358669.358692), Communications of the ACM, 24(6), 1981. The origin of RANSAC. The publisher page was not readable here, so the description and the iteration-count derivation on this page are the standard ones, checked by the experiments above rather than quoted from the paper.
- OpenCV, `cv2.estimateAffinePartial2D` and `cv2.SIFT_create`, run locally (OpenCV 4.10.0); the online documentation returned HTTP 403 to this tool. `estimateAffinePartial2D` was used with its `cv2.RANSAC` option as an outside comparison for a four-parameter similarity fit, and its results agree with this page's.
- NumPy, [numpy.polyfit](https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html). Supports the least-squares line fit used as the baseline.

The synthetic scene, the transformation (60% size, 25 degrees, noise of 2), the matches and all error figures are illustrative, from one run with fixed seeds. The claim that the Rayleigh 99% radius is 3.03 sigma is a calculation, not a measurement on this data.

Verified on: 2026-12-11
