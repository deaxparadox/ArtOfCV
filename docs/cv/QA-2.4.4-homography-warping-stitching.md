# 2.4.4 Homography Estimation and Image Warping/Stitching

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.4 Geometric Vision. It uses the plane-to-image mapping `K [r1 r2 t]` from [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md) and [2.4.3](QA-2.4.3-lens-distortion-and-calibration.md), and the RANSAC fitting of [2.3.5](QA-2.3.5-ransac.md).

Two requests arrive at the dock together. The first: a label photographed at a slant is hard to read, and the supervisor wants it shown as if the camera were looking straight at it. The second: a long shelf of parcels does not fit in one frame, so the worker takes two overlapping photos, and the system should join them into one wide picture. The two requests look different but need one idea. In both cases the scene is, or is treated as, a flat surface, and a flat surface seen by two cameras is related by a single 3 x 3 matrix, the **homography**. Estimate that matrix from a few point pairs, and you can re-render either photo from the other's point of view.

## 2.4.4.1 What a homography is, and when it applies

A homography maps a point `(x, y)` of one image to a point `(x', y')` of another by writing it in homogeneous form, multiplying by a 3 x 3 matrix `H`, and dividing by the third coordinate:

x' = (h00 x + h01 y + h02) / (h20 x + h21 y + h22),    y' = (h10 x + h11 y + h12) / (h20 x + h21 y + h22)

Szeliski calls this the projective transform, "also known as a perspective transform or homography", and notes that `H` is defined only up to scale, so it has eight degrees of freedom, not nine. Straight lines stay straight, but parallel lines need not stay parallel, which is what we saw in 2.4.1.

When does such a mapping really relate two photos? Two situations, both of which can be checked numerically.

**A plane seen by two cameras.** In 2.4.3, a plane `Z = 0` seen by a camera with pose `(R, t)` maps to the image by `H = K [r1 r2 t]`, using only the first two columns of `R`. Two cameras with homographies `H1` and `H2` from the same plane therefore relate by `H12 = H2 H1^{-1}`: undo camera 1's mapping to get back to the plane, then apply camera 2's. The script builds two cameras looking at the same plane, projects 40 plane points into both, and finds that `H12` carries the first set onto the second to 1.7e-13 pixel. That is rounding error, because the relation is exact.

**A camera that only rotates.** If the camera turns without moving, the same ray through its center hits the same 3D point whatever the depth, so depth drops out. With camera matrices `K [I | 0]` and `K [R | 0]`, the second image of a point is `K R X` and the first is `K X`, so `H = K R K^{-1}` takes one to the other. This was promised in 2.4.2, where we saw that a rotation shifts every point equally regardless of depth. Checked on 50 points at depths between 1 and 8 meters:

```text
pure rotation: H = K R K^-1 predicts every point (any depth), max error 2.3e-13 px
points on a plane seen from two cameras: max error 1.7e-13 px
```

This second case is why panoramas taken by turning on the spot stitch together, even for scenes of wildly varying depth.

The third case is the one that breaks it. If the camera moves *and* the scene has depth, a plane's homography predicts the wrong place for everything off the plane. Take the same two cameras and 40 points hovering 25 cm above the plane, like the top of a box:

```text
points 0.25 m above the plane (parallax): mispredicted by 49.3 px on average
```

The error is large, 49 pixels, and it is the parallax of 2.4.2: points at different depths shift by different amounts as the camera translates, and one homography cannot capture that. A homography is a statement about a plane or a pure rotation, and a stitch of a three-dimensional scene shot from two positions will align only the dominant plane.

## 2.4.4.2 Estimating H from point pairs

Suppose we know that point `x_i = (x, y)` in one image corresponds to `x_i' = (u, v)` in the other. The unknown is `H`, with nine entries and one free scale. Write out `u = (h0 . x) / (h2 . x)` and `v = (h1 . x) / (h2 . x)`, where `h0, h1, h2` are the three rows of `H` and `x` is the homogeneous `(x, y, 1)`. Multiplying out the denominators turns each into an equation that is *linear* in the nine entries:

h0 . x - u (h2 . x) = 0,    h1 . x - v (h2 . x) = 0

So each pair gives two linear equations, and four pairs give eight, which pins down an eight-degree-of-freedom `H`. With more pairs than four, there are more equations than needed and noise prevents an exact fit; the best compromise in the least-squares sense of the *algebraic* error is the right singular vector of the stacked equation matrix with the smallest singular value (the same SVD trick as for the calibration matrix `B`). This is the **direct linear transform** (DLT).

One practical refinement. The equations mix terms of size 1 (the constant 1), size of pixels (`x`, `u`) and size of pixels squared (`ux`), and their relative scale affects how well the SVD resolves the answer. Zhang's paper remarks that the system is poorly conditioned and that a simple data normalization before solving gives much better results. A standard normalization is to translate each point set so its centroid is at the origin and scale it so that the average distance from the origin is the square root of 2; the matrix found is then converted back to the original coordinates.

```python
def dlt(src, dst, normalize=True):
    def norm(P):
        c = P.mean(0)
        s = np.sqrt(2) / np.mean(np.hypot(*(P - c).T))
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return T, np.c_[P, np.ones(len(P))] @ T.T
    if normalize:
        Ts, S = norm(src)
        Td, D = norm(dst)
    else:
        Ts = Td = np.eye(3)
        S, D = np.c_[src, np.ones(len(src))], np.c_[dst, np.ones(len(dst))]
    rows = []
    for (x, y, _), (u, v, _) in zip(S, D):
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    Hn = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    Hm = np.linalg.inv(Td) @ Hn @ Ts
    return Hm / Hm[2, 2]
```

`norm` returns the normalizing matrix `T` and the normalized homogeneous points. Each pair adds two rows of the equation matrix, one per equation above written out for the nine entries `h00 ... h22`. `np.linalg.svd(...)[2][-1]` is the last row of the right-singular-vector matrix, the direction of smallest singular value, reshaped into a 3 x 3 matrix. The last two lines undo the normalization (`Td^{-1} Hn Ts`) and fix the arbitrary scale by dividing by the bottom-right entry.

Is the normalization worth the trouble? Eight point pairs, each destination measured with 0.5 pixel of noise, error measured as the mean distance between the estimated and the true mapping over the points, 300 random trials:

```text
8 points over a 1280 x 960 image                 error: normalized 0.44 px, not normalized 0.45 px
8 points in a 100 x 100 patch at (3000, 3000)    error: normalized 0.43 px, not normalized 7.49 px
```

For points spread across a normal image it makes no difference, and the plain DLT is fine. For points clustered in a small patch far from the origin, as when a small label sits in a corner of a large image, or when features in the overlap of a mosaic are far from the coordinate origin, the unnormalized version is 17 times worse. Normalization costs a few lines and protects against the bad case, so it belongs in the default.

## 2.4.4.3 Warping: producing the new picture

To render photo A as seen from B's viewpoint, we need a new image whose pixel `(x, y)` shows what A shows at the corresponding place. There are two ways to organize the computation. **Forward mapping** takes each pixel of A, sends it through `H`, and writes its value at the rounded destination. **Inverse mapping** takes each pixel of the *output*, sends it back through `H^{-1}` to find where in A it came from, and reads the value there. The difference matters. Enlarge a 300 x 180 image by a factor of 1.6 with forward mapping, and each source pixel lands on one destination pixel while the destination has 1.6 x 1.6 = 2.56 times as many pixels:

```text
forward mapping (push each source pixel) leaves 61% of the destination region empty
```

Holes everywhere, as expected (1 - 1/2.56 = 61%). Inverse mapping fills every output pixel, but the source position it computes is generally fractional, falling between four source pixels, so we **interpolate**: weight the four neighbors by how close the position is to each, which is **bilinear interpolation** and the same operation used when resizing in 2.1.1.

```python
def warp_perspective(img, H, size, fill=0.0):
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w]
    p = np.stack([xs.ravel(), ys.ravel(), np.ones(w * h)], 1) @ np.linalg.inv(H).T
    sx, sy = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = sx - x0, sy - y0
    inside = (x0 >= 0) & (x0 < img.shape[1] - 1) & (y0 >= 0) & (y0 < img.shape[0] - 1)
    x0, y0 = np.clip(x0, 0, img.shape[1] - 2), np.clip(y0, 0, img.shape[0] - 2)
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
         + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return np.where(inside, v, fill).reshape(h, w), inside.reshape(h, w)
```

`np.mgrid` lists every output pixel, `@ np.linalg.inv(H).T` sends them all back through `H^{-1}` at once, and dividing by the third column gives the fractional source coordinates `(sx, sy)`. `x0, y0` is the pixel to the upper left of that position and `fx, fy` is how far past it the position lies (between 0 and 1), which are exactly the interpolation weights. `inside` marks output pixels whose source position is within the image, and the function returns this mask too because stitching needs to know where the photo actually contributes. OpenCV's `cv2.warpPerspective` with linear interpolation produces nearly the same picture: averaged over a rectified label, the difference is 0.07 gray levels (largest 1.4, from OpenCV's fixed-point arithmetic and edge handling).

**Rectifying the label.** We now have everything for the first request. Photograph a 10 x 6 cm label with a pattern on it from a distance of 30 cm with the label turned about 40 degrees, using the camera of the earlier pages (a 640 x 480 image with `f = 700`). The script renders that photo by warping a label texture through the true homography, so we know what the answer should look like. A person or a corner detector finds the four label corners in the photo:

```text
label corners in the photo: [[273.3, 240.0], [427.3, 241.4], [404.7, 348.6], [251.7, 369.4]]
```

The left edge of the label is about 131 pixels long and the right edge about 110, because of the tilt. To rectify, estimate the homography from these four corners to the corners of a 300 x 180 canvas (the label's shape, 3,000 pixels per meter), and warp the photo through it. Compare the result with the original texture, with noise added to the four corner positions to mimic imperfect detection (20 trials each):

```text
corner noise 0.0 px: rectified label differs from the original by 1.72 grey levels on average
corner noise 0.5 px: rectified label differs from the original by 3.25 grey levels on average
corner noise 2.0 px: rectified label differs from the original by 10.67 grey levels on average
```

With perfect corners the rectified label differs from the original by 1.7 gray levels, which is the unavoidable cost of resampling: the label spans about 150 pixels in the photo and is stretched to 300 in the canvas, so detail has been lost for good. Corner noise of 0.5 pixel (typical of sub-pixel corner detection) roughly doubles the error, and 2 pixels, as from a poor detection, gives a visibly different picture. The accuracy of a rectification is limited by how well the four corners are located, the same sensitivity we met for distance estimates in 2.4.1. OpenCV's `getPerspectiveTransform` gives the same homography as our `dlt` from four points, up to 1e-4 in the matrix entries.

## 2.4.4.4 The pose of the plane, from its homography

2.4.2 promised an account of how `solvePnP` finds the label's pose from four corners. For a plane the answer is now at hand. The homography from the plane to the image is `H = lambda K [r1 r2 t]` for an unknown scale `lambda`, so with `K` known, `K^{-1} H` has the columns `lambda r1`, `lambda r2` and `lambda t`. The columns `r1` and `r2` of a rotation have unit length, so `lambda` is the reciprocal of the length of `K^{-1} h1`, and the third rotation column is `r3 = r1 x r2`. This is Zhang's recipe for the extrinsic parameters, which he follows by finding the closest true rotation matrix to the result, since noise makes the three columns not quite orthonormal. The singular value decomposition does that in one line (replace the singular values by ones):

```python
def pose_from_homography(H, K):
    Kinv = np.linalg.inv(K)
    h1, h2, h3 = H.T
    lam = 1 / np.linalg.norm(Kinv @ h1)
    r1, r2, t = lam * Kinv @ h1, lam * Kinv @ h2, lam * Kinv @ h3
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    return U @ Vt, t
```

`H.T` unpacks into the three columns of `H`. With a homography built from a known pose, the recovery is exact to rounding error:

```text
pose recovered from a homography: max |R - R0| 1.1e-16, max |t - t0| 1.4e-17
```

With four noisy corner pixels, as in 2.4.2, the homography is only approximately right and the result approximate. A library solver typically does more than this, for instance refining the estimate by minimizing the reprojection error, so this is the core of the planar method but not all of it.

## 2.4.4.5 Stitching two photos

For the second request, simulate a shelf as a flat poster of 1 x 0.7 m (the random-rectangle scene, 1 mm per pixel) photographed by two 640 x 480 cameras, one aimed at its left part and one at its right, with slightly different tilts. Each photo is rendered by warping the poster. Because we built the photos from known homographies, the true mapping from photo 2 to photo 1 is known: `H_true = H_p1 H_p2^{-1}`, where `H_p1` and `H_p2` map poster coordinates to each photo.

The pipeline is the one of the preceding pages. Find SIFT features in both photos (2.3.2); match photo 2's descriptors to photo 1's with the nearest-neighbor ratio test at 0.75 (2.3.4); then fit a homography with RANSAC (2.3.5). The new element is that the minimal sample is now four pairs, so the iteration count of 2.3.5 uses `s = 4`, and each sample is checked for degeneracy: if three of the four points lie on a line, the sample does not determine a homography. The check is a cross product test on every triple:

```python
def well_spread(P):
    cross = lambda a, b, c: (P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0])
    return all(abs(cross(a, b, c)) > 100 for a, b, c in itertools.combinations(range(4), 3))

def ransac_homography(P, Q, thr=3.0, p=0.99, max_iter=3000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P)
    best = np.zeros(n, bool)
    needed, tried = max_iter, 0
    while tried < needed:
        idx = rng.choice(n, 4, replace=False)
        tried += 1
        if not (well_spread(P[idx]) and well_spread(Q[idx])):
            continue
        inliers = np.hypot(*(apply_h(dlt(P[idx], Q[idx]), P) - Q).T) < thr
        if inliers.sum() > best.sum():
            best = inliers
            frac = inliers.sum() / n
            needed = min(max_iter, n_iterations(frac, 4, p)) if frac < 1 else tried
    for _ in range(2):
        best = np.hypot(*(apply_h(dlt(P[best], Q[best]), P) - Q).T) < thr
    return dlt(P[best], Q[best]), best, tried
```

The structure is the similarity-transform RANSAC of 2.3.5 with a 4-point `dlt` as the model. (The cross product of two edge vectors is twice a triangle's area; the threshold of 100 square pixels rejects triples that are nearly collinear.) On this data:

```text
features 336 and 302; ratio test keeps 108 matches, of which 83 are right
RANSAC homography (ours): 83 inliers after 11 samples, position error 0.36 px
cv2.findHomography RANSAC: 83 inliers, position error 0.25 px
least squares on every match, no RANSAC: position error 129.25 px
```

Of the 108 matches the ratio test keeps, 83 agree with the true mapping to 3 pixels, so about a quarter are wrong. RANSAC finds the 83 right ones in 11 samples, and the homography's "position error" (the average distance between where it and the true homography send a grid of points) is 0.36 pixel, against 0.25 for OpenCV's implementation. Fitting a homography to all matches without RANSAC, by contrast, gives an error of 129 pixels. The wrong quarter would have destroyed the stitch.

To build the mosaic, find the bounding box of photo 1 together with photo 2's corners mapped through the homography, shift it to positive coordinates, and warp both photos onto that canvas. The alignment quality in the region where they overlap is measured by the average absolute difference of the two warped photos there, compared against alignment with the true homography and with none at all (just placing both photos on the canvas unchanged):

```text
mosaic canvas: 925 x 554 pixels
estimated homography     mean abs difference of the two photos in the overlap: 2.39 grey levels
true homography          mean abs difference of the two photos in the overlap: 2.26 grey levels
no alignment (identity)  mean abs difference of the two photos in the overlap: 27.33 grey levels
```

With the estimated homography the two photos differ in the overlap by 2.39 gray levels, close to the 2.26 achieved with the true one (the remainder being noise and interpolation), against 27.33 for unaligned photos. The mosaic is 925 x 554 pixels, wider than either photo. This page evaluates only the alignment. A visually seamless result also needs blending in the overlap, because exposure and vignetting differ between photos; simple averaging leaves visible seams, and the multi-scale blending that works better (blend each band of a Laplacian pyramid, 2.2.7, with its own transition width) is not implemented here.

## 2.4.4.6 The complete reference implementation

This script needs NumPy and OpenCV (for SIFT and the comparisons). It was run with Python 3.13.11, NumPy 2.3.5 and OpenCV 4.10.0 and ended with `all checks passed`.

```python
import itertools
import math
import cv2
import numpy as np

# ---------------- basics ----------------
def rodr(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]

def apply_h(H, P):
    """Map 2D points (n x 2) through a homography: multiply, then divide by the third coordinate."""
    p = np.c_[P, np.ones(len(P))] @ H.T
    return p[:, :2] / p[:, 2:3]

def project3(M, P3):
    q = P3 @ M.T
    return q[:, :2] / q[:, 2:3]

def dlt(src, dst, normalize=True):
    """Homography with dst ~ H src from n >= 4 point pairs (direct linear transform)."""
    def norm(P):
        c = P.mean(0)
        s = np.sqrt(2) / np.mean(np.hypot(*(P - c).T))
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return T, np.c_[P, np.ones(len(P))] @ T.T
    if normalize:
        Ts, S = norm(src)
        Td, D = norm(dst)
    else:
        Ts = Td = np.eye(3)
        S, D = np.c_[src, np.ones(len(src))], np.c_[dst, np.ones(len(dst))]
    rows = []
    for (x, y, _), (u, v, _) in zip(S, D):                      # each pair gives two linear equations in the 9 entries of H
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    Hn = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)       # the null-space direction of the equations
    Hm = np.linalg.inv(Td) @ Hn @ Ts
    return Hm / Hm[2, 2]

def warp_perspective(img, H, size, fill=0.0):
    """Output pixel (x, y) takes its value from the source at H^-1 (x, y), bilinearly interpolated.
    Returns the warped image and a mask of output pixels that fell inside the source."""
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w]
    p = np.stack([xs.ravel(), ys.ravel(), np.ones(w * h)], 1) @ np.linalg.inv(H).T
    sx, sy = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = sx - x0, sy - y0
    inside = (x0 >= 0) & (x0 < img.shape[1] - 1) & (y0 >= 0) & (y0 < img.shape[0] - 1)
    x0, y0 = np.clip(x0, 0, img.shape[1] - 2), np.clip(y0, 0, img.shape[0] - 2)
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
         + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return np.where(inside, v, fill).reshape(h, w), inside.reshape(h, w)

def n_iterations(w, s, p=0.99):
    return math.ceil(math.log(1 - p) / math.log(1 - w ** s))

def well_spread(P):
    """True if no three of the four points are (nearly) on a line."""
    cross = lambda a, b, c: (P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0])
    return all(abs(cross(a, b, c)) > 100 for a, b, c in itertools.combinations(range(4), 3))

def ransac_homography(P, Q, thr=3.0, p=0.99, max_iter=3000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P)
    best = np.zeros(n, bool)
    needed, tried = max_iter, 0
    while tried < needed:
        idx = rng.choice(n, 4, replace=False)                    # 4 pairs determine a homography
        tried += 1
        if not (well_spread(P[idx]) and well_spread(Q[idx])):
            continue
        inliers = np.hypot(*(apply_h(dlt(P[idx], Q[idx]), P) - Q).T) < thr
        if inliers.sum() > best.sum():
            best = inliers
            frac = inliers.sum() / n
            needed = min(max_iter, n_iterations(frac, 4, p)) if frac < 1 else tried
    for _ in range(2):
        best = np.hypot(*(apply_h(dlt(P[best], Q[best]), P) - Q).T) < thr
    return dlt(P[best], Q[best]), best, tried

def pose_from_homography(H, K):
    """Plane-to-image homography H ~ K [r1 r2 t]  ->  R, t (Zhang's recipe)."""
    Kinv = np.linalg.inv(K)
    h1, h2, h3 = H.T
    lam = 1 / np.linalg.norm(Kinv @ h1)
    r1, r2, t = lam * Kinv @ h1, lam * Kinv @ h2, lam * Kinv @ h3
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])    # noise makes the columns not quite orthonormal
    return U @ Vt, t

# ---------------- test data ----------------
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

K = np.array([[700, 0, 320.0], [0, 700, 240.0], [0, 0, 1]])      # 640 x 480 photos

def plane_camera(center, rotvec, dist, scale):
    """Homography from plane coordinates (in units of 1/scale metres) to pixels, for a camera that
    looks at plane point `center` (metres) from `dist` metres away."""
    R = rodr(rotvec)
    t = np.array([0, 0, dist]) - R @ np.array([center[0], center[1], 0.0])
    return K @ np.c_[R[:, :2], t] @ np.diag([1 / scale, 1 / scale, 1])

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # ---- where homographies come from ----
    R = rodr([0.05, 0.17, -0.03])
    pts3 = rng.uniform([-1, -1, 1], [1, 1, 8], (50, 3))                      # points at many different depths
    before, after = project3(K, pts3), project3(K @ R, pts3)                 # same camera centre, turned by R
    print("pure rotation: H = K R K^-1 predicts every point (any depth), max error %.1e px" %
          np.abs(apply_h(K @ R @ np.linalg.inv(K), before) - after).max())
    R1, t1 = rodr([0.2, -0.3, 0.1]), np.array([0.1, -0.05, 2.0])
    R2, t2 = rodr([-0.1, 0.25, 0.05]), np.array([-0.3, 0.1, 2.4])
    plane = rng.uniform([-0.5, -0.4], [0.5, 0.4], (40, 2))
    H1, H2 = K @ np.c_[R1[:, :2], t1], K @ np.c_[R2[:, :2], t2]
    H12 = H2 @ np.linalg.inv(H1)
    print("points on a plane seen from two cameras: max error %.1e px" % np.abs(apply_h(H12, apply_h(H1, plane)) - apply_h(H2, plane)).max())
    above = np.c_[plane, np.full(len(plane), 0.25)]                           # a box top, 25 cm above the plane
    miss = np.hypot(*(apply_h(H12, project3(K, above @ R1.T + t1)) - project3(K, above @ R2.T + t2)).T)
    print("points 0.25 m above the plane (parallax): mispredicted by %.1f px on average" % miss.mean())

    # ---- does normalizing the coordinates matter? ----
    for label, lo, hi in (("8 points over a 1280 x 960 image", [0, 0], [1280, 960]),
                          ("8 points in a 100 x 100 patch at (3000, 3000)", [3000, 3000], [3100, 3100])):
        out = {True: [], False: []}
        for _ in range(300):
            src = rng.uniform(lo, hi, (8, 2))
            Ht = np.array([[0.9, 0.2, 40], [-0.1, 1.1, 20], [1e-4, 5e-5, 1]])
            dst = apply_h(Ht, src) + rng.normal(0, 0.5, (8, 2))
            for nm in out:
                out[nm].append(np.hypot(*(apply_h(dlt(src, dst, nm), src) - apply_h(Ht, src)).T).mean())
        print("%-48s error: normalized %.2f px, not normalized %.2f px" % (label, np.mean(out[True]), np.mean(out[False])))

    # ---- warping, and rectifying a label ----
    yy, xx = np.mgrid[0:180, 0:300]
    label = np.clip(128 + 60 * np.sin(xx / 17.0) * np.cos(yy / 11.0) + 40 * (((xx // 30) + (yy // 30)) % 2)
                    - 30 * ((xx - 70) ** 2 + (yy - 60) ** 2 < 25 ** 2) + 50 * (xx > 250), 0, 255)
    Rl, tl = rodr([0.25, -0.7, 0.1]), np.array([-0.02, 0.0, 0.3])
    H_label = K @ np.c_[Rl[:, :2], tl] @ np.diag([1 / 3000, 1 / 3000, 1])      # 10 x 6 cm label drawn at 3000 px per metre
    photo, _ = warp_perspective(label, H_label, (640, 480), 128.0)
    texture_corners = np.array([[0, 0], [299, 0], [299, 179], [0, 179]], float)
    photo_corners = apply_h(H_label, texture_corners)
    print("label corners in the photo:", np.round(photo_corners, 1).tolist())
    rect_err = {}
    for noise in (0.0, 0.5, 2.0):
        errs = []
        for _ in range(20):
            Hr = dlt(photo_corners + rng.normal(0, noise, (4, 2)), texture_corners)
            errs.append(np.abs(warp_perspective(photo, Hr, (300, 180))[0] - label)[8:-8, 8:-8].mean())
        rect_err[noise] = np.mean(errs)
        print("corner noise %.1f px: rectified label differs from the original by %.2f grey levels on average" % (noise, rect_err[noise]))
    Hm = dlt(photo_corners, texture_corners)
    Hc = cv2.getPerspectiveTransform(photo_corners.astype(np.float32), texture_corners.astype(np.float32))
    mine = warp_perspective(photo, Hm, (300, 180))[0]
    theirs = cv2.warpPerspective(photo.astype(np.float32), Hm, (300, 180), flags=cv2.INTER_LINEAR)
    print("OpenCV %s: getPerspectiveTransform differs from dlt by %.1e; warpPerspective differs from warp_perspective by %.3f levels on average (max %.2f)" %
          (cv2.__version__, np.abs(Hc / Hc[2, 2] - Hm).max(), np.abs(mine - theirs)[2:-2, 2:-2].mean(), np.abs(mine - theirs)[2:-2, 2:-2].max()))
    Hs = np.array([[1.6, 0.2, 0], [0, 1.6, 0], [0, 0, 1.0]])                   # enlarge by 1.6
    size = (int(300 * 1.6) + 60, int(180 * 1.6) + 40)
    forward = np.zeros(size[::-1], bool)
    q = np.rint(apply_h(Hs, np.c_[xx.ravel(), yy.ravel()].astype(float))).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < size[0]) & (q[:, 1] >= 0) & (q[:, 1] < size[1])
    forward[q[ok, 1], q[ok, 0]] = True
    region = warp_perspective(np.ones((180, 300)), Hs, size)[1]
    print("forward mapping (push each source pixel) leaves %.0f%% of the destination region empty" % (100 * (region & ~forward).sum() / region.sum()))

    # ---- the pose of the plane, straight from the homography ----
    Rt, tt = rodr([0.3, -0.5, 0.1]), np.array([0.05, -0.02, 1.2])
    Rh, th = pose_from_homography(K @ np.c_[Rt[:, :2], tt], K)
    print("pose recovered from a homography: max |R - R0| %.1e, max |t - t0| %.1e" % (np.abs(Rh - Rt).max(), np.abs(th - tt).max()))

    # ---- stitching two photos of a plane ----
    poster = make_scene(H=700, W=1000)                                          # 1 mm per pixel
    Hp1 = plane_camera((0.30, 0.35), [0.12, -0.08, 0.02], 0.9, 1e3)
    Hp2 = plane_camera((0.70, 0.35), [-0.08, 0.22, -0.05], 0.9, 1e3)
    ph1 = warp_perspective(poster, Hp1, (640, 480), 128.0)[0] + np.random.default_rng(1).normal(0, 2, (480, 640))
    ph2 = warp_perspective(poster, Hp2, (640, 480), 128.0)[0] + np.random.default_rng(2).normal(0, 2, (480, 640))
    H_true = Hp1 @ np.linalg.inv(Hp2)                                           # photo 2 -> photo 1
    k1, d1 = features(ph1)
    k2, d2 = features(ph2)
    idx, dist = two_nearest(d2, d1)
    keep = dist[:, 0] / dist[:, 1] < 0.75
    P, Q = k2[keep, :2], k1[idx[keep, 0], :2]
    right = np.hypot(*(apply_h(H_true, P) - Q).T) < 3
    print("features %d and %d; ratio test keeps %d matches, of which %d are right" % (len(k1), len(k2), keep.sum(), right.sum()))
    gx, gy = np.meshgrid(np.arange(40, 640, 60), np.arange(40, 480, 60))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(float)
    def transfer_error(Hx):
        a, b = apply_h(Hx, grid), apply_h(H_true, grid)
        inside = (b[:, 0] > 0) & (b[:, 0] < 640) & (b[:, 1] > 0) & (b[:, 1] < 480)
        return np.hypot(*(a - b).T)[inside].mean()
    H_est, inl, tried = ransac_homography(P, Q)
    H_cv, mask = cv2.findHomography(P.astype(np.float32), Q.astype(np.float32), cv2.RANSAC, 3.0)
    print("RANSAC homography (ours): %d inliers after %d samples, position error %.2f px" % (inl.sum(), tried, transfer_error(H_est)))
    print("cv2.findHomography RANSAC: %d inliers, position error %.2f px" % (mask.sum(), transfer_error(H_cv)))
    print("least squares on every match, no RANSAC: position error %.2f px" % transfer_error(dlt(P, Q)))

    c2 = apply_h(H_est, np.array([[0, 0], [639, 0], [639, 479], [0, 479]], float))
    allc = np.vstack([c2, [[0, 0], [639, 0], [639, 479], [0, 479]]])
    x0, y0 = np.floor(allc.min(0)).astype(int)
    x1, y1 = np.ceil(allc.max(0)).astype(int)
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    canvas = (int(x1 - x0 + 1), int(y1 - y0 + 1))
    print("mosaic canvas: %d x %d pixels" % canvas)
    def overlap_difference(Hx):
        a, ma = warp_perspective(ph1, shift, canvas)
        b, mb = warp_perspective(ph2, shift @ Hx, canvas)
        return np.abs(a - b)[ma & mb].mean()
    diffs = {}
    for name, Hx in (("estimated homography", H_est), ("true homography", H_true), ("no alignment (identity)", np.eye(3))):
        diffs[name] = overlap_difference(Hx)
        print("%-24s mean abs difference of the two photos in the overlap: %.2f grey levels" % (name, diffs[name]))

    # --- checks
    assert np.abs(apply_h(K @ R @ np.linalg.inv(K), before) - after).max() < 1e-8
    assert np.abs(apply_h(H12, apply_h(H1, plane)) - apply_h(H2, plane)).max() < 1e-8 and miss.mean() > 20
    assert out[False] and np.mean(out[True]) < 0.3 * np.mean(out[False])
    assert rect_err[0.0] < rect_err[0.5] < rect_err[2.0] and rect_err[2.0] < 20
    assert np.abs(Rh - Rt).max() < 1e-9 and np.abs(th - tt).max() < 1e-9
    assert transfer_error(H_est) < 1.0 and transfer_error(dlt(P, Q)) > 20 and diffs["no alignment (identity)"] > 5 * diffs["estimated homography"]
    print("all checks passed")
```

## 2.4.4.7 Try it yourself

1. Why are four point pairs enough for a homography, and what goes wrong if three of the four points are collinear?
2. Apply `H = [[1, 0, 10], [0, 1, 5], [0.001, 0, 1]]` to the points `(100, 50)` and `(200, 50)`.
3. You photograph a room twice, moving the camera 1 meter sideways, and try to stitch with one homography. Which parts of the mosaic will line up and which will not? What if you had stood still and only turned?
4. A mosaic is built from features of which half are wrong matches. How many RANSAC samples are needed for 99% confidence with a homography, and how does that compare with the similarity transform of 2.3.5?

**Solutions.**

1. A homography has 8 degrees of freedom (nine entries, one scale) and each pair gives 2 equations, so 4 pairs make exactly 8. If three points are collinear, the equations contributed by the third are linear combinations of those of the other two, because a homography maps lines to lines and the three points are on one line. So the system has fewer than 8 independent equations and many homographies fit; hence the degeneracy check in the code.
2. For `(100, 50)` the third coordinate is `0.001 x 100 + 1 = 1.1`, so the result is `((100 + 10) / 1.1, (50 + 5) / 1.1) = (100, 50)`: the point does not move. For `(200, 50)` it is `1.2`, giving `(210 / 1.2, 55 / 1.2) = (175, 45.83)`. The translation by (10, 5) is cancelled or distorted by the division, depending on how far along `x` the point is, which is how a homography differs from a shift.
3. After a sideways move, only points on the plane that dominated the RANSAC fit will line up (a wall or the floor, whichever has most features). Objects at other depths will be displaced by parallax, by an amount that grows as they leave that plane (49 pixels for a 25 cm offset in the script's setup). If you stand still and only turn, the homography `K R K^-1` is exact for every depth and the whole mosaic lines up.
4. With `w = 0.5` and four-point samples, `log(0.01) / log(1 - 0.5^4) = 72` samples. The two-point similarity transform of 2.3.5 needed 17 for the same inlier fraction, so about four times as many. The exponent in `w^s` is the reason.

A homography is the geometry of a flat world: the same 3 x 3 matrix explains the oblique label, the second photo of a shelf, and the pose of a plane. Estimating it takes four honest pairs and a robust way to find them, and trusting it takes knowing when the world is not flat.

## Sources

- R. Szeliski, ["Computer Vision: Algorithms and Applications"](https://szeliski.org/Book/drafts/SzeliskiBook_20100903_draft.pdf), draft of September 3, 2010, Section 2.1 (2D transformations). Supports the projective transform, also called a perspective transform or homography, as a 3 x 3 matrix acting on homogeneous coordinates, defined only up to scale, with the division by the third coordinate. Read from the author's published draft; numbering differs in later editions.
- Z. Zhang, ["A Flexible New Technique for Camera Calibration"](https://users.ece.northwestern.edu/~yingwu/teaching/EECS432/Reading/Zhang_TR98.pdf), Microsoft Research technical report MSR-TR-98-71, 1998. Supports the plane-to-image homography `H = lambda K [r1 r2 t]` defined up to scale, the recipe `r1 = lambda K^-1 h1`, `r2 = lambda K^-1 h2`, `r3 = r1 x r2`, `t = lambda K^-1 h3` with `lambda = 1 / |K^-1 h1|`, the need for the best rotation matrix (its Appendix C), and the remark that the homography equations are poorly conditioned without data normalization. The paper's treatment of the homography estimation itself was not studied in detail.
- OpenCV, `cv2.findHomography`, `cv2.getPerspectiveTransform`, `cv2.warpPerspective` and `cv2.SIFT_create`, run locally (OpenCV 4.10.0); the online documentation returned HTTP 403 to this tool. They are used only as outside comparisons.

The synthetic label, poster, camera poses, noise levels and all error figures are illustrative, from runs with fixed seeds. The mapping of a plane or a pure rotation by a homography is exact algebra, verified numerically by the script, and not taken from a source document. Blending and seam handling are not implemented.

Verified on: 2026-12-11
