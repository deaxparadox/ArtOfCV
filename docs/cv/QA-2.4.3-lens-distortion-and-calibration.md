# 2.4.3 Lens Distortion and Camera Calibration (Checkerboard Method)

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.4 Geometric Vision. It supplies what [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md) assumed: the camera constants `K`, and a correction for the one way real lenses break the pinhole model.

When the dock's scanner photographs a pallet from close up with its wide lens, something looks wrong near the edges of the frame. The label of a parcel at the corner of the picture has curved sides, though a label is flat and its edges are straight. And the pose estimates of 2.4.2, which were good to 5 millimeters in simulation, depend on a camera matrix `K` that we simply declared. For a real scanner, nobody has told us its focal length in pixels or where its principal point is. Both problems have one remedy: **calibrate** the camera once, producing `K` and a description of the lens's bending of light, and then undo the bending in every photo.

## 2.4.3.1 How a lens bends straight lines

A pinhole maps straight lines to straight lines (2.4.1). A glass lens does not quite. Light passing far from the lens axis is refracted slightly differently from light near the axis, so image points are displaced toward or away from the center by an amount that depends on their distance from it. This is **radial distortion**. When points move toward the center the picture is **barrel**-shaped, bulging outward; when they move away it is **pincushion**. Szeliski's textbook states the simplest model: if `(x, y)` are the ideal pinhole coordinates, normalized so that `x = X/Z` and `y = Y/Z`, and `r^2 = x^2 + y^2`, the observed coordinates are the ideal ones scaled by a polynomial in `r^2`:

x_d = x (1 + k1 r^2 + k2 r^4 + k3 r^6),    y_d = y (1 + k1 r^2 + k2 r^4 + k3 r^6)

with coefficients `k1, k2, k3`. Points near the center (small `r`) hardly move; those at the edge move most, which is why the curving is visible only near the frame's border. If the lens is not perfectly parallel to the sensor there is also a **tangential** distortion, described by two more coefficients `p1` and `p2`, and the full model, which is the one OpenCV uses, adds

x_d = x radial + 2 p1 x y + p2 (r^2 + 2 x^2),    y_d = y radial + p1 (r^2 + 2 y^2) + 2 p2 x y

where `radial` is the polynomial above. The distortion acts on the normalized coordinates, *before* the intrinsic matrix converts them to pixels, so that the camera's complete projection of 2.4.1 becomes: divide by depth, distort, then apply `f_x, f_y, c_x, c_y`.

```python
def distort(xn, yn, d):
    k1, k2, p1, p2, k3 = d
    r2 = xn ** 2 + yn ** 2
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    return (xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn ** 2),
            yn * radial + p1 * (r2 + 2 * yn ** 2) + 2 * p2 * xn * yn)

def project(Pc, K, d):
    xd, yd = distort(Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2], d)
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)
```

`d` holds the five coefficients in OpenCV's order. Try it on a camera with strong barrel distortion, `k1 = -0.28`, `k2 = 0.10`, `p1 = 0.001`, `p2 = -0.0007` (the true camera of this page's experiments, with `f = 1000` pixels and principal point `(645, 478)` in a 1280 x 960 image; all illustrative). The test object is a straight line in space, 1.2 m wide, at depth 1 m. We measure the root-mean-square (RMS) distance of its image points from their best-fit straight line:

```text
a straight line through the frame: rms distance from straight 0.0000 px with no distortion, 7.7 px with the lens
distortion model vs OpenCV projectPoints: max difference 0.0e+00 px
```

Without distortion the line is straight to rounding error. With the lens it is off by 7.7 pixels RMS, plainly visible. The same formulas give exactly OpenCV's `cv2.projectPoints` (difference 0 pixels), so the model above is the one it implements.

To correct a photo we need the opposite direction: from distorted coordinates back to ideal ones. The polynomial has no closed-form inverse, but a **fixed-point iteration** does the job. Start by guessing that the ideal point equals the observed one; distort the guess; the gap between the result and the observation is how wrong the guess was; correct the guess by that gap; repeat.

```python
def undistort(uv, K, d, iters=20):
    xd, yd = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        gx, gy = distort(x, y, d)
        x, y = x + (xd - gx), y + (yd - gy)
    return np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], axis=1)
```

```text
iterative undistort: max error 4.3e-10 px; vs OpenCV undistortPoints 1.6e-02 px
```

Twenty iterations recover the ideal points to 4e-10 pixels. OpenCV's `undistortPoints` agrees to 0.016 pixel, far below the noise with which corners can be located, so for practical purposes the two are the same.

## 2.4.3.2 What a calibration pattern tells us

Now the reverse problem: from photos, find `K` and the distortion coefficients. We need measurements that depend on them and whose truth we know. A flat **checkerboard** supplies this. Its inner corners are easy to find in an image to a fraction of a pixel, and their positions on the board are known exactly, because we printed it: on a grid with a square size of, say, 4 cm. So each photo gives a list of correspondences, "board point `(X, Y, 0)` meters appears at pixel `(u, v)`".

If the board is a plane with `Z = 0`, 2.4.2's projection `K [R | t]` applied to `(X, Y, 0, 1)` uses only two columns of `R`, `r1` and `r2`, and the plane maps to the image by a 3 x 3 matrix `H = lambda K [r1 r2 t]`, a homography (2.4.4 treats these in depth; here we just need to find one from correspondences). Zhang's method (Microsoft Research, 1998; OpenCV's calibration is documented as based on it) squeezes the camera constants out of such homographies. The vectors `r1` and `r2` are columns of a rotation, so they are perpendicular and have equal length. Writing `h1, h2` for the first two columns of `H`, and `B = K^{-T} K^{-1}` (a symmetric matrix that encodes `K`, with six distinct entries known only up to scale):

h1^T B h2 = 0,    h1^T B h1 = h2^T B h2

Each photo of the board thus provides two linear equations on `B`, regardless of where the board was. With three photos there are six equations for the six entries, enough (two photos suffice if the skew is assumed zero). Solve them by singular value decomposition, then extract `K` from `B` with closed formulas given in the paper's appendix. Zhang's paper also names the main failure: if the board only *translates* between photos, without changing its orientation, the equations repeat each other and no unique `K` results.

The code needs the homography of each view. The standard method is the **direct linear transform** (DLT): each correspondence `(x, y) -> (u, v)` contributes two linear equations in the nine entries of `H`, solved by the smallest singular vector of the stacked matrix. Normalizing the coordinates first (centered, average distance sqrt(2)) keeps the numbers well-conditioned:

```python
def homography(src, dst):
    def normalize(P):
        c = P.mean(0)
        s = np.sqrt(2) / np.mean(np.hypot(*(P - c).T))
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return T, np.c_[P, np.ones(len(P))] @ T.T
    Ts, S = normalize(src)
    Td, D = normalize(dst)
    rows = []
    for (x, y, _), (u, v, _) in zip(S, D):
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    Hn = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    Hm = np.linalg.inv(Td) @ Hn @ Ts
    return Hm / Hm[2, 2]
```

and the intrinsics from a list of homographies:

```python
def zhang_intrinsics(Hs):
    def v(Hm, i, j):
        h = Hm.T
        return np.array([h[i, 0] * h[j, 0], h[i, 0] * h[j, 1] + h[i, 1] * h[j, 0], h[i, 1] * h[j, 1],
                         h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2], h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2], h[i, 2] * h[j, 2]])
    V = np.vstack([row for Hm in Hs for row in (v(Hm, 0, 1), v(Hm, 0, 0) - v(Hm, 1, 1))])
    B11, B12, B22, B13, B23, B33 = np.linalg.svd(V)[2][-1]
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 ** 2)
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    a = np.sqrt(lam / B11)
    b = np.sqrt(lam * B11 / (B11 * B22 - B12 ** 2))
    g = -B12 * a ** 2 * b / lam
    return np.array([[a, g, g * v0 / b - B13 * a ** 2 / lam], [0, b, v0], [0, 0, 1]])
```

The helper `v(Hm, i, j)` builds the row that expresses `h_i^T B h_j` as a dot product with the six unknowns of `B`. Two such rows per view go into `V`, and the singular vector for the smallest singular value is `B` up to scale. The last lines are the extraction formulas from the paper's appendix (One detail: the technical report's printed text gives the last formula as `u0 = gamma v0 / alpha - B13 alpha^2 / lambda`, with `alpha` where this code has `beta` in the first term. The test below with a skewed sensor shows that `beta` is the form that returns the right answer, so the printed `alpha` appears to be a typo.)

## 2.4.3.3 A calibration session, simulated

To test the method we need photos of a board taken by a camera whose true parameters we know. We build them by rendering: a board of 10 x 7 squares of 4 cm, with a white margin, drawn through the distorting camera at 20 random poses (tilts up to about 35 degrees, distances 0.7 to 1.1 m, positions spread around the frame), each as a 1280 x 960 image. Each square's outline is projected with the lens model and filled in, three times supersampled and averaged down. OpenCV's `findChessboardCorners` finds the 9 x 6 inner corners, and `cornerSubPix` refines each to sub-pixel accuracy. Because the truth is known, we can measure the detection itself:

```text
20 of 20 boards found; corner location error: mean 0.137 px, max 0.348 px
```

The corners are found to about 0.14 pixel on average, so any calibration cannot do better than a reprojection error near that. First, run the closed-form method on *distortion-free* pixel data (the same poses, projected without distortion), where it must be exact if the derivation is right:

```text
closed form on distortion-free pixels:   fx 1000.00 fy 1000.00 cx 645.00 cy 478.00 skew -0.0000
```

It is: the focal length and the principal point are recovered exactly. That test has zero skew, so it cannot tell the two forms of the `u0` formula apart. A second test uses a sensor with skew 5 and different focal lengths (`fx = 1000`, `fy = 1100`):

```text
closed form with skew 5 and fy 1100:     fx 1000.00 fy 1100.00 cx 645.00 cy 478.00 skew 5.0000
```

All five parameters are recovered exactly, including the skew, and this is the test that fixes the `beta` in the formula. Now the real data, with the lens bending the corner positions:

```text
closed form on the real distorted pixels: fx 1011.3 fy 1008.9 cx 690.1 cy 548.9 skew -39.5
```

The answers are now wrong, with the principal point 45 and 71 pixels off and a skew of -40 pixels that no real sensor has. The closed-form derivation assumed a pinhole; the distortion violates it, and the error lands wherever the equations have the most slack. The paper's remedy, and what OpenCV does, is to treat the closed form only as a starting guess, then minimize the **reprojection error**: the sum of squared distances between the detected corners and the corners predicted by the full model (intrinsics, distortion, and each view's pose), over all parameters at once, using Levenberg-Marquardt, an iterative least-squares solver. `cv2.calibrateCamera` does this:

```python
def calibrate(views):
    obj = [board_points().astype(np.float32)] * len(views)
    img = [v[2].astype(np.float32).reshape(-1, 1, 2) for v in views]
    rms, K, d, _, _ = cv2.calibrateCamera(obj, img, (W, H), None, None)
    return rms, K, d.ravel()
```

Here `obj` lists the board's 3D corners (the same for every view) and `img` the detected pixels in each view. The function returns `rms`, the root-mean-square reprojection error in pixels; `K`; and the five distortion coefficients. With the first 3, 5, 10 and all 20 views:

```text
true camera:  fx 1000.0 fy 1000.0 cx 645.0 cy 478.0  k1 -0.280 k2 0.100 p1 0.0010 p2 -0.0007
 3 views: fx 1002.3 fy 1002.8 cx 645.8 cy 477.3  k1 -0.298 k2 0.198 p1 0.0014 p2 -0.0018  reprojection rms 0.132 px
 5 views: fx 1001.5 fy 1001.5 cx 645.7 cy 477.3  k1 -0.287 k2 0.152 p1 0.0014 p2 -0.0009  reprojection rms 0.135 px
10 views: fx 1001.6 fy 1001.6 cx 646.2 cy 475.8  k1 -0.290 k2 0.171 p1 0.0012 p2 -0.0009  reprojection rms 0.142 px
20 views: fx 998.9 fy 999.0 cx 645.1 cy 478.2  k1 -0.280 k2 0.112 p1 0.0011 p2 -0.0007  reprojection rms 0.146 px
```

The jump from the closed form is dramatic: the focal length is within 0.3% even with 3 views, and the principal point within about 2 pixels (3 views: cy is 0.7 off; 10 views: cy is 2.2 off). The RMS reprojection error, around 0.13 to 0.15 pixels, sits at the corner-detection noise of 0.14, which is as low as it can go. Not everything is equally well determined, though. `k1` settles quickly, but `k2` is far off with few views (0.198 and 0.152 against a truth of 0.100) and only gets close with 20 (0.112). The higher-order terms trade off against each other and against the focal length, and need more views, spread over the whole frame, to separate.

## 2.4.3.4 When the numbers look good and are wrong

Zhang's degenerate case deserves a demonstration, because it is easy to fall into. Take ten views where the board is always parallel to the sensor, moved around and turned only about the optical axis (tilt zero), and calibrate as before:

```text
10 flat-on views only: fx 765.7 fy 765.6 cx 643.3 cy 478.3 k1 -0.160, reprojection rms 0.158 px
```

The focal length comes out as 766 instead of 1000, 23% off, and `k1` is wrong too. Yet the reprojection error is 0.158 pixel, practically the same as for the good calibrations. This is the danger: with the board parallel to the image plane, a change in focal length can be compensated by a change in the board's distance, so many different parameter sets explain the corners equally well, and the optimizer picks one. A low reprojection error shows that the model fits *these* photos, not that the parameters are true. Hence the practical rules that follow from the experiments: tilt the board substantially between views; cover the whole frame, including corners and edges, since that is where distortion shows; use at least ten sharp views; and judge the result by other evidence than the RMS alone, such as whether `K` is plausible for the lens and whether the result generalizes to photos that were not used.

## 2.4.3.5 Using the calibration: straightening

With `K` and the coefficients, any detected point can be undistorted. As a held-out check, take a row of corners from the first eight boards. The corners in one row of a flat board lie on a straight line in 3D, so they must be collinear in a distortion-free image, and the RMS distance from a best-fit line measures how well the distortion has been removed:

```text
a row of board corners, rms distance from a straight line (px): raw 0.353 (worst 0.91), undistorted with the estimate 0.098, with the true parameters 0.098
```

Raw corner rows deviate by 0.35 pixels on average (0.91 at worst); after undistorting with the 10-view estimate, 0.098 pixel, exactly what undistorting with the *true* parameters gives, and about the level of the corner-detection noise. (A row spans only a short stretch of the image, so the effect is small; across the whole frame, as in the 7.7-pixel line above, it is much larger.) For a whole image the same inverse mapping is applied to every pixel (OpenCV's `cv2.undistort`), and the pose estimation of 2.4.2 on real photos should either undistort the corners first or pass the distortion coefficients to `solvePnP`.

## 2.4.3.6 The complete reference implementation

This script needs NumPy, Pillow and OpenCV. It was run with Python 3.13.11, NumPy 2.3.5, Pillow 12.2.0 and OpenCV 4.10.0, took a few seconds, and ended with `all checks passed`.

```python
import cv2
import numpy as np
from PIL import Image, ImageDraw

# ------------- the camera we pretend to own (unknown to the calibration code) -------------
W, H = 1280, 960
K0 = np.array([[1000, 0, 645.0], [0, 1000, 478.0], [0, 0, 1]])
D0 = np.array([-0.28, 0.10, 0.001, -0.0007, 0.0])           # k1, k2, p1, p2, k3 (strong barrel distortion)
COLS, ROWS, SQ = 9, 6, 0.04                                   # 9 x 6 inner corners, 4 cm squares

# ------------- lens distortion (Brown-Conrady model) -------------
def distort(xn, yn, d):
    """Normalized coordinates x = X/Z, y = Y/Z of an ideal pinhole -> where the lens puts them."""
    k1, k2, p1, p2, k3 = d
    r2 = xn ** 2 + yn ** 2
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    return (xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn ** 2),
            yn * radial + p1 * (r2 + 2 * yn ** 2) + 2 * p2 * xn * yn)

def project(Pc, K, d):
    """Camera-frame points -> pixels, with distortion."""
    xd, yd = distort(Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2], d)
    return np.stack([K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)

def undistort(uv, K, d, iters=20):
    """Invert the distortion by fixed-point iteration: guess the ideal point, distort it, correct the guess."""
    xd, yd = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        gx, gy = distort(x, y, d)
        x, y = x + (xd - gx), y + (yd - gy)
    return np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], axis=1)

# ------------- a synthetic checkerboard photographed from several poses -------------
def board_points():
    return np.array([((i + 1) * SQ, (j + 1) * SQ, 0) for j in range(ROWS) for i in range(COLS)])

def rodr(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]

def random_pose(rng, tilt):
    while True:
        r = np.array([rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(-0.3, 0.3)])
        R = rodr(r)
        t = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2), rng.uniform(0.7, 1.1)]) - R @ np.array([0.2, 0.14, 0.0])
        edge = np.array([(-SQ, -SQ, 0), ((COLS + 2) * SQ, -SQ, 0), ((COLS + 2) * SQ, (ROWS + 2) * SQ, 0), (-SQ, (ROWS + 2) * SQ, 0)])
        uv = project(edge @ R.T + t, K0, D0)
        if (uv[:, 0] > 5).all() and (uv[:, 0] < W - 5).all() and (uv[:, 1] > 5).all() and (uv[:, 1] < H - 5).all():
            return r, t

def render(r, t, sub=3):
    """Draw the board as the distorting camera would see it (3x supersampled, then averaged down)."""
    big = Image.new("L", (W * sub, H * sub), 110)
    draw, R = ImageDraw.Draw(big), rodr(r)
    def quad(x0, y0, x1, y1, fill):
        corners = np.array([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], float)
        outline = [corners[a] * (1 - s) + corners[b] * s for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)) for s in np.linspace(0, 1, 6, endpoint=False)]
        uv = (project(np.array(outline) @ R.T + t, K0, D0) + 0.5) * sub   # pixel centres sit at integer + 0.5 on the canvas
        draw.polygon([tuple(p) for p in uv], fill=fill)
    quad(-SQ, -SQ, (COLS + 2) * SQ, (ROWS + 2) * SQ, 255)
    for j in range(ROWS + 1):
        for i in range(COLS + 1):
            if (i + j) % 2 == 0:
                quad(i * SQ, j * SQ, (i + 1) * SQ, (j + 1) * SQ, 0)
    return np.asarray(big.resize((W, H), Image.BOX))

def photograph(poses):
    """Render each pose, find the inner corners, refine them to sub-pixel accuracy."""
    out = []
    for r, t in poses:
        im = render(r, t)
        ok, c = cv2.findChessboardCorners(im, (COLS, ROWS), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(im, c, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            out.append((r, t, c.reshape(-1, 2)))
    return out

# ------------- Zhang's closed-form step, from homographies -------------
def homography(src, dst):
    """Direct linear transform with coordinate normalization: dst ~ H src (both n x 2)."""
    def normalize(P):
        c = P.mean(0)
        s = np.sqrt(2) / np.mean(np.hypot(*(P - c).T))
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return T, np.c_[P, np.ones(len(P))] @ T.T
    Ts, S = normalize(src)
    Td, D = normalize(dst)
    rows = []
    for (x, y, _), (u, v, _) in zip(S, D):
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    Hn = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    Hm = np.linalg.inv(Td) @ Hn @ Ts
    return Hm / Hm[2, 2]

def zhang_intrinsics(Hs):
    """Each homography H = lambda K [r1 r2 t] gives two equations on B = K^-T K^-1; stack them and solve."""
    def v(Hm, i, j):
        h = Hm.T
        return np.array([h[i, 0] * h[j, 0], h[i, 0] * h[j, 1] + h[i, 1] * h[j, 0], h[i, 1] * h[j, 1],
                         h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2], h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2], h[i, 2] * h[j, 2]])
    V = np.vstack([row for Hm in Hs for row in (v(Hm, 0, 1), v(Hm, 0, 0) - v(Hm, 1, 1))])
    B11, B12, B22, B13, B23, B33 = np.linalg.svd(V)[2][-1]
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 ** 2)
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    a = np.sqrt(lam / B11)
    b = np.sqrt(lam * B11 / (B11 * B22 - B12 ** 2))
    g = -B12 * a ** 2 * b / lam
    return np.array([[a, g, g * v0 / b - B13 * a ** 2 / lam], [0, b, v0], [0, 0, 1]])

def closed_form(views, pixels=None):
    plane = board_points()[:, :2]
    return zhang_intrinsics([homography(plane, v[2] if pixels is None else pixels[i]) for i, v in enumerate(views)])

def calibrate(views):
    obj = [board_points().astype(np.float32)] * len(views)
    img = [v[2].astype(np.float32).reshape(-1, 1, 2) for v in views]
    rms, K, d, _, _ = cv2.calibrateCamera(obj, img, (W, H), None, None)
    return rms, K, d.ravel()

def line_rms(P):
    """RMS distance of points from their best-fit straight line."""
    return np.linalg.svd(P - P.mean(0))[1][-1] / np.sqrt(len(P))

if __name__ == "__main__":
    # a straight 3D line bends in the image
    line = np.array([(x, 0.3, 1.0) for x in np.linspace(-0.6, 0.6, 41)])
    bent = project(line, K0, D0)
    straight = project(line, K0, np.zeros(5))
    print("a straight line through the frame: rms distance from straight %.4f px with no distortion, %.1f px with the lens" %
          (line_rms(straight), line_rms(bent)))
    ref, _ = cv2.projectPoints(line, np.zeros(3), np.zeros(3), K0, D0)
    print("distortion model vs OpenCV projectPoints: max difference %.1e px" % np.abs(ref.reshape(-1, 2) - bent).max())
    back = undistort(bent, K0, D0)
    cvu = cv2.undistortPoints(bent.reshape(-1, 1, 2), K0, D0, P=K0).reshape(-1, 2)
    print("iterative undistort: max error %.1e px; vs OpenCV undistortPoints %.1e px" % (np.abs(back - straight).max(), np.abs(back - cvu).max()))

    rng = np.random.default_rng(0)
    views = photograph([random_pose(rng, 0.6) for _ in range(20)])
    obj = board_points()
    err = np.concatenate([np.hypot(*(v[2] - project(obj @ rodr(v[0]).T + v[1], K0, D0)).T) for v in views])
    print("%d of 20 boards found; corner location error: mean %.3f px, max %.3f px" % (len(views), err.mean(), err.max()))

    ideal = [project(obj @ rodr(v[0]).T + v[1], K0, np.zeros(5)) for v in views]
    Kz = closed_form(views, ideal)
    print("closed form on distortion-free pixels:   fx %.2f fy %.2f cx %.2f cy %.2f skew %.4f" % (Kz[0, 0], Kz[1, 1], Kz[0, 2], Kz[1, 2], Kz[0, 1]))
    Ks = np.array([[1000, 5.0, 645.0], [0, 1100, 478.0], [0, 0, 1]])                 # a sensor with skew 5 and fy = 1100
    Kzs = closed_form(views, [project(obj @ rodr(v[0]).T + v[1], Ks, np.zeros(5)) for v in views])
    print("closed form with skew 5 and fy 1100:     fx %.2f fy %.2f cx %.2f cy %.2f skew %.4f" % (Kzs[0, 0], Kzs[1, 1], Kzs[0, 2], Kzs[1, 2], Kzs[0, 1]))
    Kd = closed_form(views)
    print("closed form on the real distorted pixels: fx %.1f fy %.1f cx %.1f cy %.1f skew %.1f" % (Kd[0, 0], Kd[1, 1], Kd[0, 2], Kd[1, 2], Kd[0, 1]))

    print("true camera:  fx 1000.0 fy 1000.0 cx 645.0 cy 478.0  k1 -0.280 k2 0.100 p1 0.0010 p2 -0.0007")
    fits = {}
    for n in (3, 5, 10, 20):
        rms, K, d = calibrate(views[:n])
        fits[n] = (K, d, rms)
        print("%2d views: fx %.1f fy %.1f cx %.1f cy %.1f  k1 %.3f k2 %.3f p1 %.4f p2 %.4f  reprojection rms %.3f px" %
              (n, K[0, 0], K[1, 1], K[0, 2], K[1, 2], d[0], d[1], d[2], d[3], rms))

    flat_rng = np.random.default_rng(3)
    flat_poses = []
    while len(flat_poses) < 10:
        r, t = random_pose(flat_rng, 0.0)                       # tilt 0: board always parallel to the sensor
        flat_poses.append((np.array([0, 0, r[2]]), t))
    flat = photograph(flat_poses)
    rms_f, K_f, d_f = calibrate(flat)
    print("10 flat-on views only: fx %.1f fy %.1f cx %.1f cy %.1f k1 %.3f, reprojection rms %.3f px" %
          (K_f[0, 0], K_f[1, 1], K_f[0, 2], K_f[1, 2], d_f[0], rms_f))

    K10, d10, _ = fits[10]
    rows = []
    for v in views[:8]:
        top = v[2][:COLS]                                       # one row of corners: straight in 3D
        rows.append((line_rms(top), line_rms(undistort(top, K10, d10)), line_rms(undistort(top, K0, D0))))
    rows = np.array(rows)
    print("a row of board corners, rms distance from a straight line (px): raw %.3f (worst %.2f), undistorted with the estimate %.3f, with the true parameters %.3f" %
          (rows[:, 0].mean(), rows[:, 0].max(), rows[:, 1].mean(), rows[:, 2].mean()))

    # --- checks
    assert line_rms(straight) < 1e-6 and line_rms(bent) > 5 and np.abs(ref.reshape(-1, 2) - bent).max() < 1e-6
    assert np.abs(back - straight).max() < 1e-6 and err.mean() < 0.3 and len(views) == 20
    assert np.abs(Kzs - Ks).max() < 1e-3 and abs(Kz[0, 0] - 1000) < 1e-3 and abs(Kz[0, 2] - 645) < 1e-3 and abs(Kd[0, 2] - 645) > 20
    K20, d20, rms20 = fits[20]
    assert abs(K20[0, 0] - 1000) < 5 and abs(K20[0, 2] - 645) < 5 and abs(d20[0] + 0.28) < 0.02 and rms20 < 0.3
    assert abs(K_f[0, 0] - 1000) > 100 and rms_f < 0.3 and rows[:, 1].mean() < 0.5 * rows[:, 0].mean()
    print("all checks passed")
```

## 2.4.3.7 Try it yourself

1. With only `k1 = -0.28`, where does the normalized point `(0.5, 0.3)` go, and by how many pixels does it move for `f = 1000`? In which direction?
2. How many board views are the minimum for Zhang's closed form, and why? What changes if the skew is known to be zero?
3. A colleague calibrates with ten photos of the board held flat against a wall, facing the camera, and reports a reprojection error of 0.15 pixels. Why should you not trust the focal length?
4. List two checks, other than the reprojection error, that you would make on a new calibration.

**Solutions.**

1. `r^2 = 0.25 + 0.09 = 0.34`, so the factor is `1 - 0.28 x 0.34 = 0.9048`, giving `(0.4524, 0.2714)`. In pixels the point moves from `(500, 300)` to `(452.4, 271.4)` relative to the principal point: 47.6 pixels left and 28.6 pixels up, that is toward the center, the barrel direction (a distance of 55.5 pixels).
2. Each view gives two equations on the six entries of `B`, and `B` is known only up to scale, so five independent unknowns remain; three views give six equations, enough. With zero skew one unknown is fixed and two views suffice, as the paper notes.
3. With the board always parallel to the sensor, the plane's homographies repeat the same constraints (the configuration Zhang calls degenerate), so the focal length cannot be separated from the distance. Many values fit the corners equally well, and the optimizer returns one of them; our experiment got 766 instead of 1000 with a reprojection error as low as the good calibrations. Tilt the board between views.
4. For example: whether the principal point is near the image center and the focal length matches what the lens specification implies; whether the straightness of known straight lines (a board row, a door frame) not used in the calibration improves after undistortion; whether the results are stable when you calibrate again from a different subset of the views.

Calibration works because a flat pattern of known geometry turns the question "what is this camera?" into a least-squares fit. The fit is only as good as the variety of views behind it, and its quality is judged by what it predicts on data it has not seen, not by how well it explains the data it was given.

## Sources

- Z. Zhang, ["A Flexible New Technique for Camera Calibration"](https://users.ece.northwestern.edu/~yingwu/teaching/EECS432/Reading/Zhang_TR98.pdf), Microsoft Research technical report MSR-TR-98-71 (updated March 1999); published in IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(11), 2000. Supports the planar-pattern approach with at least two views, the homography `H = lambda K [r1 r2 t]` with the two constraints on `K^{-T} K^{-1}`, the closed-form extraction formulas of its Appendix B (with the `u0` typo noted above), the closed form followed by a maximum-likelihood (reprojection-error) refinement with Levenberg-Marquardt, radial distortion modeled by `k1` and `k2`, and the degenerate case of a pure translation of the plane. The author's technical-report text was read.
- R. Szeliski, ["Computer Vision: Algorithms and Applications"](https://szeliski.org/Book/drafts/SzeliskiBook_20100903_draft.pdf), draft of September 3, 2010, Section 2.1.6. Supports the radial distortion model `x(1 + k1 r^2 + k2 r^4)`, barrel and pincushion distortion, and the remark that tangential and decentering distortions form a more complete model.
- OpenCV, `cv2.calibrateCamera`, `cv2.findChessboardCorners`, `cv2.cornerSubPix`, `cv2.projectPoints` and `cv2.undistortPoints`, run locally (OpenCV 4.10.0); the online documentation returned HTTP 403 to this tool. The docstring of `cv2.calibrateCameraExtended` states that the algorithm is based on Zhang (2000) and on Bouguet's calibration toolbox. That OpenCV's distortion model has exactly the form given above was verified numerically (`projectPoints` agrees with the script's `project` to 0 pixels).

The camera, distortion, board, poses, noise and all error figures come from a synthetic experiment with fixed seeds; real calibrations will have other noise levels and need real checkerboard photographs. The `p1`, `p2` formulas are given as OpenCV's, checked numerically rather than from a source document.

Verified on: 2026-12-11
