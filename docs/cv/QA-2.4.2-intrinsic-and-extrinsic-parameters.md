# 2.4.2 Intrinsic vs. Extrinsic Camera Parameters

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.4 Geometric Vision. [2.4.1](QA-2.4.1-pinhole-camera-model.md) projected points that were already expressed in the camera's own frame, with the label centered in front of the lens. Real photos are not taken that way.

A worker holds the scanner in one hand and the parcel sits on a pallet. The label's corners are naturally described in meters on the label itself: the center is the origin, the corners are at `(±0.05, ±0.03, 0)`. The camera is somewhere else, turned and tilted by some amount nobody measured. To say where each corner lands in the photo, we need two separate pieces of knowledge. One is about the camera as an object: how its lens and sensor turn a direction into a pixel. The other is about this particular photograph: where the camera was standing and which way it was facing. The first is the same for every photo from that camera, and the second changes with every shot. They are called the intrinsic and the extrinsic parameters, and keeping them apart is what makes calibration, pose estimation and stereo possible.

## 2.4.2.1 Extrinsics: where the camera is and which way it looks

Two coordinate frames are involved. The **world frame** is whatever we find convenient for the scene; here, the label's own frame. The **camera frame** of 2.4.1 has its origin at the camera center, `Z` forward, `X` right, `Y` down. The extrinsic parameters convert between them. A rigid motion (no stretching) has two parts: a rotation `R`, a 3 x 3 matrix, and a translation `t`, a 3-vector. A world point `X_w` has camera-frame coordinates

X_cam = R X_w + t

The meaning of `t` is easy to get wrong. Put `X_w = 0`, the world origin, into the formula: `X_cam = t`. So `t` is *where the world origin appears in the camera's frame*, not where the camera stands. The camera's own position, its **center** `C` in world coordinates, is the world point that maps to the camera origin: `R C + t = 0`, so `C = -R^T t` (`R^T`, the transpose, is the inverse of a rotation matrix). A camera 2 meters behind the origin of a world looking straight ahead has `R = I` and `t = (0, 0, 2)`: it is `-t`, not `t`, that tells you where the camera is.

What makes a matrix `R` a rotation? Its columns must be unit-length and mutually perpendicular (so `R^T R = I`) and its determinant must be +1, to exclude mirror images. Nine numbers, six constraints, three degrees of freedom: a rotation has only three free parameters. A convenient way to hold them is a **rotation vector** `w`: a vector pointing along the rotation axis whose length is the rotation angle in radians. Rodrigues's formula turns it into a matrix, `R = I + sin(theta) S + (1 - cos(theta)) S^2`, where `theta = |w|` and `S` is the matrix of the cross product with the unit axis `w / theta`, so that `S v` equals the axis crossed with `v`:

```python
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def rodrigues(w):
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    S = skew(np.asarray(w, float) / theta)
    return np.eye(3) + np.sin(theta) * S + (1 - np.cos(theta)) * S @ S
```

Szeliski's textbook gives the same expression, and notes that the product of axis and angle is a minimal representation of a 3D rotation. As an example, let the camera see the label turned by 30 degrees about the vertical axis (rotation vector `(0, 30 degrees, 0)`) with the label's origin at `t = (0.1, -0.05, 1.5)` meters in the camera frame. Check the matrix and find where the camera stands:

```text
rotation matrix is orthonormal: max |R^T R - I| = 7.4e-18, det R = 1.000000
camera centre in the label frame: [ 0.6634  0.05   -1.349 ]  check R C + t = [-0.  0.  0.]
```

The matrix is orthonormal to rounding error, and the camera is 1.35 meters in front of the label (negative `z`, on the viewing side) and 0.66 meters to one side.

## 2.4.2.2 Intrinsics: what the camera does to a direction

The intrinsic parameters are those of 2.4.1, now listed in full. The focal lengths `f_x` and `f_y` in pixels, the principal point `(c_x, c_y)`, and a fifth number, the **skew** `s`, which accounts for sensor axes that are not exactly perpendicular and is zero for practically all digital cameras:

K = [[f_x, s, c_x], [0, f_y, c_y], [0, 0, 1]]

These five numbers belong to the camera and its lens setting. They stay the same from photo to photo until the zoom or focus changes, which is why a camera needs calibrating only occasionally (2.4.3). The extrinsics, by contrast, are different for every photograph.

## 2.4.2.3 One matrix for the whole journey

Applying the extrinsics and then the intrinsics to a world point gives its pixel. In the homogeneous form of 2.4.1, append a 1 to the world point and multiply by one 3 x 4 matrix, the **camera matrix** or projection matrix:

P = K [R | t]    (the 3 x 3 matrix R and the column t side by side)

and then divide the first two entries of `P (X, Y, Z, 1)^T` by the third. Szeliski writes the same camera matrix. Counting its freedom: 5 intrinsic numbers plus 3 for `R` and 3 for `t` make 11, which is exactly the number of independent entries of a 3 x 4 matrix known only up to an overall scale (12 minus 1). Multiplying all of `P` by a constant changes nothing, because the division by the third coordinate cancels it.

```python
def world_to_camera(Xw, R, t):
    return np.asarray(Xw, float) @ R.T + t

def projection_matrix(K, R, t):
    return K @ np.hstack([R, np.asarray(t, float).reshape(3, 1)])

def project_P(P, Xw):
    h = np.hstack([np.asarray(Xw, float), np.ones((len(Xw), 1))]) @ P.T
    return h[:, :2] / h[:, 2:3]
```

`Xw @ R.T` applies `R` to every row (each row is a point), `np.hstack` joins `R` and `t` into the 3 x 4 block, and the last function appends the 1, multiplies and divides. For our label corners, the two routes (extrinsics first, then 2.4.1's projection; or one product with `P`) agree to rounding error, and the label comes out as a trapezoid, slightly narrower at the end that is farther away:

```text
label corners in the camera frame (depths): [1.525 1.475 1.475 1.525]
pixels by two steps vs by P = K[R|t]: max difference 2.3e-13
pixels of the four corners: [[2133.1, 1346.8], [2322.0, 1341.2], [2322.0, 1469.3], [2133.1, 1470.7]]
```

The depths differ by 5 cm between the left and right edges, because the label is turned, and the projected left edge is shorter (123.9 pixels in height against 128.1 on the right).

Can we go the other way, from a camera matrix to its parts? The left 3 x 3 block of `P` is `K R`, an upper-triangular matrix times a rotation, and any invertible matrix has exactly one such factorization with a positive diagonal in `K`. It is called an RQ decomposition, and NumPy has the closely related QR decomposition: applying `np.linalg.qr` to the flipped and transposed matrix and flipping the factors back gives it. After that `t = K^{-1} P[:, 3]` and `K` is rescaled so its bottom-right entry is 1:

```python
def rq(M):
    Q, R = np.linalg.qr(np.flipud(M).T)
    return np.fliplr(np.flipud(R.T)), np.flipud(Q.T)

def decompose(P):
    Kr, R = rq(P[:, :3])
    signs = np.diag(np.sign(np.diag(Kr)))
    Kr, R = Kr @ signs, signs @ R
    t = np.linalg.solve(Kr, P[:, 3])
    return Kr / Kr[2, 2], R, t
```

`rq` returns an upper-triangular matrix and a rotation whose product is the input. The `signs` line flips the signs of any negative diagonal entries of `K` (and the matching rows of `R`), since the factorization is otherwise unique only up to those signs. Feeding it `7.3 * P`, a deliberately rescaled copy:

```text
recovered from P: max |K - K0| = 5.0e-13, max |R - R0| = 1.6e-16, max |t - t0| = 7.6e-17
```

All three come back, to rounding error. OpenCV's `cv2.decomposeProjectionMatrix` gives the same `K` and `R`. The sign convention matters for a reason Szeliski points out: since `K R` can be re-split in many ways (post-multiply `K` by any rotation and pre-multiply the rest by its inverse), image measurements alone cannot say which way the sensor is "really" oriented. The upper-triangular form with positive diagonal is a convention that makes the split unique.

## 2.4.2.4 What each group of parameters does to a picture

The two groups act on pictures in different ways, and mixing them up is a common mistake in practice. Compare two objects of equal size, 10 cm wide, one 2 m from the camera and the other 3 m. Their pixel widths, and the ratio between them, under three changes:

```text
two 10 cm objects, 2 m and 3 m away     near  157.5 px, far  105.0 px, ratio 1.50
same place, focal length doubled        near  315.0 px, far  210.0 px, ratio 1.50
same lens, camera 1 m closer            near  315.0 px, far  157.5 px, ratio 2.00
```

Doubling the focal length (an intrinsic change, a zoom) doubles both widths but leaves their *ratio* at 1.50: the picture is magnified, with the same perspective. Moving the camera 1 m closer (an extrinsic change) gives the same near-object size, 315 pixels, but the far object is now 157.5, and the ratio is 2.00: the relative sizes changed, because the depths changed. Perspective, the way depth differences show up, depends on where the camera stands, not on the lens setting alone.

The distinction extends to motion. Move the camera 10 cm to the right and look at where two points on the same line of sight, at 1 m and at 5 m, land; then instead turn the camera by one degree:

```text
camera moves 0.1 m to the right: image shifts -315.0 px (point at 1 m) and -63.0 px (at 5 m)
camera turns 1 degree:           image shifts 57.38 px (point at 1 m) and 57.38 px (at 5 m)
```

A translation shifts the image content by `f_x t_x / Z`: 315 pixels for the near point and 63 for the far one, five times less, in proportion to `1 / Z`. This depth-dependent shift is **parallax**, and it is the signal that stereo vision uses to measure depth (2.4.6). A rotation shifts everything by the same amount, whatever the depth: the two points are on the same ray, and a rotation moves rays, not depths. This is why a pure rotation of the camera leaves the geometry of the picture a function of the image alone (a homography, 2.4.4) and carries no depth information.

## 2.4.2.5 Closing the loop: the pose of the label

Back to the dock's problem, now stated precisely. From a photo, with the camera's `K` known (from calibration), find the label's pose: `R` and `t` of the label frame relative to the camera. The label's four corners in its own frame are known (10 x 6 cm) and their four pixels in the photo are found by corner detection (2.3.1). That is four correspondences between known 3D points and pixels, and the task is called the **perspective-n-point** (PnP) problem. OpenCV's `solvePnP` solves it; with the `SOLVEPNP_IPPE` method, which its documentation says needs at least four coplanar points (as a flat label's corners are), it returns the rotation and translation that carry the object frame into the camera frame, which is exactly our `R, t`.

How well does it do when the corner pixels carry noise? Generate the four pixels from the true pose above, add Gaussian noise of 0.5 pixel to each coordinate, solve, and compare with the truth. Over 200 noisy trials:

```text
pose from 4 corners with 0.5 px noise (200 trials): distance error 5.0 mm on average (worst 15.4), tilt error 0.46 degrees (worst 1.53)
```

The label's distance, about 1.5 m, is recovered to 5 millimeters on average and its tilt to within half a degree, from just four noisy corners. That answers the supervisor's question with more information than expected: not only how far the parcel is but how it is turned. How `solvePnP` achieves this, using the plane's homography, is the subject of 2.4.4, and getting `K` in the first place is 2.4.3.

## 2.4.2.6 The complete reference implementation

This script needs NumPy and OpenCV. It was run with Python 3.13.11, NumPy 2.3.5 and OpenCV 4.10.0, and ended with `all checks passed`. The camera constants are illustrative.

```python
import numpy as np
import cv2

FX, FY, CX, CY = 3150.0, 3150.0, 2016.0, 1512.0              # illustrative phone-like camera (see 2.4.1)
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])

def skew(w):
    """Matrix S with S @ v = w x v (cross product)."""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def rodrigues(w):
    """Rotation matrix for the rotation vector w: axis w/|w|, angle |w| (radians)."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    S = skew(np.asarray(w, float) / theta)
    return np.eye(3) + np.sin(theta) * S + (1 - np.cos(theta)) * S @ S

def world_to_camera(Xw, R, t):
    return np.asarray(Xw, float) @ R.T + t                    # X_cam = R X_world + t

def camera_center(R, t):
    return -R.T @ t                                           # the world point that maps to the camera origin

def projection_matrix(K, R, t):
    return K @ np.hstack([R, np.asarray(t, float).reshape(3, 1)])      # P = K [R | t]

def project_P(P, Xw):
    h = np.hstack([np.asarray(Xw, float), np.ones((len(Xw), 1))]) @ P.T
    return h[:, :2] / h[:, 2:3]

def rq(M):
    """M = R Q with R upper triangular and Q a rotation (QR of the flipped matrix, flipped back)."""
    Q, R = np.linalg.qr(np.flipud(M).T)
    return np.fliplr(np.flipud(R.T)), np.flipud(Q.T)

def decompose(P):
    """Recover K, R, t from a 3x4 camera matrix."""
    Kr, R = rq(P[:, :3])
    signs = np.diag(np.sign(np.diag(Kr)))                     # make the diagonal of K positive
    Kr, R = Kr @ signs, signs @ R
    t = np.linalg.solve(Kr, P[:, 3])
    return Kr / Kr[2, 2], R, t

def pixels(P3, fx=FX, fy=FY):
    return np.stack([fx * P3[:, 0] / P3[:, 2] + CX, fy * P3[:, 1] / P3[:, 2] + CY], axis=1)

if __name__ == "__main__":
    # a pose: the camera sees the label turned 30 degrees about the vertical axis, 1.5 m away
    w_true = np.array([0.0, np.radians(30), 0.0])
    R = rodrigues(w_true)
    t = np.array([0.1, -0.05, 1.5])                           # where the label-frame origin sits in camera coordinates
    label = np.array([(-0.05, -0.03, 0), (0.05, -0.03, 0), (0.05, 0.03, 0), (-0.05, 0.03, 0)])   # label frame, metres
    print("rotation matrix is orthonormal: max |R^T R - I| = %.1e, det R = %.6f" % (np.abs(R.T @ R - np.eye(3)).max(), np.linalg.det(R)))
    print("camera centre in the label frame:", np.round(camera_center(R, t), 4), " check R C + t =", np.round(R @ camera_center(R, t) + t, 12))

    cam = world_to_camera(label, R, t)
    P = projection_matrix(K, R, t)
    step = pixels(cam)
    one = project_P(P, label)
    print("label corners in the camera frame (depths):", np.round(cam[:, 2], 4))
    print("pixels by two steps vs by P = K[R|t]: max difference %.1e" % np.abs(step - one).max())
    print("pixels of the four corners:", np.round(one, 1).tolist())

    Kd, Rd, td = decompose(P * 7.3)                           # an arbitrary overall scale does not matter
    print("recovered from P: max |K - K0| = %.1e, max |R - R0| = %.1e, max |t - t0| = %.1e" %
          (np.abs(Kd - K).max(), np.abs(Rd - R).max(), np.abs(td - t).max()))
    print("number of free numbers: 5 intrinsic + 6 extrinsic = 11 = entries of a 3x4 matrix up to scale (12 - 1)")

    # zooming is not moving
    def widths(z1, z2, fx):
        a = pixels(np.array([(-0.05, 0, z1), (0.05, 0, z1)]), fx, fx)[:, 0]
        b = pixels(np.array([(-0.05, 0, z2), (0.05, 0, z2)]), fx, fx)[:, 0]
        return a[1] - a[0], b[1] - b[0]
    print("two 10 cm objects, 2 m and 3 m away     near %6.1f px, far %6.1f px, ratio %.2f" % (*widths(2, 3, FX), widths(2, 3, FX)[0] / widths(2, 3, FX)[1]))
    print("same place, focal length doubled        near %6.1f px, far %6.1f px, ratio %.2f" % (*widths(2, 3, 2 * FX), widths(2, 3, 2 * FX)[0] / widths(2, 3, 2 * FX)[1]))
    print("same lens, camera 1 m closer            near %6.1f px, far %6.1f px, ratio %.2f" % (*widths(1, 2, FX), widths(1, 2, FX)[0] / widths(1, 2, FX)[1]))

    # translation shifts near points more than far points; rotation shifts them equally
    ray = np.array([0.2, 0.1, 1.0])
    near, far = ray * 1.0, ray * 5.0
    shift_t = [pixels(np.array([p - [0.1, 0, 0]]))[0, 0] - pixels(np.array([p]))[0, 0] for p in (near, far)]
    Rs = rodrigues([0, np.radians(1), 0])
    shift_r = [pixels(np.array([Rs @ p]))[0, 0] - pixels(np.array([p]))[0, 0] for p in (near, far)]
    print("camera moves 0.1 m to the right: image shifts %.1f px (point at 1 m) and %.1f px (at 5 m)" % tuple(shift_t))
    print("camera turns 1 degree:           image shifts %.2f px (point at 1 m) and %.2f px (at 5 m)" % tuple(shift_r))

    # OpenCV cross-checks and pose recovery from the label corners
    rvec, _ = cv2.Rodrigues(R)
    ref, _ = cv2.projectPoints(label, rvec, t, K, None)
    print("OpenCV %s projectPoints with the same pose: max difference %.1e px" % (cv2.__version__, np.abs(ref.reshape(-1, 2) - one).max()))
    Kc, Rc, Cc = cv2.decomposeProjectionMatrix(P)[:3]
    print("OpenCV decomposeProjectionMatrix: max |K - K0| = %.1e, max |R - R0| = %.1e" % (np.abs(Kc / Kc[2, 2] - K).max(), np.abs(Rc - R).max()))

    rng = np.random.default_rng(0)
    dist_err, tilt_err = [], []
    for _ in range(200):
        noisy = one + rng.normal(0, 0.5, one.shape)
        ok, rv, tv = cv2.solvePnP(label, noisy, K, None, flags=cv2.SOLVEPNP_IPPE)
        Rr = cv2.Rodrigues(rv)[0]
        dist_err.append(abs(np.linalg.norm(tv) - np.linalg.norm(t)))
        tilt = np.degrees(np.arccos(np.clip((Rr.T @ np.array([0, 0, 1.0]))[2], -1, 1)))      # angle between label normal and view axis
        tilt_err.append(abs(tilt - 30))
    print("pose from 4 corners with 0.5 px noise (200 trials): distance error %.1f mm on average (worst %.1f), tilt error %.2f degrees (worst %.2f)" %
          (1000 * np.mean(dist_err), 1000 * np.max(dist_err), np.mean(tilt_err), np.max(tilt_err)))

    # --- checks
    assert np.abs(R.T @ R - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(R) - 1) < 1e-12
    assert np.allclose(R @ camera_center(R, t) + t, 0, atol=1e-12) and np.allclose(step, one)
    assert np.abs(Kd - K).max() < 1e-6 and np.abs(Rd - R).max() < 1e-9 and np.abs(td - t).max() < 1e-9
    assert abs(widths(2, 3, 2 * FX)[0] / widths(2, 3, 2 * FX)[1] - 1.5) < 1e-9 and abs(widths(1, 2, FX)[0] / widths(1, 2, FX)[1] - 2.0) < 1e-9
    assert abs(shift_t[0] / shift_t[1] - 5) < 1e-6 and abs(shift_r[0] - shift_r[1]) < 1.0
    assert np.abs(ref.reshape(-1, 2) - one).max() < 1e-6 and np.mean(dist_err) < 0.01 and np.mean(tilt_err) < 3
    print("all checks passed")
```

## 2.4.2.7 Try it yourself

1. A camera stands at world position `(1, 0, 0)` looking in the same direction as the world's `Z` axis. What are `R` and `t`? Where does the world origin appear in the camera frame?
2. What is the rotation matrix for the rotation vector `(0, 0, pi/2)`, and where does it send the point `(1, 0, 0)`?
3. The camera moves 5 cm sideways. A point shifts by 78.75 pixels. How far away is it, and what would a point twice as far do?
4. Without changing anything else, you replace the lens with one of double the focal length and walk back until the near object has its old size. What happens to the ratio of near-to-far apparent sizes?

**Solutions.**

1. With the same orientation, `R = I`. The origin of the world appears at `t = -C = (-1, 0, 0)`: one meter to the left of the optical axis in the camera frame. The camera standing 1 m to the right of the origin sees the origin to its left.
2. The axis is `Z` and the angle is 90 degrees, so `R = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]` and `R (1, 0, 0) = (0, 1, 0)`: the `X` axis turns into the `Y` axis.
3. `shift = f_x t_x / Z`, so `Z = f_x t_x / shift = 3150 x 0.05 / 78.75 = 2.0` meters. A point twice as far, 4 m, would shift half as much, 39.4 pixels. Measuring depth this way, from the shift between two views, is the idea behind stereo (2.4.6).
4. Doubling the focal length doubles all sizes, so to restore the near object's size you must double its distance. The far object then is farther too, and the *ratio* of near to far sizes, which is `Z_far / Z_near`, moves toward 1: with objects at 2 m and 3 m the ratio is 1.5, but at 4 m and 5 m it is 1.25. So a telephoto lens flattens perspective, while a wide-angle lens used close exaggerates it, even if the nearest object looks the same size.

Intrinsics describe the camera and extrinsics describe the moment: one set of five numbers shared by every photo, and one set of six that changes with each. Keeping them apart is what lets us calibrate once, then read the pose out of every picture.

## Sources

- R. Szeliski, ["Computer Vision: Algorithms and Applications"](https://szeliski.org/Book/drafts/SzeliskiBook_20100903_draft.pdf), draft of September 3, 2010, Section 2.1 (3D rotations and Rodrigues's formula, camera intrinsics, the camera matrix `P = K[R|t]`, the five-degree-of-freedom upper-triangular `K`, and the ambiguity between `K` and `R`). Read from the author's published draft; equation and page numbers differ in later editions.
- OpenCV, `cv2.Rodrigues`, `cv2.decomposeProjectionMatrix`, `cv2.projectPoints` and `cv2.solvePnP`, run locally (OpenCV 4.10.0) and read through their shipped docstrings; the online documentation returned HTTP 403 to this tool. The `solvePnP` docstring supports the object-to-camera meaning of the returned rotation and translation and the coplanarity requirement of `SOLVEPNP_IPPE`.

The camera constants, label size, pose, noise level and trial count are illustrative values; the error figures come from a simulation with a fixed seed. That `t` is the position of the world origin in the camera frame, and `C = -R^T t`, follows from the algebra on this page and is verified numerically by the script.

Verified on: 2026-12-11
