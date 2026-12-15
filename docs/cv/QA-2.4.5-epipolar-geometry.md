# 2.4.5 Epipolar Geometry: Fundamental and Essential Matrices

Part of [2.4 Geometric Vision](README.md#24-geometric-vision) in [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md).

The mosaic from [2.4.4](QA-2.4.4-homography-warping-stitching.md) lines up the shelf face, but the front corners of protruding parcels appear twice. The worker took a step sideways between photos. A corner close to the camera moved farther across the image than a corner on the shelf behind it. The next job is to pair those corners across the photos and eventually measure how far the parcels stick out. Where should the program look in the second photo when it knows a corner's pixel in the first and has no idea how far away it is?

## 2.4.5.1 A known pixel narrows the search to a line

From the pinhole model in [2.4.1](QA-2.4.1-pinhole-camera-model.md), every point along a ray from the first camera projects to the same first pixel. Use the 640 × 480 camera from [2.4.4](QA-2.4.4-homography-warping-stitching.md), with focal length 700 pixels and principal point `(320, 240)`. A corner at pixel `(390, 275)` lies along the ray `Z (0.10, 0.05, 1)` because `(390 - 320) / 700 = 0.10` and `(275 - 240) / 700 = 0.05`. Here `Z` is the depth in meters along the first camera's forward axis.

Suppose the second camera sits 0.20 m to the right and faces the same way. By the coordinate convention of [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md), the same point has coordinates `(0.10 Z - 0.20, 0.05 Z, Z)` in the second camera. The subtraction accounts for the camera's new origin. Dividing by depth and applying the intrinsics gives `u₂ = 390 - 140 / Z` and `v₂ = 275`.

| Possible depth | First pixel | Second pixel |
| --- | --- | --- |
| 1 m | (390, 275) | (250, 275) |
| 2 m | (390, 275) | (320, 275) |
| 4 m | (390, 275) | (355, 275) |

A homography fitted to a front-facing shelf at 4 m sends the corner to `(355, 275)`. If it belongs to a carton at 2 m, the prediction misses by 35 pixels. All three candidates still lie on row 275. A candidate at `(320, 281)` fails this ideal geometric check. A similar-looking corner at `(355, 275)` passes, so the match still needs evidence from the image, such as the local appearance described in [2.3.4](QA-2.3.4-feature-matching.md). Visibility and a known range of working depths can restrict the search further.

```text
one pixel in view 1       possible positions in view 2

    (390, 275) -------> row 275: 250 ---- 320 --- 355
    depth unknown               1 m      2 m     4 m
```

Tilting the second camera can change the slope of the line. The two camera centers and the first ray lie in a plane, the **epipolar plane**. Its intersection with each image plane is an **epipolar line**. The second pixel lies on the line because the 3D corner lies on the first ray. Each epipolar plane contains the line joining the camera centers, called the **baseline**. Consequently all epipolar lines in an image pass through the projection of the other camera's center, the **epipole**. In the parallel example the baseline runs parallel to the image planes, so the epipole is a direction at infinity and the lines remain parallel. A ray along the baseline is exceptional. Every visible point on it projects to the epipole, and the two centers and ray alone give no unique epipolar plane.

## 2.4.5.2 From camera motion to a line in pixels

Keep the first camera's frame as the reference. Write `X₂ = R X₁ + t`, with rotation `R` and the coordinates `t` of camera 1's center expressed in camera 2's frame. Camera 2's center in the first frame is `C₂ = -Rᵀ t`. The separation between the two cameras is the length of either vector.

Write a pixel as a column `p₁ = (u₁, v₁, 1)ᵀ` and undo the first intrinsic matrix `K₁`. The ray direction `x₁ = K₁⁻¹ p₁` is in **normalized camera coordinates**, with focal length 1 and the image origin on the viewing axis. Similarly, `x₂ = K₂⁻¹ p₂`. A 3D point projecting to `p₁` has coordinates `X₁ = Z x₁` in camera 1. Camera 2 sees it along a direction proportional to `Z R x₁ + t`.

The epipolar plane in camera 2's frame therefore contains `t` and `R x₁`. Their cross product `t × (R x₁)` is perpendicular to the plane. For the ray `x₂` to lie in that plane, its dot product with the perpendicular vector must be zero. As in [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md#2421-extrinsics-where-the-camera-is-and-which-way-it-looks), crossing a fixed vector `t` with another vector can be written as multiplication by a matrix `[t]×`. This gives the **essential matrix** `E` and the ray constraint:

```text
E = [t]x R
x2^T E x1 = 0
```

Substitute `K₁⁻¹ p₁` and `K₂⁻¹ p₂` for the rays to write the same constraint in pixels. Here `K₂⁻ᵀ` is the transpose of the inverse.

```text
F = K2^(-T) E K1^(-1)
p2^T F p1 = 0
```

The **fundamental matrix** `F` gives the coefficients `(a, b, c)ᵀ = F p₁` for the image-2 line `a u₂ + b v₂ + c = 0`. Starting from image 2 gives the image-1 line `Fᵀ p₂`. For the parallel capture, `[t]× x₁ = (0, 0.20, -0.010)ᵀ`. Converting the line to pixels and dividing by the coefficient of `v₂` gives `(0, 1, -275)ᵀ`, the same row we found by testing depths. This fragment uses `skew` and `homogeneous` from the reference script. `p1` contains rows of pixels.

```python
E = skew(t) @ R
K_inv = np.linalg.inv(K)
F = K_inv.T @ E @ K_inv  # Both views in this example use K.
line = F @ homogeneous(p1)[0]
```

Multiplying a line's coefficients by any nonzero number leaves the line in place. Both matrices inherit this scale freedom. With distinct camera centers, `[t]×` has rank two. It collapses the direction parallel to `t` to zero and acts on two independent directions perpendicular to it. The invertible rotations and intrinsic matrices preserve rank. In pixels the epipoles satisfy `F e₁ = 0` and `Fᵀ e₂ = 0`. A ray through the first epipole yields zero line coefficients, the exceptional baseline case.

| Matrix | Coordinates it uses | Independent parameters |
| --- | --- | --- |
| `E` | Normalized camera rays | 5, from rotation and translation direction |
| `F` | Undistorted pixels | 7, from nine entries with a rank-two constraint and one free scale |

`E` has three parameters for rotation and two for a direction in space. Its two nonzero singular values are equal because crossing with `t` turns vectors in the perpendicular plane through a right angle and scales their lengths by `‖t‖` in both directions. The intrinsic matrices can stretch directions differently, so `F` need not have equal nonzero singular values.

With real lens data, use [2.4.3's distortion correction](QA-2.4.3-lens-distortion-and-calibration.md#2435-using-the-calibration-straightening) before applying either constraint. With no new projection matrix, `cv2.undistortPoints` returns normalized camera coordinates for `E`. Passing `P=K` gives corrected pixels in the original intrinsic coordinate system for `F`. When views use different intrinsics, correct each view with its own calibration.

## 2.4.5.3 Finding the fundamental matrix from matches

The worker has candidate shelf matches but did not measure the second camera's pose. Turn the line constraint around and solve for `F`. Each pair `p₁ = (u, v, 1)ᵀ`, `p₂ = (u', v', 1)ᵀ` contributes one equation. Expanding `p₂ᵀ F p₁ = 0` gives this row of coefficients for the nine entries of `F`, read row by row:

```text
[u'u, u'v, u', v'u, v'v, v', u, v, 1]
```

For the pair `(390, 275)` → `(320, 275)`, the first coefficient is `124800` and the last is 1. The columns of the resulting system can have very different magnitudes and be strongly correlated. Fitting noisy data with this system can make the estimated lines depend heavily on where the pixel origin is. As in the homography fit in [2.4.4](QA-2.4.4-homography-warping-stitching.md#2442-estimating-h-from-point-pairs), center the points in each image at their own mean, then use one scale per image so their average distance from that mean becomes `√2`. Call the resulting transforms `T₁` and `T₂`. These transforms come from the distribution of the observed points and improve the numerical fit. The earlier normalization used the intrinsic matrices to express physical ray directions.

In this fragment from the reference implementation, `normalize_pixels` returns the transformed points and the transform that made them. In `design_matrix`, `np.outer(b, a)` forms the nine products from a pair with second-view vector `b` and first-view vector `a`. Flattening the result row by row yields the coefficient row above.

```python
x1, T1 = normalize_pixels(p1)
x2, T2 = normalize_pixels(p2)
A = design_matrix(x1, x2)
_, _, Vt = np.linalg.svd(A, full_matrices=len(A) == 8)
F_linear = Vt[-1].reshape(3, 3)
```

Eight independent rows leave one direction in the nine unknowns for the exact equations. With more noisy rows there usually is no exact solution, so the **singular value decomposition** (SVD) finds the unit vector that minimizes `‖A f‖`. NumPy puts the desired direction in the last row of `Vt` when using the SVD above. With exactly eight rows, the reduced SVD of an 8 × 9 matrix has an eight-row `Vt` and omits the ninth direction that solves the equations. The full SVD retains it. Seven-point methods use seven matches by including the rank-two constraint in the solve itself. Here the linear solve comes first.

The fitted `F_linear` can have rank three because the match locations are noisy. Take its SVD and set the smallest singular value to zero, removing the weakest of its three directions. Then substitute `T₂ p₂` and `T₁ p₁` into the normalized line equation to return to pixels. The transpose puts `T₂ᵀ` on the left and `T₁` stays on the right.

```python
U, values, Vt = np.linalg.svd(F_linear)
values[-1] = 0
F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
F /= np.linalg.norm(F)
```

The final division chooses a magnitude for the matrix. The sign stays arbitrary and the lines stay in place.

## 2.4.5.4 When bad matches survive the descriptor check

Both photos contain repeating label patterns, so some descriptor matches will be wrong. To see what that costs, simulate 160 visible features at depths between 1.2 and 4 m. Keep the same lens and introduce a small tilt in the second camera, with its center about 20 cm to the right. The simulator knows the true projections and adds Gaussian noise with a standard deviation of 0.35 pixel to each observed coordinate. Use 80 uncorrupted pairs to compare fitting with and without normalization. For the outlier experiment, take 120 pairs and swap 24 of their second-view pixels. In both experiments the final 40 exact pairs are held out to evaluate the estimated geometry.

Doubling `p₂ᵀ F p₁` by doubling `F` leaves the line in place, so the raw residual has no stable interpretation in pixels. If image 1 is held fixed, divide the absolute residual by `√(a² + b²)` to get the perpendicular distance from the second pixel to its line. When both measurements are noisy, the **Sampson distance** accounts for small corrections to both pixels. If `l₁ = Fᵀp₂` and `l₂ = Fp₁`, the first-order change in the residual as we move the four pixel coordinates has coefficients `(l₁a, l₁b, l₂a, l₂b)`. Moving parallel to this vector is the shortest way to cancel the residual under that approximation. The script measures the length of this move, the square root of the Sampson distance, in pixels:

```text
abs(p2^T F p1) / sqrt(l1a^2 + l1b^2 + l2a^2 + l2b^2)
```

The numerator and denominator acquire the same factor when we rescale `F`. A zero denominator gives no usable first-order correction, so the script assigns infinite error.

Using all 120 pairs gives wrong matches the same influence as right ones. [2.3.5's RANSAC](QA-2.3.5-ransac.md) tries small samples and scores candidate models by how many matches they explain. With unknown intrinsics we could fit `F` that way. Here `K` is available, so use OpenCV's robust `findEssentialMat`. Its calibrated solver can propose an essential matrix from five pairs, using the additional constraints on `E`. The call takes corrected pixels and the shared `K`, so the RANSAC threshold is in pixels. If the cameras use different intrinsics, one option is to undistort each view to normalized camera coordinates and pass the identity camera matrix, with a threshold in the normalized units. The script uses Sampson error for independent evaluation.

Measured median errors on the 40 held-out pairs:

| Fit | Error |
| --- | ---: |
| Eight-point, 80 uncorrupted noisy pairs, raw pixels | 2.316 px |
| Eight-point, same 80 pairs, normalized before fitting | 0.051 px |
| Eight-point, all 120 noisy pairs including the 24 swapped matches | 3.368 px |
| Robust calibrated fit, same 120 pairs, threshold 1.00 px | 0.172 px |

The first two rows isolate the effect of numerical normalization. The last two change both the fitting method and the use of calibration. With the 1.00-pixel threshold, OpenCV kept 89 of the 96 true matches and zero of the 24 swapped ones. The seven rejected true matches are a reminder that an **inlier** is a pair that satisfies the fitted model's threshold. Even a true match can miss that threshold when the pixels and the model are estimates.

## 2.4.5.5 What the matches tell us about motion

The fitted `E` takes us beyond search lines. Factoring it into a rotation and a cross-product matrix gives two candidate rotations. The translation can have either sign, since negating `t` only changes the sign of `E`. To choose from the four combinations, estimate a 3D point from each matched pair of rays. This is **triangulation**. In the physically plausible pose, visible points have positive depth in both camera frames. Testing which side of each camera a reconstructed point lies on is called the **cheirality check**.

```python
E, mask = cv2.findEssentialMat(
    matches1, matches2, K, method=cv2.RANSAC, prob=0.999, threshold=0.55
)
count, R_fit, t_fit, pose_mask = cv2.recoverPose(
    E, matches1, matches2, K, mask=mask.copy()
)
```

The mask from `findEssentialMat` says which pairs to give to the pose check. `recoverPose` updates its input/output mask to report the surviving pairs, so copy it to preserve the original inlier count. The returned translation `t_fit` has unit length and follows the same frame convention as `t`. The experiment compares `-R_fit.T @ t_fit` with the true direction of camera 2's center from camera 1. Rotation error measures the angle of the rotation from the true orientation to the fitted one.

| RANSAC threshold | True matches kept | Pass pose checks | Rotation error | Baseline direction error |
| --- | ---: | ---: | ---: | ---: |
| 1.00 px | 89/96 | 28 | 3.99° | 6.31° |
| 0.55 px | 75/96 | 75 | 1.69° | 0.56° |

At 0.55 pixel the held-out median error was 0.155 pixel and no swapped match survived. The two fits scored similarly on the line error, yet the recovered poses differed substantially. OpenCV's pose check also filters very distant triangulated points, whose estimated depth is unreliable. These are two runs on fixed synthetic data. In a noisier capture, tightening the threshold might leave too few useful pairs. For the shelf system, a low line error is one check. Coverage across the images, variation in depth, and the number of matches that survive the pose check help decide whether to trust the motion estimate.

There is still no answer in meters. Doubling `X₁` and `t` doubles every component of `X₂`, and perspective division gives the same pixels in both views. The script checks this explicitly. A measured separation between the cameras, or a known physical size such as the label width from [2.4.1](QA-2.4.1-pinhole-camera-model.md), supplies the missing unit.

If the worker turns on the spot, `t = 0` and the cross product vanishes. Both rays have the same origin, so this capture gives no depth signal. The rotation homography from [2.4.4](QA-2.4.4-homography-warping-stitching.md) still explains the image motion. A very small sideways move gives a depth signal that can be buried by pixel noise.

Selecting every match from the flat shelf face creates a different problem. If its homography maps `p₁` to `H p₁`, then the line through `H p₁` and *any proposed* second epipole `e₂` fits the pair. Algebraically, `F = [e₂]× H` satisfies all those plane correspondences. The exact design matrix in the script drops from rank eight with varying depths to rank six when every point lies at 2 m. Noise can raise the numerical rank, so even when the linear solver returns a matrix, the plane alone cannot pin down the epipole. The protruding parcel corners that broke the original mosaic provide constraints the shelf alone could not supply.

## 2.4.5.6 Complete reference implementation

Save this block as `epipolar_geometry.py` and run `python epipolar_geometry.py`. It was run with Python 3.13.11, NumPy 2.3.5, and OpenCV 4.10.0 and printed `all checks passed`. The simulated cameras use the pinhole model with zero lens distortion. The script generates matched coordinates directly, so the experiment measures the geometry and fitting steps under the stated noise and mismatches.

```python
import cv2
import numpy as np


def homogeneous(pixels):
    return np.column_stack((pixels, np.ones(len(pixels))))


def project(X, K):
    pixels = X @ K.T
    return pixels[:, :2] / pixels[:, 2:3]


def skew(t):
    tx, ty, tz = t
    return np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])


def normalize_pixels(pixels):
    center = pixels.mean(axis=0)
    radius = np.linalg.norm(pixels - center, axis=1).mean()
    if radius == 0:
        raise ValueError("image points must have nonzero spread")
    s = np.sqrt(2) / radius
    T = np.array([[s, 0, -s * center[0]], [0, s, -s * center[1]], [0, 0, 1]])
    return homogeneous(pixels) @ T.T, T


def design_matrix(x1, x2):
    return np.array([np.outer(b, a).ravel() for a, b in zip(x1, x2)])


def eight_point(p1, p2, normalize=True):
    if len(p1) != len(p2) or len(p1) < 8:
        raise ValueError("provide at least eight matched pairs")
    if normalize:
        x1, T1 = normalize_pixels(p1)
        x2, T2 = normalize_pixels(p2)
    else:
        x1, T1 = homogeneous(p1), np.eye(3)
        x2, T2 = homogeneous(p2), np.eye(3)
    A = design_matrix(x1, x2)
    _, values, Vt = np.linalg.svd(A, full_matrices=len(A) == 8)
    tolerance = values[0] * max(A.shape) * np.finfo(values.dtype).eps
    if np.count_nonzero(values > tolerance) < 8:
        raise ValueError("matches do not give eight independent constraints")
    F_linear = Vt[-1].reshape(3, 3)

    U, values, Vt = np.linalg.svd(F_linear)
    values[-1] = 0
    F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
    return F / np.linalg.norm(F)


def sampson_pixels(F, p1, p2):
    x1, x2 = homogeneous(p1), homogeneous(p2)
    line2, line1 = x1 @ F.T, x2 @ F
    residual = (x2 * line2).sum(axis=1)
    gradient_length = np.sqrt(
        (line1[:, :2] ** 2).sum(axis=1) + (line2[:, :2] ** 2).sum(axis=1)
    )
    return np.divide(
        np.abs(residual), gradient_length,
        out=np.full(len(p1), np.inf), where=gradient_length > 0,
    )


def angle_degrees(a, b):
    cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def main():
    K = np.array([[700., 0, 320], [0, 700, 240], [0, 0, 1]])
    K_inv = np.linalg.inv(K)
    B = 0.20
    t_parallel = np.array([-B, 0, 0])
    depths = np.array([1., 2., 4.])
    ray = depths[:, None] * np.array([0.10, 0.05, 1])
    p1 = project(ray, K)
    p2 = project(ray + t_parallel, K)
    F_parallel = K_inv.T @ skew(t_parallel) @ K_inv
    line = F_parallel @ homogeneous(p1[:1])[0]
    np.testing.assert_allclose(p1, [[390, 275]] * 3)
    np.testing.assert_allclose(p2, [[250, 275], [320, 275], [355, 275]])
    np.testing.assert_allclose(line / line[1], [0, 1, -275])
    assert abs(line @ [320, 281, 1]) / abs(line[1]) > 5.99
    print("possible second-view pixels:", p2.tolist())

    # A second capture with a small tilt and features at several depths.
    rng = np.random.default_rng(5)
    cv2.setRNGSeed(5)
    X = rng.uniform([-0.45, -0.30, 1.2], [0.45, 0.30, 4.0], (160, 3))
    R, _ = cv2.Rodrigues(np.array([0.015, 0.045, -0.01]))
    center2 = np.array([B, 0.025, 0.015])
    t = -R @ center2
    clean1 = project(X, K)
    clean2 = project(X @ R.T + t, K)
    E_true = skew(t) @ R
    F_true = K_inv.T @ E_true @ K_inv
    exact_F = eight_point(clean1[:8], clean2[:8])
    assert sampson_pixels(F_true, clean1, clean2).max() < 1e-9
    assert sampson_pixels(exact_F, clean1, clean2).max() < 1e-8
    np.testing.assert_allclose(project((2 * X) @ R.T + 2 * t, K), clean2)

    noisy1 = clean1 + rng.normal(0, 0.35, clean1.shape)
    noisy2 = clean2 + rng.normal(0, 0.35, clean2.shape)
    F_normal = eight_point(noisy1[:80], noisy2[:80])
    F_raw = eight_point(noisy1[:80], noisy2[:80], normalize=False)

    # Keep the final 40 pairs for evaluation. Corrupt 24 of the first 120.
    matches1 = noisy1[:120]
    matches2 = noisy2[:120].copy()
    wrong = rng.choice(120, size=24, replace=False)
    matches2[wrong] = matches2[np.roll(wrong, 1)]
    F_all = eight_point(matches1, matches2)

    clean_match = np.ones(120, dtype=bool)
    clean_match[wrong] = False
    holdout = slice(120, None)

    def held_out_error(F):
        return np.median(sampson_pixels(F, clean1[holdout], clean2[holdout]))

    print(f"uncorrupted training pairs, raw / normalized: "
          f"{held_out_error(F_raw):.3f} / {held_out_error(F_normal):.3f} px")
    print(f"mixed training pairs, all-pair F: {held_out_error(F_all):.3f} px")
    assert held_out_error(F_normal) < held_out_error(F_raw)
    assert held_out_error(F_all) > 3

    for threshold in (1.0, 0.55):
        E, mask = cv2.findEssentialMat(
            matches1, matches2, K, method=cv2.RANSAC, prob=0.999, threshold=threshold
        )
        if E is None or mask is None or E.shape != (3, 3):
            raise RuntimeError("expected one essential matrix for this capture")

        accepted = mask.ravel() != 0
        good_count, R_fit, t_fit, _ = cv2.recoverPose(
            E, matches1, matches2, K, mask=mask.copy()
        )
        true_kept = (accepted & clean_match).sum()
        false_kept = (accepted & ~clean_match).sum()
        error = held_out_error(K_inv.T @ E @ K_inv)
        relative_R = R_fit @ R.T
        rotation_cos = (np.trace(relative_R) - 1) / 2
        rotation_error = np.degrees(np.arccos(np.clip(rotation_cos, -1, 1)))
        direction_error = angle_degrees((-R_fit.T @ t_fit).ravel(), center2)
        print(f"threshold {threshold:.2f} px: held-out {error:.3f} px, "
              f"{true_kept}/96 true, {false_kept}/24 false, "
              f"{good_count} pass pose checks")
        print(f"  rotation error {rotation_error:.2f} deg, "
              f"baseline direction error {direction_error:.2f} deg")

        assert error < 1 and true_kept >= 70 and false_kept <= 2
        if threshold == 0.55:
            assert good_count >= 65 and rotation_error < 2 and direction_error < 2

    # Keep both cameras fixed and put every feature on one flat board.
    flat = X.copy()
    flat[:, 2] = 2
    flat1, _ = normalize_pixels(project(flat, K))
    flat2, _ = normalize_pixels(project(flat @ R.T + t, K))
    mixed1, _ = normalize_pixels(clean1)
    mixed2, _ = normalize_pixels(clean2)
    flat_rank = np.linalg.matrix_rank(design_matrix(flat1, flat2))
    mixed_rank = np.linalg.matrix_rank(design_matrix(mixed1, mixed2))
    print(f"exact design-matrix rank: flat {flat_rank}, mixed depth {mixed_rank}")
    assert (flat_rank, mixed_rank) == (6, 8)
    print("all checks passed")


if __name__ == "__main__":
    main()
```

## 2.4.5.7 Try it yourself

1. Keep the parallel cameras and move the second camera 0.10 m to the **left** of the first. Where does the point at depth 2 m land in view 2? Does the epipolar line change?
2. Eight exact matches give an 8 × 9 system in the eight-point algorithm. Why can a reduced SVD fail even if the matches span several depths? Why can a full SVD still fail when every match comes from the shelf face?
3. A reconstruction using unit camera separation places one corner at depth 9.8. A tape measure puts the cameras 20 cm apart. What is the corner's depth in meters? Could a more accurate feature matcher replace the tape measure?

**Solutions**

1. Camera 2's translation vector is `(0.10, 0, 0)` because the first camera's center lies to its right. The pixel is `(390 + 700 × 0.10 / 2, 275) = (425, 275)`. The epipolar line remains row 275. The translation changes the scale and sign of the line coefficients, while the plausible positions at positive depths move to the other side of `u = 390`.
2. With eight independent rows the exact solution is the ninth right singular vector, which the reduced SVD omits. With exact planar matches even the full SVD cannot identify one fundamental matrix. The rank-six system has three independent directions that solve the equations, consistent with being able to pick the second epipole before forming `[e₂]× H`.
3. Each reconstruction unit is 0.20 m, so the depth is `9.8 × 0.20 = 1.96 m`. Scaling the scene and the camera separation together gives identical pixels, even with perfect matches.

A second viewpoint turns an unknown depth into a line you can search. [Section 2.4.6](QA-2.4.6-stereo-vision-and-disparity-maps.md) uses a measured camera separation and the position of a match along that line to turn the search into a distance measurement.

## Sources

- Richard Hartley and Andrew Zisserman, [*Multiple View Geometry in Computer Vision*, 2nd ed., Chapter 9, “Epipolar Geometry and the Fundamental Matrix”](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/HZepipolar.pdf), 2004. Covers epipolar lines and epipoles, the relation between the two matrices, the constraints on `E`, and pose disambiguation.
- Richard I. Hartley, [“In Defense of the Eight-Point Algorithm”](https://www.cse.unr.edu/~bebis/CS485/Handouts/hartley.pdf), 1997. Sections 5–6 support centering and scaling each view separately and enforcing rank two before returning to pixel coordinates.
- OpenCV, [*Camera Calibration and 3D Reconstruction*](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html), version 4.10.0. Documents `undistortPoints`, the five-point solver used by `findEssentialMat`, the pose and mask behavior of `recoverPose`, and the Sampson distance formula.

Verified on: 2026-12-15
