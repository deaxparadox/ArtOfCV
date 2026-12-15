# 2.4.7 Structure from Motion: Feature Tracking, Pose, and Triangulation

Part of [2.4 Geometric Vision](README.md#24-geometric-vision) in [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md).

The two-camera rig in [2.4.6](QA-2.4.6-stereo-vision-and-disparity-maps.md) can measure how far a carton sticks out. A worker now wants a rough model of the whole shelf, including the ends that the rig cannot see from its station. They walk along it with a calibrated phone, keeping some parcels in view as new ones appear. The phone records the pixels but has no measured camera positions. To put those parcels in one model, the program must work out both where the phone was and where the corners are. Estimating a scene and the camera poses from multiple images is **structure from motion**, or **SfM**.

## 2.4.7.1 Keep the identity of a corner across views

A corner of the middle label may appear in frames 0, 1, and 2, at different pixels each time. Give that corner one ID. Its **feature track** is the list of observations under that ID. Each observation records the frame and the pixel location. A track may skip a frame, end when a carton leaves view, or start halfway along the shelf. Later, when we estimate a 3D point for a track, its ID tells us which pixels to project it back to.

```text
                    frame 0    frame 1    frame 2
middle label corner     o----------o----------o
far carton corner                  o----------o
```

For consecutive frames, a useful starting assumption is that a small patch has moved a short distance and kept roughly the same brightness. **Optical flow** estimates that image motion. Lucas–Kanade uses image gradients, which describe how brightness changes across the patch, to predict how a small shift would change the patch's intensities. It chooses the shift that best accounts for the measured differences over the window and can repeat the estimate after moving the window. Along a straight printed bar, moving along the bar barely changes the intensities. A corner gives evidence in two directions. An [image pyramid](QA-2.2.7-image-pyramids.md) lets a larger displacement become a smaller one on a reduced image, then refines the estimate on finer images.

The companion code passes grayscale frames and the current pixel positions to OpenCV's pyramidal Lucas–Kanade tracker. A status of 1 means the routine returned an estimate for that feature. To reject some bad estimates, track the surviving points from the second image back to the first. If the returned location differs from the start by more than half a pixel, discard the update. For example, a start at `(44, 40)` that moves by `(7, -3)` should be found at `(51, 37)`. A return to `(44.8, 40)` fails despite a successful status in both directions.

```python
moved, forward_ok, _ = cv2.calcOpticalFlowPyrLK(first, second, start, None)
forward_ids = np.flatnonzero(forward_ok.ravel())
returned, backward_ok, _ = cv2.calcOpticalFlowPyrLK(
    second, first, moved[forward_ids], None
)
drift = np.linalg.norm((returned - start[forward_ids]).reshape(-1, 2), axis=1)
keep = backward_ok.ravel().astype(bool) & (drift <= tolerance)
ids = forward_ids[keep]
```

Here `start` holds the input coordinates. `forward_ids` maps the shorter list of successfully moved features back to the rows in that input. Keeping those indices is how we avoid giving a surviving corner the ID of a discarded one. The script translates six textured patches and removes one in the second image. Five pass the round trip, with a measured maximum shift error of 0.001 pixel. The clean translation makes this a test of the tracking and bookkeeping steps. Changes in viewpoint, glare, and repeated labels give real tracks more ways to drift, and even a track that passes the round trip can be wrong. For more widely separated photos, descriptor matching from [2.3.4](QA-2.3.4-feature-matching.md) can link observations that a local flow tracker cannot reach.

## 2.4.7.2 Choose a first pair and give the model a frame

The middle label and some protruding corners are visible in the first two frames. Choose those views to **initialize** the model, meaning establish its first cameras and points. Look for shared features across the image and a sideways move that produced measurable parallax. A near-identical pair makes the patches easy to match but the depth hard to estimate. A radically different pair can lose too much overlap. A pair whose matches all sit on the shelf face also inherits the planar ambiguity in [2.4.5](QA-2.4.5-epipolar-geometry.md#2455-what-the-matches-tell-us-about-motion).

Let frame 0 define the world coordinate system. Its rotation is identity and its translation is zero. With calibrated intrinsics `K`, estimate an essential matrix robustly from the shared tracks, then use the positive-depth check from [2.4.5](QA-2.4.5-epipolar-geometry.md) to pick the relative pose of frame 1. The fragment shows how the two masks affect the initial set of track IDs. It assumes a successful essential-matrix estimate.

```python
E, mask = cv2.findEssentialMat(
    pixels_0, pixels_1, K, method=cv2.RANSAC, prob=0.999, threshold=0.55
)
_, R1, t1, pose_mask = cv2.recoverPose(E, pixels_0, pixels_1, K, mask=mask)
seed_ids = shared_ids[pose_mask.ravel() != 0]
```

The inputs are corrected pixels with the same `K` in all frames. The essential-matrix fit chooses matches consistent with a single camera motion. The second mask keeps the subset that passes the pose checks. At this stage the recovered `t1` has unit length. The baseline between frames 0 and 1 is therefore one **model unit**, and every later position and point will use that same unit. As in 2.4.5, scaling all scene coordinates and camera translations by one positive number leaves every projected pixel unchanged. Even another hundred frames do not reveal the absolute scale from these images alone. Measuring the first baseline at 0.40 m would make a model point at depth 5 units lie 2.0 m forward in frame 0.

## 2.4.7.3 Build the first 3D points by triangulation

We can now draw two rays for a tracked label corner. Each ray starts at its own camera center and passes through the pixel for that corner. In ideal data they intersect at the 3D point. The parallel-camera calculation in [2.4.6](QA-2.4.6-stereo-vision-and-disparity-maps.md#2461-what-one-horizontal-shift-measures) is the simplest example of this intersection. With tilted cameras, we can use the projection matrices from [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md) instead of rearranging the disparity formula.

Write the rows of a camera's projection matrix as `aᵀ`, `bᵀ`, and `cᵀ`. The unknown point `X_h` has four homogeneous coordinates. The pixel equation `u = (aᵀ X_h) / (cᵀ X_h)` becomes `(u cᵀ - aᵀ) X_h = 0`. The vertical equation gives `(v cᵀ - bᵀ) X_h = 0`. Each camera contributes these two constraints, so two views supply four equations for the same point. With noisy pixels the rays generally miss each other. Linear triangulation looks for a unit homogeneous vector with the smallest residual in this system. This is a linear fit in the homogeneous equations, with pixel error evaluated separately.

```python
Pa = K @ np.column_stack((Ra, ta))
Pb = K @ np.column_stack((Rb, tb))
Xh = cv2.triangulatePoints(Pa, Pb, pixels_a.T, pixels_b.T).T
finite_rows = np.flatnonzero(np.abs(Xh[:, 3]) > 1e-12)
points = Xh[finite_rows, :3] / Xh[finite_rows, 3:4]
```

OpenCV takes pixel columns and returns homogeneous point columns. The transposes let the rest of the code work with one observation or point per row. A point returned as `(0.2, 0.1, 2.0, 0.5)` becomes `(0.4, 0.2, 4.0)` after dividing by its last coordinate. A zero last coordinate represents a point at infinity and cannot be divided out.

A finite answer still needs checking. Require positive depth in both camera frames, and project the point back into both views. The distance in pixels from each projection to its observed feature is the **reprojection error**. Finally, check the angle between the two sight lines. When the angle is tiny, moving the reconstructed point a long way along a ray barely changes either pixel. The example rejects angles below one degree and reprojection errors of 1.5 pixels or more in either image. These thresholds belong to this experiment. The geometric reason to prefer a useful angle holds across cameras. The script also tests the extreme case of a phone that only turns. Identical camera centers give no usable triangulated points even with exact matches.

A validated point becomes a **landmark**, a 3D coordinate tied to the track that produced it. This is still a sparse model, a set of reconstructed feature points. Filling the surfaces between landmarks requires additional matching, for example dense stereo on pairs whose poses have been estimated.

## 2.4.7.4 Bring the third camera into the same model

Frame 2 sees both the middle label and the far carton. Start with the tracked corners that already have landmarks. Their known 3D coordinates and their observed frame-2 pixels give a **perspective-n-point** problem, or **PnP**, as in [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md#2425-closing-the-loop-the-pose-of-the-label). The difference is where the 3D coordinates came from. The earlier label dimensions were known in meters. These landmarks were reconstructed in model units, so the new camera pose gets fitted in those same units.

The code uses `solvePnPRansac` to fit a pose from 3D-to-2D pairs while rejecting inconsistent observations. Suppose the first three rows of the input correspond to tracks 21, 38, and 77. If the returned inlier row indices are 0 and 2, the surviving track IDs are 21 and 77. Applying those row numbers directly to the original list of feature tracks would confuse the landmarks.

```python
third, inlier_rows = register_view(K, landmarks, pixels_2[mapped_ids])
pnp_ids = mapped_ids[inlier_rows]
new_points, new_keep = triangulate(
    K, second, third, pixels_1[new_ids], pixels_2[new_ids]
)
new_ids = new_ids[new_keep]
```

Once frame 2 is registered, newer far-carton tracks shared by frames 1 and 2 have two camera poses in the same world frame. Triangulate them against those poses and add the survivors to the map. Estimating a new essential matrix for frames 1 and 2 and using its unit translation directly would create a second arbitrary baseline. PnP instead ties frame 2 to the scale already established by the first landmarks. A later image can use both the original and the new landmarks to register, provided enough mapped features are visible.

## 2.4.7.5 Check what a good pixel fit can hide

The script runs the tracking example separately, then simulates an aisle pass with three calibrated poses and 180 feature tracks. The first 140 tracks have observations in all three cameras. The final 40 start after frame 0, as if first detected after the edge of a neighboring parcel came into view. It adds Gaussian noise with a standard deviation of 0.20 pixels per coordinate and swaps 18 frame-1 observations and 14 frame-2 observations. This feeds tracking errors into the geometry under controlled conditions. The first baseline is about 0.40 m. Its true length is used only to convert model units to meters for comparison with the simulator.

| Check | Measured result |
| --- | --- |
| Initial reconstruction | 118 of 140 landmarks, zero swapped observations retained |
| Third-frame registration | 103 of 118 landmarks accepted, zero swapped observations retained |
| Third-frame inliers, median reprojection error | 0.404 px |
| New landmarks from frames 1 and 2 | 40 of 40, median 3D error 0.888 m |
| Same 40 pixel pairs triangulated using the known poses | Median 3D error 0.007 m |
| Third camera center after applying the baseline scale | 0.032 m from its true position |

The third camera can project the inherited landmarks with subpixel residuals while the structure is substantially wrong. The initial landmarks themselves were already off by a median of 0.887 m. To isolate the role of pose estimates, the script triangulates the same new observations again with the simulator's cameras. The large reduction in error shows how strongly the new points depend on the camera estimates in this run. A center-position error alone leaves out orientation, which also sets the directions of the rays. The point errors here describe one seeded synthetic run. They are a check on what the diagnostic can reveal, not a prediction for a real aisle.

This is why an incremental reconstruction revisits its earlier choices. **Bundle adjustment** projects each landmark into every camera that observed it and jointly adjusts camera poses and landmark locations to reduce those pixel residuals. Updating a landmark affects all its observations. Updating a camera affects all the landmarks seen in that frame. A robust loss can reduce the influence of observations with large residuals that slipped through earlier checks. To prevent equally good solutions from moving the coordinate system or changing its scale during refinement, fix the reference pose and one scale constraint, such as the first baseline length. More observations from varied positions can constrain the fit. Extra nearly identical frames add little depth evidence. The COLMAP incremental pipeline described by Schönberger and Frahm uses two-view initialization followed by registration, triangulation, filtering, and local and global bundle adjustment. The teaching script stops at the initial three-view reconstruction and exposes the errors joint refinement is meant to address.

## 2.4.7.6 Run the reference implementation

Run the complete [structure-from-motion program](code/structure_from_motion.py) from `docs/cv`.

```bash
python code/structure_from_motion.py
```

The full runnable code follows.

```python
"""Grow a sparse reconstruction from three calibrated camera views."""

import cv2
import numpy as np


def track_forward_backward(first, second, pixels, tolerance=0.5):
    """Keep feature positions and indices that survive a round trip."""
    start = np.asarray(pixels, dtype=np.float32).reshape(-1, 1, 2)
    if len(start) == 0:
        return np.empty(0, dtype=int), start.reshape(-1, 2)
    moved, forward_ok, _ = cv2.calcOpticalFlowPyrLK(first, second, start, None)
    forward_ids = np.flatnonzero(forward_ok.ravel())
    if forward_ids.size == 0:
        return forward_ids, moved[:0].reshape(-1, 2)

    returned, backward_ok, _ = cv2.calcOpticalFlowPyrLK(
        second, first, moved[forward_ids], None
    )
    drift = np.linalg.norm((returned - start[forward_ids]).reshape(-1, 2), axis=1)
    keep = backward_ok.ravel().astype(bool) & (drift <= tolerance)
    ids = forward_ids[keep]
    return ids, moved[ids].reshape(-1, 2)


def tracking_demo(rng):
    first = np.zeros((144, 208), dtype=np.uint8)
    centers = np.array([[44, 40], [104, 40], [164, 40], [44, 102], [104, 102], [164, 102]])
    for x, y in centers:
        first[y - 8:y + 9, x - 8:x + 9] = rng.integers(40, 256, (17, 17), dtype=np.uint8)
    shift = np.array([7, -3])
    warp = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=float)
    second = cv2.warpAffine(first, warp, (first.shape[1], first.shape[0]))
    x, y = centers[-1] + shift
    second[y - 12:y + 13, x - 12:x + 13] = 0
    ids, moved = track_forward_backward(first, second, centers)
    error = np.linalg.norm(moved - (centers[ids] + shift), axis=1)
    assert len(ids) == 5 and 5 not in ids and error.max() < 0.1
    print(f"tracking: kept {len(ids)}/6, max shift error {error.max():.3f} px")


def project(K, pose, points):
    R, t = pose
    camera = points @ R.T + t
    homogeneous = camera @ K.T
    image = np.full((len(points), 2), np.nan)
    np.divide(
        homogeneous[:, :2], homogeneous[:, 2:3],
        out=image, where=np.abs(homogeneous[:, 2:3]) > 1e-12,
    )
    return image, camera[:, 2]


def camera_center(pose):
    R, t = pose
    return -R.T @ t


def triangulate(K, pose_a, pose_b, pixels_a, pixels_b):
    """Return finite points and a mask in the order of the supplied pairs."""
    center_a, center_b = camera_center(pose_a), camera_center(pose_b)
    keep = np.zeros(len(pixels_a), dtype=bool)
    if not len(pixels_a) or np.linalg.norm(center_a - center_b) < 1e-12:
        return np.empty((0, 3)), keep
    Ra, ta = pose_a
    Rb, tb = pose_b
    Pa = K @ np.column_stack((Ra, ta))
    Pb = K @ np.column_stack((Rb, tb))
    Xh = cv2.triangulatePoints(Pa, Pb, pixels_a.T, pixels_b.T).T
    finite_rows = np.flatnonzero(np.abs(Xh[:, 3]) > 1e-12)
    points = Xh[finite_rows, :3] / Xh[finite_rows, 3:4]
    projected_a, depth_a = project(K, pose_a, points)
    projected_b, depth_b = project(K, pose_b, points)
    error_a = np.linalg.norm(projected_a - pixels_a[finite_rows], axis=1)
    error_b = np.linalg.norm(projected_b - pixels_b[finite_rows], axis=1)

    ray_a = points - center_a
    ray_b = points - center_b
    cross_length = np.linalg.norm(np.cross(ray_a, ray_b), axis=1)
    cosine_term = np.sum(ray_a * ray_b, axis=1)
    angle = np.degrees(np.arctan2(cross_length, cosine_term))
    # Retain visible points with a useful angle and a small pixel residual.
    valid = (depth_a > 0) & (depth_b > 0) & (angle >= 1.0)
    valid &= (error_a < 1.5) & (error_b < 1.5)
    keep[finite_rows[valid]] = True
    return points[valid], keep


def initialize(K, pixels_0, pixels_1):
    E, mask = cv2.findEssentialMat(
        pixels_0, pixels_1, K, method=cv2.RANSAC, prob=0.999, threshold=0.55
    )
    if E is None or mask is None or E.shape != (3, 3):
        raise RuntimeError("the initial pair did not give a single essential matrix")
    _, rotation, translation, pose_mask = cv2.recoverPose(
        E, pixels_0, pixels_1, K, mask=mask
    )
    use = pose_mask.ravel() != 0
    if use.sum() < 8:
        raise RuntimeError("too few initial tracks pass the pose check")
    return (rotation, translation.ravel()), use


def register_view(K, landmarks, pixels):
    if len(landmarks) < 6:
        raise ValueError("need at least six mapped observations for this example")
    ok, rvec, tvec, inlier_rows = cv2.solvePnPRansac(
        landmarks, pixels, K, None, iterationsCount=300, reprojectionError=2.0,
        confidence=0.999,
    )
    if not ok or inlier_rows is None:
        raise RuntimeError("camera registration failed")
    R, _ = cv2.Rodrigues(rvec)
    return (R, tvec.ravel()), inlier_rows.ravel()


def make_capture(rng, K):
    # Tracks 0..139 appear in all views. Tracks 140..179 enter after view 0.
    points = rng.uniform([-0.30, -0.43, 2.2], [0.80, 0.43, 4.5], size=(180, 3))
    first = (np.eye(3), np.zeros(3))
    second_R, _ = cv2.Rodrigues(np.array([0.015, 0.045, -0.010]))
    third_R, _ = cv2.Rodrigues(np.array([0.025, 0.085, -0.018]))
    second = (second_R, -second_R @ np.array([0.40, 0.02, 0.0]))
    third = (third_R, -third_R @ np.array([0.79, -0.03, 0.04]))
    clean = [project(K, pose, points)[0] for pose in (first, second, third)]
    observed = [pixels + rng.normal(0, 0.20, pixels.shape) for pixels in clean]
    observed[0][140:] = np.nan
    bad_initial = np.arange(0, 18)
    bad_third = np.arange(45, 59)
    observed[1][bad_initial] = observed[1][np.roll(bad_initial, 1)]
    observed[2][bad_third] = observed[2][np.roll(bad_third, 1)]
    return points, (first, second, third), observed, bad_initial, bad_third


def main():
    cv2.setRNGSeed(27)
    tracking_demo(np.random.default_rng(26))
    K = np.array([[700., 0, 320], [0, 700, 240], [0, 0, 1]])
    truth, true_poses, observed, bad_initial, bad_third = make_capture(
        np.random.default_rng(27), K
    )
    pixels_0, pixels_1, pixels_2 = observed
    first = (np.eye(3), np.zeros(3))

    shared = np.flatnonzero(np.isfinite(pixels_0).all(axis=1))
    second, pose_keep = initialize(K, pixels_0[shared], pixels_1[shared])
    seed_ids = shared[pose_keep]
    landmarks, point_keep = triangulate(K, first, second, pixels_0[seed_ids], pixels_1[seed_ids])
    mapped_ids = seed_ids[point_keep]
    wrong_seed = np.isin(mapped_ids, bad_initial).sum()

    third, inlier_rows = register_view(K, landmarks, pixels_2[mapped_ids])
    pnp_ids = mapped_ids[inlier_rows]
    wrong_pnp = np.isin(pnp_ids, bad_third).sum()

    new_ids = np.flatnonzero(~np.isfinite(pixels_0).all(axis=1))
    new_points, new_keep = triangulate(K, second, third, pixels_1[new_ids], pixels_2[new_ids])
    new_ids = new_ids[new_keep]

    baseline_m = np.linalg.norm(camera_center(true_poses[1]))
    third_error = np.linalg.norm(baseline_m * camera_center(third) - camera_center(true_poses[2]))
    seed_error = np.median(np.linalg.norm(baseline_m * landmarks - truth[mapped_ids], axis=1))
    new_error = np.median(np.linalg.norm(baseline_m * new_points - truth[new_ids], axis=1))
    known_pose_points, known_pose_keep = triangulate(
        K, true_poses[1], true_poses[2], pixels_1[new_ids], pixels_2[new_ids]
    )
    known_pose_error = np.median(
        np.linalg.norm(known_pose_points - truth[new_ids[known_pose_keep]], axis=1)
    )
    projected, _ = project(K, third, landmarks[inlier_rows])
    pixel_error = np.median(np.linalg.norm(projected - pixels_2[pnp_ids], axis=1))
    print(f"seed: {len(mapped_ids)}/140 landmarks, {wrong_seed} swapped observations retained, "
          f"median error {seed_error:.3f} m")
    print(f"third view: {len(pnp_ids)}/{len(mapped_ids)} inliers, "
          f"{wrong_pnp} swapped observations retained, median residual {pixel_error:.3f} px")
    print(f"new landmarks: {len(new_ids)}/40, median error {new_error:.3f} m")
    print(f"same new observations with known poses: median error {known_pose_error:.3f} m")
    print(f"third camera center error: {third_error:.3f} m after applying the measured scale")

    np.testing.assert_allclose(np.linalg.norm(second[1]), 1.0)
    assert len(mapped_ids) >= 110 and wrong_seed <= 2
    assert len(pnp_ids) >= 95 and wrong_pnp <= 2 and pixel_error < 1
    assert len(new_ids) >= 36 and third_error < 0.10
    assert known_pose_keep.all() and known_pose_error < 0.05 and new_error > 0.10
    # Even with perfect matches, pure rotation has no two-center depth signal.
    pure_rotation = (true_poses[1][0], np.zeros(3))
    p0, _ = project(K, first, truth[:12])
    p1, _ = project(K, pure_rotation, truth[:12])
    _, usable = triangulate(K, first, pure_rotation, p0, p1)
    assert not usable.any()
    print("pure rotation: no usable triangulated points")
    print("all checks passed")


if __name__ == "__main__":
    main()
```

The checks ran with Python 3.13.11, NumPy 2.3.5, and OpenCV 4.10.0. They cover feature IDs across a failed track, pose and triangulation filters, shared-scale registration, the diagnostic using known poses, and the zero-baseline case. The synthetic camera uses the pinhole model with no lens distortion.

## 2.4.7.7 Try it yourself

1. A worker records the shelf by standing still and turning, producing many well-tracked corners. Which stage loses the evidence it needs? What can [2.4.4](QA-2.4.4-homography-warping-stitching.md) still do with the views?
2. Frame 2 has 90 correct tracks to frame 1, but only two of them have already been triangulated. What stops the registration step used here? What change to the capture would let it continue?
3. Double every landmark coordinate and every camera translation in model units. Predict the result for reprojection error and for the reconstructed size of a carton.

**Solutions**

1. Triangulation loses the second camera center. The rays differ in how the pixel coordinates describe them, but after transforming them into a common frame they follow the same line. The rotation homography can still align the views into a panorama.
2. Two mapped correspondences give too few 3D-to-2D constraints to register a general pose with the method here. Capture an intermediate view that still sees enough mapped landmarks and also overlaps the new section. Once registered, that intermediate view can help triangulate the new landmarks and support frame 2.
3. Every camera-frame point doubles, so perspective division cancels the factor of two and leaves reprojection error unchanged. The carton is twice as large in model units. An independent length fixes which model scale corresponds to meters.

The camera poses let us locate a point, and the points let us place another camera. A reliable reconstruction grows by making those estimates constrain each other across views with enough parallax to reveal depth.

## Sources

- Johannes L. Schönberger and Jan-Michael Frahm, [“Structure-from-Motion Revisited”](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf), CVPR 2016, Sections 3–4. Supports verified feature tracks, two-view initialization, incremental registration and triangulation, and bundle adjustment in COLMAP.
- Richard Hartley and Andrew Zisserman, [*Multiple View Geometry in Computer Vision*, 2nd ed., Chapter 9](https://www.robots.ox.ac.uk/~vgg/hzbook/hzbook2/HZepipolar.pdf), 2004. Supports calibrated two-view pose recovery, its four candidates, and the ambiguity in overall scale.
- OpenCV, [*Object Tracking*](https://docs.opencv.org/4.10.0/dc/d6b/group__video__track.html), version 4.10.0. Documents pyramidal Lucas–Kanade, initial and updated feature coordinates, and tracking status.
- OpenCV, [*Camera Calibration and 3D Reconstruction*](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html), version 4.10.0. Documents essential-matrix and pose estimation, the PnP inlier indices, and coordinate conventions of triangulation.

Verified on: 2026-12-15
