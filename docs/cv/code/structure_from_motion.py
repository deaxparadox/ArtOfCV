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
