"""Measure shelf depth from a synthetic rectified stereo pair."""

import cv2
import numpy as np


def block_match(reference, target, max_disparity, radius=2, gap=1.0):
    """Search to the left in target; return integer shifts or -1."""
    height, width = reference.shape
    size = 2 * radius + 1
    if reference.shape != target.shape or not 0 <= max_disparity < width:
        raise ValueError("use same-size images and a search range smaller than their width")
    if radius < 0 or size > min(height, width):
        raise ValueError("the matching window must fit inside both images")

    best = np.full((height, width), np.inf, dtype=np.float32)
    runner_up = best.copy()
    disparity = np.full((height, width), -1, dtype=np.int16)
    reference = reference.astype(np.float32)
    target = target.astype(np.float32)
    for d in range(max_disparity + 1):
        difference = np.zeros_like(reference)
        difference[:, d:] = np.abs(reference[:, d:] - target[:, :width - d])
        cost = cv2.boxFilter(difference, -1, (size, size))
        # Both windows must lie entirely inside their images.
        cost[:, :d + radius] = np.inf
        if radius:
            cost[:radius, :] = np.inf
            cost[-radius:, :] = np.inf
            cost[:, -radius:] = np.inf

        improves = cost < best
        runner_up = np.where(improves, best, np.minimum(runner_up, cost))
        best = np.minimum(best, cost)
        disparity[improves] = d

    # Require a valid winner, a valid alternative, and a clear margin.
    comparable = np.isfinite(best) & np.isfinite(runner_up)
    distinct = np.zeros_like(comparable)
    distinct[comparable] = runner_up[comparable] - best[comparable] > gap
    disparity[~distinct] = -1
    return disparity


def consistent_disparity(left, right, max_disparity):
    left_d = block_match(left, right, max_disparity)
    # Swap and mirror so the reverse search also goes left.
    right_d = block_match(right[:, ::-1], left[:, ::-1], max_disparity)[:, ::-1]
    rows, cols = np.indices(left.shape)
    right_cols = cols - left_d
    in_range = (left_d >= 0) & (right_cols >= 0) & (right_cols < left.shape[1])
    back = right_d[rows, np.clip(right_cols, 0, left.shape[1] - 1)]
    confirmed = in_range & (back >= 0) & (np.abs(back - left_d) <= 1)
    return np.where(confirmed, left_d, -1)


def depth_from_disparity(disparity, focal, baseline):
    depth = np.full(disparity.shape, np.nan, dtype=float)
    np.divide(focal * baseline, disparity, out=depth, where=disparity > 0)
    return depth


def shelf_pair():
    rng = np.random.default_rng(26)
    height, width = 96, 192
    background = rng.integers(0, 256, (height, width), dtype=np.uint8)
    background[64:90, 30:80] = 120
    carton = rng.integers(0, 256, (40, 48), dtype=np.uint8)
    ys = slice(16, 56)
    left = background.copy()
    left[ys, 88:136] = carton

    right = np.zeros_like(left)
    right[:, :-7] = background[:, 7:]
    right[ys, 74:122] = carton
    return left, right


def rectification_demo(focal):
    K = np.array([[focal, 0, 96], [0, focal, 48], [0, 0, 1]])
    distortion = np.zeros(5)
    R, _ = cv2.Rodrigues(np.array([0.04, -0.025, 0.02]))
    center2 = np.array([0.20, 0, 0])
    t = -R @ center2
    points = np.array([[-0.25, -0.10, 2.0], [0.1, 0.15, 3.0], [0.4, -0.2, 4.0]])
    zero = np.zeros(3)
    rotation_vector, _ = cv2.Rodrigues(R)
    p1, _ = cv2.projectPoints(points, zero, zero, K, distortion)
    p2, _ = cv2.projectPoints(points, rotation_vector, t, K, distortion)

    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K, distortion, K, distortion, (192, 96), R, t,
        flags=cv2.CALIB_ZERO_DISPARITY,
    )
    left = cv2.undistortPoints(p1, K, distortion, R=R1, P=P1).reshape(-1, 2)
    right = cv2.undistortPoints(p2, K, distortion, R=R2, P=P2).reshape(-1, 2)
    raw_error = np.max(np.abs(p1[:, 0, 1] - p2[:, 0, 1]))
    rectified_error = np.max(np.abs(left[:, 1] - right[:, 1]))
    disparity = left[:, 0] - right[:, 0]
    reconstructed_z = depth_from_disparity(disparity, P1[0, 0], np.linalg.norm(t))
    np.testing.assert_allclose(reconstructed_z, (points @ R1.T)[:, 2], atol=1e-10)
    assert raw_error > 1 and rectified_error < 1e-10
    print(f"largest row mismatch: {raw_error:.3f} px before, {rectified_error:.1e} after")


def main():
    focal, baseline = 140.0, 0.20
    rectification_demo(focal)
    left, right = shelf_pair()
    shifts = consistent_disparity(left, right, 24)
    depths = depth_from_disparity(shifts, focal, baseline)

    # Fixed interior regions, away from the carton boundary and image border.
    background = np.s_[24:48, 36:68]
    carton = np.s_[24:48, 100:124]
    blank = np.s_[69:83, 39:72]
    # Left pixels [81, 88) map to right columns [74, 81), behind the carton.
    hidden = np.s_[23:49, 81:88]
    for label, region, expected in (("shelf", background, 7), ("carton", carton, 14)):
        fraction = np.mean(shifts[region] == expected)
        depth = np.nanmedian(depths[region])
        print(f"{label}: {fraction:.1%} correct shifts, median depth {depth:.2f} m")
        assert fraction > 0.98
        np.testing.assert_allclose(depth, focal * baseline / expected)
    for label, region in (("blank shelf", blank), ("hidden strip", hidden)):
        invalid = np.mean(shifts[region] < 0)
        print(f"{label}: {invalid:.1%} marked invalid")
        assert invalid > 0.90

    edge_cases = depth_from_disparity(np.array([-1, 0, 1, 14]), focal, baseline)
    assert np.isnan(edge_cases[:2]).all()
    np.testing.assert_allclose(edge_cases[2:], [28, 2])
    print("all checks passed")


if __name__ == "__main__":
    main()
