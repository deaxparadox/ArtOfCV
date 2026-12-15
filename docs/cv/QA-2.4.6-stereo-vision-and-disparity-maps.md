# 2.4.6 Stereo Vision and Disparity Maps

Part of [2.4 Geometric Vision](README.md#24-geometric-vision) in [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md). It starts from the line constraint in [2.4.5](QA-2.4.5-epipolar-geometry.md).

The dock supervisor wants the scanner to flag cartons that protrude from the shelf. The previous lesson showed where to look for a match in a second photo. The new scanner has two cameras fixed 20 cm apart, so each pair of photos starts from a known separation. Can it turn the shift of each matched corner into a distance? And what should it report when it sees a smooth patch of cardboard or a strip of shelf hidden behind a carton?

## 2.4.6.1 What one horizontal shift measures

Start with the parallel, undistorted cameras of [2.4.5](QA-2.4.5-epipolar-geometry.md#2451-a-known-pixel-narrows-the-search-to-a-line). The right camera is `B` meters to the right of the left one. Both use the same intrinsics, and a scene point has left-camera coordinates `(X, Y, Z)`. The pinhole equations give its horizontal pixels:

```text
u_left  = f X / Z + c_x
u_right = f (X - B) / Z + c_x
d       = u_left - u_right = f B / Z
Z       = f B / d
```

Here `f` is the horizontal focal length in pixels, `c_x` is the common horizontal principal point, and `d` is the **disparity**, the horizontal shift from the right pixel to the left pixel. The unknown sideways coordinate `X` cancels. Because the vertical coordinates agree, one match yields the shift and therefore the forward depth `Z` in the same units as `B`. For the point in 2.4.5 at `(390, 275)` in the left image and `(320, 275)` in the right, `d = 70` pixels and `Z = 700 × 0.20 / 70 = 2` m.

A one-pixel error in a 70-pixel shift changes the inferred depth by about 3 cm. With the same cameras a point at 10 m moves only 14 pixels, and a one-pixel overestimate yields `140 / 15 ≈ 9.33` m, a 67 cm error. For a small disparity error `δd`, differentiating the depth formula gives `|δZ| ≈ Z² |δd| / (f B)`. The same pixel error costs more at distance. A wider baseline increases the shift and helps depth precision, but it also increases the portion of the shelf that one camera can see around a parcel while the other cannot.

## 2.4.6.2 Getting both images onto the same rows

A real mount can leave the right camera slightly tilted. Even perfect matches may then land on different rows. Calibration supplies the lens parameters from [2.4.3](QA-2.4.3-lens-distortion-and-calibration.md) and the relative pose `X_right = R X_left + t` from [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md). A stereo calibration can estimate that pose from shared observations of a calibration target. The chapter's code uses a known pose so we can test the rectification separately from estimation errors.

**Stereo rectification** reprojects both views onto virtual cameras aligned with the baseline. Their centers stay where they were, while their new image axes make corresponding epipolar lines fall on the same horizontal row. Rotating a camera's rays can be represented by the depth-independent homography from [2.4.4](QA-2.4.4-homography-warping-stitching.md). Each image gets its own rotation. This preserves the depth-dependent horizontal shift between the two views.

```text
left pixels  --> corrected rays --> aligned left image
right pixels --> corrected rays --> aligned right image
                                     same row, shifted x
```

The script calls `cv2.stereoRectify` to get the two rectifying rotations `R1` and `R2` and the new projection matrices `P1` and `P2`. It uses `cv2.undistortPoints` to transform detected points with the corresponding rotation and projection. For dense image matching, the equivalent operation on images is to build a map for each view with `cv2.initUndistortRectifyMap` and apply it with `cv2.remap`. Check the regions with source pixels after warping, since neither camera necessarily sees the full rectified image.

In the script's tilted example, the largest row difference across three known pairs falls from 6.357 pixels to floating-point roundoff. The recovered depth agrees with the forward coordinate of the point **in the rectified left frame**. The focal length in the depth formula is the rectified focal length `P1[0, 0]`. The example requests `CALIB_ZERO_DISPARITY`, which aligns the principal points. If their horizontal coordinates differ, the measured shift includes `c_left - c_right`. Subtract that offset before using `f B / d`, or use the disparity-to-3D matrix `Q` returned with the same rectification.

## 2.4.6.3 From one corner to a disparity map

The supervisor needs measurements across the parcel face. A **disparity map** is an image-sized grid storing a shift for each reference pixel where the search found a usable match. A **depth map** stores the resulting distances. To build the first map, compare a small window around each left pixel with windows on the same right row. A single gray level gives too little evidence. A window can capture a pattern, such as the transition from a dark printed bar to a light edge.

A shelf fragment has left intensities `[20, 80, 30]`. Suppose at shift 6 the candidate on the right is `[22, 31, 29]`, giving absolute differences `[2, 49, 1]` and a mean cost of `17.3`. At shift 7 it is `[19, 78, 32]`, giving `[1, 2, 2]` and a mean cost of `1.7`. If these are the best two candidates, shift 7 wins by about 15.7 gray levels of mean cost. With a flat patch `[120, 120, 120]` in both places, both shifts can score zero. Returning the first one would give a depth determined by the order of the search.

The complete script uses 5 × 5 windows and tests shifts from 0 to 24 pixels. With `f = 140` pixels at this smaller image size and `B = 0.20` m, the largest shift covers depths down to about 1.17 m. A nearer object would be outside the search. Each sweep writes the current absolute differences into left-image coordinates, then `cv2.boxFilter` averages them in the window. The fragment below is the core of `block_match`. The full function masks costs where either window runs outside its image before comparing them.

```python
difference[:, d:] = np.abs(reference[:, d:] - target[:, :width - d])
cost = cv2.boxFilter(difference, -1, (size, size))
# After masking incomplete windows:
improves = cost < best
runner_up = np.where(improves, best, np.minimum(runner_up, cost))
best = np.minimum(best, cost)
disparity[improves] = d
```

For `d = 7`, left column 110 is compared with right column 103. The arrays `best` and `runner_up` remember the two lowest costs seen so far. When a better candidate arrives, the previous winner becomes the runner-up. A tie at zero leaves the old winner in place for now but lowers the runner-up to zero too. After the sweep, a pixel is usable only if two candidates were available and their cost gap exceeds one gray level. Sweeping one shift at a time keeps a few image-sized arrays in memory. The number of shift comparisons grows with the number of pixels times the number of shifts tested.

## 2.4.6.4 When one camera cannot see the point

A strip of shelf just to the left of the carton is visible in the left camera but lies behind the carton in the right camera. This is an **occlusion**. A left-to-right search can still find a plausible pattern on the carton or elsewhere in the shelf. To catch some of these false matches, look up the chosen right pixel and match it back to the left.

Take a visible corner at left column 110. If the left search chooses disparity 14, the match is at right column 96. An independent right-to-left search with shift magnitude 14 returns to column 110. If it finds shift 7 instead, it lands at column 103, so the pair fails the consistency check. The script swaps and horizontally mirrors the input images for the reverse search, letting the same routine search toward smaller column numbers. It then mirrors the result back and accepts the pair if both matches are usable and the shift magnitudes differ by at most one pixel.

The renderer gives the shelf and carton independent textures and shifts them by exactly 7 and 14 pixels, respectively. It draws the closer carton over the right shelf. In the left view, the seven-column strip `[81, 88)` would project to right columns `[74, 81)` at shelf depth, but the carton covers those columns there. Another patch has uniform gray texture in both views. The measurements below use fixed regions to keep the two failure cases and the two textured interiors visible separately.

| Synthetic region | Measured result |
| --- | --- |
| Textured shelf interior | 100.0% correct shifts, median depth 4.00 m |
| Textured carton interior | 100.0% correct shifts, median depth 2.00 m |
| Uniform shelf patch | 100.0% marked invalid |
| Shelf strip hidden in the right view | 100.0% marked invalid |

The clean interior scores come from integer shifts and copied textures. Real borders mix foreground and background inside a window. Increasing the window helps a weakly textured patch but can move a depth boundary toward whichever texture dominates the comparison. Repeated print can yield a wrong match that passes both directions. Glare or a change in exposure can make a true match look different. The consistency check gives a reason to reject a pair and cannot establish that every surviving pair is correct.

For a usable positive disparity, the code computes `f × B / d`. It keeps missing depth as `NaN`, the floating-point marker for an unavailable numeric value. An invalid shift of `-1` and a zero shift both produce missing depth, for different reasons. The first represents rejection by the matcher, while zero corrected disparity supplies no finite depth in this model. This matters if the scanner later averages depth in a parcel region: missing measurements must not masquerade as a physical surface at zero meters.

## 2.4.6.5 Run the reference implementation

Run the complete [stereo disparity program](code/stereo_disparity.py) from the `docs/cv` directory.

```bash
python code/stereo_disparity.py
```

The full runnable code follows.

```python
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
```

The checks ran with Python 3.13.11, NumPy 2.3.5, and OpenCV 4.10.0. They cover row alignment, depth after rectification, integer disparity on the synthetic surfaces, rejection in the blank and hidden strips, and conversion of invalid and zero shifts. The matching experiment starts from already-rectified images so resampling does not change their known integer correspondences. The separate point experiment checks the geometry of rectification.

## 2.4.6.6 Try it yourself

1. At the same 140-pixel focal length and 20 cm baseline, a surface gives disparity 4. Estimate its depth. If the matcher reports 5 instead, how much does the answer change?
2. Move the cameras twice as far apart. For a carton at 2 m, can the reference script still find its true disparity with a maximum of 24 pixels? What else changes near the carton edge?
3. Remove the cost-gap test in `block_match` and run only a left-to-right match on the flat patch. Which shift wins an exact tie, and what useful signal would a reverse check still lack?

**Solutions**

1. The estimate is `28 / 4 = 7` m. Reporting 5 gives `28 / 5 = 5.6` m, which is 1.4 m nearer. At small disparities even a one-pixel shift matters.
2. The expected shift doubles from 14 to 28 pixels and falls outside the search range. The separation also changes the relative shifts of the carton and shelf, so more of the shelf next to the carton can disappear behind the edge in one view.
3. The strict `cost < best` comparison keeps the first valid shift among candidates with exactly equal cost. A reverse search can return an internally consistent guess on a uniform patch and still have no local texture evidence that it found the same scene point.

The rig turns pixel shifts into meters because its motion is known. When a worker carries a single camera along the aisle, the camera positions and the 3D scene have to be estimated together. That is the problem in [2.4.7](QA-2.4.7-structure-from-motion.md).

## Sources

- Daniel Scharstein and Richard Szeliski, [“A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms”](https://pages.cs.wisc.edu/~dyer/ai-qual/scharstein-ijcv02.pdf), 2002, Sections 2–3. Covers rectified dense stereo, local costs, window aggregation, disparity selection, and occlusion handling.
- Richard Szeliski, [*Computer Vision: Algorithms and Applications*, 2nd-edition draft, Chapter 12](https://people.ciirc.cvut.cz/~hlavac/teaching/F7DIAOP-DoktorskyFBMI/2020-09SzeliskiBookCompVisionDraft.pdf#page=755), September 2020, Sections 12.1 and 12.4. Supports stereo rectification and the geometry and limitations of local stereo matching.
- OpenCV, [*Camera Calibration and 3D Reconstruction*](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html), version 4.10.0. Documents the rectifying rotations, projection matrices, disparity-to-3D matrix, and image and point rectification functions.
- OpenCV, [*Image Filtering*](https://docs.opencv.org/4.10.0/d4/d86/group__imgproc__filter.html), version 4.10.0. Documents the normalized averaging window used by `boxFilter`.

Verified on: 2026-12-15
