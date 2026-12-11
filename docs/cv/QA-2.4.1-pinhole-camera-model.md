# 2.4.1 Pinhole Camera Model and Projection Equations

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.4 Geometric Vision. Sections 2.1 to 2.3 treated the photo as a grid of numbers and found stable points in it. Here we step behind the photo and ask how a three-dimensional dock turned into that grid.

The dock supervisor has a request that sounds unrelated to anything so far: *how far away is that parcel?* Every parcel carries a label of known size, 10 cm wide. In one photo it spans 300 pixels and in another 80. A person's intuition says the smaller one is farther, and by about how much? We want a formula, not an intuition, because the scanner will use it to decide whether a parcel is within reach. To get one, we need a model of how a point in space lands on a pixel.

## 2.4.1.1 A box with a hole

The simplest camera is a closed box with a tiny hole in one wall and a sheet of film on the opposite wall. Light from any point of the scene travels in straight lines. Of all the rays leaving that point, only one passes through the hole, and it lands on exactly one place on the film. Different scene points land on different places, so the film receives a picture, upside down, with no lens at all. This is the **pinhole camera**, and its hole is the **camera center**. Real cameras use lenses to gather more light, but the pinhole model is what a lens is designed to imitate and it describes the geometry of most cameras well enough to get started.

Set up coordinates attached to the camera, with the origin at the camera center. Let `Z` point straight ahead, out of the camera along its viewing direction (the **optical axis**), `X` to the right and `Y` downward, matching the way image columns and rows are counted. A scene point has coordinates `(X, Y, Z)` in meters, with `Z > 0` in front of the camera. Put the picture at distance `f` from the hole, the **focal length**. On a real camera the film sits behind the hole and the picture is inverted; it is equivalent, and tidier, to imagine the image plane in front of the hole at distance `f`, where the picture is the right way up. Szeliski's textbook makes the same choice, with the vertical axis flipped to agree with row counting.

Now a side view of the rays:

```text
         Y (down)
          |            ray to the scene point
          |         .
          |      .   |
          |   .      |  Y
     y    | .        |
    - - - +----------+----------> Z (forward)
          |<--  f -->|
          |<------  Z  ------->|
        hole      image        scene
                  plane        point
```

The two triangles, one from the hole to the image plane (height `y`, length `f`) and one from the hole to the scene point (height `Y`, length `Z`), have the same angle at the hole and share the ray as a hypotenuse, so they are similar: `y / f = Y / Z`. The same holds in the horizontal direction. That gives the first projection equations:

x = f X / Z,    y = f Y / Z

These two lines are the whole geometry of the pinhole camera. Everything on this page, and much of the rest of section 2.4, is a consequence. Notice what `Z` does: it divides. A point twice as far away lands half as far from the image center, and this is what makes far objects small.

## 2.4.1.2 From meters on the image plane to pixels

The image plane is a physical sheet, measured in millimeters. Our pictures are measured in pixels, counted from the top-left corner. Two conversions are needed. The sensor has a pixel pitch (the width of one pixel on the sensor, `pitch`), so a length `x` in millimeters is `x / pitch` pixels. And the optical axis pierces the sensor at some pixel `(c_x, c_y)`, the **principal point**, usually near the image center, so pixel coordinates count from there. Combining both:

u = (f / pitch) X / Z + c_x,    v = (f / pitch) Y / Z + c_y

The ratio `f / pitch` is the focal length expressed in pixels, written `f_x` (and `f_y` for the vertical direction, which differ only if pixels are not square). A single pair of numbers `f_x, f_y` and the principal point `(c_x, c_y)` therefore captures the camera. Section [2.4.2](QA-2.4.2-intrinsic-and-extrinsic-parameters.md) takes these apart in detail; this page needs them to put numbers on the equations.

For a concrete camera, take a phone-like sensor 6.4 mm wide with 4032 x 3024 pixels and a focal length of 5 mm. These values are illustrative, not the specifications of any real device. The pixel pitch is 6.4 / 4032 = 1.587 micrometers and `f_x = f_y = 5 / 0.001587 = 3150` pixels, with the principal point at the image center, `(2016, 1512)`.

```python
SENSOR_W_MM, W_PX, H_PX, F_MM = 6.4, 4032, 3024, 5.0
PITCH_MM = SENSOR_W_MM / W_PX
FX = FY = F_MM / PITCH_MM
CX, CY = W_PX / 2, H_PX / 2

def project(P):
    P = np.asarray(P, float).reshape(-1, 3)
    return np.stack([FX * P[:, 0] / P[:, 2] + CX, FY * P[:, 1] / P[:, 2] + CY], axis=1)
```

`project` takes an array of 3D points in the camera frame, one per row, and returns their pixels. Dividing the whole `X` column by the `Z` column does all points at once. It does not check that `Z` is positive, a point we will come back to.

```text
pixel width on the sensor 1.587 micrometres, focal length 3150 pixels
```

## 2.4.1.3 The equations as a matrix

Writing the projection as a division sets it apart from the linear operations of earlier pages. But the division can be separated from the rest. First multiply the 3D point by a 3 x 3 matrix `K` of the camera constants, then divide the first two entries of the result by the third:

K = [[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]],    p = K (X, Y, Z)^T = (f_x X + c_x Z, f_y Y + c_y Z, Z)

and then `(u, v) = (p_1 / p_3, p_2 / p_3)`. The third entry of `p` is `Z`, and dividing by it reproduces `u = f_x X / Z + c_x` exactly. Szeliski writes this camera matrix in the same upper-triangular form and notes that setting the principal point to the image center, with a single focal length, can give a perfectly usable camera model with one unknown, the focal length. This *homogeneous* style, where a vector differing only by a scale factor represents the same point and the last coordinate is divided out at the end, is what lets later pages fold rotations, translations and projection into a single matrix product (2.4.2) and write homographies (2.4.4) as 3 x 3 matrices.

```python
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])

def project_matrix(P):
    p = np.asarray(P, float).reshape(-1, 3) @ K.T
    return p[:, :2] / p[:, 2:3]
```

`P @ K.T` applies `K` to every row at once, and the last line divides by the third column. The script confirms that the two functions agree on 200 random points, and OpenCV's `cv2.projectPoints`, called with zero rotation, zero translation, this `K` and no distortion, agrees with ours to 9e-13 pixels:

```text
OpenCV 4.10.0 projectPoints, no distortion: max difference 9.1e-13 pixels
```

## 2.4.1.4 What the equations say about the dock

**Size falls as 1/Z.** A label 10 cm wide and 6 cm tall, facing the camera, centered on the axis, at four distances:

```text
distance  label width  label height  width x distance
  0.5 m     630.0 px      378.0 px         315.0
  1.0 m     315.0 px      189.0 px         315.0
  2.0 m     157.5 px       94.5 px         315.0
  4.0 m      78.8 px       47.2 px         315.0
```

Halving the distance doubles the pixel size, and the product width x distance is a constant, 315. Since the width is `f_x W / Z` for a label of true width `W`, the constant is `f_x W = 3150 x 0.10 = 315`. Turning the equation around answers the supervisor's question: `Z = f_x W / w` for a label that measures `w` pixels. A label that spans 105 pixels is at `3150 x 0.10 / 105 = 3.0` meters.

How accurate can this be? The width is the difference between two corner positions, each located to within some noise. The relative error in `Z` equals the relative error in `w`, and `w` is smaller when the label is farther, so a fixed noise in pixels hurts more at a distance. In absolute terms, differentiating `Z = f_x W / w` gives `dZ = -Z^2 / (f_x W) dw`: the error in distance grows with the *square* of the distance. Simulate 20,000 measurements per distance with each corner located to a standard deviation of 0.5 pixels, so the width has a spread of 0.5 x sqrt(2) = 0.71 pixels, and compare the spread of the estimates with that prediction:

```text
distance  estimate (mean)  spread   predicted spread
  0.5 m       0.500 m    0.0006 m    0.0006 m
  1.0 m       1.000 m    0.0022 m    0.0022 m
  2.0 m       2.000 m    0.0090 m    0.0090 m
  4.0 m       4.000 m    0.0361 m    0.0359 m
```

The estimates are centered on the truth, and the spread at 4 m (3.6 cm) is 64 times that at 0.5 m, matching `(4 / 0.5)^2 = 64`. Two practical consequences follow from the formula: errors are cut by a longer focal length (more pixels per meter of label) or by a larger reference object. Both enter through `f_x W` in the denominator.

**Parallel lines meet.** The edges of a parcel that run away from the camera in the same direction never meet in space, but their images do. Take two parallel lines on the dock floor, both with direction `d = (0.2, -0.05, 1)`, starting at different places. Each projects to a line in the image. Intersecting the two image lines (with the cross-product construction for lines in homogeneous coordinates) gives a point, and so does the formula `(f_x d_x / d_z + c_x, f_y d_y / d_z + c_y)`, which is what a point infinitely far down the line projects to, since `X / Z` approaches `d_x / d_z` as the parameter grows:

```text
vanishing point from the two image lines (2646.00, 1354.50); from the formula f*d/dz + c (2646.00, 1354.50)
a point 1,000,000 units down the line lands at (2646.00, 1354.50)
```

All three agree. This **vanishing point** depends only on the direction `d`, not on where the lines start, so all lines with that direction converge there. It is why railway tracks appear to converge, and why a rectangular label photographed at an angle becomes a trapezoid. It also means lengths and angles are *not* preserved by projection: only straight lines stay straight. Lines parallel to the image plane (`d_z = 0`) are the exception: the formula would divide by zero, and indeed they stay parallel in the image.

**Depth is lost.** Points at different distances along the same ray land on the same pixel, since scaling `(X, Y, Z)` by any factor leaves `X / Z` and `Y / Z` unchanged. The inverse of projection is therefore not a point but a ray, `((u - c_x) / f_x, (v - c_y) / f_y, 1)` times any depth:

```text
pixels of points at depth 1, 3 and 20 along one ray: [(2500.0, 800.0), (2500.0, 800.0), (2500.0, 800.0)]
```

This is the fundamental reason one photo cannot give distances by itself. The label-size trick works only because we know the label's physical size; recovering depth in general takes two views (2.4.5, 2.4.6).

**Behind the camera.** The formulas do not know about the camera's front and back. A point behind the camera, with `Z < 0`, is projected as if it were its mirror image through the center:

```text
a point behind the camera, (0.1, 0.05, -1), lands at (1701.0, 1354.5) - exactly where (-0.1, -0.05, 1) does: (1701.0, 1354.5)
```

Any code that projects points must discard those with `Z <= 0` first, or it will draw points that are not there.

**Field of view.** The picture covers the rays within some angle either side of the axis. The edge of the image is at `u - c_x = W/2` pixels with `X / Z = tan(theta / 2)`, so `tan(theta / 2) = W / (2 f_x)`, which is Szeliski's relation between focal length, image width and field of view. For our camera:

```text
horizontal field of view 65.2 degrees
```

A shorter focal length (a wider lens) gives a wider field of view and smaller objects, a longer one the reverse.

## 2.4.1.5 What the model leaves out

The pinhole model is exact for a pinhole and only approximate for a lens. Real lenses bend rays near the edges of the image so that straight lines curve (lens distortion), which [2.4.3](QA-2.4.3-lens-distortion-and-calibration.md) corrects. They also have a finite aperture, so only points at a certain distance are in sharp focus, and the effective center of projection and focal length can change with focus. And we assumed that the camera constants `f` and `(c_x, c_y)` are known; in practice they must be measured, which is the subject of camera calibration in that same section.

## 2.4.1.6 The complete reference implementation

This script needs only NumPy; the OpenCV comparison runs if `cv2` is installed. It was run with Python 3.13.11, NumPy 2.3.5 and OpenCV 4.10.0, and ended with `all checks passed`. The camera constants are the illustrative ones above.

```python
import math
import numpy as np

# Illustrative phone-like camera: 6.4 mm wide sensor, 4032 x 3024 pixels, 5 mm focal length.
SENSOR_W_MM, W_PX, H_PX, F_MM = 6.4, 4032, 3024, 5.0
PITCH_MM = SENSOR_W_MM / W_PX                      # width of one pixel on the sensor
FX = FY = F_MM / PITCH_MM                          # focal length measured in pixels
CX, CY = W_PX / 2, H_PX / 2                        # principal point: assume the image centre
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])

def project(P):
    """Pinhole projection of camera-frame points P (n x 3: X right, Y down, Z forward) to pixels."""
    P = np.asarray(P, float).reshape(-1, 3)
    return np.stack([FX * P[:, 0] / P[:, 2] + CX, FY * P[:, 1] / P[:, 2] + CY], axis=1)

def project_matrix(P):
    """The same projection as one matrix product followed by a division by the third coordinate."""
    p = np.asarray(P, float).reshape(-1, 3) @ K.T
    return p[:, :2] / p[:, 2:3]

def pixel_ray(u, v):
    """Direction (with Z = 1) of the ray of all 3D points that land on pixel (u, v)."""
    return np.array([(u - CX) / FX, (v - CY) / FY, 1.0])

def intersect(p1, p2, q1, q2):
    """Intersection of the 2D line through p1, p2 with the one through q1, q2 (homogeneous cross products)."""
    h = lambda p: np.array([p[0], p[1], 1.0])
    pt = np.cross(np.cross(h(p1), h(p2)), np.cross(h(q1), h(q2)))
    return pt[:2] / pt[2]

if __name__ == "__main__":
    print("pixel width on the sensor %.3f micrometres, focal length %.0f pixels" % (1000 * PITCH_MM, FX))
    print("horizontal field of view %.1f degrees" % np.degrees(2 * math.atan(W_PX / (2 * FX))))

    # a 10 cm x 6 cm label facing the camera, centred on the optical axis
    print("distance  label width  label height  width x distance")
    widths = {}
    for Z in (0.5, 1.0, 2.0, 4.0):
        corners = np.array([(-0.05, -0.03, Z), (0.05, -0.03, Z), (0.05, 0.03, Z), (-0.05, 0.03, Z)])
        uv = project(corners)
        w, h = uv[1, 0] - uv[0, 0], uv[2, 1] - uv[1, 1]
        widths[Z] = w
        print("%5.1f m  %8.1f px  %9.1f px  %12.1f" % (Z, w, h, w * Z))

    # distance from apparent size, and how pixel noise turns into distance error
    rng = np.random.default_rng(0)
    print("distance  estimate (mean)  spread   predicted spread")
    spreads = {}
    for Z in (0.5, 1.0, 2.0, 4.0):
        left = project([(-0.05, 0.0, Z)])[0, 0] + rng.normal(0, 0.5, 20000)     # each corner located to 0.5 px
        right = project([(0.05, 0.0, Z)])[0, 0] + rng.normal(0, 0.5, 20000)
        est = FX * 0.10 / (right - left)                                         # Z = f W / w
        predicted = Z ** 2 / (FX * 0.10) * 0.5 * math.sqrt(2)
        spreads[Z] = est.std()
        print("%5.1f m  %10.3f m  %8.4f m  %8.4f m" % (Z, est.mean(), est.std(), predicted))

    # parallel lines meet at a vanishing point
    d = np.array([0.2, -0.05, 1.0])
    starts = [np.array([-0.5, 0.3, 1.0]), np.array([0.5, 0.3, 1.0])]
    lines = [project([s, s + d]) for s in starts]
    vp = intersect(lines[0][0], lines[0][1], lines[1][0], lines[1][1])
    formula = (FX * d[0] / d[2] + CX, FY * d[1] / d[2] + CY)
    print("vanishing point from the two image lines (%.2f, %.2f); from the formula f*d/dz + c (%.2f, %.2f)" % (*vp, *formula))
    far = project([starts[0] + 1e6 * d])[0]
    print("a point 1,000,000 units down the line lands at (%.2f, %.2f)" % tuple(far))

    # depth is lost: every point on a ray lands on the same pixel
    ray = pixel_ray(2500, 800)
    pix = lambda p: tuple(round(float(c), 1) for c in project([p])[0])
    print("pixels of points at depth 1, 3 and 20 along one ray:", [pix(ray * z) for z in (1, 3, 20)])
    print("a point behind the camera, (0.1, 0.05, -1), lands at", pix((0.1, 0.05, -1.0)),
          "- exactly where (-0.1, -0.05, 1) does:", pix((-0.1, -0.05, 1.0)))

    try:
        import cv2
        pts = rng.uniform([-1, -1, 1], [1, 1, 6], (200, 3))
        ref, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, None)
        print("OpenCV %s projectPoints, no distortion: max difference %.1e pixels" %
              (cv2.__version__, np.abs(ref.reshape(-1, 2) - project(pts)).max()))
    except ImportError:
        print("(OpenCV not installed: cross-check skipped)")

    # --- checks
    pts = rng.uniform([-1, -1, 1], [1, 1, 6], (200, 3))
    assert np.allclose(project(pts), project_matrix(pts))
    assert abs(widths[1.0] - 315.0) < 1e-6 and all(abs(widths[z] * z - 315.0) < 1e-6 for z in widths)
    assert np.allclose(vp, formula, atol=1e-6) and np.allclose(far, formula, atol=0.01)
    assert abs(spreads[4.0] / spreads[0.5] - 64) < 8                   # error grows as distance squared
    assert np.allclose(project([ray * 1]), project([ray * 20]))
    print("all checks passed")
```

## 2.4.1.7 Try it yourself

1. A 10 cm label spans 105 pixels with this camera. How far away is it?
2. The camera moves from 2 m to 1 m from a label. What happens to its apparent width? To its apparent height?
3. At 4 m with corners located to 0.5 pixels, the distance estimate has a spread of 3.6 cm. What label width would bring the spread down to 1 cm, keeping the same camera?
4. Lines on the floor run straight ahead, `d = (0, 0, 1)`. Where is their vanishing point? And what is the horizontal field of view if the focal length is halved to 1575 pixels?

**Solutions.**

1. `Z = f_x W / w = 3150 x 0.10 / 105 = 3.0` meters.
2. Both double: width from 157.5 to 315 pixels and height from 94.5 to 189, since every image length is proportional to `1 / Z`.
3. The spread is `Z^2 sigma_w / (f_x W)`, with `sigma_w = 0.5 sqrt(2) = 0.707` pixels. Setting it to 0.01 m gives `W = 16 x 0.707 / (3150 x 0.01) = 0.36` meters. Alternatively, a camera with 3.6 times the focal length in pixels would do it with the same label.
4. The formula gives `(f_x x 0 / 1 + c_x, f_y x 0 / 1 + c_y) = (c_x, c_y) = (2016, 1512)`: lines running parallel to the optical axis converge at the principal point. With `f_x = 1575`, `theta = 2 atan(4032 / (2 x 1575)) = 2 atan(1.28) = 104.0` degrees, a much wider view, as expected from a shorter lens.

The pinhole camera turns the world into a picture with one operation, divide by depth, and nearly everything geometric about photographs follows from it: size shrinking with distance, parallel lines meeting, and depth disappearing. The next question is how the camera's own position and orientation enter the equations.

## Sources

- R. Szeliski, ["Computer Vision: Algorithms and Applications"](https://szeliski.org/Book/drafts/SzeliskiBook_20100903_draft.pdf), draft of September 3, 2010, Section 2.1.5 (3D to 2D projections, camera intrinsics). Supports the image plane drawn in front of the projection center with a flipped vertical axis, the intrinsic matrix `K` with focal length and optical center in pixels, the simplification of setting the optical center to the image center, homogeneous coordinates with division by the last element, and the relation `tan(theta / 2) = W / (2 f)` between focal length, image width and field of view. Read from the author's published draft; page numbers differ in later editions.
- OpenCV, `cv2.projectPoints`, run locally (OpenCV 4.10.0), used as an outside check of the projection equations with zero rotation, zero translation and no distortion. The online documentation returned HTTP 403 to this tool.

The sensor width, resolution, focal length, label size, pixel-noise level and the line directions are illustrative values chosen for this page, not those of any specific camera. The error figures come from a simulation with a fixed seed.

Verified on: 2026-12-11
