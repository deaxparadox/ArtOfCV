# 2.1.2 Bit Depth and Dynamic Range

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.1 Digital Image Representation. It continues the parcel-label scenario from [2.1.1](QA-2.1.1-pixels-resolution-aspect-ratio.md).

The warehouse fixed its squashed thumbnails, but the barcode reader still fails on photos from the dim loading dock. Open one of those photos and nothing looks wrong to a person: the bars are visible, just dark and murky. Yet the reader, which decides "bar or gap" by comparing each pixel to the fixed value 128, returns nothing at all. Meanwhile, a different bug appears when someone writes a quick "brighten" script and the brightest parts of the photo turn dark.

Both problems come from one question that 2.1.1 skipped: what can a single pixel's number actually hold, and how much of that range does a real scene use?

## 2.1.2.1 How many shades can a pixel hold?

A pixel's value is stored in a fixed number of binary digits, called **bits**. One bit holds a 0 or a 1, so two shades. Each additional bit doubles the number of distinct values, because every existing value can now be followed by a 0 or a 1. With *b* bits there are 2^b levels, numbered 0 to 2^b - 1. The number of bits per sample is the **bit depth**.

```python
import numpy as np
for bits in (1, 8, 10, 12, 16):
    print(bits, "bits ->", 2**bits, "levels, max", 2**bits - 1)
```

```text
1 bits -> 2 levels, max 1
8 bits -> 256 levels, max 255
10 bits -> 1024 levels, max 1023
12 bits -> 4096 levels, max 4095
16 bits -> 65536 levels, max 65535
```

This is why the strip in 2.1.1 used 0 and 255: 255 is the largest value an 8-bit pixel can hold. Eight bits is the everyday choice, one byte per sample, and it is what NumPy's `uint8` (unsigned 8-bit integer) stores. The PNG file format, for one, allows sample depths of 1, 2, 4, 8 and 16 bits; the 16-bit option exists for images that need finer steps than 256 levels provide. Section 2.1.4 returns to file formats.

Bit depth fixes the *step size* of the brightness scale. With 256 levels, two scene brightnesses that fall between the same pair of neighboring levels become the same number. The brightness information is rounded away at the moment of capture, which is the quantization that [2.1.5](QA-2.1.5-sampling-and-quantization.md) studies.

## 2.1.2.2 Dynamic range: how much of the scale does the scene use?

Bit depth is a property of the container. **Dynamic range** is about the contents: the ratio between the brightest and the darkest level that a system can record (or that a scene contains). It is often counted in **stops**, where one stop is a doubling of brightness, so the number of stops is log2 of the ratio.

For an 8-bit image, treating stored numbers as proportional to brightness, the largest value is 255 and the smallest nonzero one is 1. The ratio is 255:1, and log2(255) = 7.99, about 8 stops. That is a simplification: real 8-bit images are usually stored with a brightness curve that is not linear, and 2.1.3 meets that curve. For this page the simple reading is enough to explain what goes wrong.

A scene can exceed that in two directions, and each fails differently.

**Too bright: clipping.** A label lying next to a sunlit window may contain brightness values far beyond what the container can hold. The camera cannot store them, so everything above the maximum becomes the maximum. This is **saturation** or clipping:

```python
scene = np.array([5, 60, 400, 3000])          # true brightness, arbitrary units
stored = np.clip(scene, 0, 255).astype(np.uint8)
print(stored)                                 # [  5  60 255 255]
```

The 400 and the 3000 both become 255. Once stored, the difference between them is gone for good, so a bright smear on a label is not information that a later filter can recover.

**Too dim: using only a sliver of the scale.** This is the dock problem, and it is quieter. Build a stand-in for the dim photo: the barcode from 2.1.1, but with white bars at brightness 38 and black bars at 12 (the scene is dark, so even "white" is low), plus a little sensor noise.

```python
rng = np.random.default_rng(0)
bars = np.array([0, 1, 0, 0, 1, 0, 1, 1] * 5)        # 40 columns, 20 are white
scene = np.where(bars == 1, 38, 12).astype(float)
dim = np.tile(scene + rng.normal(0, 2, scene.size), (4, 1))
dim = np.clip(np.round(dim), 0, 255).astype(np.uint8)
print("dim min/max:", dim.min(), dim.max())
print("effective bits: %.1f" % np.log2(dim.max() - dim.min() + 1))
```

`rng.normal(0, 2, n)` draws n random numbers with average 0 and spread 2, standing in for sensor noise. The `seed` of 0 makes the run repeatable.

```text
dim min/max: 10 41
effective bits: 5.0
```

The whole photo lives between 10 and 41, which is 32 of the 256 available levels. The image is stored as 8 bits per pixel, but it carries only log2(32) = 5 bits of actual variation. Three of the eight bits are doing nothing. That is the connection between the two ideas: the container has a depth, the scene has a range, and a dim photo uses a small part of a large container.

## 2.1.2.3 Why the reader fails, and the repair

The reader thresholds at 128: pixels at or above 128 count as white, the rest as black. Our brightest pixel is 41.

```python
def read_bars(img, thr=128):
    return (img[0] >= thr).astype(int)

print("fixed 128 reads white columns:", read_bars(dim).sum(), "of", bars.sum())
```

```text
fixed 128 reads white columns: 0 of 20
```

Every column falls below 128, so the reader sees an all-black strip. The information is not lost (white and black bars still differ by about 26 levels), it is just in the wrong place on the scale for a rule that assumed the full range.

The repair is to stretch the used range over the full scale. Take the darkest pixel to be the new 0 and the brightest to be the new 255, and place everything else proportionally between. For a pixel *x* with image minimum *lo* and maximum *hi*, the new value is (x - lo) x 255 / (hi - lo). Here lo = 10 and hi = 41, so the divisor is 31 and the multiplier is 255/31 = 8.23. A black-bar pixel at 12 maps to (12 - 10) x 8.23 = 16, and a white-bar pixel at 38 maps to (38 - 10) x 8.23 = 230.

```python
def stretch(img):
    lo, hi = int(img.min()), int(img.max())
    return np.round((img.astype(float) - lo) * 255 / (hi - lo)).astype(np.uint8)

st = stretch(dim)
print("stretched range:", st.min(), st.max())
print("stretched reads correct:", (read_bars(st) == bars).all())
print("distinct levels before/after:", len(np.unique(dim)), len(np.unique(st)))
```

Two details matter in the code. `int(img.min())` converts the NumPy scalar to a plain Python integer so that the subtraction cannot wrap around (the next subsection explains why that matters). And `astype(float)` makes the arithmetic fractional before the final rounding and conversion back to `uint8`.

```text
stretched range: 0 255
stretched reads correct: True
distinct levels before/after: 14 14
```

With the range stretched, black bars sit near 16 and white bars near 230, so the fixed threshold of 128 separates them cleanly and the reader decodes all 40 columns correctly.

The last line is a warning, though. The stretched image still has only 14 distinct levels. Stretching moved the values apart; it did not create new ones, so the histogram now has big gaps. If the dock photo had been stored at a lower bit depth, or compressed harder, the same trick would produce visible banding. Contrast fixes are repairs applied after the fact, and they work best when the capture already used much of the range. That is the quiet reason exposure matters even for algorithmic pipelines. Section [2.2.6](QA-2.2.6-histogram-equalization-contrast-stretching.md) develops stretching and its sturdier relatives, including how a single hot pixel can wreck a min/max stretch like this one.

## 2.1.2.4 The brighten script that darkens

Now the second bug. Someone tries a one-line fix for dim photos, adding 100 to every pixel:

```python
a = np.array([200, 100], dtype=np.uint8)
print("wrap:", a + 100)
print("safe:", np.clip(a.astype(np.int16) + 100, 0, 255).astype(np.uint8))
```

```text
wrap: [ 44 200]
safe: [255 200]
```

The 100 became 200 as intended, but the 200 became 44. A `uint8` can only hold 0 to 255, so 200 + 100 = 300 does not fit, and the array arithmetic silently keeps only the remainder after 300 - 256 = 44. The brightest pixels become dark: exactly the "highlights turn dark" bug. NumPy's documentation warns that its fixed-size integer types can overflow. In the version used here, overflow in a single scalar addition (`np.uint8(200) + np.uint8(100)`) emits a `RuntimeWarning`, but array arithmetic like `a + 100` wraps without complaint.

The safe version does the arithmetic in a wider type (`int16` holds -32768 to 32767), then uses `np.clip` to cap the result into 0 to 255 before converting back. Capping the 300 to 255 is clipping again, so brightening by addition is itself a way to saturate highlights, and the stretch from 2.1.2.3 is gentler because it maps the true minimum and maximum onto the ends instead of pushing everything one way.

## 2.1.2.5 The complete reference implementation

This script needs only NumPy. It was run with Python 3.13.11 and NumPy 2.3.5, and the checks below pass.

```python
import numpy as np

def read_bars(img, thr=128):
    return (img[0] >= thr).astype(int)

def stretch(img):
    lo, hi = int(img.min()), int(img.max())
    return np.round((img.astype(float) - lo) * 255 / (hi - lo)).astype(np.uint8)

def brighten(img, amount):
    return np.clip(img.astype(np.int16) + amount, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    bars = np.array([0, 1, 0, 0, 1, 0, 1, 1] * 5)
    scene = np.where(bars == 1, 38, 12).astype(float)
    dim = np.tile(scene + rng.normal(0, 2, scene.size), (4, 1))
    dim = np.clip(np.round(dim), 0, 255).astype(np.uint8)

    assert (dim.min(), dim.max()) == (10, 41)
    assert read_bars(dim).sum() == 0                      # fixed threshold fails
    assert (read_bars(stretch(dim)) == bars).all()        # stretched image decodes
    assert len(np.unique(stretch(dim))) == len(np.unique(dim))   # no new levels

    a = np.array([200, 100], dtype=np.uint8)
    assert list(a + 100) == [44, 200]                     # silent wraparound
    assert list(brighten(a, 100)) == [255, 200]           # clipped, not wrapped
    print("all checks passed")
```

## 2.1.2.6 Try it yourself

1. A camera records 12 bits per pixel. How many levels is that, and how many stops of linear dynamic range (use the log2 of the largest-to-smallest-nonzero ratio)?
2. In the dock photo, the values range over 10 to 41. A colleague proposes subtracting 10 and then multiplying by 8, with no clipping, using `uint8` arithmetic. Does it work? What is the largest value after subtracting 10 and what happens at the multiply?
3. A single dead pixel in the photo holds the value 255 while all the real content is still 10 to 41. What does `stretch` do to the barcode, and what would you change?

**Solutions.**

1. 2^12 = 4096 levels, with a largest value of 4095. The ratio 4095:1 gives log2(4095) = 12.0 stops, about 12 (almost exactly b stops for b bits). Each added bit adds one stop, which is why more bits are a standard way to record a scene with brighter highlights and deeper shadows at once.
2. After subtracting 10 the range is 0 to 31, which is safe. Multiplying by 8 gives 0 to 248, which fits in `uint8` (maximum 255), so for these exact values it happens to work. The result is correct only because 31 x 8 = 248 < 256; a brighter frame (say a maximum of 45, giving 35 x 8 = 280) would wrap silently. The `stretch` function is safer because it computes the multiplier from the actual range and works in floating point.
3. With `hi` = 255 and `lo` = 10 the multiplier becomes 255/245 = 1.04, so the barcode barely changes: white bars at 38 map to 29 and the reader still sees nothing. A single outlier ruins a min/max stretch. The fix is to take percentiles instead of the extremes (for instance the 1st and 99th percentile, with `np.percentile`) and clip beyond them, which is the approach 2.2.6 develops.

A pixel's bit depth sets how finely brightness can be told apart, and the scene's dynamic range decides how much of that scale gets used. When a photo is dim, the information is still there but compressed into a narrow band, and the first repair is to spread that band out before anything else touches it.

Next, [2.1.3 Color spaces](QA-2.1.3-color-spaces.md) takes the single number per pixel and asks what the three numbers of a color photo mean, and which of them to use when a decision depends only on brightness.

## Sources

- NumPy, [Data types: Overflow errors](https://numpy.org/doc/stable/user/basics.types.html). Supports the statement that fixed-size NumPy integer types can overflow and wrap, and that NumPy's behavior differs from Python's unbounded `int`.
- W3C, [Portable Network Graphics (PNG) Specification, Third Edition: IHDR image header](https://www.w3.org/TR/png-3/). Supports the valid PNG bit depths of 1, 2, 4, 8 and 16 bits per sample.
- NumPy, [numpy.clip](https://numpy.org/doc/stable/reference/generated/numpy.clip.html) and [numpy.log2](https://numpy.org/doc/stable/reference/generated/numpy.log2.html). Support the clip-to-range and base-2 logarithm used in the examples.

The sensor-noise level, the brightness values 12 and 38, and the scene values 5 to 3000 are illustrative numbers chosen for this scenario. The "8 stops" figure treats 8-bit values as linear brightness, a simplification; real 8-bit images are typically stored with a nonlinear curve.

Verified on: 2026-12-10
