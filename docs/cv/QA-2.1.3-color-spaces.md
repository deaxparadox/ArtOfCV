# 2.1.3 Color Spaces: RGB, Grayscale, HSV, YCbCr

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.1 Digital Image Representation. It continues the parcel-label scenario from [2.1.2](QA-2.1.2-bit-depth-and-dynamic-range.md).

With the dock photos readable again, the warehouse asks for two more things. The barcode reader should run on every photo without caring about color, and a new check should flag parcels carrying the red FRAGILE sticker so they go to the careful-handling lane. The first request sounds like deleting two-thirds of the data. The second sounds like "find the red pixels", and it works in the office and fails on the dock, where the same sticker sits half in shadow and no longer looks red to the rule.

Both tasks depend on a choice we have not yet made: what the three numbers in a color pixel mean, and whether a different set of three numbers would make the question easier to ask.

## 2.1.3.1 RGB: what the three numbers are

The photo's shape from 2.1.1 was `(3024, 4032, 3)`. The last axis holds the **channels**: the amount of red, green and blue light recorded at each pixel, each from 0 to 255 for an 8-bit image. Mixing the three gives every other color: (255, 0, 0) is pure red, (255, 255, 0) is yellow, (255, 255, 255) is white and (0, 0, 0) is black. A system that describes a color as a combination of numbers like this is a **color space**, and this one is **RGB**.

Order matters when you read the array. Pillow gives `R, G, B`. The JFIF specification that defines JPEG's color layout points out that not every image file format stores its samples in that order, so check a library's documentation before assuming it; the later pages that use other libraries will say what each one does.

RGB mirrors how cameras and screens work, which is why it is the default. It is a poor choice for *asking questions about color*, as the sticker is about to show.

## 2.1.3.2 Grayscale: three numbers into one

For the barcode reader, color is noise. We want one brightness number per pixel. The tempting first attempt is the average (R + G + B) / 3. Try it on three pure primaries and compare with the weighted formula that Pillow documents for its grayscale ("L") conversion, the ITU-R 601-2 luma transform: L = 0.299 R + 0.587 G + 0.114 B.

```python
from PIL import Image

def to_gray(rgb):
    r, g, b = (float(v) for v in rgb)
    return 0.299 * r + 0.587 * g + 0.114 * b

for name, px in [("red", (255, 0, 0)), ("green", (0, 255, 0)), ("blue", (0, 0, 255))]:
    pil = Image.new("RGB", (1, 1), px).convert("L").getpixel((0, 0))
    print(name, "weighted %.1f  mean %.1f  pillow %d" % (to_gray(px), sum(px) / 3, pil))
```

`Image.new("RGB", (1, 1), px)` makes a one-pixel image of that color, `.convert("L")` turns it grayscale, and `.getpixel((0, 0))` reads the value back.

```text
red weighted 76.2  mean 85.0  pillow 76
green weighted 149.7  mean 85.0  pillow 150
blue weighted 29.1  mean 85.0  pillow 29
```

The average gives all three primaries the same brightness, 85. The weighted formula says green is about twice as bright as red and five times as bright as blue, because the human eye is far more sensitive to green light, and it matches what Pillow produces (it rounds to a whole number). If the weights were equal, a green bar and a blue bar of equal "strength" would become equally gray, and a barcode printed in blue ink on green paper could collapse to a flat surface. Weighting keeps gray-level contrast close to what a person would see.

What this leaves out: the numbers in an 8-bit file are normally not proportional to light. The sRGB standard, which most 8-bit photos use, stores them through a curve, and CSS Color Level 4 gives its decoding rule: for a stored value c between 0 and 1, the linear light is c / 12.92 when c is at most 0.04045, otherwise ((c + 0.055) / 1.055) raised to the power 2.4.

```python
def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
print("sRGB 128 -> linear %.4f" % srgb_to_linear(128 / 255))   # 0.2159
```

A stored 128, halfway up the scale, corresponds to only about 22% of the light of a stored 255. That is the nonlinearity promised in 2.1.2: the "8 stops" count there was a simplification for exactly this reason. For reading barcodes it does not matter; for physically careful work such as blending or measuring light, the conversion matters, and the weighted gray formula applied to stored values is strictly a "luma" estimate, not true luminance.

## 2.1.3.3 Why "find the red pixels" fails on the dock

Now the FRAGILE sticker. In the office, the sticker's red is about (200, 30, 30). A first rule is natural: a pixel is sticker-red if R is high and G and B are low.

```python
def rgb_rule(px):
    r, g, b = px
    return r > 150 and g < 80 and b < 80

lit, shadow = (200, 30, 30), (100, 15, 15)
print(rgb_rule(lit), rgb_rule(shadow))      # True False
```

On the dock the same sticker sits in shadow that halves the light, so every channel halves, giving (100, 15, 15). It is the same sticker, with the same hue, and a person sees "dark red". But R is now 100, below the threshold of 150, so the rule fails. We could lower the threshold, but then dim gray-brown surfaces start to match. The trouble is that RGB mixes two different things in each channel: *which color* it is, and *how bright* it is. Shadow changes only the second, yet it moves all three numbers.

The fix is a color space that keeps them apart. **HSV** describes a pixel by three different quantities:

- **Hue (H)**: the position on the color wheel, red to yellow to green to cyan to blue to magenta and back to red.
- **Saturation (S)**: how far the color is from gray, from 0 (a gray) to 1 (a fully vivid color).
- **Value (V)**: how bright the pixel is, taken to be its largest channel.

Python's standard library converts for us. `colorsys.rgb_to_hsv` expects each channel scaled to 0 to 1 and returns hue as a fraction of the wheel, 0 to 1 (Pillow's own HSV mode scales hue to 0 to 255 instead).

```python
import colorsys

def hsv(px):
    return colorsys.rgb_to_hsv(*(v / 255 for v in px))

def hsv_rule(px, tol=0.05):
    h, s, v = hsv(px)
    return min(h, 1 - h) < tol and s > 0.5 and v > 0.15
```

The rule says: hue within `tol` of red, vivid enough, and not nearly black. The `min(h, 1 - h)` is explained below. Run the lit and shadowed sticker, plus three impostors:

```python
for name, px in [("lit", lit), ("shadow", shadow), ("pinkish", (200, 30, 60)),
                 ("orange", (220, 120, 20)), ("grey", (100, 100, 100))]:
    h, s, v = hsv(px)
    print("%-8s rgb_rule=%-5s hsv=(%.3f,%.2f,%.2f) hsv_rule=%s" %
          (name, rgb_rule(px), h, s, v, hsv_rule(px)))
```

```text
lit      rgb_rule=True  hsv=(0.000,0.85,0.78) hsv_rule=True
shadow   rgb_rule=False hsv=(0.000,0.85,0.39) hsv_rule=True
pinkish  rgb_rule=True  hsv=(0.971,0.85,0.78) hsv_rule=True
orange   rgb_rule=False hsv=(0.083,0.91,0.86) hsv_rule=False
grey     rgb_rule=False hsv=(0.000,0.00,0.39) hsv_rule=False
```

Compare the `lit` and `shadow` rows. Halving every channel left hue (0.000) and saturation (0.85) untouched and cut only value, from 0.78 to 0.39. That is the property we wanted. Both versions pass the HSV rule, the orange sticker is correctly rejected (its hue 0.083 is outside the 0.05 tolerance), and a gray pixel is rejected because its saturation is 0.

The `pinkish` row exposes a trap worth understanding. A slightly bluish red such as (200, 30, 60) has hue 0.971, near the *end* of the wheel, because the wheel is a circle and red sits at the seam where 0 and 1 meet. A rule that checks only `h < 0.05` rejects it even though it is only 0.029 away from pure red. The circular distance `min(h, 1 - h)` fixes that by measuring the shorter way around:

```python
print("naive hue<0.05 on pinkish:", hsv((200, 30, 60))[0] < 0.05)   # False
```

Any hue range that crosses the seam needs this care, and red is exactly the color most often searched for.

The V floor of 0.15 in the rule is not decoration. At very low brightness the channel values are only a few levels apart, and a tiny amount of noise can swing the hue. A dark red pixel (12, 3, 3) has hue 0.000, but if noise nudges the blue channel by three levels to (12, 3, 6) the hue jumps to 0.944, which the rule would reject. Hue is only as reliable as the numbers it is computed from, a direct consequence of the narrow-range problem from 2.1.2.

## 2.1.3.4 YCbCr: separating brightness for a different reason

HSV separates brightness so we can ignore it. **YCbCr** also separates it, but for a different purpose: compression. It stores a **luma** value Y (brightness) and two color-difference values, Cb (blue minus luma, roughly) and Cr (red minus luma, roughly). JPEG uses this layout. The JFIF specification gives the conversion from 8-bit RGB:

```python
def to_ycbcr(rgb):
    r, g, b = (float(v) for v in rgb)
    return (0.299 * r + 0.587 * g + 0.114 * b,
            -0.1687 * r - 0.3313 * g + 0.5 * b + 128,
            0.5 * r - 0.4187 * g - 0.0813 * b + 128)

for name, px in [("lit", lit), ("shadow", shadow)]:
    print(name, "ycbcr", tuple(round(v, 1) for v in to_ycbcr(px)),
          "pillow", Image.new("RGB", (1, 1), px).convert("YCbCr").getpixel((0, 0)))
```

```text
lit ycbcr (80.8, 99.3, 213.0) pillow (80, 99, 213)
shadow ycbcr (40.4, 113.7, 170.5) pillow (40, 113, 170)
```

Y is exactly the grayscale formula from 2.1.3.2, which is why a grayscale image is just the Y channel of a color one. The values agree with Pillow's conversion apart from Pillow dropping the fractions. Notice what shadow did here: Y halved (80.8 to 40.4), and Cb and Cr moved toward the neutral value 128 (213 to 170.5 for Cr). Unlike hue and saturation, the color-difference channels are not brightness-invariant, so YCbCr is the wrong tool for our shadow problem even though it also separates brightness out.

Its value is elsewhere. The eye notices detail in brightness far more than in color, so a compressor can keep Y at full resolution and store Cb and Cr more coarsely. That trick, chroma subsampling, belongs to [2.1.4](QA-2.1.4-image-formats-and-compression.md); for now the point is that the same three-number pixel can be re-expressed in different ways, each making a different job easy.

## 2.1.3.5 Which space for which job

| Space | What its numbers mean | Reach for it when |
|---|---|---|
| RGB | amounts of red, green, blue light | capturing, displaying, feeding most neural networks |
| Grayscale | one brightness number | color is irrelevant: barcodes, edges, corners |
| HSV | hue, saturation, value | selecting a color robustly under changing light |
| YCbCr | luma plus two color differences | compression, or working on brightness alone |

None of these is "more correct". Each is a re-labelling of the same colors, and the right one is the one in which your decision becomes a simple comparison.

## 2.1.3.6 The complete reference implementation

This script needs only the standard library and Pillow. It was run with Python 3.13.11 and Pillow 12.2.0, and the checks pass.

```python
import colorsys
from PIL import Image

def to_gray(rgb):
    r, g, b = (float(v) for v in rgb)
    return 0.299 * r + 0.587 * g + 0.114 * b

def to_ycbcr(rgb):
    r, g, b = (float(v) for v in rgb)
    return (0.299 * r + 0.587 * g + 0.114 * b,
            -0.1687 * r - 0.3313 * g + 0.5 * b + 128,
            0.5 * r - 0.4187 * g - 0.0813 * b + 128)

def hsv(px):
    return colorsys.rgb_to_hsv(*(v / 255 for v in px))

def hsv_rule(px, tol=0.05):
    h, s, v = hsv(px)
    return min(h, 1 - h) < tol and s > 0.5 and v > 0.15

def rgb_rule(px):
    r, g, b = px
    return r > 150 and g < 80 and b < 80

if __name__ == "__main__":
    lit, shadow = (200, 30, 30), (100, 15, 15)

    assert rgb_rule(lit) and not rgb_rule(shadow)             # RGB rule breaks in shadow
    assert hsv_rule(lit) and hsv_rule(shadow)                 # HSV rule survives
    assert hsv_rule((200, 30, 60))                            # red across the hue seam
    assert not hsv_rule((220, 120, 20)) and not hsv_rule((100, 100, 100))
    assert not hsv_rule((12, 3, 6))                           # dark pixel + noise: unreliable

    for px in [(255, 0, 0), (0, 255, 0), (0, 0, 255), lit, shadow]:
        pil = Image.new("RGB", (1, 1), px)
        assert abs(to_gray(px) - pil.convert("L").getpixel((0, 0))) <= 1
        got, want = to_ycbcr(px), pil.convert("YCbCr").getpixel((0, 0))
        assert all(abs(a - b) <= 1 for a, b in zip(got, want))
    print("all checks passed")
```

## 2.1.3.7 Try it yourself

1. What gray value does (30, 160, 30) become under the weighted formula, and what would the plain average give? Which is closer to how bright the pixel looks?
2. A green sticker (60, 200, 60) goes into shadow and every channel is halved. Predict what happens to its hue, saturation and value, then check with `hsv`.
3. The warehouse also wants orange "HANDLE WITH CARE" stickers, hue near 0.083. Write the rule, and say what else it might accept.

**Solutions.**

1. The weighted formula gives 0.299 x 30 + 0.587 x 160 + 0.114 x 30 = 8.97 + 93.92 + 3.42 = 106.3. The plain average is (30 + 160 + 30) / 3 = 73.3. Green dominates both the pixel and human brightness perception, so 106 is the more faithful number; the average underweights the channel the eye cares most about.
2. Halving gives (30, 100, 30). Hue stays 1/3 (about 0.333), saturation stays (200 - 60) / 200 = 0.70 because the ratio between channels is preserved, and value falls from 200/255 = 0.78 to 100/255 = 0.39. Scaling every channel by the same factor changes only V; this is why HSV tolerates shadow in a way RGB thresholds do not.
3. Use `abs(h - 0.083) < 0.03 and s > 0.5 and v > 0.15` (no circular distance is needed because orange is nowhere near the seam). Its weakness is that hue ranges overlap in practice: a yellowish-red or a brownish surface in dim light can fall in the same hue band, and at low V the hue is noisy, as the dark-red example showed. Test the rule on real dock photos and tune `tol` and the V floor from the false matches you see.

Color is not a fixed property of a pixel but a choice of coordinates: the same red can be three numbers that all move when the light changes, or one number that stays put. Pick the space in which your decision is a simple comparison, and shadows stop being your problem.

Next, [2.1.4 Image formats and compression basics](QA-2.1.4-image-formats-and-compression.md) asks how these pixels are stored in a file, and which of them can be thrown away without a person noticing.

## Sources

- Pillow, [Image.convert: ITU-R 601-2 luma transform](https://pillow.readthedocs.io/en/stable/reference/Image.html) and [Concepts: Modes](https://pillow.readthedocs.io/en/stable/handbook/concepts.html). Support the grayscale formula L = R x 299/1000 + G x 587/1000 + B x 114/1000, the YCbCr mode referring to the JPEG definition, and the scaled 0 to 255 hue range of Pillow's HSV mode.
- Eric Hamilton, [JPEG File Interchange Format, Version 1.02](https://www.w3.org/Graphics/JPEG/jfif3.pdf). Supports the RGB to YCbCr conversion equations and the note that file formats differ in sample order. This is the version published at w3.org.
- W3C, [CSS Color Module Level 4: sRGB](https://www.w3.org/TR/css-color-4/). Supports the sRGB transfer function that converts stored values to linear light.
- Python Software Foundation, [colorsys module](https://docs.python.org/3/library/colorsys.html). Supports `rgb_to_hsv` converting RGB coordinates to HSV; its documented example works on 0 to 1 values, as the code here does.

The sticker colors, the shadow factor of one half, the tolerance of 0.05 and the V floor of 0.15 are illustrative numbers for this scenario, not measurements from real stickers.

Verified on: 2026-12-10
