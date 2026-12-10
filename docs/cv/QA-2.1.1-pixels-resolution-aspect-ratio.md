# 2.1.1 Pixels, Resolution, Aspect Ratio

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.1 Digital Image Representation.

A warehouse photographs every parcel label with a phone and shows a 640x640 thumbnail on a dashboard. Two things go wrong in the first week. Round stickers on the parcels look like eggs, and the barcode, which scans fine in the original photo, will not scan from the thumbnail. A third bug turns up in the "crop the label" step: the crop is the right size but shows the wrong part of the parcel.

All three problems come from the same gap. We have been treating a photo as a picture, and a program has to treat it as data. This page builds that data view from a four-row strip of numbers, and the three bugs fall out of it one at a time.

## 2.1.1.1 A picture as a grid of numbers

Start smaller than a photo. Here is a pretend barcode, eight stripes wide, where 0 is black and 255 is white:

```python
import numpy as np

bars = np.array([0, 255, 0, 0, 255, 0, 255, 255], dtype=np.uint8)
strip = np.tile(bars, (4, 1))        # repeat the row 4 times
print("strip.shape:", strip.shape)
print("strip[0, 3]:", strip[0, 3], " strip[2, 4]:", strip[2, 4])
print("row 0:", strip[0], " column 4:", strip[:, 4])
```

`np.array(..., dtype=np.uint8)` stores each number in one byte, an unsigned 8-bit integer that can hold 0 to 255. That is the usual range for a grayscale image, and [2.1.2](QA-2.1.2-bit-depth-and-dynamic-range.md) explains why. `np.tile(bars, (4, 1))` stacks four copies of the row on top of each other, because a real barcode looks identical from the top edge to the bottom edge.

Output:

```text
strip.shape: (4, 8)
strip[0, 3]: 0  strip[2, 4]: 255
row 0: [  0 255   0   0 255   0 255 255]  column 4: [255 255 255 255]
```

This array *is* an image. Each cell is a **pixel**, short for picture element: one number (here) recording how bright the scene was at one tiny spot. The image is nothing more than the grid of those numbers.

Read the shape carefully. NumPy's `shape` lists the size of each axis, and for a matrix of n rows and m columns it is `(n, m)`. So `(4, 8)` means 4 rows and 8 columns: the image is 8 pixels *wide* and 4 pixels *tall*. Height comes first, width second. Indexing follows the same order: `strip[2, 4]` means row 2, column 4, so it moves down first and then right. Row 0 is the top row, and the origin is the top-left corner.

A scanner reading this barcode walks along a row, which is why `strip[0]` shows the bar pattern. A fixed column such as `strip[:, 4]` is constant, because moving down never crosses a bar. That fits what we know about the picture and gives us a way to check an indexing bug: if values change in a direction where the scene shouldn't change, rows and columns are probably swapped.

A color photo adds a third axis. A phone photo that is 4032 pixels wide and 3024 pixels tall, with red, green and blue values per pixel, has shape `(3024, 4032, 3)`. The last axis holds the **channels**, the separate numbers recorded per pixel. Chapter 2.1.3 covers what the channels mean; for now they are just a third dimension.

## 2.1.1.2 What "resolution" means (three things at once)

The phone photo is 4032 by 3024. People call that its resolution, but the word covers three related and easily confused quantities:

| Term | What it counts | Example |
|---|---|---|
| Pixel dimensions | pixels across x pixels down | 4032 x 3024 |
| Megapixels | total pixels, in millions | 12.19 MP |
| Pixel density (PPI or "pixels per cm") | pixels per unit of *physical* length | depends on the scene |

The first two describe the file. The third describes how finely the file samples something real, and it is the one that decides whether the barcode survives. Suppose the 10 cm wide label fills 3000 of the 4032 columns, and the narrowest bar in the barcode is 0.33 mm wide (an assumed value for this example; real barcode specifications vary).

```python
W, H = 4032, 3024
print("megapixels: %.2f" % (W * H / 1e6))
px_per_cm = 3000 / 10                    # 3000 px cover 10 cm
bar_px = 0.033 * px_per_cm               # 0.33 mm = 0.033 cm
scale = 640 / W
print("bar width full: %.1f px, at 640 wide: %.2f px" % (bar_px, bar_px * scale))
```

```text
megapixels: 12.19
bar width full: 9.9 px, at 640 wide: 1.57 px
```

In the original, the narrowest bar is almost 10 pixels wide, so there is plenty of room to see where one bar ends and the next begins. Shrinking the photo to 640 columns multiplies every length by 640/4032 = 0.1587. The bar is now about 1.6 pixels wide, below the roughly two pixels per bar that guarantees a cleanly dark or light pixel wherever the bar falls. That is the first bug explained: the thumbnail did not lose information because of a flaw in the code. It lost margin because the number of pixels per bar fell below what the bar pattern needs. [2.1.5](QA-2.1.5-sampling-and-quantization.md) turns that rough rule into the sampling idea.

Two practical consequences follow. First, the pixel count of an image says nothing about physical detail until you know what the pixels cover: the same 12 MP phone sees finer detail on a label held close than on a pallet photographed from across the room. Second, downscaling is a one-way door. Once the bar is 1.6 pixels wide, no later step can recover the original 9.9.

## 2.1.1.3 Aspect ratio and the squashed circle

The **aspect ratio** is width divided by height, often written as a ratio such as 4:3. For the phone photo, 4032 / 3024 = 1.333, which is 4:3. The dashboard thumbnail is 640 x 640, a ratio of 1:1.

Forcing a 4:3 image into a 1:1 box shows the problem. Each axis has its own scale factor:

```python
print("sx=%.4f sy=%.4f stretch=%.3f" % (640 / W, 640 / H, (640 / H) / (640 / W)))
```

```text
sx=0.1587 sy=0.2116 stretch=1.333
```

Horizontally every length is multiplied by 0.1587 and vertically by 0.2116, so everything becomes 1.333 times taller relative to its width. A round sticker becomes an egg that is a third too tall. That is the second bug, and nothing is "wrong" with the resize call: it did exactly what it was asked, which was to produce 640 x 640 pixels.

There are three honest ways out, and each gives something up:

- **Stretch** keeps all the content and distorts the shapes.
- **Crop** keeps the shapes and discards the edges of the photo (possibly the label).
- **Letterbox** keeps the shapes and all the content, shrinks the image to fit inside the box, and fills the leftover space with a neutral color. It pays with unused pixels.

To letterbox we first need the size that fits. Pick one scale factor for both axes, and make it the smaller of the two so that neither side overflows:

```python
def fit_within(w, h, box_w, box_h):
    scale = min(box_w / w, box_h / h)
    return round(w * scale), round(h * scale)

print("fit_within:", fit_within(4032, 3024, 640, 640))
```

For our photo the width scale is 640/4032 = 0.1587 and the height scale is 640/3024 = 0.2116. The minimum is 0.1587, so the width becomes 640 and the height 3024 x 0.1587 = 480.

```text
fit_within: (640, 480)
```

The image fits across the whole box width but leaves 640 - 480 = 160 rows unused. Splitting that evenly puts 80 rows of padding above and 80 below. Now the full function, using Pillow (`PIL`, the standard Python imaging library), where `Image.new` creates a blank canvas and `paste` places one image onto another at a (left, top) position:

```python
from PIL import Image

def letterbox(img, size, fill=114):
    box_w, box_h = size
    new_w, new_h = fit_within(*img.size, box_w, box_h)
    resized = img.resize((new_w, new_h))
    canvas = Image.new("RGB", (box_w, box_h), (fill,) * 3)
    left, top = (box_w - new_w) // 2, (box_h - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas, left, top, new_w / img.width
```

The function returns more than the picture. The `left`, `top` and scale values record exactly how the original was moved and shrunk, and without them nothing downstream could point back at the original. We will need them in a moment. The gray `fill=114` is an arbitrary mid-tone; any value works as long as downstream code is not confused by it.

To check that the whole idea works, build a stand-in photo containing a perfect 1000-pixel circle and measure the circle's bounding box after each approach. The measurement uses `np.where`, which returns the row and column positions of every pixel that is darker than 50:

```python
from PIL import ImageDraw

photo = Image.new("RGB", (4032, 3024), "white")
ImageDraw.Draw(photo).ellipse((1516, 1012, 2516, 2012), fill="black")

def dark_bbox_size(img):
    a = np.asarray(img.convert("L"))
    rows, cols = np.where(a < 50)
    return cols.max() - cols.min() + 1, rows.max() - rows.min() + 1

stretched = photo.resize((640, 640))
boxed, left, top, s = letterbox(photo, (640, 640))
sw, sh = dark_bbox_size(stretched)
bw, bh = dark_bbox_size(boxed)
print("stretched circle: %dx%d ratio %.2f" % (sw, sh, sh / sw))
print("letterboxed circle: %dx%d ratio %.2f" % (bw, bh, bh / bw))
print("letterbox offsets:", left, top, "scale %.4f" % s)
```

```text
stretched circle: 158x211 ratio 1.34
letterboxed circle: 158x158 ratio 1.00
letterbox offsets: 0 80 scale 0.1587
```

The stretched circle is 158 wide and 211 tall, an egg with ratio 1.34 (the small gap from 1.333 is rounding at the edges). The letterboxed circle stays round at 158 x 158, and the offsets (0, 80) match the arithmetic above. This is a synthetic photo, so the result shows that the mechanism behaves as derived, not how real labels will look.

Letterboxing creates a new obligation. If a detector runs on the 640 x 640 canvas and reports a box at (240, 160) to (400, 320), those numbers live in canvas coordinates. To crop the original photo you must undo the shift and the shrink, in that order:

```python
cx0, cy0, cx1, cy1 = 240, 160, 400, 320
orig = [round((cx0 - left) / s), round((cy0 - top) / s),
        round((cx1 - left) / s), round((cy1 - top) / s)]
print("original coords:", orig)      # [1512, 504, 2520, 1512]
```

The x values only need dividing by the scale, because `left` is 0. The y values first have the 80-pixel padding subtracted, then are divided by 0.1587: (160 - 80) / 0.1587 = 504. Skipping the subtraction would shift every crop by 80 / 0.1587 = 504 pixels. That is a sizeable error, and it is the classic cause of "the crop is the right size but in the wrong place".

## 2.1.1.4 The coordinate-order trap

The third bug is subtler. Different libraries describe the same rectangle in different orders:

- NumPy arrays report `shape` as (rows, columns), meaning (height, width).
- Pillow's `Image.size` is (width, height), and `Image.crop` takes a `(left, upper, right, lower)` box.

Mixing them is silent. Crop the same region both ways:

```python
x0, y0, x1, y1 = 100, 200, 600, 500
a = np.asarray(photo)
print("PIL crop size:", photo.crop((x0, y0, x1, y1)).size)
print("right numpy slice:", a[y0:y1, x0:x1].shape)
print("swapped numpy slice:", a[x0:x1, y0:y1].shape)
```

```text
PIL crop size: (500, 300)
right numpy slice: (300, 500, 3)
swapped numpy slice: (500, 300, 3)
```

The region is 500 pixels wide and 300 pixels tall. Pillow reports `(500, 300)` as (width, height). NumPy reports the correct slice as `(300, 500, 3)`: 300 rows, then 500 columns. The swapped slice `a[x0:x1, y0:y1]` raises no error and returns an array that looks plausible, but it is a different region, 500 rows tall and 300 columns wide, taken from the wrong place. An error only appears if the swapped indices run off the end of an axis, which is why this bug often passes tests on small or square images and fails on real ones.

A cheap defense is to name things. Keep boxes as `(x0, y0, x1, y1)` everywhere, and convert only at the library boundary where the slicing happens: `a[y0:y1, x0:x1]` has the `y` index first, so the order flip occurs in exactly one visible place.

## 2.1.1.5 The complete reference implementation

The pieces above, in one script. It needs `numpy` and `Pillow` only; the outputs shown on this page came from running it with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0.

```python
import numpy as np
from PIL import Image, ImageDraw

def fit_within(w, h, box_w, box_h):
    scale = min(box_w / w, box_h / h)
    return round(w * scale), round(h * scale)

def letterbox(img, size, fill=114):
    box_w, box_h = size
    new_w, new_h = fit_within(*img.size, box_w, box_h)
    resized = img.resize((new_w, new_h))
    canvas = Image.new("RGB", (box_w, box_h), (fill,) * 3)
    left, top = (box_w - new_w) // 2, (box_h - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas, left, top, new_w / img.width

def to_original(box, left, top, scale):
    x0, y0, x1, y1 = box
    return [round((x0 - left) / scale), round((y0 - top) / scale),
            round((x1 - left) / scale), round((y1 - top) / scale)]

def dark_bbox_size(img):
    a = np.asarray(img.convert("L"))
    rows, cols = np.where(a < 50)
    return cols.max() - cols.min() + 1, rows.max() - rows.min() + 1

if __name__ == "__main__":
    photo = Image.new("RGB", (4032, 3024), "white")
    ImageDraw.Draw(photo).ellipse((1516, 1012, 2516, 2012), fill="black")

    assert fit_within(4032, 3024, 640, 640) == (640, 480)

    sw, sh = dark_bbox_size(photo.resize((640, 640)))
    assert abs(sh / sw - 4 / 3) < 0.02            # stretch distorts

    boxed, left, top, s = letterbox(photo, (640, 640))
    bw, bh = dark_bbox_size(boxed)
    assert abs(bh / bw - 1) < 0.02                # letterbox keeps the circle round
    assert (left, top) == (0, 80)

    assert to_original((240, 160, 400, 320), left, top, s) == [1512, 504, 2520, 1512]

    a = np.asarray(photo)
    assert a[200:500, 100:600].shape[:2] == (300, 500)   # y first, then x
    assert photo.crop((100, 200, 600, 500)).size == (500, 300)
    print("all checks passed")
```

The asserts are the check: each one fails if the corresponding step is changed, for example if the `top` subtraction is removed from `to_original`. This script was run with those versions and printed `all checks passed`; the earlier snippets produced the outputs shown above. The circle is synthetic, so the checks do not test real photographs.

## 2.1.1.6 Try it yourself

1. A 1920 x 1080 frame (16:9) is letterboxed into a 640 x 640 square. What are `new_w`, `new_h`, `left` and `top`? What fraction of the canvas rows is padding?
2. A detector on that canvas reports the box (100, 250, 300, 350). What are its coordinates in the original 1920 x 1080 frame?
3. Change `fit_within` to use `max` instead of `min`. What happens to the photo, and which of the three options (stretch, crop, letterbox) has it turned into?

**Solutions.**

1. The width scale is 640/1920 = 0.3333 and the height scale is 640/1080 = 0.5926. The minimum is 0.3333, so `new_w` = 640 and `new_h` = 1080 x 0.3333 = 360. The leftover is 640 - 360 = 280 rows, so `top` = 140 and `left` = 0. Padding is 280/640 = 43.75% of the canvas rows. The smaller scale is the one that keeps both sides inside the box; the wide image is limited by its width.
2. The scale is 1/3 and the offsets are (0, 140). x0 = 100 / 0.3333 = 300 and x1 = 300 / 0.3333 = 900. y0 = (250 - 140) / 0.3333 = 330 and y1 = (350 - 140) / 0.3333 = 630. The original box is (300, 330, 900, 630). Check: it is 600 wide and 300 tall, which is the canvas box's 200 x 100 multiplied by 3.
3. With `max` the scale is 0.5926 and the resized image is 1138 x 640, wider than the 640-pixel box. Pasting it onto the canvas clips the sides. Aspect ratio is kept, but content is lost at the left and right edges, so this is a center crop in effect (the offsets would be negative, so `paste` clips them). The same one-line difference separates fitting from filling.

Shrinking a photo is a decision about what to keep: shapes, content, or the fine detail that makes a barcode readable. Every resize should be accompanied by the numbers (offset and scale) needed to map results back, because the bug that shows up weeks later is almost always a coordinate that was never converted.

Next, [2.1.2 Bit depth and dynamic range](QA-2.1.2-bit-depth-and-dynamic-range.md) asks why each pixel was a number from 0 to 255, and what happens in dim light when the real scene needs more range than that.

## Sources

- NumPy, [Quickstart: The Basics (ndarray.shape)](https://numpy.org/doc/stable/user/quickstart.html). Supports that `shape` lists each axis size and is `(n, m)` for n rows and m columns.
- NumPy, [numpy.ndarray.shape](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.shape.html). Supports the definition of `shape` as the tuple of array dimensions.
- Pillow, [Image module: Image.size, Image.crop, Image.thumbnail](https://pillow.readthedocs.io/en/stable/reference/Image.html). Supports `size` being `(width, height)` in pixels and `crop` taking a `(left, upper, right, lower)` box. Checked against the stable docs, with Pillow 12.2.0 installed locally.

The barcode module width (0.33 mm), the 10 cm label spanning 3000 pixels, and the 1000-pixel circle are illustrative numbers chosen for this scenario, not measurements or standards. The two-pixels-per-bar figure is derived in 2.1.5, with its assumptions.

Verified on: 2026-12-10
