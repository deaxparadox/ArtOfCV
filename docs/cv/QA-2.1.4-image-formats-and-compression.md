# 2.1.4 Image Formats and Compression Basics (Lossy vs. Lossless)

Part of [Chapter 2](QA-2.0-image-fundamentals-and-classical-cv.md), section 2.1 Digital Image Representation. It continues the parcel-label scenario from [2.1.3](QA-2.1.3-color-spaces.md).

The warehouse now handles about 2,000 parcels a day, and every parcel gets a photo. A 12-megapixel color photo held as raw numbers is 4032 x 3024 x 3 = 36,578,304 bytes, roughly 36.6 MB. Two thousand of them is about 73 GB a day (the parcel count is an assumption for this scenario). The dock's upload link chokes, the storage bill climbs, and someone proposes the obvious cure: "just save them as JPEG".

Two worries follow. Will squeezing the files destroy the barcode and the red sticker we worked so hard to read? And since the machine-learning team also wants to store pixel-exact label masks, will the same cure destroy those? The answer depends on a distinction that sounds like jargon and is really a question about what a format is allowed to throw away.

## 2.1.4.1 Where compression finds its savings

A file format is a recipe for turning the pixel grid into bytes and back. The raw recipe, "write every number", spends the same bytes on a blank white wall as on a busy crowd. Compression looks for a cheaper description.

The simplest idea is to describe repetition. One row of our barcode at 10 pixels per bar is ten 0s, then ten 255s, then twenty 0s and so on. Instead of listing 40 numbers, record pairs of (value, how many times): (0, 10), (255, 10), (0, 20). This is run-length encoding. The format used by PNG, deflate, is a more powerful relative of the same instinct: it replaces any repeated stretch of bytes with a short pointer back to its earlier occurrence (the LZ77 family, according to the PNG specification). PNG also applies a *filter* first, whose job, in the specification's words, is to improve compression: it rewrites each row as differences from neighboring pixels, so smooth areas become long runs of near-zero values that deflate handles well.

None of this changes a single pixel. A scheme where the decoder gets back exactly what the encoder was given is **lossless**. We can test that directly with a synthetic label (1200 x 800, with the barcode, a red strip and a lighting gradient, plus sensor noise of spread 3 levels; the full script is in 2.1.4.7):

```python
img = make_label()
png = save(img, format="PNG")
assert (np.asarray(load(png)) == np.asarray(img)).all()          # lossless
clean_png = save(make_label(noise=0), format="PNG")
print("PNG noisy:", len(png), " PNG noise-free:", len(clean_png))
```

Here `save` writes an image into memory (`io.BytesIO`) in a chosen format and returns the bytes, and `load` reads them back, so we measure sizes without touching the disk.

```text
raw bytes: 2880000
PNG noisy: 1511891  PNG noise-free: 4892
```

The same picture without noise shrinks to 4,892 bytes, about 590 times smaller than raw. With noise it is still 1,511,891 bytes, barely half of raw. The reason is that noise is random, so there are no repeats and no smooth stretches to describe. Lossless compression cannot beat the randomness in the data, and real photographs from a phone sensor carry plenty of it. That is why even a pixel-exact format may save you only a factor of two on photos.

## 2.1.4.2 Lossy: spending accuracy where nobody looks

To get a factor of 50 or more on photos, a format must be allowed to return something *close to* the original. That is **lossy** compression, and JPEG is the standard example. The ITU-T T.81 specification describes JPEG's lossy processes as built on the discrete cosine transform (DCT), "allowing substantial compression ... while producing a reconstructed image with high visual fidelity".

The pipeline can be followed on a whiteboard:

```text
  RGB pixels
     |
     v   (2.1.3) split brightness from color
  YCbCr
     |
     v   keep Y sharp, store Cb, Cr coarser
  chroma subsampling
     |
     v   cut into 8x8 blocks of numbers
  DCT per block: smooth pattern + finer detail
     |
     v   round the fine-detail numbers hard
  quantization       <-- the step that loses data
     |
     v   pack the remaining numbers compactly
  entropy coding (lossless)
```

Each stage answers a question the previous one raised. Brightness carries the detail the eye cares about, so separate it from color (2.1.3). Each 8 x 8 block is then re-expressed by the DCT as a mixture of smooth to rapidly-alternating patterns, with one number saying how much of each is present. Natural images put most of their energy in the smooth patterns, so the fine-pattern numbers are small and can be rounded to a coarse grid without much visible change. That rounding, **quantization**, is where information is thrown away. The `quality` setting controls how coarse the grid is (in Pillow, a scale from 0 to 95 with default 75, where values above 95 are discouraged because they give large files for little gain).

Now measure what it costs on our label:

```python
for q in (95, 75, 30, 10):
    jpg = save(img, format="JPEG", quality=q)
    back = load(jpg)
    print("JPEG q=%d: %d bytes (%.1fx smaller) mean/max err %.2f/%d bars %d/64" %
          (q, len(jpg), raw / len(jpg), *err(img, back), bars_ok(back)))
```

`err` is the mean and maximum absolute difference per sample between original and decoded, and `bars_ok` samples the decoded image at the centre of each of the 64 bars and counts how many it classifies correctly.

```text
JPEG q=95: 223334 bytes (12.9x smaller) mean/max err 2.35/55 bars 64/64
JPEG q=75: 50573 bytes (56.9x smaller) mean/max err 2.48/55 bars 64/64
JPEG q=30: 31527 bytes (91.4x smaller) mean/max err 2.78/108 bars 64/64
JPEG q=10: 25550 bytes (112.7x smaller) mean/max err 4.30/115 bars 64/64
```

Read these in three steps. First, the savings: at the default quality 75 the file is about 57 times smaller than raw and 30 times smaller than the lossless PNG. Second, the error: the *average* error is only 2 to 4 levels out of 255, and much of that is JPEG smoothing away the sensor noise we added, since the encoder is happy to discard random fine detail. The *maximum* error of 55 to 115 sits at the sharp bar edges, because a hard black-to-white step is exactly the kind of fine pattern that quantization damages. Third, the barcode check is the surprise: all 64 bars are still classified correctly even at quality 10. Repeating the run with 3-pixel, 2-pixel and 1-pixel bars (a quick experiment outside the script) also gave 64 of 64 at qualities 75 and 10.

That result corrects a natural assumption. JPEG is not what broke the dock barcodes in 2.1.1 and 2.1.2: shrinking the photo and dim light did. Be careful about what the experiment does *not* show, though. `bars_ok` samples at bar centres whose positions it already knows, which is easier than a real reader's job of finding the edges, and the image is synthetic. Treat it as evidence that moderate JPEG settings leave strong contrast intact, not as a certificate for your barcodes.

## 2.1.4.3 Chroma subsampling: the sticker that fades

The pipeline stored Cb and Cr more coarsely than Y. The usual labels are 4:4:4 (no reduction) and 4:2:0 (color stored at half resolution in both directions). Eyes forgive that on photographs. Thin colored features are a different matter, and our sticker has thin red text. Test the harshest case, a one-pixel red line on white:

```python
line = np.full((60, 60, 3), 255, np.uint8)
line[:, 30] = (200, 30, 30)
for ss, name in ((0, "4:4:4"), (2, "4:2:0")):
    data = save(Image.fromarray(line), format="JPEG", quality=90, subsampling=ss)
    back = np.asarray(load(data))
    print(name, "line pixel", back[30, 30], "neighbour", back[30, 31], "bytes", len(data))
```

Pillow's `subsampling` option accepts 0 for 4:4:4 and 2 for 4:2:0; if it is left out, the choice is made by the underlying JPEG library, so state it explicitly when it matters.

```text
4:4:4 line pixel [200  30  31] neighbour [254 255 253] bytes 1052
4:2:0 line pixel [127  62  60] neighbour [255 236 234] bytes 885
```

With 4:4:4 the line comes back as (200, 30, 31), essentially the original. With 4:2:0 the color of the line has been averaged with its white neighbors: the line pixel is now a washed-out (127, 62, 60) and the pixel beside it picked up a pink tint. Our HSV rule from 2.1.3 needs saturation above 0.5; (127, 62, 60) has (127 - 60) / 127 = 0.53, close to failing. The file got only about 16% smaller (885 versus 1052 bytes), a poor trade for the damage on this image. For photographs of natural scenes, 4:2:0 is a good deal; for thin colored marks it can be a bad one.

## 2.1.4.4 Saving again and again

Pipelines re-save images: crop, annotate, upload, download. Each save through a lossy codec quantizes again. To measure the accumulation, crop one pixel off the top-left corner before each re-save at quality 75 (which shifts the 8 x 8 block grid relative to the content) and compare with the original cropped by the same amount:

```python
cur = img
for n in range(1, 11):
    cur = load(save(cur.crop((1, 1, cur.width, cur.height)), format="JPEG", quality=75))
    if n in (1, 5, 10):
        print("generation %d: err vs cropped original %.2f" % (n, err(img.crop((n, n, W, H)), cur)[0]))
```

```text
generation 1: err vs cropped original 2.55
generation 5: err vs cropped original 2.79
generation 10: err vs cropped original 3.01
```

The mean error creeps from 2.55 to 3.01 over ten generations: real but modest at quality 75. The lesson is practical rather than dramatic. Keep an original, produce thumbnails from it once, and never use a JPEG as the master for further edits. Resizing between saves, as in 2.1.1, adds its own blur on top, which is a separate effect from this test.

## 2.1.4.5 The label masks: where lossy is simply wrong

The ML team's masks store a class number per pixel (0 background, 1 parcel, 2 label). Those numbers are identities, not brightnesses, and rounding one to its neighbor is a different class. Test it:

```python
mask = np.tile(np.array([0, 1, 2, 1], np.uint8), (64, 16))      # class ids 0..2
mjpg = np.asarray(load(save(Image.fromarray(mask), format="JPEG", quality=75), "L"))
print("mask ids changed by JPEG:", int((mjpg != mask).sum()), "of", mask.size)
mpng = np.asarray(load(save(Image.fromarray(mask), format="PNG"), "L"))
assert (mpng == mask).all()
```

```text
mask ids changed by JPEG: 2048 of 4096
```

Half of the 4,096 pixel labels came back different, and PNG returned all of them exactly. The values 0, 1 and 2 differ by only one or two levels out of 255, so a lossy codec treats them as nearly the same brightness. The rule follows from this: **if the pixel's number is data rather than appearance, use a lossless format.** That covers masks, depth maps, medical or scientific measurements, and anything you will later compare to exact values.

## 2.1.4.6 One more trap: the photo that is secretly rotated

Phones often store the sensor's image as captured and add an EXIF `Orientation` tag saying how to rotate it for display. EXIF is metadata that cameras write alongside the pixels. Pillow does not rotate for you when it opens the file, so `size` reports the stored orientation:

```python
im = Image.new("RGB", (400, 300), "white")
ex = im.getexif()
ex[0x0112] = 6                       # Orientation tag; 6 means rotate for display
r = Image.open(io.BytesIO(save(im, format="JPEG", exif=ex)))
print("stored size", r.size, "orientation", r.getexif().get(0x0112),
      "after exif_transpose", ImageOps.exif_transpose(r).size)
```

```text
stored size (400, 300) orientation 6 after exif_transpose (300, 400)
```

The pixels are 400 wide by 300 tall, but a viewer honoring the tag shows 300 wide by 400 tall. `ImageOps.exif_transpose` rotates the pixels according to the tag and removes it. Every width/height and aspect ratio decision from 2.1.1 silently assumes you looked at the same orientation the user did, so apply `exif_transpose` right after loading user photos. (Tag value 6 is used here as an example; Pillow documents the transform for any orientation other than 1.)

## 2.1.4.7 Choosing a format

| Need | Format family | Why |
|---|---|---|
| Camera photos for people and the dashboard | JPEG (lossy) | 50x or more smaller; errors are hard to see |
| Cropped label images you may decode or analyze later | PNG (lossless) | exact pixels, and flat areas compress well |
| Class masks, depth, measurements | PNG (lossless) | pixel values are data, not appearance |
| Master copy you may re-edit | lossless, or the original file | avoids generation loss |

The reference script, for convenience, ran start to finish with Python 3.13.11, NumPy 2.3.5 and Pillow 12.2.0 and printed `all checks passed`. It needs only those two libraries.

```python
import io
import numpy as np
from PIL import Image, ImageOps

W, H = 1200, 800
PATTERN = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0] * 4)   # 64 bars
X0, Y0 = 100, 100

def make_label(bar=10, noise=3.0, seed=0):
    rng = np.random.default_rng(seed)
    xx = np.arange(W)[None, :]
    light = np.repeat(215 + 25 * xx / W, H, axis=0)           # lighting gradient
    img = np.stack([light, light, light], -1)
    for i, p in enumerate(PATTERN):
        if p:
            img[Y0:Y0 + 300, X0 + i * bar:X0 + (i + 1) * bar] = 20   # black bars
    img[500:540, 100:500] = (200, 30, 30)                      # red sticker strip
    img += rng.normal(0, noise, img.shape)                     # sensor noise
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))

def save(img, **kw):
    buf = io.BytesIO()
    img.save(buf, **kw)
    return buf.getvalue()

def load(data, mode="RGB"):
    return Image.open(io.BytesIO(data)).convert(mode)

def err(a, b):
    d = np.abs(np.asarray(a).astype(int) - np.asarray(b).astype(int))
    return d.mean(), d.max()

def bars_ok(img, bar=10):
    row = np.asarray(img.convert("L"))[Y0 + 150]
    centres = (X0 + (np.arange(len(PATTERN)) + 0.5) * bar).astype(int)
    return int(((row[centres] < 128).astype(int) == PATTERN).sum())

if __name__ == "__main__":
    raw = W * H * 3
    print("raw bytes:", raw, " one 12 MP photo:", 4032 * 3024 * 3)

    img = make_label()
    png = save(img, format="PNG")
    assert (np.asarray(load(png)) == np.asarray(img)).all()          # lossless
    clean_png = save(make_label(noise=0), format="PNG")
    print("PNG noisy:", len(png), " PNG noise-free:", len(clean_png))

    for q in (95, 75, 30, 10):
        jpg = save(img, format="JPEG", quality=q)
        back = load(jpg)
        print("JPEG q=%d: %d bytes (%.1fx smaller) mean/max err %.2f/%d bars %d/64" %
              (q, len(jpg), raw / len(jpg), *err(img, back), bars_ok(back)))

    cur = img                                                       # re-save after 1-px crop
    for n in range(1, 11):
        cur = load(save(cur.crop((1, 1, cur.width, cur.height)), format="JPEG", quality=75))
        if n in (1, 5, 10):
            print("generation %d: err vs cropped original %.2f" % (n, err(img.crop((n, n, W, H)), cur)[0]))

    line = np.full((60, 60, 3), 255, np.uint8)
    line[:, 30] = (200, 30, 30)                                      # 1-px red line
    for ss, name in ((0, "4:4:4"), (2, "4:2:0")):
        data = save(Image.fromarray(line), format="JPEG", quality=90, subsampling=ss)
        back = np.asarray(load(data))
        print(name, "line pixel", back[30, 30], "neighbour", back[30, 31], "bytes", len(data))

    mask = np.tile(np.array([0, 1, 2, 1], np.uint8), (64, 16))      # class ids 0..2
    mjpg = np.asarray(load(save(Image.fromarray(mask), format="JPEG", quality=75), "L"))
    print("mask ids changed by JPEG:", int((mjpg != mask).sum()), "of", mask.size)
    mpng = np.asarray(load(save(Image.fromarray(mask), format="PNG"), "L"))
    assert (mpng == mask).all()

    im = Image.new("RGB", (400, 300), "white")
    ex = im.getexif()
    ex[0x0112] = 6                                                   # Orientation: rotate 90
    r = Image.open(io.BytesIO(save(im, format="JPEG", exif=ex)))
    print("stored size", r.size, "orientation", r.getexif().get(0x0112),
          "after exif_transpose", ImageOps.exif_transpose(r).size)

    # checks
    assert len(png) < raw and len(clean_png) < len(png) / 20
    assert len(save(img, format="JPEG", quality=75)) < len(png) / 10
    assert bars_ok(load(save(img, format="JPEG", quality=10))) == 64
    assert (mjpg != mask).any()
    assert r.size == (400, 300) and ImageOps.exif_transpose(r).size == (300, 400)
    print("all checks passed")
```

The output of this exact script is the one shown in the sections above, except for the 1-, 2- and 3-pixel bar experiment mentioned in 2.1.4.2, which was run separately by changing the `bar` argument and is not in the script. The checks guard the lossless round trip, the size ordering, the barcode read, the mask corruption and the EXIF behavior.

## 2.1.4.8 Try it yourself

1. A grayscale 4000 x 3000 image at 8 bits per pixel is saved raw. How many bytes? If a lossy encoder reaches 40:1, how many bytes remain?
2. The mask experiment saved with quality 75. Predict whether quality 95 would make the masks safe, then say what you would check to be sure.
3. Someone stores the master photo as JPEG at quality 75 and generates a 640-pixel thumbnail from it each time the dashboard layout changes. Over a year it is regenerated 12 times. Is generation loss the main risk here? What would you change?

**Solutions.**

1. 4000 x 3000 x 1 = 12,000,000 bytes. At 40:1 that is 300,000 bytes, about 0.3 MB. The color photo in the scenario is three times larger raw because it has three channels.
2. Quality 95 lowers the error but does not guarantee zero. A lossy format may still change some values, and a single changed class id is a wrong label. Test it: compare `(decoded != mask).sum()` at quality 95. If it is not exactly zero, the format is unsafe for masks regardless of how rare the errors are, so the correct fix is PNG, not a higher setting.
3. Not mainly. The thumbnails are generated from the *same* stored master each time, not from each other, so loss does not stack; each thumbnail pays one resize plus its own save. The risk is that the master itself is already lossy. Keep the camera original (or a lossless copy) as the master and produce JPEG thumbnails from it on demand.

Choosing a format is deciding what you are willing to forget: lossless forgets nothing and pays in bytes, lossy forgets what a viewer will not miss and pays when a machine cares about exactly that detail. Decide by asking whether the number in the pixel is appearance or data.

Next, [2.1.5 Sampling and quantization](QA-2.1.5-sampling-and-quantization.md) goes back to the moment of capture and asks how fine the grid and the brightness scale must be to hold a scene at all, including the "bar under two pixels" rule of thumb from 2.1.1.

## Sources

- W3C, [Portable Network Graphics (PNG) Specification, Third Edition](https://www.w3.org/TR/png-3/). Supports PNG as a lossless format, the use of deflate (LZ77 family) and the purpose of its filtering step.
- ITU-T, [Recommendation T.81: Digital compression and coding of continuous-tone still images (JPEG)](https://www.w3.org/Graphics/JPEG/itu-t81.pdf). Supports the lossy/lossless classes, the DCT-based lossy processes, the 8 x 8 blocks of samples (its "data unit" definition) and quantization of DCT coefficients. The pipeline diagram simplifies the standard's full set of modes.
- Pillow, [Image file formats: JPEG and PNG saving options](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html) and [ImageOps.exif_transpose](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html). Support the `quality` scale (0 to 95, default 75), the `subsampling` options and default behavior, and `exif_transpose`.
- Eric Hamilton, [JPEG File Interchange Format, Version 1.02](https://www.w3.org/Graphics/JPEG/jfif3.pdf). Supports YCbCr as JPEG's color representation (see also 2.1.3).

The 2,000 parcels a day, the synthetic label, its noise level and the mask layout are illustrative. Sizes and errors are measured on that synthetic image with the versions named above; other images, encoders or library versions will give different numbers.

Verified on: 2026-12-10
