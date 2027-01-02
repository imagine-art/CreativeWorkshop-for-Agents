# Make classic 2x6 in photo-booth strips

`document.generate.photo-booth-strip` turns 3 or 4 photos into classic **2×6 in** (50.8 × 152.4 mm) photo-booth strips and lays out **two identical strips** on a standard **4×6 in** (101.6 × 152.4 mm, 10×15 cm) photo print sheet. Print once at a photo kiosk or home printer at actual size (100%), slice once down the middle along the cut marks, and you have two strips — one to keep and one to share.

Both outputs are produced in sRGB at **300 DPI**:

- **`document`** (primary): a print-ready 4×6 in PDF (101.6 × 152.4 mm vertical, or 152.4 × 101.6 mm horizontal).
- **`sheet`**: a 300 DPI PNG (1200×1800 px vertical, or 1800×1200 px horizontal) ready for photo kiosks that accept PNG/JPEG files.

> **Input note:** `photos` is an Archive input, so always pass a **ZIP** file at the CLI and in recipes containing the 3 or 4 photos (JPEG, PNG, WebP, TIFF, BMP, or phone MPO). Photos are ordered naturally by filename (`2.jpg` before `10.jpg`).

## Examples

### Classic 4-frame colour strip on white

```bash
bin/cw run document.generate.photo-booth-strip four-shots.zip \
  --caption "Summer Party · 2027" \
  -o out/
```

![Classic 4-frame colour photo-booth strip on a 4x6 in sheet](photo-booth-strip/classic-color.png)

### Black-and-white (BT.709 luma) on a black strip

```bash
bin/cw run document.generate.photo-booth-strip four-shots.zip \
  --color-mode bw --strip-color black \
  --caption "Night Out · 02 Jan 2027" \
  -o out/
```

![Black-and-white 4-frame photo-booth strip on black](photo-booth-strip/bw-black.png)

### 3-frame warm sepia strip with Persian footer caption

```bash
bin/cw run document.generate.photo-booth-strip three-shots.zip \
  --frames 3 --color-mode sepia --strip-color cream \
  --caption "جشن سال نو ۱۴۰۵" \
  -o out/
```

![3-frame sepia photo-booth strip on cream with Persian caption](photo-booth-strip/sepia-3frame.png)

### Horizontal 6×2 in strips on a 6×4 in sheet

```bash
bin/cw run document.generate.photo-booth-strip four-shots.zip \
  --orientation horizontal --strip-color blue \
  --caption "Road Trip · 2027" \
  -o out/
```

![Horizontal 4-frame photo-booth strips stacked on a 6x4 in sheet](photo-booth-strip/horizontal.png)

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `frames` | `4` | Number of frames per strip: `3` or `4`. The ZIP must hold that exact number of photos. |
| `orientation` | `vertical` | `vertical` puts two 2×6 in strips side by side on a 4×6 in sheet; `horizontal` stacks two 6×2 in strips on a 6×4 in sheet. |
| `border_mm` | `3.5` | Outer border around the frames inside each strip (1.5 to 8 mm). |
| `gap_mm` | `2.5` | Space between adjacent photo frames inside each strip (0 to 8 mm). |
| `strip_color` | `white` | `white`, `cream`, `black`, `pink`, `blue`, `mint`, `yellow`, or a hex colour such as `#1d1d1d`. Footer ink and cut-mark colours adapt automatically for contrast. |
| `color_mode` | `color` | `color` keeps sRGB colour; `bw` converts with BT.709 luma; `sepia` applies a warm sepia tone over BT.709 luma. |
| `caption` | `""` | Optional footer caption or date (supports `\n` line breaks, Unicode, and right-to-left scripts such as Persian/Arabic/Hebrew). |
| `cut_marks` | `true` | Draws solid edge ticks and a subtle dashed centre cut guide along the slice line. |
| `--font` | *(optional)* | Custom TTF/OTF font for the footer caption. Without one, built-in fallback fonts are used; any character missing from all available fonts triggers a clear warning instead of failing. |

## How this differs from related utilities

- **`document.generate.instant-prints`** (Polaroid / Instax prints): puts **one photo per individual instant-film card** (88×107 mm, 54×86 mm, or 108×86 mm) with its own caption and bleed across A4 or Letter paper. `photo-booth-strip` combines **3 or 4 sequential photos into one 2×6 in strip** with a shared footer and duplicates that strip twice on a standard **4×6 in** photo print for a single centre cut.
- **`image.composite.contact-sheet` / `print-sheet`**: builds an index grid of thumbnails across many files rather than a duplicated 2×6 in strip on a 4×6 in sheet.
- **`passport-sheet`**: repeats a single ID photo to official biometric dimensions.
- **`document.generate.labels`**: tiles data-driven address labels or badges from a CSV list.
- **`photo-mosaic`**: reconstructs one target image from hundreds of tiny tile photos.

## Printing tips

- Print the PDF at **Actual Size / 100%** on 4×6 in (10×15 cm) photo paper, or upload the 300 DPI PNG (`sheet`) directly to any 4×6 photo kiosk.
- Both outputs carry an embedded **sRGB** colour profile.
- Animations (GIF, APNG, animated WebP), multi-page TIFFs, and stereo MPOs are refused with a clear message; phone MPO files whose extra images are only thumbnails/previews use the primary photo with a warning.
