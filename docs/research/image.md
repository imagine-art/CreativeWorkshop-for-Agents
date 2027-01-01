# Image: utility map

Classic raster image processing without AI models. **Pillow** is the anchor and covers 37 of the 48 utilities; **scikit-image** adds the algorithms Pillow lacks (perspective warp, denoising, edge detection, comparison metrics), and three small specialists cover RAW development (rawpy), file-size optimisation (caesium-clt) and perceptual hashing (ImageHash). HEIC/HEIF support is a plugin to the Pillow binding (pillow-heif), not a second implementation. Colour management and AI operations are covered by other domain reports.

## Utilities

### geometry

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.geometry.scale` | P0 | Pillow | Image.resize with factor-derived size (already integrated) |
| `image.geometry.resize` | P0 | Pillow | Image.resize / ImageOps.contain (already integrated) |
| `image.geometry.rotate` | P0 | Pillow | Image.rotate(expand=True) (already integrated) |
| `image.geometry.crop` | P0 | Pillow | Image.crop; ImageOps.fit for aspect-ratio crops |
| `image.geometry.flip` | P0 | Pillow | ImageOps.mirror / ImageOps.flip (Image.transpose) |
| `image.geometry.auto-orient` | P0 | Pillow | ImageOps.exif_transpose |
| `image.geometry.trim` | P1 | Pillow | ImageChops.difference against the border colour + getbbox, then crop |
| `image.geometry.pad` | P1 | Pillow | ImageOps.pad / ImageOps.expand, or Image.new + paste |
| `image.geometry.perspective` | P2 | scikit-image | transform.ProjectiveTransform.estimate + transform.warp |
| `image.geometry.slice` | P2 | Pillow | Image.crop in a loop over the grid |

### adjust

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.adjust.invert` | P2 | Pillow | ImageOps.invert (already integrated) |
| `image.adjust.grayscale` | P1 | Pillow | Image.convert('L') / ImageOps.grayscale (already integrated) |
| `image.adjust.posterize` | P2 | Pillow | ImageOps.posterize (already integrated) |
| `image.adjust.brightness-contrast` | P0 | Pillow | ImageEnhance.Brightness / ImageEnhance.Contrast |
| `image.adjust.hue-saturation` | P0 | Pillow | ImageEnhance.Color for saturation; convert('HSV') + point() for hue shift |
| `image.adjust.levels` | P1 | Pillow | Image.point with a computed 256-entry lookup table |
| `image.adjust.curves` | P1 | Pillow | Image.point with a lookup table interpolated from the control points |
| `image.adjust.white-balance` | P1 | Pillow | ImageStat.Stat channel means -> per-channel point() gains |
| `image.adjust.auto-enhance` | P1 | Pillow | ImageOps.autocontrast(cutoff=...) / ImageOps.equalize |
| `image.adjust.threshold` | P2 | Pillow | convert('L').point(lambda v: 255 if v>=t else 0) |
| `image.adjust.tint` | P1 | Pillow | ImageOps.colorize(black, white, mid) on the grayscale image |

### filter

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.filter.blur` | P1 | Pillow | ImageFilter.GaussianBlur / BoxBlur (already integrated) |
| `image.filter.sharpen` | P0 | Pillow | ImageFilter.UnsharpMask |
| `image.filter.denoise` | P1 | scikit-image | restoration.denoise_nl_means / denoise_bilateral / denoise_tv_chambolle |
| `image.filter.edge-detect` | P2 | scikit-image | feature.canny / filters.sobel |
| `image.filter.vignette` | P2 | Pillow | Image.radial_gradient('L') resized as a mask + Image.composite |
| `image.filter.pixelate` | P1 | Pillow | resize down then up with Image.Resampling.NEAREST; paste back for a region |

### composite

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.composite.overlay` | P0 | Pillow | Image.alpha_composite / Image.paste with alpha mask |
| `image.composite.blend` | P1 | Pillow | ImageChops.multiply/screen/overlay/soft_light/hard_light/difference/add/subtract; Image.blend for opacity |
| `image.composite.mask` | P1 | Pillow | Image.putalpha(mask) / Image.composite(a, b, mask) |
| `image.composite.watermark` | P1 | Pillow | ImageDraw.text with RGBA fill, or tiled paste of a logo, then alpha_composite |
| `image.composite.text` | P1 | Pillow | ImageDraw.text / multiline_text with ImageFont.truetype |
| `image.composite.grid` | P1 | Pillow | Image.new canvas + ImageOps.fit per cell + paste |
| `image.composite.border` | P1 | Pillow | ImageOps.expand(border, fill); rounded corners via ImageDraw.rounded_rectangle mask |

### format

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.format.convert` | P0 | Pillow | Image.open + Image.save(format=...); Pillow already integrated; AVIF in wheels since 11.3; HEIC/HEIF needs the pillow-heif plugin |
| `image.format.develop-raw` | P1 | rawpy | rawpy.imread(path).postprocess(use_camera_wb=True, output_bps=16, ...) |

### compress

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.compress.optimize` | P0 | caesium-clt (libcaesium) | caesiumclt --lossless (JPEG via mozjpeg, PNG via oxipng, WebP) |
| `image.compress.lossy` | P0 | caesium-clt (libcaesium) | caesiumclt -q <quality> or --max-size <bytes> (mozjpeg, libimagequant + oxipng, libwebp) |

### animated

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.animated.extract-frames` | P1 | Pillow | ImageSequence.Iterator over Image.open; frame.info['duration'] |
| `image.animated.assemble` | P1 | Pillow | frames[0].save(path, save_all=True, append_images=..., duration=..., loop=0) |
| `image.animated.optimize` | P2 | caesium-clt (libcaesium) | caesiumclt -q <quality> on .gif (gifski-based) |

### analyze

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.analyze.properties` | P0 | Pillow | Image.open: size, mode, format, n_frames, info (already integrated) |
| `image.analyze.histogram` | P2 | Pillow | Image.histogram + ImageStat.Stat |
| `image.analyze.dominant-colors` | P1 | Pillow | Image.quantize(colors=N, method=Quantize.MEDIANCUT) + getcolors |
| `image.analyze.compare` | P1 | scikit-image | metrics.structural_similarity(full=True) / peak_signal_noise_ratio / mean_squared_error |
| `image.analyze.perceptual-hash` | P2 | ImageHash | imagehash.phash / dhash / average_hash / whash; hash difference = Hamming distance |
| `image.analyze.sharpness` | P2 | scikit-image | measure.blur_effect (no-reference blur metric) |

### vectorize

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `image.vectorize.trace` | P1 | vtracer | vtracer convert (already integrated) |

Totals: 48 utilities (P0 14, P1 23, P2 11).

## Projects

| Project | License | Activity | Role | Reason |
|---|---|---|---|---|
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU | 14094 stars, pushed 2026-12-18, release 13.0.0 | chosen | Anchor, already integrated; covers geometry, tone, filters, compositing, text, animated frames and most formats in one dependency. (37 utilities) **Risk:** Some operations (curves, white balance, vignette, collage, blend modes) are thin compositions of primitives, not single calls; blend modes lack dodge/burn/hue/colour/luminosity. |
| [pillow-heif](https://github.com/bigcat88/pillow_heif) | BSD-3-Clause | 310 stars, pushed 2026-12-17, release v1.9.0 | chosen | Pillow plugin (register_heif_opener) that adds HEIC/HEIF read/write to the Pillow binding of image.format.convert; not a second implementation. **Risk:** Source is BSD-3 but the binary wheels are GPLv2 as a whole (bundle x265 GPLv2, libheif and libde265 LGPLv3): load it only in a separate process. HEVC is patent-encumbered. |
| [scikit-image](https://github.com/scikit-image/scikit-image) | BSD-3-Clause | 6660 stars, pushed 2026-12-04, release v0.26.0 | chosen | Reference scientific image library with numpy interop; adds the algorithms Pillow lacks: projective warp, real denoisers, Canny, SSIM/PSNR, blur metric. (5 utilities) **Risk:** Pulls numpy/scipy; works on float arrays, so conversion to/from Pillow is needed. GitHub reports NOASSERTION; LICENSE.txt states BSD-3-Clause. |
| [rawpy](https://github.com/letmaik/rawpy) | MIT | 832 stars, pushed 2026-12-12, release v0.28.0 | chosen | Python binding to LibRaw, the reference RAW decoder (1000+ cameras); wheels bundle LibRaw, headless, numpy output. (1 utilities) **Risk:** Bundled LibRaw is LGPL-2.1 or CDDL-1.0 (dual): fine as a dynamically linked library. Default demosaic only; GPL demosaic packs are not in the wheels. |
| [caesium-clt (libcaesium)](https://github.com/Lymphatus/caesium-clt) | Apache-2.0 | 594 stars, pushed 2026-10-07, release v1.5.0 | chosen | One CLI for lossless and lossy compression of JPEG (mozjpeg), PNG (oxipng + libimagequant), WebP and GIF, with quality and max-size targets. (3 utilities) **Risk:** Declared Apache-2.0, but default builds link libimagequant (GPL-3.0-or-later) and gifski (AGPL-3.0): treat the binary as copyleft and run it only as a separate process. Small team (one main maintainer). No AVIF/JXL (Pillow covers AVIF encoding). |
| [ImageHash](https://github.com/JohannesBuchner/imagehash) | BSD-2-Clause | 3902 stars, pushed 2026-12-13, release 5.0.3 (PyPI; GitHub releases stop at v4.1.0) | chosen | Reference Python perceptual hashing library; works directly on Pillow images. (1 utilities) |
| [vtracer](https://github.com/visioncortex/vtracer) | MIT | 7803 stars, pushed 2026-12-15, release 1.0.0 | chosen | Already integrated for image.vectorize.trace. (1 utilities) |

## Gaps

- `image.geometry.straighten`: Detect and correct a tilted horizon or skewed scan automatically. Only classical recipes (Hough lines / projection profiles in OpenCV or scikit-image) or document-only deskew packages; no maintained general-purpose project. Can be a recipe later.
- `image.analyze.quality`: No-reference overall quality score (noise, blur, compression artefacts) without an AI model. Classical metrics (BRISQUE, NIQE) live in unmaintained ports or OpenCV contrib with trained parameter files; modern options are learned models and belong to the AI researcher. sharpness covers the blur part.

## Considered, not chosen

- [libvips (pyvips)](https://github.com/libvips/libvips) (LGPL-2.1; 11900 stars, pushed 2026-12-18): Fast, low-memory, strong overlap with Pillow; what it adds beyond Pillow (deep-zoom pyramids, attention smart-crop, all PDF blend modes, gigapixel streaming) is specialist today.
- [ImageMagick](https://github.com/ImageMagick/ImageMagick) (ImageMagick; 18109 stars, pushed 2026-12-18): Covers almost everything (montage, distort, 200+ formats), but duplicates Pillow; only worth adding for montage/distort-grade features.
- [OpenCV (opencv-python)](https://github.com/opencv/opencv-python) (MIT; 5485 stars, pushed 2026-11-25): Fast reference CV library; scikit-image covers the same needs with a lighter, pure-Python dependency. Already triaged in the catalog.
- [oxipng](https://github.com/oxipng/oxipng) (MIT; 4383 stars, pushed 2026-12-10): Reference lossless PNG optimiser; already used inside caesium. Permissive fallback if caesium's copyleft becomes a problem.
- [pngquant](https://github.com/kornelski/pngquant) (GPL-3.0-or-later; 5794 stars, pushed 2026-10-27): Reference lossy PNG quantiser; its library libimagequant is already used inside caesium.
- [mozjpeg](https://github.com/mozilla/mozjpeg) (IJG / BSD-3-Clause / Zlib; 5758 stars, pushed 2025-06-23): Reference JPEG optimiser, already used inside caesium; standalone repo has no release since 2022 and no push in the last 12 months.
- [libjxl](https://github.com/libjxl/libjxl) (BSD-3-Clause; 3901 stars, pushed 2026-12-18): Reference JPEG XL codec (cjxl/djxl, lossless JPEG recompression); add as a format extension when JXL output is requested. Its jpegli encoder now lives in google/jpegli.
- [pillow-jxl-plugin](https://github.com/Isotr0py/pillow-jpegxl-plugin) (GPL-3.0; 69 stars, pushed 2026-10-12): Would add JXL to Pillow in-process, but GPL-3.0 and small.
- [gifsicle](https://github.com/kohler/gifsicle) (GPL-2.0; 4383 stars, pushed 2026-12-17): Reference GIF optimiser (lossless frame optimisation -O3, --lossy, resize); add if caesium's GIF output is not good enough.
- [gifski](https://github.com/ImageOptim/gifski) (AGPL-3.0; 5742 stars, pushed 2026-06-17): Highest-quality GIF encoder from frames (per-frame palettes, dithering); already used inside caesium.
- [LibRaw](https://github.com/LibRaw/LibRaw) (LGPL-2.1 OR CDDL-1.0; 1652 stars, pushed 2026-12-15): The RAW decoder itself; reached through rawpy, which bundles it.
- [darktable](https://github.com/darktable-org/darktable) (GPL-3.0; 13645 stars, pushed 2026-12-18): darktable-cli applies full development styles (XMP sidecars) headless; much heavier than rawpy and GPL.
- [RawTherapee](https://github.com/RawTherapee/RawTherapee) (GPL-3.0; 4342 stars, pushed 2026-11-29): rawtherapee-cli with .pp3 profiles; same trade-off as darktable.
- [dssim](https://github.com/kornelski/dssim) (AGPL-3.0; 1212 stars, pushed 2026-10-01): Perceptual (multi-scale SSIM in Lab) difference tool; scikit-image SSIM is enough.
- [odiff](https://github.com/dmtrKovalenko/odiff) (MIT; 3329 stars, pushed 2026-12-09): Very fast pixel diff with anti-alias handling and diff image, aimed at visual regression; pixel-level only, no SSIM score.
- [pixelmatch](https://github.com/mapbox/pixelmatch) (ISC; 7051 stars, pushed 2026-11-24): Small reference pixel-diff with anti-alias detection; JS only, overlaps odiff.
- [optimizt](https://github.com/343dev/optimizt) (MIT; 186 stars, pushed 2026-09-28): Node CLI that optimises PNG/JPEG/GIF/SVG and creates AVIF/WebP; smaller and less established than caesium.

## Taxonomy notes

Add group `animated` for frame-level work on animated GIF/APNG/WebP (extract-frames, assemble, optimize); it keeps these in the image domain because the input is one Image, while video.frames stays for real video. Keep RAW development as image.format.develop-raw rather than a new `raw` group: it is one utility. Format support (later JXL via libjxl) should be modelled as extensions of the one Pillow binding of image.format.convert, not as separate utilities or implementations. HEIC photos are the exception: like RAW photos they have a media type and a utility of their own, image.format.open-heic (RFC 0005). `compress` should hold both lossless and lossy size reduction; a max-file-size target is a setting of image.compress.lossy, not its own utility. Dominant colours output a Palette but stay under image.analyze because the input is an Image; color.palette.* is for working on palettes.

Facts (license, stars, last push, release, archived) were read from the GitHub API and PyPI on 2026-12-18. None of the listed projects is archived.
