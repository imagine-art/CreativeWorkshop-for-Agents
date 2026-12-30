# Dither an image

`image.filter.dither` reduces an image to a limited colour palette using classic error-diffusion (`floyd-steinberg`, `atkinson`, `sierra-lite`) or ordered Bayer matrix (`bayer-4x4`, `bayer-8x8`) dithering. Useful for e-ink displays, thermal printers, risograph proofs, and retro pixel aesthetics.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `method` | enum | `atkinson` | `floyd-steinberg`, `atkinson`, `sierra-lite`, `bayer-4x4`, or `bayer-8x8`. |
| `palette` | enum | `monochrome` | `monochrome`, `grayscale-4`, `gameboy`, `eink-3`, `eink-7`, `cga`, `riso-red-blue`, or `custom`. |
| `colors` | string | `#111111,#f5f1e6` | Comma-separated hex colours (2 to 32) used when `palette` is `custom`. |
| `serpentine` | boolean | `true` | Alternate scanline direction for error-diffusion methods to avoid directional streaks. |
| `strength` | number (0.0–1.5) | `1.0` | Dither intensity; `0.0` performs nearest-colour quantization without dithering. |
| `scale` | integer (1–8) | `1` | Block scale factor; `>1` downsamples before dithering and nearest-upscales back. |

Fully transparent pixels take no part in the dithering: whatever colour is stored under them cannot change the visible dots, and they come out as the first palette colour, still fully transparent.

A `strength` above what the method can safely pass on (`1.0` for `floyd-steinberg` and `sierra-lite`, about `1.33` for `atkinson`) makes each pixel react more strongly to its neighbours' error without letting that error build up, so large flat areas stay even from top to bottom.
