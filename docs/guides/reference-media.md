# Check and prepare reference images and videos

Before using a picture or a video as a reference for AI generation or motion
control, check it locally. Neither tool uploads anything or changes the original.

`image.format.reference` checks still images: resolution, displayed aspect ratio,
actual format and file ending, file size, transparency, colour profiles, EXIF
orientation, animation and blur.

`video.format.reference` checks motion footage: the same picture properties plus
duration, frame rate, video and audio codecs, HDR, rotation and multiple sound
tracks. It decodes the whole video to look for damage.

## Check first

```sh
bin/cw run image.format.reference photo.jpg --preset imagineart-image-to-video -o image-check.zip
bin/cw run video.format.reference motion.mp4 --preset imagineart-motion-control -o video-check.zip
```

Both tools return a ZIP archive. The default `--action check` puts only
`report.json` in it. In that report:

- `ready` is true when there are no errors. Warnings can still remain, especially
  blur or orientation.
- `issues` lists what was found in the original. `fixable` says whether preparing
  would change that item.
- `limits` records the limits used, their source and whether each one was
  published by ImagineArt or set by you.
- `input` contains the measured properties of the original.

For videos, `input.colour_range` is `full`, `limited` or `unspecified`. Full-range
video, including the older `yuvj420p` format, uses values from 0 to 255.
Limited-range video normally uses 16 to 235. A notice from the decoder that an
older pixel format is deprecated does not make a valid video unreadable.
Rewritten videos are converted to limited range while keeping their appearance;
an unchanged copy keeps its original range.

Use `--on_fail stop` to end a check with an error when the file has errors.

## Prepare a copy

```sh
bin/cw run image.format.reference photo.jpg --preset imagineart-image-to-video --action prepare --aspect 9:16 -o image.zip
bin/cw run video.format.reference motion.mp4 --preset imagineart-motion-control --action prepare --aspect 9:16 --max_seconds 10 --trim start -o video.zip
```

The ZIP then also contains the prepared file, named in `output.file` of the
report. Extract that file and upload it, not the ZIP. If the original needs no
changes, the prepared file is an exact copy of it. Otherwise the tool reads the
new file back and returns an error if it still fails a check. `changes` lists
what was done and `remaining` lists the findings on the prepared file.

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

## Presets

The ImagineArt documentation below was checked on 30 December 2026.

| Preset | Images | Videos | Published formats |
| --- | --- | --- | --- |
| `generic` (default) | No file size limit | No file size limit | None; uses the compatibility formats below |
| `imagineart-image-to-video` | 80 MB | Not available | JPG, JPEG, PNG, WEBP |
| `imagineart-reference` | 80 MB | 80 MB | JPG, JPEG, PNG, WEBP; some models accept MP4 and MOV |
| `imagineart-motion-control` | 80 MB | 100 MB | Not specified |
| `imagineart-api` | 100 MB | 100 MB | Not specific to these media types |

Sources:

- [ImagineArt image to video](https://docs.imagine.art/video-tools/image-to-video)
- [ImagineArt reference to video](https://docs.imagine.art/video-tools/reference-to-video)
- [ImagineArt reference video](https://docs.imagine.art/video-tools/reference-video)
- [ImagineArt motion control](https://docs.imagine.art/video-tools/motion-control)
- [ImagineArt API uploads](https://docs.imagine.art/api/uploads)

Individual models can impose stricter rules. Check the selected model's upload
box as well. These pages do not publish input limits for resolution, aspect
ratio, duration, frame rate, codec or transparency. The tools therefore use
generic compatibility rules for those properties:

- Images are prepared as JPEG, PNG or WebP. Videos are prepared as MP4 or MOV.
- A rewritten video uses 8-bit H.264 with even dimensions, and its sound is AAC.
- A shorter side below 256 pixels gives a warning. Explicitly setting `min_side`
  makes that minimum an error.
- Duration and frame rate are not limited unless you set limits.
- A file size counts 1 MB as 1,000,000 bytes. The size limit applies to the
  extracted media file, not to the surrounding ZIP.

```sh
bin/cw run video.format.reference motion.webm --action prepare --max_file_mb 20 --max_side 1920 --min_seconds 3 --max_seconds 10 --trim end --min_fps 24 --max_fps 30 -o custom.zip
```

## Settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `aspect` | `keep` | `keep`, or up to 20 ratios such as `16:9,9:16,1:1`. A ratio within 1% is accepted. |
| `fit` | `pad` | `pad` keeps the whole picture and adds borders. `crop` cuts the centre. |
| `max_file_mb` | `-1` | `-1` uses the preset; `0` disables the limit; a positive number overrides it. |
| `min_side`, `max_side` | `-1` | Minimum shorter side and maximum longer side, in displayed pixels. `0` disables the check. |
| `upscale` | `false` | Allow enlarging to reach `min_side`. Enlarging does not restore detail. |
| `transparency` | `flatten` | Flatten onto `background`. Images also accept `preserve`, which keeps transparency in PNG or WebP and makes padding transparent. Videos accept `stop`, which refuses to lose transparency. |
| `background` | `#ffffff` | Colour for flattening and padding. |
| `output_format` | `auto` | Force `png`, `jpeg` or `webp` for images, or `mp4` or `mov` for videos. |
| `blur_threshold` | `30` | Warn below this detail score; `0` disables the warning. The image itself is never sharpened. |
| `strip_metadata` | `false` | Force a rewritten copy without descriptive metadata. |

All limits are inclusive. Choose the output format deliberately: rewritten
16-bit images stay 16-bit when saved as PNG. Rewriting an image always removes
its descriptive metadata. An unchanged copy retains its original metadata.

Video settings:

- `min_seconds` and `max_seconds` limit the duration of the picture. A video that
  is too short cannot be repaired here. A longer video stops preparation unless
  `trim` is `start` or `end`, which keeps the beginning or the end. Trimming keeps
  a whole number of frames and never exceeds the maximum.
- `min_fps` and `max_fps` set frame rate limits. Rewritten videos have a constant
  frame rate.
- `sound` is `keep` or `remove`. All sound tracks are kept by default.
- `extra_streams` is `stop` or `remove`. By default, rewriting stops before
  removing subtitles, additional video tracks or attached pictures.
- `samples` is the number of frames measured for blur, from 2 to 30, and includes
  the first and last frame. The default is 5.

For images, an animated or multi-page file stops preparation unless
`--animation first-frame` is set.

## Limitations

The tools read PNG, JPEG, WebP, GIF, BMP, ICO and AVIF images, when the installed
decoder supports them, and TIFF images. They read MP4, M4V, MOV, WebM, MKV, AVI,
FLV and MPEG transport stream videos. Images and frames larger than 50 million
pixels are refused. Only video rotations by multiples of 90 degrees are
supported.

Blur is estimated from the variance of a detail filter. A plain picture, such as
a subject on a flat background, can be reported as blurry even when it is sharp.
Video blur and transparency are measured on sampled frames. Some containers,
particularly transport streams, can hide the loss of a final part of the file,
so damaged input is not detected in every case. A successful check only means
that the file meets the listed rules; it does not guarantee that a particular
generation model will accept it.

## Related tools

- `image.analyze.properties` reads image properties, and
  `image.analyze.sharpness` measures image blur. Neither prepares an upload.
- `video.analyze.social-ready` checks videos for publishing to social networks.
- `video.review.preflight-kit` reviews a finished video with a storyboard, colour
  scopes and cut information.
- `document.pdf.preflight` checks PDFs before printing.
