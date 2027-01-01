# RFC 0005. Recognize HEIC photos as a distinct media type

- **Status:** Proposed
- **Affects:** Media types, pipeline checks, [PR #700](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/700)

## Problem

iPhones save photos as HEIC by default, and so do some phones and cameras from other makers. The media registry does not know `.heic`, `.heif` or `.hif`. A person who passes such a photo to an image tool only learns that its type is unknown, and not what to do about it.

The image tools here cannot simply start to read it. Most of them open pictures with Pillow, which has no HEIC decoder. Reading it well also takes decisions that belong in one place: the file turns the photo in its own way next to the EXIF note, it can hold several pictures, and its colours can be wide or HDR.

## Proposal

Register `PhonePhoto` in the image domain, with HEIC as its interchange format and the extensions `heic`, `heif` and `hif`. As with `RawImage` (RFC 0004), the extension tells the kind of file, and the tool that opens it checks what is inside.

`image.format.open-heic@1` accepts a `PhonePhoto`. Its output has the media type `Image`, and its setting `format` says whether the file is written as JPEG or PNG. All other image utilities stay as they are and require an `Image`.

Pipelines already refuse a `RawImage` at the main input of an image utility and at settings that hold the path of another picture, such as `overlay_path`, and name `image.format.develop-raw` as the first step. The same check covers `PhonePhoto` and names `image.format.open-heic`. Other typed picture inputs, such as `reference` of `image.color.match`, refuse both types too, but suggest an unrelated tool today. They get the same guidance. These are the only changes to the engine. The step is not added by itself, because it has choices, such as JPEG or PNG and whether the place where the photo was taken stays in the file.

## Compatibility

No media type claims these extensions today, so no file that is recognized now changes its type. No utility contract changes and no `@2` is needed.

A HEIC file at an `Image` input is refused today because its type is unknown, and stays refused with a better message. As the path in a setting such as `overlay_path`, it is only noticed today when the tool runs and cannot read it. Then it is refused before anything runs. A tool that accepts `Any` receives it as before.

## Earlier decision

The taxonomy notes in `docs/research/image.md` say that HEIC should extend the Pillow implementation of `image.format.convert`, and not get a utility of its own. This RFC replaces that part of the notes, for these reasons:

- `image.format.convert` takes an `Image`. To let it take HEIC, `Image` itself would have to include HEIC, and then every image utility accepts files that only one of them can open.
- A HEIC photo needs decisions that a change of format does not have, such as whether the place stays in the file and what happens to HDR.
- The decoder brings LGPL libraries. As a tool of its own, it stays out of the environment that most image utilities share.

The notes were written before RFC 0004, which settled the same question for RAW photos in this way. If this RFC is accepted, #700 changes the notes to match.

## Alternatives

- Add the extensions to `Image`. Every image utility would then promise to read HEIC. Each tool would need a decoder in its own environment and its own handling of turned, wide-colour and HDR photos, or it would fail after the pipeline check has passed.
- Convert HEIC when a file enters a pipeline. This hides a lossy step, and the engine would depend on a decoder and on one provider.
- Let the opener accept `Any`. Unsuitable files would pass the pipeline check and fail later, and search would offer the opener for unrelated files.
- Use the name `HeicImage`. It is more exact, but names the container and not what people have. It would work as well, if maintainers prefer it.

AVIF has the same kind of container but another codec that Pillow reads, so `.avif` stays an `Image`.

## Acceptance checks

- Identify `.heic`, `.heif` and `.hif` as `PhonePhoto`, in any mix of upper and lower case. Keep the recognition of all other files.
- Refuse a HEIC file at the main input and at the extra image inputs of an image utility, both when planning and when running, with guidance to open it first.
- Plan and run a pipeline that opens a HEIC photo and then resizes the result.
- Keep the photo upright and its colours right, and report damaged or incomplete files clearly.
