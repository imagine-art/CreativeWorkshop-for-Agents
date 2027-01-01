# RFC 0013: Recognize models for augmented reality as a media type of their own

- **Status:** proposed
- **Affects:** media types (a new one, `ARModel`), [issue #1462](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/1462)

## Problem

An iPhone or iPad can show a 3D model in the room through its camera, from a link on a web page or a file in a message. It opens USDZ files for this. Nothing here can make one, because `usdz` belongs to no media type:

- `3d.format.convert --format usdz` is refused.
- A new utility could not say what it returns, other than `Any`.

## Proposal

Add one type to `spec/media-types/types.yaml`. The engine needs no change.

```yaml
ARModel:
  home: 3d              # a model ready to be placed in a room through the camera of a phone
  interchange: [usdz]
  extensions: [usdz]
```

The first utility to use it is `3d.format.ar-model`, which takes a `Mesh` and returns an `ARModel`. It comes in a pull request of its own, and promises that:

- **Everything is in one file.** Pictures are inside, and nothing links to the outside.
- **The size is real.** glTF is in metres by definition. Other formats do not say their unit, so the person gives the unit or the height of the object. Without either, the run stops and asks for it, because a chair of 80 metres is no use in a room.
- **It stands.** The model is upright, centred, and its lowest point is on the floor.
- **Nothing is lost without a word.** Movement and skeletons are kept. What USDZ cannot hold is named in a warning.

## Compatibility

- No media type claims `usdz` today, so no file changes its type. Existing utilities and recipes stay as they are.
- A `.usdz` given to a utility that takes a `Mesh` is still refused before any tool starts. The message now says that it is an `ARModel` instead of an unknown type.
- Utilities that take `Any`, such as `media.hash.checksum`, still accept it.

## Not covered

- **Opening USDZ files.** A utility from `ARModel` to `Mesh` can follow without another change to the types.
- **`.usd`, `.usda` and `.usdc`.** These are scenes for film and animation programs, often spread over many files that link to each other.
- **Android.** Its viewer opens GLB, which `Mesh` covers.

## Alternatives

- **Add `usdz` to `Mesh`.** Every utility that takes a `Mesh` would then accept a USDZ file, and the 3D libraries behind most of them cannot read one. They would fail in the middle of a run, and search would offer them. RFC 0004 kept camera RAW photos apart from `Image` for a similar reason.
- **Add `usdz` as a format of `3d.format.convert`.** That has the same problem, and the utility has no settings for the unit or the floor.
- **Return `Any`.** Search could not find the utility by what it makes, and no later step could ask for such a file.

## Acceptance checks

The type:

- `.usdz` is recognized as `ARModel`, also in capitals. The types of all other files stay the same.
- A `.usdz` given to `3d.format.convert` is refused before a tool starts.

The utility, checked by reading the file it makes:

- a GLB with a picture gives one file that holds the picture and links to nothing outside, with the files inside it stored uncompressed and aligned to 64 bytes, as USDZ requires
- a model of 1 x 2 x 3 metres keeps that size, with y up and its lowest point at 0, and an STL without a unit or a height is refused
- a model that moves still moves, over the same time
- the same input gives the same file twice
