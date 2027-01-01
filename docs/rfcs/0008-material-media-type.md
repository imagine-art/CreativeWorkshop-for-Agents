# RFC 0008. Add 3D materials as a media type

- **Status:** Proposed
- **Affects:** Media types

## Problem

A 3D material describes how a surface looks: its colour, shine, metal, glass and relief. Renderers and engines describe it in different ways, called shading models. A material made in Standard Surface for Arnold has to be rebuilt for glTF, OpenPBR or USD.

The backlog has `material.convert.shading-model` for this, and `material.texture.bake` takes a material too. `docs/ARCHITECTURE.md` lists `Material` with MaterialX as its interchange format, but `spec/media-types/types.yaml` does not register it, so neither utility can declare its input. The registry does not recognize an `.mtlx` file at all.

## Proposal

Register `Material` in the material domain:

```yaml
Material:
  home: material
  interchange: [mtlx]
  extensions: [mtlx]
```

One file can hold several materials. A utility that takes a `Material` works on all of them.

**An `.mtlx` file links to its texture pictures and cannot hold them.** The engine passes one file from step to step, so the pictures stay behind. This RFC proposes to accept that for now:

- A utility that only rewrites the description keeps every link as it is written, and says in `props.warnings` which pictures the result needs and that it belongs in the folder of the original.
- A utility that has to read the pictures, such as `material.texture.bake`, needs them to travel with the file. That is a change to the pipeline and gets its own RFC.
- An `.mtlx` that includes another `.mtlx` is refused with the advice to export it as one file.

The first utility would be `material.convert.shading-model@1`, from `Material` to `Material`, with one setting for the shading model to end up with.

## Compatibility

No media type claims `mtlx` today and no utility takes a `Material`. The entry needs no engine change, no contract changes and no `@2`. The three `material.texture` utilities take pictures and return pictures, and stay as they are.

## Alternatives

- **A zip of the `.mtlx` and its pictures as the type's own file.** Everything would travel together, but design tools and renderers open `.mtlx`, so people would have to pack and unpack it. A `.zip` is already an `Archive`. This can still be added later as a second format of the same type.
- **Put the pictures into the file when it enters the store**, as RFC 0003 does for SVG. MaterialX has no way to hold a picture inside the file.
- **Copy the linked pictures into the store next to the file.** This is probably the right step for baking. It changes how files are stored and cached, and converting a shading model does not need it.
- **Treat `.mtlx` as `Data`.** Every utility that takes JSON would then accept a material and fail later.

## Not included

- Materials inside a GLB or USD file. They are part of a `Mesh`, and moving them in and out would be separate utilities.
- MDL, OSL and the material files of single programs.

## Prototype

A [working prototype](https://github.com/MAK030504/CreativeWorkshop-for-Agents/tree/cw/material-prototype) has the type and `material.convert.shading-model` on MaterialX 1.39.6 (Apache 2.0, 28 MB installed, no display needed). It is there to check this proposal and can change with it.

It converts Standard Surface to glTF PBR, OpenPBR and USD Preview Surface, and OpenPBR to the other three. MaterialX has no translation out of glTF PBR or USD Preview Surface, so those are refused with an explanation. An input that the new model cannot hold, such as the light inside wax in glTF, is named in a warning.

The backlog suggests MaterialX's `ShaderTranslator`. The prototype uses the same translations but connects them itself, because in 1.39.6 the translator:

- gives two materials the same look when they share a node graph
- loses the connections when two translations follow each other, as OpenPBR to glTF needs, and still reports the file as valid
- stops when a picture is connected without a node graph around it
- drops normal maps on the way to OpenPBR, and darkens a material that leaves `base` at its default

I rendered 29 of MaterialX's own sample materials before and after, 87 conversions in all, on a sphere under three lights. In 77 the average difference was under 3% of full brightness. Eight of the other ten go to USD Preview Surface, which has no glass, velvet or brushed metal. The last two are a brushed aluminium. I have not opened the results in Blender, Arnold or a game engine.

I also tried the two-material check below, from Standard Surface to glTF PBR, OpenPBR and USD Preview Surface. Both materials kept their names and their connections to the shared graph, the relative picture paths did not change, and the warning named both pictures.

MaterialX has no build for Macs with an Intel processor or for Linux on ARM.

## Acceptance checks

- Identify `.mtlx` as `Material`, in any mix of upper and lower case, and refuse it at an `Image` or `Data` input.
- Plan and run a conversion of a file with several materials, and get all of them back under their own names.
- Convert a file with two materials that share one node graph, where the graph reads its pictures from relative paths such as `tex/wood.png`. Write the result to a different folder and read it again. A file that passes MaterialX's validation is not enough. Check that:
  - both materials are there under their own names, and each keeps its own colours and values
  - every input that came from the shared graph still leads to the same output of that graph, and from there to the same picture. Follow the connections from each material to check this, so that a graph that is present but disconnected fails.
  - the picture paths are the same text as before. They are not made absolute or changed to fit the new folder.
  - one warning names each linked picture once and says that the result belongs in the folder of the original. It appears whether or not the pictures can be found from the new folder.
- Convert every material in a file or none. If one cannot be translated, refuse the whole file with an error that names that material's shader and says what to do, and write no result. A material that already uses the chosen shading model is kept as it is and counted in `props`.
- Refuse a file that includes another one, and a file from a newer MaterialX version, with advice.
