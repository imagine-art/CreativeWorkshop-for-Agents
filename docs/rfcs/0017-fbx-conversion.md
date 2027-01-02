# RFC 0017. Open and save FBX characters

- **Status:** proposed
- **Affects:** `Mesh`, `3d.format.convert@1`
- **Issue:** [#1463](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/1463)

## Problem

A character artist with a rigged FBX model cannot convert it to GLB for a
game, or take an animated GLB back to an editor as FBX. Planning a conversion
with an `.fbx` input fails at type detection. The converter also omits FBX
from its output choices. Translating just the triangles would give the artist
a model that looks right in one pose but can no longer move.

## Proposal

Add `fbx` to the extensions of `Mesh` and to the converter's `format`
setting. Start with binary FBX and self-contained GLB. Support both
directions through the existing conversion command:

```console
cw run 3d.format.convert walk.fbx -o preview.glb
cw run 3d.format.convert preview.glb --format fbx -o exported.fbx
```

For this pair, preserve world-space dimensions and orientation, mesh and
material assignments, UVs, embedded base-color images, the joint hierarchy,
skin weights and the motion of a baked skeletal clip. Keep images embedded
so the output can be moved on its own. For an unsupported format pair or
FBX variant, return an actionable error. If a required texture is external,
identify it and ask for an embedded copy. Handling linked files is the
subject of [RFC 0010](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/1455).

Use the project's pinned Blender integration for the FBX pair. Route by
source and target format before loading a provider. Existing conversions
should keep their current provider and installation cost. Recognizing FBX
as a mesh affects every consumer of that type. A consumer without an FBX
reader should direct the user to convert it to GLB first.

### Acceptance checks

- Plan a binary FBX input and request an FBX output through the public
  command. Exercise both directions with self-contained fixtures.
- Use an asymmetric textured mesh with known dimensions and distinct UV
  corners. Reopen each output in a fresh scene, check bounds and facing
  direction, and verify the embedded image is assigned to the intended faces.
- Use a two-joint skinned mesh with a non-identity rest pose and a baked
  clip. Compare parentage, normalized weights, clip duration and deformed
  vertex positions in common world coordinates at the start, midpoint and
  end. Record numeric tolerances with the fixture.
- Repeat identical conversions and check the output bytes against the
  existing determinism promise. Exercise an existing mesh conversion with
  only its original provider installed.

## Compatibility

The input and output ports stay `Mesh`, the default output stays GLB, and
existing setting values keep their meaning. The additive format choice fits
version 1 if the implementation meets its determinism contract. Document
the supported FBX pair explicitly when publishing the updated contract.

## Alternatives

A dedicated FBX import and export utility would isolate provider selection
but require artists to discover a second conversion command. A geometry-only
conversion would suit static props but lose the skeleton and motion that
motivate the request. Replacing the current provider for every conversion
would require a Blender download even for existing lightweight workflows.
