# Check a 3D model for problems

```bash
bin/cw run 3d.format.validate model.glb -o validation.json
bin/cw run 3d.format.validate model.gltf --strict true -o validation.json
```

The report is a JSON file. `valid` is true when no errors were found. `errors` lists problems that
break the file, and `warnings` lists problems that many viewers still open.

For GLB and glTF files the structure is checked: the GLB header and chunk lengths, `asset.version`,
buffer files next to a .gltf, buffer views and accessors that run past their data, attributes and
indices that point at missing items, indices past the last vertex, and nodes that loop or have two parents.

Every mesh format then gets geometry checks: models with no faces, vertices that are NaN or infinite,
faces with no area, faces drawn twice, vertices that no face uses, holes and inconsistent winding.
`geometry` holds vertex and face counts, the bounding box and whether the surface is closed.

With `--strict`, warnings count as errors, which suits checks before printing or publishing.

OBJ, STL, PLY and other mesh formats skip the glTF structure checks and get a warning that says so.
A .gltf that keeps its buffers in separate .bin files needs those files next to it.

These are structural and geometry checks. They do not cover every rule of the Khronos glTF
specification, such as extension rules or image contents.
