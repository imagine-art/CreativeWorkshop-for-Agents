# Shrink a 3D model

```bash
bin/cw run 3d.format.optimize model.glb -o tidy.glb
bin/cw run 3d.format.compress model.glb --level high -o small.glb
```

Use a self-contained GLB, a glTF with embedded buffers and images, or an OBJ without a separate material library. For models that reference other files, export a GLB with embedded textures first. Both operations keep named nodes and materials.

Compressed files use `EXT_meshopt_compression`. Load them in a viewer that has a meshopt decoder. Other
mesh utilities here may not open them, so compress as the last step.

## Shrink the textures

In a detailed model, most of the file is often its pictures. This compresses and resizes them, and does not simplify the shape:

```bash
bin/cw run 3d.texture.compress model.glb --max_size 1024 -o light.glb
bin/cw run 3d.texture.compress model.glb --format ktx2 -o light.glb
```

- `webp` gives a small download. The viewer must support `EXT_texture_webp`.
- `ktx2` stays compressed in graphics memory too, which helps phones and scenes with many models. It takes longer to make, and the viewer must support `KHR_texture_basisu`.
- `ktx2-detailed` keeps normal maps cleaner, in a much larger file.

Start from PNG or JPEG textures. Texture sides are rounded to a multiple of four pixels. To shrink the shape as well, do it last:

```bash
bin/cw run 3d.format.compress light.glb -o small.glb
```
