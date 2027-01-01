# RFC 0010: Keep the files a 3D model links to

- **Status:** proposed
- **Affects:** `pipeline@1` (how a 3D model enters the store), `store@1` (a new method), every utility that takes a `Mesh`, [issue #1299](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/1299)

## Problem

A `.gltf` usually has its shape in a `.bin` and its pictures next to it. An `.obj` names its colours in an `.mtl`, which names its pictures. The engine copies the model alone into the store, so those links lead nowhere:

- A `.gltf` with a `.bin` fails with `FileNotFoundError: model.bin`.
- An `.obj` loses its colours and pictures, and the run reports success.

RFC 0003 solved the same problem for SVG. A tool cannot fix this, because it never sees the original folder.

## Proposal

When an input port takes a `Mesh`, the pipeline stores the model with its files:

- **`.gltf`:** buffers and pictures go into the file as `data:` URIs.
- **`.obj`:** the format cannot hold its materials. A new method, `put_folder(path, type, beside)`, stores the model in a folder of its own, with its `.mtl` files and pictures under the names the model uses. The hash covers all of them.

The folder rules are those of RFC 0003: relative links only, to files in the model's folder or below it, also after following symlinks. Nothing is fetched from the web.

A model must not pull a private file next to it into a result. So a buffer has to end in `.bin`, `.glbin` or `.glbuf`, a material file in `.mtl` and a picture of an OBJ in a picture ending. A picture of a glTF is checked by its content: PNG, JPEG, GIF, WebP or KTX2.

A file that does not qualify is left out, and the run names it with the reason. The files put into one glTF stay within 400 MB together, because they are held in memory.

Windows programs may write `\` in a path, as in `mtllib mats\skin.mtl`, which only Windows reads. In the stored copies, the lines of an `.obj` that name a material file and the lines of an `.mtl` that name a picture use `/`.

## Compatibility

- A model without such links is stored as before, with the same hash.
- A model with them now works, or keeps its look. Editing a linked file gives a new result instead of a cached one.
- `3d.mesh.decimate` refuses models with a picture, because it would lose it. That now includes an `.obj`, whose picture was dropped without a word before.
- Utilities that take `Any`, such as `media.hash.checksum`, still get the original file.
- `store@1` keeps its version, and `put_folder` is an optional method of it. An older store keeps working for everything it can do today: models without links, and a `.gltf`, whose files go inside it.
- Only an `.obj` with files to keep needs the method. If the store does not have it, the run stops before any tool starts, with the error `store.unsupported`. Its `fix` says to update the store, or to use a `.glb` of the model. The model is never stored without its materials instead.

## Not covered

- A `.glb` or `.dae` that links to files outside itself.
- `3d.format.optimize` and `3d.format.compress` still refuse an `.obj` with an `.mtl`. Converting it to GLB first now keeps its look.

## Alternatives

- **Pass the original folder to the tools.** Tools could read outside the store, and the cache would miss edits to a picture.
- **Keep the files of a glTF beside it too.** Some tools only take a glTF that holds everything.
- **Only warn about an `.obj`.** This is honest, but the files are right there.
- **Make it `store@2`.** Every store would have to change at once, for a method that only one kind of file needs.

## Acceptance checks

The pull request that implements this adds `tests/test_linked_models.py`, which checks on Linux and Windows that:

- a `.gltf` with a `.bin` and pictures converts, and its result holds both
- an `.obj` keeps its colours and pictures, also when its materials are in a folder below it and when its paths are written with `\`
- an edit to a linked file gives a new result, and a model without links keeps its hash
- a link that leaves the folder, a web address and a file of the wrong kind are left out, and the run names each with the reason
- with a store that has no `put_folder`, a model without links and a `.gltf` with a `.bin` still work, and an `.obj` with an `.mtl` stops with `store.unsupported` and stores nothing
