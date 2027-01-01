# 3D, animation and materials: utility map

This domain covers `3d.*`, `animation.*` and `material.*`. Blender (run headless as a separate process) is the anchor for conversion, rendering, unwrapping, baking and remeshing; trimesh, Open3D and glTF-Transform cover mesh analysis, point clouds and glTF delivery with permissive licences. The remaining utilities are filled by one specialist each (ThorVG for Lottie rendering, TRELLIS for 3D generation, Marigold for PBR maps, MaterialX and KTX-Software for materials and textures).

## Utilities

### `3d.*`

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `3d.format.convert` | P0 | Blender | blender -b -P script: bpy.ops.wm.FMT_import / FMT_export (FBX, OBJ, STL, PLY, glTF, USD, Alembic); 3MF is not built in |
| `3d.format.validate` | P1 | glTF-Transform | gltf-transform validate in.glb (wraps Khronos glTF-Validator) |
| `3d.format.optimize` | P0 | glTF-Transform | gltf-transform optimize in.glb out.glb (or prune/dedup/weld/instance/resample individually) |
| `3d.format.compress` | P0 | glTF-Transform | gltf-transform draco/meshopt in.glb out.glb |
| `3d.analyze.inspect` | P0 | trimesh | trimesh.load(); mesh.is_watertight, is_winding_consistent, bounds, euler_number; scene.graph |
| `3d.analyze.measure` | P1 | trimesh | mesh.volume, mesh.area, mesh.bounding_box(_oriented).extents, mesh.center_mass |
| `3d.mesh.repair` | P1 | trimesh | trimesh.repair.fix_normals / fix_winding / fill_holes, mesh.merge_vertices(), update_faces(nondegenerate_faces()) |
| `3d.mesh.decimate` | P0 | glTF-Transform | gltf-transform simplify --ratio R --error E (meshoptimizer simplifier) |
| `3d.mesh.remesh` | P2 | Blender | bpy Remesh modifier (VOXEL) or bpy.ops.object.quadriflow_remesh |
| `3d.mesh.boolean` | P1 | trimesh | trimesh.boolean.union/difference/intersection(engine='manifold') (manifold3d backend) |
| `3d.mesh.transform` | P0 | trimesh | mesh.apply_translation/apply_scale/apply_transform; mesh.principal_inertia_transform |
| `3d.uv.unwrap` | P1 | Blender | bpy.ops.uv.smart_project + bpy.ops.uv.pack_islands (or lightmap_pack) |
| `3d.texture.compress` | P1 | glTF-Transform | gltf-transform etc1s/uastc/webp/resize in.glb out.glb (KTX2 needs KTX-Software 'ktx' on PATH) |
| `3d.texture.bake` | P2 | Blender | bpy.ops.object.bake(type='COMBINED'/'AO'/'NORMAL'/'DIFFUSE') with Cycles |
| `3d.render.still` | P0 | Blender | blender -b -P script: import, frame camera, bpy.ops.render.render(write_still=True) with EEVEE or Cycles |
| `3d.render.turntable` | P1 | Blender | bpy: camera parented to rotating empty, animation render to FFmpeg/PNG sequence |
| `3d.render.thumbnail` | P0 | Blender | same script as 3d.render.still at low resolution and samples (EEVEE) |
| `3d.pointcloud.downsample` | P1 | Open3D | pcd.voxel_down_sample(voxel_size) / uniform_down_sample(k) |
| `3d.pointcloud.estimate-normals` | P1 | Open3D | pcd.estimate_normals(KDTreeSearchParamHybrid); orient_normals_consistent_tangent_plane |
| `3d.pointcloud.clean` | P2 | Open3D | pcd.remove_statistical_outlier / remove_radius_outlier |
| `3d.pointcloud.reconstruct-surface` | P1 | Open3D | TriangleMesh.create_from_point_cloud_poisson (or ball_pivoting / alpha_shape) |
| `3d.generate.from-depth` | P2 | Open3D | RGBDImage.create_from_color_and_depth + PointCloud.create_from_rgbd_image, then Poisson for a mesh |
| `3d.generate.from-photos` | P2 | COLMAP | colmap automatic_reconstructor --image_path ... --workspace_path ... (dense + Poisson/Delaunay mesh needs CUDA) |
| `3d.generate.from-image` | P1 | TRELLIS | TrellisImageTo3DPipeline with microsoft/TRELLIS-image-large, postprocessing_utils.to_glb (NVIDIA GPU) |
| `3d.generate.from-text` | P2 | TRELLIS | TrellisTextTo3DPipeline with microsoft/TRELLIS-text-xlarge, to_glb (NVIDIA GPU) |
| `3d.texture.generate` | P2 | **gap** | none: see gaps |
| `3d.rig.auto-rig` | P2 | UniRig | UniRig launch scripts: generate_skeleton.sh then generate_skin.sh then merge.sh (VAST-AI/UniRig weights, GPU) |
| `3d.animate.retarget` | P2 | **gap** | none: see gaps |
| `3d.print.slice` | P2 | PrusaSlicer | prusa-slicer --export-gcode --load profile.ini model.stl -o out.gcode (separate process, AGPL) |

### `animation.*`

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `animation.render.video` | P0 | ThorVG | tvg-lottie2gif for GIF; ThorVG Animation API (thorvg-python) renders frames piped to FFmpeg for MP4/WebM |
| `animation.render.frames` | P1 | ThorVG | ThorVG Animation.frame(n) + SwCanvas draw, saved via thorvg-python get_pillow() |
| `animation.lottie.optimize` | P1 | lottie-compress | lottie-compress (npm) processes the JSON and recompresses embedded png/webp/jpeg assets |
| `animation.lottie.convert` | P1 | python-lottie | lottie_convert.py in.json out.lottie/out.tgs/out.svg (separate process, AGPL) |
| `animation.sprite.pack` | P1 | Free Texture Packer (core + cli) | free-tex-packer-cli --project or free-tex-packer-core packAsync(images, {packer:'MaxRectsBin', exporter:'JsonHash'}) |
| `animation.sprite.unpack` | P2 | FFmpeg | ffmpeg -i sheet.png -vf untile=COLSxROWS frame_%03d.png |
| `animation.keyframe.interpolate` | P2 | **gap** | none: see gaps |
| `animation.rig-2d.from-image` | P2 | **gap** | none: see gaps |

### `vector.*` (filed under vector by the input rule)

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `vector.convert.to-lottie` | P2 | python-lottie | lottie_convert.py in.svg out.json (separate process, AGPL) |

### `material.*`

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `material.pbr.from-image` | P1 | Marigold | diffusers MarigoldIntrinsicsPipeline (prs-eth/marigold-iid-appearance-v1-1), MarigoldNormalsPipeline (marigold-normals-v1-1), MarigoldDepthPipeline for height |
| `material.texture.make-tileable` | P1 | img2texture | img2texture in.jpg out.jpg --overlap 0.25 |
| `material.texture.channel-pack` | P2 | libvips | vips bandjoin "ao.png rough.png metal.png" orm.png |
| `material.convert.ktx2` | P1 | KTX-Software | ktx create --format R8G8B8A8_SRGB --encode basis-lz --generate-mipmap in.png out.ktx2 |
| `material.generate.procedural` | P2 | Blender | bpy: build procedural shader node graph from a preset, bake each channel to image (Cycles bake) |
| `material.convert.shading-model` | P2 | MaterialX | MaterialX Python: mx.loadLibraries + translateShader / ShaderTranslator.translateAllMaterials(doc, target) |
| `material.texture.bake` | P2 | MaterialX | MaterialX TextureBaker (MaterialXRenderGlsl, baker.bakeAllMaterials) / MaterialXView --bakeFilename |

## Projects

| Project | Code licence | Weights licence | Activity | Role | Reason |
|---|---|---|---|---|---|
| [Blender](https://github.com/blender/blender) | GPL-3.0-or-later | none | 23919★, pushed 2026-12-18, v5.3.1 (tag) | chosen (8) | Broadest 3D tool: reads/writes FBX and USD, renders, unwraps, bakes and remeshes headless via blender -b -P Risk: GPL: run only as a separate process (blender -b); large install (~1 GB); GPU optional for Cycles. |
| [trimesh](https://github.com/mikedh/trimesh) | MIT | none | 3772★, pushed 2026-12-18, 5.2.5 | chosen (5) | Lightweight, permissive reference library for inspecting, measuring, transforming and boolean ops on meshes Risk: repair is basic (no robust manifold remeshing). |
| [Open3D](https://github.com/isl-org/Open3D) | MIT | none | 14356★, pushed 2026-12-13, v0.20.0 | chosen (5) | Standard permissive point cloud library: downsampling, normals, outliers, Poisson reconstruction, RGB-D Risk: large wheel; no LAS/LAZ support. |
| [glTF-Transform](https://github.com/donmccurdy/glTF-Transform) | MIT | none | 2181★, pushed 2026-12-10, v4.5.1 (npm 4.5.1) | chosen (5) | Reference glTF pipeline tool; bundles meshoptimizer simplify/compress, Draco, KTX2 and WebP in one CLI Risk: KTX2 needs KTX-Software binaries on PATH; glTF only. |
| [TRELLIS](https://github.com/microsoft/TRELLIS) | MIT | MIT (microsoft/TRELLIS-image-large, microsoft/TRELLIS-text-xlarge) | 14605★, pushed 2026-10-27, none (no releases) | chosen (2) | One project covers image-to-3D and text-to-3D with MIT code and MIT weights Risk: NVIDIA GPU (16 GB+) required; heavy CUDA build; no packaged release. |
| [ThorVG](https://github.com/thorvg/thorvg) | MIT | none | 1966★, pushed 2026-12-18, v1.1.4 | chosen (2) | Fast permissive Lottie renderer with high spec conformance; same engine as LottieFiles dotLottie players Risk: MP4/WebM needs FFmpeg for encoding. |
| [python-lottie](https://gitlab.com/mattbas/python-lottie) | AGPL-3.0-or-later | none | 135★, pushed 2026-04-15, v0.7.2 (2025-05-01) | chosen (2) | Only maintained converter between Lottie, dotLottie, TGS and SVG with a CLI (lottie_convert.py) Risk: AGPL: separate process only; hosted on GitLab (not GitHub); small maintainer team. |
| [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX) | Apache-2.0 | none | 2335★, pushed 2026-12-14, v1.39.6 | chosen (2) | ASWF material standard; shader translation and texture baking built in Risk: baking/rendering needs an OpenGL context (headless via EGL/OSMesa). |
| [COLMAP](https://github.com/colmap/colmap) | BSD-3-Clause | none | 13476★, pushed 2026-12-17, 4.2.1 | chosen (1) | De facto standard structure-from-motion and MVS pipeline with a full CLI Risk: dense reconstruction needs CUDA; some dependencies have other licenses. |
| [UniRig](https://github.com/VAST-AI-Research/UniRig) | MIT | MIT (VAST-AI/UniRig) | 2661★, pushed 2026-06-04, none (no releases) | chosen (1) | Only maintained permissive auto-rigging model covering skeleton and skinning for arbitrary meshes Risk: GPU required; research code, no release; output quality varies by mesh. |
| [PrusaSlicer](https://github.com/prusa3d/PrusaSlicer) | AGPL-3.0 | none | 9570★, pushed 2026-12-16, version_2.9.8 | chosen (1) | Mature slicer with a documented CLI and printer profiles Risk: AGPL: separate process only; large GUI-bundled install. |
| [lottie-compress](https://github.com/fancy-lottie/lottie-compress) | MIT | none | 77★, pushed 2026-09-10, 1.3.0 (npm) | chosen (1) | Maintained, focused Lottie size reducer; most gains come from recompressing embedded images Risk: small project; npm lists ISC while GitHub repo is MIT; little gain on pure-vector files. |
| [Free Texture Packer (core + cli)](https://github.com/odrick/free-tex-packer-core) | MIT | none | 152★, pushed 2026-11-24, 0.5.0 (npm core); cli 0.4.1 | chosen (1) | Open-source TexturePacker equivalent: MaxRects packing, trimming, JSON/Phaser/Pixi/Unity exporters Risk: small project (152 stars core, 26 cli). |
| [FFmpeg](https://github.com/FFmpeg/FFmpeg) | LGPL-2.1-or-later | none | 69799★, pushed 2026-12-18, n8.1.4 (tag) | chosen (1) | Already chosen elsewhere; untile/tile filters split and build grid sprite sheets Risk: GPL if built with GPL components (e.g. libx264); use as separate process. |
| [Marigold](https://github.com/prs-eth/Marigold) | Apache-2.0 | OpenRAIL++ (prs-eth/marigold-iid-appearance-v1-1, marigold-normals-v1-1, marigold-depth-v1-1) | 3275★, pushed 2026-09-06, v0.1.5 (tag) | chosen (1) | One model family gives albedo, roughness, metallic, normals and depth; in diffusers, commercially usable weights Risk: OpenRAIL++ weights carry use restrictions (commercial use allowed); GPU recommended; no AO map. |
| [img2texture](https://github.com/rtmigo/img2texture) | MIT | none | 113★, pushed 2023-10-07, 1.1.2.post2 | chosen (1) | Simple, permissive CLI that blends edges into seamless tiles Risk: no commits since 2023 (fails the 12-month activity rule; small and feature-complete, easy to replace with libvips code). |
| [libvips](https://github.com/libvips/libvips) | LGPL-2.1 | none | 11900★, pushed 2026-12-18, v8.19.0 | chosen (1) | Already chosen elsewhere; bandjoin/extract_band do channel packing in one command Risk: LGPL: dynamic linking or CLI use. |
| [KTX-Software](https://github.com/KhronosGroup/KTX-Software) | Apache-2.0 | none | 1433★, pushed 2026-12-17, v4.4.2 | chosen (1) | Khronos reference KTX2/Basis Universal encoder; also required by glTF-Transform for KTX2 Risk: some bundled third-party code under other permissive licenses. |

## Gaps

- `3d.texture.generate`: Paint textures onto an existing untextured mesh from a prompt or image. Best models (Hunyuan3D-Paint) have restrictive weights licences; no maintained permissive option found.
- `3d.animate.retarget`: Transfer an animation clip from one skeleton to another. No maintained, headless, permissive retargeter; Blender add-ons (Rokoko, Diffeomorphic) are UI-oriented and need bone-mapping work.
- `animation.keyframe.interpolate`: Generate in-between frames between two 2D keyframe drawings. ToonCrafter has unclear weights licence and is inactive; generic frame interpolation (RIFE/FILM) belongs to video.*
- `animation.rig-2d.from-image`: Animate a character from a single drawing. Animated Drawings (MIT) is archived; no maintained replacement found.
- `animation.convert.from-aep`: Convert After Effects projects to Lottie. Bodymovin needs After Effects itself; no headless open-source path. Not listed as a utility.

## Considered, not chosen

- **Assimp** (BSD-3-Clause; 13392★, pushed 2026-12-18): Permissive, reads 40+ formats, but export (FBX, glTF) is weaker than Blender and has no USD export
- **meshoptimizer / gltfpack** (MIT; 9548★, pushed 2026-12-13): Used through glTF-Transform already; gltfpack is a one-shot alternative
- **Manifold** (Apache-2.0; 2504★, pushed 2026-12-18): Used as trimesh's boolean engine; direct use adds nothing for now
- **xatlas** (MIT; 2662★, pushed 2024-06-16): Good permissive unwrapper, but inactive since 2024-06 and Blender already covers unwrapping
- **glTF-Validator** (Apache-2.0; 503★, pushed 2026-11-24): Wrapped by glTF-Transform validate; no need to integrate separately
- **OpenUSD** (TOST-1.0 (Apache-2.0 variant); 7734★, pushed 2026-12-16): Could add USD-specific tools (usdcat, usdzip, usdchecker); Blender covers conversion for now
- **F3D** (BSD-3-Clause; 5204★, pushed 2026-12-17): Light permissive viewer/thumbnailer; could replace Blender for fast previews
- **PyMeshLab** (GPL-3.0; 1007★, pushed 2026-02-03): Strongest mesh filter set, but GPL in-process Python library
- **PyMeshFix** (GPL-3.0; 413★, pushed 2026-11-01): Makes meshes watertight robustly; GPL so would need a process wrapper
- **CoACD** (MIT; 1242★, pushed 2026-12-03): Could add collision-mesh convex decomposition for games and physics
- **OpenMVS** (AGPL-3.0; 4359★, pushed 2026-12-12): Better meshing/texturing after COLMAP, but AGPL
- **AliceVision (Meshroom)** (MPL-2.0; 3559★, pushed 2026-12-18): Full photogrammetry with texturing; larger bundle than COLMAP
- **TRELLIS.2** (MIT, weights MIT (microsoft/TRELLIS.2-4B); 13784★, pushed 2026-06-05): Newer, higher-quality image-to-3D from the same team; could replace TRELLIS for from-image
- **TripoSR** (MIT, weights MIT (stabilityai/TripoSR); 7713★, pushed 2026-06-04): Fast, small image-to-3D; lower quality than TRELLIS
- **Hunyuan3D 2.1** (Tencent Hunyuan Community License, weights tencent-hunyuan-community (tencent/Hunyuan3D-2.1); 4783★, pushed 2025-10-17): Strong shape + texture painting, but weights licence excludes EU/UK/South Korea and caps large users
- **Stable Fast 3D** (Stability AI Community License, weights stabilityai-ai-community (stabilityai/stable-fast-3d); 2008★, pushed 2025-01-22): Fast, but revenue-capped licence and no activity in 12+ months
- **Rokoko Studio Live for Blender** (LGPL-3.0; 542★, pushed 2026-11-12): Has a retargeting panel; could fill retarget via blender -b, but headless use is untested
- **rlottie** (MIT (with bundled parts under other licences); 1460★, pushed 2026-09-30): Older Lottie renderer; ThorVG has better spec coverage and activity
- **dotLottie web/rs** (MIT; 981★, pushed 2026-12-17): Player built on ThorVG; ThorVG directly is simpler for headless rendering
- **relottie** (MIT; 69★, pushed 2026-12-15): Plugin-based Lottie AST tooling; could host recolour/retime edits later
- **Animated Drawings** (MIT; 12812★, pushed 2025-09-03): Exactly the drawing-to-animation utility, but archived
- **ToonCrafter** (Apache-2.0, weights unspecified on Hugging Face (Doubiiu/ToonCrafter); README says research exploration; 6099★, pushed 2025-03-19): Cartoon in-betweening model, but weights licence unclear and inactive since 2025-03
- **DeepBump** (GPL-3.0, weights GPL-3.0 (ONNX weights in repo); 1444★, pushed 2025-03-17): Normal/height from a photo with CLI, but GPL and inactive since 2025-03
- **Material Maker** (MIT; 6563★, pushed 2026-12-05): Rich procedural material library with CLI export of .ptex graphs; could replace Blender for procedural textures
- **materialxgltf** (MIT; 9★, pushed 2026-08-26): glTF <-> MaterialX file conversion; very small project
- **texture-synthesis** (Apache-2.0; 1818★, pushed 2023-01-22): Example-based synthesis and tiling, but archived

## Taxonomy notes

Add a `print` group under 3d (3d.print.slice, later 3d.print.check). 3d.generate.from-image, from-depth and from-photos take Image inputs but are filed under 3d.generate on purpose: the output type is the point of the utility; adopt this as a documented exception for generation-from-media. glTF-specific operations (optimize, compress, validate) sit in 3d.format rather than a separate gltf group, since glTF is the 3d interchange format. SVG-to-Lottie is filed as vector.convert.to-lottie by the input rule; it is listed here because this domain owns the Lottie tooling. material.texture.* operates on Image inputs that are texture maps; keep them under material because intent is texturing, or move channel-pack and make-tileable to image.* if stewards prefer strict input placement. Texture atlas packing is served by animation.sprite.pack (same operation). Consider `animation.lottie.edit` (recolour, retime, replace text) and a `splat` group (Gaussian splat training and conversion) later.

Facts verified on 2026-12-18 via the GitHub API, GitLab API, npm, PyPI and Hugging Face model cards.
