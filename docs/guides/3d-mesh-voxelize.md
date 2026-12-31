# Voxelize a 3D mesh

`3d.mesh.voxelize` converts any 3D mesh into a blocky voxelized 3D model (retro / LEGO / Minecraft aesthetic) at a chosen grid resolution or explicit voxel pitch. Only exposed outer voxel faces are emitted, keeping the resulting mesh clean and lightweight.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `resolution` | integer (4–96) | `24` | About how many voxels span the mesh's longest axis (ignored when `pitch > 0`). |
| `pitch` | number (0–1000) | `0.0` | Explicit voxel cube size in model units (`0` derives pitch from `resolution`). |
| `fill_interior` | boolean | `false` | Fill the space enclosed by the surface with voxels, for a solid model. |
| `hollow` | boolean | `false` | Keep only a shell of about one voxel and empty the inside, also after `fill_interior`. |
| `format` | enum | `glb` | Output mesh format (`glb`, `stl`, `obj`, `ply`). |

Where two voxels would touch only along an edge, a neighbouring voxel is added so the result stays watertight.
