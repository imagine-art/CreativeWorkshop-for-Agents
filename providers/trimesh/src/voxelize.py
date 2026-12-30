"""Voxelize a 3D mesh into crisp cubic voxel geometry using pure NumPy + trimesh."""
from collections import deque

import numpy as np
import trimesh


def _fill_interior(occ):
    """Fill enclosed interior cavities of a 3D boolean occupancy grid via exterior BFS."""
    nx, ny, nz = occ.shape
    padded = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
    padded[1:-1, 1:-1, 1:-1] = occ
    outside = np.zeros_like(padded, dtype=bool)
    outside[0, 0, 0] = True
    q = deque([(0, 0, 0)])
    sx, sy, sz = padded.shape
    while q:
        x, y, z = q.popleft()
        for dx, dy, dz in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
            nx2, ny2, nz2 = x + dx, y + dy, z + dz
            if 0 <= nx2 < sx and 0 <= ny2 < sy and 0 <= nz2 < sz:
                if not outside[nx2, ny2, nz2] and not padded[nx2, ny2, nz2]:
                    outside[nx2, ny2, nz2] = True
                    q.append((nx2, ny2, nz2))
    return ~outside[1:-1, 1:-1, 1:-1]


def _hollow(occ):
    """Keep a one-voxel shell: drop voxels whose 26 neighbours (faces, edges, corners) are all occupied."""
    interior = np.pad(occ, 1)
    for axis in range(3):
        interior = interior & np.roll(interior, 1, axis) & np.roll(interior, -1, axis)
    return occ & ~interior[1:-1, 1:-1, 1:-1]


def _close_diagonals(occ, enclosed):
    """Fill beside voxels that touch only along an edge, which no watertight surface can pass through.

    Cells inside the model (`enclosed`) are filled first, so the outside keeps its look where possible.
    """
    occ = occ.copy()
    changed = True
    while changed:
        changed = False
        for axis in range(3):
            grid, inside = np.moveaxis(occ, axis, 2), np.moveaxis(enclosed, axis, 2)
            corners = [(slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None)),
                       (slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))]
            for a, b, c, d in (corners, corners[2:] + corners[:2]):
                gap = grid[a] & grid[b] & ~grid[c] & ~grid[d]
                if not gap.any():
                    continue
                changed = True
                in_c, in_d = inside[c], inside[d]
                grid[c] |= gap & (in_c | ~in_d)
                grid[d] |= gap & (in_d | ~in_c)
    return occ


def _exposed_box_mesh(occ, pitch, translation):
    """Build a clean, watertight triangle mesh of only the exposed voxel faces."""
    if not np.any(occ):
        raise ValueError("voxelization produced no occupied voxels; try a higher resolution or smaller pitch")

    origin = np.asarray(translation, dtype=np.float64) - 0.5 * pitch

    faces_spec = [
        (0, -1, [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        (0, +1, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        (1, -1, [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        (1, +1, [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        (2, -1, [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
        (2, +1, [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    ]

    verts_list = []
    tris_list = []
    vert_offset = 0

    for axis, delta, corners in faces_spec:
        shifted = np.zeros_like(occ)
        if axis == 0:
            if delta == -1:
                shifted[1:, :, :] = occ[:-1, :, :]
            else:
                shifted[:-1, :, :] = occ[1:, :, :]
        elif axis == 1:
            if delta == -1:
                shifted[:, 1:, :] = occ[:, :-1, :]
            else:
                shifted[:, :-1, :] = occ[:, 1:, :]
        else:
            if delta == -1:
                shifted[:, :, 1:] = occ[:, :, :-1]
            else:
                shifted[:, :, :-1] = occ[:, :, 1:]

        exposed = occ & ~shifted
        coords = np.argwhere(exposed)
        if len(coords) == 0:
            continue

        n = len(coords)
        c_arr = np.asarray(corners, dtype=np.float64)
        quad_v = (coords[:, None, :] + c_arr[None, :, :]) * pitch + origin[None, None, :]
        verts_list.append(quad_v.reshape(-1, 3))

        idx = np.arange(n, dtype=np.int64) * 4 + vert_offset
        t1 = np.stack([idx, idx + 1, idx + 2], axis=1)
        t2 = np.stack([idx, idx + 2, idx + 3], axis=1)
        tris_list.append(np.vstack([t1, t2]))
        vert_offset += n * 4

    vertices = np.vstack(verts_list)
    faces = np.vstack(tris_list)
    out = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    return out


def voxelize_mesh(mesh, settings):
    extents = np.asarray(mesh.extents, dtype=np.float64)
    max_extent = float(np.max(extents)) if extents.size else 0.0
    if max_extent <= 0.0 or not np.isfinite(max_extent):
        raise ValueError("mesh has zero extent and cannot be voxelized")

    resolution = max(4, min(96, int(settings.get("resolution", 24))))
    explicit_pitch = float(settings.get("pitch", 0.0))
    fill_interior = bool(settings.get("fill_interior", False))
    hollow = bool(settings.get("hollow", False))

    if explicit_pitch > 0.0:
        pitch = explicit_pitch
        if max_extent / pitch > 160:
            raise ValueError(
                f"pitch {pitch:g} is too small for mesh extent {max_extent:g} (would exceed 160 voxels along longest axis)"
            )
    else:
        pitch = max_extent / float(resolution)

    grid = mesh.voxelized(pitch=pitch)
    shape = tuple(int(x) for x in grid.shape)
    occ = np.zeros(shape, dtype=bool)
    indices = np.asarray(grid.sparse_indices, dtype=np.int64)
    if len(indices) > 0:
        occ[indices[:, 0], indices[:, 1], indices[:, 2]] = True

    filled = _fill_interior(occ)
    if fill_interior:
        occ = filled
    if hollow:
        occ = _hollow(occ)
    occ = _close_diagonals(occ, filled)

    voxel_count = int(np.count_nonzero(occ))
    actual_pitch = float(grid.pitch[0]) if np.ndim(grid.pitch) > 0 else float(grid.pitch)
    result = _exposed_box_mesh(occ, actual_pitch, grid.translation)
    props = {
        "voxel_count": voxel_count,
        "pitch": round(actual_pitch, 6),
        "grid_shape": list(shape),
        "faces": int(len(result.faces)),
        "vertices": int(len(result.vertices)),
    }
    return result, props
