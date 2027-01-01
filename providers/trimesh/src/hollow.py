"""Hollow a watertight 3D mesh into a thin-walled shell using manifold CSG."""
import math
import numpy as np
import manifold3d
import trimesh


def _to_manifold(mesh):
    faces = np.asarray(mesh.faces, dtype=np.uint64)
    if mesh.volume < 0:
        faces = faces[:, ::-1]
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    data = manifold3d.Mesh64(
        vert_properties=np.ascontiguousarray(verts, np.float64),
        tri_verts=np.ascontiguousarray(faces, np.uint64),
    )
    data.merge()
    solid = manifold3d.Manifold(data)
    if solid.status() != manifold3d.Error.NoError or solid.is_empty():
        raise ValueError("the model is not a clean solid. Run 3d.mesh.repair on it first")
    return solid


def _cavity(outer, wall):
    """The inside of the solid that is at least one wall away from its surface, whatever its shape."""
    # Details far smaller than the wall do not matter inside, and erosion time grows with the number of faces.
    inside = outer.simplify(wall * 0.05).minkowski_difference(manifold3d.Manifold.sphere(wall, 16))
    return inside.simplify(wall * 0.02)


def _drain_cylinder(bounds, wall_thickness, diameter, axis):
    radius = diameter / 2.0
    center = (bounds[0] + bounds[1]) / 2.0
    # Extend from well below the outer bottom wall into the inner cavity
    depth = wall_thickness * 3.0
    cyl = manifold3d.Manifold.cylinder(depth, radius, radius, quality=32, center=True)
    if axis == "z":
        pos = (float(center[0]), float(center[1]), float(bounds[0][2] + wall_thickness * 0.5))
    elif axis == "y":
        cyl = cyl.rotate([90.0, 0.0, 0.0])
        pos = (float(center[0]), float(bounds[0][1] + wall_thickness * 0.5), float(center[2]))
    else:
        cyl = cyl.rotate([0.0, 90.0, 0.0])
        pos = (float(bounds[0][0] + wall_thickness * 0.5), float(center[1]), float(center[2]))
    return cyl.translate(pos)


def build(mesh, settings):
    """Return (hollow_trimesh, props_dict) for a watertight input mesh."""
    wall = float(settings.get("wall_thickness", 0.15))
    hole = float(settings.get("drain_hole", 0.0))
    axis = str(settings.get("hole_axis", "z")).lower()

    if not math.isfinite(wall) or not (0.01 <= wall <= 50.0):
        raise ValueError("wall_thickness must be between 0.01 and 50.0")
    if not math.isfinite(hole) or not (0.0 <= hole <= 50.0):
        raise ValueError("drain_hole must be between 0.0 and 50.0")
    if axis not in ("x", "y", "z"):
        raise ValueError(f"hole_axis must be 'x', 'y', or 'z', got {axis!r}")

    welded = mesh.copy()
    welded.merge_vertices()
    if not (welded.is_watertight and welded.is_winding_consistent):
        raise ValueError("the model is not a closed solid, so it cannot be hollowed. Run 3d.mesh.repair on it first")

    bounds = np.asarray(welded.bounds, dtype=np.float64)
    extents = bounds[1] - bounds[0]
    min_extent = float(np.min(extents))
    if wall * 2.0 >= min_extent * 0.98:
        raise ValueError(
            f"wall_thickness ({wall}) is too thick for a model whose smallest dimension is {min_extent:.4f}; "
            f"use less than {min_extent / 2.0:.4f}"
        )

    outer = _to_manifold(welded)
    orig_vol = float(outer.volume())

    inner = _cavity(outer, wall)
    if inner.is_empty():
        raise ValueError(f"wall_thickness ({wall}) leaves no room inside this model; use a thinner wall")

    shell = outer - inner
    if hole > 0.0:
        other_axes = [i for i, name in enumerate(("x", "y", "z")) if name != axis]
        max_hole = float(min(extents[other_axes[0]], extents[other_axes[1]])) - 2.0 * wall
        if hole >= max_hole:
            raise ValueError(
                f"drain_hole ({hole}) is too wide for the interior cavity ({max_hole:.4f}); use a smaller diameter"
            )
        drain = _drain_cylinder(bounds, wall, hole, axis)
        if (drain ^ inner).is_empty():
            raise ValueError(
                "the drain hole would not reach the hollow inside, because the model is not hollow above the middle "
                "of its lowest side. Pick another hole_axis or set drain_hole to 0"
            )
        shell = shell - drain

    # Corners that nearly touch become one when a file rounds them, which would tear the surface open.
    shell = shell.with_precision(max(wall * 1e-3, float(np.max(extents)) * 1e-6)).remove_degenerates()

    if shell.is_empty():
        raise ValueError("hollowing removed the entire model; reduce wall_thickness or drain_hole")

    out_vol = float(shell.volume())
    data = shell.to_mesh64()
    verts = np.asarray(data.vert_properties)[:, :3]
    faces = np.asarray(data.tri_verts, dtype=np.int64)
    result = trimesh.Trimesh(verts, faces, process=False)
    result.merge_vertices()

    saved_pct = round((1.0 - out_vol / orig_vol) * 100.0, 2) if orig_vol > 0 else 0.0
    props = {
        "wall_thickness": round(wall, 6),
        "drain_hole": round(hole, 6),
        "original_volume": round(orig_vol, 6),
        "hollow_volume": round(out_vol, 6),
        "material_saved_pct": saved_pct,
        "watertight": bool(result.is_watertight),
    }
    return result, props
