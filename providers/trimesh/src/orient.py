"""Which way up a model prints best."""
import math

import manifold3d
import numpy as np
import trimesh

MOST_SIDES = 500        # sides to try, the largest first; a smooth model has thousands of tiny ones
FLAT = 1e-4             # share of the model's size that still counts as lying on the plate


def _sides(corners):
    """The directions in which a model can stand: one for each flat side of the hull around it."""
    hull = manifold3d.Manifold.hull_points(corners).to_mesh64()
    hull = trimesh.Trimesh(np.asarray(hull.vert_properties)[:, :3], np.asarray(hull.tri_verts), process=False)
    if not len(hull.faces) or abs(hull.volume) < 1e-9 * np.linalg.norm(np.ptp(corners, axis=0)) ** 3:
        raise ValueError("the model is flat, so there is nothing to print")
    single = np.ones(len(hull.faces), dtype=bool)
    single[[face for side in hull.facets for face in side]] = False
    normals = np.vstack([np.reshape(hull.facets_normal, (-1, 3)), hull.face_normals[single]])
    areas = np.concatenate([hull.facets_area, hull.area_faces[single]])
    return hull.vertices, -normals[np.argsort(-areas, kind="stable")[:MOST_SIDES]]


def _measure(shape, hull, up, overhang):
    """What a print needs when it stands this way up."""
    levels = hull @ up
    low, height = float(levels.min()), float(np.ptp(levels))
    lean, above = -(shape.face_normals @ up), shape.triangles_center @ up - low      # lean: 0 is a wall, 1 a ceiling
    plate = (lean > 0.999) & (above < FLAT * np.linalg.norm(np.ptp(hull, axis=0)))
    hangs = (lean > math.sin(math.radians(overhang + 0.1))) & ~plate
    found = {"support_area": shape.area_faces[hangs].sum(),
             # The room between the overhangs and the plate. Supports that end on the model itself need less.
             "support_volume": (shape.area_faces * lean * above)[hangs].sum(),
             "height": height, "base_area": shape.area_faces[plate].sum()}
    return {name: float(f"{value:.6g}") for name, value in found.items()}


def choose(shape, now, goal, overhang):
    """The best direction to point upwards, with what the print needs before and after."""
    if not shape.is_winding_consistent:
        trimesh.repair.fix_normals(shape)
    if shape.is_watertight and shape.volume < 0:
        shape.invert()
    hull, ways = _sides(shape.vertices)
    before = _measure(shape, hull, now, overhang)
    tried = [(now, before)] + [(way, _measure(shape, hull, way, overhang)) for way in ways]
    # A side that hardly touches the plate does not hold a print.
    widest = max(found["base_area"] for _, found in tried)
    tried = [(way, found) for way, found in tried if found["base_area"] >= widest * 0.01]
    size = float(np.linalg.norm(np.ptp(hull, axis=0)))
    # Rounding in the file, which must stay far below any real overhang, also on a long and thin model.
    noise = {"support_volume": float(shape.area) * size * 1e-6, "height": size * 1e-6, "base_area": float(shape.area) * 1e-6}
    first = {"supports": "support_volume", "low": "height", "base": "base_area"}[goal]
    # Within 1% of the best is as good, so the next measure decides, and then the way the model stands now.
    for name in [first] + [name for name in noise if name != first]:
        sign = -1 if name == "base_area" else 1
        best = min(sign * found[name] for _, found in tried)
        tried = [(way, found) for way, found in tried if sign * found[name] <= best + abs(best) * 0.01 + noise[name]]
    return tried[0][0], before, tried[0][1]
