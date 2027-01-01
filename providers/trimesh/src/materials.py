"""Join the parts of a model into one shape, and give each part its own material back afterwards.

One mesh has one material. Making one out of several packs their pictures side by side, where a texture can no longer
repeat, and drops what is not a colour: relief, glow and see-through parts. So every triangle remembers its part.
"""
import numpy as np
import trimesh

OWNER = "cw_part"       # for each triangle, the part it came from


def join(parts):
    """One mesh with the corners and triangles of all parts. Every part needs a texture visual."""
    counts = [len(part.vertices) for part in parts]
    faces = np.vstack([part.faces + start for part, start in zip(parts, np.cumsum([0, *counts[:-1]]))])
    skins, shaded = [part.visual.uv for part in parts], ["vertex_normals" in part._cache for part in parts]
    uv = np.vstack([np.zeros((count, 2)) if skin is None else np.asarray(skin)[:, :2]
                    for skin, count in zip(skins, counts)])
    mesh = trimesh.Trimesh(np.vstack([part.vertices for part in parts]), faces, process=False,
                           vertex_normals=_normals(parts, shaded), visual=trimesh.visual.TextureVisuals(uv=uv))
    mesh.face_attributes[OWNER] = np.repeat(np.arange(len(parts)), [len(part.faces) for part in parts])
    mesh.metadata[OWNER] = [(part.visual.material, skin is not None, own) for part, skin, own in zip(parts, skins, shaded)]
    return mesh


def _normals(parts, shaded):
    """The shading the file came with, or None. A part without gets a stand-in, which split() leaves out again."""
    if any(shaded):
        return np.vstack([part.vertex_normals if own else np.tile((0.0, 0.0, 1.0), (len(part.vertices), 1))
                          for part, own in zip(parts, shaded)])
    return None


def owners(mesh, added):
    """The part of every triangle once `added` ones follow, or None. A filled hole continues the part at its edge."""
    known = mesh.face_attributes.get(OWNER)
    if known is None:
        return None
    of_corner = np.zeros(len(mesh.vertices), dtype=np.int64)
    of_corner[mesh.faces] = known[:, None]
    return np.concatenate([known, of_corner[added[:, 0]]])


def split(mesh):
    """The parts of a joined mesh, each with its own material, or None for any other mesh."""
    looks = mesh.metadata.get(OWNER)
    if looks is None:
        return None
    normals = mesh.vertex_normals if "vertex_normals" in mesh._cache else None
    parts = []
    for index, (material, has_uv, shaded) in enumerate(looks):
        faces = mesh.faces[mesh.face_attributes[OWNER] == index]
        if not len(faces):
            continue
        used, corners = np.unique(faces, return_inverse=True)
        skin = trimesh.visual.TextureVisuals(uv=mesh.visual.uv[used] if has_uv else None, material=material)
        parts.append(trimesh.Trimesh(mesh.vertices[used], corners.reshape(-1, 3), process=False, visual=skin,
                                     vertex_normals=normals[used] if shaded and normals is not None else None))
    return parts
