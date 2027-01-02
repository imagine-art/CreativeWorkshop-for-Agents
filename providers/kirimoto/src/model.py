"""Read a 3D model and set it up for printing: upright, in millimetres and in the middle of the plate."""
import os
from collections import defaultdict, deque

import assimp_py
import numpy as np
from manifold3d import Error, Manifold, Mesh, OpType

from stop import Stop

REPAIR = "run 3d.mesh.repair on the model first"


class Model:
    """Corners and the triangles between them."""

    def __init__(self, points, faces):
        self.points, self.faces = points, faces

    @property
    def triangles(self):
        return self.points[self.faces]

    @property
    def bounds(self):
        return self.triangles.min((0, 1)), self.triangles.max((0, 1))

    @property
    def size(self):
        low, high = self.bounds
        return high - low

    @property
    def volume(self):
        return _volume(self.triangles)


def _volume(triangles):
    a, b, c = (triangles[:, i] for i in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def _load(path):
    scene = assimp_py.import_file(path, assimp_py.Process_Triangulate)
    found = []

    def walk(node, above):
        place = above @ np.array(node.transformation, dtype=float).reshape(4, 4)
        for index in node.mesh_indices:
            mesh = scene.meshes[index]
            points = np.array(mesh.vertices, dtype=float).reshape(-1, 3) @ place[:3, :3].T + place[:3, 3]
            corners = points[np.array(mesh.indices, dtype=np.int64).reshape(-1, 3)]
            # A mirrored copy of a part comes out with its inside on the outside.
            found.append(corners[:, ::-1] if np.linalg.det(place[:3, :3]) < 0 else corners)
        for child in node.children:
            walk(child, place)

    walk(scene.root_node, np.eye(4))
    corners = np.concatenate(found) if found else np.zeros((0, 3, 3))
    # Files repeat a corner for every triangle, or at every seam of the texture.
    points, faces = np.unique(corners.reshape(-1, 3).astype(np.float32), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    a, b, c = faces.T
    return Model(points.astype(float), faces[(a != b) & (b != c) & (a != c)])


def _edges(faces):
    """Every side of every triangle, from corner to corner."""
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def _closed(faces):
    """Does every edge belong to an even number of triangles, and do those agree which side is out?"""
    edges = _edges(faces)
    _, which, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    way = np.bincount(which.ravel(), weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    return bool((count % 2 == 0).all()), bool((way == 0).all())


def _patched(faces):
    """Closes holes of three or four edges, which is what a lost triangle leaves."""
    edges = {tuple(edge) for edge in _edges(faces).tolist()}
    after = defaultdict(list)
    for a, b in edges:
        if (b, a) not in edges:
            after[b].append(a)          # the new triangle runs the other way along the edge
    added = []
    for start in list(after):
        loop = [start]
        while len(loop) <= 4 and len(after[loop[-1]]) == 1 and after[loop[-1]][0] != start:
            loop.append(after[loop[-1]][0])
        if 3 <= len(loop) <= 4 and after[loop[-1]] == [start]:
            added += [[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)]
            for corner in loop:
                after[corner] = []
    return np.concatenate([faces, added]) if added else faces


def _agreed(model):
    """Turns triangles over until neighbours agree which side is out, and out is out for each part."""
    faces = model.faces.copy()
    beside = defaultdict(list)
    for n, (a, b) in enumerate(_edges(faces).tolist()):
        beside[min(a, b), max(a, b)].append((n % len(faces), a < b))
    near = defaultdict(list)
    for sides in beside.values():
        if len(sides) == 2:
            (one, up), (two, also) = sides
            near[one].append((two, up == also))
            near[two].append((one, up == also))
    turn = np.full(len(faces), -1)
    for first in range(len(faces)):
        if turn[first] >= 0:
            continue
        turn[first], part, queue = 0, [first], deque([first])
        while queue:
            face = queue.popleft()
            for other, same in near[face]:
                if turn[other] < 0:
                    turn[other] = turn[face] ^ same
                    part.append(other)
                    queue.append(other)
        part = np.array(part)
        over = part[turn[part] == 1]
        faces[over] = faces[over][:, ::-1]
        if _volume(model.points[faces[part]]) < 0:
            faces[part] = faces[part][:, ::-1]
    return Model(model.points, faces)


def _joined(model):
    """One solid from parts that overlap. Walls inside of another part would print as walls."""
    def solid(points, faces):
        return Manifold(Mesh(points.astype(np.float32), faces.astype(np.uint32)))

    def inside(a, b):
        return all(x >= y for x, y in zip(a[:3], b[:3])) and all(x <= y for x, y in zip(a[3:], b[3:]))

    whole = solid(model.points, model.faces)
    if whole.status() != Error.NoError:
        return model
    parts = whole.decompose()
    if len(parts) < 2:
        return model
    boxes = [part.bounding_box() for part in parts]
    hollows = [n for n, part in enumerate(parts) if part.volume() < 0]
    bodies = [n for n in range(len(parts)) if n not in hollows]
    # A part that is inside out is the wall of a hollow when it sits in another part, and a mistake when it does not.
    wrong = [n for n in hollows if not any(inside(boxes[n], boxes[m]) for m in bodies)]
    turned = []
    for n in wrong:
        mesh = parts[n].to_mesh()
        turned.append(solid(mesh.vert_properties[:, :3], mesh.tri_verts[:, ::-1]))
    made = Manifold.batch_boolean([parts[n] for n in bodies] + turned, OpType.Add)
    for n in hollows:
        if n not in wrong:
            mesh = parts[n].to_mesh()
            made -= solid(mesh.vert_properties[:, :3], mesh.tri_verts[:, ::-1])
    if made.status() != Error.NoError or made.is_empty():
        return model
    mesh = made.to_mesh()
    return Model(mesh.vert_properties[:, :3].astype(float), mesh.tri_verts.astype(np.int64))


def read(path, up, height):
    """Returns the model and what the person should know about it."""
    try:
        model = _load(path)
    except Exception as exc:
        raise Stop("mesh.unreadable", "the file cannot be read as a 3D model", "give a GLB, STL, OBJ, PLY, OFF or 3MF file") from exc
    if not len(model.faces) or not np.isfinite(model.points).all():
        raise Stop("mesh.empty", "the file holds no surface to print", "export the model again with its faces")
    if up == "auto":
        up = "z" if os.path.splitext(path)[1].lower() in (".stl", ".3mf", ".ply") else "y"
    # Turn that axis up. The others follow in order, so nothing is mirrored.
    model.points = np.roll(model.points, 2 - "xyz".index(up), axis=1)
    if min(model.size) <= 0:
        raise Stop("mesh.flat", "the model is flat, so there is nothing to print", "give it a thickness first")

    notes = []
    closed, agreed = _closed(model.faces)
    if not closed:
        model.faces = _patched(model.faces)
        closed, agreed = _closed(model.faces)
    if not closed:
        notes.append(f"The model has gaps, so some layers can be wrong. Look at them before you print, or {REPAIR}.")
    else:
        if not agreed:
            model = _agreed(model)
        elif model.volume < 0:
            model.faces = model.faces[:, ::-1]
        model = _joined(model)

    low, high = model.bounds
    if height:
        model.points = model.points * (height / (high - low)[2])
        low, high = model.bounds
    elif max(high - low) < 5:
        notes.append(f"The model is only {max(high - low):.2g} mm large. If its size is in metres or inches, give its height in millimetres.")
    model.points = model.points - [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]
    return model, notes


def hanging(model, overhang):
    """The area in square millimetres that leans out further than the printer manages, apart from the underside."""
    a, b, c = (model.triangles[:, i] for i in range(3))
    normal = np.cross(b - a, c - a)
    twice = np.linalg.norm(normal, axis=1)
    leans = -normal[:, 2] > (np.sin(np.radians(overhang)) + 1e-6) * twice
    return float(twice[leans & ((a + b + c)[:, 2] > 1.5)].sum() / 2)
