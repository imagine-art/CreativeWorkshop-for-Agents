"""What goes wrong when a model is printed in 3D, found before hours of printing."""
import math

import manifold3d
import numpy as np
import trimesh

DENSITY = {"pla": 1.24, "petg": 1.27, "abs": 1.04, "resin": 1.15, "nylon": 1.14}       # grams per cubic centimetre
MOST_SHELLS = 2000      # separate surfaces; each is compared with those around it
SPOTS = 3000            # places on the surface where the wall is measured
FLOOR = 0.02            # millimetres above the lowest point that still count as lying on the plate


def _bed(text):
    parts = str(text).lower().replace(" ", "").split("x")
    try:
        size = [float(part) for part in parts]
    except ValueError:
        size = []
    if len(size) != 3 or not all(math.isfinite(side) and side > 0 for side in size):
        raise ValueError(f"bed needs width x depth x height in millimetres, such as 220x220x250, got {text!r}")
    return size


def _walls(shape):
    """Wall thickness at places spread evenly over the surface: how far it is straight in to the other side."""
    solid = manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.ascontiguousarray(shape.vertices, np.float64),
                                                  tri_verts=np.ascontiguousarray(shape.faces, np.uint64)))
    if solid.status() != manifold3d.Error.NoError or solid.is_empty():
        return None
    random = np.random.default_rng(0)
    areas = np.cumsum(shape.area_faces)
    faces = np.searchsorted(areas, (np.arange(SPOTS) + 0.5) / SPOTS * areas[-1]).clip(0, len(shape.faces) - 1)
    one, two = random.random((2, SPOTS, 1))
    flip = one + two > 1
    one, two = np.where(flip, 1 - one, one), np.where(flip, 1 - two, two)
    corner = shape.triangles[faces]
    spots = corner[:, 0] + one * (corner[:, 1] - corner[:, 0]) + two * (corner[:, 2] - corner[:, 0])
    inward, reach = -shape.face_normals[faces], float(np.linalg.norm(shape.extents)) * 1.01
    skin, found = reach * 1e-6, []
    for spot, way in zip(spots, inward):
        hits = solid.ray_cast(tuple(spot + way * skin), tuple(spot + way * reach))
        if hits:
            found.append((float(np.linalg.norm(np.array(hits[0].position) - spot)), spot))
    return found


def _around(point, triangles):
    """How often a closed surface goes around a point: 1 inside, 0 outside, -1 inside a surface that faces inwards."""
    a, b, c = np.moveaxis(triangles - point, 1, 0)
    la, lb, lc = (np.linalg.norm(side, axis=1) for side in (a, b, c))
    over = np.einsum("ij,ij->i", a, np.cross(b, c))
    under = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
    return float(np.arctan2(over, under).sum() / (2 * math.pi))


def _shells(shape):
    """The separate closed surfaces of a model: turns those that face the wrong way, and adds up the material.

    A surface that faces inwards is right where it bounds a cavity, inside another surface. Anywhere else it is a part
    that is written inside out. The sum of all volumes hides that when another part is larger."""
    links = trimesh.graph.connected_components(shape.face_adjacency, nodes=np.arange(len(shape.faces)), min_len=1)
    if len(links) > MOST_SHELLS:
        raise ValueError(f"the model has {len(links)} separate surfaces, and {MOST_SHELLS} is the most. Check its parts one by one")
    triangles, shells = shape.triangles, []
    middle = shape.bounds.mean(axis=0)
    for faces in links:
        own = triangles[faces]
        volume = float(np.einsum("ij,ij->i", own[:, 0] - middle, np.cross(own[:, 1] - middle, own[:, 2] - middle)).sum() / 6)
        shells.append({"faces": faces, "volume": volume, "low": own.min(axis=(0, 1)), "high": own.max(axis=(0, 1)), "own": own})
    shells.sort(key=lambda shell: -abs(shell["volume"]))        # what holds something is larger than what it holds
    for n, shell in enumerate(shells):
        shell["outside"] = []
        for m, other in enumerate(shells[:n]):
            if (other["low"] <= shell["low"]).all() and (other["high"] >= shell["high"]).all():
                turns = [abs(_around(corner, other["own"])) for corner in shell["own"][:5].mean(axis=1)]
                if np.median(turns) > 0.5:
                    shell["outside"].append(m)
    outer = [shell for shell in shells if not shell["outside"]]
    whole = all(shell["volume"] < 0 for shell in outer)         # everything is inside out, cavities too
    wrong, buried, material = 0, 0, 0.0
    for shell in shells:
        sign = -1 if (shell["volume"] < 0) != whole else 1
        depth = sum(shells[m]["sign"] for m in shell["outside"])
        # Turning an inside-out part also turns its cavities. A separate part on the bed does not change that.
        turn = bool(shell["outside"]) and shells[shell["outside"][0]]["turn"]
        if turn:
            sign *= -1
        if sign < 0 and depth < 1:
            sign, wrong = 1, wrong + 1
            turn = not turn
        shell["turn"] = turn
        if turn:
            shape.faces[shell["faces"]] = shape.faces[shell["faces"]][:, ::-1]
        shell["sign"] = sign
        if sign < 0:
            material -= abs(shell["volume"]) if depth == 1 else 0
        elif depth < 1:
            material += abs(shell["volume"])
        else:
            buried += 1
    if whole:
        shape.invert()          # with the parts turned above, which now face the same way as the rest
    return {"count": len(shells), "whole": whole, "wrong": wrong, "buried": buried,
            "hollow": sum(shell["sign"] < 0 for shell in shells), "material": material}


def check(shape, up, s):
    height, bed = float(s.get("height", 0)), _bed(s.get("bed", "220x220x250"))
    steepest, thinnest = float(s.get("overhang", 45)), float(s.get("thinnest_wall", 0.8))
    if min(shape.extents) <= 0:
        raise ValueError("the model is flat, so there is nothing to print")
    if height:
        shape.apply_scale(height / shape.extents[up])
    size, problems = [float(x) for x in np.roll(shape.extents, 2 - up)], []        # width, depth, height

    def problem(kind, stops, text, **facts):
        problems.append({"kind": kind, "stops_printing": stops, "text": text, **facts})

    closed, shells = bool(shape.is_watertight), None
    if not closed:
        holes = int(np.sum(np.bincount(shape.edges_unique_inverse) == 1))
        problem("gaps", True, "The surface has gaps, so the printer cannot tell inside from outside. "
                "Run 3d.mesh.repair on the model.", open_edges=holes)
    elif not shape.is_winding_consistent:
        problem("inside-out", True, "Some surfaces face the wrong way. Run 3d.mesh.repair on the model.")
    else:
        shells = _shells(shape)
        if shells["whole"]:
            problem("inside-out", False, "The model is written inside out. Most printing programs turn it around by themselves.")
        if shells["wrong"]:
            problem("part-inside-out", True, f"{shells['wrong']} of {shells['count']} separate surfaces face the wrong way, so that "
                    "part may be missing in the print. " + ("Turn its faces around in a 3D program; 3d.mesh.repair would also "
                                                            "turn the hollow spaces." if shells["hollow"] else
                                                            "Run 3d.mesh.repair on the model."), surfaces=shells["wrong"])
        if shells["buried"]:
            problem("buried-part", False, f"{shells['buried']} closed surfaces lie inside solid material and are printed as part "
                    "of it. If they should be hollow, turn their faces around.", surfaces=shells["buried"])
    lying, standing = sorted(size[:2]), size[2]
    if lying[0] > min(bed[:2]) or lying[1] > max(bed[:2]) or standing > bed[2]:
        share = min(min(bed[:2]) / lying[0], max(bed[:2]) / lying[1], bed[2] / standing)
        problem("too-large", True, f"The model is {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm and does not fit on the "
                f"bed. At {math.floor(share * 100)}% it does.", fits_at_percent=math.floor(share * 100))
    if max(size) < 5:
        problem("tiny", False, f"The largest side is only {max(size):.2g} mm. The model may be drawn in metres or inches: "
                "give its real height in millimetres.")

    normals, areas = shape.face_normals, shape.area_faces
    low = shape.bounds[0][up]
    middle, bottom = shape.triangles[:, :, up].mean(axis=1), shape.triangles[:, :, up].max(axis=1) - low < FLOOR
    down = np.degrees(np.arcsin(np.clip(-normals[:, up], -1, 1)))         # 0 is a wall, 90 a ceiling
    hanging = (down > steepest + 0.01) & ~bottom
    overhang, contact = float(areas[hanging].sum()), float(areas[bottom & (down > 89)].sum())
    if overhang > max(1.0, 0.002 * float(areas.sum())):
        lowest = float(middle[hanging].min() - low)
        problem("overhang", False, f"{overhang / 100:.1f} cm2 hang over by more than {steepest:g} degrees and need supports, "
                f"the lowest {lowest:.1f} mm above the plate.", area_mm2=round(overhang, 1), from_height_mm=round(lowest, 2))
    if contact < max(4.0, 0.03 * size[0] * size[1]):
        problem("small-base", False, f"Only {contact:.1f} mm2 touch the plate, so the print can come loose. Use a brim, "
                "turn the model, or cut its underside flat.", area_mm2=round(contact, 1))

    walls = None
    if closed and shape.is_winding_consistent:
        found = _walls(shape)
        if found:
            depth = np.array([thickness for thickness, _ in found])
            thin = depth < thinnest * 0.995
            walls = {"thinnest_mm": round(float(np.percentile(depth, 0.5)), 3), "median_mm": round(float(np.median(depth)), 3),
                     "thin_share": round(float(thin.mean()), 4)}
            if thin.mean() > 0.004:       # a few places are always thin, close to every sharp edge
                where = np.median([spot for (_, spot), bad in zip(found, thin) if bad], axis=0)
                problem("thin-walls", False, f"{thin.mean() * 100:.0f}% of the surface has a wall under {thinnest:g} mm, "
                        "which may be left out or break.", around=[round(float(x), 2) for x in where])
    pieces = len(shape.split(only_watertight=False)) if len(shape.faces) <= 400000 else None
    report = {"ready": not any(one["stops_printing"] for one in problems), "problems": problems,
              "size_mm": [round(side, 2) for side in size], "closed": closed, "loose_surfaces": pieces,
              "overhang_mm2": round(overhang, 1), "base_mm2": round(contact, 1), "walls": walls}
    if closed:
        volume = (shells["material"] if shells else abs(float(shape.volume))) / 1000
        report["volume_cm3"] = round(volume, 3)
        report["solid_weight_g"] = round(volume * DENSITY[str(s.get("material", "pla"))], 2)
    return report
