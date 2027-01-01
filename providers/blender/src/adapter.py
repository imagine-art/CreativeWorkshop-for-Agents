"""Blender provider: speaks provider-protocol@1, renders 3D models with the Cycles path tracer, lays their surface
out flat, rebuilds it and bakes their look into texture maps."""
import contextlib
import io
import json
import logging.handlers
import math
import os
import struct
import sys
import tempfile
import urllib.parse
import zipfile

# Blender writes its progress to standard output, where only replies belong.
REPLIES = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
os.dup2(2, 1)

from PIL import Image, ImageColor, ImageOps  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder

PROVIDER, VERSION = "blender", "5.3.1"
SAMPLES = {"still": 32, "frame": 8}      # rays for each pixel; with denoising, more is hardly visible
MOST_PIXELS = 4096 * 4096
MOST_FACES = 1_000_000
MOST_TRIANGLES = 5_000_000
LARGEST_MAPS = 8192         # as in the contract of 3d.texture.bake
COMMON_MAPS = 4096          # the largest that phones and browsers can be expected to show
# Times fewer pixels than a picture had for a part: the reply tells of more. 2 are 1.4 times less sharp in each
# direction. Above that an eye sees it side by side: at 2.3 the weave of a cloth was gone, at 3.8 leather looked softer.
TOO_FEW = 2
# Degrees around the model from its front, and above the ground.
VIEWS = {"three-quarter": (35, 20), "front": (0, 0), "right": (90, 0), "back": (180, 0), "left": (270, 0), "top": (0, 90), "bottom": (0, -90)}
DAMAGED = "some corners of this model have no place"
Z_UP = (".stl", ".ply")         # printers and scanners call the height z, everything else y


class Stop(Exception):
    """The model cannot be drawn; say why and what to do."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def render_still(path, settings, out_dir):
    background, size = _background(settings["background"]), _size(settings)
    scene, corners, ground, _ = _stage(path, settings, size, SAMPLES["still"])
    turn, height = VIEWS[settings["view"]]
    _aim(scene, corners, turn, height)
    if settings["view"] == "bottom":
        ground.hide_render = True       # it would cover the model
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        if not _visible(scene, ground, work):
            raise Stop("model.nothing-visible", "nothing of this model can be seen from this side",
                       "choose another view; if every view is empty, its surfaces are fully see-through")
        picture = _shoot(scene, work, background)
        staged = os.path.join(work, "image.png")
        picture.save(staged)
        out = os.path.join(out_dir, "image.png")
        os.replace(staged, out)
    return {"image": {"path": out, "format": "png", "props": {"width": size[0], "height": size[1], "format": "png"}}}


def render_frames(path, settings, out_dir):
    background, size, count = _background(settings["background"]), _size(settings), settings["frames"]
    scene, corners, ground, turntable = _stage(path, settings, size, SAMPLES["frame"])
    turn, height = VIEWS["three-quarter"]
    # Stand back far enough for the widest moment, so the size does not change on the way round.
    rings = [(math.hypot(x, y), z) for x, y, z in corners]
    around = [(r * math.cos(a), r * math.sin(a), z) for r, z in rings for a in (math.radians(d) for d in range(0, 360, 15))]
    _aim(scene, around, 0, height)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        for quarter in range(4):
            turntable.rotation_euler.z = math.radians(-turn) + math.pi / 2 * quarter
            if _visible(scene, ground, work):
                break
        else:
            raise Stop("model.nothing-visible", "nothing of this model can be seen from any side", "make its surfaces less see-through and export it again")
        staged = os.path.join(work, "frames.zip")
        with zipfile.ZipFile(staged, "w") as archive:       # PNG is compressed already
            for number in range(count):
                turntable.rotation_euler.z = math.radians(-turn) + 2 * math.pi * number / count
                data = io.BytesIO()
                _shoot(scene, work, background).save(data, "PNG", compress_level=3)
                archive.writestr(zipfile.ZipInfo(f"frame_{number + 1:05d}.png"), data.getvalue())
        out = os.path.join(out_dir, "frames.zip")
        os.replace(staged, out)
    return {"frames": {"path": out, "format": "zip", "props": {"frames": count, "width": size[0], "height": size[1]}}}


def unwrap_model(path, settings, out_dir, painting=None):
    size = settings["size"]
    _load_blender()
    painting = _read_painting(painting) if painting else None
    import unwrap       # needs Blender
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        with _damaged():
            model, shape, faces = _read_model(path, work)
            model.vet_moving()
            thing, flat, pieces, gap = unwrap.lay_out(shape, settings["pieces"], size, settings["gap"])
            if flat is None:
                raise Stop("model.too-many-pieces", "this model falls into too many pieces for a picture of this size", "choose a larger size or fewer pieces")
            colour, clear = unwrap.redraw(shape, thing, model, size, max(1, gap // 2))
        picture = unwrap.draw_checker(size) if settings["look"] == "checker" else Image.fromarray(colour)
        if painting:
            if clear is None and painting.mode == "RGBA":       # where nothing is painted, the old colours show
                painting = Image.alpha_composite(picture.convert("RGBA").resize(painting.size), painting).convert("RGB")
            picture = painting
        if clear is not None and picture.mode == "RGB":
            picture.putalpha(Image.fromarray(clear).resize(picture.size))
        staged = {name: os.path.join(work, name) for name in ("picture.png", "layout.png", "model.glb")}
        picture.save(staged["picture.png"])
        unwrap.draw_layout(flat, size).save(staged["layout.png"])
        with open(staged["picture.png"], "rb") as f:
            places = shape.every(flat) * (1, -1) + (0, 1)       # glTF counts from the top
            ends = np.cumsum([len(part.corners) for part in model.parts])[:-1]
            with _while_writing():      # a short carried list is found here, not before, and is the model's fault
                model.write(staged["model.glb"], np.split(places, ends), f.read())
        outs = {name: os.path.join(out_dir, name) for name in staged}
        for name, out in outs.items():
            os.replace(staged[name], out)
    square = {"width": size, "height": size, "format": "png"}
    return {"mesh": {"path": outs["model.glb"], "format": "glb",
                     "props": {"faces": faces, "pieces": pieces, "gap": gap, "used": round(float(unwrap.used(flat)), 3), "format": "glb"}},
            "picture": {"path": outs["picture.png"], "format": "png", "props": {**square, "width": picture.width, "height": picture.height}},
            "layout": {"path": outs["layout.png"], "format": "png", "props": square}}


def remesh_model(path, settings, out_dir):
    _load_blender()
    import remesh       # needs Blender
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _open(path, "auto")
    _corners()          # stops if there is no surface
    points, triangles, start = [], [], 0
    for thing, places in _surfaces():
        thing.data.calc_loop_triangles()
        corners = _read(thing.data.loop_triangles, "vertices", np.int32, 3)
        points.append(places)
        triangles.append(corners + start)
        start += len(places)
    points, triangles = np.concatenate(points), np.concatenate(triangles)
    if len(triangles) > MOST_TRIANGLES:
        raise Stop("model.too-large", f"{len(triangles)} triangles are too many to rebuild", "make the model lighter with 3d.mesh.decimate first")
    used = points[np.unique(triangles)]
    middle, longest = (used.min(0) + used.max(0)) / 2, float(np.ptp(used, 0).max())      # work at the same size for any model
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        new, faces, holes, gaps = remesh.rebuild((points - middle) / longest, triangles, settings["faces"], settings["layout"], settings["hole"])
    except remesh.WideOpen as exc:
        raise Stop("model.wide-open", f"this model has an opening {exc.width:.2f} times as wide as the model is long, so it has no clear inside",
                   "if it should be closed there, raise hole above that number; otherwise give the surface a thickness first") from None
    except remesh.Flat:
        raise Stop("model.flat", "this model is a sheet that holds no space, so it has no solid to rebuild",
                   "give the surface a thickness first, for example in a 3D program") from None
    except remesh.Failed:
        raise Stop("model.too-wild", "no clean surface could be laid over this shape", "use layout grid, or ask for more faces") from None
    new = new * longest + middle
    kind = settings["format"]
    if kind in ("obj", "glb"):          # y is up in these, z in the others and in Blender
        new = new[:, [0, 2, 1]] * (1, 1, -1)
    ways = np.concatenate([faces[:, [n, (n + 1) % 4]] for n in range(4)])
    sides = np.linalg.norm(new[ways[:, 0]] - new[ways[:, 1]], axis=1)
    report = {"faces": len(faces), "corners": len(new), "holes_closed": len(holes), "widest_hole": round(max(holes, default=0) * longest, 6),
              "average_side": float(f"{sides.mean():.4g}"), "average_gap": float(f"{gaps[0] * longest:.4g}"),
              "largest_gap": float(f"{gaps[1] * longest:.4g}"), "largest_gap_share": round(gaps[1], 5)}
    out, notes = os.path.join(out_dir, f"model.{kind}"), os.path.join(out_dir, "report.json")
    remesh.write(out, kind, new, faces)
    with open(notes, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    return {"mesh": {"path": out, "format": kind, "props": {"faces": len(faces) * (1 if kind in ("obj", "ply") else 2), "vertices": len(new), "format": kind}},
            "report": {"path": notes, "format": "json", "props": {"format": "json", **report}}}


def bake_model(path, settings, out_dir):
    size = settings["size"]
    _load_blender()
    import bake         # needs Blender
    import glb
    if not glb.is_gltf(path):       # Blender opens it
        bpy.ops.wm.read_factory_settings(use_empty=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        with _damaged():
            model, shape, faces = _read_model(path, work, bake.check_files)
            _refuse_animated(model)         # a movement that changes a baked value would apply it twice
            if not bake._is_drawn(model, shape).any():
                raise _no_surfaces()
            unshaded = _unshaded(model, settings["occlusion"])
            # from here on, what is left out decides nothing
            model.occlusion, model.shaded = settings["occlusion"] != "none", settings["occlusion"] == "bake"
            pictures = bake.check_pictures(model)
            stays = bake.stays(model, pictures)
            bpy.ops.wm.read_factory_settings(use_empty=True)        # not before: a refusal above needs no scene
            flat, places, gap, props = _choose_layout(model, shape, settings, stays)
            drawn, spots = bake.without_lines(model, shape, flat)
            thing, order, meshes, turns = bake.stage(model, drawn, spots)
            clear, plain = bake.dress(meshes, order, model, drawn, work, settings["near"], settings["reach"], stays)
            # the ZIP always has six maps, but the model only those that show something on it
            bumpy, glows = _has_bumps_and_glow(model, plain, stays, settings["materials"] == "merge")

            def vet():
                model.vet_moving(baked=True, bumps=bumpy, glow=glows, stays=stays)
            if props["layout"] == "new":        # with a kept one the writer reads no other picture
                vet()
        group, parts, borrowed, averaged = None, ((0, 1),), None, None
        if (props["layout"] == "kept" and settings["occlusion"] == "bake" and props["shared_pixels"]
                and bake.stacked(spots, size)):
            real, sheets = drawn[shape.whole], bake.sheets(shape, flat)
            asked, several = bake.layers(sheets, flat, 256)
            borrowed, faint = bake.borrowed(thing, asked[real], len(several), plain)
            laid, averaged = _for_the_shade(model, shape, settings, borrowed, vet)
            if laid:
                flat, places, gap, props = laid
                spots = flat[real]
                bake.lay(thing, spots, order)
            else:
                props["borrowed_shade"] = round(borrowed, 3)
                if faint > bake.MOST_FAINT or bake.unasked(sheets, asked, flat, 256):
                    # not above one tile: 16 full layers of 2048 pixels already take 9 seconds to sort
                    group, parts = bake.layers(sheets, flat, min(size, bake.TILE))
                    group = group[real]
        with _damaged():
            tangents = bake.relief(thing, order, model, drawn, places, turns, props["layout"] == "kept", stays,
                                   every=bumpy and settings["materials"] == "merge")
        most = bake.PASSES[settings["quality"]]
        sides = {way: bake.passes(model, pictures, size, way, most, stays) if props["layout"] == "kept" else most
                 for way in ("colour", "clear", "values", "glow", "bumps") if way not in plain}
        looks = {way: bake.picture_looks(side) for way, side in {**sides, "borders": most}.items()}
        # Blender draws a pixel even for a point, but then no check could find a bad bake.
        if not bake.meets(spots, size, looks["borders"]):
            raise Stop("model.nothing-to-draw", "no surface of this model is large enough for a pixel of the maps",
                       "choose a larger size, or export it again as a mesh"
                       + (", or choose the layout auto or new" if settings["layout"] == "keep" else ""))
        borders = None
        if min(sides.values(), default=most) < most:
            borders = bake.crossed(model, drawn, spots, size, looks["borders"], stays)
        rays = bake.rays(settings["quality"], size) if settings["occlusion"] == "bake" else 0
        files, three = {}, []
        for name, rows in bake.maps(thing, size, max(1, gap // 2), clear, plain, looks, rays, borders, group, parts):
            files[name] = _as_png(rows)         # at once, since the numbers of all maps together take much memory
            if name in ("occlusion", "roughness", "metallic"):
                three.append(rows)
            del rows                            # else it is still held while the next one is drawn
            if len(three) == 3:
                packed = _as_png(np.dstack(three))
                three.clear()
        tiny, share = bake.tiny(model, shape, drawn, flat, size)
        notes = [_replaced(model, settings, props, borrowed), _mixed(model, drawn, spots, settings, stays),
                 averaged, _blurred(bake.detail(model, drawn, spots, pictures, stays), size), _folded(props),
                 _too_small(tiny, share, size), unshaded, *_exceptions(model, settings, props, stays)]
        notes = [note for note in notes if note]        # the other values of the reply are not printed
        staged = {name: os.path.join(work, name) for name in ("model.glb", "maps.zip")}
        with zipfile.ZipFile(staged["maps.zip"], "w") as archive:       # PNG is compressed already
            for name, data in files.items():
                entry = zipfile.ZipInfo(f"{name}.png")
                entry.create_system = 3         # else it names the system, and Windows gives other bytes
                archive.writestr(entry, data)
        with _while_writing():      # a short carried list is found here, not before, and is the model's fault
            materials, differ = model.write(
                staged["model.glb"], places, files["base_color"], packed, kept=props["layout"] == "kept",
                bumps=files["normal"] if bumpy else None, glow=files["emissive"] if glows else None, tangents=tangents,
                stays=stays, merge=settings["materials"] == "merge", occlusion=settings["occlusion"] != "none")
        if differ:
            differ = ", ".join(map(bake.one_line, differ))      # an extension has its name from the file
            notes.append(f"{materials} materials are left; parts of the same kind differ in: {differ}")
        if heavy := _heavy(staged["model.glb"], size):
            notes.append(heavy)
        outs = {name: os.path.join(out_dir, name) for name in staged}
        for name, out in outs.items():
            os.replace(staged[name], out)
    return {"mesh": {"path": outs["model.glb"], "format": "glb",
                     "props": {"faces": faces, "size": size, **props,
                               "materials": materials, "samples": rays, "tiny_pieces": tiny, "tiny_share": share,
                               "format": "glb", **({"warnings": notes} if notes else {})}},
            "maps": {"path": outs["maps.zip"], "format": "zip",
                     "props": {"files": len(files), "width": size, "height": size}}}


def _choose_layout(model, shape, settings, stays):
    """The file's own first layout or a new one, as the setting says: auto keeps one that serves.

    Returns the places from the bottom left, those that go into the file for each part, the gap and what to report."""
    import bake
    size, keep = settings["size"], settings["layout"] == "keep"
    flat, found = None, "a new layout was asked for"
    if settings["layout"] != "new":
        flat, found = bake.own_layout(model, shape, size, keep, bake.PASSES[settings["quality"]], stays)
    if flat is not None:        # the file's own numbers for every corner, so that no point is split
        places = [model.spots(part, {})[part.corners] for part in model.parts]
        pieces = int(shape.pieces(flat)[0].max()) + 1
        return flat, places, settings["gap"], {"pieces": pieces, "layout": "kept", "shared_pixels": found}
    if keep:
        raise Stop("model.layout-unusable", found, "choose the layout auto or new")
    return _new_layout(model, shape, settings, found)


def _new_layout(model, shape, settings, reason):
    """A new layout, and the reason for it in the reply. Returns the same as _choose_layout."""
    import bake
    import unwrap
    size = settings["size"]
    copy, flat, pieces, gap = unwrap.lay_out(shape, "medium", size, settings["gap"], True)      # thin folds are cut too
    if flat is None:
        bpy.data.meshes.remove(copy.data)
        raise Stop("model.too-many-pieces", "this model falls into too many pieces for maps of this size",
                   "choose a larger size")
    straight = unwrap.straighten(shape, flat, size, gap)
    flat, shared, pieces = _packed(shape, copy, flat, pieces, gap, settings)
    if straight is not None:        # compared at the end, since the empty boxes may have been filled by others
        straight, again, parts = _packed(shape, copy, straight, int(shape.pieces(straight)[0].max()) + 1, gap, settings)
        if again <= shared and unwrap.used(straight) >= unwrap.MORE ** 2 * unwrap.used(flat):
            flat, shared, pieces = straight, again, parts
    bpy.data.meshes.remove(copy.data)       # the bake has an object of its own
    places = shape.every(flat) * (1, -1) + (0, 1)       # glTF counts from the top
    places = np.split(places, np.cumsum([len(part.corners) for part in model.parts])[:-1])
    return flat, places, gap, {"pieces": pieces, "layout": "new", "shared_pixels": shared, "reason": reason, "gap": gap}


def _packed(shape, copy, flat, pieces, gap, settings):
    """The same with its pieces set closer where that helps, the pixels that are shared, and the number of pieces."""
    import bake
    import unwrap
    size = settings["size"]
    # no two pieces should share a pixel now, but the reply tells what is and not what should be
    shared = bake.shared_pixels(flat, size)
    # outlines can take many seconds, so only the slowest quality waits for them
    fuller = unwrap.pack(shape, copy, flat, size, gap, outlines=settings["quality"] == "finest")
    if fuller is not flat:
        again = bake.shared_pixels(fuller, size)
        if again <= shared:         # the pieces are counted again, and not trusted to be the same
            flat, shared, pieces = fuller, again, int(shape.pieces(fuller)[0].max()) + 1
    return flat, shared, pieces


def _for_the_shade(model, shape, settings, share, vet):
    """A new layout where auto makes one because too much of the surface would get a wrong shade, else None.

    Also what to say when the old one is kept all the same, or None. vet refuses a file that the writer could not give a
    new layout."""
    import bake
    if share <= bake.MOST_BORROWED:
        return None, None
    note = (f"{share:.1%} of the surface shares its place with surfaces that are shaded otherwise, so it shows an"
            " average; ")
    if settings["layout"] == "keep":
        return None, note + "choose the layout auto or new"
    try:
        with _damaged():
            vet()
        return _new_layout(model, shape, settings,
                           f"{share:.1%} of the surface would get the shade of other places"), None
    except Stop as stop:        # the model's own layout serves for all but the shade
        return None, note + f"no new layout could be made, since {stop}; {stop.fix}"


def _replaced(model, settings, props, share):
    """What to say when the model's own layout was not kept, or None. share is set where only the shade was wrong."""
    # A model without any layout has lost nothing, and with new the user asked for it.
    if (settings["layout"] != "auto" or props["layout"] != "new"
            or not any("TEXCOORD_0" in part.primitive["attributes"] for part in model.parts)):
        return None
    return (f"the model's own layout was replaced: {props['reason']}"
            + ("" if share is None else "; the layout keep or the occlusion keep keeps more detail"))


def _folded(props):
    """What to say when surfaces share pixels in a new layout all the same, or None."""
    import bake
    if props["layout"] != "new" or not props["shared_pixels"]:
        return None
    return (bake._count(props["shared_pixels"], "pixel of the new layout is", "pixels of the new layout are")
            + " used by surfaces that lie on each other, so one can show the look of another; lay the model out in a 3D"
            " program and choose the layout keep")


def _mixed(model, drawn, spots, settings, stays=({}, {})):
    """What to say when a layout kept on request puts surfaces that look different on the same pixels, or None."""
    import bake
    mixed = bake.mixed_pixels(model, drawn, spots, settings["size"], stays) if settings["layout"] == "keep" else 0
    return (bake._count(mixed, "pixel is", "pixels are") + " used by surfaces that look different there, so one can"
            " show the look of another; choose the layout auto or new") if mixed else None


def _blurred(parts, size):
    """What to say when the maps have far fewer pixels for a part than one of its own pictures, or None.

    parts is what bake.detail returned. Only the part and the picture that lose most are told."""
    def times(size):        # a part without room still shows one pixel. To three places: twice can come out a hair above 2
        return round(max((held / max(room * size ** 2, 1) for held, room in parts), default=0), 3)
    if times(size) <= TOO_FEW:
        return None
    larger = [other for other in (2048, COMMON_MAPS, LARGEST_MAPS) if other > size]
    enough = next((other for other in larger if times(other) <= TOO_FEW), None)
    advice = (f"choose the size {enough} to keep most of it" if enough else
              f"the size {LARGEST_MAPS} keeps more of it, but not all" if larger else
              "even the largest size loses some of it")
    lost = times(size)
    # A corner that lies far outside by mistake gives a figure of many digits.
    lost = "more than 1000" if lost > 1000 else f"about {lost:.0f}" if lost >= 10 else f"about {lost:.1f}"
    return (f"a part of this model gets {lost} times fewer pixels in the maps than its own pictures have for it,"
            f" so fine detail is lost; {advice}")


def _heavy(path, size):
    """What to say when the pictures in the finished model may be too much for the graphics memory of a viewer, or None.

    All that a viewer loads count, also old ones that stay. It unpacks each to 4 bytes a pixel, and its smaller copies
    take a third more."""
    if size <= COMMON_MAPS:
        return None
    try:
        pixels, sure = _pixels(path)
    except Exception:       # the files are finished, and whatever goes wrong with a note may not take them away
        return None
    return (f"the pictures of this model take {'about' if sure else 'at least'} {pixels * 4 * 4 / 3 / 1e9:.1f} GB of"
            " graphics memory in a viewer; phones and many browsers may not have that, so choose the size"
            f" {COMMON_MAPS} for them")


def _pixels(path):
    """How many pixels the pictures in a finished GLB have that a viewer loads, and whether each could be counted.

    Of the pictures one at a time is read, since all together can have 600 MB where they hold the grain of photos."""
    import bake
    import glb
    model, pixels, sure = _glb_json(path), 0, True
    taken = {glb._source(texture) for texture in model["textures"]}         # None for a kind that is not opened here
    others = {holder["source"] for holder in glb._holders(model["textures"], "source")} - taken
    with open(path, "rb") as f:
        f.seek(12)
        start = 28 + struct.unpack("<I", f.read(4))[0]          # the data lies behind the text and the heads of both
        for image in (image for number, image in enumerate(model["images"]) if number not in others):
            try:
                if "uri" in image:
                    content = glb.Model._inside(image["uri"])
                else:
                    view = model["bufferViews"][image["bufferView"]]
                    f.seek(start + view["byteOffset"])
                    content = f.read(view["byteLength"])
                pixels += math.prod(bake._measure(io.BytesIO(content), ""))
            except Exception:       # one that is too large to open or of an unknown kind takes its memory all the same
                sure = False
    return pixels, sure and None not in taken


def _too_small(tiny, share, size):
    """What to say when pieces have no pixel of the maps, or None when they are hardly any of the surface."""
    import bake
    if share < bake.SLIGHT:
        return None
    return (bake._count(tiny, "piece", "pieces") + f", {share:.1%} of the surface, " + ("is" if tiny == 1 else "are")
            + " too small for a pixel of the maps and may show the colour around"
            + "; choose a larger size" * (size < LARGEST_MAPS))


def _unshaded(model, occlusion):
    """What to say when the map of the occlusion is white for a reason that the user may not expect, or None."""
    import bake
    import glb
    infos = [(part, glb._named(model._material(part.primitive).get("occlusionTexture"))) for part in model.parts]
    own = any(info and bake._shows(model, part, info) is not False for part, info in infos)     # also a damaged one
    if occlusion == "keep" and not own:
        return ("no part of this model has an occlusion picture of its own, so the map is white; choose the occlusion"
                " bake to make one")
    if occlusion == "none" and own:
        return "the occlusion picture of the model was left out, as the setting says"
    return None


def _has_bumps_and_glow(model, plain, stays, merge):
    """Whether the maps of the bumps and of the glow show anything, so that the model gets them.

    plain is what bake.dress returned, and stays what bake.stays did."""
    glows = "glow" not in plain or plain["glow"].any()
    if merge and not glows:
        # A material that gives no light can still name a picture or a strength for it. Nobody sees that, but it would
        # set the material apart from others. The black map takes its place.
        matters = [model.matter(part) for part in model.parts if part.primitive.get("material") not in stays[1]]
        glows = any(matter.glow is not None or matter.power is not None for matter in matters)
    return "bumps" not in plain, bool(glows)


def _exceptions(model, settings, props, stays):
    """What to say where the maps do not hold for every part or every pose: a sentence or None for each reason.

    stays is what the function of that name of bake returned. This is asked before the model is written, since materials
    that become one lose their names."""
    import bake
    meshes, shown = model.json["meshes"], model.stands(shown=True)
    if settings["occlusion"] == "bake":
        groups, several = bake.moving_groups(model)
        if groups > 1:
            yield f"the parts of this model count as {groups} groups that move apart, which do not shade each other"
        yield _told(meshes, "mesh", several, "{} stands in parts that move apart; its shade is that of its first copy",
                    "{} stand in parts that move apart; their shade is that of their first copy")
    # Only what somebody sees is told: a clear coat can be the reason where the material itself has no bumps, and a
    # picture of the glow can stay where nothing glows. One that cannot be read may show something.
    looks = [(part.primitive.get("material"), part) for part in model.parts]
    bumpy = {number for number, part in looks
             if number in stays[0] and bake._shows(model, part, model.matter(part).bumps) is not False}
    bright = {number for number, part in looks if number in stays[1] and any(model.lamp(part)[0])}
    words = (("the bumps of {} stay on their old layout", ": ", ""),
             ("the glow of {} stays on its old layout", ": ", ""))
    if props["layout"] == "kept":       # it is no old one, but the files of the ZIP lack what stays
        words = (("the bumps of {} are not in normal.png", ", since ", "; the model keeps their own picture"),
                 ("the glow of {} is not in emissive.png", ", since ", "; the model keeps its own picture"))
    for (what, since, end), reasons, seen in zip(words, stays, (bumpy, bright)):
        kept = {number: reason for number, reason in reasons.items() if number in seen}
        for reason in dict.fromkeys(kept.values()):
            yield _told(model.json["materials"], "material", [number for number in kept if kept[number] == reason],
                        f"{what}{since}{reason}{end}", f"{what}, each for this reason: {reason}{end}")
    mirrored, stretched = bake.poses(model)
    # Flat bumps are right on each copy, and so are those that come back as they were, as relief has it.
    turned = {part.mesh for part in model.parts if (info := bake._bumps(model, part, stays))
              and not (props["layout"] == "kept" and bake._as_it_lies(info))}
    yield _told(meshes, "mesh", turned & mirrored,
                "{} is shown mirrored, so its new normal map comes without tangents, and a viewer makes them itself",
                "{} are shown mirrored, so their new normal map comes without tangents, and a viewer makes them itself")
    yield _told(meshes, "mesh", turned & stretched,
                "{} is shown stretched in more than one way; its normal map fits the first copy",
                "{} are shown stretched in more than one way; their normal map fits the first copy")
    keyed = {part.mesh for part in model.parts if part.primitive.get("targets") and part.mesh in shown}
    # what a node says counts before what its mesh does
    weights = [model.json["nodes"][node].get("weights") or meshes[number].get("weights")
               for number in keyed for _, _, node in shown[number]]
    that = "shape keys: colour, shade and bumps are those of the shape without them"
    that += ", though the file sets one" if any(isinstance(rows, list) and any(rows) for rows in weights) else ""
    yield _told(meshes, "mesh", keyed, "{} has " + that, "{} have " + that)


def _told(holders, kind, numbers, one, many):
    """A sentence with the names of these meshes or materials in place of {}, or None when there are none.

    one is the sentence for a single name and many for more, of which only the first three are told. What has no name is
    told by its number, counted from 1."""
    import bake
    names = [bake.one_line(holders[number].get("name")) or f"{kind} {number + 1}" for number in sorted(numbers)]
    names = list(dict.fromkeys(names))          # different meshes can have the same name
    if len(names) < 2:
        return one.format(*names) if names else None
    last = names[-1] if len(names) <= 3 else f"{len(names) - 3} more"
    return many.format(", ".join(names[:min(len(names) - 1, 3)]) + f" and {last}")


def _as_png(rows):
    data = io.BytesIO()
    Image.fromarray(rows).save(data, "PNG")
    return data.getvalue()


def _read_model(path, work, check=None):
    """The model as its file holds it, its triangles as one mesh, and how many there are.

    check looks at the pictures beside another kind of file before any is opened."""
    import glb
    import unwrap
    model = glb.Model(path if glb.is_gltf(path) else _as_glb(path, os.path.join(work, "opened.glb"), check))
    model.vet()         # refuse numbers the file does not have here, inside the guard, before the writer trusts them
    faces = sum(len(part.corners) for part in model.parts)
    if faces > MOST_FACES:
        raise Stop("model.too-large", f"{faces} triangles are too many to lay out",
                   "make the model lighter first, in a 3D program or, if it has no pictures, with 3d.mesh.decimate")
    shape = unwrap.Shape(model.parts) if faces else None
    if shape is None or not len(shape.corners) or not np.ptp(shape.points, 0).max() > 0:
        raise _no_surfaces()
    return model, shape, faces


def _no_surfaces():
    return Stop("model.nothing-to-draw", "there are no surfaces in this model, only points, lines or nothing at all",
                "export it again as a mesh")


# The material values the bake draws into the maps and then sets to a plain 1: a movement of one would apply it twice.
# The spec-glossiness names are the matching ones the bake reads (diffuse into colour, glossiness into roughness); its
# specularFactor is left alone, since the metallic map stays 0 for that kind of material.
BAKED_VALUES = ("baseColorFactor", "metallicFactor", "roughnessFactor", "baseColorTexture", "metallicRoughnessTexture",
                "occlusionTexture", "diffuseFactor", "diffuseTexture", "glossinessFactor", "specularGlossinessTexture")


def _refuse_animated(model):
    """Refuse a model whose movement changes a baked material value; it would be applied twice, once in the maps."""
    baked = {part.primitive.get("material") for part in model.parts} - {None}    # _dress paints only a part's own look
    for movement in model.json.get("animations", []):
        for channel in movement.get("channels", []):
            pointer = channel.get("target", {}).get("extensions", {}).get("KHR_animation_pointer", {}).get("pointer")
            if pointer and _names_baked_value(pointer, baked):
                raise Stop("model.animated-material",
                           "a movement of this model changes a material value that the bake draws into the maps",
                           "bake the model without that movement")


def _names_baked_value(pointer, baked):
    """Whether a glTF pointer names one of the baked values, inside a material a baked part uses."""
    import glb
    steps = pointer.split("/")
    if len(steps) < 4 or steps[1] != "materials" or not steps[2].isdigit() or int(steps[2]) not in baked:
        return False
    rest = steps[3:]
    if rest[0] == "pbrMetallicRoughness":
        rest = rest[1:]
    elif rest[0] == "extensions" and len(rest) > 1 and rest[1] == glb.OLD_KIND:
        rest = rest[2:]
    return bool(rest) and rest[0] in BAKED_VALUES


@contextlib.contextmanager
def _damaged():
    """Whatever goes wrong while a file is read says that the file is damaged, not that this program is."""
    import glb
    try:
        yield
    except glb.Unreadable as exc:
        raise _as_stop(exc) from None
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
        raise _as_stop(exc) from exc


def _as_stop(exc):
    """The reply a damaged file earns: the same words and fix whether the damage is met reading or writing."""
    import glb
    if isinstance(exc, glb.Unreadable):
        return Stop(exc.code, str(exc), exc.fix)
    return Stop("model.unreadable", f"this model is damaged: {type(exc).__name__}: {exc}",
                "download or export it again")


@contextlib.contextmanager
def _while_writing():
    """A glb.Unreadable the writer raises is a damaged model, and so are notes in it too deep to copy.

    Any other fault there is this program's."""
    import glb
    try:
        yield
    except (glb.Unreadable, RecursionError) as exc:
        raise _as_stop(exc) from None


def _as_glb(path, copy, check=None):
    """Open any other kind of model and save it as GLB, with a light grey where it has no colour."""
    _open(path, "auto")
    if check:
        check()         # before _check_pictures, which decodes each picture to learn its size
    _dress((0.8, 0.8, 0.8, 1), saved=True)
    _check_pictures()
    _corners()          # stops if there is no surface
    bpy.ops.export_scene.gltf(filepath=copy, export_format="GLB", use_mesh_edges=True, export_animations=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return copy


def _read_painting(path):
    try:
        with Image.open(path) as opened:
            picture = ImageOps.exif_transpose(opened)
            if picture.mode.startswith("I"):        # 16 bits of grey
                picture = Image.fromarray((np.asarray(picture).clip(0, 65535) / 257).round().astype(np.uint8))
            if picture.mode == "F":
                raise ValueError("it holds decimal numbers instead of colours")
            picture = picture.convert("RGBA" if picture.has_transparency_data else "RGB")
    except Image.DecompressionBombError:
        raise Stop("picture.too-large", "the painted picture is too large", "make it smaller; the size of the layout is enough") from None
    except (OSError, SyntaxError, ValueError) as exc:
        raise Stop("picture.unreadable", f"the painted picture could not be read: {exc}", "save it as PNG or JPEG") from None
    if picture.width != picture.height:
        raise Stop("picture.not-square", f"the painted picture is {picture.width} by {picture.height}, but the layout is square",
                   "paint on the picture that this utility makes and keep its shape")
    return picture


def _background(value):
    if value.strip().lower() == "transparent":
        return None
    try:
        return ImageColor.getcolor(value.strip(), "RGBA")
    except ValueError:
        raise Stop("settings.unknown-color", f"{value!r} is not a colour", "use a hex colour such as #ffffff, or transparent") from None


def _size(settings):
    size = settings["width"], settings["height"]
    if size[0] * size[1] > MOST_PIXELS:
        raise Stop("model.too-large", f"{size[0]} by {size[1]} pixels is too much to draw", "choose a smaller width or height")
    return size


def _stage(path, settings, size, samples):
    """An empty studio with the model on a turntable, one unit in size, and the outermost points of it."""
    _load_blender()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    lying = settings["up"] == "z" and path.lower().endswith((".glb", ".gltf"))          # opened as if y were up
    _open(path, settings["up"])
    for thing in bpy.data.objects:
        if thing.type in ("LIGHT", "LIGHT_PROBE"):
            thing.hide_render = True        # not removed, because parts of the model can be fastened to it
    _dress()
    _check_pictures()
    turned = _hold(list(scene.objects), "turned")
    if lying:
        turned.matrix_world = mathutils.Matrix.Rotation(math.radians(-90), 4, "X")
    corners = _corners()
    low, high = corners.min(0), corners.max(0)
    scale = 1 / (high - low).max()
    middle = (low + high) / 2
    fit = mathutils.Matrix.Scale(scale, 4) @ mathutils.Matrix.Translation((-middle[0], -middle[1], -low[2]))
    turned.matrix_world = fit @ turned.matrix_world
    turntable = _hold([turned], "turntable")
    corners = (corners - (middle[0], middle[1], low[2])) * scale
    _mend()
    ground = _light(scene, settings["shadow"])
    render, cycles = scene.render, scene.cycles
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = size
    render.film_transparent = True
    render.image_settings.file_format, render.image_settings.color_mode = "PNG", "RGBA"
    cycles.device, cycles.samples, cycles.use_denoising, cycles.seed = "CPU", samples, True, 0
    cycles.film_transparent_glass = True
    cycles.max_bounces, cycles.transparent_max_bounces, render.use_persistent_data = 8, 64, True
    scene.view_settings.view_transform = "Khronos PBR Neutral"      # keeps the colours the maker chose
    return scene, corners, ground, turntable


def _hold(things, name):
    """Fasten everything that stands by itself to a new empty object. A model that moves by itself undoes a place given to its own parts."""
    holder = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(holder)
    for thing in things:
        if thing.parent is None:
            thing.parent = holder
    return holder


def _load_blender():
    global bpy, mathutils, np
    try:
        import bpy
        import mathutils
        import numpy as np
    except ImportError as exc:
        raise Stop("provider.cannot-start", f"the renderer could not start: {exc}",
                   "on a bare Linux server, install the system library it names") from None


def _within(base, ref):
    """Whether a file a model names stays inside the model's own folder."""
    ref = urllib.parse.unquote(ref).replace("\\", "/")
    if ref.startswith("data:"):
        return True     # the data is carried in the model itself
    if "://" in ref or ref.startswith("/") or (len(ref) > 1 and ref[1] == ":"):
        return False    # a URL, a POSIX absolute path, or a Windows drive or UNC path
    base = os.path.realpath(base)
    target = os.path.realpath(os.path.join(base, ref))
    return target == base or target.startswith(base + os.sep)


def _glb_json(path):
    with open(path, "rb") as f:
        if f.read(4) != b"glTF":
            return {}
        f.read(8)       # version and total length
        length, kind = struct.unpack("<II", f.read(8))
        return json.loads(f.read(length)) if kind == 0x4E4F534A else {}      # the first chunk, 'JSON'


def _gltf_refs(doc):
    return [item["uri"] for part in ("images", "buffers") for item in doc.get(part, []) or []
            if isinstance(item, dict) and item.get("uri")]


def _obj_refs(path):
    """An OBJ names its colours in a .mtl, and the .mtl names its pictures."""
    base, refs, libraries = os.path.dirname(path), [], []
    with open(path, "rb") as f:
        for raw in f:
            words = raw.split(b"#")[0].split()
            if words and words[0] == b"mtllib":
                name = raw.split(None, 1)[1].strip().strip(b'"').decode("utf-8", "replace")
                refs.append(name)
                libraries.append(name)
    for name in libraries:
        library = os.path.join(base, name)
        if os.path.isfile(library):
            with open(library, "rb") as f:
                for raw in f:
                    words = raw.split(b"#")[0].split()
                    if words and (words[0].lower().startswith(b"map_") or words[0].lower() in (b"bump", b"refl", b"disp", b"decal")):
                        refs.append(words[-1].strip(b'"').decode("utf-8", "replace"))
    return refs


def _check_refs(path):
    """A model can name a picture or a buffer by an absolute path or one with '..', which would pull a file from
    outside its own folder into the picture. The engine hands over the model alone, so refuse anything outside it."""
    kind = os.path.splitext(path)[1].lower()
    if kind == ".gltf":
        with open(path, "rb") as f:
            refs = _gltf_refs(json.load(f))
    elif kind == ".glb":
        refs = _gltf_refs(_glb_json(path))
    elif kind == ".obj":
        refs = _obj_refs(path)
    else:
        return
    base = os.path.dirname(path)
    outside = sorted({ref for ref in refs if not _within(base, ref)})
    if outside:
        raise Stop("model.outside-files", f"this model points to files outside its own folder: {', '.join(outside)}",
                   "export it as glb, which carries its pictures inside")


def _open(path, up):
    kind = os.path.splitext(path)[1].lower()
    _check_refs(path)
    if up == "auto":
        up = "z" if kind in Z_UP else "y"
    axes = {"up_axis": "Y", "forward_axis": "NEGATIVE_Z"} if up == "y" else {"up_axis": "Z", "forward_axis": "Y"}
    try:
        if kind in (".glb", ".gltf"):
            _open_gltf(path)
        elif kind == ".obj":
            _check_text(path)
            bpy.ops.wm.obj_import(filepath=path, **axes)
        elif kind == ".stl":
            _check_triangles(path)
            bpy.ops.wm.stl_import(filepath=path, **axes)
        elif kind == ".ply":
            bpy.ops.wm.ply_import(filepath=path, **axes)
        else:
            raise Stop("model.unknown-kind", f"{kind or 'this kind of'} files cannot be drawn directly",
                       "convert it to glb with 3d.format.convert first")
    except RuntimeError as exc:
        if "draco" in str(exc).lower():
            raise Stop("model.compressed", "this model is packed with Draco compression, which cannot be opened here",
                       "export it again without mesh compression") from None
        said = [line.removeprefix("Error: ") for line in str(exc).strip().splitlines() if not line.startswith("Location:")]
        reason = said[-1] if said else "the importer failed"
        raise Stop("model.unreadable", f"the model could not be read: {reason}", "export it again, best as glb") from None


def _open_gltf(path):
    """Blender leaves out a packed part that is damaged, and only its log says so."""
    log, said = logging.getLogger("glTFImporter_errors"), logging.handlers.BufferingHandler(10 ** 6)
    log.addHandler(said)
    try:
        bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    finally:
        log.removeHandler(said)
    if any("Skipping primitive" in line.getMessage() for line in said.buffer):
        raise Stop("model.unreadable", "a part of this model is damaged", "download or export it again")


def _check_triangles(path):
    """Blender opens an STL that was cut short as if the rest had never been there."""
    with open(path, "rb") as f:
        head = f.read(84)
        count = int.from_bytes(head[80:], "little")
        size = f.seek(0, os.SEEK_END)
        if head.lstrip().startswith(b"solid") and size != 84 + 50 * count:
            f.seek(max(size - 4096, 0))
            whole = f.read().rstrip().rsplit(b"\n", 1)[-1].lstrip().startswith(b"endsolid")
        else:
            whole = len(head) == 84 and size >= 84 + 50 * count
            f.seek(84)
            points = np.frombuffer(f.read(50 * count) if whole else b"", np.dtype([("p", "<f4", 12), ("_", "<u2")]))["p"][:, 3:]
            if not np.isfinite(points).all():
                raise Stop("model.unreadable", DAMAGED, "export it again")
    if not whole:
        raise Stop("model.unreadable", "this STL file is damaged or was cut short", "download or export it again")
    if head.lstrip().startswith(b"solid"):
        _check_text(path)


def _check_text(path):
    """Blender leaves out what it cannot read in an OBJ or a text STL, or puts it in the middle, and draws the rest."""
    corners, highest, colours, before = 0, 0, set(), b""
    with open(path, "rb") as f:
        for line in f:
            line = before + line.split(b"#")[0].strip()
            before = line[:-1] + b" " if line.endswith(b"\\") else b""
            key, *values = line.split() if not before and line else [b""]
            try:
                if key in (b"v", b"vertex"):
                    corners += 1
                    whole = len(values) >= 3 and all(map(math.isfinite, map(float, values[:3])))
                elif key == b"f":
                    used = [int(value.split(b"/")[0]) for value in values]
                    highest = max(highest, *used)
                    whole = len(used) >= 3 and 0 not in used and min(used) >= -corners
                elif key == b"mtllib":
                    colours.add(line.split(None, 1)[1].strip(b'"').decode("utf-8", "replace"))
                    whole = True
                else:
                    whole = True
            except (ValueError, TypeError, IndexError):
                whole = False
            if not whole:
                raise Stop("model.unreadable", f"this line of the model is damaged: {line[:60].decode('utf-8', 'replace')}", "download or export it again")
    if highest > corners:
        raise Stop("model.unreadable", "some surfaces of this model use corners that are not in the file", "download or export it again")
    missing = [name for name in colours if not os.path.isfile(os.path.join(os.path.dirname(path), name))]
    if missing:         # Blender would draw the model grey
        raise Stop("model.missing-files", f"the model needs {', '.join(sorted(missing))} for its colours", "export it as glb, which holds its colours too")


def _check_pictures():
    missing = [image.name for image in bpy.data.images if image.source == "FILE" and image.users and not (image.has_data or image.size[0])]
    if missing:
        raise Stop("model.missing-files", f"these pictures of the model are missing or damaged: {', '.join(sorted(missing))}",
                   "export it as glb with its pictures inside")


def _dress(clay=(0.35, 0.35, 0.35, 1), saved=False):
    """Give a model without materials the colours stored on its corners, which nothing shows otherwise, or a clay grey.

    With saved the model goes into a GLB, where a link to the opacity alone would mark a solid model as see-through. A
    render always gets the link: without it a few pixels would come out one step different."""
    for thing in bpy.context.scene.objects:
        if thing.type != "MESH" or any(thing.data.materials):
            continue
        material = bpy.data.materials.new("clay")
        skin = material.node_tree.nodes["Principled BSDF"].inputs
        skin["Base Color"].default_value, skin["Roughness"].default_value = clay, 0.6
        if thing.data.color_attributes:
            colour = material.node_tree.nodes.new("ShaderNodeVertexColor")
            colour.layer_name = thing.data.color_attributes[0].name
            material.node_tree.links.new(colour.outputs["Color"], skin["Base Color"])
            if not saved or _has_clear_corners(thing.data.color_attributes[0].data):
                material.node_tree.links.new(colour.outputs["Alpha"], skin["Alpha"])
        thing.data.materials.clear()
        thing.data.materials.append(material)


def _has_clear_corners(colours):
    values = np.empty(len(colours) * 4, np.float32)
    colours.foreach_get("color", values)
    return (values[3::4] < 1).any()


def _surfaces():
    """Each mesh of the model, and its points where it stands, with poses and copies applied."""
    for item in bpy.context.evaluated_depsgraph_get().object_instances:
        thing = item.object
        if thing.type == "MESH" and item.show_self and len(thing.data.polygons):
            points = _read(thing.data.vertices, "co", np.float32, 3)
            place = np.array(item.matrix_world, np.float64)
            yield thing, points @ place[:3, :3].T + place[:3, 3]


def _read(rows, name, kind, width=1):
    values = np.empty(len(rows) * width, kind)
    rows.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def _mend():
    """Correct what Cycles, unlike other viewers, gets wrong.

    Surfaces that are there twice shade each other black, so a ray passes a surface it meets at once.
    Surfaces made to be seen from the front only would hide what is behind them. If they face inwards, as the
    walls of a room or the black shell around a cartoon figure do, they would also keep out the light.
    Each material of each mesh is judged by itself, since a room can share one with what stands in it.
    """
    keys, skins, slots, inward = [], [], {}, set()
    for thing, points in _surfaces():
        mixed = np.zeros(len(points), np.uint64)
        for axis in range(3):
            mixed = (mixed ^ np.rint(points[:, axis] * 1e6).astype(np.int64).astype(np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
            mixed ^= mixed >> np.uint64(31)
        sides = _read(thing.data.polygons, "loop_start", np.int32)
        keys.append(np.add.reduceat(mixed[_read(thing.data.loops, "vertex_index", np.int32)], sides))      # the same for the same corners in any order
        mesh = thing.original.data          # many objects can share it, and with it its materials
        numbers = np.array([slots.setdefault((mesh, n), len(slots)) for n in range(len(thing.material_slots) or 1)])
        index = np.minimum(_read(thing.data.polygons, "material_index", np.int32), len(numbers) - 1)
        skins.append(numbers[index])
        area, facing, middle = (_read(thing.data.polygons, name, np.float32, width) for name, width in (("area", 1), ("normal", 3), ("center", 3)))
        volume = np.bincount(index, area * (facing * (middle - middle.mean(0))).sum(1) / 3, len(numbers))
        inward.update(numbers[volume < -0.01 * np.bincount(index, area, len(numbers)) ** 1.5].tolist())
    _, which, times = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    two_sided = set(np.concatenate(skins)[times[which] > 1].tolist())         # front and back are both there
    looks, copies = {}, {}          # what each material needs, and the copies of those that need two things at once
    for (mesh, n), number in slots.items():
        material = dict(enumerate(mesh.materials)).get(n)       # a slot can be empty, and a mesh can have none
        if material and material.use_backface_culling:
            look = number in two_sided, number in inward
            if looks.setdefault(material, look) != look:
                if (material, look) not in copies:
                    copies[material, look] = material.copy()
                mesh.materials[n] = copies[material, look]
                looks[mesh.materials[n]] = look
    for material in bpy.data.materials:
        exit = material.node_tree and material.node_tree.get_output_node("CYCLES")
        if not exit or not exit.inputs["Surface"].is_linked:
            continue
        nodes, link = material.node_tree.nodes, material.node_tree.links.new
        surface, mix = exit.inputs["Surface"].links[0].from_socket, nodes.new("ShaderNodeMixShader")

        def sum_up(operation, first, second):
            node = nodes.new("ShaderNodeMath")
            node.operation = operation
            for value, place in ((first, node.inputs[0]), (second, node.inputs[1])):
                if isinstance(value, (int, float)):
                    place.default_value = value
                else:
                    link(value, place)
            return node.outputs[0]

        ray = nodes.new("ShaderNodeLightPath").outputs
        through = sum_up("LESS_THAN", ray["Ray Length"], 1e-5)
        both, inwards = looks.get(material, (False, False))
        if material.use_backface_culling and not both:
            through = sum_up("MAXIMUM", through, nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"])
            if inwards:
                through = sum_up("MAXIMUM", through, sum_up("SUBTRACT", 1, ray["Is Camera Ray"]))
        link(through, mix.inputs[0])
        link(surface, mix.inputs[1])
        link(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
        link(mix.outputs[0], exit.inputs["Surface"])


def _corners():
    """The outermost points of the model are among these."""
    found = [points for _, points in _surfaces()]
    corners = np.concatenate(found) if found else np.zeros((0, 3))
    if not len(corners):
        raise Stop("model.nothing-to-draw", "there are no surfaces in this model, only points, lines or nothing at all", "export it again as a mesh")
    if not np.isfinite(corners).all() or not np.ptp(corners, 0).max() > 0:
        raise Stop("model.unreadable", "the shape of this model is damaged", "export it again")
    return corners


def _light(scene, shadow):
    """A photo studio: a bright room, a large key light from the left, a softer one on the right and one behind."""
    scene.world = bpy.data.worlds.new("studio")
    room = scene.world.node_tree.nodes["Background"].inputs
    room["Color"].default_value, room["Strength"].default_value = (1, 1, 1, 1), 0.45
    for name, place, size, power in (("key", (-2.2, -2.0, 2.6), 1.6, 75), ("fill", (2.6, -1.4, 1.2), 2.0, 22), ("rim", (0.8, 2.6, 2.2), 1.6, 45)):
        lamp = bpy.data.lights.new(name, "AREA")
        lamp.energy, lamp.size = power, size
        lamp = bpy.data.objects.new(name, lamp)
        lamp.location = place
        lamp.rotation_euler = (mathutils.Vector((0, 0, 0.4)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lamp)
    ground = bpy.data.meshes.new("ground")
    low = -0.001        # or it would hide a flat model that lies on it
    ground.from_pydata([(-20, -20, low), (20, -20, low), (20, 20, low), (-20, 20, low)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new("ground", ground)
    ground.is_shadow_catcher, ground.hide_render = True, not shadow
    scene.collection.objects.link(ground)
    return ground


def _aim(scene, corners, turn, height):
    """Point the camera from this side, just far enough away to show all of the model."""
    lens = bpy.data.cameras.new("camera")
    lens.lens = 70
    camera = bpy.data.objects.new("camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.rotation_euler = (math.radians(90 - height), 0, math.radians(turn))
    bpy.context.view_layer.update()
    place, _ = camera.camera_fit_coords(bpy.context.evaluated_depsgraph_get(), np.asarray(corners, np.float32).ravel().tolist())
    away = camera.matrix_world.to_3x3() @ mathutils.Vector((0, 0, 1))
    camera.location = place + away * 0.08 * (place - mathutils.Vector((0, 0, 0.5))).length       # a margin around it
    seen = (np.asarray(corners) - camera.location) @ np.array(camera.rotation_euler.to_matrix())
    for axis, name in enumerate(("shift_x", "shift_y")):        # and as much of it on one side as on the other
        edges = seen[:, axis] / -seen[:, 2]
        setattr(lens, name, float((edges.min() + edges.max()) / 2 * lens.lens / lens.sensor_width))


def _shoot(scene, work, background):
    path = os.path.join(work, "shot.png")
    scene.render.filepath = path.replace("{", "{{").replace("}", "}}")      # Blender fills in names between single ones
    bpy.ops.render.render(write_still=True)
    with Image.open(path) as shot:
        picture = shot.convert("RGBA")
    if background:
        picture = Image.alpha_composite(Image.new("RGBA", picture.size, background), picture)
    return picture


def _visible(scene, ground, work):
    """Whether the model itself, without its shadow, shows up in the picture. One ray for each pixel tells."""
    cycles = scene.cycles
    before = ground.hide_render, cycles.samples, cycles.use_denoising
    ground.hide_render, cycles.samples, cycles.use_denoising = True, 1, False
    try:
        return _shoot(scene, work, None).getchannel("A").getbbox() is not None
    finally:
        ground.hide_render, cycles.samples, cycles.use_denoising = before


HANDLERS = {"3d.mesh.remesh": remesh_model, "3d.render.frames": render_frames, "3d.render.still": render_still,
            "3d.texture.bake": bake_model, "3d.uv.unwrap": unwrap_model}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise Stop("provider.unsupported", f"Blender does not implement {capability}", "check machine.yaml bindings")
    inputs = params["inputs"]
    more = {"painting": inputs["painting"]["path"]} if inputs.get("painting") else {}
    return {"outputs": HANDLERS[capability](inputs["mesh"]["path"], params["settings"], params["output_dir"], **more)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix, rpc_code=-32000):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": rpc_code, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def _reply(line):
    try:
        request = json.loads(line)
    except (ValueError, RecursionError):
        return _error(None, "protocol.parse-error", "invalid JSON", "send one JSON object per line", -32700)
    request_id = request.get("id") if isinstance(request, dict) else None
    if not isinstance(request, dict) or not isinstance(request.get("method"), str):
        return _error(request_id, "protocol.invalid-request", "missing or invalid method",
                      "send a JSON object with a method name", -32600)
    method = METHODS.get(request["method"])
    if method is None:
        return _error(request_id, "protocol.unknown-method", f"unknown method {request['method']!r}",
                      "use describe or invoke", -32601)
    try:
        return {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
    except Stop as exc:
        return _error(request_id, exc.code, str(exc), exc.fix)
    except Exception as exc:
        return _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a 3D model")


def main():
    for line in sys.stdin:
        if line.strip():
            REPLIES.write(json.dumps(_reply(line)) + "\n")
            REPLIES.flush()


if __name__ == "__main__":
    main()
