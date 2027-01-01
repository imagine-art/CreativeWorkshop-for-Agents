"""Blender provider: speaks provider-protocol@1, renders 3D models with the Cycles path tracer, lays their surface out flat and rebuilds it."""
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
SAMPLES = {"still": 32, "frame": 8, "film": 16}      # rays for each pixel; with denoising, more is hardly visible
MOST_PIXELS = 4096 * 4096
MOST_FACES = 1_000_000
MOST_FRAMES = 3600
MOST_TRIANGLES = 5_000_000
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

        def turn_to(number):
            turntable.rotation_euler.z = math.radians(-turn) + 2 * math.pi * number / count

        _film(scene, work, background, staged, count, turn_to)
        out = os.path.join(out_dir, "frames.zip")
        os.replace(staged, out)
    return {"frames": {"path": out, "format": "zip", "props": {"frames": count, "width": size[0], "height": size[1]}}}


def render_animation(path, settings, out_dir):
    background, size, fps = _background(settings["background"]), _size(settings), settings["fps"]
    _load_blender()
    import glb
    import movement
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        moments = os.path.join(work, "moments.glb")
        try:
            film = movement.plan(path, settings, moments, MOST_FRAMES)
        except glb.Unreadable as exc:
            raise Stop(exc.code, str(exc), exc.fix) from None
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
            raise Stop("model.unreadable", f"this model is damaged: {type(exc).__name__}: {exc}", "download or export it again") from exc
        count, framing, way = len(film.times), settings["framing"], np.zeros((len(film.times), 3))

        def find():
            """The outermost points of the model in each frame. If the camera follows it, they stay where they are and the way is kept."""
            corners = _over_time(count)
            if framing == "follow":
                way[:, :2] = movement.calm((corners.min(1) + corners.max(1))[:, :2] / 2, film.rounds, fps / 2)
            return (corners - way[:, None]).reshape(-1, 3)

        scene, corners, ground, turntable = _stage(moments, {**settings, "up": "auto"}, size, SAMPLES["film"], find)
        scene.cycles.use_light_tree, scene.cycles.denoising_prefilter = False, "NONE"      # leaves time for twice as many rays
        side, height = VIEWS[settings["view"]]
        angles = np.radians(settings["turn"] * np.arange(count) / count - side)
        shown = corners.reshape(count, -1, 3)
        if framing in ("start", "end"):
            only = shown[[0 if framing == "start" else -1]]
            shown = only if np.ptp(only, 1).max() > 0.01 else shown         # not if there is nothing yet
        x, y = shown[..., 0], shown[..., 1]
        cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
        _aim(scene, np.stack([x * cos - y * sin, x * sin + y * cos, np.broadcast_to(shown[..., 2], (count, shown.shape[1]))], -1).reshape(-1, 3), 0, height)
        model, = turntable.children
        stand = np.array(model.location)
        way *= model.scale[0]

        def move_to(number):
            scene.frame_set(number)
            turntable.rotation_euler.z = angles[number]
            model.location = stand - way[number]

        for number in np.unique(np.linspace(0, count - 1, 8).round().astype(int)).tolist():
            move_to(number)
            if _visible(scene, ground, work):
                break
        else:
            raise Stop("model.nothing-visible", "nothing of this model can be seen from this side",
                       "choose another view; if every view is empty, its surfaces are fully see-through")
        staged = os.path.join(work, "frames.zip")
        _film(scene, work, background, staged, count, move_to)
        out = os.path.join(out_dir, "frames.zip")
        os.replace(staged, out)
    return {"frames": {"path": out, "format": "zip", "props": {
        "frames": count, "width": size[0], "height": size[1], "fps": fps, **({"warnings": film.notes} if film.notes else {})}}}


def _over_time(count):
    """The outermost points of the model in each frame, as many for each."""
    around, up = np.arange(200) * math.pi * (3 - math.sqrt(5)), np.linspace(1, -1, 200)         # spread evenly in all directions
    wide = np.sqrt(1 - up ** 2)
    outwards = np.concatenate([np.stack([np.cos(around) * wide, np.sin(around) * wide, up], 1), np.eye(3), -np.eye(3)])
    corners = np.empty((count, len(outwards), 3))
    for number in range(count):
        bpy.context.scene.frame_set(number)
        points = _corners(dot=True)
        corners[number] = points[(points @ outwards.T).argmax(0)]
    if not np.ptp(corners.reshape(-1, 3), 0).max() > 0:
        _corners()          # says what is wrong
    bpy.context.scene.frame_set(int(np.ptp(corners, 1).max(1).argmax()))        # its surfaces are clearest where it is largest
    return corners


def _film(scene, work, background, path, count, move_to):
    with zipfile.ZipFile(path, "w") as archive:       # PNG is compressed already
        for number in range(count):
            move_to(number)
            data = io.BytesIO()
            _shoot(scene, work, background).save(data, "PNG", compress_level=3)
            archive.writestr(zipfile.ZipInfo(f"frame_{number + 1:05d}.png"), data.getvalue())


def unwrap_model(path, settings, out_dir, painting=None):
    size = settings["size"]
    _load_blender()
    painting = _read_painting(painting) if painting else None
    import glb
    import unwrap       # needs Blender
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        try:
            model = glb.Model(path if glb.is_gltf(path) else _as_glb(path, os.path.join(work, "opened.glb")))
            faces = sum(len(part.corners) for part in model.parts)
            if faces > MOST_FACES:
                raise Stop("model.too-large", f"{faces} triangles are too many to lay out", "make the model lighter with 3d.mesh.decimate first")
            shape = unwrap.Shape(model.parts) if faces else None
            if shape is None or not len(shape.corners) or not np.ptp(shape.points, 0).max() > 0:
                raise Stop("model.nothing-to-draw", "there are no surfaces in this model, only points, lines or nothing at all", "export it again as a mesh")
            thing, flat, pieces, gap = unwrap.lay_out(shape, settings["pieces"], size, settings["gap"])
            if flat is None:
                raise Stop("model.too-many-pieces", "this model falls into too many pieces for a picture of this size", "choose a larger size or fewer pieces")
            colour, clear = unwrap.redraw(shape, thing, model, size, max(1, gap // 2))
        except glb.Unreadable as exc:
            raise Stop(exc.code, str(exc), exc.fix) from None
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
            raise Stop("model.unreadable", f"this model is damaged: {type(exc).__name__}: {exc}", "download or export it again") from exc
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
            model.write(staged["model.glb"], np.split(places, np.cumsum([len(part.corners) for part in model.parts])[:-1]), f.read())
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


def _as_glb(path, copy):
    """Open any other kind of model and save it as GLB, with a light grey where it has no colour."""
    _open(path, "auto")
    _dress((0.8, 0.8, 0.8, 1))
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


def _stage(path, settings, size, samples, find=None):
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
    corners = (find or _corners)()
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
    """Blender leaves out a packed part that is damaged, and only its log says so. It also stops shapes that go beyond their first strength."""
    log, said = logging.getLogger("glTFImporter_errors"), logging.handlers.BufferingHandler(10 ** 6)
    log.addHandler(said)
    try:
        bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    finally:
        log.removeHandler(said)
    if any("Skipping primitive" in line.getMessage() for line in said.buffer):
        raise Stop("model.unreadable", "a part of this model is damaged", "download or export it again")
    for shapes in bpy.data.shape_keys:
        for shape in shapes.key_blocks:
            shape.slider_min, shape.slider_max = -10, 10        # as far as Blender goes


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


def _dress(clay=(0.35, 0.35, 0.35, 1)):
    """Give a model without materials the colours stored on its corners, which nothing shows otherwise, or a clay grey."""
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
            material.node_tree.links.new(colour.outputs["Alpha"], skin["Alpha"])
        thing.data.materials.clear()
        thing.data.materials.append(material)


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
    """
    keys, skins, inward = [], [], set()
    for thing, points in _surfaces():
        mixed = np.zeros(len(points), np.uint64)
        for axis in range(3):
            mixed = (mixed ^ np.rint(points[:, axis] * 1e6).astype(np.int64).astype(np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
            mixed ^= mixed >> np.uint64(31)
        sides = _read(thing.data.polygons, "loop_start", np.int32)
        keys.append(np.add.reduceat(mixed[_read(thing.data.loops, "vertex_index", np.int32)], sides))      # the same for the same corners in any order
        names = np.array([slot.material.name if slot.material else "" for slot in thing.material_slots] or [""])
        index = np.minimum(_read(thing.data.polygons, "material_index", np.int32), len(names) - 1)
        skins.append(names[index])
        area, facing, middle = (_read(thing.data.polygons, name, np.float32, width) for name, width in (("area", 1), ("normal", 3), ("center", 3)))
        volume = np.bincount(index, area * (facing * (middle - middle.mean(0))).sum(1) / 3, len(names))
        inward.update(names[volume < -0.01 * np.bincount(index, area, len(names)) ** 1.5].tolist())
    _, which, times = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    two_sided = set(np.concatenate(skins)[times[which] > 1].tolist())         # front and back are both there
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
        if material.use_backface_culling and material.name not in two_sided:
            through = sum_up("MAXIMUM", through, nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"])
            if material.name in inward:
                through = sum_up("MAXIMUM", through, sum_up("SUBTRACT", 1, ray["Is Camera Ray"]))
        link(through, mix.inputs[0])
        link(surface, mix.inputs[1])
        link(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
        link(mix.outputs[0], exit.inputs["Surface"])


def _corners(dot=False):
    """The outermost points of the model are among these. Before something grows out of nothing, they can all be one dot."""
    found = [points for _, points in _surfaces()]
    corners = np.concatenate(found) if found else np.zeros((0, 3))
    if not len(corners):
        raise Stop("model.nothing-to-draw", "there are no surfaces in this model, only points, lines or nothing at all", "export it again as a mesh")
    if not np.isfinite(corners).all() or not (dot or np.ptp(corners, 0).max() > 0):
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


HANDLERS = {"3d.mesh.remesh": remesh_model, "3d.render.animation": render_animation, "3d.render.frames": render_frames,
            "3d.render.still": render_still, "3d.uv.unwrap": unwrap_model}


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
