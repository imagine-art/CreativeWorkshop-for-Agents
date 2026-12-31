"""pipeline@1: every run is a recipe; a single block is a one-step recipe.

load → compile (resolve, type-check, validate settings, flatten nested recipes) → plan / run.

A chain (steps as a list) feeds each output to the next step. A graph (steps as a map) names its
steps and wires them, so one file can become several. Both compile to the same flat list of steps,
and every step carries its `wires`: which port reads the input, an earlier step, or a file.
"""
import base64
import json
import math
import os
import posixpath
import re
import shutil
from urllib.parse import quote, unquote
from xml.parsers import expat

import yaml


DEVELOP_RAW = "run image.format.develop-raw on the RAW photo first, then pass the developed image"


class _RecipeLoader(yaml.SafeLoader):
    def __init__(self, stream):
        super().__init__(stream)
        self._keys = set()

    def compose_node(self, parent, index):
        # Check explicit keys before merge expansion. An alias points to the
        # original node, so capture the line where the key actually occurs.
        mark = self.peek_event().start_mark
        node = super().compose_node(parent, index)
        if isinstance(parent, yaml.MappingNode) and index is None and isinstance(node, yaml.ScalarNode):
            key = (parent, node.tag, node.value)
            if key in self._keys:
                raise yaml.YAMLError(f"duplicate key {node.value!r} on line {mark.line + 1}")
            self._keys.add(key)
        return node


class Pipeline:
    def __init__(self, registry, router, executor, store):
        self.registry, self.router, self.executor, self.store = registry, router, executor, store

    # ------------------------------------------------------------ pipeline@1

    def load(self, target, settings=None):
        settings = settings or {}
        if target.endswith((".yaml", ".yml")) or os.path.isfile(target):
            if not os.path.isfile(target):
                raise _error("recipe.not-found", f"no recipe file at {target}", "check the path")
            try:
                with open(target, encoding="utf-8") as f:
                    recipe = yaml.load(f, Loader=_RecipeLoader)
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                raise _error("recipe.invalid", f"cannot read recipe {target}: {exc}", "check the file and its YAML")
            _check_shape(recipe, target)
            if settings:
                raise _error("recipe.no-settings", "recipes don't expose settings in this version",
                             "edit the settings inside the recipe file, or run a single block with flags")
            return {**recipe, "name": recipe.get("recipe") or os.path.basename(target)}
        block = self.registry.block(target)
        if block is None:
            _, candidates = self._suggest(target)
            raise _error("block.unknown", f"there is no block called {target}",
                         "did you mean: " + ", ".join(candidates) if candidates else "try: cw search <words>")
        return {"name": block["id"], "input": _primary(block["inputs"])[1],
                "output": _primary(block["outputs"])[1], "steps": [{target: settings}], "all_outputs": True}

    def compile(self, recipe, constraints=None):
        return self._link(recipe, constraints)[0]

    def plan(self, target, files, settings=None, constraints=None):
        recipe, steps, outputs, refs, _ = self._prepare(target, files, settings, constraints)
        kinds = {ref["type"] for ref in refs}
        in_type = kinds.pop() if len(kinds) == 1 else "Any"
        trails, types, planned = [{"input": ref} for ref in refs], {"input": in_type}, []
        for index, step in enumerate(steps):
            hits = []
            for source, trail in zip(files, trails):
                inputs = _gather(step, trail)
                hit = self.executor.lookup(_for_source(step, source), inputs) if inputs else None
                hits.append(hit)
                trail[index] = hit
            record = _public(step, types.get(_origin(step["wires"][step["in_port"]]), step["in_type"]))
            for port, spec in step["outputs"].items():
                types[(index, port)] = record["in_type"] if spec["type"] == "Any" else spec["type"]
            planned.append({**record, "cached": all(hits)})
        return {"recipe": recipe["name"], "input": in_type, "output": types[_origin(next(iter(outputs.values())))],
                "outputs": {name: types[_origin(wire)] for name, wire in outputs.items()},
                "files": len(refs), "steps": planned}

    def run(self, target, files, settings=None, on_step=None, constraints=None):
        _, steps, outputs, refs, warnings = self._prepare(target, files, settings, constraints)
        results = []
        try:
            for source, ref, notes in zip(files, refs, warnings):
                made, trail = {"input": ref}, []
                for index, step in enumerate(steps):
                    inputs = _gather(step, made)
                    done = self.executor.execute(_for_source(step, source), inputs)
                    made[index] = done["outputs"]
                    record = _public(step, inputs[step["in_port"]]["type"])
                    record.update(index=index + 1, cached=done["cached"], seconds=done["seconds"],
                                  provider=done["provider"], upstream_version=done["upstream_version"],
                                  output=done["outputs"][step["out_port"]])
                    warnings = []
                    for output in done["outputs"].values():
                        props = output.get("props")
                        messages = props.get("warnings") if isinstance(props, dict) else None
                        if isinstance(messages, list):
                            warnings.extend(message for message in messages if isinstance(message, str))
                    if warnings:
                        record["warnings"] = warnings
                    trail.append(record)
                    if on_step:
                        on_step(source, record)
                named = {name: _read(wire, made) for name, wire in outputs.items()}
                results.append({"input": source, "output": next(iter(named.values())), "outputs": named, "steps": trail,
                                "warnings": notes})
        finally:
            self.executor.close()
        return results

    # ------------------------------------------------------------ linking

    def _link(self, recipe, constraints=None, source=None, stack=(), depth=0, where="", steps=None):
        """Flatten a recipe into `steps`; return them and where each named output comes from.

        A wire is ("input",), ("step", index, port) or ("file", path). `source` is what feeds this
        recipe: the person's file at the top, a step of the outer recipe when nested.
        """
        where, steps = where or recipe["name"], [] if steps is None else steps
        context = (constraints, stack, depth, where, steps)
        if isinstance(recipe["steps"], dict):
            return steps, self._link_graph(recipe, source or ("input",), context)
        current, wire, made = recipe["input"], source or ("input",), {}
        for number, item in enumerate(recipe.get("steps") or [], start=1):
            name, settings = _parse_step(item, f"{where} › step {number}")
            here = f"{where} › step {number} ({name.partition('@')[0]})"
            made = self._add(name, settings, {None: (wire, current)}, here, context)
            wire, current = next(iter(made.values()))
        if recipe.get("output") and recipe["output"] != "Any" and recipe["output"] != current:
            raise _error("recipe.output-mismatch", f"{recipe['name']} promises {recipe['output']} but ends with {current}",
                         "fix the last step or the recipe's output type", where)
        if recipe.get("all_outputs"):      # one block asked for by name: everything it makes
            return steps, {name: wire for name, (wire, _) in made.items()}
        return steps, {(recipe.get("output") or current).lower(): wire}

    def _link_graph(self, recipe, source, context):
        where = context[3]
        (in_name, in_type), = recipe["inputs"].items()
        known = {"inputs": {in_name: (source, in_type)}}
        for name, step in recipe["steps"].items():
            here = f"{where} › {name}"
            block, given, settings = _parse_named_step(name, step, here)
            wires = {port: _follow(ref, known, here) for port, ref in given.items()}
            known[name] = self._add(block, settings, wires, f"{here} ({block.partition('@')[0]})", context)
        outputs = {}
        for name, promise in recipe["outputs"].items():
            wire, kind = _follow(promise["from"], known, f"{where} › outputs › {name}")
            if promise["type"] not in ("Any", kind):
                raise _error("recipe.output-mismatch", f"{recipe['name']} promises {promise['type']} as {name}, "
                             f"but {promise['from']} is {kind}", "fix the wire or the promised type", where)
            outputs[name] = wire
        return outputs

    def _add(self, name, settings, wires, here, context):
        """Add one block to the plan, or everything inside it. Returns {output port: (wire, type)}, primary first."""
        constraints, stack, depth, where, steps = context
        primary_wire = wires.get(None) or next(iter(wires.values()))
        name, _, major = name.partition("@")
        block = self._find(name, primary_wire[1], here)
        block_id = block["id"]
        if major and block["version"].split(".")[0] != major:
            raise _error("block.version", f"{block_id} is version {block['version']}, not @{major}",
                         f"use {block_id}@{block['version'].split('.')[0]}", here)
        in_port, in_type = _primary(block["inputs"])
        out_port, out_type = _primary(block["outputs"])
        wires = {in_port if port is None else port: wire for port, wire in wires.items()}
        # a file given to a port is a wire too: `--subtitle words.srt`
        for port in [p for p in block["inputs"] if p != in_port and p in settings]:
            settings = dict(settings)
            path = str(settings.pop(port))
            kind = self.registry.type_for_file(path, block["inputs"][port]["type"]) or "Any"
            wires[port] = (("file", path, kind), kind)
        self._check_wires(block, in_port, wires, here)
        settings = _validate(block, settings, here)
        impls = self.router.choose(block, constraints)
        chosen, current = impls[0], wires[in_port][1]
        if chosen["kind"] == "recipe":
            if block_id in stack:
                raise _error("recipe.cycle", f"{block_id} contains itself", "remove the circular step", here)
            if settings:
                raise _error("recipe.no-settings", f"{block_id} is a recipe and exposes no settings",
                             "remove the settings from this step", here)
            _, made = self._link(self.load(chosen["path"]), constraints, wires[in_port][0], stack + (block_id,),
                                 depth + 1, f"{where} › {block_id}", steps)
            types = {port: spec["type"] for port, spec in block["outputs"].items()}
            if next(iter(made)) not in types:   # a recipe behind a contract: its main output is the contract's
                made = {out_port: next(iter(made.values()))}
            return {port: (wire, current if types[port] == "Any" else types[port]) for port, wire in made.items()}
        steps.append({
            "block_id": block_id, "version": block["version"], "settings": settings,
            "deterministic": block["deterministic"], "outputs": block["outputs"],
            "in_port": in_port, "out_port": out_port, "in_type": in_type, "out_type": out_type,
            "wires": {port: wire for port, (wire, _) in wires.items()},
            "impl": chosen, "fallbacks": [i for i in impls[1:] if i["kind"] == "provider"],
            "depth": depth, "parent": where, "where": here})
        ports = [out_port] + [p for p in block["outputs"] if p != out_port]
        return {p: (("step", len(steps) - 1, p), current if block["outputs"][p]["type"] == "Any"
                    else block["outputs"][p]["type"]) for p in ports}

    def _find(self, name, current, here):
        block_id, candidates = self.registry.resolve(name, current)
        if block_id is None:   # it may exist for another type: then the real problem is the wire
            elsewhere = [b["id"] for b in self.registry.blocks() if b["id"].endswith("." + name)]
            block_id = elsewhere[0] if len(elsewhere) == 1 else None
        if block_id is None:
            raise _error("block.unknown", f"no block {name!r} works on {current}", "use one of: "
                         + ", ".join(candidates) if candidates else "try: cw search", here)
        return self.registry.block(block_id)

    def _check_wires(self, block, in_port, wires, here):
        unknown = sorted(set(wires) - set(block["inputs"]))
        if unknown:
            raise _error("wire.unknown-port", f"{block['id']} has no input {', '.join(unknown)}",
                         "available: " + ", ".join(block["inputs"]), here)
        for port, spec in block["inputs"].items():
            if port not in wires:
                if port == in_port or not spec.get("optional"):
                    raise _error("wire.missing", f"{block['id']} also needs {port} ({spec['type']})",
                                 f"give it a file: --{port} <path>, or wire a step to it in a graph recipe", here)
                continue
            want, got = spec["type"], wires[port][1]
            if want not in ("Any", got):
                converters = [b["id"] for b in self.registry.search(input_type=got, output_type=want)]
                raise _error("wire.type-mismatch", f"{block['id']} expects {want}, but receives {got}",
                             f"add {converters[0]} before it" if converters else
                             f"nothing converts {got} to {want} yet", here)

    # ------------------------------------------------------------ helpers

    def _prepare(self, target, files, settings, constraints):
        recipe = self.load(target, settings)
        steps, outputs = self._link(recipe, constraints)
        refs, warnings = self._inputs(recipe, files)
        workspace = (constraints or {}).get("workspace", "")

        def locate(path):
            return os.path.abspath(os.path.join(workspace, os.path.expanduser(path)))

        for step in steps:
            for port, wire in step["wires"].items():
                if wire[0] == "file":
                    path = locate(wire[1])
                    if not os.path.isfile(path):
                        raise _error("input.not-found", f"no file at {path}", f"check {port}", step["where"])
                    if self.registry.block(step["block_id"])["inputs"][port]["type"] == "Mesh":
                        ref, notes = self._put_model(path)
                        for others in warnings:
                            others.extend(notes)
                    else:
                        ref = self.store.put(path, wire[2])
                    step["wires"][port] = ("ref", ref)
                    if step["block_id"] in ("image.composite.panorama", "3d.mesh.boolean", "document.pdf.attach"):
                        step.setdefault("input_names", []).append(os.path.basename(path))
            step["display_settings"] = step["settings"].copy()
            for name, value in step["settings"].items():
                if not isinstance(value, str) or not value.strip():
                    continue
                if name in ("extra_audio", "extra_images", "extra_pdfs", "extra_videos", "extra_files"):
                    paths = _split_paths(value, locate)
                    if name == "extra_files" or (name == "extra_images" and step["block_id"] == "image.composite.panorama"):
                        step.setdefault("input_names", []).extend(os.path.basename(p.strip()) for p in paths if p.strip())
                    if name == "extra_pdfs" and step["settings"].get("bookmarks"):
                        step["extra_titles"] = [_title(item) for item in paths]
                elif name.endswith("_path") or name in ("reference", "second_video"):
                    paths = [value]
                else:
                    continue
                resolved = []
                for item in paths:
                    if not item.strip():
                        continue
                    path = locate(item.strip())
                    if not os.path.isfile(path):
                        raise _error("input.not-found", f"no file at {path}", f"check {name}", step["where"])
                    kind = self.registry.type_for_file(path)
                    # Legacy image settings carry paths rather than typed input ports.
                    if kind == "RawImage" and name in ("extra_images", "overlay_path", "top_path", "mask_path", "reference"):
                        raise _error("wire.type-mismatch", f"{path} is RawImage, but {name} needs a rendered file",
                                     DEVELOP_RAW, step["where"])
                    if step["deterministic"]:
                        path = self.store.put(path, kind or "Any")["path"]
                    resolved.append(path)
                step["settings"][name] = resolved if name == "extra_files" else ",".join(resolved)
        return recipe, steps, outputs, refs, warnings

    def _inputs(self, recipe, files):
        wanted = recipe["input"] if "input" in recipe else next(iter(recipe["inputs"].values()))
        if not files:
            raise _error("input.missing", f"{recipe['name']} needs an input file ({wanted})",
                         f"add a file: cw run {recipe['name']} photo.png")
        refs, warnings = [], []
        for path in files:
            kind = self.registry.type_for_file(path, wanted)
            if not os.path.isfile(path):
                raise _error("input.not-found", f"no file at {path}", "check the path")
            if wanted == "Image" and kind == "RawImage":
                raise _error("wire.type-mismatch", f"{path} is RawImage, but {recipe['name']} takes Image", DEVELOP_RAW)
            if wanted != "Any" and kind != wanted:
                raise _error("wire.type-mismatch", f"{path} is {kind or 'an unknown type'}, but "
                             f"{recipe['name']} takes {wanted}", "pass a file of the right type")
            put = {"Vector": self._put_whole, "Mesh": self._put_model}.get(wanted)
            ref, notes = put(path) if put else (self.store.put(path, kind or "Any"), [])
            refs.append(ref)
            warnings.append(notes)
        return refs, warnings

    def _put_whole(self, path):
        """Store an SVG together with the pictures saved next to it: links lead nowhere from inside the store."""
        whole, warnings = _embed_pictures(path)
        if whole is None:
            return self.store.put(path, "Vector"), warnings
        workspace = self.store.workspace()
        try:
            copy = os.path.join(workspace, "whole.svg")
            with open(copy, "wb") as f:
                f.write(whole)
            return self.store.put(copy, "Vector"), warnings
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    def _put_model(self, path):
        """Store a 3D model with the files saved next to it: a glTF takes them inside, an OBJ keeps them beside it."""
        kind = os.path.splitext(path)[1].lower()
        if kind not in (".gltf", ".obj"):
            return self.store.put(path, "Mesh"), []
        workspace = self.store.workspace()
        try:
            if kind == ".obj":
                beside, warnings = _obj_files(path, workspace)
                return self.store.put_folder(path, "Mesh", beside) if beside else self.store.put(path, "Mesh"), warnings
            whole, warnings = _embed_gltf_files(path)
            if whole is None:
                return self.store.put(path, "Mesh"), warnings
            copy = os.path.join(workspace, "whole.gltf")
            with open(copy, "w", encoding="utf-8") as f:
                json.dump(whole, f)
            return self.store.put(copy, "Mesh"), warnings
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    def _suggest(self, name):
        for media_type in ("Image",):
            block_id, candidates = self.registry.resolve(name, media_type)
            if block_id:
                return block_id, [block_id]
        return None, candidates


# As text this comes close to the 10 million characters that common XML parsers accept in one value.
PICTURE_BYTES = 7_000_000
# Every use of a picture counts, because each one becomes a copy.
ALL_PICTURE_BYTES = 40_000_000
TOO_MUCH = f"the linked pictures are over {ALL_PICTURE_BYTES // 1_000_000} MB together"
MOST_WARNINGS = 20
ATTRIBUTE = re.compile(rb"""\s+([^\s=/>]+)\s*=\s*("[^"]*"|'[^']*')""")
URL = re.compile("[A-Za-z][A-Za-z0-9+.-]*:|/")
NS = "\x1f"
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
XML_BASE = NS.join(("http://www.w3.org/XML/1998/namespace", "base", "xml"))
# For a file with a mistake in it: a rough look at whether it links to a picture at all.
LINKED = re.compile(rb"""<(?:[\w.-]+:)?(?:image|feImage)\s(?:[^<]*?\s)?(?:[\w.-]+:)?href\s*=\s*["'](?!\s*(?:[a-z][a-z0-9+.-]*:|[/\\#"']))""", re.I)


class _Skipped(Exception):
    """Why a picture stays a link."""


def _embed_pictures(path):
    """The SVG with the pictures it links to inside it, or None when nothing changes, and a warning per skipped one."""
    with open(path, "rb") as f:
        data = f.read()
    wide = b"\0" in data        # UTF-16: a parser reads it, but the replacements below need one byte per character
    if b"href" not in (data.replace(b"\0", b"") if wide else data):
        return None, []
    folder = os.path.realpath(os.path.dirname(os.path.abspath(path)))
    links, scopes = [], []
    encoding = "utf-8"
    is_svg = False

    def declaration(version, declared, standalone):
        nonlocal encoding
        encoding = declared or encoding

    def start(tag, attributes):
        nonlocal is_svg
        parts = tag.split(NS)
        if scopes:
            parent, legacy_svg = scopes[-1]
            legacy_svg = legacy_svg and len(parts) == 1
        else:
            parent, legacy_svg = "", tag == "svg"
            is_svg = legacy_svg or parts[:2] == [SVG, "svg"]
        base = _picture_base(parent, attributes.get(XML_BASE, ""))
        scopes.append((base, legacy_svg))
        name = parts[1] if parts[0] == SVG else tag if legacy_svg else ""
        if not is_svg or base is None or name not in ("image", "feImage"):
            return
        if "href" in attributes:      # SVG href takes precedence over XLink.
            links.append((parser.CurrentByteIndex, "href", attributes["href"], base))
        else:
            for attr, link in attributes.items():
                if attr.startswith(XLINK + NS + "href" + NS):
                    links.append((parser.CurrentByteIndex, attr.rsplit(NS, 1)[1] + ":href", link, base))
                    break

    parser = expat.ParserCreate(namespace_separator=NS)
    parser.namespace_prefixes = True       # keep the prefix for finding the original bytes
    parser.specified_attributes = True      # leave out what only the DOCTYPE says
    parser.StartElementHandler = start
    parser.EndElementHandler = lambda tag: scopes.pop()
    parser.XmlDeclHandler = declaration
    try:
        parser.Parse(data, True)
    except (expat.ExpatError, ValueError, LookupError) as error:     # some tools still read such a file
        return None, [f"Linked pictures were not put into the SVG: it is not valid XML in UTF-8 ({error})."] if LINKED.search(data) else []
    changes, embedded, skipped, known, room = [], set(), {}, {}, ALL_PICTURE_BYTES
    for at, name, link, base in links:
        file = link.strip().replace("\\", "/")      # as browsers do
        if not file or file.startswith("#") or URL.match(file):
            continue
        try:
            if wide:
                raise _Skipped("the SVG is saved as UTF-16, save it as UTF-8")
            span = _value_span(data, at, name.encode(encoding))
            if not span:
                raise _Skipped("it is written inside a DOCTYPE entity")
            file, _, fragment = file.partition("#")
            picture = _linked_file(folder, posixpath.join(base, _relative_picture_name(file)))
            if picture not in known:
                try:
                    known[picture] = _read_picture(picture, room)
                except _Skipped as reason:
                    known[picture] = str(reason)
            if isinstance(known[picture], str):
                raise _Skipped(known[picture])
            kind, body = known[picture]
            if len(body) > room:
                raise _Skipped(TOO_MUCH)
        except _Skipped as reason:
            skipped.setdefault(link, str(reason))
            continue
        room -= len(body)
        embedded.add(link)
        changes.append((*span, kind, body, "#" + quote(unquote(fragment), safe="(),=") if fragment and kind.endswith("svg+xml") else ""))
    warnings = [f"The picture {_shown(link)} was not put into the SVG{' every time' if link in embedded else ''}: {reason}."
                for link, reason in skipped.items()]
    if len(warnings) > MOST_WARNINGS:
        warnings[MOST_WARNINGS:] = [f"{len(warnings) - MOST_WARNINGS} more pictures were not put into the SVG."]
    parts, done = [], 0
    for first, last, kind, body, fragment in sorted(changes, key=lambda change: change[0]):
        parts += [data[done:first], f"data:{kind};base64,".encode(), base64.b64encode(body), fragment.encode()]
        done = last
    return b"".join([*parts, data[done:]]) if changes else None, warnings


def _shown(link):
    """A link that is safe to print: short, and without control characters."""
    link = "".join(char if char.isprintable() else "\N{REPLACEMENT CHARACTER}" for char in link)
    return link if len(link) <= 200 else link[:200] + "…"


def _value_span(data, at, name):
    """Where an attribute's value starts and ends, inside its quotes, for the tag at `at`. None if it is not in the file."""
    tag = re.compile(rb"<[^\s/>]+").match(data, at)
    at = tag.end() if tag else len(data)
    while attribute := ATTRIBUTE.match(data, at):
        if attribute[1] == name:
            return attribute.start(2) + 1, attribute.end(2) - 1
        at = attribute.end()
    return None


def _relative_picture_name(url):
    name = unquote(url.partition("#")[0].partition("?")[0])
    # Going by the name alone comes first: on Windows, a look at //host/share already connects to that computer.
    if name.startswith(("/", "\\")) or os.path.splitdrive(name)[0]:
        raise _Skipped("it is outside the folder of the file")
    if "\0" in name or len(name) > 4096:
        raise _Skipped("there is no such file")
    return name


def _picture_base(parent, value):
    """Resolve an inherited XML base to a relative directory without touching the filesystem."""
    value = value.strip().replace("\\", "/")
    if parent is None or URL.match(value):
        return None
    try:
        name = _relative_picture_name(value)
        if not name:
            return parent
        directory = name if name.endswith(("/", "/.", "/..")) or name in (".", "..") else posixpath.dirname(name)
        return posixpath.normpath(posixpath.join(parent, directory))
    except _Skipped:
        return None


def _linked_file(folder, name):
    """The file a relative link leads to, in the SVG's own folder or below it. Nothing outside is even looked at."""
    outside = _Skipped("it is outside the folder of the file")
    if name.startswith(("/", "\\")) or os.path.splitdrive(name)[0]:
        raise outside
    if len(name) > 4096:
        raise _Skipped("there is no such file")
    file = os.path.normpath(os.path.join(folder, name))
    if not _is_inside(folder, file) or not _is_inside(folder, os.path.realpath(file)):
        raise outside
    if not os.path.isfile(file):
        raise _Skipped("it is not a file" if os.path.exists(file) else "there is no such file")
    return os.path.realpath(file)


def _is_inside(folder, file):
    try:
        return os.path.commonpath([folder, file]) == folder
    except ValueError:      # on another drive
        return False


def _raster_kind(body):
    """Check the header, image data and end marker or declared size without decoding pixels."""
    if body.startswith(b"\x89PNG\r\n\x1a\n"):
        data = body.find(b"IDAT", 37)
        if (body[8:16] == b"\0\0\0\rIHDR" and data >= 37
                and b"\0\0\0\0IEND\xaeB\x60\x82" in body[data + 8:]):
            return "image/png"
    elif body.startswith(b"\xff\xd8\xff"):
        scan = body.find(b"\xff\xda", 2)
        if (scan >= 13 and re.search(rb"\xff[\xc0-\xc3\xc5-\xc7\xc9-\xcb\xcd-\xcf]", body[:scan])
                and body.find(b"\xff\xd9", scan + 11) >= 0):
            return "image/jpeg"
    elif body.startswith(b"GIF8"):
        if len(body) >= 27 and body[:6] in (b"GIF87a", b"GIF89a"):
            # The image descriptor follows the optional global color table.
            palette = 3 * (2 << (body[10] & 7)) if body[10] & 128 else 0
            frame = body.find(b"\x2c", 13 + palette)
            if frame >= 0 and body.find(b"\x00\x3b", frame + 13) >= 0:
                return "image/gif"
    elif body[:4] == b"RIFF" and body[8:12] == b"WEBP":
        end = 8 + int.from_bytes(body[4:8], "little")
        size = int.from_bytes(body[16:20], "little")
        if (size >= 5 and 20 + size <= end <= len(body) and body[12:16] in (b"VP8 ", b"VP8L", b"VP8X")
                and re.search(rb"VP8[ L]", body[12:end])):
            return "image/webp"
    else:
        return None
    raise _Skipped("the picture is incomplete or damaged")


def _read_picture(path, room):
    """The type and content of a picture. The type comes from the content, because files often have another type's ending."""
    try:
        with open(path, "rb") as f:
            body = f.read(PICTURE_BYTES + 1)
    except OSError:
        raise _Skipped("it cannot be read") from None
    if len(body) > PICTURE_BYTES:
        raise _Skipped(f"it is over {PICTURE_BYTES // 1_000_000} MB")
    kind = _raster_kind(body)
    if not kind:
        _check_linked_svg(body)
    if len(body) > room:
        raise _Skipped(TOO_MUCH)
    return kind or "image/svg+xml", body


def _check_linked_svg(body):
    """A linked SVG is only embedded when it needs no other file, so nothing is followed and no cycle can start."""
    first_tag, open_tags, styles, needs = [], [], [], []

    def start(tag, attributes):
        tag = tag.rpartition(":")[2]
        if not first_tag:
            first_tag.append(tag)
        open_tags.append(tag)
        if tag == "style":
            styles.append([])
        needs.extend(value for name, value in attributes.items() if _needs_a_file(tag, name.rpartition(":")[2], value, attributes))

    def text(value):
        if open_tags[-1] == "style":
            styles[-1].append(value)

    def doctype(name, system, public, internal):
        # The W3C's own DOCTYPE stands in most older SVGs, and no tool fetches it.
        if system and not re.match("https?://www[.]w3[.]org/", system):
            needs.append(system)

    parser = expat.ParserCreate()
    parser.StartElementHandler, parser.CharacterDataHandler = start, text
    parser.EndElementHandler = lambda tag: open_tags.pop()
    parser.StartDoctypeDeclHandler = doctype
    parser.EntityDeclHandler = lambda name, parameter, value, base, system, *rest: system and needs.append(system)
    parser.SkippedEntityHandler = lambda name, parameter: parameter or needs.append(name)
    parser.ProcessingInstructionHandler = lambda target, value: target == "xml-stylesheet" and needs.append(value)
    try:
        parser.Parse(body, True)
    except (expat.ExpatError, ValueError, LookupError):
        first_tag.clear()
    if first_tag != ["svg"]:
        raise _Skipped("it is not a PNG, JPEG, GIF, WebP or SVG picture")
    try:
        body.decode("utf-8")
    except UnicodeDecodeError:
        raise _Skipped("it is an SVG that is not saved as UTF-8") from None
    if needs or any(_css_needs_files("".join(style)) for style in styles):
        raise _Skipped("it is an SVG that needs other files itself")


def _needs_a_file(tag, name, value, attributes):
    if name in ("src", "srcset", "data", "poster", "base") or name == "href" and tag != "a":
        return _is_file_link(value)
    if name in ("to", "from", "by", "values") and attributes.get("attributeName", "").strip().endswith("href"):
        return any(map(_is_file_link, value.split(";")))        # an animation that changes a link
    return ("(" in value or "\\" in value) and _css_needs_files(value)


def _is_file_link(link):
    return bool(link.strip()) and not link.strip().lower().startswith(("#", "data:"))


def _css_needs_files(css):
    """Whether a style names another file. Names in comments count too, because telling them apart takes a real CSS parser."""
    def char(escape):
        code = int(escape[1], 16)
        return chr(code) if 0 < code < 0x110000 else " "

    css = re.sub(r"\\([0-9a-fA-F]{1,6})\s?", char, css).replace("\\", "").lower()
    css = re.sub(r"@namespace[^@;{}]*;", "", css)
    links = re.findall(r"""url\(\s*["']?\s*([^\s"')]{0,5})""", css)
    return "@import" in css or "image-set(" in css or any(map(_is_file_link, links))


# Everything a glTF links to is held in memory as text, which is a third larger.
ALL_MODEL_BYTES = 400_000_000
# Other endings are left alone, so a model cannot pull a private file next to it into a result.
BUFFER_ENDINGS = (".bin", ".glbin", ".glbuf")
TEXTURE_ENDINGS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tga", ".tif", ".tiff", ".dds", ".exr", ".hdr")
TEXTURE_KEYS = (b"bump", b"disp", b"decal", b"refl", b"norm")


def _model_warnings(skipped):
    warnings = [f"The file {_shown(link)} was left out of the 3D model: {reason}." for link, reason in skipped.items()]
    if len(warnings) > MOST_WARNINGS:
        warnings[MOST_WARNINGS:] = [f"{len(warnings) - MOST_WARNINGS} more files were left out of the 3D model."]
    return warnings


def _embed_gltf_files(path):
    """The glTF with its buffers and pictures inside it, or None when nothing changes, and a warning per skipped one."""
    try:
        with open(path, "rb") as f:
            model = json.loads(f.read())
    except (ValueError, RecursionError):        # the tool says what is wrong with it
        return None, []
    folder = os.path.realpath(os.path.dirname(os.path.abspath(path)))
    skipped, changed, room = {}, False, ALL_MODEL_BYTES
    for part in ("buffers", "images"):
        items = model.get(part) if isinstance(model, dict) else None
        for item in items if isinstance(items, list) else []:
            link = item.get("uri") if isinstance(item, dict) else None
            if not isinstance(link, str) or link[:5].lower() == "data:":
                continue
            try:
                if URL.match(link):
                    raise _Skipped("it is outside the folder of the file")
                file = _linked_file(folder, _relative_picture_name(link.replace("\\", "/")))
                if part == "buffers" and not file.lower().endswith(BUFFER_ENDINGS):
                    raise _Skipped("its name does not end in .bin")
                if os.path.getsize(file) > room:
                    raise _Skipped(f"the linked files are over {ALL_MODEL_BYTES // 1_000_000} MB together")
                with open(file, "rb") as f:
                    body = f.read()
                kind = "application/octet-stream" if part == "buffers" else _texture_kind(body)
            except (_Skipped, OSError) as reason:
                skipped[link] = str(reason) if isinstance(reason, _Skipped) else "it cannot be read"
                continue
            room -= len(body)
            item["uri"], changed = f"data:{kind};base64,{base64.b64encode(body).decode()}", True
    return model if changed else None, _model_warnings(skipped)


def _texture_kind(body):
    kind = "image/ktx2" if body.startswith(b"\xabKTX 20\xbb\r\n\x1a\n") else _raster_kind(body)
    if not kind:
        raise _Skipped("it is not a PNG, JPEG, GIF, WebP or KTX2 picture")
    return kind


def _obj_files(path, workspace):
    """The material files an OBJ names and the pictures those name, as {relative name: file}, and a warning per skipped one."""
    folder = os.path.realpath(os.path.dirname(os.path.abspath(path)))
    beside, skipped, libraries = {}, {}, []
    with open(path, "rb") as f:
        lines = {_name(line[6:]) for line in f if line[:7] in (b"mtllib ", b"mtllib\t")}
    for text in sorted(lines):
        for name in re.findall(r"\S.*?\.mtl(?!\S)", text, re.I) or [text]:      # one line may name several files
            try:
                libraries.append(_named_file(folder, "", [name], (".mtl",)))
            except _Skipped as reason:
                skipped[name] = str(reason)
    for number, (library, file) in enumerate(dict(libraries).items()):
        lines = []
        with open(file, "rb") as f:
            for line in f:
                key, text = (line.split(None, 1) + [b"", b""])[:2]
                if key.lower().startswith(b"map_") or key.lower() in TEXTURE_KEYS:
                    line = line.replace(b"\\", b"/")        # only Windows reads the other slash
                    words = _name(text).split()
                    try:        # options such as -s 1 1 1 stand before the name, and a name can have spaces
                        texture, picture = _named_file(folder, posixpath.dirname(library),
                                                       [" ".join(words[at:]) for at in range(len(words))], TEXTURE_ENDINGS)
                        beside[texture] = picture
                        # Some tools look for it from the folder of the model, not from that of the material file.
                        beside.setdefault(texture.removeprefix(posixpath.dirname(library) + "/"), picture)
                    except _Skipped as reason:
                        skipped[_name(text)] = str(reason)
                lines.append(line)
        beside[library] = os.path.join(workspace, f"{number}.mtl")
        with open(beside[library], "wb") as f:
            f.writelines(lines)
    return beside, _model_warnings(skipped)


def _name(text):
    return text.decode("utf-8", "replace").strip().strip('"').replace("\\", "/")


def _named_file(folder, base, names, endings):
    """The first of these names that is a file of the right kind in the folder, as (relative name, file)."""
    problem = _Skipped("there is no such file")
    for name in names:
        try:
            if URL.match(name):
                raise _Skipped("it is outside the folder of the file")
            relative = posixpath.normpath(posixpath.join(base, name))
            if relative.startswith("..") or "\0" in name:
                raise _Skipped("it is outside the folder of the file")
            file = _linked_file(folder, relative)
            if not file.lower().endswith(endings):
                raise _Skipped(f"it is not a {'material file' if endings == ('.mtl',) else 'picture'}")
            return relative, file
        except _Skipped as reason:
            if str(reason) != "there is no such file":
                problem = reason
    raise problem


def _title(path):
    return os.path.splitext(os.path.basename(path))[0]


def _for_source(step, source):
    """Keep original names in settings and cache keys for steps that use them."""
    if "input_names" in step:
        names = [os.path.basename(source), *step["input_names"]]
        return {**step, "settings": {**step["settings"], "_input_names": names}}
    if step["block_id"] != "document.pdf.merge" or not step["settings"]["bookmarks"]:
        return step
    titles = [_title(source), *step.get("extra_titles", ())]
    # The executor keys and sends these settings together. Keep the public settings and other batch inputs intact.
    return {**step, "settings": {**step["settings"], "_bookmark_titles": titles}}


def _split_paths(value, locate):
    """Prefer the shortest existing name that leaves a valid list, including empty slots."""
    pieces = value.split(",")
    count = len(pieces)

    def name(start, end):
        return ",".join(pieces[start:end]).strip()

    def file_end(start, ends):
        for end in ends:
            path = name(start, end)
            if not path or os.path.isfile(locate(path)):
                return end

    # Build valid suffixes backwards. Try the nearest boundary first, as in the original list.
    whole = {count: count}
    for start in reversed(range(count)):
        end = file_end(start, reversed(whole))
        if end:
            whole[start] = end

    paths, start = [], 0
    while start < count:
        end = whole.get(start) or file_end(start, range(start + 1, count + 1))
        if not end:
            # Report the first missing name, without splitting an existing folder at a dot.
            limit = next(e for e in reversed(whole) if e > start)
            folder = os.path.dirname(name(start, limit))
            first = start + (folder.count(",") if folder and os.path.isdir(locate(folder)) else 0)
            end = next((e for e in range(first + 1, limit)
                        if os.path.splitext(pieces[e - 1].strip())[1][1:].isalnum()), limit)
            paths.append(name(start, end))
            break
        if path := name(start, end):
            paths.append(path)
        start = end
    return paths


def _check_shape(recipe, target):
    """A chain has `input` and a list of steps; a graph has `inputs`, `outputs` and a map of steps."""
    if isinstance(recipe, dict) and isinstance(recipe.get("input"), str) and isinstance(recipe.get("steps"), list):
        return
    if not isinstance(recipe, dict) or not isinstance(recipe.get("steps"), dict) or not recipe["steps"]:
        raise _error("recipe.invalid", f"invalid chain in {target}", "provide an input type and a list of steps")
    inputs, outputs = recipe.get("inputs"), recipe.get("outputs")
    if not isinstance(inputs, dict) or len(inputs) != 1 or not all(isinstance(v, str) for v in inputs.values()):
        raise _error("recipe.invalid", f"invalid inputs in {target}", "name one input and its type: inputs: { clip: Video }")
    if "inputs" in recipe["steps"]:
        raise _error("recipe.invalid", f"a step in {target} is called inputs", "rename it; $inputs is the recipe's own input")
    if not isinstance(outputs, dict) or not outputs or not all(
            isinstance(o, dict) and set(o) == {"type", "from"} and all(isinstance(v, str) for v in o.values())
            for o in outputs.values()):
        raise _error("recipe.invalid", f"invalid outputs in {target}",
                     "give every output a type and a wire: reel: { type: Video, from: $reel }")


def _parse_named_step(name, step, where):
    given = step.get("in") if isinstance(step, dict) else None
    if isinstance(given, str):
        given = {None: given}      # one wire needs no port name: it goes to the main input
    if not isinstance(step, dict) or not isinstance(step.get("use"), str) or set(step) - {"use", "in", "with"} \
            or not isinstance(given, dict) or not given or not isinstance(step.get("with") or {}, dict):
        raise _error("recipe.invalid", f"invalid step {name}",
                     "write it as { use: <block>, in: $step, with: { setting: value } }", where)
    return step["use"], given, step.get("with") or {}


def _follow(ref, known, where):
    """$step or $step.port → its wire and type. Only steps written above can be read, so graphs never loop."""
    step, _, port = ref[1:].partition(".") if isinstance(ref, str) and ref.startswith("$") else ("", "", "")
    if step not in known:
        raise _error("wire.unknown", f"{ref!r} is not a step above this one",
                     "use one of: " + ", ".join("$" + k for k in known), where)
    ports = known[step]
    if port and port not in ports:
        raise _error("wire.unknown", f"{step} has no {port}",
                     "use one of: " + ", ".join(f"${step}.{p}" for p in ports), where)
    return ports[port] if port else next(iter(ports.values()))


def _origin(wire):
    """The key a wire reads from: "input", or (step index, port)."""
    return "input" if wire[0] == "input" else (wire[1], wire[2]) if wire[0] == "step" else None


def _read(wire, made):
    if wire[0] == "ref":
        return wire[1]
    return made["input"] if wire[0] == "input" else (made.get(wire[1]) or {}).get(wire[2])


def _gather(step, made):
    """Every input a step needs, or None when an earlier step has not produced it yet."""
    inputs = {port: _read(wire, made) for port, wire in step["wires"].items()}
    return inputs if all(inputs.values()) else None


def _parse_step(item, where):
    if isinstance(item, str):
        return item, {}
    if isinstance(item, dict) and len(item) == 1:
        (name, settings), = item.items()
        if isinstance(name, str) and (settings is None or isinstance(settings, dict) and all(isinstance(k, str) for k in settings)):
            return name, settings or {}
    raise _error("recipe.invalid", "invalid step", "use a block name or one block mapped to its settings", where)


def _validate(block, given, where):
    spec, result = block["settings"], {}
    unknown = sorted(set(given) - set(spec))
    if unknown:
        raise _error("setting.unknown", f"{block['id']} has no setting {', '.join(unknown)}",
                     "available: " + (", ".join(spec) or "none"), where)
    for name, rule in spec.items():
        if name not in given:
            if "default" in rule:
                result[name] = rule["default"]
            continue
        value = given[name]
        kind = rule.get("type")
        ok = {"number": isinstance(value, (int, float)) and not isinstance(value, bool),
              "integer": isinstance(value, int) and not isinstance(value, bool),
              "boolean": isinstance(value, bool), "string": isinstance(value, str)}.get(kind, True)
        if not ok or isinstance(value, float) and not math.isfinite(value):
            if name.endswith("password"):
                raise _error("setting.invalid", f"{name} must be a {kind}", "provide a password as text", where)
            raise _error("setting.invalid", f"{name} must be a {kind}, got {value!r}", f"for example {name}: {rule.get('default')}", where)
        if "enum" in rule and value not in rule["enum"]:
            raise _error("setting.invalid", f"{name} must be one of {', '.join(map(str, rule['enum']))}, got {value!r}",
                         f"for example {name}: {rule['enum'][0]}", where)
        if "minimum" in rule and value < rule["minimum"] or "maximum" in rule and value > rule["maximum"]:
            if "minimum" in rule and "maximum" in rule:
                bounds = f"between {rule['minimum']} and {rule['maximum']}"
            elif "minimum" in rule:
                bounds = f"at least {rule['minimum']}"
            else:
                bounds = f"at most {rule['maximum']}"
            raise _error("setting.invalid", f"{name} must be {bounds}, got {value!r}",
                         f"for example {name}: {rule.get('default', rule.get('minimum'))}", where)
        result[name] = value
    return result


def _public(step, in_type):
    return {k: step[k] for k in ("block_id", "version", "depth", "parent", "where")} | {
        "in_type": in_type, "out_type": in_type if step["out_type"] == "Any" else step["out_type"],
        "settings": {k: "***" if k.endswith("password") else v for k, v in step["display_settings"].items()},
        "provider": step["impl"]["machine"], "upstream_version": step["impl"].get("upstream_version")}


def _primary(ports):
    for name, port in ports.items():
        if port.get("primary"):
            return name, port["type"]
    name = next(iter(ports))
    return name, ports[name]["type"]


def _error(code, message, fix, where=""):
    exc = RuntimeError(message)
    exc.error = {"code": code, "message": message, "where": where, "fix": fix}
    return exc


def create(config, deps):
    return Pipeline(deps["registry"], deps["router"], deps["executor"], deps["store"])
