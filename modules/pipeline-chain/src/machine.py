"""pipeline@1: every run is a recipe; a single block is a one-step recipe.

load → compile (resolve, type-check, validate settings, flatten nested recipes) → plan / run.
This slice supports chains (steps as a list). Graphs (steps as a map) are the next step.
"""
import math
import os

import yaml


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
                    recipe = yaml.safe_load(f)
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                raise _error("recipe.invalid", f"cannot read recipe {target}: {exc}", "check the file and its YAML")
            if not isinstance(recipe, dict) or not isinstance(recipe.get("input"), str) or not isinstance(recipe.get("steps"), list):
                raise _error("recipe.invalid", f"invalid chain in {target}", "provide an input type and a list of steps")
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
                "output": _primary(block["outputs"])[1], "steps": [{target: settings}]}

    def compile(self, recipe, stack=(), depth=0, where="", constraints=None):
        where = where or recipe["name"]
        current, steps = recipe["input"], []
        for number, item in enumerate(recipe.get("steps") or [], start=1):
            name, settings = _parse_step(item, f"{where} › step {number}")
            name, _, major = name.partition("@")
            here = f"{where} › step {number} ({name})"
            block_id, candidates = self.registry.resolve(name, current)
            if block_id is None:   # it may exist for another type: then the real problem is the wire
                elsewhere = [b["id"] for b in self.registry.blocks() if b["id"].endswith("." + name)]
                block_id = elsewhere[0] if len(elsewhere) == 1 else None
            if block_id is None:
                raise _error("block.unknown", f"no block {name!r} works on {current}", "use one of: "
                             + ", ".join(candidates) if candidates else "try: cw search", here)
            block = self.registry.block(block_id)
            if major and block["version"].split(".")[0] != major:
                raise _error("block.version", f"{block_id} is version {block['version']}, not @{major}",
                             f"use {block_id}@{block['version'].split('.')[0]}", here)
            in_port, in_type = _primary(block["inputs"])
            out_port, out_type = _primary(block["outputs"])
            if in_type != "Any" and in_type != current:
                converters = [b["id"] for b in self.registry.search(input_type=current, output_type=in_type)]
                raise _error("wire.type-mismatch", f"{block_id} expects {in_type}, but receives {current}",
                             f"add {converters[0]} before it" if converters else
                             f"nothing converts {current} to {in_type} yet", here)
            settings = _validate(block, settings, here)
            impls = self.router.choose(block, constraints)
            chosen = impls[0]
            if chosen["kind"] == "recipe":
                if block_id in stack:
                    raise _error("recipe.cycle", f"{block_id} contains itself", "remove the circular step", here)
                if settings:
                    raise _error("recipe.no-settings", f"{block_id} is a recipe and exposes no settings",
                                 "remove the settings from this step", here)
                inner = self.load(chosen["path"])
                steps += self.compile(inner, stack + (block_id,), depth + 1, f"{where} › {block_id}", constraints)
            else:
                steps.append({
                    "block_id": block_id, "version": block["version"], "settings": settings,
                    "deterministic": block["deterministic"], "outputs": block["outputs"],
                    "in_port": in_port, "out_port": out_port, "in_type": in_type, "out_type": out_type,
                    "impl": chosen, "fallbacks": [i for i in impls[1:] if i["kind"] == "provider"],
                    "depth": depth, "parent": where, "where": here})
            current = current if out_type == "Any" else out_type
        if recipe.get("output") and recipe["output"] != "Any" and recipe["output"] != current:
            raise _error("recipe.output-mismatch", f"{recipe['name']} promises {recipe['output']} but ends with {current}",
                         "fix the last step or the recipe's output type", where)
        return steps

    def plan(self, target, files, settings=None, constraints=None):
        recipe, steps, refs = self._prepare(target, files, settings, constraints)
        kinds = {ref["type"] for ref in refs}
        in_type = out_type = kinds.pop() if len(kinds) == 1 else "Any"
        current, planned = refs, []
        for step in steps:
            hits = [self.executor.lookup(step, {step["in_port"]: ref}) for ref in current]
            current = [hit[step["out_port"]] for hit in hits] if all(hits) else []
            record = _public(step, out_type)
            out_type = record["out_type"]
            planned.append({**record, "cached": bool(current)})
        return {"recipe": recipe["name"], "input": in_type, "output": out_type,
                "files": len(refs), "steps": planned}

    def run(self, target, files, settings=None, on_step=None, constraints=None):
        _, steps, refs = self._prepare(target, files, settings, constraints)
        results = []
        try:
            for source, ref in zip(files, refs):
                current, trail = ref, []
                for index, step in enumerate(steps, start=1):
                    done = self.executor.execute(step, {step["in_port"]: current})
                    record = _public(step, current["type"])
                    current = done["outputs"][step["out_port"]]
                    record.update(index=index, cached=done["cached"], seconds=done["seconds"],
                                  provider=done["provider"], upstream_version=done["upstream_version"], output=current)
                    trail.append(record)
                    if on_step:
                        on_step(source, record)
                results.append({"input": source, "output": current, "steps": trail})
        finally:
            self.executor.close()
        return results

    # ------------------------------------------------------------ helpers

    def _prepare(self, target, files, settings, constraints):
        recipe = self.load(target, settings)
        steps = self.compile(recipe, constraints=constraints)
        refs = self._inputs(recipe, files)
        workspace = (constraints or {}).get("workspace", "")
        for step in steps:
            step["display_settings"] = step["settings"].copy()
            for name, value in step["settings"].items():
                if not isinstance(value, str) or not value.strip():
                    continue
                if name in ("extra_audio", "extra_images", "extra_pdfs", "extra_videos"):
                    paths = value.split(",")
                elif name.endswith("_path") or name in ("reference", "second_video"):
                    paths = [value]
                else:
                    continue
                resolved = []
                for item in paths:
                    if not item.strip():
                        continue
                    path = os.path.abspath(os.path.join(workspace, os.path.expanduser(item.strip())))
                    if not os.path.isfile(path):
                        raise _error("input.not-found", f"no file at {path}", f"check {name}", step["where"])
                    if step["deterministic"]:
                        path = self.store.put(path, self.registry.type_for_file(path) or "Any")["path"]
                    resolved.append(path)
                step["settings"][name] = ",".join(resolved)
        return recipe, steps, refs

    def _inputs(self, recipe, files):
        if not files:
            raise _error("input.missing", f"{recipe['name']} needs an input file ({recipe['input']})",
                         f"add a file: cw run {recipe['name']} photo.png")
        refs = []
        for path in files:
            kind = self.registry.type_for_file(path)
            if not os.path.isfile(path):
                raise _error("input.not-found", f"no file at {path}", "check the path")
            if recipe["input"] != "Any" and kind != recipe["input"]:
                raise _error("wire.type-mismatch", f"{path} is {kind or 'an unknown type'}, but "
                             f"{recipe['name']} takes {recipe['input']}", "pass a file of the right type")
            refs.append(self.store.put(path, kind or "Any"))
        return refs

    def _suggest(self, name):
        for media_type in ("Image",):
            block_id, candidates = self.registry.resolve(name, media_type)
            if block_id:
                return block_id, [block_id]
        return None, candidates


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
            raise _error("setting.invalid", f"{name} must be between {rule.get('minimum')} and {rule.get('maximum')}, got {value!r}",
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
