"""registry@1: every block, its contract, and the one thing that implements it.

One utility, one implementation: a second tool or recipe for a utility that is already
covered adds nothing, so it is reported as a problem and ignored.

Reads three kinds of files and nothing else:
  spec/capabilities/**.yaml      contracts
  providers/*/machine.yaml       native implementations (bindings)
  recipes/**.yaml                composed implementations, or new blocks
"""
import difflib
import glob
import os

import yaml


class Registry:
    def __init__(self, spec_dir, providers_dir, recipes_dir):
        self.types = _load(os.path.join(spec_dir, "media-types", "types.yaml"))["types"]
        self._blocks = {}
        self.problems = []
        for path in sorted(glob.glob(os.path.join(spec_dir, "capabilities", "**", "*.yaml"), recursive=True)):
            self._add_capability(_load(path))
        for path in sorted(glob.glob(os.path.join(providers_dir, "*", "machine.yaml"))):
            self._add_provider(path, _load(path))
        for path in sorted(glob.glob(os.path.join(recipes_dir, "**", "*.yaml"), recursive=True)):
            self._add_recipe(path, _load(path), recipes_dir)
        self._levels = {}
        for block_id in self._blocks:
            self._blocks[block_id]["level"] = self._level(block_id, ())

    # ------------------------------------------------------------ registry@1

    def blocks(self):
        return sorted(self._blocks.values(), key=lambda b: b["id"])

    def block(self, block_id):
        return self._blocks.get(block_id.split("@")[0])

    def media_type(self, name):
        return self.types.get(name)

    def type_for_file(self, path):
        ext = os.path.splitext(path)[1].lstrip(".").lower()
        for name, spec in self.types.items():
            if ext in spec.get("extensions", []):
                return name
        return None

    def resolve(self, name, current_type):
        """Full id, or a short name resolved in the home domain of the type flowing through."""
        name = name.split("@")[0]
        if name in self._blocks:
            return name, []
        home = (self.types.get(current_type) or {}).get("home")
        if home and f"{home}.{name}" in self._blocks:
            return f"{home}.{name}", []
        if f"media.{name}" in self._blocks:
            return f"media.{name}", []
        fitting = [b["id"] for b in self.blocks() if _primary(b["inputs"])[1] in (current_type, "Any")]
        short = {f.split(".", 1)[1]: f for f in fitting}
        close = difflib.get_close_matches(name, list(short) + fitting, n=5, cutoff=0.4)
        unique = list(dict.fromkeys(short.get(c, c) for c in close))
        return None, unique or fitting[:8]

    def search(self, text="", input_type=None, output_type=None):
        words = [w for w in text.lower().replace(".", " ").split() if w]
        found = []
        for b in self.blocks():
            if input_type and _primary(b["inputs"])[1] not in (input_type, "Any"):
                continue
            result = _primary(b["outputs"])[1]
            if output_type and result != output_type and not (result == "Any" and input_type == output_type):
                continue
            haystack = f"{b['id']} {b['summary']}".lower()
            score = sum(w in haystack for w in words)
            if score or not words:
                found.append((-score, b["id"], b))
        return [b for _, _, b in sorted(found)]

    # ------------------------------------------------------------ loading

    def _add_capability(self, c):
        self._blocks[c["capability"]] = {
            "id": c["capability"], "version": c["version"], "summary": c["summary"],
            "inputs": c["inputs"], "outputs": c["outputs"], "settings": c.get("settings") or {},
            "deterministic": c.get("deterministic", True), "defined_by": "spec",
            "implementations": []}

    def _add_provider(self, path, m):
        if m.get("kind") != "provider":
            return
        for binding in (m.get("bindings") or []):
            block_id, _, major = binding.partition("@")
            block = self._blocks.get(block_id)
            if block is None or block["version"].split(".")[0] != major:
                self.problems.append(f"{m['machine']}: binds {binding}, which is not in spec/")
                continue
            if block["implementations"]:
                self.problems.append(f"{m['machine']}: {block_id} is already covered; "
                                     "bind only utilities nothing covers yet")
                continue
            block["implementations"].append({
                "kind": "provider", "machine": m["machine"], "dir": os.path.dirname(path),
                "manifest": m, "status": m.get("status", "experimental"), "version": m.get("version"),
                "upstream_version": (m.get("upstream") or {}).get("version")})

    def _add_recipe(self, path, r, recipes_dir):
        block_id = r.get("recipe")
        expected = os.path.relpath(path, recipes_dir)[:-len(".yaml")].replace(os.sep, ".")
        if block_id != expected:
            self.problems.append(f"{path}: 'recipe: {block_id}' should be '{expected}' (it comes from the path)")
            return
        impl = {"kind": "recipe", "path": path, "status": r.get("status", "experimental"),
                "version": r.get("version"), "steps": r.get("steps", [])}
        existing = self._blocks.get(block_id)
        if existing:   # a recipe that composes a contract from spec/
            if existing["implementations"]:
                self.problems.append(f"{path}: {block_id} is already covered; a recipe adds nothing here")
                return
            if (_primary(existing["inputs"])[1], _primary(existing["outputs"])[1]) != (r["input"], r["output"]):
                self.problems.append(f"{path}: ports {r['input']} → {r['output']} don't match the contract of {block_id}")
                return
            existing["implementations"].append(impl)
            return
        self._blocks[block_id] = {
            "id": block_id, "version": r.get("version", "0.1.0"), "summary": r.get("summary", ""),
            "inputs": {r["input"].lower(): {"type": r["input"], "primary": True}},
            "outputs": {r["output"].lower(): {"type": r["output"], "primary": True}},
            "settings": {}, "deterministic": True, "defined_by": "recipe", "implementations": [impl]}

    def _level(self, block_id, stack):
        """Pyramid level: 1 for atoms, 1 + the highest level inside for recipes."""
        if block_id in self._levels:
            return self._levels[block_id]
        block = self._blocks.get(block_id)
        if block is None or block_id in stack:
            return 0
        if any(i["kind"] == "provider" for i in block["implementations"]):
            level = 1
        else:
            level, current = 0, _primary(block["inputs"])[1]
            recipe = next((i for i in block["implementations"] if i["kind"] == "recipe"), None)
            for item in (recipe or {}).get("steps", []):
                name = item if isinstance(item, str) else next(iter(item))
                inner, _ = self.resolve(name, current)
                if inner is None:
                    break
                level = max(level, self._level(inner, stack + (block_id,)))
                out_type = _primary(self._blocks[inner]["outputs"])[1]
                if out_type != "Any":
                    current = out_type
            level += 1
        self._levels[block_id] = level
        return level


def _primary(ports):
    for name, port in ports.items():
        if port.get("primary"):
            return name, port["type"]
    name = next(iter(ports))
    return name, ports[name]["type"]


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def create(config, deps):
    return Registry(config["spec_dir"], config["providers_dir"], config["recipes_dir"])
