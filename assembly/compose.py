"""The composition root: the ONLY code that names concrete machines.

Reads an assembly file, finds each named machine by its machine.yaml, builds them in
dependency order, and injects each machine's required contracts. Machines never import
each other; they receive what they need here.
"""
import glob
import importlib.util
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MACHINE_GROUPS = ("modules", "runtimes", "interfaces")


def compose(assembly_path):
    with open(assembly_path, encoding="utf-8") as f:
        assembly = yaml.safe_load(f)
    config = {key: os.path.join(ROOT, value) for key, value in assembly["paths"].items()}
    found = {}
    for group in MACHINE_GROUPS:
        for manifest_path in glob.glob(os.path.join(ROOT, group, "*", "machine.yaml")):
            with open(manifest_path, encoding="utf-8") as f:
                manifest = yaml.safe_load(f)
            found[manifest["machine"]] = (os.path.dirname(manifest_path), manifest)

    wanted = []
    for role, name in assembly["machines"].items():
        if name not in found:
            raise SystemExit(f"assembly: no machine called {name!r} (role {role})")
        wanted.append(found[name])

    built = {}                      # contract name → instance
    while wanted:
        progress = False
        for folder, manifest in list(wanted):
            contract, _, major = manifest["implements"].partition("@")
            needs = [r.rstrip("?") for r in manifest.get("requires", [])]
            if all(n.split("@")[0] in built or r.endswith("?") for n, r in zip(needs, manifest.get("requires", []))):
                deps = {}
                for need in needs:
                    name, _, want_major = need.partition("@")
                    if name in built:
                        if built[name][1] != want_major:
                            raise SystemExit(f"{manifest['machine']} needs {need}, assembly provides {name}@{built[name][1]}")
                        deps[name] = built[name][0]
                instance = _load(folder, manifest).create(config, deps)
                built[contract] = (instance, major)
                wanted.remove((folder, manifest))
                progress = True
        if not progress:
            missing = {r for _, m in wanted for r in m.get("requires", [])}
            raise SystemExit(f"assembly: unmet contracts {sorted(missing)}")
    return {name: instance for name, (instance, _) in built.items()}


def _load(folder, manifest):
    spec = importlib.util.spec_from_file_location(f"cw_machine_{manifest['machine'].replace('-', '_')}",
                                                  os.path.join(folder, manifest["entry"]))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    system = compose(os.environ.get("CW_ASSEMBLY", os.path.join(ROOT, "assembly", "default.yaml")))
    sys.exit(system["interface"].main(sys.argv[1:]))
