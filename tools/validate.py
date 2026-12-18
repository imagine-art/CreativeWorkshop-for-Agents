"""Repo checks: manifests, the no-coupling rule, bindings, contracts and recipes.

    .venv/bin/python tools/validate.py
"""
import ast
import glob
import os
import sys

import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = ("modules", "runtimes", "interfaces", "providers", "crawlers", "kits")
REQUIRED = ("machine", "kind", "implements", "entry", "version", "status", "license")
problems = []


def load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# 1. machine manifests
machines = {}
for group in GROUPS:
    for path in glob.glob(os.path.join(ROOT, group, "*", "machine.yaml")):
        m, folder = load(path), os.path.dirname(path)
        machines[m.get("machine")] = folder
        missing = [k for k in REQUIRED if k not in m]
        if missing:
            problems.append(f"{os.path.relpath(path, ROOT)}: missing {', '.join(missing)}")
        if m.get("machine") != os.path.basename(folder):
            problems.append(f"{os.path.relpath(path, ROOT)}: machine name must equal its folder name")

# 2. the no-coupling rule: no machine imports another machine, or reaches into the repo
forbidden = {name.replace("-", "_") for name in machines} | set(GROUPS) | {"assembly", "spec"}
for name, folder in machines.items():
    for py in glob.glob(os.path.join(folder, "**", "*.py"), recursive=True):
        with open(py, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                top = mod.split(".")[0]
                if top in forbidden and top != name.replace("-", "_"):
                    problems.append(f"{os.path.relpath(py, ROOT)}: imports {mod!r}; machines may only depend on contracts")
                if mod in ("importlib", "importlib.util") or mod.startswith("importlib.machinery"):
                    problems.append(f"{os.path.relpath(py, ROOT)}: dynamic imports belong in assembly/, not in machines")

# 3. capability contracts: exactly one primary input and output
capabilities = {}
for path in glob.glob(os.path.join(ROOT, "spec", "capabilities", "**", "*.yaml"), recursive=True):
    c = load(path)
    capabilities[c["capability"]] = c
    expected = os.path.relpath(path, os.path.join(ROOT, "spec", "capabilities"))[:-5].replace(os.sep, ".")
    if c["capability"] != expected:
        problems.append(f"{os.path.relpath(path, ROOT)}: id {c['capability']} should be {expected}")
    for side in ("inputs", "outputs"):
        if sum(bool(p.get("primary")) for p in c[side].values()) != 1:
            problems.append(f"{c['capability']}: needs exactly one primary {side[:-1]}")

# 4. bindings point at real contracts with the right major version
for path in glob.glob(os.path.join(ROOT, "providers", "*", "machine.yaml")):
    m = load(path)
    for binding in (m.get("bindings") or []):
        cap, _, major = binding.partition("@")
        if cap not in capabilities or capabilities[cap]["version"].split(".")[0] != major:
            problems.append(f"{m['machine']}: binding {binding} has no matching contract in spec/")

# 5. utility first: contracts and recipes describe WHAT, never which tool does it
import re  # noqa: E402
tools = sorted(n for n, folder in machines.items() if os.path.basename(os.path.dirname(folder)) == "providers")
pattern = re.compile(r"\b(" + "|".join(map(re.escape, tools)) + r")\b", re.IGNORECASE) if tools else None
for path in glob.glob(os.path.join(ROOT, "spec", "**", "*.yaml"), recursive=True) + \
        glob.glob(os.path.join(ROOT, "recipes", "**", "*.yaml"), recursive=True):
    with open(path, encoding="utf-8") as f:
        match = pattern and pattern.search(f.read())
    if match:
        problems.append(f"{os.path.relpath(path, ROOT)}: names the tool {match.group(0)!r}; say what to do, not which tool does it")

# 6. every recipe compiles (names resolve, wires type-check, no cycles)
sys.path.insert(0, os.path.join(ROOT, "assembly"))
from compose import compose  # noqa: E402  (tooling may compose the system; machines may not)

system = compose(os.path.join(ROOT, "assembly", "default.yaml"))
problems += system["registry"].problems
for path in sorted(glob.glob(os.path.join(ROOT, "recipes", "**", "*.yaml"), recursive=True)):
    try:
        system["pipeline"].compile(system["pipeline"].load(path))
    except Exception as exc:
        problems.append(f"{os.path.relpath(path, ROOT)}: {getattr(exc, 'error', {}).get('message', exc)}")

# 7. credit: every project we build on is thanked in README.md and PIONEERS.md
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pioneers  # noqa: E402

for name in pioneers.stale():
    problems.append(f"{name}: a tool isn't credited yet. Run: .venv/bin/python tools/pioneers.py")

if problems:
    print("✗ " + "\n✗ ".join(problems))
    sys.exit(1)
print(f"✓ {len(machines)} machines · {len(capabilities)} capabilities · recipes compile · "
      f"no machine imports another · no contract or recipe names a tool · every pioneer credited")
