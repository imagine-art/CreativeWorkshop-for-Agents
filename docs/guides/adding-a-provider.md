# Wrapping any repository as a provider

Worked example: `providers/pillow`. The same six steps work for any tool, in any language.

## 0. Ask first: what new utilities does it bring?
We add tools for **coverage**, not for alternatives. List the utilities the repository offers
and drop every one that something already covers (`cw search`). If nothing is left, don't add
the tool. Record it in the catalog as `triaged` with a note on what it *could* add later.
Bind only the uncovered utilities; the registry rejects a second implementation.

## 1. Catalog it
Add `catalog/projects/<host>/<owner>/<repo>.yaml`: source, license, activity, and the
capabilities it can fulfil (`claims`). Check the license before anything else.

## 2. Find or write the contracts
For each operation, look in `spec/capabilities/<domain>/<group>/`. Reuse an existing
contract whenever one fits. That's what lets the router choose between tools.
Only write a new one if nothing fits; one primary input, one primary output.

## 3. Create the folder (minimal-fetch rule)
CreativeWorkshop is a working toolbox, not a link list. Never clone full upstream git history or whole repositories when only a few files are needed. In `machine.yaml`, pull only the required files or binary and direct dependencies:

- **PyPI package / wheel (`runtime.requirements`):** pin exact versions in `requirements.txt`.
- **Upstream GitHub files (`runtime.source`):** shallow, blobless sparse checkout (`--depth 1 --filter=blob:none --sparse`) of **only** the declared `paths` at a pinned `ref`, with `.git` stripped afterwards.
- **Precompiled release binary (`runtime.binary`):** fetch **only** the single OS/arch executable (SHA256-verified) into `<env>/bin`, with zero repo clone.

```
providers/<name>/
├── machine.yaml        kind: provider · upstream · runtime · bindings
├── requirements.txt    the upstream (or minimal deps), pinned to exact versions
├── src/adapter.py      the protocol loop + one function per capability
└── tests/              run inside the provider's own environment
```

## 4. Write the adapter
Speak `provider-protocol@1` (see `spec/provider-protocol/README.md`): read one JSON request per
line, answer `describe` and `invoke`, write outputs only inside `output_dir`, and turn every
failure into an error response, never a crash. Settings arrive complete; don't re-validate them.
The adapter may import only the upstream tool and the standard library.

## 5. Credit it, then check it
```bash
.venv/bin/python tools/pioneers.py        # adds them to the Pioneers wall and PIONEERS.md
.venv/bin/python tools/validate.py        # manifest, bindings, no coupling
.venv/bin/python conformance/run.py       # every binding honours its contract
```

## 6. Use it
No other file changes. The registry finds the provider by its folder, and every recipe that
uses its capabilities can now run on it.
```bash
bin/cw search <words>
bin/cw run <capability> photo.png
```
