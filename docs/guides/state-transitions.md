# Where CreativeWorkshop keeps state

Use this map to trace a result from the catalog to an exported file. Each row groups related transitions by the code that owns the state. A browser tab, a request, a provider process and the on-disk cache have different lifetimes.

## Catalog and browser

| Owner | State and transitions |
|---|---|
| [Research merge](../../tools/research_merge.py) and [site build](../../tools/build_site.py) | Research decisions merge or reassign entries. Integrated and certified catalog records survive regeneration. The site starts each research item as a gap or a mapped implementation. A matching versioned binding or a recipe makes it working. The index, counts and reference come from that snapshot. |
| [Catalog startup](../../site/app.js) | Loading the index leads to interactive search or a retry link. On startup, URL parameters restore the query, filters and browse mode. The run mode comes from a saved preference or the platform. |
| [Search and filters](../../site/app.js) | Home → browse or type → pending debounce → results or empty state. Submitting runs immediately. The status filter limits candidates, then task and media options narrow them. Unavailable choices reset to All. The chips, mobile selects and URL reflect those choices. Escape or home clears the search. |
| [Results](../../site/app.js) | A new result set resets the visible count. Show more appends a batch and moves focus to its first summary. Exact IDs open a card. A redraw remembers open IDs from the previous list. |
| [Commands and copy](../../site/app.js) | Opening a working card builds a command or prompt. Changing mode updates all open cards. Copy disables the button until the clipboard succeeds or manual selection takes over, then a timer restores the label. |

## From a request to a file

| Owner | State and transitions |
|---|---|
| [Launchers](../../bin) and [composition](../../assembly/compose.py) | Missing Python or YAML triggers environment setup. Each pending machine becomes available when its dependencies are ready. Missing machines, incompatible versions or a pass with no progress stop startup. |
| [Registry](../../modules/registry-files/src/machine.py) and [router](../../modules/router-simple/src/machine.py) | A declaration can acquire a provider or a recipe. Conflicts become validation problems. Recipe levels depend on nested steps. The router chooses a matching implementation or reports an unavailable pin or missing implementation. |
| [CLI](../../interfaces/interface-cli/src/machine.py) | Arguments become a target, files and typed settings. During a run, changing source resets the displayed recipe parent. Step and cache counts span the batch. A failed step stops the run before export. |
| [MCP](../../interfaces/interface-mcp/src/machine.py) | Each line is dispatched independently. Initialization negotiates a version without gating later calls. Notifications have no reply. Malformed requests produce protocol errors. Tool failures return structured errors. Relative paths start at the workspace. Only exports are confined to it. |
| [Compilation](../../modules/pipeline-chain/src/machine.py) | A block becomes a one-step recipe. Each step resolves against the current type, validates settings and selects an implementation. Nested recipes expand until a provider, a cycle or a validation error. An Any output preserves the incoming type for the next step. |
| [Preparation and planning](../../modules/pipeline-chain/src/machine.py) | Both plan and run resolve inputs. Deterministic steps snapshot secondary files, so replacing an overlay changes the cache lookup. Public settings retain the supplied paths. A plan can populate the file store without invoking a provider. It follows cached outputs only while every input hits. A mixed batch can remain Any in the plan. |
| [Execution](../../modules/executor-local/src/machine.py) | Each source starts a new chain. A cache hit advances directly. A miss or a non-deterministic step opens or reuses a provider session. Only validated files in the step workspace enter the store. A failure tries any configured fallback. Every attempt releases its workspace and the batch closes its sessions. |
| [File store](../../modules/store-cas-fs/src/machine.py) | Missing objects and cache records are staged and replaced on disk. A missing object or malformed JSON invalidates a lookup. Provider and upstream versions participate in cache keys. Bump the provider patch version when a fix changes cached output. |
| [CLI export](../../interfaces/interface-cli/src/machine.py) and [MCP export](../../interfaces/interface-mcp/src/machine.py) | A generated name is reserved by exclusive creation. A collision advances the number. A failed copy removes that partial file. An explicit single CLI output path can replace a file. Earlier exports can survive a later export error. |

## Provider lifetime

| Owner | State and transitions |
|---|---|
| [Environment](../../runtimes/runtime-venv/src/machine.py) | A matching installation stamp allows reuse. A missing or changed stamp triggers setup, including any pinned source or binary. Only completed setup writes the stamp. |
| [Session](../../runtimes/runtime-venv/src/machine.py) and [adapters](../../providers) | A spawned process waits for a request, returns a result or error, then waits again. EOF, a crash, an interrupt or an optional timeout ends the session. Closing first allows a normal exit, then forces a stalled process to stop. |
| [Color names](../../providers/color-names/src/adapter.py), [Markdown](../../providers/markitdown/src/adapter.py), [OCR](../../providers/rapidocr/src/adapter.py) and [cutouts](../../providers/rembg/src/adapter.py) | The first use loads a dataset, converter or model. Later calls in the same process reuse it. Closing the process drops it. |
| [Images](../../providers/pillow/src/adapter.py) and [metadata](../../providers/piexif/src/adapter.py) | Frame position, palette, transparency and orientation affect later reads and saves. Stripping tags must keep the palette and any transparent color. Unsupported edits and multi-frame edits fail before publishing a misleading result. |
| [Media timelines](../../providers/ffmpeg/src/adapter.py) | Stream presence and duration determine audio padding, concatenation and overlay lifetime. A subtitle enters at its start and leaves at its end. Sampling and splitting accumulate files before the archive is published. |
| [Workbooks](../../providers/markitdown/src/adapter.py) and [PDFs](../../providers/pdfcpu/src/adapter.py) | A requested sheet or the first sheet supplies a table export. Full Markdown extraction visits every sheet. A merge starts with the primary PDF and appends each requested PDF once in order. |
| [PDF redaction](../../providers/pymupdf/src/adapter.py) and [OCR](../../providers/rapidocr/src/adapter.py) | Redaction collects annotations on the selected pages and applies them before saving. OCR renders each page, filters detections by confidence, then embeds an invisible text layer. |
| [Content credentials](../../providers/c2pa-python/src/adapter.py) | Signing uses a supplied pair or creates a test identity when both paths are empty. Verification distinguishes an absent manifest from a readable manifest and a failed read. |
| [Color](../../providers/colour-science/src/adapter.py), [SVG](../../providers/scour/src/adapter.py) and [compression](../../providers/caesium-clt/src/adapter.py) | JSON overrides the initial color settings before LUT generation. The SVG path parser tracks the current point, subpath origin and command. Compression publishes a staged result or copies the original if the tool returned no file. |
| [Fonts](../../providers/fonttools/src/adapter.py) | Static instancing pins chosen axes and resolves the remaining axes at their defaults. A static input needs no instancing. [Shaping](../../providers/harfbuzz/src/adapter.py) advances the pen for each glyph. [QA](../../providers/fontspector/src/adapter.py) clears the previous report before validating the new one. |

For a regression, exercise both sides of the transition. For example, run an overlay twice, replace only the overlay bytes, then plan and run again. Check the resulting pixels as well as the reported cache state. See [contribution checks](../../CONTRIBUTING.md) and [browser checks](../../site/README.md).
