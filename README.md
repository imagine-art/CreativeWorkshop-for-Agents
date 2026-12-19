<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-on-dark.svg">
  <img src="docs/brand/logo-on-light.svg" alt="CreativeWorkshop" width="440">
</picture>

<br />

# Everything creative. One toolbox.

**Built for people and AI agents. Ask for what you want: crop it, trace it, master it, render it.**<br />
**CreativeWorkshop runs the best open-source tool for the job.**<br />
**Snap utilities into recipes, nest recipes into bigger ones, and build anything from one small step to a full production.**

[![Checks](https://github.com/imagine-art/CreativeWorkshop-for-Agents/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/imagine-art/CreativeWorkshop-for-Agents/actions/workflows/checks.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-6A3FE0.svg?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Utilities](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fimagine-art.github.io%2FCreativeWorkshop-for-Agents%2Fdata%2Fstats.json&query=%24.badge&label=Utilities&color=8B6BFF&style=flat-square)](https://imagine-art.github.io/CreativeWorkshop-for-Agents/)

<h3><a href="https://imagine-art.github.io/CreativeWorkshop-for-Agents/">Search every utility →</a></h3>

[Quickstart](#quickstart) • [How it works](#how-it-works) • [Recipes](#recipes-building-blocks-all-the-way-down) • [What's inside](#whats-inside) • [For AI agents](#for-ai-agents) • [Contribute](#contribute) • [Pioneers](#pioneers)

<br />

<img src="docs/assets/hero.png" alt="Write a recipe, run it with cw, get results: a photo turned into a negative glow, a retro avatar and a vector logo" width="100%" />

<br />
<br />

<a href="https://imagine-art.github.io/CreativeWorkshop-for-Agents/"><img src="https://imagine-art.github.io/CreativeWorkshop-for-Agents/assets/stats.svg" alt="How many utilities CreativeWorkshop maps, how many work today, across how many creative domains and open-source projects" width="100%" /></a>

</div>

---

## Simple on the surface. A whole workshop underneath.

Every creative tool you need already exists. It's just scattered across thousands of repositories,
languages and licenses. CreativeWorkshop gathers them into one box with one way in.

| Promise | What it means for you |
| :--- | :--- |
| **Ask for *what*, never *which tool*** | You say `background.remove` or `vectorize.trace`. Picking and running the tool is the box's job. Curious? Add `--explain`. |
| **One utility, one implementation** | No duplicates and no settings jungle. Each utility is covered by the single best open-source project for it. |
| **Building blocks all the way down** | Utilities snap into recipes. Recipes are utilities too, so they nest into bigger ones. |
| **Nothing is coupled** | Every part is a small machine with a contract. Replace one, or delete it, and the rest keeps working. |
| **Safe by default** | Every tool runs in its own isolated environment, pinned to an exact version (with network access blocked on macOS). |
| **Credit first** | Everyone we build on is on the [Pioneers](#pioneers) wall, automatically. |

---

## Quickstart

**Using an AI assistant (Claude, Cursor, Codex, etc.)?** Share this repository link and tell it what you need, or [search the utility catalog](https://imagine-art.github.io/CreativeWorkshop-for-Agents/) and click **Give to AI** on any tool.

**Running it yourself (macOS, Linux, or Windows):** you need Git and [uv](https://github.com/astral-sh/uv).

macOS / Linux:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/imagine-art/CreativeWorkshop-for-Agents
cd CreativeWorkshop-for-Agents
git sparse-checkout set bin assembly spec modules runtimes interfaces providers recipes examples
bin/cw search
bin/cw run recipes/image/social/retro-avatar.yaml examples/landscape.png -o retro-avatar.webp
```

Windows (PowerShell):

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/imagine-art/CreativeWorkshop-for-Agents
cd CreativeWorkshop-for-Agents
git sparse-checkout set bin assembly spec modules runtimes interfaces providers recipes examples
bin\cw.cmd search
bin\cw.cmd run recipes\image\social\retro-avatar.yaml examples\landscape.png -o retro-avatar.webp
```

The last command writes `retro-avatar.webp` in the repository folder. No git history or unused docs are downloaded, and each tool installs only the files and packages it needs on first use. After that, repeated steps come straight from the cache.

---

## How it works

**1. Ask.** Name a utility, or hand over a recipe.<br />
**2. Plan.** Names are resolved, every connection is type checked, and steps already done are reused.<br />
**3. Run.** Each step runs in its tool's own sandbox and hands back a result. Nothing else is touched.

```mermaid
flowchart LR
    you["You or an AI agent"] -->|"cw run"| pipeline["Pipeline<br/>resolve · type check · plan"]
    pipeline --> router["Router<br/>pick the implementation"]
    router --> executor["Executor<br/>cache · run · fall back"]
    executor --> a["Tool A<br/>own sandbox"]
    executor --> b["Tool B<br/>own sandbox"]
    executor --> c["Tool C<br/>own sandbox"]
```

Five verbs do everything:

| Verb | Does |
| :--- | :--- |
| `cw search` | find utilities by words or by type (`--in Image --out Vector`) |
| `cw describe` | what a utility does, its inputs and settings |
| `cw plan` | what will happen, before it happens |
| `cw run` | run a utility or a recipe on one file or a whole folder |
| `cw inspect` | a file's properties |

---

## Recipes: building blocks all the way down

A recipe is a YAML file. Each line is one utility, like a chained call:

```yaml
recipe: image.logo.from-photo
input: Image
output: Vector
steps:
  - geometry.resize:  { width: 640 }
  - adjust.posterize: { bits: 2 }
  - vectorize.trace:  { curves: smooth }    # Image goes in, Vector comes out
```

The type flowing through decides which names are available, so `path.simplify` after
`vectorize.trace` just works. Recipes are utilities too, which builds a pyramid:

| Level | What | Example |
| :--- | :--- | :--- |
| Atoms | one operation | `image.filter.blur` |
| Techniques | a few atoms | `image.effect.vintage-print` |
| Tasks | a job someone needs done | `image.social.retro-avatar` |
| Productions | a whole deliverable | a brand kit, a podcast episode |

Improve one block at the bottom and everything built on it gets better.

---

## What's inside

**[Search every utility on the website →](https://imagine-art.github.io/CreativeWorkshop-for-Agents/)** Type what you want to do in plain words and it finds the
utility, with what goes in, what comes out, and whether it works today.

- **Working today:** **211 utilities** across image editing, AI cutout, compression, and vision (offline AI background removal, subject mask, crop-to-subject, offline OCR, crop, resize, retouch, overlays, blend modes, alpha masks, lossy/lossless compression, GIF assemble/optimize, sprite sheets, tileable textures, 3D LUT color grading, denoise, edge detection, perspective warp, perceptual hashing, SSIM/PSNR comparison, slicing, grid collages, frame extraction, palette extraction, SVG tracing), video (trim, concat, split, frame extract/assemble, text and image overlays, subtitle burn-in, side-by-side stacking, 3D LUT color grading, reframe 9:16, compress, GIF/WebP, thumbnails, subtitles), audio (trim, concat, mix tracks, split, fade, LUFS normalize, denoise, dehum, format conversion, beat/tempo/pitch analysis), PDF and documents (searchable OCR PDFs, PDF compress and merge, PDF/DOCX/PPTX/XLSX/HTML to Markdown, XLSX/CSV/Office conversions, PDF to DOCX, HTML to PDF, Markdown to PDF, table extraction, permanent redaction, split, image extraction, page edit, rotate, encrypt/decrypt, watermark, page numbers, repair, text/PNG render, markup conversion, typesetting), vector and design (SVG optimize/minify, SVG recolor, SVG crop-to-content, PDF to SVG, SVG to PNG, SVG to PDF, SVG path normalization, text-to-path outlining, QR codes, barcodes), fonts (WOFF2/WOFF/TTF/OTF outline conversion, variable font instancing, subset, rename, glyph SVGs, OpenType QA validation, HarfBuzz text shaping and measurement), 3D meshes (GLB/glTF/OBJ/STL/PLY/OFF/3MF conversion, inspect, measure, repair, transform), color (ICC profile inspection, OKLCH/HSL/RGB, WCAG contrast, harmonies, CVD simulation, 3D LUT create/convert, 30,000+ color names), media utilities (metadata read/strip/write, file-type detection, checksums, C2PA Content Credentials signing and verification), and 27 ready-to-use cross-domain recipes.
- **Mapped next:** AI image upscaling, speech-to-text, audio stem separation, Blender 3D rendering, and generative image/audio workflows. Each one already has the open-source project that will power it picked out.
  See the [coverage map](docs/research/coverage.md).
- **Not covered yet:** a short list of utilities with no good open-source option. Know one?
  [Suggest a tool](../../issues/new?template=tool-suggestion.yml).

The numbers above and the website update themselves from this repository on every change.

---

## For AI agents

CreativeWorkshop is built so an agent never needs to know a single tool by name.

- **Today:** an agent writes a recipe or calls `cw` directly. Every error says what went wrong, where, and how to fix it.
- **Today, over MCP:** `bin/cw-mcp` (`bin\cw-mcp.cmd` on Windows) is an MCP server with the same five verbs as tools (`search`, `describe`, `plan`, `run`, `inspect`), so any MCP client can use the whole box. Results stay inside a workspace folder you choose.

```json
{ "mcpServers": { "creative-workshop": {
    "command": "/path/to/CreativeWorkshop-for-Agents/bin/cw-mcp",
    "env": { "CW_WORKSPACE": "/path/to/your/project" } } } }
```

On Windows, set `"command"` to `"C:\\path\\to\\CreativeWorkshop-for-Agents\\bin\\cw-mcp.cmd"`.

More in [interfaces/interface-mcp](interfaces/interface-mcp/README.md). Read the full design in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Contribute

This is a true open-source project: the box grows with every utility people add.

| You are adding | You touch |
| :--- | :--- |
| A new utility from a new tool | `catalog/` · `spec/capabilities/` · `providers/<tool>/` |
| A recipe | one file in `recipes/` |
| A new kind of file | `spec/media-types/` |

The engine never changes for any of these. Start with [CONTRIBUTING.md](CONTRIBUTING.md),
[request a utility](../../issues/new?template=utility-request.yml) or
[suggest a tool](../../issues/new?template=tool-suggestion.yml). Sign your commits with
`git commit -s`.

<details>
<summary><strong>What's in this repository</strong></summary>

| Folder | What |
| :--- | :--- |
| `spec/` | contracts: utilities, media types, machine contracts, provider protocol |
| `providers/` | the tools behind the utilities, one folder each |
| `modules/` | store, registry, router, executor, pipeline, each replaceable |
| `runtimes/` | one isolated environment per tool (network blocked on macOS) |
| `interfaces/` | the `cw` command |
| `assembly/` | the only place that names machines |
| `recipes/` | blocks made of blocks |
| `conformance/`, `tests/`, `tools/` | the checks that keep every promise true |

</details>

[GOVERNANCE.md](GOVERNANCE.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SECURITY.md](SECURITY.md)

---

<!-- pioneers:start -->
## Pioneers

Every utility here exists because these people and projects built it first. Thank you.

<p align="left">
<a href="https://github.com/ArtifexSoftware"><img src="https://github.com/ArtifexSoftware.png?size=52" width="26" height="26" alt="ArtifexSoftware" title="ArtifexSoftware: pdf2docx · powers 1 utility"></a><a href="https://github.com/colour-science"><img src="https://github.com/colour-science.png?size=52" width="26" height="26" alt="colour-science" title="colour-science: colour · powers 3 utilities"></a><a href="https://github.com/contentauth"><img src="https://github.com/contentauth.png?size=52" width="26" height="26" alt="contentauth" title="contentauth: c2pa-python · powers 2 utilities"></a><a href="https://github.com/danielgatis"><img src="https://github.com/danielgatis.png?size=52" width="26" height="26" alt="danielgatis" title="danielgatis: rembg · powers 3 utilities"></a><a href="https://github.com/deeplook"><img src="https://github.com/deeplook.png?size=52" width="26" height="26" alt="deeplook" title="deeplook: svglib · powers 1 utility"></a><a href="https://github.com/facelessuser"><img src="https://github.com/facelessuser.png?size=52" width="26" height="26" alt="facelessuser" title="facelessuser: coloraide · powers 5 utilities"></a><a href="https://github.com/FFmpeg"><img src="https://github.com/FFmpeg.png?size=52" width="26" height="26" alt="FFmpeg" title="FFmpeg: FFmpeg · powers 56 utilities"></a><a href="https://github.com/fonttools"><img src="https://github.com/fonttools.png?size=52" width="26" height="26" alt="fonttools" title="fonttools: fontspector, fonttools · powers 10 utilities"></a><a href="https://github.com/h2non"><img src="https://github.com/h2non.png?size=52" width="26" height="26" alt="h2non" title="h2non: filetype.py · powers 2 utilities"></a><a href="https://github.com/harfbuzz"><img src="https://github.com/harfbuzz.png?size=52" width="26" height="26" alt="harfbuzz" title="harfbuzz: harfbuzz · powers 2 utilities"></a><a href="https://github.com/heuer"><img src="https://github.com/heuer.png?size=52" width="26" height="26" alt="heuer" title="heuer: segno · powers 1 utility"></a><a href="https://github.com/hMatoba"><img src="https://github.com/hMatoba.png?size=52" width="26" height="26" alt="hMatoba" title="hMatoba: Piexif · powers 3 utilities"></a><a href="https://github.com/jgm"><img src="https://github.com/jgm.png?size=52" width="26" height="26" alt="jgm" title="jgm: pandoc · powers 1 utility"></a><a href="https://github.com/JohannesBuchner"><img src="https://github.com/JohannesBuchner.png?size=52" width="26" height="26" alt="JohannesBuchner" title="JohannesBuchner: imagehash · powers 1 utility"></a><a href="https://github.com/jsvine"><img src="https://github.com/jsvine.png?size=52" width="26" height="26" alt="jsvine" title="jsvine: pdfplumber · powers 1 utility"></a><a href="https://github.com/librosa"><img src="https://github.com/librosa.png?size=52" width="26" height="26" alt="librosa" title="librosa: librosa · powers 3 utilities"></a><a href="https://github.com/linebender"><img src="https://github.com/linebender.png?size=52" width="26" height="26" alt="linebender" title="linebender: resvg · powers 3 utilities"></a><a href="https://github.com/Lymphatus"><img src="https://github.com/Lymphatus.png?size=52" width="26" height="26" alt="Lymphatus" title="Lymphatus: caesium-clt · powers 3 utilities"></a><a href="https://github.com/meodai"><img src="https://github.com/meodai.png?size=52" width="26" height="26" alt="meodai" title="meodai: color-names · powers 1 utility"></a><a href="https://github.com/microsoft"><img src="https://github.com/microsoft.png?size=52" width="26" height="26" alt="microsoft" title="microsoft: markitdown · powers 2 utilities"></a><a href="https://github.com/mikedh"><img src="https://github.com/mikedh.png?size=52" width="26" height="26" alt="mikedh" title="mikedh: trimesh · powers 5 utilities"></a><a href="https://github.com/pdfcpu"><img src="https://github.com/pdfcpu.png?size=52" width="26" height="26" alt="pdfcpu" title="pdfcpu: pdfcpu · powers 11 utilities"></a><a href="https://github.com/pymupdf"><img src="https://github.com/pymupdf.png?size=52" width="26" height="26" alt="pymupdf" title="pymupdf: PyMuPDF · powers 3 utilities"></a><a href="https://github.com/pypdfium2-team"><img src="https://github.com/pypdfium2-team.png?size=52" width="26" height="26" alt="pypdfium2-team" title="pypdfium2-team: pypdfium2 · powers 2 utilities"></a><a href="https://github.com/python-pillow"><img src="https://github.com/python-pillow.png?size=52" width="26" height="26" alt="python-pillow" title="python-pillow: Pillow · powers 41 utilities"></a><a href="https://github.com/qpdf"><img src="https://github.com/qpdf.png?size=52" width="26" height="26" alt="qpdf" title="qpdf: qpdf · powers 2 utilities"></a><a href="https://github.com/RapidAI"><img src="https://github.com/RapidAI.png?size=52" width="26" height="26" alt="RapidAI" title="RapidAI: RapidOCR · powers 2 utilities"></a><a href="https://github.com/rtmigo"><img src="https://github.com/rtmigo.png?size=52" width="26" height="26" alt="rtmigo" title="rtmigo: img2texture · powers 1 utility"></a><a href="https://github.com/scikit-image"><img src="https://github.com/scikit-image.png?size=52" width="26" height="26" alt="scikit-image" title="scikit-image: scikit-image · powers 5 utilities"></a><a href="https://github.com/scour-project"><img src="https://github.com/scour-project.png?size=52" width="26" height="26" alt="scour-project" title="scour-project: scour · powers 3 utilities"></a><br>
<a href="https://github.com/typst"><img src="https://github.com/typst.png?size=52" width="26" height="26" alt="typst" title="typst: typst · powers 2 utilities"></a><a href="https://github.com/visioncortex"><img src="https://github.com/visioncortex.png?size=52" width="26" height="26" alt="visioncortex" title="visioncortex: vtracer · powers 1 utility"></a><a href="https://github.com/WhyNotHugo"><img src="https://github.com/WhyNotHugo.png?size=52" width="26" height="26" alt="WhyNotHugo" title="WhyNotHugo: python-barcode · powers 1 utility"></a><a href="https://github.com/xhtml2pdf"><img src="https://github.com/xhtml2pdf.png?size=52" width="26" height="26" alt="xhtml2pdf" title="xhtml2pdf: xhtml2pdf · powers 1 utility"></a>
</p>

<sub>34 pioneers · who built what: [PIONEERS.md](PIONEERS.md)</sub>
<!-- pioneers:end -->

---

## License

CreativeWorkshop is an [Imagine Art](https://www.imagine.art) project, licensed under
[Apache-2.0](LICENSE). See also [NOTICE](NOTICE). Each tool behind a utility keeps its own
license (`cw describe <block> --explain`) and is credited in [PIONEERS.md](PIONEERS.md).
