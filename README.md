<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-on-dark.svg">
  <img src="docs/brand/logo-on-light.svg" alt="CreativeWorkshop for Agents" width="440">
</picture>

<br />

# CreativeWorkshop for Agents

Edit images, cut video, clean up audio and process PDFs locally with **CreativeWorkshop**.<br />
Run a command with `cw`, connect the **MCP server**, or combine steps in a **YAML recipe**.

[![Checks](https://github.com/imagine-art/CreativeWorkshop-for-Agents/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/imagine-art/CreativeWorkshop-for-Agents/actions/workflows/checks.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-6A3FE0.svg?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Utilities](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fimagine-art.github.io%2FCreativeWorkshop-for-Agents%2Fdata%2Fstats.json&query=%24.badge&label=Utilities&color=8B6BFF&style=flat-square)](https://imagine-art.github.io/CreativeWorkshop-for-Agents/)

<h3><a href="https://imagine-art.github.io/CreativeWorkshop-for-Agents/">Search every utility →</a></h3>

[Quickstart](#quickstart) • [How it works](#how-it-works) • [Recipes](#recipes) • [What's inside](#whats-inside) • [MCP setup](#mcp-setup) • [Contribute](#contribute) • [Pioneers](#pioneers)

<br />

<img src="docs/assets/hero.png" alt="Write a recipe, run it with cw, get results: a photo turned into a negative glow, a retro avatar and a vector logo" width="100%" />

</div>

---

## Quickstart

Install [Git](https://git-scm.com/) and [uv](https://github.com/astral-sh/uv). Try the bundled landscape image first. This recipe resizes it, applies a vintage print effect and writes `retro-avatar.webp` in the repository folder.

macOS / Linux:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/imagine-art/CreativeWorkshop-for-Agents
cd CreativeWorkshop-for-Agents
git sparse-checkout set bin assembly spec modules runtimes interfaces providers recipes examples
bin/cw search resize
bin/cw run recipes/image/social/retro-avatar.yaml examples/landscape.png -o retro-avatar.webp
```

Windows (PowerShell):

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/imagine-art/CreativeWorkshop-for-Agents
cd CreativeWorkshop-for-Agents
git sparse-checkout set bin assembly spec modules runtimes interfaces providers recipes examples
bin\cw.cmd search resize
bin\cw.cmd run recipes\image\social\retro-avatar.yaml examples\landscape.png -o retro-avatar.webp
```

The first run installs the dependencies for the tools the recipe uses. Repeat runs can reuse cached steps. For a full development checkout, clone without the sparse options.

<div align="center">

<a href="https://imagine-art.github.io/CreativeWorkshop-for-Agents/"><img src="https://imagine-art.github.io/CreativeWorkshop-for-Agents/assets/stats.svg" alt="How many utilities CreativeWorkshop maps, how many work today, across how many creative domains and open-source projects" width="100%" /></a>

</div>

## How it works

Start with a utility name. Use `describe` to check the settings and `plan` to see the steps before writing a result.

```bash
bin/cw describe image.geometry.resize
bin/cw plan image.geometry.resize examples/landscape.png --width 320 --explain
bin/cw run image.geometry.resize examples/landscape.png --width 320 -o thumbnail.png
bin/cw inspect thumbnail.png
```

The result is a 320 × 213 PNG. Without `-o`, the CLI writes beside the input. Use a unique output path to keep earlier results.

Each utility has a typed input, a typed output and one implementation. The engine checks that the steps fit together and runs each provider in its own Python environment. Use `--explain` to see the provider, version and license.

Use trusted inputs and providers. Separate environments isolate dependencies. Network blocking requires macOS with `sandbox-exec` available. See [Security](SECURITY.md) and the [architecture guide](docs/ARCHITECTURE.md).

## Recipes

The [photo-to-logo recipe](recipes/image/logo/from-photo.yaml) turns a raster image into an SVG. Save a recipe as YAML or run it by ID.

```yaml
recipe: image.logo.from-photo
version: 1.0.0
summary: Turn a photo into a flat, scalable logo-style SVG.
input: Image
output: Vector
steps:
  - geometry.resize:  { width: 640 }
  - adjust.posterize: { bits: 2 }
  - vectorize.trace:  { curves: smooth, ignore_specks: 8 }
```

```bash
bin/cw run image.logo.from-photo examples/landscape.png -o logo.svg
```

Recipes can call other recipes. For example, [retro avatar](recipes/image/social/retro-avatar.yaml) runs [vintage print](recipes/image/effect/vintage-print.yaml) between resizing the image and saving it as WebP.

## What's inside

[Browse runnable utilities](https://imagine-art.github.io/CreativeWorkshop-for-Agents/?status=working) or run `bin/cw describe <utility>` to check settings and defaults.

| Task | Utility or recipe | Input → output |
| --- | --- | --- |
| [Trace an image](https://imagine-art.github.io/CreativeWorkshop-for-Agents/?q=image.vectorize.trace) | `image.vectorize.trace` | Image → SVG |
| [Make a GIF](recipes/video/social/clip-to-gif.yaml) | `video.social.clip-to-gif` | Video → GIF |
| [Clean up a podcast](recipes/audio/podcast/clean-and-loud.yaml) | `audio.podcast.clean-and-loud` | Audio → Audio |
| [Preview a PDF](recipes/document/pdf/to-preview-image.yaml) | `document.pdf.to-preview-image` | PDF → WebP |
| [Prepare a web font](recipes/font/web/optimize-latin.yaml) | `font.web.optimize-latin` | Font → WOFF2 |
| [Prepare a mesh for printing](recipes/3d/print/ready-mesh.yaml) | `3d.print.ready-mesh` | Mesh → STL |

Working today also covers offline AI background removal, OCR, PDF and Office conversion, metadata, and Content Credentials. The [roadmap](https://imagine-art.github.io/CreativeWorkshop-for-Agents/?status=coming) covers AI image upscaling, speech-to-text, audio stem separation, Blender 3D rendering, and generative image and audio workflows. See the [coverage map](docs/research/coverage.md) for proposed implementations and gaps.

## MCP setup

Point your MCP client at the local server and choose a workspace for output files. It exposes five tools, `search`, `describe`, `plan`, `run` and `inspect`.

```json
{
  "mcpServers": {
    "creative-workshop": {
      "command": "/path/to/CreativeWorkshop-for-Agents/bin/cw-mcp",
      "env": { "CW_WORKSPACE": "/path/to/your/project" }
    }
  }
}
```

See the [MCP guide](interfaces/interface-mcp/README.md) for Windows, client configuration and a test session. You can also select **Give to AI** on a [ready utility](https://imagine-art.github.io/CreativeWorkshop-for-Agents/?status=working) to copy a prompt.

## Contribute

Run `bin/cw search <words>` to check what already exists.

| You are adding | You touch |
| :--- | :--- |
| A new utility from a new tool | `catalog/` · `spec/capabilities/` · `providers/<tool>/` |
| A recipe | one file in `recipes/` |
| A new kind of file | `spec/media-types/` |

The engine never changes for any of these. Start with [CONTRIBUTING.md](CONTRIBUTING.md),
[request a utility](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/new?template=utility-request.yml) or
[suggest a tool](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/new?template=tool-suggestion.yml). Sign your commits with
`git commit -s`.

<details>
<summary><strong>What's in this repository</strong></summary>

| Folder | What |
| :--- | :--- |
| `spec/` | contracts: utilities, media types, machine contracts, provider protocol |
| `providers/` | the tools behind the utilities, one folder each |
| `modules/` | store, registry, router, executor, pipeline, each replaceable |
| `runtimes/` | dependencies and process management for each provider |
| `interfaces/` | the `cw` command and MCP server |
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
<a href="https://github.com/ArtifexSoftware"><img src="https://github.com/ArtifexSoftware.png?size=52" width="26" height="26" alt="ArtifexSoftware" title="ArtifexSoftware: pdf2docx · powers 1 utility"></a> <a href="https://github.com/colour-science"><img src="https://github.com/colour-science.png?size=52" width="26" height="26" alt="colour-science" title="colour-science: colour · powers 3 utilities"></a> <a href="https://github.com/contentauth"><img src="https://github.com/contentauth.png?size=52" width="26" height="26" alt="contentauth" title="contentauth: c2pa-python · powers 2 utilities"></a> <a href="https://github.com/danielgatis"><img src="https://github.com/danielgatis.png?size=52" width="26" height="26" alt="danielgatis" title="danielgatis: rembg · powers 3 utilities"></a> <a href="https://github.com/deeplook"><img src="https://github.com/deeplook.png?size=52" width="26" height="26" alt="deeplook" title="deeplook: svglib · powers 1 utility"></a> <a href="https://github.com/facelessuser"><img src="https://github.com/facelessuser.png?size=52" width="26" height="26" alt="facelessuser" title="facelessuser: coloraide · powers 5 utilities"></a> <a href="https://github.com/FFmpeg"><img src="https://github.com/FFmpeg.png?size=52" width="26" height="26" alt="FFmpeg" title="FFmpeg: FFmpeg · powers 56 utilities"></a> <a href="https://github.com/fonttools"><img src="https://github.com/fonttools.png?size=52" width="26" height="26" alt="fonttools" title="fonttools: fontspector, fonttools · powers 10 utilities"></a> <a href="https://github.com/h2non"><img src="https://github.com/h2non.png?size=52" width="26" height="26" alt="h2non" title="h2non: filetype.py · powers 2 utilities"></a> <a href="https://github.com/harfbuzz"><img src="https://github.com/harfbuzz.png?size=52" width="26" height="26" alt="harfbuzz" title="harfbuzz: harfbuzz · powers 2 utilities"></a> <a href="https://github.com/heuer"><img src="https://github.com/heuer.png?size=52" width="26" height="26" alt="heuer" title="heuer: segno · powers 1 utility"></a> <a href="https://github.com/hMatoba"><img src="https://github.com/hMatoba.png?size=52" width="26" height="26" alt="hMatoba" title="hMatoba: Piexif · powers 3 utilities"></a> <a href="https://github.com/jgm"><img src="https://github.com/jgm.png?size=52" width="26" height="26" alt="jgm" title="jgm: pandoc · powers 1 utility"></a> <a href="https://github.com/JohannesBuchner"><img src="https://github.com/JohannesBuchner.png?size=52" width="26" height="26" alt="JohannesBuchner" title="JohannesBuchner: imagehash · powers 1 utility"></a> <a href="https://github.com/jsvine"><img src="https://github.com/jsvine.png?size=52" width="26" height="26" alt="jsvine" title="jsvine: pdfplumber · powers 1 utility"></a> <a href="https://github.com/librosa"><img src="https://github.com/librosa.png?size=52" width="26" height="26" alt="librosa" title="librosa: librosa · powers 3 utilities"></a> <a href="https://github.com/linebender"><img src="https://github.com/linebender.png?size=52" width="26" height="26" alt="linebender" title="linebender: resvg · powers 3 utilities"></a> <a href="https://github.com/Lymphatus"><img src="https://github.com/Lymphatus.png?size=52" width="26" height="26" alt="Lymphatus" title="Lymphatus: caesium-clt · powers 3 utilities"></a> <a href="https://github.com/meodai"><img src="https://github.com/meodai.png?size=52" width="26" height="26" alt="meodai" title="meodai: color-names · powers 1 utility"></a> <a href="https://github.com/microsoft"><img src="https://github.com/microsoft.png?size=52" width="26" height="26" alt="microsoft" title="microsoft: markitdown · powers 2 utilities"></a> <a href="https://github.com/mikedh"><img src="https://github.com/mikedh.png?size=52" width="26" height="26" alt="mikedh" title="mikedh: trimesh · powers 5 utilities"></a> <a href="https://github.com/pdfcpu"><img src="https://github.com/pdfcpu.png?size=52" width="26" height="26" alt="pdfcpu" title="pdfcpu: pdfcpu · powers 11 utilities"></a> <a href="https://github.com/pymupdf"><img src="https://github.com/pymupdf.png?size=52" width="26" height="26" alt="pymupdf" title="pymupdf: PyMuPDF · powers 3 utilities"></a> <a href="https://github.com/pypdfium2-team"><img src="https://github.com/pypdfium2-team.png?size=52" width="26" height="26" alt="pypdfium2-team" title="pypdfium2-team: pypdfium2 · powers 2 utilities"></a> <a href="https://github.com/python-pillow"><img src="https://github.com/python-pillow.png?size=52" width="26" height="26" alt="python-pillow" title="python-pillow: Pillow · powers 41 utilities"></a><br>
<a href="https://github.com/qpdf"><img src="https://github.com/qpdf.png?size=52" width="26" height="26" alt="qpdf" title="qpdf: qpdf · powers 2 utilities"></a> <a href="https://github.com/RapidAI"><img src="https://github.com/RapidAI.png?size=52" width="26" height="26" alt="RapidAI" title="RapidAI: RapidOCR · powers 2 utilities"></a> <a href="https://github.com/rtmigo"><img src="https://github.com/rtmigo.png?size=52" width="26" height="26" alt="rtmigo" title="rtmigo: img2texture · powers 1 utility"></a> <a href="https://github.com/scikit-image"><img src="https://github.com/scikit-image.png?size=52" width="26" height="26" alt="scikit-image" title="scikit-image: scikit-image · powers 5 utilities"></a> <a href="https://github.com/scour-project"><img src="https://github.com/scour-project.png?size=52" width="26" height="26" alt="scour-project" title="scour-project: scour · powers 3 utilities"></a> <a href="https://github.com/typst"><img src="https://github.com/typst.png?size=52" width="26" height="26" alt="typst" title="typst: typst · powers 2 utilities"></a> <a href="https://github.com/visioncortex"><img src="https://github.com/visioncortex.png?size=52" width="26" height="26" alt="visioncortex" title="visioncortex: vtracer · powers 1 utility"></a> <a href="https://github.com/WhyNotHugo"><img src="https://github.com/WhyNotHugo.png?size=52" width="26" height="26" alt="WhyNotHugo" title="WhyNotHugo: python-barcode · powers 1 utility"></a> <a href="https://github.com/xhtml2pdf"><img src="https://github.com/xhtml2pdf.png?size=52" width="26" height="26" alt="xhtml2pdf" title="xhtml2pdf: xhtml2pdf · powers 1 utility"></a>
</p>

<sub>34 pioneers · who built what: [PIONEERS.md](PIONEERS.md)</sub>
<!-- pioneers:end -->

---

## License

CreativeWorkshop is an [Imagine Art](https://www.imagine.art) project, licensed under
[Apache-2.0](LICENSE). See also [NOTICE](NOTICE). Each tool behind a utility keeps its own
license (`cw describe <block> --explain`) and is credited in [PIONEERS.md](PIONEERS.md).
