"""Build the search index, static CLI reference, job pages and sitemap.

    .venv/bin/python tools/build_site.py

Sources, all in this repository:
  docs/research/utilities.yaml   every researched utility (working, mapped or gap)
  spec/capabilities/**.yaml      utilities that work today
  recipes/**.yaml                blocks made of blocks, which also work today
  site/jobs.yaml                 common jobs, each with its own page in site/jobs/
Which tool implements a utility is deliberately left out: people search for what to do.

It also writes the numbers the README shows, so they never go stale:
  site/data/stats.json     read by the live "utilities" badge
  site/assets/stats.svg    the numbers strip under the README hero
"""
import glob
from html import escape
import json
import os
from pathlib import Path
import re
import shlex
import sys

import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = "https://imagine-art.github.io/CreativeWorkshop-for-Agents/"
REPO = "https://github.com/imagine-art/CreativeWorkshop-for-Agents"
DOMAINS = {"image": "Image", "video": "Video", "audio": "Audio", "vector": "Vector", "design": "Design",
           "font": "Fonts", "3d": "3D", "animation": "Animation", "material": "Materials",
           "document": "Documents", "media": "Any file", "color": "Colour"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Human titles are generated from the id, so the site needs no hand maintenance.
# A contract or research row can still set its own `title:` when a rule isn't good enough.
DOMAIN_NOUN = {"image": "image", "video": "video", "audio": "audio", "vector": "SVG", "design": "design",
               "font": "font", "3d": "model", "animation": "animation", "material": "texture",
               "document": "document", "media": "file", "color": "colour"}
GROUP_NOUN = {"pdf": "PDF", "subtitle": "subtitles", "pointcloud": "point cloud", "mesh": "mesh", "svg": "SVG",
              "path": "paths", "sprite": "sprite sheet", "lottie": "Lottie", "uv": "UVs", "rig": "rig",
              "rig-2d": "2D rig", "background": "background", "frames": "frames", "audio": "audio track",
              "palette": "palette", "metadata": "metadata", "texture": "texture", "pbr": "PBR maps", "lut": "LUT",
              "profile": "colour profile", "provenance": "content credentials", "subject": "subject",
              "voice": "voice", "logo": "logo", "icon": "icons", "social": "social", "brand": "brand",
              "scene": "scene", "keyframe": "keyframes", "speech": "speech", "stems": "stems", "code": "code"}
QUIET = {"geometry", "adjust", "filter", "edit", "format", "analyze", "timeline", "transform", "enhance", "effect",
         "effects", "encode", "mix", "master", "restore", "probe", "convert", "render", "extract", "inspect",
         "generate", "hash", "accessibility", "layout", "typeset", "compose", "template", "transcribe", "segment",
         "separate", "synthesize", "vectorize", "compress", "composite", "color", "stabilize", "transition",
         "animate", "optimize", "validate", "subset", "instance", "merge", "sign", "ocr", "simplify", "repair"}
NOUNS = {"properties", "histogram", "palette", "depth", "normals", "pose", "tags", "caption", "embed", "notes",
         "loudness", "tempo", "key", "pitch", "beats", "onsets", "waveform", "spectrogram", "fingerprint", "info",
         "checksum", "sharpness", "perceptual-hash", "file-type", "face-landmarks", "face-embed", "scenes", "thumbnail"}
VERB_GROUPS = {"transcribe", "generate", "separate", "synthesize", "render", "extract", "convert", "subset",
               "segment", "compress", "sign", "validate", "optimize", "detect", "analyze"}
THINGS = {"speech", "text", "characters", "music", "stems", "subtitles", "raster", "notes", "sound-effects", "voice",
          "tables", "images", "pages", "structure", "markdown", "glyphs", "vocals", "drums", "pdf", "png", "frames"}
VERBS = {"add", "align", "apply", "bake", "blur", "burn", "change", "check", "clean", "compress", "concat", "convert",
         "crop", "cut", "decimate", "denoise", "detect", "develop", "downsample", "edit", "encrypt", "extract", "fill",
         "fix", "flip", "generate", "inspect", "instance", "measure", "merge", "mix", "normalize", "optimize", "pack",
         "pad", "remesh", "remove", "render", "repair", "replace", "resize", "retarget", "reverse", "rotate", "scale",
         "separate", "sharpen", "simplify", "slice", "split", "stabilize", "strip", "subset", "sync", "trace",
         "transform", "trim", "unpack", "unwrap", "upscale", "validate", "watermark"}
GENERATED = {"3d": "3D model"}                               # what generation makes: "3D model from image"
WORDS = {"3d": "3D", "2d": "2D", "svg": "SVG", "pdf": "PDF", "pdfa": "PDF/A", "ocr": "OCR", "lut": "LUT",
         "icc": "ICC", "gif": "GIF", "hdr": "HDR", "c2pa": "C2PA", "woff2": "WOFF2", "gltf": "glTF", "usd": "USD",
         "uv": "UV", "ai": "AI", "docx": "DOCX", "pptx": "PPTX", "xlsx": "XLSX", "html": "HTML", "epub": "EPUB",
         "png": "PNG", "jpeg": "JPEG", "webp": "WebP", "srt": "SRT", "vtt": "VTT", "midi": "MIDI", "ico": "ICO",
         "qr": "QR", "cvd": "colour-blindness", "dpi": "DPI", "fps": "FPS", "lufs": "LUFS", "eq": "EQ"}


TITLES = load(Path(ROOT, "site", "titles.yaml"))


def words(slug):
    return [WORDS.get(w, w) for w in slug.split("-") if w]


def title_for(domain, group, operation, recipe=False):
    """A short human title from the id: image.background.remove → "Remove background"."""
    op = words(operation)
    obj = GROUP_NOUN.get(group) if group not in QUIET else None
    noun = obj or DOMAIN_NOUN.get(domain, domain)
    if recipe and not operation.startswith(("from-", "to-")):
        text = op                                              # recipes are named things: "Retro avatar"
    elif operation.startswith("from-"):
        made = GENERATED.get(domain, DOMAIN_NOUN.get(domain, domain))
        text = [GROUP_NOUN.get(group, noun) if group != "generate" else made, "from"] + op[1:]
    elif operation.startswith("to-"):
        text = [noun, "to"] + op[1:]
    elif "to" in op[1:-1]:                                     # pdf-to-docx → "PDF to DOCX"
        text = op
    elif group in VERB_GROUPS and (operation in THINGS or op[0].lower() not in VERBS) and operation not in NOUNS:
        text = [group] + op                                    # "Transcribe speech", "Render thumbnail"
    elif operation in NOUNS:                                   # image.analyze.depth → "Image depth"
        text = [DOMAIN_NOUN.get(domain, domain)] + op
    else:                                                      # verb first, then what it acts on
        lower = " ".join(op).lower()
        if noun.lower().split()[0] in lower or noun.lower()[:5] in lower:
            text = op                                          # the action already names its object
        elif len(op) > 1 and op[1] not in ("in", "out", "to", "off", "up", "on", "from"):
            text = [op[0], noun] + op[1:]                      # "Remove video background"
        else:
            text = op + [noun]                                 # "Crop image"
    sentence = " ".join(text)
    return sentence[:1].upper() + sentence[1:]


# Every utility belongs to exactly one task, the first rule that matches. Plain words, one level.
def task_for(domain, group, operation):
    op = operation
    if group in ("analyze", "probe", "inspect", "detect", "ocr", "transcribe", "hash", "accessibility") \
            or op.startswith(("detect", "measure", "inspect", "read", "validate", "compare", "estimate", "check", "verify")):
        return "analyze"
    if group in ("generate", "synthesize") or (op.startswith(("generate", "from-")) and group not in ("logo",)):
        return "generate"
    if op.startswith(("remove", "strip", "clean", "repair", "redact", "trim-silence")) or group == "background" \
            or op in ("denoise", "dehum", "declip", "declick", "deblur", "dereverb", "remove-silence"):
        return "clean"
    if group in ("enhance", "restore", "master", "stabilize") or op.startswith(
            ("upscale", "sharpen", "normalize", "colorize", "interpolate", "enhance", "auto", "optimize", "compress")):
        return "enhance"
    if group in ("convert", "format", "encode", "vectorize") or op.startswith(("convert", "to-", "export", "develop")) \
            or "-to-" in op or op in ("raster", "rasterize", "pdf", "png", "trace"):
        return "convert"
    if op.startswith(("merge", "concat", "split", "join", "separate", "stack", "pack", "unpack", "extract", "mix",
                      "combine", "sprite", "atlas", "slice")) or group in ("separate", "frames", "audio", "mix"):
        return "combine"
    return "edit"


def entry(uid, summary, inp, out, priority, status, title=None, recipe=False):
    domain, group, operation = (uid.split(".") + ["", ""])[:3]
    return {"id": uid, "title": title or TITLES.get(uid) or title_for(domain, group, operation, recipe),
            "domain": domain, "domainLabel": DOMAINS.get(domain, domain.title()),
            "task": task_for(domain, group, operation),
            "group": group, "operation": operation, "summary": (summary or "").strip(),
            "input": inp or "", "output": out or "", "priority": priority or "P1", "status": status}


def main(jobs=None):
    def primary_type(ports):
        return next((p["type"] for p in ports.values() if p.get("primary")), "")

    items, contracts = {}, {}
    bound = {b for path in Path(ROOT, "providers").glob("*/machine.yaml")
             for b in load(path).get("bindings") or []}
    research = load(os.path.join(ROOT, "docs", "research", "utilities.yaml")) or {}
    for u in research.get("utilities", []):
        status = "mapped" if u.get("implementation") else "gap"
        items[u["id"]] = entry(u["id"], u.get("summary"), u.get("input"), u.get("output"), u.get("priority"), status,
                               u.get("title"))
    for path in glob.glob(os.path.join(ROOT, "spec", "capabilities", "**", "*.yaml"), recursive=True):
        c = load(path)
        uid = c["capability"]
        if uid + "@" + str(c["version"]).split(".")[0] not in bound:
            continue
        contracts[uid] = c
        old = items.get(uid, {})
        items[uid] = entry(uid, c["summary"], primary_type(c["inputs"]), primary_type(c["outputs"]),
                           old.get("priority", "P0"), "working", c.get("title"))
        extra_inputs = {name: port["type"] for name, port in c["inputs"].items()
                        if not port.get("primary") and not port.get("optional")}
        if extra_inputs:
            items[uid]["extraInputs"] = extra_inputs
    for path in glob.glob(os.path.join(ROOT, "recipes", "**", "*.yaml"), recursive=True):
        r = load(path)
        # a graph names its ports; the first input and output are the main ones
        takes = r.get("input") or next(iter(r["inputs"].values()))
        makes = r.get("output") or next(iter(r["outputs"].values()))["type"]
        name = next(iter(r["inputs"])) if "inputs" in r else takes.lower()
        contracts[r["recipe"]] = {"inputs": {name: {"type": takes, "primary": True}},
                                  "source": Path(path).relative_to(ROOT).as_posix()}
        items[r["recipe"]] = {**entry(r["recipe"], r.get("summary"), takes, makes, "P1", "working",
                                      r.get("title"), recipe=True),
                              "recipe": True}
    jobs = jobs or load(Path(ROOT, "site", "jobs.yaml"))
    check_jobs(jobs, items, contracts)
    out = sorted(items.values(), key=lambda e: ({"working": 0, "mapped": 1, "gap": 2}[e["status"]], e["id"]))
    os.makedirs(os.path.join(ROOT, "site", "data"), exist_ok=True)
    with open(os.path.join(ROOT, "site", "data", "utilities.json"), "w", encoding="utf-8") as f:
        json.dump({"utilities": out}, f, separators=(",", ":"), ensure_ascii=False)
    counts = {s: sum(1 for e in out if e["status"] == s) for s in ("working", "mapped", "gap")}
    projects = len({u.get("implementation") for u in research.get("utilities", [])
                    if u.get("implementation") not in (None, "recipe")})
    write_reference(out, contracts)
    write_jobs(jobs, items, contracts)
    write_stats(len(out), counts["working"], len({e["domain"] for e in out}), projects)
    print(f"✓ {len(out)} utilities · {counts['working']} working · {counts['mapped']} mapped · {counts['gap']} gaps")


def utility(item, contract, command=None):
    """One utility as HTML: names, file types, summary and settings. Job pages add a command and explain each setting."""
    uid = item["id"]
    flags = [f'<li><code>--{escape(name.replace("_", "-"))}</code> {escape(port["type"])} file '
             f'({"optional" if port.get("optional") else "required"})</li>'
             for name, port in contract["inputs"].items() if not port.get("primary")]
    for key, rule in (contract.get("settings") or {}).items():
        choices = rule.get("enum") or [rule["type"]]
        hint = " | ".join(map(str, choices))
        if "minimum" in rule and "maximum" in rule:
            hint += f' from {rule["minimum"]} to {rule["maximum"]}'
        if "default" in rule and "password" not in key:
            hint += f' (default {json.dumps(rule["default"], ensure_ascii=False)})'
        if command and rule.get("description"):
            hint += f': {rule["description"]}'
        flags.append(f'<li><code>--{escape(key.replace("_", "-"))}</code> {escape(hint)}</li>')
    html = [f'<article id="{escape(uid)}"><h3><a href="{"../" if command else "./"}?q={escape(uid)}">'
            f'{escape(item["title"])}</a></h3>'
            f'<code>{escape(uid)}</code> · {escape(item["input"])} → {escape(item["output"])}'
            f'<p>{escape(item["summary"])}</p>']
    if command:
        html.append(f'<div class="code-box"><pre><code>{escape(command)}</code></pre></div>')
        if item.get("recipe"):
            html.append(f'<p>A recipe with fixed settings. <a href="{REPO}/blob/main/{escape(contract["source"])}">'
                        'See its steps</a>.</p>')
    if flags:
        html.append("<ul>" + "".join(flags) + "</ul>")
    return "\n".join([*html, "</article>"])


def write_reference(items, contracts):
    groups = {}
    for item in items:
        if item["status"] == "working":
            groups.setdefault(item["domain"], []).append(item)
    sections = []
    for domain, entries in groups.items():
        sections.append(f'<section id="{escape(domain)}"><h2>{escape(entries[0]["domainLabel"])}</h2>')
        for item in entries:
            sections.append(utility(item, contracts[item["id"]]))
        sections.append('<a class="back" href="#reference">Back to media types</a></section>')
    links = " ".join(f'<a href="#{escape(d)}">{escape(entries[0]["domainLabel"])}</a>'
                     for d, entries in groups.items())
    site = Path(ROOT, "site")
    template = (site / "reference.template").read_text(encoding="utf-8")
    page = template.replace("{{ domains }}", links).replace("{{ utilities }}", "\n".join(sections))
    (site / "reference.html").write_text(page, encoding="utf-8")


def example_problem(example, contract, types):
    """Why an example command would not run as its contract stands today, or None."""
    source, *options = shlex.split(example)
    inputs, settings = contract["inputs"], contract.get("settings") or {}
    files = {name: source for name, port in inputs.items() if port.get("primary")}
    kinds = {"string": (str,), "boolean": (bool,), "integer": (int,), "number": (int, float)}
    for flag, text in zip(options[::2], options[1::2] + [""]):
        name = flag.removeprefix("--").replace("-", "_")
        rule = settings.get(name)
        if name in inputs:
            files[name] = text
        elif rule is None:
            return f"has no {flag} setting"
        else:
            value = text if rule["type"] == "string" else yaml.safe_load(text)
            if type(value) not in kinds[rule["type"]] or value not in rule.get("enum", [value]) \
                    or "minimum" in rule and value < rule["minimum"] or "maximum" in rule and value > rule["maximum"]:
                return f"does not accept {flag} {text}"
    for name, port in inputs.items():
        if name not in files:
            if not port.get("optional"):
                return f"also needs --{name.replace('_', '-')}"
        elif port["type"] != "Any" and Path(files[name]).suffix[1:] not in types[port["type"]]["extensions"]:
            return f"takes {port['type']} files, not {files[name]}"


def check_jobs(jobs, items, contracts):
    """Stop the build before a page promises something that does not work."""
    types = load(Path(ROOT, "spec", "media-types", "types.yaml"))["types"]
    pages = [job for group in jobs.values() for job in group]
    slugs = [job["slug"] for job in pages]
    problems = [f"{slug} is listed twice" for slug in sorted(set(slugs)) if slugs.count(slug) > 1]
    for job in pages:
        problems += [f"{job['slug']}: there is no related job called {slug}" for slug in job["related"] if slug not in slugs]
        for uid, example in job["tools"].items():
            if uid not in items:
                problem = "does not exist"
            elif items[uid]["status"] != "working":
                problem = "does not work yet"
            else:
                problem = example_problem(example, contracts[uid], types)
            if problem:
                problems.append(f"{job['slug']}: {uid} {problem}")
    if problems:
        raise SystemExit("\n".join("site/jobs.yaml: " + problem for problem in problems))


def write_jobs(jobs, items, contracts):
    """One static page per job, a page that lists them, and the sitemap of the whole site."""
    site = Path(ROOT, "site")
    folder = site / "jobs"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.html"):
        old.unlink()
    home = (site / "index.html").read_text(encoding="utf-8")
    template = (site / "job.template").read_text(encoding="utf-8")
    for part in ("header", "footer"):       # the home page's own, with its links pointing one folder up
        html = re.search(rf"<{part}[ >].*?</{part}>", home, re.S)[0]
        template = template.replace("{{ %s }}" % part, re.sub(r'(href|src)="(?!https?:)(\./)?', r'\1="../', html))

    def write(name, title, description, body):
        values = {"title": escape(f"{title} · CreativeWorkshop"), "description": escape(description),
                  "url": SITE + "jobs/" + name.replace("index.html", ""), "heading": escape(title), "body": body}
        page = re.sub(r"\{\{ (\w+) \}\}", lambda match: values[match[1]], template)
        (folder / name).write_text(page, encoding="utf-8")

    def links(entries):
        return '<ul class="job-list">' + "".join(
            f'<li><a href="{job["slug"]}.html">{escape(job["title"])}</a> {escape(job["description"])}</li>'
            for job in entries) + "</ul>"

    by_slug = {job["slug"]: job for group in jobs.values() for job in group}
    for kind, group in jobs.items():
        for job in group:
            text = re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(job["text"]))
            write(job["slug"] + ".html", job["title"], job["description"], f"""
<p>{text}</p>
<p>Tools download the first time you use them, then run on your computer. They do not upload your file.</p>
<h2>Ask your AI assistant</h2>
<ul class="say">{"".join(f"<li>“{escape(line)}”</li>" for line in job["say"])}</ul>
<p>This works with an assistant that can run commands on your computer, such as Claude Code or Cursor. The first time, give it this:</p>
<div class="code-box"><pre><code>From now on, use {REPO} as my creative toolbox. Set it up and follow its AGENTS.md, so it is always ready.</code></pre></div>
<h2>Or run it yourself</h2>
<p>After <a href="{REPO}#for-developers-and-ai-agent-power-users">setup</a>, put your own file in place of the example. On Windows, use <code>bin\\cw.cmd</code>. The result is saved next to your file, which stays as it was.</p>
{"".join(utility(items[uid], contracts[uid], f"bin/cw run {uid} {example}") for uid, example in job["tools"].items())}
<h2>Related jobs</h2>
{links(by_slug[slug] for slug in job["related"])}
<p><a href="./">All common jobs</a> · <a href="../">Search all tools</a></p>""")

    nav = " ".join(f'<a href="#{kind.lower()}">{escape(kind)}</a>' for kind in jobs)
    write("index.html", "Common jobs for images, video, audio and PDF",
          "Pick a job to see what it does, its limits, what to ask an AI assistant and the command to run. "
          "The tools run on your own computer.", f"""
<p>Pick a job to see what it does, its limits and how to run it. Looking for something else? <a href="../">Search all tools</a>.</p>
<nav aria-label="Media types">{nav}</nav>
""" + "\n".join(f'<section id="{kind.lower()}"><h2>{escape(kind)}</h2>{links(group)}</section>' for kind, group in jobs.items()))

    urls = [SITE, SITE + "reference.html", SITE + "jobs/", *(f"{SITE}jobs/{slug}.html" for slug in by_slug)]
    (site / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{url}</loc></url>\n" for url in urls) + "</urlset>\n", encoding="utf-8")


def write_stats(total, working, domains, projects):
    with open(os.path.join(ROOT, "site", "data", "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"utilities": total, "working": working, "domains": domains, "projects": projects,
                   "badge": f"{working} working \u00b7 {total} listed"}, f)
    cells = [(f"{total}", "utilities"), (f"{working}", "work today"), (f"{domains}", "creative domains"),
             (f"{projects}", "projects mapped")]
    w, h = 1600, 240
    col = w / len(cells)
    font = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
             f'aria-label="{total} utilities, {working} work today, {domains} creative domains, {projects} projects mapped">',
             '<defs><linearGradient id="n" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#C9A6FF"/>'
             '<stop offset="0.55" stop-color="#7C5CFF"/><stop offset="1" stop-color="#FF7AA2"/></linearGradient>'
             '<radialGradient id="g" cx="0.5" cy="0" r="0.9"><stop offset="0" stop-color="#7C5CFF" stop-opacity="0.22"/>'
             '<stop offset="1" stop-color="#0B0B0C" stop-opacity="0"/></radialGradient></defs>',
             f'<rect width="{w}" height="{h}" rx="28" fill="#0B0B0C"/><rect width="{w}" height="{h}" rx="28" fill="url(#g)"/>',
             f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="27" fill="none" stroke="#26262D" stroke-width="2"/>']
    for i, (number, label) in enumerate(cells):
        cx = col * i + col / 2
        parts.append(f'<text x="{cx}" y="128" text-anchor="middle" font-family="{font}" font-size="92" font-weight="700" '
                     f'letter-spacing="-3" fill="url(#n)">{number}</text>')
        parts.append(f'<text x="{cx}" y="182" text-anchor="middle" font-family="{font}" font-size="30" fill="#9A9AA3">{label}</text>')
        if i:
            parts.append(f'<rect x="{col * i - 1}" y="60" width="2" height="120" fill="#26262D"/>')
    parts.append("</svg>")
    with open(os.path.join(ROOT, "site", "assets", "stats.svg"), "w", encoding="utf-8") as f:
        f.write("".join(parts))


if __name__ == "__main__":
    main()
