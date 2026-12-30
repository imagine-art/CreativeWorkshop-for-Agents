"""d2 provider: speaks provider-protocol@1 and draws diagrams from a few lines of text."""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import outline  # noqa: E402

PROVIDER, VERSION = "d2", "0.12.1"
CAPABILITY = "design.diagram.from-text"
SVG = outline.SVG
COLORS = {"blue": 0, "gray": 1, "colorful": 5, "colorblind": 8, "earth": 103, "green": 104, "dark": 200}
ARRANGE = {"curved": "dagre", "square": "elk"}
FACES = ("regular", "bold", "semibold", "italic", "mono", "mono-bold", "mono-semibold", "mono-italic")
LINE_HELP = "write one thing per line: a name, name: label, or a -> b: label"


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _program():
    folder = os.path.join(sys.prefix, "Scripts" if os.name == "nt" else "bin")
    name = "d2.exe" if os.name == "nt" else "d2"
    found = shutil.which(name, path=folder) or shutil.which(name, path=os.path.join(sys.prefix, "bin")) or shutil.which(name)
    if not found:
        raise Stop("provider.missing-program", "the diagram program is not installed", f"run: bin/cw add {PROVIDER}")
    return found


def _source(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            text = f.read()
    except UnicodeDecodeError as exc:
        raise Stop("text.encoding", "the text is not saved as UTF-8", "save it as UTF-8") from exc
    if not any(line.strip() and not line.strip().startswith("#") for line in text.splitlines()):
        raise Stop("text.empty", "the text describes nothing to draw", LINE_HELP)
    return text


def _complaint(report, lines):
    """The first problem in words, with its line."""
    for line in report.splitlines():
        found = re.search(r"\.txt:(\d+):(\d+): (.+)", line)
        if found:
            number = int(found[1])
            said = found[3].strip()
            if "access denied" in said:
                return Stop("text.other-file", f"line {number} brings in another file", "put everything into one text")
            return Stop("text.invalid", f"line {min(number, lines)}: {said}", LINE_HELP)
    if "access denied" in report:
        return Stop("text.picture", "the diagram has a picture from another file", "remove the picture; no other file is read while drawing")
    last = next((line for line in reversed(report.splitlines()) if line.strip()), "the diagram could not be drawn")
    return Stop("text.invalid", re.sub(r"^err: ", "", last.strip()), LINE_HELP)


def _run(text, settings, font, folder):
    source, made = os.path.join(folder, "diagram.txt"), os.path.join(folder, "diagram.svg")
    if settings.get("direction", "auto") != "auto":
        text += f"\ndirection: {settings['direction']}\n"           # the last word wins
    with open(source, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    options = ["--layout", ARRANGE[settings.get("lines", "curved")], "--theme", str(COLORS[settings.get("colors", "blue")]),
               "--pad", str(int(settings.get("margin", 40))), "--target", "", "--omit-version",
               "--bundle=false", "--allow-local-files=false"]        # nothing is fetched and no other file is read
    if settings.get("sketch"):
        options.append("--sketch")
    if settings.get("background", "solid") == "transparent":
        options += ["--background", "transparent"]
    if font:
        plain = os.path.join(folder, "font.ttf")
        shutil.copyfile(font, plain)
        for face in FACES:
            options += [f"--font-{face}", plain]
    clean = {name: value for name, value in os.environ.items()
             if not name.startswith("D2_") and name not in ("DEBUG", "SCALE", "IMG_CACHE", "OMIT_VERSION")}
    done = subprocess.run([_program(), *options, source, made], capture_output=True, text=True, encoding="utf-8", errors="replace", env=clean)
    if done.returncode or not os.path.isfile(made):
        if font and "font" in done.stderr and ".txt:" not in done.stderr:
            raise Stop("font.unusable", "this font cannot be used for a diagram", "give a TTF font")
        raise _complaint(done.stderr, text.count("\n") + 1)
    return ET.parse(made).getroot()


def _faces(root):
    """{class name: Face} from the fonts inside the drawing, which are then taken out of it."""
    faces = {}
    for style in root.iter(SVG + "style"):
        css = style.text or ""
        fonts = {name.strip("\"' "): base64.b64decode(data) for name, data in re.findall(
            r"@font-face\s*\{\s*font-family:\s*([^;]+);\s*src:\s*url\(\"?data:[^,]*,([A-Za-z0-9+/=]+)\"?\)[^}]*\}", css)}
        for selector, name in re.findall(r"\.(text[\w-]*)\s*\{\s*font-family:\s*([^;}]+)", css):
            if name.strip("\"' ") in fonts:
                faces[selector] = outline.Face(fonts[name.strip("\"' ")])
        style.text = re.sub(r"@font-face\s*\{[^}]*\}|[^{}]*\.text[\w-]*\s*\{\s*font-family:[^{}]*\}", "", css)
    return faces


def draw(path, font, settings, out_dir):
    text = _source(path)
    with tempfile.TemporaryDirectory(prefix="diagram-", dir=out_dir) as folder:
        root = _run(text, settings, font, folder)
    if any(not (image.get("href") or image.get("{http://www.w3.org/1999/xlink}href") or "").startswith("data:") for image in root.iter(SVG + "image")):
        raise Stop("text.picture", "the diagram has an icon or picture from another place", "remove the icon; nothing is downloaded while drawing")
    faces = _faces(root)
    if font:                    # the copy inside the drawing has lost the rules that join letters
        with open(font, "rb") as f:
            whole = outline.Face(f.read())
        faces = dict.fromkeys(faces, whole)

    def choose(style):
        named = [name for name in style["classes"] if name in faces]
        special = [name for name in named if name != "text"]
        return faces[(special or named or list(faces))[-1 if special else 0]]

    try:
        outline.outline(root, choose)
    except outline.MissingLetter as exc:
        raise Stop("font.missing-letter", f"the font has no {str(exc)!r}",
                   "give a font that has this letter as the font input" if not font else "give another font, or remove the letter") from exc
    _, _, width, height = (float(n) for n in root.get("viewBox").split())
    root.set("width", f"{width:g}")
    root.set("height", f"{height:g}")
    out = os.path.join(out_dir, "diagram.svg")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return {"vector": {"path": out, "format": "svg", "props": {"format": "svg", "width": round(width), "height": round(height)}}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    font = inputs["font"]["path"] if inputs.get("font") else None
    return {"outputs": draw(inputs["text"]["path"], font, params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr        # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Stop as exc:
            response = _error(request_id, exc.code, str(exc), exc.fix)
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", LINE_HELP)
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
