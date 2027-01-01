"""verovio provider: speaks provider-protocol@1 and engraves sheet music."""
import base64
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import verovio

PROVIDER, VERSION = "verovio", "6.5.0"
CAPABILITY = "design.typeset.sheet-music"
PAPER = {"a4": (210, 297), "us-letter": (215.9, 279.4)}     # millimetres
SCREEN = 0.4            # at 100 % the staff of a picture is 29 pixels high
LARGEST = 50_000_000    # bytes of music inside a compressed file
FORMATS = "give ABC text, or a MusicXML, MXL, MEI or Humdrum file"
SVG = "{http://www.w3.org/2000/svg}"


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


@contextlib.contextmanager
def _remarks():
    """The library writes its warnings to the error stream only. Collect them."""
    said = []
    sys.stderr.flush()
    kept = os.dup(2)
    with tempfile.TemporaryFile() as caught:
        os.dup2(caught.fileno(), 2)
        try:
            yield said
        finally:
            os.dup2(kept, 2)
            os.close(kept)
            caught.seek(0)
            said += [line.strip() for line in caught.read().decode("utf-8", "replace").splitlines() if line.strip()]


def _unpack(data):
    """The score inside an MXL file. The library itself would crash on a damaged one."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            inside = next((name for name in names if name.lower().endswith((".musicxml", ".xml")) and not name.startswith("META-INF/")), None)
            if "META-INF/container.xml" in names:
                listed = [file.get("full-path") for file in ET.fromstring(archive.read("META-INF/container.xml")).iter() if file.tag.endswith("rootfile")]
                inside = next((name for name in listed if name in names), inside)
            if inside is None:
                raise Stop("music.unknown-format", "there is no score in this compressed file", FORMATS)
            if archive.getinfo(inside).file_size > LARGEST:
                raise Stop("music.too-large", "the score is larger than 50 MB", "split it into movements")
            return archive.read(inside)
    except (zipfile.BadZipFile, ET.ParseError, OSError, RuntimeError, NotImplementedError, EOFError, ValueError) as exc:
        raise Stop("music.damaged", "this compressed score is damaged", "save it again in your music program") from exc


def _closed(text):
    """ABC text with a bar line at its end. Without one the library drops the notes of the last bar."""
    lines = text.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        notes = lines[i].split("%")[0].rstrip().rstrip("\\").rstrip()
        if notes and not re.match(r"[A-Za-z+]:", notes):
            lines[i] = notes if re.search(r"(\||\|\]|::)$", notes) else notes + " |"
            break
    return "\n".join(lines)


def read(path):
    """The music as text that the library can take."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith(b"MThd"):
        raise Stop("music.unknown-format", "a MIDI file has sounds but no written notes", "open it in a music program and save it as MusicXML")
    if data.startswith(b"PK"):
        data = _unpack(data)
    if data.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] == b"<" or data.startswith((b"\xff\xfe<", b"\xfe\xff\0<")):
        try:
            root = ET.fromstring(data)
        except ET.ParseError as exc:
            raise Stop("music.damaged", f"this score is damaged at line {exc.position[0]}", "save it again in your music program") from exc
        if root.tag.split("}")[-1] not in ("score-partwise", "score-timewise", "mei"):
            raise Stop("music.unknown-format", f"this is a <{root.tag.split('}')[-1]}> file and not a score", FORMATS)
        if root.tag.startswith("{"):
            ET.register_namespace("", root.tag[1:].split("}")[0])
        return ET.tostring(root, encoding="unicode")
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise Stop("music.unknown-format", "this is neither text nor a score", FORMATS) from exc
    if re.search(r"^\*\*\w", text, re.M):
        return text
    if not re.search(r"^K:", text, re.M):
        raise Stop("music.unknown-format", "this is not written music", "ABC text needs a line with the key, such as K:C, and then the notes; " + FORMATS)
    voices = set(re.findall(r"^(?:\[)?V:\s*(\S+)", text, re.M))
    if len(voices) > 1:
        raise Stop("music.several-voices", "ABC text with several voices cannot be drawn", "give one voice, or a MusicXML file with all of them")
    tunes = len(re.findall(r"^X:", text, re.M))
    if tunes > 1:
        raise Stop("music.several-tunes", f"this text has {tunes} tunes", "give one tune, with one X: line, at a time")
    return _closed(text if tunes else "X:1\n" + text)


def engrave(path, font, settings, out_dir):
    music = read(path)
    size, paper = float(settings.get("size", 100)), settings.get("paper", "none")
    page = int(settings.get("page", 1)) if paper != "none" else 1
    if paper == "none":
        across, down = int(settings.get("width", 1000)) / (SCREEN * size / 100), 60000
    else:
        across, down = (side * 10 / (size / 100) for side in PAPER[paper])
    kit = verovio.toolkit(False)
    # On Windows the library cannot open a path with a name such as José in it. So it finds its data right next to it,
    # and gets the font itself.
    with contextlib.chdir(os.path.join(os.path.dirname(verovio.__file__), "data")):
        kit.setResourcePath(".")
    options = {"pageWidth": round(across), "pageHeight": min(60000, round(down)), "adjustPageHeight": paper == "none", "scale": max(1, round(SCREEN * size)),
               "breaks": "auto" if settings.get("breaks", "auto") == "auto" else "encoded", "header": "auto" if settings.get("title", True) else "none",
               "footer": "none", "svgViewBox": True, "svgTextAsPaths": True, "xmlIdSeed": 1}
    if settings.get("transpose"):
        options["transpose"] = str(int(settings["transpose"]))
    with _remarks() as remarks:
        if font:
            with open(font, "rb") as f:
                named = kit.registerTextFontBase64(base64.b64encode(f.read()).decode())
            if named:
                options["fontText"] = named
        kit.setOptions(options)
        loaded = kit.loadData(music)
        written = kit.getMEI() if loaded else ""
        pages = kit.getPageCount() if loaded else 0
        if paper == "none" and pages > 1:
            raise Stop("music.too-large", "the score does not fit in one picture",
                       "increase width, reduce size, or choose a4 or us-letter paper and select a page")
        drawn = kit.renderToSVG(page) if 1 <= page <= pages else ""
    if font and not named:
        raise Stop("font.unusable", "this font cannot be used", "give a TTF or OTF font")
    notes = len(re.findall(r"<note\b", written))
    if not notes:
        raise Stop("music.empty", "there are no notes in this music", "check the notes after the K: line, or the file in your music program")
    if page > pages:
        raise Stop("setting.invalid", f"the music has {pages} page{'s' if pages > 1 else ''} at this size", f"set page to {pages} or less")
    said = " ".join(remarks)
    if "RTL text" in said:
        raise Stop("music.right-to-left", "words that run from right to left cannot be put under notes", "write them in Latin letters, or leave them out")
    if ".notdef" in said:
        raise Stop("font.missing-letter", "the font does not have all letters of the title and lyrics",
                   "give a font that has them as the font input" if not font else "give another font")
    root = ET.fromstring(drawn)
    _, _, width, height = (float(n) for n in root.get("viewBox").split())
    if paper == "none":
        root.set("width", f"{width:g}")
        root.set("height", f"{height:g}")
    else:
        for name, side in zip(("width", "height"), PAPER[paper]):
            root.set(name, f"{side / 25.4 * 96:.3f}")        # 96 pixels are an inch; not every program reads mm
    if settings.get("background", "solid") == "solid":
        root.insert(0, ET.Element(SVG + "rect", {"width": f"{width:g}", "height": f"{height:g}", "style": "fill:#ffffff;stroke:none"}))
    ET.register_namespace("", SVG[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    out = os.path.join(out_dir, "sheet-music.svg")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    left_out = sorted({remark.split(": ", 1)[-1] for remark in remarks if "not supported" in remark or "not fully supported" in remark})
    return {"vector": {"path": out, "format": "svg", "props": {
        "format": "svg", "width": round(float(root.get("width"))), "height": round(float(root.get("height"))), "pages": pages, "notes": notes, "left_out": left_out}}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    font = inputs["font"]["path"] if inputs.get("font") else None
    return {"outputs": engrave(inputs["music"]["path"], font, params.get("settings") or {}, params["output_dir"])}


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
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", FORMATS)
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
