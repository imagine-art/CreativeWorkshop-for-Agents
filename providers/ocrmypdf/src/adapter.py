"""Strict PDF/A-2b with OCRmyPDF's internal backend only."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version

import pikepdf
from pikepdf import pdfa


CAPABILITY = "document.pdf.to-pdfa"
FLAVOUR = "2b"


def _open(path):
    try:
        return pikepdf.open(path)
    except pikepdf.PasswordError as exc:
        raise ValueError("this PDF is password-protected; decrypt it before archiving") from exc


def _geometry(pdf):
    return [(
        tuple(float(v) for v in page.mediabox),
        tuple(float(v) for v in page.cropbox),
        tuple(float(v) for v in page.trimbox),
        tuple(float(v) for v in page.bleedbox),
        tuple(float(v) for v in page.artbox),
        int(page.obj.get("/Rotate", 0)) % 360,
        float(page.obj.get("/UserUnit", 1)),
    ) for page in pdf.pages]


def _links(pdf):
    """Retain visible URI links; refuse other annotation types instead of losing content."""
    result = []
    for n, page in enumerate(pdf.pages, 1):
        annots = page.obj.get("/Annots")
        if annots is None:
            continue
        if not isinstance(annots, pikepdf.Array):
            raise ValueError(f"page {n} has invalid annotations")
        for obj in annots:
            if not isinstance(obj, pikepdf.Dictionary) or str(obj.get("/Subtype")) != "/Link":
                raise ValueError(f"page {n} has a non-link annotation; review or flatten it before archiving")
            flags = obj.get("/F", 0)
            action = obj.get("/A")
            if (type(flags) is not int or flags & (1 | 2 | 32) or "/AA" in obj
                    or not isinstance(action, pikepdf.Dictionary)
                    or str(action.get("/S")) != "/URI" or "/Next" in action
                    or not isinstance(action.get("/URI"), pikepdf.String)
                    or not str(action["/URI"]).strip()):
                raise ValueError(f"page {n} has a hidden or unsupported link; review it before archiving")
            rect = obj.get("/Rect")
            if not isinstance(rect, pikepdf.Array) or len(rect) != 4:
                raise ValueError(f"page {n} has a link without a valid rectangle")
            result.append((n, str(action["/URI"]), tuple(float(v) for v in rect)))
    return result


def _preflight(pdf):
    """Do not silently flatten forms, invalidate signatures, discard attachments or reinterpret colours."""
    root = pdf.Root
    if "/AcroForm" in root or "/Perms" in root:
        raise ValueError("interactive or signed PDFs need a separately reviewed archival copy")
    if "/OutputIntents" in root:
        raise ValueError("this PDF already defines an output colour profile but is not confirmed as PDF/A-2b; "
                         "export a compatible archival PDF from its authoring application")
    names = root.get("/Names")
    if "/OpenAction" in root or "/AA" in root or (isinstance(names, pikepdf.Dictionary) and "/JavaScript" in names):
        raise ValueError("this PDF has active actions; remove them explicitly before archiving")
    if (isinstance(names, pikepdf.Dictionary) and "/EmbeddedFiles" in names) or "/AF" in root:
        raise ValueError("this PDF contains attached files; archive them separately before PDF/A-2b conversion")
    for obj in pdf.objects:
        if not isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
            continue
        if str(obj.get("/Type")) == "/Sig" or "/ByteRange" in obj:
            raise ValueError("this PDF has a signature; create a separately reviewed unsigned copy")
        if str(obj.get("/Type")) == "/EmbeddedFile" or "/EF" in obj or "/AF" in obj:
            raise ValueError("this PDF contains attached files; archive them separately before PDF/A-2b conversion")
        if str(obj.get("/S")) in ("/JavaScript", "/Launch") or "/AA" in obj:
            raise ValueError("this PDF has active actions; remove them explicitly before archiving")
    return _links(pdf)


def _convert(inp, out_dir):
    out = os.path.join(out_dir, "archive.pdf")
    if os.path.realpath(inp) == os.path.realpath(out) or (os.path.exists(out) and os.path.samefile(inp, out)):
        raise ValueError("choose a separate output directory; the input PDF must remain unchanged")
    with _open(inp) as original:
        if original.is_encrypted:
            raise ValueError("this PDF is encrypted; decrypt it before archiving")
        if not len(original.pages):
            raise ValueError("provide a PDF with at least one page")
        geometry = _geometry(original)
        tagged = "/StructTreeRoot" in original.Root
        # Already-confirmed archival PDFs are copied without rewriting their bytes.
        already = pdfa.validate_written(inp, FLAVOUR).passed
        links = None if already else _preflight(original)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        candidate = os.path.join(work, "candidate.pdf")
        if already:
            shutil.copyfile(inp, candidate)
        else:
            # No default auto backend: no Ghostscript, Tesseract, OCR, lossy
            # optimization or forced page rasterization. The tool must fail if
            # its internal validator cannot confirm the requested archival type.
            cmd = [sys.executable, "-I", "-m", "ocrmypdf", "--ocr-engine", "none",
                   "--pdfa-backend", "internal", "--output-type", "pdfa-2",
                   "--rasterizer", "pypdfium", "--optimize", "0", "--skip-text",
                   "--jobs", "1", inp, candidate]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  encoding="utf-8", errors="replace")
            if proc.returncode != 0 or not os.path.isfile(candidate):
                raise ValueError("PDF/A-2b could not be confirmed by the offline converter. "
                                 "Use a compatible PDF with embedded fonts, or export PDF/A from "
                                 "the authoring application. No unverified output was saved "
                                 f"(converter exit {proc.returncode}).")
        # Check the actual file again, never just the metadata's PDF/A declaration.
        report = pdfa.validate_written(candidate, FLAVOUR)
        if not report.passed:
            raise ValueError("the output did not pass PDF/A-2b validation; no unverified output was saved")
        with _open(candidate) as converted:
            if (_geometry(converted) != geometry
                    or ("/StructTreeRoot" in converted.Root) != tagged
                    or (links is not None and _links(converted) != links)):
                raise ValueError("the archival conversion changed page geometry, tags or visible links; "
                                 "no altered output was saved")
        os.replace(candidate, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"pages": len(geometry), "pdfa_profile": "PDF/A-2b",
                                   "already_compliant": already, "bytes": os.path.getsize(out)}}}


def describe(_params):
    return {"provider": "ocrmypdf", "upstream_version": version("ocrmypdf"),
            "bindings": [CAPABILITY + "@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    return {"outputs": _convert(params["inputs"]["document"]["path"], params["output_dir"])}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        method = request.get("method")
        try:
            if method == "describe":
                result = describe(request.get("params") or {})
            elif method == "invoke":
                result = invoke(request.get("params") or {})
            else:
                raise LookupError(method)
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", str(exc), "check the utility or method name")
        except Exception as exc:
            response = _error(request_id, "provider.failed", str(exc),
                              "use an unlocked, compatible PDF; no unverified archival file is returned")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
