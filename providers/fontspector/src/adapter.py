"""fontspector provider: speaks provider-protocol@1 for font validation."""

import json
import os
import shutil
import subprocess
import sys

PROVIDER = "fontspector"
UPSTREAM_VERSION = "1.9.3"

# Severity order used to derive the report's single worst_status field.
STATUS_ORDER = ("ERROR", "FAIL", "WARN", "INFO", "SKIP", "PASS")


def _bin():
    """Resolve the fontspector binary, matching the runtime's bin layout."""
    name = "fontspector.exe" if os.name == "nt" else "fontspector"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(sys.executable)), "bin"
    )
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _worst_status(summary):
    """Return the most severe status present in a fontspector summary."""
    for status in STATUS_ORDER:
        if summary.get(status):
            return status
    return "UNKNOWN"


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _count_checks(results):
    total = 0
    for sections in results.values():
        if isinstance(sections, dict):
            for items in sections.values():
                if isinstance(items, list):
                    total += len(items)
    return total


def _in_order(results):
    """fontspector lists sections, checks and findings in a different order on every run; sort them."""
    def finding(item):
        return (str(item.get("code")), str(item.get("message")), json.dumps(item, sort_keys=True))
    return {path: {section: sorted(({**check, "subresults": sorted(check.get("subresults") or [], key=finding)}
                                    if isinstance(check, dict) else check for check in checks),
                                   key=lambda check: str(check.get("check_id")) if isinstance(check, dict) else "")
                   if isinstance(checks, list) else checks
                   for section, checks in sorted(sections.items())} if isinstance(sections, dict) else sections
            for path, sections in sorted(results.items())}


def validate_qa(inp, s, out_dir):
    """Run fontspector and write its JSON report inside out_dir."""
    profile = s.get("profile", "universal")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "report.json")

    # Never let a report from an earlier invocation masquerade as a fresh one.
    if os.path.lexists(report_path):
        if os.path.isdir(report_path):
            raise RuntimeError(f"report output path is a directory: {report_path}")
        os.remove(report_path)

    proc = subprocess.run(
        [_bin(), "--profile", profile, inp, "--json", report_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if not os.path.isfile(report_path):
        detail = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise RuntimeError(
            f"fontspector did not produce a report (exit {proc.returncode}): {detail}"
        )

    try:
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        _remove(report_path)
        raise RuntimeError(f"fontspector produced an unreadable report: {exc}") from exc

    if (
        not isinstance(report, dict)
        or not isinstance(report.get("results"), dict)
        or not isinstance(report.get("summary"), dict)
    ):
        _remove(report_path)
        raise RuntimeError("fontspector report is missing structured 'results' or 'summary'")

    summary = report["summary"]
    results = report["results"]
    # A font fontspector cannot load still passes its family checks, with none filed under the file.
    if not any(os.path.basename(k) == os.path.basename(inp) for k in results):
        _remove(report_path)
        with open(inp, "rb") as f:
            header = f.read(12)
        if header[:4] == b"ttcf":       # font.convert.desktop refuses collections, so do not suggest it
            raise RuntimeError(
                f"this file is a collection of {int.from_bytes(header[8:12], 'big')} fonts, so it was not checked; "
                "export the one you want as a TTF or OTF file with a font editor, then check that file"
            )
        raise RuntimeError(
            "this font could not be loaded, so it was not checked; use a .ttf or .otf file, "
            "or convert it with font.convert.desktop first"
        )
    worst = _worst_status(summary)
    report["results"] = _in_order(results)
    report["worst_status"] = worst
    report["profile"] = profile
    report["font"] = inp
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "report": {
            "path": report_path,
            "format": "json",
            "props": {
                "profile": profile,
                "summary": summary,
                "worst_status": worst,
                "checks": _count_checks(results),
                "bytes": os.path.getsize(report_path),
            },
        }
    }


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "font.validate.qa":
        raise LookupError(cap)
    return {
        "outputs": validate_qa(
            params["inputs"]["font"]["path"],
            params.get("settings") or {},
            params["output_dir"],
        )
    }


def describe(_params):
    """Return provider description without needing the binary."""
    return {
        "provider": PROVIDER,
        "upstream_version": UPSTREAM_VERSION,
        "bindings": ["font.validate.qa@1"],
    }


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": -32000,
            "message": message,
            "data": {"code": code, "message": message, "fix": fix},
        },
    }


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(
                    rid,
                    "protocol.unknown-method",
                    f"unknown method {req.get('method')!r}",
                    "use describe or invoke",
                )
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": method(req.get("params") or {}),
                }
        except LookupError as exc:
            resp = _error(
                rid,
                "provider.unsupported",
                f"fontspector does not implement {exc}",
                "check the bindings in machine.yaml",
            )
        except Exception as exc:
            resp = _error(
                rid,
                "provider.failed",
                str(exc),
                "verify the input is a valid OpenType font file and CW_BIN_DIR is set",
            )
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
