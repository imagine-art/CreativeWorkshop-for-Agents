"""Extract hyperlinks, internal page jumps, and anchor text from PDF documents."""
import json
import os
from urllib.parse import urlparse

import fitz

_KIND_MAP = {
    fitz.LINK_URI: "uri",
    fitz.LINK_GOTO: "goto",
    fitz.LINK_GOTOR: "goto-remote",
    fitz.LINK_LAUNCH: "launch",
    fitz.LINK_NAMED: "named",
}


def _text_lines(page):
    """Every line of the page as (centre x, centre y, character) items."""
    return [[((c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2, c["c"])
             for span in line["spans"] for c in span["chars"]]
            for block in page.get_text("rawdict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]
            for line in block.get("lines", [])]


def _text_inside(lines, rect):
    """The text whose characters are centred in `rect`, so a neighbouring line that only grazes it stays out."""
    parts = ("".join(c for x, y, c in line if rect.x0 <= x <= rect.x1 and rect.y0 <= y <= rect.y1)
             for line in lines)
    return " ".join(" ".join(parts).split())


def extract_links(inp_path, settings, out_dir):
    kind_filter = str(settings.get("kind", "all")).strip().lower()
    if kind_filter not in ("all", "external", "internal"):
        raise ValueError(f"unsupported link kind filter: {kind_filter!r}")
    include_anchor = bool(settings.get("include_anchor_text", True))
    deduplicate = bool(settings.get("deduplicate", False))

    links = []
    seen_targets = set()
    external_count = 0
    internal_count = 0
    domains = []
    seen_domains = set()

    with fitz.open(inp_path) as doc:
        page_count = len(doc)
        for page_index, page in enumerate(doc):
            lines = None
            for raw in page.get_links():
                lkind = _KIND_MAP.get(raw.get("kind"), "other")
                is_external = lkind in ("uri", "goto-remote", "launch")
                is_internal = lkind in ("goto", "named")

                if kind_filter == "external" and not is_external:
                    continue
                if kind_filter == "internal" and not is_internal:
                    continue

                rect = raw.get("from")
                bbox = (
                    [round(float(rect.x0), 2), round(float(rect.y0), 2),
                     round(float(rect.x1), 2), round(float(rect.y1), 2)]
                    if rect is not None else None
                )

                uri = raw.get("uri")
                target_page = (int(raw["page"]) + 1) if isinstance(raw.get("page"), int) and raw["page"] >= 0 else None
                named_dest = raw.get("nameddest") or raw.get("name")
                target_file = raw.get("file")
                if deduplicate and (uri or target_file or target_page is not None or named_dest):
                    target_key = (lkind, uri, target_file, target_page, named_dest)
                    if target_key in seen_targets:
                        continue
                    seen_targets.add(target_key)

                anchor_text = ""
                if include_anchor and rect is not None:
                    if lines is None:
                        lines = _text_lines(page)
                    # Link rectangles use the displayed page, but text stays in unrotated coordinates.
                    anchor_text = _text_inside(lines, rect * page.derotation_matrix)

                entry = {
                    "page": page_index + 1,
                    "kind": lkind,
                    "scope": "external" if is_external else ("internal" if is_internal else "other"),
                    "uri": uri,
                    "target_page": target_page,
                    "named_dest": named_dest,
                    "bbox": bbox,
                }
                if target_file:
                    entry["file"] = target_file
                if include_anchor:
                    entry["anchor_text"] = anchor_text
                links.append(entry)

                if is_external:
                    external_count += 1
                    if uri:
                        try:
                            parsed = urlparse(uri)
                        except ValueError:
                            # Keep the original link in the report even when it has no usable host.
                            continue
                        host = (parsed.netloc or "").lower()
                        if host and host not in seen_domains:
                            seen_domains.add(host)
                            domains.append(host)
                elif is_internal:
                    internal_count += 1

    report = {
        "page_count": page_count,
        "link_count": len(links),
        "external_count": external_count,
        "internal_count": internal_count,
        "unique_domains": domains,
        "links": links,
    }
    out_path = os.path.join(out_dir, "links.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)

    return {
        "links": {
            "path": out_path,
            "format": "json",
            "props": {
                "page_count": page_count,
                "link_count": len(links),
                "external_count": external_count,
                "internal_count": internal_count,
                "unique_domains": domains,
            },
        }
    }
