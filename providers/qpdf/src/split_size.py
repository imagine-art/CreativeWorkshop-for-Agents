"""Split a PDF into sequential parts each within a target file-size budget."""
import io
import json
import os
import re
import zipfile

import pikepdf

ZIP_EPOCH = (2025, 1, 1, 0, 0, 0)


def _clean_prefix(raw):
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "part")).strip("_")
    return text[:64] or "part"


def _serialize_range(src, start, end):
    """Build a deterministic PDF containing pages [start, end) and return its bytes."""
    chunk = pikepdf.Pdf.new()
    chunk.add_pages_from(src, range(start, end))
    # A scanned document can give every page the same dictionary of images.
    chunk.remove_unreferenced_resources()
    buf = io.BytesIO()
    chunk.save(
        buf,
        deterministic_id=True,
        compress_streams=True,
        object_stream_mode=pikepdf.ObjectStreamMode.generate,
    )
    chunk.close()
    return buf.getvalue()


def _write_zip_entry(zf, name, data):
    info = zipfile.ZipInfo(filename=name, date_time=ZIP_EPOCH)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def split_by_size(src_pdf, settings, output_dir, check_splittable):
    """Split an open pikepdf.Pdf into sequential parts under max_size_kb."""
    total_pages = len(src_pdf.pages)
    if total_pages == 0:
        raise ValueError("input PDF has no pages")

    max_size_kb = int(settings.get("max_size_kb", 5120))
    if max_size_kb < 16 or max_size_kb > 500000:
        raise ValueError("max_size_kb must be between 16 and 500000")
    max_bytes = max_size_kb * 1024
    prefix = _clean_prefix(settings.get("prefix", "part"))
    include_manifest = bool(settings.get("include_manifest", True))
    strict = bool(settings.get("strict", False))

    parts = []
    # A file within budget needs no rewrite. Keep the original document and its catalog.
    if os.path.getsize(src_pdf.filename) <= max_bytes:
        with open(src_pdf.filename, "rb") as original:
            parts.append((0, total_pages, original.read(), False))
    else:
        check_splittable(src_pdf)
        pos = 0
        while pos < total_pages:
            first_bytes = _serialize_range(src_pdf, pos, pos + 1)
            if len(first_bytes) > max_bytes:
                if strict:
                    raise ValueError(
                        f"page {pos + 1} alone is {len(first_bytes)} bytes, "
                        f"exceeding max_size_kb ({max_size_kb} KB)"
                    )
                parts.append((pos, pos + 1, first_bytes, True))
                pos += 1
                continue

            # Exponential gallop to find an upper bound that exceeds max_bytes or reaches end.
            best_end = pos + 1
            best_bytes = first_bytes
            step = 1
            hi = None
            while best_end < total_pages:
                probe = min(pos + step * 2, total_pages)
                if probe == best_end:
                    break
                probe_bytes = _serialize_range(src_pdf, pos, probe)
                if len(probe_bytes) <= max_bytes:
                    best_end = probe
                    best_bytes = probe_bytes
                    step *= 2
                else:
                    hi = probe
                    break

            # Binary search between (best_end, hi) when we overshot.
            if hi is not None:
                lo = best_end
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    mid_bytes = _serialize_range(src_pdf, pos, mid)
                    if len(mid_bytes) <= max_bytes:
                        lo = mid
                        best_end = mid
                        best_bytes = mid_bytes
                    else:
                        hi = mid

            parts.append((pos, best_end, best_bytes, False))
            pos = best_end

    width = max(3, len(str(len(parts))))
    manifest_parts = []
    oversized_count = 0
    out_zip = os.path.join(output_dir, "split-size.zip")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, (start, end, data, oversized) in enumerate(parts, start=1):
            filename = f"{prefix}_{i:0{width}d}.pdf"
            _write_zip_entry(zf, filename, data)
            if oversized:
                oversized_count += 1
            manifest_parts.append({
                "part": i,
                "filename": filename,
                "start_page": start + 1,
                "end_page": end,
                "page_count": end - start,
                "bytes": len(data),
                "oversized": oversized,
            })

        if include_manifest:
            manifest = {
                "total_pages": total_pages,
                "part_count": len(parts),
                "max_size_kb": max_size_kb,
                "max_bytes": max_bytes,
                "oversized_parts": oversized_count,
                "parts": manifest_parts,
            }
            _write_zip_entry(zf, "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

    return {
        "archive": {
            "path": out_zip,
            "format": "zip",
            "props": {
                "parts": len(parts),
                "pages": total_pages,
                "max_size_kb": max_size_kb,
                "oversized_parts": oversized_count,
                "bytes": os.path.getsize(out_zip),
            },
        }
    }
