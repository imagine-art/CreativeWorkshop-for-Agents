"""Estimate total area coverage from the visible PDF artwork, without changing the source."""
import io
import json
import os

import fitz
from PIL import Image, ImageMath


def _measure(page, dpi, limit):
    bounds = (page.rect * fitz.Matrix(dpi / 72, dpi / 72)).irect
    width, height = bounds.width, bounds.height
    if min(width, height) < 1 or max(width, height) > 16000 or width * height > 16000000:
        raise ValueError(f"page {page.number + 1} is too large to sample at {dpi} dpi; lower the dpi")
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csCMYK, alpha=False, annots=False)
    width, height = pix.width, pix.height
    image = Image.new("RGB", (width, height))
    peak = over = 0
    # Keep the four channel planes and the wide integer sum in short strips.
    # Each ink at 100% contributes 255. Only samples strictly above the limit count.
    cutoff = limit * 255 // 100
    samples = pix.samples_mv
    for top in range(0, height, 128):
        end = min(top + 128, height)
        strip = Image.frombytes("CMYK", (width, end - top), samples[top * pix.stride:end * pix.stride])
        total = ImageMath.lambda_eval(lambda b: b["C"] + b["M"] + b["Y"] + b["K"],
                                      **dict(zip("CMYK", strip.split())))
        peak = max(peak, total.getextrema()[1])
        mask = ImageMath.lambda_eval(lambda b: (b["total"] > cutoff) * 255, total=total).convert("L")
        over += mask.histogram()[255]
        preview = strip.convert("RGB").convert("L").convert("RGB")
        preview.paste("#e52b63", mask=mask)
        image.paste(preview, (0, top))
    return image, {"page": page.number + 1, "peak_percent": round(100 * peak / 255, 2),
                   "pixels_over_limit": over, "sampled_pixels": width * height,
                   "area_over_limit_percent": round(100 * over / (width * height), 6)}


def _preview(doc, image, stats, limit, dpi):
    width, height = (792, 612) if image.width > image.height else (612, 792)
    page = doc.new_page(width=width, height=height)
    ink, muted = (0.08, 0.14, 0.21), (0.28, 0.34, 0.41)
    page.insert_text((30, 37), f"CMYK ink coverage   /   Page {stats['page']}", fontname="hebo", fontsize=17, color=ink)
    flagged = stats["pixels_over_limit"] > 0
    status = "OVER LIMIT" if flagged else "WITHIN LIMIT"
    page.insert_text((width - 104, 36), status, fontname="hebo", fontsize=10,
                     color=(0.73, 0.06, 0.23) if flagged else (0.02, 0.42, 0.36))
    area = stats["area_over_limit_percent"]
    share = "<0.01" if 0 < area < 0.01 else f"{area:.2f}"
    summary = f"Limit {limit}%     /     Peak {stats['peak_percent']:.2f}%     /     Area above limit {share}%     /     {dpi} dpi"
    page.insert_text((30, 60), summary, fontsize=10, color=muted)
    page.draw_rect((width - 124, 52, width - 116, 60), color=None, fill=(229 / 255, 43 / 255, 99 / 255))
    page.insert_text((width - 110, 60), "Excess ink", fontsize=10, color=muted)
    page.draw_rect((24, 78, width - 24, height - 44), color=None, fill=(0.93, 0.94, 0.95))
    data = io.BytesIO()
    image.save(data, format="PNG")
    page.insert_image((34, 88, width - 34, height - 54), stream=data.getvalue())
    page.insert_text((30, height - 22), "Rendered estimate. Press profiles, overprinting and spot inks can change plate values.",
                     fontsize=9, color=muted)


def write(source, settings, out_dir):
    limit, dpi = settings.get("limit_percent", 300), settings.get("dpi", 144)
    for name, value, low, high in (("limit_percent", limit, 1, 400), ("dpi", dpi, 36, 300)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}")
    pdf = os.path.join(out_dir, "ink-coverage.pdf")
    report = os.path.join(out_dir, "ink-coverage.json")
    pages, flagged = [], []
    with fitz.open() as preview:
        for page in source:
            image, stats = _measure(page, dpi, limit)
            _preview(preview, image, stats, limit, dpi)
            del image
            pages.append(stats)
            if stats["pixels_over_limit"]:
                flagged.append(stats["page"])
        preview.save(pdf, deflate=True, garbage=3, no_new_id=True)
    with open(report, "w", encoding="utf-8", newline="\n") as stream:
        json.dump({"method": "Rendered CMYK estimate, excluding annotations. Press separations may differ.",
                   "limit_percent": limit, "dpi": dpi, "pages_over_limit": flagged, "pages": pages},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    props = {"pages": len(pages), "pages_over_limit": len(flagged)}
    return {"document": {"path": pdf, "format": "pdf", "props": {**props, "bytes": os.path.getsize(pdf)}},
            "report": {"path": report, "format": "json", "props": props}}
