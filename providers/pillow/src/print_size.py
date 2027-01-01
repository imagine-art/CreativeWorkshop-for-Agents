"""How large a picture can be printed before it looks soft."""
import json
import math
import os

MM_PER_INCH = 25.4
ORIENTATION = 0x0112        # the EXIF tag; values 5 to 8 show the picture turned on its side
# Dots per inch that each word asks for. These are the usual rules of print shops, not a standard.
QUALITY = {"sharp": 300, "good": 200, "fair": 150}
PAPERS = {          # millimetres, upright
    "10x15cm": (100, 150), "13x18cm": (130, 180), "4x6in": (101.6, 152.4), "5x7in": (127, 177.8),
    "8x10in": (203.2, 254), "a6": (105, 148), "a5": (148, 210), "a4": (210, 297), "a3": (297, 420),
    "a2": (420, 594), "a1": (594, 841), "letter": (215.9, 279.4),
}


def judge(width, height, paper_mm, fit):
    """Dots per inch and the share cut off when the paper is turned the same way as the picture."""
    short, long = sorted(paper_mm)
    across, down = (long, short) if width >= height else (short, long)
    per_inch = (width * MM_PER_INCH / across, height * MM_PER_INCH / down)
    if fit == "whole":                  # the tighter side sets the scale, so nothing is lost
        return max(per_inch), 0.0, (across, down)
    dpi = min(per_inch)                 # the paper is covered, and the longer side sticks out
    shown = (across / MM_PER_INCH * dpi) * (down / MM_PER_INCH * dpi)
    return dpi, max(0.0, 1 - shown / (width * height)), (across, down)


def word_for(dpi):
    return next((word for word, needed in QUALITY.items() if dpi >= needed - 0.5), "soft")


def report(width, height, settings):
    paper, fit = settings.get("paper", "all"), settings.get("fit", "fill")
    if paper == "custom":
        size = (float(settings.get("width_mm", 0)), float(settings.get("height_mm", 0)))
        if min(size) <= 0:
            raise ValueError("with paper custom, give both width_mm and height_mm")
        papers = {"custom": size}
    else:
        papers = PAPERS if paper == "all" else {paper: PAPERS[paper]}
    wanted = QUALITY[settings.get("quality", "good")]
    prints = []
    for name, size in papers.items():
        dpi, cut, turned = judge(width, height, size, fit)
        entry = {"paper": name, "width_mm": turned[0], "height_mm": turned[1], "dpi": round(dpi),
                 "quality": word_for(dpi), "cut_off_percent": round(cut * 100, 1), "ok": dpi >= wanted - 0.5}
        if not entry["ok"]:
            times = math.ceil(10 * wanted / dpi) / 10
            entry["fix"] = (f"image.enhance.upscale by {times:.1f} times or more, or print smaller" if times <= 4
                            else "print smaller, or take the photo again with more pixels")
        prints.append(entry)
    largest = {word: {"width_mm": round(width / needed * MM_PER_INCH), "height_mm": round(height / needed * MM_PER_INCH)}
               for word, needed in QUALITY.items()}
    return {"width": width, "height": height, "megapixels": round(width * height / 1e6, 2),
            "largest_print": largest, "prints": prints, "ok": any(entry["ok"] for entry in prints)}


def print_size(path, settings, out_dir, *, reading, several_frames):
    with reading(path) as image:
        if several_frames(image):
            raise ValueError("this has several frames, pages or views: choose one picture to print")
        width, height = image.size
        if image.getexif().get(ORIENTATION) in (5, 6, 7, 8):
            width, height = height, width
    result = report(width, height, settings)
    if not result["ok"] and settings.get("on_fail", "report") == "stop":
        best = max(result["prints"], key=lambda entry: entry["dpi"])
        raise ValueError(f"too few pixels: {width} x {height} gives {best['dpi']} dpi at best, on {best['paper']}. {best['fix']}")
    out = os.path.join(out_dir, "print-size.json")
    with open(out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return {"path": out, "format": "json", "props": {"width": width, "height": height, "ok": result["ok"]}}
