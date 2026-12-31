"""The bookmarks of a PDF as a list."""
import csv
import json
import os

import pikepdf

MOST = 20000        # entries; a damaged file must not make the list endless
COLUMNS = ("level", "title", "page", "label", "url")


def _named(pdf):
    """Every named destination: the older dictionary and the newer name tree."""
    found = {}
    for name, value in (pdf.Root.get("/Dests") or {}).items():
        found[str(name).lstrip("/")] = value
    tree = (pdf.Root.get("/Names") or {}).get("/Dests")
    if tree is not None:
        for name, value in pikepdf.NameTree(tree).items():
            found[str(name)] = value
    return found


def _target(item, pages, named):
    """(page number or None, web address or None) a bookmark leads to."""
    destination = item.get("/Dest")
    action = item.get("/A")
    if destination is None and action is not None:
        kind = str(action.get("/S"))
        if kind == "/URI":
            return None, str(action.get("/URI"))
        if kind == "/GoTo":             # other actions lead into other files or run something
            destination = action.get("/D")
    if isinstance(destination, (pikepdf.Name, pikepdf.String)):
        destination = named.get(str(destination).lstrip("/"))
    if isinstance(destination, pikepdf.Dictionary):
        destination = destination.get("/D")
    if isinstance(destination, pikepdf.Array) and len(destination) and isinstance(destination[0], pikepdf.Dictionary):
        return pages.get(destination[0].objgen), None
    return None, None


def read(pdf, max_level=0):
    pages = {page.obj.objgen: number for number, page in enumerate(pdf.pages, 1)}
    numbered = "/PageLabels" in pdf.Root
    named = _named(pdf)
    entries, seen = [], set()
    first = (pdf.Root.get("/Outlines") or {}).get("/First")
    waiting = [(first, 1)] if first is not None else []
    while waiting and len(entries) < MOST:      # a list instead of recursion: outlines can be very deep
        item, level = waiting.pop()
        if not isinstance(item, pikepdf.Dictionary) or (item.is_indirect and item.objgen in seen):
            continue
        seen.add(item.objgen)
        following, below = item.get("/Next"), item.get("/First")
        if following is not None:
            waiting.append((following, level))
        if below is not None and (not max_level or level < max_level):
            waiting.append((below, level + 1))
        page, url = _target(item, pages, named)
        entry = {"title": " ".join(str(item.get("/Title", "")).split()), "level": level, "page": page}
        if page and numbered:
            entry["label"] = pdf.pages[page - 1].label
        if url:
            entry["url"] = url
        entries.append(entry)
    return entries


def _cell(value):
    """Spreadsheets run text that starts like a formula."""
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(("=", "+", "-", "@", "\t")) else text


def write(entries, fmt, out_dir):
    out = os.path.join(out_dir, f"bookmarks.{fmt}")
    broken = sum(1 for entry in entries if entry["page"] is None and "url" not in entry)
    with open(out, "w", encoding="utf-8", newline="") as stream:
        if fmt == "csv":
            table = csv.writer(stream)
            table.writerow(COLUMNS)
            table.writerows([_cell(entry.get(column)) for column in COLUMNS] for entry in entries)
        else:
            json.dump({"count": len(entries), "broken": broken, "bookmarks": entries}, stream, indent=2, ensure_ascii=False)
    return {"path": out, "format": fmt, "props": {"count": len(entries), "broken": broken}}
