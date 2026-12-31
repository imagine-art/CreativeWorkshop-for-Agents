"""document.pdf.remove-active-content: take out the scripts and actions a PDF can run."""
import os

import pikepdf

# Actions that run code, start a program or send data away. Links to pages and web addresses stay.
UNSAFE = {"/JavaScript": "scripts", "/Launch": "program_starts",
          "/SubmitForm": "form_uploads", "/ImportData": "data_imports"}
ACTION_KEYS = ("/A", "/PA", "/OpenAction")


def _walk(pdf):
    """Every dictionary and array that the document still uses, each one once."""
    pending, seen = [pdf.trailer], set()
    while pending:
        obj = pending.pop()
        if not isinstance(obj, (pikepdf.Array, pikepdf.Dictionary, pikepdf.Stream)):
            continue
        if obj.is_indirect:
            if obj.objgen in seen:
                continue
            seen.add(obj.objgen)
        yield obj
        pending.extend(obj if isinstance(obj, pikepdf.Array) else [value for _, value in obj.items()])


def _kind(action):
    name = str(action.get("/S", ""))
    if name == "/Rendition" and "/JS" in action:
        return "scripts"
    return UNSAFE.get(name)


def _clean(action, found, path=frozenset()):
    """The safe actions of a chain, as a list. An action can name more actions to run after it in /Next."""
    if not isinstance(action, pikepdf.Dictionary):
        return [action]
    if action.is_indirect:
        if action.objgen in path:
            return []
        path = path | {action.objgen}
    following = action.get("/Next")
    safe = []
    if following is not None:
        for item in (following if isinstance(following, pikepdf.Array) else [following]):
            safe.extend(_clean(item, found, path))
    kind = _kind(action)
    if kind:
        found.append(kind)
        return safe
    if following is not None:
        if safe:
            action["/Next"] = safe[0] if len(safe) == 1 else pikepdf.Array(safe)
        else:
            del action["/Next"]
    return [action]


def _strip(pdf):
    found = []
    names = pdf.Root.get("/Names")
    if isinstance(names, pikepdf.Dictionary) and "/JavaScript" in names:
        found.append("scripts")
        del names["/JavaScript"]
    for obj in list(_walk(pdf)):
        if isinstance(obj, pikepdf.Array):
            continue
        if "/AA" in obj:            # runs on its own: opening, closing, printing, moving the mouse
            found.append("automatic_actions")
            del obj["/AA"]
        for key in ACTION_KEYS:
            action = obj.get(key)
            # An /OpenAction can also be only the page to show first, which is a list.
            if not isinstance(action, pikepdf.Dictionary) or not ("/S" in action or "/Next" in action):
                continue
            safe = _clean(action, found)
            if not safe:
                del obj[key]
            elif _kind(action):
                obj[key] = safe[0]
                if len(safe) > 1:
                    safe[0]["/Next"] = pikepdf.Array([*_as_list(safe[0].get("/Next")), *safe[1:]])
    return found


def _as_list(value):
    if value is None:
        return []
    return list(value) if isinstance(value, pikepdf.Array) else [value]


def _is_signed(pdf):
    return "/Perms" in pdf.Root or any(
        isinstance(obj, pikepdf.Dictionary) and (
            str(obj.get("/Type", "")) in ("/Sig", "/DocTimeStamp") or ("/ByteRange" in obj and "/Contents" in obj))
        for obj in _walk(pdf))


def write(pdf, inp, out_dir):
    out = os.path.join(out_dir, "cleaned.pdf")
    if os.path.exists(out) and os.path.samefile(inp, out):
        raise ValueError("choose a different output folder so the original PDF stays unchanged")
    if pdf.is_encrypted:
        raise ValueError("decrypt the PDF first with document.pdf.decrypt; rewriting would drop its encryption")
    if _is_signed(pdf):
        raise ValueError("this PDF is signed or has signature permissions; rewriting could invalidate them")
    found = _strip(pdf)
    props = {"pages": len(pdf.pages), "removed": len(found),
             **{kind: found.count(kind) for kind in (*UNSAFE.values(), "automatic_actions")}}
    form = pdf.Root.get("/AcroForm")
    if isinstance(form, pikepdf.Dictionary) and "/XFA" in form:
        props["warnings"] = ["This PDF has an XFA form, which can hold its own scripts. Those were not removed."]
    # A complete rewrite drops the removed scripts instead of leaving them in an earlier version.
    pdf.save(out, deterministic_id=True)
    return {"document": {"path": out, "format": "pdf", "props": {**props, "bytes": os.path.getsize(out)}}}
