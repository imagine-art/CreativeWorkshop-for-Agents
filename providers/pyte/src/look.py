"""Colours of the terminal: background, text, bar of the window, words in the bar, behind the window, and the 16 colours."""
import re

from stop import Stop

THEMES = {
    "dark": ("#1e1f29", "#e6e6ef", "#2b2d3b", "#a9abbd", "#6d5ce7,#d6609f",
             "#3a3d4f #ff6b6b #5fd38d #f2c45a #6ea8ff #c792ea #56d1e0 #d5d7e3 #7c809a #ff8c8c #86e6ab #ffd985 #95c0ff #dcb2f5 #86e4ef #ffffff"),
    "light": ("#ffffff", "#24292f", "#eceef1", "#57606a", "#9ec9f5,#d9c3f7",
              "#24292f #c4222d #18753a #8a5a00 #0a5fc4 #7f3fc0 #12707c #6b737c #57606a #a40e26 #116329 #6f4400 #0550ae #6639ba #0d5a64 #8c959f"),
    "night": ("#000000", "#f0f0f0", "#1b1b1b", "#a0a0a0", "#1a1a1a",
              "#333333 #ff5c57 #4be07b #f3e26b #57a8ff #ff6ac1 #5ee7f0 #d0d0d0 #808080 #ff8480 #7ff0a3 #fff09a #8dc4ff #ff9ad6 #9bf2f7 #ffffff"),
    "warm": ("#282420", "#ebdbb2", "#38322b", "#b3a48a", "#d97742,#8c3f3b",
             "#4a433b #f4705c #b8bb46 #f0b93a #84a9a0 #d98aa0 #8ec07c #d5c4a1 #978874 #ff8d7c #d0d365 #ffd263 #a3c6be #eba9bb #abd89b #fbf1c7"),
}


def colour(text, name):
    found = re.fullmatch(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})", str(text).strip())
    if not found:
        raise Stop("look.colour", f"{name}: {text!r} is not a colour", "use a hex colour such as #1e90ff")
    code = found[1] if len(found[1]) == 6 else "".join(c * 2 for c in found[1])
    return tuple(int(code[n:n + 2], 16) for n in (0, 2, 4))


class Look:
    def __init__(self, theme, backdrop, recorded):
        ground, text, bar, quiet, behind, sixteen = THEMES["dark" if theme == "auto" else theme]
        sixteen = sixteen.split()
        self.ground, self.text, self.bar, self.quiet = (colour(c, "theme") for c in (ground, text, bar, quiet))
        if theme == "auto" and isinstance(recorded, dict) and recorded.get("fg") and recorded.get("bg"):
            self.ground, self.text = colour(recorded["bg"], "theme of the recording"), colour(recorded["fg"], "theme of the recording")
            given = str(recorded.get("palette") or "").split(":")
            if len(given) in (8, 16):
                sixteen = (given * 2)[:16]
            self.bar = tuple(round(a * 0.9 + b * 0.1) for a, b in zip(self.ground, self.text))
            self.quiet = tuple(round(a * 0.4 + b * 0.6) for a, b in zip(self.ground, self.text))
        self.sixteen = [colour(c, "theme") for c in sixteen]
        backdrop = str(backdrop).strip()
        self.behind = [colour(c, "backdrop") for c in (behind if backdrop in ("", "auto") else backdrop).split(",")]
        if len(self.behind) > 2:
            raise Stop("look.backdrop", "the backdrop has more than two colours", "use one colour, or two for a gradient, such as #6d5ce7,#d6609f")
