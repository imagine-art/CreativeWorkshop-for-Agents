"""The terminal: it follows the control codes and knows what is on the screen."""
import copy
import re

import pyte
from pyte import graphics

NAMES = ["black", "red", "green", "brown", "blue", "magenta", "cyan", "white"]
NAMES += ["bright" + name for name in NAMES]
# The first 16 of the 256 colours are those of the theme.
graphics.FG_BG_256[:16] = NAMES

WHOLE = re.compile(r"\x1b(?:"
                   r"\[[0-?]*[ -/]*[@-~]"                           # a control sequence
                   r"|\][^\x07\x1b]*(?:\x07|\x1b\\)"                # a title or a link
                   r"|[PX^_][^\x1b]*(?:\x1b(?!\\)[^\x1b]*)*\x1b\\"  # other messages for the terminal
                   r"|[ -/]+[0-~]|[0-OQ-WYZ\\`-~])")
STARTED = re.compile(r"\x1b(?:\[[0-?]*[ -/]*|\][^\x07\x1b]*\x1b?|[PX^_].*|[ -/]*)\Z", re.S)


def _style(code):
    """The same colours and styles in the older way to write them, which pyte knows."""
    wanted, parts = [], code[2:-1].split(";")
    while parts:
        part = parts.pop(0)
        if part in ("38", "48") and parts and parts[0] in ("2", "5"):
            # A palette index or RGB component can itself be 58.
            count = 2 if parts[0] == "5" else 4
            wanted.append(part)
            wanted.extend(parts[:count])
            del parts[:count]
        elif part.startswith("4:"):
            wanted.append("24" if part == "4:0" else "4")   # wavy and dotted lines become plain ones
        elif part.startswith("58"):                         # the colour of an underline
            if part == "58" and parts:
                del parts[:2 if parts[0] == "5" else 4]
        elif ":" in part:
            numbers = part.split(":")
            wanted += numbers[:2] + numbers[-3:] if numbers[1] == "2" else numbers
        else:
            wanted.append(part)
    return "\x1b[" + ";".join(wanted) + "m" if wanted else ""


class Terminal:
    def __init__(self, columns, rows):
        self.screen = pyte.Screen(columns, rows)
        self.stream = pyte.Stream(self.screen)
        self.rest, self.saved = "", None

    def resize(self, columns, rows):
        self.screen.resize(rows, columns)
        self.screen.dirty.update(range(rows))

    def write(self, text):
        text, self.rest = self.rest + text, ""
        at = 0
        for found in WHOLE.finditer(text):
            self._plain(text[at:found.start()])
            self._code(found[0])
            at = found.end()
        text = text[at:]
        cut = STARTED.search(text)
        if cut and len(text) - cut.start() < 100000:        # the rest of this code comes later
            text, self.rest = text[:cut.start()], text[cut.start():]
        self._plain(text)

    def _plain(self, text):
        if text:
            self.stream.feed(text.replace("\x1b", ""))

    def _code(self, code):
        if code[1] in "]PX^_":
            return                                          # nothing that is seen on the screen
        if code[1] == "[":
            other = re.fullmatch(r"\x1b\[\?([\d;]+)([hl])", code)
            if other and {"47", "1047", "1049"} & set(other[1].split(";")):
                return self._other_screen(other[2] == "h")
            if code[2:3] in ("<", "=", ">") or re.search(r"[ -/]", code):
                return                                      # settings of keyboards and the like
            scroll = re.fullmatch(r"\x1b\[(\d*)([ST])", code)
            if scroll:
                return self._scroll(int(scroll[1] or 1) * (1 if scroll[2] == "S" else -1))
            if code[-1] == "m":
                code = _style(code)
        self.stream.feed(code)

    def _other_screen(self, start):
        """Editors and pagers use a second screen, and the first one comes back afterwards."""
        screen = self.screen
        if start and self.saved is None:
            self.saved = copy.deepcopy(dict(screen.buffer)), copy.copy(screen.cursor)
            screen.erase_in_display(2)
        elif not start and self.saved is not None:
            screen.buffer.clear()
            screen.buffer.update(self.saved[0])
            screen.cursor, self.saved = self.saved[1], None
        screen.dirty.update(range(screen.lines))

    def _scroll(self, count):
        screen, at = self.screen, (self.screen.cursor.y, self.screen.cursor.x)
        top, bottom = screen.margins or (0, screen.lines - 1)
        screen.cursor.y = top
        (screen.delete_lines if count > 0 else screen.insert_lines)(min(abs(count), bottom - top + 1))
        screen.cursor.y, screen.cursor.x = at
