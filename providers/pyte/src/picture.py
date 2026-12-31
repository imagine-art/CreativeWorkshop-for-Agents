"""Draws the screen of the terminal in a window."""
import os
import sys

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from screen import NAMES
from stop import Stop

FINE = 4
MOST = 3840


class Letters:
    """Pictures of the letters, each one as large as its place on the screen."""

    def __init__(self, size, own):
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font")
        paths = {name: os.path.join(folder, name + ".ttf") for name in ("regular", "bold", "italic", "symbols")}
        if not all(map(os.path.isfile, paths.values())):
            raise Stop("provider.missing-font", "the fonts are not downloaded yet", "run: bin/cw add pyte")
        self.main = {name: ImageFont.truetype(paths[name], size * FINE) for name in ("regular", "bold", "italic")}
        up, down = self.main["regular"].getmetrics()
        self.up, self.high = up, max(1, round((up + down) / FINE))
        self.wide = max(1, round(self.main["regular"].getlength("0") / FINE))
        self.fonts = [(self._letters(paths["regular"]), self.main)]
        for path in ([own] if own else []) + [paths["symbols"]]:
            try:
                font = ImageFont.truetype(path, size * FINE)
                self.fonts.append((self._letters(path), dict.fromkeys(("regular", "bold", "italic"), font)))
            except Exception as exc:
                raise Stop("font.unreadable", f"the font cannot be read: {exc}", "use a TTF or OTF file") from exc
        self.made, self.missing = {}, {}

    @staticmethod
    def _letters(path):
        with TTFont(path, fontNumber=0, lazy=True) as font:
            return set(font.getBestCmap() or ())

    def get(self, text, style, places):
        key = text, style, places
        if key not in self.made:
            self.made[key] = self._draw(*key)
        return self.made[key]

    @staticmethod
    def _block(which, size):
        """Blocks for progress bars and pictures. They fill their place to the edge."""
        if 0x11 <= which <= 0x13:
            return Image.new("L", size, (which - 0x10) * 64)
        mask, (wide, high) = Image.new("L", size), size
        if which == 0:
            boxes = [(0, 0, 1, 1 / 2)]
        elif which <= 8:
            boxes = [(0, 1 - which / 8, 1, 1)]
        elif which <= 0xF:
            boxes = [(0, 0, (16 - which) / 8, 1)]
        elif which in (0x10, 0x14, 0x15):
            boxes = [{0x10: (1 / 2, 0, 1, 1), 0x14: (0, 0, 1, 1 / 8), 0x15: (7 / 8, 0, 1, 1)}[which]]
        else:                                               # quarters: upper left, upper right, lower left, lower right
            parts = {0x16: "c", 0x17: "d", 0x18: "a", 0x19: "acd", 0x1A: "ad", 0x1B: "abc", 0x1C: "abd", 0x1D: "b", 0x1E: "bc", 0x1F: "bcd"}[which]
            boxes = [((n % 2) / 2, (n // 2) / 2, (n % 2 + 1) / 2, (n // 2 + 1) / 2) for n in map("abcd".index, parts)]
        for a, b, c, d in boxes:
            mask.paste(255, (round(a * wide), round(b * high), round(c * wide), round(d * high)))
        return mask

    @staticmethod
    def _dots(bits, size):
        """Braille, which programs use for spinners and small charts. Few fonts have it."""
        big = Image.new("L", (size[0] * FINE, size[1] * FINE))
        r = big.width * 0.13
        for bit, (column, row) in enumerate(((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3))):
            if bits >> bit & 1:
                x, y = big.width * (0.27 + 0.46 * column), big.height * (0.17 + 0.22 * row)
                ImageDraw.Draw(big).ellipse((x - r, y - r, x + r, y + r), fill=255)
        return big.resize(size, Image.Resampling.BOX)

    def _draw(self, text, style, places):
        size = self.wide * places, self.high
        if "\u2580" <= text[0] <= "\u259f":
            return self._block(ord(text[0]) - 0x2580, size)
        if "\u2800" <= text[0] <= "\u28ff":
            return self._dots(ord(text[0]) - 0x2800, size)
        needed = {ord(c) for c in text if c not in "\ufe0e\ufe0f\u200d"}
        fonts = next((fonts for has, fonts in self.fonts if needed <= has), None)
        if not fonts:
            self.missing.setdefault(text)
            mask = Image.new("L", size)
            ImageDraw.Draw(mask).rectangle((1, self.high // 5, size[0] - 2, self.high * 4 // 5), outline=255)
            return mask
        font = fonts[style]
        joined = "\u2500" <= text[0] <= "\u259f"               # lines and blocks touch their neighbours
        wide = font.getlength(text) if joined else size[0] * FINE
        big = Image.new("L", (max(1, round(wide)), round(sum(self.main["regular"].getmetrics())) if joined else size[1] * FINE))
        length = font.getlength(text)
        if length > big.width * 1.02:                       # a letter from another font may be too wide
            font = font.font_variant(size=max(1, int(font.size * big.width / length)))
            length = font.getlength(text)
        ImageDraw.Draw(big).text(((big.width - length) / 2, self.up), text, font=font, fill=255, anchor="ls")
        return big.resize(size, Image.Resampling.BOX if not joined else Image.Resampling.LANCZOS)


class Picture:
    def __init__(self, columns, rows, look, settings, font):
        self.look = look
        size = int(settings.get("size", 24))
        self.letters = letters = Letters(size, font)
        margin, inside = int(settings.get("margin", 48)), round(size * 0.8)
        window = bool(settings.get("window", True))
        bar = round(size * 1.9) if window else 0
        wide, high = columns * letters.wide + 2 * inside, rows * letters.high + 2 * inside + bar
        self.size = tuple((n + 2 * margin + 1) // 2 * 2 for n in (wide, high))
        if max(self.size) > MOST:
            raise Stop("video.too-large", f"the video would be {self.size[0]} x {self.size[1]} pixels, and at most {MOST} are possible", "set a smaller size, or fewer columns and rows")
        self.left, self.top = margin + inside, margin + bar + inside
        self.columns, self.rows = columns, rows
        self.image = self._behind()
        self._window((margin, margin, margin + wide, margin + high), bar, size, str(settings.get("title", "")))

    def _behind(self):
        first, last = self.look.behind[0], self.look.behind[-1]
        if first == last:
            return Image.new("RGB", self.size, first)
        slope = Image.linear_gradient("L").resize((256, 256))
        slope = Image.blend(slope, slope.transpose(Image.Transpose.ROTATE_90), 0.5).resize(self.size, Image.Resampling.BICUBIC)
        return Image.composite(Image.new("RGB", self.size, last), Image.new("RGB", self.size, first), slope)

    def _window(self, box, bar, size, title):
        round_by = round(size * 0.5) if box[0] else 0
        shape = Image.new("L", tuple(n * 2 for n in self.size))
        ImageDraw.Draw(shape).rounded_rectangle([n * 2 for n in box], round_by * 2, fill=255)
        shape = shape.resize(self.size, Image.Resampling.BOX)
        if box[0]:
            shadow = Image.new("L", self.size)
            shadow.paste(shape, (0, round(size * 0.35)))
            shadow = shadow.filter(ImageFilter.GaussianBlur(size * 0.7)).point(lambda v: v * 0.45)
            self.image.paste((0, 0, 0), None, shadow)
        inner = Image.new("RGB", self.size, self.look.ground)
        pen = ImageDraw.Draw(inner)
        if bar:
            pen.rectangle((box[0], box[1], box[2], box[1] + bar - 1), fill=self.look.bar)
            middle, r = box[1] + bar / 2, size * 0.27
            dots = Image.new("RGB", (round(size * 4) * 4, bar * 4), self.look.bar)
            for n, paint in enumerate(("#ff5f57", "#febc2e", "#28c840")):
                x = (size * (0.95 + n * 0.95)) * 4
                ImageDraw.Draw(dots).ellipse((x - r * 4, bar * 2 - r * 4, x + r * 4, bar * 2 + r * 4), fill=paint)
            inner.paste(dots.resize((dots.width // 4, bar), Image.Resampling.BOX), (box[0], box[1]))
            if title:
                self._title(inner, title, box, middle, size)
        self.image.paste(inner, None, shape)

    def _title(self, image, title, box, middle, size):
        wide, room = self.letters.wide, int((box[2] - box[0] - size * 8) // self.letters.wide)
        title = " ".join(title.split())
        if len(title) > room:
            title = title[:max(1, room - 1)] + "\u2026"
        x, y = (box[0] + box[2] - len(title) * wide) // 2, round(middle - self.letters.high / 2)
        for n, letter in enumerate(title):
            if letter != " ":
                image.paste(self.look.quiet, (x + n * wide, y), self.letters.get(letter, "regular", 1))

    def _colour(self, name, other):
        if name == "default":
            return other
        name = name.replace("bfight", "bright")             # a misprint in pyte 0.8.2
        return self.look.sixteen[NAMES.index(name)] if name in NAMES else tuple(int(name[n:n + 2], 16) for n in (0, 2, 4))

    def row(self, screen, y, cursor):
        """Draw one line of the terminal again. The cursor is a column, or None."""
        wide, high, line = self.letters.wide, self.letters.high, screen.buffer[y]
        top = self.top + y * high
        self.image.paste(self.look.ground, (self.left, top, self.left + self.columns * wide, top + high))
        if y >= screen.lines:
            return
        cells = [line[x] for x in range(screen.columns)]
        for paint in (True, False):                         # first the grounds, so that they cover no letter
            for x, cell in enumerate(cells):
                if not cell.data:
                    continue
                places = 2 if x + 1 < len(cells) and not cells[x + 1].data else 1
                text, ground = self._colour(cell.fg, self.look.text), self._colour(cell.bg, self.look.ground)
                if cell.reverse != (cursor is not None and x <= cursor < x + places):
                    text, ground = ground, text
                left = self.left + x * wide
                if paint:
                    if ground != self.look.ground:
                        self.image.paste(ground, (left, top, left + wide * places, top + high))
                    continue
                if not cell.data.isspace():
                    self.image.paste(text, (left, top), self.letters.get(cell.data, "bold" if cell.bold else "italic" if cell.italics else "regular", places))
                thick = max(1, high // 18)
                for wanted, at in ((cell.underscore, 0.88), (cell.strikethrough, 0.55)):
                    if wanted:
                        self.image.paste(text, (left, top + int(high * at), left + wide * places, top + int(high * at) + thick))
