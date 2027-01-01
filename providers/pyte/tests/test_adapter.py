"""Provider tests for terminal videos, run inside the tool's own environment.

    .cw/envs/pyte/bin/python -I providers/pyte/tests/test_adapter.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg
from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import film  # noqa: E402
import session  # noqa: E402
from look import Look  # noqa: E402
from picture import Letters, Picture  # noqa: E402
from screen import Terminal  # noqa: E402
from stop import Stop  # noqa: E402

PLAIN = {"margin": 0, "window": False, "size": 16}


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text, name="session.txt", encoding="utf-8"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(text)
        return path

    def cast(self, *events, version=2, **head):
        head = {"version": version, **({"term": {"cols": 40, "rows": 5}} if version == 3 else {"width": 40, "height": 5}), **head}
        return self.file("\n".join(map(json.dumps, [head, *events])), "session.cast")

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)


def shown(terminal):
    return [line.rstrip() for line in terminal.screen.display]


def after(found, second=1e9):
    terminal = Terminal(found.columns, found.rows)
    for at, kind, what in found.events:
        if at <= second and kind == "o":
            terminal.write(what)
    return shown(terminal)


class Scripts(Files):
    def read(self, text, **settings):
        return session.read(self.file(text), settings)

    def test_types_commands_and_prints_lines(self):
        found = self.read("$ echo hi\nhi\n\n$ ls -l\na\tb\n")
        self.assertEqual(after(found)[:6], ["$ echo hi", "hi", "", "$ ls -l", "a       b", "$"])
        typed = [(at, what) for at, _, what in found.events if len(what) == 1]
        self.assertEqual("".join(what for _, what in typed), "echo hils -l")
        self.assertTrue(all(one[0] < two[0] for one, two in zip(typed, typed[1:])))

    def test_typing_speed(self):
        text = "$ " + "a" * 200 + "\n"
        slow, fast = (self.read(text, typing=typing).events[-1][0] for typing in (10, 40))
        self.assertAlmostEqual(slow, 20, delta=3)
        self.assertAlmostEqual(fast, 5, delta=2)
        self.assertAlmostEqual(self.read(text, typing=10, speed=2).events[-1][0], slow / 2, places=6)

    def test_pause_and_clear(self):
        plain, waits = self.read("$ a\nb\n$ c"), self.read("$ a\nb\n@pause 5\n$ c")
        self.assertGreater(waits.events[-1][0] - plain.events[-1][0], 4.8)
        self.assertEqual(after(self.read("$ a\nb\n@clear\n$ c\nd"))[:3], ["$ c", "d", "$"])

    def test_no_prompt_while_a_program_is_busy(self):
        found = self.read("$ build\nstep 1\n@pause 2\nstep 2\n@pause 1\n$ next")
        at = next(at for at, _, what in found.events if "step 1" in what)
        self.assertEqual(after(found, at + 1)[:3], ["$ build", "step 1", ""])
        at = next(at for at, _, what in found.events if "step 2" in what)
        self.assertEqual(after(found, at + 0.5)[:4], ["$ build", "step 1", "step 2", "$"])

    def test_lines_that_look_like_commands(self):
        self.assertEqual(after(self.read("$ cat x\n\\$ 5 left\n\\@pause 3\n@scope/pack 1.0\n\\n stays"))[:5], ["$ cat x", "$ 5 left", "@pause 3", "@scope/pack 1.0", "\\n stays"])

    def test_colours_prompt_and_files_from_windows(self):
        terminal = Terminal(60, 10)
        for _, _, what in self.read("$ go\r\n\\e[31mred\\e[0m \\033[1mbold\r\nplain\r\n", prompt="PS>").events:
            terminal.write(what)
        self.assertEqual(shown(terminal)[:4], ["PS> go", "red bold", "plain", "PS>"])
        cells = terminal.screen.buffer
        self.assertEqual((cells[1][0].fg, cells[1][4].bold, cells[2][0].bold), ("red", True, False))
        path = self.file("$ é\n", encoding="utf-16")
        self.assertEqual(after(session.read(path, {}))[0], "$ é")

    def test_the_screen_fits_the_text(self):
        self.assertEqual((lambda s: (s.columns, s.rows))(self.read("$ a\nb")), (60, 10))
        self.assertEqual((lambda s: (s.columns, s.rows))(self.read("$ a\n" + "x" * 80 + "\n" * 1 + "b\n" * 50)), (82, 24))
        long = self.read("$ a\n" + "x" * 250)
        self.assertEqual((long.columns, after(long)[1:4]), (100, ["x" * 100, "x" * 100, "x" * 50]))

    def test_mistakes(self):
        self.stops("session.no-command", self.read, "just some words\n")
        self.stops("session.no-command", self.read, "")
        self.assertIn("line 2", self.stops("session.pause", self.read, "$ a\n@pause long\n"))
        self.stops("session.pause", self.read, "$ a\n@pause 100\n")
        self.stops("session.too-long", self.read, "$ a\n" + "@pause 60\n" * 16)
        with open(os.path.join(self.folder, "x"), "wb") as f:
            f.write(b"$ \xff\xfe\xfa")
        self.stops("session.encoding", session.read, os.path.join(self.folder, "x"), {})


class Recordings(Files):
    def test_the_three_versions(self):
        for version, times in ((2, (0.5, 1.5)), (3, (0.5, 1.0))):
            found = session.read(self.cast([times[0], "o", "one\r\n"], [times[1], "o", "two"], version=version), {})
            self.assertEqual(([round(at, 6) for at, _, _ in found.events], after(found)[:2]), ([0.5, 1.5], ["one", "two"]))
        found = session.read(self.file(json.dumps({"version": 1, "width": 40, "height": 5, "stdout": [[0.5, "one\r\n"], [1.0, "two"]]}, indent=1)), {})
        self.assertEqual(([at for at, _, _ in found.events], after(found)[:2]), ([0.5, 1.5], ["one", "two"]))

    def test_long_waits_and_speed(self):
        path = self.cast([1, "o", "a"], [31, "o", "b"], [32, "o", "c"])
        found = session.read(path, {})
        self.assertEqual(([at for at, _, _ in found.events], found.skipped), ([1, 3, 4], 28))
        self.assertEqual([at for at, _, _ in session.read(path, {"speed": 2, "idle": 0.5}).events], [0.25, 0.5, 0.75])

    def test_typed_secrets_and_marks_are_not_shown(self):
        found = session.read(self.cast([1, "o", "Password: "], [2, "i", "secret"], [3, "m", "chapter"], [4, "o", "\r\nok"]), {})
        self.assertEqual(after(found)[:2], ["Password:", "ok"])
        self.assertNotIn("secret", str(found.events))

    def test_broken_recordings_name_the_line(self):
        good = self.cast([1, "o", "a"])
        with open(good, "a", encoding="utf-8") as f:
            f.write('\n[2, "o", "cut o')
        self.assertIn("line 3", self.stops("session.recording", session.read, good, {}))
        for event in ([1, "o"], ["x", "o", "a"], {"a": 1}, [-1, "o", "a"], [1, "r", "wide"]):
            self.assertIn("line 2", self.stops("session.recording", session.read, self.cast(event), {}))
        self.stops("session.version", session.read, self.cast([1, "o", "a"], version=9), {})
        self.stops("session.size", session.read, self.cast([1, "o", "a"], width=0), {})
        self.stops("session.empty", session.read, self.cast([1, "i", "a"]), {})

    def test_comments_of_version_3(self):
        path = self.cast([1, "o", "a"], version=3)
        with open(path, "a", encoding="utf-8") as f:
            f.write('\n# a comment\n[1, "o", "b"]\n')
        self.assertEqual(after(session.read(path, {}))[0], "ab")


class Screens(unittest.TestCase):
    def terminal(self, *parts, size=(20, 5)):
        terminal = Terminal(*size)
        for part in parts:
            terminal.write(part)
        return terminal

    def test_codes_may_be_cut_anywhere(self):
        text = "a\x1b[31mred\x1b[0m\x1b]0;title\x07b\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\\x1b[?2004h\x1b[>4;1mc\x1bP+q54\x1b\\d\x1b(Be"
        whole = self.terminal(text)
        self.assertEqual(shown(whole)[0], "aredblinkcde")
        self.assertFalse(whole.screen.buffer[0][10].underscore)
        for cut in range(1, len(text)):
            parts = self.terminal(text[:cut], text[cut:])
            self.assertEqual((shown(parts), parts.screen.buffer[0][1].fg), (shown(whole), "red"), cut)

    def test_an_editor_leaves_no_trace(self):
        terminal = self.terminal("one\r\ntwo", "\x1b[?1049h\x1b[Heditor")
        self.assertEqual(shown(terminal)[:2], ["editor", ""])
        terminal.write("\x1b[?1049l!")
        self.assertEqual(shown(terminal)[:2], ["one", "two!"])

    def test_colour_values_are_not_style_commands(self):
        for code, fg, bg in (("38;2;58;150;221", "3a96dd", "default"),
                             ("48;2;12;58;15", "default", "0c3a0f"),
                             ("38;2;12;15;58", "0c0f3a", "default"),
                             ("38;5;58;48;5;58", "5f5f00", "5f5f00"),
                             ("58;5;58;31", "red", "default"),
                             ("38:2::58:150:221", "3a96dd", "default")):
            with self.subTest(code=code):
                terminal = Terminal(80, 24)
                terminal.write("\x1b[" + code + "mX")
                cell = terminal.screen.buffer[0][0]
                self.assertEqual((cell.fg, cell.bg), (fg, bg))

    def test_colours(self):
        cells = self.terminal("\x1b[91ma\x1b[38;5;1mb\x1b[38;5;208mc\x1b[38;2;1;2;3md\x1b[38:2::1:2:3me\x1b[0;4:3;58;5;9mf\x1b[4:0mg\x1b[0;105mh").screen.buffer[0]
        self.assertEqual([cells[n].fg for n in range(5)], ["brightred", "red", "ff8700", "010203", "010203"])
        self.assertEqual([(cells[n].underscore, cells[n].fg) for n in (5, 6)], [(True, "default"), (False, "default")])
        self.assertEqual(Picture._colour(Picture_like(), cells[7].bg, None), Picture_like().look.sixteen[13])

    def test_progress_on_one_line_and_scrolling(self):
        self.assertEqual(shown(self.terminal("10%\r50%\r100%\x1b[K\r\ndone"))[:2], ["100%", "done"])
        self.assertEqual(shown(self.terminal("\r\n".join("abcdefg"))), list("cdefg"))
        self.assertEqual(shown(self.terminal("a\r\nb\r\nc\x1b[1S")), ["b", "c", "", "", ""])
        self.assertEqual(shown(self.terminal("a\r\nb\r\nc\x1b[1T")), ["", "a", "b", "c", ""])


class Picture_like:
    look = Look("dark", "auto", None)


class Pictures(Files):
    def draw(self, text, size=(20, 3), theme="dark", font=None, **settings):
        terminal, look = Terminal(*size), Look(theme, "auto", None)
        terminal.write(text)
        self.picture = Picture(*size, look, {**PLAIN, **settings}, font)
        for y in range(size[1]):
            self.picture.row(terminal.screen, y, None)
        return self.picture.image

    def cell(self, image, x, y=0, places=1):
        p = self.picture
        left, top = p.left + x * p.letters.wide, p.top + y * p.letters.high
        return image.crop((left, top, left + places * p.letters.wide, top + p.letters.high))

    def test_letters_stand_in_their_colour(self):
        image = self.draw("\x1b[31m█\x1b[0m \x1b[7mY\x1b[0m")
        look = self.picture.look
        self.assertIn(look.sixteen[1], [c for _, c in self.cell(image, 0).getcolors()])
        self.assertEqual(self.cell(image, 1).getcolors(), [(self.picture.letters.wide * self.picture.letters.high, look.ground)])
        self.assertEqual(self.cell(image, 2).getpixel((0, 0)), look.text)

    def test_blocks_and_lines_join(self):
        image = self.draw("██\r\n██\r\n──")
        for x in (0, 1):
            self.assertEqual(self.cell(image, x, 0).getcolors(), self.cell(image, x, 1).getcolors())
            self.assertEqual(len(self.cell(image, x, 0).getcolors()), 1)
        for text in ("▀▄", "▌▐", "▚▞", "▁▇", "▎▊"):
            image = self.draw(text)
            one, two = (self.cell(image, x).convert("L").point(lambda v: 255 * (v > 128)) for x in (0, 1))
            self.assertAlmostEqual(sum(one.tobytes()) + sum(two.tobytes()), 255 * one.width * one.height, delta=255 * 2 * one.width * one.height * 0.07)
        image = self.draw("██\r\n██\r\n──")
        row = image.crop((self.picture.left, self.picture.top + 2 * self.picture.letters.high, self.picture.left + 2 * self.picture.letters.wide, self.picture.top + 3 * self.picture.letters.high))
        lines = {row.crop((x, 0, x + 1, row.height)).tobytes() for x in range(row.width)}
        self.assertEqual(len(lines), 1)

    def test_spinners_and_letters_without_a_font(self):
        image = self.draw("⠹⠸ 漢✔")
        self.assertNotEqual(self.cell(image, 0).tobytes(), self.cell(image, 1).tobytes())
        self.assertEqual(list(self.picture.letters.missing), ["漢"])
        self.assertEqual(self.cell(image, 3, places=2).size[0], 2 * self.picture.letters.wide)

    def test_nothing_leaves_its_place(self):
        letters = Letters(16, None)
        for text in ("W", "g", "é", "│", "☺", "…"):
            self.assertEqual(letters.get(text, "bold", 1).size, (letters.wide, letters.high))

    def test_wrong_looks(self):
        self.stops("look.colour", Look, "dark", "blue", None)
        self.stops("look.backdrop", Look, "dark", "#fff,#000,#111", None)
        self.stops("video.too-large", self.draw, "a", size=(300, 100), margin=600)
        self.stops("font.unreadable", self.draw, "a", font=self.file("no font", "a.ttf"))

    def test_the_theme_of_a_recording(self):
        look = Look("auto", "auto", {"fg": "#111111", "bg": "#eeeeee", "palette": ":".join(["#ff0000"] * 8)})
        self.assertEqual((look.text, look.ground, look.sixteen[15]), ((17,) * 3, (238,) * 3, (255, 0, 0)))
        self.assertEqual(Look("light", "auto", {"fg": "#111111", "bg": "#eeeeee"}).ground, (255, 255, 255))


class Films(Files):
    def frames(self, path, **settings):
        made = film.Film(path, None, {**PLAIN, "fps": 10, "theme": "dark", **settings})
        return made, [image.copy() for image, _ in made.frames()]

    def test_drawing_only_what_changed_gives_the_same_picture(self):
        path = self.cast([0.1, "o", "one\r\n\x1b[32mtwo"], [0.3, "o", "\x1b[H\x1b[2Kthree"], [0.5, "o", "\x1b[?1049h\x1b[Hvi"], [0.7, "o", "\x1b[?1049l\r\n" * 3 + "end"])
        made, pictures = self.frames(path, hold=0.2)
        again = Picture(40, 5, Look("dark", "auto", None), PLAIN, None)
        cursor = made.terminal.screen.cursor
        for y in range(5):
            again.row(made.terminal.screen, y, cursor.x if y == cursor.y else None)
        self.assertIsNone(ImageChops.difference(pictures[-1], again.image).getbbox())

    def test_the_cursor_blinks_and_can_be_hidden(self):
        _, pictures = self.frames(self.cast([0, "o", "a"]), hold=2)
        self.assertEqual(len({picture.tobytes() for picture in pictures}), 2)
        _, pictures = self.frames(self.cast([0, "o", "a\x1b[?25l"]), hold=2)
        self.assertEqual(len({picture.tobytes() for picture in pictures}), 1)

    def test_a_new_window_size(self):
        made, pictures = self.frames(self.cast([0, "o", "a"], [0.5, "r", "60x8"], [0.6, "o", "\x1b[8;55Hb"]))
        letters = made.picture.letters
        self.assertGreaterEqual(pictures[0].width, 60 * letters.wide)
        self.assertEqual(shown(made.terminal)[7].strip(), "b")

    def test_the_end_is_always_shown(self):
        made, _ = self.frames(self.cast([0.04, "o", "a"], [0.07, "o", "b"]), hold=0)
        self.assertEqual(shown(made.terminal)[0], "ab")

    def test_the_protocol_and_the_video(self):
        path = self.file("$ echo \\e[1m\nhello 漢\n")
        params = {"capability": "video.generate.terminal@1", "inputs": {"session": {"path": path}}, "settings": {"size": 15, "title": "A long title " * 9, "hold": 1}, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n" for n, (method, given) in enumerate((("describe", {}), ("invoke", params)), 1))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=300)
        answers = {answer["id"]: answer for answer in map(json.loads, done.stdout.splitlines())}
        self.assertEqual(answers[1]["result"]["bindings"], ["video.generate.terminal@1"])
        out = answers[2]["result"]["outputs"]["video"]
        self.assertEqual((out["props"]["missing_letters"], out["props"]["columns"]), ("漢", 60))
        about = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", out["path"]], capture_output=True, text=True, encoding="utf-8").stderr
        self.assertIn("%dx%d" % (out["props"]["width"], out["props"]["height"]), about)
        hours, minutes, seconds = re.search(r"Duration: (\d+):(\d+):([\d.]+)", about).groups()
        self.assertAlmostEqual(int(hours) * 3600 + int(minutes) * 60 + float(seconds), out["props"]["duration_s"], delta=0.05)
        still = os.path.join(self.folder, "still.png")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-sseof", "-0.2", "-i", out["path"], "-frames:v", "1", still], check=True)
        with Image.open(still) as image:
            self.assertGreater(len(image.convert("RGB").getcolors(1 << 24)), 50)


if __name__ == "__main__":
    unittest.main()
