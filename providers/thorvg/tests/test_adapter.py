"""Every frame must show what the animation shows at that moment, and nothing may vanish without a word."""
import base64
import gzip
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
import zipfile

from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
RED, CLEAR = (255, 0, 0, 255), (0, 0, 0, 0)


def _still(value):
    return {"a": 0, "k": value}


def _layer(kind, position=None, **more):
    place = {"o": _still(100), "r": _still(0), "p": position or _still([0, 0]), "a": _still([0, 0]),
             "s": _still([100, 100])}
    return {"ty": kind, "ks": place, "ip": 0, "op": 1000, "st": 0, **more}


def _square(position, opacity=100):
    """A red square of 20 by 20 with its middle at the position."""
    return _layer(4, position, shapes=[{"ty": "gr", "it": [
        {"ty": "rc", "p": _still([0, 0]), "s": _still([20, 20]), "r": _still(0)},
        {"ty": "fl", "c": _still([1, 0, 0]), "o": _still(opacity)},
        {"ty": "tr", "p": _still([0, 0]), "a": _still([0, 0]), "s": _still([100, 100]), "r": _still(0), "o": _still(100)},
    ]}])


def _lottie(*layers, **more):
    """Two seconds at 10 frames a second, 100 wide and 50 high."""
    return {"v": "5.7.0", "fr": 10, "ip": 0, "op": 20, "w": 100, "h": 50, "layers": list(layers), "assets": [], **more}


# Moves from x=10 to x=90 in two seconds, at a steady speed.
MOVING = {"a": 1, "k": [{"t": 0, "s": [10, 25], "i": {"x": 1, "y": 1}, "o": {"x": 0, "y": 0}}, {"t": 20, "s": [90, 25]}]}


def _picture():
    data = io.BytesIO()
    Image.new("RGB", (40, 40), (0, 0, 255)).save(data, "PNG")
    return data.getvalue()


def _with_picture(**asset):
    return _lottie(_layer(2, refId="pic"), assets=[{"id": "pic", "w": 40, "h": 40, **asset}])


def _glyph(char):
    """A letter drawn as a full block, as After Effects embeds the letters a text uses."""
    block = {"i": [[0, 0]] * 4, "o": [[0, 0]] * 4, "v": [[0, 0], [60, 0], [60, -70], [0, -70]], "c": True}
    return {"ch": char, "size": 20, "style": "Regular", "w": 65, "fFamily": "Brand",
            "data": {"shapes": [{"ty": "gr", "it": [{"ty": "sh", "ks": _still(block)}]}]}}


def _with_text(text, *glyphs):
    words = {"s": 20, "f": "Brand-Regular", "t": text, "j": 0, "tr": 0, "lh": 24, "ls": 0, "fc": [1, 0, 0]}
    layer = _layer(5, _still([10, 40]), t={"d": {"k": [{"s": words, "t": 0}]}, "p": {}, "m": {"g": 1, "a": _still([0, 0])}, "a": []})
    fonts = {"list": [{"fName": "Brand-Regular", "fFamily": "Brand", "fStyle": "Regular", "ascent": 70}]}
    return _lottie(layer, fonts=fonts, chars=[_glyph(char) for char in glyphs])


class FramesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def ask(self, animation, **settings):
        """Render an animation, or the raw bytes of a file, and return the adapter's reply."""
        path = os.path.join(self.tmp, "in.json")
        with open(path, "wb") as f:
            f.write(animation if isinstance(animation, bytes) else json.dumps(animation).encode())
        settings = {"fps": 30.0, "width": 0, "background": "transparent", **settings}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.render.frames@1", "settings": settings,
            "inputs": {"animation": {"path": path, "format": "json"}}, "output_dir": self.tmp}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        return json.loads(done.stdout)

    def render(self, animation, **settings):
        reply = self.ask(animation, **settings)
        self.assertNotIn("error", reply, reply.get("error"))
        output = reply["result"]["outputs"]["frames"]
        with zipfile.ZipFile(output["path"]) as archive:
            names = archive.namelist()
            self.assertEqual(names, [f"frame_{n:05d}.png" for n in range(1, len(names) + 1)])
            images = [Image.open(io.BytesIO(archive.read(name))).convert("RGBA") for name in names]
        self.assertEqual(output["props"]["frames"], len(images))
        self.assertEqual({image.size for image in images}, {(output["props"]["width"], output["props"]["height"])})
        return images

    def refuse(self, animation, code, **settings):
        error = self.ask(animation, **settings)["error"]["data"]
        self.assertEqual(error["code"], code, error)
        return error["message"]

    def test_bad_requests_do_not_end_the_session_or_reuse_a_previous_id(self):
        requests = ['{"jsonrpc":"2.0","id":1,"method":"describe"}', "{", "[]", '{"jsonrpc":"2.0","id":2,"method":[]}',
                    '{"jsonrpc":"2.0","id":3,"method":"sing"}', '{"jsonrpc":"2.0","id":4,"method":"describe"}']
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input="\n".join(requests) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, None, None, 2, 3, 4])
        self.assertEqual([reply["error"]["code"] for reply in replies[1:5]], [-32700, -32600, -32600, -32601])
        self.assertEqual(replies[-1]["result"]["bindings"], ["animation.render.frames@1", "animation.lottie.convert@1", "animation.lottie.edit@1", "animation.lottie.optimize@1"])
        self.assertRegex(replies[-1]["result"]["upstream_version"], r"^\d+\.\d+")

    def test_an_icon_that_is_not_in_the_file_is_reported(self):
        self.refuse(_with_text("A\ue000", "A"), "animation.missing-font")
        self.render(_with_text("A\ue000", "A", "\ue000"))

    def test_invisible_characters_need_no_letter_shape(self):
        for char in ("\u200d", "\ufe0f", "\u00ad", "\r"):
            with self.subTest(char=ascii(char)):
                self.render(_with_text(f"A{char}A", "A"))

    def test_each_frame_shows_its_own_moment_at_any_frame_rate(self):
        for fps in (5, 10, 24):
            with self.subTest(fps=fps):
                frames = self.render(_lottie(_square(MOVING)), fps=fps)
                self.assertEqual(len(frames), 2 * fps)
                for number, frame in enumerate(frames):
                    left, _, right, _ = frame.getbbox()
                    self.assertAlmostEqual((left + right) / 2, 10 + 40 * number / fps, delta=1.01)

    def test_an_animation_that_starts_later_begins_with_its_first_frame(self):
        frames = self.render(_lottie(_square(MOVING), ip=10), fps=10)
        self.assertEqual(len(frames), 10)
        self.assertEqual(frames[0].getbbox(), (40, 15, 60, 35))

    def test_a_still_gives_one_frame(self):
        self.assertEqual(len(self.render(_lottie(_square(_still([50, 25])), op=1), fps=1)), 1)

    def test_the_size_can_change_without_blur(self):
        square = _lottie(_square(_still([50, 25])))
        self.assertEqual(self.render(square, fps=1)[0].size, (100, 50))
        large = self.render(square, fps=1, width=1000)[0]
        self.assertEqual(large.size, (1000, 500))
        self.assertEqual((large.getpixel((398, 250)), large.getpixel((402, 250))), (CLEAR, RED))

    def test_see_through_colors_stay_true(self):
        color = self.render(_lottie(_square(_still([50, 25]), opacity=50)), fps=1)[0].getpixel((50, 25))
        self.assertEqual(color[:3], (255, 0, 0))
        self.assertAlmostEqual(color[3], 128, delta=1)

    def test_a_background_fills_what_is_see_through(self):
        frame = self.render(_lottie(_square(_still([50, 25]))), fps=1, background="#00ff00")[0]
        self.assertEqual((frame.getpixel((5, 5)), frame.getpixel((50, 25))), ((0, 255, 0, 255), RED))
        self.assertIn("greenish", self.refuse(_lottie(), "settings.unknown-color", background="greenish"))

    def test_an_embedded_picture_is_drawn_even_without_its_flag(self):
        inside = "data:image/png;base64," + base64.b64encode(_picture()).decode()
        for flag in ({}, {"e": 0}, {"e": 1}):
            with self.subTest(flag):
                frame = self.render(_with_picture(u="", p=inside, **flag), fps=1)[0]
                self.assertEqual(frame.getpixel((20, 20)), (0, 0, 255, 255))

    def test_other_visible_layers_cannot_hide_a_missing_picture(self):
        for uri in ("data:image/png," + urllib.parse.quote_from_bytes(_picture()),
                    "data:application/octet-stream;base64," + base64.b64encode(_picture()).decode()):
            with self.subTest(uri=uri[:30]):
                scene = _with_picture(u="", p=uri)
                scene["layers"].append(_square(_still([75, 25])))
                frame = self.render(scene, fps=1)[0]
                self.assertEqual(frame.getpixel((20, 20)), (0, 0, 255, 255))
                self.assertEqual(frame.getpixel((75, 25)), RED)

    def test_a_picture_kept_elsewhere_is_named(self):
        self.assertIn("img_0.png", self.refuse(_with_picture(u="images/", p="img_0.png"), "animation.missing-pictures"))

    def test_an_unused_missing_picture_does_no_harm(self):
        square = _square(_still([50, 25]))
        for name, layers in (("no layer uses it", [square]), ("its layer is hidden", [_layer(2, refId="pic", hd=True), square])):
            with self.subTest(name):
                spare = {**_with_picture(u="images/", p="img_0.png"), "layers": layers}
                self.assertEqual(self.render(spare, fps=1)[0].getpixel((50, 25)), RED)

    def test_packed_files_of_both_versions_with_their_pictures(self):
        for animations, pictures in (("animations", "images"), ("a", "i")):
            with self.subTest(animations):
                data = io.BytesIO()
                with zipfile.ZipFile(data, "w") as archive:
                    archive.writestr("manifest.json", json.dumps({"animations": [{"id": "second"}, {"id": "first"}]}))
                    archive.writestr(f"{animations}/first.json", json.dumps(_lottie()))
                    archive.writestr(f"{animations}/second.json", json.dumps(_with_picture(u="/images/", p="img_0.png")))
                    archive.writestr(f"{pictures}/img_0.png", _picture())
                self.assertEqual(self.render(data.getvalue(), fps=1)[0].getpixel((20, 20)), (0, 0, 255, 255))

    def test_text_with_its_letters_embedded_is_drawn(self):
        for text in ("AB", "A B\rA\x03B", "é"):       # \r and \x03 start a new line
            with self.subTest(text):
                frame = self.render(_with_text(text, *set(text) - set(" \r\x03")), fps=1)[0]
                self.assertEqual(frame.getpixel((15, 35)), RED)

    def test_text_that_would_vanish_is_refused(self):
        for glyphs in ((), ("A",)):
            with self.subTest(glyphs):
                self.assertIn("Brand", self.refuse(_with_text("AB", *glyphs), "animation.missing-font"))

    def test_pictures_and_text_inside_a_nested_scene_are_checked_too(self):
        for nested, code in ((_with_picture(u="images/", p="img_0.png"), "animation.missing-pictures"),
                             (_with_text("AB"), "animation.missing-font")):
            with self.subTest(code):
                scene = {"id": "scene", "layers": nested["layers"]}
                outer = _layer(0, refId="scene", w=100, h=50)
                self.refuse({**nested, "layers": [outer], "assets": nested["assets"] + [scene]}, code)

    def test_files_that_are_not_animations(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("notes.txt", "hello")
        for name, data in (("text", b"hello"), ("other json", b'{"a": 1}'), ("a list", b"[1, 2]"), ("empty", b""),
                           ("other zip", archive.getvalue()), ("no length", json.dumps(_lottie(op=0)).encode())):
            with self.subTest(name):
                self.refuse(data, "animation.unreadable")

    def test_the_same_animation_gives_the_same_file(self):
        copies = []
        for _ in range(2):
            path = self.ask(_lottie(_square(MOVING)), fps=5)["result"]["outputs"]["frames"]["path"]
            with open(path, "rb") as f:
                copies.append(f.read())
        self.assertEqual(copies[0], copies[1])


    def test_failed_render_preserves_previous_archive(self):
        path = self.ask(_lottie(_square(MOVING)), fps=5)["result"]["outputs"]["frames"]["path"]
        with open(path, "rb") as f:
            previous = f.read()
        self.refuse(_lottie(), "animation.nothing-drawn")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), previous)
        self.assertEqual(sorted(os.listdir(self.tmp)), ["frames.zip", "in.json"])

    def test_an_animation_that_draws_nothing_is_refused(self):
        for name, lottie in (("empty", _lottie()), ("outside the picture", _lottie(_square(_still([500, 500]))))):
            for background in ("transparent", "#ffffff"):
                with self.subTest(name, background=background):
                    self.refuse(lottie, "animation.nothing-drawn", background=background)
        late = _lottie({**_square(_still([50, 25])), "ip": 15})
        self.assertIsNone(self.render(late, fps=10)[0].getbbox())       # it may start empty

    def test_a_picture_that_cannot_be_drawn_is_named(self):
        bitmap = io.BytesIO()
        Image.new("RGB", (40, 40)).save(bitmap, "BMP")
        for name, data in (("cut short", _picture()[:60]), ("not a picture", b"nope"), ("a kind it cannot read", bitmap.getvalue())):
            with self.subTest(name):
                inside = "data:image/png;base64," + base64.b64encode(data).decode()
                self.assertIn("pic", self.refuse(_with_picture(u="", p=inside, e=1), "animation.unreadable-picture"))

    def test_a_layer_whose_scene_or_picture_is_gone_is_refused(self):
        for kind in (0, 2):
            with self.subTest(kind=kind):
                lottie = _lottie(_square(_still([50, 25])), _layer(kind, refId="gone", w=100, h=50))
                self.assertIn("gone", self.refuse(lottie, "animation.missing-parts"))

    def test_a_scene_that_no_layer_shows_does_no_harm(self):
        spare = {"id": "spare", "layers": _with_text("AB")["layers"]}
        hidden = _layer(0, refId="spare", w=100, h=50, hd=True)
        frame = self.render(_lottie(_square(_still([50, 25])), hidden, assets=[spare]), fps=1)[0]
        self.assertEqual(frame.getpixel((50, 25)), RED)

    def test_scenes_that_contain_each_other_are_refused(self):
        inner = {"id": "loop", "layers": [_layer(0, refId="loop", w=100, h=50)]}
        self.refuse(_lottie(_layer(0, refId="loop", w=100, h=50), assets=[inner]), "animation.unreadable")

    def test_letters_of_another_style_do_not_count(self):
        lottie = _with_text("AB", "A", "B")
        for glyph in lottie["chars"]:
            glyph["style"] = "Bold"
        self.refuse(lottie, "animation.missing-font")

    def test_video_inside_an_animation_is_refused(self):
        self.refuse(_lottie(_square(_still([50, 25])), _layer(9, refId="clip")), "animation.unsupported-video")

    def test_an_impossible_size_or_length_is_refused_before_drawing(self):
        square = _square(_still([50, 25]))
        for name, lottie, settings in (("tall", _lottie(square, w=10, h=50000), {"width": 4096}),
                                       ("large", _lottie(square, w=60000, h=60000), {}),
                                       ("days long", _lottie(square, op=1e7), {})):
            with self.subTest(name):
                self.refuse(lottie, "animation.too-large", **settings)

    def test_a_tiny_animation_is_still_one_pixel_wide(self):
        self.assertEqual(self.render(_lottie({**_square(_still([0, 25]))}, w=0.4), fps=1)[0].size, (1, 50))

    def test_the_animation_the_package_starts_with_is_drawn(self):
        for manifest in ({"activeAnimationId": "second"}, {"initial": {"animation": "second"}}):
            with self.subTest(manifest):
                data = io.BytesIO()
                with zipfile.ZipFile(data, "w") as archive:
                    archive.writestr("manifest.json", json.dumps({**manifest, "animations": [{"id": "first"}, {"id": "second"}]}))
                    archive.writestr("animations/first.json", json.dumps(_lottie(_square(_still([10, 10])))))
                    archive.writestr("animations/second.json", json.dumps(_lottie(_square(_still([50, 25])))))
                self.assertEqual(self.render(data.getvalue(), fps=1)[0].getbbox(), (40, 15, 60, 35))

    def test_damaged_animations_are_refused_as_damaged(self):
        square = _square(_still([50, 25]))
        no_layers = _lottie()
        del no_layers["layers"]
        for name, lottie in (("endless", _lottie(square, op=float("inf"))), ("no width", _lottie(square, w=float("nan"))),
                             ("no layers", no_layers), ("layer without a type", _lottie({"ks": {}})),
                             ("asset without a name", _lottie(_layer(2, refId="pic"), assets=[{"w": 1}])),
                             ("text without words", _lottie(_layer(5)))):
            with self.subTest(name):
                self.refuse(lottie, "animation.unreadable" if name != "asset without a name" else "animation.missing-parts")


    def test_a_damaged_picture_that_no_layer_shows_does_no_harm(self):
        spare = {"id": "spare", "w": 40, "h": 40, "u": "", "p": "data:image/png;base64,bm9wZQ==", "e": 1}
        frame = self.render(_lottie(_square(_still([50, 25])), assets=[spare]), fps=1)[0]
        self.assertEqual(frame.getpixel((50, 25)), RED)


class ConvertTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def ask(self, animation, to):
        """Convert an animation, or the raw bytes of a file, and return the adapter's reply."""
        path = os.path.join(self.tmp, "in.json")
        with open(path, "wb") as f:
            f.write(animation if isinstance(animation, bytes) else json.dumps(animation).encode())
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.lottie.convert@1", "settings": {"format": to},
            "inputs": {"animation": {"path": path, "format": "json"}}, "output_dir": self.tmp}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        return json.loads(done.stdout)

    def convert(self, animation, to):
        reply = self.ask(animation, to)
        self.assertNotIn("error", reply, reply.get("error"))
        output = reply["result"]["outputs"]["animation"]
        self.assertEqual(output["format"], to)
        with open(output["path"], "rb") as f:
            return f.read(), output["props"]

    def refused(self, animation, to="tgs"):
        return self.ask(animation, to)["error"]["data"]

    def sticker(self, animation):
        return json.loads(gzip.decompress(self.convert(animation, "tgs")[0]))

    def test_there_and_back_changes_nothing(self):
        # Parts that no tool here knows must survive too.
        animation = _lottie(_square(MOVING, opacity=33.123456789), nm="Zoë 日本", future={"x": [1.5, None, True]})
        package, props = self.convert(animation, "lottie")
        self.assertEqual(props, {"width": 100, "height": 50, "fps": 10, "duration_sec": 2.0})
        self.assertEqual(json.loads(self.convert(package, "json")[0]), animation)

    def test_pictures_move_into_the_package_and_out_again(self):
        uri = "data:image/png;base64," + base64.b64encode(_picture()).decode()
        animation = _with_picture(u="", p=uri, e=1)
        package, _ = self.convert(animation, "lottie")
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            self.assertEqual(archive.namelist(), ["manifest.json", "animations/animation.json", "images/image_0.png"])
            self.assertEqual(archive.read("images/image_0.png"), _picture())
            asset = json.loads(archive.read("animations/animation.json"))["assets"][0]
        self.assertEqual((asset["u"], asset["p"], asset["e"]), ("images/", "image_0.png", 0))
        self.assertEqual(json.loads(self.convert(package, "json")[0]), animation)

    def test_the_same_animation_gives_the_same_file(self):
        for to in ("lottie", "json", "tgs"):
            self.assertEqual(self.convert(_lottie(_square(MOVING)), to), self.convert(_lottie(_square(MOVING)), to))

    def test_a_package_stays_whole_and_says_what_a_single_animation_leaves_behind(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("manifest.json", json.dumps({"version": "2", "animations": [{"id": "one"}, {"id": "two"}]}))
            archive.writestr("a/one.json", json.dumps(_lottie(_square(MOVING))))
            archive.writestr("a/two.json", json.dumps(_lottie()))
            archive.writestr("t/dark.json", "{}")
        self.assertEqual(self.convert(data.getvalue(), "lottie")[0], data.getvalue())
        converted, props = self.convert(data.getvalue(), "json")
        self.assertEqual(json.loads(converted), _lottie(_square(MOVING)))
        self.assertIn("1 animation and 1 theme", props["warnings"][0])

    def test_escaped_picture_survives_packaging(self):
        uri = "data:image/png;base64," + urllib.parse.quote_from_bytes(base64.b64encode(_picture()), safe="")
        package, _ = self.convert(_with_picture(u="", p=uri, e=1), "lottie")
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            self.assertEqual(archive.read("images/image_0.png"), _picture())

    def test_a_missing_picture_asset_is_refused(self):
        for animation in (_lottie(_layer(2, refId="pic")), _with_picture()):
            with self.subTest(animation=animation):
                self.assertEqual(self.refused(animation, "lottie")["code"], "animation.missing-pictures")

    def test_a_missing_picture_is_named(self):
        problem = self.refused(_with_picture(u="images/", p="hero.png", e=0), "lottie")
        self.assertEqual(problem["code"], "animation.missing-pictures")
        self.assertIn("hero.png", problem["message"])

    def test_a_file_that_is_no_animation_is_refused(self):
        for data in (b"{}", b"[1]", b"\x1f\x8bnope", b"PK", json.dumps(_lottie(None)).encode()):
            with self.subTest(data=data):
                self.assertEqual(self.refused(data)["code"], "animation.unreadable")

    def test_a_sticker_has_the_size_and_speed_telegram_asks_for(self):
        sticker = self.sticker(_lottie(_square(MOVING), markers=[{"tm": 5, "cm": "half", "dr": 1}]))
        self.assertEqual([sticker[key] for key in ("tgs", "w", "h", "fr", "ip", "op")], [1, 512, 512, 60, 0, 120])
        self.assertEqual(sticker["markers"], [{"tm": 30, "cm": "half", "dr": 6}])
        inside = sticker["assets"][0]["layers"][0]
        self.assertEqual([key["t"] for key in inside["ks"]["p"]["k"]], [0, 120])
        self.assertEqual((inside["ip"], inside["op"]), (0, 6000))

    def test_a_sticker_shows_the_same_at_the_same_second(self):
        data, _ = self.convert(_lottie(_square(MOVING)), "tgs")
        path = os.path.join(self.tmp, "in.json")
        with open(path, "wb") as f:
            f.write(data)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.render.frames@1", "settings": {"fps": 10.0, "width": 0, "background": "transparent"},
            "inputs": {"animation": {"path": path, "format": "tgs"}}, "output_dir": self.tmp}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        with zipfile.ZipFile(json.loads(done.stdout)["result"]["outputs"]["frames"]["path"]) as archive:
            frames = [Image.open(io.BytesIO(archive.read(name))) for name in archive.namelist()]
        self.assertEqual(len(frames), 20)
        for number, frame in enumerate(frames):
            left, top, right, bottom = frame.getbbox()
            self.assertAlmostEqual((left + right) / 2, (10 + 4 * number) * 5.12, delta=1.5)
            self.assertAlmostEqual((top + bottom) / 2, 256, delta=1.5)

    def test_a_sticker_that_fits_already_keeps_its_layers(self):
        animation = _lottie(_square(MOVING), w=512, h=512, fr=60)
        self.assertEqual(self.sticker(animation), {"tgs": 1, **animation})

    def test_what_telegram_does_not_take_is_named(self):
        shape = _square(MOVING)
        cases = {"pictures": _with_picture(p="data:image/png;base64,AA==", e=1), "text": _with_text("A", "A"),
                 "masks": _lottie({**shape, "masksProperties": [{}]}), "effects": _lottie({**shape, "ef": [{}]}),
                 "stars": _lottie(_layer(4, shapes=[{"ty": "gr", "it": [{"ty": "sr"}]}])),
                 "expressions": _lottie(_layer(4, {"a": 0, "k": [0, 0], "x": "wiggle(1, 2)"}, shapes=[])),
                 "time stretching": _lottie({**shape, "sr": 2}),
                 "slots": _lottie(shape, slots={"colour": {"p": _still([1, 0, 0])}})}
        for word, animation in cases.items():
            with self.subTest(word):
                problem = self.refused(animation)
                self.assertEqual(problem["code"], "sticker.not-allowed")
                self.assertIn(word, problem["message"])

    def test_a_sticker_has_limits(self):
        self.assertEqual(self.convert(_lottie(_square(MOVING), op=30), "tgs")[1]["duration_sec"], 3.0)
        self.assertEqual(self.refused(_lottie(_square(MOVING), op=31))["code"], "sticker.too-long")
        noise = base64.b64encode(os.urandom(70_000)).decode()
        self.assertEqual(self.refused(_lottie(_square(MOVING), nm=noise))["code"], "sticker.too-large")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_lottie_edit import LottieEditTests  # noqa: E402,F401


DEFAULTS = {"precision": 3, "strip_names": True, "strip_metadata": True, "strip_markers": False,
            "remove_hidden": True, "recompress_images": True}
SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                      "conformance", "fixtures", "animation", "sample.json")


def _png(color, size=(40, 40), compress_level=1):
    data = io.BytesIO()
    Image.new("RGB", size, color).save(data, "PNG", compress_level=compress_level)
    return data.getvalue()


def _data_uri(data):
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


class OptimizeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name
        self.runs = 0

    def ask(self, animation, name="in.json", **settings):
        self.runs += 1
        path = animation if isinstance(animation, str) else os.path.join(self.tmp, name)
        if not isinstance(animation, str):
            with open(path, "wb") as f:
                f.write(animation if isinstance(animation, bytes) else json.dumps(animation, indent=2).encode())
        out_dir = os.path.join(self.tmp, f"out{self.runs}")
        os.mkdir(out_dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.lottie.optimize@1", "settings": {**DEFAULTS, **settings},
            "inputs": {"animation": {"path": path, "format": "json"}}, "output_dir": out_dir}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        return json.loads(done.stdout), path

    def optimize(self, animation, **settings):
        reply, path = self.ask(animation, **settings)
        self.assertNotIn("error", reply, reply.get("error"))
        output = reply["result"]["outputs"]["animation"]
        with open(output["path"], "rb") as f:
            data = f.read()
        return json.loads(data), data, output, path

    def frames(self, path):
        self.runs += 1
        out_dir = os.path.join(self.tmp, f"frames{self.runs}")
        os.mkdir(out_dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.render.frames@1", "settings": {"fps": 10.0, "width": 0, "background": "transparent"},
            "inputs": {"animation": {"path": path, "format": "json"}}, "output_dir": out_dir}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout)
        self.assertNotIn("error", reply, reply.get("error"))
        with zipfile.ZipFile(reply["result"]["outputs"]["frames"]["path"]) as archive:
            return [archive.read(name) for name in archive.namelist()]

    def test_the_sample_gets_smaller_and_draws_exactly_the_same_frames(self):
        lottie, data, output, path = self.optimize(SAMPLE)
        props = output["props"]
        self.assertEqual(output["format"], "json")
        self.assertLess(len(data), os.path.getsize(SAMPLE))
        self.assertEqual(props["input_bytes"], os.path.getsize(SAMPLE))
        self.assertEqual(props["output_bytes"], len(data))
        self.assertEqual(props["saved_bytes"], props["input_bytes"] - props["output_bytes"])
        self.assertGreater(props["saved_percent"], 0)
        self.assertEqual((props["width"], props["height"], props["frame_rate"]), (320, 240, 30))
        self.assertNotIn(b" ", data)
        self.assertEqual(len(lottie["layers"]), 3)
        self.assertEqual(self.frames(path), self.frames(output["path"]))

    def test_long_decimals_are_rounded_but_whole_number_fields_stay_whole(self):
        square = _square(_still([50.123456, 25.987654]))
        square["shapes"][0]["it"][1]["c"] = _still([0.123456, 0.987654, 0.5])
        square["ind"] = 3
        lottie = _lottie(square, fr=29.97002997)
        lottie["layers"][0]["op"] = 20
        rounded, data, _, _ = self.optimize(lottie, strip_names=False)
        self.assertEqual(rounded["layers"][0]["ks"]["p"]["k"], [50.123, 25.988])
        self.assertEqual(rounded["layers"][0]["shapes"][0]["it"][1]["c"]["k"], [0.123, 0.988, 0.5])
        self.assertEqual(rounded["fr"], 29.97)
        for key in ("ip", "op", "w", "h"):
            self.assertIsInstance(rounded[key], int, key)
        for key in ("ty", "ind", "ip", "op"):
            self.assertIsInstance(rounded["layers"][0][key], int, key)
        self.assertNotIn(b".0,", data)
        coarse, _, _, _ = self.optimize(lottie, precision=1)
        self.assertEqual(coarse["layers"][0]["ks"]["p"]["k"], [50.1, 26])
        self.assertIsInstance(coarse["layers"][0]["ks"]["p"]["k"][1], int)

    def test_hidden_parents_still_position_a_visible_child(self):
        grandparent = _layer(3, _still([20, 0]), ind=1, hd=True)
        parent = _layer(3, _still([10, 0]), ind=2, parent=1, hd=True)
        child = dict(_square(_still([20, 25])), ind=3, parent=2)
        unused = _layer(3, ind=4, hd=True)
        result, _, output, path = self.optimize(_lottie(grandparent, parent, child, unused))
        self.assertEqual([layer["ind"] for layer in result["layers"]], [1, 2, 3])
        self.assertEqual(self.frames(path), self.frames(output["path"]))

    def test_hidden_layers_and_the_assets_only_they_used_are_removed(self):
        shown_picture = {"id": "shown", "w": 40, "h": 40, "p": _data_uri(_png((0, 0, 255))), "e": 1}
        hidden_picture = {"id": "hidden-pic", "w": 40, "h": 40, "p": _data_uri(_png((0, 255, 0))), "e": 1}
        spare = {"id": "spare", "w": 40, "h": 40, "p": _data_uri(_png((9, 9, 9))), "e": 1}
        inner_picture = {"id": "inner", "w": 40, "h": 40, "p": _data_uri(_png((255, 255, 0))), "e": 1}
        scene = {"id": "scene", "layers": [_layer(2, _still([20, 20]), refId="inner"),
                                          {**_square(_still([80, 25])), "hd": True}]}
        unused_scene = {"id": "unused-scene", "layers": [_square(_still([10, 10]))]}
        hidden = {**_square(_still([10, 10])), "hd": True}
        lottie = _lottie(_square(_still([50, 25])), hidden, _layer(2, _still([20, 20]), refId="shown"),
                         _layer(0, refId="scene", w=100, h=50),
                         assets=[shown_picture, hidden_picture, spare, inner_picture, scene, unused_scene])
        result, _, output, path = self.optimize(lottie)
        self.assertEqual(len(result["layers"]), 3)
        self.assertFalse(any(layer.get("hd") for layer in result["layers"]))
        self.assertEqual(sorted(asset["id"] for asset in result["assets"]), ["inner", "scene", "shown"])
        self.assertEqual(len(result["assets"][2]["layers"]), 1)
        self.assertEqual(output["props"]["layers_removed"], 3)   # the hidden layer, the hidden one in the scene, and the one in the unused scene
        self.assertEqual(output["props"]["assets_removed"], 3)

        kept, _, kept_output, _ = self.optimize(lottie, remove_hidden=False)
        self.assertEqual(len(kept["layers"]), 4)
        self.assertEqual(kept_output["props"]["layers_removed"], 1)   # only the layer of the unused scene
        self.assertTrue(any(layer.get("hd") for layer in kept["layers"]))

    def test_names_and_metadata_are_removed_only_when_asked(self):
        square = {**_square(_still([50, 25])), "nm": "Square", "mn": "match"}
        square["shapes"][0]["nm"] = "Group"
        lottie = _lottie(square, nm="Title", meta={"g": "editor"}, markers=[{"tm": 0, "cm": "start", "dr": 5}])
        stripped, _, _, _ = self.optimize(lottie)
        text = json.dumps(stripped)
        for gone in ('"nm"', '"mn"', '"meta"'):
            self.assertNotIn(gone, text)
        self.assertIn("markers", stripped)
        named, _, _, _ = self.optimize(lottie, strip_names=False, strip_metadata=False)
        self.assertEqual(named["nm"], "Title")
        self.assertEqual(named["layers"][0]["nm"], "Square")
        self.assertEqual(named["layers"][0]["shapes"][0]["nm"], "Group")
        self.assertIn("meta", named)
        bare, _, _, _ = self.optimize(lottie, strip_markers=True)
        self.assertNotIn("markers", bare)

    def test_default_transform_parts_go_but_changed_ones_stay(self):
        square = _square(_still([50, 25]))
        square["ks"]["r"] = _still(45)
        square["ks"]["s"] = _still([50, 50])
        result, _, _, path = self.optimize(_lottie(square))
        ks = result["layers"][0]["ks"]
        self.assertEqual(sorted(ks), ["p", "r", "s"])
        self.assertEqual(ks["r"]["k"], 45)
        _, data, output, _ = self.optimize(_lottie(square))
        self.assertEqual(self.frames(path), self.frames(output["path"]))

    def test_embedded_png_pictures_are_recompressed_without_changing_pixels(self):
        picture = _png((0, 0, 255), (64, 64), compress_level=0)
        lottie = _lottie(_layer(2, _still([50, 25]), refId="pic"),
                         assets=[{"id": "pic", "w": 64, "h": 64, "p": _data_uri(picture), "e": 1}])
        result, _, _, path = self.optimize(lottie)
        smaller = base64.b64decode(result["assets"][0]["p"].split(",", 1)[1])
        self.assertLess(len(smaller), len(picture))
        self.assertEqual(Image.open(io.BytesIO(smaller)).tobytes(), Image.open(io.BytesIO(picture)).tobytes())
        same, _, _, _ = self.optimize(lottie, recompress_images=False)
        self.assertEqual(base64.b64decode(same["assets"][0]["p"].split(",", 1)[1]), picture)
        self.assertEqual(self.frames(path), self.frames(self.optimize(lottie)[2]["path"]))

    def test_a_packed_animation_comes_out_as_json_with_its_pictures_inside(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("manifest.json", json.dumps({"version": "2", "animations": [{"id": "first"}]}))
            archive.writestr("a/first.json", json.dumps(_lottie(_layer(2, _still([50, 25]), refId="pic"),
                                                               assets=[{"id": "pic", "w": 40, "h": 40, "u": "i/", "p": "pic.png", "e": 0}])))
            archive.writestr("i/pic.png", _picture())
        result, _, output, path = self.optimize(data.getvalue(), name="in.lottie")
        self.assertTrue(result["assets"][0]["p"].startswith("data:image/png;base64,"))
        self.assertEqual(result["assets"][0]["e"], 1)
        self.assertEqual(self.frames(path), self.frames(output["path"]))

    def test_the_same_animation_gives_the_same_bytes(self):
        first = self.optimize(SAMPLE)[1]
        second = self.optimize(SAMPLE)[1]
        self.assertEqual(first, second)
        again = self.optimize(first)[1]
        self.assertEqual(json.loads(again), json.loads(first))

    def test_broken_json_and_other_json_are_refused_with_a_reason(self):
        cases = ((b'{"v": "5.7.0", "layers": [', "animation.unreadable"),
                 (b"\xff\xfe\x00 not text", "animation.unreadable"),
                 (b'{"hello": "world"}', "animation.not-lottie"),
                 (b"[1, 2, 3]", "animation.not-lottie"),
                 (json.dumps({**_lottie(_square(_still([50, 25]))), "fr": "fast"}).encode(), "animation.not-lottie"),
                 (json.dumps(_lottie(_square(_still([50, 25])), op=0)).encode(), "animation.not-lottie"))
        for content, code in cases:
            with self.subTest(content[:20]):
                reply, _ = self.ask(content)
                error = reply["error"]["data"]
                self.assertEqual(error["code"], code, error)
                self.assertTrue(error["fix"])
        no_layers = _lottie()
        del no_layers["layers"]
        reply, _ = self.ask(no_layers)
        self.assertIn("layers", reply["error"]["data"]["message"])


if __name__ == "__main__":
    unittest.main()
