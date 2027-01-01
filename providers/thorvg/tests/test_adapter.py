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
        self.assertEqual(replies[-1]["result"]["bindings"], ["animation.render.frames@1", "animation.lottie.convert@1", "animation.lottie.edit@1", "animation.rig-2d.lottie@1"])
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




class TestExportRigLottie(unittest.TestCase):
    CHARACTER_RIG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "conformance", "fixtures", "rig", "character.rig")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(self.out_dir, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def ask_export(self, rig_path, motion_path=None, **settings):
        defaults = {
            "preset": "idle", "format": "json", "fps": 24.0, "duration": 2.0,
            "amplitude": 1.0, "easing": "ease-in-out", "loop": True, "padding": 0, "verify": True,
        }
        defaults.update(settings)
        inputs = {"rig": {"path": rig_path}}
        if motion_path is not None:
            inputs["motion"] = {"path": motion_path}
        req = {
            "jsonrpc": "2.0", "id": 1, "method": "invoke",
            "params": {"capability": "animation.rig-2d.lottie@1", "inputs": inputs,
                       "settings": defaults, "output_dir": self.out_dir},
        }
        done = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.splitlines()[0])

    def _make_custom_rig(self, rig_doc, images, filename="custom.rig"):
        path = os.path.join(self.tmp.name, filename)
        with zipfile.ZipFile(path, "w") as z:
            if rig_doc is not None:
                z.writestr("rig.json", json.dumps(rig_doc))
            for name, content in images.items():
                z.writestr(name, content)
        return path

    def _png_bytes(self, w, h, color=(220, 60, 60, 255)):
        buf = io.BytesIO()
        Image.new("RGBA", (w, h), color).save(buf, "PNG")
        return buf.getvalue()

    def test_export_character_rig_all_presets(self):
        for preset in ("idle", "walk", "wave", "jump", "bounce", "none"):
            with self.subTest(preset=preset):
                reply = self.ask_export(self.CHARACTER_RIG, preset=preset, duration=1.0, fps=12.0)
                self.assertNotIn("error", reply, reply.get("error"))
                out = reply["result"]["outputs"]["animation"]
                props = out["props"]
                self.assertTrue(os.path.isfile(out["path"]))
                self.assertEqual(out["format"], "json")
                self.assertEqual(props["preset"], preset)
                self.assertEqual(props["width"], 600)
                self.assertEqual(props["height"], 900)
                self.assertTrue(props["verified"])
                if preset == "none":
                    self.assertEqual(props["animated_bones"], 0)
                    self.assertFalse(props["frames_changed"])
                else:
                    self.assertGreater(props["animated_bones"], 0)
                    self.assertTrue(props["frames_changed"])

                with open(out["path"], encoding="utf-8") as f:
                    doc = json.load(f)
                self.assertEqual(doc["w"], 600)
                self.assertEqual(doc["h"], 900)
                null_layers = [l for l in doc["layers"] if l["ty"] == 3]
                img_layers = [l for l in doc["layers"] if l["ty"] == 2]
                self.assertEqual(len(null_layers), props["bones"])
                self.assertEqual(len(img_layers), props["layers"])
                # Every asset is embedded base64 PNG
                self.assertTrue(all(a["e"] == 1 and a["p"].startswith("data:image/png;base64,") for a in doc["assets"]))

    def test_export_dotlottie_and_render_frames_roundtrip(self):
        reply = self.ask_export(self.CHARACTER_RIG, preset="walk", format="lottie", duration=0.5, fps=12.0, padding=32)
        self.assertNotIn("error", reply, reply.get("error"))
        out = reply["result"]["outputs"]["animation"]
        self.assertEqual(out["format"], "lottie")
        self.assertEqual(out["props"]["width"], 664)
        self.assertEqual(out["props"]["height"], 964)
        self.assertTrue(out["props"]["verified"])
        self.assertTrue(out["props"]["frames_changed"])
        with zipfile.ZipFile(out["path"]) as z:
            names = set(z.namelist())
            self.assertIn("manifest.json", names)
            self.assertIn("animations/main.json", names)
            self.assertTrue(any(n.startswith("images/") and n.endswith(".png") for n in names))

        # Render exported .lottie through animation.render.frames to verify end-to-end compatibility
        render_req = {
            "jsonrpc": "2.0", "id": 2, "method": "invoke",
            "params": {
                "capability": "animation.render.frames@1",
                "inputs": {"animation": {"path": out["path"]}},
                "settings": {"fps": 6.0, "width": 166, "background": "transparent"},
                "output_dir": self.out_dir,
            },
        }
        done = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(render_req) + "\n",
            capture_output=True, text=True, encoding="utf-8",
        )
        r = json.loads(done.stdout.splitlines()[0])
        self.assertNotIn("error", r, r.get("error"))
        self.assertGreaterEqual(r["result"]["outputs"]["frames"]["props"]["frames"], 2)

    def test_opacity_only_motion_fades_the_attached_artwork(self):
        import thorvg_python as tvg

        rig = {"format": "cw-rig-2d@1", "name": "fade", "canvas": {"width": 100, "height": 100},
               "bones": [{"name": "base", "parent": None, "x": 50, "y": 50}],
               "layers": [{"name": "flag", "file": "layers/flag.png", "x": 40, "y": 40,
                           "width": 20, "height": 20, "bone": "base", "opacity": 50}]}
        path = self._make_custom_rig(rig, {"layers/flag.png": self._png_bytes(20, 20)})
        motion = os.path.join(self.tmp.name, "fade.json")
        with open(motion, "w", encoding="utf-8") as f:
            json.dump({"fps": 10, "duration": 1, "loop": False, "easing": "linear",
                       "bones": {"base": {"opacity": [{"frame": 0, "v": 100}, {"frame": 5, "v": 0}]}}}, f)
        reply = self.ask_export(path, motion, preset="none")
        self.assertNotIn("error", reply)
        out = reply["result"]["outputs"]["animation"]
        self.assertTrue(out["props"]["frames_changed"])
        engine = tvg.Engine()
        engine.init(threads=0)
        animation, canvas = tvg.LottieAnimation(engine), tvg.SwCanvas(engine)
        picture = animation.get_picture()
        with open(out["path"], "rb") as f:
            self.assertEqual(picture.load_data(f.read(), "lottie", None, copy=True), tvg.Result.SUCCESS)
        picture.set_size(100, 100)
        canvas.set_target(100, 100, cs=tvg.Colorspace.ABGR8888S)
        canvas.add(picture)
        for frame, alpha in ((0, 127), (2, 76), (5, 0), (8, 0)):
            animation.set_frame(frame)
            canvas.update()
            canvas.draw(True)
            canvas.sync()
            self.assertAlmostEqual(canvas.get_pillow().getpixel((50, 50))[3], alpha, delta=2)

    def test_custom_motion_and_exact_kinematics(self):
        # Simple 2-bone arm: root at (150, 100), forearm at (150, 160), vertical red bar 20x60 attached to forearm
        rig_doc = {
            "format": "cw-rig-2d@1",
            "name": "Pendulum",
            "canvas": {"width": 300, "height": 300},
            "bones": [
                {"name": "base", "parent": None, "x": 150, "y": 100},
                {"name": "arm", "parent": "base", "x": 150, "y": 160},
            ],
            "layers": [
                {"name": "ArmArt", "file": "layers/arm.png", "x": 140, "y": 160, "width": 20, "height": 60, "bone": "arm"},
                {"name": "BaseArt", "file": "layers/base.png", "x": 130, "y": 90, "width": 40, "height": 20, "bone": "base"},
            ],
        }
        rig_path = self._make_custom_rig(rig_doc, {
            "layers/arm.png": self._png_bytes(20, 60, (230, 50, 50, 255)),
            "layers/base.png": self._png_bytes(40, 20, (50, 80, 220, 255)),
        })
        motion_doc = {
            "fps": 10,
            "duration": 1.0,
            "loop": False,
            "bones": {
                "arm": {
                    "rotation": [
                        {"frame": 0, "v": 0, "easing": "linear"},
                        {"frame": 5, "v": 90, "easing": [0.2, 0.0, 0.8, 1.0]},
                        {"frame": 10, "v": 90, "easing": "hold"},
                    ],
                    "opacity": [{"t": 0.0, "v": 100}, {"t": 1.0, "v": 80}],
                },
                "base": {
                    "position": [{"t": 0.0, "v": [0, 0]}, {"t": 0.5, "v": [20, -10]}],
                    "scale": [{"t": 0.0, "v": [100, 100]}, {"t": 0.5, "v": [110, 90]}],
                },
                "ghost_bone": {
                    "rotation": [{"t": 0.0, "v": 10}],
                },
            },
        }
        motion_path = os.path.join(self.tmp.name, "motion.json")
        with open(motion_path, "w", encoding="utf-8") as f:
            json.dump(motion_doc, f)

        reply = self.ask_export(rig_path, motion_path=motion_path, padding=20)
        self.assertNotIn("error", reply, reply.get("error"))
        props = reply["result"]["outputs"]["animation"]["props"]
        self.assertEqual(props["preset"], "custom")
        self.assertEqual(props["width"], 340)
        self.assertEqual(props["height"], 340)
        self.assertTrue(props["verified"])
        self.assertTrue(props["frames_changed"])
        self.assertTrue(any("ghost_bone" in w for w in props["warnings"]))

        with open(reply["result"]["outputs"]["animation"]["path"], encoding="utf-8") as f:
            doc = json.load(f)
        by_nm = {l["nm"]: l for l in doc["layers"]}
        # Check padding shifted root bone by +20 and child bone stayed relative (0, +60)
        self.assertEqual(by_nm["bone:base"]["ks"]["p"]["k"][0]["s"], [170.0, 120.0, 0])
        self.assertEqual(by_nm["bone:arm"]["ks"]["p"]["k"], [0.0, 60.0, 0])
        # Check image layer offset relative to arm bone (140 - 150 = -10, 160 - 160 = 0)
        self.assertEqual(by_nm["ArmArt"]["ks"]["p"]["k"], [-10.0, 0.0, 0])
        self.assertEqual(by_nm["ArmArt"]["parent"], by_nm["bone:arm"]["ind"])

    def test_non_humanoid_rig_falls_back_to_generic_motion_with_warning(self):
        rig_doc = {
            "format": "cw-rig-2d@1", "name": "Robot",
            "canvas": {"width": 200, "height": 200},
            "bones": [
                {"name": "chassis", "parent": None, "x": 100, "y": 100},
                {"name": "antenna", "parent": "chassis", "x": 100, "y": 60},
            ],
            "layers": [
                {"name": "Body", "file": "layers/body.png", "x": 70, "y": 70, "width": 60, "height": 60, "bone": "chassis"},
                {"name": "Loose", "file": "layers/loose.png", "x": 10, "y": 10, "width": 20, "height": 20, "bone": "missing_bone"},
            ],
        }
        rig_path = self._make_custom_rig(rig_doc, {
            "layers/body.png": self._png_bytes(60, 60),
            "layers/loose.png": self._png_bytes(20, 20, (40, 200, 80, 255)),
        })
        reply = self.ask_export(rig_path, preset="walk", duration=1.0, fps=12.0)
        self.assertNotIn("error", reply, reply.get("error"))
        warnings = reply["result"]["outputs"]["animation"]["props"]["warnings"]
        self.assertTrue(any("generic" in w for w in warnings))
        self.assertTrue(any("missing_bone" in w for w in warnings))

    def test_rejects_malformed_rigs_and_motions(self):
        # Not a zip
        bad_file = os.path.join(self.tmp.name, "not_a_zip.rig")
        with open(bad_file, "w", encoding="utf-8") as f:
            f.write("hello")
        self.assertEqual(self.ask_export(bad_file)["error"]["data"]["code"], "rig.unreadable")

        # Missing rig.json
        no_manifest = self._make_custom_rig(None, {"layers/a.png": self._png_bytes(10, 10)}, "no_manifest.rig")
        self.assertEqual(self.ask_export(no_manifest)["error"]["data"]["code"], "rig.missing-manifest")

        # Wrong format
        wrong_fmt = self._make_custom_rig(
            {"format": "other@1", "canvas": {"width": 100, "height": 100}, "bones": [], "layers": []}, {}, "wrong.rig"
        )
        self.assertEqual(self.ask_export(wrong_fmt)["error"]["data"]["code"], "rig.unsupported-format")

        # Cycle in bone hierarchy
        cycle_rig = self._make_custom_rig(
            {
                "format": "cw-rig-2d@1", "canvas": {"width": 100, "height": 100},
                "bones": [
                    {"name": "a", "parent": "b", "x": 10, "y": 10},
                    {"name": "b", "parent": "a", "x": 20, "y": 20},
                ],
                "layers": [{"name": "L", "file": "layers/a.png", "x": 0, "y": 0, "bone": "a"}],
            },
            {"layers/a.png": self._png_bytes(10, 10)}, "cycle.rig",
        )
        self.assertEqual(self.ask_export(cycle_rig)["error"]["data"]["code"], "rig.cycle")

        # Unknown parent bone
        unknown_parent = self._make_custom_rig(
            {
                "format": "cw-rig-2d@1", "canvas": {"width": 100, "height": 100},
                "bones": [{"name": "a", "parent": "nope", "x": 10, "y": 10}],
                "layers": [{"name": "L", "file": "layers/a.png", "x": 0, "y": 0, "bone": "a"}],
            },
            {"layers/a.png": self._png_bytes(10, 10)}, "unknown_parent.rig",
        )
        self.assertEqual(self.ask_export(unknown_parent)["error"]["data"]["code"], "rig.unknown-parent")

        # Unsafe path traversal
        traversal = self._make_custom_rig(
            {
                "format": "cw-rig-2d@1", "canvas": {"width": 100, "height": 100},
                "bones": [{"name": "a", "parent": None, "x": 10, "y": 10}],
                "layers": [{"name": "L", "file": "../evil.png", "x": 0, "y": 0, "bone": "a"}],
            },
            {"../evil.png": self._png_bytes(10, 10)}, "traversal.rig",
        )
        self.assertEqual(self.ask_export(traversal)["error"]["data"]["code"], "rig.unsafe-path")

        # Corrupt layer PNG
        corrupt = self._make_custom_rig(
            {
                "format": "cw-rig-2d@1", "canvas": {"width": 100, "height": 100},
                "bones": [{"name": "a", "parent": None, "x": 10, "y": 10}],
                "layers": [{"name": "L", "file": "layers/a.png", "x": 0, "y": 0, "bone": "a"}],
            },
            {"layers/a.png": b"not a png"}, "corrupt.rig",
        )
        self.assertEqual(self.ask_export(corrupt)["error"]["data"]["code"], "rig.corrupt-layer")

        # Invalid easing in custom motion
        bad_motion = os.path.join(self.tmp.name, "bad_motion.json")
        with open(bad_motion, "w", encoding="utf-8") as f:
            json.dump({"bones": {"hips": {"rotation": [{"t": 0, "v": 0, "easing": "wobbly"}]}}}, f)
        self.assertEqual(self.ask_export(self.CHARACTER_RIG, motion_path=bad_motion)["error"]["data"]["code"], "motion.invalid-easing")


if __name__ == "__main__":
    unittest.main()
