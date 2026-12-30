"""An edit must change what was asked, everywhere it is used, and nothing else."""
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
RED, BLUE = "#ff0000", "#0000ff"


def _still(value):
    return {"a": 0, "k": value}


def _shapes(*items):
    return {"ty": 4, "ks": {}, "ip": 0, "op": 20, "st": 0, "shapes": [{"ty": "gr", "it": list(items)}]}


def _fill(colour):
    return {"ty": "fl", "c": _still(colour), "o": _still(100)}


def _words(text, colour=(1, 0, 0)):
    words = {"s": 20, "f": "Sans", "t": text, "fc": list(colour)}
    return {"ty": 5, "ks": {}, "ip": 0, "op": 20, "st": 0, "t": {"d": {"k": [{"s": words, "t": 0}]}, "a": []}}


def _lottie(*layers, **more):
    return {"v": "5.7.0", "fr": 10, "ip": 0, "op": 20, "w": 100, "h": 50, "layers": list(layers), "assets": [], **more}


class LottieEditTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.tmp = self.folder.name

    def tearDown(self):
        self.folder.cleanup()

    def save(self, lottie, name="in.json"):
        path = os.path.join(self.tmp, name)
        data = json.dumps(lottie).encode()
        with open(path, "wb") as f:
            f.write(gzip.compress(data) if name.endswith(".tgs") else data)
        return path

    def edit(self, lottie, name="in.json", **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        path = lottie if isinstance(lottie, str) else self.save(lottie, name)
        settings = {"colors": "", "text": "", "speed": 1.0, "tolerance": 2, **settings}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "animation.lottie.edit@1", "settings": settings, "output_dir": out,
            "inputs": {"animation": {"path": path}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["data"]["code"], reply["error"]["message"]
        outputs = reply["result"]["outputs"]
        with open(outputs["animation"]["path"], "rb") as f:
            data = f.read()
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        if zipfile.is_zipfile(outputs["animation"]["path"]):
            return outputs["animation"]["path"], report
        return json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data), report

    def test_recolours_every_place_a_colour_is_used(self):
        gradient = {"ty": "gf", "g": {"p": 2, "k": _still([0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0.5])}}
        moving = {"ty": "st", "c": {"a": 1, "k": [{"t": 0, "s": [1, 0, 0], "e": [0, 1, 0]}, {"t": 20, "s": [1, 0, 0]}]}}
        solid = {"ty": 1, "ks": {}, "ip": 0, "op": 20, "st": 0, "sc": "#FF0000", "sw": 10, "sh": 10}
        scene = {"ty": 0, "ks": {}, "ip": 0, "op": 20, "st": 0, "refId": "inner"}
        lottie = _lottie(_shapes(_fill([1, 0, 0, 0.5]), gradient, moving), solid, _words("Hi"), scene,
                         assets=[{"id": "inner", "layers": [_shapes(_fill([1, 0.004, 0]))]}])
        made, report = self.edit(lottie, colors="#FF0000=#0000ff")
        fill, ramp, line = made["layers"][0]["shapes"][0]["it"]
        self.assertEqual(fill["c"]["k"], [0, 0, 1, 0.5])                      # its own opacity stays
        self.assertEqual(ramp["g"]["k"]["k"], [0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0.5])
        self.assertEqual((line["c"]["k"][0]["s"], line["c"]["k"][0]["e"]), ([0, 0, 1], [0, 1, 0]))
        self.assertEqual(made["layers"][1]["sc"], BLUE)
        self.assertEqual(made["layers"][2]["t"]["d"]["k"][0]["s"]["fc"], [0, 0, 1])
        self.assertEqual(made["assets"][0]["layers"][0]["shapes"][0]["it"][0]["c"]["k"], [0, 0, 1])
        self.assertEqual(report["changed"]["colors"], 7)
        self.assertEqual([c["color"] for c in report["colors"]], [BLUE, "#00ff00"])

    def test_two_colours_can_change_places(self):
        made, _ = self.edit(_lottie(_shapes(_fill([1, 0, 0]), _fill([0, 0, 1]))), colors=f"{RED}={BLUE}, {BLUE}={RED}")
        self.assertEqual([item["c"]["k"] for item in made["layers"][0]["shapes"][0]["it"]], [[0, 0, 1], [1, 0, 0]])

    def test_with_nothing_to_change_it_only_reports(self):
        lottie = _lottie(_shapes(_fill([1, 0, 0])), _words("Hello\rthere"))
        made, report = self.edit(lottie)
        self.assertEqual(made, lottie)
        self.assertEqual(report["texts"], ["Hello\nthere"])
        self.assertEqual((report["colors"], report["seconds"]), ([{"color": RED, "uses": 2}], 2.0))

    def test_changes_words_and_refuses_what_it_cannot_find(self):
        lottie = _lottie(_words("Sale 2025"))
        made, report = self.edit(lottie, text="2025=2026; Sale=Big sale")
        self.assertEqual(made["layers"][0]["t"]["d"]["k"][0]["s"]["t"], "Big sale 2026")
        self.assertIn("font", report["warnings"][0])
        code, message = self.edit(lottie, text="Offer=Deal")
        self.assertEqual(code, "settings.not-found")
        self.assertIn("Sale 2025", message)
        code, message = self.edit(lottie, colors="#123456=#000000")
        self.assertEqual(code, "settings.not-found")
        self.assertIn(RED, message)
        for colors in ("red=blue", "#ff0000"):
            self.assertEqual(self.edit(lottie, colors=colors)[0], "settings.invalid")

    def test_refuses_letters_the_file_has_no_shapes_for(self):
        glyphs = [{"ch": c, "fFamily": "Sans", "style": "Regular"} for c in "Hi"]
        lottie = _lottie(_words("Hi"), chars=glyphs,
                         fonts={"list": [{"fName": "Sans", "fFamily": "Sans", "fStyle": "Regular"}]})
        self.assertEqual(self.edit(lottie, text="Hi=iH")[0]["layers"][0]["t"]["d"]["k"][0]["s"]["t"], "iH")
        self.assertEqual(self.edit(lottie, text="Hi=Yo")[0], "animation.missing-font")

    def test_speed_keeps_every_frame_and_changes_the_time(self):
        made, report = self.edit(_lottie(_shapes(_fill([1, 0, 0]))), speed=2.0)
        self.assertEqual((made["fr"], made["op"], report["seconds"]), (20, 20, 1.0))

    def test_a_sticker_stays_a_sticker_at_sixty_frames(self):
        lottie = _lottie(_shapes(_fill([1, 0, 0])), fr=60, op=120, tgs=1)
        lottie["layers"][0]["op"] = 120
        made, report = self.edit(lottie, "in.tgs", speed=2.0)
        self.assertEqual((made["fr"], made["op"], made["layers"][0]["op"], report["seconds"]), (60, 60, 60, 1.0))

    def test_a_package_keeps_its_other_files_and_every_animation_is_edited(self):
        path = os.path.join(self.tmp, "in.lottie")
        manifest = {"version": "1", "animations": [{"id": "one"}, {"id": "two"}]}
        with zipfile.ZipFile(path, "w") as package:
            package.writestr("manifest.json", json.dumps(manifest))
            for name in ("one", "two"):
                package.writestr(f"animations/{name}.json", json.dumps(_lottie(_shapes(_fill([1, 0, 0])))))
            package.writestr("images/picture.png", b"kept as it is")
        made, report = self.edit(path, colors=f"{RED}={BLUE}")
        with zipfile.ZipFile(made) as package:
            self.assertEqual(package.read("images/picture.png"), b"kept as it is")
            for name in ("one", "two"):
                inner = json.loads(package.read(f"animations/{name}.json"))
                self.assertEqual(inner["layers"][0]["shapes"][0]["it"][0]["c"]["k"], [0, 0, 1])
        self.assertEqual(report["changed"]["colors"], 2)
        with open(made, "rb") as f:
            first = f.read()
        with open(self.edit(path, colors=f"{RED}={BLUE}")[0], "rb") as f:
            self.assertEqual(f.read(), first)


    def test_slots_are_edited_where_their_values_are_shown(self):
        gradient = {"ty": "gf", "g": {"p": 2, "k": {"sid": "ramp"}}}
        words = _words("unused")
        words["t"]["d"] = {"sid": "title"}
        fill = {"ty": "fl", "c": {"a": 0, "k": [0, 1, 0], "sid": "brand"}, "o": _still(100)}
        slots = {"brand": {"p": _still([1, 0, 0])}, "ramp": {"p": {"p": 2, "k": _still([0, 1, 0, 0, 1, 1, 0, 0])}},
                 "title": {"p": {"k": [{"s": {"s": 20, "f": "Sans", "t": "Hi", "fc": [1, 0, 0]}, "t": 0}]}}}
        made, report = self.edit(_lottie(_shapes(fill, gradient), words, slots=slots),
                                 colors=f"{RED}={BLUE}", text="Hi=Yo")
        self.assertEqual(made["slots"]["brand"]["p"]["k"], [0, 0, 1])
        self.assertEqual(made["slots"]["ramp"]["p"]["k"]["k"], [0, 0, 0, 1, 1, 0, 0, 1])
        title = made["slots"]["title"]["p"]["k"][0]["s"]
        self.assertEqual((title["t"], title["fc"]), ("Yo", [0, 0, 1]))
        self.assertEqual((report["texts"], [c["color"] for c in report["colors"]]), (["Yo"], [BLUE]))

    def test_speed_moves_time_remapping_with_the_frames(self):
        scene = {"ty": 0, "ks": {}, "ip": 0, "op": 120, "st": 0, "refId": "inner",
                 "tm": {"a": 1, "k": [{"t": 0, "s": [0]}, {"t": 120, "s": [2.0]}]}}
        lottie = _lottie(scene, fr=60, op=120, assets=[{"id": "inner", "fr": 60, "layers": []}])
        for name in ("in.tgs", "in.json"):
            made, _ = self.edit(json.loads(json.dumps(lottie)), name, speed=2.0)
            self.assertEqual([key["s"] for key in made["layers"][0]["tm"]["k"]], [[0], [1]], name)
            self.assertEqual(made["assets"][0]["fr"], made["fr"], name)

    def test_the_report_is_about_the_animation_the_package_opens_with(self):
        path = os.path.join(self.tmp, "two.lottie")
        with zipfile.ZipFile(path, "w") as package:
            package.writestr("manifest.json", json.dumps(
                {"version": "1", "activeAnimationId": "main", "animations": [{"id": "other"}, {"id": "main"}]}))
            package.writestr("animations/other.json", json.dumps(_lottie(w=999, op=50)))
            package.writestr("animations/main.json", json.dumps(_lottie(_shapes(_fill([1, 0, 0])))))
            package.writestr("themes/dark.json", "{}")
        report = self.edit(path)[1]
        self.assertEqual((report["width"], report["seconds"]), (100, 2.0))
        self.assertIn("themes", report["warnings"][0])

    def test_only_new_letters_of_changed_words_need_shapes(self):
        glyphs = [{"ch": c, "fFamily": "Sans", "style": "Regular"} for c in "Hi"]
        lottie = _lottie(_words("Hi"), {**_words("Zed"), "hd": True}, chars=glyphs,
                         fonts={"list": [{"fName": "Sans", "fFamily": "Sans", "fStyle": "Regular"}]})
        self.assertEqual(self.edit(lottie, text="Hi=iH")[0]["layers"][0]["t"]["d"]["k"][0]["s"]["t"], "iH")

    def test_words_can_change_places(self):
        made, _ = self.edit(_lottie(_words("Yes or No")), text="Yes=No; No=Yes")
        self.assertEqual(made["layers"][0]["t"]["d"]["k"][0]["s"]["t"], "No or Yes")

    def test_colours_written_from_0_to_255_stay_the_colour_asked_for(self):
        made, _ = self.edit(_lottie(_shapes(_fill([128, 128, 128, 255]), _fill([1.0000001, 0, 0]))),
                            colors=f"#808080=#010101, {RED}={BLUE}")
        grey, red = made["layers"][0]["shapes"][0]["it"]
        self.assertEqual(grey["c"]["k"], [0.0039, 0.0039, 0.0039, 1])
        self.assertEqual(red["c"]["k"], [0, 0, 1])

    def test_layer_styles_are_recoloured(self):
        layer = _shapes()
        layer["sy"] = [{"ty": 0, "c": _still([1, 0, 0])}]
        self.assertEqual(self.edit(_lottie(layer), colors=f"{RED}={BLUE}")[0]["layers"][0]["sy"][0]["c"]["k"], [0, 0, 1])

    def test_refuses_a_package_that_unpacks_to_far_too_much(self):
        path = os.path.join(self.tmp, "bomb.lottie")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
            package.writestr("manifest.json", json.dumps({"version": "1", "animations": [{"id": "a"}]}))
            package.writestr("animations/a.json", json.dumps(_lottie()))
            with package.open("images/junk.bin", "w") as junk:
                for _ in range(300):
                    junk.write(bytes(1024 * 1024))
        self.assertEqual(self.edit(path)[0], "animation.too-large")

    def test_warns_when_a_slower_sticker_is_too_long_for_telegram(self):
        made = self.edit(_lottie(fr=60, op=120, tgs=1), "in.tgs", speed=0.25)[1]
        self.assertIn("3 seconds", made["warnings"][0])

if __name__ == "__main__":
    unittest.main()
