"""Provider tests for psd-tools. They run in the tool's own environment, on PSD files built here."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import BlendMode, Tag
from psd_tools.psd.base import EmptyElement
from psd_tools.psd.descriptor import Bool, Descriptor, DescriptorBlock2, Double, Enumerated, UnitFloat
from psd_tools.psd.tagged_blocks import TaggedBlock
from psd_tools.terminology import Unit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
LAYERED = os.path.join(ROOT, "conformance", "fixtures", "layered")
RED, GREEN, BLUE = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)


class ExportLayersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):        # one process answers every request, as in a real run
        cls.tool = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tool.stdin.close()
        cls.tool.wait(30)
        cls.tool.stdout.close()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def design(self, mode="RGB", size=(60, 40)):
        return PSDImage.new(mode, size)

    def add(self, parent, name, color, box, **options):
        left, top, right, bottom = box
        return parent.create_pixel_layer(Image.new("RGBA", (right - left, bottom - top), color), name=name,
                                         left=left, top=top, **options)

    def call(self, source, **settings):
        if not isinstance(source, str):
            path = os.path.join(self.tmp, "design.psd")
            source.save(path)
            source = path
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.layers.export@1", "settings": settings,
            "inputs": {"layered": {"path": source}}, "output_dir": self.tmp}}
        self.tool.stdin.write(json.dumps(request) + "\n")
        self.tool.stdin.flush()
        return json.loads(self.tool.stdout.readline())

    def export(self, source, **settings):
        reply = self.call(source, **settings)
        self.assertNotIn("error", reply)
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        report = json.loads(files.pop("layers.json"))
        self.assertEqual(sorted(files), sorted(entry["file"] for entry in report["layers"]))
        return {name: Image.open(io.BytesIO(data)) for name, data in files.items()}, report

    def test_each_layer_is_trimmed_and_placed(self):
        psd = self.design()
        self.add(psd, "Back", BLUE, (0, 0, 60, 40))
        self.add(psd, "Logo", RED, (10, 5, 30, 20))
        pictures, report = self.export(psd)
        self.assertEqual([entry["name"] for entry in report["layers"]], ["Logo", "Back"])     # top of the stack first
        self.assertEqual(pictures["Logo.png"].size, (20, 15))
        self.assertEqual(pictures["Logo.png"].getpixel((0, 0)), RED)
        logo = report["layers"][0]
        self.assertEqual([logo[key] for key in ("x", "y", "width", "height")], [10, 5, 20, 15])
        self.assertEqual(report["canvas"], {"width": 60, "height": 40})

    def test_empty_edges_are_trimmed_off(self):
        psd = self.design()
        art = Image.new("RGBA", (40, 30))
        art.paste(RED, (8, 6, 18, 16))
        psd.create_pixel_layer(art, name="Dot", left=4, top=2)
        pictures, report = self.export(psd)
        self.assertEqual(pictures["Dot.png"].size, (10, 10))
        self.assertEqual((report["layers"][0]["x"], report["layers"][0]["y"]), (12, 8))

    def test_canvas_size_keeps_the_place(self):
        psd = self.design()
        self.add(psd, "Logo", RED, (10, 5, 30, 20))
        pictures, report = self.export(psd, size="canvas")
        self.assertEqual(pictures["Logo.png"].size, (60, 40))
        self.assertEqual(pictures["Logo.png"].getbbox(), (10, 5, 30, 20))
        self.assertEqual((report["layers"][0]["x"], report["layers"][0]["y"]), (0, 0))

    def test_groups_become_folders_or_one_picture(self):
        psd = self.design()
        group = psd.create_group(name="Button")
        self.add(group, "Plate", BLUE, (10, 10, 50, 30))
        self.add(group, "Label", RED, (20, 15, 40, 25))
        pictures, report = self.export(psd)
        self.assertEqual(sorted(pictures), ["Button/Label.png", "Button/Plate.png"])
        self.assertEqual(report["layers"][0]["groups"], ["Button"])
        pictures, _ = self.export(psd, groups="merged")
        self.assertEqual(list(pictures), ["Button.png"])
        self.assertEqual(pictures["Button.png"].size, (40, 20))
        self.assertEqual(pictures["Button.png"].getpixel((0, 0)), BLUE)
        self.assertEqual(pictures["Button.png"].getpixel((15, 10)), RED)

    def test_hidden_layers_are_left_out_unless_asked_for(self):
        psd = self.design()
        self.add(psd, "On", RED, (0, 0, 10, 10))
        self.add(psd, "Off", BLUE, (0, 0, 10, 10)).visible = False
        group = psd.create_group(name="Old")
        self.add(group, "Draft", GREEN, (0, 0, 10, 10))
        group.visible = False
        pictures, report = self.export(psd)
        self.assertEqual(list(pictures), ["On.png"])
        self.assertEqual([entry["name"] for entry in report["skipped"]], ["Old", "Off"])
        pictures, report = self.export(psd, hidden=True)
        self.assertEqual(sorted(pictures), ["Off.png", "Old/Draft.png", "On.png"])
        self.assertEqual(pictures["Old/Draft.png"].getpixel((5, 5)), GREEN)
        self.assertEqual([entry["visible"] for entry in report["layers"]], [False, False, True])
        pictures, _ = self.export(psd, hidden=True, groups="merged")
        self.assertEqual(pictures["Old.png"].getpixel((5, 5)), GREEN)

    def test_a_layer_switched_off_in_a_merged_group_stays_out_of_it(self):
        psd = self.design()
        group = psd.create_group(name="Card")
        self.add(group, "Plate", BLUE, (0, 0, 20, 20))
        self.add(group, "Note", RED, (0, 0, 20, 20)).visible = False
        pictures, _ = self.export(psd, groups="merged", hidden=True)
        self.assertEqual(pictures["Card.png"].getpixel((10, 10)), BLUE)

    def test_mask_and_opacity_are_applied(self):
        psd = self.design()
        layer = self.add(psd, "Half", RED, (0, 0, 20, 20), opacity=128)
        mask = Image.new("L", (20, 20), 0)
        mask.paste(255, (0, 0, 10, 20))
        if layer.has_mask():
            layer.remove_mask()
        layer.create_mask(mask, top=0, left=0)
        pictures, report = self.export(psd)
        self.assertEqual(pictures["Half.png"].size, (10, 20))
        self.assertEqual(pictures["Half.png"].getpixel((5, 5)), (255, 0, 0, 128))
        self.assertEqual(report["layers"][0]["opacity"], 0.502)

    def test_a_clipped_layer_is_cut_to_the_layer_below(self):
        psd = self.design()
        self.add(psd, "Shape", BLUE, (10, 10, 30, 30))
        self.add(psd, "Photo", RED, (0, 0, 60, 40)).clipping = True
        pictures, report = self.export(psd)
        self.assertEqual(pictures["Photo.png"].size, (20, 20))
        self.assertEqual(pictures["Photo.png"].getpixel((5, 5)), RED)
        self.assertEqual(pictures["Shape.png"].getpixel((5, 5)), BLUE)         # without the photo clipped to it
        self.assertEqual((report["layers"][0]["x"], report["layers"][0]["y"]), (10, 10))

    def test_a_blend_mode_is_named_and_the_layer_keeps_its_colour(self):
        psd = self.design()
        self.add(psd, "Back", BLUE, (0, 0, 60, 40))
        self.add(psd, "Shade", RED, (0, 0, 10, 10), blend_mode=BlendMode.LINEAR_BURN)
        pictures, report = self.export(psd)
        self.assertEqual(report["layers"][0]["blend_mode"], "linear-burn")
        self.assertEqual(pictures["Shade.png"].getpixel((5, 5)), RED)

    def test_names_are_safe_and_never_overwrite_each_other(self):
        psd = self.design()
        for name in ("Shadow", "shadow", "icon.png", "a/b: c?", "../up", "CON", " . ", "Größe"):
            self.add(psd, name, RED, (0, 0, 5, 5))
        pictures, report = self.export(psd)
        self.assertEqual({entry["name"]: entry["file"] for entry in report["layers"]}, {
            "Größe": "Größe.png", " . ": "layer.png", "CON": "_CON.png", "../up": "_up.png", "a/b: c?": "a_b_ c_.png",
            "icon.png": "icon.png", "shadow": "shadow.png", "Shadow": "Shadow-2.png"})
        self.assertEqual(len(pictures), 8)

    def effect(self, kind, **settings):
        effect = Descriptor(classID=kind)
        black = Descriptor(classID=b"RGBC")
        for channel in (b"Rd  ", b"Grn ", b"Bl  "):
            black[channel] = Double(0.0)
        effect[b"enab"] = effect[b"present"] = Bool(True)
        effect[b"Md  "], effect[b"Clr "] = Enumerated(typeID=b"BlnM", enum=b"Nrml"), black
        effect[b"Opct"] = UnitFloat(value=100.0, unit=Unit.Percent)
        for key, (value, unit) in settings.items():
            effect[key.encode()] = UnitFloat(value=value, unit=unit)
        return effect

    def test_a_shadow_is_kept_and_an_effect_that_cannot_be_drawn_is_reported(self):
        psd = self.design()
        layer = self.add(psd, "Badge", RED, (10, 10, 30, 30))
        block = DescriptorBlock2(classID=b"null", version=0)
        block[b"Scl "], block[b"masterFXSwitch"] = UnitFloat(value=100.0, unit=Unit.Percent), Bool(True)
        block[b"DrSh"] = self.effect(b"DrSh", lagl=(180.0, Unit.Angle), Dstn=(10.0, Unit.Pixels), blur=(0.0, Unit.Pixels))
        block[b"IrGl"] = self.effect(b"IrGl")
        key = Tag.OBJECT_BASED_EFFECTS_LAYER_INFO
        layer.tagged_blocks[key] = TaggedBlock(key=key, data=block)
        pictures, report = self.export(psd)
        self.assertEqual(pictures["Badge.png"].size, (30, 20))              # the shadow falls 10 pixels to the right
        self.assertEqual(pictures["Badge.png"].getpixel((25, 10)), (0, 0, 0, 255))
        self.assertEqual(pictures["Badge.png"].getpixel((5, 10)), RED)
        self.assertEqual(report["layers"][0]["effects_not_drawn"], ["inner glow"])

    def test_an_adjustment_layer_is_reported_and_changes_nothing(self):
        psd = self.design()
        self.add(psd, "Photo", RED, (0, 0, 60, 40))
        invert = self.add(psd, "Negative", (0, 0, 0, 0), (0, 0, 1, 1))
        invert.tagged_blocks[Tag.INVERT] = TaggedBlock(key=Tag.INVERT, data=EmptyElement())
        pictures, report = self.export(psd)
        self.assertEqual(list(pictures), ["Photo.png"])
        self.assertEqual(pictures["Photo.png"].getpixel((5, 5)), RED)
        self.assertEqual(report["skipped"][0]["name"], "Negative")
        self.assertIn("colours of the layers below", report["skipped"][0]["reason"])

    def test_an_empty_layer_is_reported_and_not_saved(self):
        psd = self.design()
        self.add(psd, "Logo", RED, (0, 0, 5, 5))
        self.add(psd, "Blank", (0, 0, 0, 0), (0, 0, 5, 5))
        pictures, report = self.export(psd)
        self.assertEqual(list(pictures), ["Logo.png"])
        self.assertEqual(report["skipped"], [{"name": "Blank", "groups": [], "reason": "nothing to see on it"}])

    def test_a_print_design_in_cmyk_keeps_its_transparency(self):
        psd = self.design("CMYK")
        art = Image.new("RGBA", (20, 20), RED)
        art.paste((0, 0, 0, 0), (0, 0, 10, 10))
        psd.create_pixel_layer(art, name="Ink")
        pictures, _ = self.export(psd)
        self.assertEqual(pictures["Ink.png"].mode, "RGBA")
        self.assertEqual(pictures["Ink.png"].getpixel((5, 5))[3], 0)
        red, green, blue, alpha = pictures["Ink.png"].getpixel((15, 15))
        self.assertEqual(alpha, 255)
        self.assertGreater(red, 200)
        self.assertLess(max(green, blue), 60)

    def test_a_drawing_app_file_stacks_back_into_the_design(self):
        source = os.path.join(LAYERED, "character.psd")
        pictures, report = self.export(source)
        self.assertGreater(len(pictures), 5)
        canvas = Image.new("RGBA", (report["canvas"]["width"], report["canvas"]["height"]))
        for entry in reversed(report["layers"]):
            layer = Image.new("RGBA", canvas.size)
            layer.paste(pictures[entry["file"]], (entry["x"], entry["y"]))
            canvas = Image.alpha_composite(canvas, layer)
        whole = PSDImage.open(source).composite(force=True).convert("RGBA")
        flat = [Image.alpha_composite(Image.new("RGBA", canvas.size, (255, 255, 255, 255)), image).convert("RGB").tobytes()
                for image in (canvas, whole)]
        self.assertLessEqual(max(abs(a - b) for a, b in zip(*flat)), 3)

    def test_the_same_file_gives_the_same_archive(self):
        source = os.path.join(LAYERED, "character.psd")
        archives = []
        for _ in range(2):
            with open(self.call(source)["result"]["outputs"]["archive"]["path"], "rb") as f:
                archives.append(f.read())
        self.assertEqual(*archives)

    def test_files_without_layers_are_refused_with_a_way_out(self):
        flat = PSDImage.frompil(Image.new("RGB", (10, 10), "red"))
        self.assertEqual(self.call(flat)["error"]["data"]["code"], "image.no-layers")
        illustrator = self.call(os.path.join(LAYERED, "character.ai"))["error"]["data"]
        self.assertEqual(illustrator["code"], "image.not-a-psd")
        self.assertIn("image.layers.to-psd", illustrator["fix"])
        psd = self.design()
        self.add(psd, "Off", RED, (0, 0, 5, 5)).visible = False
        self.assertEqual(self.call(psd)["error"]["data"]["code"], "image.no-visible-layers")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_resize_set import ResizeSetTests  # noqa: E402,F401


if __name__ == "__main__":
    unittest.main()
