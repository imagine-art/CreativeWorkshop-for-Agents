"""Palette files of design apps. The files to read are built here byte by byte, as their formats are published.

    .cw/envs/coloraide/bin/python -I providers/coloraide/tests/test_palettes.py
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import adapter  # noqa: E402

# One colour as Illustrator CS3 saved it, from the format description: 6 % magenta and 100 % yellow, a global colour.
ILLUSTRATOR = bytes.fromhex("0001 0000003c 0012 0043003d00300020004d003d003600200059003d0031003000300020004b003d00300000"
                            "434d594b 00000000 3d75c290 3f800000 00000000 0000")


def ase(*blocks, count=None):
    return b"ASEF\0\1\0\0" + struct.pack(">I", len(blocks) if count is None else count) + b"".join(blocks)


def ase_block(kind, name=None, rest=b""):
    body = b"" if name is None else struct.pack(">H", len(name) + 1) + name.encode("utf-16-be") + b"\0\0" + rest
    return struct.pack(">HI", kind, len(body)) + body


def ase_color(name, model, *values, kind=2):
    return ase_block(1, name, model + struct.pack(f">{len(values)}f", *values) + struct.pack(">H", kind))


def aco(*colors, versions=(1, 2)):
    data = b""
    for version in versions:
        data += struct.pack(">HH", version, len(colors))
        for name, space, *values in colors:
            data += struct.pack(">H", space) + b"".join(struct.pack(">h" if value < 0 else ">H", value) for value in values)
            if version == 2:
                data += struct.pack(">I", len(name) + 1) + name.encode("utf-16-be") + b"\0\0"
    return data


class PaletteTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="{brand} #1 ")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def convert(self, content, ending, to="palette", prefix="color"):
        """The new file, or for JSON its colours, and the report."""
        path = content
        if ending:
            path = os.path.join(self.dir, f"in.{ending}")
            with open(path, "wb") as f:
                f.write(content if isinstance(content, bytes) else content.encode())
        outputs = adapter.invoke({"capability": "color.palette.convert-format@1", "inputs": {"palette": {"path": path}},
                                  "settings": {"format": to, "prefix": prefix}, "output_dir": tempfile.mkdtemp(dir=self.dir)})["outputs"]
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        made = outputs["palette"]
        self.assertEqual((made["format"], os.path.splitext(made["path"])[1]), (to, f".{to}"))
        with open(made["path"], "rb") as f:
            data = f.read()
        if to == "palette":
            payload = json.loads(data)
            self.assertEqual(payload["count"], len(payload["colors"]))
            return payload["colors"], report
        return data, report

    def json(self, *colors):
        return json.dumps({"colors": list(colors)})

    # ------------------------------------------------------------ reading

    def test_reads_what_illustrator_wrote(self):
        colors, report = self.convert(ase(ase_block(0xC001, "Affiche russe 2"), ILLUSTRATOR, ase_block(0xC002)), "ase")
        self.assertEqual(colors, [{"hex": "#fff000", "rgb": [255, 240, 0], "name": "C=0 M=6 Y=100 K=0",
                                   "group": "Affiche russe 2", "kind": "global", "cmyk": [0, 6, 100, 0]}])
        self.assertEqual(report, {"from": "ase", "to": "palette", "count": 1, "groups": 1, "not_kept": {}, "not_read": []})

    def test_writes_the_same_bytes_as_illustrator(self):
        source = ase(ase_block(0xC001, "Affiche russe 2"), ILLUSTRATOR, ase_block(0xC002))
        made = self.convert(source, "ase", "ase")[0]
        self.assertEqual(made.replace(struct.pack(">f", 0.06), bytes.fromhex("3d75c290")), source)      # Illustrator rounds the last bit up

    def test_every_kind_of_colour_in_ase(self):
        colors, _ = self.convert(ase(ase_color("a", b"RGB ", 1, 0.4, 0), ase_color("b", b"LAB ", 0.5, 0, 0), ase_color("c", b"Gray", 0.25),
                                     ase_color("d", b"CMYK", 0, 1, 1, 0, kind=1)), "ase")
        self.assertEqual([c["hex"] for c in colors], ["#ff6600", "#777777", "#404040", "#ff0000"])
        self.assertEqual((colors[1]["lab"], colors[2]["gray"], colors[3]["cmyk"], colors[3]["kind"]), ([50, 0, 0], 25, [0, 100, 100, 0], "spot"))

    def test_colours_outside_groups_and_groups_without_an_end(self):
        red = ase_color("r", b"RGB ", 1, 0, 0)
        colors, _ = self.convert(ase(red, ase_block(0xC001, "One"), red, ase_block(0xC002), red, ase_block(0xC001, "Two"), red, count=8), "ase")
        self.assertEqual([c.get("group") for c in colors], [None, "One", None, "Two"])

    def test_every_kind_of_colour_in_aco(self):
        colors, report = self.convert(aco(("Red", 0, 65535, 0, 0, 0), ("Hue", 1, 21845, 65535, 65535, 0), ("Cyan", 2, 0, 65535, 65535, 65535),
                                          ("Lab", 7, 5000, -2000, 3000, 0), ("Grey", 8, 2500, 0, 0, 0)), "aco")
        self.assertEqual([c["name"] for c in colors], ["Red", "Hue", "Cyan", "Lab", "Grey"])
        self.assertEqual([c["hex"] for c in colors[:3]] + [colors[4]["hex"]], ["#ff0000", "#00ff00", "#00ffff", "#404040"])
        self.assertEqual((colors[2]["cmyk"], colors[3]["lab"], colors[4]["gray"]), ([100, 0, 0, 0], [50, -20, 30], 25))

    def test_aco_with_only_its_first_or_second_part(self):
        red = ("Red", 0, 65535, 0, 0, 0)
        self.assertEqual(self.convert(aco(red, versions=(1,)), "aco")[0], [{"hex": "#ff0000", "rgb": [255, 0, 0]}])
        self.assertEqual(self.convert(aco(red, versions=(2,)), "aco")[0], [{"hex": "#ff0000", "rgb": [255, 0, 0], "name": "Red"}])

    def test_ink_books_are_named_and_never_guessed(self):
        """What Photoshop saves for them is not public."""
        ink = ("Orange 021 C", 3, 21, 0, 0, 0)
        colors, report = self.convert(aco(("Red", 0, 65535, 0, 0, 0), ink), "aco")
        self.assertEqual(([c["name"] for c in colors], report["not_read"]), (["Red"], ["Orange 021 C (Pantone)"]))
        with self.assertRaisesRegex(ValueError, "Orange 021 C"):
            self.convert(aco(ink), "aco")

    def test_gpl_with_and_without_transparency(self):
        colors, _ = self.convert("GIMP Palette\r\nName: x\r\nColumns: 4\r\n# note\r\n255 102   0\tFire red\r\n  0   0   0\r\n", "gpl")
        self.assertEqual(colors, [{"hex": "#ff6600", "rgb": [255, 102, 0], "name": "Fire red"}, {"hex": "#000000", "rgb": [0, 0, 0]}])
        colors, _ = self.convert("GIMP Palette\nChannels: RGBA\n#\n255 0 0 51 Glass\n0 0 0 255 Ink\n", "gpl")
        self.assertEqual(colors, [{"hex": "#ff0000", "rgb": [255, 0, 0], "name": "Glass", "alpha": 0.2}, {"hex": "#000000", "rgb": [0, 0, 0], "name": "Ink"}])

    def test_css_variables(self):
        colors, report = self.convert("""
            :root { --red: #F00; --gap: 4px; --half: rgb(0 0 255 / 50%); /* --old: #123456; */ --link: var(--red);
                    --spare: var(--none, teal); --round: var(--round2); --round2: var(--round); --font: "a; --no: red";
                    --deep: oklch(62.8% 0.2577 29.23) !important; --Émeraude: seagreen }
            .dark { --red: #900; --gap: 8px; color: #fff; --half: rgb(0 0 255 / 50%) }""", "css")
        self.assertEqual({c["name"]: c["hex"] for c in colors}, {"red": "#ff0000", "half": "#0000ff", "link": "#ff0000", "spare": "#008080",
                                                                 "deep": "#ff0000", "Émeraude": "#2e8b57"})
        self.assertEqual((colors[1]["alpha"], report["not_read"]), (0.5, ["another value of --red"]))

    def test_css_themes_that_keep_only_the_numbers_of_a_colour(self):
        # shadcn/ui and Tailwind write a colour without its function, so that the page can add an opacity
        colors, report = self.convert("""
            :root { --background: 0 0% 100%; --primary: 222.2 47.4% 11.2%; --ring: 215 20.2% 65.1% / 0.5; --radius: 0.5rem;
                    --brand: 37 99 235; --fill: 0.7 0.1 200; --color-link: 255 115 179; --link: var(--primary); --tint: var(--brand);
                    --grid: 1 2 3; --shadow: 0 1px 3px; --color-steps: 100 400 900; --turn: 50% 50% 0 }
            .dark { --background: 222 84% 4.9%; }
            a { color: rgb(var(--brand) / 0.5); fill: oklch( var(--fill) ); }""", "css")
        self.assertEqual({c["name"]: c["hex"] for c in colors}, {
            "background": "#ffffff", "primary": "#0f172a", "ring": "#94a3b8", "brand": "#2563eb", "fill": "#40b1b7",
            "color-link": "#ff73b3", "link": "#0f172a", "tint": "#2563eb"})
        self.assertEqual(colors[2]["alpha"], 0.5)
        self.assertEqual(report["not_read"], ["another value of --background"])

    def test_css_distances_are_no_colours(self):
        def read(css):
            colors, report = self.convert(css, "css")
            return {c["name"]: c["hex"] for c in colors}, report["not_read"]

        self.assertEqual(read(":root { --card-padding: 0 5% 10%; --brand: #abc }"), ({"brand": "#aabbcc"}, []))
        # the same numbers, and only the name or the use tells what they are
        self.assertEqual(read(":root { --card-padding: 0 5% 10%; --card: 0 5% 10%; --inner: 0 5% 10%; --ring: 215 20% 65% } p { padding: var(--inner) }")[0],
                         {"card": "#1b1818", "ring": "#94a3b8"})
        self.assertEqual(read(":root { --card: 0 5% 10%; } p { color: hsl(var(--card)) }")[0], {"card": "#1b1818"})
        self.assertEqual(read(":root { --gap-color: 0 0% 100% }")[0], {"gap-color": "#ffffff"})
        # a first number that is not 0 can only be a hue, whatever the name says
        self.assertEqual(read(":root { --space-blue: 222.2 47.4% 11.2%; --brand: #abc }"), ({"space-blue": "#0f172a", "brand": "#aabbcc"}, []))
        self.assertEqual(read(":root { --background: 0 0% 100%; --ring-offset-color: var(--background); --brand: #abc }"),
                         ({"background": "#ffffff", "ring-offset-color": "#ffffff", "brand": "#aabbcc"}, []))
        self.assertEqual(read(":root { --inner: 0 5% 10%; --pad: var(--inner); --ring: 215 20% 65% } p { padding-left: var(--pad) }")[0], {"ring": "#94a3b8"})
        # nothing in the file tells, so the report does
        self.assertEqual(read(":root { --card: 0 5% 10%; --brand: #abc }"), ({"brand": "#aabbcc"}, ["--card: 0 5% 10%"]))

    def test_css_mixes_with_a_colour_without_a_hue(self):
        colors, _ = self.convert(""":root { --a: color-mix(in oklch, oklch(0.6 0.2 260), white); --b: color-mix(in oklch, oklch(0.6 0.2 260), oklch(1 0 0));
            --c: color-mix(in hsl, black, hsl(200 80% 50%)); --d: color-mix(in hsl, hsl(0 0% 0%), hsl(200 80% 50%)) }""", "css")
        self.assertEqual(colors[0]["hex"], "#98bffe")
        self.assertEqual(colors[0]["hex"], colors[1]["hex"])
        self.assertEqual(colors[2]["hex"], colors[3]["hex"])

    def test_css_colours_made_from_others(self):
        colors, report = self.convert("""
            :root { --primary: 222.2 47.4% 11.2%; --solid: hsl(var(--primary)); --soft: hsl(var(--primary) / 0.25);
                    --spare: rgb(var(--none, 0 128 0)); --mix: color-mix(in srgb, red, blue); --thin: color-mix(in srgb, red 30%, blue 20%);
                    --fade: color-mix(in oklab, var(--solid) 40%, transparent); --both: light-dark(#fff, rgb(0 0 0)); --gap: calc(var(--x) * 2);
                    --from: oklch(from var(--solid) l c h); --loop: hsl(var(--loop)); --odd: color-mix(red, blue) }""", "css")
        found = {c["name"]: (c["hex"], c.get("alpha", 1)) for c in colors}
        self.assertEqual(found, {"primary": ("#0f172a", 1), "solid": ("#0f172a", 1), "soft": ("#0f172a", 0.25), "spare": ("#008000", 1),
                                 "mix": ("#800080", 1), "thin": ("#990066", 0.5), "fade": ("#0f172a", 0.4), "both": ("#ffffff", 1)})
        self.assertEqual(report["not_read"], ["--from: oklch(from var(--solid) l c h)", "--loop: hsl(var(--loop))",
                                              "--odd: color-mix(red, blue)"])

    def test_the_content_counts_and_not_the_ending(self):
        self.assertEqual(self.convert("GIMP Palette\n255 0 0\n", "ase")[1]["from"], "gpl")
        self.assertEqual(self.convert(ase(ILLUSTRATOR), "aco")[1]["from"], "ase")

    def test_unusable_files_say_what_is_wrong(self):
        whole, photoshop = ase(ILLUSTRATOR), aco(("Red", 0, 65535, 0, 0, 0))
        for content, ending, message in ((whole[:-9], "ase", "cut off"), (whole[:10], "ase", "cut off"), (photoshop[:-3], "aco", "cut off"),
                                         (photoshop[:9], "aco", "cut off"), (ase(), "ase", "no colours"), ("a { color: red }", "css", "no colours"),
                                         (ase(ase_color("x", b"RGB ", float("nan"), 0, 0)), "ase", "not a number"),
                                         (b"\x90\1\0\0\xe0\xa5\1\0" + bytes(120), "ase", "Aseprite"), ('{"colors": []}', "palette", "non-empty")):
            with self.subTest(ending=ending, message=message), self.assertRaisesRegex(ValueError, message):
                self.convert(content, ending)

    def test_damage_anywhere_is_an_error_or_a_palette_but_never_a_crash(self):
        for whole, ending in ((ase(ase_block(0xC001, "G"), ILLUSTRATOR, ase_block(0xC002)), "ase"), (aco(("Red", 0, 65535, 0, 0, 0), ("B", 7, 5000, 0, 0, 0)), "aco")):
            for at in range(4, len(whole)):
                for data in (whole[:at], whole[:at] + b"\xff" + whole[at + 1:]):
                    try:
                        self.convert(data, ending)
                    except ValueError:
                        pass

    # ------------------------------------------------------------ writing

    MIXED = ({"hex": "#ff6600", "name": "Fire", "group": "Brand"}, {"hex": "#009ee3", "cmyk": [100, 30.4, 0, 11], "name": "Print blue", "kind": "spot", "group": "Brand"},
             {"hex": "#777777", "lab": [50, 0, 0], "name": "Émeraude 🎨"}, {"hex": "#404040", "gray": 25, "name": "Fire", "group": "Greys"}, {"hex": "#00ff0080"})

    def test_adobe_files_bring_everything_back(self):
        mixed = [dict(c) for c in self.MIXED]
        mixed[1]["hex"] = adapter.palettes.entry_of(cmyk=mixed[1]["cmyk"])["hex"]
        data, report = self.convert(self.json(*mixed), "palette", "ase")
        colors, _ = self.convert(data, "ase")
        for before, after in zip(mixed, colors, strict=True):
            for key in ("name", "group", "kind", "cmyk", "lab", "gray"):
                if key != "name" or key in before:
                    self.assertEqual(after.get(key), before.get(key))
            self.assertEqual(after["hex"], before["hex"][:7])
        self.assertEqual(report["not_kept"], {"transparency": 1})

        data, report = self.convert(self.json(*mixed), "palette", "aco")
        colors, _ = self.convert(data, "aco")
        self.assertEqual([c["hex"] for c in colors], [c["hex"][:7] for c in mixed])
        self.assertEqual([c["name"] for c in colors[:4]], [c["name"] for c in mixed[:4]])
        self.assertEqual((colors[2]["lab"], colors[3]["gray"]), ([50, 0, 0], 25))
        for before, after in zip(mixed[1]["cmyk"], colors[1]["cmyk"]):
            self.assertAlmostEqual(before, after, delta=0.001)
        self.assertEqual(report["not_kept"], {"groups": 3, "transparency": 1, "spot_or_global": 1})

    def test_photoshop_gets_both_parts_of_an_aco_file(self):
        data, _ = self.convert(self.json({"hex": "#ff0000", "name": "Red"}), "palette", "aco")
        self.assertEqual(data, aco(("Red", 0, 65535, 0, 0, 0)))

    def test_all_24_bit_steps_come_back_exactly(self):
        greys = [{"hex": f"#{n:02x}{255 - n:02x}{n * 7 % 256:02x}"} for n in range(256)]
        for to in ("ase", "aco", "gpl", "css"):
            with self.subTest(to):
                colors, _ = self.convert(self.convert(self.json(*greys), "palette", to)[0], to)
                self.assertEqual([c["hex"] for c in colors], [c["hex"] for c in greys])

    def test_gpl(self):
        data, report = self.convert(self.json({"hex": "#ff6600", "name": "Two\nlines"}, {"hex": "#00000080"}, {"hex": "#ff0000", "cmyk": [0, 100, 100, 0]}), "palette", "gpl")
        self.assertEqual(data.decode(), "GIMP Palette\nName: in\nColumns: 0\n#\n255 102   0\tTwo lines\n  0   0   0\t#000000\n255   0   0\t#ff0000\n")
        self.assertEqual(report["not_kept"], {"print_colours_now_rgb": 1, "transparency": 1})

    def test_css_names_are_valid_and_different(self):
        colors = [{"hex": "#ff6600", "name": "Fire Red!", "group": "Brand */ x"}, {"hex": "#ff0000", "name": "fire red", "group": "Brand */ x"},
                  {"hex": "#00ff0080"}, {"hex": "#0000ff", "name": "color blue"}, {"hex": "#111111", "name": "500"}, {"hex": "#222222", "name": "🎨"}, {"hex": "#333333", "name": "Émeraude"}]
        data, _ = self.convert(self.json(*colors), "palette", "css")
        self.assertEqual(data.decode(), """:root {
  /* Brand * / x */
  --color-brand-x-fire-red: #ff6600;
  --color-brand-x-fire-red-2: #ff0000;
  --color-3: #00ff0080;
  --color-blue: #0000ff;
  --color-500: #111111;
  --color-6: #222222;
  --color-émeraude: #333333;
}
""")
        data, _ = self.convert(self.json({"hex": "#111111", "name": "Ink"}, {"hex": "#222222", "name": "500"}), "palette", "css", prefix="")
        self.assertIn("  --ink: #111111;\n  --color-500: #222222;\n", data.decode())

    def test_css_read_and_written_again_stays_the_same(self):
        first, _ = self.convert(self.json(*self.MIXED), "palette", "css")
        self.assertEqual([line for line in first.decode().splitlines() if "/*" not in line], self.convert(first, "css", "css")[0].decode().splitlines())

    def test_a_changed_hex_code_wins_over_old_print_numbers(self):
        colors, _ = self.convert(self.json({"hex": "#123456", "cmyk": [0, 100, 100, 0]}, {"hex": "#FF0000", "cmyk": [0, 100, 100, 0]}, {"hex": "#ff0000", "cmyk": "x"}), "palette")
        self.assertEqual([c.get("cmyk") for c in colors], [None, [0, 100, 100, 0], None])

    def test_the_report_counts_colours_brighter_than_a_screen_shows(self):
        vivid = aco(("Vivid", 7, 6000, -12000, 6000, 0))
        for to, kept in (("aco", True), ("ase", True), ("gpl", False), ("css", False)):
            self.assertEqual("brighter_than_a_screen_shows" not in self.convert(vivid, "aco", to)[1]["not_kept"], kept, to)

    def test_the_other_palette_utilities_open_these_files_too(self):
        path = os.path.join(self.dir, "brand.ase")
        with open(path, "wb") as f:
            f.write(ase(ILLUSTRATOR))
        made = adapter.invoke({"capability": "color.palette.export-tokens@1", "inputs": {"palette": {"path": path}},
                               "settings": {"prefix": "color"}, "output_dir": self.dir})["outputs"]["tokens"]["path"]
        with open(made, encoding="utf-8") as f:
            token = json.load(f)["color-1"]
        self.assertEqual((token["$value"]["hex"], token["$description"]), ("#fff000", "C=0 M=6 Y=100 K=0"))


if __name__ == "__main__":
    unittest.main()
