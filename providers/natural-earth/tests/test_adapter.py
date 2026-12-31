"""Provider tests for maps, run inside the tool's own environment.

    .cw/envs/natural-earth/bin/python -I providers/natural-earth/tests/test_adapter.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import draw  # noqa: E402
import geometry  # noqa: E402
import letters  # noqa: E402
import places  # noqa: E402
from stop import Stop  # noqa: E402

SCORES = os.path.join(ROOT, "conformance", "fixtures", "data", "countries.csv")
SVG = "{http://www.w3.org/2000/svg}"
LAND = draw.THEMES["light"]["land"]


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def draw(self, content, font=None, **settings):
        path = os.path.join(self.folder, "table.csv")
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        result = draw.write(path, font, settings, self.folder)["vector"]
        root = ET.parse(result["path"]).getroot()
        fills = {group.find(SVG + "title").text: group.get("fill") for group in root.iter(SVG + "g") if group.find(SVG + "title") is not None}
        return fills, root, result["props"]

    def stops(self, code, content, **settings):
        with self.assertRaises(Stop) as caught:
            self.draw(content, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception)


class PlaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = places.directory(places.countries())

    def test_names_codes_and_languages(self):
        for code, names in {"FR": "France;FRA;fr;Frankreich;Francia", "PK": "Pakistan;پاکستان;PAK", "CI": "Côte d’Ivoire;Cote d'Ivoire;Ivory Coast", "KR": "South Korea;Korea, Rep.",
                            "KP": "North Korea;Korea, Dem. People's Rep.", "CD": "DR Congo;Congo, Dem. Rep.;Democratic Republic of the Congo", "CG": "Congo, Rep.;Congo",
                            "US": "USA;U.S.;United States", "GB": "UK;Great Britain;United Kingdom", "TR": "Türkiye;TURKEY", "CZ": "Czechia;Czech Republic", "JP": "日本", "IN": "भारत;India",
                            "AU": "AUS;AU;Australia", "NO": "NO;NOR", "IL": "IL", "IS": "IS", "CN": "CN;China", "BA": "Bosnia & Herzegovina", "NE": "Niger", "NG": "Nigeria"}.items():
            for name in names.split(";"):
                with self.subTest(name):
                    self.assertEqual(self.names[places.plain(name)].code, code)

    def test_every_country_keeps_its_english_name(self):
        for place in places.countries():
            with self.subTest(place.name):
                self.assertIs(self.names[places.plain(place.names[0][3])], place)

    def test_states(self):
        names = places.directory([place for place in places.states() if place.country == "US"])
        self.assertEqual([names[places.plain(name)].code for name in ("CA", "texas", "US-NY", "Washington", "DC")], ["US-CA", "US-TX", "US-NY", "US-WA", "US-DC"])


class GeometryTests(unittest.TestCase):
    def test_areas_stay_true(self):
        """One square degree at the equator and at 60 north differ by half on the earth, so also on the map."""
        for project in (geometry.world, geometry.around(20, 30), geometry._cone(10, 30, 20, 60)):
            sizes = []
            for south in (0, 60):
                ring = [(x / 10, south + y / 10) for x, y in [(i, 0) for i in range(10)] + [(10, i) for i in range(10)] + [(10 - i, 10) for i in range(10)] + [(0, 10 - i) for i in range(10)]]
                sizes.append(geometry.area([project(*point) for point in ring]))
            self.assertAlmostEqual(sizes[1] / sizes[0], 0.4924, delta=0.005)

    def test_clip(self):
        square = [(-50, -50), (50, -50), (50, 50), (-50, 50)]
        self.assertAlmostEqual(geometry.area(geometry.clip(square, 100, 100, 0)), 2500)
        self.assertEqual(geometry.clip([(200, 200), (300, 200), (300, 300)], 100, 100), [])


class MapTests(Files):
    def test_numbers_run_from_light_to_dark(self):
        fills, root, props = self.draw("country,score\nFrance,10\nGermany,20\nSpain,30\nItaly,40\nPoland,50\nSweden,60\nNorway,70\nIreland,80\n")
        self.assertEqual([props["region"], props["places"], props["width"]], ["europe", 8, 1200])
        self.assertEqual(int(root.get("height")), props["height"])
        light = [sum(int(fills[name][i:i + 2], 16) for i in (1, 3, 5)) for name in ("France: 10", "Poland: 50", "Ireland: 80")]
        self.assertEqual(light, sorted(light, reverse=True))
        self.assertEqual(len(set(light)), 3)
        self.assertEqual(fills["Ukraine"], LAND)
        self.assertFalse(list(root.iter(SVG + "text")))
        self.assertNotIn("nan", ET.tostring(root, encoding="unicode").lower().replace("nance", ""))

    def test_the_smallest_map_with_all_places(self):
        for region, names in {"world": "France,Brazil", "europe": "France,Turkey,Russia", "africa": "Kenya,Nigeria", "south-asia": "India,Pakistan", "middle-east": "Iraq,Egypt",
                              "oceania": "Fiji,Australia", "asia": "Japan,Iran", "south-america": "Peru", "north-america": "Mexico,Canada", "southeast-asia": "Vietnam,Indonesia"}.items():
            with self.subTest(region):
                self.assertEqual(self.draw(names.replace(",", "\n"))[2]["region"], region)

    def test_states(self):
        self.assertEqual(self.draw("state,x\nCA,1\nTX,2\nNY,3\nAK,4\nHI,5")[2]["region"], "usa")
        for region, name in {"canada": "Ontario", "brazil": "Bahia", "india": "Kerala", "china": "Sichuan", "australia": "Queensland", "indonesia": "Bali", "russia": "Tatarstan", "south-africa": "Limpopo"}.items():
            with self.subTest(region):
                self.assertEqual(self.draw(name, region=region)[2]["places"], 1)

    def test_names_alone_and_words(self):
        fills, _, props = self.draw("Pakistan\nJapan\nSingapore\n", colors="#e11d48")
        self.assertEqual([props["places"], fills["Pakistan"], fills["Singapore"], fills["India"]], [3, "#e11d48", "#e11d48", LAND])
        fills = self.draw("country,language\nBrazil,Portuguese\nPeru,Spanish\nChile,Spanish\n")[0]
        self.assertEqual(fills["Peru: Spanish"], fills["Chile: Spanish"])
        self.assertNotEqual(fills["Peru: Spanish"], fills["Brazil: Portuguese"])
        self.stops("map.many-kinds", "France,a\nSpain,b\nItaly,c", colors="#111,#222")

    def test_small_places_are_dots(self):
        root = self.draw("Singapore\nBrazil\nMalta")[1]
        self.assertEqual(len(list(root.iter(SVG + "circle"))), 2)

    def test_the_way_tables_are_written(self):
        fills = self.draw("Land;Umsatz\nDeutschland;1.234,50 €\nFrankreich;20,25 €\n")[0]
        self.assertIn("Germany: €1,234", " ".join(fills))
        fills = self.draw('"Country Name","Country Code","2022"\n"Korea, Rep.",KOR,51672569\n"Japan",JPN,125124989\n')[0]
        self.assertIn("South Korea: 51.7M", fills)
        self.assertEqual(self.draw("x,country\n5,France\n6,Spain\n")[2]["places"], 2)
        self.assertIn("Spain: 9", self.draw("country,a,b\nFrance,1,8\nSpain,2,9\n", column="B")[0])
        self.assertIn("a, b", self._fix("country,a,b\nFrance,1,8\n", column="c"))

    def _fix(self, content, **settings):
        with self.assertRaises(Stop) as caught:
            self.draw(content, **settings)
        return caught.exception.fix

    def test_below_and_above_zero(self):
        fills = self.draw("France,-9\nSpain,-5\nItaly,-1\nPoland,1\nSweden,5\nGreece,9\nNorway,8\n")[0]
        red, blue = (tuple(int(fills[name][i:i + 2], 16) for i in (1, 3, 5)) for name in ("France: −9", "Greece: 9"))
        self.assertGreater(red[0], red[2])
        self.assertGreater(blue[2], blue[0])

    def test_breaks(self):
        self.assertEqual(draw.limits([1, 5, 50, 500], "10, 100", 5), [10, 100])
        self.assertEqual(draw.limits([0, 100], "even", 4), [25, 50, 75])
        self.assertIn(0, draw.limits([-20, -10, 5, 10, 40, 60], "auto", 4))
        self.assertEqual(len(draw.limits([1, 2, 3, 4, 5, 6, 7, 8, 9, 1000000], "auto", 5)), 4)
        self.assertEqual(draw.limits([3, 3], "auto", 5), [])
        self.stops("setting.invalid", "France,1\nSpain,2", breaks="few")

    def legend(self, content, **settings):
        """(fills of the places, {colour in the legend: its words})"""
        words, write = {}, draw.Map.legend

        def heard(picture, legend, y, gaps):
            words.update(legend)
            return write(picture, legend, y, gaps)

        with mock.patch.object(draw.Map, "legend", heard):
            fills, root, _ = self.draw(content, **settings)
        self.assertLessEqual(set(words), {rect.get("fill") for rect in root.iter(SVG + "rect")})
        return {name.split(":")[0]: fill for name, fill in fills.items() if fill in words}, words

    def test_close_numbers_keep_their_colours(self):
        names = "France Spain Italy Poland Sweden Norway".split()
        for numbers in ([1000, 1001, 1002, 1003, 1004, 1005], [0.0010, 0.0011, 0.0012, 0.0013, 0.0014, 0.0015], [5000000, 5000001, 5000002, 5000003, 5000004, 5000005], [0, 0, 0, 0, 0, 9]):
            for breaks in ("auto", "even"):
                with self.subTest(numbers, breaks=breaks):
                    fills, words = self.legend("".join(f"{name},{n:.4f}\n" for name, n in zip(names, numbers)), breaks=breaks)
                    self.assertEqual(len(set(words.values())), len(words))
                    self.assertGreaterEqual(len(set(fills.values())), min(4, len(set(numbers))))
                    for name, n in zip(names, numbers):
                        self.assertTrue(self.holds(words[fills[name]], n), (n, words[fills[name]]))

    @staticmethod
    def holds(words, n):
        """Whether the words of the legend are true for a number."""
        found = [float(part.rstrip("M").replace(",", "")) * (1e6 if part.endswith("M") else 1) for part in re.findall(r"[\d.,]+M?", words)]
        if words.startswith("under"):
            return n < found[0]
        if words.endswith("more"):
            return n >= found[0]
        return found[0] <= n < found[1] if len(found) > 1 else abs(n - found[0]) < 1e-9

    def test_no_line_is_lost_as_a_heading(self):
        for content in ("Frnace,West\nJapan,East", "Frnace,5\nJapan,6", "Frnace,n/a\nJapan,6", "Frnace,2000\nJapan,2001"):
            with self.subTest(content):
                self.assertIn("is it France?", self.stops("map.unknown-place", content))
                self.assertEqual(self.draw(content, unknown="skip")[2]["left_out"], ["Frnace"])
        self.assertIn("call its first cell country", self._fix("Zzyzx,West\nJapan,East"))
        for content in ("Country,Side\nJapan,East", "Country Name,2020\nJapan,5", "Where,Sales\nJapan,5", "\u00dclke,Dil\nJapan,x", "\u0645\u0644\u06a9,\u0632\u0628\u0627\u0646\nJapan,x"):
            with self.subTest(content):
                self.assertNotIn("left_out", self.draw(content)[2])
        self.assertNotIn("left_out", self.draw("Where,Side\nJapan,East", column="side")[2])

    def test_the_first_column_after_the_names(self):
        fills = self.draw("Owner,Country,Sales\nOlivia,France,15\nDaniel,Japan,20\n")[0]
        self.assertIn("France: 15", fills)
        self.assertIn("Japan: 20", fills)
        self.assertIn("France: 5", self.draw("x,country,code\n5,France,FR\n6,Spain,ES\n")[0])

    def test_numbers_keep_their_size(self):
        self.stops("table.mixed-numbers", "country;x\nFrance;1.20\nSpain;2,30")
        self.assertEqual(self.draw("country;x\nFrance;1,250\nSpain;2,000")[2]["number_to_check"], "1,250 was read as 1.25")
        self.assertIn("Pakistan: 240", self.draw("PK,240\nIN,1400\n")[0])

    def test_labels(self):
        with open(SCORES, encoding="utf-8") as f:
            scores = f.read()
        plain, named = self.draw(scores), self.draw(scores, labels="both")
        self.assertGreaterEqual(len(list(named[1].iter(SVG + "path"))), len(list(plain[1].iter(SVG + "path"))) + 10)
        self.assertGreater(self.draw("France\nLuxembourg\nMalta", labels="names", region="world")[2]["without_label"], 1)

    def test_same_map_every_time(self):
        first = ET.tostring(self.draw("France,1\nSpain,2", labels="both", title="A & B <c>")[1])
        self.assertEqual(first, ET.tostring(self.draw("France,1\nSpain,2", labels="both", title="A & B <c>")[1]))

    def test_urdu(self):
        self.assertEqual(letters.runs("پاکستان 2024"), [("2024", "ltr"), ("پاکستان ", "rtl")])
        self.assertEqual(self.draw("ملک,آبادی\nپاکستان,240\nبھارت,1400\n", title="آبادی 2026", labels="names")[2]["region"], "south-asia")
        writer = letters.Writer()
        self.assertLess(writer.write("پاکستان", 20)[0], sum(writer.write(letter, 20)[0] for letter in "پاکستان"))    # joined letters
        self.stops("font.missing-letter", "France,1\nSpain,2", title="中")

    def test_tables_that_cannot_be_drawn(self):
        self.assertIn("is it France?", self.stops("map.unknown-place", "Frence,1\nSpain,2\nItaly,3"))
        self.assertIn("is it France?", self.stops("map.unknown-place", "Frence\nSpain"))
        self.assertEqual(self.draw("Land\nSpain")[2]["places"], 1)
        self.assertEqual(self.draw("Spain,2\nItaly,3\nWorld,99", unknown="skip")[2]["left_out"], ["World"])
        self.stops("map.no-places", "apple,1\npear,2")
        self.stops("map.twice", "country,year,x\nFrance,2020,1\nFrance,2021,2")
        self.stops("map.elsewhere", "Brazil,1\nPeru,2", region="europe")
        self.stops("table.not-numbers", "France,1\nSpain,2\nItaly,3\nPoland,about 4")
        self.stops("table.no-values", "country,x,y\nFrance,1,\nSpain,2,", column="y")
        self.stops("table.empty", "\n")
        self.stops("table.not-csv", b"PK\x03\x04")
        self.stops("table.encoding", "Größe".encode("latin-1"))
        self.stops("setting.invalid", "France", colors="blue-ish")

    def test_protocol(self):
        def request(source, number):
            return json.dumps({"jsonrpc": "2.0", "id": number, "method": "invoke", "params": {
                "capability": "design.chart.map@1", "inputs": {"table": {"path": source}}, "settings": {}, "output_dir": self.folder}})

        lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}), request(SCORES, 2), request(ADAPTER, 3)]
        run = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(lines), capture_output=True, text=True, encoding="utf-8", timeout=60)
        about, drawn, wrong = map(json.loads, run.stdout.splitlines())
        self.assertEqual(about["result"]["bindings"], ["design.chart.map@1"])
        self.assertEqual(drawn["result"]["outputs"]["vector"]["props"]["places"], 6)
        self.assertTrue(re.match(r"(map|table)\.", wrong["error"]["data"]["code"]), wrong)


if __name__ == "__main__":
    unittest.main()
