"""Tests for the scores and the picture of a classifier, run inside the tool's own environment.

    .cw/envs/matplotlib/bin/python -I providers/matplotlib/tests/test_model_report.py

The expected scores were calculated with scikit-learn 1.10.0 (zero_division=0), which is not needed to run the tests.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
SAMPLE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "data", "predictions.csv")
sys.path.insert(0, SRC)
import adapter  # noqa: E402,F401  sets up the folder for the font list
import model_report as report  # noqa: E402
from table import Stop  # noqa: E402

URDU = "اصل,پیش گوئی\n" + "بلی,بلی\n" * 4 + "بلی,کتا\n" + "کتا,کتا\n" * 2 + "کتا,بلی\n" + "پرندہ,بلی\n" + "پرندہ,کتا\n"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text, encoding="utf-8"):
        path = os.path.join(self.folder, "table.csv")
        with open(path, "wb") as f:
            f.write(text.encode(encoding))
        return path

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception) + " " + caught.exception.fix

    def write(self, text, **settings):
        font = settings.pop("font", None)
        outputs = report.write(self.file(text), settings, self.folder, font)
        json.dumps(outputs)             # the answer travels as JSON
        with open(outputs["vector"]["path"], encoding="utf-8") as f:
            svg = f.read()
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            return svg, json.load(f), outputs


class ReadingTests(Files):
    def read(self, text, true="", predicted="", **kwargs):
        return report.read(self.file(text, **kwargs), true, predicted)

    def test_finds_the_columns_by_their_headings(self):
        for head in ("true,predicted", "y_true,y_pred", "Actual,Prediction", "label,pred", "Ground Truth,Predicted label", "animal,guessed animal"):
            with self.subTest(head):
                self.assertEqual(self.read(head + "\na,b\na,a\n")[:2], (["a", "a"], ["b", "a"]))
        self.assertEqual(self.read("predicted,true\nb,a\n")[:2], (["a"], ["b"]))
        self.assertEqual(self.read("id;y_pred;score;y_true\n1;b;0,5;a\n")[:3], (["a"], ["b"], ("y_true", "y_pred")))
        self.assertEqual(self.read("species,model a,model b\nx,y,z\n", "species", "Model B")[:2], (["x"], ["z"]))

    def test_asks_when_the_columns_are_not_clear(self):
        self.assertIn("species, model a, model b", self.stops("table.which-columns", self.read, "species,model a,model b\nx,y,z\n"))
        self.stops("table.which-columns", self.read, "true,actual,predicted\nx,y,z\n")
        self.stops("setting.invalid", self.read, "true,predicted\nx,y\n", "truth")
        self.stops("setting.invalid", self.read, "true,predicted\nx,y\n", "true", "true")
        self.stops("setting.invalid", self.read, "a,a,b\nx,y,z\n", "a", "b")

    def test_a_table_without_headings_keeps_its_first_line(self):
        self.assertEqual(self.read("cat,dog\ndog,dog\ncat,cat\n")[:3], (["cat", "dog", "cat"], ["dog", "dog", "cat"], ("True", "Predicted")))
        self.assertEqual(len(self.read("1,0\n0,0\n1,1\n")[0]), 3)
        self.stops("table.headings", self.read, "bird,cat\ndog,dog\ncat,cat\n")

    def test_missing_labels_are_left_out_and_counted(self):
        true, predicted, _, missing = self.read("true,predicted\na,a\n,a\na,\n,\nNaN,b\nb,N/A\nnone,b\n\nb,b\n")
        self.assertEqual((true, predicted), (["a", "none", "b"], ["a", "b", "b"]))
        self.assertEqual(missing, {"rows": 5, "true": 3, "predicted": 3, "written_as": ["", "N/A", "NaN"]})
        self.assertEqual(self.read("id,true,predicted\n1,a,a\n2,a\n")[3]["predicted"], 1)
        self.stops("table.empty", self.read, "true,predicted\n,a\nb,\n")
        self.stops("table.empty", self.read, "true,predicted\n")

    def test_a_whole_number_with_a_point_is_the_same_class(self):
        self.assertEqual(self.read("true,predicted\n1,1.0\n0,0.0\n2,\n")[:2], (["1", "0"], ["1", "0"]))
        self.assertEqual(self.read("true,predicted\n1,1.0\n0,x\n")[:2], (["1", "0"], ["1.0", "x"]))
        self.assertEqual(self.read("true,predicted\n01,1\n1,1\n")[0], ["01", "1"])

    def test_commas_in_labels_and_other_files(self):
        self.assertEqual(self.read('true,predicted\n"red, dark",blue\n')[0], ["red, dark"])
        self.assertIn("line 3", self.stops("table.broken-line", self.read, "true,predicted\na,b\nred, dark,blue\n"))
        self.assertEqual(self.read("true\tpredicted\nä\tb\n", encoding="utf-16")[0], ["ä"])
        self.assertIn("true,predicted", self.stops("table.one-column", self.read, "label\ncat\ndog\n"))


class ScoreTests(Files):
    def near(self, found, expected):
        for a, b in zip(found, expected, strict=True):
            self.assertAlmostEqual(a, b, places=12)

    def scores(self, table):
        return [[one[name] for one in table] for name in ("precision", "recall", "f1")]

    def test_scores_are_those_of_scikit_learn(self):
        true, predicted, _, _ = report.read(SAMPLE)
        counts, found = report.score(true, predicted)
        self.assertEqual(counts.tolist(), [[14, 3, 1], [2, 11, 0], [2, 1, 6]])
        self.assertAlmostEqual(found["accuracy"], 0.775, places=12)
        for got, wanted in zip(self.scores(found["classes"]), ([0.7777777777777778, 0.7333333333333333, 0.8571428571428571],
                                                                [0.7777777777777778, 0.8461538461538461, 0.6666666666666666],
                                                                [0.7777777777777778, 0.7857142857142857, 0.75])):
            self.near(got, wanted)
        self.near(found["averages"]["every_class_counts_the_same"].values(), [0.7894179894179895, 0.7635327635327634, 0.771164021164021])
        self.near(found["averages"]["weighted_by_examples"].values(), [0.7811904761904762, 0.775, 0.7741071428571429])
        self.assertEqual([one["examples"] for one in found["classes"]], [18, 13, 9])

    def test_an_urdu_class_that_is_never_predicted(self):
        true, predicted, headings, _ = report.read(self.file(URDU))
        self.assertEqual(headings, ("اصل", "پیش گوئی"))
        _, found = report.score(true, predicted)
        self.assertEqual(found["matrix"]["labels"], ["بلی", "پرندہ", "کتا"])
        for got, wanted in zip(self.scores(found["classes"]), ([0.6666666666666666, 0, 0.5], [0.8, 0, 0.6666666666666666], [0.7272727272727273, 0, 0.5714285714285714])):
            self.near(got, wanted)
        self.near(found["averages"]["every_class_counts_the_same"].values(), [0.38888888888888884, 0.48888888888888893, 0.4329004329004329])
        self.near(found["averages"]["weighted_by_examples"].values(), [0.4833333333333333, 0.6, 0.5350649350649351])
        self.assertEqual((found["never_predicted"], found["never_true"]), (["پرندہ"], []))

    def test_a_class_that_is_never_the_true_label(self):
        _, found = report.score(["a", "a"], ["a", "b"])
        self.assertEqual((found["never_predicted"], found["never_true"]), ([], ["b"]))
        self.assertEqual([one["recall"] for one in found["classes"]], [0.5, 0])

    def test_order_and_labels_that_look_alike(self):
        self.assertEqual(report.score(["10", "9", "-1"], ["2", "9", "0.5"])[1]["matrix"]["labels"], ["-1", "0.5", "2", "9", "10"])
        self.assertEqual(report.score(["digit 10", "digit 9"], ["digit 9", "b"])[1]["matrix"]["labels"], ["b", "digit 9", "digit 10"])
        self.assertEqual(report.score(["Cat", "dog"], ["cat", "dog"])[1]["labels_to_check"], [["Cat", "cat"]])
        self.assertEqual(report.score(["\u0628\u0644\u06cc"], ["\u0628\u0644\u064a"])[1]["labels_to_check"], [["\u0628\u0644\u064a", "\u0628\u0644\u06cc"]])

    def test_measurements_are_not_classes(self):
        numbers = [str(i / 7) for i in range(200)]
        self.stops("table.too-many-classes", report.score, numbers, numbers)


class PictureTests(Files):
    def test_the_picture_is_as_wide_as_asked_and_has_no_text_left(self):
        for classes in (1, 2, 20, 60):
            with self.subTest(classes):
                text = "true,predicted\n" + "".join(f"kind {i},kind {i * i % classes}\n" for i in range(classes))
                svg, _, outputs = self.write(text, title="A $5 & <b>test</b>", width=800)
                root, props = ET.fromstring(svg), outputs["vector"]["props"]
                self.assertEqual((root.get("width"), root.get("height")), ("800", str(props["height"])))
                self.assertEqual([float(n) for n in root.get("viewBox").split()], [0, 0, 800, props["height"]])
                self.assertFalse(list(root.iter("{http://www.w3.org/2000/svg}text")))

    def test_numbers_are_left_out_when_they_cannot_be_read(self):
        text = "true,predicted\n" + "".join(f"{i},{i}\n" * 3 for i in range(100))
        self.assertFalse(self.write(text)[2]["vector"]["props"]["numbers_shown"])
        self.assertTrue(self.write(text, width=2400)[2]["vector"]["props"]["numbers_shown"])
        self.assertIn("width of about", self.stops("setting.too-small", self.write, text, width=300))

    def test_shares_never_hide_a_mistake(self):
        self.assertEqual([report._share(*pair) for pair in ((1, 3), (1, 2), (0, 5), (5, 5), (1, 5000), (4999, 5000), (0, 0))],
                         ["33.3%", "50%", "0%", "100%", "<0.1%", ">99.9%", "\u2013"])

    def test_numbers_stand_out_from_their_square(self):
        def light(colour):
            return sum(w * (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for w, c in zip((0.2126, 0.7152, 0.0722), report.colors.to_rgb(colour)))
        ramp = report.colors.LinearSegmentedColormap.from_list("blues", report.BLUES)
        for i in range(101):
            a, b = sorted((light(ramp(i / 100)), light(report._readable(ramp(i / 100)))))
            self.assertGreaterEqual((b + 0.05) / (a + 0.05), 4.5)

    def test_every_urdu_name_is_drawn_with_one_font(self):
        letters = report.Letters()
        self.assertEqual({tuple(letters.family(name)) for name in ("بلی", "پرندہ", "بکرے", "خوش گوار")}, {("Vazirmatn",)})
        self.assertEqual(letters.family("cat"), ["DejaVu Sans"])
        self.write(URDU, title="جانور")
        self.assertIn("漢", self.stops("font.missing-letter", self.write, "true,predicted\n漢,b\n"))

    def test_your_own_font_comes_first(self):
        own = report.font_manager.findfont("DejaVu Serif")
        self.assertEqual(report.Letters(own).family("cat"), ["DejaVu Serif"])
        self.assertEqual(report.Letters(own).family("پرندہ"), ["Vazirmatn"])
        self.assertNotEqual(self.write("true,predicted\na,b\n")[0], self.write("true,predicted\na,b\n", font=own)[0])
        self.stops("font.unreadable", report.Letters, self.file("not a font"))

    def test_the_same_table_gives_the_same_files(self):
        self.assertEqual(self.write(URDU, title="x", theme="dark")[:2], self.write(URDU, title="x", theme="dark")[:2])


class ReportProtocolTests(Files):
    def test_speaks_the_protocol(self):
        requests = [{"id": i, "method": "invoke", "params": {"capability": "design.chart.model-report@1", "settings": settings, "inputs": {"table": {"path": SAMPLE}},
                                                             "output_dir": self.folder}} for i, settings in enumerate(({}, {"true_column": "x"}))]
        done = subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")], input="\n".join(map(json.dumps, requests)),
                              capture_output=True, text=True, encoding="utf-8")
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        outputs = answers[0]["result"]["outputs"]
        self.assertEqual(outputs["report"]["props"], {"accuracy": 0.775, "examples": 40, "classes": 3, "left_out": 0})
        self.assertTrue(os.path.isfile(outputs["vector"]["path"]))
        self.assertEqual(answers[1]["error"]["data"]["code"], "setting.invalid")


if __name__ == "__main__":
    unittest.main()
