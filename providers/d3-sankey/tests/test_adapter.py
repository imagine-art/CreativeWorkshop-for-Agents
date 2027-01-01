"""Provider tests for flow charts, run inside the tool's own environment.

    .cw/envs/d3-sankey/bin/python -I providers/d3-sankey/tests/test_adapter.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import draw  # noqa: E402
from flows import Flows  # noqa: E402
from stop import Stop  # noqa: E402

BUDGET = "Salary -> Budget: $4,200\nSide job -> Budget: $650\nBudget -> Housing: $1,650\nBudget -> Food: $720\nBudget -> Savings: $2,480\nHousing -> Rent: $1,650\n"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text, encoding="utf-8"):
        path = os.path.join(self.folder, "flows.txt")
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode(encoding))
        return path

    def flows(self, text, encoding="utf-8"):
        return Flows(self.file(text, encoding))

    def named(self, text, encoding="utf-8"):
        flows = self.flows(text, encoding)
        return [(flows.names[a], flows.names[b], amount) for a, b, amount in flows.links]

    def chart(self, text=BUDGET, **settings):
        return draw.Chart(self.flows(text), None, settings)

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)


class Reading(Files):
    def test_units_before_adding_flows(self):
        for amount in ("€200", "200€", "200%"):
            message = self.stops("flows.unit", self.flows, f"Salary -> Budget: $4200\nSalary -> Budget: {amount}")
            self.assertIn("line 2", message)
        for zero in ("0", "$0", "€0"):
            self.assertEqual(self.flows(f"Salary -> Budget: $4200\nGifts -> Budget: {zero}").unit, "$")
        self.assertEqual(self.flows("Salary -> Budget: $4200\nGifts -> Budget: 30").unit, "")

    def test_three_ways_to_write_it(self):
        wanted = [("A b", "C", 1200.5), ("C", "D", 3.0)]
        for text in ("A b -> C: 1,200.5\nC -> D: 3", "# note\n// note\nA  b [1200.5] C\nC [3] D", "from,to,amount\nA b,C,1200.5\nC,D,3",
                     "amount;target;source\n1.200,5;C;A b\n3;D;C", "Start\tEnd\tSum\nA b\tC\t1200.5\nC\tD\t3", "A b,C,1200.5\nC,D,3"):
            self.assertEqual(self.named(text), wanted, text)
        self.assertEqual(self.named("A b → C: 1200.5\r\nC => D: 3\r\n", "utf-16"), wanted)

    def test_names_with_marks(self):
        self.assertEqual(self.named("9:00 -> Ratio 1:2: 5"), [("9:00", "Ratio 1:2", 5.0)])
        self.assertEqual(self.named('from,to,amount\n"Rent, heating",B,5'), [("Rent, heating", "B", 5.0)])

    def test_the_same_flow_twice_is_added_up(self):
        flows = self.flows("A -> B: 2\nA -> B: 3\nB -> C: 0\nB -> D: 5")
        self.assertEqual([amount for *_, amount in flows.links], [5.0, 5.0])
        self.assertEqual((flows.joined, flows.zero, flows.names), (["A -> B"], ["B -> C"], ["A", "B", "D"]))

    def test_sums_that_do_not_fit_are_told(self):
        self.assertEqual(self.flows("A -> B: 10\nB -> C: 7").differences(), {"B": {"in": 10.0, "out": 7.0}})
        self.assertEqual(self.flows("A -> B: 0.3\nB -> C: 0.1\nB -> D: 0.2").differences(), {})
        self.assertEqual(self.flows("A -> Tax: 1\ntax -> B: 1").alike(), [["Tax", "tax"]])

    def test_an_amount_with_two_meanings_is_told(self):
        self.assertEqual(self.flows("from;to;amount\nA;B;1,234").unsure, {"1,234": 1.234})
        self.assertEqual(self.flows("from;to;amount\nA;B;1,234\nB;C;0,5").unsure, {})
        self.assertEqual(self.named("A -> B: 1,234"), [("A", "B", 1234.0)])
        self.assertEqual(self.named("A -> B: 1.234,5"), [("A", "B", 1234.5)])

    def test_what_cannot_be_drawn(self):
        for code, text in (("flows.none", ""), ("flows.none", "hello\nworld"), ("flows.line", "A -> B"), ("flows.line", "A -> B: 1\nhello"), ("flows.amount", "A -> B: many"),
                           ("flows.amount", "A -> B: "), ("flows.negative", "A -> B: -4"), ("flows.itself", "A -> A: 4"), ("flows.none", "A -> B: 0"), ("flows.name", "from,to,amount\nA,,4"),
                           ("flows.line", "from,to,amount\nA,B"), ("flows.circle", "A -> B: 1\nB -> C: 1\nC -> A: 1"), ("flows.not-text", b"PK\x03\x04abc"), ("flows.encoding", b"A -> \xff\xc3: 4"),
                           ("flows.too-many", "\n".join(f"A -> B{n}: 1" for n in range(301)))):
            self.stops(code, self.flows, text)
        self.assertIn("B -> C -> B", self.stops("flows.circle", self.flows, "A -> B: 1\nB -> C: 1\nC -> B: 1"))
        self.assertIn("line 3", self.stops("flows.amount", self.flows, "A -> B: 1\n\nB -> C: x"))


class Drawing(Files):
    def test_bands_are_as_wide_as_their_amounts(self):
        chart = self.chart()
        scale = {round(ribbon[2] / link[2], 6) for ribbon, link in zip(chart.ribbons, chart.flows.links)}
        self.assertEqual(len(scale), 1)
        for n, node in enumerate(chart.nodes):
            self.assertAlmostEqual((node[4] - node[2]) / max(chart.flows.into[n], chart.flows.out[n]), scale.copy().pop(), 4)

    def test_nothing_leaves_the_picture_and_no_words_meet(self):
        many = "\n".join(f"Start -> A rather long name for number {n}: {1 + n % 7}" for n in range(40))
        chain = "\n".join(f"Step {n} -> Step {n + 1}: {20 - n}" for n in range(9))
        for text in (BUDGET, many, chain, "A -> B: 1", "A -> B: 1000000\nA -> C: 1"):
            for settings in ({}, {"width": 500, "text_size": 0.8, "title": "A long title that needs more than one line in a small picture", "note": "Source"}, {"text_size": 1.6, "share": True}, {"values": False}):
                try:
                    chart = self.chart(text, **settings)
                except Stop as stop:
                    self.assertEqual((stop.code, text), ("chart.name-too-long", chain))
                    continue
                boxes = []
                for n, (layer, x0, y0, x1, y1) in enumerate(chart.nodes):
                    high = sum(size * 1.24 for _, size, _, _ in chart.labels[n])
                    wide = max(chart.writer.write(words, size, weight)[0] for words, size, weight, _ in chart.labels[n])
                    left = x0 - chart.size * 0.5 - wide if layer == 0 else x1 + chart.size * 0.5
                    boxes.append((left, (y0 + y1 - high) / 2, left + wide, (y0 + y1 + high) / 2))
                    self.assertGreaterEqual(min(left, boxes[-1][1], y0), 0)
                    self.assertLessEqual(left + wide, chart.wide)
                    self.assertLessEqual(max(boxes[-1][3], y1), chart.high)
                for i, a in enumerate(boxes):
                    for b in boxes[:i]:
                        meet = min(a[2], b[2]) - max(a[0], b[0]) > 0.5 and min(a[3], b[3]) - max(a[1], b[1]) > chart.size * 0.12
                        self.assertFalse(meet, (settings, a, b))

    def test_the_file_is_a_whole_svg(self):
        root = ElementTree.fromstring(self.chart("A & <b> -> \"C\": 5\n", title="Q&A <1>").svg())
        self.assertEqual(root[0].text, "Q&A <1>")
        self.assertIn('A & <b> → "C": 5', [e.text for e in root.iter("{http://www.w3.org/2000/svg}title")])
        self.assertNotIn("NaN", ElementTree.tostring(root, "unicode"))
        self.assertNotIn("<text", ElementTree.tostring(root, "unicode"))

    def test_order_of_the_file(self):
        text = "A -> X: 1\nB -> Y: 1\nA -> Y: 5\nB -> X: 5\nC -> Z: 9\n"
        chart = self.chart(text, order="file")
        first = [chart.flows.names[n] for n in sorted(range(6), key=lambda n: (chart.nodes[n][0], chart.nodes[n][2]))]
        self.assertEqual(first, ["A", "B", "C", "X", "Y", "Z"])

    def test_height(self):
        self.assertEqual(self.chart(height=900).high, 900)
        self.assertIn("pixels are too low", self.stops("chart.too-low", self.chart, height=150))

    def test_letters_of_other_languages(self):
        self.assertTrue(self.chart("تنخواہ -> گھر: 5\nЗарплата -> گھر: 4").svg())
        self.stops("font.missing-letter", self.chart, "給料 -> B: 4")


class Colours(Files):
    def test_neighbours_differ(self):
        chart = self.chart()
        for start, end, _ in chart.flows.links:
            self.assertNotEqual(chart.colours[start], chart.colours[end])

    def test_colours_that_were_asked_for(self):
        chart = self.chart(BUDGET + ":Food #0a0\n", colors="Rent=#123456, Housing = abcdef")
        by_name = {name: chart.colours[n] for n, name in enumerate(chart.flows.names)}
        self.assertEqual((by_name["Food"], by_name["Rent"], by_name["Housing"]), ("#00aa00", "#123456", "#abcdef"))
        self.assertEqual(set(self.chart(colors="#111111,#222222").colours.values()), {"#111111", "#222222"})
        self.stops("chart.unknown-name", self.chart, colors="Rnet=#123456")
        self.stops("setting.invalid", self.chart, colors="Rent=blue")

    def test_ribbons_theme_and_background(self):
        self.assertIn("linearGradient", self.chart().svg())
        for way in ("from", "to", "gray"):
            self.assertNotIn("linearGradient", self.chart(ribbons=way).svg())
        self.assertIn('fill="#191919"/>', self.chart(theme="dark").svg())
        self.assertNotRegex(self.chart(background="transparent").svg(), r'<rect width="1200"')


class Numbers(Files):
    def words(self, amount, **settings):
        chart = self.chart(f"A -> B: {amount}\n", **settings)
        return chart.numbers.write(chart.flows.into[1])

    def test_numbers(self):
        for amount, settings, wanted in (("4,200", {}, "4,200"), ("$4,200.50", {}, "$4,200.50"), ("1234567", {}, "1.23M"), ("999999", {}, "1M"), ("1234567", {"numbers": "full"}, "1,234,567"),
                                         ("950", {"numbers": "short"}, "950"), ("12.50", {"unit": "kg"}, "12.5 kg"), ("45%", {}, "45%"), ("2.0", {}, "2"), ("0.25", {}, "0.25"), ("5e15", {}, "5,000T")):
            self.assertEqual(self.words(amount, **settings), wanted)

    def test_shares(self):
        chart = self.chart("A -> C: 30\nB -> C: 10\nC -> D: 38\nC -> E: 2", share=True)
        self.assertEqual([chart.numbers.write(n) for n in (40, 30, 25, 2)], ["40 (100%)", "30 (75%)", "25 (63%)", "2 (5.0%)"])


class Protocol(Files):
    def ask(self, *requests):
        result = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(json.dumps(r) for r in requests) + "\n", capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_the_same_input_gives_the_same_file(self):
        def run(n):
            out = os.path.join(self.folder, str(n))
            os.mkdir(out)
            return {"jsonrpc": "2.0", "id": n, "method": "invoke", "params": {"capability": "design.chart.flow@1", "inputs": {"flows": {"path": path}}, "settings": {}, "output_dir": out}}
        path = self.file(BUDGET)
        results = [answer["result"]["outputs"]["vector"] for answer in self.ask(run(1), run(2))]
        one, two = (open(result["path"], "rb").read() for result in results)
        self.assertEqual(one, two)
        self.assertEqual({k: results[0]["props"][k] for k in ("names", "flows", "total", "width")}, {"names": 7, "flows": 6, "total": 4850.0, "width": 1200})
        self.assertTrue(re.match(rb"<svg [^>]+>", one))

    def test_errors(self):
        call = {"capability": "design.chart.flow@1", "inputs": {"flows": {"path": self.file("A -> B")}}, "output_dir": self.folder}
        described, wrong, other = self.ask({"id": 1, "method": "describe", "params": {}}, {"id": 2, "method": "invoke", "params": call},
                                           {"id": 3, "method": "invoke", "params": {**call, "capability": "design.chart.map@1"}})
        self.assertEqual(described["result"]["bindings"], ["design.chart.flow@1"])
        self.assertEqual(wrong["error"]["data"]["code"], "flows.line")
        self.assertEqual(other["error"]["data"]["code"], "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
