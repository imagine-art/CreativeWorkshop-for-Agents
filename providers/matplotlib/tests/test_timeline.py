import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import adapter  # noqa: E402,F401  sets up the folder for the font list
import chart  # noqa: E402
import moments  # noqa: E402
import timeline  # noqa: E402
from matplotlib import dates  # noqa: E402
from table import Stop  # noqa: E402

PLAN = "Task,Start,End,Team\nSketch,2026-03-02,2026-03-06,Design\nBuild,2026-03-05,2026-03-20,Web\nLaunch,2026-03-23,,Web\n"


def at(*parts):
    return datetime.datetime(*parts)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text):
        path = os.path.join(self.folder, "plan.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        return path

    def plan(self, text, **settings):
        return timeline.Plan(self.file(text), settings)

    def spans(self, text, **settings):
        """[(start, end)] of the rows, with the middle of a milestone and None."""
        return [(start.start, end.end) if end else (start.middle, None) for _, start, end, _ in self.plan(text, **settings).rows]

    def stops(self, code, text, **settings):
        with self.assertRaises(Stop) as caught:
            timeline.write(self.file(text), settings, self.folder)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return f"{caught.exception} {caught.exception.fix}"


class Dates(Files):
    def test_dates_as_people_write_them(self):
        day, moment = at(2026, 3, 4), at(2026, 3, 4, 14, 30)
        for cell in ("2026-03-04", "2026/3/4", "4 Mar 2026", "4 March 2026", "4th March 2026", "4. March 2026", "Mar 4, 2026", "March 4 2026", "4-Mar-26",
                     "4.3.2026", "04.03.26", "Wed 4 Mar 2026", "Wednesday, March 4, 2026"):
            with self.subTest(cell):
                found = moments.when(cell)
                self.assertEqual((found.start, found.end), (day, day + datetime.timedelta(days=1)))
        for cell in ("2026-03-04 14:30", "2026-03-04T14:30:00", "4 Mar 2026, 2:30 pm", "2026-03-04 2:30 PM", "4.3.2026 14:30"):
            with self.subTest(cell):
                self.assertEqual(moments.when(cell).start, moment)
        for cell, start, end in (("Mar 2026", at(2026, 3, 1), at(2026, 4, 1)), ("2026-12", at(2026, 12, 1), at(2027, 1, 1))):
            with self.subTest(cell):
                self.assertEqual((moments.when(cell).start, moments.when(cell).end), (start, end))
        for cell, hour, minute in (("9:30", 9, 30), ("9 am", 9, 0), ("12:15 am", 0, 15), ("12 pm", 12, 0), ("23:59", 23, 59)):
            with self.subTest(cell):
                found = moments.when(cell).start
                self.assertEqual((found.hour, found.minute), (hour, minute))
        for cell in ("", "soon", "2026-02-30", "2026-13-01", "25:00", "13 pm", "9:75", "4 Foo 2026", "12", "3.5", "2026", "4 Mar", "2026-03-04 soon"):
            with self.subTest(cell):
                self.assertIsNone(moments.when(cell))

    def test_a_date_that_could_be_two_days_is_never_guessed(self):
        two = "a,s,e\nx,3/4/2026,5/4/2026\n"
        self.assertIn("3/4/2026", self.stops("table.unclear-dates", two))
        self.assertEqual(self.spans(two, dates="day-month"), [(at(2026, 4, 3), at(2026, 4, 6))])
        self.assertEqual(self.spans(two, dates="month-day"), [(at(2026, 3, 4), at(2026, 5, 5))])
        self.assertEqual(self.spans("a,s,e\nx,3/4/2026,25/4/2026\n"), [(at(2026, 4, 3), at(2026, 4, 26))])
        self.assertEqual(self.spans("a,s,e\nx,Wed 3/4/26,Sat 4/25/26\n"), [(at(2026, 3, 4), at(2026, 4, 26))])
        self.assertEqual(self.spans("a,s,e\nx,4/4/2026,5/5/2026\n"), [(at(2026, 4, 4), at(2026, 5, 6))])
        self.stops("table.mixed-dates", "a,s,e\nx,25/12/2026,12/27/2026\n")
        self.assertIn("12/25/2026", self.stops("table.mixed-dates", "a,s,e\nx,3/4/2026,12/25/2026\n", dates="day-month"))
        self.assertIn("25/12/2026", self.stops("table.mixed-dates", "a,s,e\nx,3/4/2026,25/12/2026\n", dates="month-day"))
        self.stops("table.unclear-dates", PLAN, mark="3/4/2026")
        result = timeline.write(self.file("a,s,e\nx,3/4/2026,25/4/2026\n"), {}, self.folder)
        self.assertEqual(result["vector"]["props"]["dates_to_check"], ["3/4/2026 was read as 3 April 2026"])

    def test_the_last_day_month_and_year_are_included(self):
        self.assertEqual(self.spans(PLAN)[0], (at(2026, 3, 2), at(2026, 3, 7)))
        self.assertEqual(self.spans(PLAN)[2], (at(2026, 3, 23, 12), None))
        self.assertEqual(self.spans("a,s,e\nx,Jan 2026,Mar 2026\n"), [(at(2026, 1, 1), at(2026, 4, 1))])
        self.assertEqual(self.spans("War,1914,1918\nTreaty,1919,\n")[0], (at(1914, 1, 1), at(1919, 1, 1)))
        # As a spreadsheet writes dates. With one real time among them, midnight is a time as well.
        self.assertEqual(self.spans("a,s,e\nx,2026-03-02 00:00:00,2026-03-06 00:00:00\n"), [(at(2026, 3, 2), at(2026, 3, 7))])
        self.assertEqual(self.spans("a,s,e\nx,2026-03-02 08:00,2026-03-06 00:00\n"), [(at(2026, 3, 2, 8), at(2026, 3, 6))])

    def test_the_programme_of_a_day(self):
        doors, show, party = self.spans("a,s,e\nDoors,9:00 am,9:30 am\nShow,20:00,24:00\nParty,22:00,01:00\n")
        self.assertEqual(doors, (at(2000, 1, 1, 9), at(2000, 1, 1, 9, 30)))
        self.assertEqual((show[1], party[1]), (at(2000, 1, 2), at(2000, 1, 2, 1)))
        self.stops("table.mixed-dates", "a,s,e\nx,09:00,10:00\ny,2026-01-01,2026-01-02\nz,11:00,12:00\n")


class Tables(Files):
    def test_finds_its_columns(self):
        self.assertEqual([row[0] for row in self.plan(PLAN).rows], ["Sketch", "Build", "Launch"])
        self.assertEqual([row[0] for row in self.plan("x,2026-01-01,2026-01-02\ny,2026-01-01,\n").rows], ["x", "y"])
        plan = self.plan(PLAN, group="team")
        self.assertEqual(([row[3] for row in plan.rows], plan.unused), (["Design", "Web", "Web"], []))
        self.assertEqual(self.plan(PLAN).unused, ["Team"])
        both = "a;p1;p2;r1;r2\nx;2026-01-01;2026-01-02;2026-02-01;2026-02-02\n"
        self.assertEqual(self.spans(both), [(at(2026, 1, 1), at(2026, 1, 3))])
        self.assertEqual(self.spans(both, columns="r1, R2"), [(at(2026, 2, 1), at(2026, 2, 3))])

    def test_a_table_with_one_date_in_each_row(self):
        noon = [(at(2026, 1, 1, 12), None)]
        self.assertEqual(self.spans("Event,Day\nParty,2026-01-01\n"), noon)
        self.assertEqual(self.spans("Event,Start,End\nParty,2026-01-01,\n"), noon)
        self.assertEqual(self.spans("Event,Day,Place\nParty,2026-01-01,Hall\n", group="Place"), noon)
        # Something else in the table could be the end, so it is not left out without a word.
        self.assertIn("columns", self.stops("table.no-end", "Event,Day,Length\nParty,2026-01-01,5 days\n"))
        self.assertEqual(self.spans("Event,Day,Length\nParty,2026-01-01,5 days\n", columns="Day"), noon)

    def test_says_what_is_wrong_with_a_table(self):
        good = "y,2026-01-01,2026-01-05\nz,2026-01-01,2026-01-05\n"
        self.assertIn("'TBD'", self.stops("table.not-dates", "a,s,e\nx,2026-01-01,TBD\n" + good))
        self.assertIn("'x' has no start", self.stops("table.not-dates", "a,s,e\nx,,2026-01-01\n" + good))
        self.assertIn("'x'", self.stops("table.ends-early", "a,s,e\nx,2026-01-05,2026-01-01\n"))
        self.stops("table.ends-early", "a,s,e\nx,2026-01-05 10:00,2026-01-05 09:00\n")
        self.stops("table.no-dates", "a,s,e\nx,1,2\n")
        self.stops("table.too-long", "a,s,e\n" + good * 61)
        self.stops("table.too-many-groups", "a,s,e,g\n" + "".join(f"x,2026-01-01,2026-01-02,{n}\n" for n in range(9)), group="g")
        self.assertIn("Team", self.stops("setting.invalid", PLAN, group="Crew"))
        self.stops("setting.invalid", PLAN, mark="soon")
        self.stops("setting.invalid", PLAN, mark="09:30")
        self.stops("setting.invalid", PLAN, columns="Start,End,Team")
        self.stops("setting.too-small", PLAN, height=80)


class Drawing(Files):
    def draw(self, text, **settings):
        made = timeline.Timeline(self.plan(text, **settings), settings)
        self.addCleanup(chart.plt.close, made.figure)
        made.draw(settings.get("title", ""), settings.get("note", ""), False, os.path.join(self.folder, "x.svg"))
        return made

    def bars(self, made):
        return [tuple(dates.num2date(x).replace(tzinfo=None) for x in (bar.get_x(), bar.get_x() + bar.get_width())) for bar in made.axes.patches]

    def words(self, made):
        return [text.get_text() for text in made.axes.texts]

    def test_bars_last_as_long_as_the_work(self):
        made = self.draw(PLAN)
        self.assertEqual(self.bars(made), [(at(2026, 3, 2), at(2026, 3, 7)), (at(2026, 3, 5), at(2026, 3, 21))])
        self.assertEqual([round(bar.get_y() + bar.get_height() / 2) for bar in made.axes.patches], [0, 1])
        spot = made.axes.collections[0].get_offsets()[0]
        self.assertEqual((dates.num2date(spot[0]).replace(tzinfo=None), spot[1]), (at(2026, 3, 23, 12), 2))
        self.assertGreater(made.axes.get_ylim()[0], made.axes.get_ylim()[1])           # the first row is on top
        self.assertEqual([t.get_text() for t in made.axes.get_yticklabels()], ["Sketch", "Build", "Launch"])

    def test_rows_in_the_order_of_their_start(self):
        text = "a,s,e\nlate,2026-05-01,2026-05-02\nearly,2026-01-01,2026-01-02\n"
        for order, names in (("table", ["late", "early"]), ("start", ["early", "late"])):
            self.assertEqual([row[0] for row in self.draw(text, order=order).rows], names)

    def test_the_dates_next_to_the_bars(self):
        self.assertEqual(self.words(self.draw(PLAN)), ["2\u20136 Mar", "5\u201320 Mar", "23 Mar"])
        self.assertEqual(self.words(self.draw("a,s,e\nx,2026-12-28,2027-01-29\ny,2027-01-30,2027-01-30\n")), ["28 Dec 2026\u201329 Jan 2027", "30 Jan 2027"])
        self.assertEqual(self.words(self.draw("a,s,e\nx,2026-01-05,2026-12-31\n")), ["5 Jan\u201331 Dec"])
        self.assertEqual(self.words(self.draw("a,s,e\nx,2026-03-04 19:00,2026-03-05 01:15\ny,2026-03-04 08:00,2026-03-04 09:00\n")),
                         ["4 Mar 19:00\u20135 Mar 01:15", "4 Mar 08:00\u201309:00"])
        self.assertEqual(self.words(self.draw("a,s,e\nx,22:00,24:00\ny,1 pm,\n")), ["22:00\u201324:00", "13:00"])
        self.assertEqual(self.words(self.draw("Gothic,1140,1500\nPhotograph,1826,\n")), ["1140\u20131500", "1826"])
        self.assertEqual(self.words(self.draw(PLAN, values="hide")), [])

    def test_everything_stays_inside_the_picture(self):
        text = "a,s,e\nA name so long that it has to go into two lines or more,2026-01-01,2026-01-02\nx,2026-11-01,2026-12-31\n"
        many = "a,s,e,g\n" + "".join(f"Name {n},2026-01-0{n},2026-02-0{n},A group with number {n}\n" for n in range(1, 9))
        long = {"title": "A title that is much too long for one line " * 2, "note": "And a note that is as long as the title " * 3}
        for text, settings in ((text, {}), (text, {"width": 240}), (text, {"width": 500, "height": 200, "title": "A plan", "note": "From the office"}),
                               (many, {"width": 400, "group": "g", "mark": "2026-01-09", **long})):
            with self.subTest(**settings):
                made = self.draw(text, **settings)
                made.figure.canvas.draw()
                boxes = [item.get_window_extent() for item in (*made.axes.texts, *made.axes.get_yticklabels())]
                self.assertGreaterEqual(min(box.x0 for box in boxes), 0)
                self.assertLessEqual(max(box.x1 for box in boxes), made.width)
                rows = sorted((box.y0, box.y1) for box in boxes[len(made.axes.texts):])
                self.assertTrue(all(low[1] <= high[0] for low, high in zip(rows, rows[1:])))

    def test_the_axis_names_each_month_and_the_year_once(self):
        def marks(made):
            return [text.get_text() for text in made.axes.get_xticklabels() if text.get_text()]

        self.assertEqual([m for m in marks(self.draw("a,s,e\nx,2026-12-14,2027-02-05\n")) if "\n" in m], ["15 Dec\n2026", "1 Jan\n2027"])
        self.assertTrue(all(re.fullmatch(r"\d\d:\d\d", mark) for mark in marks(self.draw("a,s,e\nx,09:00,17:00\n"))))
        self.assertIn("1200", marks(self.draw("x,1000,1900\n")))

    def test_groups_have_colours_and_a_legend(self):
        made = self.draw(PLAN, group="Team", colors="#ff0000,#0000ff")
        self.assertEqual([chart.matplotlib.colors.to_hex(bar.get_facecolor()) for bar in made.axes.patches], ["#ff0000", "#0000ff"])
        self.assertEqual([text.get_text() for text in made.axes.get_legend().get_texts()], ["Design", "Web"])
        self.assertIsNone(self.draw(PLAN).axes.get_legend())

    def test_a_marked_date(self):
        made = self.draw(PLAN, mark="2026-03-10")
        self.assertEqual(made.axes.lines[0].get_xdata()[0], at(2026, 3, 10))
        self.assertIn("10 Mar", self.words(made))
        left, right = self.draw(PLAN, mark="2026-06-01").axes.get_xlim()
        self.assertTrue(left < dates.date2num(at(2026, 6, 1)) < right)

    def test_the_file(self):
        """In pixels, as high as its rows need, with names as outlines, and the same every time."""
        found = []
        for _ in range(2):
            result = timeline.write(self.file(PLAN), {"title": "Launch", "group": "Team", "mark": "2026-03-10"}, self.folder)["vector"]
            with open(result["path"], encoding="utf-8") as f:
                found.append(f.read())
        self.assertEqual(*found)
        root, props = ET.fromstring(found[0]), result["props"]
        self.assertEqual((root.get("width"), root.get("height")), (str(props["width"]), str(props["height"])))
        self.assertEqual((props["rows"], props["groups"], props["unused_columns"]), (3, 2, []))
        self.assertNotIn("<text", found[0])
        tall = timeline.write(self.file("a,s,e\n" + "x,2026-01-01,2026-01-02\n" * 120), {}, self.folder)["vector"]["props"]
        self.assertGreater(tall["height"], 3000)
        self.assertEqual(timeline.write(self.file(PLAN), {"height": 700}, self.folder)["vector"]["props"]["height"], 700)

    def test_missing_letters_are_named(self):
        self.assertIn("\u4f60", self.stops("font.missing-letter", "a,s,e\n\u4f60,2026-01-01,2026-01-02\n"))

    def test_speaks_the_protocol(self):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "design.chart.timeline@1", "inputs": {"table": {"path": self.file(PLAN)}}, "settings": {}, "output_dir": self.folder}}
        answer = subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")], input=json.dumps(request) + "\n", capture_output=True, text=True, check=True)
        self.assertTrue(json.loads(answer.stdout)["result"]["outputs"]["vector"]["path"].endswith("timeline.svg"))


if __name__ == "__main__":
    unittest.main()
