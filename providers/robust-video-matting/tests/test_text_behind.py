"""Known geometry, glyph order, pixel protection and actual MP4 runs."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import adapter
import matting
import title
from behind import Camera, Shot, composite, preview

FACE = HERE.parents[2] / "conformance" / "fixtures" / "video" / "face.mp4"


class TextBehind(unittest.TestCase):
    def test_motion(self):
        rng = np.random.default_rng(42)
        scene = rng.integers(0, 256, (200, 320, 3), dtype=np.uint8)
        scene = cv2.GaussianBlur(scene, (3, 3), .8)
        camera = Camera()
        corners = np.float32([[[35, 65], [285, 65], [35, 135], [285, 135]]])
        drift = []
        for n in range(31):
            matrix = cv2.getRotationMatrix2D((160, 100), n * .2, 1 + .003 * n)
            matrix[:, 2] += [n * .8, n * .3]
            frame = cv2.warpAffine(scene, matrix, (320, 200))
            alpha = np.zeros((200, 320, 1), np.float32)
            alpha[50:, 70 + n:135 + n] = 1
            frame[alpha[:, :, 0] > 0] = 255
            measured = camera.follow(frame, alpha, n / 30)
            delta = cv2.transform(corners, matrix) - cv2.transform(corners, measured)
            drift.append(float(np.linalg.norm(delta, axis=2).max()))
        print(f"31 frames: max title drift {max(drift):.6f} px, last {drift[-1]:.6f} px")
        self.assertLess(max(drift), 2)

    def test_firelight_and_moving_flames(self):
        rng = np.random.default_rng(3)
        scene = cv2.GaussianBlur(rng.integers(0, 256, (240, 400, 3), dtype=np.uint8), (0, 0), 2).astype(np.float32)
        scene = np.clip((scene - 128) * 2.5 + 70, 0, 255)
        flames = cv2.GaussianBlur(rng.integers(0, 256, (600, 130, 3), dtype=np.uint8), (0, 0), 2)
        alpha = np.zeros((240, 400, 1), np.float32)
        alpha[80:, 40:110] = 1
        points = np.float32([[[120, 60], [340, 60], [120, 180], [340, 180]]])
        for pan in (0, 1.5):
            camera = Camera()
            for n in range(24):
                matrix = np.float32([[1, 0, pan * n], [0, 1, -.3 * pan * n]])
                light = 1 + .5 * np.sin(n / 3)
                frame = cv2.warpAffine(scene, matrix, (400, 240), borderMode=cv2.BORDER_REFLECT) * light
                frame += rng.normal(0, 2, frame.shape)
                frame = np.clip(frame, 0, 255).astype(np.uint8)
                frame[60:, 200:330] = flames[300 - 9 * n:480 - 9 * n]
                pose = camera.follow(frame, alpha, n / 24)
                drift = np.linalg.norm(cv2.transform(points, pose) - cv2.transform(points, matrix), axis=2).max()
                self.assertLess(drift, 1)
            self.assertEqual(camera.moving, pan > 0)

    def test_flash_after_a_pan_above_the_tracking_size(self):
        rng = np.random.default_rng(11)
        scene = cv2.GaussianBlur(rng.integers(0, 256, (1080, 2000, 3), dtype=np.uint8), (0, 0), 3)
        scene = np.clip((scene.astype(np.float32) - 128) * 6 + 128, 0, 255).astype(np.uint8)
        alpha = np.zeros((1080, 1920, 1), np.float32)
        alpha[400:, 800:1100] = 1
        camera = Camera()
        for n, pan in enumerate((0, 20, 40)):
            pose = camera.follow(scene[:, 60 - pan:1980 - pan], alpha, n / 24)
        self.assertLess(camera.scale, 1)
        np.testing.assert_allclose(pose[:, 2], [40, 0], atol=.5)
        held = camera.follow(np.full((1080, 1920, 3), 255, np.uint8), alpha, 3 / 24, flash=True)
        np.testing.assert_array_equal(held, pose)
        after = camera.follow(scene[:, 10:1930], alpha, 4 / 24)
        np.testing.assert_allclose(after[:, 2], [50, 0], atol=.5)

    def test_still(self):
        for wall in (True, False):
            camera = Camera()
            bg = np.random.default_rng(7).integers(0, 255, (120, 200, 3), dtype=np.uint8)
            if wall:
                bg[:] = 70
            for x in range(25, 100, 8):
                frame = bg.copy()
                alpha = np.zeros((120, 200, 1), np.float32)
                alpha[30:, x:x + 50] = 1
                frame[alpha[:, :, 0] > 0] = 200
                np.testing.assert_array_equal(camera.follow(frame, alpha, x), np.eye(2, 3))
            self.assertEqual(camera.low_detail, wall)

    def test_lost_background(self):
        camera = Camera()
        alpha = np.zeros((100, 100, 1), np.float32)
        frame = np.zeros((100, 100, 3), np.uint8)
        camera.follow(frame, alpha, 0)
        with self.assertRaisesRegex(ValueError, "1.250s.*follow_camera=false"):
            camera.follow(frame + 100, alpha, 1.25)

    def test_composite(self):
        image = np.full((8, 8, 3), 123, np.uint8)
        alpha = np.zeros((8, 8, 1), np.float32)
        alpha[:, 3:5] = 1
        alpha[:, 2] = .25
        fg = np.zeros_like(image, dtype=np.float32)
        coverage = np.zeros((8, 8), np.float32)
        coverage[2:6] = .5
        for softness in (0, 1, 4):
            result = composite(image, fg, alpha, np.ones(3), coverage, softness)
            np.testing.assert_array_equal(result[:, 3:5], image[:, 3:5])
            np.testing.assert_array_equal(result[coverage == 0], image[coverage == 0])
            np.testing.assert_array_equal(result[2:6, 0], 189)
            if not softness:
                np.testing.assert_array_equal(result[2:6, 2], round(.5 * 123 + .5 * .75 * 255))

    def test_glyph_order(self):
        faces = title.fonts()
        for line, expected in [
            ("TITLE", [55, 44, 55, 47, 40]),
            ("سلام", [718, 1302, 1218]),
            ("हिन्दी", [544, 88, 245, 73, 33]),
            ("سلام World 2026", [58, 82, 85, 79, 71, 3, 21, 19, 21, 25, 592, 718, 1302, 1218]),
        ]:
            actual = [g.codepoint for _, buf in title.runs(line, faces) for g in buf.glyph_infos]
            self.assertEqual(actual, expected)
        mask, used = title.render("می‌خواهم\nTITLE", None, 12, "top-right", (320, 180))
        self.assertGreater(mask.sum(), 0)
        self.assertEqual(len(used), 2)

    def test_brackets_stay_around_their_word(self):
        # runs from left to right as (reads from the right, text as typed), worked out by hand from rule N0 of
        # Unicode's bidirectional algorithm (UAX #9) and confirmed with python-bidi's Rust engine. The lines are
        # written as escapes because a mixed line is shown in another order than it is typed.
        mera, salam, dunya = "\u0645\u06cc\u0631\u0627", "\u0633\u0644\u0627\u0645", "\u062f\u0646\u06cc\u0627"
        qeemat, wish = "\u0642\u06cc\u0645\u062a", "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
        for line, runs in [
            (f"{mera} (iPhone) Pro", [(0, "Pro"), (1, ") "), (0, "iPhone"), (1, f"{mera} (")]),
            (f"Hello ({salam}) {dunya}", [(0, "Hello ("), (1, salam), (0, ") "), (1, dunya)]),
            (f"{qeemat} (USD) 500", [(0, "500"), (1, ") "), (0, "USD"), (1, f"{qeemat} (")]),
            (f"{wish} (Pro) Max", [(0, "Max"), (1, ") "), (0, "Pro"), (1, f"{wish} (")]),
            (f"{mera} {{iPhone}} Pro", [(0, "Pro"), (1, "} "), (0, "iPhone"), (1, f"{mera} {{")]),
            # a closing bracket closes the nearest open one of its kind, and one that closes nothing changes nothing
            ("\u0628[a[1]", [(0, "a[1]"), (1, "\u0628[")]),
            ("A(]\u0628)\u062a", [(0, "A(]"), (1, "\u0628"), (0, ")"), (1, "\u062a")]),
            # ")" closes "(" past the "[" opened after it, and takes that "[" with it, so "]" has no pair
            ("\u0661(\u0661[)", [(1, "[)"), (0, "\u0661"), (1, "("), (0, "\u0661")]),
            ("a\u05d0(\u05d0[)]", [(0, "a"), (1, "\u05d0(\u05d0[)"), (0, "]")]),
            # the outer pair is decided first, and the inner pair sees it as a letter
            ("a\u0628[(\u0628)a]", [(0, "a"), (1, "\u0628"), (0, "[("), (1, "\u0628"), (0, ")a]")]),
            # a number inside counts as right to left, in either kind of digits
            ("a\u200f(12)b", [(0, "a"), (1, ")"), (0, "12"), (1, "\u200f("), (0, "b")]),
            ("a\u200f(\u0661\u0662)b", [(0, "a"), (1, ")"), (0, "\u0661\u0662"), (1, "\u200f("), (0, "b")]),
            # the text before the pair decides, also when it is not right next to the bracket, or is a bracket the
            # rule has just decided
            ("A\u0628 (\u062a)B", [(0, "A"), (1, "\u0628 (\u062a)"), (0, "B")]),
            ("A(\u0628)(\u062a)b", [(0, "A("), (1, "\u0628"), (0, ")("), (1, "\u062a"), (0, ")b")]),
            # nothing strong before the bracket in its run: the run's start direction decides, here right to left
            ("a\u202b\u05d0\u202c(\u0661) T", [(0, "a"), (1, ")"), (0, "\u0661"), (1, "\u05d0("), (0, " T")]),
            # the marks after a bracket go with it: both of them, and past a zero-width joiner, but not into another run
            ("\u0661( \u0661)\u064e\u064e", [(1, ")\u064e\u064e"), (0, "\u0661"), (1, "( "), (0, "\u0661")]),
            ("A\u200f[\u05d0]\u200d\u20d6", [(0, "A"), (1, "\u200f[\u05d0]\u200d\u20d6")]),
            ("A(\u0628)\u202b\u064e\u062a", [(0, "A("), (1, "\u0628"), (0, ")"), (1, "\u064e\u062a")]),
            # U+2329 and U+232A pair with U+3009 and U+3008, the partners of their canonical equivalents
            (f"{salam} \u2329To\u3009 T", [(0, "T"), (1, "\u3009 "), (0, "To"), (1, f"{salam} \u2329")]),
            (f"{salam} \u3008To\u232a T", [(0, "T"), (1, "\u232a "), (0, "To"), (1, f"{salam} \u3008")]),
            # the four pairs Unicode 14 added
            *[(f"T {chr(a)}\u0633{chr(a + 1)} \u0644", [(0, f"T {chr(a)}"), (1, "\u0633"), (0, f"{chr(a + 1)} "),
                                                       (1, "\u0644")]) for a in (0x2E55, 0x2E57, 0x2E59, 0x2E5B)],
            # a pair in one run, and punctuation in the next
            ("(\u0628) a\u202b!\u202c", [(0, "a"), (1, "!"), (1, "(\u0628) ")]),
            # inside an embedding; the control itself is dropped, as before
            ("\u202a\u0633(\u0633T\u0633)\u0661", [
                (1, "\u0633"), (0, "("), (1, "\u0633"), (0, "T"), (1, "\u0633"), (0, ")"), (0, "\u0661")]),
            # more than 63 brackets open in one run leave that run without pairs, and the next run with its own
            ("a" + "(" * 64 + "\u202b\u0628 (a) b\u202c", [
                (0, "a" + "(" * 64), (0, "b"), (1, ") "), (0, "a"), (1, "\u0628 (")]),
            # 30 embeddings with no text in them do not stop the rule
            ("\u0628(a)b" + "\u202a" * 30, [(0, "b"), (1, ")"), (0, "a"), (1, "\u0628(")]),
            # with 62 brackets open, "(c)" still pairs and stays around its letter
            (f"{mera} (a) b {mera} " + "(" * 62 + " (c) d", [
                (0, "d"), (1, ") "), (0, "c"), (1, f" {mera} " + "(" * 62 + " ("), (0, "b"), (1, ") "), (0, "a"),
                (1, f"{mera} (")]),
        ]:
            with self.subTest(line=ascii(line[:24])):
                self.assertEqual(list(title.directions(line)), runs)
        self.assertEqual(len(title.CLOSING), 64)        # the pairs of Unicode 15.0's BidiBrackets.txt

    def test_titles_the_bracket_rule_leaves_alone(self):
        mera, naya, salam = "\u0645\u06cc\u0631\u0627", "\u0646\u06cc\u0627", "\u0633\u0644\u0627\u0645"
        for line, runs in [
            (f"{mera} (iPhone) {naya}", [(1, f") {naya}"), (0, "iPhone"), (1, f"{mera} (")]),
            (f"{mera} (iPhone Pro", [(0, "iPhone Pro"), (1, f"{mera} (")]),      # no closing bracket, no pair
            (f"{mera} (iPhone] Pro", [(0, "iPhone] Pro"), (1, f"{mera} (")]),    # nor with another kind of bracket
            # "]" closes "[" and takes "(" with it, so ")" has no pair; the same with the brackets the other way round
            ("A[(]\u0628)\u062a", [(0, "A[(]"), (1, "\u0628)\u062a")]),
            ("A([)\u0628)\u062a", [(0, "A([)"), (1, "\u0628)\u062a")]),
            # a zero-width space alone in an embedding makes a run of its own, which Unicode's algorithm does not
            # have and which changes what the steps before the rule decide: such a line is left as it was
            ("A[\u202a\u200b\u202c(]\u0628)\u062a", [(0, "A["), (0, "\u200b"), (0, "(]"), (1, "\u0628)\u062a")]),
            ("A(\u0628\u202b\u200b\u202c)\u062a", [(0, "A("), (1, "\u0628\u200b)\u062a")]),
            ("\u202b\u200b\u202c1(1)]", [(0, "1"), (1, "("), (0, "1"), (1, "\u200b"), (0, ")]")]),
            ("a (\u0661) b", [(0, "a ("), (0, "\u0661"), (0, ") b")]),
            ("(\u0661)", [(0, "("), (0, "\u0661"), (0, ")")]),      # nothing before the pair: the line's direction
            # the pair's own run gives the direction to look for inside it, not the run before
            ("a\u202b\u05d0\u202c(b) T", [(0, "a"), (1, "\u05d0"), (0, "(b) T")]),
            ("(\u0661\u0300)", [(0, "("), (0, "\u0661\u0300"), (0, ")")]),      # a mark not right after a bracket
            # a bracket under an override is a letter, not a bracket, so the other one has no pair
            ("\u202d2(\u202c\u202a\u0628\u0661 )\u05d0", [(0, "2("), (1, " )\u05d0"), (0, "\u0661"), (1, "\u0628")]),
            ("a\u202a\u05d0(\u05d0\u202c\u202d)b\u202c", [(0, "a"), (1, "\u05d0(\u05d0"), (0, ")b")]),
            ("A\u202e(\u202c\u202bA)b", [(0, "A"), (0, "A)b"), (1, "(")]),
            # text nested to level 60 or deeper, where the module's levels stop following Unicode's, is left as it was
            ("\u202b" * 30 + "\u0628(\u202ba)b", [(0, "a)b"), (1, "\u0628(")]),
            ("\u202a" * 30 + "A(\u202a\u0628)\u062a", [(0, "A("), (1, "\u0628)\u062a")]),
            # guillemets are drawn mirrored, but they are not brackets, so the rule does not pair them
            (f"{mera} \u00abbook\u00bb x", [(0, "book\u00bb x"), (1, f"{mera} \u00ab")]),
            # nothing with a direction inside the pair: the rule decides nothing, the brackets go with their neighbours
            (f"{mera} a () b", [(0, "a () b"), (1, f"{mera} ")]),
            ("\u0628 a () \u062a", [(1, " () \u062a"), (0, "a"), (1, "\u0628 ")]),
            # with 63 brackets open, one more ends the pairing and the line has no pairs at all (BD16, as worded since
            # Unicode 15.1): "(a)", which comes before them, is left as it was too
            (f"{mera} (a) b {mera} " + "(" * 63 + " (c) d", [
                (0, "c) d"), (1, f" {mera} " + "(" * 63 + " ("), (0, "a) b"), (1, f"{mera} (")]),
            ("(" * 64 + "A(\u0628)\u062a", [(0, "(" * 64 + "A("), (1, "\u0628)\u062a")]),        # nor a pair after them
        ]:
            with self.subTest(line=ascii(line[:24])):
                self.assertEqual(list(title.directions(line)), runs)
        # a bracket opened on one line and closed on the next: each line is laid out as it would be alone
        faces = title.fonts()

        def glyphs(text):
            return [[glyph[1] for glyph in line] for line in title.layout(text, faces)[0]]
        self.assertEqual(glyphs(f"{salam} (World\nWorld) World"), glyphs(f"{salam} (World") + glyphs("World) World"))

    def test_bracketed_words_are_drawn_in_reading_order(self):
        # from the left: "Pro", a space and the bracket that closes (drawn mirrored, so the glyph of "("), "World",
        # then the right-to-left run in the Arabic font: the bracket that opens (mirrored), a space, the word
        drawn = [(name, [g.codepoint for g in buf.glyph_infos])
                 for name, buf in title.runs("\u0633\u0644\u0627\u0645 (World) Pro", title.fonts())]
        self.assertEqual(drawn, [("NotoSans.ttf", [51, 85, 82]), ("NotoSans.ttf", [3, 11]),
                                 ("NotoSans.ttf", [58, 82, 85, 79, 71]),
                                 ("Vazirmatn.ttf", [538, 592, 718, 1302, 1218])])

    def test_zero_width_after_a_bracket_stays_with_its_resolved_direction(self):
        for mark in ("\u200b", "\u200d", "\ufeff"):
            line = f"\u05d0a(2){mark}\u0661"
            with self.subTest(mark=ascii(mark)):
                self.assertEqual(list(title.directions(line)), [(0, f"a(2){mark}\u0661"), (1, "\u05d0")])

    def test_a_zero_width_character_does_not_split_a_number(self):
        # A zero-width character after a separator used to count as a second separator, so the number fell into parts
        # that ran from right to left. Runs as in the bracket tests, each in the order python-bidi's Rust engine gives.
        tarikh, qeemat, waqt = "\u062a\u0627\u0631\u06cc\u062e", "\u0642\u06cc\u0645\u062a", "\u0648\u0642\u062a"
        version = "\u0648\u0631\u0698\u0646"
        lines = [
            (f"{tarikh} 12/\u200b05/2026", [(0, "12/\u200b05/2026"), (1, f"{tarikh} ")]),
            (f"{qeemat} 2,\u200c000", [(0, "2,\u200c000"), (1, f"{qeemat} ")]),
            (f"{waqt} 3:\u200b45", [(0, "3:\u200b45"), (1, f"{waqt} ")]),
            (f"{version} 1.\u200c2.3", [(0, "1.\u200c2.3"), (1, f"{version} ")]),
            (f"{qeemat} 2\u202f\u200b000", [(0, "2\u202f\u200b000"), (1, f"{qeemat} ")]),      # a narrow space
            # the line reads from the left, the number still follows right-to-left text
            (f"LIVE {tarikh} 12/\u200b05", [(0, "LIVE "), (0, "12/\u200b05"), (1, f"{tarikh} ")]),
            (f"12-\u200b05 {tarikh}", [(1, f" {tarikh}"), (0, "12-\u200b05")]),
            (f"{tarikh} 12/\u200b\u200c05", [(0, "12/\u200b\u200c05"), (1, f"{tarikh} ")]),      # two in a row
            (f"{tarikh} \u0661\u0662/\u200b\u0660\u0665", [(0, "\u0661\u0662/\u200b\u0660\u0665"), (1, f"{tarikh} ")]),
            # another one at the very start of the line, as a byte order mark comes with pasted text
            (f"\ufeff{tarikh} 12/\u200b05", [(0, "12/\u200b05"), (1, f"\ufeff{tarikh} ")]),
            # every character of Unicode's class BN counts, such as the invisible separator and a control character
            ("\u06281/\u20632", [(0, "1/\u20632"), (1, "\u0628")]),
            ("\u06281/\x7f2", [(0, "1/\x7f2"), (1, "\u0628")]),
            # after a Hebrew letter, with no letter at all, and inside brackets
            ("\u05d0 1/\u200b2", [(0, "1/\u200b2"), (1, "\u05d0 ")]),
            ("\u0661/\u200b\u0662", [(0, "\u0661/\u200b\u0662")]),
            (f"{tarikh} (12/\u200b05)", [(1, ")"), (0, "12/\u200b05"), (1, f"{tarikh} (")]),
            # a direction mark is not one of the controls that keep the old step
            (f"{tarikh}\u200f 12/\u200b05", [(0, "12/\u200b05"), (1, f"{tarikh}\u200f ")]),
        ]
        # the soft hyphen, the word joiner, the byte order mark and the zero-width joiner are the same to the ordering
        lines += [(f"{qeemat} 2,{mark}000", [(0, f"2,{mark}000"), (1, f"{qeemat} ")])
                  for mark in "\u00ad\u2060\ufeff\u200d"]
        for line, runs in lines:
            with self.subTest(line=ascii(line)):
                self.assertEqual(list(title.directions(line)), runs)

    def test_titles_a_zero_width_character_already_left_in_order(self):
        tarikh, wish = "\u062a\u0627\u0631\u06cc\u062e", "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
        for line, runs in [
            # a separator with no number after it stays apart from the number before it
            (f"1,\u200b {tarikh}", [(1, f",\u200b {tarikh}"), (0, "1")]),
            (f"{tarikh} a,\u200bb", [(0, "a,\u200bb"), (1, f"{tarikh} ")]),
            # before a separator, inside a word, at the start and at the end of the line
            (f"{tarikh} 12\u200b/05", [(0, "12\u200b/05"), (1, f"{tarikh} ")]),
            (f"{wish} 2026", [(0, "2026"), (1, f"{wish} ")]),
            (f"\u200b12/05 {tarikh}", [(1, f" {tarikh}"), (0, "12/05"), (1, "\u200b")]),
            (f"{tarikh} 12/05\u200b", [(1, "\u200b"), (0, "12/05"), (1, f"{tarikh} ")]),
            # after a currency or percent sign, which Unicode does not join to a number that follows Arabic letters
            (f"{tarikh} $\u200b5", [(0, "5"), (1, f"{tarikh} $\u200b")]),
            (f"{tarikh} 5\u200b%", [(1, "%"), (0, "5\u200b"), (1, f"{tarikh} ")]),
            ("\u200bLIVE 12/05", [(0, "\u200bLIVE 12/05")]),
            ("\u0628a\u200bb", [(0, "a\u200bb"), (1, "\u0628")]),         # between Latin letters after an Arabic one
            ("\u200b", [(0, "\u200b")]),
            # A line with embedding or override controls is left exactly as it was. With them the module's runs are
            # not always Unicode's: a zero-width character alone or first in an embedding counts as a letter of the
            # embedding's direction, so does one under an override, and past level 60 the levels differ. The first
            # three are in Unicode's order only as long as the number stays in parts.
            ("\u0628\u202b\u200b\u202c1-\u200b2",
             [(0, "2"), (1, "-\u200b"), (1, "\u200b"), (0, "1"), (1, "\u0628")]),
            ("\u202b\u0628\u202c\u202e\u200b\u202c\u202b1-\u200b2\u202c",
             [(0, "2"), (1, "-\u200b"), (0, "1"), (1, "\u0628\u200b")]),
            ("\u202b" * 31 + "1/\u200b\u202b2" + "\u202c" * 32, [(0, "2"), (1, "/\u200b"), (0, "1")]),
            (f"\u202b{tarikh} 12/\u200b05\u202c", [(0, "05"), (1, "/\u200b"), (0, "12"), (1, f"{tarikh} ")]),
            *[(f"{tarikh} 12/\u200b05{control}", [(0, "05"), (1, "/\u200b"), (0, "12"), (1, f"{tarikh} ")])
              for control in "\u202a\u202b\u202c\u202d\u202e"],       # each of the five, also with nothing after it
            (f"a\u200b\u202b{tarikh} 12/\u200b05\u202c",
             [(0, "a\u200b"), (0, "05"), (1, "/\u200b"), (0, "12"), (1, f"{tarikh} ")]),
            (f"\u202e1/\u200b2\u202c {tarikh}", [(1, f" {tarikh}"), (1, "1/\u200b2")]),
            ("\u202b1/\u200b2", [(0, "2"), (1, "/\u200b"), (0, "1")]),        # the control is the very first character
            # a mark that can be seen does count as a second separator, in Unicode's rules too
            (f"{tarikh} 12/\u030105", [(0, "05"), (1, "/\u0301"), (0, "12"), (1, f"{tarikh} ")]),
            ("\u0301\u0628", [(1, "\u0301\u0628")]),                     # a mark that starts the line
        ]:
            with self.subTest(line=ascii(line)):
                self.assertEqual(list(title.directions(line)), runs)

    def test_a_number_with_a_zero_width_character_is_drawn_like_the_number(self):
        faces = title.fonts()
        qeemat = "\u0642\u06cc\u0645\u062a"

        def drawn(text):        # run by run: the font, and the glyphs that take room with the room they take
            return [(name, [(info.codepoint, place.x_advance)
                            for info, place in zip(buf.glyph_infos, buf.glyph_positions) if place.x_advance])
                    for name, buf in title.runs(text, faces)]
        plain = drawn(f"{qeemat} 2,000")
        self.assertEqual([(name, len(glyphs)) for name, glyphs in plain], [("NotoSans.ttf", 5), ("Vazirmatn.ttf", 5)])
        self.assertEqual(drawn(f"{qeemat} 2,\u200c000"), plain)
        # with Persian digits the separator comes from their font, with or without the zero-width character
        persian = drawn(f"{qeemat} \u06f1\u06f2:\u06f3\u06f4")
        self.assertEqual([name for name, _ in persian], ["Vazirmatn.ttf", "Vazirmatn.ttf"])
        self.assertEqual(drawn(f"{qeemat} \u06f1\u06f2:\u200c\u06f3\u06f4"), persian)

    def test_isolates_are_refused_by_name(self):
        naya = "\u0646\u06cc\u0627"
        lines = [f"\u0645\u06cc\u0631\u0627 {mark}iPhone {naya}" for mark in "\u2066\u2067\u2068\u2069"]
        lines += [f"\u2067iPhone {naya}", f"{naya} iPhone\u2069"]      # one isolate, at the very start or end
        # under an override the ordering pass would not stop on them, and would draw them as if they were not there
        lines += ["\u202d\u2066a\u2069\u202c", "\u202e\u2067\u0628 a\u2069 b\u202c"]
        for line in lines:
            with self.subTest(line=ascii(line)), self.assertRaisesRegex(
                    ValueError, r"isolates \(U\+2066 to U\+2069\) are not supported\. Remove them from the title\."):
                title.render(line, None, 7, "top", (480, 270))

    def test_invalid_text(self):
        sample = FACE.parents[1] / "font" / "sample.ttf"
        with self.assertRaisesRegex(ValueError, "I .*L .*E "):
            title.render("TITLE", sample, 12, "center", (320, 180))
        for text, reason in [("天空", "天.*空"), ("   ", "Empty"), ("LONG TITLE", "Largest size")]:
            with self.assertRaisesRegex(ValueError, reason):
                title.render(text, None, 80, "center", (180, 180))

    def test_cut_and_flash(self):
        a = np.zeros((64, 64, 3), np.uint8)
        a[:, :32] = 150
        shot = Shot()
        for i, frame in enumerate([a, a + 80, a, np.roll(a, 25, axis=1)]):
            shot.check(preview(frame), i)
        shot.finish()
        shot.check(preview(np.full_like(a, 255)), 3.2)
        shot.check(preview(np.roll(a, 25, axis=1)), 3.4)
        self.assertTrue(shot.flash)
        shot.check(preview(np.full_like(a, [255, 0, 0])), 4)
        with self.assertRaisesRegex(ValueError, "Cut at 4.000s"):
            shot.finish()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()

    def run_title(self, path, **settings):
        return adapter.behind_subject(str(path), settings, str(self.folder))

    def test_face(self):
        outputs = self.run_title(FACE)
        report = json.loads(Path(outputs["report"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(report["camera"], "still")
        self.assertGreater(report["max_hidden"], 0)
        self.assertEqual(report["end"], 3)
        self.assertFalse(outputs["video"]["props"]["has_audio"])

    def test_a_title_with_isolates_gets_a_message_about_the_title(self):
        text = "\u0645\u06cc\u0631\u0627 \u2068iPhone\u2069 \u0646\u06cc\u0627"
        with self.assertRaises(adapter.ProviderError) as stopped:
            self.run_title(FACE, text=text, size=7, position="top")
        self.assertEqual(stopped.exception.code, "input.invalid")
        self.assertIn("isolates", stopped.exception.message)
        self.assertIn("title", stopped.exception.fix)
        self.assertFalse((self.folder / "video.mp4").exists())

    def test_audio_timing_repeatability(self):
        path = self.folder / "سفر کوتاه.mp4"
        subprocess.run([matting.ffmpeg(), "-v", "error", "-i", str(FACE), "-f", "lavfi", "-i",
                        "sine=440:d=0.4", "-vf", "crop=240:270:0:0", "-t", "0.4", str(path)], check=True)
        files = []
        for _ in range(2):
            out = self.run_title(path, follow_camera=False, start=.05, end=.3)
            files.append(Path(out["video"]["path"]).read_bytes())
            with av.open(out["video"]["path"]) as clip:
                self.assertEqual(len(clip.streams.audio), 1)
                self.assertEqual(clip.streams.video[0].frames, 6)
                self.assertAlmostEqual(clip.duration / av.time_base, .4, places=2)
        self.assertEqual(*files)

    def ffmpeg(self, *args):
        subprocess.run([matting.ffmpeg(), "-y", "-v", "error", *map(str, args)], check=True)

    def picture(self, path):
        raw = subprocess.run([matting.ffmpeg(), "-v", "error", "-i", str(path), "-frames:v", "1", "-sws_flags",
                              "bicubic+accurate_rnd+full_chroma_int+full_chroma_inp", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(270, 480, 3).astype(float)

    def test_colours_stay_the_same_away_from_the_title(self):
        for matrix, reach in (("bt709", "tv"), ("smpte170m", "tv"), ("bt709", "pc")):
            with self.subTest(matrix=matrix, reach=reach):
                path = self.folder / "colour.mp4"
                self.ffmpeg("-i", FACE, "-t", "0.2", "-vf", f"scale=out_color_matrix={matrix}:out_range={reach}",
                            "-c:v", "libx264", "-crf", "12", "-colorspace", matrix, "-color_range", reach, path)
                out = self.run_title(path, text="A", size=5, position="top-left")
                change = self.picture(out["video"]["path"]) - self.picture(path)
                self.assertLess(np.abs(change[60:].mean(axis=(0, 1))).max(), 1)

    def test_late_picture_stays_in_step_with_the_sound(self):
        path = self.folder / "late.mkv"
        self.ffmpeg("-itsoffset", "0.4", "-t", "0.2", "-i", FACE, "-f", "lavfi", "-i", "sine=440:d=0.8",
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", path)
        with av.open(self.run_title(path, text="A")["video"]["path"]) as clip:
            first = next(clip.decode(video=0))
            self.assertAlmostEqual(first.time, .4, delta=.05)

    def test_a_title_in_an_old_alphabet_does_not_stop_a_clip(self):
        path = self.folder / "titled.mp4"
        self.ffmpeg("-i", FACE, "-t", "0.2", "-metadata", "title=Cafe holiday", path)
        data = path.read_bytes()
        self.assertIn(b"Cafe holiday", data)
        path.write_bytes(data.replace(b"Cafe holiday", b"Caf\xe9 holiday"))
        self.assertTrue(Path(self.run_title(path)["video"]["path"]).is_file())

    def test_a_clip_cut_without_encoding_is_accepted(self):
        path = self.folder / "cut.mp4"
        self.ffmpeg("-ss", "0.6", "-i", FACE, "-t", "0.4", "-c", "copy", path)
        with av.open(str(path)) as clip:
            count = sum(1 for _ in clip.decode(video=0))
            self.assertLess(count, clip.streams.video[0].frames)       # the file holds pictures that are not shown
        with av.open(self.run_title(path, text="A")["video"]["path"]) as clip:
            self.assertEqual(clip.streams.video[0].frames, count)

    def test_hdr_and_damaged_files_are_refused(self):
        path = self.folder / "hdr.mp4"
        self.ffmpeg("-i", FACE, "-t", "0.2", "-c:v", "libx264", "-bsf:v",
                    "h264_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9", path)
        with self.assertRaisesRegex(adapter.ProviderError, "HDR.*PQ"):
            self.run_title(path)
        path = self.folder / "whole.mkv"
        self.ffmpeg("-i", FACE, "-c", "copy", path)
        path.write_bytes(path.read_bytes()[:-3000])
        with self.assertRaises(adapter.ProviderError):
            self.run_title(path, text="A")
        self.assertFalse((self.folder / "video.mp4").exists())

    def test_no_person_and_times(self):
        path = self.folder / "wall.mp4"
        subprocess.run([matting.ffmpeg(), "-v", "error", "-f", "lavfi", "-i",
                        "color=gray:s=160x96:r=10:d=0.3", str(path)], check=True)
        for settings, reason in [({}, "No person"), (dict(start=1), "Start earlier"),
                                 (dict(start=.2, end=.1), "Invalid times")]:
            with self.assertRaisesRegex(adapter.ProviderError, reason):
                self.run_title(path, **settings)
        path.write_bytes(path.read_bytes()[:50])
        with self.assertRaises(adapter.ProviderError):
            self.run_title(path)

    def test_long_video(self):
        path = self.folder / "long.mp4"
        subprocess.run([matting.ffmpeg(), "-v", "error", "-f", "lavfi", "-i",
                        "color=gray:s=160x96:r=1/10:d=310", str(path)], check=True)
        with self.assertRaisesRegex(adapter.ProviderError, "five minutes"):
            self.run_title(path)


if __name__ == "__main__":
    unittest.main()
