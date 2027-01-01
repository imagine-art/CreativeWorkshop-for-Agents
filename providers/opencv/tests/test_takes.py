"""Takes are one drawn shot damaged in known ways, so the right order is known before measuring."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402
import takes  # noqa: E402
from surface import ffmpeg  # noqa: E402

FRAMES, FPS = 36, 24


def shot(sway=0, soft=0.0, flicker=0, contrast=1.0, step=3, odd=(), held=(), cut=None):
    rng = np.random.default_rng(4)
    wall = cv2.resize(rng.integers(50, 190, (24, 40, 3), np.uint8), (400, 240), interpolation=cv2.INTER_NEAREST)
    pictures = []
    for i in range(FRAMES):
        at = next((h[0] for h in held if i in h), i)
        dx, dy = (round(sway * np.sin(at * 2.1)), round(sway * np.cos(at * 1.7))) if sway else (0, 0)
        picture = wall[20 + dy:200 + dy, 40 + dx:360 + dx].copy()
        cv2.circle(picture, (60 + at * step, 90), 26, (20, 30, 60), -1)
        if soft:
            picture = cv2.GaussianBlur(picture, (0, 0), soft)
        value = (picture.astype(np.float32) - 120) * contrast + 120 + flicker * (i % 2)
        picture = np.clip(value, 0, 255).astype(np.uint8)
        if i in odd:
            picture = 255 - picture
        if cut is not None and i >= cut:
            picture = picture[:, ::-1] // 2
        pictures.append(picture)
    return pictures


def save(folder, name, pictures, volume=None):
    out = os.path.join(folder, name)
    sound = []
    if volume is not None:
        tone = os.path.join(folder, "tone.wav")
        t = np.arange(int(FRAMES / FPS * 48000)) / 48000
        with wave.open(tone, "wb") as file:
            file.setnchannels(1), file.setsampwidth(2), file.setframerate(48000)
            file.writeframes((np.clip(volume * np.sin(2 * np.pi * 330 * t), -1, 1) * 32767).astype("<i2").tobytes())
        sound = ["-i", tone, "-c:a", "pcm_s16le"]
    height, width = pictures[0].shape[:2]
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                    "-r", str(FPS), "-i", "-", *sound, "-c:v", "ffv1", out],
                   input=b"".join(p.tobytes() for p in pictures), check=True)
    return out


def pack(folder, files, name="takes.zip"):
    out = os.path.join(folder, name)
    with zipfile.ZipFile(out, "w") as archive:
        for file in files:
            archive.write(file, os.path.basename(file)) if isinstance(file, str) else archive.writestr(*file)
    return out


def run(folder, archive, reference=None, **settings):
    extra = {"reference": reference} if reference else {}
    made = adapter.compare_takes(archive, settings, folder, **extra)
    with open(made["report"]["path"], encoding="utf-8") as file:
        return json.load(file), made


class CompareTakes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.dir = cls.box.name
        damage = {"clean": {}, "soft": {"soft": 2.0}, "shaky": {"sway": 7}, "flicker": {"flicker": 25},
                  "odd": {"odd": (12, 25)}, "burnt": {"contrast": 4.0}}
        cls.takes = {name: save(cls.dir, f"{name}.mkv", shot(**kind)) for name, kind in damage.items()}
        cls.report, cls.made = run(cls.dir, pack(cls.dir, cls.takes.values()))
        cls.rows = {row["take"][:-4]: row for row in cls.report["ranking"]}

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def refused(self, code, archive, **settings):
        with self.assertRaises(adapter.ProviderError) as caught:
            run(self.dir, archive, **settings)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)

    def test_undamaged_take_wins_and_each_damage_is_named(self):
        self.assertEqual(self.report["best"], ["clean.mkv"])
        self.assertEqual(self.rows["clean"]["reasons"], [])
        for name, measure in {"soft": "sharpness", "shaky": "steadiness", "flicker": "flicker",
                              "odd": "glitches", "burnt": "exposure"}.items():
            with self.subTest(name):
                scores = self.rows[name]["scores"]
                self.assertEqual(scores[measure], min(scores.values()))
                self.assertLess(scores[measure], 40)
        self.assertEqual(self.rows["odd"]["odd_frames"], [12, 25])

    def test_more_damage_ranks_lower(self):
        files = [save(self.dir, f"blur{i}.mkv", shot(soft=size)) for i, size in enumerate((0.0, 1.5, 2.5, 4.0))]
        report, _ = run(self.dir, pack(self.dir, files[::-1]))
        self.assertEqual([row["take"] for row in report["ranking"]], [f"blur{i}.mkv" for i in range(4)])

    def test_distinct_takes_cannot_share_a_preview_name(self):
        with open(self.takes["clean"], "rb") as clean, open(self.takes["soft"], "rb") as soft:
            files = [("day/shot.mkv", clean.read()), ("day\\shot.mkv", soft.read())]
        why = self.refused("input.unsuitable", pack(self.dir, files, "duplicate.zip"))
        self.assertIn("day/shot.mkv", why)

    def test_order_in_the_archive_changes_nothing(self):
        report, made = run(self.dir, pack(self.dir, list(self.takes.values())[::-1], "reversed.zip"))
        self.assertEqual(report, self.report)
        picture = cv2.imread(made["overview"]["path"])
        self.assertEqual((picture.shape[1], picture.shape[0]),
                         (made["overview"]["props"]["width"], made["overview"]["props"]["height"]))

    def test_equal_takes_share_first_place(self):
        with open(self.takes["clean"], "rb") as file:
            same = file.read()
        report, _ = run(self.dir, pack(self.dir, [("b.mkv", same), ("a.mkv", same), self.takes["soft"]]))
        self.assertEqual(report["best"], ["a.mkv", "b.mkv"])
        self.assertEqual([row["rank"] for row in report["ranking"]], [1, 1, 3])

    def test_a_close_call_is_explained_by_its_largest_difference(self):
        even = {name: 1.0 for name in takes.MEASURES}
        def ranked(priorities=(), **worse):
            rows = [{"take": "b.mkv", "measures": even | {"glitches": 0.0} | worse},
                    {"take": "a.mkv", "measures": even | {"glitches": 0.0}}]
            takes.rank(rows, priorities)
            return rows
        first, second = ranked(glitches=0.1)                # one fault in ten seconds
        self.assertEqual((first["take"], first["rank"], first["reasons"]), ("a.mkv", 1, []))
        self.assertEqual((second["rank"], second["score"], second["scores"]["glitches"]), (2, 99, 90))
        self.assertEqual(second["reasons"], [takes.MEASURES["glitches"][1] + " (0.1 against 0)"])
        self.assertEqual([(row["rank"], row["reasons"]) for row in ranked()], [(1, []), (1, [])])
        self.assertTrue(all("closest" not in row for row in (first, second)))

    def test_contrast_is_not_sharpness_and_a_pan_is_not_shake(self):
        plain, _ = takes.measure(self.takes["clean"])
        strong, _ = takes.measure(save(self.dir, "strong.mkv", shot(contrast=1.5)))
        self.assertAlmostEqual(plain["measures"]["sharpness"], strong["measures"]["sharpness"], delta=0.1)
        wall = shot()[0]
        wide = np.hstack([wall, wall[:, ::-1], wall])
        pan = save(self.dir, "pan.mkv", [wide[:, i * 4:i * 4 + 320] for i in range(FRAMES)])
        self.assertLess(takes.measure(pan)[0]["measures"]["steadiness"], 0.1)

    def test_stalls_and_cuts_are_found_but_drawing_on_twos_is_not_a_fault(self):
        stall, _ = takes.measure(save(self.dir, "stall.mkv", shot(step=5, held=[range(14, 18)])))
        self.assertEqual(stall["repeated_frames"], [15, 16, 17])
        twos, _ = takes.measure(save(self.dir, "twos.mkv", shot(step=5, held=[(i, i + 1) for i in range(0, FRAMES, 2)])))
        self.assertEqual(twos["repeated_frames"], [])
        cut = save(self.dir, "cut.mkv", shot(cut=20))
        report, _ = run(self.dir, pack(self.dir, [cut, self.takes["clean"]]), reject_if="jumps")
        self.assertEqual(report["best"], ["clean.mkv"])
        self.assertEqual(report["rejected"][0]["jumps"], [20])

    def test_clipped_sound_and_a_silent_take(self):
        good = save(self.dir, "good.mkv", shot(), volume=0.5)
        loud = save(self.dir, "loud.mkv", shot(), volume=2.0)
        report, _ = run(self.dir, pack(self.dir, [loud, good]))
        self.assertEqual(report["best"], ["good.mkv"])
        self.assertIn("clipped sound", report["ranking"][1]["reasons"][0])
        report, _ = run(self.dir, pack(self.dir, [loud, good, self.takes["clean"]]))
        self.assertNotIn("sound", report["measures_used"])
        self.assertEqual(report["left_out"], [{"measure": "sound", "not_measured_in": ["clean.mkv"]}])
        report, _ = run(self.dir, pack(self.dir, [loud, good]), reject_if="clipped-sound")
        self.assertEqual(report["rejected"][0]["take"], "loud.mkv")

    def test_reference_and_priorities_change_the_order(self):
        blue = save(self.dir, "blue.mkv", [np.clip(p.astype(int) + (60, 0, -60), 0, 255).astype(np.uint8) for p in shot()])
        guide = os.path.join(self.dir, "guide.png")
        cv2.imwrite(guide, shot()[0])
        report, _ = run(self.dir, pack(self.dir, [blue, self.takes["soft"]]), guide, priorities="reference")
        self.assertEqual(report["best"], ["soft.mkv"])
        report, _ = run(self.dir, pack(self.dir, [blue, self.takes["soft"]]), guide, priorities="sharpness")
        self.assertEqual(report["best"], ["blue.mkv"])

    def test_unreadable_takes_are_listed_and_too_few_are_refused(self):
        broken = ("broken.mp4", b"not a video")
        report, _ = run(self.dir, pack(self.dir, [*list(self.takes.values())[:2], broken, ("notes.txt", b"hi")]))
        self.assertEqual({item["file"] for item in report["skipped"]}, {"broken.mp4", "notes.txt"})
        self.assertIn("found 1", self.refused("input.unsuitable", pack(self.dir, [self.takes["clean"], broken])))
        self.refused("input.unreadable", self.takes["clean"])

    def test_wrong_settings_are_refused(self):
        archive = pack(self.dir, list(self.takes.values())[:2])
        self.assertIn("acting", self.refused("input.unsuitable", archive, priorities="acting"))
        self.refused("input.unsuitable", archive, reject_if="ugly")
        self.refused("input.unsuitable", archive, priorities="reference")

    def test_names_in_the_archive_never_become_paths(self):
        with open(self.takes["clean"], "rb") as file:
            data = file.read()
        report, _ = run(self.dir, pack(self.dir, [("../../escape.mkv", data), self.takes["soft"]]))
        self.assertEqual(report["best"], ["../../escape.mkv"])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "..", "..", "escape.mkv")))


if __name__ == "__main__":
    unittest.main()
