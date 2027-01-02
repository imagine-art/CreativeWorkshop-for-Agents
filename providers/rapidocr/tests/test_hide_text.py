"""Covering private text in screenshots. Every name, address and number here is made up."""
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402
import hide_text  # noqa: E402

PHONE, EMAIL, ID, CARD = "0300-1234567", "sana.demo@example.com", "35202-1234567-1", "4111 1111 1111 1111"
SECRETS = (PHONE, EMAIL, ID, CARD)
ROWS = [("Call ", PHONE, " today"), ("Email: ", EMAIL, ""), ("CNIC ", ID, ""), ("Card ", CARD, " exp 09/29")]
IBAN = "PK36 SCBL 0000 0011 2345 6702"
ALL = {"emails": 1, "phones": 1, "id_numbers": 1, "cards": 1, "bank_accounts": 0}


class HideTextTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def draw(self, rows=ROWS, size=24, paper="white", ink="black", mode="RGB", canvas=(620, 230), spacing=1.9):
        """The picture, and where the ink of each private text and of the other text is."""
        font = ImageFont.load_default(size)
        picture = Image.new(mode, canvas, paper)
        private, other = Image.new("L", canvas), Image.new("L", canvas)
        for i, row in enumerate(rows):
            x, y = 24, 20 + round(i * size * spacing)
            for j, text in enumerate(row):
                ImageDraw.Draw(picture).text((x, y), text, fill=ink, font=font)
                ImageDraw.Draw(private if j % 2 else other).text((x, y), text, fill=255, font=font)
                x += font.getlength(text)
        return picture, np.asarray(private) > 40, np.asarray(other) > 40

    def hide(self, picture, name="in.png", settings=None, **options):
        path = os.path.join(self.tmp, name)
        picture.save(path, **options)
        made = adapter.invoke({"capability": "image.privacy.hide-text@1", "inputs": {"image": {"path": path}},
                               "settings": settings or {}, "output_dir": self.tmp})["outputs"]["image"]
        with Image.open(made["path"]) as result:
            result.load()
            return result, made

    def assertCovered(self, result, private):
        pixels = np.asarray(result.convert("RGBA"))[private]
        self.assertTrue((pixels == (0, 0, 0, 255)).all(), "private text is still in sight")

    def test_light_dark_and_small_text_is_covered_and_counted(self):
        for name, look in {"light": {}, "dark": {"paper": (18, 18, 18), "ink": (220, 220, 220)},
                           "small": {"size": 11, "canvas": (330, 110)}}.items():
            with self.subTest(name):
                picture, private, other = self.draw(**look)
                result, made = self.hide(picture)
                self.assertCovered(result, private)
                self.assertEqual(made["props"]["hidden"], ALL)
                self.assertEqual((result.size, made["props"]["width"]), (picture.size, picture.width))
                changed = (np.asarray(result) != np.asarray(picture)).any(axis=2)
                self.assertLess(changed[other].mean(), 0.2)         # the words around them stay

    def test_numbers_that_continue_on_the_next_line(self):
        picture, private, _ = self.draw([("Call me at ", "0300-"), ("", "1234567", " ok"), ("",),
                                         ("Card ", "4111 1111"), ("", "1111 1111", " thanks"), ("",),
                                         ("CNIC ", "35202-1234"), ("", "567-1", " end"), ("",),
                                         ("IBAN: ", "PK36 SCBL 0000"), ("", "0011 2345 6702", " bye")],
                                        size=22, canvas=(420, 560), spacing=2)
        result, made = self.hide(picture)
        self.assertCovered(result, private)
        self.assertEqual(made["props"]["hidden"], {**ALL, "emails": 0, "bank_accounts": 1})

    def test_long_emails_spelled_out_emails_and_bank_accounts(self):
        picture, private, _ = self.draw([("Write to ", "sana.demo.the.very.long"), ("", "name@example.com", " please"), ("",),
                                         ("or ", "sana [at] example [dot] com"), ("",), ("IBAN ", IBAN)], canvas=(620, 330))
        result, made = self.hide(picture)
        self.assertCovered(result, private)
        self.assertEqual(made["props"]["hidden"], {**dict.fromkeys(ALL, 0), "emails": 2, "bank_accounts": 1})

    def test_tilted_pictures_are_counted_right(self):
        picture, private, _ = self.draw()
        result, made = self.hide(picture.rotate(15, expand=True, fillcolor="white", resample=Image.Resampling.BICUBIC))
        turned = Image.fromarray(private).convert("L").rotate(15, expand=True, resample=Image.Resampling.BICUBIC)
        self.assertCovered(result, np.asarray(turned) > 100)
        self.assertEqual(made["props"]["hidden"], ALL)

    def test_a_screenshot_with_nothing_private_stays_the_same(self):
        picture, *_ = self.draw([("Order #48213 total Rs 45,300",), ("2026-01-14 10:30 to 01-12-2026 11:45",),
                                 ("thanks @ahmed. See you at 5",), ("Version 1.2.3.4, 50% off",)])
        result, made = self.hide(picture)
        self.assertTrue((np.asarray(result) == np.asarray(picture)).all())
        self.assertEqual(set(made["props"]["hidden"].values()), {0})
        self.assertIn("found nothing to hide", made["props"]["warnings"][0])
        self.assertIn("check the picture yourself", made["props"]["warnings"][0])

    def test_lines_below_each_other_are_not_mixed_up(self):
        picture, private, _ = self.draw([("01-12-2026 11:45",), ("2023202420252026",), ("",), ("", "ali@example.com"),
                                         ("", "hina@example.org")])
        result, made = self.hide(picture)
        self.assertCovered(result, private)
        self.assertEqual(made["props"]["hidden"], {**dict.fromkeys(ALL, 0), "emails": 2})
        self.assertTrue((np.asarray(result)[:100] == np.asarray(picture)[:100]).all())

    def test_only_the_chosen_kinds_are_covered(self):
        picture, private, _ = self.draw()
        result, made = self.hide(picture, settings={**dict.fromkeys(ALL, False), "cards": True})
        self.assertEqual(made["props"]["hidden"], {**dict.fromkeys(ALL, 0), "cards": 1})
        same = (np.asarray(result) == np.asarray(picture)).all(axis=2)
        self.assertTrue(same[:150].all())
        with self.assertRaisesRegex(ValueError, "switched off"):
            self.hide(picture, settings=dict.fromkeys(ALL, False))

    def test_the_report_and_the_file_never_hold_the_text_or_the_original(self):
        picture, private, _ = self.draw()
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", " ".join(SECRETS))
        exif = Image.Exif()
        exif[270] = PHONE
        _, made = self.hide(picture, pnginfo=info, exif=exif)
        with open(made["path"], "rb") as f:
            data = f.read()
        for secret in SECRETS:
            self.assertNotIn(secret, repr(made))
            self.assertNotIn(secret.encode(), data)
        with Image.open(made["path"]) as result:
            self.assertEqual((dict(result.getexif()), getattr(result, "text", {})), ({}, {}))
        self.assertIn("hid 1 email, 1 phone number, 1 ID number and 1 card number", made["props"]["warnings"][0])

    def test_turned_pictures_are_covered_to_the_end_of_the_number(self):
        for angle in (90, 180, 270):
            with self.subTest(angle=angle):
                picture, private, _ = self.draw()
                result, made = self.hide(picture.rotate(angle, expand=True))
                self.assertCovered(result, np.rot90(private, angle // 90))
                self.assertEqual(made["props"]["hidden"], ALL)

    def test_a_phone_photo_is_covered_where_viewers_show_it(self):
        picture, private, _ = self.draw()
        exif = Image.Exif()
        exif[274] = 6       # stored on its side
        result, _ = self.hide(picture.rotate(90, expand=True), "in.jpg", quality=95, exif=exif)
        self.assertEqual(result.size, picture.size)
        self.assertCovered(result, private)

    def test_see_through_pictures(self):
        for ink in ("white", "black"):
            with self.subTest(ink=ink):
                picture, private, _ = self.draw(paper=(0, 0, 0, 0), ink=ink, mode="RGBA")
                result, made = self.hide(picture)
                self.assertCovered(result, private)
                self.assertEqual(made["props"]["hidden"], ALL)
        erased, *_ = self.draw(mode="RGBA")
        erased.putalpha(0)              # nobody sees this text, but the file still has it
        result, _ = self.hide(erased)
        self.assertFalse(np.asarray(result)[..., :3].any())

    def test_a_tall_screenshot_is_read_at_full_size(self):
        rows = [(f"Message {i}",) for i in range(60)]
        rows[17], rows[58] = ("Call ", PHONE), ("Card ", CARD)          # one where two parts meet, one at the end
        picture, private, _ = self.draw(rows, canvas=(420, 2800))
        result, made = self.hide(picture)
        self.assertCovered(result, private)
        self.assertEqual(made["props"]["hidden"], {**ALL, "emails": 0, "id_numbers": 0})

    def test_an_animation_is_refused(self):
        picture, *_ = self.draw()
        with self.assertRaisesRegex(ValueError, "several pictures"):
            self.hide(picture, "in.gif", save_all=True, append_images=[Image.new("RGB", picture.size)])

    def test_it_stops_when_text_can_still_be_read_after_covering_it(self):
        def stubborn(picture, **_):
            box = [[30, 30], [300, 30], [300, 60], [30, 60]]
            return [[box, PHONE, 0.9, [box] * len(PHONE)]], None
        stubborn.get_crop_img_list = lambda picture, _: [picture]
        stubborn.text_cls = lambda pictures: (pictures, [("0", 1.0)], 0)
        picture, *_ = self.draw()
        path = os.path.join(self.tmp, "in.png")
        picture.save(path)
        with self.assertRaisesRegex(ValueError, "still be read") as caught:
            hide_text.hide(path, {}, self.tmp, stubborn, None)
        self.assertNotIn(PHONE, str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "hidden.png")))

    def test_a_date_above_an_email_is_not_part_of_it(self):
        text = "2026-01-14\nsana.demo@example.com"
        self.assertEqual(hide_text.find(text), [("emails", 11, len(text))])
        self.assertEqual(hide_text.find("on-2026-01-14\nsana.demo@example.com")[0][1], 14)

    def test_a_card_with_a_phone_shaped_suffix(self):
        number = "4000 0025 0000 3155"
        self.assertEqual(hide_text.find(number), [("cards", 0, len(number))])
        self.assertEqual(hide_text.find("09:00 2026-01-15"), [])
        self.assertEqual(hide_text.find("09:002026-01-15"), [])
        picture, private, _ = self.draw([("Card ", number)], ink="blue", canvas=(400, 400))
        result, made = self.hide(picture, settings={**dict.fromkeys(ALL, False), "cards": True})
        self.assertCovered(result, private)
        self.assertEqual(made["props"]["hidden"], {**dict.fromkeys(ALL, 0), "cards": 1})

    def test_what_counts_as_private(self):
        private = {
            "emails": ["Email:sana.demo@example.com", "sana.demo @ example.com", "sana@exam\nple.com", "sana.demo@exa...",
                       "sana.demoGexample.com", "sana[at]example[dot]com", "sana.demo(at)example.com", "sana at example dot com",
                       "sana.demo.the.very.long\nname@example.com"],
            "bank_accounts": [IBAN, "IBAN:PK36SCBL0000001123456702", "PK36 SCBL 0000 0011\n2345 6702",
                              "PK36SCBL000001123456702", "GB82WEST12345698765432", "DE89 3704 0044 0532 0130 00"],
            "phones": ["0300-1234567", "Call0300-12345670r+923217654321", "0300 1234567", "+92 (0)300 1234567",
                       "0092 300 1234567", "923001234567", "0300-123\n4567", "042-35761234", "021 1234 5678",
                       "+44 7700 900123", "(555) 010-1234", "O300-1234567", "111-222-333"],
            "id_numbers": ["35202-1234567-1", "3520212345671", "35202 1234567 1", "35202-1234\n567-1"],
            "cards": ["4111 1111 1111 1111", "4111111111111111", "3782 822463 10005", "4111 1111\n1111 1111",
                      "4111 111 1111 1111", "4111 0300 1234 5678"]}
        for kind, texts in private.items():
            for text in texts:
                with self.subTest(text):
                    self.assertEqual({found[0] for found in hide_text.find(text)}, {kind})
        for text in ("Order 20260114 total Rs 45,300", "2026-01-14 10:30", "01-12-2026 10:30", "2023 2024 2025 2026",
                     "Rs 1,250,000.00", "thanks @ahmed. Ok", "follow @sana.official", "192.168.100.200", "www.example.com",
                     "see mail.Google.com", "meet at example street", "Flight PK304 at 10:30",
                     "2026-01-14\nOrder 48213", "sana.demo.the\nother one", "ISBN 978-0-306-40615-7"):
            with self.subTest(text):
                self.assertEqual(hide_text.find(text), [])


if __name__ == "__main__":
    unittest.main()
