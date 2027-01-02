"""Search promises: everyday words find the right utility first, and nothing pretends to fit.

An AI agent sees only the names and summaries search returns, so a wrong first answer, or an
unrelated list for something nobody has built, sends it down the wrong path.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "assembly"))
from compose import compose  # noqa: E402

FIRST = {
    "resize image": "image.geometry.resize",
    "resize a photo": "image.geometry.resize",
    "brighten a dark photo": "image.enhance.low-light",
    "photo too dark": "image.enhance.low-light",
    "convert nef to png": "image.format.develop-raw",
    "develop raw photo": "image.format.develop-raw",
    "make a crossword": "document.generate.crossword",
    "edit a photo with words": "image.generate.edit",
    "change a picture from an instruction": "image.generate.edit",
    "extend a photo beyond its edges": "image.generate.outpaint",
    "outpaint an image": "image.generate.outpaint",
    "make a square photo wider": "image.generate.outpaint",
    "inpaint an image": "image.generate.inpaint",
    "replace part of a picture with something else": "image.generate.inpaint",
    "erase something from a picture": "image.generate.inpaint",
    "make variations of a picture": "image.generate.variation",
    "image variations": "image.generate.variation",
    "generate alternatives to a design": "image.generate.variation",
    "generate a similar image": "image.generate.variation",
    "generate an image from text": "image.generate.from-text",
    "text to image generator": "image.generate.from-text",
    "make a picture from a description": "image.generate.from-text",
    "ai image generator": "image.generate.from-text",
    "make image smaller": ("image.geometry.resize", "image.compress.optimize", "image.compress.lossy",
                           "image.web.hero-compress", "image.compress.web-budget"),
    "merge pdfs": "document.pdf.merge",
    "combine pdf files": "document.pdf.merge",
    "text to speech": "audio.generate.speech",
    "make a voice-over from a script": "audio.generate.speech",
    "read text aloud": "audio.generate.speech",
    "convert text to audio": "audio.generate.speech",
    "turn text into speech": "audio.generate.speech",
    "voiceover": "audio.generate.speech",
    "make video vertical": ("video.transform.reframe", "video.transform.reframe-smart", "video.social.vertical-reel"),
    "blur faces in a video": "video.effects.blur-faces",
    "transparent signature from a photo": "image.background.signature",
    "remove paper background from signature": "image.background.signature",
    "caption my video": ("video.subtitle.burn-in", "video.subtitle.add-track", "video.social.post-kit"),
    "generate subtitles from a video": "video.subtitle.generate",
    "remove background": "image.background.remove",
    "remove the background from this photo": "image.background.remove",
    "photo to svg": ("image.vectorize.trace", "image.logo.from-photo"),
    "compress pdf": ("document.pdf.compress", "document.pdf.web-ready"),
    "video to gif": "video.format.to-animation",
    "GIF preview from video": "video.preview.keyframes-gif",
    "turn a video into a GIF": ("video.format.to-animation", "video.social.clip-to-gif"),
    "extract text from PDF": "document.extract.text",
    "what codec is this video": "media.probe.info",
    "show media info": "media.probe.info",
    "trim video": "video.timeline.trim",
    "remove noise from audio": "audio.restore.denoise",
    "clean up a voice recording": ("audio.restore.enhance-speech", "audio.podcast.clean-and-loud"),
    "remove background noise from speech": "audio.restore.enhance-speech",
    "separate vocals": "audio.separate.vocals",
    "remove vocals from a song": "audio.separate.vocals",
    "make an acapella": "audio.separate.vocals",
    "split a song into stems": "audio.separate.stems",
    "separate drums and bass": "audio.separate.stems",
    "stem separation": "audio.separate.stems",
    "transcribe audio": ("audio.transcribe.speech", "audio.transcribe.subtitles"),
    "speech to text": "audio.transcribe.speech",
    "convert speech to text": "audio.transcribe.speech",
    "turn speech into text": "audio.transcribe.speech",
    "voice to text": "audio.transcribe.speech",
    "plain text transcript": "audio.transcribe.text",
    "what language is spoken": "audio.transcribe.detect-language",
    "write subtitles from speech": "audio.transcribe.subtitles",
    "pdf to word": "document.convert.pdf-to-docx",
    "unlock pdf": "document.pdf.decrypt",
    "certificates from a list": "design.template.render",
    "fill a design from a csv": "design.template.render",
    "sign a pdf": "document.sign.apply",
    "remove exif from photo": "media.metadata.strip",
    "strip location from video": "media.metadata.strip",
    "remove gps from photo": ("media.metadata.strip", "image.privacy.clean-share"),
    "lottie to mp4": "animation.render.video",
    "lottie to json": "animation.lottie.convert",
    "lottie to tgs": "animation.lottie.convert",
    "export lottie frames": "animation.render.frames",
    "rig a character": ("animation.character.rig-after-effects", "animation.rig-2d.from-layers"),
    "generate a brick wall texture": "material.generate.procedural",
    "generate a wood texture": "material.generate.procedural",
    "render a 3d model": ("3d.render.still", "3d.render.turntable"),
    "3d model thumbnail": "3d.render.still",
    "turntable video": "3d.render.turntable",
    "unwrap a 3d model": "3d.uv.unwrap",
    "paint a 3d model": "3d.uv.unwrap",
    "shadow art": "vector.convert.shadow-sculpture",
    "object with different shadows": "vector.convert.shadow-sculpture",
    "fix stl for printing": ("3d.print.ready-mesh", "3d.mesh.repair"),
    "crop image": "image.geometry.crop",
    "upscale image": "image.enhance.upscale",
    "upscale a photo": "image.enhance.upscale",
    "increase image resolution": "image.enhance.upscale",
    "black and white photo": ("image.adjust.grayscale", "image.adjust.threshold"),
    "image.filter.blur": "image.filter.blur",
    "seamless background pattern": "color.generate.pattern",
    "make a paper model": "3d.format.papercraft",
    "edit several cameras": "video.timeline.multicam",
    "title behind a person": "video.effects.text-behind-subject",
    "straighten a crooked photo": "image.geometry.straighten",
    "brighten faces": "image.adjust.brighten-faces",
    "fix a blurry photo": "image.restore.deblur",
    "unblur a photo": "image.restore.deblur",
    "open a cut list in Premiere": "video.timeline.export-edit",
    "fix lens distortion": "image.restore.lens-correction",
    "fix barrel distortion": "image.restore.lens-correction",
    "remove chromatic aberration": "image.restore.lens-correction",
    "remove color fringes": "image.restore.lens-correction",
    "make a zine": "document.pdf.mini-zine",
    "fold a pdf into a mini zine": "document.pdf.mini-zine",
    "coloring page": "image.convert.coloring-page",
    "make a coloring page from a photo": "image.convert.coloring-page",
    "colouring page": "image.convert.coloring-page",
    "photo to coloring book page": "image.convert.coloring-page",
}
NEAR_THE_TOP = {
    "turn a 3D model into a paper model": "3d.format.papercraft",
    "miniature effect": "image.filter.tilt-shift",
    "remove echo": "audio.restore.dereverb",
    "remove echo from a recording": "audio.restore.dereverb",
    "wide angle distortion": "image.restore.lens-correction",
    "color fringing": "image.restore.lens-correction",
    "one page zine": "document.pdf.mini-zine",
    "8 page zine from one sheet": "document.pdf.mini-zine",
    "turn a photo into line art": "image.convert.coloring-page",
    "kids coloring sheet": "image.convert.coloring-page",
    "print address labels": "document.generate.labels",
    "name badges from a list": "document.generate.labels",
}
NOT_BUILT = ("translate a pdf", "convert docx to pdf")


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = compose(os.path.join(ROOT, "assembly", "default.yaml"))["registry"]

    def ids(self, *args):
        return [b["id"] for b in self.registry.search(*args)]

    def test_everyday_words_find_the_right_utility_first(self):
        for query, wanted in FIRST.items():
            with self.subTest(query=query):
                self.assertIn((self.ids(query) or ["nothing"])[0], (wanted,) if isinstance(wanted, str) else wanted)

    def test_everyday_words_find_the_right_utility_in_the_first_three(self):
        for query, wanted in NEAR_THE_TOP.items():
            with self.subTest(query=query):
                self.assertIn(wanted, self.ids(query)[:3])

    def test_caption_requests_start_with_the_named_medium(self):
        for query in ("caption my clip", "subtitle my video", "caption this footage"):
            with self.subTest(query=query):
                best = self.registry.search(query)[0]
                primary = next(p for p in best["inputs"].values() if p.get("primary"))
                self.assertEqual(primary["type"], "Video")
                self.assertIn(best["id"], FIRST["caption my video"])
        self.assertEqual(self.ids("convert subtitles")[0], "video.subtitle.convert")
        self.assertEqual(self.ids("sync subtitles with video")[0], "video.subtitle.sync")

    def test_a_request_nothing_covers_finds_nothing(self):
        for query in NOT_BUILT:
            with self.subTest(query=query):
                self.assertEqual(self.ids(query), [])

    def test_spreadsheet_conversions_use_the_office_converter(self):
        for query in ("csv to xlsx", "xlsx to csv", "xlsx to json", "xlsx to txt"):
            with self.subTest(query=query):
                self.assertEqual(self.ids(query)[:1], ["document.convert.office-format"])

    def test_a_reverse_conversion_is_not_disguised_as_a_converter(self):
        self.assertEqual(self.ids("convert docx to pdf"), [])
        self.assertEqual(self.ids("pdf to word")[0], "document.convert.pdf-to-docx")

    def test_a_small_typo_is_forgiven_but_another_word_is_not(self):
        self.assertEqual(self.ids("reszie image")[0], "image.geometry.resize")
        self.assertEqual(self.ids("backgroud remove")[0], "image.background.remove")
        self.assertNotIn("video.transition.crossfade", self.ids("translate a video"))

    def test_unrelated_blocks_are_left_out(self):
        for query, most in (("resize image", 12), ("merge pdfs", 6), ("remove background", 6)):
            with self.subTest(query=query):
                self.assertLessEqual(len(self.ids(query)), most)

    def test_a_kind_of_file_alone_lists_what_works_on_it(self):
        found = self.ids("font")
        self.assertLessEqual({b["id"] for b in self.registry.blocks() if b["id"].startswith("font.")}, set(found))

    def test_order_does_not_change_between_runs(self):
        self.assertEqual(self.ids("clean up podcast"), self.ids("clean up podcast"))


if __name__ == "__main__":
    unittest.main()
