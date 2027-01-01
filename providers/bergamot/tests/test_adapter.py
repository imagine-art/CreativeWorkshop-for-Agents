"""Provider tests for translated subtitles, run inside the tool's own environment.

    .cw/envs/bergamot/bin/python -I providers/bergamot/tests/test_adapter.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import language  # noqa: E402
import layout  # noqa: E402
import translate  # noqa: E402
from stop import Stop  # noqa: E402

SAMPLE = os.path.join(ROOT, "conformance", "fixtures", "subtitle", "sample.srt")


def srt(*captions):
    """Captions of two seconds that follow each other. A number is a pause in seconds."""
    out, at, n = [], 0, 0
    for caption in captions:
        if isinstance(caption, int):
            at += caption
            continue
        n += 1
        out.append(f"{n}\n00:00:{at:02d},000 --> 00:00:{at + 2:02d},000\n{caption}\n")
        at += 2
    return "\n".join(out)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def run_on(self, content, target="es", source="en", name="in.srt", longest=42):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        result = translate.run(path, source, target, longest, self.folder)["subtitle"]
        with open(result["path"], encoding="utf-8") as f:
            return f.read(), result["props"]

    def captions(self, *args, **settings):
        """The words of every caption."""
        text, props = self.run_on(*args, **settings)
        return [block.split("\n", 2)[2] for block in text.strip().split("\n\n")], props

    def stops(self, code, *args, **settings):
        with self.assertRaises(Stop) as caught:
            self.run_on(*args, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)


class EngineTests(Files):
    def test_a_sentence_over_three_captions(self):
        shown, props = self.captions(srt("Today I'm going to show you", "how to bake bread without an oven. You only need", "three things: flour, water & a little salt."))
        self.assertEqual([props["captions"], props["sentences"]], [3, 2])
        whole = " ".join(shown).replace("\n", " ").lower()
        for word in ("pan", "horno", "tres", "harina", "agua", "sal"):
            self.assertRegex(whole, rf"\b{word}\b")
        self.assertNotIn("sal", shown[0].lower().split())
        self.assertTrue(all(shown))

    def test_every_language_there_and_back(self):
        """The house and the number come back from all 17 languages."""
        def there_and_back(code):
            there = translate.translate(["My house has 3 doors."], "en", code)
            return code, there[0], translate.translate(there, code, "en")[0]

        for code, there, back in map(there_and_back, [code for code in language.NAMES if code != "en"]):
            with self.subTest(code):
                self.assertNotIn("house", there.lower())
                self.assertRegex(back.lower(), r"(?=.*(house|home))(?=.*(3|three))(?=.*door)")

    def test_between_two_other_languages(self):
        shown, props = self.captions(srt("میرا گھر بہت بڑا ہے۔"), "de", "auto")
        self.assertEqual([props["from"], props["to"]], ["ur", "de"])
        self.assertRegex(shown[0], r"Haus.*groß")

    def test_speakers_music_and_styles(self):
        shown, _ = self.captions(srt("- Where were you?\n- I was at the <i>market</i>.", "♪ We are going home ♪", r"{\an8}<i>Good night.</i>", "...", "WHO IS THERE?"))
        self.assertRegex(shown[0], r"^- ¿.*\?\n- .*<i>mercado</i>")
        self.assertRegex(shown[1], r"^♪ [^♪]*casa ♪$")
        self.assertRegex(shown[2], r"^\{\\an8\}<i>Buenas noches\.</i>$")
        self.assertEqual(shown[3], "...")
        self.assertEqual(shown[4], shown[4].upper())

    def test_mr_smith_is_one_sentence(self):
        shown, props = self.captions(srt("Good morning, Mr. Smith, how are you?"), "de")
        self.assertEqual(props["sentences"], 1)
        self.assertEqual(shown[0].count("?"), 1)
        self.assertIn("Smith", shown[0])

    def test_same_result_every_time(self):
        lines = srt(*[f"This is caption number {n} of the film." for n in range(20)])
        self.assertEqual(self.run_on(lines), self.run_on(lines))

    def test_protocol(self):
        def request(source, number, settings):
            return json.dumps({"jsonrpc": "2.0", "id": number, "method": "invoke", "params": {
                "capability": "video.subtitle.translate@1", "inputs": {"subtitle": {"path": source}}, "settings": settings, "output_dir": self.folder}})

        lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}), request(SAMPLE, 2, {}), request(SAMPLE, 3, {"to": "en"})]
        run = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(lines), capture_output=True, text=True, encoding="utf-8", timeout=90)
        about, done, same = map(json.loads, run.stdout.splitlines())
        self.assertEqual(about["result"]["bindings"], ["video.subtitle.translate@1"])
        self.assertEqual(done["result"]["outputs"]["subtitle"]["props"]["from"], "en")
        self.assertEqual(same["error"]["data"]["code"], "language.same")


class FileTests(Files):
    """With an engine that writes the same words in capitals, so that only the file handling counts."""

    def setUp(self):
        super().setUp()
        self.seen = []

        def capitals(texts, _source, _target):
            self.seen += texts
            return [re.sub(r"(<[^<>]*>|&\w+;)|([^<&]+)", lambda found: found[1] or found[2].upper(), text) for text in texts]

        fake = mock.patch.object(translate, "translate", capitals)
        fake.start()
        self.addCleanup(fake.stop)

    def test_words_stay_in_their_captions(self):
        shown, _ = self.captions(srt("one two three", "four five six seven", "eight. Nine ten"))
        self.assertEqual(shown, ["ONE TWO THREE", "FOUR FIVE SIX SEVEN", "EIGHT. NINE TEN"])
        self.assertEqual(self.seen, ["one two three four five six seven eight.", "Nine ten"])

    def test_what_ends_a_sentence(self):
        self.captions(srt("one two", 5, "three four", "[noise]", "five six", "- seven\n- eight", "<i>nine</i>", "ten e.g. eleven at 3.5 and Mr. Twelve"))
        self.assertEqual(self.seen, ["one two", "three four", "[noise]", "five six", "seven", "eight", "nine", "ten e.g. eleven at 3.5 and Mr. Twelve"])

    def test_no_word_is_lost(self):
        lines = srt("a <b>b c</b> d & e < f", "<i>g</i>, h", "<b>i. J</b> k", '<font color="#ff0000">l</font> m <i>n')
        shown, _ = self.captions(lines)
        self.assertEqual(re.sub(r"<(?! F)[^<>]*>", "", " ".join(shown)).split(), "A B C D & E < F G , H I. J K L M N".replace("G ,", "G,").split())
        self.assertTrue(shown[0].startswith("A <b>B C</b> D & E < F"))
        self.assertTrue(shown[3].endswith("<i>N</i>"))                      # it was never closed

    def test_lines_break_where_they_should(self):
        shown, _ = self.captions(srt("the first part of it is this one, and the second part comes after it"), longest=40)
        self.assertEqual(shown[0].split("\n"), ["THE FIRST PART OF IT IS THIS ONE,", "AND THE SECOND PART COMES AFTER IT"])
        self.assertEqual(layout.wrap("今日はパンの焼き方を教えます。", 16), ["今日はパンの焼", "き方を教えます。"])
        self.assertEqual(layout.wrap("<i>one two three</i>", 8), ["<i>one two</i>", "<i>three</i>"])

    def test_webvtt(self):
        text, props = self.run_on("WEBVTT\n\nSTYLE\n::cue { color: red }\n\nNOTE it --> stays\n\nintro\n00:01.000 --> 00:03.000 align:start\n"
                                  "<v Ann>one &amp; two\n\n00:04.000 --> 00:05.000\nthree <00:04.500>four\n", name="in.vtt")
        self.assertEqual(text, "WEBVTT\n\nSTYLE\n::cue { color: red }\n\nNOTE it --> stays\n\nintro\n00:01.000 --> 00:03.000 align:start\n"
                               "<v Ann>ONE &amp; TWO\n\n00:04.000 --> 00:05.000\nTHREE FOUR\n")
        self.assertEqual([props["format"], props["styles_left_out"]], ["vtt", 1])

    def test_ass(self):
        head = "[Script Info]\nTitle: x\n\n[Events]\nFormat: Layer, Start, End, Style, Text\nComment: 0,0:00:01.00,0:00:02.00,Main,no\n"
        drawing = "Dialogue: 0,0:00:01.00,0:00:02.00,Main,{\\p1}m 0 0 l 9 9{\\p0}\n"
        text, _ = self.run_on(head + drawing + "Dialogue: 0,0:00:01.00,0:00:02.00,Main,{\\an8}one, two\\Nthree & {\\i1}four{\\i0}\n", name="in.ass")
        self.assertEqual(text, head + drawing + "Dialogue: 0,0:00:01.00,0:00:02.00,Main,{\\an8}ONE, TWO THREE & FOUR\n")

    def test_a_style_that_ends_between_words(self):
        for given, wanted, lost in ((r"{\i1}Wait{\i0} here", "WAIT HERE", 1), (r"{\an8\i1\b1}Wait{\i0} here", r"{\an8\b1}WAIT HERE", 1), (r"{\an8}{\i1\c&H00FF00&}Wait{\r} here", r"{\an8}WAIT HERE", 1),
                                    (r"{\i1}Wait here", r"{\i1}WAIT HERE", None), (r"{\i1}Wait here{\i0}", r"{\i1}WAIT HERE", None), ("{\\i1}Wait\n{\\i1}here", r"{\i1}WAIT HERE", None),
                                    (r"{\an8\pos(10,20)\fs20}Wait {\fs30}here", r"{\an8\pos(10,20)}WAIT HERE", 1),
                                    (r"{\r\i1}Wait{\r} here", "WAIT HERE", 1), (r"{\1a&HFF&}Wait{\alpha&H00&} here", "WAIT HERE", 1)):
            with self.subTest(given):
                shown, props = self.captions(srt(given))
                self.assertEqual((shown, props.get("styles_left_out")), ([wanted], lost))

    def test_karaoke(self):
        head = "[Events]\nFormat: Layer, Start, End, Style, Text\n"
        for given, wanted, lost in ((r"{\k20}Wait{\k20} here.", "WAIT HERE.", 1), (r"{\k20}Wait{\k30} here.", "WAIT HERE.", 1), (r"{\kf35}Wait {\kf35}here.", "WAIT HERE.", 1),
                                    (r"{\an8\k20}Wait{\k20} here{\k20}.", r"{\an8}WAIT HERE.", 1), (r"{\an8\K20\i1}Wait {\ko20}here.", r"{\an8\i1}WAIT HERE.", 1),
                                    (r"{\k20}Wait here.", r"{\k20}WAIT HERE.", None)):
            with self.subTest(given):
                text, props = self.run_on(head + "Dialogue: 0,0:00:01.00,0:00:02.00,Main," + given + "\n", name="in.ass")
                self.assertEqual((text.splitlines()[-1].split(",", 4)[4], props.get("styles_left_out")), (wanted, lost))

    def test_files_from_everywhere(self):
        for content in (srt("one", "two").replace("\n", "\r\n").encode("utf-8-sig"), srt("one", "two").encode("utf-16"), srt("one", "two").replace("one\n\n", "one\n").encode()):
            self.assertRegex(self.run_on(content)[0], r"ONE\s+2\s+00:00:02,000 --> 00:00:04,000\nTWO\n$")

    def test_fewer_words_than_captions(self):
        with mock.patch.object(translate, "translate", lambda texts, *_: ["Ja."] * len(texts)):
            self.assertEqual(self.captions(srt("one two three", "four five six"))[0], ["Ja.", "Ja."])

    def test_captions_to_check(self):
        with mock.patch.object(translate, "translate", lambda texts, *_: ["Son 13 euros."] * len(texts)):
            self.assertEqual(self.captions(srt("It costs 12 euros.", "It costs 13 euros."))[1]["captions_to_check"], [1])

    def test_files_that_cannot_be_translated(self):
        self.stops("subtitle.empty", "just words")
        self.stops("subtitle.no-words", srt("...", "♪"))
        self.stops("subtitle.times", "1\n00:00:xx --> 00:00:02,000\nHello")
        self.stops("subtitle.encoding", srt("Größe").encode("latin-1"))
        self.stops("language.same", srt("Where is the house?"), "en", "auto")
        self.stops("language.unclear", srt("Waar is het huis van mijn moeder?"), "en", "auto")


class LanguageTests(unittest.TestCase):
    def test_guess(self):
        for code, text in {
                "en": "What are you doing in my house?", "es": "¿Qué estás haciendo en mi casa?", "pt": "O que você está fazendo na minha casa?", "fr": "Qu'est-ce que tu fais dans ma maison ?",
                "it": "Che cosa ci fai a casa mia con il cane?", "de": "Was machst du in meinem Haus, und wer ist das?", "tr": "Evimde ne yapıyorsun?", "id": "Apa yang kamu lakukan di rumahku?",
                "vi": "Bạn đang làm gì trong nhà của tôi?", "ru": "Что ты делаешь в моём доме?", "uk": "Що ти робиш у моїй хаті?", "ar": "ماذا تفعل في بيتي؟", "ur": "تم میرے گھر میں کیا کر رہے ہو؟",
                "hi": "तुम मेरे घर में क्या कर रहे हो?", "bn": "তুমি আমার বাড়িতে কী করছ?", "ja": "私の家で何をしているの?", "ko": "내 집에서 뭐 하는 거야?", "zh": "你在我家做什么?"}.items():
            with self.subTest(code):
                self.assertEqual(language.guess(text), code)
        for code, text in (("uk", "Привіт, як справи?"), ("uk", "Привіт, Україно!"), ("uk", "Ні. Він сказав: «Мы»? Де мої речі, і хто це зробив, і навіщо їм усі ці книжки?"), ("ru", "Привет, как дела?"), ("ru", "Не знаю."),
                           ("ru", "Мы были в кафе «Київ», и это было очень вкусно, а потом мы пошли домой, чтобы ты мог выспаться.")):
            self.assertEqual(language.guess(text), code, text)
        for text in ("Прывітанне, як справы?", "Ён сказаў, што ўсё добра і мы пойдзем дадому.", "Мінск", "Здравей, как си?", "Здраво, како си?", "Сәлем, қалайсың?"):
            self.assertEqual(language.guess(text), "", text)
        for text in ("", "123 ...", "Waar is het huis van mijn moeder?", "Nie wiem, co to jest, ale to nie jest moje.", "شما در خانه من چه می‌کنید؟"):
            self.assertEqual(language.guess(text), "")


if __name__ == "__main__":
    unittest.main()
