"""Provider tests for telling speakers apart, run inside the tool's own environment.

    .cw/envs/sherpa-onnx/bin/python -I providers/sherpa-onnx/tests/test_adapter.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SPEECH = os.path.join(ROOT, "conformance", "fixtures", "audio", "speech.flac")
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import numpy as np  # noqa: E402

RATE = adapter.RATE
ANA, BEN = 0, 1


def words(*items):
    return [{"text": text, "start": start, "end": end, "confidence": 0.9} for text, start, end in items]


def sentence(text, *items):
    listed = words(*items)
    return {"start": listed[0]["start"], "end": listed[-1]["end"], "text": text, "confidence": 0.9, "words": listed}


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, name, content):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content if isinstance(content, str) else json.dumps(content))
        return path

    def record(self, *parts):
        path = os.path.join(self.folder, "talk.wav")
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes((np.concatenate(parts).clip(-1, 1) * 32767).astype("<i2").tobytes())
        return path

    def stops(self, code, call, *args):
        with self.assertRaises(adapter.Stop) as caught:
            call(*args)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)


class TurnTests(Files):
    def test_voices_are_numbered_as_they_are_first_heard(self):
        self.assertEqual(adapter.tidy([(5, 9, 0), (-0.1, 4, 3), (8, 12, 3)], 10), [(0, 4, 0), (5, 9, 1), (8, 10, 0)])

    def test_names(self):
        self.assertEqual(adapter.label("Ana, Ben", 2), ["Ana", "Ben"])
        self.assertEqual(adapter.label("", 2), ["Speaker 1", "Speaker 2"])
        self.assertEqual(adapter.label("Ana", 2), ["Ana", "Speaker 2"])
        self.assertEqual(adapter.label(", Ben", 2), ["Speaker 1", "Ben"])
        self.stops("setting.invalid", adapter.label, "Ana, Ben, Cy", 2)
        self.stops("setting.invalid", adapter.label, "Ana, ana", 2)
        self.stops("setting.invalid", adapter.label, "speaker 2", 2)
        self.stops("setting.invalid", adapter.label, ", Speaker 1", 2)

    def test_a_word_goes_to_the_voice_heard_most(self):
        turns = [(0, 2, ANA), (1.8, 4, BEN)]
        self.assertEqual(adapter.who(1.5, 2.0, turns), ANA)
        self.assertEqual(adapter.who(1.7, 2.6, turns), BEN)
        self.assertEqual(adapter.who(4.5, 4.7, turns), BEN)      # after the last turn: the nearest
        self.assertEqual(adapter.who(1.8, 2.0, turns), ANA)      # both all the time: always the same answer


class SplitTests(unittest.TestCase):
    def test_a_sentence_is_cut_where_another_person_goes_on(self):
        whole = sentence("How are you? Fine.", ("How", 0, .3), ("are", .3, .6), ("you?", .6, 1), ("Fine.", 1.2, 1.8))
        parts = adapter.split(whole, [(0, 1.1, ANA), (1.1, 2, BEN)])
        self.assertEqual([(voice, part["text"], part["start"], part["end"]) for voice, part in parts],
                         [(ANA, "How are you?", 0, 1), (BEN, "Fine.", 1.2, 1.8)])
        self.assertEqual(sum((part["words"] for _, part in parts), []), whole["words"])

    def test_spaces_stay_as_the_language_has_them(self):
        whole = sentence("你好我很好", ("你好", 0, 1), ("我", 1, 1.5), ("很好", 1.5, 2))
        self.assertEqual([part["text"] for _, part in adapter.split(whole, [(0, 1, ANA), (1, 2, BEN)])], ["你好", "我很好"])

    def test_short_answer_after_a_pause_keeps_its_speaker(self):
        whole = sentence("Hello? Yes.", ("Hello?", 0, 1), ("Yes.", 2.65, 3))
        turns = [(0, 1.2, ANA), (2.6, 3, BEN)]
        self.assertEqual([(voice, part["text"]) for voice, part in adapter.split(whole, turns)],
                         [(ANA, "Hello?"), (BEN, "Yes.")])

    def test_one_slipped_word_does_not_cut_a_sentence(self):
        whole = sentence("I am here now.", ("I", 0, .5), ("am", .5, .7), ("here", .7, 1.2), ("now.", 1.2, 2))
        self.assertEqual([part["text"] for _, part in adapter.split(whole, [(0, .5, ANA), (.5, .7, BEN), (.7, 2, ANA)])], ["I am here now."])
        for first, last in ((0, .3), (1.7, 2)):          # also at the start and the end
            edge = sentence("You could.", ("You", 0, .3), ("could.", .3, 2)) if not first else sentence("Could you.", ("Could", 0, 1.7), ("you.", 1.7, 2))
            turns = [(first, last, ANA), (.3, 2, BEN) if not first else (0, 1.7, BEN)]
            self.assertEqual([voice for voice, _ in adapter.split(edge, turns)], [BEN])
        self.assertEqual(len(adapter.split(whole, [(0, .5, ANA), (.5, 1.2, BEN), (1.2, 2, ANA)])), 3)

    def test_a_slip_in_the_middle_is_judged_before_the_edges(self):
        whole = sentence("I am here now.", ("I", 0, .3), ("am", .3, .6), ("here now.", .6, 2))
        self.assertEqual([(voice, part["text"]) for voice, part in adapter.split(whole, [(0, .3, ANA), (.3, .6, BEN), (.6, 2, ANA)])], [(ANA, "I am here now.")])
        whole = sentence("Here now I am.", ("Here now", 0, 1.4), ("I", 1.4, 1.7), ("am.", 1.7, 2))
        self.assertEqual([(voice, part["text"]) for voice, part in adapter.split(whole, [(0, 1.4, ANA), (1.4, 1.7, BEN), (1.7, 2, ANA)])], [(ANA, "Here now I am.")])


class TranscriptTests(Files):
    def test_says_when_it_is_no_transcript_of_this_recording(self):
        for bad in ("not json", [], {"text": "x"}, {"segments": [{"text": "x", "start": 0, "end": 1}]},
                    {"segments": [sentence("x", ("x", 2, 1))]}, {"segments": None}):
            with self.subTest(bad):
                self.stops("transcript.unreadable", adapter.read_transcript, self.file("t.json", bad), 10)
        self.stops("transcript.other-recording", adapter.read_transcript, self.file("t.json", {"segments": [sentence("x", ("x", 20, 21))]}), 10)


class RecordingTests(Files):
    """A real voice, and the same voice made higher, which is another person to the ear and to the model."""
    @classmethod
    def setUpClass(cls):
        cls.low = adapter.decode(SPEECH)
        cls.high = np.interp(np.arange(0, len(cls.low), 1.4), np.arange(len(cls.low)), cls.low).astype("float32")
        cls.pause = np.zeros(RATE, "float32")

    def run_on(self, path, transcript=None, **settings):
        result = adapter.diarize(path, transcript, settings, self.folder)["speakers"]
        with open(result["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(result["props"]["speakers"], len(data["speakers"]))
        return data

    def test_one_person(self):
        data = self.run_on(SPEECH)
        self.assertEqual([(s["name"], s["share"]) for s in data["speakers"]], [("Speaker 1", 1)])
        self.assertAlmostEqual(data["duration"], 11, places=1)

    def test_two_people_and_their_words(self):
        first, second = len(self.low) / RATE, len(self.high) / RATE
        path = self.record(self.low, self.pause, self.high, self.pause, self.low)
        later = first + 1
        again = later + second + 1
        text = self.file("t.json", {"language": "en", "segments": [
            sentence("One. Two.", ("One.", 2, 3), ("Two.", later + 2, later + 3)), sentence("Three.", ("Three.", again + 2, again + 3))]})
        data = self.run_on(path, text, names="Ana, Ben")
        self.assertEqual([s["name"] for s in data["speakers"]], ["Ana", "Ben"])
        for turn in data["turns"]:
            middle = (turn["start"] + turn["end"]) / 2
            self.assertEqual(turn["speaker"], "Ben" if first < middle < again else "Ana")
        self.assertEqual(data["text"], "Ana: One.\n\nBen: Two.\n\nAna: Three.")
        self.assertEqual([(s["speaker"], s["words"][0]["speaker"], s["text"]) for s in data["segments"]],
                         [("Ana", "Ana", "One."), ("Ben", "Ben", "Two."), ("Ana", "Ana", "Three.")])
        self.assertAlmostEqual(sum(s["share"] for s in data["speakers"]), 1, places=2)

    def test_the_number_of_people_can_be_given(self):
        path = self.record(self.low, self.pause, self.high)
        self.assertEqual(len(self.run_on(path, speakers=1)["speakers"]), 1)
        self.assertEqual(self.run_on(path, speakers=2), self.run_on(path, speakers=2))

    def test_silence_has_no_speakers(self):
        text = self.file("t.json", {"segments": [sentence("Hm.", ("Hm.", 1, 2))]})
        data = self.run_on(self.record(np.zeros(RATE * 5, "float32")), text)
        self.assertEqual((data["speakers"], data["turns"], data["text"], data["segments"][0]["speaker"]), ([], [], "Hm.", None))

    def test_a_very_short_sound(self):
        self.assertEqual(self.run_on(self.record(np.zeros(100, "float32")))["turns"], [])

    def test_files_that_are_no_recording(self):
        self.stops("input.unreadable", adapter.decode, self.file("x.wav", "hello"))


class ProtocolTests(Files):
    def test_speaks_the_protocol(self):
        call = {"capability": "audio.transcribe.diarize@1", "settings": {"speakers": 0, "names": ""}, "output_dir": self.folder}
        requests = [{"id": 1, "method": "describe"}, {"id": 2, "method": "sing"},
                    {"id": 3, "method": "invoke", "params": {**call, "inputs": {"audio": {"path": SPEECH}}}},
                    {"id": 4, "method": "invoke", "params": {**call, "inputs": {"audio": {"path": self.file("x.wav", "hello")}}}}]
        done = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, requests)), capture_output=True, text=True, encoding="utf-8")
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(answers[0]["result"]["bindings"], ["audio.transcribe.diarize@1"])
        self.assertEqual(answers[1]["error"]["data"]["code"], "protocol.unknown-method")
        self.assertTrue(os.path.isfile(answers[2]["result"]["outputs"]["speakers"]["path"]))
        self.assertEqual(answers[3]["error"]["data"]["code"], "input.unreadable")


if __name__ == "__main__":
    unittest.main()
