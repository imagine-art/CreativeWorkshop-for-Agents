"""Tests for design.prompt.compose (model-specific AI prompt designer)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class PromptComposeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _write_idea(self, text, name="idea.txt", encoding="utf-8"):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding=encoding) as f:
            f.write(text)
        return path

    def _invoke(self, settings, idea_text="A barista pouring latte art in a sunlit cafe", encoding="utf-8"):
        idea_path = self._write_idea(idea_text, encoding=encoding)
        out_dir = tempfile.mkdtemp(dir=self.dir)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "design.prompt.compose@1",
                "settings": settings,
                "inputs": {"idea": {"path": idea_path, "format": "txt"}},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, ADAPTER],
            input=json.dumps(req) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        reply = json.loads(proc.stdout.strip())
        if "result" in reply:
            json_path = reply["result"]["outputs"]["result"]["path"]
            txt_path = reply["result"]["outputs"]["prompt"]["path"]
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            with open(txt_path, encoding="utf-8") as f:
                txt = f.read().strip()
            return reply, data, txt
        return reply, None, None

    def test_schema_defaults_match_empty_settings(self):
        """Calling with {} must produce the exact same result as passing explicit schema defaults."""
        explicit_defaults = {
            "model": "generic",
            "action": "",
            "setting": "",
            "camera": "",
            "style": "",
            "lighting": "",
            "audio": "",
            "negative": "",
            "aspect_ratio": "",
            "duration": 0,
            "resolution": "",
            "shots": 1,
            "keep_still": "",
            "reference_count": 0,
        }
        _, data_empty, txt_empty = self._invoke({})
        _, data_explicit, txt_explicit = self._invoke(explicit_defaults)
        self.assertEqual(data_empty, data_explicit)
        self.assertEqual(txt_empty, txt_explicit)
        self.assertEqual(data_empty["model"], "generic")

    def test_all_supported_models_produce_valid_deterministic_prompts(self):
        models = (
            "kling-4.0",
            "kling-3.0-pro",
            "seedance-2.5",
            "minimax-hailuo-h3",
            "magi-2",
            "google-veo-3.1",
            "flux-3",
            "imagineart-2.0",
            "seedream-5.5",
            "generic",
        )
        for model in models:
            with self.subTest(model=model):
                settings = {
                    "model": model,
                    "action": "pours steamed milk slowly into a ceramic cup",
                    "setting": "quiet wooden coffee counter by a morning window",
                    "camera": "slow dolly in",
                    "style": "35mm film",
                    "lighting": "warm golden morning light",
                }
                _, d1, t1 = self._invoke(settings)
                _, d2, t2 = self._invoke(settings)
                self.assertEqual(d1, d2)
                self.assertEqual(t1, t2)
                self.assertEqual(d1["model"], model)
                self.assertEqual(d1["prompt"], t1)
                self.assertLessEqual(d1["char_count"], d1["max_chars"])
                self.assertEqual(d1["char_count"], len(t1))
                if model != "generic":
                    self.assertTrue(d1["sources"], f"{model} must cite official documentation sources")

    def test_unknown_model_returns_clear_error_with_supported_list(self):
        reply, data, _ = self._invoke({"model": "nonexistent-model-99"})
        self.assertIsNone(data)
        self.assertIn("error", reply)
        msg = reply["error"]["message"]
        self.assertIn("nonexistent-model-99", msg)
        for expected in (
            "kling-4.0", "kling-3.0-pro", "seedance-2.5", "minimax-hailuo-h3",
            "magi-2", "google-veo-3.1", "flux-3", "imagineart-2.0", "seedream-5.5",
        ):
            self.assertIn(expected, msg)

    def test_kling_4_and_kling_3_pro_rules(self):
        _, data, _ = self._invoke({
            "model": "kling-4.0-frames",
            "action": "vaults over the low stone wall",
            "camera": "pan left and dolly in and zoom out",
            "audio": "footsteps on wet gravel, distant wind",
            "duration": 2,
            "resolution": "4K",
        })
        self.assertEqual(data["model"], "kling-4.0")
        self.assertEqual(data["recommended_params"]["model"], "kling-4.0-frames")
        self.assertIsInstance(data["recommended_params"]["duration"], str)
        self.assertEqual(data["recommended_params"]["duration"], "3")
        self.assertEqual(data["recommended_params"]["resolution"], "720p")
        self.assertIn("Sound: footsteps on wet gravel", data["prompt"])
        joined_warnings = " ".join(data["warnings"])
        self.assertIn("one camera move", joined_warnings)
        self.assertIn("minimum", joined_warnings)
        self.assertIn("4K", joined_warnings)

        _, k3, _ = self._invoke({
            "model": "kling-3.0-pro",
            "action": "sprints across a rain-slick rooftop",
            "duration": 12,
            "shots": 3,
            "audio": "thunder and sneakers hitting wet concrete",
        })
        self.assertEqual(k3["model"], "kling-3.0-pro")
        self.assertEqual(k3["recommended_params"]["output_resolution"], "1080p")
        self.assertIn("Shot 1 (0-4s):", k3["prompt"])
        self.assertIn("Shot 3 (8-12s):", k3["prompt"])

    def test_seedance_multi_shot_and_integer_duration(self):
        _, data, _ = self._invoke({
            "model": "seedance",
            "action": "walks across a neon-lit crosswalk",
            "camera": "tracking at shoulder height",
            "style": "cinematic 35mm film",
            "audio": "rain on pavement, soft piano note at the cut",
            "duration": 9,
            "shots": 3,
            "resolution": "1080p",
        })
        self.assertEqual(data["model"], "seedance-2.5")
        self.assertIsInstance(data["recommended_params"]["duration"], int)
        self.assertEqual(data["recommended_params"]["duration"], 9)
        self.assertEqual(data["recommended_params"]["resolution"], "1080P")
        self.assertIn("Shot 1 (0-3s):", data["prompt"])
        self.assertIn("Shot 2 (3-6s):", data["prompt"])
        self.assertIn("Shot 3 (6-9s):", data["prompt"])

    def test_minimax_hailuo_h3_stereo_and_keep_still(self):
        _, data, _ = self._invoke({
            "model": "hailuo-h3",
            "action": "plays acoustic guitar on a subway platform",
            "camera": "locked-off camera",
            "keep_still": "the station tile wall and sign",
            "audio": "guitar melody and passing train",
            "duration": 20,
        })
        self.assertEqual(data["model"], "minimax-hailuo-h3")
        self.assertIsInstance(data["recommended_params"]["duration"], int)
        self.assertEqual(data["recommended_params"]["duration"], 15)
        self.assertIn("stays perfectly still", data["prompt"])
        self.assertTrue(any("stereo" in w.lower() for w in data["warnings"]))

    def test_magi_2_continuous_take_and_fixed_1080p(self):
        _, data, _ = self._invoke({
            "model": "magi",
            "camera": "slow push-in",
            "audio": "engine roar and wind",
            "duration": 12,
            "resolution": "720p",
        })
        self.assertEqual(data["model"], "magi-2")
        self.assertIsInstance(data["recommended_params"]["duration"], str)
        self.assertEqual(data["recommended_params"]["duration"], "12")
        self.assertEqual(data["recommended_params"]["output_resolution"], "1080p")
        self.assertTrue(data["prompt"].startswith("One continuous take"))
        self.assertTrue(any("fixed 1080p" in w for w in data["warnings"]))

    def test_veo_negative_prompt_strips_instructive_words(self):
        _, data, _ = self._invoke({
            "model": "veo-3.1",
            "action": "leaves blowing in autumn wind",
            "negative": "no walls, don't show text, avoid logos, blurry faces",
            "aspect_ratio": "16:9",
        })
        self.assertEqual(data["model"], "google-veo-3.1")
        self.assertEqual(data["negative_prompt"], "walls, text, logos, blurry faces")
        self.assertEqual(data["recommended_params"]["negative_prompt"], "walls, text, logos, blurry faces")
        self.assertTrue(any("instructive" in w.lower() for w in data["warnings"]))

    def test_flux_reframes_negatives_positively_and_frontloads_order(self):
        _, data, _ = self._invoke({
            "model": "flux",
            "action": "resting on a mossy stone",
            "style": "analog Kodak Portra 400 photograph",
            "setting": "misty pine forest at dawn",
            "lighting": "soft golden sidelight",
            "negative": "no crowds, no text, not dark, plastic texture",
            "reference_count": 2,
        }, idea_text="A red fox")
        self.assertEqual(data["model"], "flux-3")
        self.assertIsNone(data["negative_prompt"])
        p = data["prompt"]
        self.assertIn("Referencing image 1, image 2:", p)
        self.assertLess(p.index("A red fox"), p.index("Kodak Portra 400"))
        self.assertLess(p.index("Kodak Portra 400"), p.index("misty pine forest"))
        self.assertIn("empty spaces with peaceful solitude", p)
        self.assertIn("clean unmarked surfaces", p)
        self.assertIn("brightly lit", p)
        self.assertTrue(any("plastic texture" in w for w in data["warnings"]))

    def test_imagineart_2_0_reference_tags_and_seedream_5_5(self):
        _, im_data, _ = self._invoke({
            "model": "imagineart-2.0",
            "style": "editorial studio portrait",
            "aspect_ratio": "4:5",
            "reference_count": 2,
        })
        self.assertIn("@Image1, @Image2", im_data["prompt"])
        self.assertTrue(any("4:5" in w for w in im_data["warnings"]))

        _, sd_data, _ = self._invoke({
            "model": "seedream-v5.5",
            "style": "35mm film still",
            "camera": "eye-level medium shot, 40mm lens",
            "lighting": "warm sunrise light through a kitchen window",
            "aspect_ratio": "16:9",
            "resolution": "2K",
        })
        self.assertEqual(sd_data["model"], "seedream-5.5")
        self.assertTrue(sd_data["prompt"].startswith("35mm film still"))
        self.assertEqual(sd_data["recommended_params"]["resolution"], "2K")

    def test_exact_length_boundaries_and_truncation(self):
        base_suffix = " Smooth single camera move."
        for target_total, should_truncate in (
            (1999, False),
            (2000, False),
            (2001, True),
            (5000, True),
        ):
            with self.subTest(target_total=target_total):
                subj_len = target_total - 1 - len(base_suffix)
                words = ("lantern " * ((subj_len // 8) + 2))[:subj_len].rstrip()
                if len(words) < subj_len:
                    words = words + "a" * (subj_len - len(words))
                _, data, txt = self._invoke({"model": "kling-4.0"}, idea_text=words)
                self.assertLessEqual(len(txt), 2000)
                self.assertEqual(data["char_count"], len(txt))
                self.assertEqual(data["truncated"], should_truncate)
                if should_truncate:
                    self.assertTrue(any("truncated" in w.lower() for w in data["warnings"]))

    def test_structured_key_value_input_and_windows_encodings(self):
        structured = "Subject: A vintage tram\nAction: glides through falling snow\nCamera: slow tracking shot\nSound: steel wheels and distant bell\n"
        _, d_utf8, t_utf8 = self._invoke({"model": "kling-4.0"}, idea_text=structured, encoding="utf-8")
        for enc in ("utf-8-sig", "utf-16"):
            with self.subTest(encoding=enc):
                _, d_enc, t_enc = self._invoke({"model": "kling-4.0"}, idea_text=structured, encoding=enc)
                self.assertEqual(d_enc, d_utf8)
                self.assertEqual(t_enc, t_utf8)
        self.assertIn("Sound: steel wheels and distant bell", t_utf8)

    def test_empty_input_rejected(self):
        reply, data, _ = self._invoke({"model": "kling-4.0"}, idea_text="   \n\t  ")
        self.assertIsNone(data)
        self.assertIn("error", reply)
        self.assertIn("empty", reply["error"]["message"].lower())


if __name__ == "__main__":
    unittest.main()
