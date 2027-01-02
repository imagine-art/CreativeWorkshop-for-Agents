"""Provider tests for the fontspector adapter.

The integration tests exercise the real fontspector binary when it is installed
(via `bin/cw add fontspector` or inside the provider's own environment). They
skip cleanly when the binary is unavailable, so the structural tests still run
on a bare checkout.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
ADAPTER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py"
)
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")


def _fontspector_bin_dir():
    """Find the directory holding the fontspector binary, if it is installed."""
    name = "fontspector.exe" if os.name == "nt" else "fontspector"
    candidates = []
    if os.environ.get("CW_BIN_DIR"):
        candidates.append(os.environ["CW_BIN_DIR"])
    # Running inside the provider's own venv (.cw/envs/fontspector).
    candidates.append(os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin"))
    # Running from the repository checkout after `bin/cw add fontspector`.
    candidates.append(os.path.join(ROOT, ".cw", "envs", "fontspector", "bin"))
    found = shutil.which(name)
    if found:
        candidates.append(os.path.dirname(found))
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, name)):
            return candidate
    return None


class Adapter(unittest.TestCase):
    """Tests for the fontspector adapter Python code."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def require_binary(self):
        if _fontspector_bin_dir() is None:
            self.skipTest("fontspector binary not installed; run bin/cw add fontspector")

    def call(self, *requests):
        """Send JSON-RPC requests to the adapter process and return the responses."""
        env = {**os.environ, "PYTHONUTF8": "1"}
        bin_dir = _fontspector_bin_dir()
        if bin_dir:
            env["CW_BIN_DIR"] = bin_dir
        lines = "".join(
            json.dumps({"jsonrpc": "2.0", "id": i, **request}) + "\n"
            for i, request in enumerate(requests)
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=lines,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def test_a_collection_is_not_sent_to_a_converter_that_refuses_it(self):
        self.require_binary()
        path = os.path.join(self.tmp, "two.ttc")
        with open(FONT, "rb") as f:
            font = f.read()
        # Two entries that share one font: a collection header, then the font with its table offsets moved.
        start, data = 20, bytearray(font)
        for n in range(int.from_bytes(font[4:6], "big")):
            at = 12 + 16 * n + 8
            data[at:at + 4] = (int.from_bytes(font[at:at + 4], "big") + start).to_bytes(4, "big")
        with open(path, "wb") as f:
            f.write(b"ttcf" + (0x00010000).to_bytes(4, "big") + (2).to_bytes(4, "big")
                    + start.to_bytes(4, "big") * 2 + bytes(data))
        message = self.invoke(path)[0]["error"]["message"]
        self.assertIn("collection of 2 fonts", message)
        self.assertNotIn("font.convert.desktop", message)

    def invoke(self, font_path, profile="universal", out_dir=None):
        out_dir = out_dir or tempfile.mkdtemp(dir=self.tmp)
        response = self.call(
            {
                "method": "invoke",
                "params": {
                    "capability": "font.validate.qa@1",
                    "settings": {"profile": profile},
                    "inputs": {"font": {"path": font_path, "format": "ttf"}},
                    "output_dir": out_dir,
                },
            }
        )[0]
        return response, out_dir

    # ---------------------------------------------------------- structural

    def test_describe_returns_provider_info(self):
        """describe() must return provider info without calling the binary."""
        response = self.call({"method": "describe"})[0]
        self.assertNotIn("error", response)
        result = response["result"]
        self.assertEqual(result["provider"], "fontspector")
        self.assertEqual(result["upstream_version"], "1.9.3")
        self.assertEqual(result["bindings"], ["font.validate.qa@1"])

    def test_unsupported_capability_returns_error(self):
        """An unsupported capability must return a provider.unsupported error."""
        response = self.call(
            {
                "method": "invoke",
                "params": {
                    "capability": "font.unknown@1",
                    "settings": {},
                    "inputs": {},
                    "output_dir": self.tmp,
                },
            }
        )[0]
        self.assertIn("error", response)
        self.assertEqual(response["error"]["data"]["code"], "provider.unsupported")

    def test_machine_yaml_has_required_fields(self):
        """machine.yaml must have all REQUIRED fields per validate.py."""
        import yaml

        with open(os.path.join(os.path.dirname(ADAPTER), "..", "machine.yaml"), encoding="utf-8") as f:
            manifest = yaml.safe_load(f)
        required = ("machine", "kind", "implements", "entry", "version", "status", "license")
        for key in required:
            self.assertIn(key, manifest, f"Required field '{key}' missing from machine.yaml")

    def test_qa_contract_has_correct_shape(self):
        """The QA contract YAML must have the correct structure."""
        import yaml

        contract_path = os.path.join(
            ROOT, "spec", "capabilities", "font", "validate", "qa.yaml"
        )
        with open(contract_path, encoding="utf-8") as f:
            contract = yaml.safe_load(f)
        self.assertEqual(contract["capability"], "font.validate.qa")
        self.assertEqual(contract["version"], "1.0.0")
        self.assertIn("inputs", contract)
        self.assertIn("outputs", contract)
        self.assertIn("settings", contract)
        self.assertTrue(contract["deterministic"])
        self.assertTrue(contract["inputs"]["font"]["primary"])
        self.assertTrue(contract["outputs"]["report"]["primary"])
        self.assertIn("profile", contract["settings"])
        self.assertIn("universal", contract["settings"]["profile"]["enum"])

    def test_catalog_status_is_integrated(self):
        """The catalog entry for fontspector must have status integrated."""
        import yaml

        catalog_path = os.path.join(
            ROOT,
            "catalog",
            "projects",
            "github.com",
            "fonttools",
            "fontspector.yaml",
        )
        with open(catalog_path, encoding="utf-8") as f:
            catalog = yaml.safe_load(f)
        self.assertEqual(catalog["status"], "integrated")
        self.assertIn("font.validate.qa", catalog["selected_for"])

    # --------------------------------------------------------- integration

    def test_valid_font_writes_json_report(self):
        """Invoking with sample.ttf must create a real, structured JSON report."""
        self.require_binary()
        response, out_dir = self.invoke(FONT)

        self.assertNotIn("error", response)
        report = response["result"]["outputs"]["report"]
        self.assertEqual(report["format"], "json")
        self.assertTrue(report["path"], "report path must not be empty")
        self.assertTrue(os.path.isabs(report["path"]))
        self.assertTrue(os.path.isfile(report["path"]))
        self.assertEqual(os.path.dirname(report["path"]), os.path.abspath(out_dir))
        self.assertGreater(report["props"]["checks"], 0)

        with open(report["path"], encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("results", data)
        self.assertIn("summary", data)
        self.assertIn("worst_status", data)
        self.assertIn(data["worst_status"], {"PASS", "INFO", "WARN", "FAIL", "ERROR", "SKIP"})
        self.assertEqual(data["summary"], report["props"]["summary"])
        self.assertEqual(data["worst_status"], report["props"]["worst_status"])
        self.assertEqual(data["profile"], "universal")
        self.assertEqual(data["font"], FONT)

        checks = [
            check
            for sections in data["results"].values()
            for items in sections.values()
            for check in items
        ]
        self.assertGreater(len(checks), 0)
        self.assertEqual(report["props"]["checks"], len(checks))
        for check in checks:
            self.assertIn("check_id", check)
            self.assertIn("worst_status", check)

    def test_profiles_produce_reports(self):
        """Every profile in the contract enum must produce a report."""
        self.require_binary()
        for profile in ("universal", "opentype", "googlefonts"):
            with self.subTest(profile=profile):
                response, _ = self.invoke(FONT, profile)
                self.assertNotIn("error", response)
                report = response["result"]["outputs"]["report"]
                self.assertEqual(report["props"]["profile"], profile)
                with open(report["path"], encoding="utf-8") as f:
                    data = json.load(f)
                self.assertEqual(data["profile"], profile)
                self.assertIn("summary", data)
                self.assertIn("worst_status", data)

    def test_missing_font_returns_error(self):
        """A nonexistent font must fail even if a stale report exists in out_dir."""
        self.require_binary()
        out_dir = tempfile.mkdtemp(dir=self.tmp)

        # First produce a valid report in this output directory.
        good, _ = self.invoke(FONT, out_dir=out_dir)
        self.assertNotIn("error", good)
        stale_path = os.path.join(out_dir, "report.json")
        self.assertTrue(os.path.isfile(stale_path))

        # Reusing the same output directory with a missing font must not return it.
        response, _ = self.invoke(
            os.path.join(self.tmp, "does-not-exist.ttf"), out_dir=out_dir
        )
        self.assertIn("error", response)
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")
        self.assertFalse(os.path.exists(stale_path))

    def test_font_that_is_not_loaded_does_not_pass(self):
        """A file fontspector skips must not be reported as passing."""
        self.require_binary()
        skipped = os.path.join(self.tmp, "sample.woff2")
        shutil.copy(FONT, skipped)

        response, out_dir = self.invoke(skipped)

        self.assertIn("was not checked", response["error"]["message"])
        self.assertFalse(os.path.exists(os.path.join(out_dir, "report.json")))

    def test_corrupt_font_is_reported(self):
        """A corrupt font must yield a structured report with ERROR results."""
        self.require_binary()
        bad_font = os.path.join(self.tmp, "broken.ttf")
        with open(bad_font, "w", encoding="utf-8") as f:
            f.write("this is not a font\n")

        response, _ = self.invoke(bad_font)

        self.assertNotIn("error", response)
        report = response["result"]["outputs"]["report"]
        with open(report["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertGreater(data["summary"].get("ERROR", 0), 0)
        self.assertEqual(data["worst_status"], "ERROR")


    def test_the_same_font_gives_the_same_report(self):
        # fontspector lists its sections and findings in a different order on every run.
        reports = []
        for _ in range(2):
            response, out_dir = self.invoke(FONT)
            with open(response["result"]["outputs"]["report"]["path"], "rb") as f:
                reports.append(f.read())
        self.assertEqual(reports[0], reports[1])


if __name__ == "__main__":
    unittest.main()
