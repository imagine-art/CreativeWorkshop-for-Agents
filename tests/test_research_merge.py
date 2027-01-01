"""Windows text-encoding and source-path handling for tools/research_merge.py."""
import builtins
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import research_merge as rm  # noqa: E402

real_open = builtins.open


def _cp1252_open(file, mode="r", buffering=-1, encoding=None, errors=None,
                 newline=None, closefd=True, opener=None):
    # Windows machines whose ANSI code page is 1252 open text files without an encoding as cp1252.
    if "b" not in mode and encoding is None:
        encoding = "cp1252"
    return real_open(file, mode, buffering, encoding, errors, newline, closefd, opener)


@contextmanager
def force_cp1252_text_open():
    with patch("builtins.open", side_effect=_cp1252_open):
        yield


def domain(name, source, utility):
    return {
        "domain": name,
        "projects": [{"source": source, "name": f"Project {name}", "license": "MIT"}],
        "utilities": [{
            "id": utility,
            "summary": "Does a useful thing",
            "priority": "P0",
            "covered_by": source,
            "confidence": "high",
        }],
    }


class ResearchMergeWindows(unittest.TestCase):
    def test_source_path_drops_either_scheme_without_lowercasing(self):
        self.assertEqual(rm.source_path("https://Example.com/Owner/Repo/"), "Example.com/Owner/Repo")
        self.assertEqual(rm.source_path("http://example.com/owner/repo"), "example.com/owner/repo")

    def test_source_path_handles_mixed_case_schemes(self):
        for scheme in ("HTTPS://", "hTtP://", "https://", ""):
            value = scheme + "Example.com/Owner/Repo/"
            with self.subTest(value=value):
                self.assertEqual(rm.source_path(value), "Example.com/Owner/Repo")
                self.assertEqual(rm.source_path(value).lower(), rm.norm(value))

    def test_load_reads_a_utf8_bom_file(self):
        with tempfile.TemporaryDirectory() as folder:
            payload = {"domain": "research", "projects": [], "utilities": []}
            with real_open(os.path.join(folder, "bom.json"), "wb") as stream:
                stream.write(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))
            self.assertEqual(rm.load(folder), [payload])

    def test_http_sources_build_the_same_catalog_path_as_https(self):
        source = "http://example.com/owner/repo"
        projects = {rm.norm(source): {
            "source": source, "name": "Repo", "license": "MIT", "covers": ["u"],
            "could_add": [], "domains": ["web"], "reasons": [], "role": "chosen"}}
        with tempfile.TemporaryDirectory() as root, patch.object(rm, "ROOT", root):
            rm.write_catalog(projects)
            expected = os.path.join(root, "catalog", "projects", "example.com", "owner", "repo.yaml")
            self.assertTrue(os.path.isfile(expected), expected)
            self.assertFalse(os.path.isdir(os.path.join(root, "catalog", "projects", "http:")))

    def test_the_full_merge_writes_utf8_output_on_a_cp1252_default(self):
        # Two domains propose the same utility through two projects, which creates a decision
        # containing an arrow that cp1252 cannot encode.
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as incoming:
            for name, source in (("image", "https://github.com/a/a"),
                                 ("video", "https://github.com/b/b")):
                with real_open(os.path.join(incoming, f"{name}.json"), "w", encoding="utf-8") as stream:
                    json.dump(domain(name, source, "shared.utility"), stream)

            os.makedirs(os.path.join(root, "docs", "research"), exist_ok=True)
            with patch.object(rm, "ROOT", root), force_cp1252_text_open():
                domains = rm.load(incoming)
                projects, final, decisions = rm.merge(domains)
                decisions_path = os.path.join(root, "docs", "research", "decisions.yaml")
                notes = rm.apply_decisions(decisions_path, projects, final, decisions)
                rm.finalize(projects, final)
                rm.write_catalog(projects)
                rm.write_utilities(final)
                rm.write_coverage(domains, projects, final, decisions, notes)

            coverage = Path(root, "docs", "research", "coverage.md").read_text(encoding="utf-8")
            self.assertIn("shared.utility", coverage)
            self.assertIn("\u2192", coverage)
            utilities = Path(root, "docs", "research", "utilities.yaml").read_text(encoding="utf-8")
            self.assertIn("shared.utility", utilities)
            catalog = list(Path(root, "catalog", "projects").rglob("*.yaml"))
            self.assertEqual(len(catalog), 2)
            for path in catalog:
                path.read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
