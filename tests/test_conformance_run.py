"""Tests for the command line of conformance/run.py: help, listing and running selected checks.

    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "conformance", "run.py")
TIMEOUT = 180  # seconds; before arguments were read, --help ran every check and took far longer


def run(*args):
    return subprocess.run([sys.executable, "-X", "utf8", RUN, *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT)


def checked_lines(stdout):
    return [line for line in stdout.splitlines() if line.startswith(("  ✓ ", "  ✗ "))]


class ConformanceCommandLine(unittest.TestCase):
    def test_help_prints_usage_and_runs_no_checks(self):
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                done = run(flag)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn("usage:", done.stdout)
                self.assertIn("--list", done.stdout)
                self.assertEqual(checked_lines(done.stdout), [])
                self.assertNotIn(" passed · ", done.stdout)

    def test_unknown_option_fails_without_running_checks(self):
        done = run("--bogus")
        self.assertEqual(done.returncode, 2)
        self.assertIn("unrecognized arguments: --bogus", done.stderr)
        self.assertEqual(checked_lines(done.stdout), [])

    def test_unknown_name_fails_without_running_checks(self):
        done = run("image.filter.blurr")
        self.assertEqual(done.returncode, 2)
        self.assertIn("no utility or provider called image.filter.blurr", done.stderr)
        self.assertIn("image.filter.blur", done.stderr)
        self.assertEqual(checked_lines(done.stdout), [])

    def test_jobs_must_be_at_least_one(self):
        for value in ("0", "-2", "many"):
            with self.subTest(value=value):
                done = run("--jobs", value, "color.convert.name")
                self.assertEqual(done.returncode, 2)
                self.assertIn("--jobs", done.stderr)
                self.assertEqual(checked_lines(done.stdout), [])

    def test_list_names_every_check_without_running_it(self):
        done = run("--list")
        self.assertEqual(done.returncode, 0, done.stderr)
        listed = [line for line in done.stdout.splitlines() if line.startswith("  ")]
        self.assertGreater(len(listed), 100)
        self.assertEqual(checked_lines(done.stdout), [])
        self.assertIn(f"{len(listed)} checks", done.stdout)
        self.assertTrue(all(" · " in line for line in listed), listed[:5])

    def test_list_can_be_limited_to_one_provider(self):
        done = run("--list", "color-names")
        self.assertEqual(done.returncode, 0, done.stderr)
        listed = [line for line in done.stdout.splitlines() if line.startswith("  ")]
        self.assertTrue(listed)
        self.assertTrue(all(line.startswith("  color-names · ") for line in listed), listed)

    def test_one_utility_id_runs_only_that_check(self):
        done = run("image.adjust.invert")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        lines = checked_lines(done.stdout)
        self.assertEqual(len(lines), 1, done.stdout)
        self.assertTrue(lines[0].endswith(" · image.adjust.invert"), lines)
        self.assertIn("1 passed · 0 failed", done.stdout)

    def test_one_provider_runs_only_its_checks(self):
        listed = run("--list", "color-names")
        expected = sorted(line.strip() for line in listed.stdout.splitlines() if line.startswith("  "))
        done = run("color-names")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        ran = sorted(line[4:] for line in checked_lines(done.stdout))
        self.assertEqual(ran, expected)
        self.assertIn(f"{len(expected)} passed · 0 failed", done.stdout)

    def test_several_jobs_give_the_same_results_in_the_same_order(self):
        one = run("color-names", "image.adjust.invert")
        several = run("--jobs", "3", "color-names", "image.adjust.invert")
        self.assertEqual(one.returncode, 0, one.stdout + one.stderr)
        self.assertEqual(several.returncode, 0, several.stdout + several.stderr)
        self.assertEqual(checked_lines(several.stdout), checked_lines(one.stdout))
        self.assertGreaterEqual(len(checked_lines(one.stdout)), 2)


if __name__ == "__main__":
    unittest.main()
