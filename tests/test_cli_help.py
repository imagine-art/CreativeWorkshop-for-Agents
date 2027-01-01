"""Tests for `cw <verb> --help`: every verb shows its own help.

    .venv/bin/python -m unittest discover -s tests -v
"""
import contextlib
import io
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "assembly"))
from compose import compose  # noqa: E402

FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")
VERBS = ("search", "describe", "plan", "run", "inspect", "add")


class VerbHelp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = compose(os.path.join(ROOT, "assembly", "default.yaml"))["interface"]

    def call(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_every_verb_shows_its_own_help(self):
        for verb in VERBS:
            for flag in ("--help", "-h"):
                with self.subTest(verb=verb, flag=flag):
                    code, out, err = self.call([verb, flag])
                    self.assertEqual(code, 0, err)
                    self.assertEqual(err, "")
                    self.assertTrue(out.startswith(f"cw {verb} "), out)
                    self.assertIn(f"  {verb} ", out)

    def test_help_after_the_other_arguments_shows_help_too(self):
        for argv in (["describe", "image.adjust.invert", "--help"],
                     ["run", "image.adjust.invert", FIXTURE, "--help"],
                     ["search", "blur", "--in", "Image", "-h"],
                     ["run", "image.adjust.invert", FIXTURE, "--explain", "--help"]):
            with self.subTest(argv=argv):
                code, out, err = self.call(argv)
                self.assertEqual(code, 0, err)
                self.assertTrue(out.startswith(f"cw {argv[0]} "), out)

    def test_run_help_does_not_run_anything(self):
        with contextlib.ExitStack() as stack:
            calls = [stack.enter_context(contextlib_mock(self.cli.pipeline, name)) for name in ("run", "plan")]
            code, out, _ = self.call(["run", "image.adjust.invert", FIXTURE, "--help"])
        self.assertEqual(code, 0)
        self.assertIn("-o path", out)
        for call in calls:
            call.assert_not_called()

    def test_help_where_a_value_belongs_is_still_a_missing_value(self):
        for argv, message in ((["run", "image.adjust.invert", FIXTURE, "-o", "-h"], "-o needs a path"),
                              (["run", "image.adjust.invert", FIXTURE, "-o", "--help"], "-o needs a path"),
                              (["plan", "image.adjust.tint", FIXTURE, "--black", "--help"], "--black needs a value"),
                              (["plan", "image.adjust.tint", FIXTURE, "--black", "-h"], "--black needs a value")):
            with self.subTest(argv=argv):
                code, out, err = self.call(argv)
                self.assertEqual(code, 1)
                self.assertIn(message, err)
                self.assertNotIn("cw plan ", out)
                self.assertNotIn("cw run ", out)

    def test_other_help_spellings_are_unchanged(self):
        for argv in (["--help"], ["-h"], ["help"], []):
            with self.subTest(argv=argv):
                code, out, _ = self.call(argv)
                self.assertEqual(code, 0)
                self.assertTrue(out.startswith("cw · CreativeWorkshop"), out)
        code, _, err = self.call(["search", "--inn"])
        self.assertEqual(code, 1)
        self.assertIn("unknown search flag --inn", err)


def contextlib_mock(target, name):
    from unittest import mock
    return mock.patch.object(target, name, wraps=getattr(target, name))


if __name__ == "__main__":
    unittest.main()
