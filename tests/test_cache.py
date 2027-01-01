"""`cw cache` shows what past runs left behind and removes it, never from under a run.

    .venv/bin/python -m unittest tests.test_cache -v
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest

from tests.test_architecture import FIXTURE, ROOT, system_with

BLOCK = "image.adjust.invert"
MONTH = 30 * 86400
# Holds the store from another process until it is killed.
HOLDER = """
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("store", sys.argv[1])
store = importlib.util.module_from_spec(spec)
spec.loader.exec_module(store)
with store.create({"state_dir": sys.argv[2]}, {}).running():
    print("holding", flush=True)
    time.sleep(60)
"""


class Cache(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = os.path.realpath(folder.name)
        self.state = os.path.join(self.folder, "state")
        self.system = system_with(state_dir=self.state)
        self.store, self.pipeline = self.system["store"], self.system["pipeline"]

    def run_block(self):
        return self.pipeline.run(BLOCK, [FIXTURE])[0]

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.system["interface"].main(["cache", *args])
        return code, out.getvalue(), err.getvalue()

    def age(self, seconds):
        then = time.time() - seconds
        for top in (self.store.objects, self.store.cache):
            for folder, _, names in os.walk(top):
                for name in names:
                    os.utime(os.path.join(folder, name), (then, then))

    def test_clear_removes_everything_and_the_next_run_starts_again(self):
        first = self.run_block()
        used = self.store.usage()
        self.assertEqual(used["files"], 3)                    # the input, the result and its cache entry
        self.assertEqual(self.store.clear(), {"files": 3, "bytes": used["bytes"]})
        self.assertEqual(self.store.usage()["files"], 0)
        self.assertFalse(os.path.exists(first["output"]["path"]))
        again = self.run_block()
        self.assertFalse(again["steps"][0]["cached"])
        self.assertTrue(os.path.isfile(again["output"]["path"]))

    def test_older_than_keeps_what_was_used_lately(self):
        self.run_block()
        self.assertEqual(self.store.clear(older_than_days=1)["files"], 0)
        self.age(MONTH)
        self.assertEqual(self.store.clear(older_than_days=7)["files"], 3)

    def test_using_a_cached_result_makes_it_recent(self):
        self.run_block()
        self.age(MONTH)
        self.assertTrue(self.run_block()["steps"][0]["cached"])
        self.assertEqual(self.store.clear(older_than_days=7)["files"], 0)
        self.assertTrue(self.run_block()["steps"][0]["cached"])

    def test_a_result_whose_file_has_gone_is_forgotten(self):
        result = self.run_block()
        then = time.time() - MONTH
        os.utime(result["output"]["path"], (then, then))     # only the file is old, not its cache entry
        self.assertEqual(self.store.clear(older_than_days=7)["files"], 2)
        self.assertEqual(os.listdir(self.store.cache), [])

    def test_leftover_work_is_removed(self):
        left = self.store.workspace()
        with open(os.path.join(left, "half.png"), "wb") as f:
            f.write(b"half")
        self.assertEqual(self.store.clear(older_than_days=7), {"files": 1, "bytes": 4})
        self.assertFalse(os.path.exists(left))

    def test_refuses_while_this_process_is_running(self):
        self.run_block()
        with self.store.running(), self.assertRaises(RuntimeError) as caught:
            self.store.clear()
        self.assertEqual(caught.exception.error["code"], "store.busy")
        self.assertEqual(self.store.usage()["files"], 3)

    def test_refuses_while_another_process_is_running_and_recovers_when_it_is_killed(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", HOLDER, os.path.join(ROOT, "modules", "store-cas-fs", "src", "machine.py"),
             self.state], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(holder.stdout.readline().strip(), "holding")
            code, _, err = self.cli("clear")
            self.assertEqual(code, 1)
            self.assertIn("store.busy", err)
        finally:
            holder.kill()
            holder.wait()
            holder.stdout.close()
        self.assertEqual(self.cli("clear")[0], 0)
        self.assertEqual(os.listdir(self.store.leases), [])

    def test_the_command_reports_and_clears(self):
        self.run_block()
        code, out, _ = self.cli()
        self.assertEqual(code, 0)
        self.assertIn("in 3 files", out)
        code, out, _ = self.cli("clear", "--older-than", "30")
        self.assertIn("removed 0 files", out)
        code, out, _ = self.cli("clear")
        self.assertIn("removed 3 files", out)

    def test_mistakes_remove_nothing(self):
        self.run_block()
        for args in (["everything"], ["--older-than", "3"], ["clear", "--older-then", "3"],
                     ["clear", "--older-than", "-1"], ["clear", "--older-than", "a week"],
                     ["clear", "--older-than"]):
            with self.subTest(args=args):
                code, _, err = self.cli(*args)
                self.assertEqual(code, 1)
                self.assertIn("cli.usage", err)
        self.assertEqual(self.store.usage()["files"], 3)


if __name__ == "__main__":
    unittest.main()
