"""SIGKILL of cw also stops the tool it started.

    .venv/bin/python -m unittest tests.test_sigkill_stops_tool -v
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUSY = "image.filter.blur"
# A busy tool starts a child of its own and never answers. Both stay in the tool's process group.
TOOL = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(os.path.join(WORK, "pids"), "w") as f:
    f.write(f"{os.getpid()} {child.pid}\\n")
time.sleep(60)
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@unittest.skipIf(os.name == "nt", "forced stop on Windows is a separate issue")
class SigkillStopsTool(unittest.TestCase):
    def test_tool_process_group_stops_after_cw_is_killed(self):
        with tempfile.TemporaryDirectory() as work:
            photo = os.path.join(work, "photo.png")
            shutil.copy(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), photo)
            tool = os.path.join(work, "providers", "blur")
            os.makedirs(tool)
            with open(os.path.join(tool, "adapter.py"), "w", encoding="utf-8") as f:
                f.write(f"WORK = {work!r}\n{TOOL}")
            with open(os.path.join(tool, "machine.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump({"machine": "blur", "kind": "provider", "implements": "provider-protocol@1",
                                "version": "1.0.0", "upstream": {"version": "1"}, "entry": "adapter.py",
                                "bindings": [f"{BUSY}@1"],
                                "runtime": {"type": "venv", "python": "3.12"}}, f)
            with open(os.path.join(ROOT, "assembly", "default.yaml"), encoding="utf-8") as f:
                assembly = yaml.safe_load(f)
            assembly["paths"] = {"spec_dir": os.path.join(ROOT, "spec"),
                                 "recipes_dir": os.path.join(work, "recipes"),
                                 "providers_dir": os.path.join(work, "providers"),
                                 "state_dir": os.path.join(work, "state")}
            os.makedirs(assembly["paths"]["recipes_dir"])
            path = os.path.join(work, "assembly.yaml")
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(assembly, f)

            pids_file = os.path.join(work, "pids")
            cw = subprocess.Popen(
                [sys.executable, os.path.join(ROOT, "assembly", "compose.py"), "run", BUSY, photo],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                env={**os.environ, "CW_ASSEMBLY": path, "CW_WORKSPACE": work})
            adapter = child = None
            try:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline and not os.path.isfile(pids_file):
                    if cw.poll() is not None:
                        err = cw.stderr.read().decode() if cw.stderr else ""
                        self.fail(f"cw stopped before the tool started: {err}")
                    time.sleep(0.05)
                self.assertTrue(os.path.isfile(pids_file), "the tool did not start")
                with open(pids_file, encoding="utf-8") as f:
                    adapter, child = [int(part) for part in f.read().split()]
                self.assertTrue(_alive(adapter), "the adapter is not running")
                self.assertTrue(_alive(child), "the adapter's child is not running")

                os.kill(cw.pid, signal.SIGKILL)
                cw.wait(5)

                deadline = time.monotonic() + 3
                while time.monotonic() < deadline and (_group_alive(adapter) or _alive(child)):
                    time.sleep(0.05)
                self.assertFalse(_group_alive(adapter), "the tool's process group is still running")
                self.assertFalse(_alive(adapter), "the adapter is still running")
                self.assertFalse(_alive(child), "the adapter's child is still running")
            finally:
                if cw.poll() is None:
                    cw.kill()
                    cw.wait()
                if cw.stderr:
                    cw.stderr.close()
                for pid in (adapter, child):
                    if pid:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                if adapter:
                    try:
                        os.killpg(adapter, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
