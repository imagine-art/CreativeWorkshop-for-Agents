"""A provider with `network: none` runs without network access where the system can enforce it.

    .venv/bin/python -m unittest tests.test_network_sandbox -v
"""
import importlib.util
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("runtime_venv_machine", ROOT / "runtimes/runtime-venv/src/machine.py")
RUNTIME = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNTIME)

ENFORCED = bool(RUNTIME._network_sandbox())

# Answers every request with whether it could reach the port named in the request.
TOOL = """
import json, socket, sys
for line in sys.stdin:
    request = json.loads(line)
    try:
        socket.create_connection(("127.0.0.1", request["params"]["port"]), 2).close()
        reached = True
    except OSError:
        reached = False
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {"reached": reached}}), flush=True)
"""


class Selection(unittest.TestCase):
    def setUp(self):
        RUNTIME._network_sandbox.cache_clear()
        self.addCleanup(RUNTIME._network_sandbox.cache_clear)

    def choose(self, platform, euid=1000, works=lambda command: True, found=True):
        def probe(command, **_):
            return subprocess.CompletedProcess(command, 0 if works(command) else 1)
        with mock.patch.object(RUNTIME.sys, "platform", platform), \
                mock.patch.object(RUNTIME.shutil, "which", lambda name: f"/usr/bin/{name}" if found else None), \
                mock.patch.object(RUNTIME.os, "geteuid", lambda: euid, create=True), \
                mock.patch.object(RUNTIME.subprocess, "run", probe):
            return RUNTIME._network_sandbox()

    def test_linux_user_keeps_their_user_id(self):
        self.assertEqual(self.choose("linux"), ("/usr/bin/unshare", "--map-current-user", "--net", "--"))

    def test_linux_root_does_not_need_a_user_namespace(self):
        self.assertEqual(self.choose("linux", euid=0), ("/usr/bin/unshare", "--net", "--"))

    def test_linux_root_in_a_container_falls_back_to_a_user_namespace(self):
        prefix = self.choose("linux", euid=0, works=lambda command: "--map-current-user" in command)
        self.assertIn("--map-current-user", prefix)

    def test_systems_that_cannot_block_get_no_prefix(self):
        for platform, works, found in (("linux", lambda c: False, True), ("linux", lambda c: True, False),
                                       ("win32", lambda c: True, True), ("darwin", lambda c: True, False)):
            RUNTIME._network_sandbox.cache_clear()
            with self.subTest(platform=platform, found=found):
                self.assertEqual(self.choose(platform, works=works, found=found), ())

    def test_environment_setting(self):
        offline = {"machine": "tool", "runtime": {"network": "none"}}
        online = {"machine": "tool", "runtime": {"network": "runs"}}
        with mock.patch.object(RUNTIME, "_network_sandbox", lambda: ("block",)):
            for mode, manifest, expected in (("", offline, ("block",)), ("require", offline, ("block",)),
                                             ("off", offline, ()), ("", online, ()), ("require", online, ())):
                with self.subTest(mode=mode, manifest=manifest), \
                        mock.patch.dict(os.environ, {"CW_NETWORK_SANDBOX": mode}):
                    self.assertEqual(RUNTIME._sandbox_for(manifest), expected)
        with mock.patch.object(RUNTIME, "_network_sandbox", lambda: ()):
            for mode, code in (("require", "runtime.no-sandbox"), ("yes", "runtime.invalid-sandbox")):
                with self.subTest(mode=mode), mock.patch.dict(os.environ, {"CW_NETWORK_SANDBOX": mode}), \
                        self.assertRaises(RuntimeError) as caught:
                    RUNTIME._sandbox_for(offline)
                self.assertEqual(caught.exception.error["code"], code)


class RunningProvider(unittest.TestCase):
    """A real provider process, against a port that is listening on this computer."""

    def reaches(self, mode, network="none"):
        with tempfile.TemporaryDirectory() as work, socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            Path(work, "adapter.py").write_text(TOOL, encoding="utf-8")
            provider = {"dir": work, "manifest": {"machine": "probe", "entry": "adapter.py",
                                                  "runtime": {"python": "3.12", "network": network}}}
            runtime = RUNTIME.VenvRuntime(os.path.join(work, "state"))
            with mock.patch.object(runtime, "ensure", lambda _: os.path.join(work, "env")), \
                    mock.patch.object(RUNTIME, "_python", lambda _: sys.executable), \
                    mock.patch.dict(os.environ, {"CW_NETWORK_SANDBOX": mode}):
                session = runtime.session(provider)
                try:
                    return session.call("probe", {"port": server.getsockname()[1]})["reached"], session.sandboxed
                finally:
                    session.close()

    def test_without_the_block_the_port_is_reachable(self):
        self.assertEqual(self.reaches("off"), (True, False))

    def test_a_provider_that_declares_network_use_keeps_it(self):
        self.assertEqual(self.reaches("auto", network="runs"), (True, False))

    @unittest.skipUnless(ENFORCED, "this system cannot block the network for a process")
    def test_network_none_is_enforced(self):
        self.assertEqual(self.reaches("auto"), (False, True))


if __name__ == "__main__":
    unittest.main()
