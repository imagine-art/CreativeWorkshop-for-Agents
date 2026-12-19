"""Tests for minimal-fetch runtime provisioning.

Verifies that runtime-venv:
  - fetches only declared `source.paths` from git at depth 1 and strips `.git` history
  - makes sparse sources importable inside isolated `python -I` provider processes
  - verifies SHA256 before extracting a single declared binary from an archive
  - rejects unsafe paths and non-HTTPS binary URLs

    .venv/bin/python -m unittest tests/test_runtime_sparse.py -v
"""
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME_PATH = os.path.join(ROOT, "runtimes", "runtime-venv", "src", "machine.py")


def _rmtree(path):
    if not os.path.exists(path):
        return

    def _on_error(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            func(target)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_on_error)


def _load_runtime():
    spec = importlib.util.spec_from_file_location("cw_runtime_venv_test", RUNTIME_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_git_repo(path):
    """Create a multi-commit repo with needed files and unrelated bloat."""
    os.makedirs(os.path.join(path, "core"), exist_ok=True)
    os.makedirs(os.path.join(path, "bloat"), exist_ok=True)
    subprocess.run(["git", "init", "--quiet", path], check=True)
    subprocess.run(["git", "-C", path, "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", path, "config", "user.name", "Test"], check=True)

    with open(os.path.join(path, "bloat", "huge.txt"), "w", encoding="utf-8") as f:
        f.write("unused bloat commit 1\n")
    subprocess.run(["git", "-C", path, "add", "."], check=True)
    subprocess.run(["git", "-C", path, "commit", "--quiet", "-m", "initial"], check=True)

    with open(os.path.join(path, "core", "helper.py"), "w", encoding="utf-8") as f:
        f.write("VALUE = 42\n")
    with open(os.path.join(path, "bloat", "extra.txt"), "w", encoding="utf-8") as f:
        f.write("more unused bloat commit 2\n")
    subprocess.run(["git", "-C", path, "add", "."], check=True)
    subprocess.run(["git", "-C", path, "commit", "--quiet", "-m", "add core"], check=True)
    head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return head.stdout.strip()


class SparseSourceTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_runtime()
        self.tmp = tempfile.mkdtemp()
        self.state_dir = os.path.join(self.tmp, "state")
        self.repo_dir = os.path.join(self.tmp, "upstream")
        self.provider_dir = os.path.join(self.tmp, "provider")
        os.makedirs(os.path.join(self.provider_dir, "src"), exist_ok=True)

    def tearDown(self):
        _rmtree(self.tmp)

    def test_sparse_source_fetches_only_needed_paths_without_git_history(self):
        commit = _make_git_repo(self.repo_dir)
        adapter_path = os.path.join(self.provider_dir, "src", "adapter.py")
        with open(adapter_path, "w", encoding="utf-8") as f:
            f.write(
                "import json, os, sys\n"
                "from core import helper\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    res = {'value': helper.VALUE, 'src_dir': os.environ.get('CW_SOURCE_DIR', '')}\n"
                "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': res}) + '\\n')\n"
                "    sys.stdout.flush()\n"
            )

        provider = {
            "dir": self.provider_dir,
            "manifest": {
                "machine": "tiny-sparse",
                "entry": "src/adapter.py",
                "runtime": {
                    "type": "venv",
                    "python": "3.12",
                    "network": "none",
                    "source": {
                        "repo": self.repo_dir,
                        "ref": commit,
                        "paths": ["core/helper.py"],
                    },
                },
            },
        }
        rt = self.mod.VenvRuntime(self.state_dir)
        env = rt.ensure(provider)
        src_dir = os.path.join(env, "source")

        self.assertTrue(os.path.isfile(os.path.join(src_dir, "core", "helper.py")))
        self.assertFalse(os.path.exists(os.path.join(src_dir, "bloat")))
        self.assertFalse(os.path.exists(os.path.join(src_dir, ".git")))

        session = rt.session(provider)
        try:
            res = session.call("describe")
            self.assertEqual(res["value"], 42)
            self.assertEqual(res["src_dir"], src_dir)
        finally:
            session.close()

    def test_provider_timeout_stops_a_stalled_call(self):
        path = os.path.join(self.provider_dir, "src", "adapter.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("import sys, time\nsys.stdin.readline()\ntime.sleep(10)\n")
        provider = {"dir": self.provider_dir, "manifest": {"machine": "slow", "entry": "src/adapter.py"}}
        rt = self.mod.VenvRuntime(self.state_dir)
        with mock.patch.dict(os.environ, CW_PROVIDER_TIMEOUT="1"):
            session = rt.session(provider)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                session.call("describe")
            self.assertEqual(ctx.exception.error["code"], "runtime.timeout")
            self.assertIsNotNone(session.process.poll())
        finally:
            session.close()

    def test_invalid_timeout_fails_before_installing_the_provider(self):
        rt = self.mod.VenvRuntime(self.state_dir)
        for value in ("-1", "nan", "2 minutes"):
            with mock.patch.dict(os.environ, CW_PROVIDER_TIMEOUT=value), mock.patch.object(rt, "ensure") as ensure:
                with self.assertRaises(RuntimeError) as ctx:
                    rt.session({})
                self.assertEqual(ctx.exception.error["code"], "runtime.invalid-timeout")
                ensure.assert_not_called()

    def test_rejects_path_traversal_in_sparse_paths(self):
        for path in ("../outside", "D:/outside", "src/D:outside", "first\nsecond"):
            with self.assertRaises(RuntimeError) as ctx:
                self.mod._safe_relpath(path)
            self.assertEqual(ctx.exception.error["code"], "runtime.invalid-path")

    def test_rejects_invalid_environment_name_before_provisioning(self):
        rt = self.mod.VenvRuntime(self.state_dir)
        with mock.patch.object(self.mod, "_run") as run, self.assertRaises(RuntimeError) as ctx:
            rt.ensure({"dir": self.provider_dir, "manifest": {"machine": "../other"}})
        self.assertEqual(ctx.exception.error["code"], "runtime.invalid-path")
        run.assert_not_called()


class BinaryProvisionTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_runtime()
        self.tmp = tempfile.mkdtemp()
        self.state_dir = os.path.join(self.tmp, "state")
        self.provider_dir = os.path.join(self.tmp, "provider")
        os.makedirs(os.path.join(self.provider_dir, "src"), exist_ok=True)

    def tearDown(self):
        _rmtree(self.tmp)

    def _make_tar_gz(self, exe_name):
        archive = os.path.join(self.tmp, "tool-1.0.tar.gz")
        with tarfile.open(archive, "w:gz") as tf:
            script = b"@echo hello-from-bin\r\n" if os.name == "nt" else b"#!/bin/sh\necho hello-from-bin\n"
            info = tarfile.TarInfo(f"tool-1.0/bin/{exe_name}")
            info.size = len(script)
            tf.addfile(info, io.BytesIO(script))
            readme = b"ignored doc file\n"
            rinfo = tarfile.TarInfo("tool-1.0/README.md")
            rinfo.size = len(readme)
            tf.addfile(rinfo, io.BytesIO(readme))
        with open(archive, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        return archive, sha

    def test_binary_extracts_only_declared_executable_and_runs_in_session(self):
        exe_name = "mytool.cmd" if os.name == "nt" else "mytool"
        archive, sha = self._make_tar_gz(exe_name)
        plat = self.mod._platform_key()
        adapter_path = os.path.join(self.provider_dir, "src", "adapter.py")
        with open(adapter_path, "w", encoding="utf-8") as f:
            f.write(
                "import json, os, subprocess, sys\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                f"    exe = os.path.join(os.environ['CW_BIN_DIR'], {exe_name!r})\n"
                "    cmd = ['cmd', '/c', exe] if os.name == 'nt' else [exe]\n"
                "    out = subprocess.check_output(cmd, text=True, encoding='utf-8').strip()\n"
                "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'out': out}}) + '\\n')\n"
                "    sys.stdout.flush()\n"
            )

        provider = {
            "dir": self.provider_dir,
            "manifest": {
                "machine": "tiny-bin",
                "entry": "src/adapter.py",
                "runtime": {
                    "type": "venv",
                    "python": "3.12",
                    "network": "none",
                    "binary": {
                        plat: {
                            "url": "https://example.invalid/tool-1.0.tar.gz",
                            "sha256": sha,
                            "extract": f"tool-1.0/bin/{exe_name}",
                            "executable": exe_name,
                        }
                    },
                },
            },
        }

        def fake_download(url, expected_sha, dest):
            shutil.copyfile(archive, dest)
            self.assertEqual(expected_sha, sha)

        rt = self.mod.VenvRuntime(self.state_dir)
        with mock.patch.object(self.mod, "_download_verified", side_effect=fake_download):
            env = rt.ensure(provider)

        bin_dir = os.path.join(env, "bin")
        self.assertTrue(os.path.isfile(os.path.join(bin_dir, exe_name)))
        self.assertFalse(os.path.exists(os.path.join(bin_dir, "README.md")))

        session = rt.session(provider)
        try:
            res = session.call("describe")
            self.assertEqual(res["out"], "hello-from-bin")
        finally:
            session.close()

    def test_download_rejects_non_https_and_bad_sha256(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.mod._download_verified("http://example.invalid/a.tar.gz", "0" * 64, os.path.join(self.tmp, "x"))
        self.assertEqual(ctx.exception.error["code"], "runtime.invalid-url")

        with self.assertRaises(RuntimeError) as ctx:
            self.mod._download_verified("https://example.invalid/a.tar.gz", "not-a-sha", os.path.join(self.tmp, "x"))
        self.assertEqual(ctx.exception.error["code"], "runtime.invalid-checksum")


if __name__ == "__main__":
    unittest.main()
