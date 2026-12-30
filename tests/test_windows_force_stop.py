"""Windows forced-stop cleanup tests for runtime-venv Job Objects.

Verifies that when cw or cw-mcp is force-stopped on Windows (TerminateProcess / Popen.kill),
every provider process and its child/grandchild processes are terminated by the OS via
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, while independent sessions remain isolated and fallback
behavior still works if Job Object creation or assignment fails.

    .venv/Scripts/python.exe -m unittest tests.test_windows_force_stop -v
"""
import contextlib
import ctypes
import glob
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME_PATH = os.path.join(ROOT, "runtimes", "runtime-venv", "src", "machine.py")
FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_TERMINATE = 0x0001
_SYNCHRONIZE = 0x00100000
_DUPLICATE_SAME_ACCESS = 0x00000002
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102
_ERROR_ACCESS_DENIED = 5
_ERROR_INVALID_PARAMETER = 87

_WIN_HELPERS = None


def _load_runtime():
    spec = importlib.util.spec_from_file_location("cw_runtime_venv_win_test", RUNTIME_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _win_helpers():
    global _WIN_HELPERS
    if _WIN_HELPERS is not None:
        return _WIN_HELPERS
    from ctypes import wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenProcess.restype = wt.HANDLE
    k32.DuplicateHandle.argtypes = [
        wt.HANDLE, wt.HANDLE, wt.HANDLE, ctypes.POINTER(wt.HANDLE),
        wt.DWORD, wt.BOOL, wt.DWORD,
    ]
    k32.DuplicateHandle.restype = wt.BOOL
    k32.GetProcessTimes.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
        ctypes.POINTER(wt.FILETIME),
    ]
    k32.GetProcessTimes.restype = wt.BOOL
    k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k32.WaitForSingleObject.restype = wt.DWORD
    k32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
    k32.TerminateProcess.restype = wt.BOOL
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL
    _WIN_HELPERS = (k32, wt)
    return _WIN_HELPERS


def _creation_time(handle):
    k32, wt = _win_helpers()
    created, exited, kernel, user = wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
    if not k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                               ctypes.byref(kernel), ctypes.byref(user)):
        err = ctypes.get_last_error()
        raise OSError(err, f"GetProcessTimes failed with Win32 error {err}")
    return (created.dwHighDateTime << 32) | created.dwLowDateTime


class _TrackedProcess:
    """Retains a creation-time-verified Windows process handle so PID reuse can never fool checks or cleanup."""

    def __init__(self, name, pid, expected_created, handle=None, state="dead"):
        self.name = name
        self.pid = pid
        self.expected_created = expected_created
        self._handle = handle
        self.state = state

    @classmethod
    def from_popen(cls, name, proc):
        k32, wt = _win_helpers()
        cur = k32.GetCurrentProcess()
        dup = wt.HANDLE()
        if not k32.DuplicateHandle(cur, int(proc._handle), cur, ctypes.byref(dup),
                                   0, False, _DUPLICATE_SAME_ACCESS):
            err = ctypes.get_last_error()
            raise OSError(err, f"DuplicateHandle failed for {name} (pid={proc.pid}): {err}")
        try:
            created = _creation_time(dup.value)
        except Exception:
            k32.CloseHandle(dup.value)
            raise
        return cls(name, proc.pid, created, handle=dup.value, state="verified")

    @classmethod
    def attach(cls, name, pid, expected_created):
        if not pid or pid <= 0 or not expected_created:
            return cls(name, pid, expected_created, handle=None, state="dead")
        k32, _ = _win_helpers()
        rights = _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE | _PROCESS_TERMINATE
        handle = k32.OpenProcess(rights, False, pid)
        if handle:
            try:
                actual = _creation_time(handle)
            except OSError:
                k32.CloseHandle(handle)
                raise
            if actual != expected_created:
                k32.CloseHandle(handle)
                return cls(name, pid, expected_created, handle=None, state="dead")
            return cls(name, pid, expected_created, handle=handle, state="verified")

        err = ctypes.get_last_error()
        if err == _ERROR_INVALID_PARAMETER:
            return cls(name, pid, expected_created, handle=None, state="dead")
        if err == _ERROR_ACCESS_DENIED:
            # Distinguish PID reuse by an unrelated protected process from an inaccessible live test process.
            ro = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, pid)
            if ro:
                try:
                    actual = _creation_time(ro)
                finally:
                    k32.CloseHandle(ro)
                if actual != expected_created:
                    return cls(name, pid, expected_created, handle=None, state="dead")
                return cls(name, pid, expected_created, handle=None, state="access_denied")
            ro_err = ctypes.get_last_error()
            if ro_err == _ERROR_INVALID_PARAMETER:
                return cls(name, pid, expected_created, handle=None, state="dead")
            if ro_err == _ERROR_ACCESS_DENIED:
                return cls(name, pid, expected_created, handle=None, state="access_denied")
            raise OSError(ro_err, f"OpenProcess(query) failed for {name} (pid={pid}): {ro_err}")
        raise OSError(err, f"OpenProcess failed for {name} (pid={pid}): {err}")

    def status(self):
        if self.state == "access_denied":
            return "access_denied"
        if not self._handle:
            return "dead"
        k32, _ = _win_helpers()
        wait = k32.WaitForSingleObject(self._handle, 0)
        if wait == _WAIT_OBJECT_0:
            return "dead"
        if wait == _WAIT_TIMEOUT:
            return "alive"
        err = ctypes.get_last_error()
        raise OSError(err, f"WaitForSingleObject failed for {self.name} (pid={self.pid}): {err}")

    def terminate_if_verified_alive(self):
        if self.state != "verified" or not self._handle:
            return
        if self.status() != "alive":
            return
        k32, _ = _win_helpers()
        k32.TerminateProcess(self._handle, 1)

    def close(self):
        handle, self._handle = self._handle, None
        if handle:
            k32, _ = _win_helpers()
            k32.CloseHandle(handle)


# Helper snippet embedded in temporary test adapters and children to record exact (pid, creation_time)
# incrementally before doing any further work, enabling verified handle attachment and partial-startup cleanup.
_RECORD_SNIPPET = r"""
import ctypes, json, os
from ctypes import wintypes as _wt
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = _wt.HANDLE
_k32.OpenProcess.argtypes = [_wt.DWORD, _wt.BOOL, _wt.DWORD]
_k32.OpenProcess.restype = _wt.HANDLE
_k32.GetProcessTimes.argtypes = [
    _wt.HANDLE, ctypes.POINTER(_wt.FILETIME), ctypes.POINTER(_wt.FILETIME),
    ctypes.POINTER(_wt.FILETIME), ctypes.POINTER(_wt.FILETIME),
]
_k32.GetProcessTimes.restype = _wt.BOOL
_k32.CloseHandle.argtypes = [_wt.HANDLE]
_k32.CloseHandle.restype = _wt.BOOL

def _ctime(handle):
    c, e, k, u = _wt.FILETIME(), _wt.FILETIME(), _wt.FILETIME(), _wt.FILETIME()
    if not _k32.GetProcessTimes(handle, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
        return 0
    return (c.dwHighDateTime << 32) | c.dwLowDateTime

def _record(log_path, name, pid, handle=None):
    created = 0
    if handle is not None:
        created = _ctime(int(handle))
    elif pid == os.getpid():
        created = _ctime(_k32.GetCurrentProcess())
    else:
        h = _k32.OpenProcess(0x1000, False, pid)
        if h:
            try:
                created = _ctime(h)
            finally:
                _k32.CloseHandle(h)
    # One file per process: on Windows, two processes that append to one file can overwrite each other.
    path = log_path + "." + name
    with open(path + "~", "w", encoding="utf-8") as _f:
        json.dump({"name": name, "pid": pid, "created": created}, _f)
    os.replace(path + "~", path)
"""


def _read_started_records(log_path):
    records = {}
    for path in glob.glob(glob.escape(log_path) + ".*[!~]"):
        with open(path, encoding="utf-8") as f:
            item = json.load(f)
        records[item["name"]] = (item["pid"], item["created"])
    return records


def _wait_all_dead(tracked, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = {}
        for name, proc in tracked.items():
            st = proc.status()
            if st != "dead":
                remaining[name] = (proc.pid, st)
        if not remaining:
            return {}
        time.sleep(0.05)
    return {name: (proc.pid, proc.status()) for name, proc in tracked.items() if proc.status() != "dead"}


@unittest.skipUnless(os.name == "nt", "Windows Job Objects are only used on Windows")
class WindowsForceStopTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_runtime()
        self.work = tempfile.mkdtemp(prefix="cw-win-stop-")
        self.state_dir = os.path.join(self.work, "state")
        self.started_log = os.path.join(self.work, "started")
        self.tracked = {}
        self.cleanup_jobs = []

    def tearDown(self):
        # First read the records of any partially-started processes not yet attached.
        for name, (pid, created) in _read_started_records(self.started_log).items():
            if name not in self.tracked:
                with contextlib.suppress(OSError):
                    self.tracked[name] = _TrackedProcess.attach(name, pid, created)
        for proc in self.tracked.values():
            with contextlib.suppress(OSError):
                proc.terminate_if_verified_alive()
        # Also terminate any outer test-cleanup jobs used to guarantee zero partial-startup orphans.
        for job in self.cleanup_jobs:
            with contextlib.suppress(Exception):
                job.terminate()
                job.close()
        if self.tracked:
            _wait_all_dead(self.tracked, timeout=2.0)
        for proc in self.tracked.values():
            proc.close()
        _rmtree(self.work)

    def _track_from_log(self, expected_names):
        records = _read_started_records(self.started_log)
        for name in expected_names:
            self.assertIn(name, records, f"missing process identity record for {name}")
            pid, created = records[name]
            self.assertGreater(created, 0, f"missing creation time for {name} (pid={pid})")
            proc = _TrackedProcess.attach(name, pid, created)
            self.tracked[name] = proc
        return {name: self.tracked[name] for name in expected_names}

    def _spawn_with_cleanup_job(self, command, **kwargs):
        """Launch cw inside an outer cleanup Job Object kept open until tearDown.

        Keeping this outer job open until tearDown means killing cw during a test does NOT close it;
        only cw's own per-session Job Object can terminate providers during the test. If startup fails
        before any PIDs are logged, tearDown closes this job so zero partial-startup orphans survive.
        """
        proc, job = self.mod._spawn_process(command, **kwargs)
        if job is not None:
            self.cleanup_jobs.append(job)
        return proc

    def _make_provider(self, name, utility, code):
        folder = os.path.join(self.work, "providers", name)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "adapter.py"), "w", encoding="utf-8") as f:
            f.write(code)
        manifest = {
            "machine": name,
            "kind": "provider",
            "implements": "provider-protocol@1",
            "version": "1.0.0",
            "upstream": {"version": "1"},
            "entry": "adapter.py",
            "bindings": [f"{utility}@1"],
            "runtime": {"type": "venv", "python": "3.12"},
        }
        with open(os.path.join(folder, "machine.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(manifest, f)
        return {"dir": folder, "manifest": manifest}

    def _write_assembly(self, interface="default"):
        with open(os.path.join(ROOT, "assembly", f"{interface}.yaml"), encoding="utf-8") as f:
            assembly = yaml.safe_load(f)
        assembly["paths"] = {
            "spec_dir": os.path.join(ROOT, "spec"),
            "recipes_dir": os.path.join(self.work, "recipes"),
            "providers_dir": os.path.join(self.work, "providers"),
            "state_dir": self.state_dir,
        }
        path = os.path.join(self.work, f"assembly-{interface}.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(assembly, f)
        return path

    def test_tracked_process_distinguishes_pid_reuse_and_access_denied_from_dead(self):
        # Live process with mismatched creation time must be treated as dead (PID reuse) and never terminated.
        cur_pid = os.getpid()
        cur_handle = _win_helpers()[0].GetCurrentProcess()
        real_created = _creation_time(cur_handle)
        reused = _TrackedProcess.attach("reused", cur_pid, real_created + 1)
        self.assertEqual(reused.status(), "dead")
        reused.terminate_if_verified_alive()  # must be a no-op; current process stays alive
        reused.close()

        # Access denied on OpenProcess must be surfaced as access_denied, never silently reported as dead.
        k32, _ = _win_helpers()
        with mock.patch.object(k32, "OpenProcess", return_value=0), \
                mock.patch.object(ctypes, "get_last_error", return_value=_ERROR_ACCESS_DENIED):
            denied = _TrackedProcess.attach("protected", 4, 123456789)
        self.assertEqual(denied.status(), "access_denied")
        denied.terminate_if_verified_alive()
        denied.close()

        # Non-existent PID (ERROR_INVALID_PARAMETER) is reported as dead.
        with mock.patch.object(k32, "OpenProcess", return_value=0), \
                mock.patch.object(ctypes, "get_last_error", return_value=_ERROR_INVALID_PARAMETER):
            gone = _TrackedProcess.attach("gone", 999999, 123456789)
        self.assertEqual(gone.status(), "dead")
        gone.close()

    def test_force_stopping_cw_cli_terminates_provider_and_grandchildren(self):
        photo = os.path.join(self.work, "photo.png")
        shutil.copy(FIXTURE, photo)
        ready_file = os.path.join(self.work, "cli-ready.flag")
        helper_script = os.path.join(self.work, "record_sleep.py")
        with open(helper_script, "w", encoding="utf-8") as f:
            f.write(
                _RECORD_SNIPPET
                + "\nimport sys, time\n"
                + "_record(sys.argv[1], sys.argv[2], os.getpid())\n"
                + "time.sleep(60)\n"
            )
        child_script = os.path.join(self.work, "spawn_child.py")
        with open(child_script, "w", encoding="utf-8") as f:
            f.write(
                _RECORD_SNIPPET
                + "\nimport subprocess, sys, time\n"
                + "log_path, my_name, gc_name, helper, stay = sys.argv[1:6]\n"
                + "if my_name != '-': _record(log_path, my_name, os.getpid())\n"
                + "subprocess.Popen([sys.executable, helper, log_path, gc_name])\n"
                + "if stay == '1': time.sleep(60)\n"
            )

        adapter_code = (
            _RECORD_SNIPPET
            + "\nimport subprocess, sys, time\n"
            + f"log_path = {self.started_log!r}\n"
            + f"child_script = {child_script!r}\n"
            + f"helper_script = {helper_script!r}\n"
            + "_record(log_path, 'launcher', os.getppid())\n"
            + "_record(log_path, 'adapter', os.getpid())\n"
            + "subprocess.Popen([sys.executable, child_script, log_path, 'child', 'grandchild', helper_script, '1'])\n"
            + "inter = subprocess.Popen([sys.executable, child_script, log_path, '-', 'orphaned_grandchild', helper_script, '0'])\n"
            + "inter.wait(timeout=15)\n"
            + "deadline = time.monotonic() + 15\n"
            + "while time.monotonic() < deadline:\n"
            + "    if all(os.path.exists(log_path + '.' + n) for n in ('child', 'grandchild', 'orphaned_grandchild')):\n"
            + "        break\n"
            + "    time.sleep(0.05)\n"
            + f"with open({ready_file!r}, 'w', encoding='utf-8') as f:\n"
            + "    f.write('ready')\n"
            + "sys.stdin.readline()\n"
            + "time.sleep(60)\n"
        )
        self._make_provider("cli_worker", "image.filter.blur", adapter_code)
        asm_path = self._write_assembly("default")

        cw = self._spawn_with_cleanup_job(
            [sys.executable, os.path.join(ROOT, "assembly", "compose.py"), "run", "image.filter.blur", photo],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "CW_ASSEMBLY": asm_path, "CW_WORKSPACE": self.work},
        )
        self.tracked["cw"] = _TrackedProcess.from_popen("cw", cw)
        try:
            deadline = time.monotonic() + 45
            while not os.path.exists(ready_file) and time.monotonic() < deadline:
                if cw.poll() is not None:
                    out, err = cw.communicate()
                    self.fail(f"cw exited early ({cw.returncode}): {out.decode()} {err.decode()}")
                time.sleep(0.05)
            self.assertTrue(os.path.exists(ready_file), "provider did not become ready in time")

            expected = ("launcher", "adapter", "child", "grandchild", "orphaned_grandchild")
            downstream = self._track_from_log(expected)
            for name, proc in downstream.items():
                self.assertEqual(proc.status(), "alive", f"{name} ({proc.pid}) should be alive before force-stop")

            cw.kill()
            cw.wait(timeout=5)
            self.assertEqual(self.tracked["cw"].status(), "dead")

            survivors = _wait_all_dead(downstream, timeout=5.0)
            self.assertEqual(survivors, {}, f"processes survived cw force-stop: {survivors}")
        finally:
            if cw.poll() is None:
                cw.kill()
                cw.wait(timeout=5)
            for stream in (cw.stdout, cw.stderr):
                with contextlib.suppress(OSError):
                    stream.close()

    def test_force_stopping_cw_mcp_terminates_warm_and_busy_providers(self):
        photo = os.path.join(self.work, "photo.png")
        shutil.copy(FIXTURE, photo)
        ready_file = os.path.join(self.work, "mcp-ready.flag")

        first_code = (
            _RECORD_SNIPPET
            + "\nimport shutil, subprocess, sys\n"
            + f"log_path = {self.started_log!r}\n"
            + "_record(log_path, 'first_adapter', os.getpid())\n"
            + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            + "_record(log_path, 'first_child', child.pid, child._handle)\n"
            + "for line in sys.stdin:\n"
            + "    req = json.loads(line)\n"
            + "    out = os.path.join(req['params']['output_dir'], 'out.png')\n"
            + "    shutil.copy(req['params']['inputs']['image']['path'], out)\n"
            + "    print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'outputs': {'image': {'path': out}}}}), flush=True)\n"
        )
        second_code = (
            _RECORD_SNIPPET
            + "\nimport subprocess, sys, time\n"
            + f"log_path = {self.started_log!r}\n"
            + "_record(log_path, 'second_adapter', os.getpid())\n"
            + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            + "_record(log_path, 'second_child', child.pid, child._handle)\n"
            + f"with open({ready_file!r}, 'w', encoding='utf-8') as f:\n"
            + "    f.write('ready')\n"
            + "sys.stdin.readline()\n"
            + "time.sleep(60)\n"
        )
        self._make_provider("mcp_warm", "image.adjust.invert", first_code)
        self._make_provider("mcp_busy", "image.filter.blur", second_code)
        asm_path = self._write_assembly("mcp")
        recipe = os.path.join(self.work, "two-step.yaml")
        with open(recipe, "w", encoding="utf-8") as f:
            yaml.safe_dump({
                "recipe": "image.test.two",
                "version": "1.0.0",
                "summary": "two-step force-stop test",
                "input": "Image",
                "output": "Image",
                "steps": [{"image.adjust.invert": {}}, {"image.filter.blur": {}}],
            }, f)

        cw = self._spawn_with_cleanup_job(
            [sys.executable, os.path.join(ROOT, "assembly", "compose.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "CW_ASSEMBLY": asm_path, "CW_WORKSPACE": self.work},
        )
        self.tracked["cw_mcp"] = _TrackedProcess.from_popen("cw_mcp", cw)
        try:
            req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "run", "arguments": {"target": recipe, "files": [photo]}},
            }
            cw.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            cw.stdin.flush()

            deadline = time.monotonic() + 60
            while not os.path.exists(ready_file) and time.monotonic() < deadline:
                if cw.poll() is not None:
                    out, err = cw.communicate()
                    self.fail(f"cw-mcp exited early ({cw.returncode}): {out.decode()} {err.decode()}")
                time.sleep(0.05)
            self.assertTrue(os.path.exists(ready_file), "second provider did not start in time")

            expected = ("first_adapter", "first_child", "second_adapter", "second_child")
            downstream = self._track_from_log(expected)
            for name, proc in downstream.items():
                self.assertEqual(proc.status(), "alive", f"{name} ({proc.pid}) should be alive before force-stop")

            cw.kill()
            cw.wait(timeout=5)
            self.assertEqual(self.tracked["cw_mcp"].status(), "dead")

            survivors = _wait_all_dead(downstream, timeout=5.0)
            self.assertEqual(survivors, {}, f"processes survived cw-mcp force-stop: {survivors}")
        finally:
            if cw.poll() is None:
                cw.kill()
                cw.wait(timeout=5)
            for stream in (cw.stdin, cw.stdout, cw.stderr):
                with contextlib.suppress(OSError):
                    stream.close()

    def test_force_stopping_cw_after_job_assign_before_resume_terminates_suspended_child(self):
        """Once AssignProcessToJobObject completes, an abrupt kill before ResumeThread leaves no suspended zombie."""
        paused_flag = os.path.join(self.work, "post-assign-paused.flag")
        helper = os.path.join(self.work, "post_assign_helper.py")
        with open(helper, "w", encoding="utf-8") as f:
            f.write(
                _RECORD_SNIPPET
                + "\nimport importlib.util, subprocess, sys, time\n"
                + f"spec = importlib.util.spec_from_file_location('rt', {RUNTIME_PATH!r})\n"
                + "mod = importlib.util.module_from_spec(spec)\n"
                + "spec.loader.exec_module(mod)\n"
                + "def hold_before_resume(pid):\n"
                + f"    _record({self.started_log!r}, 'suspended_child', pid)\n"
                + f"    with open({paused_flag!r}, 'w', encoding='utf-8') as fp: fp.write('paused')\n"
                + "    time.sleep(60)\n"
                + "    return True\n"
                + "mod._resume_win_process = hold_before_resume\n"
                + "mod._spawn_process([sys.executable, '-c', 'import time; time.sleep(60)'], "
                + "stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)\n"
            )

        cw_helper = self._spawn_with_cleanup_job(
            [sys.executable, helper],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.tracked["cw_helper"] = _TrackedProcess.from_popen("cw_helper", cw_helper)
        try:
            deadline = time.monotonic() + 15
            while not os.path.exists(paused_flag) and time.monotonic() < deadline:
                if cw_helper.poll() is not None:
                    out, err = cw_helper.communicate()
                    self.fail(f"helper exited early ({cw_helper.returncode}): {out.decode()} {err.decode()}")
                time.sleep(0.05)
            self.assertTrue(os.path.exists(paused_flag), "helper did not pause before resume")

            tracked = self._track_from_log(("suspended_child",))
            self.assertEqual(tracked["suspended_child"].status(), "alive")

            cw_helper.kill()
            cw_helper.wait(timeout=5)
            self.assertEqual(_wait_all_dead(tracked, timeout=5.0), {})
        finally:
            if cw_helper.poll() is None:
                cw_helper.kill()
                cw_helper.wait(timeout=5)
            for stream in (cw_helper.stdout, cw_helper.stderr):
                with contextlib.suppress(OSError):
                    stream.close()

    def test_timeout_and_close_on_one_session_do_not_affect_independent_session(self):
        stalled = self._make_provider("stalled_tool", "image.filter.blur", (
            _RECORD_SNIPPET
            + "\nimport subprocess, sys, time\n"
            + f"log_path = {self.started_log!r}\n"
            + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            + "_record(log_path, 'stalled_child', child.pid, child._handle)\n"
            + "sys.stdin.readline()\n"
            + "time.sleep(60)\n"
        ))
        healthy = self._make_provider("healthy_tool", "image.adjust.invert", (
            _RECORD_SNIPPET
            + "\nimport subprocess, sys\n"
            + f"log_path = {self.started_log!r}\n"
            + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            + "_record(log_path, 'healthy_child', child.pid, child._handle)\n"
            + "for line in sys.stdin:\n"
            + "    req = json.loads(line)\n"
            + "    print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'ok': True}}), flush=True)\n"
        ))
        rt = self.mod.VenvRuntime(self.state_dir)
        with mock.patch.object(rt, "ensure", return_value=self.work), \
                mock.patch.object(self.mod, "_python", return_value=sys.executable):
            with mock.patch.dict(os.environ, CW_PROVIDER_TIMEOUT="1"):
                s_stalled = rt.session(stalled)
            with mock.patch.dict(os.environ, CW_PROVIDER_TIMEOUT="0"):
                s_healthy = rt.session(healthy)

        self.tracked["stalled_proc"] = _TrackedProcess.from_popen("stalled_proc", s_stalled.process)
        self.tracked["healthy_proc"] = _TrackedProcess.from_popen("healthy_proc", s_healthy.process)
        try:
            self.assertEqual(s_healthy.call("describe"), {"ok": True})
            healthy_tracked = self._track_from_log(("healthy_child",))
            self.assertEqual(healthy_tracked["healthy_child"].status(), "alive")

            with self.assertRaises(RuntimeError) as ctx:
                s_stalled.call("describe")
            self.assertEqual(ctx.exception.error["code"], "runtime.timeout")
            self.assertEqual(self.tracked["stalled_proc"].status(), "dead")

            stalled_tracked = self._track_from_log(("stalled_child",))
            self.assertEqual(_wait_all_dead(stalled_tracked, timeout=5.0), {})

            # Closing the timed-out session must not affect the independent healthy session or its child.
            s_stalled.close()
            self.assertEqual(self.tracked["healthy_proc"].status(), "alive")
            self.assertEqual(healthy_tracked["healthy_child"].status(), "alive")
            self.assertEqual(s_healthy.call("describe"), {"ok": True})
        finally:
            s_stalled.close()
            s_healthy.close()

        self.assertEqual(_wait_all_dead({"healthy_proc": self.tracked["healthy_proc"],
                                         "healthy_child": self.tracked["healthy_child"]}, timeout=5.0), {})

    def test_graceful_close_releases_job_and_cleans_up_stray_grandchild(self):
        provider = self._make_provider("polite_tool", "image.adjust.invert", (
            _RECORD_SNIPPET
            + "\nimport subprocess, sys\n"
            + f"log_path = {self.started_log!r}\n"
            + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            + "_record(log_path, 'stray_child', child.pid, child._handle)\n"
            + "for line in sys.stdin:\n"
            + "    req = json.loads(line)\n"
            + "    print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'ok': True}}), flush=True)\n"
        ))
        rt = self.mod.VenvRuntime(self.state_dir)
        with mock.patch.object(rt, "ensure", return_value=self.work), \
                mock.patch.object(self.mod, "_python", return_value=sys.executable):
            session = rt.session(provider)
        self.tracked["polite_proc"] = _TrackedProcess.from_popen("polite_proc", session.process)
        try:
            self.assertEqual(session.call("describe"), {"ok": True})
            stray = self._track_from_log(("stray_child",))
            self.assertEqual(stray["stray_child"].status(), "alive")
            self.assertIsNotNone(session._job)
        finally:
            session.close()

        self.assertEqual(session.process.returncode, 0)
        self.assertIsNone(session._job._handle)
        self.assertEqual(_wait_all_dead(stray, timeout=5.0), {})

    def test_fallback_when_job_creation_or_assignment_fails(self):
        rt = self.mod.VenvRuntime(self.state_dir)
        provider = self._make_provider("fallback_tool", "image.adjust.invert", (
            "import json, sys, time\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req['method'] == 'stall':\n"
            "        time.sleep(60)\n"
            "    print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'ok': True}}), flush=True)\n"
        ))
        for case, patcher in (
            ("create_fails", mock.patch.object(self.mod, "_create_win_job", return_value=None)),
            ("assign_fails", mock.patch.object(self.mod._WinJob, "assign", return_value=False)),
        ):
            with self.subTest(case=case), patcher, \
                    mock.patch.object(rt, "ensure", return_value=self.work), \
                    mock.patch.object(self.mod, "_python", return_value=sys.executable):
                with mock.patch.dict(os.environ, CW_PROVIDER_TIMEOUT="1"):
                    session = rt.session(provider)
                proc_key = f"fallback_proc_{case}"
                self.tracked[proc_key] = _TrackedProcess.from_popen(proc_key, session.process)
                try:
                    self.assertIsNone(session._job)
                    self.assertEqual(session.call("describe"), {"ok": True})
                    recorded_cmds = []

                    def fake_run(cmd, *args, **kwargs):
                        recorded_cmds.append(cmd)
                        return subprocess.CompletedProcess(cmd, 0)

                    with mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run):
                        with self.assertRaises(RuntimeError) as ctx:
                            session.call("stall")
                    self.assertEqual(ctx.exception.error["code"], "runtime.timeout")
                    self.assertEqual(len(recorded_cmds), 1)
                    self.assertTrue(recorded_cmds[0][0].lower().endswith("taskkill.exe"))
                    self.assertEqual(recorded_cmds[0][1:], ["/PID", str(session.process.pid), "/T", "/F"])
                    self.assertEqual(_wait_all_dead({proc_key: self.tracked[proc_key]}, timeout=5.0), {})
                finally:
                    session.close()

    def test_resume_failure_terminates_suspended_process_and_closes_handles(self):
        provider = self._make_provider("resume_fail_tool", "image.adjust.invert", "import time\ntime.sleep(60)\n")
        rt = self.mod.VenvRuntime(self.state_dir)
        real_popen = self.mod.subprocess.Popen
        tracked = {}

        def tracking_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            tracked["suspended_proc"] = _TrackedProcess.from_popen("suspended_proc", proc)
            self.tracked["suspended_proc"] = tracked["suspended_proc"]
            return proc

        with mock.patch.object(rt, "ensure", return_value=self.work), \
                mock.patch.object(self.mod, "_python", return_value=sys.executable), \
                mock.patch.object(self.mod.subprocess, "Popen", side_effect=tracking_popen), \
                mock.patch.object(self.mod, "_resume_win_process", return_value=False):
            with self.assertRaises(OSError):
                rt.session(provider)

        self.assertIn("suspended_proc", tracked)
        self.assertEqual(_wait_all_dead(tracked, timeout=5.0), {})


if __name__ == "__main__":
    unittest.main()
