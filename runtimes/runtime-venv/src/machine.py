"""runtime@1: one isolated virtual environment per provider, started as a separate process.

Isolation is what keeps providers independent: each has its own dependencies (no shared
dependency tree), its own process (a crash affects nobody else), and no network when its
manifest says `network: none`: with sandbox-exec on macOS, and with a private network namespace
(util-linux `unshare`) on Linux. CW_NETWORK_SANDBOX=require refuses to run such a provider where neither
works; CW_NETWORK_SANDBOX=off runs it with the network.

Minimal-fetch provisioning (never clone full upstream history or unused files):
  - `requirements`: pinned PyPI packages installed into the provider's own venv.
  - `source`:       shallow, blobless sparse git checkout (`--depth 1 --filter=blob:none --sparse`)
                    fetching only declared `paths` at a pinned `ref`, with `.git` stripped.
  - `binary`:       single OS/arch prebuilt binary or archive entry, SHA256-verified, extracted
                    directly into `<env>/bin` with no repository clone.
  - `files`:        single files the tool reads (model weights, fonts), SHA256-verified, placed in
                    `<env>/files`. Downloads are kept by checksum, so upgrading a tool reuses them.
"""
import contextlib
import functools
import glob
import hashlib
import json
import os
import platform
import posixpath
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

NO_NETWORK = "(version 1)(allow default)(deny network*)"
_ARCH_ALIASES = {"aarch64": "arm64", "arm64": "arm64", "amd64": "x86_64", "x86_64": "x86_64"}
_WIN_KEEP_ENV = (
    "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP",
    "PATHEXT", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "SYSTEMDRIVE",
    "HOMEDRIVE", "HOMEPATH", "OS", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES",
)


@functools.cache
def _network_sandbox():
    """The command prefix that runs a program without network access on this machine, or () if it has none."""
    if sys.platform == "darwin":
        return ("sandbox-exec", "-p", NO_NETWORK) if shutil.which("sandbox-exec") else ()
    if not sys.platform.startswith("linux"):
        return ()
    unshare = shutil.which("unshare")
    if not unshare:
        return ()
    # A new, empty network namespace. Ordinary users get one inside a user namespace that keeps their own
    # user id. Root can make one directly and keeps its access to files owned by other users.
    ways = [("--map-current-user", "--net")]
    if os.geteuid() == 0:
        ways.insert(0, ("--net",))
    for way in ways:
        prefix = (unshare, *way, "--")
        # Containers and some distributions forbid this, so try it instead of guessing from versions.
        try:
            probe = subprocess.run([*prefix, sys.executable, "-I", "-c", ""], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return prefix
    return ()


def _sandbox_for(manifest):
    """The prefix for a provider's command, following its manifest and CW_NETWORK_SANDBOX."""
    mode = os.environ.get("CW_NETWORK_SANDBOX") or "auto"
    if mode not in ("auto", "require", "off"):
        raise _error("runtime.invalid-sandbox", "CW_NETWORK_SANDBOX must be auto, require or off",
                     "unset it to block the network wherever this system can")
    if mode == "off" or manifest.get("runtime", {}).get("network", "none") != "none":
        return ()
    prefix = _network_sandbox()
    if mode == "require" and not prefix:
        raise _error("runtime.no-sandbox",
                     f"cannot block the network for {manifest['machine']} on this system",
                     "on Linux, allow unprivileged user namespaces or install util-linux unshare; "
                     "or unset CW_NETWORK_SANDBOX to run without the block")
    return prefix


def _platform_key():
    os_name = "darwin" if sys.platform == "darwin" else ("windows" if sys.platform.startswith("win") else "linux")
    arch = _ARCH_ALIASES.get(platform.machine().lower(), platform.machine().lower())
    return f"{os_name}-{arch}"


def _safe_relpath(rel):
    """Ensure a manifest-declared relative path cannot escape its destination directory."""
    if not isinstance(rel, str) or not rel.strip():
        raise _error("runtime.invalid-path", f"invalid empty path: {rel!r}", "use a clean relative path")
    norm = posixpath.normpath(rel.replace("\\", "/"))
    if norm.startswith(("/", "..")) or norm == "." or any(c in rel for c in ":\0\r\n"):
        raise _error("runtime.invalid-path", f"unsafe path {rel!r}", "paths must stay inside the workspace")
    return norm


def _safe_filename(name):
    norm = _safe_relpath(name)
    if "/" in norm or name != norm:
        raise _error("runtime.invalid-path", f"expected a plain filename, got {name!r}",
                     "use a single filename without directories")
    return norm


def _download_verified(url, expected_sha256, dest_path):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise _error("runtime.invalid-url", f"refusing non-HTTPS binary URL: {url!r}", "use an https:// release URL")
    expected = (expected_sha256 or "").strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise _error("runtime.invalid-checksum", "binary requires a 64-character sha256 checksum",
                     "pin the exact sha256 digest in machine.yaml")
    digest = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CreativeWorkshop/0.1"})
        for delay in (2, 5, 10, None):
            try:
                response = urllib.request.urlopen(req, timeout=180)
                break
            except urllib.error.HTTPError as exc:
                exc.close()
                if delay is None or exc.code not in {429, 500, 502, 503, 504}:
                    raise
                time.sleep(delay)
        with response as resp, open(dest_path, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
    except Exception as exc:
        raise _error("runtime.download-failed", f"could not download {url}: {exc}",
                     "check your network connection and verify the release URL")
    actual = digest.hexdigest()
    if actual != expected:
        raise _error("runtime.checksum-mismatch",
                     f"sha256 mismatch for {url}: expected {expected}, got {actual}",
                     "verify the upstream release artifact and update the pinned sha256")


def _extract_single_member(archive_path, extract_target, dest_path):
    """Extract only the single declared file from a tar/zip archive (no extractall)."""
    target_norm = _safe_relpath(extract_target)
    target_base = posixpath.basename(target_norm)
    lower = archive_path.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            match = next((n for n in names if posixpath.normpath(n.replace("\\", "/")) == target_norm), None)
            if match is None:
                match = next((n for n in names if posixpath.basename(n.replace("\\", "/")) == target_base), None)
            if match is None:
                raise _error("runtime.extract-failed", f"{extract_target!r} not found in archive",
                             "check runtime.binary.*.extract in machine.yaml")
            with zf.open(match, "r") as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        return
    if lower.endswith((".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            match = next((m for m in members if posixpath.normpath(m.name.replace("\\", "/")) == target_norm), None)
            if match is None:
                match = next((m for m in members if posixpath.basename(m.name.replace("\\", "/")) == target_base), None)
            if match is None:
                raise _error("runtime.extract-failed", f"{extract_target!r} not found in archive",
                             "check runtime.binary.*.extract in machine.yaml")
            src = tf.extractfile(match)
            if src is None:
                raise _error("runtime.extract-failed", f"could not read {match.name!r} from archive",
                             "check the archive format")
            with src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        return
    shutil.copyfile(archive_path, dest_path)


@contextlib.contextmanager
def _locked(path):
    """Hold an exclusive lock on `path`, so two processes never build one environment at once."""
    with open(path, "a+b") as f:
        if os.name != "nt":
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
            yield           # closing the file releases the lock
            return
        import msvcrt
        while True:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError:      # LK_LOCK gives up after ten seconds; keep waiting
                pass
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _rmtree(path):
    """Cross-platform rmtree that clears Windows read-only attributes (e.g. .git/objects)."""
    def _on_err(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except Exception:
            pass
    if os.path.exists(path):
        shutil.rmtree(path, onerror=_on_err)


def _fetch_sparse_source(source, dest_dir):
    """Fetch only the declared paths from a git repo at depth 1 (no full commit history)."""
    repo = source.get("repo")
    ref = source.get("ref")
    raw_paths = source.get("paths") or []
    if not repo or not ref or not raw_paths:
        raise _error("runtime.invalid-source", "runtime.source requires repo, ref, and non-empty paths",
                     "declare repo, pinned ref, and exact paths in machine.yaml")
    paths = ["/" + _safe_relpath(p) for p in raw_paths]
    git = shutil.which("git")
    if not git:
        raise _error("runtime.missing-git", "git is required to fetch sparse provider sources",
                     "install git and try again")
    _rmtree(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    _run([git, "init", "--quiet", dest_dir])
    _run([git, "-C", dest_dir, "remote", "add", "origin", repo])
    _run([git, "-C", dest_dir, "sparse-checkout", "init", "--no-cone"])
    _run([git, "-C", dest_dir, "sparse-checkout", "set", "--no-cone", *paths])
    # Prefer blobless shallow fetch (downloads only the trees + requested blobs, zero history).
    filtered = subprocess.run([git, "-C", dest_dir, "fetch", "--quiet", "--depth", "1",
                               "--filter=blob:none", "origin", ref],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    if filtered.returncode != 0:
        _run([git, "-C", dest_dir, "fetch", "--quiet", "--depth", "1", "origin", ref])
    _run([git, "-C", dest_dir, "checkout", "--quiet", "--detach", "FETCH_HEAD"])
    if source.get("strip_git", True):
        _rmtree(os.path.join(dest_dir, ".git"))


def _site_packages(env):
    win = os.path.join(env, "Lib", "site-packages")
    if os.path.isdir(win):
        return win
    matches = glob.glob(os.path.join(env, "lib", "python*", "site-packages"))
    return matches[0] if matches else None


def _write_source_pth(env, source_dir, subdirs):
    site_dir = _site_packages(env)
    if not site_dir:
        return
    entries = []
    for sub in (subdirs or [""]):
        entry = os.path.join(source_dir, *_safe_relpath(sub).split("/")) if sub else source_dir
        entries.append(os.path.abspath(entry))
    with open(os.path.join(site_dir, "_cw_source.pth"), "w", encoding="utf-8") as f:
        f.write("\n".join(entries) + "\n")


class VenvRuntime:
    def __init__(self, state_dir):
        self.envs = os.path.join(state_dir, "envs")
        self.logs = os.path.join(state_dir, "logs")
        self.downloads = os.path.join(state_dir, "downloads")
        os.makedirs(self.envs, exist_ok=True)
        os.makedirs(self.logs, exist_ok=True)

    def ensure(self, provider):
        manifest, folder = provider["manifest"], provider["dir"]
        runtime = manifest.get("runtime", {})
        python = str(runtime.get("python", "3.12"))
        env = os.path.join(self.envs, _safe_filename(manifest["machine"]))

        req_rel = runtime.get("requirements")
        req_path = os.path.join(folder, _safe_relpath(req_rel or "requirements.txt"))
        has_req = os.path.isfile(req_path)
        if req_rel and not has_req:
            raise _error("runtime.missing-requirements", f"missing requirements file {req_path}",
                         "check runtime.requirements in machine.yaml")
        if has_req:
            with open(req_path, "rb") as f:
                req_bytes = f.read()
        else:
            req_bytes = b""

        source = runtime.get("source")
        binary_map = runtime.get("binary")
        plat = _platform_key()
        binary_spec = binary_map.get(plat) if isinstance(binary_map, dict) else None
        if binary_map and binary_spec is None:
            raise _error("runtime.unsupported-platform",
                         f"{manifest['machine']} has no prebuilt binary for {plat}",
                         f"supported platforms: {', '.join(sorted(binary_map))}")

        stamp_payload = (
            req_bytes
            + python.encode()
            + json.dumps({"source": source, "binary": binary_spec}, sort_keys=True).encode()
        )
        files = runtime.get("files") or []
        if files:
            stamp_payload += json.dumps(files, sort_keys=True).encode()
        stamp = hashlib.sha256(stamp_payload).hexdigest()
        stamp_file = os.path.join(env, ".cw-stamp")

        def ready():
            if not os.path.exists(stamp_file):
                return False
            with open(stamp_file, encoding="utf-8") as f:
                return f.read() == stamp

        if ready():
            return env

        with _locked(env + ".lock"):
            if ready():                 # another process built it while we waited
                return env
            uv = shutil.which("uv")
            if uv:
                _run([uv, "venv", "--quiet", "--clear", "--python", python, env])
                if _has_requirements(req_bytes):
                    _run([uv, "pip", "install", "--quiet", "--python", _python(env), "-r", req_path])
            else:
                _run([sys.executable, "-m", "venv", "--clear", env])
                if _has_requirements(req_bytes):
                    _run([_python(env), "-m", "pip", "install", "--quiet", "-r", req_path])

            if source:
                source_dir = os.path.join(env, "source")
                _fetch_sparse_source(source, source_dir)
                _write_source_pth(env, source_dir, source.get("python_path"))

            if binary_spec:
                self._install_binary(binary_spec, os.path.join(env, "bin"))

            for spec in files:
                self._install_file(spec, os.path.join(env, "files"))

            with open(stamp_file, "w", encoding="utf-8") as f:
                f.write(stamp)
        return env

    def _install_binary(self, spec, bin_dir):
        os.makedirs(bin_dir, exist_ok=True)
        exe = _safe_filename(spec["executable"])
        dest = os.path.join(bin_dir, exe)
        suffix = _archive_suffix(spec["url"])
        fd, tmp = tempfile.mkstemp(prefix="cw-bin-", suffix=suffix)
        os.close(fd)
        try:
            _download_verified(spec["url"], spec.get("sha256"), tmp)
            if spec.get("extract"):
                _extract_single_member(tmp, spec["extract"], dest)
            else:
                shutil.copyfile(tmp, dest)
            if os.name != "nt":
                os.chmod(dest, os.stat(dest).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _install_file(self, spec, files_dir):
        dest = os.path.join(files_dir, *_safe_relpath(spec.get("path")).split("/"))
        sha256 = str(spec.get("sha256") or "").strip().lower()
        kept = os.path.join(self.downloads, _safe_filename(sha256))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.makedirs(self.downloads, exist_ok=True)
        if not os.path.exists(kept):
            fd, tmp = tempfile.mkstemp(dir=self.downloads, prefix="cw-part-")
            os.close(fd)
            try:
                _download_verified(spec.get("url") or "", sha256, tmp)
                os.replace(tmp, kept)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        try:
            os.link(kept, dest)
        except OSError:            # another disk, or a filesystem without links
            shutil.copyfile(kept, dest)

    def session(self, provider):
        try:
            timeout = int(os.environ.get("CW_PROVIDER_TIMEOUT", "0"))
            if not 0 <= timeout <= threading.TIMEOUT_MAX:
                raise ValueError
        except ValueError:
            raise _error("runtime.invalid-timeout", "CW_PROVIDER_TIMEOUT must be a non-negative integer",
                         "set the limit in seconds or use 0 to disable it")
        manifest = provider["manifest"]
        sandbox = _sandbox_for(manifest)      # before setup: a refusal should not cost a download
        env = self.ensure(provider)
        command = [*sandbox, _python(env), "-I", "-X", "utf8",
                   os.path.join(provider["dir"], _safe_relpath(manifest["entry"]))]
        proc_env = _base_proc_env(env)
        bin_dir = os.path.join(env, "bin")
        if os.path.isdir(bin_dir):
            proc_env["PATH"] = f"{bin_dir}{os.pathsep}{proc_env['PATH']}"
            proc_env["CW_BIN_DIR"] = bin_dir
        source_dir = os.path.join(env, "source")
        if os.path.isdir(source_dir):
            proc_env["CW_SOURCE_DIR"] = source_dir
        files_dir = os.path.join(env, "files")
        if os.path.isdir(files_dir):
            proc_env["CW_FILES_DIR"] = files_dir
        log = open(os.path.join(self.logs, f"{manifest['machine']}.log"), "a", encoding="utf-8")
        try:
            process, job = _spawn_process(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", errors="replace", cwd=provider["dir"],
                env=proc_env, start_new_session=os.name != "nt",
            )
        except BaseException:
            log.close()
            raise
        try:
            watch, watcher = _watch_parent_death(process)
        except OSError:
            _kill_tool(process)
            log.close()
            raise
        return Session(manifest["machine"], process, log, bool(sandbox), timeout, job, watch, watcher)


def _kill_tool(process):
    if os.name == "nt":
        process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _watch_parent_death(process):
    """Keep a pipe whose close tells a watcher that cw is gone, including after SIGKILL."""
    if os.name == "nt":
        return None, None
    death_r, death_w = os.pipe()
    watcher = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watch_parent.py")
    try:
        watcher_proc = subprocess.Popen(
            [sys.executable, watcher, str(process.pid), str(death_r)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=(death_r,), start_new_session=True)
    except OSError:
        os.close(death_r)
        os.close(death_w)
        raise
    os.close(death_r)
    return death_w, watcher_proc


class Session:
    def __init__(self, name, process, log, sandboxed, timeout, job=None, watch=None, watcher=None):
        self.name, self.process, self.log, self.sandboxed = name, process, log, sandboxed
        self._job = job
        self.next_id = 0
        self.timeout = timeout
        self.watch = watch
        self.watcher = watcher

    def _stop(self):
        if os.name == "nt":
            stopped = self._job is not None and self._job.terminate()
            if not stopped:
                try:
                    tool = os.path.join(os.environ["SYSTEMROOT"], "System32", "taskkill.exe")
                    subprocess.run([tool, "/PID", str(self.process.pid), "/T", "/F"], timeout=5,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except (KeyError, OSError, subprocess.TimeoutExpired):
                    pass
                self.process.kill()
        else:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.process.wait(timeout=5)

    def _reply(self):
        """The provider's reply, or None if it stopped. Libraries sometimes print to the same stream: that goes to the log."""
        for line in self.process.stdout:
            # A diagnostic may end without a newline. The reply can start with any field.
            for match in re.finditer(r'\{\s*"(?:jsonrpc|id|result|error)"\s*:', line):
                try:
                    reply = json.loads(line[match.start():])
                except ValueError:
                    continue
                if (reply.get("jsonrpc") != "2.0" or type(reply.get("id")) is not int
                        or reply["id"] != self.next_id or ("result" in reply) == ("error" in reply)):
                    continue
                if "error" in reply and not (isinstance(reply["error"], dict)
                                              and isinstance(reply["error"].get("message"), str)):
                    continue
                if match.start():
                    self.log.write(line[:match.start()])
                    self.log.flush()
                return reply
            self.log.write(line)
            self.log.flush()
        return None

    def call(self, method, params=None):
        self.next_id += 1
        timed_out = False

        def expire():
            nonlocal timed_out
            timed_out = True
            self._stop()

        if self.timeout:
            timer = threading.Timer(self.timeout, expire)
            timer.start()
        try:
            self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.next_id,
                                                 "method": method, "params": params or {}}) + "\n")
            self.process.stdin.flush()
            response = self._reply()
        except (BrokenPipeError, OSError):
            response = None
        except KeyboardInterrupt:
            self._stop()
            raise
        finally:
            if self.timeout:
                timer.cancel()
                timer.join()
        if timed_out:
            raise _error("runtime.timeout", f"provider {self.name} exceeded {self.timeout} seconds",
                         "increase CW_PROVIDER_TIMEOUT for longer jobs or set it to 0")
        if response is None:
            raise _error("runtime.crashed", f"provider {self.name} stopped unexpectedly",
                         f"see .cw/logs/{self.name}.log")
        if "error" in response:
            data = response["error"].get("data") or {}
            raise _error(data.get("code", "provider.failed"), data.get("message", response["error"]["message"]),
                         data.get("fix", ""))
        return response["result"]

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._stop()
        finally:
            if self._job is not None:
                self._job.close()
            for stream in (self.process.stdin, self.process.stdout):
                try:
                    if stream and not stream.closed:
                        stream.close()
                except OSError:
                    pass
            self.log.close()
            if self.watch is not None:
                try:
                    os.close(self.watch)
                except OSError:
                    pass
                self.watch = None
            if self.watcher is not None:
                try:
                    self.watcher.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.watcher.kill()
                    self.watcher.wait()
                self.watcher = None


_WIN_CREATE_SUSPENDED = 0x00000004
_WIN_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_WIN_TH32CS_SNAPTHREAD = 0x00000004
_WIN_THREAD_SUSPEND_RESUME = 0x0002
_WIN_API = None
_WIN_API_LOCK = threading.Lock()


def _win_api():
    """Bind the Win32 Job Object and thread-resume APIs lazily with explicit signatures."""
    global _WIN_API
    if _WIN_API is not None:
        return _WIN_API
    with _WIN_API_LOCK:
        if _WIN_API is not None:
            return _WIN_API
        import ctypes
        from ctypes import wintypes as wt

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class _ThreadEntry32(ctypes.Structure):
            _fields_ = [
                ("dwSize", wt.DWORD),
                ("cntUsage", wt.DWORD),
                ("th32ThreadID", wt.DWORD),
                ("th32OwnerProcessID", wt.DWORD),
                ("tpBasePri", wt.LONG),
                ("tpDeltaPri", wt.LONG),
                ("dwFlags", wt.DWORD),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
        k32.CreateJobObjectW.restype = wt.HANDLE
        k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
        k32.SetInformationJobObject.restype = wt.BOOL
        k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        k32.AssignProcessToJobObject.restype = wt.BOOL
        k32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
        k32.TerminateJobObject.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL
        k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
        k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
        k32.Thread32First.argtypes = [wt.HANDLE, ctypes.POINTER(_ThreadEntry32)]
        k32.Thread32First.restype = wt.BOOL
        k32.Thread32Next.argtypes = [wt.HANDLE, ctypes.POINTER(_ThreadEntry32)]
        k32.Thread32Next.restype = wt.BOOL
        k32.OpenThread.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.OpenThread.restype = wt.HANDLE
        k32.ResumeThread.argtypes = [wt.HANDLE]
        k32.ResumeThread.restype = wt.DWORD

        _WIN_API = (k32, ctypes, _ExtendedLimitInfo, _ThreadEntry32, wt.HANDLE(-1).value)
        return _WIN_API


class _WinJob:
    """Windows Job Object with KILL_ON_JOB_CLOSE so a force-stopped cw cannot leave tools running."""
    def __init__(self, handle, k32):
        self._handle = handle
        self._k32 = k32
        self._lock = threading.Lock()

    def assign(self, process):
        with self._lock:
            if not self._handle:
                return False
            proc_handle = getattr(process, "_handle", None)
            if not isinstance(proc_handle, int) or isinstance(proc_handle, bool) or not proc_handle:
                return False
            return bool(self._k32.AssignProcessToJobObject(self._handle, proc_handle))

    def terminate(self, exit_code=1):
        with self._lock:
            if not self._handle:
                return False
            return bool(self._k32.TerminateJobObject(self._handle, exit_code))

    def close(self):
        with self._lock:
            handle, self._handle = self._handle, None
        if handle:
            self._k32.CloseHandle(handle)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _create_win_job():
    k32, ctypes, ext_info_cls, _, _ = _win_api()
    handle = k32.CreateJobObjectW(None, None)
    if not handle:
        return None
    info = ext_info_cls()
    info.BasicLimitInformation.LimitFlags = _WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(
        handle, _WIN_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
    ):
        k32.CloseHandle(handle)
        return None
    return _WinJob(handle, k32)


def _resume_win_process(pid):
    k32, ctypes, _, thread_entry_cls, invalid_handle = _win_api()
    snap = k32.CreateToolhelp32Snapshot(_WIN_TH32CS_SNAPTHREAD, 0)
    if not snap or snap == invalid_handle:
        return False
    resumed = False
    try:
        entry = thread_entry_cls(dwSize=ctypes.sizeof(thread_entry_cls))
        ok = k32.Thread32First(snap, ctypes.byref(entry))
        while ok:
            if entry.th32OwnerProcessID == pid:
                thread = k32.OpenThread(_WIN_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if thread:
                    try:
                        if k32.ResumeThread(thread) != 0xFFFFFFFF:
                            resumed = True
                    finally:
                        k32.CloseHandle(thread)
            ok = k32.Thread32Next(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return resumed


def _spawn_process(command, **kwargs):
    """Start a provider process, placing it in a Windows KILL_ON_JOB_CLOSE job before it executes."""
    if os.name != "nt":
        return subprocess.Popen(command, **kwargs), None
    job = _create_win_job()
    if job is None:
        return subprocess.Popen(command, **kwargs), None
    flags = kwargs.pop("creationflags", 0)
    try:
        process = subprocess.Popen(command, creationflags=flags | _WIN_CREATE_SUSPENDED, **kwargs)
    except BaseException:
        job.close()
        raise
    try:
        if not job.assign(process):
            job.close()
            job = None
        if not _resume_win_process(process.pid):
            raise OSError(f"could not resume provider process {process.pid}")
    except BaseException:
        if job is not None:
            job.terminate()
            job.close()
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            process.wait(timeout=5)
        for stream in (process.stdin, process.stdout):
            with contextlib.suppress(OSError):
                if stream and not stream.closed:
                    stream.close()
        raise
    return process, job


def _base_proc_env(env):
    if os.name == "nt":
        proc_env = {k: os.environ[k] for k in _WIN_KEEP_ENV if k in os.environ}
        sys_root = proc_env.get("SYSTEMROOT") or proc_env.get("WINDIR") or r"C:\Windows"
        parts = [os.path.join(env, "Scripts"), os.path.join(sys_root, "System32"), sys_root]
        proc_env["PATH"] = os.pathsep.join(parts)
        proc_env["PYTHONUTF8"] = "1"
        proc_env["PYTHONIOENCODING"] = "utf-8"
        return proc_env
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONUTF8": "1"}


def _python(env):
    if os.name == "nt":
        return os.path.join(env, "Scripts", "python.exe")
    return os.path.join(env, "bin", "python")


def _has_requirements(req_bytes):
    return any(line.strip() and not line.strip().startswith("#") for line in req_bytes.decode("utf-8", "ignore").splitlines())


def _archive_suffix(url):
    path = urllib.parse.urlparse(url).path.lower()
    for ext in (".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tar", ".zip"):
        if path.endswith(ext):
            return ext
    return ""


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise _error("runtime.install-failed", f"could not prepare environment: {' '.join(command[:3])}",
                     result.stderr.strip()[-500:] or "check your network connection and try again")


def _error(code, message, fix):
    exc = RuntimeError(message)
    exc.error = {"code": code, "message": message, "fix": fix}
    return exc


def create(config, deps):
    return VenvRuntime(config["state_dir"])
