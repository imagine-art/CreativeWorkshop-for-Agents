"""store@1: content-addressed files on local disk, and the step cache.

Nothing is removed on its own. `usage` says how much is kept and `clear` removes it, by age of last
use if asked. A run holds `running()`, so that `clear` never takes files from under it.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from contextlib import contextmanager, suppress


class Store:
    def __init__(self, state_dir):
        self.objects = os.path.join(state_dir, "store", "objects")
        self.cache = os.path.join(state_dir, "store", "cache")
        self.work = os.path.join(state_dir, "work")
        self.folder = os.path.join(state_dir, "store")
        self.leases = os.path.join(self.folder, "running")
        for path in (self.objects, self.cache, self.work, self.leases):
            os.makedirs(path, exist_ok=True)

    def put(self, path, type, props=None):
        digest = _sha256(path)
        fmt = os.path.splitext(path)[1].lstrip(".").lower() or "bin"
        fmt = "jpeg" if fmt == "jpg" else fmt
        folder = os.path.join(self.objects, digest[:2])
        target = os.path.join(folder, f"{digest}.{fmt}")
        if not os.path.exists(target):
            os.makedirs(folder, exist_ok=True)
            with _staged(target) as tmp:
                shutil.copyfile(path, tmp)
        else:
            _used(target)
        return {"hash": f"sha256:{digest}", "type": type, "format": fmt, "path": target, "props": props or {}}

    def export(self, ref, dest):
        if os.path.isdir(dest):
            dest = os.path.join(dest, os.path.basename(ref["path"]))
        target_path = _resolve_output_target(dest)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        with _staged(target_path) as tmp:
            shutil.copyfile(ref["path"], tmp)
            if os.path.exists(target_path):
                try:
                    shutil.copymode(target_path, tmp)
                except OSError:
                    pass
        return dest

    def workspace(self):
        return tempfile.mkdtemp(dir=self.work)

    def cache_get(self, key):
        try:
            with open(self._cache_path(key), encoding="utf-8") as f:
                outputs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        # a cache entry is only valid while every object it points to still exists in our store
        objects = Path(self.objects).resolve()
        if not all(Path(ref["path"]).resolve().is_relative_to(objects)
                   and os.path.isfile(ref["path"]) for ref in outputs.values()):
            return None
        for path in [self._cache_path(key), *(ref["path"] for ref in outputs.values())]:
            _used(path)
        return outputs

    def cache_put(self, key, outputs):
        with _staged(self._cache_path(key)) as tmp, open(tmp, "w", encoding="utf-8") as f:
            json.dump(outputs, f)

    @contextmanager
    def running(self):
        """Mark the store as in use. The mark goes away with the process, however it ends."""
        with self._gate():                   # waits while a clear is under way
            fd, path = tempfile.mkstemp(dir=self.leases)
            lease = os.fdopen(fd, "r+b")
            _lock(lease)
        try:
            yield
        finally:
            lease.close()
            with suppress(OSError):
                os.remove(path)

    def usage(self):
        """What the store keeps: {"path", "files", "bytes"}, counting inputs, results and unfinished work."""
        sizes = [size for folder in (self.objects, self.cache, self.work) for _, size, _ in _files(folder)]
        return {"path": self.folder, "files": len(sizes), "bytes": sum(sizes)}

    def clear(self, older_than_days=None):
        """Remove kept inputs and results, all of them or those not used for some days.

        Returns {"files", "bytes"} removed. Refuses with store.busy while a run is using the store.
        """
        with self._gate():
            self._refuse_if_running()
            before = self.usage()
            cutoff = None if older_than_days is None else time.time() - older_than_days * 86400
            for path, _, modified in _files(self.objects):
                if cutoff is None or modified < cutoff:
                    _remove(path)
            for path, _, modified in _files(self.cache):      # also forget results whose files are gone
                if cutoff is None or modified < cutoff or not _complete(path):
                    _remove(path)
            for name in os.listdir(self.work):               # nothing is running: these were left behind
                path = os.path.join(self.work, name)
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    _remove(path)
            for top in (self.objects, self.cache):
                for folder, _, _ in os.walk(top, topdown=False):
                    if folder != top:
                        with suppress(OSError):               # only empty folders go
                            os.rmdir(folder)
            after = self.usage()
        return {"files": before["files"] - after["files"], "bytes": before["bytes"] - after["bytes"]}

    def _refuse_if_running(self):
        for name in os.listdir(self.leases):
            path = os.path.join(self.leases, name)
            try:
                with open(path, "r+b") as lease:
                    free = _lock(lease, wait=False)
            except FileNotFoundError:
                continue
            except OSError:
                free = False
            if not free:
                exc = RuntimeError("a run is using the stored files")
                exc.error = {"code": "store.busy", "message": str(exc), "where": "",
                             "fix": "wait for it to finish, then try again"}
                raise exc
            _remove(path)                    # left by a process that was killed

    @contextmanager
    def _gate(self):
        """Only one process at a time starts a run or clears."""
        with open(os.path.join(self.folder, "gate.lock"), "a+b") as f:
            _lock(f)
            yield                            # closing the file releases the lock

    def _cache_path(self, key):
        return os.path.join(self.cache, f"{key}.json")


def _resolve_output_target(path):
    if os.path.islink(path):
        try:
            os.stat(path)
        except FileNotFoundError:
            pass
        return os.path.realpath(path)
    return path


def _lock(f, wait=True):
    """Lock an open file until it is closed. False if someone else has it and `wait` is off."""
    if os.name != "nt":
        import fcntl
        try:
            fcntl.flock(f, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    import msvcrt
    while True:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            return True
        except OSError:              # LK_LOCK gives up after ten seconds; keep waiting
            if not wait:
                return False


def _files(top):
    """(path, size, last used) of every file under a folder, without following links."""
    for folder, _, names in os.walk(top):
        for name in names:
            path = os.path.join(folder, name)
            try:
                status = os.lstat(path)
            except OSError:
                continue
            yield path, status.st_size, status.st_mtime


def _used(path):
    with suppress(OSError):
        os.utime(path)


def _remove(path):
    with suppress(FileNotFoundError):
        os.remove(path)


def _complete(entry):
    try:
        with open(entry, encoding="utf-8") as f:
            return all(os.path.isfile(ref["path"]) for ref in json.load(f).values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


@contextmanager
def _staged(path):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path)), prefix=".cw-tmp-") as folder:
        tmp = os.path.join(folder, "data")
        yield tmp
        os.replace(tmp, path)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def create(config, deps):
    return Store(config["state_dir"])
