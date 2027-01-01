"""executor@1: run one step on its chosen provider; cache by content; fall back on failure."""
import hashlib
import json
import shutil
import time
from pathlib import Path


def _code_hash(folder):
    """Fingerprint of a provider's own files (manifest, adapter, templates), so an edit is never served stale."""
    if not folder:
        return None
    h = hashlib.sha256()
    root = Path(folder)
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root).as_posix()
        if f.is_file() and not rel.startswith("tests/") and "__pycache__" not in rel:
            h.update(rel.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _missing_outputs(step, outputs):
    return [port for port in step["outputs"] if port not in outputs]


def _provider_outputs(step, result, workspace):
    if not isinstance(result, dict) or not isinstance(result.get("outputs"), dict):
        raise ValueError("provider response must contain an outputs object")
    provided = result["outputs"]
    missing = _missing_outputs(step, provided)
    if missing:
        label = "outputs" if len(missing) > 1 else "output"
        raise ValueError(f"provider omitted {label} " + ", ".join(repr(port) for port in missing))
    root = Path(workspace).resolve()
    validated = {}
    for port in step["outputs"]:
        out = provided[port]
        if not isinstance(out, dict) or not isinstance(out.get("path"), str):
            raise ValueError(f"output {port!r} needs a file path inside the step workspace")
        path = Path(out["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"output {port!r} must be a file inside the step workspace")
        validated[port] = (path, out.get("props"))
    return validated


class Executor:
    def __init__(self, store, runtime):
        self.store, self.runtime = store, runtime
        self.sessions = {}

    def cache_key(self, step, inputs, impl=None):
        impl = impl or step["impl"]
        material = {
            "block": f"{step['block_id']}@{step['version']}",
            "provider": f"{impl['machine']}@{impl['version']}",
            "upstream": impl.get("upstream_version"),       # upgrading a tool never returns stale results
            "code": _code_hash(impl.get("dir")),           # nor does editing its code
            "settings": step["settings"],
            "inputs": {port: (ref["hash"], ref.get("format")) for port, ref in inputs.items()},
        }
        return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()

    def lookup(self, step, inputs):
        if not step["deterministic"]:
            return None
        try:
            cached = self.store.cache_get(self.cache_key(step, inputs))
        except (AttributeError, KeyError, TypeError, ValueError):
            return None  # malformed cache records are misses, not successful results
        if not isinstance(cached, dict) or _missing_outputs(step, cached):
            return None
        for port, spec in step["outputs"].items():
            ref = cached[port]
            expected = inputs[step["in_port"]]["type"] if spec["type"] == "Any" else spec["type"]
            if not isinstance(ref, dict) or ref.get("type") != expected or any(
                    not isinstance(ref.get(field), str) or not ref[field] for field in ("hash", "format", "path")):
                return None
        return {port: cached[port] for port in step["outputs"]}

    def execute(self, step, inputs):
        started = time.monotonic()
        cached = self.lookup(step, inputs)
        if cached is not None:
            return {"outputs": cached, "cached": True, "seconds": 0.0, "provider": step["impl"]["machine"],
                    "upstream_version": step["impl"].get("upstream_version")}
        failures = []
        for impl in [step["impl"]] + step.get("fallbacks", []):
            workspace = self.store.workspace()
            try:
                provider_inputs = {}
                for port, ref in inputs.items():
                    provider_input = {"path": ref["path"], "format": ref["format"]}
                    if step["block_id"] == "media.metadata.write-batch" and ref.get("source_path"):
                        provider_input["source_path"] = ref["source_path"]
                    provider_inputs[port] = provider_input
                result = self._session(impl).call("invoke", {
                    "capability": f"{step['block_id']}@{step['version'].split('.')[0]}",
                    "inputs": provider_inputs,
                    "settings": step["settings"],
                    "output_dir": workspace,
                })
                validated = _provider_outputs(step, result, workspace)
                outputs = {}
                for port, (path, props) in validated.items():
                    out_type = step["outputs"][port]["type"]
                    if out_type == "Any":
                        out_type = inputs[step["in_port"]]["type"]
                    outputs[port] = self.store.put(str(path), out_type, props)
                if step["deterministic"]:
                    self.store.cache_put(self.cache_key(step, inputs, impl), outputs)
                return {"outputs": outputs, "cached": False, "seconds": time.monotonic() - started,
                        "provider": impl["machine"], "upstream_version": impl.get("upstream_version"),
                        "failed_over": failures}
            except Exception as exc:  # try the next implementation
                failures.append({"provider": impl["machine"], "error": getattr(exc, "error", {"message": str(exc)})})
                if failures[-1]["error"].get("code") in ("runtime.crashed", "runtime.timeout"):
                    session = self.sessions.pop(impl["machine"], None)  # that process is gone; start a new one next time
                    if session:
                        session.close()
            finally:
                shutil.rmtree(workspace, ignore_errors=True)
        last = failures[-1]["error"]
        exc = RuntimeError(last.get("message"))
        exc.error = {"code": last.get("code", "step.failed"), "message": last.get("message"),
                     "where": step["where"], "fix": last.get("fix", "")}
        raise exc

    def close(self):
        first_error = None
        try:
            for session in list(self.sessions.values()):
                try:
                    session.close()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        finally:
            self.sessions.clear()
        if first_error is not None:
            raise first_error

    def _session(self, impl):
        if impl["machine"] not in self.sessions:
            self.sessions[impl["machine"]] = self.runtime.session(impl)
        return self.sessions[impl["machine"]]


def create(config, deps):
    return Executor(deps["store"], deps["runtime"])
