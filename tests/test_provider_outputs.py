"""Provider responses must supply every output promised by a capability."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from tests.test_architecture import FIXTURE, ROOT, error_code, system_with


VIDEO = os.path.join(ROOT, "conformance", "fixtures", "video", "clip.mp4")
AUDIO = os.path.join(ROOT, "conformance", "fixtures", "audio", "speech.flac")


class ProviderOutputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.system = system_with(state_dir=folder.name)

    def session(self, ports, source=VIDEO):
        class Session:
            def call(self, method, params):
                outputs = {}
                for port in ports:
                    suffix = ".json" if port == "report" else os.path.splitext(source)[1]
                    path = os.path.join(params["output_dir"], port + suffix)
                    if port == "report":
                        with open(path, "w", encoding="utf-8") as stream:
                            json.dump({"matched": True}, stream)
                    else:
                        shutil.copyfile(source, path)
                    outputs[port] = {"path": path, "format": suffix[1:]}
                return {"outputs": outputs}

            def close(self):
                pass

        return Session()

    def run_sync(self):
        return self.system["pipeline"].run("video.audio.sync", [VIDEO], {"audio": AUDIO})[0]

    def test_valid_single_output_is_cached(self):
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("image",), FIXTURE)):
            first = self.system["pipeline"].run("image.adjust.invert", [FIXTURE])[0]
            second = self.system["pipeline"].run("image.adjust.invert", [FIXTURE])[0]
        self.assertFalse(first["steps"][0]["cached"])
        self.assertTrue(second["steps"][0]["cached"])

    def test_valid_multi_output_is_cached(self):
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video", "report"))):
            first, second = self.run_sync(), self.run_sync()
        self.assertEqual(list(first["outputs"]), ["video", "report"])
        self.assertTrue(second["steps"][0]["cached"])

    def test_missing_primary_output_fails(self):
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("report",))):
            with self.assertRaisesRegex(RuntimeError, "provider omitted output 'video'"):
                self.run_sync()

    def test_missing_secondary_output_fails_before_it_is_cached(self):
        store = self.system["store"]
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video",))), \
                mock.patch.object(store, "put", wraps=store.put) as put:
            self.assertEqual(error_code(self.run_sync), "step.failed")
        self.assertEqual(put.call_count, 2)  # the two input files only
        self.assertFalse(self.system["pipeline"].plan("video.audio.sync", [VIDEO], {"audio": AUDIO})
                         ["steps"][0]["cached"])
        self.assertEqual(os.listdir(store.work), [])

    def test_multiple_missing_outputs_are_identified(self):
        with mock.patch.object(self.system["runtime"], "session",
                               return_value=self.session(("normal",), FIXTURE)):
            with self.assertRaisesRegex(RuntimeError, "provider omitted outputs 'height', 'occlusion'"):
                self.system["pipeline"].run("material.texture.maps", [FIXTURE])

    def test_malformed_provider_responses_fail_cleanly(self):
        class Session:
            def close(self):
                pass

        for response in (None, [], {}, {"outputs": None}, {"outputs": []},
                         {"outputs": {"video": None, "report": None}},
                         {"outputs": {"video": {}, "report": {}}},
                         {"outputs": {"video": [], "report": []}},
                         {"outputs": {"video": {"path": None}, "report": {"path": None}}},
                         {"outputs": {"video": {"path": 3}, "report": {"path": 3}}},
                         {"outputs": {"video": {"path": ""}, "report": {"path": ""}}}):
            with self.subTest(response=response):
                session = Session()
                session.call = lambda method, params: response
                with mock.patch.object(self.system["runtime"], "session", return_value=session):
                    self.assertEqual(error_code(self.run_sync), "step.failed")

    def test_invalid_secondary_path_does_not_store_primary_output(self):
        class Session:
            def call(self, method, params):
                primary = os.path.join(params["output_dir"], "video.mp4")
                with open(primary, "wb") as stream:
                    stream.write(b"new primary output")
                return {"outputs": {"video": {"path": primary}, "report": {"path": VIDEO}}}

            def close(self):
                pass

        store = self.system["store"]
        with mock.patch.object(self.system["runtime"], "session", return_value=Session()), \
                mock.patch.object(store, "put", wraps=store.put) as put:
            self.assertEqual(error_code(self.run_sync), "step.failed")
        self.assertEqual(put.call_count, 2)  # the two input files only
        self.assertEqual(os.listdir(store.cache), [])

    def test_directory_and_symlink_outside_workspace_are_rejected(self):
        class Session:
            def __init__(self, report_path):
                self.report_path = report_path

            def call(self, method, params):
                primary = os.path.join(params["output_dir"], "video.mp4")
                shutil.copyfile(VIDEO, primary)
                report = self.report_path(params["output_dir"])
                return {"outputs": {"video": {"path": primary}, "report": {"path": report}}}

            def close(self):
                pass

        def outside_link(workspace):
            link = os.path.join(workspace, "report.json")
            os.symlink(VIDEO, link)
            return link

        def broken_link(workspace):
            link = os.path.join(workspace, "report.json")
            os.symlink(os.path.join(workspace, "missing.json"), link)
            return link

        cases = [lambda workspace: workspace]
        try:
            with tempfile.TemporaryDirectory() as folder:
                os.symlink(VIDEO, os.path.join(folder, "link"))
        except (NotImplementedError, OSError):
            pass  # creating symlinks can require extra permissions on Windows
        else:
            cases.extend((outside_link, broken_link))
        for report_path in cases:
            with self.subTest(path=report_path):
                with mock.patch.object(self.system["runtime"], "session", return_value=Session(report_path)):
                    self.assertEqual(error_code(self.run_sync), "step.failed")

    def test_duplicate_output_paths_remain_accepted(self):
        class Session:
            def call(self, method, params):
                path = os.path.join(params["output_dir"], "both.flac")
                shutil.copyfile(AUDIO, path)
                return {"outputs": {port: {"path": path, "format": "flac"}
                                    for port in ("melody", "drums")}}

            def close(self):
                pass

        with mock.patch.object(self.system["runtime"], "session", return_value=Session()):
            first = self.system["pipeline"].run("audio.separate.melody-drums", [AUDIO])[0]
            second = self.system["pipeline"].run("audio.separate.melody-drums", [AUDIO])[0]
        self.assertEqual(first["outputs"]["melody"]["path"], first["outputs"]["drums"]["path"])
        self.assertTrue(second["steps"][0]["cached"])

    def test_normalized_path_inside_workspace_is_accepted(self):
        class Session:
            def call(self, method, params):
                workspace = params["output_dir"]
                os.mkdir(os.path.join(workspace, "nested"))
                video = os.path.join(workspace, "video.mp4")
                report = os.path.join(workspace, "report.json")
                shutil.copyfile(VIDEO, video)
                with open(report, "w", encoding="utf-8") as stream:
                    json.dump({"matched": True}, stream)
                return {"outputs": {"video": {"path": video},
                                    "report": {"path": os.path.join(workspace, "nested", "..", "report.json")}}}

            def close(self):
                pass

        with mock.patch.object(self.system["runtime"], "session", return_value=Session()):
            result = self.run_sync()
        self.assertEqual(list(result["outputs"]), ["video", "report"])

    def test_graph_cannot_consume_missing_secondary_output(self):
        recipe = os.path.join(self.folder, "report-recipe.yaml")
        with open(recipe, "w", encoding="utf-8") as stream:
            stream.write("recipe: test.sync-report\ninputs: { clip: Video }\n"
                         "outputs: { report: { type: Data, from: $sync.report } }\n"
                         "steps:\n  sync: { use: video.audio.sync, in: $inputs.clip, with: { audio: "
                         + json.dumps(AUDIO) + " } }\n")
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video",))):
            self.assertEqual(error_code(lambda: self.system["pipeline"].run(recipe, [VIDEO])), "step.failed")

    def test_incomplete_old_cache_entry_is_ignored_and_replaced(self):
        pipeline, executor, store = (self.system[name] for name in ("pipeline", "executor", "store"))
        _, steps, _, refs, _ = pipeline._prepare("video.audio.sync", [VIDEO], {"audio": AUDIO}, None)
        inputs = {"video": refs[0], "audio": steps[0]["wires"]["audio"][1]}
        store.cache_put(executor.cache_key(steps[0], inputs), {"video": store.put(VIDEO, "Video")})
        self.assertFalse(pipeline.plan("video.audio.sync", [VIDEO], {"audio": AUDIO})["steps"][0]["cached"])
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video", "report"))):
            first, second = self.run_sync(), self.run_sync()
        self.assertFalse(first["steps"][0]["cached"])
        self.assertTrue(second["steps"][0]["cached"])
        self.assertEqual(list(second["outputs"]), ["video", "report"])

    def test_malformed_old_cache_entries_are_misses(self):
        pipeline, executor, store = (self.system[name] for name in ("pipeline", "executor", "store"))
        _, steps, _, refs, _ = pipeline._prepare("video.audio.sync", [VIDEO], {"audio": AUDIO}, None)
        inputs = {"video": refs[0], "audio": steps[0]["wires"]["audio"][1]}
        key = executor.cache_key(steps[0], inputs)
        report = os.path.join(self.folder, "report.json")
        with open(report, "w", encoding="utf-8") as stream:
            json.dump({"matched": True}, stream)
        complete = {"video": store.put(VIDEO, "Video"), "report": store.put(report, "Data")}
        without_format = {**complete, "report": {k: v for k, v in complete["report"].items() if k != "format"}}
        wrong_type = {**complete, "report": {**complete["report"], "type": "Video"}}
        for entry in (None, [], {"video": None, "report": None}, without_format):
            with self.subTest(entry=entry):
                store.cache_put(key, entry)
                with self.assertRaises(RuntimeError) as ctx:
                    executor.lookup(steps[0], inputs)
                self.assertEqual(getattr(ctx.exception, "error", {}).get("code"), "store.corrupt")
        # Schema mismatches in old entries remain misses under the upstream output-validation policy.
        store.cache_put(key, wrong_type)
        self.assertIsNone(executor.lookup(steps[0], inputs))
        store.cache_put(key, complete)
        self.assertEqual(executor.lookup(steps[0], inputs), complete)
        store.cache_put(key, {**complete, "preview": complete["video"]})
        self.assertEqual(executor.lookup(steps[0], inputs), complete)

    def test_additional_port_does_not_invalidate_declared_outputs(self):
        with mock.patch.object(self.system["runtime"], "session",
                               return_value=self.session(("video", "report", "preview"))):
            result = self.run_sync()
        self.assertEqual(list(result["outputs"]), ["video", "report"])

    def test_cli_and_mcp_report_missing_output_without_export(self):
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video",))):
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = self.system["interface"].main(["run", "video.audio.sync", VIDEO, "--audio", AUDIO,
                                                       "-o", os.path.join(self.folder, "cli-out")])
            self.assertEqual(code, 1)
            self.assertIn("provider omitted output 'report'", stderr.getvalue())
            self.assertFalse(os.path.exists(os.path.join(self.folder, "cli-out")))

            from compose import _load
            mcp = _load(os.path.join(ROOT, "interfaces", "interface-mcp"),
                        {"machine": "interface-mcp", "entry": "src/machine.py"}).MCP(
                            self.system["pipeline"], self.system["registry"], self.system["runtime"],
                            workspace=self.folder)
            reply = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "run", "arguments": {"target": "video.audio.sync", "files": [VIDEO],
                                              "settings": {"audio": AUDIO}, "output_dir": "mcp-out"}}})
            self.assertTrue(reply["result"]["isError"])
            self.assertIn("provider omitted output 'report'", str(reply["result"]["structuredContent"]))
            self.assertFalse(os.path.exists(os.path.join(self.folder, "mcp-out")))

    def test_corrected_response_runs_after_missing_secondary_output(self):
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video",))):
            self.assertEqual(error_code(self.run_sync), "step.failed")
        with mock.patch.object(self.system["runtime"], "session", return_value=self.session(("video", "report"))):
            result = self.run_sync()
        self.assertEqual(list(result["outputs"]), ["video", "report"])
        self.assertTrue(all(os.path.isfile(ref["path"]) for ref in result["outputs"].values()))
