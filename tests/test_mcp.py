"""Tests for the MCP interface: protocol behaviour, the five tools, and a real stdio session.

    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "assembly"))
import compose as compose_mod  # noqa: E402
from compose import compose  # noqa: E402

ASSEMBLY = os.path.join(ROOT, "assembly", "mcp.yaml")
FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


def request(ident, method, params=None):
    return {"jsonrpc": "2.0", "id": ident, "method": method, **({"params": params} if params is not None else {})}


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mcp = compose(ASSEMBLY)["interface"]

    def test_argument_checker_accepts_numbers_and_rejects_booleans(self):
        mod = compose_mod._load(os.path.join(ROOT, "interfaces", "interface-mcp"),
                                {"machine": "interface-mcp", "entry": "src/machine.py"})
        schema = mod._obj({"ratio": {"type": "number", "minimum": 0, "maximum": 10}})
        mod._check({"ratio": 2.5}, schema)
        mod._check({"ratio": 2}, mod._obj({"ratio": {"type": "integer", "minimum": 0}}))
        for bad in (True, -1, 11, "2.5"):
            with self.subTest(bad=bad), self.assertRaises(mod.ToolError):
                mod._check({"ratio": bad}, schema)

    def test_registration_does_not_wait_for_the_catalog(self):
        catalog = os.path.join(ROOT, "spec", "media-types", "types.yaml")
        with mock.patch.dict(os.environ, CW_DEFER_CATALOG="1"), mock.patch("builtins.open", wraps=open) as opened:
            def reads():
                return sum(call.args[:1] == (catalog,) for call in opened.call_args_list)

            server = compose(ASSEMBLY)["interface"]
            self.assertIn("result", server.handle(request(1, "initialize")))
            self.assertEqual(len(server.handle(request(2, "tools/list"))["result"]["tools"]), 5)
            self.assertEqual(reads(), 0)
            for ident in (3, 4):
                reply = server.handle(request(ident, "tools/call", {"name": "search", "arguments": {"query": "blur"}}))
                self.assertIn("image.filter.blur", str(reply["result"]["structuredContent"]))
                self.assertEqual(reads(), 1)

    def test_handshake_negotiates_version_and_declares_tools(self):
        reply = self.mcp.handle(request(1, "initialize", {"protocolVersion": "2025-03-26"}))["result"]
        self.assertEqual(reply["protocolVersion"], "2025-03-26")
        self.assertIn("tools", reply["capabilities"])
        newer = self.mcp.handle(request(2, "initialize", {"protocolVersion": "2099-01-01"}))["result"]
        self.assertEqual(newer["protocolVersion"], "2025-06-18")

    def test_notifications_get_no_reply(self):
        self.assertIsNone(self.mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_exactly_the_five_verbs_are_tools(self):
        tools = self.mcp.handle(request(1, "tools/list"))["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["search", "describe", "plan", "run", "inspect"])
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            hints = tool["annotations"]
            for key in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
                self.assertIn(key, hints, f"{tool['name']} missing {key}")
                self.assertIsInstance(hints[key], bool, f"{tool['name']}.{key} must be bool")
        run = next(tool for tool in tools if tool["name"] == "run")
        self.assertFalse(run["annotations"]["idempotentHint"])

    def test_bad_json_and_unknown_method(self):
        self.assertEqual(self.mcp.handle_line("{nope")["error"]["code"], -32700)
        self.assertEqual(self.mcp.handle(request(3, "no/such"))["error"]["code"], -32601)
        self.assertEqual(self.mcp.handle([1, 2])["error"]["code"], -32600)

    def test_unknown_tool_is_a_protocol_error(self):
        reply = self.mcp.handle(request(4, "tools/call", {"name": "paint", "arguments": {}}))
        self.assertEqual(reply["error"]["code"], -32602)

    def test_malformed_params_do_not_stop_the_server(self):
        for params in ([1], {"name": []}, {"name": "search", "arguments": []}):
            self.assertEqual(self.mcp.handle(request(4, "tools/call", params))["error"]["code"], -32602)

    def test_workspace_setting_expands_home(self):
        deps = (self.mcp.pipeline, self.mcp.registry, self.mcp.runtime)
        server = type(self.mcp)(*deps, workspace=os.path.join("~", "project"))
        self.assertEqual(server.workspace, os.path.realpath(os.path.expanduser(os.path.join("~", "project"))))


class Tools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mcp = compose(ASSEMBLY)["interface"]
        cls.work = tempfile.mkdtemp()
        cls.mcp.workspace = os.path.realpath(cls.work)
        shutil.copy(FIXTURE, os.path.join(cls.work, "photo.png"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work)

    def call(self, name, **arguments):
        reply = self.mcp.handle(request(1, "tools/call", {"name": name, "arguments": arguments}))["result"]
        return reply["structuredContent"], reply["isError"]

    def test_describe_handles_a_required_input_without_file_extensions(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(os.path.join(folder, "test"))
            with open(os.path.join(folder, "test", "bundle.yaml"), "w", encoding="utf-8") as f:
                f.write("recipe: test.bundle\nversion: 1.0.0\n"
                        "inputs: { bundle: HostBundle, extra: HostBundle }\n"
                        "outputs: { bundle: { type: HostBundle, from: $inputs.bundle } }\n"
                        "steps:\n  scrub: { use: media.metadata.strip, in: $inputs.extra }\n")
            with open(ASSEMBLY, encoding="utf-8") as f:
                assembly = yaml.safe_load(f)
            assembly["paths"]["recipes_dir"] = folder
            fd, path = tempfile.mkstemp(suffix=".yaml")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    yaml.safe_dump(assembly, f)
                data = compose(path)["interface"].describe("test.bundle")
            finally:
                os.remove(path)
            self.assertIn("my-extra.bin", data["in_a_chain"])

    def test_inspect_tolerates_properties_without_a_kind(self):
        with tempfile.TemporaryDirectory() as folder:
            props = os.path.join(folder, "props.json")
            with open(props, "w", encoding="utf-8") as f:
                json.dump({"width": 640, "height": 480}, f)
            with mock.patch.object(self.mcp.pipeline, "run", return_value=[{"output": {"path": props}}]):
                data, error = self.call("inspect", file="photo.png")
            self.assertFalse(error)
            self.assertEqual(data["type"], "Image")
            self.assertEqual(data["properties"], {"width": 640, "height": 480})

    def test_search_by_words_and_by_type(self):
        data, error = self.call("search", query="blur")
        self.assertFalse(error)
        self.assertIn("image.filter.blur", [b["id"] for b in data["blocks"]])
        data, _ = self.call("search", out_type="Vector")
        self.assertTrue(data["blocks"])
        self.assertTrue(all(b["output"] == "Vector" for b in data["blocks"]))
        data, _ = self.call("search", query="PNG to JPG", limit=1)
        self.assertEqual([b["id"] for b in data["blocks"]], ["image.format.convert"])

    def test_search_without_arguments_shows_every_area(self):
        """Issue #944: with no arguments, search returned the first 50 ids, all 3d, animation and audio."""
        blocks = self.mcp.registry.blocks()
        expected = {}
        for block in blocks:
            area = block["id"].split(".", 1)[0]
            expected[area] = expected.get(area, 0) + 1
        for arguments in ({}, {"query": ""}):
            with self.subTest(arguments=arguments):
                reply = self.mcp.handle(request(1, "tools/call", {"name": "search", "arguments": arguments}))
                data = reply["result"]["structuredContent"]
                self.assertFalse(reply["result"]["isError"])
                self.assertEqual(data["count"], len(blocks))
                self.assertEqual(data["areas"], dict(sorted(expected.items())))
                self.assertEqual(sum(data["areas"].values()), data["count"])
                self.assertIn("image", data["areas"])
                self.assertIn("video", data["areas"])
                self.assertEqual(data["truncated"], len(blocks) > 50)
                self.assertIn("limit", data["hint"])

    def test_search_overview_keeps_the_first_page_for_existing_clients(self):
        overview, _ = self.call("search")
        page, _ = self.call("search", limit=50)
        for key in ("count", "blocks", "truncated"):
            self.assertEqual(overview[key], page[key])
        self.assertNotIn("areas", page)

    def test_search_description_says_what_no_arguments_returns(self):
        tools = self.mcp.handle(request(1, "tools/list"))["result"]["tools"]
        description = next(tool for tool in tools if tool["name"] == "search")["description"]
        self.assertNotIn("lists everything", description)
        self.assertIn("each area", description)
        # Clients that fill schema defaults must still get the overview.
        schema = next(tool for tool in tools if tool["name"] == "search")["inputSchema"]
        self.assertNotIn("default", schema["properties"]["limit"])

    def test_search_with_a_limit_or_a_filter_still_lists_blocks(self):
        data, error = self.call("search", limit=500)
        self.assertFalse(error)
        self.assertEqual(len(data["blocks"]), data["count"])
        self.assertFalse(data["truncated"])
        data, _ = self.call("search", in_type="Image")
        self.assertEqual(len(data["blocks"]), 50)
        self.assertGreater(data["count"], 50)
        self.assertTrue(data["truncated"])
        self.assertNotIn("areas", data)

    def test_search_treats_markdown_and_md_as_the_same_format(self):
        def ids(query):
            data, error = self.call("search", query=query)
            self.assertFalse(error, query)
            return [block["id"] for block in data["blocks"]]

        for query, expected in (("pdf to md", "document.extract.markdown"),
                                ("md to pdf", "document.convert.markdown-to-pdf"),
                                ("docx to md", "document.convert.markup")):
            with self.subTest(query=query):
                matches = ids(query)
                self.assertEqual(matches, ids(query.replace("md", "markdown")))
                self.assertIn(expected, matches)

    def test_search_types_ignore_case_and_reject_unknown_names(self):
        self.assertEqual(self.call("search", in_type="image", out_type="VECTOR"),
                         self.call("search", in_type="Image", out_type="Vector"))
        data, error = self.call("search", in_type="png")
        self.assertEqual((error, data["code"]), (True, "argument.invalid"))
        self.assertIn("Image", data["fix"])

    def test_describe_shows_settings_and_hides_tools_by_default(self):
        data, error = self.call("describe", block="image.filter.blur")
        self.assertFalse(error)
        self.assertIn("radius", data["settings"])
        self.assertNotIn("implemented_by", data)
        explained, _ = self.call("describe", block="image.filter.blur", explain=True)
        self.assertTrue(explained["implemented_by"])

    def test_unknown_block_teaches_the_fix(self):
        data, error = self.call("describe", block="image.filter.blurr")
        self.assertTrue(error)
        self.assertEqual(data["code"], "block.unknown")
        self.assertIn("image.filter.blur", data["fix"])

    def test_plan_executes_nothing(self):
        data, error = self.call("plan", target="image.adjust.invert", files=["photo.png"])
        self.assertFalse(error)
        self.assertEqual(data["steps"][0]["block_id"], "image.adjust.invert")
        self.assertNotIn("tool", data["steps"][0])
        explained, _ = self.call("plan", target="image.adjust.invert", files=["photo.png"], explain=True)
        self.assertTrue(explained["steps"][0]["tool"]["license"])
        self.assertFalse(os.path.exists(os.path.join(self.work, "cw-out")))

    def test_run_writes_inside_the_workspace_and_reports_steps(self):
        data, error = self.call("run", target="image.adjust.invert", files=["photo.png"])
        self.assertFalse(error, data)
        output = data["results"][0]["output"]
        self.assertTrue(os.path.isfile(output))
        self.assertTrue(os.path.normcase(output).startswith(os.path.normcase(os.path.realpath(self.work))))
        self.assertEqual(data["results"][0]["steps"][0]["block_id"], "image.adjust.invert")

    def test_svg_warnings_are_reported_on_fresh_and_cached_runs(self):
        path = os.path.join(self.work, "card.svg")
        picture = f"picture-{os.path.basename(self.work)}.png"
        with open(path, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
                    f'<image href="{picture}" width="1" height="1"/></svg>')
        args = {"target": "vector.render.raster", "files": ["card.svg"]}
        warning = f"Missing linked SVG image: {picture!r}"
        for cached in (False, True):
            data, error = self.call("run", **args)
            self.assertFalse(error, data)
            step = data["results"][0]["steps"][0]
            self.assertEqual(step["cached"], cached)
            self.assertEqual(step["warnings"], [warning])
        cli = subprocess.run([sys.executable, os.path.join(ROOT, "assembly", "compose.py"),
                              "run", args["target"], path, "-o", os.path.join(self.work, "card.png")],
                             capture_output=True, text=True, encoding="utf-8", check=True)
        self.assertIn(warning, cli.stdout)

    def test_secondary_inputs_follow_workspace_and_file_contents(self):
        layer = os.path.join(self.work, "layer.png")
        for target, setting, value in (("image.composite.overlay", "overlay_path", "layer.png"),
                                       ("image.composite.grid", "extra_images", "photo.png, layer.png")):
            args = {"target": target, "files": ["photo.png"], "settings": {setting: value}}
            shutil.copy(FIXTURE, layer)
            first, error = self.call("run", **args)
            self.assertFalse(error, first)
            self.assertEqual(first["results"][0]["steps"][0]["settings"][setting], value)
            self.assertEqual(self.call("plan", **args)[0]["will_run"], 0)
            shutil.copy(os.path.join(os.path.dirname(FIXTURE), "text-sample.png"), layer)
            planned, error = self.call("plan", **args)
            self.assertFalse(error, planned)
            second, error = self.call("run", **args)
            self.assertFalse(error, second)
            self.assertEqual(planned["will_run"] + second["steps_cached"], 1)
            with open(first["results"][0]["output"], "rb") as a, open(second["results"][0]["output"], "rb") as b:
                self.assertNotEqual(a.read(), b.read())
            os.remove(layer)
            self.assertEqual(self.call("plan", **args)[0]["code"], "input.not-found")

    def test_extra_files_may_have_commas_in_their_names(self):
        os.makedirs(os.path.join(self.work, "Rome, Italy"))
        for name in ("a, b.png", "Rome, Italy/c.png", "d.png"):
            shutil.copy(FIXTURE, os.path.join(self.work, name))
        args = {"target": "image.composite.grid", "files": ["photo.png"], "output_dir": "commas"}
        data, error = self.call("run", **args, settings={"extra_images": "a, b.png, Rome, Italy/c.png,d.png,"})
        self.assertFalse(error, data)
        data, error = self.call("run", **args, settings={"extra_images": "gone.png, d.png"})
        self.assertEqual(data["code"], "input.not-found")
        self.assertTrue(data["message"].endswith("gone.png"), data["message"])
        data, error = self.call("run", **args, settings={"extra_images": "d.png, Rome, Italy/gone.png"})
        self.assertTrue(data["message"].endswith("gone.png") and "Rome, Italy" in data["message"], data["message"])
        data, error = self.call("run", **args, settings={"extra_images": "gone.png, lost.png"})
        self.assertTrue(data["message"].endswith("gone.png"), data["message"])
        shutil.copy(FIXTURE, os.path.join(self.work, "a.png"))      # "a, b.png" is still read as one name
        shutil.copy(FIXTURE, os.path.join(self.work, "d.png, e.png"))
        data, error = self.call("run", **args, settings={"extra_images": "d.png, e.png, a, b.png"})
        self.assertFalse(error, data)

    def test_raw_photos_need_development_before_main_or_extra_image_inputs(self):
        raw = "camera.DNG"
        shutil.copy(os.path.join(ROOT, "conformance", "fixtures", "raw", "landscape.dng"), os.path.join(self.work, raw))
        for method in ("plan", "run"):
            with self.subTest(method=method):
                for target, files, settings in (
                    ("image.composite.grid", [raw], {}),
                    ("image.composite.grid", ["photo.png"], {"extra_images": f"photo.png, {raw}"}),
                    ("image.composite.blend", ["photo.png"], {"top_path": raw}),
                    ("image.composite.overlay", ["photo.png"], {"overlay_path": raw}),
                    ("image.composite.mask", ["photo.png"], {"mask_path": raw}),
                    ("image.analyze.compare", ["photo.png"], {"reference": raw}),
                ):
                    data, error = self.call(method, target=target, files=files, settings=settings)
                    self.assertTrue(error)
                    self.assertEqual(data["code"], "wire.type-mismatch")
                    self.assertIn("image.format.develop-raw", data["fix"])

    def test_blank_extra_file_entries_do_not_select_a_file_starting_with_a_comma(self):
        shutil.copy(os.path.join(os.path.dirname(FIXTURE), "text-sample.png"), os.path.join(self.work, ",photo.png"))
        args = {"target": "image.composite.grid", "files": ["photo.png"], "output_dir": "empty-slots"}
        original, error = self.call("run", **args, settings={"extra_images": "photo.png,photo.png"})
        self.assertFalse(error, original)
        repeated, error = self.call("run", **args, settings={"extra_images": "photo.png,,photo.png"})
        self.assertFalse(error, repeated)
        with open(original["results"][0]["output"], "rb") as a, open(repeated["results"][0]["output"], "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_missing_extra_file_in_a_folder_with_a_dot_and_a_comma(self):
        os.mkdir(os.path.join(self.work, "Smith.Ltd, Jones, Inc"))
        name = os.path.join("Smith.Ltd, Jones, Inc", "gone.png")
        data, error = self.call("plan", target="image.composite.grid", files=["photo.png"],
                                settings={"extra_images": f"photo.png, {name}, photo.png"})
        self.assertTrue(error)
        self.assertEqual(data["code"], "input.not-found")
        self.assertTrue(data["message"].endswith(name), data["message"])

    def test_a_recipe_with_several_outputs_returns_them_all(self):
        with open(os.path.join(self.work, "two.yaml"), "w", encoding="utf-8") as f:
            f.write("recipe: image.t.two\ninputs: { photo: Image }\noutputs:\n"
                    "  dark: { type: Image, from: $dark }\n  facts: { type: Data, from: $facts }\nsteps:\n"
                    "  dark: { use: image.adjust.invert, in: $inputs.photo }\n"
                    "  facts: { use: image.analyze.properties, in: $dark }\n")
        data, error = self.call("run", target="two.yaml", files=["photo.png"], output_dir="two")
        self.assertFalse(error, data)
        made = data["results"][0]["outputs"]
        self.assertEqual(list(made), ["dark", "facts"])
        self.assertTrue(all(os.path.isfile(m["output"]) for m in made.values()))
        self.assertIn("width", made["facts"]["data"])

    def test_run_accepts_a_pipeline_result_without_warnings(self):
        source = os.path.join(self.work, "photo.png")
        ref = {"path": source, "format": "png"}
        result = {"input": source, "output": ref, "outputs": {"image": ref}, "steps": []}
        with mock.patch.object(self.mcp.pipeline, "run", return_value=[result]):
            data, error = self.call("run", target="image.adjust.invert", files=["photo.png"], output_dir="legacy")
        self.assertFalse(error, data)
        self.assertNotIn("warnings", data["results"][0])
        self.assertTrue(os.path.isfile(data["results"][0]["output"]))

    def test_run_reports_pictures_that_stay_links(self):
        for name, body in (("card.svg", '<image href="gone.png"/><image href="photo.png"/>'), ("plain.svg", "")):
            with open(os.path.join(self.work, name), "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>')

        def execute(step, inputs):
            return {"outputs": {step["out_port"]: inputs[step["in_port"]]}, "cached": True, "seconds": 0, "provider": "x", "upstream_version": "1"}

        with mock.patch.object(self.mcp.pipeline.executor, "execute", side_effect=execute):
            data, error = self.call("run", target="vector.svg.normalize", files=["card.svg", "plain.svg"])
        self.assertFalse(error, data)
        self.assertEqual(data["results"][0]["warnings"], ["The picture gone.png was not put into the SVG: there is no such file."])
        self.assertNotIn("warnings", data["results"][1])

    def test_run_a_recipe_file(self):
        recipe = os.path.join(ROOT, "recipes", "image", "social", "retro-avatar.yaml")
        data, error = self.call("run", target=recipe, files=["photo.png"], output_dir="avatars")
        self.assertFalse(error, data)
        self.assertGreater(len(data["results"][0]["steps"]), 1)

    def test_same_named_inputs_do_not_overwrite_each_other(self):
        os.makedirs(os.path.join(self.work, "other"), exist_ok=True)
        shutil.copy(FIXTURE, os.path.join(self.work, "other", "photo.png"))
        data, error = self.call("run", target="image.adjust.grayscale", files=["photo.png", "other/photo.png"])
        self.assertFalse(error, data)
        self.assertEqual(len({r["output"] for r in data["results"]}), 2)

    def test_output_cannot_escape_the_workspace(self):
        data, error = self.call("run", target="image.adjust.invert", files=["photo.png"], output_dir="../elsewhere")
        self.assertTrue(error)
        self.assertEqual(data["code"], "output.outside-workspace")
        data, error = self.call("run", target="image.adjust.invert", files=["photo.png"], output_dir="photo.png")
        self.assertEqual((error, data["code"]), (True, "output.write-failed"))

    def test_run_preserves_existing_files(self):
        dest = os.path.join(self.work, "photo.invert.png")
        with open(dest, "wb") as f:
            f.write(b"original")
        data, error = self.call("run", target="image.adjust.invert", files=["photo.png"], output_dir=".")
        self.assertFalse(error, data)
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), b"original")
        self.assertTrue(os.path.isfile(data["results"][0]["output"]))

    def test_pipeline_errors_pass_through_as_error_1(self):
        data, error = self.call("run", target="image.filter.blur", files=["photo.png"], settings={"radius": 9999})
        self.assertTrue(error)
        self.assertEqual(data["code"], "setting.invalid")
        self.assertTrue(data["fix"])

    def test_plan_does_not_echo_passwords(self):
        with open(os.path.join(self.work, "private.pdf"), "wb") as f:
            f.write(b"%PDF")
        data, error = self.call("plan", target="document.pdf.decrypt", files=["private.pdf"],
                                settings={"password": "test-passphrase"})
        self.assertFalse(error, data)
        self.assertNotIn("test-passphrase", json.dumps(data))
        data, error = self.call("plan", target="document.pdf.decrypt", files=["private.pdf"],
                                settings={"password": 984067})
        self.assertTrue(error)
        self.assertNotIn("984067", json.dumps(data))

    def test_missing_file_and_bad_arguments(self):
        data, error = self.call("plan", target="image.adjust.invert", files=["nope.png"])
        self.assertEqual((error, data["code"]), (True, "input.not-found"))
        data, error = self.call("plan", target="image.adjust.invert")
        self.assertEqual((error, data["code"]), (True, "argument.missing"))
        data, error = self.call("plan", target="image.adjust.invert", files="photo.png")
        self.assertEqual((error, data["code"]), (True, "argument.invalid"))
        data, error = self.call("search", colour="red")
        self.assertEqual((error, data["code"]), (True, "argument.unknown"))

    def test_inspect_reads_properties(self):
        data, error = self.call("inspect", file="photo.png")
        self.assertFalse(error, data)
        self.assertEqual(data["type"], "Image")
        self.assertTrue(data["properties"])

    def test_inspect_audio_video_and_pdf(self):
        for folder, name, kind, expected in (
            ("audio", "tone.wav", "Audio", {"sample_rate": 16000, "duration_sec": 2.0}),
            ("video", "clip.mp4", "Video", {"width": 160, "height": 120}),
            ("document", "sample.pdf", "Document", {"pages": 2}),
        ):
            with self.subTest(name=name):
                shutil.copy(os.path.join(ROOT, "conformance", "fixtures", folder, name), self.work)
                data, error = self.call("inspect", file=name)
                self.assertFalse(error, data)
                self.assertEqual(data["type"], kind)
                self.assertNotIn("tags", data["properties"])
                for key, value in expected.items():
                    self.assertEqual(data["properties"][key], value)

    def test_inspect_still_reports_unsupported_files(self):
        path = os.path.join(ROOT, "conformance", "fixtures", "text", "sample.txt")
        data, error = self.call("inspect", file=path)
        self.assertEqual((error, data["code"]), (True, "inspect.unsupported"))


class OutputFinalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = compose_mod._load(os.path.join(ROOT, "interfaces", "interface-mcp"),
                                       {"machine": "interface-mcp", "entry": "src/machine.py"})

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = self.temp.name
        self.source = os.path.join(self.work, "photo.png")
        with open(self.source, "wb") as f:
            f.write(b"source")

    def file(self, name, body):
        path = os.path.join(self.work, name)
        with open(path, "wb") as f:
            f.write(body)
        return path

    def server(self, outputs):
        result = {"input": self.source, "output": next(iter(outputs.values())), "outputs": outputs, "steps": []}

        class Pipeline:
            def run(self, *_args, **_kwargs):
                return [result]

        return self.module.MCP(Pipeline(), None, None, workspace=self.work)

    def call(self, server, output_dir="cw-out"):
        args = {"target": "test.block", "files": ["photo.png"], "output_dir": output_dir}
        return server._call({"name": "run", "arguments": args})

    def test_malformed_inline_json_does_not_publish_an_output(self):
        source = self.file("broken.json", b"{broken")
        out_dir = os.path.join(self.work, "cw-out")
        os.mkdir(out_dir)
        existing = self.file("cw-out/photo.block.json", b"existing")
        ref = {"path": source, "format": "json"}
        response = self.call(self.server({"data": ref}))
        self.assertTrue(response["isError"])
        self.assertEqual(response["structuredContent"]["code"], "internal")
        self.assertEqual(os.listdir(out_dir), ["photo.block.json"])
        with open(existing, "rb") as f:
            self.assertEqual(f.read(), b"existing")
        with open(source, "rb") as f:
            self.assertEqual(f.read(), b"{broken")

    def test_later_export_failure_removes_only_this_calls_outputs(self):
        first = self.file("first.png", b"first")
        missing = os.path.join(self.work, "missing.png")
        out_dir = os.path.join(self.work, "cw-out")
        os.mkdir(out_dir)
        existing = self.file("cw-out/photo.first.png", b"existing")
        numbered = self.file("cw-out/photo.first.2.png", b"numbered")
        unrelated = self.file("cw-out/keep.txt", b"keep")
        outputs = {"first": {"path": first, "format": "png"},
                   "second": {"path": missing, "format": "png"}}
        response = self.call(self.server(outputs))
        self.assertTrue(response["isError"])
        self.assertEqual(response["structuredContent"]["code"], "output.write-failed")
        self.assertIn("missing.png", response["structuredContent"]["message"])
        self.assertEqual(response["structuredContent"]["fix"], "choose a writable directory inside the workspace")
        self.assertEqual(sorted(os.listdir(out_dir)), ["keep.txt", "photo.first.2.png", "photo.first.png"])
        for path, body in ((first, b"first"), (existing, b"existing"), (numbered, b"numbered"),
                           (unrelated, b"keep"), (self.source, b"source")):
            with open(path, "rb") as f:
                self.assertEqual(f.read(), body)

    def test_context_entry_failure_cleans_exclusively_created_output(self):
        source = self.file("image.png", b"image")
        real_open = open
        created = []

        class FailOnEnter:
            def __init__(self, handle):
                self.handle = handle

            def fileno(self):
                return self.handle.fileno()

            def close(self):
                self.handle.close()

            def __enter__(self):
                raise OSError("entry failed")

            def __exit__(self, *_args):
                self.handle.close()

        def open_file(path, mode="r", *args, **kwargs):
            handle = real_open(path, mode, *args, **kwargs)
            if mode == "xb":
                created.append(handle)
                return FailOnEnter(handle)
            return handle

        with mock.patch("builtins.open", side_effect=open_file):
            response = self.call(self.server({"image": {"path": source, "format": "png"}}))
        self.assertEqual(response["structuredContent"]["code"], "output.write-failed")
        self.assertIn("entry failed", response["structuredContent"]["message"])
        self.assertEqual(os.listdir(os.path.join(self.work, "cw-out")), [])
        self.assertTrue(all(handle.closed for handle in created))
        with open(source, "rb") as f:
            self.assertEqual(f.read(), b"image")

    def test_valid_mixed_outputs_keep_order_content_and_inline_json(self):
        facts = self.file("facts.json", b'{"count": 2}')
        image = self.file("image.png", b"image")
        outputs = {"facts": {"path": facts, "format": "json"},
                   "image": {"path": image, "format": "png"}}
        response = self.call(self.server(outputs), output_dir="exports")
        self.assertFalse(response["isError"], response)
        result = response["structuredContent"]["results"][0]
        self.assertEqual(list(result["outputs"]), ["facts", "image"])
        self.assertEqual(os.path.dirname(result["output"]), os.path.realpath(os.path.join(self.work, "exports")))
        self.assertEqual(result["data"], {"count": 2})
        self.assertEqual(result["outputs"]["facts"]["data"], {"count": 2})
        self.assertNotIn("data", result["outputs"]["image"])
        for name, body in (("facts", b'{"count": 2}'), ("image", b"image")):
            with open(result["outputs"][name]["output"], "rb") as f:
                self.assertEqual(f.read(), body)

    def test_single_output_and_json_null_keep_their_response_shape(self):
        image = self.file("image.png", b"image")
        os.mkdir(os.path.join(self.work, "cw-out"))
        existing = self.file("cw-out/photo.block.png", b"existing")
        numbered = self.file("cw-out/photo.block.2.png", b"numbered")
        response = self.call(self.server({"image": {"path": image, "format": "png"}}))
        self.assertFalse(response["isError"], response)
        result = response["structuredContent"]["results"][0]
        self.assertEqual(set(result), {"input", "output", "format", "steps"})
        self.assertNotIn("outputs", result)
        self.assertTrue(result["output"].endswith("photo.block.3.png"))
        with open(result["output"], "rb") as f:
            self.assertEqual(f.read(), b"image")
        for path, body in ((existing, b"existing"), (numbered, b"numbered")):
            with open(path, "rb") as f:
                self.assertEqual(f.read(), body)

        null = self.file("null.json", b"null")
        response = self.call(self.server({"data": {"path": null, "format": "json"}}))
        self.assertFalse(response["isError"], response)
        result = response["structuredContent"]["results"][0]
        self.assertIn("data", result)
        self.assertIsNone(result["data"])

    def test_large_json_is_exported_without_inline_parsing(self):
        source = self.file("large.json", b"{" + b" " * (self.module.MAX_INLINE_BYTES + 1))
        response = self.call(self.server({"data": {"path": source, "format": "json"}}))
        self.assertFalse(response["isError"], response)
        result = response["structuredContent"]["results"][0]
        self.assertNotIn("data", result)
        self.assertEqual(os.path.getsize(result["output"]), os.path.getsize(source))

    def test_cleanup_failure_preserves_original_error_and_reports_residue(self):
        first = self.file("first.png", b"first")
        second = self.file("second.png", b"second")
        outputs = {"first": {"path": first, "format": "png"},
                   "second": {"path": second, "format": "png"},
                   "third": {"path": os.path.join(self.work, "missing.png"), "format": "png"}}
        real_unlink = os.unlink

        def unlink(path):
            if path.endswith("photo.first.png"):
                raise PermissionError("cleanup denied")
            real_unlink(path)

        with mock.patch.object(self.module.os, "unlink", side_effect=unlink):
            response = self.call(self.server(outputs))
        error = response["structuredContent"]
        self.assertEqual(error["code"], "output.write-failed")
        self.assertIn("missing.png", error["message"])
        self.assertTrue(error["fix"].startswith("choose a writable directory inside the workspace"))
        self.assertIn("photo.first.png", error["fix"])
        self.assertEqual(os.listdir(os.path.join(self.work, "cw-out")), ["photo.first.png"])

    def test_success_result_serialization_failure_cleans_up(self):
        source = self.file("image.png", b"image")
        server = self.server({"image": {"path": source, "format": "png"}})
        real_result = self.module._tool_result
        calls = []

        def serialize(data, is_error=False):
            calls.append(is_error)
            if not is_error:
                raise RuntimeError("serialization failed")
            return real_result(data, is_error=True)

        with mock.patch.object(self.module, "_tool_result", side_effect=serialize):
            response = self.call(server)
        self.assertEqual(calls, [False, True])
        self.assertEqual(response["structuredContent"]["code"], "internal")
        self.assertFalse(os.listdir(os.path.join(self.work, "cw-out")))

    def test_a_cancel_during_the_export_removes_this_calls_outputs(self):
        image = self.file("image.png", b"image")
        existing = self.file("photo.first.png", b"existing")
        cancel = threading.Event()

        class CancelledMCP(self.module.MCP):
            def _write(self, *args, **kwargs):
                path = super()._write(*args, **kwargs)
                cancel.set()
                return path

        outputs = {"first": {"path": image, "format": "png"}, "second": {"path": image, "format": "png"}}
        server = CancelledMCP(self.server(outputs).pipeline, None, None, workspace=self.work)
        run = {"name": "run", "arguments": {"target": "test.block", "files": ["photo.png"], "output_dir": "."}}
        self.assertIsNone(server.handle(request(1, "tools/call", run), cancel))
        self.assertEqual(sorted(os.listdir(self.work)), ["image.png", "photo.first.png", "photo.png"])
        with open(existing, "rb") as f:
            self.assertEqual(f.read(), b"existing")

    def test_cleanup_does_not_remove_a_file_replaced_after_creation(self):
        image = self.file("image.png", b"image")
        replacement = self.file("replacement.png", b"replacement")
        outputs = {"first": {"path": image, "format": "png"},
                   "second": {"path": os.path.join(self.work, "missing.png"), "format": "png"}}
        original = self.server(outputs)

        class ReplacedMCP(self.module.MCP):
            def _write(self, ref, source, target, out_dir, *args, **kwargs):
                path = super()._write(ref, source, target, out_dir, *args, **kwargs)
                if target == "first":
                    os.replace(replacement, path)
                return path

        server = ReplacedMCP(original.pipeline, None, None, workspace=self.work)
        response = self.call(server)
        self.assertEqual(response["structuredContent"]["code"], "output.write-failed")
        path = os.path.join(self.work, "cw-out", "photo.first.png")
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"replacement")
        self.assertIn(repr(os.path.realpath(path)), response["structuredContent"]["fix"])

    def test_concurrent_successful_exports_get_distinct_names(self):
        image = self.file("image.png", b"image")
        ref = {"path": image, "format": "png"}
        server = self.server({"image": ref})
        out_dir = os.path.join(self.work, "cw-out")
        barrier = threading.Barrier(2)

        def export():
            barrier.wait(timeout=5)
            return server._write(ref, self.source, "test.block", out_dir, [])

        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = [future.result() for future in [pool.submit(export) for _ in range(2)]]
        self.assertEqual({os.path.basename(path) for path in paths}, {"photo.block.png", "photo.block.2.png"})
        for path in paths:
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"image")

    def test_concurrent_exports_keep_the_successful_invocations_files(self):
        image = self.file("image.png", b"image")
        os.mkdir(os.path.join(self.work, "cw-out"))
        existing = self.file("cw-out/photo.first.png", b"existing")
        barrier = threading.Barrier(2)
        module = self.module

        class SynchronizedMCP(module.MCP):
            def _write(self, ref, source, target, out_dir, *args, **kwargs):
                path = super()._write(ref, source, target, out_dir, *args, **kwargs)
                if target == "first":
                    barrier.wait(timeout=5)
                return path

        good = {"first": {"path": image, "format": "png"},
                "second": {"path": image, "format": "png"}}
        bad = {"first": {"path": image, "format": "png"},
               "second": {"path": os.path.join(self.work, "missing.png"), "format": "png"}}
        servers = [self.server(outputs) for outputs in (good, bad)]
        servers = [SynchronizedMCP(s.pipeline, None, None, workspace=self.work) for s in servers]
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = [future.result() for future in [pool.submit(self.call, s) for s in servers]]
        self.assertFalse(a["isError"], a)
        self.assertEqual(b["structuredContent"]["code"], "output.write-failed")
        made = a["structuredContent"]["results"][0]["outputs"]
        output = made["first"]["output"]
        with open(output, "rb") as f:
            self.assertEqual(f.read(), b"image")
        with open(made["second"]["output"], "rb") as f:
            self.assertEqual(f.read(), b"image")
        with open(existing, "rb") as f:
            self.assertEqual(f.read(), b"existing")
        self.assertEqual(sorted(os.listdir(os.path.join(self.work, "cw-out"))),
                         sorted(["photo.first.png", *(os.path.basename(ref["output"]) for ref in made.values())]))


# A tool that starts a program of its own. Both write to `beats` for as long as they run.
TOOL = """
import json, os, shutil, subprocess, sys, time
BEAT = "import sys, time\\nwhile True:\\n    open(sys.argv[1], 'a').write('.')\\n    time.sleep(0.05)"
for line in sys.stdin:
    request = json.loads(line)
    if NAME == "busy":
        subprocess.Popen([sys.executable, "-c", BEAT, os.path.join(WORK, "beats")])
        time.sleep(60)
    made = os.path.join(request["params"]["output_dir"], "made.png")
    shutil.copy(request["params"]["inputs"]["image"]["path"], made)
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {"outputs": {"image": {"path": made}}}}), flush=True)
"""
BUSY, QUICK = "image.filter.blur", "image.adjust.invert"


class Cancel(unittest.TestCase):
    """A client cancels a run, or gives up on it, while the server stays connected."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = os.path.realpath(folder.name)
        shutil.copy(FIXTURE, os.path.join(self.work, "photo.png"))
        for name, utility in (("busy", BUSY), ("quick", QUICK)):
            tool = os.path.join(self.work, "providers", name)
            os.makedirs(tool)
            with open(os.path.join(tool, "adapter.py"), "w", encoding="utf-8") as f:
                f.write(f"WORK, NAME = {self.work!r}, {name!r}\n{TOOL}")
            with open(os.path.join(tool, "machine.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump({"machine": name, "kind": "provider", "implements": "provider-protocol@1",
                                "version": "1.0.0", "upstream": {"version": "1"}, "entry": "adapter.py",
                                "bindings": [f"{utility}@1"], "runtime": {"type": "venv", "python": "3.12"}}, f)
        with open(ASSEMBLY, encoding="utf-8") as f:
            assembly = yaml.safe_load(f)
        assembly["paths"] = {"spec_dir": os.path.join(ROOT, "spec"), "recipes_dir": os.path.join(self.work, "recipes"),
                             "providers_dir": os.path.join(self.work, "providers"),
                             "state_dir": os.path.join(self.work, "state")}
        path = os.path.join(self.work, "assembly.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(assembly, f)
        self.server = subprocess.Popen([sys.executable, os.path.join(ROOT, "assembly", "compose.py")],
                                       env={**os.environ, "CW_ASSEMBLY": path, "CW_WORKSPACE": self.work},
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, encoding="utf-8")
        self.addCleanup(self.stop_server)
        self.replies = queue.Queue()
        self.reader = threading.Thread(target=lambda: [self.replies.put(json.loads(line)) for line in self.server.stdout])
        self.reader.start()

    def stop_server(self):
        self.server.kill()
        self.server.wait()
        self.reader.join()
        for stream in (self.server.stdin, self.server.stdout, self.server.stderr):
            stream.close()

    def send(self, *messages):
        self.server.stdin.write("".join(json.dumps(message) + "\n" for message in messages))
        self.server.stdin.flush()

    def start(self, ident, target):
        self.send(request(ident, "tools/call", {"name": "run", "arguments": {"target": target, "files": ["photo.png"]}}))

    def cancel(self, ident):
        self.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": ident}})

    def reply(self):
        return self.replies.get(timeout=30)

    def read(self, name):
        path = os.path.join(self.work, name)
        if not os.path.exists(path):
            return ""
        with open(path, encoding="utf-8") as f:
            return f.read()

    def installed(self):
        envs = os.path.join(self.work, "state", "envs")
        return sorted(name for name in os.listdir(envs) if os.path.isdir(os.path.join(envs, name)))

    def wait_until_busy(self):
        end = time.monotonic() + 60
        while not self.read("beats"):
            self.assertLess(time.monotonic(), end, "the tool did not start")
            time.sleep(0.05)

    def finish(self):
        """Close the connection and return what was still sent."""
        self.server.stdin.close()
        self.assertEqual(self.server.wait(30), 0)
        self.reader.join()
        return [self.replies.get() for _ in range(self.replies.qsize())]

    def test_a_cancelled_run_stops_the_tool_and_the_next_run_works(self):
        self.start(1, BUSY)
        self.wait_until_busy()
        self.cancel(1)
        self.start("two", QUICK)
        done = self.reply()
        self.assertEqual(done["id"], "two")             # a cancelled request gets no reply
        self.assertFalse(done["result"]["isError"], done)
        beats = self.read("beats")
        time.sleep(0.5)
        self.assertEqual(self.read("beats"), beats, "the program that the tool started still runs")
        self.assertEqual(os.listdir(os.path.join(self.work, "cw-out")), ["photo.invert.png"])
        self.assertEqual(self.finish(), [])

    def test_other_requests_are_answered_while_a_tool_works(self):
        self.start(1, BUSY)
        self.wait_until_busy()
        self.send(request(2, "ping"), request(3, "tools/list"),
                  request(4, "tools/call", {"name": "search", "arguments": {"query": "blur"}}),
                  request(5, "tools/call", {"name": "describe", "arguments": {"block": BUSY}}))
        self.assertEqual([self.reply()["id"] for _ in range(4)], [2, 3, 4, 5])
        self.cancel(1)
        self.assertEqual(self.finish(), [])

    def test_a_waiting_run_can_be_cancelled(self):
        self.start(1, BUSY)
        self.wait_until_busy()
        self.start(2, QUICK)
        self.cancel(2)
        self.cancel(1)
        self.assertEqual(self.finish(), [])
        self.assertEqual(self.installed(), ["busy"])
        self.assertFalse(os.path.exists(os.path.join(self.work, "cw-out")))

    def test_a_cancel_that_fits_no_running_request_changes_nothing(self):
        self.start(1, QUICK)
        self.assertEqual(self.reply()["id"], 1)
        for ident in (1, "1", 99, None, [1], {}):       # already answered, never sent, not an id
            self.cancel(ident)
        self.send({"jsonrpc": "2.0", "method": "notifications/cancelled"})
        self.start(1, QUICK)                            # the old cancel must not hit a new request with the same id
        self.send(request(2, "ping"))
        replies = {reply["id"]: reply for reply in self.finish()}
        self.assertEqual(sorted(replies), [1, 2])
        self.assertFalse(replies[1]["result"]["isError"], replies[1])


class RealStdio(unittest.TestCase):
    """A scripted client talks to the server the way Claude Desktop or Cursor would."""

    def test_session_over_stdio_keeps_stdout_clean(self):
        work = tempfile.mkdtemp()
        try:
            shutil.copy(FIXTURE, os.path.join(work, "photo.png"))
            script = [
                request(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "test", "version": "0"}}),
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                request(2, "tools/list"),
                request(3, "tools/call", {"name": "run", "arguments": {"target": "image.adjust.invert", "files": ["photo.png"]}}),
            ]
            env = {**os.environ, "CW_ASSEMBLY": ASSEMBLY, "CW_WORKSPACE": work, "PYTHONUTF8": "1"}
            done = subprocess.run([sys.executable, os.path.join(ROOT, "assembly", "compose.py")], env=env, cwd=work,
                                  input="\n".join(json.dumps(m) for m in script) + "\n",
                                  capture_output=True, text=True, encoding="utf-8", timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            replies = [json.loads(line) for line in done.stdout.splitlines()]      # every line must be valid JSON
            self.assertEqual([r["id"] for r in replies], [1, 2, 3])
            self.assertFalse(replies[2]["result"]["isError"], replies[2])
            self.assertTrue(os.path.isfile(replies[2]["result"]["structuredContent"]["results"][0]["output"]))
        finally:
            shutil.rmtree(work)

    def test_lone_surrogate_does_not_stop_the_server(self):
        script = [request(1, "tools/call", {"name": "describe", "arguments": {"block": "\ud800"}}), request(2, "ping")]
        done = subprocess.run([sys.executable, os.path.join(ROOT, "assembly", "compose.py")],
                              env={**os.environ, "CW_ASSEMBLY": ASSEMBLY}, capture_output=True, text=True,
                              input="\n".join(json.dumps(m) for m in script) + "\n", encoding="utf-8", timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2])


if __name__ == "__main__":
    unittest.main()
