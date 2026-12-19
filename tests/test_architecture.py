"""Tests for the architecture's promises, not just the features.

    .venv/bin/python -m unittest discover -s tests -v
"""
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "assembly"))
from compose import compose  # noqa: E402

FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


def system_with(providers_dir=None, recipes_dir=None, state_dir=None):
    """Compose the default machines over custom folders (state is shared so environments are reused)."""
    with open(os.path.join(ROOT, "assembly", "default.yaml"), encoding="utf-8") as f:
        assembly = yaml.safe_load(f)
    paths = {k: os.path.join(ROOT, v) for k, v in assembly["paths"].items()}
    if providers_dir:
        paths["providers_dir"] = providers_dir
    if recipes_dir:
        paths["recipes_dir"] = recipes_dir
    if state_dir:
        paths["state_dir"] = state_dir
    assembly["paths"] = paths
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(assembly, f)
    try:
        return compose(path)
    finally:
        os.remove(path)


def error_code(callable_):
    try:
        callable_()
    except Exception as exc:
        return getattr(exc, "error", {}).get("code")
    return None


@contextlib.contextmanager
def validation_checkout():
    with tempfile.TemporaryDirectory() as root:
        for folder in ("assembly", "modules", "runtimes", "interfaces", "spec", "recipes", "providers", "tools"):
            shutil.copytree(os.path.join(ROOT, folder), os.path.join(root, folder),
                            ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("README.md", "PIONEERS.md"):
            shutil.copy(os.path.join(ROOT, name), root)
        yield root


def validate(root):
    return subprocess.run([sys.executable, "tools/validate.py"], cwd=root, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})


class Pyramid(unittest.TestCase):
    def setUp(self):
        self.s = system_with()

    def test_levels_are_computed_from_nesting(self):
        level = lambda i: self.s["registry"].block(i)["level"]
        self.assertEqual(level("image.filter.blur"), 1)
        self.assertEqual(level("image.effect.vintage-print"), 2)
        self.assertEqual(level("image.social.retro-avatar"), 3)

    def test_short_recipe_names_after_a_pass_through(self):
        with tempfile.TemporaryDirectory() as folder:
            recipes = os.path.join(folder, "image", "photo")
            os.makedirs(recipes)
            for name, steps in (("invert", ["adjust.invert"]), ("clean", ["metadata.strip", "photo.invert"])):
                with open(os.path.join(recipes, f"{name}.yaml"), "w", encoding="utf-8") as f:
                    yaml.safe_dump({"recipe": f"image.photo.{name}", "input": "Image", "output": "Image",
                                    "steps": steps}, f)
            registry = system_with(recipes_dir=folder)["registry"]
            self.assertEqual(registry.block("image.photo.clean")["level"], 3)

    def test_short_names_follow_the_type_flowing_through(self):
        recipe = {"name": "t", "input": "Image", "output": "Data",
                  "steps": ["adjust.invert", "image.filter.blur@1", "analyze.properties"]}
        steps = self.s["pipeline"].compile(recipe)
        self.assertEqual([s["block_id"] for s in steps],
                         ["image.adjust.invert", "image.filter.blur", "image.analyze.properties"])
        self.assertEqual(steps[-1]["out_type"], "Data")

    def test_cli_chain_examples_compile(self):
        for block in self.s["registry"].blocks():
            with self.subTest(block=block["id"]), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.s["interface"].main(["describe", block["id"]]), 0)
                example = out.getvalue().splitlines()[-1]
                recipe = self.s["pipeline"].load(block["id"])
                recipe["steps"] = yaml.safe_load(example[example.index("- "):])
                self.s["pipeline"].compile(recipe)

    def test_nested_recipes_flatten_into_one_plan(self):
        steps = self.s["pipeline"].compile(self.s["pipeline"].load(os.path.join(ROOT, "recipes/image/social/retro-avatar.yaml")))
        self.assertEqual(len(steps), 5)
        self.assertEqual([s["depth"] for s in steps], [0, 1, 1, 1, 0])


class Errors(unittest.TestCase):
    def setUp(self):
        self.s = system_with()

    def compile(self, steps, output="Image"):
        return lambda: self.s["pipeline"].compile({"name": "t", "input": "Image", "output": output, "steps": steps})

    def test_direct_target_honors_major_version(self):
        plan = self.s["pipeline"].plan
        self.assertEqual(error_code(lambda: plan("image.filter.blur@2", [FIXTURE])), "block.version")

    def test_bad_recipes_report_structured_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.yaml")
            for content in ("[", "", "input: Image", "input: Image\nsteps: [42]",
                            "input: Image\nsteps: [{adjust.invert: 3}]"):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                self.assertEqual(error_code(lambda: self.s["pipeline"].plan(path, [FIXTURE])), "recipe.invalid", content)

    def test_cli_handles_missing_values_and_literal_strings(self):
        cli = self.s["interface"]
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["search", "--in"]), 1)
            self.assertIn("cli.usage", err.getvalue())
            self.assertEqual(cli.main(["plan", "image.adjust.tint", FIXTURE, "--black", "#223344"]), 0)
            self.assertIn("black=#223344", out.getvalue())

    def test_wrong_type_is_a_wire_error(self):
        self.assertEqual(error_code(self.compile(["analyze.properties", "filter.blur"])), "wire.type-mismatch")

    def test_unknown_setting(self):
        self.assertEqual(error_code(self.compile([{"filter.blur": {"strength": 2}}])), "setting.unknown")

    def test_setting_out_of_range(self):
        self.assertEqual(error_code(self.compile([{"geometry.scale": {"factor": 99}}])), "setting.invalid")
        self.assertEqual(error_code(self.compile([{"filter.blur": {"radius": float("nan")}}])), "setting.invalid")

    def test_cli_preserves_auto_named_files_across_runs(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
            cli = self.s["interface"]
            source = os.path.join(folder, "photo.png")
            shutil.copyfile(FIXTURE, source)
            first = os.path.join(folder, "photo.invert.png")
            with open(first, "wb") as f:
                f.write(b"previous work")
            for n in (2, 3):
                self.assertEqual(cli.main(["run", "image.adjust.invert", source]), 0)
                saved = os.path.join(folder, f"photo.invert.{n}.png")
                self.assertTrue(os.path.isfile(saved))
                self.assertIn(saved, out.getvalue())
            with open(first, "rb") as f:
                self.assertEqual(f.read(), b"previous work")

    def test_cli_explicit_output_still_replaces_the_named_file(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            dest = os.path.join(folder, "custom.png")
            with open(dest, "wb") as f:
                f.write(b"old")
            cli = self.s["interface"]
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", dest]), 0)
            with open(dest, "rb") as f:
                self.assertEqual(f.read(4), b"\x89PNG")
            self.assertEqual(os.listdir(folder), ["custom.png"])

    def test_cli_batch_preserves_duplicate_names(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            cli = self.s["interface"]
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, FIXTURE, "-o", folder]), 0)
            self.assertEqual(len(os.listdir(folder)), 2)

    def test_recipe_output_must_match_its_promise(self):
        self.assertEqual(error_code(self.compile(["analyze.properties"], output="Image")), "recipe.output-mismatch")

    def test_cycles_are_rejected(self):
        folder = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(folder, "image", "loop"))
            for me, other in (("a", "b"), ("b", "a")):
                with open(os.path.join(folder, "image", "loop", f"{me}.yaml"), "w", encoding="utf-8") as f:
                    yaml.safe_dump({"recipe": f"image.loop.{me}", "input": "Image", "output": "Image",
                                    "steps": [f"loop.{other}"]}, f)
            s = system_with(recipes_dir=folder)
            self.assertEqual(error_code(lambda: s["pipeline"].compile(s["pipeline"].load("image.loop.a"))), "recipe.cycle")
        finally:
            shutil.rmtree(folder)


class Decoupling(unittest.TestCase):
    def test_deleting_a_provider_removes_only_its_ability(self):
        empty = tempfile.mkdtemp()
        try:
            everything = len(system_with()["registry"].search())
            s = system_with(providers_dir=empty)            # as if every tool was deleted
            self.assertEqual(len(s["registry"].search()), everything)  # every block is still known and searchable
            code = error_code(lambda: s["pipeline"].run("image.adjust.invert", [FIXTURE]))
            self.assertEqual(code, "router.no-implementation")
        finally:
            shutil.rmtree(empty)

    def test_the_dependency_checker_catches_coupling(self):
        with validation_checkout() as root:
            violation = os.path.join(root, "modules", "router-simple", "src", "_violation.py")
            with open(violation, "w", encoding="utf-8") as f:
                f.write("import store_cas_fs\n")
            result = validate(root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("imports 'store_cas_fs'", result.stdout)


class Coverage(unittest.TestCase):
    """The goal is coverage of utilities: one implementation each, tools never visible."""

    def test_every_utility_has_exactly_one_implementation(self):
        for block in system_with()["registry"].blocks():
            self.assertEqual(len(block["implementations"]), 1, block["id"])

    def test_a_second_tool_for_a_covered_utility_is_rejected(self):
        folder = tempfile.mkdtemp()
        try:
            for name in ("pillow", "pillow-copy"):
                shutil.copytree(os.path.join(ROOT, "providers", "pillow"), os.path.join(folder, name))
            manifest = os.path.join(folder, "pillow-copy", "machine.yaml")
            with open(manifest, encoding="utf-8") as f:
                text = f.read().replace("machine: pillow", "machine: pillow-copy")
            with open(manifest, "w", encoding="utf-8") as f:
                f.write(text)
            problems = system_with(providers_dir=folder)["registry"].problems
            self.assertTrue(any("already covered" in p for p in problems), problems)
        finally:
            shutil.rmtree(folder)


class Credit(unittest.TestCase):
    def test_adding_a_tool_without_credit_fails_validation(self):
        with validation_checkout() as root:
            folder = os.path.join(root, "providers", "zz-uncredited")
            shutil.copytree(os.path.join(root, "providers", "vtracer"), folder)
            manifest = os.path.join(folder, "machine.yaml")
            with open(manifest, encoding="utf-8") as f:
                text = f.read().replace("machine: vtracer", "machine: zz-uncredited") \
                    .replace("visioncortex/vtracer", "someone-new/their-tool").replace("- image.vectorize.trace@1", "")
            with open(manifest, "w", encoding="utf-8") as f:
                f.write(text)
            result = validate(root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("isn't credited yet", result.stdout)


class Cache(unittest.TestCase):
    def test_failed_write_preserves_cached_results(self):
        with tempfile.TemporaryDirectory() as folder:
            store = system_with(state_dir=folder)["store"]
            outputs = {"image": store.put(FIXTURE, "Image")}
            store.cache_put("test", outputs)
            with self.assertRaises(TypeError):
                store.cache_put("test", {"image": object()})
            self.assertEqual(store.cache_get("test"), outputs)

    def test_executor_rejects_missing_or_misplaced_outputs_before_caching(self):
        with tempfile.TemporaryDirectory() as folder:
            s = system_with(state_dir=folder)
            run = s["pipeline"].run
            with mock.patch.object(s["runtime"], "session") as session:
                for outputs in ({}, {"image": {"path": FIXTURE}}):
                    session.return_value.call.return_value = {"outputs": outputs}
                    self.assertEqual(error_code(lambda: run("image.adjust.invert", [FIXTURE])), "step.failed")
                    self.assertFalse(s["pipeline"].plan("image.adjust.invert", [FIXTURE])["steps"][0]["cached"])

    def test_second_run_is_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            s = system_with(state_dir=folder)
            first = s["pipeline"].run("image.filter.blur", [FIXTURE])[0]["steps"][0]
            second = s["pipeline"].run("image.filter.blur", [FIXTURE])[0]["steps"][0]
            other = os.path.join(folder, "other.png")
            with open(other, "wb") as f:
                f.write(b"uncached")
            plan = s["pipeline"].plan("image.filter.blur", [FIXTURE, other])
            self.assertFalse(plan["steps"][0]["cached"])
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(first["output"]["hash"], second["output"]["hash"])

    def test_any_media_type_chains_and_preserves_downstream_type(self):
        s = system_with()
        recipe = {"name": "clean-and-blur", "input": "Image", "output": "Image",
                  "steps": ["media.metadata.strip", "filter.blur"]}
        steps = s["pipeline"].compile(recipe)
        self.assertEqual([st["block_id"] for st in steps], ["media.metadata.strip", "image.filter.blur"])
        self.assertEqual(steps[0]["in_type"], "Any")
        self.assertEqual(steps[1]["out_type"], "Image")

        # Any-typed pass-through tools must not be suggested as cross-type converters.
        converters = [b["id"] for b in s["registry"].search(input_type="Audio", output_type="Image")]
        self.assertNotIn("media.metadata.strip", converters)
        self.assertIn("media.metadata.strip", [b["id"] for b in s["registry"].search("", "Audio", "Audio")])
        self.assertIn("media.hash.checksum", [b["id"] for b in s["registry"].search("", "Audio", "Data")])

        audio = os.path.join(ROOT, "conformance", "fixtures", "audio", "tone.wav")
        for files, kind in (([FIXTURE], "Image"), ([audio, FIXTURE], "Any")):
            plan = s["pipeline"].plan("media.metadata.strip", files)
            self.assertEqual((plan["input"], plan["output"]), (kind, kind))
            step = plan["steps"][0]
            self.assertEqual((step["in_type"], step["out_type"]), (kind, kind))

    def test_signing_credentials_stay_out_of_the_store(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "private.pem")
            with open(path, "w", encoding="utf-8") as f:
                f.write("private key")
            s = system_with(state_dir=folder)
            with mock.patch.object(s["store"], "put", wraps=s["store"].put) as put:
                s["pipeline"].plan("media.provenance.sign", [FIXTURE], {"key_path": path, "cert_path": path})
                put.assert_called_once_with(FIXTURE, "Image")

    def test_upgrading_a_provider_changes_the_cache_key(self):
        s = system_with()
        step = s["pipeline"].compile(s["pipeline"].load("image.adjust.invert"))[0]
        inputs = {"image": {"hash": "sha256:x"}}
        before = s["executor"].cache_key(step, inputs)
        self.assertNotEqual(before, s["executor"].cache_key(step, {"image": {"hash": "sha256:x", "format": "png"}}))
        step["impl"] = {**step["impl"], "upstream_version": "99.0.0"}
        self.assertNotEqual(before, s["executor"].cache_key(step, inputs))


if __name__ == "__main__":
    unittest.main()
