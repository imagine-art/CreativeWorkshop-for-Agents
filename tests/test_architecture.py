"""Tests for the architecture's promises, not just the features.

    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "assembly"))
from compose import compose  # noqa: E402

FIXTURE = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


def system_with(providers_dir=None, recipes_dir=None):
    """Compose the default machines over custom folders (state is shared so environments are reused)."""
    with open(os.path.join(ROOT, "assembly", "default.yaml"), encoding="utf-8") as f:
        assembly = yaml.safe_load(f)
    paths = {k: os.path.join(ROOT, v) for k, v in assembly["paths"].items()}
    if providers_dir:
        paths["providers_dir"] = providers_dir
    if recipes_dir:
        paths["recipes_dir"] = recipes_dir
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


class Pyramid(unittest.TestCase):
    def setUp(self):
        self.s = system_with()

    def test_levels_are_computed_from_nesting(self):
        level = lambda i: self.s["registry"].block(i)["level"]
        self.assertEqual(level("image.filter.blur"), 1)
        self.assertEqual(level("image.effect.vintage-print"), 2)
        self.assertEqual(level("image.social.retro-avatar"), 3)

    def test_short_names_follow_the_type_flowing_through(self):
        recipe = {"name": "t", "input": "Image", "output": "Data",
                  "steps": ["adjust.invert", "image.filter.blur@1", "analyze.properties"]}
        steps = self.s["pipeline"].compile(recipe)
        self.assertEqual([s["block_id"] for s in steps],
                         ["image.adjust.invert", "image.filter.blur", "image.analyze.properties"])
        self.assertEqual(steps[-1]["out_type"], "Data")

    def test_nested_recipes_flatten_into_one_plan(self):
        steps = self.s["pipeline"].compile(self.s["pipeline"].load(os.path.join(ROOT, "recipes/image/social/retro-avatar.yaml")))
        self.assertEqual(len(steps), 5)
        self.assertEqual([s["depth"] for s in steps], [0, 1, 1, 1, 0])


class Errors(unittest.TestCase):
    def setUp(self):
        self.s = system_with()

    def compile(self, steps, output="Image"):
        return lambda: self.s["pipeline"].compile({"name": "t", "input": "Image", "output": output, "steps": steps})

    def test_wrong_type_is_a_wire_error(self):
        self.assertEqual(error_code(self.compile(["analyze.properties", "filter.blur"])), "wire.type-mismatch")

    def test_unknown_setting(self):
        self.assertEqual(error_code(self.compile([{"filter.blur": {"strength": 2}}])), "setting.unknown")

    def test_setting_out_of_range(self):
        self.assertEqual(error_code(self.compile([{"geometry.scale": {"factor": 99}}])), "setting.invalid")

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
        violation = os.path.join(ROOT, "modules", "router-simple", "src", "_violation.py")
        with open(violation, "w", encoding="utf-8") as f:
            f.write("import store_cas_fs\n")
        try:
            env = {**os.environ, "PYTHONUTF8": "1"}
            result = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "validate.py")],
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        finally:
            os.remove(violation)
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
        folder = os.path.join(ROOT, "providers", "zz-uncredited")
        shutil.copytree(os.path.join(ROOT, "providers", "vtracer"), folder)
        manifest = os.path.join(folder, "machine.yaml")
        with open(manifest, encoding="utf-8") as f:
            text = f.read().replace("machine: vtracer", "machine: zz-uncredited") \
                .replace("visioncortex/vtracer", "someone-new/their-tool").replace("- image.vectorize.trace@1", "")
        with open(manifest, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            env = {**os.environ, "PYTHONUTF8": "1"}
            result = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "validate.py")],
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        finally:
            shutil.rmtree(folder)
        self.assertEqual(result.returncode, 1)
        self.assertIn("isn't credited yet", result.stdout)


class Cache(unittest.TestCase):
    def test_second_run_is_cached(self):
        s = system_with()
        radius = round(random.uniform(0.1, 9.9), 3)        # settings nobody has used before
        first = s["pipeline"].run("image.filter.blur", [FIXTURE], {"radius": radius})[0]["steps"][0]
        second = s["pipeline"].run("image.filter.blur", [FIXTURE], {"radius": radius})[0]["steps"][0]
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(first["output"]["hash"], second["output"]["hash"])

    def test_upgrading_a_provider_changes_the_cache_key(self):
        s = system_with()
        step = s["pipeline"].compile(s["pipeline"].load("image.adjust.invert"))[0]
        inputs = {"image": {"hash": "sha256:x"}}
        before = s["executor"].cache_key(step, inputs)
        step["impl"] = {**step["impl"], "upstream_version": "99.0.0"}
        self.assertNotEqual(before, s["executor"].cache_key(step, inputs))


if __name__ == "__main__":
    unittest.main()
