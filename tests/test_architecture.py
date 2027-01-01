"""Tests for the architecture's promises, not just the features.

    .venv/bin/python -m unittest discover -s tests -v
"""
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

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

    def test_run_only_reports_string_warnings_and_preserves_output_metadata(self):
        for props, warnings in (("opaque", None), ({"warnings": "one"}, None),
                                ({"warnings": [None, "one", 2]}, ["one"])):
            with self.subTest(props=props):
                output = {"props": props}
                done = {"outputs": {"image": output}, "cached": True, "seconds": 0.0,
                        "provider": "example", "upstream_version": None}
                with mock.patch.object(self.s["executor"], "execute", return_value=done):
                    result, = self.s["pipeline"].run("image.adjust.invert", [FIXTURE])
                self.assertEqual(result["output"]["props"], props)
                self.assertEqual(result["steps"][0].get("warnings"), warnings)

    def test_share_card_recipe_crops_resizes_and_budgets(self):
        steps = self.s["pipeline"].compile(self.s["pipeline"].load("image.web.og-card"))
        self.assertEqual([s["block_id"] for s in steps],
                         ["image.geometry.crop", "image.geometry.resize", "image.compress.web-budget"])
        self.assertEqual([s["settings"] for s in steps],
                         [{"box": "", "aspect": 1200 / 630, "gravity": "center"},
                          {"width": 1200, "height": 630}, {"max_size_kb": 200, "strict_lossless": False}])

    def test_audio_preview_recipe_trims_normalizes_and_exports(self):
        steps = self.s["pipeline"].compile(self.s["pipeline"].load("audio.social.clip-preview"))
        self.assertEqual([s["block_id"] for s in steps],
                         ["audio.edit.trim", "audio.master.normalize", "audio.format.convert"])
        self.assertEqual((steps[0]["settings"]["end"], steps[1]["settings"]["target_lufs"],
                          steps[2]["settings"]["bitrate"]), (30, -14.0, "128k"))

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

    def test_cli_accepts_a_pipeline_result_without_warnings(self):
        ref = {"path": FIXTURE, "format": "png"}
        result = {"input": FIXTURE, "output": ref, "outputs": {"image": ref}, "steps": []}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(self.s["pipeline"], "run", return_value=[result]):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.s["interface"].main(["run", "image.adjust.invert", FIXTURE, "-o", folder]), 0)
            self.assertEqual(os.listdir(folder), ["landscape.invert.png"])

    def test_cli_search_ranks_format_conversions_first(self):
        for query, expected in (("PNG to JPG", "image.format.convert"), ("tif to webp", "image.format.convert"),
                                ("wav to mp3", "audio.format.convert"), ("pdf to png", "document.render.pages"),
                                ("mp4 to gif", "video.format.to-animation"), ("convert MP4 into WebP", "video.format.to-animation"),
                                ("SVG to PNG", "vector.render.raster"), ("MP4 to MP3", "video.audio.extract")):
            with self.subTest(query=query), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.s["interface"].main(["search", query]), 0)
                self.assertIn(expected, out.getvalue().splitlines()[0])

    def test_cli_search_accepts_case_insensitive_media_types(self):
        for flag in ("--in", "--out"):
            outputs = []
            for spelling in ("Image", "image", "IMAGE"):
                with self.subTest(flag=flag, spelling=spelling), contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(self.s["interface"].main(["search", "blur", flag, spelling]), 0)
                    outputs.append(out.getvalue())
            self.assertEqual(outputs[1], outputs[0])
            self.assertEqual(outputs[2], outputs[0])
            self.assertIn("image.filter.blur", outputs[0])
            with self.subTest(flag=flag, spelling="notatype"), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.s["interface"].main(["search", "blur", flag, "notatype"]), 1)
                self.assertIn("no blocks match", out.getvalue())

    def test_cli_search_reports_misspelled_filter_flags(self):
        for flag, args in (
            ("--inn", ["blur", "--inn", "Video"]),
            ("--inn", ["blur", "--inn=Video"]),
            ("--ouut", ["blur", "--ouut", "Video"]),
            ("--ouut", ["blur", "--ouut=Video"]),
            ("--inn", ["blur", "--inn"]),
            ("--ouut", ["blur", "--ouut", "--in", "Image"]),
            ("--in_put", ["blur", "--in_put=Video"]),
            ("--inn", ["image.filter.blur", "--inn", "["]),
        ):
            with self.subTest(args=args):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    self.assertEqual(self.s["interface"].main(["search", *args]), 1)
                self.assertEqual(out.getvalue(), "")
                self.assertIn("cli.usage", err.getvalue())
                self.assertIn(f"unknown search flag {flag}", err.getvalue())
                self.assertIn("--in Type and --out Type", err.getvalue())

        for args in (["--in", "video"], ["--out=Video"]):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.s["interface"].main(["search", "blur", *args]), 0)
                self.assertIn("video.", out.getvalue())
                self.assertNotIn("image.filter.blur", out.getvalue())

    def test_cli_inspect_tolerates_properties_without_a_kind(self):
        cli = self.s["interface"]
        with tempfile.TemporaryDirectory() as folder:
            props = os.path.join(folder, "props.json")
            with open(props, "w", encoding="utf-8") as f:
                json.dump({"width": 640, "height": 480}, f)
            with mock.patch.object(cli.pipeline, "run", return_value=[{"output": {"path": props}}]), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(["inspect", FIXTURE]), 0)
            self.assertIn("Image", out.getvalue().splitlines()[0])
            self.assertIn("width", out.getvalue())

    def test_cli_inspect_media_without_printing_embedded_tags(self):
        for folder, name, kind, prop in (
            ("audio", "tone.wav", "Audio", "sample_rate"),
            ("video", "clip.mp4", "Video", "width"),
            ("document", "sample.pdf", "Document", "pages"),
        ):
            path = os.path.join(ROOT, "conformance", "fixtures", folder, name)
            with self.subTest(name=name), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.s["interface"].main(["inspect", path]), 0)
                self.assertIn(kind, out.getvalue().splitlines()[0])
                self.assertIn(prop, out.getvalue())
                self.assertNotIn("tags", out.getvalue())

    def test_describe_handles_a_required_input_without_file_extensions(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(os.path.join(folder, "test"))
            with open(os.path.join(folder, "test", "bundle.yaml"), "w", encoding="utf-8") as f:
                f.write("recipe: test.bundle\nversion: 1.0.0\n"
                        "inputs: { bundle: HostBundle, extra: HostBundle }\n"
                        "outputs: { bundle: { type: HostBundle, from: $inputs.bundle } }\n"
                        "steps:\n  scrub: { use: media.metadata.strip, in: $inputs.extra }\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(system_with(recipes_dir=folder)["interface"].main(["describe", "test.bundle"]), 0)
                self.assertIn("my-extra.bin", out.getvalue())

    def test_cli_chain_examples_compile(self):
        for block in self.s["registry"].blocks():
            with self.subTest(block=block["id"]), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.s["interface"].main(["describe", block["id"]]), 0)
                example = out.getvalue().splitlines()[-1]
                recipe = self.s["pipeline"].load(block["id"])
                recipe["steps"] = yaml.safe_load(example[example.index("- "):])
                self.s["pipeline"].compile(recipe)

    def test_off_is_a_mesh_format_and_file_extension(self):
        pipeline = self.s["pipeline"]
        pipeline.compile(pipeline.load("3d.format.convert", {"format": "off"}))
        self.assertEqual(self.s["registry"].type_for_file("cube.off"), "Mesh")

    def test_a_lottie_animation_is_told_apart_from_other_json(self):
        registry = self.s["registry"]
        fixtures = os.path.join(ROOT, "conformance", "fixtures")
        sample = os.path.join(fixtures, "animation", "sample.json")
        self.assertEqual(registry.type_for_file(sample), "Data")
        self.assertEqual(registry.type_for_file(sample, "Animation"), "Animation")
        self.assertEqual(self.s["pipeline"].plan("animation.render.video", [sample])["input"], "Animation")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "answers.JSON")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"layers":"one","fr":"France","ip":"London","op":"X"}')
            self.assertEqual(registry.type_for_file(path, "Data"), "Data")
            self.assertEqual(registry.type_for_file(path), "Data")
            self.assertEqual(registry.type_for_file(path, "Animation"), "Animation")
        self.assertEqual(registry.type_for_file(os.path.join(fixtures, "data", "sample.json")), "Data")
        self.assertEqual(registry.type_for_file("a-result-to-be-written.json"), "Data")
        self.assertEqual(registry.type_for_file("hero.lottie"), "Animation")
        with tempfile.TemporaryDirectory() as tmp:
            for text in ("", "[1, 2]", "{broken", "[" * 2000 + "]" * 2000):
                path = os.path.join(tmp, "odd.json")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(registry.type_for_file(path, "Animation"), "Data")

    def test_nested_recipes_flatten_into_one_plan(self):
        steps = self.s["pipeline"].compile(self.s["pipeline"].load(os.path.join(ROOT, "recipes/image/social/retro-avatar.yaml")))
        self.assertEqual(len(steps), 6)
        self.assertEqual([s["depth"] for s in steps], [0, 0, 1, 1, 1, 0])


class Graphs(unittest.TestCase):
    """Recipes whose steps are a map: one file in, several out."""
    CLIP = os.path.join(ROOT, "conformance", "fixtures", "video", "clip.mp4")
    SRT = os.path.join(ROOT, "conformance", "fixtures", "subtitle", "sample.srt")

    def setUp(self):
        self.s = system_with()

    def graph(self, steps, outputs=None):
        return {"name": "t", "inputs": {"photo": "Image"}, "steps": steps,
                "outputs": outputs or {"result": {"type": "Image", "from": "$" + list(steps)[-1]}}}

    def code(self, steps, outputs=None):
        return error_code(lambda: self.s["pipeline"].compile(self.graph(steps, outputs)))

    def test_branches_share_steps_and_every_output_is_returned(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "two.yaml")
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump({"recipe": "image.t.two", "inputs": {"photo": "Image"},
                                "outputs": {"soft": {"type": "Image", "from": "$soft"}, "facts": {"type": "Data", "from": "$facts.properties"}},
                                "steps": {"dark": {"use": "image.adjust.invert", "in": "$inputs.photo"},
                                          "soft": {"use": "image.filter.blur", "in": {"image": "$dark.image"}, "with": {"radius": 3}},
                                          "facts": {"use": "image.analyze.properties", "in": "$dark"}}}, f, sort_keys=False)
            pipeline = self.s["pipeline"]
            result = pipeline.run(path, [FIXTURE])[0]
            self.assertEqual({k: v["type"] for k, v in result["outputs"].items()}, {"soft": "Image", "facts": "Data"})
            self.assertEqual(result["output"], result["outputs"]["soft"])
            self.assertEqual(len(result["steps"]), 3)
            plan = pipeline.plan(path, [FIXTURE])
            self.assertEqual((plan["output"], plan["outputs"]), ("Image", {"soft": "Image", "facts": "Data"}))
            self.assertTrue(all(s["cached"] for s in plan["steps"]))
            out = os.path.join(folder, "out")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(self.s["interface"].main(["run", path, FIXTURE, "-o", out]), 0)
                self.assertEqual(self.s["interface"].main(["run", path, FIXTURE, "-o", os.path.join(folder, "one.png")]), 1)
            self.assertEqual(sorted(os.listdir(out)), ["landscape.facts.json", "landscape.soft.png"])
            self.assertIn("output.needs-folder", err.getvalue())

    def test_subtitle_generation_transcribes_and_attaches_a_track(self):
        pipeline = self.s["pipeline"]
        plan = pipeline.plan("video.subtitle.generate", [self.CLIP])
        self.assertEqual(plan["input"], "Video")
        self.assertEqual(plan["outputs"], {"video": "Video", "subtitles": "Subtitle"})
        steps = pipeline.compile(pipeline.load("video.subtitle.generate"))
        self.assertEqual([s["block_id"] for s in steps],
                         ["video.audio.extract", "audio.transcribe.subtitles",
                          "video.subtitle.convert", "video.subtitle.add-track"])
        self.assertFalse(steps[1]["settings"]["words"])
        self.assertEqual(steps[2]["settings"]["format"], "srt")
        self.assertEqual(steps[3]["wires"], {"video": ("input",), "subtitle": ("step", 1, "subtitle")})

    def test_a_named_recipe_keeps_all_its_outputs_and_nests(self):
        kit = self.s["registry"].block("video.social.post-kit")
        self.assertEqual(list(kit["outputs"]), ["reel", "square", "captions", "cover", "check"])
        self.assertEqual(self.s["registry"].block("audio.social.post-kit")["level"], 3)
        plan = self.s["pipeline"].plan("video.social.post-kit", [self.CLIP])
        self.assertEqual(list(plan["outputs"]), list(kit["outputs"]))
        steps = self.s["pipeline"].compile({"name": "t", "inputs": {"clip": "Video"},
                                            "outputs": {"cover": {"type": "Image", "from": "$kit.cover"}},
                                            "steps": {"kit": {"use": "video.social.post-kit", "in": "$inputs.clip"}}})
        self.assertEqual(len(steps), len(plan["steps"]))

    def test_mistakes_in_a_graph_teach(self):
        blur = {"use": "image.filter.blur", "in": "$inputs.photo"}
        self.assertEqual(self.code({"a": {**blur, "in": "$b"}, "b": blur}), "wire.unknown")       # only steps above
        self.assertEqual(self.code({"a": blur, "b": {**blur, "in": "$a.sound"}}), "wire.unknown")
        self.assertEqual(self.code({"a": {**blur, "in": {"picture": "$inputs.photo"}}}), "wire.unknown-port")
        self.assertEqual(self.code({"a": {"use": "image.analyze.properties", "in": "$inputs.photo"}, "b": {**blur, "in": "$a"}}),
                         "wire.type-mismatch")
        self.assertEqual(self.code({"a": {**blur, "wiht": {}}}), "recipe.invalid")
        self.assertEqual(self.code({"a": blur}, {"x": {"type": "Video", "from": "$a"}}), "recipe.output-mismatch")

    def test_an_extra_input_can_be_a_file(self):
        pipeline = self.s["pipeline"]
        self.assertEqual(error_code(lambda: pipeline.compile(pipeline.load("video.audio.replace"))), "wire.missing")
        self.assertEqual(error_code(lambda: pipeline.plan("video.subtitle.burn-in", [self.CLIP], {"subtitle": "nope.srt"})),
                         "input.not-found")
        self.assertEqual(error_code(lambda: pipeline.plan("video.subtitle.burn-in", [self.CLIP], {"subtitle": FIXTURE})),
                         "wire.type-mismatch")
        self.assertFalse(error_code(lambda: pipeline.plan("video.subtitle.burn-in", [self.CLIP], {"subtitle": self.SRT})))

    def test_color_look_blueprint_can_feed_match_look(self):
        pipeline = self.s["pipeline"]
        steps = pipeline.compile({
            "name": "color look round trip",
            "inputs": {"clip": "Video"},
            "outputs": {"video": {"type": "Video", "from": "$matched"}},
            "steps": {
                "look": {"use": "video.analyze.color-look-blueprint", "in": "$inputs.clip"},
                "matched": {"use": "video.color.match-look",
                            "in": {"video": "$inputs.clip", "reference": "$look.blueprint"}},
            },
        })
        self.assertEqual(steps[1]["wires"]["reference"], ("step", 0, "blueprint"))
        for reference, kind in (("reference.mp4", "Video"), ("color-look.zip", "Archive")):
            with self.subTest(reference=reference):
                steps = pipeline.compile(pipeline.load("video.color.match-look", {"reference": reference}))
                self.assertEqual(steps[0]["wires"]["reference"], ("file", reference, kind))

    def test_sound_blueprint_can_feed_match_mix(self):
        pipeline = self.s["pipeline"]
        graph = {"name": "t", "inputs": {"clip": "Video"},
                 "steps": {"blueprint": {"use": "video.analyze.sound-blueprint", "in": "$inputs.clip"},
                            "mix": {"use": "video.audio.match-mix",
                                     "in": {"video": "$inputs.clip", "reference": "$blueprint.blueprint"}}},
                 "outputs": {"video": {"type": "Video", "from": "$mix.video"}}}
        self.assertFalse(error_code(lambda: pipeline.compile(graph)))
        with tempfile.TemporaryDirectory() as folder:
            saved = os.path.join(folder, "sound-blueprint.json")
            with open(saved, "w", encoding="utf-8") as f:
                json.dump({"kind": "sound-blueprint", "version": 1}, f)
            self.assertFalse(error_code(lambda: pipeline.plan("video.audio.match-mix", [self.CLIP], {"reference": saved})))
            self.assertFalse(error_code(lambda: pipeline.plan("video.audio.match-mix", [self.CLIP], {"reference": self.CLIP})))

    def test_brand_extract_kit_can_feed_apply_kit(self):
        pipeline = self.s["pipeline"]
        steps = pipeline.compile({
            "name": "brand-chain",
            "inputs": {"logo": "Image"},
            "outputs": {"card": {"type": "Image", "from": "$card"}},
            "steps": {
                "kit": {"use": "design.brand.extract-kit", "in": "$inputs.logo"},
                "card": {"use": "design.brand.apply-kit", "in": {"source": "$inputs.logo", "kit": "$kit"}},
            },
        })
        self.assertEqual([s["block_id"] for s in steps], ["design.brand.extract-kit", "design.brand.apply-kit"])
        self.assertEqual(steps[1]["wires"], {"source": ("input",), "kit": ("step", 0, "kit")})

        # Also accepts a raw Image reference directly on kit without wire.type-mismatch
        raw_steps = pipeline.compile({
            "name": "brand-raw",
            "inputs": {"logo": "Image"},
            "outputs": {"card": {"type": "Image", "from": "$card"}},
            "steps": {
                "card": {"use": "design.brand.apply-kit", "in": {"source": "$inputs.logo", "kit": "$inputs.logo"}},
            },
        })
        self.assertEqual(len(raw_steps), 1)

        plan = pipeline.plan("design.brand.restyle", [FIXTURE])
        self.assertEqual(plan["outputs"], {"kit": "Archive", "card": "Image"})


class Errors(unittest.TestCase):
    def setUp(self):
        self.s = system_with()

    def compile(self, steps, output="Image"):
        return lambda: self.s["pipeline"].compile({"name": "t", "input": "Image", "output": output, "steps": steps})

    def test_cli_inspect_names_a_missing_file_or_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = [(os.path.join(folder, "missing.xyz"), "no file at"), (folder, "is a folder")]
            for path, message in cases:
                with self.subTest(path=path), contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(self.s["interface"].main(["inspect", path]), 1)
                    self.assertIn("input.not-found", err.getvalue())
                    self.assertIn(message, err.getvalue())

    def test_direct_target_honors_major_version(self):
        plan = self.s["pipeline"].plan
        self.assertEqual(error_code(lambda: plan("image.filter.blur@2", [FIXTURE])), "block.version")

    def test_recipe_rejects_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "duplicate.yaml")
            cases = [
                ("steps: [adjust.invert]\nsteps: [geometry.rotate]", "steps", 3),
                ("steps: [{geometry.rotate: {degrees: 45, degrees: 180}}]", "degrees", 2),
                ("steps: [{geometry.rotate: {<<: {degrees: 45, degrees: 180}}}]", "degrees", 2),
                ("&field steps: [adjust.invert]\n*field : []", "steps", 3),
            ]
            for body, key, line in cases:
                with self.subTest(body=body):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("input: Image\n" + body)
                    with self.assertRaises(RuntimeError) as caught:
                        self.s["pipeline"].plan(path, [FIXTURE])
                    error = caught.exception.error
                    self.assertEqual(error["code"], "recipe.invalid")
                    self.assertIn(f"duplicate key {key!r} on line {line}", error["message"])

    def test_cli_help_shows_extra_inputs_and_multi_output_examples(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.s["interface"].main(["--help"]), 0)
        text = out.getvalue()
        self.assertIn("--port file.srt", text)
        self.assertIn("video.subtitle.generate clip.mp4 -o out/", text)

    def test_cli_add_without_a_tool_is_a_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.s["interface"].main(["add"]), 1)
        self.assertIn("cli.usage", err.getvalue())

    def test_recipe_allows_merge_overrides_and_repeated_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "overrides.yaml")
            with open(path, "w", encoding="utf-8") as f:
                f.write("input: Image\nsteps:\n"
                        "  - geometry.rotate: {<<: &preset {<<: {degrees: 45}, degrees: 180}}\n"
                        "  - geometry.rotate: *preset\n")
            steps = self.s["pipeline"].plan(path, [FIXTURE])["steps"]
            self.assertEqual([step["settings"]["degrees"] for step in steps], [180, 180])

    def test_empty_chain_with_all_outputs_reports_no_outputs(self):
        recipe = {"name": "empty", "input": "Image", "output": "Image", "steps": [], "all_outputs": True}
        self.assertEqual(self.s["pipeline"].compile(recipe), [])

    def test_bad_recipes_report_structured_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.yaml")
            for content in ("[", "", "input: Image", "input: Image\nsteps: !!map foo", "input: Image\nsteps: [42]",
                            "input: Image\nsteps: [{adjust.invert: 3}]"):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                self.assertEqual(error_code(lambda: self.s["pipeline"].plan(path, [FIXTURE])), "recipe.invalid", content)

    def test_output_requires_a_path_before_another_flag(self):
        cli = self.s["interface"]
        with mock.patch.object(cli.pipeline, "run", return_value=[]) as run:
            for flag in ("-o", "--output"):
                for value in ("--explain", "-o", "--output", "-h", ""):
                    with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, flag, value]), 1)
                        self.assertIn("cli.usage", err.getvalue())
            run.assert_not_called()

    def test_cli_setting_does_not_take_the_next_flag_as_its_value(self):
        cli = self.s["interface"]
        for flag in ("--explain", "-o", "--output", "--white", "--in", "--out", "--unknown"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cli.main(["plan", "image.adjust.tint", FIXTURE, "--black", flag]), 1)
                self.assertIn("--black needs a value", err.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["plan", "image.adjust.tint", FIXTURE, "--black=--white"]), 0)
            self.assertIn("black=--white", out.getvalue())

    def test_cli_accepts_explicit_paths_to_flag_like_filenames(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(io.StringIO()):
            with open("copy.yaml", "w", encoding="utf-8") as f:
                f.write("input: Image\nsteps: []\n")
            cli = self.s["interface"]
            self.assertEqual(cli.main(["run", "copy.yaml", FIXTURE, "-o", "./--explain"]), 0)
            with open("--explain", "rb") as dest, open(FIXTURE, "rb") as source:
                self.assertEqual(dest.read(), source.read())

    def test_cli_handles_missing_values_and_literal_strings(self):
        cli = self.s["interface"]
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["search", "--in"]), 1)
            self.assertIn("cli.usage", err.getvalue())
            self.assertEqual(cli.main(["plan", "image.adjust.tint", FIXTURE, "--black", "#223344"]), 0)
            self.assertIn("black=#223344", out.getvalue())

    def test_cli_accepts_equals_between_a_flag_and_its_value(self):
        cli = self.s["interface"]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["plan", "image.geometry.scale", "--factor=3", FIXTURE]), 0)
            self.assertIn("factor=3", out.getvalue())

    def test_cli_reads_numbers_as_people_type_them(self):
        cli = self.s["interface"]
        for args, shown in ((["image.geometry.resize", "--width", "0512"], "width=512"),
                            (["image.geometry.resize", "--width", "08"], "width=8"),
                            (["image.geometry.resize", "--width", "1e3"], "width=1000"),
                            (["image.geometry.crop", "--aspect", "5e-1"], "aspect=0.5"),
                            (["image.geometry.crop", "--aspect", "0.8"], "aspect=0.8")):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(["plan", args[0], FIXTURE, *args[1:]]), 0)
                self.assertIn(shown, out.getvalue())

    def test_cli_checks_single_and_double_bounds_before_rendering(self):
        cli = self.s["interface"]
        for tool, flag, value, message in (("document.pdf.crop", "left", "-1", "at least 0"),
                                           ("video.timeline.split-scenes", "min_seconds", "-1", "between 0 and 3600"),
                                           ("video.timeline.split-scenes", "threshold", "101", "between 1 and 100")):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cli.main(["plan", tool, FIXTURE, f"--{flag}={value}"]), 1)
                self.assertIn(message, err.getvalue())

    def test_cli_rejects_non_decimal_and_non_finite_numbers(self):
        for text in ("0x10", "1_0", ".inf", "1e999", "nan"):
            with self.subTest(text=text), contextlib.redirect_stderr(io.StringIO()) as err:
                args = ["plan", "image.geometry.crop", FIXTURE, "--aspect", text]
                self.assertEqual(self.s["interface"].main(args), 1)
                self.assertIn(f"aspect takes one number, got '{text}'", err.getvalue())

    def test_cli_refuses_a_ratio_or_clock_time_for_a_number(self):
        cli = self.s["interface"]
        for args, hint in ((["image.geometry.crop", "--aspect", "1:1"], "1 is square"),
                           (["image.geometry.crop", "--aspect", "16:9"], "1.78 is 16:9"),
                           (["audio.master.compress", "--ratio", "4:1"], "ratio is"),
                           (["video.timeline.trim", "--start", "1:30"], "in seconds")):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cli.main(["plan", args[0], FIXTURE, *args[1:]]), 1)
                self.assertIn(f"{args[1][2:]} takes one number, got '{args[2]}'", err.getvalue())
                self.assertIn(hint, err.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:  # a text setting keeps its ratio as typed
            self.assertEqual(cli.main(["plan", "image.geometry.pad", FIXTURE, "--aspect", "1:1"]), 0)
            self.assertIn("aspect=1:1", out.getvalue())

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

    def test_cli_explicit_output_creates_missing_parent_folders(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            dest = os.path.join(folder, "new", "nested", "custom.png")
            cli = self.s["interface"]
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", dest]), 0)
            with open(dest, "rb") as f:
                self.assertEqual(f.read(4), b"\x89PNG")

    def test_cli_failed_explicit_output_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            dest = os.path.join(folder, "custom.png")
            with open(dest, "wb") as f:
                f.write(b"previous export")
            cli = self.s["interface"]

            def partial_copy(src, dst, *args, **kwargs):
                with open(dst, "wb") as f:
                    f.write(b"partial")
                raise OSError(27, "File too large", src, dst)

            with mock.patch("shutil.copyfile", side_effect=partial_copy):
                self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", dest]), 1)
            self.assertIn("output.write-failed", err.getvalue())
            with open(dest, "rb") as f:
                self.assertEqual(f.read(), b"previous export")
            self.assertEqual(os.listdir(folder), ["custom.png"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks not supported")
    def test_cli_explicit_output_symlink_preserves_link_and_updates_target(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            target = os.path.join(folder, "target.png")
            link = os.path.join(folder, "out.png")
            with open(target, "wb") as f:
                f.write(b"old")
            try:
                os.symlink("target.png", link)
            except OSError as exc:
                self.skipTest(f"symlink creation unavailable: {exc}")

            cli = self.s["interface"]
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", link]), 0)
            self.assertTrue(os.path.islink(link))
            self.assertEqual(os.readlink(link), "target.png")
            with open(target, "rb") as f:
                updated = f.read()
            self.assertEqual(updated[:4], b"\x89PNG")

            def partial_copy(src, dst, *args, **kwargs):
                with open(dst, "wb") as f:
                    f.write(b"partial")
                raise OSError(27, "File too large", src, dst)

            with mock.patch("shutil.copyfile", side_effect=partial_copy):
                self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", link]), 1)
            self.assertIn("output.write-failed", err.getvalue())
            self.assertTrue(os.path.islink(link))
            with open(target, "rb") as f:
                self.assertEqual(f.read(), updated)

            dangling = os.path.join(folder, "dangling.png")
            os.symlink("created.png", dangling)
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", dangling]), 0)
            self.assertTrue(os.path.islink(dangling))
            with open(os.path.join(folder, "created.png"), "rb") as f:
                self.assertEqual(f.read(4), b"\x89PNG")

            loop_a = os.path.join(folder, "loop_a.png")
            loop_b = os.path.join(folder, "loop_b.png")
            os.symlink("loop_b.png", loop_a)
            os.symlink("loop_a.png", loop_b)
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, "-o", loop_a]), 1)
            self.assertTrue(os.path.islink(loop_a))

    def test_cli_batch_preserves_duplicate_names(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            cli = self.s["interface"]
            self.assertEqual(cli.main(["run", "image.adjust.invert", FIXTURE, FIXTURE, "-o", folder]), 0)
            self.assertEqual(len(os.listdir(folder)), 2)

    def test_cli_expands_wildcards_on_windows(self):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "shots [1]")
            os.mkdir(folder)
            paths = [os.path.join(folder, name) for name in ("a.png", "b.png")]
            for path in paths:
                shutil.copy(FIXTURE, path)
            pattern, missing = os.path.join(folder, "*.png"), os.path.join(folder, "*.jpg")
            with mock.patch("sys.platform", "win32"):
                _, files = self.s["interface"]._target(["image.adjust.invert", pattern, missing])
            self.assertEqual(files, paths + [missing])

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

    def test_choosing_an_implementation_does_not_reorder_registrations(self):
        impls = [{"kind": "recipe", "status": "experimental"},
                 {"kind": "provider", "machine": "pillow", "status": "stable"}]
        chosen = system_with()["router"].choose({"id": "test.block", "implementations": impls})
        self.assertEqual(chosen[0]["kind"], "provider")
        self.assertEqual([i["kind"] for i in impls], ["recipe", "provider"])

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

    def test_a_broken_recipe_file_is_reported_and_skipped(self):
        broken = ["", "input: [", "recipe: my.broken\nsteps: []",
                  "recipe: my.broken\ninput: Image\noutput: Image\nsteps: [5]"]
        for text in broken:
            with tempfile.TemporaryDirectory() as folder:
                os.makedirs(os.path.join(folder, "my"))
                with open(os.path.join(folder, "my", "broken.yaml"), "w", encoding="utf-8") as f:
                    f.write(text)
                registry = system_with(recipes_dir=folder)["registry"]
            self.assertIsNone(registry.block("my.broken"), text)
            self.assertTrue(any("broken.yaml" in p for p in registry.problems), registry.problems)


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


class PortTypes(unittest.TestCase):
    def test_a_misspelled_port_type_fails_validation(self):
        with validation_checkout() as root:
            path = os.path.join(root, "spec", "capabilities", "image", "composite", "border.yaml")
            with open(path, encoding="utf-8") as f:
                text = f.read()
            with open(path, "w", encoding="utf-8") as f:
                f.write(text.replace("type: Image", "type: Imge", 1))
            result = validate(root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("input image has unknown type 'Imge'", result.stdout)


class UnreadableFiles(unittest.TestCase):
    def test_validate_names_the_broken_file_instead_of_crashing(self):
        contract = os.path.join("spec", "capabilities", "image", "adjust", "invert.yaml")
        manifest = os.path.join("providers", "pillow", "machine.yaml")
        types = os.path.join("spec", "media-types", "types.yaml")
        with validation_checkout() as root:
            for name, text, message in ((contract, b"", "missing capability"),
                                        (contract, b"a: [1\n", "not valid YAML"),
                                        (manifest, b"kind: provider\n", "missing machine"),
                                        (manifest, b"machine:\n", "missing machine"),
                                        (types, b"types: \x00", "not valid YAML"),
                                        (types, b"types: \xff", "cannot read file"),
                                        (types, b"types: [Image]", "types must map")):
                with self.subTest(name=name, content=text):
                    path = os.path.join(root, name)
                    with open(path, "rb") as f:
                        original = f.read()
                    with open(path, "wb") as f:
                        f.write(text)
                    result = validate(root)
                    with open(path, "wb") as f:
                        f.write(original)
                    self.assertEqual((result.returncode, result.stderr), (1, ""))
                    self.assertIn(f"{os.path.normpath(name)}: {message}", result.stdout)


class Defaults(unittest.TestCase):
    def test_validate_rejects_a_default_outside_the_settings_own_rules(self):
        with validation_checkout() as root:
            path = os.path.join(root, "spec", "capabilities", "image", "adjust", "apply-lut.yaml")
            with open(path, encoding="utf-8") as f:
                contract = yaml.safe_load(f)
            for name, value in (("strength", 5.0), ("preset", "sepia"), ("lut_path", 1)):
                contract["settings"][name]["default"] = value
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(contract, f)
            result = validate(root)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            for name in ("strength", "preset", "lut_path"):
                self.assertIn(f"of {name} breaks", result.stdout)

class DuplicateKeys(unittest.TestCase):
    def test_validate_rejects_a_key_written_twice(self):
        with validation_checkout() as root:
            for parts in (("spec", "capabilities", "image", "adjust", "apply-lut.yaml"),
                          ("spec", "media-types", "types.yaml"), ("providers", "vtracer", "machine.yaml")):
                with open(os.path.join(root, *parts), "a", encoding="utf-8") as f:
                    f.write("\nextra: 1\nextra: 2\n")
            result = validate(root)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertEqual(result.stdout.count("duplicate key 'extra'"), 3, result.stdout)


class LinkedPictures(unittest.TestCase):
    """An SVG enters the store with the pictures next to it (docs/rfcs/0003)."""

    def setUp(self):
        self.outer = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.outer)
        self.folder = os.path.join(self.outer, "art")
        os.makedirs(os.path.join(self.folder, "sub"))
        self.pipeline = system_with(state_dir=os.path.join(self.outer, "state"))["pipeline"]
        with open(FIXTURE, "rb") as f:
            self.png = f.read()
        self.save("photo.png", self.png)

    def save(self, name, content):
        with open(os.path.join(self.folder, name), "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())

    def stored(self, body, encoding="utf-8", whole=False):
        """The text of card.svg, the text a tool gets for it, and the warnings."""
        text = body if whole else (
            '<?xml version="1.0"?>\r\n<!DOCTYPE svg [<!ENTITY pic "<image href=\'photo.png\'/>"><!ENTITY f "photo.png">]>'
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:svg="http://www.w3.org/2000/svg" xmlns:xl="http://www.w3.org/1999/xlink" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink">{body}</svg>\n')
        self.save("card.svg", text.encode(encoding))
        _, _, _, (ref,), (warnings,) = self.pipeline._prepare("vector.render.raster", [os.path.join(self.folder, "card.svg")], None, None)
        with open(ref["path"], "rb") as f:
            return text, f.read().decode(encoding), warnings

    def uri(self, content, kind="image/png"):
        return f"data:{kind};base64," + base64.b64encode(content).decode()

    def test_every_way_to_write_the_link(self):
        for name in ("a b.png", "50% & \u062a.PNG", "sub/photo.png", "wrong.jpg"):
            self.save(name, self.png)
        for link in ("photo.png", "./photo.png", "a b.png", "a%20b.png", "photo.png?v=1#x", "50% &amp; \u062a.PNG", "sub/photo.png",
                     "sub/../photo.png", ".\\photo.png", "wrong.jpg", "&f;"):
            for tag in ('<image x="1" href="{}" width="9"/>', "<image xlink:href = '{}'></image>", '<image xl:href="{}"/>', '<svg:image a=">" href="{}"/>',
                        '<image a="\u00a0href=\'photo.png\' " href="{}"/>', '<image href="{}" xlink:href="gone.png"/>', '<filter><feImage href="{}"/></filter>'):
                with self.subTest(link=link, tag=tag):
                    text, found, warnings = self.stored(tag.format(link))
                    before, _, after = tag.partition("{}")
                    self.assertEqual(found, text.replace(tag.format(link), before + self.uri(self.png) + after))
                    self.assertEqual(warnings, [])

    # Complete one-pixel images, also used to test truncation.
    JPEG = base64.b64decode("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs"
                            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQQAQAA"
                            "AAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AP//Z")
    GIF = base64.b64decode("R0lGODdhAQABAIEAAICAgAAAAAAAAAAAACwAAAAAAQABAAAIBAABBAQAOw==")
    WEBP = base64.b64decode("UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQwAIWsP+BiOh/AAA=")

    def test_truncated_pictures_stay_linked_with_a_warning(self):
        for content, size in ((self.png, 8), (self.JPEG, 3), (self.GIF, 4), (self.WEBP, 12)):
            for truncated in (content[:size], content[:16], content[:-1]):
                with self.subTest(signature=content[:4], length=len(truncated)):
                    self.save("broken.png", truncated)
                    text, found, warnings = self.stored('<image href="broken.png"/>')
                    self.assertEqual(found, text)
                    self.assertEqual(len(warnings), 1)
                    self.assertIn("broken.png", warnings[0])
                    self.assertIn("incomplete", warnings[0])

    def test_every_kind_of_picture(self):
        for name, content, kind in (("a.jpg", self.JPEG, "image/jpeg"), ("a.gif", self.GIF, "image/gif"),
                                    ("a.webp", self.WEBP, "image/webp"), ("a.svg", b"<svg/>", "image/svg+xml")):
            self.save(name, content)
            with self.subTest(name=name):
                self.assertIn(f'href="{self.uri(content, kind)}"/>', self.stored(f'<image href="{name}"/>')[1])
        self.assertIn(self.uri(b"<svg/>", "image/svg+xml") + '#b(1,2)%22"/>', self.stored('<image href="a.svg#b(1,2)&quot;"/>')[1])

    def test_namespaces_distinguish_svg_images_and_xlink_attributes(self):
        body = ('<g xmlns:xlink="urn:metadata"><image xlink:href="metadata.png" xl:href="photo.png"/></g>'
                '<image xlink:href="photo.png"/>'
                '<g xmlns="urn:metadata"><image href="metadata.png"/>'
                '<svg:feImage xl:href="photo.png"/></g>'
                '<image xmlns="" href="metadata.png"/>')
        text, found, warnings = self.stored(body)
        self.assertEqual((found, warnings), (text.replace('="photo.png"/>', f'="{self.uri(self.png)}"/>'), []))

    def test_xml_base_uses_the_inherited_relative_directory(self):
        self.save("sub/photo.png", self.GIF)
        self.save("sub/50% sample.png", self.GIF)
        body = ('<svg xmlns="http://www.w3.org/2000/svg" xml:base="sub/">'
                '<g xml:base="drawing.svg?v=1"><image href="photo.png"/>'
                '<image href="50%25%20sample.png?revision=2"/></g>'
                '<g xml:base="../"><image href="photo.png"/></g></svg>')
        text, found, warnings = self.stored(body, whole=True)
        gif = self.uri(self.GIF, "image/gif")
        self.assertEqual(found, text.replace("photo.png", gif, 1).replace("50%25%20sample.png?revision=2", gif)
                         .replace("photo.png", self.uri(self.png)))
        self.assertEqual(warnings, [])

    def test_nonlocal_xml_bases_leave_images_linked(self):
        for base in ("https://example.com/art/", "//example.com/art/", "file:///art/", "/art/", "%2Fart/"):
            with self.subTest(base=base):
                text, found, warnings = self.stored(f'<g xml:base="{base}"><image href="photo.png"/></g>')
                self.assertEqual((found, warnings), (text, []))
        text, found, warnings = self.stored('<g xml:base="../"><image href="photo.png"/></g>')
        self.assertEqual(found, text)
        self.assertIn("outside the folder", warnings[0])

    def test_other_text_stays_as_it_is(self):
        for body in (f'<image href="{self.folder}/photo.png"/>', '<image href="https://example.com/photo.png"/>', '<image href=""/>',
                     '<image href="//example.com/photo.png"/>', '<image href="#photo.png"/>', '<image href="data:image/png;base64,AAAA"/>',
                     '<a href="gone.png"/>', '<use href="gone.png"/>', '<!-- <image href="photo.png"/> -->' * 9,
                     '<style><![CDATA[ <image href="photo.png"/> ]]></style>', '<imagery href="photo.png"/>', '<?x <image href="photo.png"/> ?>',
                     '<image data-href="photo.png"/>', "<path/>"):
            with self.subTest(body=body):
                text, found, warnings = self.stored(body)
                self.assertEqual((found, warnings), (text, []))
        for whole in ('<!DOCTYPE svg [<!ATTLIST image href CDATA "photo.png">]><svg><image/></svg>', '<svg><image href="data:,"/><unclosed>',
                      '<svg><image data-href="a.png" href="DATA:,"/>', '<svg><image href="/a.png"/><image href="file:///a.png"/>'):
            text, found, warnings = self.stored(whole, whole=True)
            self.assertEqual((found, warnings), (text, []))

    def test_a_picture_that_stays_a_link_is_named_with_the_reason(self):
        outside, neither = "it is outside the folder of the SVG", "it is not a PNG, JPEG, GIF, WebP or SVG picture"
        self.save("../outside.png", self.png)
        self.save("large.png", self.png.ljust(7_000_001, b"0"))
        self.save("junk.png", b"not a picture")
        self.save("page.svg", b"<html/>")
        self.save("latin.svg", b"<?xml version='1.0' encoding='ISO-8859-1'?><svg>\xe9</svg>")
        os.makedirs(os.path.join(self.folder, "folder.png"))
        for link, reason in (("gone.png", "there is no such file"), ("%00.png", "there is no such file"), ("folder.png", "it is not a file"),
                             ("../outside.png", outside), ("%2e%2e/outside.png", outside), ("%2Fphoto.png", outside), ("%5C%5Chost%5Ca.png", outside),
                             ("large.png", "it is over 7 MB"), ("junk.png", neither), ("page.svg", neither),
                             ("latin.svg", "it is an SVG that is not saved as UTF-8"), ("card.svg", "it is an SVG that needs other files itself")):
            with self.subTest(link=link):
                text, found, warnings = self.stored(f'<image href="{link}"/>' * 2 + '<image href="photo.png"/>')
                self.assertEqual(found, text.replace('/><image href="photo.png"/></svg>', f'/><image href="{self.uri(self.png)}"/></svg>'))
                self.assertEqual(warnings, [f"The picture {link} was not put into the SVG: {reason}."])
        text, found, warnings = self.stored("&pic;")
        self.assertEqual((found, warnings), (text, ["The picture photo.png was not put into the SVG: it is written inside a DOCTYPE entity."]))
        open_file = open
        with mock.patch("builtins.open", side_effect=lambda name, *a, **k: (_ for _ in ()).throw(PermissionError(name))
                        if str(name).endswith("photo.png") else open_file(name, *a, **k)):
            text, found, warnings = self.stored('<image href="photo.png"/>')
        self.assertEqual((found, warnings), (text, ["The picture photo.png was not put into the SVG: it cannot be read."]))

    def test_nothing_outside_the_folder_is_looked_at(self):
        self.save("../outside.png", self.png)
        with mock.patch("os.path.isfile", wraps=os.path.isfile) as isfile, mock.patch("os.path.exists", wraps=os.path.exists) as exists, \
                mock.patch("os.path.realpath", wraps=os.path.realpath) as realpath:
            for link in ("../outside.png", "%2e%2e%2foutside.png", "%2F%2Fexample.com%2Fa.png", "%5C%5Cexample.com%5Ca.png", "sub/../../outside.png"):
                self.assertIn("outside the folder", self.stored(f'<image href="{link}"/>')[2][0])
            looked = [str(call.args[0]) for looks in (isfile, exists, realpath) for call in looks.call_args_list]
        self.assertFalse([path for path in looked if "outside.png" in path or "example.com" in path])

    def test_symlinks_only_work_inside_the_folder(self):
        self.save("../outside.png", self.png)
        try:
            os.symlink(os.path.join(self.outer, "outside.png"), os.path.join(self.folder, "out.png"))
            os.symlink(self.outer, os.path.join(self.folder, "up"))
            os.symlink("photo.png", os.path.join(self.folder, "in.png"))
        except OSError:
            self.skipTest("no permission to make symlinks")
        for link in ("out.png", "up/outside.png"):
            text, found, warnings = self.stored(f'<image href="{link}"/>')
            self.assertEqual((found, warnings), (text, [f"The picture {link} was not put into the SVG: it is outside the folder of the SVG."]))
        self.assertIn(self.uri(self.png), self.stored('<image href="in.png"/>')[1])

    def test_all_pictures_together_have_a_limit(self):
        self.save("half.png", self.png.ljust(6_000_000, b"0"))
        for use, words in (("half.png", "The picture half.png was not put into the SVG every time:"), ("half.png?{}", "The picture half.png?6 was not put into the SVG:")):
            _, found, warnings = self.stored("".join(f'<image href="{use.format(i)}"/>' for i in range(9)) + '<image href="photo.png"/>')
            self.assertEqual((found.count("base64,"), found.count("half.png")), (7, 3))
            self.assertEqual(warnings[0], f"{words} the linked pictures are over 40 MB together.")

    def test_warnings_are_few_short_and_safe_to_print(self):
        _, _, warnings = self.stored("".join(f'<image href="{i}\u009b{"x" * 999}.png"/>' for i in range(50)))
        self.assertEqual((len(warnings), warnings[-1]), (21, "30 more pictures were not put into the SVG."))
        self.assertTrue(all(warning.isprintable() and len(warning) < 300 for warning in warnings))

    def test_other_encodings(self):
        text, found, warnings = self.stored('<title>\u7268\u6665</title><image href="photo.png"/>', "utf-16")
        self.assertEqual((found, len(warnings)), (text, 1))
        self.assertIn("save it as UTF-8", warnings[0])
        text = '<?xml version="1.0" encoding="{}"?><svg><title>{}</title><image href="photo.png"/></svg>'
        latin = text.format("ISO-8859-1", "\u00e9")
        self.assertEqual(self.stored(latin, "latin-1", whole=True)[1:], (latin.replace("photo.png", self.uri(self.png)), []))
        for broken, encoding in ((text.format("Shift_JIS", "\u65e5"), "shift_jis"), (text.format("UTF-8", "&nbsp;"), "utf-8"), ('<svg><image href="photo.png">', "utf-8")):
            with self.subTest(broken=broken):
                _, found, warnings = self.stored(broken, encoding, whole=True)
                self.assertEqual((found, len(warnings)), (broken, 1))
                self.assertIn("not valid XML", warnings[0])

    def test_a_linked_svg_is_embedded_only_when_it_needs_no_other_file(self):
        def warnings(logo):
            self.save("logo.svg", logo)
            _, found, warnings = self.stored('<image href="logo.svg"/>')
            self.assertEqual(self.uri(logo.encode(), "image/svg+xml") in found, not warnings)
            return warnings

        for body in ('<use href="#a"/>', '<image xlink:href=" DATA:image/png;base64,AA"/>', '<a href="https://example.com"/>', '<path fill="url(#a)"/>',
                     '<path style="fill:url( \'#a\' )"/>', "<style>@font-face{src:url(data:font/ttf;base64,AA)}</style>",
                     "<style>@namespace s url(http://www.w3.org/2000/svg);</style>", "<title>url(x.png) @import</title>",
                     '<animate attributeName="x" to="a.png"/>', '<animate attributeName="href" values="#a;#b"/>', "<style>a{font-family:'A\\20 B\\110000 '}</style>",
                     f'<style>{"/" * 8176} a{{fill:url(data:,)}}</style>'):
            with self.subTest(body=body[:80]):
                self.assertEqual(warnings(f'<svg xmlns:xlink="x">{body}</svg>'), [])
        self.assertEqual(warnings('<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd"><svg/>'), [])
        for logo in ('<svg><image href="card.svg"/></svg>', '<svg><image href="logo.svg"/></svg>', '<svg><use x:href="https://example.com/a.svg#a"/></svg>',
                     '<svg><image href="/etc/hostname"/></svg>', '<svg><path fill="url(a.svg#b)"/></svg>', '<svg><path style="fill:URL( &quot;a.svg&quot; )"/></svg>',
                     '<svg><g aria-label="(see *.png /*)"/><path fill="url(a.svg#b)"/></svg>', '<svg><style>a{content:"/*"}b{fill:url(a.svg#b)}</style></svg>',
                     "<svg><style>@import 'a.css';</style></svg>", "<svg><style>a{b:u\\72 l(a.png)}</style></svg>", "<svg><style><![CDATA[a{b:url(a.png)}]]></style></svg>",
                     "<svg><style>a{b:u<?x y?>rl(a.png)}</style></svg>", '<svg><style>a{b:image-set("a.png" 1x)}</style></svg>',
                     f'<svg><style>{"/" * 8180} a{{fill:url(a.svg#b)}}</style></svg>', f'<svg><style>{"/" * 8187}url(a.svg#b)</style></svg>',
                     '<svg><set attributeName="xlink:href" to="a.png"/></svg>', '<?xml-stylesheet href="a.css"?><svg/>', '<svg xml:base="sub/"/>',
                     '<!DOCTYPE svg [<!ENTITY a SYSTEM "a.txt">]><svg>&a;</svg>', '<!DOCTYPE svg SYSTEM "a.dtd"><svg/>', '<svg><video poster="a.png"/></svg>',
                     '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd"><svg>&nbsp;</svg>'):
            with self.subTest(logo=logo[:120]):
                self.assertEqual(warnings(logo), ["The picture logo.svg was not put into the SVG: it is an SVG that needs other files itself."])


class Cache(unittest.TestCase):
    def test_failed_write_preserves_cached_results(self):
        with tempfile.TemporaryDirectory() as folder:
            store = system_with(state_dir=folder)["store"]
            outputs = {"image": store.put(FIXTURE, "Image")}
            store.cache_put("test", outputs)
            with self.assertRaises(TypeError):
                store.cache_put("test", {"image": object()})
            self.assertEqual(store.cache_get("test"), outputs)

    def test_cache_entry_outside_the_store_is_corrupt(self):
        with tempfile.TemporaryDirectory() as folder:
            store = system_with(state_dir=folder)["store"]
            outsider = os.path.join(folder, "outside.png")
            with open(outsider, "wb") as f:
                f.write(b"external")
            store.cache_put("test", {"image": {"path": outsider, "hash": "sha256:fake",
                                               "format": "png", "type": "Image"}})
            self._assert_corrupt(lambda: store.cache_get("test"))

    def _make_store(self):
        return system_with(state_dir=tempfile.mkdtemp())["store"]

    def _put_cached(self, store, key, source, kind="Image"):
        ref = store.put(source, kind)
        store.cache_put(key, {"image": ref})
        return ref

    def _corrupt(self, path, mode):
        if mode == "same-size":
            size = os.path.getsize(path)
            with open(path, "r+b") as f:
                f.write(b"X" * size)
        elif mode == "truncate":
            with open(path, "r+b") as f:
                f.truncate(max(1, os.path.getsize(path) // 2))
        elif mode == "empty":
            open(path, "wb").close()
        elif mode == "remove":
            os.remove(path)

    def _assert_corrupt(self, call):
        with self.assertRaises(RuntimeError) as ctx:
            call()
        error = getattr(ctx.exception, "error", {})
        self.assertEqual(error.get("code"), "store.corrupt")
        self.assertTrue(error.get("message"))
        self.assertTrue(error.get("fix"))
        return error

    def _fake_session(self, calls, output_source):
        class Session:
            def call(self, method, params):
                calls.append(method)
                out = os.path.join(params["output_dir"], "result.png")
                shutil.copyfile(output_source, out)
                return {"outputs": {"image": {"path": out, "format": "png"}}}

            def close(self):
                pass

        return Session()

    def test_cache_get_returns_none_for_genuinely_absent_entry(self):
        store = self._make_store()
        self.assertIsNone(store.cache_get("absent"))

    def test_cache_get_hits_for_valid_cached_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self.assertEqual(store.cache_get("k"), {"image": ref})

    def test_cache_get_reports_corruption_on_same_size_corruption(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "same-size")
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_on_truncated_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "truncate")
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_on_corrupted_empty_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "empty")
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_preserves_valid_empty_object(self):
        with tempfile.TemporaryDirectory() as folder:
            store = self._make_store()
            empty = os.path.join(folder, "empty.png")
            open(empty, "wb").close()
            ref = store.put(empty, "Image")
            store.cache_put("k", {"image": ref})
            self.assertEqual(store.cache_get("k"), {"image": ref})

    def test_cache_get_reports_corruption_on_missing_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "remove")
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_on_invalid_recorded_digest(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        bad_ref = dict(ref, hash="sha256:" + "0" * 63)  # wrong hex length
        store.cache_put("k", {"image": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_on_non_hex_recorded_digest(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        bad_ref = dict(ref, hash="sha256:" + "g" * 64)  # not hex
        store.cache_put("k", {"image": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_on_missing_hash_field(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        bad_ref = {k: v for k, v in ref.items() if k != "hash"}
        store.cache_put("k", {"image": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_on_object_path_digest_mismatch(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        path = ref["path"]
        folder, name = os.path.split(path)
        wrong_path = os.path.join(folder, "deadbeef00000000000000000000000000000000000000000000000000000000.png")
        os.rename(path, wrong_path)
        bad_ref = dict(ref, path=wrong_path)
        store.cache_put("k", {"image": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_for_object_outside_the_store(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        outsider = os.path.join(tempfile.mkdtemp(), "outside.png")
        shutil.copyfile(ref["path"], outsider)
        bad_ref = dict(ref, path=outsider)
        store.cache_put("k", {"image": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_reports_corruption_for_all_entries_referencing_corrupted_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        for key in ("a", "b", "c"):
            store.cache_put(key, {"image": ref})
        self._corrupt(ref["path"], "same-size")
        for key in ("a", "b", "c"):
            self._assert_corrupt(lambda key=key: store.cache_get(key))

    def test_cache_get_reports_corruption_on_invalid_json_entry(self):
        store = self._make_store()
        with open(os.path.join(store.cache, "broken.json"), "w", encoding="utf-8") as f:
            f.write("not json")
        self._assert_corrupt(lambda: store.cache_get("broken"))

    def test_cache_get_reports_corruption_for_unresolvable_path_metadata(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        bad_ref = dict(ref, path=ref["path"] + "\x00")
        store.cache_put("k", {"image": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_put_preserves_existing_extension_format_and_alias_validates(self):
        with tempfile.TemporaryDirectory() as folder:
            store = self._make_store()
            source = os.path.join(folder, "scan.tif")
            with open(source, "wb") as f:
                f.write(b"II*\x00" + b"\x00" * 32)
            ref = store.put(source, "Image")
            self.assertEqual(ref["format"], "tif")
            self.assertTrue(ref["path"].endswith(".tif"))
            store.cache_put("k", {"image": ref})
            self.assertEqual(store.cache_get("k"), {"image": ref})
            exported = store.export(ref, tempfile.mkdtemp())
            self.assertTrue(exported.endswith(".tiff"))

    def test_cache_get_reports_corruption_on_invalid_format_metadata(self):
        for bad_format in (None, "", "   ", 123):
            with self.subTest(format=bad_format):
                store = self._make_store()
                ref = self._put_cached(store, "k", FIXTURE)
                bad_ref = {k: v for k, v in ref.items() if k != "format"}
                if bad_format is not None:
                    bad_ref["format"] = bad_format
                store.cache_put("k", {"image": bad_ref})
                self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_accepts_png_object_with_png_metadata(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self.assertEqual(ref["format"], "png")
        self.assertEqual(store.cache_get("k"), {"image": ref})

    def test_cache_get_rejects_png_object_recorded_as_webp(self):
        """Reproduces the maintainer case: unchanged bytes and path, changed format."""
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        bad_ref = dict(ref, format="webp")
        store.cache_put("k", {"image": bad_ref})
        error = self._assert_corrupt(lambda: store.cache_get("k"))
        self.assertIn("png", error["message"])
        self.assertIn("webp", error["message"])
        self.assertTrue(os.path.isfile(ref["path"]))
        dest = os.path.join(tempfile.mkdtemp(), "exported.webp")
        self._assert_corrupt(lambda: store.export(bad_ref, dest))
        self.assertFalse(os.path.exists(dest))

    def _write_zip(self, path, names):
        with zipfile.ZipFile(path, "w") as archive:
            for name in names:
                archive.writestr(name, b"content")

    def test_cache_get_distinguishes_ooxml_and_zip_container_formats(self):
        cases = (("docx", "word/document.xml"), ("xlsx", "xl/workbook.xml"),
                 ("pptx", "ppt/presentation.xml"))
        with tempfile.TemporaryDirectory() as folder:
            for fmt, member in cases:
                with self.subTest(fmt=fmt):
                    store = self._make_store()
                    source = os.path.join(folder, f"sample.{fmt}")
                    self._write_zip(source, [member])
                    ref = self._put_cached(store, "k", source, "Document")
                    self.assertEqual(ref["format"], fmt)
                    self.assertEqual(store.cache_get("k"), {"image": ref})
                    for wrong in [name for name, _ in cases if name != fmt]:
                        bad = dict(ref, format=wrong)
                        store.cache_put("k", {"image": bad})
                        self._assert_corrupt(lambda: store.cache_get("k"))
                        dest = os.path.join(folder, f"exported-{fmt}-{wrong}")
                        self._assert_corrupt(lambda: store.export(bad, dest))
                        self.assertFalse(os.path.exists(dest))
            store = self._make_store()
            plain = os.path.join(folder, "plain.zip")
            self._write_zip(plain, ["note.txt"])
            ref = self._put_cached(store, "k", plain, "Document")
            self.assertEqual(ref["format"], "zip")
            self.assertEqual(store.cache_get("k"), {"image": ref})
            store.cache_put("k", {"image": dict(ref, format="docx")})
            self._assert_corrupt(lambda: store.cache_get("k"))

    def test_executor_reports_malformed_cache_records_without_provider(self):
        output_source = os.path.join(ROOT, "conformance", "fixtures", "image", "codes.png")
        for case in ("invalid-json", "missing-format", "missing-object", "wrong-format"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                s = system_with(state_dir=folder)
                calls = []
                session = self._fake_session(calls, output_source)
                with mock.patch.object(s["runtime"], "session", return_value=session):
                    first = s["pipeline"].run("image.adjust.invert", [FIXTURE])[0]["steps"][0]
                    self.assertFalse(first["cached"])
                    self.assertEqual(calls, ["invoke"])
                    cache_files = os.listdir(s["store"].cache)
                    self.assertEqual(len(cache_files), 1)
                    cache_path = os.path.join(s["store"].cache, cache_files[0])
                    key = cache_files[0][:-len(".json")]
                    with open(cache_path, encoding="utf-8") as f:
                        cached = json.load(f)
                    if case == "invalid-json":
                        with open(cache_path, "w", encoding="utf-8") as f:
                            f.write("not json")
                    elif case == "missing-format":
                        bad = dict(cached["image"])
                        bad.pop("format")
                        s["store"].cache_put(key, {"image": bad})
                    elif case == "missing-object":
                        os.remove(cached["image"]["path"])
                    else:
                        s["store"].cache_put(key, {"image": dict(cached["image"], format="webp")})
                    self._assert_corrupt(lambda: s["pipeline"].run("image.adjust.invert", [FIXTURE]))
                    self.assertEqual(calls, ["invoke"])

    def test_cache_get_accepts_canonical_format_aliases(self):
        store = self._make_store()
        jpeg = os.path.join(ROOT, "conformance", "fixtures", "image", "panorama-left.jpg")
        ref = self._put_cached(store, "k", jpeg)
        self.assertEqual(ref["format"], "jpeg")
        alias_ref = dict(ref, format="jpg")
        store.cache_put("k", {"image": alias_ref})
        self.assertEqual(store.cache_get("k"), {"image": alias_ref})
        dest_dir = tempfile.mkdtemp()
        exported = store.export(alias_ref, dest_dir)
        self.assertEqual(os.path.basename(exported), ref["hash"].split(":", 1)[1] + ".jpeg")
        with open(jpeg, "rb") as expected, open(exported, "rb") as actual:
            self.assertEqual(actual.read(), expected.read())

    def test_cache_get_preserves_non_image_objects(self):
        cases = (("conformance/fixtures/document/sample.pdf", "Document", "pdf"),
                 ("conformance/fixtures/audio/tone.wav", "Audio", "wav"))
        for path, kind, fmt in cases:
            with self.subTest(path=path):
                store = self._make_store()
                ref = self._put_cached(store, "k", os.path.join(ROOT, path), kind)
                self.assertEqual(ref["format"], fmt)
                self.assertEqual(store.cache_get("k"), {"image": ref})
        with tempfile.TemporaryDirectory() as folder:
            data = os.path.join(folder, "props.json")
            with open(data, "w", encoding="utf-8") as f:
                f.write('{"width": 2}')
            store = self._make_store()
            ref = self._put_cached(store, "k", data, "Data")
            self.assertEqual(ref["format"], "json")
            self.assertEqual(store.cache_get("k"), {"image": ref})

    def test_put_dedup_reuses_valid_object(self):
        store = self._make_store()
        first = store.put(FIXTURE, "Image")
        second = store.put(FIXTURE, "Image")
        self.assertEqual(first["path"], second["path"])
        self.assertEqual(first["hash"], second["hash"])

    def test_put_dedup_replaces_corrupted_object(self):
        store = self._make_store()
        ref = store.put(FIXTURE, "Image")
        self._corrupt(ref["path"], "same-size")
        # Re-putting the same content must detect the corrupted object and rewrite it.
        new_ref = store.put(FIXTURE, "Image")
        self.assertEqual(new_ref["hash"], ref["hash"])
        self.assertEqual(new_ref["path"], ref["path"])
        # The object on disk must now hash to its recorded digest.
        import hashlib
        with open(new_ref["path"], "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(digest, new_ref["hash"].split(":", 1)[1])

    def test_export_copies_valid_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        dest = os.path.join(tempfile.mkdtemp(), "exported.png")
        result = store.export(ref, dest)
        self.assertEqual(result, dest)
        import hashlib
        with open(dest, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(digest, ref["hash"].split(":", 1)[1])

    def test_export_refuses_corrupted_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "same-size")
        dest = os.path.join(tempfile.mkdtemp(), "exported.png")
        with self.assertRaises(RuntimeError) as ctx:
            store.export(ref, dest)
        self.assertEqual(getattr(ctx.exception, "error", {}).get("code"), "store.corrupt")
        self.assertFalse(os.path.exists(dest))

    def test_export_failed_verification_preserves_existing_destination(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "same-size")
        dest = os.path.join(tempfile.mkdtemp(), "existing.png")
        with open(dest, "wb") as f:
            f.write(b"pre-existing-valid-content")
        with open(dest, "rb") as f:
            before = f.read()
        with self.assertRaises(RuntimeError) as ctx:
            store.export(ref, dest)
        self.assertEqual(getattr(ctx.exception, "error", {}).get("code"), "store.corrupt")
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_cache_get_reports_corruption_on_unreadable_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        # Resolve symlinks (e.g. /var -> /private/var on macOS) so the mock
        # matches the resolved path that cache_get passes to open().
        object_path = os.path.realpath(ref["path"])

        original_open = open

        def mock_open(path, mode="r", *args, **kwargs):
            if os.fspath(path) == object_path and "b" in str(mode):
                raise PermissionError(f"cannot read {object_path}")
            return original_open(path, mode, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=mock_open):
            self._assert_corrupt(lambda: store.cache_get("k"))

    def test_executor_invokes_provider_for_misses_and_not_for_valid_hits(self):
        with tempfile.TemporaryDirectory() as folder:
            s = system_with(state_dir=folder)
            calls = []
            output_source = os.path.join(ROOT, "conformance", "fixtures", "image", "codes.png")
            session = self._fake_session(calls, output_source)
            other = os.path.join(folder, "other-input.png")
            shutil.copyfile(os.path.join(ROOT, "conformance", "fixtures", "image", "text-sample.png"), other)
            with mock.patch.object(s["runtime"], "session", return_value=session):
                first = s["pipeline"].run("image.adjust.invert", [FIXTURE])[0]["steps"][0]
                self.assertFalse(first["cached"])
                self.assertEqual(calls, ["invoke"])
                second = s["pipeline"].run("image.adjust.invert", [FIXTURE])[0]["steps"][0]
                self.assertTrue(second["cached"])
                self.assertEqual(calls, ["invoke"])
                third = s["pipeline"].run("image.adjust.invert", [other])[0]["steps"][0]
                self.assertFalse(third["cached"])
                self.assertEqual(calls, ["invoke", "invoke"])

    def test_executor_reports_corruption_without_invoking_provider(self):
        with tempfile.TemporaryDirectory() as folder:
            s = system_with(state_dir=folder)
            calls = []
            output_source = os.path.join(ROOT, "conformance", "fixtures", "image", "codes.png")
            session = self._fake_session(calls, output_source)
            with mock.patch.object(s["runtime"], "session", return_value=session):
                first = s["pipeline"].run("image.adjust.invert", [FIXTURE])[0]["steps"][0]
                self.assertFalse(first["cached"])
                self.assertEqual(calls, ["invoke"])
                ref = first["output"]
                self._corrupt(ref["path"], "same-size")
                # A corrupted cached object must stop the run before any provider is called.
                error = self._assert_corrupt(lambda: s["pipeline"].run("image.adjust.invert", [FIXTURE]))
                self.assertIn("provider", error["fix"])
                self.assertEqual(calls, ["invoke"])
                # The damaged entry is not silently invalidated and retried either.
                self._assert_corrupt(lambda: s["pipeline"].run("image.adjust.invert", [FIXTURE]))
                self.assertEqual(calls, ["invoke"])

    def test_cli_export_validates_cache_and_preserves_outputs(self):
        """A real CLI export writes valid cached bytes and refuses damaged cache entries."""
        with tempfile.TemporaryDirectory() as state, tempfile.TemporaryDirectory() as work:
            s = system_with(state_dir=state)
            source = os.path.join(work, "photo.png")
            shutil.copyfile(FIXTURE, source)
            output_source = os.path.join(ROOT, "conformance", "fixtures", "image", "codes.png")
            with open(output_source, "rb") as f:
                expected_bytes = f.read()
            calls = []
            session = self._fake_session(calls, output_source)
            cli = s["interface"]
            with mock.patch.object(s["runtime"], "session", return_value=session):
                out1 = os.path.join(work, "out1") + os.sep
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = cli.main(["run", "image.adjust.invert", source, "-o", out1])
                self.assertEqual(code, 0)
                self.assertEqual(calls, ["invoke"])
                exported1 = os.path.join(out1, "photo.invert.png")
                self.assertEqual(os.listdir(out1), ["photo.invert.png"])
                with open(exported1, "rb") as f:
                    self.assertEqual(f.read(), expected_bytes)

                # A valid warm-cache CLI export must not call the provider again.
                out2 = os.path.join(work, "out2") + os.sep
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = cli.main(["run", "image.adjust.invert", source, "-o", out2])
                self.assertEqual(code, 0)
                self.assertEqual(calls, ["invoke"])
                exported2 = os.path.join(out2, "photo.invert.png")
                self.assertEqual(os.listdir(out2), ["photo.invert.png"])
                with open(exported2, "rb") as f:
                    self.assertEqual(f.read(), expected_bytes)

                cache_files = os.listdir(s["store"].cache)
                self.assertEqual(len(cache_files), 1)
                key = cache_files[0][:-len(".json")]
                with open(os.path.join(s["store"].cache, cache_files[0]), encoding="utf-8") as f:
                    cached = json.load(f)
                object_path = cached["image"]["path"]

                # Corrupted cached bytes: clear error, no output published, no provider call.
                self._corrupt(object_path, "same-size")
                out3 = os.path.join(work, "out3.png")
                errors = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                    code = cli.main(["run", "image.adjust.invert", source, "-o", out3])
                self.assertEqual(code, 1)
                self.assertEqual(calls, ["invoke"])
                self.assertFalse(os.path.exists(out3))
                self.assertIn("store.corrupt", errors.getvalue())
                self.assertIn("fix:", errors.getvalue())

                # Inconsistent recorded format: clear error, no output published, no provider call.
                with open(output_source, "rb") as fsrc, open(object_path, "wb") as fdst:
                    fdst.write(fsrc.read())
                tampered = {"image": dict(cached["image"], format="webp")}
                s["store"].cache_put(key, tampered)
                out4 = os.path.join(work, "out4.png")
                errors = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                    code = cli.main(["run", "image.adjust.invert", source, "-o", out4])
                self.assertEqual(code, 1)
                self.assertEqual(calls, ["invoke"])
                self.assertFalse(os.path.exists(out4))
                self.assertIn("store.corrupt", errors.getvalue())
                self.assertIn("webp", errors.getvalue())
                self.assertIn("png", errors.getvalue())

    def test_cache_get_dedupes_verification_for_same_object(self):
        """Multiple refs to the same object are hashed only once within a cache_get call."""
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        # Two refs pointing to the same object path.
        store.cache_put("k", {"image": ref, "thumbnail": dict(ref)})
        result = store.cache_get("k")
        self.assertEqual(result, {"image": ref, "thumbnail": dict(ref)})

    def test_cache_get_reports_corruption_when_same_object_has_conflicting_digests(self):
        """Same object path with two different expected digests is corrupt."""
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        bad_ref = dict(ref, hash="sha256:" + "0" * 64)
        store.cache_put("k", {"image": ref, "thumbnail": bad_ref})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_cache_get_dedupes_verification_and_format_check_for_same_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        store.cache_put("k", {"image": ref, "thumbnail": dict(ref, format="webp")})
        self._assert_corrupt(lambda: store.cache_get("k"))

    def test_export_output_matches_source_object(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        import hashlib
        with open(ref["path"], "rb") as f:
            source_digest = hashlib.sha256(f.read()).hexdigest()
        dest = os.path.join(tempfile.mkdtemp(), "exported.png")
        result = store.export(ref, dest)
        self.assertEqual(result, dest)
        with open(dest, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), source_digest)

    def test_export_to_directory_destination(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        dest_dir = tempfile.mkdtemp()
        result = store.export(ref, dest_dir)
        expected = os.path.join(dest_dir, os.path.basename(ref["path"]))
        self.assertEqual(result, expected)
        self.assertTrue(os.path.exists(result))

    def test_export_failed_verification_leaves_no_partial_output(self):
        store = self._make_store()
        ref = self._put_cached(store, "k", FIXTURE)
        self._corrupt(ref["path"], "same-size")
        dest = os.path.join(tempfile.mkdtemp(), "exported.png")
        with self.assertRaises(RuntimeError) as ctx:
            store.export(ref, dest)
        self.assertEqual(getattr(ctx.exception, "error", {}).get("code"), "store.corrupt")
        self.assertFalse(os.path.exists(dest))

    def test_crashed_provider_session_is_closed_and_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            s = system_with(state_dir=folder)
            closed = []

            class Session:
                def call(self, method, params):
                    exc = RuntimeError("gone")
                    exc.error = {"code": "runtime.crashed", "message": "gone"}
                    raise exc

                def close(self):
                    closed.append(True)

            with mock.patch.object(s["runtime"], "session", return_value=Session()):
                self.assertEqual(error_code(lambda: s["pipeline"].run("image.adjust.invert", [FIXTURE])), "runtime.crashed")
            self.assertEqual(closed, [True])
            self.assertEqual(s["executor"].sessions, {})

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

    def test_every_run_warns_about_a_picture_that_stays_a_link(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [os.path.join(folder, name) for name in ("card.svg", "plain.svg")]
            for path, body in zip(paths, ('<image href="gone.png"/>', "")):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>')
            s = system_with(state_dir=folder)

            def execute(step, inputs):
                return {"outputs": {step["out_port"]: inputs[step["in_port"]]}, "cached": True, "seconds": 0, "provider": "x", "upstream_version": "1"}

            with mock.patch.object(s["executor"], "execute", side_effect=execute), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(s["interface"].main(["run", "vector.svg.normalize", *paths, "-o", os.path.join(folder, "out")]), 0)
            self.assertEqual(out.getvalue().count("was not put into the SVG"), 1)
            self.assertIn("card.svg: The picture gone.png was not put into the SVG: there is no such file.", out.getvalue())

    def test_only_svg_tools_get_the_pictures_and_edits_are_noticed(self):
        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(FIXTURE, os.path.join(folder, "photo.png"))
            svg = os.path.join(folder, "card.svg")
            with open(svg, "w", encoding="utf-8") as f:
                f.write('<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><image href="photo.png" width="9" height="9"/></svg>')
            s = system_with(state_dir=folder)

            def key(target):
                with mock.patch.object(s["executor"], "lookup", wraps=s["executor"].lookup) as lookup:
                    s["pipeline"].plan(target, [svg])
                return next(iter(lookup.call_args.args[1].values()))["hash"]

            with open(svg, "rb") as f:
                original = "sha256:" + hashlib.sha256(f.read()).hexdigest()
            self.assertEqual(key("media.hash.checksum"), original)
            before = key("vector.render.raster")
            self.assertNotEqual(before, original)
            self.assertEqual(key("vector.render.raster"), before)
            with open(os.path.join(folder, "photo.png"), "ab") as f:
                f.write(b"edited")
            self.assertNotEqual(key("vector.render.raster"), before)
            self.assertEqual(key("media.hash.checksum"), original)
            self.assertEqual(os.listdir(s["store"].work), [])

    def test_signing_credentials_stay_out_of_the_store(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "private.pem")
            with open(path, "w", encoding="utf-8") as f:
                f.write("private key")
            s = system_with(state_dir=folder)
            with mock.patch.object(s["store"], "put", wraps=s["store"].put) as put:
                s["pipeline"].plan("media.provenance.sign", [FIXTURE], {"key_path": path, "cert_path": path})
                put.assert_called_once_with(FIXTURE, "Image")

    def test_attachment_names_and_extra_file_contents_affect_cache(self):
        pdf = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")
        calls = []

        def attach(method, params):
            calls.append(params["settings"])
            out = shutil.copy(pdf, os.path.join(params["output_dir"], "document.pdf"))
            return {"outputs": {"document": {"path": out, "format": "pdf"}}}

        with tempfile.TemporaryDirectory() as folder:
            for name in ("one.csv", "two.csv", "Q1, Q2.csv"):
                with open(os.path.join(folder, name), "wb") as stream:
                    stream.write(b"same")
            system = system_with(state_dir=folder)
            target, files = "document.pdf.attach", [pdf]
            settings = {"file": "one.csv", "extra_files": "Q1, Q2.csv"}
            env = {"workspace": folder}
            with mock.patch.object(system["runtime"], "session") as session:
                session.return_value.call.side_effect = attach
                run = system["pipeline"].run
                run(target, files, settings, constraints=env)
                run(target, files, settings, constraints=env)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["_input_names"][1:], ["one.csv", "Q1, Q2.csv"])
                run(target, files, {**settings, "file": "two.csv"}, constraints=env)
                self.assertEqual(len(calls), 2)
                with open(os.path.join(folder, "Q1, Q2.csv"), "wb") as stream:
                    stream.write(b"changed")
                run(target, files, settings, constraints=env)
                self.assertEqual(len(calls), 3)
                self.assertNotEqual(calls[0]["extra_files"], calls[2]["extra_files"])

    def test_pdf_bookmarks_follow_names_per_input_and_in_cache(self):
        pdf = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")
        calls = []

        def merge(method, params):
            calls.append(params["settings"])
            output = shutil.copy(params["inputs"]["document"]["path"], os.path.join(params["output_dir"], "merged.pdf"))
            return {"outputs": {"document": {"path": output, "format": "pdf"}}}

        with tempfile.TemporaryDirectory() as folder:
            a, b, c = [shutil.copy(pdf, os.path.join(folder, name)) for name in ("Café au lait.pdf", "Q1, Q2.pdf", "Final.pdf")]
            s = system_with(state_dir=folder)
            target, options = "document.pdf.merge", {"extra_pdfs": b}
            plan, run = s["pipeline"].plan, s["pipeline"].run
            with mock.patch.object(s["runtime"], "session") as session:
                session.return_value.call.side_effect = merge
                results = run(target, [a, c], options)
                self.assertEqual([x["_bookmark_titles"] for x in calls], [["Café au lait", "Q1, Q2"], ["Final", "Q1, Q2"]])
                self.assertNotIn("_bookmark_titles", results[0]["steps"][0]["settings"])
                self.assertTrue(plan(target, [a, c], options)["steps"][0]["cached"])
                self.assertFalse(plan(target, [b], options)["steps"][0]["cached"])
                self.assertFalse(plan(target, [a], {"extra_pdfs": c})["steps"][0]["cached"])
                run(target, [a], {"extra_pdfs": b, "bookmarks": False})
                self.assertNotIn("_bookmark_titles", calls[-1])
                self.assertTrue(plan(target, [c], {"extra_pdfs": a, "bookmarks": False})["steps"][0]["cached"])

    def test_pdf_signature_verification_rechecks_trust_on_every_run(self):
        pdf = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")

        def verify(method, params):
            path = os.path.join(params["output_dir"], "report.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{}")
            return {"outputs": {"report": {"path": path, "format": "json"}}}

        with tempfile.TemporaryDirectory() as folder:
            s = system_with(state_dir=folder)
            with mock.patch.object(s["runtime"], "session") as session:
                session.return_value.call.side_effect = verify
                for _ in range(2):
                    result = s["pipeline"].run("document.sign.verify", [pdf])[0]
                    self.assertFalse(result["steps"][0]["cached"])
                self.assertEqual(session.return_value.call.call_count, 2)

    def test_editing_a_provider_changes_the_cache_key_without_a_restart(self):
        s = system_with()
        step = s["pipeline"].compile(s["pipeline"].load("image.adjust.invert"))[0]
        inputs = {"image": {"hash": "sha256:x"}}
        with tempfile.TemporaryDirectory() as folder:
            step["impl"] = {**step["impl"], "dir": folder}
            before = s["executor"].cache_key(step, inputs)
            with open(os.path.join(folder, "adapter.py"), "w", encoding="utf-8") as f:
                f.write("# edited")
            self.assertNotEqual(before, s["executor"].cache_key(step, inputs))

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
