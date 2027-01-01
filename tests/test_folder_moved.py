"""An environment that can no longer start, for example after the folder was moved, is built again.

    .venv/bin/python -m unittest tests.test_folder_moved -v
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("moved_runtime", ROOT / "runtimes/runtime-venv/src/machine.py")
RUNTIME = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNTIME)


class Environments(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        tool = self.folder / "tool"
        tool.mkdir()
        self.provider = {"dir": str(tool), "manifest": {"machine": "probe", "runtime": {"python": "3.12"}}}

    def build(self, name="first"):
        return Path(RUNTIME.VenvRuntime(str(self.folder / name)).ensure(self.provider))

    def starts(self, env):
        return subprocess.run([RUNTIME._python(str(env)), "-I", "-c", ""]).returncode == 0

    def rebuilt(self, env, mark):
        return not (env / mark).exists() and self.starts(env)

    def mark(self, env):
        (env / "kept").write_text("")
        return "kept"

    def test_a_working_environment_is_kept(self):
        env = self.build()
        mark = self.mark(env)
        self.assertEqual(self.build(), env)
        self.assertTrue((env / mark).exists())

    def test_deleted_python_is_replaced(self):
        env = self.build()
        mark = self.mark(env)
        os.remove(RUNTIME._python(str(env)))        # the stamp and the base Python are still there
        self.assertTrue((env / ".cw-stamp").is_file())
        self.build()
        self.assertTrue(self.rebuilt(env, mark))

    @unittest.skipIf(os.name == "nt", "on Windows python.exe is a real file, not a link")
    def test_a_dead_link_to_python_is_replaced(self):
        env = self.build()
        mark = self.mark(env)
        python = RUNTIME._python(str(env))
        os.remove(python)
        os.symlink(self.folder / "gone" / "python", python)
        self.build()
        self.assertTrue(self.rebuilt(env, mark))

    def test_missing_base_python_is_noticed(self):
        env = self.build()
        mark = self.mark(env)
        config = env / "pyvenv.cfg"
        lines = config.read_text(encoding="utf-8").splitlines()
        config.write_text("\n".join(f"home = {self.folder / 'gone'}" if line.startswith("home") else line
                                    for line in lines), encoding="utf-8")
        self.build()
        self.assertTrue(self.rebuilt(env, mark))

    def test_source_code_left_behind_by_a_move_is_noticed(self):
        env = self.build()
        mark = self.mark(env)
        site = Path(RUNTIME._site_packages(str(env)))
        (site / "_cw_source.pth").write_text(str(self.folder / "old place" / "source") + "\n", encoding="utf-8")
        self.build()
        self.assertTrue(self.rebuilt(env, mark))

    def move(self, env):
        shutil.move(str(self.folder / "first"), str(self.folder / "second"))
        return self.folder / "second" / env.relative_to(self.folder / "first")

    def test_a_moved_environment_is_built_again(self):
        env = self.build()
        mark = self.mark(env)
        moved = self.move(env)                      # its Python still starts, but installed scripts do not
        self.assertTrue(self.starts(moved))
        self.assertEqual(self.build("second"), moved)
        self.assertTrue(self.rebuilt(moved, mark))

    def test_an_older_environment_is_kept_and_its_place_recorded(self):
        env = self.build()
        mark = self.mark(env)
        os.remove(env / ".cw-location")             # built before places were recorded
        self.build()
        self.assertTrue((env / mark).exists())
        moved = self.move(env)
        self.build("second")
        self.assertTrue(self.rebuilt(moved, mark))


@unittest.skipIf(os.name == "nt", "tests the macOS and Linux launcher")
@unittest.skipUnless(shutil.which("uv"), "needs uv")
class Launcher(unittest.TestCase):
    def test_a_venv_with_a_broken_python_is_made_again(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder, "cw")
            for name in ("assembly", "bin", "modules", "runtimes", "interfaces", "spec", "recipes", "providers"):
                shutil.copytree(ROOT / name, copy / name, ignore=shutil.ignore_patterns("__pycache__", "tests"))
            (copy / ".venv" / "bin").mkdir(parents=True)
            (copy / ".venv" / "pyvenv.cfg").write_text("home = /gone\n", encoding="utf-8")
            os.symlink("/gone/python3.12", copy / ".venv" / "bin" / "python")
            done = subprocess.run([str(copy / "bin" / "cw"), "search", "blur"], capture_output=True, text=True,
                                  env={**os.environ, "UV_PYTHON_INSTALL_DIR": os.environ.get(
                                      "UV_PYTHON_INSTALL_DIR", str(ROOT / ".cw" / "python"))})
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("image.filter.blur", done.stdout)


if __name__ == "__main__":
    unittest.main()
