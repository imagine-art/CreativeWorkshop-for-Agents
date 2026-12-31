"""A 3D model enters the store with the files saved next to it (docs/rfcs/0010)."""
import base64
import json
import os
import shutil
import tempfile
import unittest

from test_architecture import FIXTURE, system_with


class LinkedModels(unittest.TestCase):
    def setUp(self):
        self.outer = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.outer)
        self.folder = os.path.join(self.outer, "art")
        self.pipeline = system_with(state_dir=os.path.join(self.outer, "state"))["pipeline"]
        with open(FIXTURE, "rb") as f:
            self.png = f.read()
        self.save("skin.png", self.png)
        self.save("model.bin", b"\0" * 36)
        self.save("../secret.png", self.png)
        self.save("private.env", b"PASSWORD=1")

    def save(self, name, content):
        path = os.path.join(self.folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        return path

    def stored(self, name, block="3d.format.convert", settings=None):
        _, steps, _, (ref,), (warnings,) = self.pipeline._prepare(block, [os.path.join(self.folder, name)], settings, None)
        self.steps = steps
        return ref, warnings

    def gltf(self, buffer="model.bin", image="skin.png"):
        self.save("model.gltf", json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": buffer, "byteLength": 36}],
                                            "images": [{"uri": image}]}))
        ref, warnings = self.stored("model.gltf")
        with open(ref["path"], encoding="utf-8") as f:
            model = json.load(f)
        return model["buffers"][0]["uri"], model["images"][0]["uri"], warnings, ref

    def obj(self, material, library="skin.mtl", line=None):
        self.save(library, material)
        self.save("model.obj", f"{line or 'mtllib ' + library}\nv 0 0 0\n")
        ref, warnings = self.stored("model.obj")
        folder, files = os.path.dirname(ref["path"]), {}
        for root, _, names in os.walk(folder):
            for name in names:
                with open(os.path.join(root, name), "rb") as f:
                    files[os.path.relpath(os.path.join(root, name), folder).replace("\\", "/")] = f.read()
        return files, warnings, ref

    def test_a_gltf_takes_its_files_inside(self):
        self.save("my textures/a b.png", self.png)
        for link in ("skin.png", "my%20textures/a%20b.png", "my textures\\a b.png"):
            with self.subTest(link):
                buffer, image, warnings, _ = self.gltf(image=link)
                self.assertEqual(base64.b64decode(buffer.partition("base64,")[2]), b"\0" * 36)
                self.assertEqual(image, "data:image/png;base64," + base64.b64encode(self.png).decode())
                self.assertEqual(warnings, [])

    def test_a_gltf_leaves_out_what_is_not_its_own(self):
        absolute = os.path.join(self.folder, "skin.png")
        for link, reason in (("gone.png", "no such file"), ("../secret.png", "outside the folder"),
                             ("%2e%2e/secret.png", "outside the folder"), (absolute, "outside the folder"),
                             ("https://example.com/a.png", "outside the folder"), ("private.env", "not a PNG")):
            with self.subTest(link):
                _, image, warnings, _ = self.gltf(image=link)
                self.assertEqual(image, link)
                self.assertEqual(len(warnings), 1)
                self.assertIn(reason, warnings[0])
        buffer, _, warnings, _ = self.gltf(buffer="private.env")
        self.assertEqual(buffer, "private.env")
        self.assertIn(".bin", warnings[0])

    def test_an_obj_keeps_its_files_beside_it(self):
        self.save("my textures/a b.png", self.png)
        for link in ("skin.png", "my textures/a b.png", "my textures\\a b.png", "-s 1 1 1 skin.png"):
            with self.subTest(link):
                files, warnings, _ = self.obj(f"newmtl a\nmap_Kd {link}\n")
                name = "skin.png" if "skin" in link else "my textures/a b.png"
                self.assertEqual(warnings, [])
                self.assertEqual(files[name], self.png)
                self.assertEqual(set(files), {"model.obj", "skin.mtl", name})
                self.assertEqual(files["skin.mtl"].decode(), f"newmtl a\nmap_Kd {link}\n".replace("\\", "/"))

    def test_material_files_in_a_folder_or_several_on_a_line(self):
        self.save("mats/wood.png", self.png)
        files, warnings, _ = self.obj("newmtl a\nmap_Kd wood.png\n", library="mats/my skin.mtl")
        self.assertEqual((set(files), warnings), ({"model.obj", "mats/my skin.mtl", "mats/wood.png", "wood.png"}, []))
        self.save("other.mtl", "newmtl b\n")
        files, warnings, _ = self.obj("newmtl a\n", line="mtllib skin.mtl other.mtl gone.mtl")
        self.assertEqual(set(files), {"model.obj", "skin.mtl", "other.mtl"})
        self.assertEqual(len(warnings), 1)
        self.assertIn("gone.mtl", warnings[0])

    def test_an_obj_leaves_out_what_is_not_its_own(self):
        # The last one leads back into the folder, but would be written outside the folder in the store.
        for link, reason in (("gone.png", "no such file"), ("../secret.png", "outside the folder"),
                             (os.path.join(self.folder, "skin.png"), "outside the folder"),
                             ("private.env", "not a picture"), ("../art/skin.png", "outside the folder")):
            with self.subTest(link):
                files, warnings, _ = self.obj(f"newmtl a\nmap_Kd {link}\n")
                self.assertEqual(set(files), {"model.obj", "skin.mtl"})
                self.assertEqual(len(warnings), 1)
                self.assertIn(reason, warnings[0])
        self.save("../secret.mtl", "newmtl a\n")
        self.save("model.obj", "mtllib ../secret.mtl\nv 0 0 0\n")
        ref, warnings = self.stored("model.obj")
        self.assertNotIn("model.obj", ref["path"])
        self.assertIn("outside the folder", warnings[0])

    def test_editing_a_linked_file_gives_a_new_result(self):
        for make in (self.gltf, lambda: self.obj("newmtl a\nmap_Kd skin.png\n")):
            self.save("skin.png", self.png)
            first, again = make()[-1], make()[-1]
            self.assertEqual(first, again)
            self.save("skin.png", self.png + b"edited")
            self.assertNotEqual(first["hash"], make()[-1]["hash"])
        self.assertEqual(os.listdir(os.path.join(self.outer, "state", "work")), [])

    def test_a_second_model_brings_its_files_too(self):
        self.obj("newmtl a\nmap_Kd skin.png\n")
        path = os.path.join(self.folder, "model.obj")
        self.stored("model.obj", "3d.mesh.boolean", {"tool": path})
        folder = os.path.dirname(self.steps[0]["wires"]["tool"][1]["path"])
        self.assertEqual(set(os.listdir(folder)), {"model.obj", "skin.mtl", "skin.png"})

    def test_other_files_are_stored_as_they_are(self):
        for name, content in (("plain.obj", b"v 0 0 0\n"), ("broken.gltf", b"{"), ("list.gltf", b"[]"), ("a.stl", b"solid a\n")):
            path = self.save(name, content)
            ref, warnings = self.stored(name)
            self.assertEqual((ref, warnings), (self.pipeline.store.put(path, "Mesh"), []))
        self.obj("newmtl a\nmap_Kd skin.png\n")
        ref, _ = self.stored("model.obj", "media.hash.checksum")
        self.assertEqual(ref["hash"], self.pipeline.store.put(os.path.join(self.folder, "model.obj"), "Mesh")["hash"])


if __name__ == "__main__":
    unittest.main()
