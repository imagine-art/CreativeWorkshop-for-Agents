import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name, data=None):
        path = os.path.join(self.tmp, name)
        if data is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        return path

    def invoke(self, cap, inputs, settings=None):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": cap + "@1", "settings": settings or {}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {name: {"path": path} for name, path in inputs.items()}}}
        out = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, env=os.environ).stdout
        return json.loads(out.splitlines()[-1])


class GltfpackTests(Base):
    def grid(self, size=60):
        lines = [f"v {x} {y} {(x * y) % 3}" for y in range(size) for x in range(size)]
        for y in range(size - 1):
            for x in range(size - 1):
                a = y * size + x + 1
                lines += [f"f {a} {a + 1} {a + size}", f"f {a + 1} {a + size + 1} {a + size}"]
        return self.path("grid.obj", "\n".join(lines) + "\n")

    def size(self, cap, source, settings=None):
        response = self.invoke(cap, {"mesh": source}, settings)
        out = response["result"]["outputs"]["mesh"]["path"]
        with open(out, "rb") as f:
            self.assertEqual(f.read(4), b"glTF")
        return os.path.getsize(out)

    def test_compression_is_smaller_than_optimizing(self):
        source = self.grid()
        plain = self.size("3d.format.optimize", source)
        self.assertLess(self.size("3d.format.compress", source), plain)
        self.assertLess(self.size("3d.format.compress", source, {"level": "high"}), plain)

    def test_embedded_gltf_and_glb_keep_names_and_geometry(self):
        data = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        uri = "data:application/octet-stream;base64," + base64.b64encode(data).decode("ascii")
        doc = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Button", "mesh": 0}], "materials": [{"name": "Brass"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                           "min": [0, 0, 0], "max": [1, 1, 0]}],
            "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
            "buffers": [{"uri": uri, "byteLength": len(data)}],
        }
        source = self.path("brass button.gltf", json.dumps(doc))
        for level in (None, "normal", "high"):
            with self.subTest(level=level):
                cap = "3d.format.compress" if level else "3d.format.optimize"
                reply = self.invoke(cap, {"mesh": source}, {"level": level} if level else {})
                self.assertIn("result", reply, reply)
                out = reply["result"]["outputs"]["mesh"]["path"]
                with open(out, "rb") as f:
                    magic, version, size, length, kind = struct.unpack("<4sIII4s", f.read(20))
                    model = json.loads(f.read(length))
                self.assertEqual((magic, version, size, kind), (b"glTF", 2, os.path.getsize(out), b"JSON"))
                self.assertIn("Button", [node.get("name") for node in model["nodes"]])
                self.assertEqual(model["materials"][0]["name"], "Brass")
                primitive = model["meshes"][0]["primitives"][0]
                self.assertEqual(model["accessors"][primitive["attributes"]["POSITION"]]["count"], 3)
                self.assertEqual("EXT_meshopt_compression" in model.get("extensionsRequired", []), bool(level))
                if not level:
                    source = out

    def test_external_files_are_not_silently_dropped(self):
        for name, data in [("part.gltf", '{"asset":{"version":"2.0"},"buffers":[{"uri":"part.bin"}]}'),
                           ("part.obj", "mtllib part.mtl\nv 0 0 0\n")]:
            reply = self.invoke("3d.format.optimize", {"mesh": self.path(name, data)})
            self.assertIn("self-contained", reply["error"]["message"])

    def test_bad_requests_do_not_end_the_session(self):
        requests = ['[]', '{', '{"method":"invoke","params":{"capability":"3d.format.optimize","inputs":{}}}',
                    '{"method":"describe","id":4}']
        proc = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(requests)+"\n",
                              capture_output=True, text=True, check=True)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(replies), len(requests))
        self.assertEqual(replies[2]["error"]["data"]["code"], "provider.failed")
        self.assertEqual(replies[-1]["result"]["provider"], "gltfpack")

    def test_other_formats_get_a_hint(self):
        response = self.invoke("3d.format.compress", {"mesh": self.path("a.ply", "ply")})
        self.assertIn("3d.format.convert", response["error"]["message"])

    def test_broken_model_errors(self):
        response = self.invoke("3d.format.optimize", {"mesh": self.path("bad.glb", "not a model")})
        self.assertIn("error", response)


def png(width, height):
    rows = b"".join(b"\0" + b"".join(bytes([x * 7 % 256, y * 5 % 256, x ^ y, x * 255 // width])
                                     for x in range(width)) for y in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class TextureTests(Base):
    def card(self, image=None, targets=None, **top):
        """A square with one texture, a spare set of texture coordinates and extra data on its node."""
        parts = [struct.pack("<12f", 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0), struct.pack("<8f", 0, 1, 1, 1, 1, 0, 0, 0),
                 struct.pack("<6H", 0, 1, 2, 0, 2, 3), struct.pack("<16f", *[1, 0, 0, 1] * 4),
                 struct.pack("<12f", *[0, 0, 1] * 4), png(200, 100) if image is None else image]
        views, data = [], b""
        for part in parts:
            views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(part)})
            data += part + b"\0" * (-len(part) % 4)
        part = {"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 1, "NORMAL": 4, "TANGENT": 3},
                "indices": 2, "material": 0}
        if targets:
            part["targets"] = targets
        doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
               "nodes": [{"name": "Card", "mesh": 0, "extras": {"price": 5}}],
               "materials": [{"name": "Paint", "alphaMode": "BLEND",
                              "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
               "meshes": [{"primitives": [part]}],
               "textures": [{"source": 0}], "images": [{"bufferView": 5, "mimeType": "image/png"}],
               "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                              "min": [0, 0, 0], "max": [1, 1, 0]},
                             {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                             {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
                             {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC4"},
                             {"bufferView": 4, "componentType": 5126, "count": 4, "type": "VEC3"}],
               "bufferViews": views, "buffers": [{"byteLength": len(data)}], **top}
        text = json.dumps(doc).encode()
        text += b" " * (-len(text) % 4)
        path = self.path("card.glb")
        with open(path, "wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON") + text
                    + struct.pack("<I4s", len(data), b"BIN\0") + data)
        return path

    def compress(self, source, **settings):
        reply = self.invoke("3d.texture.compress", {"mesh": source}, settings)
        self.assertIn("result", reply, reply)
        mesh = reply["result"]["outputs"]["mesh"]
        with open(mesh["path"], "rb") as f:
            length = struct.unpack("<12xI4x", f.read(20))[0]
            model, data = json.loads(f.read(length)), f.read()[8:]
        view = model["bufferViews"][model["images"][0]["bufferView"]]
        start = view.get("byteOffset", 0)
        return mesh, model, data[start:start + view["byteLength"]]

    def message(self, source, **settings):
        return self.invoke("3d.texture.compress", {"mesh": source}, settings)["error"]["message"]

    def test_textures_shrink_and_the_model_stays(self):
        source = self.card()
        for fmt, extension in [("webp", "EXT_texture_webp"), ("ktx2", "KHR_texture_basisu"),
                               ("ktx2-detailed", "KHR_texture_basisu")]:
            with self.subTest(format=fmt):
                mesh, model, image = self.compress(source, format=fmt)
                self.assertEqual(model["images"][0]["mimeType"], "image/" + fmt.split("-")[0])
                self.assertIn(extension, model["extensionsRequired"])
                self.assertEqual(image[:4], b"RIFF" if fmt == "webp" else b"\xabKTX")
                self.assertEqual(mesh["props"]["texture_bytes"], len(image))
                self.assertEqual(mesh["props"]["source_texture_bytes"], len(png(200, 100)))
                self.assertLess(len(image), len(png(200, 100)))
                node = model["nodes"][0]
                self.assertEqual((node["name"], node["extras"]), ("Card", {"price": 5}))
                self.assertEqual((model["materials"][0]["name"], model["materials"][0]["alphaMode"]), ("Paint", "BLEND"))
                attributes = model["meshes"][0]["primitives"][0]["attributes"]
                self.assertEqual(set(attributes), {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1"})
                for index in attributes.values():
                    self.assertEqual((model["accessors"][index]["componentType"], model["accessors"][index]["count"]),
                                     (5126, 4))

    def ktx2_size(self, source, **settings):
        return struct.unpack("<2I", self.compress(source, format="ktx2", **settings)[2][20:28])

    def test_max_size_only_makes_textures_smaller(self):
        source = self.card()
        self.assertEqual(self.ktx2_size(source, max_size=100), (100, 52))
        self.assertEqual(self.ktx2_size(source, max_size=1024), (200, 100))
        self.assertEqual(self.ktx2_size(source), (200, 100))

    def test_max_size_is_never_passed(self):
        source = self.card()
        for limit, size in [(4, (4, 4)), (49, (48, 24)), (50, (48, 24)), (199, (196, 100))]:
            with self.subTest(max_size=limit):
                self.assertEqual(self.ktx2_size(source, max_size=limit), size)
                webp = self.compress(source, max_size=limit)[2]
                self.assertEqual(webp[12:16], b"VP8X")      # the size follows, less one pixel
                self.assertEqual(tuple(int.from_bytes(webp[at:at + 3], "little") + 1 for at in (24, 27)), size)
        self.assertEqual(self.ktx2_size(self.card(png(199, 99)), max_size=199), (196, 100))    # would grow to 200
        self.assertIn("4 or more", self.message(source, max_size=3))

    def test_quality_changes_the_size(self):
        source = self.card()
        for fmt in ("webp", "ktx2"):
            low, high = [len(self.compress(source, format=fmt, quality=q)[2]) for q in (1, 100)]
            self.assertLess(low, high, fmt)

    def test_embedded_gltf(self):
        image = "data:image/png;base64," + base64.b64encode(png(64, 64)).decode()
        with open(self.card(), "rb") as f:
            length = struct.unpack("<12xI4x", f.read(20))[0]
            model, data = json.loads(f.read(length)), f.read()[8:]
        model["images"] = [{"uri": image}]
        model["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
        source = self.path("card.gltf", json.dumps(model))
        mesh, model, _ = self.compress(source)
        self.assertEqual(model["images"][0]["mimeType"], "image/webp")
        self.assertEqual(mesh["props"]["source_texture_bytes"], len(png(64, 64)))

    def vertex_data(self, path):
        """{attribute: its numbers}, and the same for each morph target"""
        with open(path, "rb") as f:
            length = struct.unpack("<12xI4x", f.read(20))[0]
            model, data = json.loads(f.read(length)), f.read()[8:]

        def numbers(index):
            accessor = model["accessors"][index]
            view, wide = model["bufferViews"][accessor["bufferView"]], int(accessor["type"][-1])
            start, step = view.get("byteOffset", 0) + accessor.get("byteOffset", 0), view.get("byteStride", wide * 4)
            return [struct.unpack_from(f"<{wide}f", data, start + n * step) for n in range(accessor["count"])]
        part = model["meshes"][0]["primitives"][0]
        return [{name: numbers(index) for name, index in held.items()}
                for held in (part["attributes"], *part.get("targets", []))]

    def test_morphs_keep_every_attribute(self):
        for targets in ([{"POSITION": 4, "TANGENT": 4}], [{"POSITION": 4, "NORMAL": 4, "TANGENT": 0}, {"POSITION": 0}],
                        [{"POSITION": 4, "TEXCOORD_0": 1}]):
            source = self.card(targets=targets)
            before = self.vertex_data(source)
            for fmt in ("webp", "ktx2"):
                with self.subTest(targets=targets, format=fmt):
                    after = self.vertex_data(self.compress(source, format=fmt)[0]["path"])
                    self.assertEqual([set(held) for held in after], [set(held) for held in before])
                    # The corners can change places, but what belongs to one corner has to stay together.
                    corners = [sorted(zip(*(held[name] for held in all_held for name in sorted(held))))
                               for all_held in (before, after)]
                    self.assertEqual(corners[0], corners[1])

    def test_own_vertex_data_is_not_dropped(self):
        with open(self.card(), "rb") as f:
            length = struct.unpack("<12xI4x", f.read(20))[0]
            model, data = json.loads(f.read(length)), f.read()[8:]
        model["meshes"][0]["primitives"][0]["attributes"]["_HEAT"] = 0
        model["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
        message = self.message(self.path("heat.gltf", json.dumps(model)))
        self.assertIn("would be lost: _HEAT", message)
        self.assertNotIn("TANGENT", message)

    def test_shape_compression_keeps_the_new_textures(self):
        mesh, _, image = self.compress(self.card())
        reply = self.invoke("3d.format.compress", {"mesh": mesh["path"]})
        with open(reply["result"]["outputs"]["mesh"]["path"], "rb") as f:
            self.assertIn(image, f.read())

    def test_nothing_is_lost_silently(self):
        self.assertIn("unable to encode", self.message(self.card(b"\x89PNG\r\n\x1a\nbroken")))
        avatar = {"extensions": {"VRMC_vrm": {}}, "extensionsUsed": ["VRMC_vrm"]}
        self.assertIn("VRMC_vrm", self.message(self.card(**avatar)))

    def test_models_that_cannot_get_smaller_explain_why(self):
        self.assertIn("already small", self.message(self.card(png(1, 1))))
        self.assertIn("already has", self.message(self.compress(self.card())[0]["path"], max_size=16))
        self.assertIn("no textures", self.message(self.card(images=[], textures=[], materials=[{}])))
        self.assertIn("GLB", self.message(self.path("a.obj", "v 0 0 0\n")))


class PictureTests(Base):
    def picture(self, data, name="wall.png"):
        path = self.path(name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def compress(self, source, **settings):
        reply = self.invoke("material.convert.ktx2", {"image": source}, settings)
        self.assertIn("result", reply, reply)
        image = reply["result"]["outputs"]["image"]
        with open(image["path"], "rb") as f:
            data = f.read()
        self.assertEqual((data[:12], image["format"]), (b"\xabKTX 20\xbb\r\n\x1a\n", "ktx2"))
        self.assertEqual((image["props"]["bytes"], struct.unpack_from("<2I", data, 20)),
                         (len(data), (image["props"]["width"], image["props"]["height"])))
        return data

    def message(self, source, **settings):
        return self.invoke("material.convert.ktx2", {"image": source}, settings)["error"]["message"]

    def test_each_kind_gets_its_colour_space(self):
        source = self.picture(png(200, 100))
        for kind, transfer in [("color", 2), ("normal", 1), ("data", 1)]:   # KHR_DF_TRANSFER_SRGB, _LINEAR
            for detailed, model in [(False, 163), (True, 166)]:              # KHR_DF_MODEL_ETC1S, _UASTC
                with self.subTest(kind=kind, detailed=detailed):
                    data = self.compress(source, kind=kind, detailed=detailed)
                    descriptor = struct.unpack_from("<I", data, 48)[0]
                    self.assertEqual((data[descriptor + 12], data[descriptor + 14]), (model, transfer))
                    self.assertEqual(struct.unpack_from("<2I", data, 20), (200, 100))
                    self.assertEqual(struct.unpack_from("<I", data, 40)[0], 8)      # smaller copies down to 1 pixel
                    self.assertLess(len(data), len(png(200, 100)))

    def test_size_and_quality(self):
        source = self.picture(png(200, 100))
        for limit, size in [(100, (100, 52)), (50, (48, 24)), (199, (196, 100)), (1024, (200, 100))]:
            for detailed in (False, True):
                with self.subTest(max_size=limit, detailed=detailed):
                    data = self.compress(source, max_size=limit, detailed=detailed)
                    self.assertEqual(struct.unpack_from("<2I", data, 20), size)
        self.assertIn("4 or more", self.message(source, max_size=3))
        self.assertLess(len(self.compress(source, quality=1)), len(self.compress(source, quality=100)))
        self.assertEqual(self.compress(source, detailed=True), self.compress(source, detailed=True))

    def test_data_maps_of_16_bits_are_not_flattened(self):
        def height_map(bits, values):
            row = b"\0" + b"".join(value.to_bytes(bits // 8, "big") for value in values)

            def chunk(kind, data):
                return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            return self.picture(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", len(values), 64, bits, 0, 0, 0, 0))
                                + chunk(b"IDAT", zlib.compress(row * 64)) + chunk(b"IEND", b""))
        ramp, flat = range(256), [0] * 256
        for values in (ramp, flat):
            reply = self.invoke("material.convert.ktx2", {"image": height_map(16, values)}, {"kind": "data"})
            self.assertIn("16 bits per channel", reply["error"]["message"])
            self.assertIn("image.adjust.levels", reply["error"]["message"])
        self.assertNotEqual(self.compress(height_map(8, ramp), kind="data"), self.compress(height_map(8, flat), kind="data"))

    def test_pictures_that_would_go_wrong_explain_why(self):
        for order, mark in [("<", b"II*\0"), (">", b"MM\0*")]:
            exif = b"Exif\0\0" + mark + struct.pack(order + "IHHHIHHI", 8, 1, 0x0112, 3, 1, 6, 0, 0)
            photo = b"\xff\xd8\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + b"\xff\xda"
            self.assertIn("auto-orient", self.message(self.picture(photo, "photo.jpg")))
        self.assertIn("image.format.convert", self.message(self.picture(b"RIFF0000WEBP", "wall.webp")))
        self.assertIn("unable to encode", self.message(self.picture(b"\x89PNG\r\n\x1a\nbroken")))
        self.assertIn("unable to encode", self.message(self.picture(b"\xff\xd8\xff", "cut.jpg")))


if __name__ == "__main__":
    unittest.main()
