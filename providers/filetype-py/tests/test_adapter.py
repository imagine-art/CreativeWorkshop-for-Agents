import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestFiletypePyAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.png = os.path.join(self.tmp.name, "mislabeled.bin")
        with open(self.png, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_signatures_follow_the_outer_document(self):
        for sample, expected in (
            ("<html><body><svg/></body></html>", "html"),
            ('\ufeff{"icon":"<svg/>"}', "json"),
            ('<?xml version="1.0"?><svg/>', "svg"),
            ("x" * 4095 + "☃", "txt"),
        ):
            with open(self.png, "w", encoding="utf-8") as f:
                f.write(sample)
            self.assertEqual(adapter._probe_file_type(self.png)["extension"], expected)

    def probe(self, data):
        with open(self.png, "wb") as f:
            f.write(data)
        info = adapter._probe_file_type(self.png)
        return info["extension"], info["category"]

    def test_sentences_are_not_mistaken_for_binary_files(self):
        for text in (b"BMW is a car brand", b"A file starts with %PDF-1.7", b"glTF is a format", b"MZ is a prefix", b"ID3 tags explained", b"GIF is a format", b"FWS notes",
                     b"BZh is short for bzip"):
            self.assertEqual(self.probe(text), ("txt", "text"), text)
        self.assertEqual(self.probe(b"BM" + (58).to_bytes(4, "little") + bytes(4) + b"\x36\0\0\0\x28" + bytes(43))[0], "bmp")
        self.assertEqual(self.probe(b"ID3\x03\0\0\0\0\0\x0a" + bytes(20))[0], "mp3")
        self.assertEqual(self.probe(b"GIF89a\1\0\1\0\x80\0\0" + b"\xff" * 6 + b",\0\0\0\0\1\0\1\0\0\2\2D\1\0;")[0], "gif")
        for text, extension in ((b"%PDF-1.7\n% plain", "pdf"), (b"%!PS-Adobe-3.0", "ps"), (b"{\\rtf1 hi}", "rtf")):
            self.assertEqual(self.probe(text)[0], extension)

    def test_text_in_other_encodings_is_still_text(self):
        for encoding in ("utf-16", "cp1252"):
            self.assertEqual(self.probe("caf\u00e9 au lait, s'il vous pla\u00eet".encode(encoding)), ("txt", "text"), encoding)
        self.assertEqual(self.probe('{"name": "caf\u00e9"}'.encode("utf-16")), ("json", "data"))
        self.assertEqual(self.probe(b"\xff\xfe" + bytes(40))[1], "binary")
        self.assertEqual(self.probe(bytes(range(128, 256)) * 4)[1], "binary")

    def test_webvtt_requires_a_header_not_just_a_prefix(self):
        for header in (b"WEBVTT", b"WEBVTT\tEnglish", b"WEBVTT Captions"):
            for newline in (b"\n", b"\r\n", b"\r"):
                self.assertEqual(self.probe(header + newline + newline), ("vtt", "subtitle"))
        self.assertEqual(self.probe(b"\xef\xbb\xbfWEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHi"), ("vtt", "subtitle"))
        for text in (b" WEBVTT", b"\nWEBVTT", "WEBVTT".encode("utf-16"), b"WebVTT notes", b"WEBVTT-file", b"WEBVTT2", b"WEBVTT --> invalid"):
            self.assertEqual(self.probe(text), ("txt", "text"))

    def test_subtitles_are_recognised(self):
        self.assertEqual(self.probe(b"\xef\xbb\xbf1\r\n00:00:01,000 --> 00:00:02,000\r\nHi\r\n"), ("srt", "subtitle"))
        self.assertEqual(self.probe(b"[Script Info]\nTitle: x\n"), ("ass", "subtitle"))
        self.assertEqual(self.probe(b"WEBVTT\n\n00:01.000 --> 00:02.000\nHi\n"), ("vtt", "subtitle"))
        self.assertEqual(self.probe(b"1\n12:30 lunch --> cafe\n"), ("txt", "text"))

    def test_svg_is_found_after_comments_and_declarations(self):
        for start in ("<!-- <b>made</b> by hand -->", '<!DOCTYPE svg [<!ENTITY a "<b>">]>', "<!-- " + "x" * 9000 + " -->"):
            for name in ("svg", "svg:svg"):
                svg = f'<?xml version="1.0"?>\n{start}\n<{name} xmlns:svg="http://www.w3.org/2000/svg"/>'
                self.assertEqual(self.probe(svg.encode()), ("svg", "vector"), (start[:20], name))
        self.assertEqual(self.probe(b'<?xml version="1.0"?><!-- <svg/> --><feed/>'), ("xml", "data"))

    def test_newer_containers_are_recognised(self):
        for brand, expected in ((b"iso5", ("mp4", "video")), (b"iso6", ("mp4", "video")), (b"dash", ("mp4", "video")),
                                (b"heix", ("heic", "image")), (b"avif", ("avif", "image")), (b"M4A ", ("m4a", "audio"))):
            self.assertEqual(self.probe(b"\0\0\0\x14ftyp" + brand + bytes(4) + brand + bytes(40)), expected, brand)
        self.assertEqual(self.probe(b"glTF\2\0\0\0" + bytes(40)), ("glb", "model"))
        self.assertEqual(self.probe(b"\xff\x0a" + bytes(40)), ("jxl", "image"))
        self.assertEqual(self.probe(b"\n\n%PDF-1.4\n\xe2\xe3\0")[0], "pdf")

    def test_sound_is_told_from_video_in_the_same_container(self):
        def ogg(*heads):
            pages = [b"OggS\0\2" + bytes(20) + bytes([1, len(head)]) + head for head in heads]
            return b"".join(pages) + b"OggS\0\0" + bytes(21)

        vorbis, opus, theora = b"\1vorbis" + bytes(23), b"OpusHead" + bytes(11), b"\x80theora" + bytes(35)
        skeleton = b"fishead\0" + bytes(56)
        for heads, expected in (((vorbis,), ("ogg", "audio")), ((opus,), ("opus", "audio")),
                                ((skeleton, theora, vorbis), ("ogv", "video")), ((opus, theora), ("ogv", "video"))):
            self.assertEqual(self.probe(ogg(*heads)), expected, heads)

        def element(name, data, live=False):
            size = b"\x01" + b"\xff" * 7 if live else bytes([128 + len(data)]) if len(data) < 127 else (
                len(data) | 1 << 56).to_bytes(8, "big")
            return bytes.fromhex(name) + size + data

        def matroska(kind, *tracks, live=False, before=0):
            entries = b"".join(element("ae", element("d7", b"\1") + element("83", bytes([track]))) for track in tracks)
            return element("1a45dfa3", element("4282", kind)) + element(
                "18538067", element("ec", bytes(before)) + element("1654ae6b", entries) + element("1f43b675", bytes(9)), live)

        for kind, tracks, expected in ((b"matroska", (1, 2), ("mkv", "video")), (b"matroska", (2,), ("mka", "audio")),
                                       (b"webm", (1, 2), ("webm", "video")), (b"webm", (2,), ("webm", "audio"))):
            for more in ({}, {"live": True}, {"before": 100000}):      # the tracks can come after the first bytes read
                self.assertEqual(self.probe(matroska(kind, *tracks, **more)), expected, (kind, tracks, more))

        def asf(*streams):
            properties = b"".join(bytes.fromhex("9107dcb7b7a9cf118ee600c00c205365") + (40).to_bytes(8, "little")
                                  + bytes.fromhex(stream) for stream in streams)
            return bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c") + (30 + len(properties)).to_bytes(8, "little") \
                + len(streams).to_bytes(4, "little") + b"\1\2" + properties

        sound, picture = "409e69f84d5bcf11a8fd00805f5c442b", "c0ef19bc4d5bcf11a8fd00805f5c442b"
        self.assertEqual(self.probe(asf(sound)), ("wma", "audio"))
        self.assertEqual(self.probe(asf(sound, picture)), ("wmv", "video"))

        def box(name, data):
            return (8 + len(data)).to_bytes(4, "big") + name + data

        def mp4(brand, *tracks):
            handlers = [box(b"trak", box(b"mdia", box(b"hdlr", bytes(8) + track + bytes(12)))) for track in tracks]
            return box(b"ftyp", brand + bytes(4) + b"isom") + box(b"mdat", bytes(99999)) + box(b"moov", b"".join(handlers))

        for brand, tracks, expected in ((b"isom", (b"vide", b"soun"), ("mp4", "video")), (b"isom", (b"soun",), ("m4a", "audio")),
                                        (b"3gp4", (b"vide",), ("3gp", "video")), (b"M4V ", (b"vide",), ("m4v", "video")),
                                        (b"M4A ", (b"soun",), ("m4a", "audio")), (b"M4B ", (b"soun",), ("m4b", "audio")),
                                        (b"qt  ", (b"soun",), ("mov", "audio")), (b"qt  ", (b"vide", b"soun"), ("mov", "video")),
                                        (b"3gp4", (b"soun",), ("3gp", "audio")), (b"3g2a", (b"soun",), ("3g2", "audio"))):
            self.assertEqual(self.probe(mp4(brand, *tracks)), expected, (brand, tracks))

    def test_damaged_containers_keep_the_name_of_their_first_bytes(self):
        for data, extension in ((b"OggS\0\2" + bytes(20) + b"\xff", "ogg"),
                                (bytes.fromhex("1a45dfa3") + b"\x9f\x42\x82\x88matroska\x18\x53\x80\x67\x10", "mkv"),
                                (bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c") + b"\xff" * 30, "wmv"),
                                (b"PK\3\4" + bytes(60), "zip"), (b"II*\0\xff\xff\xff\x7f" + bytes(20), "tif")):
            self.assertEqual(self.probe(data)[0], extension)

    def test_zip_documents_are_found_in_any_order(self):
        for part, extension in (("word/document.xml", "docx"), ("xl/workbook.xml", "xlsx"),
                                ("ppt/presentation.xml", "pptx"), ("3D/3dmodel.model", "3mf"), ("notes.txt", "zip")):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                for name in ("_rels/.rels", "docProps/app.xml", part, "[Content_Types].xml"):
                    archive.writestr(name, "x")
            self.assertEqual(self.probe(data.getvalue())[0], extension)

    def test_more_pictures_sounds_and_videos(self):
        frame = b"\x0b\x77\0\0\0\x40" + bytes(122)        # 32 kbit/s at 48 kHz
        packet = b"\x47\x40\0\x10" + bytes(184)
        for data, expected in (
                (b"v/1\x01\2\0\0\0" + bytes(30), ("exr", "image")), (b"qoif" + bytes(30), ("qoi", "image")),
                (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n" + bytes(4), ("hdr", "image")),
                (b"P6\n# a note\n2 1\n255\n" + bytes(6), ("ppm", "image")), (b"P5 2 1 255\n\0\xff", ("pgm", "image")),
                (bytes(18) + b"\xff" * 30 + bytes(8) + b"TRUEVISION-XFILE.\0", ("tga", "image")),
                (b"II*\0\x08\0\0\0\1\0" + (50706).to_bytes(2, "little") + bytes(14), ("dng", "image")),
                (b".snd" + bytes(40), ("au", "audio")), (b"caff" + bytes(40), ("caf", "audio")), (frame * 3, ("ac3", "audio")),
                (packet * 5, ("ts", "video")), ((bytes(4) + packet) * 5, ("m2ts", "video")),
                (bytes.fromhex("060e2b34020501010d010201010204000000"), ("mxf", "video")),
                (bytes(36) + b"acsp" + bytes(88), ("icc", "data")),
                (b"\x0b\x77" + bytes(range(200)), ("bin", "binary")), (b"G" + bytes(600), ("bin", "binary"))):
            self.assertEqual(self.probe(data), expected)

    def test_pictures_written_as_numbers_are_told_from_text(self):
        for data, expected in (
                (b"P3\n1 1\n255\n255 0 0\n", ("ppm", "image")), (b"P2\n# a note, 1 of 2\n2 1\n15\n0 15\n", ("pgm", "image")),
                (b"P1\n3 2\n101\n010\n", ("pbm", "image")), (b"P1 3 1 1 0 1", ("pbm", "image")),
                (b"P3 200 200 255\n" + b"10 20 30\n" * 40000, ("ppm", "image")),        # longer than what is read at first
                (b"P1 is the most urgent of the three.\n", ("txt", "text")), (b"P2 10 20 is the next step\n", ("txt", "text")),
                (b"P3 1 1 255 255 0\n", ("txt", "text")), (b"P1 2 1\n1 7\n", ("txt", "text")),
                (b"P2 1 2 3 4 5", ("txt", "text")), (b"P2 1 2 3 3 0", ("pgm", "image")),          # none above the maximum
                (b"P2 1 1 70000 5", ("txt", "text")),
                (b"P2\n", ("txt", "text")), (b"P3 0 0 255\n", ("txt", "text"))):
            self.assertEqual(self.probe(data), expected, data[:40])

    def test_checksums_are_compared_with_the_right_algorithm(self):
        with open(self.png, "rb") as f:
            data = f.read()
        for name in ("sha512", "sha256", "sha1", "md5"):
            digest = hashlib.new(name, data).hexdigest()
            for expected in (digest, f" {digest.upper()}\n", f"{name}:{digest}", f"{digest} *cafe1234.zip",
                             f"{name.upper()} (photo.png) = {digest}"):
                for algorithm in ("all", "sha256", "crc32"):
                    result = adapter._checksums(self.png, algorithm, expected)
                    self.assertEqual((result["verified"], result["matched_algorithm"]), (True, name), (algorithm, expected))
            self.assertFalse(adapter._checksums(self.png, "all", digest[:-1] + ("0" if digest[-1] != "0" else "1"))["verified"])
        self.assertFalse(adapter._checksums(self.png, "all", "not a checksum")["verified"])
        self.assertEqual(list(adapter._checksums(self.png, "md5", "")["checksums"]), ["md5"])

    def test_filename_is_not_a_checksum(self):
        with open(self.png, "rb") as f:
            name = hashlib.sha256(f.read()).hexdigest() + ".png"
        for line in (f"{'0' * 32} *{name}", f"MD5 ({name}) = {'0' * 32}"):
            self.assertFalse(adapter._checksums(self.png, "all", line)["verified"])

    def test_probe_and_checksum(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "media.probe.file-type@1",
            "inputs": {"file": {"path": self.png, "format": "bin"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["info"]["path"], encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual(info["extension"], "png")
        self.assertEqual(info["mime"], "image/png")

        with open(self.png, "rb") as f:
            want_sha = hashlib.sha256(f.read()).hexdigest()
        r2 = adapter.invoke({
            "capability": "media.hash.checksum@1",
            "inputs": {"file": {"path": self.png, "format": "bin"}},
            "settings": {"algorithm": "all", "expected": want_sha},
            "output_dir": out_dir,
        })
        with open(r2["outputs"]["checksums"]["path"], encoding="utf-8") as f:
            ck = json.load(f)
        self.assertTrue(ck["verified"])
        self.assertEqual(ck["matched_algorithm"], "sha256")


if __name__ == "__main__":
    unittest.main()
