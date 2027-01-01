import base64
import io
import itertools
import json
import os
import struct
import sys
import tempfile
import unittest
import wave
import zlib
from pathlib import Path
from unittest import mock

import av
import fitz
import piexif
import mutagen
from mutagen.aiff import AIFFFile
from mutagen.apev2 import APEv2
from mutagen.flac import FLAC, Picture
from mutagen.wave import RiffFile
from PIL import ExifTags, Image, ImageCms, JpegImagePlugin, PngImagePlugin, TiffImagePlugin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestPiexifAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jpg = os.path.join(self.tmp.name, "photo.jpg")
        Image.new("RGB", (64, 48), (120, 80, 40)).save(self.jpg, format="JPEG")

    def tearDown(self):
        self.tmp.cleanup()

    def test_phone_photos_with_a_second_picture(self):
        """The second picture can say where it was taken too, so stripping must not leave it behind."""
        def place(name):
            exif = Image.Exif()
            exif[271] = name
            exif.get_ifd(ExifTags.IFD.GPSInfo)[29] = name
            return exif

        path = os.path.join(self.tmp.name, "phone.jpg")
        photo = Image.radial_gradient("L").convert("RGB")
        second = Image.new("RGB", (64, 64), "lime")
        second.encoderinfo = {"exif": place("SecondPlace")}
        photo.save(path, "MPO", save_all=True, append_images=[second], exif=place("FirstPlace"), quality=95)
        with open(path, "rb") as f:
            data = f.read()
        self.assertIn(b"FirstPlace", data)
        self.assertIn(b"SecondPlace", data)

        out, _, _ = adapter._strip_metadata(path, self.tmp.name, True, True)
        with open(out, "rb") as f:
            clean = f.read()
        self.assertNotIn(b"Place", clean)
        with Image.open(path) as before, Image.open(out) as after:
            self.assertEqual((after.format, after.size, getattr(after, "n_frames", 1)), ("JPEG", before.size, 1))
            self.assertEqual(after.quantization, before.quantization)       # as good as it was
            self.assertEqual(JpegImagePlugin.get_sampling(after), JpegImagePlugin.get_sampling(before))

        out, _, _ = adapter._write_metadata(path, self.tmp.name, {"title": "Harbour"})
        with Image.open(path) as before, Image.open(out) as after:
            self.assertEqual(after.getexif()[piexif.ImageIFD.DocumentName], "Harbour")
            self.assertEqual(after.getexif()[271], "FirstPlace")
            self.assertEqual(after.tobytes(), before.tobytes())
            self.assertEqual(after.n_frames, 2)                             # editing a title keeps all pictures
            before.seek(1)
            after.seek(1)
            self.assertEqual(after.tobytes(), before.tobytes())

    def test_the_two_views_of_a_stereo_photo_are_not_reduced_to_one(self):
        path = os.path.join(self.tmp.name, "stereo.jpg")
        view = Image.radial_gradient("L").convert("RGB")
        view.save(path, "MPO", save_all=True, append_images=[Image.new("RGB", view.size, "lime")])
        with self.assertRaisesRegex(ValueError, "single-frame"):
            adapter._strip_metadata(path, self.tmp.name, True, True)
        out, _, _ = adapter._write_metadata(path, self.tmp.name, {"title": "Both views"})
        with Image.open(out) as made:
            self.assertEqual((made.format, made.n_frames), ("MPO", 2))
            made.seek(1)
            self.assertGreater(made.convert("RGB").getpixel((9, 9))[1], 240)

        # Some programs cut the second picture off and leave the note about it.
        with Image.open(path) as image, open(path, "rb") as f:
            image.seek(1)
            cut = f.read(image.offset)
        with open(path, "wb") as f:
            f.write(cut)
        out, _, _ = adapter._strip_metadata(path, self.tmp.name, True, True)
        with Image.open(out) as made:
            self.assertEqual(made.size, view.size)

    def test_a_title_keeps_the_table_of_pictures_right(self):
        """Every entry of the table has to point at one whole JPEG, wherever the old EXIF block was."""
        exif = piexif.dump({"0th": {piexif.ImageIFD.Make: "Phone"}})
        block = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
        plain = []
        for colour in ("red", "lime", "blue"):
            data = io.BytesIO()
            Image.new("RGB", (32, 32), colour).save(data, "JPEG")
            plain.append(data.getvalue())

        def table(order, sizes, offsets):
            entries = b"".join(struct.pack(order + "IIIHH", 0, size, at, 0, 0) for size, at in zip(sizes, offsets))
            fields = struct.pack(order + "HHI4s", 0xB000, 7, 4, b"0100") + struct.pack(
                order + "HHII", 0xB001, 4, 1, 3) + struct.pack(order + "HHII", 0xB002, 7, 48, 50)
            body = (b"MPF\0" + {"<": b"II*\0", ">": b"MM\0*"}[order] + struct.pack(order + "IH", 8, 3) + fields
                    + bytes(4) + entries)
            return b"\xff\xe2" + (len(body) + 2).to_bytes(2, "big") + body

        def pictures(data):
            at = data.index(b"MPF\0") + 4
            order = "<" if data[at:at + 2] == b"II" else ">"
            for n in range(3):
                size, offset = struct.unpack_from(order + "II", data, at + 50 + 16 * n + 4)
                yield data[at + offset:at + offset + size] if offset else data[:size]

        # The same EXIF block stands in all three pictures, as with the two views of a 3D photo.
        later = [picture[:20] + block + picture[20:] for picture in plain[1:]]
        for order in "<>":
            for name, layout in {"usual": "exif, table", "turned": "table, exif", "none": "table"}.items():
                with self.subTest(name, order=order):
                    room = len(table(order, (0,) * 3, (0,) * 3))
                    first = len(plain[0]) + room + (len(block) if "exif" in layout else 0)
                    start = 20 + (len(block) if layout.startswith("exif") else 0) + 8
                    where = [0, first - start, first + len(later[0]) - start]
                    parts = {"exif": block, "table": table(order, (first, *map(len, later)), where)}
                    data = plain[0][:20] + b"".join(parts[p] for p in layout.split(", ")) + plain[0][20:] + b"".join(later)
                    self.assertEqual(list(pictures(data))[1:], later)       # the test file itself is right
                    path = os.path.join(self.tmp.name, "three.jpg")
                    with open(path, "wb") as f:
                        f.write(data)
                    for title in ("Harbour at night", "H"):                 # longer, then shorter
                        out, _, _ = adapter._write_metadata(path, self.tmp.name, {"title": title})
                        with open(out, "rb") as f:
                            made = f.read()
                        found = list(pictures(made))
                        self.assertEqual(found[1:], later)
                        self.assertEqual((found[0][:2], found[0][-2:]), (b"\xff\xd8", b"\xff\xd9"))
                        self.assertEqual(b"".join(found), made)
                        self.assertEqual(found[0].count(b"Exif\0\0"), 1)
                        with Image.open(out) as image:
                            self.assertEqual(image.getexif()[piexif.ImageIFD.DocumentName], title)
                            self.assertEqual(image.getexif().get(271), "Phone" if "exif" in layout else None)
                        os.replace(out, path)

    def test_mp4_properties_follow_the_tracks(self):
        clip = Path(__file__).resolve().parents[3] / "conformance" / "fixtures" / "video" / "clip.mp4"
        meta = adapter._read_metadata(str(clip))
        self.assertEqual(meta["kind"], "video")
        self.assertEqual((meta["width"], meta["height"]), (160, 120))
        self.assertEqual(meta["sample_rate"], 16000)
        self.assertAlmostEqual(meta["duration_sec"], 2.0, places=1)

        # Remux each track alone to keep the same extension without re-encoding.
        for kind in ("audio", "video"):
            with self.subTest(kind=kind):
                path = os.path.join(self.tmp.name, kind + ".mp4")
                with av.open(str(clip)) as src, av.open(path, "w") as dst:
                    stream = next(s for s in src.streams if s.type == kind)
                    output = dst.add_stream_from_template(stream)
                    for packet in src.demux(stream):
                        if packet.dts is not None:
                            packet.stream = output
                            dst.mux(packet)
                meta = adapter._read_metadata(path)
                self.assertEqual(meta["kind"], kind)
                self.assertEqual("width" in meta, kind == "video")
                self.assertEqual("sample_rate" in meta, kind == "audio")

    def test_flv_with_mp3_audio_reports_the_codec(self):
        # FLV discovers its streams during probing. The decoder may be named mp3float.
        path = os.path.join(self.tmp.name, "audio.flv")
        with av.open(path, "w") as dst:
            stream = dst.add_stream("mp3", rate=44100)
            frame = av.AudioFrame(format="s16", layout="mono", samples=4608)
            frame.sample_rate = 44100
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            dst.mux(stream.encode(frame))
            dst.mux(stream.encode(None))
        meta = adapter._read_metadata(path)
        self.assertEqual((meta["kind"], meta["audio_codec"], meta["sample_rate"]), ("audio", "mp3", 44100))

    def test_title_edits_preserve_jpeg_and_webp_pixels_and_profile(self):
        image = Image.frombytes("RGB", (16, 16), bytes(range(256)) * 3)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = Image.Exif()
        exif[ExifTags.Base.DocumentName] = "Original"
        for ext in ("jpg", "webp"):
            with self.subTest(ext=ext):
                src = os.path.join(self.tmp.name, f"source.{ext}")
                image.save(src, quality=95, exif=exif, icc_profile=profile, dpi=(300, 240))
                tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Revised"})
                with Image.open(src) as original, Image.open(tagged) as result:
                    self.assertEqual(result.getexif()[ExifTags.Base.DocumentName], "Revised")
                    self.assertEqual(result.tobytes(), original.tobytes())
                    self.assertEqual(result.info.get("icc_profile"), profile)
                    if ext == "jpg":
                        self.assertEqual(result.info["dpi"], (300, 240))

    def test_strip_keeps_jpeg_quality_and_lossless_webp_pixels(self):
        image = Image.effect_noise((64, 64), 60).convert("RGB")
        jpg = os.path.join(self.tmp.name, "fine.jpg")
        webp = os.path.join(self.tmp.name, "exact.webp")
        image.save(jpg, quality=97, subsampling=0)
        image.save(webp, lossless=True)
        for src in (jpg, webp):
            with self.subTest(src=src):
                stripped, _, _ = adapter._strip_metadata(src, self.tmp.name, True, True)
                with Image.open(src) as original, Image.open(stripped) as result:
                    if src == jpg:
                        self.assertEqual(result.quantization, original.quantization)
                    else:
                        self.assertEqual(result.tobytes(), original.tobytes())

    def test_cmyk_jpeg_replaces_existing_exif(self):
        src = os.path.join(self.tmp.name, "print.jpeg")
        exif = Image.Exif()
        exif[ExifTags.Base.DocumentName] = "Original"
        Image.new("CMYK", (16, 16)).save(src, exif=exif)
        tagged, _, props = adapter._write_metadata(src, self.tmp.name, {"title": "Revised"})
        with Image.open(tagged) as result:
            self.assertEqual(result.mode, "CMYK")
            self.assertEqual(props["mode"], result.mode)
            self.assertEqual(sum(data.startswith(b"Exif\0\0") for _, data in result.applist), 1)
            self.assertEqual(result.getexif()[ExifTags.Base.DocumentName], "Revised")

    def test_write_keeps_unusual_exif(self):
        # Make, Orientation, an old Artist, then SceneType stored as BYTE (real cameras do this) and a private tag
        for order, magic in (("<", b"II*\0"), (">", b"MM\0*")):
            def entry(tag, kind, count, value):
                return struct.pack(order + "HHI", tag, kind, count) + value.ljust(4, b"\0")

            def long(value):
                return struct.pack(order + "I", value)

            main = [entry(0x10F, 129, 4, b"\xc3\xa9a\0"), entry(0x112, 3, 1, struct.pack(order + "H", 6)),
                    entry(0x13B, 2, 10, long(62)), entry(0x8769, 4, 1, long(72))]
            photo = [entry(0x9999, 2, 3, b"{}\0"), entry(0xA301, 1, 1, b"\1")]
            exif = (b"Exif\0\0" + magic + long(8) + struct.pack(order + "H", 4) + b"".join(main) + bytes(4)
                    + b"Old Name.\0" + struct.pack(order + "H", 2) + b"".join(photo) + bytes(4))
            for ext in ("jpg", "webp"):
                with self.subTest(order=order, ext=ext):
                    src = os.path.join(self.tmp.name, f"phone.{ext}")
                    Image.new("RGB", (8, 4), "red").save(src, exif=exif)
                    out, _, _ = adapter._write_metadata(src, self.tmp.name, {"author": "Dana Lee", "title": "A"})
                    with Image.open(src) as before, Image.open(out) as after:
                        self.assertEqual(before.getexif().get_ifd(0x8769)[0xA301], after.getexif().get_ifd(0x8769)[0xA301])
                        self.assertEqual(after.getexif().get_ifd(0x8769)[0x9999], "{}")
                        self.assertEqual({**before.getexif(), 0x13B: "Dana Lee", 0x10D: "A", 0x8769: 72},
                                         {**after.getexif(), 0x8769: 72})
                    with open(out, "rb") as f:
                        self.assertNotIn(b"Old Name", f.read())

    def test_short_replaced_text_does_not_remain_in_the_old_directory(self):
        for order, magic in (("<", b"II*\0"), (">", b"MM\0*")):
            data = magic + struct.pack(order + "IHHHI4sI", 8, 1, 0x13B, 2, 4, b"Mae\0", 0)
            tagged = adapter._exif_with_tags(data, {0x13B: "Dana"})
            self.assertNotIn(b"Mae", tagged)
            self.assertEqual(piexif.load(tagged)["0th"][0x13B], b"Dana")

    def test_write_does_not_erase_text_also_used_by_another_tag(self):
        # Two fields legitimately refer to the same text.
        data = (b"II*\0" + struct.pack("<IH", 8, 2) + struct.pack("<HHII", 0x10D, 2, 6, 38)
                + struct.pack("<HHII", 0x13B, 2, 6, 38) + bytes(4) + b"Alice\0")
        tags = piexif.load(adapter._exif_with_tags(data, {0x13B: "Dana"}))["0th"]
        self.assertEqual((tags[0x10D], tags[0x13B]), (b"Alice", b"Dana"))

    def test_write_refuses_unreadable_exif_instead_of_discarding_it(self):
        for data in (b"Exif\0\0II*\0\x08", b"II*\0" + struct.pack("<IH", 8, 1) +
                     struct.pack("<HHII", 0x13B, 2, 8, 2) + bytes(4)):
            with self.assertRaisesRegex(ValueError, "EXIF"):
                adapter._exif_with_tags(data, {0x13B: "Dana"})

    def test_edit_never_blanks_a_tiff_strip(self):
        src = os.path.join(self.tmp.name, "strip.tif")
        image = Image.new("L", (8, 2), 70)
        image.save(src, tiffinfo={0x13B: "Old Name"})
        with Image.open(src) as im:
            strip = im.tag_v2[273][0]
        with open(src, "rb") as f:
            data = bytearray(f.read())
        artist = data.index(struct.pack("<HHI", 0x13B, 2, 9))
        struct.pack_into("<I", data, artist + 8, strip)
        with open(src, "wb") as f:
            f.write(data)
        out, _, _ = adapter._write_metadata(src, self.tmp.name, {"author": "Lee"})
        with Image.open(out) as result:
            self.assertEqual(result.tobytes(), image.tobytes())
            self.assertEqual(result.tag_v2[0x13B], "Lee")

    def test_tiff_write_keeps_camera_details_and_pixels(self):
        src = os.path.join(self.tmp.name, "scan.tif")
        exif = Image.Exif()
        exif[0x112] = 6
        exif.get_ifd(0x8769)[0x9003] = "2024:01:02 03:04:05"
        exif.load(exif.tobytes())  # Pillow writes this part to a TIFF only when it was read from a file
        Image.effect_noise((32, 16), 90).convert("RGB").save(src, exif=exif, dpi=(300, 300))
        out, _, props = adapter._write_metadata(src, self.tmp.name, {"author": "Dana", "title": "Scan"})
        with Image.open(src) as before, Image.open(out) as after:
            self.assertEqual({**before.tag_v2, 0x13B: "Dana", 0x10D: "Scan"}, dict(after.tag_v2))
            self.assertEqual(dict(after.getexif().get_ifd(0x8769)), {0x9003: "2024:01:02 03:04:05"})
            self.assertEqual(before.tobytes(), after.tobytes())
            self.assertEqual((props["width"], props["height"]), (16, 32))

    def test_full_jpeg_metadata_is_reported(self):
        exif = piexif.dump({"Exif": {piexif.ExifIFD.MakerNote: bytes(65400)}})
        Image.new("RGB", (8, 8)).save(self.jpg, exif=exif)
        with self.assertRaisesRegex(ValueError, "fills the space a JPEG allows"):
            adapter._write_metadata(self.jpg, self.tmp.name, {"author": "Dana " * 60})

    def test_read_reports_tiff_title_and_author(self):
        src = os.path.join(self.tmp.name, "scan.tiff")
        Image.new("RGB", (8, 8)).save(src)
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Scan", "author": "Alice"})
        tags = adapter._read_metadata(tagged)["tags"]["exif"]
        self.assertEqual((tags["0th.DocumentName"], tags["0th.Artist"]), ("Scan", "Alice"))
        self.assertNotIn("0th.StripOffsets", tags)

    def test_png_edits_keep_palette_transparency_and_unrelated_text(self):
        src = os.path.join(self.tmp.name, "indexed.png")
        im = Image.new("P", (2, 1))
        im.putpalette([255, 0, 0, 0, 255, 0])
        im.putpixel((1, 0), 1)
        tags = PngImagePlugin.PngInfo()
        tags.add_text("Author", "Alice")
        im.save(src, transparency=1, pnginfo=tags)
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Test"})
        with Image.open(tagged) as result:
            self.assertEqual(result.text, {"Author": "Alice", "Title": "Test"})
        for orient in (True, False):
            stripped, _, _ = adapter._strip_metadata(tagged, self.tmp.name, True, orient)
            with Image.open(stripped) as result, Image.open(src) as original:
                self.assertEqual(result.text, {})
                self.assertEqual(result.convert("RGBA").tobytes(), original.convert("RGBA").tobytes())

    def test_png_edits_keep_exif_and_resolution(self):
        src = os.path.join(self.tmp.name, "rotated.png")
        exif = Image.Exif()
        exif[0x112] = 6
        exif.get_ifd(0x8769)[0x9003] = "2024:01:02 03:04:05"
        Image.new("RGB", (8, 4), "red").save(src, exif=exif, dpi=(300, 300))
        out, _, _ = adapter._write_metadata(src, self.tmp.name, {"author": "Dana"})
        with Image.open(src) as before, Image.open(out) as after:
            before.load(), after.load()
            self.assertEqual(after.info["exif"], before.info["exif"])
            self.assertEqual(after.info["dpi"], before.info["dpi"])
            self.assertEqual(after.text["Author"], "Dana")

    def test_metadata_edits_cannot_silently_drop_frames_or_pass_through(self):
        path = os.path.join(self.tmp.name, "animated.png")
        Image.new("RGB", (2, 2)).save(path, save_all=True, append_images=[Image.new("RGB", (2, 2), "red")])
        for src in (path, os.path.join(self.tmp.name, "unknown.bin")):
            if src != path:
                with open(src, "wb") as f:
                    f.write(b"private")
            with self.assertRaises(ValueError):
                adapter._strip_metadata(src, self.tmp.name, True, True)
            with self.assertRaises(ValueError):
                adapter._write_metadata(src, self.tmp.name, {"author": "Alice"})

    def test_wave_tags_round_trip(self):
        src = os.path.join(self.tmp.name, "clip.wav")
        with wave.open(src, "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", ""))
            f.writeframes(bytes(range(256)))
        with open(src, "r+b") as f:
            riff = RiffFile(f)
            riff.insert_chunk("LIST", b"adtl")
            f.seek(0)
            original = f.read()
            riff.insert_chunk("LIST", b"INFO").insert_chunk("IART", b"Alice\0")
            riff.insert_chunk("LIST", b"INFO").insert_chunk("INAM", b"Private\0")
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Music", "description": "Test"})
        self.assertCountEqual(adapter._read_metadata(tagged)["tags"].values(), ["Alice", "Music", "Test"])
        stripped, _, _ = adapter._strip_metadata(tagged, self.tmp.name, True, True)
        self.assertEqual(adapter._read_metadata(stripped)["tags"], {})
        with open(stripped, "rb") as f:
            self.assertEqual(f.read(), original)

    def song(self, name, **tags):
        """A tenth of a second of sound that FFmpeg wrote, so it has the tags most programs write."""
        path = os.path.join(self.tmp.name, name)
        codecs = {"wav": "pcm_s16le", "aiff": "pcm_s16be", "flac": "flac", "ogg": "libvorbis", "opus": "libopus", "m4a": "aac"}
        with av.open(path, "w") as file:
            sound = file.add_stream(codecs[name.rsplit(".")[-1]], rate=48000)
            file.metadata.update(tags)
            frame = av.AudioFrame(format="s16", layout="mono", samples=4800)
            frame.planes[0].update(bytes(range(250)) * 38 + bytes(100))
            frame.sample_rate = 48000
            for part in (frame, None):
                file.mux(sound.encode(part))
        return path

    def sound(self, path):
        with av.open(path, metadata_errors="replace") as file:
            return b"".join(bytes(frame.planes[0]) for frame in file.decode(audio=0))

    def write(self, path, **settings):
        tagged, _, _ = adapter._write_metadata(path, self.tmp.name, settings)
        self.assertEqual(self.sound(tagged), self.sound(path))
        return tagged

    def test_a_new_author_of_a_wav_keeps_the_other_tags(self):
        path = self.song("song.wav", title="Song", artist="Zoe", album="Best of", date="2020", genre="Jazz", track="3",
                         comment="Live", copyright="Zoe Ltd")
        with open(path, "r+b") as f:
            info = next(chunk for chunk in RiffFile(f).root.subchunks() if chunk.id == "LIST")
            info.insert_chunk("IENG", b"Sam\0")
            info.insert_chunk("IXYZ", b"Else\0")
        tagged = self.write(path, author="Zo\xeb B")
        self.assertEqual({k: v for k, v in adapter._read_metadata(tagged)["tags"].items() if k != "TSSE"},
                         {"TIT2": "Song", "TPE1": "Zo\xeb B", "TALB": "Best of", "TDRC": "2020", "TCON": "Jazz", "TRCK": "3",
                          "COMM::XXX": "Live", "TCOP": "Zoe Ltd", "TXXX:engineer": "Sam", "TXXX:IXYZ": "Else"})
        with open(tagged, "rb") as f:                # the tags of the WAV itself say the same
            data = f.read()
            info = {chunk.id: chunk.read() for part in RiffFile(f).root.subchunks() if part.id == "LIST"
                    for chunk in part.subchunks()}
        self.assertEqual(struct.unpack("<I", data[4:8])[0] + 8, len(data))
        self.assertEqual((info["IART"], info["INAM"], info["IENG"]), ("Zo\xeb B\0".encode(), b"Song\0", b"Sam\0"))

        again = os.path.join(self.tmp.name, "again.wav")
        os.replace(tagged, again)                    # now there is an ID3 tag already
        tagged = self.write(again, title="Other", description="Studio")
        tags = adapter._read_metadata(tagged)["tags"]
        self.assertEqual((tags["TIT2"], tags["TPE1"], tags["COMM::XXX"], tags["TALB"]), ("Other", "Zo\xeb B", "Studio", "Best of"))
        with open(tagged, "rb") as f:
            data = f.read()
        self.assertIn(b"INAM\x06\0\0\0Other\0", data)
        self.assertNotIn(b"Song", data)
        self.assertNotIn(b"Live", data)

    def id3(self, path):
        return {key: str(value) for key, value in mutagen.File(path).tags.items()}

    def test_old_and_damaged_tags_of_a_wav(self):
        path = self.song("old.wav", title="Cafe 5", date="last May")
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(data.replace(b"Cafe 5", b"Caf\xe9 5"))
        tagged = self.write(path, author="Zoe")
        tags = self.id3(tagged)
        self.assertEqual((tags["TIT2"], tags["TPE1"], tags["TXXX:date"]), ("Caf\xe9 5", "Zoe", "last May"))
        with open(tagged, "rb") as f:
            self.assertIn(b"INAM\x07\0\0\0Caf\xe9 5\0", f.read())

        for date, kept in (("05/01/2020", "TXXX:date"), ("99", "TXXX:date"), ("2020-05-01T10:00:00Z", "TXXX:date"),
                           ("2020-05", "TDRC"), ("2020-05-01 10:30:00", "TDRC")):
            tags = self.id3(self.write(self.song("dated.wav", date=date), author="Zoe"))
            self.assertEqual(tags[kept].replace("T", " "), date.replace("T", " "))

        path = self.song("twice.wav", comment="Live")
        with open(path, "r+b") as f:
            RiffFile(f).insert_chunk("LIST", b"INFO").insert_chunk("ICMT", b"Live\0")
        self.assertEqual(self.id3(self.write(path, author="Zoe"))["COMM::XXX"], "Live")

        path = self.song("long.wav", title="Cafe 5")        # the last chunk says it is longer than the file
        with open(path, "r+b") as f:
            RiffFile(f).insert_chunk("LIST", b"INFO").insert_chunk("IART", b"Zoe\0")
            f.seek(0)
            data = f.read()
            f.seek(data.rindex(b"LIST") + 4)
            f.write(struct.pack("<I", 200))
        tagged = self.write(path, author="New")
        with open(tagged, "rb") as f:
            self.assertTrue(f.read()[8:].startswith(data[8:data.rindex(b"LIST")]))

        path = self.song("damaged.wav", title="Cafe 5")
        with open(path, "rb") as f:
            data = f.read()
        damaged = data.replace(b"INAM\x07\0", b"INAM\xff\x7f")
        self.assertNotEqual(damaged, data)
        with open(path, "wb") as f:
            f.write(damaged)
        tagged = self.write(path, title="New")
        self.assertEqual(self.id3(tagged), {"TIT2": "New"})

    def test_a_new_title_of_an_aiff_keeps_the_other_tags(self):
        path = self.song("song.aiff", title="Song", copyright="Zoe Ltd", comment="Live")
        with open(path, "r+b") as f:
            form = AIFFFile(f).root
            form.insert_chunk("AUTH", b"Zo\x91")         # the alphabet of old Macs
            form.insert_chunk("ANNO", b"Second note")
        tagged = self.write(path, title="Other one")
        self.assertEqual(self.id3(tagged),
                         {"TIT2": "Other one", "TPE1": "Zo\xeb", "TCOP": "Zoe Ltd", "COMM::XXX": "Live\nSecond note"})
        with open(tagged, "rb") as f:
            chunks = [(chunk.id, chunk.read()) for chunk in AIFFFile(f).root.subchunks() if chunk.id in ("NAME", "AUTH", "ANNO")]
        self.assertEqual(chunks, [("NAME", b"Other one"), ("ANNO", b"Live"), ("AUTH", b"Zo\x91"), ("ANNO", b"Second note")])
        tags = self.id3(self.write(path, description="Studio"))
        self.assertEqual((tags["TIT2"], tags["COMM::XXX"]), ("Song", "Studio\nSecond note"))

    def test_existing_id3_tags_keep_their_values_and_gain_missing_native_tags(self):
        for ext in ("wav", "aiff"):
            with self.subTest(ext=ext):
                path = self.song("partial." + ext, title="Native title", comment="A note")
                audio = mutagen.File(path)
                audio.add_tags()
                audio.tags.add(adapter.TIT2(encoding=3, text="ID3 title"))
                audio.save()
                tags = self.id3(self.write(path, author="New author"))
                self.assertEqual(tags["TIT2"], "ID3 title")
                self.assertEqual(tags["TPE1"], "New author")
                self.assertEqual(tags.get("COMM::XXX"), "A note")

    def test_changing_the_title_leaves_an_existing_id3_comment_alone(self):
        for ext in ("wav", "aiff"):
            with self.subTest(ext=ext):
                path = self.song("dual." + ext, comment="Old")
                audio = mutagen.File(path)
                audio.add_tags()
                audio.tags.add(adapter.COMM(encoding=3, text="Current"))
                audio.save()
                tags = self.id3(self.write(path, title="New"))
                self.assertEqual(tags["COMM::XXX"], "Current")

    def test_a_multiline_aiff_note_is_copied_only_once(self):
        path = self.song("recording.aiff", comment="First")
        with open(path, "r+b") as f:
            AIFFFile(f).root.insert_chunk("ANNO", b"Line 1\nLine 2")
        tagged = self.write(path, author="Alex")
        self.assertEqual(self.id3(tagged)["COMM::XXX"], "First\nLine 1\nLine 2")
        with tempfile.TemporaryDirectory() as dest:
            again, _, _ = adapter._write_metadata(tagged, dest, {"title": "New"})
            self.assertEqual(self.sound(again), self.sound(path))
            self.assertEqual(self.id3(again)["COMM::XXX"], "First\nLine 1\nLine 2")

    def test_a_sound_file_with_another_ending(self):
        for kind, ending in (("m4a", "ogg"), ("m4a", "opus"), ("wav", "aiff"), ("aiff", "wav"), ("flac", "ogg")):
            with self.subTest(kind, ending=ending):
                path = os.path.join(self.tmp.name, "renamed." + ending)
                os.replace(self.song("song." + kind, title="Song", artist="Zoe"), path)
                audio = mutagen.File(self.write(path, author="New"), easy=True)
                named = {"title": "TIT2", "artist": "TPE1"} if "TIT2" in audio.tags else {"title": "title", "artist": "artist"}
                self.assertEqual({key: str(audio[name] if named[key] != key else audio[name][0]) for key, name in named.items()},
                                 {"title": "Song", "artist": "New"})

    def test_a_new_author_keeps_titles_from_before_utf8(self):
        class Old(str):
            def encode(self, *_):
                return self.replace("Cafe", "Caf\xe9").encode("latin-1")

        for kind in ("flac", "ogg", "opus"):
            for cover in ("", "A" * 200_000):           # the tags of an Ogg are cut into pages of 64 KB
                with self.subTest(kind, cover=len(cover)):
                    path = self.song("old." + kind, artist="Zoe")
                    audio = mutagen.File(path)
                    audio["title"] = [Old("Cafe 5"), "Caf\xe9 6", Old("Cafe 7")]
                    audio["album"] = [Old("Cafe 5")]
                    audio["metadata_block_picture"] = [cover]
                    audio.save()
                    tagged = self.write(path, author="New")
                    with open(tagged, "rb") as f:
                        data = f.read()
                    for value in (b"title=Caf\xe9 5", "title=Caf\xe9 6".encode(), b"title=Caf\xe9 7", b"album=Caf\xe9 5"):
                        self.assertEqual(data.lower().count(value.lower()), 1)
                    self.assertEqual(mutagen.File(tagged)["artist"], ["New"])
                    self.assertEqual(mutagen.File(tagged)["metadata_block_picture"], [cover])
                    self.assertEqual(mutagen.File(self.write(path, title="New"))["title"], ["New"])

    def test_strip_keeps_the_print_size_and_tiff_compression(self):
        for ext, options in (("jpg", {}), ("png", {}), ("bmp", {}), ("tif", {"compression": "tiff_lzw"})):
            for orientation in (1, 6):
                if ext == "bmp" and orientation != 1:
                    continue
                exif = Image.Exif()
                exif[274], exif[315] = orientation, "Private Person"
                src = os.path.join(self.tmp.name, f"print.{ext}")
                extra = {} if ext == "bmp" else {"exif": exif}
                Image.new("RGB", (60, 40), "red").save(src, dpi=(300, 150), **extra, **options)
                out = adapter.invoke({"capability": "media.metadata.strip@1", "inputs": {"file": {"path": src}},
                                      "output_dir": self.tmp.name})["outputs"]["file"]["path"]
                with self.subTest(ext=ext, orientation=orientation), Image.open(out) as im:
                    x, y = im.info["dpi"]
                    want = (300, 150) if orientation == 1 else (150, 300)
                    self.assertEqual((round(x), round(y)), want)
                    self.assertEqual(im.size, (60, 40) if orientation == 1 else (40, 60))
                    self.assertNotIn(315, im.getexif())
                    if ext == "tif":
                        self.assertEqual(im.info["compression"], "tiff_lzw")

    def test_strip_keeps_the_16_bit_colours_of_a_tiff(self):
        def stored(path):
            """The tags of a TIFF, and its strips or tiles as they are in the file."""
            with Image.open(path) as im, open(path, "rb") as f:
                tags = dict(im.tag_v2)      # Pillow drops the tag for turned pictures from the list as it loads them
                im.load()
                place, sizes = (324, 325) if 324 in tags else (273, 279)
                parts = []
                for start, size in zip(tags.pop(place), tags[sizes]):
                    f.seek(start)
                    parts.append(f.read(size))
                return tags, parts, im.size, im.tobytes()

        src = os.path.join(self.tmp.name, "scan.tif")
        for order, tiled in ((b"II", False), (b"MM", True)):
            parts = [zlib.compress(struct.pack(f"{'<' if order == b'II' else '>'}768H", *range(first, first + 768 * 41, 41)))
                     for first in (3, 32000)]
            tags = TiffImagePlugin.ImageFileDirectory_v2(prefix=order)
            shape = {322: 16, 323: 16, 325: tuple(map(len, parts))} if tiled else {278: 8, 279: tuple(map(len, parts))}
            picture = {256: 32, 257: 16, 258: (16, 16, 16), 259: 8, 262: 2, 274: 6, 277: 3, 282: 300.0, 283: 150.0, 296: 2, **shape}
            for tag, value in {**picture, 270: "Dana's desk", 315: "Dana", 700: b"<x>Dana</x>", 34675: b"profile"}.items():
                tags[tag] = value
            place = 324 if tiled else 273
            tags.tagtype[place], tags[place] = 4, (0, 0)
            start = 8 + len(tags.tobytes(8)) if tiled else 0        # Pillow counts strips from the end of the tags
            tags[place] = (start, start + len(parts[0]))
            endian = "<" if order == b"II" else ">"
            samples = [struct.unpack(endian + "768H", zlib.decompress(part)) for part in parts]
            rows = [[samples[x // 16 if tiled else y // 8][i:i+3]
                     for x in range(32)
                     for i in [3 * (y * 16 + x % 16 if tiled else y % 8 * 32 + x)]] for y in range(16)]
            for note in range(1, 9):
                tags[274] = note
                with open(src, "wb") as f:
                    tags.save(f)
                    f.write(b"".join(parts))
                for keep in (False, True):
                    with self.subTest(tiled=tiled, note=note, keep=keep):
                        out, _, props = adapter._strip_metadata(src, self.tmp.name, keep, keep)
                        after, chunks, _, _ = stored(out)
                        self.assertNotIn(274, after)
                        self.assertEqual(after.get(34675), b"profile" if keep else None)
                        expected = rows
                        if keep and note in (5, 6, 7, 8):
                            expected = list(zip(*expected))
                        if keep and note in (2, 3, 6, 7):
                            expected = [row[::-1] for row in expected]
                        if keep and note in (3, 4, 7, 8):
                            expected = expected[::-1]
                        size = len(expected[0]), len(expected)
                        self.assertEqual((after[256], after[257]), size)
                        self.assertEqual((props["width"], props["height"]), size)
                        self.assertEqual((after[282], after[283]), (150, 300) if keep and note >= 5 else (300, 150))
                        if keep and note > 1:
                            raw = b"".join(struct.pack(endian + "3H", *pixel) for row in expected for pixel in row)
                            self.assertEqual(zlib.decompress(chunks[0]), raw)
                        else:
                            self.assertEqual(chunks, parts)
                        with open(out, "rb") as f:
                            self.assertNotIn(b"Dana", f.read())

    def test_strip_turns_a_scan_without_a_compression_tag(self):
        src = os.path.join(self.tmp.name, "scan.tif")
        tags = TiffImagePlugin.ImageFileDirectory_v2(prefix=b"II")
        for tag, value in {256: 2, 257: 1, 258: (16, 16, 16), 262: 2, 274: 6,
                           277: 3, 278: 1, 279: (12,)}.items():
            tags[tag] = value
        tags.tagtype[273], tags[273] = 4, (0,)
        pixels = struct.pack("<6H", 17, 4095, 65534, 115, 32768, 60129)
        with open(src, "wb") as f:
            tags.save(f)
            f.write(pixels)
        with Image.open(src) as original:
            self.assertNotIn(259, original.tag_v2)
            original.load()
        out, _, _ = adapter._strip_metadata(src, self.tmp.name, False, True)
        with Image.open(out) as turned:
            self.assertEqual(turned.size, (1, 2))
            self.assertNotIn(274, turned.tag_v2)
            self.assertEqual(turned.tag_v2[258], (16, 16, 16))
            start = turned.tag_v2[273][0]
        with open(out, "rb") as f:
            f.seek(start)
            self.assertEqual(f.read(12), pixels)

    def test_strip_refuses_to_turn_unsupported_16_bit_layouts(self):
        for separate in (True, False):
            with self.subTest(separate=separate):
                channels = 3 if separate else 4
                tags = TiffImagePlugin.ImageFileDirectory_v2(prefix=b"II")
                strips = (8, 8, 8) if separate else (32,)
                for tag, value in {256: 2, 257: 2, 258: (16,) * channels, 259: 1, 262: 2,
                                   274: 6, 277: channels, 278: 2, 279: strips, 284: 2 if separate else 1}.items():
                    tags[tag] = value
                if not separate:
                    tags[338] = (0,)
                tags.tagtype[273], tags[273] = 4, (0, 8, 16) if separate else (0,)
                src = os.path.join(self.tmp.name, "layout.tif")
                with open(src, "wb") as f:
                    tags.save(f)
                    f.write(bytes(range(sum(strips))))
                reason = "Separate colour planes" if separate else "Unnamed extra channel"
                with self.assertRaisesRegex(ValueError, reason + ".*without loss.*keep_orientation off"):
                    adapter._strip_metadata(src, self.tmp.name, True, True)

    def scan(self, tags, parts, behind=b"", big=False):
        """A 16-bit TIFF with these tags, then its strips or tiles, then something that does not belong to the picture."""
        head = b"II\x2b\0\x08" + bytes(11) if big else b"II*" + bytes(5)
        entries = TiffImagePlugin.ImageFileDirectory_v2(head)
        if big:                     # a BigTIFF can have 64-bit numbers
            entries.tagtype.update({256: 16, 257: 16})
        entries.update(tags)
        place, starts = 324 if 322 in tags else 273, [sum(map(len, parts[:i])) for i in range(len(parts))]
        entries.tagtype[place], entries[place] = 4, tuple(starts)
        if place == 324:            # Pillow counts strips from the end of the tags, but tiles from the start of the file
            entries[place] = tuple(start + len(head) + len(entries.tobytes(len(head))) for start in starts)
        path = os.path.join(self.tmp.name, "scan.tif")
        with open(path, "wb") as f:
            entries.save(f)
            f.write(b"".join(parts) + behind)
        return path

    def packed(self, raw, compression, rows):
        """These bytes as a strip or tile of a TIFF."""
        if compression in (1, 8, 32946):
            return raw if compression == 1 else zlib.compress(raw, 9)
        file = io.BytesIO()
        gray = Image.frombytes("L", (len(raw) // rows, rows), raw)
        gray.save(file, "TIFF", compression={5: "tiff_lzw", 32773: "packbits"}[compression], tiffinfo={278: rows})
        with Image.open(file) as im:
            return file.getvalue()[im.tag_v2[273][0]:][:im.tag_v2[279][0]]

    def test_strip_does_not_trust_the_part_sizes_of_a_tiff(self):
        """Programs open such files without complaint, and what stands behind the picture must stay out of the new one."""
        name = b"Dana Example, 12 Garden Street"

        def strip(tags, parts, keep):
            out, _, _ = adapter._strip_metadata(self.scan(tags, parts, name + bytes(72000)), self.tmp.name, False, keep)
            with open(out, "rb") as f:
                return f.read()

        layouts = {"strips": ({278: 4}, 120, (4, 4, 2)), "planes": ({278: 4, 284: 2}, 40, (4, 4, 2) * 3),
                   "tiles": ({257: 20, 322: 16, 323: 16}, 96, (16,) * 4),
                   "one strip": ({256: 200, 257: 60}, 1200, (60,))}                 # Pillow cuts strips at 64 KB itself
        for (layout, (shape, row, heights)), compression in itertools.product(layouts.items(), (1, 5, 8, 32773, 32946)):
            parts = [self.packed(bytes((i * i + 7 * n) % 251 for i in range(row * rows)), compression, rows)
                     for n, rows in enumerate(heights)]
            size, right = 325 if layout == "tiles" else 279, tuple(map(len, parts))
            lists = {"too big": [length + len(name) for length in right]}
            if layout != "planes":                                  # Pillow itself stops at a plane too many
                lists["one too many"] = [*right, len(name)]
            if compression == 1 or layout == "one strip":           # nothing opens the others without their sizes
                lists.update({"zero": [0] * len(parts), "missing": None})
            if compression == 1:
                lists["too small"] = [1] * len(parts)
            for note, keep in ((1, True), (6, False), (6, True)):
                turned = (note, keep) == (6, True)
                if turned and layout == "planes":                   # refused, see above
                    continue
                tags = {256: 20, 257: 10, 258: (16, 16, 16), 259: compression, 262: 2, 274: note, 277: 3, **shape}
                new = strip({**tags, size: right}, parts, keep)
                self.assertNotIn(name, new)
                if not turned:                                      # the same parts, one after the other
                    self.assertTrue(new.endswith(b"".join(parts)))
                    with Image.open(io.BytesIO(new)) as im:
                        self.assertEqual((im.tag_v2[size], im.tag_v2[259]), (right, compression))
                for wrong, sizes in lists.items():
                    with self.subTest(layout=layout, compression=compression, sizes=wrong, note=note, keep=keep):
                        more = [name] if wrong == "one too many" else []
                        self.assertEqual(strip({**tags, size: tuple(sizes)} if sizes else tags, parts + more, keep), new)

    def test_strip_removes_what_is_packed_below_a_16_bit_tiff(self):
        """A picture can be cropped by changing only its height. Then the rest of it is still in the packed strip."""
        raw = bytes(range(120)) * 4
        part = self.packed(raw + b"Dana Example, 12 Garden Street".ljust(120), 8, 5)
        tags = {256: 20, 257: 4, 258: (16, 16, 16), 259: 8, 262: 2, 277: 3, 279: len(part)}
        out, _, _ = adapter._strip_metadata(self.scan(tags, [part]), self.tmp.name, False, True)
        with Image.open(out) as im, open(out, "rb") as f:
            f.seek(im.tag_v2[273][0])
            self.assertEqual(zlib.decompress(f.read(im.tag_v2[279][0])), raw)

    def test_strip_keeps_a_16_bit_tiff_as_big_as_pillow_allows(self):
        part = self.packed(bytes(range(120)) * 10, 5, 10)
        tags = {256: 20, 257: 10, 258: (16, 16, 16), 259: 5, 262: 2, 277: 3, 279: len(part)}
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 200):     # as many pixels as the picture has, but it has more bytes
            out, _, _ = adapter._strip_metadata(self.scan(tags, [part]), self.tmp.name, False, True)
            self.assertEqual(Image.MAX_IMAGE_PIXELS, 200)
        with open(out, "rb") as f:
            self.assertTrue(f.read().endswith(part))

    def test_strip_turns_rare_16_bit_tiffs(self):
        first, second = (17, 4095, 65534, 20000), (115, 32768, 60129, 65535)
        change = [(b - a) % 65536 for a, b in zip(first, second)]
        cases = {
            "each pixel stored as the change from the last": ({259: 8, 317: 2}, 3, change, False),
            "colours multiplied by the transparency": ({338: 1}, 4, second, False),
            "64-bit entries": ({}, 3, second, True),
        }
        for case, (extra, channels, stored, big) in cases.items():
            with self.subTest(case):
                part = struct.pack(f"<{2 * channels}H", *first[:channels], *stored[:channels])
                part = zlib.compress(part) if 259 in extra else part
                tags = {256: 2, 257: 1, 258: (16,) * channels, 262: 2, 274: 6, 277: channels, 278: 1, 279: len(part), **extra}
                out, _, _ = adapter._strip_metadata(self.scan(tags, [part], big=big), self.tmp.name, False, True)
                with Image.open(out) as im, open(out, "rb") as f:
                    self.assertEqual(im.size, (1, 2))
                    self.assertNotIn(317, im.tag_v2)
                    self.assertNotIn(16, im.tag_v2.tagtype.values())        # only a BigTIFF may have 64-bit numbers
                    f.seek(im.tag_v2[273][0])
                    part = f.read(im.tag_v2[279][0])
                part = zlib.decompress(part) if 259 in extra else part
                self.assertEqual(struct.unpack(f"<{2 * channels}H", part), first[:channels] + second[:channels])

    def test_strip_refuses_a_16_bit_tiff_that_is_cut_off(self):
        tags = {256: 20, 257: 10, 258: (16, 16, 16), 259: 1, 262: 2, 277: 3, 278: 10, 279: 1200}
        with self.assertRaisesRegex(OSError, "truncated"):
            adapter._strip_metadata(self.scan(tags, [bytes(600)]), self.tmp.name, True, True)

    def test_strip_removes_flac_artwork(self):
        path = os.path.join(self.tmp.name, "song.flac")
        # a FLAC header alone: 44.1 kHz, stereo, 16-bit, no samples
        info = (4096).to_bytes(2, "big") * 2 + bytes(6) + (44100 << 44 | 1 << 41 | 15 << 36).to_bytes(8, "big") + bytes(16)
        with open(path, "wb") as f:
            f.write(b"fLaC\x80" + len(info).to_bytes(3, "big") + info)
        song = FLAC(path)
        song["artist"] = ["Jane Roe"]
        cover = Picture()
        cover.type, cover.mime, cover.desc, cover.data = 3, "image/jpeg", "Jane at home", b"\xff\xd8\xff\xd9"
        song.add_picture(cover)
        song.save()
        stripped, _, _ = adapter._strip_metadata(path, self.tmp.name, True, True)
        clean = FLAC(stripped)
        self.assertFalse(clean.tags)
        self.assertEqual(clean.pictures, [])
        with open(stripped, "rb") as f:
            self.assertNotIn(b"Jane", f.read())

    def video(self, name, fragment=b""):
        """A video whose second track records where it was filmed, as action cameras do."""
        def box(kind, *parts):
            body = b"".join(parts)
            return struct.pack(">I4s", len(body) + 8, kind) + body

        def track(handler, offset):
            table = box(b"stbl", box(b"stsz", struct.pack(">5I", 0, 0, 2, 4, 6)),
                        box(b"stsc", struct.pack(">5I", 0, 1, 1, 2, 1)), box(b"stco", struct.pack(">3I", 0, 1, offset)))
            return box(b"trak", box(b"mdia", box(b"mdhd", bytes(4), b"DATEDATE", bytes(12)),
                                    box(b"hdlr", bytes(8), handler, bytes(12), b"Jane Roe\0"), box(b"minf", table)))

        path = os.path.join(self.tmp.name, name)
        start = box(b"ftyp", b"isom" + bytes(4))
        played = box(b"mdat", b"PICTURES!!", b"GPS40.6892")
        place = b"+40.6892-074.0445/"
        with open(path, "wb") as f:
            f.write(start + played + box(
                b"moov", box(b"mvhd", bytes(4), b"DATEDATE", bytes(88)), track(b"vide", len(start) + 8), track(b"meta", len(start) + 18),
                box(b"udta", box(b"\xa9xyz", struct.pack(">HH", len(place), 0), place)), box(b"meta", b"Jane Roe"))
                + box(b"uuid", bytes(16), b"Jane Roe") + fragment)
        return path

    def test_strip_removes_location_names_and_dates_from_videos(self):
        for ext in ("mp4", "mov"):
            with self.subTest(ext=ext):
                src = self.video(f"clip.{ext}")
                stripped, _, _ = adapter._strip_metadata(src, self.tmp.name, True, True)
                with open(src, "rb") as a, open(stripped, "rb") as b:
                    before, after = a.read(), b.read()
                self.assertEqual(len(after), len(before))
                self.assertEqual(after.index(b"PICTURES!!"), before.index(b"PICTURES!!"))
                for text in (b"40.6892", b"Jane Roe", b"DATE"):
                    self.assertIn(text, before)
                    self.assertNotIn(text, after)

    def test_strip_refuses_videos_it_cannot_clean(self):
        broken = os.path.join(self.tmp.name, "broken.mp4")
        with open(broken, "wb") as f:
            f.write(b"not a video")
        for src in (broken, self.video("live.mp4", struct.pack(">I4s", 8, b"moof"))):
            with self.subTest(src=src), self.assertRaises(ValueError):
                adapter._strip_metadata(src, self.tmp.name, True, True)

    def test_a_copyright_keeps_the_keywords_of_a_pdf(self):
        def tagged(keywords, notice):
            src = os.path.join(self.tmp.name, "report.pdf")
            with fitz.open() as doc:
                doc.new_page()
                doc.set_metadata({"title": "Report", "keywords": keywords})
                doc.save(src)
            out, _, _ = adapter._write_metadata(src, self.tmp.name, {"copyright": notice})
            with fitz.open(out) as doc:
                self.assertEqual(doc.metadata["title"], "Report")
                return doc.metadata["keywords"]

        self.assertEqual(tagged("finance, audit", "\u00a9 2026, Dana"), "finance, audit, \u00a9 2026, Dana")
        self.assertEqual(tagged("finance, audit, \u00a9 2026, Dana", "\u00a9 2026, Dana"), "finance, audit, \u00a9 2026, Dana")
        known = "finance, \u00a9 2026, Dana, \u00a9 2026, Alex"
        self.assertEqual(tagged(known, "\u00a9 2026, Dana"), known)
        self.assertEqual(tagged("CC0-1.0", "CC0"), "CC0-1.0, CC0")
        self.assertEqual(tagged("", "CC0"), "CC0")

    def test_strip_cleans_pictures_and_comments_inside_a_pdf(self):
        photo, src = (os.path.join(self.tmp.name, name) for name in ("gps.jpg", "report.pdf"))
        Image.effect_noise((64, 48), 60).save(photo, exif=piexif.dump({"0th": {piexif.ImageIFD.Artist: b"Jane Roe"}}), comment=b"Jane Roe")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_image(fitz.Rect(100, 100, 200, 200), filename=photo)
            page.add_text_annot((72, 72), "keep this").set_info(title="Jane Roe")
            field = fitz.Widget()
            field.field_type, field.field_name, field.rect = fitz.PDF_WIDGET_TYPE_TEXT, "email", fitz.Rect(72, 300, 200, 320)
            page.add_widget(field)
            xml = doc.get_new_xref()
            doc.update_object(xml, "<</Type/Metadata/Subtype/XML>>")
            doc.update_stream(xml, b"<a>Jane Roe</a>")
            doc.xref_set_key(page.xref, "Metadata", f"{xml} 0 R")
            doc.save(src)
        stripped, _, _ = adapter._strip_metadata(src, self.tmp.name, True, True)
        with fitz.open(src) as before, fitz.open(stripped) as after:
            self.assertEqual(after[0].get_pixmap().samples, before[0].get_pixmap().samples)
            self.assertEqual([a.info["content"] for a in after[0].annots()], ["keep this"])
            self.assertEqual([w.field_name for w in after[0].widgets()], ["email"])
            for xref in range(1, after.xref_length()):
                self.assertNotIn("Jane Roe", after.xref_object(xref))
                if after.xref_is_stream(xref):
                    self.assertNotIn(b"Jane Roe", after.xref_stream_raw(xref) + after.xref_stream(xref))

    def test_strip_removes_names_kept_outside_the_id3_tag(self):
        wav, aiff, mp3 = (os.path.join(self.tmp.name, f"note.{ext}") for ext in ("wav", "aiff", "mp3"))
        name = b"Jane Roe"
        body = b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16) + b"data" + struct.pack("<I", 4) + b"\1\2\3\4"
        body += b"".join(kind + struct.pack("<I", 8) + name for kind in (b"bext", b"iXML"))
        with open(wav, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
        rate = bytes.fromhex("400bfa00000000000000")
        body = b"AIFFCOMM" + struct.pack(">IhIh", 18, 1, 2, 16) + rate + b"SSND" + struct.pack(">III", 12, 0, 0) + b"\1\2\3\4"
        body += b"".join(kind + struct.pack(">I", 8) + name for kind in (b"NAME", b"AUTH", b"(c) "))
        with open(aiff, "wb") as f:
            f.write(b"FORM" + struct.pack(">I", len(body)) + body)
        with open(mp3, "wb") as f:
            f.write((b"\xff\xfb\x90\x00" + bytes(413)) * 8)
        tags = APEv2()
        tags["Artist"] = "Jane Roe"
        tags.save(mp3)
        for src in (wav, aiff, mp3):
            with self.subTest(src=src):
                stripped, _, _ = adapter._strip_metadata(src, self.tmp.name, True, True)
                with open(stripped, "rb") as f:
                    data = f.read()
                self.assertNotIn(name, data)
                self.assertIn(b"\xff\xfb\x90\x00" if src == mp3 else b"\1\2\3\4", data)

    def test_strip_checks_chunk_tables_before_erasing_location(self):
        data = Path(self.video("clip.mp4")).read_bytes()
        index = data.rindex(b"stco")
        start = data.index(b"PICTURES!!")
        for label, at, number in (
            ("shared with video", index + 12, start), ("overlap", index + 12, start + 9),
            ("past media", index + 12, start + 11), ("inside header", index + 12, 4),
            ("missing offset", index + 8, 0), ("missing samples", data.rindex(b"stsz") + 12, 1),
            ("incomplete run", data.rindex(b"stsc") + 16, 1), ("bad run", data.rindex(b"stsc") + 12, 2),
            ("short date header", data.index(b"mdhd") - 4, 12)):
            with self.subTest(label=label):
                path = Path(self.tmp.name, "damaged.mp4")
                path.write_bytes(data[:at] + struct.pack(">I", number) + data[at + 4:])
                with self.assertRaises(ValueError):
                    adapter._strip_metadata(str(path), self.tmp.name, True, True)
                self.assertFalse(Path(self.tmp.name, "stripped.mp4").exists())

    def test_fixed_samples_and_64_bit_offsets_follow_every_chunk_run(self):
        source = io.BytesIO()
        tables = {}

        def table(key, code, *values):
            start = source.tell()
            source.write(struct.pack(">I" + code, 0, *values))
            tables[key] = start, source.tell()

        table(b"stsz", "II", 5, 5)
        table(b"co64", "IQQQ", 3, 2 ** 32, 2 ** 32 + 50, 2 ** 32 + 80)
        table(b"stsc", "7I", 2, 1, 2, 1, 3, 1, 1)
        start = 2 ** 32
        self.assertEqual(list(adapter._chunks(source, tables)),
                         [(start, start + 10), (start + 50, start + 60), (start + 80, start + 85)])
        with self.assertRaises(ValueError):
            adapter._check_tracks(source, [tables], [(start, start + 82)])

    def test_strip_cleans_wrapped_progressive_photos_without_changing_pixels(self):
        path = Path(self.tmp.name, "wrapped.pdf")
        photo = io.BytesIO()
        Image.effect_noise((80, 48), 60).save(photo, "JPEG", progressive=True, exif=piexif.dump({
            "0th": {piexif.ImageIFD.Artist: b"Jane Roe"}, "GPS": {piexif.GPSIFD.GPSLatitudeRef: b"N",
            piexif.GPSIFD.GPSLatitude: ((40, 1), (22, 1), (3, 1))}}))
        jpeg = photo.getvalue()
        # Comments can also appear between scans of a progressive JPEG.
        at = jpeg.rindex(b"\xff\xda")
        jpeg = jpeg[:at] + b"\xff\xfe\x00\x0aJane Roe" + jpeg[at:]
        for filters, payload in (("/DCTDecode", jpeg), ("[/ASCII85Decode/DCTDecode]", base64.a85encode(jpeg) + b"~>"),
                                 ("[/ASCIIHexDecode/DCTDecode]", jpeg.hex().encode() + b">"),
                                 ("[/FlateDecode/DCTDecode]", zlib.compress(jpeg))):
            with self.subTest(filters=filters), fitz.open() as doc:
                page = doc.new_page()
                image = page.insert_image(fitz.Rect(0, 0, 160, 96), stream=jpeg)
                doc.update_stream(image, payload, compress=False)
                ref = doc.get_new_xref()
                doc.update_object(ref, filters)
                doc.xref_set_key(image, "Filter", f"{ref} 0 R")
                doc.save(path)
                stripped, _, _ = adapter._strip_metadata(str(path), self.tmp.name, True, True)
                with fitz.open(path) as before, fitz.open(stripped) as after:
                    self.assertEqual(before[0].get_pixmap().samples, after[0].get_pixmap().samples)
                    cleaned = after.extract_image(after[0].get_images()[0][0])["image"]
                    self.assertNotIn(b"Jane Roe", cleaned)
                    self.assertNotIn(b"Exif\0", cleaned)

    def test_strip_cleans_inline_jpegs_in_pages_and_forms(self):
        photo = io.BytesIO()
        Image.effect_noise((80, 48), 60).save(photo, "JPEG", exif=piexif.dump({
            "0th": {piexif.ImageIFD.Artist: b"Jane Roe"}, "GPS": {piexif.GPSIFD.GPSLatitudeRef: b"N"}}))
        for nested in (False, True):
            with self.subTest(nested=nested), fitz.open() as doc:
                page = doc.new_page(width=200, height=160)
                page.insert_text((14, 28), "Keep this")
                data = (b"q 160 0 0 96 10 18 cm BI /W 80 /H 48 /BPC 8 /CS /G /F [/A85 /DCT] ID\n"
                        + base64.a85encode(photo.getvalue()) + b"~>\nEI Q\n")
                if nested:
                    form = doc.get_new_xref()
                    doc.update_object(form, "<</Subtype/Form/Type/XObject/BBox[0 0 200 160]/Resources<<>>>>")
                    doc.update_stream(form, data)
                    resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
                    doc.xref_set_key(resources, "XObject", f"<</Draw {form} 0 R>>")
                    data = b"q /Draw Do Q"
                ref = page.get_contents()[0]
                doc.update_stream(ref, doc.xref_stream(ref) + data)
                src = Path(self.tmp.name, "inline.pdf")
                doc.save(src)
                stripped, _, _ = adapter._strip_metadata(str(src), self.tmp.name, True, True)
                with fitz.open(stripped) as out:
                    self.assertEqual(page.get_pixmap().samples, out[0].get_pixmap().samples)
                    self.assertEqual(page.get_text(), out[0].get_text())
                    image = next(b["image"] for b in out[0].get_text("dict")["blocks"] if b["type"] == 1)
                    self.assertFalse(piexif.load(image)["GPS"])
                    self.assertNotIn(b"Jane Roe", image)

    def test_strip_removes_stacked_mp3_tags_and_keeps_every_frame(self):
        path = Path(self.tmp.name, "tagged.mp3")
        frames = (b"\xff\xfb\x90\x00" + bytes(413)) * 8
        for tagged in (False, True):
            path.write_bytes(frames)
            if tagged:
                path.write_bytes(frames + b"TAG" + b"Jane Roe".ljust(125, b"\0"))
                tags = APEv2()
                tags["Artist"] = "John Smith"
                tags.save(str(path))
            stripped, _, _ = adapter._strip_metadata(str(path), self.tmp.name, True, True)
            self.assertEqual(Path(stripped).read_bytes(), frames)

    def test_strip_keeps_wav_cues_and_pcm_only(self):
        def chunk(key, body):
            return key + struct.pack("<I", len(body)) + body + bytes(len(body) % 2)

        def riff(body):
            return chunk(b"RIFF", b"WAVE" + body)

        fmt = chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16))
        audio = chunk(b"data", bytes(range(128)))
        cue = chunk(b"LIST", b"adtl" + chunk(b"labl", bytes(4) + b"Intro"))
        name = b"Jane Roe!"
        tags = chunk(b"LIST", b"INFO" + chunk(b"IART", name)) + chunk(b"bext", name)
        for kind in (b"ID3 ", b"id3 "):
            tags += chunk(kind, b"ID3\x03\x00\x00\x00\x00\x00\x00" + name)
        path = Path(self.tmp.name, "note.wav")
        path.write_bytes(riff(fmt + tags + cue + audio))
        # A short broadcast extension need not hide an otherwise valid PCM stream.
        props = adapter._read_metadata(str(path))
        self.assertEqual((props["sample_rate"], props["duration_sec"]), (8000, 0.008))
        stripped, _, _ = adapter._strip_metadata(str(path), self.tmp.name, True, True)
        self.assertEqual(Path(stripped).read_bytes(), riff(fmt + cue + audio))

    def test_read_keeps_wav_info_tags_without_id3(self):
        path = Path(self.tmp.name, "artist.wav")
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(128))
        data = path.read_bytes() + b"LIST\x14\x00\x00\x00INFOIART\x08\x00\x00\x00Artist!\x00"
        path.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
        self.assertEqual(adapter._read_metadata(str(path))["tags"]["artist"], "Artist!")


    def test_write_read_strip(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        rw = adapter.invoke({
            "capability": "media.metadata.write@1",
            "inputs": {"file": {"path": self.jpg, "format": "jpg"}},
            "settings": {"author": "Alice", "copyright": "CC0", "description": "Test shot"},
            "output_dir": out_dir,
        })
        tagged = rw["outputs"]["file"]["path"]

        rr = adapter.invoke({
            "capability": "media.metadata.read@1",
            "inputs": {"file": {"path": tagged, "format": "jpg"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(rr["outputs"]["metadata"]["path"], encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["tags"]["exif"]["0th.Artist"], "Alice")

        rs = adapter.invoke({
            "capability": "media.metadata.strip@1",
            "inputs": {"file": {"path": tagged, "format": "jpg"}},
            "settings": {"keep_icc": True},
            "output_dir": out_dir,
        })
        stripped = rs["outputs"]["file"]["path"]
        rr2 = adapter.invoke({
            "capability": "media.metadata.read@1",
            "inputs": {"file": {"path": stripped, "format": "jpg"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(rr2["outputs"]["metadata"]["path"], encoding="utf-8") as f:
            meta2 = json.load(f)
        self.assertNotIn("exif", meta2["tags"])

    def test_tiff_write_keeps_existing_text_tags(self):
        src = os.path.join(self.tmp.name, "owned.tif")
        Image.new("RGB", (8, 8)).save(src, tiffinfo={ExifTags.Base.Artist: "José".encode("utf-8"),
                                                     ExifTags.Base.Copyright: "(c) Alice",
                                                     ExifTags.Base.PageName: "Cover"})
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Scan"})
        with Image.open(tagged) as out:
            self.assertEqual(out.tag_v2[ExifTags.Base.PageName], "Cover")
        tags = adapter._read_metadata(tagged)["tags"]["exif"]
        self.assertEqual((tags["0th.DocumentName"], tags["0th.Artist"], tags["0th.Copyright"]),
                         ("Scan", "José", "(c) Alice"))

    def test_tiff_text_keeps_non_ascii_characters(self):
        src = os.path.join(self.tmp.name, "scan.tif")
        Image.new("RGB", (8, 8)).save(src)
        tagged, _, _ = adapter._write_metadata(src, self.tmp.name, {"title": "Café 日本", "author": "José"})
        with Image.open(tagged) as result:
            tags = result.getexif()
            for tag, expected in ((ExifTags.Base.DocumentName, "Café 日本"), (ExifTags.Base.Artist, "José")):
                self.assertEqual(tags[tag].encode("latin-1").decode("utf-8"), expected)


if __name__ == "__main__":
    unittest.main()
