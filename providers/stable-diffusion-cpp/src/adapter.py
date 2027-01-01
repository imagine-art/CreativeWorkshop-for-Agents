"""stable-diffusion-cpp provider: speaks provider-protocol@1 and makes and changes pictures from a description."""
import ctypes
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import zipfile

from PIL import Image, ImageCms, ImageMath, ImageOps, PngImagePlugin

NAME = "stable-diffusion-cpp"
STEPS = {"quick": 2, "fine": 4}
LONGEST = 4000
SHORTEST = 256
MOST = 1024 * 1024  # pixels; the program would shrink a larger picture by itself, and not evenly
GRID = 16           # the model only makes sides that are a multiple of this
# The sign for "made by AI" or "edited with AI" that picture programs and websites read.
PngImagePlugin.MAX_TEXT_CHUNK = PngImagePlugin.MAX_TEXT_MEMORY = 1 << 26      # some programs store long notes in a picture
MARK = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
              '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
              'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/%s"/>'
              '</rdf:RDF></x:xmpmeta>')


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _repair(fresh, folder, whole):
    """Put the missing parts into a folder that is there already. Other runs may be using it or doing the same."""
    for attempt in range(20):
        if whole():
            return
        try:
            for place, _, names in os.walk(fresh):
                goal = os.path.join(folder, os.path.relpath(place, fresh))
                os.makedirs(goal, exist_ok=True)
                for name in names:
                    source, target = os.path.join(place, name), os.path.join(goal, name)
                    if not os.path.isfile(target) or os.path.getsize(target) != os.path.getsize(source):
                        os.replace(source, target)      # each part at once, never half of it
        except OSError:
            time.sleep(0.1)
    if not whole():
        raise Stop("provider.failed", "the program that makes the pictures is damaged and cannot be repaired",
                   f"close other runs of it, check that no virus scanner blocks it, and delete {folder}")


def unpacked(archive, folder):
    """The program in this archive, unpacked the first time and again if a part of it has gone."""
    name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    if not os.path.isfile(archive):
        raise Stop("provider.missing-program", "the program that makes the pictures is not installed", f"run: bin/cw add {NAME}")
    with zipfile.ZipFile(archive) as packed:
        parts = [part for part in packed.infolist() if not part.is_dir()]

        def whole():
            try:
                return all(os.path.getsize(os.path.join(folder, part.filename)) == part.file_size for part in parts)
            except OSError:
                return False

        if not whole():
            fresh = tempfile.mkdtemp(prefix="sd-", dir=os.path.dirname(folder))
            try:
                packed.extractall(fresh)
                os.chmod(os.path.join(fresh, name), 0o755)
                os.chmod(fresh, 0o755)
                try:
                    os.rename(fresh, folder)        # all at once, so that nobody sees half of it
                except OSError:
                    _repair(fresh, folder, whole)
            finally:
                shutil.rmtree(fresh, ignore_errors=True)
    return os.path.join(folder, name)


def programs():
    """What to try, in order: the graphics chip if there may be one, then the processor."""
    folder = os.path.join(sys.prefix, "bin")
    main = os.path.join(folder, "sd-cli.zip"), os.path.join(folder, "sd")
    if sys.platform == "darwin":
        return [[unpacked(*main)], [unpacked(*main), "--backend", "cpu"]]
    if os.name != "nt":
        return [[unpacked(*main)]]
    on_processor = [unpacked(os.path.join(files_folder(), "windows-processor.zip"), os.path.join(folder, "sd-processor"))]
    try:
        ctypes.WinDLL("vulkan-1.dll")       # comes with the driver of the graphics chip; the other program needs it to start
    except OSError:
        return [on_processor]
    return [[unpacked(*main)], on_processor]


def files_folder():
    return os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")


def model_files():
    paths = [os.path.join(files_folder(), name) for name in ("picture.gguf", "words.gguf", "pixels.safetensors")]
    if not all(map(os.path.isfile, paths)):
        raise Stop("provider.missing-model", "the model is not installed", f"run: bin/cw add {NAME}")
    return paths


def _sign(c):
    """Line ends, control and private signs become a space. Invisible ones go, but not those that join letters or emoji."""
    kind = unicodedata.category(c)
    if kind in ("Cc", "Co", "Cs", "Zl", "Zp", "Zs"):
        return " "
    return c if kind != "Cf" or c in "\u200c\u200d" or "\U000e0020" <= c <= "\U000e007f" else ""


def description(path):
    try:
        with open(path, encoding="utf-8-sig") as handle:
            text = handle.read()
    except UnicodeDecodeError as error:
        raise Stop("text.encoding", "the description is not saved as UTF-8", "save it as UTF-8") from error
    return clean(text, "description", "say in a sentence what the picture shows")


def clean(text, name, fix):
    text = " ".join("".join(map(_sign, text)).split())
    if not text:
        raise Stop("text.empty", f"the {name} is empty", fix)
    if len(text) > LONGEST:
        raise Stop("text.too-long", f"the {name} has {len(text)} letters, and at most {LONGEST} are read", "shorten it to what can be seen")
    return text


def as_plain_words(text):
    """The program takes <...> for commands, some of which open files, brackets for the weight of a word, and BREAK for a cut."""
    text = re.sub(r"BREAK(?![A-Za-z0-9_])", "Break", text.replace("<", "< "))
    return re.sub(r"([\\()\[\]])", r"\\\1", text)


def open_picture(path):
    """The picture upright, in sRGB and on white where it is transparent."""
    try:
        with open(path, "rb") as handle, Image.open(handle) as opened:
            if getattr(opened, "is_animated", False) and opened.format in ("AVIF", "GIF", "PNG", "TIFF", "WEBP"):
                raise Stop("input.unsuitable", "the file holds several pictures, and only one can be changed", "save one frame or page of it as a picture")
            opened.load()
            picture = ImageOps.exif_transpose(opened)
    except Image.DecompressionBombError:
        raise Stop("input.unsuitable", "the picture has too many pixels", "make it smaller first") from None
    except (OSError, SyntaxError, ValueError):
        raise Stop("input.unsuitable", "the file cannot be read as a picture", "check that it opens in a picture viewer") from None
    profile = picture.info.get("icc_profile")
    deep = picture.mode.startswith("I")         # 16 bits for each shade of gray
    if deep:
        picture = picture.convert("I")
    clear = picture.info.get("transparency")
    if deep and isinstance(clear, int):
        cover = ImageMath.lambda_eval(lambda of: of["convert"]((of["picture"] != clear) * 255, "L"), picture=picture)
    else:
        cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
    if deep:
        if picture.getextrema()[1] > 65535:
            raise Stop("input.unsuitable", "the picture has more than 16 bits for each shade", "save it as an ordinary PNG or JPEG")
        picture = picture.point(lambda shade: shade * (1 / 257)).convert("L")
    elif picture.mode == "F":
        raise Stop("input.unsuitable", "the picture stores its shades as fractions", "save it as an ordinary PNG or JPEG")
    if profile:
        try:
            plain = picture if picture.mode in ("RGB", "CMYK", "L") else picture.convert("L" if picture.mode in ("LA", "La", "1") else "RGB")
            picture = ImageCms.profileToProfile(plain, ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                                # a damaged profile, or one for another kind of picture
    picture = picture.convert("RGB")
    if cover is not None:
        if cover.getextrema()[1] == 0:
            raise Stop("input.unsuitable", "the picture is fully transparent", "use a picture with something in it")
        picture = Image.composite(picture, Image.new("RGB", picture.size, "white"), cover)
    return picture


def on_grid(picture):
    """The picture with its last column and row repeated until both sides fit the model."""
    width, height = picture.size
    across, down = (-(-side // GRID) * GRID for side in picture.size)
    whole = Image.new("RGB", (across, down))
    whole.paste(picture)
    if across > width:
        whole.paste(whole.crop((width - 1, 0, width, down)).resize((across - width, down)), (width, 0))
    if down > height:
        whole.paste(whole.crop((0, height - 1, across, height)).resize((across, down - height)), (0, height))
    return whole


def draw(start, text, width, height, steps, seed, folder, given=None):
    """Run the program once: its picture, or None and what went wrong, in words and with a way out."""
    picture, words, pixels = model_files()
    with open(os.path.join(folder, "description.txt"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(as_plain_words(text))
    if given is not None:
        given.save(os.path.join(folder, "given.png"))
    made = os.path.join(folder, "made.png")
    try:
        done = subprocess.run(
            [*start, "--diffusion-model", picture, "--llm", words, "--vae", pixels, "--mmap", "--prompt-file", "description.txt",
             "-W", str(width), "-H", str(height), "--steps", str(steps), "--cfg-scale", "1", "--seed", str(seed),
             "--disable-image-metadata", *(["-r", "given.png"] if given is not None else []), "-o", "made.png"],         # no folder: the program reads signs such as %d in it
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=folder,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as error:
        return None, (f"the program cannot be started: {error}", "check that no virus scanner blocks it")
    if done.returncode == 0 and os.path.isfile(made):
        with Image.open(made) as image:
            image = image.convert("RGB")
        os.remove(made)
        if any(low != high for low, high in image.getextrema()):
            return image, None
        return None, ("the picture came out in a single color", "try another seed")
    return None, _trouble(done.returncode, done.stdout.decode("utf-8", "replace"))


def _trouble(code, said):
    if code & 0xFFFFFFFF == 0xC0000135:
        return ("a library of Windows that the program needs is missing",
                "install the Visual C++ Redistributable from Microsoft: https://aka.ms/vs/17/release/vc_redist.x64.exe")
    old = re.search(r"GLIBC(?:XX)?_[\d.]+. not found|lib[\w+.-]+: cannot open shared object", said)
    if old:
        return f"this Linux is too old for the program or lacks a library of it ({old[0]})", "use Ubuntu 24.04 or a system of its age or newer, with libgomp1"
    if re.search(r"dyld|built for macOS", said):
        return "this macOS is too old for the program", "update to macOS 26 or newer"
    lines = [line.strip() for line in re.split(r"[\r\n]+", said) if re.search(r"error|fail|\[E\]", line, re.I)]
    reason = lines[-1][:300] if lines else f"the program stopped with code {code}"
    if code in (-9, 137) or re.search(r"memory|alloc", " ".join(lines), re.I):
        return reason, "close other programs to free memory, or make the picture smaller"
    return reason, "try again with a smaller picture"


def picture_from(text, width, height, settings, output_dir, given=None):
    """The picture, tried on the graphics chip first and then on the processor."""
    order = text, width, height, STEPS[settings.get("quality", "quick")], settings.get("seed", 0)
    troubles = []
    with tempfile.TemporaryDirectory(dir=output_dir) as folder:
        for start in programs():        # a graphics chip can be too small, busy or have an old driver
            image, trouble = draw(start, *order, folder, given)
            if image is not None:
                return image
            troubles.append(trouble)
    reasons = list(dict.fromkeys(reason for reason, _ in troubles))
    raise Stop("provider.failed", "no picture could be made: " + "; then, on the processor: ".join(reasons), troubles[-1][1])


def save(image, kind, output_dir):
    path = os.path.join(output_dir, "picture.png")
    notes = PngImagePlugin.PngInfo()
    notes.add_itxt("XML:com.adobe.xmp", MARK % kind)
    image.save(path, pnginfo=notes)
    return {"outputs": {"image": {"path": path, "format": "png", "props": {"width": image.width, "height": image.height}}}}


def from_text(inputs, settings, output_dir):
    width, height = settings.get("width", 512), settings.get("height", 512)
    text = description(inputs["text"]["path"])
    across, down = (-(-side // GRID) * GRID for side in (width, height))
    image = picture_from(text, across, down, settings, output_dir)
    left, top = (across - width) // 2, (down - height) // 2
    return save(image.crop((left, top, left + width, top + height)), "trainedAlgorithmicMedia", output_dir)


def edit(inputs, settings, output_dir):
    text = clean(settings.get("instruction", "Draw it as a watercolor painting"), "instruction", "say in a sentence what should change")
    picture = open_picture(inputs["image"]["path"])
    longest = settings.get("longest", 768)
    if max(picture.size) > 6 * min(picture.size):
        raise Stop("input.unsuitable", "the picture is too long and narrow", "cut it into parts that are at most six times as long as they are wide")
    smaller = min(1, longest / max(picture.size))
    while True:
        size = [max(1, round(side * smaller)) for side in picture.size]
        larger = max(1, SHORTEST / min(size))       # the model sees little in a tiny picture
        inner = [round(side * larger) for side in size]
        if math.prod(-(-side // GRID) * GRID for side in inner) <= MOST:
            break
        smaller *= 0.995
    given = on_grid(picture.resize(inner, Image.Resampling.LANCZOS))
    image = picture_from(text, *given.size, settings, output_dir, given).crop((0, 0, *inner))
    return save(image if inner == size else image.resize(size, Image.Resampling.LANCZOS), "compositeWithTrainedAlgorithmicMedia", output_dir)


JOBS = {"image.generate.from-text": from_text, "image.generate.edit": edit}


def invoke(params):
    job = JOBS.get(params["capability"].split("@")[0])
    if job is None:
        raise LookupError(f"{NAME} does not implement {params['capability']}")
    return job(params["inputs"], params.get("settings") or {}, params["output_dir"])


def main():
    if os.name == "nt":
        ctypes.windll.kernel32.SetErrorMode(0x8003)     # no message windows, here or in the program
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": NAME, "bindings": [job + "@1" for job in JOBS]}
            elif method == "invoke":
                reply["result"] = invoke(request.get("params") or {})
            elif method == "shutdown":
                reply["result"] = {"ok": True}
            else:
                raise ValueError(f"unknown method: {method}")
        except Exception as error:
            reply["error"] = {"code": -32000, "message": str(error), "data": {
                "code": getattr(error, "code", "provider.failed"), "message": str(error),
                "fix": getattr(error, "fix", f"check that `bin/cw add {NAME}` finished")}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
