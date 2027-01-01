"""stable-diffusion-cpp provider: speaks provider-protocol@1 and makes pictures from descriptions."""
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import zipfile

from PIL import Image, PngImagePlugin

NAME, CAPABILITY = "stable-diffusion-cpp", "image.generate.from-text"
STEPS = {"quick": 2, "fine": 4}
LONGEST = 4000
GRID = 16           # the model only makes sides that are a multiple of this
# The sign for "made by AI" that picture programs and websites read.
MADE_BY_AI = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
              '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
              'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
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
    text = " ".join("".join(map(_sign, text)).split())
    if not text:
        raise Stop("text.empty", "the description is empty", "say in a sentence what the picture shows")
    if len(text) > LONGEST:
        raise Stop("text.too-long", f"the description has {len(text)} letters, and at most {LONGEST} are read", "shorten it to what can be seen")
    return text


def as_plain_words(text):
    """The program takes <...> for commands, some of which open files, brackets for the weight of a word, and BREAK for a cut."""
    text = re.sub(r"BREAK(?![A-Za-z0-9_])", "Break", text.replace("<", "< "))
    return re.sub(r"([\\()\[\]])", r"\\\1", text)


def draw(start, text, width, height, steps, seed, folder):
    """Run the program once: its picture, or None and what went wrong, in words and with a way out."""
    picture, words, pixels = model_files()
    with open(os.path.join(folder, "description.txt"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(as_plain_words(text))
    made = os.path.join(folder, "made.png")
    try:
        done = subprocess.run(
            [*start, "--diffusion-model", picture, "--llm", words, "--vae", pixels, "--mmap", "--prompt-file", "description.txt",
             "-W", str(width), "-H", str(height), "--steps", str(steps), "--cfg-scale", "1", "--seed", str(seed),
             "--disable-image-metadata", "-o", "made.png"],         # no folder: the program reads signs such as %d in it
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


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(f"{NAME} does not implement {params['capability']}")
    settings = params.get("settings") or {}
    width, height = settings.get("width", 512), settings.get("height", 512)
    text = description(params["inputs"]["text"]["path"])
    across, down = (-(-side // GRID) * GRID for side in (width, height))
    order = text, across, down, STEPS[settings.get("quality", "quick")], settings.get("seed", 0)
    troubles = []
    with tempfile.TemporaryDirectory(dir=params["output_dir"]) as folder:
        for start in programs():        # a graphics chip can be too small, busy or have an old driver
            image, trouble = draw(start, *order, folder)
            if image is not None:
                break
            troubles.append(trouble)
    if image is None:
        reasons = list(dict.fromkeys(reason for reason, _ in troubles))
        raise Stop("provider.failed", "no picture could be made: " + "; then, on the processor: ".join(reasons), troubles[-1][1])
    left, top = (across - width) // 2, (down - height) // 2
    path = os.path.join(params["output_dir"], "picture.png")
    notes = PngImagePlugin.PngInfo()
    notes.add_itxt("XML:com.adobe.xmp", MADE_BY_AI)
    image.crop((left, top, left + width, top + height)).save(path, pnginfo=notes)
    return {"outputs": {"image": {"path": path, "format": "png", "props": {"width": width, "height": height}}}}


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
                reply["result"] = {"provider": NAME, "bindings": [CAPABILITY + "@1"]}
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
