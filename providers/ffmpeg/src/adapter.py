"""FFmpeg provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

Calls the bundled FFmpeg binary strictly as a separate subprocess (process boundary for LGPL/GPL).
Knows only FFmpeg and the protocol; knows nothing about the rest of CreativeWorkshop.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

import imageio_ffmpeg

PROVIDER = "ffmpeg"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


# ---------------------------------------------------------------- helpers

def _ffmpeg_version():
    out = subprocess.check_output([FFMPEG, "-version"], text=True, encoding="utf-8", errors="replace",
                                  stderr=subprocess.STDOUT)
    m = re.search(r"ffmpeg version (\S+)", out)
    return m.group(1) if m else "9.0"


def _run(args):
    cmd = [FFMPEG, "-hide_banner", "-y", "-nostdin"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {tail}")
    return proc.stderr


def _probe(path):
    """Extract duration, resolution, sample rate, and stream presence via `ffmpeg -i`."""
    proc = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    text = proc.stderr or ""
    info = {"duration": 0.0, "width": 0, "height": 0, "sample_rate": 44100, "has_video": False, "has_audio": False}
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    vm = re.search(r"Stream #\d+:\d+[^:]*: Video:.*?,\s*(\d{2,5})x(\d{2,5})", text)
    if vm:
        info["has_video"] = True
        info["width"], info["height"] = int(vm.group(1)), int(vm.group(2))
    am = re.search(r"Stream #\d+:\d+[^:]*: Audio:.*?,\s*(\d+)\s*Hz", text)
    if am:
        info["has_audio"] = True
        info["sample_rate"] = int(am.group(1))
    return info


def _png_props(path):
    with open(path, "rb") as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return {"width": w, "height": h, "format": "png"}


def _even(n):
    n = max(2, int(round(n)))
    return n if n % 2 == 0 else n - 1


def _atempo_chain(factor):
    """Chain atempo filters since each stage supports [0.5, 100.0]."""
    parts = []
    f = float(factor)
    while f < 0.5:
        parts.append("atempo=0.5")
        f /= 0.5
    while f > 2.0:
        parts.append("atempo=2.0")
        f /= 2.0
    parts.append(f"atempo={f:.6f}")
    return ",".join(parts)


def _audio_out(path, fmt="wav"):
    info = _probe(path)
    return {"path": path, "format": fmt, "props": {"duration": round(info["duration"], 3),
                                                   "sample_rate": info["sample_rate"], "format": fmt}}


def _video_out(path, fmt="mp4"):
    info = _probe(path)
    return {"path": path, "format": fmt, "props": {"width": info["width"], "height": info["height"],
                                                   "duration": round(info["duration"], 3),
                                                   "has_audio": info["has_audio"], "format": fmt}}


def _audio_filter(inp, af, out_dir, name="audio"):
    out = os.path.join(out_dir, f"{name}.wav")
    _run(["-i", inp, "-vn", "-af", af, "-c:a", "pcm_s16le", out])
    return _audio_out(out, "wav")


def _video_encode_args(fmt="mp4", crf=23, preset="fast"):
    if fmt == "webm":
        return ["-c:v", "libvpx-vp9", "-crf", str(crf), "-b:v", "0", "-cpu-used", "5", "-c:a", "libopus"]
    extra = ["-movflags", "+faststart"] if fmt in ("mp4", "mov") else []
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k"] + extra


# ---------------------------------------------------------------- audio handlers

def audio_analyze_loudness(inp, s, out_dir):
    stderr = _run(["-i", inp, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.DOTALL)
    parsed = json.loads(match.group(0)) if match else {}
    data = {
        "integrated_lufs": parsed.get("input_i"),
        "true_peak_dbtp": parsed.get("input_tp"),
        "loudness_range_lu": parsed.get("input_lra"),
        "threshold_lufs": parsed.get("input_thresh"),
        "duration": round(_probe(inp)["duration"], 3),
    }
    path = os.path.join(out_dir, "loudness.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"loudness": {"path": path, "format": "json", "props": data}}


def audio_analyze_silence(inp, s, out_dir):
    thr = float(s.get("threshold_db", -40))
    dur = float(s.get("min_duration", 0.25))
    stderr = _run(["-i", inp, "-af", f"silencedetect=noise={thr}dB:d={dur}", "-f", "null", "-"])
    silences = []
    cur_start = None
    for line in stderr.splitlines():
        ms = re.search(r"silence_start:\s*([0-9.eE+-]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        me = re.search(r"silence_end:\s*([0-9.eE+-]+)\s*\|\s*silence_duration:\s*([0-9.eE+-]+)", line)
        if me:
            end_t, d_t = float(me.group(1)), float(me.group(2))
            silences.append({"start": round(cur_start if cur_start is not None else max(0.0, end_t - d_t), 4),
                             "end": round(end_t, 4), "duration": round(d_t, 4)})
            cur_start = None
    if cur_start is not None:
        total = _probe(inp)["duration"]
        silences.append({"start": round(cur_start, 4), "end": round(total, 4), "duration": round(max(0.0, total - cur_start), 4)})
    data = {"count": len(silences), "silences": silences}
    path = os.path.join(out_dir, "silences.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"silences": {"path": path, "format": "json", "props": {"count": len(silences)}}}


def audio_analyze_spectrogram(inp, s, out_dir):
    w, h = int(s.get("width", 800)), int(s.get("height", 400))
    legend = 1 if s.get("legend", True) else 0
    out = os.path.join(out_dir, "spectrogram.png")
    vf = f"showspectrumpic=s={w}x{h}:legend={legend},scale={w}:{h}"
    _run(["-i", inp, "-lavfi", vf, "-frames:v", "1", out])
    return {"image": {"path": out, "format": "png", "props": _png_props(out)}}


def audio_analyze_waveform(inp, s, out_dir):
    w, h = int(s.get("width", 800)), int(s.get("height", 240))
    color = str(s.get("color", "#7C5CFF")).strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", color):
        color = "7C5CFF"
    out = os.path.join(out_dir, "waveform.png")
    _run(["-i", inp, "-lavfi", f"showwavespic=s={w}x{h}:colors=0x{color}", "-frames:v", "1", out])
    return {"image": {"path": out, "format": "png", "props": _png_props(out)}}


def audio_edit_fade(inp, s, out_dir):
    fi, fo = float(s.get("fade_in", 0.25)), float(s.get("fade_out", 0.25))
    curve = s.get("curve", "tri")
    dur = _probe(inp)["duration"]
    filters = []
    if fi > 0:
        filters.append(f"afade=t=in:st=0:d={fi}:curve={curve}")
    if fo > 0:
        st = max(0.0, dur - fo)
        filters.append(f"afade=t=out:st={st:.4f}:d={fo}:curve={curve}")
    af = ",".join(filters) if filters else "anull"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_edit_pitch_shift(inp, s, out_dir):
    semi = float(s.get("semitones", 2))
    sr = _probe(inp)["sample_rate"] or 44100
    ratio = 2.0 ** (semi / 12.0)
    af = f"asetrate={sr * ratio:.2f},aresample={sr},{_atempo_chain(1.0 / ratio)}"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_edit_remove_silence(inp, s, out_dir):
    thr = float(s.get("threshold_db", -45))
    dur = float(s.get("min_duration", 0.3))
    af = f"silenceremove=start_periods=1:start_threshold={thr}dB:stop_periods=-1:stop_duration={dur}:stop_threshold={thr}dB"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_edit_tempo(inp, s, out_dir):
    return {"audio": _audio_filter(inp, _atempo_chain(float(s.get("factor", 1.25))), out_dir)}


def _trim_times(s):
    start = float(s.get("start", 0.0))
    end = float(s.get("end", 1.0))
    if end and end <= start:
        raise ValueError("end must be greater than start or 0 to keep the remainder")
    return start, end


def audio_edit_trim(inp, s, out_dir):
    start, end = _trim_times(s)
    out = os.path.join(out_dir, "audio.wav")
    args = ["-i", inp, "-vn", "-ss", str(start)]
    if end > start:
        args += ["-to", str(end)]
    args += ["-c:a", "pcm_s16le", out]
    _run(args)
    return {"audio": _audio_out(out, "wav")}


def audio_effects_distort(inp, s, out_dir):
    mode = s.get("mode", "softclip")
    amt = float(s.get("amount", 0.5))
    if mode == "bitcrush":
        bits = max(2, min(14, round(14 - amt * 10)))
        af = f"acrusher=bits={bits}:mode=log:aa=1"
    else:
        gain = 1.0 + amt * 6.0
        af = f"volume={gain:.2f},asoftclip=type=tanh"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_effects_echo(inp, s, out_dir):
    delay = int(s.get("delay_ms", 250))
    decay = float(s.get("decay", 0.4))
    af = f"aecho=0.8:0.88:{delay}:{decay}"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_effects_modulate(inp, s, out_dir):
    eff = s.get("effect", "chorus")
    d = float(s.get("depth", 0.5))
    table = {
        "chorus": f"chorus=0.7:0.9:40|55:0.4|0.32:0.25|0.4:{d * 2:.2f}|{d * 2.5:.2f}",
        "flanger": f"flanger=delay=5:depth={max(0.5, d * 8):.2f}:regen=20:width=71:speed=0.5",
        "phaser": f"aphaser=in_gain=0.7:out_gain=0.8:delay=3.0:decay={max(0.1, d * 0.6):.2f}:speed=0.5",
        "tremolo": f"tremolo=f=5.0:d={d:.2f}",
        "vibrato": f"vibrato=f=5.0:d={d:.2f}",
    }
    return {"audio": _audio_filter(inp, table[eff], out_dir)}


def audio_effects_reverb(inp, s, out_dir):
    room = s.get("room", "medium")
    wet = float(s.get("wet", 0.35))
    delays = {"small": "35|55|75", "medium": "60|105|160|220", "hall": "95|160|245|340"}[room]
    decays = {"small": f"{wet:.2f}|{wet * 0.7:.2f}|{wet * 0.45:.2f}",
              "medium": f"{wet:.2f}|{wet * 0.75:.2f}|{wet * 0.5:.2f}|{wet * 0.3:.2f}",
              "hall": f"{wet:.2f}|{wet * 0.8:.2f}|{wet * 0.6:.2f}|{wet * 0.4:.2f}"}[room]
    return {"audio": _audio_filter(inp, f"aecho=0.8:0.9:{delays}:{decays}", out_dir)}


def audio_format_channels(inp, s, out_dir):
    ch = int(s.get("channels", 1))
    out = os.path.join(out_dir, "audio.wav")
    _run(["-i", inp, "-vn", "-ac", str(ch), "-c:a", "pcm_s16le", out])
    return {"audio": _audio_out(out, "wav")}


AUDIO_CODECS = {
    "wav": ("pcm_s16le", False),
    "flac": ("flac", False),
    "mp3": ("libmp3lame", True),
    "ogg": ("libvorbis", True),
    "opus": ("libopus", True),
    "m4a": ("aac", True),
}


def audio_format_convert(inp, s, out_dir):
    fmt = s.get("format", "mp3")
    bitrate = str(s.get("bitrate", "192k"))
    codec, lossy = AUDIO_CODECS[fmt]
    out = os.path.join(out_dir, f"audio.{fmt}")
    args = ["-i", inp, "-vn", "-c:a", codec]
    if lossy:
        args += ["-b:a", bitrate]
    args.append(out)
    _run(args)
    return {"audio": _audio_out(out, fmt)}


def audio_format_resample(inp, s, out_dir):
    sr = int(s.get("sample_rate", 44100))
    return {"audio": _audio_filter(inp, f"aresample={sr}", out_dir)}


def audio_master_compress(inp, s, out_dir):
    thr = 10.0 ** (float(s.get("threshold_db", -18)) / 20.0)
    ratio = float(s.get("ratio", 4))
    atk = float(s.get("attack_ms", 20))
    rel = float(s.get("release_ms", 250))
    af = f"acompressor=threshold={thr:.5f}:ratio={ratio}:attack={atk}:release={rel}"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_master_eq(inp, s, out_dir):
    parts = []
    hp = int(s.get("highpass_hz", 80))
    lp = int(s.get("lowpass_hz", 0))
    bass = float(s.get("bass_db", 0))
    treble = float(s.get("treble_db", 0))
    if hp > 0:
        parts.append(f"highpass=f={hp}")
    if lp > 0:
        parts.append(f"lowpass=f={lp}")
    if bass != 0:
        parts.append(f"bass=g={bass}")
    if treble != 0:
        parts.append(f"treble=g={treble}")
    af = ",".join(parts) if parts else "anull"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_master_limit(inp, s, out_dir):
    ceiling = max(0.0625, min(1.0, 10.0 ** (float(s.get("ceiling_db", -1.0)) / 20.0)))
    return {"audio": _audio_filter(inp, f"alimiter=limit={ceiling:.5f}:level=disabled", out_dir)}


def audio_master_normalize(inp, s, out_dir):
    target = float(s.get("target_lufs", -16.0))
    tp = float(s.get("true_peak_db", -1.5))
    lra = float(s.get("lra", 11.0))
    af = f"loudnorm=I={target}:TP={tp}:LRA={lra}"
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_mix_volume(inp, s, out_dir):
    gain = float(s.get("gain_db", 3.0))
    pan = float(s.get("pan", 0.0))
    parts = [f"volume={gain}dB"]
    if pan != 0.0:
        parts.append(f"stereotools=balance_out={pan:.3f}")
    return {"audio": _audio_filter(inp, ",".join(parts), out_dir)}


def audio_restore_declick(inp, s, out_dir):
    thr = float(s.get("threshold", 2.0))
    return {"audio": _audio_filter(inp, f"adeclick=t={thr}", out_dir)}


def audio_restore_dehum(inp, s, out_dir):
    base = int(s.get("frequency", 60))
    harmonics = int(s.get("harmonics", 4))
    af = ",".join(f"bandreject=f={base * k}:width_type=q:w=30" for k in range(1, harmonics + 1))
    return {"audio": _audio_filter(inp, af, out_dir)}


def audio_restore_denoise(inp, s, out_dir):
    nr = float(s.get("reduction_db", 12))
    nf = float(s.get("noise_floor_db", -50))
    return {"audio": _audio_filter(inp, f"afftdn=nr={nr}:nf={nf}", out_dir)}


def audio_synthesize_tone(spec_path, s, out_dir):
    with open(spec_path, encoding="utf-8") as f:
        overrides = json.load(f)
    if not isinstance(overrides, dict):
        raise ValueError("tone spec must be a JSON object")
    wf = str(overrides.get("waveform", s.get("waveform", "sine")))
    if wf not in ("sine", "white", "pink", "brown", "silence"):
        raise ValueError(f"invalid waveform {wf!r}")
    freq = float(overrides.get("frequency", s.get("frequency", 440)))
    dur = float(overrides.get("duration", s.get("duration", 1.0)))
    sr = int(overrides.get("sample_rate", s.get("sample_rate", 44100)))
    if not 0.1 <= dur <= 300:
        raise ValueError("duration must be between 0.1 and 300 seconds")
    if not 20 <= freq <= 20000:
        raise ValueError("frequency must be between 20 and 20000 Hz")
    if not 8000 <= sr <= 96000:
        raise ValueError("sample_rate must be between 8000 and 96000 Hz")

    if wf == "sine":
        src = f"sine=frequency={freq}:sample_rate={sr}:duration={dur}"
    elif wf == "silence":
        src = f"anullsrc=r={sr}:cl=mono"
    else:
        src = f"anoisesrc=color={wf}:sample_rate={sr}:duration={dur}:amplitude=0.3:seed=0"
    out = os.path.join(out_dir, "tone.wav")
    args = ["-f", "lavfi", "-i", src]
    if wf == "silence":
        args += ["-t", str(dur)]
    args += ["-c:a", "pcm_s16le", out]
    _run(args)
    return {"audio": _audio_out(out, "wav")}


# ---------------------------------------------------------------- video & subtitle handlers

def video_analyze_detect_scenes(inp, s, out_dir):
    threshold = float(s.get("threshold", 10))
    filters = (f"scale=320:180,format=yuv420p,settb=AVTB,scdet=threshold={threshold},"
               "metadata=add:key=lavfi.scd.time:value=start:enable='not(n)',"
               r"metadata=print:key=lavfi.scd.time:file='pipe\:2'")
    stderr = _run(["-loglevel", "error", "-xerror", "-abort_on", "empty_output",
                   "-reinit_filter", "0", "-i", inp, "-map", "0:V:0", "-vf", filters, "-f", "null", "-"])
    frames = re.findall(r"pts:(-?\d+).*\nlavfi\.scd\.time=(\S+)", stderr)
    if not frames or frames[0][1] != "start":
        raise RuntimeError("Missing timestamp for the first video frame")
    start_us = int(frames[0][0])
    cuts = [(int(pts) - start_us) / 1_000_000 for pts, tag in frames if tag != "start"]
    path = os.path.join(out_dir, "cuts.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"count": len(cuts), "cuts_seconds": cuts}, f, indent=2)
    return {"cuts": {"path": path, "format": "json", "props": {"count": len(cuts)}}}


def video_audio_extract(inp, s, out_dir):
    fmt = s.get("format", "wav")
    codec, lossy = AUDIO_CODECS[fmt]
    out = os.path.join(out_dir, f"audio.{fmt}")
    args = ["-i", inp, "-vn", "-c:a", codec]
    if lossy:
        args += ["-b:a", "192k"]
    args.append(out)
    _run(args)
    return {"audio": _audio_out(out, fmt)}


def video_audio_mute(inp, s, out_dir):
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-an", "-c:v", "copy", "-movflags", "+faststart", out])
    return {"video": _video_out(out, "mp4")}


def video_color_adjust(inp, s, out_dir):
    br = float(s.get("brightness", 0.0))
    ct = float(s.get("contrast", 1.0))
    sat = float(s.get("saturation", 1.0))
    gam = float(s.get("gamma", 1.0))
    hue = float(s.get("hue", 0.0))
    vf = [f"eq=brightness={br}:contrast={ct}:saturation={sat}:gamma={gam}"]
    if hue != 0.0:
        vf.append(f"hue=h={hue}")
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", ",".join(vf)] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_effects_fade(inp, s, out_dir):
    fi, fo = float(s.get("fade_in", 0.4)), float(s.get("fade_out", 0.4))
    info = _probe(inp)
    dur = info["duration"]
    vf, af = [], []
    if fi > 0:
        vf.append(f"fade=t=in:st=0:d={fi}")
        af.append(f"afade=t=in:st=0:d={fi}")
    if fo > 0:
        st = max(0.0, dur - fo)
        vf.append(f"fade=t=out:st={st:.4f}:d={fo}")
        af.append(f"afade=t=out:st={st:.4f}:d={fo}")
    out = os.path.join(out_dir, "video.mp4")
    args = ["-i", inp]
    if vf:
        args += ["-vf", ",".join(vf)]
    if info["has_audio"] and af:
        args += ["-af", ",".join(af)]
    args += _video_encode_args() + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_encode_change_fps(inp, s, out_dir):
    fps = float(s.get("fps", 24))
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", f"fps={fps}"] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_encode_compress(inp, s, out_dir):
    crf = int(s.get("crf", 28))
    preset = s.get("preset", "fast")
    max_w = int(s.get("max_width", 0))
    out = os.path.join(out_dir, "video.mp4")
    args = ["-i", inp]
    if max_w > 0:
        args += ["-vf", f"scale='min({max_w},iw)':-2:flags=lanczos"]
    args += _video_encode_args("mp4", crf=crf, preset=preset) + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_format_convert(inp, s, out_dir):
    fmt = s.get("format", "mp4")
    crf = int(s.get("crf", 23))
    out = os.path.join(out_dir, f"video.{fmt}")
    _run(["-i", inp] + _video_encode_args(fmt, crf=crf) + [out])
    return {"video": _video_out(out, fmt)}


def video_format_to_animation(inp, s, out_dir):
    fmt = s.get("format", "gif")
    fps = int(s.get("fps", 12))
    width = int(s.get("width", 320))
    out = os.path.join(out_dir, f"animation.{fmt}")
    if fmt == "gif":
        vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"
        _run(["-i", inp, "-vf", vf, "-loop", "0", out])
    elif fmt == "webp":
        _run(["-i", inp, "-vf", f"fps={fps},scale={width}:-1:flags=lanczos",
              "-c:v", "libwebp", "-loop", "0", "-quality", "75", "-an", out])
    else:
        _run(["-i", inp, "-vf", f"fps={fps},scale={width}:-1:flags=lanczos", "-plays", "0", "-f", "apng", "-an", out])
    return {"image": {"path": out, "format": fmt, "props": {"format": fmt, "fps": fps, "width": width}}}


def video_frames_contact_sheet(inp, s, out_dir):
    cols = int(s.get("columns", 3))
    rows = int(s.get("rows", 2))
    tw = int(s.get("tile_width", 160))
    total_tiles = max(1, cols * rows)
    dur = max(0.2, _probe(inp)["duration"])
    out = os.path.join(out_dir, "contact-sheet.png")
    vf = f"fps={total_tiles}/{dur},scale={tw}:-1:flags=lanczos,tile={cols}x{rows}"
    _run(["-i", inp, "-vf", vf, "-frames:v", "1", out])
    return {"image": {"path": out, "format": "png", "props": _png_props(out)}}


def video_frames_thumbnail(inp, s, out_dir):
    t = float(s.get("time", -1))
    width = int(s.get("width", 0))
    out = os.path.join(out_dir, "thumbnail.png")
    vf_parts = []
    args = []
    if t >= 0:
        args += ["-ss", str(t), "-i", inp]
    else:
        args += ["-i", inp]
        vf_parts.append("thumbnail=n=30")
    if width > 0:
        vf_parts.append(f"scale={width}:-1:flags=lanczos")
    if vf_parts:
        args += ["-vf", ",".join(vf_parts)]
    args += ["-frames:v", "1", out]
    _run(args)
    return {"image": {"path": out, "format": "png", "props": _png_props(out)}}


def video_stabilize_deshake(inp, s, out_dir):
    rx, ry = int(s.get("rx", 16)), int(s.get("ry", 16))
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", f"deshake=rx={rx}:ry={ry}"] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_subtitle_convert(inp, s, out_dir):
    fmt = s.get("format", "vtt")
    codec = {"srt": "srt", "vtt": "webvtt", "ass": "ass"}[fmt]
    out = os.path.join(out_dir, f"subtitles.{fmt}")
    _run(["-i", inp, "-c:s", codec, out])
    return {"subtitle": {"path": out, "format": fmt, "props": {"format": fmt}}}


def video_timeline_change_speed(inp, s, out_dir):
    factor = float(s.get("factor", 1.5))
    info = _probe(inp)
    out = os.path.join(out_dir, "video.mp4")
    args = ["-i", inp, "-vf", f"setpts=PTS/{factor:.6f}"]
    if info["has_audio"]:
        args += ["-af", _atempo_chain(factor)]
    args += _video_encode_args() + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_timeline_cut_out(inp, s, out_dir):
    start = float(s.get("start", 0.5))
    end = float(s.get("end", 1.0))
    if end <= start:
        raise ValueError("end must be greater than start")
    info = _probe(inp)
    out = os.path.join(out_dir, "video.mp4")
    if info["has_audio"]:
        fc = (f"[0:v]trim=0:{start},setpts=PTS-STARTPTS[v0];"
              f"[0:v]trim={end},setpts=PTS-STARTPTS[v1];"
              f"[0:a]atrim=0:{start},asetpts=PTS-STARTPTS[a0];"
              f"[0:a]atrim={end},asetpts=PTS-STARTPTS[a1];"
              f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]")
        _run(["-i", inp, "-filter_complex", fc, "-map", "[v]", "-map", "[a]"] + _video_encode_args() + [out])
    else:
        fc = (f"[0:v]trim=0:{start},setpts=PTS-STARTPTS[v0];"
              f"[0:v]trim={end},setpts=PTS-STARTPTS[v1];"
              f"[v0][v1]concat=n=2:v=1:a=0[v]")
        _run(["-i", inp, "-filter_complex", fc, "-map", "[v]"] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_timeline_trim(inp, s, out_dir):
    start, end = _trim_times(s)
    out = os.path.join(out_dir, "video.mp4")
    args = ["-ss", str(start), "-i", inp]
    if end > start:
        args += ["-t", f"{end - start:.4f}"]
    args += _video_encode_args() + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_transform_crop(inp, s, out_dir):
    info = _probe(inp)
    w = _even(min(int(s.get("width", 120)), info["width"] or int(s.get("width", 120))))
    h = _even(min(int(s.get("height", 90)), info["height"] or int(s.get("height", 90))))
    x, y = int(s.get("x", -1)), int(s.get("y", -1))
    x_expr = "(iw-ow)/2" if x < 0 else str(x)
    y_expr = "(ih-oh)/2" if y < 0 else str(y)
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", f"crop={w}:{h}:{x_expr}:{y_expr}"] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_transform_reframe(inp, s, out_dir):
    aspect_str = str(s.get("aspect", "9:16")).strip()
    if ":" in aspect_str:
        aw, ah = (float(p) for p in aspect_str.split(":", 1))
        ratio = aw / ah
    else:
        ratio = float(aspect_str)
    if ratio <= 0:
        raise ValueError(f"invalid aspect ratio {aspect_str!r}")
    tw = _even(int(s.get("width", 360)))
    th = _even(tw / ratio)
    mode = s.get("mode", "crop")
    out = os.path.join(out_dir, "video.mp4")
    if mode == "pad":
        vf = f"scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos,pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black"
        _run(["-i", inp, "-vf", vf] + _video_encode_args() + [out])
    elif mode == "blur":
        fc = (f"[0:v]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},gblur=sigma=24[bg];"
              f"[0:v]scale={tw}:{th}:force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
        args = ["-i", inp, "-filter_complex", fc, "-map", "[v]", "-map", "0:a?"] + _video_encode_args() + [out]
        _run(args)
    else:
        vf = f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos,crop={tw}:{th}"
        _run(["-i", inp, "-vf", vf] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_transform_rotate(inp, s, out_dir):
    mode = s.get("mode", "cw90")
    vf = {"cw90": "transpose=1", "ccw90": "transpose=2", "180": "hflip,vflip",
          "hflip": "hflip", "vflip": "vflip"}[mode]
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", vf] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def video_transform_scale(inp, s, out_dir):
    w = int(s.get("width", 120))
    h = int(s.get("height", 0))
    factor = float(s.get("factor", 0))
    if w > 0 and h > 0:
        expr = f"{_even(w)}:{_even(h)}"
    elif w > 0:
        expr = f"{_even(w)}:-2"
    elif h > 0:
        expr = f"-2:{_even(h)}"
    elif factor > 0:
        info = _probe(inp)
        expr = f"{_even((info['width'] or 160) * factor)}:{_even((info['height'] or 120) * factor)}"
    else:
        raise ValueError("provide width, height, or factor")
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", f"scale={expr}:flags=lanczos"] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def _pack_zip(stage_dir, zip_path, manifest=None):
    names = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(os.listdir(stage_dir)):
            full = os.path.join(stage_dir, fname)
            if not os.path.isfile(full):
                continue
            info = zipfile.ZipInfo(fname, date_time=(2020, 1, 1, 0, 0, 0))
            with open(full, "rb") as src:
                zf.writestr(info, src.read())
            names.append(fname)
        if manifest is not None:
            info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
            zf.writestr(info, json.dumps({**manifest, "files": names}, indent=2).encode("utf-8"))
    return names


def _system_font():
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _ff_escape(text):
    return str(text).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%")


def audio_edit_split(inp, s, out_dir):
    seg = max(0.25, float(s.get("segment_seconds", 1.0)))
    fmt = str(s.get("format", "wav")).lower()
    codec, lossy = AUDIO_CODECS[fmt]
    stage = tempfile.mkdtemp(dir=out_dir)
    try:
        pattern = os.path.join(stage, f"part_%04d.{fmt}")
        args = ["-i", inp, "-vn", "-f", "segment", "-segment_time", f"{seg:.3f}", "-c:a", codec]
        if lossy:
            args += ["-b:a", "192k"]
        args.append(pattern)
        _run(args)
        out = os.path.join(out_dir, "audio-parts.zip")
        files = _pack_zip(stage, out, {"segment_seconds": seg, "format": fmt})
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"archive": {"path": out, "format": "zip",
                        "props": {"format": "zip", "count": len(files), "bytes": os.path.getsize(out)}}}


def video_frames_extract(inp, s, out_dir):
    fps = float(s.get("fps", 2.0))
    fmt = str(s.get("format", "png")).lower()
    max_frames = int(s.get("max_frames", 24))
    stage = tempfile.mkdtemp(dir=out_dir)
    try:
        pattern = os.path.join(stage, f"frame_%04d.{fmt}")
        _run(["-i", inp, "-vf", f"fps={fps}", "-frames:v", str(max_frames), pattern])
        out = os.path.join(out_dir, "frames.zip")
        files = _pack_zip(stage, out, {"fps": fps, "format": fmt})
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"archive": {"path": out, "format": "zip",
                        "props": {"format": "zip", "count": len(files), "bytes": os.path.getsize(out)}}}


def video_timeline_split(inp, s, out_dir):
    seg = max(0.5, float(s.get("segment_seconds", 1.0)))
    stage = tempfile.mkdtemp(dir=out_dir)
    try:
        pattern = os.path.join(stage, "clip_%04d.mp4")
        args = ["-i", inp, "-f", "segment", "-segment_time", f"{seg:.3f}", "-reset_timestamps", "1",
                "-force_key_frames", f"expr:gte(t,n_forced*{seg:.3f})"]
        args += _video_encode_args("mp4") + [pattern]
        _run(args)
        out = os.path.join(out_dir, "video-parts.zip")
        files = _pack_zip(stage, out, {"segment_seconds": seg})
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"archive": {"path": out, "format": "zip",
                        "props": {"format": "zip", "count": len(files), "bytes": os.path.getsize(out)}}}


def video_composite_text_overlay(inp, s, out_dir):
    text = _ff_escape(s.get("text", "Sample Title"))
    size = int(s.get("font_size", 28))
    color = str(s.get("color", "white")).strip() or "white"
    box_color = str(s.get("box_color", "black@0.5")).strip()
    pos = s.get("position", "bottom")
    m = int(s.get("margin", 16))
    coords = {
        "top": (f"(w-text_w)/2", str(m)),
        "center": ("(w-text_w)/2", "(h-text_h)/2"),
        "bottom": ("(w-text_w)/2", f"h-text_h-{m}"),
        "top-left": (str(m), str(m)),
        "bottom-right": (f"w-text_w-{m}", f"h-text_h-{m}"),
    }
    x_expr, y_expr = coords[pos]
    parts = [f"text='{text}'", f"fontsize={size}", f"fontcolor={color}", f"x={x_expr}", f"y={y_expr}"]
    font = _system_font()
    if font:
        ff_font = font.replace("\\", "/").replace(":", "\\:")
        parts.insert(0, f"fontfile='{ff_font}'")
    if box_color:
        parts += ["box=1", f"boxcolor={box_color}", "boxborderw=8"]
    out = os.path.join(out_dir, "video.mp4")
    _run(["-i", inp, "-vf", "drawtext=" + ":".join(parts)] + _video_encode_args() + [out])
    return {"video": _video_out(out, "mp4")}


def _parse_srt_time(ts):
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def _parse_subtitles(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        raw = f.read()
    cues = []
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines or lines[0].upper().startswith("WEBVTT"):
            continue
        t_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if t_idx is None:
            continue
        start_s, end_s = lines[t_idx].split("-->", 1)
        start = _parse_srt_time(start_s)
        end = _parse_srt_time(end_s.split()[0])
        text = " ".join(re.sub(r"<[^>]+>", "", ln) for ln in lines[t_idx + 1:]).strip()
        if text:
            cues.append((start, end, text))
    return cues


def video_timeline_concat(inp, s, out_dir):
    extras = [p.strip() for p in str(s.get("extra_videos") or "").split(",") if p.strip()]
    clips = [inp] + (extras if extras else [inp])
    for c in clips:
        if not os.path.isfile(c):
            raise FileNotFoundError(f"video not found: {c}")
    info0 = _probe(clips[0])
    w = max(2, (info0["width"] or 320) // 2 * 2)
    h = max(2, (info0["height"] or 240) // 2 * 2)
    all_audio = all(_probe(c)["has_audio"] for c in clips)
    args = []
    for c in clips:
        args += ["-i", c]
    filters = []
    v_labels = []
    for idx in range(len(clips)):
        filters.append(f"[{idx}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{idx}]")
        v_labels.append(f"[v{idx}]")
        if all_audio:
            v_labels.append(f"[{idx}:a]")
    a_flag = 1 if all_audio else 0
    out_pads = "[vout][aout]" if all_audio else "[vout]"
    filters.append(f"{''.join(v_labels)}concat=n={len(clips)}:v=1:a={a_flag}{out_pads}")
    out = os.path.join(out_dir, "concat.mp4")
    args += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
    if all_audio:
        args += ["-map", "[aout]"]
    else:
        args += ["-an"]
    args += _video_encode_args("mp4") + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_composite_overlay(inp, s, out_dir):
    ov_path = str(s.get("overlay_path") or "").strip() or inp
    if not os.path.isfile(ov_path):
        raise FileNotFoundError(f"overlay not found: {ov_path}")
    pos = str(s.get("position", "bottom-right"))
    scale_frac = float(s.get("scale", 0.25))
    m = int(s.get("margin", 16))
    info = _probe(inp)
    ov_w = max(16, int(round((info["width"] or 320) * scale_frac)) // 2 * 2)
    coords = {
        "center": ("(W-w)/2", "(H-h)/2"),
        "top-left": (str(m), str(m)),
        "top-right": (f"W-w-{m}", str(m)),
        "bottom-left": (str(m), f"H-h-{m}"),
        "bottom-right": (f"W-w-{m}", f"H-h-{m}"),
    }
    ox, oy = coords[pos]
    out = os.path.join(out_dir, "overlay.mp4")
    fc = f"[1:v]scale={ov_w}:-2[ov];[0:v][ov]overlay={ox}:{oy}:shortest=1[v]"
    args = ["-i", inp, "-i", ov_path, "-filter_complex", fc, "-map", "[v]"]
    if info["has_audio"]:
        args += ["-map", "0:a?"]
    args += _video_encode_args("mp4") + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_subtitle_burn_in(inp, s, out_dir):
    sub_path = str(s.get("subtitles_path") or "").strip()
    size = int(s.get("font_size", 24))
    if sub_path:
        cues = _parse_subtitles(sub_path)
    else:
        dur = max(0.5, _probe(inp)["duration"] or 2.0)
        cues = [(0.0, dur, str(s.get("text", "Sample caption")))]
    if not cues:
        cues = [(0.0, 2.0, " ")]
    font = _system_font()
    ff_font = font.replace("\\", "/").replace(":", "\\:") if font else ""
    draw_filters = []
    for start, end, text in cues[:80]:
        esc = _ff_escape(text)
        parts = [f"text='{esc}'", f"fontsize={size}", "fontcolor=white", "box=1",
                 "boxcolor=black@0.55", "boxborderw=6", "x=(w-text_w)/2", "y=h-text_h-18",
                 f"enable='between(t,{start:.3f},{end:.3f})'"]
        if ff_font:
            parts.insert(0, f"fontfile='{ff_font}'")
        draw_filters.append("drawtext=" + ":".join(parts))
    out = os.path.join(out_dir, "subtitled.mp4")
    _run(["-i", inp, "-vf", ",".join(draw_filters)] + _video_encode_args("mp4") + [out])
    return {"video": _video_out(out, "mp4")}


def video_color_apply_lut(inp, s, out_dir):
    lut_path = str(s.get("lut_path") or "").strip()
    intensity = max(0.0, min(1.0, float(s.get("intensity", 1.0))))
    if not lut_path:
        lut_path = os.path.join(out_dir, "default_warm.cube")
        with open(lut_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(
                "TITLE \"Default Warm\"\nLUT_3D_SIZE 2\n"
                "0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 0.96 0.0\n1.0 0.96 0.0\n"
                "0.0 0.0 0.92\n1.0 0.0 0.92\n0.0 0.96 0.92\n1.0 0.96 0.92\n"
            )
    if not os.path.isfile(lut_path):
        raise FileNotFoundError(f"LUT file not found: {lut_path}")
    ff_lut = lut_path.replace("\\", "/").replace(":", "\\:")
    out = os.path.join(out_dir, "graded.mp4")
    if intensity >= 0.999:
        vf = f"lut3d=file='{ff_lut}'"
        _run(["-i", inp, "-vf", vf] + _video_encode_args("mp4") + [out])
    else:
        fc = f"[0:v]split[orig][grade];[grade]lut3d=file='{ff_lut}'[graded];[graded][orig]blend=all_expr='A*{intensity:.3f}+B*{1.0 - intensity:.3f}'[v]"
        args = ["-i", inp, "-filter_complex", fc, "-map", "[v]"]
        if _probe(inp)["has_audio"]:
            args += ["-map", "0:a?"]
        args += _video_encode_args("mp4") + [out]
        _run(args)
    return {"video": _video_out(out, "mp4")}


def video_composite_stack(inp, s, out_dir):
    second = str(s.get("second_video") or "").strip() or inp
    if not os.path.isfile(second):
        raise FileNotFoundError(f"second video not found: {second}")
    layout = str(s.get("layout", "horizontal")).lower()
    info = _probe(inp)
    w = max(2, (info["width"] or 320) // 2 * 2)
    h = max(2, (info["height"] or 240) // 2 * 2)
    stack_op = "vstack" if layout == "vertical" else "hstack"
    fc = (f"[0:v]scale={w}:{h},setsar=1[v0];"
          f"[1:v]scale={w}:{h},setsar=1[v1];"
          f"[v0][v1]{stack_op}=inputs=2:shortest=1[v]")
    out = os.path.join(out_dir, "stacked.mp4")
    args = ["-i", inp, "-i", second, "-filter_complex", fc, "-map", "[v]"]
    if info["has_audio"]:
        args += ["-map", "0:a?"]
    args += _video_encode_args("mp4") + [out]
    _run(args)
    return {"video": _video_out(out, "mp4")}


def video_frames_assemble(zip_path, s, out_dir):
    fps = max(1.0, float(s.get("fps", 24.0)))
    stage = tempfile.mkdtemp(dir=out_dir)
    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = sorted(n for n in zf.namelist() if not n.endswith("/") and n.lower().endswith(img_exts))
            if not names:
                raise ValueError("ZIP archive contains no image frames")
            ext = os.path.splitext(names[0])[1].lower()
            for idx, name in enumerate(names, start=1):
                dst = os.path.join(stage, f"frame_{idx:06d}{ext}")
                with open(dst, "wb") as f:
                    f.write(zf.read(name))
        pattern = os.path.join(stage, f"frame_%06d{ext}")
        out = os.path.join(out_dir, "assembled.mp4")
        _run(["-framerate", f"{fps:.3f}", "-i", pattern,
              "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"] + _video_encode_args("mp4") + [out])
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"video": _video_out(out, "mp4")}


def audio_edit_concat(inp, s, out_dir):
    extras = [p.strip() for p in str(s.get("extra_audio") or "").split(",") if p.strip()]
    clips = [inp] + (extras if extras else [inp])
    for c in clips:
        if not os.path.isfile(c):
            raise FileNotFoundError(f"audio not found: {c}")
    xfade = max(0.0, float(s.get("crossfade", 0.0)))
    args = []
    for c in clips:
        args += ["-i", c]
    if xfade > 0.0 and len(clips) >= 2:
        filters = []
        cur = "[0:a]"
        for idx in range(1, len(clips)):
            nxt = f"[{idx}:a]"
            lbl = "[aout]" if idx == len(clips) - 1 else f"[m{idx}]"
            filters.append(f"{cur}{nxt}acrossfade=d={xfade:.3f}:c1=tri:c2=tri{lbl}")
            cur = lbl
        fc = ";".join(filters)
    else:
        labels = "".join(f"[{i}:a]" for i in range(len(clips)))
        fc = f"{labels}concat=n={len(clips)}:v=0:a=1[aout]"
    out = os.path.join(out_dir, "concat.wav")
    args += ["-filter_complex", fc, "-map", "[aout]", "-c:a", "pcm_s16le", out]
    _run(args)
    return {"audio": _audio_out(out, "wav")}


def audio_mix_tracks(inp, s, out_dir):
    extras = [p.strip() for p in str(s.get("extra_audio") or "").split(",") if p.strip()]
    tracks = [inp] + (extras if extras else [inp])
    for t in tracks:
        if not os.path.isfile(t):
            raise FileNotFoundError(f"audio not found: {t}")
    vol = max(0.0, float(s.get("mix_volume", 0.5)))
    delay_ms = int(round(max(0.0, float(s.get("offset_sec", 0.0))) * 1000.0))
    args = []
    for t in tracks:
        args += ["-i", t]
    filters = ["[0:a]anull[a0]"]
    labels = ["[a0]"]
    for idx in range(1, len(tracks)):
        chain = [f"volume={vol:.3f}"]
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}|{delay_ms}")
        filters.append(f"[{idx}:a]{','.join(chain)}[a{idx}]")
        labels.append(f"[a{idx}]")
    filters.append(f"{''.join(labels)}amix=inputs={len(tracks)}:duration=longest:normalize=0[aout]")
    out = os.path.join(out_dir, "mixed.wav")
    args += ["-filter_complex", ";".join(filters), "-map", "[aout]", "-c:a", "pcm_s16le", out]
    _run(args)
    return {"audio": _audio_out(out, "wav")}


HANDLERS = {
    "audio.analyze.loudness": ("audio", audio_analyze_loudness),
    "audio.analyze.silence": ("audio", audio_analyze_silence),
    "audio.analyze.spectrogram": ("audio", audio_analyze_spectrogram),
    "audio.analyze.waveform": ("audio", audio_analyze_waveform),
    "audio.edit.concat": ("audio", audio_edit_concat),
    "audio.edit.fade": ("audio", audio_edit_fade),
    "audio.edit.pitch-shift": ("audio", audio_edit_pitch_shift),
    "audio.edit.remove-silence": ("audio", audio_edit_remove_silence),
    "audio.edit.split": ("audio", audio_edit_split),
    "audio.edit.tempo": ("audio", audio_edit_tempo),
    "audio.edit.trim": ("audio", audio_edit_trim),
    "audio.effects.distort": ("audio", audio_effects_distort),
    "audio.effects.echo": ("audio", audio_effects_echo),
    "audio.effects.modulate": ("audio", audio_effects_modulate),
    "audio.effects.reverb": ("audio", audio_effects_reverb),
    "audio.format.channels": ("audio", audio_format_channels),
    "audio.format.convert": ("audio", audio_format_convert),
    "audio.format.resample": ("audio", audio_format_resample),
    "audio.master.compress": ("audio", audio_master_compress),
    "audio.master.eq": ("audio", audio_master_eq),
    "audio.master.limit": ("audio", audio_master_limit),
    "audio.master.normalize": ("audio", audio_master_normalize),
    "audio.mix.tracks": ("audio", audio_mix_tracks),
    "audio.mix.volume": ("audio", audio_mix_volume),
    "audio.restore.declick": ("audio", audio_restore_declick),
    "audio.restore.dehum": ("audio", audio_restore_dehum),
    "audio.restore.denoise": ("audio", audio_restore_denoise),
    "audio.synthesize.tone": ("spec", audio_synthesize_tone),
    "video.analyze.detect-scenes": ("video", video_analyze_detect_scenes),
    "video.audio.extract": ("video", video_audio_extract),
    "video.audio.mute": ("video", video_audio_mute),
    "video.color.adjust": ("video", video_color_adjust),
    "video.color.apply-lut": ("video", video_color_apply_lut),
    "video.composite.overlay": ("video", video_composite_overlay),
    "video.composite.stack": ("video", video_composite_stack),
    "video.composite.text-overlay": ("video", video_composite_text_overlay),
    "video.effects.fade": ("video", video_effects_fade),
    "video.encode.change-frame-rate": ("video", video_encode_change_fps),
    "video.encode.compress": ("video", video_encode_compress),
    "video.format.convert": ("video", video_format_convert),
    "video.format.to-animation": ("video", video_format_to_animation),
    "video.frames.assemble": ("frames", video_frames_assemble),
    "video.frames.contact-sheet": ("video", video_frames_contact_sheet),
    "video.frames.extract": ("video", video_frames_extract),
    "video.frames.thumbnail": ("video", video_frames_thumbnail),
    "video.stabilize.deshake": ("video", video_stabilize_deshake),
    "video.subtitle.burn-in": ("video", video_subtitle_burn_in),
    "video.subtitle.convert": ("subtitle", video_subtitle_convert),
    "video.timeline.change-speed": ("video", video_timeline_change_speed),
    "video.timeline.concat": ("video", video_timeline_concat),
    "video.timeline.cut-out": ("video", video_timeline_cut_out),
    "video.timeline.split": ("video", video_timeline_split),
    "video.timeline.trim": ("video", video_timeline_trim),
    "video.transform.crop": ("video", video_transform_crop),
    "video.transform.reframe": ("video", video_transform_reframe),
    "video.transform.rotate": ("video", video_transform_rotate),
    "video.transform.scale": ("video", video_transform_scale),
}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise LookupError(capability)
    port, fn = HANDLERS[capability]
    inp_path = params["inputs"][port]["path"]
    return {"outputs": fn(inp_path, params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": _ffmpeg_version(),
            "bindings": [f"{name}@1" for name in HANDLERS]}


# ---------------------------------------------------------------- protocol loop

METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id = request.get("id")
        method = METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported",
                              f"ffmpeg does not implement {exc}", "check the bindings in machine.yaml")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the input file is valid media and settings are in range")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
