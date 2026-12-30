"""Bounded, sample-counted mono compatibility analysis of decoded PCM."""
import math
import struct
import subprocess
import tempfile


class AnalysisError(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code = code
        self.fix = fix


def _setting(settings, name, default, low, high):
    value = settings.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AnalysisError("audio.invalid-setting", f"{name} must be a finite number",
                            f"Set {name} between {low} and {high}.")
    if not low <= value <= high:
        raise AnalysisError("audio.invalid-setting", f"{name} must be between {low} and {high}",
                            f"Set {name} between {low} and {high}.")
    return float(value)


def analyze(ffmpeg, path, channels, rate, settings):
    """Compare M=(L+R)/2 against mean per-channel stereo power in fixed windows.

    A one-channel recording is treated as its own mono signal. Undefined loss and
    correlation are null; all numeric report values remain finite.
    """
    if channels not in (1, 2):
        raise AnalysisError("audio.unsupported-layout", "Only mono and stereo audio is supported",
                            "Convert this recording explicitly to mono or stereo first.")
    if not isinstance(rate, int) or rate <= 0:
        raise AnalysisError("audio.unknown-layout", "Cannot read the sample rate",
                            "Export the recording as a WAV file and try again.")
    seconds = _setting(settings, "window_seconds", 1, 0.1, 5)
    warning_db = _setting(settings, "warning_loss_db", -6, -30, -3.1)
    silence_db = _setting(settings, "silence_db", -60, -100, -20)
    frames_per_window = max(1, round(seconds * rate))
    silence_power = 10 ** (silence_db / 10)
    frame = struct.Struct(f"<{channels}d")
    command = [ffmpeg, "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
               "-c:a", "pcm_f64le", "-f", "f64le", "pipe:1"]
    intervals = []
    warning_intervals = 0
    warnings = cancelled = active = silent = total_windows = total_frames = 0
    ll = rr = lr = mm = 0.0
    count = 0
    worst_loss = None
    lowest_correlation = None
    open_interval = None

    def finish():
        nonlocal ll, rr, lr, mm, count, active, silent, warnings, cancelled, total_windows
        nonlocal worst_loss, lowest_correlation, open_interval, warning_intervals
        if not count:
            return
        start = (total_frames - count) / rate
        end = total_frames / rate
        if not math.isfinite(ll + rr):
            raise AnalysisError("audio.invalid-sample", "Decoded audio energy exceeds the numeric range",
                                "Reduce the audio level and try again.")
        stereo = (ll + rr) / (2 * count) if channels == 2 else ll / count
        total_windows += 1
        if stereo < silence_power:
            silent += 1
            loss = None
            correlation = None
            flagged = False
        else:
            active += 1
            mono = mm / count if channels == 2 else stereo
            loss = min(0.0, 10 * (math.log10(mono) - math.log10(stereo))) if mono > 0 else None
            correlation = (max(-1.0, min(1.0, lr / (math.sqrt(ll) * math.sqrt(rr))))
                           if channels == 2 and ll > 0 and rr > 0 else None)
            flagged = channels == 2 and (loss is None or loss <= warning_db)
            if channels == 2 and mono == 0:
                cancelled += 1
            if loss is not None:
                worst_loss = loss if worst_loss is None else min(worst_loss, loss)
            if correlation is not None:
                lowest_correlation = (correlation if lowest_correlation is None
                                      else min(lowest_correlation, correlation))
        if flagged:
            warnings += 1
            if open_interval is None:
                open_interval = {"start_seconds": start, "end_seconds": end,
                                 "windows": 1, "minimum_loss_db": loss,
                                 "minimum_correlation": correlation}
            else:
                open_interval["end_seconds"] = end
                open_interval["windows"] += 1
                if loss is None or (open_interval["minimum_loss_db"] is not None
                                    and loss < open_interval["minimum_loss_db"]):
                    open_interval["minimum_loss_db"] = loss
                if correlation is not None:
                    old = open_interval["minimum_correlation"]
                    open_interval["minimum_correlation"] = (correlation if old is None
                                                            else min(old, correlation))
        elif open_interval is not None:
            warning_intervals += 1
            if len(intervals) < 1000:
                intervals.append(open_interval)
            open_interval = None
        ll = rr = lr = mm = 0.0
        count = 0

    with tempfile.TemporaryFile() as errors:
        decoder = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            pending = b""
            while True:
                chunk = decoder.stdout.read(frame.size * 8192)
                if not chunk:
                    break
                data = pending + chunk
                complete = len(data) - len(data) % frame.size
                pending = data[complete:]
                for values in frame.iter_unpack(memoryview(data)[:complete]):
                    left = values[0]
                    right = values[1] if channels == 2 else 0.0
                    if not math.isfinite(left) or not math.isfinite(right):
                        raise AnalysisError("audio.invalid-sample", "Decoded audio contains a non-finite sample",
                                            "Export finite PCM audio and try again.")
                    try:
                        ll += left * left
                        rr += right * right
                        lr += left * right
                        if channels == 2:
                            mono_sample = left / 2 + right / 2
                            mm += mono_sample * mono_sample
                    except OverflowError as exc:
                        raise AnalysisError("audio.invalid-sample", "Decoded audio energy exceeds the numeric range",
                                            "Reduce the audio level and try again.") from exc
                    if not all(map(math.isfinite, (ll, rr, lr, mm))):
                        raise AnalysisError("audio.invalid-sample", "Decoded audio energy exceeds the numeric range",
                                            "Reduce the audio level and try again.")
                    count += 1
                    total_frames += 1
                    if count == frames_per_window:
                        finish()
            if pending:
                raise AnalysisError("audio.invalid-sample", "Decoder returned an incomplete sample frame",
                                    "Export the recording as a WAV file and try again.")
            if decoder.wait():
                errors.seek(0)
                detail = errors.read(2048).decode("utf-8", errors="replace").strip()
                raise AnalysisError("audio.decode-failed", detail or "Audio decoding failed",
                                    "Check that the file contains readable audio.")
            if total_frames == 0:
                raise AnalysisError("audio.decode-failed", "Decoder produced no audio samples",
                                    "Check that the file contains readable audio.")
        finally:
            decoder.stdout.close()
            if decoder.poll() is None:
                decoder.kill()
            decoder.wait()
    finish()
    if open_interval is not None:
        warning_intervals += 1
        if len(intervals) < 1000:
            intervals.append(open_interval)
    return {"duration_seconds": total_frames / rate, "sample_rate": rate, "channels": channels,
            "configuration": {"window_seconds": seconds, "window_frames": frames_per_window,
                              "warning_loss_db": warning_db, "silence_db": silence_db},
            "summary": {"windows": total_windows, "active_windows": active,
                        "silent_windows": silent, "warning_windows": warnings,
                        "fully_cancelled_windows": cancelled,
                        "warning_intervals": warning_intervals, "minimum_finite_loss_db": worst_loss,
                        "minimum_correlation": lowest_correlation},
            "intervals_truncated": warning_intervals > len(intervals),
            "omitted_intervals": warning_intervals - len(intervals), "intervals": intervals}
