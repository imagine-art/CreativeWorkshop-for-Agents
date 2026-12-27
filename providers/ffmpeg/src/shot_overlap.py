"""Compare the outgoing suffix with the incoming prefix in presentation order."""
import re
import subprocess
import tempfile
from collections import deque

SIZE = 48 * 27 * 3


def edge(executable, path, window, *, tail):
    # Decode the tail in order: container duration may include a longer audio stream.
    # Retain one neighbour to distinguish a shared boundary from a held frame.
    frames = deque(maxlen=window + 1)
    times = deque(maxlen=window + 1)
    command = [executable, "-nostdin", "-hide_banner", "-nostats", "-i", path, "-map", "0:V:0",
               "-vf", "scale=48:27:flags=area,format=rgb24,settb=AVTB,showinfo=checksum=0",
               "-fps_mode", "passthrough"]
    if not tail:
        command += ["-frames:v", str(window + 1)]
    command += ["-f", "rawvideo", "pipe:1"]
    count = 0
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as decoder:
            while frame := decoder.stdout.read(SIZE):
                if len(frame) != SIZE:
                    raise ValueError("Incomplete picture at the join")
                frames.append(frame)
                count += 1
            if decoder.wait() or not count:
                raise ValueError("Both inputs need a readable video stream")
        log.seek(0)
        first_time = None
        logged = 0
        for line in log:
            match = re.search(rb"Parsed_showinfo_.*?\bn:\s*\d+\s+pts:\s*(-?\d+)", line)
            if not match:
                continue
            stamp = int(match[1])
            # An input resolution change rebuilds the filter and restarts its frame counter.
            if first_time is None:
                first_time = stamp
            times.append((stamp - first_time) / 1_000_000)
            logged += 1
            if logged == count:
                break
    if len(times) != len(frames):
        raise ValueError("Could not read presentation times at the join")
    return list(frames), list(times), count


def difference(a, b):
    # A small moving subject can disappear in the whole-picture average.
    total = peak = 0
    for start in range(0, SIZE, 24):
        delta = sum(abs(x - y) for x, y in zip(a[start:start + 24], b[start:start + 24]))
        total += delta
        peak = max(peak, delta)
    return total / SIZE, peak / 24


def compare(executable, first, second, window, tolerance):
    left, lt, count = edge(executable, first, window, tail=True)
    right, rt, _ = edge(executable, second, window, tail=False)
    limit = min(window, len(left), len(right))
    candidates = []
    local_limit = tolerance * 4
    for length in range(limit, 0, -1):
        worst = local = 0
        for a, b in zip(left[-length:], right):
            mean, peak = difference(a, b)
            if mean > tolerance or peak > local_limit:
                break
            worst, local = max(worst, mean), max(local, peak)
        else:
            candidates.append({"frames": length, "outgoing_start_frame": count - length,
                               "outgoing_start_seconds": lt[-length], "incoming_last_seconds": rt[length - 1],
                               "max_mean_difference": round(worst, 4), "max_local_difference": round(local, 4)})
    reasons = []
    if candidates:
        n = candidates[0]["frames"]
        if len(candidates) > 1:
            reasons.append("multiple_lengths")
        if n == limit:
            reasons.append("comparison_limit")
        if all(
                max(channel) - min(channel) < 8 for channel in (right[0][i::3] for i in range(3))):
            reasons.append("flat_boundary")
        if len(left) > 1 and difference(left[-2], left[-1])[0] <= tolerance:
            reasons.append("outgoing_hold")
        if len(right) > 1 and difference(right[0], right[1])[0] <= tolerance:
            reasons.append("incoming_hold")
        if any(abs((lt[i - n] - lt[-n]) - (rt[i] - rt[0])) > 0.002 for i in range(1, n)):
            reasons.append("different_timing")
    status = "none" if not candidates else "ambiguous" if reasons else "candidate"
    return {"status": status, "review_reasons": reasons, "candidates": candidates,
            "window": window, "tolerance": tolerance, "outgoing_last_seconds": lt[-1]}
