"""Cut a video between two times and copy almost all of the picture without compressing it again.

A compressed picture can only start at a keyframe. So the frames from the cut to the next keyframe are compressed
again, the whole groups of frames after it are copied as they are, and the frames after the last keyframe before the
end are compressed again. The pieces are joined with the exact time of every frame.

FFmpeg has no input that takes a time for each packet, so the pieces are joined in a small MPEG-TS file, which
stores a decode time and a display time with every frame, and FFmpeg then copies that into the result.
"""
import os
import re
import subprocess

H264, HEVC = "h264", "hevc"
ANNEXB = {H264: "h264_mp4toannexb", HEVC: "hevc_mp4toannexb"}
DELIMITER = {H264: b"\0\0\0\x01\x09\xf0", HEVC: b"\0\0\0\x01\x46\x01\x50"}
CRA, BLA = 21, 16                           # HEVC keyframe kinds; a BLA says that the stream was spliced here
SPS_ID = 7                                  # our own H.264 settings get another number than the camera's (0)
CLOCK = 90000                               # MPEG-TS ticks in a second
WINDOW = 60                                 # copied frames that are checked on each side of a join
KEY, DISCARD = 1, 4


class Packet:
    def __init__(self, dts, pts, size, flags):
        self.dts, self.pts, self.size, self.flags = dts, pts, size, flags
        self.key, self.shown = bool(flags & KEY), not flags & DISCARD


def parse_index(text):
    """The seconds in one tick, and every packet in decode order, from FFmpeg's framecrc listing."""
    base = re.search(r"#tb 0: (\d+)/(\d+)", text)
    packets = []
    for line in text.splitlines():
        if not line.startswith("0,"):
            continue
        fields = [field.strip() for field in line.split(",")]
        flags = next((int(f[2:], 16) for f in fields[6:] if f.startswith("F=")), KEY)
        packets.append(Packet(int(fields[1]), int(fields[2]), int(fields[4]), flags))
    return (int(base[1]) / int(base[2]) if base else 0.0), packets


def nal_units(data):
    """The units of an Annex B packet, each with its start code."""
    starts = [m.start() - (m.start() > 0 and data[m.start() - 1] == 0) for m in re.finditer(b"\0\0\x01", data)]
    return [data[a:b] for a, b in zip(starts, starts[1:] + [len(data)])]


def nal_type(unit, codec):
    head = unit[unit.index(1) + 1]
    return head & 0x1F if codec == H264 else head >> 1 & 0x3F


def parameter_sets(data, codec):
    wanted = (7, 8) if codec == H264 else (32, 33, 34)
    return [unit for unit in nal_units(data) if nal_type(unit, codec) in wanted]


def restarts(data, codec):
    """Whether decoding can begin at this packet with nothing from before it: an H.264 IDR, or an HEVC IRAP."""
    kinds = (5,) if codec == H264 else range(16, 22)
    return any(nal_type(unit, codec) in kinds for unit in nal_units(data))


def splice(data):
    """Mark an HEVC CRA keyframe as spliced. Left as CRA, a decoder throws away the last frames before the join."""
    units = []
    for unit in nal_units(data):
        if nal_type(unit, HEVC) == CRA:
            at = unit.index(1) + 1
            unit = unit[:at] + bytes([BLA << 1 | unit[at] & 0x81]) + unit[at + 1:]
        units.append(unit)
    return b"".join(units)


def joins(packets):
    """The places where the stream can be taken apart, as {position: (leading packets, first time it shows)}.

    Everything decoded before such a keyframe must also be shown before it. Frames that follow it but are shown
    before it (open groups) lean on the earlier group, so they belong to whatever comes before the join.
    """
    found, latest = {}, None
    for i, packet in enumerate(packets):
        if packet.key and packet.shown and (latest is None or latest < packet.pts):
            leading = []
            for j in range(i + 1, len(packets)):
                if packets[j].pts > packet.pts:
                    break
                leading.append(j)
            first = min([packet.pts] + [packets[j].pts for j in leading])
            if latest is None or latest < first:
                found[i] = (frozenset(leading), first)
        latest = packet.pts if latest is None else max(latest, packet.pts)
    return found


def plan(packets, wanted, safe):
    """Split the wanted display times into (encode first, copy these packets, encode last).

    `wanted` is the sorted display times of the result and `safe` the joins that can start a copy.
    Returns every wanted time in the first part when nothing can be copied.
    """
    nothing = wanted, [], []
    begins = [i for i in sorted(safe) if packets[i].pts >= wanted[0]]
    if not begins:
        return nothing
    start = begins[0]
    skip, after = safe[start][0], wanted[-1]
    # A join is exclusive. The next keyframe may already be outside the cut,
    # but no packet copied before it may be shown beyond the last wanted frame.
    limit = next((i for i, packet in enumerate(packets) if packet.pts > after), len(packets))
    stop = limit if limit == len(packets) else max((i for i in safe if start < i <= limit), default=start)
    middle = [j for j in range(start, stop) if j not in skip]
    if not middle:
        return nothing
    low, high = packets[start].pts, max(packets[j].pts for j in middle)
    inside = [t for t in wanted if low <= t <= high]
    if sorted(packets[j].pts for j in middle) != inside or not all(packets[j].shown for j in middle):
        return nothing          # something is out of order; compressing again is always right
    return [t for t in wanted if t < low], middle, [t for t in wanted if t > high]


def decode_times(shown):
    """A decode time for every frame, given their display times in decode order. Never falls, never too late."""
    order = sorted(shown)
    delay = max(a - b for a, b in zip(order, shown))
    return [t - delay for t in order], delay


def _crc32(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = (crc << 1 ^ 0x04C11DB7 if crc & 0x80000000 else crc << 1) & 0xFFFFFFFF
    return crc.to_bytes(4, "big")


def _stamp(prefix, ticks):
    return bytes([prefix << 4 | (ticks >> 29 & 0x0E) | 1, ticks >> 22 & 0xFF, ticks >> 14 & 0xFE | 1,
                  ticks >> 7 & 0xFF, ticks << 1 & 0xFE | 1])


class TransportStream:
    """Just enough of MPEG-TS for one picture stream."""
    TABLES, PICTURE = 0x1000, 0x100

    def __init__(self, out, codec):
        self.out, self.codec, self.count = out, codec, {}
        kind = 0x1B if codec == H264 else 0x24
        self._table(0, bytes([0x00, 0xB0, 0x0D, 0, 1, 0xC1, 0, 0, 0, 1, 0xF0, 0x00]))
        self._table(self.TABLES, bytes([0x02, 0xB0, 0x12, 0, 1, 0xC1, 0, 0, 0xE1, 0x00, 0xF0, 0x00,
                                        kind, 0xE1, 0x00, 0xF0, 0x00]))

    def _table(self, pid, section):
        payload = b"\0" + section + _crc32(section)
        self._packet(pid, payload + b"\xff" * (184 - len(payload)), True)

    def _packet(self, pid, payload, first, field=None):
        count = self.count.get(pid, 0)
        self.count[pid] = count + 1 & 0x0F
        head = bytes([0x47, first << 6 | pid >> 8, pid & 0xFF])
        if field is None:
            self.out.write(head + bytes([0x10 | count]) + payload)
        else:
            self.out.write(head + bytes([0x30 | count, len(field)]) + field + payload)

    def frame(self, data, pts, dts, key):
        if nal_type(nal_units(data)[0], self.codec) != (9 if self.codec == H264 else 35):
            data = DELIMITER[self.codec] + data     # tells the reader where each picture begins
        data = b"\0\0\x01\xe0\0\0\x80\xc0\x0a" + _stamp(3, pts) + _stamp(1, dts) + data
        clock = max(0, dts - CLOCK // 10)
        field = bytes([0x50 if key else 0x10]) + (clock << 15 | 0x7E00).to_bytes(6, "big")
        position, first = 0, True
        while position < len(data):
            room = 184 - (1 + len(field) if first else 0)
            chunk = data[position:position + room]
            position += len(chunk)
            if first:
                extra = field + b"\xff" * (room - len(chunk))
            elif len(chunk) < room:     # the last packet is filled up with an adaptation field
                extra = (b"\0" + b"\xff" * (room - len(chunk) - 2)) if room - len(chunk) > 1 else b""
            else:
                extra = None
            self._packet(self.PICTURE, chunk, first, extra)
            first = False


class Source:
    """One video file, read through the FFmpeg program."""

    def __init__(self, ffmpeg, path, codec, folder):
        self.ffmpeg, self.path, self.codec, self.folder = ffmpeg, path, codec, folder
        text = self._say(["-i", path])
        start = re.search(r"Duration: [^\n]*?start: (-?[\d.]+)", text)
        kind = re.search(r"^Input #0, (\S+), from", text, re.MULTILINE)
        self.exact_seek = not kind or kind[1] not in ("mpegts,", "mpeg,", "ogg,", "flv,")
        self.start = float(start[1]) if start else 0.0
        picture = re.search(r"Stream #0:\d+[^\n]*?: Video: (\w+)[^\n]*", text)
        line = picture[0] if picture else ""
        pixels = re.search(r",\s*((?:yuv|yuvj|nv|p0|gbr|rgb|bgr|gray|pal)\w*)", line)
        self.pixels = pixels[1] if pixels else "yuv420p"
        self.interlaced = bool(re.search(r"(top|bottom) (first|coded)", line))
        turned = re.search(r"rotation of (-?[\d.]+)", text)
        self.rotation = float(turned[1]) if turned else 0.0
        dolby = re.search(r"DOVI configuration record[^\n]*?profile: (\d+)", text)
        self.dolby_profile = int(dolby[1]) if dolby else None
        listing = os.path.join(folder, "index.txt")
        self._run(["-copyts", "-i", path, "-map", "0:V:0", "-c", "copy", "-f", "framecrc", listing])
        with open(listing, encoding="utf-8") as f:
            self.tick, self.packets = parse_index(f.read())

    def _say(self, args):
        return subprocess.run([self.ffmpeg, "-hide_banner", "-nostdin", *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace").stderr

    def _run(self, args):
        proc = subprocess.run([self.ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", *args],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode:
            raise RuntimeError("ffmpeg failed: " + "\n".join(proc.stderr.strip().splitlines()[-8:]))
        return proc.stderr

    def seconds(self, pts):
        """Time from the start of the file."""
        return pts * self.tick - self.start

    def stream(self, path, name, codec, seek=0.0, until=None):
        """Write the picture packets of a file in Annex B form; returns them with the file that holds their bytes."""
        data, listing = os.path.join(self.folder, name + ".es"), os.path.join(self.folder, name + ".txt")
        take = ["-map", "0:V:0", "-c", "copy", "-bsf:v", ANNEXB[codec]]
        take += ["-to", f"{until:.6f}"] if until is not None else []
        before = ["-ss", f"{seek:.6f}"] if seek > 0 else []
        self._run(["-copyts", *before, "-i", path, *take, "-f", "data", data, *take, "-f", "framecrc", listing])
        with open(listing, encoding="utf-8") as f:
            return parse_index(f.read())[1], data

    def _select(self, times):
        """Input and filter arguments that give exactly the frames shown from times[0] to times[-1]."""
        first, last, half = times[0] * self.tick, times[-1] * self.tick, self.tick / 2
        ahead = first - self.start - (2 if self.exact_seek else 30)     # open groups need what comes before
        before = ["-ss", f"{ahead:.6f}"] if ahead > 0 else []
        keep = f"select='gte(t\\,{first - half:.7f})*lt(t\\,{last + half:.7f})'"
        return ["-noautorotate", "-copyts", *before, "-i", self.path, "-map", "0:V:0", "-vf", keep,
                "-fps_mode", "passthrough", "-frames:v", str(len(times))]

    def _checksums(self, args):
        """A checksum of every decoded frame, and what FFmpeg complained about."""
        listing = os.path.join(self.folder, "hashes.txt")
        errors = self._run([*args, "-f", "framemd5", listing]).strip()
        with open(listing, encoding="utf-8") as f:
            return [line.rsplit(",", 1)[1].strip() for line in f if line.startswith("0,")], errors

    def check(self, video, wanted, made):
        """Why the joined picture cannot be trusted, or None.

        The copied packets are the source's own, so only the joins can go wrong: the result must hold every frame,
        and the copied frames next to each join must decode without complaint to the very pictures of the source.
        """
        whole = os.path.join(self.folder, "check.mp4")
        self._run(["-i", video, "-map", "0:v:0", "-c", "copy", whole])
        listing = os.path.join(self.folder, "check.txt")
        self._run(["-i", whole, "-c", "copy", "-f", "framecrc", listing])
        with open(listing, encoding="utf-8") as f:
            if len(parse_index(f.read())[1]) != len(wanted):
                return "the joined file does not hold every frame"
        if not made["copied"]:
            return None
        first = wanted.index(made["first_copied"])
        size = min(WINDOW, made["copied"])
        # (where to start decoding, how many frames to decode, where the copied frames to compare begin)
        windows = [(0, first + size, first),
                   (first + made["copied"] - size, len(wanted) - (first + made["copied"] - size),
                    first + made["copied"] - size)]
        for begin, count, compare in windows:
            seek = ["-ss", f"{((wanted[begin - 1] + wanted[begin]) / 2 - wanted[0]) * self.tick:.6f}"] if begin else []
            found, errors = self._checksums(["-noautorotate", *seek, "-i", whole, "-map", "0:v:0",
                                             "-fps_mode", "passthrough", "-frames:v", str(count)])
            if errors:
                return "the joined picture does not decode cleanly: " + errors.splitlines()[0][:100]
            expected = self._checksums(self._select(wanted[compare:compare + size]))[0]
            if len(found) != count or found[compare - begin:compare - begin + size] != expected:
                return "the joined pieces did not decode to the source's frames"
        return None

    def encode(self, times, codec, name):
        """Compress the frames shown at these times again; returns their packets and bytes."""
        out = os.path.join(self.folder, name + ".mkv")
        pixels = self.pixels if re.match(r"yuvj?4(20|22|44)p(10le|12le)?$", self.pixels) else "yuv420p"
        if codec == H264:
            settings = ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-x264-params", f"sps-id={SPS_ID}"]
        else:
            settings = ["-c:v", "libx265", "-preset", "medium", "-crf", "18", "-x265-params", "log-level=error"]
        if self.interlaced:
            settings += ["-flags", "+ildct+ilme"]
        args = self._select(times)
        args[args.index("-vf") + 1] += ",crop=trunc(iw/2)*2:trunc(ih/2)*2"      # 4:2:0 needs even sides
        self._run([*args, *settings, "-pix_fmt", pixels, out])
        packets, data = self.stream(out, name + "-es", codec)
        if len(packets) != len(times):
            raise RuntimeError(f"expected {len(times)} frames from the encoder, got {len(packets)}")
        return packets, data


def _read(path, sizes, wanted):
    """The bytes of the wanted packets, in order, one at a time."""
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += size
    with open(path, "rb") as f:
        for i in wanted:
            f.seek(offsets[i])
            yield f.read(sizes[i])


def _prepare_copy(source, safe, wanted):
    """The copied stretch: its plan, and its packets and bytes. Only joins that a decoder can restart at count."""
    begins = [i for i in sorted(safe) if source.packets[i].pts >= wanted[0]]
    if not begins:
        return (wanted, [], []), None, None
    first = source.packets[begins[0]]
    last = next((p.pts for p in source.packets if p.pts > wanted[-1]), wanted[-1])
    packets, data = source.stream(source.path, "copy", source.codec, seek=source.seconds(first.dts) - 1,
                                  until=last * source.tick + 5)
    place = {p.pts: i for i, p in enumerate(packets)}
    usable = {}
    keys = [i for i in sorted(safe) if source.packets[i].pts in place]
    for i, chunk in zip(keys, _read(data, [p.size for p in packets], [place[source.packets[i].pts] for i in keys])):
        if restarts(chunk, source.codec) and parameter_sets(chunk, source.codec):
            usable[i] = safe[i]
    parts = plan(source.packets, wanted, usable)
    found = [place.get(source.packets[j].pts) for j in parts[1]]
    if None in found:
        return (wanted, [], []), None, None
    return parts, (packets, found), data


def join(source, wanted, codec, out, copy=True):
    """Write the wanted frames as a transport stream. Returns how many were copied and compressed again."""
    head, middle, tail = wanted, [], []
    if copy:
        (head, middle, tail), copied, copy_data = _prepare_copy(source, joins(source.packets), wanted)
    pieces = []             # (display times in decode order, key flags, bytes one at a time)
    for name, times in (("head", head), ("middle", middle), ("tail", tail)):
        if not times:
            continue
        if name == "middle":
            packets, places = copied
            pieces.append(([source.packets[j].pts for j in middle], [source.packets[j].key for j in middle],
                           _read(copy_data, [p.size for p in packets], places)))
            continue
        packets, data = source.encode(times, codec, name)
        rank = {pts: n for n, pts in enumerate(sorted(p.pts for p in packets))}
        pieces.append(([times[rank[p.pts]] for p in packets], [p.key for p in packets],
                       _read(data, [p.size for p in packets], range(len(packets)))))
    ticks = [[round((t - wanted[0]) * source.tick * CLOCK) for t in times] for times, _, _ in pieces]
    shown = [t for piece in ticks for t in piece]
    dts, delay = decode_times(shown)
    offset = delay + CLOCK
    shared = []
    if codec == H264 and head and middle:       # so the file's header describes both kinds of frames
        packets, places = copied
        shared = parameter_sets(next(_read(copy_data, [p.size for p in packets], places[:1])), codec)
    with open(out, "wb") as f:
        stream, n = TransportStream(f, codec), 0
        for number, ((times, keys, chunks), stamps) in enumerate(zip(pieces, ticks)):
            for i, (chunk, key) in enumerate(zip(chunks, keys)):
                if n == 0 and shared:
                    chunk = b"".join(shared) + chunk
                if codec == HEVC and i == 0 and number:
                    chunk = splice(chunk)
                stream.frame(chunk, stamps[i] + offset, dts[n] + offset, key)
                n += 1
    return {"copied": len(middle), "reencoded": len(head) + len(tail), "offset": offset / CLOCK,
            "first_copied": min((source.packets[j].pts for j in middle), default=None)}
