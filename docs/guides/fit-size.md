# Make a video fit a size limit

Chat apps, email and upload forms refuse large videos. This makes an MP4 that is at or under the size you give,
on your machine, with FFmpeg.

## Run it

```bash
bin/cw run video.encode.fit-size talk.mov -o small.mp4
```

The limit is 10 MB unless you give another one:

```bash
bin/cw run video.encode.fit-size talk.mov --target_mb 25 -o small.mp4
```

One MB is 1,000,000 bytes, so the result also fits a limit that counts 1,048,576.

## What it does

- A video that already fits, and is an H.264 MP4 with AAC sound or none, is handed back unchanged.
- Otherwise the running time decides the bitrate, and the video is encoded in two passes.
- When the limit leaves too little detail for the picture size, the picture is made smaller (`--resize keep` stops
  this) and a rate above 30 frames a second is lowered.
- HDR video is turned into ordinary colours.
- The size of the result is measured, and it is encoded again at a lower rate if it came out too large.
- A limit that is too small for the length is refused, with the smallest one that would work.

## Limits

- Only the first sound track is kept. Extra tracks and subtitles are left out.
- A video encoded to the limit has at most 60 frames a second, and an uneven frame rate becomes even.
- Transparency is lost.
- The result can be well under the limit, mostly for short or very still videos.

To shrink by quality instead of size, use `video.encode.compress`.
