# Upscale a video

When an old clip, a phone video or a screen recording is too small for a 1080p or 4K edit, make it bigger with
an AI model instead of an ordinary resize, which only spreads the same pixels out and looks soft.

```sh
bin/cw run video.enhance.upscale old-clip.mp4 -o old-clip-2x.mp4
bin/cw run video.enhance.upscale intro.mp4 --scale 4 --quality best -o intro-4x.mp4
```

On Windows use `bin\cw.cmd`. `--scale` is 2 (the default), 3 or 4: how many times wider and taller the result
is. `--quality fast` (the default) uses realesr-general-x4v3, the small model the Real-ESRGAN authors made for
video. `--quality best` uses Real-ESRGAN x4plus, the model of [Upscale a picture](upscale-a-picture.md), for
finer detail at about 15 times the time. Both work at 4x; for 2x and 3x each frame is then resized down.

The result is an MP4 (H.264) with the same sound, length and frame rate. Frame rates of up to 240 frames a
second are kept as they are, frame for frame, with every frame at its own time; a faster video is refused before
any work starts, so lower it first with `video.encode.change-frame-rate`. A video whose frame rate changes as it
plays comes out at a steady rate and the same length, each frame within one frame of its time. A phone video
stored sideways comes out upright, and stretched pixels become square. Transparency is not kept.

## How long it takes

Every frame goes through the model on the CPU. On four CPU threads with `fast`, a 480x270 frame takes about
2 seconds and a 640x360 frame about 4, whatever the scale, so a 10-second 480x270 clip at 30 frames a second
takes about 10 minutes. Upscale only the part you need: trim it first with `video.timeline.trim`.

Videos of up to 5 minutes and 18,000 frames (5 minutes at 60 frames a second) are accepted, so a video at
120 frames a second can be up to 2 minutes 30 seconds long, with results of up to 4096 pixels a side (4K). Longer
or bigger ones are refused, before any frame is upscaled, with a message that says what to do. The same video always gives the same file.

## What to expect

What it adds is the model's best guess at detail, not information the video never had: edges, text and
textures come out crisp, but a face or a number plate that was a blur stays a blur. Each frame is upscaled on
its own, so fine textures such as grass or film grain can flicker slightly from frame to frame.

## Model and download

The first use of the spandrel tool downloads about 370 MB, shared with [Upscale a picture](upscale-a-picture.md):
the CPU build of PyTorch, FFmpeg, and both models. The video model is realesr-general-x4v3 from
[Real-ESRGAN v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) (4.9 MB, BSD-3-Clause),
stored as safetensors with tensors identical to the authors' release, and checked against its checksum when
it is downloaded. Everything runs offline.
