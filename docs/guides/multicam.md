# Edit several cameras from the same take

Put camera recordings of one take into a ZIP. Each video needs its original
camera sound. The editor uses that sound to place the clips on a shared clock,
then plays one continuous sound source through the finished edit.

Run the example from the repository root on Windows.

```powershell
bin\cw.cmd run video.timeline.multicam conformance/fixtures/archive/multicam.zip -o multicam-out
```

The example starts with a landscape red camera and a portrait blue camera.
Open `multicam-out/multicam.video.mp4` to see the two angles alternate in a single
landscape frame. The portrait footage has padding around it to keep its shape.
Open `multicam-out/multicam.cut_list.json` to see the cuts and their source frames.

```powershell
bin\cw.cmd run video.timeline.multicam conformance/fixtures/archive/multicam.zip --edit multicam-out/multicam.cut_list.json -o revised
```

For footage with mismatched color, match a camera to your chosen reference
before you build the ZIP.

```powershell
bin\cw.cmd run video.color.match-look guest.mp4 --reference host.mp4 -o guest-matched.mp4
```

## Group clips and choose microphones

Without a manifest, each video in the ZIP is an angle. Put `cameras.json` at
the root of the ZIP to group multiple clips from one device and define the
angle order. For a stereo sound recorder, assign the two channels as shown below.

```json
{
  "version": 1,
  "angles": [
    {"id": "host", "clips": ["host-01.mp4", "host-02.mp4"], "nudge": 0.029},
    {"id": "guest", "clips": ["guest.mp4"]}
  ],
  "speakers": [
    {"id": "host", "angle": "host", "source": {"type": "external", "channel": 1}},
    {"id": "guest", "angle": "guest", "source": {"type": "external", "channel": 2}}
  ]
}
```

Supply the recorder file with `--audio recorder.m4a`. A speaker source can also
be `{"type": "file", "path": "mics/guest.wav"}` in the ZIP or
`{"type": "angle", "angle": "guest"}` for an angle with a close microphone.
Channels are numbered from one. When two or more channels of the main recording
are assigned, only those are mixed, into both ears. A room microphone or a spare
channel that has no speaker is left out.

`nudge` is in seconds. Positive values move the angle's picture later, and
negative values move it earlier. Use `0.029` to move a picture later by
29 milliseconds when the corresponding sound arrived at the distant camera
about 29 milliseconds late. Sound alignment measures a mixture of recording
clock offset and acoustic delay. When people sit at different distances from
each camera, that delay changes with every speaker. The report gives this as
`sound_spread_ms`, next to the estimated error of the clock as `uncertainty_ms`.
An error above 10 ms adds a warning, and above 20 ms the clip is refused.
Both are separate from lip sync and frame timing.

A camera that was stopped and restarted needs something uninterrupted to be
placed against: another camera that kept running, or a separate recording.

## Control the edit

- `--switch auto` follows usable separated microphones and otherwise cycles
  angles. The report gives the measured separation when microphones can be
  compared, and records any fallback. A cut waits until the current shot has
  lasted `--minimum-shot` seconds. Use `--switch speaker` to require separated
  microphones. `--reaction-shots` controls the share of eligible reactions.
- `--switch fixed-times` cycles the available angles. Supply a JSON edit to
  choose the times, or let `--minimum-shot` set the interval. For named cuts,
  include an `angle` on every cut. The default switch mode reads either form.
  Times are integer microseconds from the trimmed output start. A named list
  starts at zero. Requested short shots are allowed.
- `--layout side-by-side` keeps the first angle left and the second right.
  A missing angle leaves its panel empty. When both are missing and a later
  angle is available, it fills the frame. Use the default switch mode and
  omit the edit input. This report cannot be replayed as a single-angle list.
- `--main-sound auto` uses the external recording when supplied, otherwise it
  chooses the first angle with continuous sound over its shared picture range.
  The report records trimming at the ends. A gap inside the shared range is an
  error. Use `--main-sound guest` to select that camera explicitly.
- `--fps 0` keeps the first angle's nominal rate. The output is constant rate.
  Values such as `23.976` use the exact corresponding fraction. The report
  gives that fraction and the largest difference between an output frame time
  and its chosen source frame time.

The output canvas follows the first camera's displayed shape, including
phone rotation and pixel aspect ratio. Other angles are fitted with padding.
Input pictures can be up to 4K and output is capped at 1080p, including the
portrait equivalent. Convert HDR footage to SDR first. Each camera clip needs
recognizable shared sound with the reference recording. ZIP64 archives are
supported. The byte limit is the free space measured before extraction minus
1 GiB reserved for temporary output. The ZIP can contain up to 128 entries.
Keep the original footage and manifest when replaying an edit.

A cut list can be up to 8 MB, about 25,000 cuts with short file names. A plan with more is refused
before rendering, so every returned list can be used as the edit input again.

## Measured limits

On Windows with an Intel Core i5-10300H, a synthetic 60-minute, two-camera
160×90 take at 12 fps finished in 103.9 seconds. The Python process peaked at
778 MiB working set. A 20-second 4K/1080p pair took 22.6 seconds and produced
1920×1080 output. The Python process peaked at 159 MiB for that run. The memory
numbers cover the Python process and exclude encoder and decoder subprocesses.
The 60-minute take limit was exercised at the lower resolution. Performance
for 60 minutes of 4K footage has yet to be measured.

Alignment was tested on synthetic recordings, including two people in a
simulated echoing room. It has not been measured on footage from real devices.
