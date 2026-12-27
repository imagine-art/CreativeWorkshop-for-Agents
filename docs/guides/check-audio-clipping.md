# Find possible clipping in a recording

Before recording another take, check where the voice reaches the digital ceiling.

```sh
bin/cw run audio.analyze.clipping voice.wav -o peaks.json
```

On Windows use `bin\cw.cmd`. By default, three or more consecutive samples
at or above −0.1 dBFS in absolute level must have the same sign. To check for
longer runs at a lower ceiling, add `--threshold_db -1 --min_samples 6`.

Listen around each event's `start` and `end` in seconds. Channels start at 1.
For sample-accurate editing, `start_sample` starts at zero and the first sample
outside the run is `start_sample + samples`. For example, a run starting at
sample 24000 in a 48000 Hz recording begins half a second in.

The report lists up to 10,000 completed runs, sorted by start sample.
If `truncated` is true, `count` and `channel_stats` still cover the entire
recording. Each channel reports the number of runs, total samples in those
runs and longest run in samples.

A sustained loud tone can trigger this check. Distortion recorded at a lower
level can escape it. At 0 dBFS, an 8-, 16-, 24- or 32-bit integer PCM
file is checked against its two digital limits (for example +32767 and
-32768 for 16-bit PCM). Other formats use a decoded magnitude of 1.0.
Use `audio.analyze.loudness` for true peak and integrated loudness.
