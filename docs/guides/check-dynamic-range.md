# Measure audio dynamic range for mixing and mastering

Check how much breathing room a mix or master has before publishing. This
measures peak and true peak levels, RMS loudness, crest factor, a DR score,
short-term loudness spread, and over-compression or inter-sample clipping
warnings.

```sh
bin/cw run audio.analyze.dynamic-range master.wav -o report.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **DR score (`dr_score`)** compares the loud peaks against the loudest 20%
  of short-term RMS blocks (3-second windows by default). Higher values mean
  more punch and transient contrast; values below 6 indicate heavy limiting.
- **True peak (`true_peak_dbtp`)** checks 4x oversampled inter-sample peaks
  that can clip on playback even when sample peaks stay below 0 dBFS.
- **Loudness spread (`dynamic_spread_db`)** measures the gap between the 95th
  and 10th percentiles of active windows above `--gate-db`.
- **Timeline detail.** Pass `--include-timeline true` to get per-window peak,
  RMS, and crest values across the full recording.
- **Stereo balance.** For multi-channel files, per-channel metrics and any
  left/right level imbalance over 3 dB are reported automatically.
