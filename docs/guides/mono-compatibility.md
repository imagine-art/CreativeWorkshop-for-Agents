# Mono compatibility analysis

`audio.analyze.mono-compatibility` scans mono or stereo audio in fixed windows. It
reports intervals where a stereo recording loses substantial power when the two
channels are averaged to mono. It does not change the recording.

The mono convention is `M = (L + R) / 2`. For each window, the stereo reference
power is `(mean(L²) + mean(R²)) / 2`; mono power is `mean(M²)`. The reported
change is `10 log10(mono power / stereo reference power)` dB. Thus identical
channels yield 0 dB, a signal in one channel yields approximately -3.01 dB,
and exact anti-phase channels yield complete cancellation. An interval's `null`
loss means complete cancellation in at least one active window.
Correlation is `sum(LR) / sqrt(sum(L²) sum(R²))`; it is `null` if either channel
has zero energy or the window is inactive. The summary's
`minimum_finite_loss_db` is `null` when no active window has finite mono loss;
`active_windows`, `silent_windows`, and `fully_cancelled_windows` distinguish
the reasons. Correlation alone never triggers a warning. Mono input has no
stereo correlation or cancellation warning.

The default window is one second. A warning occurs when the power change is at
or below -6 dB and the reference RMS is at least -60 dBFS. These are screening
heuristics, not universal mastering limits. Very brief cancellation can be
diluted within a long window; reduce `window_seconds` to investigate it.

The JSON report includes duration, channel count, sample rate, configuration,
window counts, and timestamped warning intervals. Adjacent warning windows are
merged. Window counts do not weight a short final window as a full window. The
final partial window is included. Timestamps come from decoded
sample counts. At most 1,000 intervals are listed; `warning_intervals` counts
all of them; `omitted_intervals` and `intervals_truncated` explicitly signal
omitted detail. The
decoder and analysis hold a fixed-size sample block and one interval in memory.
Use a shorter selected recording if the interval list is truncated.

Multi-channel recordings are rejected. Convert them explicitly if a particular
stereo downmix is intended. The utility analyzes the first audio stream at its
decoded sample rate; it does not assess subjective mono sound quality, codec
changes, or true peak level.
