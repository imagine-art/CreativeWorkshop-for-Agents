# Generate lip-sync mouth-shape cues from speech

Turn a voice recording into timed mouth-shape (viseme) cues for 2D or 3D
character animation. The output JSON contains continuous cues using standard
animation mouth shapes (`A`–`H` plus closed rest `X`), frame numbers at your
project's frame rate, a per-word viseme breakdown, and optional animator text
exports.

```sh
bin/cw run audio.analyze.lip-sync dialogue.wav -o lip-sync.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **Mouth-shape set.** By default, 9 standard shapes are emitted: `X` (rest),
  `A` (P/B/M), `B` (general consonants and short/long I), `C` (open mid vowels),
  `D` (wide-open A), `E` (rounded O), `F` (puckered OO/W), `G` (F/V), and `H`
  (L). Pass `--extended-shapes false` to collapse `G` and `H` into the 7-shape
  core set (`A`–`F` and `X`).
- **Frame rate.** Pass `--fps 30` (default `24`) to match your animation
  timeline so `start_frame` and `end_frame` align with your project.
- **Smoothing and pauses.** Adjust `--min-hold` (default `0.04` s) to merge
  brief mouth flashes that would look jittery, and `--silence-threshold`
  (default `0.12` s) to control how long a pause must be before the mouth
  closes to rest shape `X`.
- **Animator exports.** Pass `--export-format tsv`, `--export-format dat`, or
  `--export-format all` to embed ready-to-save tab-separated cues and
  frame-indexed switch-layer data directly inside the JSON report under
  `exports`.
- **Supported language.** Mouth shapes are made for **English speech written in
  the Latin script** (a-z; accented letters such as `é` are read as their base
  letter). Decimal digits in any script, such as `7`, Arabic-Indic `٧` or
  Persian `۷`, are read as English number words. Other Latin-script languages
  are matched with the English spelling rules, and the report says so in
  `warnings` when the speech was recognised as another language.
- **Words it cannot read.** A word with letters from another script, such as
  Arabic, Persian, Cyrillic or Japanese, is never given guessed mouth shapes.
  It keeps its own time span as a closed rest mouth (`X`) whose cue and word
  entry are marked `unknown` / `supported: false`, and the report and the
  command output list those words in `warnings`. Pass `--on-unsupported error`
  to stop with an error instead of a warning. The declared range is also
  written in the report under `supported_range`.
