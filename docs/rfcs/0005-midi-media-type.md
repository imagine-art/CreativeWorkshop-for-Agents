# RFC 0005. Recognize Standard MIDI files as a distinct media type

- **Status:** proposed
- **Affects:** media types, `audio.synthesize.midi@1`

## Problem
A Standard MIDI file is a timed note score, not JSON data and not rendered audio. The current `Data` type accepts only JSON and CSV, so a `.mid` or `.midi` file cannot reach a synthesizer through the CLI. Treating MIDI as `Audio` would let ordinary audio tools open a score as if it were a waveform.

## Proposal
Register `Midi` in the audio domain. Use `mid` as the interchange format. Recognize `mid` and `midi` by extension. `audio.synthesize.midi@1` accepts a `Midi` file and returns `Audio`. A JSON note sequence stays `Data` and is passed as an optional `score` input, so a broken MIDI path cannot hide behind a JSON fixture.

## Compatibility
The new extensions are currently unclaimed. Existing `Data`, `Audio`, and JSON recognition stay the same. Tools that expect a waveform keep requiring `Audio`.

## Alternatives
- Keep MIDI as `Data`. The CLI still rejects `.mid` files.
- Classify MIDI as `Audio`. Waveform tools would accept a score and fail later, or worse, misread it.
- Accept `Any` at the synthesizer. Pipeline type checks would pass unrelated files.

## Acceptance checks
- Identify `.mid` and `.midi`, including mixed-case forms, as `Midi`.
- Plan and run `audio.synthesize.midi` from a MIDI file on disk and produce WAV audio.
- Keep a separate JSON score path that does not stand in for the MIDI file.
