# Detect structural sections in an audio track

Use `audio.analyze.segments` to find structural boundaries (such as intro, verse, chorus, bridge, and outro) and label repeating sections in a music or audio recording.

```sh
bin/cw run audio.analyze.segments conformance/fixtures/audio/music.ogg -o segments.json
bin/cw run audio.analyze.segments song.wav --max_segments 8 --min_segment_seconds 4 -o sections.json
```

The output is a JSON report containing `duration`, `segment_count`, `unique_labels`, and `segments` (each with `index`, `label`, `start`, `end`, `duration`, `relative_energy`, and `energy_db`).

- `max_segments`: upper bound on detected sections, 2 to 24 (default `6`).
- `min_segment_seconds`: minimum section length in seconds, 0.5 to 30 (default `2.0`).
- `similarity_threshold`: cosine similarity threshold (0.3 to 0.99, default `0.85`) for giving repeating sections the same letter label (`A`, `B`, `C`).
