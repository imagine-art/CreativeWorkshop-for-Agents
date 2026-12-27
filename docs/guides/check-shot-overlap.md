# Check the join between two shots

A generated continuation can start by replaying the previous shot's ending.
Check the two files in edit order before trimming anything.

```sh
bin/cw run video.analyze.shot-overlap first.mp4 --following next.mp4 --window 24 --tolerance 6 -o join.json
```

On Windows use `bin\cw.cmd`. Neither input changes. The report ignores audio.
The outgoing shot is decoded through its last picture, so runtime grows with
its length. The incoming shot needs only the requested window plus one frame.
Only the edge thumbnails are retained in memory. A temporary timing log grows
with the number of decoded frames.

- `candidate` means a single matching length. Inspect the join in your editor.
- `ambiguous` means a hold, flat boundary, multiple plausible lengths, a match
  reaching the comparison limit, or different presentation timing. Review
  `review_reasons`. Try a wider window if the match reaches the limit.
- `none` means no match at these settings. Reframing, changes in playback speed
  or compression can hide an overlap.

Each candidate pairs a suffix of the first clip with a prefix of the second.
Frame indices start at zero. Times are presentation timestamps in seconds
relative to each clip's first picture. For example, five matching frames at
10 fps starting at frame 7 give `outgoing_start_seconds` 0.7 and
`incoming_last_seconds` 0.4. The latter is the last matching frame's start,
not an edit point. Never infer a trim duration from frame count alone.

The comparison uses 48 × 27 RGB thumbnails. All paired frames must meet the
average difference limit. Each horizontal group of eight pixels must also
stay within four times that limit to catch small local changes. This is a
visual similarity check. It cannot determine intent or identify characters.
