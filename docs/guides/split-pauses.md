# Separate recorded takes

Run `bin/cw run audio.edit.split-pauses recording.wav --min_duration 2 --padding 0.1 -o takes.zip`.
A pause of two seconds or more separates takes. Short breaths stay in the clip.
Increase `--threshold_db` from -40 to -30 for a noisy room. A silent recording
with no takes returns an error.

The ZIP contains numbered 16-bit PCM WAV files and manifest.json with start
and end times in seconds from the original recording, including padding.
Padding stops at the midpoint of each pause so adjacent clips never overlap.
Decoding uses temporary disk space for the recording and the extracted clips.
