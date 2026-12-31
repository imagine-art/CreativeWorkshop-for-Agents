# Make subtitles easy to read

Subtitles from speech recognition or a translation often hold a whole paragraph, flash by, or cover each other.
`video.subtitle.make-readable` repairs the lines and the times. It never changes, adds or removes a word.

```bash
bin/cw run video.subtitle.make-readable talk.srt -o readable/
```

The folder then holds the new subtitles and a report.

- A caption that needs more than two lines is split, between sentences where possible. Each part gets its share of the time.
- A line longer than 42 characters gets new breaks, of similar length and after punctuation where possible.
- A caption that is gone too soon stays longer, up to the next one. Pieces of one sentence are joined.
- A caption that runs into the next one in the same place ends earlier, if there is enough time to read it.

Captions that are fine stay as they are. So do speaker lines that start with a dash, italics, positions and WebVTT notes.

Change the limits for another audience, such as one short line for a vertical video, or a slower pace for children:

```bash
bin/cw run video.subtitle.make-readable talk.srt --max-line-length 24 --max-lines 1 -o phone/
bin/cw run video.subtitle.make-readable talk.vtt --reading-speed 13 -o children/
```

The report lists the captions that are still hard to read under `still_hard_to_read`. Often people speak faster than
anyone can read. Only shorter wording helps there.

The defaults follow common practice for adults: 42 characters a line, two lines and 17 characters a second. Your
broadcaster may ask for others. ASS files need `video.subtitle.convert` first. Thai, Lao and Khmer have no spaces
between words, so long lines in them are reported and not broken.
