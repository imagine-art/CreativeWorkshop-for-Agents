# Fix washed-out HDR video

Phones and cameras record HDR (HDR10 or HLG). On many screens, editors and websites it looks grey or too bright.
This makes an ordinary SDR copy, on your machine, with FFmpeg.

## Run it

```bash
bin/cw run video.color.hdr-to-sdr phone.mov -o fixed.mp4
```

## Choose the look

```bash
bin/cw run video.color.hdr-to-sdr phone.mov --look bright --saturation 1.1 -o fixed.mp4
```

`natural` keeps detail in bright skies and lamps, `bright` keeps midtones close to the original, and `soft` lowers
contrast. The brightest point is read from the file; set `--peak_nits` if the result looks too dark.

## Limits

- A video that is not HDR is refused instead of being changed.
- Dolby Vision profile 5 is refused: its colours cannot be converted this way. Profiles with an HDR10 or HLG base
  picture are converted from that base.
- The output is 8-bit H.264 and keeps compatible sound and subtitle tracks.
  Check the output warnings for tracks that could not be included.
