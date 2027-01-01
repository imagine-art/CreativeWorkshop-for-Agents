# Translate subtitles

`video.subtitle.translate` puts subtitles into another language. It runs on your computer: no account, no key, and nothing is uploaded.

```bash
bin/cw run video.subtitle.translate talk.srt --to ur -o talk.ur.srt
bin/cw run audio.transcribe.subtitles talk.mp3 -o talk.srt
bin/cw run video.subtitle.burn-in talk.mp4 --subtitle talk.ur.srt -o talk.ur.mp4
```

- **Languages:** Arabic, Bengali, Chinese, English, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Portuguese, Russian,
  Spanish, Turkish, Ukrainian, Urdu and Vietnamese. Two of them without English go through English, which costs a little quality.
- **Sentences:** a sentence that runs over several captions is translated as a whole, and then laid back over the same captions. Word by
  word they cannot match, because other languages have another order.
- **What stays:** the times, the format (SRT, WebVTT or ASS), positions, italics and colours, music notes, dashes and names of speakers.
  Codes inside an ASS line and karaoke times cannot follow the words. They are left out, and `styles_left_out` counts these captions.
  A style that starts with the caption and ends between its words is left out as a whole.
- **Language of the file:** it is found by its words. When that is not clear, say it with `--from`.
- **Check it:** this is a machine translation. Read it before you publish. `captions_to_check` in the result lists captions where a number
  changed or the length is suspicious, but other mistakes can be anywhere.

The first run downloads the models for all languages, about 830 MB. They are the ones that Firefox translates pages with.
