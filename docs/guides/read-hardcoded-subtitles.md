# Read hardcoded subtitles into a file

Some videos have their captions drawn into the picture (hardcoded or burned in). There is no subtitle track to
take out, so the words can't be searched, corrected or translated. Read them into a file:

```sh
bin/cw run video.subtitle.read-from-picture clip.mp4 -o clip.srt
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The file has every caption with the moment it appears and the moment it goes. Captions
that show one word after another become one caption. The video itself doesn't change.

## Say where the captions are

Only the lower part of the picture is read, so signs and titles elsewhere stay out.
Captions in short vertical videos are often in the middle:

```sh
bin/cw run video.subtitle.read-from-picture reel.mp4 --position middle -o reel.srt
```

| Setting | Default | What it does |
| --- | --- | --- |
| `position` | `bottom` | Reads the `bottom`, `middle` or `top` of the picture, or `anywhere`. |
| `format` | `srt` | `srt` opens everywhere, `vtt` is for websites. |
| `min_confidence` | `0.6` | Leaves out lines that are read with less certainty. |

## What to check

- **It reads English and Chinese.** Other languages in Latin letters lose their accents:
  "Où étais-tu" becomes "Ou étais-tu" or "Ou etais-tu". Other alphabets can't be read.
- **Read the result once.** A letter can be wrong, and words in thick capitals sometimes
  join up. The result names the moments it is least sure about.
- **Text that never changes**, such as a logo, is left out, and the result says so.
- **It takes a while**, often about as long as the video plays.

If the video has a subtitle track you can switch off, use that instead of reading the
picture. For a video without captions, `video.subtitle.generate` writes them from the speech.
