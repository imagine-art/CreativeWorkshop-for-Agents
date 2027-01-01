# Get the slides out of a recorded talk

You have the recording of a lecture, a meeting or a webinar, and nobody sent the slides. `video.frames.slides` makes a
PDF with one page per slide, and a list of the seconds when each of them was on screen.

```sh
bin/cw run video.frames.slides lecture.mp4 -o lecture/
bin/cw run video.frames.slides lecture.mp4 --steps all -o lecture/
bin/cw run video.frames.slides webinar.mp4 --box 0,0,1440,1080 -o webinar/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. The folder gets `lecture.document.pdf` with the slides
and `lecture.times.json`:

```json
{"count": 2, "slides": [{"page": 1, "shown": [[0.0, 9.5], [50.0, 57.5]]}, {"page": 2, "shown": [[10.0, 49.5]]}]}
```

The times are exact to half a second.

## What becomes a page

- A picture that stands still for two seconds. Fades and slides that are only flicked past are left out.
- A slide that fills up point by point gives one page, the full one. `--steps all` makes a page for every step.
- A slide that is shown again does not get a second page. Its times are added to the list instead.
- Empty screens are left out.

The speaker's camera picture, a clock or a film on the slide keeps changing, so it is not taken for a new slide. The
page shows one moment of it.

The buttons that a presentation program shows when the mouse moves are not taken for a new slide either, once they have
come and gone on a few slides. The page shows the slide without them, if it was on screen like that for two seconds.

## Settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `steps` | `last` | `all` keeps every step of a slide that fills up. |
| `min_seconds` | `2` | Raise it to leave out slides that were shown only briefly. |
| `change` | `1` | How many percent of the picture have to change for a new slide. |
| `box` | whole picture | Where the slides are, as `x,y,width,height` in pixels. |

## When the result is not right

- **One slide comes out twice.** The speaker sat still for a long time and then moved: cut the speaker away with
  `box`, or raise `change` to 3. Or the recording switched between two views of the slide, one large and one small:
  take one of the pages out with `document.pdf.delete-pages`.
- **Buttons or a menu cover part of a page.** Set `min_seconds` to 1, so that a short moment without them is enough.
  This can add a few pages that were shown only briefly.
- **Slides that look alike are missing.** Lower `change` to 0.3. By default, a single new number on a slide is too
  little to count.
- **There are pages of the speaker.** A camera that stands still looks like a slide. Take these pages out with
  `document.pdf.delete-pages`.
- **A program or a website** that is shown live gives a page for every menu that opens and every place where it stopped.

## Go on with the PDF

The pages are pictures, so their words cannot be searched yet. `document.ocr.searchable-pdf` adds the words, and
`document.pdf.compress` makes the file smaller.
