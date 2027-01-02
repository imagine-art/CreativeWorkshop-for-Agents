# Place captions away from faces and text

`video.subtitle.place` sets the placement and position of each line, and keeps that placement and position off a face, lettering or a busy area. The words and the times stay the same.

```sh
bin/cw run video.subtitle.place talk.mp4 --subtitle talk.srt -o placed/
bin/cw run video.subtitle.place talk.mp4 --subtitle talk.srt --prefer top --avoid faces,text -o placed/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Settings

- `prefer` is auto, bottom or top
- `avoid` is faces, text, busy, or a list of those
- `margin` is the gap from the edge, in percent of the height
- `stay` is how strongly the next caption stays near the last one
- `style` is boxed or plain

## What you get

`placement.json` lists every box. `placed.ass` has the same lines, each with one position. `cover` is the largest share of the line's place that was taken at any moment. If no free place exists, the least bad place is used. `flagged` is true when the line covers a face or lettering, or when more than half of it sits on a busy area.

## Limits

- A face the detector misses can still be covered.
- Lettering is found by its rows of close strokes, light or dark. Very large titles, faint text and a single letter can be missed, and a fence or a brick wall can be taken for text.
- The picture is checked five times a second, so something that flashes by faster can be missed.
- One caption keeps one place for its whole time. It does not follow a face that walks across the shot.
