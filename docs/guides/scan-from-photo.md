# Scan a page with a phone photo

```sh
bin/cw run document.scan.from-photo conformance/fixtures/image/page-photo.jpg -o scan.png
bin/cw run document.scan.from-photo receipt.jpg --look black-and-white -o receipt.png
bin/cw run document.scan.from-photo letter.jpg --paper letter --look original -o letter.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

A page photographed on a table lies crooked, is wider at the near end than at
the far one, and is darker on one side or under your hand. This finds the four
corners of the page, pulls it flat into a rectangle, and evens out the light,
the way a scanning app does. Nothing leaves your computer.

- **`look`** chooses what the scan looks like.
  - `clean` makes blank paper white all over and takes off soft shadows and
    the tint of a lamp. Ink, stamps, highlighter and printed pictures keep
    their colours. A grey box or a shaded row of a table stays grey.
  - `original` only flattens the page. Use it for a photograph or a drawing,
    where light and dark are the picture.
  - `gray` is `clean` without colour.
  - `black-and-white` leaves ink and paper only. It is the smallest file and
    prints well. Pictures on the page turn to black and white patches.
- **`paper`** is the shape of the page. With `auto` the shape is worked out
  from how the page lies in the photo, and a page close to A4, Letter or Legal
  gets exactly that shape. Name the paper when you know it and the photo was
  taken from far to one side. A receipt or a card keeps its own shape.
  The shape shows in how both pairs of sides run together. Leaning the phone
  back with the page square to it leaves two sides level, and then nothing in
  the photo says how long the page is: the scan comes out too short and a
  note says so. Name the paper for such a photo, or turn the phone a little.
- **`corners`** gives the corners yourself when the page is not found: four
  points from the top left clockwise, such as
  `--corners "0.08,0.1;0.93,0.12;0.9,0.95;0.05,0.9"` as parts of the photo, or
  in pixels. Start at another corner to turn a page that was photographed
  sideways or upside down.

The scan is a PNG as large as the page is in the photo, so no detail is lost.
A 16-bit photo stays 16-bit and the colour profile stays. The result lists
the corners that were used and the paper it took the page for.

## Taking the photo

- Put the page on a table of another colour than the paper, with all four
  corners in the photo. White paper on a white cloth or a busy pattern can be
  missed.
- Hold the phone over the middle of the page. A slant is fine. Flatten curled
  pages: a bent page stays bent.
- When no page is found the whole photo comes back with a note, and nothing is
  guessed.
- A page with one corner cut off by the photo is found from its sides, and the
  missing corner is white in the scan. When a whole side is out of the photo,
  the part that shows is straightened and a note says so.

## What to do next

- Put several scans into one file with `image.convert.pdf`, then make it
  searchable with `document.ocr.searchable-pdf`.
- For a PDF from a flatbed scanner, use `document.scan.cleanup`.
- To level a photo that is not a page, use `image.geometry.straighten`.
