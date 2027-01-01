# Copy both sides of an ID card onto one page

Photograph the front and the back of a card with your phone and get a PDF page with
both, straightened and as large as the real card, ready to print. It works for ID,
bank, licence, insurance, student and library cards.

```sh
bin/cw run document.scan.id-card front.jpg --back back.jpg -o card.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

**Print it at 100%,** not "fit to page". The copy then measures 85.6 x 54 mm, like the
card. Everything happens on your computer; the photos are not sent anywhere.

| Setting | Default | What it changes |
| --- | --- | --- |
| `back` | none | The photo of the back. Leave it out to copy one side. |
| `paper` | `a4` | `us-letter` for Letter paper. |
| `look` | `color` | `gray` makes a gray copy. |
| `turn_front`, `turn_back` | `0` | Turn a side clockwise by 90, 180 or 270 degrees. |
| `width_mm`, `height_mm` | `85.6`, `53.98` | For a card of another size: its long and short side. |
| `front_corners`, `back_corners` | blank | The four corners, when the card is not found. |

## Take a good photo

- Put the card on a plain table of a clearly different colour, in even light without glare
  or the shadow of your phone.
- Keep a little of the table in view on every side. The card should fill about three
  quarters of the width.
- Take one photo for each side, with one card in it.
- iPhones save HEIC by default. Send or export the photo as JPEG first.
- A slant is fine; the card is pulled straight. A finger may cover a part of an edge,
  but not a corner.

Look at the page before you use it. When an edge was hard to see, the run warns you.

## When the card is not found

The run stops and says which photo it is. Take the photo again, or give the corners of the
card: top left, top right, bottom right and bottom left as you read it, in pixels or as
parts from 0 to 1.

```sh
bin/cw run document.scan.id-card front.jpg --front-corners "210,160;1420,190;1400,960;190,930" -o card.pdf
```

Use `whole` for a picture that shows only the card, such as one from a scanner.

## Which way is up

A portrait on the card shows which way is up, also when you held the phone sideways. A side
without one stays the way it was photographed, or turns along with the front when both
were photographed the same way; the run then asks you to check it. If a side comes out wrong, use `turn_front` or `turn_back`.

## Say what the copy is for

A line across the copy makes it harder to use for anything else:

```sh
bin/cw run document.pdf.watermark card.pdf --text "Only for my bank account, May 2027" -o marked.pdf
```
