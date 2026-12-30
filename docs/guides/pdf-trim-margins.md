# Trim the margins of a PDF for a small screen

A page made for paper has wide margins. On a tablet, an e-reader or a phone
they waste the screen, and the text is small. To cut the empty margins off every
page of `paper.pdf`, run

```sh
bin/cw run document.pdf.trim-margins paper.pdf -o paper-trimmed.pdf
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

Each page is fitted to what it shows, with a little space around it. The run
reports how much larger the pages are then shown:

- `zoom_width` is for a screen as wide as the page, where you scroll down the
  page, as on a phone or a tablet held upright.
- `zoom` is for a screen that shows the whole page at once, as on an e-reader.

An A4 page with ordinary margins of 2.5 cm and a page number at the foot gives
a `zoom_width` of 1.25 and a `zoom` of 1.12: a quarter larger across, and an
eighth larger as a whole page. The page number keeps the page tall, so the gain
is larger across than as a whole.

| Setting | Default | What it changes |
| --- | --- | --- |
| `margin` | `10` | The space to leave around what a page shows, in points. There are 72 points to the inch, so 10 is about 3.5 mm. `0` cuts right at the text. |
| `frame` | `each` | `each` fits every page to what it shows. `same` gives all pages of one size the same frame. `left-right` does that for left and right pages apart. |
| `pages` | every page | The pages to trim, such as `1,3-5`, `4-` for page 4 to the end, `l` for the last page, `odd` or `even`. Pages left out keep their margins. |

## Which frame to choose

With `each`, a page with little on it, such as the last page of a chapter,
becomes a small page and is shown much larger than its neighbours.

With `same`, the pages stay the same size and the text does not jump when you
turn the page. The frame is wide enough for the fullest page, so one page with a
wide table decides the frame for all.

A book printed on both sides has a wider margin on the inside of each page.
`left-right` gives the left pages one frame and the right pages another, so both
lose their own margins:

```sh
bin/cw run document.pdf.trim-margins book.pdf --frame left-right -o book-trimmed.pdf
```

## What counts as margin

The margin is the plain border around what a page shows. On a white page it is
white, and on a dark slide it is the colour of the slide. Page numbers and
running heads are part of the page and stay, and so do notes in the margin and
form fields, also empty ones. Nothing that a page shows is cut.

A scanned page is never quite clean. Dust specks in the margin are ignored, and
so is paper that is darker on one side. A black edge that the scanner left
around the paper is not ignored, because it is drawn like anything else: that
side keeps its margin. Clean such a scan with `document.scan.cleanup` first.

## Nothing is removed

Only the frame of each page changes. The pages keep all they held, so the
words can still be selected and searched, and links, bookmarks and form fields
work as before. A page that was turned or cropped before is trimmed as it is
shown.

To print the PDF on paper again, use the file you started with.

The run says so when a page shows nothing but its background, and when what the
pages show already reaches their edges, so that there was nothing to trim.
Password-protected PDFs are refused. Remove the password with
`document.pdf.decrypt` first. A signed PDF loses its signature, because its
pages change, and the run says so. A file in which nothing is trimmed comes
back byte for byte as it was, so its signature still holds.
