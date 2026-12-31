# Make a folded greeting card

A greeting card from one sheet of paper: print it on one side, fold it twice,
and it opens like a book, with a photo on the front, a message inside and a
small note on the back. Any printer works, because nothing is printed on the
back of the sheet.

```sh
bin/cw run document.generate.greeting-card photo.jpg --front_text "Happy Birthday, Sara" --message "Dear Sara,\nWishing you a wonderful year.\n\nWith love, Louki" -o card.pdf
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

Print `card.pdf` at actual size (100 percent), on one side of the paper. The
top half prints upside down on purpose.

1. Fold the sheet in half across the middle, along the dotted line, with the
   print on the outside, so the top half goes behind the bottom half.
2. Fold it in half again along the other dotted line, so the front photo is
   on the outside and the back is behind it.

The card is a quarter of the sheet: A4 makes an A6 card (105 by 148.5 mm),
and US Letter a 4.25 by 5.5 inch card that fits an A2 envelope. Thicker paper,
around 160 to 200 g/m², makes a sturdier card; score the folds with a ruler
first.

| Panel | What goes on it | Where it is printed |
| --- | --- | --- |
| front | the photo, and `front_text` under it | bottom right |
| inside left | `--inside_photo` and `inside_text`, either or both | top right, upside down |
| inside right | `message` | top left, upside down |
| back | `--back_photo`, a small photo or logo shown whole, and `back_text` | bottom left |

With `--binding right` the card opens the other way, for Persian, Arabic or
Hebrew, and the front and the back change places. Words written from right to
left are set from right to left.

```sh
bin/cw run document.generate.greeting-card photo.jpg --inside_photo us.jpg --back_photo logo.png --message "تولدت مبارک" --binding right --paper letter --card landscape -o card.pdf
```

## Settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `front_text` | empty | Words under the front photo. `\n` starts a new line. Empty lets the photo fill the front. |
| `message` | empty | The message on the inside right. |
| `inside_text` | empty | Words on the inside left, under `--inside_photo` when there is one. |
| `back_text` | empty | Small words at the bottom of the back. |
| `paper` | `a4` | `a4`, `letter`, `a5` or `a3`. The card is a quarter of it. |
| `card` | `portrait` | `portrait` for a tall card, `landscape` for a wide one. |
| `binding` | `left` | `right` for a card that opens from the left. |
| `photo_fit` | `fill` | `fill` crops a photo to its space, `whole` shows all of it. |
| `margin_mm` | `6` | White edge inside every panel, 0 to 20 mm. 0 prints to the folds. |
| `guides` | `true` | Light dotted lines where to fold. |
| `color` | `#222222` | Colour of the words. |

Each text is set as large as its panel allows and smaller when it is long,
down to 6 points. Words that still do not fit stop the card with a message
that names the text, so nothing is cut off. Words are printed as written:
`#`, `@` and `*` are not read as markup. A letter that no installed font has
stops the card instead of printing an empty box; give a font that has it with
`--font`.

Photos are turned upright the way the camera saved them, and kept at up to
300 dpi for their space. A transparent part shows the paper. A 16-bit or CMYK
photo prints in its own colours. A photo below 150 dpi still prints, and
`props.warnings` says how many pixels it needs to print sharp. An animated
GIF or WebP stops the card; save the frame you want first.

## How it differs from nearby tools

- `document.pdf.mini-zine` and `document.pdf.booklet` lay out the pages of
  a PDF you already have. This tool makes a card from photos and words.
- `image.web.og-card` makes a picture for screens, not a card to fold.
- `document.generate.photo-calendar` makes one page for each month.
