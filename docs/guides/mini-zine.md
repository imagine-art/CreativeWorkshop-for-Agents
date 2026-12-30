# Print a one-sheet mini-zine

A mini-zine is an eight-page booklet made from one sheet of paper with a single
cut and no staples. Start with a PDF of up to eight pages in reading order, with
the front cover on page 1 and the back cover on page 8. Run

```sh
bin/cw run document.pdf.mini-zine pages.pdf -o zine.pdf
```

Print `zine.pdf` on one side of the paper, in landscape at actual size. The top
row prints upside down on purpose.

1. Fold the sheet in half along the long middle line and open it again.
2. Fold it in half the other way, then fold each end back to its middle fold, so
   the dotted lines become creases. Open it flat.
3. Cut along the dashed line. It runs along the middle half of the long middle
   line only, so the sheet stays in one piece.
4. Open the sheet, fold it along the long middle line with the pages outside,
   and push the two ends together so the cut opens into a diamond.
5. Flatten it into a booklet with the front cover on top.

For a zine read from right to left, on US Letter with wider margins, run

```sh
bin/cw run document.pdf.mini-zine pages.pdf --paper us-letter --binding right --margin_mm 6 -o zine.pdf
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

A PDF with fewer than eight pages gets blank pages at the end. If you want your
last page to be the back cover, insert blank pages before it yourself. A PDF
with more than eight pages stops with a message; pick eight pages with
`document.pdf.extract-pages`, or print a longer PDF as a folded booklet with
`document.pdf.booklet`. To make a zine from photos, combine them into a PDF
with `image.convert.pdf` first.

| Setting | Default | What it changes |
| --- | --- | --- |
| `paper` | `a4` | Whole sheet size. Choose `a3`, `a4`, `a5`, `us-letter` or `us-legal`. Each zine page is one eighth of the sheet. |
| `margin_mm` | `4` | Inset each page by 0 to 20 mm on all four edges, so nothing is lost on a fold or the cut. |
| `binding` | `left` | Spine edge when looking at the front cover. Use `right` for languages read from right to left. |
| `guides` | `true` | Draw a dashed cut line and dotted fold lines. Set `false` for a clean sheet. |

Each page is centred and scaled proportionally into its eighth, respecting its
crop and rotation, so tall, wide and turned pages all keep their shape.
Selectable text and vector artwork stay intact. Scans remain images. Printable
annotations and form field appearances become static page content. Hidden and
screen-only notes are excluded. Links are omitted. The original PDF stays
editable. The zine stops if the PDF has optional layers because hidden artwork
could appear in print; export a copy without layers first.
