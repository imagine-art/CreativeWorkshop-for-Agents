# Print a colour PDF in black and white

A colour page costs several times as much to print as a black one, and a single
blue link or a small logo is enough to make a page count as colour. To take all
the colour out of `report.pdf`, run

```sh
bin/cw run document.pdf.grayscale report.pdf -o report-gray.pdf
```

To keep the cover in colour and convert everything after it, run

```sh
bin/cw run document.pdf.grayscale report.pdf --pages 2- -o report-gray.pdf
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `pages` | every page | The pages to convert, such as `1,3-5`, `4-` for page 4 to the end, `l` for the last page, `odd` or `even`. Pages left out keep their colour. |

The result is still a real PDF, not pictures of the pages. Words can be
selected and searched, and links, bookmarks, attached files, form fields and
notes all stay. Form fields can still be filled in, and they stay gray when
someone types in them.

## What the gray looks like

Each colour becomes the gray a black and white photocopy would give it. Yellow
comes out light, blue comes out dark, and red lies in between. Two colours of
the same lightness, such as a mid red and a mid green, become the same gray, so
a chart that tells its lines apart by colour alone may need labels.

Black stays fully black. Text that a print shop file stores as black ink alone
is not turned into a dark gray, which a printer would build from dots and which
makes small letters look soft.

A yellow highlight becomes a very light gray. It is still there, but faint on
paper.

## File size

Photos stay JPEG and keep the quality they had. Scans and pictures that were
gray already are left exactly as they were. The file usually gets a little
smaller.

## What the run reports

The run reports how many of the converted pages showed colour before. That
number is the count of colour pages a print shop would have charged for.

If a page had no colour to begin with, the run says so. Such a page is still
rewritten, so that black stored as a mix of red, green and blue becomes plain
black. Some printers count that mix as colour.

If the run says colour is still left on a page, something there could not be
converted. For that page, use the black and white setting of the printer.

Password-protected PDFs are refused. Remove the password with
`document.pdf.decrypt` first. A signed PDF loses its signature, because its
pages change, and the run says so.
