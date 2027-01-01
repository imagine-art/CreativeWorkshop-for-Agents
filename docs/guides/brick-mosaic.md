# Build a photo from toy bricks

```sh
bin/cw run image.convert.brick-mosaic cat.jpg -o cat-mosaic/
bin/cw run image.convert.brick-mosaic portrait.jpg --plates_across 4 --palette grays --dither true -o portrait-mosaic/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get three files:

- **Plan (PDF):** the finished look with its size, the pieces to buy, and one
  page for each base plate. Every piece is drawn where it goes, with the number
  of its colour, and the pieces for that plate are counted below.
- **Preview (PNG):** the finished mosaic with its studs.
- **Pieces (CSV):** colour, size and count, for a shop or a spreadsheet.

A mosaic is made of base plates with 16 x 16 studs, each 12.8 cm wide. No piece
crosses from one plate to the next, so several people can build at once.

- **Size:** `plates_across` sets the detail and the size. Four plates are
  51.2 cm wide. A face needs at least three. The picture is cut around its
  middle to fill whole plates.
- **Colours:** `palette basic` uses the 12 colours that are easiest to find,
  `palette grays` only black, white and two grays. `most_colors` leaves out the
  ones that are missed least.
- **Pieces:** `sizes single` uses only 1 x 1 pieces, for an even look of dots.
  `mixed` needs far fewer.
- **Shades:** `dither` mixes two colours where the right one is missing. It
  works best with grays and from a few steps away, and needs many more pieces.

A close crop with a plain background works better than a wide view.

The colours have the names that brick shops use, with screen values close to the
plastic. Not every size is sold in every colour: before you order, check the list
in the shop. Two 1 x 2 pieces can always stand in for a missing 1 x 4.
