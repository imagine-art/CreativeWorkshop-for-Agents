# Print passport photos on one sheet

```sh
bin/cw run image.composite.print-sheet portrait.jpg -o sheet.png
bin/cw run image.composite.print-sheet portrait.jpg --size 2x2in --paper 4x6in -o sheet.png
bin/cw run image.composite.print-sheet label.png --width 60 --height 25 --paper a4 --gap 0 -o labels.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The sheet has the exact size of the paper. **Print it at 100%**, without "fit to
page", or every photo comes out too small. Measure one before you cut the rest.

- `35x45` is the size for most passports and visas, `2x2in` for the USA and
  India, `33x48` for China and `50x70` for Canada.
- The paper turns by itself when more photos fit that way.
- The photo is cropped to the right shape, not stretched. Crop it yourself first
  when the head has to have a certain height: this does not measure faces, and
  it does not check the rules of an office.
- `copies` prints fewer than fit. For stickers and labels, use your own `width`
  and `height`.
- Lay a ruler from mark to mark to cut. With `--gap 0` one cut serves two photos.

`photo_detail_dpi` in the result says how sharp the print can be. Under about
200 the photo has too few pixels for its size.
