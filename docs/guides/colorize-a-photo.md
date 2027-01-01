# Colour a black-and-white photo

```sh
bin/cw run image.restore.colorize grandparents.jpg -o in-colour.jpg
bin/cw run image.restore.colorize grandparents.jpg --vividness 0.7 -o soft-colour.jpg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

An AI model looks at the whole picture, works out what is sky, skin, grass or brick, and gives each a likely
colour. The light and dark of the photo stay as they were, so no detail is lost or made up.

- **The colours are a guess.** A coat that was red may come out blue. Do not use the result as evidence of what
  something looked like, and say that it was colourised when you publish it.
- `--vividness` runs from 0 (stays black and white) to 2. Try 0.7 for the muted look of an old print.
- A yellowed or sepia scan works too. Its old tint is replaced. So are the colours of a colour photo.
- Small things in a busy picture may stay gray or pick up a stray colour. Crop to the part that matters and colour
  that, because the model always sees the picture at 512x512.
- Damage is coloured as well. Clean the scan first.

The result has the same size and file type, and keeps its transparency. It has 8 bits a channel, also when the
scan was 16-bit gray. It runs offline on the CPU, in under ten seconds and with 3 to 5 GB of memory. The first use
downloads about 1.1 GB.
