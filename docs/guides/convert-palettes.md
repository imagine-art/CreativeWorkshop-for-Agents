# Move a colour palette between design apps

`color.palette.convert-format` opens the palette of one app in another. Names, groups and the order of the colours stay where the new file can hold them.

```sh
bin/cw run color.palette.convert-format brand.ase --format aco -o photoshop/
bin/cw run color.palette.convert-format brand.ase --format css --prefix brand -o web/
bin/cw run color.palette.convert-format photo.palette --format ase -o swatches/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. The folder holds the new palette and a report.

## Which file for which app

| File | Apps | Names | Groups | Print colours | Transparency |
|---|---|---|---|---|---|
| `ase` | Illustrator, InDesign, Photoshop, Affinity | yes | yes | yes | no |
| `aco` | Photoshop | yes | no | yes | no |
| `gpl` | GIMP, Krita, Inkscape | yes | no | no | no |
| `css` | websites | as variable names | as comments | no | yes |
| `palette` | the other utilities here (JSON) | yes | yes | yes | yes |

All of them can be opened as well, and the other palette utilities read them too: `bin/cw run color.palette.swatches brand.ase` draws the swatches of an Illustrator file.

## Check the report

The report counts what the new file could not hold, under `not_kept`. An empty list means that nothing was lost.

`not_read` names colours that could not be opened. Photoshop saves colours of ink books, such as Pantone, only as a secret number. They are left out and named, never guessed. Change them to CMYK or Lab in Photoshop first.

## Good to know

- **Print colours on a screen are only near.** GPL and CSS hold screen colours, so CMYK is turned into RGB by simple arithmetic, without the profile of a printer. Illustrator shows such colours less bright. For a brand, take the RGB values from its style guide.
- **Lab** colours are read as Adobe stores them (D50). Those that no screen can show become the nearest that one can.
- **Greys** are read as light: 0 is black and 100 is white.
- **CSS:** every variable that holds a colour is read, and one that points to another is followed. If a dark theme sets a variable again, the first value counts and the report names it. Themes of shadcn/ui and Tailwind keep only the numbers of a colour. `222 47% 11%` is read as HSL, but not in a variable for a distance, such as `--card-padding: 0 5% 10%`. Other bare numbers, such as `37 99 235`, are read when the file uses them in a colour, as in `rgb(var(--brand))`, or when the name has `color` in it. `color-mix()` is worked out, and `light-dark()` gives its light colour. The report does not list its dark colour. The report names colours that are written in a way it cannot read.
- **Aseprite** drawings also end in `.ase`. Save their palette as GPL in Aseprite.
