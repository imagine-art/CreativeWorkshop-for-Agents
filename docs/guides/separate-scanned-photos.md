# Separate photos that were scanned together

Lay four or six old prints on the scanner at once, scan them as one picture, and
get every photo back as its own file: found where it lay, turned straight by its
own edges and cut out at the full quality of the scan.

```sh
bin/cw run image.geometry.separate-photos scan.jpg -o photos.zip
```

On Windows, use `bin\\cw.cmd` instead of `bin/cw`.

The archive holds `photo-01.png`, `photo-02.png` and so on, in reading order:
rows from the top, each row from the left.

| Setting | Default | What it changes |
| --- | --- | --- |
| `background` | `auto` | What shows around the photos. The lid of the scanner is found by itself. Say `light` or `dark` when prints lie against the sides of the glass, so that little of the lid shows there. |
| `straighten` | `true` | `false` cuts each photo upright as it lay, with the lid in its corners, and changes no pixel. |
| `trim` | `0.5` | Percent of a photo's shorter side taken off every edge. It removes the thin line of lid or shadow that a cut at the very edge leaves. `0` cuts exactly at the edge of the paper. |
| `smallest` | `10` | Smallest thing kept as a photo, as a percent of the scan's shorter side. Raise it to leave out stamps and scraps, lower it for very small prints. |
| `format` | `png` | `png` keeps every pixel as scanned. `jpeg` gives files a few times smaller. |

How the photos are found:

- **Any lid.** White, grey, black or coloured, and lit unevenly, as under a lid
  that a thick album holds up. The strip of the scanner's own frame where the
  glass ends is left out.
- **By their edges, not by their pictures.** Each of the four edges of a photo
  is followed along its whole length on the full scan, so a photo is usually
  placed to within a pixel and turned to within a tenth of a degree. A white rim
  around a print on a white lid stays on the print: the paper is a shade
  different from the lid, and along a whole edge that shows.
- **The shadow is not the photo.** A print lies a little above the lid and casts
  a thin shadow along two of its edges. The cut is made where the paper begins
  behind it. Where a print is as dark as its own shadow nothing tells the two
  apart, and the cut is made where the shadow begins; the trim takes that line
  off.
- **Photos close together.** On a full sheet, 3 millimetres of lid between two
  prints is enough: one hundredth of the longer side of the scan. Closer than
  that, two prints may come out as one picture.
- **A straight photo is not redrawn.** A photo that lies straighter than a
  twentieth of a degree is cut out as it is, every pixel the one that was
  scanned. A crooked one is turned once, with a smooth filter.
- **JPEG scans.** A JPEG file stores the lid in blocks and lets strong edges
  ring into them. Both are read from the file and not taken for edges.
- **What the scan carries goes along.** 16-bit scans stay 16-bit in PNG, and the
  colour profile and the dots per inch are written into every photo. When the
  scan states its dots per inch, the report gives the size of each print in
  millimetres.

The run reports, for every photo, where its corners lay in the scan, how far it
was turned and how many of its four edges were found. It says so in plain words
when something is not as it should be:

- **Photos that touch or overlap** come out as one picture, and the run says
  which file that is. Lay them apart and scan again.
- **Edges that do not show**, such as a round print, or a photo as pale as the
  lid with no rim and no shadow: the photo is cut by what the picture shows and
  named in a note.
- **No separate photos**: one photo that fills the scan, or an empty lid, comes
  back whole as `photo-01` with a note, so nothing is lost.
- **More than 60 photos** on one scan: the run stops and says how many it
  found, so that no archive comes back with photos missing. Scan fewer at a
  time, or raise `smallest` when stamps and scraps are being counted.

What it does not do: it does not turn a photo that lay on its side or upside
down the right way up (use `image.geometry.rotate`), and it does not clean
dust or scratches. A photo that is almost the tone of the lid all over, such as
a night sky on a black lid, is found by its outline alone. Dust on its edges or
a heavily compressed JPEG can break that outline, and then the photo can come
out in pieces. Wipe the glass, scan to PNG or TIFF or a JPEG of good quality,
and lay a sheet of paper of another tone behind such prints.

For the cleanest result, wipe the glass, leave a finger's width between the
prints and the sides of the glass, and scan at 300 or 600 dots per inch.
