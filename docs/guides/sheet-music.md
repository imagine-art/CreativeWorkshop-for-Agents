# Draw sheet music

`design.typeset.sheet-music` engraves notes, lyrics and chord names for print, lessons and videos.

```bash
bin/cw run design.typeset.sheet-music song.txt -o song.svg
bin/cw run design.typeset.sheet-music song.txt --transpose -3 -o lower.svg
bin/cw run design.typeset.sheet-music score.musicxml --paper a4 --page 2 -o page-2.svg
bin/cw run vector.convert.pdf page-2.svg -o page-2.pdf
```

## Write a song as text

This is ABC notation. Save it as a text file.

```
X:1
T:Ode to Joy
C:Ludwig van Beethoven
M:4/4
L:1/4
K:D
"D"FFGA|"A"AGFE|"D"DDEF|"A"F>EE2|
w:Joy-ful joy-ful we a-dore thee God of glo-ry Lord of love
```

| Line | Meaning |
|---|---|
| `T:` `C:` | title and composer |
| `M:4/4` `L:1/4` | the time, and how long a plain letter lasts |
| `K:D` | the key; this line is needed, and the notes follow it |
| `C D E` `c d e` `C,` `c'` | low, higher, lower still and higher still |
| `C2` `C/2` `z` | twice as long, half as long, a rest |
| `^F` `_B` `=F` | sharp, flat, natural |
| `[CEG]` `"Am"` | notes at the same time, a chord name above |
| `\|` `\|]` `\|: :\|` | bar line, end, repeat |
| `w:` | lyrics for the notes above; `-` splits a word |

## Use a music program

MuseScore, Finale, Sibelius, Dorico and others save MusicXML (`.musicxml`, `.xml`, `.mxl`). Use it for several voices or
instruments. MEI and Humdrum files work too. MIDI does not: it has sounds, but no written notes.

## Good to know

- `transpose` counts semitones and moves the key and the chord names along.
- The result says how many pages and notes there are. `left_out` names what the text has and the drawing does not, such as
  the tempo of ABC text.
- Titles and lyrics can have Latin, Greek and Cyrillic letters. Give a `--font` for others. Words that run from right to
  left, such as Urdu and Arabic, cannot be put under notes yet, and it stops instead of drawing them the wrong way round.
