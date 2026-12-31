# Make a comic page

`design.comic.page` puts pictures into panels and letters them from a script.

Name the pictures in their order, `1.png`, `2.png` and so on, and put them into a ZIP. Write the script as a text file, with an empty line
between the panels:

```text
TITLE: The Midnight Oven

CAPTION: Karachi, just after midnight.
SARA (thinks): I am so hungry.

SARA (30% 55%): Is it done yet?
OMAR (75% 57%): Almost! Good bread takes time.

SFX: Knock knock

OMAR (shouts): Who is there?!
```

```bash
bin/cw run design.comic.page pictures.zip --script story.txt -o page.png
bin/cw run design.comic.page pictures.zip --script story.txt --page scroll -o phone.png
bin/cw run design.comic.page pictures.zip --script story.txt --page manga --direction right-to-left -o manga.png
```

- **How it is said:** `(whispers)`, `(thinks)`, `(shouts)`, or `(off)` for a voice from outside, without a tail.
- **Where the speaker is:** `(left)`, `(center)`, `(right)`, or the place of the mouth in the picture, from the left and from the top, such as
  `(30% 55%)`. It cannot see who is who. Without a place, the first speaker is taken to be on the left and the next to the right.
  Notes go together with a comma: `SARA (left, whispers): Hush!`
- **Balloons:** they look for the quiet parts of a picture, never cover a mouth with a given place, and stand so that they are read in the order
  of the script.
- **Panels:** `rows` is `auto` or a list such as `2,1,3`. Pictures are cropped to their panel, around the speakers with a given place and the
  part with the most to see.
- **No words:** a single `-` leaves a panel without words. Pictures after the end of the script have none either.
- **Too much text:** letters get a little smaller, for the whole page. If that is not enough, it stops and names the panel.
- **Languages:** Latin letters, Arabic and Urdu work at once. For others give a `--font` that has them.
