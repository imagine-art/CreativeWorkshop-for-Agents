# Join screenshots into one long picture

Take a screenshot, scroll less than a full screen, and take the next one, so
that each still shows a few lines of the one before.

```sh
bin/cw run image.composite.long-screenshot 1.png --following 2.png --extra-images "3.png,4.png" -o chat.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Lines that two screenshots share appear once. Bars that stay in place while the
page moves, such as the clock, the title and the field for a message, appear once
at the start and once at the end. `--bars remove` leaves them out.

- Give the screenshots in the order they were taken. If you read a chat upwards,
  from the end to the start, that works too.
- All of them must come from the same device, held the same way.
- The same screen twice is used once.
- See-through parts, such as the round corners and the shadow of a window, stay
  see-through.
- If two screenshots share nothing, the run stops and names them, so a missing
  part never goes unnoticed. It also stops if the page repeats itself so much
  that the lines fit in several places.
- A round button that floats over the page shows only in the last screenshot when
  the others share enough lines, about a quarter of the screen.

The picture is a PNG. For a smaller file, use `image.format.convert`.
