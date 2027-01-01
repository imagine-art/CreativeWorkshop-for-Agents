# Make a star map poster

`design.chart.star-map` draws the night sky as it stood above a place at a moment that matters: a birthday, a wedding, a first date.
It gives a poster to print or frame.

![The sky above Paris on a June night](star-map/example.png)

The folder gets the poster as an SVG and a JSON report. Write the place, then the local date and time. Up to four more lines are printed under the sky, as in [night.txt](star-map/night.txt):

```text
Paris, France
2019-06-21 23:30
The night we met
Anna & Leo
```

```bash
bin/cw run design.chart.star-map night.txt -o poster/
bin/cw run design.chart.star-map night.txt --size 18x24in --style paper --names both -o large/
bin/cw run vector.convert.pdf poster/night.vector.svg -o poster.pdf
```

- **Place:** a city in many languages, with its country or state if several share the name, such as `London, Canada`. The larger city wins
  if you do not say which; the JSON report names the one that was found. For any other place give the point, north and then east:
  `Our cabin @ 61.2, 8.5`.
- **Time:** `2019-06-21 23:30` or `21 June 2019 11:30 pm`, in the years 1800 to 2050. It is the time that a clock there showed, with summer
  time as it was then. Near a border, or for a point far from any city, check `hours_ahead_of_utc` in the report and set `--utc_offset +5:30`
  if it is wrong.
- **Reading the map:** the middle is the sky straight above and the circle is the horizon. Hold the map over your head and turn it
  until north on the map faces north: that is why east is on the left.
- **By day:** the stars are drawn even if the sun was up and hid them. The report says `day`, `twilight` or `night`.
- **Names:** `--names` takes `constellations`, `stars`, `both` or `none`. A name with no room is left out.
- **A quieter picture:** `--faintest 4` draws the stars that a suburb shows. `--lines false`, `--milky_way false`,
  `--planets false` and `--details false` leave out the rest.
- **Letters:** Latin, Greek and Cyrillic work at once. For others give a `--font` that has them.

The moon and the planets are drawn larger than they are. Their places agree with an almanac to about a fifth of a degree, less than half
the width of the moon. The air near the horizon, which lifts everything there by up to half a degree, is left out.
