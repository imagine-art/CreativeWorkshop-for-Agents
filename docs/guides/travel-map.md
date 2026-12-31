# Make a travel map video

`video.generate.travel-map` shows a journey on a moving map. A plane, car, bus, train, ship, bike or walker draws the route from place to
place. Everything runs on your computer, without a map service.

Write a text file with one place on each line:

```text
Karachi
plane: Istanbul
train: Ankara
bus: Göreme @ 38.643, 34.829
plane: Paris = Home again
```

```bash
bin/cw run video.generate.travel-map journey.txt -o journey.mp4
bin/cw run video.generate.travel-map journey.txt --title "Summer trip" --style vintage --width 1080 --height 1920 -o phone.mp4
```

- **How you travel:** `plane:`, `car:`, `bus:`, `train:`, `ship:`, `bike:` or `walk:` before the place you go to. A line without it uses `travel_by`.
- **Places:** the map knows about 7,300 cities by name. When a name fits several of them, it asks for the country or state: `Hyderabad, Pakistan`. When one
  of them is at least five times larger than the others, it takes that one. The `stops` of the result say which cities it used.
- **Other places:** give a position in degrees north, then east, such as `Göreme @ 38.643, 34.829`. South and west are negative.
- **Another name on the map:** write it after `=`.
- **Notes:** lines that start with `#` are left out.
- **Camera:** it follows the vehicle and shows the whole journey at the end. `--camera still` shows the whole journey all the time.

## Limits

- Routes are the shortest ways over the globe, for cars, trains and ships too. They do not follow roads, tracks or coasts, and the counter adds up these
  shortest ways. `--distance off` removes it.
- The closest view is 10 degrees wide. The map has no streets, so it is not for a walk through a city.
- When places are close together, some names have no room in the last picture. The result lists them as `names_without_room`.
- The borders are those of Natural Earth, which shows who controls an area in practice. Names of countries are in English.
- Names can be in Latin, Greek, Cyrillic, Arabic and Urdu letters. Give a `--font` for others.
- Drawing takes a few times as long as the video lasts. `--camera still` or a lower `--fps` is faster.
- The video has no sound. Add music with `video.audio.mix-in` or `video.audio.replace`.
