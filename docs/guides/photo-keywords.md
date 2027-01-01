# Give photos keywords

```sh
bin/cw run image.analyze.tags holiday.jpg -o holiday.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The answer lists what is in the photo, the surest first:

```json
{
  "count": 6,
  "keywords": "horse riding, outdoor activity, sport, horse, animal, farm animal",
  "tags": [
    { "word": "horse riding", "score": 0.87 },
    ...
  ]
}
```

`keywords` has them in one line, ready to paste into a media library. The first run
downloads a model of about 215 MB. After that everything stays on your computer.

A higher score means a surer word. We checked 80 keywords from 400 test photos by eye:
about two in three with a score below 0.7 were right, and nearly nine in ten above it.
Common objects, such as a dog, a pizza or a train, do better than activities and places.

| Setting | Default | What it changes |
| --- | --- | --- |
| `sure` | 0.5 | The lowest score that counts. 0.7 gives fewer and surer words. 0.3 finds more, with more mistakes. |
| `most` | 20 | The largest number of keywords. |
| `broader` | true | Also gives the broader words, such as animal for dog, so that a search for either finds the photo. |
| `words` | | Your own words in place of the built-in list. |

## Your own words

Sort product photos, rooms or anything else by words you choose. Write them in English
with commas between them. Short descriptions work too:

```sh
bin/cw run image.analyze.tags bike.jpg --words "red bicycle, blue bicycle, helmet, bicycle bell" -o bike.json
```

Only words that fit are given. When none fits, `count` is 0. Say what is in the photo, not
what is missing: "no dog" also finds photos with a dog.

## What it cannot do

- It sees the main things in a photo. Small things at the side are often left out.
- It misses people in about four in ten photos that show them, mostly when they are small.
- It does not guess at work, faith, age or health, as these cannot be seen.
- A very wide or tall picture is squeezed into a square first. Cut it into parts for better words.
- It does not count, and it does not know names of people, places or brands.
- It can take things for others that look alike. Check the words before you publish them.

Of an animated picture, only its first frame is used. A separate poster in an animated PNG is skipped.
