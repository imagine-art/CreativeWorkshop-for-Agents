# Search pictures by words

Compare every picture in a folder with a phrase:

```sh
bin/cw run image.analyze.embed photos/*.jpg --phrase "a red car at night" -o found/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Each picture gets a file such as `found/beach.embed.json`:

```json
{
  "model": "siglip2-base-patch16-224",
  "dimensions": 768,
  "vector": [0.012, -0.034, "..."],
  "phrase": { "text": "a red car at night", "similarity": 0.1105, "vector": ["..."] }
}
```

The picture with the highest `similarity` fits the phrase best. Scores are low even for a good match, around 0.1, so compare the pictures with each other instead of looking for a high number. Only compare scores of the same phrase. Something always comes first, even when no picture fits.

This lists the best five:

```sh
python3 -c '
import glob, json
found = [(json.load(open(f))["phrase"]["similarity"], f) for f in glob.glob("found/*.json")]
for score, name in sorted(found, reverse=True)[:5]: print(score, name)'
```

## Find similar pictures

Leave out `--phrase` to get only the `vector` of each picture. Multiply two vectors number by number and add up the results: the closer to 1, the more alike the pictures are. Keep the vectors, and a later search only has to work out the new phrase or picture. Vectors from another `model` cannot be compared.

To find copies of the same photo, use `image.analyze.duplicates` instead.

## Good to know

- The model sees the picture at 224 by 224 pixels, so small details and small text are missed.
- Phrases of up to about 40 words work. English works best. Other languages work less evenly.
- Transparent areas count as white.
- Setup downloads about 790 MB once. After that it works offline, on the processor.
