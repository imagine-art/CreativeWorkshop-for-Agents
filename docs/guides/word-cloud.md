# Make a word cloud

`design.chart.word-cloud` counts the words of a text, or takes your own amounts, and draws them. The folder that you name gets a PNG and an SVG.

```bash
bin/cw run design.chart.word-cloud reviews.txt -o cloud/
bin/cw run design.chart.word-cloud reviews.txt --shape heart --width 1200 --height 1200 --keep "New York" --leave_out "really,thing" -o cloud/
bin/cw run design.chart.word-cloud topics.csv --outline logo.png --colors "#0f766e,#b45309" --background transparent -o cloud/
```

A list has a word or phrase and its amount in each line. A CSV has one column of words and one of amounts:

```text
sourdough: 42
rye bread: 17
Sunday morning: 9
```

- **Amounts:** `1200`, `1,200`, `12.5` and `12,5` are understood. When one amount shows that the comma is for decimals, it is for all of them. A list with both ways is refused.
- **Little words:** words such as "the" and "and" are left out for English, Spanish, French, German, Portuguese, Italian, Dutch and Urdu. The result says which language was taken. For others, name them with `leave_out`.
- **Not everything fits:** words get smaller until all have a place. When some still have none, the result lists them in `no_room`.
- **Sizes:** with `scaling 1` a word with half of the amount is half as high. The default is gentler, so that more words can be read. Long words cover more room than short ones, so use a bar chart when people should compare amounts.
- **Outline:** give a black shape on white, or a cut-out PNG.
- **Letters:** Latin, Cyrillic, Greek, Hebrew, Arabic and Urdu work without a font of your own. Chinese, Japanese and Korean need one. Chinese and Japanese also need a list, since they are written without spaces.
