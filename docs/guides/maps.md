# Colour a map by a table

`design.chart.map` colours countries or states by the numbers or words of a CSV.

```csv
country,score
France,72
Germany,65
Spain,81
```

```bash
bin/cw run design.chart.map scores.csv --title "Scores in 2026" -o map.svg
bin/cw run design.chart.map scores.csv --region europe --labels both --breaks 60,70,80 -o europe.svg
bin/cw run design.chart.map sales-by-state.csv --region usa --colors "#1d7a46" -o states.svg
bin/cw run vector.render.raster map.svg -o map.png
```

- **Places:** names or ISO codes. Names work in English and in many other languages, such as `Deutschland`, `پاکستان` or `日本`, and so do
  the spellings of the World Bank, such as `Korea, Rep.`.
- **Heading:** the first line is the heading if its first cell says `country`, `state` or the like, or if it has words above a column of numbers.
  If it could also be a misspelled place, it counts as one, so that no line is lost.
- **Numbers:** `1,234.5` and `1.234,5` both work. A column with `1.20` and `2,30` stops with an error, because one of them would be wrong.
- **Names alone:** a list of countries without a second column marks them, for example the ones you have visited.
- **Words:** a column of words, such as languages, gets one colour for each word and a legend. Up to 8, or as many as you give in `colors`.
- **Maps:** the world, continents, the Middle East, South Asia and Southeast Asia, and the states of the USA, Canada, Brazil, India, China,
  Australia, Indonesia, Russia and South Africa. Without `region` it takes the smallest map with all your places.
- **Colours:** every colour gets about as many places, so that one very large number does not hide the rest. `--breaks` sets your own limits.
  Numbers below and above zero run in two colours.
- **Unknown names:** it stops and lists them, with a guess at what was meant. For rows such as `Total` or `Euro area` use `--unknown skip`.
- **Small places:** Singapore or Malta show as a dot when their shape would be too small to see.
- **Letters:** Latin, Greek, Cyrillic, Arabic and Urdu work at once. For others give a `--font` that has them.

The shapes come from [Natural Earth](https://www.naturalearthdata.com/) in the public domain. It draws borders by who controls the land,
not by claims, so places such as Kashmir, Crimea and Western Sahara can look different from an official map of your country. Check them
before you publish.
