# Show where amounts go

`design.chart.flow` draws a Sankey diagram: bands that are as wide as the amounts they stand for. Use it for a budget, the results of a
company, the way of visitors through a website, energy or votes.

Write one flow per line in a file such as `budget.txt`:

```text
Salary -> Budget: $4,200
Side job -> Budget: $650
Budget -> Housing: $1,650
Budget -> Food: $720
Budget -> Savings: $2,480
```

```bash
bin/cw run design.chart.flow budget.txt --title "Where the money goes" -o budget.svg
bin/cw run design.chart.flow results.csv --theme dark --share true --colors "Profit=#0a9d58,Costs=#d1495b" -o results.svg
bin/cw run vector.render.raster budget.svg -o budget.png
```

- **Other ways to write it:** `Salary [4200] Budget`, or a CSV with the columns `from`, `to` and `amount`. `source`, `target` and `value`
  work too.
- **Same names join:** a name on the right of one line and the left of another becomes one bar. Capitals count, and the result
  lists names that differ only in them as `similar_names`.
- **Sums:** the amount under a name is what comes in or what goes out, whichever is more. Where the two are not equal, the result lists the
  name under `differences`, which often shows a forgotten line.
- **Numbers:** `1,234.5` and `1.234,5` both work. `1,234` alone is more than a thousand, but in a CSV with
  semicolons the comma is taken for decimals, and the result shows the number under `read_as`.
- **Colours:** `--colors` takes a list, or `name=colour` for single names. In a text file, `:Profit #0a9d58` on its own line does the same.
- **Order:** it moves the bars so that few bands cross. `--order file` keeps your order.
- **Letters:** Latin, Greek, Cyrillic, Arabic and Urdu work at once. For others give a `--font` that has them.
- **Comments:** lines that start with `#` or `//` are left out of a text file.

## Limits

- It shows at most 300 flows. Around 30 are still easy to read.
- Amounts cannot be negative, and nothing can flow in a circle. It stops and names the line or the circle.
