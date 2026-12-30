# Draw a diagram from text

`design.diagram.from-text` draws flowcharts, architecture diagrams, sequence diagrams and more. You write what there is
and what leads where, and it arranges everything.

```
direction: right
customer: Customer {shape: person}
shop: Web shop {
  pay: Checkout
  orders: Orders {shape: cylinder}
  pay -> orders: saves
}
customer -> shop.pay: buys
shop.orders -> mail: sends receipt
```

```bash
bin/cw run design.diagram.from-text shop.txt -o shop.svg
bin/cw run design.diagram.from-text shop.txt --sketch true --colors colorful -o drawn.svg
bin/cw run design.diagram.from-text shop.txt --lines square --colors dark -o dark.svg
bin/cw run vector.render.raster shop.svg -o shop.png
```

## How to write it

| Write | To get |
|---|---|
| `mail` | a box named mail |
| `mail: Send e-mail` | a box with other words in it |
| `a -> b`, `a <-> b`, `a -- b` | an arrow, an arrow both ways, a line |
| `a -> b: yes` | an arrow with words on it |
| `shop: { pay; orders }` | boxes inside a box; name them from outside as `shop.pay` |
| `ok: Paid? {shape: diamond}` | another shape: `circle`, `cylinder`, `person`, `cloud`, `document`, `diamond` and more |
| `a -> b: {style.stroke-dash: 4}` | a dashed line |
| `a.style.fill: "#ffd6e0"` | your own colour |
| `# words` | a remark that is not drawn |

A sequence diagram, for who says what to whom:

```
shape: sequence_diagram
app -> bank: pay 20
bank -> app: approved
```

A database table:

```
users: {
  shape: sql_table
  id: int {constraint: primary_key}
  name: text
}
```

This is the [D2 language](https://d2lang.com/tour/intro). Everything it can draw in one picture works here, except icons and
other files, because nothing is downloaded or read while drawing.

## Letters

Latin, Greek and Cyrillic letters work at once. For Urdu, Arabic, Chinese and others, give a TTF font that has the letters:
`--font NotoNaskhArabic.ttf`. When a letter is missing, it stops and names it, so that no diagram has empty boxes. Emoji
count as letters.
