# Make bingo cards

![Two cards and the sheet for the caller](bingo/example.png)

Write one word or short phrase on each line, as in [animals.txt](bingo/animals.txt).
A first line such as `# Animals` is the title.
List markers such as `1.`, `2)` and `-` are removed. To keep a number as part
of a phrase, put double quotes around the entire line. For example,
`"1. Advent"` and `"2. Advent"` give the caller two different phrases.

```sh
bin/cw run document.generate.bingo animals.txt -o cards.pdf
bin/cw run document.generate.bingo animals.txt --size 3 --cards 12 --slips true -o easy.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **How many words:** a card of 5 by 5 needs at least 24, of 4 by 4 at least 16,
  and of 3 by 3 at least 8. With about half as many again, the cards differ more.
- **The caller:** the sheet after the cards lists all words in the order to call them. In
  this order, one card alone has the first full line across, down or from corner
  to corner. The sheet says which card, and after how many words, so you know
  how long the game takes. Hand out every card, or another one may be
  first. With 50 cards or more from fewer than 12 words, several can win together;
  the sheet then names them all.
- **To leave it to chance:** set `slips` to `true`, cut out the words and draw
  them from a bag.
- **To learn a language:** print the words in one language and call them in
  another.
- **Long phrases** become small. Print one card on each page for them.
- **Another round:** change `seed` for new cards.

Urdu, Arabic and Hebrew cards run from right to left. Your computer needs a font
for the letters you use. On Linux, install the Noto fonts.
