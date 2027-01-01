# Print flash cards

Write one card in each row, the front first and then the back. You can save the
list from any spreadsheet.

```csv
question,answer
Capital of Japan,Tokyo
"Red, green and blue",The colours of a screen
Good morning,صبح بخیر
```

```sh
bin/cw run document.generate.flash-cards cards.csv -o cards.pdf
bin/cw run document.generate.flash-cards words.csv --card_width 74 --card_height 52 --paper a3 -o words.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

1. Print on both sides at 100%, without "fit to page". Choose "flip on long
   edge", or make the cards with `--turn short-edge` for "flip on short edge".
2. Print the first two pages and hold them against the light. Each answer
   should lie behind its question, with the same small number.
3. Cut along the lines. They are only on the fronts, because most printers
   move the second side by a millimetre or two.

If your printer has no second side, print the odd pages, put the paper back in
and print the even pages.

Good to know:

- Words that hold a comma need quotation marks. Lists with tabs or semicolons
  work without them.
- A first row such as `question,answer` or `front,back` is left out. For other
  headings, add `--first_row headings`. If those words are a real card, use
  `--first_row card`.
- Long text is made smaller, down to 6 points. If it still does not fit, you are
  told which card to shorten.
- Each side can have its own language, also one written from right to left. The
  letters come from the fonts on your computer.
