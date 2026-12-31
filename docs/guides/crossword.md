# Make a crossword puzzle

Turn a list of words and clues into a crossword to print, for a class, a party or
an activity book. The answers are at the end.

![A crossword and its answers](crossword/example.png)

Write one word and its clue on each line, as in [space.txt](crossword/space.txt):

```text
# Space
planet: Earth is one
Neil Armstrong: The first person on the Moon
comet: A ball of ice with a bright tail
```

```sh
bin/cw run document.generate.crossword space.txt -o space.pdf
bin/cw run document.generate.crossword space.txt --hints first-letters --paper a5 -o easy.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **Many puzzles in one file:** begin each with a line such as `# Animals`.
- **From a spreadsheet:** save words and clues in two columns as CSV or
  tab-separated text, and give the file the ending `.txt`.
- **For small children:** leave the clues out. The words are then listed below
  the puzzle, to be fitted in.
- **Another puzzle from the same words:** change `arrangement`, for example so
  that neighbours in class cannot copy.
- **To learn a language:** write the words in one language and the clues in
  another.

## Languages

Urdu, Arabic, Persian and Hebrew puzzles run from right to left. Vowel marks are
left out, as in newspapers. In Hindi and similar scripts, a square holds a letter
with its vowel sign, so fewer words cross. Set `language` for the headings of
other languages (`tr` also writes i as İ), and `accents` to `false` to write É as E.

Your computer needs a font for the letters you use. Windows and macOS have them
for most scripts. On Linux, install the Noto fonts.

## Good to know

- 10 to 40 words of 4 to 10 letters work best. Up to 100 are read, but small paper
  has room for about 35. Set `size` to 40 to fit more, in smaller squares.
- A word that shares no letter with the others cannot be placed. The result then
  names it in a warning.
- If the word itself holds a comma, put it in quotes: `"Rome, Italy": a city`.
- The words cross here and there, as in puzzles for school. A newspaper grid,
  where nearly every letter is crossed, needs a dictionary to fill it.
