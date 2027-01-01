# Make word search puzzles

Write one word on each line. A line with `#` begins another puzzle, so one list
can fill a whole activity book.

```text
# Ocean
shark
whale
coral reef
# Fruit
apple
banana
```

```sh
bin/cw run document.generate.word-search words.txt -o puzzles.pdf
bin/cw run document.generate.word-search words.txt --level hard --paper 6x9 -o book.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `level easy` hides words across and down, `medium` also diagonally, and `hard`
  also backwards.
- A puzzle holds up to 40 words of up to 30 letters. The square grows with the
  words, or set `--size` yourself.
- The same list always gives the same puzzles. `--arrangement 2` hides the words
  in other places.
- The answers are at the end, four on a page. `--answers false` leaves them out.

Good to know:

- Each word can be found once. A word inside a longer one, such as SUN in
  SUNFLOWER, is not hidden a second time. If the longer words hold it more than
  once, such as AN in BANANA, the answers show every place.
- Spaces, hyphens and apostrophes are left out of the square, and small letters
  become capitals. For Turkish, write the capitals yourself, because i and ı
  have different ones.
- Words in Arabic, Urdu, Persian or Hebrew run from right to left, also in a
  puzzle that has English words too. The letters come from the fonts on your
  computer.
- The other letters are chosen by chance. Read through a puzzle before you print
  it for children.
