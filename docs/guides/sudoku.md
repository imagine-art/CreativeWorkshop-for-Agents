# Make Sudoku puzzles

Print Sudoku puzzles for a class, a waiting room or a puzzle book. The answers are
at the end, and every puzzle has exactly one solution.

![A Sudoku puzzle and the page with the answers](sudoku/example.png)

Write the heading in a text file, as in [club.txt](sudoku/club.txt). More lines are
printed as a note under it:

```text
Maths club
Name: ____________________    Date: ______________
```

```sh
bin/cw run document.generate.sudoku club.txt -o sudoku.pdf
bin/cw run document.generate.sudoku club.txt --difficulty easy --puzzles 20 --paper a5 --seed 7 -o book.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. For puzzles without a heading,
give it an empty text file.

## How hard it is

The dots above a puzzle show its level. Each level needs a way of thinking that the
one before does not, and not only fewer digits.

| Level | Dots | What solves it |
|---|---|---|
| `easy` | 1 | Look where a digit still fits in a row, column or box. |
| `medium` | 2 | Also look which single digit is left for a square. |
| `hard` | 3 | Also compare squares: two that share the same two digits, or a digit that a box can only hold on one line. |
| `expert` | 4 | All of this is not enough. Look for longer patterns, or try a digit and see. |

## The same puzzles again

The `seed` decides which puzzles you get. Note it down: the same seed and level make
the same puzzles on every computer, for example when you need more copies. For new
puzzles, use another number.

A longer book begins with the puzzles of a shorter one. So with the same seed, 20
puzzles are your first 10 and 10 more.

## Good to know

- One run makes up to 200 puzzles, one on each page.
- In the answers, the digits that were printed in the puzzle are bold.
- The heading can have 60 letters, and the note 4 lines and 240 letters.
- To hand out the puzzles without the answers, leave out the last pages when you print.
