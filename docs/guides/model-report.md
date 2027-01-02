# See how well a classifier did

`design.chart.model-report` takes a CSV with the true and the predicted label of every example. It draws a confusion
matrix, and gives accuracy, precision, recall and F1 for every class.

```bash
bin/cw run design.chart.model-report predictions.csv --title "Pets in photos" -o report/
bin/cw run design.chart.model-report predictions.csv --numbers share --theme dark -o report/
bin/cw run design.chart.model-report results.csv --true_column species --predicted_column "model b" -o report/
```

The folder gets the picture as an SVG and the scores as JSON. For a PNG, run `bin/cw run vector.render.raster` on the SVG.

## The table

```csv
true,predicted
cat,cat
cat,dog
dog,dog
```

- Headings such as `true`, `actual`, `y_true`, `label`, `predicted`, `prediction` and `y_pred` are found in any order,
  also between other columns. In a table with two columns and other headings, the first one holds the true labels.
- When it is not clear which column is meant, it stops and lists the columns. Name them with `true_column` and
  `predicted_column`.
- Lines where a label is empty, `NaN`, `NA`, `N/A` or `null` are left out. The report says how many, and how they were written.
  `none` stays, because it can be a real class. If a class is really called `NA`, rename it first.
- `1` and `1.0` are the same class when all labels are whole numbers. `Cat` and `cat` are two classes, and the
  report lists such pairs in `labels_to_check`.

## Read the picture

True labels are down the side and predicted labels along the top, so right answers are on the diagonal. The colour shows
the share of the row: how the examples of one class were divided. That way a rare class is as easy to read as a common one.

Classes are in the order of the alphabet, and numbers in the order of their size. So `low, medium, high` become
`high, low, medium`. Names such as `1 low`, `2 medium` and `3 high` keep their order.

## Read the scores

| Word in the report | What it says |
|---|---|
| `accuracy` | the share of all examples that got the right label |
| `precision` | of everything that was called a cat, the share that is one |
| `recall` | of all cats, the share that was found |
| `f1` | one number for precision and recall together |
| `examples`, `predicted` | how often the class is the true label, and how often it was predicted |
| `every_class_counts_the_same` | the plain average of the classes, called macro average elsewhere |
| `weighted_by_examples` | the average in which common classes count more |

The sums are those of scikit-learn. A class that was never predicted gets a precision of 0 and is named in
`never_predicted`. A class that was predicted but is never the true label is named in `never_true`.

With few examples of a class, its scores can change a lot by chance. Look at `examples` before you trust them.

## Many classes, and other languages

- Up to 150 classes can be drawn. Numbers are left out when they would be too small to read, and the report has them all.
  If the names do not fit, it says which width to choose.
- Latin, Greek, Cyrillic, Arabic and Urdu letters work at once. For Hindi, Chinese and others, give a `font` that has the
  letters. When a letter is missing, it stops and names it.
