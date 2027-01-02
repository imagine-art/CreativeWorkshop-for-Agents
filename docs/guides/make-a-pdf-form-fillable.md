# Make a PDF form fillable

`document.pdf.make-fillable` turns an ordinary PDF form into one that people can type in. It finds the lines, boxes and tick boxes and puts a form field on each.

```sh
bin/cw run document.pdf.make-fillable application.pdf -o application-fillable.pdf
bin/cw run document.pdf.make-fillable contract.pdf --pages 3,5-6 --font-size 10 -o contract-fillable.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

It finds:

- lines to write on, drawn or typed as `________`
- empty boxes, and boxes with a small caption at the top
- tick boxes, square or round
- rows of small boxes with one letter in each
- a signature and its date on one line, when a short upright line divides them

Each field is named after the words next to it, and the Tab key goes from top to bottom. Fields that are in the PDF already stay.

**Check the result.** Open it and press Tab through the fields. A form with an unusual layout can miss a field or get one too many, such as on an empty cell of a table. Use `pages` to leave out pages that only have instructions.

**Fill it in from a list.** `document.pdf.read-form` shows the names of the fields, `document.pdf.fill-form` fills them in from a JSON file, and `document.pdf.mail-merge` makes a copy for every row of a CSV file.

**Scans** are pictures, so there are no lines to find. Use the PDF that the word processor or design app exported. A signed PDF is refused, because a new field would break the signature. So is a form that holds XFA data, as many government forms do: those are fillable already, and Acrobat would not show the new fields.
