# Read recurring fields on PDF pages

For a stack of invoices with the same layout, name the rectangles containing
the values you need. Each page can have a different size as long as the
fields stay in the same relative positions. The page needs a text layer.

```sh
bin/cw run document.extract.regions invoices.pdf --regions "number=65,0,100,20 | total=65,75,100,90" -o values.json
```

## Choose the areas

Use `name=left,top,right,bottom`. Measure each edge as a percentage from
the top left of the page as displayed, after cropping and rotation. For
example, `65,0,100,20` reads the rightmost 35% of the top fifth. Separate
areas with `|` and give each one a distinct name. Without `--regions` the
utility reads the top and bottom fifths as `header` and `footer`.

A letter belongs to a rectangle when its centre falls inside. A centre
exactly on a shared edge goes to the area on the right or below. Overlapping
rectangles can return some of the same text.

Use `--pages "2,4-6"` to read part of a file. The report preserves the
original page numbers in selection order and includes each page once.

## Try the sample

```sh
bin/cw run document.extract.regions conformance/fixtures/document/sample.pdf --regions "title=0,0,100,8.5 | body=0,8.5,100,50 | footer=0,80,100,100" -o fields.json
```

The first record in `pages` should look like this.

```json
{
  "page": 1,
  "fields": {
    "title": "CreativeWorkshop",
    "body": "Page one sample text.",
    "footer": ""
  }
}
```

Empty fields keep their names. A page listed in `pages_without_text` has
no nonblank text in its visible crop and may need OCR. A missing value on
a page that has text elsewhere can mean the layout moved. Check a few
pages before processing a batch. Text behind other artwork can still be
read, so use this for extraction only.
