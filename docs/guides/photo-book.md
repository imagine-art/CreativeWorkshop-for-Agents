# Make a photo book

Put your photos into a ZIP and turn them into a book:

```sh
bin/cw run document.generate.photo-book holiday.zip --title "Italy" --subtitle "Summer 2026" -o italy.pdf
bin/cw run document.generate.photo-book holiday.zip --captions captions.csv --order date --photos_per_page 4 -o italy.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Each page is arranged to suit the shapes of its photos. No photo is cropped, and the photos stay in order.

**Chapters.** Each folder in the ZIP becomes a chapter with the name of the folder. Put numbers in front to sort them: `01 Rome`, `02 Naples`. The numbers are not printed.

**Captions** come from a list, which you can save from any spreadsheet:

```csv
file,caption
IMG_0412.jpg,Our first evening
IMG_0431.jpg,"Rain, rain, rain"
```

If two folders have a photo with the same name, write the folder too, such as `Rome/IMG_0412.jpg`.

**The cover** appears when you give a `title`. It shows the first photo, or the one called `cover.jpg`.

**Order.** Photos follow their names, with 2 before 10. `--order date` uses the day and time the photo was taken.

Good to know:

- The result names photos that have too few pixels for a sharp print at their size. Use fewer photos on a page only if they have enough pixels.
- Larger photos are reduced to 300 dots per inch. For a smaller file to send around, use `--dpi 150`.
- HEIC photos from an iPhone cannot be read. Save them as JPEG first. The result lists the ones it left out.
- A book takes up to 1000 photos.
- Nothing is printed up to the edge of the paper, unless you choose a `background` colour. A print shop then needs extra colour around each page (bleed), which this does not add.
- To print it at home as a folded booklet, use `document.pdf.booklet` on the result.
