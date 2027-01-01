# Load only the part of a font that a page needs

A font with Latin, Greek and Cyrillic is often ten times as large as an English
page needs. This splits it by alphabet. The browser reads the style sheet and
loads the parts that the text on the page uses, and no others.

```sh
bin/cw run font.subset.web-ranges Brand.ttf --url /fonts -o brand-web.zip
bin/cw run font.subset.web-ranges Brand.ttf --keep latin,latin-ext -o brand-web.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

1. Put the `.woff2` files on your website, at the place you gave as `url`.
2. Add `fonts.css` to the page.
3. Write `font-family: "Brand"` in your own styles, as before.

Open `preview.html` to look at every part. `parts.json` lists how many characters
and bytes each one has.

- Run it once for each file of the family: regular, bold, italic. Weight and
  slope are read from the font. A variable font keeps its whole range of
  weights in every part.
- Kerning and ligatures work within a part. Between two alphabets there are none.
- Chinese, Japanese and Korean are cut into parts of 220 characters.
- When you only need a few letters, for a logo or a headline, use
  `font.subset.characters`. It makes a single file.

Fonts that forbid embedding, or being cut into parts, are refused. Whether you may put a font on a
website is decided by its licence, so check that first.
