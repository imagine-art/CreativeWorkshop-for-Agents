# Put your icons into one file

A page with thirty icons loads thirty files, or repeats their code in every
place. A sprite is one file that the browser loads once.

```sh
bin/cw run vector.svg.sprite icons.zip -o sprite/
bin/cw run vector.svg.sprite icons.zip --colors text --prefix ui- -o sprite/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds `sprite.svg` and `preview.html`, which shows every icon with its
name. Put the sprite on your website and show an icon like this:

```html
<svg width="24" height="24" aria-hidden="true"><use href="/sprite.svg#home"/></svg>
```

- The name is the name of the file: `Arrow Left.svg` becomes `arrow-left`. When
  two folders hold a file of the same name, the folder goes in front.
- With `colors text` an icon takes the colour of the text around it, so a link
  can change it on hover: `a:hover { color: crimson }`. Use it for icons in one
  colour only, because all colours become the same.
- Without it, icons keep their colours and gradients.
- The sprite has to come from the same website as the page. Browsers do not load
  one from another address.
- Icons with scripts or animations are refused. Fixed-size drawings without a
  `viewBox` are fine as long as they have a size in pixels.

A sprite keeps colours and sharp details that an icon font (`vector.convert.icon-font`)
cannot have.
