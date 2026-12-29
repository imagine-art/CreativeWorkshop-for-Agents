# Make one object with several shadows

`vector.convert.shadow-sculpture` makes a 3D object whose shadow is one picture from the front, another from the side and, if you like, a third from above. The cover of *Gödel, Escher, Bach* shows the best known example. Letters, logos and simple silhouettes work well. Try it from the repository root.

Save these three drawings.

```sh
echo '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M50 90C10 60 0 40 10 22C20 5 42 8 50 26C58 8 80 5 90 22C100 40 90 60 50 90Z"/></svg>' > heart.svg
echo '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M50 5L95 90H5Z"/></svg>' > triangle.svg
echo '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40"/></svg>' > disc.svg

bin/cw run vector.convert.shadow-sculpture heart.svg --side triangle.svg --top disc.svg -o sculpture/
bin/cw run 3d.render.still sculpture/heart.mesh.stl --view front -o front.png
```

The folder holds the object and `heart.shadows.svg`. That drawing shows the shadows the finished object really casts, measured from the model. Red marks what is missing from a picture. The run also reports the match of every picture in percent.

For pictures in PNG or JPG, trace them first. Dark shapes on a light ground work best.

```sh
bin/cw run image.vectorize.trace cat.png --palette black-and-white --ignore_specks 16 -o cat.svg
bin/cw run image.vectorize.trace dog.png --palette black-and-white --ignore_specks 16 -o dog.svg
bin/cw run vector.convert.shadow-sculpture cat.svg --side dog.svg -o cat-and-dog/
```

## Which pictures work

- **Two pictures** keep their whole shape as long as neither has an empty strip across its full width. The dot of an *i* floats above such a strip, and the other picture loses that strip too.
- **Three pictures** limit each other more. Bold, compact shapes keep the most. With `arrange: auto`, the front or side picture may be mirrored and the top picture turned when all three keep more that way. A mirrored picture reads correctly when you look from the opposite side. Use `keep` to rule this out.
- The object is the largest one that stays inside all the pictures. What is red cannot be added without spoiling another shadow in the same arrangement.
- White shapes let the light through. Set `white` to `solid` when they belong to the silhouette.

## Printing

Sizes are in millimetres, and `size` sets the longest side. STL and 3MF files stand on the printer's plate as they are.

Words often give separate pieces. Pieces that no shadow needs are left out, unless `spare_pieces` is `keep`. If more than one piece is left, `base: auto` puts a plate under them. The plate adds a bar below the front and side shadows, and the reported match leaves it out. A piece that touches neither the plate nor another piece would hang in the air, and the run says so. Parts that reach out sideways may need supports.

Use a small, distant light such as a phone torch. The shadows match for parallel light, and a close lamp makes the far parts larger.

Lettering in an SVG needs its font on this computer. Otherwise the run stops, and the text has to be turned into outlines in the design app.
