# Turn an SVG into an EPS or EMF file

Print shops and older layout programs often ask for an EPS. Word, PowerPoint and other Windows programs take an EMF. Both keep a logo sharp at any size. Try it from the repository root.

```sh
bin/cw run vector.convert.eps conformance/fixtures/vector/mark.svg --width 80 -o logo.eps
bin/cw run vector.convert.emf conformance/fixtures/vector/mark.svg --width 80 -o logo.emf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## What to expect

- **Size:** `width` is in millimetres. Without it the file keeps the size written in the SVG, where 96 pixels are an inch.
- **Text** becomes shapes, so the file needs no fonts. If a font is not installed here, another one is used and the run says so.
- **Background:** both formats draw on white paper. A see-through colour with nothing below it is mixed with white.
- **Colours** are RGB. Ask the print shop if they want to convert them to CMYK themselves.

## Parts that become pictures

Neither format can hold see-through layers, blur, masks or blend modes, and EMF has no gradients. Only those parts become pictures, and everything else stays as shapes. In an EMF, a gradient still gets the sharp outline of its shape. The result says how many parts are pictures. `picture_dpi` sets how sharp they are: 300 suits most printing, and 150 makes smaller files for slides.

## If it looks wrong in another program

LibreOffice fills shapes in an EMF by a rule of its own. If an outline crosses itself, such as a star drawn in one line, it shows a hole there. Use the SVG or the EPS in that case.
