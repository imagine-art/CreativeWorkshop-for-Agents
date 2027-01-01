# Check spot ink names before printing

When a job calls for one varnish, check that the cover and inside pages use
the same name. A difference as small as `Varnish` and `VARNISH` can matter
to the printer.

```sh
bin/cw run document.extract.spot-inks packaging.pdf -o inks.json
bin/cw run document.extract.spot-inks packaging.pdf --pages "1,3-5" -o selected.json
```

Omit `--pages` for the whole file. The report keeps the original page
numbers, starting at 1. An ink appears only once per page, even if several
resources declare it.

For example, these entries in `spot_inks` tell you to check page 2 with the
designer before sending the job to press.

```json
[
  {"name": "VARNISH", "pdf_name": "/VARNISH", "pages": [2]},
  {"name": "Varnish", "pdf_name": "/Varnish", "pages": [1, 2]}
]
```

Compare `pdf_name` if two entries look identical. It preserves the name
bytes in escaped PDF syntax. For example, `/Cut#20Line` means `Cut Line`.
Names that cannot be decoded as UTF-8 stay escaped in the display name.

## What the report covers

- `pages_checked` includes selected pages even if they have no named inks.
- The scan looks for Separation and DeviceN declarations in page resources,
  including inherited resources, forms, images, patterns and shadings.
- `process_channels` lists explicit Cyan, Magenta, Yellow and Black names.
  Ordinary CMYK artwork alone adds no entries. `special_names` lists All and None.
- A shared resource may declare an ink that a page never paints. The scan
  does not interpret drawing instructions, inline images or annotation appearances.
  Use the printer's separation preview to confirm which plates will print.
