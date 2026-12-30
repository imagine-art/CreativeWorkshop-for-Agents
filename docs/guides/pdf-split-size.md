# Split a PDF by file-size budget

`document.pdf.split-size` divides a PDF into sequential parts so every output file stays under a target size limit (for example email attachments or upload portals), and packages the parts into a deterministic ZIP archive with an optional `manifest.json`.

A document that fits is included byte-for-byte. When a split is needed, each part keeps the form fields on its pages. Use an unsigned, unencrypted PDF without embedded files for splitting. Save attachments separately first.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `max_size_kb` | integer (16–500000) | `5120` | Maximum target size per part in kilobytes (1024 bytes). |
| `prefix` | string | `part` | Filename prefix for output parts inside the ZIP (`part_001.pdf`, `part_002.pdf`, ...). |
| `include_manifest` | boolean | `true` | Include a `manifest.json` listing filenames, page ranges, byte sizes, and any oversized single pages. |
| `strict` | boolean | `false` | Raise an error if a single page alone exceeds `max_size_kb` instead of emitting it as a one-page part. |
