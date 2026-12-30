# Extract links from a PDF

`document.extract.links` scans every page of a PDF and extracts external URLs, `mailto:` links, internal page jumps, and named destinations along with their visible anchor text, bounding boxes, and a summary of unique domains.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `kind` | enum | `all` | `all`, `external` (URIs/remote/launch), or `internal` (page jumps/named destinations). |
| `include_anchor_text` | boolean | `true` | Extract the text inside each link's bounding box. |
| `deduplicate` | boolean | `false` | Keep only the first occurrence of each unique target URL or page within a file. |

For remote files, the report includes the target path in `file`. A link to page one of a different file is a separate destination. Each bounding box uses the page as displayed, including rotation.
