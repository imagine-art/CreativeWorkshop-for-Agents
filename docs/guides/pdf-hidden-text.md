# Find hidden text in a PDF

An AI agent reads the text inside a PDF, also text that a person cannot see. Someone can use that to give the agent
instructions, which is called prompt injection. Check a PDF from someone else before an agent reads it.

```sh
bin/cw run document.pdf.hidden-text invoice.pdf -o report.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Each page is drawn with and without its text. Where both drawings are the same or nearly the same, the text does not show. Every finding
has its `page`, `text`, `reason` and `box`: left, top, right and bottom in points, from the top left corner of the page.

| Reason | What it means |
| --- | --- |
| `same-colour` | The text has the colour of what is behind it, or nearly. |
| `low-contrast` | Nothing hides it, but it is too faint to notice, such as a very light watermark. |
| `covered` | A picture, a shape or a note lies on it, or it is cut off. |
| `behind-text` | Other text lies on top of it. |
| `invisible` | It is written as invisible or fully transparent text. |
| `invisible-characters` | It is spelled with characters that no font shows. |
| `too-small` | It is smaller than 2 points. |
| `outside-page` | It lies outside the visible page. |
| `hidden-layer` | It is in a layer that is switched off. |
| `replaced` | Programs read this in place of what the page shows, which is in `shown`. |

`hidden_text_found` is true when there is at least one finding. Hidden text is not always an attack: print marks outside
the page, a cropped page and text under a form field are found too. Read the text to decide.

A searchable scan has invisible text on top of its picture. These words are counted in `scanned_pages` and are not
findings. The check does not compare them with the picture. To be sure, draw the page with `document.render.pages` and
read the picture with `image.analyze.text`.

The check does not read attachments, bookmarks, document properties or text inside pictures. It cannot tell when a font
shows other letters than the PDF says. An empty report does not prove that a PDF is safe.

| Setting | Default | What it changes |
| --- | --- | --- |
| `pages` | all | Pages or ranges, such as `1,3-5`. |
