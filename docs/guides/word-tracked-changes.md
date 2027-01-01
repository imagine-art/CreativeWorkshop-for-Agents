# See what changed in a Word document

A client, editor or lawyer sent a Word file back. List every edit and comment in
it, without opening Word:

```sh
bin/cw run document.extract.tracked-changes contract.docx -o review/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get two files:

- **`contract.report.html`** is a page to read or print. It shows each changed paragraph
  with removed words struck through and added words underlined, and below it who
  made each edit and what they commented.
- **`contract.changes.json`** holds the same list for a script or an agent.

One entry looks like this:

```json
{
  "number": 1,
  "kind": "deletion",
  "author": "Client",
  "date": "2026-12-01T10:00:00Z",
  "text": "5,000",
  "before": "The fee is ",
  "after": "3,000 dollars.",
  "where": "body",
  "heading": "Payment"
}
```

`kind` is `insertion`, `deletion`, `moved-from`, `moved-to` or `comment`. `where`
is `body`, `header`, `footer` or `note` (a footnote or endnote). A comment has the
text it is attached to in `on`, the number of the comment it answers in `reply_to`,
and `resolved`.

To see only one kind, add `--show changes` or `--show comments`.

## Good to know

- **Other tools show the final text.** Converting a Word file to Markdown, HTML or
  plain text accepts every change and leaves out the comments. Check here first if
  the edits matter.
- **Only tracked edits can be found.** If someone switched off Track Changes in Word,
  their edits are not marked. To compare two versions, save both as PDF and use
  `document.compare.text`.
- **Changes without text are only counted.** These are changes to the look, such as bold
  text or spacing, paragraphs that were only split, joined or left empty, table rows and
  cells that were added or removed, and objects, drawings and fields. A warning tells
  you when there are any, so you know to look in Word. In the JSON, `paragraph_breaks`
  leaves out a paragraph that also has changed text, because that text is a change of
  its own.
- **Nothing is left out in silence.** If some changed text cannot be read, a warning
  says how much, so you know to check the document in Word.
- Word saves the time of an edit without a time zone, even though it ends in `Z`.
- The Word file itself is not changed. Files in the old `.doc` format, or with a
  password, have to be saved as `.docx` without a password first.
