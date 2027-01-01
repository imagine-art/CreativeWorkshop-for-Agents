# Match the page box in a PDF reader to the printed page numbers

Suppose a report has two introductory pages, two pages of main text and a two-page
appendix. The printed page called **1** is the third page in the file. Set the
navigation labels so readers that support them can jump straight to **1** or **A-2**.

```sh
bin/cw run document.pdf.page-labels report.pdf --sections '[{page: 1, style: roman}, {page: 3}, {page: 5, prefix: A-}]' -o labeled.pdf
```

In Windows PowerShell, use `.\bin\cw.cmd` in place of `bin/cw`. Keep the single
quotes around the list and the spaces after each colon.

| Physical page | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Reader label | i | ii | 1 | 2 | A-1 | A-2 |

Each section runs up to the next section or the end of the file.

| Field | How to use it |
| --- | --- |
| `page` | Count from the first sheet, including covers. Start the list at page 1 and use increasing page numbers within the file. |
| `style` | Choose `decimal` (default), `roman`, `upper-roman`, `letters` or `upper-letters`. Roman numerals must stay within 1 to 5000 throughout the section. |
| `start` | First number in the section, from 1 to 9999. Each section restarts at 1 by default. |
| `prefix` | Optional text before each number. For example, `{page: 1, prefix: A-, start: 7}` begins at A-7. |

The output replaces all previous label rules. Omit `--sections` to reset navigation
to 1, 2, 3 and so on. Use an unsigned, unencrypted PDF. Some viewers always show
physical page numbers. To add visible numbers to the printed pages, use
`document.pdf.page-numbers` instead.
