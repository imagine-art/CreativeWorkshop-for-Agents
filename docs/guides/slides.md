# Make slides from Markdown

`document.generate.slides` writes a PowerPoint file. Points, tables and charts stay editable.

```bash
bin/cw run document.generate.slides talk.md -o talk.pptx
bin/cw run document.generate.slides talk.md --pictures pictures.zip --theme dark --accent "#e11d48" -o talk.pptx
bin/cw run document.generate.slides talk.md --template company.pptx -o talk.pptx
```

````markdown
---
title: Bread for the city
subtitle: Plan for 2027
author: The Midnight Oven
---

## Sales keep growing

- Best year so far
- The **new shop** pays for itself

```chart column Sales in thousand
Year,Bread,Cakes
2025,150,55
2026,190,72
```

Note: Thank the night team here.

# What comes next

## Two ways to go

### Rent

- Low cost now

|||

### Buy

- Cheaper after four years

## The new shop

![The front of the shop](shop.jpg)
````

- **Slides:** `#`, `##` or a line with `---` starts one. A `#` with at most a line of text is a title or section slide. `###` is a small heading.
- **Charts:** `bar`, `column`, `line`, `area`, `pie` or `donut`, then a title, then CSV with up to six columns of numbers. Put `"1,200"` into quotes.
- **Columns:** a line with `|||` starts the next one. Text and one picture or chart stand next to each other without it.
- **Speaker notes:** everything on a slide after a line that starts with `Note:`, or a comment such as `<!-- say hello -->`.
- **Pictures:** put them into a ZIP and write their file names. The words in `[ ]` describe the picture for people who cannot see it.
- **Too much text:** letters get smaller, down to 18 points. Then the slide is divided, and the result lists its number in `divided`.
- **Template:** a PPTX gives its colours, fonts, logo and layouts. Its own slides are left out.
- **Urdu and Arabic:** paragraphs, columns and tables run from right to left by themselves.

Room is planned with the widths of Arial. A much wider font can need more, so look through the slides before you show them.
