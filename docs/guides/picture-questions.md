# Ask about a picture

```sh
bin/cw run image.analyze.ask street.jpg --question "What colour is the car?" -o answer.txt
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The answer is a text file, such as `Red`. Ask about things, colours, places, signs or what
somebody is doing. Without a question you learn what is in the picture.

| Setting | Default | What it changes |
| --- | --- | --- |
| `question` | What is in this picture? | What you want to know. |
| `length` | short | `full` gives a few sentences and takes longer. |
| `detail` | normal | `fine` looks closer, for small print and small things. It takes two to three times as long. |

The first run downloads a model of about 2.2 GB. After that everything stays on your computer.

A short answer takes about 15 to 20 seconds on an ordinary laptop, and needs about 3.5 GB of free
memory. `fine` needs about 6 GB.

## How far to trust it

On 120 questions about everyday photos that were not used to build this, about 82 % of the answers
agreed with what people had answered.

- **Counting is weak.** Of 14 "how many" questions, 7 were right. Use it for a few large things, not for a crowd.
- **It can make things up.** When a photo cannot tell, it mostly says so, but asked for the date of a
  photo it gave a year three times out of four. Do not use it for dates, names, prices or anything that matters
  without checking.
- **Small print can be misread,** even with `fine`. To copy all the text of a page, use `image.analyze.text`.
- **It cannot read QR codes or barcodes.**
- Ask in your own language. Most answers come back in it, some in English.

Of an animated picture, only its first frame is used. A separate poster in an animated PNG is skipped.
