# Make a picture from a description

Write what the picture shows into a text file, `description.txt`:

```
A red bicycle leaning against a white wall with a blue door, morning sunlight
```

```sh
bin/cw run image.generate.from-text description.txt -o picture.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The first run downloads about 5.2 GB. After that everything stays on your computer.

| Setting | Default | What it changes |
| --- | --- | --- |
| `width`, `height` | 512 | The size in pixels, from 256 to 1536. |
| `quality` | `quick` | `fine` takes about twice as long and gets more details right. |
| `seed` | 0 | Another number gives another picture of the same description. |

How long a picture took on a laptop from 2022, in `quick`:

| | 256 × 256 | 512 × 512 | 1024 × 1024 |
| --- | --- | --- | --- |
| NVIDIA RTX 3050 with 4 GB | | | 19 s |
| Intel graphics in the processor | 38 s | | |
| only the processor, an Intel i5-12450H | about 100 s | 3 to 4 minutes | |

The first picture after starting the computer can take a minute longer, because 5 GB have to be read.

## Get a good picture

- Write full sentences rather than keywords: what is there, where, in what light, and as a photo, a drawing or a painting.
- Try a few seeds in a small size first, then make the best one in `fine`. Another size or quality changes the picture too.
- Put words that should appear in the picture in quotation marks, and keep them short.

## Good to know

- Look at the picture before you use it. Numbers of things, hands, longer lettering and small details can be wrong.
- The picture is marked as made by AI in its file, in the form that picture programs and websites read. The description is
  not stored in it.
- The same description, settings and seed give the same picture again on the same computer. Another computer can give a
  slightly different one, and so can the processor when the graphics chip has no room.

## What it needs

- About 4 GB of free memory. A graphics chip that shares the computer's memory needs more.
- Windows with the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), which most computers
  have. It uses the graphics chip if its driver is installed.
- Or macOS 26 or later.
- Or Linux from about the age of Ubuntu 24.04 on an Intel or AMD processor. There it uses only the processor.
