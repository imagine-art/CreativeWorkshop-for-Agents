# Edit a video by editing its text

Write down what is said, delete what you do not want, and get the video without it.
This works for interviews, lessons, podcasts and anything else led by speech.

**1. Get the text**

```sh
bin/cw run video.podcast.transcript talk.mp4 -o talk/
```

The folder then holds the text, `talk.text.txt`, and the words with their times,
`talk.transcript.json`.

**2. Edit the text**

Open `talk.text.txt` in any text editor and delete words, sentences or whole paragraphs.
Leave the JSON file as it is.

**3. Cut the video**

```sh
bin/cw run video.timeline.edit-by-text talk.mp4 --transcript talk/talk.transcript.json --text talk/talk.text.txt -o talk-edited.mp4
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `breath` | `0.15` | The most silence left on each side of a cut, in seconds. Pauses between words you keep stay as they are. |

**What counts as a change.** Only missing words do. Case, punctuation, line breaks and
corrected spelling cut nothing. You can correct a name and delete the word beside it in one
edit. If the new spelling is too different to recognise there, a warning names it. When a sentence was said twice and you leave one, the
video keeps one take whole.

**What it cannot do.** Text can only be taken out. Words you add, or sentences you move,
are named in a warning. Filler sounds such as "um" can only be deleted if they are in the
transcript, and the speech recogniser leaves many of them out.

**How cuts are made.** A cut goes into the pause between two words, or into the quietest
moment where there is no pause. Picture and sound are cut together, on whole pictures. The
picture jumps at a cut inside a shot, so cover it with another picture using
`video.timeline.replace-range` if that disturbs. Watch the result once before you publish it.
