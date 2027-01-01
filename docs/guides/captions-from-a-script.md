# Make captions from a script or lyrics

When you already have the words, there is no need to correct a transcript. Give the
recording and the text, and get captions with your exact words, names and spelling,
each at the moment it is said. Run

```sh
bin/cw run audio.transcribe.from-script voice.mp3 --script script.txt -o captions.vtt
```

For a song, keep every line of the lyrics as one caption

```sh
bin/cw run audio.transcribe.from-script song.mp3 --script lyrics.txt --breaks lines -o lyrics.vtt
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

The script is a plain text file. Notes in square brackets, such as `[Chorus]` or
`[music]`, are left out. Write a chorus out each time it is sung.

| Setting | Default | What it changes |
| --- | --- | --- |
| `language` | `auto` | The spoken language as a code such as `en`, `ur` or `es`. |
| `breaks` | `auto` | `auto` makes captions of an even, readable length. `lines` keeps each line of the script as one caption. |
| `max_chars` | `42` | The longest caption line when `breaks` is `auto`. |
| `words` | `true` | Keep the time of every word, so words can light up as they are said. |

Then burn the captions into a video with `video.subtitle.burn-in`, add them as a track
with `video.subtitle.add-track`, or turn them into SRT with `video.subtitle.convert`.

**Where a sentence ends.** At a full stop, question mark or exclamation mark, and at every
line break. Chinese and Japanese need no space after the stop. In a script without such
marks, such as lyrics or Thai, put each sentence on a line of its own, so that one that was
not said can be left out without its neighbours.

**When the recording and the script differ.** Numbers and names may be heard in another
spelling; the script wins. A sentence that was not heard is left out and named in a
warning. A short line that sounds different, such as "1961", needs well-heard lines around
it to be kept. Words said without being in the script get no caption. If less than a fifth of
the script is heard, the run stops and says so.

**What to expect.** The words are found by listening, so times are as good as the speech
is clear. If singing is hard to hear behind the music, take the voice out first with
`audio.separate.vocals`. The script must be in the language that is spoken; this does
not translate.
