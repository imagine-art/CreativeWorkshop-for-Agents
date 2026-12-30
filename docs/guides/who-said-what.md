# Find out who said what

`audio.transcribe.diarize` tells the voices in an interview, podcast or meeting apart.

```bash
bin/cw run audio.transcribe.speech interview.mp3 -o words.json
bin/cw run audio.transcribe.diarize interview.mp3 --transcript words.json --speakers 2 --names "Ana, Ben" -o interview.json
```

The result holds:

- `speakers`: every person, with their seconds, share of the talking and number of turns
- `turns`: who speaks from when to when; turns overlap where people talk at the same time
- `segments`: every sentence and word with its speaker, in the shape of the transcript
- `text`: the conversation to read

```
Ana: Welcome back. How was the trip?

Ben: Long, but worth it.
```

Without a transcript you get `speakers` and `turns` only, which is enough to cut a recording by person.

## Good to know

- Give `--speakers` when you know the number of people. Finding it out works well for a few clear voices, and gets less
  sure with similar voices, noise and people who say only a word or two.
- Read the text once before you publish it. Where people talk over each other, a sentence can land with the wrong person.
- `--names` follows the order in which people first speak. Run it once without names to see who comes first.
- It tells voices apart, it does not recognise people. The same person can be `Speaker 1` in one file and `Speaker 2`
  in the next.
- Everything runs on your computer, and needs no account.
