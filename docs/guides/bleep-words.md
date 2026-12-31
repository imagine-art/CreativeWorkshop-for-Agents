# Bleep words out of a recording

`audio.edit.bleep` covers chosen words with a beep, or mutes them: swear words in a podcast, a customer's name in a
call, a phone number that somebody read out. The recording keeps its length, and every sample outside the hidden
moments stays exactly as it was.

First write down what is said and when. Then name the words.

```bash
bin/cw run audio.transcribe.speech episode.mp3 -o transcript.json
bin/cw run audio.edit.bleep episode.mp3 --transcript transcript.json --words "damn*, bloody hell, Sarah" -o clean/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds the recording as a WAV file and a report of every hidden moment. Names in `not_found` were never
heard: look up in the transcript how they are spelled there.

## Which words

- Capitals and punctuation do not matter. `country` also hides "country's", but not "countryside".
- A star stands for any letters: `damn*` hides "damn", "damned" and "damnit".
- Several words make a phrase, such as `bloody hell`. The words are then hidden only where they follow each other.
- To hide a single place and not every place, open the transcript and put stars in that word, such as `S***h`. Words
  with stars are always hidden, also without `--words`. Some transcripts already write swear words like this.
- To hide something that is not a word, give the times: `--times "12.5-13.2, 1:04-1:05.5"`. They are hidden exactly
  as given and need no transcript.

## How it sounds

- `--sound silence` mutes the words instead.
- `--volume` sets how loud the beep is next to the words it hides, and `--pitch` how high it is. The beep comes from
  the same side as the voice, so in a stereo interview it stays with the person who spoke.
- `--margin` hides a little more before and after each word, 0.05 seconds unless you change it. Raise it if you can
  still hear how a word starts or ends.

## In a video

Save this as `bleep-video.yaml`, with your own words, and run `bin/cw run bleep-video.yaml clip.mp4 -o clean/`.

```yaml
recipe: my.bleep-video
inputs:  { clip: Video }
outputs:
  video:  { type: Video, from: $video }
  report: { type: Data, from: $clean.report }
steps:
  sound: { use: video.audio.extract,     in: $inputs.clip }
  words: { use: audio.transcribe.speech, in: $sound }
  clean: { use: audio.edit.bleep,        in: { audio: $sound, transcript: $words }, with: { words: "damn*, Sarah" } }
  video: { use: video.audio.replace,     in: { video: $inputs.clip, audio: $clean.audio } }
```

## Check the result

Listen to the result before you publish it. A transcript can miss a word or write it differently, and what it did not
write down cannot be found. Captions still show the words, so make them again from the clean recording.
