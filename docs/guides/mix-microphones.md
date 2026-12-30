# Mix the microphones of a conversation

`audio.mix.microphones` turns the separate recordings of a podcast, interview or meeting into one clean conversation.
It opens the microphone of whoever speaks and turns the others down. Voices then arrive once instead of once per
microphone, and the noise of all the microphones does not add up.

Put one sound file per microphone in a ZIP file:

```bash
bin/cw run audio.mix.microphones episode.zip -o episode/
bin/cw run audio.mix.microphones episode.zip --spread 0.4 -o stereo/
bin/cw run audio.mix.microphones episode.zip --turn-down 10 --even false -o gentle/
```

The folder holds the conversation as a WAV file, and a report with how long and how loud each person speaks.

- Every speaker is made equally loud, by at most 20 dB. `--even false` keeps the levels as they were recorded.
- `--turn-down` is how much quieter a microphone gets while its own speaker is silent. Use less when it should sound like
  one room, and more when the microphones stood close together.
- `--spread` places the speakers from left to right, in the order of the file names.
- When several people talk at once, all of their microphones are open. A short "yes" is kept too.
- A microphone that nobody speaks into is left out. The report shows it with `"speaker": false`.

## What it needs

The files have to start at the same moment, as they do on a recorder with several inputs. Files that were started one
by one have to be cut to the same beginning first, for example with `audio.edit.trim`. Each speaker needs a microphone
that hears them more clearly than the others do.

`others_db` in the report says how loud the loudest other speaker is in a microphone, compared with its own speaker.
Around -10 dB and above, the microphones stood close together, and the voices are harder to separate.

For the last step, use `audio.master.normalize` to reach the loudness that podcast apps expect.
