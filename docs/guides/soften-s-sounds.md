# Soften sharp s sounds

Microphones close to the mouth and bright voices make every s hiss. `audio.restore.de-ess` turns those sounds down and
leaves the rest of the recording as it is.

```bash
bin/cw run audio.restore.de-ess voice.wav -o softer.wav
bin/cw run audio.restore.de-ess voice.wav --limit -14 -o much-softer.wav
bin/cw run audio.restore.de-ess singing.wav --from-hz 5500 -o singing-softer.wav
```

- `--limit` is how loud an s may be compared with the voice. Lower values soften more. It is measured in each
  recording, so the same value works for quiet and loud ones.
- `--max-reduction` keeps the voice from lisping. Lower it when an s starts to sound like an f.
- `--from-hz` is where the hiss begins: about 5500 for high voices and 3500 for deep ones.

Only the hiss above `--from-hz` is turned down, and only while an s sounds. The result says how many sounds were softened.
If that is 0, no s was louder than the limit.

It is made for a voice alone. In a finished song it would also turn down cymbals: separate the voice first with
`audio.separate.vocals`. Boosting the highs or compressing makes every s sharper, so use it after those steps.
