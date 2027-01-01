# Compose a model-specific AI image or video prompt

Different AI image and video models follow different prompt structures, parameter types, and
negative-prompt rules. Writing one prompt and pasting it everywhere often triggers silent bugs
(such as passing a string where an integer duration is expected, writing `no text` into FLUX where
negation backfires, or exceeding a 2,000-character API cap).

`design.prompt.compose` turns a plain creative idea into a deterministic, model-specific prompt
package offline, citing the official documentation for every rule it applies.

```sh
bin/cw run design.prompt.compose idea.txt --model kling-4.0 \
  --action "pours hot tea slowly as steam rises" \
  --camera "locked-off camera" \
  --audio "kettle pour, cup clink, birds outside" \
  --duration 5 -o out/
```

On Windows use `bin\cw.cmd`. The run writes two files:

- `prompt.json` (`result`): structured JSON with `prompt`, `negative_prompt`, `recommended_params`,
  `char_count`, `word_count`, `warnings`, `rules_applied`, `formula`, and `sources`.
- `prompt.txt` (`prompt`): the ready-to-paste prompt text.

## Supported models and sources

| `--model` | Kind | Key documented rules | Official source |
|---|---|---|---|
| `kling-4.0` | Video (I2V) | Action + physics, one camera move per clip, `Sound:`, 1-2,000 chars, string `duration` (`"3"`-`"30"`), `720p`/`1080p` | [imagine-art/kling-4-api](https://github.com/imagine-art/kling-4-api) |
| `kling-3.0-pro` | Video (I2V) | Action + physics, up to 6 planned shots, 60 FPS / fixed `1080p`, `Sound:`, string `duration` (`"3"`-`"15"`) | [ImagineArt Video Models](https://docs.imagine.art/ai-models/video-models) |
| `seedance-2.5` | Video (I2V) | Visual rule first, timed shots `Shot 1 (0-3s):`, `Sound:`, 1-2,000 chars, integer `duration` (`4`-`30`), `480P`/`720P`/`1080P` | [imagine-art/seedance-2.5-api](https://github.com/imagine-art/seedance-2.5-api) |
| `minimax-hailuo-h3` | Video (I2V) | Subject + action, static elements (`--keep_still`), stereo `Sound:` (left/right/center), 1-2,000 chars, integer `duration` (`5`-`15`), `480P`/`768P` | [imagine-art/minimax-h3-api](https://github.com/imagine-art/minimax-h3-api) |
| `magi-2` | Video (I2V) | `One continuous take`, chronological progression, `Sound:`, 1-2,000 chars, string `duration` (`"4"`-`"30"`), fixed `1080p` | [imagine-art/magi-2-api](https://github.com/imagine-art/magi-2-api) |
| `google-veo-3.1` | Video | Subject + action + scene + camera + style/lighting + audio; noun-only `negative_prompt` (strips `no`/`don't`); 4-8s, `720p`-`4K` | [Google Cloud Veo prompt guide](https://cloud.google.com/vertex-ai/generative-ai/docs/video/video-gen-prompt-guide) |
| `flux-3` | Image | Front-loaded order (subject -> action -> style -> context); no negative prompts (reframes common negatives positively); 30-80 word sweet spot; `1K`/`2K`/`4K` | [Black Forest Labs FLUX guide](https://docs.bfl.ai/guides/prompting_summary) |
| `imagineart-2.0` | Image | Natural-language scene; `@Image1` reference tags via `--reference_count`; `1K`/`2K`/`4K` | [ImagineArt Help Center](https://docs.imagine.art/image-tools/image-prompt) & [imagine-js](https://github.com/imagine-art/imagine-js) |
| `seedream-5.5` | Image | Medium/lens framing + subject + setting + lighting; `1K`/`2K`, 7 aspect ratios | [ImagineArt Image Models](https://docs.imagine.art/ai-models/image-models) |
| `generic` | Fallback | Model-agnostic structure with optional `negative_prompt` and no invented model limits | (fallback) |

Common aliases (such as `kling`, `kling-4`, `hailuo-h3`, `minimax-h3`, `flux`, `flux-2`, `veo`,
`seedream-v5.5`) resolve to their canonical preset. Unknown model names return an error listing every
supported model ID.

Other ImagineArt app models without published per-model prompt syntax guides (such as Nano Banana 3/2.1,
GPT Image 2.6 Flare/Sunburst, Ideogram v4.6, Midjourney V7, Recraft v4, Grok Image 2, Qwen Image 3,
Muse Image 2, Krea 3, Dreamina 3.1, Z Image Turbo, PixVerse v6, Wan 3, HappyWan, Runway 4.5, LTX 2.3,
and Google Omni Flash) should use `--model generic` so no unverified rules are invented.

## Structured input files

`idea.txt` can be plain prose or optional `Key: value` lines (`Subject:`, `Action:`, `Setting:`,
`Camera:`, `Style:`, `Lighting:`, `Audio:`, `Negative:`, `Keep_still:`). Command-line settings
override fields from the file.

## Limits

- This utility runs completely offline and deterministically without calling an LLM, so it formats
  and validates the details you supply rather than inventing new creative content.
- Where a provider does not publish a hard character limit (for example `imagineart-2.0`, `flux-3`,
  `seedream-5.5`, `google-veo-3.1`, `kling-3.0-pro`), `max_chars_documented` is `false` in
  `prompt.json` and a conservative 2,000-character cap is used.
- For `flux-3`, common negative phrases (`no text`, `no crowds`, `no people`, `not dark`, etc.) are
  automatically converted to positive visual framing; unmapped negative terms are omitted with a
  warning so you can rewrite them positively.
