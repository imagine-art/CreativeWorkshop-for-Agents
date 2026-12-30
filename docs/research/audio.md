# Audio: utility map

FFmpeg is the anchor: it covers format, editing, mixing, mastering, classic restoration, effects, test-tone synthesis and loudness/waveform/spectrogram analysis (29 of 48 utilities). Specialist projects fill the rest: python-audio-separator (stems), DeepFilterNet (speech enhancement), WhisperX (transcription), Chatterbox, ACE-Step 1.5 and Stable Audio 3 (generation), librosa, Essentia, Basic Pitch and Chromaprint (analysis), and FluidSynth (MIDI rendering). Facts verified on 2026-12-18 from the GitHub API, PyPI and Hugging Face.

## Utilities

### format

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.format.convert` | P0 | FFmpeg | ffmpeg -i in -c:a <codec> -b:a <rate> [-sample_fmt s16\|s32\|flt] out |
| `audio.format.resample` | P1 | FFmpeg | ffmpeg -af aresample=<rate>:resampler=soxr (or swr) |
| `audio.format.channels` | P1 | FFmpeg | ffmpeg -ac 1\|2, or -af pan=... / channelsplit / channelmap |

### edit

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.edit.trim` | P0 | FFmpeg | ffmpeg -ss <start> -to <end> (sample-accurate with -af atrim) |
| `audio.edit.fade` | P0 | FFmpeg | ffmpeg -af afade=t=in:d=<s>,afade=t=out:st=<t>:d=<s> |
| `audio.edit.concat` | P0 | FFmpeg | ffmpeg -f concat demuxer, or filter concat / acrossfade |
| `audio.edit.split` | P1 | FFmpeg | ffmpeg -f segment -segment_time / -segment_times; silence split = silencedetect pass then segment at detected points |
| `audio.edit.remove-silence` | P1 | FFmpeg | ffmpeg -af silenceremove=start_periods=1:stop_periods=-1:stop_threshold=-50dB |
| `audio.edit.tempo` | P1 | FFmpeg | ffmpeg -af atempo=<0.5..100> (chain for <0.5); WSOLA quality |
| `audio.edit.pitch-shift` | P1 | FFmpeg | ffmpeg -af asetrate=sr*2^(n/12),aresample=sr,atempo=1/2^(n/12) (rubberband filter needs a GPL build) |

### mix

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.mix.tracks` | P0 | FFmpeg | ffmpeg -filter_complex adelay per input + amix=inputs=N:normalize=0 (or amerge) |
| `audio.mix.duck` | P1 | FFmpeg | ffmpeg -filter_complex [music][voice]sidechaincompress=threshold=..:ratio=..[ducked]; amix |
| `audio.mix.volume` | P0 | FFmpeg | ffmpeg -af volume=<dB>dB, stereotools=balance_out=<x> or pan |

### master

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.master.normalize` | P0 | FFmpeg | ffmpeg two-pass loudnorm=I=-16:TP=-1.5:LRA=11 (measure with print_format=json, then linear=true) |
| `audio.master.eq` | P1 | FFmpeg | ffmpeg -af highpass/lowpass/bass/treble/equalizer=f=..:t=q:w=..:g=.. (or anequalizer) |
| `audio.master.compress` | P1 | FFmpeg | ffmpeg -af acompressor=threshold=..:ratio=..:attack=..:release=..:makeup=.. |
| `audio.master.limit` | P1 | FFmpeg | ffmpeg -af alimiter=limit=<lin>:level=disabled |

### restore

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.restore.enhance-speech` | P0 | DeepFilterNet | deepFilter in.wav -o outdir (DeepFilterNet3 model; Rust/ONNX real-time on CPU) |
| `audio.restore.denoise` | P1 | FFmpeg | ffmpeg -af afftdn=nr=<dB>:nf=<dB> (or anlmdn) |
| `audio.restore.declick` | P2 | FFmpeg | ffmpeg -af adeclick (and adeclip for clipped peaks) |
| `audio.restore.dehum` | P2 | FFmpeg | ffmpeg -af chain of bandreject=f=50\|60*k:width_type=q:w=30 notches (k=1..n) |
| `audio.restore.dereverb` | P2 | **gap** | gap: audio-separator can run UVR-DeEcho-DeReverb / de-reverb Roformer checkpoints, but none has a stated weights licence |

### separate

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.separate.vocals` | P0 | python-audio-separator | audio-separator in.wav -m htdemucs_ft.yaml --two_stems Vocals (Demucs v4 weights, MIT) |
| `audio.separate.stems` | P0 | python-audio-separator | audio-separator in.wav -m htdemucs_ft.yaml (4 stems) or htdemucs_6s.yaml (6 stems) |

### effects

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.effects.reverb` | P1 | FFmpeg | ffmpeg -filter_complex [dry][ir]afir with a bundled CC0 impulse response (aecho for a cheap approximation) |
| `audio.effects.echo` | P2 | FFmpeg | ffmpeg -af aecho=in_gain:out_gain:delays:decays |
| `audio.effects.modulate` | P2 | FFmpeg | ffmpeg -af chorus / flanger / aphaser / tremolo / vibrato |
| `audio.effects.distort` | P2 | FFmpeg | ffmpeg -af asoftclip=type=tanh\|atan\|..., acrusher, aexciter |

### synthesize

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.synthesize.tone` | P2 | FFmpeg | ffmpeg -f lavfi sine= / aevalsrc= / anoisesrc=color=pink / anullsrc |
| `audio.synthesize.midi` | P1 | FluidSynth | fluidsynth -ni -F out.wav -r 48000 <soundfont.sf2> in.mid |

### generate

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.generate.speech` | P0 | Chatterbox | ChatterboxTurboTTS / ChatterboxMultilingualTTS .generate(text) (ResembleAI/chatterbox-turbo, chatterbox multilingual; MIT weights) |
| `audio.generate.speech-clone` | P1 | Chatterbox | ChatterboxTTS.generate(text, audio_prompt_path=ref.wav) (ResembleAI/chatterbox, MIT weights; output is watermarked with PerTh) |
| `audio.generate.music` | P1 | ACE-Step 1.5 | ACE-Step 1.5 inference (ACE-Music/Ace-Step1.5 checkpoint, MIT weights) |
| `audio.generate.sound-effect` | P1 | Stable Audio 3 | Stable Audio 3 small-sfx (stabilityai/stable-audio-3-small-sfx, CPU-capable); weights under Stability Community License |

### transcribe

*Built 2026-12-22 with faster-whisper, the engine inside WhisperX, to avoid PyTorch. See [ADR 0002](../adr/0002-one-file-in-several-out.md). Diarization was built 2026-12-30 with sherpa-onnx, whose models need no account and no PyTorch.*

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.transcribe.speech` | P0 | WhisperX | whisperx in.wav --model large-v3-turbo --output_format json (faster-whisper backend + wav2vec2 alignment; Whisper weights MIT) |
| `audio.transcribe.subtitles` | P0 | WhisperX | whisperx in.wav --model large-v3-turbo --output_format srt\|vtt --max_line_width .. |
| `audio.transcribe.diarize` | P1 | WhisperX | whisperx in.wav --diarize --hf_token .. (pyannote speaker-diarization-community-1, CC-BY-4.0, gated) |
| `audio.transcribe.detect-language` | P1 | WhisperX | whisperx / faster-whisper language detection on the first 30 s (WhisperModel.detect_language) |
| `audio.transcribe.notes` | P2 | Basic Pitch | basic-pitch outdir in.wav (bundled ICASSP-2022 model, Apache-2.0) |

### analyze

| Utility | Priority | Covered by | How |
|---|---|---|---|
| `audio.analyze.loudness` | P0 | FFmpeg | ffmpeg -af ebur128=peak=true -f null - (or loudnorm print_format=json) |
| `audio.analyze.waveform` | P0 | FFmpeg | ffmpeg -filter_complex showwavespic=s=WxH:split_channels=1 -frames:v 1 out.png |
| `audio.analyze.spectrogram` | P1 | FFmpeg | ffmpeg -lavfi showspectrumpic=s=WxH:legend=1 out.png |
| `audio.analyze.silence` | P1 | FFmpeg | ffmpeg -af silencedetect=noise=-50dB:d=0.5 -f null - (parse log) |
| `audio.analyze.tempo` | P1 | librosa | librosa.feature.tempo / librosa.beat.beat_track |
| `audio.analyze.beats` | P1 | librosa | librosa.beat.beat_track(units='time'), librosa.onset.onset_detect(units='time') |
| `audio.analyze.key` | P1 | Essentia | essentia KeyExtractor (profile 'edma' or 'bgate') via a separate process (AGPL) |
| `audio.analyze.pitch` | P2 | librosa | librosa.pyin(y, fmin, fmax) -> f0 per frame + voicing |
| `audio.analyze.fingerprint` | P2 | Chromaprint | fpcalc -json in.wav (Chromaprint); compare raw fingerprints for similarity or look up via AcoustID |

## Projects

| Project | Code license | Weights license | Activity | Role | Reason |
|---|---|---|---|---|---|
| [FFmpeg](https://github.com/FFmpeg/FFmpeg) | LGPL-2.1-or-later | none | 69,799 stars, pushed 2026-12-18, release n9.1 (tag) | chosen (29) | Cross-domain anchor; one binary covers format, edit, mix, master, classic restore, effects, tone synthesis and loudness/waveform/spectrogram analysis. |
| [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | MIT | Per model: Demucs v4 htdemucs* MIT; UVR/Roformer community checkpoints mostly unlicensed | 1,571 stars, pushed 2026-12-14, release v0.49.1 | chosen (2) | One CLI runs Demucs v4, MDX-Net and Roformer models, so it covers stems and vocals (and could run de-reverb models); actively maintained while upstream Demucs is archived. |
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | MIT OR Apache-2.0 | DeepFilterNet3 model files ship in the repo under the repo licence (no separate model licence) | 5,243 stars, pushed 2026-11-06, release v0.5.6 (2023-08-31) | chosen (1) | Reference open speech-enhancement model; real-time on CPU, simple CLI, permissive. |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | MIT | MIT (ResembleAI/chatterbox, chatterbox-turbo, multilingual) | 28,921 stars, pushed 2026-11-04, release v0.1.2 (GitHub); chatterbox-tts 0.1.7 on PyPI (2026-03-26) | chosen (2) | One permissive model family covers both plain TTS and zero-shot voice cloning, 20+ languages, runs on CPU/MPS. |
| [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) | MIT | MIT (ACE-Music/Ace-Step1.5) | 16,209 stars, pushed 2026-12-14, release v0.1.8 | chosen (1) | Best open music model with commercially usable weights (text + lyrics to song); MusicGen weights are non-commercial. |
| [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3) | MIT | Stability AI Community License (stable-audio-community; gated) | 947 stars, pushed 2026-11-25, release none (no releases/tags) | chosen (1) | Only reasonable-quality SFX model whose weights allow any commercial use; small-sfx runs on CPU/Apple Silicon. |
| [WhisperX](https://github.com/m-bain/whisperX) | BSD-2-Clause | Whisper large-v3-turbo MIT; pyannote speaker-diarization-community-1 CC-BY-4.0 (gated) | 26,919 stars, pushed 2026-11-21, release v3.8.6 | chosen (4) | One CLI gives transcript with word timestamps, SRT/VTT, diarization and language detection on faster-whisper (CPU-capable). |
| [librosa](https://github.com/librosa/librosa) | ISC | none | 10,213 stars, pushed 2026-12-17, release 1.1.0 | chosen (3) | Standard permissive music-analysis library for tempo, beats, onsets and pitch tracking. |
| [Essentia](https://github.com/MTG/essentia) | AGPL-3.0 | none | 3,854 stars, pushed 2026-11-18, release 2.1b6.dev1438 (PyPI, 2026-05-19) | chosen (1) | Reference key/scale estimator; no permissive library offers comparable key detection. |
| [Basic Pitch](https://github.com/spotify/basic-pitch) | Apache-2.0 | Apache-2.0 (model bundled in package) | 6,251 stars, pushed 2025-11-13, release v0.4.0 (2024-08-16) | chosen (1) | Lightweight, instrument-agnostic audio-to-MIDI with permissive bundled model; runs on CPU. |
| [Chromaprint](https://github.com/acoustid/chromaprint) | LGPL-2.1 | none | 1,456 stars, pushed 2026-12-16, release v1.6.2 | chosen (1) | De-facto acoustic fingerprint (AcoustID/MusicBrainz); fpcalc CLI. |
| [FluidSynth](https://github.com/FluidSynth/fluidsynth) | LGPL-2.1 | none | 2,591 stars, pushed 2026-12-15, release v2.6.4 | chosen (1) | Reference SoundFont synthesizer; renders MIDI to WAV headless. |

## License and risk notes

- **FFmpeg**: LGPL unless built with --enable-gpl (needed for the rubberband filter); use an LGPL build. No algorithmic reverb (convolution via afir needs an IR file).
- **python-audio-separator**: Pin Demucs (MIT) checkpoints; many UVR/Roformer checkpoints (incl. de-reverb) have no stated licence.
- **DeepFilterNet**: Last release 2023 (commits continue); speech only, not for music.
- **Chatterbox**: Outputs carry an imperceptible PerTh watermark; voice cloning needs a consent policy.
- **ACE-Step 1.5**: Large model; CUDA recommended, MPS/CPU supported (README).
- **Stable Audio 3**: Weights: free commercial use only under Stability's revenue threshold, enterprise licence above it; gated download; repo young.
- **WhisperX**: Diarization model is gated (HF token, attribution); no Metal acceleration on Mac (CPU int8).
- **Essentia**: AGPL-3.0: run only as a separate process, flagged. Only beta builds on PyPI.
- **Basic Pitch**: Last release 2024; push activity in late 2025 only.
- **Chromaprint**: Own code MIT but bundled FFmpeg parts make the whole LGPL-2.1.
- **FluidSynth**: Needs a General MIDI SoundFont; check that file's licence separately.

## Gaps

- `audio.restore.dereverb`: Reduce room reverb on speech/vocals. Only community checkpoints (run via audio-separator) with no stated weights licence; ClearerVoice-Studio is inactive. No permissive, maintained de-reverb model found.
- `audio.analyze.classify`: Tag what sounds are present (speech, music, dog bark, applause). Not listed as a utility yet; no chosen project. CLAP/PANNs-style models are candidates but need a licence check per checkpoint.

## Considered, not chosen

- [Demucs (maintained fork)](https://github.com/adefossez/demucs) (MIT, weights MIT (htdemucs*); pushed 2026-10-26): Same models are reached through audio-separator, which also runs Roformer and de-reverb models.
- [Demucs (original)](https://github.com/facebookresearch/demucs) (MIT, weights MIT; pushed 2024-04-24, archived): Archived; superseded by adefossez/demucs.
- [Rubber Band](https://github.com/breakfastquay/rubberband) (GPL-2.0; pushed 2026-12-09): Higher-quality time-stretch/pitch-shift (formant preserving); could replace FFmpeg asetrate trick behind a process boundary.
- [Pedalboard](https://github.com/spotify/pedalboard) (GPL-3.0; pushed 2026-11-09): Studio-quality effects and VST3/AU hosting; algorithmic reverb FFmpeg lacks. Process boundary only.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT, weights MIT (Whisper); pushed 2026-12-11): Fastest on Apple Silicon (Metal) with SRT/VTT output; no real diarization, so WhisperX covers more.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT, weights MIT (Whisper); pushed 2026-12-17): Already used inside WhisperX as the backend.
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) (MIT, weights CC-BY-4.0 community-1 / MIT 3.1 (gated); pushed 2026-12-03): Standalone diarization without transcription; already used by WhisperX.
- [Kokoro](https://github.com/hexgrad/kokoro) (Apache-2.0, weights Apache-2.0 (hexgrad/Kokoro-82M); pushed 2025-08-06): Much lighter/faster CPU TTS; no cloning and repo inactive for 16 months.
- [Piper](https://github.com/OHF-Voice/piper1-gpl) (GPL-3.0, weights per voice (mostly MIT/CC); pushed 2026-12-17): Very fast offline TTS with many voices; GPL and lower naturalness.
- [F5-TTS](https://github.com/SWivid/F5-TTS) (MIT, weights CC-BY-NC-4.0; pushed 2026-12-18): Strong voice cloning but non-commercial weights.
- [Coqui TTS (Idiap fork)](https://github.com/idiap/coqui-ai-TTS) (MPL-2.0, weights per model (XTTS-v2 under Coqui Public Model License, non-commercial); pushed 2026-12-17): Broad model zoo; best models carry non-commercial weights.
- [AudioCraft (MusicGen/AudioGen)](https://github.com/facebookresearch/audiocraft) (MIT, weights CC-BY-NC-4.0; pushed 2026-03-03): Well-known but weights are non-commercial.
- [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) (MIT, weights Stability Community License (Stable Audio Open); pushed 2026-11-01): Older Stable Audio Open stack; Stable Audio 3 repo supersedes it for inference.
- [MMAudio](https://github.com/hkchengrex/MMAudio) (MIT, weights CC-BY-NC-4.0; pushed 2026-02-23): Video-to-audio foley (belongs to video domain); non-commercial weights.
- [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) (Apache-2.0, weights not checked; pushed 2025-08-14): Speech enhancement, speaker separation and super-resolution; inactive since 2025-08, GPU-oriented.
- [Resemble Enhance](https://github.com/resemble-ai/resemble-enhance) (MIT, weights MIT; pushed 2024-12-03): Denoise + bandwidth extension; inactive since 2024-12.
- [RNNoise](https://github.com/xiph/rnnoise) (BSD-3-Clause, weights BSD-3-Clause; pushed 2025-02-22): Tiny real-time denoiser; lower quality than DeepFilterNet, usable through FFmpeg arnndn.
- [SoX (mirror)](https://github.com/chirlu/sox) (GPL-2.0 / LGPL-2.1; pushed 2023-11-24): Classic CLI with freeverb reverb and pitch; unmaintained since 2015 upstream.
- [madmom](https://github.com/CPJKU/madmom) (BSD-2-Clause (code), weights CC-BY-NC-SA-4.0 (models); pushed 2026-03-20): Strong beat/downbeat/key models but non-commercial weights and no release since 2018.
- [audiowaveform](https://github.com/bbc/audiowaveform) (GPL-3.0; pushed 2025-08-24): Waveform peak data (JSON/.dat) for web players; GPL.
- [ffmpeg-normalize](https://github.com/slhck/ffmpeg-normalize) (MIT; pushed 2026-12-17): Convenience wrapper for two-pass loudnorm; the provider can call FFmpeg directly.
- [CLAP](https://github.com/LAION-AI/CLAP) (CC0-1.0, weights per checkpoint; pushed 2025-05-15): Zero-shot audio tagging/search; candidate for a future audio.analyze.classify.
- [pydub](https://github.com/jiaaro/pydub) (MIT; pushed 2026-12-09): Thin Python layer over FFmpeg; adds nothing FFmpeg lacks.

## Taxonomy notes

No new groups needed. Two notes: (1) MIDI has no media type, so audio.synthesize.midi and audio.transcribe.notes use Data; a `Midi` type (home: audio) would make type-signature search work. (2) audio.restore.enhance-speech vs audio.restore.denoise is deliberate: speech-only AI model vs general DSP denoise. Voice cloning sits in audio.generate as speech-clone (Text + reference Audio → Audio). Suggested recipe groups: audio.podcast (enhance-speech → remove-silence → normalize → duck music) and audio.music (separate → analyze tempo/key).
