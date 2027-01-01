# Changelog

## Unreleased

- Checking Content Credentials says when they are no longer valid, for example because the file was changed after it was signed. Before, such a file got the same status as an untouched one. The report also names the signer.
- The name you give in `claim_by` is now saved in the Content Credentials. It used to be left out.

## 0.3.0 (2027-01-01)

This release adds 79 tools and four workflows. CreativeWorkshop now includes 413 tools and 72 ready-made workflows.

**New tools**

- Make a photo mosaic, stack photographs for deeper focus, stitch a long screenshot or print a jigsaw.
- Create an animatic, draw a travel route on a map or repair damaged video frames.
- Find chords in a recording, soften sharp s sounds and match the sound of a room.
- Add page labels, make an eight-page zine, split spreads and prepare PDFs for print.
- Build charts from tables, compare fonts, prepare web font subsets and convert palettes.
- Edit Lottie animations and hollow, remesh or voxelize a 3D model.

**New workflows**

- Prepare a cleaned lecture recording, transcript and timed subtitles while keeping pauses. `audio.lecture.study-kit`
- Turn a scan into a searchable PDF with a text file and first-page preview. `document.scan.searchable-copy`
- Arrange six 35 × 45 mm photos on a white 10 × 15 cm sheet with cut marks. `image.photo.passport-sheet`
- Prepare one logo for cutting, embroidery and 3D printing. `vector.craft.maker-kit`

**Finding and running tools**

- Use `--help` after a command to see its options and examples.
- To see counts by area alongside the first 50 results, call MCP search without a query, filters or an explicit limit.
- The runner checks that each promised output exists in its working folder. It retries incomplete cache entries.
- Palette files can use the ASE, ACO and CSS extensions.

**Upgrading from the previous release**

- Recheck saved PDF redaction boxes on rotated pages. Measure coordinates in points from the top left of the displayed page. Remove any manual rotation correction before reusing a box.
- For still-image operations, select a single frame or page first. Extract individual frames before zipping an animation for assembly. A small phone preview can stay with its photo.
- For sideways, uncompressed grayscale TIFF scans, run `image.geometry.auto-orient` before making a PDF or a cross-stitch pattern. Those conversions can still miss the rotation.
- Embed pictures in SVG files or keep them beside the drawing with relative links. For 3D models with linked files, use a self-contained GLB.
- Before working offline, prepare the tools you use while connected. To refresh all changed dependencies and assets, run `bin/cw add ffmpeg fonttools opencv pillow resvg typst`.
- Scripts using CLI search should handle exit code 1 for unknown media filters.
- For remote-only Content Credentials, check for `status=remote_manifest` and the returned URL. The tool reports `has_manifest=false` because the file has no embedded manifest. It makes no remote request.

**Fixes**

- Read rotated and CMYK photos in SVG drawings and keep right-to-left text in view when cropping.
- Use a fallback font for accented letters in image captions. Keep numbers together around invisible characters in right-to-left video titles.
- See an estimated contrast ratio for each line recognized by `image.analyze.text`. Check the result visually, especially on textured backgrounds.
- Keep print resolution when enlarging a photo or compressing it with `image.compress.visually-lossless`, including when camera orientation swaps the axes.
- Check contrast against the displayed colours and get clearer advice for font collections.
- Centre meshes after rotation and scaling. An empty recording now reports silence when fitting music to a duration.
- Preserve table cells and metadata during Markdown conversion.
- Optimizing an SVG keeps the shapes of a drawing that is far from zero, such as a map or an icon on a moved Inkscape layer. They were shifted or lost before.
- Joining or mixing a mono clip with a stereo one keeps the mono clip as loud as it was. It became 3 dB quieter before, in recordings and in videos.
- Splitting a recording into MP3 parts gives parts without a gap at the start, and no broken last file. WAV, FLAC and MP3 parts are cut at the exact sample, where they could be up to a tenth of a second off.
- Fading and trimming MP3 and AAC recordings that do not store their length work. Before, a fade-out could silence the last seconds or do nothing, and a trim near the end could be refused.
- OGG conversion and extraction keep sample rates through 50 kHz. Higher rates such as 96 kHz now convert at 48 kHz.
- Moving a mono recording to the left or right keeps it as loud as it was. The whole recording became 3 dB quieter before, even for the smallest move.
- Moving surround sound to the left or right keeps every speaker. It became stereo before, and could get so loud that it was cut off flat.
- `document.convert.html-to-pdf` refuses PDF, Word, RTF and Markdown files and says what to do. It used to print their file code or markup as the text of a new PDF.
- Softening sharp s sounds leaves the peaks of 32-bit float recordings above full scale as they are. They were cut off flat before.
- The scikit-image reader now handles square brackets in its search path. For installation, use a folder without square brackets.
- Sounds shorter than 0.4 seconds, such as a notification, get the loudness that was asked for. They became far too loud before.
- Cropping an SVG to its content no longer counts what a `<switch>` leaves out, such as the placeholder that Illustrator puts in the corner.
- Splitting, reversing and extracting frames work when a folder in the path has a `%` in its name.
- Splitting a recording at its pauses keeps 24-bit, 32-bit and floating-point sound. Every take became 16-bit before.
- Titles behind people keep the exact colours of full-range video. Blues became slightly weaker before.
- Changing the speed or pitch of a short sound keeps all of it, at the right length. The result could be empty, silent or cut short before.
- Adding a title, author, copyright or description to a sound file keeps its other tags. A WAV or AIFF went on showing the old author in many programs, and its album, date and other tags were no longer read. In FLAC, Ogg and Opus files, accented letters from an older program were lost.
- Compressing, converting and trimming video keep the supported audio and subtitle tracks that the output format can carry. For example, MP4 leaves out bitmap subtitles.
- `document.convert.markup` keeps every column of CSV files that use semicolons or tabs, as Excel saves them in many countries. It used to drop part of the table.
- Mixing loud tracks no longer cuts their peaks off flat, which crackles. Mixes that fit are the same as before.
- Setup works from PowerShell 7 on Windows.
- Reverb, echo and chorus no longer cut the peaks of loud music off flat, which crackles.
- Finding faces and converting documents work on Windows when the folder has letters outside English, such as `C:\Users\José`.
- Converting older web pages keeps their text when they name an encoding such as `windows-1251` or `Shift_JIS`. Russian, Japanese, Arabic and other text became unreadable before, without a warning.

## 0.2.0 (2026-12-29)

129 new tools, 25 new ready-made workflows and many fixes. There are now 402 in total: 334 tools and 68 workflows.

**New for video**

- **Edit:** cut several cameras from one take, make smooth slow motion, speed ramps, loops, boomerangs and freeze frames, and turn photos into a slideshow on the beat.
- **Change the picture:** cut people out without a green screen, or replace a green screen. Remove a passer-by, replace a sign or screen, and put a title behind a person.
- **Match a reference:** copy the colour, cut rhythm or sound of a video you like.
- **Hand over:** open a cut list in Resolve or Premiere, or package a video for streaming.

**New for photos and pictures**

- Upscale with AI, bring back blurred photos, merge exposures, join panoramas and develop camera RAW files.
- Brighten dark photos or only the faces in them, level a crooked photo, and add a miniature (tilt-shift) blur.
- Put a design on a product photo, give a set of photos one look, and find duplicates.
- Make things to print: paint-by-numbers, cross-stitch patterns, screen printing films, passport photo sheets and photo calendars.

**New for sound**

- Split a song into vocals, drums, bass and the rest, or keep only the voice.
- Read a script aloud in a natural voice, and write a transcript in 100 languages.
- Remove background noise with AI, reduce room echo, and fit a song to an exact length.

**New for documents, design and 3D**

- **PDF:** fill in forms, one copy per row of a list if you like. Compare two versions, check a file before printing, and make booklets, posters and bookmarks.
- **Design:** build a brand kit from a logo, turn your handwriting into a font, and export artwork for embroidery, laser cutting and icon fonts.
- **3D:** render a model, join or cut solid shapes, unfold a model to paint on it or to build it from paper, and make smaller files for the web.

**Fixed**

- Urdu, Arabic and Hebrew read in the right order in documents and video titles.
- Photos from phones that store a second picture are accepted.
- Colours stay right in print (CMYK) pictures, optimised SVGs, 16-bit images and TIFFs.
- Cropping a PDF page that is stored turned cuts the edges you see.
- Trimming a `.ts` recording no longer freezes, and keeps its last picture.
- Tools stop when the app that started them is closed by force.

**Update:** in Claude Desktop, download `creative-workshop.mcpb` below and open it. If you set it up from GitHub, run `bin/cw-sync update`. If you added the skill with `npx`, run `npx skills update` once. From then on the skill keeps the tools up to date by itself.

**Good to know**

- **macOS is not fully tested yet.** All tests pass on Linux and Windows. On a Mac with Apple silicon, 54 of 57 tool test suites passed. When you remove a passer-by who crosses another moving person, check the result: the other person can vanish for a moment. Comparing the quality of very small videos can fail.
- Setup and the first use of each tool need the internet. After that, tools run offline.
- Some tools download a model or program the first time: 814 MB for speech to text, about 400 MB for 3D rendering, and about 300 MB each for AI upscaling, splitting songs and voice-overs.
- The After Effects joint finder still uses a model trained on data licensed for non-commercial research. Read [NOTICE](https://github.com/imagine-art/CreativeWorkshop-for-Agents/blob/main/NOTICE) before using it commercially.

Thank you to everyone who contributed. Their names are on the [pull requests](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pulls?q=is%3Apr+is%3Amerged) and in the commit history.

## 0.1.0 (2026-12-23)

The first release: 200+ creative tools for Claude and other AI agents, running on your own computer.

- **What it covers:** images, video, audio, PDF and documents, SVG, 3D models, fonts, color, metadata, and rigs for After Effects.
- **How AI agents use it:** one MCP server with five tools (`search`, `describe`, `plan`, `run`, `inspect`), or the same five as commands.
- **Ready-made workflows:** more than 40, such as one clip in, and a captioned reel, a square cut, subtitles and a cover out.
- **Where it runs:** macOS, Windows and Linux.

**Install in Claude Desktop:** download `creative-workshop.mcpb` below and open it. For everything else, see the [README](https://github.com/imagine-art/CreativeWorkshop-for-Agents#start-in-2-simple-steps).

**Good to know**

- Setup and the first use of each tool need the internet. After that, tools run offline. The largest download is the speech-to-caption model, at 814 MB.
- The After Effects joint finder uses a model trained on data licensed for non-commercial research. Read [NOTICE](https://github.com/imagine-art/CreativeWorkshop-for-Agents/blob/main/NOTICE) before using it commercially.
- AI upscaling, stem separation and Blender rendering are not included yet.
