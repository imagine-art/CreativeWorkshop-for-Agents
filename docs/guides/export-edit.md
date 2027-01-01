# Export an editable video timeline

`video.timeline.export-edit` packages a cut list as an editable OpenTimelineIO
timeline for DaVinci Resolve or Adobe Premiere. The source media stays at its
original quality. In and out points, gaps, sound tracks and markers are
written to the timeline. The report also shows how much unused material
remains before and after each cut.

Run this example from the repository root on Windows.

```powershell
bin\cw.cmd run video.timeline.export-edit conformance/fixtures/data/export-edit.json --media-archive conformance/fixtures/archive/export-edit.zip -o handoff.zip
```

The input describes a 15 fps cut from source frame 3 through frame 17. Unpack
`handoff.zip`. The Resolve timeline has a 15-frame clip at frame zero and a
marker at frame 6. Its report gives the original source range `[3, 18)`.
On Windows, the same fixture took about 1.4 seconds in Premiere copy
mode with the provider environment already prepared and the step cache unused.

## Import the output

| Editor and mode | What to open after unpacking the outer ZIP |
| --- | --- |
| Resolve, copy | `timeline.otioz` through File > Import > Timeline. Resolve documents extraction and automatic linking for this format. |
| Resolve, link | `timeline.otio` through File > Import > Timeline. |
| Premiere, copy | `timeline.otio` through File > Import. Keep the unpacked `media/` folder alongside it. |
| Premiere, link | `timeline.otio` through File > Import. |

If the editor shows offline media, use its relink dialog and point it to the
unpacked media folder or the original files. Keep the supplied project file
and media together when moving a copy bundle.

The [Blackmagic guide](https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_18.5_New_Features_Guide.pdf#page=10)
documents both Resolve formats. The [Adobe release notes](https://helpx.adobe.com/premiere/desktop/whats-new/release-notes.html)
confirm native OTIO, and the [Adobe import guide](https://developer.adobe.com/audio-video-firefly-services/guides/otio/)
uses plain `.otio`. Current official Adobe instructions do not establish
`.otioz` support. Final Cut Pro and Avid are omitted because the available
FCPXML and AAF writers do not retain the requested linear speed changes.

The references written in a copy bundle use relative paths such as
`media/گفت‌وگو.mov`. In link mode Resolve gets native absolute path text such as
`C:/Camera A/گفت‌وگو.mov`. This follows reports of Resolve accepting native paths
in the [OTIO path discussion](https://github.com/AcademySoftwareFoundation/OpenTimelineIO/issues/1985).
Premiere gets a standard file URI with the drive letter in the path and
spaces and non-ASCII bytes escaped. Adobe's official import instructions
do not specify the exact path spelling used by the importer.

**Privacy.** Link mode writes full local paths into the project. Use copy mode
when sharing. For files outside a ZIP, give an absolute path in the JSON.
CreativeWorkshop gives the provider a stored copy of the JSON, so the
original folder is unavailable. By default, a ZIP of originals is copied into the
bundle, and local files are linked.

Editor test: not opened in Resolve or Premiere; checked by writing and reading back.

## Give a report its source media

Pass the map as `--media-map source-map.json`. Paths in this example name
members of an input archive. Local files use absolute paths instead.

```json
{
  "version": 1,
  "files": {
    "Camera A/گفت‌وگو.mov": "Originals/Camera A/گفت‌وگو.mov",
    "Camera B/Guest.mov": "Originals/Camera B/Guest.mov",
    "external": "Originals/Sound/Room recorder.wav"
  }
}
```

- **edit-cut-list.** Put a `media` object with `{"path":"..."}` entries in the
  cut list. The optional map overrides paths by their media ID. Track
  `at` and marker positions are timeline frames. Video `in` and `out` are
  frames at the source rate. Audio uses `in_sample` and `out_sample`. Frame
  zero is the first picture in the file and sample zero is the first sound,
  even when the file starts either of them late. The report gives source times
  on the file's own clock and warns when sound and picture start apart.
  Endpoints are exclusive. An optional positive `speed` must preserve both endpoints.
- **multicam.** Supply the original camera files under the names written in the
  report, or map those names as above. An external recorder needs the
  `external` entry. It uses the report's reference clock with offset zero and
  speed one. Side-by-side layouts are refused. When the main
  recording has one speaker per channel, the timeline holds the original
  recording and the report asks you to set its channels to mono.
- **find-clips.** Supply a map with one entry called `source` pointing at the
  video that was analyzed. The selected windows are placed consecutively in
  the report's ranked order.
- **edit-blueprint.** Supply a map with one entry called `source` pointing at
  the same named source video. Cuts come from the blueprint's output clock.
  Color, framing and audio analysis measurements remain informational.

The exporter checks source coverage locally. It refuses missing media,
unknown fields, and cuts across a sound gap. It refuses recordings whose frames
stray more than half a frame from a constant rate, such as many screen recordings.
Convert those to a constant rate first. AVI files with B-frames are refused for
the same reason. The timeline uses the rate written in the cut list. Set
`--frame-rate` when there is none and the sources differ. Fractional rates can
be written as `24000/1001`. A `--timecode-start` of `01:00:00;00` requests
drop-frame at `30000/1001` or `60000/1001`. The start frame and the display
convention are written to the timeline metadata and export report. Check the
editor's timecode display setting if it treats the label differently.

Camera files often carry a recorded timecode, such as `10:15:22:00`. OTIO counts
source times from it, so the timeline does too and the report says so. Check the
first cut from such a file after importing.

Multicam clock corrections are exported as ordinary-speed segments. The
exporter resets picture alignment at the nearest source frame when needed,
and segments camera audio to stay below 10 ms of modelled alignment error.
The report gives both bounds and the source material available around each
segment. Full media is copied in blocks with fixed ZIP dates and sorted paths.
