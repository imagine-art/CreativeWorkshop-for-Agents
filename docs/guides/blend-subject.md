# Put a person in a new place

A person cut out of one video often looks pasted onto another. This places them
in the new scene and matches the color, contrast and grain, lets a little
background light fall on their edges, and lays a shadow at their feet.

First cut the person out. Any video with a transparent background works:

```sh
bin/cw run video.segment.remove-background actor.mp4 -o cut/
bin/cw run video.composite.blend-subject cut/video.webm --background street.jpg --ground 0.9 --scale 0.8 -o placed/
```

On Windows use `bin\cw.cmd`. The background can be a picture or a video. The
result is an MP4 at the size of the background, with the length, frame rate and
sound of the person's video.

## Where they stand

| Setting | What it does |
|---|---|
| `--position` | left to right, from 0 to 1. 0.5 is the middle |
| `--scale` | height of the person's whole picture, as a share of the background's height |
| `--ground` | where the feet stand, from the top. 0.9 is near the bottom |

Without `--ground` the bottom of both pictures stays together, which suits
someone filmed from the waist up. No shadow is drawn when the person is cut off
by the bottom of their own picture, unless you give `--ground`.

## How they look

| Setting | What it does |
|---|---|
| `--match_color` | how far the colors go towards the surroundings. Lower it if skin looks wrong |
| `--light_wrap` | background light on the edges. Raise it in front of a window or a bright sky |
| `--shadow`, `--shadow_softness` | how dark and how soft the shadow is. Use 0.1 for hard sun and 0.8 for an overcast day |
| `--light_from` | `above`, `left`, `right` or `behind`. The shadow falls the other way |
| `--match_grain` | how much of the background's grain is added to the person |

Set the first three and `--match_grain` to 0 for a plain composite.

## Limits

- The camera should stand still in both videos, or move the same way.
- The light on the person is not redrawn. Choose a background lit from the same
  side as the person was.
- The shadow lies on a flat floor. It does not climb walls or stairs.
- Anything the cut-out kept by mistake, such as smoke or haze between two people,
  is carried into the new scene.
- A background video that is shorter than the person's video is refused. Add
  `--loop true` to start it again.
