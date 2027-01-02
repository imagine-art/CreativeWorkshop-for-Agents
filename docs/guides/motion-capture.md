# Put the movement of a real person on a 3D character

Film someone walking, dancing or fighting, and get the movement as a BVH file. No suit and no markers.
Blender, Unreal, Unity, Maya and most other 3D programs read BVH, some of them with an add-on.

```sh
bin/cw run animation.capture.from-video dance.mp4 --height 168 -o dance/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

![Pictures from a video of a simple figure, with the captured skeleton under them, seen from the front and from the side](motion-capture/figure.png)

You get three files:

- the BVH file with the movement of the person who fills most of the video
- a ZIP with one BVH file for each person, all in the same scene
- a report that says how long each person was in view, and when an arm or a leg was hidden and had to be guessed

## Film it so that it works

- Show the whole person, from head to toe, all the time, and as large as fits.
- Film a walk from the side or diagonally. Walking straight at the camera hides the steps.
- Use good light and clothes that stand out from the background. Loose dresses and coats hide the legs.
- Fast moves need a short shutter time. Blurred hands are hard to find.
- The camera may stand still or move. A camera that stands still gives better feet.
- Set `height` to the real height of the person. It sets the size of the steps.
- Set `view_angle` if you did not film with a normal phone camera: about 40 when zoomed in twice, 100 for an action camera.

## Film with two cameras for better depth

One camera cannot see how far an arm reaches towards it, so that part is an estimate. A second phone at
the side, about 90 degrees around the person, makes it much better. The two need not start together.

```sh
bin/cw run animation.capture.from-video front.mp4 --second side.mp4 -o dance/
```

## Adjust the result

- `people`: follow up to four people.
- `smoothness`: lower it if quick moves look soft, raise it if the body trembles.
- `steady_feet`: turn it off for skating, sliding or dancing on socks.
- `fingers`: the fingers are only read when the hands are large in the picture. Otherwise they are relaxed.
- `travel`: turn it off to keep the character on the spot, as games often need.
- `start` and `end`: the seconds to use.

## What to expect

It is a good first version of an animation, not a replacement for a studio. On filmed 3D characters whose
true movement is known, legs were about 10 to 20 degrees off with one camera and arms about 25 to 30, more
when an arm pointed at the camera or was hidden. Standing feet stayed in place. Running that leaves the picture, rolling on the floor and people
who hold each other are hard: look at those moments and correct them by hand.
