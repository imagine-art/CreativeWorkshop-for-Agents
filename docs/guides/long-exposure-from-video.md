# Make a long exposure photo from a video

A long exposure turns a waterfall into silk and traffic into streaks of light. It normally needs a tripod, a dark
filter and a camera that can keep its shutter open. `video.frames.long-exposure` makes the same photo from a few
seconds of ordinary video, also one filmed with a phone in your hand.

```sh
bin/cw run video.frames.long-exposure waterfall.mp4 -o silk.png
bin/cw run video.frames.long-exposure traffic.mp4 --look trails -o streaks.png
bin/cw run video.frames.long-exposure square.mp4 --look empty --start 2 --end 12 -o nobody.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## The three looks

| `look` | What it does | Use it for |
| --- | --- | --- |
| `smooth` | Adds up the light of all pictures, as an open shutter does. | Waterfalls, waves, clouds, a crowd that fades to mist. |
| `trails` | Keeps the brightest moment of every place. | Car lights, fireworks, sparklers, stars. |
| `empty` | Keeps what each place shows most of the time. | A square or a building without the people and cars passing by. |

`smooth` adds up light, not the numbers stored in the file. A lamp that is lit half of the time comes out half as
bright as the lamp, as it would in a camera. Averaging the stored numbers would make it much too dark.

## Other settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `start` | `0` | Second of the video where the exposure begins. |
| `end` | `0` | Second where it stops. `0` goes on to the end. |
| `steady` | `true` | Lines up a video held by hand and trims the thin edges its pictures do not share. |

The photo reports how many pictures it blended, how many seconds they span and whether they had to be lined up.

## Getting a good photo

- Film one view for 3 to 20 seconds. Longer videos work, and above 1500 pictures every second or third one is used.
- Hold the camera as still as you can. Small shake is taken out. A camera that walks or pans to another view is
  refused, and `start` and `end` let you pick the part where it stays.
- Things that stand still stay sharp because the pictures are lined up by them. When nearly everything moves, such
  as waves that fill the picture, use a tripod and add `--steady false`.
- For `empty`, every place must show the background for more than half of the time. Someone who stands still for
  the whole video stays.
- For `trails`, film in the dark. In daylight the brightest moment of every place is rarely what you want.
- The video is read as an ordinary one. Convert HDR video to a standard video first.
