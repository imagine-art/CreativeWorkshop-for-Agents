# Let a drawing copy your dance

Film yourself with a phone, and a character on paper does the same moves.

```sh
bin/cw run animation.animate.from-video drawing.jpg --dance me-dancing.mp4 -o copied/
```

On Windows use `bin\cw.cmd`. The sound of your video stays in.

![A dancer, and three drawings that copy the same moment](copy-a-dance/output.jpg)

| Setting | Use |
|---|---|
| `--beside true` | your video and the character side by side |
| `--start 4 --end 12` | copy only this part of the video |
| `--mirror true` | swap left and right |
| `--shape drawing` | show the whole drawing instead of the shape of your video |
| `--background transparent` | only the character, to put into another video |

## Film it so that it works well

- One person, the whole body from head to feet, facing the camera. While the
  head is above the picture, only the legs are copied.
- Stand up. Dances on the floor or with crossed legs look less like you. A hand
  behind your back can only be guessed.
- Put the phone down. A camera that moves makes the character slide.
- Clothes in a different colour than the wall help. So does light on your front:
  a dark outline before a bright wall is hard to read, and nobody can see which
  way it faces. A mask over the whole face makes that hard to see too.

It works on your computer. Nobody else gets to see the video.

## Limits

- It copies up to 60 seconds.
- A character with the proportions of a person copies you best. One with a huge
  head and tiny arms cannot reach as far.
- A drawing is flat. When you turn around, it turns like a paper puppet: it gets
  narrow, and then you see its back, with hair in place of the face. An arm that
  points at the camera gets short and its hand gets larger.
- If the feet are not in the video, the legs stay as they are drawn, and a
  warning says so.
- It copies the body, not the fingers or the face.

[Make a drawing dance](make-a-drawing-dance.md) has ready-made dances and shows
how to correct the joints.
