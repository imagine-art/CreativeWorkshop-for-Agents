# Animate a 3D character

`3d.animate.retarget` takes the movement of a real person, recorded with motion capture, and lets your own 3D character do it. The character can be tall or stocky, with a big head and tiny legs. Its bones can have any names.

![A recorded dance and three characters that do it](animate-a-3d-character/moves.jpg)

The recording is on top. Below are the same moments on three characters.

```sh
bin/cw run 3d.animate.retarget knight.glb --movement dab.bvh -o moving/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This makes `moving/knight.retarget.glb`. Drop it into a browser viewer, a game engine or a 3D program, and the character moves.

## What you need

1. **A character** as GLB or glTF with a skeleton inside. Most game characters have one. If yours is only a shape, give it a skeleton first, for example with an auto-rigging service or in Blender.
2. **A recording** as BVH, FBX or GLB. Motion capture libraries and animation websites offer thousands of them, and phone apps can record you. Check that its licence allows what you plan to do.

## Settings

Take only a part of the recording, here four seconds from second 12 on:

```sh
bin/cw run 3d.animate.retarget knight.glb --movement dance.bvh --start 12 --seconds 4 -o moving/
```

Keep the character on the spot, for a game that moves it by itself. Jumps still go up and down:

```sh
bin/cw run 3d.animate.retarget knight.glb --movement walk.bvh --travel false --name Walk -o moving/
```

- `--animation` chooses one of several movements in the same file, by its name or number. If the name is wrong, the message lists the ones there are.
- `--fps` sets how many poses are saved for each second. 30 is right for most uses; take 60 for very fast movements.
- `--name` is what the new animation is called in the file.

To give one character several movements, run the command again on the result with the next recording. Each new one becomes the first animation, and the earlier ones stay.

## What it takes care of

- **Feet.** They stand on the ground where they stood in the recording. They do not sink in, and they slide much less than when the poses are only copied.
- **Size.** Steps and jumps fit the length of the legs. A small character takes small steps.
- **Direction.** Recordings can lie on their side, lean or face backwards. The character stands upright, starts where it stood and faces the way it did.
- **The first pose.** Many recordings begin with one frame with the arms stretched out. It is left out, unless you set `--start`.

## What stays the same

The look of the character, its size, its place in the scene and the movements it already has. Bones that are not part of a body, such as those of a cape, hair or tail, follow the body but do not swing.

## Limits

- It is for people and for characters built like people, with two legs and two arms. Animals are refused with a message.
- Many recordings do not show the fingers. Then the hands keep the pose they have in the model, and a warning tells you.
- Arms copy the recorded pose. On a very stocky body, a hand can go into the belly or the head. Try another recording then.
- Of two people in one recording, only one is used.
- A recording can be used for up to 10 minutes at a time.
- A character that needs other files next to it has to be exported again as a GLB first.

The recording in the picture comes from [Animated Drawings](https://github.com/facebookresearch/AnimatedDrawings) (MIT). The characters are by [Kay Lousberg](https://www.kaylousberg.com) (CC0), shown without their weapons.
