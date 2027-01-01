# Give a 3D character bones

A 3D character without bones is a statue. `3d.rig.auto-rig` finds its shoulders, elbows, hips, knees and all other joints from the shape alone, puts a skeleton inside and ties the skin to it. This is called rigging. After that the character can walk, wave and dance.

![Four still characters, the bones found in them, and the same characters in a dance pose](give-a-3d-character-bones/bones.jpg)

```sh
bin/cw run 3d.rig.auto-rig knight.glb -o rigged/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds two files:

- **The character** as GLB with 21 bones. It looks the same and stands in the same pose as before, until something moves the bones.
- **A picture** of it from the front and from its left side with the bones drawn in. Look at it first. Every dot should sit in the middle of a joint. The left side of the character is orange, the right side blue.

It takes a few seconds and runs on your computer, without a graphics card.

## Which characters work

- People and characters built like people, with one head, two arms and two legs: realistic or cartoon, tall or stocky, with a huge head or a wide hat.
- One character alone, without a floor or a base under it.
- Standing upright, with a gap between the legs.
- The arms away from the body, straight out like a T or slanting down like an A, and the hands empty. If one hand holds something, the joints of that arm are placed like those of the other arm, and a warning tells you so.

It may consist of one skin or of hundreds of loose parts, look in any direction and have any size. GLB, glTF, OBJ, STL and PLY files are accepted.

If nothing in the picture looks right except that front and back are swapped, run it again with `--turn_around true`.

## What to do with the bones

The bones have the names that most game engines and animation programs use, such as `LeftUpperArm`, `LeftLowerArm` and `LeftHand`. So you can

- put a recorded movement on the character,
- drop the file into a game engine and use its own walking and running animations,
- open it in a 3D program and pose it by hand.

Each bone points along its part of the body, and elbows and knees bend around its x axis.

## How loose parts move

A hat stays on the head, a belt on the hips and a sword in the hand. Parts like these follow the bones near them as a whole and are not torn apart. A cape follows the back, but it does not swing. A long dress moves with both legs.

## Limits

- Animals and other figures on four legs are refused with a message. So are characters whose arms hang close to the body or who hold something large in both hands.
- There are no bones for single fingers, the face, hair, tails or wings.
- Characters that already have a skeleton are refused, so that nothing gets lost.
- At very bent joints the skin can fold, as it does in any simple rig. A 3D program lets you paint the weights there.

The knight, the mage and the barbarian in the picture are by [Kay Lousberg](https://www.kaylousberg.com), the robot is by Tomás Laulhé (all CC0). Their own skeletons were taken out first. The movement comes from [Animated Drawings](https://github.com/facebookresearch/AnimatedDrawings) (MIT).
