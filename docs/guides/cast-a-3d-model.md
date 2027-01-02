# Cast a 3D model in a printed mould

`3d.print.mold` makes a two-part mould of a 3D model. Print both halves, close them, and pour silicone, wax, soap, plaster or chocolate.

```sh
bin/cw run 3d.print.mold bear.stl -o mould.zip
bin/cw run 3d.print.mold candle.glb --size 90 -o mould.zip
bin/cw run 3d.print.mold soap.stl --open x --pour 12 -o mould.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The ZIP has `mould-bottom.stl` and `mould-top.stl`, both lying with the hollow side up, and `manifest.json` with the millilitres to pour and the sizes.

- `size`: the longest side of the finished casting in millimetres. Give it for a GLB or OBJ, which are seldom in millimetres.
- `open`: the direction of your file in which the halves come apart. `auto` takes the one that holds the casting least.
- `wall`: thickness of the mould around the model.
- `pour`: width of the hole to pour into. It gets narrower on a thin model, and is left out when there is no room at all. 0 leaves out the hole and the air vents.

**Will it come out?** The tool looks for a place to split the mould where no part of it reaches over the model. When there is none, it says how much of the surface is held. Silicone bends out of such a mould, but plaster or chocolate gets stuck or breaks.

**Pouring.** Four keys line up the halves, and one of them is smaller, so they only close the right way round. Hold them together with rubber bands. Pour slowly into the wide hole until the casting shows in the narrow air vents. What sets in the hole and the vents is cut off afterwards. On a thin tip, a vent can cover the last few millimetres.

**Limits.** A model that is hollow inside becomes a solid casting. Parts that do not touch each need their own mould. The mould has no allowance for shrinking, so use `size` if your material shrinks.

**Food and skin.** A printed mould has fine grooves that are hard to clean, and not every plastic is safe for food. For chocolate or soap, line or seal the mould with something made for that.

If the model has gaps, run `3d.mesh.repair` first.
