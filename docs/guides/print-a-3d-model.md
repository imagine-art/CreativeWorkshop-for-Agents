# Print a 3D model

`3d.print.slice` turns a 3D model into G-code, the list of moves that a filament 3D printer follows. It does what a slicer program does: it cuts the model into layers and plans the walls, the infill and the supports. Everything runs on your computer.

```sh
bin/cw run 3d.print.slice vase.stl -o vase.gcode
bin/cw run 3d.print.slice robot.glb --height 120 --material petg --infill 20 --hold brim -o robot.gcode
```

The result says how long the print takes, how much filament it needs and whether it has supports. The time is an estimate for a printer without special acceleration settings.

## Before you print

**Look at the layers first.** Open the file in a G-code viewer, such as the one of your usual slicer. The lines are marked as walls, infill and supports there. Stay with the printer for the first layers.

**Tell it about your printer.** Without settings it plans for a bed of 220 x 220 mm, 250 mm of height, a 0.4 mm nozzle and 1.75 mm filament:

- `bed_width`, `bed_depth`, `bed_height`, `nozzle` and `filament` in millimetres.
- `center`: `middle` if 0, 0 is in the middle of the bed, as on most round beds.
- `retraction`: about `1` when the motor sits on the nozzle, and about `5` when a long tube leads to it.
- `start_code` and `end_code`: the commands that your printer needs before and after a print. Copy them from the printer's profile in your usual slicer, with `|` between commands. `{nozzle}` and `{bed}` become the temperatures. Without them, the printer heats up, finds its zero point and starts. It does not level the bed.

```sh
bin/cw run 3d.print.slice part.stl --start_code "START_PRINT BED={bed} EXTRUDER={nozzle}" --end_code "END_PRINT"
```

The G-code is for printers that run Marlin or Klipper. Printers that only take their own kind of file, such as 3MF files with G-code inside, need the maker's program.

## Size and direction

STL files do not say what their numbers mean. They are taken as millimetres. If a model comes out tiny, give its `height`. That scales the whole model.

`up` is the direction that points up in the file. `auto` takes z for STL, 3MF and PLY files, and y for GLB and OBJ files. If the model lies on its side, set it yourself.

## Settings that change the print

| Setting | What it does |
| --- | --- |
| `layer_height` | `0.2` is usual. Thinner layers look smoother and take longer. |
| `infill`, `pattern` | How full the inside is, in percent, and its shape. `15` is enough for most things. From 95 on it is solid. |
| `walls` | More walls make a part stronger than more infill does. |
| `supports`, `overhang` | Parts that would print in the air get supports that you break off later. A higher `overhang` gives fewer. |
| `hold` | `brim` for small or tall parts, `raft` for beds that do not hold well. |
| `material` | `pla`, `petg`, `abs` or `tpu`. Sets the temperatures, the fan and the top speed. |
| `nozzle_temperature`, `bed_temperature` | For when the label on your filament says something else. |

## Limits

- One material and one nozzle.
- Parts thinner than the nozzle are not printed. You get a warning, and a taller `height` or a finer nozzle helps.
- A model with gaps can give wrong layers. Run `3d.mesh.repair` first if there is a warning.
- Large models make large files. A full cube of 100 mm takes about half a minute and 70 MB.
