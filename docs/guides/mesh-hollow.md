# Hollow a 3D model

Use `3d.mesh.hollow` to turn a watertight solid 3D model into a thin-walled shell for resin/SLA 3D printing or lightweight parts.

```sh
bin/cw run 3d.mesh.hollow conformance/fixtures/mesh/cube.obj --wall_thickness 0.15 -o hollow.glb
bin/cw run 3d.mesh.hollow model.stl --wall_thickness 2.0 --drain_hole 6.0 --format stl -o print.stl
```

- `wall_thickness`: shell wall thickness in model units (default `0.15`). Must be less than half of the smallest bounding dimension. The wall follows the surface, also on bent or ring-shaped models. On curved parts it can be up to a tenth thinner.
- `drain_hole`: optional circular drain hole diameter punched through the middle of the bottom wall (default `0`, no hole). It must meet the hollow inside there.
- `hole_axis`: up axis (`z` default, `y`, or `x`) whose lowest face receives the drain hole.
- `format`: output format (`glb` default, `stl`, `obj`, or `ply`).
