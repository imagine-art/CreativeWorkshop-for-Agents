# RFC 0006. Recognize 3D scans as a media type of their own

- **Status:** Proposed
- **Affects:** Media types, file recognition in `registry@1`

## Problem

Phone scanning apps, depth cameras and photogrammetry programs save a scan as a point cloud: many loose points, often with a colour each, and no surface between them. The backlog has four utilities for these files, `3d.pointcloud.downsample`, `estimate-normals`, `reconstruct-surface` and `clean`. `docs/ARCHITECTURE.md` lists `PointCloud` as a 3D type, but `spec/media-types/types.yaml` does not register it, so none of the four can declare its input.

PLY makes this more than one new entry. It is the most common format for scans, and it can hold a surface or only points. The registry goes by the extension and calls every PLY a `Mesh`. A scan therefore passes the check of a mesh utility today and fails when the tool runs. `3d.analyze.inspect`, for example, says "no faces found: the file is empty or holds only points".

## Proposal

Register `PointCloud` in the 3D domain:

```yaml
PointCloud:
  home: 3d
  interchange: [ply]
  extensions: [pcd, xyz, pts]
  ply_without_faces: true
```

PCD, XYZ and PTS only hold points, so the extension is enough. For PLY, follow what RFC 0001 does for Lottie in JSON: a media type can opt in to a look inside the file, and the registry only looks when the receiving input expects that type. With `ply_without_faces`, a PLY at a `PointCloud` input is a `PointCloud` if its header declares at least one point and no faces, triangle strips or edges. The header is short text at the start of the file. The points are not read.

Every other lookup keeps going by the extension, so a PLY stays a `Mesh` at a `Mesh` or `Any` input, when no type is expected, and when it is the name of a file still to be written.

The first utility to use the type would be `3d.pointcloud.reconstruct-surface@1`, from `PointCloud` to `Mesh`. Its result feeds the existing mesh utilities. The other three follow, each in a pull request of its own.

## Compatibility

No media type claims `pcd`, `xyz` or `pts` today. No utility takes a `PointCloud`, so the new lookup cannot change how a file is recognized for an existing utility. `type_for_file(path, expected=None)` keeps its signature, no contract changes and no `@2` is needed.

A PLY that has faces is refused at a `PointCloud` input as a `Mesh`. Its corners could be used as points, but corners say little about a surface with large faces. Turning a model into points is a utility of its own, listed in the catalog as `3d.mesh.sample-points`.

## Alternatives

- **Let the point cloud utilities take a `Mesh`.** No engine change, but search would offer them for every 3D model and a GLB would pass the check and fail later. PCD, XYZ and PTS would have to become mesh extensions, although they hold no surface for a mesh utility to work on.
- **Leave PLY out of `PointCloud`.** Only a new entry in `types.yaml`, but people would have to convert the most common scan format first, and nothing here does that.
- **Recognize a scan in every PLY lookup.** Mesh utilities could then refuse a scan before they run, and name `reconstruct-surface` as the first step. It would change what existing callers get for a file they recognize today, so it is left for later.
- **Accept `Any`.** Unsuitable files would pass the check, and search would offer the utilities for unrelated files.

## Not included

- LAS, LAZ and E57, the formats of survey scanners. Open3D, the project chosen in the backlog, does not read LAS or LAZ. The extensions can be added with a tool that reads them.
- Gaussian splats. They are often saved as PLY without faces, so they reach a `PointCloud` input. Their points are centres of soft blobs and not samples of a surface. The tool should recognize their extra fields and refuse them with a clear message. If splats get utilities, they need a type of their own.

## Prototype

A [working prototype](https://github.com/MAK030504/CreativeWorkshop-for-Agents/tree/cw/pointcloud-prototype) has the type, the lookup and `reconstruct-surface` on Open3D 0.20.0, with tests. It is there to check this proposal and can change with it. It rebuilt a coloured ring from 3,000 points as a closed surface with its hole in about 2 seconds, and a ring of 500,000 points in 35 seconds, on Linux.

The same ring, a PLY without faces, also went through the end-to-end check below. `3d.mesh.decimate` accepted it in `plan` and refused it in `run` with "3D scene contains no mesh geometry". Building a surface first and then reducing it gave a closed mesh of 9,776 triangles.

It also showed two limits of Open3D that matter for the choice of tool, not for the media type:

- On Linux it needs the system library `libEGL`. A server without a desktop may lack it, and the import then fails. The prototype reports this with the package to install. AGENTS.md rules out system-wide installs, so maintainers may want to decide whether that is acceptable.
- Version 0.20.0 has no build for Macs with an Intel processor.

[point-cloud-utils](https://github.com/fwilliams/point-cloud-utils) (MIT) starts without `libEGL`, and has functions for downsampling and normals, but I found none in it for building a surface from points.

## Acceptance checks

- Identify PCD, XYZ and PTS as `PointCloud`, in any mix of upper and lower case.
- At a `PointCloud` input, identify a PLY with points and no faces as `PointCloud`, in text and binary form and with either kind of line ending. A header that declares zero faces counts as no faces.
- At the same input, keep `Mesh` for a PLY that has faces, triangle strips or edges, has no points, has a damaged header, or does not exist.
- Identify a PLY with an intact header and cut-off points as `PointCloud`, because only the header is read. The tool that reads the points has to refuse it. Open3D reads a shortened file without an error, and the prototype built a surface from half of the ring, so the tool has to compare the number of points with the header.
- Keep `Mesh` for every PLY at a `Mesh` or `Any` input and when no type is expected.
- Use one and the same PLY without faces for an end-to-end check, and compare what `plan` and `run` decide:
  - At a `Mesh` input, such as `3d.mesh.decimate`, `plan` accepts it as a `Mesh`, as it does today. `run` then stops with the tool's own message that the file holds no surface.
  - At a `PointCloud` input, `plan` and `run` both take it as a `PointCloud`.
  - In a pipeline that builds a surface and then reduces its triangles, `plan` shows `PointCloud` to `Mesh` to `Mesh`, and `run` returns a mesh with faces.

  These checks are about the media type. They hold for any tool that builds the surface, so the limits of Open3D on Linux and Intel Macs are tested with that tool and not here.
