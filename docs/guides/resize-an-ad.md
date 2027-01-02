# Resize one layered ad to many sizes

Turn one layered ad into a set of sizes by moving and scaling each part. The design is not cropped to fit, and a layer is not stretched.

```sh
bin/cw run design.layout.resize-set ad.psd -o ads.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The ZIP holds one PNG per size and `layout.json`, which lists the place and scale of every layer. The same report is also written as a JSON file.

## Name the layers

Each visible layer needs a clear role. The name may contain `background`, `headline`, `product`, `logo` or `button`. If the names are different, map them:

```sh
bin/cw run design.layout.resize-set ad.psd -o ads.zip --roles "background=Sky product=Bottle headline=Title logo=Mark button=Buy"
```

A layer with no role is refused. Layers that share a role, such as a title and a subtitle, move together as one part.

## Adjust the result

- `sizes`: width and height pairs, such as `1080x1080 160x600`
- `minimum_text`: smallest headline height in pixels
- `safe_area`: margin as a share of the shorter side
- `keep`: roles that must stay
- `drop_order`: roles that may leave first when a size is tight

```sh
bin/cw run design.layout.resize-set ad.psd -o ads.zip --sizes "728x90 300x250" --minimum_text 12
```

## Good to know

- The background fills the canvas with one scale and a centre crop. Other layers are moved and scaled, not cropped.
- A size that cannot hold the required layers is refused.
- Each layer is drawn as it looks on its own. Blend modes against the layers below it are not kept.
- The default set has 12 sizes, from 160x600 to 1920x1080.
