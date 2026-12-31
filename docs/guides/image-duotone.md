# Duotone and tritone colour mapping

`image.adjust.duotone` maps an image's perceptual luminance onto a two-stop (duotone) or three-stop (tritone) editorial colour ramp. Includes curated creator presets (`cyber-cobalt`, `spotify-green`, `sunset-coral`, `noir-gold`, `teal-amber`, `violet-mint`, `sepia-editorial`) plus custom hex stops, S-curve contrast, and blend strength while preserving transparency.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `preset` | enum | `cyber-cobalt` | Built-in editorial ramp or `custom` to use explicit hex colours. |
| `shadow_color` | string | `#07090f` | Shadow stop hex colour when `preset` is `custom`. |
| `midtone_color` | string | `""` | Optional midtone stop hex colour for a tritone ramp when `preset` is `custom`. |
| `highlight_color` | string | `#93c5fd` | Highlight stop hex colour when `preset` is `custom`. |
| `midtone_position` | number (0.1–0.9) | `0.5` | Luminance position of the midtone stop. |
| `contrast` | number (0.5–2.5) | `1.15` | S-curve contrast applied to luminance before mapping. |
| `strength` | number (0.0–1.0) | `1.0` | Blend factor between original image (`0.0`) and full duotone (`1.0`). |
