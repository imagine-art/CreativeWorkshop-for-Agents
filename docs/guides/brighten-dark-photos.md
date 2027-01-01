# Brighten a photo that is too dark

`image.enhance.low-light` is for photos taken at night, indoors, or with the light behind the subject.

```sh
bin/cw run image.enhance.low-light party.jpg -o party-bright.png
bin/cw run image.enhance.low-light window.jpg --strength 2 -o window-bright.png
bin/cw run image.enhance.low-light street.jpg --strength 0.5 -o street-night.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

First the whole photo gets the light it lacks. Then the parts that are still dark are lifted, each as a whole, so faces, trees and cloth keep their contrast. Colours keep their kind, and lamps and sky keep their shape.

- `strength`: 1 suits most dark photos. Use 1.5 to 2 for a dark person in front of a bright window or sky. Use about 0.5 if a night should still look like a night.
- `clean`: dark photos hide noise, and more light would show it. 0.5 takes most of it out. Go higher for very dark phone photos, lower if fine texture looks smeared, and 0 to keep every grain.

With a `strength` of up to 1, a photo that is bright enough already comes back unchanged. The result tells you so with `changed`, and gives the average brightness before and after.

The result is an 8-bit PNG with the size, colour profile and transparency of the photo. Parts that are fully black hold no picture, and no tool can bring one back. Black bars and white borders around a photo are not counted. In a strongly compressed JPEG, more light can also show the small squares of the compression. If you still have the RAW file of your camera, `image.format.develop-raw` has more light to work with. For several photos of one view with different light, use `image.composite.merge-exposures`.
