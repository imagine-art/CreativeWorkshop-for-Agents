# Hide the faces in a photo

`image.privacy.hide-faces` finds the faces in a photo and blurs or pixelates them, for example before you share a photo of a class, an event or a street.

```sh
bin/cw run image.privacy.hide-faces party.jpg -o party-hidden.png
bin/cw run image.privacy.hide-faces party.jpg --style pixelate -o party-hidden.png
bin/cw run image.privacy.hide-faces street.jpg --confidence 0.2 --grow 0.5 -o street-hidden.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

**Always look at the result before you share it.** Finding faces is not perfect. It is most likely to miss faces that are cut off by the edge of the photo, seen from the side, very small, very blurry, very dark or mostly covered. It can also hide something else, most often a hand.

- `style`: `blur` is soft and `pixelate` shows squares. Both average a face into a few large patches, so the detail is gone for good.
- `confidence`: 0.4 suits most photos. If a face was missed, use 0.2. It finds more faces and also hides more things that are not faces. If too much is hidden, use 0.6.
- `grow`: how far to hide around each face. Use 0.5 or more to hide the hair and ears as well.

If no face is found, it stops with a message and writes no file, so a photo never comes back looking safe when nothing was hidden.

The result is a PNG without the location, the camera details and the small preview that a phone can store inside a photo. People who were cut away from a picture with a transparent background are removed from the file too.

Hiding the face does not hide who someone is in every case. Clothes, tattoos, name tags, number plates and the place can still tell. For a video, use `video.effects.blur-faces`.
