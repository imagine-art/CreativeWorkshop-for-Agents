# Rescue a blurred photo

```sh
bin/cw run image.restore.deblur portrait.jpg --size 3 -o sharp.png
bin/cw run image.restore.deblur sign.jpg --kind motion --size 14 --angle 20 -o sharp.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This works back from the blur to the picture before it. It needs to know how
strong the blur is, so look for a small bright point in the photo: a lamp, a
star, a glint in an eye.

- **Out of focus:** the point became a disc. `size` is half its width in pixels.
- **Shaken:** the point became a trail. `size` is its length, and `angle` its
  direction. 0 is sideways, 90 is up and down, 45 rises to the right.

No such point? Try 2, 3 and 5 on a small crop and compare. When the size is too
large, edges get a double line around them. When it is too small, little happens.

- A noisy photo gets noisier. Raise `grain` to 1 or 2, or lower `rounds` to 10.
- A JPEG that was strongly compressed has little left to recover. Use the
  original of the camera.
- One motion for the whole picture is assumed. A person who walked through a
  sharp photo cannot be sharpened this way.
- A picture that is only a little soft needs `image.filter.sharpen`. That raises
  the contrast of edges, while this looks for the lost detail.

Nothing is invented: what the blur wiped out completely stays gone.
