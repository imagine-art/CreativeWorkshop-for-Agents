# Make a photo sharp from front to back

Close to the lens only a thin slice is sharp. Take several photos, move the
focus a little each time, and this keeps the sharp part of every one.

```sh
bin/cw run image.composite.focus-stack near.jpg --following far.jpg -o ring.png
bin/cw run image.composite.focus-stack 1.jpg --following 2.jpg --extra_images "3.jpg,4.jpg,5.jpg" -o ring.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

How to take the photos:

- Put the camera on a tripod or on a pile of books. A hand that moves a little
  is fine, a step to the side is not.
- Set exposure and white balance by hand, so all photos are equally bright.
- Focus on the nearest part first, then go back step by step. Every part has to
  be sharp in at least one photo, and neighbours should share a sharp zone.
- Two photos are enough for a landscape. A ring or an insect needs 5 to 30.
  Up to 300 work, of 60 megapixels at most. A long series takes longer, but no
  more memory than a short one.

`sharpest_share` in the result says how much of the picture each photo gave. A
photo with nearly 0 was not needed. If a part is still soft, no photo was sharp
there: take one more in between.

- A plain background with noise can get blotchy. Raise `smooth` to 5 or more.
- Around an edge far in front of its background a soft rim can remain, because
  every photo is soft there. Smaller steps make it narrower.
- Leaves that move in the wind appear twice. Wait for a calm moment.
