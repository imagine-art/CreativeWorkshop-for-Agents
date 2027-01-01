# Open iPhone photos (HEIC)

iPhones, and some other phones and cameras, save photos as HEIC. Most programs, websites and the other image tools here cannot read that format. `image.format.open-heic` makes a JPEG or PNG of such a photo.

```sh
bin/cw run image.format.open-heic IMG_0001.HEIC -o photo.jpg
bin/cw run image.format.open-heic holiday/*.HEIC -o converted/
bin/cw run image.format.open-heic IMG_0001.HEIC --keep-details false -o to-share.jpg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## What you get

- The photo comes out the right way up, also if you held the phone sideways.
- The wide colours of an iPhone are kept, together with the profile that describes them. A photo that has wide colours but no such profile is brought into the colours of an ordinary screen.
- HDR photos in which the brightest parts are brighter than white (PQ or HLG, for example `.HIF` files from Canon and Sony cameras) are brought into the range of an ordinary screen. Very bright parts lose some contrast.
- An iPhone keeps the extra brightness of its own HDR photos in a second, hidden picture. That is not used, so the photo looks as it does on an ordinary screen.
- If the file holds several pictures, you get the main one. The result says how many there were.
- Some apps save a JPEG but call it `.heic`. That works too.
- A photo that was cut off while it was copied is refused. Damage in the middle of a file can go unnoticed and shows as a green or broken patch, so look at photos from a damaged disk.

## Date, camera and place

They are kept, so photo programs can still sort by date. In the rare case that a photo has more details than a JPEG can hold, only the date, camera, lens, exposure, place, author and copyright stay. `--keep-details false` leaves them out, which is a good idea before you share a photo with strangers. Captions and ratings that a photo program wrote into the file (XMP) are not copied.

## JPEG or PNG

A JPEG is right for photos. `--quality` goes from 1 to 100 and is 92 unless you change it. Choose `--format png` for a cut-out, because only PNG keeps see-through parts. Both store 8 bits for each colour, and a 10-bit photo is rounded to that.
