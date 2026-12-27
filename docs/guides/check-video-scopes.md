# Check the exposure and channel balance of a frame

```sh
bin/cw run video.analyze.color-scopes shot.mp4 --time 2.5 -o scopes.png
```

On Windows use bin\cw.cmd. The frame label shows the requested time in
seconds. If the clip has no picture that late, choose an earlier time.
Compare frames from two clips before changing their grades.

- **Frame** shows the sampled image. Padding outside the image is excluded from all measurements.
- **Luma** keeps the horizontal position of each pixel. A bright sky on the left puts a trace high on the left. The plot uses Rec. 709 luma coefficients on displayed RGB values.
- **Chroma** plots Cb horizontally and Cr vertically. Gray lands at the center. A wider spread suggests more saturation.
- **Red, green and blue** show the three channels separately. Compare the levels over a region that should look neutral.

Multiple samples at the same position brighten a trace. Scopes cover the
display range from 0 to 255. The image is sampled at up to 448 by 256 pixels
after conversion to display RGB, including the provider’s SDR conversion for
HDR sources. Fine highlights may disappear in the resize. Use this chart for
visual comparison, not for HDR metering or broadcast compliance.
