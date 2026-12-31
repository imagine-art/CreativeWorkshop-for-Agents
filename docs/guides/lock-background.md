# Lock the background of a static-camera shot

Export a grayscale mask video with the same dimensions, steady frame rate, and frame count as the shot. Use white for subjects and anything else that must keep its motion, such as a moving shadow or a tree. Use black for the background to stabilise.

```sh
bin/cw run video.restore.lock-background conformance/fixtures/video/background-wobble.mkv --mask conformance/fixtures/video/background-mask.mkv -o locked/
```

In the example, the upper and lower halves of the background wobble in opposite directions and a red rectangle crosses the shot. The tool builds a plate from the median of the visible background at each position. The result includes a corrected MP4 and a JSON report. Use `--edge-softness 3` to blend three pixels outside the protected areas if the mask edge needs it. Protected pixels are copied before encoding.

On the synthetic example, the top 12 rows contain only background. Across 21 decoded frames, their mean absolute frame-to-frame channel change falls from 4.25 to 0.33 after correction and MP4 encoding.

Use one locked-off shot with no cuts. The tool checks for camera movement when it can track enough widely spaced background features. The report states how many frames had enough features for that check. The tool refuses a frame when the mask covers at least half the picture. A background pixel is locked when at least three frames show it, by default. Pixels seen less often, usually along the edge of a subject that barely moves, keep the original picture, and the report counts them. The tool refuses a shot when less than a tenth of the picture can be locked.

The tool accepts up to 30 seconds, 1,800 frames and 2 GiB of decoded temporary frame data, whichever limit is reached first. The first audio track, when present, is carried into the MP4. Odd dimensions are padded by one pixel for the encoder.
