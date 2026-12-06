# B1 main camera framing and preview detail

## Framing

In the 15:38 Beijing time snapshot, the wooden block, both starting fingertips and the blue plate are visible. The tabletop path between the block and the plate fits in frame. A blue mask puts the upper margin at approximately 4 pixels on the 320 × 240 preview, down from approximately 30 pixels in the 15:28 snapshot under the same threshold. The image shows one stationary pose, so visibility at jaw closure and during transfer remains unverified.

## Preview detail

The active color stream reports 640 × 480 at 30 fps in YUYV. The preview code downsamples each view to 320 × 240 with area interpolation, writes the pair to a JPEG, and enlarges the JPEG for display when needed. Small details such as the edges of the block are soft at the preview scale. A current unscaled frame is needed to assess additional lens or lighting effects.

The audit used the existing running preview and queried the camera format. It did not change settings, reopen a stream, or start the robot. Only metadata was published.
