# B1 pilot recording review on December 6, 2026

The 16:37:14 recording is labeled B1 and marked successful by the recorder. Its B1 instruction specifies the blue plate. The synchronized images show a successful lift, with the block carried between the fingers at 3.04 s, followed by release over the middle pink plate at about 4.62 s. The block remains in the pink plate at 7.32 s. The blue plate is empty. This sample is suitable for reviewing camera placement and grasp mechanics. It should be excluded from the B1 success set.

The overhead view covers the tabletop and plates throughout the grasp and release. The wrist and fingers partially cover the block in the overhead view during the last part of the approach. The wrist view shows the block and both fingers during closing, including around 1.60 to 2.00 s. The recording validates visibility during transfer to the pink plate. It does not verify transfer to the blue plate.

All 221 timestamps match across both image streams and both seven-value float32 streams. All 442 images decoded at 640 × 480. Both saved arrays exactly match their alignment records at float32 precision. The sequence spans 7.387 s at 29.78 paired samples per second, with a 15.85 ms median and 18.31 ms maximum camera timestamp difference. One paired interval near 6.22 s lasts 66.76 ms. During the stationary grasp around 1.87 to 2.10 s, eight stored samples reuse older direct-CAN targets, with a maximum age of 295.77 ms. Source logs do not distinguish a held target from unobserved messages during this gap.

The recording and success label were left intact. Only derived metrics and this review were published.
