# I2 incremental console entries, 2026-12-17

Two MLR+IFA entries use the same three-task E10 encoder with the I2 prompt and the distinct decoder and GMM parameters from updates 457 and 45,700. The registry retains all previous entries including I2 M7. The original console timing and mode controls are unchanged. Each new profile uses 30 seconds.

Each policy consumes eight views from each camera and eight measured states. Six joint increments and the continuous width prediction come from the incremental model. The separate I2 stage head used by M7 supplies the phase for mapping closed targets. There is no ODE arm blending. Predictions below 50 mm close to 5 mm for the handle or 30 mm in the wood phases. A continuous close retains its original target. Other predictions open to 55 mm. The existing USB 0x17 encoder is used.

## Offline checks

- The first single-row decoder comparison had a mixture switch at zero-based window 1299 for epoch 1 and a width threshold discrepancy at window 1890 for epoch 100. The adapter uses the export layout for the visual projection (192 rows) and 32 copies of the current temporal input for the decoder. The evaluation reference uses 128 rows. Only features are replicated, and camera images are encoded once. The goal is to reduce BF16 rounding differences while keeping single-window inference practical. This requires no additional camera frames. The point estimate still comes from one row. No endpoint-specific override was applied.
- Each final model was compared against the training decoder and frozen validation features on all 3,408 windows from eight validation demonstrations. The reported MAE in degrees is relative to demonstration commands. The jaw agreement uses valid binary labels and does not assess grasp success. The per-episode counts are in 5, 30, 55 mm order.
- The session dispatch and USB packet checks use memory sinks. The installed smoke test exercises the window archive and inference loop with arrays resized to camera input dimensions. The single-model latency sample repeats one prepared window 64 times. Full replay latencies include GPU contention from parallel validation. Neither measure is end-to-end robot latency.
- Both new selectors and M7 were checked on the staged and installed GUI. Hardware was powered down or emergency-stopped according to the operator. No real-time preview, enable, reset, motion, or real grasp was tested.

Run `python -B review.py` to recheck the published summaries and code hashes. The deployment scripts expect the existing private PiPER workspace. No raw observations, checkpoints or cached features are included.
