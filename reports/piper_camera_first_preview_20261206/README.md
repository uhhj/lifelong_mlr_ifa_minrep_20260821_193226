# Camera-first preview in the existing PiPER console

The preview worker now opens the two configured camera streams and writes the first preview frame before the guard checks the CAN connection. When the existing CAN check fails, the console continues to render camera frames, displays the CAN status, and keeps execution unavailable. The check retries in the same session. The inference worker waits for the guard before loading the model and getting feedback for prediction. The existing STOP and execution checks are retained.

The update was installed in the existing rlmi desktop entry. With can0 absent and can1 DOWN, the deployed desktop button rendered three distinct live images while its execution button stayed disabled. Closing the preview released the cameras. The GUI smoke test forbade CAN sockets and actuator serial opens. A socket-pair test checked recovery from an unavailable CAN interface without starting a physical arm.

All ten simulated guard scenarios passed with synthetic feedback, including read-only preview, explicit execution confirmation, STOP, stale feedback, archive failure and heartbeat timeout. The legacy test profile is absent from the active catalog, so the test run supplied its existing verification metadata in memory. The active catalog and installed weights were left untouched.
