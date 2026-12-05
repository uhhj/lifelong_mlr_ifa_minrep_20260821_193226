# PiPER manual joint control slider initialization

On 2026-12-05 at 21:30:26.861 Asia/Shanghai, passive CAN capture showed a coherent six-axis pose. J2 was −1.857°. All six drives reported enabled (status `0x40`), including J5. The capture sent no frames.

The previous window rejected all slider input when any initial measurement fell outside a widget range. J2's widget lower bound is zero. The patch allows the widget to clamp its displayed position while preserving the measured angle in the starting command vector. An explicit Center action requests zero even when the thumb already displays zero.

The existing PyQt window and PiPER SDK ran against an isolated virtual CAN interface seeded with the measured pose. The old window enabled zero sliders and the patched one enabled all six. Opening the window sent no commands. Dragging J1 preserved the five untouched targets, including J2 at −1.857°. Center requested J2 at zero. A simulated drive fault stopped command output. The recorded mode frames stayed at 1% and per-command increments stayed within 0.5°.

Installed and hash-verified on the server at 21:33:36 Asia/Shanghai. The running manual GUI had loaded the previous implementation and must be reopened to use the installed file. Physical motion was not part of verification.

| Source version | SHA-256 |
| --- | --- |
| Previous | `8288e87f2cc80062598e3610b9825ec407160715823739f3ad96772d682ab84e` |
| Installed | `e2a49e9096a9898a05b5d8233355c2dfdf18dba067afaaff8b0fcb3356a7fd8a` |
