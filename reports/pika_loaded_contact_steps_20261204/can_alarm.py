"""Record the actual CAN receive time and the complete frame that tripped the fixture."""
import json
from pathlib import Path
import struct
import time

FRAME = struct.Struct("=IB3x8s")
IDS = set(range(0x251, 0x257)) | set(range(0x261, 0x267))

class AxisAlarm(RuntimeError):
    def __init__(self, record):
        self.record = record
        super().__init__(record["reason"])

def inspect(raw, wall_ns, mono_ns):
    if len(raw) == FRAME.size:
        can_id, dlc, payload = FRAME.unpack(raw)
    else:
        can_id, dlc, payload = None, None, b""
    details = {}
    reason = None
    if can_id not in IDS or dlc != 8:
        reason = "unexpected CAN ID, size or DLC"
    elif can_id < 0x260:
        speed = int.from_bytes(payload[:2], "big", signed=True)
        if speed:
            reason = "nonzero reported joint speed"
            details = {"joint": can_id - 0x250, "speed_raw": speed}
    elif payload[5]:
        reason = "nonzero low-speed status byte"
        details = {"joint": can_id - 0x260, "status_byte": payload[5]}
    if reason:
        raise AxisAlarm(dict(reason=reason, wall_ns=wall_ns, mono_ns=mono_ns,
                             clock="userspace immediately after recv",
                             can_id=hex(can_id) if can_id is not None else None, dlc=dlc,
                             data=payload.hex(), socket_frame=raw.hex(), **details))
    return can_id

def latch(directory, exception, power_off):
    record = getattr(exception,"record",{"reason": str(exception), "wall_ns": time.time_ns(),
                                         "mono_ns": time.monotonic_ns(),"can_id": None})
    root = Path(directory)
    (root/"guard_stop").touch()
    try:
        if (root/"motion_phase_entered").exists():
            power_off()
    finally:
        (root/"fixture_fault").write_text(json.dumps(record)+"\n")
