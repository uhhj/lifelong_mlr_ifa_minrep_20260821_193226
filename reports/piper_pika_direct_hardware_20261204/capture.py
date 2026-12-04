"""Capture passive Pika serial feedback while an operator positions the disabled gripper."""
import argparse
import json
import os
from pathlib import Path
import select
import sys
import termios
import time

def capture(output, decoder, duration):
    sys.path.insert(0, str(decoder))
    from strict_transport import BadFrame, motor_events, width
    device = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
    fd = os.open(device, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        if attrs[4] != termios.B460800 or attrs[3] & (termios.ICANON | termios.ECHO):
            raise RuntimeError("Unexpected serial configuration")
        with (output / "raw.bin").open("xb") as wire, (output / "rx.jsonl").open("x") as records:
            buf = bytearray()
            end = time.monotonic() + duration
            last_flush = time.monotonic()
            while time.monotonic() < end and not (output / "finish").exists():
                if not select.select([fd], [], [], .05)[0]:
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    raise RuntimeError("Serial input ended")
                now = time.time_ns()
                wire.write(chunk)
                buf.extend(chunk)
                for report in motor_events(buf):
                    if isinstance(report, BadFrame):
                        row = {"ns": now, "bad": report.kind}
                    else:
                        m, s = report["motor"], report["motorstatus"]
                        row = {"ns": now, "rad": m["Position"], "mm": round(width(m["Position"]), 5),
                               "speed": m["Speed"], "state": s["Status"], "v": s["Voltage"]}
                    records.write(json.dumps(row, separators=(",", ":")) + "\n")
                if time.monotonic() - last_flush >= .1:
                    records.flush()
                    wire.flush()
                    last_flush = time.monotonic()
    finally:
        os.close(fd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    capture(args.output, args.decoder, args.seconds)
