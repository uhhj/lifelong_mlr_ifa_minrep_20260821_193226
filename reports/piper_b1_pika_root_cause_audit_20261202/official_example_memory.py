"""Run the pinned vendor example with an in-memory serial endpoint and no device input."""
import argparse
import contextlib
import hashlib
import io
import json
import logging
import runpy
import struct
import sys
import types
from pathlib import Path
from unittest.mock import patch

def audit(source, captured_trace):
    writes = []
    flushes = []

    class MemoryPort:
        def __init__(self, **kwargs):
            self.is_open = True
            self.in_waiting = 0

        def write(self, data):
            writes.append(bytes(data))
            return len(data)

        def flush(self):
            flushes.append(len(writes))

        def close(self):
            self.is_open = False

    vendor = types.ModuleType("pika")
    vendor.__path__ = [str(source)]
    transport = types.ModuleType("serial")
    transport.Serial = MemoryPort
    transport.SerialException = OSError
    transport.EIGHTBITS = 8
    transport.PARITY_NONE = "N"
    transport.STOPBITS_ONE = 1
    expected_files = {
        "quick.py": "9ab8d75dd66e5eff404fedada09dcb1e55b9b6b67c77c4d95704f70d67e5af97",
        "gripper.py": "b2c66a0d9cd049226cce92d3ef6111cec40815f022ecb1fe06e6f9adad18720f",
        "serial_comm.py": "2a516fe9eb00289a45258103d87d5aba65a835428b792575501072127b6ba3e1",
    }
    for name, expected in expected_files.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected vendor source: {name}")
    example = source / "quick.py"
    with patch.dict(sys.modules, {"pika":vendor, "serial":transport}):
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(example), run_name="__main__")
        example_writes = writes.copy()
        example_flushes = len(flushes)
        from pika.gripper import Gripper
        encoder = Gripper("memory")
        encoder.is_connected = True
        encoder.serial_comm.serial = MemoryPort()
        encoder.serial_comm.is_connected = True
        encoded_widths = {}
        for target in range(40,71):
            before = len(writes)
            assert encoder.set_gripper_distance(target) and len(writes)==before+1
            payload = writes[-1]
            assert len(payload)==7 and payload[0]==22 and payload[-2:]==b"\r\n"
            angle = struct.unpack("<f",payload[1:5])[0]
            encoded_widths[target] = 2*(encoder.get_distance(angle)-encoder.get_distance(0))
        encoder.disconnect()
    planned = [40] + (list(range(41,71)) + list(range(69,39,-1))) * 20
    steps = [encoded_widths[b] - encoded_widths[a] for a,b in zip(planned,planned[1:])]
    assert all((b-a)*step>0 for a,b,step in zip(planned,planned[1:],steps))
    requests = [json.loads(line) for line in captured_trace.read_bytes().splitlines()]
    bench_packet, = [row["hex"] for row in requests if row["kind"]=="write_return" and row.get("target")==60]
    packets = [frame for frame in example_writes if frame[0] == 22]
    assert len(packets)==7 and all(len(p)==7 and p[-2:]==b"\r\n" for p in example_writes)
    assert packets[2].hex()==packets[4].hex()==bench_packet
    return dict(example_sha256=hashlib.sha256(example.read_bytes()).hexdigest(),
                operation_bytes=[f"0x{p[0]:02X}" for p in example_writes],
                position_args_rad=[struct.unpack("<f",p[1:5])[0] for p in packets],
                requested_mm=[0,30,60,90,60,30,0], flush_count=example_flushes,
                matching_60mm_hex=bench_packet, independent_position_reply=False,
                motor_feedback_supplied=False, physical_cycles=0,
                ramp_plan=dict(cycles=20, steps=len(steps), interval_ms_nominal=30,
                               min_abs_encoded_step_mm=round(min(map(abs,steps)),5),
                               max_abs_encoded_step_mm=round(max(map(abs,steps)),5),
                               wrong_sign=sum((b-a)*s<=0 for a,b,s in zip(planned,planned[1:],steps))))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("captured_trace",type=Path)
    args=p.parse_args()
    logging.disable(logging.CRITICAL)
    print(json.dumps(audit(args.source,args.captured_trace),indent=2))
