"""Recompute replacement-gripper results offline from the local bench capture."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

FRAME = re.compile(rb'\{\s*"motor"\s*:\s*\{[^{}]*\}\s*,\s*"motorstatus"\s*:\s*\{[^{}]*\}\s*\}')

def sdk_width(rad):
    def distance(q):
        a = math.radians(180 - 43.99) - q
        h = .0325 * math.sin(a)
        return 1000 * (math.sqrt(.058 ** 2 - (h - .01456) ** 2) + .0325 * math.cos(a))
    return 2 * (distance(rad) - distance(0))

def read_motor(raw):
    rows = []
    for packet in FRAME.finditer(raw):
        obj = json.loads(packet.group())
        m, s = obj["motor"], obj["motorstatus"]
        rows.append(dict(width=sdk_width(m["Position"]), current=m["Current"], speed=m["Speed"],
                         voltage=s["Voltage"], status=int(s["Status"], 16)))
    return rows

def limits(rows, key):
    values = [row[key] for row in rows]
    return [round(min(values), 3), round(max(values), 3)]

def audit(root):
    run = root / "low_rate_trial"
    events = [json.loads(line) for line in (run / "trace.jsonl").read_bytes().splitlines()]
    baseline = (root / "stream.bin").read_bytes()
    identity = {field: sorted({s.decode() for s in re.findall(b'"' + field.encode() + rb'"\s*:\s*"([^"]+)"', baseline)})
                for field in ("Product", "Version")}
    result = dict(reported_device=identity, captures={})
    capture_rows = {}
    for name, path in [("baseline", root/"stream.bin"), ("test", run/"raw.bin"), ("after_stop", run/"post_stop.bin")]:
        raw = path.read_bytes()
        rows = read_motor(raw)
        capture_rows[name] = rows
        result["captures"][name] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
            complete_motor_frames=len(rows), width_mm=limits(rows,"width"), current_ma=limits(rows,"current"),
            speed_rad_s=limits(rows,"speed"), voltage_v=limits(rows,"voltage"),
            status_frames=dict(Counter(r["status"] for r in rows)))
    rx = [e for e in events if e["kind"] == "rx"]
    assert len(rx) == len(capture_rows["test"])
    for reported, raw_row in zip(rx, capture_rows["test"]):
        for key, value in raw_row.items():
            assert math.isclose(reported[key], value, abs_tol=1e-8)
    writes = [e for e in events if e["kind"] == "write_return"]
    targets = [e for e in writes if e["op"] == "position"]
    assert [r["target"] for r in targets] == [52.59, 60.]
    def decoded(event):
        b = bytes.fromhex(event["hex"])
        assert len(b) == 7 and b[0] == 22 and b[-2:] == b"\r\n"
        angle = struct.unpack("<f", b[1:5])[0]
        return round(sdk_width(angle),5)
    first, second = targets
    base_time = second["t"]
    def ms(t):
        return round((t-base_time)*1000,3)
    close_rows = [row for row in rx if first["t"] < row["t"] < base_time]
    opening = [row for row in rx if row["t"] >= base_time]
    stop = next(e for e in events if e["kind"]=="stopped")
    disable = next(e for e in writes if e["op"]=="disable")
    confirmation = next(e for e in events if e["kind"]=="disable_confirmed")
    first_disabled = next(r for r in opening if r["t"]>disable["t"] and r["status"]==0)
    result.update(
        host_writes=[e["op"] for e in writes],
        trace_sha256=hashlib.sha256((run/"trace.jsonl").read_bytes()).hexdigest(),
        close=dict(request_mm=first["target"], host_bytes_decoded_mm=decoded(first),
                   start_mm=round(first["base"],3), frames=len(close_rows),
                   final_30_frame_median_mm=round(statistics.median(r["width"] for r in close_rows[-30:]),3)),
        opening=dict(request_mm=second["target"], host_bytes_decoded_mm=decoded(second),
                     start_mm=round(second["base"],3), position_write_spacing_ms=round((base_time-first["t"])*1000,3),
                     max_width_mm=round(max(r["width"] for r in opening),3),
                     protection_ms=ms(stop["t"]), protection_reason=stop["reason"],
                     disable_write_return_ms=ms(disable["t"]), first_disabled_status_ms=ms(first_disabled["t"]),
                     disable_confirmed_ms=ms(confirmation["t"]),
                     timeline_columns=["ms_since_host_write_return","width_mm","current_ma","speed_rad_s","voltage_v","status"],
                     timeline=[[ms(r["t"]),round(r["width"],3),r["current"],r["speed"],r["voltage"],r["status"]] for r in opening]),
        full_60_40_cycles=0, target_40_writes=sum(r["target"]==40 for r in targets))
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_dir",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_bytes((json.dumps(audit(args.capture_dir),indent=2,ensure_ascii=False)+"\n").encode("utf-8"))
