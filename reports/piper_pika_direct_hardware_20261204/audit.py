"""Reconstruct the two physical attempts using the USB clock and the isolated ROS log."""
import argparse
import bisect
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_pika_three_way_20261204"))
from compare import LOCAL, MOTOR, DECODER, collect, motor_packet, ms, packets, width
from read_wire import segments

def stamp(ns):
    return datetime.fromtimestamp(ns / 1e9, LOCAL).isoformat(timespec="milliseconds")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inbound_boundaries(path):
    stream = bytearray()
    offsets, times = [], []
    for ns, packet in packets(path):
        if packet[8:11] == b"C\x03\x82" and len(packet) > 64:
            offsets.append(len(stream))
            times.append(ns)
            stream.extend(packet[64:])
    return [(times[bisect.bisect_right(offsets, end)-1], ok) for _, end, ok in segments(bytes(stream))]

def summarize_attempt(writes, frames, boundaries, idx, enable_idx):
    cmd = writes[idx]
    off = writes[idx + 1]
    on = writes[enable_idx]
    ack = next(t for t, f in frames if t >= on.t and f["motorstatus.Status"] == "0x40")
    rows = [(t, f) for t, f in frames if cmd.t <= t < off.t]
    start = width(next(f for t, f in reversed(frames) if t < cmd.t)["motor.Position"])
    signal = [(t, width(f["motor.Position"]), f["motor.Speed"]) for t, f in rows]
    first_mm = next((ms(t, cmd.t) for t, x, _ in signal if start-x >= 1), None)
    errors = [not ok for t, ok in boundaries if cmd.completed <= t <= cmd.completed+12_000_000]
    return dict(usb_submit_local=stamp(cmd.t), usb_data=cmd.raw.hex(), enabled_ack_to_position_ms=ms(cmd.t, ack),
                observation_ms=ms(off.t, cmd.t), complete_reports=len(rows),
                enabled_states=sorted({f["motorstatus.Status"] for _, f in rows}),
                volts=sorted({f["motorstatus.Voltage"] for _, f in rows}),
                min_mm=round(min(x for _, x, _ in signal), 4), max_mm=round(max(x for _, x, _ in signal), 4),
                final_mm=round(signal[-1][1], 4), first_1mm_inward_ms=first_mm,
                min_rad_s=min(s for _, _, s in signal), max_rad_s=max(s for _, _, s in signal),
                last_speed_rad_s=signal[-1][2], truncated_first_12ms=sum(errors), segments_first_12ms=len(errors))

def manual_status_window(path, good):
    raw = path.read_bytes()
    stream = raw.decode("ascii", errors="replace")
    frames = []
    for marker in MOTOR.finditer(raw):
        try:
            obj, _ = DECODER.raw_decode(stream, marker.start())
            frames.append(obj["motorstatus"])
        except (KeyError, ValueError):
            continue
    assert len(frames) == len(good)
    indices = [i for i, f in enumerate(frames) if f["Status"] != "0x00"]
    first, last = indices[0], indices[-1]
    assert indices == list(range(first, last+1))
    before, after, anomalous = frames[first-1], frames[last+1], frames[first]
    assert all(frames[i] == anomalous and good[i]["v"] == anomalous["Voltage"] for i in indices)
    assert before == after
    hi = struct.unpack("<II", struct.pack("<d", before["Voltage"]))[1]
    assert anomalous["DriverTemp"] == hi and anomalous["MotorTemp"] == before["DriverTemp"]
    assert int(anomalous["Status"],16) == before["MotorTemp"]
    return dict(first=stamp(good[first]["ns"]), last=stamp(good[last]["ns"]),
                span_ms=ms(good[last]["ns"],good[first]["ns"]), count=len(indices),
                before=before, during=anomalous, after=after, voltage_float64_high_word=hex(hi))

def run(archive):
    path = archive / "wire.pcap"
    writes, frames, _ = collect(path)
    assert [w.raw[0] for w in writes] == [15,11,13,23,10,11,23,10]
    assert writes[2].raw == struct.pack("<Bff2s", 13, .2, .2, b"\r\n")
    assert writes[3].raw == writes[6].raw == motor_packet(70.)
    bounds = inbound_boundaries(path)
    attempts = [summarize_attempt(writes, frames, bounds, i, e) for i, e in [(3,1),(6,5)]]
    events = [json.loads(line) for line in (archive/"live.jsonl").read_bytes().splitlines()]
    assert [r["target_mm"] for r in events if r["event"]=="position_request"] == [70.,70.]
    assert any(r.get("responded") is True for r in events if r["event"]=="retry_after_reenable")
    assert events[-1]["reason"] == "silent non-response disqualifies this run"
    manual = [json.loads(line) for line in (archive/"rx.jsonl").read_bytes().splitlines()]
    good = [r for r in manual if "mm" in r]
    for name in ("axis_before","axis_after"):
        assert all(a>=10 and b>=3 and speed==flags==0 for a,b,speed,flags in json.loads((archive/(name+".json")).read_text()))
    tx=[int((archive/("can_tx_"+s)).read_text()) for s in ("before","after")]
    assert tx[0]==tx[1]
    assert json.loads((archive/"usb_after.json").read_text())["last"][1:]==[0.0,24.2,"0x00"]
    assert attempts[0]["min_mm"]==attempts[0]["max_mm"] and attempts[1]["first_1mm_inward_ms"] is not None
    assert all(a["enabled_states"] == ["0x40"] for a in attempts)
    return dict(outcome="first target unresponsive; one recovery succeeded", endurance_cycles=0,
                manual=dict(start=stamp(good[0]["ns"]), end=stamp(good[-1]["ns"]), first_mm=good[0]["mm"],
                            last_mm=good[-1]["mm"], valid=len(good), bad=dict(Counter(r["bad"] for r in manual if "bad" in r)),
                            statuses=sorted({r["state"] for r in good}), raw_sha256=digest(archive/"raw.bin"),
                            anomalous_status=manual_status_window(archive/"raw.bin",good)),
                first=attempts[0], recovery=attempts[1], speed_to_pos_submit_us=(writes[3].t-writes[2].t)//1000,
                speed_completion_relative_to_first_pos_submit_us=(writes[2].completed-writes[3].t)//1000,
                physical_usb_out=[w.raw.hex() for w in writes], capture_counters=(archive/"capture.log").read_text().splitlines()[-3:],
                can_tx_difference=tx[1]-tx[0], restored_ifindex=int((archive/"restored_ifindex").read_text()),
                final_drive_status="0x00", drive_status_before="0x00", six_axes_disabled_before_and_after=True,
                pcap_sha256=digest(path), ros_events_sha256=digest(archive/"live.jsonl"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    report=json.dumps(run(args.archive), indent=2)+"\n"
    if args.output:
        args.output.write_bytes(report.encode())
    else:
        print(report,end="")
