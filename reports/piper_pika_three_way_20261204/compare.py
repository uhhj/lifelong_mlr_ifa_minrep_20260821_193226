"""Compare archived Pika motor reports and every motor USB write on one host clock."""
import argparse
import bisect
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_pika_posvel_steps_20261203"))
from read_wire import DECODER, MOTOR, packets, width

LOCAL = timezone(timedelta(hours=8))
FIELDS = {
    "motor.Speed", "motor.Current", "motor.Position", "motorstatus.BusCurrent",
    "motorstatus.DriverTemp", "motorstatus.MotorTemp", "motorstatus.Status", "motorstatus.Voltage",
}


def ms(ns, origin):
    return round((ns - origin) / 1e6, 3)


def floats32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def motor_packet(mm):
    # Match ROS1 getDistance (sqrtf32), getAngle tolerance and float Gripper.distance.
    def side(angle):
        a = (180.0 - 43.99) / 180.0 * math.pi - angle
        h = 0.0325 * math.sin(a) - 0.01456
        return floats32(math.sqrt(floats32(0.058**2 - h*h))) + 0.0325 * math.cos(a)

    target = floats32(mm / 1000) / 2 + side(0)
    left, right = 0.0, math.pi
    for _ in range(1000):
        mid = (left + right) / 2
        value = side(mid)
        if abs(value - target) < 1e-6:
            return struct.pack("<Bf2s", 23, mid, b"\r\n")
        if value < target:
            left = mid
        else:
            right = mid
    raise ValueError("Goal did not converge")


@dataclass
class Write:
    t: int
    raw: bytes
    completed: int = 0


def collect(path):
    data = bytearray()
    offsets, times, writes = [], [], []
    pending = {}
    for t, p in packets(path):
        event = p[8:11]
        if event == b"C\x03\x82" and len(p) > 64:
            offsets.append(len(data))
            times.append(t)
            data.extend(p[64:])
        elif event == b"S\x03\x02":
            w = Write(t, p[64:])
            pending[p[:8]] = w
            writes.append(w)
        elif event == b"C\x03\x02":
            assert struct.unpack_from("<i", p, 28)[0] == 0
            pending.pop(p[:8]).completed = t
    assert not pending
    stream = data.decode("ascii", errors="replace")
    frames, variants = [], Counter()
    boundaries = [m.start() for m in MOTOR.finditer(data)]
    for a, b in zip(boundaries, boundaries[1:] + [len(data)]):
        try:
            obj, end = DECODER.raw_decode(stream, a)
        except ValueError:
            continue
        if end > b:
            continue
        flat = {f"{group}.{k}": v for group, fields in obj.items() if isinstance(fields, dict)
                for k, v in fields.items()}
        flat.update({k: v for k, v in obj.items() if not isinstance(v, dict)})
        variants[tuple(sorted(flat))] += 1
        if FIELDS <= flat.keys():
            frames.append((times[bisect.bisect_right(offsets, end-1)-1], flat))
    return writes, frames, [{"fields": list(k), "count": v} for k,v in variants.most_common()]


def ranges(rows):
    if not rows:
        return {}
    result = {}
    for key in sorted(set.union(*(set(fields) for _, fields in rows))):
        values = [fields[key] for _, fields in rows if key in fields]
        result[key] = ([min(values), max(values)] if all(isinstance(v, (int, float)) for v in values)
                       else sorted(set(values)))
    return result


def describe(frames, writes, idx, enabled_at):
    ref = writes[idx].t
    until = writes[idx+1].t
    before = [(t, f) for t, f in frames if ref - 50_000_000 <= t < ref]
    since_enable = [(t, f) for t, f in before if t >= enabled_at and f["motorstatus.Status"] == "0x40"]
    t0, last = before[-1]
    start = width(last["motor.Position"])
    after = [(t,f) for t,f in frames if ref <= t < until]
    first_move = next((t for t,f in after if abs(width(f["motor.Position"]) - start) >= 1), None)
    history = [w for w in writes[:idx] if w.raw[0] == 23]
    same = [w for w in history if w.raw == writes[idx].raw]
    return dict(ms_after_enable_feedback=ms(ref, enabled_at), last_feedback_age_ms=ms(ref,t0),
                last=last, width_mm=round(start,4), enabled_reports_pre50ms=len(since_enable),
                enabled_pre50ms=ranges(since_enable), n_until_next=len(after),
                after_until_next=ranges(after), first_1mm_ms=None if first_move is None else ms(first_move,ref),
                previous_goal_mm=round(width(struct.unpack_from("<f",history[-1].raw,1)[0]),3) if history else None,
                elapsed_since_last_equal_ms=ms(ref,same[-1].t) if same else None)


def run(directory, position_index):
    path = directory/"wire.pcap"
    writes, frames, schemas = collect(path)
    on = next(w for w in writes if w.raw[0] == 11)
    ack = next(t for t,f in frames if t >= on.t and f["motorstatus.Status"] == "0x40")
    positions = [i for i,w in enumerate(writes) if w.raw[0] == 23]
    first, focus = writes[positions[0]], writes[positions[position_index]]
    disable = next(w for w in writes if w.raw[0] == 10)
    records = list(map(json.loads,(directory/"live.jsonl").read_bytes().splitlines()))
    goals = [r["target_mm"] for r in records if r["event"] == "position_request"]
    assert goals
    predicted = [motor_packet(mm) for mm in goals]
    original = list(predicted)
    retry_count = 0
    for i in positions:
        if predicted and predicted[0] == writes[i].raw:
            predicted.pop(0)
        else:
            assert i > 0 and writes[i].raw == writes[i-1].raw
            retry_count += 1
    assert not predicted
    assert retry_count == sum(r["event"] == "no_motion_retry" for r in records)
    assert positions == list(range(2, 2+len(positions)))
    assert all(w.raw == bytes.fromhex("0a000000000d0a") for w in writes[positions[-1]+1:])
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                capture_counts=(directory/"capture.log").read_text().splitlines()[-3:],
                focus_time=datetime.fromtimestamp(focus.t/1e9, LOCAL).isoformat(timespec="milliseconds"),
                enable_ns=on.t, last_disable_ns=writes[-1].t,
                init_to_enable_ms=ms(on.t,writes[0].t), enable_to_first_status_ms=ms(ack,on.t),
                status_to_first_target_ms=ms(first.t,ack), enable_to_first_target_ms=ms(first.t,on.t),
                enable_to_focus_ms=ms(focus.t,on.t), focus_to_disable_ms=ms(disable.t,focus.t),
                last_disabled_before_enable=next(f for t,f in reversed(frames) if t < on.t and f["motorstatus.Status"]=="0x00"),
                first_enabled=next(f for t,f in frames if t == ack and f["motorstatus.Status"]=="0x40"),
                schemas=schemas, ros_request_count=len(original), source_match_count=len(original), retry_count=retry_count,
                out=[dict(ms_after_enable=ms(w.t,on.t), payload=w.raw.hex(), completion_ms=ms(w.completed,w.t)) for w in writes],
                focus=describe(frames,writes,positions[position_index],ack),
                target_index=position_index+1, positions=[
                    dict(goal_mm=round(width(struct.unpack_from("<f",writes[i].raw,1)[0]),2),
                         **describe(frames,writes,i,ack)) for i in positions])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("success","retry_stall","fourth_66","direct_reference"):
        ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    result={name:run(d,8 if name=="fourth_66" else 0) for name,d in vars(args).items()}
    assert result["fourth_66"]["positions"][8]["goal_mm"]==66
    assert all(v["out"][0]["payload"]=="0f0000803f0d0a" and v["out"][1]["payload"]=="0b000000000d0a"
               for v in result.values())
    direct_66 = result["direct_reference"]["out"][3]["payload"]
    assert all(result["fourth_66"]["out"][i]["payload"] == direct_66 for i in (4,6,8,10))
    # Last known prior disable; the USB captures are separate, not an overnight continuous recording.
    archive = args.fourth_66.parent
    other = []
    for path in archive.glob("*/wire.pcap"):
        other.extend((t, path.parent.name) for t, p in packets(path)
                     if p[8:11] == b"S\x03\x02" and p[64:] == bytes.fromhex("0a000000000d0a"))
    other.extend((v["last_disable_ns"], name) for name,v in result.items())
    for v in result.values():
        prior = [(t,name) for t,name in other if t < v["enable_ns"]]
        if prior:
            t,name = max(prior)
            v["previous_archived_disable"] = dict(session=name, gap_s=round((v["enable_ns"] - t)/1e9,3))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
