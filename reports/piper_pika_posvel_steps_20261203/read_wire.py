"""Compare motor feedback segments with the December 2 USB audit, from saved pcap only."""
import argparse
import bisect
import hashlib
import json
import struct
import sys
from pathlib import Path

reports = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(reports / "piper_b1_pika_root_cause_audit_20261202"))
from audit import DECODER, MOTOR, packets, segments
sys.path.insert(0, str(reports / "piper_b1_pika_speed_source_20261203"))
from passive_status import finger_offset


def width(angle):
    return 2 * (finger_offset(angle) - finger_offset(0))


def analyze(path):
    stream = bytearray()
    offsets, times, writes = [], [], []
    pending = {}
    for ns, p in packets(path):
        sig = p[8:11]
        if sig == b"C\x03\x82" and len(p) > 64:
            offsets.append(len(stream))
            times.append(ns)
            stream.extend(p[64:])
        elif sig == b"S\x03\x02":
            payload = p[64:]
            assert len(payload) == 7 and payload[-2:] == b"\r\n"
            w = dict(code=payload[0], value=struct.unpack_from("<f", payload, 1)[0], submit=ns)
            pending[p[:8]] = w
            writes.append(w)
        elif sig == b"C\x03\x02" and p[:8] in pending:
            w = pending.pop(p[:8])
            w["completion"] = ns
            assert struct.unpack_from("<i", p, 28)[0] == 0
    assert not pending
    def at(offset):
        return times[bisect.bisect_right(offsets, offset) - 1]
    rows = [(at(b), valid) for a,b,valid in segments(bytes(stream))]
    frames = []
    raw = stream.decode("ascii", errors="replace")
    for m in MOTOR.finditer(stream):
        try:
            j, end = DECODER.raw_decode(raw, m.start())
            v = j["motor"]
            if not all(k in v for k in ("Position","Speed","Current")):
                continue
            angle = v["Position"]
            frames.append((at(end-1), width(angle) if 0 <= angle <= 1.67 else None,
                           v["Speed"], j["motorstatus"]["Status"]))
        except (ValueError, KeyError):
            continue
    results = []
    for i, w in enumerate(writes):
        if w["code"] != 23:
            continue
        stop = writes[i+1]["submit"] if i+1 < len(writes) else times[-1]
        data = [f for f in frames if w["submit"] <= f[0] < stop]
        prior = [f for f in frames if f[0] < w["submit"] and f[1] is not None]
        widths = [f[1] for f in data if f[1] is not None]
        window = {}
        for clock in ("submit", "completion"):
            ref = w[clock]
            near = [((t-ref)/1e6, ok) for t, ok in rows if ref <= t <= ref+12_000_000]
            window[clock] = dict(n=len(near), incomplete=sum(not ok for _,ok in near),
                                 boundaries_ms=[round(t,3) for t,_ in near],
                                 incomplete_boundaries_ms=[round(t,3) for t,ok in near if not ok])
        goal = width(w["value"])
        results.append(dict(target_equiv_mm=round(goal,4), wall_ns=w["submit"],
                            out_complete_delay_ms=round((w["completion"]-w["submit"])/1e6,3),
                            windows=window, n_motor=len(data),
                            start_mm=round(prior[-1][1],4) if prior else None,
                            out_of_range_angle_samples=len(data)-len(widths),
                            final_before_next_write_mm=round(widths[-1],4) if widths else None,
                            width_range_mm=[round(fn(widths),4) for fn in (min,max)] if widths else None,
                            speed_range_rad_s=[fn(f[2] for f in data) for fn in (min,max)] if data else None))
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), codes=[w["code"] for w in writes],
                complete_segments=sum(ok for _,ok in rows), incomplete_segments=sum(not ok for _,ok in rows),
                positions=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pcap", type=Path)
    print(json.dumps(analyze(p.parse_args().pcap), indent=2))
