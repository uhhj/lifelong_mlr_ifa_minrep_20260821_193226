"""Summarize a passive Pika CH340 bulk capture. Only reads archived files."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_pika_root_cause_audit_20261202"))
from audit import DECODER, MOTOR, packets


def finger_offset(angle):
    a = math.radians(180 - 43.99) - angle
    return 1000 * (math.sqrt(0.058**2 - (0.0325 * math.sin(a) - 0.01456)**2) + 0.0325 * math.cos(a))


def summarize(file):
    stream = bytearray()
    events = Counter()
    errors = Counter()
    stamps = []
    for stamp, packet in packets(file):
        stamps.append(stamp)
        signature = packet[8:11]
        if signature == b"C\x03\x82":
            stream.extend(packet[64:])
        if signature == b"S\x03\x02":
            events["bulk_out_submits"] += 1
        status = struct.unpack_from("<i", packet, 28)[0]
        if packet[8] == ord("C") and status:
            errors[status] += 1

    raw = stream.decode("ascii", errors="replace")
    fields = []
    markers = list(MOTOR.finditer(stream))
    for index, start in enumerate(markers):
        try:
            obj, _ = DECODER.raw_decode(raw, start.start())
        except ValueError:
            events["partial_at_end" if index == len(markers) - 1 else "bad_inside"] += 1
            continue
        fields.append((obj["motor"], obj["motorstatus"]))

    def span(values):
        return [round(v, 6) for v in (min(values), statistics.median(values), max(values))]

    def stamp_iso(ns):
        return datetime.fromtimestamp(ns / 1e9, timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")

    angles = [m["Position"] for m, _ in fields]
    return dict(time_beijing=[stamp_iso(stamps[0]), stamp_iso(stamps[-1])],
                capture_sha256=hashlib.sha256(file.read_bytes()).hexdigest(), usb_records=len(stamps),
                bulk_out_submits=events["bulk_out_submits"], completion_errors=dict(errors),
                motor_objects=len(fields), bad_inside=events["bad_inside"], partial_at_end=events["partial_at_end"],
                position_rad=span(angles), opening_mm=span([2 * (finger_offset(a) - finger_offset(0)) for a in angles]),
                speed_rad_s=span([m["Speed"] for m, _ in fields]), voltage_v=span([s["Voltage"] for _, s in fields]),
                driver_status=dict(Counter(s["Status"] for _, s in fields)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcap", type=Path)
    print(json.dumps(summarize(parser.parse_args().pcap), indent=2))
