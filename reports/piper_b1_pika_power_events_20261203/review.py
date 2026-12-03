"""Count archived voltage observations and establish coverage at each alarm."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from itertools import groupby
import json
import mmap
from pathlib import Path
import struct


def local_time(ns):
    return datetime.fromtimestamp(ns / 1e9, timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def steps(rows, start):
    out = []
    for (voltage, status), group in groupby(rows, key=lambda r: (r[2], r[3])):
        samples = list(group)
        out.append(dict(v=voltage, status=hex(status), count=len(samples),
                        first_ms=round((samples[0][0]-start)*1000, 3),
                        last_ms=round((samples[-1][0]-start)*1000, 3),
                        width_mm=[round(min(r[1] for r in samples), 4), round(max(r[1] for r in samples), 4)]))
    return out


def pcap_extent(path):
    with path.open("rb") as fd, mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as data:
        # Only classic libpcap, microsecond-resolution, little-endian, from these captures.
        assert data[:4] == bytes.fromhex("d4c3b2a1")
        i = 24
        first = last = None
        while i + 16 <= len(data):
            secs, us, size, _ = struct.unpack_from("<IIII", data, i)
            last = secs * 1_000_000_000 + us * 1000
            if first is None:
                first = last
            i += 16 + size
        assert i == len(data)
        return (first, last) if first is not None else None


def audit(work):
    folder = work / "policy_runs"
    header = json.loads(next(folder.glob("20261127_202905*.jsonl")).open("rb").readline())
    wall_offset = header["wall_ns"] - header["mono_ns"]
    reports = {}
    low = []
    for source in sorted((folder / "manual_gripper").glob("sdk-*.json")):
        report = json.loads(source.read_bytes())
        reports[source] = report
        low.extend((source.name, r) for r in report.get("recent_feedback", []) if r[2] == 2.0)
    counts = Counter(n for n,_ in low)
    assert len(counts) == 2
    diagnostics = work.parent / "diagnostics"
    usb = [p for path in sorted((diagnostics / "pika_usb_evidence").glob("*/*.pcap"))
           if (p := pcap_extent(path))]
    can = []
    for path in diagnostics.glob("piper_passive_*/frames-*.bin"):
        if path.stat().st_size < 32:
            continue
        with path.open("rb") as fp:
            first = struct.unpack("<Q", fp.read(8))[0]
            fp.seek(-32, 2)
            last = struct.unpack("<Q", fp.read(8))[0]
        can.append((first, last))
    policy_spans = []
    for path in folder.glob("20261127_*.jsonl"):
        with path.open("rb") as fp:
            times = [r["mono_ns"] for line in fp if (r := json.loads(line)).get("mono_ns")]
        if times:
            policy_spans.append((min(times), max(times)))
    events = []
    for filename in counts:
        source = folder / "manual_gripper" / filename
        report = reports[source]
        start = next(r[0] for r in report["recent_feedback"] if r[2] == 2.0)
        wall = round(start*1e9) + wall_offset
        def window(rows):
            return [r for r in rows if abs(r[0]-start) <= 1]

        # Check other saved sessions too, to avoid truncating a window if a later
        # client retained separate observations of the same time.
        direct = {}
        callback = {}
        errors = set()
        reads = {}
        raw = {}
        for candidate in reports.values():
            direct.update({r[0]:r for r in window(candidate.get("recent_feedback", []))})
            callback.update({r[0]:r for r in window(candidate.get("sdk_callback_feedback", []))})
            errors.update(r[0] for r in window(candidate.get("usb_decode_errors", [])))
            reads.update({r[0]:r[1] for r in window(candidate.get("sdk_serial_reads", []))})
            raw_frames = candidate.get("last_completed_motion", {}).get("frames", []) + candidate.get("last_motion_frames", [])
            for f in raw_frames:
                if f.get("usb_frame") and abs(f["rx_ns"] / 1e9 - start) <= 1:
                    obj = json.loads(f["usb_frame"])
                    raw[f["rx_ns"]] = obj["motorstatus"]["Voltage"]
        ordered = [direct[t] for t in sorted(direct)]
        stop = report["disable_requested_ns"] / 1e9
        low_rows = [r for r in ordered if r[2] == 2.0]
        assert len(low_rows) == counts[filename]
        events.append(dict(
            archive=filename, sha256=sha256(source.read_bytes()).hexdigest(), first_low_time=local_time(wall),
            readings=steps(ordered, start), sdk_same_stream=steps([callback[t] for t in sorted(callback)], start),
            disable_request_ms=round((stop-start)*1000, 3),
            disable_confirmation_ms=round((report["disable_confirmed_ns"]/1e9-start)*1000, 3),
            low_observations_before_disable=sum(r[0] < stop for r in low_rows),
            available_raw_records=len(raw), last_retained_raw_ms=round((max(raw)/1e9-start)*1000, 3) if raw else None,
            available_raw_low_records=sum(v == 2.0 for v in raw.values()), decode_error_examples_in_window=len(errors),
            serial_reads_with_byte_counts=len(reads), serial_byte_count=sum(reads.values()),
            overlapping_usb_captures=sum(a<=wall+1e9 and b>=wall-1e9 for a,b in usb),
            overlapping_passive_can_segments=sum(a<=wall+1e9 and b>=wall-1e9 for a,b in can),
            overlapping_policy_sessions=sum(a <= (start+1)*1e9 and b >= (start-1)*1e9 for a,b in policy_spans),
            last_earlier_can_record=local_time(max(b for _,b in can if b<wall-1e9))))
    return dict(checked_manual_sessions=len(reports), events=events,
                nonempty_usb_captures_checked=len(usb), passive_can_segments_checked=len(can),
                policy_sessions_checked=len(policy_spans))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    print(json.dumps(audit(parser.parse_args().workspace), indent=2, allow_nan=False))
