"""Reconstruct three gripper incidents from closed files and archived system journal entries."""
import base64
import bisect
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


work, output = map(Path, sys.argv[1:])
diag = work.parent / "diagnostics"
wire = struct.Struct("<QQIBBH8s")
tz = timezone(timedelta(hours=8))


def clock(seconds):
    return datetime.fromtimestamp(seconds, tz).isoformat(timespec="milliseconds")


def can_interval(folder, start, end):
    counts = Counter()
    feedback = []
    for p in sorted(folder.glob("frames-*.bin")):
        with p.open("rb") as f:
            size = f.seek(0, 2) // wire.size
            def stamp(i):
                f.seek(wire.size * i + 8)
                return struct.unpack("<Q", f.read(8))[0]
            if not size or stamp(0) > end or stamp(size - 1) < start:
                continue
            lo, hi = 0, size
            while lo < hi:
                mid = (lo + hi) // 2
                if stamp(mid) < start:
                    lo = mid + 1
                else:
                    hi = mid
            f.seek(lo * wire.size)
            while len(buf := f.read(wire.size)) == wire.size:
                _, ns, cid, port, dlc, _, data = wire.unpack(buf)
                if ns > end:
                    break
                if port == 0 and dlc == 8:
                    counts[cid] += 1
                    if cid == 0x2a8:
                        feedback.append((ns, abs(int.from_bytes(data[:4], "big", signed=True)) / 1000))
    assert feedback[0][0] < start + 15_000_000 and feedback[-1][0] > end - 15_000_000
    return dict(all_eight_byte_frames=sum(counts.values()), gripper_command_frames=counts[0x159],
                gripper_feedback_frames=len(feedback), min_can_feedback_mm=min(v for _, v in feedback),
                max_can_feedback_mm=max(v for _, v in feedback),
                max_gripper_feedback_gap_ms=max(b[0]-a[0] for a,b in zip(feedback,feedback[1:]))/1e6)


def fixture():
    folder = next((diag / "pika_usb_evidence").glob("fixture_20261126_*"))
    log = json.loads((folder / "result.json").read_bytes())
    writes = (folder / "tty-write.log").read_text().splitlines()
    payloads = []
    for entry in writes:
        match = re.fullmatch(r'write\(\d+, "((?:\\x[\da-f]{2})+)", (\d+)\) = (\d+)', entry)
        assert match
        packet = bytes.fromhex(match[1].replace("\\x", ""))
        assert len(packet) == int(match[2]) == int(match[3])
        payloads.append(packet)
    transfers = log["transfers"]
    assert [p.hex() for p in payloads] == [r["payload_hex"] for r in transfers]
    assert [p[0] for p in payloads] == [ord("G"), 11, 22, 22, 22, 22, 22, 10]
    g = [r for r in log["events"] if r["event"] == "write"][-1]
    origin = transfers[-2]["end_ns"]
    assert transfers[-2] == g["transfer"]
    end = transfers[-1]["end_ns"]
    fb = [r for r in log["feedback"] if r[0] >= origin]
    enabled = [r for r in fb if r[2] == 64]
    disabled = next(r for r in fb if r[2] == 0)
    before_disable = [r for r in enabled if r[0] < transfers[-1]["start_ns"]]
    passive = next(diag.glob("piper_passive_20261126_*"))
    return dict(version=log["events"][0]["info"]["Version"], syscall_writes=len(writes),
                position_packets=sum(p[0]==22 for p in payloads), target_mm=g["requested"],
                target_rad=struct.unpack("<f", payloads[-2][1:5])[0], start_width_mm=g["before"],
                max_feedback_before_disable_request_mm=max(r[1] for r in before_disable),
                first_disabled_width_mm=disabled[1], final_command_to_disable_write_ms=(end-origin)/1e6,
                disable_write_to_disabled_feedback_ms=(disabled[0]-end)/1e6,
                current_range_before_disable_ma=[min(r[3] for r in before_disable),max(r[3] for r in before_disable)],
                syscall_trace_sha256=hashlib.sha256((folder/"tty-write.log").read_bytes()).hexdigest(),
                passive_can=can_interval(passive, origin-500_000_000, origin+800_000_000))


def manual():
    p = work / "policy_runs/manual_gripper"
    bad = json.loads((p/"sdk-1795782406700225426.json").read_bytes())
    good = json.loads((p/"sdk-1795782484181623436.json").read_bytes())
    goal = bad["goals"][-1]
    other = next(g for g in good["goals"] if g["target_mm"] == goal["target_mm"])
    logs = subprocess.check_output(["journalctl","--since","2026-11-27 20:25:30","--until","2026-11-27 20:29:10",
                                    "--no-pager","-o","json"],text=True).splitlines()
    events = []
    for line in logs:
        row = json.loads(line)
        msg = row.get("MESSAGE", "")
        if not isinstance(msg, str):
            continue
        link = re.search(r"COMMAND=/usr/sbin/ip link set dev can0 (down|up)(?:\s|$)", msg)
        angle = re.search(r"Gripper set to target distance 40\.0 mm, corresponding motor angle ([.\d]+) rad", msg)
        if link or angle:
            events.append((int(row["__REALTIME_TIMESTAMP"])/1e6,
                           link[1] if link else "position", None if link else float(angle[1])))
    def bracket(prefix):
        request = next(e for e in events if e[1]=="position" and clock(e[0])[11:16] == prefix)
        before = [e for e in events if e[0]<request[0] and e[1] in ("down","up")][-1]
        after = next(e for e in events if e[0]>request[0] and e[1] in ("down","up"))
        assert (before[1],after[1]) == ("down","up")
        return dict(can_down=clock(before[0]),command=clock(request[0]),sdk_angle=request[2],can_up=clock(after[0]))
    return dict(target_mm=goal["target_mm"], failed_start_mm=goal["start_mm"],
                failed_previous_target_gap_s=(goal["request_ns"]-bad["goals"][-2]["request_ns"])/1e9,
                failed_max_feedback_mm=max(r["width_mm"] for r in bad["last_motion_frames"]),
                successful_start_mm=other["start_mm"], successful_end_mm=other["observed_mm"],
                failed_request=bracket("20:27"), successful_request=bracket("20:28"))


def audit_feedback(path):
    trace = [json.loads(line) for line in path.read_bytes().splitlines()]
    stop = next(r["mono_ns"] for r in trace if r["event"] == "stop_requested")
    tx = [r for r in trace if r["event"] == "pika_target_write_end" and r["outcome"] == "sent"]
    reads = [r for r in trace if r["event"] == "pika_usb_read"]
    data = bytearray()
    ends, stamps = [], []
    for r in reads:
        data.extend(base64.b64decode(r["raw_b64"]))
        ends.append(len(data))
        stamps.append(r["mono_ns"])
    starts = [m.start() for m in re.finditer(rb'\{\s*"motor"\s*:\s*\{',data)]
    counts = Counter()
    decoder = json.JSONDecoder()
    for a,b in zip(starts, starts[1:]):
        lo,hi = [stamps[bisect.bisect_right(ends,i)] for i in (a,b)]
        if lo >= stop:
            continue
        try:
            row, _ = decoder.raw_decode(data[a:b].decode())
            valid = set(row["motor"]) == {"Current","Position","Speed"} and set(row["motorstatus"]) == {
                "Voltage","BusCurrent","Status","DriverTemp","MotorTemp"}
        except (ValueError, KeyError):
            valid = False
        counts["segments"] += 1
        near_write = any(abs(hi-r["mono_ns"]) <= 12_000_000 for r in tx)
        if near_write:
            counts["all_boundaries_within_12ms_of_write"] += 1
        if not valid:
            counts["incomplete"] += 1
            if near_write:
                counts["incomplete_boundary_within_12ms_of_write"] += 1
    return trace, reads, tx, stop, counts


root = work / "policy_runs"
field = next(root.glob("20261202_215921_*/pika.jsonl"))
trace, reads, tx, stop, counts = audit_feedback(field)
controls = Counter()
for p in sorted(root.glob("20261202_*/pika.jsonl")):
    if p >= field or p == field:
        continue
    _, _, goals, _, stats = audit_feedback(p)
    if not goals:
        controls.update(stats)
        controls["runs"] += 1
motor = []
for r in reads:
    for f in r["frames"]:
        if -50_000_000 < f["rx_ns"]-stop < 0:
            raw = json.loads(base64.b64decode(f["raw_b64"]))
            cmd = next(c for c in reversed(tx) if c["mono_ns"] <= f["rx_ns"])
            motor.append(dict(ms_before_stop=round((stop-f["rx_ns"])/1e6,3),
                              ms_since_last_write=round((f["rx_ns"]-cmd["mono_ns"])/1e6,3),
                              goal_mm=round(cmd["goal_mm"],3), measured_mm=round(f["width_mm"],3),
                              speed_rad_s=raw["motor"]["Speed"], current_ma=raw["motor"]["Current"],
                              motor_v=raw["motorstatus"]["Voltage"], drive_status=raw["motorstatus"]["Status"]))
assert len(tx)==78 and len(motor)>=7 and trace[-1]["complete"]
out = dict(fixture_nov26=fixture(),manual_nov27=manual(),field_dec2=dict(writes=len(tx),
           motor_samples=motor, input_stream_counts=dict(counts), earlier_no_position_write_runs=dict(controls),
           note="Adjacent motor-object starts delimit segments. The final unbounded segment is excluded; times are host receive times."))
output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
