"""Audit the recorded execution window. Reads existing files without opening devices."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import base64
import json
import math
from pathlib import Path
import re
import struct
import sys

pair, session = map(Path, sys.argv[1:])
tz = timezone(timedelta(hours=8))


def clock(ns):
    return datetime.fromtimestamp(ns / 1e9, tz).isoformat(timespec="milliseconds")


def width(rad):
    # Follow the SDK's full opening in mm, twice the per-finger linkage travel.
    def finger(angle):
        a = math.radians(180 - 43.99) - angle
        return 1000 * (math.sqrt(.058**2 - (.0325 * math.sin(a) - .01456)**2) + .0325 * math.cos(a))
    return 2 * (finger(rad) - finger(0))


with (session / "pika.jsonl").open() as fh:
    trace = [json.loads(line) for line in fh]
begin, end = trace[0]["mono_ns"], trace[-1]["mono_ns"]
assert trace[-1]["complete"] and trace[-1]["dropped_reads"] == 0
real, mono = map(int, (pair / "timeline.txt").read_text().splitlines()[0].split()[:2])
offset = real - mono
start_ns, last_ns = begin + offset, end + offset
stop = next(r for r in trace if r["event"] == "stop_requested")
goals = [r for r in trace if r["event"] == "pika_target_write_end" and r["outcome"] == "sent"]
out = []
pending = {}
submits_in_window = 0
rx_payloads = 0
usb_in = bytearray()
usb_after_window = False
with (pair / "pika.pcap").open("rb") as fh:
    header = fh.read(24)
    assert header[:4] == bytes.fromhex("d4c3b2a1") and struct.unpack_from("<I", header, 20)[0] == 220
    while len(record := fh.read(16)) == 16:
        sec, us, size, _ = struct.unpack("<IIII", record)
        t = sec * 10**9 + us * 1000
        packet = fh.read(size)
        if len(packet) != size:
            break
        if t < start_ns - 100_000_000:
            continue
        if t > last_ns + 500_000_000:
            usb_after_window = True
            break
        urb = struct.unpack_from("<Q", packet)[0]
        kind, ep = packet[8], packet[10]
        if kind == ord("S") and ep == 2:
            n = struct.unpack_from("<I", packet, 36)[0]
            data = packet[64:64+n]
            submits_in_window += 1
            assert len(data) == n == 7 and data[-2:] == b"\r\n"
            out.append(dict(t=t, command=data[0], value=struct.unpack_from("<f", data, 1)[0], status=None))
            pending[urb] = out[-1]
        elif kind == ord("C") and ep == 2 and urb in pending:
            pending.pop(urb)["status"] = struct.unpack_from("<i", packet, 28)[0]
        elif kind == ord("C") and ep == 130 and len(packet)>64:
            rx_payloads += 1
            if struct.unpack_from("<i",packet,28)[0] == 0:
                usb_in.extend(packet[64:])

cmds = [r for r in out if r["command"] == 0x16]
assert len(cmds) == len(goals) == 44 and not pending and all(r["status"] == 0 for r in out)
assert [r["command"] for r in out] == [11] + [22]*44 + [10]
assert out[0]["t"] < cmds[0]["t"] < cmds[-1]["t"] < stop["mono_ns"] + offset < out[-1]["t"]
timing = [(c["t"] - (g["mono_ns"] + offset))/1e6 for c,g in zip(cmds,goals)]
assert max(map(abs,timing)) < 20
devices = [width(c["value"]) for c in cmds]
goal_errors = [abs(w - g["goal_mm"]) for w,g in zip(devices,goals)]
assert max(goal_errors) <= .021
can = Counter()
can_after_window = False
with (pair / "can.log").open() as fh:
    for line in fh:
        m = re.match(r"\((\d+)\.(\d+)\)\s+can0\s+([0-9A-F]+)#",line)
        if not m:
            continue
        ns = int(m[1])*10**9 + int(m[2].ljust(9,"0"))
        if ns<start_ns: continue
        if ns>last_ns:
            can_after_window = True
            break
        can[m[3]] += 1
assert can_after_window and can["2A1"] and can["2A8"]
terminal=[]
terminal_seen_on_usb = []
for r in trace:
    if r["event"]=="pika_usb_read":
        for f in r["frames"]:
            dt = (f["rx_ns"]-stop["mono_ns"])/1e6
            if -55 <= dt < 20:
                raw=base64.b64decode(f["raw_b64"])
                obj=json.loads(raw)
                terminal_seen_on_usb.append(raw in usb_in)
                terminal.append(dict(milliseconds_from_stop=round(dt,3),mm=round(f["width_mm"],3),
                                     mA=obj["motor"]["Current"],rad_s=obj["motor"]["Speed"]))
assert terminal and rx_payloads>0 and all(terminal_seen_on_usb)
print(json.dumps(dict(
    run=session.name, start=clock(start_ns), stop=clock(stop["mono_ns"]+offset), end=clock(last_ns),
    outcome=stop["detail"], arm_stop_ack=stop["arm_ack"], pika_disabled_ack=stop["pika_disabled"],
    usb_down_submitted=submits_in_window, usb_down_completed_ok=sum(r["status"]==0 for r in out),
    usb_enable=1, usb_positions=len(cmds), usb_disable=1, usb_feedback_payloads=rx_payloads,
    sdk_sent=len(goals), last_sdk_mm=goals[-1]["goal_mm"],
    usb_target_range_mm=[round(min(devices),3),round(max(devices),3)], last_usb_mm=round(devices[-1],3),
    maximum_sdk_usb_difference_mm=round(max(goal_errors),4),
    usb_submit_minus_logged_write_end_ms=[round(min(timing),3),round(max(timing),3)],
    can_counts=dict(can), last_feedback=terminal, terminal_reports_found_in_usb_payloads=sum(terminal_seen_on_usb),
    application_trace_complete=trace[-1]["complete"],
    capture_covers_usb_stop=out[-1]["status"]==0, usb_packet_beyond_audit_window=usb_after_window
),indent=2,ensure_ascii=False))
