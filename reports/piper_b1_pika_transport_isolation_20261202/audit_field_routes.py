"""Compare host CAN submissions from a USB capture to a completed B1 execution trace."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import struct
import sys

from audit import capture_drop_count, command_window, gs_packet, packets


def compare(pair, session):
    trace = [json.loads(line) for line in (session / "pika.jsonl").read_bytes().splitlines()]
    assert trace[-1]["complete"] and trace[-1]["dropped_reads"] == 0
    real, mono = map(int, (pair / "timeline.txt").read_text().split()[:2])
    offset = real - mono
    start, end = trace[0]["mono_ns"] + offset, trace[-1]["mono_ns"] + offset
    stop = next(r["mono_ns"] for r in trace if r["event"] == "stop_requested") + offset
    expected = []
    for r in trace:
        if r["event"] == "arm_target_sent":
            cid = r["can_id"]
            base = (cid - 0x155) * 2
            assert 0 <= base <= 4
            expected.append((cid,tuple(r["joints_mdeg"][base:base+2])))
    seen, submissions, stop_events, complete = [], Counter(), {}, Counter()
    pending = {}
    for t, raw in packets(pair / "can-usb.pcap"):
        if t > end:
            break
        if t < start:
            continue
        urb = struct.unpack_from("<Q", raw)[0]
        if raw[10] == 2 and raw[8] == ord("C") and urb in pending:
            complete[struct.unpack_from("<i",raw,28)[0]] += 1
            pending.pop(urb)
        frame = gs_packet(raw)
        if raw[10] == 2 and raw[8] == ord("S"):
            assert frame is not None and urb not in pending
            echo, cid, data = frame
            submissions[f"0x{cid:03x}"] += 1
            pending[urb] = cid
            if 0x155 <= cid <= 0x157:
                seen.append((cid,struct.unpack(">ii",data)))
            if cid == 0x150 and data[0] == 1:
                stop_events["host_submit"] = round((t-stop)/1e6,3)
        elif frame and raw[10]==129 and raw[8]==ord("C"):
            echo, cid, data = frame
            if cid==0x150 and data[0]==1 and echo!=0xffffffff:
                stop_events["adapter_echo"] = round((t-stop)/1e6,3)
    assert seen == expected and not pending
    assert sum(submissions.values()) == complete[0] and len(complete)==1
    return dict(route=command_window(pair,session), can_submit_ids=dict(submissions),
                can_successful_usb_completions=complete[0], joint_messages_matched=len(seen),
                stop_relative_to_request_ms=stop_events,
                pika_usb_kernel_drops=capture_drop_count(pair/"usb.stderr",end),
                can_usb_kernel_drops=capture_drop_count(pair/"can-usb.stderr",end),
                can_drop_statistics_at=datetime.fromtimestamp((pair/"can-usb.stderr").stat().st_mtime,
                   timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"))


if __name__=="__main__":
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
