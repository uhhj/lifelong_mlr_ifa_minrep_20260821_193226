"""Recompute the isolated 75 mm Pika trial from the USB capture and host logs."""
import argparse
import bisect
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_pika_speed_source_20261203"))
from passive_status import DECODER, MOTOR, finger_offset, packets


def width(angle):
    return 2 * (finger_offset(angle) - finger_offset(0))


def analyze(directory):
    pcap = directory / "wire.pcap"
    stream = bytearray()
    end_offsets, arrivals, writes = [], [], []
    pending_writes = {}
    completed = []
    for ns, packet in packets(pcap):
        event = packet[8:11]
        if event == b"C\x03\x82" and len(packet) > 64:
            stream.extend(packet[64:])
            end_offsets.append(len(stream))
            arrivals.append(ns)
        elif event == b"S\x03\x02":
            writes.append((ns, packet[64:]))
            pending_writes[packet[:8]] = packet[64]
        elif event == b"C\x03\x02" and packet[:8] in pending_writes:
            completed.append((pending_writes.pop(packet[:8]), struct.unpack_from("<i", packet, 28)[0]))
    assert [b[0] for _, b in writes] == [15, 11, 23, 10]
    assert not pending_writes and completed == [(code, 0) for code in (15, 11, 23, 10)]
    target, disable = writes[2][0], writes[3][0]
    raw = stream.decode("ascii", errors="replace")
    frames = []
    bad_markers = []
    for m in MOTOR.finditer(stream):
        try:
            obj, end = DECODER.raw_decode(raw, m.start())
        except ValueError:
            bad_markers.append(m.start())
            continue
        ns = arrivals[bisect.bisect_left(end_offsets, end)]
        motor = obj["motor"]
        frames.append((ns, width(motor["Position"]), motor["Speed"], obj["motorstatus"]["Status"],
                       obj["motorstatus"]["Voltage"]))
    before = [f for f in frames if writes[1][0] <= f[0] < target]
    moving = [f for f in frames if target <= f[0] < disable]
    after = [f for f in frames if f[0] >= disable]
    assert before and moving and after
    init = before[-1][1]
    journal = [json.loads(l) for l in (directory / "live.jsonl").read_bytes().splitlines()]
    markers = {row["event"]: row for row in journal if row["event"] != "feedback"}
    assert markers["result"]["outcome"] == "settled"
    ms = lambda a, b: round((a - b) / 1e6, 3)
    first_disabled = next(f for f in after if f[3] == "0x00")
    first_inside = next(f for f in moving if abs(f[1]-75) <= 1)
    def stored(name):
        return json.loads((directory / name).read_bytes())
    axes = {name: stored("axis_"+name+".json") for name in ("before", "after")}
    assert all(len(v) == 6 and all(a[2:] == [0, 0] for a in v) for v in axes.values())
    return dict(
        position_time_beijing=datetime.fromtimestamp(target/1e9, timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
        physical_inward_trials=1, position_request_mm=75, requested_velocity_field=0,
        usb_writes=[dict(ms_from_target=ms(ns,target), hex=b.hex(" ")) for ns,b in writes],
        position_target_rad=struct.unpack("<f",writes[2][1][1:5])[0],
        position_target_equivalent_mm=round(width(struct.unpack("<f",writes[2][1][1:5])[0]),6),
        start_mm=round(init,6), final_feedback_mm=round(after[-1][1],6),
        feedback_range_target_to_disable_mm=[round(fun(f[1] for f in moving),6) for fun in (min,max)],
        speed_range_target_to_disable_rad_s=[fun(f[2] for f in moving) for fun in (min,max)],
        largest_adjacent_increase_target_to_disable_mm=round(max([0]+[b[1]-a[1] for a,b in zip(moving,moving[1:])]),6),
        motor_frames_from_target_before_disable=len(moving), voltage_range_v=[fun(f[4] for f in frames) for fun in (min,max)],
        first_within_1mm_ms=ms(first_inside[0],target), host_settled_ms=ms(markers["target_settled"]["wall_ns"],target),
        first_disabled_status_after_disable_ms=ms(first_disabled[0],disable),
        independent_disabled_usb_after=stored("usb_after.json"), axis_status=axes,
        can_tx_before_after=[int((directory / ("can_tx_"+key)).read_text()) for key in ("before","after")],
        restored_stop_binding_index=int((directory/"restored_ifindex").read_text()),
        host_and_controller_exit=[int((directory/name).read_text()) for name in ("host.exit","live.exit")],
        whole_capture_complete_motor_objects=len(frames), incomplete_motor_marker_count=len(bad_markers),
        tcpdump_statistics=(directory/"capture.log").read_text().splitlines()[-3:],
        evidence_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in
                         ("wire.pcap","live.jsonl","sim.jsonl","sim_reverse.jsonl")})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
