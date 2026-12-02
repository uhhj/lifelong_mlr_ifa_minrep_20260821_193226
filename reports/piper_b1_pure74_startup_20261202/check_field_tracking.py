"""Compare a closed field trace with the goals replayed through an in-memory serial transport."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import socket
import struct
import sys


def offline(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise RuntimeError("Hardware access during offline analysis")
    if event == "open" and isinstance(args[0], str) and args[0].startswith(("/dev/tty", "/dev/video", "/dev/serial", "/dev/bus/usb")):
        raise RuntimeError("Hardware access during offline analysis")


sys.addaudithook(offline)
log, station, receipt, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(station))
from manual_sdk import ObservedGripper
from pika.serial_comm import SerialComm
from pika.gripper import CommandType
from pika_limits import PIKA_MAX_WIDTH_MM, PIKA_TRACKING_LIMIT_MM


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


run = rows(log)
assert run[-1]["event"] == "end"
trace = rows(log.with_suffix("") / "pika.jsonl")
start = next(r for r in run if r["event"] == "start")
stop = next(r for r in trace if r["event"] == "stop_requested")
installed = json.loads(receipt.read_bytes())
for file, digest in installed["installed_hashes"].items():
    assert hashlib.sha256((station / file).read_bytes()).hexdigest() == digest
goals = [r for r in trace if r["event"] == "pika_target_write_end"]
dispatch = [r for r in run if r.get("mode") == "execute" and r.get("pika_write_sent")]
assert all(r["outcome"] == "sent" for r in goals)
assert [(r["prediction_ns"], r["goal_mm"]) for r in goals] == [(r["stamp"], r["sent"][6]) for r in dispatch]
logging.getLogger("pika.gripper").setLevel(logging.WARNING)
transport = object.__new__(SerialComm)
packets = []
transport.send_data = lambda data: packets.append(bytes(data)) is None
usb = object.__new__(ObservedGripper)
usb.is_connected, usb.serial_comm = True, transport
for r in goals:
    assert usb.set_gripper_distance(r["goal_mm"])
assert len(packets) == len(goals)
assert all(len(p) == 7 and p[0] == CommandType.POSITION_CTRL and p[-2:] == b"\r\n" for p in packets)
angles = [struct.unpack("<f", p[1:5])[0] for p in packets]
width = lambda a: 2 * (usb.get_distance(a) - usb.get_distance(0))
roundtrip_error = max(abs(width(a) - r["goal_mm"]) for a, r in zip(angles, goals))
assert roundtrip_error < 0.021

frames = [f for r in trace if r["event"] == "pika_usb_read" for f in r["frames"]]
bounds = next(r["bounds_mm"] for r in run if r["event"] == "pika_stop_trace")
last_goal = goals[-1]["goal_mm"]
assert bounds == [max(0, last_goal - PIKA_TRACKING_LIMIT_MM), min(PIKA_MAX_WIDTH_MM, last_goal + PIKA_TRACKING_LIMIT_MM)]
breach = next(f for f in frames if goals[-1]["mono_ns"] <= f["rx_ns"] <= stop["mono_ns"] and f["width_mm"] > bounds[1])
relative_ms = lambda ns: round((ns - stop["mono_ns"]) / 1e6, 3)
near_stop = []
for f in frames:
    dt = relative_ms(f["rx_ns"])
    if -48 <= dt <= 35:
        motor = json.loads(base64.b64decode(f["raw_b64"]))["motor"]
        assert abs(width(motor["Position"]) - f["width_mm"]) < .001
        near_stop.append(dict(ms_from_stop=dt, width_mm=round(f["width_mm"], 3), speed_rad_s=motor["Speed"],
                              current_ma=f["current_ma"], voltage_v=f["voltage_v"], status=f["status"]))
hz = timezone(timedelta(hours=8))
wall = lambda t: datetime.fromtimestamp((run[0]["wall_ns"] + t - run[0]["mono_ns"]) / 1e9, hz).isoformat(timespec="milliseconds")
assert trace[-1]["complete"] and trace[-1]["dropped_reads"] == 0
result = dict(start=wall(start["mono_ns"]), stop=wall(stop["mono_ns"]), installed=installed["installed_at"],
              result=run[-1]["detail"], checkpoint=run[0]["policy"]["sha256"], total_pika_targets=len(goals),
              total_arm_position_frames=sum(r["event"] == "arm_target_sent" for r in trace), total_pika_frames=len(frames),
              complete_trace=True, min_target_mm=min(r["goal_mm"] for r in goals), max_target_mm=max(r["goal_mm"] for r in goals),
              last_goal_mm=last_goal, last_goal_offset_ms=relative_ms(goals[-1]["mono_ns"]), bounds_mm=bounds,
              breach_width_mm=breach["width_mm"], breach_offset_ms=relative_ms(breach["rx_ns"]),
              breach_excess_over_goal_mm=breach["width_mm"] - last_goal, review_count=sum(r["event"] == "pika_review_start" for r in trace),
              last_goals_mm=[round(r["goal_mm"], 3) for r in goals[-6:]], feedback_near_stop=near_stop,
              last_encoded_angle_rad=angles[-1], sdk_roundtrip_max_width_error_mm=roundtrip_error,
              arm_stop_ack=stop["arm_ack"], pika_disabled=stop["pika_disabled"])
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
