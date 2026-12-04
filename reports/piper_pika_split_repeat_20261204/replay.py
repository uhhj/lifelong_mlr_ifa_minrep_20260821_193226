"""Replay two completed guarded gripper trials from archived USB captures and ROS logs."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

reports = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(reports / "piper_pika_three_way_20261204"))
from compare import collect, motor_packet, ms, width
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("direct_usb_audit", reports / "piper_pika_direct_hardware_20261204" / "audit.py")
direct_usb = module_from_spec(spec)
spec.loader.exec_module(direct_usb)
inbound_boundaries, stamp = direct_usb.inbound_boundaries, direct_usb.stamp


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def read_run(folder):
    capture = folder / "wire.pcap"
    writes, frames, _ = collect(capture)
    boundaries = inbound_boundaries(capture)
    ros = records(folder / "live.jsonl")
    guard = records(folder / "guard.jsonl")
    position_indices = [i for i, w in enumerate(writes) if w.raw[0] == 0x17]
    commands = [r["target_mm"] for r in ros if r["event"] == "position_request"]
    assert [writes[i].raw for i in position_indices] == list(map(motor_packet, commands))
    assert all(w.raw == struct.pack("<Bff2s", 13, .2, .2, b"\r\n") for w in writes if w.raw[0] == 13)
    legs = []
    for i, command in zip(position_indices, commands):
        write = writes[i]
        after = [fields for t, fields in frames if write.t <= t < writes[i + 1].t]
        widths = [width(f["motor.Position"]) for f in after]
        segments = [ok for t, ok in boundaries if 0 <= t - write.completed <= 12_000_000]
        legs.append(dict(target_mm=command, submit=stamp(write.t), last_mm_before_next_write=round(widths[-1], 3),
                         reported_width_range_mm=[round(min(widths), 3), round(max(widths), 3)],
                         reported_speed_rad_s=[min(f["motor.Speed"] for f in after), max(f["motor.Speed"] for f in after)],
                         complete_reports=len(after), truncated_post12ms=segments.count(False), segments_post12ms=len(segments),
                         previous_speed_gap_ms=ms(write.t, writes[i-1].completed) if writes[i-1].raw[0] == 13 else None))
    axes = {}
    for phase in ("before", "after"):
        rows = json.loads((folder / f"axis_{phase}.json").read_bytes())
        assert len(rows) == 6 and all(a >= 10 and b >= 3 and speed == flags == 0 for a, b, speed, flags in rows)
        axes[phase] = rows
    final = json.loads((folder / "usb_after.json").read_bytes())["last"]
    assert final[1:] == [0, 24.2, "0x00"]
    tx_delta = int((folder / "can_tx_after").read_text()) - int((folder / "can_tx_before").read_text())
    assert tx_delta == 0 and "0 packets dropped by kernel" in (folder / "capture.log").read_text()
    trip = None
    zeros = [r for r in ros if r["event"] == "feedback" and r["mm"] == 0 and r["enabled"]]
    if zeros:
        zero, = zeros
        rows = [r for r in ros if r["event"] == "feedback"]
        i = rows.index(zero)
        off, = [w for w in writes if w.raw[0] == 10]
        raw_zero, = [(t, f) for t, f in frames if (0 < off.t - t < 50_000_000 and f["motor.Position"] == 0)]
        t_zero, f_zero = raw_zero
        valid_before = next(f for t, f in reversed(frames) if t < t_zero)
        t_after, valid_after = next((t, f) for t, f in frames if t > t_zero and f["motor.Position"] > 0)
        hold = next(r for r in guard if r["event"] == "strict_hold" and r["kind"] == "low_speed_position_jump")
        release = next(r for r in guard if r["event"] == "strict_hold_end" and r["wall_ns"] >= hold["wall_ns"])
        assert hold["wall_ns"] <= off.t < release["wall_ns"] and t_zero <= off.t < t_after
        assert not any(w.raw[0] == 23 and hold["wall_ns"] <= w.t <= release["wall_ns"] for w in writes)
        trip = dict(time=stamp(t_zero), ros_mm=[round(r["mm"], 3) for r in rows[i-1:i+2]],
                    raw_mm=[round(width(f["motor.Position"]), 3) for f in (valid_before, f_zero, valid_after)],
                    raw_speed_rad_s=f_zero["motor.Speed"], raw_current_field=f_zero["motor.Current"],
                    raw_zero_to_disable_ms=ms(off.t, t_zero), raw_zero_to_next_good_ms=ms(t_after, t_zero),
                    guard_recheck_ms=round(release["ms"], 3), position_writes_during_hold=0)
    return dict(
        capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(), commands=[w.raw.hex() for w in writes],
        legs=legs, ready_mm=next(r["mm"] for r in ros if r["event"] == "start_confirmed"),
        settled=[[r["target_mm"], round(r["mm"], 3)] for r in ros if r["event"] == "target_settled"],
        silent_wait_ms=[round(r["age_ms"], 2) for r in ros if r["event"] == "silent_target"],
        recovery_attempts=sum(r["event"] == "one_recovery" for r in ros), trip=trip,
        runner_outcome=ros[-1]["outcome"], exit_code=int((folder / "host.exit").read_text()),
        six_axis_checks=axes, can_tx_delta=tx_delta, restored_stop_ifindex=int((folder / "restored_ifindex").read_text()),
        final_gripper=dict(width_mm=round(width(final[0]), 3), speed_rad_s=final[1], volts=final[2], status=final[3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Archive with gap/ and recover/ subdirectories")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {key: read_run(args.root / key) for key in ("gap", "recover")}
    gap, endurance = result.values()
    assert len(gap["silent_wait_ms"]) == 5 and not gap["settled"]
    assert all(l["reported_speed_rad_s"] == [0, 0] and l["reported_width_range_mm"] == [75.245, 75.245] for l in gap["legs"])
    assert [t for t, _ in endurance["settled"]] == [66, 35] and endurance["runner_outcome"] == "aborted"
    data = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_bytes(data.encode())
    else:
        print(data, end="")
