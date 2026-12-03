"""Summarize guarded USB runs, preserving the outcomes of aborted steps."""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from read_wire import analyze


def read_json(path):
    return json.loads(path.read_bytes())


def summarize(directory):
    wire = analyze(directory / "wire.pcap")
    log = [json.loads(line) for line in (directory / "live.jsonl").read_bytes().splitlines()]
    sent = [r for r in log if r["event"] == "position_request"]
    reached = [r for r in log if r["event"] == "target_settled"]
    assert len(wire["positions"]) == len(sent)
    prefix=[15,11]+[23]*len(sent)
    assert wire["codes"][:len(prefix)]==prefix
    assert wire["codes"][len(prefix):] and set(wire["codes"][len(prefix):])=={10}
    assert len(reached) <= len(sent)
    positions = []
    for i, (r, p) in enumerate(zip(sent, wire["positions"])):
        goal = r["target_mm"]
        assert abs(p["target_equiv_mm"]-goal) < .025
        settled = reached[i] if i<len(reached) else None
        assert settled is None or goal == settled["target_mm"]
        low,high = p["width_range_mm"]
        direction = 1 if goal>p["start_mm"] else -1
        positions.append(dict(request_mm=goal, start_mm=p["start_mm"], settled=settled is not None,
                              before_next_write_mm=p["final_before_next_write_mm"],
                              settling_ms=round((settled["wall_ns"]-p["wall_ns"])/1e6,2) if settled else None,
                              past_target_mm=round(max(0.,high-goal if direction==1 else goal-low),4),
                              speed_range_rad_s=p["speed_range_rad_s"], received_motor_objects=p["n_motor"],
                              out_of_range_angle_samples=p["out_of_range_angle_samples"],
                              near_out_complete=p["windows"]["completion"]))
    result = next(r for r in log if r["event"]=="result")
    after = read_json(directory / "usb_after.json") if (directory / "usb_after.json").stat().st_size else None
    return dict(start_beijing=datetime.fromtimestamp(sent[0]["wall_ns"]/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
                outcome=result["outcome"], reason=result.get("reason"), position_writes=len(sent),
                settled_targets=len(reached), codes=wire["codes"], wire_sha256=wire["sha256"],
                host_log_sha256=hashlib.sha256((directory/"live.jsonl").read_bytes()).hexdigest(),
                position_steps=positions, capture_summary=(directory/"capture.log").read_text().splitlines()[-3:],
                disabled_confirmed=any(r["event"]=="disabled_confirmed" for r in log),
                after=after, axis_before=read_json(directory/"axis_before.json"),
                axis_after=read_json(directory/"axis_after.json"),
                stop_binding_index=int((directory/"restored_ifindex").read_text()),
                can_tx_before_after=[int((directory/("can_tx_"+key)).read_text()) for key in ("before","after")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    print(json.dumps(summarize(p.parse_args().directory),indent=2))
