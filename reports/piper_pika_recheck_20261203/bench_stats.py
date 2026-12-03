"""Summarize one guarded step trial from a usbmon capture and its timestamped log."""
import argparse
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone, timedelta

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"piper_pika_posvel_steps_20261203"))
from read_wire import analyze, width
from audit import DECODER, MOTOR, packets, segments


def summarize(path):
    wire=analyze(path/"wire.pcap")
    rows=[json.loads(line) for line in (path/"live.jsonl").read_bytes().splitlines()]
    tx=[p["wall_ns"] for p in wire["positions"]]
    requested=[r["target_mm"] for r in rows if r["event"]=="position_request"]
    settled=[r for r in rows if r["event"]=="target_settled"]
    cfg=json.loads((path/"sequence.json").read_bytes())
    assert requested==cfg["goals_mm"][:len(requested)]
    assert [r["target_mm"] for r in settled]==requested[:len(settled)]
    assert len(requested)-1<=len(tx)<=len(requested)
    for p,req in zip(wire["positions"],requested):
        assert abs(p["target_equiv_mm"]-req)<.025
    hold=None
    holds=[]
    frozen_codes=Counter()
    bad=Counter(r["kind"] for r in rows if r["event"]=="bad_motor_report")
    for row in rows:
        event=row["event"]
        if event=="strict_hold":
            assert hold is None
            hold=row
        elif event=="strict_hold_end":
            assert hold is not None
            holds.append(dict(begin_ns=hold["wall_ns"],end_ns=row["wall_ns"],
                              recovered=row["recovered"],ms=round(row["ms"],3),
                              kind=hold["kind"]))
            hold=None
        elif event=="strict_withheld":
            frozen_codes[str(row["opcode"])]+=1
    if hold:
        holds.append(dict(begin_ns=hold["wall_ns"],end_ns=rows[-1]["wall_ns"],recovered=False,
                          ms=None,kind=hold["kind"]))
    held_tx=sum(h["begin_ns"]<=t<h["end_ns"] for h in holds for t in tx)
    assert not held_tx
    src=path/"wire.pcap"
    buf=bytearray();offsets=[];times=[];out={};stamps=[];ops=[]
    for ns,p in packets(src):
        if p[8:11]==b"C\x03\x82" and len(p)>64:
            offsets.append(len(buf));times.append(ns);buf.extend(p[64:])
        elif p[8:11]==b"S\x03\x02":
            ops.append((ns,p[64]))
            if p[64]==23:
                out[p[:8]]=ns
        elif p[8:11]==b"C\x03\x02" and p[:8] in out:
            out.pop(p[:8]);stamps.append(ns)
    assert not out and len(stamps)==len(tx)
    enable_ns=next(ns for ns,op in ops if op==11)
    disable_ns=next(ns for ns,op in ops if op==10)
    phase_bad={k:Counter() for k in ("before_enable","enabled","after_disable")}
    for r in rows:
        if r["event"]=="bad_motor_report":
            key="before_enable" if r["wall_ns"]<enable_ns else "enabled" if r["wall_ns"]<disable_ns else "after_disable"
            phase_bad[key][r["kind"]]+=1
    usb_at_stop=[]
    raw=buf.decode("ascii",errors="replace")
    for m in MOTOR.finditer(buf):
        marker_ns=times[bisect.bisect_right(offsets,m.start())-1]
        if abs(marker_ns-disable_ns)>50_000_000:continue
        try:
            obj,end=DECODER.raw_decode(raw,m.start())
            mot=obj["motor"]
            frame_ns=times[bisect.bisect_right(offsets,end-1)-1]
            angle=mot["Position"]
            if -28_000_000<=frame_ns-disable_ns<=32_000_000:
                usb_at_stop.append(dict(ms_from_disable=round((frame_ns-disable_ns)/1e6,3),angle_rad=angle,
                                        width_mm=round(width(angle),5) if 0<=angle<=1.67 else None,
                                        speed_rad_s=mot["Speed"],current_raw=mot["Current"]))
        except (KeyError,ValueError):
            continue
    near=Counter()
    for a,b,valid in segments(bytes(buf)):
        ns=times[bisect.bisect_right(offsets,b)-1]
        j=bisect.bisect_right(stamps,ns)-1
        if j<0 or ns-stamps[j]>12_000_000:continue
        if valid:near["complete"]+=1;continue
        try:
            obj=json.loads(bytes(buf[a:b]).strip())
        except (UnicodeError,ValueError):
            near["truncated_or_syntax_error"]+=1
        else:
            near["misspelled_Position" if "PPosition" in obj.get("motor",{}) else "other_missing_field"]+=1
    peaks=[abs(x) for p in wire["positions"] for x in (p["speed_range_rad_s"] or [])]
    motions=[(p["start_mm"],r["target_mm"]) for p,r in zip(wire["positions"],settled)]
    cycles=sum(1 for i in range(1,len(settled)) if settled[i-1]["target_mm"]==66 and settled[i]["target_mm"]==35)
    last_result=next(r for r in rows if r["event"]=="result")
    reason=next((r["reason"] for r in rows if r["event"]=="strict_stop"),last_result.get("reason"))
    stop_row=next((r for r in rows if r["event"]=="strict_stop"),None)
    extra=[]
    if stop_row:
        extra=[{k:v for k,v in r.items() if k in ("event","mm","velocity","status","voltage","reason","kind","detail","current","wall_ns")}
               for r in rows if stop_row["wall_ns"]-22e6<=r["wall_ns"]<=stop_row["wall_ns"]+22e6]
    return dict(time_beijing=datetime.fromtimestamp(tx[0]/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
                cycles=cycles,planned=20,settled=len(settled),actual_position_writes=len(tx),
                reached_targets_mm=[r["target_mm"] for r in settled],usb_opcodes=dict(Counter(wire["codes"])),
                history_open_passed=any(abs(a-52.7)<1 and b==60 for a,b in motions),
                history_close_passed=any(abs(a-59)<1 and b==40 for a,b in motions),
                max_settled_error_mm=round(max((abs(r["mm"]-r["target_mm"]) for r in settled),default=0),4),
                peak_abs_speed_rad_s=max(peaks,default=None),bad_report_counts=bad,holds=len(holds),
                recovered_holds=sum(h["recovered"] for h in holds),
                max_recovered_ms=max((h["ms"] for h in holds if h["recovered"]),default=None),
                bad_reports_by_phase=phase_bad,usb_feedback_near_stop=usb_at_stop,
                final_target_to_first_disable_ms=round((disable_ns-tx[-1])/1e6,3),
                withheld_requests=frozen_codes,actual_position_writes_in_holds=held_tx,
                within12ms=near,within12ms_total=sum(near.values()),within12ms_incomplete=sum(near.values())-near["complete"],
                stop_reason=reason,stop_window=extra,outcome=last_result["outcome"],
                disabled_confirmed=any(r["event"]=="disabled_confirmed" for r in rows),
                axes_after=json.loads((path/"axis_after.json").read_bytes()),
                usb_after=json.loads((path/"usb_after.json").read_bytes()),
                can_tx=[int((path/("can_tx_"+k)).read_text()) for k in ("before","after")],
                stop_binding=int((path/"restored_ifindex").read_text()),source_sha256=wire["sha256"],
                live_sha256=hashlib.sha256((path/"live.jsonl").read_bytes()).hexdigest(),
                capture_counts=(path/"capture.log").read_text().splitlines()[-3:])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    print(json.dumps(summarize(p.parse_args().directory),indent=2))
