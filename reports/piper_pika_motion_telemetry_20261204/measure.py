"""Recompute bench outcomes using physical USB submissions, trusted samples and ROS requests."""
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def measure(trial, reports):
    sys.path.insert(0, str(reports/"piper_pika_three_way_20261204"))
    from compare import collect, motor_packet, width
    writes, frames, _ = collect(trial/"wire.pcap")
    codes = Counter(w.raw[0] for w in writes)
    assert set(codes) <= {10,11,15,23}
    events = rows(trial/"live.jsonl")
    guard = rows(trial/"guard.jsonl")
    actuations = [w for w in writes if w.raw[0]==23]
    requests = [e for e in events if e["event"]=="position_request"]
    if (trial/"accepted.jsonl").exists():
        accepted=[(r[0],r[1],r[3]) for r in rows(trial/"accepted.jsonl")]
    else:
        accepted=[(e["source_ns"],e["mm"],e["velocity"]) for e in events if e["event"]=="accepted_feedback"]
    sample_times = [x[0] for x in accepted]
    assert sample_times == sorted(sample_times)
    raw_times = [t for t,_ in frames]
    matches = []
    idx=0
    for i,e in enumerate(requests):
        end = requests[i+1]["wall_ns"]-5_000_000 if i+1<len(requests) else events[-1]["wall_ns"]
        w = actuations[idx] if idx<len(actuations) else None
        target = e["target_mm"]
        if w is None or w.raw!=motor_packet(target) or not e["wall_ns"]-5_000_000<=w.t<end:
            matches.append(dict(target=target,submitted=False))
            continue
        idx+=1
        k = bisect_left(sample_times,w.t)
        assert k>0
        start = accepted[k-1][1]
        until = next(v.t for v in writes if v.t>w.t and v.raw[0] in (10,23))
        direction = 1 if target>start else -1
        window = accepted[k:bisect_left(sample_times,until)]
        moved = next((row for row in window if direction*(row[1]-start)>=1),None)
        motion = moved[0] if moved else None
        if moved:
            # The stream parser can wait for the next USB fragment to delimit a report.
            # The final JSON byte may precede its delivery to the safety monitor.
            i0,i1=bisect_left(raw_times,max(w.t,motion-25_000_000)),bisect_left(raw_times,motion+1)
            assert any(0<=f["motor.Position"]<=1.67 and abs(width(f["motor.Position"])-moved[1])<1e-6
                       and f["motor.Speed"]==moved[2] for _,f in frames[i0:i1])
        matches.append(dict(target=target,submitted=True,start_mm=round(start,3),
                  first_toward_1mm_ms=round((motion-w.t)/1e6,3) if motion is not None else None,
                  peak_abs_speed_rad_s=max((abs(s) for _,_,s in window),default=None),
                  overshoot_mm=round(max([0.]+[direction*(mm-target) for _,mm,_ in window]),3)))
    assert idx==len(actuations)
    settled=[e for e in events if e["event"]=="target_settled"]
    goals=[e["target_mm"] for e in settled]
    offset=int(bool(goals) and goals[0]==66)
    assert goals[offset:]==([35,66]*20)[:len(goals)-offset]
    reasons=[e["reason"] for e in guard if e["event"]=="strict_stop"]
    holds=[]
    physical_reviews=[]
    for i,e in enumerate(guard):
        if e["event"]!="strict_hold":continue
        end=next((v for v in guard[i+1:] if v["event"] in ("strict_stop","strict_hold_end","guard_end")),None)
        assert end is not None
        holds.append((e["kind"],end["event"],round((end["wall_ns"]-e["wall_ns"])/1e6,3),
                      sum(e["wall_ns"]<=w.t<=end["wall_ns"] for w in actuations)))
        if e["kind"]=="physically_impossible_fields":
            prev=guard[i-1]
            assert prev["event"]=="bad_motor_report" and prev["kind"]==e["kind"]
            physical_reviews.append(dict(fields=prev["detail"], recovered=end.get("recovered",False),
                    duration_ms=holds[-1][2],position_writes=holds[-1][3]))
    off=[w.t for w in writes if w.raw[0]==10]
    assert off
    last=events[-1]; usb=json.loads((trial/"usb_after.json").read_bytes())
    axes=json.loads((trial/"axis_after.json").read_bytes())
    assert len(axes)==6 and all(n>=10 and m>=3 and v==s==0 for n,m,v,s in axes)
    position_errors=[abs(e["mm"]-e["target_mm"]) for e in settled]
    recovered_holds=[ms for _,end,ms,_ in holds if end=="strict_hold_end"]
    def local(t):return datetime.fromtimestamp(t/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")
    tx_paths=[trial/"can_tx_before",trial/"can_tx_after"]
    tx_delta=(int(tx_paths[1].read_text())-int(tx_paths[0].read_text())) if all(p.exists() for p in tx_paths) else None
    return dict(start_time=local(writes[0].t),last_disable_time=local(off[-1]),can_tx_delta=tx_delta,
                capture_sha256=hashlib.sha256((trial/"wire.pcap").read_bytes()).hexdigest(),
                capture_stats=(trial/"capture.log").read_text().splitlines()[-3:],
                usb_writes={hex(code):count for code,count in codes.items()},
                requests=len(requests),usb_positions=len(actuations),matches=matches,settled=len(settled),
                cycles=(len(goals)-offset)//2,max_settled_err_mm=round(max(position_errors),3) if position_errors else None,
                silent_targets=[e["target_mm"] for e in events if e["event"]=="silent_target"],
                recovery_attempts=sum(e["event"]=="one_recovery" for e in events),
                recovery_results=[e["responded"] for e in events if e["event"]=="recovery_outcome"],
                holds_by_kind=dict(Counter(kind for kind,_,_,_ in holds)),
                physical_reviews=physical_reviews,
                recovered_hold_count=len(recovered_holds),recovered_hold_range_ms=([min(recovered_holds),max(recovered_holds)] if recovered_holds else []),
                writes_during_holds=sum(n for _,_,_,n in holds),guard_trips=reasons,
                outcome=last["outcome"],runner_reason=last.get("reason"),final_grip_mm=round(width(usb["last"][0]),3),
                final_speed=usb["last"][1],final_volts=usb["last"][2],final_status=usb["last"][3],axes_disabled=True,
                restored_ifindex=int((trial/"restored_ifindex").read_text()))
if __name__=="__main__":
    data=measure(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_bytes((json.dumps(data,indent=2)+"\n").encode())
