"""Recompute outcome and status from physical USB bytes and independent bench records."""
import argparse
from bisect import bisect_left
from collections import Counter
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import sys

def archive_records(path):
    return [json.loads(l) for l in path.read_bytes().splitlines() if l]

def check(root, reports):
    sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
    from compare import collect, motor_packet, ms, width
    capture=root/"wire.pcap"
    writes,frames,_=collect(capture)
    cmd=[w for w in writes if w.raw[0]==23]
    events=archive_records(root/"live.jsonl")
    guard=archive_records(root/"guard.jsonl")
    requests=[r["target_mm"] for r in events if r["event"]=="position_request"]
    assert [w.raw for w in cmd]==list(map(motor_packet, requests))
    codes=Counter(w.raw[0] for w in writes)
    assert codes[13]==codes[22]==codes[12]==0
    assert set(codes)<={15,11,23,10}
    attempts=[r for r in events if r['event']=='one_recovery']
    outcomes=[r for r in events if r['event']=='recovery_outcome']
    targets=[r for r in events if r["event"]=="target_settled"]
    completed_cycles=(len(targets)-int(bool(targets) and targets[0]["target_mm"]==66))//2
    stops=[r for r in guard if r["event"]=="strict_stop"]
    held=[]
    for i,r in enumerate(guard):
        if r["event"]!="strict_hold":continue
        end=next((e for e in guard[i+1:] if e["event"] in ("strict_stop","strict_hold_end","guard_end")),None)
        if end is None:continue
        held.append(dict(kind=r["kind"],end=end["event"],recovered=end.get("recovered",False),ms=ms(end["wall_ns"],r["wall_ns"]),
                         position_writes=sum(r["wall_ns"]<=w.t<=end["wall_ns"] for w in cmd)))
    usb=json.loads((root/"usb_after.json").read_bytes())
    axes=json.loads((root/"axis_after.json").read_bytes())
    before=json.loads((root/"axis_before.json").read_bytes())
    axes_ok=lambda a:len(a)==6 and all(u>=10 and v>=3 and s==f==0 for u,v,s,f in a)
    assert axes_ok(axes) and axes_ok(before)
    tx=int((root/"can_tx_after").read_text())-int((root/"can_tx_before").read_text())
    assert tx==0 and usb["last"][1:]==[0.,24.2,"0x00"]
    ack=[r for r in events if r["event"]=="disabled_confirmed"]
    times=[t for t,f in frames]
    legs=[]
    for req,w in zip(requests,cmd):
        i=writes.index(w)
        end=writes[i+1].t if i<len(writes)-1 else times[-1]
        start=width(frames[bisect_left(times,w.t)-1][1]["motor.Position"])
        rr=frames[bisect_left(times,w.t):bisect_left(times,end)]
        movement=next((t for t,f in rr if abs(width(f['motor.Position'])-start)>=1 and abs(f['motor.Speed'])>.001),None)
        legs.append(dict(target=req,start_mm=round(start,3),reports=len(rr),first_moving_1mm_ms=ms(movement,w.t) if movement else None))
    errs=[abs(r["mm"]-r["target_mm"]) for r in targets]
    final=events[-1]
    around_stop=None
    if stops:
        off=next(w for w in writes if w.raw[0]==10 and abs(w.t-stops[0]["wall_ns"])<25_000_000)
        near=[(t,f) for t,f in frames if 0<off.t-t<20_000_000 and not 0<=f["motor.Position"]<=1.67]
        if len(near)==1:
            ns,bad=near[0]
            pos=times.index(ns)
            def snap(j):
                t,f=frames[j];a=f["motor.Position"]
                return dict(ms=ms(t,ns),angle_rad=a,mm=round(width(a),3) if 0<=a<=1.67 else None,
                     speed=f["motor.Speed"],current_field=f["motor.Current"],volts=f["motorstatus.Voltage"],status=f["motorstatus.Status"])
            around_stop=dict(local_time=datetime.fromtimestamp(ns/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
                samples=[snap(j) for j in (pos-1,pos,pos+1)],bad_to_first_disable_ms=ms(off.t,ns))
    return dict(capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(),code_counts={hex(k):v for k,v in codes.items()},
                cycles_completed=max(0,completed_cycles),settled_targets=len(targets),max_settled_err_mm=round(max(errs),3) if errs else None,
                silent=[{k:r[k] for k in ("target_mm","at_mm","age_ms")} for r in events if r["event"]=="silent_target"],
                recoveries=len(attempts),recovery_results=[r["responded"] for r in outcomes],motion=legs,
                holds=held,positions_during_holds=sum(r["position_writes"] for r in held),
                trips=stops,stop_window=around_stop,runner_outcome=final,disable_acks=len(ack),axes_disabled=True,idx=int((root/"restored_ifindex").read_text()),
                can_tx_delta=tx,final_disabled=usb["last"][3],final_mm=round(width(usb["last"][0]),3),final_volts=usb["last"][2],
                host_exit=int((root/"host.exit").read_text()),capture_stats=(root/"capture.log").read_text().splitlines()[-3:])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path);p.add_argument("reports",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args(); a.output.write_bytes((json.dumps(check(a.archive,a.reports),indent=2)+"\n").encode())
