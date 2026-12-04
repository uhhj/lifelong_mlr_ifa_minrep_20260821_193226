"""Independent USB and supervisor metrics for an absolute-target bench sequence."""
import argparse
import bisect
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
import struct
from pathlib import Path
from timing import packets,segments,width
from read_wire import DECODER


def metrics(path):
    events=[json.loads(x) for x in (path/"live.jsonl").read_bytes().splitlines()]
    cfg=json.loads((path/"sequence.json").read_bytes())
    req=[e["target_mm"] for e in events if e["event"]=="position_request"]
    arrivals=[e for e in events if e["event"]=="target_settled"]
    assert req==cfg["goals_mm"][:len(req)] and [e["target_mm"] for e in arrivals]==req[:len(arrivals)]
    wire=path/"wire.pcap"
    pending={}
    tx=[]
    buf=bytearray()
    offsets,times=[],[]
    for t,p in packets(wire):
        if p[8:11]==b"S\x03\x02":
            pending[p[:8]]=(t,p[64:])
        elif p[8:11]==b"C\x03\x02" and p[:8] in pending:
            submit,packet=pending.pop(p[:8])
            assert struct.unpack_from("<i",p,28)[0]==0
            tx.append((submit,t,packet))
        elif p[8:11]==b"C\x03\x82" and len(p)>64:
            offsets.append(len(buf));times.append(t);buf.extend(p[64:])
    assert not pending
    ops=Counter(f"0x{p[0]:02x}" for _,_,p in tx)
    assert set(ops)<={"0x0a","0x0b","0x0f","0x17"}
    def at(n):
        return times[bisect.bisect_right(offsets,n)-1]
    samples=[]
    forensic=[]
    markers=[]
    for a,b,ok in segments(bytes(buf)):
        raw=bytes(buf[a:b]).rstrip()
        markers.append((at(b),ok))
        if ok:
            o,used=DECODER.raw_decode(raw.decode("ascii",errors="replace"))
            m=o["motor"];s=o["motorstatus"]
            if 0<=m["Position"]<=1.67:
                end_ns=at(a+used-1)
                samples.append((end_ns,width(m["Position"]),m["Speed"],s["Status"]))
                forensic.append((end_ns,m["Position"],m["Speed"],m["Current"],s["Status"],s["Voltage"]))
    active_start=next(sub for sub,_,p in tx if p[0]==11)
    stop=next(sub for sub,_,p in tx if p[0]==10)
    stop_frames=[dict(ms_from_disable=round((t-stop)/1e6,3),angle_rad=rad,width_mm=round(width(rad),4),
                      speed_rad_s=speed,current_raw=current,status=status,voltage_v=voltage)
                 for t,rad,speed,current,status,voltage in forensic if abs(t-stop)<35_000_000]
    groups=[]; pp=[]
    for sub,done,p in tx:
        if p[0]!=23:continue
        pp.append((sub,done))
        if not groups or p!=groups[-1][0]:
            groups.append((p,[]))
        groups[-1][1].append((sub,done))
    assert len(req)-1<=len(groups)<=len(req)
    holds=[]
    for e in events:
        if e["event"]=="strict_hold":holds.append([e["wall_ns"],None])
        if e["event"]=="strict_hold_end":holds[-1][1]=e["wall_ns"]
    held_writes=sum(lo<=sub<(hi or events[-1]["wall_ns"]) for lo,hi in holds for sub,_ in pp)
    assert held_writes==0
    chunks=[]
    for i,(p,group) in enumerate(groups):
        first=group[0][0];end=groups[i+1][1][0][0] if i+1<len(groups) else stop
        target=width(struct.unpack_from("<f",p,1)[0])
        assert abs(target-req[i])<.025
        first_mm=next(v[1] for v in reversed(samples) if v[0]<first)
        direction=1 if target>first_mm else -1
        seg=[v for v in samples if first<=v[0]<end]
        onset=next((v[0] for v in seg if (v[1]-first_mm)*direction>=1),None)
        preceding=next((done for _,done in reversed(group) if onset is not None and done<=onset),None)
        chunks.append(dict(target=req[i],start_mm=round(first_mm,3),writes=len(group),
            width_range_mm=[round(f(x[1] for x in seg),4) for f in (min,max)] if seg else None,
            speed_range_rad_s=[f(x[2] for x in seg) for f in (min,max)] if seg else None,
            first_1mm_ms=round((onset-first)/1e6,3) if onset else None,
            first_1mm_after_latest_write_ms=round((onset-preceding)/1e6,3) if preceding else None,
            write_offsets_ms=[round((done-first)/1e6,3) for _,done in group]))
    near=[ok for _,done in pp for t,ok in markers if done<=t<=done+12_000_000]
    reached=[e["target_mm"] for e in arrivals]
    nr=sum(e["event"]=="no_motion_retry" for e in events)
    refresh=sum(e["event"]=="periodic_refresh" for e in events)
    assert len(pp)==len(groups)+nr+refresh
    bad=Counter(e["kind"] for e in events if e["event"]=="bad_motor_report" and active_start<=e["wall_ns"]<stop)
    reason=next((e["reason"] for e in events if e["event"]=="strict_stop"),None)
    outcome=next(e for e in events if e["event"]=="result")
    source=[wire,path/"live.jsonl"]
    return dict(start_beijing=datetime.fromtimestamp(active_start/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
        cycles=sum(a==66 and b==35 for a,b in zip(reached,reached[1:])),planned=cfg.get("cycles",20),
        outcome=outcome["outcome"],stop=reason or outcome.get("reason"),requested=len(req),reached=len(reached),
        actual_position_writes=len(pp),retries=nr,refreshes=refresh,ops=ops,
        max_settled_error_mm=round(max((abs(e["target_mm"]-e["mm"]) for e in arrivals),default=0),4),
        last_position_write_to_disable_ms=round((stop-pp[-1][1])/1e6,3),
        last_settled_log_to_disable_ms=round((stop-arrivals[-1]["wall_ns"])/1e6,3) if arrivals else None,
        incomplete_after_write_12ms=near.count(False),segments_after_write_12ms=len(near),
        active_bad=bad,epoch_segment_count=sum(active_start<=t<stop for t,ok in markers),
        zero_target_writes_in_review=held_writes==0,steps=chunks,stop_frames=stop_frames,
        disable_confirmed=any(e["event"]=="disabled_confirmed" for e in events),
        usb_after=json.loads((path/"usb_after.json").read_bytes()),axes_after=json.loads((path/"axis_after.json").read_bytes()),
        can_tx_delta=int((path/"can_tx_after").read_text())-int((path/"can_tx_before").read_text()),
        binding=int((path/"restored_ifindex").read_text()),
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source},
        capture=(path/"capture.log").read_text().splitlines()[-3:])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(metrics(parser.parse_args().directory),indent=2))
