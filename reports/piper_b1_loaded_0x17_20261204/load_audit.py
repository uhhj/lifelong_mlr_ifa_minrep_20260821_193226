from bisect import bisect_left
from collections import Counter
from datetime import datetime, timezone, timedelta
import json, hashlib, sys
from pathlib import Path
def rr(p):return [json.loads(l) for l in p.open("rb")]
def main(root,reports,out):
    sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
    from compare import collect,motor_packet,width
    raw=root/"wire.pcap";w,frames,_=collect(raw)
    codes=Counter(o.raw[0] for o in w); positions=[o for o in w if o.raw[0]==23]
    events=rr(root/"live.jsonl");g=rr(root/"guard.jsonl")
    assert [o.raw for o in positions]==[motor_packet(e["target_mm"]) for e in events if e["event"]=="position_request"]
    stops=[e for e in g if e["event"]=="strict_stop"]
    off=next(o.t for o in w if o.raw[0]==10)
    keep=[(t,f) for t,f in frames if positions and positions[0].t<=t<=off and 0<=f["motor.Position"]<=1.67]
    hi=[(t,f) for t,f in keep if 1000<=abs(f["motor.Current"])<=10000]
    def sample(v,t0):
        t,f=v
        return dict(ms=round((t-t0)/1e6,3),width_mm=round(width(f["motor.Position"]),3),
          current=f["motor.Current"],velocity=f["motor.Speed"],volts=f["motorstatus.Voltage"],status=f["motorstatus.Status"])
    t0=hi[0][0] if hi else off
    ix=bisect_left([t for t,f in keep],t0)
    surrounding=[sample(x,t0) for x in keep[max(0,ix-15):ix+2]]
    after=[sample((t,f),t0) for t,f in frames if t0<t<t0+140_000_000 and 0<=f["motor.Position"]<=1.67]
    pos=positions[0].t if positions else off
    pre=[sample((t,f),pos) for t,f in keep]
    def valid(i):return abs(i["current"])<=10000
    holds=[]
    for j,e in enumerate(g):
        if e["event"]!="strict_hold":continue
        z=next((v for v in g[j+1:] if v["event"] in ("strict_stop","strict_hold_end","guard_end")),None)
        if z:holds.append(dict(recovered=z.get("recovered",False),positions=sum(e["wall_ns"]<=v.t<=z["wall_ns"] for v in positions)))
    def when(t):return datetime.fromtimestamp(t/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")
    sample_usb=json.loads((root/"usb_after.json").read_bytes())["last"]
    d=dict(capture_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),codes={hex(k):v for k,v in codes.items()},
        requests=[e["target_mm"] for e in events if e["event"]=="position_request"],cycles=sum(e["event"]=="block_release" for e in events),
        holds_completed=sum(e["event"]=="block_hold_pass" for e in events),first_current_trip=when(t0) if hi else None,
        off_ms=round((off-t0)/1e6,3),wire_to_trip_ms=round((t0-pos)/1e6,3),
        trip=stops,pretrip=surrounding,posttrip=after[:16],
        normal_peak_abs_before_off=max((abs(i["current"]) for i in pre if valid(i)),default=None),
        holds=len(holds),writes_while_held=sum(v["positions"] for v in holds),axes_before=json.loads((root/"axis_before.json").read_bytes()),
        axes_after=json.loads((root/"axis_after.json").read_bytes()),can_tx_delta=int((root/"can_tx_after").read_text())-int((root/"can_tx_before").read_text()),
        restored_ifindex=int((root/"restored_ifindex").read_text()),usb_after=dict(mm=round(width(sample_usb[0]),3),speed=sample_usb[1],volts=sample_usb[2],status=sample_usb[3]),
        host_exit=int((root/"host.exit").read_text()),last=events[-1],capture_stats=(root/"capture.log").read_text().splitlines()[-3:])
    (out/"load.json").write_text(json.dumps(d,indent=2))
    video=rr(root/"block_video.jsonl");wanted=[min(video,key=lambda s:abs(s[1]-i))[0] for i in (pos,pos+1_000_000_000,t0-200_000_000,t0,off+80_000_000)]
    print(json.dumps(dict(video_indices=wanted,images_ns=[video[i][1] for i in wanted],probe=t0)))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
