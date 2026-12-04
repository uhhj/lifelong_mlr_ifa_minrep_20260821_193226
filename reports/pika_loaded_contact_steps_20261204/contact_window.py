"""Measure closing current and finger motion on both sides of the first OFF write."""
import json,sys
from pathlib import Path
source,reports,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect,width,ms
w,frames,_=collect(source/"wire.pcap")
goal=next(x for x in w if x.raw[0]==23)
off=next(x for x in w if x.t>goal.t and x.raw[0]==10)
end=next((x.t for x in w if x.t>off.t and x.raw[0] in (11,23)),off.t+1_000_000_000)
def usable(f):
    return 0<=f["motor.Position"]<=1.67 and abs(f["motor.Current"])<=10000 and f["motorstatus.Status"] in ("0x00","0x40")
data=[(t,f) for t,f in frames if goal.t<t<=end and usable(f)]
def view(t,f):
    return dict(from_off_ms=ms(t,off.t),mm=round(width(f["motor.Position"]),3),
                velocity=f["motor.Speed"],phase_mA=f["motor.Current"],status=f["motorstatus.Status"],
                bus_current=f["motorstatus.BusCurrent"])
before=[(t,f) for t,f in data if t < off.t]
after=[(t,f) for t,f in data if t>=off.t]
current=[view(t,f) for t,f in before if abs(f["motor.Current"])>=800]
sample=[view(t,f) for t,f in data if -60<ms(t,off.t)<160]
post_peak=max(after,key=lambda x: x[1]["motor.Speed"])
first_disabled=next((view(t,f) for t,f in after if f["motorstatus.Status"]=="0x00"),None)
result=dict(close_to_off_ms=ms(off.t,goal.t),last_before_off=view(*before[-1]),
            high_current_first=current[0] if current else None,high_current_last=current[-1] if current else None,
            pre_off_peak_velocity=max(f["motor.Speed"] for t,f in before),
            first_disabled=first_disabled,peak_post_off=view(*post_peak),
            post_final=view(*after[-1]),near_stop=sample)
out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="near_stop"}))
