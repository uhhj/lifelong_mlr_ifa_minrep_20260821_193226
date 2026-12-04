"""Independent recomputation of grip holds, releases and final disarm from private records."""
from collections import Counter
from pathlib import Path
import hashlib,json,statistics,sys
cap,reports,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect,motor_packet,width
def lines(name):
    return [json.loads(s) for s in (cap/name).read_bytes().splitlines()]
def obj(name):return json.loads((cap/name).read_bytes())
w,raw,_=collect(cap/"wire.pcap")
targets=[x for x in w if x.raw[0]==23]
log=lines("live.jsonl"); guard=lines("guard.jsonl")
rqs=[r for r in log if r["event"]=="position_request"]
assert [j.raw for j in targets]==[motor_packet(r["target_mm"]) for r in rqs]
assert all(x.completed>=x.t for x in w)
frames=[(t, f) for t,f in raw if f["motorstatus.Status"]=="0x40" and 0<=f["motor.Position"]<=1.67
        and abs(f["motor.Current"])<=10000 and 21<=f["motorstatus.Voltage"]<=27 and
        0<=f["motorstatus.DriverTemp"]<=100 and 0<=f["motorstatus.MotorTemp"]<=100]
holds=[]
for r in (r for r in log if r["event"]=="block_hold_pass"):
    live=[f for t,f in frames if r["start_ns"]<=t<=r["end_ns"]]
    values=[abs(f["motor.Current"]) for f in live]
    widths=[width(f["motor.Position"]) for f in live]
    elapsed=(r["end_ns"]-r["start_ns"])/1e9
    assert elapsed>=8 and abs(elapsed-r["seconds"])<1e-6
    holds.append(dict(cycle=r["cycle"],seconds=elapsed,reports=len(live),
                      mm=[round(min(widths),3),round(max(widths),3)],
                      median_abs_mA=statistics.median(values),peak_abs_mA=max(values),
                      motor_C=sorted(set(f["motorstatus.MotorTemp"] for f in live)),
                      driver_C=sorted(set(f["motorstatus.DriverTemp"] for f in live))))
legs=[]
for j,req in zip(targets,rqs):
    goal=req["target_mm"]
    baseline=next((width(f["motor.Position"]) for t,f in reversed(frames) if 0<=j.t-t<25_000_000),None)
    end=min([a.t for a in w if a.t>j.t and a.raw[0] in (10,23)]+[2**63])
    arr=[(t,width(f["motor.Position"])) for t,f in frames if j.t<=t<end]
    direction=1 if goal==66.0 else -1
    first=next(((t-j.t)/1e6 for t,mm in arr if baseline is not None and direction*(mm-baseline)>=1),None)
    opposite=max([0]+[-direction*(mm-baseline) for _,mm in arr]) if baseline is not None else None
    legs.append(dict(target_mm=goal,first_1mm_ms=first,baseline_mm=round(baseline,3) if baseline is not None else None,
                     last_mm=round(arr[-1][1],3) if arr else None,max_wrong_side_of_start_mm=round(opposite,3) if opposite is not None else None))
intervals=[]
for i,e in enumerate(guard):
    if e["event"]!="strict_hold":continue
    z=next((k for k in guard[i+1:] if k["event"] in ("strict_hold_end","strict_stop","guard_end")),None)
    if z:intervals.append([e["wall_ns"],z["wall_ns"]])
axes=obj("axis_after.json"); jaw=obj("usb_after.json")
post=dict(confirmed=obj("off_verification.json")["confirmed"],axes_disabled_still=all(len(a)==4 and
    a[0]>0 and a[1]>0 and a[2:]==[0,0] for a in axes) and len(axes)==6,
    flags=jaw["last"][3],volts=jaw["last"][2],speed=jaw["last"][1],mm=round(width(jaw["last"][0]),3))
r=dict(hash=hashlib.sha256((cap/"wire.pcap").read_bytes()).hexdigest(),
    target_cycles=obj("trial.json")["cycles"],holds=holds,legs=legs,
    release_settled_count=sum(r["event"]=="block_release" for r in log),
    usb_commands={hex(k):n for k,n in Counter(j.raw[0] for j in w).items()},
    guard_stop=[r["reason"] for r in guard if r["event"]=="strict_stop"],
    review_windows=len(intervals),writes_during_review=sum(lo<=j.t<=hi for lo,hi in intervals for j in targets),
    can_alarm=(cap/"fixture_fault").exists(),can_tx=int((cap/"can_tx_after").read_text())-int((cap/"can_tx_before").read_text()),
    host_exit=int((cap/"host.exit").read_text()),post=post)
out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
print(json.dumps({k:r[k] for k in ("holds","legs","guard_stop","post")}))
