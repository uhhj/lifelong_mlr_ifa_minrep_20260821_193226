"""Reconcile position writes, hold summaries, current, temperatures and independent interlocks."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import json
import statistics
import struct
import sys

root, reports, output = map(Path,sys.argv[1:])
sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect, motor_packet, width

def lines(p):return [json.loads(s) for s in p.open("rb")]
def obj(p):return json.loads(p.read_bytes())
def tm(ns):return datetime.fromtimestamp(ns/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")
w,frames,_=collect(root/"wire.pcap")
log=lines(root/"live.jsonl") if (root/"live.jsonl").exists() else []
guards=lines(root/"guard.jsonl") if (root/"guard.jsonl").exists() else []
write=[a for a in w if a.raw[0]==23]
requests=[r for r in log if r["event"]=="position_request"]
assert [x.raw for x in write]==[motor_packet(r["target_mm"]) for r in requests]
active=[(t,r) for t,r in frames if r["motorstatus.Status"]=="0x40" and 0<=r["motor.Position"]<=1.67 and abs(r["motor.Current"])<=10000]
def describe(rows):
    if not rows:return None
    keys=["motorstatus.MotorTemp","motorstatus.DriverTemp","motorstatus.Voltage"]
    amps=[abs(r["motor.Current"]) for _,r in rows]
    return dict(samples=len(rows),first=tm(rows[0][0]),last=tm(rows[-1][0]),
                widths=[round(z(width(r["motor.Position"]) for _,r in rows),3) for z in (min,max)],
                current_abs_median=statistics.median(amps),current_abs_peak=max(amps),
                ranges={k:[min(r[k] for _,r in rows),max(r[k] for _,r in rows)] for k in keys})
holds=[]
for e in (r for r in log if r["event"]=="block_hold_pass"):
    h=describe([(t,r) for t,r in active if e["start_ns"]<=t<=e["end_ns"]])
    h.update(cycle=e["cycle"],seconds=e["seconds"])
    holds.append(h)
freeze=[]
for i,row in enumerate(guards):
    if row["event"]=="strict_hold":
        z=next((g for g in guards[i+1:] if g["event"] in ("strict_hold_end","strict_stop","guard_end")), None)
        if z:freeze.append(sum(row["wall_ns"]<=a.t<=z["wall_ns"] for a in write))
fault=root/"fixture_fault"
after=obj(root/"usb_after.json") if (root/"usb_after.json").exists() else None
stops=[r for r in guards if r["event"]=="strict_stop"]
motion=[]
for i,a in enumerate(write):
    before=[r for t,r in frames if a.t-50_000_000<=t<a.t and r["motorstatus.Status"]=="0x40" and 0<=r["motor.Position"]<=1.67]
    if not before: continue
    baseline=width(before[-1]["motor.Position"]); end=next((x.t for x in w if x.t>a.t and x.raw[0] in (10,23)),2**63)
    direction=1 if requests[i]["target_mm"]>baseline else -1
    samples=[(t,r) for t,r in active if a.t<=t<end]
    first=next((t for t,r in samples if direction*(width(r["motor.Position"])-baseline)>=1),None)
    motion.append(dict(issued_at=tm(a.t),target_mm=requests[i]["target_mm"],start_mm=round(baseline,3),
                       first_mm_latency_ms=round((first-a.t)/1e6,3) if first else None,
                       end_mm=round(width(samples[-1][1]["motor.Position"]),3) if samples else None,
                       stats=describe(samples)))
result=dict(pcap_sha256=hashlib.sha256((root/"wire.pcap").read_bytes()).hexdigest(),cfg=obj(root/"trial.json"),
    usb_opcodes={hex(k):v for k,v in Counter(a.raw[0] for a in w).items()},motion=motion,holds=holds,
    releases=[r for r in log if r["event"]=="block_release"],guard_stops=stops,review_count=len(freeze),writes_in_review=sum(freeze),
    can_alarm=obj(fault) if fault.is_file() else None,host_exit=int((root/"host.exit").read_text()),
    can_tx_change=int((root/"can_tx_after").read_text())-int((root/"can_tx_before").read_text()),
    axes_after=obj(root/"axis_after.json"),post_jaw=dict(width_mm=round(width(after["last"][0]),3),
    speed=after["last"][1],volts=after["last"][2],flags=after["last"][3]) if after else None,
    session_result=next((r for r in reversed(log) if r["event"]=="result"),None))
output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
print(json.dumps({k:result[k] for k in ("host_exit","usb_opcodes","motion","holds","releases","guard_stops","can_alarm","post_jaw")},ensure_ascii=False))
