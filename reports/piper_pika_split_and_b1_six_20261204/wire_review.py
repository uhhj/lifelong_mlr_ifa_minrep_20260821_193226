"""Recompute split-command timing and the guard trip from Linux usbmon capture."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct
import sys
root=Path(__file__).resolve()
candidates=[root.parents[1]/"piper_pika_three_way_20261204",Path.cwd()/"publish_mlr_branch/reports/piper_pika_three_way_20261204"]
sys.path.insert(0,str(next(p for p in candidates if p.is_dir())))
from compare import collect, ms, width, LOCAL
p=argparse.ArgumentParser()
p.add_argument("directory",type=Path)
d=p.parse_args().directory
capture=d/"wire.pcap"
writes,frames,_=collect(capture)
positions=[w for w in writes if w.raw[0]==0x17]
speed,=[w for w in writes if w.raw[0]==0x0d]
off=next(w for w in writes if w.raw[0]==0x0a)
assert len(positions)==2 and [round(width(struct.unpack_from('<f',w.raw,1)[0])) for w in positions]==[70,75]
def view(t,f):
    return dict(age_ms=ms(t,positions[1].t),width_mm=round(width(f["motor.Position"]),3),rad_s=f["motor.Speed"],status=f["motorstatus.Status"])
def summary(w,t1):
    before=[(t,f) for t,f in frames if t<w.t][-1][1]
    x=width(before["motor.Position"])
    sequence=[(t,f) for t,f in frames if w.t<=t<t1]
    first=next((t for t,f in sequence if abs(width(f["motor.Position"])-x)>=1),None)
    return dict(start_mm=round(x,3),first_1mm_ms=ms(first,w.t) if first else None,last_mm=round(width(sequence[-1][1]["motor.Position"]),3),min_rad_s=min(f["motor.Speed"] for t,f in sequence),max_rad_s=max(f["motor.Speed"] for t,f in sequence))
last=[(t,f) for t,f in frames if positions[1].t<=t<off.t]
guard=[json.loads(s) for s in (d/"guard.jsonl").read_bytes().splitlines()]
result=dict(capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(),time=datetime.fromtimestamp(positions[0].t/1e9,LOCAL).isoformat(timespec="milliseconds"),
    speed_pair=struct.unpack_from("<ff",speed.raw,1),gap_ms=ms(positions[0].t,speed.completed),
    targets_mm=[round(width(struct.unpack_from("<f",w.raw,1)[0]),3) for w in positions],
    first=summary(positions[0],positions[1].t),returning=summary(positions[1],off.t),
    return_before_first_off=[view(t,f) for t,f in last[-6:]],return_to_disable_write_ms=ms(off.t,positions[1].t),
    last_enabled_after_first_off_ms=max((ms(t,off.t) for t,f in frames if t>=off.t and f["motorstatus.Status"]=="0x40"),default=None),
    guard=[g["reason"] for g in guard if g["event"]=="strict_stop"],
    protocol=[w.raw[0] for w in writes],axes_can_tx_delta=int((d/"can_tx_after").read_text())-int((d/"can_tx_before").read_text()),
    post_check=json.loads((d/"usb_after.json").read_text()),post_recheck=json.loads((d/"after_check.json").read_text()))
print(json.dumps(result,ensure_ascii=False,indent=2))
