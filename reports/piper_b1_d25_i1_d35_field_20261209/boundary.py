"""Boundary-grasp commands on image, software-acceptance and USB clocks."""
import json
from datetime import datetime,timezone,timedelta
from pathlib import Path
records={}
for pattern in ('20261209_165116*D25*.jsonl','20261208_225647*D35*.jsonl'):
    p=next(logs.glob(pattern))
    rows=[json.loads(s) for s in p.read_bytes().splitlines()]
    t0=next(r['mono_ns'] for r in rows if r['event']=='start')
    startwall=rows[0]['wall_ns']+(t0-rows[0]['mono_ns'])
    sec=lambda t:round((t-t0)/1e9,6)
    wall=lambda t:datetime.fromtimestamp((startwall+t-t0)/1e9,tz=timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
    rns=[r for r in rows if r.get('mode')=='execute' and r.get('sent_ids')]
    subset=[]
    for i,r in enumerate(rns):
        if not r['pika_write_sent'] and i<len(rns)-8:continue
        f=r['measured_at_send_ns']['gripper_ns']; d=r['pika_17_dispatch'];g=r['gripper_at_image']
        subset.append(dict(i=i,cam=sec(r['stamp']),accepted=sec(r['mono_ns']),usb=sec(d['usb_written_ns']) if d['usb_written_ns'] else None,target=d['intent_mm'],
            raw_width_mm=round(r['p'][6],4),image_feedback_t=sec(g['stamp_ns']),image_width=round(g['width_mm'],4),feedback_t=sec(f),
            width_at_send=round(r['measured_at_send'][6],4),recomputed=r['i1_plan']['recomputed'],plan_offset=r['i1_plan']['offset']))
    records[p.stem]=dict(execution_wall=wall(t0),end=sec(rows[-1]['mono_ns']),tail=subset,
                          last_exact_send=wall(rns[-1]['send_finished_ns']))
print(json.dumps(records))
