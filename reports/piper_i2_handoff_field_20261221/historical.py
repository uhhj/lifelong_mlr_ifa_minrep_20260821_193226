"""Historical loaded 30->55 edges with feedback and USB write in M6 and M7. For context only."""
from pathlib import Path
import json,hashlib,statistics
def scan(folder):
    out=[]
    for g in ('M6','M7'):
        for p in sorted(folder.glob('202612*_I2-Drawer-J35-E03-'+g+'-5-30-*.jsonl')):
            y=[r for b in p.open('rb')if b'"sent"'in b and (r:=json.loads(b)).get('sent')]
            if not y:continue
            for j in range(1,len(y)):
                if (y[j-1]['sent'][6],y[j]['sent'][6])!=(30,55):continue
                w=y[j]['measured_at_send'][6]
                if not (32<=w<=42):continue
                t=y[j].get('pika_17_dispatch',{}).get('usb_written_ns')
                if not t:continue
                end=next((i for i in range(j+1,len(y))if y[i]['sent'][6]!=55),len(y))
                t1=y[min(end,len(y)-1)]['mono_ns']
                def first(mm):
                    return next((round((r['measured_at_send_ns']['gripper_ns']-t)/1.e9,5)for r in y[j:end]if r['measured_at_send'][6]>=mm),None)
                def amps(off):
                    a=[r['gripper_at_image']['current_ma'] for r in y[j:end] if off<=(r['gripper_at_image']['stamp_ns']-t)*1.e-9<off+.10]
                    return statistics.median(a) if a else None
                out.append(dict(source=hashlib.sha256(p.read_bytes()).hexdigest(),policy=g,edge=j,mm=round(w,2),open_s=round((t1-t)*1.e-9,4),plus1=first(w+1),to50=first(50),to54=first(54),ma0=amps(0),ma400=amps(.40),ma800=amps(.80),repeat=sum(bool(r.get('pika_write_sent'))for r in y[j+1:end])))
    return out
