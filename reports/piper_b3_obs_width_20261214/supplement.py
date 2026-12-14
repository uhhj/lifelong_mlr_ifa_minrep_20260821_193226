"""Matched-time motion and raw stream diagnostics at nominal closing."""
from pathlib import Path
import sys
import numpy as np
from audit import read,rows,quant


def supplement(logs,station,cache,marks,axis):
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    key='B3-Drawer-J35-OBS35-20261213'
    train=[m for m in read(marks) if m['split']=='train']
    q=np.load(cache/'state.npy',mmap_mode='r')
    gap=np.load(cache/'gap_after.npy',mmap_mode='r')
    valid=np.load(cache/'gripper_valid.npy',mmap_mode='r')
    t=np.load(cache/'stamps_ns.npy')
    out=fk(q[:,:6].astype(float))[0]@axis
    ds={}
    for dt in (.367,1.135):
        values=[]
        for m in train:
            c=m['close']
            h=next((k for k in range(c,m['release']) if q[k,6]<=32 and valid[k]),None)
            if h is None:continue
            z=h+int(np.argmin(np.abs((t[h:m['release']]-t[h])*1e-9-dt)))
            if abs((t[z]-t[h])*1e-9-dt)>.021 or gap[h:z].any() or not valid[z]:continue
            values.append(float(out[z]-out[h]))
        ds[str(dt)]={'count':len(values),'net_quantile_mm':quant(values),'outward_gt10':sum(v>10 for v in values),'inward_ge20':sum(v<=-20 for v in values)}
    fs=sorted(p for p in logs.glob('*_'+key+'.jsonl') if '20261213_230114'<=p.name[:15]<='20261214_131912')
    result=[]
    for i,f in enumerate(fs,1):
        e=rows(f)
        s=[r for r in e if r.get("mode")=="execute" and r.get("sent")]
        d=f.with_suffix('')
        obs=[r for r in rows(d/'inputs.jsonl') if r['mode_at_query']=='execute']
        j=np.array([r['q'][:6] for r in s])
        cam={}
        for k in ('wrist','external'):
            events=rows(d/f'camera_timing_{k}.jsonl')
            frames=[r for r in events if r['kind']=='frame' and obs[0]['cameras'][k]['host_monotonic_ns']<=r['host_monotonic_ns']<=obs[-1]['cameras'][k]['host_monotonic_ns']]
            jumps=[]
            for a,b in zip(frames,frames[1:]):
                if a.get('device_frame_counter')!=None and b.get('device_frame_counter')!=None and b['device_frame_counter']!=a['device_frame_counter']+1:
                    jumps.append([a['device_frame_counter'],b['device_frame_counter'],round((b['host_monotonic_ns']-obs[0]['stamp'])*1e-9,3)])
            cam[k]=dict(rows=len(frames),jump=jumps,missing_metadata=sum(r.get('device_frame_counter') is None for r in frames))
        result.append(dict(no=i,cam=cam,max_start_diff_deg=round(float(np.max(np.abs(np.rad2deg(j[0]-np.array(firstpose))))),3) if i>1 else 0,
            first8=[r['plan']['jaw_intent'] for r in obs[:8]],start_mm=round(s[0]['q'][6],2),
            max_after_close_limit_delta_rad=max([max(abs(x) for x in r['actuator_limit_delta'][:6]) for r in s[80:] if r['pika_target_mm']==30] or [0])))
        if i==1:firstpose=j[0]
    return dict(demo=ds,runs=result)
