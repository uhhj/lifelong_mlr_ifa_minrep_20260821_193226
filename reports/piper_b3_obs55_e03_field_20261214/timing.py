"""Time offsets relative to measured jaw width. Diagnostic criteria only."""
from pathlib import Path
import json,sys
import numpy as np
import four as a

def compute(station):
    a.setup(station)
    q=np.load(a.data/'state.npy').astype(float)
    cmd=np.load(a.data/'command.npy')
    gap=np.load(a.data/'gap_after.npy')
    v=np.load(a.data/'gripper_valid.npy')
    t=np.load(a.data/'stamps_ns.npy')*1.e-9
    marks=[m for m in a.read(a.b3/'variants/J/phase_marks.json') if m['split']=='train']
    def phases(state,ts,h,r):
        p=a.p3(state)
        def cross(d):
            i=next((k for k in range(h,r) if p[k,0]-p[h,0]>=d),None)
            return None if i is None else [round(float(ts[i]-ts[h]),3),round(float(state[i,6]),2),round(float(p[i,2]),2)]
        return dict(at_2=cross(2.),at_5=cross(5.),at_10=cross(10.),
            move_in_400ms=a.vec(p[h+12]-p[h]),height=round(float(p[h,2]),2),
            after400=round(float(state[h+12,6]),2),before400=round(float(state[h-12,6]),2))
    eps={ep['reverse_rank']:ep for ep in a.read(a.data/'metadata.json')['episodes']}
    raw=[]
    for m in marks:
        c,r=m['close'],m['release']
        h=next(i for i in range(c,r) if q[i,6]<=32 and v[i])
        if gap[h:r].any() or not v[h:r+1].all() or gap[h-12:h].any():continue
        x=phases(q,t,h,r)
        j=next((i for i in range(h+1,min(r+12,m['stop']-2)) if (q[i:i+3,6]>32).all() and v[i:i+3].all() and not gap[h:i+2].any()),None)
        x['reopen_measured']=round(float(t[j]-t[h]),3) if j is not None else None
        x['target_at400']=float(cmd[h+12,6])
        x['hold_s']=float(t[r]-t[h])
        x['min_open_before_release']=float(q[h:r,6].min())
        e=eps[m['rank']]
        row=a.rows(station.parent/'recordings'/e['episode_id']/'alignment.jsonl')
        k5=next(j for j in range(0,r-h) if (a.p3(q[h:r])[j,0]-a.p3(q[h:r])[0,0])>=5)
        for j in [h,h+12,h+k5]:
            rec=row[e['source_rows_inclusive'][0]+j-e['start']]
            assert abs(rec['feedback']['gripper_mm']-q[j,6])<.001
            assert abs(rec['target']['gripper_mm']-cmd[j,6])<.001
            assert np.max(abs(q[j,:6]-np.array(rec['feedback']['joints_rad'])))<.00001
        x['at5_target']=float(cmd[h+k5,6])
        x['before_to_h']=a.vec(a.p3(q[[h-12,h]])[1]-a.p3(q[[h-12,h]])[0])
        x['height5_delta']=round(x['at_5'][2]-x['height'],3)
        x['height_start']=round(float(a.p3(q[[m['start']]])[0,2]),2)
        raw.append(x)
    ref={k:dict(n=sum(e[k] is not None for e in raw),q=a.qtile([e[k] for e in raw if e[k] is not None])) for k in raw[0]}
    ref.update(min_reopen_measured=min(x['reopen_measured'] for x in raw if x['reopen_measured'] is not None),n=len(raw),before_210ms=sum(x['at_5'][0]<=.21 for x in raw),at5_target_zero=sum(x['at5_target']==0 for x in raw),at400_target_zero=sum(x['target_at400']==0 for x in raw),at5_le_30=sum(x['at_5'] is not None and x['at_5'][1]<=30 for x in raw),
        at5_lt_25=sum(x['at_5'] is not None and x['at_5'][1]<25 for x in raw),
        after400_lt_25=sum(x['after400']<25 for x in raw),
        tallest=max(x['height'] for x in raw),earliest_release=round(min(x['hold_s'] for x in raw),3))
    runs=[]
    for f in a.sel:
        ev,b,z=a.get(f)
        qi=np.array([e['q'] for e in b])
        t0=np.array([e['stamp']*1.e-9 for e in b])
        c=next(i for i,e in enumerate(b) if e['pika_target_mm']==30)
        h=next(i for i in range(c,len(b)) if qi[i,6]<=32.)
        r=next((i for i in range(c,len(b)) if b[i]['pika_target_mm']==55),len(b))
        x=phases(qi,t0,h,r)
        def idx(k):return next(i for i in range(c,r) if qi[i,6]<=k)
        settled=idx(30.2)
        j=next((i for i in range(h+1,len(b)-2) if (qi[i:i+3,6]>32).all()),None)
        x.update(reopen_measured=round(float(t0[j]-t0[h]),3) if j is not None else None,preclose_vec=a.vec(a.p3(qi)[h]-a.p3(qi)[h-12]),close_reached=round(float(t0[settled]-t0[0]),3),closing_ms=round((t0[settled]-t0[c])*1000),step_settled=settled+1,
            width_at81=round(float(qi[80,6]),3),at81_prior=z[80]['plan']['prior_close_features'],
            step_81_vs_30_ms=round((t0[80]-t0[settled])*1000),
            first_write_ms=round((b[c]['pika_17_dispatch']['usb_written_ns']-b[c]['stamp'])/1.e6,2),
            to_5_after_30_ms=round((t0[h]-t0[settled]+x['at_5'][0])*1000),
            height_vs_start=round(float(a.p3(qi)[h,2]-a.p3(qi)[0,2]),2))
        runs.append(x)
    return dict(reference=ref,runs=runs)
if __name__=='__main__':print(json.dumps(compute(Path(sys.argv[1]))))
