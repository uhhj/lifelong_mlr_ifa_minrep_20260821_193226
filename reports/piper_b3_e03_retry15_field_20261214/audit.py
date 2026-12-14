"""Read-only B3 E03-R archive analysis. Only completed field runs in this time range."""
import os,sys,json,hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import numpy as np

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(f):
    a=rows(f)
    b=[r for r in a if r.get('sent') and r.get('mode')=='execute']
    o={r["stamp"]:r for r in rows(f.with_suffix('')/'inputs.jsonl') if r["mode_at_query"]=='execute'}
    return a,b,[o[r['stamp']] for r in b]
def wall(e,r):
    return datetime.fromtimestamp((e['wall_ns']+r['mono_ns']-e['mono_ns'])/1e9,timezone(timedelta(hours=8))).strftime('%H:%M:%S')

import cv2
cv2.setNumThreads(1)
def vec(x):return np.round(x,3).tolist()
def r(x):return round(float(x),3)
def setup(station):
    global kr,xp,control,fk,mat
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    logs=station.parent/'policy_runs'
    train=station.parents[1]/'offline_diagnostics/b3_drawer_staged_20261213'
    x,y=read(train/'index.json')['data']['axis']
    mat=np.array([[x,-y,0],[y,x,0],[0,0,1]])
    kr='B3-Drawer-J35-OBS55-E03-Retry15-20261214'
    k15='B3-Drawer-J35-OBS55-P0-E03-15-20261214'
    control,=logs.glob('20261214_151930_*_'+k15+'.jsonl')
    xp=[next(logs.glob('20261214_'+d+'_*_'+kr+'.jsonl')) for d in ['171627','171717','171831']]
def xyz(q):return fk(np.asarray(q,dtype=float)[...,:6])[0]@mat
def seam(img):
    # Projected brown interior, before the beige drawer rim. Fixed overhead view only.
    widths=[]
    for x in (300,310,320):
        g=np.median(img[64:135,x-3:x+4],1)
        d=g[:,2]-g[:,0]
        for cut in (24,27,30):
            idx=np.where(d>cut)[0]
            widths.append(0 if not len(idx) else int(len(idx[:next((k+1 for k,j in enumerate(np.diff(idx)) if j>2),len(idx))])))
    return [int(np.percentile(widths,q)) for q in [10,50,90]]
def wrist(img):
    # Descriptive only. A dark run can merge with a finger.
    out=[]
    for y in (335,340,344):
        g=np.median(img[y-2:y+3,:],0)
        for cut in (55,65,75):
            s=cv2.morphologyEx((g<cut).astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,8),np.uint8)).ravel()
            diff=np.diff(np.r_[0,s,0].astype(int))
            bars=[(l,h) for l,h in zip(np.where(diff>0)[0],np.where(diff<0)[0]) if 300<=l and h<=492 and 23<=h-l<=76]
            if bars:
                l,h=max(bars,key=lambda v:v[1]-v[0])
                out.append((l+h)/2)
    return [len(out),*vec([min(out),np.median(out),max(out)])] if out else None

def measure(path,close):
    a,b,c=get(path)
    d=path.with_suffix('')
    all_c=[z for z in rows(d/'inputs.jsonl') if z['mode_at_query']=='execute']
    assert all_c[:len(b)]==c
    i=close-1
    def change(j):return b[j]['pika_17_dispatch']['sent_mm']
    assert change(i)==15
    ns=b[i]['pika_17_dispatch']['usb_written_ns']
    def time(j):return r((c[j]['stamp']-ns)*1e-6)
    def feedback(j):return b[j]['gripper_at_image']
    def w(j):return r(c[j]['q'][6])
    def ma(j):return feedback(j)['current_ma']
    def scene(j):return cv2.imread(str(d/c[j]['images']['scene']))
    def trace(j):
        z=c[j]
        img=scene(j)
        rel=xyz(z['q'])-xyz(c[i]['q'])
        bar=wrist(cv2.cvtColor(img[:,640:],cv2.COLOR_BGR2GRAY))
        return [j+1,time(j),w(j),ma(j),vec(rel),bar,seam(img)[1],r(b[j]['measured_at_send'][6])]
    p=next(j for j in range(i,len(c)) if c[j]['plan']['policy_stage']=='post')
    stop=next((j for j in range(i+1,len(c)) if change(j)==55),len(c))
    def first(fn):return next((trace(j) for j in range(i,stop) if fn(j)),None)
    selected=sorted({i+s for s in [-12,-8,-4,-2,-1,0,1,2,3,4,5,6,7,8,10,11,12,14,16,17,18,19,21,24,26,30,32,40,44,48,54,56,60,62,64,68,72,78,80,81,82] if 0<=i+s<len(b)}
        |{j for j in range(len(c)) if change(j) is not None or c[j]['plan'].get('grasp',{}).get('retry')}
        |{p,stop-1,len(b)-1})
    hold=[j for j in range(i,stop) if 51.5<=w(j)<=52.5]
    if len(hold)>1 and max(hold)-min(hold)+1==len(hold):
        stalled=dict(start=trace(hold[0]),end=trace(hold[-1]),ms=r(time(hold[-1])-time(hold[0])),
            abs_mA=vec(np.percentile([abs(ma(j)) for j in hold],[0,50,100])),
            n=len(hold),fresh=len(set(feedback(j)['stamp_ns'] for j in hold)),
            max_age_ms=r(max(abs(c[j]['stamp']-feedback(j)['stamp_ns']) for j in hold)*1e-6))
    else:stalled=None
    cam={}
    for role in ['external','wrist']:
        f=d/('camera_timing_'+role+'.jsonl')
        if not f.exists():continue
        keys=[z['cameras'][role]['sequence'] for z in c]
        stream=[v for v in rows(f) if v['kind']=='frame' and keys[0]<=v['sequence']<=keys[-1]]
        gaps=[]
        for u,v in zip(stream,stream[1:]):
            if u.get('device_frame_counter') is None or v.get('device_frame_counter') is None:continue
            skip=v['device_frame_counter']-u['device_frame_counter']-1
            if skip>0:gaps.append([int(np.searchsorted(keys,v['sequence']))+1,skip])
        cam[role]=dict(frames=len(stream),device_known=sum(v.get('device_frame_counter') is not None for v in stream),
            device_gaps=gaps,query_gaps=[[j+2,int(v)] for j,v in enumerate(np.diff(keys)) if v>1])
    def interior(j0,j1):
        v=np.array([seam(scene(j))[1] for j in range(j0,j1)])
        return vec(np.percentile(v,[0,50,90,100]))
    return dict(start=wall(a[0],b[0]),n=len(b),end=a[-1]['detail'],sha256=digest(path),input_sha256=digest(d/'inputs.jsonl'),
        inputs=len(all_c),last_input_width=r(all_c[-1]['q'][6]),last_input_ms=r((all_c[-1]['stamp']-ns)*1e-6),
        close=close,post=p+1,post_ms=time(p),min_at_image=r(min(w(j) for j in range(i,len(c)))),
        min_at_send=r(min(z['measured_at_send'][6] for z in b[i:])),command_from_observation_ms=-time(i),
        usb=[[j+1,change(j),w(j)] for j in range(len(b)) if change(j) is not None],
        retries=[j+1 for j,z in enumerate(c) if z['plan'].get('grasp',{}).get('retry')],
        xyz_start=vec(xyz(c[0]['q'])),xyz_close=vec(xyz(c[i]['q'])),
        first_800=first(lambda j: abs(ma(j))>=800),first_sub20=first(lambda j:w(j)<20),
        stalled=stalled,cameras=cam,trace=[trace(j) for j in selected],
        seam_before=interior(i-8,i),seam_while_closed=interior(i,stop),seam_last=interior(len(c)-8,len(c)))
def led(img):
    b,g,red=cv2.split(img[:230,100:325].astype(np.int16))
    y,x=np.where(((b>126)&(b-g>47)&(b-red>85))|((g>122)&(g-b>34)&(g-red>85)))
    return [r(x.mean()+100),r(y.mean()),len(x)] if len(x) else None
def starts():
    result=[]
    for path in xp+[control]:
        d=path.with_suffix('')
        a=rows(d/'inputs.jsonl')
        k=next(i for i,z in enumerate(a) if z['mode_at_query']=='execute')
        def image(j):return cv2.imread(str(d/a[j]['images']['scene']))
        if not result:
            base=image(k)
            crops=[(261,86,333,128),(373,80,422,144)]
        track=[]
        for j in range(k-15,k+1):
            img=image(j)
            dist=[]
            for l,t,h,b in crops:
                v=cv2.matchTemplate(img[t-12:b+12,l-12:h+12],base[t:b,l:h],cv2.TM_CCOEFF_NORMED)
                _,score,_,(x,y)=cv2.minMaxLoc(v)
                dist.append([x-12,y-12,r(score)])
            track.append((led(img),dist))
        poses=np.rad2deg(np.array([z['q'][:6] for z in a[k-15:k+1]]))
        pos=xyz([z['q'] for z in a[k-15:k+1]])
        L=np.array([s[0] for s in track if s[0]] or [[0,0,0]])
        result.append(dict(span_ms=r((a[k]['stamp']-a[k-15]['stamp'])*1e-6),start_deg=vec(poses[-1]),
            static_range_deg=vec(np.ptp(poses,axis=0)),span_mm=vec(np.ptp(pos,axis=0)),
            last_age_ms=r((a[k]['stamp']-a[k]['feedback_ns']['joint_last_ns'])*1e-6),
            led_n=sum(s[0] is not None for s in track),led_xy_count=vec(np.median(L,axis=0)),led_range=vec(np.ptp(L,axis=0)),
            landmarks=vec(np.median([s[1] for s in track],axis=0))))
    return result
import struct
from collections import defaultdict
def busfiles(root,ids):
    return [root/('frames-%08d.bin'%i) for i in ids]
def unpack(files,lo,hi):
    out=defaultdict(list)
    for f in files:
        raw=f.read_bytes()
        for w,t,i,meta,d in struct.iter_unpack('<QQII8s',raw):
            if lo<=t<=hi:out[i].append((t,d))
    return out
def between(station):
    p0=station.parents[1]/'diagnostics'/'piper_passive_autoreconnect'
    b=[get(f)[1] for f in xp]
    files=busfiles(p0,[476,477])
    a=unpack(files,b[0][0]['mono_ns']-10**9,b[-1][-1]['mono_ns']+10**9)
    origin=rows(xp[0])[0]
    def ms(t):return datetime.fromtimestamp((t+origin['wall_ns']-origin['mono_ns'])*1e-9,timezone(timedelta(hours=8))).strftime('%H:%M:%S.%f')[:-3]
    def vector(t,first):
        return np.array([q/1000 for i in range(first,first+3) for q in struct.unpack('>ii',next(d for u,d in a[i] if u>=t))])
    def stable(t1,t2):
        values=np.array([vector(t,0x2a5) for t in range(t1,t2,20_000_000)])
        return np.median(values,axis=0),r(np.ptp(values,axis=0).max())
    result=[]
    for prev,nxt in zip(b,b[1:]):
        end=prev[-1]['mono_ns']
        rows1=[(t,d) for t,d in a[0x2a1] if end<t<nxt[0]['mono_ns'] and d[1]==5 and d[-1]==63]
        t=rows1[0][0]
        before,span0=stable(t-300_000_000,t-50_000_000)
        after,span1=stable(t+400_000_000,t+700_000_000)
        reset=next(u for u,d in a[0x2a5] if u>=t and struct.unpack('>ii',d)[0]==0)
        assert reset-t<150_000_000
        result.append(dict(status_at=ms(t),j1_zero_at=ms(reset),from_end_s=r((t-end)*1e-9),status_frames=len(rows1),
            pre=vec(before),post=vec(after),delta=vec(after-before),max_span_deg=[span0,span1]))
    starts_at=[u[0]['stamp'] for u in b]
    return dict(files=[digest(f) for f in files],events=result,
        starts=[dict(joints_deg=vec(vector(t,0x2a5)),tcp_xyz_mm=vec(vector(t,0x2a2)[:3])) for t in starts_at])

def history(station):
    logs=station.parent/'policy_runs'
    prior=[next(logs.glob('20261214_'+v+'_*_B3-Drawer-J35-OBS55-P0-E03-*-20261214.jsonl'))
        for v in ['151624','151756','151930','152027','153359','153606','153656']]
    table=[]
    for f in prior+xp:
        a,b,c=get(f)
        d=f.with_suffix('')
        stream=rows(d/'inputs.jsonl')
        k=next(i for i,z in enumerate(stream) if z['mode_at_query']=='execute')
        markers=[led(cv2.imread(str(d/z['images']['scene']))) for z in stream[k-15:k+1]]
        xy=[p[:2] for p in markers if p]
        table.append([wall(a[0],b[0]),r(np.rad2deg(c[0]['q'][0])),len(xy),vec(np.median(xy,0)) if xy else None])
    return table
def audit(station):
    setup(station)
    return dict(initial=history(station),visual=starts(),can=between(station),runs=[measure(f,i) for f,i in zip(xp+[control],[63,65,76,170])])
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]).resolve())))
