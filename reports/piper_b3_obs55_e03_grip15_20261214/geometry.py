"""Read only PiKA archives and nominal FK. Diagnostic image-plane comparisons only."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import cv2
import four as a
def init(station):
    global sel,data,logs,eps,marks,t,q,pos,gap,v,cmd
    cv2.setNumThreads(1)
    a.setup(station)
    sel=a.sel
    data=a.data
    logs=station.parent/'policy_runs'
    eps={e['reverse_rank']:e for e in a.read(data/'metadata.json')['episodes']}
    marks=[m for m in a.read(a.b3/'variants/J/phase_marks.json') if m['split']=='train']
    q=np.load(data/'state.npy')
    cmd=np.load(data/'command.npy')
    t=np.load(data/'stamps_ns.npy')
    gap=np.load(data/'gap_after.npy')
    v=np.load(data/'gripper_valid.npy')
    pos=a.p3(q.astype(float))
def demo(m,k):
    e=eps[m['rank']]
    path=logs.parent/'recordings'/e['episode_id']/'episode0/camera/color/wrist'
    frame=path/('%.6f.jpg'%(t[k]*1e-9))
    if not frame.exists():frame=min(path.glob('*.jpg'),key=lambda p:abs(float(p.stem)-t[k]*1e-9))
    assert abs(float(frame.stem)-t[k]*1e-9)<.001
    return cv2.imread(str(frame),0)
def image(f,r):
    return cv2.imread(str(f.with_suffix('')/r['images']['scene']),0)[:,640:]
def frames():
    for m in marks:
        c,r=m['close'],m['release']
        h=next(j for j in range(c,r) if q[j,6]<=32 and v[j])
        if gap[h:r].any() or not v[h:r+1].all() or gap[h-12:h].any():continue
        k=next(j for j in range(h,r) if pos[j,0]-pos[h,0]>=5)
        yield m,h,k
def band(im,y,cut=65,white=False):
    g=np.median(im[y-2:y+3],axis=0)
    mask=g>=cut if white else g<cut
    n=4 if white else 8
    s=cv2.morphologyEx(mask.astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,n),np.uint8)).ravel()
    d=np.diff(np.r_[0,s,0].astype(int))
    return [[int(i),int(j)] for i,j in zip(np.where(d>0)[0],np.where(d<0)[0]) if j-i>=7 and i<500 and j>260]
from scenarios import response
def dark(im,y=340,cut=65):
    parts=[(l,r) for l,r in band(im,y,cut) if l>=300 and r<=492 and 23<=r-l<=76]
    if not parts:return None
    l,r=max(parts,key=lambda v:v[1]-v[0])
    return [l,r,(l+r)/2]
def width_pair(im,y=390,cut=85):
    v=[k for k in band(im,y,cut,True) if k[0]<355 and k[1]>355]
    assert len(v)==1
    return v[0]
def calibrate():
    f,=logs.glob('20261214_131519*.jsonl')
    b=[r for r in a.rows(f) if r.get('event')=='prediction' and r.get('q') and r.get('images') and 'scene' in r['images']]
    ids=[1268,1269,1270,1271,1273,1274,1275,1299]
    measured=np.array([b[i]['q'][6] for i in ids])
    edge=[]
    for i in ids:
        im=image(f,b[i])
        bounds=[width_pair(im,y,c) for y in [383,390,396,400] for c in [70,85,100]]
        edge.append(np.median(bounds,axis=0))
    edge=np.array(edge)
    est={str(w):[round(float(np.interp(w,measured,x)),1) for x in edge.T] for w in [15,30,55]}
    return dict(archive=a.digest(f),observed=a.vec(measured),edges=edge.tolist(),interpolated=est)
def report(station):
    init(station)
    reference=calibrate()
    l,r=reference['interpolated']['15']
    stock=reference['interpolated']['30']
    mid=(l+r)/2
    values=[]
    for m,h,k in frames():
        im=demo(m,k)
        y=dark(im)
        values.append(dict(rank=m['rank'],width=round(float(q[k,6]),2),target=round(float(cmd[k,6]),2),
                           elapsed=round(float((t[k]-t[h])/1e9),3),band=y))
    assert len(values)==44
    demo_bands=np.array([z['band'] for z in values if z['band']])
    summary=dict(total=len(values),detected=len(demo_bands),pixel_percentiles=a.qtile(demo_bands),
        width_percentiles=a.qtile([s['width'] for s in values]),width_lt15=sum(s['width']<15 for s in values),
        target_zero=sum(s['target']==0 for s in values),width_12to18=sum(12<=s['width']<=18 for s in values))
    field=[]
    for f in sel:
        ev,b,u=a.get(f)
        c,rel,curves,velocity=response(b)
        qo=np.array([z['q'] for z in b])
        pts=a.p3(qo)
        h=next(i for i in range(c,rel) if qo[i,6]<=32)
        k=next(i for i in range(h,rel) if pts[i,0]-pts[h,0]>=5)
        ts=np.array([(z['stamp']-b[c]['stamp'])/1e9 for z in b])
        im=image(f,b[k])
        center=dark(im)
        checks=[dark(im,y,threshold) for y in [335,340,344] for threshold in (55,65,75)]
        sens=np.array([x for x in checks if x])
        lft,rt,xc=center
        sim={}
        for kind,curve in curves.items():
            within=next((i for i in range(c,rel) if curve[i]<=15.2),None)
            number=None if within is None else round(float(ts[within]),3)
            sim[kind]=dict(width_at5=round(float(curve[k]),2),first_under15_2=number)
        trace=[]
        for i in range(c,min(rel,c+25),2):
            band_i=dark(image(f,b[i]))
            trace.append([i+1,round(float(ts[i]),3),round(float(qo[i,6]),2),band_i])
        field.append(dict(start=a.wall(ev[0],b[0]),log=a.digest(f),step5=k+1,elapsed5=round(float(ts[k]),3),stepH=h+1,
            projection=center,offset=round(xc-mid,2),sensitivity_n=len(sens),range_px=[sens[:,2].min(),sens[:,2].max()],
            left_30=round(lft-stock[0],1),left_15=round(lft-l,1),
            more_right_than=int(sum(demo_bands[:,2]<xc)),trace=trace,scenarios=sim))
    return dict(reference=reference,demos=values,summary=summary,field=field)
def historical():
    # Distinct controller. Check the old trace for empirical 15 mm response coverage only.
    path,=logs.glob('20261210_214114_*B3*.jsonl')
    ev=a.rows(path)
    assert ev[0]['gripper_transport']['opcode']=='0x17'
    b=[r for r in ev if r.get('mode')=='execute' and r.get('sent')]
    z=[(r['pika_17_dispatch']['usb_written_ns'],r['pika_17_dispatch']['sent_mm']) for r in b if r.get('pika_write_sent')]
    spans=[round((s-t0)*1.e-6,2) for (t0,x),(s,y) in zip(z,z[1:]) if x==15 and y==50]
    return dict(log=a.digest(path),mode=ev[0]['gripper_control']['mode'],min_feedback=round(min(r['q'][6] for r in b),2),pulse_ms=spans)

def early(station):
    init(station)
    d=[]
    for m,h,k in frames():
        row=dark(demo(m,h))
        if row:d.append(row[2])
    out=[]
    for f in sel:
        ev,b,u=a.get(f)
        c,rel,curves,velocity=response(b)
        h=next(i for i in range(c,rel) if b[i]['q'][6]<=32)
        checks=[]
        for k in [h, h+2, h+4]:
            im=image(f,b[k])
            estimates=[p[2] for y in [335,340,344] for thresh in [55,65,75] if (p:=dark(im,y,thresh))]
            checks.append([k+1,len(estimates),float(np.median(estimates)) if estimates else None])
        out.append(checks)
    return dict(historical=historical(),at32_count=len(d),at32_q=a.qtile(d),field=out)
def movement(station):
    init(station)
    demos=[]
    for m,h,k in frames():
        cols=[dark(demo(m,i)) for i in (h,h+6,k)]
        if cols[0] is None or cols[-1] is None:continue
        demos.append([m['rank'],cols[0][2],cols[1][2] if cols[1] else None,cols[2][2],
            float(round(float(q[k,6]),2)),float(round(float(q[h+6,6]),2)),round(float((t[k]-t[h])*1e-9),3)])
    live=[]
    for f in sel:
        ev,b,u=a.get(f)
        c,rel,curves,velocity=response(b)
        qo=np.array([z['q'] for z in b])
        p=a.p3(qo)
        h=next(i for i in range(c,rel) if qo[i,6]<=32)
        k=next(i for i in range(h,rel) if p[i,0]-p[h,0]>=5)
        cols=[dark(image(f,b[i])) for i in (h,h+6,k)]
        live.append([x[2] if x else None for x in cols])
    return dict(paired=demos,field=live)
if __name__=='__main__':
    station=Path(sys.argv[1])
    print(json.dumps(dict(geometry15=report(station),extra=early(station),paired=movement(station))))
