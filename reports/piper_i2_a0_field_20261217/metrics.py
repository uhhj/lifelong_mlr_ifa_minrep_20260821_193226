"""Episode and timing audit with overhead object placement diagnostics."""
from records import *
import time,struct
import cv2
def cube(rgb):
 y=rgb[49:97,36:91].astype('float32')
 r,g,b=y.transpose(2,0,1)
 mask=((r-b>17)&(r>g+3)&(g>b+5)&(r>62)).astype('uint8')
 stats=cv2.connectedComponentsWithStats(mask,8)
 return sorted([[int(n),round(float(xx)+36,2),round(float(yy)+49,2),int(wi),int(he)]for (x0,y0,wi,he,n),(xx,yy) in zip(stats[2][1:],stats[3][1:])if 22<n<=300 and wi<20 and he<21],reverse=True)
def img(f,a,j):
 return cv2.imread(str(f.with_suffix('')/a[j]['images']['model']))[:,:192,::-1]

def center(v):
    ar=cube(v)
    if not ar:return None
    return ar[0][1:3]
def tray(v):
    y=v[41:84,93:140].astype(float)
    r,g,b=y.transpose(2,0,1)
    ys,xs=np.where((r>g+25)&(r>b+22)&(r>116))
    return [round(xs.mean()+93,2),round(ys.mean()+41,2)]
def hist(f):
    t,q,p,x,c,g,a,h=calc(f)
    r,start,_,_=get(f)
    wall=(r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9
    motor=rd(f.with_suffix('')/'pika_motor_history.json')['rows']
    def point(i):
        return [int(i),round(float(t[i]),3),field(q[i,6]),field(x[i]),round(float(h[i]['plan']['contact_score']),3),round(float(h[i]['plan']['post_weight']),3)]
    def switch(i):
        return point(i)+[int(p[i,-1]),h[i]['plan']['jaw_intent']]
    onset=g[1]
    assert all(a[i]['pika_17_dispatch']['sent_mm']==p[i,-1] for i in g)
    stops=[i for i in g if p[i,-1]==55 and i>onset+28]
    release=stops[0] if stops else None
    points={str(i):point(i) for i in [112,120,128,136,144,152,160,168,176,184,200,216,224,232,240,248,320,336,352,360,368,376,384,392,400] if i<len(q)}
    raw=img(f,a,0)
    changes=[i for i in range(1,len(h)) if h[i]['plan']['recomputed'] and p[i,6]!=p[i-1,6]]
    summary=dict(start=time.strftime('%H:%M:%S',time.localtime(wall)),n=len(q),end=r[-1]['detail'],
        start_pose=field(np.rad2deg(q[0,:6])),start_point=point(0),last=point(len(t)-1),
        steps=points,opening=stat(q[:,6]),switches=[switch(i)for i in g],boundary_changes=changes,
        grip_to_reference=field(np.min(np.linalg.norm(cp-x[onset],axis=1))),
        late=field((t[-1]-t[onset])),events=dict(collections.Counter(z['plan']['solve_reason'] or 'reuse' for z in h)),
        missing=sum(bool(z['plan']['missing_state_indices']) for z in h),
        cube_start=center(raw),tray=tray(raw),cube_end=center(img(f,a,-1)),
        bad_samples=sum(abs(z[4])>10000 or z[1]>90 for z in motor),motor_n=len(motor),
        end_motor=[field(z[1:6])for z in motor[-2:]],
        last_motor_interval_ms=round((motor[-1][0]-motor[-2][0])/1e6,3))
    if release is not None and release>190:
        away=np.flatnonzero(q[release:,6]>=40)+release
        summary.update(held=stat(q[144:release,6]),first_release=point(release),out_y_mm=field(x[onset,1]-x[release,1]),
           width40=point(away[0]),delay40_ms=round((t[away[0]]-t[release])*1e3),
           extra_y_mm=field(x[release,1]-x[away[0],1]),reclose=[int(i)for i in g if release<i<250 and p[i,6]==5])
        if len(t)>350:
            j=g[-1]
            summary.update(second=point(j),travel_to_cube_s=field(t[j]-t[release]),cube_before=center(img(f,a,336)),
                           cube_onset=center(img(f,a,j)),remaining=field(18-t[j]),recorded_after_squeeze=field(t[-1]-t[j]),
                           cube_track=[[i,center(img(f,a,i))]for i in range(352,len(q),4)])
    return summary
m=[hist(f)for f in files]
tops=[images[u['start'],0].transpose(1,2,0) for u in train]
cube0=np.array([center(v)for v in tops])
tr=np.array([tray(v)for v in tops])
timing=np.array([[(u['close']-u['start'])/30,(u['release']-u['close'])/30,(u['second'][0]-u['release'])/30,(u['stop']-u['second'][0])/30]for u in train])
first=[u['second'][0]for u in train]
cube_ref=positions(first)
for r in m:
    dist=np.linalg.norm(cube0-r['cube_start'],axis=1)
    r['neighbors']=[[train[i]['rank'],field(dist[i]),field(cube0[i]),field(cube_ref[i])]for i in dist.argsort()[:4]]
stats=dict(training=len(train),first_grasp=stat(cp),cube_grasp=stat(cube_ref),held_cube=stat(state[[u['second'][1]for u in train],6].astype(float)),
           cube_center=stat(cube0),tray=stat(tr),relative_cube=stat(cube0-tr),durations=stat(timing),
           timer18_shorter=int((timing[:,-1]>5.37).sum()),timer18_shorter4=int((timing[:,-1]>5.2).sum()))
current=m[2]['end_motor'][-1][3]
stats['usb_word']=int(struct.unpack('<II',struct.pack('<d',.116))[1])
assert current==stats['usb_word']
(root/'summary.json').write_text(json.dumps(dict(reference=stats,runs=m),allow_nan=False))
