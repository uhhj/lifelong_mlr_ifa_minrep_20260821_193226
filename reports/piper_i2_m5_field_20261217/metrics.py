from inputs import *
import hashlib,time
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
def stamp(r,start):
    return time.strftime('%H:%M:%S',time.localtime((r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9))
from scipy.spatial.transform import Rotation
from preview import match,scene
from i2_m5 import estimate
def angle(a,b):
    return field(np.linalg.norm(Rotation.from_matrix(a@b.T).as_rotvec())*180/np.pi)
def pt(t,q,x,i):
    return [int(i),round(float(t[i]),4),field(q[i,6]),field(x[i])]
def run():
    ref=scene(files[0],get(files[0])[2][0])
    r0=fk(calc(files[0])[1][130,:6])[1]
    hand=fk(state[[m['close']for m in train],:6].astype(float))[1]
    mean=Rotation.from_matrix(hand).mean().as_matrix()
    out=[]
    bank=dict(np.load('bank.npz'))
    for k,f in enumerate(files+F):
        t,q,p,x,c,g,a,h=calc(f)
        r,st,_,_=get(f)
        sent=np.array([v['sent']for v in a])
        sx,sr=fk(sent[:,:6])
        rot=fk(q[:,:6])[1]
        assert r[0]['policy']['duration']==23 and r[0]['gripper_transport']['opcode']=='0x17'
        assert all(a[i]['pika_17_dispatch']['usb_written_ns'] and a[i]['pika_17_dispatch']['sent_mm']==sent[i,6] for i in g)
        assert np.all(p[:,6]==sent[:,6])
        m=rd(f.with_suffix('')/'pika_motor_history.json')
        motor=np.array(m['rows'])
        mt=(motor[:,0]-st['mono_ns'])*1e-9
        mtstop=(m['stop_ns']-st['mono_ns'])*1e-9
        top,w=scene(f,a[0])
        matches=[match(ref[j],im,b,dx,dy)for j,im,b,dx,dy in [
          (0,top,(248,65,331,132),50,50),(0,top,(80,114,209,216),65,70),
          (1,w,(39,123,169,254),70,140),(1,w,(255,14,415,122),70,140),
          (1,w,(108,359,243,463),65,38),(1,w,(389,360,531,457),65,38)]]
        pose=estimate((bank['poses'],bank['refs']),q[0],rgb(f,h[0]))
        plans=[v['plan']for v in h]
        seq=np.array([[v['window'][-1]['cameras'][n]['sequence']for n in ['external','wrist']]for v in h])
        skip=np.where(np.any(np.diff(seq,axis=0)>1,axis=1))[0]+1
        lag=[(v['predicted_ns']-v['stamp'])*1e-6 for v in h]
        edges=[int(i)for i in g if a[i].get('m5_open_event')!='refresh']
        data=dict(time=stamp(r,st),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),n=len(t),
            end='timer'if '23.0' in r[-1]['detail']else 'manual',stop='已收到从臂 STOP' in r[-1]['detail'],
            budget=field(mtstop),first=pt(t,q,x,0),last=pt(t,q,x,-1),joint0=field(np.rad2deg(q[0,:6])),
            match=matches,relative=pose,drift=plans[0].get('m5_drift'),blocks=sum(int(v['recomputed'])for v in plans),
            missing=sum(bool(v['missing_state_indices'])for v in plans),skip=field(t[skip]),lag=stat(lag),
            raw=field(fk(p[7,:6])[0][1]-x[0,1]),cmd=field(sx[7,1]-x[0,1]),actual=field(x[8,1]-x[0,1]),
            minY=field(x[:,1].min()),minY_t=field(t[x[:,1].argmin()]),peakY=field(x[:,1].max()),
            feedback_glitches=[[int(i),field(t[i]),field(q[i-1:i+2,6]),int(a[i]['gripper_at_image']['status']),field(a[i]['measured_at_send'][6]),bool(plans[i]['recomputed']),int(plans[i]['offset'])] for i in np.flatnonzero(q[:,6]<=0)],
            writes=[pt(t,q,x,i)+[int(sent[i,6]),a[i].get('m5_open_event','edge'),round((a[i]['pika_17_dispatch']['usb_written_ns']-a[i]['send_started_ns'])*1e-6,3)]for i in g],
            attempts=[],opens=[])
        # Group by physical squeeze. Keep transient control reversals in writes.
        for i,j in zip(edges[1::2],edges[2::2]):
            if j-i<3:continue
            u=i+np.argmin(abs(q[i:j,6]-16))
            w1=plans[i]
            data['attempts'].append(dict(close=pt(t,q,x,i),nearest=pt(t,q,x,u),to_first=angle(rot[u],r0),to_train=angle(rot[u],mean),
                width=field(q[j,6]),lo=field(q[i:j+1,6].min()),next=pt(t,q,x,j),
                miss=field(plans[j]['handle_scores'][2]),retry=field(w1.get('m5_retry',0)),rod=field(w1.get('m5_rod',[])),
                memory=field(w1.get('m5_previous_miss',[])),peak=field(max(x[i:j,2])),dy=field(x[i,1]-x[j,1])))
            end=next((z for z in edges if z>j),len(t))
            def delay(v):
                ids=np.flatnonzero(v)
                return round(float(t[j+ids[0]]-t[j]),4) if len(ids) else None
            start=int(j)
            seg=q[j:end,6]
            stamps=[v['gripper_at_image']['stamp_ns'] for v in a[j:end]]
            s0=dict(start=start,n=end-start,duration=field(t[end-1]-t[j]),write_count=int(np.sum((g>=j)&(g<end))),
                to50=delay(seg>=50),plus5=delay(seg>=q[j,6]+5),
                span=stat(seg),current=stat(c[j:end]),unique_stamps=len(set(stamps)),
                max_retreat=field(x[j,1]-min(x[j:end,1])),lift=field(x[j:end,2].max()-x[j,2]))
            if end==len(t):
                at=(mt>=t[j])
                changing=at&(motor[:,1]>q[j,6]+.3)
                s0.update(motor_samples=int(at.sum()),motor_width=stat(motor[at,1]),motor_mA=stat(motor[at,4]),
                    motor_speed=stat(motor[at,3]),first_motion_to_stop_ms=field(1000*(mtstop-mt[changing][0])) if any(changing)else None,
                    last_motor_width=field(motor[-1,1]),voltage=stat(motor[at,6]),status=np.unique(motor[at,5]).tolist())
                if s0['write_count']==2:
                    w2=g[-1]
                    s0['retry_plus_5_ms']=field(1000*(t[w2+np.flatnonzero(q[w2:,6]>=q[w2,6]+5)[0]]-t[w2])) if any(q[w2:,6]>=q[w2,6]+5)else None
                    s0['remaining']=field(mtstop-t[w2])
            data['opens'].append(s0)
        out.append(data)
    return out
print(json.dumps(run()))