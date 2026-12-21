"""Follow-up diagnostic. One sensor event is replaced only inside private offline replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from paired_path import *
def isolated():
    totals=[]
    for fp in sorted(R.glob('*/pika_motor_history.json')):
        if fp.parent.name[:15]>KEYS[2]:continue
        raw=read(fp)['rows']
        if not raw:continue
        x=[(b[1]==b[2]==0 and a[1]>20. and c[1]>20. and abs(a[1]-c[1])<2.
                 and 0<c[0]-b[0]<20.e6 and 0<b[0]-a[0]<20.e6)for a,b,c in zip(raw,raw[1:],raw[2:])]
        totals.append((len(raw),sum(x)))
    return dict(files=len(totals),rows=sum(t[0]for t in totals),isolated=sum(t[1]for t in totals),
                affected=sum(t[1]>0 for t in totals))
def replace(model,net,u,stamp,w,expected,kind):
    sim=Replay(model,net,natural=True) if kind=='candidate' else None
    if sim is None:model.reset_history()
    cmd=[];times=[];seen=[];pre=[];scores={}
    hd=hashlib.sha256()
    for j,(start,args,m,src)in enumerate(scan(1)):
        pix,req,h,seq=args
        hd.update(pix.tobytes())
        for t,row in zip(h,req['state_rows']):
            if t==stamp:
                assert row[6]==0
                row[6]=w
                seen.append(j)
        if m['stamp']==stamp:
            assert req['q'][6]==0
            req['q'][6]=w
        if sim:
            y,trace=sim.step(*args)
        else:
            y=model.predict_window(*args)
            if j==u:scores=dict(original=src['plan']['pick4_logits'],replaced=model.trace['pick4_logits'])
        cmd.append(float(y[6]))
        times.append((m['mono_ns']-start)*1.e-9)
        if j<u:pre.append(np.abs(expected[j]-np.asarray(y)).max())
    assert max(pre)<.00002 and seen[0]==u and len(seen)==7
    assert hd.hexdigest()==read(D/'result.json')['field'][1]['image_hash']
    z=np.array(cmd)
    return dict(model=kind,windows=len(z),replaced=len(seen),prefix_error=max(pre),index=u,
      differences=np.flatnonzero(z!=expected[:,6]),events=decisions(z,times),fourth=scores)
@torch.inference_mode()
def main():
    init();torch.set_num_threads(1)
    mark=station()
    p,d=record(1)
    r=[a for a in rows(p) if a.get('sent')]
    u,=[i for i,a in enumerate(r) if a['q'][6]==0.]
    assert u==735
    t=r[u]['gripper_at_image']['stamp_ns']
    m=read(d/'pika_motor_history.json')['rows'];j,=[k for k,a in enumerate(m)if a[0]==t]
    a,b,c=m[j-1:j+2]
    assert a[1]==c[1]==r[u]['measured_at_send'][6] and b[1]==b[2]==0.
    v=dict(np.load(D/'motion_1.npz'))
    assert v['obs'][u]==0. and sha(D/'motion_1.npz')==read(D/'motion_field.json')['trials'][1]['private_digest']
    model=JointView(read(S/'profiles.json')[ID]);net=chosen('motion')
    with torch.jit.optimized_execution(False):
        reports=[replace(model,net,u,r[u]['stamp'],a[1],v[k],k)for k in ('base','candidate')]
    result=dict(utc=stamp(),index=u,raw_gap_ms=[(t-a[0])*1.e-6,(c[0]-t)*1.e-6],mm=[a[1],b[1],c[1]],
        status=[a[5],b[5],c[5]],measured_at_send=r[u]['measured_at_send'][6],n=isolated(),reports=reports,
        station=station(),source=sha(Path(__file__)),parent=sha(D/'result.json'),writes=0,installed=False)
    assert mark==result['station']
    save('single_sensor',result)
    print(json.dumps(result,default=js))
if __name__=='__main__':main()