import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from inputs import *
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
D=Path.cwd()
def dump6(name,v):
 (D/name).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1))
from candidate import Adapt,Correction
from i1_native_can import bounded_i1_target
from i2_m5_motion import blend_target,OpenObserver
from load_audit import angle,ang
from scipy.spatial.transform import Rotation
bank=dict(np.load(Path(sys.argv[2])/'bank.npz'))
grasp=Rotation.from_matrix(fk(state[[m['close'] for m in train],:6].astype(float))[1]).mean()
place=fk(state[[m['second'][-1]for m in train],:6].astype(float))[0]
def brief(v):return round(float(v),5)

def preserve(prev,out,q,request,weight):
    # Project away the reverse part of the limited step. Use the observed
    # pose as the reference of the requested displacement (receding horizon).
    if weight==0:return out
    start=prev[:6]
    end=out-start
    x=fk(np.vstack([start,start+np.diag(end),q[:6],request[:6]]))[0][:,1]
    goal=x[-1]-x[-2]
    contrib=(x[1:7]-x[0])*np.sign(goal)
    losses=np.minimum(contrib,0.)
    bad=max(0.,-sum(contrib))
    # A smooth one-dimensional least-squares redistribution, within
    # each already accepted step, retaining the other axes.
    reduce=np.clip(-losses*(bad+.15*min(abs(goal),bad))/(losses@losses+1e-9),0.,1.)
    return start+end*(1-weight*reduce*np.exp(-.5*(np.rad2deg(start-q[:6])/2.)**2))

def stream(k,mode):
    f=F[k-1]
    _,st,a,h=get(f)
    data=dict(np.load(f'run{k}.npz'))
    t,q,p,ids,offsets,orig,prev,dt,meas=[data[x]for x in ['t','q','p','starts','offsets','orig','prev','dt','measured']]
    assert rd(D/'frozen.json')['runs'][k-1]['hash']==hashlib.sha256(f.read_bytes()).hexdigest()
    base=mode=='base'
    clean=mode!='base'
    raw,kind,phase=(data[x] for x in (['clean','kind','phase'] if clean else ['nominal','kk','ph']))
    xyz=fk(q[:,:6])[0]
    sent=[];pred=[];gaps=[];scores=[];weight=[];replans=[];diff=[];speed=[];logic=[]
    local=[]
    for index,(i,end) in enumerate(zip(ids,np.r_[ids[1:],len(t)])):
        ob=q[i].astype('f').astype(float)
        if index==0 or data['reset'][index]:
            ctl=(Adapt if mode in ['candidate','view']else Correction)(bank,ob,rgb(f,h[i]))
            scores.append([int(i),field(getattr(ctl,'aff',[0]*4)),brief(ctl.bias)])
        z=ctl.plan(ob,raw[index],data['wrist'][index],kind[index],phase[index])
        # Original blend already checks for loss of Cartesian direction.
        # Remove visual weighting from that blend during approach.
        w=ctl.urgency
        if mode in ['candidate','direction']:
            w=max(w,(phase[index][0]+phase[index][1])*kind[index][0])
        weight.append(w)
        begin=prev[:6]
        localprev=np.asarray(st["initial"]) if not i else orig[i-1]
        start=localprev[:6]
        for l in range(i,end):
            request=z[offsets[l]]
            measured=meas[l]
            gaps.append(abs(np.rad2deg(prev[:6]-measured[:6])).max())
            u=bounded_i1_target(request,measured,prev,dt[l],b3_tracking=True,arm_only=True)
            out=np.asarray(blend_target(request,prev,u,w))
            if mode in ['candidate','direction']:out=preserve(prev,out,q[l],request,w)
            if index<4:
                point=bounded_i1_target(request,measured,localprev,dt[l],b3_tracking=True,arm_only=True)
                point=np.asarray(blend_target(request,localprev,point,w))
                if mode in ['candidate','direction']:point=preserve(localprev,point,q[l],request,w)
                localprev=np.r_[point,request[6]]
            speed.append(abs(np.rad2deg(out-prev[:6])).max()/min(.05,dt[l]))
            ctl.acknowledge(request[6])
            prev=np.r_[out,request[6]]
            pred.append(request);sent.append(prev)
            logic.append(ctl.retry)
        if index<4:local.append((fk(localprev[:6])[0]-fk(start)[0])[1])
        replans.append((fk(prev[:6])[0]-fk(begin)[0])[1])
    pred=np.array(pred);sent=np.array(sent)
    if base:
        assert abs(pred-p).max()<1e-6
        assert abs(sent[:,:6]-orig[:,:6]).max()<1e-6,abs(sent[:,:6]-orig[:,:6]).max()
    assert np.array_equal(pred[:,6],p[:,6])
    assert max(speed)<24.0001
    coord,rot=fk(sent[:,:6])
    org=fk(orig[:,:6])[0]
    ref=fk(np.array(st['initial'])[:6])[0]
    shifted=np.linalg.norm(coord-org,axis=1)
    r=dict(local=field(local),reg=scores,w=field(weight[:5]),dy=field(replans[:5]),y1=brief(coord[np.searchsorted(t,1.),1]-ref[1]),gap=brief(max(gaps)),speed=brief(max(speed)),maxchange=brief(shifted.max()),peak=int(shifted.argmax()),late=brief(shifted[330:].max()) if len(t)>330 else None)
    if k==1:
        retry=[]
        for l in (145,158,268,282):
            delta=Rotation.from_matrix(rot[l]).inv()*grasp
            retry.append([l,field(coord[l]),brief(np.rad2deg(delta.magnitude())),brief(logic[l])])
        r['retry']=retry
    if k==4:
        r['repaired']=[[i,brief(max(np.linalg.norm(fk(pred[i:i+8,:6])[0]-fk(p[i:i+8,:6])[0],axis=1))),brief(shifted[i:i+8].max())] for i in [77,253]]
    return r

if __name__=='__main__':
    from traceback import print_exc
    results=[]
    for k in range(1,5):
        group={}
        for mode in ['candidate','base','clean','direction','view']:
            try:group[mode]=stream(k,mode)
            except Exception as e:
                print(k,mode,str(e)[:150],flush=True);print_exc()
        results.append(group)
        dump6('compare.json',results)
        print(k,list(group),flush=True)
