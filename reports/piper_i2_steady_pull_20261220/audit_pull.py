"""Offline replay at fixed logged observations, never an estimate of real forces."""
from reencode import *
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated, split_goal
from i2_m5_motion import blend_target
import ast

def use_mapping():
    # Load only the three pure functions used by I2 for binary conversion.
    src=ast.parse((STATION/'runner.py').read_text())
    names=['pika_close_mm','pika_open_mm','pika_binary_goal']
    fs=[stmt for stmt in src.body if isinstance(stmt,ast.FunctionDef) and stmt.name in names]
    constants=[stmt for stmt in src.body if isinstance(stmt,ast.Assign) and any(
       isinstance(i,ast.Name)and i.id.startswith('I1_PIKA_')for i in stmt.targets)]
    scope={}
    exec(compile(ast.Module(body=constants+fs,type_ignores=[]),'<mapping>','exec'),scope)
    return scope['pika_binary_goal']
binary=use_mapping()
def projected(rec,ar):
    # Same previous dispatch and measured feedback for both networks.
    u=np.array([r['sent']for r in rec.sent])
    prev=np.vstack((rec.initial['initial'],u[:-1]))
    t=np.asarray([r['mono_ns']for r in rec.sent],dtype=np.int64)
    dt=np.diff(t,prepend=rec.initial['mono_ns'])/1.e9
    goals=numpy(ar['p'])
    a=[];last=None
    for j,row in enumerate(rec.sent):
        req=goals[j].tolist()
        q=row['q'];m=row['measured_at_send']
        v=prev[j].tolist()
        part=bounded_i1_target(req,m,v,dt[j],b3_tracking=True,arm_only=True)
        w=float(ar['m5'][j])
        out=coordinated(v,blend_target(req,v,part,w),q,req,w)
        last=split_goal(binary(P,req[6],m[6]),last,int(ar['phase'][j]),P['field_m6']['cube_mm'])
        a.append([*out,last])
    return np.asarray(a),prev
def norm(a):return np.linalg.norm(a,axis=1)
def count(v):return int(v.sum())
def longest(v):
    ids=np.flatnonzero(~v)
    return int((np.diff(np.r_[-1,ids,len(v)])-1).max())
def stats(a):
    x,y,z=a.T
    sz=norm(a)
    win=(y< -2)&(abs(x)<2)&(abs(z)<2)
    return dict(n=len(a),avg=rnd(a.mean(0)),abs=rnd(abs(a).mean(0)),
         p90_abs=rnd(np.percentile(abs(a),90,axis=0)),range_z=rnd([min(z),max(z)]),range_x=rnd([min(x),max(x)]),
         move=rnd(sz.mean()),out=count(y<0),out2=count(y< -2),side=count(abs(x)>2),
         down=count(z< -2),up=count(z>2),up5=count(z>5),aligned=count(win),
         longest_down=longest(z< -2),longest_side=longest(abs(x)>2),longest_aligned=longest(win))
def ref_offsets(m):
    q=np.array([row['q'][:6]for row in m.sent]);x=fk(q)[0]
    c=next(j for j,r in enumerate(m.sent) if r['sent'][6]==5)
    return x[:c+1]
def gains(near,x,v,reference):
    band=near[(x[near,1]>=130)&(x[near,1]<=170)]
    f=abs(x[band,None,1]-reference[None,:,1]).argmin(1)
    d=x[band,0]-reference[f,0];a=d+v[band,0]
    def report(mask):
        return [int((abs(a[mask])<abs(d[mask])).sum()),int(mask.sum())]
    return dict(negative=report(d< -5),positive=report(d>5),pre_up5=count(v[near,2]>5),
                pre_forward=count(v[near,1]>0),near_n=len(band))
def book(rec,i,nets,ref):
    n=len(rec.sent);ind=np.arange(n)
    q,u,m=[np.asarray([r[k]for r in rec.sent])for k in ('q','sent','measured_at_send')]
    currents=np.array([r['gripper_at_image']['current_ma']for r in rec.sent])
    x,R=fk(q[:,:6]);mx=fk(m[:,:6])[0]
    c=int(np.flatnonzero(u[:,6]==5.)[0])
    k=int(np.flatnonzero((u[:,6]==5.)&(q[:,6]<16.)&(currents< -800))[0])
    end=next((j for j in range(k,n) if u[j,6]==55),n)
    loss=next((j for j in range(k,end)if q[j,6]<6),end)
    # Use recorded evidence to align both policies, never the candidate outputs.
    hd=np.arange(k,loss)
    tail=np.arange(loss,end)
    a=next((j for j in hd if x[j,1]<170),loss)
    h=next((j for j in hd if x[j,1]<100),loss)
    middle=np.arange(a,h) if h<loss else np.array([],int)
    width20=next((j for j in range(end,n)if q[j,6]>=20),n)
    width50=next((j for j in range(end,n)if q[j,6]>=50),n)
    early=np.arange(c)
    late=early[x[early,1]>160]
    max50=next((j for j in hd if x[k,1]-x[j,1]>=50),loss-1)
    subsets=dict(approach=early,near=late,closing=np.arange(c,k),gripped=hd,
                first50=np.arange(k,max50+1),middle=middle,slip=tail,
                opening20=np.arange(end,width20),opening50=np.arange(end,width50),
                departing=np.arange(width50,min(width50+28,n)))
    segments={key:value for key,value in subsets.items()if len(value)}
    def movement(v):
        phases=np.flatnonzero(np.diff(u[:,6])!=0)+1
        assert len(phases)==5
        cuts=[0,*phases,n-3]
        desc=['approach','handle','to_cube','carry','return','close']
        res={}
        for l,r,key in zip(cuts,cuts[1:],desc):
            truth=x[l+3:r+3]-x[l:r]
            pred=v[l:r]
            move=norm(truth)>1
            ok=(truth*pred).sum(1)>0
            sign=truth[:,1]< -2
            res[key]=dict(n=int(r-l),moving=count(move),ok=count(move&ok),
                error=rnd(norm(truth-pred).mean()),out=[count(sign&(pred[:,1]<0)),count(sign)])
        return res
    out={};curve=[];full=[]
    for label,data in nets.items():
        p=numpy(data['p'])
        calc,prev=projected(rec,data)
        baseline=(label=='steady')
        e=float(abs(u[:,:6]-calc[:,:6]).max())
        if i<5 and baseline:
            assert e<1.e-10,(i,e)
            assert np.array_equal(calc[:,6],u[:,6])
        if baseline:first=calc
        else:assert np.array_equal(first[:,6],calc[:,6])
        pred,Rp=fk(p[:,:6])
        sent=fk(calc[:,:6])[0]
        old=fk(prev[:,:6])[0]
        raw=pred-x;delta=sent-mx;prevdelta=sent-old
        change=sent-x
        angle=np.degrees(np.arccos(np.clip(((Rp*R).sum((1,2))-1)*.5,-1.,1.)))
        curve.append(np.c_[raw,delta,prevdelta,angle])
        full.append(raw)
        def group(ix):
            return dict(raw=stats(raw[ix]),dispatch=stats(delta[ix]),command_step=stats(prevdelta[ix]),
                 from_image=stats(change[ix]),angle_mean=rnd(angle[ix].mean()),angle_max=rnd(angle[ix].max()),
                 mapped_change=rnd(norm(sent[ix]-pred[ix]).mean()))
        out[label]=dict(sections={z:group(box)for z,box in segments.items()},
              near=gains(early,x,raw,ref),motion=movement(raw) if i==5 else None,
              jaw_changes=(np.flatnonzero(np.diff(calc[:,6])!=0)+1).tolist(),
              jaw_sequence=[float(v)for v in calc[np.r_[0,1+np.flatnonzero(np.diff(calc[:,6])!=0)],6]],
              sent_error=e if baseline and i<5 else None)
    actual=np.stack([v['stamp'] for v in rec.sent])
    stamp=(actual-rec.sent[c]['pika_17_dispatch']['usb_written_ns'])/1e9
    return dict(id=i,stamp=SOURCES[i][0],n=n,windows={l:[int(v[0]),int(v[-1])+1] for l,v in segments.items()},
       indices=[c,k,loss,end,width20,width50],both=out,approach_drift=rnd(norm((full[1]-full[0])[early]).mean())),rnd(np.column_stack((stamp,*curve,q[:,6],u[:,6])),5)
def main(which='selected'):
    init(False)
    names=['baseline',which]
    rez=read(D/(which+'_reproduction.json'))
    reference=ref_offsets(Recorded(5))
    stats=[];curves=[]
    for i in range(6):
        for k in names:
            assert sha(D/('private_'+k+'_%d.pt'%i))==rez['replay'][k][i]['hash']
        nets={'steady':cache('baseline',i),'candidate':cache(which,i)}
        result,curve=book(Recorded(i),i,nets,reference)
        print(i,result['indices'],[x['sections']['gripped']['raw']['avg']for x in result['both'].values()],flush=True)
        stats.append(result);curves.append(curve)
    save(which+'_curves_private.json',curves)
    save(which+'_comparison_private.json',dict(profiles=stats,weight=read(D/(which+'_artifact.json'))['weight'],
            checks={k:sha(STATION/k)for k in ('bus.py','i1_native_can.py','i2_m5_motion.py','i2_m6_motion.py','runner.py')},
            station_ok=unchanged(),at=clock()))
if __name__=='__main__':main(*sys.argv[1:])
