"""Where does the frozen Retain head first release on demonstrations? Matched-history ablations."""
import sys,torch,json,numpy as np
from pathlib import Path
s,models=map(Path,sys.argv[1:3]);sys.path.insert(0,str(s))
from catalog import WORK,digest
from i2_cube_m3 import feats
from i1_eef_ik import fk
cfg=json.loads((s/'profiles.json').read_bytes())['I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-JointView900-20261221']
def model(key):
    e=cfg[key];p=WORK/e['path']
    assert digest(p)==e['sha256']
    return torch.jit.load(str(p),map_location='cuda').eval()
@torch.inference_mode()
def test(sp,base,delta):
    path=models/('frozen_'+sp+'.pt')
    assert digest(path)==json.loads(path.with_suffix('.json').read_bytes())['private']
    b=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    keys=b['j'].numpy();ep=b['ep'].numpy();codes=b['code'].numpy()
    events=b['edges'].numpy();ok=b['valid'].numpy();ref=[];rows=[];covered=0
    for i,(c,r,*_)in enumerate(events):
        idx=np.flatnonzero((ep==i)&(keys>=c-15)&(keys<=r+34))
        hold=idx[codes[idx]==0]
        if len(hold)==0: continue
        a=hold[0];drop=idx[(idx>a)&(codes[idx]==2)]
        if not len(drop):continue
        d=drop[0];covered+=1
        if not ok[d]:continue
        j=idx[np.argmin(abs(keys[idx]-r))]
        ref.append([int(a),int(d),int(j),int(d-1)])
        rows.append(dict(offset=int(keys[d]-r),elapsed=round((int(b['stamp'][d])-int(b['stamp'][a]))*1.e-9,5),
                         at_label=bool(keys[j]==r and ok[j]),valid_previous=bool(ok[d-1] and keys[d]-keys[d-1]==1)))
    ref=np.array(ref)
    t=ref[:,1];valid=np.nonzero([x['valid_previous']for x in rows])[0]
    m,n=len(rows),len(valid)
    norm=dict(np.load(WORK/cfg['cube_m3']['path']/'norm.npz'))
    mu,sigma=norm['center'],norm['scale']
    def test_step(idx):
        X,F,T,M=[b[k][idx].cuda()for k in ('x','f','t','before')]
        q=X[:,-56:].cpu().numpy().reshape(-1,8,7).astype(float)
        loc=fk(q[:,-1,:6])[0]
        goal=(F[:,6:8].cpu().numpy()*sigma[6:8]+mu[6:8])*45+loc[:,:2]
        def forward(x=X,f=F):
            _,route,raw=base(x,f,T,M)
            st,_,z=delta(x,f,T,M,route,raw)
            return (st[:,0]==2).cpu().numpy()
        def state(obs):
            x=X.clone();f=F.clone()
            x[:,-56:]=torch.as_tensor(obs.reshape(-1,56),device='cuda',dtype=X.dtype)
            pos=fk(obs[:,-1,:6])[0];vel=pos-fk(obs[:,0,:6])[0]
            z=feats(pos,vel,obs*([1.]*6+[1000.]),np.zeros((len(obs),4)),goal)
            ids=[*range(21),25]
            f[:,ids]=torch.as_tensor((z[:,ids]-mu[ids])/sigma[ids],device='cuda',dtype=X.dtype)
            x[:,1536:1542]=f[:,:6]
            return forward(x,f)
        baseline=forward()
        assert np.array_equal(baseline,codes[idx]==2)and np.array_equal(state(q),baseline)
        ans=dict(valid=len(idx),original=int(baseline.sum()))
        v=q.copy();v[:,:,6]=q[:,[-1],6]
        ans['hold_last_width']=int(state(v).sum())
        v[:,:,6]=q[:,[0],6];ans['hold_first_width']=int(state(v).sum())
        v[:,:,6]=.010;ans['width_10']=int(state(v).sum())
        v=q.copy();v[:,:,:6]=q[:,[-1],:6];ans['pose_static']=int(state(v).sum())
        v[:,:,6]=.010;ans['static_10']=int(state(v).sum())
        ans['median_width']=float(np.median(q[:,-1,6])*1000)
        ans['median_width_change']=float(np.median(q[:,-1,6]-q[:,0,6])*1000)
        ans['median_motion']=np.median(loc-fk(q[:,0,:6])[0],axis=0).round(3).tolist()
        return ans
    mask=[x['at_label']for x in rows]
    return dict(episodes=len(events),with_release=covered,offset=np.percentile([x['offset']for x in rows],[0,10,50,90,100]).tolist(),
        elapsed=np.percentile([x['elapsed']for x in rows],[0,10,50,90,100]).tolist(),valid_release=m,
        annotated=test_step(ref[mask,2]),release=test_step(t),previous=test_step(ref[valid,3]))
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.30)
with torch.jit.optimized_execution(False):
    a,b=model('jaw_step'),model('retain_step')
    print(json.dumps({sp:test(sp,a,b)for sp in ('train','val')}))
