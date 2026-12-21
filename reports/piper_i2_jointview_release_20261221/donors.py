"""One-step, matched-history sensitivity only. Uses recorded observations and no device objects."""
import sys,json,hashlib
from pathlib import Path
import torch,cv2,numpy as np
from functools import lru_cache
s,logs,lib=map(Path,sys.argv[1:4])
sys.path.insert(0,str(s))
from jointview_predictor import JointView
from catalog import WORK,digest
from i1_eef_ik import fk
from i2_cube_m3 import feats
ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-JointView900-20261221'
cfg=json.loads((s/'profiles.json').read_bytes())[ID]
def rows(p):return [json.loads(line)for line in p.open('rb')if line.strip()]
@lru_cache(64)
def image(path):
    a=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    return np.stack(np.hsplit(a,2))
def array(t):return t.detach().cpu().numpy()
def loadrun(model,key,n):
    p,=logs.glob(key+'_*'+ID+'.jsonl');d=p.with_suffix('')
    moves=[u for u in rows(p)if u.get('sent')]
    r={u['stamp']:u for u in rows(d/'inputs.jsonl')if u.get('mode_at_query')=='execute'}
    model.reset_history()
    data=[];err=[];other=[]
    for j,m in enumerate(moves[:n]):
        inp=r[m['stamp']];win=inp['window'];tr=inp['plan']
        pix=np.stack([image(d/w['images']['model'])for w in win])
        seq=[tuple(w['cameras'][role]['sequence']for role in ('external','wrist'))for w in win]
        query=dict(q=inp['q'],state_rows=tr['state_rows'],execution=1,mode_at_query='execute')
        old=model.first.memory.clone()
        proposal=model.predict_window(pix,query,inp['history'],seq)
        pl=model.trace
        assert pl['ready'] and pl['pick4_active']==tr['pick4_active']
        assert proposal[6]==m['p'][6]
        err.append(float(np.max(np.abs(np.asarray(m['p'])-proposal))))
        other.append(float(np.max(np.abs(np.asarray(tr['jaw_logits'])-pl['jaw_logits']))))
        x,f,t,_=model.first._input()
        data.append(torch.cat([x,f,t[:,None],old,model.context.latest[:,35:]],1))
    assert max(err)<2e-5 and max(other)<.01,(max(err),max(other))
    return torch.cat(data),dict(rows=n,max_rad=max(err),max_logit=max(other),actions_equal=True)
def measures(model,ref,A,info,spans):
    x,f,t,m,a=torch.split(A,[4158,149,1,52,3],dim=1);t=t.flatten()
    norm=model.first.phase.norm
    cn=norm['center'];sd=norm['scale']
    q=array(x[:,-56:]).reshape(-1,8,7).astype(float)
    def evaluate(x=x,f=f,t=t,m=m,a=a,rawonly=False):
        route,raw=model.context.held(x.contiguous(),f.contiguous(),t.contiguous(),m.contiguous(),*a.T)
        st,_,out=model.context.residual(x,f,t,m,route,raw)
        return array(raw if rawonly else out)
    batch=evaluate()
    # Reproduce deployment batch size. Each alternative uses the same saved pre-action memory.
    template=[v[:1].clone().contiguous()for v in (x,f,t,m,a)]
    def predict():
        X,F,T,M,A=template
        route,raw=model.context.held(X,F,T,M,*A.T)
        _,_,out=model.context.residual(X,F,T,M,route,raw)
        return raw,out
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):predict()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):res=predict()
    def evaluate(x=x,f=f,t=t,m=m,a=a,rawonly=False):
        vals=[]
        for seq in zip(x,f,t,m,a):
            for buf,v in zip(template,seq):buf[0].copy_(v)
            graph.replay()
            vals.append(res[0 if rawonly else 1].clone())
        return array(torch.cat(vals))
    base=evaluate()
    info['batch_difference']=float(np.max(abs(batch-base)))
    info['batch_classes']=int((batch.argmax(1)!=base.argmax(1)).sum())
    recorded=info.pop('logged')
    assert np.max(abs(base-recorded))<.001 and np.array_equal(base.argmax(1),recorded.argmax(1))
    order=ref['edges'][:,1].numpy()
    ids=ref['j'].numpy()
    ok=ref['valid'].numpy()
    donors=np.flatnonzero(np.isin(ids,order)&ok)
    assert len(donors)==49 and len(set(ids[donors]))==49
    ii=np.linspace(spans['late'][0],spans['late'][1]-1,12).round().astype(int)
    idx=np.repeat(ii,len(donors))
    ix=np.tile(donors,len(ii))
    X,F,T,M,H=[v[idx]for v in (x,f,t,m,a)]
    refx=ref['x'][ix].cuda()
    reff=ref['f'][ix].cuda()
    q1=q[idx]
    q2=array(refx[:,-56:]).reshape(-1,8,7).astype(float)
    rec={}
    def test(label,ox=X,of=F,ht=H,tm=T,mm=M):
        result=evaluate(ox,of,tm,mm,ht)
        margin=result[:,2]-result[:,:2].max(1)
        y=(margin>0).reshape(len(ii),len(donors))
        rec[label]=dict(n=len(margin),open=int(y.sum()),minmax=[int(y.sum(0).min()),int(y.sum(0).max())],
              donors=int(y.any(0).sum()),at_each=y.sum(1).tolist(),median=round(float(np.median(margin)),5))
        if label=='matched' or label=='identity':assert np.max(abs(result-recorded[idx]))<.001
    test('matched')
    def tensor(v):return torch.as_tensor(v,device='cuda',dtype=X.dtype)
    goal=(array(F[:,6:8])*sd[6:8]+cn[6:8])*45+fk(q1[:,-1,:6])[0][:,:2]
    def substitute(name,obs):
        ox=X.clone();of=F.clone();ox[:,-56:]=tensor(obs.reshape(-1,56))
        loc=fk(obs[:,-1,:6])[0];vel=loc-fk(obs[:,0,:6])[0]
        z=feats(loc,vel,obs*([1.]*6+[1000.]),np.zeros((len(obs),4)),goal)
        ids=[*range(21),25]
        of[:,ids]=tensor((z[:,ids]-cn[ids])/sd[ids])
        ox[:,1536:1542]=of[:,:6]
        test(name,ox,of)
    substitute('identity',q1)
    z=q1.copy();z[:,:,6]=q2[:,:,6]
    substitute('width',z)
    z=q1.copy();z[:,:,6]=q2[:,[-1],6]
    substitute('constant_end_width',z)
    z=q1.copy();z[:,:,:6]=q1[:,[-1],:6]+q2[:,:,:6]-q2[:,[-1],:6]
    substitute('motion',z)
    z[:,:,6]=q2[:,:,6];substitute('motion_width',z)
    z=q1.copy();z[:,:,:6]+=q2[:,[-1],:6]-q1[:,[-1],:6]
    substitute('pose',z)
    z[:,:,:6]=q2[:,:,:6];substitute('motion_pose',z)
    substitute('all_explicit_state',q2)
    ox=X.clone();of=F.clone()
    ox[:,:1536]=refx[:,:1536];ox[:,2054:4102]=refx[:,2054:4102]
    of[:,26:]=reff[:,26:]
    test('image_features',ox,of)
    ox=X.clone();ox[:,1542:2054]=refx[:,1542:2054]
    test('latent_only',ox)
    test('all_input_features',refx,reff)
    test('duration_2s',tm=M[:,2]+2.)
    test('without_settle_cues',ht=torch.zeros_like(H))
    dz=fk(q2[:,-1,:6])[0]-fk(q2[:,0,:6])[0]
    dw=1000*(q2[:,7,6]-q2[:,0,6])
    act=fk(q1[:,-1,:6])[0]-fk(q1[:,0,:6])[0]
    info.update(reference_changes=int((dw>1.0).sum()/len(ii)),reference_median=np.median(dz,axis=0).round(3).tolist(),
        actual_median=np.median(act,axis=0).round(3).tolist(),indices=ii.tolist(),variants=rec)
    return info
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.35)
    ref=torch.load(lib.parent/'i2_settle_20261221'/'frozen_train.pt',mmap=True,map_location='cpu',weights_only=True)
    model=JointView(cfg)
    output=[]
    with torch.jit.optimized_execution(False):
        for key,n,spans in [('20261221_144800',561,dict(early=(161,220),pull=(220,284),late=(300,560),edge=(560,561))),('20261221_144937',899,dict(early=(236,302),pull=(302,350),late=(340,899)))]:
            a,info=loadrun(model,key,n)
            p,=logs.glob(key+'_*'+ID+'.jsonl')
            by={u['stamp']:u for u in rows(p.with_suffix('')/'inputs.jsonl') if u.get('mode_at_query')=='execute'}
            z=[by[u['stamp']]['plan']['jaw_logits']for u in rows(p)if u.get('sent')]
            info['logged']=np.asarray(z[:n])
            output.append(measures(model,ref,a,info,spans))
    print(json.dumps(dict(runs=output,peak_mib=torch.cuda.max_memory_reserved()//1048576)))
if __name__=='__main__':main()
