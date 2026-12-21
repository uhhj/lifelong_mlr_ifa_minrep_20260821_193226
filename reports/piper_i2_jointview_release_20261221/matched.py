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
    def score(z):return z[:,2]-z[:,:2].max(1)
    ans={}
    def add(name,z):
        v=score(z)
        ans[name]={}
        for label,(lo,hi)in spans.items():
            vals=v[lo:hi]
            pos=np.flatnonzero(vals>0)
            ans[name][label]=dict(n=len(vals),open=len(pos),first=int(pos[0]+lo)if len(pos)else None,
                median=round(float(np.median(vals)),5),max=round(float(vals.max()),5))
    add('matched',base);add('before_retain',evaluate(rawonly=True));add('zero_held_features',evaluate(a=torch.zeros_like(a)))
    for age in [2.,3.,7.,14.,22.]:
        add('age_%g'%age,evaluate(t=m[:,2]+age))
    def asdev(y):return torch.tensor(y,dtype=torch.float32,device='cuda')
    def state_change(name,obs):
        ox=x.clone();of=f.clone();ox[:,-56:]=asdev(obs.reshape(-1,56))
        loc=obs[:,-1,:6]
        v=fk(loc)[0]-fk(obs[:,0,:6])[0]
        z=feats(fk(loc)[0],v,obs*([1.]*6+[1000.]),np.zeros((len(q),4)),np.zeros((len(q),2)))
        ids=[3,4,5,*range(10,21),25]
        of[:,ids]=asdev((z[:,ids]-cn[ids])/sd[ids])
        ox[:,1539:1542]=of[:,3:6]
        add(name,evaluate(ox,of))
    state_change('identity',q.copy())
    for width in [9.3,10.,13.8,18.5]:
        obs=q.copy();obs[:,:,6]=width/1000
        state_change('width_%g'%width,obs)
    for r in [198,205,210,212]:
        donor=ref['x'][r];df=ref['f'][r]
        qr=array(donor[-56:]).reshape(8,7)
        obs=q.copy();obs[:,:,:6]+=qr[:,:6]-qr[-1,:6]
        state_change('motion_%d'%r,obs)
        ox=x.clone();of=f.clone()
        ox[:,:1536]=donor[:1536];ox[:,2054:4102]=donor[2054:4102]
        of[:,26:]=df[26:]
        add('image_features_%d'%r,evaluate(ox,of))
        ox=x.clone()
        ox[:,1542:2054]=donor[1542:2054]
        add('latent_%d'%r,evaluate(ox))
        add('all_features_%d'%r,evaluate(donor[None].expand_as(x).contiguous(),df[None].expand_as(f).contiguous()))
    # Identity reconstruction using the recorded observations before any perturbation.
    recorded=info.pop('logged')
    delta=np.max(abs(base-recorded))
    info['disagreements']=int((recorded.argmax(1)!=base.argmax(1)).sum())
    info['matching_class']=bool(np.array_equal(recorded.argmax(1),base.argmax(1)))
    info['worst_index']=int(abs(base-recorded).max(1).argmax())
    info['worst']=np.round(np.c_[base,recorded][info['worst_index']],5).tolist()
    info.update(max_batch_error=float(delta),sensitivity=ans)
    return info
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.35)
    ref=lib/'record5.pt'
    assert digest(ref)==json.loads((lib/'records.json').read_bytes())['records'][5]['sha']
    ref=torch.load(ref,map_location='cuda',weights_only=True)
    model=JointView(cfg)
    output=[]
    with torch.jit.optimized_execution(False):
        for key,n,spans in [('20261221_144800',561,dict(early=(161,220),pull=(220,284),late=(284,560),edge=(560,561))),('20261221_144937',899,dict(early=(236,302),pull=(302,350),late=(350,899)))]:
            a,info=loadrun(model,key,n)
            p,=logs.glob(key+'_*'+ID+'.jsonl')
            by={u['stamp']:u for u in rows(p.with_suffix('')/'inputs.jsonl') if u.get('mode_at_query')=='execute'}
            z=[by[u['stamp']]['plan']['jaw_logits']for u in rows(p)if u.get('sent')]
            info['logged']=np.asarray(z[:n])
            output.append(measures(model,ref,a,info,spans))
    print(json.dumps(dict(runs=output,peak_mib=torch.cuda.max_memory_reserved()//1048576)))
if __name__=='__main__':main()
