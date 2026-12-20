"""Offline paired diagnostic on historical windows. No device I/O or parameter updates."""
from pathlib import Path
import cv2, torch, numpy as np
import sys, json, hashlib, importlib.util
from functools import lru_cache
cv2.setNumThreads(1)
torch.set_num_threads(2)
station=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(station))
from i1_eef_ik import fk
from catalog import catalog
from geometry import paths
profile=catalog()['I2-MLR-IFA-E15-A23-20261218']
release=station.parent/'offline_training/i2_e15_a23_latency_20261220'
source=release/'backup/ready_predictor.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
meta=json.loads((release/'release.json').read_bytes())
assert sha(source)==meta['before'] and sha(station/'ready_predictor.py')==meta['after']
spec=importlib.util.spec_from_file_location('unoptimized',source)
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

@lru_cache(maxsize=2100)
def picture(p):
    x=cv2.imread(str(p))
    assert x.shape==(144,384,3)
    return np.stack(np.hsplit(cv2.cvtColor(x,cv2.COLOR_BGR2RGB),2))

class Log:
    def __init__(self,n):
        file=paths[n]
        self.folder=file.with_suffix('')
        self.rows=[json.loads(v)for v in file.open('rb') if b'"sent":' in v]
        self.q=np.array([v['q']for v in self.rows])
        self.x=fk(self.q[:,:6])[0]
        self.close=next(i for i,v in enumerate(self.rows)if v['sent'][6]==5)
        self.limit=len(self.rows) if n<2 else self.close+16
        self.index={}
        for v in (self.folder/'inputs.jsonl').open('rb'):
            if b'"mode_at_query": "execute"' not in v: continue
            it=json.loads(v)
            self.index[it['stamp']]=it
            if it['stamp']==self.rows[self.limit-1]['stamp']:break
        assert all(z['stamp']in self.index for z in self.rows[:self.limit])

    def args(self,i):
        r=self.index[self.rows[i]['stamp']]
        w=r['window']
        pix=np.stack([picture(self.folder/x['images']['model'])for x in w])
        query=dict(q=r['q'],state_rows=r['plan']['state_rows'],execution=1,mode_at_query='execute')
        return pix,query,r['history'],[tuple(x['cameras'][a]['sequence']for a in ('external','wrist'))for x in w]

def rnd(x,n=4):return np.asarray(x,dtype=float).round(n).tolist()
def describe(x):
    x=np.array(x)
    return dict(n=len(x),lift_5=int((x[:,2]>5).sum()),down=int((x[:,2]<0).sum()),mean_mm=rnd(x.mean(0)),median_mm=rnd(np.median(x,axis=0)))
def motion(y,q):
    return fk(np.array(y[:6]))[0]-fk(np.asarray(q[:6]))[0]

@torch.inference_mode()
def main():
    model=original.I2Ready(profile)
    core=model.core
    actual={n:Log(n) for n in (0,1,5,6,7,8,9)}
    info={}
    spans={}
    for n,D in actual.items():
        model.reset_history()
        delta=[];comp=[];logit=[];cand=[];changes=[0]*5;goals=[]
        for j,z in enumerate(D.rows[:D.limit]):
            pred=model.predict_window(*D.args(j))
            data=D.index[z['stamp']]['plan']
            assert model.trace['ready']
            if n<2:
                for k,diff in enumerate([pred[:6]!=z['p'][:6],pred[6]!=z['p'][6],
                    model.trace['component']!=data['component'],model.trace['m6_stage']!=data['m6_stage'],
                    model.trace['jaw_logits']!=data['jaw_logits']]):
                    changes[k]+=int(diff)
            goals.append(pred[6])
            mu,_,raw=core.net.policy_head.head.forward_fn(core.latent.expand(10,-1).contiguous())
            prob=raw[0].softmax(-1).cpu().numpy()
            means=mu[0].cpu().numpy()*core.units+np.asarray(core.trace['state_rows'][-1])
            mode=core.trace['component']
            assert mode==int(prob.argmax())
            assert np.max(np.abs(means[mode,:6]-np.array(pred[:6])))<1e-6
            md=fk(means[:,:6])[0]-D.x[j]
            comp.append(mode);logit.append(prob);cand.append(md);delta.append(md[mode])
        delta=np.array(delta);logit=np.array(logit);cand=np.array(cand)
        k=next((i for i,v in enumerate(goals) if v<50),None)
        report=dict(n=D.limit,first_close=k,reference_close=D.close,real_feed_disagreements=changes if n<2 else None)
        if n<2:
            assert sum(changes)==0,changes
            i=next(j for j in range(1,D.close) if comp[j-1]==1 and comp[j]==2 and delta[j,2]>5)
            stop=next(j for j in range(i+1,D.close) if comp[j]!=2)
            sel=np.arange(i,stop)
            spans[n]=sel
            report.update(index=i,last=stop-1,chosen=describe(delta[sel]),alt1=describe(cand[sel,1]),
                start_pose=rnd(D.x[i]),from_previous_mm=rnd(delta[i-1]),
                top2_jumps=[dict(idx=j,p1=rnd(logit[j,1]),p2=rnd(logit[j,2]),
                        d1=rnd(cand[j,1]),d2=rnd(cand[j,2]))for j in (i-1,i,i+1,stop-1)],
                p2_range=rnd(np.percentile(logit[sel,2],[0,50,100])))
        else:
            sel=np.where((D.x[:D.close,1]>=159)&(D.x[:D.close,1]<=179))[0]
            report.update(approach=describe(delta[sel]),modes=dict(__import__('collections').Counter(comp[j] for j in sel)))
        info[n]=report
    swaps=[]
    for n,idx in spans.items():
        a=actual[n]
        blocks=[]
        for r in [5,6,7,8,9]:
            b=actual[r]
            mult=[]
            for j in idx:
                m=int(np.argmin(abs(b.x[:b.close,1]-a.x[j,1])))
                pa,qa,ts,seq=a.args(j)
                pb,qb,_,_=b.args(m)
                row=[]
                for mask in range(8):
                    images=pa.copy()
                    if mask&1:images[:,0]=pb[:,0]
                    if mask&2:images[:,1]=pb[:,1]
                    query=qb if mask&4 else qa
                    y=core.predict_window(images,query,ts,seq)
                    d=motion(y,query['q'])
                    row.append([*d,core.trace['component']])
                mult.append(row)
            blocks.append(mult)
        arr=np.array(blocks)
        def summary(data):
            out={}
            for mask in range(8):
                cur=data[:,:,mask,:].reshape(-1,4)
                out[mask]=describe(cur[:,:3])
                out[mask]['mode2']=int(np.sum(cur[:,3]==2))
            return out
        swaps.append(dict(log=n,one=summary(arr[:1]),five=summary(arr)))
    out=dict(old=sha(source),live=sha(station/'ready_predictor.py'),runs=info,ablation=swaps,
        peak_mib=int(torch.cuda.max_memory_reserved()/1048576))
    print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
