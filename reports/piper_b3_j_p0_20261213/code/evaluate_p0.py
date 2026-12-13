"""Lock on validation before scoring the held-out set. Self-feed only the policy's own intents."""
import json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import train5 as tr
from train5 import T, read, geom, OLD
from train_p0 import D,REF,memory
from score5 import predict,common,direction

def load(ds,epoch,base=False,smoke=False):
    run=REF if base else D
    pre=read(run/'preflight.json')
    if smoke:
        w=D/'smoke/ema.pt'
    else:
        status=read(run/'weights/status.json')
        assert status['stage']=='complete' and status['steps']==16050
        w=run/'weights'/f'ema_{epoch:03d}.pt'
        assert T.file_hash(w)==status['sha'][w.name]
    return tr.load_ema(ds,w,pre),T.file_hash(w)

def ratio(x):return x[0]/max(1,x[1])

def evaluate(ds,cache,split,epoch,base=False,smoke=False):
    model,h=load(ds,epoch,base,smoke)
    axis,_=direction(ds)
    episodes=cache.episodes(split)
    if smoke:episodes=episodes[:1]
    # Each valid starting frame is evaluated once in its own eight-frame stride.
    # A gap breaks prior intent history. No ground truth is fed to the policy.
    lanes=[]
    for e in episodes:
        bases=e["bases"]
        for offset in range(8):
            ids=bases[(bases-bases[0])%8==offset]
            lanes.append(dict(ep=e,offset=offset,ids=ids,prior=[],results=[]))
    for step in range(max(len(l['ids']) for l in lanes)):
        active=[l for l in lanes if step<len(l['ids'])]
        for first in range(0,len(active),16):
            part=active[first:first+16]
            ids=np.array([l['ids'][step] for l in part])
            images=np.stack([cache.history(l['ep'],i) for i,l in zip(ids,part)])
            obs=ds.inputs[ids].copy()
            assert (obs[:,:6]==0).all()
            for n,(i,l) in enumerate(zip(ids,part)):
                if step and i!=l['ids'][step-1]+8:l['prior']=[]
                if not base:obs[n,:4]=memory(l['prior'])
            xyz,R,cls=predict(model,images,ds.state[ids],obs)
            target,Q=geom.fk(ds.command[ids+7,:6].astype(float))
            current=geom.fk(ds.state[ids,:6].astype(float))[0]
            expected=(target-current)[:,:2]@axis
            actual=(xyz[:,-1]-current)[:,:2]@axis
            err=np.linalg.norm(xyz[:,-1]-target,axis=1)
            ang=geom.rotation_deg(R[:,-1],Q)
            for n,(i,l) in enumerate(zip(ids,part)):
                closed=np.isin(cls[n],[1,2])
                l['prior'].extend(closed.tolist())
                l['results'].append((int(i),float(expected[n]),float(actual[n]),float(err[n]),float(ang[n]),closed))
    episodes_out=[]
    for e in episodes:
        m=ds.markers[e['j']]
        a,b,c,r=m['start'],m['stop'],m['close'],m['release']
        assert m['split']==split
        end_err=[];approach=[];rot=[];pull=[];starts=[];lanes_out=[]
        for l in lanes:
            if e is not l['ep']:continue
            decision=np.full(b-a,-1,int)
            hits=[];pairs=[];prior=None
            for idx,expected,proj,err,ang,closed in l['results']:
                j=idx-a
                decision[j:j+8]=closed
                starts.append(idx)
                end_err.append(err);rot.append(ang)
                if idx+7<=c:approach.append(err)
                if c<=idx and idx+7<=r:pull.append(err)
                # Original J test definition for all-closed initiation.
                hit=bool(proj>5 and closed.all())
                if m['hold']<=idx<m['pull10'] and expected>5:hits.append(hit)
                eligible=(m['hold']<=idx<r-7 and expected>5 and ds.valid[idx:idx+8].all())
                if prior is not None and prior[0]+8==idx and prior[1] and eligible and prior[0]<m['pull50']:
                    pairs.append(bool(prior[2] and hit))
                prior=idx,eligible,hit
            valid=(decision>=0)&ds.valid[a:b]
            z=decision==1
            # As in the earlier evaluation, require three adjacent predictions to time each event.
            close_span=common.spans(z&valid,ds.gap[a:b],3)
            pc=close_span[0][0] if close_span else None
            released=common.spans((~z)&valid&(np.arange(b-a)>=(pc+3 if pc is not None else b)),ds.gap[a:b],3)
            pr=released[0][0] if released else None
            def event(t,true):
                covered=valid[true-a:true-a+3].all() and not ds.gap[true-a:true-a+2].any()
                return [int(t is not None and abs(t+a-true)<=8 and covered),int(covered)]
            adj=valid[:-1]&valid[1:]& ~ds.gap[a:b-1]
            reopen=np.flatnonzero(adj&z[:-1]&~z[1:])+a+1
            before_release=reopen[(reopen>=c-8)&(reopen<r-8)]
            early=bool(np.any(valid[:max(0,c-a-15)]&z[:max(0,c-a-15)]))
            interval=slice(m['pull10']-a,m['pull50']-a+1)
            grip=bool(valid[interval].any() and z[interval][valid[interval]].all())
            lanes_out.append(dict(offset=l['offset'],early=int(early),reopen=int(len(before_release)>0),
                reopens=len(before_release),close=event(pc,c),release=event(pr,r),
                hold=int(grip),init=[sum(hits),len(hits)],pair=[sum(pairs),len(pairs)]))
        assert np.array_equal(sorted(starts),e['bases'])
        episodes_out.append(dict(rank=m['rank'],n=len(starts),approach_mm=float(np.mean(approach)),
            endpoint_mm=float(np.mean(end_err)),rotation_deg=float(np.mean(rot)),pull_mm=float(np.mean(pull)),lanes=lanes_out))
    summary={k:round(float(np.median([r[k] for r in episodes_out])),6) for k in ['approach_mm','endpoint_mm','rotation_deg','pull_mm']}
    allrows=[l for e in episodes_out for l in e['lanes']]
    for k in ['close','release','init','pair']:
        summary[k]=np.sum([l[k] for l in allrows],axis=0).tolist()
    for k in ['early','reopen','hold']:summary[k]=[sum(l[k] for l in allrows),len(allrows)]
    primary=[l for l in allrows if l['offset']==0]
    summary['offset0']={k:np.sum([l[k] for l in primary],axis=0).tolist() for k in ['close','release','hold','early','reopen']}
    s=summary
    risk=(4*ratio(s['early'])+2*(1-ratio(s['close']))+2*(1-ratio(s['release']))+
          2*ratio(s['reopen'])+3*(1-ratio(s['pair']))+2*(1-ratio(s['init']))+
          s['approach_mm']/15+s['endpoint_mm']/30)
    return dict(epoch=epoch,base=base,weight=h,split=split,at=T.stamp(),risk=round(risk,8),
                summary=summary,episodes=episodes_out,eval_hash=T.file_hash(Path(__file__)))

def selection_key(x):
    return x['risk'],x['summary']['approach_mm'],x['summary']['endpoint_mm'],x['epoch']

def main(smoke):
    cache=common.Cache(OLD/'cache')
    ds=tr.Dataset('J')
    assert tr.protocol(ds)==read(REF/'preflight.json')['protocol']
    if smoke:
        res=evaluate(ds,cache,'val',0,smoke=True)
        T.json_write(D/'smoke/val.json',res)
        print(json.dumps(res['summary']),flush=True)
        return
    out=D/'evaluation'
    out.mkdir(exist_ok=True)
    def run(split,epoch,base=False):
        file=out/f"{split}_{'original' if base else 'p0'}_{epoch:03d}.json"
        if not file.exists():
            T.json_write(file,evaluate(ds,cache,split,epoch,base))
        item=read(file)
        assert item['eval_hash']==T.file_hash(Path(__file__)) and item['split']==split
        assert item['weight']==T.file_hash((REF if base else D)/'weights'/f'ema_{epoch:03d}.pt')
        print(split,epoch,base,item['risk'],item['summary'],flush=True)
        return {k:v for k,v in item.items() if k!='episodes'}
    vals=[run('val',e) for e in range(5,51,5)]
    chosen=min(vals,key=selection_key)
    lock=dict(epoch=chosen['epoch'],weight=chosen['weight'],risk=chosen['risk'],
              eval_hash=chosen['eval_hash'],at=T.stamp())
    if (out/'locked.json').exists():
        previous=read(out/'locked.json')
        assert previous==dict(lock,at=previous['at'])
        lock=previous
    else:T.json_write(out/'locked.json',lock)
    scores={'J35':run('test',35,True),'P0_35':run('test',35),'selected':run('test',lock['epoch'])}
    T.json_write(out/'summary.json',dict(val=vals,selected=lock,test=scores))

if __name__=='__main__':main('--smoke' in sys.argv)
