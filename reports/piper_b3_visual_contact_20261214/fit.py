"""Fit only the pre-handoff wrist translation on train. Select by validation episodes."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from visual import feature,basis
ROOT=Path(__file__).resolve().parent

def extract(station,split):
    from b3_retry15.grasp import relative
    d=dict(np.load(ROOT/('pre_'+split+'.npz')))
    imgs=np.load(station.parents[1]/'offline_diagnostics/b3_drawer_state4_20261209/cache/images.npy',mmap_mode='r')
    d['x']=np.stack([feature(imgs[i-7:i+1,1]) for i in d['idx']])
    q=d['state'][:,-1,:6]
    d['ref']=relative(q,d['future'])[:,:,:3]
    d['raw']=relative(q,d['pred'])[:,:,:3]
    return d
def score(d,changes):
    out={}
    for key,mask in [('all',d['to_close']>=0),('approach',d['to_close']>16),
                     ('near',d['to_close']<=16),('close',d['to_close']<=7)]:
        target=d['ref'][mask]
        base=d['raw'][mask]
        new=base+changes[mask]
        delta=new-target
        ids=d['rank'][mask]
        episodes=np.unique(ids)
        def macro(x):return float(np.mean([x[ids==k].mean() for k in episodes]))
        err=np.linalg.norm(delta,axis=2)
        dot=(target*new).sum(2)
        base_error=np.linalg.norm(base-target,axis=2)
        toward=((changes[mask][:,-1]*(target-base)[:,-1]).sum(1)>0)
        out[key]=dict(n=int(mask.sum()),episodes=len(episodes),mae=macro(err),end=macro(err[:,-1]),
            xy=macro(np.linalg.norm(delta[:,-1,:2],axis=1)),abs_z=macro(abs(delta[:,-1,2])),
            p90=float(np.percentile(err[:,-1],90)),forward=macro(dot[:,-1]>0),
            towards=macro(toward),improved=macro(err[:,-1]<base_error[:,-1]),
            better_episodes=int(sum(err[ids==k].mean()<base_error[ids==k].mean() for k in episodes)))
    return out

def choose(s):
    return sum(w*(s[k]['mae']+.35*s[k]['end']+.15*s[k]['p90']+5*(1-s[k]['forward']))
               for w,k in [(.30,'approach'),(.4,'near'),(.3,'close')])

def run(station):
    tr=extract(station,'train')
    va=extract(station,'val')
    assert not set(tr['rank'])&set(va['rank'])
    y=(tr['ref']-tr['raw']).reshape(len(tr['idx']),24)
    centers=tr['x'][np.linspace(0,len(y)-1,384).round().astype(int)]
    base=score(va,np.zeros_like(va['raw']))
    pick=(choose(base),None)
    options=[]
    for radius in [2.,4.,7.,11.]:
        Z=basis(tr['x'],centers,radius)
        V=basis(va['x'],centers,radius)
        for reg in [.03,.3,3.,30.]:
            weights=np.linalg.solve(Z.T@Z+reg*np.eye(Z.shape[1]),Z.T@y)
            result=(V@weights).reshape(-1,8,3)
            for gain in [.25,.5,.75,1.]:
                metrics=score(va,result*gain)
                value=choose(metrics)
                options.append([value,radius,reg,gain,metrics['near']['end'],metrics['approach']['mae']])
                if value<pick[0]:
                    pick=(value,dict(centers=centers,radius=radius,weights=weights*gain,reg=reg,gain=gain))
    assert pick[1] is not None
    np.savez(ROOT/'wrist.npz',**pick[1])
    info=dict(grid=sorted(options)[:6],base_value=choose(base),val_base=base,
              train_n=len(y),train_episodes=len(set(tr['rank'])),
              sha=hashlib.sha256((ROOT/'wrist.npz').read_bytes()).hexdigest())
    (ROOT/'choice.json').write_text(json.dumps(info,indent=2))
    # Test labels are first read after the validation-only choice has been saved.
    fit=dict(np.load(ROOT/'wrist.npz'))
    test=extract(station,'test')
    assert not (set(va['rank'])|set(tr['rank']))&set(test['rank'])
    for key,d in [('val',va),('test',test)]:
        x=d['x']
        changes=(basis(x,fit['centers'],float(fit['radius']))@fit['weights']).reshape(-1,8,3)
        info[key+'_base']=score(d,np.zeros_like(changes))
        info[key+'_new']=score(d,changes)
        # Shift the residual inputs only, preserving the frozen prediction and labels.
        info[key+'_permuted']=score(d,np.roll(changes,len(x)//2,axis=0))
        info[key+'_amplitude']=np.percentile(np.linalg.norm(changes,axis=2),[50,95,100]).tolist()
    (ROOT/'metrics.json').write_text(json.dumps(info,indent=2))
    print('fit complete',info['grid'][0])
if __name__=='__main__':
    station=Path(sys.argv[1])
    sys.path.insert(0,str(station))
    run(station)
