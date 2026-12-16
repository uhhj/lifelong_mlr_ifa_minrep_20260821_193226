"""I2 wrist regression, frozen J35 and kinematic evaluation, no device hooks."""
from train5 import T,read,geom,ROOT as JOB
import train5 as tr
from visual import feature,basis
import sys,hashlib,torch
from pathlib import Path
import numpy as np,json
ROOT=JOB/'wrist'
ROOT.mkdir(exist_ok=True)
@torch.inference_mode()
def extract(bundle,split):
    ds,net=bundle
    ix=np.sort(ds.starts[split])
    marks=[ds.markers[i]for i in ds.owner[ix]]
    valid=(ix<=np.array([m['close'] for m in marks]))&(ix+8<np.array([m['stop']for m in marks]))
    ix=ix[valid]
    ix=ix[~ds.gap[ix[:,None]+np.arange(-7,8)].any(1)&ds.valid[ix[:,None]+np.arange(-7,9)].all(1)]
    assert len(set(ds.owner[ix]))==(50 if split=='train' else 8)
    target=geom.relative(ds.state[ix,None,:6].astype(float),ds.state[ix[:,None]+np.arange(1,9),:6].astype(float))[:,:,:3]
    pred=[]
    features=[]
    for i in range(0,len(ix),24):
        u=ix[i:i+24]
        x=ds.images[u[:,None]+np.arange(-7,1)]
        features.extend(feature(item[:,1]) for item in x)
        im=torch.as_tensor(np.ascontiguousarray(x),device='cuda')
        obs=torch.as_tensor(ds.inputs[u],device='cuda')
        order=torch.arange(len(u)*8,device='cuda').view(-1,8)
        with T.precision(torch.device('cuda')):
            raw,jaw=net(im.flatten(0,1),order,obs,obs.new_zeros(len(u),6))
        pred.append((raw.float()*net.command_scale[:6]).cpu().numpy()[:,:,:3])
    return dict(idx=ix,x=np.array(features),ref=target,raw=np.vstack(pred),rank=ds.owner[ix],
        to_close=np.array([ds.markers[j]['close']for j in ds.owner[ix]])-ix)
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
    if pick[1] is None:
        pick=(pick[0],dict(centers=centers,radius=2.,weights=np.zeros_like(weights),reg=0.,gain=0.))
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
    torch.cuda.set_per_process_memory_fraction(.28)
    root=JOB/'variants/J'
    ds=tr.Dataset('J')
    net=tr.load_ema(ds,root/'weights/ema_035.pt',read(root/'preflight.json'))
    run((ds,net))
