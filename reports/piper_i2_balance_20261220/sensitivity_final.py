"""Recompute counts, onset, tails, and episode-paired deltas across windows.
All thresholds here are analysis only. Starts frequently overlap, not independent tests.
"""
import numpy as np
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
def fetch(n):return json.loads((D/(n+'.json')).read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def c(x):return int(np.sum(x))
def describe(a):
    x,y,z=a.T
    result={}
    for k in [1,2,3,4]:
        result[str(k)]=dict(down=c(z< -k),up=c(z>k),side=c(abs(x)>k),out=c(y< -k),push=c(y>k),
                        straight=c((abs(x)<k)&(y< -k)&(abs(z)<k)))
    return dict(n=len(x),limits=result,avg=a.mean(0),absolute=abs(a).mean(0),p90=np.percentile(abs(a),90,axis=0),
        min=a.min(0),max=a.max(0),rms=np.sqrt((a*a).mean(0)),
        down_area=np.maximum(-z,0).mean(),up_area=np.maximum(z,0).mean(),
        press_tail=np.maximum(-z-2.,0).mean(),push_tail=np.maximum(y-2.,0).mean())
def match(a,b):
    assert a['n']==b['n']
    for k,u in a['limits']['2'].items():assert b[k]==u,(k,b[k],u)
    for k in ['absolute','min','max','p90']:
        assert np.max(np.abs(a[k]-b[k]))<1.e-5
def intervals(idx,mask):
    a=np.asarray(idx)[mask]
    return [[int(s[0]),int(s[-1])]for s in np.split(a,np.flatnonzero(np.diff(a)!=1)+1)if len(s)]
def analyze(name):
    a=np.load(D/(name+'_private.npz'))
    res=fetch(name+'_field')
    assert res['total']==1832
    runs=[];all0={};timing={};curves={}
    for i,r in enumerate(res['trials']):
        p='r%d_'%i
        assert len(a[p+'raw'])==r['n']
        q=dict(trial=i+1,counts=r['n'],steps=r['carried'],fault=r['stop'],near=r['near'],
               before=r['first_open'],observed=r['actual_first_open'],phases={})
        for label,mode in [('gripped','hold'if i<5 else 'm7'),('slip','empty')]:
            if label not in r['dynamic']:continue
            prefix=p+label+'_'
            idx=a[prefix+'start']
            limit=int(idx[0])+r['metrics'][label]['raw']['n']
            dt=a[prefix+'duration']
            ids=np.arange(idx[0],limit)
            assert np.array_equal(idx,np.arange(idx[0],min(limit-5,r['n']-6)))
            details={'first':int(idx[0]),'last':int(idx[-1]),'n':len(idx),'ms':np.percentile(dt,[5,50,95])}
            timing.setdefault(mode,[]).extend(dt)
            for tag in ['raw','fixed','carried','path','sent']:
                if tag in ['path','sent']:
                    v=a[prefix+tag]
                    z=v[:,-1]
                    agg=r['dynamic'][label]['measured' if tag=='path' else 'command']
                    if tag=='path':
                        details.update(down_runs=intervals(idx,z[:,2]<-2),up_runs=intervals(idx,z[:,2]>2),
                           out_runs=intervals(idx,z[:,1]<-2),straight_runs=intervals(idx,(z[:,1]<-2)&(abs(z[:,[0,2]])<2).all(1)),
                           down_index=int(idx[z[:,2].argmin()]),lateral_index=int(idx[abs(z[:,0]).argmax()]))
                    curves.setdefault(mode+'_'+tag,[]).append(v)
                else:
                    z=a[p+tag][ids]
                    agg=r['metrics'][label][tag]
                s=describe(z)
                match(s,agg)
                details[tag]=dict(s['limits']['2'],minimum=s['min'],maximum=s['max'],mean=s['avg'],
                                  absolute=s['absolute'],n=s['n'])
                all0.setdefault(mode+'_'+tag,[]).append(z)
            q['phases'][label]=details
        if q['before'] is not None:
            def release(j):
                g={}
                for key in ['raw','fixed','carried']:
                    x=a[p+key][j-8:j,0]
                    g[key]=dict(peak=np.max(abs(x)),last=x[-1],average=abs(x).mean(),side=c(abs(x)>2.))
                return g
            q['pre']=release(q['before'])
            q['original_pre']=release(q['observed'])
            recorded=a[p+'direct']
            assert recorded[q['before']-1]==5 and recorded[q['before']]==55
        runs.append(q)
    all0={k:np.vstack(v)for k,v in all0.items()}
    per={k:describe(v) for k,v in all0.items()}
    for tag,v in per.items():
        k,s=tag.split('_')
        if s in ['path','sent']:match(v,res['dynamic'][k]['measured'if s=='path'else'command'])
        else:match(v,res['fixed'][k][s])
    worst={}
    for k,ar in curves.items():
        v=np.vstack(ar)
        f=v[:,:,2].min(1)
        worst[k]=dict(any_down2=c(f< -2.),any_up2=c(v[:,:,2].max(1)>2.),any_push2=c(v[:,:,1].max(1)>2.),
            any_side2=c(abs(v[:,:,0]).max(1)>2.),worst=float(f.min()),
            mean_low=float(f.mean()),mean_high=float(v[:,:,2].max(1).mean()),
            half=describe(v[:,2])['limits']['2'])
    return dict(runs=runs,metrics=per,worst=worst,ms={k:np.percentile(v,[5,50,95])for k,v in timing.items()}),all0
def paired(a,b):
    def diff(u,v):
        r={}
        for sign,axis,k in [(-1,2,'down'),(1,2,'up'),(-1,1,'out'),(1,1,'push'),(0,0,'side')]:
            first=sign*u[:,axis]if sign else abs(u[:,axis])
            last=sign*v[:,axis]if sign else abs(v[:,axis])
            r[k]=dict(persist=c((first>2)&(last>2)),removed=c((first>2)&(last<=2)),added=c((first<=2)&(last>2)))
        return r
    return {k:diff(v,b[k])for k,v in a.items()}
def make(name):
    original,a=analyze('aligned')
    after,b=analyze(name)
    obj=dict(baseline=original,selected=after,changes=paired(a,b),name=name,
          source=digest(Path(__file__)),data={k:digest(D/(k+'_private.npz'))for k in ['aligned',name]})
    def convert(x):
        if hasattr(x,'tolist'):return x.tolist()
        raise TypeError(type(x))
    path=D/(name+'_sensitivity.json')
    path.write_text(json.dumps(obj,default=convert,allow_nan=False,indent=1)+'\n')
    print('PASS TAILS',name,digest(path))
if __name__=='__main__':
    import sys
    make(sys.argv[1])
