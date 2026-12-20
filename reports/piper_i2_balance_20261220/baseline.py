"""Inspect all six source traces before using them for development replay only."""
from origin import *
from refresh_state import *
from replay_current import recent_z
from short_response import calibration
from motion_history import rest
from railset import norms
@torch.inference_mode()
def inspect():
    begin()
    head=source_model().policy_head
    w,params=kernel(samples('train'))
    data=val('aligned_series_private')['profiles']
    results=[]
    for i,r in enumerate(data):
        rec=Recorded(i)
        b=Trace(rec.sent,r['windows']['gripped'])
        old=cached('aligned',i)
        z=recent_z(i)['recent']
        ref=readout(head,z,old)
        q=numpy(old['q'])[:,:6].astype(float)
        p=q+change(q,numpy(ref['p'])[:,:6]-q,'aligned')
        assert np.max(abs(p-numpy(old['p'])[:,:6]))<1.e-10
        assert torch.equal(ref['component'],old['component'])
        assert torch.equal(old['logits'],previous_cache('centered',i)['logits'])
        window=r['windows']
        raw=displacement(b.q,p)
        g=window['gripped']
        ix=b.windows(6,g)
        h=forecast(b,old,w,6,'paired',g)
        t=frozen(i)
        history=numpy(t['q'])[:,:,:6].astype(float)
        def past(k):
            return displacement(history[:,k],history[:,-1])
        u=displacement(b.q,b.m)
        l=displacement(b.q,np.roll(b.u,1,0))
        vel=past(-3)
        j=ix[h['measured'][:,2]<-2]
        tab=np.c_[ix,raw[ix],vel[ix],past(-6)[ix],u[ix],l[ix],h['command'],h['measured']]
        print(i+1,g,len(ix),len(j),'endZ',rnd(h['measured'][:,2].mean(),3),flush=True)
        print('pos X,Y,Z and width',rnd(np.stack([np.percentile(fk(b.q[g[0]:g[1]])[0],k,axis=0)for k in [5,95]]),1))
        if len(j):
            keep=tab[:,[-1,3,6,9,12,15,18]]
            print('down actual raw past2 past5 to_now to_last cmd',rnd(keep[np.isin(ix,j)].mean(0),3),
               'others',rnd(keep[~np.isin(ix,j)].mean(0),3))
        ix0=window.get('opening20')
        if ix0:
            a=ix0[0]
            d=np.c_[np.arange(len(p)),np.array([v['q'][6]for v in rec.sent]),numpy(old['p'])[:,6],
                np.array([v['sent'][6]for v in rec.sent]),raw,numpy(old['component']),vel[:,2],u[:,2]]
            print('opening: index, measured, a23, sent, raw dx dy dz, component, past dz, lag dz')
            print(np.round(d[a-8:a+4],2))
        if i==3:
            lo,hi=window['slip']
            e=forecast(b,old,w,6,'paired',(lo,hi))
            c0=forecast(b,dict(old,p=torch.as_tensor(np.c_[b.q,numpy(old['p'])[:,6]])),w,6,'paired',(lo,hi))
            print('empty dynamic y command actual zero_command zero_position, lag obs to last, raw')
            print(np.round(np.c_[np.arange(lo,hi-5),e['command'][:,1],e['measured'][:,1],
                  c0['command'][:,1],c0['measured'][:,1],l[lo:hi-5,1],raw[lo:hi-5,1]][::3],2))
        results.append(dict(n=len(p),same=True,start=g,down_index=j,details=rnd(tab,6)))
    assert verify()
    write('diagnosis_private',results)
    write('reproduction',dict(rows=[r['n']for r in results],matched=True,params=params,at=clock(),intact=True,
          checks={str(k):calibration(samples('val'),w,k) for k in [3,6]}))
    print('PASS START')
if __name__=='__main__':inspect()
