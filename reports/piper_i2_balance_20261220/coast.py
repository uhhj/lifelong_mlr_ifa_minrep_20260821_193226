"""Sensitivity of the single suspected open-space event to past motion.
The neutral reference emits the current measured pose. Never a control proposal.
The 50-call extrapolation does not model image feedback or object contact.
"""
from origin import *
from field import *
import field
from kinetic_input import embed
from long_recheck import anchored
field.inputs=embed
class Neutral:
    mode='neutral'
    def predict(self,v,q):
        return numpy(q[:,-1,:6]).astype(float),np.zeros(len(q),dtype=int),torch.zeros(len(q),1)
def zero_record(r):
    ref=r.use('aligned')
    step=numpy(r.q[:,-1,:6]).astype(float)
    return dict(ref,z=torch.zeros(len(step),1),component=torch.zeros(len(step),dtype=torch.long),
                p=torch.as_tensor(np.c_[step,numpy(ref['p'])[:,6]]))
def trajectory(curr):
    ok=bool(curr['ok'][0])
    row={'valid':ok}
    for key in ['path','sent']:
        v=curr[key][0]
        row[key]=dict(points={str(j):rnd(v[j-1],5)for j in [1,3,6,12,25,len(v)]if j<=len(v)},
                 low=rnd(v.min(0),5),high=rnd(v.max(0),5))
    return row
@torch.inference_mode()
def examine(names):
    begin()
    w,params=kernel(samples('train'))
    r=Record(3,val('aligned_series_private')['profiles'][3]['windows'])
    a,b=r.windows['slip']
    alt=anchored(r,w,a,b)
    ctrl=Predict()
    ii=np.arange(a,b)
    q=r.b.q
    last=displacement(q,np.roll(r.b.u,1,0))[ii]
    now=displacement(q,r.b.m)[ii]
    print('previous',rnd(np.percentile(last[:,1],[0,50,100])),flush=True)
    for name in names:
        if name=='neutral':
            model=Neutral()
            data=zero_record(r)
        else:
            ctrl.set(weights(name))
            model=ctrl
            data=observe(r,model)
        details={}
        for label,tape in [('record',r),('response',alt)]:
            d=roll(model,tape,data,w,'slip',b-a,once=True)
            details[label]=trajectory(d)
        e=roll(model,r,data,w,'slip',6)
        assert e['ok'].all()
        dl=details['record']
        assert np.max(abs(np.array(dl['path']['points']['6'])-e['path'][0,-1]))<.0001
        # The decomposition uses the same FK for all three positions.
        k=e['start']
        u0=fk(r.b.u[k-1])[0]
        m0=fk(r.b.m[k])[0]
        S=e['command'];E=e['measured']
        lead=u0-m0
        gap=lead+S-E
        stats=dict(leading=indicators(lead),remaining=indicators(gap),command=indicators(S),end=indicators(E),
          prior_y=rnd(np.percentile(last[:,1],[0,25,50,75,100]),4),lag_x=rnd(np.percentile(now[-8:,0],[0,50,100]),4),
          command_from_measured=indicators(lead+S),
          relative_y=indicators(displacement(q,numpy(data['p'])[:,:6])[ii]))
        if name!='neutral':
            assert stats['command']==result(name+'_field')['dynamic']['empty']['command']
            assert stats['end']==result(name+'_field')['dynamic']['empty']['measured']
        summary0=dict(name=name,history=details,stats=stats,source=sha(Path(__file__)),at=clock(),station_ok=verify())
        assert summary0['station_ok']
        write(name+'_coast',summary0)
        print(name,[stats[t]['mean'][1]for t in ['leading','remaining','command','end','command_from_measured']],
               [(r0['valid'],r0['path']['points'][str(b-a)])for r0 in details.values()],flush=True)
    print('PASS COAST')
if __name__=='__main__':examine(sys.argv[1:])
