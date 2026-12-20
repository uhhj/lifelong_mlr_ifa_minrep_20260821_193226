"""Stress-test the entire loss interval, retaining RGB but rolling the state.
The models are calibrated for short displacements only, not 50-step trajectories.
"""
from extended_check import *
def anchored(rec,w,start,stop):
    # Set the common trajectory to the fitted causal response. The state
    # update in roll then adds only the effect of changing the commands.
    r=copy.copy(rec)
    raw=rec.b
    b=r.b=copy.copy(raw)
    q=b.q=raw.q.copy()
    m=b.m=raw.m.copy()
    r.q=rec.q.clone()
    i=np.arange(start,stop+1)
    for j,y in enumerate([q,m]):
        baseline=raw.design(j,i[:1])
        steps=raw.design(j,i)-baseline
        y[i]=y[start]+(steps*w[j]).sum(1)
    hist=np.array([[a['stamp']for a in row['window']]for row in Recorded(rec.i).records])
    look=rec.look[i]
    baseline=raw.design(0,i[:1])
    mask=hist[i]>=raw.stamp[start]
    reference=q[start]+((raw.u[look]-baseline[:,None])*w[0]).sum(2)
    diff=np.where(mask[:,:,None],reference-numpy(r.q[i,:,:6]),0.)
    diff[0]=0.
    r.q[i,:,:6]+=gpu(diff).float()
    assert torch.equal(rec.q[start],r.q[start])
    assert abs(numpy(r.q[i,-1,:6])-q[i]).max()<1.e-5
    return r
@torch.inference_mode()
def audit(name):
    prep()
    extend()
    assert name==val('locked')['choice']
    w,_=kernel(samples('train'))
    m=MotionReplay()
    record=Record(3,val(name+'_series_private')['profiles'][3]['windows'])
    segment=record.windows['slip']
    start,stop=segment;length=stop-start
    other=anchored(record,w,start,stop)
    actual=record.b
    table={}
    points=[1,3,6,12,25,length]
    for tag in ['rail',name,'zero']:
        ar=record.use('rail' if tag=='zero'else tag)
        if tag=='zero':
            ar=dict(ar,p=ar['p'].clone())
            ar['p'][:,:6]=torch.tensor(actual.q)
        stats={}
        if tag!='zero':
            m.use(tag)
            curve=roll(m,other,ar,w,'slip',length,once=True)
            assert curve['ok'][0]
        for steps in points:
            row={}
            for kind in ['paired','anchored']:
                v=forecast(actual,ar,w,steps,kind,segment)
                assert v['ok'][0]
                row[kind]=rnd(v['measured'][0])
            if tag!='zero':
                item=val(name+'_sensitivity')['results'][tag]['continuation'][str(steps)]
                row['refreshed_anchored']=rnd(curve['path'][0,steps-1])
                row['refreshed_paired']=item['measured']
                assert row['anchored']==item['anchored']
            stats[str(steps)]=row
        table[tag]=stats
        print(tag,stats[str(length)],flush=True)
    assert clean()
    save(name+'_long',dict(source=sha(Path(__file__)),results=table,station_ok=clean(),at=clock()))
    print('PASS',flush=True)
if __name__=='__main__':audit(sys.argv[1])
