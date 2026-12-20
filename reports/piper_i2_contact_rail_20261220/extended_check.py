"""A long fixed-image sensitivity run and actual six-step sign counts.
Longer horizons are diagnostics only. No object or force response is modelled.
"""
from refresh_state import *
from intermediate import extend
from rest_start import cold
def detailed(series):
    return dict(n=len(series),limits={str(t):dict(up=int(sum(series[:,2]>t)),down=int(sum(series[:,2]<-t)),
       side=int(sum(abs(series[:,0])>t)),out=int(sum(series[:,1]<-t)),inward=int(sum(series[:,1]>t)),
       straight=int(sum((series[:,1]<-t)&(abs(series[:,0])<t)&(abs(series[:,2])<t))))for t in (1,2,3,4)},
       signed=rnd(series.mean(0)),absolute=rnd(abs(series).mean(0)),
       positive_x=rnd(np.maximum(series[:,0],0.).mean()),outward=rnd(np.maximum(-series[:,1],0.).mean()),
       q95=rnd(np.percentile(abs(series),95,axis=0)),limits_z=rnd([series[:,2].min(),series[:,2].max()]))
@torch.inference_mode()
def run(name):
    prep()
    assert val('locked')['choice']==name
    extend()
    w,_=kernel(samples('train'))
    model=MotionReplay()
    entry=val(name+'_series_private')['profiles']
    rec=[Record(i,f['windows'])for i,f in enumerate(entry)]
    result={}
    for n in ['rail',name]:
        model.use(n)
        rows={}
        compare=val(n+'_updated')
        for i,r in enumerate(rec):
            rows[i]=roll(model,r,r.use(n),w,'gripped',6)
            assert combine_rows([rows[i]])==compare['trials'][i]
        r=rec[3];a=r.use(n);sect=r.windows['slip']
        blank=roll(model,r,a,w,'slip',6)
        assert combine_rows([blank])==compare['empty']
        roles={}
        for tag,lst in [('five',[rows[j]for j in range(5)]),('m7',[rows[5]]),('empty',[blank])]:
            roles[tag]={k:detailed(np.concatenate([v[k]for v in lst]))for k in ('measured','command')}
        length=sect[1]-sect[0]
        dst=roll(model,r,a,w,'slip',length,once=True)
        assert np.max(abs(dst['path'][0,5]-blank['measured'][0]))<1.e-7
        extended={}
        for h in (1,3,6,12,25,length):
            # Continue from the same start. Do not reset to the real motion
            # between windows. The final pixels still belong to the old trial.
            p=forecast(r.b,a,w,h,'anchored',sect)
            cleanstart=cold(r.b,a,w,sect,h)
            ext=dict(t_ms=rnd((r.b.t[sect[0]+h]-r.b.t[sect[0]])*1.e-6,3),paired_ok=bool(dst['ok'][0]),
                     anchored_ok=bool(p['ok'][0]),static_ok=bool(cleanstart['ok'][0]))
            if ext['paired_ok']:ext.update(measured=rnd(dst['path'][0,h-1]),command=rnd(dst['sent'][0,h-1]))
            if ext['anchored_ok']:ext.update(anchored=rnd(p['measured'][0]))
            if ext['static_ok']:ext.update(static=rnd(cleanstart['measured'][0]))
            extended[str(h)]=ext
        result[n]=dict(roles=roles,continuation=extended)
        print(n,extended['6'],extended[str(length)],flush=True)
    assert clean()
    save(name+'_sensitivity',dict(results=result,code=sha(Path(__file__)),at=clock(),station_ok=True))
    print('PASS',flush=True)
if __name__=='__main__':run(sys.argv[1])
