"""Offline diagnostics for overlap, ongoing velocity and residual off-axis motion.
Modified counterfactual targets exist only in this diagnostic process.
"""
from separate_lag import *
from short_response import displacement

def level_only(b,ar,segment):
    # Recompute an exactly horizontal diagnostic displacement at each frame.
    # Preserve the candidate's axial advance and orientation, as far as the
    # numerical inverse permits, and report the actual residual.
    take=np.arange(*segment)
    q=b.q[take]
    y=numpy(ar['p'])[take,:6]
    target=geom(q,y)
    target[:,[0,2]]=0.
    for _ in range(4):y+=inverse(y,target-geom(q,y))
    diff=abs(geom(q,y)-target)
    v=dict(ar,p=ar['p'].clone())
    v['p'][take,:6]=torch.as_tensor(y)
    return v,float(diff[:,:3].max())

def probe(name):
    w,_=kernel(samples('train'))
    meta=priv('centered_comparison_private')['profiles']
    out=[]
    for i,m in enumerate(meta):
        rec=Recorded(i)
        b=Trace(rec.sent,m['windows']['gripped'])
        ar=cached(name,i)
        rail=previous_cache('centered',i)
        horiz,error=level_only(b,ar,b.segment)
        zero=dict(ar,p=ar['p'].clone())
        zero['p'][:,:6]=torch.tensor(b.q)
        sample=b.windows(6)
        d=dict(rail=rail,candidate=ar,horizontal=horiz,zero=zero)
        obj={k:forecast(b,v,w,6,'paired',b.segment)for k,v in d.items()}
        assert all(a['ok'].all()for a in obj.values())
        after=obj['candidate']['measured']
        z=after[:,2]
        Z=obj['horizontal']['measured'][:,2]
        compare=obj['zero']['measured'][:,2]
        before=displacement(b.m[sample-3],b.m[sample])[:,2]
        # Record independent conditions in a common basis. The counts
        # include overlap, never interpreted as additional demonstrations.
        v=dict(n=len(z),residual=rnd(error,8),
            down=int(sum(z<-2)),up=int(sum(z>2)),down_with_horizontal=int(sum((z<-2)&(Z<-2))),
            up_with_horizontal=int(sum((z>2)&(Z>2))),down_at_rest_request=int(sum((z<-2)&(compare<-2))),
            descending=int(sum((z<-2)&(before<0))),mean_gap=rnd(np.abs(z-Z).mean()))
        out.append((obj,v))
    groups={}
    for tag,rng in [('five',range(5)),('m7',[5])]:
        rows=[out[i][1]for i in rng]
        a={k:sum(r[k]for r in rows)for k in rows[0] if k not in ('residual','mean_gap')}
        a['inverse_residual']=max(r['residual']for r in rows)
        for key in d:
            a[key]=describe(np.vstack([out[i][0][key]['measured']for i in rng]))
        groups[tag]=a
    return dict(groups=groups,trial=[v for _,v in out])
if __name__=='__main__':
    prep(False)
    for name in sys.argv[1:]:
        result=probe(name)
        assert clean()
        print(name,result['groups']['five'],flush=True)
        save(name+'_isolate',result)
    print('PASS',flush=True)
