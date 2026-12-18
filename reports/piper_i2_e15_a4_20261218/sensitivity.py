"""Paired sensitivity, boundary checks and evaluator coverage. Never used for training."""
from compare import *

def inspect_support(sp):
    d=src.details(sp)
    tasks=[]
    for e,(k,edges,_) in enumerate(d['es']):
        j=d['j'][k];valid=d['ok'][k]
        for obj in range(2):
            c,l,b=edges[obj*2:obj*2+3]
            n=[int(((j>=p)&(j<p+12)&valid).sum())for p in (c,l,b)]
            if min(n)<12:
                tasks.append(dict(ep=e,obj=obj,available=n,first_grip=int(j[(j>=c)&valid][0]-c)))
    return tasks

def trace(p,t,edges,w):
    c=int(edges[0])
    early=p[:c]!=55
    hs,miss=0,0
    resp={}
    def part(slot):
        obj=slot//2
        a,l,b=map(int,edges[slot:slot+3]);target=[5,30][obj]
        start=a+[18,15][obj]
        count=int(((p[start-1:l-1]==target)&(p[start:l]==55)).sum())
        no_grab=not bool((p[a:start]==target).any())
        end=min(l+45,b)
        opened=p[l:end]==55
        wrong=(~opened)&(np.cumsum(opened)>0)
        upto=p[l:b-6]==55
        early_reverse=(~upto)&(np.cumsum(upto)>0)
        i=rep.first(wrong);r=rep.first(w[l:end]-w[l]>=1.)
        return dict(lost=count,held=int((p[start:l]==target).sum()),miss=no_grab,
            open=bool(opened.any()),reverse=int(wrong.sum()),far=int(early_reverse.sum()),
            before_rise=bool(i is not None and i<r),first=i,
            lead_ms=rep.time_ms(t,b,l+i)if i is not None else None,
            next_ok=any((p[ix:ix+8]==[30,5][obj]).all()for ix in range(b-8,min(b+16,len(p)-7))))
    if len(edges)>=5:
        for tag,slot in [('handle',0),('block',2)]:
            res=part(slot)
            hs+=res['lost'];miss+=res['miss']
            resp[tag]=res
    return dict(early=int(early.sum()),outside=int(early[:-6].sum()),lost=hs,miss=int(miss),**resp)

def by_variant(x,w,m,variant):
    # All interventions affect only the new A4 branch, never A2's original inputs.
    if variant=='no_residual':return m.core.body((x[...,CUES+6:]-m.mu)/m.sd)
    y=x.clone()
    if variant=='neutral_wrist':y[...,:CUES]=0.
    elif variant=='static_wrist':y[...,CUES//2:CUES]=0.
    elif variant=='neutral_tool':y[...,CUES:CUES+6]=0.
    elif variant=='neutral_gap':w=torch.full_like(w,35.)
    else:assert variant=='full'
    return m.encode(y,w)

@torch.inference_mode()
def study(s):
    src.ch.setup();verify(s)
    ctx=init_stage(s)
    token=state_audit()
    dbpath=D/'paths_private.npz'
    assert sha(dbpath)==read(D/'replay.json')['paths']
    baseline_paths=np.load(dbpath)
    variants=['full','no_residual','neutral_wrist','static_wrist','neutral_tool','neutral_gap']
    out=dict(lock=token,coverage={sp:inspect_support(sp) for sp in ('train','val','test')},
             variants=variants,records=[],prefixes=[])
    m=reload(ctx);u=Runner(m)
    for i in range(8):
        db=database(i,True)
        x=db['x'][0:1]
        w=observations(x);phase=db['stage'][0:1];times=db['times'][None]
        route=db['route'][0:1]
        actual=baseline_paths['A4_matched'+str(i)]
        target=array(db['cmd']);e=archived.boundaries(target)
        t=array(db['times']).astype(float);gap=array(db['width'])
        rec=dict(i=i,A2=trace(baseline_paths['A2_matched'+str(i)],t,e,gap))
        z,latent=m.augmented(x,w)
        stage=m.substage(latent).softmax(-1)[0]
        for variant in variants:
            features=by_variant(x,w,m,variant)
            hist,_=u.decode(features,w,phase,times,route=route)
            p=rep.MM[array(hist[0,1:,0]).astype(int)]
            if variant=='full':assert np.array_equal(p,actual)
            rec[variant]=trace(p,t,e,gap)
            rec[variant]['changes']=int((actual!=p).sum())
        out['records'].append(rec)
        if i<3:continue
        l,b=map(int,e[3:5])
        # The auxiliary stage has no access to targets or reference timestamps.
        z,h,goals,_=rep.decode_main(u,db,True)
        for tag,r in [('release',l),('first_reverse',l+rec['full']['block']['first']
                  if rec['full']['block']['first'] is not None else None),('next',b)]:
            if r is None:continue
            prior=h[:,r]
            prob=m.phase(phase[0,r:r+1],prior)
            cue=m.context(prior,db['times'][r:r+1],w[0,r:r+1],prob)
            pred=m.logits(z[0,r:r+1],prior[:,0],cue)[0]
            raw=by_variant(x[0,r:r+1],w[0,r:r+1],m,'no_residual')
            q=m.logits(raw,prior[:,0],cue)[0]
            def margin(y):return round(float(y[0]-y[1:].max()),4)
            if tag=='first_reverse':
                assert prior[0,0]==2 and pred.argmax()==0 and goals[r]!=55
            out['prefixes'].append(dict(i=i,where=tag,stage=int(stage[r].argmax()),
                stage_probability=round(float(stage[r].max()),4),applied=int(goals[r]),
                prior=int(rep.MM[int(prior[0,0])]),close_margin=margin(pred),
                margin_without_residual=margin(q),to_next_ms=rep.time_ms(t,b,r)))
    print('coverage',out['coverage']['test'],flush=True)
    for v in ['A2']+variants:
        y=[row[v]for row in out['records']]
        print(v,sum(a['early']for a in y),sum(a['lost']for a in y),sum(a['block']['reverse']for a in y[3:]),flush=True)
    assert token==state_audit();verify(s)
    save('sensitivity',out)
    print('done',flush=True)
if __name__=='__main__':study(Path(sys.argv[1]))
