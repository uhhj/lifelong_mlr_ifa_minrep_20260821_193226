"""Paired fault-injection durations and reversal occupancy. Fixed frozen models."""
from replay_heads import *
def stats(g,t,j,b,width):
    op=(g[j:min(j+45,b)]==55)
    close=(~op)&(np.cumsum(op)>0)
    intervals=runs(close)
    firstclose=first(close)
    rise=first(width[j:min(j+45,b)]-width[j]>=1.)
    firstopen=first(op)
    assert rise is not None and firstopen is not None
    during=np.arange(len(op))<rise
    before=np.arange(len(op))+j<b-6
    # Span lengths use actual time to the next observation, capped at the audit boundary.
    durations=[time_ms(t,j+end,j+start) for start,end in intervals]
    return dict(rows=int(close.sum()),longest=max([int(r-l)for l,r in intervals]+[0]),
        episodes=len(intervals),single=int(((intervals[:,1]-intervals[:,0])==1).sum()),
        three=int(((intervals[:,1]-intervals[:,0])>=3).sum()),
        ms_total=round(sum(durations),3),ms_longest=max(durations+[0]),
        before_rise=bool((close&during).any()),at_rise=bool(close[rise]),
        before_rise_rows=int((close&during).sum()),after_rise_rows=int((close&~during).sum()),
        early_reversal=bool((close&before).any()),until_close=bool((g[j+firstopen:b-6]!=55).any()),
        first_delay_ms=time_ms(t,j+firstclose,j+firstopen)if firstclose is not None else None,
        repeat_mm=[int(g[j+r[0]])for r in intervals])
def challenge(path,goal,lag):
    x=path[lag:]==goal
    hit=first(x[:6])
    full=bool(hit is not None and x[hit:].all())
    return [int(hit is not None),int(hit is not None and x[hit:12].all()),int(full)]
@torch.inference_mode()
def run(s):
    ch.setup();ctx=init_stage(s);key=audit_run(s)
    paths=ROOT/'paths_private.npz'
    assert sha(paths)==read(ROOT/'replay.json')['paths']
    baseline=np.load(paths)
    mf=read(ROOT/'field_index.json')
    results={}
    for k in ['A0']+ORDER:
        u=Runner(selected_model(k,ctx))
        for variant in ['matched','causal']:
            matched=variant=='matched'
            trials=[]
            for i in range(3,8):
                p=ROOT/f'field_{i}.pt'
                assert sha(p)==mf['logs'][i]['private_hash']
                db={n:v.cuda()for n,v in load(p).items()}
                z,states,g,stage=decode_main(u,db,matched)
                assert np.array_equal(g,baseline[k+'_'+variant+str(i)])
                e=archived.boundaries(array(db['cmd']))
                t=array(db['times']).astype(float)
                for obj,(tag,(c,j,b)) in enumerate(archived.profile(e).items()):
                    a=stats(g,t,j,b,array(db['width']))
                    record=dict(i=i,key=tag,post=a,levels=[])
                    for lag in (0,3,6,9,12):
                        # Forced wrong previous code at the reference edge and no
                        # applied transition for lag windows. Use a fresh fork each time.
                        cr=fork(u,db,matched,z,states,c,min(c+45,j),0,override=2,omit=lag)[0]
                        op=fork(u,db,matched,z,states,j,min(j+45,b-6),1,override=obj,omit=lag)[0]
                        assert len(cr)>lag+12 and len(op)>lag+12
                        record['levels'].append(dict(lag=lag,close=challenge(cr,MM[obj],lag),
                            release=challenge(op,55,lag)))
                    trials.append(record)
            results[k+'_'+variant]=trials
            print(k,variant,'reversals',sum(v['post']['rows']for v in trials),'correction',
                np.array([a['release']for v in trials for a in v['levels']]).sum(0),flush=True)
    assert key==audit_run(s)
    for k in ['A0']+ORDER:
        dump('durations_'+k,{v:results[k+'_'+v]for v in ['matched','causal']})
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
