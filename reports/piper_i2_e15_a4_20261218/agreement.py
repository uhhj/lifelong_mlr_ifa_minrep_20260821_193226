"""Check agreement with A4's auxiliary opening classifier. No control logic is changed."""
from compare import *

def score(pred,aux,desired):
    # Both classification targets are evaluated on the same observations.
    expected=desired.astype(bool)
    A=pred.astype(bool);B=aux.astype(bool)
    return dict(n=len(A),open=int(expected.sum()),primary_ok=int((A==expected).sum()),
         auxiliary_ok=int((B==expected).sum()),agree=int((A==B).sum()),
         only_primary_ok=int(((A!=B)&(A==expected)).sum()),
         only_auxiliary_ok=int(((A!=B)&(B==expected)).sum()),
         both_bad=int(((A==B)&(A!=expected)).sum()))

def region_eval(pred,aux,g):
    cmd=archived.boundaries(g)
    a=pred==55
    ref=g==55
    z={'before_handle':score(a[:cmd[0]],aux[:cmd[0]],ref[:cmd[0]])}
    if len(cmd)<5:return z
    for obj,(name,(c,j,b)) in enumerate(archived.profile(cmd).items()):
        ready=c+[18,15][obj]
        for label,start,end in [('grasp',c,ready),('hold',ready,j),('post',j,min(j+45,b-6))]:
            assert (ref[start:end]==(label=='post')).all()
            z[name+'_'+label]=score(a[start:end],aux[start:end],ref[start:end])
        t=int(np.flatnonzero((pred[c:ready]!=55))[0])+c
        hitting=rep.first(~aux[c:ready])
        z[name+'_edge']=dict(aux_any_close=hitting is not None,aux_offset=hitting,
            primary_offset=t-c,aux_agrees_at_first_target=not bool(aux[t]),
            aux_closed_at_ref=not bool(aux[c]),aux_any_open=bool(aux[j:min(b,j+45)].any()))
    pre=cmd[4]
    z['push_close']=score(a[pre:pre+15],aux[pre:pre+15],ref[pre:pre+15])
    return z

@torch.inference_mode()
def run(s):
    src.ch.setup();verify(s)
    ctx=init_stage(s);tok=state_audit()
    m=reload(ctx);r=Runner(m)
    file=D/'paths_private.npz'
    assert sha(file)==read(D/'replay.json')['paths']
    saved=np.load(file)
    obs=[]
    for i in range(8):
        db=database(i,True)
        x=db['x'][0:1]
        z,h=m.augmented(x,observations(x))
        aux=array(m.opening(h[0]).argmax(-1))==1
        main=saved['A4_matched'+str(i)]
        answer=region_eval(main,aux,array(db['cmd']))
        row=dict(i=i,parts=answer,all_windows=score(main==55,aux,array(db['cmd'])==55))
        obs.append(row)
    result=dict(lock=tok,field=obs)
    for sp in ['val','test']:
        data,d=split(sp,True)
        ev=DemoEval(data,d)
        x=ev.x[0,ev.ix];w=ev.w[0,ev.ix]
        z,h=m.augmented(x,w)
        ans,_=r.decode(z,w,ev.f[0,ev.ix],ev.t[ev.ix],route=ev.rt[ev.ix])
        primary=array(ans[:,1:,0])==2;aux=array(m.opening(h).argmax(-1))==1
        def flatten(y):
            return np.concatenate([v[:n]for v,n in zip(y,ev.lens)])
        a,b=flatten(primary),flatten(aux)
        ok=d['ok']
        result[sp]=score(a[ok],b[ok],d['goal'][ok]==2)
    assert tok==state_audit();verify(s)
    save('agreement',result)
    print(result['val'],result['test'],flush=True)
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
