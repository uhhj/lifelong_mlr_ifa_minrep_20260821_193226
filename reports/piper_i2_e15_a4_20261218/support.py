"""Availability of reference grasp events and paired action/phase discrepancies."""
from compare import *

def available(sp):
    d=src.details(sp)
    gap=np.load(CACHE/'gap_after.npy')
    stamps=np.load(CACHE/'stamps_ns.npy')
    valid=np.load(CACHE/'gripper_valid.npy')
    facts=[]
    for i,(k,e,_)in enumerate(d['es']):
        for z in range(2):
            c=e[z*2]
            slots=c+np.arange(12)
            j=d['j'][k];a=j[d['ok'][k]]
            n=np.isin(slots,a).sum()
            if n:continue
            ranges=slots[:,None]+np.arange(-7,7)
            excluded=gap[ranges].any(1)
            idx=np.flatnonzero(gap[c-7:c+18])+c-7
            facts.append(dict(episode=i+1,object=z,
                        available=n,present=int(np.isin(slots,j).sum()),raw_labels=int(valid[slots].sum()),
                        excluded_by_gap=int(excluded.sum()),gap_offsets=(idx-c).tolist(),
                        gaps_ms=np.round((stamps[idx+1]-stamps[idx])/1e6,3).tolist(),
                        first_offset=int(a[a>=c][0]-c)))
    return facts

@torch.inference_mode()
def run(s):
    src.ch.setup();verify(s)
    ctx=init_stage(s);tok=state_audit()
    out=dict(lock=tok,availability={k:available(k)for k in ('train','val','test')},first_after={})
    for name in ('A2','A4'):
        data,d=split('test',name=='A4')
        m=baseline(ctx) if name=='A2'else reload(ctx)
        r=Runner(m)
        ev=DemoEval(data,d)
        z=encode_seq(m,ev.x[0,ev.ix],ev.w[0,ev.ix])
        out['first_after'][name]={}
        for ver in ['matched','causal']:
            route=ev.rt[ev.ix] if ver=='matched'else None
            h,_=r.decode(z,ev.w[0,ev.ix],ev.f[0,ev.ix],ev.t[ev.ix],route=route)
            a=array(h[:,1:,0]).astype(int)
            rows=[]
            for u in out['availability']['test']:
                i=u['episode']-1
                k,e,_=d['es'][i]
                c,l=e[2:4]
                after=np.flatnonzero((d['j'][k]>=c)&(d['j'][k]<l)&d['ok'][k])
                hits=after[a[i,after]==1]
                rows.append(dict(episode=i,n=len(after),first_target=int(rep.MM[a[i,after[0]]]),
                   first_correct_offset=int(d['j'][k[hits[0]]]-c)if len(hits)else None))
            out['first_after'][name][ver]=rows
    print(out,flush=True)
    # At the observed decisions only, condition on the same prefix and inspect each class.
    rows=[]
    m=reload(ctx)
    u=Runner(m)
    for i in range(8):
        db=database(i,True)
        x=db['x'][0:1];w=observations(x)
        z,st,pred,_=rep.decode_main(u,db,True)
        e=archived.boundaries(array(db['cmd']))
        t=array(db['times']).astype(float)
        _,joint=m.augmented(x,w)
        phase=m.substage(joint[0]).softmax(-1)
        aux=m.opening(joint[0]).softmax(-1)
        points=[]
        def item(j,kind):
            prior=st[:,j];pr=m.phase(db['stage'][0,j:j+1],prior)
            c=m.context(prior,db['times'][j:j+1],w[0,j:j+1],pr)
            y=m.logits(z[0,j:j+1],prior[:,0],c)[0]
            probs=y.softmax(-1)
            return dict(tag=kind,phase=int(phase[j].argmax()),phase_p=round(float(phase[j].max()),4),
                aux_open=round(float(aux[j,1]),4),cls=int(probs.argmax()),p=round(float(probs.max()),4),
                prior=int(rep.MM[int(prior[0,0])]),goal=int(pred[j]),
                width_mm=round(float(w[0,j,0]),2))
        first=rep.first(pred[:e[0]]!=55)
        if first is not None:points.append(item(first,'early_handle'))
        if i>=3:
            for obj,(tag,(a,l,b)) in enumerate(archived.profile(e).items()):
                begin=a+[18,15][obj]
                lost=np.flatnonzero((pred[begin-1:l-1]==[5,30][obj])&(pred[begin:l]==55))+begin
                for v in lost:points.append(item(v,tag+'_false_open'))
                seq=pred[l:min(b,l+45)]
                back=rep.first((seq!=55)&(np.cumsum(seq==55)>0))
                if back is not None:
                    y=item(l+back,tag+'_reverse')
                    y['to_next_ms']=rep.time_ms(t,b,l+back)
                    y['elapsed_ms']=rep.time_ms(t,l+back,l)
                    y['width_since_reference']=round(float(w[0,l+back,0]-w[0,l,0]),3)
                    points.append(y)
        rows.append(dict(i=i,points=points))
    out['paired_views']=rows
    assert tok==state_audit();verify(s)
    save('support',out)
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
