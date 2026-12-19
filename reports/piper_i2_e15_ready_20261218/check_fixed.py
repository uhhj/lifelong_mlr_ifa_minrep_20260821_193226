"""Fixed head, unchanged split. Retain original denominators and report missing-event support separately."""
from optimize import *
from reserve import read_reserve
from rollout import gather_plan,encode_seq
from replay_heads import MM,first
TOKEN='e657f57423e7409d74a8cb8f3089d57125575f26de64b12c2a5e62b52feb5ce3'
def check():
    assert sha(ROOT/'selection.json')==TOKEN
    note=read(ROOT/'selection.json')
    assert note['head']==sha(ROOT/'A22.pt')and note['branch']==sha(ROOT/'A10.pt')
    assert note['preflight']==sha(ROOT/'preflight.json')
    return note['test_and_reserve']

def detail(data,d,r,scored):
    ix,lens,route,cases=gather_plan(d)
    ix=torch.as_tensor(ix,device='cuda')
    x=data['x'][0,ix]
    w=observations(x)
    st,phase=r.decode(encode_seq(r.m,x,w),w,data['stage'][0,ix],data['times'][ix])
    targets=np.concatenate([a[:n] for a,n in zip(array(st[:,1:,0]).astype(int),lens)])
    facts=[];switch=[];all_ok=[];total=[];masked=[]
    for i,(k,e,_)in enumerate(d['es']):
        j=d['j'][k];ok=d['ok'][k];out=targets[k]
        group=[];free=[]
        actual=out[ok]
        for t in (0,1):
            c,l,b=e[2*t:2*t+3]
            hit=[];slips=[];slots=[]
            for ref,goal in ((c,t),(l,2),(b,1-t)):
                mask=ok&(j>=ref)&(j<ref+12)
                slots.append(int(mask.sum()))
                yes=np.where(mask&(out==goal))[0]
                hit.append(int(j[yes[0]]-ref)if len(yes)else None)
                cand=np.where(ok&(j>=ref)&(j<(ref+40))&(out==goal))[0]
                slips.append(int(j[cand[0]]-ref)if len(cand)else None)
            orig=scored['per_object'][2*i+t]
            assert orig['grasp']==(hit[0]is not None) and orig['release']==(hit[1]is not None)
            pre=ok&(j>=c-30)&(j<c)
            row=dict(episode=i,object=t,windows=slots,delay=hit,first_40=slips,approach_valid=int(pre.sum()),
                     eligible=bool(slots[0]and slots[1]and pre.any()),earliest_approach_error=None,
                     early_rows=int((pre&(out!=2)).sum()),premature_release_rows=0,reclose_rows=0)
            before=j[pre&(out!=2)]
            if len(before):row['earliest_approach_error']=int(before.min()-c)
            if hit[0]!=None:
                row['premature_release_rows']=int((ok&(j>=c+hit[0])&(j<l)&(out==2)).sum())
            if hit[1]!=None:
                row['reclose_rows']=int((ok&(j>=l+hit[1])&(j<b-6)&(out!=2)).sum())
            facts.append(row);group.append(orig['segment']);free.append(row['eligible'])
        all_ok.append(int(all(group)));total.append(int(all(free)))
        pred=np.diff(np.r_[2,actual])!=0
        switch.append(dict(episode=i,transitions=int(pred.sum()),expected=len(e),first_approach_false=int((out[ok&(j<e[0])]!=2).sum())))
    usable=[r for r in facts if r['eligible']]
    assert sum(all_ok)==scored['counts']['full']
    return dict(per_event=facts,switches=switch,available=sum(total),passed=sum(a*b for a,b in zip(total,all_ok)),
       grasp_observable=sum(int(r['windows'][0]>0)for r in facts),grasp_hits=sum(int(r['delay'][0]!=None)for r in facts),
       usable=len(usable),chains=sum(int(r['eligible']and v['segment'])for r,v in zip(facts,scored['per_object'])),
       pre_rows=sum(v['early_rows']for v in facts),hold_open_rows=sum(v['premature_release_rows']for v in facts),
       reclose_rows=sum(v['reclose_rows']for v in facts))
@torch.inference_mode()
def evaluate(s,sp):
    src.ch.setup()
    names=check();audit(s);ctx=init_stage(s)
    teacher=a4.reload(ctx).requires_grad_(False)
    if sp=='reserve':data,d=read_reserve()
    else:
        assert sp in ('test','val')
        data,d=a4.split(sp,True)
    new=convert(teacher,data)
    if sp=='test':
        h=private('test',{k:v.cpu()for k,v in new.items()})
        save('heldout_cache',dict(cache_hash=h,old=sha(A4DIR/'test_cache.json'),selection=TOKEN))
    index=dict(episodes=len(d['es']),events=sum(len(e)for _,e,_ in d['es']),n=len(d['j']),valid=int(d['ok'].sum()),
             mask_hash=digest(d['ok']),target_hash=digest(d['goal']),idx_hash=digest(d['idx']))
    results={}
    for name in names:
        if name=='A2':db=dict(data,x=data['x'][...,-2616:]);m=a4.baseline(ctx)
        elif name=='A4':db=data;m=teacher
        else:db=new;m=model(ctx,name)
        ev=DemoEval(db,d);r=Runner(m)
        a=ev.run(r,record=True)
        b=ev.run(r,matched=True,record=True)
        if sp in ('test','val')and name in ('A2','A4'):
            assert dict(causal=a,matched=b)==read(A4DIR/'demonstrations.json')[sp][name]
        if sp=='val'and name in ('A10','A22'):
            ref=read(ROOT/(name+'.json'))
            assert ref['validation']==a and ref['matched']==b
        results[name]=dict(causal=a,matched=b,support=detail(db,d,r,a))
        print(sp,name,{k:a['counts'][k]for k in ('full','segment','early_frames','grasp','hold','steady','reverse','kept','opportunity','actual_events')},flush=True)
    audit(s);check()
    save('check_'+sp,dict(selection=TOKEN,sp=sp,source=sha(Path(__file__)),index=index,results=results))
    print('done',sp)
if __name__=='__main__':
    for sp in sys.argv[2:]:evaluate(Path(sys.argv[1]),sp)
