"""Validate the best paired model before field evaluation and keep the original Focus model for comparison."""
from fit_offset import *
from open_sensitivity import replace_stream
from staged_replay import WIDTH
def select():
    rows=[read(D/n)for n in ['refit_pick.json','anchor_pick.json']]
    picks=[row['pick']for row in rows]
    # The same scalar rank, data and update budget apply to all six paired variants.
    pick=min(picks,key=lambda r:(r['cost'],r['step']))
    data=dict(pick=pick,choices=sum([r['choices']for r in rows],[]))
    assert not (D/'final_pick.json').exists()
    save('final_pick.json',data)
    print('CHOICE',pick,flush=True)
def final():
    pick=read(D/'final_pick.json')['pick']
    fp=D/(pick['tag']+'_best.pt')
    assert sha(fp)==pick['sha']
    ck=load(fp)
    assert ck['parent']==sha(A23) and ck['steps']==pick['step']
    m=OffsetHead(ck['dim'])
    m.load_state_dict(ck['params'],strict=True)
    return m.cuda().requires_grad_(False).eval()
@torch.no_grad()
def pathway(r,m,b,original=False):
    x,f,t=go(b['x']),go(b['stage']),go(b['t'])
    coeff=torch.cat([m.step(a,c)for a,c in zip(x.split(256),f.split(256))])
    if original:coeff.zero_()
    s,phase,logits=r.walk(x[None],f[None],t[None],coeff[None])
    cmd=WIDTH[arr(s[0,1:,0]).astype(int)]
    if original:
        assert np.array_equal(cmd,arr(b['a23'])) and torch.equal(s[0,1:].cpu(),b['prior_output'])
        assert torch.equal(phase[0].cpu(),b['cls']) and torch.equal(logits[0].cpu(),b['logit'])
    delta=correction(coeff,s[0,:-1])
    raw=logits[0,:,0]-logits[0,:,1:].amax(1)
    return dict(w=cmd,before=arr(s[0,:-1]),stage=arr(phase[0]),delta=arr(delta),margin=arr(raw+delta))
def assess():
    from paired_offsets import collect
    import paired_offsets
    from recode import Trunk
    paired_offsets.load_contact=load_contact
    seed()
    assert audit()==read(D/'heldout.json')['meta']
    m=final()
    pick=read(D/'final_pick.json')['pick']
    out={}
    for sp in ['val','test']:
        if sp=='test' and not (D/'test_offset.json').exists():
            collect(sp,Trunk(),Replay())
        ev=Evaluate(sp)
        row=ev.assess(m)
        counts,g,_,_,_=ev.d.run(ev.r,with_logits=True)
        assert counts==read(D/'heldout.json')[sp]['A23']['counts']
        dx=torch.cat([m(a)[0].detach() for a in ev.x.flatten(0,1).split(512)]).view(*ev.x.shape[:2],5)
        counts2,g2,_,_,_=ev.d.run(ev.r,dx,True)
        assert row['val']==counts2
        if sp=='val':
            best=read(D/(pick['tag']+'_done.json'))['best']
            assert row['val']==best['val']and row['cost']==pick['cost']
        ph=ev.d.b['aux']
        early=[]
        for ep in ev.d.b['episodes']:
            k,e,r=ep.values()
            at=np.flatnonzero((g2[k]==0)&(r<e[1])&ev.d.b['valid'][k])
            early.append(int(r[at[0]]-e[0])if len(at)else None)
        row['different']=[int(sum((g!=g2)&(ph==j)&ev.d.b['valid']))for j in range(10)]
        print(sp,row['val']['full'],row['val']['kept'],early,[u['close']for u in row['probes'].values()],flush=True)
        out[sp]=row
        del ev
    save('final_demo.json',dict(data=out,choice=pick))
    print('PASS')
if __name__=='__main__':
    if '--select'in sys.argv:select()
    assess()
