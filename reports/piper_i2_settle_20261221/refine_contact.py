"""Reinforce the phase distinction between the first grasp and the later push.
All training labels and condition changes apply only to replayed training data.
"""
from motor_fit import *
def phase_cost(m,a,idx):
    # Same finger appearance and arm state with prior block handling.
    # The contact specialist should defer to the unmodified original arm in this history.
    ids=idx[::3]
    ctx=a['con'][ids].clone()
    ctx[:,7]=1.
    z,_,_=m(a['g'][ids],a['sem'][a['ids'][ids]],ctx)
    l=-z.log_softmax(1)[:,ORIGINAL]
    return .6*l.mean()+.15*l.max()
@torch.no_grad()
def quality(m,a):
    res=assess(m,a)
    valid=(a['src']==0)&(a['cls']==ORIGINAL)&(a['con'][:,7]==1.)
    use=torch.where(valid)[0]
    out=torch.cat([forward(m,a,i)[0]for i in use.split(500)])
    worst=met((1.-out.softmax(1)[:,ORIGINAL]).max())
    res['late']=dict(count=int(len(out)),confusion=int((out.argmax(1)!=ORIGINAL).sum()),peak=worst)
    res['score']=met(res['cost']+2.*worst)
    return res
def run_stage(smoke=False):
    seed(4416,False);audit()
    tr=review_set('train');val=review_set('val')
    name='paired'
    fp=D/(name+'_best.pt');ck=load(fp)
    assert sha(fp)==read(D/'paired_fit.json')['model']
    m=network(ck).requires_grad_(True)
    opt=torch.optim.AdamW(m.parameters(),lr=.0006,weight_decay=.004)
    total=12 if smoke else 648
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0007,total_steps=total,pct_start=.10,final_div_factor=18.)
    rx=torch.Generator().manual_seed(17163)
    draws=torch.multinomial(tr['weights'],total*BATCH,replacement=True,generator=rx).reshape(total,BATCH)
    chosen=None;history=[];init=quality(m,val)
    log('base',init['score'],init['late'])
    for step,ids in enumerate(draws,1):
        m.train();opt.zero_grad(set_to_none=True)
        err=loss(m,tr,ids,name)+.32*phase_cost(m,tr,ids)
        assert torch.isfinite(err)
        err.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
        opt.step();sch.step()
        if step%54==0 or step==total:
            v=quality(m,val)
            item=dict(step=step,value=met(err),norm=met(norm),val=v)
            history.append(item)
            if not chosen or v['score']<chosen['val']['score']:
                chosen=item
                best=dict(spec=ck['spec'],params=copy.deepcopy(m.state_dict()),step=step,tag='revisit',parents=tr['parents'],start=sha(fp))
            log(step,v['score'],v['late'],v['recall'],v['fp'])
    final=quality(network(best),val)
    assert abs(final['score']-chosen['val']['score'])<1.e-5
    seen=len(torch.unique(tr['ep'][tr['ids'][draws.flatten()]]))
    res=dict(choice=chosen,base=init,updates=total,episodes=seen,batch=BATCH,seed=4416)
    if not smoke:
        assert seen==50 and final['score']<init['score']
        res['model']=pack('revisit_best.pt',best)
        save('revisit_history.json',history);save('revisit_fit.json',res)
        if not (D/'first_pick.json').exists():save('first_pick.json',read(D/'motion_pick.json'))
        assert not (D/'selection.json').exists()
        save('motion_pick.json',dict(name='revisit',step=chosen['step'],sha=res['model'],
            val_cost=chosen['val']['score'],origin='paired',parent=sha(fp)))
    log('PASS',chosen['step'],seen)
if __name__=='__main__':
    run_stage(True)
    if 'smoke'not in sys.argv:run_stage(False)
