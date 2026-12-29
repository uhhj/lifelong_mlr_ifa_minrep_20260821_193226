from runtime import *
from memory import slots,tensor_sha

def load_memory(arm,stage):
    from memory import load_memory as load_acquired
    out=load_acquired(arm,stage)
    for task,x in out.items():
        meta=js(R/('MEMORY_%s_%d.json'%(arm,task)))
        ids=set(int(row['trajectory']) for row in x['rows'])
        assert meta['training_attempts']==10 and len(ids)==meta['collection_successes']
        assert all(row['source']=='online' for row in x['rows'])
        assert all(0<=i<10 for i in ids)
        x['support']=len(ids)/10.;x['support_trajectories']=sorted(ids)
    return out

def weights(memory,arm):
    q={t:m['support'] for t,m in memory.items()}
    if arm=='S':return {t:1. for t in q}
    if arm=='U':return {t:sum(q.values())/len(q) for t in q}
    if arm in ['Q','G']:return q
    assert arm=='C';return {t:0. for t in q}

def from_selection(policy,memory,selection,ww,denominator):
    zero=next(p for p in policy.parameters() if p.requires_grad).sum()*0
    ex=zero;rt=zero;groups={};actual=0;contrib={}
    for task,i in selection:
        if i is not None:
            row=memory[task]['rows'][i];groups.setdefault((task,len(row['feature'])),[]).append(row)
    for (task,length),rows in sorted(groups.items()):
        x=torch.stack([r['feature'] for r in rows]).to(zero.device)
        u=torch.stack([r['action'] for r in rows]).to(zero.device)
        assert u.shape==(len(rows),7) and not u.requires_grad and 1<=length<=8
        h=policy.temporal_encode(x)[:,-1]
        dist=policy.policy_head(h,train=True)
        a=-dist.log_prob(u)*policy.policy_head.loss_coef
        assert a.shape==(len(rows),)
        factor=ww[task]/denominator
        ea=a.sum()*factor;ex=ex+ea;actual+=len(rows)
        v=contrib.setdefault(str(task),dict(windows=0,weighted_nll=0.,weighted_route=0.,support_weight=ww[task]))
        v['windows']+=len(rows);v['weighted_nll']+=float(ea.detach())
    return ex,rt,dict(slots=len(selection),actual=actual,empty_slots=len(selection)-actual,forward_calls=len(groups),selection=selection,contributions=contrib)

def retention(policy,memory,stage,step,arm='S'):
    return from_selection(policy,memory,slots(memory,stage,step),weights(memory,arm),ANCHOR_BATCH)
