"""Immutable acquisition-time caches; uniform old-task slots, independent sampling RNG."""
from runtime import *


def tensor_sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def load_memory(arm,stage):
    out={}
    for task in range(6,stage):
        p=memory_path(arm,task);m=js(R/('MEMORY_%s_%d.json'%(arm,task)))
        assert sha(p)==m['cache_sha256'] and m['count']<=MEMORY_PER_TASK
        x=torch.load(p,map_location='cpu');assert len(x['rows'])==m['count']
        assert x['source_sha256']==m['source_sha256']==sha(model_path(arm,task))
        for row,meta in zip(x['rows'],m['rows']):
            assert tensor_sha(row['feature'])==meta['feature_sha256']
            assert tensor_sha(row['action'])==meta['action_sha256']
            assert row['action'].shape==(7,) and torch.isfinite(row['action']).all()
            assert 'mu' not in row and 'sd' not in row and row['source']=='online'
            assert 1<=len(row['feature'])<=8 and tuple(row['feature'].shape[1:])==(4,512)
        out[task]=x
    assert sum(len(x['rows']) for x in out.values())<=512
    return out

def slots(memory,stage,step):
    tasks=list(range(6,stage));out=[]
    if not tasks:return out
    for slot in range(ANCHOR_BATCH):
        task=tasks[(step*ANCHOR_BATCH+slot)%len(tasks)];rows=memory[task]['rows']
        if not rows:out.append((task,None));continue
        g=np.random.RandomState(20261025+stage*1000000+step*ANCHOR_BATCH+slot)
        out.append((task,int(g.randint(len(rows)))))
    return out


def retention(policy,memory,stage,step):
    """Independent unweighted action-likelihood oracle used only in admission."""
    sequence=slots(memory,stage,step)
    zero=next(p for p in policy.parameters() if p.requires_grad).sum()*0
    value=zero; groups={}; total=0
    for task,index in sequence:
        if index is None:continue
        r=memory[task]['rows'][index]
        groups.setdefault((task,len(r['feature'])),[]).append(r)
    for _,rows in sorted(groups.items()):
        device=zero.device
        x=torch.stack([r['feature'] for r in rows]).to(device)
        u=torch.stack([r['action'] for r in rows]).to(device)
        h=policy.temporal_encode(x)[:,-1]
        dist=policy.policy_head(h,train=True)
        terms=-dist.log_prob(u)*policy.policy_head.loss_coef
        assert terms.shape==(len(rows),)
        value=value+terms.sum()*(1./ANCHOR_BATCH)
        total+=len(rows)
    return value,zero,dict(slots=len(sequence),actual=total,empty_slots=len(sequence)-total,forward_calls=len(groups),selection=sequence)
