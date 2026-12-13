"""Lock two validation selections before test or field evaluation. Never open any hardware."""
from eval_staged import *
from field_staged import field_data,field_eval
import fcntl

V=D/'scores'
V.mkdir(exist_ok=True)
CONTROLS=[('J35',35),('P10',10),('splice',0)]

def wait_training(g):
    while not (D/g/'complete.json').exists():
        if not Path('/proc',(D/'train.pid').read_text().strip()).exists():
            raise RuntimeError('training exited before '+g)
        time.sleep(7)
    info=read(D/g/'complete.json')
    assert info['updates']==16050 and info['train_code']==T.file_hash(D/'train_staged.py')
    return info

def summary(v):
    return {k:w for k,w in v.items() if k!='episodes'}

def score(data,ds,net,split,g,epoch):
    p=V/f'{split}_{g}_{epoch:03d}.json'
    h=T.file_hash(D/'eval_staged.py')
    if g in GROUPS:
        w=T.file_hash(D/g/f'ema_{epoch:03d}.pt')
    else:
        w={'J35':HASH_J,'P10':HASH_P,'splice':HASH_J+'+'+HASH_P}[g]
    if not p.exists():
        item=evaluate(data,ds,net,g,epoch)
        item.update(weight=w,split=split,code=h)
        T.json_write(p,item)
    v=read(p)
    assert v['weight']==w and v['code']==h and v['epoch']==epoch and v['group']==g
    print(split,g,epoch,v['risk'],v['summary']['drift32'],v['summary']['hold'],v['summary']['pair'],flush=True)
    return summary(v)

def main():
    assert (D/'vecheck.log').read_text().strip().endswith('ok')
    assert protocol()==read(D/'index.json')['profile']
    ds=tr.Dataset('J')
    f=model(ds,False)
    net=model(ds,True)
    val=prep(episodes(ds,'val'),f,net)
    controls=[score(val,ds,net,'val',g,epoch) for g,epoch in CONTROLS]
    candidates={}
    for g in GROUPS:
        wait_training(g)
        candidates[g]=[score(val,ds,net,'val',g,epoch) for epoch in range(5,51,5)]
    def key(v):return v['risk'],v['summary']['drift32'],v['epoch']
    chosen={g:min(candidates[g],key=key) for g in GROUPS}
    pick=min(GROUPS,key=lambda g:key(chosen[g]))
    lock=dict(at=T.stamp(),selected=chosen,pick=pick,order='validation only; earlier field observations excluded from selection')
    if (V/'locked.json').exists():
        earlier=read(V/'locked.json')
        assert earlier==dict(lock,at=earlier['at'])
        lock=earlier
    else:T.json_write(V/'locked.json',lock)
    print('locked',pick,{k:v['epoch'] for k,v in chosen.items()},flush=True)
    del val,net
    net=model(ds,True)
    test=prep(episodes(ds,'test'),f,net)
    choices=CONTROLS+[(g,chosen[g]['epoch']) for g in GROUPS]
    tests={g:score(test,ds,net,'test',g,epoch) for g,epoch in choices}
    assert all(v['at']>=lock['at'] for v in tests.values())
    T.json_write(V/'selection.json',dict(validation=candidates,controls=controls,lock=lock,test=tests))
    del test,net
    net=model(ds,True)
    archive=prep(field_data(ds),f,net,field=True)
    results={}
    for g,epoch in choices:
        results[g]=field_eval(archive,ds,net,g,epoch)
        print('field',g,results[g][0]['reopen'],results[g][0]['compared'],flush=True)
    T.json_write(V/'field.json',dict(at=T.stamp(),code=T.file_hash(D/'field_staged.py'),results=results))
    print('evaluation complete',flush=True)

if __name__=='__main__':
    with (D/'score.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
