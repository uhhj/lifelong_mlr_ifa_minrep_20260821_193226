"""Independently load a frozen follow-up and replay all images. Reuse verified control."""
from reencode import *
from audit_pull import main as compare
from test_rail import test

def validate_follow(which='follow'):
    init()
    assert read(D/(which+'.json'))['station_ok']
    profile=merge(which)
    expected=read(D/'selected_reproduction.json')['replay']['baseline']
    model=I2Ready(profile)
    results=[]
    for i,(tag,logh,ih,n) in enumerate(SOURCES):
        assert sha(D/('private_baseline_%d.pt'%i))==expected[i]['hash']
        old=cache('baseline',i)
        a=replay(i,model)
        assert all(torch.equal(a[k],old[k])for k in ['z','q','m5','phase','logits'])
        assert torch.equal(a['p'][:,6],old['p'][:,6])
        path=D/('private_'+which+'_%d.pt'%i)
        if path.exists():
            assert torch.equal(cache(which,i)['p'],a['p'])
        else:pt(path.name,a)
        results.append(dict(tag=tag,log_sha=logh,inputs_sha=ih,n=n,goal_edges=edges(a['p'][:,6]),
                m5_weight_max=float(a['m5'].abs().max()),same_stage=True,same_features=True,same_logits=True,
                arm_differences=int((old['p'][:,:6]!=a['p'][:,:6]).any(1).sum()),
                jaw_differences=int((old['p'][:,6]!=a['p'][:,6]).sum()),hash=sha(path)))
        print(which,i,n,results[-1]['jaw_differences'],flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    assert unchanged()
    save(which+'_reproduction.json',dict(replay={'baseline':expected,which:results},when=clock(),
           unchanged=unchanged(),peak_mib=torch.cuda.max_memory_reserved()//1048576))
    compare(which)
    test(which)
    assert unchanged()
    print('PASS',which,flush=True)
if __name__=='__main__':validate_follow(*sys.argv[1:])
