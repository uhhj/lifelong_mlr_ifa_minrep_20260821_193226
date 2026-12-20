"""Pack the exact same decoder format and verify all non-head tensors."""
from basis import *
def candidate(which='selected'):
    pick=read(D/(which+'.json'))
    assert pick['baseline']==WEIGHT and pick['jaw']==JAW_HASH
    path=D/(pick['chosen']+'_best.pt')
    assert sha(path)==pick['sha']
    result=load(path)
    assert result['base']==WEIGHT and result['updates']==pick['step'] and result['jaw']==JAW_HASH
    return result
def merge(which='selected'):
    tag=read(D/(which+'.json'))
    head=candidate(which)
    orig=load(ORIG)
    updated=orig['decoder'].copy()
    sub={'policy_head.'+k:v for k,v in head['model'].items()}
    assert set(sub)==set(k for k in updated if k.startswith('policy_head.'))
    assert all(updated[k].shape==v.shape for k,v in sub.items())
    updated.update(sub)
    changed=[k for k,v in updated.items() if not torch.equal(v,orig['decoder'][k])]
    assert changed and all(k.startswith(('policy_head.share.','policy_head.mean_layer.')) for k in changed)
    for k in ['weight','bias']:
        item='policy_head.mean_layer.'+k
        assert torch.equal(updated[item][6::7],orig['decoder'][item][6::7])
    meta=dict(base=WEIGHT,jaw=JAW_HASH,updates=tag['step'],name=tag['chosen'],original=orig['specialization'])
    name=tag['chosen']+'_offline.pt'
    obj={**orig,'specialization':meta,'decoder':updated}
    if not (D/name).exists():pt(name,obj)
    test=load(D/name)
    assert test['specialization']==meta
    assert all(torch.equal(v,test['decoder'][k])for k,v in updated.items())
    dec=decoder('cpu')
    dec.load_state_dict(test['decoder'],strict=True)
    profile=copy.deepcopy(P)
    profile['checkpoint']=(D/name).relative_to(WORK).as_posix()
    profile['sha256']=sha(D/name)
    assert all(profile[k]==v for k,v in P.items()if k not in ['checkpoint','sha256'])
    status=dict(weight=profile['sha256'],parent=WEIGHT,step=tag['step'],name=tag['chosen'],head=tag['sha'],
         bytes=(D/name).stat().st_size,changed=changed,jaw=P['jaw_step']['sha256'],
         transport=P['gripper_transport'],unchanged=unchanged(),config_changes=['checkpoint','sha256'])
    assert status['unchanged']
    save(which+'_artifact.json',status)
    return profile
if __name__=='__main__':
    init(False)
    print(merge()['sha256'],flush=True)
