"""Post-selection checks: prior-task transfer, episode variation and file integrity."""
from windows import *

def per_demo(net,b):
    with torch.no_grad():
        pred=rawhead(net.policy_head,b.z[:b.n])
        p=numpy(modal(pred[0],pred[2])[:,:6]*b.u)
    err=abs(np.degrees(p-numpy(b.goal[:b.n])))
    q=b.q[:b.n];phase=numpy(b.phase[:b.n]);tag=numpy(b.group[:b.n])
    near=numpy(b.valid[:b.n])
    residual=np.linalg.norm(fk(q+p)[0]-b.target_xyz[:b.n],axis=1)
    return [dict(n=int((tag==i).sum()),n_app=int((near&(tag==i)).sum()),
                 all_deg=float(err[tag==i].mean()),app_deg=float(err[near&(tag==i)].mean()),
                 j46_deg=float(err[near&(tag==i)][:,[3,5]].mean()),
                 approach_mm=float(residual[near&(tag==i)].mean()),
                 last_deg=float(err[(tag==i)&(phase>=4)].mean())) for i in np.unique(tag)]

@torch.no_grad()
def audit():
    setup()
    chosen=read(OUT/'selection2.json')
    latest=read(OUT/'verified2.json')
    assert chosen['sha']==latest['head']
    original=decoder()
    candidate=copy.deepcopy(original)
    finalpath=OUT/(chosen['selected']+'_offline.pt')
    assert sha(finalpath)==latest['sha']
    state=load(finalpath)
    candidate.load_state_dict(state['decoder'],strict=True)
    original_state=original.state_dict()
    changed=[k for k,v in candidate.state_dict().items()if not torch.equal(v,original_state[k])]
    assert changed and all(k.startswith('policy_head.')for k in changed)
    # Classifier proof from the original training outcome to the loaded deployment file.
    entry=read(JAW/'A23.json')
    compiled=read(JAW/'compiled_A23.json')
    assert entry['best']['epoch']==13
    assert entry['weight']==sha(JAW/'A23.pt')==compiled['head']
    assert compiled['step']==JAW_HASH and compiled['base']==FROZEN
    va=inc.data('val')
    tst=Bank('test',original.policy_head)
    old,new=[dict(previous=inc.report(net,va),episodes=per_demo(net,tst))for net in (original,candidate)]
    assert len(new['episodes'])==len(old['episodes'])==8
    reference=read(BASE/'history.json')[14]['val']
    assert all(abs(reference[k]['mae']-v['mae'])<.002 for k,v in old['previous'].items())
    print('previous tasks',[(k,v['mae'],new['previous'][k]['mae'])for k,v in old['previous'].items()],flush=True)
    x=read(OUT/'archive.json');r=read(OUT/'support.json')['items']
    assert not set(z['source']for z in r)&set(v['hash'] for v in x['inputs'])
    assert len(set(z['source']for z in r))==25
    assert all(sha(OUT/(k+'_latent.pt'))==read(OUT/(k+'_latent.json'))['sha']for k in ['train','val','test'])
    for suff in ('','2'):
        data=read(OUT/('selection'+suff+'.json'))
        for run in data['all']:
            name=run['variant']
            assert sha(OUT/(name+'_best.pt'))==run['sha']
            history=read(OUT/(name+'_history.json'))
            assert [r['step'] for r in history]==list(range(120,2401,120))
            assert min(history,key=lambda x:x['val']['score'])['step']==run['best']['step']
        assert data['selected']==min(data['all'],key=lambda x:x['best']['val']['score'])['variant']
    assert unchanged()
    save('transfer.json',dict(old=old,new=new,entry_epoch=entry['best']['epoch'],jaw_source=entry['weight'],
        jaw_step=compiled['step'],changed=changed,independent_sources=True,station_files=len(read(OUT/'before.json')),
        station_unchanged=True,labels=inc.TASK_NAMES,peak_mib=torch.cuda.max_memory_reserved()/1048576))
    print('verified',flush=True)
if __name__=='__main__':audit()
