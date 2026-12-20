"""Immutable offline decoder bundle with motion coordinates and reproducibility checks."""
from refresh_state import *
from arm_axes import reference
from offline_adapter import ReplayAdapter
def pack(name):
    ck=checkpoint(name)
    src=load(ORIGINAL)
    assert ck['base']==DIGEST and ck['jaw']==JAW_HASH and ck['init']=='baseline'
    enc,axis=coding(ck['mode'])
    assert enc in RECENT and ck['mode']in LOCAL
    updated=dict(src['decoder'])
    changes={'policy_head.'+k:v for k,v in ck['model'].items()}
    assert set(changes)=={k for k in updated if k.startswith('policy_head.')}
    updated.update(changes)
    changed=[k for k in updated if not torch.equal(updated[k],src['decoder'][k])]
    assert changed and all(k.startswith(('policy_head.share.','policy_head.mean_layer.'))for k in changed)
    for k in ['weight','bias']:
        key='policy_head.mean_layer.'+k
        assert torch.equal(updated[key][6::7],src['decoder'][key][6::7])
    # Store the training-only calibration in the private weights. No lookup
    # of training examples or demonstration trajectories at inference.
    meta=dict(name=name,updates=ck['step'],base=DIGEST,jaw=JAW_HASH,original=src['specialization'],
         mode=ck['mode'],coordinate=RECENT[enc],scale=val('recent_encoding')['opening'],axis=axis,
         reference=reference().tolist(),adapter=sha(OUT/'offline_adapter.py'))
    obj={**src,'decoder':updated,'specialization':meta}
    key=name+'_offline'
    path=OUT/(key+'.pt')
    if not path.exists():savept(key,obj)
    result=load(path)
    assert result['specialization']==meta and all(torch.equal(v,result['decoder'][k]) for k,v in updated.items())
    assert result['parent']==inc.PARENT and result['prompt']==inc.PROMPT and np.array_equal(result['action_units'],U)
    model('cpu').load_state_dict(result['decoder'],strict=True)
    cfg=profile()
    cfg.update(checkpoint=path.relative_to(WORK).as_posix(),sha256=sha(path))
    assert {k for k in cfg if cfg[k]!=P[k]}=={'sha256','checkpoint'}
    detail=dict(name=name,step=ck['step'],changed=changed,kept=len(updated)-len(changed),parent=DIGEST,base=inc.PARENT,
                 head=val(name+'_done')['weight'],jaw=JAW_HASH,weight=sha(path),size=path.stat().st_size,
                 encoding=enc,axis=axis,adapter=meta['adapter'],station_ok=clean())
    save(name+'_bundle',detail)
    return cfg,meta
@torch.inference_mode()
def verify(name,short):
    prep()
    cfg,meta=pack(name)
    if not short:
        lock=val('locked')
        assert lock['choice']==name and lock['head']==val(name+'_bundle')['head']
    m=ReplayAdapter(cfg,meta,U)
    audit=[]
    for i in range(6):
        rec=Recorded(i)
        ref=cached(name,i)
        old=previous_cache('centered',i)
        m.reset_history()
        n=len(rec.sent)
        if short:n=min(8,n)
        result=[];stage=[];k=[];jaw=[];emb=[];initial=[]
        for j in range(n):
            p=m.predict_window(*rec.payload(j))
            t=m.trace
            assert t['ready'] and not t['missing_state_indices']
            result.append(p);stage.append(t['m6_stage']);k.append(m.component);jaw.append(t['jaw_logits'])
            emb.append(m.embedding.clone());initial.append(m.core.latent.clone())
        a=torch.as_tensor(result,dtype=torch.float64)
        error=float(abs(a-ref['p'][:n]).max())
        z_err=float((torch.cat(emb).cpu()-ref['z'][:n]).abs().max())
        b_err=float((torch.cat(initial).cpu()-old['z'][:n]).abs().max())
        print(i,n,error,z_err,b_err,flush=True)
        assert error<1.e-10 and z_err==0 and b_err==0
        assert torch.equal(old['phase'][:n],torch.tensor(stage)) and torch.equal(ref['component'][:n],torch.tensor(k))
        assert torch.equal(old['logits'][:n],torch.tensor(jaw,dtype=torch.float64))
        assert torch.equal(a[:,6],old['p'][:n,6])
        if short:break
        checked=dict(ref,p=a)
        x,_=projected(rec,checked);y,_=projected(rec,old)
        assert np.array_equal(x[:,6],y[:,6])
        assert set(x[:,6])<={5,30,55}
        audit.append(dict(trial=i,rows=n,max_error=error,motion_embedding=z_err,original_embedding=b_err,
               component=True,jaw=True,stage=True,dispatch_jaw=True,record=SOURCES[i][1],inputs=SOURCES[i][2]))
    assert clean()
    if not short:
        save(name+'_verification',dict(records=audit,weight=cfg['sha256'],jaw=JAW_HASH,station_ok=True,at=clock(),
            peak_mib=torch.cuda.max_memory_reserved()//1048576,source=sha(Path(__file__))))
    print('PASS PACKAGE',flush=True)
if __name__=='__main__':verify(sys.argv[1],'--smoke'in sys.argv)
