"""Isolated offline checkpoint and full inference from original image pairs.
No console, control process or device is invoked.
"""
from origin import *
from field import *
from adapter import Replay
from observation import load_reference
import time
ACTUAL=['adapter.py','kinetic_input.py','strong.py','amplitude.py','pose_input.py','signals.py','coordinates.py','observation.py']
def package(name):
    lock=result('locked')
    ck=weights(name)
    assert lock['choice']==name and lock['head']==result(name+'_done')['weight']
    assert ck['base']==BASE_SHA and ck['jaw']==JAW_HASH
    src=load(BASE_PT)
    state=dict(src['decoder'])
    delta={'policy_head.'+k:v for k,v in ck['model'].items()}
    assert set(delta)=={k for k in state if k.startswith('policy_head.')}
    state.update(delta)
    changed=[k for k in state if not torch.equal(state[k],src['decoder'][k])]
    assert len(changed)==8 and all(k.startswith(('policy_head.share.','policy_head.mean_layer.'))for k in changed)
    for suffix in ['weight','bias']:
        k='policy_head.mean_layer.'+suffix
        assert torch.equal(state[k][6::7],src['decoder'][k][6::7])
    assert result('statistics')['file']==sha(DEST/'statistics_private.pt')
    meta=dict(src['specialization'],name=name,updates=ck['step'],base=BASE_SHA,jaw=JAW_HASH,
            original=src['specialization'],mode=ck['mode'],sensor=load_reference(),
            adapter={k:sha(DEST/k)for k in ACTUAL})
    key=name+'_offline'
    p=DEST/(key+'.pt')
    if not p.exists():store_pt(key,{**src,'decoder':state,'specialization':meta})
    final=load(p)
    meta1=final['specialization']
    def without(d,k):return {n:v for n,v in d.items()if n!=k}
    assert without(meta1,'sensor')==without(meta,'sensor')
    assert without(meta1['sensor'],'matrix')==without(meta['sensor'],'matrix')
    assert torch.equal(meta1['sensor']['matrix'],meta['sensor']['matrix'])
    assert final['prompt']==inc.PROMPT and final['parent']==inc.PARENT and np.array_equal(U,final['action_units'])
    assert all(torch.equal(v,final['decoder'][k])for k,v in state.items())
    source_model('cpu').load_state_dict(final['decoder'],strict=True)
    cfg=profile()
    cfg.update(checkpoint=p.relative_to(WORK).as_posix(),sha256=sha(p))
    assert {k for k in cfg if cfg[k]!=P[k]}=={'sha256','checkpoint'}
    info=dict(name=name,step=ck['step'],changed=changed,kept=len(state)-len(changed),parent=BASE_SHA,
        pretrain=inc.PARENT,head=lock['head'],jaw=JAW_HASH,weight=sha(p),size=p.stat().st_size,
        sensor=result('statistics')['file'],mode=ck['mode'],axis=meta['axis'],adapter=meta['adapter'],
        unchanged_jaw_rows=True,station_ok=verify(),package_code=sha(Path(__file__)))
    assert info['station_ok']
    write(name+'_bundle',info)
    return cfg,meta1
@torch.inference_mode()
def audit(name,smoke):
    begin()
    cfg,meta=package(name)
    m=Replay(cfg,meta,U)
    rows=[];times=[]
    for i in range(6):
        rec=Recorded(i)
        old=previous_cache('centered',i);aligned=cached('aligned',i)
        ref=load(DEST/f'{name}_{i}_private.pt')
        assert sha(DEST/f'{name}_{i}_private.pt')==result(name+'_field')['caches'][i]
        m.reset_history()
        n=12 if smoke else len(rec.sent)
        out=[];phase=[];mode=[];jaw=[];orig=[];motion=[];last=[]
        for j in range(n):
            args=rec.payload(j)
            ts=time.perf_counter()
            target=m.predict_window(*args)
            dt=(time.perf_counter()-ts)*1.e3
            t=m.trace
            assert t['ready'] and not t['missing_state_indices']
            times.append(dt)
            out.append(target);phase.append(t['m6_stage']);mode.append(m.component);jaw.append(t['jaw_logits'])
            orig.append(m.core.latent.clone());motion.append(m.embedding.clone());last.append(m.conditioned.clone())
        v=torch.as_tensor(out,dtype=torch.float64)
        error=float(abs(v-ref['p'][:n]).max())
        z=[float(abs(torch.cat(u).cpu()-p['z'][:n]).max())for u,p in zip([orig,motion,last],[old,aligned,ref])]
        print(i,n,error,z,flush=True)
        assert error<1.e-10 and max(z)==0
        assert torch.equal(old['phase'][:n],torch.tensor(phase))
        assert torch.equal(ref['component'][:n],torch.tensor(mode))
        assert torch.equal(old['logits'][:n],torch.tensor(jaw,dtype=torch.float64))
        assert torch.equal(v[:,6],old['p'][:n,6])
        if smoke:break
        x,_=projected(rec,dict(ref,p=v));y,_=projected(rec,old)
        assert np.array_equal(x[:,6],y[:,6]) and set(x[:,6])<={5,30,55}
        rows.append(dict(trial=i+1,rows=n,max_error=error,latent_errors=z,component=True,jaw=True,
            phase=True,dispatch_jaw=True,inputs=SOURCES[i][2]))
    assert verify()
    if not smoke:
        assert sum(d['rows']for d in rows)==1832
        write(name+'_verification',dict(records=rows,weight=cfg['sha256'],jaw=JAW_HASH,
           station_ok=True,at=clock(),peak_mib=torch.cuda.max_memory_reserved()//1048576,source=sha(Path(__file__)),
           offline_ms=rnd(np.percentile(times,[50,95,99,100]),4)))
    print('PASS PACKAGED RGB',flush=True)
if __name__=='__main__':audit(sys.argv[1],'--smoke'in sys.argv)
