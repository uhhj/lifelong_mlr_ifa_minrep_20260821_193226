"""Reconstruct all five offline observation sequences from logged camera and proprioception.
Use the deployed inference code on files only. Never open a bus, device or UI.
"""
from phase_run import *
from archive_features import records,project,lines
from sustain_predictor import geometry,physical
from retain_predictor import Retain
import runner,cv2
PROFILE='I2-MLR-IFA-E15-Steady1440-Sustain1560-A23-Retain15-20261220'
def original():
    assert (D/'selection.json').exists()
    spec=runner.PROFILES[PROFILE]
    assert spec['gripper_transport']=='pika_usb17'
    assert [spec['gripper_close_mm'],spec['field_m6']['cube_mm'],spec['gripper_open_mm'],spec['duration']]==[5,30,55,30]
    assert [spec['approach']['sha256'],spec['sha256'],spec['retain_step']['sha256']]==[sha(STEADY),sha(SUSTAIN),sha(RETAIN)]
    m=runner.load_policy(spec)
    assert isinstance(m,Retain)
    return m
def pair(m,q):
    a=m.approach(m.core.latent)[0].tolist()
    st=q+np.asarray(a[:6])*m.units
    m.graph.replay()
    h=m.core.obs.cpu().numpy().astype(float)
    x=geometry(h,m.sensor['constants'],(12.7,3.76,1.02,10.))
    z=m.embedding.cpu();ctx=z+torch.as_tensor(x@m.matrix[:x.shape[1]],dtype=z.dtype)
    raw=m.core.net.policy_head(ctx.cuda())[0].tolist()
    su=q+physical(q,np.asarray(raw[:6])*m.units,m.meta)
    return st,su
def field(i):
    p=D/('private_field%d.pt'%i)
    assert (D/'selection.json').exists()
    ref=read(D/'reconstructed.json')[i]
    assert sha(p)==ref['private']
    assert ref['rows']==read(D/'lock.json')['records'][i][3]
    return load(p)
@torch.inference_mode()
def freeze():
    seed(4652);cv2.setNumThreads(1)
    audit();m=original()
    metrics=[]
    with torch.jit.optimized_execution(False):
        for i,(st,h,h1,n) in enumerate(read(D/'lock.json')['records']):
            p,=(WD/'policy_runs').glob(st+'_*I2-*.jsonl')
            assert sha(p)==h and sha(p.with_suffix('')/'inputs.jsonl')==h1
            start=next(r for r in lines(p)if r['event']=='start')
            t0=start['mono_ns'];last=start['initial'];tini=t0
            m.reset_history()
            data={};errs=[];sames=[];checked=0;vis=hashlib.sha256()
            for j,(args,y,row)in enumerate(records(st)):
                before=m.first.memory.detach().cpu().clone()
                cmd=m.predict_window(*args)
                tr=m.trace
                assert tr['ready']and not tr['missing_state_indices']
                q=np.asarray(tr['state_rows'][-1],np.float32)[:6].astype(float)
                steady,su=pair(m,q)
                assert np.array_equal(su if m.transferred else steady,cmd[:6])
                dt=(y['mono_ns']-t0)*1.e-9
                if i<4:
                    assert np.array_equal(cmd,y['p'])and np.array_equal(tr['jaw_logits'],row['plan']['jaw_logits'])
                    assert y['sent'][6]==cmd[6]and row['plan']['arm_model']==tr['arm_model']
                    z=project(cmd,y['measured_at_send'],last,dt,y['q'])
                    errs.append(float(np.max(np.abs(np.asarray(z)-y['sent'][:6]))))
                    assert errs[-1]<1.e-9
                    checked+=1
                x,f,t,state=m.first._input()
                vis.update(args[0].tobytes())
                for k,v in dict(x=x,f=f,t=t,visual=m.core.visual,before=before,raw=tr['jaw_logits'],route=tr['m6_stage'],
                        steady=steady,sustain=su,code=int(state[0,0]),h=args[2],q=y['q'],stamp=y['stamp'],send_ns=y['mono_ns'],
                        meas=y['measured_at_send'],previous=last,recorded=y['sent'],dt=dt,ep=0,
                        seconds=(y['mono_ns']-tini)*1.e-9).items():
                    z=v[0].cpu().clone() if isinstance(v,torch.Tensor)else torch.as_tensor(v,
                        dtype=torch.int64 if k in ('stamp','send_ns','h','route','code','ep')else torch.float64)
                    data.setdefault(k,[]).append(z)
                data.setdefault('wrist',[]).append(torch.from_numpy(args[0][-1,1].transpose(2,0,1).copy()))
                t0=y['mono_ns'];last=y['sent']
            db={k:torch.stack(v)for k,v in data.items()}
            assert len(db['q'])==n and db['h'].shape==(n,8)and torch.equal(db['h'][:,-1],db['stamp'])
            assert db['x'].shape==(n,4158)and db['f'].shape==(n,149)and db['before'].shape==(n,52)
            if i==4:
                prev=PRIOR/'archive_7.pt'
                assert sha(prev)==read(PRIOR/'archive_private.json')[7]['cache']
                arc=load(prev)
                for k in ('x','t','q','recorded','meas','visual','steady','sustain'):
                    assert torch.equal(db[k],arc[k]),(k,(db[k]-arc[k]).abs().max())
            digest=pack('private_field%d.pt'%i,db)
            r=dict(i=i,rows=n,stamp=st,checked=checked,baseline_error=max(errs,default=None),image_digest=vis.hexdigest(),
                private=digest,edges=switches(db['code'],db['ep']==0))
            metrics.append(r);save('reconstructed.json',metrics)
            log(st,n,checked,r['baseline_error'],r['edges'])
    assert sum(y['rows']for y in metrics)==1958
    audit();log('PASS',torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':freeze()
