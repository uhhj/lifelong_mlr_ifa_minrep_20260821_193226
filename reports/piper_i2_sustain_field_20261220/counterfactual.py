"""In-memory comparison using only recorded eight-frame windows. No input device or actuator."""
from pathlib import Path
from functools import lru_cache
from copy import deepcopy
import json,sys,hashlib
import numpy as np
import cv2,torch
S=Path(sys.argv[1])
sys.path.insert(0,str(S))
import runner
from sustain_predictor import Sustain,physical
from i1_eef_ik import fk
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated
from i2_m5_motion import blend_target
WD=S.parent
STAMPS=["20261220_211928","20261220_212020","20261220_150317","20261220_150417","20261220_150631","20261220_150738","20261220_150902","20261217_205040"]
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def lines(f):return [json.loads(y)for y in f.open('rb') if y.strip()]
@lru_cache(maxsize=192)
def image(p):
    rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
    return np.stack(np.hsplit(rgb,2))
def records(st,limit=None):
    p,=(WD/'policy_runs').glob(st+'_*I2-*.jsonl')
    r=p.with_suffix('');a=[x for x in lines(p)if x.get('sent')]
    h={x['stamp']:x for x in lines(r/'inputs.jsonl') if x.get('mode_at_query')=='execute'}
    for y in a[:limit]:
        row=h[y['stamp']]
        w=row['window']
        pix=np.stack([image(r/z['images']['model'])for z in w])
        seq=[tuple(z['cameras'][k]['sequence']for k in ('external','wrist'))for z in w]
        assert len(w)==8 and np.all(np.diff(seq,axis=0)==1)
        req=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
        yield (pix,req,row['history'],seq),y,row
@torch.inference_mode()
def run():
    cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.45)
    ID='I2-MLR-IFA-E15-Sustain1560-A23-20261220'
    cfg=runner.PROFILES[ID]
    assert cfg['sha256']=='5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74'
    m=runner.load_policy(cfg)
    assert isinstance(m,Sustain)
    models={};files={};checks={}
    orig=torch.load(WD/cfg['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    for name,file in [('steady',WD/runner.PROFILES['I2-MLR-IFA-E15-Steady1440-A23-20261220']['checkpoint']),
                      ('rail',WD/'offline_training/i2_steady_pull_20261220/rail12_recover_offline.pt'),
                      ('aligned',WD/'offline_training/i2_contact_rail_20261220/aligned_offline.pt')]:
        files[name]=sha(file)
        assert files[name]==('cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4'if name=='steady'else ('d7e8e06f30fdf0ef313a93aae0af98dc1b7ee8f33d5f057b8db97278ed55746f' if name=='rail' else m.meta['base']))
        old=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
        assert old['action_units']==orig['action_units'] and old['parent']==orig['parent']
        assert old['specialization']['jaw']==m.meta['jaw']
        assert all(torch.equal(t,orig['decoder'][k]) for k,t in old['decoder'].items() if not k.startswith('policy_head.'))
        if name=='aligned':
            assert all(old['specialization'][k]==m.meta[k]for k in ['axis','coordinate','scale','reference'])
        head=deepcopy(m.core.net.policy_head)
        head.head.load_state_dict({k[12:]:v for k,v in old['decoder'].items() if k.startswith('policy_head.')},strict=True)
        models[name]=head.eval()
        checks[name]=True
    def pred(args):
        out=m.predict_window(*args);r=m.trace
        assert r['ready'] and not r['missing_state_indices']
        q=np.asarray(r['state_rows'][-1],np.float32)[:6].astype(float)
        plain=models['steady'](m.core.latent)[0].tolist()
        rail=models['rail'](m.core.latent)[0].tolist()
        mid=q+np.asarray(rail[:6])*m.units
        aligned=models['aligned'](m.embedding)[0].tolist()
        old=q+np.asarray(plain[:6])*m.units
        prev=q+physical(q,np.asarray(aligned[:6])*m.units,m.meta)
        return dict(sustain=out,steady=old.tolist(),rail=mid.tolist(),aligned=prev.tolist(),
                    modes=[r['component'],int(plain[-1]),int(aligned[-1])])
    result=[];errs=[]
    for st in STAMPS[:2]:
        m.reset_history();arr=[];errors=[]
        path,=(WD/'policy_runs').glob(st+'_*I2-*.jsonl')
        start=next(e for e in lines(path)if e['event']=='start')
        t0=start['mono_ns'];last=start['initial']
        for args,y,row in records(st):
            z=pred(args)
            errors.append(np.abs(np.array(z['sustain'])-y['p']).max())
            assert np.array_equal(m.trace['jaw_logits'],row['plan']['jaw_logits'])
            assert m.trace['m6_stage']==row['plan']['m6_stage']
            projected={}
            for model in ('steady','rail','aligned','sustain'):
                req=z[model][:6]+[float(z['sustain'][6])]
                msend=y['measured_at_send']
                dt=(y['mono_ns']-t0)*1.e-9
                limited=bounded_i1_target(req,msend,last,dt,b3_tracking=True,arm_only=True)
                assert y['i1_plan']['m5_weight']==0
                adapted=coordinated(last,blend_target(req,last,limited,0.),y['q'],req,0.)
                if model=='sustain':assert np.allclose(adapted,y['sent'][:6],atol=1.e-10,rtol=0.)
                projected[model]=adapted
            z['projected']=projected
            t0=y['mono_ns'];last=y['sent']
            arr.append(z)
        errs.append(float(max(errors)));result.append(arr)
    # Steady control for an independent check of original features, over the corresponding archive.
    m.reset_history()
    past=[];ctrl=[]
    for args,y,row in records(STAMPS[2],128):
        z=pred(args)
        past.append(float(np.max(abs(np.array(z['steady'])-np.array(y['p'][:6])))))
        ctrl.append(z)
    assert max(errs)<1e-9 and max(past)<1e-9,(errs,max(past))
    # Exchange real stream inputs at reset only. Never feed an output to a device.
    tests=[]
    for st in STAMPS[:2]:
        origargs=next(records(st))[0]
        for ow in STAMPS[:2]:
            for ww in STAMPS[:2]:
                m.reset_history()
                px=np.stack([next(records(ow))[0][0][:,0],next(records(ww))[0][0][:,1]],1)
                pr=pred((px,*origargs[1:]))
                tests.append(dict(state=st,overhead=ow,wrist=ww,p=pr))
    print(json.dumps(dict(older=ctrl,rows=result,maxerr=errs,control=max(past),checks=checks,first=tests,files=files),allow_nan=False))
if __name__=='__main__':run()
