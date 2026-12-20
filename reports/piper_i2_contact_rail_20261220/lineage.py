"""Offline I2 adaptation. Access to the previous study is read only."""
import os,sys,json,hashlib,time,math,copy,datetime
from pathlib import Path
OUT=Path(__file__).resolve().parent
PRIOR=OUT.parent/'i2_steady_pull_20261220'
sys.path.insert(0,str(PRIOR))
import basis as previous
from basis import inc,BASE,STATION,WORK,C,FROZEN,JAW_HASH,P,read,load,sha,numpy,rnd,sig,clock,natural,fk,inverse,jacobian,U
from segments import APP,CLOSE,PULL,OPEN,EXIT,LATE,FREE,source,geom
from support import ON,HOLD,PROBE,SHIFT,ROSTER
from windows import rawhead,modal
from reencode import SOURCES
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ORIGINAL=PRIOR/'rail12_recover_offline.pt'
DIGEST='d7e8e06f30fdf0ef313a93aae0af98dc1b7ee8f33d5f057b8db97278ed55746f'
GPU='cuda'
def gpu(t):return torch.as_tensor(t,device=GPU)
def val(name):return read(OUT/(name+'.json'))
def priv(name):return read(PRIOR/(name+'.json'))
def save(n,v):
    p=OUT/(n+'.json')
    assert p.parent==OUT
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,default=lambda k:k.tolist(),indent=1)+'\n')
    os.replace(tmp,p)
def savept(n,v):
    p=OUT/(n+'.pt')
    assert p.parent==OUT
    tmp=p.with_suffix('.part');torch.save(v,tmp);os.replace(tmp,p)
def clean():
    now={str(p.relative_to(STATION)):sha(p)for p in STATION.rglob('*')if p.is_file() and p.suffix in ('.py','.json') and '__pycache__'not in p.parts}
    return (now==val('station_private') and sha(ORIGINAL)==DIGEST and
           sha(WORK/P['jaw_step']['path'])==JAW_HASH and sha(previous.ORIG)==previous.WEIGHT)
def prep(cuda=True):
    previous.init(cuda)
    if cuda:torch.backends.cuda.matmul.allow_tf32=True
    assert clean()
    assert priv('centered_artifact')['weight']==DIGEST and priv('centered')['step']==1800
    assert P['jaw_step']['model']=='A23' and P['gripper_transport']=='pika_usb17'
    assert [P['gripper_close_mm'],P['field_m6']['cube_mm'],P['gripper_open_mm'],P['duration']]==[5,30,55,30]
def model(device='cuda'):
    net=previous.decoder(device)
    base=load(ORIGINAL)
    assert base['parent']==inc.PARENT and base['prompt']==inc.PROMPT
    assert base['specialization']['name']=='rail12_recover' and base['specialization']['updates']==1800
    assert base['specialization']['jaw']==JAW_HASH and np.array_equal(base['action_units'],U)
    net.load_state_dict(base['decoder'],strict=True)
    return net.eval().requires_grad_(False)
def stats(v):return rnd(np.percentile(np.array(v).astype(float),[0,5,25,50,75,95,100]),4)
def id_source():
    return {p.name:sha(p)for p in sorted(OUT.glob('*.py'))}
def check():
    prep(False)
    evidence=priv('public_evidence/sources')
    assert all(sha(PRIOR/f)==h for f,h in evidence['artifacts'].items())
    assert sha(BASE/'windows.npz')==read(BASE/'index.json')['index_sha']
    assert sha(BASE/'epoch015.pt')==FROZEN and sha(inc.ROOT/'ep009.pt')==inc.PARENT
    assert len(set(x['episode_id']for x in read(C/'metadata.json')['episodes']))==66
    assert len(set(a[1]for a in SOURCES))==6
    result={}
    seen=set()
    for sp in ('train','val','test'):
        a,b=natural(sp)
        info=dict(windows=len(a['ids']),episodes=len(set(a['group'])),masked=int(sum(~a['valid'])),
                  sha=sig(a['ids']),features=sha(previous.PRE/(sp+'_latent.pt')))
        assert info==evidence['ledger']['split'][sp]
        assert np.isfinite(a['q']).all() and torch.isfinite(b['z']).all()
        assert a['ids'].shape==(info['windows'],8)
        d=source(sp)
        demos=[v for v in d if v['source']==0]
        assert sum(len(x['q'])for x in demos)==info['windows']
        frames=set(a['ids'].ravel().tolist())
        assert frames.isdisjoint(seen)
        seen.update(frames)
        info.update(valid_motion=int(sum(int((x['valid']&x['ok']).sum())for x in demos)),
                    repeated=int(np.sum(np.diff(a['ids'],axis=1)==0)))
        if sp!='test':
            table={}
            for n in [0,1]:
                h=[v for v in d if v['source']==n]
                q=np.concatenate([v['q']for v in h])
                take=np.concatenate([v['tag']==PULL for v in h])
                x=fk(q[take,:6])[0]
                table[str(n)]={'n':len(x),'width':stats(q[take,6]),'x':stats(x[:,0]),'z':stats(x[:,2]),
                    'j6':stats(np.degrees(q[take,5]))}
            info.update(distribution=table)
        result[sp]=info
        print(sp,info,flush=True)
    field={}
    for role in ('train','val'):
        ids=evidence['bank']['details'][role]+evidence['event_rows'][role]+[
           x for x in evidence['low_load']['sources']if x['role']==('train'if role=='train'else 'probe')]
        field[role]=sorted({x['log']for x in ids})
    assert set(field['train']).isdisjoint(field['val'])
    assert not set(field['train']+field['val'])&set(a[1]for a in SOURCES)
    assert sha(PRIOR/'loss_examples.pt')==priv('loss_examples')['sha']
    old=model('cpu')
    assert not any(p.requires_grad for p in old.parameters())
    save('ledger',dict(baseline=DIGEST,steps=1800,epoch=15,parent=inc.PARENT,source=FROZEN,
         jaw=JAW_HASH,jaw_epoch=13,transport=P['gripper_transport'],targets=[5,30,55],seconds=P['duration'],
         station_digest=sha(OUT/'station_private.json'),station_files=len(val('station_private')),
         previous=sha(PRIOR/'public_evidence'/'sources.json'),old_code_checked=len(evidence['artifacts']),
         split=result,historical=field,low_load=priv('loss_examples')['sources'],
         archive=[dict(tag=x,source=h,inputs=g,n=n)for x,h,g,n in SOURCES],at=clock(),unchanged=clean()))
    print('PASS',flush=True)
if __name__=='__main__':check()
