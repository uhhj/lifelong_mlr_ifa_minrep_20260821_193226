"""Immutable Steady baseline and previously frozen I2 observations. Offline only."""
import sys,hashlib,copy,time,json,math,os,datetime
from pathlib import Path
D=Path(__file__).resolve().parent
PRE=D.parent/'i2_e15_approach_20261220'
sys.path.insert(0,str(PRE))
from common import BASE,STATION,JAW,WORK,inc,read,sha,load,sig,index,U,C,fk,numpy,catalog,JAW_HASH,FROZEN
from latent import jacobian
from anchors import database,inverse
from support import HOLD,PROBE,ON,SHIFT
from scipy.spatial.transform import Rotation
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
WEIGHT='cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4'
ORIG=PRE/'steady_offline.pt'
KEY='I2-MLR-IFA-E15-Steady1440-A23-20261220'
P=catalog()[KEY]
DEV=os.environ.get('TRAIN_DEVICE','cuda')
def save(name,obj):
    p=D/name;tmp=p.with_suffix('.new')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1,default=lambda z:z.tolist())+'\n',encoding='utf8')
    os.replace(tmp,p)
def pt(name,obj):
    p=D/name;tmp=p.with_suffix('.part')
    torch.save(obj,tmp)
    os.replace(tmp,p)
def clock():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def rnd(v,n=4):return np.asarray(v,dtype=float).round(n).tolist()
def unchanged():
    before=read(D/'before_private.json')
    now={str(p.relative_to(STATION)):sha(p)for p in STATION.rglob('*')if p.is_file()and p.suffix in ('.py','.json')and '__pycache__' not in p.parts}
    return before==now and sha(ORIG)==WEIGHT and sha(WORK/P['jaw_step']['path'])==JAW_HASH
def init(gpu=True):
    inc.seed(42);torch.set_num_threads(2)
    if gpu and DEV=='cuda':
        torch.cuda.set_per_process_memory_fraction(.32)
        torch.backends.cuda.matmul.allow_tf32=False
    assert P['sha256']==WEIGHT==sha(ORIG)==sha(WORK/P['checkpoint'])
    assert P['jaw_step']['model']=='A23' and P['jaw_step']['sha256']==JAW_HASH
    assert [P['gripper_close_mm'],P['field_m6']['cube_mm'],P['gripper_open_mm'],P['duration']]==[5,30,55,30]
    assert P['gripper_transport']=='pika_usb17' and unchanged()
def decoder(dev=DEV):
    cp=load(ORIG)
    assert cp['specialization']==dict(name='steady',updates=1440,base=FROZEN,jaw=JAW_HASH)
    assert cp['prompt']==inc.PROMPT and cp['parent']==inc.PARENT and np.array_equal(cp['action_units'],U)
    net=inc.Decoder()
    net.load_state_dict(cp['decoder'],strict=True)
    return net.to(dev).eval().requires_grad_(False)
def natural(sp):
    d=index(sp)
    name=PRE/(sp+'_latent.pt')
    assert sha(name)==read(PRE/(sp+'_latent.json'))['sha']
    b=load(name)
    assert sig(d['ids'])==b['source_hash'] and len(d['ids'])==len(b['z'])
    return d,b
def integrity():
    init(False)
    v=read(PRE/'split.json')
    assert sha(BASE/'windows.npz')==read(BASE/'index.json')['index_sha']
    assert sha(BASE/'epoch015.pt')==FROZEN and sha(inc.ROOT/'ep009.pt')==inc.PARENT
    episodes=read(C/'metadata.json')['episodes']
    assert len(episodes)==len(set(e['episode_id']for e in episodes))==66
    result={}
    for sp,n in [('train',50),('val',8),('test',8)]:
        a,b=natural(sp)
        assert len(set(a['group']))==n
        assert v['partitions'][sp]['hash']==sig(a['ids'])
        assert np.isfinite(a['q']).all() and torch.isfinite(b['z']).all()
        result[sp]=dict(windows=len(a['ids']),episodes=n,masked=int(sum(~a['valid'])),
                        sha=sig(a['ids']),features=sha(PRE/(sp+'_latent.pt')))
    roster=database()
    assert set(roster)==set(ON+HOLD+list(PROBE)+list(SHIFT))
    assert all(t not in roster for t in ('205040','150317','150417','150631','150738','150902'))
    assert len(ON)==15 and len(HOLD)==5
    before=read(D/'before_private.json')
    src={k:sha(PRE/k)for k in ['common.py','latent.py','anchors.py','support.py','windows.py','archive.py']}
    src.update({k:before[k]for k in ['runner.py','bus.py','i1_eef_ik.py','pika_usb17.py','ready_predictor.py','catalog.py']})
    net=decoder('cpu')
    base=load(BASE/'epoch015.pt')
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in base['decoder'].items()if not k.startswith('policy_head.'))
    r=dict(split=result,baseline=WEIGHT,step=1440,a23=JAW_HASH,a23_epoch=13,prior=FROZEN,parent=inc.PARENT,
        controls=[5,30,55],duration=30,transport=P['gripper_transport'],independent_history=[len(ON),len(SHIFT),len(HOLD),len(PROBE)],
        support_sha=sha(PRE/'support.json'),sources=src,station_files=len(before),station_digest=sha(D/'before_private.json'),
        unchanged=unchanged(),time=clock())
    save('integrity.json',r);print('PASS',r['split'],flush=True)
if __name__=='__main__':integrity()
