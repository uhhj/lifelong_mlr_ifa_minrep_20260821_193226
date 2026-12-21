"""Offline stage five. All experiment writes are under this independent directory."""
from pathlib import Path
import json,sys,os,hashlib,time,random
import numpy as np
import cv2,torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
O=D.parent;W=O.parent;LOGS=W/'policy_runs'
J=O/'i2_stage4_pick_20261221'
H=O/'i2_handle_handoff_20261221'
CON=O/'i2_handoff_console_20261221'
sys.path.insert(0,str(J))
from p4 import S,I,C,B,items,banks,edges,crossings,sha,read,array,phase_episodes,validate_split,frozen,scan
from features4 import pose,decode,semantic
from i1_eef_ik import fk
ID='I2-MLR-IFA-E15-JointView900-cal1-Move3-20261221'
cfg=read(S/'profiles.json')[ID]
profile_sha='6c73896e287fbee0f0767ea440c06fac56c80ad2e4c967a1362eb4378e60d009'
def init(seed=3812):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(3);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.50)
    torch.backends.cuda.matmul.allow_tf32=False
def emit(*x):print(*x,flush=True)
def js(v):
    if isinstance(v,(np.floating,np.integer,np.bool_)):return v.item()
    if isinstance(v,(np.ndarray,torch.Tensor)):return v.tolist()
    raise TypeError(str(type(v)))
def out(name,obj):
    f=D/(name+'.json');assert f.parent==D
    v=json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False,default=js)+'\n'
    t=f.with_suffix('.preparing');t.write_text(v);t.replace(f)
def get(k):return read(D/(k+'.json'))
def put(name,obj):
    f=D/(name+'.pt');assert f.parent==D
    t=f.with_suffix('.writing')
    torch.save(obj,t);t.replace(f)
    return sha(f)
def unpack(f):
    return torch.load(f,weights_only=True,map_location='cpu',mmap=True)
def demo(sp):
    f=J/('demo_'+sp+'.pt')
    assert sha(f)==read(f.with_suffix('.json'))['hash']
    return unpack(f)
def digest(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def state():
    src=scan()
    sig=hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest()
    assert sig==profile_sha and len(src)==207
    assert cfg['family']=='MLR+IFA' and cfg['task']=='I2' and cfg['epoch']==15
    settings=[cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm'],cfg['duration'],cfg['gripper_transport']]
    assert settings==[5,30,55,30,'pika_usb17']
    assert cfg['handoff']['natural'] and cfg['pick4']['step']==900
    return dict(config=sig,station_files=len(src),settings=settings,id=ID)
def hashes():
    v={k:cfg[k] for k in ['approach','jaw_step','retain_step','settle_transition','settle_held','handoff']}
    v.update(projection=cfg['pick4']['projection'],stream=cfg['pick4']['stream'])
    v.update(sustain=dict(path=cfg['checkpoint'],sha256=cfg['sha256']),E10=dict(path=cfg['incremental_i2']['base'],sha256=cfg['incremental_i2']['parent']))
    for key,b in v.items():assert sha(W/b['path'])==b['sha256'],key
    return {k:b['sha256']for k,b in v.items()}
def audit():
    init()
    assert __debug__ and O.name=='offline_training'
    info=state()
    data=read(C/'metadata.json')['episodes']
    assert len(data)==len({z['episode_id']for z in data})==66
    assert sha(C/'metadata.json')==read(B/'index.json')['split']
    assert sha(I/'windows.npz')==read(B/'index.json')['index']
    groups={}
    a=banks()
    by={}
    for sp,n in [('train',50),('val',8),('test',8)]:
        b=frozen(sp,True);t=validate_split(sp,b)
        u=demo(sp);assert len(items(sp))==t['episodes']==n
        for k,l in [('idx','j'),('ep','ep'),('stamp','stamp'),('valid','valid'),('x','x')]:
            assert torch.equal(b[l],u[k])
        assert not (set(by) & set(array(b['j']).tolist()))
        by.update(dict.fromkeys(array(b['j']).tolist(),sp))
        assert len(b['j'])==len(set(array(b['j']).tolist()))
        assert all(len(edges(a,e))==5 for e in items(sp))
        groups[sp]=dict(t,demo=read(J/('demo_'+sp+'.json'))['hash'])
        emit(sp,t['episodes'],t['windows'],t['valid'],t['gaps'])
    v=dict(**info,artifacts=hashes(),split=sha(C/'metadata.json'),index=sha(I/'windows.npz'),groups=groups)
    out('audit',v);emit('AUDIT PASS',len(v['artifacts']))
if __name__=='__main__':audit()
