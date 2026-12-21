"""I2 prefix experiment. All analysis and training exports stay in this offline directory."""
from pathlib import Path
import sys,os,time,json,hashlib,collections,math
import numpy as np
D=Path(__file__).resolve().parent
O=D.parent
W=O.parent
CON=O/'i2_quiet_console_20261221'
BASE=O/'i2_stage5_place_20261221'
P4=O/'i2_stage4_pick_20261221'
HAND=O/'i2_handle_handoff_20261221'
S=W/'piper_test_console_pika_b1_full_v1'
L=W/'policy_runs'
C=W.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
I=O/'incremental_i2_original_20261217'
KEYS=["20261221_192801","20261221_193320","20261221_193412","20261221_193533","20261221_193634","20261221_193733","20261221_193858","20261221_193947","20261221_194057","20261221_194226","20261221_194449","20261221_194550"]
ID='I2-MLR-IFA-E15-Quiet2100-20261221'
def emit(*args):print(*args,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()
def hasharray(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def get(k):return read(D/(k+'.json'))
def conv(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,(np.ndarray,)):return v.tolist()
    raise TypeError(str(type(v)))
def save(k,v):
    p=D/(k+'.json');assert p.parent==D
    t=p.with_suffix('.part')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=1,default=conv,allow_nan=False)+'\n')
    t.replace(p)
def data(k):
    with np.load(D/(k+'.npz'),allow_pickle=False) as a:return dict(a)
def put(k,**v):
    p=D/(k+'.npz');assert p.parent==D
    t=p.with_suffix('.part')
    with t.open('wb')as f:np.savez(f,**v)
    t.replace(p)
def priv(i):
    p,=L.glob(KEYS[i-1]+'_*I2-*.jsonl')
    return p
def audit():
    cfg=read(S/'profiles.json')[ID]
    files={str(p.relative_to(S)):sha(p)for p in S.rglob('*')if p.is_file()and p.suffix in ('.py','.json')and '__pycache__'not in p.parts}
    assert files=={**read(CON/'before.json'),**read(CON/'installed.json')['changed']}
    assert cfg['family']=='MLR+IFA' and cfg['epoch']==15 and cfg['quiet']['step']==2100
    setting=[cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm'],cfg['duration'],cfg['gripper_transport']]
    assert setting==[5,30,55,30,'pika_usb17']
    paths=[(W/cfg['checkpoint'],cfg['sha256']),(W/cfg['incremental_i2']['base'],cfg['incremental_i2']['parent'])]
    paths+=[(W/o['path'],o['sha256'])for o in cfg.values() if type(o)==dict and 'path'in o and 'sha256'in o and type(o['sha256'])==str]
    paths+=[(W/cfg['cube_m3']['path']/k,v)for k,v in cfg['cube_m3']['sha256'].items()]
    paths+=[(W/cfg['pick4'][k]['path'],cfg['pick4'][k]['sha256'])for k in ['projection','stream']]
    for p,h in paths:assert sha(p)==h,p.name
    split=sha(C/'metadata.json');index=sha(I/'windows.npz')
    old=read(BASE/'audit.json')
    assert (split,index)==(old['split'],old['index'])
    sig=[sha(priv(i)) for i in range(1,13)]
    assert sig==["724a48ff9bab1a31fc888362d562a66fb52bf5b32566bf30a7654a73a9279056","eaee7a552e7d462c9d075c8e7e5a5f53b2de482fc9aa05b353e9996101bf9fc2","abdd59770afb6375d11b24dcd074c289edd16d665ca09b1da6706e3f3267971e","ebe0591873c8034033b8d58bd7cbefa6be6fd2ead7515442315453ffecb1ca9d","0aa676c0b177e0f4803f94c2a9d93c0b57c4f172145aa0826d08aee317eb8e52","b26eb92d00c10b4d17c8304845f0102d87a266feb89c0a36bd72e9dc3595e48e","e2eded5a7bc09c90ddec9cfaab9a7dd1f18232fd500fd95171eb3d79b25ef432","f9e2d429cbc016c7d5b1deb2379f9fa61fef44a62d7b194f9bab57c95062db4e","23a8b4f4cf5bc587ce744081edee8cec5e4e6bb4698caf2e5edfef6aecfd312c","c2f98825ba5cee912bada1ef68b1d59b813f46d65eab70248ed870e8802983c2","2d178c29813f73404c60f3ff4c0f73cd609f9c2a1636809b80bf5eebc1b29bb1","86e53e606428b05aa42b9af6d360251cfd53e67dae9024f96ae643f261ceebe4"]
    return dict(artifacts={p.name:h for p,h in paths},episode=sig,config=files['profiles.json'],settings=setting,
        station_files=len(files),station_digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
        split=split,index=index,signature=sha(S/'pika17_guard'/'boundary.py'))
if __name__=='__main__':
    a=audit()
    save('audit',a)
    emit('OK',len(a['episode']),len(a['artifacts']),a['station_files'])
