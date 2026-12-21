"""Immutable split and runner references; no live interface is initialized."""
from pathlib import Path
import json,hashlib,sys,math,os,datetime,time
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
W=D.parent.parent
S=W/'piper_test_console_pika_b1_full_v1'
J=D.parent/'i2_stage4_pick_20261221'
H=D.parent/'i2_settle_20261221'
M=D.parent/'i2_jointview_console_20261221'
R=W/'policy_runs'
C=W.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
I=D.parent/'incremental_i2_original_20261217'
ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-JointView900-20261221'
KEYS=['20261221_144059','20261221_144800','20261221_144937','20261217_205040']
ORIG=[{"digest":"bd1547e3dba140bf37683467388a0b9f0a9ebeeaa778f5f4972b6cc40bb7b7bc","inputs":"292f65ffe6bcf841bf43705ef83d6e5b32bb8817536714c1b53371771d96713d","motor":"c8d7b37af99fb3b56c6edd78b2ee6df3638001974dcf80f541198e6d8c887c19"},{"digest":"964944cf9dc8c359b4e464abdc64ae0ea9fb3b165af50c47b63c757aeb28dfaf","inputs":"94137700ef1ff2d2a553f93f2e67c2c4a5c87d147f0677a9d66324b3cb3f784d","motor":"f1a39b3ba30899a82dea1c3ffd9184b9a077ac4434c9d0b91715c575ac6d6446"},{"digest":"87abadef116600768f8994650299db1b41c51ccf530e7193740118cfbce305da","inputs":"681547c675059903b5c1b04ab81fc35d055f324c4277fe9c364d7be644fe56ea","motor":"31fb4ae9c3e2ac4a648d843969580e79f05eca424f75443f63709a4e7381a633"},{"digest":"2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3","inputs":"c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89","motor":"b84e899b4d7d292be63b9b23b5b13ea39a0ae7fd98a8c552dced89eeae7acf5c"}]
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):return [json.loads(i) for i in p.open('rb') if i.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def js(v):
    if isinstance(v,(np.integer,np.bool_,np.floating)):return v.item()
    if hasattr(v,'tolist'):return v.tolist()
    raise TypeError(str(type(v)))
def save(name,data):
    p=D/(name+'.json')
    assert p.parent==D
    q=p.with_suffix('.partial')
    q.write_text(json.dumps(data,default=js,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    q.replace(p)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def record(i):
    p,=R.glob(KEYS[i]+'_*I2-*.jsonl')
    d=p.with_suffix('')
    assert {k:sha(v)for k,v in [('digest',p),('inputs',d/'inputs.jsonl'),('motor',d/'pika_motor_history.json')]}==ORIG[i]
    return p,d
def station():
    actual={str(p.relative_to(S)):sha(p)for p in S.rglob('*')if p.suffix in ('.py','.json')and p.is_file()and '__pycache__'not in p.parts}
    ref={**read(M/'before.json'),**read(M/'installed.json')['changed']}
    assert actual==ref and len(actual)==205
    return hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
def audit():
    p=read(S/'profiles.json')[ID]
    cfg=(p['gripper_close_mm'],p['field_m6']['cube_mm'],p['gripper_open_mm'],p['duration'],p['gripper_transport'])
    assert cfg==(5,30,55,30,'pika_usb17') and p['family']=='MLR+IFA' and p['task']=='I2'
    assert p['epoch']==15 and p['approach']['step']==1440 and p['updates']==6855 and p['retain_step']['epoch']==15
    assert p['pick4']['step']==900 and p['arm_adapter']=='steady_settle_held_sustain_jointview'
    assert 'sustain' in p['checkpoint']
    a=read(J/'audit.json')
    assert sha(C/'metadata.json')==a['split'] and sha(I/'windows.npz')==a['windows']
    pts={k:(W/p[k]['path'],p[k]['sha256']) for k in ('approach','jaw_step','retain_step','settle_transition','settle_held')}
    pts['sustain']=(W/p['checkpoint'],p['sha256'])
    pts['IFA_base']=(W/p['incremental_i2']['base'],p['incremental_i2']['parent'])
    for k in ('stream','projection'):pts[k]=(W/p['pick4'][k]['path'],p['pick4'][k]['sha256'])
    for k,(f,v) in pts.items():assert sha(f)==v,k
    for f,v in p['cube_m3']['sha256'].items():assert sha(W/p['cube_m3']['path']/f)==v
    return dict(config=cfg,station=station(),parents={k:v for k,(_,v) in pts.items()},split=a['split'],index=a['windows'])
