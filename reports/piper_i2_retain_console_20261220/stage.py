"""Build an isolated station copy and preserve all previously installed entries."""
from pathlib import Path
import json, hashlib, sys, shutil, os
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
BASE=ROOT.parent/'i2_e15_ready_20261218'
TRAIN=ROOT.parent/'i2_balance_20261220'
BUNDLE=ROOT.parent/'i2_steady_sustain_20261220'
ID='I2-MLR-IFA-E15-Steady1440-Sustain1560-A23-Retain15-20261220'
SUSTAIN='I2-MLR-IFA-E15-Sustain1560-A23-20261220'
STEADY='I2-MLR-IFA-E15-Steady1440-A23-20261220'
REF='I2-MLR-IFA-E15-A23-20261218'
E1='I2-MLR-IFA-E10-Inc1-20261217'
E100='I2-MLR-IFA-E10-Inc100-20261217'
M7='I2-Drawer-J35-E03-M7-5-30-20261217'
EXPECT='5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74'
HEAD='051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436'
BEST='c6123ac107b4b076cf38e87ee0b2c1cbb03caf3bddf5231c0b180284e33a08af'
PARENT='eefe50258075ce058e58ccdf6c5c9aca25926810ff5f5f56dc1ffe5581001b57'
REG='profiles.json'
PROOF='verified-'+ID+'.json'
MODULE='retain_predictor.py'
RUN='runner.py'
FILES=(MODULE,PROOF,RUN,REG)
TITLE='Steady 1440 + Sustain 1560 + A23-Retain 第15轮 · 5/30/55 mm · 30 s'
ROUTE="""    if profile.get('arm_adapter') == 'steady_sustain_retain15':
        from retain_predictor import Retain
        return Retain(profile)
"""
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def record(p,x):
    with p.open('x',encoding='utf-8') as f:
        f.write(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def all_hash(s):
    return {str(p.relative_to(s)):digest(p) for p in sorted(s.rglob('*'))
            if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts}
MANIFEST='bac1ab4d560a1e6ae4e5c6553108d5493d5764af8052ae8343cfd16856342fbd'
def check_base(s):
    assert __debug__ and s.parent==WORK
    ori=read(s/REG)[STEADY]
    pack=read(TRAIN/'sustain_bundle.json')
    check=read(TRAIN/'sustain_verification.json')
    assert check['station_ok'] and pack['name']=='sustain' and pack['step']==1560
    assert pack['mode']=='arm12' and pack['axis']=='aligned' and pack['parent']==PARENT
    assert pack['head']==digest(TRAIN/'sustain_best.pt')==BEST and pack['unchanged_jaw_rows']
    assert all(digest(TRAIN/k)==v for k,v in pack['adapter'].items())
    assert ori['sha256']==digest(WORK/ori['checkpoint']) and ori['predictor']=='mlr_ifa10'
    assert ori['epoch']==15 and ori['updates']==6855 and ori['task']=='I2' and ori['family']=='MLR+IFA'
    assert ori['gripper_transport']=='pika_usb17' and ori['execution_mode']=='i1_native_can'
    assert [ori['gripper_close_mm'],ori['field_m6']['cube_mm'],ori['gripper_open_mm'],ori['duration']]==[5,30,55,30]
    cp=TRAIN/'sustain_offline.pt'
    assert check['weight']==pack['weight']==EXPECT==digest(cp)
    j=ori['jaw_step']
    source=read(BASE/'push_selection.json')
    assert source['name']==j['model']=='A23' and source['epoch']==13
    assert digest(BASE/'A23.pt')==source['head']==read(BASE/'compiled_A23.json')['head']
    assert read(BASE/'compiled_A23.json')['step']==HEAD==check['jaw']==pack['jaw']==j['sha256']==digest(WORK/j['path'])
    assert digest(WORK/ori['incremental_i2']['base'])==ori['incremental_i2']['parent']==pack['pretrain']
    assert all(digest(WORK/ori['cube_m3']['path']/k)==v for k,v in ori['cube_m3']['sha256'].items())
    ref=read(s/REG)[SUSTAIN]
    assert ref==dict(ori,version=ref['version'],checkpoint=str(cp.relative_to(WORK)),sha256=EXPECT,arm_adapter='sustain1560')
    assert digest(BUNDLE/'offline_bundle.json')==MANIFEST
    b=read(BUNDLE/'offline_bundle.json')
    assert b['gripper']=='pika_usb17' and b['widths']==[5,30,55] and b['duration']==30
    assert b['pick']['epoch']==15 and b['pick']['tag']=='retain' and b['pick']['step']==1215
    assert b['n']==2161 and all(digest(ROOT.parent/k)==v for k,v in b['files'].items())
    assert b['model_meta']['parents']==dict({'steady_offline.pt':ori['sha256'],'sustain_offline.pt':EXPECT,'step_A23.pt':HEAD})
    a=dict(model='Steady',path=ori['checkpoint'],sha256=ori['sha256'],step=1440)
    r=dict(model='A23-Retain',path=str((BUNDLE/'retain_step.pt').relative_to(WORK)),sha256=b['frozen_residual_step'],epoch=15)
    assert digest(WORK/r['path'])==r['sha256']
    return dict(ref,version=TITLE,arm_adapter='steady_sustain_retain15',approach=a,retain_step=r)
def check_entry(s):
    old=read(ROOT/'backup'/REG)
    data=read(s/REG)
    assert list(data)==[*old,ID] and all(data[k]==v for k,v in old.items())
    assert [k for k,r in old.items() if 'arm_adapter' in r]==[SUSTAIN]
    assert data[ID]==check_base(s) and sum(p['version']==TITLE for p in data.values())==1
    assert {k for k in data[ID] if data[ID][k]!=old[SUSTAIN].get(k)}=={'version','arm_adapter','approach','retain_step'}
    assert (s/RUN).read_text().count(ROUTE)==1 and (s/RUN).read_text().replace(ROUTE,'')==(ROOT/'backup'/RUN).read_text()
    assert digest(s/MODULE)==digest(ROOT/MODULE)
    return len(data)
def stage(s,v):
    assert s.parent==v.parent==WORK and s!=v and not v.exists()
    assert s.name=='piper_test_console_pika_b1_full_v1' and v.name=='.stage_i2_retain_20261220'
    hashes=all_hash(s)
    assert hashes==read(ROOT/'before.json') and len(hashes)==199
    assert hashes[REG]=='982c9f6a385131f7f0cbf72e02ebd36e8cfa8a95cd1ba48ac73528bbfe18e5f7'
    assert hashes[RUN]=='86e29f809b7f6823bbf4f69deb919e579882ad22a4513dc7008a8418ea0ffbd9'
    old=read(s/REG)
    assert ID not in old and not (s/PROOF).exists() and len(old)==45 and not (s/MODULE).exists()
    assert not any(q.is_symlink() for q in s.rglob('*'))
    p=check_base(s)
    backup=ROOT/'backup'
    backup.mkdir(mode=0o700)
    for name in (REG,RUN):
        shutil.copy2(s/name,backup/name)
        assert digest(backup/name)==hashes[name]
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    fragment=json.dumps({ID:p},ensure_ascii=False,allow_nan=False,indent=2).strip()[1:-1].strip('\n')
    txt=(s/REG).read_text().rstrip()
    assert txt.endswith('}')
    (v/REG).write_text(txt[:-1].rstrip()+',\n'+fragment+'\n}\n',encoding='utf-8')
    shutil.copy2(ROOT/MODULE,v/MODULE)
    needle='def load_policy(profile):\n'
    src=(s/RUN).read_text()
    assert src.count(needle)==1
    (v/RUN).write_text(src.replace(needle,needle+ROUTE))
    for k in (MODULE,RUN):compile((v/k).read_text(),k,'exec')
    n=check_entry(v)
    assert all_hash(v)=={**hashes,**{k:digest(v/k)for k in (REG,RUN,MODULE)}} and all_hash(s)==hashes
    record(ROOT/'stage.json',dict(count=n,old=len(old),bundle=MANIFEST,sha256=EXPECT,jaw=HEAD,step=1560,
        before=hashes[REG],registry=digest(v/REG),source=digest(Path(__file__))))
    print('staged',n,p['version'])
if __name__=='__main__':stage(*[Path(x).resolve() for x in sys.argv[1:]])
