"""Build an isolated station copy and preserve all previously installed entries."""
from pathlib import Path
import json, hashlib, sys, shutil, os
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
BASE=ROOT.parent/'i2_e15_ready_20261218'
TRAIN=ROOT.parent/'i2_balance_20261220'
BUNDLE=ROOT.parent/'i2_handle_handoff_20261221'
ID='I2-MLR-IFA-E15-JointView900-cal1-Move3-20261221'
JOINTVIEW='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-JointView900-20261221'
PARENT_ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-Retain15-20261221'
PREVIOUS='I2-MLR-IFA-E15-Steady1440-Sustain1560-A23-Retain15-20261220'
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
MODULE='handoff_predictor.py'
RUN='runner.py'
FILES=(MODULE,PROOF,RUN,REG)
TITLE='cal1 + Move3 · JointView 900 · Steady 1440 + Settle-Held + Sustain 1560 · 5/30/55 mm · 30 s'
ROUTE="""    if profile.get('arm_adapter') == 'steady_settle_held_sustain_jointview_handoff':
        from handoff_predictor import Handoff
        return Handoff(profile)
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
MANIFEST='a7c6ab7ef1c1ad7915a507953f5d31eb508bee751529f87bddc74d8c728576ed'
FINAL='59173c848c356c4fe2ca6fd68caf8859f1596aec3fc06d96162c31d80c8dc29e'
SOURCE='89d141c8f038fd0f2d1bdf9755cbf4e2112fb08d9eb709a5ba1233649dd916f1'
def patched(original):
    at='def load_policy(profile):\n'
    assert original.count(at)==1
    return original.replace(at,at+ROUTE)

def check_base(s):
    assert __debug__ and s.parent==WORK
    ref=read(s/REG)[JOINTVIEW]
    assert digest(BUNDLE/'candidate.json')==MANIFEST
    spec=read(BUNDLE/'candidate.json')
    assert spec['natural'] and spec['intent']=='cal1' and spec['file']=='move3.pt'
    assert spec['source']==digest(BUNDLE/'result.json')==SOURCE
    report=read(BUNDLE/'result.json')
    assert report['windows']==2526 and report['baseline_reproduced']==1822 and not report['installed']
    weights=BUNDLE/spec['file']
    assert spec['weights']==digest(weights)==FINAL==report['weights']
    assert report['intent_sha']==read(BUNDLE/'motion_lock.json')['parent']==read(BUNDLE/'pair_lock.json')['sha']
    for k,v in report['code'].items():
        assert digest(BUNDLE/k)==v
    assert ref['arm_adapter']=='steady_settle_held_sustain_jointview'
    assert ref['family']=='MLR+IFA' and ref['task']=='I2' and ref['task_index']==3
    assert ref['predictor']=='mlr_ifa10' and ref['execution_mode']=='i1_native_can'
    assert [ref['gripper_close_mm'],ref['field_m6']['cube_mm'],ref['gripper_open_mm'],ref['duration'],
            ref['gripper_transport']]==spec['frozen']['config']==[5,30,55,30,'pika_usb17']
    assert ref['approach']['step']==1440 and ref['retain_step']['epoch']==15 and ref['jaw_step']['model']=='A23'
    assert ref['pick4']['model']=='JointView' and ref['pick4']['step']==900
    assert read(BASE/'push_selection.json')['epoch']==13 and ref['jaw_step']['sha256']==HEAD
    assert all(digest(WORK/ref['cube_m3']['path']/k)==v for k,v in ref['cube_m3']['sha256'].items())
    assert ref['sha256']==EXPECT==digest(WORK/ref['checkpoint'])
    assert ref['incremental_i2']['parent']==digest(WORK/ref['incremental_i2']['base'])
    found=dict(IFA_base=ref['incremental_i2']['parent'],sustain=ref['sha256'])
    for field in ('approach','retain_step','jaw_step','settle_transition','settle_held','projection','stream'):
        v=ref['pick4'][field] if field in ('projection','stream') else ref[field]
        assert digest(WORK/v['path'])==v['sha256']
        found[field]=v['sha256']
    assert found==spec['frozen']['parents']
    cfg=dict(model='cal1+Move3',step=1000,calibration_step=950,intent=spec['intent'],natural=True,
             path=str(weights.relative_to(WORK)),sha256=FINAL)
    return dict(ref,version=TITLE,arm_adapter='steady_settle_held_sustain_jointview_handoff',handoff=cfg)

def check_entry(s):
    old=read(ROOT/'backup'/REG)
    data=read(s/REG)
    assert list(data)==[*old,ID] and all(data[k]==v for k,v in old.items())
    assert data[ID]==check_base(s) and sum(p['version']==TITLE for p in data.values())==1
    assert {k for k in data[ID] if data[ID][k]!=old[JOINTVIEW].get(k)}=={'version','arm_adapter','handoff'}
    assert (s/RUN).read_text()==patched((ROOT/'backup'/RUN).read_text())
    assert digest(s/MODULE)==digest(ROOT/MODULE)
    return len(data)
def stage(s,v):
    assert s.parent==v.parent==WORK and s!=v and not v.exists()
    assert s.name=='piper_test_console_pika_b1_full_v1' and v.name=='.stage_i2_handoff_20261221'
    hashes=all_hash(s)
    assert hashes==read(ROOT/'before.json') and len(hashes)==205
    assert hashes[REG]=='9f5fd567970388a163dfc17e3a771dc6fa0dbfd47031f9a1d0659424a14861c6'
    assert hashes[RUN]=='d94bbe1b71fef8ffd56ac2a9c53264924e0c15a16f5d7ed99a2f4be4f1fb7980'
    old=read(s/REG)
    assert ID not in old and not (s/PROOF).exists() and len(old)==48 and not (s/MODULE).exists()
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
    (v/RUN).write_text(patched(src))
    for k in (MODULE,RUN):compile((v/k).read_text(),k,'exec')
    n=check_entry(v)
    assert all_hash(v)=={**hashes,**{k:digest(v/k)for k in (REG,RUN,MODULE)}} and all_hash(s)==hashes
    record(ROOT/'stage.json',dict(count=n,old=len(old),bundle=MANIFEST,sha256=EXPECT,jaw=HEAD,step=1560,
        before=hashes[REG],registry=digest(v/REG),source=digest(Path(__file__))))
    print('staged',n,p['version'])
if __name__=='__main__':stage(*[Path(x).resolve() for x in sys.argv[1:]])
