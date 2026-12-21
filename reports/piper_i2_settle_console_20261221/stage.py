"""Build an isolated station copy and preserve all previously installed entries."""
from pathlib import Path
import json, hashlib, sys, shutil, os
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
BASE=ROOT.parent/'i2_e15_ready_20261218'
TRAIN=ROOT.parent/'i2_balance_20261220'
BUNDLE=ROOT.parent/'i2_settle_20261221'
ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-Retain15-20261221'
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
MODULE='settle_predictor.py'
RUN='runner.py'
FILES=(MODULE,PROOF,RUN,REG)
TITLE='Steady 1440 + Settle-Held + Sustain 1560 · Retain 15 · 5/30/55 mm · 30 s'
ROUTE="""    if profile.get('arm_adapter') == 'steady_settle_held_sustain':
        from settle_predictor import SettleHeld
        return SettleHeld(profile)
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
MANIFEST='61a67921883d4b517717e693f49237af7984be95699af9b64a7677b2fd54eaf7'
def check_base(s):
    assert __debug__ and s.parent==WORK
    ref=read(s/REG)[PREVIOUS]
    assert digest(BUNDLE/'candidate.json')==MANIFEST
    bundle=read(BUNDLE/'candidate.json')
    assert bundle['name']=='I2 Steady1440 + Settle-Held + Sustain1560'
    assert bundle['settings']==dict(close=5,cube=30,open=55,duration=30,transport='pika_usb17')
    assert bundle['step']=='held 27 / sense2 1458' and ref['arm_adapter']=='steady_sustain_retain15'
    assert ref['family']=='MLR+IFA' and ref['task']=='I2' and ref['task_index']==3
    assert ref['predictor']=='mlr_ifa10' and ref['execution_mode']=='i1_native_can'
    assert ref['gripper_transport']=='pika_usb17' and ref['incremental_i2']['parent']==digest(WORK/ref['incremental_i2']['base'])
    assert [ref['gripper_close_mm'],ref['field_m6']['cube_mm'],ref['gripper_open_mm'],ref['duration']]==[5,30,55,30]
    assert ref['approach']['step']==1440 and ref['retain_step']['epoch']==15 and ref['jaw_step']['model']=='A23'
    assert read(BASE/'push_selection.json')['epoch']==13 and ref['jaw_step']['sha256']==HEAD
    assert all(digest(WORK/ref['cube_m3']['path']/k)==v for k,v in ref['cube_m3']['sha256'].items())
    assert ref['sha256']==EXPECT==digest(WORK/ref['checkpoint'])
    assert all(digest(BUNDLE/n)==h for n,h in bundle['training'].items())
    artifacts=bundle['artifacts']
    found={'sustain_offline.pt':ref['sha256']}
    for field in ('approach','retain_step','jaw_step'):
        p=WORK/ref[field]['path']
        assert digest(p)==ref[field]['sha256']
        found[p.name]=ref[field]['sha256']
    def new(name,model):
        p=BUNDLE/name
        found[name]=digest(p)
        return dict(model=model,sha256=found[name],path=str(p.relative_to(WORK)))
    transition=new('transition.pt','Settle')
    held=new('held.pt','Held')
    assert found==artifacts and read(BUNDLE/'reload.json')['manifest']==MANIFEST
    return dict(ref,version=TITLE,arm_adapter='steady_settle_held_sustain',settle_transition=transition,settle_held=held)
def check_entry(s):
    old=read(ROOT/'backup'/REG)
    data=read(s/REG)
    assert list(data)==[*old,ID] and all(data[k]==v for k,v in old.items())
    assert [k for k,r in old.items() if 'arm_adapter' in r]==[SUSTAIN,PREVIOUS]
    assert data[ID]==check_base(s) and sum(p['version']==TITLE for p in data.values())==1
    assert {k for k in data[ID] if data[ID][k]!=old[PREVIOUS].get(k)}=={'version','arm_adapter','settle_transition','settle_held'}
    assert (s/RUN).read_text().count(ROUTE)==1 and (s/RUN).read_text().replace(ROUTE,'')==(ROOT/'backup'/RUN).read_text()
    assert digest(s/MODULE)==digest(ROOT/MODULE)
    return len(data)
def stage(s,v):
    assert s.parent==v.parent==WORK and s!=v and not v.exists()
    assert s.name=='piper_test_console_pika_b1_full_v1' and v.name=='.stage_i2_settle_20261221'
    hashes=all_hash(s)
    assert hashes==read(ROOT/'before.json') and len(hashes)==201
    assert hashes[REG]=='2e790cce03a23dd4504d7d4bdabda1de95a2caf5643eaa414396ea44fc663510'
    assert hashes[RUN]=='b260322d2939705eba74e94cf70ae774ad082b07674e2d66baf436519372ab74'
    old=read(s/REG)
    assert ID not in old and not (s/PROOF).exists() and len(old)==46 and not (s/MODULE).exists()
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
