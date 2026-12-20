"""Stage a single I2 Steady menu entry. Leave runtime, previous profiles and weights unchanged."""
from pathlib import Path
import json, hashlib, sys, shutil, os
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
BASE=ROOT.parent/'i2_e15_ready_20261218'
TRAIN=ROOT.parent/'i2_e15_approach_20261220'
ID='I2-MLR-IFA-E15-Steady1440-A23-20261220'
REF='I2-MLR-IFA-E15-A23-20261218'
E1='I2-MLR-IFA-E10-Inc1-20261217'
E100='I2-MLR-IFA-E10-Inc100-20261217'
M7='I2-Drawer-J35-E03-M7-5-30-20261217'
EXPECT='cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4'
HEAD='051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436'
BEST='ce399053c502148697b52b1110b8db0afc775da7e9021903cbb20ef663da5d62'
PARENT='e5e12353f5955ed934313591a03f01e77bf7deb15448c155fc868d3c8c5dfd75'
REG='profiles.json'
PROOF='verified-'+ID+'.json'
FILES=(PROOF,REG)
TITLE='E15-Steady 1440 + A23 第13轮 · 5/30/55 mm · 30 s'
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
    return {p.name:digest(p)for p in sorted(s.iterdir())if p.suffix in ('.py','.json') and p.is_file()}
def check_base(s):
    assert __debug__ and s.parent==WORK
    ori=read(s/REG)[REF]
    sel=read(TRAIN/'selection2.json')
    check=read(TRAIN/'verified2.json')
    assert sel['selected']==check['selected']=='steady' and sel['step']==check['step']==1440
    assert sel['sha']==check['head']==digest(TRAIN/'steady_best.pt')==BEST
    assert ori['sha256']==PARENT==digest(WORK/ori['checkpoint'])==check['frozen']
    assert ori['epoch']==15 and ori['updates']==6855 and ori['task']=='I2' and ori['family']=='MLR+IFA'
    assert ori['gripper_transport']=='pika_usb17' and ori['execution_mode']=='i1_native_can'
    assert [ori['gripper_close_mm'],ori['field_m6']['cube_mm'],ori['gripper_open_mm'],ori['duration']]==[5,30,55,30]
    cp=TRAIN/'steady_offline.pt'
    assert check['sha']==EXPECT==digest(cp)
    j=ori['jaw_step']
    source=read(BASE/'push_selection.json')
    assert source['name']==j['model']=='A23' and source['epoch']==13
    assert digest(BASE/'A23.pt')==source['head']==read(BASE/'compiled_A23.json')['head']
    assert read(BASE/'compiled_A23.json')['step']==HEAD==check['jaw']==j['sha256']==digest(WORK/j['path'])
    assert digest(WORK/ori['incremental_i2']['base'])==ori['incremental_i2']['parent']
    assert all(digest(WORK/ori['cube_m3']['path']/k)==v for k,v in ori['cube_m3']['sha256'].items())
    return dict(ori,version=TITLE,checkpoint=str(cp.relative_to(WORK)),sha256=EXPECT)
def check_entry(s):
    old=read(ROOT/'backup'/REG)
    data=read(s/REG)
    assert list(data)==[*old,ID] and all(data[k]==v for k,v in old.items())
    assert data[ID]==check_base(s) and sum(p['version']==TITLE for p in data.values())==1
    assert {k for k in data[ID] if data[ID][k]!=old[REF].get(k)}=={'version','checkpoint','sha256'}
    return len(data)
def stage(s,v):
    assert s.parent==v.parent==WORK and s!=v and not v.exists()
    assert s.name=='piper_test_console_pika_b1_full_v1' and v.name=='.stage_i2_steady_20261220'
    hashes=all_hash(s)
    assert hashes==read(TRAIN/'before.json') and hashes[REG]=='4b521e61b9e9be01e514894dc799b11cc9b9fdfb18dadef0a530bcd47c3a40ba'
    old=read(s/REG)
    assert ID not in old and not (s/PROOF).exists() and len(old)==43
    assert not any(q.is_symlink() for q in s.rglob('*'))
    p=check_base(s)
    backup=ROOT/'backup'
    backup.mkdir(mode=0o700)
    shutil.copy2(s/REG,backup/REG)
    assert digest(backup/REG)==hashes[REG]
    record(ROOT/'before.json',hashes)
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    fragment=json.dumps({ID:p},ensure_ascii=False,allow_nan=False,indent=2).strip()[1:-1].strip('\n')
    txt=(s/REG).read_text().rstrip()
    assert txt.endswith('}')
    (v/REG).write_text(txt[:-1].rstrip()+',\n'+fragment+'\n}\n',encoding='utf-8')
    n=check_entry(v)
    assert all_hash(v)=={**hashes,REG:digest(v/REG)} and all_hash(s)==hashes
    record(ROOT/'stage.json',dict(count=n,old=len(old),sha256=EXPECT,jaw=HEAD,step=1440,
        before=hashes[REG],registry=digest(v/REG),source=digest(Path(__file__))))
    print('staged',n,p['version'])
if __name__=='__main__':stage(*[Path(x).resolve() for x in sys.argv[1:]])
