"""Prepare an isolated I2 E15 and A23 installation. All existing profile records survive unchanged."""
from pathlib import Path
import sys, os, json, shutil, hashlib, difflib, ast
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'i2_e15_ready_20261218'
PK=BASE/'packaging'
CAND=PK/'deployment_candidate'
ID='I2-MLR-IFA-E15-A23-20261218'
E1='I2-MLR-IFA-E10-Inc1-20261217'
E100='I2-MLR-IFA-E10-Inc100-20261217'
M7='I2-Drawer-J35-E03-M7-5-30-20261217'
OLD=('runner.py','profiles.json')
ADD=('ready_predictor.py','verified-'+ID+'.json')
FILES=ADD+OLD
def read(p):return json.loads(p.read_bytes())
def record(p,v):
    with p.open('x',encoding='utf-8')as f:
        f.write(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def digest(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def check_base(s):
    assert __debug__
    assert digest(PK/'handoff.json')=='358ed8ca07d1e1204d618bee446006de59a15b8119cd88082fee7887ef40a6c2'
    assert digest(PK/'menu.json')=='cc78903c3417005ccbc375615fa263c46e514aa5e5ce299419f4ea37c55e1e9c'
    assert digest(PK/'validation_preview.json')=='75ea4a291e9b1480a85aa72226946ad7e7bb67dbabbae78a7f99a735398ec34b'
    h=read(CAND/'manifest.json')
    assert h==read(PK/'handoff.json') and h['profile']==ID
    assert all(digest(CAND/n)==v for n,v in h['files'].items())
    p=read(CAND/'profile.fragment.json')[ID]
    assert p['task']=='I2' and p['epoch']==15 and p['updates']==6855 and p['jaw_step']['model']=='A23'
    assert '第13轮' in p['version'] and p['version']==read(PK/'menu.json')['final_version']
    assert (p['duration'],p['gripper_transport'],p['gripper_close_mm'],p['field_m6']['cube_mm'],p['gripper_open_mm'])==(30,'pika_usb17',5,30,55)
    assert p['sha256']==h['model']==digest(s.parent/p['checkpoint'])
    assert p['jaw_step']['sha256']==h['readout']==digest(s.parent/p['jaw_step']['path'])
    parent=s.parent/p['incremental_i2']['base']
    assert digest(parent)==p['incremental_i2']['parent']
    assert digest(parent.parent/'run_config.json')==p['config_sha256']
    assert all(digest(s.parent/p['cube_m3']['path']/n)==q for n,q in p['cube_m3']['sha256'].items())
    select=read(BASE/'push_selection.json')
    assert digest(BASE/'push_selection.json')==h['final']
    assert select['name']=='A23' and select['epoch']==13 and select['head']==digest(BASE/'A23.pt')
    compiled=read(BASE/'compiled_A23.json')
    assert compiled['head']==select['head'] and compiled['step']==h['readout']
    proof=read(CAND/ADD[1])
    assert proof==read(PK/'validation_preview.json') and proof['n']==3408 and proof['hardware_commands']==0
    assert proof['profile']==ID and proof['sha256']==h['model'] and proof['step_file_sha']==h['readout']
    assert proof['native_can_offline_verified'] and len(proof['windows'])==8
    return p
def station_source(s):
    h=read(PK/'handoff.json')
    frozen={**h['station'],**read(PK/'menu.json')['console_sources']}
    assert all(digest(s/k)==v for k,v in frozen.items())
    assert all(not (s/n).exists() and not (s/n).is_symlink()for n in ADD)
    old=read(s/OLD[1])
    assert ID not in old and len(old)==42 and not any('jaw_step'in x for x in old.values())
    return old
def all_hash(s):
    return {n.name:digest(n)for n in sorted(s.iterdir()) if n.is_file()and n.suffix in ('.json','.py')}
def verify_delta(s,before):
    p=check_base(s)
    after=read(s/OLD[1])
    assert list(after)==[*before,ID]and all(after[k]==v for k,v in before.items())
    assert after[ID]==p and p['label']==before[E1]['label']==before[M7]['label']
    assert len({after[n]['version']for n in (E1,E100,ID)})==3
    assert {k for k in p if p[k]!=before[E1].get(k)}=={'epoch','updates','checkpoint','sha256','version','jaw_step'}
    assert all(digest(s/f)==digest(CAND/f)for f in ADD)
    return dict(count=len(after),preserved=len(before),hashes={f:digest(s/f)for f in FILES})
def stage(s,v):
    assert s.parent==v.parent==ROOT.parent.parent and s!=v and not v.exists()
    p=check_base(s); before=station_source(s)
    existing=all_hash(s)
    assert not any(x.is_symlink() for x in s.rglob('*'))
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for n in ADD:shutil.copy2(CAND/n,v/n)
    text=(s/OLD[0]).read_text()
    entry='def load_policy(profile):\n'
    assert text.count(entry)==1
    change="    if 'jaw_step' in profile:\n        from ready_predictor import I2Ready\n        return I2Ready(profile)\n"
    updated=text.replace(entry,entry+change)
    diff=''.join(difflib.unified_diff(text.splitlines(True),updated.splitlines(True),'a/runner.py','b/runner.py'))
    assert diff==(CAND/'runner.patch').read_text()
    assert updated.replace(change,'')==text
    for code in (updated,(v/ADD[0]).read_text()):compile(code,'<staged>','exec')
    (v/OLD[0]).write_text(updated)
    original=(s/OLD[1]).read_text().rstrip()
    assert original.endswith('}')
    fragment=(CAND/'profile.fragment.json').read_text().strip()[1:-1].strip('\n')
    (v/OLD[1]).write_text(original[:-1].rstrip()+',\n'+fragment+'\n}\n')
    meta=verify_delta(v,before)
    assert existing==all_hash(s)
    assert {k:t for k,t in all_hash(v).items()if k not in FILES}=={k:t for k,t in existing.items()if k not in OLD}
    record(ROOT/'before.json',existing)
    record(ROOT/'staged.json',meta)
    print('PASS staged',meta['count'],meta['preserved'])
if __name__=='__main__':stage(*[Path(v).resolve()for v in sys.argv[1:]])
