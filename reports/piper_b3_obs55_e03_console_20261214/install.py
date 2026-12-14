"""Install only a replayed candidate, keeping all previous catalog entries."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

KEY='B3-Drawer-J35-OBS35-20261213'
NEW='B3-Drawer-J35-OBS55-P0-E03-20261214'
VERIFY='verified-'+NEW+'.json'
FILES=['reacquire.py','p0_rgb.py','i1_policy.py','runner.py',VERIFY,'profiles.json']

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as fp:
        tmp=Path(fp.name)
        with src.open('rb') as stream:shutil.copyfileobj(stream,fp)
        fp.flush()
        os.fsync(fp.fileno())
    shutil.copymode(src,tmp)
    assert sha(tmp)==sha(src)
    os.replace(tmp,dst)

def install(station,stage,dep):
    b=read(dep/'before.json')
    current=read(station/'profiles.json')
    candidate=read(stage/'profiles.json')
    profile=candidate[NEW]
    assert NEW not in current and candidate=={**current,NEW:profile}
    assert current[KEY]['staged']['front']==profile['staged']['front']
    assert profile['obs55_reacquire'] and (profile['gripper_close_mm'],profile['gripper_open_mm'])==(30,55)
    assert profile['gripper_transport']=='pika_usb17'
    assert sha(station.parent/profile['checkpoint'])==profile['sha256']==read(dep.parent/'delay/locked.json')['weight']
    for f,h in b['original'].items():
        at=station if f!='cameras.py' else station.parents[1]/'synchronized_capture'
        assert sha(at/f)==h,f
    for f,h in b['staged'].items():assert sha(stage/f)==h
    for f in ['catalog.py','pika_usb17.py','b3_state5_policy.py','i1_schedule.py','i1_eef_ik.py','desktop.py']:
        assert sha(stage/f)==sha(station/f)
    for f in FILES:
        if f not in b['original']:assert not (station/f).exists() and not (station/f).is_symlink()
    v=read(dep/VERIFY)
    assert v==read(stage/VERIFY) and v['profile']==NEW and v['sha256']==profile['sha256']
    assert v['native_can_offline_verified'] and v['branch_state_dicts_equal'] and v['old_models_checked'] and v['reset_tests']
    assert v['intent_target_mm']==[55,30,30,55] and v['runner_sha256']==sha(stage/'runner.py')
    assert len(v['windows'])==8 and sum(r['windows'] for r in v['windows'])==1478
    assert len(v['field'])==4 and not any(v[k+'_mismatches'] for k in ['width','class','stage'])
    assert read(dep/'ui_check.json')['selected']==NEW
    assert read(dep/'ui_check.json')['mode']=='idle'
    assert sha(stage/'i1_policy.py')==read(dep.parent/'delay/integration.json')['adapter_sha']['i1_policy.py']
    backup=dep/'original_files'
    backup.mkdir()
    for f in FILES:
        if (station/f).exists():shutil.copy2(station/f,backup/f)
    done=[]
    after={name:sha(stage/name) for name in FILES}
    try:
        for f in FILES:
            if f in b['original']:assert sha(station/f)==b['original'][f]
            else:assert not (station/f).exists()
            replace(stage/f,station/f)
            done.append(f)
            assert sha(station/f)==after[f]
        assert read(station/'profiles.json')==candidate
        assert all(sha(station/f)==b['original'][f] for f in ['bus.py','pika_usb17.py','desktop.py','i1_schedule.py','b3_state5_policy.py'])
        receipt=dict(installed=after,previous_unchanged=len(current),total=len(candidate),
                     profile=NEW,version=profile['version'],weights=profile['sha256'])
        (dep/'installed.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt))
    except Exception:
        for f in reversed(done):
            if sha(station/f)!=after[f]:continue
            if (backup/f).exists():replace(backup/f,station/f)
            else:(station/f).unlink()
        raise
if __name__=='__main__':install(*map(Path,sys.argv[1:4]))
