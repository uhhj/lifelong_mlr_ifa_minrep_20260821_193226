"""Install the verified broker code, evidence, then the catalog. No controller processes."""
import json
import os
import shutil
import tempfile
from prepare import KEY, OTHER, PROFILES, BROKER, VERIFY, read, digest


def replace(src, dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
        p = dst.parent / tmp.name
        with src.open("rb") as f:
            shutil.copyfileobj(f, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
    shutil.copymode(src,p)
    assert digest(src)==digest(p)
    os.replace(p,dst)


def check(station,trial,work):
    s=read(work/'setup.json')
    for name,h in {**s['original'],**s['preserved']}.items():
        assert digest(station/name)==h
    for name,h in s['changed'].items():
        assert digest(trial/name)==h
    cat=read(station/PROFILES)
    cat[KEY]['gripper_open_mm']=55
    assert read(trial/PROFILES)==cat and cat[OTHER]['gripper_open_mm']==70
    v=read(work/VERIFY)
    old=read(station/VERIFY)
    assert v['profile']==KEY and v['sha256']==cat[KEY]['sha256']
    assert v['intent_target_mm']==[55,30,30,55]
    assert v['native_can_offline_verified'] and v['reset_tests'] and v['branch_state_dicts_equal']
    for k in ['classes','front_sha256','post_base_sha256','predictor_sha256','runner_sha256']:
        assert v[k]==old[k]
    assert len(v['windows'])==8 and len(v['field'])==4
    assert read(work/'mock.json')['OBS']['mock_switches']==[55,30,55]
    assert len(read(work/'field.json'))==5
    assert read(work/'pty_check.json')['readonly_writes']==0
    assert abs(read(work/'pty_check.json')['packets']['55']['width_mm']-55)<.02
    return s


def install(station,trial,work):
    s=check(station,trial,work)
    after=dict(s['changed'],**{VERIFY:digest(work/VERIFY)})
    changed=[]
    try:
        for name in [BROKER,VERIFY,PROFILES]:
            replace((work if name==VERIFY else trial)/name,station/name)
            changed.append(name)
            assert digest(station/name)==after[name]
        assert all(digest(station/name)==h for name,h in s['preserved'].items())
    except Exception:
        for name in reversed(changed):
            replace(work/'before'/name,station/name)
        raise
    return dict(installed=after,other_profiles_unchanged=len(read(station/PROFILES))-1)
