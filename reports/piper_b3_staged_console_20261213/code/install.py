"""Install the verified adapter, evidence, then the catalog. No controller processes."""
import json
import os
import shutil
import tempfile
from prepare import KEYS, read, digest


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


def install(station, trial, work):
    base=read(work/"setup.json")
    catalog=read(trial/"profiles.json")
    before=read(work/"before/profiles.json")
    checks=[]
    assert {k:v for k,v in catalog.items() if k not in KEYS.values()}==before
    assert digest(station/"profiles.json")==base["before"]
    assert digest(station/"b3_state5_policy.py")==base["old_adapter"]
    assert digest(station/"runner.py")==digest(trial/"runner.py")==base["runner"]
    assert digest(trial/"b3_state5_policy.py")==base["adapter"]
    assert digest(trial/"profiles.json")==base["after"]
    for variant,key in KEYS.items():
        check="verified-"+key+".json"
        assert not (station/check).exists()
        verified=read(work/check)
        assert verified["predictor_sha256"]==base["adapter"]
        assert verified["runner_sha256"]==base["runner"]
        assert verified["native_can_offline_verified"] and verified["profile"]==key
        assert verified["sha256"]==catalog[key]["sha256"]==base["entries"][variant]["sha256"]
        assert len(verified["windows"])==8 and verified["field"][0]["steps"]==185
        assert verified["reset_tests"] and verified["branch_state_dicts_equal"]
        assert read(work/"mock.json")[variant]["mock_switches"]==[70,30,70]
        checks.append(check)
    assert all(digest(station/f)==digest(work/"before"/f) for f in ["profiles.json","b3_state5_policy.py"])
    replace(trial/"b3_state5_policy.py",station/"b3_state5_policy.py")
    for check in checks:
        replace(work/check,station/check)
    replace(trial/"profiles.json",station/"profiles.json")
    assert digest(station/"profiles.json")==base["after"]
    assert digest(station/"b3_state5_policy.py")==base["adapter"]
    assert all(digest(station/f)==digest(work/f) for f in checks)
    return dict(unchanged=len(before),total=len(catalog),verified={f:digest(station/f) for f in checks},
                runner_unchanged=digest(station/"runner.py")==base["runner"])
