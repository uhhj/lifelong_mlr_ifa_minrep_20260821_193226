"""Install the verified adapter, evidence, then the catalog. No controller processes."""
import json
import os
import shutil
import tempfile
from prepare import NEW, read, digest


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
    check="verified-"+NEW+".json"
    assert not (station/check).exists()
    assert {k:v for k,v in catalog.items() if k!=NEW}==before
    assert digest(station/"profiles.json")==base["before"]
    assert digest(station/"b3_state5_policy.py")==base["old_adapter"]
    assert digest(station/"runner.py")==digest(trial/"runner.py")==base["runner"]
    assert digest(trial/"b3_state5_policy.py")==base["adapter"]
    assert digest(trial/"profiles.json")==base["after"]
    verified=read(work/check)
    assert verified["predictor_sha256"]==base["adapter"]
    assert verified["runner_sha256"]==base["runner"]
    assert verified["native_can_offline_verified"] and verified["profile"]==NEW
    assert verified["sha256"]==catalog[NEW]["sha256"]==base["sha256"]
    assert len(verified["windows"])==8 and verified["field"][0]["steps"]==185
    assert read(work/"mock.json")["J"]["mock_switches"]==[70,30,70]
    assert all(digest(station/f)==digest(work/"before"/f) for f in ["profiles.json","b3_state5_policy.py"])
    replace(trial/"b3_state5_policy.py",station/"b3_state5_policy.py")
    replace(work/check,station/check)
    replace(trial/"profiles.json",station/"profiles.json")
    assert digest(station/"profiles.json")==base["after"]
    assert digest(station/"b3_state5_policy.py")==base["adapter"]
    assert digest(station/check)==digest(work/check)
    return dict(unchanged=len(before),total=len(catalog),verified=digest(station/check),
                version=catalog[NEW]["version"],runner_unchanged=digest(station/"runner.py")==base["runner"])
