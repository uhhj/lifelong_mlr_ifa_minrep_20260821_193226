"""Back up only the files touched by the new opt-in profile. Publish the catalog last."""
import os,tempfile,shutil,sys
from pathlib import Path
from build import read,save,sha,KEY,OLD,CHANGED,REPORT,LABEL
def replace(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as fp:
        tmp=Path(fp.name)
        with src.open('rb') as stream:shutil.copyfileobj(stream,fp)
        fp.flush()
        os.fsync(fp.fileno())
    shutil.copymode(src,tmp)
    assert sha(src)==sha(tmp)
    os.replace(tmp,dst)


def check(station,stage,out):
    b=read(out/'baseline.json')
    assert all(sha(stage/n)==v for n,v in b['candidate'].items())
    assert all(sha(station/n)==b['old'].get(n,v) for n,v in b['candidate'].items())
    original=read(station/'profiles.json')
    assert KEY not in original and not (station/REPORT).exists()
    assert read(stage/'profiles.json')=={**original,KEY:dict(original[OLD],version=LABEL,
           gripper_close_mm=5,retry_reference_close_mm=15)}
    assert read(out/'ui_check.json')['selected']==KEY
    verified=read(out/'verified.json')
    assert verified==read(stage/REPORT) and verified['profile']==KEY
    assert verified['sha256']==sha(station.parent/original[OLD]['checkpoint'])
    assert verified['native_can_offline_verified'] and verified['intent_target_mm']==[55,5,5,55]
    assert sum(x['windows'] for x in verified['windows'])==1478 and sum(x['steps'] for x in verified['field'])==689
    return b,original
def install(station,stage,out):
    b,original=check(station,stage,out)
    backup=out/'backup'
    backup.mkdir()
    for n in CHANGED:
        (backup/n).parent.mkdir(exist_ok=True)
        shutil.copy2(station/n,backup/n)
        assert sha(backup/n)==b['old'][n]
    try:
        replace(stage/REPORT,station/REPORT)
        for n in CHANGED:
            assert sha(station/n)==b['old'][n]
            replace(stage/n,station/n)
        assert all(sha(station/n)==v for n,v in b['candidate'].items())
        stamp=dict(key=KEY,version=LABEL,prior=len(original),total=len(original)+1,old=b['old'],
             installed={n:sha(station/n) for n in CHANGED},report=sha(station/REPORT),backup_verified=True,
             unchanged=b['unchanged'],previous_preserved=True)
        save(out/'installed.json',stamp)
        print(KEY,flush=True)
    except Exception:
        for n in reversed(CHANGED):
            if sha(station/n)==b['candidate'][n]:replace(backup/n,station/n)
        if (station/REPORT).exists() and sha(station/REPORT)==sha(stage/REPORT):
            os.rename(station/REPORT,backup/REPORT)
        raise
if __name__=='__main__':
    args=list(map(Path,sys.argv[1:4]))
    if '--check' in sys.argv:check(*args)
    else:install(*args)
