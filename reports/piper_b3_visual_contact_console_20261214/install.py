"""Install exactly the accepted B3 candidate. Preserve all earlier profiles and a rollback copy."""
from pathlib import Path
import sys,os,hashlib,json,shutil,tempfile
KEY='B3-Drawer-J35-Wrist-E03-15-20261214'
BASE='B3-Drawer-J35-OBS55-E03-Retry15-20261214'
LABEL='J35 腕图对位 + E03 原始外拉 15/55 mm'
REPORT='verified-'+KEY+'.json'
PKG='wrist_approach'
def read(p):return json.loads(p.read_bytes())
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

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
    manifest=read(out.parent/'stage_manifest.json')
    done=read(out.parent/'complete.json')
    original=read(station/'profiles.json')
    candidate=read(stage/'profiles.json')
    assert sha(stage/REPORT)==done['report']=='c6a44c58c6caecd92920fe311cfe05d74303c5dd313a55b5e90ae5ad7a200859'
    assert all(sha(out.parent/n)==h for n,h in done['code'].items())
    assert all(sha(station/n)==h for n,h in manifest['old'].items())
    assert all(sha(stage/n)==h for n,h in manifest['candidate'].items())
    assert all(sha(station/n)==h for n,h in manifest['candidate'].items()
               if n not in manifest['old'] and not n.startswith(PKG+'/'))
    assert KEY not in original and read(out/'ui_check.json')['selected']==KEY
    assert candidate=={**original,KEY:dict(original[BASE],version=LABEL,wrist_approach=True,wrist_sha256=sha(stage/PKG/'wrist.npz'))}
    prof=candidate[KEY]
    assert (prof['gripper_transport'],prof['gripper_close_mm'],prof['gripper_open_mm'])==('pika_usb17',15,55)
    report=read(stage/REPORT)
    assert report['profile']==KEY and report['runner_sha256']==sha(stage/'runner.py')
    assert report['sha256']==prof['sha256']==sha(station.parent/prof['checkpoint'])
    assert report['wrist_sha256']==prof['wrist_sha256']=='364333d0bed5e526af9ab0d01e742b6b7bd2e656634d683766c9c6202953cce1'
    assert report['native_can_offline_verified'] and report['intent_target_mm']==[55,15,15,55]
    assert len(report['windows'])==8 and sum(x['count'] for x in report['windows'])==1478
    assert len(report['field'])==7 and sum(x['n'] for x in report['field'])==1373
    assert not any(x['recursive_error'] or x['post_max'] for x in report['field'])
    assert all(not (station/n).exists() and not (station/n).is_symlink() for n in [PKG,REPORT])
    return manifest,original,candidate,report

def install(station,stage,out):
    m,original,candidate,report=check(station,stage,out)
    backup=out/'backup'
    backup.mkdir()
    order=('pika_usb17.py','runner.py','profiles.json')
    for n in order:
        shutil.copy2(station/n,backup/n)
        assert sha(backup/n)==m['old'][n]
    with tempfile.TemporaryDirectory(dir=station) as tmp:
        pkg=Path(tmp)/PKG
        pkg.mkdir()
        for n,h in m['candidate'].items():
            if n.startswith(PKG+'/'):
                shutil.copy2(stage/n,Path(tmp)/n)
                assert sha(Path(tmp)/n)==h
        os.rename(pkg,station/PKG)
    try:
        replace(stage/REPORT,station/REPORT)
        for n in order:
            assert sha(station/n)==m['old'][n]
            replace(stage/n,station/n)
        assert read(station/'profiles.json')==candidate
        assert all(sha(station/n)==h for n,h in m['candidate'].items())
        assert sha(station/REPORT)==sha(stage/REPORT)
        receipt=dict(key=KEY,version=LABEL,base=BASE,weight=report['sha256'],prior=len(original),total=len(candidate),
                     old=m['old'],installed={n:sha(station/n) for n in order},
                     package={n:h for n,h in m['candidate'].items() if n.startswith(PKG+'/')},
                     report=sha(station/REPORT),previous_preserved=True,backup_verified=True)
        save(out/'installed.json',receipt)
        print(KEY,len(candidate))
    except Exception:
        for n in reversed(order):
            if sha(station/n)==m['candidate'][n]:replace(backup/n,station/n)
        if sha(station/'profiles.json')==m['old']['profiles.json']:
            if (station/REPORT).exists() and sha(station/REPORT)==sha(stage/REPORT):os.rename(station/REPORT,backup/REPORT)
            os.rename(station/PKG,backup/PKG)
        raise
if __name__=='__main__':
    args=list(map(Path,sys.argv[1:4]))
    if '--check' in sys.argv:check(*args)
    else:install(*args)
