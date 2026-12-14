"""Install the audited predictor with a per-profile opt-in, retaining prior source and profiles."""
from stage import KEY,OLD,LABEL,REPORT,PKG,read,sha,save,Path,sys,shutil
import os,tempfile
def replace(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as fp:
        tmp=Path(fp.name)
        with src.open('rb') as stream:shutil.copyfileobj(stream,fp)
        fp.flush()
        os.fsync(fp.fileno())
    shutil.copymode(src,tmp)
    assert sha(src)==sha(tmp)
    os.replace(tmp,dst)

def install(station,stage,out):
    before=read(out/'baseline.json')
    previous=read(station/'profiles.json')
    profiles=read(stage/'profiles.json')
    audit=read(out/'verified.json')
    assert audit==read(stage/REPORT) and audit['profile']==KEY
    assert audit['native_can_offline_verified'] and audit['intent_target_mm']==[55,15,15,55]
    assert audit['sha256']==previous[OLD]['sha256']==sha(station.parent/previous[OLD]['checkpoint'])
    assert audit['runner_sha256']==sha(stage/'runner.py')
    assert len(audit['windows'])==8 and sum(v['windows'] for v in audit['windows'])==1478
    assert sum(v['steps'] for v in audit['field'])==1438
    assert not any(z['fault'] for z in audit['field'])
    assert profiles=={**previous,KEY:dict(previous[OLD],version=LABEL,e03_retry15=True,residual_sha256=audit['residual_sha256'])}
    assert KEY not in previous and read(out/'ui_check.json')['selected']==KEY
    assert all(sha(station/n)==h for n,h in before['old'].items())
    assert all(sha(stage/n)==h for n,h in before['new'].items())
    assert all(sha(station/n)==sha(stage/n)==h for n,h in before['unchanged'].items())
    assert all(sha(stage/PKG/n)==h for n,h in before['package'].items())
    assert before['package']['candidate.npz']==audit['residual_sha256']
    assert not any((station/n).exists() or (station/n).is_symlink() for n in [PKG,REPORT])
    backup=out/'backup'
    backup.mkdir()
    for n,h in before['old'].items():
        shutil.copy2(station/n,backup/n)
        assert sha(backup/n)==h
    with tempfile.TemporaryDirectory(dir=station) as tmp:
        tree=Path(tmp)/PKG
        tree.mkdir()
        for n,h in before['package'].items():
            shutil.copy2(stage/PKG/n,tree/n)
            assert sha(tree/n)==h
        os.rename(tree,station/PKG)
    try:
        replace(stage/REPORT,station/REPORT)
        for n in ('runner.py','profiles.json'):
            assert sha(station/n)==before['old'][n]
            replace(stage/n,station/n)
            assert sha(station/n)==before['new'][n]
        assert read(station/'profiles.json')==profiles
        receipt=dict(key=KEY,version=LABEL,base=OLD,weight=audit['sha256'],prior=len(previous),total=len(profiles),
            old=before['old'],installed=before['new'],package=before['package'],report=sha(station/REPORT),unchanged=len(before['unchanged']))
        save(out/'installed.json',receipt)
        print(LABEL,len(profiles))
    except Exception:
        for n in ['profiles.json','runner.py']:
            if sha(station/n)==before['new'][n]:replace(backup/n,station/n)
        if sha(station/'profiles.json')==before['old']['profiles.json']:
            if (station/REPORT).exists() and sha(station/REPORT)==sha(stage/REPORT):os.rename(station/REPORT,backup/REPORT)
            os.rename(station/PKG,backup/PKG)
        raise
if __name__=='__main__':install(*map(Path,sys.argv[1:4]))
