"""Rehearse M7 in a private sibling copy. The active registry is untouched."""
from pathlib import Path
import hashlib,json,os,shutil,difflib,sys
B=Path(__file__).resolve().parent
OFF=B.parent/'offline_m7_20261217'
OLD='I2-Drawer-J35-E03-M6-5-30-20261217'
KEY=OLD.replace('M6-','M7-')
PROOF='verified-'+KEY+'.json'
def read(p):return json.loads(p.read_bytes())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stage(s,v):
    assert s!=v and v.parent==s.parent and not v.exists()
    manifest=read(OFF/'candidate.json')
    cfg=manifest['arm_after_release'].copy()
    p=read(s/'profiles.json')
    assert OLD==manifest['source'] and KEY not in p
    assert p[OLD]['duration']==manifest['duration']==30
    assert not (s/PROOF).exists() and not (s/'i2_m7.py').exists()
    original={f.name:sha(f)for f in list(s.glob('*.py'))+[s/'profiles.json']}
    assert hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest()==read(OFF/'preflight.json')['station']
    for k,h in [('network','sha256'),('reference','reference_sha')]:
        path=OFF/cfg[k]
        assert sha(path)==cfg[h]
        cfg[k]=os.path.relpath(path,s.parent)
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    p[KEY]=dict(p[OLD],version='M7 放块后再对位与关抽屉 · 把手5 / 木块30 / 开55 mm · 30 s',field_m7=cfg)
    write(v/'profiles.json',p)
    shutil.copy2(B/'i2_m7.py',v/'i2_m7.py')
    before=(s/'runner.py').read_text()
    tag="        if 'field_m6' in profile:\n            from i2_m6 import M6Predictor"
    assert before.count(tag)==1
    after=before.replace(tag,"        if 'field_m7' in profile:\n            from i2_m7 import M7Predictor\n            return M7Predictor(profile)\n"+tag)
    (v/'runner.py').write_text(after)
    (B/'changes.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/runner.py','b/runner.py',n=2)))
    for n in ('runner.py','i2_m7.py'):compile((v/n).read_bytes(),n,'exec')
    write(B/'original.json',original)
    write(B/'candidate.json',{n:sha(v/n)for n in ['i2_m7.py','runner.py','profiles.json']})
    print(KEY)
if __name__=='__main__':stage(*map(Path,sys.argv[1:]))
