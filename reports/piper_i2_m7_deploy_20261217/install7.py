"""Publish only verified M7 files, preserving the registry and M6."""
from stage7 import *
import subprocess,tempfile
def put(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False)as f:
        temp=Path(f.name)
    shutil.copy2(src,temp)
    os.replace(temp,dst)
def panel(folder):
    a=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(B/'panel7.py'),str(folder)]))
    assert a['verified'] and a['mode']=='idle' and a['key']==KEY
    return a
def install(s,v):
    prior=read(B/'original.json')
    expected=read(B/'candidate.json')
    proof=read(B/'proof7.json')
    assert proof['profile']==KEY and proof['candidate']==expected
    assert len(proof['windows'])==8 and len(proof['field'])==9 and proof['duration']==30
    assert proof['native_can_offline_verified'] and proof['hardware_commands']==0
    assert all(sha(v/n)==h for n,h in expected.items())
    assert all(sha(s/n)==h for n,h in prior.items())
    assert not (s/PROOF).exists() and not (s/'i2_m7.py').exists()
    registry=read(v/'profiles.json')
    assert read(s/'profiles.json')=={k:x for k,x in registry.items()if k!=KEY}
    cfg=registry[KEY]['field_m7']
    assert sha(s.parent/cfg['network'])==cfg['sha256'] and sha(s.parent/cfg['reference'])==cfg['reference_sha']
    put(B/'proof7.json',v/PROOF)
    write(B/'panel_stage.json',panel(v))
    backup=B/'backup'
    backup.mkdir()
    for n in ['runner.py','profiles.json']:shutil.copy2(s/n,backup/n)
    names=['i2_m7.py',PROOF,'runner.py','profiles.json']
    try:
        for n in names:put(v/n,s/n)
        assert all(sha(s/n)==sha(v/n)for n in names)
        assert all(sha(s/n)==h for n,h in prior.items()if n not in names)
        write(B/'panel_live.json',panel(s))
    except Exception:
        for n in ['profiles.json','runner.py']:put(backup/n,s/n)
        raise
    write(B/'installed.json',{n:sha(s/n) for n in names})
    print('installed',KEY)
if __name__=='__main__':install(*map(Path,sys.argv[1:]))
