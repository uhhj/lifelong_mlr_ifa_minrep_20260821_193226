"""Install two I2 adapters after offline checks, leaving existing profiles intact."""
from stage import *
import subprocess,tempfile
def put(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False)as f:
        temp=Path(f.name)
    shutil.copy2(src,temp)
    os.replace(temp,dst)
def panel(folder):
    a=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(B/'panel.py'),str(folder)]))
    assert a['verified'] and a['mode']=='idle' and a['key']==KEYS[1]
    return a
def install(s,v):
    expected=read(B/'staged.json')
    assert all(sha(v/n)==h for n,h in expected.items())
    assert all(sha(s/n)==h for n,h in PIN.items())
    registry=read(v/'profiles.json')
    assert read(s/'profiles.json')=={k:x for k,x in registry.items() if k not in KEYS.values()}
    names=[FILES[0]]+[proof(k) for k in KEYS.values()]
    assert all(not (s/n).exists()for n in names)
    for epoch,k in KEYS.items():
        p=registry[k]
        a=read(B/proof(k))
        assert a['profile']==k and a['epoch']==epoch and a['staged']==expected
        assert len(a['windows'])==8 and a['n']==3408 and a['duration']==30
        assert a['native_can_offline_verified'] and a['hardware_commands']==0
        assert a['dispatch_mm']==[55,5,55,30,55]
        assert sha(s.parent/p['checkpoint'])==a['sha256']==p['sha256']
        assert sha(PRE/'ep009.pt')==p['incremental_i2']['parent']
        put(B/proof(k),v/proof(k))
    write(B/'panel_stage.json',panel(v))
    backup=B/'backup'
    backup.mkdir()
    for n in FILES[1:]:shutil.copy2(s/n,backup/n)
    assert all(sha(s/n)==h for n,h in PIN.items())
    names+=FILES[1:]
    try:
        for n in names:put(v/n,s/n)
        assert all(sha(s/n)==sha(v/n)for n in names)
        assert all(sha(s/n)==h for n,h in PIN.items()if n not in names)
        write(B/'panel_live.json',panel(s))
        assert read(B/'panel_live.json')==read(B/'panel_stage.json')
    except Exception:
        for n in reversed(FILES[1:]):put(backup/n,s/n)
        raise
    write(B/'installed.json',{n:sha(s/n) for n in names})
    print('installed',KEYS)
if __name__=='__main__':install(*map(Path,sys.argv[1:]))
