"""Publish replayed files profile-last. Originals retained for rollback."""
from stage_m6 import *
import tempfile,subprocess
def put(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
        tmp=Path(f.name)
    shutil.copy2(src,tmp)
    os.replace(tmp,dst)
def panel(folder,name):
    obj=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(B/'idle_m6.py'),str(folder)]))
    assert obj['verified'] and obj['key']==KEY and obj['mode']=='idle'
    write(B/name,obj)
def install(s,view):
    proof=read(B/'gpu_final.json')
    expected=read(B/'candidate.json')
    prior=read(B/'original.json')
    assert proof['profile']==KEY and proof['candidate']==expected and len(proof['windows'])==8
    assert proof['bank']==sha(s.parent/read(view/'profiles.json')[KEY]['field_m5']['bank']) and proof['duration']==23
    assert proof['native_can_offline_verified'] and proof['hardware_commands']==0
    assert all(sha(view/k)==v for k,v in expected.items())
    assert all(not(s/k).exists()for k in MODULES+[PROOF])
    assert read(s/'profiles.json')=={k:v for k,v in read(view/'profiles.json').items() if k!=KEY}
    put(B/'gpu_final.json',view/PROOF)
    panel(view,'panel_stage.json')
    assert all(sha(s/k)==v for k,v in prior.items())
    backup=B/'backup'
    backup.mkdir()
    for name in ['desktop.py','runner.py','profiles.json']:shutil.copy2(s/name,backup/name)
    paths=MODULES+[PROOF,'desktop.py','runner.py','profiles.json']
    for name in paths:put(view/name,s/name)
    assert all(sha(s/n)==sha(view/n)for n in paths)
    write(B/'installed.json',{n:sha(s/n)for n in paths})
    panel(s,'panel_live.json')
    print('installed',KEY)
if __name__=='__main__':install(*map(Path,sys.argv[1:]))
