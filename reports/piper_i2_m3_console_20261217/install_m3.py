"""Install previously replayed M3 code, proof and profile, profile last."""
import os,sys,shutil,tempfile
from stage_m3 import B,W,PROOF,MODULE,KEY,OLD,Path,sha,read,write
def put(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
        tmp=Path(f.name)
    shutil.copy2(src,tmp)
    os.replace(tmp,dst)
def install(s,view):
    proof=read(view/PROOF)
    expected=read(B/'candidate.json')
    prior=read(B/'original.json')
    assert proof['profile']==KEY and proof['adapter_sha256']==expected[MODULE]
    assert proof['runner_sha256']==expected['runner.py'] and proof['memory_sha256']==sha(W/'aligned.npz')
    assert all(sha(B/'weights'/n)==digest for n,digest in proof['auxiliary'].items())
    assert proof['duration']==23
    assert read(B/'panel_stage.json')['key']==KEY
    assert all(sha(s/k)==v for k,v in prior.items())
    assert all(sha(view/k)==v for k,v in expected.items())
    assert all(not (s/k).exists()for k in [PROOF,MODULE])
    assert read(s/'profiles.json')=={k:v for k,v in read(view/'profiles.json').items()if k!=KEY}
    backup=B/'backup'
    backup.mkdir()
    for name in ['runner.py','profiles.json']:
        shutil.copy2(s/name,backup/name)
    paths=[MODULE,PROOF,'runner.py','profiles.json']
    for name in paths:
        put(view/name,s/name)
    assert all(sha(s/n)==sha(view/n) for n in paths)
    write(B/'installed.json',{n:sha(s/n)for n in paths})
    print('installed',KEY)
if __name__=='__main__':
    install(*map(Path,sys.argv[1:]))
