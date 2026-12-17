"""Apply a numerically equivalent static feature cache after frozen replay."""
from install_m6 import *
def update(s,view):
    live=read(B/'installed.json')
    assert all(sha(s/n)==v for n,v in live.items())
    previous=read(B/'gpu_final.json')
    proof=read(B/'gpu_cached.json')
    assert proof['profile']==KEY and proof['candidate']==read(B/'candidate.json')
    assert proof['windows']==previous['windows'] and proof['field']==previous['field']
    for n,h in proof['candidate'].items():
        assert sha(view/n)==h
        if n!='i2_m6.py':assert sha(s/n)==h
    put(B/'gpu_cached.json',view/PROOF)
    panel(view,'cached_panel_stage.json')
    for name in ('i2_m6.py',PROOF):
        shutil.copy2(s/name,B/'backup'/name)
        put(view/name,s/name)
        live[name]=sha(s/name)
    assert all(sha(s/n)==v for n,v in live.items())
    write(B/'installed_cached.json',live)
    panel(s,'cached_panel_live.json')
    print('updated',KEY)
if __name__=='__main__':update(*map(Path,sys.argv[1:]))
