"""Install the new inference adapter, route and proof, then register the menu entry last."""
from stage import *
import tempfile,subprocess
def put(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
        name=Path(f.name)
    try:
        shutil.copy2(src,name)
        assert digest(src)==digest(name)
        os.replace(name,dst)
    finally:
        if name.exists():name.unlink()

def verified(v):
    a=read(ROOT/'stage_preview.json')
    assert a==read(v/PROOF) and a['registry']==digest(v/REG)==read(ROOT/'stage.json')['registry']
    assert a['native_can_offline_verified'] and a['hardware_commands']==0 and a['execution']=='mock'
    assert a['profile']==ID and a['sha256']==EXPECT and a['step']==1560 and a['epoch']==15
    assert a['step_file_sha']==HEAD and a['head']=='A23' and a['jaw_epoch']==13
    assert a['duration']==30 and a['dispatch_mm']==[55,5,55,30,55]
    assert a['n']==sum(z['n'] for z in a['windows'])==3408 and len(a['windows'])==8
    assert a['source']==digest(ROOT/'validate.py')
    assert a['adapter']==digest(v/MODULE) and a['runner']==digest(v/RUN)
    assert len(a['smoke'])==1 and a['smoke'][0]['max_error_rad']<1.e-10
    assert a['targets']==read(v/('verified-'+REF+'.json'))['compare']['intent_hash']
    assert read(ROOT/'menus_stage.json')['selected']==ID
    return {n:digest(v/n) for n in FILES}

def install(s,v):
    assert s.parent==v.parent==WORK and s!=v and s.name=='piper_test_console_pika_b1_full_v1'
    old=read(ROOT/'before.json')
    backup=ROOT/'backup'
    assert all(digest(backup/n)==old[n] for n in (REG,RUN))
    assert all_hash(s)==old and not (s/PROOF).exists() and not (s/MODULE).exists()
    assert not any(b'/runner.py\0' in f.read_bytes()for f in Path('/proc').glob('[0-9]*/cmdline') if f.stat().st_uid==os.getuid())
    assert not any((s/n).is_symlink() for n in FILES)
    delta=verified(v)
    assert all_hash(v)=={**old,**delta} and check_entry(v)==45
    done=[]
    try:
        for n in FILES:
            if n in (REG,RUN):assert digest(s/n)==old[n]
            else:assert not (s/n).exists()
            put(v/n,s/n)
            done.append(n)
        assert all_hash(s)=={**old,**delta} and verified(s)==delta and check_entry(s)==45
        subprocess.run([sys.executable,'-B',str(ROOT/'panel_sustain.py'),str(s),'installed'],check=True)
        assert read(ROOT/'menus_stage.json')==read(ROOT/'menus_installed.json')
        record(ROOT/'installed.json',dict(count=45,old_count=44,unchanged=len(old)-2,
             old_registry=old[REG],backup={k:digest(backup/k) for k in (RUN,REG)},changed=delta,source=digest(Path(__file__))))
    except BaseException:
        for n in reversed(done):
            if digest(s/n)!=delta[n]:continue
            if n in (REG,RUN):put(backup/n,s/n)
            else:os.replace(s/n,ROOT/'backup'/('unregistered-'+n))
        raise
    print('PASS installed',ID,'44 previous entries preserved')
if __name__=='__main__':install(*[Path(x).resolve()for x in sys.argv[1:]])
