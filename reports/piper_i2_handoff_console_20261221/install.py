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
    assert a['step_file_sha']==HEAD and a['head']=='A23-Retain' and a['jaw_epoch']==15 and a['parent_jaw_epoch']==13
    assert a['duration']==30 and a['dispatch_mm']==[55,5,55,30,55]
    assert a['n']==sum(z['n'] for z in a['windows'])==2526 and len(a['windows'])==4
    assert a['source']==digest(ROOT/'validate.py')
    assert a['adapter']==digest(v/MODULE) and a['runner']==digest(v/RUN)
    assert a['pick4']==check_base(v)['pick4'] and a['pick4']['step']==900
    assert a['manifest']==MANIFEST and a['residual']==check_base(v)['retain_step']
    assert a['transition']==check_base(v)['settle_transition'] and a['held']==check_base(v)['settle_held']
    assert a["handoff"]==check_base(v)['handoff'] and a["handoff"]["sha256"]==FINAL
    assert a['reset_checks']==8 and [w['stage4']for w in a['windows']]==[0,263,0,248]
    diagnostics=read(ROOT/'diagnostic.json')
    assert len(diagnostics['tests'])==8 and diagnostics['runner']==a['runner'] and diagnostics['hardware_commands']==0
    mock=read(ROOT/'mock_dispatch.json')
    assert mock['adapter']==a['adapter'] and mock['runner']==a['runner'] and mock['source']==digest(ROOT/'dispatch.py')
    assert mock['profile']==ID and len(mock['rows'])==4 and mock['hardware_commands']==0
    for w,row in zip(a['windows'],mock['rows']):
        assert w['targets']==row['target_hash'] and w['max_error_rad']<1.e-6
        assert [list(x)for x in zip([0]+row['indices'],row['goals'])]==w['changes']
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
    assert all_hash(v)=={**old,**delta} and check_entry(v)==49
    done=[]
    try:
        for n in FILES:
            if n in (REG,RUN):assert digest(s/n)==old[n]
            else:assert not (s/n).exists()
            put(v/n,s/n)
            done.append(n)
        assert all_hash(s)=={**old,**delta} and verified(s)==delta and check_entry(s)==49
        subprocess.run([sys.executable,'-B',str(ROOT/'panel_handoff.py'),str(s),'installed'],check=True)
        assert read(ROOT/'menus_stage.json')==read(ROOT/'menus_installed.json')
        record(ROOT/'installed.json',dict(count=49,old_count=48,unchanged=len(old)-2,
             old_registry=old[REG],backup={k:digest(backup/k) for k in (RUN,REG)},changed=delta,source=digest(Path(__file__))))
    except BaseException:
        for n in reversed(done):
            if digest(s/n)!=delta[n]:continue
            if n in (REG,RUN):put(backup/n,s/n)
            else:os.replace(s/n,ROOT/'backup'/('unregistered-'+n))
        raise
    print('PASS installed',ID,'48 previous entries preserved')
if __name__=='__main__':install(*[Path(x).resolve()for x in sys.argv[1:]])
