"""Install the reviewed loader branch and one new profile. No device calls."""
from stage_a23 import *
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

def install(s,v):
    assert s.parent==v.parent==ROOT.parent.parent and s!=v
    p=check_base(s)
    existing=station_source(s)
    snapshot=read(ROOT/'before.json')
    assert all_hash(s)==snapshot
    meta=read(ROOT/'staged.json')
    assert meta==verify_delta(v,existing)
    preview=read(ROOT/'stage_preview.json')
    assert preview['profile']==ID and preview['n']==3408 and preview['hashes']==meta['hashes']
    assert preview['source']==digest(ROOT/'preview_a23.py')
    assert preview['targets']==read(PK/'validation_preview.json')['compare']['intent_hash']
    assert preview['hardware_commands']==0 and preview['mock_targets']==[55,5,55,30,55]
    assert read(ROOT/'menus_stage.json')['selected']==ID
    assert all(not (s/n).is_symlink() for n in FILES)
    backups=ROOT/'backup'
    backups.mkdir(mode=0o700)
    for n in OLD:
        shutil.copy2(s/n,backups/n)
        assert digest(backups/n)==snapshot[n]
    applied=[]
    try:
        for n in FILES:
            if n in OLD:assert digest(s/n)==snapshot[n]
            else:assert not (s/n).exists()
            put(v/n,s/n)
            applied.append(n)
        assert all_hash(s)=={**snapshot,**meta['hashes']}
        assert verify_delta(s,existing)==meta
        subprocess.run(['/usr/bin/python3','-B',str(ROOT/'panel_a23.py'),str(s),'installed'],check=True)
        assert read(ROOT/'menus_stage.json')==read(ROOT/'menus_installed.json')
        record(ROOT/'installed.json',dict(**meta,previous={n:snapshot[n]for n in OLD},
                old_records_equal=True, unchanged_sources=len(snapshot)-len(OLD),
                desktop=digest(s/'desktop.py'), backup_checked=True, changed_files=list(FILES)))
    except BaseException:
        for n in reversed(applied):
            if digest(s/n)!=meta['hashes'][n]:continue
            if n in OLD:put(backups/n,s/n)
            else:os.replace(s/n,backups/('unregistered-'+n))
        raise
    print('PASS installed',meta['count'],p['version'])
if __name__=='__main__':install(*[Path(x).resolve()for x in sys.argv[1:]])
