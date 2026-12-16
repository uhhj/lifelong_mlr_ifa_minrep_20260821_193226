"""Publish four validated profiles with atomic replacement and local rollback."""
import json, os, shutil, tempfile, sys
from pathlib import Path
from prepare_choices import BASE,NEW,KEYS,TASKS,SHA,HERE as stage,sha,read,save,key

def verify():
    stats=read(stage/'replay.json')
    field=read(stage/'field.json')
    assert stats['total']==5806
    assert list(stats['tasks'])==list(field)==KEYS
    for task,epoch in NEW:
        k=key(task,epoch)
        rec=stats['tasks'][k]
        _,lo,hi=TASKS[task]
        assert rec==read(stage/f'checked-{k}.json')
        assert rec['source_sha256']==sha(stage/'mlr_ifa_policy.py')
        assert rec['runner_sha256']==sha(stage/'runner.py')
        assert rec['profile']==k and rec['sha256']==SHA[epoch]==field[k]['sha256']
        assert rec['unit_test_mm']==[lo,hi,hi]
        assert rec['episodes']==8 and rec['inputs']==dict(B1=1542,I1=1436,B3=1414)[task]
        assert rec['binary_differences']==field[k]['binary_differences']==0
        assert field[k]['max_abs']==0 and field[k]['same']==dict(B1=671,I1=326,B3=901)[task]
        assert len(rec['windows'])==3
        rec.update(native_can_offline_verified=True,verification='GPU validation and archived field replay',
                   field_replay=field[k])
        save(stage/f'verified-{k}.json',rec)
    return KEYS

def put(source,destination):
    fd,name=tempfile.mkstemp(dir=destination.parent,prefix='.mlr-choices-')
    with os.fdopen(fd,'wb') as f:
        f.write(source.read_bytes())
        f.flush()
        os.fsync(f.fileno())
    shutil.copymode(source,name)
    os.replace(name,destination)


def install(panel):
    files=[*[f'verified-{k}.json' for k in KEYS],
           'desktop.py','profiles.json']
    for name in BASE:
        assert sha(panel/name)==BASE[name]
    for name in files:
        if name not in BASE:
            assert not (panel/name).exists()
    original=read(panel/'profiles.json')
    changed=read(stage/'profiles.json')
    assert list(changed)==list(original)+KEYS
    assert all(changed[k]==v for k,v in original.items())
    for t,e in NEW:
        ref=original[key(t,10)]
        new=changed[key(t,e)]
        assert set(new)==set(ref) and {k for k in ref if new[k]!=ref[k]}=={'version','epoch','updates','checkpoint','sha256'}
        assert new['sha256']==sha(panel.parent/new['checkpoint'])
    backup=stage/'prior'
    backup.mkdir()
    for name in BASE:
        shutil.copy2(panel/name,backup/name)
        assert sha(backup/name)==BASE[name]
    done=[]
    try:
        for name in files:
            if name in BASE:
                assert sha(panel/name)==BASE[name]
            put(stage/name,panel/name)
            done.append(name)
        assert all(sha(panel/name)==sha(stage/name) for name in files)
    except BaseException:
        for name in reversed(done):
            if sha(panel/name)==sha(stage/name):
                if name in BASE:
                    put(backup/name,panel/name)
                else:
                    os.replace(panel/name,stage/('rolledback-'+name))
        raise
    data=dict(prior_profiles=len(original),deployed_profiles=len(changed),
              previous=BASE,installed={name:sha(panel/name) for name in files})
    (stage/'installed.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data))



if __name__=='__main__':
    keys=verify()
    if len(sys.argv)>1:
        install(Path(sys.argv[1]).resolve())
    else:
        print(json.dumps(keys))
