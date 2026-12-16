"""Install the staged selector, inference module and matching replay evidence."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from prepare_mlr10 import BASE, KEYS, TASKS, SHA, sha

stage=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def verify(directory):
    stats=read(directory/'replay.json')
    assert stats['total']==4392
    for task, key in KEYS.items():
        rec=stats['tasks'][task]
        _,lo,hi=TASKS[task]
        assert rec==read(directory/f'checked-{key}.json')
        assert rec['source_sha256']==sha(stage/'mlr_ifa_policy.py')
        assert rec['runner_sha256']==sha(stage/'runner.py')
        assert rec['profile']==key and rec['sha256']==SHA
        assert rec['unit_test_mm']==[lo,hi,hi]
        assert rec['episodes']==8 and rec['inputs']==dict(B1=1542,I1=1436,B3=1414)[task]
        assert rec['component_differences']==0 and rec['binary_differences']==0
        assert len(rec['windows'])==3
        # Offline qualification of the artifact, no runtime condition.
        rec.update(native_can_offline_verified=True,verification='held-out single-window GPU replay')
        (stage/f'verified-{key}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    old=read(directory.parent/'profiles.json')
    assert all(k in old for k in KEYS.values())


def put(source,destination):
    fd,name=tempfile.mkstemp(dir=destination.parent,prefix='.mlr10-install-')
    with os.fdopen(fd,'wb') as f:
        f.write(source.read_bytes())
        f.flush()
        os.fsync(f.fileno())
    shutil.copymode(source,name)
    os.replace(name,destination)


def install(panel):
    files=['mlr_ifa_policy.py', *[f'verified-{k}.json' for k in KEYS.values()],
           'runner.py','desktop.py','profiles.json']
    for name in BASE:
        assert sha(panel/name)==BASE[name]
    for name in files:
        if name not in BASE:
            assert not (panel/name).exists()
    original=read(panel/'profiles.json')
    changed=read(stage/'profiles.json')
    assert list(changed)==list(original)+list(KEYS.values())
    assert all(changed[k]==v for k,v in original.items())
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
    verify(stage/sys.argv[1])
    if len(sys.argv)>2:
        install(Path(sys.argv[2]).resolve())
