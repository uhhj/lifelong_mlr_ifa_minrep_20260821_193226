"""Prepare and atomically install one verified choice in the existing console."""
import copy
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

KEY='B1-ode74-shared-wrist-20261202'
OLD='B1-ode74-relative-20261202'
LABEL='12-02 共享定位＋腕部六轴纠偏（74条）'
MODULES=('shared_station.py','shared_approach.py','overhead_track.py')
EVIDENCE='verified-'+KEY+'.json'


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def edit(source,old,new,count=1):
    assert source.count(old)==count,old
    return source.replace(old,new)


def prepare(stage,live):
    old=read(live/'profiles.json')
    assert KEY not in old
    profile=copy.deepcopy(old[OLD])
    alignment=profile['alignment']
    for name in MODULES:
        alignment['station_files'][name]=sha(stage/name)
    for name,value in read(stage/'original_guards.json')['files'].items():
        assert sha(live/name)==value
    code=(live/'runner.py').read_text()
    fingerprint=hashlib.sha256(json.dumps(alignment,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
    profile.update(version=LABEL,adapter=str((live/MODULES[0]).relative_to(live.parent)),sha256=fingerprint)
    code=edit(code,"        if profile['sha256'] == RELATIVE_BUNDLE:",
              "        if profile['sha256'] == SHARED_BUNDLE:\n            from shared_station import SharedTrial\n            return SharedTrial(profile)\n        if profile['sha256'] == RELATIVE_BUNDLE:")
    code=edit(code,'FIXED_B1_PROFILES = {',f'B1_SHARED_GRIP = {KEY!r}\nSHARED_BUNDLE = {fingerprint!r}\nFIXED_B1_PROFILES = {{')
    code=edit(code,'B1_RELATIVE_GRIP: RELATIVE_BUNDLE}', 'B1_RELATIVE_GRIP: RELATIVE_BUNDLE, B1_SHARED_GRIP: SHARED_BUNDLE}')
    code=edit(code,'B1_SPATIAL_GRIP, B1_RELATIVE_GRIP)', 'B1_SPATIAL_GRIP, B1_RELATIVE_GRIP, B1_SHARED_GRIP)',2)
    code=edit(code,'(SPATIAL_BUNDLE, RELATIVE_BUNDLE)', '(SPATIAL_BUNDLE, RELATIVE_BUNDLE, SHARED_BUNDLE)')
    code=edit(code,'if task==B1_RELATIVE_GRIP else', 'if task in (B1_RELATIVE_GRIP,B1_SHARED_GRIP) else')
    compile(code,'runner.py','exec')
    (stage/'runner.py').write_text(code)
    write(stage/'catalog.install.json',{**old,KEY:profile})
    write(stage/'profiles.json',{**old,KEY:dict(profile,adapter=str((stage/MODULES[0]).relative_to(live.parent)))})
    write(stage/'before.json',{name:sha(live/name) for name in ('profiles.json','runner.py','desktop.py')})
    print(KEY,fingerprint,flush=True)


def replace(src,dst):
    with NamedTemporaryFile(dir=dst.parent,prefix='.shared-choice-',delete=False) as f:
        tmp=Path(f.name)
        f.write(src.read_bytes())
    try:
        tmp.chmod((dst.stat().st_mode&0o777) if dst.exists() else 0o644)
        tmp.replace(dst)
        assert sha(src)==sha(dst)
    finally:
        tmp.unlink(missing_ok=True)


def install(stage,live):
    before=read(stage/'before.json')
    opts=read(stage/'catalog.install.json')
    p=opts[KEY]
    evidence=read(stage/EVIDENCE)
    assert evidence['sha256']==p['sha256'] and evidence['replay_verified'] and evidence['dispatch_guard_verified']
    assert len(evidence['windows'])==66 and evidence['freshness_ns']==100_000_000
    assert {k:v for k,v in opts.items() if k!=KEY}==read(live/'profiles.json')
    assert all(p[k]==opts[OLD][k] for k in ('start_range','duration','end_mode','manifest','checkpoint'))
    assert p['end_mode']=='stop' and p['alignment']['spatial_envelope']==opts[OLD]['alignment']['spatial_envelope']
    assert sha(live.parent/p['checkpoint'])==p['alignment']['base_sha256']
    assert sha(live.parent/p['alignment']['relative']['checkpoint'])==p['alignment']['relative']['sha256']
    for name,value in p['alignment']['station_files'].items():
        assert sha((stage if name in MODULES else live)/name)==value
    extra=(*MODULES,EVIDENCE)
    backup=live.parent/'offline_diagnostics'/('before_shared_station_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    with (live.parent.parent/'synchronized_capture/recorder.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert all(sha(live/name)==value for name,value in before.items())
        assert all(not (live/name).exists() for name in extra)
        backup.mkdir(mode=0o700)
        for name in ('profiles.json','runner.py'):
            shutil.copy2(live/name,backup/name)
        try:
            for name in (*extra,'runner.py','profiles.json'):
                replace(stage/('catalog.install.json' if name=='profiles.json' else name),live/name)
        except BaseException:
            for name in ('profiles.json','runner.py'):
                replace(backup/name,live/name)
            for name in extra:
                (live/name).unlink(missing_ok=True)
            raise
        write(stage/'installation.json',dict(profile=KEY,sha256=p['sha256'],version=p['version'],prior_choices=len(opts)-1,
            base=p['alignment']['base_sha256'],head=p['alignment']['relative']['sha256'],backup=backup.name,
            installed={name:sha(live/name) for name in (*extra,'runner.py','profiles.json','desktop.py')}))
        print('installed',p['version'],p['sha256'])


if __name__=='__main__':
    mode=sys.argv[1]
    stage,live=map(lambda x:Path(x).resolve(),sys.argv[2:])
    assert stage!=live and stage.parent==live.parent
    {'install':install,'prepare':prepare}[mode](stage,live)
