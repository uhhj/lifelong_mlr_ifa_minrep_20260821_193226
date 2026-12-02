"""Install the verified profile last under the recorder lock; roll back on errors."""
from datetime import datetime
import fcntl
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from prepare_relative_choice import BASE,HEAD,KEY,MODULES,PREVIOUS,read,write,sha

def put(source,dest,mode):
    with NamedTemporaryFile(dir=dest.parent,prefix='.'+dest.name,delete=False) as out:
        tmp=Path(out.name);out.write(source.read_bytes())
    try:
        tmp.chmod(mode);tmp.replace(dest)
        assert sha(source)==sha(dest)
    finally:tmp.unlink(missing_ok=True)

def install(stage,live):
    previous=read(stage/'source.json'); opts=read(stage/'profiles.install.json')
    profile=opts[KEY]; evidence_name='verified-'+KEY+'.json'
    evidence=read(stage/evidence_name);guard=read(stage/'relative_guard_check.json')
    assert evidence['sha256']==profile['sha256'] and len(evidence['windows'])>=6
    assert all(r['shape']==[8,7] and r['joint_error_deg']<=.001 and r['grip_error_mm']<=.001
               and r['includes_image_archive'] and r['policy_ms_max']<100 for r in evidence['windows'])
    assert guard['preview_sends']==guard['low_target_sends']==0 and guard['gripper_intent_blocked']
    assert (guard['watchdog_ms'],guard['freshness_ms'])==(500,100)
    assert profile['end_mode']=='stop' and profile['alignment']['spatial_envelope']==opts[PREVIOUS]['alignment']['spatial_envelope']
    assert set(opts)-{KEY}==set(read(live/'profiles.json'))
    assert {k:v for k,v in opts.items() if k!=KEY}==read(live/'profiles.json')
    assert sha(live.parent/profile['checkpoint'])==BASE and sha(live.parent/profile['alignment']['relative']['checkpoint'])==HEAD
    for name,value in profile['alignment']['station_files'].items():
        assert sha((stage if name in MODULES else live)/name)==value
    assert sha(stage/'spatial_policy.py')==sha(live/'spatial_policy.py')==profile['alignment']['spatial_code_sha256']
    extra=[*MODULES,evidence_name]
    backup=live.parent/'offline_diagnostics'/('before_relative_choice_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    with (live.parent.parent/'synchronized_capture/recorder.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert all(sha(live/n)==v for n,v in previous.items())
        assert not any((live/n).exists() for n in extra)
        backup.mkdir(mode=0o700)
        modes={n:(live/n).stat().st_mode&0o777 for n in previous}
        for n in previous:shutil.copy2(live/n,backup/n)
        try:
            for n in extra+['runner.py','desktop.py','profiles.json']:
                put(stage/('profiles.install.json' if n=='profiles.json' else n),live/n,modes.get(n,0o644))
        except BaseException:
            for n in ['profiles.json','runner.py','desktop.py']:put(backup/n,live/n,modes[n])
            for n in extra:(live/n).unlink(missing_ok=True)
            raise
        receipt=dict(profile=KEY,version=profile['version'],bundle_sha256=profile['sha256'],base_sha256=BASE,
                     head_sha256=HEAD,existing_choices=len(opts)-1,backup=backup.name,
                     installed={n:sha(live/n) for n in [*extra,*previous]},old=previous)
        write(stage/'relative_installation.json',receipt)
        print('INSTALLED',KEY,receipt['bundle_sha256'],flush=True)

if __name__=='__main__':install(*map(Path,sys.argv[1:]))
