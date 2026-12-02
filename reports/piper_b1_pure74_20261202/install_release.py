"""Install the verified baseline; keep a reversible backup of the previous catalog."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import sys
import tempfile
from prepare_release import KEY, NEW, WT, read, sha, write


def replace(source, dest):
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        temp=Path(stream.name)
        stream.write(source.read_bytes())
    try:
        temp.chmod(dest.stat().st_mode & 0o777 if dest.exists() else 0o644)
        os.replace(temp,dest)
    finally:
        temp.unlink(missing_ok=True)


def install(stage,live):
    assert stage!=live and stage.parent==live.parent
    before=read(stage/'before.json')
    options=read(stage/'profiles.install.json')
    assert list(options)==[KEY]
    p=options[KEY]
    evidence_name=f'verified-{KEY}.json'
    proof=read(stage/evidence_name)
    assert proof['profile']==KEY and proof['sha256']==p['sha256']==WT and proof['training_episodes']==74
    assert len(proof['windows'])==6 and all(x['arm_max_error_rad']==x['width_max_error_mm']==0 for x in proof['windows'])
    assert proof['dispatch']['preview_writes']==0 and proof['dispatch']['continuous_width_sent']
    assert p['limit_mode']=='log_limits' and p['end_mode']=='stop' and 'alignment' not in p
    updates=('runner.py','desktop.py','profiles.json')
    additions=(*NEW,evidence_name)
    backup=live.parent/'offline_diagnostics'/('before_pure74_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    with (live.parent.parent/'synchronized_capture/recorder.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert all(sha(live/file)==before[file] for file in updates)
        assert all(not (live/file).exists() for file in additions)
        assert sha(live.parent/p['checkpoint'])==WT
        safety={n:sha(live/n) for n in ('bus.py','b1_gripper.py','b1_pika_trace.py','b1_pairing.py',
                                         'manual_sdk.py','agilex_arm.py','spatial_trial_guard.py','ode_live.py')}
        assert all(sha(stage/n)==v for n,v in safety.items())
        prior=read(live/'profiles.json')
        backup.mkdir(mode=0o700)
        for file in updates:shutil.copy2(live/file,backup/file)
        try:
            for file in (*additions,*updates):
                source=stage/('profiles.install.json' if file=='profiles.json' else file)
                replace(source,live/file)
                assert sha(live/file)==sha(source)
            assert read(live/'profiles.json')==options
        except BaseException:
            for file in updates:replace(backup/file,live/file)
            for file in additions:(live/file).unlink(missing_ok=True)
            raise
        write(stage/'installed_files.json',dict(profile=KEY,checkpoint=WT,manifest=p['manifest'],previous_options=len(prior),
              displayed_options=list(options),limit_mode=p['limit_mode'],backup=backup.name,
              files={n:sha(live/n) for n in (*additions,*updates)},safety=safety))
    print('installed',p['version'],WT[:12])


if __name__=='__main__':install(*[Path(x).resolve() for x in sys.argv[1:]])
