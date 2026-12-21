"""Change only the selected I2 profile duration and menu text. No motion calls."""
from pathlib import Path
import sys, os, shutil, subprocess, tempfile
from types import SimpleNamespace as NS
D=Path(__file__).resolve().parent
PREV=D.parent/'i2_sync_console_20261221'
sys.path.insert(0,str(PREV))
from stage import ID,REG,RUN,WORK,TITLE,PROOF,digest,read,record,check_base,all_hash
NEW=TITLE.removesuffix('30 s')+'60 s'
def idle():
    return not any(b'/runner.py\0' in f.read_bytes() for f in Path('/proc').glob('[0-9]*/cmdline') if f.stat().st_uid==os.getuid())
def timer(s):
    sys.path.insert(0,str(s))
    import runner
    assert Path(runner.__file__).resolve().parent==s
    profile=runner.PROFILES[ID]
    assert profile==dict(check_base(s),duration=60,version=NEW)
    results=[]
    for elapsed in (30000000000,59999999999,60000000000,60000000001):
        start=10**13
        now=start+elapsed
        ended=[]
        mock=NS(state=NS(active=True,ready=lambda n:None),started=start,profile=profile,
                predicted=now,beat=now,handoff_deadline_ns=None,finish=None,grip_settling=False,binary_active=False)
        try:
            runner.Session.watchdog(mock,now)
        except RuntimeError as e:
            assert '60.0 秒结束' in str(e)
            ended.append(True)
        assert bool(ended)==(elapsed>=60*10**9)
        results.append(dict(ns=elapsed,expired=bool(ended)))
    return results
def install(s):
    assert s==WORK/'piper_test_console_pika_b1_full_v1' and idle()
    hashes=all_hash(s)
    assert hashes=={**read(PREV/'before.json'),**read(PREV/'installed.json')['changed']}
    old=read(s/REG)
    assert len(old)==51 and old[ID]==check_base(s) and old[ID]['duration']==30
    assert read(s/PROOF)['native_can_offline_verified']
    source=(s/REG).read_text()
    a,b=source.rsplit('"'+ID+'": {',1)
    assert b.count('"duration": 30,')==1 and b.count(TITLE)==1
    txt=a+'"'+ID+'": {'+b.replace('"duration": 30,','"duration": 60,').replace(TITLE,NEW)
    backup=D/'profiles.before.json'
    assert not backup.exists()
    shutil.copy2(s/REG,backup)
    assert digest(backup)==hashes[REG]
    candidate=D/'profiles.after.json'
    candidate.write_text(txt)
    assert read(candidate)==dict(old,**{ID:dict(old[ID],duration=60,version=NEW)})
    expected=digest(candidate)
    def swap(f,previous):
        with tempfile.NamedTemporaryFile(dir=s,delete=False) as file:
            t=Path(file.name)
        try:
            shutil.copy2(f,t)
            shutil.copymode(backup,t)
            assert digest(s/REG)==previous and digest(t)==digest(f) and idle()
            os.replace(t,s/REG)
        finally:
            if t.exists():t.unlink()
    swap(candidate,hashes[REG])
    try:
        tests=timer(s)
        subprocess.run([sys.executable,'-B',str(D/'panel60.py'),str(s),'installed'],check=True)
        assert all_hash(s)=={**hashes,REG:expected}
        record(D/'audit.json',dict(profile=ID,before=hashes[REG],after=expected,runner=hashes[RUN],
                  old_duration=30,duration=60,unchanged_profiles=50,unchanged_files=len(hashes)-1,
                  simulated_timer=tests,gripper=[old[ID]['gripper_transport'],old[ID]['gripper_close_mm'],
                     old[ID]['field_m6']['cube_mm'],old[ID]['gripper_open_mm']],title=NEW))
    except BaseException:
        swap(backup,expected)
        raise
if __name__=='__main__':install(Path(sys.argv[1]).resolve())
