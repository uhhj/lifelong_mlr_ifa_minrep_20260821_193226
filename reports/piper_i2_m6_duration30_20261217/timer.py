"""Check the existing time budget using a simulated clock and state only."""
from types import SimpleNamespace as NS
import sys,json
from panel30 import KEY,OLD
sys.path.insert(0,sys.argv[1])
import runner
def trial(key,seconds):
    state=NS(active=True,ready=lambda now:None)
    obj=NS(profile=runner.PROFILES[key],state=state,started=0,handoff_deadline_ns=None,
           finish=None,grip_settling=False,binary_active=False)
    for now in [18_000_000_000-1,seconds*10**9-1]+([23_000_000_000,29_999_999_999]if seconds==30 else []):
        obj.beat=obj.predicted=now
        runner.Session.watchdog(obj,now)
    try:
        obj.beat=obj.predicted=seconds*10**9
        runner.Session.watchdog(obj,obj.beat)
    except RuntimeError as e:
        assert str(e).startswith(f'本轮 {seconds:.1f} 秒结束')
        return seconds
    raise AssertionError(key)
print(json.dumps(dict(m6=trial(KEY,30),m5=trial(OLD,23))))
