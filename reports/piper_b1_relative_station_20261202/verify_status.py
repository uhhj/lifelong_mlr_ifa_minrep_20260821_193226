"""Test the actual startup check and the lost-child reporting without devices."""
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import desktop

class Status:
    def set(self,msg): self.msg=msg
    def get(self):return self.msg

with TemporaryDirectory() as tmp:
    desktop.SYNC=Path(tmp)
    status=Status();detail=Status()
    state=SimpleNamespace(proc=None,manual=None,verified=True,status=status,detail=detail,key='B1')
    with (desktop.SYNC/'recorder.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        desktop.Console.preview(state)
        assert '占用' in status.get() and state.proc is None
    state.startup_log=Path(tmp)/'child.log'
    state.startup_log.write_text('RuntimeError: simulated camera startup error\n')
    state.unexpected_exit=True
    desktop.Console.exit_detail(state,1)
    assert 'simulated camera startup error' in status.get()
    state.unexpected_exit=False
    status.set('具体的设备错误已返回')
    desktop.Console.exit_detail(state,1)
    assert status.get()=='具体的设备错误已返回'
print('PASS busy camera returns before spawning; detailed child errors are retained')
