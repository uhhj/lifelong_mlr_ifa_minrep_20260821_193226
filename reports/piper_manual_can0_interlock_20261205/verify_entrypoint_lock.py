"""Check the real launcher entry blocks against an already-owned file lock."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

project=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(project/"agilex_data_tools"))
from can0_owner import LOCK_NAME, acquire, reject_legacy_controllers

manual=project/"official_ui_teleop_v1"/"piper_ui.py"
policy=project/"agilex_data_tools"/"piper_test_console_pika_b1_full_v1"/"desktop.py"
messages=[]
def unreachable(*args, **kwargs):
    raise AssertionError("Conflicting UI was allowed to initialize")
def warning(*args, **kwargs):
    messages.append(args[-1])
class Root:
    def withdraw(self):
        pass
    def destroy(self):
        pass
def run_node(path, node, **kwargs):
    common=dict(acquire=acquire,reject_legacy_controllers=reject_legacy_controllers,LOCK_NAME=LOCK_NAME,
                ControlBusy=__import__("can0_owner").ControlBusy,Path=Path,sys=sys,__file__=str(path),
                __name__="__main__",**kwargs)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),common)
    return common

with acquire(project/LOCK_NAME):
    names=run_node(manual,next(n for n in ast.parse(manual.read_text()).body
                               if isinstance(n,ast.FunctionDef) and n.name=="main"),
                   QApplication=lambda args:object(),QMessageBox=SimpleNamespace(warning=warning),
                   MainWindow=unreachable)
    names["main"]()
    test=ast.parse(policy.read_text()).body[-1]
    run_node(policy,test,tk=SimpleNamespace(Tk=Root),messagebox=SimpleNamespace(showwarning=warning),
             WORK=project/"agilex_data_tools",Console=unreachable)
assert len(messages)==2 and all("can0" in x for x in messages)
result=dict(manual_blocked_before_sdk_start=True,desktop_blocked_before_guard_start=True)
Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
