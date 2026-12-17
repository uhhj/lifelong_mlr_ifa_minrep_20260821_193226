"""Prepare a sibling console for isolated M5 replay."""
import json,hashlib,shutil,sys,difflib,os
from pathlib import Path
KEY="I2-Drawer-J35-E03-M5-5-20261217"
OLD=KEY.replace('M5','M4')
B=Path(__file__).resolve().parent
U=B.parent/'offline_m5_20261217'
MODULES=['i2_m5.py','i2_m5_motion.py']
PROOF="verified-"+KEY+".json"
def read(path):return json.loads(path.read_bytes())
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def patch(before):
    def sub(src,dst):
        nonlocal before
        assert before.count(src)==1,src
        before=before.replace(src,dst)
    sub("        if 'release_m4' in profile:", """        if 'field_m5' in profile:
            from i2_m5 import M5Predictor
            return M5Predictor(profile)
        if 'release_m4' in profile:""")
    sub('            if "gripper_feedback" in query:',"""                if 'm5_weight' in model.trace:
                    refs['i1_plan']['m5_weight']=model.trace['m5_weight']
            if "gripper_feedback" in query:""")
    sub("        self.bound_target = bounded_target","""        self.m5_open = None
        if self.i1_pika_usb17 and 'field_m5' in profile:
            from i2_m5_motion import OpenObserver,blend_target
            self.m5_open = OpenObserver()
            self.m5_blend = blend_target
        self.bound_target = bounded_target""")
    sub('                self.i1_pika_goal_mm = None\n                self.gripper.enable()',"""                self.i1_pika_goal_mm = None
                if self.m5_open is not None:
                    self.m5_open = type(self.m5_open)()
                self.gripper.enable()""")
    sub('                if self.six: target.append(measured[6])',"""                if self.m5_open is not None:
                    target = self.m5_blend(request, reference, target, msg['i1_plan']['m5_weight'])
                if self.six: target.append(measured[6])""")
    sub('                    if goal != self.i1_pika_goal_mm:',"""                    send_goal = goal != self.i1_pika_goal_mm
                    if self.m5_open is not None:
                        sample = msg['gripper_at_image']
                        event = self.m5_open.update(dispatch['send_started_ns']/NS, goal, sample['stamp_ns'],
                                                    msg['q'][6], sample['current_ma'], sample['status'])
                        row['m5_open_event'] = event[0] if event else None
                        send_goal = send_goal or event is not None
                    if send_goal:""")
    return before
def stage(s,view):
    assert view.parent==s.parent and s!=view
    src=read(U/'baseline.json')['sources']
    assert all(sha(s/k)==v for k,v in src.items())
    p=read(s/'profiles.json')
    assert KEY not in p and all(not(s/f).exists() for f in MODULES+[PROOF])
    shutil.copytree(s,view,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    fp=sha(U/'bank.npz')
    assert fp=='427ad0483139fc5ea0483ad6cb6a9dc5e3fca0019ddb048f3f5ca229433a5a4d'
    shutil.copy2(U/'bank.npz',B/'bank.npz')
    p[KEY]=dict(p[OLD],version="M5 双视角对位 + 夹空纠偏 + 松爪补发 · J35/E03 · 5/55 mm · 23 s",
                field_m5=dict(bank=os.path.relpath(B/'bank.npz',s.parent),sha256=fp))
    write(view/'profiles.json',p)
    for n in MODULES:shutil.copy2(B/n,view/n)
    before=(s/'runner.py').read_text()
    after=patch(before)
    (view/'runner.py').write_text(after)
    (B/'runner.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/runner.py','b/runner.py',n=2)))
    for n in MODULES+['runner.py']:compile((view/n).read_bytes(),n,'exec')
    write(B/'original.json',src)
    write(B/'candidate.json',{n:sha(view/n) for n in MODULES+['runner.py','profiles.json']})
if __name__=='__main__':stage(*map(Path,sys.argv[1:]))
