"""Build a sibling for isolated M6 replay. No running UI is changed."""
import json,hashlib,shutil,sys,difflib,os
from pathlib import Path
KEY='I2-Drawer-J35-E03-M6-5-30-20261217'
OLD='I2-Drawer-J35-E03-M5-5-20261217'
B=Path(__file__).resolve().parent
U=B.parent/'offline_m5_20261217'
OFF=B.parent/'offline_m6_20261217'
SPLIT=B.parent/'offline_split30_20261217'
MODULES=['i2_m6.py','i2_m6_motion.py']
PROOF="verified-"+KEY+".json"
def read(path):return json.loads(path.read_bytes())
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def patch(before):
    def sub(src,dst):
        nonlocal before
        assert before.count(src)==1,src
        before=before.replace(src,dst)
    sub("        if 'field_m5' in profile:", """        if 'field_m6' in profile:
            from i2_m6 import M6Predictor
            return M6Predictor(profile)
        if 'field_m5' in profile:""")
    sub("                    refs['i1_plan']['m5_weight']=model.trace['m5_weight']", """                    refs['i1_plan']['m5_weight']=model.trace['m5_weight']
                if 'm6_stage' in model.trace:
                    refs['i1_plan']['m6_stage']=model.trace['m6_stage']""")
    sub("        self.m5_open = None","""        self.m6 = None
        if self.i1_pika_usb17 and 'field_m6' in profile:
            import i2_m6_motion
            self.m6=i2_m6_motion
            self.m6_preview=None
            self.cube_mm=profile['field_m6']['cube_mm']
        self.m5_open = None""")
    sub("        if self.native_binary and not self.state.active:", """        if self.m6 and not self.state.active:
            self.m6_preview=self.m6.split_goal(pika_binary_goal(self.profile,msg['p'][6],msg['q'][6]),
                                              self.m6_preview,msg['i1_plan']['m6_stage'],self.cube_mm)
            row['pika_target_mm']=self.m6_preview
        if self.native_binary and not self.state.active:""")
    sub("                if self.six: target.append(measured[6])","""                if self.m6:
                    target=self.m6.coordinated(reference,target,msg['q'],request,msg['i1_plan']['m5_weight'])
                if self.six: target.append(measured[6])""")
    sub("                    goal = pika_binary_goal(self.profile, request[6], measured[6])","""                    goal = pika_binary_goal(self.profile, request[6], measured[6])
                    if self.m6:
                        goal=self.m6.split_goal(goal,self.i1_pika_goal_mm,msg['i1_plan']['m6_stage'],self.cube_mm)""")
    sub("            if profile.get('gripper_close_below_feedback'):", """            if 'field_m6' in profile:
                header['gripper_control'].update(mode='phase_position',cube_mm=profile['field_m6']['cube_mm'])
            if profile.get('gripper_close_below_feedback'):""")
    sub("                                display['channels'] += f'　Pika 0x17 · {pika_close_mm(profile):g}/{pika_open_mm(profile):g} mm'", """                                if session.m6:
                                    display['channels'] += '　Pika 0x17 · 把手5 / 木块30 / 开55 mm'
                                    if prediction_row and 'pika_target_mm' in prediction_row:
                                        display['pred']=[*msg['p'][:6],prediction_row['pika_target_mm']]
                                else:
                                    display['channels'] += f'　Pika 0x17 · {pika_close_mm(profile):g}/{pika_open_mm(profile):g} mm'""")
    sub(' · 两档目标 {prediction_row',""" · {'目标' if session.m6 else '两档目标'} {prediction_row""")
    return before
def stage(s,view):
    assert view.parent==s.parent and s!=view
    src=read(OFF/'frozen.json')['sources']
    assert all(sha(s/k)==v for k,v in src.items())
    p=read(s/'profiles.json')
    assert KEY not in p and all(not(s/f).exists()for f in MODULES+[PROOF])
    shutil.copytree(s,view,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    p[KEY]=dict(p[OLD],version='M6 对位纠偏 · 把手5 / 木块30 / 开55 mm · 23 s',
                field_m6=dict(cube_mm=30))
    write(view/'profiles.json',p)
    for n in MODULES:shutil.copy2(B/n,view/n)
    diff=''
    for n in ['runner.py','desktop.py']:
        before=(s/n).read_text()
        if n=='runner.py':
            after=patch(before)
        else:
            tag="            if self.profile.get('native_gripper_binary'):"
            assert before.count(tag)==1
            after=before.replace(tag,"            if 'field_m6' in self.profile:\n                transport='六轴 CAN · Pika USB 0x17 · 把手 5 mm / 木块 30 mm / 55 mm 张开'\n"+tag)
        (view/n).write_text(after)
        diff+=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/'+n,'b/'+n,n=2))
    (B/'changes.patch').write_text(diff)
    for n in MODULES+['runner.py','desktop.py']:compile((view/n).read_bytes(),n,'exec')
    write(B/'original.json',src)
    write(B/'candidate.json',{n:sha(view/n) for n in MODULES+['runner.py','desktop.py','profiles.json']})
if __name__=='__main__':stage(*map(Path,sys.argv[1:]))
