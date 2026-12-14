"""Build a separate review bundle. The installed console and the shared camera source are only read."""
from pathlib import Path
import json,sys,shutil,hashlib,os
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
KEY='B3-Drawer-J35-OBS35-20261213'

def edit(code,old,new):
    assert code.count(old)==1,old
    return code.replace(old,new)

def make(station,trial,work):
    sync=station.parents[1]/'synchronized_capture'
    trial.mkdir(exist_ok=True)
    base=read(station/'profiles.json')
    assert base[KEY]['gripper_open_mm']==55 and base[KEY]['gripper_close_mm']==30
    for name in ['i1_schedule.py','b3_state5_policy.py','catalog.py','i1_eef_ik.py','runner.py','i1_policy.py']:
        shutil.copy2(station/name,trial/name)
    shutil.copy2(work/'reacquire.py',trial/'reacquire.py')
    orig=sync/'cameras.py'
    # Leave the recorder's stream configuration untouched. Give the V4L2
    # producer spare buffers while the previous buffer is decoded in user space.
    cap=edit(orig.read_text(),'CAP_PROP_BUFFERSIZE,1','CAP_PROP_BUFFERSIZE,4')
    (trial/'p0_rgb.py').write_text(cap)
    name=trial/'runner.py'
    s=edit(name.read_text(),'    from cameras import CameraStream, configured_cameras',
         '''    from cameras import CameraStream, configured_cameras
    recover=PROFILES[task].get('obs55_reacquire',False)
    if recover:
        from p0_rgb import CameraStream''')
    s=edit(s,"i1_native=PROFILES[task].get('execution_mode')=='i1_native_can')",
             "i1_native=PROFILES[task].get('execution_mode')=='i1_native_can',recover=recover)")
    s=edit(s,'bridge_pairs=False, i1_native=False):','bridge_pairs=False, i1_native=False, recover=False):')
    s=edit(s,'        invalid_through = (0, 0)','''        invalid_through = (0, 0)
        if recover:
            from reacquire import Reacquire
            window_source=Reacquire()''')
    s=edit(s,'            window = latest_window(groups, previous)',
             '            window = window_source.choose(groups,previous) if recover else latest_window(groups, previous)')
    s=edit(s,'                invalid_through = previous','''                invalid_through = previous
                if recover:window_source=Reacquire()''')
    s=edit(s,"            query['camera_sequences'] = previous","""            query['camera_sequences'] = previous
            if recover and window_source.recovery is not None:
                query['real_window_recovery']=window_source.recovery""")
    name.write_text(s)
    name=trial/'i1_policy.py'
    s=edit(name.read_text(),'''                self._discard_plan()
                reason = "window_changed"''','''                if (query.get('real_window_recovery') and active and execution==self.execution
                        and self.last_result is not None and self.last_dispatch_stamp==query.get('previous_stamp')
                        and self.last_stamp==query['real_window_recovery']['last_prediction_stamp']):
                    # Invalidate all old goals. Keep only the already chosen
                    # jaw history of the same acknowledged execution.
                    I1Predictor._discard_plan(self)
                    reason = "fresh_after_gap"
                else:
                    self._discard_plan()
                    reason = "window_changed"''')
    s=edit(s,'        self.last_result = result.copy() if active else None',"""        if query.get('real_window_recovery'):
            self.trace['real_window_recovery']=query['real_window_recovery']
        self.last_result = result.copy() if active else None""")
    name.write_text(s)
    for p in trial.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    assert (trial/'runner.py').read_text().split('class Session:')[1]==(station/'runner.py').read_text().split('class Session:')[1]
    baseline={p.name:digest(p) for p in [orig,*(station/x for x in ['profiles.json','runner.py','i1_policy.py','i1_schedule.py','bus.py','b3_state5_policy.py','pika_usb17.py','desktop.py'])]}
    if (work/'source.json').exists():assert baseline==read(work/'source.json')
    save(work/'source.json',baseline)
    save(trial/'profiles.json',base)

def ready(station,trial,work):
    lock=read(work/'locked.json')
    path=work/f"ema_{lock['epoch']:03d}.pt"
    assert digest(path)==lock['weight']
    base=read(station/'profiles.json')
    p=base[KEY]
    ck=dict(checkpoint=os.path.relpath(path,station.parent),sha256=lock['weight'],epoch=lock['epoch'],updates=321*lock['epoch'])
    p['staged']['post']['post_head']=ck.copy()
    p.update(ck,obs55_reacquire=True)
    save(trial/'profiles.json',base)
    return p

if __name__=='__main__':
    station,trial,work=map(Path,sys.argv[1:4])
    make(station,trial,work)
    if (work/'locked.json').exists():ready(station,trial,work)
