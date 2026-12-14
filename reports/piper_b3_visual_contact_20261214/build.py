"""Build a separate, non-running B3 console tree. Never edit the active console."""
import hashlib,json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
KEY='B3-Drawer-J35-Wrist-E03-15-20261214'
OLD='B3-Drawer-J35-OBS55-E03-Retry15-20261214'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,o):f.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
def stage_path(station):return station.parent/'b3_visual_contact_review_20261214'
def edit(p,changes):
    src=p.read_text()
    for before,after in changes:
        assert src.count(before)==1,before
        src=src.replace(before,after)
    compile(src,str(p),'exec')
    p.write_text(src)

def build(station):
    stage=stage_path(station)
    assert sha(station/'runner.py')=='81a17f4e8b6941e68aa26272fcd0d3ba876496442bd066a7f1ae8f3cbae2771a'
    assert sha(station/'pika_usb17.py')=='a5faeecfae99243be7efe6c0f14c8729bc307cce67aeaafc8ef591858fa48371'
    assert sha(ROOT/'wrist.npz')==json.loads((ROOT/'choice.json').read_bytes())['sha']
    stage.mkdir()
    for p in [*station.glob('*.py'),*(station/'pika17_guard').glob('*.py'),station/'sdk_python',
              *(station/'b3_retry15').glob('*.py'),station/'b3_retry15/candidate.npz']:
        to=stage/p.relative_to(station)
        to.parent.mkdir(exist_ok=True)
        shutil.copy2(p,to)
    profiles=json.loads((station/'profiles.json').read_bytes())
    old=profiles[OLD]
    assert KEY not in profiles and (old['gripper_close_mm'],old['gripper_open_mm'],old['gripper_transport'])==(15,55,'pika_usb17')
    profiles[KEY]=dict(old,version='J35 腕图对位 + E03 原始外拉 15/55 mm',wrist_approach=True,
                       wrist_sha256=sha(ROOT/'wrist.npz'))
    save(stage/'profiles.json',profiles)
    pkg=stage/'wrist_approach'
    pkg.mkdir()
    (pkg/'__init__.py').write_text('"""B3 visual approach."""\n')
    for n in ['predictor.py','visual.py','wrist.npz']:shutil.copy2(ROOT/n,pkg/n)
    hook="        if profile.get('e03_retry15'):"
    trace='            if session.interrupted_send: log(session.interrupted_send)'
    edit(stage/'runner.py',[(hook,"""        if profile.get('wrist_approach'):
            from wrist_approach.predictor import WristApproach
            return WristApproach(profile)
"""+hook),(trace,"""            if was_active and i1_pika_usb17 and profile.get('wrist_approach'):
                # Capture only after all previous STOP handling. No wait for future samples.
                try:
                    history=gripper.motor_history(stop_at-6_000_000_000)
                    trace_path=path.with_suffix('')/'pika_motor_history.json'
                    trace_path.write_text(json.dumps(dict(stop_ns=stop_at,clock='monotonic_ns',
                        columns=['ns','signed_mm','position_rad','speed_raw','current_mA','status',
                                 'voltage','bus_current','driver_temp','motor_temp'],rows=history),allow_nan=False))
                    log(dict(event='pika_motor_history',samples=len(history),file=trace_path.name))
                except Exception as exc:
                    log(dict(event='pika_motor_history_unavailable',reason=str(exc)))
"""+trace)])
    edit(stage/'pika_usb17.py',[
        ('        self.rows = deque(maxlen=128)','        self.rows = deque(maxlen=128)\n        self.motor_log = deque(maxlen=4096)'),
        ("""                    self.rows.append((time.monotonic_ns(), measurement, status, motor['Current']))""",
         """                    stamp=time.monotonic_ns()
                    self.rows.append((stamp, measurement, status, motor['Current']))
                    self.motor_log.append((stamp,measurement,motor['Position'],motor['Speed'],motor['Current'],
                                           status,driver['Voltage'],driver['BusCurrent'],driver['DriverTemp'],driver['MotorTemp']))"""),
        ("        if name == 'read':","""        if name == 'motor_history':
            from itertools import islice
            return list(islice((r for r in self.motor_log if message['after'] < r[0] <= message['until']),64))
        if name == 'read':"""),
        ('    def drain(self, state):',"""    def motor_history(self,after):
        until=time.monotonic_ns()
        rows=[]
        while True:
            page=self._request('motor_history',after=after,until=until)
            rows.extend(page)
            if len(page)<64:
                return rows
            after=page[-1][0]

    def drain(self, state):""")])
    for p in stage.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
    names=['profiles.json','runner.py','pika_usb17.py']
    save(ROOT/'stage_manifest.json',dict(old={n:sha(station/n) for n in names},
        candidate={str(f.relative_to(stage)):sha(f) for f in sorted(stage.rglob('*')) if f.is_file()}))
    print('built',KEY)
if __name__=='__main__':build(Path(sys.argv[1]))
