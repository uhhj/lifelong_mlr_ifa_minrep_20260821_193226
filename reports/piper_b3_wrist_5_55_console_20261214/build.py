"""Make an isolated B3 5/55 profile, with existing retry landmarks and USB encoding verified offline."""
from pathlib import Path
import ast,hashlib,json,logging,math,shutil,struct,sys
ROOT=Path(__file__).resolve().parent
OLD='B3-Drawer-J35-Wrist-E03-15-20261214'
KEY='B3-Drawer-J35-Wrist-E03-5-20261214'
REPORT='verified-'+KEY+'.json'
LABEL='J35 腕图对位 + E03 原始外拉 5/55 mm'
CHANGED=['pika_usb17.py','b3_retry15/grasp.py','profiles.json']
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def edit(p,pairs):
    s=p.read_text()
    for a,b in pairs:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    compile(s,str(p),'exec')
    p.write_text(s)
def sdk_target(p):
    assert sha(p)=='b2c66a0d9cd049226cce92d3ef6111cec40815f022ecb1fe06e6f9adad18720f'
    methods=[n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef)
        and n.name in ('get_distance','set_gripper_distance')]
    assert len(methods)==2
    ns={'math':math,'logger':logging.getLogger('offline')}
    exec(compile(ast.Module(body=methods,type_ignores=[]),str(p),'exec'),ns)
    class Recorder:
        is_connected=True
        get_distance=ns['get_distance']
        def set_motor_angle(self,a):self.rad=a
    r=Recorder()
    assert ns['set_gripper_distance'](r,5)
    angle=struct.unpack('<f',struct.pack('<f',r.rad))[0]
    mm=2*(r.get_distance(angle)-r.get_distance(0))
    assert abs(mm-5)<.021
    return angle,mm
def prepare(station,stage):
    orig=read(station/'profiles.json')
    old=orig[OLD]
    assert KEY not in orig and old['wrist_approach'] and old['gripper_transport']=='pika_usb17'
    assert [old['gripper_close_mm'],old['gripper_open_mm']]==[15,55]
    assert sha(station/'b3_retry15/grasp.py')=='646c7c2f89f6e6eabf3bb42e0d2c5670492a1220f4fa302a076e862a03f9fe29'
    assert sha(station/'pika_usb17.py')=='6990de1304f4978b470ee70ad1d3281fb477bef668dd74bbea0c3c67a99849b4'
    angle,mm=sdk_target(station/'pika_vendor/pika/gripper.py')
    stage.mkdir()
    for f in [*station.glob('*.py'),station/'sdk_python',station/('verified-'+OLD+'.json'),
              *(station/'pika17_guard').glob('*.py'),*(station/'b3_retry15').glob('*.py'),
              *(station/'wrist_approach').glob('*.py'),station/'b3_retry15/candidate.npz',station/'wrist_approach/wrist.npz']:
        to=stage/f.relative_to(station)
        to.parent.mkdir(exist_ok=True)
        shutil.copy2(f,to)
    save(stage/'profiles.json',{**orig,KEY:dict(old,version=LABEL,gripper_close_mm=5,retry_reference_close_mm=15)})
    edit(stage/'pika_usb17.py',[('POSITION = {',"POSITION = {\n    5: struct.pack('<Bf2s', 0x17, "+repr(angle)+", b'\\r\\n'),")])
    # Existing profiles use the same array as before. Only this variant decouples
    # output travel from the previously validated grip and re-entry geometry.
    anchor='        self.config=dict(np.load(bundle or ROOT'
    edit(stage/'b3_retry15/grasp.py',[
        (anchor,"""        self.retry_targets=self.targets
        if 'retry_reference_close_mm' in profile:
            self.retry_targets=self.targets.copy()
            self.retry_targets[1:3]=profile['retry_reference_close_mm']
"""+anchor),
        ('(self.targets[0]+self.targets[1])/2','(self.retry_targets[0]+self.retry_targets[1])/2'),
        ('route(feedback[6],self.targets,','route(feedback[6],self.retry_targets,')])
    expected={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}
    assert all(sha(station/n)==v for n,v in expected.items() if n not in CHANGED)
    save(ROOT/'baseline.json',dict(old={n:sha(station/n) for n in CHANGED},candidate=expected,
         decoded_mm=mm,rad=angle,unchanged=len(expected)-len(CHANGED)))
    print('staged',KEY,mm,flush=True)
if __name__=='__main__':prepare(*map(Path,sys.argv[1:3]))
