"""Prepare only the OBS35 opening change and a new Pika position packet, offline."""
import ast,hashlib,json,logging,math,shutil,struct,sys
from pathlib import Path

KEYS={'OBS':'B3-Drawer-J35-OBS35-20261213'}
KEY=KEYS['OBS']
J='B3-Drawer-J35-20261213'
P='B3-Drawer-JP0-10-20261213'
OTHER='B3-Drawer-J35-JP010-20261213'
PROFILES='profiles.json'
BROKER='pika_usb17.py'
VERIFY=f'verified-{KEY}.json'
KEEP=['runner.py','desktop.py','b3_state5_policy.py','bus.py','catalog.py','pika_limits.py',
      'pika17_guard/boundary.py','pika_vendor/pika/gripper.py',f'verified-{OTHER}.json']

def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def encode(vendor):
    # Use only the SDK geometry and inverse. The motor is an in-memory recorder.
    funcs=[n for n in ast.walk(ast.parse(vendor.read_text())) if isinstance(n,ast.FunctionDef)
           and n.name in ('get_distance','set_gripper_distance')]
    assert len(funcs)==2
    scope={'math':math,'logger':logging.getLogger('offline')}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),vendor.name,'exec'),scope)
    class Recorder:
        is_connected=True
        get_distance=scope['get_distance']
        set_gripper_distance=scope['set_gripper_distance']
        def set_motor_angle(self,angle):
            self.angle=angle
    device=Recorder()
    assert device.set_gripper_distance(55)
    return struct.unpack('<f',struct.pack('<f',device.angle))[0]

def prepare(station,trial,work,previous):
    archive=work/'before'
    archive.mkdir(exist_ok=True)
    trial.mkdir(exist_ok=True)
    old=read(station/PROFILES)
    assert len(old)==17 and old[KEY]['staged']['variant']=='OBS'
    assert [old[KEY][k] for k in ('gripper_close_mm','gripper_open_mm','gripper_transport')]==[30,70,'pika_usb17']
    for f in [PROFILES,BROKER,VERIFY]:
        if not (archive/f).exists():shutil.copy2(station/f,archive/f)
        assert digest(station/f)==digest(archive/f)
    for itm in station.iterdir():
        if itm.name in (BROKER,PROFILES,VERIFY,'__pycache__'):continue
        if itm.name in ['runner.py','desktop.py','catalog.py','b3_state5_policy.py']:
            shutil.copy2(itm,trial/itm.name)
        elif not (trial/itm.name).exists():
            (trial/itm.name).symlink_to(itm,target_is_directory=itm.is_dir())
    angle=encode(station/'pika_vendor/pika/gripper.py')
    packet=f"    55: struct.pack('<Bf2s', 0x17, {angle!r}, b'\\r\\n'),\n"
    src=(station/BROKER).read_text()
    assert src.count('    60: struct.pack(')==1 and '    55: struct.pack(' not in src
    (trial/BROKER).write_text(src.replace('    60: struct.pack(',packet+'    60: struct.pack('))
    text=(station/PROFILES).read_text()
    a,b=text.split('"'+KEY+'": {')
    new=a+'"'+KEY+'": {'+b.replace('"gripper_open_mm": 70','"gripper_open_mm": 55',1)
    (trial/PROFILES).write_text(new)
    old[KEY]['gripper_open_mm']=55
    assert old==read(trial/PROFILES)
    base=read(previous/'setup.json')
    assert base['after']==digest(station/PROFILES) and base['adapter']==digest(station/'b3_state5_policy.py')
    return dict(entries=base['entries'],front=base['front'],base_post=base['base_post'],
                runner=base['runner'],adapter=base['adapter'],rad=angle,
                original={f:digest(archive/f) for f in (PROFILES,BROKER,VERIFY)},
                changed={f:digest(trial/f) for f in (PROFILES,BROKER)},
                preserved={f:digest(station/f) for f in KEEP})
