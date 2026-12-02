"""Prepare a single-option B1 baseline in an isolated copy of the existing station."""
import hashlib
import json
from pathlib import Path
import sys

KEY = 'B1-pure-ode74-20261202'
WT = '2985d4582e076d6c7ebc6b49fee5528bb6f64571ce49a8b2aa71eb8015d3610e'
LABEL = '纯 ODE · 74条 · EMA50'
NEW = ('pure74_model.py','pure74_usb.py')


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def edit(source,old,new):
    assert source.count(old)==1,old
    return source.replace(old,new)


def prepare(stage,live,mode):
    assert stage!=live and stage.parent==live.parent
    assert mode == 'log_limits'
    old=read(live/'profiles.json')
    parent=old['B1-ode74-small-face-20261202']
    source=live.parent/parent['dataset']
    receipt=read(source.parent/'training_receipt.json')
    meta=read(source/'metadata.json')
    assert len(set(ep['id'] for ep in meta['episodes']))==receipt['training_episodes']==74
    assert meta['manifest_sha256']==parent['manifest']==receipt['manifest_sha256']==sha(source.parent/'manifest.json')
    assert receipt['checkpoint_sha256']==WT==sha(live.parent/parent['checkpoint'])
    assert sha(stage/'spatial_policy.py')==parent['alignment']['spatial_code_sha256']
    prof={k:v for k,v in parent.items() if k!='alignment'}
    prof.update(sha256=WT,version=LABEL,execution_mode='raw_ode_7',limit_mode=mode,
                safety_envelope=parent['alignment']['spatial_envelope'],
                adapter=str((live/'pure74_model.py').relative_to(live.parent)))
    write(stage/'profiles.install.json',{KEY:prof})
    write(stage/'profiles.json',{KEY:dict(prof,adapter=str((stage/'pure74_model.py').relative_to(live.parent)))})
    write(stage/'before.json',{k:sha(live/k) for k in ('runner.py','desktop.py','profiles.json')})
    code=(live/'runner.py').read_text()
    code=edit(code,'PROFILES = catalog()',f'PROFILES = catalog()\nPURE_KEY = {KEY!r}')
    code=edit(code,'bridge_pairs=coupled_route)', 'bridge_pairs=(coupled_route or task == PURE_KEY))')
    code=edit(code,'        self.gripper = None','''        self.pure = bool(profile and profile.get("execution_mode") == "raw_ode_7")
        self.checked_usb = self.pure or self.aligned_b1
        self.gripper = None''')
    code=edit(code,'        self.spatial_height_limit = None','''        self.spatial_height_limit = None
        if self.pure:
            from spatial_trial_guard import HeightLimit
            self.spatial_height_limit = HeightLimit({"alignment":{"spatial_envelope":profile["safety_envelope"]}})''')
    for tail in ('            try:\n                self.gripper.switch(True)',
                 '            self.grip_settling = True'):
        code=edit(code,'        if self.aligned_b1:\n'+tail,'        if self.checked_usb:\n'+tail)
    code=edit(code,'            if self.aligned_b1:\n                self.gripper.verify_feedback(self.state)',
              '            if self.checked_usb:\n                self.gripper.verify_feedback(self.state)')
    code=edit(code,'            trace = self.gripper.trace if self.aligned_b1 else None','''            if self.pure:
                row["ode_raw_target"] = list(request)
                row["actuator_limit_delta"] = [v-p for v,p in zip(target, request)]
            trace = self.gripper.trace if self.checked_usb else None''')
    code=edit(code,'                self.arm.command(target, receipts)\n                if self.aligned_b1:',
              '''                self.arm.command(target, receipts)
                if self.pure:
                    row["pika_write_sent"] = self.gripper.send_width(target[6], stamp, stamp+FRESH_NS)
                elif self.aligned_b1:''')
    code=edit(code,'        if fixed_grip:\n            # The native USB handshake',
              '''        if task == PURE_KEY:
            from pure74_usb import StreamGripper
            gripper = StreamGripper()
            clean.callback(gripper.close)
        elif fixed_grip:
            # The native USB handshake''')
    code=edit(code,'        if session.aligned_b1:\n            header["end_mode"]',
              '''        if session.pure:
            header.update(end_mode="stop",gripper_control={"mode":"ode_stream_mm"},
                          external_cartesian_correction=False, limit_mode=profile["limit_mode"])
        if session.aligned_b1:
            header["end_mode"]''')
    code=edit(code,'B1_SMALL_GRIP) and not height_only','B1_SMALL_GRIP, PURE_KEY) and not height_only')
    code=edit(code,'if session.aligned_b1:\n                                        gripper.check_start()',
              'if session.checked_usb:\n                                        gripper.check_start()')
    code=edit(code,'if was_active and session.aligned_b1:', 'if was_active and session.checked_usb:')
    code=edit(code,'if session.aligned_b1 and gripper.trace is not None:', 'if session.checked_usb and gripper.trace is not None:')
    code=edit(code,'                            if fixed_grip:\n                                phases',
              '''                            if session.pure:
                                display["channels"] += "　纯 ODE 原始六轴和开度 · 现场判定抓起并放入蓝碟"
                            if fixed_grip:
                                phases''')
    compile(code,'runner.py','exec');(stage/'runner.py').write_text(code)
    desktop=(live/'desktop.py').read_text()
    desktop=edit(desktop,"        default=self.profiles['B1-ode50-aligned-20261125']",f"        default=self.profiles[{KEY!r}]")
    compile(desktop,'desktop.py','exec');(stage/'desktop.py').write_text(desktop)
    print('prepared',KEY,mode,len(old),'archived choices')


if __name__=='__main__':
    prepare(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
