"""Read-only verification of the installed I2 files, original profiles, preset and run evidence."""
import json,sys,subprocess
from pathlib import Path
from build import D,S,M,I,T,KEY,B3,read,sha,PROOF,params
def review():
    installed=read(D/'installed.json')
    for f,h in installed['original'].items():
        assert sha(D/'backup'/f)==h
    for f,h in installed['installed'].items():
        assert sha((M if f in ['i2_start_pose.py','joint_control_window.py'] else S)/f)==h
    old=read(D/'backup/profiles.json')
    cfg=read(S/'profiles.json')
    assert cfg==dict(old,**{KEY:params()})
    assert cfg[KEY]['task']=='I2' and cfg[KEY]['predictor']=='i2_wrist'
    gpu=read(D/'tested.json')
    assert gpu==read(D/'installed_gpu.json')==read(S/PROOF)
    assert all(r['max_mm']<.25 and r['max_deg']<.1 for r in gpu['windows'])
    assert read(D/'home_stage.json')==read(D/'home_live.json')
    source=json.loads(subprocess.check_output([sys.executable,'-B',str(D/'select_home.py'),str(I),str(T/'recordings')]))
    assert source==read(D/'selection.json')
    assert source['selected']['source_joint_payload_sha256']==read(D/'home_live.json')['encoded_payload_sha256']
    assert source['selected']['target_mdeg']==read(D/'home_live.json')['button_results']['I2']['final_mdeg']
    panel=read(D/'i2_panel.log')
    assert panel['key']==KEY and panel['mode']=='idle' and panel['verified']
    previews=[]
    for name in sorted(D.glob('preview[0-9]*.json')):
        probe=read(name)
        records=[json.loads(line)for line in (T/'policy_runs'/probe['log']).read_bytes().splitlines()]
        assert records[0]['policy']==cfg[KEY] and records[-1]['outcome']=='preview'
        assert not any(r.get('sent_ids') or r.get('active') or r.get('sent') or r.get('pika_write_sent') or
                       r['event'] in ['start','start_clicked','confirm'] for r in records)
        assert not probe['tx'] and not probe['usb_position_writes']
        assert probe['camera_log_rows']['external'] and probe['camera_log_rows']['wrist']
        previews.append(probe)
    assert previews
    window=read(D/'panel_check.json')
    assert window['visible'] and window['below_b3'] and not window['hardware_commands']
    files={f.name:sha(f) for f in D.glob('*.py')}
    files['changes.patch']=sha(D/'changes.patch')
    files['i2_start_pose.py']=sha(M/'i2_start_pose.py')
    return dict(installed=installed,verified=gpu,manual=read(D/'home_live.json'),preset=source,
                manual_panel=window,panel=panel,previews=previews,telemetry=read(D/'telemetry.json'),aperture=read(D/'aperture.json'),
                reference_range=cfg[KEY]['recorded_start_range'],hashes=files)
if __name__=='__main__':print(json.dumps(review(),ensure_ascii=False))
