"""Verify the shareable evidence against the archived training and installation hashes."""
from pathlib import Path
import hashlib,json
D=Path(__file__).parent
a=json.loads((D/'evidence.json').read_bytes())
for name,digest in a['hashes'].items():
    f=D/name
    assert f.parent==D and hashlib.sha256(f.read_bytes()).hexdigest()==digest,name
    if name.endswith('.py'):compile(f.read_bytes(),name,'exec')
for f in ['review.py']:compile((D/f).read_bytes(),f,'exec')
g=a['verified']
h=a['installed']
assert h['task']==a['panel']['key']==g['profile'] and a['panel']['verified']
assert a['panel']['mode']=='idle' and a['panel']['count']==h['old_profiles']+1
assert h['kept_all'] and h['installed']['runner.py']==g['runner_sha256']
assert h['installed']['i2_wrist_policy.py']==g['adapter_sha256']==a['hashes']['i2_wrist_policy.py']
assert h['installed']['i2_start_pose.py']==a['hashes']['i2_start_pose.py']
assert g['intent_target_mm']==[55,5,5,55] and max(abs(x-y) for x,y in zip(g['decoded_mm'],[55,5,55]))<.02
rows=g['windows']
assert len(rows)==len(set(r['rank']for r in rows))==8 and sum(r['windows']for r in rows)==3313
assert not g['hardware_commands'] and not g['gripper_transition_differences']
assert all(r['max_mm']==r['max_deg']==0 and min(r['blocks'])>0 for r in rows)
assert sum(sum(r['blocks']) for r in rows)==418
assert sum(len(r['changes'])==6 for r in rows)==7
ref=D.parent/'piper_i2_ode_wrist_20261217'
if ref.is_dir():
    check=json.loads((ref/'model_audit.json').read_bytes())['hashes']
    assert check['ema_003.pt']==g['sha256'] and check['wrist.npz']==g['wrist_sha256']
    qc=json.loads((ref/'audit.json').read_bytes())
    assert a['preset']['selected']['episode_id'] in qc['owners']['train']
    assert qc['splits']['test']['windows']==sum(r['windows'] for r in rows)
selected=a['preset']['selected']
manual=a['manual']
assert a['manual_panel']['visible'] and a['manual_panel']['below_b3']
assert not a['manual_panel']['automatic_sends'] and not a['manual_panel']['hardware_commands']
assert a['manual_panel']['label']==manual['button_results']['I2']['label']
assert selected['source_joint_payload_sha256']==manual['encoded_payload_sha256']
assert selected['target_mdeg']==manual['button_results']['I2']['final_mdeg']
assert set(manual['button_results'])=={'I1','I2','B1','B3'}
assert manual['device_commands']==manual['on_open_sends']==manual['already_at_target_sends']==0
assert manual['existing_speed_percent']==1 and manual['existing_timer_ms']==40
assert a['preset']['training_split']==50 and a['preset']['neighbors']==12
assert a['telemetry']['usb_unique_reports']>0
p=a['aperture']['windows']
assert len(p)==8 and all(all(goals==[55,0] for goals in row['goals'].values()) for row in p)
for probe in a['previews']:
    assert probe['profile']==g['profile'] and probe['closed_as_preview']
    assert probe['tx']==probe['usb_position_writes']==probe['exec_events']==0
    assert probe['binary']['close_mm']==5 and probe['binary']['open_mm']==55
    assert probe['transport']['opcode']=='0x17'
    print(probe['log'],probe['camera_log_rows'],'CAN RX',probe['rx'],'live windows',probe['verified_windows'])
print('Archive OK',sum(row['windows'] for row in rows),'blocks',sum(sum(r['blocks'])for r in rows))
print('Preset',selected['target_mdeg'],'input effect',[max(row['max_delta_deg'][k]for row in p)for k in (1,2)])
