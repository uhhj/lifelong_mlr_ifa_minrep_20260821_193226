"""Verify the lightweight deployment receipt. Does not import policy or devices."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
e=json.loads((root/'evidence.json').read_text(encoding='utf-8'))
m=e['mock']
v=e['preview']
assert m['profile']==v['profile']==e['panel']['key']
assert m['duration']==30 and m['hardware_commands']==0 and m['gripper_transport']=='pika_usb17'
assert len(m['windows'])==8 and len(m['field'])==9
assert all(vv==e['installed'][k]for k,vv in m['candidate'].items())
assert all(abs(x-y)<.021 for x,y in zip(m['decoded_mm'],[55,5,55,30,55]))
assert sum(r['n']for r in m['field'])==5506 and sum(r['prefix']for r in m['field'])==3827
assert not any(r['goal_mismatches']or r['write_mismatches'] for r in m['field'])
assert all(max(r['prefix_error'],r['sent_error'],r['pred_error'])<1e-4 for r in m['field'])
assert v['exec_events']==v['usb_position_writes']==0 and v['closed_as_preview']
assert v['verified_windows']==v['stages']['M7']>0 and v['rx']>0
assert v['live_prediction'] and all(v['camera_log_rows'].get(k,0)>0 for k in ['wrist','external'])
assert e['panel']['mode']=='idle' and e['panel']['verified'] and e['old_profiles_unchanged']
print('verified',m['profile'],v['verified_windows'],v['tx'],sum(r['writes']for r in m['field']))
print('demo windows',sum(r['windows']for r in m['windows']),'with tail',sum(bool(r['tail'])for r in m['windows']))
for k in ['image_clock','prediction_clock']:
    print(k,max(r['max_tip_mm'] for r in e[k]))
