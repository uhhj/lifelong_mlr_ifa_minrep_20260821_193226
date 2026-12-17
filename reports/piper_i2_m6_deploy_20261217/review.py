"""Check the published metadata without accessing any devices or private archives."""
from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
v=json.loads((base/'evidence.json').read_bytes())
g=v['gpu']
assert g['duration']==23 and g['hardware_commands']==0 and g['gripper_transport']=='pika_usb17'
assert len(g['windows'])==8
assert [round(x)for x in g['decoded_mm']]==[55,5,55,30,55]
assert [x['n']for x in g['field']]==[343,689,147,683]
assert sum(x['blocks']for x in g['field'])==237
assert all(x['sent_error']<1e-5 and x['pred_error']<1e-5 for x in g['field'])
assert g['field'][-1]['corrected']==[77,253]
assert all(sum(g==30 for _,g in x['edges'])==1 for x in g['windows'])
for i,r in enumerate(g['field']):
    assert [(j,m) for j,kind,m in r['events'] if kind=='edge']==[
        [(0,55),(142,5),(143,55),(145,5),(167,55),(268,5),(287,55)],
        [(0,55),(119,5),(198,55),(359,30),(467,55)],
        [(0,55)],
        [(0,55),(116,5),(117,55),(122,5),(202,55),(358,30),(477,55)]
    ][i]
for n in ['i2_m6.py','i2_m6_motion.py']:
    assert hashlib.sha256((base/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==g['candidate'][n]
assert all(v['installed'][n]==h for n,h in g['candidate'].items())
assert v['panel']['key']==g['profile'] and v['panel']['mode']=='idle' and v['panel']['verified']
p=v['preview']
assert p['closed_as_preview'] and p['profile']==g['profile'] and p['transport']['opcode']=='0x17'
assert p['tx']==p['exec_events']==p['usb_position_writes']==0
assert [p['binary'][k] for k in ('close_mm','cube_mm','open_mm')]==[5,30,55]
assert p['live_prediction'] and p['verified_windows']>0 and p['rx']>0
print(g['profile'],p['verified_windows'],p['ready_samples'],p['tx'],p['usb_position_writes'])
