from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
a=json.loads((base/'audit.json').read_bytes())
for k,v in a['files'].items():
    assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v
assert a['duration']==60 and a['old_duration']==30
assert a['gripper']==['pika_usb17',5,30,55]
assert [x['expired'] for x in a['simulated_timer']]==[False,False,True,True]
assert all(x['expired']==(x['ns']>=60000000000)for x in a['simulated_timer'])
m=a['menu']
assert m['visible'] and m['mode']=='idle' and m['selected']==a['profile']
assert m['hardware_commands']==0 and not m['linked'] and m['verified']
print('PASS duration and selection')
