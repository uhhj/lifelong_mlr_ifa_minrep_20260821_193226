import json,math
from pathlib import Path
a=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
assert a['status']['0x2a1']==[['0000000000000000',401]]
assert all(a['status'][hex(k)]==[[64,40]] for k in range(0x261,0x267))
assert a['counts'][1:]==[0,0,0] and math.degrees(a['q'][1]) < -1
print('standby',a['time'])
