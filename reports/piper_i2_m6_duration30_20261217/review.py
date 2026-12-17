from pathlib import Path
import json
v=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
assert set(v['changes'])=={'version','duration'} and v['changes']['duration']==[23,30]
assert v['timer']=={'m6':30,'m5':23} and v['before']!=v['after']
assert v['reopened'] and v['other_files_unchanged'] and v['panel']['key']==v['key']
assert v['panel']['verified'] and v['panel']['mode']=='idle' and v['profiles']==39
assert all(k in v['panel']['detail']for k in ('0x17','5 mm','30 mm','55 mm','30.0 秒'))
print(v['key'],v['timer'])
