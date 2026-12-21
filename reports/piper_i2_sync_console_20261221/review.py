"""Check public deployment metadata without starting a policy or opening devices."""
from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
a=json.loads((base/'audit.json').read_bytes())
for k,v in a['code'].items():
    assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v
assert a['installed']['count']==51 and a['installed']['old_count']==50
assert a['installed']['changed']['sync_predictor.py']==a['code']['sync_predictor.py']
assert a['config']==['pika_usb17',5,30,55,30]
stage=a['stage']
assert stage['hardware_commands']==0 and stage['dispatch_mm']==[55,5,55,30,55]
assert [w['i'] for w in stage['windows']]==[1,8,6,9]
assert stage['n']==sum(w['n'] for w in stage['windows'])
assert all(w['max_error']<2e-6 for w in stage['windows'])
assert a['repeat']['windows']==stage['windows'][:2]
assert a['repeat']['hardware_commands']==0
p=a['preview']
assert p['samples']>0 and p['sync']==p['samples'] and not p['writes']
assert p['tx_delta']==0 and p['rx_delta']>0 and p['motor']>0
print('PASS',stage['n'],a['repeat']['n'],p['samples'])
