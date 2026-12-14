"""Offline receipt consistency check. No access to hardware, recordings or remote resources."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
for n,h in d['scripts'].items():
    src=(root/n).read_bytes()
    compile(src,n,'exec')
    assert hashlib.sha256(src).hexdigest()==h,n
i,p,g,u=[d[k] for k in ('install','preview','gpu','ui')]
assert i['key']==p['profile']==g['profile']==u['selected']
assert i['previous_preserved'] and i['backup_verified'] and i['total']==i['prior']+1==22
assert i['report']==g['report']
assert u['shown'] and u['mode']=='idle' and all(x['preview_enabled'] for x in u['options'])
assert p['contiguous_pairs'] and p['missing_state_windows']==0
assert p['verified_windows']==sum(p['by_width'].values())==sum(p['stages'].values())==p['full_predictions']==363
assert p['wrist_blocks']==1 and p['corrected_blocks']==0
assert p['transport']['opcode']=='0x17' and p['binary']['close_mm']==15 and p['binary']['open_mm']==55
assert p['tx']==p['usb_position_writes']==p['exec_events']==0 and p['rx']>0 and p['closed_as_preview']
assert p['live_prediction'] and p['first_intent']=='HOLD' and p['by_width']['55']==0
assert '0x0001010001000000' in p['status'][0]
assert g['matches'] and g['gpu'] and g['steps']==sum(x['steps'] for x in d['field'])==1373
assert len(d['field'])==7 and g['scheduled']==1478
assert all(x['goals'][0]==[1,55] and x['post_max']==0 for x in d['field'])
print('PASS deployment and preview only. No motion. Arm readiness was not confirmed.')
