"""Local consistency of release, playback and on-site preview evidence."""
from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_bytes())
d=read('evidence.json')
for k,h in d['script_hashes'].items():
    b=(here/k).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(b).hexdigest()==h
    compile(b,k,'exec')
a=d['installed']
v=d['replay']
p=d['readonly']
u=d['opened']
old=read('../piper_b3_e03_15_55_console_20261214/evidence.json')
assert a['sha256']==v['sha256']==old['installed']['sha256']
assert a['old_profiles_sha']==old['installed']['profiles_sha']
assert a['previous']==old['installed']['total']==19 and a['total']==20
assert a['source_count']==76 and a['other_sources_unchanged']
assert a['changed_fields']==['version','gripper_close_mm']
assert a['broker']['candidate']!=a['broker']['original']
assert a['profile']==u['selected']==p['profile']==v['profile']
assert u['shown'] and u['mode']=='idle' and u['options'][-1]['version']==a['version']
assert all(o['preview_enabled'] and '55 mm 张开' in o['detail'] for o in u['options'])
assert '12 mm 收爪' in u['options'][-1]['detail'] and '15 mm 收爪' in u['options'][-2]['detail']
assert len(v['windows'])==8 and sum(x['windows'] for x in v['windows'])==1478
assert len(v['field'])==4 and sum(x['steps'] for x in v['field'])==581
assert v['native_can_offline_verified'] and v['reset_tests'] and v['old_models_checked']
assert v['class_mismatches']==v['width_mismatches']==v['stage_mismatches']==0
assert v['intent_target_mm']==[55,12,12,55]
for key in ['predictor_sha256','runner_sha256','front_sha256','post_base_sha256']:
    assert v[key]==old['replay'][key]
r=d['latest_four']
assert len(set(x['log_sha'] for x in r))==len(r)==4
for x in r:
    assert x['identical_intents'] and x['max_arm_rad']==0
    seq=x['changes']+[[x['steps']+1,None]]
    assert seq[0][0]==1
    counts={12:0,55:0}
    for (i,target),(j,nxt) in zip(seq,seq[1:]):
        assert j>i and target!=nxt
        counts[target]+=j-i
    assert [counts[12],counts[55]]==[x['closed'],x['opened']]
assert [sum(x[k] for x in r) for k in ('steps','closed','opened','recovery')]==[963,276,687,0]
assert [p['binary'][k] for k in ('close_mm','open_mm','midpoint_mm')]==[12,55,50]
assert p['transport']['opcode']=='0x17' and p['closed_as_preview']
assert p['tx']==p['usb_position_writes']==p['exec_events']==p['missing_state_windows']==0
assert p['verified_windows']==p['full_predictions']==357 and p['by_width']=={'12':357,'55':0}
assert p['intents']=={'HOLD':357} and p['feedback_mm_range']==[.08118,.08118]
assert p['replans']==46 and p['recoveries']==1 and '未就绪' in p['status'][0]
assert d['manual_windows']==2 and d['wire']['readonly_writes']==0
widths=d['wire']['decoded']
assert sorted(map(int,widths))==[12,15,30,50,55,60,70]
assert all(abs(float(k)-val)<.02 for k,val in widths.items())
print('PASS | E03 12/55 | 19 kept | 1478 + 581 + 963 replayed | 357 HOLD previews | no execution')
