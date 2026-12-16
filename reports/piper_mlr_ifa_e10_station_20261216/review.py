"""Recompute deployment summary from the installed file hashes and non-payload records."""
import ast
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
read=lambda name:json.loads((here/name).read_bytes())
live=read("preview.json")
offline=read("offline.json")
ui=read("selector.json")
install=read("installed.json")
for p in here.glob("*.py"):
    ast.parse(p.read_bytes(),filename=p.name)
assert install['prior_profiles']==23 and install['deployed_profiles']==26
installed=install['installed']
assert hashlib.sha256((here/"mlr_ifa_policy.py").read_bytes()).hexdigest()==installed['mlr_ifa_policy.py']
expected={'B1':(0,1542,30,70),'I1':(1,1436,30,70),'B3':(2,1414,5,55)}
scores=here.parent/'piper_mlr_ifa_val24_20models_20261216'
if scores.is_dir():
    index=json.loads((scores/'inventory.json').read_bytes())
    reference=json.loads((scores/'scores.json').read_bytes())['metrics']['10']
total=0
for task,(i,n,lo,hi) in expected.items():
    a=offline['tasks'][task]
    p=a['profile']
    b=live[task]
    assert p==b['profile']==task+'-MLR-IFA-E10-20261216'
    assert a['task_id']==i and a['episodes']==8
    if scores.is_dir():
        assert a['sha256']==index['checkpoints']['ep009.pt']
        assert a['reference_arm_mae_deg']==reference[task]['mae']
    assert a['inputs']==n==a['close_predictions']+a['open_predictions']
    assert a['unit_test_mm']==[lo,hi,hi] and a['threshold_mm']==50
    assert a['binary_differences']==a['component_differences']==0
    assert installed['runner.py']==a['runner_sha256'] and installed['mlr_ifa_policy.py']==a['source_sha256']
    assert 'verified-'+p+'.json' in installed
    details=next(r['details'] for r in ui if r['profile']==p)
    assert '0x17' in details and f'{lo} mm 收爪' in details and f'{hi} mm 张开' in details
    assert b['active'] is False and b['commands']==['beat','close'] and 'start' not in b.get('events',[])
    if b.get('control'):
        config=b['control']
        assert (config['close_mm'],config['open_mm'],config['midpoint_mm'])==(lo,hi,50)
    print(task,n,'windows, differences',a['binary_differences'],'preview predictions',b['predictions'],
          'CAN rx/tx',b['rx_delta'],b['tx_delta'])
    total+=n
assert total==offline['total']==4392

bus=read('passive.json')
actual=read('recent.json')
integration=read('integration.json')
assert bus['binding_ok'] and bus['tx_delta']==0 and bus['errors']=={}
assert bus['feedback_counts']==[600,600,600] and bus['error_counters_unchanged']
for task in expected:
    trial=live[task]
    assert trial['first_preview']['tx_delta']==trial['tx_delta']==0
    assert trial['first_preview']['rx_delta']==0 and trial['rx_delta']>0
    assert trial['paired_preview'] and trial['feedback'] and trial['end']=='preview'
    assert trial['arm_ready'] is False
    assert trial['pose_outside']==(task in ('I1','B1'))
    assert integration[task]['preview_only'] and integration[task]['windows']==8
    assert integration[task]['goals_mm']==list(expected[task][-2:])
    assert actual['tasks'][task]['valid']==10
assert actual['source_count']==actual['tasks']['B3']['reproduced_source']==10
print('Verified feedback recovery, archive replay, selection and read-only session outcomes.')
