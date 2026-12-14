"""Check installed code identity, GPU replay and the distinct live preview outcome."""
import hashlib,json
from pathlib import Path
folder=Path(__file__).resolve().parent
def read(p):return json.loads((folder/p).read_bytes())
d=read('evidence.json')
b=read('../evidence.json')
a=read('../../piper_b3_e03_grasp_retry_20261214/evidence.json')
s=(folder/'gpu_check.py').read_bytes().replace(b'\r\n',b'\n')
assert hashlib.sha256(s).hexdigest()==d['script']
compile(s,'gpu_check.py','exec')
g=d['gpu']
assert g['runner_sha256']==b['installed']['installed']['runner.py']
assert g['sha256']==b['installed']['weight']==a['manifest']['base']
assert g['residual_sha256']==a['manifest']['residual']==b['installed']['package']['candidate.npz']
assert g['profile']==b['ui']['selected'] and g['intent_target_mm']==[55,15,15,55]
assert len(g['windows'])==8 and sum(z['windows'] for z in g['windows'])==1478
assert not any(z['retries'] for z in g['windows'])
assert len(g['field'])==7 and sum(z['steps'] for z in g['field'])==1438
for f,prior,cpu in zip(g['field'],a['field'],b['offline']['field']):
    assert f['sha']==prior['sha']==cpu['sha']
    assert f['first_approach_error']==f['baseline_target_error']==0 and f['fault'] is None
    assert f['changes']==[[i,15 if w==12 else w] for i,w in prior['changes']]
    assert [z['step'] for z in f['attempts']]==[z['step'] for z in prior['attempts']]
assert sum(len(x['attempts']) for x in g['field'])==6
assert [y['next_close'] for x in g['field'] for y in x['attempts'] if y['next_close']]==[170,185]
assert g['field'][2]['changes'][1][0]==66 and b['offline']['field'][2]['changes'][1][0]==67
p,=d['preview']
assert p['profile']==g['profile'] and p['closed_as_preview'] and p['preview_image']
assert p['exec_events']==p['rx']==p['tx']==p['usb_position_writes']==p['verified_windows']==0
assert not p['live_prediction'] and '六轴 CAN 等待' in p['status'][0] and 'USB 在线' in p['status'][0]
print('PASS | GPU archives 1478 + 1438 | no live CAN feedback | zero commands')
