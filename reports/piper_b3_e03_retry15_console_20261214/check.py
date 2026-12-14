"""Read-only consistency audit of the installation and CPU inference results."""
import hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
def read(p):return json.loads((here/p).read_bytes())
def sha(p):return hashlib.sha256(p).hexdigest()
ev=read('evidence.json')
for f,h in ev['scripts'].items():
    src=(here/f).read_bytes().replace(b'\r\n',b'\n')
    assert sha(src)==h
    compile(src,f,'exec')
prev=read('../piper_b3_e03_12_55_console_20261214/evidence.json')
cand=read('../piper_b3_e03_grasp_retry_20261214/evidence.json')
inst=ev['installed']
proof=ev['offline']
assert inst['old']['profiles.json']==prev['installed']['profiles_sha']
assert inst['old']['runner.py']==prev['replay']['runner_sha256']
assert inst['installed']['runner.py']==proof['runner_sha256']
assert inst['weight']==cand['manifest']['base']==proof['sha256']
assert inst['package']['candidate.npz']==cand['manifest']['residual']==proof['residual_sha256']
assert inst['package']['grasp.py']==cand['manifest']['source_hashes']['grasp.py']
tr=(here/'../piper_b3_e03_grasp_retry_20261214/transfer.py').read_bytes().replace(b'\r\n',b'\n')
assert sha(tr.replace(b'from grasp import ',b'from .grasp import '))==inst['package']['transfer.py']
assert inst['prior']==20 and inst['total']==21 and inst['unchanged']==75
assert proof['profile']==inst['key']==ev['ui']['selected']
assert ev['ui']['mode']=='idle' and ev['ui']['shown']
assert ev['ui']['options'][-1]['version']==inst['version']
assert all(x['preview_enabled'] and '15 mm 收爪 / 55 mm 张开' in x['detail'] for x in ev['ui']['options'])
assert proof['intent_target_mm']==[55,15,15,55] and proof['native_can_offline_verified']
assert proof['backend']=='cpu_fp32_archive' and proof['gripper_transport']=='Pika USB 0x17'
assert ev['cpu_equal']['exact'] and sum(z['windows'] for z in ev['cpu_equal']['windows'])==1473
assert len(proof['windows'])==8 and sum(z['windows'] for z in proof['windows'])==1478
assert not any(z['retries'] for z in proof['windows'])
field=proof['field']
assert len(field)==7 and sum(z['steps'] for z in field)==1438
for z,prior in zip(field,cand['field']):
    assert z['sha']==prior['sha'] and z['steps']==prior['steps']
    assert not z['fault'] and z['baseline_target_error']==0
    assert all(t in (15,55) for _,t in z['changes'])
    assert [a['step'] for a in z['attempts']]==[a['step'] for a in prior['attempts']]
assert field[2]['changes']==[[1,55],[67,15],[113,55],[170,15],[237,55]]
assert field[2]['carry']==[131] and field[2]['attempts'][0]['step']==129
assert sum(len(z['attempts']) for z in field)==6
print('PASS | 20 retained, 1 new | 1473 equal, 1478 scheduled, 1438 field steps | CPU only')
