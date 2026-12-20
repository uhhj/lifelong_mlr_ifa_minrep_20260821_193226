"""Verify published I2 installation summaries using the Python standard library only."""
from pathlib import Path
import ast, json, hashlib, struct
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/(name+'.json')).read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(x):return sha(b''.join(struct.pack('<q',int(i))for i in x))

def main():
    e,a,b,d=map(read,['evidence','replay','validation','dispatch'])
    assert __debug__ and e['family']=='MLR+IFA' and e['id']==e['selected']==a['profile']==b['profile']==d['profile']
    assert e['old_profiles_intact'] and e['manual_window_unchanged'] and e['normal_close'] and e['window_visible']
    assert [e['changes'][k]for k in ['old_count','count','unchanged']]==[45,46,197]
    assert e['new_profile_fields']==['approach','arm_adapter','retain_step','version']
    assert not e['physical_execution'] and e['live_preview'] and e['transport']=='pika_usb17'
    assert e['mm']==[5,30,55] and e['duration']==30 and e['step']==1560 and e['jaw_epoch']==13
    assert e['approach']['step']==1440 and e['retain']['epoch']==15
    for name,h in e['code'].items():
        path=root/name
        assert path.parent==root and path.suffix=='.py' and sha(path.read_bytes())==h,name
        ast.parse(path.read_text(encoding='utf-8'))
    for z in (a,b):
        assert z['manifest']==e['manifest'] and z['adapter']==e['code']['retain_predictor.py']
        assert z['source']==e['code']['validate.py'] and z['head']=='A23-Retain'
        assert z['registry']==e['changes']['changed']['profiles.json']
        assert z['runner']==e['changes']['changed']['runner.py']
        assert z['sha256']==e['model'] and z['approach']==e['approach'] and z['residual']==e['retain']
        assert z['step_file_sha']==e['a23'] and z['jaw_epoch']==15 and z['parent_jaw_epoch']==13
        assert z['hardware_commands']==0 and z['execution']=='mock' and z['duration']==30
        assert z['dispatch_mm']==[55,5,55,30,55] and len(z['decoded_mm'])==5
        assert max(abs(x-y)for x,y in zip(z['dispatch_mm'],z['decoded_mm']))<.021
        assert z['n']==sum(x['n']for x in z['windows']) and len(z['windows'])==8
    assert a['n']==2161 and b['n']==3408 and d['hardware_commands']==0 and len(d['rows'])==8
    assert [x['n']for x in a['windows']]==[201,128,261,214,172,278,203,704]
    for w,t in zip(a['windows'],d['rows']):
        assert w['n']==t['windows'] and t['same_as_projection'] and w['trial']==t['trial']
        assert w['max_error_rad']==0 and w['goal_differences']==w['arm_differences']==w['phase_differences']==0
        assert [list(pair) for pair in zip([0]+t['indices'],t['goals'])]==w['changes']
        assert w['first_handoff']==[i for i,g in w['changes']if g==5][:1]
        moves=dict(w['changes'])
        goals=[]
        for j in range(w['n']):
            if j in moves:goal=moves[j]
            goals.append(goal)
        assert digest(goals)==w['targets']==t['target_hash']
        assert [goals.count(k)for k in e['mm']]==w['counts']
    assert [x['first_handoff']for x in a['windows']]==[[],[],[120],[122],[118],[116],[116],[127]]
    assert b['targets']==e['oracle']['width_hash'] and e['oracle']['n']==3408
    assert [x['counts']for x in b['windows']]==e['oracle']['episode_counts']
    assert all(sum(x['counts'])==x['n']for x in b['windows'])
    p=e['preview']
    assert p['inference_ready'] and p['profile']==e['id'] and not p['start_available'] and not p['execution_started']
    assert p['frames']==p['continuous']==p['feedback']==p['complete']==3000
    assert p['can_tx_delta']==p['pika_moves']==p['hardware_commands']==0 and p['can_rx_delta']>0
    assert p['goals']=={'55':3000} and p['arm_use']=={'steady':3000}
    v=p['anomalous_widths']
    assert len(v['indices'])==v['recovered_in_one']==2 and v['impacted_windows']==14
    assert not v['affected_close'] and not v['affected_handoff']
    c=e['passive']
    assert c['tx_delta']==0 and set(c['status'])=={'0000000000000000'}
    assert len(c['motors'])==6 and all(set(v)=={'0x0'}for v in c['motors'].values())
    assert all(key in e['code'] and obj['source']==e['code'][key]for obj,key in
        [(d,'dispatch.py'),(c,'passive.py'),(p,'preview_audit.py'),(e['broker_sample'],'motor_read.py')])
    print('PASS 45 retained + 1 new | 2161 archive | 3408 validation | 3000 preview | execution not ready | 0 writes')
if __name__=='__main__':main()
